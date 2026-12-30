"""
Tests of the evaluation tables, the drift import and the job runner, against a real Postgres.

LANDAUER_TEST_DSN must be the address of a server on which databases may be created. Every test gets
its own new database with all migrations and drops it afterwards. Run them with: make test-db
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import uuid

import asyncpg
import pytest

from bench_config import load_benchmark_config
import drift_import
import eval_jobs
from eval_config import load_evaluation_config, read_json_lines
import eval_store
from scripts import run_evaluation
from scripts import run_open_loop_bench as bench
from slo import load_slo

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = load_evaluation_config()
CACHE_ITEMS = [
    {"item_id": "p1", "kind": "reworded", "share": True, "hit": True, "correct": True, "decided_by": "hit"},
    {"item_id": "p2", "kind": "version", "share": False, "hit": True, "correct": False, "decided_by": "hit"},
]


def with_connection(dsn: str, work: Callable[[Any], Awaitable[Any]]) -> Any:
    """Opens a connection, runs `work` with it and closes it again."""
    async def run() -> Any:
        connection = await asyncpg.connect(dsn)
        try:
            return await work(connection)
        finally:
            await connection.close()

    return asyncio.run(run())


def fetch(dsn: str, query: str, *values: Any) -> list[dict[str, Any]]:
    """Returns the rows of a query."""
    rows = with_connection(dsn, lambda connection: connection.fetch(query, *values))
    return [dict(row) for row in rows]


@pytest.fixture
def dsn() -> Iterator[str]:
    """The address of a new database that has all migrations."""
    server = os.environ["LANDAUER_TEST_DSN"]
    name = f"evaluation_test_{uuid.uuid4().hex}"
    with_connection(server, lambda connection: connection.execute(f'CREATE DATABASE "{name}"'))
    address = server.rsplit("/", 1)[0] + f"/{name}"
    try:
        migrate(address, "upgrade", "head")
        yield address
    finally:
        with_connection(server, lambda connection: connection.execute(f'DROP DATABASE "{name}" WITH (FORCE)'))


def migrate(address: str, *arguments: str) -> None:
    """Runs Alembic, the tool that applies the migrations."""
    subprocess.run(
        [sys.executable, "-m", "alembic", *arguments], check=True, cwd=ROOT, capture_output=True,
        env={**os.environ, "LANDAUER_PG_DSN": address},
    )


def save_cache_run(results_dir: Path) -> dict[str, Any]:
    """Writes a small finished run and returns its result."""
    evaluation = run_evaluation.Evaluation(SETTINGS, bench.Session(
        config=load_benchmark_config(), slo=load_slo(), results_dir=results_dir, env={}, rehearsal=True,
    ))
    return run_evaluation.save_run(
        evaluation, "cache", "gateway", "guardrail_embedder", "fp32", CACHE_ITEMS,
        "2026-12-31T00:00:00+00:00", {},
    )


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------

def test_migration_can_be_undone_and_repeated(dsn: str) -> None:
    query = "SELECT to_regclass('public.eval_jobs') AS name"
    migrate(dsn, "downgrade", "0006")
    assert fetch(dsn, query) == [{"name": None}]
    migrate(dsn, "upgrade", "head")
    assert fetch(dsn, query) == [{"name": "eval_jobs"}]


@pytest.mark.parametrize("statement", [
    # A result whose manifest does not exist.
    "INSERT INTO eval_results (suite, configuration, status, run_id, metrics, evaluation_version) "
    "VALUES ('cache', 'gateway', 'finished', 'unknown', '{}', '1')",
    # A finished run without a manifest at all.
    "INSERT INTO eval_results (suite, configuration, status, metrics, evaluation_version) "
    "VALUES ('cache', 'gateway', 'finished', '{}', '1')",
    # "Not run" without a reason.
    "INSERT INTO eval_results (suite, configuration, status, evaluation_version) "
    "VALUES ('perplexity', 'ollama_q4', 'not_run', '1')",
    "INSERT INTO eval_jobs (job_id, suite, status) VALUES ('1', 'cache', 'almost done')",
])
def test_database_refuses_incomplete_rows(dsn: str, statement: str) -> None:
    with pytest.raises(asyncpg.IntegrityConstraintViolationError):
        with_connection(dsn, lambda connection: connection.execute(statement))


# ---------------------------------------------------------------------------
# Drift import
# ---------------------------------------------------------------------------

def test_imported_drift_scores_equal_phase_8(dsn: str, tmp_path: Path) -> None:
    """Every score and both answers are the same in the file and in the database, bit for bit."""
    assert asyncio.run(drift_import.store_scores(ROOT, tmp_path, dsn)) == 60
    stored = {
        (row["engine"], row["prompt_id"]): row for row in fetch(dsn, "SELECT * FROM drift_scores")
    }
    source = read_json_lines(ROOT / drift_import.RESULTS_FILE)
    assert len(stored) == len(source) == 60
    for row in source:
        copy = stored[(row["engine"], row["prompt_id"])]
        for column in ("cosine_similarity", "prompt", "reference_output", "candidate_output", "quantization"):
            assert copy[column] == row[column]
        assert copy["measured_at"].timestamp() == pytest.approx(row["timestamp"], abs=1e-5)


def test_statistics_from_the_database_equal_the_phase_8_report(dsn: str, tmp_path: Path) -> None:
    """
    The published table in report.md says for example:
        | llamacpp_local | gguf_q4 | 20 | 0.8302 | 0.0460 | 0.7237 | 5 |
    The same line is calculated here by the database.
    """
    asyncio.run(drift_import.store_scores(ROOT, tmp_path, dsn))
    # percentile_disc(0.05) would take the 1st of 20 values. Phase 8 takes the one at index 1, the 2nd.
    rows = fetch(dsn, """
        SELECT engine, quantization, count(*) AS prompts, avg(cosine_similarity) AS mean,
               min(cosine_similarity) AS lowest,
               (array_agg(cosine_similarity ORDER BY cosine_similarity))[2] AS p5,
               count(*) FILTER (WHERE cosine_similarity < 0.80) AS below
        FROM drift_scores WHERE excluded_reason IS NULL GROUP BY engine, quantization ORDER BY engine
    """)
    report = (ROOT / "report.md").read_text(encoding="utf-8")
    assert [row["engine"] for row in rows] == ["llamacpp_local", "vllm_local"]
    for row in rows:
        line = (
            f"| {row['engine']} | {row['quantization']} | {row['prompts']} | {row['mean']:.4f} | "
            f"{row['lowest']:.4f} | {row['p5']:.4f} | {row['below']} |"
        )
        assert line in report


def test_invalid_engine_is_marked_and_import_can_be_repeated(dsn: str, tmp_path: Path) -> None:
    asyncio.run(drift_import.store_scores(ROOT, tmp_path, dsn))
    assert asyncio.run(drift_import.store_scores(ROOT, tmp_path, dsn)) == 0
    rows = fetch(dsn, "SELECT engine, count(excluded_reason) AS excluded FROM drift_scores GROUP BY engine")
    assert {row["engine"]: row["excluded"] for row in rows} == {
        "custom_runtime": 20, "llamacpp_local": 0, "vllm_local": 0,
    }
    # Every score has a manifest that names the hash of the file it came from.
    rows = fetch(dsn, """
        SELECT DISTINCT d.source_sha256, m.manifest->'output_files'->>'drift_eval_results.jsonl' AS hash
        FROM drift_scores d JOIN run_manifests m USING (run_id)
    """)
    assert len(rows) == 1 and rows[0]["source_sha256"] == rows[0]["hash"]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def test_results_are_stored_once_with_items_and_reasons(dsn: str, tmp_path: Path) -> None:
    result = save_cache_run(tmp_path)
    assert asyncio.run(eval_store.store_evaluation(tmp_path, SETTINGS, dsn)) == [result["run_id"]]
    assert asyncio.run(eval_store.store_evaluation(tmp_path, SETTINGS, dsn)) == []

    finished = fetch(dsn, "SELECT * FROM eval_results WHERE status = 'finished'")
    assert len(finished) == 1 and json.loads(finished[0]["metrics"]) == result["metrics"]
    items = fetch(dsn, "SELECT item_id, correct, details FROM eval_items ORDER BY item_id")
    assert [(item["item_id"], item["correct"]) for item in items] == [("p1", True), ("p2", False)]
    assert json.loads(items[1]["details"]) == CACHE_ITEMS[1]

    reasons = fetch(dsn, "SELECT suite, configuration, reason FROM eval_results WHERE status = 'not_run'")
    assert {(row["suite"], row["configuration"]) for row in reasons} == {
        ("perplexity", "ollama_q4"), ("perplexity", "custom_4bit"),
    }
    assert all(len(row["reason"]) > 20 for row in reasons)


def test_a_rehearsal_can_be_removed_without_touching_other_runs(dsn: str, tmp_path: Path) -> None:
    rehearsal, real = save_cache_run(tmp_path / "a"), save_cache_run(tmp_path / "b")
    for folder in ("a", "b"):
        asyncio.run(eval_store.store_evaluation(tmp_path / folder, SETTINGS, dsn))
    asyncio.run(eval_store.remove_run(dsn, rehearsal["run_id"]))
    for table in ("eval_items", "eval_results", "run_manifests"):
        rows = fetch(dsn, f"SELECT DISTINCT run_id FROM {table} WHERE run_id IS NOT NULL")
        assert rows == [{"run_id": real["run_id"]}]


def test_a_run_that_cannot_be_stored_leaves_no_trace(dsn: str, tmp_path: Path) -> None:
    """The manifest is written first. If a later part fails, it must be gone again."""
    save_cache_run(tmp_path)
    items_file = tmp_path / "cache" / "gateway" / "items.jsonl"
    first_line = items_file.read_text(encoding="utf-8").splitlines()[0]
    items_file.write_text(f"{first_line}\n{first_line}\n", encoding="utf-8")
    with pytest.raises(asyncpg.UniqueViolationError):
        asyncio.run(eval_store.store_evaluation(tmp_path, SETTINGS, dsn))
    assert fetch(dsn, "SELECT run_id FROM run_manifests") == []


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

@pytest.fixture
def jobs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Jobs write into a temporary folder."""
    monkeypatch.setattr(eval_jobs, "JOBS_DIR", tmp_path / "jobs")
    return tmp_path / "jobs"


def submit(dsn: str, suite: str, configuration: str | None = None) -> str:
    """Submits a job and returns its ID."""
    return with_connection(dsn, lambda c: eval_jobs.submit_job(c, SETTINGS, suite, configuration))


def job(dsn: str, job_id: str) -> dict[str, Any]:
    """Returns the current state of a job."""
    return with_connection(dsn, lambda connection: eval_jobs.read_job(connection, job_id))


def replace_program(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    """The worker starts this Python code instead of the evaluation. The folder is sys.argv[1]."""
    monkeypatch.setattr(
        eval_jobs, "job_command", lambda job, results_dir: [sys.executable, "-c", code, str(results_dir)]
    )


def test_job_goes_from_queued_to_finished(
    dsn: str, jobs_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = save_cache_run(tmp_path / "prepared")
    replace_program(monkeypatch, (
        "import shutil, sys; print('working on it');"
        f"shutil.copytree({str(tmp_path / 'prepared')!r}, sys.argv[1], dirs_exist_ok=True)"
    ))
    job_id = submit(dsn, "cache")
    waiting = job(dsn, job_id)
    assert waiting["status"] == "queued" and waiting["started_at"] is None

    asyncio.run(eval_jobs.run_worker(SETTINGS, dsn, once=True))
    done = job(dsn, job_id)
    assert (done["status"], done["error"], done["last_message"]) == ("finished", None, "working on it")
    assert done["run_ids"] == [result["run_id"]]
    assert done["created_at"] <= done["started_at"] <= done["finished_at"]
    assert (jobs_dir / job_id / "output.log").read_text(encoding="utf-8") == "working on it\n"


def test_failed_job_keeps_the_reason_and_the_next_one_still_runs(
    dsn: str, jobs_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replace_program(monkeypatch, "import sys; print('the engine is missing'); sys.exit(3)")
    first, second = submit(dsn, "guardrail"), submit(dsn, "cache")
    asyncio.run(eval_jobs.run_worker(SETTINGS, dsn, once=True))
    for job_id in (first, second):
        failed = job(dsn, job_id)
        assert failed["status"] == "failed"
        assert "code 3" in failed["error"] and "the engine is missing" in failed["error"]
    assert job(dsn, first)["started_at"] < job(dsn, second)["started_at"]


def test_interrupted_job_is_marked_as_failed(dsn: str, jobs_dir: Path) -> None:
    job_id = submit(dsn, "cache")
    with_connection(dsn, eval_jobs.start_next_job)
    assert job(dsn, job_id)["status"] == "running"
    asyncio.run(eval_jobs.run_worker(SETTINGS, dsn, once=True))
    stopped = job(dsn, job_id)
    assert stopped["status"] == "failed" and re.search("worker was stopped", stopped["error"])


def test_second_worker_is_refused(dsn: str) -> None:
    """While one connection holds the lock, no other worker may start or touch running jobs."""
    async def try_two_workers() -> None:
        connection = await asyncpg.connect(dsn)
        try:
            await connection.fetchval("SELECT pg_try_advisory_lock($1)", eval_jobs.WORKER_LOCK)
            with pytest.raises(eval_jobs.JobError, match="Another worker"):
                await eval_jobs.run_worker(SETTINGS, dsn, once=True)
        finally:
            await connection.close()

    asyncio.run(try_two_workers())


@pytest.mark.parametrize(("suite", "configuration"), [
    ("everything", None), ("accuracy", None), ("accuracy", "unknown"), ("cache", "vllm_awq"),
    ("all", "--results-dir=/tmp"),
])
def test_wrong_requests_never_reach_the_table(dsn: str, suite: str, configuration: str | None) -> None:
    with pytest.raises(eval_jobs.JobError):
        submit(dsn, suite, configuration)
    assert fetch(dsn, "SELECT job_id FROM eval_jobs") == []
