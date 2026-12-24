"""
Tests for report_dashboard.py, which prepares the data behind the interactive report.html.

Expected values are worked out by hand from small made-up runs, so a wrong formula cannot hide
behind the same formula in the test. One test builds the page from the real archived results.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

import report_dashboard as rd


REPO_ROOT = Path(__file__).resolve().parent.parent


def _record(finish: float, latency_ms: float, run_id: str = "run_a", **extra: Any) -> dict[str, Any]:
    """Builds one telemetry record that ended at the given time."""
    metadata = {"run_id": run_id, "engine": "vllm_local", "quantization": "awq", "concurrency": 2}
    return {"timestamp": finish, "latency_ms": latency_ms, "status_code": 200, "run_metadata": metadata, **extra}


def _row(engine: str = "vllm_local", cost: float | None = 0.002) -> dict[str, Any]:
    """Builds the Dashboard 1 values that build_run() reads."""
    return {"engine": engine, "concurrency": 2, "p95_ttft": 0.5, "cost_per_1k_tokens": cost}


def _build(records: list[dict[str, Any]], events: list[dict[str, Any]], folder: Path, **row: Any) -> dict[str, Any]:
    """Calls build_run() with 50 tokens per request and "has an error field" as the error rule."""
    return rd.build_run(_row(**row), records, events, folder, 50, lambda record: "error" in record)


def test_replay_times_start_at_zero_and_are_ordered_by_start() -> None:
    """A slow request that ends last can start first. The start is the finish minus the latency."""
    records = [_record(105.0, 1000), _record(110.0, 10000), _record(103.5, 500)]
    times, seconds = rd.replay_times(records)
    assert times == [0, 10000, 3000, 3500, 4000, 5000]
    assert seconds == 10.0


def test_build_run_speed_and_energy_for_all_and_engine_answers(tmp_path: Path) -> None:
    """
    Four requests in 10 seconds: one failed and one came from the cache.
    All answers: 3 successful * 50 = 150 tokens, so 15 per second.
    Engine only: 2 * 50 = 100 tokens, so 10 per second.
    Energy: 60 W + 90 W for one second each = 150 J, so 1 J and 1.5 J per token.
    Cost: 0.002 per 1,000 is 2 per million, and 2 * 150 / 100 = 3 for the engine only.
    """
    records = [
        _record(110.0, 10000), _record(104.0, 1000), _record(106.0, 1000), _record(108.0, 1000, error="timeout"),
    ]
    events = [{"timestamp": t, "hit": t == 103.0} for t in (100.0, 103.0, 105.0, 107.0)]
    (tmp_path / "power_draw_run_a.log").write_text("power.draw [W]\n60 W\n90 W\n", encoding="utf-8")

    run = _build(records, events, tmp_path)
    assert run["cacheHits"] == 1
    assert run["watts"] == 75.0
    assert run["all"] == pytest.approx({"joulesPerToken": 1.0, "tokensPerSecond": 15.0, "costPerMillion": 2.0})
    assert run["engineOnly"] == pytest.approx({"joulesPerToken": 1.5, "tokensPerSecond": 10.0, "costPerMillion": 3.0})


def test_cache_hits_are_unknown_when_the_log_does_not_match(tmp_path: Path) -> None:
    """One lookup is missing from the log, so the engine-only figures must be unknown, not guessed."""
    records = [_record(101.0, 1000), _record(102.0, 1000)]
    run = _build(records, [{"timestamp": 100.5, "hit": True}], tmp_path)
    assert run["cacheHits"] is None
    assert set(run["engineOnly"].values()) == {None}


def test_remote_engine_gets_no_energy_or_cost(tmp_path: Path) -> None:
    """The log only covers the laptop, so a remote engine must not look nearly free."""
    (tmp_path / "power_draw_run_a.log").write_text("power.draw [W]\n5 W\n", encoding="utf-8")
    run = _build([_record(101.0, 1000)], [], tmp_path, engine="colab_cloud")
    assert run["remote"] is True
    assert run["all"]["joulesPerToken"] is None
    assert run["all"]["costPerMillion"] is None


def test_setup_with_two_runs_has_no_replay(tmp_path: Path) -> None:
    """Two separate runs have no shared timeline, so replay and speed are unknown."""
    run = _build([_record(101.0, 1000, "run_a"), _record(900.0, 1000, "run_b")], [], tmp_path)
    assert run["times"] is None
    assert run["all"]["tokensPerSecond"] is None


def test_quality_orders_questions_and_never_scores_a_broken_engine() -> None:
    """The broken engine's perfect score of 1.0 must not be shown or change the order."""
    def answer(prompt_id: str, engine: str, score: float) -> dict[str, Any]:
        return {"prompt_id": prompt_id, "prompt": prompt_id, "engine": engine, "reference_output": "r",
                "candidate_output": "c" * 900, "cosine_similarity": score}

    rows = [answer("low", "good", 0.2), answer("low", "bad", 1.0), answer("high", "good", 0.9)]
    summary = {"threshold": 0.8, "rows": [
        {"engine": "bad", "is_invalid": True, "mean_cosine": 1.0},
        {"engine": "good", "is_invalid": False, "mean_cosine": 0.55},
    ]}
    quality = rd.build_quality(rows, summary)
    assert quality is not None
    assert [q["question"] for q in quality["questions"]] == ["high", "low"]
    assert quality["questions"][1]["answers"]["bad"]["score"] is None
    assert [(e["id"], e["mean"]) for e in quality["engines"]] == [("good", 0.55), ("bad", None)]
    assert len(quality["questions"][0]["answers"]["good"]["text"]) == rd.MAX_ANSWER_CHARACTERS


def _data_in_page(page: str) -> dict[str, Any]:
    """Reads the JSON data block back out of a finished page."""
    match = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.DOTALL)
    assert match is not None
    return json.loads(match.group(1))


def test_text_from_an_engine_cannot_break_out_of_the_data_block() -> None:
    """An answer that contains HTML must stay plain text and must reach the page unchanged."""
    attack = "</script><script>alert(1)</script><!-- /*SCRIPT*/ FONT_BASE64"
    page = rd.render_dashboard({"text": attack})
    assert "alert(1)</script>" not in page
    assert _data_in_page(page) == {"text": attack}


def test_page_needs_no_internet() -> None:
    """The page must not load anything, so it works offline and never tracks a reader."""
    page = rd.render_dashboard({})
    assert re.findall(r'(?:src|href)\s*=\s*["\']?(?:https?:)?//', page) == []
    assert re.findall(r"url\((?!data:)", page) == []
    for placeholder in ("/*STYLES*/", "/*SCRIPT*/", "FONT_BASE64", "DATA_JSON"):
        assert placeholder not in page


def test_page_from_archived_results(tmp_path: Path) -> None:
    """Runs the real command on the archived benchmark and checks the main numbers on the page."""
    subprocess.run(
        [sys.executable, "generate_report.py", "--input-dir", "archive/phase8", "--output-dir", str(tmp_path)],
        check=True, capture_output=True, cwd=REPO_ROOT,
    )
    data = _data_in_page((tmp_path / "report.html").read_text(encoding="utf-8"))
    runs = {(run["engine"], run["users"]): run for run in data["runs"]}
    assert len(runs) == 10
    assert sum(run["requests"] for run in data["runs"]) == 2935
    # The hits matched to single runs must add up to the total in the cache log.
    assert sum(run["cacheHits"] for run in data["runs"]) == data["cache"]["hits"] == 1446
    assert data["cache"]["order"].count("1") == 1446
    assert len(runs[("vllm_local", 50)]["times"]) == 2 * 1646
    assert runs[("vllm_local", 50)]["all"]["joulesPerToken"] == pytest.approx(0.055, abs=0.001)
    assert runs[("llamacpp_local", 50)]["all"]["joulesPerToken"] == pytest.approx(1.317, abs=0.001)
    assert runs[("colab_cloud", 1)]["all"]["joulesPerToken"] is None
    assert len(data["quality"]["questions"]) == 20
