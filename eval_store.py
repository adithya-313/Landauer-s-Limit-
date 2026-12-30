"""
eval_store.py
=============
Copies finished evaluation runs from eval_results/ into Postgres, where the console reads them.

The files are the original and the database is a copy. Storing the same run twice does nothing, so
this can always be repeated. The tables are created by
migrations/versions/0007_add_evaluation_tables.py.

Next file to read: drift_import.py, which does the same for the older results of Phase 8.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote

import asyncpg

from eval_config import ENGINE_SUITES, EvaluationConfig, read_json_lines, reason_not_run
from run_with_manifest import manifest_sha256


def database_address(env: Mapping[str, str]) -> str:
    """
    Returns the address of the database, from LANDAUER_PG_DSN or from the values in .env.

    quote() replaces characters in the password that have a meaning in an address, such as "@".
    Raises ValueError if neither is set.
    """
    if env.get("LANDAUER_PG_DSN"):
        return env["LANDAUER_PG_DSN"]
    if not env.get("POSTGRES_PASSWORD"):
        raise ValueError("Neither LANDAUER_PG_DSN nor POSTGRES_PASSWORD is set in .env.")
    port = env.get("POSTGRES_HOST_PORT") or "5432"
    return f"postgresql://landauer:{quote(env['POSTGRES_PASSWORD'], safe='')}@127.0.0.1:{port}/landauer"


async def insert_manifest(connection: Any, manifest_file: Path) -> bool:
    """
    Stores one manifest and returns True, or returns False if it is already there.

    ON CONFLICT DO NOTHING means: if a row with this run_id exists, leave it as it is. Postgres
    answers "INSERT 0 1" for one new row and "INSERT 0 0" for none.
    """
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    answer = await connection.execute(
        "INSERT INTO run_manifests (run_id, created_at, git_commit, engine, quantization, "
        "concurrency, manifest_sha256, manifest) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb) "
        "ON CONFLICT (run_id) DO NOTHING",
        manifest["run_id"], datetime.fromisoformat(manifest["started_at"]), manifest["git_commit"],
        manifest["engine"], manifest["quantization"], int(manifest["concurrency"]),
        manifest_sha256(manifest_file), json.dumps(manifest),
    )
    return answer == "INSERT 0 1"


async def store_run(connection: Any, folder: Path) -> str | None:
    """
    Stores one finished run. Returns its run_id, or None if it was already stored.

    transaction() means all or nothing. If the program stops in the middle, the database has no
    trace of this run, and the next call stores it completely.
    """
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    async with connection.transaction():
        if not await insert_manifest(connection, folder / "manifest.json"):
            return None
        await connection.execute(
            "INSERT INTO eval_results (suite, configuration, status, run_id, engine, quantization, "
            "evaluation_version, measured_at, metrics) "
            "VALUES ($1, $2, 'finished', $3, $4, $5, $6, $7, $8::jsonb)",
            result["suite"], result["configuration"], result["run_id"], result["engine"],
            result["quantization"], result["evaluation_version"],
            datetime.fromisoformat(result["measured_at"]), json.dumps(result["metrics"]),
        )
        rows = [
            (result["run_id"], item["item_id"], item.get("correct"), json.dumps(item))
            for item in read_json_lines(folder / "items.jsonl")
        ]
        await connection.executemany(
            "INSERT INTO eval_items (run_id, item_id, correct, details) VALUES ($1, $2, $3, $4::jsonb)",
            rows,
        )
    return result["run_id"]


async def remove_run(dsn: str, run_id: str) -> None:
    """
    Removes one run from all tables. Only for rehearsals, whose numbers mean nothing.

    The order matters: the database refuses to delete a row while another one still points to it.
    """
    connection: Any = await asyncpg.connect(dsn)
    try:
        async with connection.transaction():
            for table in ("eval_items", "eval_results", "run_manifests"):
                await connection.execute(f"DELETE FROM {table} WHERE run_id = $1", run_id)
    finally:
        await connection.close()


async def store_reasons(connection: Any, settings: EvaluationConfig) -> None:
    """
    Stores one "not run" row for everything that is not measured, and removes outdated ones.

    So the console never has to guess whether a missing number is forgotten or impossible.
    """
    async with connection.transaction():
        await connection.execute("DELETE FROM eval_results WHERE status = 'not_run'")
        for name, configuration in settings.configurations.items():
            for suite in ENGINE_SUITES:
                reason = reason_not_run(configuration, suite)
                if reason is not None:
                    await connection.execute(
                        "INSERT INTO eval_results (suite, configuration, status, reason, evaluation_version) "
                        "VALUES ($1, $2, 'not_run', $3, $4)",
                        suite, name, reason, settings.version,
                    )


async def store_evaluation(results_dir: Path, settings: EvaluationConfig, dsn: str) -> list[str]:
    """
    Stores every finished run in a folder and returns the run_ids of the new ones.

    Any database error is raised, so a problem is seen now and not when a page stays empty.
    """
    added = []
    connection: Any = await asyncpg.connect(dsn)
    try:
        for manifest_file in sorted(results_dir.glob("*/*/manifest.json")):
            if manifest_file.parent.parent.name == "drift":
                continue  # Stored by drift_import.py, in a table of its own.
            run_id = await store_run(connection, manifest_file.parent)
            if run_id is not None:
                added.append(run_id)
        await store_reasons(connection, settings)
    finally:
        await connection.close()
    return added
