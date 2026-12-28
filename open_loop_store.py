"""
open_loop_store.py
==================
Copies finished benchmark runs from bench_results/ into Postgres, for dashboards and later phases.

The files are the original and the database is a copy. A run that was measured while the database
was down can be stored later, and storing it twice does nothing. The table is created by
migrations/versions/0006_add_open_loop_results_table.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import asyncpg

from run_with_manifest import manifest_sha256, store_manifest

# Each name is a column of the table and also a key of result.json.
RESULT_COLUMNS = (
    "run_id", "scenario", "configuration", "path", "request_rate", "repetition", "seed",
    "slo_version", "requests", "failed", "duration_s", "output_tokens", "request_throughput",
    "output_token_throughput", "goodput_premium", "goodput_free", "ttft_p50_ms", "ttft_p95_ms",
    "itl_p50_ms", "itl_p95_ms", "total_p50_ms", "total_p95_ms", "mean_power_w",
    "joules_per_1k_tokens",
)


def insert_statement() -> str:
    """Builds the INSERT with one numbered placeholder ($1, $2, ...) per column."""
    placeholders = ", ".join(f"${number}" for number in range(1, len(RESULT_COLUMNS) + 1))
    return f"INSERT INTO open_loop_results ({', '.join(RESULT_COLUMNS)}) VALUES ({placeholders})"


async def store_runs(run_folders: list[Path], dsn: str) -> int:
    """
    Stores every run that is not in the database yet and returns how many were added.

    The manifest and the result are checked separately. If the program was stopped between the two
    writes, the next call adds the missing result instead of failing on the manifest.

    Any database error is raised, so a problem is seen now and not when a dashboard stays empty.
    """
    added = 0
    connection: Any = await asyncpg.connect(dsn)
    try:
        for folder in run_folders:
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            run_id = result["run_id"]
            if await connection.fetchval("SELECT 1 FROM open_loop_results WHERE run_id = $1", run_id):
                continue
            if not await connection.fetchval("SELECT 1 FROM run_manifests WHERE run_id = $1", run_id):
                manifest_file = folder / "manifest.json"
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                await store_manifest(manifest, manifest_sha256(manifest_file), dsn)
            values = [result[column] for column in RESULT_COLUMNS]
            await connection.execute(insert_statement(), *values)
            added += 1
    finally:
        await connection.close()
    return added
