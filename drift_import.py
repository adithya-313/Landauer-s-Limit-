"""
drift_import.py
===============
Loads the results of Phase 8 into Postgres: how similar the answers of each quantized engine are to
those of the unquantized model, together with both answers.

Phase 8 stored them in two files, drift_eval_results.jsonl and drift_eval_reference.jsonl. It wrote
no manifests. This program makes one manifest per engine, with the hashes of both files, and says in
it openly what Phase 8 did not record. The manifests are kept in eval_results/drift/<engine>/.

Running it again changes nothing, as long as the two files are the same.

Usage: python drift_import.py             writes missing manifests and fills the table drift_scores
       python drift_import.py --no-store  only writes missing manifests, needs no database
Next file to read: drift_eval.py, which measured the scores.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any
import uuid

import asyncpg

from bench_config import read_env_keys
from eval_config import RESULTS_DIR, read_json_lines
from eval_store import database_address, insert_manifest
from generate_report import DRIFT_NOTES, compute_dashboard_3
import model_manifest
import run_with_manifest as manifests

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_FILE = "drift_eval_results.jsonl"
REFERENCE_FILE = "drift_eval_reference.jsonl"

# DRIFT_NOTES[1] in generate_report.py explains why the scores of our own runtime are not valid.
INVALID_REASON = DRIFT_NOTES[1]

NOT_RECORDED = "Phase 8 did not record this"


def read_scores(folder: Path) -> dict[str, list[dict[str, Any]]]:
    """
    Returns engine -> its scores, after checking that both files fit together.

    Raises ValueError if a prompt appears twice for an engine, or if a score was calculated with
    another reference answer than the one in the reference file.
    """
    reference = {row["prompt_id"]: row for row in read_json_lines(folder / REFERENCE_FILE)}
    scores: dict[str, list[dict[str, Any]]] = {}
    seen = set()
    for row in read_json_lines(folder / RESULTS_FILE):
        key = (row["engine"], row["prompt_id"])
        if key in seen:
            raise ValueError(f"{RESULTS_FILE} has two scores for {key}")
        seen.add(key)
        expected = reference.get(row["prompt_id"])
        if expected is None or expected["reference_output"] != row["reference_output"]:
            raise ValueError(f"{key} does not fit to {REFERENCE_FILE}")
        scores.setdefault(row["engine"], []).append(row)
    if not scores:
        raise ValueError(f"{RESULTS_FILE} is empty")
    return scores


def invalid_engines(folder: Path) -> set[str]:
    """Returns the engines whose scores the Phase 8 report marks as invalid. The rule lives there."""
    dashboard = compute_dashboard_3(str(folder / RESULTS_FILE))
    if dashboard is None:
        raise ValueError(f"{RESULTS_FILE} has no usable scores")
    return {row["engine"] for row in dashboard["rows"] if row["is_invalid"]}


def import_run_id(engine: str, source_sha256: str) -> str:
    """
    Returns the run_id for one engine.

    uuid5 calculates an ID from a text, so the same file always gives the same ID. That is how a
    second import notices that everything is already there.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"landauer/drift/{source_sha256}/{engine}"))


def write_missing_manifest(
    folder: Path, results_dir: Path, engine: str, rows: list[dict[str, Any]]
) -> Path:
    """
    Returns the manifest file of one engine, and writes it first if there is none for these files.

    The commit in it is that of the import. The times are those of the measurement.
    """
    hashes = {
        name: model_manifest.sha256_of_file(folder / name) for name in (RESULTS_FILE, REFERENCE_FILE)
    }
    run_id = import_run_id(engine, hashes[RESULTS_FILE])
    manifest_file = results_dir / "drift" / engine / "manifest.json"
    if manifest_file.is_file():
        if json.loads(manifest_file.read_text(encoding="utf-8"))["run_id"] == run_id:
            return manifest_file

    measured_at = datetime.fromtimestamp(max(row["timestamp"] for row in rows), timezone.utc).isoformat()
    git_commit, git_dirty = manifests.get_git_info()
    manifest = manifests.build_manifest(
        run_id=run_id, started_at=measured_at, finished_at=measured_at, engine=engine,
        quantization=rows[0]["quantization"], concurrency=1, duration_seconds=0,
        injected_failure=None, git_commit=git_commit, git_dirty=git_dirty, gpu_name=None,
        gpu_driver=None, cuda_version=None, gpu_info_error=NOT_RECORDED, output_files=hashes,
    )
    manifest["drift_import"] = {
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "scores": len(rows),
        "note": (
            f"Imported from the files of Phase 8. {NOT_RECORDED}: duration, GPU and the commit of the "
            "measurement. git_commit, lockfile_hashes and config_hashes are those of the import."
        ),
    }
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    manifest_file.write_text(text, encoding="utf-8", newline="\n")
    return manifest_file


async def store_scores(folder: Path, results_dir: Path, dsn: str) -> int:
    """Fills the table drift_scores and returns the number of new rows."""
    scores = read_scores(folder)
    invalid = invalid_engines(folder)
    added = 0
    connection: Any = await asyncpg.connect(dsn)
    try:
        for engine, rows in scores.items():
            manifest_file = write_missing_manifest(folder, results_dir, engine, rows)
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            # All or nothing: either the manifest and all scores of an engine, or none of them.
            async with connection.transaction():
                if not await insert_manifest(connection, manifest_file):
                    continue
                await connection.executemany(
                    "INSERT INTO drift_scores (run_id, prompt_id, engine, quantization, prompt, "
                    "reference_output, candidate_output, cosine_similarity, excluded_reason, "
                    "measured_at, source_sha256, reference_sha256) "
                    "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)",
                    [
                        (
                            manifest["run_id"], row["prompt_id"], engine, row["quantization"],
                            row["prompt"], row["reference_output"], row["candidate_output"],
                            row["cosine_similarity"], INVALID_REASON if engine in invalid else None,
                            datetime.fromtimestamp(row["timestamp"], timezone.utc),
                            manifest["output_files"][RESULTS_FILE],
                            manifest["output_files"][REFERENCE_FILE],
                        )
                        for row in rows
                    ],
                )
                added += len(rows)
    finally:
        await connection.close()
    return added


def main() -> int:
    """Reads the command line and runs the import."""
    parser = argparse.ArgumentParser(description="Load the Phase 8 drift results into Postgres.")
    parser.add_argument("--no-store", action="store_true", help="Only write missing manifests.")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    try:
        if args.no_store:
            for engine, rows in read_scores(REPO_ROOT).items():
                print(write_missing_manifest(REPO_ROOT, RESULTS_DIR, engine, rows))
            return 0
        address = database_address({**read_env_keys(REPO_ROOT / ".env"), **os.environ})
        added = asyncio.run(store_scores(REPO_ROOT, RESULTS_DIR, address))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Stored {added} new drift scores.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
