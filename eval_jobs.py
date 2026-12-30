"""
eval_jobs.py
============
Runs evaluations in the background, one after the other, and keeps their status in Postgres.

Why a table and not a simple background task in the gateway: the gateway runs inside Docker, where it
cannot start engines or use the GPU. So there are two sides that only share the table eval_jobs:

    submit_job()   writes "please run this" into the table. The console's button will call it.
    run_worker()   runs on the computer with the GPU, takes the oldest waiting job and does it.

    queued -> running -> finished
                      -> failed, with the reason in "error"

There can be only one worker, because there is only one GPU. If a worker is stopped in the middle of
a job, the next worker notices this and marks the job as failed.

Usage: python eval_jobs.py submit guardrail
       python eval_jobs.py submit accuracy vllm_awq
       python eval_jobs.py submit all
       python eval_jobs.py worker            works until it is stopped with Ctrl+C
       python eval_jobs.py worker --once     ends when no job is waiting
       python eval_jobs.py status [job ID]
Next file to read: scripts/run_evaluation.py, which the worker starts for every job.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys
from typing import Any, Optional
import uuid

import asyncpg

from bench_config import read_env_keys
from eval_config import ENGINE_SUITES, SUITES, EvaluationConfig, load_evaluation_config
from eval_store import database_address, store_evaluation

REPO_ROOT = Path(__file__).resolve().parent
# Results of jobs. git ignores the folder. The published results in eval_results/ stay untouched.
JOBS_DIR = REPO_ROOT / "runs" / "eval_jobs"

# Postgres can give out numbered locks. Whoever holds number 16001 is the one worker. The lock is
# free again as soon as the connection ends, also after a crash. The number itself has no meaning.
WORKER_LOCK = 16001
POLL_SECONDS = 5.0
# How much of the end of the output is stored if a job fails.
ERROR_CHARACTERS = 2000


class JobError(ValueError):
    """The job cannot be accepted, or there is no such job. The message says why."""


def check_request(settings: EvaluationConfig, suite: str, configuration: Optional[str]) -> None:
    """
    Raises JobError if a request makes no sense.

    This is also a protection. Both values become part of a command, and later they come from a web
    page. Only names that are in the lists are let through.
    """
    if suite not in (*SUITES, "all"):
        raise JobError(f"Unknown suite '{suite}'. Known are: {', '.join(SUITES)}, all")
    if suite in ENGINE_SUITES:
        if configuration not in settings.configurations:
            raise JobError(f"{suite} needs one of: {', '.join(settings.configurations)}")
    elif configuration is not None:
        raise JobError(f"{suite} does not take a configuration")


async def submit_job(
    connection: Any, settings: EvaluationConfig, suite: str, configuration: Optional[str] = None
) -> str:
    """Adds a job to the waiting line and returns its ID. Raises JobError for a wrong request."""
    check_request(settings, suite, configuration)
    job_id = str(uuid.uuid4())
    await connection.execute(
        "INSERT INTO eval_jobs (job_id, suite, configuration, status) VALUES ($1, $2, $3, 'queued')",
        job_id, suite, configuration,
    )
    return job_id


async def read_job(connection: Any, job_id: str) -> dict[str, Any]:
    """Returns everything that is known about a job. Raises JobError if it does not exist."""
    row = await connection.fetchrow("SELECT * FROM eval_jobs WHERE job_id = $1", job_id)
    if row is None:
        raise JobError(f"There is no job '{job_id}'")
    return dict(row)


async def list_jobs(connection: Any, limit: int = 20) -> list[dict[str, Any]]:
    """Returns the newest jobs, newest first."""
    rows = await connection.fetch("SELECT * FROM eval_jobs ORDER BY created_at DESC LIMIT $1", limit)
    return [dict(row) for row in rows]


async def fail_interrupted_jobs(connection: Any) -> int:
    """
    Marks jobs as failed that are still "running" although no worker works on them.

    Only the holder of the worker lock may call this. Since there is no other worker, a running job
    can only be a leftover of one that was stopped. Returns how many there were.
    """
    rows = await connection.fetch(
        "UPDATE eval_jobs SET status = 'failed', finished_at = now(), "
        "error = 'The worker was stopped before the job was finished. Submit it again.' "
        "WHERE status = 'running' RETURNING job_id"
    )
    return len(rows)


async def start_next_job(connection: Any) -> Optional[dict[str, Any]]:
    """Takes the oldest waiting job, marks it as running and returns it. None if nothing waits."""
    row = await connection.fetchrow(
        "UPDATE eval_jobs SET status = 'running', started_at = now() WHERE job_id = ("
        "  SELECT job_id FROM eval_jobs WHERE status = 'queued' ORDER BY created_at, job_id LIMIT 1"
        ") RETURNING *"
    )
    return None if row is None else dict(row)


def job_command(job: dict[str, Any], results_dir: Path) -> list[str]:
    """Returns the command for a job. It is a list, so no shell can misread a part of it."""
    program = [sys.executable, "scripts/run_evaluation.py"]
    where = ["--results-dir", str(results_dir)]
    if job["suite"] == "all":
        return [*program, "all", *where]
    names = [name for name in (job["suite"], job["configuration"]) if name is not None]
    return [*program, "run", *names, *where]


async def run_job(connection: Any, settings: EvaluationConfig, job: dict[str, Any], dsn: str) -> None:
    """
    Does one job: starts the evaluation as its own program, stores the results and the final status.

    While it runs, its last line of output is stored in last_message, so that a page can show the
    progress. Results that were finished before a failure are stored too, because they are valid.
    """
    results_dir = JOBS_DIR / job["job_id"]
    results_dir.mkdir(parents=True, exist_ok=True)
    error: Optional[str] = None
    run_ids: list[str] = []
    try:
        # PYTHONIOENCODING: without it, Windows would print other characters than we read below.
        process = await asyncio.create_subprocess_exec(
            *job_command(job, results_dir), cwd=REPO_ROOT, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
        )
        try:
            assert process.stdout is not None
            output = ""
            with (results_dir / "output.log").open("w", encoding="utf-8") as log_file:
                async for raw_line in process.stdout:
                    line = raw_line.decode("utf-8", errors="replace").replace("\x00", "")
                    log_file.write(line)
                    output = (output + line)[-ERROR_CHARACTERS:]
                    if line.strip():
                        await connection.execute(
                            "UPDATE eval_jobs SET last_message = $2 WHERE job_id = $1",
                            job["job_id"], line.strip()[:500],
                        )
            exit_code = await process.wait()
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        if exit_code != 0:
            error = f"The evaluation ended with code {exit_code}. End of its output:\n{output}"
        run_ids = await store_evaluation(results_dir, settings, dsn)
    except (OSError, ValueError, asyncpg.PostgresError) as exc:
        error = f"{error or ''}\n{type(exc).__name__}: {exc}".strip()
    await connection.execute(
        "UPDATE eval_jobs SET status = $2, finished_at = now(), error = $3, run_ids = $4 WHERE job_id = $1",
        job["job_id"], "finished" if error is None else "failed", error, run_ids,
    )
    print(f"Job {job['job_id']}: {'finished' if error is None else f'failed: {error}'}", flush=True)


async def run_worker(settings: EvaluationConfig, dsn: str, once: bool) -> None:
    """
    Works on waiting jobs until it is stopped, or with `once` until none is waiting.

    Raises JobError if another worker is already running.
    """
    connection: Any = await asyncpg.connect(dsn)
    try:
        if not await connection.fetchval("SELECT pg_try_advisory_lock($1)", WORKER_LOCK):
            raise JobError("Another worker is already running.")
        interrupted = await fail_interrupted_jobs(connection)
        if interrupted:
            print(f"{interrupted} interrupted jobs were marked as failed.", flush=True)
        while True:
            job = await start_next_job(connection)
            if job is not None:
                print(f"Job {job['job_id']}: {job['suite']} {job['configuration'] or ''}", flush=True)
                await run_job(connection, settings, job, dsn)
            elif once:
                return
            else:
                await asyncio.sleep(POLL_SECONDS)
    finally:
        await connection.close()


async def run_command(args: argparse.Namespace, dsn: str) -> None:
    """Does what the command line asks for."""
    settings = load_evaluation_config()
    if args.command == "worker":
        await run_worker(settings, dsn, args.once)
        return
    connection: Any = await asyncpg.connect(dsn)
    try:
        if args.command == "submit":
            print(await submit_job(connection, settings, args.suite, args.configuration))
        else:
            jobs = [await read_job(connection, args.job_id)] if args.job_id else await list_jobs(connection)
            for job in jobs:
                name = f"{job['suite']} {job['configuration'] or ''}".strip()
                print(f"{job['job_id']}  {job['status']:8}  {name}  {job['error'] or job['last_message'] or ''}")
    finally:
        await connection.close()


def main() -> int:
    """Reads the command line and runs one command."""
    parser = argparse.ArgumentParser(description="Evaluations as background jobs.")
    commands = parser.add_subparsers(dest="command", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("suite")
    submit.add_argument("configuration", nargs="?")
    worker = commands.add_parser("worker")
    worker.add_argument("--once", action="store_true", help="End when no job is waiting.")
    status = commands.add_parser("status")
    status.add_argument("job_id", nargs="?")
    args = parser.parse_args()
    try:
        dsn = database_address({**read_env_keys(REPO_ROOT / ".env"), **os.environ})
        asyncio.run(run_command(args, dsn))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
