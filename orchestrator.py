"""
orchestrator.py
===============
PHASE 7a-8 — Parameterized Benchmark Orchestrator.

A parameterized function that runs one benchmark run. A CLI wrapper calls
it in a loop across the default concurrency matrix. Every telemetry record
written includes a run_metadata block.

Usage (CLI):
  python orchestrator.py --engine vllm_local --quantization none --duration 30
  python orchestrator.py --engine custom_runtime --quantization q4 --duration 10 --concurrency 50

The CLI loops over DEFAULT_CONCURRENCY_LEVELS unless --concurrency is given.
"""

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Optional, Sequence

import httpx

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

# The default benchmark matrix. The CLI wrapper calls run_benchmark in a
# loop over these. NOT passed into run_benchmark itself.
DEFAULT_CONCURRENCY_LEVELS = [1, 10, 50, 100]

GATEWAY_URL = os.environ.get(
    "LANDAUER_GATEWAY_URL", "http://127.0.0.1:8080/v1/chat/completions"
)

API_KEY = os.environ.get("LANDAUER_API_KEY", "").strip()
if not API_KEY:
    sys.exit("[orchestrator] Error: LANDAUER_API_KEY environment variable is missing or empty.")

# The gateway writes this into the answer if the engine fails. The status is already 200 by then, so
# without looking for it, a failed request would count as a very fast good one.
ENGINE_ERROR_MARKER = b"[Engine error:"

# Pool of diverse prompts to prevent semantic cache from trivially swallowing all load test traffic.
_BENCH_PROMPTS = [
    "What is Docker?",
    "How do I install Python 3.10 on Ubuntu?",
    "Explain the difference between a process and a thread.",
    "Write a hello world program in Rust.",
    "What are the main features of Kubernetes?",
    "Explain how a hash table works internally.",
    "What is the time complexity of quicksort?",
    "Tell me a short joke about programming.",
    "How does asyncio work in Python?",
    "Describe the lifecycle of a React component.",
]


# ---------------------------------------------------------------------------
# PUBLIC API
# ---------------------------------------------------------------------------

async def run_benchmark(
    engine: str,
    quantization: str,
    concurrency: int,
    duration_seconds: int,
    run_id: str,
    injected_failure: Optional[str] = None,
    prompts: Optional[Sequence[str]] = None,
) -> Path:
    """
    Runs a benchmark against the live gateway for `duration_seconds`.

    Parameters
    ----------
    engine : str
        Adapter name, e.g. "vllm_local", "custom_runtime".
    quantization : str
        Quantization label, e.g. "q4", "q8", "none". Written to run_metadata.
    concurrency : int
        Number of simultaneous requests permitted at once (semaphore cap).
    duration_seconds : int
        Wall-clock seconds to keep sending requests.
    run_id : str
        Unique ID for this run — caller provides it.
    injected_failure : str | None
        Failure type label from VALID_FAILURE_TYPES, or None for a clean run.
    prompts : sequence of str | None
        Questions to pick from at random, or None for the normal ten benchmark questions.

    Returns
    -------
    Path
        The path to telemetry_{run_id}.jsonl for this run.
    """
    run_metadata = {
        "run_id": run_id,
        "agent_enabled": False,      # always False in Phase 7
        "policy_version": None,      # null until Phase 12 sets a version
        "injected_failure": injected_failure,
        "engine": engine,
        "quantization": quantization,
        "concurrency": concurrency,
    }

    telemetry_path = Path(f"telemetry_{run_id}.jsonl")

    # Start power logger before the first request.
    power_proc = _start_power_logger(run_id)

    sem = asyncio.Semaphore(concurrency)
    deadline = time.monotonic() + duration_seconds
    tasks = []

    async with httpx.AsyncClient(timeout=120.0) as session:
        while time.monotonic() < deadline:
            await sem.acquire()
            task = asyncio.create_task(
                _send_and_release(
                    session, engine, run_id, run_metadata, telemetry_path, sem, prompts
                )
            )
            tasks.append(task)
            # Tiny yield so the event loop can start tasks.
            await asyncio.sleep(0)

        # Wait for all in-flight requests to complete.
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # Stop power logger only after all requests have actually completed.
    _stop_power_logger(power_proc)

    return telemetry_path


async def _send_single_request(
    session: httpx.AsyncClient,
    engine: str,
    run_id: str,
    run_metadata: dict,
    telemetry_path: Path,
    prompts: Optional[Sequence[str]] = None,
) -> None:
    """
    Sends one request to the gateway and writes one telemetry record.

    Records: timestamp, latency_ms, status_code, run_metadata block.

    Parameters
    ----------
    session : httpx.AsyncClient
        Shared HTTP client (connection-pooled).
    engine : str
        Target engine adapter name.
    run_id : str
        Unique run identifier (for log correlation).
    run_metadata : dict
        Metadata block attached to every telemetry record.
    telemetry_path : Path
        JSONL file to append this record to.
    prompts : sequence of str | None
        Questions to pick from, or None for the normal benchmark questions.
    """
    prompt = random.choice(_BENCH_PROMPTS if prompts is None else prompts)
    payload = {
        "model": "benchmark",
        "messages": [{"role": "user", "content": prompt}],
        "engine": engine,
        "tier": "premium",
        "max_tokens": 50,
    }

    # perf_counter, because time.monotonic() only moves every 15.6 ms on Windows. That is too
    # coarse for cached answers, which take only a few milliseconds.
    t_start = time.perf_counter()
    status_code = -1
    error_msg = None
    ttft_seconds = None
    trace_id = None
    cache_status = None
    answer = b""

    try:
        # The run id ties the gateway's own telemetry and traces to this benchmark run.
        headers = {"X-API-Key": API_KEY, "X-Run-Id": run_id}
        async with session.stream("POST", GATEWAY_URL, json=payload, headers=headers) as response:
            status_code = response.status_code
            trace_id = response.headers.get("X-Trace-Id")
            cache_status = response.headers.get("X-Cache")
            async for chunk in response.aiter_bytes():
                if ttft_seconds is None and chunk:
                    ttft_seconds = round(time.perf_counter() - t_start, 4)
                answer += chunk
    except httpx.RequestError as exc:
        error_msg = str(exc) or type(exc).__name__
    finally:
        latency_ms = round((time.perf_counter() - t_start) * 1000, 2)

    if error_msg is None and ENGINE_ERROR_MARKER in answer:
        error_msg = "the engine failed during the answer"

    record = {
        "timestamp": time.time(),
        "latency_ms": latency_ms,
        "status_code": status_code,
        "run_metadata": run_metadata,
    }
    if ttft_seconds is not None:
        record["client_ttft_seconds"] = ttft_seconds

    # Optional fields: only present when the gateway sent them.
    if trace_id is not None:
        record["trace_id"] = trace_id
    if cache_status is not None:
        record["cache"] = cache_status

    if error_msg:
        record["error"] = error_msg

    try:
        with telemetry_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError as exc:
        print(f"[orchestrator] telemetry write error: {exc}", file=sys.stderr)


async def _send_and_release(
    session: httpx.AsyncClient,
    engine: str,
    run_id: str,
    run_metadata: dict,
    telemetry_path: Path,
    sem: asyncio.Semaphore,
    prompts: Optional[Sequence[str]] = None,
) -> None:
    """
    Wrapper to ensure the semaphore is held for the full duration of the request.
    This prevents the loop from spawning unlimited background tasks.
    """
    try:
        await _send_single_request(
            session, engine, run_id, run_metadata, telemetry_path, prompts
        )
    finally:
        sem.release()


def _start_power_logger(run_id: str) -> subprocess.Popen:
    """
    Starts `nvidia-smi --query-gpu=power.draw --format=csv -l 1`
    in the background, writing stdout to power_draw_{run_id}.log.

    Returns the Popen object so the caller can terminate it when the run ends.

    Parameters
    ----------
    run_id : str
        Used to name the output log file.
    """
    log_path = Path(f"power_draw_{run_id}.log")
    try:
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=power.draw",
                "--format=csv",
                "-l", "1",
            ],
            stdout=log_path.open("w", encoding="utf-8"),
            stderr=subprocess.DEVNULL,
        )
        return proc
    except FileNotFoundError:
        # nvidia-smi not available (CPU-only machine). Write a placeholder log.
        log_path.write_text("power.draw [W]\nN/A (nvidia-smi not found)\n")

        class _NullProc:
            """Dummy Popen replacement for CPU-only environments."""
            def terminate(self): pass
            def wait(self): pass

        return _NullProc()


def _stop_power_logger(proc: subprocess.Popen) -> None:
    """
    Terminates the nvidia-smi process cleanly.

    Parameters
    ----------
    proc : subprocess.Popen
        The Popen object returned by _start_power_logger.
    """
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        pass  # already exited or _NullProc


# ---------------------------------------------------------------------------
# CLI ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark the gateway across concurrency levels."
    )
    parser.add_argument("--engine", default="vllm_local", help="Adapter name.")
    parser.add_argument("--quantization", default="none", help="Quantization label.")
    parser.add_argument("--duration", type=int, default=30, help="Seconds per run.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Single concurrency level. Omit to loop over DEFAULT_CONCURRENCY_LEVELS.",
    )
    parser.add_argument(
        "--injected-failure",
        dest="injected_failure",
        default=None,
        help="Failure type label from VALID_FAILURE_TYPES, or omit for clean run.",
    )
    args = parser.parse_args()

    levels = [args.concurrency] if args.concurrency is not None else DEFAULT_CONCURRENCY_LEVELS

    async def _main():
        for level in levels:
            run_id = str(uuid.uuid4())
            print(
                f"[orchestrator] Starting run: engine={args.engine} "
                f"quant={args.quantization} concurrency={level} "
                f"duration={args.duration}s run_id={run_id}"
            )
            path = await run_benchmark(
                engine=args.engine,
                quantization=args.quantization,
                concurrency=level,
                duration_seconds=args.duration,
                run_id=run_id,
                injected_failure=args.injected_failure,
            )
            print(f"[orchestrator] Done. Telemetry: {path}")

    asyncio.run(_main())
