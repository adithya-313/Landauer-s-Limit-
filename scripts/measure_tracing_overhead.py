"""
scripts/measure_tracing_overhead.py
===================================
Measures how much slower the gateway gets when it records traces, and works out which share of
requests can be recorded for free.

What it does:
1. Restarts the gateway with one setting: tracing off, or on for 100%, 50% or 10% of requests.
2. Asks five benchmark questions, so their answers are in the cache.
3. Runs the normal benchmark (orchestrator.py) with 10 users at once and only those questions.
4. Repeats this for every setting, several rounds, and compares the results.

Why only cached answers: they need no engine, so their time is only the gateway's own work. That
is the work tracing adds to. An answer from the engine takes seconds, and while it is written the
engine also slows down everything else on the machine. The first measurement
(archive/phase13/tracing_overhead.md) mixed both, and runs without tracing already differed so
much from each other that the cost of tracing could not be seen. This is also the worst case for
tracing: the gateway is as busy as it can be, and there is no engine time to hide the cost.

Why several rounds in changing order: a laptop gets warmer and slower over time. If "off" always
ran first, that would look like a cost of tracing. Each round starts with another setting, and
every setting is compared with the "off" run of its own round.

How the result is chosen (choose_ratio):
- Overhead of a setting = the middle value, over all rounds, of its median cache-hit time minus
  that of "off" in the same round.
- Noise = the largest difference between any two "off" runs. They are identical, so this is how
  much a result changes by chance alone.
- If the noise is above 10% of the normal time, the measurement is too rough and nothing is
  chosen. Without this limit, a worse measurement would make it easier for a costly setting to win.
- Otherwise the highest ratio whose overhead is not above the noise wins, because recording more
  requests is more useful as long as it costs nothing that can be measured.

Usage, with the Docker stack running and the engine ready:
    python scripts/measure_tracing_overhead.py --engine llamacpp_local --quantization gguf_q4
    python scripts/measure_tracing_overhead.py --summarize-only

Output, in archive/phase13/cached_answers/ (or --output-dir): the raw results of every run, one manifest per run, and
tracing_overhead.md with the comparison. --summarize-only rebuilds that file from the raw results.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from typing import Any, Optional
import uuid

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Tracing off is written as None. The other values are the share of requests that is recorded.
SETTINGS: tuple[Optional[float], ...] = (None, 1.0, 0.5, 0.1)

# A median of only a few values says little, so a run with fewer cache hits is not accepted.
MIN_CACHE_HITS_PER_RUN = 20

# Noise above this share of the time without tracing makes a measurement too rough to use.
MAX_NOISE_SHARE = 0.10

# The benchmark questions that name a topic the cache knows. It never stores the other five.
CACHED_QUESTIONS = (
    "What is Docker?",
    "How do I install Python 3.10 on Ubuntu?",
    "What are the main features of Kubernetes?",
    "How does asyncio work in Python?",
    "Describe the lifecycle of a React component.",
)

DEFAULT_OUTPUT_DIR = Path("archive/phase13/cached_answers")


@dataclass
class RunResult:
    """The numbers of one benchmark run that the comparison needs."""

    round_number: int
    ratio: Optional[float]
    requests: int
    failed: int
    traced: int
    cache_hits: int
    hit_median_ms: float
    hit_p95_ms: float
    miss_median_ms: Optional[float]
    requests_per_second: float


def setting_name(ratio: Optional[float]) -> str:
    """Returns "off" or a percentage such as "50%"."""
    return "off" if ratio is None else f"{ratio:.0%}"


def order_for_round(round_number: int) -> list[Optional[float]]:
    """Returns all settings, starting one position later in each round (see the file description)."""
    shift = round_number % len(SETTINGS)
    return list(SETTINGS[shift:] + SETTINGS[:shift])


def summarize_run(records: list[dict[str, Any]], round_number: int, ratio: Optional[float]) -> RunResult:
    """
    Turns the raw records of one run into its RunResult.

    Raises ValueError if the run cannot be trusted:
    - too few cache hits for a stable median;
    - traces that do not fit the setting, such as traces while tracing should be off. That would
      mean the gateway did not restart with the new setting, and the run measured something else.
    """
    name = f"round {round_number + 1}, tracing {setting_name(ratio)}"
    good = [r for r in records if r["status_code"] == 200 and not r.get("error")]
    hits = sorted(r["latency_ms"] for r in good if r.get("cache") == "HIT")
    misses = [r["latency_ms"] for r in good if r.get("cache") == "MISS"]
    traced = sum(1 for r in good if r.get("trace_id"))

    if len(hits) < MIN_CACHE_HITS_PER_RUN:
        raise ValueError(f"{name}: only {len(hits)} cache hits, need {MIN_CACHE_HITS_PER_RUN}")
    if ratio is None and traced > 0:
        raise ValueError(f"{name}: {traced} requests were traced, but tracing should be off")
    if ratio == 1.0 and traced != len(good):
        raise ValueError(f"{name}: only {traced} of {len(good)} requests were traced")
    if ratio is not None and traced == 0:
        raise ValueError(f"{name}: no request was traced")

    first_start = min(r["timestamp"] - r["latency_ms"] / 1000 for r in records)
    last_end = max(r["timestamp"] for r in records)
    return RunResult(
        round_number=round_number,
        ratio=ratio,
        requests=len(records),
        failed=len(records) - len(good),
        traced=traced,
        cache_hits=len(hits),
        hit_median_ms=statistics.median(hits),
        hit_p95_ms=hits[int(len(hits) * 0.95)],
        miss_median_ms=statistics.median(misses) if misses else None,
        requests_per_second=len(good) / (last_end - first_start),
    )


def measure_noise(results: list[RunResult]) -> float:
    """Returns the largest difference in median cache-hit time between two runs without tracing."""
    off_times = [r.hit_median_ms for r in results if r.ratio is None]
    if len(off_times) < 2:
        raise ValueError("At least two rounds are needed to know the noise")
    return max(off_times) - min(off_times)


def measure_overhead(results: list[RunResult], ratio: float) -> float:
    """Returns the extra milliseconds of a setting: the median of its differences to "off"."""
    off_by_round = {r.round_number: r.hit_median_ms for r in results if r.ratio is None}
    differences = [
        r.hit_median_ms - off_by_round[r.round_number] for r in results if r.ratio == ratio
    ]
    return statistics.median(differences)


def is_precise_enough(results: list[RunResult]) -> bool:
    """Returns False if the noise is above MAX_NOISE_SHARE of the usual time without tracing."""
    usual_time = statistics.median(r.hit_median_ms for r in results if r.ratio is None)
    return measure_noise(results) <= MAX_NOISE_SHARE * usual_time


def choose_ratio(results: list[RunResult]) -> Optional[float]:
    """
    Returns the highest ratio whose overhead is not above the noise.

    Returns None if there is no such ratio, or if the measurement is too rough to tell.
    """
    if not is_precise_enough(results):
        return None
    noise = measure_noise(results)
    ratios = sorted({r.ratio for r in results if r.ratio is not None}, reverse=True)
    for ratio in ratios:
        if measure_overhead(results, ratio) <= noise:
            return ratio
    return None


def format_report(results: list[RunResult], context: dict[str, Any]) -> str:
    """Writes the comparison as Markdown. Every number comes from the raw results."""
    noise = measure_noise(results)
    chosen = choose_ratio(results)
    rounds = len({r.round_number for r in results})
    lines = [
        "# Tracing overhead",
        "",
        "Generated by `scripts/measure_tracing_overhead.py --summarize-only`. Do not edit.",
        "",
        f"- Engine: {context['engine']} ({context['quantization']}), {context['concurrency']} users at once",
        f"- {rounds} rounds of {context['duration_seconds']} s per setting, measured {context['measured_on']}",
        f"- GPU: {context['gpu_name'] or 'unknown'}",
        "",
        "## Result",
        "",
        "Times are for answers from the cache, which show only the gateway's own work.",
        "",
        "| Tracing | Median (ms) | p95 (ms) | Overhead (ms) | Above noise? | Engine answers, median (ms) | Requests/s | Failed |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for ratio in SETTINGS:
        runs = [r for r in results if r.ratio == ratio]
        if not runs:
            continue
        misses = [r.miss_median_ms for r in runs if r.miss_median_ms is not None]
        overhead_text, above_text = "-", "-"
        if ratio is not None:
            overhead = measure_overhead(results, ratio)
            overhead_text = f"{overhead:+.2f}"
            above_text = "yes" if overhead > noise else "no"
        lines.append(
            f"| {setting_name(ratio)} "
            f"| {statistics.median(r.hit_median_ms for r in runs):.2f} "
            f"| {statistics.median(r.hit_p95_ms for r in runs):.2f} "
            f"| {overhead_text} | {above_text} "
            f"| {f'{statistics.median(misses):.0f}' if misses else 'N/A'} "
            f"| {statistics.median(r.requests_per_second for r in runs):.2f} "
            f"| {sum(r.failed for r in runs)} of {sum(r.requests for r in runs)} |"
        )
    if not is_precise_enough(results):
        decision = (
            f"That is more than {MAX_NOISE_SHARE:.0%} of the usual time, so this measurement is "
            "**too rough to choose a setting**."
        )
    elif chosen is None:
        decision = "Every setting costs more than the noise, so none of them is free."
    else:
        decision = f"The highest setting that is not above the noise is **{setting_name(chosen)}**."
    lines += [
        "",
        f"Noise: runs without tracing differed by up to {noise:.2f} ms from each other. {decision}",
        "",
        "## All runs",
        "",
        "| Round | Tracing | Requests | Traced | Cache hits | Median (ms) | p95 (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.round_number + 1} | {setting_name(r.ratio)} | {r.requests} | {r.traced} "
            f"| {r.cache_hits} | {r.hit_median_ms:.2f} | {r.hit_p95_ms:.2f} |"
        )
    return "\n".join(lines) + "\n"


def summarize(output_dir: Path) -> str:
    """Rebuilds the report from the files in output_dir and returns its text."""
    context = json.loads((output_dir / "runs.json").read_text(encoding="utf-8"))
    results = []
    for run in context["runs"]:
        path = output_dir / f"telemetry_{run['run_id']}.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        results.append(summarize_run(records, run["round"], run["ratio"]))
    return format_report(results, context)


async def fill_cache(orchestrator: Any, engine: str) -> None:
    """
    Asks every question until its answer comes from the cache.

    The first answer comes from the engine and is stored just after it was sent, so a second or
    third request can be needed. Raises RuntimeError if the engine fails or nothing is stored.
    """
    async with httpx.AsyncClient(timeout=180.0) as client:
        for question in CACHED_QUESTIONS:
            for _ in range(5):
                response = await client.post(
                    orchestrator.GATEWAY_URL,
                    headers={"X-API-Key": orchestrator.API_KEY},
                    json={"model": "benchmark", "engine": engine, "max_tokens": 50,
                          "messages": [{"role": "user", "content": question}]},
                )
                response.raise_for_status()
                if "[Engine error" in response.text:
                    raise RuntimeError(f"The engine '{engine}' does not answer. Is it running?")
                if response.headers.get("X-Cache") == "HIT":
                    break
                await asyncio.sleep(1.0)
            else:
                raise RuntimeError(f"The answer to '{question}' was never cached")


def restart_gateway(ratio: Optional[float]) -> None:
    """
    Restarts the gateway container with the given setting and waits until it is healthy.

    The restart also empties the cache, so every run starts from the same state. The settings are
    given as environment variables, which docker-compose.yml passes on to the gateway.
    """
    environment = dict(os.environ)
    if ratio is None:
        environment["LANDAUER_OTLP_ENDPOINT"] = ""
    else:
        environment.pop("LANDAUER_OTLP_ENDPOINT", None)
        environment["LANDAUER_TRACE_SAMPLE_RATIO"] = str(ratio)
    subprocess.run(
        ["docker", "compose", "up", "-d", "--force-recreate", "--no-deps", "--wait", "gateway"],
        check=True, env=environment, cwd=REPO_ROOT,
    )


async def run_one(args: argparse.Namespace, round_number: int, ratio: Optional[float]) -> str:
    """
    Measures one setting once and stores the raw results with a manifest.

    The manifest is the same kind that run_with_manifest.py writes (code version, settings, GPU
    and file hashes). It gets one extra field, "tracing_sample_ratio".

    Returns the run id.
    """
    import orchestrator
    import run_with_manifest as manifests

    port = os.environ.get("GATEWAY_HOST_PORT", "8080")
    orchestrator.GATEWAY_URL = f"http://127.0.0.1:{port}/v1/chat/completions"

    restart_gateway(ratio)
    await fill_cache(orchestrator, args.engine)

    run_id = str(uuid.uuid4())
    git_commit, git_dirty = manifests.get_git_info()
    started_at = datetime.now(timezone.utc).isoformat()
    telemetry = await orchestrator.run_benchmark(
        engine=args.engine, quantization=args.quantization, concurrency=args.concurrency,
        duration_seconds=args.duration, run_id=run_id, prompts=CACHED_QUESTIONS,
    )
    finished_at = datetime.now(timezone.utc).isoformat()

    output_files = {}
    for source in (Path(telemetry), Path(f"power_draw_{run_id}.log")):
        target = args.output_dir / source.name
        shutil.move(source, target)
        output_files[target.as_posix()] = manifests.hash_files([target])[target.as_posix()]

    records = [json.loads(line) for line in (args.output_dir / Path(telemetry).name).read_text(encoding="utf-8").splitlines()]
    result = summarize_run(records, round_number, ratio)
    print(f"round {round_number + 1} | tracing {setting_name(ratio):>4} | {result.requests} requests | "
          f"{result.cache_hits} cache hits | median {result.hit_median_ms:.2f} ms", flush=True)

    gpu_name, gpu_driver, cuda_version, gpu_error = manifests.get_gpu_info()
    manifest = manifests.build_manifest(
        run_id=run_id, started_at=started_at, finished_at=finished_at, engine=args.engine,
        quantization=args.quantization, concurrency=args.concurrency,
        duration_seconds=args.duration, injected_failure=None, git_commit=git_commit,
        git_dirty=git_dirty, gpu_name=gpu_name, gpu_driver=gpu_driver, cuda_version=cuda_version,
        gpu_info_error=gpu_error, output_files=output_files,
    )
    manifest["tracing_sample_ratio"] = ratio
    manifests.write_manifest(manifest, args.output_dir / "manifests")
    return run_id


async def measure(args: argparse.Namespace) -> None:
    """Runs all rounds. Stops at the first problem, because a gap would make the rounds unequal."""
    import run_with_manifest as manifests

    if (args.output_dir / "runs.json").exists():
        sys.exit(f"{args.output_dir / 'runs.json'} already exists. Move the old measurement away first.")
    manifests.verify_engine_model(args.engine)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    try:
        for round_number in range(args.rounds):
            for ratio in order_for_round(round_number):
                run_id = await run_one(args, round_number, ratio)
                runs.append({"run_id": run_id, "round": round_number, "ratio": ratio})
    finally:
        # Leave the gateway with its normal settings, also after an error.
        subprocess.run(
            ["docker", "compose", "up", "-d", "--force-recreate", "--no-deps", "--wait", "gateway"],
            check=False, cwd=REPO_ROOT,
        )

    context = {
        "engine": args.engine, "quantization": args.quantization, "concurrency": args.concurrency,
        "duration_seconds": args.duration, "gpu_name": manifests.get_gpu_info()[0],
        "measured_on": datetime.now(timezone.utc).date().isoformat(), "runs": runs,
    }
    (args.output_dir / "runs.json").write_text(
        json.dumps(context, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> None:
    """Measures (unless --summarize-only is given) and writes tracing_overhead.md."""
    parser = argparse.ArgumentParser(description="Measure what request tracing costs.")
    parser.add_argument("--engine", default="llamacpp_local", help="Engine to benchmark.")
    parser.add_argument("--quantization", default="gguf_q4", help="Quantization label.")
    parser.add_argument("--concurrency", type=int, default=10, help="Users at once.")
    parser.add_argument("--duration", type=int, default=10, help="Seconds per run.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Result folder.")
    parser.add_argument("--rounds", type=int, default=4, help="Times each setting is measured.")
    parser.add_argument("--summarize-only", action="store_true", help="Only rebuild the report.")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    if not args.summarize_only:
        if args.rounds < 2:
            parser.error("--rounds must be at least 2, otherwise the noise is unknown")
        from ci_smoke import load_env_file  # same folder as this script
        load_env_file()
        asyncio.run(measure(args))

    report = summarize(args.output_dir)
    (args.output_dir / "tracing_overhead.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
