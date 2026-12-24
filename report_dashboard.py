"""
report_dashboard.py
===================
Builds report.html, the interactive page that shows the benchmark results.

How it works:
1. build_dashboard_data() collects everything the page needs into one plain dictionary:
   when each request started and finished, the energy each run used, the engines' real
   answers, the cache log, and the full result tables.
2. render_dashboard() puts that dictionary, as JSON, into dashboard/template.html together
   with the styles, the script and the font. The result is one file that needs no server and
   no internet connection.

All calculations happen here in Python, where they can be tested. The JavaScript in
dashboard/app.js only draws the numbers and moves things around.

A value that was never measured is passed on as None, and the page says so in words. It is
never replaced by zero, because zero would read as a real (and very good) result.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Callable, Optional

from pricing import POWER_SAMPLE_INTERVAL_SECONDS, PricingConfig, read_power_samples


ASSET_DIR = Path(__file__).resolve().parent / "dashboard"

# Names shown to readers. An engine that is missing here is shown under its own id.
ENGINE_NAMES = {
    "vllm_local": "vLLM",
    "llamacpp_local": "llama.cpp",
    "custom_runtime": "Custom runtime",
    "colab_cloud": "Colab",
}

# These engines ran on another machine. The power log only covers the local laptop GPU, so an
# energy figure for them would describe an idle laptop and not the engine.
REMOTE_ENGINES = {"colab_cloud"}

# The longest answers are about 800 characters. The page compares the start of each answer.
MAX_ANSWER_CHARACTERS = 480
MAX_QUESTION_CHARACTERS = 160

# A run's first and last cache lookups can be logged slightly outside its request times.
CACHE_WINDOW_MARGIN_SECONDS = 0.5

Record = dict[str, Any]


def _shorten(text: str, limit: int) -> str:
    """Returns text unchanged if it fits in limit characters, otherwise cuts it and adds '…'."""
    clean_text = text.strip()
    if len(clean_text) <= limit:
        return clean_text
    return clean_text[: limit - 1].rstrip() + "…"


def read_json_lines(path: Path) -> list[Record]:
    """
    Reads a file that holds one JSON object per line.

    Returns an empty list if the file does not exist, because some result files are optional
    (for example, no cache log is written when the cache is off). A damaged line raises
    json.JSONDecodeError, so broken data is noticed instead of quietly left out.
    """
    if not path.is_file():
        return []
    rows: list[Record] = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def replay_times(records: list[Record]) -> tuple[list[int], float]:
    """
    Works out when every request of one run started and finished.

    orchestrator.py writes a record at the moment a request ends, so "timestamp" is the finish
    time. The start time is that moment minus the request's latency.

    Returns:
    - A flat list [start, finish, start, finish, ...] in whole milliseconds since the first
      request began, ordered by start time. A flat list keeps the page small: one run has more
      than 1,600 requests.
    - The length of the run in seconds, from the first start to the last finish.
    """
    spans: list[tuple[float, float]] = []
    for record in records:
        finish = record["timestamp"]
        start = finish - record["latency_ms"] / 1000
        spans.append((start, finish))
    spans.sort()

    run_start = spans[0][0]
    run_end = max(finish for _, finish in spans)
    times: list[int] = []
    for start, finish in spans:
        times.append(round((start - run_start) * 1000))
        times.append(round((finish - run_start) * 1000))
    return times, run_end - run_start


def count_cache_hits(records: list[Record], cache_events: list[Record]) -> Optional[int]:
    """
    Counts how many requests of one run were answered from the semantic cache.

    The cache log has a time but no run id, so events are matched to a run by time. The
    benchmark runs never overlapped, and every request makes exactly one cache lookup. That
    gives a check: if the number of events inside the run's time window differs from its number
    of requests, the match cannot be trusted and None ("unknown") is returned.
    """
    window_start = min(r["timestamp"] - r["latency_ms"] / 1000 for r in records)
    window_end = max(r["timestamp"] for r in records)
    window_start -= CACHE_WINDOW_MARGIN_SECONDS
    window_end += CACHE_WINDOW_MARGIN_SECONDS

    events_in_run = [e for e in cache_events if window_start <= e["timestamp"] <= window_end]
    if len(events_in_run) != len(records):
        return None
    return sum(1 for event in events_in_run if event["hit"])


def _divide(amount: Optional[float], count: float) -> Optional[float]:
    """Returns amount / count, or None when amount is unknown or count is zero."""
    if amount is None or count == 0:
        return None
    return amount / count


def build_run(
    row: Record,
    records: list[Record],
    cache_events: list[Record],
    input_dir: Path,
    tokens_per_request: int,
    is_error: Callable[[Record], bool],
) -> Record:
    """
    Builds the page data for one benchmark setup: an engine at one number of users.

    Inputs:
    - row: The matching row from compute_dashboard_1(), which already holds the cost.
    - records: The telemetry records of that setup.
    - cache_events: The whole semantic cache log.
    - input_dir: Folder with the power_draw_<run_id>.log files.
    - tokens_per_request: Tokens assumed for each successful request.
    - is_error: Decides whether a record is a failed request.

    Key logic:
    - Speed is all tokens divided by the length of the run. This is what the whole system
      delivered. Averaging the speed of single requests would give a wrong picture, because a
      cached answer takes milliseconds and would count as thousands of tokens per second.
    - Every figure exists twice: for all answers, and for answers the engine generated itself
      ("engine..."), where cached answers are left out.

    A setup that was measured in several runs has no single timeline, so its replay and its
    time-based figures are None.
    """
    run_ids = {record["run_metadata"].get("run_id") for record in records}
    successful = [record for record in records if not is_error(record)]
    tokens = len(successful) * tokens_per_request

    times: Optional[list[int]] = None
    seconds: Optional[float] = None
    joules: Optional[float] = None
    watts: Optional[float] = None
    cache_hits: Optional[int] = None

    if len(run_ids) == 1:
        times, seconds = replay_times(records)
        cache_hits = count_cache_hits(records, cache_events)
        power_log = input_dir / f"power_draw_{next(iter(run_ids))}.log"
        samples = read_power_samples(power_log) if power_log.is_file() else []
        if samples and row["engine"] not in REMOTE_ENGINES:
            joules = sum(samples) * POWER_SAMPLE_INTERVAL_SECONDS
            watts = sum(samples) / len(samples)

    cost_per_1k = row["cost_per_1k_tokens"]
    if row["engine"] in REMOTE_ENGINES:
        cost_per_1k = None
    cost_per_million = None if cost_per_1k is None else cost_per_1k * 1000

    engine_tokens: Optional[int] = None
    engine_cost_per_million: Optional[float] = None
    if cache_hits is not None:
        engine_tokens = (len(successful) - cache_hits) * tokens_per_request
        if cost_per_million is not None and engine_tokens > 0:
            engine_cost_per_million = cost_per_million * tokens / engine_tokens

    return {
        "engine": row["engine"],
        "name": ENGINE_NAMES.get(row["engine"], row["engine"]),
        "users": row["concurrency"],
        "requests": len(records),
        "cacheHits": cache_hits,
        "seconds": seconds,
        "watts": watts,
        "remote": row["engine"] in REMOTE_ENGINES,
        "firstWordP95": row["p95_ttft"],
        "times": times,
        "all": {
            "joulesPerToken": _divide(joules, tokens),
            "tokensPerSecond": None if not seconds else tokens / seconds,
            "costPerMillion": cost_per_million,
        },
        "engineOnly": {
            "joulesPerToken": None if engine_tokens is None else _divide(joules, engine_tokens),
            "tokensPerSecond": None if not seconds or engine_tokens is None else engine_tokens / seconds,
            "costPerMillion": engine_cost_per_million,
        },
    }


def build_quality(drift_rows: list[Record], dashboard_3: Optional[Record]) -> Optional[Record]:
    """
    Groups the quality test by question, so the engines' answers can be read side by side.

    Every engine answered the same questions as an uncompressed reference model. The score is
    the similarity in meaning between the two answers, where 1 means the same.

    Questions are ordered from the best to the worst average score of the valid engines. An
    engine that compute_dashboard_3() marked as invalid keeps its answers but gets no score,
    because its broken output is a bug and not a result about quality.

    Returns None if there is no quality data.
    """
    if not drift_rows or not dashboard_3:
        return None

    engines = []
    invalid_engines = set()
    for summary in dashboard_3["rows"]:
        engines.append({
            "id": summary["engine"],
            "name": ENGINE_NAMES.get(summary["engine"], summary["engine"]),
            "invalid": summary["is_invalid"],
            "mean": None if summary["is_invalid"] else summary["mean_cosine"],
        })
        if summary["is_invalid"]:
            invalid_engines.add(summary["engine"])
    # Valid engines come first, because the first answers are the ones people compare.
    engines.sort(key=lambda engine: engine["invalid"])

    questions: dict[str, Record] = {}
    for row in drift_rows:
        question = questions.setdefault(row["prompt_id"], {
            "question": _shorten(row["prompt"], MAX_QUESTION_CHARACTERS),
            "reference": _shorten(row["reference_output"], MAX_ANSWER_CHARACTERS),
            "answers": {},
        })
        score = None if row["engine"] in invalid_engines else row["cosine_similarity"]
        question["answers"][row["engine"]] = {
            "text": _shorten(row["candidate_output"], MAX_ANSWER_CHARACTERS),
            "score": score,
        }

    def average_score(question: Record) -> float:
        scores = [a["score"] for a in question["answers"].values() if a["score"] is not None]
        return sum(scores) / len(scores) if scores else -1.0

    return {
        "threshold": dashboard_3["threshold"],
        "engines": engines,
        "questions": sorted(questions.values(), key=average_score, reverse=True),
    }


def build_cache(
    cache_events: list[Record],
    semantic: Optional[Record],
    prefix: Optional[Record],
) -> Optional[Record]:
    """
    Prepares the cache log for drawing one dot per question.

    "order" holds one character per lookup in the order they happened: "1" for an answer that
    came from the cache and "0" for one the engine had to generate.

    Returns None if the semantic cache was never used.
    """
    if not cache_events or not semantic:
        return None
    ordered_events = sorted(cache_events, key=lambda event: event["timestamp"])
    return {
        "order": "".join("1" if event["hit"] else "0" for event in ordered_events),
        "hits": semantic["hit_count"],
        "total": semantic["total_lookups"],
        "hitMilliseconds": semantic["mean_hit_latency_ms"],
        "prefix": None if not prefix else {
            "hits": prefix["hit_count"],
            "total": prefix["total_requests"],
            "tokensSaved": prefix["mean_tokens_saved_per_hit"],
        },
    }


def build_dashboard_data(
    *,
    input_dir: Path,
    records: list[Record],
    dashboard_1: list[Record],
    dashboard_2_semantic: Optional[Record],
    dashboard_2_prefix: Optional[Record],
    dashboard_3: Optional[Record],
    dashboard_4: Record,
    drift_rows: list[Record],
    tables: list[Record],
    series: list[Record],
    pricing: PricingConfig,
    tokens_per_request: int,
    generated_at: str,
    is_error: Callable[[Record], bool],
) -> Record:
    """
    Collects everything the page shows into one dictionary that can be written as JSON.

    generate_report.py passes in the results it has already calculated, so report.md and
    report.html always describe the same numbers. Only what the Markdown report does not need
    is worked out here: the replay, the energy per token and the answers side by side.

    Errors: raises ValueError if a power log has an unreadable line, and json.JSONDecodeError
    if the cache log is damaged.
    """
    cache_events = read_json_lines(input_dir / "semantic_cache_events.jsonl")

    records_by_setup: dict[tuple[str, str, int], list[Record]] = {}
    for record in records:
        metadata = record["run_metadata"]
        setup = (
            metadata.get("engine", "unknown"),
            metadata.get("quantization", "unknown"),
            metadata.get("concurrency", 0),
        )
        records_by_setup.setdefault(setup, []).append(record)

    runs = []
    for row in dashboard_1:
        setup = (row["engine"], row["quantization"], row["concurrency"])
        runs.append(build_run(
            row, records_by_setup[setup], cache_events, input_dir, tokens_per_request, is_error
        ))

    return {
        "generated": generated_at,
        "currency": pricing.currency,
        "tokensPerRequest": tokens_per_request,
        "runs": runs,
        "quality": build_quality(drift_rows, dashboard_3),
        "cache": build_cache(cache_events, dashboard_2_semantic, dashboard_2_prefix),
        "targetSeconds": dashboard_4["overall"]["slo_target"],
        "tables": tables,
        "series": series,
    }


def render_dashboard(data: Record) -> str:
    """
    Puts the data, styles, script and font into the template and returns the finished page.

    The data contains text written by other people and by the engines. "<" is therefore written
    as "\\u003c", which is the same character to a JSON reader. Without that, an answer that
    contains "</script>" would end the data block early and could run as code in the page.

    Errors: raises ValueError if a number in the data is NaN or infinite, because browsers
    cannot read those in JSON.
    """
    data_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    font_bytes = (ASSET_DIR / "InstrumentSans.woff2").read_bytes()

    parts = {
        "/*STYLES*/": (ASSET_DIR / "styles.css").read_text(encoding="utf-8"),
        "/*SCRIPT*/": (ASSET_DIR / "app.js").read_text(encoding="utf-8"),
        "FONT_BASE64": base64.b64encode(font_bytes).decode("ascii"),
        # Inserted last, so that text inside the data can never be mistaken for a placeholder.
        "DATA_JSON": data_json.replace("<", "\\u003c"),
    }
    page = (ASSET_DIR / "template.html").read_text(encoding="utf-8")
    for placeholder, content in parts.items():
        page = page.replace(placeholder, content, 1)
    return page
