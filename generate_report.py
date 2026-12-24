# HOW TO RUN (PowerShell):
#   python generate_report.py > report.md 2>$null
#   start report.html
#
# This generates both report.md (Markdown) and report.html (visual dashboard).
# Open report.html in any browser to see the full styled dashboard.
"""
generate_report.py
==================
Phase 8a — Comparison Dashboard Report Generator.

Reads all telemetry_*.jsonl files in the current directory, then writes a
Markdown report to stdout.  Run with:

    python generate_report.py > report.md

Dashboards implemented here:
  - Dashboard 1: Compute Engine & Quantization Matrix
  - Dashboard 2: Semantic Cache & Prefix Cache Efficiency
  - Dashboard 3: Quantization Quality Drift (reads drift_eval_results.jsonl
    only - produced separately by drift_eval.py, never by this script)
  - Dashboard 4: SLA / Error Budget (premium tier only)
  - Appendix A1 + A2: KV fragmentation and batch-size time-series from docs/proof

Dashboard 1 also reports the electricity cost per 1,000 output tokens. The energy comes
from the power_draw_<run_id>.log files next to the telemetry, and the price per kWh comes
from config/pricing.yaml (change it with --pricing).

report.html is built by report_dashboard.py from the same results.

Needs the repo's own pricing.py, which uses pydantic and PyYAML. Everything else is stdlib.
"""

import argparse
import glob
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from pricing import default_pricing_path, load_pricing, read_power_samples, run_energy_cost
from report_dashboard import build_dashboard_data, read_json_lines, render_dashboard


# orchestrator.py sends every benchmark request with max_tokens=50 and telemetry does not
# record how many tokens came back. Throughput and cost both assume a successful request
# produced exactly this many tokens, so they must share one number.
BENCHMARK_TOKENS_PER_REQUEST = 50


# Data note shown under Dashboard 1 (documentation only - no numbers computed here).
LLAMACPP_NOTE = (
    "llamacpp_local ran with OLLAMA_NUM_PARALLEL=1 (n_slots=1, confirmed from the Ollama "
    "server.log), so at concurrency 50 requests were served one at a time and queued behind "
    "each other. This explains its 91.4 s p95 TTFT at concurrency 50. During a separate "
    "diagnostic rerun (its data is not included in this report), VRAM stayed flat at about "
    "2.6 of 6.1 GB and GPU utilization was 85-94%, which rules out memory pressure. vLLM uses "
    "continuous batching, which is why vllm_local stayed under 0.5 s. All table values above "
    "come from the original benchmark runs; none were re-measured."
)

# Dashboard 3 settings.
DRIFT_RESULTS_PATH = "drift_eval_results.jsonl"
DRIFT_LOW_SIMILARITY = 0.80
DRIFT_NOTES = [
    (
        "Reference = Qwen/Qwen2.5-1.5B-Instruct in fp16 (transformers, greedy decoding, max 128 new "
        "tokens). Every engine answered the same 20 drift_eval prompts (first user turn) with "
        "temperature 0 and max 128 tokens. Cosine = similarity between all-MiniLM-L6-v2 embeddings "
        "of the reference answer and the engine's answer: it measures closeness in meaning, not "
        "correctness. p5 uses the nearest-rank method (index int(N*0.05) of the ascending list). "
        "Engines that could not run on the test machine are not listed. "
        "Source: drift_eval_results.jsonl (written by drift_eval.py)."
    ),
    (
        "custom_runtime invalidity: custom_runtime outputs are marked INVALID / not scored ("
        "corrupted output, suspected engine bug — see note), excluded from the comparison. The output "
        "degenerates into repeated tokens (such as 'haveot', 'tootot', 'havehavehave...', and chained commas), "
        "and a control run with the prefix cache off was also corrupted. Because the degradation is suspected "
        "to be runtime engine malfunction rather than standard 4-bit quantization error, its score must not read as a "
        "quantization-quality result."
    ),
    (
        "Metric limits: MiniLM cosine similarity penalizes length differences (the prompt where every "
        "engine answered only 'True' scored 0.046); n=20, so each prompt is 5% of a mean."
    ),
    (
        "Configuration parity: Confirmed that the fp16 reference and all candidate engines used the exact "
        "same chat template (Qwen2.5 chat template), no extra system prompt beyond the default "
        "('You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'), and the same max_tokens=128."
    ),
]
DRIFT_NOTE = DRIFT_NOTES[0]


# ---------------------------------------------------------------------------
# STEP 1 — Load telemetry
# ---------------------------------------------------------------------------

def load_telemetry(directory):
    """
    Finds every telemetry_*.jsonl file in `directory`, reads each line as a
    JSON record, and keeps only records where run_metadata.agent_enabled is
    False (the pure-infrastructure baseline; agent-assisted records come in a
    later phase).

    Returns a flat list of record dicts.
    Also prints a short summary so you can see what was loaded.
    """
    pattern = os.path.join(directory, "telemetry_*.jsonl")
    files = sorted(glob.glob(pattern))

    all_records = []
    skipped = 0

    for filepath in files:
        with open(filepath, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue

                meta = record.get("run_metadata", {})
                # Keep only the agent_enabled=False baseline runs.
                if meta.get("agent_enabled") is False:
                    all_records.append(record)
                else:
                    skipped += 1

    print(
        f"[load_telemetry] {len(files)} files found. "
        f"{len(all_records)} records kept (agent_enabled=False). "
        f"{skipped} records skipped (agent_enabled=True or bad JSON).",
        file=sys.stderr,
        flush=True,
    )
    return all_records


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _p95(values):
    """
    Returns the 95th-percentile value from a list of numbers.
    Uses nearest-rank method: sorts the list and picks index int(N * 0.95).
    Returns None for an empty list.
    """
    if not values:
        return None
    sorted_vals = sorted(values)
    idx = int(len(sorted_vals) * 0.95)
    # Clamp to last valid index in case of rounding.
    idx = min(idx, len(sorted_vals) - 1)
    return sorted_vals[idx]


def _mean(values):
    """Returns the arithmetic mean, or None for an empty list."""
    if not values:
        return None
    return statistics.mean(values)


def _is_error(record):
    """
    True if a telemetry record is a failed request.

    A streaming request that times out still records status_code 200 (the
    response headers arrived) but carries a non-empty "error" field such as
    "ReadTimeout", so status_code alone under-counts failures.
    """
    return record.get("status_code") != 200 or bool(record.get("error"))


# ---------------------------------------------------------------------------
# STEP 2 — Dashboard 1: Compute Engine & Quantization Matrix
# ---------------------------------------------------------------------------

def compute_run_costs(input_dir, pricing):
    """
    Works out what the electricity for each benchmark run cost.

    Every power_draw_<run_id>.log in input_dir belongs to one run. Its measured watts are
    converted to energy and multiplied by the price per kWh in pricing.

    Returns a dict of run_id -> cost in pricing.currency. A run whose log says power was not
    measured is left out, so the report shows "N/A" for it instead of a cost of zero.

    Raises ValueError (from read_power_samples) if a log has an unreadable line.
    """
    run_costs = {}
    for log_path in sorted(Path(input_dir).glob("power_draw_*.log")):
        run_id = log_path.stem.removeprefix("power_draw_")
        samples = read_power_samples(log_path)
        if samples:
            run_costs[run_id] = run_energy_cost(samples, pricing.electricity_rate_per_kwh)
        else:
            print(f"[compute_run_costs] {log_path} has no power readings.", file=sys.stderr, flush=True)
    return run_costs


def _cost_per_1k_tokens(group, successful_count, run_costs):
    """
    Returns the electricity cost of 1,000 output tokens for one Dashboard 1 row, or None.

        tokens = successful requests * BENCHMARK_TOKENS_PER_REQUEST
        cost per 1,000 tokens = total cost of the row's runs / tokens * 1000

    group is every record in the row, including failed ones. Failed requests add no tokens,
    but the GPU still used power during them, so the full energy of each run is counted.

    Returns None (shown as "N/A") when the answer is unknown: no request succeeded, or at
    least one run in the row has no measured power. Using only the measured runs would divide
    part of the energy by all of the tokens and make the row look too cheap.
    """
    # Many records share one run, so collect distinct ids to count each run's energy once.
    run_ids = {record["run_metadata"].get("run_id") for record in group}
    every_run_was_measured = all(run_id in run_costs for run_id in run_ids)
    if successful_count == 0 or not every_run_was_measured:
        return None

    total_cost = sum(run_costs[run_id] for run_id in sorted(run_ids))
    total_tokens = successful_count * BENCHMARK_TOKENS_PER_REQUEST
    return total_cost / total_tokens * 1000


def compute_dashboard_1(records, run_costs=None):
    """
    Groups records by (engine, quantization, concurrency) and computes:
      - mean_ttft        : mean of client_ttft_seconds (200-status records only)
      - p95_ttft         : 95th percentile of client_ttft_seconds
      - mean_latency_ms  : mean of latency_ms
      - p95_latency_ms   : 95th percentile of latency_ms
      - est_throughput   : mean of (50 / (latency_ms / 1000))
                           50 = BENCHMARK_TOKENS_PER_REQUEST
      - error_rate       : fraction of error records (see _is_error: status_code != 200
                           or a non-empty "error" field)
      - request_count    : total records in the group
      - cost_per_1k_tokens : electricity cost of 1,000 output tokens, or None if unknown
                           (see _cost_per_1k_tokens)

    run_costs is the dict from compute_run_costs(). Without it every cost is None.

    Returns a list of dicts sorted by engine, quantization, concurrency.
    """
    if run_costs is None:
        run_costs = {}

    # Collect records into buckets keyed by (engine, quant, concurrency).
    buckets = {}
    for rec in records:
        meta = rec.get("run_metadata", {})
        key = (
            meta.get("engine", "unknown"),
            meta.get("quantization", "unknown"),
            meta.get("concurrency", 0),
        )
        if key not in buckets:
            buckets[key] = []
        buckets[key].append(rec)

    rows = []
    for key in sorted(buckets.keys()):
        engine, quant, concurrency = key
        group = buckets[key]
        request_count = len(group)

        # Split into successful (200) and failed records.
        ok_records = [r for r in group if not _is_error(r)]
        error_count = request_count - len(ok_records)
        error_rate = error_count / request_count if request_count > 0 else 0.0

        if ok_records:
            # client_ttft_seconds is only present on records that received at
            # least one byte — filter further in case a 200 arrived with no body.
            ttft_values = [
                r["client_ttft_seconds"]
                for r in ok_records
                if "client_ttft_seconds" in r
            ]
            latency_values = [r["latency_ms"] for r in ok_records]
            # Throughput estimate: max_tokens / wall-clock seconds.
            throughput_values = [
                BENCHMARK_TOKENS_PER_REQUEST / (r["latency_ms"] / 1000)
                for r in ok_records
                if r["latency_ms"] > 0
            ]
        else:
            ttft_values = []
            latency_values = []
            throughput_values = []

        rows.append({
            "engine": engine,
            "quantization": quant,
            "concurrency": concurrency,
            "request_count": request_count,
            "mean_ttft": _mean(ttft_values),
            "p95_ttft": _p95(ttft_values),
            "mean_latency_ms": _mean(latency_values),
            "p95_latency_ms": _p95(latency_values),
            "throughput_50tok_tps": _mean(throughput_values),
            "cost_per_1k_tokens": _cost_per_1k_tokens(group, len(ok_records), run_costs),
            "error_rate": error_rate,
        })

    return rows


# ---------------------------------------------------------------------------
# STEP 3 — Dashboard 4: SLA / Error Budget
# ---------------------------------------------------------------------------

def compute_dashboard_4(records):
    """
    Computes SLO attainment against the Phase 8 spec targets.

    SLO constants:
      PREMIUM_P95_TTFT_SLO = 1.0 s   (all benchmark traffic is premium)
      FREE_P95_TTFT_SLO    = 3.0 s   (cannot be evaluated — no free-tier data)

    Returns a dict with:
      - overall  : overall attainment across all 200-status records
      - by_group : per-(engine, quant, concurrency) breakdown
    """
    # SLO targets — Phase 8 spec.
    PREMIUM_P95_TTFT_SLO = 1.0   # seconds
    FREE_P95_TTFT_SLO = 3.0      # seconds  (kept for documentation only)

    ok_records = [r for r in records if not _is_error(r)]
    all_ttft = [
        r["client_ttft_seconds"]
        for r in ok_records
        if "client_ttft_seconds" in r
    ]

    overall_p95 = _p95(all_ttft)
    slo_met = (overall_p95 is not None and overall_p95 <= PREMIUM_P95_TTFT_SLO)

    # A p95 target allows 5% of requests to be slower than the target. That 5% is the error
    # budget. The share used is not capped: 200% means twice as many slow requests as allowed.
    allowed_slow_share = 0.05
    slow_share = None
    error_budget_consumed = None
    if all_ttft:
        slow_count = sum(1 for ttft in all_ttft if ttft > PREMIUM_P95_TTFT_SLO)
        slow_share = slow_count / len(all_ttft)
        error_budget_consumed = slow_share / allowed_slow_share

    overall = {
        "sample_count": len(all_ttft),
        "observed_p95_ttft": overall_p95,
        "slo_target": PREMIUM_P95_TTFT_SLO,
        "slo_met": slo_met,
        "allowed_slow_share": allowed_slow_share,
        "slow_share": slow_share,
        "error_budget_consumed": error_budget_consumed,
        "free_tier_note": (
            f"Free-tier SLO (p95 TTFT < {FREE_P95_TTFT_SLO}s) cannot be evaluated "
            "— all benchmark traffic was sent as premium tier."
        ),
    }

    # Per-combination breakdown (reuse the same grouping as Dashboard 1).
    buckets = {}
    for rec in ok_records:
        meta = rec.get("run_metadata", {})
        key = (
            meta.get("engine", "unknown"),
            meta.get("quantization", "unknown"),
            meta.get("concurrency", 0),
        )
        if key not in buckets:
            buckets[key] = []
        if "client_ttft_seconds" in rec:
            buckets[key].append(rec["client_ttft_seconds"])

    by_group = []
    for key in sorted(buckets.keys()):
        engine, quant, concurrency = key
        values = buckets[key]
        p95 = _p95(values)
        by_group.append({
            "engine": engine,
            "quantization": quant,
            "concurrency": concurrency,
            "p95_ttft": p95,
            "slo_target": PREMIUM_P95_TTFT_SLO,
            "slo_met": (p95 is not None and p95 <= PREMIUM_P95_TTFT_SLO),
        })

    return {"overall": overall, "by_group": by_group}


# ---------------------------------------------------------------------------
# STEP 4 — Appendix
# ---------------------------------------------------------------------------

def compute_appendix(proof_dir):
    """
    Reads two proof files from docs/proof/ and builds time-series tables.

    A1: KV Fragmentation Over Time
        Source: stage4_block_reuse_and_fragmentation.jsonl
        Keeps records where event == "kv_cache_stats".

    A2: Batch Size Over Time
        Source: stage3_staggered_realtraffic_batch_events.jsonl
        Keeps records that have a "tokens_processed" field.

    Returns a dict with keys "a1" and "a2", each a list of row dicts.
    """
    # --- A1: KV fragmentation ---
    frag_path = Path(proof_dir) / "stage4_block_reuse_and_fragmentation.jsonl"
    a1_rows = []
    if frag_path.exists():
        with open(frag_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Only keep the kv_cache_stats events.
                if rec.get("event") == "kv_cache_stats":
                    a1_rows.append({
                        "timestamp": rec.get("timestamp"),
                        "allocated_blocks": rec.get("allocated_blocks"),
                        "free_blocks": rec.get("free_blocks"),
                        "fragmentation_ratio": rec.get("fragmentation_ratio"),
                    })
    else:
        print(f"[compute_appendix] WARNING: {frag_path} not found — A1 will be empty.", file=sys.stderr)

    # --- A2: Batch size over time ---
    batch_path = Path(proof_dir) / "stage3_staggered_realtraffic_batch_events.jsonl"
    a2_rows = []
    if batch_path.exists():
        with open(batch_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Batch-step records always have "tokens_processed".
                if "tokens_processed" in rec:
                    a2_rows.append({
                        "timestamp": rec.get("timestamp"),
                        "active_requests": len(rec.get("active_requests", [])),
                        "tokens_processed": rec.get("tokens_processed"),
                    })
    else:
        print(f"[compute_appendix] WARNING: {batch_path} not found — A2 will be empty.", file=sys.stderr)

    return {"a1": a1_rows, "a2": a2_rows}


# ---------------------------------------------------------------------------
# STEP 5 — Format Markdown
# ---------------------------------------------------------------------------

def _fmt(value, fmt_spec=".3f", missing="N/A"):
    """Format a float, returning `missing` if value is None."""
    if value is None:
        return missing
    return format(value, fmt_spec)


def _cost_column_title(pricing):
    """Returns the Dashboard 1 cost heading, naming the currency when pricing is known."""
    if pricing is None:
        return "Cost / 1k tok"
    return f"Cost / 1k tok ({pricing.currency})"


def _cost_note(pricing):
    """
    Explains under Dashboard 1 how the cost was calculated and what it leaves out.

    The rate, tariff and date are read from pricing, so the note always matches the numbers
    in the table even after the tariff in config/pricing.yaml is updated.
    """
    if pricing is None:
        return "Electricity cost is not shown because no pricing configuration was given."
    source = pricing.rate_source
    return (
        f"Cost is GPU electricity only: the run's nvidia-smi power readings, one per second, "
        f"at {pricing.electricity_rate_per_kwh:.2f} {pricing.currency} per kWh "
        f"({source.supplier}, {source.tariff}, effective {source.effective_from}). "
        f"It assumes {BENCHMARK_TOKENS_PER_REQUEST} tokens per successful request and includes the "
        "energy used by failed requests. Requests answered by the semantic cache (hit rate in "
        "Dashboard 2A) also count as tokens but use almost no GPU energy, so generating tokens "
        "on the engine alone costs more than shown. The colab_cloud cost covers only the local laptop GPU; "
        "the remote Colab GPU was not measured, so its true cost is higher."
    )


# ---------------------------------------------------------------------------
# STEP 2b — Dashboard 2A: Semantic Cache (Phase 4)
# ---------------------------------------------------------------------------

def compute_dashboard_2_semantic(events_path="semantic_cache_events.jsonl"):
    """
    Reads semantic_cache_events.jsonl — written by DeterministicSemanticCache._log_event()
    in semantic_cache.py.  Each record is one lookup attempt:

        {"timestamp": ..., "hit": bool, "similarity": float|null, "lookup_latency_ms": float}

    Computes hit rate and latency statistics across all lookups.
    Returns None if the file does not exist (formatter prints "Data not available").
    """
    path = Path(events_path)
    if not path.exists():
        print(f"[compute_dashboard_2_semantic] WARNING: {path} not found.", file=sys.stderr)
        return None

    all_latencies = []
    hit_latencies = []
    miss_latencies = []
    hit_count = 0
    miss_count = 0

    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            latency = rec.get("lookup_latency_ms")
            if latency is not None:
                all_latencies.append(latency)

            if rec.get("hit") is True:
                hit_count += 1
                if latency is not None:
                    hit_latencies.append(latency)
            else:
                miss_count += 1
                if latency is not None:
                    miss_latencies.append(latency)

    total = hit_count + miss_count
    if total == 0:
        return None

    return {
        "total_lookups": total,
        "hit_count": hit_count,
        "miss_count": miss_count,
        "hit_rate": hit_count / total,
        "mean_lookup_latency_ms": _mean(all_latencies),
        "p95_lookup_latency_ms": _p95(all_latencies),
        "mean_hit_latency_ms": _mean(hit_latencies),
        "mean_miss_latency_ms": _mean(miss_latencies),
    }


# ---------------------------------------------------------------------------
# STEP 2c — Dashboard 2B: Prefix Cache (Phase 6d)
# ---------------------------------------------------------------------------

def compute_dashboard_2_prefix(events_path="batch_events.jsonl"):
    """
    Reads batch_events.jsonl — written by BatchEngine._log_event() in
    runtime_core/batch_engine.py.  Only records that contain a "prefix_stats"
    key carry prefix cache data; all other records (kv_cache_stats events,
    batch steps without admissions) are skipped.

    Each prefix_stats entry has this confirmed schema:
        {
            "request_id": "...",
            "prefix_hit": bool,
            "prefix_blocks_reused": int,
            "prefix_tokens_saved": int,
            "arrival_time": float,
            "first_token_time": float,
            "ttft_seconds": float
        }

    Returns None if the file does not exist or contains no prefix_stats entries.
    Note: this data comes from Phase 6d custom-runtime traffic only.
    """
    path = Path(events_path)
    if not path.exists():
        print(f"[compute_dashboard_2_prefix] WARNING: {path} not found.", file=sys.stderr)
        return None

    # Flatten all prefix_stats sub-objects into one list.
    entries = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for entry in rec.get("prefix_stats", []):
                entries.append(entry)

    if not entries:
        print(
            "[compute_dashboard_2_prefix] WARNING: no prefix_stats entries found.",
            file=sys.stderr,
        )
        return None

    hit_entries = [e for e in entries if e.get("prefix_hit") is True]
    miss_entries = [e for e in entries if e.get("prefix_hit") is False]

    total = len(entries)
    hit_count = len(hit_entries)
    miss_count = len(miss_entries)

    tokens_saved = [e["prefix_tokens_saved"] for e in hit_entries if "prefix_tokens_saved" in e]
    ttft_hits = [e["ttft_seconds"] for e in hit_entries if e.get("ttft_seconds") is not None]
    ttft_misses = [e["ttft_seconds"] for e in miss_entries if e.get("ttft_seconds") is not None]

    mean_ttft_hit = _mean(ttft_hits)
    mean_ttft_miss = _mean(ttft_misses)

    # TTFT reduction: how much faster are cache hits vs cold misses?
    if mean_ttft_hit is not None and mean_ttft_miss is not None and mean_ttft_miss > 0:
        ttft_reduction_pct = (mean_ttft_miss - mean_ttft_hit) / mean_ttft_miss * 100
    else:
        ttft_reduction_pct = None

    return {
        "total_requests": total,
        "hit_count": hit_count,
        "miss_count": miss_count,
        "hit_rate": hit_count / total if total > 0 else 0.0,
        "mean_tokens_saved_per_hit": _mean(tokens_saved),
        "mean_ttft_hit": mean_ttft_hit,
        "mean_ttft_miss": mean_ttft_miss,
        "ttft_reduction_pct": ttft_reduction_pct,
    }


# ---------------------------------------------------------------------------
# STEP 4b — Dashboard 3: Quantization Quality Drift
# ---------------------------------------------------------------------------

def _p5(values):
    """5th percentile, nearest-rank: ascending list, index int(N * 0.05). None if empty."""
    if not values:
        return None
    sorted_vals = sorted(values)
    return sorted_vals[min(int(len(sorted_vals) * 0.05), len(sorted_vals) - 1)]


def _snippet(text, limit=70):
    """One-line, ASCII-only preview of a prompt so report output stays stable and table-safe."""
    flat = " ".join(str(text).split()).replace("|", "/")
    flat = flat.encode("ascii", "replace").decode("ascii")
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def compute_dashboard_3(results_path=DRIFT_RESULTS_PATH):
    """
    Builds Dashboard 3 purely from drift_eval_results.jsonl (no model calls).

    Per engine: prompt count, mean / min / p5 cosine similarity, how many
    prompts scored below DRIFT_LOW_SIMILARITY, and the 3 lowest-scoring prompts.
    If a (engine, prompt_id) pair appears more than once, the last record wins.

    Returns None if the file is missing or holds no usable records.
    """
    path = Path(results_path)
    if not path.exists():
        print(f"[compute_dashboard_3] {path} not found - Dashboard 3 will be empty.", file=sys.stderr, flush=True)
        return None

    latest = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            sim = rec.get("cosine_similarity")
            if not isinstance(sim, (int, float)) or not rec.get("engine"):
                continue
            latest[(rec["engine"], rec.get("prompt_id"))] = rec

    by_engine = {}
    for (engine, _), rec in latest.items():
        by_engine.setdefault(engine, []).append(rec)
    if not by_engine:
        return None

    rows = []
    for engine in sorted(by_engine):
        recs = by_engine[engine]
        sims = [r["cosine_similarity"] for r in recs]
        lowest = sorted(recs, key=lambda r: (r["cosine_similarity"], str(r.get("prompt_id"))))[:3]
        is_invalid = (engine == "custom_runtime")
        display_engine = (
            f"{engine} (INVALID – corrupted output, suspected engine bug — see note)"
            if is_invalid
            else engine
        )
        rows.append({
            "engine": engine,
            "display_engine": display_engine,
            "is_invalid": is_invalid,
            "quantization": "/".join(sorted({str(r.get("quantization", "unknown")) for r in recs})),
            "prompt_count": len(recs),
            "mean_cosine": _mean(sims),
            "min_cosine": min(sims),
            "p5_cosine": _p5(sims),
            "below_threshold": sum(1 for s in sims if s < DRIFT_LOW_SIMILARITY),
            "lowest": [
                {
                    "prompt_id": r.get("prompt_id"),
                    "cosine_similarity": r["cosine_similarity"],
                    "prompt_snippet": _snippet(r.get("prompt", "")),
                }
                for r in lowest
            ],
        })
    return {"threshold": DRIFT_LOW_SIMILARITY, "rows": rows}


# ---------------------------------------------------------------------------
# STEP 5 — Format Markdown
# ---------------------------------------------------------------------------

def format_markdown(dashboard_1, dashboard_2_semantic, dashboard_2_prefix, dashboard_4, appendix, dashboard_3=None, generated_at=None, pricing=None):
    """
    Assembles the full Markdown report string from the computed data structures.
    Returns the string (does not print it).

    pricing is the PricingConfig behind the Dashboard 1 costs. It supplies the currency and
    the tariff note; without it the cost column has no currency.
    """
    now = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = []

    # ---- Header ----
    lines += [
        "# Phase 8 — Comparison Dashboard Report",
        f"Generated: {now}",
        "",
        "> **Scope:** `agent_enabled=False` records only (baseline, no agent layer).",
        "",
    ]

    # ---- Dashboard 1 ----
    lines += [
        "## Dashboard 1: Compute Engine & Quantization Matrix",
        "",
        "| Engine | Quant | Concurrency | Requests | Mean TTFT (s) | p95 TTFT (s) |"
        " Mean Latency (ms) | p95 Latency (ms) | Throughput (50-tok) |"
        f" {_cost_column_title(pricing)} | Error Rate |",
        "|--------|-------|-------------|----------|---------------|--------------|"
        "-------------------|------------------|------------------------|---------------------|------------|",
    ]
    for row in dashboard_1:
        lines.append(
            f"| {row['engine']} "
            f"| {row['quantization']} "
            f"| {row['concurrency']} "
            f"| {row['request_count']} "
            f"| {_fmt(row['mean_ttft'])} "
            f"| {_fmt(row['p95_ttft'])} "
            f"| {_fmt(row['mean_latency_ms'], '.1f')} "
            f"| {_fmt(row['p95_latency_ms'], '.1f')} "
            f"| {_fmt(row['throughput_50tok_tps'], '.1f')} "
            f"| {_fmt(row['cost_per_1k_tokens'], '.6f')} "
            f"| {_fmt(row['error_rate'], '.1%')} |"
        )

    lines += [
        "",
        "> **Note:** ITL (inter-token latency) is not recorded in telemetry — the orchestrator"
        " only captures wall-clock TTFT (first byte) and total latency.",
        "> **Note:** Throughput is estimated as `max_tokens=50 / latency_seconds`."
        " This assumes every request generated exactly 50 tokens, which may not hold for"
        " requests that hit the EOS token early or errored.",
        f"> **Note:** {_cost_note(pricing)}",
        "> **Note:** Cache hit rate per combination is not available in telemetry records"
        " (reported separately in Dashboard 2).",
        f"> **Note:** {LLAMACPP_NOTE}",
        "",
    ]

    # ---- Dashboard 2 ----
    lines += [
        "## Dashboard 2: Semantic Cache & Prefix Cache Efficiency",
        "",
        "### 2A: Semantic Cache (Phase 4 - FAISS Dual-Lock)",
        "",
    ]
    if dashboard_2_semantic is None:
        lines += ["> **Data not available** — `semantic_cache_events.jsonl` not found.", ""]
    else:
        s = dashboard_2_semantic
        lines += [
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total Lookups | {s['total_lookups']} |",
            f"| Hit Count | {s['hit_count']} |",
            f"| Miss Count | {s['miss_count']} |",
            f"| Hit Rate | {_fmt(s['hit_rate'], '.1%')} |",
            f"| Mean Lookup Latency | {_fmt(s['mean_lookup_latency_ms'], '.2f')} ms |",
            f"| p95 Lookup Latency | {_fmt(s['p95_lookup_latency_ms'], '.2f')} ms |",
            f"| Mean Latency (Hits) | {_fmt(s['mean_hit_latency_ms'], '.2f')} ms |",
            f"| Mean Latency (Misses) | {_fmt(s['mean_miss_latency_ms'], '.2f')} ms |",
            "",
            "> Source: `semantic_cache_events.jsonl`",
            "",
        ]

    lines += [
        "### 2B: Prefix Cache (Phase 6d - KV Block Hash Reuse)",
        "",
    ]
    if dashboard_2_prefix is None:
        lines += ["> **Data not available** — `batch_events.jsonl` not found or contains no prefix_stats.", ""]
    else:
        p = dashboard_2_prefix
        lines += [
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total Requests with Prefix Data | {p['total_requests']} |",
            f"| Prefix Hit Count | {p['hit_count']} |",
            f"| Prefix Miss Count | {p['miss_count']} |",
            f"| Prefix Hit Rate | {_fmt(p['hit_rate'], '.1%')} |",
            f"| Mean Tokens Saved per Hit | {_fmt(p['mean_tokens_saved_per_hit'], '.1f')} |",
            f"| Mean TTFT (Hits) | {_fmt(p['mean_ttft_hit'], '.3f')} s |",
            f"| Mean TTFT (Misses) | {_fmt(p['mean_ttft_miss'], '.3f')} s |",
            f"| TTFT Reduction from Hits | {_fmt(p['ttft_reduction_pct'], '.1f')}% |",
            "",
            "> Source: `batch_events.jsonl` (prefix_stats sub-records)",
            "> **Note:** Prefix cache data comes from Phase 6d traffic through the"
            " custom runtime only, not from semantic cache lookups.",
            "",
        ]

    # ---- Dashboard 3 ----
    lines += [
        "## Dashboard 3: Quantization Quality Drift",
        "",
    ]
    if dashboard_3 is None:
        lines += [f"> **Data not available** - `{DRIFT_RESULTS_PATH}` not found or empty.", ""]
    else:
        lines += [
            f"| Engine | Quant | Prompts | Mean Cosine | Min Cosine | p5 Cosine | Prompts < {dashboard_3['threshold']:.2f} |",
            "|--------|-------|---------|-------------|------------|-----------|---------------|",
        ]
        for row in dashboard_3["rows"]:
            eng_lbl = row.get("display_engine", row["engine"])
            if row.get("is_invalid"):
                lines.append(
                    f"| {eng_lbl} "
                    f"| {row['quantization']} "
                    f"| {row['prompt_count']} "
                    "| not scored "
                    "| not scored "
                    "| not scored "
                    "| not scored |"
                )
            else:
                lines.append(
                    f"| {eng_lbl} "
                    f"| {row['quantization']} "
                    f"| {row['prompt_count']} "
                    f"| {_fmt(row['mean_cosine'], '.4f')} "
                    f"| {_fmt(row['min_cosine'], '.4f')} "
                    f"| {_fmt(row['p5_cosine'], '.4f')} "
                    f"| {row['below_threshold']} |"
                )
        lines += [
            "",
            "### 3 Lowest-Scoring Prompts per Engine",
            "",
            "| Engine | Rank | Prompt ID | Cosine | Prompt (first 70 chars) |",
            "|--------|------|-----------|--------|-------------------------|",
        ]
        for row in dashboard_3["rows"]:
            eng_lbl = row.get("display_engine", row["engine"])
            for rank, low in enumerate(row["lowest"], start=1):
                lines.append(
                    f"| {eng_lbl} "
                    f"| {rank} "
                    f"| {low['prompt_id']} "
                    f"| {_fmt(low['cosine_similarity'], '.4f')} "
                    f"| {low['prompt_snippet']} |"
                )
        lines.append("")
        for note in DRIFT_NOTES:
            lines.append(f"> **Note:** {note}")
        lines.append("")

    # ---- Dashboard 4 ----
    overall = dashboard_4["overall"]
    by_group = dashboard_4["by_group"]

    lines += [
        "## Dashboard 4: SLA / Error Budget",
        "",
        "### SLO Definitions",
        "",
        "| Tier    | Metric      | Target   |",
        "|---------|-------------|----------|",
        "| Premium | p95 TTFT    | <= 1.0 s |",
        "| Free    | p95 TTFT    | <= 3.0 s |",
        "",
        "### Overall Attainment (Premium Tier)",
        "",
    ]

    slo_icon = "MET" if overall["slo_met"] else "MISSED"
    lines += [
        f"- **Sample count (successful requests with TTFT):** {overall['sample_count']}",
        f"- **Observed p95 TTFT:** {_fmt(overall['observed_p95_ttft'])} s",
        f"- **SLO target:** {overall['slo_target']} s",
        f"- **SLO status:** {slo_icon}",
        f"- **Slower than the target:** {_fmt(overall['slow_share'], '.1%')} of requests"
        f" ({overall['allowed_slow_share']:.0%} allowed)",
        f"- **Error budget consumed:** {_fmt(overall['error_budget_consumed'], '.0%')}"
        " (above 100% means more slow requests than allowed)",
        "",
    ]

    lines += [
        "### Per-Combination Attainment",
        "",
        "| Engine | Quant | Concurrency | p95 TTFT (s) | SLO Target (s) | Met? |",
        "|--------|-------|-------------|--------------|----------------|------|",
    ]
    for row in by_group:
        met = "YES" if row["slo_met"] else "NO"
        lines.append(
            f"| {row['engine']} "
            f"| {row['quantization']} "
            f"| {row['concurrency']} "
            f"| {_fmt(row['p95_ttft'])} "
            f"| {row['slo_target']} "
            f"| {met} |"
        )

    lines += [
        "",
        f"> **Note:** {overall['free_tier_note']}",
        "",
    ]

    # ---- Appendix ----
    lines += [
        "## Appendix",
        "",
        "### A1: KV Fragmentation Over Time (Phase 6c proof data)",
        "",
        "| Timestamp (unix) | Allocated Blocks | Free Blocks | Fragmentation Ratio |",
        "|------------------|------------------|-------------|---------------------|",
    ]
    for row in appendix["a1"]:
        lines.append(
            f"| {_fmt(row['timestamp'], '.2f')} "
            f"| {row['allocated_blocks']} "
            f"| {row['free_blocks']} "
            f"| {_fmt(row['fragmentation_ratio'], '.4f')} |"
        )

    lines += [
        "",
        "### A2: Batch Size Over Time (Phase 6b proof data)",
        "",
        "| Timestamp (unix) | Active Requests | Tokens Processed |",
        "|------------------|-----------------|------------------|",
    ]
    for row in appendix["a2"]:
        lines.append(
            f"| {_fmt(row['timestamp'], '.2f')} "
            f"| {row['active_requests']} "
            f"| {row['tokens_processed']} |"
        )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# STEP 6 — Full tables for report.html
# ---------------------------------------------------------------------------

def build_tables(dashboard_1, dashboard_2_semantic, dashboard_2_prefix, dashboard_3, dashboard_4, pricing):
    """
    Prepares the full result tables that report.html shows in its "All numbers" sheet.

    Numbers are formatted here with the same _fmt() rules as the Markdown report, so a value
    can never be rounded differently in the two files.

    Returns a list of dicts with a title, column headings, rows of text, and notes. A table
    whose data is missing is left out. The page treats all of it as plain text, not as HTML.
    """
    tables = [{
        "title": "Speed and cost",
        "columns": [
            "Engine", "Compression", "Users", "Requests", "Mean first word (s)", "p95 first word (s)",
            "Mean time (ms)", "p95 time (ms)", "Mean speed per request (tokens/s)",
            _cost_column_title(pricing), "Errors",
        ],
        "rows": [
            [
                row["engine"], row["quantization"], str(row["concurrency"]), str(row["request_count"]),
                _fmt(row["mean_ttft"]), _fmt(row["p95_ttft"]),
                _fmt(row["mean_latency_ms"], ".1f"), _fmt(row["p95_latency_ms"], ".1f"),
                _fmt(row["throughput_50tok_tps"], ".1f"), _fmt(row["cost_per_1k_tokens"], ".6f"),
                _fmt(row["error_rate"], ".1%"),
            ]
            for row in dashboard_1
        ],
        "notes": [
            _cost_note(pricing),
            "The speed here is the average of each request's own speed. Cached answers return in "
            "milliseconds and pull it up, so it is not the speed of the whole system.",
            LLAMACPP_NOTE,
        ],
    }]

    if dashboard_2_semantic:
        cache = dashboard_2_semantic
        tables.append({
            "title": "Saved answers (semantic cache)",
            "columns": ["Measure", "Value"],
            "rows": [
                ["Questions looked up", str(cache["total_lookups"])],
                ["Answered from the cache", str(cache["hit_count"])],
                ["Sent to an engine", str(cache["miss_count"])],
                ["Hit rate", _fmt(cache["hit_rate"], ".1%")],
                ["Mean lookup time", _fmt(cache["mean_lookup_latency_ms"], ".2f") + " ms"],
                ["p95 lookup time", _fmt(cache["p95_lookup_latency_ms"], ".2f") + " ms"],
                ["Mean lookup time, hits", _fmt(cache["mean_hit_latency_ms"], ".2f") + " ms"],
                ["Mean lookup time, misses", _fmt(cache["mean_miss_latency_ms"], ".2f") + " ms"],
            ],
            "notes": [],
        })

    if dashboard_2_prefix:
        prefix = dashboard_2_prefix
        tables.append({
            "title": "Reused prompt starts (prefix cache)",
            "columns": ["Measure", "Value"],
            "rows": [
                ["Requests", str(prefix["total_requests"])],
                ["Reused a prompt start", str(prefix["hit_count"])],
                ["Did not", str(prefix["miss_count"])],
                ["Hit rate", _fmt(prefix["hit_rate"], ".1%")],
                ["Mean tokens saved per hit", _fmt(prefix["mean_tokens_saved_per_hit"], ".1f")],
                ["Mean first word, hits", _fmt(prefix["mean_ttft_hit"]) + " s"],
                ["Mean first word, misses", _fmt(prefix["mean_ttft_miss"]) + " s"],
            ],
            "notes": [
                f"The two first-word times cannot be compared fairly: only {prefix['miss_count']} "
                "request(s) did not reuse a prompt start."
            ],
        })

    if dashboard_3:
        tables.append({
            "title": "Answer quality",
            "columns": ["Engine", "Compression", "Questions", "Mean similarity", "Lowest", "p5",
                        f"Below {dashboard_3['threshold']:.2f}"],
            "rows": [_quality_table_row(row) for row in dashboard_3["rows"]],
            "notes": list(DRIFT_NOTES),
        })

    tables.append({
        "title": "First-word target",
        "columns": ["Engine", "Compression", "Users", "p95 first word (s)", "Target (s)", "Met"],
        "rows": [
            [
                row["engine"], row["quantization"], str(row["concurrency"]), _fmt(row["p95_ttft"]),
                str(row["slo_target"]), "Yes" if row["slo_met"] else "No",
            ]
            for row in dashboard_4["by_group"]
        ],
        "notes": [dashboard_4["overall"]["free_tier_note"]],
    })
    return tables


def _quality_table_row(row):
    """Returns one row of the quality table. An invalid engine shows "not scored" for every score."""
    first_cells = [row["display_engine"], row["quantization"], str(row["prompt_count"])]
    if row["is_invalid"]:
        return first_cells + ["not scored"] * 4
    return first_cells + [
        _fmt(row["mean_cosine"], ".4f"),
        _fmt(row["min_cosine"], ".4f"),
        _fmt(row["p5_cosine"], ".4f"),
        str(row["below_threshold"]),
    ]


def build_series(appendix):
    """
    Prepares the two appendix time series as line charts for report.html.

    Each point is [seconds since the first event, value]. A series without data is left out.
    """
    definitions = [
        ("a1", "fragmentation_ratio", "Wasted space in the custom runtime's memory blocks (0 to 1)"),
        ("a2", "active_requests", "Requests the custom runtime worked on together"),
    ]
    series = []
    for key, field, title in definitions:
        rows = [row for row in appendix[key] if row["timestamp"] is not None and row[field] is not None]
        if rows:
            first_time = rows[0]["timestamp"]
            points = [[round(row["timestamp"] - first_time, 3), round(row[field], 4)] for row in rows]
            series.append({"title": title, "points": points})
    return series


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    """Entry point. Loads data, computes dashboards, prints Markdown to stdout and writes report.html."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None, help="Directory containing archived inputs (reproduction mode)")
    parser.add_argument("--output-dir", default=None, help="Directory to write report.md and report.html into")
    parser.add_argument("--pricing", default=None, help="Pricing YAML file (default: config/pricing.yaml)")
    args = parser.parse_args()

    # Force stdout to UTF-8 so redirection on Windows doesn't use cp1252.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    input_dir = Path(args.input_dir) if args.input_dir else Path(".")
    output_dir = Path(args.output_dir) if args.output_dir else Path(".")
    output_dir.mkdir(parents=True, exist_ok=True)

    # A missing or invalid pricing file stops the report here instead of printing wrong costs.
    pricing = load_pricing(args.pricing if args.pricing else default_pricing_path())

    # Load all agent_enabled=False telemetry records from the input directory.
    records = load_telemetry(str(input_dir))

    # Determine generation timestamp
    if args.input_dir:
        # Reproduction mode: use deterministic timestamp derived from the inputs
        ts_values = [r["timestamp"] for r in records if "timestamp" in r]
        if ts_values:
            max_ts = max(ts_values)
            generated_at = datetime.fromtimestamp(max_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        else:
            generated_at = "2026-10-01 07:46 UTC"
    else:
        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Compute each section.
    run_costs = compute_run_costs(input_dir, pricing)
    dashboard_1 = compute_dashboard_1(records, run_costs)
    # Dashboard 2: two separate caching systems — do NOT conflate.
    dashboard_2_semantic = compute_dashboard_2_semantic(str(input_dir / "semantic_cache_events.jsonl"))
    dashboard_2_prefix = compute_dashboard_2_prefix(str(input_dir / "batch_events.jsonl"))
    # Dashboard 3 is built only from drift_eval_results.jsonl - no model calls here.
    dashboard_3 = compute_dashboard_3(str(input_dir / DRIFT_RESULTS_PATH))
    dashboard_4 = compute_dashboard_4(records)

    proof_dir = input_dir / "docs" / "proof"
    if not proof_dir.exists():
        proof_dir = Path("docs") / "proof"
    appendix = compute_appendix(str(proof_dir))

    # Format and print Markdown (unchanged behaviour).
    report = format_markdown(dashboard_1, dashboard_2_semantic, dashboard_2_prefix, dashboard_4, appendix, dashboard_3, generated_at=generated_at, pricing=pricing)
    with open(output_dir / "report.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(report)
    print(report)

    # The interactive page is built from the same results as the Markdown above.
    dashboard_data = build_dashboard_data(
        input_dir=input_dir,
        records=records,
        dashboard_1=dashboard_1,
        dashboard_2_semantic=dashboard_2_semantic,
        dashboard_2_prefix=dashboard_2_prefix,
        dashboard_3=dashboard_3,
        dashboard_4=dashboard_4,
        drift_rows=read_json_lines(input_dir / DRIFT_RESULTS_PATH),
        tables=build_tables(
            dashboard_1, dashboard_2_semantic, dashboard_2_prefix, dashboard_3, dashboard_4, pricing
        ),
        series=build_series(appendix),
        pricing=pricing,
        tokens_per_request=BENCHMARK_TOKENS_PER_REQUEST,
        generated_at=generated_at,
        is_error=_is_error,
    )
    html_content = render_dashboard(dashboard_data)
    with open(output_dir / "report.html", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html_content)
    print("report.html written", file=sys.stderr)


if __name__ == "__main__":
    main()
