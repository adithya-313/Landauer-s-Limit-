"""
scripts/build_serving_report.py
===============================
Builds serving_report.md and bench_results/summary.json from the runs in bench_results/.

No number is typed by hand. Every result is calculated again from the raw requests.jsonl of its
run, and the program stops if that does not give the numbers stored when the run was made.

summary.json holds the same numbers for programs. Phase 15 takes its tolerance from the "std"
values there: how much a result moves between two runs of the same code.

If the gateway path was faster than the direct path at some point, that needs an explanation,
because the gateway can only add work. Write it into bench_results/anomalies.yaml, with the key
that this program prints:
    "vllm_awq 1.25 ttft": "Explanation of what was investigated and found."

What the numbers mean is written by a person in bench_results/findings.md. It is copied into the
report. After new measurements, check that every sentence in it is still true.

Usage: python scripts/build_serving_report.py            writes both files
       python scripts/build_serving_report.py --check    only checks that they are up to date
Next file to read: open_loop_results.py, for how each number is calculated.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench_config import (  # noqa: E402  (the import needs the line above)
    BenchmarkConfig,
    cache_run_folder,
    is_finished,
    load_benchmark_config,
    load_plan,
    run_folder,
)
from open_loop_results import (  # noqa: E402
    RequestRecord,
    Spread,
    count_good,
    find_knee,
    median_added_ms,
    spread_of,
    summarize_run,
)
from pricing import read_power_samples  # noqa: E402
from slo import SloConfig, load_slo  # noqa: E402

PATHS = ("direct", "gateway")
MEASUREMENTS = (
    "request_throughput", "output_token_throughput", "goodput_premium", "goodput_free",
    "ttft_p50_ms", "ttft_p95_ms", "itl_p50_ms", "itl_p95_ms", "total_p50_ms", "total_p95_ms",
    "mean_power_w", "joules_per_1k_tokens",
)


class ReportError(RuntimeError):
    """The stored runs do not fit together, so no honest report can be made from them."""


class Run:
    """One finished run: its raw requests, its result and its manifest."""

    def __init__(self, folder: Path, slo: SloConfig) -> None:
        """Loads the files and checks that the stored result follows from the raw requests."""
        self.folder = folder
        self.result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        lines = (folder / "requests.jsonl").read_text(encoding="utf-8").splitlines()
        self.records = [RequestRecord(**json.loads(line)) for line in lines]

        if self.result["slo_version"] != slo.version:
            raise ReportError(
                f"{folder} was measured with SLO version {self.result['slo_version']}, but "
                f"config/slo.yaml is version {slo.version}. Measure it again."
            )
        power = read_power_samples(folder / "power_draw.log")
        recalculated = summarize_run(self.records, self.result["duration_s"], power, slo)
        for name, value in recalculated.items():
            stored = self.result[name]
            same = value == stored
            if isinstance(value, float) and isinstance(stored, float):
                same = math.isclose(value, stored, rel_tol=1e-9)
            if not same:
                raise ReportError(f"{folder}: {name} is {stored}, but the raw data gives {value}")


class Point:
    """All repetitions of one configuration, path and rate."""

    def __init__(self, runs: list[Run]) -> None:
        self.runs = runs
        self.spreads: dict[str, Optional[Spread]] = {
            name: spread_of([run.result[name] for run in runs]) for name in MEASUREMENTS
        }
        self.failed = sum(run.result["failed"] for run in runs)
        self.requests = sum(run.result["requests"] for run in runs)


def load_point(folders: list[Path], slo: SloConfig) -> Optional[Point]:
    """Returns the point, or None if any repetition is missing. Two of three are not a result."""
    if not all(is_finished(folder) for folder in folders):
        return None
    return Point([Run(folder, slo) for folder in folders])


def check_same_conditions(runs: list[Run], allow_rehearsal: bool) -> None:
    """
    Raises ReportError if the runs were not made under the same rules on the same GPU.

    A changed SLO, method or prompt file in the middle would make the runs impossible to compare,
    and nobody would see it in the tables.
    """
    if not runs:
        raise ReportError("There are no finished runs in the results folder.")
    if any(run.manifest["open_loop"]["rehearsal"] for run in runs) and not allow_rehearsal:
        raise ReportError("Some runs are rehearsals without a real engine. Delete them first.")
    if any(run.manifest["git_dirty"] for run in runs) and not allow_rehearsal:
        raise ReportError("Some runs were made with uncommitted changes. Measure them again.")

    for name in ("config/slo.yaml", "config/benchmark.yaml"):
        if len({run.manifest["config_hashes"][name] for run in runs}) != 1:
            raise ReportError(f"{name} was changed between the runs. Measure all of them again.")
    if len({run.manifest["gpu_name"] for run in runs}) != 1:
        raise ReportError("The runs were made on different GPUs.")


# ---------------------------------------------------------------------------
# Text of the report
# ---------------------------------------------------------------------------

def number(value: float) -> str:
    """Shortens a number for a table: 3 digits that matter, and no 1.23e+03 notation."""
    if value == 0:
        return "0"
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"


def cell(spread: Optional[Spread]) -> str:
    """Shows average and 95% confidence interval, for example "812 ± 31"."""
    if spread is None:
        return "not measured"
    return f"{number(spread.mean)} ± {number(spread.half_width)}"


def table(headings: list[str], rows: list[list[str]]) -> list[str]:
    """Returns the lines of a Markdown table."""
    return [
        "| " + " | ".join(headings) + " |",
        "|" + "---|" * len(headings),
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
    ]


def background_text(runs: list[Run]) -> str:
    """Says whether containers of other projects ran at the same time, and how busy they were."""
    known = [run.manifest["open_loop"]["other_containers"] for run in runs]
    loads = [entry["cpu_percent"] for entry in known if entry is not None and entry["containers"] > 0]
    if len(known) > sum(entry is not None for entry in known):
        return "- Other containers on the computer: not recorded for every run."
    if not loads:
        return "- No containers of other projects were running."
    return (
        f"- **Containers of other projects were running** during {len(loads)} of {len(runs)} runs. Just "
        f"before a run they used {number(sum(loads) / len(loads))}% of one processor core on average "
        f"and {number(max(loads))}% at most. The numbers may be a little worse than on a quiet computer."
    )


def knee_text(points: dict[float, Optional[Point]], factor: float) -> str:
    """Describes the knee of one curve, or says why there is none."""
    p95_by_rate: dict[float, float] = {}
    for rate, point in points.items():
        spread = point.spreads["total_p95_ms"] if point is not None else None
        if spread is None:
            return "not run" if point is None else "not found, all requests of a run failed"
        p95_by_rate[rate] = spread.mean
    knee, reached = find_knee(p95_by_rate, factor)
    return f"{knee:g}" if reached else f"above {knee:g} (not reached)"


def curve_table(points: dict[float, Optional[Point]]) -> list[str]:
    """One row per request rate."""
    columns = {
        "Requests/s": "request_throughput", "Goodput premium/s": "goodput_premium",
        "Goodput free/s": "goodput_free", "Tokens/s": "output_token_throughput",
        "TTFT p50 ms": "ttft_p50_ms", "TTFT p95 ms": "ttft_p95_ms", "ITL p50 ms": "itl_p50_ms",
        "ITL p95 ms": "itl_p95_ms", "Total p95 ms": "total_p95_ms",
        "J per 1,000 tokens": "joules_per_1k_tokens",
    }
    rows = []
    for rate, point in points.items():
        if point is None:
            rows.append([f"{rate:g}", *["not run"] * (len(columns) + 1)])
        else:
            values = [cell(point.spreads[name]) for name in columns.values()]
            rows.append([f"{rate:g}", *values, f"{point.failed} of {point.requests}"])
    return table(["Rate sent/s", *columns, "Failed"], rows)


def unsteady_repetitions(rates: dict[float, Optional[Point]]) -> list[str]:
    """
    Finds repetitions in which the time per token was much higher or lower than in the others.

    More than 25% away from the middle one has two possible reasons. At a low rate the computer was
    in another state, for example on battery: on 2026-12-27 it was 11 ms instead of 7 ms. Near its
    capacity, an engine that works on many requests at once gets slower the more there are, and
    their number changes with the random arrival times.
    """
    texts = []
    for rate, point in rates.items():
        values = [run.result["itl_p50_ms"] for run in point.runs] if point is not None else []
        if not values or any(value is None for value in values):
            continue
        middle = sorted(values)[len(values) // 2]
        for repetition, value in enumerate(values, start=1):
            if abs(value - middle) > 0.25 * middle:
                texts.append(f"rate {rate:g}, repetition {repetition}: {value:.1f} ms, usually {middle:.1f} ms")
    return texts


def variance_row(rate: float, path: str, point: Point) -> list[str]:
    """How much the repetitions of one point differ, as a percentage of the average."""
    texts = []
    for name in ("request_throughput", "goodput_premium", "ttft_p95_ms", "itl_p95_ms", "total_p95_ms"):
        spread = point.spreads[name]
        share = spread.relative_std if spread is not None else None
        texts.append("-" if share is None else f"{share:.1%}")
    return [f"{rate:g}", path, *texts]


def worked_example(run: Run, slo: SloConfig) -> list[str]:
    """Shows the goodput calculation of one run step by step, so anyone can repeat it."""
    worked = [r for r in run.records if r.error is None]
    limits = slo.tiers["premium"]
    in_time = sum(1 for r in worked if r.ttft_ms <= limits.ttft_ms)
    good = count_good(run.records, slo, "premium")
    duration = run.result["duration_s"]
    folder = "/".join(run.folder.parts[-4:])
    return [
        "## One goodput value, step by step",
        "",
        f"Run `{folder}`, premium limits, from its `requests.jsonl`:",
        "",
        f"1. {len(run.records)} requests were sent and {len(worked)} got an answer.",
        f"2. {in_time} of those had their first token within {limits.ttft_ms:g} ms.",
        f"3. {good} of those also had an average ITL of at most {limits.itl_ms:g} ms. These are good.",
        f"4. The run took {duration:.3f} s, so goodput is {good} / {duration:.3f} = "
        f"**{good / duration:.4g} requests/s**.",
        f"5. The benchmark tool itself reported {run.result['tool_goodput']:.4g}.",
        "",
    ]


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------

def load_curves(
    config: BenchmarkConfig, slo: SloConfig, results_dir: Path
) -> dict[str, dict[str, dict[float, Optional[Point]]]]:
    """Returns curves[configuration][path][rate]. A configuration without a plan is left out."""
    repetitions = range(1, len(config.methodology.seeds) + 1)
    curves: dict[str, dict[str, dict[float, Optional[Point]]]] = {}
    for name in config.configurations:
        plan = load_plan(results_dir, name)
        if plan is None:
            continue
        curves[name] = {
            path: {
                rate: load_point(
                    [run_folder(results_dir, name, path, rate, n) for n in repetitions], slo
                )
                for rate in plan.rates
            }
            for path in PATHS
        }
    return curves


def overhead_section(
    curves: dict[str, dict[str, dict[float, Optional[Point]]]], explanations: dict[str, str]
) -> tuple[list[str], list[str]]:
    """
    Compares both paths. Returns the lines of the section and the keys of unexplained anomalies.

    An anomaly is a negative average: the gateway path was faster. If the confidence interval
    reaches above 0, the difference is within the noise, and the text says so. It still has to be
    looked at, as the plan of Phase 14 asks for.
    """
    lines = [
        "## What the gateway itself costs",
        "",
        "The gateway path minus the direct path, for the same prompts sent at the same moments.",
        "Each value is the middle difference of all prompts, averaged over the repetitions.",
        "At high rates it also contains the time spent waiting in line, which changes from run to run.",
        "",
    ]
    rows, notes, unexplained = [], [], []
    for name, by_path in curves.items():
        for rate, direct in by_path["direct"].items():
            gateway = by_path["gateway"][rate]
            if direct is None or gateway is None:
                rows.append([name, f"{rate:g}", "not run", "not run"])
                continue
            row = [name, f"{rate:g}"]
            for measurement, short_name in (("ttft_ms", "ttft"), ("total_ms", "total")):
                spread = spread_of([
                    median_added_ms(g.records, d.records, measurement)
                    for g, d in zip(gateway.runs, direct.runs)
                ])
                row.append(cell(spread))
                if spread is None or spread.mean >= 0:
                    continue
                key = f"{name} {rate:g} {short_name}"
                within_noise = spread.mean + spread.half_width >= 0
                size = "within the noise" if within_noise else "larger than the noise"
                explanation = explanations.get(key)
                if explanation is None:
                    unexplained.append(key)
                notes.append(f"- **{key}**: {cell(spread)} ms, {size}. "
                             f"{explanation or 'NOT EXPLAINED YET.'}")
            rows.append(row)
    lines += table(["Configuration", "Rate/s", "Added to first token, ms", "Added in total, ms"], rows)
    if notes:
        lines += ["Points where the gateway path was faster, which should not happen:", "", *notes, ""]
    return lines, unexplained


def build(
    config: BenchmarkConfig, slo: SloConfig, results_dir: Path, allow_rehearsal: bool = False
) -> tuple[str, dict[str, Any], list[str]]:
    """Returns the report text, the content of summary.json and the unexplained anomalies."""
    curves = load_curves(config, slo, results_dir)
    repetitions = range(1, len(config.methodology.seeds) + 1)
    cache_points = {
        scenario: load_point([cache_run_folder(results_dir, scenario, n) for n in repetitions], slo)
        for scenario in ("cache_off", "cache_on")
    }
    all_points = [p for by_path in curves.values() for rates in by_path.values() for p in rates.values()]
    runs = [run for p in [*all_points, *cache_points.values()] if p is not None for run in p.runs]
    check_same_conditions(runs, allow_rehearsal)

    anomalies_file = results_dir / "anomalies.yaml"
    explanations: dict[str, str] = {}
    if anomalies_file.is_file():
        explanations = yaml.safe_load(anomalies_file.read_text(encoding="utf-8")) or {}

    method = config.methodology
    premium, free = slo.tiers["premium"], slo.tiers["free"]
    days = sorted({run.manifest["started_at"][:10] for run in runs})
    commits = sorted({run.manifest["git_commit"][:7] for run in runs})
    lines = [
        "# Serving report: open-loop benchmark",
        "",
        "Generated by `scripts/build_serving_report.py`. Do not edit.",
        "",
        "**Open loop:** requests arrive at a fixed average rate, whether or not earlier ones are",
        "finished, the way real users arrive. The Phase 8 dashboards (`report.md`) are closed loop:",
        "each simulated user waits for an answer first, so a slow engine gets less work. The two",
        "answer different questions. This report does not replace that one.",
        "",
        f"- GPU: {runs[0].manifest['gpu_name'] or 'none'}. Measured {' to '.join(sorted({days[0], days[-1]}))}, "
        f"code {', '.join(commits)}.",
        background_text(runs),
        f"- Tool: `vllm bench serve`, Poisson arrivals, {len(method.seeds)} repetitions with the "
        f"seeds {', '.join(map(str, method.seeds))}, {method.warmup_requests} warm-up requests "
        f"thrown away, at most {method.output_tokens} tokens per answer.",
        f"- Goodput counts requests that met both limits (SLO version {slo.version}): premium "
        f"TTFT {premium.ttft_ms:g} ms and ITL {premium.itl_ms:g} ms, free TTFT {free.ttft_ms:g} ms "
        f"and ITL {free.itl_ms:g} ms.",
        "- TTFT: time to the first token. ITL: time between later tokens. Both tiers are calculated "
        "from the same runs.",
        "- `±` is the 95% confidence interval over the repetitions.",
        "",
    ]
    findings_file = results_dir / "findings.md"
    if findings_file.is_file():
        lines += ["## What we learned", "", findings_file.read_text(encoding="utf-8").strip(), ""]
    lines += ["## Overview", ""]

    overview = []
    for name, configuration in config.configurations.items():
        row = [name, configuration.engine, configuration.quantization]
        if name not in curves:
            overview.append([*row, *["not run"] * 5])
            continue
        plan = load_plan(results_dir, name)
        assert plan is not None  # load_curves only returns configurations that have one
        gateway_points = [p for p in curves[name]["gateway"].values() if p is not None]
        best = [
            max((s.mean for p in gateway_points if (s := p.spreads[column]) is not None), default=None)
            for column in ("goodput_premium", "goodput_free")
        ]
        overview.append([
            *row, number(plan.capacity_rps),
            *(knee_text(curves[name][path], method.knee_latency_factor) for path in PATHS),
            *("not run" if value is None else number(value) for value in best),
        ])
    lines += table(
        ["Configuration", "Engine ID", "Quantization", "Capacity/s", "Knee direct/s",
         "Knee gateway/s", "Best goodput premium/s", "Best goodput free/s"], overview,
    )
    lines += [
        "Capacity: finished requests per second when all arrive at once. Knee: the last tested rate",
        f"at which the p95 total time is still below {method.knee_latency_factor:g} times its value at the "
        "lowest rate. Best goodput is measured through the gateway.",
        "",
    ]
    not_run = [
        f"- **{name}**: {configuration.not_run or 'not measured yet.'}"
        for name, configuration in config.configurations.items() if name not in curves
    ]
    if not_run:
        lines += ["Not run:", "", *not_run, ""]

    for name, by_path in curves.items():
        lines += [f"## {name}", ""]
        for path in PATHS:
            title = "Straight to the engine" if path == "direct" else "Through the gateway"
            lines += [f"### {title}", "", *curve_table(by_path[path])]

    overhead_lines, unexplained = overhead_section(curves, explanations)
    lines += overhead_lines

    lines += [
        "## The semantic cache, measured on purpose",
        "",
        "All results above were made with the cache off. Here the same repeated questions go through",
        "the gateway with the cache off, and with a cache that already holds the answers.",
        "",
    ]
    cache_columns = ("goodput_premium", "ttft_p50_ms", "ttft_p95_ms", "total_p95_ms", "joules_per_1k_tokens")
    cache_rows = []
    for scenario, point in cache_points.items():
        cells = ["not run"] * 6 if point is None else [
            f"{point.runs[0].result['request_rate']:g}",
            *(cell(point.spreads[column]) for column in cache_columns),
        ]
        cache_rows.append([scenario.replace("_", " "), *cells])
    lines += table(
        ["Scenario", "Rate/s", "Goodput premium/s", "TTFT p50 ms", "TTFT p95 ms", "Total p95 ms",
         "J per 1,000 tokens"], cache_rows,
    )

    lines += [
        "## How much results move between repetitions",
        "",
        "Standard deviation as a share of the average. Phase 15 derives its tolerance from this: a",
        "change smaller than the normal movement is not a regression.",
        "`bench_results/summary.json` has the exact values.",
        "",
    ]
    for name, by_path in curves.items():
        rows = [
            variance_row(rate, path, point)
            for path in PATHS for rate, point in by_path[path].items() if point is not None
        ]
        lines += [f"**{name}**", "", *table(
            ["Rate/s", "Path", "Requests/s", "Goodput premium", "TTFT p95", "ITL p95", "Total p95"], rows
        )]
        unsteady = [
            f"- {path}, {text}" for path in PATHS for text in unsteady_repetitions(by_path[path])
        ]
        if unsteady:
            lines += [
                "Repetitions with a very different median ITL. At a low rate this would mean that the",
                "computer was in another state. Near capacity it also depends on how many requests",
                "were open at once.", "", *unsteady, "",
            ]

    lines += worked_example(runs[0], slo)
    lines += [
        "## Limits of these numbers",
        "",
        "- One laptop GPU and three repetitions. A wide ± means the point is uncertain, not that the",
        "  engine is unstable.",
        "- Energy is only the GPU, read once per second. Processor, memory and screen are not included.",
        "- The INT8 weights belong to Qwen2, the other models are Qwen2.5 (`quantization_matrix.md`).",
        "- vLLM ran with prefix caching off. Ollama and our own runtime have no such setting here, so",
        "  repeated prompts may save them a little work before the first token.",
        "- ITL is measured between the pieces of text that arrive. An engine may put two tokens into",
        "  one piece. The limit for goodput uses the average per token, which this does not affect.",
        "",
    ]

    summary = {
        "slo_version": slo.version,
        "configurations": {
            name: {
                path: {
                    f"{rate:g}": None if point is None else {
                        column: None if spread is None else asdict(spread)
                        for column, spread in point.spreads.items()
                    }
                    for rate, point in rates.items()
                }
                for path, rates in by_path.items()
            }
            for name, by_path in curves.items()
        },
    }
    return "\n".join(lines), summary, unexplained


def main() -> int:
    """Builds the files, or compares them with --check. Returns 1 if something needs attention."""
    parser = argparse.ArgumentParser(description="Build the open-loop serving report.")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "bench_results")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "serving_report.md")
    parser.add_argument("--check", action="store_true", help="Only compare, write nothing.")
    parser.add_argument("--allow-rehearsal", action="store_true", help="Accept rehearsal runs.")
    args = parser.parse_args()

    try:
        text, summary, unexplained = build(
            load_benchmark_config(), load_slo(), args.results_dir, args.allow_rehearsal
        )
    except ReportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    outputs = {
        args.output: text,
        args.results_dir / "summary.json": json.dumps(summary, indent=2) + "\n",
    }
    for path, content in outputs.items():
        if not args.check:
            path.write_text(content, encoding="utf-8", newline="\n")
        elif not path.is_file() or path.read_text(encoding="utf-8") != content:
            print(f"Error: {path} is not up to date.", file=sys.stderr)
            return 1
    for key in unexplained:
        print(f"Needs an explanation in anomalies.yaml: \"{key}\"", file=sys.stderr)
    return 1 if unexplained else 0


if __name__ == "__main__":
    sys.exit(main())
