"""
compare_load_results.py
=======================
Compares two independent tools that measured the same thing: Locust (locustfile.py) and our own
orchestrator.py. If both agree, a mistake in either one is unlikely.

For every engine and every number of users it puts the two mean response times side by side. A pair
that differs by more than TOLERANCE_PERCENT is flagged and needs an explanation, written by a person
in crosscheck_results/explanations.yaml.

Usage:
    python compare_load_results.py             writes locust_report.md
    python compare_load_results.py --check     only checks that locust_report.md is up to date
    python compare_load_results.py --derive    calculates the tolerance from the repeated runs
The exit code is 1 if a flagged pair has no explanation, or if the tolerance is not the derived one.

The input is made by scripts/run_load_crosscheck.py.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import sys
from typing import Any, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "crosscheck_results"
REPORT_PATH = REPO_ROOT / "locust_report.md"

# How far the two mean response times may be apart, in percent of the orchestrator's value.
#
# Derived from three repetitions with one user on ollama_q4, laptop, 2026-12-30:
#   Locust         276.7, 277.4, 280.4 ms    mean 278.1    slowest minus fastest:  3.7 ms
#   orchestrator   292.0, 264.2, 271.0 ms    mean 275.7    slowest minus fastest: 27.9 ms
#   difference between the two means: 2.4 ms
#   (2.4 + 3.7 + 27.9) / 275.7 = 12.3%, and rounded up from the exact numbers 12.4%
# After new repetitions: "python compare_load_results.py --derive" shows the new numbers.
TOLERANCE_PERCENT = 12.4


@dataclass
class Level:
    """What one tool measured with one number of users."""

    answered: int  # good answers, from the engine or the cache
    cached: int  # how many of them came from the cache
    failed: int
    mean_ms: Optional[float]  # mean time until the whole answer arrived. None without any answer.
    engine_ms: Optional[float] = None  # the same, only for answers written by the engine
    run_id: str = ""  # only for the orchestrator, to find its requests in the gateway's log


@dataclass
class Session:
    """One folder in crosscheck_results/: both tools, one after the other, on the same engine."""

    folder: Path
    details: dict[str, Any]  # the "load_crosscheck" part of its manifest
    manifest: dict[str, Any]
    health: dict[str, Any]
    locust: dict[int, Level]
    orchestrator: dict[int, Level]
    # From scripts/extract_gateway_view.py: what the gateway itself recorded. None if missing.
    gateway_view: Optional[dict[str, Any]] = None
    # Requests that crashed inside Locust. They are missing in its statistics.
    lost_by_locust: int = 0


@dataclass
class Pair:
    """The two results for one engine and one number of users."""

    configuration: str
    users: int
    locust: Level
    orchestrator: Level

    @property
    def difference_percent(self) -> Optional[float]:
        """Example: Locust 110 ms and orchestrator 100 ms give +10. None if one has no answer."""
        ours, theirs = self.orchestrator.mean_ms, self.locust.mean_ms
        if ours is None or theirs is None:
            return None
        return (theirs - ours) / ours * 100

    @property
    def key(self) -> str:
        """The name of this pair in explanations.yaml."""
        return f"{self.configuration} {self.users}"


# ---------------------------------------------------------------------------
# Reading the results
# ---------------------------------------------------------------------------

def read_locust_stats(path: Path) -> dict[int, Level]:
    """
    Reads a "..._stats.csv" of Locust. The names of its lines come from locustfile.py.

    Example: "10 users, engine" with 90 answers and a mean of 1000 ms, and "10 users, cache" with 10
    answers and a mean of 100 ms, give 100 answers with a mean of 910 ms for 10 users.
    """
    counts: dict[int, dict[str, int]] = {}
    total_ms: dict[int, float] = {}
    engine_ms: dict[int, float] = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["Name"] == "Aggregated":
                continue  # Locust's own sum over all lines.
            level, _, kind = row["Name"].partition(" users, ")
            users, count = int(level), int(row["Request Count"])
            counts.setdefault(users, {"engine": 0, "cache": 0, "failed": 0})[kind] += count
            total_ms.setdefault(users, 0.0)
            if kind != "failed":
                total_ms[users] += count * float(row["Average Response Time"])
            if kind == "engine":
                engine_ms[users] = float(row["Average Response Time"])
    levels = {}
    for users, kinds in counts.items():
        answered = kinds["engine"] + kinds["cache"]
        mean_ms = total_ms[users] / answered if answered else None
        levels[users] = Level(answered, kinds["cache"], kinds["failed"], mean_ms, engine_ms.get(users))
    return levels


def count_lost_requests(stats_path: Path) -> int:
    """Adds up the "..._exceptions.csv" that Locust writes beside its statistics."""
    path = stats_path.with_name(stats_path.name.replace("_stats.csv", "_exceptions.csv"))
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8", newline="") as file:
        return sum(int(row["Count"]) for row in csv.DictReader(file))


def read_orchestrator_records(path: Path) -> Level:
    """Reads the packed telemetry file that orchestrator.py wrote for one number of users."""
    with gzip.open(path, "rt", encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    good = [r for r in records if r["status_code"] == 200 and not r.get("error")]
    cached = sum(1 for r in good if r.get("cache") == "HIT")
    mean_ms = sum(r["latency_ms"] for r in good) / len(good) if good else None
    by_engine = [r["latency_ms"] for r in good if r.get("cache") != "HIT"]
    engine_ms = sum(by_engine) / len(by_engine) if by_engine else None
    run_id = records[0].get("run_metadata", {}).get("run_id", "") if records else ""
    return Level(len(good), cached, len(records) - len(good), mean_ms, engine_ms, run_id)


def load_sessions(results_dir: Path = RESULTS_DIR, root: Path = REPO_ROOT) -> list[Session]:
    """Reads every finished session, sorted by folder name. Files are found relative to `root`."""
    sessions = []
    for manifest_path in sorted(results_dir.rglob("manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        details = manifest["load_crosscheck"]
        view_path = manifest_path.parent / "gateway_view.json"
        sessions.append(Session(
            folder=manifest_path.parent, details=details, manifest=manifest,
            health=json.loads((manifest_path.parent / "health.json").read_text(encoding="utf-8")),
            locust=read_locust_stats(root / details["locust_stats"]),
            orchestrator={
                int(users): read_orchestrator_records(root / path)
                for users, path in details["orchestrator_files"].items()
            },
            gateway_view=json.loads(view_path.read_text(encoding="utf-8")) if view_path.is_file() else None,
            lost_by_locust=count_lost_requests(root / details["locust_stats"]),
        ))
    return sessions


# ---------------------------------------------------------------------------
# The tolerance
# ---------------------------------------------------------------------------

@dataclass
class Derivation:
    """All numbers behind the tolerance."""

    configuration: str
    locust_ms: list[float]
    orchestrator_ms: list[float]
    between_ms: float  # difference between the means of the two tools
    locust_spread_ms: float  # slowest minus fastest repetition
    orchestrator_spread_ms: float
    tolerance_percent: float


def derive_tolerance(sessions: list[Session]) -> Derivation:
    """
    Calculates the tolerance from the repeated runs with one user.

    tolerance = difference between the two tools + spread of Locust + spread of the orchestrator

    Example: Locust 510, 500 and 520 ms, orchestrator 500, 495 and 505 ms. The means are 510 and 500,
    so they differ by 10. The spreads are 20 and 10. Together 40 ms, which is 8% of 500 ms.
    The result is rounded up to 0.1%. Raises ValueError with fewer than 3 repetitions.
    """
    repeated = [s for s in sessions if s.details["label"].startswith("tolerance_")]
    names = {s.details["configuration"] for s in repeated}
    if len(repeated) < 3 or len(names) != 1:
        raise ValueError(f"The tolerance needs 3 repetitions of one engine, found {len(repeated)}")
    locust: list[float] = []
    ours: list[float] = []
    for session in repeated:
        for level, values in ((session.locust[1], locust), (session.orchestrator[1], ours)):
            if level.mean_ms is None or level.failed:
                raise ValueError(f"{session.folder} has failed requests, repeat it")
            values.append(level.mean_ms)
    our_mean = sum(ours) / len(ours)
    between = abs(sum(locust) / len(locust) - our_mean)
    locust_spread, our_spread = max(locust) - min(locust), max(ours) - min(ours)
    percent = (between + locust_spread + our_spread) / our_mean * 100
    return Derivation(
        names.pop(), locust, ours, between, locust_spread, our_spread,
        math.ceil(round(percent * 10, 6)) / 10,
    )


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------

def make_pairs(sessions: list[Session]) -> list[Pair]:
    """Returns one pair per engine and number of users, from the sessions with the full ramp."""
    return [
        Pair(s.details["configuration"], users, s.locust.get(users, Level(0, 0, 0, None)), ours)
        for s in sessions if s.details["label"] == "ramp"
        for users, ours in sorted(s.orchestrator.items())
    ]


def is_flagged(pair: Pair, tolerance_percent: float) -> bool:
    """A pair is flagged if it is outside the tolerance, or if one tool got no answer at all."""
    difference = pair.difference_percent
    return difference is None or abs(difference) > tolerance_percent


def show_ms(value: Optional[float]) -> str:
    """Example: 1234.5 becomes "1,234" and 87.654 becomes "87.7"."""
    if value is None:
        return "no answer"
    return f"{value:,.0f}" if value >= 1000 else f"{value:.1f}"


def pair_table(pairs: list[Pair], tolerance_percent: float) -> list[str]:
    """The main table of the report, one line per pair."""
    lines = [
        "| Engine | Users | Locust mean ms | Orchestrator mean ms | Difference | Answers (L / O) "
        "| From cache (L / O) | Failed (L / O) | Result |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pair in pairs:
        locust, ours, difference = pair.locust, pair.orchestrator, pair.difference_percent
        lines.append(
            f"| {pair.configuration} | {pair.users} | {show_ms(locust.mean_ms)} | {show_ms(ours.mean_ms)} "
            f"| {'-' if difference is None else f'{difference:+.1f}%'} "
            f"| {locust.answered:,} / {ours.answered:,} | {locust.cached:,} / {ours.cached:,} "
            f"| {locust.failed:,} / {ours.failed:,} "
            f"| {'**flagged**' if is_flagged(pair, tolerance_percent) else 'agrees'} |"
        )
    return lines


def witness_table(sessions: list[Session]) -> list[str]:
    """Compares each tool with the gateway's own record of the same requests."""
    lines = [
        "| Engine | Users | Locust ms | Gateway about Locust ms | Orchestrator ms "
        "| Gateway about orchestrator ms |",
        "|---|---|---|---|---|---|",
    ]

    def show(tool_ms: Optional[float], gateway_ms: Optional[float]) -> str:
        if tool_ms is None or gateway_ms is None:
            return f"{show_ms(tool_ms)} | {show_ms(gateway_ms)}"
        return f"{show_ms(tool_ms)} | {show_ms(gateway_ms)} ({(gateway_ms - tool_ms) / tool_ms:+.1%})"

    for session in sessions:
        view = session.gateway_view
        if session.details["label"] != "ramp" or view is None:
            continue
        for users, ours in sorted(session.orchestrator.items()):
            locust = session.locust.get(users, Level(0, 0, 0, None))
            lines.append(
                f"| {session.details['configuration']} | {users} "
                f"| {show(locust.engine_ms, view['locust'][str(users)]['mean_ms'])} "
                f"| {show(ours.engine_ms, view['orchestrator'][str(users)]['mean_ms'])} |"
            )
    return lines


def health_table(sessions: list[Session]) -> list[str]:
    """One line per ramp: were all services healthy, and did a circuit breaker open?"""
    lines = [
        "| Engine | Checks | Service problems | Gateway reachable for Prometheus "
        "| Circuit breaker opened | GPU load mean / max |",
        "|---|---|---|---|---|---|",
    ]
    for session in sessions:
        if session.details["label"] != "ramp":
            continue
        health = session.health
        share = health["gateway_up_share"]
        gpu = "not measured" if health["gpu_mean"] is None else f"{health['gpu_mean']:.0f}% / {health['gpu_max']:.0f}%"
        lines.append(
            f"| {session.details['configuration']} | {health['checks']} | {len(health['problems'])} "
            f"| {'not measured' if share is None else f'{share:.0%} of the time'} "
            f"| {len(health['breaker_trips'])} times | {gpu} |"
        )
    return lines


def build_report(
    sessions: list[Session], tolerance_percent: float, explanations: dict[str, Any]
) -> tuple[str, list[str]]:
    """Returns the text of locust_report.md and the keys of flagged pairs without an explanation."""
    derived = derive_tolerance(sessions)
    pairs = make_pairs(sessions)
    flagged = [pair for pair in pairs if is_flagged(pair, tolerance_percent)]
    unexplained = [pair.key for pair in flagged if not explanations.get(pair.key)]
    gpus = sorted({s.manifest["gpu_name"] or "unknown" for s in sessions})
    days = sorted({s.manifest["started_at"][:10] for s in sessions})
    commits = sorted({s.manifest["git_commit"][:7] for s in sessions})

    def list_ms(values: list[float]) -> str:
        return ", ".join(show_ms(value) for value in values)

    lines = [
        "# Cross-validation with Locust",
        "",
        "**This is a cross-validation layer and not the primary benchmark.** It checks with an",
        "independent tool that `orchestrator.py` measures correctly. The performance numbers of this",
        "project are in [serving_report.md](serving_report.md).",
        "",
        "Locust measures the time until the whole answer has arrived at the HTTP client, including",
        "the connection. It cannot see single words arriving, so there is no time to first token here.",
        "",
        "Written by `compare_load_results.py`. Do not edit. " + (
            f"Measured {' to '.join(sorted({days[0], days[-1]}))} on {', '.join(gpus)}, code {', '.join(commits)}."
        ),
        "",
        "## Result",
        "",
        f"{len(pairs) - len(flagged)} of {len(pairs)} pairs agree within {tolerance_percent:g}%.",
        "",
        *pair_table(pairs, tolerance_percent),
        "",
        "L = Locust, O = orchestrator. Failed requests are not part of the mean.",
        "",
    ]
    if flagged:
        lines += ["## Flagged pairs", ""]
        lines += [f"- **{pair.key} users**: {explanations.get(pair.key, 'NOT EXPLAINED YET')}" for pair in flagged]
        lines.append("")
    lost = [f"{s.lost_by_locust} with {s.details['configuration']}" for s in sessions if s.lost_by_locust]
    if lost:
        lines += [f"Requests that Locust lost and that are missing in its columns: {', '.join(lost)}.", ""]
    if any(session.gateway_view for session in sessions):
        lines += [
            "## The gateway as a third witness", "",
            "The gateway records the duration of every request itself. If a tool agrees with it, the",
            "tool measured correctly, and a difference between the tools comes from the engine. Only",
            "answers written by the engine. In brackets: how far the gateway is from the tool.", "",
            *witness_table(sessions), "",
            "The gateway cannot see how long a request waits before the gateway starts with it. With",
            "many users in front of vLLM this is a part of the time, for both tools alike.", "",
        ]
    if explanations.get("notes"):
        lines += ["## Notes", "", *(f"- {note}" for note in explanations["notes"]), ""]
    lines += [
        "## Tolerance",
        "",
        f"From {len(derived.locust_ms)} repetitions with one user on {derived.configuration}:",
        "",
        f"- Locust: {list_ms(derived.locust_ms)} ms, spread {show_ms(derived.locust_spread_ms)} ms",
        f"- Orchestrator: {list_ms(derived.orchestrator_ms)} ms, spread "
        f"{show_ms(derived.orchestrator_spread_ms)} ms",
        f"- Difference between the two means: {show_ms(derived.between_ms)} ms",
        "",
        f"The three together are {derived.tolerance_percent:g}% of the orchestrator's mean.",
        "",
        "## Services during the ramp",
        "",
        *health_table(sessions),
        "",
        "## How it was measured",
        "",
        "Both tools ran in a container in the same Docker network and sent the same requests: 70%",
        "random questions from all 200, and 30% from ten questions that the cache can answer, with at",
        "most 50 tokens per answer. Every user asks again as soon as the answer is there. The gateway",
        "was restarted before each tool, so both began with an empty cache.",
        "",
        "Repeat it: `python scripts/run_load_crosscheck.py all`. Only Locust:",
        "`docker compose --profile load run --rm locust`.",
    ]
    return "\n".join(lines) + "\n", unexplained


def main() -> int:
    """Reads the command line and runs one of the three modes."""
    parser = argparse.ArgumentParser(description="Compare Locust with orchestrator.py.")
    parser.add_argument("--check", action="store_true", help="Only check locust_report.md.")
    parser.add_argument("--derive", action="store_true", help="Only print the derived tolerance.")
    args = parser.parse_args()

    sessions = load_sessions()
    try:
        derived = derive_tolerance(sessions)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.derive:
        print(derived)
        return 0
    if TOLERANCE_PERCENT != derived.tolerance_percent:
        print(f"Error: TOLERANCE_PERCENT is {TOLERANCE_PERCENT}, but the repeated runs give "
              f"{derived.tolerance_percent}. Correct it and its comment.", file=sys.stderr)
        return 1

    explanations_path = RESULTS_DIR / "explanations.yaml"
    explanations: dict[str, Any] = {}
    if explanations_path.is_file():
        explanations = yaml.safe_load(explanations_path.read_text(encoding="utf-8")) or {}
    text, unexplained = build_report(sessions, TOLERANCE_PERCENT, explanations)
    if args.check:
        if not REPORT_PATH.is_file() or REPORT_PATH.read_text(encoding="utf-8") != text:
            print("locust_report.md is not up to date.", file=sys.stderr)
            return 1
    else:
        REPORT_PATH.write_text(text, encoding="utf-8", newline="\n")
        print("Wrote locust_report.md")
    for key in unexplained:
        print(f"Flagged and not explained: {key}", file=sys.stderr)
    return 1 if unexplained else 0


if __name__ == "__main__":
    sys.exit(main())
