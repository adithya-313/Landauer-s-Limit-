"""
scripts/extract_gateway_view.py
===============================
Asks a third witness: how long did the gateway itself say that the same requests took?

If Locust and orchestrator.py differ, one of them may be wrong, or the engine may really have been
slower while one of them ran. The gateway writes its own record of every request, so it can tell the
two cases apart. This script summarizes that large log (it is not in Git) into one small file per
ramp: crosscheck_results/<engine>/ramp/gateway_view.json

Only answers of the engine count. Cached ones take a few milliseconds and would hide differences.

Usage, on the computer that measured: python scripts/extract_gateway_view.py
scripts/run_load_crosscheck.py all does this at its end. compare_load_results.py shows the result.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import compare_load_results as compare  # noqa: E402

EVENTS_PATH = REPO_ROOT / "telemetry" / "gateway_events.jsonl"


def read_time(text: str) -> float:
    """Turns "2026-12-30T05:09:30+00:00" into seconds, so that times can be subtracted."""
    return datetime.fromisoformat(text).timestamp()


def read_engine_answers(path: Path) -> list[dict[str, Any]]:
    """
    Returns every good answer that an engine wrote, with its start and its duration.

    The gateway stores the time to the first token and the mean time between two tokens.
    Example: 100 ms and 10 ms with 50 tokens are 100 + 49 * 10 = 590 ms.
    The time stamp is the end of the answer, so the start is that much earlier.
    """
    answers = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            event = json.loads(line)
            if event["cache_hit"] or event["outcome"] != "ok" or event["ttft_ms"] is None:
                continue
            tokens_after_first = max(0, event["token_count"] - 1)
            duration_ms = event["ttft_ms"] + (event["itl_ms"] or 0.0) * tokens_after_first
            ended = read_time(event["timestamp"])
            answers.append({
                "tenant": event["tenant_id"], "run_id": event["run_id"], "ended": ended,
                "started": ended - duration_ms / 1000, "duration_ms": duration_ms,
            })
    return answers


def find_level(seconds: float, stages: list[list[int]]) -> int:
    """Returns the number of users that Locust had after so many seconds. Later ones are the last."""
    for users, length in stages:
        if seconds < length:
            return users
        seconds -= length
    return stages[-1][0]


def summarize(durations: list[float]) -> dict[str, Any]:
    """Number and mean of the given durations."""
    mean = sum(durations) / len(durations) if durations else None
    return {"answers": len(durations), "mean_ms": mean}


def view_session(session: compare.Session, answers: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Returns what the gateway saw of both tools, by number of users.

    The orchestrator sends its run ID with every request. Locust does not, so its requests are
    sorted by the time since its first one. A few at the border can land in the neighbouring level.
    """
    began, ended = (read_time(session.manifest[name]) for name in ("started_at", "finished_at"))
    during = [answer for answer in answers if began <= answer["ended"] <= ended]
    stages = session.details["stages"]
    from_locust = [answer for answer in during if answer["tenant"] == "benchmark_locust"]
    first = min(answer["started"] for answer in from_locust)
    view: dict[str, Any] = {"locust": {}, "orchestrator": {}}
    for users, _ in stages:
        view["locust"][str(users)] = summarize([
            answer["duration_ms"] for answer in from_locust
            if find_level(answer["started"] - first, stages) == users
        ])
        run_id = session.orchestrator[users].run_id
        view["orchestrator"][str(users)] = summarize([
            answer["duration_ms"] for answer in during if answer["run_id"] == run_id
        ])
    return view


def extract(events_path: Path) -> None:
    """Writes gateway_view.json for every ramp."""
    answers = read_engine_answers(events_path)
    for session in compare.load_sessions():
        if session.details["label"] == "ramp":
            text = json.dumps(view_session(session, answers), indent=2) + "\n"
            (session.folder / "gateway_view.json").write_text(text, encoding="utf-8", newline="\n")
            print(f"Wrote the gateway's view of {session.details['configuration']}")


def main() -> int:
    """Reads the command line."""
    parser = argparse.ArgumentParser(description="Summarize the gateway's own record of the ramps.")
    parser.add_argument("--events", type=Path, default=EVENTS_PATH, help="The gateway's log.")
    extract(parser.parse_args().events)
    return 0


if __name__ == "__main__":
    sys.exit(main())
