"""
Tests for scripts/measure_tracing_overhead.py: the calculation, not the measurement itself.

The runs are made up, so every expected number can be checked by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest

from scripts import measure_tracing_overhead as overhead


def _run(round_number: int, ratio: Optional[float], median_ms: float) -> overhead.RunResult:
    """Builds the result of one run. Only the median matters for the choice."""
    return overhead.RunResult(round_number, ratio, 100, 0, 0, 50, median_ms, 30.0, 4000.0, 2.0)


def _records(hits: int, traced: int, latency_ms: float = 20.0) -> list[dict[str, Any]]:
    """Builds cache-hit records, of which the first ones have a trace."""
    records = []
    for number in range(hits):
        record = {"timestamp": 100.0 + number, "latency_ms": latency_ms, "status_code": 200, "cache": "HIT"}
        if number < traced:
            record["trace_id"] = "a" * 32
        records.append(record)
    return records


def test_every_setting_runs_first_once() -> None:
    """Over four rounds each setting has each position once, so none is favored."""
    orders = [overhead.order_for_round(number) for number in range(4)]
    for position in range(4):
        assert {order[position] for order in orders} == set(overhead.SETTINGS)


def test_highest_ratio_within_the_noise_is_chosen() -> None:
    """
    Off took 20, 22 and 21 ms, so the noise is 2 ms, which is just below 10% of 21 ms.
    100% costs +5, +4 and +3, in the middle +4: above the noise.
    50% costs +1, +2 and +2, in the middle +2: exactly the noise, which is still allowed.
    """
    results = [_run(0, None, 20), _run(1, None, 22), _run(2, None, 21)]
    results += [_run(0, 1.0, 25), _run(1, 1.0, 26), _run(2, 1.0, 24)]
    results += [_run(0, 0.5, 21), _run(1, 0.5, 24), _run(2, 0.5, 23)]
    results += [_run(0, 0.1, 20), _run(1, 0.1, 22), _run(2, 0.1, 21)]
    assert overhead.measure_noise(results) == 2
    assert overhead.measure_overhead(results, 1.0) == 4
    assert overhead.choose_ratio(results) == 0.5


def test_no_ratio_is_chosen_when_all_cost_too_much() -> None:
    """The tool must say so instead of picking the least bad setting."""
    results = [_run(0, None, 20), _run(1, None, 20), _run(0, 0.1, 25), _run(1, 0.1, 25)]
    assert overhead.choose_ratio(results) is None


def test_nothing_is_chosen_from_a_noisy_measurement() -> None:
    """
    Off took 20 and 30 ms. With 10 ms of noise, a cost of 5 ms would go unnoticed and pass.
    """
    results = [_run(0, None, 20), _run(1, None, 30), _run(0, 1.0, 25), _run(1, 1.0, 35)]
    assert overhead.measure_overhead(results, 1.0) < overhead.measure_noise(results)
    assert overhead.choose_ratio(results) is None


def test_first_measurement_is_reported_as_too_rough() -> None:
    """The real first run on the laptop: 47 ms of noise on 70.5 ms. It must not pick 100%."""
    report = overhead.summarize(Path("archive/phase13"))
    assert "up to 47.00 ms" in report
    assert "too rough to choose a setting" in report
    assert report == Path("archive/phase13/tracing_overhead.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("ratio", "hits", "traced", "problem"),
    [
        (None, 30, 1, "should be off"),
        (1.0, 30, 29, "only 29 of 30"),
        (0.5, 30, 0, "no request was traced"),
        (None, 19, 0, "only 19 cache hits"),
    ],
)
def test_run_with_the_wrong_setting_is_refused(
    ratio: Optional[float], hits: int, traced: int, problem: str
) -> None:
    """If the gateway did not take over the setting, the run must not be used."""
    with pytest.raises(ValueError, match=problem):
        overhead.summarize_run(_records(hits, traced), 0, ratio)


def test_failed_requests_do_not_count_as_fast_answers() -> None:
    """A refused request returns quickly and would otherwise make the gateway look faster."""
    records = _records(20, 0) + [
        {"timestamp": 130.0, "latency_ms": 1.0, "status_code": 429, "cache": "HIT"}
    ]
    result = overhead.summarize_run(records, 0, None)
    assert (result.failed, result.cache_hits, result.hit_median_ms) == (1, 20, 20.0)


def test_report_is_built_from_the_raw_files(tmp_path: Path) -> None:
    """Two rounds: off takes 20 and 21 ms, 100% takes 20.5 and 21.5, so it costs 0.5 ms."""
    runs = []
    for round_number, ratio, latency in [(0, None, 20.0), (0, 1.0, 20.5), (1, None, 21.0), (1, 1.0, 21.5)]:
        run_id = f"{round_number}-{ratio}"
        traced = 0 if ratio is None else 25
        lines = [json.dumps(record) for record in _records(25, traced, latency)]
        (tmp_path / f"telemetry_{run_id}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs.append({"run_id": run_id, "round": round_number, "ratio": ratio})
    context = {"engine": "e", "quantization": "q", "concurrency": 10, "duration_seconds": 60,
               "gpu_name": None, "measured_on": "2026-12-25", "runs": runs}
    (tmp_path / "runs.json").write_text(json.dumps(context), encoding="utf-8")

    report = overhead.summarize(tmp_path)
    assert "| 100% | 21.00 | 21.00 | +0.50 | no | N/A |" in report
    assert "up to 1.00 ms" in report
    assert "is **100%**" in report
