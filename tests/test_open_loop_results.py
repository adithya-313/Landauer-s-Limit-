"""Tests for the benchmark statistics, the plan of rates and the order of runs."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any, Optional

import numpy as np
import pytest

from bench_config import load_benchmark_config, make_plan
from open_loop_results import (
    RequestRecord,
    find_knee,
    median_added_ms,
    percentile,
    read_tool_result,
    spread_of,
    summarize_run,
)
from slo import load_slo

SLO = load_slo()


def record(
    prompt_id: str = "p", ttft_ms: float = 100.0, pauses: Optional[list[float]] = None,
    tokens: int = 3, error: Optional[str] = None,
) -> RequestRecord:
    """A request that worked and met every limit, unless told otherwise."""
    pauses = [10.0, 10.0] if pauses is None else pauses
    return RequestRecord(prompt_id, 0.0, error, ttft_ms, pauses, tokens)


def tool_result(**changes: Any) -> dict[str, Any]:
    """The lists that `vllm bench serve` 0.28.0 writes for two good requests."""
    result: dict[str, Any] = {
        "ttfts": [0.2, 0.3], "itls": [[0.01, 0.03], [0.02]], "output_lens": [3, 2],
        "start_times": [50.0, 50.5], "generated_texts": ["a b c", "d e"], "errors": ["", ""],
    }
    result.update(changes)
    return result


def test_tool_result_becomes_one_record_per_prompt() -> None:
    """Seconds become milliseconds, and position decides which prompt a value belongs to."""
    first, second = read_tool_result(tool_result(), ["x", "y"])
    assert first == RequestRecord("x", 0.0, None, 200.0, [10.0, 30.0], 3)
    assert first.total_ms == 240.0 and first.mean_itl_ms == 20.0
    assert (second.prompt_id, second.sent_at_ms, second.total_ms) == ("y", 500.0, 320.0)


@pytest.mark.parametrize(
    ("changes", "expected_error"),
    [
        ({"errors": ["", "Traceback ...\nTimeoutError: slow"]}, "TimeoutError: slow"),
        # The gateway answers with status 200 here, so the tool itself counts a success.
        ({"generated_texts": ["ok", "Hello [Engine error: vLLM is down] "]}, "[Engine error: vLLM is down]"),
        ({"generated_texts": ["ok", ""]}, "empty answer"),
        ({"ttfts": [0.2, 0.0]}, "empty answer"),
    ],
)
def test_hidden_failures_are_not_good_requests(changes: dict[str, Any], expected_error: str) -> None:
    """Each of these would otherwise be a perfect request with very low latency."""
    records = read_tool_result(tool_result(**changes), ["x", "y"])
    assert [r.error for r in records] == [None, expected_error]
    summary = summarize_run(records, 1.0, [], SLO)
    assert summary["failed"] == 1
    assert summary["goodput_premium"] == summary["request_throughput"] == 1.0


def test_a_result_with_missing_requests_is_refused() -> None:
    """With one value too few, every later prompt ID would be wrong."""
    with pytest.raises(ValueError, match="errors"):
        read_tool_result(tool_result(errors=[""]), ["x", "y"])


def test_goodput_by_hand() -> None:
    """Four requests in 2 s: one good for both tiers, one only for free, one too slow, one failed."""
    records = [
        record(ttft_ms=1000, pauses=[100.0, 100.0]),   # exactly on both premium limits
        record(ttft_ms=900, pauses=[150.0, 150.0]),    # fast start, but 150 ms per token
        record(ttft_ms=3001, pauses=[1.0, 1.0]),       # misses even the free limit
        record(error="broken"),
    ]
    summary = summarize_run(records, 2.0, [40.0, 60.0], SLO)
    assert summary["goodput_premium"] == 0.5
    assert summary["goodput_free"] == 1.0
    assert summary["request_throughput"] == 1.5
    # 50 W for 2 s is 100 J, for the 9 tokens of the 3 answers.
    assert summary["joules_per_1k_tokens"] == pytest.approx(100 / 9 * 1000)


def test_itl_limit_is_per_token_not_per_piece() -> None:
    """20 tokens in 3 pieces with 300 ms between them are about 32 ms per token, which is good."""
    assert record(pauses=[300.0, 300.0], tokens=20).mean_itl_ms == pytest.approx(600 / 19)
    assert record(pauses=[], tokens=1).mean_itl_ms == 0.0


def test_unknown_values_are_none_and_not_zero() -> None:
    """A run where everything failed has no latency and no energy per token."""
    summary = summarize_run([record(error="x")], 1.0, [50.0], SLO)
    assert summary["ttft_p95_ms"] is None and summary["joules_per_1k_tokens"] is None
    assert summarize_run([record()], 1.0, [], SLO)["joules_per_1k_tokens"] is None
    with pytest.raises(ValueError, match="duration_s"):
        summarize_run([record()], 0.0, [], SLO)


def test_always_true_rules_with_random_runs() -> None:
    """goodput premium <= goodput free <= throughput, and percentiles agree with numpy."""
    chance = random.Random(14)
    for _ in range(300):
        records = [
            record(
                ttft_ms=chance.uniform(1, 5000), tokens=(count := chance.randint(1, 20)),
                pauses=[chance.uniform(0, 400) for _ in range(count - 1)],
                error="x" if chance.random() < 0.2 else None,
            )
            for _ in range(chance.randint(1, 40))
        ]
        summary = summarize_run(records, chance.uniform(0.1, 100), [], SLO)
        assert 0 <= summary["goodput_premium"] <= summary["goodput_free"] <= summary["request_throughput"]
        times = [r.total_ms for r in records]
        share = chance.uniform(0, 100)
        assert percentile(times, share) == pytest.approx(float(np.percentile(times, share)))


def test_confidence_interval_by_hand() -> None:
    """100, 110, 120: std is 10 and the half width is 4.303 * 10 / sqrt(3)."""
    spread = spread_of([100.0, 110.0, 120.0])
    assert spread is not None
    assert (spread.mean, spread.std) == (110.0, 10.0)
    assert spread.half_width == pytest.approx(24.843, abs=0.001)
    assert spread.relative_std == pytest.approx(1 / 11)
    assert spread_of([1.0, None, 3.0]) is None
    with pytest.raises(ValueError, match="repetitions"):
        spread_of([1.0])


@pytest.mark.parametrize(
    ("p95_by_rate", "expected"),
    [
        ({1.0: 900, 2.0: 1000, 3.0: 4000}, (2.0, True)),
        ({3.0: 4000, 1.0: 900, 2.0: 1000}, (2.0, True)),
        ({1.0: 900, 2.0: 1800}, (2.0, False)),       # exactly twice is still allowed
        ({1.0: 900, 2.0: 5000, 3.0: 1000}, (1.0, True)),  # a later lucky rate does not count
        ({1.0: 900}, (1.0, False)),
    ],
)
def test_knee(p95_by_rate: dict[float, float], expected: tuple[float, bool]) -> None:
    """The knee is the last good rate, and "not reached" is never reported as found."""
    assert find_knee(p95_by_rate, 2.0) == expected


def test_overhead_compares_each_prompt_with_itself() -> None:
    """
    The gateway adds 5 ms to a typical shared prompt. Failed and unmatched prompts do not count, and
    one prompt that was 2 s slower by accident does not change the result.
    """
    direct = [record("short", 10), record("long", 900), record("failed", 1, error="x"), record("a", 1), record("slow", 10)]
    gateway = [record("long", 905), record("short", 15), record("failed", 50), record("a", 1, error="x"), record("slow", 2010)]
    assert median_added_ms(gateway, direct, "ttft_ms") == 5
    assert median_added_ms(gateway, direct, "total_ms") == 5
    assert median_added_ms(direct, gateway, "ttft_ms") == -5
    assert median_added_ms([record("x")], [record("y")], "ttft_ms") is None


def test_plan_uses_shares_of_the_capacity() -> None:
    """The rates rise with the capacity, and the number of prompts has a lower and an upper limit."""
    method = load_benchmark_config().methodology
    fast = make_plan(5.0, 198, method)
    assert fast.rates == [1.25, 2.5, 3.75, 5.0, 6.25] and fast.prompts_per_run == 198
    slow = make_plan(0.1234567, 198, method)
    assert slow.rates[0] == 0.0309 and slow.prompts_per_run == 30
    assert make_plan(1.0, 198, method).prompts_per_run == 60
    with pytest.raises(ValueError, match="Capacity"):
        make_plan(0.0, 198, method)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("seeds: [101, 102, 103]", "seeds: [101, 101, 103]"),
        ("seeds: [101, 102, 103]", "seeds: [101]"),
        ("[0.25, 0.5, 0.75, 1.0, 1.25]", "[1.0, 0.5]"),
        ("warmup_requests: 4", "warmups: 4"),
        ("    direct_model: qwen2.5:1.5b\n", ""),
        ("  configuration: ollama_q4", "  configuration: colab_fp16"),
    ],
)
def test_a_broken_benchmark_file_is_refused(tmp_path: Path, old: str, new: str) -> None:
    """Mistakes in the method must stop the program before hours of measuring."""
    text = Path("config/benchmark.yaml").read_text(encoding="utf-8")
    assert old in text
    broken = tmp_path / "benchmark.yaml"
    broken.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError, match="benchmark.yaml"):
        load_benchmark_config(broken)


def test_client_and_engine_use_the_same_vllm_image() -> None:
    """The Dockerfile and the config name the image separately and must not drift apart."""
    engine_image = load_benchmark_config().client.engine_image
    assert f"FROM {engine_image}\n" in Path("Dockerfile.bench-client").read_text(encoding="utf-8")
