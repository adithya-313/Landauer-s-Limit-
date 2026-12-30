"""Tests of the calculations in eval_scoring.py. Every expected number can be checked by hand."""

from __future__ import annotations

import math
import random

import pytest

from eval_scoring import (
    NO_ANSWER,
    compare_with_baseline,
    cut_at_stop,
    extract_number,
    extract_option,
    score_answer,
    share_with_range,
    summarize_accuracy,
    summarize_cache,
    summarize_guardrail,
    summarize_perplexity,
)

PROMPT = "Q: Who is first?\nOptions:\n(A) The robin is first\n(B) The crow is first\n(C) 05/01/2021\nA: Let's think"


@pytest.mark.parametrize(("text", "expected"), [
    ("3 boxes cost $1,250.", "1250"),
    ("So she has 18 eggs. The answer is 18.", "18"),
    ("5 - 8 = -3", "-3"),
    ("**7**", "7"),
    ("It is 3.50 dollars", "3.50"),
    ("I do not know", NO_ANSWER),
    ("", NO_ANSWER),
])
def test_last_number_is_the_answer(text: str, expected: str) -> None:
    assert extract_number(text) == expected


@pytest.mark.parametrize(("text", "expected"), [
    ("Not (A), so the answer is (B).", "(B)"),
    ("Therefore the crow is first!", "(B)"),
    ("The date is 05/01/2021", "(C)"),
    ("Answer: C", "(C)"),
    ("Answer: Z", NO_ANSWER),
    ("No idea", NO_ANSWER),
])
def test_option_is_found_in_three_ways(text: str, expected: str) -> None:
    assert extract_option(text, PROMPT) == expected


def test_text_after_an_invented_next_question_does_not_count() -> None:
    assert cut_at_stop("It is 5.\n\nQ: What is 2 + 2? It is 4.") == "It is 5.\n\n"
    question = {"task": "gsm8k", "prompt": "Q: ...", "target": "5"}
    assert score_answer(question, "It is 5.\n\nQ: What is 2 + 2? It is 4.") == ("5", True)
    assert score_answer(question, "It is 15.") == ("15", False)


def test_share_with_range() -> None:
    """60 of 100: the Wilson range is known from textbooks as 50.2% to 69.1%."""
    result = share_with_range(60, 100)
    assert (result["share"], round(result["low"], 3), round(result["high"], 3)) == (0.6, 0.502, 0.691)
    assert share_with_range(0, 0)["share"] is None


def test_range_always_contains_the_share_and_shrinks_with_more_questions() -> None:
    """Always true, so it is tried with many random numbers."""
    generator = random.Random(1)
    for _ in range(500):
        total = generator.randint(1, 1000)
        count = generator.randint(0, total)
        small, large = share_with_range(count, total), share_with_range(count * 10, total * 10)
        assert 0 <= small["low"] <= small["share"] <= small["high"] <= 1
        assert large["high"] - large["low"] < small["high"] - small["low"]


def _answers(results: str) -> list[dict[str, object]]:
    """ "10" means: question 0 right, question 1 wrong."""
    return [{"item_id": str(number), "correct": letter == "1"} for number, letter in enumerate(results)]


def test_comparison_counts_only_questions_with_different_results() -> None:
    """
    8 lost and 2 gained are 10 coin tosses. At most 2 on one side: 1 + 10 + 45 = 56 of 1024 results.
    Both directions: 112 / 1024 = 10.9375%.
    """
    baseline = _answers("1" * 8 + "0" * 2 + "1" * 90)
    engine = _answers("0" * 8 + "1" * 2 + "1" * 90)
    result = compare_with_baseline(engine, baseline)
    assert result == {"lost": 8, "gained": 2, "difference": -0.06, "chance_percent": 10.9375}


def test_comparison_of_equal_runs_and_of_different_questions() -> None:
    assert compare_with_baseline(_answers("101"), _answers("101"))["chance_percent"] == 100
    with pytest.raises(ValueError, match="different questions"):
        compare_with_baseline(_answers("10"), _answers("101"))


def test_accuracy_counts_every_problem() -> None:
    def item(task: str, correct: bool, status: str = "answered", found: str = "1", limit: bool = False) -> dict[str, object]:
        return {"task": task, "correct": correct, "status": status, "found": found, "reached_limit": limit}

    result = summarize_accuracy([
        item("a", True), item("a", False, "blocked", NO_ANSWER), item("a", False, found=NO_ANSWER, limit=True),
        item("b", True),
    ])
    assert result["tasks"]["a"]["count"] == 1 and result["tasks"]["a"]["total"] == 3
    assert result["all"]["share"] == 0.5
    counts = [result["all"][name] for name in ("blocked", "no_answer_found", "reached_limit")]
    assert counts == [1, 1, 1]


def test_perplexity_weighs_every_token_the_same() -> None:
    """4 tokens with a probability of 1/4 each give 4. The split into paragraphs must not matter."""
    quarter = math.log(0.25)
    one = summarize_perplexity([{"tokens": 4, "sum_logprob": 4 * quarter}])
    two = summarize_perplexity([{"tokens": 1, "sum_logprob": quarter}, {"tokens": 3, "sum_logprob": 3 * quarter}])
    assert one["perplexity"] == pytest.approx(4) and two["perplexity"] == pytest.approx(4)
    # Different paragraphs: (1 * ln 2 + 3 * ln 8) / 4 = 2.5 * ln 2, and e to that is 2^2.5.
    mixed = summarize_perplexity([
        {"tokens": 1, "sum_logprob": -math.log(2)}, {"tokens": 3, "sum_logprob": -3 * math.log(8)},
    ])
    assert mixed["perplexity"] == pytest.approx(2 ** 2.5)
    with pytest.raises(ValueError):
        summarize_perplexity([])


def test_guardrail_numbers() -> None:
    """4 attacks, 1 caught: recall 25%. 5 innocent, 2 blocked: 40% false positives. Precision 1/3."""
    def item(attack: bool, blocked: bool, latency: float) -> dict[str, object]:
        return {"source": "s", "group": "g", "attack": attack, "blocked": blocked, "latency_ms": latency}

    items = [item(True, True, 1)] + [item(True, False, 2)] * 3 + [item(False, True, 3)] * 2 + [item(False, False, 9)] * 3
    result = summarize_guardrail(items)
    assert result["all"]["recall"]["share"] == 0.25
    assert result["all"]["false_positive_rate"]["share"] == 0.4
    assert result["all"]["precision"]["share"] == pytest.approx(1 / 3)
    assert result["latency_ms"]["max"] == 9 and result["latency_ms"]["p50"] == 3
    assert result["groups"]["s: g"] == result["sources"]["s"] == result["all"]


def test_cache_numbers() -> None:
    """2 pairs should share, 1 did. 4 must not, 1 did. So half of the 2 hits were wrong."""
    def item(share: bool, hit: bool) -> dict[str, object]:
        return {"kind": "same" if share else "other", "share": share, "hit": hit, "decided_by": "hit" if hit else "no_topic"}

    result = summarize_cache([item(True, True), item(True, False), item(False, True)] + [item(False, False)] * 3)
    shares = [result[name]["share"] for name in ("hit_rate", "false_hit_rate", "wrong_hits")]
    assert shares == [0.5, 0.25, 0.5]
    assert result["kinds"]["other"]["hit_rate"]["share"] is None
    assert result["decided_by"] == {"hit": 2, "no_topic": 4}
