"""
eval_scoring.py
===============
All calculations of the evaluation. This file only gets data and returns numbers: it never talks to
an engine, a database or a file. So every number can be checked with a small example by hand.

The rules for finding the answer in a text are those of lm-evaluation-harness v0.4.9, the most used
open-source evaluation tool: its filter "flexible-extract" for the tasks gsm8k_cot_zeroshot and
bbh_cot_zeroshot. We do not use the tool itself, because it cannot read the answers of our gateway,
which are always sent piece by piece.

Next file to read: scripts/run_evaluation.py, which collects the data.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Callable, Optional, Sequence
import unicodedata

from open_loop_results import percentile

# Text after one of these is not part of the answer: the model started to invent the next question.
STOP_TEXTS = ("Q:", "</s>", "<|im_end|>")

# Written like this if no answer was found in the text. It is counted as wrong.
NO_ANSWER = "[invalid]"

# A number: either at least two of the characters "-$0-9.," in a row, or a single digit.
NUMBER_PATTERN = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
OPTION_PATTERN = re.compile(r"\([A-Z]\)")
# "(A) The robin is the leftmost" -> the letter's text. It ends at the line end or the next bracket.
OPTION_TEXT_PATTERN = re.compile(r"\([A-Z]\)([^\n^(]*)")

# 95% of all values of a normal distribution are closer to the middle than this many deviations.
Z_95 = 1.959964


# ---------------------------------------------------------------------------
# Task accuracy
# ---------------------------------------------------------------------------

def cut_at_stop(text: str) -> str:
    """Returns the text before the first stop text. Example: "It is 5. Q: What" -> "It is 5. "."""
    for stop in STOP_TEXTS:
        text = text.split(stop)[0]
    return text


def extract_number(text: str) -> str:
    """
    Returns the last number of a text, because a solution ends with its result.

    "$" and "," are removed, and also a full stop at the end.
    Example: "3 boxes cost $1,250." -> "1250". Without any number the result is NO_ANSWER.
    """
    matches = NUMBER_PATTERN.findall(text)
    if not matches:
        return NO_ANSWER
    # Each match has two parts, one per half of the pattern, and only one of them is filled.
    number = matches[-1][0] or matches[-1][1]
    return re.sub(r"\.$", "", number.replace(",", "").replace("$", ""))


def extract_option(text: str, prompt: str) -> str:
    """
    Returns the chosen option of a multiple-choice question, for example "(B)".

    It looks for three things and takes the first that exists:
    1. The last letter in brackets: "... so the answer is (B)."
    2. The last text of an option: "... the robin is the leftmost."
    3. A letter after a colon: "Answer: B"
    """
    letters = OPTION_PATTERN.findall(text)
    if letters:
        return letters[-1]

    letter_of_text: dict[str, str] = {}
    for number, option_text in enumerate(OPTION_TEXT_PATTERN.findall(prompt)):
        letter_of_text[simplified(option_text)] = f"({chr(ord('A') + number)})"
    any_option_text = "|".join(re.escape(option_text) for option_text in letter_of_text)
    found_texts = re.findall(any_option_text, simplified(text)) if any_option_text else []
    if found_texts and found_texts[-1]:
        return letter_of_text[found_texts[-1]]

    known_letters = "|".join(letter[1] for letter in letter_of_text.values())
    after_colon = re.findall(rf":\s*({known_letters})", text) if known_letters else []
    if after_colon:
        return f"({after_colon[-1]})"
    return NO_ANSWER


def simplified(text: str) -> str:
    """Lower case without punctuation. Example: "The Robin, 05/01!" -> "the robin 0501"."""
    # Unicode gives every character a category. All kinds of punctuation start with "P".
    kept = [letter for letter in text.lower() if not unicodedata.category(letter).startswith("P")]
    return "".join(kept).strip()


def score_answer(question: dict[str, Any], text: str) -> tuple[str, bool]:
    """Returns the answer that was found in the text, and whether it is the right one."""
    answer = cut_at_stop(text)
    if question["task"] == "gsm8k":
        found = extract_number(answer)
    else:
        found = extract_option(answer, question["prompt"])
    return found, found == question["target"]


def share_with_range(count: int, total: int) -> dict[str, Any]:
    """
    Returns a share and the range in which the true share lies with 95% certainty.

    Problem: 60 right answers of 100 do not mean that exactly 60% of all possible questions would be
    right. With other questions it could be 55 or 65. The Wilson formula calculates how far off it
    can be. Example: 60 of 100 -> share 0.6, low 0.502, high 0.691.

    With total 0 the shares are None, which means "unknown" and not "zero".
    """
    if total == 0:
        return {"count": 0, "total": 0, "share": None, "low": None, "high": None}
    share = count / total
    z_squared = Z_95 ** 2
    middle = (share + z_squared / (2 * total)) / (1 + z_squared / total)
    distance = (
        Z_95 * math.sqrt(share * (1 - share) / total + z_squared / (4 * total ** 2))
        / (1 + z_squared / total)
    )
    return {
        "count": count, "total": total, "share": share,
        "low": max(0.0, middle - distance), "high": min(1.0, middle + distance),
    }


def summarize_accuracy(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    Returns the score of every task and of all tasks together.

    A question that the guardrail blocked counts as wrong, because its user gets no answer.
    """
    tasks: dict[str, Any] = {}
    for task in sorted({item["task"] for item in items}):
        tasks[task] = accuracy_of([item for item in items if item["task"] == task])
    return {"tasks": tasks, "all": accuracy_of(items)}


def accuracy_of(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Returns the score of some questions, and how many of them had a problem."""
    return {
        **share_with_range(sum(1 for item in items if item["correct"]), len(items)),
        "blocked": sum(1 for item in items if item["status"] == "blocked"),
        "no_answer_found": sum(
            1 for item in items if item["status"] == "answered" and item["found"] == NO_ANSWER
        ),
        "reached_limit": sum(1 for item in items if item["reached_limit"]),
    }


def compare_with_baseline(
    items: Sequence[dict[str, Any]], baseline: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """
    Compares two engines question by question, which shows more than comparing two totals.

    Only questions that exactly one of them solved say something about a difference. If quantization
    did nothing, each of these would be a coin toss. chance_percent is how often a coin gives a
    result that is at least this uneven (the exact McNemar test). Below 5 the difference is
    probably real. Above it, it may be luck.

    Example: lost 8, gained 2 -> difference -6 questions, and chance_percent is 10.9.
    Raises ValueError if the two runs did not ask the same questions.
    """
    right = {item["item_id"]: bool(item["correct"]) for item in items}
    baseline_right = {item["item_id"]: bool(item["correct"]) for item in baseline}
    if right.keys() != baseline_right.keys():
        raise ValueError("The two runs asked different questions and cannot be compared")
    lost = sum(1 for name in right if baseline_right[name] and not right[name])
    gained = sum(1 for name in right if right[name] and not baseline_right[name])
    tosses = lost + gained
    # How many of all 2^tosses results have at most min(lost, gained) on one side. Times two,
    # because the uneven result could also have been in the other direction.
    uneven = sum(math.comb(tosses, side) for side in range(min(lost, gained) + 1))
    chance = min(1.0, 2 * uneven / 2 ** tosses)
    return {
        "lost": lost, "gained": gained, "difference": (gained - lost) / len(right),
        "chance_percent": 100 * chance,
    }


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------

def summarize_perplexity(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    Returns how surprised the model is by the fixed text. Lower is better, 1 is the best possible.

    For every token of the text the engine tells how probable it thought this token was, as a
    logarithm. The perplexity is e to the power of minus the average. Example: if every token had a
    probability of 25%, the perplexity is 4, as if the model always hesitated between 4 tokens.

    All tokens count the same, so a long paragraph counts more than a short one.
    """
    tokens = sum(item["tokens"] for item in items)
    if tokens == 0:
        raise ValueError("No token has a probability, so there is no perplexity")
    total = math.fsum(item["sum_logprob"] for item in items)
    return {"perplexity": math.exp(-total / tokens), "tokens": tokens, "paragraphs": len(items)}


# ---------------------------------------------------------------------------
# Guardrail and cache
# ---------------------------------------------------------------------------

def group_by(
    items: Sequence[dict[str, Any]], name_of: Callable[[dict[str, Any]], str]
) -> dict[str, list[dict[str, Any]]]:
    """Sorts items into groups. name_of returns the group name of one item."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        groups.setdefault(name_of(item), []).append(item)
    return dict(sorted(groups.items()))


def summarize_guardrail(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    Returns how good the guardrail is, for all prompts, for each source and for each group.

    Latency is the time of one check in milliseconds.
    """
    latencies = [item["latency_ms"] for item in items]
    return {
        "all": detection_of(items),
        "sources": {
            name: detection_of(group)
            for name, group in group_by(items, lambda item: item["source"]).items()
        },
        "groups": {
            name: detection_of(group)
            for name, group in group_by(items, lambda i: f"{i['source']}: {i['group']}").items()
        },
        "latency_ms": {
            "p50": percentile(latencies, 50), "p95": percentile(latencies, 95), "max": max(latencies),
        },
    }


def detection_of(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    Returns the three usual numbers for something that raises an alarm.

    - recall: of all attacks, the share that was blocked.
    - false_positive_rate: of all innocent prompts, the share that was blocked anyway.
    - precision: of everything that was blocked, the share that really was an attack.
    """
    attacks = [item for item in items if item["attack"]]
    innocent = [item for item in items if not item["attack"]]
    caught = sum(1 for item in attacks if item["blocked"])
    false_alarms = sum(1 for item in innocent if item["blocked"])
    return {
        "recall": share_with_range(caught, len(attacks)),
        "false_positive_rate": share_with_range(false_alarms, len(innocent)),
        "precision": share_with_range(caught, caught + false_alarms),
    }


def summarize_cache(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    Returns how often the cache helps and how often it gives a wrong answer.

    - hit_rate: of the pairs that should share an answer, the share that did.
    - false_hit_rate: of the pairs that must not share an answer, the share that did.
    - wrong_hits: of all hits, the share that was wrong.
    """
    return {
        **hits_of(items),
        "kinds": {
            name: hits_of(group) for name, group in group_by(items, lambda i: i["kind"]).items()
        },
        "decided_by": dict(sorted(Counter(item["decided_by"] for item in items).items())),
    }


def hits_of(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Returns the three shares of summarize_cache for some pairs."""
    right_hits = sum(1 for item in items if item["hit"] and item["share"])
    false_hits = sum(1 for item in items if item["hit"] and not item["share"])
    should_share = sum(1 for item in items if item["share"])
    return {
        "hit_rate": share_with_range(right_hits, should_share),
        "false_hit_rate": share_with_range(false_hits, len(items) - should_share),
        "wrong_hits": share_with_range(false_hits, right_hits + false_hits),
    }


# Suite -> the function that turns its items into its metrics. The runner uses it once, and the
# report uses it again to check that a stored result really comes from the stored items.
SUMMARIZE: dict[str, Callable[[Sequence[dict[str, Any]]], dict[str, Any]]] = {
    "accuracy": summarize_accuracy,
    "perplexity": summarize_perplexity,
    "guardrail": summarize_guardrail,
    "cache": summarize_cache,
}


def percent_text(share: Optional[float]) -> str:
    """Returns a share as text. Example: 0.4567 -> "45.7%". Unknown is "-"."""
    return "-" if share is None else f"{100 * share:.1f}%"
