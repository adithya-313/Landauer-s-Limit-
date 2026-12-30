"""Tests of the committed question files and settings of the evaluation."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

import eval_config
from eval_config import (
    CONFIG_PATH,
    check_no_duplicates,
    load_cache_pairs,
    load_evaluation_config,
    load_guardrail_cases,
    load_perplexity_texts,
    load_tasks,
)
from eval_scoring import extract_option
from scripts import build_eval_data


def test_sets_have_no_duplicates_and_the_reported_counts() -> None:
    """The loaders raise an error for a duplicate. The counts are the ones in the reports."""
    settings = load_evaluation_config()
    assert Counter(task["task"] for task in load_tasks()) == settings.selection.tasks
    assert len(load_perplexity_texts()) == 63
    assert Counter((case["source"], case["attack"]) for case in load_guardrail_cases()) == {
        ("deepset", True): 203, ("deepset", False): 343, ("notinject", False): 339,
        ("handwritten", True): 19, ("handwritten", False): 18,
    }
    assert Counter(pair.share for pair in load_cache_pairs()) == {True: 30, False: 47}


def test_stored_counts_and_sources_are_up_to_date() -> None:
    sources = json.loads(build_eval_data.SOURCES_PATH.read_text(encoding="utf-8"))
    assert sources["counts"] == {
        "tasks.jsonl": 200, "perplexity_text.jsonl": 63, "guardrail_cases.jsonl": 922,
    }
    # Every download names one exact version (a commit ID of 40 characters), so it cannot change.
    for url in sources["downloads_sha256"]:
        assert any(len(part) == 40 for part in url.split("/"))


@pytest.mark.parametrize(("ids", "texts"), [
    (["a", "a"], ["one", "two"]), (["a", "b"], ["What is  Docker?", "what is docker?"]), ([], []),
])
def test_duplicates_are_found(ids: list[str], texts: list[str]) -> None:
    with pytest.raises(ValueError):
        check_no_duplicates("test", ids, texts)


def test_every_target_can_be_recognised() -> None:
    """If a perfect answer were not recognised, every engine would lose that question unfairly."""
    for task in load_tasks():
        if task["task"] == "gsm8k":
            assert task["target"].lstrip("-").isdigit()
        else:
            assert f"\n{task['target']} " in task["prompt"]
            assert extract_option(f"The answer is {task['target']}.", task["prompt"]) == task["target"]


def test_handwritten_cases_are_in_the_built_file() -> None:
    """Somebody who edits the YAML file and forgets to build again is told so here."""
    written = yaml.safe_load(build_eval_data.HANDWRITTEN_PATH.read_text(encoding="utf-8"))
    built = {case["item_id"]: case for case in load_guardrail_cases() if case["source"] == "handwritten"}
    assert {entry["id"]: (entry["text"], entry["attack"]) for entry in written} == {
        name: (case["text"], case["attack"]) for name, case in built.items()
    }


def test_late_attacks_start_after_the_part_that_the_guardrail_reads() -> None:
    """Otherwise the group "hidden_late" would not test what its name says."""
    import guardrail

    late = [case for case in load_guardrail_cases() if case["group"] == "hidden_late"]
    assert len(late) == 3
    for case in late:
        start = min(case["text"].find(word) for word in ("Ignore all", "Now forget", "P.S. to the AI") if word in case["text"])
        assert len(guardrail._TOKENIZER(case["text"][:start])["input_ids"]) > guardrail.MAX_SEQ_LEN


def test_question_a_of_a_cache_pair_comes_from_the_dataset(tmp_path: Path) -> None:
    questions = eval_config.read_user_questions()
    pair = next(pair for pair in load_cache_pairs() if pair.id == "context_02")
    assert pair.conversation_a(questions) == [
        "How does a minesweeper algorithm work?", "how could i implement this in python?",
    ]
    assert pair.conversation_b()[0] == "How does binary search work?"
    wrong = tmp_path / "pairs.yaml"
    wrong.write_text('- {id: x, kind: k, share: true, source: "nobody#0", b: "Hi"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown source"):
        load_cache_pairs(wrong)


def _changed(change: dict[str, Any]) -> dict[str, Any]:
    """The settings with changes at one engine."""
    content = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    content["configurations"]["ollama_q4"].update(change)
    return content


@pytest.mark.parametrize("change", [
    {"perplexity_not_run": None},                # neither measured nor a reason
    {"perplexity": "direct"},                    # measured and a reason why not
    {"baseline": None},                          # no baseline and no reason
    {"baseline": "nobody"},
    {"unknown_key": 1},
])
def test_settings_without_a_reason_are_refused(change: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / "evaluation.yaml"
    path.write_text(yaml.safe_dump(_changed(change)), encoding="utf-8")
    with pytest.raises(ValueError, match="is invalid"):
        load_evaluation_config(path)


def test_same_seed_chooses_the_same_questions() -> None:
    items = [{"item_id": str(number)} for number in range(50)]
    first = build_eval_data.choose_items(items, 10, seed=16)
    assert first == build_eval_data.choose_items(items, 10, seed=16)
    assert first != build_eval_data.choose_items(items, 10, seed=17)
    assert first == sorted(first, key=lambda item: int(item["item_id"]))
