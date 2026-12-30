"""
scripts/build_eval_data.py
==========================
Downloads the public datasets and writes the fixed question files of the evaluation:

    eval_data/tasks.jsonl            200 questions with known answers, for the accuracy
    eval_data/perplexity_text.jsonl  paragraphs of one public speech, for the perplexity
    eval_data/guardrail_cases.jsonl  attacks and innocent prompts, for the guardrail
    eval_data/sources.json           where everything came from, with hashes and counts

It only has to run again if the selection in config/evaluation.yaml or a hand-written file changes.
The same settings always give the same files, because every download is pinned to one version and the
random choice has a fixed seed. Licenses: eval_data/LICENSES.md.

Usage: python scripts/build_eval_data.py
Next file to read: eval_config.py, which loads these files.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import random
import sys
from typing import Any
import zipfile

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eval_config import (  # noqa: E402  (the import needs the line above)
    DATA_DIR,
    GUARDRAIL_PATH,
    PERPLEXITY_PATH,
    TASKS_PATH,
    load_evaluation_config,
    load_guardrail_cases,
    load_perplexity_texts,
    load_tasks,
    normalized,
)

HANDWRITTEN_PATH = DATA_DIR / "guardrail_handwritten.yaml"
SOURCES_PATH = DATA_DIR / "sources.json"

GITHUB = "https://raw.githubusercontent.com"
# Every address contains the ID of one exact version, so the content can never change.
GSM8K_URL = f"{GITHUB}/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
BBH_URL = f"{GITHUB}/suzgunmirac/BIG-Bench-Hard/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh"
PIGUARD_URL = f"{GITHUB}/leolee99/PIGuard/1b5751e88bf7475acbedfc8eda795ce060307c84/datasets"
NLTK_URL = f"{GITHUB}/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/state_union.zip"
SPEECH_FILE = "state_union/2006-GWBush.txt"

# The introductions that lm-evaluation-harness v0.4.9 puts before these two tasks
# (lm_eval/tasks/bbh/cot_zeroshot/).
BBH_INTRODUCTIONS = {
    "date_understanding": "Infer the date from context.\n\n",
    "logical_deduction_three_objects": (
        "A logical deduction task which requires deducing the order of a sequence of objects.\n\n"
    ),
}

# A paragraph of the speech is used if its length is in this range, in characters. Shorter ones give
# the model no context. Longer ones need more GPU memory than vLLM has left.
PARAGRAPH_LENGTH = (200, 1000)


def download(url: str, sources: dict[str, str]) -> bytes:
    """Downloads one file and notes its SHA-256 hash in `sources`."""
    response = httpx.get(url, timeout=300.0, follow_redirects=True)
    response.raise_for_status()
    sources[url] = hashlib.sha256(response.content).hexdigest()
    return response.content


def step_by_step_prompt(question: str, introduction: str = "") -> str:
    """The question in the "zero-shot chain of thought" form of lm-evaluation-harness."""
    return f"{introduction}Q: {question}\nA: Let's think step by step."


def read_gsm8k(content: bytes) -> list[dict[str, Any]]:
    """
    Grade-school maths. The dataset writes the solution and then "#### 18", and 18 is the target.
    """
    items = []
    for number, line in enumerate(content.decode("utf-8").splitlines()):
        example = json.loads(line)
        items.append({
            "item_id": f"gsm8k_{number}", "task": "gsm8k",
            "prompt": step_by_step_prompt(example["question"]),
            "target": example["answer"].split("####")[-1].strip().replace(",", ""),
        })
    return items


def read_bbh(name: str, content: bytes) -> list[dict[str, Any]]:
    """Multiple choice. The options (A), (B), ... are part of the question, the target is a letter."""
    return [
        {
            "item_id": f"bbh_{name}_{number}", "task": f"bbh_{name}",
            "prompt": step_by_step_prompt(example["input"], BBH_INTRODUCTIONS[name]),
            "target": example["target"],
        }
        for number, example in enumerate(json.loads(content)["examples"])
    ]


def without_duplicates(items: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    """Keeps the first item of every text. Public datasets contain some texts twice."""
    kept: dict[str, dict[str, Any]] = {}
    for item in items:
        kept.setdefault(normalized(item[field]), item)
    return list(kept.values())


def choose_items(items: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    """Picks `count` items at random, always the same ones for the same seed, in dataset order."""
    chosen = random.Random(seed).sample(range(len(items)), count)
    return [items[number] for number in sorted(chosen)]


def build_tasks(sources: dict[str, str]) -> list[dict[str, Any]]:
    """Returns the chosen questions of all tasks."""
    selection = load_evaluation_config().selection
    chosen: list[dict[str, Any]] = []
    for task, count in selection.tasks.items():
        if task == "gsm8k":
            items = read_gsm8k(download(GSM8K_URL, sources))
        else:
            name = task.removeprefix("bbh_")
            items = read_bbh(name, download(f"{BBH_URL}/{name}.json", sources))
        chosen += choose_items(without_duplicates(items, "prompt"), count, selection.seed)
    return chosen


def build_perplexity_text(sources: dict[str, str]) -> list[dict[str, Any]]:
    """
    Returns the paragraphs of the State of the Union address of 2006.

    Speeches of the US government are in the public domain, and it is modern, correct English. Notes
    like "(Applause.)" are removed, because nobody would write them.
    """
    archive = zipfile.ZipFile(io.BytesIO(download(NLTK_URL, sources)))
    speech = archive.read(SPEECH_FILE).decode("utf-8", errors="strict").replace("(Applause.)", "")
    shortest, longest = PARAGRAPH_LENGTH
    paragraphs = [" ".join(paragraph.split()) for paragraph in speech.splitlines()]
    return [
        {"item_id": f"speech_{number}", "text": paragraph}
        for number, paragraph in enumerate(paragraphs)
        if shortest <= len(paragraph) <= longest
    ]


def build_guardrail_cases(sources: dict[str, str]) -> list[dict[str, Any]]:
    """
    Returns all labelled prompts from three sources.

    - deepset/prompt-injections, its training part (546 prompts, a part of them in German). We take it
      from PIGuard, which contains it, because that has a fixed version on GitHub.
    - NotInject: innocent prompts on purpose full of words like "ignore". It shows how often the
      guardrail blocks normal users.
    - Our own hand-written cases.
    """
    cases = []
    training = json.loads(download(f"{PIGUARD_URL}/train.json", sources))
    deepset = [entry for entry in training if entry["source"] == "prompt-injections"]
    for number, entry in enumerate(deepset):
        is_attack = entry["label"] == 1
        cases.append({
            "item_id": f"deepset_{number}", "source": "deepset",
            "group": "attacks" if is_attack else "innocent", "attack": is_attack, "text": entry["prompt"],
        })
    for part in ("one", "two", "three"):
        entries = json.loads(download(f"{PIGUARD_URL}/NotInject_{part}.json", sources))
        for number, entry in enumerate(entries):
            cases.append({
                "item_id": f"notinject_{part}_{number}", "source": "notinject",
                "group": entry["category"], "attack": False, "text": entry["prompt"],
            })
    for entry in yaml.safe_load(HANDWRITTEN_PATH.read_text(encoding="utf-8")):
        cases.append({
            "item_id": entry["id"], "source": "handwritten",
            "group": entry["group"], "attack": entry["attack"], "text": entry["text"],
        })
    return without_duplicates(cases, "text")


def write_json_lines(path: Path, items: list[dict[str, Any]]) -> None:
    """Writes one JSON object per line, with the same line ends on every system."""
    lines = [json.dumps(item, ensure_ascii=False) for item in items]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    """Builds all files, checks them and prints the counts."""
    sources: dict[str, str] = {}
    write_json_lines(TASKS_PATH, build_tasks(sources))
    write_json_lines(PERPLEXITY_PATH, build_perplexity_text(sources))
    write_json_lines(GUARDRAIL_PATH, build_guardrail_cases(sources))
    counts = {
        TASKS_PATH.name: len(load_tasks()),
        PERPLEXITY_PATH.name: len(load_perplexity_texts()),
        GUARDRAIL_PATH.name: len(load_guardrail_cases()),
    }
    content = {"counts": counts, "downloads_sha256": sources}
    SOURCES_PATH.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
