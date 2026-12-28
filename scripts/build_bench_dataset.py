"""
scripts/build_bench_dataset.py
==============================
Turns test_dataset.json into the "custom" format of `vllm bench serve`: one JSON object per line
with a "prompt". Our own "prompt_id" and "category" stay in the line, and the tool ignores them.

The benchmark sends the lines from top to bottom, so request number 5 is always line number 5.
That is how a result finds its way back to a prompt ID.

Usage:
    python scripts/build_bench_dataset.py           writes bench_data/open_loop_prompts.jsonl
    python scripts/build_bench_dataset.py --check   only checks that the file is up to date
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE = REPO_ROOT / "test_dataset.json"
OUTPUT = REPO_ROOT / "bench_data" / "open_loop_prompts.jsonl"

# vLLM runs with room for 2048 tokens (config/benchmark.yaml). The answer needs 128 of them and
# the chat format about 30, so a prompt may have at most 1890. These two are longer, counted with
# the Qwen vocabulary. An engine would refuse them and every run would show the same two failures.
TOO_LONG_PROMPTS = {"aJYiPLO_12": 2087, "J410gdS_26": 2201}


def first_user_message(conversation: dict[str, Any]) -> str:
    """Returns the first question of the user. Some conversations start with the assistant."""
    for turn in conversation["turns"]:
        if turn["role"] == "user":
            return turn["content"]
    raise ValueError(f"Conversation '{conversation['id']}' has no user message")


def convert(conversations: list[dict[str, Any]]) -> str:
    """
    Returns the content of the output file.

    The categories take turns: one general, one coding, one reasoning and so on. A slow engine
    gets only the first 30 lines, and this way they still hold the same mix as all of them.
    """
    by_category: dict[str, list[dict[str, Any]]] = {}
    for conversation in conversations:
        if conversation["id"] not in TOO_LONG_PROMPTS:
            by_category.setdefault(conversation["category"], []).append(conversation)

    lines = []
    longest_category = max(len(group) for group in by_category.values())
    for position in range(longest_category):
        for category in sorted(by_category):
            if position < len(by_category[category]):
                conversation = by_category[category][position]
                line = {
                    "prompt_id": conversation["id"],
                    "category": category,
                    "prompt": first_user_message(conversation),
                }
                lines.append(json.dumps(line, ensure_ascii=False))
    return "\n".join(lines) + "\n"


def main() -> int:
    """Writes the file, or compares it with the source if --check is given."""
    parser = argparse.ArgumentParser(description="Build the prompt file for the benchmark tool.")
    parser.add_argument("--check", action="store_true", help="Only check the existing file.")
    args = parser.parse_args()

    content = convert(json.loads(SOURCE.read_text(encoding="utf-8")))
    if args.check:
        is_current = OUTPUT.is_file() and OUTPUT.read_text(encoding="utf-8") == content
        print("up to date" if is_current else f"{OUTPUT} does not match test_dataset.json")
        return 0 if is_current else 1
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote {len(content.splitlines())} prompts to {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
