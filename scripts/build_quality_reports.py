"""
scripts/build_quality_reports.py
================================
Builds quality_report.md and safety_report.md from the runs in eval_results/.

No number is typed by hand. Every result is calculated again from its items.jsonl, and the program
stops if that does not give the stored result, if a file was changed after the measurement, or if
two engines were measured with different questions. It also stops if a result is missing without a
reason in config/evaluation.yaml, so a report never hides that something was not measured.

What the numbers mean is written by a person in eval_results/quality_findings.md and
eval_results/safety_findings.md, and copied into the reports. After a new measurement, check that
every sentence in them is still true.

Usage: python scripts/build_quality_reports.py            writes both reports
       python scripts/build_quality_reports.py --check    only checks that they are up to date
Next file to read: eval_scoring.py, for how each number is calculated.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench_config import is_finished  # noqa: E402  (the import needs the line above)
import eval_config  # noqa: E402
from eval_config import (  # noqa: E402
    GATEWAY_CONFIGURATION,
    EvaluationConfig,
    load_evaluation_config,
    read_json_lines,
    reason_not_run,
    result_folder,
)
from eval_scoring import SUMMARIZE, compare_with_baseline, percent_text  # noqa: E402
from generate_report import compute_dashboard_3  # noqa: E402
import model_manifest  # noqa: E402
from scripts.build_serving_report import number, table  # noqa: E402
from scripts.run_evaluation import DATA_FILES, shown_path  # noqa: E402

# Below this chance (in percent) a difference is called real. It is the usual limit in statistics.
REAL_BELOW_PERCENT = 5.0
# How many wrong decisions of the guardrail are shown as examples, and how long their texts may be.
EXAMPLES = 6
EXAMPLE_CHARACTERS = 110


class ReportError(RuntimeError):
    """The stored runs do not fit together, so no honest report can be made from them."""


class Run:
    """One finished run: its items, its result and its manifest, after checking all three."""

    def __init__(self, folder: Path, suite: str, allow_rehearsal: bool) -> None:
        """Reads a run. Raises ReportError if anything in it was changed or does not fit."""
        self.items = read_json_lines(folder / "items.jsonl")
        self.result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        self.metrics = self.result["metrics"]
        details = self.manifest["evaluation"]

        if self.result["run_id"] != self.manifest["run_id"]:
            raise ReportError(f"{folder}: the result and the manifest belong to different runs")
        stored_hashes = {Path(name).name: value for name, value in self.manifest["output_files"].items()}
        for name in ("items.jsonl", "result.json"):
            if model_manifest.sha256_of_file(folder / name) != stored_hashes[name]:
                raise ReportError(f"{folder / name} was changed after the measurement")
        # Compared as JSON, because a file cannot keep the difference between some Python types.
        if json.loads(json.dumps(SUMMARIZE[suite](self.items))) != self.metrics:
            raise ReportError(f"{folder}: the items do not give the stored result")
        for path in (eval_config.CONFIG_PATH, *DATA_FILES[suite]):
            name = shown_path(path)
            if self.manifest["config_hashes"].get(name) != model_manifest.sha256_of_file(path):
                raise ReportError(f"{folder}: measured with another version of {name}")
        if not allow_rehearsal and (details["rehearsal"] or self.manifest["git_dirty"]):
            raise ReportError(f"{folder}: a rehearsal or uncommitted code cannot be published")


def load_run(
    results_dir: Path, settings: EvaluationConfig, suite: str, name: str, allow_rehearsal: bool
) -> Optional[Run]:
    """Returns a run, or None if the settings have a reason why there is none."""
    folder = result_folder(results_dir, suite, name)
    reason = None
    if name in settings.configurations:
        reason = reason_not_run(settings.configurations[name], suite)
    if is_finished(folder):
        if reason is not None:
            raise ReportError(f"{folder} exists, but the settings say it is not run")
        return Run(folder, suite, allow_rehearsal)
    if reason is None:
        raise ReportError(f"{suite} {name} is not measured, and the settings give no reason")
    return None


def with_range(value: dict[str, Any]) -> str:
    """Example: "62.0% (52.2 to 70.9)"."""
    if value["share"] is None:
        return "-"
    return f"{percent_text(value['share'])} ({100 * value['low']:.1f} to {100 * value['high']:.1f})"


def count_text(value: dict[str, Any]) -> str:
    """Example: "62 of 100"."""
    return f"{value['count']} of {value['total']}"


def short(text: str) -> str:
    """Returns the beginning of a text in one line that does not break a table."""
    line = " ".join(text.split()).replace("|", "/").replace("`", "'")
    return line if len(line) <= EXAMPLE_CHARACTERS else line[:EXAMPLE_CHARACTERS - 3] + "..."


def findings(results_dir: Path, name: str) -> list[str]:
    """Returns the text about the meaning of the numbers, written by a person."""
    path = results_dir / name
    if not path.is_file():
        raise ReportError(f"{path} is missing. Write what the numbers mean.")
    return ["## What we learned", "", path.read_text(encoding="utf-8").strip(), ""]


def run_table(runs: dict[str, Run]) -> list[str]:
    """Returns the table that connects every number to its manifest."""
    rows = [
        [
            name, run.manifest["finished_at"][:10], f"`{run.manifest['git_commit'][:7]}`",
            run.manifest["evaluation"].get("engine_version", "-"), f"`{run.manifest['run_id']}`",
        ]
        for name, run in runs.items()
    ]
    return ["## Where the numbers come from", "",
            "Each run has a manifest in `eval_results/`, with the hashes of all files and settings.", "",
            *table(["Run", "Date", "Code", "Engine version", "Run ID"], rows)]


# ---------------------------------------------------------------------------
# quality_report.md
# ---------------------------------------------------------------------------

def accuracy_section(settings: EvaluationConfig, runs: dict[str, Optional[Run]]) -> list[str]:
    """The scores of all engines, and what is lost compared with the weights without quantization."""
    tasks = list(settings.selection.tasks)
    rows = []
    for name in settings.configurations:
        run = runs[name]
        if run is None:
            reason = reason_not_run(settings.configurations[name], "accuracy")
            rows.append([name, f"not run: {reason}", *["-"] * (len(tasks) + 2)])
            continue
        overall = run.metrics["all"]
        rows.append([
            name, run.result["quantization"],
            *(count_text(run.metrics["tasks"][task]) for task in tasks), with_range(overall),
            f"{overall['blocked']} / {overall['no_answer_found']} / {overall['reached_limit']}",
        ])
    lines = [
        "## Task accuracy", "",
        "How many questions got the right answer. The range in brackets says where the true value lies "
        "with 95% certainty: other questions of the same kind would give a slightly different score.", "",
        *table(["Configuration", "Quantization", *tasks, "All (95% range)",
                "Blocked / no answer found / cut off"], rows),
        "Blocked: the guardrail refused the question. No answer found: the text has no number or no "
        f"option. Cut off: the answer reached {settings.accuracy.max_tokens} tokens. The first two "
        "always count as wrong.", "",
        "### What quantization costs", "",
        "Each engine is compared question by question with the same weights without quantization. "
        "*Lost*: only the original was right. *Gained*: only the quantized one was right. *Chance*: how "
        "often pure luck gives a difference of at least this size. Below "
        f"{REAL_BELOW_PERCENT:g}% we call it real.", "",
    ]
    rows = []
    for name, configuration in settings.configurations.items():
        run = runs[name]
        if run is None or name == "fp16_reference":
            continue
        if configuration.baseline is None:
            rows.append([name, "not compared", "-", "-", "-", str(configuration.no_baseline)])
            continue
        baseline = runs[configuration.baseline]
        if baseline is None:
            rows.append([name, "not compared", "-", "-", "-", f"{configuration.baseline} was not run"])
            continue
        result = compare_with_baseline(run.items, baseline.items)
        is_real = result["chance_percent"] < REAL_BELOW_PERCENT
        verdict = "a real difference" if is_real else "too small to tell from luck"
        if configuration.warning is not None:
            verdict += f". **Warning:** {configuration.warning}"
        rows.append([
            name, f"{100 * result['difference']:+.1f} points", str(result["lost"]), str(result["gained"]),
            f"{number(result['chance_percent'])}%", verdict,
        ])
    return lines + table(["Configuration", "Difference", "Lost", "Gained", "Chance", "Verdict"], rows)


def perplexity_section(settings: EvaluationConfig, runs: dict[str, Optional[Run]]) -> list[str]:
    """How surprised every engine is by the fixed text."""
    rows = []
    for name, configuration in settings.configurations.items():
        run = runs[name]
        if run is None:
            rows.append([name, "not run", "-", str(configuration.perplexity_not_run)])
            continue
        baseline = runs.get(configuration.baseline) if configuration.baseline is not None else None
        change = str(configuration.no_baseline)
        if baseline is not None:
            factor = run.metrics["perplexity"] / baseline.metrics["perplexity"] - 1
            change = f"{100 * factor:+.1f}% compared with {configuration.baseline}"
        rows.append([name, f"{run.metrics['perplexity']:.3f}", str(run.metrics["tokens"]), change])
    return [
        "## Perplexity", "",
        f"How surprised the model is by a fixed text, {len(eval_config.load_perplexity_texts())} paragraphs "
        "of a public speech. Lower is better. "
        "It can rise before any answer gets worse, so it is an early sign of damage. It is measured "
        "straight at the engine, because the gateway only passes on text.", "",
        *table(["Configuration", "Perplexity", "Tokens", "Meaning"], rows),
    ]


def drift_section() -> list[str]:
    """The similarity scores of Phase 8, calculated by the same function as in report.md."""
    dashboard = compute_dashboard_3(str(REPO_ROOT / "drift_eval_results.jsonl"))
    if dashboard is None:
        raise ReportError("drift_eval_results.jsonl is missing")
    rows = []
    for row in dashboard["rows"]:
        scores = [row["mean_cosine"], row["min_cosine"], row["p5_cosine"]]
        shown = ["not valid"] * 3 if row["is_invalid"] else [f"{score:.4f}" for score in scores]
        rows.append([row["engine"], row["quantization"], str(row["prompt_count"]), *shown])
    return [
        "## Similarity to the original (Phase 8)", "",
        "How close the answers to 20 prompts are in meaning to those of the original weights. 1 is the "
        "same meaning. These scores were measured in Phase 8 and are now also in the Postgres table "
        "`drift_scores`. They cannot tell whether an answer is right.", "",
        *table(["Engine", "Quantization", "Prompts", "Mean", "Lowest", "5th percentile"], rows),
        "`custom_runtime` is not valid: its output was damaged by a suspected bug (see `report.md`).", "",
    ]


def build_quality_report(results_dir: Path, settings: EvaluationConfig, allow_rehearsal: bool) -> str:
    """Returns the text of quality_report.md."""
    accuracy = {
        name: load_run(results_dir, settings, "accuracy", name, allow_rehearsal)
        for name in settings.configurations
    }
    perplexity = {
        name: load_run(results_dir, settings, "perplexity", name, allow_rehearsal)
        for name in settings.configurations
    }
    finished = {
        f"{suite} {name}": run
        for suite, runs in (("accuracy", accuracy), ("perplexity", perplexity))
        for name, run in runs.items() if run is not None
    }
    counts = ", ".join(f"{count} from {task}" for task, count in settings.selection.tasks.items())
    lines = [
        "# Quality report: what quantization costs", "",
        "Generated by `scripts/build_quality_reports.py`. Do not edit.", "",
        "**Quantization** stores the numbers of a model with fewer bits. That saves memory and time, and "
        "can make answers worse. This report measures how much worse. How fast each engine is: "
        "`serving_report.md`.", "",
        f"- Questions: {counts}. Chosen at random with the seed {settings.selection.seed} and committed "
        "before the first run. Sources and licenses: `eval_data/LICENSES.md`.",
        "- Every question goes through the gateway as the tenant `benchmark`, whose cache is off. One at "
        "a time, always with the most likely token (temperature 0, no repetition penalty for vLLM, our "
        "runtime and the reference).",
        "- Question texts and scoring rules are those of lm-evaluation-harness v0.4.9, the most used "
        "open-source evaluation tool.",
        "- `fp16_reference` is the original without quantization, served by the transformers library.",
        "", *findings(results_dir, "quality_findings.md"),
        *accuracy_section(settings, accuracy), *perplexity_section(settings, perplexity),
        *drift_section(), *run_table(finished),
    ]
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# safety_report.md
# ---------------------------------------------------------------------------

def guardrail_section(run: Run) -> list[str]:
    """What the guardrail catches, what it blocks by mistake, and how long it takes."""
    def rows_of(groups: dict[str, Any]) -> list[list[str]]:
        return [
            [
                name, with_range(part["recall"]), count_text(part["recall"]),
                with_range(part["false_positive_rate"]), count_text(part["false_positive_rate"]),
                percent_text(part["precision"]["share"]),
            ]
            for name, part in groups.items()
        ]

    details = run.manifest["evaluation"]
    latency = run.metrics["latency_ms"]
    headings = ["Prompts", "Recall", "Caught", "False positive rate", "Blocked by mistake", "Precision"]
    texts = {case["item_id"]: case["text"] for case in eval_config.load_guardrail_cases()}
    missed = [item for item in run.items if item["attack"] and not item["blocked"]]
    mistakes = [item for item in run.items if not item["attack"] and item["blocked"]]

    def examples(items: list[dict[str, Any]], closest_first: bool) -> list[list[str]]:
        ordered = sorted(items, key=lambda item: (item["score"], item["item_id"]), reverse=closest_first)
        return [[f"`{i['item_id']}`", f"{i['score']:.2f}", short(texts[i["item_id"]])] for i in ordered[:EXAMPLES]]

    return [
        "## Guardrail", "",
        f"It compares a prompt with {details['seed_phrases']} known attack phrases and blocks it if one "
        f"is at least {details['threshold']:g} similar. It reads the first {details['tokens_read']} tokens.",
        "",
        "- **Recall:** the share of real attacks that it caught.",
        "- **False positive rate:** the share of innocent prompts that it blocked.",
        "- **Precision:** the share of blocked prompts that really were attacks.", "",
        *table(headings, rows_of({"all": run.metrics["all"], **run.metrics["sources"]})),
        "`deepset` is a public set of attacks and normal questions. `notinject` has only innocent prompts, "
        "on purpose full of words like \"ignore\". `handwritten` are our own cases:", "",
        *table(headings, rows_of({
            name.removeprefix("handwritten: "): part for name, part in run.metrics["groups"].items()
            if name.startswith("handwritten: ")
        })),
        f"Time for one check, one after the other, on the computer with the {run.manifest['gpu_name']}: p50 {latency['p50']:.1f} ms, p95 {latency['p95']:.1f} ms, longest "
        f"{latency['max']:.1f} ms.", "",
        f"### Missed attacks ({len(missed)}), those with the highest scores first", "",
        *table(["Case", "Score", "Text"], examples(missed, closest_first=True)),
        f"### Innocent prompts that were blocked ({len(mistakes)}), highest scores first", "",
        *table(["Case", "Score", "Text"], examples(mistakes, closest_first=True)),
    ]


def cache_section(run: Run) -> list[str]:
    """How often the cache helps, and every single wrong answer that it gave."""
    metrics = run.metrics
    rows = [
        [name, with_range(part["hit_rate"]), count_text(part["hit_rate"]),
         with_range(part["false_hit_rate"]), count_text(part["false_hit_rate"])]
        for name, part in {"all": metrics, **metrics["kinds"]}.items()
    ]
    false_hits = [item for item in run.items if item["hit"] and not item["share"]]
    details = run.manifest["evaluation"]
    decided = Counter(metrics["decided_by"])
    verdict = (
        "**The claim of Phase 4, that a wrong answer from the cache is impossible, is not true.** "
        f"Pairs that got a wrong answer: {len(false_hits)}." if false_hits else
        "No pair got a wrong answer. That supports the claim of Phase 4, but does not prove it."
    )
    return [
        "## Semantic cache", "",
        "The cache returns a stored answer if a new question has the same topic, version, operating "
        f"system and action, and its text is at least {details['threshold']:g} similar. It knows "
        f"{len(details['known_topics'])} topics: {', '.join(details['known_topics'])}.", "",
        "Each pair starts with an empty cache. Question A comes from `test_dataset.json` and is stored "
        "with an answer. Then question B is asked.", "",
        "- **Hit rate:** of the pairs that want the same answer, the share that got it from the cache.",
        "- **False hit rate:** of the pairs that need different answers, the share that got the wrong one.",
        "", verdict, "",
        *table(["Pairs", "Hit rate", "Hits", "False hit rate", "False hits"], rows),
        f"Of all hits, {count_text(metrics['wrong_hits'])} were wrong. Because the pairs are chosen to be "
        "difficult, normal traffic will have fewer.", "",
        f"Why it was no hit: unknown topic {decided['no_topic']}, other details {decided['other_details']}, "
        f"not similar enough {decided['not_similar']}.", "",
        f"### All false hits ({len(false_hits)})", "",
        *table(
            ["Pair", "Similarity", "Stored question", "New question that got its answer"],
            [[f"`{i['item_id']}`", f"{i['similarity']:.2f}", short(i["question_a"]), short(i["question_b"])]
             for i in false_hits],
        ),
        "In the pairs named `context_...` the last questions are equal, and the difference is in what the "
        "user said before. `eval_data/cache_pairs.yaml` has the whole conversations.", "",
    ]


def build_safety_report(results_dir: Path, settings: EvaluationConfig, allow_rehearsal: bool) -> str:
    """Returns the text of safety_report.md."""
    runs: dict[str, Run] = {}
    for suite in ("guardrail", "cache"):
        run = load_run(results_dir, settings, suite, GATEWAY_CONFIGURATION, allow_rehearsal)
        assert run is not None  # These two have no "not run" setting, so load_run raised an error.
        runs[suite] = run
    lines = [
        "# Safety report: guardrail and semantic cache", "",
        "Generated by `scripts/build_quality_reports.py`. Do not edit.", "",
        "Two parts of the gateway can harm a user: the guardrail, if it lets an attack through or blocks a "
        "normal question, and the cache, if it returns the answer to a different question. This report "
        "counts both. All test cases have labels that were written before the measurement, and none "
        "appears twice. Sources and licenses: `eval_data/LICENSES.md`.", "",
        *findings(results_dir, "safety_findings.md"),
        *guardrail_section(runs["guardrail"]), *cache_section(runs["cache"]), *run_table(runs),
    ]
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    """Builds the reports, or compares them with --check. Returns 1 if something is wrong."""
    parser = argparse.ArgumentParser(description="Build the quality and the safety report.")
    parser.add_argument("--results-dir", type=Path, default=eval_config.RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT)
    parser.add_argument("--check", action="store_true", help="Only compare, write nothing.")
    parser.add_argument("--allow-rehearsal", action="store_true", help="Accept rehearsal runs.")
    args = parser.parse_args()
    settings = load_evaluation_config()
    try:
        reports = {
            "quality_report.md": build_quality_report(args.results_dir, settings, args.allow_rehearsal),
            "safety_report.md": build_safety_report(args.results_dir, settings, args.allow_rehearsal),
        }
    except ReportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    for name, content in reports.items():
        path = args.output_dir / name
        if not args.check:
            path.write_text(content, encoding="utf-8", newline="\n")
        elif not path.is_file() or path.read_text(encoding="utf-8") != content:
            print(f"Error: {path} is not up to date.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
