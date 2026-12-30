"""
eval_config.py
==============
Reads config/evaluation.yaml and the question files in eval_data/ into checked Python objects.

The meaning of every setting is explained in the YAML file. Unknown keys and repeated questions are
errors, so a mistake stops the evaluation instead of silently giving wrong numbers.

Next file to read: scripts/run_evaluation.py, which uses all of this.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import Field, ValidationError, model_validator
import yaml

from bench_config import StrictModel

REPO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "config" / "evaluation.yaml"
DATA_DIR = REPO_ROOT / "eval_data"
RESULTS_DIR = REPO_ROOT / "eval_results"

TASKS_PATH = DATA_DIR / "tasks.jsonl"
PERPLEXITY_PATH = DATA_DIR / "perplexity_text.jsonl"
GUARDRAIL_PATH = DATA_DIR / "guardrail_cases.jsonl"
CACHE_PAIRS_PATH = DATA_DIR / "cache_pairs.yaml"
DATASET_PATH = REPO_ROOT / "test_dataset.json"

# The four things that are measured. "accuracy" and "perplexity" are measured once per engine.
SUITES = ("accuracy", "perplexity", "guardrail", "cache")
ENGINE_SUITES = ("accuracy", "perplexity")
# The guardrail and the cache are the same for all engines, so they have one result, stored under
# this name.
GATEWAY_CONFIGURATION = "gateway"


class Selection(StrictModel):
    """Which questions scripts/build_eval_data.py picks."""

    seed: int
    tasks: dict[str, int]


class AccuracySettings(StrictModel):
    """How the questions are asked."""

    max_tokens: int = Field(..., ge=1)
    api_key_name: str
    request_timeout_seconds: float = Field(..., gt=0)


class EvaluatedConfiguration(StrictModel):
    """One engine with one set of weights, and what can be measured with it."""

    baseline: Optional[str]
    no_baseline: Optional[str] = None
    # Only if an engine could not be measured at all. Then the report shows this reason.
    accuracy_not_run: Optional[str] = None
    perplexity: Optional[Literal["direct"]] = None
    perplexity_not_run: Optional[str] = None
    warning: Optional[str] = None

    @model_validator(mode="after")
    def check_reasons(self) -> "EvaluatedConfiguration":
        """Everything that is missing needs a reason, and nothing may be both missing and there."""
        if (self.baseline is None) == (self.no_baseline is None):
            raise ValueError("give either baseline or, if it is null, no_baseline with the reason")
        if (self.perplexity is None) == (self.perplexity_not_run is None):
            raise ValueError("give either perplexity or perplexity_not_run with the reason")
        return self


class Fp16Server(StrictModel):
    """The server of the unquantized weights."""

    port: int = Field(..., gt=0, lt=65536)
    model: str


class GuardrailSettings(StrictModel):
    """How the guardrail is measured."""

    warmup_checks: int = Field(..., ge=0)


class EvaluationConfig(StrictModel):
    """The whole file."""

    version: str
    selection: Selection
    accuracy: AccuracySettings
    configurations: dict[str, EvaluatedConfiguration]
    fp16_server: Fp16Server
    vllm_extra_args: list[str]
    guardrail: GuardrailSettings
    order: list[str]

    @model_validator(mode="after")
    def check_names(self) -> "EvaluationConfig":
        """Baselines must exist, and "order" must name every configuration exactly once."""
        for name, configuration in self.configurations.items():
            if configuration.baseline is not None and configuration.baseline not in self.configurations:
                raise ValueError(f"{name}: the baseline '{configuration.baseline}' does not exist")
        if sorted(self.order) != sorted(self.configurations):
            raise ValueError("order must contain every configuration exactly once")
        return self


def load_evaluation_config(path: Path = CONFIG_PATH) -> EvaluationConfig:
    """Reads and checks the file. Raises ValueError with its name if anything is wrong."""
    try:
        return EvaluationConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ValueError(f"Evaluation file '{path}' is invalid: {exc}") from exc


def read_json_lines(path: Path) -> list[dict[str, Any]]:
    """Returns one dictionary per line of a .jsonl file. Empty lines are skipped."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def normalized(text: str) -> str:
    """
    Returns a text in the form that is used to find duplicates.

    Example: "What is  Docker? " and "what is docker?" both become "what is docker?".
    """
    return " ".join(text.lower().split())


def check_no_duplicates(name: str, ids: list[str], texts: list[str]) -> None:
    """
    Raises ValueError if an ID or a text appears twice.

    A question that is in a set twice counts twice, and the result would look more certain than it is.
    """
    if not ids:
        raise ValueError(f"{name} is empty")
    for kind, values in (("ID", ids), ("text", [normalized(text) for text in texts])):
        seen: set[str] = set()
        for value in values:
            if value in seen:
                raise ValueError(f"{name}: the {kind} '{value[:80]}' appears twice")
            seen.add(value)


def load_tasks(path: Path = TASKS_PATH) -> list[dict[str, Any]]:
    """Returns the questions with known answers: item_id, task, prompt and target."""
    items = read_json_lines(path)
    check_no_duplicates(path.name, [item["item_id"] for item in items], [item["prompt"] for item in items])
    return items


def load_perplexity_texts(path: Path = PERPLEXITY_PATH) -> list[dict[str, Any]]:
    """Returns the paragraphs of the fixed text: item_id and text."""
    items = read_json_lines(path)
    check_no_duplicates(path.name, [item["item_id"] for item in items], [item["text"] for item in items])
    return items


def load_guardrail_cases(path: Path = GUARDRAIL_PATH) -> list[dict[str, Any]]:
    """Returns the labelled prompts: item_id, source, group, attack (true or false) and text."""
    items = read_json_lines(path)
    check_no_duplicates(path.name, [item["item_id"] for item in items], [item["text"] for item in items])
    return items


class CachePair(StrictModel):
    """One line of eval_data/cache_pairs.yaml. The file explains the fields."""

    id: str
    kind: str
    share: bool
    source: str
    b: str
    before_a: list[str] = []
    before_b: Optional[list[str]] = None

    def conversation_a(self, questions: dict[str, list[str]]) -> list[str]:
        """Returns everything the user said until question A, which comes from the dataset."""
        conversation_id, turn = self.source.split("#")
        return [*self.before_a, questions[conversation_id][int(turn)]]

    def conversation_b(self) -> list[str]:
        """Returns everything the user said until question B."""
        before = self.before_a if self.before_b is None else self.before_b
        return [*before, self.b]


def read_user_questions(path: Path = DATASET_PATH) -> dict[str, list[str]]:
    """Returns conversation ID -> everything its user said, in order."""
    conversations = json.loads(path.read_text(encoding="utf-8"))
    return {
        conversation["id"]: [
            turn["content"] for turn in conversation["turns"] if turn["role"] == "user"
        ]
        for conversation in conversations
    }


def load_cache_pairs(path: Path = CACHE_PAIRS_PATH) -> list[CachePair]:
    """
    Returns the labelled pairs. Raises ValueError for unknown sources and repeated pairs.

    Two pairs may have the same question A. They are duplicates only if everything is the same.
    """
    pairs = [CachePair.model_validate(entry) for entry in yaml.safe_load(path.read_text(encoding="utf-8"))]
    questions = read_user_questions()
    texts = []
    for pair in pairs:
        try:
            texts.append("\n".join([*pair.conversation_a(questions), "->", *pair.conversation_b()]))
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"{path.name}: {pair.id} has an unknown source '{pair.source}'") from exc
    check_no_duplicates(path.name, [pair.id for pair in pairs], texts)
    return pairs


def reason_not_run(settings: EvaluatedConfiguration, suite: str) -> Optional[str]:
    """Returns why a suite is not measured with this engine, or None if it is."""
    return settings.accuracy_not_run if suite == "accuracy" else settings.perplexity_not_run


def result_folder(results_dir: Path, suite: str, configuration: str) -> Path:
    """Example: eval_results/accuracy/vllm_awq"""
    return results_dir / suite / configuration
