"""
bench_config.py
===============
Reads config/benchmark.yaml into checked Python objects, and knows the folder layout of the results.

The meaning of every setting is explained in the YAML file, not here. Unknown keys are errors, so a
typing mistake in the file stops the benchmark instead of silently using a wrong method.
Next file to read: scripts/run_open_loop_bench.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
import yaml

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_BENCHMARK_PATH = REPO_ROOT / "config" / "benchmark.yaml"
PROMPT_FILE = REPO_ROOT / "bench_data" / "open_loop_prompts.jsonl"
CACHE_PROMPT_FILE = REPO_ROOT / "bench_data" / "cache_prompts.jsonl"

RequestPath = Literal["direct", "gateway"]


class StrictModel(BaseModel):
    """Base for all sections of the file. It refuses keys that it does not know."""

    model_config = ConfigDict(extra="forbid")


class Methodology(StrictModel):
    """How a measurement is made. The 2 to 5 seeds are also the number of repetitions."""

    seeds: list[int] = Field(..., min_length=2, max_length=5)
    warmup_requests: int = Field(..., ge=1)
    output_tokens: int = Field(..., ge=2)
    capacity_fractions: list[float] = Field(..., min_length=2)
    seconds_at_capacity: float = Field(..., gt=0)
    min_prompts: int = Field(..., ge=1)
    idle_gpu_percent: float = Field(..., ge=0, le=100)
    idle_wait_seconds: float = Field(..., gt=0)
    knee_latency_factor: float = Field(..., gt=1)

    @model_validator(mode="after")
    def check_lists(self) -> "Methodology":
        """Two equal seeds would repeat the same run, and rates must go up to find the knee."""
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must all be different")
        if self.capacity_fractions != sorted(set(self.capacity_fractions)):
            raise ValueError("capacity_fractions must go up without repeating")
        if self.capacity_fractions[0] <= 0:
            raise ValueError("capacity_fractions must be above 0")
        return self


class Client(StrictModel):
    """The container that sends the requests."""

    image: str
    engine_image: str
    engine_port: int = Field(..., gt=0, lt=65536)
    engine_memory_gb: float = Field(..., gt=0)
    client_memory_gb: float = Field(..., gt=0)
    engine_swap_gb: float = Field(..., ge=0)
    network: str
    model_volume: str
    tokenizer: str


class Configuration(StrictModel):
    """One engine with one set of weights."""

    engine: str
    quantization: str
    not_run: Optional[str] = None
    direct_url: str = ""
    gateway_url: str = ""
    direct_model: str = ""
    capacity_prompts: int = Field(default=0, ge=0)
    must_be_down: list[str] = []
    server_args: list[str] = []

    @model_validator(mode="after")
    def check_runnable(self) -> "Configuration":
        """A configuration needs all settings for a run, or a reason why it is not run."""
        settings = (self.direct_url, self.gateway_url, self.direct_model, self.capacity_prompts)
        if self.not_run is None and not all(settings):
            raise ValueError(
                "direct_url, gateway_url, direct_model and capacity_prompts are needed, "
                "or not_run with a reason"
            )
        return self


class CacheScenario(StrictModel):
    """The separate measurement of the semantic cache."""

    configuration: str
    capacity_fraction: float = Field(..., gt=0)


class BenchmarkConfig(StrictModel):
    """The whole file."""

    methodology: Methodology
    client: Client
    configurations: dict[str, Configuration]
    cache_scenario: CacheScenario
    unattended_order: list[str]


def load_benchmark_config(path: Path = DEFAULT_BENCHMARK_PATH) -> BenchmarkConfig:
    """Reads and checks the file. Raises ValueError with its name if anything is wrong."""
    try:
        config = BenchmarkConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ValueError(f"Benchmark file '{path}' is invalid: {exc}") from exc
    chosen = config.configurations.get(config.cache_scenario.configuration)
    if chosen is None or chosen.not_run is not None:
        raise ValueError(f"Benchmark file '{path}': cache_scenario needs a configuration that is run")
    for name in config.unattended_order:
        if name not in config.configurations or config.configurations[name].not_run is not None:
            raise ValueError(f"Benchmark file '{path}': '{name}' in unattended_order cannot be run")
    return config


class Plan(StrictModel):
    """The rates of one configuration, decided from its measured capacity before the sweep."""

    capacity_rps: float
    prompts_per_run: int
    rates: list[float]


def make_plan(capacity_rps: float, available_prompts: int, method: Methodology) -> Plan:
    """
    Calculates the request rates and the number of prompts for one engine.

    Example: capacity 5 requests/s, fractions 0.25 to 1.25, 60 s and at least 30 prompts give
    rates 1.25, 2.5, 3.75, 5 and 6.25, and 5 * 60 = 300 prompts, cut to the 198 we have.
    Rates are rounded to 3 digits, so that they are readable and usable as folder names.
    """
    if capacity_rps <= 0:
        raise ValueError(f"Capacity must be above 0, got {capacity_rps}")
    wanted = max(method.min_prompts, round(capacity_rps * method.seconds_at_capacity))
    return Plan(
        capacity_rps=capacity_rps,
        prompts_per_run=min(wanted, available_prompts),
        rates=[float(f"{capacity_rps * share:.3g}") for share in method.capacity_fractions],
    )


def plan_file(results_dir: Path, configuration: str) -> Path:
    """Where the plan of a configuration is stored."""
    return results_dir / configuration / "plan.json"


def load_plan(results_dir: Path, configuration: str) -> Optional[Plan]:
    """Returns the stored plan, or None if this configuration was not measured yet."""
    path = plan_file(results_dir, configuration)
    if not path.is_file():
        return None
    return Plan.model_validate_json(path.read_text(encoding="utf-8"))


def run_folder(
    results_dir: Path, configuration: str, path: str, rate: float, repetition: int
) -> Path:
    """Example: bench_results/vllm_awq/gateway/rate_2.5/rep_1"""
    return results_dir / configuration / path / f"rate_{rate:g}" / f"rep_{repetition}"


def cache_run_folder(results_dir: Path, scenario: str, repetition: int) -> Path:
    """Example: bench_results/cache_scenario/cache_on/rep_1"""
    return results_dir / "cache_scenario" / scenario / f"rep_{repetition}"


def is_finished(folder: Path) -> bool:
    """A run is complete once its manifest exists, because that is the last file written."""
    return (folder / "manifest.json").is_file()


def read_prompt_ids(path: Path, count: Optional[int] = None) -> list[str]:
    """Returns the prompt IDs of the first `count` lines, or of all lines, in file order."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["prompt_id"] for line in lines[:count]]


def read_env_keys(env_file: Path) -> dict[str, str]:
    """Returns the NAME=value lines of an .env file. A missing file gives an empty result."""
    if not env_file.is_file():
        return {}
    values: dict[str, str] = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.partition("=")
        if separator and not name.strip().startswith("#"):
            values[name.strip()] = value.strip()
    return values
