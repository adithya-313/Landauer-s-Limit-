"""
pricing.py
==========
Turns electricity use into money, for the live gateway and for benchmark reports.

The electricity rate comes from config/pricing.yaml. There are two ways to get the
energy that the rate is multiplied by, because the two callers know different things:

- energy_cost() is used by the gateway for each live request. The gateway has no live
  power reading, so it uses the engine's average wattage from pricing.yaml multiplied
  by how long the request took. This is an estimate.
- run_energy_cost() is used by generate_report.py for a finished benchmark run. That run
  has its own power_draw_<run_id>.log, so the cost comes from the measured watts.
  read_power_samples() is the single place that knows how to read that log format.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator
import yaml


# orchestrator.py starts "nvidia-smi --query-gpu=power.draw --format=csv -l 1". That prints
# this header once and then one reading per second.
POWER_LOG_HEADER = "power.draw [W]"
POWER_SAMPLE_INTERVAL_SECONDS = 1.0

# Line that orchestrator.py writes instead of readings when the machine has no nvidia-smi.
POWER_LOG_NOT_MEASURED = "N/A (nvidia-smi not found)"

# One kilowatt-hour is 1000 watts for 3600 seconds, which is 3,600,000 joules.
JOULES_PER_KWH = 3_600_000.0


class RateSource(BaseModel):
    """
    Source metadata documenting electricity tariff origin and validity.
    """

    supplier: str = Field(..., min_length=1)
    tariff: str = Field(..., min_length=1)
    url: str = Field(..., min_length=1)
    effective_from: str = Field(..., min_length=1)
    valid_until: str = Field(..., min_length=1)
    retrieved_on: str = Field(..., min_length=1)


class PricingConfig(BaseModel):
    """
    Data model representing global electricity pricing and engine power draw estimates.
    """

    currency: str = Field(..., pattern=r"^[A-Z]{3}$")
    electricity_rate_per_kwh: float = Field(..., gt=0.0)
    rate_source: RateSource
    engine_power_watts: dict[str, float]

    @field_validator("engine_power_watts")
    @classmethod
    def validate_engine_power_watts(cls, v: dict[str, float]) -> dict[str, float]:
        """Ensures engine power dictionary is non-empty and every watt value is strictly positive."""
        if not v:
            raise ValueError("engine_power_watts must not be empty")
        for engine, watts in v.items():
            if watts <= 0:
                raise ValueError(f"engine '{engine}' power watts must be > 0, got {watts}")
        return v


def default_pricing_path() -> Path:
    """
    Returns the filesystem path to the pricing configuration file.
    Honors LANDAUER_PRICING_PATH if set, otherwise defaults to <repo root>/config/pricing.yaml.
    """
    env_path = os.getenv("LANDAUER_PRICING_PATH")
    if env_path is not None and env_path.strip():
        return Path(env_path)
    repo_root = Path(__file__).resolve().parent
    return repo_root / "config" / "pricing.yaml"


def load_pricing(path: str | Path) -> PricingConfig:
    """
    Loads and validates pricing configuration from a YAML file.

    Inputs:
    - path: Filesystem path to the pricing YAML file.

    Returns:
    - PricingConfig model containing validated pricing settings.

    Errors:
    - Raises ValueError naming the file and problem if file is missing,
      unparseable, structurally invalid, or fails validation.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Pricing configuration file '{p}' does not exist")

    try:
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception as exc:
        raise ValueError(f"Failed to parse pricing configuration file '{p}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Pricing configuration file '{p}' must contain a top-level mapping")

    try:
        return PricingConfig(**data)
    except ValidationError as exc:
        raise ValueError(f"Pricing configuration file '{p}' is invalid: {exc}") from exc


def energy_cost(pricing: PricingConfig, engine: str, duration_seconds: float) -> float:
    """
    Calculates the energy cost in pricing.currency for running engine for duration_seconds.

    Formula:
    kwh = watts * duration_seconds / 3_600_000
    cost = kwh * rate

    Inputs:
    - pricing: Validated PricingConfig.
    - engine: Target engine name.
    - duration_seconds: Run duration in seconds (must be non-negative).

    Returns:
    - float cost in configured currency.

    Errors:
    - Raises ValueError if duration_seconds < 0.
    - Raises ValueError naming the unknown engine if engine is not in pricing.engine_power_watts.
    """
    if duration_seconds < 0:
        raise ValueError(f"duration_seconds cannot be negative, got {duration_seconds}")

    if engine not in pricing.engine_power_watts:
        raise ValueError(f"Unknown engine '{engine}' not found in pricing.engine_power_watts")

    watts = pricing.engine_power_watts[engine]
    kwh = (watts * duration_seconds) / JOULES_PER_KWH
    return float(kwh * pricing.electricity_rate_per_kwh)


def read_power_samples(path: str | Path) -> list[float]:
    """
    Reads the GPU power readings that were recorded during one benchmark run.

    The file is a power_draw_<run_id>.log written by orchestrator.py. It has one header
    line and then one reading per second, such as "67.95 W".

    Inputs:
    - path: Path to the power log.

    Returns:
    - The readings in watts, in file order. The list is empty when the log holds the
      "nvidia-smi not found" placeholder, which means power was never measured. Callers
      must treat an empty list as "unknown" and not as "zero energy".

    Errors:
    - Raises ValueError naming the file and line number for any other text. Skipping an
      unreadable line would drop a second of energy and make the run look cheaper than
      it was.
    - Raises FileNotFoundError if the log does not exist.
    """
    log_path = Path(path)
    samples: list[float] = []

    with open(log_path, "r", encoding="utf-8") as log_file:
        for line_number, raw_line in enumerate(log_file, start=1):
            line = raw_line.strip()
            if line in ("", POWER_LOG_HEADER, POWER_LOG_NOT_MEASURED):
                continue

            problem = f"Power log '{log_path}' line {line_number} is not a watt reading: '{line}'"
            if not line.endswith(" W"):
                raise ValueError(problem)
            try:
                watts = float(line.removesuffix(" W"))
            except ValueError as exc:
                raise ValueError(problem) from exc

            # float() also accepts "nan" and "inf", and either one would spoil the whole sum.
            if not math.isfinite(watts) or watts < 0:
                raise ValueError(problem)
            samples.append(watts)

    return samples


def run_energy_cost(samples: list[float], rate_per_kwh: float) -> float:
    """
    Calculates what the electricity for one measured benchmark run cost.

    A watt is one joule per second. Readings are one second apart, so each reading is
    treated as the constant power for its own second. Adding up watts times seconds gives
    joules, which convert to kilowatt-hours and then to money:

        joules = sum(samples) * 1 second
        kwh    = joules / 3,600,000
        cost   = kwh * rate_per_kwh

    Inputs:
    - samples: Power readings in watts from read_power_samples().
    - rate_per_kwh: Price of one kilowatt-hour.

    Returns:
    - The cost, in the same currency as rate_per_kwh.

    Errors:
    - Raises ValueError if samples is empty. No readings means the cost is unknown, and
      returning 0.0 would report an unmeasured run as free.

    Limitation:
    - Power changes that happen between two readings are not seen.
    """
    if not samples:
        raise ValueError("samples is empty: the energy cost of an unmeasured run is unknown")

    joules = sum(samples) * POWER_SAMPLE_INTERVAL_SECONDS
    kwh = joules / JOULES_PER_KWH
    return kwh * rate_per_kwh
