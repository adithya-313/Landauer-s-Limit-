"""
slo.py
======
Reads the latency targets in config/slo.yaml and decides whether one request met them.

Where it fits: scripts/run_open_loop_bench.py measures requests, open_loop_results.py turns them
into statistics, and both ask this file what "good enough" means. Read open_loop_results.py next.

Two terms used everywhere in the benchmark:
- TTFT (time to first token): the wait until the first piece of the answer appears.
- ITL (inter-token latency): the time between later tokens. For one request we use the average,
  which benchmark tools also call TPOT (time per output token).
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import yaml

DEFAULT_SLO_PATH = Path(__file__).resolve().parent / "config" / "slo.yaml"


class TierSlo(BaseModel):
    """The two latency limits of one tier, in milliseconds."""

    model_config = ConfigDict(extra="forbid")

    ttft_ms: float = Field(..., gt=0, allow_inf_nan=False)
    itl_ms: float = Field(..., gt=0, allow_inf_nan=False)

    def is_met_by(self, ttft_ms: float, mean_itl_ms: float) -> bool:
        """
        Returns True only if the request met both limits. Exactly on the limit still counts.

        Example with ttft_ms=1000 and itl_ms=100:
            800 ms and 90 ms  -> True
            800 ms and 140 ms -> False, it started quickly but then the text crawled
        """
        return ttft_ms <= self.ttft_ms and mean_itl_ms <= self.itl_ms


class SloConfig(BaseModel):
    """The whole file: its version and the limits of both tiers."""

    # An unknown key is an error, so a typing mistake cannot silently switch off a limit.
    model_config = ConfigDict(extra="forbid")

    version: str = Field(..., min_length=1)
    declared_on: str = Field(..., min_length=1)
    tiers: dict[str, TierSlo]
    itl_policy: str = Field(..., min_length=1)


def load_slo(path: str | Path = DEFAULT_SLO_PATH) -> SloConfig:
    """
    Reads and checks the SLO file.

    Raises ValueError, naming the file, if it is missing, is not valid YAML, has a wrong value, or
    does not define exactly the tiers "premium" and "free" that tenants can have (tenants.py).
    """
    slo_path = Path(path)
    if not slo_path.is_file():
        raise ValueError(f"SLO file '{slo_path}' does not exist")
    try:
        config = SloConfig.model_validate(yaml.safe_load(slo_path.read_text(encoding="utf-8")))
    except (yaml.YAMLError, ValidationError) as exc:
        raise ValueError(f"SLO file '{slo_path}' is invalid: {exc}") from exc
    if set(config.tiers) != {"premium", "free"}:
        raise ValueError(f"SLO file '{slo_path}' must define exactly the tiers premium and free")
    return config
