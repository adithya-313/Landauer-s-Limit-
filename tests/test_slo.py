"""Tests for config/slo.yaml and slo.py."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from slo import TierSlo, load_slo


def test_committed_targets_match_the_phase_8_dashboard_and_report() -> None:
    """The TTFT limits exist in three places; this fails if one is changed alone."""
    slo = load_slo()
    dashboard = json.loads(
        Path("monitoring/grafana/dashboards/dashboard_b_sla.json").read_text(encoding="utf-8")
    )
    expressions = [t["expr"] for p in dashboard["panels"] for t in p.get("targets", [])]
    report_code = Path("generate_report.py").read_text(encoding="utf-8")

    for tier in ("premium", "free"):
        limit_seconds = slo.tiers[tier].ttft_ms / 1000
        pattern = rf'request_tier="{tier}",le="([\d.]+)"'
        used = {float(value) for expr in expressions for value in re.findall(pattern, expr)}
        assert used == {limit_seconds}
        constant = re.search(rf"{tier.upper()}_P95_TTFT_SLO = ([\d.]+)", report_code)
        assert constant is not None and float(constant.group(1)) == limit_seconds


@pytest.mark.parametrize(
    ("ttft_ms", "itl_ms", "expected"),
    [(1000, 100, True), (1000.01, 100, False), (1000, 100.01, False), (0.1, 0, True)],
)
def test_a_request_must_meet_both_limits(ttft_ms: float, itl_ms: float, expected: bool) -> None:
    """Exactly on the limit is good; slightly over on either number is not."""
    assert TierSlo(ttft_ms=1000, itl_ms=100).is_met_by(ttft_ms, itl_ms) is expected


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("itl_ms: 100", "itl_ms: 0"),
        ("itl_ms: 100", "itl_ms: .inf"),
        ("itl_ms: 100", "itl_msec: 100"),
        ("  free:", "  basic:"),
        ('version: "1"', 'version: ""'),
        ("tiers:", "tiers: ["),
    ],
)
def test_a_broken_file_is_refused(tmp_path: Path, old: str, new: str) -> None:
    """A wrong file must stop the benchmark instead of quietly loosening a limit."""
    text = Path("config/slo.yaml").read_text(encoding="utf-8")
    assert old in text
    broken = tmp_path / "slo.yaml"
    broken.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError, match="slo.yaml"):
        load_slo(broken)


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    """The error names the file that is missing."""
    with pytest.raises(ValueError, match="does not exist"):
        load_slo(tmp_path / "slo.yaml")
