"""Tests for generate_report.py error counting, Dashboard 1 cost, and Dashboard 3 loading."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import generate_report as gr
from pricing import default_pricing_path, load_pricing


def _rec(status=200, ttft=0.1, error=None, latency=1000.0):
    rec = {
        "timestamp": 0.0,
        "latency_ms": latency,
        "status_code": status,
        "run_metadata": {
            "agent_enabled": False,
            "engine": "e",
            "quantization": "q",
            "concurrency": 1,
        },
    }
    if ttft is not None:
        rec["client_ttft_seconds"] = ttft
    if error is not None:
        rec["error"] = error
    return rec


def test_status_200_with_error_field_counts_as_error():
    assert gr._is_error(_rec(error="ReadTimeout")) is True
    assert gr._is_error(_rec(status=500)) is True
    assert gr._is_error(_rec()) is False
    assert gr._is_error(_rec(error="")) is False


def test_dashboard_1_counts_streaming_timeout_and_skips_its_ttft():
    records = [
        _rec(ttft=0.1),
        _rec(ttft=0.2),
        _rec(ttft=0.3),
        _rec(ttft=99.0, error="ReadTimeout"),
    ]
    row = gr.compute_dashboard_1(records)[0]
    assert row["request_count"] == 4
    assert row["error_rate"] == 0.25
    assert row["p95_ttft"] == 0.3


def test_dashboard_4_ignores_timed_out_streaming_records():
    records = [_rec(ttft=0.1), _rec(ttft=0.2), _rec(ttft=99.0, error="ReadTimeout")]
    d4 = gr.compute_dashboard_4(records)
    assert d4["overall"]["sample_count"] == 2
    assert d4["overall"]["observed_p95_ttft"] == 0.2


def test_dashboard_3_stats_and_lowest_prompts(tmp_path):
    sims = [0.95, 0.90, 0.70, 0.50, 0.99]
    path = tmp_path / "drift.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for i, s in enumerate(sims):
            fh.write(json.dumps({
                "prompt_id": f"p{i}", "prompt": f"prompt {i}", "engine": "eng",
                "quantization": "q4", "reference_output": "r", "candidate_output": "c",
                "cosine_similarity": s, "timestamp": 0.0,
            }) + "\n")
    d3 = gr.compute_dashboard_3(str(path))
    row = d3["rows"][0]
    assert row["prompt_count"] == 5
    assert row["min_cosine"] == 0.50
    assert row["below_threshold"] == 2
    assert [low["prompt_id"] for low in row["lowest"]] == ["p3", "p2", "p1"]


def test_dashboard_3_missing_file_returns_none(tmp_path):
    assert gr.compute_dashboard_3(str(tmp_path / "nope.jsonl")) is None


def test_dashboard_3_custom_runtime_marked_invalid(tmp_path):
    # Verify custom_runtime is labeled as invalid due to engine corruption
    path = tmp_path / "drift.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "prompt_id": "p0", "prompt": "prompt 0", "engine": "custom_runtime",
            "quantization": "int4", "reference_output": "r", "candidate_output": "c",
            "cosine_similarity": 0.5, "timestamp": 0.0,
        }) + "\n")
    d3 = gr.compute_dashboard_3(str(path))
    assert d3 is not None
    row = d3["rows"][0]
    assert row["engine"] == "custom_runtime"
    assert "INVALID" in row["display_engine"]


def test_format_markdown_custom_runtime_not_scored(tmp_path):
    # Verify custom_runtime shows 'not scored' in markdown table output
    path = tmp_path / "drift.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "prompt_id": "p0", "prompt": "prompt 0", "engine": "custom_runtime",
            "quantization": "int4", "reference_output": "r", "candidate_output": "c",
            "cosine_similarity": 0.5, "timestamp": 0.0,
        }) + "\n")
    d3 = gr.compute_dashboard_3(str(path))
    d1 = []
    d4 = gr.compute_dashboard_4([])
    app = {"a1": [], "a2": []}
    md = gr.format_markdown(d1, None, None, d4, app, d3)
    assert "not scored" in md


def test_reproduction_deterministic_timestamp():
    # Verify deterministic timestamp is rendered in format_markdown
    d1 = []
    d4 = gr.compute_dashboard_4([])
    app = {"a1": [], "a2": []}
    fixed_ts = "2026-10-01 07:46 UTC"
    md = gr.format_markdown(d1, None, None, d4, app, None, generated_at=fixed_ts)
    assert f"Generated: {fixed_ts}" in md


def _run_rec(run_id, **kwargs):
    """Builds a telemetry record that belongs to the given benchmark run."""
    rec = _rec(**kwargs)
    rec["run_metadata"]["run_id"] = run_id
    return rec


def test_dashboard_1_cost_adds_runs_once_and_ignores_failed_tokens():
    # Two runs in one row, five records, one failed: 4 successful * 50 = 200 tokens.
    # The runs cost 0.03 + 0.01 = 0.04, so 1,000 tokens cost 0.04 / 200 * 1000 = 0.2.
    records = [
        _run_rec("run_a"),
        _run_rec("run_a"),
        _run_rec("run_a", error="ReadTimeout"),
        _run_rec("run_b"),
        _run_rec("run_b"),
    ]
    row = gr.compute_dashboard_1(records, {"run_a": 0.03, "run_b": 0.01})[0]
    assert row["cost_per_1k_tokens"] == pytest.approx(0.2)


def test_dashboard_1_cost_unknown_cases_are_none():
    records = [_run_rec("run_a"), _run_rec("run_b")]
    # run_b was not measured, so a total for the row would be too low.
    assert gr.compute_dashboard_1(records, {"run_a": 0.03})[0]["cost_per_1k_tokens"] is None
    assert gr.compute_dashboard_1(records)[0]["cost_per_1k_tokens"] is None
    # Energy was used but no tokens came back, so there is nothing to divide by.
    failed = [_run_rec("run_a", status=500)]
    assert gr.compute_dashboard_1(failed, {"run_a": 0.03})[0]["cost_per_1k_tokens"] is None


def test_compute_run_costs_reads_logs_and_leaves_out_unmeasured_runs(tmp_path):
    pricing = load_pricing(default_pricing_path())
    # 3,600,000 W for one second is exactly 1 kWh, so the cost equals the rate.
    (tmp_path / "power_draw_run_a.log").write_text("power.draw [W]\n3600000 W\n", encoding="utf-8")
    (tmp_path / "power_draw_run_b.log").write_text(
        "power.draw [W]\nN/A (nvidia-smi not found)\n", encoding="utf-8"
    )
    assert gr.compute_run_costs(tmp_path, pricing) == {
        "run_a": pytest.approx(pricing.electricity_rate_per_kwh)
    }


def test_markdown_and_sheet_table_show_cost_currency_and_tariff():
    pricing = load_pricing(default_pricing_path())
    records = [_run_rec("run_a")]
    d4 = gr.compute_dashboard_4(records)
    app = {"a1": [], "a2": []}
    for run_costs, expected in [({"run_a": 0.0001}, "0.002000"), ({}, "N/A")]:
        d1 = gr.compute_dashboard_1(records, run_costs)
        md = gr.format_markdown(d1, None, None, d4, app, pricing=pricing)
        sheet_table = gr.build_tables(d1, None, None, None, d4, pricing)[0]

        # Look the value up by its heading, so a value in the wrong column fails the test.
        table = [line.split(" | ") for line in md.splitlines() if line.startswith("| ")]
        cost_column = table[0].index("Cost / 1k tok (INR)")
        assert table[1][cost_column] == expected
        assert "7.20 INR per kWh" in md
        sheet_column = sheet_table["columns"].index("Cost / 1k tok (INR)")
        assert sheet_table["rows"][0][sheet_column] == expected
        assert "7.20 INR per kWh" in sheet_table["notes"][0]


def test_main_stops_when_pricing_file_is_missing(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv", ["generate_report.py", "--output-dir", str(out_dir), "--pricing", str(tmp_path / "no.yaml")]
    )
    with pytest.raises(ValueError, match="does not exist"):
        gr.main()
    assert not (out_dir / "report.md").exists()


def test_error_budget_is_share_of_allowed_slow_requests():
    # 20 requests, 3 slower than 1 s: 15% slow, 5% allowed, so 300% of the budget is used.
    # Exactly 1.0 s still meets the target.
    records = [_rec(ttft=value) for value in [0.2] * 16 + [1.0] + [1.5, 4.0, 60.0]]
    overall = gr.compute_dashboard_4(records)["overall"]
    assert overall["slow_share"] == pytest.approx(0.15)
    assert overall["error_budget_consumed"] == pytest.approx(3.0)

    fast = gr.compute_dashboard_4([_rec(ttft=0.2)])["overall"]
    assert fast["error_budget_consumed"] == 0
    assert gr.compute_dashboard_4([])["overall"]["error_budget_consumed"] is None
