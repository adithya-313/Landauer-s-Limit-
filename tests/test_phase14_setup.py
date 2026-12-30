"""Tests for the benchmark tenants, their absence from tenant panels, the INT8 engine and the prompts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import pytest

from bench_config import read_env_keys
from engine_config import EngineSpec, build_adapter, load_engine_specs
from scripts import build_bench_dataset
from scripts.add_benchmark_tenants import TENANT_FILES, add_benchmark_tenants
from tenants import load_tenants

DASHBOARDS = Path("monitoring/grafana/dashboards")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A folder with both committed tenants files, without the benchmark tenants, and an .env with one unrelated line."""
    for relative_path in TENANT_FILES:
        target = tmp_path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        # The committed files hold the benchmark tenants of the owner's laptop, whose keys are not
        # here. Without them, the copy looks like a project before its first setup.
        content = relative_path.read_text(encoding="utf-8")
        content = re.sub(r"  - tenant_id: benchmark.*\n(?:    .*\n)+", "", content)
        assert "benchmark" not in content
        target.write_text(content, encoding="utf-8")
    (tmp_path / ".env").write_text("POSTGRES_PASSWORD=keep-me\nLANDAUER_BENCH_API_KEY=\n", encoding="utf-8")
    return tmp_path


def test_benchmark_tenants_have_the_right_cache_mode_and_no_quota(project: Path) -> None:
    """The gateway's own loader must accept the result, and the keys in .env must fit the hashes."""
    messages = add_benchmark_tenants(project)
    keys = read_env_keys(project / ".env")
    assert keys["POSTGRES_PASSWORD"] == "keep-me"

    for relative_path in TENANT_FILES:
        # The tenants that were there before must survive.
        store = load_tenants(project / relative_path)
        assert store.get("local_dev") is not None
        for tenant_id, cache_mode, key_name in (
            ("benchmark", "off", "LANDAUER_BENCH_API_KEY"),
            ("benchmark_cache", "isolated", "LANDAUER_BENCH_CACHE_API_KEY"),
            ("benchmark_locust", "isolated", "LANDAUER_LOCUST_API_KEY"),
        ):
            tenant = store.get(tenant_id)
            assert tenant is not None
            assert (tenant.cache_mode, tenant.tier) == (cache_mode, "premium")
            assert tenant.tokens_per_minute is None and tenant.spend_cap_per_day is None
            assert tenant.key_sha256 == hashlib.sha256(keys[key_name].encode()).hexdigest()
            assert keys[key_name] not in "".join(messages)


def test_adding_the_tenants_twice_changes_nothing(project: Path) -> None:
    """A second run must not create new keys, which would lock out a running benchmark."""
    add_benchmark_tenants(project)
    files = [project / ".env", *(project / path for path in TENANT_FILES)]
    before = [path.read_bytes() for path in files]
    add_benchmark_tenants(project)
    assert [path.read_bytes() for path in files] == before


def test_a_lost_key_is_reported_and_not_replaced(project: Path) -> None:
    """The tenants exist but .env lost the key, for example on a second computer."""
    add_benchmark_tenants(project)
    before = (project / TENANT_FILES[0]).read_bytes()
    (project / ".env").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="LANDAUER_BENCH_API_KEY"):
        add_benchmark_tenants(project)
    assert (project / TENANT_FILES[0]).read_bytes() == before
    assert (project / ".env").read_text(encoding="utf-8") == ""


def test_benchmark_traffic_is_hidden_from_every_tenant_panel() -> None:
    """Checks each query of all dashboards that is split by tenant, and the tenant drop-down."""
    checked = 0
    for path in DASHBOARDS.glob("*.json"):
        dashboard = json.loads(path.read_text(encoding="utf-8"))
        queries = [t["expr"] for p in dashboard["panels"] for t in p.get("targets", [])]
        for variable in dashboard.get("templating", {}).get("list", []):
            queries += [variable["definition"], variable["query"]["query"]]
        for query in queries:
            for metric in re.findall(r"landauer_(?:tenant|quota)\w+(?:\{[^}]*\})?", query):
                assert 'tenant_id!~"benchmark.*"' in metric, f"{path.name}: {query}"
                checked += 1
    assert checked >= 9


def test_int8_engine_asks_vllm_for_the_int8_model() -> None:
    """Both vLLM engines share an address, so the model name is what tells them apart."""
    for config in (Path("config.yaml"), Path("deploy/gateway-config/config.yaml")):
        specs = {spec.id: spec for spec in load_engine_specs(config)}
        assert build_adapter(specs["vllm_int8"]).model_name.endswith("quantized.w8a8")
        assert build_adapter(specs["vllm_local"]).model_name == "Qwen/Qwen2.5-1.5B-Instruct-AWQ"


def test_custom_runtime_refuses_a_model_name() -> None:
    """The setting would have no effect there, so it is an error and not silently ignored."""
    with pytest.raises(ValueError, match="model must be None"):
        EngineSpec(id="c", type="custom_runtime", tier="t", model="x")


def test_prompt_file_is_current_and_keeps_the_prompt_ids() -> None:
    """The committed file must be exactly what the script builds from test_dataset.json."""
    source = json.loads(build_bench_dataset.SOURCE.read_text(encoding="utf-8"))
    committed = build_bench_dataset.OUTPUT.read_text(encoding="utf-8")
    assert committed == build_bench_dataset.convert(source)

    lines = [json.loads(line) for line in committed.splitlines()]
    questions = {c["id"]: build_bench_dataset.first_user_message(c) for c in source}
    expected_ids = set(questions) - set(build_bench_dataset.TOO_LONG_PROMPTS)
    assert {line["prompt_id"] for line in lines} == expected_ids and len(lines) == 198
    assert all(line["prompt"] == questions[line["prompt_id"]] for line in lines)
    # The first 30 lines, all that a slow engine gets, hold 6 prompts of each of the 5 categories.
    first_categories = [line["category"] for line in lines[:30]]
    assert {first_categories.count(category) for category in first_categories} == {6}
