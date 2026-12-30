"""
Tests for the cross-check of Locust and orchestrator.py: both must send the same requests, and the
comparison must calculate and flag correctly.

Locust itself is not installed here, so locustfile.py gets a small replacement with the few names
it needs. The real one runs in the "stack-smoke" job on GitHub (scripts/run_load_crosscheck.py
rehearse).
"""

from __future__ import annotations

import asyncio
import csv
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import httpx
import pytest
import yaml

import compare_load_results as compare
import orchestrator
from bench_config import load_benchmark_config
from scripts import extract_gateway_view as gateway_view
from scripts import run_load_crosscheck as crosscheck
from semantic_cache import RuleExtractor

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def locustfile(monkeypatch: pytest.MonkeyPatch) -> Any:
    """locustfile.py, loaded with a replacement for the locust package."""
    def task(weight: int) -> Any:
        def mark(function: Any) -> Any:
            function.weight = weight
            return function
        return mark

    fake = types.ModuleType("locust")
    fake.HttpUser = type("HttpUser", (), {})  # type: ignore[attr-defined]
    fake.LoadTestShape = type("LoadTestShape", (), {})  # type: ignore[attr-defined]
    fake.constant = lambda seconds: seconds  # type: ignore[attr-defined]
    fake.task = task  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "locust", fake)
    monkeypatch.setenv("LANDAUER_LOCUST_API_KEY", "locust-key")
    monkeypatch.setenv("LOCUST_ENGINE", "some_engine")
    monkeypatch.delenv("LOAD_STAGES", raising=False)
    spec = importlib.util.spec_from_file_location("locustfile_under_test", REPO_ROOT / "locustfile.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "locustfile_under_test", module)
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    """What Locust gives to the code inside "with self.client.post(...)"."""

    def __init__(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        self.status_code, self.content, self.headers = status, body, headers
        self.request_meta: dict[str, Any] = {}
        self.error = None
        self.result = ""

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_: Any) -> None:
        pass

    def success(self) -> None:
        self.result = "success"

    def failure(self, reason: str) -> None:
        self.result = reason


def ask_with_locust(locustfile: Any, response: FakeResponse) -> dict[str, Any]:
    """Lets one simulated user ask "Hello?" and returns what was sent."""
    sent: dict[str, Any] = {}

    def post(path: str, **arguments: Any) -> FakeResponse:
        sent.update(arguments, path=path)
        return response

    user = locustfile.GatewayUser()
    user.client = types.SimpleNamespace(post=post)
    user.environment = types.SimpleNamespace(runner=types.SimpleNamespace(target_user_count=10))
    user.ask("Hello?")
    return sent


def ask_with_orchestrator(folder: Path, body: bytes) -> tuple[dict[str, Any], dict[str, Any]]:
    """Lets the orchestrator ask "Hello?" and returns the sent payload and the written record."""
    sent: dict[str, Any] = {}

    def answer(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, content=body, headers={"X-Cache": "MISS"})

    async def ask() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            await orchestrator._send_single_request(
                client, "some_engine", "run", {}, folder / "telemetry.jsonl", ["Hello?"]
            )

    asyncio.run(ask())
    return sent, json.loads((folder / "telemetry.jsonl").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Both tools must do the same work
# ---------------------------------------------------------------------------

def test_both_tools_send_the_same_request(locustfile: Any, tmp_path: Path) -> None:
    """A different limit or engine field would make every comparison meaningless."""
    from_locust = ask_with_locust(locustfile, FakeResponse(200, b"data: x", {}))
    from_orchestrator, _ = ask_with_orchestrator(tmp_path, b"data: x")
    assert from_locust["json"] == from_orchestrator
    assert from_locust["path"] == "/v1/chat/completions"
    assert from_locust["headers"] == {"X-API-Key": "locust-key"}
    assert from_locust["timeout"] == 120.0


def test_both_tools_choose_questions_equally_often(locustfile: Any) -> None:
    """All 200 questions, and 7 to 3 between any question and the ten repeated ones."""
    assert len(locustfile.ALL_PROMPTS) == 200 and len(set(locustfile.WARM_PROMPT_IDS)) == 10
    assert locustfile.GatewayUser.ask_any_question.weight == 7
    assert locustfile.GatewayUser.ask_repeated_question.weight == 3
    assert crosscheck.read_warm_ids() == locustfile.WARM_PROMPT_IDS

    conversations = json.loads((REPO_ROOT / "test_dataset.json").read_text(encoding="utf-8"))
    pool = crosscheck.make_prompt_pool(conversations, crosscheck.read_warm_ids())
    assert len(pool) == 2000
    for prompt in set(locustfile.ALL_PROMPTS):
        chance = 0.7 * locustfile.ALL_PROMPTS.count(prompt) / 200
        chance += 0.3 * locustfile.WARM_PROMPTS.count(prompt) / 10
        assert pool.count(prompt) / 2000 == pytest.approx(chance)


def test_the_repeated_questions_can_be_cached(locustfile: Any) -> None:
    """The gateway caches only questions with a technology that it knows. Others would never hit."""
    extractor = RuleExtractor()
    for prompt in locustfile.WARM_PROMPTS:
        assert extractor.generate_lock([{"role": "user", "content": prompt}]) is not None


def test_the_ramp_is_the_same_everywhere(locustfile: Any) -> None:
    """1, 10, 50 and 100 users for 2 minutes each, then the end."""
    assert locustfile.StepLoad.stages == crosscheck.RAMP
    assert [users for users, _ in crosscheck.RAMP] == orchestrator.DEFAULT_CONCURRENCY_LEVELS
    shape = locustfile.StepLoad()
    ticks = {}
    for second in (0, 119, 120, 240, 360, 479, 480):
        shape.get_run_time = lambda second=second: second
        ticks[second] = shape.tick()
    assert ticks == {
        0: (1, 1), 119: (1, 1), 120: (10, 10), 240: (50, 50), 360: (100, 100), 479: (100, 100), 480: None,
    }


@pytest.mark.parametrize(("status", "body", "headers", "name"), [
    (200, b"data: x", {"X-Cache": "MISS"}, "10 users, engine"),
    (200, b"{}", {"X-Cache": "HIT"}, "10 users, cache"),
    (200, b"data: [Engine error: gone]", {"X-Cache": "MISS"}, "10 users, failed"),
    (429, b"busy", {}, "10 users, failed"),
    (0, b"", {}, "10 users, failed"),
])
def test_locust_files_every_answer_under_the_right_name(
    locustfile: Any, status: int, body: bytes, headers: dict[str, str], name: str
) -> None:
    """Also an engine that fails after the status 200 was sent must count as failed."""
    response = FakeResponse(status, body, headers)
    ask_with_locust(locustfile, response)
    assert response.request_meta["name"] == name
    assert (response.result == "success") == (not name.endswith("failed"))


def test_locust_counts_a_request_that_crashes_locust_itself(locustfile: Any) -> None:
    """Locust 2.32.4 raises AttributeError if an answer breaks off, and forgets the request."""
    counted: list[dict[str, Any]] = []

    def post(*_: Any, **__: Any) -> None:
        raise AttributeError("'NoneType' object has no attribute 'url'")

    user = locustfile.GatewayUser()
    user.client = types.SimpleNamespace(post=post)
    event = types.SimpleNamespace(fire=lambda **details: counted.append(details))
    user.environment = types.SimpleNamespace(
        runner=types.SimpleNamespace(target_user_count=10), events=types.SimpleNamespace(request=event)
    )
    user.ask("Hello?")
    assert [request["name"] for request in counted] == ["10 users, failed"]
    assert isinstance(counted[0]["exception"], TimeoutError)


def test_orchestrator_notices_an_engine_error_inside_the_answer(tmp_path: Path) -> None:
    """Before Phase 15 it counted these as very fast good answers."""
    _, record = ask_with_orchestrator(tmp_path, b'data: {"content": " [Engine error: gone] "}')
    assert record["status_code"] == 200 and "engine failed" in record["error"]
    (tmp_path / "telemetry.jsonl").unlink()
    _, record = ask_with_orchestrator(tmp_path, b"data: fine")
    assert "error" not in record


# ---------------------------------------------------------------------------
# Files and settings
# ---------------------------------------------------------------------------

def test_no_locust_file_has_telemetry_fields() -> None:
    """Locust must not look like a run of the orchestrator."""
    files = [REPO_ROOT / "locustfile.py", *(REPO_ROOT / "locust_results").glob("*")]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "run_metadata" not in text and "agent_enabled" not in text, path
        assert path.suffix != ".jsonl"
    assert ".jsonl" not in files[0].read_text(encoding="utf-8")


def test_compose_service_is_pinned_and_mounts_the_three_paths() -> None:
    """It must not start with the normal stack."""
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    service = compose["services"]["locust"]
    assert "@sha256:" in service["image"] and service["profiles"] == ["load"]
    assert [volume.split(":")[0] for volume in service["volumes"]] == [
        "./locustfile.py", "./test_dataset.json", "./locust_results",
    ]
    command = " ".join(service["command"])
    assert "--headless" in command and "--csv" in command and "date -u" in command


def test_vllm_gets_room_for_the_longest_question() -> None:
    """The settings of Phase 14 must stay as they are, because its results depend on them."""
    config = load_benchmark_config()
    changed = crosscheck.with_room_for_all_prompts(config.configurations["vllm_awq"])
    position = changed.server_args.index("--max-model-len") + 1
    assert changed.server_args[position] == "2560"
    assert config.configurations["vllm_awq"].server_args[position] == "2048"
    assert crosscheck.with_room_for_all_prompts(config.configurations["ollama_q4"]).server_args == []


def test_tools_take_turns_in_the_repeated_sessions() -> None:
    """Three repetitions with one user, only for one engine, and then the ramp."""
    assert crosscheck.list_sessions("ollama_q4") == [
        ("tolerance_1", [(1, 120)], True), ("tolerance_2", [(1, 120)], False),
        ("tolerance_3", [(1, 120)], True), ("ramp", crosscheck.RAMP, True),
    ]
    assert crosscheck.list_sessions("vllm_awq") == [("ramp", crosscheck.RAMP, True)]


# ---------------------------------------------------------------------------
# Watching the services
# ---------------------------------------------------------------------------

def fake_docker(monkeypatch: pytest.MonkeyPatch, output: str, exit_code: int = 0) -> None:
    """Every docker command prints `output`."""
    monkeypatch.setattr(crosscheck.subprocess, "run", lambda command, **_: subprocess.CompletedProcess(
        command, exit_code, stdout=output, stderr="no docker"
    ))


def test_service_problems(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Unhealthy, stopped and missing services are all problems. Containers that do not belong to the
    stack are not: a llamacpp container from an old version once blocked the whole measurement.
    """
    healthy = [f"{service} running healthy" for service in crosscheck.STACK_SERVICES]
    fake_docker(monkeypatch, "\n".join([*healthy, "locust running", "llamacpp exited"]))
    assert crosscheck.find_service_problems() == []

    fake_docker(monkeypatch, "\n".join(["gateway running unhealthy", "postgres exited", *healthy[2:-1]]))
    assert crosscheck.find_service_problems() == [
        "gateway running unhealthy", "postgres exited", "grafana does not exist",
    ]
    fake_docker(monkeypatch, "", exit_code=1)
    assert crosscheck.find_service_problems() == ["docker compose ps failed: no docker"]


def test_vllm_needs_its_own_memory_and_that_of_one_small_tool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """3.5 GB for vLLM and 0.5 GB for the tool: 4.1 GB are enough and 3.9 GB are not."""
    config = load_benchmark_config()
    session = crosscheck.bench.Session(config=config, slo=crosscheck.load_slo(), results_dir=tmp_path, env={})
    vllm = config.configurations["vllm_awq"]
    fake_docker(monkeypatch, f"MemAvailable: {round(4.1 * 1024 * 1024)} kB")
    crosscheck.bench.check_free_memory(session, vllm, crosscheck.TOOL_MEMORY_GB)
    fake_docker(monkeypatch, f"MemAvailable: {round(3.9 * 1024 * 1024)} kB")
    with pytest.raises(crosscheck.BenchmarkError, match="4.0 GB are needed"):
        crosscheck.bench.check_free_memory(session, vllm, crosscheck.TOOL_MEMORY_GB)
    crosscheck.bench.check_free_memory(session, config.configurations["ollama_q4"], crosscheck.TOOL_MEMORY_GB)


def test_only_new_breaker_trips_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """The file of the gateway also holds other actions and older runs."""
    actions = [
        {"action": "force_circuit_breaker_open", "timestamp": 5.0},
        {"action": "queue_request", "timestamp": 11.0},
        {"action": "force_circuit_breaker_open", "timestamp": 12.0},
    ]
    fake_docker(monkeypatch, "\n".join(json.dumps(action) for action in actions))
    assert crosscheck.read_breaker_trips(True, started=10.0) == [actions[2]]


# ---------------------------------------------------------------------------
# One session with replaced tools, and the comparison
# ---------------------------------------------------------------------------

def write_stats(path: Path, rows: list[tuple[str, int, float]]) -> None:
    """A Locust stats file with the columns that we read."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Type", "Name", "Request Count", "Failure Count", "Average Response Time"])
        writer.writerows(["POST", name, count, 0, mean] for name, count, mean in rows)
        writer.writerow(["", "Aggregated", 999, 0, 1.0])


def pack_records(path: Path, records: list[dict[str, Any]]) -> None:
    """A telemetry file of the orchestrator, packed like the runner does it."""
    text = "\n".join(json.dumps(record) for record in records) + "\n"
    path.write_bytes(gzip.compress(text.encode(), mtime=0))


def test_reading_locust_results(tmp_path: Path) -> None:
    """90 answers of 1000 ms and 10 of 100 ms give a mean of 910 ms. Failed ones do not count."""
    path = tmp_path / "a_stats.csv"
    write_stats(path, [("10 users, engine", 90, 1000.0), ("10 users, cache", 10, 100.0),
                       ("10 users, failed", 5, 3.0), ("50 users, failed", 7, 3.0)])
    (tmp_path / "a_exceptions.csv").write_text("Count,Message\n4,x\n2,y\n", encoding="utf-8")
    assert compare.count_lost_requests(path) == 6
    assert compare.read_locust_stats(path) == {
        10: compare.Level(answered=100, cached=10, failed=5, mean_ms=910.0, engine_ms=1000.0),
        50: compare.Level(answered=0, cached=0, failed=7, mean_ms=None),
    }


def test_reading_orchestrator_results(tmp_path: Path) -> None:
    """Refused requests and hidden errors are failed, and their times are left out."""
    path = tmp_path / "o.jsonl.gz"
    pack_records(path, [
        {"status_code": 200, "latency_ms": 900.0, "cache": "MISS"},
        {"status_code": 200, "latency_ms": 100.0, "cache": "HIT"},
        {"status_code": 200, "latency_ms": 1.0, "error": "the engine failed during the answer"},
        {"status_code": 429, "latency_ms": 2.0},
        {"status_code": -1, "latency_ms": 120000.0, "error": "ReadTimeout"},
    ])
    assert compare.read_orchestrator_records(path) == compare.Level(2, 1, 3, 500.0, engine_ms=900.0)


def make_session(label: str, locust: dict[int, float], ours: dict[int, float]) -> compare.Session:
    """A session with the given mean times by number of users."""
    def levels(means: dict[int, float]) -> dict[int, compare.Level]:
        return {users: compare.Level(10, 1, 0, mean) for users, mean in means.items()}

    return compare.Session(
        folder=Path(label), details={"label": label, "configuration": "engine_a"},
        manifest={"gpu_name": "A GPU", "started_at": "2026-12-29T00:00:00", "git_commit": "abcdef0123"},
        health={"checks": 5, "problems": [], "breaker_trips": [], "gateway_up_share": 1.0,
                "gpu_mean": 50.0, "gpu_max": 99.0},
        locust=levels(locust), orchestrator=levels(ours),
    )


@pytest.fixture
def repeated() -> list[compare.Session]:
    """Means 510 and 500 ms, spreads 20 and 10 ms: together 40 ms, or 8% of 500."""
    return [
        make_session(f"tolerance_{number}", {1: locust}, {1: ours})
        for number, (locust, ours) in enumerate([(510.0, 500.0), (500.0, 495.0), (520.0, 505.0)], 1)
    ]


def test_tolerance_is_calculated_as_documented(repeated: list[compare.Session]) -> None:
    """The example from the docstring."""
    derived = compare.derive_tolerance(repeated)
    assert (derived.between_ms, derived.locust_spread_ms, derived.orchestrator_spread_ms) == (10, 20, 10)
    assert derived.tolerance_percent == 8.0
    with pytest.raises(ValueError, match="3 repetitions"):
        compare.derive_tolerance(repeated[:2])
    repeated[0].locust[1].failed = 1
    with pytest.raises(ValueError, match="failed requests"):
        compare.derive_tolerance(repeated)


def test_report_flags_pairs_and_asks_for_explanations(repeated: list[compare.Session]) -> None:
    """Exactly at the tolerance agrees. Slower, faster and missing answers are flagged."""
    ramp = make_session("ramp", {1: 1080.0, 10: 1081.0, 50: 919.0}, {1: 1000.0, 10: 1000.0, 50: 1000.0, 100: 900.0})
    text, unexplained = compare.build_report([*repeated, ramp], 8.0, {"engine_a 10": "Because."})
    assert unexplained == ["engine_a 50", "engine_a 100"]
    assert "1 of 4 pairs agree within 8%" in text
    assert "| engine_a | 1 | 1,080 | 1,000 | +8.0% |" in text and "| engine_a | 50 | 919.0 | 1,000 | -8.1% |" in text
    assert "**engine_a 10 users**: Because." in text
    assert "| engine_a | 100 | no answer | 900.0 | - |" in text
    assert "not the primary benchmark" in text


def test_the_gateway_as_third_witness(tmp_path: Path) -> None:
    """Sorts Locust by time and the orchestrator by run ID, and leaves out cached and failed ones."""
    def event(second: int, tenant: str, run_id: str, **other: Any) -> str:
        return json.dumps({
            "timestamp": f"2026-12-29T00:00:{second:02d}+00:00", "tenant_id": tenant, "run_id": run_id,
            "ttft_ms": 100.0, "itl_ms": 10.0, "token_count": 41, "cache_hit": False, "outcome": "ok", **other,
        })

    path = tmp_path / "events.jsonl"
    path.write_text("\n".join([
        event(1, "benchmark_locust", "live"),
        event(2, "benchmark_locust", "live", cache_hit=True),
        event(3, "benchmark_locust", "live", outcome="error"),
        event(14, "benchmark_locust", "live", token_count=1),
        event(30, "benchmark_cache", "run-1", itl_ms=None),
        event(40, "benchmark_cache", "another run"),
        event(59, "benchmark_locust", "live"),  # after the end of the session
    ]), encoding="utf-8")
    session = make_session("ramp", {1: 1.0, 10: 1.0}, {1: 1.0, 10: 1.0})
    session.details["stages"] = [[1, 10], [10, 10]]
    session.manifest.update(started_at="2026-12-29T00:00:00+00:00", finished_at="2026-12-29T00:00:50+00:00")
    session.orchestrator[1].run_id = "run-1"
    session.orchestrator[10].run_id = "run-2"
    assert gateway_view.view_session(session, gateway_view.read_engine_answers(path)) == {
        "locust": {"1": {"answers": 1, "mean_ms": 500.0}, "10": {"answers": 1, "mean_ms": 100.0}},
        "orchestrator": {"1": {"answers": 1, "mean_ms": 100.0}, "10": {"answers": 0, "mean_ms": None}},
    }


# ---------------------------------------------------------------------------
# The published results
# ---------------------------------------------------------------------------

def test_published_report_follows_from_the_committed_runs() -> None:
    """The tolerance, the numbers and an explanation for every flagged pair."""
    sessions = compare.load_sessions()
    assert compare.derive_tolerance(sessions).tolerance_percent == compare.TOLERANCE_PERCENT
    explanations = yaml.safe_load((compare.RESULTS_DIR / "explanations.yaml").read_text(encoding="utf-8"))
    text, unexplained = compare.build_report(sessions, compare.TOLERANCE_PERCENT, explanations)
    assert unexplained == []
    assert text == compare.REPORT_PATH.read_text(encoding="utf-8")
    assert "locust_report.md" in (REPO_ROOT / "README.md").read_text(encoding="utf-8")


def test_one_user_agrees_where_there_are_enough_answers() -> None:
    """
    With one user and at least 100 answers, both tools agree within the tolerance.

    custom_4bit has only about 30, too few for a stable mean. There the gateway's own record must
    agree with both tools instead.
    """
    sessions = [s for s in compare.load_sessions() if s.details["label"] == "ramp"]
    pairs = {pair.configuration: pair for pair in compare.make_pairs(sessions) if pair.users == 1}
    assert set(pairs) == set(crosscheck.ORDER)
    enough = {name for name, pair in pairs.items() if pair.locust.answered >= 100}
    assert enough == {"ollama_q4", "vllm_awq", "vllm_int8"}
    assert not any(compare.is_flagged(pairs[name], compare.TOLERANCE_PERCENT) for name in enough)

    custom = next(s for s in sessions if s.details["configuration"] == "custom_4bit")
    assert custom.gateway_view is not None
    for users in (1, 10, 50, 100):
        for name, levels in (("locust", custom.locust), ("orchestrator", custom.orchestrator)):
            recorded = custom.gateway_view[name][str(users)]["mean_ms"]
            assert levels[users].engine_ms == pytest.approx(recorded, rel=0.03)


def test_services_stayed_healthy_during_every_ramp() -> None:
    """No service problem and no open circuit breaker. Our own runtime has no Prometheus data."""
    for session in compare.load_sessions():
        assert session.health["checks"] > 0
        assert session.health["problems"] == [] and session.health["breaker_trips"] == []
        own_runtime = session.details["configuration"] == "custom_4bit"
        assert session.health["gateway_up_share"] == (None if own_runtime else 1.0)


def test_a_session_is_stored_once_and_only_when_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a tool fails there is no manifest, so the next start repeats the session."""
    calls: list[str] = []
    fails = {"orchestrator": True}

    class FakeGateway:
        def __enter__(self) -> str:
            calls.append("restart")
            return "http://gateway:8080"

        def __exit__(self, *_: Any) -> None:
            pass

    def run_locust(*_: Any) -> list[Path]:
        calls.append("locust")
        path = tmp_path / "x_stats.csv"
        write_stats(path, [("1 users, engine", 2, 50.0)])
        return [path]

    def run_orchestrator(_s: Any, _c: Any, _u: str, _st: Any, folder: Path) -> dict[int, Path]:
        calls.append("orchestrator")
        if fails["orchestrator"]:
            raise crosscheck.BenchmarkError("broken")
        pack_records(folder / "o.jsonl.gz", [{"status_code": 200, "latency_ms": 40.0}])
        return {1: folder / "o.jsonl.gz"}

    monkeypatch.setattr(crosscheck, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(crosscheck, "fresh_gateway", lambda *_: FakeGateway())
    monkeypatch.setattr(crosscheck, "run_locust", run_locust)
    monkeypatch.setattr(crosscheck, "run_orchestrator", run_orchestrator)
    monkeypatch.setattr(crosscheck, "read_breaker_trips", lambda *_: [])
    monkeypatch.setattr(crosscheck, "read_gateway_up_share", lambda *_: 0.5)
    config = load_benchmark_config()
    session = crosscheck.bench.Session(
        config=config, slo=crosscheck.load_slo(), results_dir=tmp_path / "results", env={}, rehearsal=True
    )
    arguments = (session, "engine_a", config.configurations["ollama_q4"], "ramp", [(1, 1)], False)
    folder = tmp_path / "results" / "engine_a" / "ramp"
    with pytest.raises(crosscheck.BenchmarkError, match="broken"):
        crosscheck.measure_session(*arguments)
    assert not (folder / "manifest.json").exists()

    fails["orchestrator"] = False
    calls.clear()
    crosscheck.measure_session(*arguments)
    crosscheck.measure_session(*arguments)
    # The orchestrator goes first here, each tool gets its own restart, and nothing runs twice.
    assert calls == ["restart", "orchestrator", "restart", "locust"]
    loaded = compare.load_sessions(tmp_path / "results", root=tmp_path)[0]
    assert loaded.health["gateway_up_share"] == 0.5
    assert loaded.locust[1].mean_ms == 50.0 and loaded.orchestrator[1].mean_ms == 40.0
