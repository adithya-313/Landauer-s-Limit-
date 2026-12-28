"""
Tests for the benchmark runner, the Postgres copy and the report.

A small Python program plays `vllm bench serve`: it prints the same two marker lines and writes the
same kind of result file. Everything else, from folders to manifests, is the real code.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient
import pytest

from bench_config import cache_run_folder, load_benchmark_config, load_plan, run_folder
import open_loop_store
from scripts import build_serving_report as report
from scripts import run_open_loop_bench as bench
from scripts.serve_custom_runtime import create_direct_app
from slo import load_slo

FAKE_TOOL = """
import json, os, sys, time
args = sys.argv[1:]
value = lambda name: args[args.index(name) + 1]
count = int(value("--num-prompts"))
print("INFO loading", flush=True)
print("Starting main benchmark run...", flush=True)
time.sleep(float(os.environ.get("FAKE_SECONDS", "0")))
through_gateway = value("--served-model-name") == "llamacpp_local"
first = 0.110 if through_gateway else 0.100
print("===== Serving Benchmark Result =====", flush=True)
time.sleep(float(os.environ.get("FAKE_SECONDS_AFTER", "0")))
if os.environ.get("FAKE_FAILS"):
    sys.exit("the engine is gone")
json.dump({
    "duration": count / 2, "ttfts": [first] * count, "itls": [[0.01, 0.01]] * count,
    "output_lens": [int(os.environ.get("FAKE_TOKENS", "3"))] * count, "start_times": list(range(count)), "errors": [""] * count,
    "generated_texts": ["a b c"] * count, "request_goodput": 2.0, "failed": 0,
}, open(os.path.join(value("--result-dir"), "raw.json"), "w"))
"""

# Prints a reading every 0.05 s, and one without a line end, as if it was stopped while writing.
FAKE_POWER = (
    "import sys, time\n"
    "print('power.draw [W]', flush=True)\n"
    "while True:\n"
    "    print('50.00 W', flush=True); sys.stdout.write('5'); sys.stdout.flush(); time.sleep(0.05)\n"
    "    sys.stdout.write('0.00 W\\n')\n"
)


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> bench.Session:
    """A benchmark session with the committed config, two rates, and fakes for tool and GPU."""
    tool = tmp_path / "fake_tool.py"
    tool.write_text(FAKE_TOOL, encoding="utf-8")

    def fake_command(session: bench.Session, spec: bench.RunSpec, run_id: str, output: Path) -> list[str]:
        arguments = bench.tool_arguments(session, spec, run_id)
        return [sys.executable, str(tool), *arguments, "--result-dir", str(output)]

    monkeypatch.setattr(bench, "client_command", fake_command)
    monkeypatch.setattr(bench, "POWER_COMMAND", [sys.executable, "-c", FAKE_POWER])
    config = load_benchmark_config()
    config.methodology.capacity_fractions = [0.5, 1.0]
    keys = {"LANDAUER_BENCH_API_KEY": "secret-1", "LANDAUER_BENCH_CACHE_API_KEY": "secret-2"}
    return bench.Session(
        config=config, slo=load_slo(), results_dir=tmp_path / "results", env=keys,
        local_client="unused", rehearsal=True,
    )


def test_a_sweep_can_be_stopped_and_continued(
    session: bench.Session, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    2 rates x 2 paths x 3 repetitions are 12 runs. After an interruption only the unfinished run is
    made again. Then the real report code reads the folders.
    """
    bench.command_run(session, "ollama_q4")
    plan = load_plan(session.results_dir, "ollama_q4")
    assert plan is not None and plan.capacity_rps == 2.0 and plan.rates == [1.0, 2.0]
    folders = [
        run_folder(session.results_dir, "ollama_q4", path, rate, n)
        for path in ("direct", "gateway") for rate in plan.rates for n in (1, 2, 3)
    ]
    before = {folder: (folder / "manifest.json").read_bytes() for folder in folders}
    assert len({json.loads(content)["run_id"] for content in before.values()}) == 12

    interrupted = folders[5]
    (interrupted / "manifest.json").unlink()
    (interrupted / "leftover.txt").write_text("x", encoding="utf-8")
    bench.command_run(session, "ollama_q4")
    after = {folder: (folder / "manifest.json").read_bytes() for folder in folders}
    assert [folder for folder in folders if before[folder] != after[folder]] == [interrupted]
    assert not (interrupted / "leftover.txt").exists()

    with pytest.raises(report.ReportError, match="rehearsals"):
        report.build(session.config, session.slo, session.results_dir)
    text, summary, unexplained = report.build(
        session.config, session.slo, session.results_dir, allow_rehearsal=True
    )
    assert unexplained == []
    # The fake gateway path starts 10 ms later than the direct path.
    assert "| ollama_q4 | 1 | 10 ± 0 | 10 ± 0 |" in text
    assert "| vllm_awq | vllm_local | awq-int4 | not run |" in text
    point = summary["configurations"]["ollama_q4"]["gateway"]["2"]
    assert point["goodput_premium"] == {"mean": 2.0, "std": 0.0, "half_width": 0.0}
    assert "secret-1" not in capsys.readouterr().out


def _one_run(session: bench.Session) -> bench.RunSpec:
    """The first run of the sweep, straight to the engine."""
    plan = bench.make_plan(2.0, 198, session.config.methodology)
    return bench.list_engine_runs(session, "ollama_q4", plan, "secret-1")[0]


def test_power_is_only_recorded_during_the_measured_part(
    session: bench.Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fake tool measures for 0.5 s and then works 1.5 s more, which must not be recorded."""
    monkeypatch.setenv("FAKE_SECONDS", "0.5")
    monkeypatch.setenv("FAKE_SECONDS_AFTER", "1.5")
    spec = _one_run(session)
    result = bench.measure(session, spec)
    log = (spec.folder / "power_draw.log").read_text(encoding="utf-8")
    assert log.startswith("power.draw [W]\n") and log.endswith("\n")
    assert 1 <= log.count("50.00 W") <= 40  # 40 readings are 1 s. The whole 2 s would give 80.
    assert result["mean_power_w"] == 50.0
    manifest = json.loads((spec.folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["open_loop"]["seed"] == 101 and manifest["open_loop"]["rehearsal"] is True
    assert "config/slo.yaml" in manifest["config_hashes"]
    assert "config/benchmark.yaml" in manifest["config_hashes"]
    assert len(manifest["output_files"]) == 3


def test_a_failed_tool_leaves_no_finished_run(
    session: bench.Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error shows what the tool said, and the run will be made again next time."""
    monkeypatch.setenv("FAKE_FAILS", "1")
    spec = _one_run(session)
    with pytest.raises(bench.BenchmarkError, match="the engine is gone"):
        bench.measure(session, spec)
    assert not bench.is_finished(spec.folder)


def test_an_engine_that_ignores_the_length_limit_is_refused(
    session: bench.Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """140 tokens are within 10% of the limit of 128, 141 are not."""
    monkeypatch.setenv("FAKE_TOKENS", "140")
    bench.measure(session, _one_run(session))
    monkeypatch.setenv("FAKE_TOKENS", "141")
    with pytest.raises(bench.BenchmarkError, match="141 tokens"):
        bench.measure(session, _one_run(session))


def test_order_of_runs_is_fair(session: bench.Session) -> None:
    """Each path goes first equally often, and repetition 1 of all rates comes before repetition 2."""
    session.config.methodology.capacity_fractions = [0.25, 0.5, 0.75, 1.0]
    plan = bench.make_plan(4.0, 198, session.config.methodology)
    runs = bench.list_engine_runs(session, "ollama_q4", plan, "secret-1")
    assert [spec.repetition for spec in runs] == [1] * 8 + [2] * 8 + [3] * 8
    first_of_pair = [spec.path for spec in runs[::2]]
    assert first_of_pair.count("direct") == first_of_pair.count("gateway") == 6
    for one, other in zip(runs[::2], runs[1::2]):
        assert (one.rate, one.seed, one.prompt_count) == (other.rate, other.seed, other.prompt_count)
        assert {one.path, other.path} == {"direct", "gateway"}
    # The key of the gateway is never sent to an engine.
    assert {spec.api_key for spec in runs if spec.path == "direct"} == {""}


def test_real_command_keeps_the_key_out_of_the_process_list(tmp_path: Path) -> None:
    """Checks the Docker command itself, which the other tests replace."""
    session = bench.Session(load_benchmark_config(), load_slo(), tmp_path, {})
    plan = bench.make_plan(2.0, 198, session.config.methodology)
    spec = next(
        s for s in bench.list_engine_runs(session, "vllm_awq", plan, "secret-1") if s.path == "gateway"
    )
    command = bench.client_command(session, spec, "run-id", tmp_path)
    assert not any("secret-1" in part for part in command)
    assert command[command.index("--served-model-name") + 1] == "vllm_local"
    assert command[command.index("--base-url") + 1] == "http://gateway:8080"
    assert command[command.index("--goodput") + 1: command.index("--goodput") + 3] == ["ttft:1000", "tpot:100"]
    assert {"--skip-chat-template", "--disable-shuffle"} <= set(command)


def test_a_busy_gpu_stops_the_run(session: bench.Session, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three calm readings in a row are needed. One pause between two busy ones is not enough."""
    session.rehearsal = False
    session.config.methodology.idle_wait_seconds = 100
    clock = iter(range(1000))
    monkeypatch.setattr(bench.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(bench.time, "sleep", lambda seconds: None)
    loads = iter([0, 90, 0, 0, 5])
    monkeypatch.setattr(bench, "read_gpu_load", lambda: next(loads))
    bench.wait_for_idle_gpu(session)
    assert list(loads) == []
    monkeypatch.setattr(bench, "read_gpu_load", lambda: 6.0)
    with pytest.raises(bench.BenchmarkError, match="busy"):
        bench.wait_for_idle_gpu(session)


def test_another_running_engine_stops_the_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even an engine that answers with an error or too slowly could receive our requests."""
    def answer(url: str, timeout: float) -> Any:
        if "down" in url:
            raise bench.httpx.ConnectError("refused")
        if "slow" in url:
            raise bench.httpx.ReadTimeout("slow")
        return None

    monkeypatch.setattr(bench.httpx, "get", answer)
    bench.check_is_down(["http://down"])
    for url in ("http://up", "http://slow"):
        with pytest.raises(bench.BenchmarkError, match=url):
            bench.check_is_down(["http://down", url])


def test_docker_errors_are_shown(session: bench.Session, monkeypatch: pytest.MonkeyPatch) -> None:
    """A port that is taken must be named, not hidden behind "exit status 125"."""
    def fake_run(command: list[str], **options: Any) -> Any:
        failed = command[:2] == ["docker", "run"]
        return bench.subprocess.CompletedProcess(command, 125 if failed else 0, "", "port is already allocated")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    with pytest.raises(bench.BenchmarkError, match="could not start vLLM: port is already"):
        bench.start_engine(session, session.config.configurations["vllm_awq"])


def test_vllm_needs_its_port_to_be_free() -> None:
    """Another project may use the port. That must be noticed before anything is started."""
    for configuration in load_benchmark_config().configurations.values():
        if configuration.server_args:
            assert "http://127.0.0.1:8011" in configuration.must_be_down


def test_gateway_and_benchmark_use_the_same_vllm_port() -> None:
    """The port is written in two files. If they differ, the gateway finds no engine."""
    from engine_config import load_engine_specs

    config = load_benchmark_config()
    specs = {spec.id: spec for spec in load_engine_specs("deploy/gateway-config/config.yaml")}
    for configuration in config.configurations.values():
        if configuration.server_args:
            assert configuration.direct_url.endswith(f":{config.client.engine_port}")
            assert specs[configuration.engine].url == f"{configuration.direct_url}/v1"


def test_unattended_night_survives_problems(
    session: bench.Session, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One engine fails completely. The others are still measured and the problem is reported."""
    monkeypatch.setattr(bench, "keep_computer_awake", lambda: None)
    monkeypatch.setattr(bench, "check_is_down", lambda urls: None)
    events = []

    @bench.contextmanager
    def fake_server(name: str, command: list[str], ready_url: str) -> Any:
        events.append(f"start {name}")
        try:
            yield
        finally:
            events.append(f"stop {name}")

    def fake_run(session: bench.Session, name: str) -> None:
        events.append(name)
        if name == "ollama_q4":
            raise RuntimeError("model is missing")

    monkeypatch.setattr(bench, "background_server", fake_server)
    monkeypatch.setattr(bench, "command_run", fake_run)
    with pytest.raises(bench.BenchmarkError, match="ollama_q4: RuntimeError: model is missing"):
        bench.command_all(session)
    assert events == [
        "start ollama_q4", "ollama_q4", "stop ollama_q4", "vllm_awq", "vllm_int8",
        "start custom_4bit", "custom_4bit", "stop custom_4bit",
    ]


def test_a_failed_run_is_tried_once_more(
    session: bench.Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first try fails and the second works. Two failures in a row are an error."""
    monkeypatch.setattr(bench, "RETRY_PAUSE_SECONDS", 0)
    real_measure, tries = bench.measure, []

    def flaky(session: bench.Session, spec: bench.RunSpec) -> dict[str, Any]:
        tries.append(spec)
        if len(tries) == 1:
            raise bench.BenchmarkError("short problem")
        return real_measure(session, spec)

    spec = _one_run(session)
    monkeypatch.setattr(bench, "measure", flaky)
    bench.measure_all(session, [spec])
    assert len(tries) == 2 and bench.is_finished(spec.folder)

    def broken(session: bench.Session, spec: bench.RunSpec) -> dict[str, Any]:
        raise bench.BenchmarkError("still broken")

    monkeypatch.setattr(bench, "measure", broken)
    (spec.folder / "manifest.json").unlink()
    with pytest.raises(bench.BenchmarkError, match="still broken"):
        bench.measure_all(session, [spec])


def test_background_server_is_started_and_stopped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Uses a real small web server. One that ends at once is reported with its log."""
    import socket

    monkeypatch.setattr(bench, "SERVER_LOG_DIR", tmp_path)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"]
    with bench.background_server("web", command, url):
        assert bench.httpx.get(url).status_code == 200
    bench.check_is_down([url])
    with pytest.raises(bench.BenchmarkError, match="no model"):
        with bench.background_server("bad", [sys.executable, "-c", "raise SystemExit('no model')"], url):
            pass


def test_load_of_other_containers_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Our own containers do not count, and a Docker problem gives None instead of 0."""
    output = "landauer-gateway-1 50.00%\nproject-ashfall-triton-1 12.50%\nproject-ashfall-redis-1 0.50%\n"

    def fake_run(command: list[str], **options: Any) -> Any:
        return bench.subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    assert bench.read_other_containers() == {"containers": 2, "cpu_percent": 13.0}
    output = "strange text\n"
    assert bench.read_other_containers() is None


@pytest.mark.parametrize(
    ("free_kb", "name", "is_enough"),
    [
        (5242880, "vllm_awq", True),   # exactly 5 GB: 3.5 for vLLM and 1.5 for the load generator
        (5242879 - 10240, "vllm_awq", False),
        (1572864, "ollama_q4", True),  # Ollama runs outside Docker, so 1.5 GB are enough
        (1000000, "ollama_q4", False),
    ],
)
def test_too_little_memory_stops_before_anything_starts(
    session: bench.Session, monkeypatch: pytest.MonkeyPatch, free_kb: int, name: str, is_enough: bool
) -> None:
    """Filling Docker's memory would stop the containers of every other project."""
    session.local_client = None
    meminfo = f"MemTotal: 8000000 kB\nMemFree: 1 kB\nMemAvailable: {free_kb} kB\n"

    def fake_run(command: list[str], **options: Any) -> Any:
        return bench.subprocess.CompletedProcess(command, 0, meminfo, "")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    configuration = session.config.configurations[name]
    if is_enough:
        bench.check_free_memory(session, configuration)
    else:
        with pytest.raises(bench.BenchmarkError, match="Not enough memory"):
            bench.check_free_memory(session, configuration)


def test_both_containers_have_a_memory_limit(
    session: bench.Session, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without a limit, one of them can take the memory of all projects."""
    commands = []

    def fake_run(command: list[str], **options: Any) -> Any:
        commands.append(command)
        return bench.subprocess.CompletedProcess(command, 1, "", "stop here")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    with pytest.raises(bench.BenchmarkError):
        bench.start_engine(session, session.config.configurations["vllm_awq"])
    engine = next(command for command in commands if command[:2] == ["docker", "run"])
    assert engine[engine.index("--memory") + 1] == "3584m"
    assert engine[engine.index("--memory-swap") + 1] == "5632m"
    # Offline, vLLM would use a folder name as model name, which the gateway does not ask for.
    assert "HF_HUB_OFFLINE=1" in engine
    assert engine[engine.index("--served-model-name") + 1] == "Qwen/Qwen2.5-1.5B-Instruct-AWQ"

    monkeypatch.undo()  # brings back the real client_command, which the session fixture replaces
    session.local_client = None
    client = bench.client_command(session, _one_run(session), "id", tmp_path)
    assert client[client.index("--memory") + 1] == client[client.index("--memory-swap") + 1] == "1536m"


def test_a_lost_connection_does_not_end_the_download(
    session: bench.Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The third attempt works. Every second one uses the public name server."""
    attempts = []

    def fake_run(command: list[str], **options: Any) -> Any:
        if command[:2] != ["docker", "run"]:
            return bench.subprocess.CompletedProcess(command, 0, "", "")
        attempts.append(command)
        failed = len(attempts) < 3
        return bench.subprocess.CompletedProcess(command, int(failed), "", "Traceback\nno name resolution\n")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    monkeypatch.setattr(bench.time, "sleep", lambda seconds: None)
    model = session.config.configurations["vllm_int8"].direct_model
    bench.download_model(session, model)
    assert [("--dns" in command) for command in attempts] == [False, True, False]
    assert attempts[0][-3:] == [model, "980229dd1b72da88536f850553a1cb9187fabc83", "model.safetensors"]

    attempts.clear()
    monkeypatch.setattr(bench, "DOWNLOAD_ATTEMPTS", 2)
    with pytest.raises(bench.BenchmarkError, match="Could not download .*no name resolution"):
        bench.download_model(session, model)
    assert len(attempts) == 2


def test_an_unfinished_download_is_noticed(tmp_path: Path) -> None:
    """Runs the real program from the container with a stand-in for the download library."""
    (tmp_path / "huggingface_hub.py").write_text(
        "def snapshot_download(repo, revision): return " + repr(str(tmp_path)), encoding="utf-8"
    )
    (tmp_path / "here.json").write_text("{}", encoding="utf-8")

    def run(*files: str) -> Any:
        return bench.subprocess.run(
            [sys.executable, "-c", bench.DOWNLOAD_PROGRAM, "repo", "revision", *files],
            capture_output=True, text=True, env={**bench.os.environ, "PYTHONPATH": str(tmp_path)},
        )

    assert run("here.json").returncode == 0
    broken = run("here.json", "model.safetensors")
    assert broken.returncode == 1 and "model.safetensors" in broken.stderr


def test_a_docker_crash_ends_the_night_at_once(
    session: bench.Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If Docker is down, the other engines must not be tried."""
    session.local_client = None
    session.config.unattended_order = ["vllm_awq", "vllm_int8"]
    tried = []

    def fake_run(session: bench.Session, name: str) -> None:
        tried.append(name)
        raise bench.BenchmarkError("unexpected EOF")

    def docker_hangs(command: list[str], **options: Any) -> Any:
        raise bench.subprocess.TimeoutExpired(command, 60)

    monkeypatch.setattr(bench, "keep_computer_awake", lambda: None)
    monkeypatch.setattr(bench, "command_run", fake_run)
    monkeypatch.setattr(bench.subprocess, "run", docker_hangs)
    with pytest.raises(bench.DockerDownError):
        bench.command_all(session)
    assert tried == ["vllm_awq"]


def test_a_tool_that_hangs_is_ended(session: bench.Session, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the time limit this run would wait for a minute, and a real one forever."""
    monkeypatch.setenv("FAKE_SECONDS", "60")
    monkeypatch.setattr(bench, "TOOL_TIMEOUT_SECONDS", 1.0)
    started = bench.time.monotonic()
    with pytest.raises(bench.BenchmarkError, match="failed"):
        bench.measure(session, _one_run(session))
    assert bench.time.monotonic() - started < 30


def test_battery_mode_is_refused(session: bench.Session, monkeypatch: pytest.MonkeyPatch) -> None:
    """The GPU is idle, but without the charger it is much slower."""
    session.rehearsal = False
    clock = iter(range(0, 100000, 100))
    monkeypatch.setattr(bench.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(bench.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(bench, "read_gpu_load", lambda: 0.0)
    monkeypatch.setattr(bench, "is_on_battery", lambda: True)
    with pytest.raises(bench.BenchmarkError, match="battery"):
        bench.wait_for_idle_gpu(session)


def test_battery_state_can_be_read() -> None:
    """Runs the real call, which matters on Windows. A desktop or server is never on battery."""
    assert bench.is_on_battery() is False


def test_uncommitted_code_is_refused(session: bench.Session, monkeypatch: pytest.MonkeyPatch) -> None:
    """The manifest would name a commit that is not the code that ran."""
    session.rehearsal = False
    monkeypatch.setattr(bench.manifests, "get_git_info", lambda: ("abc", True))
    with pytest.raises(bench.BenchmarkError, match="Commit"):
        bench.check_code_is_committed(session)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

@pytest.fixture
def finished(session: bench.Session) -> bench.Session:
    """A session with one finished configuration of 12 runs."""
    bench.command_run(session, "ollama_q4")
    return session


def _build(session: bench.Session) -> tuple[str, dict[str, Any], list[str]]:
    """Builds the report from rehearsal runs."""
    return report.build(session.config, session.slo, session.results_dir, allow_rehearsal=True)


def _change_json(path: Path, **changes: Any) -> None:
    """Changes some values of a JSON file."""
    content = json.loads(path.read_text(encoding="utf-8"))
    content.update(changes)
    path.write_text(json.dumps(content), encoding="utf-8")


def test_report_refuses_numbers_that_do_not_follow_from_the_raw_data(finished: bench.Session) -> None:
    """A result edited by hand must not get into the report."""
    folder = run_folder(finished.results_dir, "ollama_q4", "direct", 1.0, 2)
    _change_json(folder / "result.json", goodput_premium=2.5)
    with pytest.raises(report.ReportError, match="goodput_premium is 2.5"):
        _build(finished)


def test_report_refuses_mixed_conditions(finished: bench.Session) -> None:
    """All runs need the same limits, method and GPU."""
    folder = run_folder(finished.results_dir, "ollama_q4", "direct", 1.0, 2)
    manifest_file = folder / "manifest.json"
    original = manifest_file.read_text(encoding="utf-8")
    hashes = json.loads(original)["config_hashes"]
    _change_json(manifest_file, config_hashes={**hashes, "config/slo.yaml": "other"})
    with pytest.raises(report.ReportError, match="slo.yaml was changed"):
        _build(finished)
    manifest_file.write_text(original, encoding="utf-8")
    _change_json(manifest_file, gpu_name="Another GPU")
    with pytest.raises(report.ReportError, match="different GPUs"):
        _build(finished)


def test_report_names_a_repetition_in_another_laptop_state(finished: bench.Session) -> None:
    """One repetition with 16 ms instead of 10 ms per token is listed, and steady ones are not."""
    assert "very different median ITL" not in _build(finished)[0]
    folder = run_folder(finished.results_dir, "ollama_q4", "direct", 1.0, 1)
    records = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    for record in records:
        record["itl_ms"] = [16.0, 16.0]
    lines = "\n".join(json.dumps(record) for record in records)
    (folder / "requests.jsonl").write_text(lines, encoding="utf-8")
    _change_json(folder / "result.json", itl_p50_ms=16.0, itl_p95_ms=16.0, total_p50_ms=132.0, total_p95_ms=132.0)
    text = _build(finished)[0]
    assert "- direct, rate 1, repetition 1: 16.0 ms, usually 10.0 ms" in text


def test_two_of_three_repetitions_are_not_a_result(finished: bench.Session) -> None:
    """The point is shown as "not run" and is null for programs."""
    folder = run_folder(finished.results_dir, "ollama_q4", "gateway", 2.0, 3)
    (folder / "manifest.json").unlink()
    text, summary, _ = _build(finished)
    assert "| ollama_q4 | 2 | not run | not run |" in text
    assert summary["configurations"]["ollama_q4"]["gateway"]["2"] is None


def test_a_gateway_faster_than_the_engine_needs_an_explanation(finished: bench.Session) -> None:
    """Swaps both paths, so the gateway seems to save 10 ms."""
    base = finished.results_dir / "ollama_q4"
    (base / "direct").rename(base / "swap")
    (base / "gateway").rename(base / "direct")
    (base / "swap").rename(base / "gateway")
    text, _, unexplained = _build(finished)
    keys = ["ollama_q4 1 ttft", "ollama_q4 1 total", "ollama_q4 2 ttft", "ollama_q4 2 total"]
    assert unexplained == keys
    assert "NOT EXPLAINED YET" in text

    lines = "".join(f'"{key}": "Paths were swapped."\n' for key in keys)
    (finished.results_dir / "anomalies.yaml").write_text(lines, encoding="utf-8")
    text, _, unexplained = _build(finished)
    assert unexplained == [] and text.count("Paths were swapped.") == 4


def test_findings_are_copied_into_the_report(finished: bench.Session) -> None:
    """Without the file there is no empty section."""
    assert "What we learned" not in _build(finished)[0]
    (finished.results_dir / "findings.md").write_text("The gateway is slow.\n", encoding="utf-8")
    assert "## What we learned\n\nThe gateway is slow.\n\n## Overview" in _build(finished)[0]


def test_published_report_follows_from_the_committed_runs() -> None:
    """
    Builds serving_report.md again from the raw data of all runs and compares it with the committed
    file. Also covers: every run has a manifest, every measured point has three repetitions with an
    interval, and every point where the gateway looked faster has an explanation.
    """
    results_dir = report.REPO_ROOT / "bench_results"
    config = load_benchmark_config()
    text, summary, unexplained = report.build(config, load_slo(), results_dir)
    assert text == (report.REPO_ROOT / "serving_report.md").read_text(encoding="utf-8")
    assert summary == json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    assert unexplained == []

    results = {path.parent for path in results_dir.rglob("result.json")}
    assert results == {path.parent for path in results_dir.rglob("manifest.json")}
    measured = {name for name, entry in config.configurations.items() if entry.not_run is None}
    assert set(summary["configurations"]) == measured
    for by_path in summary["configurations"].values():
        for rates in by_path.values():
            assert len(rates) == len(config.methodology.capacity_fractions)
            for point in rates.values():
                assert all(spread["half_width"] is not None for spread in point.values())


def test_one_published_goodput_by_hand() -> None:
    """Counts the good requests of one real run without using our own functions."""
    folder = report.REPO_ROOT / "bench_results/vllm_int8/gateway/rate_18.3/rep_1"
    good = 0
    for line in (folder / "requests.jsonl").read_text(encoding="utf-8").splitlines():
        request = json.loads(line)
        average = sum(request["itl_ms"]) / max(1, request["output_tokens"] - 1)
        if request["error"] is None and request["ttft_ms"] <= 1000 and average <= 100:
            good += 1
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert 0 < good < 198
    assert result["goodput_premium"] == pytest.approx(good / result["duration_s"])
    # No request of this run failed in secret, so the benchmark tool must agree.
    assert result["tool_goodput"] == pytest.approx(result["goodput_premium"], rel=0.01)


def test_cache_scenario_uses_its_own_tenant(
    finished: bench.Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache is filled with the cache tenant's key. The rate is half of the 2 requests/s."""
    filled_with = []
    monkeypatch.setattr(bench, "fill_cache", lambda session, configuration, key: filled_with.append(key))
    bench.command_cache(finished)
    assert filled_with == ["secret-2"]
    for scenario in ("cache_off", "cache_on"):
        assert bench.is_finished(cache_run_folder(finished.results_dir, scenario, 3))
    assert "| cache on | 1 | 2 ± 0 |" in _build(finished)[0]


# ---------------------------------------------------------------------------
# Postgres copy and the bare endpoint of our own runtime
# ---------------------------------------------------------------------------

def test_store_adds_only_what_is_missing(
    session: bench.Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also covers a stop between the two writes: the manifest exists, but the result does not."""
    spec = _one_run(session)
    result = bench.measure(session, spec)
    stored: dict[str, list[Any]] = {"run_manifests": [], "open_loop_results": []}

    class FakeConnection:
        async def fetchval(self, query: str, run_id: str) -> Any:
            table = query.split("FROM ")[1].split(" ")[0]
            return 1 if any(row[0] == run_id for row in stored[table]) else None

        async def execute(self, query: str, *values: Any) -> None:
            assert query.count("$") == len(values) == len(open_loop_store.RESULT_COLUMNS)
            stored["open_loop_results"].append(values)

        async def close(self) -> None:
            pass

    async def fake_connect(dsn: str) -> FakeConnection:
        return FakeConnection()

    async def fake_store_manifest(manifest: dict[str, Any], sha: str, dsn: str) -> None:
        stored["run_manifests"].append((manifest["run_id"], sha))

    monkeypatch.setattr(open_loop_store.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(open_loop_store, "store_manifest", fake_store_manifest)

    assert asyncio.run(open_loop_store.store_runs([spec.folder], "dsn")) == 1
    assert asyncio.run(open_loop_store.store_runs([spec.folder], "dsn")) == 0
    stored["open_loop_results"].clear()
    assert asyncio.run(open_loop_store.store_runs([spec.folder], "dsn")) == 1
    assert len(stored["run_manifests"]) == 1
    row = dict(zip(open_loop_store.RESULT_COLUMNS, stored["open_loop_results"][0]))
    assert row["run_id"] == result["run_id"] and row["goodput_premium"] == 2.0


def test_every_table_column_is_stored() -> None:
    """The migration and the INSERT list the columns separately and must match."""
    migration = Path("migrations/versions/0006_add_open_loop_results_table.py").read_text(encoding="utf-8")
    for column in open_loop_store.RESULT_COLUMNS:
        assert f'sa.Column("{column}"' in migration
    assert migration.count("sa.Column(") == len(open_loop_store.RESULT_COLUMNS)


def test_bare_endpoint_speaks_the_format_of_the_tool() -> None:
    """One event per piece, then the token count, then the end mark. The limit is passed on."""
    calls: list[dict[str, Any]] = []

    class FakeAdapter:
        async def generate(self, prompt: str, **settings: Any) -> Any:
            calls.append({"prompt": prompt, **settings})
            for piece in ("Hel", "lo"):
                yield piece

    client = TestClient(create_direct_app(FakeAdapter()))
    message = {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
    response = client.post(
        "/v1/chat/completions",
        json={"model": "x", "messages": [message], "max_completion_tokens": 5, "temperature": 0},
    )
    events = [part.removeprefix("data: ") for part in response.text.strip().split("\n\n")]
    assert events[-1] == "[DONE]"
    texts = [json.loads(event)["choices"][0]["delta"]["content"] for event in events[:2]]
    assert texts == ["Hel", "lo"]
    assert json.loads(events[2])["usage"] == {"completion_tokens": 2}
    assert calls[0]["prompt"] == "Hi" and calls[0]["max_tokens"] == 5
    assert calls[0]["messages"] == [{"role": "user", "content": "Hi"}]
