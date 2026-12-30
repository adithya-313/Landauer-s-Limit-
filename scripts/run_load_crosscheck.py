"""
scripts/run_load_crosscheck.py
==============================
Lets Locust and orchestrator.py measure the same thing one after the other, so that
compare_load_results.py can check them against each other. Runs for hours without a person.

What "all" does:
1. ollama_q4: three short sessions with one user, for the tolerance, then the full ramp.
2. The full ramp with every other engine. A ramp is 1, 10, 50 and 100 users, 2 minutes each.

In every session both tools send the same requests, from a container in the same Docker network, to
a gateway that was just restarted. So both start with an empty cache and closed circuit breakers.

A session is stored in crosscheck_results/<engine>/<session>/:
    orchestrator_<users>.jsonl.gz   the orchestrator's own records, packed
    health.json                     state of the services, circuit breakers and GPU load
    manifest.json                   code version, settings and file hashes. Written last.
    gateway_view.json               only for ramps: what the gateway itself recorded
Locust's CSV files go to locust_results/, and the manifest names them.

It can be stopped at any time. Started again, it skips every session that has a manifest.

Usage:
    python scripts/run_load_crosscheck.py all
    python scripts/run_load_crosscheck.py run vllm_int8
    python scripts/run_load_crosscheck.py status
    python scripts/run_load_crosscheck.py rehearse llamacpp_local
        A test of this program itself, about a minute, with an engine that is already running. Its
        numbers are thrown away. The automatic checks on GitHub do this with every change.
Before the first time: python scripts/add_benchmark_tenants.py, commit, docker compose up -d --wait
Starting and stopping the engines comes from scripts/run_open_loop_bench.py.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Optional
import uuid

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench_config import Configuration, is_finished, load_benchmark_config, read_env_keys  # noqa: E402
import compare_load_results as compare  # noqa: E402
import model_manifest  # noqa: E402
import run_with_manifest as manifests  # noqa: E402
from scripts import run_open_loop_bench as bench  # noqa: E402
from scripts import extract_gateway_view  # noqa: E402
from scripts.build_bench_dataset import first_user_message  # noqa: E402
from slo import load_slo  # noqa: E402

LOCUST_DIR = REPO_ROOT / "locust_results"

# (users, seconds). The levels are DEFAULT_CONCURRENCY_LEVELS of orchestrator.py.
RAMP = [(1, 120), (10, 120), (50, 120), (100, 120)]
ONE_USER = [(1, 120)]

# This engine gets the repeated sessions for the tolerance. Ollama needs no memory inside Docker, so
# it can also be measured while other projects fill Docker's memory.
TOLERANCE_CONFIGURATION = "ollama_q4"
TOLERANCE_REPETITIONS = 3
# The engine for the tolerance comes first. The two with vLLM come last, because they need the most
# free memory in Docker.
ORDER = ["ollama_q4", "custom_4bit", "vllm_awq", "vllm_int8"]

# Two of the 200 questions have up to 2201 tokens. Phase 14 leaves them out and gives vLLM room for
# 2048. Here all 200 are asked, so vLLM needs room for 2201 + 50 for the answer + the chat format.
VLLM_ROOM_TOKENS = 2560

ORCHESTRATOR_IMAGE = "landauer-gateway:phase9"  # It has Python and httpx, all that is needed.
ORCHESTRATOR_CONTAINER = "landauer_crosscheck_orchestrator"
# The most memory Locust or the orchestrator may use, in GB. Only one of them runs at a time. The
# limit for Locust is mem_limit in docker-compose.yml.
TOOL_MEMORY_GB = 0.5
HEALTH_CHECK_SECONDS = 15.0
# Everything in docker-compose.yml that runs all the time.
STACK_SERVICES = ("gateway", "postgres", "prometheus", "jaeger", "grafana")

# Runs inside the container with: engine, quantization, JSON list of [users, seconds, run ID].
ORCHESTRATOR_PROGRAM = """
import asyncio, json, sys
sys.path.insert(0, "/code")
import orchestrator
engine, quantization, stages = sys.argv[1:]
prompts = json.load(open("/code/prompts.json", encoding="utf-8"))
for users, seconds, run_id in json.loads(stages):
    asyncio.run(orchestrator.run_benchmark(engine, quantization, users, seconds, run_id, prompts=prompts))
"""

BenchmarkError = bench.BenchmarkError


def make_prompt_pool(conversations: list[dict[str, Any]], warm_ids: tuple[str, ...]) -> list[str]:
    """
    Returns a list in which every question appears as often as Locust would choose it.

    Locust takes 7 of 10 questions from all 200 and 3 of 10 from the ten warm ones. The orchestrator
    picks at random from one list. So all 200 are in it 7 times (1400 entries), and each warm one 60
    times more (600 entries). 1400 to 600 is 7 to 3.
    """
    questions = {conversation["id"]: first_user_message(conversation) for conversation in conversations}
    warm_copies = 3 * len(questions) // len(warm_ids)
    return 7 * list(questions.values()) + warm_copies * [questions[name] for name in warm_ids]


def read_warm_ids() -> tuple[str, ...]:
    """
    Reads WARM_PROMPT_IDS from locustfile.py without running it.

    Running it needs the Locust package, which only its container has.
    """
    import ast

    tree = ast.parse((REPO_ROOT / "locustfile.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "WARM_PROMPT_IDS":
            return ast.literal_eval(node.value)
    raise BenchmarkError("locustfile.py has no WARM_PROMPT_IDS")


# ---------------------------------------------------------------------------
# Watching the services
# ---------------------------------------------------------------------------

def find_service_problems() -> list[str]:
    """
    Returns the services of our stack that are not running or not healthy. Normally none.

    Other containers are ignored. Docker also lists stopped ones of services that were removed from
    docker-compose.yml long ago, and they say nothing about the stack of today.
    """
    done = subprocess.run(
        ["docker", "compose", "ps", "--all", "--format", "{{.Service}} {{.State}} {{.Health}}"],
        capture_output=True, text=True, timeout=60,
    )
    if done.returncode != 0:
        return [f"docker compose ps failed: {done.stderr.strip()[-200:]}"]
    problems, found = [], set()
    for line in done.stdout.splitlines():
        service, state, *health = line.split()
        found.add(service)
        if service in STACK_SERVICES and (state != "running" or health[:1] != ["healthy"]):
            problems.append(line.strip())
    return problems + [f"{service} does not exist" for service in STACK_SERVICES if service not in found]


class HealthWatch:
    """Checks the services and the GPU load every 15 seconds in the background."""

    def __init__(self) -> None:
        self.checks = 0
        self.problems: list[str] = []
        self.gpu_loads: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        """Runs until stop(). A check that fails is itself noted as a problem."""
        while not self._stop.wait(HEALTH_CHECK_SECONDS):
            self.checks += 1
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                self.problems += [f"{now} {problem}" for problem in find_service_problems()]
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self.problems.append(f"{now} check failed: {type(exc).__name__}")
            try:
                self.gpu_loads.append(bench.read_gpu_load())
            except BenchmarkError:
                pass  # No NVIDIA GPU here. The report then says "not measured".

    def start(self) -> None:
        """Starts the checks."""
        self._thread.start()

    def stop(self) -> None:
        """Ends the checks and waits for a running one."""
        self._stop.set()
        self._thread.join(timeout=120)


def read_gateway_up_share(env: dict[str, str], started: float, ended: float) -> Optional[float]:
    """
    Returns how much of the time Prometheus could reach the gateway, 1.0 = always.

    Grafana shows the same data. Returns None if Prometheus has none.
    """
    port = env.get("PROMETHEUS_HOST_PORT") or "9090"
    window = max(15, round(ended - started))
    try:
        response = httpx.get(
            f"http://127.0.0.1:{port}/api/v1/query", timeout=30.0,
            params={"query": f'avg_over_time(up{{job="gateway"}}[{window}s])', "time": str(ended)},
        )
        response.raise_for_status()
        return float(response.json()["data"]["result"][0]["value"][1])
    except (httpx.HTTPError, KeyError, IndexError, ValueError):
        return None


def read_breaker_trips(gateway_in_docker: bool, started: float) -> list[dict[str, Any]]:
    """
    Returns every time a circuit breaker opened since `started`.

    The gateway writes this into actions_taken.jsonl, in its container or, for our own runtime,
    in this folder.
    """
    if gateway_in_docker:
        # Without the file nothing ever happened, and "cat" is allowed to find none.
        command = ["docker", "compose", "exec", "-T", "gateway", "sh", "-c",
                   "test ! -f actions_taken.jsonl || cat actions_taken.jsonl"]
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60)
        if done.returncode != 0:
            raise BenchmarkError(f"Cannot read the gateway's actions: {done.stderr.strip()}")
        text = done.stdout
    else:
        path = REPO_ROOT / "actions_taken.jsonl"
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
    actions = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [
        action for action in actions
        if action["action"] == "force_circuit_breaker_open" and action["timestamp"] >= started
    ]


# ---------------------------------------------------------------------------
# The gateway
# ---------------------------------------------------------------------------

def send_warm_up(gateway_url: str, engine: str, api_key: str) -> None:
    """
    Sends three requests that are not measured, because the first ones after a start are slower.

    They belong to the tenant "benchmark", whose answers are never cached.
    Raises BenchmarkError if one fails, because then the whole session would.
    """
    for _ in range(3):
        try:
            response = httpx.post(
                f"{gateway_url}/v1/chat/completions", headers={"X-API-Key": api_key}, timeout=300.0,
                json={"model": "benchmark", "engine": engine, "max_tokens": 50,
                      "messages": [{"role": "user", "content": "What is a load test?"}]},
            )
        except httpx.HTTPError as exc:
            raise BenchmarkError(f"The gateway does not answer: {exc!r}") from exc
        if response.status_code != 200 or "[Engine error:" in response.text:
            raise BenchmarkError(f"The warm-up failed: {response.status_code} {response.text[-300:]}")


@contextmanager
def fresh_gateway(session: bench.Session, configuration: Configuration) -> Iterator[str]:
    """
    Gives a just started gateway with an empty cache, and the address under which containers see it.

    Our own runtime is part of its own gateway process, which is started and stopped here. The model
    is loaded again each time. All other engines use the gateway of the stack, which is restarted.
    """
    api_key = bench.get_api_key(session, "LANDAUER_BENCH_API_KEY")
    if configuration.engine == "custom_runtime":
        bench.check_is_down(["http://127.0.0.1:8090"])
        command = [sys.executable, "scripts/serve_custom_runtime.py"]
        with bench.background_server("custom_runtime", command, "http://127.0.0.1:8090/health"):
            send_warm_up("http://127.0.0.1:8090", configuration.engine, api_key)
            yield configuration.gateway_url
        return
    done = subprocess.run(["docker", "compose", "restart", "gateway"], capture_output=True, text=True, timeout=300)
    if done.returncode != 0:
        raise BenchmarkError(f"Cannot restart the gateway: {done.stderr.strip()[-500:]}")
    port = session.env.get("GATEWAY_HOST_PORT") or "8080"
    wait_until_healthy()
    send_warm_up(f"http://127.0.0.1:{port}", configuration.engine, api_key)
    yield configuration.gateway_url


def wait_until_healthy() -> None:
    """Waits up to 5 minutes until Docker calls all our services healthy."""
    deadline = time.monotonic() + 300
    while problems := find_service_problems():
        if time.monotonic() > deadline:
            raise BenchmarkError(f"The stack is not healthy: {problems}. Run: docker compose up -d --wait")
        time.sleep(3.0)


# ---------------------------------------------------------------------------
# The two tools
# ---------------------------------------------------------------------------

def run_locust(
    session: bench.Session, configuration: Configuration, gateway_url: str,
    stages: list[tuple[int, int]], label: str,
) -> list[Path]:
    """Runs the Compose service once and returns its CSV files."""
    environment = {
        **os.environ,
        "LOCUST_HOST": gateway_url, "LOCUST_ENGINE": configuration.engine, "RUN_LABEL": label,
        "LOAD_STAGES": ",".join(f"{users}:{seconds}" for users, seconds in stages),
        "LANDAUER_LOCUST_API_KEY": bench.get_api_key(session, "LANDAUER_LOCUST_API_KEY"),
    }
    LOCUST_DIR.mkdir(exist_ok=True)
    before = set(LOCUST_DIR.iterdir())
    command = ["docker", "compose", "--profile", "load", "run", "--rm", "--no-deps", "-T", "locust"]
    run_tool(command, environment, stages)
    files = sorted(set(LOCUST_DIR.iterdir()) - before)
    if not any(path.name.endswith("_stats.csv") for path in files):
        raise BenchmarkError("Locust wrote no results.")
    return files


def run_orchestrator(
    session: bench.Session, configuration: Configuration, gateway_url: str,
    stages: list[tuple[int, int]], folder: Path,
) -> dict[int, Path]:
    """
    Runs orchestrator.py in a container and stores its records, packed, in the session's folder.

    It runs in Docker like Locust. From Windows, every request would also go through Docker's port
    forwarding, and we would compare two network paths instead of two tools.
    """
    plan = [(users, seconds, str(uuid.uuid4())) for users, seconds in stages]
    conversations = json.loads((REPO_ROOT / "test_dataset.json").read_text(encoding="utf-8"))
    environment = {
        **os.environ,
        "LANDAUER_API_KEY": bench.get_api_key(session, "LANDAUER_BENCH_CACHE_API_KEY"),
        "LANDAUER_GATEWAY_URL": f"{gateway_url}/v1/chat/completions",
    }
    files = {}
    with tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as work_dir:
        code, output = Path(work_dir) / "code", Path(work_dir) / "output"
        code.mkdir()
        output.mkdir()
        output.chmod(0o777)  # The container has another user. Only matters on Linux.
        shutil.copy(REPO_ROOT / "orchestrator.py", code)
        pool = make_prompt_pool(conversations, read_warm_ids())
        (code / "prompts.json").write_text(json.dumps(pool), encoding="utf-8")
        bench.remove_container(ORCHESTRATOR_CONTAINER)  # left over if an earlier run was stopped
        command = [
            "docker", "run", "--rm", "--name", ORCHESTRATOR_CONTAINER,
            "--network", session.config.client.network, *bench.memory_arguments(TOOL_MEMORY_GB, swap_gb=0),
            "--add-host", "host.docker.internal:host-gateway",
            "-e", "LANDAUER_API_KEY", "-e", "LANDAUER_GATEWAY_URL",
            "-v", f"{code.resolve()}:/code:ro", "-v", f"{output.resolve()}:/output", "-w", "/output",
            "--entrypoint", "python", ORCHESTRATOR_IMAGE, "-c", ORCHESTRATOR_PROGRAM,
            configuration.engine, configuration.quantization, json.dumps(plan),
        ]
        run_tool(command, environment, stages)
        for users, _, run_id in plan:
            packed = folder / f"orchestrator_{users}.jsonl.gz"
            # Without name and time inside, the same content always gives the same file.
            packed.write_bytes(gzip.compress((output / f"telemetry_{run_id}.jsonl").read_bytes(), mtime=0))
            files[users] = packed
    return files


def run_tool(command: list[str], environment: dict[str, str], stages: list[tuple[int, int]]) -> None:
    """
    Runs one tool until it ends. Raises BenchmarkError with its last lines if it fails or hangs.

    Every stage may take 3 minutes longer than planned, because open requests may finish.
    """
    limit = sum(seconds + 180 for _, seconds in stages) + 120
    try:
        done = subprocess.run(
            command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", timeout=limit,
        )
    except subprocess.TimeoutExpired as exc:
        raise BenchmarkError(f"{command[:3]} did not end within {limit} s") from exc
    if done.returncode != 0:
        raise BenchmarkError(f"The tool failed (exit code {done.returncode}):\n{done.stdout[-2000:]}")


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def measure_session(
    session: bench.Session, name: str, configuration: Configuration, label: str,
    stages: list[tuple[int, int]], locust_first: bool,
) -> None:
    """Runs both tools once and stores everything in one folder."""
    folder = session.results_dir / name / label
    if is_finished(folder):
        return
    if folder.exists():
        shutil.rmtree(folder)  # Leftovers of a session that was stopped: it has no manifest.
    folder.mkdir(parents=True)
    bench.wait_for_idle_gpu(session)
    print(f"{name}, {label}: started {datetime.now():%H:%M}", flush=True)

    started = time.time()
    uses_docker = configuration.engine != "custom_runtime"
    trips: list[dict[str, Any]] = []
    csv_files: list[Path] = []
    our_files: dict[int, Path] = {}
    watches: list[HealthWatch] = []
    measured_seconds = 0.0
    up_shares = []
    for tool in ("locust", "orchestrator") if locust_first else ("orchestrator", "locust"):
        with fresh_gateway(session, configuration) as gateway_url:
            tool_started = time.time()
            # The watch pauses while the gateway restarts, because "not healthy" is normal then.
            watch = HealthWatch()
            watches.append(watch)
            watch.start()
            try:
                if tool == "locust":
                    csv_files = run_locust(session, configuration, gateway_url, stages, f"{name}_{label}")
                else:
                    our_files = run_orchestrator(session, configuration, gateway_url, stages, folder)
            finally:
                watch.stop()
            tool_ended = time.time()
            trips += read_breaker_trips(uses_docker, tool_started)
            if uses_docker:
                up_shares.append(read_gateway_up_share(session.env, tool_started, tool_ended))
        measured_seconds += tool_ended - tool_started

    gpu_loads = [load for watch in watches for load in watch.gpu_loads]
    known_shares = [share for share in up_shares if share is not None]
    bench.write_json(folder / "health.json", {
        "checks": sum(watch.checks for watch in watches),
        "problems": [problem for watch in watches for problem in watch.problems],
        "breaker_trips": trips,
        "gateway_up_share": min(known_shares) if known_shares else None,
        "gpu_mean": sum(gpu_loads) / len(gpu_loads) if gpu_loads else None,
        "gpu_max": max(gpu_loads, default=None),
    })
    write_manifest(folder, name, configuration, label, stages, locust_first, csv_files, our_files,
                   started, measured_seconds)
    print(f"{name}, {label}: finished {datetime.now():%H:%M}", flush=True)


def write_manifest(
    folder: Path, name: str, configuration: Configuration, label: str, stages: list[tuple[int, int]],
    locust_first: bool, csv_files: list[Path], our_files: dict[int, Path], started: float, seconds: float,
) -> None:
    """Writes manifest.json, which marks the session as finished."""
    def shown(path: Path) -> str:
        return path.relative_to(REPO_ROOT).as_posix()

    git_commit, git_dirty = manifests.get_git_info()
    gpu_name, gpu_driver, cuda_version, gpu_error = manifests.get_gpu_info()
    outputs = [*csv_files, *our_files.values(), folder / "health.json"]
    manifest = manifests.build_manifest(
        run_id=str(uuid.uuid4()), started_at=datetime.fromtimestamp(started, timezone.utc).isoformat(),
        finished_at=datetime.now(timezone.utc).isoformat(),
        engine=configuration.engine, quantization=configuration.quantization,
        concurrency=max(users for users, _ in stages), duration_seconds=round(seconds),
        injected_failure=None, git_commit=git_commit, git_dirty=git_dirty, gpu_name=gpu_name,
        gpu_driver=gpu_driver, cuda_version=cuda_version, gpu_info_error=gpu_error,
        output_files={shown(path): model_manifest.sha256_of_file(path) for path in outputs},
        config_files=[*manifests.DEFAULT_CONFIG_FILES, "locustfile.py", "orchestrator.py",
                      "test_dataset.json", "docker-compose.yml"],
    )
    manifest["load_crosscheck"] = {
        "configuration": name, "label": label, "stages": stages, "locust_first": locust_first,
        "locust_stats": next(shown(p) for p in csv_files if p.name.endswith("_stats.csv")),
        "orchestrator_files": {str(users): shown(path) for users, path in our_files.items()},
        "other_containers": bench.read_other_containers(),
    }
    bench.write_json(folder / "manifest.json", manifest)


def list_sessions(name: str) -> list[tuple[str, list[tuple[int, int]], bool]]:
    """
    Returns (label, stages, Locust first?) for one engine.

    The tools take turns at going first in the repeated sessions. If the laptop gets slower as it
    heats up, that does not look like a difference between the tools.
    """
    sessions = []
    if name == TOLERANCE_CONFIGURATION:
        sessions = [
            (f"tolerance_{number}", ONE_USER, number % 2 == 1)
            for number in range(1, TOLERANCE_REPETITIONS + 1)
        ]
    return [*sessions, ("ramp", RAMP, True)]


def with_room_for_all_prompts(configuration: Configuration) -> Configuration:
    """Returns a copy whose vLLM accepts the two longest questions (see VLLM_ROOM_TOKENS)."""
    arguments = list(configuration.server_args)
    if arguments:
        arguments[arguments.index("--max-model-len") + 1] = str(VLLM_ROOM_TOKENS)
    return configuration.model_copy(update={"server_args": arguments})


def command_run(session: bench.Session, name: str) -> None:
    """Runs all sessions of one engine that are not finished, and starts and stops the engine."""
    sessions = list_sessions(name)
    if all(is_finished(session.results_dir / name / label) for label, _, _ in sessions):
        print(f"{name}: all sessions are finished.")
        return
    configuration = with_room_for_all_prompts(session.config.configurations[name])
    bench.check_code_is_committed(session)
    bench.stop_engine()  # One of ours that was left over would look like a foreign engine below.
    bench.check_is_down(configuration.must_be_down)
    bench.build_client_image(session)  # Only used to read Docker's free memory.
    bench.check_free_memory(session, configuration, TOOL_MEMORY_GB)
    wait_until_healthy()
    with running_engine(session, name, configuration):
        for label, stages, locust_first in sessions:
            measure_session(session, name, configuration, label, stages, locust_first)


@contextmanager
def running_engine(session: bench.Session, name: str, configuration: Configuration) -> Iterator[None]:
    """Starts the engine, checks its model files, and stops it at the end."""
    if configuration.server_args:
        try:
            bench.download_model(session, configuration.direct_model)
            bench.start_engine(session, configuration)
            yield
        finally:
            bench.stop_engine()
    elif name == "ollama_q4":
        bench.check_is_down(["http://127.0.0.1:11434"])
        with bench.background_server("ollama_q4", ["ollama", "serve"], "http://127.0.0.1:11434"):
            manifests.verify_engine_model(configuration.engine)
            yield
    else:
        manifests.verify_engine_model(configuration.engine)
        yield  # Our own runtime is started together with its gateway, in fresh_gateway().


def command_all(session: bench.Session) -> None:
    """Measures every engine. A problem with one does not stop the others."""
    bench.keep_computer_awake()
    problems = []
    for name in ORDER:
        print(f"=== {name} ===", flush=True)
        try:
            command_run(session, name)
        except Exception as exc:  # Whatever went wrong here, the other engines can still be measured.
            problems.append(f"{name}: {type(exc).__name__}: {exc}")
            print(f"{name} stopped: {exc}", flush=True)
            bench.check_docker_answers()
    extract_gateway_view.extract(extract_gateway_view.EVENTS_PATH)
    command_status(session)
    if problems:
        raise BenchmarkError("Not everything was measured:\n" + "\n".join(problems))


def command_rehearse(session: bench.Session, engine: str) -> None:
    """
    Runs one very short session and checks that both tools got answers with one user.

    Everything is real except the length, so mistakes with Docker, keys and files show up here and
    not on the laptop at night. Raises BenchmarkError if a tool got no answer.
    """
    session.rehearsal = True
    session.results_dir = REPO_ROOT / "runs" / "crosscheck_rehearsal"
    configuration = session.config.configurations["ollama_q4"].model_copy(update={"engine": engine})
    folder = session.results_dir / engine / "rehearsal"
    shutil.rmtree(folder, ignore_errors=True)
    wait_until_healthy()
    measure_session(session, engine, configuration, "rehearsal", [(1, 15), (2, 10)], locust_first=True)

    result = compare.load_sessions(folder)[0]
    for path in LOCUST_DIR.glob(f"*_{engine}_rehearsal*"):
        path.unlink()
    print(f"Locust: {result.locust}\nOrchestrator: {result.orchestrator}\nServices: {result.health}")
    for tool, levels in (("Locust", result.locust), ("The orchestrator", result.orchestrator)):
        if 1 not in levels or levels[1].answered == 0:
            raise BenchmarkError(f"{tool} got no answer.")
    if result.health["gateway_up_share"] is None:
        raise BenchmarkError("Prometheus has no data about the gateway.")


def command_status(session: bench.Session) -> None:
    """Prints how many sessions of each engine are finished."""
    for name in ORDER:
        labels = [label for label, _, _ in list_sessions(name)]
        finished = sum(is_finished(session.results_dir / name / label) for label in labels)
        print(f"{name}: {finished} of {len(labels)} sessions finished")


def main() -> int:
    """Reads the command line and runs one command."""
    parser = argparse.ArgumentParser(description="Cross-check Locust and orchestrator.py.")
    parser.add_argument("command", choices=["all", "run", "status", "rehearse"])
    parser.add_argument("configuration", nargs="?", help="Name for run, engine ID for rehearse.")
    args = parser.parse_args()
    if args.command == "run" and args.configuration not in ORDER:
        parser.error(f"run needs one of: {', '.join(ORDER)}")
    if args.command == "rehearse" and args.configuration is None:
        parser.error("rehearse needs the ID of a running engine, for example llamacpp_local")

    os.chdir(REPO_ROOT)
    session = bench.Session(
        config=load_benchmark_config(), slo=load_slo(), results_dir=compare.RESULTS_DIR,
        env={**read_env_keys(REPO_ROOT / ".env"), **os.environ},
    )
    try:
        if args.command == "all":
            command_all(session)
        elif args.command == "run":
            command_run(session, args.configuration)
        elif args.command == "rehearse":
            command_rehearse(session, args.configuration)
        else:
            command_status(session)
    except BenchmarkError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
