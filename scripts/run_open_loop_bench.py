"""
scripts/run_open_loop_bench.py
==============================
Runs the open-loop benchmark: requests arrive at a fixed average rate, at random moments, whether
or not earlier ones are finished. The requests are sent by `vllm bench serve`, a standard tool.

What `run <configuration>` does:
1. Checks that only the wanted engine is running, that its model files are the registered ones and
   that all code is committed.
2. Measures the capacity once and writes plan.json with the rates to test.
3. For every repetition and rate: one run straight to the engine and one through the gateway.
4. Saves each run in its own folder under bench_results/:
     requests.jsonl    one line per request, the raw data for every number
     power_draw.log    GPU power, one reading per second
     result.json       the summary of this run
     manifest.json     code version, settings, GPU and file hashes. Written last.

It can be stopped at any time. Started again, it skips every run that has a manifest.

Usage:
    python scripts/run_open_loop_bench.py run vllm_awq
    python scripts/run_open_loop_bench.py all            everything, for hours without a person
    python scripts/run_open_loop_bench.py cache          the scenario that measures the cache
    python scripts/run_open_loop_bench.py status         what is done and what is left
    python scripts/run_open_loop_bench.py store          copy finished runs into Postgres

Settings: config/benchmark.yaml (method) and config/slo.yaml (latency limits).
Next file to read: open_loop_results.py, which calculates the numbers.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Optional
from urllib.parse import quote
import uuid

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench_config import (  # noqa: E402  (the import needs the line above)
    CACHE_PROMPT_FILE,
    DEFAULT_BENCHMARK_PATH,
    PROMPT_FILE,
    BenchmarkConfig,
    Configuration,
    Plan,
    cache_run_folder,
    is_finished,
    load_benchmark_config,
    load_plan,
    make_plan,
    plan_file,
    read_env_keys,
    read_prompt_ids,
    run_folder,
)
import model_manifest  # noqa: E402
from open_loop_results import RequestRecord, read_tool_result, summarize_run  # noqa: E402
from pricing import POWER_LOG_HEADER, POWER_LOG_NOT_MEASURED, read_power_samples  # noqa: E402
import run_with_manifest as manifests  # noqa: E402
from slo import SloConfig, load_slo  # noqa: E402

# Lines that `vllm bench serve` 0.28.0 prints right before the first measured request and right
# after the last answer. Power is recorded between them, so warm-up and start-up do not count.
# If a new tool version changes these texts, no power is recorded and the run stops with an error.
TOOL_STARTS_LINE = "Starting main benchmark run"
TOOL_ENDS_LINE = "Serving Benchmark Result"

# Prints the GPU power once per second until it is stopped.
POWER_COMMAND = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv", "-l", "1"]

ENGINE_CONTAINER = "landauer_bench_engine"
CLIENT_CONTAINER = "landauer_bench_client"
# A single run takes a few minutes. After this long the tool or Docker is stuck.
TOOL_TIMEOUT_SECONDS = 3600.0
ENGINE_START_SECONDS = 1200

# Downloading a model, 1 to 2 GB, possibly over a phone hotspot. A new attempt continues where the
# last one stopped. 20 attempts with 60 s between them survive a longer loss of the connection.
DOWNLOAD_ATTEMPTS = 20
DOWNLOAD_PAUSE_SECONDS = 60.0
DOWNLOAD_TIMEOUT_SECONDS = 3600.0
# Runs inside the container with: model name, revision, names of the files that must be there.
# Without internet, snapshot_download returns the files it already has, even if some are missing.
DOWNLOAD_PROGRAM = """
import os, sys
from huggingface_hub import snapshot_download
repo, revision, *needed_files = sys.argv[1:]
folder = snapshot_download(repo, revision=revision)
missing = [name for name in needed_files if not os.path.exists(os.path.join(folder, name))]
sys.exit(f"missing files: {missing}" if missing else 0)
"""


RETRY_PAUSE_SECONDS = 30.0

# Output of the servers that "all" starts. The folder is ignored by git.
SERVER_LOG_DIR = REPO_ROOT / "runs" / "server_logs"


class BenchmarkError(RuntimeError):
    """A problem that makes a result wrong or impossible. The message says what to do."""


class DockerDownError(BenchmarkError):
    """Docker itself does not answer, so no engine can be measured any more."""


@dataclass
class Session:
    """Everything that stays the same during one call of this program."""

    config: BenchmarkConfig
    slo: SloConfig
    results_dir: Path
    env: dict[str, str]
    # Path of an installed `vllm` program to use instead of the container.
    local_client: Optional[str] = None
    # Try the program without a GPU and real models. Its results are marked and never published.
    rehearsal: bool = False


@dataclass
class RunSpec:
    """One run: what to send where, and how to name it in the results."""

    folder: Path
    scenario: str  # "engine", "cache_off" or "cache_on"
    configuration_name: str
    configuration: Configuration
    path: str  # "direct" or "gateway"
    rate: float  # requests per second. Infinity means all at once.
    repetition: int
    seed: int
    prompt_file: Path
    prompt_count: int
    api_key: str = ""


# ---------------------------------------------------------------------------
# Checks before a measurement
# ---------------------------------------------------------------------------

def check_is_down(urls: list[str]) -> None:
    """Raises BenchmarkError if any address answers (see must_be_down in config/benchmark.yaml)."""
    for url in urls:
        try:
            httpx.get(url, timeout=3.0)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            continue  # Nothing listens there, as wanted.
        except httpx.HTTPError:
            pass  # Something accepted the connection but did not answer well. It is running.
        raise BenchmarkError(
            f'Something is running at {url}. Stop it, then start this again. '
            "\"docker ps\" shows if it is a container, also one of another project."
        )


def read_gpu_load() -> float:
    """Returns the current GPU load in percent. Raises BenchmarkError if it cannot be read."""
    command = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    try:
        output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
        return float(output.strip().splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError) as exc:
        raise BenchmarkError(f"Cannot read the GPU load with nvidia-smi: {exc}") from exc


def is_on_battery() -> bool:
    """Returns True if this is a Windows laptop without its charger. Unknown counts as False."""
    if sys.platform != "win32":
        return False
    import ctypes

    # Windows fills 12 bytes. The first one is 0 on battery, 1 with charger and 255 if unknown.
    status = ctypes.create_string_buffer(12)
    has_answer = ctypes.windll.kernel32.GetSystemPowerStatus(status)
    return bool(has_answer) and status.raw[0] == 0


def wait_for_idle_gpu(session: Session) -> None:
    """
    Waits until the charger is in and the GPU load was low for 3 readings in a row, one second apart.

    On battery the GPU gets much less power, so every number would describe the battery mode.

    A single low reading is not enough: a game or the previous run can pause for a moment.
    Raises BenchmarkError if this does not happen in time.
    """
    if session.rehearsal:
        return
    method = session.config.methodology
    deadline = time.monotonic() + method.idle_wait_seconds
    calm_readings = 0
    while calm_readings < 3:
        load = read_gpu_load()
        on_battery = is_on_battery()
        is_calm = load <= method.idle_gpu_percent and not on_battery
        calm_readings = calm_readings + 1 if is_calm else 0
        if time.monotonic() > deadline:
            if on_battery:
                raise BenchmarkError("The laptop runs on battery. Plug in the charger.")
            raise BenchmarkError(
                f"The GPU is still busy ({load:.0f}%). Close games, browsers with video and other "
                "AI programs, then start this again."
            )
        time.sleep(1.0)


def read_other_containers() -> Optional[dict[str, float]]:
    """
    Returns how busy the Docker containers of other projects are, or None if Docker cannot tell.

    They share processor and memory with us and can slow a run down. Stopping them is not always
    possible, so every manifest stores this and the report says it.

    Example: {"containers": 6, "cpu_percent": 35.0}. 100% is one processor core.
    """
    command = ["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.CPUPerc}}"]
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True).stdout
        loads = [
            float(line.split()[1].rstrip("%"))
            for line in output.splitlines() if not line.startswith("landauer")
        ]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return {"containers": len(loads), "cpu_percent": round(sum(loads), 1)}


def check_docker_answers() -> None:
    """Raises DockerDownError if Docker does not answer within a minute."""
    try:
        done = subprocess.run(["docker", "info"], capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DockerDownError(f"Docker does not answer: {exc}") from exc
    if done.returncode != 0:
        raise DockerDownError("Docker does not answer. Restart Docker Desktop.")


def check_free_memory(
    session: Session, configuration: Configuration, client_gb: Optional[float] = None
) -> None:
    """
    Raises BenchmarkError if Docker does not have enough free memory for our containers.

    All projects share Docker's memory. If we fill it, their containers stop working too. The
    number comes from inside a container, because only there Docker's own memory is visible.

    client_gb is what the load generator needs, if it is not the usual one from benchmark.yaml.

    Example: vLLM needs 3.5 GB and the load generator 1.5 GB. With 4.2 GB free this stops here.
    """
    if session.local_client is not None:
        return
    client = session.config.client
    needed_gb = client.client_memory_gb if client_gb is None else client_gb
    if configuration.server_args:
        needed_gb += client.engine_memory_gb
    command = ["docker", "run", "--rm", "--entrypoint", "cat", client.image, "/proc/meminfo"]
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=120, check=True).stdout
        line = next(line for line in output.splitlines() if line.startswith("MemAvailable:"))
        free_gb = int(line.split()[1]) / 1024 / 1024  # the file counts in kB
    except (OSError, subprocess.SubprocessError, StopIteration, ValueError) as exc:
        raise BenchmarkError(f"Cannot read Docker's free memory: {exc}") from exc
    print(f"Docker has {free_gb:.1f} GB free, {needed_gb:.1f} GB are needed.", flush=True)
    if free_gb < needed_gb:
        raise BenchmarkError(
            f"Not enough memory: Docker has {free_gb:.1f} GB free, {needed_gb:.1f} GB are needed. "
            "Pause other containers, or raise the memory in %USERPROFILE%\\.wslconfig."
        )


def memory_arguments(memory_gb: float, swap_gb: float) -> list[str]:
    """
    Returns the Docker options that cap the memory of one container.

    Docker counts "--memory-swap" as memory and swap together. Example: 3.5 GB memory and 2 GB swap
    are "--memory 3584m --memory-swap 5632m". A container that needs more is stopped.
    """
    memory_mb = round(memory_gb * 1024)
    total_mb = memory_mb + round(swap_gb * 1024)
    return ["--memory", f"{memory_mb}m", "--memory-swap", f"{total_mb}m"]


def check_code_is_committed(session: Session) -> None:
    """The manifest names a commit. With uncommitted changes that commit is not what really ran."""
    _, has_changes = manifests.get_git_info()
    if has_changes and not session.rehearsal:
        raise BenchmarkError("There are uncommitted changes. Commit them first (git status).")


# ---------------------------------------------------------------------------
# The containers that this program starts itself
# ---------------------------------------------------------------------------

def build_client_image(session: Session) -> None:
    """
    Builds the image of the load generator. After the first time this takes about a second.

    The Dockerfile is passed through stdin ("-"), so Docker does not copy the whole project first.
    """
    if session.local_client is not None:
        return
    done = subprocess.run(
        ["docker", "build", "-t", session.config.client.image, "-"],
        input=Path("Dockerfile.bench-client").read_text(encoding="utf-8"),
        capture_output=True, text=True, encoding="utf-8",
    )
    if done.returncode != 0:
        raise BenchmarkError(f"Could not build the client image:\n{done.stderr[-2000:]}")


def download_model(session: Session, model_id: str) -> None:
    """
    Makes sure that the model is in the Docker volume, and downloads what is missing.

    Every second attempt asks a public name server (1.1.1.1) for the address of the download site.
    On 2026-12-28 Docker's own one did not work, although the laptop was online.
    Raises BenchmarkError with the last message if all attempts fail.
    """
    client = session.config.client
    entry = model_manifest.load_manifest("models/manifest.yaml")["models"][model_id]
    message = ""
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        name_server = ["--dns", "1.1.1.1"] if attempt % 2 == 0 else []
        command = [
            "docker", "run", "--rm", "--name", CLIENT_CONTAINER, *name_server,
            *memory_arguments(client.client_memory_gb, swap_gb=0),
            "-v", f"{client.model_volume}:/root/.cache/huggingface",
            "--entrypoint", "python3", client.engine_image, "-c", DOWNLOAD_PROGRAM,
            entry["repo"], entry["revision"], *entry["files"],
        ]
        remove_container(CLIENT_CONTAINER)
        try:
            done = subprocess.run(
                command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=DOWNLOAD_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            message = "it took longer than an hour"
        else:
            if done.returncode == 0:
                return
            message = (done.stderr.strip().splitlines() or ["no message"])[-1]
        check_docker_answers()
        print(f"Download attempt {attempt} of {DOWNLOAD_ATTEMPTS} failed: {message}", flush=True)
        if attempt < DOWNLOAD_ATTEMPTS:
            time.sleep(DOWNLOAD_PAUSE_SECONDS)
    raise BenchmarkError(f"Could not download {model_id}: {message}")


def start_engine(session: Session, configuration: Configuration) -> None:
    """
    Starts the vLLM container, waits until it answers and checks its model files.

    HF_HUB_OFFLINE=1 makes vLLM use the files from download_model() without asking the internet.
    vLLM then names the model after its folder, so the normal name must be given explicitly.
    Otherwise the gateway's requests would get the answer 404.

    Raises BenchmarkError with the last lines of its log if it stops or does not get ready.
    """
    client = session.config.client
    stop_engine()
    command = [
        "docker", "run", "-d", "--name", ENGINE_CONTAINER, "--gpus", "all", "-p", f"{client.engine_port}:8000",
        *memory_arguments(client.engine_memory_gb, client.engine_swap_gb),
        "-e", "VLLM_WSL2_ENABLE_PIN_MEMORY=1", "-e", "HF_HUB_OFFLINE=1",
        "-v", f"{client.model_volume}:/root/.cache/huggingface",
        client.engine_image, *configuration.server_args,
        "--served-model-name", configuration.direct_model,
    ]
    started = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if started.returncode != 0:
        raise BenchmarkError(f"Docker could not start vLLM: {started.stderr.strip()}")
    print("Starting vLLM.", flush=True)

    deadline = time.monotonic() + ENGINE_START_SECONDS
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{client.engine_port}/v1/models", timeout=3.0).status_code == 200:
                verify_container_files(configuration.direct_model)
                return
        except httpx.HTTPError:
            pass  # Not ready yet.
        state = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", ENGINE_CONTAINER],
            capture_output=True, text=True,
        )
        if state.stdout.strip() != "true":
            break
        time.sleep(3.0)
    log = subprocess.run(
        ["docker", "logs", "--tail", "30", ENGINE_CONTAINER], capture_output=True, text=True
    )
    out_of_memory = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.OOMKilled}}", ENGINE_CONTAINER],
        capture_output=True, text=True,
    ).stdout.strip() == "true"
    reason = "It needed more than engine_memory_gb. " if out_of_memory else ""
    raise BenchmarkError(f"vLLM did not start. {reason}End of its log:\n{log.stdout}{log.stderr}")


def stop_engine() -> None:
    """Removes our vLLM container. Does nothing if there is none."""
    remove_container(ENGINE_CONTAINER)


def remove_container(name: str) -> None:
    """Removes one of our containers by name. If Docker is stuck, it gives up after a minute."""
    try:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        print(f"Docker did not remove {name} within a minute.", flush=True)


def verify_container_files(model_id: str) -> None:
    """
    Compares the model files that vLLM loaded with the SHA-256 hashes in models/manifest.yaml.

    The files live in a Docker volume, so the hashes are calculated inside the container.
    """
    entry = model_manifest.load_manifest("models/manifest.yaml")["models"][model_id]
    snapshot = (
        f"/root/.cache/huggingface/hub/models--{entry['repo'].replace('/', '--')}"
        f"/snapshots/{entry['revision']}"
    )
    for name, expected_hash in entry["files"].items():
        command = ["docker", "exec", ENGINE_CONTAINER, "sha256sum", f"{snapshot}/{name}"]
        done = subprocess.run(command, capture_output=True, text=True)
        actual_hash = done.stdout.split(" ")[0]
        if actual_hash != expected_hash:
            raise BenchmarkError(
                f"{model_id}: '{name}' is not the registered file. "
                f"Expected {expected_hash}, got '{actual_hash}' {done.stderr.strip()}"
            )


# ---------------------------------------------------------------------------
# One run of the benchmark tool
# ---------------------------------------------------------------------------

def tool_arguments(session: Session, spec: RunSpec, run_id: str) -> list[str]:
    """
    Returns the arguments for `vllm bench serve`, without the input and output paths.

    Three of them are easy to get wrong:
    - --skip-chat-template: the engine adds the chat format itself. Without this option the tool
      adds it as well, and every prompt would contain it twice.
    - --disable-shuffle: keeps the file order, which is how results find their prompt ID.
    - tpot: the tool's name for the average time per token, our ITL.
    - --extra-body: the tool limits the answer with "max_completion_tokens". Older Ollama versions
      only know the older name "max_tokens" and would write without a limit, so both are sent.
    """
    method = session.config.methodology
    limits = session.slo.tiers["premium"]
    uses_gateway = spec.path == "gateway"
    configuration = spec.configuration
    return [
        "bench", "serve", "--backend", "openai-chat",
        "--base-url", configuration.gateway_url if uses_gateway else configuration.direct_url,
        "--endpoint", "/v1/chat/completions",
        "--model", session.config.client.tokenizer,
        # The gateway reads the engine ID from the model name (choose_engine in gateway.py).
        "--served-model-name", configuration.engine if uses_gateway else configuration.direct_model,
        "--header", f"X-Run-Id={run_id}",
        "--dataset-name", "custom", "--skip-chat-template", "--disable-shuffle",
        "--num-prompts", str(spec.prompt_count),
        "--custom-output-len", str(method.output_tokens),
        "--temperature", "0", "--extra-body", json.dumps({"max_tokens": method.output_tokens}),
        "--request-rate", str(spec.rate), "--burstiness", "1.0", "--seed", str(spec.seed),
        "--num-warmups", str(method.warmup_requests),
        "--goodput", f"ttft:{limits.ttft_ms:g}", f"tpot:{limits.itl_ms:g}",
        "--ready-check-timeout-sec", "120", "--disable-tqdm",
        "--save-result", "--save-detailed", "--result-filename", "raw.json",
    ]


def client_command(session: Session, spec: RunSpec, run_id: str, output_dir: Path) -> list[str]:
    """
    Returns the full command that runs the tool, in its container or with an installed `vllm`.

    The API key is passed as an environment variable. In the command itself, every program on this
    computer could read it from the process list.
    """
    arguments = tool_arguments(session, spec, run_id)
    if session.local_client is not None:
        paths = ["--dataset-path", str(spec.prompt_file), "--result-dir", str(output_dir)]
        return [session.local_client, *arguments, *paths]
    client = session.config.client
    return [
        "docker", "run", "--rm", "--name", CLIENT_CONTAINER, "--network", client.network,
        *memory_arguments(client.client_memory_gb, swap_gb=0),
        "--add-host", "host.docker.internal:host-gateway",
        "-e", "OPENAI_API_KEY", "-e", "PYTHONUNBUFFERED=1",
        "-v", f"{client.model_volume}:/root/.cache/huggingface",
        "-v", f"{spec.prompt_file.parent.resolve()}:/prompts:ro",
        "-v", f"{output_dir.resolve()}:/output",
        "--entrypoint", "vllm", client.image, *arguments,
        "--dataset-path", f"/prompts/{spec.prompt_file.name}", "--result-dir", "/output",
    ]


class PowerLog:
    """Records the GPU power once per second into a file, in the format pricing.py can read."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._process: Optional[subprocess.Popen[bytes]] = None

    def start(self) -> None:
        """Starts nvidia-smi in the background, or notes in the file that there is none."""
        with self.path.open("wb") as log_file:
            try:
                self._process = subprocess.Popen(
                    POWER_COMMAND, stdout=log_file, stderr=subprocess.DEVNULL
                )
            except FileNotFoundError:
                log_file.write(f"{POWER_LOG_HEADER}\n{POWER_LOG_NOT_MEASURED}\n".encode())

    def stop(self) -> None:
        """Stops nvidia-smi and removes a half-written last line. Does nothing if not running."""
        if self._process is None:
            return
        self._process.terminate()
        self._process.wait(timeout=10)
        self._process = None
        content = self.path.read_bytes()
        self.path.write_bytes(content[: content.rfind(b"\n") + 1])


def run_tool(session: Session, spec: RunSpec, run_id: str, power_log: PowerLog) -> dict[str, Any]:
    """
    Runs the tool once and returns its raw result.

    It reads what the tool prints while it runs, to start and stop the power log at the right
    moments. Raises BenchmarkError with the last lines if the tool fails or never ends.
    """
    environment = dict(os.environ)
    environment["PYTHONUNBUFFERED"] = "1"
    # Always set, so that a key for a real service on this computer is never sent to an engine.
    environment["OPENAI_API_KEY"] = spec.api_key

    with tempfile.TemporaryDirectory(dir=spec.folder, ignore_cleanup_errors=True) as output_dir:
        command = client_command(session, spec, run_id, Path(output_dir))
        last_lines: deque[str] = deque(maxlen=25)
        if session.local_client is None:
            remove_container(CLIENT_CONTAINER)  # left over if Docker crashed in an earlier run
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment,
            text=True, encoding="utf-8", errors="replace",
        )
        assert process.stdout is not None
        # Reading the output below waits for as long as the tool lives. The timer ends it if it hangs.
        watchdog = threading.Timer(TOOL_TIMEOUT_SECONDS, process.kill)
        watchdog.start()
        try:
            for line in process.stdout:
                last_lines.append(line)
                if TOOL_STARTS_LINE in line:
                    power_log.start()
                elif TOOL_ENDS_LINE in line:
                    power_log.stop()
            exit_code = process.wait()
        finally:
            watchdog.cancel()
            power_log.stop()
            if process.poll() is None:
                process.kill()
        result_file = Path(output_dir) / "raw.json"
        if exit_code != 0 or not result_file.is_file():
            raise BenchmarkError(
                f"The benchmark tool failed (exit code {exit_code}). Its last lines:\n"
                + "".join(last_lines)
            )
        return json.loads(result_file.read_text(encoding="utf-8"))


def write_json(path: Path, content: dict[str, Any]) -> None:
    """Writes readable JSON with the same line ends on Windows and Linux, so hashes are equal."""
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def write_manifest(
    session: Session, spec: RunSpec, run_id: str, started_at: str, duration_s: float,
    other_containers: Optional[dict[str, float]],
) -> None:
    """
    Writes manifest.json, which marks the run as finished.

    It is the manifest of run_with_manifest.py plus an "open_loop" part. "concurrency" is 0 there,
    because in an open loop nobody limits how many requests are open at the same time.
    """
    git_commit, git_dirty = manifests.get_git_info()
    gpu_name, gpu_driver, cuda_version, gpu_error = manifests.get_gpu_info()
    outputs = {}
    for name in ("requests.jsonl", "power_draw.log", "result.json"):
        file = spec.folder / name
        shown_path = file.relative_to(REPO_ROOT) if file.is_relative_to(REPO_ROOT) else file
        outputs[shown_path.as_posix()] = model_manifest.sha256_of_file(file)

    settings = [DEFAULT_BENCHMARK_PATH, spec.prompt_file]
    manifest = manifests.build_manifest(
        run_id=run_id, started_at=started_at, finished_at=datetime.now(timezone.utc).isoformat(),
        engine=spec.configuration.engine, quantization=spec.configuration.quantization,
        concurrency=0, duration_seconds=round(duration_s), injected_failure=None,
        git_commit=git_commit, git_dirty=git_dirty, gpu_name=gpu_name, gpu_driver=gpu_driver,
        cuda_version=cuda_version, gpu_info_error=gpu_error, output_files=outputs,
        config_files=[
            *manifests.DEFAULT_CONFIG_FILES,
            *(path.relative_to(REPO_ROOT).as_posix() for path in settings),
        ],
    )
    manifest["open_loop"] = {
        "scenario": spec.scenario, "configuration": spec.configuration_name, "path": spec.path,
        "request_rate": spec.rate, "arrivals": "poisson", "seed": spec.seed,
        "repetition": spec.repetition, "prompts": spec.prompt_count,
        "client": session.local_client or session.config.client.image,
        "rehearsal": session.rehearsal, "other_containers": other_containers,
    }
    write_json(spec.folder / "manifest.json", manifest)


def check_answer_length(records: list[RequestRecord], limit: int) -> None:
    """
    Raises BenchmarkError if an answer is clearly longer than the limit.

    An engine that ignores the limit does more work per request than the others, and the comparison
    would be unfair. 10% are allowed, because for the gateway path the tool counts the tokens from
    the finished text, which can give a slightly different number.
    """
    longest = max((record.output_tokens for record in records), default=0)
    if longest > limit * 1.1:
        raise BenchmarkError(f"An answer has {longest} tokens, but the limit is {limit}.")


def measure(session: Session, spec: RunSpec) -> dict[str, Any]:
    """Makes one complete run and saves its four files. Returns the content of result.json."""
    wait_for_idle_gpu(session)
    other_containers = None if session.rehearsal else read_other_containers()
    if spec.folder.exists():
        shutil.rmtree(spec.folder)  # Leftovers of a run that was interrupted: it has no manifest.
    spec.folder.mkdir(parents=True)

    run_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc).isoformat()
    power_log = PowerLog(spec.folder / "power_draw.log")
    raw = run_tool(session, spec, run_id, power_log)
    if not power_log.path.is_file():
        raise BenchmarkError(f"The tool never printed '{TOOL_STARTS_LINE}'. Was it updated?")

    records = read_tool_result(raw, read_prompt_ids(spec.prompt_file, spec.prompt_count))
    check_answer_length(records, session.config.methodology.output_tokens)
    lines = [json.dumps(record.to_dict(), separators=(",", ":")) for record in records]
    (spec.folder / "requests.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    power_samples = read_power_samples(power_log.path)
    if not power_samples and not session.rehearsal:
        raise BenchmarkError("No GPU power was recorded, so the energy of this run is unknown.")
    result = summarize_run(records, raw["duration"], power_samples, session.slo)
    result.update({
        "run_id": run_id, "scenario": spec.scenario, "configuration": spec.configuration_name,
        "path": spec.path, "request_rate": spec.rate, "repetition": spec.repetition,
        "seed": spec.seed, "slo_version": session.slo.version,
        # The tool's own goodput, as a second opinion. Ours also excludes hidden engine errors.
        "tool_goodput": raw["request_goodput"], "tool_failed": raw["failed"],
    })
    write_json(spec.folder / "result.json", result)
    write_manifest(session, spec, run_id, started_at, raw["duration"], other_containers)
    return result


# ---------------------------------------------------------------------------
# The commands
# ---------------------------------------------------------------------------

def get_api_key(session: Session, name: str) -> str:
    """Returns a benchmark key from .env. Raises BenchmarkError if it is missing."""
    key = session.env.get(name, "")
    if not key:
        raise BenchmarkError(f"{name} is missing. Run scripts/add_benchmark_tenants.py first.")
    return key


def find_plan(session: Session, name: str, configuration: Configuration) -> Plan:
    """
    Returns the stored plan, or measures the capacity and stores a new one.

    Capacity is what the engine finishes per second when all requests arrive at once, straight to
    the engine. The rates are fixed from then on, so both paths and all repetitions use the same.
    """
    plan = load_plan(session.results_dir, name)
    if plan is not None:
        return plan
    print(f"{name}: measuring the capacity ...", flush=True)
    spec = RunSpec(
        folder=session.results_dir / name / "capacity", scenario="capacity",
        configuration_name=name, configuration=configuration, path="direct", rate=math.inf,
        repetition=0, seed=0, prompt_file=PROMPT_FILE, prompt_count=configuration.capacity_prompts,
    )
    wait_for_idle_gpu(session)
    spec.folder.mkdir(parents=True, exist_ok=True)
    try:
        raw = run_tool(session, spec, "capacity", PowerLog(spec.folder / "power_draw.log"))
    finally:
        shutil.rmtree(spec.folder, ignore_errors=True)
    records = read_tool_result(raw, read_prompt_ids(PROMPT_FILE, spec.prompt_count))
    check_answer_length(records, session.config.methodology.output_tokens)
    errors = [record.error for record in records if record.error is not None]
    if errors:
        raise BenchmarkError(f"{len(errors)} requests failed in the capacity run, first: {errors[0]}")

    plan = make_plan(
        len(records) / raw["duration"], len(read_prompt_ids(PROMPT_FILE)), session.config.methodology
    )
    write_json(plan_file(session.results_dir, name), plan.model_dump())
    print(f"{name}: {plan.capacity_rps:.3g} requests/s, rates {plan.rates}, "
          f"{plan.prompts_per_run} prompts per run", flush=True)
    return plan


def list_engine_runs(session: Session, name: str, plan: Plan, api_key: str) -> list[RunSpec]:
    """
    Returns all runs of one configuration in the order they are made.

    The two paths take turns at going first, and all rates come once before any is repeated. A
    laptop gets slower as it heats up. If one path always ran second, that would look like
    overhead, and if one rate had all its runs at the end, that rate would look bad.
    """
    runs = []
    for repetition, seed in enumerate(session.config.methodology.seeds, start=1):
        for rate_number, rate in enumerate(plan.rates):
            gateway_first = (repetition + rate_number) % 2 == 0
            for path in ("gateway", "direct") if gateway_first else ("direct", "gateway"):
                runs.append(RunSpec(
                    folder=run_folder(session.results_dir, name, path, rate, repetition),
                    scenario="engine", configuration_name=name,
                    configuration=session.config.configurations[name], path=path, rate=rate,
                    repetition=repetition, seed=seed, prompt_file=PROMPT_FILE,
                    prompt_count=plan.prompts_per_run,
                    api_key=api_key if path == "gateway" else "",
                ))
    return runs


def print_result(position: str, spec: RunSpec, result: dict[str, Any]) -> None:
    """Prints one line per run."""
    def show(value: Optional[float]) -> str:
        return "-" if value is None else f"{value:.0f} ms"

    print(
        f"[{position}] {spec.scenario} {spec.path:7} {spec.rate:g} req/s, repetition {spec.repetition}: "
        f"goodput {result['goodput_premium']:.3g}/s, p95 first token {show(result['ttft_p95_ms'])}, "
        f"p95 total {show(result['total_p95_ms'])}, {result['failed']} of {result['requests']} failed",
        flush=True,
    )


def measure_all(session: Session, runs: list[RunSpec]) -> None:
    """
    Makes every run that is not finished yet.

    A run that fails is tried once more after a pause, because a short problem should not end a
    whole night. If it fails again, the error is raised.
    """
    for number, spec in enumerate(runs, start=1):
        if is_finished(spec.folder):
            continue
        try:
            result = measure(session, spec)
        except BenchmarkError as exc:
            if session.local_client is None:
                check_docker_answers()
            print(f"Run {number} failed and is tried once more: {exc}", flush=True)
            time.sleep(RETRY_PAUSE_SECONDS)
            result = measure(session, spec)
        print_result(f"{number}/{len(runs)}", spec, result)


def command_run(session: Session, name: str) -> None:
    """Measures one configuration on both paths."""
    configuration = session.config.configurations[name]
    if configuration.not_run is not None:
        raise BenchmarkError(f"{name} is not run: {configuration.not_run}")
    api_key = get_api_key(session, "LANDAUER_BENCH_API_KEY")
    check_code_is_committed(session)
    starts_server = bool(configuration.server_args) and not session.rehearsal
    if starts_server:
        stop_engine()  # One of ours that was left over would look like a foreign engine below.
    if not session.rehearsal:
        check_is_down(configuration.must_be_down)
        if not starts_server:
            manifests.verify_engine_model(configuration.engine)
    build_client_image(session)
    check_free_memory(session, configuration)
    try:
        if starts_server:
            download_model(session, configuration.direct_model)
            start_engine(session, configuration)
        plan = find_plan(session, name, configuration)
        measure_all(session, list_engine_runs(session, name, plan, api_key))
    finally:
        if starts_server:
            stop_engine()
    print(f"{name}: all runs are finished.")


def command_cache(session: Session) -> None:
    """
    Measures the semantic cache: the same questions with the cache off and on.

    With the cache on, the questions are first sent once without measuring, to fill the cache.
    """
    settings = session.config.cache_scenario
    name = settings.configuration
    configuration = session.config.configurations[name]
    check_code_is_committed(session)
    if not session.rehearsal:
        check_is_down(configuration.must_be_down)
    plan = load_plan(session.results_dir, name)
    if plan is None:
        raise BenchmarkError(f"Run '{name}' first. Its capacity decides the rate used here.")
    rate = float(f"{plan.capacity_rps * settings.capacity_fraction:.3g}")
    keys = {
        "cache_off": get_api_key(session, "LANDAUER_BENCH_API_KEY"),
        "cache_on": get_api_key(session, "LANDAUER_BENCH_CACHE_API_KEY"),
    }

    runs = []
    for repetition, seed in enumerate(session.config.methodology.seeds, start=1):
        for scenario, api_key in keys.items():
            runs.append(RunSpec(
                folder=cache_run_folder(session.results_dir, scenario, repetition),
                scenario=scenario, configuration_name=name, configuration=configuration,
                path="gateway", rate=rate, repetition=repetition, seed=seed,
                prompt_file=CACHE_PROMPT_FILE,
                prompt_count=len(read_prompt_ids(CACHE_PROMPT_FILE)), api_key=api_key,
            ))
    if all(is_finished(spec.folder) for spec in runs):
        print("cache scenario: all runs are finished.")
        return
    build_client_image(session)
    fill_cache(session, configuration, keys["cache_on"])
    measure_all(session, runs)


def fill_cache(session: Session, configuration: Configuration, api_key: str) -> None:
    """
    Asks each cache question until its answer comes from the cache.

    The gateway stores an answer just after sending it, so a second or third request can be needed.
    This program runs outside Docker, where the gateway has another address than for the client.
    """
    port = session.env.get("GATEWAY_HOST_PORT") or "8080"
    gateway_url = configuration.gateway_url.replace("http://gateway:8080", f"http://127.0.0.1:{port}")
    lines = CACHE_PROMPT_FILE.read_text(encoding="utf-8").splitlines()
    questions = {json.loads(line)["prompt"] for line in lines}
    for question in sorted(questions):
        for _ in range(5):
            response = httpx.post(
                f"{gateway_url}/v1/chat/completions", timeout=300.0,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": configuration.engine, "temperature": 0,
                    "max_tokens": session.config.methodology.output_tokens,
                    "messages": [{"role": "user", "content": question}],
                },
            )
            response.raise_for_status()
            if response.headers.get("X-Cache") == "HIT":
                break
            time.sleep(1.0)
        else:
            raise BenchmarkError(f"The answer to '{question}' was never cached.")


@contextmanager
def background_server(name: str, command: list[str], ready_url: str) -> Iterator[None]:
    """
    Runs a server program while the "with" block works, and always stops it afterwards.

    It counts as ready when ready_url answers anything, also an error like 404. Raises
    BenchmarkError if the program ends early or does not answer within 10 minutes.
    """
    SERVER_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = SERVER_LOG_DIR / f"{name}.log"
    with log_path.open("wb") as log_file:
        try:
            process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
        except OSError as exc:
            raise BenchmarkError(f"Cannot start {name}: {exc}") from exc
        try:
            deadline = time.monotonic() + 600
            while True:
                if process.poll() is not None or time.monotonic() > deadline:
                    end = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                    raise BenchmarkError(f"{name} did not get ready. End of its log:\n{end}")
                try:
                    httpx.get(ready_url, timeout=3.0)
                    break
                except httpx.HTTPError:
                    time.sleep(1.0)
            yield
        finally:
            if sys.platform == "win32":
                # /T also ends the programs it started. Ollama runs the model in such a child, which
                # would otherwise keep the GPU memory.
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
            else:
                process.terminate()
            process.wait(timeout=60)


def keep_computer_awake() -> None:
    """Asks Windows not to sleep until this program ends. Other systems are left as they are."""
    if sys.platform == "win32":
        import ctypes

        # ES_CONTINUOUS (0x80000000) keeps the request active, ES_SYSTEM_REQUIRED (1) means awake.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def command_all(session: Session) -> None:
    """
    Measures everything in the configured order and starts and stops every server itself.

    A configuration that fails does not stop the others. Its error is shown again at the end, and
    the next call of this command continues where it failed. Only if Docker itself stops answering,
    it ends at once: trying the next engine could make things worse for the other projects.
    """
    keep_computer_awake()
    servers = {
        "ollama_q4": (["ollama", "serve"], "http://127.0.0.1:11434"),
        "custom_4bit": ([sys.executable, "scripts/serve_custom_runtime.py"], "http://127.0.0.1:8091"),
    }
    problems = []
    for name in session.config.unattended_order:
        print(f"=== {name} ===", flush=True)
        try:
            if name in servers:
                command, ready_url = servers[name]
                check_is_down([ready_url])
                with background_server(name, command, ready_url):
                    command_run(session, name)
                    if name == session.config.cache_scenario.configuration:
                        command_cache(session)
            else:
                command_run(session, name)
        except Exception as exc:  # Whatever went wrong here, the other engines can still be measured.
            problems.append(f"{name}: {type(exc).__name__}: {exc}")
            print(f"{name} stopped: {exc}", flush=True)
            if session.local_client is None:
                check_docker_answers()
    command_status(session)
    if problems:
        raise BenchmarkError("Not everything was measured:\n" + "\n".join(problems))


def command_status(session: Session) -> None:
    """Prints how many runs of each configuration are finished."""
    for name, configuration in session.config.configurations.items():
        plan = load_plan(session.results_dir, name)
        if configuration.not_run is not None:
            print(f"{name}: not run")
        elif plan is None:
            print(f"{name}: not started")
        else:
            runs = list_engine_runs(session, name, plan, "")
            finished = sum(1 for spec in runs if is_finished(spec.folder))
            print(f"{name}: {finished} of {len(runs)} runs finished")
    repetitions = range(1, len(session.config.methodology.seeds) + 1)
    folders = [
        cache_run_folder(session.results_dir, scenario, repetition)
        for scenario in ("cache_off", "cache_on") for repetition in repetitions
    ]
    print(f"cache scenario: {sum(map(is_finished, folders))} of {len(folders)} runs finished")


def command_store(session: Session) -> None:
    """Copies all finished runs into Postgres."""
    from open_loop_store import store_runs

    dsn = session.env.get("LANDAUER_PG_DSN", "")
    if not dsn:
        password = session.env.get("POSTGRES_PASSWORD", "")
        if not password:
            raise BenchmarkError("Neither LANDAUER_PG_DSN nor POSTGRES_PASSWORD is set in .env.")
        port = session.env.get("POSTGRES_HOST_PORT") or "5432"
        dsn = f"postgresql://landauer:{quote(password, safe='')}@127.0.0.1:{port}/landauer"
    folders = sorted(path.parent for path in session.results_dir.rglob("manifest.json"))
    added = asyncio.run(store_runs(folders, dsn))
    print(f"Stored {added} new runs, {len(folders) - added} were already there.")


def main() -> int:
    """Reads the command line and runs one command."""
    parser = argparse.ArgumentParser(description="Open-loop benchmark of all engines.")
    parser.add_argument("command", choices=["run", "all", "cache", "status", "store"])
    parser.add_argument("configuration", nargs="?", help="For run: a name from config/benchmark.yaml.")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "bench_results")
    parser.add_argument("--local-client", help="Use this installed vllm program, not the container.")
    parser.add_argument("--rehearsal", action="store_true",
                        help="Try the program without GPU and model checks. Not for real results.")
    parser.add_argument("--direct-url", help="Replaces direct_url from the config file.")
    parser.add_argument("--gateway-url", help="Replaces gateway_url from the config file.")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    config = load_benchmark_config()
    for configuration in config.configurations.values():
        configuration.direct_url = args.direct_url or configuration.direct_url
        configuration.gateway_url = args.gateway_url or configuration.gateway_url
    if args.command == "run" and args.configuration not in config.configurations:
        parser.error(f"run needs one of: {', '.join(config.configurations)}")

    session = Session(
        config=config, slo=load_slo(), results_dir=args.results_dir.resolve(),
        env={**read_env_keys(REPO_ROOT / ".env"), **os.environ},
        local_client=args.local_client, rehearsal=args.rehearsal,
    )
    try:
        if args.command == "run":
            command_run(session, args.configuration)
        elif args.command == "all":
            command_all(session)
        elif args.command == "cache":
            command_cache(session)
        elif args.command == "status":
            command_status(session)
        else:
            command_store(session)
    except BenchmarkError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
