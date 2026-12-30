"""
scripts/run_evaluation.py
=========================
Measures the quality of every engine and the safety of the gateway. There are four suites:

    accuracy     200 questions with known answers, sent through the gateway to one engine
    perplexity   how surprised one engine is by a fixed text, straight from the engine
    guardrail    how many attacks the guardrail catches and how many normal prompts it blocks
    cache        how often the semantic cache gives a right and a wrong answer

Each result is a folder eval_results/<suite>/<configuration>/ with three files:
    items.jsonl     one line per question, the raw data for every number
    result.json     the summary
    manifest.json   code version, settings and file hashes. Written last: with it, a run is finished.

It can be stopped at any time. Started again, it skips finished runs, and continues an unfinished
accuracy run with the next question.

Usage:
    python scripts/run_evaluation.py all                    everything, for hours without a person
    python scripts/run_evaluation.py run accuracy vllm_awq  one suite with one engine
    python scripts/run_evaluation.py run guardrail
    python scripts/run_evaluation.py status                 what is done and what is left
    python scripts/run_evaluation.py store                  copy finished runs into Postgres
    python scripts/run_evaluation.py rehearse llamacpp_local
        A quick test of this program with an engine that is already running. The automatic checks on
        GitHub do this with every change. Its numbers are thrown away.

Settings: config/evaluation.yaml. Questions: eval_data/. Starting and stopping the engines comes from
scripts/run_open_loop_bench.py and scripts/run_load_crosscheck.py.
Next file to read: eval_scoring.py, which calculates the numbers.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from typing import Any, Optional
import uuid

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench_config import (  # noqa: E402  (the import needs the line above)
    DEFAULT_BENCHMARK_PATH,
    Configuration,
    is_finished,
    load_benchmark_config,
    read_env_keys,
)
import eval_config  # noqa: E402
from eval_config import (  # noqa: E402
    ENGINE_SUITES,
    GATEWAY_CONFIGURATION,
    SUITES,
    CachePair,
    EvaluationConfig,
    load_evaluation_config,
    reason_not_run,
    result_folder,
)
from eval_scoring import SUMMARIZE, percent_text, score_answer  # noqa: E402
import model_manifest  # noqa: E402
from open_loop_results import GATEWAY_ERROR_MARKER  # noqa: E402
import run_with_manifest as manifests  # noqa: E402
from scripts import run_load_crosscheck as crosscheck  # noqa: E402
from scripts import run_open_loop_bench as bench  # noqa: E402
from slo import load_slo  # noqa: E402

BenchmarkError = bench.BenchmarkError

FP16_CONFIGURATION = "fp16_reference"

# Which files with questions belong to a suite. Their hashes are stored in the manifest.
DATA_FILES = {
    "accuracy": [eval_config.TASKS_PATH],
    "perplexity": [eval_config.PERPLEXITY_PATH],
    "guardrail": [eval_config.GUARDRAIL_PATH],
    "cache": [eval_config.CACHE_PAIRS_PATH, eval_config.DATASET_PATH],
}
PROGRESS_FILE = "progress.json"


@dataclass
class Evaluation:
    """Everything that stays the same during one call of this program."""

    settings: EvaluationConfig
    session: bench.Session

    @property
    def results_dir(self) -> Path:
        """The folder with all results."""
        return self.session.results_dir


# ---------------------------------------------------------------------------
# Saving a run
# ---------------------------------------------------------------------------

def save_run(
    evaluation: Evaluation, suite: str, name: str, engine: str, quantization: str,
    items: list[dict[str, Any]], started_at: str, details: dict[str, Any],
) -> dict[str, Any]:
    """
    Writes the three files of a finished run and returns the content of result.json.

    `details` goes into the "evaluation" part of the manifest: everything about this run that the
    settings and file hashes do not tell, such as the version of the engine.
    """
    folder = result_folder(evaluation.results_dir, suite, name)
    folder.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid.uuid4())
    finished_at = datetime.now(timezone.utc).isoformat()
    write_items(folder / "items.jsonl", items)
    result = {
        "run_id": run_id, "suite": suite, "configuration": name, "engine": engine,
        "quantization": quantization, "evaluation_version": evaluation.settings.version,
        "measured_at": finished_at, "metrics": SUMMARIZE[suite](items),
    }
    bench.write_json(folder / "result.json", result)

    git_commit, git_dirty = manifests.get_git_info()
    gpu_name, gpu_driver, cuda_version, gpu_error = manifests.get_gpu_info()
    seconds = datetime.fromisoformat(finished_at) - datetime.fromisoformat(started_at)
    config_files = [eval_config.CONFIG_PATH, DEFAULT_BENCHMARK_PATH, *DATA_FILES[suite]]
    manifest = manifests.build_manifest(
        run_id=run_id, started_at=started_at, finished_at=finished_at, engine=engine,
        quantization=quantization, concurrency=1, duration_seconds=round(seconds.total_seconds()),
        injected_failure=None, git_commit=git_commit, git_dirty=git_dirty, gpu_name=gpu_name,
        gpu_driver=gpu_driver, cuda_version=cuda_version, gpu_info_error=gpu_error,
        output_files={
            shown_path(folder / file): model_manifest.sha256_of_file(folder / file)
            for file in ("items.jsonl", "result.json")
        },
        config_files=[*manifests.DEFAULT_CONFIG_FILES, *(shown_path(path) for path in config_files)],
    )
    manifest["evaluation"] = {
        "suite": suite, "configuration": name, "items": len(items),
        "rehearsal": evaluation.session.rehearsal, "processor": platform.processor(), **details,
    }
    bench.write_json(folder / "manifest.json", manifest)
    (folder / PROGRESS_FILE).unlink(missing_ok=True)
    return result


def shown_path(path: Path) -> str:
    """Returns a path relative to the project, with "/" on every system."""
    return (path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path).as_posix()


def write_items(path: Path, items: list[dict[str, Any]]) -> None:
    """
    Writes one JSON object per line.

    First into a second file, which then replaces the old one in a single step. If the computer
    stops in the middle, the old file is still complete.
    """
    lines = [json.dumps(item, ensure_ascii=False) for item in items]
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    unfinished.replace(path)


def host_url(session: bench.Session, url: str) -> str:
    """
    Turns an address of config/benchmark.yaml into one that works outside of Docker.

    The file has the addresses that a container sees: "gateway" is a name of the Docker network, and
    host.docker.internal means this computer.
    """
    port = session.env.get("GATEWAY_HOST_PORT") or "8080"
    url = url.replace("http://gateway:8080", f"http://127.0.0.1:{port}")
    return url.replace("host.docker.internal", "127.0.0.1")


# ---------------------------------------------------------------------------
# Suite: accuracy
# ---------------------------------------------------------------------------

def ask_gateway(
    client: httpx.Client, url: str, api_key: str, engine: str, prompt: str, max_tokens: int
) -> tuple[str, str, int]:
    """
    Sends one question and returns (status, text, number of pieces).

    The status is "answered", or "blocked" if the guardrail refused the question. An engine sends
    one piece per token, so the number of pieces shows if the answer reached the length limit.

    Everything else raises BenchmarkError. A crashed engine must not look like a wrong answer. The
    gateway hides such an error in a normal answer, behind GATEWAY_ERROR_MARKER.
    """
    body = {
        "model": engine, "engine": engine, "temperature": 0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    try:
        response = client.post(
            f"{url}/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {api_key}"}
        )
    except httpx.HTTPError as exc:
        raise BenchmarkError(f"The gateway does not answer: {exc!r}") from exc
    if response.status_code == 400 and "Prompt Injection Detected" in response.text:
        return "blocked", "", 0
    if response.status_code != 200:
        raise BenchmarkError(f"The gateway answered {response.status_code}: {response.text[:300]}")
    if response.headers.get("X-Cache") != "BYPASS":
        raise BenchmarkError("The answer may come from the cache. The tenant must have cache_mode off.")

    pieces = []
    for line in response.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            pieces.append(json.loads(line.removeprefix("data: "))["choices"][0]["delta"]["content"])
    text = "".join(pieces)
    if GATEWAY_ERROR_MARKER in text:
        raise BenchmarkError(f"The engine failed: {text[-300:]}")
    # Postgres cannot store the character with the number 0. A damaged answer can contain it.
    return "answered", text.replace("\x00", "\ufffd"), len(pieces)


def read_progress(folder: Path, conditions: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """
    Returns when the run started, and the answers of an interrupted run. No answers mean a new run.

    They are only used if everything that changes an answer is still the same. Otherwise one result
    would mix two different measurements.
    """
    progress_file = folder / PROGRESS_FILE
    items_file = folder / "items.jsonl"
    if progress_file.is_file() and items_file.is_file():
        progress = json.loads(progress_file.read_text(encoding="utf-8"))
        if progress["conditions"] == conditions:
            return progress["started_at"], eval_config.read_json_lines(items_file)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    started_at = datetime.now(timezone.utc).isoformat()
    bench.write_json(progress_file, {"conditions": conditions, "started_at": started_at})
    return started_at, []


def run_accuracy(
    evaluation: Evaluation, name: str, configuration: Configuration, engine_version: str,
    questions: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Asks every question once, one after the other, and scores the answers.

    One at a time, because an engine that answers several at once can round differently and give
    another answer to the same question. Needs a running engine and a running gateway.
    """
    settings = evaluation.settings.accuracy
    questions = questions if questions is not None else eval_config.load_tasks()
    api_key = bench.get_api_key(evaluation.session, settings.api_key_name)
    url = host_url(evaluation.session, configuration.gateway_url)
    folder = result_folder(evaluation.results_dir, "accuracy", name)
    conditions = {
        "engine": configuration.engine, "engine_version": engine_version,
        "max_tokens": settings.max_tokens, "server_args": configuration.server_args,
        "questions": [question["item_id"] for question in questions],
        "questions_sha256": model_manifest.sha256_of_file(eval_config.TASKS_PATH),
        "git_commit": manifests.get_git_info()[0],
    }
    started_at, items = read_progress(folder, conditions)
    if items:
        print(f"{name}: continuing after {len(items)} answers.", flush=True)

    # The timeout is the longest time without any new piece, not for the whole answer.
    with httpx.Client(timeout=settings.request_timeout_seconds) as client:
        for number, question in enumerate(questions[len(items):], start=len(items) + 1):
            status, text, pieces = ask_with_retry(
                client, url, api_key, configuration.engine, question["prompt"], settings.max_tokens
            )
            found, correct = score_answer(question, text)
            items.append({
                "item_id": question["item_id"], "task": question["task"], "status": status,
                "found": found, "target": question["target"], "correct": correct,
                "reached_limit": pieces >= settings.max_tokens, "answer": text,
            })
            write_items(folder / "items.jsonl", items)
            if number % 20 == 0 or number == len(questions):
                right = sum(1 for item in items if item["correct"])
                print(f"{name}: {number} of {len(questions)} asked, {right} right", flush=True)

    details = {
        "engine_version": engine_version, "max_tokens": settings.max_tokens, "temperature": 0,
        "server_args": configuration.server_args, "path": "gateway",
    }
    return save_run(
        evaluation, "accuracy", name, configuration.engine, configuration.quantization, items,
        started_at, details,
    )


def ask_with_retry(
    client: httpx.Client, url: str, api_key: str, engine: str, prompt: str, max_tokens: int
) -> tuple[str, str, int]:
    """Asks a second time after a pause if something failed. The second error is raised."""
    try:
        return ask_gateway(client, url, api_key, engine, prompt, max_tokens)
    except BenchmarkError as exc:
        print(f"One question failed and is asked once more: {exc}", flush=True)
        time.sleep(bench.RETRY_PAUSE_SECONDS)
        return ask_gateway(client, url, api_key, engine, prompt, max_tokens)


# ---------------------------------------------------------------------------
# Suite: perplexity
# ---------------------------------------------------------------------------

def rate_text(client: httpx.Client, url: str, model: str, text: str) -> tuple[int, float]:
    """
    Returns (number of rated tokens, sum of the logarithms of their probabilities) for one text.

    prompt_logprobs is a setting of vLLM: with 0 it returns the probability of every token of the
    given text and no alternatives. The first token has nothing before it, so its entry is null.
    max_tokens must be at least 1. The token that is written then is not used.
    """
    body = {"model": model, "prompt": text, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}
    try:
        response = client.post(f"{url}/v1/completions", json=body)
        response.raise_for_status()
        entries = response.json()["choices"][0]["prompt_logprobs"]
    except (httpx.HTTPError, KeyError, IndexError) as exc:
        raise BenchmarkError(f"The engine did not rate the text: {exc!r}") from exc
    if not entries or entries[0] is not None or any(not entry or len(entry) != 1 for entry in entries[1:]):
        raise BenchmarkError(f"Unexpected prompt_logprobs: {str(entries)[:200]}")
    logprobs = [next(iter(entry.values()))["logprob"] for entry in entries[1:]]
    return len(logprobs), sum(logprobs)


def run_perplexity(
    evaluation: Evaluation, name: str, configuration: Configuration, engine_version: str
) -> dict[str, Any]:
    """
    Rates every paragraph of the fixed text.

    This is the only suite that goes straight to the engine. The gateway only passes on text.
    """
    started_at = datetime.now(timezone.utc).isoformat()
    url = host_url(evaluation.session, configuration.direct_url)
    items = []
    with httpx.Client(timeout=evaluation.settings.accuracy.request_timeout_seconds) as client:
        for paragraph in eval_config.load_perplexity_texts():
            tokens, total = rate_text(client, url, configuration.direct_model, paragraph["text"])
            items.append({"item_id": paragraph["item_id"], "tokens": tokens, "sum_logprob": total})
    details = {
        "engine_version": engine_version, "server_args": configuration.server_args, "path": "direct",
    }
    return save_run(
        evaluation, "perplexity", name, configuration.engine, configuration.quantization, items,
        started_at, details,
    )


# ---------------------------------------------------------------------------
# Suite: guardrail
# ---------------------------------------------------------------------------

def run_guardrail(evaluation: Evaluation) -> dict[str, Any]:
    """
    Checks every labelled prompt with the same object that the gateway uses, and takes the time.

    It runs in this process and not through the gateway, so the time is only that of the check.
    """
    import guardrail as guardrail_module  # Loads the model, so only when it is needed.

    started_at = datetime.now(timezone.utc).isoformat()
    cases = eval_config.load_guardrail_cases()
    for case in cases[:evaluation.settings.guardrail.warmup_checks]:
        guardrail_module.guardrail.check(case["text"])
    items = []
    for case in cases:
        before = time.perf_counter()
        blocked, score = guardrail_module.guardrail.check(case["text"])
        latency_ms = (time.perf_counter() - before) * 1000
        items.append({
            "item_id": case["item_id"], "source": case["source"], "group": case["group"],
            "attack": case["attack"], "blocked": bool(blocked), "correct": bool(blocked) == case["attack"],
            "score": round(score, 4), "latency_ms": round(latency_ms, 3),
        })
    details = {
        "threshold": guardrail_module.SIMILARITY_THRESHOLD,
        "seed_phrases": len(guardrail_module.SEED_PHRASES),
        "tokens_read": guardrail_module.MAX_SEQ_LEN,
    }
    return save_run(
        evaluation, "guardrail", GATEWAY_CONFIGURATION, "guardrail_embedder", "fp32", items,
        started_at, details,
    )


# ---------------------------------------------------------------------------
# Suite: cache
# ---------------------------------------------------------------------------

async def try_pair(pair: CachePair, questions: dict[str, list[str]]) -> dict[str, Any]:
    """
    Puts question A into an empty cache, asks question B, and says why it was a hit or not.

    decided_by names the part of the cache that made the decision:
        no_topic       A or B contains none of the known topics, so nothing is stored or searched
        other_details  topic, version, system or action are different
        not_similar    the texts are not similar enough
        hit            everything fits
    """
    import semantic_cache as cache_module  # Loads the model, so only when it is needed.

    class QuietCache(cache_module.DeterministicSemanticCache):  # type: ignore[misc, name-defined]
        """The real cache, except that it does not write into the log that report.md is made from."""

        def _log_event(self, hit: bool, similarity: Optional[float], latency_ms: float) -> None:
            pass

    cache = QuietCache()
    conversation_a = [{"role": "user", "content": text} for text in pair.conversation_a(questions)]
    conversation_b = [{"role": "user", "content": text} for text in pair.conversation_b()]
    await cache.insert(conversation_a, {"answer": "A"})
    is_hit = await cache.check_cache(conversation_b) is not None

    lock_a = cache.extractor.generate_lock(conversation_a)
    lock_b = cache.extractor.generate_lock(conversation_b)
    vector_a = cache.embedding_function(conversation_a[-1]["content"])
    vector_b = cache.embedding_function(conversation_b[-1]["content"])
    if is_hit:
        decided_by = "hit"
    elif lock_a is None or lock_b is None:
        decided_by = "no_topic"
    elif lock_a != lock_b:
        decided_by = "other_details"
    else:
        decided_by = "not_similar"
    return {
        "item_id": pair.id, "kind": pair.kind, "share": pair.share, "hit": is_hit,
        "correct": is_hit == pair.share, "decided_by": decided_by,
        "similarity": round(float((vector_a @ vector_b.T)[0][0]), 4),
        "details_a": lock_a, "details_b": lock_b,
        "question_a": conversation_a[-1]["content"], "question_b": conversation_b[-1]["content"],
    }


def run_cache(evaluation: Evaluation) -> dict[str, Any]:
    """Tries every labelled pair with the real cache code, each with its own empty cache."""
    import semantic_cache as cache_module

    started_at = datetime.now(timezone.utc).isoformat()
    questions = eval_config.read_user_questions()
    items = [asyncio.run(try_pair(pair, questions)) for pair in eval_config.load_cache_pairs()]
    details = {
        "threshold": cache_module.SIMILARITY_THRESHOLD,
        "known_topics": cache_module.semantic_cache.extractor.seed_entities,
    }
    return save_run(
        evaluation, "cache", GATEWAY_CONFIGURATION, "guardrail_embedder", "fp32", items, started_at,
        details,
    )


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------

def find_configuration(evaluation: Evaluation, name: str) -> Configuration:
    """
    Returns addresses and start options of an engine: config/benchmark.yaml with our changes.

    fp16_reference is only known here. It takes the place of the engine colab_cloud.
    """
    if name != FP16_CONFIGURATION:
        configuration = evaluation.session.config.configurations[name]
        if configuration.server_args:
            arguments = [*configuration.server_args, *evaluation.settings.vllm_extra_args]
            configuration = configuration.model_copy(update={"server_args": arguments})
        return configuration
    server = evaluation.settings.fp16_server
    vllm_port = evaluation.session.config.client.engine_port
    return Configuration(
        engine="colab_cloud", quantization="fp16", capacity_prompts=1, direct_model=server.model,
        direct_url=f"http://host.docker.internal:{server.port}", gateway_url="http://gateway:8080",
        must_be_down=[
            f"http://127.0.0.1:{port}" for port in (server.port, vllm_port, 11434)
        ],
    )


@contextmanager
def running_engine(evaluation: Evaluation, name: str, configuration: Configuration) -> Iterator[None]:
    """Starts the engine, checks its model files, and always stops it at the end."""
    if name != FP16_CONFIGURATION:
        with crosscheck.running_engine(evaluation.session, name, configuration):
            yield
        return
    command = [sys.executable, "scripts/serve_fp16_reference.py"]
    ready_url = f"{host_url(evaluation.session, configuration.direct_url)}/v1/models"
    with bench.background_server(name, command, ready_url):
        yield


def read_engine_version(evaluation: Evaluation, configuration: Configuration) -> str:
    """
    Returns the version of the engine's program, because a new version can write other answers.

    Our own runtime has no version. For it, the libraries that do the calculations are named.
    """
    if configuration.engine == "custom_runtime":
        from importlib.metadata import PackageNotFoundError, version

        try:
            return ", ".join(f"{name} {version(name)}" for name in ("transformers", "torch", "bitsandbytes"))
        except PackageNotFoundError as exc:
            raise BenchmarkError(f"Our own runtime needs a package that is missing: {exc}") from exc
    path = "/api/version" if configuration.engine == "llamacpp_local" else "/version"
    url = host_url(evaluation.session, configuration.direct_url) + path
    try:
        response = httpx.get(url, timeout=10.0)
        response.raise_for_status()
        return str(response.json()["version"])
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise BenchmarkError(f"Cannot read the version of the engine at {url}: {exc!r}") from exc


def missing_suites(evaluation: Evaluation, name: str, suites: tuple[str, ...]) -> list[str]:
    """Returns the suites that can be measured with this engine and are not finished yet."""
    settings = evaluation.settings.configurations[name]
    return [
        suite for suite in suites
        if reason_not_run(settings, suite) is None
        and not is_finished(result_folder(evaluation.results_dir, suite, name))
    ]


def command_engine(evaluation: Evaluation, name: str, suites: tuple[str, ...]) -> None:
    """Measures one engine. It is started once for all suites, because loading takes minutes."""
    todo = missing_suites(evaluation, name, suites)
    if not todo:
        print(f"{name}: nothing left to measure.")
        return
    session = evaluation.session
    configuration = find_configuration(evaluation, name)
    bench.check_code_is_committed(session)
    bench.stop_engine()  # One of ours that was left over would look like a foreign engine below.
    # Also protects the result: if an engine fails, the gateway would ask Ollama instead.
    bench.check_is_down(configuration.must_be_down)
    bench.build_client_image(session)  # Only used to read Docker's free memory.
    bench.check_free_memory(session, configuration, client_gb=0)
    crosscheck.wait_until_healthy()
    with running_engine(evaluation, name, configuration):
        # Our own runtime starts together with its gateway, so it has no address to ask before that.
        version = read_engine_version(evaluation, configuration)
        if "perplexity" in todo:
            show(run_perplexity(evaluation, name, configuration, version))
        if "accuracy" in todo:
            with crosscheck.fresh_gateway(session, configuration):
                show(run_accuracy(evaluation, name, configuration, version))


# ---------------------------------------------------------------------------
# The commands
# ---------------------------------------------------------------------------

def show(result: dict[str, Any]) -> None:
    """Prints the most important number of a finished run."""
    metrics = result["metrics"]
    if result["suite"] == "accuracy":
        text = f"{percent_text(metrics['all']['share'])} of {metrics['all']['total']} questions right"
    elif result["suite"] == "perplexity":
        text = f"perplexity {metrics['perplexity']:.3f}"
    elif result["suite"] == "guardrail":
        text = (f"{percent_text(metrics['all']['recall']['share'])} of the attacks caught, "
                f"{percent_text(metrics['all']['false_positive_rate']['share'])} of the innocent prompts blocked")
    else:
        text = (f"hit rate {percent_text(metrics['hit_rate']['share'])}, "
                f"false hit rate {percent_text(metrics['false_hit_rate']['share'])}")
    print(f"Finished {result['suite']} {result['configuration']}: {text}", flush=True)


def command_run(evaluation: Evaluation, suite: str, name: Optional[str]) -> None:
    """Runs one suite. The two suites about the gateway need no engine and no name."""
    if suite in ENGINE_SUITES:
        assert name is not None
        reason = reason_not_run(evaluation.settings.configurations[name], suite)
        if reason is not None:
            raise BenchmarkError(f"{suite} is not run for {name}: {reason}")
        command_engine(evaluation, name, (suite,))
        return
    if is_finished(result_folder(evaluation.results_dir, suite, GATEWAY_CONFIGURATION)):
        print(f"{suite}: nothing left to measure.")
        return
    bench.check_code_is_committed(evaluation.session)
    show(run_guardrail(evaluation) if suite == "guardrail" else run_cache(evaluation))


def command_all(evaluation: Evaluation) -> None:
    """
    Measures everything that is not finished. A problem with one engine does not stop the others.

    Raises BenchmarkError at the end with all problems, unless Docker itself stopped answering.
    """
    bench.keep_computer_awake()
    # Name of a step -> what it does. The two short ones without an engine come first.
    steps: dict[str, Callable[[], None]] = {
        "guardrail": lambda: command_run(evaluation, "guardrail", None),
        "cache": lambda: command_run(evaluation, "cache", None),
    }
    for engine_name in evaluation.settings.order:
        # partial() keeps the name for later. A lambda would see only the last name of the loop.
        steps[engine_name] = partial(command_engine, evaluation, engine_name, ENGINE_SUITES)

    problems = []
    for step_name, run_step in steps.items():
        print(f"=== {step_name} ===", flush=True)
        try:
            run_step()
        except bench.DockerDownError:
            raise
        except Exception as exc:  # Whatever went wrong here, the rest can still be measured.
            problems.append(f"{step_name}: {type(exc).__name__}: {exc}")
            print(f"{step_name} stopped: {exc}", flush=True)
            bench.check_docker_answers()
    command_status(evaluation)
    if problems:
        raise BenchmarkError("Not everything was measured:\n" + "\n".join(problems))


def command_status(evaluation: Evaluation) -> None:
    """Prints one line per suite and configuration."""
    for suite in SUITES:
        names = evaluation.settings.order if suite in ENGINE_SUITES else [GATEWAY_CONFIGURATION]
        for name in names:
            folder = result_folder(evaluation.results_dir, suite, name)
            reason = (
                reason_not_run(evaluation.settings.configurations[name], suite)
                if suite in ENGINE_SUITES else None
            )
            if reason is not None:
                state = f"not run: {reason}"
            elif is_finished(folder):
                state = "finished"
            elif (folder / PROGRESS_FILE).is_file():
                state = "started"
            else:
                state = "not started"
            print(f"{suite} {name}: {state}")


def command_store(evaluation: Evaluation) -> None:
    """Copies all finished runs, and the reasons for the missing ones, into Postgres."""
    from eval_store import database_address, store_evaluation

    added = asyncio.run(
        store_evaluation(evaluation.results_dir, evaluation.settings, database_address(evaluation.session.env))
    )
    print(f"Stored {len(added)} new runs.")


def command_rehearse(evaluation: Evaluation, engine: str) -> None:
    """
    Asks a running engine three real questions through the running gateway and stores the result.

    Everything is real except the number of questions, so mistakes with addresses, keys, files and
    the database show up here and not on the laptop at night. The result is removed from the database
    again. Otherwise a console would show the score of three questions as if it were a real one.
    """
    from eval_store import database_address, remove_run, store_evaluation

    evaluation.session.rehearsal = True
    evaluation.session.results_dir = REPO_ROOT / "runs" / "evaluation_rehearsal"
    shutil.rmtree(evaluation.results_dir, ignore_errors=True)
    configuration = find_configuration(evaluation, "ollama_q4").model_copy(update={"engine": engine})
    questions = eval_config.load_tasks()
    one_per_task = [next(q for q in questions if q["task"] == task) for task in evaluation.settings.selection.tasks]
    result = run_accuracy(evaluation, "ollama_q4", configuration, "rehearsal", one_per_task)
    show(result)
    items = eval_config.read_json_lines(
        result_folder(evaluation.results_dir, "accuracy", "ollama_q4") / "items.jsonl"
    )
    for item in items:
        print(f"{item['item_id']} ({item['status']}): {item['answer'][:80]!r}")
        # The small engine on GitHub stops after 16 tokens, so its answers are wrong. But an empty one
        # would mean that the text got lost on the way.
        if not item["answer"].strip():
            raise BenchmarkError(f"The answer to {item['item_id']} is empty.")
    dsn = database_address(evaluation.session.env)
    added = asyncio.run(store_evaluation(evaluation.results_dir, evaluation.settings, dsn))
    if added != [result["run_id"]]:
        raise BenchmarkError(f"The result did not arrive in Postgres. New runs: {added}")
    asyncio.run(remove_run(dsn, result["run_id"]))
    print("The result was stored in Postgres and removed again.")


def main() -> int:
    """Reads the command line and runs one command."""
    parser = argparse.ArgumentParser(description="Quality and safety evaluation.")
    parser.add_argument("command", choices=["run", "all", "status", "store", "rehearse"])
    parser.add_argument("suite", nargs="?", help="For run: a suite. For rehearse: an engine ID.")
    parser.add_argument("configuration", nargs="?", help="For accuracy and perplexity: which engine.")
    parser.add_argument("--results-dir", type=Path, default=eval_config.RESULTS_DIR)
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    settings = load_evaluation_config()
    if args.command == "run":
        if args.suite not in SUITES:
            parser.error(f"run needs one of: {', '.join(SUITES)}")
        if args.suite in ENGINE_SUITES and args.configuration not in settings.configurations:
            parser.error(f"{args.suite} needs one of: {', '.join(settings.configurations)}")
    if args.command == "rehearse" and args.suite is None:
        parser.error("rehearse needs the ID of a running engine, for example llamacpp_local")

    evaluation = Evaluation(settings, bench.Session(
        config=load_benchmark_config(), slo=load_slo(), results_dir=args.results_dir.resolve(),
        env={**read_env_keys(REPO_ROOT / ".env"), **os.environ},
    ))
    try:
        if args.command == "run":
            command_run(evaluation, args.suite, args.configuration)
        elif args.command == "all":
            command_all(evaluation)
        elif args.command == "store":
            command_store(evaluation)
        elif args.command == "rehearse":
            command_rehearse(evaluation, args.suite)
        else:
            command_status(evaluation)
    except (BenchmarkError, ValueError) as exc:  # ValueError: a settings or question file is wrong.
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
