"""
locustfile.py
=============
A simple load test that anyone can run: simulated users ask the gateway questions, wait for the
whole answer and ask the next one at once.

Start it (the stack and one engine must be running):
    docker compose --profile load run --rm locust

It writes CSV files with a time in their name to locust_results/. In the file "..._stats.csv" every
line is one load level and one kind of answer:

    "10 users, engine"   answers written by the engine
    "10 users, cache"    answers from the gateway's cache
    "10 users, failed"   refused, broken off or without an answer in time

What Locust can see: the time until the whole answer has arrived. It cannot see single words
arriving, so nothing here is a time to first token. serving_report.md has those numbers.

Settings, all environment variables:
    LOCUST_ENGINE            engine ID from the gateway's config.yaml
    LOAD_STAGES              for example "1:120,10:120" = 1 user for 120 s, then 10 users for 120 s
    LANDAUER_LOCUST_API_KEY  key of the tenant "benchmark_locust"

This file runs alone in the Locust container, so it can only use Locust and Python itself.
Next file to read: compare_load_results.py, which compares the results with orchestrator.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Optional

from locust import HttpUser, LoadTestShape, constant, task

ENGINE = os.environ.get("LOCUST_ENGINE", "vllm_local")
API_KEY = os.environ.get("LANDAUER_LOCUST_API_KEY", "").strip()
if not API_KEY:
    sys.exit("LANDAUER_LOCUST_API_KEY is empty. Run: python scripts/add_benchmark_tenants.py")

# The same levels as DEFAULT_CONCURRENCY_LEVELS in orchestrator.py, 2 minutes each.
DEFAULT_STAGES = "1:120,10:120,50:120,100:120"

# Same as in orchestrator.py. With other values the two tools would measure different work.
MAX_TOKENS = 50
TIMEOUT_SECONDS = 120.0

# These ten questions are asked again and again, so that the cache gets something to do.
# They cannot be just any ten. The gateway only caches questions that name a technology it knows,
# like Python or Docker (RuleExtractor in semantic_cache.py). Only 11 of the 200 qualify, and the
# eleventh, n2poIAm_10, is left out because it is much longer than the others.
WARM_PROMPT_IDS = (
    "tb0gGE4_17", "p2Zqrt7_0", "0XSF8Zv_0", "kNi3QzP_0", "jqMrn5m_0",
    "YS3H8gw_0", "4XiHoGW_0", "LuMzUEg_39", "W7ZQvpb_0", "a9TwOYs_0",
)

# The gateway writes this into the answer if the engine fails. The status is already 200 by then.
ERROR_MARKER = b"[Engine error:"


def load_prompts(path: Path) -> dict[str, str]:
    """Returns the first user question of every conversation, by conversation ID."""
    prompts = {}
    for conversation in json.loads(path.read_text(encoding="utf-8")):
        questions = [turn["content"] for turn in conversation["turns"] if turn["role"] == "user"]
        prompts[conversation["id"]] = questions[0]
    return prompts


def parse_stages(text: str) -> list[tuple[int, int]]:
    """Example: "1:120,10:60" becomes [(1, 120), (10, 60)], pairs of users and seconds."""
    stages = []
    for part in text.split(","):
        users, seconds = part.split(":")
        stages.append((int(users), int(seconds)))
    return stages


def kind_of_answer(status: int, cache_header: Optional[str], body: bytes) -> str:
    """Returns "engine", "cache" or "failed". Status 0 means that no answer arrived."""
    if status != 200 or ERROR_MARKER in body:
        return "failed"
    return "cache" if cache_header == "HIT" else "engine"


# Read once when Locust starts, and used by all simulated users.
PROMPTS = load_prompts(Path(__file__).with_name("test_dataset.json"))
ALL_PROMPTS = list(PROMPTS.values())
WARM_PROMPTS = [PROMPTS[prompt_id] for prompt_id in WARM_PROMPT_IDS]


class GatewayUser(HttpUser):
    """One simulated person. The numbers in @task say how often a task is chosen: 7 to 3."""

    wait_time = constant(0)  # Ask the next question at once, as orchestrator.py does.

    @task(7)
    def ask_any_question(self) -> None:
        """Asks one of all 200 questions."""
        self.ask(random.choice(ALL_PROMPTS))

    @task(3)
    def ask_repeated_question(self) -> None:
        """Asks one of the ten questions that the cache can answer after the first time."""
        self.ask(random.choice(WARM_PROMPTS))

    def ask(self, prompt: str) -> None:
        """
        Sends one question and files its time under the load level and the kind of answer.

        The level is the one at the start of the request. A long answer can end in the next level.
        """
        users = self.environment.runner.target_user_count
        payload: dict[str, Any] = {
            "model": "benchmark",
            "messages": [{"role": "user", "content": prompt}],
            "engine": ENGINE,
            "tier": "premium",
            "max_tokens": MAX_TOKENS,
        }
        started = time.perf_counter()
        try:
            request = self.client.post(
                "/v1/chat/completions", json=payload, headers={"X-API-Key": API_KEY},
                timeout=TIMEOUT_SECONDS, catch_response=True,
            )
        except AttributeError:
            # A mistake in Locust 2.32.4: if an answer breaks off after its first line, Locust itself
            # crashes ("NoneType has no attribute url") and does not count the request at all. The
            # gateway sends the first line at once, so this hits every timeout. We count it here.
            self.environment.events.request.fire(
                request_type="POST", name=f"{users} users, failed", response_length=0,
                response_time=(time.perf_counter() - started) * 1000,
                exception=TimeoutError("the answer broke off or took too long"),
            )
            return
        with request as response:
            body = response.content or b""
            kind = kind_of_answer(response.status_code, response.headers.get("X-Cache"), body)
            # Locust sorts its results by this name.
            response.request_meta["name"] = f"{users} users, {kind}"
            if kind == "failed":
                reason = body[-200:].decode("utf-8", errors="replace") or str(response.error)
                response.failure(f"status {response.status_code}: {reason}")
            else:
                response.success()


class StepLoad(LoadTestShape):
    """Raises the number of users step by step. Locust calls tick() about once per second."""

    stages = parse_stages(os.environ.get("LOAD_STAGES") or DEFAULT_STAGES)

    def tick(self) -> Optional[tuple[int, float]]:
        """Returns the wanted number of users and how many may start per second. None ends the test."""
        elapsed = self.get_run_time()
        for users, seconds in self.stages:
            if elapsed < seconds:
                return users, users  # All users of a level start within one second.
            elapsed -= seconds
        return None
