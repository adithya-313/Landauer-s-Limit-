"""
Tests for the gateway changes that let standard benchmark tools measure it (Phase 14).

The fake engine below is a real HTTP server object (httpx.MockTransport), so these tests check the
exact JSON that each adapter sends to its engine, not just our own function calls.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from adapters.colab_adapter import ColabAdapter
from adapters.llamacpp_adapter import LlamaCppAdapter
from adapters.router import EngineRouter
from adapters.vllm_adapter import VLLMAdapter
import admission_controller
import gateway
from request_queue import QueueItem

QUESTION = [{"role": "user", "content": "How do I sort a list in Python?"}]


@pytest.fixture
def client() -> TestClient:
    """Client with the test tenant's key, without starting the background tasks."""
    return TestClient(gateway.app, headers={"X-API-Key": os.environ["LANDAUER_API_KEY"]})


@pytest.fixture
def queued(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replaces the queue. Collects what the route puts in and answers every request with "ok"."""
    items: list[dict[str, Any]] = []

    async def fake_enqueue(**item: Any) -> str:
        items.append(item)
        await item["response_queue"].put({"type": "token", "content": "ok"})
        await item["response_queue"].put({"type": "done"})
        return "id"

    monkeypatch.setattr(gateway._request_queue, "enqueue", fake_enqueue)
    # These tests are about the engine path, so no answer may come from the cache.
    monkeypatch.setattr(gateway, "get_cache_mode", lambda request: "off")
    return items


@pytest.mark.parametrize(
    ("fields", "expected_engine"),
    [
        ({"model": "llamacpp_local"}, "llamacpp_local"),
        ({"model": "gpt-4"}, "vllm_local"),
        ({"model": "llamacpp_local", "engine": "colab_cloud"}, "colab_cloud"),
        ({"model": "llamacpp_local", "engine": None}, "llamacpp_local"),
        ({"model": "gpt-4", "engine": "llamacpp_local"}, "llamacpp_local"),
    ],
)
def test_model_field_selects_the_engine(
    client: TestClient, queued: list[dict[str, Any]], fields: dict[str, Any], expected_engine: str
) -> None:
    """An engine ID as model name works, "engine" wins, and other names keep the old default."""
    response = client.post("/v1/chat/completions", json={"messages": QUESTION, **fields})
    assert response.status_code == 200
    assert queued[0]["engine"] == expected_engine


@pytest.mark.parametrize(
    ("fields", "expected_options", "expected_reserved"),
    [
        ({}, {}, 100),
        ({"max_tokens": 7}, {"max_tokens": 7}, 7),
        ({"max_completion_tokens": 9}, {"max_tokens": 9}, 9),
        ({"max_tokens": 7, "max_completion_tokens": 9}, {"max_tokens": 9}, 9),
        ({"temperature": 0}, {"temperature": 0.0}, 100),
        ({"temperature": None}, {}, 100),
    ],
)
def test_only_settings_the_client_chose_are_passed_on(
    client: TestClient,
    queued: list[dict[str, Any]],
    fields: dict[str, Any],
    expected_options: dict[str, Any],
    expected_reserved: int,
) -> None:
    """A missing setting stays missing, so the engine's own default still applies."""
    client.post("/v1/chat/completions", json={"model": "m", "messages": QUESTION, **fields})
    assert queued[0]["engine_options"] == expected_options
    assert queued[0]["max_tokens"] == expected_reserved


def test_content_may_be_a_list_of_text_parts(
    client: TestClient, queued: list[dict[str, Any]]
) -> None:
    """This is how `vllm bench serve` sends every prompt. The engine must get plain text."""
    parts = [{"type": "text", "text": "How do I "}, {"type": "text", "text": "sort?"}]
    message = {"role": "user", "content": parts}
    assert client.post(
        "/v1/chat/completions", json={"model": "m", "messages": [message]}
    ).status_code == 200
    assert queued[0]["prompt"] == "How do I sort?"
    assert queued[0]["messages"] == [{"role": "user", "content": "How do I sort?"}]


@pytest.mark.parametrize(
    "content",
    [
        [],
        [{"type": "text"}],
        [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": "x"}}],
    ],
)
def test_content_that_is_not_only_text_is_refused(
    client: TestClient, queued: list[dict[str, Any]], content: list[Any]
) -> None:
    """Dropping a picture silently would give an answer to a different question."""
    body = {"model": "m", "messages": [{"role": "user", "content": content}]}
    assert client.post("/v1/chat/completions", json=body).status_code == 422
    assert queued == []


def _record_requests(adapter: Any, answer: str) -> list[dict[str, Any]]:
    """Connects the adapter to a fake engine and returns the list that collects its requests."""
    sent: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            sent.append(json.loads(request.content))
        return httpx.Response(200, text=answer)

    adapter._client = httpx.AsyncClient(
        base_url="http://engine", transport=httpx.MockTransport(handle)
    )
    adapter._startup_check_done = True
    return sent


OPENAI_ANSWER = 'data: {"choices": [{"delta": {"content": "hi"}}]}\n\ndata: [DONE]\n\n'
OLLAMA_ANSWER = '{"response": "hi", "done": true}\n'


@pytest.mark.parametrize(
    ("adapter_class", "answer", "expected_fields"),
    [
        (VLLMAdapter, OPENAI_ANSWER, {"max_tokens": 5, "temperature": 0.0}),
        (ColabAdapter, OPENAI_ANSWER, {"max_tokens": 5, "temperature": 0.0}),
        (LlamaCppAdapter, OLLAMA_ANSWER, {"options": {"num_predict": 5, "temperature": 0.0}}),
    ],
)
def test_adapters_send_the_settings_to_the_engine(
    adapter_class: Any, answer: str, expected_fields: dict[str, Any]
) -> None:
    """With settings the engine receives them; without any, the request is the same as before."""
    adapter = adapter_class()
    sent = _record_requests(adapter, answer)
    router = EngineRouter(adapters={"e": adapter})

    async def ask(options: Any) -> list[str]:
        return [piece async for piece in router.route_request("e", "hello", engine_options=options)]

    async def ask_twice() -> None:
        assert await ask(None) == ["hi"]
        assert await ask({"max_tokens": 5, "temperature": 0.0}) == ["hi"]

    asyncio.run(ask_twice())
    without_settings, with_settings = sent
    assert set(without_settings) <= {"model", "messages", "prompt", "stream"}
    assert with_settings == {**without_settings, **expected_fields}


def test_the_fallback_engine_gets_the_same_settings() -> None:
    """If vLLM fails, the answer length must still be limited on the engine that takes over."""
    broken, fallback = VLLMAdapter(), LlamaCppAdapter()
    broken._startup_check_done = True
    broken._client = httpx.AsyncClient(
        base_url=broken.base_url, transport=httpx.MockTransport(lambda request: httpx.Response(500))
    )
    sent = _record_requests(fallback, OLLAMA_ANSWER)
    router = EngineRouter(adapters={"vllm_local": broken, "llamacpp_local": fallback})

    async def ask() -> list[str]:
        options = {"max_tokens": 5}
        return [p async for p in router.route_request("vllm_local", "hello", engine_options=options)]

    assert asyncio.run(ask()) == ["hi"]
    assert sent[0]["options"] == {"num_predict": 5}


@pytest.mark.parametrize("stream", [True, False, None])
def test_cached_answers_use_the_format_the_client_asked_for(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, stream: bool | None
) -> None:
    """Only "stream": true gets events; leaving the field out keeps the JSON answer."""
    cached = {"choices": [{"message": {"role": "assistant", "content": 'Use "sorted"\n\nok'}}]}

    async def fake_check(*args: Any, **kwargs: Any) -> dict:
        return cached

    monkeypatch.setattr(gateway._tenant_cache, "check", fake_check)
    body: dict[str, Any] = {"model": "m", "messages": QUESTION}
    if stream is not None:
        body["stream"] = stream
    response = client.post("/v1/chat/completions", json=body)

    assert response.headers["X-Cache"] == "HIT"
    if stream is not True:
        assert response.json() == cached
        return
    assert response.headers["content-type"].startswith("text/event-stream")
    event, end = [part for part in response.text.split("\n\n") if part]
    assert end == "data: [DONE]"
    delta = json.loads(event.removeprefix("data: "))["choices"][0]["delta"]
    assert delta["content"] == 'Use "sorted"\n\nok'


@pytest.mark.parametrize("engine_fails", [False, True])
def test_a_buffered_premium_request_gives_its_place_back(
    monkeypatch: pytest.MonkeyPatch, engine_fails: bool
) -> None:
    """
    Under high GPU load only 10 premium requests may run at once. Request 11 must get in after
    an earlier one ends, also when that one failed. Without the release it waits 30 s and is refused.
    """
    monkeypatch.setattr(admission_controller, "get_gpu_usage_pct", lambda: 95.0)
    monkeypatch.setattr(admission_controller, "_PREMIUM_QUEUE_TIMEOUT_SECONDS", 0.05)

    async def fake_route(*args: Any, **kwargs: Any) -> Any:
        if engine_fails:
            raise RuntimeError("engine down")
        yield "ok"

    monkeypatch.setattr(gateway._router, "route_request", fake_route)

    async def serve_eleven() -> list[Any]:
        slots = asyncio.Semaphore(10)
        monkeypatch.setattr(admission_controller, "PREMIUM_QUEUE_SEMAPHORE", slots)
        monkeypatch.setattr(gateway, "PREMIUM_QUEUE_SEMAPHORE", slots)
        last_messages = []
        for number in range(11):
            # Every request uses its own engine ID, so failures do not open one circuit breaker.
            item = QueueItem(0, 0.0, "id", f"premium_slot_test_{number}", "hi", "premium", asyncio.Queue())
            await gateway._handle_request(item)
            while not item.response_queue.empty():
                last_message = item.response_queue.get_nowait()
            last_messages.append(last_message)
        return last_messages

    for message in asyncio.run(serve_eleven()):
        assert message.get("status_code") != 429
        assert message["type"] == ("error" if engine_fails else "done")
