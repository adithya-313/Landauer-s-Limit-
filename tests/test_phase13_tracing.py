"""
Tests for request tracing (tracing.py), sent through the real gateway app.

The spans go into a list in memory instead of to Jaeger. That a real Jaeger receives them is
checked by scripts/ci_smoke.py against the running Docker stack.

The engine is replaced by a small fake. Everything before it is real: authentication, guardrail,
cache, quota, admission and routing.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, AsyncIterator, Iterator

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import TraceIdRatioBased
import pytest

import gateway
from request_queue import QueueItem
from telemetry import TelemetryEvent, metrics_registry, observe_event
from tenants import Tenant
from tracing import ROOT_SPAN_NAME, STAGES, RequestTracer, read_sample_ratio


REPO_ROOT = Path(__file__).resolve().parent.parent
API_KEY = "key-used-only-in-tracing-tests"
ENGINE_PIECES = ["Paris ", "is ", "nice"]
# A question the cache can store: it names a tool and a version, so it gets a lock string.
CACHEABLE_QUESTION = "How do I install python 3.12 on Ubuntu?"


def _use_exporter(monkeypatch: pytest.MonkeyPatch, sample_ratio: float) -> InMemorySpanExporter:
    """Makes the gateway write its spans into the returned list-like exporter."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=TraceIdRatioBased(sample_ratio))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(gateway._request_tracer, "_tracer", RequestTracer(provider)._tracer)
    return exporter


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    """Records every request."""
    return _use_exporter(monkeypatch, 1.0)


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[TelemetryEvent]:
    """Collects the telemetry records instead of writing them to disk."""
    collected: list[TelemetryEvent] = []
    monkeypatch.setattr(
        gateway, "record_event_background", lambda writer, event, pg_writer: collected.append(event)
    )
    return collected


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, events: list[TelemetryEvent]) -> Iterator[TestClient]:
    """
    A client for the real app with a fake engine and one tenant.

    The background worker does not run in a plain TestClient. enqueue() therefore hands the item
    straight to the real _handle_request() in a new task, which is what the worker does too.
    """
    async def fake_engine(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
        for piece in ENGINE_PIECES:
            await asyncio.sleep(0.02)
            yield piece

    async def enqueue(prompt: str, **fields: Any) -> str:
        item = QueueItem(priority=0, enqueue_time=time.time(), request_id="r", prompt=prompt, **fields)
        workers.add(asyncio.create_task(gateway._handle_request(item)))
        return "r"

    workers: set[asyncio.Task[None]] = set()
    monkeypatch.setattr(gateway._router, "route_request", fake_engine)
    monkeypatch.setattr(gateway._request_queue, "enqueue", enqueue)
    tenants_before = gateway._tenant_store.tenants
    _set_tenant()
    yield TestClient(gateway.app)
    gateway._tenant_store.replace_tenants(tenants_before)


def _set_tenant(**limits: Any) -> None:
    """Loads one tenant. Its name is new each time, so no test sees another one's cache."""
    _set_tenant.count += 1  # type: ignore[attr-defined]
    gateway._tenant_store.replace_tenants([Tenant(
        tenant_id=f"traced_{_set_tenant.count}",  # type: ignore[attr-defined]
        tier="premium",
        key_sha256=hashlib.sha256(API_KEY.encode()).hexdigest(),
        **limits,
    )])


_set_tenant.count = 0  # type: ignore[attr-defined]


def _ask(client: TestClient, question: str = "What is a river?", key: str = API_KEY) -> Any:
    """Sends one chat request."""
    body = {"model": "m", "engine": "vllm_local", "max_tokens": 7,
            "messages": [{"role": "user", "content": question}]}
    return client.post("/v1/chat/completions", json=body, headers={"X-API-Key": key})


def _split(exporter: InMemorySpanExporter) -> tuple[ReadableSpan, list[ReadableSpan]]:
    """Returns the root span and its stages in the order they started."""
    finished = exporter.get_finished_spans()
    roots = [span for span in finished if span.name == ROOT_SPAN_NAME]
    assert len(roots) == 1
    children = [span for span in finished if span.name != ROOT_SPAN_NAME]
    for child in children:
        assert child.parent is not None and child.parent.span_id == roots[0].context.span_id
        assert child.context.trace_id == roots[0].context.trace_id
    return roots[0], sorted(children, key=lambda span: span.start_time or 0)


def _milliseconds(span: ReadableSpan) -> float:
    assert span.start_time is not None and span.end_time is not None
    return (span.end_time - span.start_time) / 1e6


def test_full_request_has_every_stage_and_the_times_add_up(
    client: TestClient, spans: InMemorySpanExporter, events: list[TelemetryEvent]
) -> None:
    """All stages appear in order, and together they explain the total time of the request."""
    response = _ask(client)
    assert response.status_code == 200

    root, children = _split(spans)
    stages = [span for span in children if span.name != "cache_store"]
    assert [span.name for span in stages] == list(STAGES)

    # Stages run one after the other, so their sum can only be smaller than the total. The rest
    # is work between the stages. See MAX_UNEXPLAINED_MS for where the limit comes from.
    unexplained = _milliseconds(root) - sum(_milliseconds(span) for span in stages)
    assert 0 <= unexplained < MAX_UNEXPLAINED_MS

    # The same id is in the response, in Jaeger and in the telemetry record.
    trace_id = f"{root.context.trace_id:032x}"
    assert response.headers["x-trace-id"] == trace_id
    assert [event.trace_id for event in events] == [trace_id]
    assert events[0].to_json_dict()["trace_id"] == trace_id


# Largest time between the stages that one request may show, in milliseconds. Measured with 400
# requests, 10 at a time, through a real server and a real Jaeger 2.22: the median was 2 ms and
# 95% were below 8.1 ms. The limit is about 6 times that, because test machines pause now and
# then. It still fails if the engine stage is missing, since the fake engine alone takes 60 ms.
MAX_UNEXPLAINED_MS = 50.0


def test_engine_span_uses_the_genai_names(client: TestClient, spans: InMemorySpanExporter) -> None:
    """The engine stage has the standard labels, with the values of this request."""
    _ask(client, "x" * 40)
    engine = next(span for span in spans.get_finished_spans() if span.name == "engine")
    labels = dict(engine.attributes or {})
    first_piece = labels.pop("gen_ai.response.time_to_first_chunk")
    assert labels == {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "vllm_local",
        "gen_ai.request.max_tokens": 7,
        # estimate_prompt_tokens() counts the word "user" too: (4 + 40 characters) / 4.
        "gen_ai.usage.input_tokens": 11,
        "landauer.input_tokens_estimated": True,
        "gen_ai.usage.output_tokens": len(ENGINE_PIECES),
    }
    # The fake engine waits 20 ms before each of its three pieces.
    assert isinstance(first_piece, float)
    assert 0.019 < first_piece < _milliseconds(engine) / 1000


def test_cache_hit_has_no_engine_span(client: TestClient, spans: InMemorySpanExporter) -> None:
    """The second, identical question is answered by the cache, so its trace ends there."""
    assert _ask(client, CACHEABLE_QUESTION).headers["x-cache"] == "MISS"
    spans.clear()
    assert _ask(client, CACHEABLE_QUESTION).headers["x-cache"] == "HIT"

    root, children = _split(spans)
    assert [span.name for span in children] == ["auth", "guardrail", "cache"]
    assert (children[-1].attributes or {})["landauer.cache.hit"] is True
    assert (root.attributes or {})["http.response.status_code"] == 200


def _assert_refused(
    exporter: InMemorySpanExporter, status: int, stages: list[str], reason: str
) -> None:
    """Checks that the trace ends at the last given stage and names it as the one that refused."""
    root, children = _split(exporter)
    assert [span.name for span in children] == stages
    assert (children[-1].attributes or {})["landauer.refusal_reason"] == reason
    labels = root.attributes or {}
    assert labels["landauer.refused_by"] == stages[-1]
    assert labels["landauer.refusal_reason"] == reason
    assert labels["http.response.status_code"] == status


def test_quota_429_ends_at_quota(client: TestClient, spans: InMemorySpanExporter) -> None:
    """The request needs more tokens than the tenant's limit allows."""
    _set_tenant(tokens_per_minute=1)
    assert _ask(client).status_code == 429
    _assert_refused(spans, 429, ["auth", "guardrail", "cache", "quota"], "quota_tokens")


def test_full_queue_429_ends_at_admission(
    client: TestClient, spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There is no room in the waiting line."""
    async def full(**fields: Any) -> str:
        raise RuntimeError("Queue is full, cannot accept more requests.")

    monkeypatch.setattr(gateway._request_queue, "enqueue", full)
    assert _ask(client).status_code == 429
    _assert_refused(spans, 429, ["auth", "guardrail", "cache", "quota", "admission"], "queue_full")


def test_overload_refusal_by_the_worker_ends_at_admission(
    client: TestClient, spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The worker refuses during overload. The status is 200 here, because the stream has already
    started by then. The trace is what makes this refusal visible.
    """
    async def refuse(**fields: Any) -> dict[str, Any]:
        return {"decision": "reject", "reason": "overload", "engine_id": "vllm_local",
                "response": {"error": {"message": "busy"}}}

    monkeypatch.setattr(gateway, "admit_request", refuse)
    assert _ask(client).status_code == 200
    _assert_refused(spans, 200, ["auth", "guardrail", "cache", "quota", "admission"], "overload")
    assert not _split(spans)[0].status.is_ok


def test_guardrail_and_auth_refusals_end_there(
    client: TestClient, spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrong key ends at auth, and a blocked prompt ends at the guardrail."""
    assert _ask(client, key="wrong").status_code == 401
    _assert_refused(spans, 401, ["auth"], "invalid_api_key")

    spans.clear()
    monkeypatch.setattr(gateway._guardrail_instance, "check", lambda text: (True, 0.97))
    assert _ask(client).status_code == 400
    _assert_refused(spans, 400, ["auth", "guardrail"], "prompt_injection")


def test_engine_failure_is_marked_without_its_text(
    client: TestClient, spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine breaks off after one piece. The type of the error is kept, its text is not."""
    async def broken_engine(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
        yield "half "
        raise ConnectionError("secret-detail")

    monkeypatch.setattr(gateway._router, "route_request", broken_engine)
    _ask(client)
    root, children = _split(spans)
    engine = children[-1]
    assert engine.name == "engine"
    assert (engine.attributes or {})["error.type"] == "ConnectionError"
    assert (engine.attributes or {})["gen_ai.usage.output_tokens"] == 1
    assert not engine.status.is_ok and not root.status.is_ok
    assert "secret-detail" not in "".join(span.to_json() for span in spans.get_finished_spans())


def test_traces_never_contain_prompts_answers_or_keys(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    """Jaeger has no login here, so nothing private may be written into a span."""
    _ask(client, "my-private-question")
    everything = "".join(span.to_json() for span in spans.get_finished_spans())
    assert len(spans.get_finished_spans()) > len(STAGES)
    for private_text in ("my-private-question", API_KEY, ENGINE_PIECES[0].strip()):
        assert private_text not in everything


def test_requests_at_the_same_time_keep_their_own_traces(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    """Eight requests overlap. Each trace must have each stage exactly once."""
    with ThreadPoolExecutor(8) as pool:
        responses = list(pool.map(lambda number: _ask(client, f"Question {number}?"), range(8)))
    stages_by_trace: dict[str, list[str]] = {}
    for span in spans.get_finished_spans():
        if span.name in STAGES:
            stages_by_trace.setdefault(f"{span.context.trace_id:032x}", []).append(span.name)
    assert set(stages_by_trace) == {response.headers["x-trace-id"] for response in responses}
    assert len(stages_by_trace) == 8
    for names in stages_by_trace.values():
        assert sorted(names) == sorted(STAGES)


def test_request_that_is_not_recorded_leaves_no_dead_link(
    client: TestClient, events: list[TelemetryEvent], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a recorded trace there must be no id anywhere, since it would lead to nothing."""
    exporter = _use_exporter(monkeypatch, 0.0)
    response = _ask(client)
    assert response.status_code == 200
    assert "x-trace-id" not in response.headers
    assert [event.trace_id for event in events] == [None]
    assert exporter.get_finished_spans() == ()


@pytest.mark.parametrize("text", ["often", "-0.1", "1.5", "nan"])
def test_invalid_sample_ratio_stops_the_gateway(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    """A typing mistake must be reported, not silently replaced by a default."""
    monkeypatch.setenv("LANDAUER_TRACE_SAMPLE_RATIO", text)
    with pytest.raises(ValueError, match="from 0 to 1"):
        read_sample_ratio()


def test_latency_bucket_links_to_the_trace(
    client: TestClient, spans: InMemorySpanExporter, events: list[TelemetryEvent]
) -> None:
    """Prometheus gets the trace id with the latency bucket. The classic text format has no room."""
    trace_id = _ask(client).headers["x-trace-id"]
    modern = client.get("/metrics", headers={"Accept": "application/openmetrics-text; version=1.0.0"})
    assert modern.headers["content-type"].startswith("application/openmetrics-text")
    linked = [line for line in modern.text.splitlines() if trace_id in line]
    assert len(linked) == 1
    assert linked[0].startswith("landauer_ttft_seconds_bucket{")

    classic = client.get("/metrics")
    assert classic.headers["content-type"].startswith("text/plain")
    assert trace_id not in classic.text


def test_event_without_trace_is_still_counted() -> None:
    """A request without a trace must reach the histogram as before."""
    labels = {"engine": "untraced_engine", "request_tier": "premium"}
    observe_event(gateway.build_telemetry_event(
        run_id="r", engine="untraced_engine", concurrency=1, request_tier="premium",
        agent_enabled=False, cache_hit=False, ttft_ms=100.0,
    ))
    assert metrics_registry.get_sample_value("landauer_ttft_seconds_count", labels) == 1


def test_report_does_not_change_when_records_have_a_trace_id(tmp_path: Path) -> None:
    """The archived results give the same two reports with and without the new optional field."""
    def make_report(source: Path, name: str) -> tuple[bytes, bytes]:
        output = tmp_path / name
        subprocess.run(
            [sys.executable, "generate_report.py", "--input-dir", str(source), "--output-dir",
             str(output)],
            check=True, capture_output=True, cwd=REPO_ROOT,
        )
        return (output / "report.md").read_bytes(), (output / "report.html").read_bytes()

    archive = REPO_ROOT / "archive" / "phase8"
    with_ids = tmp_path / "with_ids"
    shutil.copytree(archive, with_ids)
    changed = 0
    for path in with_ids.glob("telemetry_*.jsonl"):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for record in records:
            record["trace_id"] = "0" * 31 + "1"
            changed += 1
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    assert changed == 2935
    assert make_report(archive, "a") == make_report(with_ids, "b")
