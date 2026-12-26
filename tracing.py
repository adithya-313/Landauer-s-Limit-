"""
tracing.py
==========
Records how long each stage of a request took, and sends the result to Jaeger.

Words used here:
- A "trace" is the story of one request. It has a trace id, a 32-character name.
- A "span" is one timed step of that story, with a start, an end and some labels.
- The "root span" covers the whole request. Every stage is a child of it.

The stages, in the order the gateway really runs them:

    auth -> guardrail -> cache -> quota -> admission -> routing -> engine

A request that stops early has no spans after the stage that stopped it. A cache hit ends
after "cache", and a request refused for its token limit ends after "quota".

One extra span, "cache_store", saves the finished answer for the next person. It runs after the
answer has been delivered, so nobody waits for it and it is not counted as a stage.

How spans reach Jaeger: a finished span goes into a list in memory. A background thread sends
the list every few seconds. A request therefore never waits for Jaeger. If Jaeger is down, spans
are lost and a warning is logged, but every request is still answered.

Settings (environment variables):
- OTEL_EXPORTER_OTLP_ENDPOINT: address of Jaeger, such as http://jaeger:4318. This is the
  standard OpenTelemetry name. If it is not set, tracing is off.
- LANDAUER_TRACE_SAMPLE_RATIO: share of requests to record, from 0 to 1.

Privacy: spans never hold prompts, answers or API keys. They only hold sizes, times and names.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import math
import os
import time
from typing import Any, Callable, Iterator, Optional

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, Tracer

logger = logging.getLogger("tracing")

STAGES = ("auth", "guardrail", "cache", "quota", "admission", "routing", "engine")

# Share of requests to record when LANDAUER_TRACE_SAMPLE_RATIO is not set.
#
# Measured on the project's laptop with cached answers and 10 users at once, which keeps the
# gateway fully busy (archive/phase13/cached_answers/tracing_overhead.md):
#   off:  322.37 ms
#   100%: +6.69 ms (2.1%), between +5.47 and +11.06 ms in all four rounds
#   50%:  +7.42 ms, so not cheaper than 100%
#   10%:  +2.36 ms, but between -9.54 and +7.52 ms, so its real cost is unclear
# The noise was 2.34 ms. By the script's rule no setting is free, so this value is a decision:
# - 50% loses half of the traces and showed no saving.
# - 10% would save about 4 ms at full load, but lose 90% of the traces, and with them most of
#   the slow and refused requests that tracing is there to explain.
# A gateway with much more traffic can lower the ratio with the environment variable.
DEFAULT_SAMPLE_RATIO = 1.0

ROOT_SPAN_NAME = "chat_completion"


def read_sample_ratio() -> float:
    """
    Reads LANDAUER_TRACE_SAMPLE_RATIO, or returns DEFAULT_SAMPLE_RATIO if it is not set.

    Raises ValueError if the value is not a number from 0 to 1. A typing mistake must stop the
    gateway at startup, because otherwise traces would be missing without any explanation.
    """
    text = os.environ.get("LANDAUER_TRACE_SAMPLE_RATIO", "").strip()
    if not text:
        return DEFAULT_SAMPLE_RATIO
    problem = f"LANDAUER_TRACE_SAMPLE_RATIO must be a number from 0 to 1, got '{text}'"
    try:
        ratio = float(text)
    except ValueError as exc:
        raise ValueError(problem) from exc
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError(problem)
    return ratio


def create_provider() -> Optional[TracerProvider]:
    """
    Sets up recording and sending of spans. Returns None when tracing is off.

    Tracing is off when OTEL_EXPORTER_OTLP_ENDPOINT is not set, for example in unit tests or
    when the gateway runs without Docker.

    Sampling: the choice to record is made once, when a request starts, and all its spans follow
    it. A trace is therefore always complete or absent. The limit of this method is that a slow
    or refused request can be among those that are not recorded.
    """
    ratio = read_sample_ratio()
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip():
        logger.info("Tracing is off (OTEL_EXPORTER_OTLP_ENDPOINT is not set).")
        return None

    provider = TracerProvider(
        resource=Resource.create({"service.name": "landauer-gateway"}),
        sampler=ParentBased(TraceIdRatioBased(ratio)),
    )
    # The exporter reads the endpoint itself and adds the path /v1/traces to it.
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    logger.info("Tracing is on, recording %.1f%% of requests.", ratio * 100)
    return provider


class RequestTrace:
    """
    The trace of one request, from the moment it arrives until its last word is sent.

    The object travels with the request: the auth middleware creates it, the route uses it, and
    the queue carries it to the background worker that talks to the engine. Python normally
    passes trace information along by itself, but only inside one task. Here the worker is
    another task, so the trace is handed over explicitly.

    When tracing is off or the request was not picked, the same calls are made on empty spans
    that do nothing. The gateway code therefore needs no "if tracing" checks.
    """

    def __init__(self, tracer: Tracer, clock: Callable[[], float] = time.monotonic) -> None:
        """
        Starts the root span.

        Inputs:
        - tracer: Creates the spans. An OpenTelemetry tracer.
        - clock: Time source in seconds for time to first token, replaceable in tests.
        """
        self._tracer = tracer
        self._clock = clock
        self._root = tracer.start_span(ROOT_SPAN_NAME, kind=SpanKind.SERVER)
        self._context = trace.set_span_in_context(self._root)
        self._finished = False

    @property
    def trace_id(self) -> Optional[str]:
        """
        The id to search for in Jaeger, or None if this request is not recorded.

        None matters: writing down an id that Jaeger does not have would be a dead link.
        """
        span_context = self._root.get_span_context()
        if not span_context.trace_flags.sampled:
            return None
        return trace.format_trace_id(span_context.trace_id)

    def describe(self, **labels: Any) -> None:
        """Adds labels to the root span. Labels with the value None are left out."""
        _set_labels(self._root, labels)

    def start_stage(self, name: str, **labels: Any) -> Span:
        """
        Starts the span of a stage. The caller must end it with span.end().

        Use this when a stage starts in one function and ends in another. Otherwise use stage().
        """
        span = self._tracer.start_span(name, context=self._context)
        _set_labels(span, labels)
        return span

    @contextmanager
    def stage(self, name: str, **labels: Any) -> Iterator[Span]:
        """
        Times the code inside a "with" block as one stage.

        If the block raises an error, the span is marked as failed and the error continues
        unchanged. Only the type of the error is recorded, because its text can contain parts of
        a prompt.
        """
        span = self.start_stage(name, **labels)
        try:
            yield span
        except BaseException as exc:
            mark_failed(span, type(exc).__name__)
            raise
        finally:
            span.end()

    def refuse(self, span: Span, reason: str) -> None:
        """
        Notes that a stage stopped the request on purpose, such as a reached limit.

        The reason is written on the stage and on the root span. The root span makes it possible
        to search Jaeger for refused requests without opening each trace.
        """
        span.set_attribute("landauer.refused", True)
        span.set_attribute("landauer.refusal_reason", reason)
        self._root.set_attribute("landauer.refused_by", getattr(span, "name", "unknown"))
        self._root.set_attribute("landauer.refusal_reason", reason)

    def finish(self, status_code: int, failed: bool = False) -> None:
        """
        Ends the root span. Calling it again does nothing.

        A streamed answer calls this right before its last message, so that saving the answer
        in the cache afterwards is not counted as waiting time. TraceMiddleware calls it for
        every request as well, which covers all other ways a request can end.

        Inputs:
        - status_code: HTTP status that was sent to the client.
        - failed: True if the answer broke off. This can happen with status 200, because the
          status is sent before the first word.
        """
        if self._finished:
            return
        self._finished = True
        self._root.set_attribute("http.response.status_code", status_code)
        if failed or status_code >= 500:
            self._root.set_status(Status(StatusCode.ERROR))
        self._root.end()

    def start_engine(self, engine: str, max_tokens: int, prompt_tokens: int) -> "EngineSpan":
        """Starts the engine stage. See EngineSpan for what it records."""
        return EngineSpan(self, engine, max_tokens, prompt_tokens, self._clock)


class EngineSpan:
    """
    The span of the engine stage, labelled with the standard names for calls to a language model.

    The "gen_ai." names come from the OpenTelemetry GenAI conventions, so any tool that knows
    them can read these spans:
    - gen_ai.response.time_to_first_chunk: seconds from calling the engine to its first piece.
      The gateway's own TTFT metric is larger, because it also contains the earlier stages.
    - gen_ai.usage.output_tokens: number of streamed pieces, the same count telemetry stores.
    - gen_ai.usage.input_tokens: an ESTIMATE (characters / 4). The label
      landauer.input_tokens_estimated says so on every span.
    """

    def __init__(
        self,
        request_trace: RequestTrace,
        engine: str,
        max_tokens: int,
        prompt_tokens: int,
        clock: Callable[[], float],
    ) -> None:
        self._clock = clock
        self._started = clock()
        self._pieces = 0
        self._span = request_trace.start_stage(
            "engine",
            **{
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": engine,
                "gen_ai.request.max_tokens": max_tokens,
                "gen_ai.usage.input_tokens": prompt_tokens,
                "landauer.input_tokens_estimated": True,
            },
        )

    def mark_piece(self) -> None:
        """Counts one streamed piece. The first one also sets the time to first token."""
        if self._pieces == 0:
            waited = self._clock() - self._started
            self._span.set_attribute("gen_ai.response.time_to_first_chunk", waited)
        self._pieces += 1

    def end(self, error_type: Optional[str] = None) -> None:
        """Ends the span. error_type is the name of the error, or None if the engine finished."""
        self._span.set_attribute("gen_ai.usage.output_tokens", self._pieces)
        if error_type is not None:
            mark_failed(self._span, error_type)
        self._span.end()


def mark_failed(span: Span, error_type: str) -> None:
    """Marks a span as failed and records the type of the error, but never its text."""
    span.set_attribute("error.type", error_type)
    span.set_status(Status(StatusCode.ERROR))


def _set_labels(span: Span, labels: dict[str, Any]) -> None:
    """Sets every label that has a value. OpenTelemetry does not accept None."""
    for name, value in labels.items():
        if value is not None:
            span.set_attribute(name, value)


# Used where a request has no trace of its own, such as queue items made by a test.
UNTRACED = RequestTrace(trace.NoOpTracer())


class RequestTracer:
    """
    Creates one RequestTrace per request and closes everything when the gateway stops.

    Without a provider it uses OpenTelemetry's "no operation" tracer, whose spans do nothing.
    """

    def __init__(self, provider: Optional[TracerProvider]) -> None:
        self._provider = provider
        if provider is None:
            self._tracer: Tracer = trace.NoOpTracer()
        else:
            self._tracer = provider.get_tracer("landauer.gateway")

    def start_request(self) -> RequestTrace:
        """Starts the trace of a new request."""
        return RequestTrace(self._tracer)

    def shutdown(self) -> None:
        """Sends the spans that are still in memory. Blocks until that is done or timed out."""
        if self._provider is not None:
            self._provider.shutdown()


class TraceMiddleware:
    """
    Opens a trace when a chat request arrives and closes it when the response is complete.

    It must be the outermost middleware, so that the time spent on authentication is included.
    It is a plain ASGI middleware (it wraps the app's three basic arguments) and not one of
    FastAPI's "http" middlewares, because those run each response through an extra task, which
    would add delay to every request even with tracing off.

    What it leaves for the code further inside, in request.state:
    - trace: the RequestTrace of this request.
    - auth_span: the running "auth" stage. The authentication middleware ends it.

    Response header: X-Trace-Id is added when the request is recorded, so a client can report
    exactly which request was slow.
    """

    def __init__(self, app: Any, tracer: RequestTracer, method: str, path: str) -> None:
        """
        Inputs:
        - app: The next ASGI application.
        - tracer: Creates the traces.
        - method, path: The only route that is traced. Health checks and metrics are left out,
          because they run every few seconds and would bury the real requests.
        """
        self._app = app
        self._tracer = tracer
        self._method = method
        self._path = path

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        """Handles one connection. Requests to other routes pass through untouched."""
        is_traced_route = (
            scope["type"] == "http" and scope["method"] == self._method and scope["path"] == self._path
        )
        if not is_traced_route:
            await self._app(scope, receive, send)
            return

        request_trace = self._tracer.start_request()
        auth_span = request_trace.start_stage("auth")
        state = scope.setdefault("state", {})
        state["trace"] = request_trace
        state["auth_span"] = auth_span
        trace_id = request_trace.trace_id
        status_code = 500  # stays 500 if the app fails before it sends a status

        async def send_with_trace_id(message: Any) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                if auth_span.is_recording():
                    # Still running, so authentication answered the request itself.
                    request_trace.refuse(auth_span, "invalid_api_key")
                    auth_span.end()
                if trace_id is not None:
                    message["headers"] = [
                        *message.get("headers", []), (b"x-trace-id", trace_id.encode("ascii"))
                    ]
            await send(message)

        try:
            await self._app(scope, receive, send_with_trace_id)
        finally:
            request_trace.finish(status_code)
