"""
gateway.py
==========
PHASE 2/3/4/5 — FastAPI Gateway with 64KB Memory Protection + CPU Guardrail
                 + Semantic Cache + Multi-Engine Router.

This script defines a FastAPI web server that acts as the API Gateway for the
Landauer's Limit project. It serves an OpenAI-compatible /v1/chat/completions
endpoint.

Execution layers (in order):
  1. Security middleware — reject payloads > 64 KB before reading a byte.
  2. Guardrail (Phase 3) — ONNX + FAISS prompt-injection detector with
     fail-open degradation on timeout/error.
  3. Semantic Cache (Phase 4) — FAISS dual-lock cache (entity + vector).
  4. Multi-Engine Router (Phase 5) — dispatches to vLLM, llama.cpp, Colab
     T4, or the custom runtime placeholder.  Uses StreamingResponse for
     token-by-token SSE output.
"""

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------
# FastAPI is our web framework. Pydantic defines the data shapes.
# StreamingResponse sends OpenAI-compatible SSE tokens to the client.
# JSONResponse lets us return custom payloads from the middleware.
# ---------------------------------------------------------------------------
import asyncio
import json
import logging
import os
import time
from typing import Annotated, Any, AsyncIterator, List, Literal, Optional
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, BeforeValidator, Field

# The CPU Guardrail (Phase 3) — ONNX + FAISS prompt-injection detector.
import guardrail as _guardrail_module
from guardrail import guardrail as _guardrail_instance

# The Semantic Cache (Phase 4) — FAISS IndexIDMap + LRU eviction cache.
from semantic_cache import semantic_cache as _cache_instance
from tenant_cache import TenantSemanticCache

_tenant_cache = TenantSemanticCache(_cache_instance)

# The Multi-Engine Router (Phase 5) — dispatches to vLLM, llama.cpp, Colab, etc.
from adapters.base import join_text_parts
from adapters.router import EngineRouter
from engine_config import default_config_path, load_engine_specs
from request_queue import RequestQueue

# Phase 7a — Admission control, GPU poller, circuit breaker.
from admission_controller import PREMIUM_QUEUE_SEMAPHORE, admit_request
from gpu_monitor import poll_gpu_metrics
from circuit_breaker import get_circuit_breaker

# Phase 9: Admin routes for live engine reload
from admin_routes import EngineAdmin, init_admin, router as admin_router
from payload_guard import check_payload_size
from pg_writer import PgEventWriter
from tenants import (
    _AUTH_ERROR_BYTES,
    default_tenants_path,
    get_cache_mode,
    get_tenant_context,
    load_admins,
    load_tenants,
    load_tenants_from_pg,
    make_api_key_middleware,
    validate_no_key_overlap,
)

# Phase 12: Pricing, Quotas, and Usage Metering
from pricing import PricingConfig, default_pricing_path, energy_cost, load_pricing
from tracing import (
    UNTRACED,
    EngineSpan,
    RequestTrace,
    RequestTracer,
    TraceMiddleware,
    create_provider,
    mark_failed,
)
from quota import QuotaManager, estimate_prompt_tokens
from metering import QuotaEventWriter, UsageEvent, UsageMeter, prepare_tenant_metrics

# Phase 9: Telemetry & Prometheus metrics
from telemetry import (
    JsonlEventWriter,
    StreamTimer,
    build_telemetry_event,
    dec_inflight,
    default_events_path,
    inc_inflight,
    metrics_router,
    observe_event,
    record_event_background,
)

# Phase 9 — Load engine specs and instantiate the global router from configuration.
# Fails loudly on import if configuration is missing or invalid.
_config_path = default_config_path()
_engine_specs = load_engine_specs(_config_path)
_router = EngineRouter.from_specs(_engine_specs)

# Phase 9: Global JSONL event writer
_events_writer = JsonlEventWriter(default_events_path())

# Phase 9: Global Postgres telemetry event writer
_pg_dsn = os.environ.get("LANDAUER_PG_DSN", "").strip()
_pg_writer = PgEventWriter(dsn=_pg_dsn if _pg_dsn else None)

# Phase 9: Authenticated tenant store
_tenants_path = default_tenants_path()
_tenant_store = load_tenants(_tenants_path)

# Phase 12: Authenticated admin store (always loaded from YAML)
_admin_store = load_admins(_tenants_path)
validate_no_key_overlap(_tenant_store, _admin_store)

# Phase 9: Opt-in Postgres tenant source configuration
_tenant_source = os.environ.get("LANDAUER_TENANT_SOURCE", "yaml").strip().lower()
if _tenant_source not in ("yaml", "postgres"):
    raise ValueError(
        f"Invalid LANDAUER_TENANT_SOURCE '{_tenant_source}'; must be 'yaml' or 'postgres'"
    )

# Create the global request queue (Phase 6a)
_request_queue = RequestQueue(max_size=50)

# Default maximum tokens for generation when omitted by the client.
# Matches the default of every adapter's generate() and the custom runtime's
# BatchEngine.submit, so the reservation equals the cap actually requested.
DEFAULT_MAX_TOKENS: int = 100

# Set up a logger so we can log guardrail degradation events.
logger = logging.getLogger("gateway")
logger.setLevel(logging.INFO)

# Phase 12: Global pricing configuration (must fail loudly if missing or invalid)
_pricing: PricingConfig = load_pricing(default_pricing_path())

# Phase 12: Global quota manager, usage meter, and refusal event writer
_quota = QuotaManager()
_meter = UsageMeter(_pg_writer)
_quota_events = QuotaEventWriter()


# DATA MODELS (Domain-Driven Design — Layer 1)
# ---------------------------------------------------------------------------
# These Pydantic classes define the exact shape of the OpenAI-compatible
# chat completion request and response. Every field is typed so FastAPI
# can validate incoming data automatically and return clear error messages.
# ---------------------------------------------------------------------------

class Message(BaseModel):
    """
    A single turn in a conversation.

    Attributes
    ----------
    role : str
        Either "user", "assistant", or "system".
    content : str
        The text of this turn.
    """
    role: Literal["user", "assistant", "system"]
    # Clients may also send a list of text parts. It is joined before the check for a string.
    content: Annotated[str, BeforeValidator(join_text_parts)]


class ChatCompletionRequest(BaseModel):
    """
    The expected shape of a POST /v1/chat/completions request body.

    This matches the OpenAI API specification so any OpenAI-compatible
    client library can talk to our gateway without modification.

    Attributes
    ----------
    model : str
        The model identifier (e.g. "gpt-4", "llama-3").
    messages : list[Message]
        The conversation history plus the latest user prompt.
    temperature : float | None
        Sampling temperature (0-2). Optional, defaults to 1.0.
    max_tokens : int | None
        Maximum tokens to generate. Optional.
    max_completion_tokens : int | None
        OpenAI's newer name for max_tokens. It wins if a client sends both.
    stream : bool | None
        Only matters for answers from the cache, see cached_answer_response().
    engine : str | None
        This gateway's own field. Standard tools do not know it and use `model` instead,
        see choose_engine().
    """
    model: str
    messages: List[Message]
    temperature: Optional[float] = Field(default=1.0, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    stream: Optional[bool] = None
    engine: Optional[str] = Field(
        default=None,
        description=(
            "Target engine: vllm_local, llamacpp_local, colab_cloud, "
            "or custom_runtime. If left out, a model field that holds an engine ID is "
            "used, otherwise vllm_local."
        ),
    )
    tier: Literal["free", "premium"] = Field(
        default="free",
        description="Priority tier for request execution."
    )


def choose_engine(request_body: ChatCompletionRequest) -> str:
    """
    Decides which engine a request asks for.

    Problem: tools written for the OpenAI API can only fill in "model", not our "engine" field.
    So an engine ID may also be given as the model name. The order is:
    1. "engine", if the client sent it.
    2. "model", if it is exactly the ID of an engine in config.yaml, such as "llamacpp_local".
    3. "vllm_local". Any other model name, such as "gpt-4", ends here, as it always did.

    The list of engines is read for every request, because an admin can add one while running.
    """
    if request_body.engine:
        return request_body.engine
    if request_body.model in _router.adapters:
        return request_body.model
    return "vllm_local"


def requested_token_limit(request_body: ChatCompletionRequest) -> Optional[int]:
    """Returns the answer length the client asked for, or None if it did not ask."""
    if request_body.max_completion_tokens is not None:
        return request_body.max_completion_tokens
    return request_body.max_tokens


def engine_options_from(request_body: ChatCompletionRequest) -> dict[str, Any]:
    """
    Collects the settings that the client itself chose, to be passed on to the engine.

    A setting the client left out is not included. The engine then keeps using its own default,
    so requests without these fields behave as before.

    Example: {"max_tokens": 128, "temperature": 0.0}, or {} if the client chose nothing.
    """
    options: dict[str, Any] = {}
    token_limit = requested_token_limit(request_body)
    if token_limit is not None:
        options["max_tokens"] = token_limit
    # The model fills in temperature 1.0 when it is missing, so its value alone cannot tell
    # whether the client sent it. model_fields_set lists only the fields that were really sent.
    if "temperature" in request_body.model_fields_set and request_body.temperature is not None:
        options["temperature"] = request_body.temperature
    return options


def cached_answer_response(
    cached_response: dict, headers: dict[str, str], wants_stream: bool
) -> Response:
    """
    Sends an answer from the cache in the format the client asked for.

    A client that sent "stream": true reads the answer as events ("data: ..." lines). Plain JSON
    looks empty to it: `vllm bench serve` would record a cached answer as zero words in 0 ms.
    So it gets the whole text as one event. Every other client gets JSON, as before.
    """
    if not wants_stream:
        return JSONResponse(status_code=200, content=cached_response, headers=headers)
    text = cached_response["choices"][0]["message"]["content"]
    event = {"choices": [{"delta": {"content": text}, "index": 0}]}
    body = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n"
    return Response(content=body, media_type="text/event-stream", headers=headers)


class Choice(BaseModel):
    """
    A single completion choice returned by the model.

    Attributes
    ----------
    index : int
        The position of this choice in the list.
    message : Message
        The assistant's response message.
    finish_reason : str
        Why the model stopped generating ("stop", "length", etc.).
    """
    index: int
    message: Message
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    """
    The full response returned by POST /v1/chat/completions.

    Follows the OpenAI schema so downstream consumers (like chatbots,
    evaluation scripts, etc.) can parse it without adaptation.
    """
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Optional[dict] = None


# ---------------------------------------------------------------------------
# APPLICATION SETUP
# ---------------------------------------------------------------------------
# Create the FastAPI app instance and register security and auth middlewares.
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Landauer's Limit — API Gateway",
    description=(
        "OpenAI-compatible chat completion gateway with "
        "built-in 64KB payload size protection."
    ),
    version="0.1.0",
)

# Register the payload-size middleware.
app.middleware("http")(check_payload_size)

# Register API-key authentication middleware.
# In Starlette, middleware registered LATER runs FIRST, ensuring authentication
# is the outermost layer and executes before payload size checks.
app.middleware("http")(make_api_key_middleware(_tenant_store, _admin_store))

# Phase 13: Tracing. Registered last, so it runs first and also measures authentication.
_request_tracer = RequestTracer(create_provider())
app.add_middleware(
    TraceMiddleware, tracer=_request_tracer, method="POST", path="/v1/chat/completions"
)

# Phase 9: Wire admin routes with EngineAdmin instance
_engine_admin = EngineAdmin(
    router=_router,
    specs=_engine_specs,
    config_path=_config_path,
)
init_admin(_engine_admin)
app.state.engine_admin = _engine_admin
app.include_router(admin_router)
app.include_router(metrics_router)


# ---------------------------------------------------------------------------
# LIFESPAN EVENT — Startup / Shutdown
# ---------------------------------------------------------------------------
# We use the modern lifespan context manager (replaces deprecated
# on_event("startup")). The guardrail is already initialised at import time;
# here we just log confirmation.
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def on_startup():
    """
    Confirm the guardrail is ready when the server starts.
    The guardrail initialises itself at module import time, so this is
    mostly a logging convenience.
    """
    logger.info(
        "Guardrail loaded. Timeout = %.0f ms, Threshold = %.2f",
        _guardrail_module.GUARDRAIL_TIMEOUT * 1000,
        _guardrail_module.SIMILARITY_THRESHOLD,
    )

    # Phase 7a-1 — Start GPU cache poller (100 ms interval).
    asyncio.create_task(poll_gpu_metrics(interval_seconds=0.1))
    logger.info("GPU cache metrics poller started (100 ms interval).")

    # Start the single background queue worker
    asyncio.create_task(queue_worker())

    # Phase 9: Initialize Postgres event writer
    await _pg_writer.start()
    if _pg_dsn:
        logger.info("Postgres dual-write enabled")
    else:
        logger.info("disabled (LANDAUER_PG_DSN unset)")

    # Phase 9: Opt-in Postgres tenant source
    if _tenant_source == "postgres":
        if not _pg_dsn:
            raise ValueError(
                "LANDAUER_TENANT_SOURCE is 'postgres' but LANDAUER_PG_DSN is not set"
            )
        target = _pg_writer._pool if _pg_writer._pool is not None else _pg_dsn
        pg_tenants = await load_tenants_from_pg(target)
        # Note: Admins are ALWAYS loaded from YAML (PostgreSQL does not store admin credentials).
        # We validate that loaded Postgres tenant keys do not collide with YAML admin keys.
        validate_no_key_overlap(pg_tenants, _admin_store)
        _tenant_store.replace_tenants(pg_tenants)
        logger.info("Loaded %d tenants from Postgres", len(pg_tenants))

    # Must run after the tenant list is final, so tenants from Postgres are included too.
    prepare_tenant_metrics(_tenant_store.tenant_ids(), _pricing.currency)


@app.on_event("shutdown")
async def on_shutdown():
    """
    Closes the Postgres event writer connection pool on server shutdown.
    """
    await _pg_writer.close()
    # Sends the last spans. This blocks, so it runs in a thread.
    await asyncio.to_thread(_request_tracer.shutdown)

async def _handle_request(item):
    """
    Takes exactly one user's question from the waiting line and manages its entire lifecycle.

    Phase 7a: runs admission control before routing. If rejected, drops a 429
    error event into the response queue. If rerouted, uses the alternate engine_id
    returned by the admission controller.

    Inputs:
    - item: A bundle of information about the user's request (their question, which model they want,
            and the specific mailbox where we should drop the answers).

    Returns:
    - Nothing directly. Instead, it drops the answer words into the user's mailbox as they are generated.

    Tracing: ends the "admission" stage that the route started (so it includes the time spent
    waiting in line), then records the "routing" and "engine" stages.
    """
    request_trace = item.request_trace if item.request_trace is not None else UNTRACED
    admission_span = item.admission_span
    if admission_span is None:
        admission_span = request_trace.start_stage("admission")
    engine_span: Optional[EngineSpan] = None
    holds_premium_slot = False
    try:
        admission_span.set_attribute("landauer.queue_wait_seconds", time.time() - item.enqueue_time)
        # --- Phase 7a: Admission control ---
        admission = await admit_request(
            request_id=item.request_id,
            tier=item.tier,
            engine_id=item.engine,
            queue_depth=_request_queue.queue.qsize(),
            kv_fragmentation=0.0,  # populated by KV manager when available
        )

        # "queue" means admission control gave this request one of the 10 premium places. It must
        # be given back in "finally" below. Otherwise, after 10 such requests, every later one
        # would wait 30 s and then be refused, until the gateway is restarted.
        holds_premium_slot = admission["decision"] == "queue"
        admission_span.set_attribute("landauer.admission_decision", admission["decision"])
        if admission["decision"] == "reject":
            request_trace.refuse(admission_span, admission["reason"])
            admission_span.end()
            # Return the 429 body as an error event so the streaming generator
            # can surface it to the HTTP client.
            await item.response_queue.put({
                "type": "error",
                "error": admission["response"]["error"]["message"],
                "status_code": 429,
            })
            return

        admission_span.end()

        # Use the (possibly rerouted) engine_id from the admission decision.
        effective_engine = admission["engine_id"]

        # --- Phase 7a: Circuit-breaker-wrapped routing ---
        # get_circuit_breaker returns the shared breaker for this engine.
        # For generator adapters we cannot wrap the whole async-for in cb.call(),
        # so we record success/failure around the iteration loop.
        with request_trace.stage("routing", **{
            "landauer.engine_requested": item.engine,
            "landauer.engine": effective_engine,
        }):
            cb = get_circuit_breaker(effective_engine)
            if cb.is_open():
                raise RuntimeError(f"CircuitBreaker OPEN for engine '{effective_engine}'")

        engine_span = request_trace.start_engine(
            effective_engine, item.max_tokens, estimate_prompt_tokens(item.messages)
        )
        try:
            async for token in _router.route_request(
                effective_engine, item.prompt, item.tier, item.max_tokens,
                getattr(item, "messages", None),
                engine_options=getattr(item, "engine_options", None),
            ):
                engine_span.mark_piece()
                await item.response_queue.put({"type": "token", "content": token})
            cb.record_success()
            engine_span.end()
        except Exception as exc:
            cb.record_failure()
            engine_span.end(error_type=type(exc).__name__)
            raise

        await item.response_queue.put({"type": "done"})

    except Exception as e:
        # If the engine crashes while answering, we don't want the web server to wait forever.
        # We drop a special error message into the mailbox so the user knows something broke.
        logger.error("Error processing request %s: %s", getattr(item, "request_id", "unknown"), e)
        _request_queue._log_event("error", getattr(item, "request_id", "unknown"), getattr(item, "tier", "unknown"))
        if 'item' in locals() and hasattr(item, 'response_queue'):
            await item.response_queue.put({"type": "error", "error": str(e)})
    finally:
        if holds_premium_slot:
            PREMIUM_QUEUE_SEMAPHORE.release()

async def queue_worker():
    """
    The main background worker that acts like a bouncer at a club.
    It runs endlessly, pulling the next person out of the waiting line and 
    assigning an assistant (_handle_request) to help them immediately, 
    before turning right back to pull the next person.
    """
    while True:
        try:
            # Pull the next person's question out of the waiting line. 
            # If the line is empty, it just waits here patiently until someone arrives.
            item = await _request_queue._get_next()
            
            # Instead of helping this person from start to finish itself (which would block the line),
            # it spawns an independent "assistant" task to handle this specific person concurrently.
            # This allows the bouncer to immediately turn back and pull the next person from the line.
            asyncio.create_task(_handle_request(item))
            
        except Exception as e:
            logger.error("Queue worker dispatch error: %s", e)


# ---------------------------------------------------------------------------
# API ROUTES (Domain-Driven Design — Layer 3)
# ---------------------------------------------------------------------------

@app.get("/health", tags=["system"])
async def health_check():
    """
    Simple health-check endpoint. Useful for load balancers and monitoring.
    """
    return {"status": "ok", "timestamp": int(time.time())}


@app.post("/v1/chat/completions", tags=["chat"])
async def create_chat_completion(
    request_body: ChatCompletionRequest,
    request: Request,
):
    """
    Chat completion endpoint with guardrail + semantic cache + multi-engine router.

    Execution order:
      1. Parse request body.
      2. guardrail.check(prompt) with timeout.
      3. If malicious -> HTTP 400 (Hard Halt).
      4. If TimeoutError/Exception -> degraded = True, proceed (fail-open).
      5. cache.check_cache(messages).
      6. Cache Hit -> HTTP 200 + X-Cache: HIT [+ X-Guardrail-Degraded].
      7. Cache Miss -> route to selected engine via StreamingResponse.
         Tokens are streamed as SSE.  After stream completes, the full
         response is inserted into the cache.
         Headers: X-Cache: MISS [+ X-Guardrail-Degraded].
    """
    stream_timer = StreamTimer()
    stream_timer.start()

    run_id = request.headers.get("x-run-id", "").strip() or "live"
    raw_agent = request.headers.get("x-agent-enabled", "").strip().lower()
    agent_enabled = raw_agent == "true"
    requested_engine = choose_engine(request_body)

    # Determine authoritative tenant tier and cache mode from authenticated request state
    tenant_id, effective_tier = get_tenant_context(request)
    cache_mode = get_cache_mode(request)

    request_trace: RequestTrace = request.state.trace
    trace_id = request_trace.trace_id
    request_trace.describe(**{
        "landauer.run_id": run_id,
        "landauer.tenant_id": tenant_id,
        "landauer.tier": effective_tier,
        "landauer.engine_requested": requested_engine,
    })
    if request_body.tier != effective_tier:
        logger.info(
            "Client requested tier '%s', but authoritative tenant tier is '%s'.",
            request_body.tier,
            effective_tier,
        )

    # --- Step 1: Parse / extract the last user message ---
    messages_dicts = [
        {"role": msg.role, "content": msg.content}
        for msg in request_body.messages
    ]

    last_user_message = ""
    has_system = False
    for msg in reversed(messages_dicts):
        if msg["role"] == "user" and not last_user_message:
            last_user_message = msg["content"]
        if msg["role"] == "system":
            has_system = True

    if not has_system:
        system_prompt = os.environ.get("SYSTEM_PROMPT", "")
        if system_prompt:
            messages_dicts.insert(0, {"role": "system", "content": system_prompt})

    if not last_user_message:
        return JSONResponse(
            status_code=400,
            content={"error": "No user message found in the request."},
        )

    # Track in-flight: inc landauer_inflight_requests when the route starts work
    # after validation; dec exactly once when the request ends.
    concurrency = inc_inflight()
    inflight_decremented = False

    def _safe_dec_inflight() -> None:
        nonlocal inflight_decremented
        if not inflight_decremented:
            dec_inflight()
            inflight_decremented = True

    # --- Step 2: Guardrail with fail-open ---
    degraded = False
    guardrail_span = request_trace.start_stage("guardrail")
    try:
        is_malicious, score = await asyncio.wait_for(
            asyncio.to_thread(_guardrail_instance.check, last_user_message),
            timeout=_guardrail_module.GUARDRAIL_TIMEOUT,
        )
        guardrail_span.set_attribute("landauer.guardrail.score", float(score))

        # Step 3: Malicious -> Hard Halt.
        if is_malicious:
            request_trace.refuse(guardrail_span, "prompt_injection")
            _safe_dec_inflight()
            return JSONResponse(
                status_code=400,
                content={
                    "error": "Prompt Injection Detected",
                    "similarity_score": round(score, 4),
                },
            )

    except asyncio.TimeoutError:
        # Phase 7a: Fail-closed — guardrail timed out, reject request.
        _safe_dec_inflight()
        request_trace.refuse(guardrail_span, "guardrail_timeout")
        logger.warning(
            "Guardrail timeout (%.0f ms) — rejecting for prompt: %.50s",
            _guardrail_module.GUARDRAIL_TIMEOUT * 1000,
            last_user_message,
        )
        from protective_actions import reject_request
        body = reject_request(reason="Guardrail CPU check exceeded SLA", tier=effective_tier)
        return JSONResponse(status_code=429, content=body)
    except Exception as exc:
        # Fail-open — any unexpected guardrail error, proceed degraded.
        logger.exception("Guardrail error — degrading.")
        degraded = True
        mark_failed(guardrail_span, type(exc).__name__)
    finally:
        guardrail_span.end()

    # --- Step 5: Check the semantic cache ---
    with request_trace.stage("cache", **{"landauer.cache.mode": cache_mode}) as cache_span:
        cached_response = await _tenant_cache.check(
            messages_dicts,
            tenant_id=tenant_id,
            cache_mode=cache_mode,
        )
        cache_span.set_attribute("landauer.cache.hit", cached_response is not None)

    # --- Step 6: Cache Hit — return immediately ---
    if cached_response is not None:
        headers = {"X-Cache": "HIT"}
        if degraded:
            headers["X-Guardrail-Degraded"] = "true"
        logger.info("Cache HIT for: %.50s", last_user_message)

        hit_duration_ms = stream_timer.elapsed_ms()
        prompt_estimate = estimate_prompt_tokens(messages_dicts)
        _meter.record(
            UsageEvent(
                run_id=run_id,
                tenant_id=tenant_id,
                engine=requested_engine,
                prompt_tokens=prompt_estimate,
                output_tokens=0,
                cache_hit=True,
                energy_cost=None,
                currency=None,
            )
        )
        hit_event = build_telemetry_event(
            run_id=run_id,
            engine=requested_engine,
            concurrency=concurrency,
            request_tier=effective_tier,
            agent_enabled=agent_enabled,
            cache_hit=True,
            ttft_ms=hit_duration_ms,
            outcome="ok",
            tenant_id=tenant_id,
            trace_id=trace_id,
        )
        observe_event(hit_event)
        record_event_background(_events_writer, hit_event, _pg_writer)
        _safe_dec_inflight()

        return cached_answer_response(
            cached_response, headers, wants_stream=request_body.stream is True
        )

    # --- Step 7: Cache Miss — route to selected engine, stream, cache ---
    # We build an async generator that:
    #   1. Streams SSE tokens to the client via StreamingResponse.
    #   2. Accumulates the full response text.
    #   3. After streaming completes, inserts the full response into the cache.
    # This keeps the cache populated for future hits without buffering the
    # entire response before sending the first token.

    tenant = _tenant_store.get(tenant_id)
    if tenant is None:
        # The tenant was removed between authentication and this point
        # (e.g. Postgres reload); serving it without limits would bypass quotas.
        logger.error("Authenticated tenant '%s' no longer found in tenant store", tenant_id)
        _safe_dec_inflight()
        return Response(
            content=_AUTH_ERROR_BYTES,
            status_code=401,
            media_type="application/json",
        )

    token_limit = requested_token_limit(request_body)
    if token_limit is not None:
        resolved_max_tokens = token_limit
    else:
        resolved_max_tokens = DEFAULT_MAX_TOKENS  # matches the default of every adapter's generate() and the custom runtime's BatchEngine.submit, so the reservation equals the cap actually requested

    with request_trace.stage("quota") as quota_span:
        prompt_estimate = estimate_prompt_tokens(messages_dicts)
        decision = _quota.check_and_reserve(tenant, prompt_estimate, resolved_max_tokens)
        if decision.reason is not None:
            request_trace.refuse(quota_span, decision.reason)
    if not decision.allowed:
        if decision.reason is None:
            raise RuntimeError("Quota refusal must carry a reason")
        _safe_dec_inflight()
        _quota_events.record_refusal(
            tenant_id=tenant.tenant_id,
            reason=decision.reason,
            requested_tokens=decision.requested_tokens,
            available_tokens=decision.available_tokens,
            spent_today=decision.spent_today,
            spend_cap=decision.spend_cap,
            tokens_per_minute=tenant.tokens_per_minute,
            trace_id=trace_id,
        )
        return Response(
            content=json.dumps({
                "error": {
                    "message": (
                        f"Tenant '{tenant.tenant_id}' exceeded "
                        f"{'token rate limit' if decision.reason == 'quota_tokens' else 'daily spend cap'}"
                    ),
                    "type": "quota_exceeded",
                    "code": 429,
                    "reason": decision.reason,
                }
            }),
            status_code=429,
            media_type="application/json",
        )

    # Build a per-request asyncio.Queue to receive tokens from the background worker.
    # This bridges the gap between the single background worker and this specific HTTP client.
    response_queue: asyncio.Queue[Any] = asyncio.Queue()

    # Ended by the worker in _handle_request, or below if there is no room in the queue.
    admission_span = request_trace.start_stage("admission")
    try:
        await _request_queue.enqueue(
            engine=requested_engine,
            prompt=last_user_message,
            tier=effective_tier,
            max_tokens=resolved_max_tokens,
            response_queue=response_queue,
            messages=messages_dicts,
            engine_options=engine_options_from(request_body),
            request_trace=request_trace,
            admission_span=admission_span,
        )
    except RuntimeError as e:
        request_trace.refuse(admission_span, "queue_full")
        admission_span.end()
        _safe_dec_inflight()
        _quota.settle(tenant, decision.reservation, actual_tokens=0, energy_cost=None)
        # The queue is full, gracefully reject the request immediately rather than blocking
        return JSONResponse(status_code=429, content={"error": str(e)})

    async def streaming_generator() -> AsyncIterator[str]:
        """
        Async generator that yields SSE-encoded tokens from the engine router
        and caches the completed response after the stream ends.
        """
        inc_inflight()
        full_content = ""
        stream_failed = False

        try:
            while True:
                msg = await response_queue.get()
                
                if msg["type"] == "done":
                    break
                elif msg["type"] == "error":
                    # Engine failure — stream an error token so the client sees it.
                    stream_failed = True
                    error_text = f" [Engine error: {msg['error']}] "
                    yield f"data: {json.dumps({'choices': [{'delta': {'content': error_text}, 'index': 0}]})}\n\n"
                    logger.error("Stream failed for engine '%s': %s", requested_engine, msg["error"])
                    break
                else:
                    token = msg["content"]
                    stream_timer.mark_token()
                    full_content += token
                    # Yield an OpenAI-compatible SSE delta chunk.
                    chunk = {
                        "choices": [
                            {
                                "delta": {"content": token},
                                "index": 0,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

        except BaseException:
            stream_failed = True
            raise
        finally:
            stream_timer.finish()
            output_tokens = stream_timer.token_count
            actual_tokens = prompt_estimate + output_tokens

            cost: Optional[float] = None
            duration_s = max(0.0, stream_timer.elapsed_ms() / 1000.0)
            try:
                cost = energy_cost(_pricing, requested_engine, duration_s)
            except ValueError as exc:
                logger.warning(
                    "Could not calculate energy cost for engine '%s': %s",
                    requested_engine,
                    exc,
                )
                cost = None

            _quota.settle(
                tenant,
                decision.reservation,
                actual_tokens=actual_tokens,
                energy_cost=cost,
            )

            _meter.record(
                UsageEvent(
                    run_id=run_id,
                    tenant_id=tenant.tenant_id,
                    engine=requested_engine,
                    prompt_tokens=prompt_estimate,
                    output_tokens=output_tokens,
                    cache_hit=False,
                    energy_cost=cost,
                    currency=_pricing.currency if cost is not None else None,
                )
            )

            miss_event = build_telemetry_event(
                run_id=run_id,
                engine=requested_engine,
                concurrency=concurrency,
                request_tier=effective_tier,
                agent_enabled=agent_enabled,
                cache_hit=False,
                timer=stream_timer,
                outcome="error" if stream_failed else "ok",
                tenant_id=tenant_id,
                trace_id=trace_id,
            )
            observe_event(miss_event)
            record_event_background(_events_writer, miss_event, _pg_writer)
            dec_inflight()

            # The answer is complete, so the trace ends here. Saving it in the cache comes later.
            request_trace.finish(status_code=200, failed=stream_failed)

            # Signal the end of the SSE stream.
            yield "data: [DONE]\n\n"

            # Cache the full response only if streaming succeeded.
            if not stream_failed and full_content:
                response = ChatCompletionResponse(
                    id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    object="chat.completion",
                    created=int(time.time()),
                    model=request_body.model,
                    choices=[
                        Choice(
                            index=0,
                            message=Message(role="assistant", content=full_content),
                            finish_reason="stop",
                        )
                    ],
                    usage={
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                )
                with request_trace.stage("cache_store"):
                    await _tenant_cache.insert(
                        messages_dicts,
                        response.model_dump(),
                        tenant_id=tenant_id,
                        cache_mode=cache_mode,
                    )
                logger.info(
                    "Cache inserted for engine='%s' (%d chars).",
                    requested_engine, len(full_content),
                )

    # Build the response headers.
    stream_headers = {"X-Cache": "BYPASS" if cache_mode == "off" else "MISS"}
    if degraded:
        stream_headers["X-Guardrail-Degraded"] = "true"

    _safe_dec_inflight()
    return StreamingResponse(
        streaming_generator(),
        media_type="text/event-stream",
        headers=stream_headers,
    )
