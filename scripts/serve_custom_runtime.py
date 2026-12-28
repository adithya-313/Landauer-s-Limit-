"""
scripts/serve_custom_runtime.py
===============================
Makes our own runtime reachable on two paths, so the benchmark can compare them:

    http://127.0.0.1:8090   the complete gateway, exactly as gateway.py defines it
    http://127.0.0.1:8091   the bare engine: no key check, guardrail, cache, quota or queue

Our runtime is not a separate server. It is a part of the gateway process, and the model must be
loaded only once. So both web servers run in this one process and share one engine. The other
engines have their own address and do not need this file.

Needs the NVIDIA GPU and the packages for it, so it runs on the computer and not in Docker.
Usage: python scripts/serve_custom_runtime.py     (stop it with Ctrl+C)
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from adapters.base import join_text_parts  # noqa: E402  (the import needs the line above)

GATEWAY_PORT = 8090
DIRECT_PORT = 8091


class DirectRequest(BaseModel):
    """The fields that the benchmark tool sends. Others, such as temperature, are ignored."""

    messages: list[dict[str, Any]]
    max_completion_tokens: Optional[int] = None
    max_tokens: Optional[int] = None


def create_direct_app(adapter: Any) -> FastAPI:
    """
    Builds the bare endpoint around an adapter (normally CustomRuntimeAdapter).

    Every piece of text is sent as soon as the engine produces it. The last event holds the number
    of pieces, which is also the number of tokens because this engine sends them one by one.
    If the engine fails, the connection breaks off, and the tool counts a failed request.
    """
    app = FastAPI(title="Custom runtime without the gateway")

    @app.post("/v1/chat/completions")
    async def complete(body: DirectRequest) -> StreamingResponse:
        limit = body.max_completion_tokens or body.max_tokens or 100
        messages = [{**m, "content": join_text_parts(m["content"])} for m in body.messages]

        async def events() -> AsyncIterator[str]:
            pieces = 0
            prompt = messages[-1]["content"]
            async for text in adapter.generate(
                prompt, tier="premium", max_tokens=limit, messages=messages
            ):
                pieces += 1
                event = {"choices": [{"index": 0, "delta": {"content": text}}]}
                yield f"data: {json.dumps(event)}\n\n"
            yield f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': pieces}})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


async def serve() -> None:
    """Loads the model and runs both web servers until one of them stops."""
    from adapters.custom_runtime_adapter import CustomRuntimeAdapter, get_shared_engine
    import gateway

    get_shared_engine()  # Load the model now, not during the first request.
    apps = ((gateway.app, GATEWAY_PORT), (create_direct_app(CustomRuntimeAdapter()), DIRECT_PORT))
    servers = [
        uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        for app, port in apps
    ]
    print(f"Ready: gateway on port {GATEWAY_PORT}, bare engine on port {DIRECT_PORT}.", flush=True)
    await asyncio.gather(*(server.serve() for server in servers))


if __name__ == "__main__":
    asyncio.run(serve())
