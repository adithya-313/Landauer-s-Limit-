"""
scripts/serve_fp16_reference.py
===============================
Serves the unquantized weights ("fp16": every number of the model has 16 bits) of
Qwen2.5-1.5B-Instruct, as the baseline that the quantized engines are compared with.

Why not vLLM: it reserves more memory than the 6 GB GPU has for these weights. The transformers
library needs about 3.5 GB. It is slow, but for the quality of an answer speed does not matter.

It listens on the address where the gateway expects the engine "colab_cloud", and speaks the same
language as vLLM. So the questions go through the gateway like for every other engine:

    GET  /v1/models             "are you ready?"
    GET  /version               version of the transformers library
    POST /v1/chat/completions   an answer, one event per token
    POST /v1/completions        the probability of every token of a given text, for the perplexity

scripts/run_evaluation.py starts and stops it. By hand: python scripts/serve_fp16_reference.py
Next file to read: adapters/colab_adapter.py, which sends the gateway's requests here.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import sys
import threading
from typing import Any, Protocol

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eval_config import load_evaluation_config  # noqa: E402  (the import needs the line above)


class ChatRequest(BaseModel):
    """The fields that the gateway sends. The temperature is ignored: this server is always greedy."""

    messages: list[dict[str, str]]
    max_tokens: int = 100


class CompletionRequest(BaseModel):
    """A text whose tokens should be rated."""

    prompt: str


class TextModel(Protocol):
    """What the web server needs from a model. The tests use a small fake instead of the real one."""

    version: str

    def answer(self, messages: list[dict[str, str]], max_tokens: int) -> list[str]:
        """Returns the answer in pieces, one per token."""

    def token_logprobs(self, text: str) -> list[tuple[int, float]]:
        """Returns (token ID, logarithm of its probability) for every token except the first."""


class TransformersModel:
    """The real model on the GPU."""

    def __init__(self, model_id: str) -> None:
        """Checks the hashes of the model files and loads them. Needs the GPU packages."""
        import torch
        import transformers

        from runtime_core.batch_engine import resolve_and_verify_model

        revision = resolve_and_verify_model(model_id)
        self.version = f"transformers {transformers.__version__}, torch {torch.__version__}"
        self._torch = torch
        self._tokenizer: Any = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
        model: Any = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=torch.float16
        )
        self._model: Any = model.to("cuda").eval()

    def answer(self, messages: list[dict[str, str]], max_tokens: int) -> list[str]:
        """
        Writes an answer, always with the most likely next token ("greedy").

        repetition_penalty=1.0 and None for the others turn off the model's own settings, which would
        change the choice of tokens. drift_eval.py made the reference answers of Phase 8 the same way.
        """
        inputs = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to("cuda")
        with self._torch.no_grad():
            output = self._model.generate(
                **inputs, do_sample=False, max_new_tokens=max_tokens, repetition_penalty=1.0,
                temperature=None, top_p=None, top_k=None, pad_token_id=self._tokenizer.eos_token_id,
            )
        prompt_length = inputs["input_ids"].shape[1]
        token_ids = output[0, prompt_length:].tolist()
        return split_into_pieces(
            token_ids, lambda ids: self._tokenizer.decode(ids, skip_special_tokens=True)
        )

    def token_logprobs(self, text: str) -> list[tuple[int, float]]:
        """
        Rates a given text. The model reads all of it once, and at every position it says how
        probable each possible next token is. We look up the one that really comes next.

        The first token has nothing before it, so it gets no value.
        """
        token_ids = self._tokenizer(text, return_tensors="pt")["input_ids"].to("cuda")
        with self._torch.no_grad():
            scores = self._model(input_ids=token_ids).logits[0, :-1].float()
        logprobs = self._torch.log_softmax(scores, dim=-1)
        next_ids = token_ids[0, 1:]
        chosen = logprobs.gather(1, next_ids.unsqueeze(1)).squeeze(1)
        return list(zip(next_ids.tolist(), chosen.tolist()))


def split_into_pieces(token_ids: list[int], decode: Any) -> list[str]:
    """
    Returns the text that every token adds.

    A character like an emoji can consist of several tokens. Until it is complete, decode() returns
    a replacement character (U+FFFD) at the end. Then we wait for the next token.
    """
    pieces: list[str] = []
    shown = ""
    for count in range(1, len(token_ids) + 1):
        text = decode(token_ids[:count])
        is_last = count == len(token_ids)
        if text.endswith("\ufffd") and not is_last:
            continue
        pieces.append(text[len(shown):])
        shown = text
    return [piece for piece in pieces if piece]


def create_app(model: TextModel, model_id: str) -> FastAPI:
    """Builds the web server around a model."""
    app = FastAPI(title="fp16 reference")
    one_at_a_time = threading.Lock()  # Two answers at once would need more memory than there is.

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": model_id, "object": "model"}]}

    @app.get("/version")
    def show_version() -> dict[str, str]:
        return {"version": model.version}

    @app.post("/v1/chat/completions")
    def complete_chat(body: ChatRequest) -> StreamingResponse:
        with one_at_a_time:
            pieces = model.answer(body.messages, body.max_tokens)

        def events() -> Iterator[str]:
            for piece in pieces:
                event = {"choices": [{"index": 0, "delta": {"content": piece}}]}
                yield f"data: {json.dumps(event)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/v1/completions")
    def rate_text(body: CompletionRequest) -> dict[str, Any]:
        """The answer has the form of vLLM: null for the first token, then one entry per token."""
        with one_at_a_time:
            rated = model.token_logprobs(body.prompt)
        entries: list[Any] = [None]
        entries += [{str(token_id): {"logprob": logprob}} for token_id, logprob in rated]
        return {"choices": [{"index": 0, "text": "", "prompt_logprobs": entries}]}

    return app


def main() -> None:
    """Loads the model and serves it until it is stopped."""
    settings = load_evaluation_config().fp16_server
    app = create_app(TransformersModel(settings.model), settings.model)
    uvicorn.run(app, host="127.0.0.1", port=settings.port, log_level="warning")


if __name__ == "__main__":
    main()
