"""
base.py
=======
PHASE 5 — Abstract Base Class for all Engine Adapters.

Every engine (local vLLM, llama.cpp, Colab T4, custom runtime) must
implement the two methods defined here. This lets the router treat all
engines uniformly regardless of their internal transport mechanism.
"""

from abc import ABC, abstractmethod
from typing import AsyncIterator, Dict, Any, Optional


def join_text_parts(content: Any) -> Any:
    """
    Turns the list form of a chat message into plain text.

    OpenAI allows two forms of "content": a text, or a list of parts such as
    [{"type": "text", "text": "Hi"}]. `vllm bench serve` sends the list form. The guardrail, the
    cache and the engines here work with plain text, so the parts are joined.

    Anything that is not a pure text list is returned unchanged. The caller checks for a string
    afterwards, so a picture is refused with a clear error and never silently dropped.
    """
    if not isinstance(content, list) or not content:
        return content
    texts = []
    for part in content:
        is_text = isinstance(part, dict) and part.get("type") == "text"
        if not is_text or not isinstance(part.get("text"), str):
            return content
        texts.append(part["text"])
    return "".join(texts)


def copy_client_settings(
    payload: Dict[str, Any], engine_options: Optional[Dict[str, Any]], names: Dict[str, str]
) -> None:
    """
    Adds the settings that the client chose to the request we are about to send to an engine.

    Engines use different names for the same setting, so `names` translates them. Example:
    engine_options {"max_tokens": 50} with names {"max_tokens": "num_predict"} adds
    {"num_predict": 50} to payload. A setting that the client did not choose is not added, so
    the engine keeps its own default.

    To pass on one more setting: collect it in gateway.engine_options_from() and add its name to
    the `names` of every adapter.
    """
    if not engine_options:
        return
    for our_name, engine_name in names.items():
        if our_name in engine_options:
            payload[engine_name] = engine_options[our_name]


# vLLM (local and on Colab) uses the OpenAI names, which are the same as ours.
OPENAI_SETTING_NAMES = {"max_tokens": "max_tokens", "temperature": "temperature"}


class BaseEngineAdapter(ABC):
    """
    Abstract base class that every engine adapter must implement.

    Two required methods:
      1. generate(prompt) — yields tokens as a string stream.
      2. health_check()   — returns a dict with status info.
    """

    @abstractmethod
    async def generate(self, prompt: str, tier: str = "free", max_tokens: int = 100, **kwargs) -> AsyncIterator[str]:
        """
        Stream generated tokens for the given prompt.

        Parameters
        ----------
        prompt : str
            The user prompt to generate tokens for.
        tier : str
            The requester's service tier (e.g. "free" or "premium").
            Used by engines that implement tier-aware behavior (e.g. custom_runtime
            for priority eviction). Most adapters (vLLM, llama.cpp, etc.) do not 
            implement tier-aware logic natively and will ignore this parameter. 
            The default exists so adapters that don't use tier-based logic remain 
            unaffected and don't need special-case handling in the router.

        Yields
        ------
        str
            Each yielded string is a token or chunk of the response.
        """
        raise NotImplementedError

    @abstractmethod
    async def health_check(self) -> Dict[str, Any]:
        """
        Return a snapshot of the engine's health.

        Returns
        -------
        dict
            Must include at least {"status": "ok"} or {"status": "degraded", "reason": "..."}.
        """
        raise NotImplementedError
