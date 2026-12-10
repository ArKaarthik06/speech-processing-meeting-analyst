"""One small client for every LLM provider, always returning parsed JSON.

Providers
* ``ollama``  - local model (default ``qwen2.5:7b-instruct``). Meeting content never leaves
  the machine, which matters for administrative/HR discussions. Uses Ollama's native API
  so we can raise the context window (``num_ctx``) and enforce a JSON schema.
* ``openrouter`` / ``groq`` / ``openai`` - OpenAI-compatible cloud endpoints, selected by
  whichever API key is present in ``.env``.
* ``offline`` - no LLM; callers fall back to rule-based extraction.

``auto`` resolution order: LLM_PROVIDER env -> Ollama if reachable -> first cloud key found
-> offline.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Optional, Tuple

import httpx

from minutesai.config import LLM_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL

CLOUD = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "OPENROUTER_MODEL", "openai/gpt-4o-mini"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "GROQ_MODEL", "llama-3.3-70b-versatile"),
    "openai": (None, "OPENAI_API_KEY", "OPENAI_MODEL", "gpt-4o-mini"),
}


class LLMError(RuntimeError):
    pass


def ollama_available() -> bool:
    try:
        r = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        names = {m["name"] for m in r.json().get("models", [])}
        return OLLAMA_MODEL in names or f"{OLLAMA_MODEL}:latest" in names
    except Exception:
        return False


def resolve_provider(provider: Optional[str] = None) -> str:
    p = (provider or LLM_PROVIDER or "auto").lower()
    if p != "auto":
        return p
    if ollama_available():
        return "ollama"
    for name, (_, key_env, _, _) in CLOUD.items():
        if os.getenv(key_env):
            return name
    return "offline"


def parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def chat_json(
    system: str,
    user: str,
    provider: Optional[str] = None,
    schema: Optional[dict] = None,
    max_tokens: int = 3000,
    num_ctx: int = 24576,
    retries: int = 2,
) -> Tuple[dict, str]:
    """Return (parsed_json, provider_label). Raises LLMError after retries."""
    p = resolve_provider(provider)
    if p == "offline":
        raise LLMError("no LLM provider available")
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            if p == "ollama":
                r = httpx.post(
                    f"{OLLAMA_BASE_URL}/api/chat",
                    json={
                        "model": OLLAMA_MODEL,
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                        "stream": False,
                        "format": schema or "json",
                        "options": {"temperature": 0.1, "num_ctx": num_ctx, "num_predict": max_tokens},
                    },
                    timeout=900,
                )
                r.raise_for_status()
                return parse_json(r.json()["message"]["content"]), f"ollama:{OLLAMA_MODEL}"
            if p in CLOUD:
                from openai import OpenAI

                base, key_env, model_env, default_model = CLOUD[p]
                key = os.getenv(key_env)
                if not key:
                    raise LLMError(f"{key_env} is not set in .env")
                model = os.getenv(model_env, default_model)
                client = OpenAI(api_key=key, base_url=base) if base else OpenAI(api_key=key)
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=0.1,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
                return parse_json(resp.choices[0].message.content or "{}"), f"{p}:{model}"
            raise LLMError(f"unknown provider {p}")
        except LLMError:
            raise
        except Exception as exc:  # network, rate-limit, malformed JSON...
            last = exc
            time.sleep(2 * (attempt + 1))
    raise LLMError(f"{p} failed after {retries + 1} attempts: {last}")
