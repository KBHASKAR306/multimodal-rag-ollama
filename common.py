"""
Shared clients for Ollama local inference.

- client        : OpenAI-compat SDK  →  llama3.1:8b + nomic-embed-text
- ollama_chat() : Native /api/chat   →  gemma4:e2b

Known gemma4:e2b quirks (Ollama):
  1. OpenAI-compat /v1/chat/completions returns empty strings.
  2. think=True (default) uses all num_predict tokens for internal reasoning
     before emitting a response — disable with think=False.
"""
import json
from typing import Generator
import requests
from openai import OpenAI

_OLLAMA_BASE = "http://localhost:11434"

# OpenAI-compat client — stable for llama3.1:8b and nomic-embed-text
client = OpenAI(
    base_url=f"{_OLLAMA_BASE}/v1",
    api_key="ollama",
    timeout=180.0,
)


def ollama_chat(
    model: str,
    messages: list[dict],
    images: list[str] | None = None,   # raw base64 strings (no data-URL prefix)
    stream: bool = False,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    think: bool = False,               # keep False — thinking eats token budget silently
) -> str | Generator[str, None, None]:
    """
    Call Ollama /api/chat directly (native API).

    images: plain base64 strings injected into the last user message.
    stream=True  → generator yielding string tokens.
    stream=False → full response string.
    """
    payload_messages = [dict(m) for m in messages]

    if images:
        for msg in reversed(payload_messages):
            if msg["role"] == "user":
                msg["images"] = images
                break

    payload: dict = {
        "model": model,
        "messages": payload_messages,
        "stream": stream,
        "think": think,
        "options": {
            "num_predict": max(max_tokens, 512),   # floor prevents silent truncation
            "temperature": max(temperature, 0.1),  # 0.0 can cause empty outputs
        },
    }

    if stream:
        def _gen() -> Generator[str, None, None]:
            resp = requests.post(
                f"{_OLLAMA_BASE}/api/chat",
                json=payload,
                stream=True,
                timeout=300,
            )
            resp.raise_for_status()
            for raw in resp.iter_lines():
                if not raw:
                    continue
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                content = chunk.get("message", {}).get("content", "")
                if content:
                    yield content
                if chunk.get("done"):
                    break
        return _gen()
    else:
        resp = requests.post(
            f"{_OLLAMA_BASE}/api/chat",
            json=payload,
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "").strip()
