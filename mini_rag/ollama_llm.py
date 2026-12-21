"""Optional Ollama-backed LLM callable for mini-rag (stdlib urllib only)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request

DEFAULT_HOST = "http://127.0.0.1:11434"


def make_ollama_llm(model, host=DEFAULT_HOST, timeout=120):
    """Return a callable prompt -> answer text using Ollama's /api/chat."""
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a non-empty string")
    url = host.rstrip("/") + "/api/chat"

    def call(prompt):
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.1},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama request failed ({url}): {exc}")
        except json.JSONDecodeError:
            raise RuntimeError("Ollama returned invalid JSON")
        message = body.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Ollama response missing message.content")
        return content.strip()

    return call
