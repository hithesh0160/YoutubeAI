"""Small loopback-only Ollama client shared by local AI stages."""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class OllamaError(RuntimeError):
    """Raised when the local Ollama service or model is unavailable."""


def normalize_base_url(value: str | None = None) -> str:
    supplied = value or os.environ.get("YTAI_OLLAMA_BASE_URL") or "http://127.0.0.1:11435"
    if "://" not in supplied:
        supplied = "http://" + supplied
    parsed = urlparse(supplied)
    hostname = (parsed.hostname or "").lower()
    if hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0", "::"}:
        # Bind/wildcard addresses are never used as outbound destinations.
        target = "127.0.0.1" if hostname not in {"::1"} else "[::1]"
    else:
        raise OllamaError("Ollama must be reachable through a loopback address; external AI hosts are not allowed")
    if parsed.port is None:
        port = 11434
    else:
        port = parsed.port
    if not 1 <= port <= 65535:
        raise OllamaError("The Ollama port is invalid")
    return f"http://{target}:{port}"


class OllamaClient:
    def __init__(self, base_url: str | None = None, timeout: float = 180.0):
        self.base_url = normalize_base_url(base_url)
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _json_request(self, endpoint: str, payload: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method="POST" if data is not None else "GET",
        )
        try:
            with self._opener.open(request, timeout=timeout or self.timeout) as response:
                value = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[-1000:]
            raise OllamaError(f"Local Ollama returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaError(f"Could not reach local Ollama at {self.base_url}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise OllamaError("Local Ollama returned malformed JSON") from exc
        if not isinstance(value, dict):
            raise OllamaError("Local Ollama returned an unexpected response")
        if value.get("error"):
            raise OllamaError(f"Local Ollama error: {str(value['error'])[:1000]}")
        return value

    def tags(self) -> set[str]:
        response = self._json_request("/api/tags", timeout=15)
        models = response.get("models")
        if not isinstance(models, list):
            raise OllamaError("Local Ollama did not return its model list")
        return {str(item.get("name")) for item in models if isinstance(item, dict) and item.get("name")}

    def require_model(self, name: str) -> None:
        available = self.tags()
        aliases = {name, f"{name}:latest"} if ":" not in name else {name}
        if not aliases.intersection(available):
            raise OllamaError(f"Required local model is missing: {name}. Download it with `ollama pull {name}`.")

    def chat_json(
        self,
        model: str,
        prompt: str,
        *,
        image_path: Path | None = None,
        num_ctx: int = 4096,
        num_predict: int = 256,
        keep_alive: str | int = "0",
        temperature: float = 0.1,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        user_message: dict[str, Any] = {"role": "user", "content": prompt}
        if image_path is not None:
            try:
                user_message["images"] = [base64.b64encode(image_path.read_bytes()).decode("ascii")]
            except OSError as exc:
                raise OllamaError(f"Could not read the local frame {image_path.name}") from exc
        response = self._json_request(
            "/api/chat",
            {
                "model": model,
                "messages": [user_message],
                "format": schema or "json",
                "stream": False,
                "think": False,
                "keep_alive": keep_alive,
                "options": {
                    "num_ctx": num_ctx,
                    "num_predict": num_predict,
                    "temperature": temperature,
                    "num_thread": max(2, min(8, os.cpu_count() or 4)),
                },
            },
            timeout=self.timeout,
        )
        message = response.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            message_fields = ", ".join(sorted(message)) if isinstance(message, dict) else "missing message object"
            reason = str(response.get("done_reason", "unknown"))[:80]
            raise OllamaError(f"Local Ollama returned no final text (message fields: {message_fields}; done reason: {reason})")
        try:
            return parse_json_object(content)
        except OllamaError as exc:
            done_reason = str(response.get("done_reason", "unknown"))[:80]
            object_markers = "{" in content and "}" in content
            raise OllamaError(
                f"{exc} (finish={done_reason}, response_chars={len(content)}, has_object_markers={object_markers})"
            ) from exc

    def unload(self, model: str) -> None:
        # Sending an empty message with keep_alive=0 releases the model even after an exception.
        try:
            self._json_request(
                "/api/generate",
                {"model": model, "prompt": "", "stream": False, "keep_alive": 0},
                timeout=30,
            )
        except OllamaError:
            pass


def parse_json_object(content: str) -> dict[str, Any]:
    candidate = content.strip()
    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            raise OllamaError("The local model did not return a JSON object")
        try:
            value = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise OllamaError("The local model returned invalid JSON") from exc
    if not isinstance(value, dict):
        raise OllamaError("The local model response must be a JSON object")
    return value
