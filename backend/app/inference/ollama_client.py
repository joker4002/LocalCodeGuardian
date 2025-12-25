from __future__ import annotations

import json
from typing import Any

import httpx

from ..core.errors import ModelServiceUnavailable


class OllamaClient:
    def __init__(self, base_url: str, timeout_s: float) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = httpx.Timeout(timeout_s)

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if options:
            payload["options"] = options

        url = f"{self._base_url}/chat"
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(url, json=payload)
        except httpx.ConnectError as exc:
            raise ModelServiceUnavailable(
                "Ollama service is not reachable at OLLAMA_BASE_URL"
            ) from exc

        if resp.status_code >= 400:
            raise RuntimeError(
                f"Ollama error {resp.status_code}: {resp.text[:2000]}"
            )

        data = resp.json()
        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError(
                f"Unexpected Ollama response: {json.dumps(data)[:2000]}"
            )
        return content
