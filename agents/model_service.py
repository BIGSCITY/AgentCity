"""OpenAI-compatible model service used by GLM-based paper analysis."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import requests


@dataclass(frozen=True)
class ModelService:
    base_url: str
    api_key: str = field(repr=False)
    model: str
    timeout: int

    @classmethod
    def configured(cls, model: str, timeout: int) -> ModelService:
        base = os.getenv("AGENTCITY_LLM_BASE_URL", "").strip().rstrip("/")
        key = os.getenv("AGENTCITY_LLM_API_KEY", "").strip()
        url = urlsplit(base)
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment or not key:
            raise ValueError("Set AGENTCITY_LLM_BASE_URL to an HTTPS endpoint and AGENTCITY_LLM_API_KEY.")
        return cls(base, key, model, timeout)

    def request_json(self, instructions: str, context: str, *, max_tokens: int = 14000) -> dict:
        endpoint = self.base_url
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        try:
            response = requests.post(
                endpoint,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": instructions},
                        {"role": "user", "content": context},
                    ],
                    "max_tokens": max_tokens,
                },
                timeout=(20, self.timeout),
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Model service request failed ({type(exc).__name__}).") from None
        if response.status_code != 200:
            raise RuntimeError(f"Model service returned HTTP {response.status_code}.")
        try:
            reply = response.json()["choices"][0]
            content = reply["message"].get("content")
            if not isinstance(content, str) or not content.strip() or reply.get("finish_reason") == "length":
                raise ValueError
            content = content.strip()
            if content.startswith(chr(96) * 3) and content.endswith(chr(96) * 3):
                content = content.split("\n", 1)[1][:-3].strip()
            payload = json.loads(content)
        except (ValueError, KeyError, IndexError, AttributeError, TypeError):
            raise RuntimeError("Model service did not return a complete JSON result.") from None
        if not isinstance(payload, dict):
            raise RuntimeError("The model service result was not a JSON object.")
        return payload
