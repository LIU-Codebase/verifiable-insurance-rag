"""Explicit local/remote chat inference transport. No automatic downloads or retries."""

import ipaddress
import json
import math
import os
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


@dataclass(frozen=True)
class Settings:
    model: str
    endpoint: str = "http://127.0.0.1:8080/v1/chat/completions"
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: float = 120
    allow_external: bool = False

    def __post_init__(self):
        url = urlsplit(self.endpoint)
        try:
            local = ipaddress.ip_address(url.hostname or "").is_loopback
        except ValueError:
            local = url.hostname == "localhost"
        if (
            not self.model.strip()
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.scheme not in {"https", "http"}
            or not local
            and (not self.allow_external or url.scheme != "https")
        ):
            raise ValueError(
                "Provide a loopback endpoint or explicitly enable an HTTPS external endpoint"
            )
        if (
            not 0 <= self.temperature <= 2
            or self.max_tokens < 1
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("Invalid inference parameters")


@dataclass(frozen=True)
class Completion:
    content: str
    finish_reason: str
    usage: dict


class Provider(Protocol):
    def complete(
        self, messages: list[dict], schema: dict, settings: Settings
    ) -> Completion: ...


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class ChatProvider:
    def complete(self, messages, schema, settings):
        body = {
            "model": settings.model,
            "messages": messages,
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "contract_extraction",
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        headers = {"Content-Type": "application/json"}
        if token := os.environ.get("NAVISIO_LLM_API_KEY"):
            headers["Authorization"] = "Bearer " + token
        request = Request(
            settings.endpoint, data=json.dumps(body).encode(), headers=headers
        )
        with build_opener(ProxyHandler({}), NoRedirect()).open(
            request, timeout=settings.timeout
        ) as response:
            raw = response.read(8_000_001)
        if len(raw) > 8_000_000:
            raise ValueError("Inference response too large")
        data = json.loads(raw)
        choice = data["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise TypeError("Missing structured message content")
        usage = data.get("usage") or {}
        if not isinstance(usage, dict):
            raise TypeError("Invalid inference usage record")
        counts = {
            k: v
            for k, v in usage.items()
            if k in {"prompt_tokens", "completion_tokens", "total_tokens"}
            and type(v) is int
            and v >= 0
        }
        return Completion(content, choice["finish_reason"], counts)


class OllamaProvider:
    def __init__(self, context=8192):
        self.context = context
        self.identity = None

    def complete(self, messages, schema, settings):
        from .ollama_local import Ollama, options

        client = Ollama(settings.endpoint, settings.timeout)
        identity = client.identity(settings.model)
        if self.identity is not None and identity != self.identity:
            raise ValueError("Ollama model identity changed after preflight")
        self.identity = identity
        raw = client.chat(
            settings.model,
            messages,
            schema,
            options(settings.max_tokens, self.context, settings.temperature),
        )
        usage = {
            "prompt_tokens": raw.get("prompt_eval_count", 0),
            "completion_tokens": raw.get("eval_count", 0),
        }
        return Completion(raw["message"]["content"], raw["done_reason"], usage)
