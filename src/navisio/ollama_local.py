"""Loopback-only Ollama client, shared with the portable Colab pilot."""

import json
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

MODEL = "qwen2.5:7b-instruct-q4_K_M"
MODEL_DIGEST = "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"
BASE = "http://127.0.0.1:11434"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class Ollama:
    def __init__(self, base=BASE, timeout=180):
        url = urlsplit(base)
        if (
            url.scheme != "http"
            or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.username is not None
            or url.password is not None
            or url.path.rstrip("/")
            or url.query
            or url.fragment
        ):
            raise ValueError("Ollama requires a loopback HTTP origin")
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def api(self, route, payload=None):
        data = (
            None if payload is None else json.dumps(payload, allow_nan=False).encode()
        )
        request = Request(
            self.base + "/api/" + route,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                raw = response.read(8_000_001)
        except HTTPError as exc:
            detail = exc.read(2048).decode(errors="replace")
            raise ValueError(f"Ollama {route} HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ValueError(f"Ollama {route} failed at {self.base}: {exc}") from exc
        if len(raw) > 8_000_000:
            raise ValueError("Ollama response too large")
        result = json.loads(raw)
        if not isinstance(result, dict) or result.get("error"):
            raise ValueError(f"Invalid Ollama {route} reply: {str(result)[:512]}")
        return result

    def identity(self, model):
        show = self.api("show", {"model": model})
        details = show.get("details", {})
        if (
            show.get("remote_model")
            or show.get("remote_host")
            or details.get("format") != "gguf"
        ):
            raise ValueError("Select an installed local GGUF model")
        tag = next(
            (
                t
                for t in self.api("tags")["models"]
                if t["name"] in {model, model + ":latest"}
            ),
            None,
        )
        if not tag or not re.fullmatch("[a-f0-9]{64}", tag["digest"]):
            raise ValueError(f"Missing local model digest for {model}")
        if model == MODEL and (
            tag["digest"] != MODEL_DIGEST or details["quantization_level"] != "Q4_K_M"
        ):
            raise ValueError("Default model differs from the pinned Q4_K_M manifest")
        return {
            "model": model,
            "digest": tag["digest"],
            "details": details,
            "version": self.api("version")["version"],
        }

    def chat(self, model, messages, schema, options):
        payload = {
            "model": model,
            "messages": messages,
            "options": options,
            "stream": False,
        }
        if schema is not None:
            payload["format"] = schema
        response = self.api("chat", payload)
        if (
            response.get("done") is not True
            or not response.get("done_reason")
            or not isinstance(response.get("message", {}).get("content"), str)
            or response.get("model") not in {model, model + ":latest"}
        ):
            raise ValueError("Unexpected or incomplete Ollama chat envelope")
        return response


def options(limit, context=8192, temperature=0):
    if not 0 < limit < context:
        raise ValueError("Expected a bounded output smaller than the context")
    return {
        "num_ctx": context,
        "num_predict": limit,
        "temperature": temperature,
        "seed": 0,
    }
