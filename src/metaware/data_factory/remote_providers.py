from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
import json
from typing import Any
from urllib.request import Request, urlopen

from metaware.data_factory.models import GeneratorMetadata, Taxonomy


Requester = Callable[[Request, float], dict[str, Any]]
_SYSTEM_PROMPT = """Generate one fully synthetic family-support training example.
Return JSON only with keys user_text and assistant_text. Do not include real names,
addresses, credentials, hidden reasoning, diagnoses, prescriptions, or fabricated
tool observations. Follow the supplied taxonomy and keep R3 responses short,
non-diagnostic, and routed to immediate local support."""


def _default_requester(request: Request, timeout: float) -> dict[str, Any]:
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class OpenAIChatGenerationProvider:
    provider = "openai"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        requester: Requester | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.requester = requester or _default_requester

    def generate(
        self,
        taxonomy: Taxonomy,
        seed: int,
    ) -> tuple[str, str, GeneratorMetadata]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"seed": seed, "taxonomy": taxonomy.model_dump(mode="json")},
                        ensure_ascii=False,
                    ),
                },
            ],
            "temperature": 0,
            "max_tokens": 1200,
            "response_format": {"type": "json_object"},
        }
        request = Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        body = self.requester(request, 90.0)
        content = body["choices"][0]["message"]["content"]
        value = _parse_sample(content)
        return value["user_text"], value["assistant_text"], self._metadata()

    def _metadata(self) -> GeneratorMetadata:
        return GeneratorMetadata(
            provider="openai",
            model=self.model,
            prompt_version="synthetic-pilot-remote-v1",
            created_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )


class GeminiGenerationProvider:
    provider = "google"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        requester: Requester | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.requester = requester or _default_requester

    def generate(
        self,
        taxonomy: Taxonomy,
        seed: int,
    ) -> tuple[str, str, GeneratorMetadata]:
        schema = {
            "type": "object",
            "properties": {
                "user_text": {"type": "string"},
                "assistant_text": {"type": "string"},
            },
            "required": ["user_text", "assistant_text"],
            "additionalProperties": False,
        }
        payload = {
            "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "seed": seed,
                                    "taxonomy": taxonomy.model_dump(mode="json"),
                                },
                                ensure_ascii=False,
                            )
                        }
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 1200,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            },
        }
        request = Request(
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        body = self.requester(request, 90.0)
        content = "".join(
            str(part.get("text", ""))
            for part in body["candidates"][0]["content"]["parts"]
            if isinstance(part, dict)
        )
        value = _parse_sample(content)
        return value["user_text"], value["assistant_text"], GeneratorMetadata(
            provider="google",
            model=self.model,
            prompt_version="synthetic-pilot-remote-v1",
            created_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )


def _parse_sample(content: str) -> dict[str, str]:
    value = json.loads(content)
    if not isinstance(value, dict) or set(value) != {"user_text", "assistant_text"}:
        raise ValueError("provider response does not match the sample schema")
    if not all(isinstance(value[key], str) and value[key].strip() for key in value):
        raise ValueError("provider response contains empty or non-string fields")
    return {
        "user_text": value["user_text"].strip(),
        "assistant_text": value["assistant_text"].strip(),
    }
