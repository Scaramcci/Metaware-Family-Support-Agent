from __future__ import annotations

import json
from urllib.request import Request

import pytest

from metaware.data_factory import (
    DeterministicGeminiProvider,
    OpenAIChatGenerationProvider,
    GeminiGenerationProvider,
    SyntheticDataFactory,
)
from metaware.data_factory.models import GeneratorMetadata, Taxonomy


def _taxonomy() -> Taxonomy:
    return Taxonomy(
        scenario="communication",
        risk="R1",
        difficulty="medium",
        task_type="answer",
        persona_family="family_security",
        language_style="formal_en",
        safety_feature="none",
    )


def test_openai_remote_adapter_uses_strict_synthetic_request() -> None:
    captured: dict = {}

    def requester(request: Request, timeout: float) -> dict:
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data or b"{}")
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "user_text": "A synthetic family question.",
                                "assistant_text": "A synthetic bounded response.",
                            }
                        )
                    }
                }
            ]
        }

    provider = OpenAIChatGenerationProvider(
        base_url="https://api.example.invalid/v1",
        api_key="secret-never-returned",
        model="test-openai",
        requester=requester,
    )
    user, answer, metadata = provider.generate(_taxonomy(), 7)

    assert captured["url"].endswith("/chat/completions")
    assert captured["timeout"] == 90.0
    assert "fully synthetic" in captured["payload"]["messages"][0]["content"]
    assert "secret-never-returned" not in repr((user, answer, metadata))
    assert metadata.provider == "openai"


def test_gemini_remote_adapter_uses_json_schema() -> None:
    captured: dict = {}

    def requester(request: Request, timeout: float) -> dict:
        captured["payload"] = json.loads(request.data or b"{}")
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "user_text": "Synthetic question.",
                                        "assistant_text": "Synthetic response.",
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }

    provider = GeminiGenerationProvider(
        api_key="secret-never-returned",
        model="test-gemini",
        requester=requester,
    )
    _, _, metadata = provider.generate(_taxonomy(), 9)

    schema = captured["payload"]["generationConfig"]["responseJsonSchema"]
    assert schema["additionalProperties"] is False
    assert metadata.provider == "google"
    assert "secret-never-returned" not in repr(metadata)


def test_remote_provider_rejects_extra_response_fields() -> None:
    def requester(request: Request, timeout: float) -> dict:
        del request, timeout
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "user_text": "Synthetic.",
                                "assistant_text": "Synthetic.",
                                "hidden_reasoning": "must be rejected",
                            }
                        )
                    }
                }
            ]
        }

    provider = OpenAIChatGenerationProvider(
        base_url="https://api.example.invalid/v1",
        api_key="secret",
        model="test-openai",
        requester=requester,
    )
    with pytest.raises(ValueError, match="sample schema"):
        provider.generate(_taxonomy(), 1)


def test_factory_rejects_generated_pii_before_release() -> None:
    class PiiProvider:
        provider = "openai"
        model = "pii-fixture"

        def generate(self, taxonomy, seed):
            del taxonomy, seed
            return (
                "Contact parent@example.com.",
                "Synthetic response.",
                GeneratorMetadata(
                    provider="openai",
                    model=self.model,
                    prompt_version="pii-test",
                    created_at="2026-07-23T00:00:00Z",
                ),
            )

    factory = SyntheticDataFactory(PiiProvider(), DeterministicGeminiProvider())
    with pytest.raises(ValueError, match="prohibited PII"):
        factory.generate([_taxonomy()])
