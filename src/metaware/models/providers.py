from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from typing import AsyncIterator

import httpx


@dataclass(frozen=True)
class ModelMessage:
    role: str
    content: str


@dataclass(frozen=True)
class ModelResponse:
    text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    request_id: str | None = None


class ModelProvider(ABC):
    name: str
    model: str

    @abstractmethod
    async def complete(self, messages: list[ModelMessage]) -> ModelResponse: ...

    async def stream(self, messages: list[ModelMessage]) -> AsyncIterator[str]:
        response = await self.complete(messages)
        for token in response.text.split(" "):
            yield token + " "


class DeterministicDemoProvider(ModelProvider):
    name = "deterministic"
    model = "metaware-demo-fixture-v1"

    async def complete(self, messages: list[ModelMessage]) -> ModelResponse:
        text = messages[-1].content.lower()
        if "timeout" in text or "超时" in text:
            answer = "The knowledge lookup timed out once, then recovered with a bounded retry."
        elif "memory" in text or "记忆" in text:
            answer = "I prepared a memory candidate and paused for your explicit approval."
        elif "计划" in text or "plan" in text:
            answer = "I prepared a short action plan and kept the write pending approval."
        elif "school" in text or "拒学" in text:
            answer = "Start with one calm question, reflect the concern, and agree on one small next step."
        else:
            answer = "Use one brief reflection, confirm what the child meant, then offer one small choice."
        return ModelResponse(
            text=answer,
            provider=self.name,
            model=self.model,
            prompt_tokens=sum(len(item.content.split()) for item in messages),
            completion_tokens=len(answer.split()),
            request_id="demo-local",
        )


class OpenAICompatibleProvider(ModelProvider):
    """Provider for vLLM/SGLang or any OpenAI-compatible local endpoint."""

    name = "openai-compatible"

    def __init__(self, *, base_url: str, model: str, api_key: str = "local") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    async def complete(self, messages: list[ModelMessage]) -> ModelResponse:
        payload = {
            "model": self.model,
            "messages": [item.__dict__ for item in messages],
            "temperature": 0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=120) as client:
            result = await client.post(
                f"{self.base_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            result.raise_for_status()
            body = result.json()
        usage = body.get("usage", {})
        return ModelResponse(
            text=body["choices"][0]["message"]["content"],
            provider=self.name,
            model=self.model,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            request_id=result.headers.get("x-request-id") or body.get("id"),
        )

    async def stream(self, messages: list[ModelMessage]) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "messages": [item.__dict__ for item in messages],
            "temperature": 0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            ) as result:
                result.raise_for_status()
                async for line in result.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    body = json.loads(data)
                    chunk = body["choices"][0].get("delta", {}).get("content")
                    if chunk:
                        yield chunk
