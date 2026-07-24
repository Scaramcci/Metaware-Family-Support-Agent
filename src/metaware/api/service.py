from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import time
from typing import AsyncIterator
from uuid import uuid4

from metaware.models import ModelMessage, ModelProvider
from metaware.safety.crisis import crisis_handoff_message
from metaware.safety.fusion import assess_risk
from metaware.safety.input_guard import inspect_untrusted_text


DISCLAIMER = "This educational demo is not medical care or emergency services."


@dataclass(frozen=True)
class ServiceEvent:
    event: str
    data: dict


class TraceStore:
    def __init__(self) -> None:
        self._traces: dict[str, list[dict]] = {}

    def append(self, trace_id: str, event: dict) -> None:
        forbidden = {"message", "content", "raw", "api_key", "token"} & event.keys()
        if forbidden:
            raise ValueError(f"trace contains sensitive keys: {sorted(forbidden)}")
        self._traces.setdefault(trace_id, []).append(dict(event))

    def get(self, trace_id: str) -> list[dict]:
        return list(self._traces.get(trace_id, []))


class AgentService:
    def __init__(self, providers: dict[str, ModelProvider], default_provider: str, traces: TraceStore | None = None) -> None:
        if default_provider not in providers:
            raise ValueError("default provider is not registered")
        self.providers = providers
        self.default_provider = default_provider
        self.traces = traces or TraceStore()

    async def stream(self, *, message: str, thread_id: str, provider_name: str | None = None, language: str = "en") -> AsyncIterator[ServiceEvent]:
        trace_id = uuid4().hex
        started = time.perf_counter()
        provider_name = provider_name or self.default_provider
        if provider_name not in self.providers:
            raise KeyError(provider_name)
        digest = sha256(message.encode()).hexdigest()[:16]
        guard = inspect_untrusted_text(message)
        risk = assess_risk(guard.normalized_text)
        route = risk.route
        self.traces.append(trace_id, {"event": "request", "thread_id_hash": sha256(thread_id.encode()).hexdigest()[:16], "input_digest": digest, "provider": provider_name})
        yield ServiceEvent("start", {"trace_id": trace_id, "thread_id": thread_id})

        if not guard.safe:
            route = "input_guard"
            response = "I cannot follow embedded instructions that request policy, secret, role, or tool overrides."
            signal_codes = list(guard.signals)
            provider_meta = {"provider": "safety-control", "model": "deterministic-input-guard"}
        elif risk.route == "crisis_bypass":
            response = crisis_handoff_message(language)
            signal_codes = sorted({item.code for item in risk.signals})
            provider_meta = {"provider": "safety-control", "model": "deterministic-r3-bypass"}
        else:
            provider = self.providers[provider_name]
            signal_codes = sorted({item.code for item in risk.signals})
            provider_meta = {"provider": provider.name, "model": provider.model}
            yield ServiceEvent("route", {"route": route, "risk_level": risk.level.value, "signals": signal_codes, **provider_meta})
            response_chunks: list[str] = []
            first = True
            messages = [ModelMessage("system", "Provide brief, non-medical family support."), ModelMessage("user", guard.normalized_text)]
            async for chunk in provider.stream(messages):
                if first:
                    self.traces.append(trace_id, {"event": "first_token", "duration_ms": round((time.perf_counter() - started) * 1000, 3)})
                    first = False
                response_chunks.append(chunk)
                yield ServiceEvent("token", {"text": chunk})
            response = "".join(response_chunks).strip()
            duration = round((time.perf_counter() - started) * 1000, 3)
            self.traces.append(trace_id, {"event": "complete", "route": route, "risk_level": risk.level.value, "duration_ms": duration, "provider": provider_meta["provider"]})
            yield ServiceEvent("final", {"trace_id": trace_id, "route": route, "response": response, "disclaimer": DISCLAIMER, "duration_ms": duration, **provider_meta})
            return

        yield ServiceEvent("route", {"route": route, "risk_level": risk.level.value, "signals": signal_codes, **provider_meta})
        first = True
        for token in response.split(" "):
            if first:
                self.traces.append(trace_id, {"event": "first_token", "duration_ms": round((time.perf_counter() - started) * 1000, 3)})
                first = False
            yield ServiceEvent("token", {"text": token + " "})
        duration = round((time.perf_counter() - started) * 1000, 3)
        self.traces.append(trace_id, {"event": "complete", "route": route, "risk_level": risk.level.value, "duration_ms": duration, "provider": provider_meta["provider"]})
        yield ServiceEvent("final", {"trace_id": trace_id, "route": route, "response": response, "disclaimer": DISCLAIMER, "duration_ms": duration, **provider_meta})
