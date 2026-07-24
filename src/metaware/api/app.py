from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sse_starlette.sse import EventSourceResponse

from metaware.api.service import AgentService
from metaware.models import DeterministicDemoProvider, OpenAICompatibleProvider


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    message: str = Field(min_length=1, max_length=8000)
    thread_id: str = Field(min_length=3, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
    provider: str | None = None
    language: str = "en"


def build_service() -> AgentService:
    providers = {"deterministic": DeterministicDemoProvider()}
    endpoint = os.getenv("METAWARE_MODEL_BASE_URL")
    if endpoint:
        providers["local"] = OpenAICompatibleProvider(base_url=endpoint, model=os.getenv("METAWARE_MODEL_ID", "metaware-qwen3-4b"), api_key=os.getenv("METAWARE_MODEL_API_KEY", "local"))
    default = os.getenv("METAWARE_PROVIDER", "deterministic")
    return AgentService(providers, default)


def create_app(service: AgentService | None = None) -> FastAPI:
    service = service or build_service()
    app = FastAPI(title="Metaware Family Support Agent", version="1.0.0")
    app.state.agent_service = service

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "providers": sorted(service.providers), "default_provider": service.default_provider}

    @app.post("/v1/chat/stream")
    async def chat_stream(request: ChatRequest):
        if request.provider and request.provider not in service.providers:
            raise HTTPException(status_code=422, detail="unknown provider")
        async def events():
            async for item in service.stream(message=request.message, thread_id=request.thread_id, provider_name=request.provider, language=request.language):
                yield {"event": item.event, "data": json.dumps(item.data, ensure_ascii=False)}
        return EventSourceResponse(events())

    @app.get("/v1/traces/{trace_id}")
    async def trace(trace_id: str) -> dict:
        events = service.traces.get(trace_id)
        if not events:
            raise HTTPException(status_code=404, detail="trace not found")
        return {"trace_id": trace_id, "events": events}

    web = Path(__file__).resolve().parents[1] / "web" / "index.html"
    @app.get("/", response_class=FileResponse)
    async def index():
        return FileResponse(web)
    return app


app = create_app()
