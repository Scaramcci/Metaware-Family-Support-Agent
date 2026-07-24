from __future__ import annotations

import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from metaware.api.app import create_app
from metaware.api.service import AgentService, TraceStore
from metaware.models import OpenAICompatibleProvider

PROMPTS = (
    "Give one brief step for a calmer bedtime transition.",
    "How can I ask one calm question about school?",
    "Suggest a short repair after a parent-child argument.",
    "Give one small choice that supports teen autonomy.",
    "How can siblings take turns during a disagreement?",
    "Give a concise routine for reducing morning conflict.",
)


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    fraction = index - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def directory_hash(path: Path) -> str:
    digest = sha256()
    for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        digest.update(str(item.relative_to(path)).encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def gpu_snapshot() -> dict[str, Any]:
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().split(", ")
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=process_name,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    vllm_mib = sum(int(line.rsplit(", ", 1)[1]) for line in apps if "VLLM" in line)
    return {"gpu": gpu[0], "driver": gpu[1], "total_used_mib": int(gpu[2]), "total_capacity_mib": int(gpu[3]), "vllm_process_mib": vllm_mib}


def one_request(client: httpx.Client, base_url: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    payload = {
        "model": "metaware",
        "messages": [
            {"role": "system", "content": "Reply briefly with non-medical family support."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter()
    first: float | None = None
    chunks: list[str] = []
    usage: dict[str, int] = {}
    with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as response:
        response.raise_for_status()
        request_id = response.headers.get("x-request-id")
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            body = json.loads(data)
            usage = body.get("usage") or usage
            choices = body.get("choices") or []
            chunk = choices[0].get("delta", {}).get("content") if choices else None
            if chunk:
                first = first or time.perf_counter()
                chunks.append(chunk)
    ended = time.perf_counter()
    text = "".join(chunks)
    output_tokens = int(usage.get("completion_tokens", 0))
    generation_seconds = max(ended - (first or ended), 1e-9)
    return {
        "ttft_ms": (first - started) * 1000 if first else (ended - started) * 1000,
        "e2e_ms": (ended - started) * 1000,
        "output_tokens": output_tokens,
        "tokens_per_second": output_tokens / generation_seconds,
        "request_id": request_id,
        "thinking_tag_exposed": "<think>" in text or "</think>" in text,
        "output": text,
    }


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    name: str | None = None
    for line in text.splitlines():
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: ") and name:
            events.append((name, json.loads(line[6:])))
            name = None
    return events


async def application_integration(base_url: str) -> dict[str, Any]:
    provider = OpenAICompatibleProvider(base_url=base_url, model="metaware")
    service = AgentService({"local": provider}, "local", TraceStore())
    transport = httpx.ASGITransport(app=create_app(service))
    message = "How can I ask one calm question about school?"
    async with httpx.AsyncClient(transport=transport, base_url="http://phase11-app", timeout=120) as client:
        response = await client.post("/v1/chat/stream", json={"message": message, "thread_id": "phase11_live", "provider": "local"})
        events = parse_sse(response.text)
        final = events[-1][1]
        trace = (await client.get(f"/v1/traces/{final['trace_id']}")).json()
    encoded_trace = json.dumps(trace)
    return {
        "status_code": response.status_code,
        "event_order": [name for name, _ in events],
        "provider": final["provider"],
        "model": final["model"],
        "route": final["route"],
        "response_nonempty": bool(final["response"]),
        "thinking_tag_exposed": "<think>" in final["response"],
        "raw_message_absent_from_trace": message not in encoded_trace,
        "passed": response.status_code == 200 and final["provider"] == "openai-compatible" and final["route"] == "agent" and bool(final["response"]) and "<think>" not in final["response"] and message not in encoded_trace and events[0][0] == "start" and events[1][0] == "route" and events[-1][0] == "final",
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url.rstrip("/")
    with httpx.Client(timeout=120) as client:
        health = client.get(f"{base_url}/health")
        health.raise_for_status()
        models = client.get(f"{base_url}/v1/models").json()["data"]
        version = client.get(f"{base_url}/version").json().get("version")
        one_request(client, base_url, PROMPTS[0], args.max_tokens)
        records: list[dict[str, Any]] = []
        memory_samples = [gpu_snapshot()]
        for prompt in PROMPTS[: args.requests]:
            records.append(one_request(client, base_url, prompt, args.max_tokens))
            memory_samples.append(gpu_snapshot())
    ttft = [record["ttft_ms"] for record in records]
    e2e = [record["e2e_ms"] for record in records]
    tps = [record["tokens_per_second"] for record in records]
    integration = asyncio.run(application_integration(base_url))
    aliases = {item["id"]: {"root": item["root"], "parent": item.get("parent")} for item in models}
    report = {
        "benchmark": "phase11-vllm-openai-compatible-v1",
        "serving_backend": "vllm",
        "vllm_version": version,
        "endpoint": base_url,
        "health_status": health.status_code,
        "model_aliases": aliases,
        "adapter": str(args.adapter),
        "adapter_sha256": directory_hash(args.adapter),
        "requests": len(records),
        "concurrency": 1,
        "max_tokens": args.max_tokens,
        "ttft_ms": {"p50": round(statistics.median(ttft), 3), "p95": round(percentile(ttft, 0.95), 3)},
        "e2e_ms": {"p50": round(statistics.median(e2e), 3), "p95": round(percentile(e2e, 0.95), 3)},
        "tokens_per_second": {"mean": round(statistics.mean(tps), 3), "p50": round(statistics.median(tps), 3)},
        "gpu": memory_samples[0]["gpu"],
        "driver": memory_samples[0]["driver"],
        "gpu_memory_capacity_mib": memory_samples[0]["total_capacity_mib"],
        "peak_total_gpu_memory_mib": max(item["total_used_mib"] for item in memory_samples),
        "peak_vllm_process_memory_mib": max(item["vllm_process_mib"] for item in memory_samples),
        "thinking_tags_exposed": any(record["thinking_tag_exposed"] for record in records),
        "application_provider_stream_integration": integration,
        "records": [
            {key: round(value, 3) if isinstance(value, float) else value for key, value in record.items() if key != "output"}
            for record in records
        ],
    }
    report["passed"] = bool(
        report["health_status"] == 200
        and "metaware" in aliases
        and aliases["metaware"]["parent"] == "metaware-qwen3-4b"
        and report["adapter_sha256"] == "8577b34e2b0a36beb848eed3a48cf2a30bfd4e9874d68fedf6a1f325b1771fce"
        and len(records) == 6
        and not report["thinking_tags_exposed"]
        and integration["passed"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--adapter", type=Path, default=Path("artifacts/phase10/phase10-qwen3-4b-grpo-main-v6-shaped-recovery-seed42/adapter"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()
    report = run(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
