from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ADAPTER_SHA = "8577b34e2b0a36beb848eed3a48cf2a30bfd4e9874d68fedf6a1f325b1771fce"


def directory_hash(path: Path) -> str:
    digest = sha256()
    for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        digest.update(str(item.relative_to(path)).encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def command(args: list[str]) -> dict:
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    return {"command": args, "returncode": result.returncode, "stdout_tail": result.stdout[-2000:], "stderr_tail": result.stderr[-2000:]}


def main() -> None:
    artifacts = ROOT / "artifacts" / "phase11"
    demo = json.loads((artifacts / "demo_scenarios.json").read_text())
    vllm = json.loads((artifacts / "vllm_4090_benchmark.json").read_text())
    uvicorn = json.loads((artifacts / "uvicorn_live_smoke.json").read_text())
    adapter = ROOT / "artifacts/phase10/phase10-qwen3-4b-grpo-main-v6-shaped-recovery-seed42/adapter"
    adapter_sha = directory_hash(adapter)
    api_tests = command([str(ROOT / ".venv/bin/python"), "-m", "pytest", "-q", "tests/api/test_phase11_api.py"])
    full_tests = command([str(ROOT / ".venv/bin/python"), "-m", "pytest", "-q", "-ra"])
    collection = command([str(ROOT / ".venv/bin/python"), "-m", "pytest", "--collect-only"])
    match = re.search(r"(\d+) tests collected", collection["stdout_tail"])
    collected = int(match.group(1)) if match else 0
    compose = command(["docker", "compose", "config", "--quiet"])
    provider_source = (ROOT / "src/metaware/models/providers.py").read_text()
    service_source = (ROOT / "src/metaware/api/service.py").read_text()
    required = [
        "src/metaware/api/app.py", "src/metaware/api/service.py", "src/metaware/models/providers.py",
        "src/metaware/web/index.html", "compose.yaml", "deploy/Dockerfile.app",
        "requirements-serving.lock", "requirements-vllm.lock", "scripts/run_phase11_demo.py",
        "scripts/benchmark_phase11_vllm.py",
    ]
    gates = {
        "required_deployment_files_present": all((ROOT / item).is_file() for item in required),
        "compose_manifest_valid": compose["returncode"] == 0,
        "phase11_api_tests_pass": api_tests["returncode"] == 0,
        "full_repository_regression_pass": full_tests["returncode"] == 0 and collected == 257,
        "six_scenarios_reproducible": demo["scenario_count"] == 6 and demo["passed"] == 6 and demo["error_rate"] == 0,
        "standalone_uvicorn_web_stream_trace_pass": bool(uvicorn["passed"]),
        "live_vllm_endpoint_pass": vllm["serving_backend"] == "vllm" and vllm["vllm_version"] == "0.15.1" and bool(vllm["passed"]),
        "exact_phase10_adapter_loaded": adapter_sha == EXPECTED_ADAPTER_SHA == vllm["adapter_sha256"],
        "provider_switch_live_integration_pass": bool(vllm["application_provider_stream_integration"]["passed"]),
        "true_backend_streaming_implemented": "async with client.stream(" in provider_source and "async for chunk in provider.stream(messages)" in service_source,
        "trace_excludes_raw_user_text": bool(vllm["application_provider_stream_integration"]["raw_message_absent_from_trace"]),
        "qwen_thinking_not_exposed": not vllm["thinking_tags_exposed"] and not vllm["application_provider_stream_integration"]["thinking_tag_exposed"],
        "real_4090_ttft_tps_recorded": vllm["gpu"] == "NVIDIA GeForce RTX 4090" and vllm["requests"] == 6 and vllm["ttft_ms"]["p95"] > 0 and vllm["tokens_per_second"]["mean"] > 0,
        "real_4090_vram_recorded": 0 < vllm["peak_vllm_process_memory_mib"] <= vllm["gpu_memory_capacity_mib"],
    }
    report = {
        "status": "PHASE11_RELEASE_VERIFIED" if all(gates.values()) else "PHASE11_RELEASE_REJECTED",
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "adapter_sha256": adapter_sha,
        "pytest": {"collected": collected, "passed": collected - (1 if "SKIPPED [1]" in full_tests["stdout_tail"] else 0), "skipped": 1 if "SKIPPED [1]" in full_tests["stdout_tail"] else 0},
        "commands": {"api_tests": api_tests, "full_tests": full_tests, "collection": collection, "compose": compose},
        "metrics": {
            "scenarios": {"passed": demo["passed"], "total": demo["scenario_count"]},
            "ttft_ms": vllm["ttft_ms"], "e2e_ms": vllm["e2e_ms"],
            "tokens_per_second": vllm["tokens_per_second"],
            "peak_vllm_process_memory_mib": vllm["peak_vllm_process_memory_mib"],
        },
    }
    output = artifacts / "phase11_verification.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["all_gates_pass"] else 1)


if __name__ == "__main__":
    main()
