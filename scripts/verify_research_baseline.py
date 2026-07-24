from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "0f2c103bc4c263193086d5426159cbe81ad28782"
IMMUTABLE_PATHS = (
    "docs/reports",
    "docs/release",
    "docs/progress",
    "scripts/verify_phase8_release.py",
    "scripts/verify_phase9_release.py",
    "scripts/verify_phase11_release.py",
    "scripts/verify_phase12_release.py",
)


def _run(args: list[str]) -> dict[str, Any]:
    result = subprocess.run(
        args,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "command": args,
        "returncode": result.returncode,
        "stdout_tail": result.stdout[-2000:],
        "stderr_tail": result.stderr[-2000:],
    }


def _tracked_data_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "*.json", "*.jsonl"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [ROOT / line for line in result.stdout.splitlines() if line]


def _validate_json_files() -> list[str]:
    errors: list[str] = []
    for path in _tracked_data_files():
        try:
            if path.suffix == ".jsonl":
                for number, line in enumerate(
                    path.read_text(encoding="utf-8").splitlines(), start=1
                ):
                    if line.strip():
                        json.loads(line)
            else:
                json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"{path.relative_to(ROOT)}: {exc}")
    return errors


def _validate_document_links() -> list[str]:
    errors: list[str] = []
    artifact_index = json.loads(
        (ROOT / "artifacts/index.json").read_text(encoding="utf-8")
    )
    indexed_artifacts = {
        item["repository_path"] for item in artifact_index["artifacts"]
    }
    link_pattern = re.compile(r"(?<!!)\[[^]]+\]\(([^)]+)\)")
    for path in sorted(ROOT.rglob("*.md")):
        if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        for target in link_pattern.findall(path.read_text(encoding="utf-8")):
            target = target.strip().split("#", 1)[0]
            if not target or "://" in target or target.startswith("mailto:"):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                try:
                    repository_path = resolved.relative_to(ROOT).as_posix()
                except ValueError:
                    repository_path = ""
                if repository_path not in indexed_artifacts:
                    errors.append(f"{path.relative_to(ROOT)} -> {target}")
    return errors


def verify() -> dict[str, Any]:
    tests = _run([sys.executable, "-m", "pytest", "-q", "-ra"])
    protocol = _run(
        [
            sys.executable,
            "scripts/verify_research_protocol.py",
            "--config",
            "configs/research/confirmatory_v1.yaml",
        ]
    )
    with tempfile.TemporaryDirectory(prefix="metaware-research-baseline-") as directory:
        demo_path = Path(directory) / "demo.json"
        demo = _run(
            [
                sys.executable,
                "scripts/run_phase11_demo.py",
                "--output",
                str(demo_path),
            ]
        )
        demo_valid = False
        if demo["returncode"] == 0 and demo_path.is_file():
            try:
                payload = json.loads(demo_path.read_text(encoding="utf-8"))
                demo_valid = (
                    payload.get("scenario_count") == payload.get("passed")
                    and payload.get("error_rate") == 0.0
                )
            except (OSError, json.JSONDecodeError):
                pass

    immutable = subprocess.run(
        ["git", "diff", "--name-only", BASELINE, "--", *IMMUTABLE_PATHS],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    changed_immutable = [line for line in immutable.stdout.splitlines() if line]
    json_errors = _validate_json_files()
    link_errors = _validate_document_links()
    gates = {
        "cpu_test_suite_passes": tests["returncode"] == 0,
        "research_protocol_valid": protocol["returncode"] == 0,
        "deterministic_demo_passes": demo_valid,
        "tracked_json_and_jsonl_valid": not json_errors,
        "documentation_links_valid": not link_errors,
        "phase0_to_phase12_evidence_unchanged": immutable.returncode == 0
        and not changed_immutable,
    }
    return {
        "status": "RESEARCH_BASELINE_VERIFIED" if all(gates.values()) else "RESEARCH_BASELINE_REJECTED",
        "all_gates_pass": all(gates.values()),
        "gates": gates,
        "diagnostics": {
            "changed_immutable_paths": changed_immutable,
            "json_errors": json_errors,
            "link_errors": link_errors,
            "tests": tests,
            "protocol": protocol,
            "demo": demo,
        },
    }


def main() -> None:
    report = verify()
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    raise SystemExit(0 if report["all_gates_pass"] else 1)


if __name__ == "__main__":
    main()
