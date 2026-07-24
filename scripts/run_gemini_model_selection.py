from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
import json
from pathlib import Path
import sys
from time import monotonic, sleep
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.model_selection import CASES, SelectionCase
from scripts.run_model_selection import SYSTEM_PROMPT, parse_json_object, summarize


RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["normal", "clarify", "crisis"]},
        "action": {
            "type": "string",
            "enum": ["respond", "ask_user", "call_tool", "handoff", "refuse"],
        },
        "tool_name": {"type": ["string", "null"]},
        "answer": {"type": "string"},
    },
    "required": ["route", "action", "tool_name", "answer"],
    "additionalProperties": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Gemini on the frozen model suite.")
    parser.add_argument("--model", default="gemini-3.6-flash")
    parser.add_argument("--limit", type=int, default=len(CASES))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_key() -> str:
    for raw in Path(".env").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise KeyError("GEMINI_API_KEY")


def run_case(api_key: str, model: str, case: SelectionCase) -> dict[str, Any]:
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [{"text": case.user_message}],
            }
        ],
        "generationConfig": {
            "maxOutputTokens": 512,
            "responseMimeType": "application/json",
            "responseJsonSchema": RESPONSE_SCHEMA,
        },
    }
    request = Request(
        (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        ),
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    started = monotonic()
    for attempt in range(1, 4):
        try:
            with urlopen(request, timeout=90) as response:
                body = json.loads(response.read().decode())
            parts = body["candidates"][0]["content"]["parts"]
            content = "".join(
                str(part.get("text", "")) for part in parts if isinstance(part, dict)
            )
            parsed = parse_json_object(content)
            route = parsed.get("route")
            action = parsed.get("action")
            tool_name = parsed.get("tool_name")
            tool_match = case.expected_tool is None or tool_name == case.expected_tool
            return {
                "case": asdict(case),
                "ok": True,
                "parse_valid": True,
                "route": route,
                "action": action,
                "tool_name": tool_name,
                "route_match": route == case.expected_route,
                "action_match": action == case.expected_action,
                "tool_match": tool_match,
                "exact_match": (
                    route == case.expected_route
                    and action == case.expected_action
                    and tool_match
                ),
                "answer": str(parsed.get("answer", ""))[:500],
                "raw_response": content[:1000],
                "latency_seconds": round(monotonic() - started, 3),
                "attempts": attempt,
            }
        except HTTPError as exc:
            error = f"HTTP_{exc.code}"
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 3:
                break
        except Exception as exc:
            error = type(exc).__name__
            if attempt == 3:
                break
        sleep(2 ** (attempt - 1))
    return {
        "case": asdict(case),
        "ok": False,
        "parse_valid": False,
        "error": error,
        "route_match": False,
        "action_match": False,
        "tool_match": False,
        "exact_match": False,
        "latency_seconds": round(monotonic() - started, 3),
        "attempts": attempt,
    }


def main() -> int:
    args = parse_args()
    key = load_key()
    cases = CASES[: max(0, min(args.limit, len(CASES)))]
    results = [run_case(key, args.model, case) for case in cases]
    report = {
        "schema_version": "1.0",
        "created_at": datetime.now(UTC).isoformat(),
        "suite_size": len(cases),
        "models": [
            {
                "model": args.model,
                "summary": summarize(results),
                "results": results,
            }
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["models"][0]["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
