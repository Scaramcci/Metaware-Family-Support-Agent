from __future__ import annotations

from typing import Any


SENSITIVE_KEYS = {"text", "message", "content", "raw", "password", "api_key", "token"}


def summarize_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in arguments.items():
        if key.lower() in SENSITIVE_KEYS:
            summary[key] = "<redacted>"
        elif isinstance(value, (str, bytes)) and len(value) > 80:
            summary[key] = f"<{type(value).__name__}:{len(value)}>"
        elif isinstance(value, list):
            summary[key] = f"<list:{len(value)}>"
        elif isinstance(value, dict):
            summary[key] = f"<object:{len(value)}>"
        else:
            summary[key] = value
    return summary


def summarize_result(result: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in result.items():
        if key.lower() in SENSITIVE_KEYS:
            summary[key] = "<redacted>"
        elif isinstance(value, list):
            summary[key] = {"count": len(value)}
        elif isinstance(value, dict):
            summary[key] = {"keys": sorted(value)[:5]}
        else:
            summary[key] = value
    return summary

