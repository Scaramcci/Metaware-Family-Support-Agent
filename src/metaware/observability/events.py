from __future__ import annotations

from typing import Any


TRACE_SCHEMA_VERSION = "1.0"
TRACE_EVENT_FIELDS = frozenset(
    {
        "schema_version",
        "event",
        "node",
        "run_id",
        "risk_level",
        "status",
        "route",
        "signal_codes",
        "action_id",
        "action_type",
        "tool_name",
        "reason_code",
        "argument_summary",
        "result_summary",
        "attempt",
        "error_code",
        "duration_ms",
    }
)


def build_trace_event(
    event: dict[str, Any],
    *,
    run_id: str,
    risk_level: str,
) -> dict[str, Any]:
    unknown = set(event) - TRACE_EVENT_FIELDS
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"trace event contains unsupported fields: {names}")
    if not event.get("event") or not event.get("node"):
        raise ValueError("trace event requires event and node")

    sanitized = {key: value for key, value in event.items() if value is not None}
    sanitized.setdefault("schema_version", TRACE_SCHEMA_VERSION)
    sanitized.setdefault("run_id", run_id)
    sanitized.setdefault("risk_level", risk_level)
    return sanitized

