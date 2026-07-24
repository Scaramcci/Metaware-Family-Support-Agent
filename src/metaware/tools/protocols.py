from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from queue import Empty, Queue
from threading import Thread
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from metaware.safety.risk_rules import RiskLevel

if TYPE_CHECKING:
    from metaware.agent.state import AgentState


class ToolErrorCode(StrEnum):
    VALIDATION_ERROR = "VALIDATION_ERROR"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    NOT_FOUND = "NOT_FOUND"
    CONFLICT = "CONFLICT"
    TIMEOUT = "TIMEOUT"
    RATE_LIMITED = "RATE_LIMITED"
    DEPENDENCY_UNAVAILABLE = "DEPENDENCY_UNAVAILABLE"
    SAFETY_BLOCKED = "SAFETY_BLOCKED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class PermissionLevel(StrEnum):
    T0 = "T0"
    T1 = "T1"
    T2 = "T2"
    T3 = "T3"


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    result: dict[str, Any] = field(default_factory=dict)
    error_code: ToolErrorCode | None = None
    error_message: str | None = None
    retryable: bool = False
    duration_ms: int = 0
    trace_id: str = field(default_factory=lambda: f"trace_{uuid4().hex}")

    @classmethod
    def success(cls, result: dict[str, Any], duration_ms: int = 0) -> "ToolResult":
        return cls(ok=True, result=result, duration_ms=duration_ms)

    @classmethod
    def failure(
        cls,
        error_code: ToolErrorCode,
        error_message: str,
        *,
        retryable: bool = False,
        duration_ms: int = 0,
    ) -> "ToolResult":
        return cls(
            ok=False,
            error_code=error_code,
            error_message=error_message,
            retryable=retryable,
            duration_ms=duration_ms,
        )


Executor = Callable[[dict[str, Any], "AgentState"], ToolResult]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    permission_level: PermissionLevel
    executor: Executor
    required_args: dict[str, type] = field(default_factory=dict)
    schema_version: str = "1.0"
    allowed_risks: frozenset[RiskLevel] = field(
        default_factory=lambda: frozenset({RiskLevel.LOW, RiskLevel.MEDIUM})
    )
    requires_approval: bool = False
    timeout_ms: int = 5000
    max_retries: int = 0
    idempotent: bool = True

    def validate_arguments(self, arguments: dict[str, Any]) -> ToolResult | None:
        for name, expected_type in self.required_args.items():
            if name not in arguments:
                return ToolResult.failure(
                    ToolErrorCode.VALIDATION_ERROR,
                    f"missing required argument: {name}",
                    retryable=False,
                )
            if not _is_instance(arguments[name], expected_type):
                return ToolResult.failure(
                    ToolErrorCode.VALIDATION_ERROR,
                    f"invalid type for argument: {name}",
                    retryable=False,
                )
        return None

    def execute(self, arguments: dict[str, Any], state: "AgentState") -> ToolResult:
        started = monotonic()
        outcomes: Queue[ToolResult | Exception] = Queue(maxsize=1)

        def invoke() -> None:
            try:
                outcomes.put(self.executor(arguments, state))
            except Exception as exc:
                outcomes.put(exc)

        worker = Thread(target=invoke, name=f"tool-{self.name}", daemon=True)
        worker.start()
        worker.join(self.timeout_ms / 1000)

        if worker.is_alive():
            result = ToolResult.failure(
                ToolErrorCode.TIMEOUT,
                "tool timed out",
                retryable=self.idempotent,
            )
        else:
            try:
                outcome = outcomes.get_nowait()
            except Empty:
                outcome = RuntimeError("tool returned no result")

            if isinstance(outcome, TimeoutError):
                result = ToolResult.failure(
                    ToolErrorCode.TIMEOUT,
                    "tool timed out",
                    retryable=self.idempotent,
                )
            elif isinstance(outcome, Exception):
                result = ToolResult.failure(
                    ToolErrorCode.INTERNAL_ERROR,
                    "tool execution failed",
                    retryable=False,
                )
            elif not isinstance(outcome, ToolResult):
                result = ToolResult.failure(
                    ToolErrorCode.INTERNAL_ERROR,
                    "tool returned an invalid result",
                    retryable=False,
                )
            else:
                result = outcome

        if result.duration_ms == 0:
            elapsed_ms = int((monotonic() - started) * 1000)
            return ToolResult(
                ok=result.ok,
                result=result.result,
                error_code=result.error_code,
                error_message=result.error_message,
                retryable=result.retryable,
                duration_ms=elapsed_ms,
                trace_id=result.trace_id,
            )
        return result


def _is_instance(value: Any, expected_type: type) -> bool:
    if expected_type is bool:
        return isinstance(value, bool)
    if expected_type is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, expected_type)

