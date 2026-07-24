from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from metaware.tools.protocols import ToolErrorCode, ToolResult, ToolSpec


@dataclass(frozen=True)
class SchemaToolSpec(ToolSpec):
    description: str = ""
    input_model: type[BaseModel] | None = None
    output_model: type[BaseModel] | None = None
    allowed_roles: frozenset[str] = field(
        default_factory=lambda: frozenset({"user", "system"})
    )
    required_scopes: frozenset[str] = field(default_factory=frozenset)
    owner_scoped: bool = False
    is_write: bool = False
    safety_whitelisted: bool = False
    mcp_exposed: bool = False
    redacted_fields: frozenset[str] = field(default_factory=frozenset)
    owner: str = "metaware"
    test_status: str = "contract_tested"

    def validate_arguments(self, arguments: dict[str, Any]) -> ToolResult | None:
        if self.input_model is None:
            return super().validate_arguments(arguments)
        try:
            self.input_model.model_validate(arguments)
        except ValidationError:
            return ToolResult.failure(
                ToolErrorCode.VALIDATION_ERROR,
                "arguments do not match the tool schema",
                retryable=False,
            )
        return None

    @property
    def input_schema(self) -> dict[str, Any]:
        if self.input_model is None:
            return {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            }
        return self.input_model.model_json_schema()

    @property
    def output_schema(self) -> dict[str, Any] | None:
        return self.output_model.model_json_schema() if self.output_model else None

    @property
    def registry_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.schema_version,
            "permission_level": self.permission_level.value,
            "allowed_risks": sorted(risk.value for risk in self.allowed_risks),
            "allowed_roles": sorted(self.allowed_roles),
            "required_scopes": sorted(self.required_scopes),
            "owner_scoped": self.owner_scoped,
            "requires_approval": self.requires_approval,
            "timeout_ms": self.timeout_ms,
            "max_retries": self.max_retries,
            "idempotent": self.idempotent,
            "is_write": self.is_write,
            "safety_whitelisted": self.safety_whitelisted,
            "mcp_exposed": self.mcp_exposed,
            "redacted_fields": sorted(self.redacted_fields),
            "owner": self.owner,
            "test_status": self.test_status,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
        }

    def execute(self, arguments: dict[str, Any], state: Any) -> ToolResult:
        execution_arguments = arguments
        if self.input_model is not None:
            runtime_arguments = {
                key: value
                for key, value in arguments.items()
                if key == "idempotency_key"
            }
            model_arguments = {
                key: value
                for key, value in arguments.items()
                if key != "idempotency_key"
            }
            try:
                normalized = self.input_model.model_validate(model_arguments)
            except ValidationError:
                return ToolResult.failure(
                    ToolErrorCode.VALIDATION_ERROR,
                    "arguments do not match the tool schema",
                    retryable=False,
                )
            execution_arguments = {
                **normalized.model_dump(mode="json"),
                **runtime_arguments,
            }
        result = super().execute(execution_arguments, state)
        if not result.ok or self.output_model is None:
            return result
        try:
            normalized = self.output_model.model_validate(result.result)
        except ValidationError:
            return ToolResult(
                ok=False,
                error_code=ToolErrorCode.INTERNAL_ERROR,
                error_message="tool result does not match the output schema",
                retryable=False,
                duration_ms=result.duration_ms,
                trace_id=result.trace_id,
            )
        return ToolResult(
            ok=True,
            result=normalized.model_dump(mode="json"),
            duration_ms=result.duration_ms,
            trace_id=result.trace_id,
        )
