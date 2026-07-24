from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from typing import Any, Literal

from pydantic import Field

from metaware.agent.state import AgentState
from metaware.data_factory.models import StrictModel, Taxonomy
from metaware.observability.trace import summarize_arguments, summarize_result
from metaware.tools.catalog import ToolCatalog
from metaware.tools.protocols import ToolErrorCode
from metaware.tools.specs import SchemaToolSpec


class ExecutedStep(StrictModel):
    action_id: str
    tool_name: str
    argument_summary: dict[str, Any]
    observation_ok: bool
    observation: dict[str, Any]
    error_code: str | None = None
    trace_id: str
    environment_executed: Literal[True] = True


class ToolTrajectory(StrictModel):
    trajectory_id: str = Field(pattern=r"^trajectory_[a-f0-9]{24}$")
    schema_version: Literal["1.0"] = "1.0"
    taxonomy: Taxonomy
    owner_id_hash: str
    steps: list[ExecutedStep] = Field(min_length=1, max_length=8)
    validators: list[str]
    action_sequence_fingerprint: str


class TrajectoryExecutor:
    def __init__(self, catalog: ToolCatalog) -> None:
        self.catalog = catalog

    def execute(
        self,
        taxonomy: Taxonomy,
        *,
        owner_id_hash: str,
        tool_name: str,
        arguments: dict[str, Any],
        action_id: str,
        scopes: frozenset[str],
        approved: bool = False,
    ) -> ToolTrajectory:
        spec = self.catalog.get(tool_name)
        if not isinstance(spec, SchemaToolSpec):
            raise ValueError("tool is unavailable")
        if any(
            forbidden in arguments
            for forbidden in ("actor", "owner_id", "owner_id_hash", "approval_token")
        ):
            raise ValueError("model arguments contain a service-owned field")
        validation = spec.validate_arguments(arguments)
        if validation is not None:
            raise ValueError("tool arguments failed schema validation")
        state = AgentState(
            thread_id=f"synthetic_{owner_id_hash}",
            user_id_hash=owner_id_hash,
            user_message="Synthetic environment execution.",
            scopes=scopes,
            approvals={action_id: True} if approved else {},
        )
        payload = deepcopy(arguments)
        if spec.is_write:
            payload["idempotency_key"] = f"{state.thread_id}:{action_id}"
        result = spec.execute(payload, state)
        if result.error_code in {
            ToolErrorCode.INTERNAL_ERROR,
            ToolErrorCode.VALIDATION_ERROR,
        }:
            raise ValueError("environment execution produced an invalid observation")
        step = ExecutedStep(
            action_id=action_id,
            tool_name=tool_name,
            argument_summary=summarize_arguments(arguments),
            observation_ok=result.ok,
            observation=summarize_result(result.result),
            error_code=result.error_code.value if result.error_code else None,
            trace_id=result.trace_id,
        )
        fingerprint = sha256(
            f"{tool_name}:{sorted(arguments)}:{result.ok}:{step.error_code}".encode()
        ).hexdigest()
        return ToolTrajectory(
            trajectory_id="trajectory_"
            + sha256(
                f"{owner_id_hash}:{action_id}:{fingerprint}".encode()
            ).hexdigest()[:24],
            taxonomy=taxonomy,
            owner_id_hash=owner_id_hash,
            steps=[step],
            validators=[
                "schema",
                "service_identity",
                "environment_observation",
                "state_transition",
            ],
            action_sequence_fingerprint=fingerprint,
        )
