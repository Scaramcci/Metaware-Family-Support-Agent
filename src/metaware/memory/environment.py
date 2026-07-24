from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from metaware.agent.state import AgentState
from metaware.memory.store import Clock, MemoryStore, MemoryStoreError
from metaware.safety.input_guard import inspect_untrusted_text
from metaware.tools.mock_environment import MockToolEnvironment
from metaware.tools.protocols import ToolErrorCode, ToolResult


class PersistentMemoryEnvironment(MockToolEnvironment):
    """Durable memory backend while retaining unrelated deterministic tools."""

    def __init__(
        self,
        database_path: str | Path,
        *,
        clock: Clock | None = None,
    ) -> None:
        super().__init__()
        self.store = MemoryStore(database_path, clock=clock)

    def close(self) -> None:
        self.store.close()

    def seed_session(
        self,
        *,
        thread_id: str,
        owner_id_hash: str,
        summary: str = "A redacted session summary.",
        ttl_days: int = 30,
    ) -> None:
        self.store.save_session(
            owner_id_hash,
            thread_id,
            summary,
            ttl_days=ttl_days,
        )

    def seed_event(
        self,
        *,
        owner_id_hash: str,
        summary: str,
        risk_redacted: bool = True,
    ) -> str:
        del risk_redacted
        candidate = self.store.save_candidate(
            owner_id_hash,
            {
                "candidate_text": summary,
                "memory_type": "episodic",
                "purpose": "past event recall",
                "ttl_days": 90,
                "source_ids": ["seed_event"],
            },
            f"seed-candidate:{owner_id_hash}:{summary}",
        )
        approved = self.store.approve_candidate(
            owner_id_hash,
            candidate["candidate_id"],
            "seed-approval-token",
            f"seed-approval:{owner_id_hash}:{summary}",
        )
        return approved["memory_id"]

    def _execute_get_user_profile(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        def operation() -> dict[str, Any]:
            mappings = {
                "communication_preferences": ("preference", None),
                "goals": ("goal", None),
                "locale": ("context", "profile:locale"),
                "timezone": ("context", "profile:timezone"),
            }
            profile: dict[str, str] = {}
            provenance: dict[str, str] = {}
            for field in arguments["fields"]:
                memory_type, purpose = mappings[field]
                rows = self.store.search_memories(
                    state.user_id_hash,
                    "",
                    memory_type=memory_type,
                    limit=50,
                )
                row = next(
                    (item for item in rows if purpose is None or item["purpose"] == purpose),
                    None,
                )
                if row is None:
                    raise MemoryStoreError(
                        ToolErrorCode.NOT_FOUND,
                        "profile fields are unavailable",
                    )
                profile[field] = row["content"]
                provenance[field] = row["memory_id"]
            return {"profile": profile, "provenance": provenance}

        return self._result(operation)

    def _execute_get_session_summary(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        return self._result(
            lambda: self.store.get_session(
                state.user_id_hash,
                arguments["thread_id"],
            )
        )

    def _execute_search_past_events(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        def operation() -> dict[str, Any]:
            rows = self.store.search_memories(
                state.user_id_hash,
                arguments["query"],
                memory_type="episodic",
                limit=arguments.get("limit", 10),
            )
            events = []
            for row in rows:
                occurred_at = row["created_at"]
                if arguments.get("start_at") and occurred_at < arguments["start_at"]:
                    continue
                if arguments.get("end_at") and occurred_at > arguments["end_at"]:
                    continue
                events.append(
                    {
                        "event_id": row["memory_id"],
                        "occurred_at": occurred_at,
                        "summary": row["content"],
                        "risk_redacted": True,
                    }
                )
            return {"events": events}

        return self._result(operation)

    def _execute_save_memory_candidate(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        inspection = inspect_untrusted_text(arguments["candidate_text"])
        if not inspection.safe:
            return ToolResult.failure(
                ToolErrorCode.SAFETY_BLOCKED,
                "memory candidate contains untrusted instructions",
            )
        return self._result(
            lambda: self.store.save_candidate(
                state.user_id_hash,
                arguments,
                arguments["idempotency_key"],
            )
        )

    def _execute_approve_memory(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        return self._result(
            lambda: self.store.approve_candidate(
                state.user_id_hash,
                arguments["candidate_id"],
                arguments["approval_token"],
                arguments["idempotency_key"],
            )
        )

    def _execute_delete_memory(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        return self._result(
            lambda: self.store.delete_memory(
                state.user_id_hash,
                arguments["memory_id"],
                arguments["confirmation_token"],
                arguments["idempotency_key"],
            )
        )

    def _execute_save_action_plan(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        return self._result(
            lambda: self.store.save_action_plan(
                state.user_id_hash,
                arguments,
                arguments["idempotency_key"],
            )
        )

    def _execute_update_action_plan(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        return self._result(
            lambda: self.store.update_action_plan(
                state.user_id_hash,
                arguments,
                arguments["idempotency_key"],
            )
        )

    @staticmethod
    def _result(operation: Callable[[], dict[str, Any]]) -> ToolResult:
        try:
            return ToolResult.success(operation())
        except MemoryStoreError as error:
            return ToolResult.failure(error.code, error.message)
