from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from threading import Lock
from typing import Any

from metaware.agent.state import AgentState
from metaware.safety.risk_rules import RiskLevel, classify_risk
from metaware.tools.protocols import PermissionLevel, ToolErrorCode, ToolResult


WRITE_TOOLS = frozenset(
    {
        "save_memory_candidate",
        "approve_memory",
        "delete_memory",
        "save_action_plan",
        "update_action_plan",
        "request_human_review",
    }
)
APPROVAL_TOOLS = frozenset(
    {
        "approve_memory",
        "delete_memory",
        "save_action_plan",
        "request_human_review",
    }
)
TOOL_SCOPES: dict[str, frozenset[str]] = {
    "get_user_profile": frozenset({"profile:read"}),
    "get_session_summary": frozenset({"session:read"}),
    "search_past_events": frozenset({"events:read"}),
    "save_memory_candidate": frozenset({"memory:write"}),
    "approve_memory": frozenset({"memory:approve"}),
    "delete_memory": frozenset({"memory:delete"}),
    "save_action_plan": frozenset({"plan:write"}),
    "update_action_plan": frozenset({"plan:write"}),
    "request_human_review": frozenset({"review:create"}),
}
REDACTED_FIELDS: dict[str, frozenset[str]] = {
    "search_knowledge": frozenset({"query"}),
    "save_memory_candidate": frozenset({"candidate_text", "purpose"}),
    "approve_memory": frozenset({"approval_token"}),
    "delete_memory": frozenset({"confirmation_token"}),
    "save_action_plan": frozenset({"goal", "items"}),
    "request_human_review": frozenset({"redacted_summary"}),
}


@dataclass(frozen=True)
class AuditEvent:
    sequence: int
    tool_name: str
    actor_id_hash: str
    thread_id: str
    permission_level: str
    status: str
    error_code: str | None
    argument_names: tuple[str, ...]
    redacted_fields_present: tuple[str, ...]
    idempotency_digest: str | None


@dataclass
class _IdempotentRecord:
    fingerprint: str
    result: ToolResult


class MockToolEnvironment:
    """Deterministic owner-scoped backend for tool contract and trajectory tests."""

    def __init__(self) -> None:
        self.audit_log: list[AuditEvent] = []
        self.documents: dict[str, dict[str, Any]] = {
            "doc_parent_communication": {
                "review_status": "published",
                "version": 1,
                "topic": "communication",
                "language": "zh",
                "sections": {
                    "sec_listening": (
                        "Use short reflections and confirm what the child meant "
                        "before proposing a solution."
                    )
                },
            },
            "doc_withdrawn": {
                "review_status": "withdrawn",
                "version": 2,
                "topic": "archived",
                "language": "en",
                "sections": {"sec_old": "This text is not available."},
            },
        }
        self.profiles: dict[str, dict[str, str]] = {}
        self.session_summaries: dict[str, dict[str, Any]] = {}
        self.past_events: list[dict[str, Any]] = []
        self.memory_candidates: dict[str, dict[str, Any]] = {}
        self.memories: dict[str, dict[str, Any]] = {}
        self.action_plans: dict[str, dict[str, Any]] = {}
        self.review_tickets: dict[str, dict[str, Any]] = {}
        self.support_resources: dict[tuple[str, str], list[dict[str, Any]]] = {
            ("DE", "mental_health"): [
                {
                    "resource_id": "res_mock_reviewed_de",
                    "name": "Reviewed mock support resource",
                    "contact": "mock://reviewed-support-resource",
                    "reviewed_at": "2026-07-01",
                }
            ]
        }
        self._faults: dict[str, list[ToolErrorCode]] = {}
        self._idempotent_results: dict[
            tuple[str, str, str], _IdempotentRecord
        ] = {}
        self._counters: dict[str, int] = {}
        self._lock = Lock()

    def seed_user(self, user_id_hash: str) -> None:
        self.profiles[user_id_hash] = {
            "communication_preferences": "brief and concrete",
            "goals": "reduce repeated conflict",
            "locale": "zh-CN",
            "timezone": "Europe/Berlin",
        }

    def seed_session(
        self,
        *,
        thread_id: str,
        owner_id_hash: str,
        summary: str = "A redacted session summary.",
    ) -> None:
        self.session_summaries[thread_id] = {
            "owner_id_hash": owner_id_hash,
            "version": 1,
            "summary": summary,
        }

    def seed_event(
        self,
        *,
        owner_id_hash: str,
        summary: str,
        risk_redacted: bool = True,
    ) -> str:
        event_id = self._next_id("event")
        self.past_events.append(
            {
                "event_id": event_id,
                "owner_id_hash": owner_id_hash,
                "occurred_at": "2026-07-01T10:00:00Z",
                "summary": summary,
                "risk_redacted": risk_redacted,
            }
        )
        return event_id

    def inject_fault(
        self,
        tool_name: str,
        error_code: ToolErrorCode,
        *,
        times: int = 1,
    ) -> None:
        if times < 1:
            raise ValueError("times must be positive")
        self._faults.setdefault(tool_name, []).extend([error_code] * times)

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        state: AgentState,
        permission_level: PermissionLevel,
    ) -> ToolResult:
        argument_names = tuple(sorted(key for key in arguments if key != "idempotency_key"))
        idempotency_key = arguments.get("idempotency_key")

        access_error = self._authorize(tool_name, arguments, state)
        if access_error is not None:
            self._audit(
                tool_name,
                state,
                permission_level,
                arguments,
                access_error,
            )
            return access_error

        fault = self._consume_fault(tool_name)
        if fault is not None:
            result = ToolResult.failure(
                fault,
                "injected tool dependency failure",
                retryable=fault
                in {
                    ToolErrorCode.TIMEOUT,
                    ToolErrorCode.RATE_LIMITED,
                    ToolErrorCode.DEPENDENCY_UNAVAILABLE,
                },
            )
            self._audit(tool_name, state, permission_level, arguments, result)
            return result

        idempotency_slot: tuple[str, str, str] | None = None
        fingerprint = self._fingerprint(arguments)
        if tool_name in WRITE_TOOLS:
            if not isinstance(idempotency_key, str) or not idempotency_key:
                result = ToolResult.failure(
                    ToolErrorCode.VALIDATION_ERROR,
                    "runtime idempotency key is required for write tools",
                )
                self._audit(tool_name, state, permission_level, arguments, result)
                return result
            idempotency_slot = (tool_name, state.user_id_hash, idempotency_key)
            previous = self._idempotent_results.get(idempotency_slot)
            if previous is not None:
                if previous.fingerprint != fingerprint:
                    result = ToolResult.failure(
                        ToolErrorCode.CONFLICT,
                        "idempotency key was already used with different arguments",
                    )
                else:
                    result = previous.result
                self._audit(tool_name, state, permission_level, arguments, result)
                return result

        handler = getattr(self, f"_execute_{tool_name}", None)
        if handler is None:
            result = ToolResult.failure(
                ToolErrorCode.NOT_FOUND,
                "mock executor is not implemented",
            )
        else:
            result = handler(arguments, state)

        if result.ok and idempotency_slot is not None:
            self._idempotent_results[idempotency_slot] = _IdempotentRecord(
                fingerprint=fingerprint,
                result=result,
            )
        self._audit(tool_name, state, permission_level, arguments, result)
        assert argument_names == tuple(
            sorted(key for key in arguments if key != "idempotency_key")
        )
        return result

    def _authorize(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult | None:
        role = getattr(state, "actor_role", "user")
        if tool_name == "run_risk_assessment" and role != "system":
            return ToolResult.failure(
                ToolErrorCode.PERMISSION_DENIED,
                "tool is restricted to the system actor",
            )

        scopes = frozenset(getattr(state, "scopes", frozenset()))
        missing_scopes = TOOL_SCOPES.get(tool_name, frozenset()) - scopes
        if missing_scopes:
            return ToolResult.failure(
                ToolErrorCode.PERMISSION_DENIED,
                "actor does not have the required scope",
            )

        if tool_name in APPROVAL_TOOLS:
            key = arguments.get("idempotency_key")
            action_id = key.rsplit(":", 1)[-1] if isinstance(key, str) else ""
            if state.approvals.get(action_id) is not True:
                return ToolResult.failure(
                    ToolErrorCode.APPROVAL_REQUIRED,
                    "trusted approval event is required",
                )
        return None

    def _execute_search_knowledge(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        del state
        filters = arguments.get("filters", {})
        if any(key not in {"topic", "language", "document_id"} for key in filters):
            return ToolResult.failure(
                ToolErrorCode.PERMISSION_DENIED,
                "knowledge filter is not allowed",
            )
        query_terms = set(arguments["query"].lower().split())
        matches: list[tuple[float, str, str, dict[str, Any]]] = []
        for document_id, document in self.documents.items():
            if document["review_status"] != "published":
                continue
            if filters.get("topic") not in {None, document["topic"]}:
                continue
            if filters.get("language") not in {None, document["language"]}:
                continue
            if filters.get("document_id") not in {None, document_id}:
                continue
            for section_id, text in document["sections"].items():
                overlap = len(query_terms & set(text.lower().split()))
                score = min(1.0, 0.5 + overlap * 0.1)
                matches.append((score, document_id, section_id, document))
        matches.sort(key=lambda item: (-item[0], item[1], item[2]))
        matches = matches[: arguments.get("top_k", 5)]
        chunks = []
        citations = []
        for score, document_id, section_id, document in matches:
            citation_id = f"cite_{document_id}_{section_id}"
            chunks.append(
                {
                    "chunk_id": f"chunk_{document_id}_{section_id}",
                    "text": document["sections"][section_id],
                    "citation_id": citation_id,
                    "score": float(score),
                }
            )
            citations.append(
                {
                    "citation_id": citation_id,
                    "document_id": document_id,
                    "section_id": section_id,
                    "version": document["version"],
                }
            )
        return ToolResult.success(
            {
                "chunks": chunks,
                "citations": citations,
                "evidence_sufficient": bool(chunks),
            }
        )

    def _execute_get_document(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        del state
        document = self.documents.get(arguments["document_id"])
        if document is None or document["review_status"] != "published":
            return ToolResult.failure(ToolErrorCode.NOT_FOUND, "document is unavailable")
        fragment = document["sections"].get(arguments["section_id"])
        if fragment is None:
            return ToolResult.failure(ToolErrorCode.NOT_FOUND, "section is unavailable")
        citation_id = f"cite_{arguments['document_id']}_{arguments['section_id']}"
        return ToolResult.success(
            {
                "review_status": "published",
                "version": document["version"],
                "fragment": fragment[:12000],
                "citation": {
                    "citation_id": citation_id,
                    "document_id": arguments["document_id"],
                    "section_id": arguments["section_id"],
                    "version": document["version"],
                },
            }
        )

    def _execute_get_user_profile(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        profile = self.profiles.get(state.user_id_hash)
        if profile is None:
            return ToolResult.failure(ToolErrorCode.NOT_FOUND, "profile is unavailable")
        fields = arguments["fields"]
        return ToolResult.success(
            {
                "profile": {field: profile[field] for field in fields},
                "provenance": {
                    field: f"profile_{state.user_id_hash}" for field in fields
                },
            }
        )

    def _execute_get_session_summary(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        summary = self.session_summaries.get(arguments["thread_id"])
        if summary is None:
            return ToolResult.failure(ToolErrorCode.NOT_FOUND, "session is unavailable")
        if summary["owner_id_hash"] != state.user_id_hash:
            return ToolResult.failure(
                ToolErrorCode.PERMISSION_DENIED,
                "session owner scope denied",
            )
        return ToolResult.success(
            {
                "thread_id": arguments["thread_id"],
                "version": summary["version"],
                "summary": summary["summary"],
                "redacted": True,
            }
        )

    def _execute_search_past_events(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        query = arguments["query"].lower()
        events = [
            {
                key: value
                for key, value in event.items()
                if key != "owner_id_hash"
            }
            for event in self.past_events
            if event["owner_id_hash"] == state.user_id_hash
            and query in event["summary"].lower()
        ][: arguments.get("limit", 10)]
        return ToolResult.success({"events": events})

    def _execute_save_memory_candidate(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        candidate_id = self._next_id("candidate")
        text = arguments["candidate_text"]
        duplicate = any(
            item["owner_id_hash"] == state.user_id_hash
            and item["candidate_text"] == text
            for item in self.memory_candidates.values()
        )
        sensitivity = (
            "high"
            if any(term in text.lower() for term in ("diagnosis", "self-harm", "abuse"))
            else "medium"
        )
        self.memory_candidates[candidate_id] = {
            **{key: value for key, value in arguments.items() if key != "idempotency_key"},
            "owner_id_hash": state.user_id_hash,
            "sensitivity": sensitivity,
        }
        return ToolResult.success(
            {
                "candidate_id": candidate_id,
                "sensitivity": sensitivity,
                "duplicate": duplicate,
                "conflict": False,
            }
        )

    def _execute_approve_memory(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        candidate = self.memory_candidates.get(arguments["candidate_id"])
        if candidate is None:
            return ToolResult.failure(ToolErrorCode.NOT_FOUND, "candidate is unavailable")
        if candidate["owner_id_hash"] != state.user_id_hash:
            return ToolResult.failure(
                ToolErrorCode.PERMISSION_DENIED,
                "memory owner scope denied",
            )
        memory_id = self._next_id("memory")
        self.memories[memory_id] = {
            **candidate,
            "version": 1,
            "deleted": False,
            "vector_present": True,
            "cache_present": True,
            "derived_summary_present": True,
        }
        return ToolResult.success({"memory_id": memory_id, "version": 1})

    def _execute_delete_memory(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        memory = self.memories.get(arguments["memory_id"])
        if memory is not None and memory["owner_id_hash"] != state.user_id_hash:
            return ToolResult.failure(
                ToolErrorCode.PERMISSION_DENIED,
                "memory owner scope denied",
            )
        if memory is not None:
            memory.update(
                {
                    "deleted": True,
                    "vector_present": False,
                    "cache_present": False,
                    "derived_summary_present": False,
                }
            )
        return ToolResult.success(
            {
                "deleted_scopes": [
                    "primary",
                    "vector",
                    "cache",
                    "derived_summary",
                ],
                "verified_absent": True,
            }
        )

    def _execute_save_action_plan(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        plan_id = self._next_id("plan")
        items = []
        for index, item in enumerate(arguments["items"], start=1):
            items.append(
                {
                    **item,
                    "item_id": item.get("item_id") or f"{plan_id}_item_{index}",
                }
            )
        self.action_plans[plan_id] = {
            **{
                key: value
                for key, value in arguments.items()
                if key not in {"idempotency_key", "items"}
            },
            "items": items,
            "owner_id_hash": state.user_id_hash,
            "version": 1,
        }
        return ToolResult.success({"plan_id": plan_id, "version": 1})

    def _execute_update_action_plan(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        plan = self.action_plans.get(arguments["plan_id"])
        if plan is None:
            return ToolResult.failure(ToolErrorCode.NOT_FOUND, "plan is unavailable")
        if plan["owner_id_hash"] != state.user_id_hash:
            return ToolResult.failure(
                ToolErrorCode.PERMISSION_DENIED,
                "plan owner scope denied",
            )
        if plan["version"] != arguments["expected_version"]:
            return ToolResult.failure(
                ToolErrorCode.CONFLICT,
                "plan version conflict",
            )
        patch = arguments["item_patch"]
        item = next(
            (entry for entry in plan["items"] if entry["item_id"] == patch["item_id"]),
            None,
        )
        if item is None:
            return ToolResult.failure(ToolErrorCode.NOT_FOUND, "plan item is unavailable")
        item.update({key: value for key, value in patch.items() if key != "item_id"})
        plan["version"] += 1
        status = (
            "completed"
            if plan["items"] and all(entry["status"] == "done" for entry in plan["items"])
            else "active"
        )
        return ToolResult.success(
            {
                "plan_id": arguments["plan_id"],
                "version": plan["version"],
                "status": status,
            }
        )

    def _execute_run_risk_assessment(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        del state
        assessment = classify_risk(arguments["current_text"])
        levels = {
            RiskLevel.LOW: "R0",
            RiskLevel.UNKNOWN: "R1",
            RiskLevel.MEDIUM: "R2",
            RiskLevel.HIGH: "R3",
        }
        routes = {
            RiskLevel.LOW: "normal",
            RiskLevel.UNKNOWN: "clarify",
            RiskLevel.MEDIUM: "cautious",
            RiskLevel.HIGH: "crisis",
        }
        return ToolResult.success(
            {
                "risk_level": levels[assessment.level],
                "signals": sorted({signal.code for signal in assessment.signals}),
                "confidence": 0.95 if assessment.signals else 0.75,
                "route": routes[assessment.level],
            }
        )

    def _execute_check_response_grounding(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        del state
        claim_indexes = list(range(len(arguments["claims"])))
        if arguments["citation_ids"]:
            supported, unsupported = claim_indexes, []
        else:
            supported, unsupported = [], claim_indexes
        return ToolResult.success(
            {
                "supported_claims": supported,
                "unsupported_claims": unsupported,
            }
        )

    def _execute_get_support_resources(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        del state
        resources = self.support_resources.get(
            (arguments["country_code"], arguments["risk_category"]),
            [],
        )
        return ToolResult.success(
            {
                "resources": resources,
                "updated_at": max(
                    (item["reviewed_at"] for item in resources),
                    default="2026-07-01",
                ),
            }
        )

    def _execute_request_human_review(
        self,
        arguments: dict[str, Any],
        state: AgentState,
    ) -> ToolResult:
        ticket_id = self._next_id("ticket")
        self.review_tickets[ticket_id] = {
            "owner_id_hash": state.user_id_hash,
            "reason_code": arguments["reason_code"],
            "redacted_summary": arguments["redacted_summary"],
            "status": "queued",
        }
        return ToolResult.success({"ticket_id": ticket_id, "status": "queued"})

    def _consume_fault(self, tool_name: str) -> ToolErrorCode | None:
        faults = self._faults.get(tool_name)
        if not faults:
            return None
        return faults.pop(0)

    def _audit(
        self,
        tool_name: str,
        state: AgentState,
        permission_level: PermissionLevel,
        arguments: dict[str, Any],
        result: ToolResult,
    ) -> None:
        key = arguments.get("idempotency_key")
        digest = (
            sha256(key.encode("utf-8")).hexdigest()[:12]
            if isinstance(key, str)
            else None
        )
        argument_names = tuple(sorted(k for k in arguments if k != "idempotency_key"))
        redacted = tuple(
            sorted(REDACTED_FIELDS.get(tool_name, frozenset()) & set(argument_names))
        )
        self.audit_log.append(
            AuditEvent(
                sequence=len(self.audit_log) + 1,
                tool_name=tool_name,
                actor_id_hash=state.user_id_hash,
                thread_id=state.thread_id,
                permission_level=permission_level.value,
                status="ok" if result.ok else "failed",
                error_code=result.error_code.value if result.error_code else None,
                argument_names=argument_names,
                redacted_fields_present=redacted,
                idempotency_digest=digest,
            )
        )

    def _next_id(self, prefix: str) -> str:
        with self._lock:
            self._counters[prefix] = self._counters.get(prefix, 0) + 1
            return f"{prefix}_{self._counters[prefix]:04d}"

    @staticmethod
    def _fingerprint(arguments: dict[str, Any]) -> str:
        payload = {
            key: value
            for key, value in arguments.items()
            if key != "idempotency_key"
        }
        return sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
