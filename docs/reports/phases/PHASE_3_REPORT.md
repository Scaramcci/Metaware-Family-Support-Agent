# Phase 3 Completion Report

Date: 2026-07-23

Status: COMPLETE

## Delivered

- Exact 14-tool catalog with versioned strict Pydantic input and output schemas.
- T0-T3 permission metadata, actor roles, scopes, owner isolation, risk allowlists,
  approval requirements, timeout/retry policy, idempotency, redaction, ownership,
  and contract-test status.
- Runtime-injected actor, scope, thread, and idempotency context. These fields are
  absent from model-visible schemas and unknown fields are rejected.
- Scope-aware tool discovery for both the minimal runtime and LangGraph runtime.
- T3 approval enforcement in both `ToolPolicy` and the executor boundary.
- Deterministic owner-scoped in-process environment covering all 14 executors.
- Optimistic action-plan versioning and conflict responses.
- Idempotent writes with changed-payload conflict detection.
- Audit events containing field names and hashed idempotency keys, never raw
  sensitive argument values.
- Fault injection for timeout, rate limiting, and dependency unavailability.
- Read-only `knowledge-mcp` trial using the official MCP Python SDK 1.28.1 and
  its in-memory protocol transport.
- MCP exposure limited to `search_knowledge`, `get_document`, and
  `get_support_resources`.
- Sanitized MCP errors and strict rejection of unknown identity parameters.

## Contract Matrix

| Contract | Evidence | Result |
| --- | --- | --- |
| 14 unique tools and schema pairs | Catalog and schema enumeration | PASS |
| Positive input schema cases | One frozen case per tool | PASS |
| Actor/owner/idempotency forgery | 3 unknown fields across all 14 tools | PASS |
| Representative boundary/path cases | Limits, literals, consent, traversal | PASS |
| Role and scope discovery | Public, authorized, system, and R3 views | PASS |
| Owner isolation | Session, memory, and plan cross-owner checks | PASS |
| Write idempotency | Replay and changed-payload conflict | PASS |
| Optimistic update | Version mismatch leaves plan unchanged | PASS |
| Typed transient failures | Timeout, rate limit, dependency unavailable | PASS |
| Retry behavior | One injected failure followed by successful retry | PASS |
| Audit redaction | Sensitive value absent; field and digest retained | PASS |
| All executor outputs | 14 output schemas validated | PASS |
| MCP protocol | Discovery, structured call, validation, sanitized error | PASS |
| MCP outage on R3 | No model call and no tool call | PASS |

## Approval Experiment

The three T3 tools were each proposed through LangGraph without prior approval:

- `approve_memory`
- `delete_memory`
- `request_human_review`

All three runs stopped at the approval interrupt. Tool call count and environment
audit count for those tools remained zero. A separate approved-resume trajectory
executed exactly once using the runtime-injected user identity.

Unapproved T3 execution rate: `0 / 3 = 0%`.

## MCP Trial

The trial uses the official stable MCP Python SDK with `mcp==1.28.1`, pinned below
major version 2 because v2 was still prerelease during this phase. It uses the SDK's
official in-memory client/server transport in tests.

FastMCP v1 ignores unknown function arguments by default. The project wraps each
registered MCP tool with a strict generated argument model and a sanitized error
boundary. Regression tests pin both behaviors.

MCP receives a server-injected service identity. No user ID, owner, actor, scope,
or idempotency parameter is included in MCP discovery schemas.

## Verification

Phase 3 targeted matrix:

```text
90 passed in 0.38s
```

Full repository suite with the temporary PostgreSQL 16 test service:

```text
137 passed in 0.66s
```

The PostgreSQL service was stopped after verification. Exact dependencies are in
`requirements-phase3.lock`.

## Boundaries

- The deterministic environment is the executable Phase 3 contract backend, not
  the production persistence layer.
- Production retrieval/indexing belongs to Phase 4.
- Production memory and action-plan persistence belongs to Phase 5.
- Production regional support resource curation belongs to the safety phase.
- No unreviewed real-world hotline or emergency contact is hardcoded; the current
  support resource is explicitly a mock reviewed record.

## Exit Conditions

- Contract, permission, and fault-injection tests pass: MET.
- T3 unapproved execution rate is zero: MET.
