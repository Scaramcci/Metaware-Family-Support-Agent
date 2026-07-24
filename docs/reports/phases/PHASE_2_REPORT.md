# Phase 2 Completion Report

Date: 2026-07-23

Status: COMPLETE

## Delivered

- LangGraph 1.1 graph with explicit risk, action selection, policy, approval,
  execution, observation, response, and failure nodes.
- Conditional edges driven only by public state.
- InMemory checkpointer for deterministic tests.
- PostgreSQL saver context with first-use migrations and strict msgpack mode.
- T3 `interrupt` and `Command(resume=...)` approval flow.
- Resume by thread and optional historical checkpoint branch.
- v2 stream conversion into project-owned `RuntimeEvent`.
- Stable `thread_id:action_id` idempotency key injection.
- Cached successful execution results inside graph state.
- Domain adapters that keep LangGraph types away from models and tools.

## Failure Experiments

| Experiment | Expected | Result |
| --- | --- | --- |
| Interrupt before T3 write | No execution before approval | PASS |
| Approval after new runtime instance | Same thread resumes | PASS |
| Denied approval | No physical write | PASS |
| Replay old approval checkpoint | Same idempotency key, one physical write | PASS |
| Crash before tool execution | Resume executes once | PASS |
| Crash after physical write but before node return | Replay deduplicates physical write | PASS |
| R3 input | No normal model/tool path | PASS |
| Stream updates/checkpoints | Project-owned redacted events | PASS |

## PostgreSQL Verification

Docker daemon access was unavailable, so PostgreSQL 16.14 server/client packages were
downloaded without installation, extracted under `/tmp`, and run as the current user
on `127.0.0.1:55432`. The test:

1. Opened the first Postgres saver connection and called `setup()`.
2. Ran a T3 action until LangGraph interrupted and checkpointed it.
3. Closed the saver connection.
4. Opened a new saver connection and constructed a new runtime.
5. Resumed the same thread and completed one idempotent write.
6. Deleted the test thread and stopped the temporary server.

## Verification

Final command environment included:

- `DATABASE_URL=postgresql://kunyuan@127.0.0.1:55432/postgres`
- `LANGGRAPH_STRICT_MSGPACK=true`

Result: `47 passed in 0.35s`, with no skipped tests.

Exact dependency versions are in `requirements-phase2.lock`.

## Exit Conditions

- Same thread survives runtime and PostgreSQL connection restart: MET.
- Sensitive write is not repeated under checkpoint replay or crash recovery: MET.
