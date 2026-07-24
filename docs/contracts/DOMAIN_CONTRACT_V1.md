# Domain Contract v1

Status: FROZEN for Phase 0/1

Schema version: `1.0`

Breaking changes require a new schema version and migration tests.

## AgentState

`AgentState` owns one thread/run execution and contains:

- Identity references: `thread_id`, hashed `user_id_hash`, generated `run_id`.
- Public input: current `user_message`.
- Safety state: `risk_level`, structured `risk_signals`.
- Runtime control: `status`, `max_steps`, `step_count`, `tool_call_count`.
- Public trajectory: parsed `actions`, trusted `observations`, final `answer`.
- Interrupt state: `pending_approval`, explicit `approvals`.
- Stop and loop state: `stop_reason`, action fingerprint/count.
- Allowlisted trace events.

Raw secrets, credentials, hidden reasoning, and unrelated user records are forbidden.

## Action

The model may propose only:

- `ask_user`
- `call_tool`
- `request_approval`
- `respond`
- `stop`

Every action has a public `reason_code` and generated or supplied `action_id`.
`call_tool` requires `tool_name` and object `arguments`. User-facing ask/respond
actions require a non-empty `message`. An Observation is never a model Action.

## Observation and ToolResult

In Phase 1, a trusted Observation is represented by `ToolResult`:

- `ok`
- object `result`
- stable `error_code`
- safe `error_message`
- `retryable`
- measured `duration_ms`
- generated `trace_id`

Only the runtime/tool layer can append Observations. Model output cannot fabricate one.

## TraceEvent

Trace events use schema `1.0` and an allowlist enforced by
`metaware.observability.events.build_trace_event`. Events contain run/risk metadata,
node/action/tool identifiers, reason/error codes, summaries, attempts, and duration.

Forbidden fields include raw conversation text, hidden chain of thought, credentials,
passwords, tokens, complete sensitive tool results, and arbitrary metadata.

## Compatibility

- Additive optional fields may remain within v1 after contract tests are added.
- Renaming/removing fields or changing enum meaning requires v2.
- LangGraph types must not replace these domain contracts in Phase 2.
