# ADR 0004: LangGraph Production Runtime

Status: Proposed

## Decision

Adopt LangGraph behind `metaware.agent.graph` if the Phase 2 compatibility smoke
passes. Framework-specific types must not leak into shared domain contracts.

## Consequences

Checkpointing and interrupt/resume come from a maintained runtime, while version locks
and replay contract tests become mandatory.
