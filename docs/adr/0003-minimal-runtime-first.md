# ADR 0003: Minimal Runtime Before LangGraph

Status: Accepted

## Decision

Implement explicit State, Action, Observation, retry, stop, and failure semantics in
a small Python runtime. Reuse those domain contracts in the Phase 2 graph.

## Consequences

Shared contract tests must prevent drift while the teaching and production runtimes
coexist.

