# ADR 0005: Durable Memory Boundary Before Production Database Adapter

Date: 2026-07-23

Status: Accepted

## Context

Phase 3 supplied an in-process mock tool environment. It proved schemas,
permissions, approval interrupts, and tool idempotency, but it could not prove
that consent, TTL, deletion, owner scope, plan versions, or replay behavior
survive a process restart.

The project master plan selects PostgreSQL as the production fact database.
Phase 5 still needs a deterministic persistence implementation that can be
created per test, inspected across restarts, and exercised without an external
service.

## Decision

Implement the Phase 5 fact-store semantics behind `MemoryStore` using SQLite:

- Long-term memory, candidate, session, and action-plan data use tables that
  are completely separate from public-knowledge RAG.
- `PersistentMemoryEnvironment` adapts this store to the existing 14-tool
  catalog, preserving the runtime's scope and trusted-approval enforcement.
- Approval and deletion tokens are represented only by SHA-256 digests.
- Formal memory is searchable only in `active` state.
- Delete and expiration retain a metadata tombstone while scrubbing content
  and physically removing vector, cache, and derived-summary representations.
- Idempotency results live in the database, so exactly-once behavior survives
  environment and process reconstruction.
- Conflict approval creates a new version and supersedes the old active
  representation rather than overwriting it silently.

SQLite is the executable reference adapter for these semantics. PostgreSQL
remains the deployment target; its future adapter must pass the same public
store and tool tests.

## Consequences

- Phase 5 safety and lifecycle behavior is reproducible without Docker or a
  network service.
- The store is durable and restart-safe, unlike the Phase 3 mock.
- SQLite serialization is sufficient for deterministic tests but is not a
  claim about production concurrency or throughput.
- A PostgreSQL migration must preserve owner predicates, unique idempotency
  constraints, tombstones, and atomic derived-representation cleanup.
