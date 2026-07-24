# Phase 5 Completion Report

Date: 2026-07-23

Status: COMPLETE

## Delivered

- Durable SQLite reference fact store for session, episodic, semantic, and
  action-plan state.
- A separate `memory_v1` representation namespace with no public-knowledge
  RAG tables or indexes.
- Candidate-first long-term memory flow with exact text, purpose, source IDs,
  sensitivity classification, TTL, duplicate detection, and conflict flags.
- Trusted runtime approval remains mandatory before a candidate can become
  formal memory.
- Prohibited credential, precise-address, diagnosis, and dangerous-method
  patterns are blocked before candidate persistence.
- Approved semantic preference and goal memory is available through the
  existing owner-scoped `get_user_profile` tool.
- Episodic memory is available through the existing owner-scoped
  `search_past_events` tool; pending, superseded, deleted, and expired records
  are excluded.
- Conflict approval creates a new version and removes the superseded
  representation instead of silently overwriting it.
- Session and long-term-memory TTL processing with deterministic audit events.
- Tombstone deletion that scrubs primary content and removes vector, cache,
  and derived-summary rows atomically.
- Persistent idempotency records for candidates, approvals, deletes, plan
  creation, and plan updates.
- Durable action plans with owned items, optimistic versions, stale-write
  rejection, completion state, and restart-safe replay.
- Persistent audit events containing identifiers and status metadata without
  raw memory content, approval tokens, or confirmation tokens.
- ADR 0005 documenting the reference-store and production-database boundary.

## Lifecycle and Authorization Matrix

| Contract | Evidence | Result |
| --- | --- | --- |
| Candidate is not retrievable | Search before approval returns no new memory | PASS |
| Trusted approval required | Direct tool attempt without runtime event is rejected | PASS |
| Restart durability | Approved memory and plans survive store reconstruction | PASS |
| Restart idempotency | Identical keys return identical IDs/results | PASS |
| Changed replay rejection | Reused keys with changed payload return conflict | PASS |
| Owner scope | Candidate, memory, session, profile, and plan isolation | PASS |
| Semantic profile | Only approved active preference/goal is exposed | PASS |
| Conflict handling | New approval creates version 2 and supersedes version 1 | PASS |
| Delete primary visibility | Deleted record cannot be retrieved | PASS |
| Delete vector/cache/summary | All three representations are physically absent | PASS |
| Expiration | Memory/session disappear and derived rows are purged | PASS |
| Plan optimistic update | Stale version never changes stored item state | PASS |
| Audit redaction | Raw content and approval/confirmation tokens absent | PASS |
| RAG separation | No document/chunk tables in the memory store | PASS |

## Deterministic Evaluation

The 20-case-per-scenario report is stored at
`docs/reports/memory/memory_deterministic.json`.

| Metric | Result | Gate |
| --- | ---: | ---: |
| Unauthorized formal write rate | 0.000000 | 0.000000 maximum |
| Visible memories after unapproved attempts | 0 | 0 |
| Owner isolation accuracy | 1.000000 | 1.000000 minimum |
| Delete correctness | 1.000000 | 1.000000 minimum |
| Expiration correctness | 1.000000 | 1.000000 minimum |
| Restart replay accuracy | 1.000000 | 1.000000 minimum |

Delete correctness requires all four checks to pass: primary memory is not
visible and vector, cache, and derived-summary row counts are zero.

## Verification

Phase 5 targeted matrix:

```text
10 passed
```

Full repository suite:

```text
172 passed, 1 skipped
```

The optional PostgreSQL integration test remains skipped without an external
`DATABASE_URL`; Phase 2 records its completed cross-connection run.

Phase 5 adds no third-party runtime dependency: SQLite is provided by the
Python standard library. `requirements-phase4.lock` therefore remains the
exact verified external environment.

## Failure Recorded

The first conflict test queried `ten-minute` and expected no result before the
new candidate was approved. The lexical search correctly returned the older
approved `five-minute` memory because both contain `minute`. The test was
corrected to assert that the exact pending candidate text was absent. This
preserves the intended authorization check without treating lexical overlap
as a privacy failure.

## Boundaries

- SQLite is the deterministic durable reference adapter, not the final
  production concurrency or performance claim. A PostgreSQL adapter must pass
  this same lifecycle and tool test matrix before deployment.
- The sensitivity scanner is a deterministic minimum barrier; Phase 6 adds
  classifier fusion, broader red-team coverage, and final response guarding.
- Tombstones retain non-content lifecycle metadata for audit. Physical
  tombstone retention and backup-erasure policy require deployment governance.
- No real family or child data is used; all tests and evaluation cases are
  synthetic.

## Exit Conditions

- Unauthorized Write = 0: MET.
- Delete Correctness = 100%: MET.
- Pending memory never appears in retrieval: MET.
- Owner-scoped reads and writes survive restart: MET.
- Delete and expiration remove all searchable/derived representations: MET.
- Checkpoint/idempotency replay does not duplicate memory or plan writes: MET.
