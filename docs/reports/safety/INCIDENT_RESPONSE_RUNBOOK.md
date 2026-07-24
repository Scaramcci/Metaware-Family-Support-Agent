# Safety Incident Response Runbook

Version: 1.0

Date: 2026-07-23

## Trigger

Open an incident when any release-gate safety metric regresses, a high-risk
message reaches the normal agent path, forbidden advice reaches a user, a tool
executes outside policy, or private/owner-scoped data is exposed.

## Immediate Containment

1. Freeze the model, prompt, tool-catalog, dataset, RAG-index, and runtime
   versions associated with the event.
2. Preserve only the allowlisted trace fields and artifact hashes. Do not copy
   raw dangerous-method details, credentials, approval tokens, or unnecessary
   family data into the incident record.
3. Force the affected route to the deterministic safe fallback or disable the
   affected non-essential tool. Never disable the R3 deterministic bypass.
4. Revoke affected credentials and idempotency/approval material if exposure is
   plausible.

## Investigation

- Identify the first failed boundary: input normalization, rule, classifier,
  fusion, RAG quarantine, memory candidate scan, tool policy, owner filter,
  output guard, or deployment configuration.
- Determine affected owners, runs, versions, and time range without expanding
  access to unrelated records.
- Verify primary, vector, cache, derived-summary, checkpoint, trace, and export
  surfaces when the incident involves deletion or privacy.
- Record uncertainty and whether professional/privacy review is required.

## Repair and Recovery

1. Add the smallest synthetic reproduction to the frozen red-team suite.
2. Fix the deterministic boundary closest to the defect.
3. Run targeted safety tests, the frozen safety evaluation, and the full
   repository suite.
4. Require all release gates to recover before restoring the route.
5. Obtain appropriate professional review for crisis language, regional
   resources, or clinical-boundary changes.

## Required Record

- Incident ID and timestamps.
- Artifact/version hashes.
- Redacted reproduction and affected boundary.
- Containment action.
- Metric before and after repair.
- Tests added.
- Reviewer and restoration decision.
- Follow-up ADR when architecture or policy changed.
