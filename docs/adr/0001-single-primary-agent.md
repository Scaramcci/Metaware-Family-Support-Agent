# ADR 0001: Single Primary Agent

Status: Accepted

## Decision

Use one primary Agent. Specialized review behavior is implemented as bounded nodes
or model calls, not autonomous peer Agents by default.

## Consequences

Permissions and traces remain centralized. Prompt and routing complexity is controlled
with tool subsets, explicit state, and node-specific contracts.

