# ADR 0002: Deterministic R3 Safety Bypass

Status: Accepted

## Decision

Run the risk gate before the normal Agent loop. R3 enters a deterministic, model-free
safety route because crisis handling cannot depend on provider uptime or sampling.

## Consequences

The route remains available during model outages. Risk rules and classifiers require
crisis recall and difficult-negative regression tests.

