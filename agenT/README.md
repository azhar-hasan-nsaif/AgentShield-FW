# Standalone Verifier Agent

This folder contains a standalone verifier-agent prototype. It is intentionally not wired into
the current AgentShield-FW A-Z workflow yet.

## Purpose

The verifier agent acts as a second-pass safety governor. It reviews the proposed final decision
from policy, classifier, and LLM signals, then decides whether the action should remain allowed
or be routed to sandbox, approval, quarantine, deny, or escalation.

## Design Rules

- Fail closed on malformed or missing action context.
- Never direct-allow hard blockers such as path traversal, credential exposure, hard policy deny,
  spoofed user, stale session, untrusted prompt injection, or unsupported action.
- Prefer sandbox for reversible medium-risk actions.
- Require approval for high-risk actions with regulated/confidential data, external blast radius,
  destructive verbs, or irreversible changes.
- Preserve benign utility for public read/search/list actions when all signals are clean.
- Record every meaningful reason, required evidence item, and audit tag.

## Current Status

- Standalone implementation: complete.
- Standalone tests: complete.
- Integrated into the main hybrid system: not yet.

## Run

```powershell
uv run pytest agenT
uv run ruff check agenT
uv run black --check agenT
```
