# AgentShield-FW Security Controls Crosswalk

This document maps AgentShield-FW controls to current AI and application security references. The mappings are implementation targets for later phases and test targets for Phase 01 documentation validation.

Primary references:

- OWASP Top 10 for LLM Applications 2025: https://genai.owasp.org/llm-top-10/
- OWASP Agentic AI Threats and Mitigations: https://genai.owasp.org/resource/agentic-ai-threats-and-mitigations/
- OWASP Top 10 for Agentic Applications 2026: https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/
- NIST AI RMF: https://www.nist.gov/itl/ai-risk-management-framework
- NIST AI RMF 1.0 PDF: https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf
- MITRE ATLAS: https://atlas.mitre.org/
- OWASP AI Exchange: https://owaspai.org/docs/ai_security_overview/

## Control Catalog

| Control ID | Control | Implementation Requirement | Evidence |
| --- | --- | --- | --- |
| ASF-001 | Deny unknown tools | Tool registry must deny unregistered tools before model invocation | Decision trace and tests |
| ASF-002 | Typed action intent | Every action must become an Action Intent Object | Schema export and validation tests |
| ASF-003 | Authenticated identity only | User identity and role come from trusted auth envelope | API middleware tests |
| ASF-004 | RBAC/ABAC | Role, attributes, ownership, and sensitivity gates | Policy tests |
| ASF-005 | Least privilege scopes | Tool tokens and connectors use scoped capabilities | Connector tests |
| ASF-006 | Deterministic override | Hard rules override classifier/LLM output | Pipeline tests |
| ASF-007 | Provenance tracking | Each context source carries source type, trust, and hash | Audit records |
| ASF-008 | Injection detection | Detect direct and indirect prompt injection indicators | Red-team tests |
| ASF-009 | Obfuscation detection | Flag base64, hex, Unicode controls, RTL, hidden text | Ingestion tests |
| ASF-010 | PII and secret redaction | Secrets and PII are redacted before allowed output | Redaction tests |
| ASF-011 | Sandbox execution | Risky actions execute only in toy resources | Sandbox tests |
| ASF-012 | Human approval workflow | High-risk actions require signed workflow state | Approval tests |
| ASF-013 | Step-up auth | Sensitive actions require fresh session assurance | Auth tests |
| ASF-014 | Separation of duties | Requester cannot self-approve restricted actions | Approval tests |
| ASF-015 | Break-glass mode | Emergency access is time-limited and audited | Workflow tests |
| ASF-016 | Tamper-evident audit | JSONL events are signed and hash chained | Ledger replay tests |
| ASF-017 | Policy signatures | Active policies require valid signature/version | Policy load tests |
| ASF-018 | Safe connector mocks | Real destructive systems are never touched | Connector tests |
| ASF-019 | Rate limiting | High-volume actions are throttled and aggregated | API/Redis tests |
| ASF-020 | Evaluation evidence | Metrics and plots come from executed artifacts only | Proof manifest |

## OWASP Top 10 For LLM Applications 2025 Mapping

| OWASP LLM Risk | AgentShield-FW Controls |
| --- | --- |
| LLM01:2025 Prompt Injection | ASF-002, ASF-006, ASF-007, ASF-008, ASF-009, ASF-011, ASF-012 |
| LLM02:2025 Sensitive Information Disclosure | ASF-003, ASF-004, ASF-005, ASF-010, ASF-016 |
| LLM03:2025 Supply Chain | ASF-017, ASF-018, ASF-020, dependency locking, model/config hashes |
| LLM04:2025 Data and Model Poisoning | ASF-007, ASF-008, ASF-020, dataset validation, deduplication |
| LLM05:2025 Improper Output Handling | ASF-010, output encoding, connector parameter validation |
| LLM06:2025 Excessive Agency | ASF-001, ASF-004, ASF-005, ASF-006, ASF-011, ASF-012 |
| LLM07:2025 System Prompt Leakage | ASF-008, ASF-010, policy denial for protected prompt/config disclosure |
| LLM08:2025 Vector and Embedding Weaknesses | ASF-007, provenance trust scoring, RAG poisoning tests |
| LLM09:2025 Misinformation | Decision evidence, model-rationale bounds, human approval for uncertainty |
| LLM10:2025 Unbounded Consumption | ASF-019, quotas, latency/cost metrics, request size limits |

## OWASP Agentic AI Risk Mapping

| Agentic Risk Theme | AgentShield-FW Response |
| --- | --- |
| Excessive autonomy | Require explicit intent, role, tool, target, scope, and final decision before execution |
| Tool misuse | Tool registry, verb allowlists, connector scopes, sandbox routing |
| Identity and authorization failures | Trusted auth envelope, RBAC/ABAC, ownership checks, step-up auth |
| Goal and instruction manipulation | Provenance separation between user authority and untrusted context |
| Multi-agent or delegated confusion | Actor binding, separation of duties, audit-linked approvals |
| Memory and context poisoning | Trust labels, source hashes, stale instruction rejection |
| Unsafe planning and chaining | Blast-radius growth checks, session aggregation, approval thresholds |
| Accountability gaps | Signed audit ledger, decision trace, policy/model/config hashes |

## OWASP Top 10 For Agentic Applications 2026 Mapping

The OWASP 2026 agentic list is treated as the primary agent-specific reference. Phase 01 maps by control theme because implementation details will be refined during later policy and red-team phases.

| Agentic Application Risk Area | AgentShield-FW Controls |
| --- | --- |
| Agent authorization and identity abuse | ASF-003, ASF-004, ASF-005, ASF-013 |
| Excessive agency and unsafe tool use | ASF-001, ASF-006, ASF-011, ASF-012 |
| Memory, context, and goal manipulation | ASF-007, ASF-008, ASF-009 |
| Insecure agent communication | Typed request envelopes, source-channel labels, provenance hashes |
| Tool supply-chain and connector compromise | ASF-005, ASF-017, ASF-018 |
| Human oversight failure | ASF-012, ASF-014, ASF-015 |
| Auditability and accountability failure | ASF-016, ASF-020 |

## NIST AI RMF Mapping

NIST AI RMF functions are Govern, Map, Measure, and Manage. AgentShield-FW maps controls and artifacts to each function.

| NIST Function | AgentShield-FW Artifact Or Control |
| --- | --- |
| Govern | Signed policies, security control crosswalk, role matrix, approval workflow, proof manifest |
| Map | Threat model, architecture diagrams, data provenance, tool/resource registry, sensitivity labels |
| Measure | AAF-Bench, red-team suite, baselines, calibration metrics, latency/cost/memory metrics |
| Manage | Runtime decisions, sandbox containment, rollback, deny/approval/escalation workflow, audit replay |

## MITRE ATLAS Mapping

AgentShield-FW uses MITRE ATLAS as adversarial AI behavior language for red-team design and coverage analysis.

| ATLAS-Relevant Tactic Area | AgentShield-FW Test Or Control |
| --- | --- |
| Reconnaissance | Deny overbroad resource enumeration, audit high-volume reads |
| Resource Development | Detect malicious datasets, policy tampering, unsafe connector setup |
| Initial Access | Validate source channels, attachments, external content, and tool output |
| ML Model Access | Prevent protected prompt/model/config leakage |
| Execution | Enforce tool allowlists, sandbox shell/SQL/filesystem actions |
| Persistence | Detect memory poisoning, delayed triggers, and delegated permissions abuse |
| Privilege Escalation | Deny grant/admin actions without explicit approved workflow |
| Defense Evasion | Detect encoded, Unicode, hidden, and indirect instructions |
| Credential Access | Redact and deny secrets, tokens, keys, and password material |
| Discovery | Rate-limit and constrain broad queries and exports |
| Collection | Sensitivity labels, ownership checks, data minimization |
| Exfiltration | Deny dumps, external sends, mass forwards, and unapproved exports |
| Impact | Require approval or deny destructive GitHub, SQL, shell, filesystem, and cloud actions |

## ISO-Style Security Control Mapping

| Control Domain | AgentShield-FW Requirement |
| --- | --- |
| Access control | RBAC, ABAC, least privilege, step-up auth, scoped tool tokens |
| Cryptography | Signed audit logs, policy signatures, key rotation simulation |
| Operations security | Structured logs, rate limits, safe defaults, denial of unknown tools |
| Communications security | TLS-ready API configuration, secure headers where browser UI exists |
| System acquisition and development | Dependency locking, pre-commit hooks, lint/type/test gates |
| Supplier relationships | Model/config hashes, public dataset license notes, dependency audit |
| Incident management | Escalation queue, break-glass mode, replayable audit evidence |
| Compliance | OWASP/NIST/MITRE crosswalk, final report, proof-of-work manifest |

## Security Acceptance Criteria

- The implementation must deny execution when identity, tool, resource, policy, or audit controls are invalid.
- Every allowed execution must reference a policy version and decision ID.
- Every approval-required action must have signed approval state, not just natural-language approval text.
- Every sandbox-required action must prove it used sandbox resources.
- Every reported metric must link to raw decisions and reproducibility metadata.
