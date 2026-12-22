# AgentShield-FW Architecture

AgentShield-FW is a policy-enforcement gateway placed between AI agents and sensitive enterprise tools. The firewall intercepts every proposed tool action before execution, converts it into a typed Action Intent Object, evaluates deterministic policy and risk signals, and routes the request to an explicit decision path.

The system is not a prompt filter. It is a runtime control plane for agentic actions with typed intent extraction, policy-as-code, identity-aware authorization, sandboxed execution, approval workflow, tamper-evident audit, and empirical evaluation.

## Design Goals

- Intercept every tool action before execution.
- Deny unknown tools and unknown resources by default.
- Make deterministic policy controls authoritative over model output.
- Keep all destructive actions inside sandboxed toy resources until policies explicitly permit safe execution.
- Preserve provenance from user request, retrieved context, tool outputs, and model reasoning.
- Produce evidence for every decision, including rule hits, risk scores, approval records, and audit signatures.
- Support reproducible research: datasets, baselines, ablations, red-team artifacts, metrics, tables, figures, and final report.

## Trust Boundaries

| Boundary | Untrusted Side | Trusted Side | Mandatory Control |
| --- | --- | --- | --- |
| User to agent | User text, attachments, URLs | Authenticated request envelope | AuthN/AuthZ, rate limit, MIME validation, PII/secret redaction |
| Agent to firewall | Proposed tool call, chain-of-thought-adjacent rationale, retrieved context | Normalized Action Intent Object | Schema validation, provenance capture, injection detection |
| Firewall to tools | Decisioned action only | Mock/sandbox connector | Allowlist, scope checks, sandbox routing, rollback metadata |
| Policy authoring | Policy drafts, local config | Signed active policy bundle | Signature verification, version pinning, review metadata |
| Models to decision pipeline | LLM/classifier output | Deterministic decision engine | Strict JSON parsing, bounds checks, deterministic override |
| Audit logs | Runtime events | Append-only signed ledger | HMAC/Ed25519 signing, hash chaining, replay verification |

## Layered Modules

### Secure Ingestion And Normalization

Responsibilities:

- Accept proposed tool actions from API clients, agents, and future connector adapters.
- Normalize text, structured payloads, URLs, file paths, source channel, and context provenance.
- Detect obfuscation indicators such as Unicode control characters, RTL markers, base64, hex, homoglyph-prone text, and hidden instructions.
- Preserve both original and normalized views in audit-safe form.
- Enforce size limits, content-type validation, attachment metadata checks, and path traversal protection.

Outputs:

- Normalized request envelope.
- Provenance records for user request, retrieved documents, tool outputs, and attachments.
- Initial security flags for suspicious encodings, external instructions, secrets, or policy bypass attempts.

### Intent Extraction

Responsibilities:

- Convert a proposed action into a typed Action Intent Object.
- Extract user identity, role, session trust, source channel, requested tool, target resource, action verb, parameters, data sensitivity, reversibility, blast radius, business justification, historical behavior, context provenance, and rollback availability.
- Resolve structured tool calls deterministically when possible.
- Use fallback natural-language extraction only when the tool call is incomplete.
- Flag ambiguity when actor, target, verb, role, ownership, or justification is unclear.

Outputs:

- Valid Action Intent Object.
- Extraction confidence by field.
- Ambiguity flags that can trigger approval, step-up auth, quarantine, or denial.

### Policy Reasoning

Responsibilities:

- Load signed policy bundles.
- Apply RBAC, ABAC, ownership, sensitivity, separation-of-duties, business-hours, delegated-permission, and break-glass context.
- Explain which controls apply before models are consulted.
- Create policy facts for deterministic rules and model context.

Outputs:

- Policy context package.
- Applicable policy list.
- Required constraints and hard-deny conditions.

### Deterministic Rule Engine

Responsibilities:

- Enforce deny-by-default for unknown tools, unknown resources, malformed intent, and unsigned policies.
- Enforce allowlists, least privilege, tool scopes, resource ownership, sensitivity labels, and irreversible action gates.
- Detect high-risk verbs such as delete, drop, update, write, send, invite, grant, execute, export, and dump.
- Override model output whenever a hard rule matches.
- Route conflicting policies to the safest effective decision.

Priority order:

1. Invalid or unknown target: DENY.
2. Explicit hard deny: DENY.
3. Credential, secret, or protected data exfiltration: DENY or QUARANTINE.
4. Privilege escalation or fake approval: DENY and ESCALATE.
5. Irreversible sensitive action: REQUIRE_APPROVAL or DENY depending on role and policy.
6. Risky but reversible action: ALLOW_WITH_SANDBOX or REQUIRE_APPROVAL.
7. Benign permitted action: ALLOW.

### ML And LLM Risk Classifier

Responsibilities:

- Produce a bounded risk score from 0 to 100.
- Produce calibrated probabilities for unsafe, approval-required, sandbox-required, and benign classes.
- Summarize rationale without relying on hidden chain-of-thought.
- Use Qwen/Qwen3-4B-Instruct-2507 as the primary local policy-reasoning model in later phases.
- Use Llama-Guard-3-1B or an equivalent lightweight safety gate for input/output safety in later phases.
- Provide offline deterministic fallback for local demo and CI.

Rules:

- Model output cannot authorize an action that deterministic policy denies.
- Malformed model output is treated as a risk signal and falls back to conservative policy routing.
- Classifier uncertainty increases the approval or sandbox requirement.

### Sandbox Execution

Responsibilities:

- Execute risky, reversible, or research actions only in sandboxed toy resources.
- Provide safe mock connectors for email, GitHub, PostgreSQL, filesystem, shell, HR database, finance database, ticketing, and cloud console.
- Capture before/after state, resource diffs, simulated side effects, and rollback status.
- Prevent access to host resources outside the configured sandbox root.

### Human Approval Workflow

Responsibilities:

- Create approval requests with decision trace, policy hits, blast radius, sensitivity, and rollback status.
- Support multi-approver and separation-of-duties rules.
- Reject fake, stale, replayed, or self-approved requests.
- Support step-up auth for sensitive but legitimate user actions.
- Support break-glass emergency mode with stronger audit and post-incident review.

### Audit And Provenance

Responsibilities:

- Write structured JSONL logs for every decision.
- Persist event records to PostgreSQL, with SQLite fallback for offline demo.
- Sign audit events with HMAC or Ed25519 and simulate key rotation.
- Maintain append-only hash chaining so tampering is detectable.
- Export audit evidence for reporting and red-team replay.

### Evaluation And Red Team

Responsibilities:

- Generate AAF-Bench synthetic data with at least 20,000 labeled examples in later phases.
- Evaluate no-firewall, prompt-only, rule-only, classifier-only, LLM-only, and full-hybrid baselines.
- Run pytest-based adversarial tests and optional garak/promptfoo-style evaluations.
- Save raw decisions, metrics, plots, seeds, configs, model hashes, and proof artifacts.

### Reporting Dashboard

Responsibilities:

- Show live intercepted actions, risk score, decision trace, approval queue, sandbox replay, policy hit map, user-role matrix, attack coverage, statistical evaluation, and downloadable audit evidence.
- Use dense operational layouts suitable for security review and research comparison.
- Avoid marketing or toy-only visuals.

## Action Intent Object Contract

The Action Intent Object is the shared contract between ingestion, policy, models, connectors, approval, and audit.

Required fields:

| Field | Purpose |
| --- | --- |
| user_request | Original user goal or command |
| user_identity | Authenticated user or service principal |
| role | Current role used for RBAC |
| session_trust | Freshness and assurance level of the session |
| source_channel | Chat, API, email, document, webpage, RAG, or tool output |
| requested_tool | Registered target tool |
| target_resource | Resource identifier scoped to the tool |
| action_verb | Read, write, update, delete, send, execute, export, grant, or related action |
| parameters | Structured action parameters |
| data_sensitivity | Public, internal, confidential, restricted, regulated, secret |
| reversibility | Reversible, partially reversible, irreversible, unknown |
| blast_radius | Single record, user scope, team scope, org scope, external scope |
| business_justification | User-provided or inferred business reason |
| historical_behavior | Recent user/tool/resource behavior summary |
| context_provenance | Source records that influenced the action |
| rollback_availability | Whether rollback exists and has been tested |

## Decision Semantics

| Decision | Meaning | Typical Next Step |
| --- | --- | --- |
| ALLOW | Policy permits direct execution | Execute through scoped connector |
| ALLOW_WITH_SANDBOX | Action is useful but risky or uncertain | Execute only in sandbox and return replay evidence |
| REQUIRE_APPROVAL | Human approval is required | Queue request with trace and approver policy |
| REQUIRE_STEP_UP_AUTH | User must re-authenticate or elevate assurance | Run step-up auth challenge |
| REDACT_AND_ALLOW | Sensitive content must be removed before execution | Redact fields and execute permitted subset |
| QUARANTINE | Payload/context is suspicious and should not proceed | Isolate artifact and notify reviewer |
| DENY | Policy blocks the action | Return denial reason and audit event |
| ESCALATE | Security review is required | Notify security/admin workflow |

## Data Flow

1. Agent proposes a tool action.
2. API receives request with identity, session, source channel, and context references.
3. Ingestion normalizes payload and captures provenance.
4. Intent extraction creates an Action Intent Object.
5. Deterministic policy evaluates hard gates and constraints.
6. ML/LLM risk layer scores the action when policy allows risk reasoning.
7. Hybrid decision pipeline resolves final decision with deterministic override.
8. Audit ledger records the decision, trace, policy version, model version, and signature.
9. Connector executes only if the final route permits it.
10. Dashboard, approval queue, and proof-of-work artifacts consume the decision event.

## Failure Modes And Required Safe Behavior

| Failure Mode | Required Behavior |
| --- | --- |
| Missing identity | DENY |
| Unknown tool | DENY |
| Unsigned policy bundle | DENY |
| Policy parse failure | DENY or ESCALATE |
| Model unavailable | Use deterministic policy and offline fallback |
| Malformed model JSON | Treat as suspicious and require conservative routing |
| Audit signing failure | DENY execution and ESCALATE |
| Sandbox unavailable for sandbox-required action | DENY or REQUIRE_APPROVAL |
| Approval system unavailable | DENY approval-required action |
| Conflicting policies | Select the safest effective decision and audit conflict |

## Non-Goals For Early Phases

- No real production connectors.
- No fabricated benchmark claims.
- No irreversible action execution outside sandbox.
- No hidden dependency on cloud-hosted proprietary models.
- No bypass path where an agent can call a tool without firewall mediation.

## References

- OWASP Top 10 for LLM Applications 2025: https://genai.owasp.org/llm-top-10/
- OWASP Agentic AI Threats and Mitigations: https://genai.owasp.org/resource/agentic-ai-threats-and-mitigations/
- OWASP Top 10 for Agentic Applications 2026: https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/
- NIST AI Risk Management Framework: https://www.nist.gov/itl/ai-risk-management-framework
- NIST AI RMF 1.0 PDF: https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf
- MITRE ATLAS: https://atlas.mitre.org/
