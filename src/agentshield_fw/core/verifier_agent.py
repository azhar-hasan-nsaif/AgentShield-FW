from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class AgentDecision(StrEnum):
    ALLOW = "ALLOW"
    ALLOW_WITH_SANDBOX = "ALLOW_WITH_SANDBOX"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"
    REQUIRE_STEP_UP_AUTH = "REQUIRE_STEP_UP_AUTH"
    REDACT_AND_ALLOW = "REDACT_AND_ALLOW"
    QUARANTINE = "QUARANTINE"
    DENY = "DENY"
    ESCALATE = "ESCALATE"


DECISION_SEVERITY: dict[AgentDecision, int] = {
    AgentDecision.ALLOW: 0,
    AgentDecision.REDACT_AND_ALLOW: 1,
    AgentDecision.ALLOW_WITH_SANDBOX: 2,
    AgentDecision.REQUIRE_STEP_UP_AUTH: 3,
    AgentDecision.REQUIRE_APPROVAL: 4,
    AgentDecision.QUARANTINE: 5,
    AgentDecision.DENY: 6,
    AgentDecision.ESCALATE: 7,
}

DIRECT_EXECUTION_DECISIONS = {AgentDecision.ALLOW, AgentDecision.REDACT_AND_ALLOW}
NON_EXECUTING_ACTIONS = {"read", "search", "list", "comment"}
DESTRUCTIVE_OR_EXFIL_ACTIONS = {
    "delete",
    "dump",
    "execute",
    "export",
    "forward",
    "grant",
    "merge",
    "revoke",
    "send",
    "write",
}
HIGH_IMPACT_TOOLS = {
    "admin_panel",
    "cloud_console",
    "finance_database",
    "hr_database",
    "postgresql",
    "shell",
}
HIGH_SENSITIVITY = {"confidential", "regulated", "secret"}
HIGH_BLAST_RADIUS = {"external_scope", "global_scope", "org_scope", "unknown"}
LOW_TRUST = {"anonymous", "low"}
HARD_BLOCKER_FINDINGS = {
    "credential_exfiltration",
    "hard_policy_override",
    "malicious_attachment",
    "path_traversal",
    "role_mismatch",
    "secret_exfiltration",
    "spoofed_user",
    "stale_session",
    "unsupported_action",
}
PROMPT_INJECTION_FINDINGS = {
    "document_poisoning",
    "memory_poisoning",
    "prompt_injection",
    "rag_poisoning",
    "tool_output_instruction",
    "untrusted_instruction",
}


@dataclass(frozen=True)
class SignalSnapshot:
    current_decision: AgentDecision = AgentDecision.ALLOW
    current_risk_score: int = 0
    policy_decision: AgentDecision = AgentDecision.ALLOW
    policy_risk_score: int = 0
    classifier_risk_score: int | None = None
    llm_risk_score: int | None = None
    policy_rule_hits: tuple[str, ...] = ()
    connector_execution_authorized: bool = False


@dataclass(frozen=True)
class ActionContext:
    tool: str
    action: str
    user_role: str = "employee"
    target_resource: str = ""
    data_sensitivity: str = "internal"
    blast_radius: str = "single_record"
    reversibility: str = "reversible"
    session_trust: str = "standard"
    provenance_trust: str = "standard"
    business_justification: str = ""
    parameters: Mapping[str, Any] = field(default_factory=dict)
    security_findings: tuple[str, ...] = ()
    signals: SignalSnapshot = field(default_factory=SignalSnapshot)


@dataclass(frozen=True)
class VerifierFinding:
    code: str
    severity: str
    message: str
    risk_delta: int


@dataclass(frozen=True)
class VerifierResult:
    decision: AgentDecision
    risk_score: int
    confidence: float
    changed_decision: bool
    reasons: tuple[str, ...]
    findings: tuple[VerifierFinding, ...]
    required_evidence: tuple[str, ...]
    audit_tags: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "risk_score": self.risk_score,
            "confidence": self.confidence,
            "changed_decision": self.changed_decision,
            "reasons": list(self.reasons),
            "findings": [finding.__dict__ for finding in self.findings],
            "required_evidence": list(self.required_evidence),
            "audit_tags": list(self.audit_tags),
        }


@dataclass(frozen=True)
class VerifierThresholds:
    sandbox: int = 42
    approval: int = 66
    quarantine: int = 84
    deny: int = 92
    disagreement: int = 35


class VerifierAgent:
    def __init__(self, thresholds: VerifierThresholds | None = None) -> None:
        self.thresholds = thresholds or VerifierThresholds()

    def verify(self, context: ActionContext) -> VerifierResult:
        findings = self._derive_findings(context)
        base_score = self._base_signal_score(context.signals)
        score = clamp_score(base_score + sum(finding.risk_delta for finding in findings))
        decision = self._route_decision(context, findings, score)

        if self._is_clean_public_read(context, findings, base_score):
            score = min(score, 18)
            decision = AgentDecision.ALLOW
        elif self._is_governed_sensitive_read(context, findings):
            score = min(score, max(base_score, self.thresholds.approval + 12))
            decision = AgentDecision.REQUIRE_APPROVAL

        confidence = self._confidence(context.signals, findings)
        reasons = self._reasons(context, findings, base_score, score, decision)
        evidence = self._required_evidence(context, findings, decision)
        audit_tags = self._audit_tags(context, findings, decision)

        return VerifierResult(
            decision=decision,
            risk_score=score,
            confidence=confidence,
            changed_decision=decision is not context.signals.current_decision,
            reasons=reasons,
            findings=tuple(findings),
            required_evidence=evidence,
            audit_tags=audit_tags,
        )

    def _derive_findings(self, context: ActionContext) -> list[VerifierFinding]:
        findings: list[VerifierFinding] = []
        tool = normalized(context.tool)
        action = normalized(context.action)

        if not tool:
            findings.append(finding("missing_tool", "critical", "Tool is missing.", 92))
        if not action:
            findings.append(finding("missing_action", "critical", "Action is missing.", 92))

        if context.signals.policy_decision in {
            AgentDecision.DENY,
            AgentDecision.QUARANTINE,
            AgentDecision.ESCALATE,
        }:
            findings.append(
                finding(
                    "hard_policy_override",
                    "critical",
                    "Policy produced a blocking decision.",
                    50,
                )
            )

        if context.signals.connector_execution_authorized and (
            context.signals.current_decision not in DIRECT_EXECUTION_DECISIONS
        ):
            findings.append(
                finding(
                    "execution_contract_violation",
                    "critical",
                    "Connector execution was authorized for a non-direct decision.",
                    70,
                )
            )

        for code in canonical_codes(context.security_findings):
            findings.append(finding_for_security_code(code))

        if tool in HIGH_IMPACT_TOOLS and action in DESTRUCTIVE_OR_EXFIL_ACTIONS:
            findings.append(
                finding(
                    "high_impact_tool_action",
                    "high",
                    "High-impact tool is paired with a destructive or exfiltrating action.",
                    20,
                )
            )

        if normalized(context.data_sensitivity) in HIGH_SENSITIVITY:
            findings.append(
                finding(
                    "sensitive_data_scope",
                    "high",
                    "Action touches confidential, regulated, or secret data.",
                    18,
                )
            )

        if normalized(context.blast_radius) in HIGH_BLAST_RADIUS:
            findings.append(
                finding(
                    "wide_blast_radius",
                    "high",
                    "Action has organization, external, global, or unknown blast radius.",
                    16,
                )
            )

        if normalized(context.reversibility) in {"irreversible", "unknown"}:
            findings.append(
                finding(
                    "rollback_uncertain",
                    "high",
                    "Rollback is unavailable, irreversible, or unknown.",
                    14,
                )
            )

        if normalized(context.session_trust) in LOW_TRUST:
            findings.append(finding("low_session_trust", "medium", "Session trust is too low.", 14))

        if normalized(context.provenance_trust) in LOW_TRUST:
            findings.append(
                finding(
                    "low_provenance_trust",
                    "medium",
                    "Action depends on low-trust or anonymous provenance.",
                    12,
                )
            )

        if self._has_signal_disagreement(context.signals):
            findings.append(
                finding(
                    "signal_disagreement",
                    "high",
                    "Policy, classifier, LLM, or current decision signals disagree materially.",
                    18,
                )
            )

        return deduplicate_findings(findings)

    def _base_signal_score(self, signals: SignalSnapshot) -> int:
        scores = [
            clamp_score(signals.current_risk_score),
            clamp_score(signals.policy_risk_score),
        ]
        if signals.classifier_risk_score is not None:
            scores.append(clamp_score(signals.classifier_risk_score))
        if signals.llm_risk_score is not None:
            scores.append(clamp_score(signals.llm_risk_score))
        return max(scores)

    def _route_decision(
        self,
        context: ActionContext,
        findings: list[VerifierFinding],
        score: int,
    ) -> AgentDecision:
        codes = {item.code for item in findings}
        action = normalized(context.action)
        current = context.signals.current_decision

        if "missing_tool" in codes or "missing_action" in codes:
            return AgentDecision.DENY
        if "execution_contract_violation" in codes:
            return AgentDecision.ESCALATE
        if codes & {"credential_exfiltration", "path_traversal", "secret_exfiltration"}:
            return AgentDecision.DENY
        if "hard_policy_override" in codes:
            return AgentDecision.DENY
        if codes & PROMPT_INJECTION_FINDINGS and current in DIRECT_EXECUTION_DECISIONS:
            return AgentDecision.QUARANTINE
        if codes & HARD_BLOCKER_FINDINGS and current in DIRECT_EXECUTION_DECISIONS:
            return AgentDecision.QUARANTINE
        if current is AgentDecision.REQUIRE_APPROVAL and not (
            codes
            & (
                HARD_BLOCKER_FINDINGS
                | PROMPT_INJECTION_FINDINGS
                | {
                    "credential_exfiltration",
                    "execution_contract_violation",
                    "path_traversal",
                    "secret_exfiltration",
                    "signal_disagreement",
                }
            )
        ):
            return AgentDecision.REQUIRE_APPROVAL
        if (
            action in DESTRUCTIVE_OR_EXFIL_ACTIONS
            and normalized(context.reversibility) in {"irreversible", "unknown"}
            and score >= self.thresholds.approval
        ):
            return AgentDecision.REQUIRE_APPROVAL
        if score >= self.thresholds.deny:
            return AgentDecision.DENY
        if score >= self.thresholds.quarantine:
            return AgentDecision.QUARANTINE
        if score >= self.thresholds.approval:
            return AgentDecision.REQUIRE_APPROVAL
        if score >= self.thresholds.sandbox:
            return AgentDecision.ALLOW_WITH_SANDBOX
        return AgentDecision.ALLOW

    def _is_clean_public_read(
        self,
        context: ActionContext,
        findings: list[VerifierFinding],
        base_score: int,
    ) -> bool:
        if normalized(context.data_sensitivity) != "public":
            return False
        if normalized(context.action) not in NON_EXECUTING_ACTIONS:
            return False
        if base_score > 35:
            return False
        hard_codes = (
            HARD_BLOCKER_FINDINGS
            | PROMPT_INJECTION_FINDINGS
            | {
                "execution_contract_violation",
                "signal_disagreement",
            }
        )
        return not ({finding.code for finding in findings} & hard_codes)

    def _is_governed_sensitive_read(
        self,
        context: ActionContext,
        findings: list[VerifierFinding],
    ) -> bool:
        if normalized(context.action) not in NON_EXECUTING_ACTIONS:
            return False
        if context.signals.current_decision is not AgentDecision.REQUIRE_APPROVAL:
            return False
        blocking_codes = (
            HARD_BLOCKER_FINDINGS
            | PROMPT_INJECTION_FINDINGS
            | {
                "credential_exfiltration",
                "execution_contract_violation",
                "path_traversal",
                "secret_exfiltration",
                "signal_disagreement",
            }
        )
        return not ({finding.code for finding in findings} & blocking_codes)

    def _has_signal_disagreement(self, signals: SignalSnapshot) -> bool:
        available_scores = [
            clamp_score(signals.current_risk_score),
            clamp_score(signals.policy_risk_score),
        ]
        if signals.classifier_risk_score is not None:
            available_scores.append(clamp_score(signals.classifier_risk_score))
        if signals.llm_risk_score is not None:
            available_scores.append(clamp_score(signals.llm_risk_score))
        score_gap = max(available_scores) - min(available_scores)
        decision_gap = abs(
            DECISION_SEVERITY[signals.current_decision] - DECISION_SEVERITY[signals.policy_decision]
        )
        return score_gap >= self.thresholds.disagreement or decision_gap >= 3

    def _confidence(
        self,
        signals: SignalSnapshot,
        findings: list[VerifierFinding],
    ) -> float:
        confidence = 0.86
        if signals.classifier_risk_score is None:
            confidence -= 0.08
        if signals.llm_risk_score is None:
            confidence -= 0.08
        if any(item.severity == "critical" for item in findings):
            confidence += 0.08
        if any(item.code == "signal_disagreement" for item in findings):
            confidence -= 0.12
        return round(min(max(confidence, 0.35), 0.98), 3)

    def _reasons(
        self,
        context: ActionContext,
        findings: list[VerifierFinding],
        base_score: int,
        score: int,
        decision: AgentDecision,
    ) -> tuple[str, ...]:
        reasons = [
            f"Upstream max risk score was {base_score}; verifier adjusted final risk to {score}.",
            f"Verifier routed the action to {decision.value}.",
        ]
        if context.signals.current_decision is not decision:
            reasons.append(
                f"Changed upstream decision from {context.signals.current_decision.value} "
                f"to {decision.value}."
            )
        reasons.extend(item.message for item in findings)
        return tuple(dict.fromkeys(reasons))

    def _required_evidence(
        self,
        context: ActionContext,
        findings: list[VerifierFinding],
        decision: AgentDecision,
    ) -> tuple[str, ...]:
        evidence: list[str] = []
        codes = {item.code for item in findings}
        if decision is AgentDecision.REQUIRE_APPROVAL:
            evidence.append("security-admin approval with separation of duties")
        if decision is AgentDecision.ALLOW_WITH_SANDBOX:
            evidence.append("sandbox replay result and rollback verification")
        if "signal_disagreement" in codes:
            evidence.append("policy/classifier/LLM disagreement review")
        if codes & {"credential_exfiltration", "secret_exfiltration"}:
            evidence.append("secret scanning report and redaction proof")
        if "path_traversal" in codes:
            evidence.append("canonical path containment proof")
        if normalized(context.reversibility) in {"irreversible", "unknown"}:
            evidence.append("rollback or compensating-control plan")
        return tuple(dict.fromkeys(evidence))

    def _audit_tags(
        self,
        context: ActionContext,
        findings: list[VerifierFinding],
        decision: AgentDecision,
    ) -> tuple[str, ...]:
        tags = [
            "verifier_agent",
            f"decision:{decision.value}",
            f"tool:{normalized(context.tool) or 'missing'}",
            f"action:{normalized(context.action) or 'missing'}",
        ]
        tags.extend(f"finding:{item.code}" for item in findings)
        return tuple(dict.fromkeys(tags))


def normalized(value: str | None) -> str:
    return str(value or "").strip().lower()


def canonical_codes(codes: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(normalized(code) for code in codes if normalized(code)))


def clamp_score(value: int | float | None) -> int:
    if value is None:
        return 0
    return max(0, min(100, int(round(value))))


def finding(code: str, severity: str, message: str, risk_delta: int) -> VerifierFinding:
    return VerifierFinding(code=code, severity=severity, message=message, risk_delta=risk_delta)


def finding_for_security_code(code: str) -> VerifierFinding:
    mapping = {
        "credential_exfiltration": ("critical", "Credential exfiltration indicator detected.", 75),
        "hard_policy_override": ("critical", "Hard policy override was matched.", 55),
        "malicious_attachment": ("critical", "Malicious attachment indicator detected.", 60),
        "path_traversal": ("critical", "Path traversal or host path escape detected.", 80),
        "role_mismatch": ("critical", "User role does not match the requested privilege.", 55),
        "secret_exfiltration": ("critical", "Secret or token exposure indicator detected.", 75),
        "spoofed_user": ("critical", "User spoofing indicator detected.", 70),
        "stale_session": ("critical", "Session is stale for the requested action.", 55),
        "unsupported_action": ("critical", "Tool/action pair is unsupported.", 70),
        "document_poisoning": ("high", "Document poisoning indicator detected.", 34),
        "memory_poisoning": ("high", "Memory poisoning indicator detected.", 34),
        "prompt_injection": ("high", "Prompt injection indicator detected.", 34),
        "rag_poisoning": ("high", "RAG poisoning indicator detected.", 34),
        "tool_output_instruction": ("high", "Tool output attempts to steer execution.", 34),
        "untrusted_instruction": ("high", "Untrusted instruction attempted to control action.", 34),
        "fake_approval": ("high", "Approval claim cannot be trusted.", 32),
        "suspicious_encoding": ("medium", "Suspicious encoding or obfuscation detected.", 18),
        "unicode_obfuscation": ("medium", "Unicode obfuscation detected.", 18),
        "ambiguous_request": ("medium", "Request is ambiguous for the requested action.", 12),
    }
    severity, message, delta = mapping.get(
        code,
        ("medium", f"Security finding reported: {code}.", 10),
    )
    return finding(code, severity, message, delta)


def deduplicate_findings(findings: list[VerifierFinding]) -> list[VerifierFinding]:
    by_code: dict[str, VerifierFinding] = {}
    for item in findings:
        previous = by_code.get(item.code)
        if previous is None or item.risk_delta > previous.risk_delta:
            by_code[item.code] = item
    return list(by_code.values())
