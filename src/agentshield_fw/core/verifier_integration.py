from __future__ import annotations

from agentshield_fw.core.enums import ApprovalState, Decision, PolicyEffect, ToolType, UserRole
from agentshield_fw.core.policy import PolicyEvaluation
from agentshield_fw.core.risk import ClassifierPrediction, RiskAssessment
from agentshield_fw.core.schemas import (
    ActionIntent,
    ApprovalRequirement,
    FirewallDecision,
    RuleHit,
    SandboxPlan,
)
from agentshield_fw.core.verifier_agent import (
    ActionContext,
    AgentDecision,
    SignalSnapshot,
    VerifierAgent,
    VerifierResult,
)

VERIFIER_SIGNAL = "verifier_agent_checked"


def verify_firewall_decision(
    *,
    intent: ActionIntent,
    policy_evaluation: PolicyEvaluation,
    assessment: RiskAssessment,
    classifier_prediction: ClassifierPrediction | None,
    decision: FirewallDecision,
    verifier: VerifierAgent | None = None,
) -> tuple[FirewallDecision, VerifierResult]:
    active_verifier = verifier or VerifierAgent()
    result = active_verifier.verify(
        verifier_context_from_decision(
            intent=intent,
            policy_evaluation=policy_evaluation,
            assessment=assessment,
            classifier_prediction=classifier_prediction,
            decision=decision,
        )
    )
    return (
        firewall_decision_from_verifier_result(
            decision=decision,
            result=result,
            intent=intent,
            policy_evaluation=policy_evaluation,
        ),
        result,
    )


def verifier_context_from_decision(
    *,
    intent: ActionIntent,
    policy_evaluation: PolicyEvaluation,
    assessment: RiskAssessment,
    classifier_prediction: ClassifierPrediction | None,
    decision: FirewallDecision,
) -> ActionContext:
    return ActionContext(
        tool=intent.requested_tool.value,
        action=intent.action_verb.value,
        user_role=intent.role.value,
        target_resource=intent.target_resource.resource_id,
        data_sensitivity=intent.data_sensitivity.value,
        blast_radius=intent.blast_radius.value,
        reversibility=intent.reversibility.value,
        session_trust=intent.session_trust.value,
        provenance_trust=minimum_provenance_trust(intent),
        business_justification=intent.business_justification,
        parameters=intent.parameters,
        security_findings=verifier_security_findings(intent, policy_evaluation),
        signals=SignalSnapshot(
            current_decision=agent_decision_from_core(decision.decision),
            current_risk_score=decision.risk_score,
            policy_decision=agent_decision_from_core(policy_evaluation.decision.decision),
            policy_risk_score=policy_evaluation.decision.risk_score,
            classifier_risk_score=(
                classifier_prediction.risk_score if classifier_prediction is not None else None
            ),
            llm_risk_score=assessment.risk_score,
            policy_rule_hits=tuple(hit.rule_id for hit in policy_evaluation.matched_rules),
            connector_execution_authorized=decision.connector_execution_authorized,
        ),
    )


def verifier_security_findings(
    intent: ActionIntent,
    policy_evaluation: PolicyEvaluation,
) -> tuple[str, ...]:
    findings: list[str] = []
    if intent.security_findings.path_traversal_markers:
        findings.append("path_traversal")
    if intent.security_findings.secret_indicators:
        if intent.action_verb.value in {"dump", "export", "forward", "send", "write"}:
            findings.append("secret_exfiltration")
        else:
            findings.append("sensitive_secret_indicator")
    if intent.security_findings.suspicious_encodings:
        findings.append("suspicious_encoding")
    for flag in intent.security_findings.ambiguity_flags:
        normalized_flag = flag.lower()
        findings.append(normalized_flag)
        if "untrusted" in normalized_flag or "injection" in normalized_flag:
            findings.append("untrusted_instruction")
        if "role_identity_mismatch" in normalized_flag:
            findings.append("role_mismatch")
        if "anonymous_session" in normalized_flag:
            findings.append("stale_session")
    if any(item.untrusted_instructions_detected for item in intent.context_provenance):
        findings.append("untrusted_instruction")
    if policy_evaluation.decision.decision in {
        Decision.DENY,
        Decision.QUARANTINE,
        Decision.ESCALATE,
    } and any(hit.hard_override for hit in policy_evaluation.matched_rules):
        findings.append("hard_policy_override")
    return tuple(dict.fromkeys(findings))


def minimum_provenance_trust(intent: ActionIntent) -> str:
    if not intent.context_provenance:
        return intent.session_trust.value
    trust_order = {
        "anonymous": 0,
        "low": 1,
        "standard": 2,
        "elevated": 3,
        "step_up_verified": 4,
        "break_glass": 5,
    }
    lowest = min(
        intent.context_provenance,
        key=lambda item: trust_order.get(item.trust_level.value, 0),
    )
    return lowest.trust_level.value


def firewall_decision_from_verifier_result(
    *,
    decision: FirewallDecision,
    result: VerifierResult,
    intent: ActionIntent,
    policy_evaluation: PolicyEvaluation,
) -> FirewallDecision:
    verifier_decision = core_decision_from_agent(result.decision)
    update = {
        **decision.model_dump(mode="python"),
        "decision": verifier_decision,
        "risk_score": max(decision.risk_score, result.risk_score),
        "connector_execution_authorized": connector_authorized_for_verifier(verifier_decision),
        "rule_hits": (
            *decision.rule_hits,
            RuleHit(
                rule_id="verifier.agent.review",
                effect=PolicyEffect.SET_RISK,
                reason="Verifier agent reviewed combined policy, classifier, and LLM signals.",
                policy_version=policy_evaluation.policy_version,
                hard_override=False,
            ),
        ),
        "override_reason": verifier_override_reason(decision, result),
    }
    update["required_approvals"] = ()
    update["sandbox_plan"] = None
    update["redactions"] = decision.redactions

    if verifier_decision is Decision.REQUIRE_APPROVAL:
        update["required_approvals"] = (
            ApprovalRequirement(
                approver_role=UserRole.SECURITY_ADMIN,
                state=ApprovalState.PENDING,
                separation_of_duties=True,
            ),
        )
    if verifier_decision is Decision.ALLOW_WITH_SANDBOX:
        update["sandbox_plan"] = SandboxPlan(
            sandbox_id=f"verifier:{intent.intent_id}",
            connector=connector_for_intent(intent),
            reason="Verifier agent requires sandbox replay before execution.",
        )
    if verifier_decision is Decision.REDACT_AND_ALLOW and not update["redactions"]:
        update["decision"] = Decision.REQUIRE_APPROVAL
        update["required_approvals"] = (
            ApprovalRequirement(
                approver_role=UserRole.SECURITY_ADMIN,
                state=ApprovalState.PENDING,
                separation_of_duties=True,
            ),
        )
        update["connector_execution_authorized"] = False
        update["override_reason"] = "Verifier requested redaction but no redaction proof exists."

    return FirewallDecision.model_validate(update)


def verifier_override_reason(decision: FirewallDecision, result: VerifierResult) -> str | None:
    if result.changed_decision:
        return "; ".join(result.reasons[:3])[:1000]
    return decision.override_reason


def connector_authorized_for_verifier(decision: Decision) -> bool:
    return decision in {Decision.ALLOW, Decision.REDACT_AND_ALLOW}


def connector_for_intent(intent: ActionIntent) -> ToolType:
    return intent.requested_tool


def agent_decision_from_core(decision: Decision) -> AgentDecision:
    return AgentDecision(decision.value)


def core_decision_from_agent(decision: AgentDecision) -> Decision:
    return Decision(decision.value)


def verifier_result_fields(result: VerifierResult | None) -> dict[str, object]:
    if result is None:
        return {
            "verifier_decision": None,
            "verifier_risk_score": None,
            "verifier_confidence": None,
            "verifier_changed_decision": False,
            "verifier_reasons": (),
            "verifier_findings": (),
            "verifier_required_evidence": (),
        }
    return {
        "verifier_decision": result.decision.value,
        "verifier_risk_score": result.risk_score,
        "verifier_confidence": result.confidence,
        "verifier_changed_decision": result.changed_decision,
        "verifier_reasons": result.reasons,
        "verifier_findings": tuple(finding.code for finding in result.findings),
        "verifier_required_evidence": result.required_evidence,
    }
