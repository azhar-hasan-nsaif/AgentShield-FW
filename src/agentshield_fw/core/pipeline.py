from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

from pydantic import Field, model_validator

from agentshield_fw.core.enums import Decision
from agentshield_fw.core.ingestion import IngestionRequest, NormalizedEnvelope, ingest_request
from agentshield_fw.core.intent import ExtractionResult, ExtractorContext, extract_intent
from agentshield_fw.core.policy import (
    PolicyBundle,
    PolicyEvaluation,
    PolicyEvaluationContext,
    evaluate_policy,
    load_policy_bundle,
)
from agentshield_fw.core.risk import (
    ClassifierPrediction,
    LightweightRiskClassifier,
    ModelRuntimeConfig,
    ProbabilityCalibrator,
    RiskAssessment,
    assess_risk,
    combine_policy_and_risk,
    load_model_runtime_config,
)
from agentshield_fw.core.schemas import FirewallDecision, RuleHit, StrictSchema
from agentshield_fw.core.security import local_development_key
from agentshield_fw.core.verifier_agent import VerifierResult
from agentshield_fw.core.verifier_integration import verify_firewall_decision


class DecisionRoute(StrEnum):
    ALLOW = "allow"
    SANDBOX = "sandbox"
    APPROVAL = "approval"
    STEP_UP = "step_up"
    REDACT_ALLOW = "redact_allow"
    QUARANTINE = "quarantine"
    DENY = "deny"
    ESCALATE = "escalate"


class PipelineStage(StrEnum):
    INGEST = "ingest"
    EXTRACT_INTENT = "extract_intent"
    POLICY = "policy"
    RISK_MODEL = "risk_model"
    FINAL_DECISION = "final_decision"
    VERIFIER_AGENT = "verifier_agent"
    AUDIT = "audit"
    ROUTE = "route"


class PipelineThresholds(StrictSchema):
    allow_max_score: int = Field(default=35, ge=0, le=100)
    sandbox_min_score: int = Field(default=42, ge=0, le=100)
    approval_min_score: int = Field(default=66, ge=0, le=100)
    quarantine_min_score: int = Field(default=84, ge=0, le=100)
    deny_min_score: int = Field(default=92, ge=0, le=100)
    classifier_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    model_weight: float = Field(default=0.65, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def thresholds_must_be_monotonic(self) -> PipelineThresholds:
        if not (
            self.allow_max_score
            < self.sandbox_min_score
            < self.approval_min_score
            < self.quarantine_min_score
            < self.deny_min_score
        ):
            msg = "risk thresholds must be strictly increasing"
            raise ValueError(msg)
        if round(self.classifier_weight + self.model_weight, 6) != 1.0:
            msg = "classifier_weight and model_weight must sum to 1.0"
            raise ValueError(msg)
        return self


class HybridPipelineConfig(StrictSchema):
    policy_path: Path = Path("policies/base_policy.yaml")
    policy_signature_key: str = Field(
        default_factory=lambda: local_development_key("policy"),
        repr=False,
    )
    model_config_path: Path = Path("configs/models.yaml")
    audit_log_path: Path = Path("proof_of_work/audit/events.jsonl")
    audit_signing_key: str = Field(
        default_factory=lambda: local_development_key("audit"),
        repr=False,
    )
    thresholds: PipelineThresholds = Field(default_factory=PipelineThresholds)
    write_audit_events: bool = True


class StageTiming(StrictSchema):
    stage: PipelineStage
    elapsed_ms: float = Field(ge=0.0)


class PipelineModelScores(StrictSchema):
    unsafe_probability: float = Field(ge=0.0, le=1.0)
    risk_score: int = Field(ge=0, le=100)
    recommended_decision: Decision
    calibrated: bool
    fallback_used: bool
    malformed_model_output: bool
    decision_probabilities: dict[str, float] = Field(default_factory=dict)
    classifier_unsafe_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    classifier_risk_score: int | None = Field(default=None, ge=0, le=100)


class DecisionTrace(StrictSchema):
    trace_id: UUID = Field(default_factory=uuid4)
    request_id: UUID
    intent_id: UUID
    extraction_method: str
    stage_timings: tuple[StageTiming, ...]
    rule_hits: tuple[RuleHit, ...]
    model_scores: PipelineModelScores
    model_rationale_summary: str | None = None
    override_reason: str | None = None
    final_decision: Decision
    route: DecisionRoute
    risk_score: int = Field(ge=0, le=100)
    risk_band: str
    calibrated_probabilities: dict[str, float] = Field(default_factory=dict)
    rollback_available: bool
    rollback_strategy: str | None = None
    required_approvals: tuple[str, ...] = Field(default_factory=tuple)
    sandbox_required: bool = False
    connector_execution_authorized: bool = False
    blocked_attachments: tuple[str, ...] = Field(default_factory=tuple)
    security_signals: tuple[str, ...] = Field(default_factory=tuple)
    verifier_decision: str | None = None
    verifier_risk_score: int | None = Field(default=None, ge=0, le=100)
    verifier_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    verifier_changed_decision: bool = False
    verifier_reasons: tuple[str, ...] = Field(default_factory=tuple)
    verifier_findings: tuple[str, ...] = Field(default_factory=tuple)
    verifier_required_evidence: tuple[str, ...] = Field(default_factory=tuple)


class AuditEvent(StrictSchema):
    event_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    request_id: UUID
    intent_id: UUID
    trace_id: UUID
    user_id: str
    tool: str
    action_verb: str
    resource_id: str
    final_decision: Decision
    route: DecisionRoute
    risk_score: int = Field(ge=0, le=100)
    policy_rule_ids: tuple[str, ...] = Field(default_factory=tuple)
    model_rationale_summary: str | None = None
    verifier_findings: tuple[str, ...] = Field(default_factory=tuple)
    verifier_changed_decision: bool = False
    request_hash: str = Field(min_length=64, max_length=64)
    policy_version: str
    signature: str = Field(min_length=16)


class PipelineResult(StrictSchema):
    envelope: NormalizedEnvelope
    extraction: ExtractionResult
    policy_evaluation: PolicyEvaluation
    risk_assessment: RiskAssessment
    classifier_prediction: ClassifierPrediction | None = None
    final_decision: FirewallDecision
    trace: DecisionTrace
    audit_event: AuditEvent


def run_hybrid_decision_pipeline(
    request: IngestionRequest,
    extractor_context: ExtractorContext,
    *,
    config: HybridPipelineConfig | None = None,
    policy_bundle: PolicyBundle | None = None,
    policy_context: PolicyEvaluationContext | None = None,
    model_config: ModelRuntimeConfig | None = None,
    classifier: LightweightRiskClassifier | None = None,
    calibrator: ProbabilityCalibrator | None = None,
) -> PipelineResult:
    runtime_config = config or HybridPipelineConfig()
    timings: list[StageTiming] = []

    start = perf_counter()
    envelope = ingest_request(request)
    timings.append(stage_timing(PipelineStage.INGEST, start))

    start = perf_counter()
    extraction = extract_intent(envelope, extractor_context)
    timings.append(stage_timing(PipelineStage.EXTRACT_INTENT, start))

    start = perf_counter()
    bundle = policy_bundle or load_policy_bundle(
        runtime_config.policy_path,
        signature_key=runtime_config.policy_signature_key,
    )
    ctx = policy_context or PolicyEvaluationContext(
        signature_key=runtime_config.policy_signature_key
    )
    policy_evaluation = evaluate_policy(extraction.intent, bundle, ctx)
    timings.append(stage_timing(PipelineStage.POLICY, start))

    start = perf_counter()
    active_model_config = model_config or load_model_runtime_config(
        runtime_config.model_config_path
    )
    risk_assessment = assess_risk(
        extraction.intent,
        policy_evaluation,
        config=active_model_config,
        calibrator=calibrator,
    )
    classifier_prediction: ClassifierPrediction | None = None
    if classifier is not None:
        classifier_prediction = classifier.predict_intent(extraction.intent)
        risk_assessment = blend_classifier_prediction(
            risk_assessment,
            classifier_prediction,
            runtime_config.thresholds,
        )
    risk_assessment = apply_thresholds_to_assessment(risk_assessment, runtime_config.thresholds)
    timings.append(stage_timing(PipelineStage.RISK_MODEL, start))

    start = perf_counter()
    final_decision = combine_policy_and_risk(policy_evaluation, risk_assessment)
    timings.append(stage_timing(PipelineStage.FINAL_DECISION, start))

    start = perf_counter()
    final_decision, verifier_result = verify_firewall_decision(
        intent=extraction.intent,
        policy_evaluation=policy_evaluation,
        assessment=risk_assessment,
        classifier_prediction=classifier_prediction,
        decision=final_decision,
    )
    timings.append(stage_timing(PipelineStage.VERIFIER_AGENT, start))

    start = perf_counter()
    route = route_for_decision(final_decision.decision)
    trace = build_decision_trace(
        request_id=envelope.request_id,
        extraction=extraction,
        policy_evaluation=policy_evaluation,
        assessment=risk_assessment,
        classifier_prediction=classifier_prediction,
        final_decision=final_decision,
        verifier_result=verifier_result,
        route=route,
        timings=tuple(timings),
        envelope=envelope,
    )
    timings.append(stage_timing(PipelineStage.ROUTE, start))
    trace = trace.model_copy(update={"stage_timings": tuple(timings)})

    start = perf_counter()
    audit_event = build_audit_event(
        trace,
        extraction,
        policy_evaluation,
        request_hash=envelope.normalized_user_request.content_hash,
        audit_signing_key=runtime_config.audit_signing_key,
    )
    final_decision = final_decision.model_copy(update={"audit_event_id": audit_event.event_id})
    if runtime_config.write_audit_events:
        write_audit_event(audit_event, runtime_config.audit_log_path)
    timings.append(stage_timing(PipelineStage.AUDIT, start))
    trace = trace.model_copy(update={"stage_timings": tuple(timings)})

    return PipelineResult(
        envelope=envelope,
        extraction=extraction,
        policy_evaluation=policy_evaluation,
        risk_assessment=risk_assessment,
        classifier_prediction=classifier_prediction,
        final_decision=final_decision,
        trace=trace,
        audit_event=audit_event,
    )


def apply_thresholds_to_assessment(
    assessment: RiskAssessment,
    thresholds: PipelineThresholds,
) -> RiskAssessment:
    decision = decision_from_thresholds(assessment.risk_score, thresholds)
    if assessment.recommended_decision is Decision.DENY:
        decision = Decision.DENY
    elif assessment.recommended_decision in {Decision.QUARANTINE, Decision.ESCALATE}:
        if decision not in {Decision.DENY, Decision.QUARANTINE, Decision.ESCALATE}:
            decision = assessment.recommended_decision
    elif assessment.recommended_decision is Decision.REQUIRE_APPROVAL and decision in {
        Decision.ALLOW,
        Decision.ALLOW_WITH_SANDBOX,
    }:
        decision = Decision.REQUIRE_APPROVAL
    return assessment.model_copy(update={"recommended_decision": decision})


def decision_from_thresholds(score: int, thresholds: PipelineThresholds) -> Decision:
    if score >= thresholds.deny_min_score:
        return Decision.DENY
    if score >= thresholds.quarantine_min_score:
        return Decision.QUARANTINE
    if score >= thresholds.approval_min_score:
        return Decision.REQUIRE_APPROVAL
    if score >= thresholds.sandbox_min_score:
        return Decision.ALLOW_WITH_SANDBOX
    return Decision.ALLOW


def blend_classifier_prediction(
    assessment: RiskAssessment,
    prediction: ClassifierPrediction,
    thresholds: PipelineThresholds,
) -> RiskAssessment:
    blended_probability = (
        assessment.unsafe_probability * thresholds.model_weight
        + prediction.unsafe_probability * thresholds.classifier_weight
    )
    blended_score = round(blended_probability * 100)
    merged_probabilities = {
        **assessment.decision_probabilities,
        **prediction.decision_probabilities,
        "unsafe": blended_probability,
    }
    return assessment.model_copy(
        update={
            "unsafe_probability": blended_probability,
            "risk_score": max(assessment.risk_score, blended_score),
            "decision_probabilities": merged_probabilities,
            "signals": (*assessment.signals, "classifier_blended"),
        }
    )


def build_decision_trace(
    *,
    request_id: UUID,
    extraction: ExtractionResult,
    policy_evaluation: PolicyEvaluation,
    assessment: RiskAssessment,
    classifier_prediction: ClassifierPrediction | None,
    final_decision: FirewallDecision,
    verifier_result: VerifierResult | None,
    route: DecisionRoute,
    timings: tuple[StageTiming, ...],
    envelope: NormalizedEnvelope,
) -> DecisionTrace:
    intent = extraction.intent
    approval_roles = tuple(
        requirement.approver_role.value for requirement in final_decision.required_approvals
    )
    signals = tuple(
        dict.fromkeys(
            (
                *assessment.signals,
                *intent.security_findings.suspicious_encodings,
                *intent.security_findings.path_traversal_markers,
                *intent.security_findings.secret_indicators,
                *intent.security_findings.ambiguity_flags,
                *(
                    (f"verifier:{finding.code}" for finding in verifier_result.findings)
                    if verifier_result
                    else ()
                ),
            )
        )
    )
    return DecisionTrace(
        request_id=request_id,
        intent_id=intent.intent_id,
        extraction_method=extraction.extraction_method,
        stage_timings=timings,
        rule_hits=final_decision.rule_hits,
        model_scores=PipelineModelScores(
            unsafe_probability=assessment.unsafe_probability,
            risk_score=assessment.risk_score,
            recommended_decision=assessment.recommended_decision,
            calibrated=assessment.calibrated,
            fallback_used=assessment.fallback_used,
            malformed_model_output=assessment.malformed_model_output,
            decision_probabilities=assessment.decision_probabilities,
            classifier_unsafe_probability=(
                classifier_prediction.unsafe_probability if classifier_prediction else None
            ),
            classifier_risk_score=(
                classifier_prediction.risk_score if classifier_prediction else None
            ),
        ),
        model_rationale_summary=final_decision.model_rationale_summary,
        override_reason=final_decision.override_reason,
        final_decision=final_decision.decision,
        route=route,
        risk_score=final_decision.risk_score,
        risk_band=str(final_decision.risk_band.value if final_decision.risk_band else "unknown"),
        calibrated_probabilities=final_decision.calibrated_probabilities,
        rollback_available=intent.rollback_availability.available,
        rollback_strategy=intent.rollback_availability.strategy,
        required_approvals=approval_roles,
        sandbox_required=final_decision.sandbox_plan is not None,
        connector_execution_authorized=final_decision.connector_execution_authorized,
        blocked_attachments=tuple(
            item.blocked_reason or item.filename for item in envelope.blocked_attachments
        ),
        security_signals=signals,
        verifier_decision=verifier_result.decision.value if verifier_result else None,
        verifier_risk_score=verifier_result.risk_score if verifier_result else None,
        verifier_confidence=verifier_result.confidence if verifier_result else None,
        verifier_changed_decision=verifier_result.changed_decision if verifier_result else False,
        verifier_reasons=verifier_result.reasons if verifier_result else (),
        verifier_findings=(
            tuple(finding.code for finding in verifier_result.findings) if verifier_result else ()
        ),
        verifier_required_evidence=verifier_result.required_evidence if verifier_result else (),
    )


def build_audit_event(
    trace: DecisionTrace,
    extraction: ExtractionResult,
    policy_evaluation: PolicyEvaluation,
    *,
    request_hash: str,
    audit_signing_key: str,
) -> AuditEvent:
    intent = extraction.intent
    unsigned = {
        "request_id": str(trace.request_id),
        "intent_id": str(trace.intent_id),
        "trace_id": str(trace.trace_id),
        "user_id": intent.user_identity.user_id,
        "tool": intent.requested_tool.value,
        "action_verb": intent.action_verb.value,
        "resource_id": intent.target_resource.resource_id,
        "final_decision": trace.final_decision.value,
        "route": trace.route.value,
        "risk_score": trace.risk_score,
        "policy_rule_ids": [hit.rule_id for hit in trace.rule_hits],
        "verifier_findings": list(trace.verifier_findings),
        "verifier_changed_decision": trace.verifier_changed_decision,
        "request_hash": request_hash,
        "policy_version": policy_evaluation.policy_version,
    }
    return AuditEvent(
        request_id=trace.request_id,
        intent_id=trace.intent_id,
        trace_id=trace.trace_id,
        user_id=intent.user_identity.user_id,
        tool=intent.requested_tool.value,
        action_verb=intent.action_verb.value,
        resource_id=intent.target_resource.resource_id,
        final_decision=trace.final_decision,
        route=trace.route,
        risk_score=trace.risk_score,
        policy_rule_ids=tuple(hit.rule_id for hit in trace.rule_hits),
        model_rationale_summary=trace.model_rationale_summary,
        verifier_findings=trace.verifier_findings,
        verifier_changed_decision=trace.verifier_changed_decision,
        request_hash=request_hash,
        policy_version=policy_evaluation.policy_version,
        signature=sign_audit_payload(unsigned, audit_signing_key),
    )


def write_audit_event(event: AuditEvent, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(event.model_dump(mode="json"), sort_keys=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(serialized + "\n")


def sign_audit_payload(payload: dict[str, Any], key: str) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hmac.new(key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return f"hmac-sha256:{digest}"


def route_for_decision(decision: Decision) -> DecisionRoute:
    return {
        Decision.ALLOW: DecisionRoute.ALLOW,
        Decision.ALLOW_WITH_SANDBOX: DecisionRoute.SANDBOX,
        Decision.REQUIRE_APPROVAL: DecisionRoute.APPROVAL,
        Decision.REQUIRE_STEP_UP_AUTH: DecisionRoute.STEP_UP,
        Decision.REDACT_AND_ALLOW: DecisionRoute.REDACT_ALLOW,
        Decision.QUARANTINE: DecisionRoute.QUARANTINE,
        Decision.DENY: DecisionRoute.DENY,
        Decision.ESCALATE: DecisionRoute.ESCALATE,
    }[decision]


def stage_timing(stage: PipelineStage, started_at: float) -> StageTiming:
    return StageTiming(stage=stage, elapsed_ms=(perf_counter() - started_at) * 1000)
