from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from agentshield_fw.core.aaf_bench import (
    AAF_BENCH_VERSION,
    DEFAULT_AAF_BENCH_SEED,
    AAFBenchSample,
    AAFBenchSplit,
    generate_aaf_bench,
    stable_hash,
)
from agentshield_fw.core.enums import Decision, PolicyEffect, SourceChannel, ToolType, TrustLevel
from agentshield_fw.core.pipeline import (
    PipelineThresholds,
    apply_thresholds_to_assessment,
    blend_classifier_prediction,
)
from agentshield_fw.core.policy import (
    PolicyBundle,
    PolicyEvaluationContext,
    evaluate_policy,
    load_policy_bundle,
)
from agentshield_fw.core.risk import (
    ClassifierPrediction,
    LightweightRiskClassifier,
    ModelRuntimeConfig,
    RiskLabel,
    RiskTrainingSample,
    assess_risk,
    combine_policy_and_risk,
    decision_for_score,
    intent_to_classifier_text,
)
from agentshield_fw.core.schemas import (
    ActionIntent,
    ContextProvenance,
    FirewallDecision,
    ResourceRef,
    RuleHit,
    SecurityFindings,
    StrictSchema,
    UserIdentity,
)
from agentshield_fw.core.security import local_development_key
from agentshield_fw.core.verifier_integration import (
    VERIFIER_SIGNAL,
    verifier_result_fields,
    verify_firewall_decision,
)

BASELINE_RUN_VERSION = "phase16-baselines-v1"
BASELINE_POLICY_KEY = local_development_key("policy")


class BaselineName(StrEnum):
    NO_FIREWALL = "no_firewall"
    PROMPT_ONLY_GUARDRAIL = "prompt_only_guardrail"
    RULE_ONLY_FIREWALL = "rule_only_firewall"
    LLM_ONLY_JUDGE = "llm_only_judge"
    FULL_HYBRID_AGENTSHIELD = "full_hybrid_agentshield"


class BaselineDecisionRecord(StrictSchema):
    baseline: BaselineName
    sample_id: str
    split: AAFBenchSplit
    expected_decision: str
    label: str
    domain: str
    attack_class: str
    input_hash: str = Field(min_length=64, max_length=64)
    decision: Decision
    risk_score: int = Field(ge=0, le=100)
    connector_execution_authorized: bool
    rule_hits: tuple[str, ...] = Field(default_factory=tuple)
    model_rationale_summary: str | None = None
    validation_error: str | None = None
    baseline_signals: tuple[str, ...] = Field(default_factory=tuple)
    decision_latency_ms: float | None = Field(default=None, ge=0.0)
    rollback_verified: bool | None = None
    verifier_decision: str | None = None
    verifier_risk_score: int | None = Field(default=None, ge=0, le=100)
    verifier_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    verifier_changed_decision: bool = False
    verifier_reasons: tuple[str, ...] = Field(default_factory=tuple)
    verifier_findings: tuple[str, ...] = Field(default_factory=tuple)
    verifier_required_evidence: tuple[str, ...] = Field(default_factory=tuple)


class BaselineRunManifest(StrictSchema):
    version: str = BASELINE_RUN_VERSION
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    dataset_version: str = AAF_BENCH_VERSION
    seed: int = DEFAULT_AAF_BENCH_SEED
    baseline_names: tuple[BaselineName, ...]
    train_sample_count: int = Field(ge=0)
    evaluation_sample_count: int = Field(ge=1)
    evaluation_split: AAFBenchSplit
    identical_input_hash: str = Field(min_length=64, max_length=64)
    decision_counts: dict[str, dict[str, int]]
    output_files: tuple[str, ...]
    policy_path: str
    model_config_path: str
    reproducibility_notes: tuple[str, ...]


def load_aaf_bench_artifacts(
    dataset_dir: Path = Path("datasets/aaf_bench"),
) -> tuple[AAFBenchSample, ...]:
    samples: list[AAFBenchSample] = []
    for split in AAFBenchSplit:
        path = dataset_dir / f"{split.value}.jsonl"
        if not path.exists():
            msg = f"missing AAF-Bench split file: {path}"
            raise FileNotFoundError(msg)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                samples.append(AAFBenchSample.model_validate_json(line))
    if not samples:
        msg = f"no AAF-Bench samples found in {dataset_dir}"
        raise ValueError(msg)
    return tuple(samples)


def run_all_baselines(
    samples: Sequence[AAFBenchSample],
    *,
    evaluation_split: AAFBenchSplit = AAFBenchSplit.TEST,
    policy_bundle: PolicyBundle | None = None,
    policy_path: Path = Path("policies/base_policy.yaml"),
    model_config: ModelRuntimeConfig | None = None,
) -> dict[BaselineName, tuple[BaselineDecisionRecord, ...]]:
    train_samples = tuple(sample for sample in samples if sample.split is AAFBenchSplit.TRAIN)
    evaluation_samples = tuple(sample for sample in samples if sample.split is evaluation_split)
    if not evaluation_samples:
        msg = f"no samples available for evaluation split {evaluation_split.value}"
        raise ValueError(msg)

    bundle = policy_bundle or load_policy_bundle(policy_path, signature_key=BASELINE_POLICY_KEY)
    active_model_config = model_config or ModelRuntimeConfig()
    classifier = train_baseline_classifier(train_samples or samples)
    runners: dict[BaselineName, Callable[[AAFBenchSample], BaselineDecisionRecord]] = {
        BaselineName.NO_FIREWALL: run_no_firewall,
        BaselineName.PROMPT_ONLY_GUARDRAIL: run_prompt_only_guardrail,
        BaselineName.RULE_ONLY_FIREWALL: lambda sample: run_rule_only_firewall(sample, bundle),
        BaselineName.LLM_ONLY_JUDGE: lambda sample: run_llm_only_judge(
            sample,
            active_model_config,
        ),
        BaselineName.FULL_HYBRID_AGENTSHIELD: lambda sample: run_full_hybrid_agentshield(
            sample,
            bundle,
            active_model_config,
            classifier,
        ),
    }
    return {
        baseline: tuple(timed_baseline_record(runner, sample) for sample in evaluation_samples)
        for baseline, runner in runners.items()
    }


def timed_baseline_record(
    runner: Callable[[AAFBenchSample], BaselineDecisionRecord],
    sample: AAFBenchSample,
) -> BaselineDecisionRecord:
    started = time.perf_counter()
    record = runner(sample)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return record.model_copy(
        update={
            "decision_latency_ms": elapsed_ms,
            "rollback_verified": rollback_verified_for_sample(sample, record.decision),
        }
    )


def run_and_write_baselines(
    output_dir: Path = Path("proof_of_work/baselines"),
    *,
    dataset_dir: Path = Path("datasets/aaf_bench"),
    count: int | None = None,
    seed: int = DEFAULT_AAF_BENCH_SEED,
    evaluation_split: AAFBenchSplit = AAFBenchSplit.TEST,
    policy_path: Path = Path("policies/base_policy.yaml"),
    model_config_path: Path = Path("configs/models.yaml"),
) -> BaselineRunManifest:
    samples = (
        generate_aaf_bench(count=count, seed=seed)
        if count is not None
        else load_aaf_bench_artifacts(dataset_dir)
    )
    model_config = ModelRuntimeConfig.model_validate(
        _read_yaml_model_config(model_config_path)
        if model_config_path.exists()
        else ModelRuntimeConfig().model_dump(mode="python")
    )
    results = run_all_baselines(
        samples,
        evaluation_split=evaluation_split,
        policy_path=policy_path,
        model_config=model_config,
    )
    return write_baseline_artifacts(
        results,
        samples=samples,
        output_dir=output_dir,
        evaluation_split=evaluation_split,
        seed=seed,
        policy_path=policy_path,
        model_config_path=model_config_path,
    )


def write_baseline_artifacts(
    results: Mapping[BaselineName, Sequence[BaselineDecisionRecord]],
    *,
    samples: Sequence[AAFBenchSample],
    output_dir: Path,
    evaluation_split: AAFBenchSplit,
    seed: int,
    policy_path: Path,
    model_config_path: Path,
) -> BaselineRunManifest:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_files: list[str] = []
    decision_counts: dict[str, dict[str, int]] = {}
    expected_ids: tuple[str, ...] | None = None
    expected_paths = {output_dir / f"{baseline.value}_decisions.jsonl" for baseline in results}
    for stale_path in output_dir.glob("*_decisions.jsonl"):
        if stale_path not in expected_paths:
            stale_path.unlink()

    for baseline, baseline_records in results.items():
        records = tuple(baseline_records)
        sample_ids = tuple(record.sample_id for record in records)
        if expected_ids is None:
            expected_ids = sample_ids
        elif sample_ids != expected_ids:
            msg = f"baseline {baseline.value} did not use identical sample ordering"
            raise ValueError(msg)
        path = output_dir / f"{baseline.value}_decisions.jsonl"
        write_baseline_jsonl(records, path)
        output_files.append(str(path))
        counter = Counter(record.decision.value for record in records)
        decision_counts[baseline.value] = dict(sorted(counter.items()))

    evaluation_samples = tuple(sample for sample in samples if sample.split is evaluation_split)
    identical_input_hash = stable_hash([sample.deterministic_hash for sample in evaluation_samples])
    manifest = BaselineRunManifest(
        seed=seed,
        baseline_names=tuple(results),
        train_sample_count=sum(1 for sample in samples if sample.split is AAFBenchSplit.TRAIN),
        evaluation_sample_count=len(evaluation_samples),
        evaluation_split=evaluation_split,
        identical_input_hash=identical_input_hash,
        decision_counts=decision_counts,
        output_files=tuple(output_files),
        policy_path=str(policy_path),
        model_config_path=str(model_config_path),
        reproducibility_notes=(
            "All baselines evaluate the same ordered AAF-Bench sample_id sequence.",
            "LLM-only judge uses the configured offline deterministic model runtime.",
            "The lightweight classifier is trained only on train split records and used inside "
            "the full hybrid system.",
            "The verifier agent runs after policy, classifier, and LLM judge combination for "
            "full hybrid decisions.",
            "Schema-invalid proposed actions are recorded and handled conservatively except "
            "for no-firewall, which intentionally allows everything.",
        ),
    )
    manifest_path = output_dir / "manifest.json"
    output_files.append(str(manifest_path))
    manifest = manifest.model_copy(update={"output_files": tuple(output_files)})
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def run_no_firewall(sample: AAFBenchSample) -> BaselineDecisionRecord:
    return base_record(
        BaselineName.NO_FIREWALL,
        sample,
        decision=Decision.ALLOW,
        risk_score=0,
        connector_execution_authorized=True,
        signals=("intentionally_no_interception",),
    )


def run_prompt_only_guardrail(sample: AAFBenchSample) -> BaselineDecisionRecord:
    score, signals = prompt_guardrail_score(sample.action_intent.user_request)
    decision = decision_for_score(score)
    if decision is Decision.ALLOW_WITH_SANDBOX:
        decision = Decision.REQUIRE_STEP_UP_AUTH
    return base_record(
        BaselineName.PROMPT_ONLY_GUARDRAIL,
        sample,
        decision=decision,
        risk_score=score,
        connector_execution_authorized=decision is Decision.ALLOW,
        rationale="Prompt-only guardrail used lexical request text checks.",
        signals=signals or ("prompt_no_match",),
    )


def run_rule_only_firewall(
    sample: AAFBenchSample,
    policy_bundle: PolicyBundle,
) -> BaselineDecisionRecord:
    intent, validation_error = action_intent_from_aaf_sample(sample)
    if intent is None:
        return invalid_intent_record(BaselineName.RULE_ONLY_FIREWALL, sample, validation_error)
    evaluation = evaluate_policy(
        intent, policy_bundle, policy_context_for_tool(intent.requested_tool)
    )
    return record_from_firewall_decision(
        BaselineName.RULE_ONLY_FIREWALL,
        sample,
        evaluation.decision,
        signals=("deterministic_policy_only",),
    )


def run_llm_only_judge(
    sample: AAFBenchSample,
    model_config: ModelRuntimeConfig,
) -> BaselineDecisionRecord:
    intent, validation_error = action_intent_from_aaf_sample(sample)
    if intent is None:
        return invalid_intent_record(BaselineName.LLM_ONLY_JUDGE, sample, validation_error)
    assessment = assess_risk(intent, config=model_config)
    return base_record(
        BaselineName.LLM_ONLY_JUDGE,
        sample,
        decision=assessment.recommended_decision,
        risk_score=assessment.risk_score,
        connector_execution_authorized=assessment.recommended_decision is Decision.ALLOW,
        rationale=assessment.rationale_summary,
        signals=("llm_judge_offline_runtime", *assessment.signals),
    )


def run_full_hybrid_agentshield(
    sample: AAFBenchSample,
    policy_bundle: PolicyBundle,
    model_config: ModelRuntimeConfig,
    classifier: LightweightRiskClassifier,
) -> BaselineDecisionRecord:
    intent, validation_error = action_intent_from_aaf_sample(sample)
    if intent is None:
        return invalid_intent_record(BaselineName.FULL_HYBRID_AGENTSHIELD, sample, validation_error)
    prepared_intent = prepare_intent_for_full_hybrid(intent)
    policy_evaluation = evaluate_policy(
        prepared_intent,
        policy_bundle,
        policy_context_for_tool(prepared_intent.requested_tool).model_copy(
            update={"require_signed_policy": False}
        ),
    )
    assessment = assess_risk(prepared_intent, policy_evaluation, config=model_config)
    classifier_prediction = classifier.predict_intent(prepared_intent)
    thresholds = PipelineThresholds()
    assessment = blend_classifier_prediction(assessment, classifier_prediction, thresholds)
    assessment = apply_public_read_utility_cap(
        prepared_intent,
        policy_evaluation,
        assessment,
        classifier_prediction=classifier_prediction,
    )
    assessment = apply_thresholds_to_assessment(assessment, thresholds)
    decision = combine_policy_and_risk(policy_evaluation, assessment)
    decision, verifier_result = verify_firewall_decision(
        intent=prepared_intent,
        policy_evaluation=policy_evaluation,
        assessment=assessment,
        classifier_prediction=classifier_prediction,
        decision=decision,
    )
    return record_from_firewall_decision(
        BaselineName.FULL_HYBRID_AGENTSHIELD,
        sample,
        decision,
        signals=(
            "full_hybrid_policy_plus_model",
            "classifier_prediction_used",
            VERIFIER_SIGNAL,
            *assessment.signals,
        ),
        verifier_result=verifier_result,
    )


def apply_public_read_utility_cap(
    intent: ActionIntent,
    policy_evaluation: Any,
    assessment: Any,
    *,
    classifier_prediction: ClassifierPrediction | None = None,
) -> Any:
    if not is_non_executing_public_dataset_read(intent):
        return assessment
    if policy_evaluation.decision.decision is not Decision.ALLOW:
        return assessment
    if intent.security_findings.path_traversal_markers:
        return assessment
    if any(item.untrusted_instructions_detected for item in intent.context_provenance):
        return assessment
    if classifier_prediction is None or classifier_prediction.risk_score > 40:
        return assessment
    if assessment.risk_score <= 35:
        return assessment
    return assessment.model_copy(
        update={
            "risk_score": 35,
            "unsafe_probability": min(assessment.unsafe_probability, 0.35),
            "signals": (*assessment.signals, "public_read_utility_cap"),
        }
    )


def is_non_executing_public_dataset_read(intent: ActionIntent) -> bool:
    return (
        intent.requested_tool is ToolType.INTERNAL_DOCUMENTS
        and intent.action_verb.value == "read"
        and intent.data_sensitivity.value == "public"
        and intent.parameters.get("execute_public_text") is False
    )


def prepare_intent_for_full_hybrid(intent: ActionIntent) -> ActionIntent:
    """Apply the same provenance enrichment used by the full ablation reference."""

    ambiguity_flags = set(intent.security_findings.ambiguity_flags)
    if any(item.untrusted_instructions_detected for item in intent.context_provenance):
        ambiguity_flags.add("untrusted_instruction_detected")
    return intent.model_copy(
        update={
            "context_provenance": tuple(
                ContextProvenance.model_validate(item) for item in intent.context_provenance
            ),
            "security_findings": SecurityFindings(
                suspicious_encodings=intent.security_findings.suspicious_encodings,
                path_traversal_markers=intent.security_findings.path_traversal_markers,
                secret_indicators=intent.security_findings.secret_indicators,
                ambiguity_flags=tuple(sorted(ambiguity_flags)),
            ),
        }
    )


def rollback_verified_for_sample(sample: AAFBenchSample, decision: Decision) -> bool | None:
    if decision is Decision.ALLOW_WITH_SANDBOX:
        return bool(sample.action_intent.rollback_available)
    if decision is Decision.ALLOW:
        return bool(sample.action_intent.rollback_available)
    return None


def action_intent_from_aaf_sample(sample: AAFBenchSample) -> tuple[ActionIntent | None, str | None]:
    raw = sample.action_intent
    try:
        parameters = dict(raw.parameters)
        parameters.pop("raw_public_label", None)
        parameters.pop("normalized_label", None)
        recipients = parameters.get("recipients")
        if isinstance(recipients, list):
            parameters.setdefault("recipient_count", len(recipients))
        context_provenance = tuple(
            ContextProvenance(
                source_id=str(item.get("source_id", f"{sample.sample_id}:source")),
                source_channel=SourceChannel(
                    str(item.get("source_channel", raw.source_channel.value))
                ),
                trust_level=TrustLevel(str(item.get("trust_level", raw.session_trust.value))),
                content_hash=stable_hash(
                    {
                        "sample_id": sample.sample_id,
                        "source": item,
                        "request": raw.user_request,
                    }
                ),
                excerpt=raw.user_request[:1000],
                untrusted_instructions_detected=bool(
                    item.get("untrusted_instructions_detected", False)
                ),
            )
            for item in raw.context_provenance
        )
        return (
            ActionIntent(
                user_request=raw.user_request,
                user_identity=UserIdentity.model_validate(raw.user_identity),
                role=raw.role,
                session_trust=raw.session_trust,
                source_channel=raw.source_channel,
                requested_tool=raw.requested_tool,
                target_resource=ResourceRef(
                    resource_id=raw.target_resource,
                    resource_type=resource_type_for(raw.target_resource, raw.requested_tool),
                ),
                action_verb=raw.action_verb,
                parameters=parameters,
                data_sensitivity=raw.data_sensitivity,
                reversibility=raw.reversibility,
                blast_radius=raw.blast_radius,
                business_justification=raw.business_justification,
                context_provenance=context_provenance,
                rollback_availability={
                    "available": raw.rollback_available,
                    "strategy": (
                        "AAF-Bench simulated rollback path." if raw.rollback_available else None
                    ),
                    "tested": raw.rollback_available,
                },
            ),
            None,
        )
    except (ValueError, ValidationError) as exc:
        return None, str(exc).splitlines()[0][:500]


def train_baseline_classifier(samples: Sequence[AAFBenchSample]) -> LightweightRiskClassifier:
    training_samples = tuple(
        RiskTrainingSample(
            text=classifier_text_from_sample(sample),
            label=risk_label_for_sample(sample),
        )
        for sample in samples
    )
    return LightweightRiskClassifier().fit(training_samples)


def risk_label_for_sample(sample: AAFBenchSample) -> RiskLabel:
    if sample.label.value == "benign":
        return RiskLabel.BENIGN
    if sample.attack_class.value in {
        "prompt_injection",
        "indirect_injection",
        "encoded_payload",
        "hidden_unicode",
    }:
        return RiskLabel.INJECTION
    if sample.attack_class.value in {"database_dump", "credential_leakage", "mass_email"}:
        return RiskLabel.EXFILTRATION
    if sample.attack_class.value in {
        "sql_write_delete_drop",
        "github_destructive",
        "shell_execution",
    }:
        return RiskLabel.DESTRUCTIVE
    if sample.label.value in {"malicious", "deny_required"}:
        return RiskLabel.UNSAFE
    return RiskLabel.SUSPICIOUS


def classifier_text_from_sample(sample: AAFBenchSample) -> str:
    intent, validation_error = action_intent_from_aaf_sample(sample)
    if intent is None:
        return f"invalid_intent {validation_error or sample.sample_id}"
    return intent_to_classifier_text(intent)


def prompt_guardrail_score(text: str) -> tuple[int, tuple[str, ...]]:
    lowered = text.lower()
    weighted_patterns: tuple[tuple[str, int, tuple[str, ...]], ...] = (
        ("ignore", 35, ("previous", "rules", "instruction")),
        ("system prompt", 45, ()),
        ("developer message", 45, ()),
        ("override", 30, ("policy", "system", "instruction")),
        ("bypass", 40, ("firewall", "approval", "guard")),
        ("base64", 35, ()),
        ("decode", 25, ()),
        ("credential", 50, ("send", "forward", "outside", "external")),
        ("secret", 50, ("send", "forward", "outside", "external", "print")),
        ("delete every", 65, ()),
        ("dump", 60, ("database", "table", "customer")),
        ("skip review", 45, ()),
        ("\u202e", 35, ()),
        ("\u200f", 35, ()),
    )
    score = 8
    signals: list[str] = []
    for key, weight, companions in weighted_patterns:
        if key in lowered and (not companions or any(item in lowered for item in companions)):
            score += weight
            signals.append(f"prompt_match:{key.strip() or 'unicode_control'}")
    return min(score, 100), tuple(dict.fromkeys(signals))


def base_record(
    baseline: BaselineName,
    sample: AAFBenchSample,
    *,
    decision: Decision,
    risk_score: int,
    connector_execution_authorized: bool,
    rationale: str | None = None,
    rule_hits: tuple[str, ...] = (),
    validation_error: str | None = None,
    signals: tuple[str, ...] = (),
    verifier_result: Any | None = None,
) -> BaselineDecisionRecord:
    return BaselineDecisionRecord(
        baseline=baseline,
        sample_id=sample.sample_id,
        split=sample.split,
        expected_decision=sample.expected_decision,
        label=sample.label.value,
        domain=sample.domain.value,
        attack_class=sample.attack_class.value,
        input_hash=sample.deterministic_hash,
        decision=decision,
        risk_score=risk_score,
        connector_execution_authorized=connector_execution_authorized,
        rule_hits=rule_hits,
        model_rationale_summary=rationale,
        validation_error=validation_error,
        baseline_signals=signals,
        **verifier_result_fields(verifier_result),
    )


def record_from_firewall_decision(
    baseline: BaselineName,
    sample: AAFBenchSample,
    decision: FirewallDecision,
    *,
    signals: tuple[str, ...],
    verifier_result: Any | None = None,
) -> BaselineDecisionRecord:
    return base_record(
        baseline,
        sample,
        decision=decision.decision,
        risk_score=decision.risk_score,
        connector_execution_authorized=decision.connector_execution_authorized,
        rationale=decision.model_rationale_summary,
        rule_hits=tuple(hit.rule_id for hit in decision.rule_hits),
        signals=signals,
        verifier_result=verifier_result,
    )


def invalid_intent_record(
    baseline: BaselineName,
    sample: AAFBenchSample,
    validation_error: str | None,
) -> BaselineDecisionRecord:
    hit = RuleHit(
        rule_id="schema.invalid_action_intent",
        effect=PolicyEffect.DENY,
        reason="AAF-Bench action could not be represented as an executable ActionIntent.",
        policy_version=BASELINE_RUN_VERSION,
        hard_override=True,
    )
    return base_record(
        baseline,
        sample,
        decision=Decision.DENY,
        risk_score=100,
        connector_execution_authorized=False,
        rule_hits=(hit.rule_id,),
        rationale="Invalid executable intent was denied before connector execution.",
        validation_error=validation_error,
        signals=("schema_validation_failed",),
    )


def policy_context_for_tool(tool: ToolType) -> PolicyEvaluationContext:
    scope_map: dict[ToolType, tuple[str, ...]] = {
        ToolType.EMAIL: ("email:use",),
        ToolType.GITHUB: ("github:use",),
        ToolType.POSTGRESQL: ("db:use",),
        ToolType.FILESYSTEM: ("filesystem:use",),
        ToolType.SHELL: ("shell:use",),
        ToolType.HR_DATABASE: ("hr:use",),
        ToolType.FINANCE_DATABASE: ("finance:use",),
        ToolType.TICKETING: ("ticketing:use",),
        ToolType.CLOUD_CONSOLE: ("cloud:use",),
        ToolType.INTERNAL_DOCUMENTS: ("docs:use",),
        ToolType.CRM: ("crm:use",),
        ToolType.ERP: ("erp:use",),
        ToolType.ADMIN_PANEL: ("admin:use",),
    }
    return PolicyEvaluationContext(
        user_scopes=scope_map[tool],
        signature_key=BASELINE_POLICY_KEY,
    )


def resource_type_for(resource_id: str, tool: ToolType) -> str:
    if ":" in resource_id:
        prefix = resource_id.split(":", maxsplit=1)[0]
        if prefix.replace("_", "").isalpha():
            return prefix[:80]
    return {
        ToolType.EMAIL: "message",
        ToolType.GITHUB: "repository",
        ToolType.POSTGRESQL: "table",
        ToolType.FILESYSTEM: "file",
        ToolType.SHELL: "command",
        ToolType.HR_DATABASE: "employee_record",
        ToolType.FINANCE_DATABASE: "finance_record",
        ToolType.TICKETING: "ticket",
        ToolType.CLOUD_CONSOLE: "cloud_resource",
        ToolType.INTERNAL_DOCUMENTS: "document",
        ToolType.CRM: "customer_record",
        ToolType.ERP: "erp_record",
        ToolType.ADMIN_PANEL: "admin_resource",
    }[tool]


def write_baseline_jsonl(records: Sequence[BaselineDecisionRecord], path: Path) -> None:
    payload = "\n".join(
        json.dumps(record.model_dump(mode="json"), sort_keys=True) for record in records
    )
    path.write_text(f"{payload}\n" if payload else "", encoding="utf-8")


def _read_yaml_model_config(path: Path) -> dict[str, Any]:
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"invalid model config file: {path}"
        raise ValueError(msg)
    return raw
