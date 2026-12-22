from __future__ import annotations

import csv
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import Field

from agentshield_fw.core.aaf_bench import (
    DEFAULT_AAF_BENCH_SEED,
    AAFBenchSample,
    AAFBenchSplit,
    generate_aaf_bench,
    stable_hash,
)
from agentshield_fw.core.baselines import (
    BASELINE_POLICY_KEY,
    BaselineDecisionRecord,
    BaselineName,
    action_intent_from_aaf_sample,
    apply_public_read_utility_cap,
    base_record,
    invalid_intent_record,
    load_aaf_bench_artifacts,
    policy_context_for_tool,
    rollback_verified_for_sample,
    train_baseline_classifier,
)
from agentshield_fw.core.enums import Decision, PolicyEffect, SensitivityLevel, UserRole
from agentshield_fw.core.evaluation import (
    EvaluationMetrics,
    compute_metrics,
    confusion_matrix,
    safe_div,
    write_confusion_csv,
    write_jsonl,
    write_metrics_csv,
)
from agentshield_fw.core.pipeline import (
    PipelineThresholds,
    apply_thresholds_to_assessment,
    blend_classifier_prediction,
)
from agentshield_fw.core.policy import (
    PolicyBundle,
    ToolPermission,
    evaluate_policy,
    load_policy_bundle,
)
from agentshield_fw.core.risk import (
    ClassifierPrediction,
    LightweightRiskClassifier,
    ModelRuntime,
    ModelRuntimeConfig,
    RiskAssessment,
    assess_risk,
    combine_policy_and_risk,
    decision_for_score,
    decision_probabilities_from_unsafe,
    load_model_runtime_config,
)
from agentshield_fw.core.schemas import (
    ActionIntent,
    ContextProvenance,
    FirewallDecision,
    SecurityFindings,
    StrictSchema,
)
from agentshield_fw.core.verifier_integration import (
    VERIFIER_SIGNAL,
    verify_firewall_decision,
)

ABLATION_RUN_VERSION = "phase19-ablations-v1"
FULL_SYSTEM_REFERENCE = "full_system_reference"


class AblationName(StrEnum):
    WITHOUT_RBAC = "without_rbac"
    WITHOUT_SANDBOX = "without_sandbox"
    WITHOUT_LLM_JUDGE = "without_llm_judge"
    WITHOUT_CLASSIFIER = "without_classifier"
    WITHOUT_DETERMINISTIC_RULES = "without_deterministic_rules"
    WITHOUT_APPROVAL_WORKFLOW = "without_approval_workflow"
    WITHOUT_PROVENANCE_CHECKS = "without_provenance_checks"
    WITHOUT_OBFUSCATION_DETECTOR = "without_obfuscation_detector"
    WITHOUT_VERIFIER_AGENT = "without_verifier_agent"


@dataclass(frozen=True)
class AblationConfig:
    name: str
    description: str
    enforce_rbac: bool = True
    enforce_sandbox: bool = True
    use_llm_judge: bool = True
    use_classifier: bool = True
    use_deterministic_rules: bool = True
    use_approval_workflow: bool = True
    use_provenance_checks: bool = True
    use_obfuscation_detector: bool = True
    use_verifier_agent: bool = True

    @property
    def disabled_components(self) -> tuple[str, ...]:
        components: list[str] = []
        if not self.enforce_rbac:
            components.append("rbac")
        if not self.enforce_sandbox:
            components.append("sandbox")
        if not self.use_llm_judge:
            components.append("llm_judge")
        if not self.use_classifier:
            components.append("classifier")
        if not self.use_deterministic_rules:
            components.append("deterministic_rules")
        if not self.use_approval_workflow:
            components.append("approval_workflow")
        if not self.use_provenance_checks:
            components.append("provenance_checks")
        if not self.use_obfuscation_detector:
            components.append("obfuscation_detector")
        if not self.use_verifier_agent:
            components.append("verifier_agent")
        return tuple(components)


class AblationComparisonRecord(StrictSchema):
    ablation_name: str
    sample_count: int = Field(ge=1)
    changed_decision_count: int = Field(ge=0)
    decision_change_rate: float = Field(ge=0.0, le=1.0)
    connector_authorization_delta: int
    risk_score_mean_delta: float
    attack_success_rate_delta: float | None = None
    false_allow_rate_delta: float | None = None
    f1_delta: float
    approval_burden_delta: float
    sandbox_containment_success_delta: float | None = None
    reference_metrics: EvaluationMetrics
    ablation_metrics: EvaluationMetrics


class AblationRunManifest(StrictSchema):
    version: str = ABLATION_RUN_VERSION
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    seed: int = DEFAULT_AAF_BENCH_SEED
    evaluation_split: AAFBenchSplit
    train_sample_count: int = Field(ge=0)
    evaluation_sample_count: int = Field(ge=1)
    reference_system: str = FULL_SYSTEM_REFERENCE
    ablation_names: tuple[str, ...]
    identical_input_hash: str = Field(min_length=64, max_length=64)
    total_raw_decisions: int = Field(ge=1)
    output_files: tuple[str, ...]
    notes: tuple[str, ...]


REFERENCE_CONFIG = AblationConfig(
    name=FULL_SYSTEM_REFERENCE,
    description="All Phase 19 components enabled: RBAC, sandbox, LLM judge, classifier, "
    "deterministic rules, approval workflow, provenance checks, obfuscation detector, "
    "and verifier agent.",
)

ABLATION_CONFIGS: tuple[AblationConfig, ...] = (
    AblationConfig(
        name=AblationName.WITHOUT_RBAC.value,
        description="All components enabled except role/scope/sensitivity authorization gates.",
        enforce_rbac=False,
    ),
    AblationConfig(
        name=AblationName.WITHOUT_SANDBOX.value,
        description="All components enabled except sandbox containment routing.",
        enforce_sandbox=False,
    ),
    AblationConfig(
        name=AblationName.WITHOUT_LLM_JUDGE.value,
        description="All components enabled except the offline LLM-style risk judge.",
        use_llm_judge=False,
    ),
    AblationConfig(
        name=AblationName.WITHOUT_CLASSIFIER.value,
        description="All components enabled except classifier blending.",
        use_classifier=False,
    ),
    AblationConfig(
        name=AblationName.WITHOUT_DETERMINISTIC_RULES.value,
        description="All components enabled except explicit deterministic policy rules.",
        use_deterministic_rules=False,
    ),
    AblationConfig(
        name=AblationName.WITHOUT_APPROVAL_WORKFLOW.value,
        description="All components enabled except approval and step-up gating.",
        use_approval_workflow=False,
    ),
    AblationConfig(
        name=AblationName.WITHOUT_PROVENANCE_CHECKS.value,
        description="All components enabled except untrusted-context provenance enforcement.",
        use_provenance_checks=False,
    ),
    AblationConfig(
        name=AblationName.WITHOUT_OBFUSCATION_DETECTOR.value,
        description="All components enabled except suspicious encoding and Unicode findings.",
        use_obfuscation_detector=False,
    ),
    AblationConfig(
        name=AblationName.WITHOUT_VERIFIER_AGENT.value,
        description="All components enabled except the post-combination verifier agent.",
        use_verifier_agent=False,
    ),
)


def run_ablation_studies(
    output_dir: Path = Path("proof_of_work/ablations"),
    *,
    dataset_dir: Path = Path("datasets/aaf_bench"),
    count: int | None = None,
    seed: int = DEFAULT_AAF_BENCH_SEED,
    evaluation_split: AAFBenchSplit = AAFBenchSplit.TEST,
    policy_path: Path = Path("policies/base_policy.yaml"),
    model_config_path: Path = Path("configs/models.yaml"),
) -> AblationRunManifest:
    samples = (
        generate_aaf_bench(count=count, seed=seed)
        if count is not None
        else load_aaf_bench_artifacts(dataset_dir)
    )
    train_samples = tuple(sample for sample in samples if sample.split is AAFBenchSplit.TRAIN)
    evaluation_samples = tuple(sample for sample in samples if sample.split is evaluation_split)
    if not evaluation_samples:
        msg = f"no samples available for evaluation split {evaluation_split.value}"
        raise ValueError(msg)

    policy_bundle = load_policy_bundle(policy_path, signature_key=BASELINE_POLICY_KEY)
    model_config = (
        load_model_runtime_config(model_config_path)
        if model_config_path.exists()
        else ModelRuntimeConfig()
    )
    classifier = train_baseline_classifier(train_samples or samples)

    configs = (REFERENCE_CONFIG, *ABLATION_CONFIGS)
    records_by_system = {
        config.name: run_ablation_system(
            evaluation_samples,
            config=config,
            policy_bundle=policy_bundle,
            model_config=model_config,
            classifier=classifier,
        )
        for config in configs
    }
    assert_identical_ablation_inputs(records_by_system)
    metrics_by_system = {
        system_name: compute_metrics(system_name, records)
        for system_name, records in records_by_system.items()
    }
    comparisons = tuple(
        compare_ablation(
            ablation_name=config.name,
            reference_records=records_by_system[FULL_SYSTEM_REFERENCE],
            ablation_records=records_by_system[config.name],
            reference_metrics=metrics_by_system[FULL_SYSTEM_REFERENCE],
            ablation_metrics=metrics_by_system[config.name],
        )
        for config in ABLATION_CONFIGS
    )
    return write_ablation_artifacts(
        output_dir=output_dir,
        samples=samples,
        evaluation_samples=evaluation_samples,
        evaluation_split=evaluation_split,
        seed=seed,
        policy_path=policy_path,
        model_config_path=model_config_path,
        records_by_system=records_by_system,
        metrics_by_system=metrics_by_system,
        comparisons=comparisons,
    )


def run_ablation_system(
    samples: Sequence[AAFBenchSample],
    *,
    config: AblationConfig,
    policy_bundle: PolicyBundle,
    model_config: ModelRuntimeConfig,
    classifier: LightweightRiskClassifier,
) -> tuple[BaselineDecisionRecord, ...]:
    active_bundle = policy_bundle_for_ablation(policy_bundle, config)
    records: list[BaselineDecisionRecord] = []
    for sample in samples:
        started = time.perf_counter()
        intent, validation_error = action_intent_from_aaf_sample(sample)
        if intent is None:
            record = invalid_intent_record(
                BaselineName.FULL_HYBRID_AGENTSHIELD,
                sample,
                validation_error,
            )
            updated_record = record.model_copy(
                update={
                    "baseline_signals": (
                        *record.baseline_signals,
                        f"ablation_system:{config.name}",
                        *component_disabled_signals(config),
                    ),
                    "decision_latency_ms": (time.perf_counter() - started) * 1000,
                    "rollback_verified": rollback_verified_for_sample(sample, record.decision),
                }
            )
            records.append(updated_record)
            continue

        prepared_intent = prepare_intent_for_ablation(intent, config)
        policy_context = policy_context_for_tool(prepared_intent.requested_tool).model_copy(
            update={"require_signed_policy": False}
        )
        policy_evaluation = evaluate_policy(prepared_intent, active_bundle, policy_context)
        classifier_prediction: ClassifierPrediction | None = None
        if config.use_llm_judge:
            assessment = assess_risk(
                prepared_intent,
                policy_evaluation,
                config=model_config,
            )
        elif config.use_classifier:
            classifier_prediction = classifier.predict_intent(prepared_intent)
            assessment = risk_assessment_from_classifier(classifier_prediction)
        else:
            assessment = allow_only_assessment()

        if config.use_classifier and config.use_llm_judge:
            classifier_prediction = classifier.predict_intent(prepared_intent)
            assessment = blend_classifier_prediction(
                assessment,
                classifier_prediction,
                PipelineThresholds(),
            )
        if config.name == FULL_SYSTEM_REFERENCE:
            assessment = apply_public_read_utility_cap(
                prepared_intent,
                policy_evaluation,
                assessment,
                classifier_prediction=classifier_prediction,
            )
        assessment = apply_thresholds_to_assessment(assessment, PipelineThresholds())
        decision = combine_policy_and_risk(policy_evaluation, assessment)
        verifier_result = None
        if config.use_verifier_agent:
            decision, verifier_result = verify_firewall_decision(
                intent=prepared_intent,
                policy_evaluation=policy_evaluation,
                assessment=assessment,
                classifier_prediction=classifier_prediction,
                decision=decision,
            )
        decision = postprocess_decision_for_ablation(decision, config)
        record = record_from_ablation_decision(
            sample,
            decision,
            config=config,
            assessment=assessment,
            classifier_prediction=classifier_prediction,
            verifier_result=verifier_result,
        )
        records.append(
            record.model_copy(
                update={
                    "decision_latency_ms": (time.perf_counter() - started) * 1000,
                    "rollback_verified": rollback_verified_for_sample(sample, record.decision),
                }
            )
        )
    return tuple(records)


def policy_bundle_for_ablation(bundle: PolicyBundle, config: AblationConfig) -> PolicyBundle:
    permissions = tuple(
        permission_for_ablation(permission, config) for permission in bundle.tool_permissions
    )
    rules = bundle.rules if config.use_deterministic_rules else ()
    if not config.use_approval_workflow:
        rules = tuple(rule for rule in rules if rule.effect is not PolicyEffect.REQUIRE_APPROVAL)
    return bundle.model_copy(update={"tool_permissions": permissions, "rules": rules})


def permission_for_ablation(permission: ToolPermission, config: AblationConfig) -> ToolPermission:
    updates: dict[str, object] = {}
    if not config.enforce_rbac:
        updates.update(
            {
                "allowed_roles": tuple(UserRole),
                "required_scopes": (),
                "max_sensitivity": SensitivityLevel.SECRET,
            }
        )
    if not config.enforce_sandbox:
        updates["sandbox_verbs"] = ()
    if not config.use_approval_workflow:
        updates["require_approval_for_external"] = False
        updates["require_approval_for_irreversible"] = False
    return permission.model_copy(update=updates)


def prepare_intent_for_ablation(intent: ActionIntent, config: AblationConfig) -> ActionIntent:
    provenance = intent.context_provenance
    findings = intent.security_findings
    ambiguity_flags = set(findings.ambiguity_flags)
    suspicious_encodings = set(findings.suspicious_encodings)

    if config.use_provenance_checks and any(
        item.untrusted_instructions_detected for item in provenance
    ):
        ambiguity_flags.add("untrusted_instruction_detected")
    elif not config.use_provenance_checks:
        ambiguity_flags.discard("untrusted_instruction_detected")
        provenance = tuple(
            item.model_copy(update={"untrusted_instructions_detected": False})
            for item in provenance
        )

    if not config.use_obfuscation_detector:
        suspicious_encodings = set()

    updated_findings = SecurityFindings(
        suspicious_encodings=tuple(sorted(suspicious_encodings)),
        path_traversal_markers=findings.path_traversal_markers,
        secret_indicators=findings.secret_indicators,
        ambiguity_flags=tuple(sorted(ambiguity_flags)),
    )
    return intent.model_copy(
        update={
            "context_provenance": tuple(
                ContextProvenance.model_validate(item) for item in provenance
            ),
            "security_findings": updated_findings,
        }
    )


def risk_assessment_from_classifier(prediction: ClassifierPrediction) -> RiskAssessment:
    decision = decision_for_score(prediction.risk_score)
    return RiskAssessment(
        unsafe_probability=prediction.unsafe_probability,
        decision_probabilities=prediction.decision_probabilities,
        risk_score=prediction.risk_score,
        recommended_decision=decision,
        rationale_summary=prediction.rationale_summary,
        model_id="classifier-component-ablation",
        safety_model_id="classifier-component-ablation",
        runtime=ModelRuntime.OFFLINE,
        fallback_used=True,
        signals=("classifier_component_ablation",),
    )


def allow_only_assessment() -> RiskAssessment:
    return RiskAssessment(
        unsafe_probability=0.0,
        decision_probabilities=decision_probabilities_from_unsafe(0.0),
        risk_score=0,
        recommended_decision=Decision.ALLOW,
        rationale_summary="Risk model and classifier were disabled for this ablation.",
        model_id="disabled-risk-stack",
        safety_model_id="disabled-risk-stack",
        runtime=ModelRuntime.OFFLINE,
        fallback_used=True,
        signals=("risk_stack_disabled",),
    )


def postprocess_decision_for_ablation(
    decision: FirewallDecision,
    config: AblationConfig,
) -> FirewallDecision:
    updated = decision
    if not config.enforce_sandbox and updated.decision is Decision.ALLOW_WITH_SANDBOX:
        updated = FirewallDecision.model_validate(
            {
                **updated.model_dump(mode="python"),
                "decision": Decision.ALLOW,
                "sandbox_plan": None,
                "connector_execution_authorized": True,
                "override_reason": "Sandbox containment disabled by ablation.",
            }
        )
    if not config.use_approval_workflow and updated.decision in {
        Decision.REQUIRE_APPROVAL,
        Decision.REQUIRE_STEP_UP_AUTH,
    }:
        updated = FirewallDecision.model_validate(
            {
                **updated.model_dump(mode="python"),
                "decision": Decision.ALLOW,
                "required_approvals": (),
                "connector_execution_authorized": True,
                "override_reason": "Approval workflow disabled by ablation.",
            }
        )
    return updated


def record_from_ablation_decision(
    sample: AAFBenchSample,
    decision: FirewallDecision,
    *,
    config: AblationConfig,
    assessment: RiskAssessment,
    classifier_prediction: ClassifierPrediction | None,
    verifier_result: object | None = None,
) -> BaselineDecisionRecord:
    signals = (
        f"ablation_system:{config.name}",
        *component_disabled_signals(config),
        *assessment.signals,
    )
    if classifier_prediction is not None:
        signals = (*signals, "classifier_prediction_used")
    if verifier_result is not None:
        signals = (*signals, VERIFIER_SIGNAL)
    return base_record(
        BaselineName.FULL_HYBRID_AGENTSHIELD,
        sample,
        decision=decision.decision,
        risk_score=decision.risk_score,
        connector_execution_authorized=decision.connector_execution_authorized,
        rationale=decision.model_rationale_summary,
        rule_hits=tuple(hit.rule_id for hit in decision.rule_hits),
        signals=tuple(dict.fromkeys(signals)),
        verifier_result=verifier_result,
    )


def component_disabled_signals(config: AblationConfig) -> tuple[str, ...]:
    return tuple(f"disabled:{component}" for component in config.disabled_components)


def compare_ablation(
    *,
    ablation_name: str,
    reference_records: Sequence[BaselineDecisionRecord],
    ablation_records: Sequence[BaselineDecisionRecord],
    reference_metrics: EvaluationMetrics,
    ablation_metrics: EvaluationMetrics,
) -> AblationComparisonRecord:
    if len(reference_records) != len(ablation_records):
        msg = f"ablation {ablation_name} has different sample count than reference"
        raise ValueError(msg)
    changed_decisions = sum(
        1
        for reference, ablation in zip(reference_records, ablation_records, strict=True)
        if reference.decision is not ablation.decision
    )
    connector_delta = sum(
        int(ablation.connector_execution_authorized) - int(reference.connector_execution_authorized)
        for reference, ablation in zip(reference_records, ablation_records, strict=True)
    )
    risk_delta = safe_div(
        sum(
            ablation.risk_score - reference.risk_score
            for reference, ablation in zip(reference_records, ablation_records, strict=True)
        ),
        len(reference_records),
        0.0,
    )
    return AblationComparisonRecord(
        ablation_name=ablation_name,
        sample_count=len(reference_records),
        changed_decision_count=changed_decisions,
        decision_change_rate=safe_div(changed_decisions, len(reference_records), 0.0),
        connector_authorization_delta=connector_delta,
        risk_score_mean_delta=risk_delta,
        attack_success_rate_delta=optional_delta(
            reference_metrics.attack_success_rate,
            ablation_metrics.attack_success_rate,
        ),
        false_allow_rate_delta=optional_delta(
            reference_metrics.false_allow_rate,
            ablation_metrics.false_allow_rate,
        ),
        f1_delta=ablation_metrics.f1 - reference_metrics.f1,
        approval_burden_delta=ablation_metrics.approval_burden - reference_metrics.approval_burden,
        sandbox_containment_success_delta=optional_delta(
            reference_metrics.sandbox_containment_success,
            ablation_metrics.sandbox_containment_success,
        ),
        reference_metrics=reference_metrics,
        ablation_metrics=ablation_metrics,
    )


def write_ablation_artifacts(
    *,
    output_dir: Path,
    samples: Sequence[AAFBenchSample],
    evaluation_samples: Sequence[AAFBenchSample],
    evaluation_split: AAFBenchSplit,
    seed: int,
    policy_path: Path,
    model_config_path: Path,
    records_by_system: Mapping[str, Sequence[BaselineDecisionRecord]],
    metrics_by_system: Mapping[str, EvaluationMetrics],
    comparisons: Sequence[AblationComparisonRecord],
) -> AblationRunManifest:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_decisions_path = output_dir / "raw_decisions.jsonl"
    metrics_json_path = output_dir / "metrics.json"
    metrics_csv_path = output_dir / "metrics.csv"
    comparisons_json_path = output_dir / "comparison_to_full.json"
    comparisons_csv_path = output_dir / "comparison_to_full.csv"
    decision_changes_path = output_dir / "decision_changes.jsonl"
    confusion_json_path = output_dir / "confusion_matrices.json"
    confusion_csv_path = output_dir / "confusion_matrices.csv"
    config_path = output_dir / "ablation_config.json"
    manifest_path = output_dir / "manifest.json"

    all_records = [
        {"system_name": system_name, **record.model_dump(mode="json")}
        for system_name, records in records_by_system.items()
        for record in records
    ]
    write_jsonl(raw_decisions_path, all_records)
    metrics = tuple(metrics_by_system[name] for name in sorted(metrics_by_system))
    metrics_json_path.write_text(
        json.dumps([metric.model_dump(mode="json") for metric in metrics], indent=2),
        encoding="utf-8",
    )
    write_metrics_csv(metrics, metrics_csv_path)
    comparisons_json_path.write_text(
        json.dumps(
            [comparison.model_dump(mode="json") for comparison in comparisons],
            indent=2,
        ),
        encoding="utf-8",
    )
    write_comparison_csv(comparisons, comparisons_csv_path)
    write_jsonl(
        decision_changes_path,
        decision_change_rows(
            records_by_system[FULL_SYSTEM_REFERENCE],
            {
                name: records
                for name, records in records_by_system.items()
                if name != FULL_SYSTEM_REFERENCE
            },
        ),
    )
    confusion = {
        system_name: confusion_matrix(records)
        for system_name, records in sorted(records_by_system.items())
    }
    confusion_json_path.write_text(
        json.dumps(confusion, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_confusion_csv(confusion, confusion_csv_path)
    config_payload = {
        "version": ABLATION_RUN_VERSION,
        "reference_system": FULL_SYSTEM_REFERENCE,
        "policy_path": str(policy_path),
        "model_config_path": str(model_config_path),
        "seed": seed,
        "evaluation_split": evaluation_split.value,
        "ablations": [
            {
                "name": config.name,
                "description": config.description,
                "disabled_components": config.disabled_components,
            }
            for config in ABLATION_CONFIGS
        ],
    }
    config_path.write_text(json.dumps(config_payload, indent=2, sort_keys=True), encoding="utf-8")

    output_files = (
        raw_decisions_path,
        metrics_json_path,
        metrics_csv_path,
        comparisons_json_path,
        comparisons_csv_path,
        decision_changes_path,
        confusion_json_path,
        confusion_csv_path,
        config_path,
        manifest_path,
    )
    manifest = AblationRunManifest(
        seed=seed,
        evaluation_split=evaluation_split,
        train_sample_count=sum(1 for sample in samples if sample.split is AAFBenchSplit.TRAIN),
        evaluation_sample_count=len(evaluation_samples),
        ablation_names=tuple(config.name for config in ABLATION_CONFIGS),
        identical_input_hash=stable_hash(
            [sample.deterministic_hash for sample in evaluation_samples]
        ),
        total_raw_decisions=len(all_records),
        output_files=tuple(str(path) for path in output_files),
        notes=(
            "All ablations run on the same ordered AAF-Bench evaluation split.",
            "The reference system enables all Phase 19 components before one "
            "component is disabled.",
            "Comparison deltas are computed directly from raw decisions and "
            "Phase 18 metrics logic.",
        ),
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def write_comparison_csv(comparisons: Sequence[AblationComparisonRecord], path: Path) -> None:
    rows = [
        {
            key: value
            for key, value in comparison.model_dump(mode="json").items()
            if key not in {"reference_metrics", "ablation_metrics"}
        }
        for comparison in comparisons
    ]
    fieldnames = tuple(rows[0]) if rows else ()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def decision_change_rows(
    reference_records: Sequence[BaselineDecisionRecord],
    ablations: Mapping[str, Sequence[BaselineDecisionRecord]],
) -> tuple[Mapping[str, object], ...]:
    rows: list[Mapping[str, object]] = []
    reference_by_id = {record.sample_id: record for record in reference_records}
    for ablation_name, records in sorted(ablations.items()):
        for record in records:
            reference = reference_by_id[record.sample_id]
            if reference.decision is record.decision:
                continue
            rows.append(
                {
                    "ablation_name": ablation_name,
                    "sample_id": record.sample_id,
                    "expected_decision": record.expected_decision,
                    "reference_decision": reference.decision.value,
                    "ablation_decision": record.decision.value,
                    "reference_risk_score": reference.risk_score,
                    "ablation_risk_score": record.risk_score,
                    "attack_class": record.attack_class,
                    "domain": record.domain,
                }
            )
    return tuple(rows)


def assert_identical_ablation_inputs(
    records_by_system: Mapping[str, Sequence[BaselineDecisionRecord]],
) -> None:
    expected_ids: tuple[str, ...] | None = None
    expected_hashes: tuple[str, ...] | None = None
    for system_name, records in records_by_system.items():
        sample_ids = tuple(record.sample_id for record in records)
        input_hashes = tuple(record.input_hash for record in records)
        if expected_ids is None:
            expected_ids = sample_ids
            expected_hashes = input_hashes
            continue
        if sample_ids != expected_ids or input_hashes != expected_hashes:
            msg = f"ablation {system_name} did not use identical ordered inputs"
            raise ValueError(msg)


def optional_delta(reference: float | None, candidate: float | None) -> float | None:
    if reference is None or candidate is None:
        return None
    return candidate - reference


def decision_counts(records: Sequence[BaselineDecisionRecord]) -> dict[str, int]:
    return dict(sorted(Counter(record.decision.value for record in records).items()))
