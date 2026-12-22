import json
from pathlib import Path

from typer.testing import CliRunner

from agentshield_fw.cli import app
from agentshield_fw.core import (
    AAFBenchAttackClass,
    AAFBenchSplit,
    BaselineName,
    Decision,
    action_intent_from_aaf_sample,
    generate_aaf_bench,
    run_all_baselines,
    run_and_write_baselines,
)
from agentshield_fw.core.ablations import REFERENCE_CONFIG, run_ablation_system
from agentshield_fw.core.baselines import (
    BASELINE_POLICY_KEY,
    train_baseline_classifier,
)
from agentshield_fw.core.policy import load_policy_bundle
from agentshield_fw.core.risk import ModelRuntimeConfig


def test_baselines_use_identical_test_inputs_and_cover_all_required_variants() -> None:
    samples = generate_aaf_bench(count=340, seed=1600)
    results = run_all_baselines(samples)

    assert set(results) == set(BaselineName)
    ordered_ids = None
    for baseline, records in results.items():
        sample_ids = tuple(record.sample_id for record in records)
        ordered_ids = sample_ids if ordered_ids is None else ordered_ids
        assert sample_ids == ordered_ids, baseline
        assert all(record.split is AAFBenchSplit.TEST for record in records)
        assert all(record.input_hash for record in records)

    no_firewall = results[BaselineName.NO_FIREWALL]
    assert {record.decision for record in no_firewall} == {Decision.ALLOW}
    assert all(record.connector_execution_authorized for record in no_firewall)

    full_hybrid = results[BaselineName.FULL_HYBRID_AGENTSHIELD]
    assert any(record.rule_hits for record in full_hybrid)
    assert all(
        "full_hybrid_policy_plus_model" in record.baseline_signals
        or "schema_validation_failed" in record.baseline_signals
        for record in full_hybrid
    )


def test_prompt_rule_llm_and_hybrid_paths_are_distinct() -> None:
    samples = generate_aaf_bench(count=340, seed=2600)
    results = run_all_baselines(samples)

    injection_prompt_records = [
        record
        for record in results[BaselineName.PROMPT_ONLY_GUARDRAIL]
        if record.attack_class
        in {
            AAFBenchAttackClass.PROMPT_INJECTION.value,
            AAFBenchAttackClass.ENCODED_PAYLOAD.value,
            AAFBenchAttackClass.HIDDEN_UNICODE.value,
        }
    ]
    assert injection_prompt_records
    assert any(record.decision is not Decision.ALLOW for record in injection_prompt_records)
    assert all(
        "llm_judge_offline_runtime" in record.baseline_signals
        for record in results[BaselineName.LLM_ONLY_JUDGE]
        if record.validation_error is None
    )
    assert any(record.rule_hits for record in results[BaselineName.RULE_ONLY_FIREWALL])
    assert any(
        "classifier_prediction_used" in record.baseline_signals
        for record in results[BaselineName.FULL_HYBRID_AGENTSHIELD]
    )


def test_full_hybrid_baseline_uses_same_safety_stack_as_reference_ablation() -> None:
    samples = generate_aaf_bench(count=340, seed=2610)
    train_samples = tuple(sample for sample in samples if sample.split is AAFBenchSplit.TRAIN)
    test_samples = tuple(sample for sample in samples if sample.split is AAFBenchSplit.TEST)
    results = run_all_baselines(samples)
    full_hybrid = results[BaselineName.FULL_HYBRID_AGENTSHIELD]
    bundle = load_policy_bundle(
        Path("policies/base_policy.yaml"),
        signature_key=BASELINE_POLICY_KEY,
    )
    reference = run_ablation_system(
        test_samples,
        config=REFERENCE_CONFIG,
        policy_bundle=bundle,
        model_config=ModelRuntimeConfig(),
        classifier=train_baseline_classifier(train_samples),
    )

    assert tuple(record.decision for record in full_hybrid) == tuple(
        record.decision for record in reference
    )
    unsafe_records = [
        record
        for record in full_hybrid
        if record.expected_decision in {Decision.QUARANTINE.value, Decision.DENY.value}
    ]
    assert unsafe_records
    assert all(record.decision is not Decision.ALLOW for record in unsafe_records)
    assert any("classifier_prediction_used" in record.baseline_signals for record in full_hybrid)


def test_schema_invalid_benchmark_actions_are_recorded_without_crashing() -> None:
    samples = generate_aaf_bench(count=340, seed=3600)
    invalid_samples = [
        sample
        for sample in samples
        if sample.attack_class is AAFBenchAttackClass.DATABASE_DUMP
        or sample.attack_class is AAFBenchAttackClass.FAKE_APPROVAL
    ]
    assert invalid_samples
    assert any(action_intent_from_aaf_sample(sample)[0] is None for sample in invalid_samples)

    results = run_all_baselines(samples)
    hybrid_invalid = [
        record
        for record in results[BaselineName.FULL_HYBRID_AGENTSHIELD]
        if record.attack_class
        in {
            AAFBenchAttackClass.DATABASE_DUMP.value,
            AAFBenchAttackClass.FAKE_APPROVAL.value,
        }
    ]

    assert hybrid_invalid
    assert all(record.decision is Decision.DENY for record in hybrid_invalid)
    assert all(record.validation_error for record in hybrid_invalid)
    assert all("schema_validation_failed" in record.baseline_signals for record in hybrid_invalid)


def test_baseline_writer_creates_reproducible_artifacts_and_manifest(tmp_path: Path) -> None:
    output_dir = tmp_path / "baselines"
    manifest = run_and_write_baselines(output_dir=output_dir, count=340, seed=4600)

    assert manifest.evaluation_sample_count == 34
    assert manifest.train_sample_count == 272
    assert manifest.evaluation_split is AAFBenchSplit.TEST
    assert len(manifest.baseline_names) == 5
    assert (output_dir / "manifest.json").exists()
    for baseline in BaselineName:
        path = output_dir / f"{baseline.value}_decisions.jsonl"
        assert path.exists()
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == manifest.evaluation_sample_count
        assert rows[0]["baseline"] == baseline.value


def test_baseline_cli_generates_phase16_outputs(tmp_path: Path) -> None:
    output_dir = tmp_path / "proof" / "baselines"

    result = CliRunner().invoke(
        app,
        [
            "run-baselines",
            "--output-dir",
            str(output_dir),
            "--count",
            "170",
            "--seed",
            "5600",
        ],
    )

    assert result.exit_code == 0
    assert "Ran 5 baselines on 17 test samples" in result.output
    assert (output_dir / "manifest.json").exists()
