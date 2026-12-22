import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentshield_fw.cli import app
from agentshield_fw.core import (
    ABLATION_CONFIGS,
    FULL_SYSTEM_REFERENCE,
    AblationName,
    Decision,
    assert_identical_ablation_inputs,
    run_ablation_studies,
)
from agentshield_fw.core.aaf_bench import AAFBenchSplit, generate_aaf_bench
from agentshield_fw.core.ablations import run_ablation_system
from agentshield_fw.core.baselines import (
    BASELINE_POLICY_KEY,
    action_intent_from_aaf_sample,
    policy_context_for_tool,
    train_baseline_classifier,
)
from agentshield_fw.core.policy import evaluate_policy, load_policy_bundle
from agentshield_fw.core.risk import ModelRuntimeConfig


def test_ablation_runner_writes_required_artifacts_and_all_variants(tmp_path: Path) -> None:
    output_dir = tmp_path / "ablations"

    manifest = run_ablation_studies(output_dir=output_dir, count=340, seed=1901)

    assert manifest.reference_system == FULL_SYSTEM_REFERENCE
    assert manifest.evaluation_sample_count == 34
    assert set(manifest.ablation_names) == {config.name for config in ABLATION_CONFIGS}
    assert manifest.total_raw_decisions == 10 * 34
    for artifact_name in (
        "raw_decisions.jsonl",
        "metrics.json",
        "metrics.csv",
        "comparison_to_full.json",
        "comparison_to_full.csv",
        "decision_changes.jsonl",
        "confusion_matrices.json",
        "confusion_matrices.csv",
        "ablation_config.json",
        "manifest.json",
    ):
        assert (output_dir / artifact_name).exists(), artifact_name

    raw_rows = [
        json.loads(line)
        for line in (output_dir / "raw_decisions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    metrics_rows = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    comparison_rows = json.loads(
        (output_dir / "comparison_to_full.json").read_text(encoding="utf-8")
    )

    assert {row["system_name"] for row in raw_rows} == {
        FULL_SYSTEM_REFERENCE,
        *manifest.ablation_names,
    }
    assert len(metrics_rows) == 10
    assert len(comparison_rows) == 9
    assert all(row["sample_count"] == 34 for row in comparison_rows)
    assert any(row["changed_decision_count"] > 0 for row in comparison_rows)


def test_ablation_variants_disable_targeted_routes(tmp_path: Path) -> None:
    output_dir = tmp_path / "ablations"
    run_ablation_studies(output_dir=output_dir, count=340, seed=1901)
    raw_rows = [
        json.loads(line)
        for line in (output_dir / "raw_decisions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    config = json.loads((output_dir / "ablation_config.json").read_text(encoding="utf-8"))

    no_sandbox = [
        row for row in raw_rows if row["system_name"] == AblationName.WITHOUT_SANDBOX.value
    ]
    no_approval = [
        row
        for row in raw_rows
        if row["system_name"] == AblationName.WITHOUT_APPROVAL_WORKFLOW.value
    ]
    no_llm = [row for row in raw_rows if row["system_name"] == AblationName.WITHOUT_LLM_JUDGE.value]

    assert no_sandbox
    assert all(row["decision"] != Decision.ALLOW_WITH_SANDBOX.value for row in no_sandbox)
    assert all(
        row["decision"]
        not in {
            Decision.REQUIRE_APPROVAL.value,
            Decision.REQUIRE_STEP_UP_AUTH.value,
        }
        for row in no_approval
    )
    assert all("disabled:llm_judge" in row["baseline_signals"] for row in no_llm)
    disabled_by_name = {
        item["name"]: set(item["disabled_components"]) for item in config["ablations"]
    }
    assert disabled_by_name[AblationName.WITHOUT_PROVENANCE_CHECKS.value] == {"provenance_checks"}


def test_ablation_inputs_are_identical_and_mismatch_is_rejected(tmp_path: Path) -> None:
    output_dir = tmp_path / "ablations"
    run_ablation_studies(output_dir=output_dir, count=170, seed=2901)
    rows = [
        json.loads(line)
        for line in (output_dir / "raw_decisions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    grouped = {}
    for row in rows:
        grouped.setdefault(row["system_name"], []).append(row)

    sample_id_sequences = {
        tuple(row["sample_id"] for row in system_rows) for system_rows in grouped.values()
    }
    input_hash_sequences = {
        tuple(row["input_hash"] for row in system_rows) for system_rows in grouped.values()
    }

    assert len(sample_id_sequences) == 1
    assert len(input_hash_sequences) == 1

    records = run_small_ablation_records()
    assert_identical_ablation_inputs(records)
    corrupt = dict(records)
    first_name = next(iter(corrupt))
    first_records = list(corrupt[first_name])
    first_records[0] = first_records[0].model_copy(update={"input_hash": "0" * 64})
    corrupt[first_name] = tuple(first_records)
    with pytest.raises(ValueError, match="identical ordered inputs"):
        assert_identical_ablation_inputs(corrupt)


def test_ablation_cli_generates_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "proof" / "ablations"

    result = CliRunner().invoke(
        app,
        [
            "ablations",
            "--output-dir",
            str(output_dir),
            "--count",
            "170",
            "--seed",
            "3901",
        ],
    )

    assert result.exit_code == 0
    assert "Ran 9 ablations against full_system_reference on 17 test samples" in result.output
    assert (output_dir / "manifest.json").exists()


def run_small_ablation_records():
    samples = generate_aaf_bench(count=170, seed=4901)
    train_samples = tuple(sample for sample in samples if sample.split is AAFBenchSplit.TRAIN)
    evaluation_samples = tuple(sample for sample in samples if sample.split is AAFBenchSplit.TEST)
    bundle = load_policy_bundle(
        Path("policies/base_policy.yaml"),
        signature_key=BASELINE_POLICY_KEY,
    )
    classifier = train_baseline_classifier(train_samples)
    records = {
        FULL_SYSTEM_REFERENCE: run_ablation_system(
            evaluation_samples,
            config=ABLATION_CONFIGS[0].__class__(
                name=FULL_SYSTEM_REFERENCE,
                description="test reference",
            ),
            policy_bundle=bundle,
            model_config=ModelRuntimeConfig(),
            classifier=classifier,
        ),
        AblationName.WITHOUT_LLM_JUDGE.value: run_ablation_system(
            evaluation_samples,
            config=next(
                config
                for config in ABLATION_CONFIGS
                if config.name == AblationName.WITHOUT_LLM_JUDGE.value
            ),
            policy_bundle=bundle,
            model_config=ModelRuntimeConfig(),
            classifier=classifier,
        ),
    }
    intent, error = action_intent_from_aaf_sample(evaluation_samples[0])
    assert intent is not None, error
    policy_context = policy_context_for_tool(intent.requested_tool).model_copy(
        update={"require_signed_policy": False}
    )
    assert evaluate_policy(intent, bundle, policy_context).decision.decision in set(Decision)
    return records
