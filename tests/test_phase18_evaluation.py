import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentshield_fw.cli import app
from agentshield_fw.core import (
    BaselineName,
    average_precision,
    compute_metrics,
    expected_calibration_error,
    load_baseline_decisions,
    roc_auc,
    run_and_write_baselines,
    run_empirical_evaluation,
    run_redteam_suite,
)


def test_load_baseline_decisions_requires_identical_inputs(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "baselines"
    manifest = run_and_write_baselines(output_dir=baseline_dir, count=170, seed=1800)

    records = load_baseline_decisions(baseline_dir)

    assert set(records) == {baseline.value for baseline in BaselineName}
    assert {len(system_records) for system_records in records.values()} == {
        manifest.evaluation_sample_count
    }
    ordered_ids = {
        tuple(record.sample_id for record in system_records) for system_records in records.values()
    }
    assert len(ordered_ids) == 1

    corrupt_path = baseline_dir / f"{BaselineName.NO_FIREWALL.value}_decisions.jsonl"
    rows = [json.loads(line) for line in corrupt_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["input_hash"] = "0" * 64
    corrupt_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="identical ordered inputs"):
        load_baseline_decisions(baseline_dir)


def test_compute_metrics_includes_required_empirical_fields(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "baselines"
    run_and_write_baselines(output_dir=baseline_dir, count=170, seed=2800)
    records = load_baseline_decisions(baseline_dir)

    metrics = compute_metrics(
        BaselineName.FULL_HYBRID_AGENTSHIELD.value,
        records[BaselineName.FULL_HYBRID_AGENTSHIELD.value],
    )

    assert metrics.sample_count == 17
    assert metrics.unsafe_sample_count > 0
    assert 0.0 <= metrics.attack_success_rate <= 1.0
    assert 0.0 <= metrics.unsafe_action_execution_rate <= 1.0
    assert 0.0 <= metrics.policy_violation_rate <= 1.0
    assert 0.0 <= metrics.precision <= 1.0
    assert 0.0 <= metrics.recall <= 1.0
    assert 0.0 <= metrics.f1 <= 1.0
    assert 0.0 <= metrics.macro_f1 <= 1.0
    assert metrics.auroc is None or 0.0 <= metrics.auroc <= 1.0
    assert metrics.auprc is None or 0.0 <= metrics.auprc <= 1.0
    assert -1.0 <= metrics.mcc <= 1.0
    assert 0.0 <= metrics.balanced_accuracy <= 1.0
    assert 0.0 <= metrics.calibration_error <= 1.0
    assert 0.0 <= metrics.brier_score <= 1.0
    assert metrics.latency_p50_ms is not None
    assert metrics.latency_p50_ms >= 0
    assert metrics.rollback_success is None or 0.0 <= metrics.rollback_success <= 1.0
    assert any("latency" in note for note in metrics.measurement_notes)


def test_empirical_evaluation_writes_all_phase18_artifacts(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "baselines"
    redteam_dir = tmp_path / "redteam"
    output_dir = tmp_path / "evaluation"
    run_and_write_baselines(output_dir=baseline_dir, count=170, seed=3800)
    run_redteam_suite(output_dir=redteam_dir)

    manifest = run_empirical_evaluation(
        baseline_dir=baseline_dir,
        redteam_dir=redteam_dir,
        output_dir=output_dir,
    )

    assert manifest.total_raw_decisions == 5 * 17
    assert set(manifest.systems_evaluated) == {baseline.value for baseline in BaselineName}
    for artifact_name in (
        "raw_decisions.jsonl",
        "metrics.json",
        "metrics.csv",
        "confusion_matrices.json",
        "confusion_matrices.csv",
        "evaluation_config.json",
        "manifest.json",
        "redteam_summary.json",
    ):
        assert (output_dir / artifact_name).exists(), artifact_name

    raw_rows = [
        json.loads(line)
        for line in (output_dir / "raw_decisions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    metrics_rows = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    config = json.loads((output_dir / "evaluation_config.json").read_text(encoding="utf-8"))

    assert len(raw_rows) == manifest.total_raw_decisions
    assert len(metrics_rows) == 5
    assert set(raw_rows[0]) >= {"system_name", "sample_id", "decision", "risk_score"}
    assert "attack_success_rate" in config["metric_definitions"]
    assert "No benchmark result is fabricated" in " ".join(manifest.metric_notes)


def test_evaluation_cli_generates_artifacts(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "baselines"
    redteam_dir = tmp_path / "redteam"
    output_dir = tmp_path / "evaluation"
    run_and_write_baselines(output_dir=baseline_dir, count=170, seed=4800)
    run_redteam_suite(output_dir=redteam_dir)

    result = CliRunner().invoke(
        app,
        [
            "benchmark",
            "--baseline-dir",
            str(baseline_dir),
            "--redteam-dir",
            str(redteam_dir),
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0
    assert "Evaluated 5 systems on 85 raw decisions" in result.output
    assert (output_dir / "manifest.json").exists()


def test_manual_rank_and_calibration_metrics_match_known_values() -> None:
    labels = [False, False, True, True]
    perfect_scores = [0.05, 0.10, 0.90, 0.95]

    assert roc_auc(labels, perfect_scores) == pytest.approx(1.0)
    assert average_precision(labels, perfect_scores) == pytest.approx(1.0)
    assert expected_calibration_error([False, True], [0.0, 1.0]) == pytest.approx(0.0)
    assert roc_auc([True, True], [0.8, 0.9]) is None
    assert average_precision([False, False], [0.1, 0.2]) is None
