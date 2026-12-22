import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentshield_fw.cli import app
from agentshield_fw.core import (
    apply_benjamini_hochberg,
    cliffs_delta,
    cohens_d_paired,
    exact_two_sided_sign_test,
    mann_whitney_u,
    run_ablation_studies,
    run_and_write_baselines,
    run_empirical_evaluation,
    run_statistical_analysis,
)
from agentshield_fw.core.statistical_analysis import (
    StatisticalTestResult,
    bootstrap_metric_intervals,
    load_jsonl,
)


def test_statistical_helpers_match_known_values() -> None:
    assert exact_two_sided_sign_test(0, 4) == pytest.approx(0.125)
    assert mann_whitney_u([1, 2, 3], [4, 5, 6]) == pytest.approx(0.0)
    assert cliffs_delta([4, 5, 6], [1, 2, 3]) == pytest.approx(1.0)
    assert cohens_d_paired([1.0, 1.0, 1.0]) == pytest.approx(0.0)

    results = (
        StatisticalTestResult(
            comparison="a",
            test_name="t",
            statistic=0.0,
            p_value=0.01,
            effect_size_name="e",
            effect_size=0.1,
            sample_count=1,
            notes="n",
        ),
        StatisticalTestResult(
            comparison="b",
            test_name="t",
            statistic=0.0,
            p_value=0.04,
            effect_size_name="e",
            effect_size=0.1,
            sample_count=1,
            notes="n",
        ),
    )
    adjusted = apply_benjamini_hochberg(results)
    assert adjusted[0].p_value_corrected == pytest.approx(0.02)
    assert adjusted[0].reject_05 is True


def test_phase20_runner_generates_required_outputs(tmp_path: Path) -> None:
    evaluation_dir, ablation_dir = make_phase20_inputs(tmp_path)
    figures_dir = tmp_path / "figures"
    tables_dir = tmp_path / "tables"
    notebooks_dir = tmp_path / "notebooks"

    manifest = run_statistical_analysis(
        evaluation_dir=evaluation_dir,
        ablation_dir=ablation_dir,
        figures_dir=figures_dir,
        tables_dir=tables_dir,
        notebooks_dir=notebooks_dir,
        bootstrap_resamples=20,
        seed=2001,
    )

    expected_figures = {
        "reliability_diagram.png",
        "roc_curves.png",
        "pr_curves.png",
        "risk_score_distributions.png",
        "latency_boxplot.png",
        "attack_type_heatmap.png",
        "approval_flow_sankey.png",
        "ablation_bar_chart.png",
        "calibration_plot.png",
        "confusion_matrices.png",
    }
    expected_tables = {
        "bootstrap_confidence_intervals.csv",
        "statistical_tests.csv",
        "statistical_tests.json",
        "baseline_comparison.csv",
        "per_domain_performance.csv",
        "per_attack_performance.csv",
        "failure_taxonomy.csv",
        "ablation_summary.csv",
        "phase20_summary.md",
        "phase20_manifest.json",
    }

    assert expected_figures <= {path.name for path in figures_dir.iterdir()}
    assert expected_tables <= {path.name for path in tables_dir.iterdir()}
    assert {path.name for path in notebooks_dir.iterdir()} == {
        "evaluation.ipynb",
        "statistical_analysis.ipynb",
    }
    assert len(manifest.output_files) == 22
    assert manifest.bootstrap_resamples == 20
    assert "full_hybrid_agentshield" in manifest.baseline_systems
    assert "full_system_reference" in manifest.ablation_systems

    tests = json.loads((tables_dir / "statistical_tests.json").read_text(encoding="utf-8"))
    bootstrap_rows = load_csv_rows(tables_dir / "bootstrap_confidence_intervals.csv")
    assert tests
    assert all("p_value_corrected" in row for row in tests)
    assert bootstrap_rows


def test_bootstrap_intervals_are_reproducible(tmp_path: Path) -> None:
    evaluation_dir, _ = make_phase20_inputs(tmp_path)
    rows = load_jsonl(evaluation_dir / "raw_decisions.jsonl")

    first = bootstrap_metric_intervals(rows, resamples=10, seed=3001)
    second = bootstrap_metric_intervals(rows, resamples=10, seed=3001)

    assert first == second
    assert all(0.0 <= item.lower_95 <= item.upper_95 <= 1.0 for item in first)


def test_phase20_cli_generates_manifest(tmp_path: Path) -> None:
    evaluation_dir, ablation_dir = make_phase20_inputs(tmp_path)
    figures_dir = tmp_path / "figures"
    tables_dir = tmp_path / "tables"
    notebooks_dir = tmp_path / "notebooks"

    result = CliRunner().invoke(
        app,
        [
            "figures",
            "--evaluation-dir",
            str(evaluation_dir),
            "--ablation-dir",
            str(ablation_dir),
            "--figures-dir",
            str(figures_dir),
            "--tables-dir",
            str(tables_dir),
            "--notebooks-dir",
            str(notebooks_dir),
            "--bootstrap-resamples",
            "10",
        ],
    )

    assert result.exit_code == 0
    assert "Generated 22 Phase 20 outputs" in result.output
    assert (tables_dir / "phase20_manifest.json").exists()


def make_phase20_inputs(tmp_path: Path) -> tuple[Path, Path]:
    baseline_dir = tmp_path / "baselines"
    evaluation_dir = tmp_path / "evaluation"
    ablation_dir = tmp_path / "ablations"
    run_and_write_baselines(output_dir=baseline_dir, count=170, seed=1001)
    run_empirical_evaluation(
        baseline_dir=baseline_dir,
        redteam_dir=tmp_path / "missing-redteam",
        output_dir=evaluation_dir,
    )
    run_ablation_studies(output_dir=ablation_dir, count=170, seed=1001)
    return evaluation_dir, ablation_dir


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
