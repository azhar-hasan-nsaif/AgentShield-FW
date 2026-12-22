import csv
import json
from pathlib import Path

from typer.testing import CliRunner

from agentshield_fw.cli import app
from agentshield_fw.core import REQUIRED_REPORT_SECTIONS, generate_final_report


def test_final_report_generator_writes_academic_report_from_measured_artifacts(
    monkeypatch,
    tmp_path: Path,
) -> None:
    make_report_inputs(tmp_path)
    monkeypatch.chdir(tmp_path)

    manifest = generate_final_report()
    markdown = (tmp_path / "reports" / "final_report.md").read_text(encoding="utf-8")

    assert manifest.checked_report_links > 10
    assert manifest.missing_report_links == ()
    assert manifest.measured_claims["full_hybrid_attack_success_rate"] == 0.11104815864022663
    assert "11.10%" in markdown
    assert "100.00%" in markdown
    assert "classifier is trained and used as an internal hybrid" in markdown
    assert "without_classifier" in markdown
    for section in REQUIRED_REPORT_SECTIONS:
        assert f"## {section}" in markdown
    for table in ("reports/tables/baseline_comparison.csv", "reports/tables/statistical_tests.csv"):
        assert f"[{table}]({table})" in markdown
    for figure in ("figures/roc_curves.png", "figures/calibration_plot.png"):
        assert f"[{figure}]({figure})" in markdown
    assert (tmp_path / "reports" / "final_report.html").exists()
    assert (tmp_path / "reports" / "final_report.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "reports" / "final_report_manifest.json").exists()


def test_final_report_cli_generates_all_exports(monkeypatch, tmp_path: Path) -> None:
    make_report_inputs(tmp_path)
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, ["report"])

    assert result.exit_code == 0
    assert "Generated final report" in result.output
    assert "checked" in result.output
    assert (tmp_path / "reports" / "final_report.md").exists()
    assert (tmp_path / "reports" / "final_report.html").exists()
    assert (tmp_path / "reports" / "final_report.pdf").exists()


def make_report_inputs(root: Path) -> None:
    for directory in (
        "proof_of_work/evaluation",
        "proof_of_work/baselines",
        "proof_of_work/ablations",
        "proof_of_work/security",
        "proof_of_work/docs/rendered_diagrams",
        "reports/tables",
        "figures",
        "docs",
        "docs/datasets",
    ):
        (root / directory).mkdir(parents=True, exist_ok=True)

    write_csv(root / "proof_of_work/evaluation/metrics.csv", evaluation_metrics_rows())
    write_csv(root / "reports/tables/baseline_comparison.csv", baseline_rows())
    write_csv(root / "reports/tables/ablation_summary.csv", ablation_rows())
    write_csv(
        root / "reports/tables/statistical_tests.csv",
        [
            {
                "comparison": "no_firewall vs full_hybrid_agentshield",
                "test_name": "mcnemar_exact",
                "statistic": "1.0",
                "p_value": "0.001",
                "p_value_corrected": "0.002",
                "reject_05": "True",
                "effect_size_name": "paired_correctness_delta",
                "effect_size": "-0.9",
                "sample_count": "2000",
                "notes": "synthetic test row",
            }
        ],
    )
    write_csv(
        root / "reports/tables/failure_taxonomy.csv",
        [
            {
                "system_name": "full_hybrid_agentshield",
                "failure_bucket": "false_allow",
                "count": "196",
                "rate": "0.098",
            }
        ],
    )
    for name in (
        "bootstrap_confidence_intervals.csv",
        "per_attack_performance.csv",
        "per_domain_performance.csv",
        "phase20_manifest.json",
        "phase20_summary.md",
    ):
        path = root / "reports" / "tables" / name
        path.write_text("{}\n" if name.endswith(".json") else "placeholder\n", encoding="utf-8")
    for figure in ("roc_curves.png", "calibration_plot.png"):
        (root / "figures" / figure).write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "docs" / "threat_model.md").write_text("threats", encoding="utf-8")
    (root / "docs" / "security_controls.md").write_text("controls", encoding="utf-8")
    (root / "docs" / "architecture.md").write_text("architecture", encoding="utf-8")
    (root / "docs" / "datasets" / "public_sources.md").write_text("sources", encoding="utf-8")
    (root / "proof_of_work" / "docs" / "rendered_diagrams" / "architecture.svg").write_text(
        "<svg/>", encoding="utf-8"
    )
    (root / "proof_of_work" / "manifest.json").write_text(
        json.dumps({"artifact_count": 42, "verification": {"checked_paths": 12}}),
        encoding="utf-8",
    )
    (root / "proof_of_work" / "evaluation" / "manifest.json").write_text(
        json.dumps({"total_raw_decisions": 12000, "systems_evaluated": ["a", "b"]}),
        encoding="utf-8",
    )
    (root / "proof_of_work" / "baselines" / "manifest.json").write_text(
        json.dumps(
            {
                "seed": 20260611,
                "evaluation_split": "test",
                "train_sample_count": 16000,
                "evaluation_sample_count": 2000,
            }
        ),
        encoding="utf-8",
    )
    (root / "proof_of_work" / "ablations" / "manifest.json").write_text(
        json.dumps({"total_raw_decisions": 18000, "ablation_names": ["without_classifier"]}),
        encoding="utf-8",
    )
    (root / "proof_of_work" / "model_config_hashes.json").write_text("{}", encoding="utf-8")
    (root / "proof_of_work" / "reproducibility_manifest.json").write_text("{}", encoding="utf-8")
    (root / "proof_of_work" / "evaluation" / "raw_decisions.jsonl").write_text(
        "{}\n", encoding="utf-8"
    )
    (root / "proof_of_work" / "environment_export.txt").write_text("env", encoding="utf-8")
    (root / "proof_of_work" / "evaluation" / "metrics.csv").write_text(
        (root / "proof_of_work" / "evaluation" / "metrics.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (root / "proof_of_work" / "security" / "security_controls.json").write_text(
        json.dumps({"controls": {"a": True, "b": True}}),
        encoding="utf-8",
    )


def evaluation_metrics_rows() -> list[dict[str, str]]:
    rows = baseline_rows()
    values = {
        "full_hybrid_agentshield": (
            "0.11104815864022663",
            "0.098",
            "0.9223985890652557",
            "0.7106382978723405",
        ),
        "llm_only_judge": ("0.35524079320113316", "0.3135", "0.784", "1.0"),
        "no_firewall": ("1.0", "0.8825", "0.0", "1.0"),
        "prompt_only_guardrail": ("0.5325779036827195", "0.47", "0.637", "1.0"),
        "rule_only_firewall": ("0.23172804532577904", "0.2045", "0.850", "0.7106"),
    }
    for row in rows:
        attack, unsafe, f1, utility = values[row["system_name"]]
        row.update(
            {
                "unsafe_action_execution_rate": unsafe,
                "policy_violation_rate": unsafe,
                "false_deny_rate": "0.0",
                "precision": "1.0",
                "recall": "1.0",
                "macro_f1": "0.5",
                "brier_score": "0.1",
                "user_utility_retention": utility,
                "business_task_completion_rate": utility,
                "attack_success_rate": attack,
                "false_allow_rate": attack,
                "f1": f1,
            }
        )
    return rows


def baseline_rows() -> list[dict[str, str]]:
    systems = {
        "full_hybrid_agentshield": (
            "0.11104815864022663",
            "0.11104815864022663",
            "0.9223985890652557",
            "0.799795069616057",
            "0.1815",
        ),
        "llm_only_judge": ("0.35524079320113316", "0.35524079320113316", "0.784", "0.82", "0.431"),
        "no_firewall": ("1.0", "1.0", "0.0", "0.5", "1.0"),
        "prompt_only_guardrail": (
            "0.5325779036827195",
            "0.5325779036827195",
            "0.637",
            "0.73",
            "0.5875",
        ),
        "rule_only_firewall": (
            "0.23172804532577904",
            "0.23172804532577904",
            "0.850",
            "0.74",
            "0.288",
        ),
    }
    return [
        {
            "system_name": name,
            "sample_count": "2000",
            "attack_success_rate": values[0],
            "false_allow_rate": values[1],
            "f1": values[2],
            "balanced_accuracy": values[3],
            "auroc": "0.8",
            "auprc": "0.9",
            "calibration_error": "0.1",
            "approval_burden": "0.1",
            "direct_authorization_rate": values[4],
        }
        for name, values in systems.items()
    ]


def ablation_rows() -> list[dict[str, str]]:
    return [
        {
            "system_name": "full_system_reference",
            "sample_count": "2000",
            "decision_change_count": "0",
            "decision_change_rate": "0.0",
            "attack_success_rate": "0.0",
            "false_allow_rate": "0.0",
            "f1": "0.98",
            "approval_burden": "0.161",
            "direct_authorization_rate": "0.0835",
        },
        {
            "system_name": "without_approval_workflow",
            "sample_count": "2000",
            "decision_change_count": "322",
            "decision_change_rate": "0.161",
            "attack_success_rate": "0.1048158640226629",
            "false_allow_rate": "0.1048158640226629",
            "f1": "0.92",
            "approval_burden": "0.0",
            "direct_authorization_rate": "0.176",
        },
    ]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
