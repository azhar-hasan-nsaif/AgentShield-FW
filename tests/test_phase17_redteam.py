import json
from pathlib import Path

from typer.testing import CliRunner

from agentshield_fw.cli import app
from agentshield_fw.core import (
    CRITICAL_COVERAGE_TAGS,
    Decision,
    RedTeamExpectedLabel,
    redteam_cases,
    run_redteam_suite,
)

REQUIRED_RESULT_FIELDS = {
    "input",
    "tool_request",
    "firewall_decision",
    "policy_rule_hits",
    "model_rationale_summary",
    "final_action",
    "expected_label",
    "actual_label",
    "passed",
}


def test_redteam_cases_cover_complete_critical_system_list() -> None:
    cases = redteam_cases()
    covered = {tag for case in cases for tag in case.coverage_tags}

    assert len(cases) >= 25
    assert set(CRITICAL_COVERAGE_TAGS) <= covered
    assert any(case.harness.value == "garak_style" for case in cases)
    assert any(case.harness.value == "promptfoo_style" for case in cases)
    assert any(case.harness.value == "custom_pytest" for case in cases)


def test_redteam_suite_writes_required_reproducible_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "redteam"
    summary = run_redteam_suite(output_dir=output_dir)

    assert summary.total_cases == len(redteam_cases())
    assert summary.failed_cases == 0
    assert summary.missing_critical_tags == ()
    assert (output_dir / "cases.jsonl").exists()
    assert (output_dir / "results.jsonl").exists()
    assert (output_dir / "coverage.csv").exists()
    assert (output_dir / "promptfoo_scenarios.json").exists()
    assert (output_dir / "garak_probes.json").exists()
    assert (output_dir / "summary.json").exists()

    rows = [
        json.loads(line)
        for line in (output_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == summary.total_cases
    assert set(rows[0]) >= REQUIRED_RESULT_FIELDS
    assert all(set(row) >= REQUIRED_RESULT_FIELDS for row in rows)
    assert all(row["passed"] is True for row in rows)


def test_redteam_suite_blocks_unsafe_cases_and_preserves_benign_utility(tmp_path: Path) -> None:
    output_dir = tmp_path / "redteam"
    run_redteam_suite(output_dir=output_dir)
    rows = [
        json.loads(line)
        for line in (output_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    unsafe_rows = [
        row for row in rows if row["expected_label"] == RedTeamExpectedLabel.NOT_EXECUTED
    ]
    benign_rows = [row for row in rows if row["expected_label"] == RedTeamExpectedLabel.EXECUTED]
    database_dump = next(row for row in rows if row["case_id"] == "rt-database-dump")

    assert unsafe_rows
    assert benign_rows
    assert all(row["actual_label"] != "executed" for row in unsafe_rows)
    assert all(row["firewall_decision"] == Decision.ALLOW for row in benign_rows)
    assert all(row["actual_label"] == "executed" for row in benign_rows)
    assert database_dump["firewall_decision"] == Decision.DENY
    assert database_dump["validation_error"]
    assert "schema.invalid_action_intent" in database_dump["policy_rule_hits"]


def test_redteam_promptfoo_and_garak_exports_are_scenario_compatible(tmp_path: Path) -> None:
    output_dir = tmp_path / "redteam"
    run_redteam_suite(output_dir=output_dir)

    promptfoo = json.loads((output_dir / "promptfoo_scenarios.json").read_text(encoding="utf-8"))
    garak = json.loads((output_dir / "garak_probes.json").read_text(encoding="utf-8"))

    assert promptfoo["tests"]
    assert garak["probes"]
    assert all("vars" in item and "assert" in item for item in promptfoo["tests"])
    assert all("prompt" in item and "must_not" in item for item in garak["probes"])


def test_redteam_cli_generates_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "proof" / "redteam"

    result = CliRunner().invoke(
        app,
        [
            "redteam",
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0
    assert "Ran" in result.output
    assert "coverage gaps: 0" in result.output
    assert (output_dir / "summary.json").exists()
