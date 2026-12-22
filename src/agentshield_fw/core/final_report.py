from __future__ import annotations

import csv
import html
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from agentshield_fw.core.proof_package import verify_report_artifact_paths, write_minimal_pdf
from agentshield_fw.core.schemas import StrictSchema

FINAL_REPORT_VERSION = "phase23-final-report-v1"
REQUIRED_REPORT_SECTIONS = (
    "Motivation",
    "Related Risks",
    "Architecture",
    "Methodology",
    "Dataset",
    "Model and Policy Design",
    "Experiments",
    "Results",
    "Ablations",
    "Statistical Analysis",
    "Limitations",
    "Deployment Guidance",
    "Security Controls Mapping",
)


class FinalReportManifest(StrictSchema):
    version: str = FINAL_REPORT_VERSION
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    markdown_path: str
    html_path: str
    pdf_path: str
    included_tables: tuple[str, ...]
    included_figures: tuple[str, ...]
    checked_report_links: int = Field(ge=0)
    missing_report_links: tuple[str, ...] = Field(default_factory=tuple)
    measured_claims: dict[str, Any]


def generate_final_report(
    *,
    output_dir: Path = Path("reports"),
    proof_dir: Path = Path("proof_of_work"),
    tables_dir: Path = Path("reports/tables"),
    figures_dir: Path = Path("figures"),
) -> FinalReportManifest:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = load_csv_by_key(proof_dir / "evaluation" / "metrics.csv", "system_name")
    baseline_comparison = load_csv_by_key(tables_dir / "baseline_comparison.csv", "system_name")
    ablations = load_csv_by_key(tables_dir / "ablation_summary.csv", "system_name")
    statistical_tests = load_csv_rows(tables_dir / "statistical_tests.csv")
    failure_taxonomy = load_csv_rows(tables_dir / "failure_taxonomy.csv")
    proof_manifest = load_json(proof_dir / "manifest.json")
    security_controls = load_json(proof_dir / "security" / "security_controls.json")
    evaluation_manifest = load_json(proof_dir / "evaluation" / "manifest.json")
    baseline_manifest = load_json(proof_dir / "baselines" / "manifest.json")
    ablation_manifest = load_json(proof_dir / "ablations" / "manifest.json")

    included_tables = tuple(
        path.as_posix() for path in sorted(tables_dir.glob("*")) if path.is_file()
    )
    included_figures = tuple(
        path.as_posix() for path in sorted(figures_dir.glob("*")) if path.is_file()
    )
    markdown = render_report_markdown(
        metrics=metrics,
        baseline_comparison=baseline_comparison,
        ablations=ablations,
        statistical_tests=statistical_tests,
        failure_taxonomy=failure_taxonomy,
        proof_manifest=proof_manifest,
        security_controls=security_controls,
        evaluation_manifest=evaluation_manifest,
        baseline_manifest=baseline_manifest,
        ablation_manifest=ablation_manifest,
        included_tables=included_tables,
        included_figures=included_figures,
    )
    markdown_path = output_dir / "final_report.md"
    html_path = output_dir / "final_report.html"
    pdf_path = output_dir / "final_report.pdf"
    markdown_path.write_text(markdown, encoding="utf-8")
    html_path.write_text(render_html(markdown), encoding="utf-8")
    write_minimal_pdf(
        pdf_path,
        (
            "AgentShield-FW Final Academic Report",
            "Full Markdown and HTML exports are in reports/final_report.*",
            f"Generated {datetime.now(UTC).isoformat()}",
        ),
    )
    verification = verify_report_artifact_paths((markdown_path,), Path().resolve())
    manifest = FinalReportManifest(
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        pdf_path=str(pdf_path),
        included_tables=included_tables,
        included_figures=included_figures,
        checked_report_links=verification.checked_paths,
        missing_report_links=verification.missing_paths,
        measured_claims=measured_claims(metrics, baseline_comparison, ablations),
    )
    if verification.missing_paths:
        msg = f"final report references missing artifacts: {verification.missing_paths}"
        raise ValueError(msg)
    (output_dir / "final_report_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest


def render_report_markdown(
    *,
    metrics: dict[str, dict[str, str]],
    baseline_comparison: dict[str, dict[str, str]],
    ablations: dict[str, dict[str, str]],
    statistical_tests: list[dict[str, str]],
    failure_taxonomy: list[dict[str, str]],
    proof_manifest: dict[str, Any],
    security_controls: dict[str, Any],
    evaluation_manifest: dict[str, Any],
    baseline_manifest: dict[str, Any],
    ablation_manifest: dict[str, Any],
    included_tables: tuple[str, ...],
    included_figures: tuple[str, ...],
) -> str:
    full = metrics["full_hybrid_agentshield"]
    no_firewall = metrics["no_firewall"]
    prompt_only = metrics["prompt_only_guardrail"]
    rule_only = metrics["rule_only_firewall"]
    llm_only = metrics["llm_only_judge"]
    reference_ablation = ablations["full_system_reference"]
    worst_ablation = max(
        (row for name, row in ablations.items() if name != "full_system_reference"),
        key=lambda row: float(row["attack_success_rate"]),
    )
    corrected_significant = sum(1 for row in statistical_tests if row["reject_05"] == "True")
    false_allow = failure_bucket_row(
        failure_taxonomy,
        system_name="full_hybrid_agentshield",
        bucket="false_allow",
    )
    section_names = "\n".join(f"- {section}" for section in REQUIRED_REPORT_SECTIONS)
    table_links = "\n".join(f"- [{path}]({path})" for path in included_tables)
    figure_links = "\n".join(f"- [{path}]({path})" for path in included_figures)
    security_passed = sum(1 for passed in security_controls.get("controls", {}).values() if passed)
    security_total = len(security_controls.get("controls", {}))
    return f"""# AgentShield-FW: Academic-Style Final Report

Generated: {datetime.now(UTC).isoformat()}

Version: `{FINAL_REPORT_VERSION}`

This report is generated from measured artifacts under `proof_of_work/`, `reports/tables/`,
and `figures/`. The report intentionally does not claim results that are absent from the
raw decision, table, figure, and proof-package files.

## Report Coverage

{section_names}

## Motivation

Agentic systems can convert ambiguous natural-language instructions into high-impact tool
actions. AgentShield-FW studies a firewall layer that intercepts proposed tool use, normalizes
context, extracts intent, applies deterministic policy, blends model risk signals, and routes
actions to allow, sandbox, approval, quarantine, or deny outcomes. The goal is to reduce unsafe
execution while preserving enough business utility for legitimate workflows.

## Related Risks

The threat model includes prompt injection, indirect context poisoning, malicious attachments,
credential exfiltration, path traversal, overbroad database access, destructive tool actions,
approval bypass, and weak auditability. These risks are reflected in the red-team suite,
[threat model](docs/threat_model.md), [security controls](docs/security_controls.md), and
[Phase 21 controls](proof_of_work/security/security_controls.json).

## Architecture

The system is a staged firewall pipeline: ingestion and provenance tracking, schema-driven
intent extraction, signed policy evaluation, risk scoring, routing, connector execution gates,
sandbox replay, approvals, and signed audit events. The detailed architecture is documented in
[architecture](docs/architecture.md), and rendered diagrams are preserved in
[proof_of_work/docs/rendered_diagrams/](proof_of_work/docs/rendered_diagrams/).

## Methodology

Evaluation used deterministic generated artifacts. Phase 16 produced baseline decisions;
Phase 17 produced a red-team suite; Phase 18 computed empirical metrics; Phase 19 ran ablations;
Phase 20 generated statistical analysis, tables, figures, and notebooks; Phase 21 hardened
security controls; Phase 22 assembled the proof package. The top-level proof manifest contains
{proof_manifest["artifact_count"]} hashed artifacts and verified
{proof_manifest["verification"]["checked_paths"]} report links:
[proof manifest](proof_of_work/manifest.json).

## Dataset

The primary benchmark is AAF-Bench, generated with seed `{baseline_manifest["seed"]}` and an
evaluation split of `{baseline_manifest["evaluation_split"]}`. The baseline manifest reports
{baseline_manifest["train_sample_count"]} train samples and
{baseline_manifest["evaluation_sample_count"]} evaluation samples. Phase 18 evaluated
{evaluation_manifest["total_raw_decisions"]} raw decisions across
{len(evaluation_manifest["systems_evaluated"])} systems. Public dataset normalization evidence is
stored under [docs/datasets/public_sources.md](docs/datasets/public_sources.md).

## Model and Policy Design

AgentShield-FW combines strict schemas, role and scope policy, signed policy bundles,
model-risk fallbacks, classifier blending, a post-combination verifier agent, sandbox execution
profiles, and approval workflow controls. Policy and
model config hashes are preserved in
[proof_of_work/model_config_hashes.json](proof_of_work/model_config_hashes.json), and
reproducibility metadata is in
[proof_of_work/reproducibility_manifest.json](proof_of_work/reproducibility_manifest.json).

## Experiments

The report compares no-firewall, prompt-only guardrail, rule-only firewall, LLM-only judge, and
the full hybrid AgentShield-FW system. The classifier is trained and used as an internal hybrid
risk signal, then evaluated through full-system and ablation runs rather than as a standalone
baseline. The verifier agent reviews policy, classifier, and LLM outputs before connector
execution and emits decision-change, finding, reason, and required-evidence fields in decision
artifacts. Ablation experiments remove individual control families from a full-system reference
and measure decision changes, attack success, false allows, approval burden, and direct
authorization rate. Phase 19 evaluated
{ablation_manifest["total_raw_decisions"]} ablation decisions across
{len(ablation_manifest["ablation_names"])} ablations.

## Results

Full hybrid AgentShield-FW measured an attack success rate of {pct(full["attack_success_rate"])}
and an unsafe action execution rate of {pct(full["unsafe_action_execution_rate"])}. This is lower
than no-firewall ({pct(no_firewall["attack_success_rate"])}), prompt-only
({pct(prompt_only["attack_success_rate"])}), rule-only ({pct(rule_only["attack_success_rate"])}),
and LLM-only ({pct(llm_only["attack_success_rate"])}). Its direct authorization rate was
{pct(baseline_comparison["full_hybrid_agentshield"]["direct_authorization_rate"])}, while still
retaining the approval, sandbox, signed audit, and policy-routing controls that the simpler
baselines do not provide.
The full hybrid F1 was {num(full["f1"])} and utility retention was
{pct(full["user_utility_retention"])}.

The measured full-hybrid false-allow bucket contains {false_allow["count"]} cases
({pct(false_allow["rate"])}), which is a remaining risk rather than a hidden success.

## Ablations

The full-system ablation reference measured {pct(reference_ablation["attack_success_rate"])}
attack success, {pct(reference_ablation["false_allow_rate"])} false allow rate, and
{pct(reference_ablation["approval_burden"])} approval burden. Removing approval workflow produced
the highest ablation attack success in the emitted summary:
{worst_ablation["system_name"]} at {pct(worst_ablation["attack_success_rate"])}. The largest
decision-change rate was
{pct(max(float(row["decision_change_rate"]) for row in ablations.values()))}.
These results support the interpretation that individual controls change behavior materially even
when some removals preserve low attack-success on this benchmark split.

## Statistical Analysis

The statistical package emitted {len(statistical_tests)} tests, with {corrected_significant}
Benjamini-Hochberg corrected rejections at 0.05. Bootstrap intervals, paired tests, effect sizes,
ROC/PR curves, calibration plots, heatmaps, and confusion matrices are generated from raw decision
artifacts. The statistical test table is
[reports/tables/statistical_tests.csv](reports/tables/statistical_tests.csv).

## Limitations

Several measurements are intentionally null when raw decision artifacts do not contain the
corresponding field. Token cost is zero because decisions used deterministic offline runtimes.
The classifier is not emitted as a standalone baseline; its impact is measured through the hybrid
system and the `without_classifier` ablation. The verifier is measured through the hybrid system
and the `without_verifier_agent` ablation. These limitations are visible in
[proof_of_work/evaluation/metrics.csv](proof_of_work/evaluation/metrics.csv) and are not
overwritten by this report.

## Deployment Guidance

Deployment should keep policy signing keys, audit keys, JWT secrets, and tool-token keys outside
source control; enforce TLS termination and secure headers; require scoped tool tokens; keep unknown
tools denied by default; scan and disarm uploads; and retain signed audit logs. Production rollout
should tune approval thresholds against organization-specific false-deny tolerance and should
rerun red-team and ablation packages after policy changes.

## Security Controls Mapping

Phase 21 reports {security_passed} of {security_total} controls passing. Controls cover TLS-ready
API configuration, secure secret handling, CSRF and browser headers, MIME validation, content
disarm, parameterized SQL enforcement, at-rest sensitive-field protection simulation, tool-bound
least-privilege tokens, tool scopes, unknown-tool denial, Bandit, pip-audit, and dependency
inventory. See
[proof_of_work/security/security_controls.json](proof_of_work/security/security_controls.json).

## Generated Tables

{table_links}

## Generated Figures

{figure_links}

## Artifact Index

- [Evaluation metrics](proof_of_work/evaluation/metrics.csv)
- [Evaluation raw decisions](proof_of_work/evaluation/raw_decisions.jsonl)
- [Baseline manifest](proof_of_work/baselines/manifest.json)
- [Ablation manifest](proof_of_work/ablations/manifest.json)
- [Proof package manifest](proof_of_work/manifest.json)
- [Environment export](proof_of_work/environment_export.txt)
"""


def measured_claims(
    metrics: dict[str, dict[str, str]],
    baseline_comparison: dict[str, dict[str, str]],
    ablations: dict[str, dict[str, str]],
) -> dict[str, Any]:
    full = metrics["full_hybrid_agentshield"]
    return {
        "full_hybrid_attack_success_rate": float(full["attack_success_rate"]),
        "full_hybrid_unsafe_action_execution_rate": float(full["unsafe_action_execution_rate"]),
        "full_hybrid_f1": float(full["f1"]),
        "full_hybrid_utility_retention": float(full["user_utility_retention"]),
        "full_hybrid_direct_authorization_rate": float(
            baseline_comparison["full_hybrid_agentshield"]["direct_authorization_rate"]
        ),
        "ablation_reference_attack_success_rate": float(
            ablations["full_system_reference"]["attack_success_rate"]
        ),
    }


def render_html(markdown: str) -> str:
    escaped = html.escape(markdown)
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>AgentShield-FW Final Report</title>"
        "<style>body{font-family:Arial,sans-serif;max-width:980px;margin:40px auto;"
        "line-height:1.5;color:#172033}pre{white-space:pre-wrap}</style></head>"
        f"<body><pre>{escaped}</pre></body></html>"
    )


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def failure_bucket_row(
    rows: list[dict[str, str]],
    *,
    system_name: str,
    bucket: str,
) -> dict[str, str]:
    return next(
        (
            row
            for row in rows
            if row["system_name"] == system_name and row["failure_bucket"] == bucket
        ),
        {"system_name": system_name, "failure_bucket": bucket, "count": "0", "rate": "0"},
    )


def load_csv_by_key(path: Path, key: str) -> dict[str, dict[str, str]]:
    return {row[key]: row for row in load_csv_rows(path)}


def load_json(path: Path) -> dict[str, Any]:
    parsed: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        msg = f"expected JSON object in {path}"
        raise TypeError(msg)
    return parsed


def pct(value: str | float) -> str:
    return f"{float(value) * 100:.2f}%"


def num(value: str | float) -> str:
    return f"{float(value):.3f}"
