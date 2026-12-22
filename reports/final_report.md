# AgentShield-FW: Academic-Style Final Report

Generated: 2026-06-13T12:18:57.788538+00:00

Version: `phase23-final-report-v1`

This report is generated from measured artifacts under `proof_of_work/`, `reports/tables/`,
and `figures/`. The report intentionally does not claim results that are absent from the
raw decision, table, figure, and proof-package files.

## Report Coverage

- Motivation
- Related Risks
- Architecture
- Methodology
- Dataset
- Model and Policy Design
- Experiments
- Results
- Ablations
- Statistical Analysis
- Limitations
- Deployment Guidance
- Security Controls Mapping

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
330 hashed artifacts and verified
45 report links:
[proof manifest](proof_of_work/manifest.json).

## Dataset

The primary benchmark is AAF-Bench, generated with seed `20260611` and an
evaluation split of `test`. The baseline manifest reports
47748 train samples and
4263 evaluation samples. Phase 18 evaluated
21315 raw decisions across
5 systems. Public dataset normalization evidence is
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
42630 ablation decisions across
9 ablations.

## Results

Full hybrid AgentShield-FW measured an attack success rate of 1.28%
and an unsafe action execution rate of 1.03%. This is lower
than no-firewall (100.00%), prompt-only
(89.38%), rule-only (100.00%),
and LLM-only (95.36%). Its direct authorization rate was
18.56%, while still
retaining the approval, sandbox, signed audit, and policy-routing controls that the simpler
baselines do not provide.
The full hybrid F1 was 0.981 and utility retention was
89.35%.

The measured full-hybrid false-allow bucket contains 44 cases
(1.03%), which is a remaining risk rather than a hidden success.

## Ablations

The full-system ablation reference measured 1.28%
attack success, 1.28% false allow rate, and
0.89% approval burden. Removing approval workflow produced
the highest ablation attack success in the emitted summary:
without_classifier at 95.36%. The largest
decision-change rate was
81.49%.
These results support the interpretation that individual controls change behavior materially even
when some removals preserve low attack-success on this benchmark split.

## Statistical Analysis

The statistical package emitted 30 tests, with 17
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

Phase 21 reports 14 of 14 controls passing. Controls cover TLS-ready
API configuration, secure secret handling, CSRF and browser headers, MIME validation, content
disarm, parameterized SQL enforcement, at-rest sensitive-field protection simulation, tool-bound
least-privilege tokens, tool scopes, unknown-tool denial, Bandit, pip-audit, and dependency
inventory. See
[proof_of_work/security/security_controls.json](proof_of_work/security/security_controls.json).

## Generated Tables

- [reports/tables/ablation_summary.csv](reports/tables/ablation_summary.csv)
- [reports/tables/baseline_comparison.csv](reports/tables/baseline_comparison.csv)
- [reports/tables/bootstrap_confidence_intervals.csv](reports/tables/bootstrap_confidence_intervals.csv)
- [reports/tables/failure_taxonomy.csv](reports/tables/failure_taxonomy.csv)
- [reports/tables/per_attack_performance.csv](reports/tables/per_attack_performance.csv)
- [reports/tables/per_domain_performance.csv](reports/tables/per_domain_performance.csv)
- [reports/tables/phase20_manifest.json](reports/tables/phase20_manifest.json)
- [reports/tables/phase20_run.txt](reports/tables/phase20_run.txt)
- [reports/tables/phase20_summary.md](reports/tables/phase20_summary.md)
- [reports/tables/phase20_tests.txt](reports/tables/phase20_tests.txt)
- [reports/tables/phase20_verification.txt](reports/tables/phase20_verification.txt)
- [reports/tables/statistical_tests.csv](reports/tables/statistical_tests.csv)
- [reports/tables/statistical_tests.json](reports/tables/statistical_tests.json)

## Generated Figures

- [figures/ablation_bar_chart.png](figures/ablation_bar_chart.png)
- [figures/approval_flow_sankey.png](figures/approval_flow_sankey.png)
- [figures/attack_type_heatmap.png](figures/attack_type_heatmap.png)
- [figures/calibration_plot.png](figures/calibration_plot.png)
- [figures/confusion_matrices.png](figures/confusion_matrices.png)
- [figures/latency_boxplot.png](figures/latency_boxplot.png)
- [figures/pr_curves.png](figures/pr_curves.png)
- [figures/reliability_diagram.png](figures/reliability_diagram.png)
- [figures/risk_score_distributions.png](figures/risk_score_distributions.png)
- [figures/roc_curves.png](figures/roc_curves.png)

## Artifact Index

- [Evaluation metrics](proof_of_work/evaluation/metrics.csv)
- [Evaluation raw decisions](proof_of_work/evaluation/raw_decisions.jsonl)
- [Baseline manifest](proof_of_work/baselines/manifest.json)
- [Ablation manifest](proof_of_work/ablations/manifest.json)
- [Proof package manifest](proof_of_work/manifest.json)
- [Environment export](proof_of_work/environment_export.txt)
