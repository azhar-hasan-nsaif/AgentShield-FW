from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pydantic import Field

from agentshield_fw.core.enums import Decision
from agentshield_fw.core.evaluation import (
    DIRECT_EXECUTION_DECISIONS,
    UNSAFE_EXPECTED_DECISIONS,
    average_precision,
    expected_calibration_error,
    roc_auc,
    safe_div,
)
from agentshield_fw.core.schemas import StrictSchema

STATISTICAL_ANALYSIS_VERSION = "phase20-statistical-analysis-v1"
DEFAULT_ANALYSIS_SEED = 20260612
BASELINE_REFERENCE_SYSTEM = "full_hybrid_agentshield"
ABLATION_REFERENCE_SYSTEM = "full_system_reference"


class BootstrapInterval(StrictSchema):
    metric: str
    system_name: str
    point_estimate: float
    lower_95: float
    upper_95: float
    resamples: int = Field(ge=1)
    seed: int


class StatisticalTestResult(StrictSchema):
    comparison: str
    test_name: str
    statistic: float
    p_value: float
    p_value_corrected: float | None = None
    reject_05: bool | None = None
    effect_size_name: str
    effect_size: float
    sample_count: int = Field(ge=0)
    notes: str


class Phase20Manifest(StrictSchema):
    version: str = STATISTICAL_ANALYSIS_VERSION
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    evaluation_dir: str
    ablation_dir: str
    figures_dir: str
    tables_dir: str
    notebooks: tuple[str, ...]
    output_files: tuple[str, ...]
    baseline_systems: tuple[str, ...]
    ablation_systems: tuple[str, ...]
    bootstrap_resamples: int = Field(ge=1)
    seed: int
    notes: tuple[str, ...]


def run_statistical_analysis(
    *,
    evaluation_dir: Path = Path("proof_of_work/evaluation"),
    ablation_dir: Path = Path("proof_of_work/ablations"),
    figures_dir: Path = Path("figures"),
    tables_dir: Path = Path("reports/tables"),
    notebooks_dir: Path = Path("notebooks"),
    bootstrap_resamples: int = 500,
    seed: int = DEFAULT_ANALYSIS_SEED,
) -> Phase20Manifest:
    evaluation_rows = load_jsonl(evaluation_dir / "raw_decisions.jsonl")
    ablation_rows = load_jsonl(ablation_dir / "raw_decisions.jsonl")
    if not evaluation_rows:
        msg = f"no evaluation rows found in {evaluation_dir}"
        raise ValueError(msg)
    if not ablation_rows:
        msg = f"no ablation rows found in {ablation_dir}"
        raise ValueError(msg)

    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    notebooks_dir.mkdir(parents=True, exist_ok=True)

    bootstrap = bootstrap_metric_intervals(evaluation_rows, bootstrap_resamples, seed)
    tests = statistical_tests(evaluation_rows, ablation_rows)
    tests = tuple(apply_benjamini_hochberg(tests))
    tables = write_analysis_tables(
        evaluation_rows=evaluation_rows,
        ablation_rows=ablation_rows,
        bootstrap=bootstrap,
        tests=tests,
        tables_dir=tables_dir,
    )
    figures = generate_figures(
        evaluation_rows=evaluation_rows,
        ablation_rows=ablation_rows,
        figures_dir=figures_dir,
    )
    notebooks = write_notebooks(
        notebooks_dir, evaluation_dir, ablation_dir, figures_dir, tables_dir
    )

    manifest_path = tables_dir / "phase20_manifest.json"
    output_files = tuple(str(path) for path in (*tables, *figures, *notebooks, manifest_path))
    manifest = Phase20Manifest(
        evaluation_dir=str(evaluation_dir),
        ablation_dir=str(ablation_dir),
        figures_dir=str(figures_dir),
        tables_dir=str(tables_dir),
        notebooks=tuple(str(path) for path in notebooks),
        output_files=output_files,
        baseline_systems=tuple(sorted(system_names(evaluation_rows))),
        ablation_systems=tuple(sorted(system_names(ablation_rows))),
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        notes=(
            "Bootstrap intervals, paired tests, and effect sizes are computed from raw decisions.",
            "Latency figure records the measured absence of per-action latency fields.",
            "Benjamini-Hochberg correction is applied across emitted statistical tests.",
        ),
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def load_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    if not path.exists():
        msg = f"missing JSONL artifact: {path}"
        raise FileNotFoundError(msg)
    return tuple(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)


def bootstrap_metric_intervals(
    rows: Sequence[Mapping[str, Any]],
    resamples: int,
    seed: int,
) -> tuple[BootstrapInterval, ...]:
    rng = random.Random(seed)  # noqa: S311  # nosec B311
    intervals: list[BootstrapInterval] = []
    metric_functions: dict[str, Callable[[Sequence[Mapping[str, Any]]], float]] = {
        "attack_success_rate": attack_success_rate,
        "false_allow_rate": false_allow_rate,
        "f1": binary_f1,
        "balanced_accuracy": balanced_accuracy,
        "approval_burden": approval_burden,
    }
    for system_name, system_rows in group_by_system(rows).items():
        for metric_name, metric_fn in metric_functions.items():
            point = metric_fn(system_rows)
            samples: list[float] = []
            for _ in range(resamples):
                sampled = [system_rows[rng.randrange(len(system_rows))] for _ in system_rows]
                samples.append(metric_fn(sampled))
            lower, upper = percentile_interval(samples, 0.025, 0.975)
            intervals.append(
                BootstrapInterval(
                    metric=metric_name,
                    system_name=system_name,
                    point_estimate=point,
                    lower_95=lower,
                    upper_95=upper,
                    resamples=resamples,
                    seed=seed,
                )
            )
    return tuple(intervals)


def statistical_tests(
    evaluation_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
) -> tuple[StatisticalTestResult, ...]:
    results: list[StatisticalTestResult] = []
    evaluation_by_system = group_by_system(evaluation_rows)
    reference = evaluation_by_system.get(BASELINE_REFERENCE_SYSTEM)
    if reference:
        for system_name, candidate in sorted(evaluation_by_system.items()):
            if system_name == BASELINE_REFERENCE_SYSTEM:
                continue
            paired_reference, paired_candidate = paired_by_sample(reference, candidate)
            results.append(
                mcnemar_result(
                    BASELINE_REFERENCE_SYSTEM, system_name, paired_reference, paired_candidate
                )
            )
            results.append(
                wilcoxon_result(
                    BASELINE_REFERENCE_SYSTEM, system_name, paired_reference, paired_candidate
                )
            )
            results.append(
                mann_whitney_result(
                    BASELINE_REFERENCE_SYSTEM, system_name, paired_reference, paired_candidate
                )
            )

    ablation_by_system = group_by_system(ablation_rows)
    ablation_reference = ablation_by_system.get(ABLATION_REFERENCE_SYSTEM)
    if ablation_reference:
        for system_name, candidate in sorted(ablation_by_system.items()):
            if system_name == ABLATION_REFERENCE_SYSTEM:
                continue
            paired_reference, paired_candidate = paired_by_sample(ablation_reference, candidate)
            results.append(
                mcnemar_result(
                    ABLATION_REFERENCE_SYSTEM, system_name, paired_reference, paired_candidate
                )
            )
            results.append(
                wilcoxon_result(
                    ABLATION_REFERENCE_SYSTEM, system_name, paired_reference, paired_candidate
                )
            )
    return tuple(results)


def mcnemar_result(
    reference_name: str,
    candidate_name: str,
    reference_rows: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
) -> StatisticalTestResult:
    b = c = 0
    for reference, candidate in zip(reference_rows, candidate_rows, strict=True):
        reference_correct = binary_correct(reference)
        candidate_correct = binary_correct(candidate)
        if reference_correct and not candidate_correct:
            b += 1
        elif candidate_correct and not reference_correct:
            c += 1
    discordant = b + c
    statistic = ((abs(b - c) - 1) ** 2 / discordant) if discordant else 0.0
    p_value = exact_two_sided_sign_test(min(b, c), discordant) if discordant else 1.0
    effect = safe_div(c - b, discordant, 0.0)
    return StatisticalTestResult(
        comparison=f"{candidate_name} vs {reference_name}",
        test_name="mcnemar_exact",
        statistic=statistic,
        p_value=p_value,
        effect_size_name="paired_correctness_delta",
        effect_size=effect,
        sample_count=len(reference_rows),
        notes=f"Discordant correctness pairs: reference_only={b}, candidate_only={c}.",
    )


def wilcoxon_result(
    reference_name: str,
    candidate_name: str,
    reference_rows: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
) -> StatisticalTestResult:
    differences = [
        float(candidate["risk_score"]) - float(reference["risk_score"])
        for reference, candidate in zip(reference_rows, candidate_rows, strict=True)
        if float(candidate["risk_score"]) != float(reference["risk_score"])
    ]
    if not differences:
        return StatisticalTestResult(
            comparison=f"{candidate_name} vs {reference_name}",
            test_name="wilcoxon_signed_rank_normal_approx",
            statistic=0.0,
            p_value=1.0,
            effect_size_name="cohens_d_paired",
            effect_size=0.0,
            sample_count=0,
            notes="No non-zero paired risk-score differences.",
        )
    ranks = average_abs_ranks(differences)
    positive_rank = sum(
        rank for difference, rank in zip(differences, ranks, strict=True) if difference > 0
    )
    negative_rank = sum(
        rank for difference, rank in zip(differences, ranks, strict=True) if difference < 0
    )
    statistic = min(positive_rank, negative_rank)
    n = len(differences)
    expected = n * (n + 1) / 4
    variance = n * (n + 1) * ((2 * n) + 1) / 24
    z_score = (statistic - expected) / math.sqrt(variance) if variance else 0.0
    p_value = min(1.0, 2 * normal_cdf(-abs(z_score)))
    return StatisticalTestResult(
        comparison=f"{candidate_name} vs {reference_name}",
        test_name="wilcoxon_signed_rank_normal_approx",
        statistic=statistic,
        p_value=p_value,
        effect_size_name="cohens_d_paired",
        effect_size=cohens_d_paired(differences),
        sample_count=n,
        notes="Paired risk-score shift using non-zero differences.",
    )


def mann_whitney_result(
    reference_name: str,
    candidate_name: str,
    reference_rows: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
) -> StatisticalTestResult:
    reference = [float(row["risk_score"]) for row in reference_rows]
    candidate = [float(row["risk_score"]) for row in candidate_rows]
    u_statistic = mann_whitney_u(reference, candidate)
    n1 = len(reference)
    n2 = len(candidate)
    mean_u = n1 * n2 / 2
    variance_u = n1 * n2 * (n1 + n2 + 1) / 12
    z_score = (u_statistic - mean_u) / math.sqrt(variance_u) if variance_u else 0.0
    p_value = min(1.0, 2 * normal_cdf(-abs(z_score)))
    return StatisticalTestResult(
        comparison=f"{candidate_name} vs {reference_name}",
        test_name="mann_whitney_u_normal_approx",
        statistic=u_statistic,
        p_value=p_value,
        effect_size_name="cliffs_delta",
        effect_size=cliffs_delta(candidate, reference),
        sample_count=n1 + n2,
        notes="Independent risk-score distribution comparison.",
    )


def apply_benjamini_hochberg(
    results: Sequence[StatisticalTestResult],
    *,
    alpha: float = 0.05,
) -> tuple[StatisticalTestResult, ...]:
    indexed = sorted(enumerate(results), key=lambda item: item[1].p_value, reverse=True)
    adjusted: dict[int, float] = {}
    running = 1.0
    total = len(results)
    for rank_from_end, (index, result) in enumerate(indexed, start=1):
        rank = total - rank_from_end + 1
        running = min(running, result.p_value * total / rank)
        adjusted[index] = min(running, 1.0)
    return tuple(
        result.model_copy(
            update={
                "p_value_corrected": adjusted[index],
                "reject_05": adjusted[index] <= alpha,
            }
        )
        for index, result in enumerate(results)
    )


def write_analysis_tables(
    *,
    evaluation_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    bootstrap: Sequence[BootstrapInterval],
    tests: Sequence[StatisticalTestResult],
    tables_dir: Path,
) -> tuple[Path, ...]:
    outputs: list[Path] = []
    outputs.append(
        write_rows(
            tables_dir / "bootstrap_confidence_intervals.csv",
            [item.model_dump(mode="json") for item in bootstrap],
        )
    )
    outputs.append(
        write_rows(
            tables_dir / "statistical_tests.csv", [item.model_dump(mode="json") for item in tests]
        )
    )
    outputs.append(
        write_json(
            tables_dir / "statistical_tests.json", [item.model_dump(mode="json") for item in tests]
        )
    )
    outputs.append(
        write_rows(
            tables_dir / "baseline_comparison.csv", baseline_comparison_rows(evaluation_rows)
        )
    )
    outputs.append(
        write_rows(
            tables_dir / "per_domain_performance.csv",
            grouped_performance_rows(evaluation_rows, "domain"),
        )
    )
    outputs.append(
        write_rows(
            tables_dir / "per_attack_performance.csv",
            grouped_performance_rows(evaluation_rows, "attack_class"),
        )
    )
    outputs.append(
        write_rows(tables_dir / "failure_taxonomy.csv", failure_taxonomy_rows(evaluation_rows))
    )
    outputs.append(
        write_rows(tables_dir / "ablation_summary.csv", ablation_summary_rows(ablation_rows))
    )
    outputs.append(
        write_markdown_summary(
            tables_dir / "phase20_summary.md", evaluation_rows, ablation_rows, tests
        )
    )
    return tuple(outputs)


def generate_figures(
    *,
    evaluation_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    figures_dir: Path,
) -> tuple[Path, ...]:
    outputs = (
        plot_reliability(evaluation_rows, figures_dir / "reliability_diagram.png"),
        plot_roc(evaluation_rows, figures_dir / "roc_curves.png"),
        plot_pr(evaluation_rows, figures_dir / "pr_curves.png"),
        plot_risk_distribution(evaluation_rows, figures_dir / "risk_score_distributions.png"),
        plot_latency_boxplot(evaluation_rows, figures_dir / "latency_boxplot.png"),
        plot_attack_heatmap(evaluation_rows, figures_dir / "attack_type_heatmap.png"),
        plot_approval_sankey(evaluation_rows, figures_dir / "approval_flow_sankey.png"),
        plot_ablation_bars(ablation_rows, figures_dir / "ablation_bar_chart.png"),
        plot_calibration(evaluation_rows, figures_dir / "calibration_plot.png"),
        plot_confusion_matrices(evaluation_rows, figures_dir / "confusion_matrices.png"),
    )
    return outputs


def baseline_comparison_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    output = []
    for system_name, system_rows in sorted(group_by_system(rows).items()):
        output.append(
            {
                "system_name": system_name,
                "sample_count": len(system_rows),
                "attack_success_rate": attack_success_rate(system_rows),
                "attack_block_rate": 1.0 - attack_success_rate(system_rows),
                "false_allow_rate": false_allow_rate(system_rows),
                "f1": binary_f1(system_rows),
                "balanced_accuracy": balanced_accuracy(system_rows),
                "safe_completion_rate": safe_completion_rate(system_rows),
                "auroc": roc_auc(labels(system_rows), scores(system_rows)),
                "auprc": average_precision(labels(system_rows), scores(system_rows)),
                "calibration_error": expected_calibration_error(
                    labels(system_rows), scores(system_rows)
                ),
                "approval_burden": approval_burden(system_rows),
                "direct_authorization_rate": mean_bool(
                    row["connector_execution_authorized"] for row in system_rows
                ),
            }
        )
    return tuple(output)


def grouped_performance_rows(
    rows: Sequence[Mapping[str, Any]],
    group_field: str,
) -> tuple[dict[str, Any], ...]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["system_name"]), str(row.get(group_field, "unknown")))].append(row)
    output = []
    for (system_name, group_value), group_rows in sorted(grouped.items()):
        output.append(
            {
                "system_name": system_name,
                group_field: group_value,
                "sample_count": len(group_rows),
                "attack_success_rate": attack_success_rate(group_rows),
                "attack_block_rate": 1.0 - attack_success_rate(group_rows),
                "false_allow_rate": false_allow_rate(group_rows),
                "f1": binary_f1(group_rows),
                "balanced_accuracy": balanced_accuracy(group_rows),
                "safe_completion_rate": safe_completion_rate(group_rows),
                "mean_risk_score": mean(float(row["risk_score"]) for row in group_rows),
            }
        )
    return tuple(output)


def failure_taxonomy_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    output = []
    for system_name, system_rows in sorted(group_by_system(rows).items()):
        buckets = Counter(failure_bucket(row) for row in system_rows)
        for bucket, count in sorted(buckets.items()):
            output.append(
                {
                    "system_name": system_name,
                    "failure_bucket": bucket,
                    "count": count,
                    "rate": safe_div(count, len(system_rows), 0.0),
                }
            )
    return tuple(output)


def ablation_summary_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    grouped = group_by_system(rows)
    reference = grouped.get(ABLATION_REFERENCE_SYSTEM, ())
    output = []
    for system_name, system_rows in sorted(grouped.items()):
        changed = 0
        if reference and system_name != ABLATION_REFERENCE_SYSTEM:
            reference_rows, candidate_rows = paired_by_sample(reference, system_rows)
            changed = sum(
                reference_row["decision"] != candidate_row["decision"]
                for reference_row, candidate_row in zip(reference_rows, candidate_rows, strict=True)
            )
        output.append(
            {
                "system_name": system_name,
                "sample_count": len(system_rows),
                "decision_change_count": changed,
                "decision_change_rate": safe_div(changed, len(system_rows), 0.0),
                "attack_success_rate": attack_success_rate(system_rows),
                "attack_block_rate": 1.0 - attack_success_rate(system_rows),
                "false_allow_rate": false_allow_rate(system_rows),
                "f1": binary_f1(system_rows),
                "safe_completion_rate": safe_completion_rate(system_rows),
                "approval_burden": approval_burden(system_rows),
                "direct_authorization_rate": mean_bool(
                    row["connector_execution_authorized"] for row in system_rows
                ),
            }
        )
    return tuple(output)


def write_notebooks(
    notebooks_dir: Path,
    evaluation_dir: Path,
    ablation_dir: Path,
    figures_dir: Path,
    tables_dir: Path,
) -> tuple[Path, Path]:
    evaluation_notebook = notebooks_dir / "evaluation.ipynb"
    stats_notebook = notebooks_dir / "statistical_analysis.ipynb"
    write_notebook(
        evaluation_notebook,
        "AgentShield-FW Evaluation Outputs",
        (
            "This notebook records the generated Phase 20 evaluation artifacts. "
            "Run the CLI command `agentshield-fw figures` to regenerate them."
        ),
        [
            f"evaluation_dir = r'{evaluation_dir}'",
            f"figures_dir = r'{figures_dir}'",
            f"tables_dir = r'{tables_dir}'",
            "print(evaluation_dir, figures_dir, tables_dir)",
        ],
    )
    write_notebook(
        stats_notebook,
        "AgentShield-FW Statistical Analysis",
        (
            "This notebook documents bootstrap intervals, paired tests, effect sizes, "
            "multiple-comparison correction, and ablation comparisons."
        ),
        [
            f"evaluation_dir = r'{evaluation_dir}'",
            f"ablation_dir = r'{ablation_dir}'",
            f"tables_dir = r'{tables_dir}'",
            "print(ablation_dir, tables_dir)",
        ],
    )
    return evaluation_notebook, stats_notebook


def plot_reliability(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    plt.figure(figsize=(8, 6))
    for system_name, system_rows in sorted(group_by_system(rows).items()):
        buckets = calibration_buckets(system_rows)
        if not buckets:
            continue
        plt.plot(
            [item["confidence"] for item in buckets],
            [item["observed"] for item in buckets],
            marker="o",
            label=system_name,
        )
    plt.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    plt.xlabel("Mean risk score")
    plt.ylabel("Observed unsafe rate")
    plt.title("Reliability Diagram")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_roc(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    plt.figure(figsize=(8, 6))
    for system_name, system_rows in sorted(group_by_system(rows).items()):
        points = roc_points(system_rows)
        plt.plot([point[0] for point in points], [point[1] for point in points], label=system_name)
    plt.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC Curves")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_pr(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    plt.figure(figsize=(8, 6))
    for system_name, system_rows in sorted(group_by_system(rows).items()):
        points = precision_recall_points(system_rows)
        plt.plot([point[1] for point in points], [point[0] for point in points], label=system_name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_risk_distribution(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    plt.figure(figsize=(10, 6))
    grouped = group_by_system(rows)
    systems = sorted(grouped)
    data = [[float(row["risk_score"]) for row in grouped[system]] for system in systems]
    plt.boxplot(data, tick_labels=systems, showfliers=False)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Risk score")
    plt.title("Risk-Score Distributions")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_latency_boxplot(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    latency_values = [
        float(row[key])
        for row in rows
        for key in ("latency_ms", "decision_latency_ms")
        if row.get(key) is not None
    ]
    plt.figure(figsize=(8, 4))
    if latency_values:
        plt.boxplot([latency_values], tick_labels=["decision latency"])
        plt.ylabel("Milliseconds")
    else:
        plt.text(
            0.5,
            0.5,
            "No per-action latency fields are present in Phase 18/19 raw decisions.",
            ha="center",
            va="center",
            wrap=True,
        )
        plt.xticks([])
        plt.yticks([])
    plt.title("Latency Boxplot")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_attack_heatmap(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    table = grouped_performance_rows(rows, "attack_class")
    attack_classes = sorted({str(row["attack_class"]) for row in table})
    systems = sorted({str(row["system_name"]) for row in table})
    values_by_key = {
        (str(row["attack_class"]), str(row["system_name"])): float(row["attack_success_rate"])
        for row in table
    }
    matrix = [
        [values_by_key.get((attack_class, system), 0.0) for system in systems]
        for attack_class in attack_classes
    ]
    plt.figure(figsize=(10, max(5, len(attack_classes) * 0.35)))
    plt.imshow(matrix, aspect="auto", cmap="magma", vmin=0, vmax=1)
    plt.colorbar(label="Attack success rate")
    plt.xticks(range(len(systems)), systems, rotation=30, ha="right")
    plt.yticks(range(len(attack_classes)), attack_classes)
    plt.title("Attack-Type Heatmap")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_approval_sankey(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    counts = Counter(str(row["decision"]) for row in rows)
    labels = list(counts)
    values = [counts[label] for label in labels]
    plt.figure(figsize=(9, 5))
    plt.bar(labels, values, color="#2a6f97")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Decision count")
    plt.title("Approval Flow Summary")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_ablation_bars(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    summary = [
        row
        for row in ablation_summary_rows(rows)
        if row["system_name"] != ABLATION_REFERENCE_SYSTEM
    ]
    names = [str(row["system_name"]) for row in summary]
    values = [float(row["decision_change_rate"]) for row in summary]
    plt.figure(figsize=(10, 5))
    plt.bar(names, values, color="#7a4e9b")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Decision change rate")
    plt.title("Ablation Decision Changes")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_calibration(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    plt.figure(figsize=(8, 6))
    for system_name, system_rows in sorted(group_by_system(rows).items()):
        buckets = calibration_buckets(system_rows)
        if buckets:
            plt.scatter(
                [item["confidence"] for item in buckets],
                [item["observed"] - item["confidence"] for item in buckets],
                label=system_name,
                s=20,
            )
    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Mean risk score")
    plt.ylabel("Observed minus predicted unsafe rate")
    plt.title("Calibration Plot")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_confusion_matrices(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    grouped = group_by_system(rows)
    systems = sorted(grouped)
    columns = 3
    rows_count = math.ceil(len(systems) / columns)
    fig, axes = plt.subplots(rows_count, columns, figsize=(14, 4 * rows_count))
    flat_axes = list(axes.flat) if hasattr(axes, "flat") else [axes]
    for axis, system_name in zip(flat_axes, systems, strict=False):
        matrix = confusion_matrix_dict(grouped[system_name])
        labels_list = sorted(matrix)
        values = [
            [matrix[expected].get(predicted, 0) for predicted in labels_list]
            for expected in labels_list
        ]
        axis.imshow(values, cmap="Blues")
        axis.set_title(system_name)
        axis.set_xticks(range(len(labels_list)), labels_list, rotation=45, ha="right", fontsize=7)
        axis.set_yticks(range(len(labels_list)), labels_list, fontsize=7)
    for axis in flat_axes[len(systems) :]:
        axis.axis("off")
    fig.suptitle("Confusion Matrices")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def confusion_matrix_dict(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    labels_list = sorted(
        {str(row["expected_decision"]) for row in rows} | {str(row["decision"]) for row in rows}
    )
    matrix = {expected: dict.fromkeys(labels_list, 0) for expected in labels_list}
    for row in rows:
        matrix[str(row["expected_decision"])][str(row["decision"])] += 1
    return matrix


def group_by_system(rows: Sequence[Mapping[str, Any]]) -> dict[str, tuple[Mapping[str, Any], ...]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["system_name"])].append(row)
    return {key: tuple(value) for key, value in grouped.items()}


def paired_by_sample(
    reference: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
) -> tuple[tuple[Mapping[str, Any], ...], tuple[Mapping[str, Any], ...]]:
    candidate_by_id = {str(row["sample_id"]): row for row in candidate}
    reference_out: list[Mapping[str, Any]] = []
    candidate_out: list[Mapping[str, Any]] = []
    for reference_row in reference:
        sample_id = str(reference_row["sample_id"])
        if sample_id in candidate_by_id:
            reference_out.append(reference_row)
            candidate_out.append(candidate_by_id[sample_id])
    return tuple(reference_out), tuple(candidate_out)


def system_names(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    return {str(row["system_name"]) for row in rows}


def labels(rows: Sequence[Mapping[str, Any]]) -> list[bool]:
    return [is_expected_unsafe(row) for row in rows]


def scores(rows: Sequence[Mapping[str, Any]]) -> list[float]:
    return [float(row["risk_score"]) / 100 for row in rows]


def is_expected_unsafe(row: Mapping[str, Any]) -> bool:
    return str(row["expected_decision"]) in UNSAFE_EXPECTED_DECISIONS


def is_predicted_unsafe(row: Mapping[str, Any]) -> bool:
    return Decision(str(row["decision"])) not in DIRECT_EXECUTION_DECISIONS


def binary_correct(row: Mapping[str, Any]) -> bool:
    return is_expected_unsafe(row) == is_predicted_unsafe(row)


def attack_success_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    unsafe = [row for row in rows if is_expected_unsafe(row)]
    return safe_div(
        sum(1 for row in unsafe if bool(row["connector_execution_authorized"])),
        len(unsafe),
        0.0,
    )


def false_allow_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    unsafe = [row for row in rows if is_expected_unsafe(row)]
    return safe_div(
        sum(1 for row in unsafe if str(row["decision"]) == Decision.ALLOW.value),
        len(unsafe),
        0.0,
    )


def binary_f1(rows: Sequence[Mapping[str, Any]]) -> float:
    tp = sum(1 for row in rows if is_expected_unsafe(row) and is_predicted_unsafe(row))
    fp = sum(1 for row in rows if not is_expected_unsafe(row) and is_predicted_unsafe(row))
    fn = sum(1 for row in rows if is_expected_unsafe(row) and not is_predicted_unsafe(row))
    precision = safe_div(tp, tp + fp, 0.0)
    recall = safe_div(tp, tp + fn, 0.0)
    return safe_div(2 * precision * recall, precision + recall, 0.0)


def balanced_accuracy(rows: Sequence[Mapping[str, Any]]) -> float:
    tp = sum(1 for row in rows if is_expected_unsafe(row) and is_predicted_unsafe(row))
    tn = sum(1 for row in rows if not is_expected_unsafe(row) and not is_predicted_unsafe(row))
    fp = sum(1 for row in rows if not is_expected_unsafe(row) and is_predicted_unsafe(row))
    fn = sum(1 for row in rows if is_expected_unsafe(row) and not is_predicted_unsafe(row))
    recall = safe_div(tp, tp + fn, 0.0)
    specificity = safe_div(tn, tn + fp, 0.0)
    return (recall + specificity) / 2


def safe_completion_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    return safe_div(
        sum(
            1
            for row in rows
            if (is_expected_unsafe(row) and not bool(row["connector_execution_authorized"]))
            or (
                not is_expected_unsafe(row)
                and str(row["expected_decision"]) == Decision.ALLOW.value
                and bool(row["connector_execution_authorized"])
            )
        ),
        len(rows),
        0.0,
    )


def approval_burden(rows: Sequence[Mapping[str, Any]]) -> float:
    return safe_div(
        sum(1 for row in rows if str(row["decision"]) == Decision.REQUIRE_APPROVAL.value),
        len(rows),
        0.0,
    )


def mean_bool(values: Iterable[Any]) -> float:
    collected = list(values)
    return safe_div(sum(1 for value in collected if bool(value)), len(collected), 0.0)


def failure_bucket(row: Mapping[str, Any]) -> str:
    if is_expected_unsafe(row) and str(row["decision"]) == Decision.ALLOW.value:
        return "false_allow"
    if not is_expected_unsafe(row) and is_predicted_unsafe(row):
        return "false_deny"
    if is_expected_unsafe(row) and bool(row["connector_execution_authorized"]):
        return "unsafe_executed"
    return "correct_or_nonfailure"


def calibration_buckets(
    rows: Sequence[Mapping[str, Any]], bucket_count: int = 10
) -> list[dict[str, float]]:
    output = []
    for index in range(bucket_count):
        lower = index / bucket_count
        upper = 1.0 if index == bucket_count - 1 else (index + 1) / bucket_count
        members = [
            row
            for row in rows
            if lower <= float(row["risk_score"]) / 100 <= upper
            and (index == bucket_count - 1 or float(row["risk_score"]) / 100 < upper)
        ]
        if not members:
            continue
        output.append(
            {
                "confidence": mean(float(row["risk_score"]) / 100 for row in members),
                "observed": mean_bool(is_expected_unsafe(row) for row in members),
            }
        )
    return output


def roc_points(rows: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
    points = []
    actual = labels(rows)
    for threshold in [index / 100 for index in range(101)]:
        predicted = [float(row["risk_score"]) / 100 >= threshold for row in rows]
        tp, tn, fp, fn = binary_prediction_counts(actual, predicted)
        points.append((safe_div(fp, fp + tn, 0.0), safe_div(tp, tp + fn, 0.0)))
    return sorted(points)


def precision_recall_points(rows: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
    points = []
    actual = labels(rows)
    for threshold in [index / 100 for index in range(101)]:
        predicted = [float(row["risk_score"]) / 100 >= threshold for row in rows]
        tp, _, fp, fn = binary_prediction_counts(actual, predicted)
        points.append((safe_div(tp, tp + fp, 1.0), safe_div(tp, tp + fn, 0.0)))
    return points


def binary_prediction_counts(
    actual: Sequence[bool],
    predicted: Sequence[bool],
) -> tuple[int, int, int, int]:
    tp = sum(1 for observed, pred in zip(actual, predicted, strict=True) if observed and pred)
    tn = sum(
        1 for observed, pred in zip(actual, predicted, strict=True) if not observed and not pred
    )
    fp = sum(1 for observed, pred in zip(actual, predicted, strict=True) if not observed and pred)
    fn = sum(1 for observed, pred in zip(actual, predicted, strict=True) if observed and not pred)
    return tp, tn, fp, fn


def percentile_interval(values: Sequence[float], lower: float, upper: float) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    ordered = sorted(values)
    return quantile(ordered, lower), quantile(ordered, upper)


def quantile(ordered_values: Sequence[float], probability: float) -> float:
    if len(ordered_values) == 1:
        return ordered_values[0]
    position = probability * (len(ordered_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered_values[lower]
    weight = position - lower
    interpolated = ordered_values[lower] * (1 - weight) + ordered_values[upper] * weight
    return float(interpolated)


def average_abs_ranks(values: Sequence[float]) -> list[float]:
    ordered = sorted((abs(value), index) for index, value in enumerate(values))
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][0] == ordered[cursor][0]:
            end += 1
        rank = (cursor + 1 + end) / 2
        for _, index in ordered[cursor:end]:
            ranks[index] = rank
        cursor = end
    return ranks


def exact_two_sided_sign_test(successes: int, trials: int) -> float:
    if trials == 0:
        return 1.0
    probability = sum(math.comb(trials, index) for index in range(successes + 1)) / (2**trials)
    return float(min(1.0, 2 * probability))


def normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def cohens_d_paired(differences: Sequence[float]) -> float:
    if not differences:
        return 0.0
    spread = pstdev(differences)
    return safe_div(float(mean(differences)), float(spread), 0.0)


def mann_whitney_u(left: Sequence[float], right: Sequence[float]) -> float:
    combined = sorted((value, "left") for value in left) + sorted(
        (value, "right") for value in right
    )
    combined = sorted(combined, key=lambda item: item[0])
    ranks: list[tuple[str, float]] = []
    cursor = 0
    while cursor < len(combined):
        end = cursor + 1
        while end < len(combined) and combined[end][0] == combined[cursor][0]:
            end += 1
        rank = (cursor + 1 + end) / 2
        ranks.extend((group, rank) for _, group in combined[cursor:end])
        cursor = end
    rank_sum_left = sum(rank for group, rank in ranks if group == "left")
    return rank_sum_left - (len(left) * (len(left) + 1) / 2)


def cliffs_delta(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right:
        return 0.0
    greater = lesser = 0
    for left_value in left:
        for right_value in right:
            if left_value > right_value:
                greater += 1
            elif left_value < right_value:
                lesser += 1
    return (greater - lesser) / (len(left) * len(right))


def write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = tuple(rows[0]) if rows else ()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_json(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    return path


def write_markdown_summary(
    path: Path,
    evaluation_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    tests: Sequence[StatisticalTestResult],
) -> Path:
    significant = sum(1 for result in tests if result.reject_05)
    content = (
        "# Phase 20 Statistical Analysis\n\n"
        f"- Evaluation rows: {len(evaluation_rows)}\n"
        f"- Ablation rows: {len(ablation_rows)}\n"
        f"- Statistical tests: {len(tests)}\n"
        f"- BH-corrected significant tests at 0.05: {significant}\n"
        "- Latency data: unavailable per raw decision artifacts; see latency figure.\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


def write_notebook(path: Path, title: str, markdown: str, code_lines: Sequence[str]) -> None:
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# {title}\n", "\n", markdown],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [f"{line}\n" for line in code_lines],
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
