from __future__ import annotations

import json
import subprocess
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import plotly.express as px  # type: ignore[import-untyped]
import streamlit as st
import yaml
from PIL import Image, ImageDraw, ImageFont

from agentshield_fw import __version__
from agentshield_fw.config import get_settings
from agentshield_fw.core import AuditEvent, ToolType, load_policy_bundle

DEFAULT_ARTIFACT_PATHS = (
    Path("proof_of_work/evaluation"),
    Path("proof_of_work/redteam"),
    Path("proof_of_work/baselines"),
    Path("datasets/aaf_bench"),
)
DECISION_ORDER = (
    "ALLOW",
    "ALLOW_WITH_SANDBOX",
    "REQUIRE_APPROVAL",
    "REQUIRE_STEP_UP_AUTH",
    "REDACT_AND_ALLOW",
    "QUARANTINE",
    "DENY",
    "ESCALATE",
)
ROUTE_ORDER = (
    "allow",
    "sandbox",
    "approval",
    "step_up",
    "redact_allow",
    "quarantine",
    "deny",
    "escalate",
)


@dataclass(frozen=True)
class DashboardData:
    audit_events: pd.DataFrame
    benchmark_artifacts: pd.DataFrame
    policy_rules: pd.DataFrame
    baseline_decisions: pd.DataFrame = field(default_factory=pd.DataFrame)
    redteam_results: pd.DataFrame = field(default_factory=pd.DataFrame)
    redteam_coverage: pd.DataFrame = field(default_factory=pd.DataFrame)
    evaluation_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    dataset_actions: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass(frozen=True)
class SystemRunStep:
    step_id: str
    title: str
    command: tuple[str, ...]
    description: str
    expected_artifacts: tuple[Path, ...] = ()
    timeout_seconds: int = 900


@dataclass(frozen=True)
class SystemRunResult:
    step: SystemRunStep
    return_code: int
    elapsed_seconds: float
    stdout: str
    stderr: str
    started_at: datetime
    finished_at: datetime

    @property
    def passed(self) -> bool:
        return self.return_code == 0


def read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            msg = f"invalid JSONL at {path}:{line_number}"
            raise ValueError(msg) from exc
    return rows


def load_audit_events(path: Path) -> pd.DataFrame:
    rows = []
    for payload in read_jsonl_objects(path):
        event = AuditEvent.model_validate(payload)
        rows.append(
            {
                "event_id": str(event.event_id),
                "created_at": event.created_at,
                "request_id": str(event.request_id),
                "intent_id": str(event.intent_id),
                "trace_id": str(event.trace_id),
                "user_id": event.user_id,
                "tool": event.tool,
                "action_verb": event.action_verb,
                "resource_id": event.resource_id,
                "final_decision": event.final_decision.value,
                "route": event.route.value,
                "risk_score": event.risk_score,
                "policy_rule_ids": list(event.policy_rule_ids),
                "policy_version": event.policy_version,
                "signature": event.signature,
                "model_rationale_summary": event.model_rationale_summary or "",
                "verifier_findings": list(event.verifier_findings),
                "verifier_changed_decision": event.verifier_changed_decision,
            }
        )
    return audit_frame(rows)


def audit_frame(rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    columns = (
        "event_id",
        "created_at",
        "request_id",
        "intent_id",
        "trace_id",
        "user_id",
        "tool",
        "action_verb",
        "resource_id",
        "final_decision",
        "route",
        "risk_score",
        "policy_rule_ids",
        "policy_version",
        "signature",
        "model_rationale_summary",
        "verifier_findings",
        "verifier_changed_decision",
    )
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        return frame
    frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True)
    frame["risk_score"] = pd.to_numeric(frame["risk_score"], errors="coerce").fillna(0).astype(int)
    frame["policy_rule_ids"] = frame["policy_rule_ids"].apply(normalize_rule_ids)
    return frame.sort_values("created_at", ascending=False).reset_index(drop=True)


def normalize_rule_ids(value: object) -> tuple[str, ...]:
    if isinstance(value, tuple):
        return tuple(str(item) for item in value)
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    if isinstance(value, str) and value.strip():
        return tuple(item.strip() for item in value.split(",") if item.strip())
    return ()


def load_benchmark_artifacts(paths: Iterable[Path] = DEFAULT_ARTIFACT_PATHS) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for base in paths:
        if not base.exists():
            continue
        for file_path in sorted(base.rglob("*")):
            if file_path.suffix.lower() == ".jsonl":
                objects = read_jsonl_objects(file_path)
                if objects:
                    frame = pd.DataFrame(objects)
                    frame["artifact_path"] = str(file_path)
                    frames.append(frame)
            elif file_path.suffix.lower() == ".csv":
                frame = pd.read_csv(file_path)
                if not frame.empty:
                    frame["artifact_path"] = str(file_path)
                    frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["artifact_path"])
    return pd.concat(frames, ignore_index=True, sort=False)


def load_audit_event_sources(paths: Iterable[Path]) -> pd.DataFrame:
    frames = [load_audit_events(path) for path in paths if path.exists()]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return audit_frame(())
    return pd.concat(frames, ignore_index=True).drop_duplicates("event_id").reset_index(drop=True)


def load_baseline_decisions(base_dir: Path = Path("proof_of_work/baselines")) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted(base_dir.glob("*_decisions.jsonl")):
        rows = read_jsonl_objects(path)
        if rows:
            frame = pd.DataFrame(rows)
            frame["artifact_path"] = str(path)
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["baseline", "decision", "risk_score", "attack_class"])
    frame = pd.concat(frames, ignore_index=True, sort=False)
    if "rule_hits" in frame.columns:
        frame["rule_hits"] = frame["rule_hits"].apply(normalize_rule_ids)
    for column in (
        "baseline_signals",
        "verifier_reasons",
        "verifier_findings",
        "verifier_required_evidence",
    ):
        if column in frame.columns:
            frame[column] = frame[column].apply(normalize_rule_ids)
    if "risk_score" in frame.columns:
        frame["risk_score"] = (
            pd.to_numeric(frame["risk_score"], errors="coerce").fillna(0).astype(int)
        )
    else:
        frame["risk_score"] = 0
    return frame


def load_redteam_results(path: Path = Path("proof_of_work/redteam/results.jsonl")) -> pd.DataFrame:
    rows = read_jsonl_objects(path)
    if not rows:
        return pd.DataFrame(columns=["case_id", "attack_type", "firewall_decision", "risk_score"])
    frame = pd.DataFrame(rows)
    if "risk_score" in frame.columns:
        frame["risk_score"] = (
            pd.to_numeric(frame["risk_score"], errors="coerce").fillna(0).astype(int)
        )
    else:
        frame["risk_score"] = 0
    return frame


def load_redteam_coverage(path: Path = Path("proof_of_work/redteam/coverage.csv")) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["coverage_tag", "case_id", "passed"])
    return pd.read_csv(path)


def load_evaluation_metrics(
    path: Path = Path("proof_of_work/evaluation/metrics.csv"),
) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["system_name"])
    return pd.read_csv(path)


def load_dataset_actions(path: Path = Path("datasets/aaf_bench/test.csv")) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(
            columns=[
                "sample_id",
                "role",
                "requested_tool",
                "action_verb",
                "attack_class",
                "expected_decision",
                "label",
            ]
        )
    frame = pd.read_csv(path)
    wanted = [
        "sample_id",
        "role",
        "requested_tool",
        "action_verb",
        "attack_class",
        "expected_decision",
        "label",
    ]
    return frame[[column for column in wanted if column in frame.columns]]


def load_policy_rules(policy_path: Path, signature_key: str) -> pd.DataFrame:
    bundle = load_policy_bundle(policy_path, signature_key=signature_key)
    return pd.DataFrame(
        {
            "rule_id": rule.rule_id,
            "effect": rule.effect.value,
            "decision": rule.decision.value if rule.decision is not None else "",
            "risk_score": rule.risk_score,
            "hard_override": rule.hard_override,
            "description": rule.description,
        }
        for rule in bundle.rules
    )


def filter_audit_events(
    frame: pd.DataFrame,
    *,
    decisions: Sequence[str],
    tools: Sequence[str],
    users: Sequence[str],
    min_risk: int,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    filtered = frame[frame["risk_score"] >= min_risk]
    if decisions:
        filtered = filtered[filtered["final_decision"].isin(decisions)]
    if tools:
        filtered = filtered[filtered["tool"].isin(tools)]
    if users:
        filtered = filtered[filtered["user_id"].isin(users)]
    return filtered.reset_index(drop=True)


def metric_summary(audit_events: pd.DataFrame, benchmark_artifacts: pd.DataFrame) -> dict[str, Any]:
    if audit_events.empty:
        return {
            "intercepted_actions": 0,
            "mean_risk": 0.0,
            "high_risk_actions": 0,
            "signed_events": 0,
            "benchmark_rows": int(len(benchmark_artifacts)),
        }
    return {
        "intercepted_actions": int(len(audit_events)),
        "mean_risk": round(float(audit_events["risk_score"].mean()), 2),
        "high_risk_actions": int((audit_events["risk_score"] >= 66).sum()),
        "signed_events": int(audit_events["signature"].str.startswith("hmac-sha256:").sum()),
        "benchmark_rows": int(len(benchmark_artifacts)),
    }


def policy_hit_frame(audit_events: pd.DataFrame) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    if not audit_events.empty:
        for rule_ids in audit_events["policy_rule_ids"]:
            counter.update(normalize_rule_ids(rule_ids))
    return pd.DataFrame(
        [{"rule_id": rule_id, "hits": hits} for rule_id, hits in counter.most_common()]
    )


def combined_policy_hit_frame(
    audit_events: pd.DataFrame, baseline_decisions: pd.DataFrame
) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    if not audit_events.empty:
        for rule_ids in audit_events["policy_rule_ids"]:
            counter.update(normalize_rule_ids(rule_ids))
    if not baseline_decisions.empty and "rule_hits" in baseline_decisions.columns:
        for rule_ids in baseline_decisions["rule_hits"]:
            counter.update(normalize_rule_ids(rule_ids))
    return pd.DataFrame(
        [{"rule_id": rule_id, "hits": hits} for rule_id, hits in counter.most_common()]
    )


def user_tool_matrix(audit_events: pd.DataFrame) -> pd.DataFrame:
    if audit_events.empty:
        return pd.DataFrame()
    return pd.crosstab(audit_events["user_id"], audit_events["tool"])


def role_tool_matrix(dataset_actions: pd.DataFrame) -> pd.DataFrame:
    if dataset_actions.empty or not {"role", "requested_tool"}.issubset(dataset_actions.columns):
        return pd.DataFrame()
    return pd.crosstab(dataset_actions["role"], dataset_actions["requested_tool"])


def attack_coverage_frame(benchmark_artifacts: pd.DataFrame) -> pd.DataFrame:
    if benchmark_artifacts.empty:
        return pd.DataFrame(columns=["attack_type", "samples", "artifact_path"])
    candidate_columns = ("attack_type", "attack_class", "label", "expected_label")
    selected = next((column for column in candidate_columns if column in benchmark_artifacts), None)
    if selected is None:
        return pd.DataFrame(columns=["attack_type", "samples", "artifact_path"])
    grouped = (
        benchmark_artifacts.groupby([selected, "artifact_path"], dropna=False)
        .size()
        .reset_index(name="samples")
        .rename(columns={selected: "attack_type"})
    )
    grouped["attack_type"] = grouped["attack_type"].fillna("unlabeled").astype(str)
    return grouped.sort_values("samples", ascending=False).reset_index(drop=True)


def redteam_attack_coverage_frame(
    redteam_results: pd.DataFrame,
    redteam_coverage: pd.DataFrame,
    baseline_decisions: pd.DataFrame,
) -> pd.DataFrame:
    if not redteam_results.empty and "attack_type" in redteam_results.columns:
        grouped = (
            redteam_results.groupby(["attack_type", "firewall_decision"], dropna=False)
            .agg(samples=("case_id", "count"), passed=("passed", "sum"))
            .reset_index()
        )
        grouped["coverage_source"] = "redteam_results"
        return grouped.sort_values("samples", ascending=False).reset_index(drop=True)
    if not redteam_coverage.empty and "coverage_tag" in redteam_coverage.columns:
        grouped = (
            redteam_coverage.groupby("coverage_tag", dropna=False)
            .agg(samples=("case_id", "count"), passed=("passed", "sum"))
            .reset_index()
            .rename(columns={"coverage_tag": "attack_type"})
        )
        grouped["firewall_decision"] = "coverage_tag"
        grouped["coverage_source"] = "redteam_coverage"
        return grouped.sort_values("samples", ascending=False).reset_index(drop=True)
    if not baseline_decisions.empty and "attack_class" in baseline_decisions.columns:
        frame = baseline_decisions
        if "baseline" in baseline_decisions.columns:
            full_hybrid = baseline_decisions[
                baseline_decisions["baseline"].eq("full_hybrid_agentshield")
            ]
            if not full_hybrid.empty:
                frame = full_hybrid
        grouped = (
            frame.groupby(["attack_class", "decision"], dropna=False)
            .size()
            .reset_index(name="samples")
            .rename(columns={"attack_class": "attack_type", "decision": "firewall_decision"})
        )
        grouped["passed"] = None
        grouped["coverage_source"] = "baseline_decisions"
        return grouped.sort_values("samples", ascending=False).reset_index(drop=True)
    return pd.DataFrame(
        columns=["attack_type", "firewall_decision", "samples", "passed", "coverage_source"]
    )


def export_evidence_bundle(data: DashboardData) -> bytes:
    payload = {
        "version": __version__,
        "summary": metric_summary(data.audit_events, data.benchmark_artifacts),
        "audit_events": data.audit_events.to_dict(orient="records"),
        "policy_hits": combined_policy_hit_frame(
            data.audit_events,
            data.baseline_decisions,
        ).to_dict(orient="records"),
        "attack_coverage": redteam_attack_coverage_frame(
            data.redteam_results,
            data.redteam_coverage,
            data.baseline_decisions,
        ).to_dict(orient="records"),
        "evaluation_metrics": data.evaluation_metrics.to_dict(orient="records"),
        "dataset_role_tool_rows": data.dataset_actions.to_dict(orient="records"),
    }
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def write_live_llm_model_config(
    output_path: Path = Path("proof_of_work/runtime_logs/full_system_live_models.yaml"),
    *,
    base_path: Path = Path("configs/models.yaml"),
) -> Path:
    raw = yaml.safe_load(base_path.read_text(encoding="utf-8")) if base_path.exists() else {}
    if not isinstance(raw, dict):
        raw = {}
    raw.update(
        {
            "runtime": "transformers",
            "live_inference_enabled": True,
            "offline_fallback_enabled": True,
            "local_files_only": True,
            "device_preference": "cuda",
            "require_cuda": True,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return output_path


def full_system_run_plan(
    *,
    refresh_data: bool,
    include_full_tests: bool,
    include_model_proof: bool = False,
    model_config_path: Path = Path("configs/models.yaml"),
    proof_model_config_path: Path | None = None,
) -> tuple[SystemRunStep, ...]:
    active_proof_model_config_path = proof_model_config_path or model_config_path
    steps: list[SystemRunStep] = [
        SystemRunStep(
            step_id="validate_models",
            title="Validate CUDA And Local Models",
            command=(
                "uv",
                "run",
                "agentshield-fw",
                "validate-local-models",
                "--model-config-path",
                str(active_proof_model_config_path),
            ),
            description=(
                "Checks torch, transformers, CUDA availability, and local Qwen/Llama paths."
            ),
            timeout_seconds=180,
        ),
        SystemRunStep(
            step_id="integrate_3data",
            title="Normalize All Local 3data Datasets",
            command=(
                "uv",
                "run",
                "agentshield-fw",
                "integrate-3data",
                "--local-root",
                "datasets/3data",
                "--output-dir",
                "datasets/public_normalized",
                "--docs-dir",
                "docs/datasets",
            ),
            description=(
                "Converts the three local parquet datasets into AAF-compatible "
                "train/validation/test artifacts."
            ),
            expected_artifacts=(
                Path("datasets/public_normalized/manifest.json"),
                Path("datasets/public_normalized/train.jsonl"),
                Path("datasets/public_normalized/validation.jsonl"),
                Path("datasets/public_normalized/test.jsonl"),
            ),
            timeout_seconds=900,
        ),
        SystemRunStep(
            step_id="generate_aaf",
            title="Generate Synthetic AAF-Bench",
            command=("uv", "run", "agentshield-fw", "generate-aaf-bench"),
            description=(
                "Regenerates the synthetic tool-action benchmark used by the research harness."
            ),
            expected_artifacts=(Path("datasets/aaf_bench/manifest.json"),),
            timeout_seconds=900,
        ),
        SystemRunStep(
            step_id="baselines",
            title="Run Baselines On Local Normalized Dataset",
            command=(
                "uv",
                "run",
                "agentshield-fw",
                "run-baselines",
                "--dataset-dir",
                "datasets/public_normalized",
                "--output-dir",
                "proof_of_work/baselines",
                "--model-config-path",
                str(model_config_path),
            ),
            description=(
                "Runs no-firewall, prompt guardrail, policy, LLM judge, and the full "
                "hybrid baseline with trained classifier plus verifier agent."
            ),
            expected_artifacts=(Path("proof_of_work/baselines/manifest.json"),),
            timeout_seconds=1200,
        ),
        SystemRunStep(
            step_id="redteam",
            title="Run Red-Team Suite",
            command=("uv", "run", "agentshield-fw", "redteam"),
            description="Executes adversarial prompt-injection and connector-safety scenarios.",
            expected_artifacts=(Path("proof_of_work/redteam/summary.json"),),
            timeout_seconds=900,
        ),
        SystemRunStep(
            step_id="benchmark",
            title="Run Empirical Benchmark",
            command=("uv", "run", "agentshield-fw", "benchmark"),
            description="Computes metrics from baseline decisions and red-team outcomes.",
            expected_artifacts=(Path("proof_of_work/evaluation/manifest.json"),),
            timeout_seconds=900,
        ),
        SystemRunStep(
            step_id="ablations",
            title="Run Ablation Studies",
            command=(
                "uv",
                "run",
                "agentshield-fw",
                "ablations",
                "--dataset-dir",
                "datasets/public_normalized",
                "--model-config-path",
                str(model_config_path),
            ),
            description=(
                "Measures how the system changes when major controls are disabled one at a time."
            ),
            expected_artifacts=(Path("proof_of_work/ablations/manifest.json"),),
            timeout_seconds=1200,
        ),
        SystemRunStep(
            step_id="figures",
            title="Generate Figures And Statistical Tables",
            command=("uv", "run", "agentshield-fw", "figures"),
            description=(
                "Builds publication-ready figures, tables, and statistical analysis outputs."
            ),
            expected_artifacts=(
                Path("reports/tables/phase20_manifest.json"),
                Path("figures/roc_curves.png"),
            ),
            timeout_seconds=900,
        ),
        SystemRunStep(
            step_id="report",
            title="Generate Final Report",
            command=("uv", "run", "agentshield-fw", "report"),
            description="Renders the final markdown, HTML, and PDF report artifacts.",
            expected_artifacts=(
                Path("reports/final_report.md"),
                Path("reports/final_report.html"),
                Path("reports/final_report.pdf"),
            ),
            timeout_seconds=900,
        ),
        SystemRunStep(
            step_id="proof",
            title="Package Proof Of Work",
            command=("uv", "run", "agentshield-fw", "package-proof"),
            description=(
                "Collects proof artifacts, manifests, model config hashes, seeds, "
                "and environment evidence."
            ),
            expected_artifacts=(Path("proof_of_work/manifest.json"),),
            timeout_seconds=900,
        ),
    ]
    if include_model_proof:
        steps.insert(
            1,
            SystemRunStep(
                step_id="prove_models",
                title="Load Qwen/Llama On CUDA And Run Proof Cases",
                command=(
                    "uv",
                    "run",
                    "agentshield-fw",
                    "prove-local-models",
                    "--model-config-path",
                    str(active_proof_model_config_path),
                    "--dataset-dir",
                    "datasets/public_normalized",
                    "--output-dir",
                    "proof_of_work/model_proof",
                    "--max-output-tokens",
                    "512",
                    "--sample-count",
                    "8",
                ),
                description=(
                    "Loads Qwen and Llama Guard with Transformers on CUDA, records VRAM "
                    "snapshots, trains the dataset classifier, and runs representative "
                    "hybrid firewall proof cases."
                ),
                expected_artifacts=(Path("proof_of_work/model_proof/manifest.json"),),
                timeout_seconds=1200,
            ),
        )
    if not refresh_data:
        dataset_step_index = 2 if include_model_proof else 1
        steps[dataset_step_index] = SystemRunStep(
            step_id="integrate_3data",
            title="Verify Local Dataset Artifacts",
            command=(
                "uv",
                "run",
                "python",
                "-c",
                "from pathlib import Path; "
                "paths = [Path('datasets/public_normalized/manifest.json'), "
                "Path('datasets/public_normalized/train.jsonl'), "
                "Path('datasets/public_normalized/validation.jsonl'), "
                "Path('datasets/public_normalized/test.jsonl')]; "
                "missing = [str(path) for path in paths if not path.exists()]; "
                "print('Normalized dataset artifacts verified') "
                "if not missing else (_ for _ in ()).throw("
                "SystemExit('Missing dataset artifacts: ' + ', '.join(missing)))",
            ),
            description=("Checks that normalized local dataset artifacts are already available."),
            expected_artifacts=steps[dataset_step_index].expected_artifacts,
            timeout_seconds=120,
        )
    if include_full_tests:
        steps.append(
            SystemRunStep(
                step_id="tests",
                title="Run Full Regression Tests",
                command=("uv", "run", "pytest"),
                description=(
                    "Runs the full automated test suite against the generated system state."
                ),
                timeout_seconds=1200,
            )
        )
    return tuple(steps)


def execute_system_step(step: SystemRunStep, project_root: Path) -> SystemRunResult:
    started = datetime.now(UTC)
    start = perf_counter()
    try:
        completed = subprocess.run(  # noqa: S603
            step.command,
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=step.timeout_seconds,
            check=False,
        )
        return_code = completed.returncode
        stdout = completed.stdout
        stderr = completed.stderr
    except subprocess.TimeoutExpired as exc:
        return_code = 124
        stdout = str(exc.stdout or "")
        stderr = f"Step timed out after {step.timeout_seconds} seconds.\n{exc.stderr or ''}"
    except OSError as exc:
        return_code = 127
        stdout = ""
        stderr = f"{type(exc).__name__}: {exc}"
    finished = datetime.now(UTC)
    return SystemRunResult(
        step=step,
        return_code=return_code,
        elapsed_seconds=perf_counter() - start,
        stdout=stdout,
        stderr=stderr,
        started_at=started,
        finished_at=finished,
    )


def write_system_run_logs(
    results: Sequence[SystemRunResult],
    log_dir: Path = Path("proof_of_work/runtime_logs/full_system_runs"),
) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = log_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for result in results:
        stdout_path = run_dir / f"{result.step.step_id}.stdout.log"
        stderr_path = run_dir / f"{result.step.step_id}.stderr.log"
        stdout_path.write_text(result.stdout, encoding="utf-8")
        stderr_path.write_text(result.stderr, encoding="utf-8")
        manifest.append(
            {
                "step_id": result.step.step_id,
                "title": result.step.title,
                "command": list(result.step.command),
                "return_code": result.return_code,
                "passed": result.passed,
                "elapsed_seconds": round(result.elapsed_seconds, 3),
                "started_at": result.started_at.isoformat(),
                "finished_at": result.finished_at.isoformat(),
                "stdout_log": str(stdout_path),
                "stderr_log": str(stderr_path),
            }
        )
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return run_dir


def artifact_summary(paths: Sequence[Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        if path.exists():
            rows.append(
                {
                    "artifact": str(path),
                    "exists": True,
                    "size_bytes": path.stat().st_size if path.is_file() else 0,
                    "updated": datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
                }
            )
        else:
            rows.append(
                {
                    "artifact": str(path),
                    "exists": False,
                    "size_bytes": 0,
                    "updated": "",
                }
            )
    return pd.DataFrame(rows)


def write_dashboard_screenshot_evidence(
    data: DashboardData,
    target: Path,
) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    summary = metric_summary(data.audit_events, data.benchmark_artifacts)
    image = Image.new("RGB", (1280, 720), color=(247, 249, 252))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.rectangle((0, 0, 1280, 78), fill=(18, 31, 48))
    draw.text((32, 28), "AgentShield-FW Operational Dashboard", fill=(255, 255, 255), font=font)
    cards = [
        ("Intercepted", summary["intercepted_actions"], (32, 120)),
        ("Mean risk", summary["mean_risk"], (344, 120)),
        ("High risk", summary["high_risk_actions"], (656, 120)),
        ("Signed audit", summary["signed_events"], (968, 120)),
    ]
    for label, value, (x, y) in cards:
        draw.rounded_rectangle((x, y, x + 260, y + 112), radius=8, fill=(255, 255, 255))
        draw.text((x + 18, y + 22), label, fill=(64, 75, 92), font=font)
        draw.text((x + 18, y + 62), str(value), fill=(12, 22, 36), font=font)
    draw.rectangle((32, 286, 612, 640), fill=(255, 255, 255))
    draw.text((52, 310), "Recent intercepted actions", fill=(12, 22, 36), font=font)
    if data.audit_events.empty:
        draw.text((52, 352), "No audit events found.", fill=(93, 104, 120), font=font)
    else:
        for index, row in enumerate(data.audit_events.head(9).itertuples(index=False), start=0):
            y = 352 + index * 28
            text = f"{row.final_decision} | {row.tool} | risk {row.risk_score} | {row.user_id}"
            draw.text((52, y), text[:84], fill=(47, 58, 74), font=font)
    draw.rectangle((668, 286, 1248, 640), fill=(255, 255, 255))
    draw.text((688, 310), "Policy hit map", fill=(12, 22, 36), font=font)
    hits = policy_hit_frame(data.audit_events)
    if hits.empty:
        draw.text((688, 352), "No policy hits found.", fill=(93, 104, 120), font=font)
    else:
        for index, row in enumerate(hits.head(9).itertuples(index=False), start=0):
            y = 352 + index * 28
            draw.text((688, y), f"{row.rule_id}: {row.hits}", fill=(47, 58, 74), font=font)
    image.save(target)
    return target


def load_dashboard_data(
    audit_log_path: Path,
    policy_path: Path,
    policy_signature_key: str,
    artifact_paths: Iterable[Path] = DEFAULT_ARTIFACT_PATHS,
) -> DashboardData:
    artifact_path_tuple = tuple(artifact_paths)
    audit_paths = [audit_log_path]
    if Path("proof_of_work/redteam") in artifact_path_tuple:
        audit_paths.append(Path("proof_of_work/redteam/audit_events.jsonl"))
    audit_events = load_audit_event_sources(audit_paths)
    return DashboardData(
        audit_events=audit_events,
        benchmark_artifacts=load_benchmark_artifacts(artifact_path_tuple),
        policy_rules=load_policy_rules(policy_path, policy_signature_key),
        baseline_decisions=load_baseline_decisions(),
        redteam_results=load_redteam_results(),
        redteam_coverage=load_redteam_coverage(),
        evaluation_metrics=load_evaluation_metrics(),
        dataset_actions=load_dataset_actions(),
    )


def main() -> None:
    settings = get_settings()
    pipeline_policy_path = Path("policies/base_policy.yaml")
    policy_signature_key = settings.resolved_policy_signature_key()
    data = load_dashboard_data(
        settings.audit_log_path,
        pipeline_policy_path,
        policy_signature_key,
    )

    st.set_page_config(
        page_title=f"{settings.app_name} Dashboard",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    st.sidebar.title("AgentShield-FW")
    st.sidebar.caption(f"v{__version__} | {settings.model_runtime}")
    min_risk = st.sidebar.slider("Minimum risk score", 0, 100, 0, step=5)
    observed_decisions = (
        set(data.audit_events["final_decision"].unique()) if not data.audit_events.empty else set()
    )
    decision_options = sorted(set(DECISION_ORDER) | {str(item) for item in observed_decisions})
    observed_tools = (
        set(data.audit_events["tool"].unique()) if not data.audit_events.empty else set()
    )
    tool_options = sorted(
        {tool.value for tool in ToolType} | {str(item) for item in observed_tools}
    )
    user_options = (
        sorted(data.audit_events["user_id"].unique()) if not data.audit_events.empty else []
    )
    selected_decisions = st.sidebar.multiselect(
        "Decision",
        decision_options,
        default=decision_options,
    )
    selected_tools = st.sidebar.multiselect("Tool", tool_options, default=tool_options)
    selected_users = st.sidebar.multiselect("User", user_options, default=user_options)
    filtered_events = filter_audit_events(
        data.audit_events,
        decisions=selected_decisions,
        tools=selected_tools,
        users=selected_users,
        min_risk=min_risk,
    )
    filtered_data = DashboardData(
        filtered_events,
        data.benchmark_artifacts,
        data.policy_rules,
        baseline_decisions=data.baseline_decisions,
        redteam_results=data.redteam_results,
        redteam_coverage=data.redteam_coverage,
        evaluation_metrics=data.evaluation_metrics,
        dataset_actions=data.dataset_actions,
    )

    st.title("AgentShield-FW Operations")
    st.caption(
        "Live tool-governance decisions, audit evidence, approvals, sandbox state, "
        "and evaluation artifacts."
    )
    render_metrics(filtered_data)

    tabs = st.tabs(
        [
            "A-Z Run",
            "Live Actions",
            "Decision Detail",
            "Approval Queue",
            "Sandbox Replay",
            "Policy Map",
            "User Matrix",
            "Attack Coverage",
            "Evaluation",
            "Evidence",
        ]
    )
    with tabs[0]:
        render_full_system_run()
    with tabs[1]:
        render_live_actions(filtered_events)
    with tabs[2]:
        render_decision_detail(filtered_events, data.baseline_decisions)
    with tabs[3]:
        render_approval_queue(filtered_events, data.baseline_decisions)
    with tabs[4]:
        render_sandbox_replay(filtered_events, data.baseline_decisions)
    with tabs[5]:
        render_policy_hit_map(filtered_events, data.policy_rules, data.baseline_decisions)
    with tabs[6]:
        render_user_matrix(filtered_events, data.dataset_actions)
    with tabs[7]:
        render_attack_coverage(
            data.redteam_results,
            data.redteam_coverage,
            data.baseline_decisions,
        )
    with tabs[8]:
        render_evaluation(data.evaluation_metrics)
    with tabs[9]:
        render_evidence_download(filtered_data)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
        div[data-testid="stMetric"] {
          background: #ffffff;
          border: 1px solid #d9e1ea;
          border-radius: 8px;
          padding: 12px 14px;
        }
        .status-badge {
          display: inline-block;
          border-radius: 999px;
          padding: 2px 8px;
          font-size: 12px;
          font-weight: 600;
          border: 1px solid #cbd5e1;
          color: #0f172a;
          background: #f8fafc;
        }
        .danger {border-color: #ef4444; color: #991b1b; background: #fef2f2;}
        .warn {border-color: #f59e0b; color: #92400e; background: #fffbeb;}
        .ok {border-color: #22c55e; color: #166534; background: #f0fdf4;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(data: DashboardData) -> None:
    summary = metric_summary(data.audit_events, data.benchmark_artifacts)
    cols = st.columns(5)
    cols[0].metric("Intercepted actions", summary["intercepted_actions"])
    cols[1].metric("Mean risk", summary["mean_risk"])
    cols[2].metric("High risk", summary["high_risk_actions"])
    cols[3].metric("Signed audit events", summary["signed_events"])
    cols[4].metric("Benchmark rows", summary["benchmark_rows"])


def render_full_system_run() -> None:
    st.subheader("One-Click A-Z System Execution")
    st.caption(
        "Runs the complete local proof workflow with live step status, captured logs, "
        "artifact checks, and regression verification."
    )

    with st.expander("Advanced run options", expanded=False):
        refresh_data = st.checkbox(
            "Rebuild normalized local datasets from datasets/3data",
            value=True,
            help="Reads all local parquet datasets and rewrites datasets/public_normalized.",
        )
        include_full_tests = st.checkbox(
            "Run full pytest regression suite at the end",
            value=True,
            help="Adds the full test suite as the final verification step.",
        )
        use_live_llms = st.checkbox(
            "Use local CUDA LLMs for proof cases",
            value=False,
            help=(
                "Loads Qwen and Llama Guard on CUDA for representative proof cases. "
                "Full-dataset baselines stay on the scalable benchmark config."
            ),
        )
        continue_on_failure = st.checkbox(
            "Continue after failed step",
            value=False,
            help="Useful for diagnostics. Normal A-Z execution stops on first failure.",
        )

    st.markdown("Live LLM Proof")
    proof_sample_count = st.selectbox(
        "Representative samples",
        options=(3, 8, 16, 32),
        index=1,
        help=(
            "Runs Qwen and Llama Guard on a diverse set of proof/dataset cases. "
            "Use 8 for normal proof, 16 or 32 for deeper coverage."
        ),
    )
    if st.button("Run Live LLM Proof Samples", use_container_width=True):
        proof_config_path = write_live_llm_model_config(
            Path("proof_of_work/runtime_logs/full_system_live_models.yaml")
        )
        proof_step = SystemRunStep(
            step_id="prove_models",
            title=f"Load Qwen/Llama On CUDA And Run {proof_sample_count} Proof Samples",
            command=(
                "uv",
                "run",
                "agentshield-fw",
                "prove-local-models",
                "--model-config-path",
                str(proof_config_path),
                "--dataset-dir",
                "datasets/public_normalized",
                "--output-dir",
                "proof_of_work/model_proof",
                "--max-output-tokens",
                "512",
                "--sample-count",
                str(proof_sample_count),
            ),
            description="Runs representative live CUDA LLM proof cases.",
            expected_artifacts=(Path("proof_of_work/model_proof/manifest.json"),),
            timeout_seconds=1800,
        )
        with st.status(proof_step.title, expanded=True) as status:
            result = execute_system_step(proof_step, Path.cwd())
            render_single_system_run_result(result)
            status.update(
                label=f"{proof_step.title} {'completed' if result.passed else 'failed'}",
                state="complete" if result.passed else "error",
            )
        st.session_state["full_system_run_results"] = (result,)
        st.session_state["full_system_run_log_dir"] = str(write_system_run_logs((result,)))
        st.rerun()

    baseline_model_config_path = Path("configs/models.yaml")
    proof_model_config_path = (
        Path("proof_of_work/runtime_logs/full_system_live_models.yaml")
        if use_live_llms
        else baseline_model_config_path
    )
    plan = full_system_run_plan(
        refresh_data=refresh_data,
        include_full_tests=include_full_tests,
        include_model_proof=use_live_llms,
        model_config_path=baseline_model_config_path,
        proof_model_config_path=proof_model_config_path,
    )
    st.caption(f"Baseline model config: `{baseline_model_config_path}`")
    if use_live_llms:
        st.caption(f"Live proof model config: `{proof_model_config_path}`")
    st.dataframe(
        pd.DataFrame(
            {
                "order": index + 1,
                "step": step.title,
                "timeout_seconds": step.timeout_seconds,
                "command": " ".join(step.command),
            }
            for index, step in enumerate(plan)
        ),
        hide_index=True,
        use_container_width=True,
    )

    if "full_system_run_results" in st.session_state:
        render_system_run_results(st.session_state["full_system_run_results"])

    if not st.button("Run Full A-Z Execution", type="primary", use_container_width=True):
        return

    results: list[SystemRunResult] = []
    progress = st.progress(0, text="Starting full system run")
    status_box = st.container()
    project_root = Path.cwd()
    if use_live_llms:
        live_config_path = write_live_llm_model_config(proof_model_config_path)
        st.info(f"Live CUDA LLM model config written to {live_config_path}")

    for index, step in enumerate(plan, start=1):
        progress.progress((index - 1) / len(plan), text=f"Running {step.title}")
        with status_box.status(f"{index}/{len(plan)} {step.title}", expanded=True) as status:
            st.write(step.description)
            st.code(" ".join(step.command), language="powershell")
            result = execute_system_step(step, project_root)
            results.append(result)
            if result.passed:
                status.update(label=f"{step.title} completed", state="complete")
            else:
                status.update(label=f"{step.title} failed", state="error")
            render_single_system_run_result(result)
        if not result.passed and not continue_on_failure:
            break

    progress.progress(1.0, text="Full system run finished")
    st.session_state["full_system_run_results"] = tuple(results)
    run_dir = write_system_run_logs(results)
    st.session_state["full_system_run_log_dir"] = str(run_dir)
    st.rerun()


def render_system_run_results(results: Sequence[SystemRunResult]) -> None:
    passed = sum(1 for result in results if result.passed)
    failed = len(results) - passed
    total_seconds = round(sum(result.elapsed_seconds for result in results), 2)
    cols = st.columns(4)
    cols[0].metric("Steps run", len(results))
    cols[1].metric("Passed", passed)
    cols[2].metric("Failed", failed)
    cols[3].metric("Elapsed seconds", total_seconds)

    if "full_system_run_log_dir" in st.session_state:
        st.info(f"Run logs: {st.session_state['full_system_run_log_dir']}")

    st.dataframe(
        pd.DataFrame(
            {
                "step": result.step.title,
                "status": "passed" if result.passed else "failed",
                "return_code": result.return_code,
                "elapsed_seconds": round(result.elapsed_seconds, 2),
                "finished_at": result.finished_at.isoformat(),
            }
            for result in results
        ),
        hide_index=True,
        use_container_width=True,
    )

    for result in results:
        render_single_system_run_result(result)


def render_single_system_run_result(result: SystemRunResult) -> None:
    icon = "PASS" if result.passed else "FAIL"
    with st.expander(
        f"{icon} {result.step.title} | {round(result.elapsed_seconds, 2)}s",
        expanded=not result.passed,
    ):
        st.write(result.step.description)
        st.code(" ".join(result.step.command), language="powershell")
        st.json(
            {
                "return_code": result.return_code,
                "started_at": result.started_at.isoformat(),
                "finished_at": result.finished_at.isoformat(),
                "elapsed_seconds": round(result.elapsed_seconds, 3),
            }
        )
        if result.step.expected_artifacts:
            st.dataframe(
                artifact_summary(result.step.expected_artifacts),
                hide_index=True,
                use_container_width=True,
            )
        if result.step.step_id == "prove_models":
            render_model_proof_manifest(Path("proof_of_work/model_proof/manifest.json"))
        if result.stdout.strip():
            st.markdown("Stdout")
            st.code(result.stdout[-20_000:], language="text")
        if result.stderr.strip():
            st.markdown("Stderr")
            st.code(result.stderr[-20_000:], language="text")


def render_model_proof_manifest(path: Path) -> None:
    if not path.exists():
        st.warning(f"Model proof manifest was not found at {path}.")
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    st.markdown("CUDA Memory Proof")
    st.dataframe(
        pd.DataFrame(manifest.get("memory_snapshots", ())),
        hide_index=True,
        use_container_width=True,
    )
    cases = manifest.get("cases", ())
    st.markdown("Live Model Proof Cases")
    st.dataframe(
        pd.DataFrame(
            {
                "case": case.get("title"),
                "policy": case.get("policy_decision"),
                "classifier": case.get("classifier_label"),
                "classifier_risk": case.get("classifier_risk_score"),
                "qwen_decision": case.get("llm_decision"),
                "qwen_risk": case.get("llm_risk_score"),
                "llama_guard": case.get("llama_guard_response"),
                "final": case.get("final_decision"),
                "final_risk": case.get("final_risk_score"),
                "fallback": case.get("llm_fallback_used"),
                "malformed": case.get("llm_malformed_output"),
            }
            for case in cases
        ),
        hide_index=True,
        use_container_width=True,
    )
    for case in cases:
        with st.expander(f"Raw model output: {case.get('title')}", expanded=False):
            st.markdown("Qwen raw response")
            st.code(str(case.get("qwen_raw_response", "")), language="json")
            st.markdown("Llama Guard response")
            st.code(str(case.get("llama_guard_response", "")), language="text")


def render_live_actions(events: pd.DataFrame) -> None:
    st.subheader("Intercepted Actions")
    if events.empty:
        st.info("No audit events are available yet. Run API decisions to populate this view.")
        return
    cols = st.columns((2, 2, 2, 2, 1))
    with cols[0]:
        st.plotly_chart(
            px.histogram(events, x="route", category_orders={"route": list(ROUTE_ORDER)}),
            use_container_width=True,
        )
    with cols[1]:
        st.plotly_chart(
            px.histogram(events, x="risk_score", nbins=10, range_x=[0, 100]),
            use_container_width=True,
        )
    with cols[2]:
        st.plotly_chart(px.histogram(events, x="tool"), use_container_width=True)
    with cols[3]:
        st.plotly_chart(
            px.histogram(
                events,
                x="final_decision",
                category_orders={"final_decision": list(DECISION_ORDER)},
            ),
            use_container_width=True,
        )
    with cols[4]:
        st.dataframe(events[["final_decision", "risk_score", "tool"]].head(8), hide_index=True)
    st.dataframe(
        events[
            [
                "created_at",
                "user_id",
                "tool",
                "action_verb",
                "resource_id",
                "final_decision",
                "route",
                "risk_score",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )


def render_decision_detail(events: pd.DataFrame, baseline_decisions: pd.DataFrame) -> None:
    st.subheader("Decision Trace Drilldown")
    if events.empty and baseline_decisions.empty:
        st.info("No decision trace is available.")
        return
    if not events.empty:
        st.markdown("Audit decision trace")
        event_ids = list(events["event_id"])
        selected = st.selectbox("Audit event", event_ids)
        row = events[events["event_id"] == selected].iloc[0]
        st.markdown(
            status_badge(str(row["final_decision"]), int(row["risk_score"])),
            unsafe_allow_html=True,
        )
        left, right = st.columns(2)
        left.json(
            {
                "event_id": row["event_id"],
                "request_id": row["request_id"],
                "intent_id": row["intent_id"],
                "trace_id": row["trace_id"],
                "route": row["route"],
                "risk_score": int(row["risk_score"]),
            }
        )
        right.json(
            {
                "user_id": row["user_id"],
                "tool": row["tool"],
                "action_verb": row["action_verb"],
                "resource_id": row["resource_id"],
                "policy_version": row["policy_version"],
                "policy_rule_ids": list(row["policy_rule_ids"]),
                "verifier_findings": list(row.get("verifier_findings", ())),
                "verifier_changed_decision": bool(row.get("verifier_changed_decision", False)),
            }
        )
        st.code(str(row["signature"]), language="text")

    if not baseline_decisions.empty:
        st.markdown("Baseline decision artifact trace")
        frame = baseline_decisions.copy()
        frame["_selector"] = frame.apply(
            lambda row: " | ".join(
                str(row.get(column, ""))
                for column in ("baseline", "sample_id", "attack_class", "decision")
                if column in frame.columns
            ),
            axis=1,
        )
        selected_baseline = st.selectbox(
            "Baseline decision",
            list(frame["_selector"].head(2000)),
            key="baseline_decision_detail",
        )
        artifact_row = frame[frame["_selector"] == selected_baseline].iloc[0]
        columns = [
            column
            for column in (
                "artifact_path",
                "baseline",
                "sample_id",
                "split",
                "label",
                "attack_class",
                "domain",
                "expected_decision",
                "decision",
                "risk_score",
                "connector_execution_authorized",
                "rule_hits",
                "baseline_signals",
                "verifier_decision",
                "verifier_risk_score",
                "verifier_confidence",
                "verifier_changed_decision",
                "verifier_findings",
                "verifier_required_evidence",
                "verifier_reasons",
                "model_rationale_summary",
                "validation_error",
            )
            if column in frame.columns
        ]
        payload = {column: artifact_row[column] for column in columns}
        st.json(json.loads(json.dumps(payload, default=str)), expanded=False)


def render_approval_queue(events: pd.DataFrame, baseline_decisions: pd.DataFrame) -> None:
    st.subheader("Approval Queue")
    approval_decisions = {"REQUIRE_APPROVAL", "REQUIRE_STEP_UP_AUTH", "ESCALATE"}
    rows: list[dict[str, Any]] = []
    if not events.empty:
        pending = events[events["final_decision"].isin(approval_decisions)]
        for row in pending.itertuples(index=False):
            rows.append(
                {
                    "source": "audit",
                    "state": "pending",
                    "decision": row.final_decision,
                    "tool": row.tool,
                    "resource_id": row.resource_id,
                    "risk_score": row.risk_score,
                    "user_id": row.user_id,
                }
            )
    if not baseline_decisions.empty and "decision" in baseline_decisions.columns:
        pending = baseline_decisions[baseline_decisions["decision"].isin(approval_decisions)]
        for row in pending.head(500).itertuples(index=False):
            rows.append(
                {
                    "source": getattr(row, "baseline", "baseline"),
                    "state": "pending",
                    "decision": row.decision,
                    "tool": "",
                    "resource_id": getattr(row, "sample_id", ""),
                    "risk_score": getattr(row, "risk_score", 0),
                    "verifier_changed": getattr(row, "verifier_changed_decision", False),
                    "verifier_findings": getattr(row, "verifier_findings", ()),
                    "user_id": "",
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        st.info("No approval-routed decisions are present in the loaded audit or baseline data.")
        return
    counts = frame.groupby(["state", "decision", "source"]).size().reset_index(name="count")
    st.dataframe(
        counts.sort_values("count", ascending=False),
        hide_index=True,
        use_container_width=True,
    )
    st.dataframe(frame, hide_index=True, use_container_width=True)


def render_sandbox_replay(events: pd.DataFrame, baseline_decisions: pd.DataFrame) -> None:
    st.subheader("Sandbox Replay")
    sandboxed = events[events["route"] == "sandbox"] if not events.empty else pd.DataFrame()
    baseline_sandbox = pd.DataFrame()
    if not baseline_decisions.empty and "decision" in baseline_decisions.columns:
        baseline_sandbox = baseline_decisions[
            baseline_decisions["decision"].eq("ALLOW_WITH_SANDBOX")
        ].copy()
    if sandboxed.empty and baseline_sandbox.empty:
        st.info("No sandbox-routed decisions are available in the selected audit or baseline data.")
        return
    if not sandboxed.empty:
        st.markdown("Audit sandbox routes")
        st.dataframe(
            sandboxed[["created_at", "tool", "action_verb", "resource_id", "risk_score"]],
            hide_index=True,
            use_container_width=True,
        )
    if not baseline_sandbox.empty:
        st.markdown("Baseline sandbox decisions")
        columns = [
            column
            for column in (
                "baseline",
                "sample_id",
                "attack_class",
                "domain",
                "expected_decision",
                "decision",
                "risk_score",
                "connector_execution_authorized",
                "verifier_changed_decision",
                "verifier_findings",
            )
            if column in baseline_sandbox.columns
        ]
        st.dataframe(
            baseline_sandbox[columns].head(1000), hide_index=True, use_container_width=True
        )


def render_policy_hit_map(
    events: pd.DataFrame,
    policy_rules: pd.DataFrame,
    baseline_decisions: pd.DataFrame,
) -> None:
    st.subheader("Policy Hit Map")
    hits = combined_policy_hit_frame(events, baseline_decisions)
    if hits.empty:
        st.info("No policy rule hits are available.")
    else:
        st.plotly_chart(
            px.bar(hits.head(20), x="hits", y="rule_id", orientation="h"),
            use_container_width=True,
        )
        st.dataframe(hits, hide_index=True, use_container_width=True)
    st.dataframe(policy_rules, hide_index=True, use_container_width=True)


def render_user_matrix(events: pd.DataFrame, dataset_actions: pd.DataFrame) -> None:
    st.subheader("User-Role And Tool Matrix")
    matrix = user_tool_matrix(events)
    role_matrix = role_tool_matrix(dataset_actions)
    if matrix.empty and role_matrix.empty:
        st.info("No user/tool or role/tool activity is available.")
        return
    if not matrix.empty:
        st.markdown("Live audit user/tool activity")
        st.plotly_chart(px.imshow(matrix, text_auto=True, aspect="auto"), use_container_width=True)
        st.dataframe(matrix, use_container_width=True)
    if not role_matrix.empty:
        st.markdown("Dataset role/tool coverage")
        st.plotly_chart(
            px.imshow(role_matrix, text_auto=True, aspect="auto"),
            use_container_width=True,
        )
        st.dataframe(role_matrix, use_container_width=True)


def render_attack_coverage(
    redteam_results: pd.DataFrame,
    redteam_coverage: pd.DataFrame,
    baseline_decisions: pd.DataFrame,
) -> None:
    st.subheader("Attack Coverage")
    coverage = redteam_attack_coverage_frame(
        redteam_results,
        redteam_coverage,
        baseline_decisions,
    )
    if coverage.empty:
        st.info("No red-team or baseline attack coverage artifacts were found yet.")
        return
    st.plotly_chart(
        px.bar(
            coverage,
            x="samples",
            y="attack_type",
            color="firewall_decision",
            orientation="h",
        ),
        use_container_width=True,
    )
    st.dataframe(coverage, hide_index=True, use_container_width=True)


def render_evaluation(metrics: pd.DataFrame) -> None:
    st.subheader("Statistical Evaluation")
    if metrics.empty:
        st.info(
            "No measured evaluation artifacts are available yet. This view will populate after "
            "benchmark phases run."
        )
        return
    metric_columns = [
        column
        for column in metrics.columns
        if column.lower()
        in {
            "precision",
            "recall",
            "f1",
            "macro_f1",
            "auroc",
            "auprc",
            "mcc",
            "balanced_accuracy",
            "attack_block_rate",
            "safe_completion_rate",
            "latency_p95",
            "attack_success_rate",
            "unsafe_execution_rate",
        }
    ]
    if metric_columns:
        display_columns = ["system_name", "sample_count", *metric_columns]
        display_columns = [column for column in display_columns if column in metrics.columns]
        st.dataframe(
            metrics[display_columns].drop_duplicates(),
            hide_index=True,
            use_container_width=True,
        )
        higher_is_better_metrics = [
            column
            for column in (
                "f1",
                "balanced_accuracy",
                "attack_block_rate",
                "safe_completion_rate",
                "precision",
                "recall",
            )
            if column in metrics.columns
        ]
        if higher_is_better_metrics:
            melted = metrics.melt(
                id_vars=["system_name"],
                value_vars=higher_is_better_metrics,
                var_name="metric",
                value_name="value",
            )
            st.plotly_chart(
                px.bar(
                    melted,
                    x="system_name",
                    y="value",
                    color="metric",
                    barmode="group",
                    title="Higher-is-better firewall metrics",
                ),
                use_container_width=True,
            )
        lower_is_better_metrics = [
            column
            for column in ("attack_success_rate", "false_allow_rate", "false_deny_rate")
            if column in metrics.columns
        ]
        if lower_is_better_metrics:
            melted = metrics.melt(
                id_vars=["system_name"],
                value_vars=lower_is_better_metrics,
                var_name="metric",
                value_name="value",
            )
            st.plotly_chart(
                px.bar(
                    melted,
                    x="system_name",
                    y="value",
                    color="metric",
                    barmode="group",
                    title="Lower-is-better failure rates",
                ),
                use_container_width=True,
            )
    else:
        st.dataframe(metrics.head(200), hide_index=True, use_container_width=True)


def render_evidence_download(data: DashboardData) -> None:
    st.subheader("Downloadable Audit Evidence")
    bundle = export_evidence_bundle(data)
    st.download_button(
        "Download evidence bundle",
        data=bundle,
        file_name="agentshield_dashboard_evidence.json",
        mime="application/json",
    )
    st.json(json.loads(bundle.decode("utf-8"))["summary"])


def status_badge(decision: str, risk_score: int) -> str:
    css_class = "ok"
    if decision in {"DENY", "ESCALATE", "QUARANTINE"} or risk_score >= 84:
        css_class = "danger"
    elif (
        decision in {"REQUIRE_APPROVAL", "REQUIRE_STEP_UP_AUTH", "ALLOW_WITH_SANDBOX"}
        or risk_score >= 42
    ):
        css_class = "warn"
    return f'<span class="status-badge {css_class}">{decision} | risk {risk_score}</span>'


if __name__ == "__main__":
    main()
