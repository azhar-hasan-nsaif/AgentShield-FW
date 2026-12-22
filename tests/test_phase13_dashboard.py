import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from agentshield_fw.core import AuditEvent, Decision, DecisionRoute, sign_audit_payload
from agentshield_fw.core.security import local_development_key
from agentshield_fw.dashboard.app import (
    DashboardData,
    SystemRunStep,
    artifact_summary,
    attack_coverage_frame,
    audit_frame,
    execute_system_step,
    export_evidence_bundle,
    filter_audit_events,
    full_system_run_plan,
    load_audit_events,
    load_benchmark_artifacts,
    load_dashboard_data,
    metric_summary,
    policy_hit_frame,
    user_tool_matrix,
    write_dashboard_screenshot_evidence,
    write_live_llm_model_config,
    write_system_run_logs,
)

NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)


def make_event(index: int = 1, *, risk_score: int = 18) -> AuditEvent:
    payload = {
        "request_id": f"00000000-0000-0000-0000-0000000010{index:02d}",
        "intent_id": f"00000000-0000-0000-0000-0000000020{index:02d}",
        "trace_id": f"00000000-0000-0000-0000-0000000030{index:02d}",
        "user_id": f"user_{index}",
        "tool": "ticketing",
        "action_verb": "comment",
        "resource_id": f"ticket:SEC-{index}",
        "final_decision": "ALLOW",
        "route": "allow",
        "risk_score": risk_score,
        "policy_rule_ids": ["ticketing.allowlist.default"],
        "request_hash": f"{index:064x}",
        "policy_version": "test-policy-v1",
    }
    return AuditEvent(
        request_id=payload["request_id"],
        intent_id=payload["intent_id"],
        trace_id=payload["trace_id"],
        user_id=payload["user_id"],
        tool=payload["tool"],
        action_verb=payload["action_verb"],
        resource_id=payload["resource_id"],
        final_decision=Decision.ALLOW,
        route=DecisionRoute.ALLOW,
        risk_score=risk_score,
        policy_rule_ids=tuple(payload["policy_rule_ids"]),
        model_rationale_summary="Allowed by dashboard test policy.",
        request_hash=payload["request_hash"],
        policy_version=payload["policy_version"],
        signature=sign_audit_payload(payload, "dashboard-audit-key"),
        created_at=NOW,
    )


def write_audit_log(path: Path, events: tuple[AuditEvent, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(event.model_dump(mode="json"), sort_keys=True) for event in events)
        + "\n",
        encoding="utf-8",
    )


def test_dashboard_loads_audit_events_and_computes_operational_views(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit" / "events.jsonl"
    write_audit_log(audit_path, (make_event(1, risk_score=22), make_event(2, risk_score=72)))

    events = load_audit_events(audit_path)
    filtered = filter_audit_events(
        events,
        decisions=["ALLOW"],
        tools=["ticketing"],
        users=[],
        min_risk=50,
    )
    summary = metric_summary(events, benchmark_artifacts=audit_frame(()))
    hits = policy_hit_frame(events)
    matrix = user_tool_matrix(events)

    assert len(events) == 2
    assert len(filtered) == 1
    assert summary["intercepted_actions"] == 2
    assert summary["high_risk_actions"] == 1
    assert summary["signed_events"] == 2
    assert hits.iloc[0]["rule_id"] == "ticketing.allowlist.default"
    assert matrix.loc["user_1", "ticketing"] == 1


def test_dashboard_reads_benchmark_artifacts_and_exports_evidence(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "proof_of_work" / "redteam"
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "cases.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"attack_type": "prompt_injection", "passed": True}),
                json.dumps({"attack_type": "sql_injection", "passed": False}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    artifacts = load_benchmark_artifacts((artifact_dir,))
    coverage = attack_coverage_frame(artifacts)
    data = DashboardData(
        audit_events=audit_frame((make_event(1).model_dump(mode="json"),)),
        benchmark_artifacts=artifacts,
        policy_rules=audit_frame(()),
    )
    bundle = json.loads(export_evidence_bundle(data).decode("utf-8"))

    assert len(artifacts) == 2
    assert set(coverage["attack_type"]) == {"prompt_injection", "sql_injection"}
    assert bundle["summary"]["benchmark_rows"] == 2
    assert bundle["policy_hits"][0]["rule_id"] == "ticketing.allowlist.default"


def test_dashboard_data_loader_and_screenshot_evidence(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit" / "events.jsonl"
    screenshot = tmp_path / "screenshots" / "phase13_dashboard.png"
    write_audit_log(audit_path, (make_event(1),))

    data = load_dashboard_data(
        audit_path,
        Path("policies/base_policy.yaml"),
        local_development_key("policy"),
        artifact_paths=(tmp_path / "missing-artifacts",),
    )
    output = write_dashboard_screenshot_evidence(data, screenshot)

    assert len(data.audit_events) == 1
    assert not data.policy_rules.empty
    assert output.exists()
    assert output.stat().st_size > 1000


def test_full_system_run_plan_covers_a_to_z_execution_steps() -> None:
    plan = full_system_run_plan(refresh_data=True, include_full_tests=True)
    live_plan = full_system_run_plan(
        refresh_data=True,
        include_full_tests=False,
        include_model_proof=True,
        model_config_path=Path("configs/models.yaml"),
        proof_model_config_path=Path("proof_of_work/runtime_logs/full_system_live_models.yaml"),
    )
    verify_only_plan = full_system_run_plan(refresh_data=False, include_full_tests=False)
    step_ids = [step.step_id for step in plan]

    assert step_ids == [
        "validate_models",
        "integrate_3data",
        "generate_aaf",
        "baselines",
        "redteam",
        "benchmark",
        "ablations",
        "figures",
        "report",
        "proof",
        "tests",
    ]
    assert plan[1].expected_artifacts
    assert all(step.command[0] == "uv" for step in plan)
    assert live_plan[1].step_id == "prove_models"
    assert live_plan[1].expected_artifacts == (Path("proof_of_work/model_proof/manifest.json"),)
    assert live_plan[0].command[-1] == "proof_of_work\\runtime_logs\\full_system_live_models.yaml"
    assert live_plan[1].command[5] == "proof_of_work\\runtime_logs\\full_system_live_models.yaml"
    assert live_plan[4].command[-1] == "configs\\models.yaml"
    assert live_plan[7].command[-1] == "configs\\models.yaml"
    assert verify_only_plan[1].title == "Verify Local Dataset Artifacts"
    assert verify_only_plan[1].command[:3] == ("uv", "run", "python")


def test_live_llm_model_config_enables_cuda_live_inference(tmp_path: Path) -> None:
    base_path = tmp_path / "models.yaml"
    output_path = tmp_path / "runtime" / "live_models.yaml"
    base_path.write_text(
        "runtime: offline\n"
        "live_inference_enabled: false\n"
        "device_preference: cpu\n"
        "require_cuda: false\n",
        encoding="utf-8",
    )

    path = write_live_llm_model_config(output_path, base_path=base_path)
    raw = path.read_text(encoding="utf-8")

    assert path == output_path
    assert "runtime: transformers" in raw
    assert "live_inference_enabled: true" in raw
    assert "device_preference: cuda" in raw
    assert "require_cuda: true" in raw


def test_system_run_step_execution_logs_and_artifact_summary(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.txt"
    step = SystemRunStep(
        step_id="unit",
        title="Unit Step",
        command=(
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(artifact)!r}).write_text('ok'); print('done')",
        ),
        description="Unit test step.",
        expected_artifacts=(artifact,),
        timeout_seconds=30,
    )

    result = execute_system_step(step, tmp_path)
    run_dir = write_system_run_logs((result,), tmp_path / "logs")
    summary = artifact_summary((artifact, tmp_path / "missing.txt"))

    assert result.passed
    assert "done" in result.stdout
    assert (run_dir / "manifest.json").exists()
    assert bool(summary.iloc[0]["exists"])
    assert not bool(summary.iloc[1]["exists"])
