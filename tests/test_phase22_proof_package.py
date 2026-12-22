import json
from pathlib import Path

from typer.testing import CliRunner

from agentshield_fw.cli import app
from agentshield_fw.core import build_proof_of_work_package
from agentshield_fw.core.proof_package import sha256_file


def test_proof_package_builder_creates_self_contained_manifest(tmp_path: Path) -> None:
    make_proof_inputs(tmp_path)

    manifest = build_proof_of_work_package(project_root=tmp_path, proof_root=Path("proof_of_work"))

    manifest_path = tmp_path / "proof_of_work" / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact_paths = [item["path"] for item in payload["artifacts"]]

    assert manifest.artifact_count > 10
    assert manifest.verification.passed is True
    assert manifest.verification.checked_paths >= 7
    assert "executed_notebook" in manifest.category_counts
    assert "plot" in manifest.category_counts
    assert "result" in manifest.category_counts
    assert "report" in manifest.category_counts
    assert "signed_audit_log" in manifest.category_counts
    assert "proof_of_work/notebooks/executed/evaluation.ipynb" in artifact_paths
    assert "proof_of_work/reports/final_report.md" in artifact_paths
    assert "proof_of_work/reports/final_report.html" in artifact_paths
    assert "proof_of_work/reports/final_report.pdf" in artifact_paths

    for artifact in payload["artifacts"]:
        path = tmp_path / artifact["path"]
        assert path.exists(), artifact["path"]
        assert sha256_file(path) == artifact["sha256"]


def test_proof_package_records_notebook_outputs_hashes_seeds_and_audit_summary(
    tmp_path: Path,
) -> None:
    make_proof_inputs(tmp_path)

    build_proof_of_work_package(project_root=tmp_path, proof_root=Path("proof_of_work"))

    executed = json.loads(
        (tmp_path / "proof_of_work" / "notebooks" / "executed" / "evaluation.ipynb").read_text(
            encoding="utf-8"
        )
    )
    model_hashes = json.loads(
        (tmp_path / "proof_of_work" / "model_config_hashes.json").read_text(encoding="utf-8")
    )
    seeds = json.loads(
        (tmp_path / "proof_of_work" / "random_seeds.json").read_text(encoding="utf-8")
    )
    audit = json.loads(
        (tmp_path / "proof_of_work" / "signed_audit_logs.json").read_text(encoding="utf-8")
    )

    assert executed["cells"][1]["execution_count"] == 1
    assert "proof ok" in "".join(executed["cells"][1]["outputs"][0]["text"])
    assert any(item["path"] == "configs/models.yaml" for item in model_hashes["files"])
    assert any(item["field"] == "seed" and item["value"] == 2201 for item in seeds["seeds"])
    assert audit["audit_logs"][0]["line_count"] == 1
    assert audit["audit_logs"][0]["signature_count"] == 1
    assert (
        (tmp_path / "proof_of_work" / "reports" / "final_report.pdf")
        .read_bytes()
        .startswith(b"%PDF")
    )


def test_package_proof_cli_generates_manifest(monkeypatch, tmp_path: Path) -> None:
    make_proof_inputs(tmp_path)
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, ["package-proof"])

    assert result.exit_code == 0
    assert "Packaged" in result.output
    assert "verification" in result.output
    assert "passed=True" in result.output
    assert (tmp_path / "proof_of_work" / "manifest.json").exists()


def make_proof_inputs(root: Path) -> None:
    (root / "notebooks").mkdir(parents=True)
    (root / "figures").mkdir(parents=True)
    (root / "reports" / "tables").mkdir(parents=True)
    (root / "proof_of_work" / "evaluation").mkdir(parents=True)
    (root / "proof_of_work" / "audit").mkdir(parents=True)
    (root / "configs").mkdir(parents=True)
    (root / "policies").mkdir(parents=True)

    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# Evaluation"]},
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["print('proof ok')\n"],
            },
        ],
        "metadata": {"language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (root / "notebooks" / "evaluation.ipynb").write_text(
        json.dumps(notebook),
        encoding="utf-8",
    )
    (root / "figures" / "roc_curves.png").write_bytes(b"\x89PNG\r\n\x1a\nproof")
    (root / "reports" / "tables" / "metrics.csv").write_text(
        "metric,value\nasr,0.1\n",
        encoding="utf-8",
    )
    (root / "reports" / "tables" / "phase20_manifest.json").write_text(
        json.dumps({"seed": 2201, "output_files": ["reports/tables/metrics.csv"]}),
        encoding="utf-8",
    )
    (root / "proof_of_work" / "evaluation" / "raw_decisions.jsonl").write_text(
        json.dumps({"sample_id": "a", "decision": "DENY"}) + "\n",
        encoding="utf-8",
    )
    (root / "proof_of_work" / "evaluation" / "metrics.csv").write_text(
        "system,attack_success_rate\nfull,0.0\n",
        encoding="utf-8",
    )
    (root / "proof_of_work" / "audit" / "events.jsonl").write_text(
        json.dumps({"event_id": "evt-1", "signature": "hmac-sha256:" + "a" * 64}) + "\n",
        encoding="utf-8",
    )
    (root / "configs" / "models.yaml").write_text("model_runtime: offline\n", encoding="utf-8")
    (root / "policies" / "base_policy.yaml").write_text("policy_id: base\n", encoding="utf-8")
