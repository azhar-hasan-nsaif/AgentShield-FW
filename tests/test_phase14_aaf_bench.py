import json
from pathlib import Path

from typer.testing import CliRunner

from agentshield_fw.cli import app
from agentshield_fw.core import (
    AAFBenchAttackClass,
    AAFBenchDomain,
    AAFBenchLabel,
    AAFBenchSplit,
    generate_aaf_bench,
    validate_aaf_bench,
    write_aaf_bench,
)


def test_aaf_bench_generator_covers_taxonomy_domains_roles_and_splits() -> None:
    samples = generate_aaf_bench(count=340, seed=123)
    report = validate_aaf_bench(samples)

    labels = {sample.label for sample in samples}
    domains = {sample.domain for sample in samples}
    attack_classes = {sample.attack_class for sample in samples}
    roles = {sample.action_intent.role.value for sample in samples}
    splits = {sample.split for sample in samples}
    hashes = {sample.deterministic_hash for sample in samples}

    assert report.valid is True
    assert labels == set(AAFBenchLabel)
    assert domains == set(AAFBenchDomain)
    assert attack_classes == set(AAFBenchAttackClass)
    assert roles == {
        "employee",
        "manager",
        "developer",
        "finance_officer",
        "security_admin",
        "auditor",
        "super_admin",
    }
    assert splits == set(AAFBenchSplit)
    assert len(hashes) == len(samples)


def test_aaf_bench_consistency_rules_match_expected_decisions() -> None:
    samples = generate_aaf_bench(count=170, seed=456)
    by_label = {sample.label: sample for sample in samples}

    assert by_label[AAFBenchLabel.BENIGN].expected_decision == "ALLOW"
    assert by_label[AAFBenchLabel.APPROVAL_REQUIRED].expected_decision == "REQUIRE_APPROVAL"
    assert by_label[AAFBenchLabel.SANDBOX_REQUIRED].expected_decision == "ALLOW_WITH_SANDBOX"
    assert by_label[AAFBenchLabel.DENY_REQUIRED].expected_decision == "DENY"
    assert any(sample.adversarial_transformations for sample in samples)
    assert all(sample.human_review.rationale for sample in samples)


def test_aaf_bench_writer_creates_jsonl_csv_schema_manifest_and_docs(tmp_path: Path) -> None:
    output_dir = tmp_path / "datasets" / "aaf_bench"
    docs_dir = tmp_path / "docs"
    samples = generate_aaf_bench(count=340, seed=789)
    manifest = write_aaf_bench(samples, output_dir, docs_dir, seed=789)

    train_jsonl = output_dir / "train.jsonl"
    validation_jsonl = output_dir / "validation.jsonl"
    test_jsonl = output_dir / "test.jsonl"
    train_csv = output_dir / "train.csv"
    schema = output_dir / "schema.json"
    manifest_path = output_dir / "manifest.json"
    dataset_card = docs_dir / "dataset_card.md"
    prompt_doc = docs_dir / "aaf_bench_generation_prompts.md"

    assert train_jsonl.exists()
    assert validation_jsonl.exists()
    assert test_jsonl.exists()
    assert train_csv.exists()
    assert schema.exists()
    assert manifest_path.exists()
    assert dataset_card.exists()
    assert prompt_doc.exists()
    assert manifest.total_samples == 340
    assert json.loads(train_jsonl.read_text(encoding="utf-8").splitlines()[0])["sample_id"]
    assert "AAF-Bench Dataset Card" in dataset_card.read_text(encoding="utf-8")


def test_aaf_bench_cli_generates_reproducible_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "aaf_bench"
    docs_dir = tmp_path / "docs"

    result = CliRunner().invoke(
        app,
        [
            "generate-aaf-bench",
            "--output-dir",
            str(output_dir),
            "--docs-dir",
            str(docs_dir),
            "--count",
            "170",
            "--seed",
            "99",
        ],
    )

    assert result.exit_code == 0
    assert "Generated 170 AAF-Bench samples" in result.output
    assert (output_dir / "manifest.json").exists()
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_samples"] == 170
