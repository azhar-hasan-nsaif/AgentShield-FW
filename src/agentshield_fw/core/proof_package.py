from __future__ import annotations

import contextlib
import csv
import hashlib
import html
import io
import json
import os
import platform
import re
import shutil
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import Field

from agentshield_fw import __version__
from agentshield_fw.core.schemas import StrictSchema

PROOF_PACKAGE_VERSION = "phase22-proof-package-v1"
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
RESULT_EXTENSIONS = frozenset({".csv", ".json", ".jsonl"})
PLOT_EXTENSIONS = frozenset({".png", ".svg"})
REPORT_EXTENSIONS = frozenset({".md", ".html", ".pdf", ".txt"})


class ProofArtifact(StrictSchema):
    path: str
    category: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(min_length=64, max_length=64)
    source_path: str | None = None


class ProofVerification(StrictSchema):
    passed: bool
    checked_paths: int = Field(ge=0)
    missing_paths: tuple[str, ...] = Field(default_factory=tuple)
    report_paths: tuple[str, ...] = Field(default_factory=tuple)


class ProofPackageManifest(StrictSchema):
    version: str = PROOF_PACKAGE_VERSION
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    package_root: str
    artifact_count: int = Field(ge=0)
    category_counts: dict[str, int]
    total_size_bytes: int = Field(ge=0)
    artifacts: tuple[ProofArtifact, ...]
    manifest_path: str
    reproducibility_manifest_path: str
    run_metadata_path: str
    environment_export_path: str
    random_seeds_path: str
    model_config_hashes_path: str
    report_paths: tuple[str, ...]
    verification: ProofVerification


def build_proof_of_work_package(
    *,
    project_root: Path = Path(),
    proof_root: Path = Path("proof_of_work"),
    notebooks_dir: Path = Path("notebooks"),
    figures_dir: Path = Path("figures"),
    reports_dir: Path = Path("reports"),
    configs_dir: Path = Path("configs"),
    policies_dir: Path = Path("policies"),
) -> ProofPackageManifest:
    project_root = project_root.resolve()
    proof_root = _resolve_under(project_root, proof_root)
    proof_root.mkdir(parents=True, exist_ok=True)

    copied = [
        *copy_tree_files(_resolve_under(project_root, notebooks_dir), proof_root / "notebooks"),
        *copy_tree_files(_resolve_under(project_root, figures_dir), proof_root / "figures"),
        *copy_tree_files(
            _resolve_under(project_root, reports_dir),
            proof_root / "reports" / "source",
        ),
    ]
    executed_notebooks = execute_notebooks(
        _resolve_under(project_root, notebooks_dir),
        proof_root / "notebooks" / "executed",
    )
    model_hashes_path = write_model_config_hashes(
        project_root,
        proof_root / "model_config_hashes.json",
        (_resolve_under(project_root, configs_dir), _resolve_under(project_root, policies_dir)),
    )
    random_seeds_path = write_random_seeds(
        project_root,
        proof_root / "random_seeds.json",
        proof_root,
        reports_dir=_resolve_under(project_root, reports_dir),
    )
    run_metadata_path = write_run_metadata(project_root, proof_root / "run_metadata.json")
    environment_export_path = write_environment_export(
        project_root, proof_root / "environment_export.txt"
    )
    reproducibility_path = write_reproducibility_manifest(
        proof_root / "reproducibility_manifest.json",
        environment_export_path=environment_export_path,
        model_hashes_path=model_hashes_path,
        random_seeds_path=random_seeds_path,
    )
    audit_summary_path = write_signed_audit_summary(
        proof_root / "signed_audit_logs.json",
        proof_root,
    )
    report_paths = write_final_proof_reports(
        proof_root / "reports",
        proof_root=proof_root,
        package_files=(
            model_hashes_path,
            random_seeds_path,
            run_metadata_path,
            environment_export_path,
            reproducibility_path,
            audit_summary_path,
            *executed_notebooks,
            *copied,
        ),
    )
    manifest_path = proof_root / "manifest.json"
    artifacts = tuple(
        sorted(
            (
                artifact_for_path(path, project_root)
                for path in proof_root.rglob("*")
                if path.is_file() and path != manifest_path
            ),
            key=lambda item: item.path,
        )
    )
    category_counts = dict(Counter(artifact.category for artifact in artifacts))
    manifest = ProofPackageManifest(
        package_root=relative_path(proof_root, project_root),
        artifact_count=len(artifacts),
        category_counts=category_counts,
        total_size_bytes=sum(artifact.size_bytes for artifact in artifacts),
        artifacts=artifacts,
        manifest_path=relative_path(manifest_path, project_root),
        reproducibility_manifest_path=relative_path(reproducibility_path, project_root),
        run_metadata_path=relative_path(run_metadata_path, project_root),
        environment_export_path=relative_path(environment_export_path, project_root),
        random_seeds_path=relative_path(random_seeds_path, project_root),
        model_config_hashes_path=relative_path(model_hashes_path, project_root),
        report_paths=tuple(relative_path(path, project_root) for path in report_paths),
        verification=ProofVerification(
            passed=True,
            checked_paths=0,
            report_paths=tuple(relative_path(path, project_root) for path in report_paths),
        ),
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    verification = verify_report_artifact_paths(report_paths, project_root)
    if not verification.passed:
        msg = f"proof report references missing artifacts: {verification.missing_paths}"
        raise ValueError(msg)
    manifest = manifest.model_copy(update={"verification": verification})
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def copy_tree_files(source_dir: Path, target_dir: Path) -> tuple[Path, ...]:
    if not source_dir.exists():
        return ()
    copied: list[Path] = []
    for source in sorted(path for path in source_dir.rglob("*") if path.is_file()):
        if source.name == ".gitkeep":
            continue
        relative = source.relative_to(source_dir)
        target = target_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(target)
    return tuple(copied)


def execute_notebooks(source_dir: Path, target_dir: Path) -> tuple[Path, ...]:
    if not source_dir.exists():
        return ()
    source_root = source_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for source in sorted(source_dir.glob("*.ipynb")):
        resolved_source = source.resolve()
        try:
            resolved_source.relative_to(source_root)
        except ValueError as exc:
            msg = f"refusing to execute notebook outside {source_root}: {source}"
            raise ValueError(msg) from exc
        notebook = json.loads(source.read_text(encoding="utf-8"))
        namespace: dict[str, Any] = {}
        execution_count = 1
        for cell in notebook.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            source_text = "".join(cell.get("source", []))
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exec(  # nosec B102  # noqa: S102
                    compile(source_text, str(resolved_source), "exec"),
                    namespace,
                )
            cell["execution_count"] = execution_count
            cell["outputs"] = [
                {
                    "name": "stdout",
                    "output_type": "stream",
                    "text": stdout.getvalue().splitlines(keepends=True),
                }
            ]
            execution_count += 1
        target = target_dir / source.name
        target.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
        outputs.append(target)
    return tuple(outputs)


def write_model_config_hashes(project_root: Path, path: Path, roots: Sequence[Path]) -> Path:
    records: list[dict[str, str | int]] = []
    for root in roots:
        if not root.exists():
            continue
        for item in sorted(file for file in root.rglob("*") if file.is_file()):
            if item.name == ".gitkeep":
                continue
            records.append(
                {
                    "path": relative_path(item, project_root),
                    "size_bytes": item.stat().st_size,
                    "sha256": sha256_file(item),
                }
            )
    path.write_text(json.dumps({"files": records}, indent=2), encoding="utf-8")
    return path


def write_random_seeds(
    project_root: Path,
    path: Path,
    proof_root: Path,
    *,
    reports_dir: Path,
) -> Path:
    seed_records: list[dict[str, Any]] = []
    for manifest_path in sorted((*proof_root.rglob("manifest.json"), *reports_dir.rglob("*.json"))):
        if manifest_path == path:
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(data, Mapping):
            continue
        for key, value in flatten_mapping(data).items():
            if "seed" in key.lower():
                seed_records.append(
                    {
                        "source": relative_path(manifest_path, project_root),
                        "field": key,
                        "value": value,
                    }
                )
    path.write_text(json.dumps({"seeds": seed_records}, indent=2, default=str), encoding="utf-8")
    return path


def write_run_metadata(project_root: Path, path: Path) -> Path:
    metadata_payload = {
        "version": PROOF_PACKAGE_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "agentshield_version": __version__,
        "python": sys.version,
        "platform": platform.platform(),
        "cwd": str(project_root),
        "environment": {
            key: os.environ[key] for key in sorted(os.environ) if key.startswith("AGENTSHIELD_")
        },
        "reproduction_commands": [
            "uv run agentshield-fw generate-aaf-bench",
            "uv run agentshield-fw integrate-public-datasets",
            "uv run agentshield-fw run-baselines",
            "uv run agentshield-fw redteam",
            "uv run agentshield-fw benchmark",
            "uv run agentshield-fw ablations",
            "uv run agentshield-fw figures",
            "uv run agentshield-fw package-proof",
        ],
    }
    path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
    return path


def write_environment_export(project_root: Path, path: Path) -> Path:
    lines = [
        f"AgentShield-FW version: {__version__}",
        f"Python: {sys.version}",
        f"Platform: {platform.platform()}",
        f"Project root: {project_root}",
        "",
        "Installed distributions:",
    ]
    distributions = sorted(
        (dist.metadata["Name"], dist.version)
        for dist in metadata.distributions()
        if dist.metadata.get("Name")
    )
    lines.extend(f"{name}=={version}" for name, version in distributions)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_reproducibility_manifest(
    path: Path,
    *,
    environment_export_path: Path,
    model_hashes_path: Path,
    random_seeds_path: Path,
) -> Path:
    payload = {
        "version": PROOF_PACKAGE_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "principles": [
            "Every listed artifact is content-addressed with SHA-256.",
            "Metrics, figures, and reports point back to raw CSV/JSONL decision artifacts.",
            "Random seeds and config hashes are recorded for deterministic reruns.",
        ],
        "environment_export": str(environment_export_path),
        "model_config_hashes": str(model_hashes_path),
        "random_seeds": str(random_seeds_path),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_signed_audit_summary(path: Path, proof_root: Path) -> Path:
    records: list[dict[str, Any]] = []
    audit_paths = sorted(
        item
        for item in proof_root.rglob("*.jsonl")
        if item.is_file()
        and ("audit" in item.name.lower() or "audit" in {part.lower() for part in item.parts})
    )
    for audit_path in audit_paths:
        line_count = 0
        signature_count = 0
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            line_count += 1
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(payload.get("signature", "")).startswith("hmac-sha256:"):
                signature_count += 1
        records.append(
            {
                "path": str(audit_path),
                "line_count": line_count,
                "signature_count": signature_count,
                "sha256": sha256_file(audit_path),
            }
        )
    path.write_text(json.dumps({"audit_logs": records}, indent=2), encoding="utf-8")
    return path


def write_final_proof_reports(
    report_dir: Path,
    *,
    proof_root: Path,
    package_files: Sequence[Path],
) -> tuple[Path, Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / "final_report.md"
    html_path = report_dir / "final_report.html"
    pdf_path = report_dir / "final_report.pdf"
    selected = tuple(sorted(path for path in package_files if path.exists()))[:40]
    rows = "\n".join(
        f"- [{relative_path(path, proof_root.parent)}]({relative_path(path, proof_root.parent)})"
        for path in selected
    )
    markdown = f"""# AgentShield-FW Proof Of Work Package

Generated: {datetime.now(UTC).isoformat()}

This Phase 22 report indexes the reproducibility package, executed notebooks, raw results,
plots, signed audit log summaries, environment export, model/config hashes, and seed records.

## Key Artifacts

- [Top-level manifest](proof_of_work/manifest.json)
- [Reproducibility manifest](proof_of_work/reproducibility_manifest.json)
- [Run metadata](proof_of_work/run_metadata.json)
- [Environment export](proof_of_work/environment_export.txt)
- [Random seeds](proof_of_work/random_seeds.json)
- [Model and config hashes](proof_of_work/model_config_hashes.json)
- [Signed audit log summary](proof_of_work/signed_audit_logs.json)

## Included Package Files

{rows}
"""
    markdown_path.write_text(markdown, encoding="utf-8")
    body = html.escape(markdown).replace("\n", "<br>\n")
    html_path.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><title>Proof Package</title></head>"
        f"<body><pre>{body}</pre></body></html>",
        encoding="utf-8",
    )
    write_minimal_pdf(pdf_path, ("AgentShield-FW Proof Of Work Package", "See final_report.md"))
    return markdown_path, html_path, pdf_path


def verify_report_artifact_paths(
    report_paths: Sequence[Path],
    project_root: Path,
) -> ProofVerification:
    checked: list[str] = []
    missing: list[str] = []
    for report_path in report_paths:
        if report_path.suffix.lower() != ".md":
            continue
        text = report_path.read_text(encoding="utf-8")
        for raw_link in MARKDOWN_LINK_RE.findall(text):
            if raw_link.startswith(("http://", "https://", "#")):
                continue
            normalized = raw_link.split("#", maxsplit=1)[0]
            if not normalized:
                continue
            target = (project_root / normalized).resolve()
            checked.append(normalized)
            if not target.exists():
                missing.append(normalized)
    return ProofVerification(
        passed=not missing,
        checked_paths=len(checked),
        missing_paths=tuple(sorted(set(missing))),
        report_paths=tuple(relative_path(path, project_root) for path in report_paths),
    )


def artifact_for_path(path: Path, project_root: Path) -> ProofArtifact:
    return ProofArtifact(
        path=relative_path(path, project_root),
        category=category_for_path(path),
        size_bytes=path.stat().st_size,
        sha256=sha256_file(path),
    )


def category_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    parts = {part.lower() for part in path.parts}
    if "audit" in path.name.lower() or "audit" in parts:
        return "signed_audit_log"
    if suffix == ".ipynb":
        return "executed_notebook" if "executed" in parts else "notebook"
    if suffix in PLOT_EXTENSIONS:
        return "plot"
    if suffix in RESULT_EXTENSIONS:
        if "security" in parts:
            return "security_evidence"
        if "manifest" in path.name:
            return "manifest"
        return "result"
    if suffix in REPORT_EXTENSIONS:
        return "report"
    return "supporting_artifact"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flatten_mapping(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, item in value.items():
        field = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            flattened.update(flatten_mapping(item, field))
        else:
            flattened[field] = item
    return flattened


def relative_path(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _resolve_under(project_root: Path, path: Path) -> Path:
    return path if path.is_absolute() else project_root / path


def write_minimal_pdf(path: Path, lines: Sequence[str]) -> None:
    text = "\\n".join(
        line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") for line in lines
    )
    stream = f"BT /F1 16 Tf 72 720 Td ({text}) Tj ET"
    objects = [
        "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            "/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        "4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream.encode('latin-1'))} >> stream\n"
            f"{stream}\nendstream endobj\n"
        ),
    ]
    content = "%PDF-1.4\n"
    offsets = [0]
    for obj in objects:
        offsets.append(len(content.encode("latin-1")))
        content += obj
    xref_offset = len(content.encode("latin-1"))
    content += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    content += "".join(f"{offset:010d} 00000 n \n" for offset in offsets[1:])
    content += (
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n" f"startxref\n{xref_offset}\n%%EOF\n"
    )
    path.write_bytes(content.encode("latin-1"))


def write_manifest_csv(manifest: ProofPackageManifest, path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("path", "category", "size_bytes", "sha256", "source_path"),
        )
        writer.writeheader()
        for artifact in manifest.artifacts:
            writer.writerow(artifact.model_dump())
    return path
