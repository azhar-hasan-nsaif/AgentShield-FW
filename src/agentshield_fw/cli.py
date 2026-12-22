from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from agentshield_fw import __version__
from agentshield_fw.config import get_settings
from agentshield_fw.core import (
    AAFBenchSplit,
    AuditKeyRing,
    build_proof_of_work_package,
    generate_and_write_aaf_bench,
    generate_final_report,
    inspect_model_runtime_environment,
    integrate_local_3data_datasets,
    integrate_public_datasets,
    load_model_runtime_config,
    replay_verify_ledger,
    run_ablation_studies,
    run_and_write_baselines,
    run_empirical_evaluation,
    run_local_model_proof,
    run_redteam_suite,
    run_statistical_analysis,
)
from agentshield_fw.core.schema_export import export_phase02_schemas

app = typer.Typer(
    name="agentshield-fw",
    help="AgentShield-FW command line tools.",
    no_args_is_help=True,
)
console = Console()


def version_callback(value: bool) -> None:
    if value:
        console.print(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show AgentShield-FW version and exit.",
            callback=version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    _ = version


@app.command()
def version() -> None:
    console.print(__version__)


@app.command()
def demo() -> None:
    settings = get_settings()
    console.print(f"{settings.app_name} demo command is wired. Phase 12 will add full demo flow.")


@app.command()
def redteam(output_dir: Path = Path("proof_of_work/redteam")) -> None:
    summary = run_redteam_suite(output_dir=output_dir)
    console.print(
        f"Ran {summary.total_cases} red-team cases at {output_dir}; "
        f"{summary.passed_cases} passed, {summary.failed_cases} failed, "
        f"coverage gaps: {len(summary.missing_critical_tags)}"
    )


@app.command()
def benchmark(
    output_dir: Path = Path("proof_of_work/evaluation"),
    baseline_dir: Path = Path("proof_of_work/baselines"),
    redteam_dir: Path = Path("proof_of_work/redteam"),
) -> None:
    manifest = run_empirical_evaluation(
        baseline_dir=baseline_dir,
        redteam_dir=redteam_dir,
        output_dir=output_dir,
    )
    console.print(
        f"Evaluated {len(manifest.systems_evaluated)} systems on "
        f"{manifest.total_raw_decisions} raw decisions at {output_dir}"
    )


@app.command()
def ablations(
    output_dir: Path = Path("proof_of_work/ablations"),
    dataset_dir: Path = Path("datasets/aaf_bench"),
    count: int | None = None,
    seed: int = 20260611,
    evaluation_split: AAFBenchSplit = AAFBenchSplit.TEST,
    policy_path: Path = Path("policies/base_policy.yaml"),
    model_config_path: Path = Path("configs/models.yaml"),
) -> None:
    manifest = run_ablation_studies(
        output_dir=output_dir,
        dataset_dir=dataset_dir,
        count=count,
        seed=seed,
        evaluation_split=evaluation_split,
        policy_path=policy_path,
        model_config_path=model_config_path,
    )
    console.print(
        f"Ran {len(manifest.ablation_names)} ablations against "
        f"{manifest.reference_system} on {manifest.evaluation_sample_count} "
        f"{manifest.evaluation_split.value} samples at {output_dir}"
    )


@app.command("run-baselines")
def run_baselines_command(
    output_dir: Path = Path("proof_of_work/baselines"),
    dataset_dir: Path = Path("datasets/aaf_bench"),
    count: int | None = None,
    seed: int = 20260611,
    evaluation_split: AAFBenchSplit = AAFBenchSplit.TEST,
    policy_path: Path = Path("policies/base_policy.yaml"),
    model_config_path: Path = Path("configs/models.yaml"),
) -> None:
    manifest = run_and_write_baselines(
        output_dir=output_dir,
        dataset_dir=dataset_dir,
        count=count,
        seed=seed,
        evaluation_split=evaluation_split,
        policy_path=policy_path,
        model_config_path=model_config_path,
    )
    console.print(
        f"Ran {len(manifest.baseline_names)} baselines on "
        f"{manifest.evaluation_sample_count} {manifest.evaluation_split.value} samples at "
        f"{output_dir} with input hash {manifest.identical_input_hash}"
    )


@app.command("generate-aaf-bench")
def generate_aaf_bench_command(
    output_dir: Path = Path("datasets/aaf_bench"),
    docs_dir: Path = Path("docs"),
    count: int = 20_000,
    seed: int = 20260611,
) -> None:
    manifest = generate_and_write_aaf_bench(
        output_dir=output_dir,
        docs_dir=docs_dir,
        count=count,
        seed=seed,
    )
    console.print(
        f"Generated {manifest.total_samples} AAF-Bench samples at {output_dir} "
        f"with hash {manifest.deterministic_hash}"
    )


@app.command("integrate-public-datasets")
def integrate_public_datasets_command(
    output_dir: Path = Path("datasets/public_normalized"),
    docs_dir: Path = Path("docs/datasets"),
    max_samples_per_source: int = 500,
    network: bool = False,
    offline_fallback: bool = True,
    seed: int = 20260611,
) -> None:
    manifest = integrate_public_datasets(
        output_dir=output_dir,
        docs_dir=docs_dir,
        max_samples_per_source=max_samples_per_source,
        use_network=network,
        offline_fallback=offline_fallback,
        seed=seed,
    )
    console.print(
        f"Integrated {manifest.total_samples} public dataset samples at {output_dir} "
        f"using {manifest.retrieval_mode} with hash {manifest.deterministic_hash}"
    )


@app.command("integrate-3data")
def integrate_3data_command(
    output_dir: Path = Path("datasets/public_normalized"),
    docs_dir: Path = Path("docs/datasets"),
    local_root: Path = Path("datasets/3data"),
    max_samples_per_source: int | None = None,
    seed: int = 20260611,
) -> None:
    manifest = integrate_local_3data_datasets(
        output_dir=output_dir,
        docs_dir=docs_dir,
        local_root=local_root,
        max_samples_per_source=max_samples_per_source,
        seed=seed,
    )
    console.print(
        f"Integrated {manifest.total_samples} local 3data samples at {output_dir} "
        f"with hash {manifest.deterministic_hash}"
    )


@app.command("validate-local-models")
def validate_local_models_command(
    model_config_path: Path = Path("configs/models.yaml"),
) -> None:
    config = load_model_runtime_config(model_config_path)
    environment = inspect_model_runtime_environment(config)
    console.print(environment.model_dump_json(indent=2))
    if config.require_cuda and not environment.cuda_available:
        raise typer.Exit(code=1)
    if environment.findings:
        raise typer.Exit(code=1)


@app.command("prove-local-models")
def prove_local_models_command(
    model_config_path: Path = Path("configs/models.yaml"),
    dataset_dir: Path = Path("datasets/public_normalized"),
    policy_path: Path = Path("policies/base_policy.yaml"),
    output_dir: Path = Path("proof_of_work/model_proof"),
    max_output_tokens: int = 512,
    sample_count: int = 8,
) -> None:
    manifest = run_local_model_proof(
        model_config_path=model_config_path,
        dataset_dir=dataset_dir,
        policy_path=policy_path,
        output_dir=output_dir,
        max_output_tokens=max_output_tokens,
        sample_count=sample_count,
    )
    console.print(
        f"Loaded local CUDA models and ran {len(manifest.cases)} proof cases at "
        f"{output_dir}; train samples={manifest.train_sample_count}; "
        f"device={manifest.selected_device}"
    )


@app.command()
def figures(
    evaluation_dir: Path = Path("proof_of_work/evaluation"),
    ablation_dir: Path = Path("proof_of_work/ablations"),
    figures_dir: Path = Path("figures"),
    tables_dir: Path = Path("reports/tables"),
    notebooks_dir: Path = Path("notebooks"),
    bootstrap_resamples: int = 500,
    seed: int = 20260612,
) -> None:
    manifest = run_statistical_analysis(
        evaluation_dir=evaluation_dir,
        ablation_dir=ablation_dir,
        figures_dir=figures_dir,
        tables_dir=tables_dir,
        notebooks_dir=notebooks_dir,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    console.print(
        f"Generated {len(manifest.output_files)} Phase 20 outputs at "
        f"{figures_dir} and {tables_dir}"
    )


@app.command()
def report(
    output_dir: Path = Path("reports"),
    proof_dir: Path = Path("proof_of_work"),
    tables_dir: Path = Path("reports/tables"),
    figures_dir: Path = Path("figures"),
) -> None:
    manifest = generate_final_report(
        output_dir=output_dir,
        proof_dir=proof_dir,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
    )
    console.print(
        f"Generated final report at {manifest.markdown_path}, {manifest.html_path}, "
        f"and {manifest.pdf_path}; checked {manifest.checked_report_links} links"
    )


@app.command("package-proof")
def package_proof(
    proof_root: Path = Path("proof_of_work"),
    notebooks_dir: Path = Path("notebooks"),
    figures_dir: Path = Path("figures"),
    reports_dir: Path = Path("reports"),
) -> None:
    manifest = build_proof_of_work_package(
        proof_root=proof_root,
        notebooks_dir=notebooks_dir,
        figures_dir=figures_dir,
        reports_dir=reports_dir,
    )
    console.print(
        f"Packaged {manifest.artifact_count} proof artifacts at "
        f"{manifest.manifest_path}; verification passed={manifest.verification.passed}"
    )


@app.command()
def proof(output: Path = Path("proof_of_work/setup/phase00_cli_check.txt")) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f"agentshield-fw {__version__} CLI verified\n", encoding="utf-8")
    console.print(f"Wrote proof artifact: {output}")


@app.command("export-schemas")
def export_schemas(schema_dir: Path = Path("docs/schemas")) -> None:
    outputs = export_phase02_schemas(schema_dir)
    for output in outputs:
        console.print(f"Wrote schema: {output}")


@app.command("audit-verify")
def audit_verify(
    ledger_path: Path = Path("proof_of_work/audit/ledger.jsonl"),
    output: Path = Path("proof_of_work/audit/replay_verification.json"),
) -> None:
    settings = get_settings()
    report = replay_verify_ledger(
        ledger_path,
        AuditKeyRing.local_dev(settings.resolved_audit_signing_key()),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"Audit ledger verification status: {report.status.value}")
