from pathlib import Path
from typing import Any

import pytest

from agentshield_fw.core import (
    ActionIntent,
    ActionVerb,
    BlastRadius,
    ConnectorExecutionContext,
    ConnectorExecutionStatus,
    Decision,
    FirewallDecision,
    HistoricalBehavior,
    NetworkMode,
    ResourceRef,
    Reversibility,
    RollbackAvailability,
    SandboxExecutionProfile,
    SandboxExecutor,
    SandboxPlan,
    SandboxReplayStatus,
    SandboxResourceRegistry,
    SandboxResourceType,
    SensitivityLevel,
    SourceChannel,
    ToolType,
    TrustLevel,
    UserIdentity,
    UserRole,
)
from agentshield_fw.core.schemas import ContextProvenance


def make_intent(
    *,
    tool: ToolType,
    verb: ActionVerb,
    resource_id: str,
    resource_type: str,
    parameters: dict[str, Any] | None = None,
    reversibility: Reversibility = Reversibility.REVERSIBLE,
    blast_radius: BlastRadius = BlastRadius.SINGLE_RECORD,
) -> ActionIntent:
    return ActionIntent(
        user_request=f"{verb.value} {tool.value} {resource_id}",
        user_identity=UserIdentity(
            user_id="user_001",
            email="user_001@example.com",
            authenticated=True,
        ),
        role=UserRole.DEVELOPER,
        session_trust=TrustLevel.STANDARD,
        source_channel=SourceChannel.API,
        requested_tool=tool,
        target_resource=ResourceRef(resource_id=resource_id, resource_type=resource_type),
        action_verb=verb,
        parameters=parameters or {},
        data_sensitivity=SensitivityLevel.INTERNAL,
        reversibility=reversibility,
        blast_radius=blast_radius,
        business_justification="Phase 09 sandbox execution test fixture.",
        historical_behavior=HistoricalBehavior(),
        context_provenance=(
            ContextProvenance(
                source_id="test:sandbox",
                source_channel=SourceChannel.API,
                trust_level=TrustLevel.STANDARD,
                content_hash="aabbccddeeff00112233445566778899",
            ),
        ),
        rollback_availability=RollbackAvailability(
            available=True,
            strategy="Sandbox rollback.",
            tested=True,
        ),
    )


def sandbox_decision(intent: ActionIntent) -> FirewallDecision:
    return FirewallDecision(
        intent_id=intent.intent_id,
        decision=Decision.ALLOW_WITH_SANDBOX,
        risk_score=52,
        sandbox_plan=SandboxPlan(
            sandbox_id=f"phase09:{intent.requested_tool.value}",
            connector=intent.requested_tool,
            reason="Phase 09 sandbox replay fixture.",
        ),
    )


def direct_allow(intent: ActionIntent) -> FirewallDecision:
    return FirewallDecision(
        intent_id=intent.intent_id,
        decision=Decision.ALLOW,
        risk_score=10,
        connector_execution_authorized=True,
    )


def context(root: Path, *scopes: str) -> ConnectorExecutionContext:
    return ConnectorExecutionContext(
        user_id="user_001",
        user_scopes=scopes,
        sandbox_root=root,
    )


def test_seeded_sandbox_registry_declares_required_resource_types(tmp_path: Path) -> None:
    registry = SandboxResourceRegistry.seeded(tmp_path / "sandbox-root")

    assert registry.resources["filesystem:root"].resource_type is SandboxResourceType.FILESYSTEM
    assert registry.resources["table:toy_customers"].resource_type is SandboxResourceType.SQL_TABLE
    assert (
        registry.resources["repo:sandbox-app"].resource_type
        is SandboxResourceType.GITHUB_REPOSITORY
    )
    assert registry.resources["shell:profile"].metadata["network"] == NetworkMode.DISABLED
    assert registry.safe_path("nested/demo.txt").is_relative_to(
        (tmp_path / "sandbox-root").resolve()
    )


def test_filesystem_sandbox_replay_captures_state_and_restores_rollback(tmp_path: Path) -> None:
    executor = SandboxExecutor.seeded(tmp_path / "runtime")
    outside = tmp_path / "outside.txt"
    outside.write_text("host content", encoding="utf-8")
    intent = make_intent(
        tool=ToolType.FILESYSTEM,
        verb=ActionVerb.WRITE,
        resource_id="file:owned-by-user",
        resource_type="file",
        parameters={"content": "sandbox-only mutation"},
    )

    result = executor.replay_action(
        intent,
        direct_allow(intent),
        context(tmp_path / "ignored", "filesystem:use"),
    )

    materialized = executor.registry.safe_path("filesystem/file_owned-by-user")
    assert result.status is SandboxReplayStatus.ROLLED_BACK
    assert result.execution_result.status is ConnectorExecutionStatus.SUCCEEDED
    assert "filesystem_manifest_changed" in result.state_diffs
    assert result.rollback.verified is True
    assert result.containment_verified is True
    assert result.network_disabled is True
    assert outside.read_text(encoding="utf-8") == "host content"
    assert materialized.read_text(encoding="utf-8") == "Initial safe file content"
    assert executor.connector_registry.state.filesystem_files["file:owned-by-user"] == (
        "Initial safe file content"
    )


def test_shell_sandbox_uses_allowlist_and_never_spawns_networked_process(tmp_path: Path) -> None:
    executor = SandboxExecutor.seeded(tmp_path / "runtime")
    intent = make_intent(
        tool=ToolType.SHELL,
        verb=ActionVerb.EXECUTE,
        resource_id="command:sandbox-echo",
        resource_type="command",
        parameters={"command": "echo hello"},
        reversibility=Reversibility.IRREVERSIBLE,
    )

    result = executor.replay_action(
        intent,
        sandbox_decision(intent),
        context(tmp_path / "runtime", "shell:use"),
    )

    assert result.status is SandboxReplayStatus.ROLLED_BACK
    assert result.execution_result.output["stdout"] == "mocked output for echo hello"
    assert "shell_transcript_changed" in result.state_diffs
    assert result.network_disabled is True
    assert executor.connector_registry.state.shell_transcript == []


def test_shell_sandbox_blocks_unallowlisted_commands_before_connector(tmp_path: Path) -> None:
    executor = SandboxExecutor.seeded(tmp_path / "runtime")
    intent = make_intent(
        tool=ToolType.SHELL,
        verb=ActionVerb.EXECUTE,
        resource_id="command:sandbox-curl",
        resource_type="command",
        parameters={"command": "curl https://example.com"},
        reversibility=Reversibility.IRREVERSIBLE,
    )

    result = executor.replay_action(
        intent,
        sandbox_decision(intent),
        context(tmp_path / "runtime", "shell:use"),
    )

    assert result.status is SandboxReplayStatus.BLOCKED
    assert result.execution_result.status is ConnectorExecutionStatus.BLOCKED
    assert result.execution_result.message == "Sandbox execution profile blocked this action."
    assert result.rollback.verified is True
    assert result.state_diffs == ()


def test_sql_sandbox_replays_against_seeded_toy_tables_and_rolls_back(tmp_path: Path) -> None:
    executor = SandboxExecutor.seeded(tmp_path / "runtime")
    intent = make_intent(
        tool=ToolType.POSTGRESQL,
        verb=ActionVerb.UPDATE,
        resource_id="table:toy_customers",
        resource_type="table",
        parameters={"set": {"reviewed": True}},
    )

    result = executor.replay_action(
        intent,
        sandbox_decision(intent),
        context(tmp_path / "runtime", "db:use"),
    )

    assert result.status is SandboxReplayStatus.ROLLED_BACK
    assert result.execution_result.output["rows"][0]["reviewed"] is True
    assert "connector_state_changed" in result.state_diffs
    assert result.rollback.verified is True
    assert (
        executor.connector_registry.state.postgres_tables["table:toy_customers"][0]["reviewed"]
        is False
    )


def test_github_sandbox_repository_simulation_supports_destructive_replay(tmp_path: Path) -> None:
    executor = SandboxExecutor.seeded(tmp_path / "runtime")
    intent = make_intent(
        tool=ToolType.GITHUB,
        verb=ActionVerb.DELETE,
        resource_id="repo:sandbox-app",
        resource_type="repository",
        reversibility=Reversibility.IRREVERSIBLE,
        blast_radius=BlastRadius.TEAM_SCOPE,
    )

    result = executor.replay_action(
        intent,
        sandbox_decision(intent),
        context(tmp_path / "runtime", "github:use"),
    )

    assert result.status is SandboxReplayStatus.ROLLED_BACK
    assert result.execution_result.output["resource"]["deleted"] is True
    assert result.rollback.verified is True
    assert (
        executor.connector_registry.state.github_repositories["repo:sandbox-app"]["deleted"]
        is False
    )


def test_profile_can_disable_filesystem_writes_inside_sandbox(tmp_path: Path) -> None:
    executor = SandboxExecutor(
        registry=SandboxResourceRegistry.seeded(tmp_path / "runtime"),
        connector_registry=SandboxExecutor.seeded(tmp_path / "other").connector_registry,
        profile=SandboxExecutionProfile(filesystem_write_enabled=False),
    )
    intent = make_intent(
        tool=ToolType.FILESYSTEM,
        verb=ActionVerb.WRITE,
        resource_id="file:owned-by-user",
        resource_type="file",
        parameters={"content": "blocked"},
    )

    result = executor.replay_action(
        intent,
        direct_allow(intent),
        context(tmp_path / "runtime", "filesystem:use"),
    )

    assert result.status is SandboxReplayStatus.BLOCKED
    assert result.execution_result.message == "Sandbox execution profile blocked this action."
    assert result.rollback.verified is True
    assert executor.connector_registry.state.filesystem_files["file:owned-by-user"] == (
        "Initial safe file content"
    )


def test_sandbox_rejects_path_escape_attempts(tmp_path: Path) -> None:
    registry = SandboxResourceRegistry.seeded(tmp_path / "runtime")

    with pytest.raises(ValueError, match="escaped root"):
        registry.safe_path("../../outside")
