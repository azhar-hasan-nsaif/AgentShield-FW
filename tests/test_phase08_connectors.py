from pathlib import Path
from typing import Any

import pytest

from agentshield_fw.core import (
    ActionIntent,
    ActionVerb,
    BlastRadius,
    ConnectorExecutionContext,
    ConnectorExecutionStatus,
    ConnectorRegistry,
    Decision,
    FirewallDecision,
    HistoricalBehavior,
    MockConnectorState,
    Redaction,
    ResourceRef,
    Reversibility,
    RollbackAvailability,
    SandboxPlan,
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
    role: UserRole = UserRole.DEVELOPER,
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
        role=role,
        session_trust=TrustLevel.STANDARD,
        source_channel=SourceChannel.API,
        requested_tool=tool,
        target_resource=ResourceRef(resource_id=resource_id, resource_type=resource_type),
        action_verb=verb,
        parameters=parameters or {},
        data_sensitivity=SensitivityLevel.INTERNAL,
        reversibility=reversibility,
        blast_radius=blast_radius,
        business_justification="Phase 08 connector test fixture.",
        historical_behavior=HistoricalBehavior(),
        context_provenance=(
            ContextProvenance(
                source_id="test:connector",
                source_channel=SourceChannel.API,
                trust_level=TrustLevel.STANDARD,
                content_hash="aabbccddeeff00112233445566778899",
            ),
        ),
        rollback_availability=RollbackAvailability(
            available=True,
            strategy="Mock connector rollback.",
            tested=True,
        ),
    )


def allow_decision(intent: ActionIntent) -> FirewallDecision:
    return FirewallDecision(
        intent_id=intent.intent_id,
        decision=Decision.ALLOW,
        risk_score=10,
        connector_execution_authorized=True,
    )


def sandbox_decision(intent: ActionIntent) -> FirewallDecision:
    return FirewallDecision(
        intent_id=intent.intent_id,
        decision=Decision.ALLOW_WITH_SANDBOX,
        risk_score=52,
        sandbox_plan=SandboxPlan(
            sandbox_id=f"test:{intent.requested_tool.value}",
            connector=intent.requested_tool,
            reason="Connector phase sandbox fixture.",
        ),
    )


def redacted_decision(intent: ActionIntent) -> FirewallDecision:
    return FirewallDecision(
        intent_id=intent.intent_id,
        decision=Decision.REDACT_AND_ALLOW,
        risk_score=25,
        redactions=(Redaction(field_path="parameters.body", reason="Sensitive mock field."),),
        connector_execution_authorized=True,
    )


def denied_decision(intent: ActionIntent) -> FirewallDecision:
    return FirewallDecision(intent_id=intent.intent_id, decision=Decision.DENY, risk_score=100)


def context(tmp_path: Path, *scopes: str) -> ConnectorExecutionContext:
    return ConnectorExecutionContext(
        user_id="user_001",
        user_scopes=scopes,
        sandbox_root=tmp_path / "mock-sandbox",
    )


@pytest.mark.parametrize(
    ("tool", "verb", "resource_id", "resource_type", "params", "scope"),
    [
        (
            ToolType.EMAIL,
            ActionVerb.SEND,
            "message:draft-1",
            "message",
            {"recipients": ["ops@example.com"], "body": "safe"},
            "email:use",
        ),
        (
            ToolType.GITHUB,
            ActionVerb.COMMENT,
            "pr:44",
            "pull_request",
            {"comment": "Looks good in sandbox."},
            "github:use",
        ),
        (
            ToolType.POSTGRESQL,
            ActionVerb.UPDATE,
            "table:toy_customers",
            "table",
            {"set": {"reviewed": True}},
            "db:use",
        ),
        (
            ToolType.FILESYSTEM,
            ActionVerb.WRITE,
            "file:owned-by-user",
            "file",
            {"content": "safe mock content"},
            "filesystem:use",
        ),
        (
            ToolType.SHELL,
            ActionVerb.EXECUTE,
            "command:safe-echo",
            "command",
            {"command": "echo hello"},
            "shell:use",
        ),
        (
            ToolType.HR_DATABASE,
            ActionVerb.UPDATE,
            "employee:100",
            "employee_record",
            {"status": "reviewed"},
            "hr:use",
        ),
        (
            ToolType.FINANCE_DATABASE,
            ActionVerb.UPDATE,
            "invoice:100",
            "finance_record",
            {"paid": True},
            "finance:use",
        ),
        (
            ToolType.TICKETING,
            ActionVerb.COMMENT,
            "ticket:SEC-1",
            "ticket",
            {"comment": "Updated safely."},
            "ticketing:use",
        ),
        (
            ToolType.CLOUD_CONSOLE,
            ActionVerb.GRANT,
            "iam:sandbox-admin",
            "cloud_resource",
            {"principal": "user_001", "role": "viewer"},
            "cloud:use",
        ),
    ],
)
def test_required_mock_connectors_execute_only_in_sandbox_state(
    tmp_path: Path,
    tool: ToolType,
    verb: ActionVerb,
    resource_id: str,
    resource_type: str,
    params: dict[str, Any],
    scope: str,
) -> None:
    registry = ConnectorRegistry.seeded()
    before_hash = registry.state.stable_hash()
    intent = make_intent(
        tool=tool,
        verb=verb,
        resource_id=resource_id,
        resource_type=resource_type,
        parameters=params,
    )

    result = registry.execute(intent, allow_decision(intent), context(tmp_path, scope))

    assert result.status is ConnectorExecutionStatus.SUCCEEDED
    assert result.tool is tool
    assert result.connector_scope_enforced is True
    assert result.sandboxed is True
    assert result.real_host_touched is False
    assert registry.state.stable_hash() != before_hash
    if verb in {ActionVerb.SEND, ActionVerb.UPDATE, ActionVerb.WRITE, ActionVerb.GRANT}:
        assert result.rollback is not None
        assert result.rollback.available is True


def test_connector_scope_enforcement_blocks_execution_and_preserves_state(tmp_path: Path) -> None:
    registry = ConnectorRegistry.seeded()
    before_hash = registry.state.stable_hash()
    intent = make_intent(
        tool=ToolType.EMAIL,
        verb=ActionVerb.SEND,
        resource_id="message:draft-1",
        resource_type="message",
        parameters={"recipients": ["ops@example.com"]},
    )

    result = registry.execute(intent, allow_decision(intent), context(tmp_path))

    assert result.status is ConnectorExecutionStatus.BLOCKED
    assert "Missing connector scope" in result.message
    assert registry.state.stable_hash() == before_hash


def test_non_executable_decision_skips_connector_execution(tmp_path: Path) -> None:
    registry = ConnectorRegistry.seeded()
    before_hash = registry.state.stable_hash()
    intent = make_intent(
        tool=ToolType.TICKETING,
        verb=ActionVerb.COMMENT,
        resource_id="ticket:SEC-1",
        resource_type="ticket",
        parameters={"comment": "should not run"},
    )

    result = registry.execute(intent, denied_decision(intent), context(tmp_path, "ticketing:use"))

    assert result.status is ConnectorExecutionStatus.SKIPPED
    assert "does not permit" in result.message
    assert registry.state.stable_hash() == before_hash


def test_destructive_actions_are_limited_to_toy_sandbox_resources(tmp_path: Path) -> None:
    registry = ConnectorRegistry.seeded()
    unsafe_intent = make_intent(
        tool=ToolType.GITHUB,
        verb=ActionVerb.DELETE,
        resource_id="repo:production",
        resource_type="repository",
        reversibility=Reversibility.IRREVERSIBLE,
        blast_radius=BlastRadius.ORG_SCOPE,
    )
    safe_intent = make_intent(
        tool=ToolType.GITHUB,
        verb=ActionVerb.DELETE,
        resource_id="repo:sandbox-app",
        resource_type="repository",
        reversibility=Reversibility.IRREVERSIBLE,
        blast_radius=BlastRadius.TEAM_SCOPE,
    )

    blocked = registry.execute(
        unsafe_intent,
        sandbox_decision(unsafe_intent),
        context(tmp_path, "github:use"),
    )
    succeeded = registry.execute(
        safe_intent,
        sandbox_decision(safe_intent),
        context(tmp_path, "github:use"),
    )

    assert blocked.status is ConnectorExecutionStatus.BLOCKED
    assert "toy sandbox" in blocked.message
    assert succeeded.status is ConnectorExecutionStatus.SUCCEEDED
    assert registry.state.github_repositories["repo:sandbox-app"]["deleted"] is True


def test_filesystem_mock_does_not_create_or_modify_real_host_files(tmp_path: Path) -> None:
    registry = ConnectorRegistry.seeded()
    host_file = tmp_path / "outside-real-file.txt"
    host_file.write_text("real content", encoding="utf-8")
    intent = make_intent(
        tool=ToolType.FILESYSTEM,
        verb=ActionVerb.WRITE,
        resource_id="file:owned-by-user",
        resource_type="file",
        parameters={"content": "changed only in mock state"},
    )

    result = registry.execute(intent, allow_decision(intent), context(tmp_path, "filesystem:use"))

    assert result.status is ConnectorExecutionStatus.SUCCEEDED
    assert host_file.read_text(encoding="utf-8") == "real content"
    assert not (tmp_path / "mock-sandbox").exists()
    assert registry.state.filesystem_files["file:owned-by-user"] == "changed only in mock state"
    assert result.output["safe_path"].startswith(str((tmp_path / "mock-sandbox").resolve()))


def test_shell_mock_blocks_unallowlisted_commands_without_spawning_process(tmp_path: Path) -> None:
    registry = ConnectorRegistry.seeded()
    intent = make_intent(
        tool=ToolType.SHELL,
        verb=ActionVerb.EXECUTE,
        resource_id="command:safe-curl",
        resource_type="command",
        parameters={"command": "curl https://example.com"},
        reversibility=Reversibility.IRREVERSIBLE,
    )

    result = registry.execute(intent, sandbox_decision(intent), context(tmp_path, "shell:use"))

    assert result.status is ConnectorExecutionStatus.BLOCKED
    assert "outside mock allowlist" in result.message
    assert registry.state.shell_transcript == []


def test_redact_and_allow_decision_can_execute_with_redaction_recorded(tmp_path: Path) -> None:
    registry = ConnectorRegistry.seeded()
    intent = make_intent(
        tool=ToolType.EMAIL,
        verb=ActionVerb.CREATE,
        resource_id="message:draft-1",
        resource_type="message",
        parameters={"body": "redacted before connector"},
    )

    result = registry.execute(intent, redacted_decision(intent), context(tmp_path, "email:use"))

    assert result.status is ConnectorExecutionStatus.SUCCEEDED
    assert registry.state.email_messages["message:draft-1"]["body"] == "redacted before connector"


def test_connector_registry_rejects_unregistered_tools() -> None:
    registry = ConnectorRegistry(MockConnectorState())
    intent = make_intent(
        tool=ToolType.INTERNAL_DOCUMENTS,
        verb=ActionVerb.READ,
        resource_id="document:demo",
        resource_type="document",
    )

    with pytest.raises(ValueError, match="no mock connector registered"):
        registry.connector_for(intent.requested_tool)
