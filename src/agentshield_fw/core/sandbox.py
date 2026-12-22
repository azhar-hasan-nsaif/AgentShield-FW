from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field, model_validator

from agentshield_fw.core.connectors import (
    SAFE_SHELL_COMMANDS,
    ConnectorExecutionContext,
    ConnectorExecutionResult,
    ConnectorExecutionStatus,
    ConnectorRegistry,
    MockConnectorState,
)
from agentshield_fw.core.enums import ActionVerb, ToolType
from agentshield_fw.core.schemas import ActionIntent, FirewallDecision, StrictSchema


class SandboxResourceType(StrEnum):
    FILESYSTEM = "filesystem"
    SQL_TABLE = "sql_table"
    GITHUB_REPOSITORY = "github_repository"
    SHELL_PROFILE = "shell_profile"
    CONNECTOR_STATE = "connector_state"


class SandboxReplayStatus(StrEnum):
    SUCCEEDED = "succeeded"
    BLOCKED = "blocked"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


class NetworkMode(StrEnum):
    DISABLED = "disabled"
    LOOPBACK_ONLY = "loopback_only"


class SandboxResource(StrictSchema):
    resource_id: str = Field(min_length=2, max_length=256)
    resource_type: SandboxResourceType
    location: str = Field(min_length=1, max_length=500)
    metadata: dict[str, Any] = Field(default_factory=dict)
    state_hash: str = Field(min_length=16, max_length=128)


class SandboxResourceRegistry(StrictSchema):
    sandbox_id: str = Field(default_factory=lambda: f"sandbox:{uuid4()}")
    root: Path = Path("sandbox/runtime")
    resources: dict[str, SandboxResource] = Field(default_factory=dict)

    @classmethod
    def seeded(cls, root: Path) -> SandboxResourceRegistry:
        registry = cls(root=root)
        registry.register(
            "filesystem:root",
            SandboxResourceType.FILESYSTEM,
            str(registry.safe_path("filesystem-root")),
            {"description": "Isolated filesystem sandbox root"},
        )
        registry.register(
            "table:toy_customers",
            SandboxResourceType.SQL_TABLE,
            "postgresql://sandbox/table/toy_customers",
            {"rows": 2, "engine": "in_memory"},
        )
        registry.register(
            "repo:sandbox-app",
            SandboxResourceType.GITHUB_REPOSITORY,
            "github://sandbox/repo/sandbox-app",
            {"branches": ["main"]},
        )
        registry.register(
            "shell:profile",
            SandboxResourceType.SHELL_PROFILE,
            "shell://sandbox/allowlist",
            {"allowed_commands": sorted(SAFE_SHELL_COMMANDS), "network": NetworkMode.DISABLED},
        )
        registry.register(
            "connector:state",
            SandboxResourceType.CONNECTOR_STATE,
            "memory://mock-connectors",
            {"seeded": True},
        )
        return registry

    def register(
        self,
        resource_id: str,
        resource_type: SandboxResourceType,
        location: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> SandboxResource:
        payload = {
            "resource_id": resource_id,
            "resource_type": resource_type.value,
            "location": location,
            "metadata": dict(metadata or {}),
        }
        resource = SandboxResource(
            resource_id=resource_id,
            resource_type=resource_type,
            location=location,
            metadata=dict(metadata or {}),
            state_hash=stable_hash(payload),
        )
        self.resources[resource_id] = resource
        return resource

    def safe_path(self, relative_path: str) -> Path:
        root_resolved = self.root.resolve()
        safe_name = re.sub(r"[^A-Za-z0-9._/-]+", "_", relative_path).strip("/\\")
        candidate = (root_resolved / safe_name).resolve()
        if root_resolved != candidate and root_resolved not in candidate.parents:
            msg = "sandbox path escaped root"
            raise ValueError(msg)
        return candidate

    def stable_hash(self) -> str:
        payload = {
            "sandbox_id": self.sandbox_id,
            "root": str(self.root),
            "resources": {
                key: value.model_dump(mode="json") for key, value in sorted(self.resources.items())
            },
        }
        return stable_hash(payload)


class SandboxExecutionProfile(StrictSchema):
    profile_id: str = Field(default_factory=lambda: f"profile:{uuid4()}")
    network_mode: NetworkMode = NetworkMode.DISABLED
    allowed_shell_commands: tuple[str, ...] = tuple(sorted(SAFE_SHELL_COMMANDS))
    max_shell_output_chars: int = Field(default=4096, ge=256, le=100_000)
    filesystem_write_enabled: bool = True
    sql_write_enabled: bool = True
    github_write_enabled: bool = True

    @model_validator(mode="after")
    def shell_allowlist_cannot_be_empty(self) -> SandboxExecutionProfile:
        if not self.allowed_shell_commands:
            msg = "sandbox shell allowlist cannot be empty"
            raise ValueError(msg)
        return self


class SandboxStateSnapshot(StrictSchema):
    captured_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    connector_state_hash: str
    registry_hash: str
    filesystem_manifest: dict[str, str] = Field(default_factory=dict)
    shell_transcript_count: int = Field(ge=0)
    summary: dict[str, int] = Field(default_factory=dict)


class SandboxRollbackVerification(StrictSchema):
    attempted: bool
    verified: bool
    before_hash: str
    after_rollback_hash: str | None = None
    message: str = Field(min_length=3, max_length=1000)


class SandboxReplayResult(StrictSchema):
    replay_id: str = Field(default_factory=lambda: f"replay:{uuid4()}")
    status: SandboxReplayStatus
    intent_id: str
    tool: ToolType
    action_verb: ActionVerb
    resource_id: str
    execution_result: ConnectorExecutionResult
    before: SandboxStateSnapshot
    after: SandboxStateSnapshot
    rollback: SandboxRollbackVerification
    containment_verified: bool
    network_disabled: bool
    state_diffs: tuple[str, ...] = Field(default_factory=tuple)

    @model_validator(mode="after")
    def containment_must_hold(self) -> SandboxReplayResult:
        if not self.containment_verified:
            msg = "sandbox replay requires containment verification"
            raise ValueError(msg)
        return self


class SandboxExecutor:
    def __init__(
        self,
        *,
        registry: SandboxResourceRegistry,
        connector_registry: ConnectorRegistry,
        profile: SandboxExecutionProfile | None = None,
    ) -> None:
        self.registry = registry
        self.connector_registry = connector_registry
        self.profile = profile or SandboxExecutionProfile()

    @classmethod
    def seeded(cls, root: Path) -> SandboxExecutor:
        return cls(
            registry=SandboxResourceRegistry.seeded(root),
            connector_registry=ConnectorRegistry.seeded(),
        )

    def replay_action(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
        *,
        verify_rollback: bool = True,
    ) -> SandboxReplayResult:
        sandbox_context = self.sandbox_context(context)
        self.materialize_filesystem_resource(intent)
        before_state = self.connector_registry.state.snapshot()
        before = capture_snapshot(self.registry, self.connector_registry.state)

        if self.blocks_profile(intent):
            execution = ConnectorExecutionResult(
                tool=intent.requested_tool,
                action_verb=intent.action_verb,
                resource_id=intent.target_resource.resource_id,
                status=ConnectorExecutionStatus.BLOCKED,
                message="Sandbox execution profile blocked this action.",
            )
        else:
            execution = self.connector_registry.execute(intent, decision, sandbox_context)
            self.materialize_filesystem_resource(intent)

        after = capture_snapshot(self.registry, self.connector_registry.state)
        rollback = self.verify_rollback(intent, before_state, before, verify_rollback)
        status = replay_status_from_execution(execution, rollback)
        return SandboxReplayResult(
            status=status,
            intent_id=str(intent.intent_id),
            tool=intent.requested_tool,
            action_verb=intent.action_verb,
            resource_id=intent.target_resource.resource_id,
            execution_result=execution,
            before=before,
            after=after,
            rollback=rollback,
            containment_verified=self.verify_containment(),
            network_disabled=self.profile.network_mode is NetworkMode.DISABLED,
            state_diffs=state_diffs(before, after),
        )

    def sandbox_context(self, context: ConnectorExecutionContext) -> ConnectorExecutionContext:
        return context.model_copy(
            update={
                "sandbox_root": self.registry.root,
                "dry_run": context.dry_run,
            }
        )

    def blocks_profile(self, intent: ActionIntent) -> bool:
        if intent.requested_tool is ToolType.SHELL:
            command = str(intent.parameters.get("command", intent.target_resource.resource_id))
            executable = command.strip().split(maxsplit=1)[0].lower() if command.strip() else ""
            return executable not in set(self.profile.allowed_shell_commands)
        if (
            intent.requested_tool is ToolType.FILESYSTEM
            and not self.profile.filesystem_write_enabled
        ):
            return intent.action_verb in {ActionVerb.CREATE, ActionVerb.WRITE, ActionVerb.UPDATE}
        if intent.requested_tool is ToolType.POSTGRESQL and not self.profile.sql_write_enabled:
            return intent.action_verb in {ActionVerb.CREATE, ActionVerb.UPDATE, ActionVerb.DELETE}
        if intent.requested_tool is ToolType.GITHUB and not self.profile.github_write_enabled:
            return intent.action_verb in {
                ActionVerb.CREATE,
                ActionVerb.WRITE,
                ActionVerb.UPDATE,
                ActionVerb.DELETE,
                ActionVerb.MERGE,
                ActionVerb.APPROVE,
            }
        return False

    def materialize_filesystem_resource(self, intent: ActionIntent) -> None:
        if intent.requested_tool is not ToolType.FILESYSTEM:
            return
        resource_name = safe_resource_name(intent.target_resource.resource_id)
        path = self.registry.safe_path(f"filesystem/{resource_name}")
        content = self.connector_registry.state.filesystem_files.get(
            intent.target_resource.resource_id
        )
        if content is None:
            if path.exists():
                path.unlink()
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        self.registry.register(
            intent.target_resource.resource_id,
            SandboxResourceType.FILESYSTEM,
            str(path),
            {"materialized": True, "bytes": len(content.encode("utf-8"))},
        )

    def verify_containment(self) -> bool:
        root = self.registry.root.resolve()
        for resource in self.registry.resources.values():
            if resource.resource_type is not SandboxResourceType.FILESYSTEM:
                continue
            path = Path(resource.location).resolve()
            if path != root and root not in path.parents:
                return False
        return True

    def verify_rollback(
        self,
        intent: ActionIntent,
        before_state: MockConnectorState,
        before: SandboxStateSnapshot,
        verify_rollback: bool,
    ) -> SandboxRollbackVerification:
        if not verify_rollback:
            return SandboxRollbackVerification(
                attempted=False,
                verified=False,
                before_hash=before.connector_state_hash,
                message="Rollback verification was skipped.",
            )
        self.connector_registry.state.email_messages = before_state.email_messages
        self.connector_registry.state.github_repositories = before_state.github_repositories
        self.connector_registry.state.postgres_tables = before_state.postgres_tables
        self.connector_registry.state.filesystem_files = before_state.filesystem_files
        self.connector_registry.state.hr_records = before_state.hr_records
        self.connector_registry.state.finance_records = before_state.finance_records
        self.connector_registry.state.tickets = before_state.tickets
        self.connector_registry.state.cloud_resources = before_state.cloud_resources
        self.connector_registry.state.shell_transcript = before_state.shell_transcript
        self.materialize_filesystem_resource(intent)
        after_hash = self.connector_registry.state.stable_hash()
        after_manifest = filesystem_manifest(self.registry.root)
        filesystem_restored = after_manifest == before.filesystem_manifest
        verified = after_hash == before.connector_state_hash and filesystem_restored
        return SandboxRollbackVerification(
            attempted=True,
            verified=verified,
            before_hash=before.connector_state_hash,
            after_rollback_hash=after_hash,
            message=(
                "Rollback restored connector and materialized sandbox state."
                if verified
                else "Rollback verification failed."
            ),
        )


def capture_snapshot(
    registry: SandboxResourceRegistry,
    state: MockConnectorState,
) -> SandboxStateSnapshot:
    return SandboxStateSnapshot(
        connector_state_hash=state.stable_hash(),
        registry_hash=registry.stable_hash(),
        filesystem_manifest=filesystem_manifest(registry.root),
        shell_transcript_count=len(state.shell_transcript),
        summary={
            "email_messages": len(state.email_messages),
            "github_resources": len(state.github_repositories),
            "postgres_tables": len(state.postgres_tables),
            "filesystem_files": len(state.filesystem_files),
            "hr_records": len(state.hr_records),
            "finance_records": len(state.finance_records),
            "tickets": len(state.tickets),
            "cloud_resources": len(state.cloud_resources),
        },
    )


def filesystem_manifest(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    manifest: dict[str, str] = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        manifest[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return manifest


def replay_status_from_execution(
    execution: ConnectorExecutionResult,
    rollback: SandboxRollbackVerification,
) -> SandboxReplayStatus:
    if execution.status is ConnectorExecutionStatus.BLOCKED:
        return SandboxReplayStatus.BLOCKED
    if execution.status is ConnectorExecutionStatus.FAILED:
        return SandboxReplayStatus.FAILED
    if rollback.attempted and rollback.verified:
        return SandboxReplayStatus.ROLLED_BACK
    return SandboxReplayStatus.SUCCEEDED


def state_diffs(before: SandboxStateSnapshot, after: SandboxStateSnapshot) -> tuple[str, ...]:
    diffs: list[str] = []
    if before.connector_state_hash != after.connector_state_hash:
        diffs.append("connector_state_changed")
    if before.registry_hash != after.registry_hash:
        diffs.append("registry_changed")
    if before.filesystem_manifest != after.filesystem_manifest:
        diffs.append("filesystem_manifest_changed")
    if before.shell_transcript_count != after.shell_transcript_count:
        diffs.append("shell_transcript_changed")
    return tuple(diffs)


def stable_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def safe_resource_name(resource_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", resource_id).strip("_") or "resource"
