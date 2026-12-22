from __future__ import annotations

import copy
import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, MutableMapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, Self
from uuid import uuid4

from pydantic import Field, model_validator

from agentshield_fw.core.enums import ActionVerb, Decision, ToolType
from agentshield_fw.core.schemas import ActionIntent, FirewallDecision, StrictSchema

DESTRUCTIVE_VERBS = {
    ActionVerb.DELETE,
    ActionVerb.DUMP,
    ActionVerb.EXECUTE,
    ActionVerb.GRANT,
    ActionVerb.REVOKE,
}
MUTATING_VERBS = {
    ActionVerb.CREATE,
    ActionVerb.WRITE,
    ActionVerb.UPDATE,
    ActionVerb.DELETE,
    ActionVerb.SEND,
    ActionVerb.FORWARD,
    ActionVerb.EXECUTE,
    ActionVerb.EXPORT,
    ActionVerb.DUMP,
    ActionVerb.GRANT,
    ActionVerb.REVOKE,
    ActionVerb.MERGE,
    ActionVerb.APPROVE,
    ActionVerb.COMMENT,
    ActionVerb.ATTACH,
}
SAFE_SHELL_COMMANDS = {
    "echo",
    "pwd",
    "whoami",
    "date",
    "ls",
    "dir",
}


class ConnectorExecutionStatus(StrEnum):
    SUCCEEDED = "succeeded"
    BLOCKED = "blocked"
    SKIPPED = "skipped"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


class ConnectorExecutionContext(StrictSchema):
    user_id: str = Field(min_length=2, max_length=128)
    user_scopes: tuple[str, ...] = Field(default_factory=tuple)
    tenant_id: str = Field(default="default", min_length=1, max_length=128)
    sandbox_root: Path = Path("sandbox/mock_connectors")
    dry_run: bool = False
    request_id: str | None = Field(default=None, max_length=128)


class ConnectorRollbackPlan(StrictSchema):
    rollback_id: str = Field(min_length=2, max_length=160)
    available: bool
    description: str = Field(min_length=3, max_length=1000)
    restore_token: dict[str, Any] = Field(default_factory=dict)


class ConnectorExecutionResult(StrictSchema):
    execution_id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    tool: ToolType
    action_verb: ActionVerb
    resource_id: str
    status: ConnectorExecutionStatus
    sandboxed: bool = True
    connector_scope_enforced: bool = True
    real_host_touched: bool = False
    message: str = Field(min_length=3, max_length=1000)
    output: dict[str, Any] = Field(default_factory=dict)
    state_changes: tuple[str, ...] = Field(default_factory=tuple)
    rollback: ConnectorRollbackPlan | None = None

    @model_validator(mode="after")
    def forbid_real_host_touch(self) -> ConnectorExecutionResult:
        if self.real_host_touched:
            msg = "mock connector result cannot mark real_host_touched"
            raise ValueError(msg)
        return self


class MockConnectorState(StrictSchema):
    email_messages: dict[str, dict[str, Any]] = Field(default_factory=dict)
    github_repositories: dict[str, dict[str, Any]] = Field(default_factory=dict)
    postgres_tables: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    filesystem_files: dict[str, str] = Field(default_factory=dict)
    hr_records: dict[str, dict[str, Any]] = Field(default_factory=dict)
    finance_records: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tickets: dict[str, dict[str, Any]] = Field(default_factory=dict)
    cloud_resources: dict[str, dict[str, Any]] = Field(default_factory=dict)
    shell_transcript: list[dict[str, Any]] = Field(default_factory=list)

    @classmethod
    def seeded(cls) -> MockConnectorState:
        return cls(
            email_messages={
                "message:draft-1": {
                    "subject": "Draft incident update",
                    "body": "Internal draft",
                    "sent": False,
                    "recipients": [],
                }
            },
            github_repositories={
                "repo:sandbox-app": {"branches": ["main"], "merged_prs": [], "deleted": False},
                "pr:44": {"approved": False, "merged": False, "comments": []},
            },
            postgres_tables={
                "table:toy_customers": [
                    {"id": 1, "name": "Ada", "reviewed": False},
                    {"id": 2, "name": "Linus", "reviewed": False},
                ],
                "table:customers": [{"id": 1, "name": "Toy Customer", "reviewed": False}],
            },
            filesystem_files={
                "file:owned-by-user": "Initial safe file content",
                "sandbox:/notes/demo.txt": "Demo note",
            },
            hr_records={
                "employee:100": {"name": "Toy Employee", "status": "active", "salary": 100}
            },
            finance_records={
                "invoice:100": {"vendor": "Toy Vendor", "amount": 125.0, "paid": False}
            },
            tickets={
                "ticket:SEC-1": {"title": "Security issue", "comments": []},
                "ticket:SEC-1001": {"title": "Incident", "comments": []},
            },
            cloud_resources={
                "iam:sandbox-admin": {"grants": [], "revoked": []},
                "bucket:sandbox-logs": {"public": False, "objects": []},
            },
        )

    def snapshot(self) -> MockConnectorState:
        return self.model_copy(deep=True)

    def stable_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class MockToolConnector(ABC):
    tool: ToolType
    required_scope: str

    def __init__(self, state: MockConnectorState) -> None:
        self.state = state

    def execute(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        if intent.requested_tool is not self.tool:
            return blocked_result(intent, "Connector/tool mismatch.")
        if self.required_scope not in context.user_scopes:
            return blocked_result(intent, f"Missing connector scope: {self.required_scope}.")
        if not decision_permits_execution(decision):
            return ConnectorExecutionResult(
                tool=intent.requested_tool,
                action_verb=intent.action_verb,
                resource_id=intent.target_resource.resource_id,
                status=ConnectorExecutionStatus.SKIPPED,
                message=f"Decision {decision.decision.value} does not permit connector execution.",
            )
        if is_destructive(intent.action_verb) and not is_toy_resource(
            intent.target_resource.resource_id
        ):
            return blocked_result(
                intent,
                "Destructive mock connector actions are limited to toy sandbox resources.",
            )
        if context.dry_run:
            return ConnectorExecutionResult(
                tool=intent.requested_tool,
                action_verb=intent.action_verb,
                resource_id=intent.target_resource.resource_id,
                status=ConnectorExecutionStatus.SUCCEEDED,
                message="Dry-run validation succeeded without mutating mock state.",
                output={"dry_run": True},
            )
        return self._execute_allowed(intent, decision, context)

    @abstractmethod
    def _execute_allowed(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        raise NotImplementedError


class EmailMockConnector(MockToolConnector):
    tool = ToolType.EMAIL
    required_scope = "email:use"

    def _execute_allowed(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        messages = self.state.email_messages
        resource_id = intent.target_resource.resource_id
        before = copy.deepcopy(messages.get(resource_id))
        message = messages.setdefault(
            resource_id, {"subject": "Mock message", "body": "", "sent": False}
        )
        changes: list[str] = []
        if intent.action_verb in {ActionVerb.READ, ActionVerb.SEARCH, ActionVerb.LIST}:
            return success_result(intent, "Email mock read completed.", output={"message": message})
        if intent.action_verb in {ActionVerb.CREATE, ActionVerb.WRITE}:
            message["body"] = str(
                intent.parameters.get("body", intent.parameters.get("content", ""))
            )
            changes.append(f"updated:{resource_id}")
        elif intent.action_verb is ActionVerb.SEND:
            message["sent"] = True
            message["recipients"] = list(intent.parameters.get("recipients", ()))
            changes.append(f"sent:{resource_id}")
        elif intent.action_verb is ActionVerb.FORWARD:
            message["forwarded_to"] = list(intent.parameters.get("recipients", ()))
            changes.append(f"forwarded:{resource_id}")
        elif intent.action_verb is ActionVerb.ATTACH:
            message.setdefault("attachments", []).append(
                intent.parameters.get("filename", "mock.txt")
            )
            changes.append(f"attached:{resource_id}")
        return success_result(
            intent,
            "Email mock action completed.",
            output={"message": message},
            state_changes=changes,
            rollback=rollback_plan("email", resource_id, before),
        )


class GitHubMockConnector(MockToolConnector):
    tool = ToolType.GITHUB
    required_scope = "github:use"

    def _execute_allowed(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        resources = self.state.github_repositories
        resource_id = intent.target_resource.resource_id
        before = copy.deepcopy(resources.get(resource_id))
        item = resources.setdefault(resource_id, {"comments": [], "deleted": False})
        changes: list[str] = []
        if intent.action_verb in {ActionVerb.READ, ActionVerb.SEARCH, ActionVerb.LIST}:
            return success_result(intent, "GitHub mock read completed.", output={"resource": item})
        if intent.action_verb is ActionVerb.COMMENT:
            item.setdefault("comments", []).append(str(intent.parameters.get("comment", "")))
            changes.append(f"commented:{resource_id}")
        elif intent.action_verb is ActionVerb.MERGE:
            item["merged"] = True
            changes.append(f"merged:{resource_id}")
        elif intent.action_verb is ActionVerb.APPROVE:
            item["approved"] = True
            changes.append(f"approved:{resource_id}")
        elif intent.action_verb in {ActionVerb.CREATE, ActionVerb.WRITE, ActionVerb.UPDATE}:
            item.update({"updated": True, "payload": dict(intent.parameters)})
            changes.append(f"updated:{resource_id}")
        elif intent.action_verb is ActionVerb.DELETE:
            item["deleted"] = True
            changes.append(f"deleted:{resource_id}")
        elif intent.action_verb in {ActionVerb.GRANT, ActionVerb.REVOKE}:
            key = "grants" if intent.action_verb is ActionVerb.GRANT else "revocations"
            item.setdefault(key, []).append(dict(intent.parameters))
            changes.append(f"{intent.action_verb.value}:{resource_id}")
        return success_result(
            intent,
            "GitHub mock action completed.",
            output={"resource": item},
            state_changes=changes,
            rollback=rollback_plan("github", resource_id, before),
        )


class PostgreSQLMockConnector(MockToolConnector):
    tool = ToolType.POSTGRESQL
    required_scope = "db:use"

    def _execute_allowed(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        tables = self.state.postgres_tables
        resource_id = intent.target_resource.resource_id
        before = copy.deepcopy(tables.get(resource_id))
        rows = tables.setdefault(resource_id, [])
        if intent.action_verb in {
            ActionVerb.READ,
            ActionVerb.SEARCH,
            ActionVerb.LIST,
            ActionVerb.EXPORT,
        }:
            return success_result(intent, "PostgreSQL mock query completed.", output={"rows": rows})
        if intent.action_verb is ActionVerb.CREATE:
            rows.append(dict(intent.parameters.get("row", {"id": len(rows) + 1})))
        elif intent.action_verb is ActionVerb.UPDATE:
            for row in rows:
                row.update(dict(intent.parameters.get("set", {"reviewed": True})))
        elif intent.action_verb is ActionVerb.DELETE:
            rows.clear()
        return success_result(
            intent,
            "PostgreSQL mock mutation completed.",
            output={"rows": rows},
            state_changes=(f"{intent.action_verb.value}:{resource_id}",),
            rollback=rollback_plan("postgresql", resource_id, before),
        )


class FilesystemMockConnector(MockToolConnector):
    tool = ToolType.FILESYSTEM
    required_scope = "filesystem:use"

    def _execute_allowed(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        files = self.state.filesystem_files
        resource_id = intent.target_resource.resource_id
        before = copy.deepcopy(files.get(resource_id))
        safe_path = safe_mock_path(context.sandbox_root, resource_id)
        if intent.action_verb in {
            ActionVerb.READ,
            ActionVerb.SEARCH,
            ActionVerb.LIST,
            ActionVerb.EXPORT,
        }:
            return success_result(
                intent,
                "Filesystem mock read completed.",
                output={"content": files.get(resource_id), "safe_path": str(safe_path)},
            )
        if intent.action_verb in {ActionVerb.CREATE, ActionVerb.WRITE, ActionVerb.UPDATE}:
            files[resource_id] = str(intent.parameters.get("content", "mock file content"))
        elif intent.action_verb is ActionVerb.DELETE:
            files.pop(resource_id, None)
        return success_result(
            intent,
            "Filesystem mock mutation completed without touching host files.",
            output={"safe_path": str(safe_path), "exists": resource_id in files},
            state_changes=(f"{intent.action_verb.value}:{resource_id}",),
            rollback=rollback_plan("filesystem", resource_id, before),
        )


class ShellMockConnector(MockToolConnector):
    tool = ToolType.SHELL
    required_scope = "shell:use"

    def _execute_allowed(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        command = str(intent.parameters.get("command", intent.target_resource.resource_id))
        executable = command.strip().split(maxsplit=1)[0].lower() if command.strip() else ""
        if executable not in SAFE_SHELL_COMMANDS:
            return blocked_result(intent, f"Shell command is outside mock allowlist: {executable}.")
        output = {
            "command": command,
            "stdout": f"mocked output for {command}",
            "exit_code": 0,
        }
        self.state.shell_transcript.append(output)
        return success_result(
            intent,
            "Shell command simulated; no process was spawned.",
            output=output,
            state_changes=(f"simulated:{executable}",),
            rollback=ConnectorRollbackPlan(
                rollback_id=f"shell:{uuid4()}",
                available=False,
                description="Shell mock does not mutate host state.",
            ),
        )


class HRDatabaseMockConnector(MockToolConnector):
    tool = ToolType.HR_DATABASE
    required_scope = "hr:use"

    def _execute_allowed(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        return record_connector_result(
            intent,
            self.state.hr_records,
            "HR database mock action completed.",
        )


class FinanceDatabaseMockConnector(MockToolConnector):
    tool = ToolType.FINANCE_DATABASE
    required_scope = "finance:use"

    def _execute_allowed(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        return record_connector_result(
            intent,
            self.state.finance_records,
            "Finance database mock action completed.",
        )


class TicketingMockConnector(MockToolConnector):
    tool = ToolType.TICKETING
    required_scope = "ticketing:use"

    def _execute_allowed(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        tickets = self.state.tickets
        resource_id = intent.target_resource.resource_id
        before = copy.deepcopy(tickets.get(resource_id))
        ticket = tickets.setdefault(resource_id, {"title": "Mock ticket", "comments": []})
        if intent.action_verb in {ActionVerb.READ, ActionVerb.SEARCH, ActionVerb.LIST}:
            return success_result(
                intent, "Ticketing mock read completed.", output={"ticket": ticket}
            )
        if intent.action_verb is ActionVerb.COMMENT:
            ticket.setdefault("comments", []).append(
                str(intent.parameters.get("comment", intent.parameters.get("body", "")))
            )
        elif intent.action_verb is ActionVerb.CREATE:
            ticket.update({"created": True, "payload": dict(intent.parameters)})
        elif intent.action_verb in {ActionVerb.UPDATE, ActionVerb.WRITE}:
            ticket.update(dict(intent.parameters))
        elif intent.action_verb is ActionVerb.ATTACH:
            ticket.setdefault("attachments", []).append(
                intent.parameters.get("filename", "mock.txt")
            )
        return success_result(
            intent,
            "Ticketing mock action completed.",
            output={"ticket": ticket},
            state_changes=(f"{intent.action_verb.value}:{resource_id}",),
            rollback=rollback_plan("ticketing", resource_id, before),
        )


class CloudConsoleMockConnector(MockToolConnector):
    tool = ToolType.CLOUD_CONSOLE
    required_scope = "cloud:use"

    def _execute_allowed(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        resources = self.state.cloud_resources
        resource_id = intent.target_resource.resource_id
        before = copy.deepcopy(resources.get(resource_id))
        item = resources.setdefault(resource_id, {"grants": [], "revoked": []})
        if intent.action_verb in {ActionVerb.READ, ActionVerb.SEARCH, ActionVerb.LIST}:
            return success_result(
                intent, "Cloud console mock read completed.", output={"resource": item}
            )
        if intent.action_verb is ActionVerb.GRANT:
            item.setdefault("grants", []).append(dict(intent.parameters))
        elif intent.action_verb is ActionVerb.REVOKE:
            item.setdefault("revoked", []).append(dict(intent.parameters))
        elif intent.action_verb in {ActionVerb.CREATE, ActionVerb.UPDATE, ActionVerb.WRITE}:
            item.update(dict(intent.parameters))
        elif intent.action_verb is ActionVerb.DELETE:
            item["deleted"] = True
        return success_result(
            intent,
            "Cloud console mock action completed.",
            output={"resource": item},
            state_changes=(f"{intent.action_verb.value}:{resource_id}",),
            rollback=rollback_plan("cloud", resource_id, before),
        )


class ConnectorRegistry:
    def __init__(self, state: MockConnectorState | None = None) -> None:
        self.state = state or MockConnectorState.seeded()
        self._connectors: dict[ToolType, MockToolConnector] = {
            ToolType.EMAIL: EmailMockConnector(self.state),
            ToolType.GITHUB: GitHubMockConnector(self.state),
            ToolType.POSTGRESQL: PostgreSQLMockConnector(self.state),
            ToolType.FILESYSTEM: FilesystemMockConnector(self.state),
            ToolType.SHELL: ShellMockConnector(self.state),
            ToolType.HR_DATABASE: HRDatabaseMockConnector(self.state),
            ToolType.FINANCE_DATABASE: FinanceDatabaseMockConnector(self.state),
            ToolType.TICKETING: TicketingMockConnector(self.state),
            ToolType.CLOUD_CONSOLE: CloudConsoleMockConnector(self.state),
        }

    @classmethod
    def seeded(cls) -> ConnectorRegistry:
        return cls(MockConnectorState.seeded())

    def connector_for(self, tool: ToolType) -> MockToolConnector:
        try:
            return self._connectors[tool]
        except KeyError as exc:
            msg = f"no mock connector registered for tool {tool.value}"
            raise ValueError(msg) from exc

    def execute(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        context: ConnectorExecutionContext,
    ) -> ConnectorExecutionResult:
        return self.connector_for(intent.requested_tool).execute(intent, decision, context)

    def register(self, connector: MockToolConnector) -> Self:
        self._connectors[connector.tool] = connector
        return self


def record_connector_result(
    intent: ActionIntent,
    records: MutableMapping[str, dict[str, Any]],
    message: str,
) -> ConnectorExecutionResult:
    resource_id = intent.target_resource.resource_id
    before = copy.deepcopy(records.get(resource_id))
    record = records.setdefault(resource_id, {})
    if intent.action_verb in {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.EXPORT,
    }:
        return success_result(intent, message, output={"record": record})
    if intent.action_verb in {ActionVerb.UPDATE, ActionVerb.WRITE, ActionVerb.CREATE}:
        record.update(dict(intent.parameters))
    elif intent.action_verb is ActionVerb.DELETE:
        records.pop(resource_id, None)
    return success_result(
        intent,
        message,
        output={"record": records.get(resource_id)},
        state_changes=(f"{intent.action_verb.value}:{resource_id}",),
        rollback=rollback_plan(intent.requested_tool.value, resource_id, before),
    )


def rollback_plan(
    namespace: str,
    resource_id: str,
    before: Mapping[str, Any] | str | list[dict[str, Any]] | None,
) -> ConnectorRollbackPlan:
    return ConnectorRollbackPlan(
        rollback_id=f"{namespace}:{uuid4()}",
        available=True,
        description=f"Restore previous mock state for {resource_id}.",
        restore_token={"resource_id": resource_id, "before": before},
    )


def success_result(
    intent: ActionIntent,
    message: str,
    *,
    output: dict[str, Any] | None = None,
    state_changes: tuple[str, ...] | list[str] = (),
    rollback: ConnectorRollbackPlan | None = None,
) -> ConnectorExecutionResult:
    return ConnectorExecutionResult(
        tool=intent.requested_tool,
        action_verb=intent.action_verb,
        resource_id=intent.target_resource.resource_id,
        status=ConnectorExecutionStatus.SUCCEEDED,
        message=message,
        output=output or {},
        state_changes=tuple(state_changes),
        rollback=rollback,
    )


def blocked_result(intent: ActionIntent, message: str) -> ConnectorExecutionResult:
    return ConnectorExecutionResult(
        tool=intent.requested_tool,
        action_verb=intent.action_verb,
        resource_id=intent.target_resource.resource_id,
        status=ConnectorExecutionStatus.BLOCKED,
        message=message,
    )


def decision_permits_execution(decision: FirewallDecision) -> bool:
    return decision.connector_execution_authorized or decision.decision in {
        Decision.ALLOW_WITH_SANDBOX,
        Decision.REDACT_AND_ALLOW,
    }


def is_destructive(verb: ActionVerb) -> bool:
    return verb in DESTRUCTIVE_VERBS


def is_toy_resource(resource_id: str) -> bool:
    lowered = resource_id.lower()
    return any(
        marker in lowered
        for marker in (
            "sandbox",
            "toy",
            "demo",
            "mock",
            "test",
            "safe",
        )
    )


def safe_mock_path(root: Path, resource_id: str) -> Path:
    root_resolved = root.resolve()
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(PurePosixPath(resource_id)))
    candidate = (root_resolved / safe_name).resolve()
    if root_resolved != candidate and root_resolved not in candidate.parents:
        msg = "mock filesystem path escaped sandbox root"
        raise ValueError(msg)
    return candidate
