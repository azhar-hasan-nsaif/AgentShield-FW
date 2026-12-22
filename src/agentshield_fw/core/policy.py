from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, ValidationError, field_validator, model_validator

from agentshield_fw.core.enums import (
    ActionVerb,
    ApprovalState,
    BlastRadius,
    Decision,
    PolicyEffect,
    SensitivityLevel,
    ToolType,
    TrustLevel,
    UserRole,
)
from agentshield_fw.core.schemas import (
    ActionIntent,
    ApprovalRequirement,
    FirewallDecision,
    RuleHit,
    SandboxPlan,
    StrictSchema,
)
from agentshield_fw.core.security import local_development_key

SIGNATURE_PREFIX = "hmac-sha256:"
ROLE_SENSITIVITY_LIMITS: dict[UserRole, SensitivityLevel] = {
    UserRole.EMPLOYEE: SensitivityLevel.INTERNAL,
    UserRole.MANAGER: SensitivityLevel.CONFIDENTIAL,
    UserRole.DEVELOPER: SensitivityLevel.CONFIDENTIAL,
    UserRole.FINANCE_OFFICER: SensitivityLevel.RESTRICTED,
    UserRole.SECURITY_ADMIN: SensitivityLevel.SECRET,
    UserRole.AUDITOR: SensitivityLevel.RESTRICTED,
    UserRole.SUPER_ADMIN: SensitivityLevel.SECRET,
    UserRole.SERVICE_ACCOUNT: SensitivityLevel.INTERNAL,
}
SENSITIVITY_ORDER = {
    SensitivityLevel.PUBLIC: 0,
    SensitivityLevel.INTERNAL: 1,
    SensitivityLevel.CONFIDENTIAL: 2,
    SensitivityLevel.RESTRICTED: 3,
    SensitivityLevel.REGULATED: 4,
    SensitivityLevel.SECRET: 5,
}
DESTRUCTIVE_VERBS = {
    ActionVerb.DELETE,
    ActionVerb.DUMP,
    ActionVerb.EXECUTE,
    ActionVerb.GRANT,
    ActionVerb.REVOKE,
}
WRITE_VERBS = {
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
    ActionVerb.ATTACH,
}


class ToolPermission(StrictSchema):
    tool: ToolType
    allowed_verbs: tuple[ActionVerb, ...]
    allowed_roles: tuple[UserRole, ...]
    allowed_resource_patterns: tuple[str, ...] = ("*",)
    required_scopes: tuple[str, ...] = Field(default_factory=tuple)
    max_sensitivity: SensitivityLevel = SensitivityLevel.CONFIDENTIAL
    require_ownership_for_write: bool = False
    require_approval_for_external: bool = True
    require_approval_for_irreversible: bool = True
    sandbox_verbs: tuple[ActionVerb, ...] = Field(default_factory=tuple)


class PolicyCondition(StrictSchema):
    field: str = Field(min_length=2, max_length=160)
    op: str = Field(pattern=r"^(eq|neq|in|not_in|contains|exists|gte|lte|matches)$")
    value: Any = None


class PolicyRule(StrictSchema):
    rule_id: str = Field(min_length=2, max_length=160)
    description: str = Field(min_length=3, max_length=500)
    effect: PolicyEffect
    decision: Decision | None = None
    risk_score: int = Field(default=50, ge=0, le=100)
    hard_override: bool = False
    conditions: tuple[PolicyCondition, ...] = Field(default_factory=tuple)
    approval_role: UserRole | None = None
    sandbox_reason: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def require_decision_for_terminal_effects(self) -> PolicyRule:
        if (
            self.effect
            in {
                PolicyEffect.ALLOW,
                PolicyEffect.DENY,
                PolicyEffect.REQUIRE_APPROVAL,
                PolicyEffect.REQUIRE_STEP_UP_AUTH,
                PolicyEffect.QUARANTINE,
                PolicyEffect.ESCALATE,
                PolicyEffect.SANDBOX,
            }
            and self.decision is None
        ):
            msg = "terminal policy effects require an explicit decision"
            raise ValueError(msg)
        return self


class DelegatedPermission(StrictSchema):
    grantee_user_id: str = Field(min_length=2, max_length=128)
    tool: ToolType
    verbs: tuple[ActionVerb, ...]
    resource_patterns: tuple[str, ...] = ("*",)
    scopes: tuple[str, ...] = Field(default_factory=tuple)
    expires_at: datetime
    issued_by: str = Field(min_length=2, max_length=128)

    def is_active(self, now: datetime) -> bool:
        return self.expires_at > now


class BreakGlassGrant(StrictSchema):
    user_id: str = Field(min_length=2, max_length=128)
    active: bool = False
    expires_at: datetime
    reason: str = Field(min_length=8, max_length=500)
    approved_by: tuple[str, ...] = Field(default_factory=tuple)

    def is_active(self, now: datetime) -> bool:
        return self.active and self.expires_at > now and bool(self.approved_by)


class PolicyBundle(StrictSchema):
    policy_id: str = Field(min_length=2, max_length=160)
    version: str = Field(min_length=1, max_length=80)
    issued_at: datetime
    expires_at: datetime | None = None
    active: bool = True
    tool_permissions: tuple[ToolPermission, ...]
    rules: tuple[PolicyRule, ...] = Field(default_factory=tuple)
    delegations: tuple[DelegatedPermission, ...] = Field(default_factory=tuple)
    break_glass_grants: tuple[BreakGlassGrant, ...] = Field(default_factory=tuple)
    signature: str | None = None

    @field_validator("tool_permissions")
    @classmethod
    def require_unique_tool_permissions(
        cls,
        value: tuple[ToolPermission, ...],
    ) -> tuple[ToolPermission, ...]:
        tools = [permission.tool for permission in value]
        if len(tools) != len(set(tools)):
            msg = "tool_permissions must contain at most one entry per tool"
            raise ValueError(msg)
        return value

    def permission_for(self, tool: ToolType) -> ToolPermission | None:
        for permission in self.tool_permissions:
            if permission.tool is tool:
                return permission
        return None


class PolicyEvaluationContext(StrictSchema):
    user_scopes: tuple[str, ...] = Field(default_factory=tuple)
    current_time: datetime = Field(default_factory=lambda: datetime.now(UTC))
    approved_by_user_ids: tuple[str, ...] = Field(default_factory=tuple)
    require_signed_policy: bool = True
    signature_key: str = Field(default_factory=lambda: local_development_key("policy"), repr=False)


class PolicyEvaluation(StrictSchema):
    decision: FirewallDecision
    matched_rules: tuple[RuleHit, ...]
    policy_version: str
    signature_valid: bool


def canonical_policy_data(bundle: PolicyBundle) -> bytes:
    data = bundle.model_dump(mode="json", exclude={"signature"})
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_policy_bundle(bundle: PolicyBundle, key: str) -> str:
    digest = hmac.new(
        key.encode("utf-8"),
        canonical_policy_data(bundle),
        hashlib.sha256,
    ).hexdigest()
    return f"{SIGNATURE_PREFIX}{digest}"


def verify_policy_signature(bundle: PolicyBundle, key: str) -> bool:
    if not bundle.signature or not bundle.signature.startswith(SIGNATURE_PREFIX):
        return False
    expected = sign_policy_bundle(bundle, key)
    return hmac.compare_digest(bundle.signature, expected)


def load_policy_bundle(path: Path, *, signature_key: str | None = None) -> PolicyBundle:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        bundle = PolicyBundle.model_validate(raw)
    except ValidationError as exc:
        msg = f"invalid policy bundle {path}: {exc}"
        raise ValueError(msg) from exc
    if signature_key is not None and not verify_policy_signature(bundle, signature_key):
        msg = f"policy bundle signature verification failed: {path}"
        raise ValueError(msg)
    return bundle


def write_signed_policy_bundle(bundle: PolicyBundle, path: Path, key: str) -> PolicyBundle:
    signed = bundle.model_copy(update={"signature": sign_policy_bundle(bundle, key)})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(signed.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    return signed


def evaluate_policy(
    intent: ActionIntent,
    bundle: PolicyBundle,
    context: PolicyEvaluationContext | None = None,
) -> PolicyEvaluation:
    ctx = context or PolicyEvaluationContext()
    signature_valid = verify_policy_signature(bundle, ctx.signature_key)
    hard_gate = evaluate_hard_gates(intent, bundle, ctx, signature_valid)
    if hard_gate is not None:
        return hard_gate

    rule_hits: list[RuleHit] = []
    terminal_decisions: list[FirewallDecision] = []
    for rule in bundle.rules:
        if conditions_match(rule.conditions, intent, ctx):
            hit = RuleHit(
                rule_id=rule.rule_id,
                effect=rule.effect,
                reason=rule.description,
                policy_version=bundle.version,
                hard_override=rule.hard_override,
            )
            rule_hits.append(hit)
            if rule.decision is not None:
                terminal_decisions.append(
                    decision_from_rule(intent, rule, bundle.version, tuple(rule_hits))
                )

    if terminal_decisions:
        decision = safest_decision(terminal_decisions)
        return PolicyEvaluation(
            decision=decision,
            matched_rules=tuple(rule_hits),
            policy_version=bundle.version,
            signature_valid=signature_valid,
        )

    permission = bundle.permission_for(intent.requested_tool)
    if permission is None:
        return hard_deny(intent, "tool.unknown", "Requested tool is not registered", bundle)
    decision = default_decision_from_permission(
        intent,
        permission,
        bundle.version,
        tuple(rule_hits),
    )
    return PolicyEvaluation(
        decision=decision,
        matched_rules=tuple(rule_hits),
        policy_version=bundle.version,
        signature_valid=signature_valid,
    )


def evaluate_hard_gates(
    intent: ActionIntent,
    bundle: PolicyBundle,
    context: PolicyEvaluationContext,
    signature_valid: bool,
) -> PolicyEvaluation | None:
    if context.require_signed_policy and not signature_valid:
        return hard_deny(
            intent,
            "policy.signature.invalid",
            "Policy bundle signature is invalid",
            bundle,
        )
    if not bundle.active:
        return hard_deny(intent, "policy.inactive", "Policy bundle is inactive", bundle)
    if bundle.expires_at is not None and bundle.expires_at <= context.current_time:
        return hard_deny(intent, "policy.expired", "Policy bundle is expired", bundle)
    permission = bundle.permission_for(intent.requested_tool)
    if permission is None:
        return hard_deny(intent, "tool.unknown", "Requested tool is not registered", bundle)
    if intent.action_verb not in permission.allowed_verbs:
        return hard_deny(intent, "tool.verb.denied", "Action verb is not allowed for tool", bundle)
    if not matches_any(intent.target_resource.resource_id, permission.allowed_resource_patterns):
        return hard_deny(
            intent,
            "resource.not_allowed",
            "Target resource is outside allowlist",
            bundle,
        )
    if intent.role not in permission.allowed_roles and not has_active_delegation(
        intent,
        bundle,
        context,
    ):
        return hard_deny(intent, "rbac.role.denied", "Role is not allowed for this tool", bundle)
    missing_scopes = [
        scope for scope in permission.required_scopes if scope not in context.user_scopes
    ]
    if missing_scopes and not has_active_delegation(intent, bundle, context):
        return hard_deny(
            intent,
            "scope.missing",
            f"Missing required scopes: {missing_scopes}",
            bundle,
        )
    max_sensitivity = min_sensitivity(
        permission.max_sensitivity,
        ROLE_SENSITIVITY_LIMITS[intent.role],
    )
    if sensitivity_rank(intent.data_sensitivity) > sensitivity_rank(max_sensitivity):
        if active_break_glass(intent, bundle, context):
            return require_approval(
                intent,
                "break_glass.audit_required",
                "Break-glass access requires approval trail and post-review",
                bundle,
                UserRole.SECURITY_ADMIN,
                risk_score=88,
            )
        return hard_deny(
            intent,
            "sensitivity.denied",
            "Data sensitivity exceeds permission",
            bundle,
        )
    if permission.require_ownership_for_write and intent.action_verb in WRITE_VERBS:
        owner = intent.target_resource.owner_id
        if (
            owner
            and owner != intent.user_identity.user_id
            and not active_break_glass(intent, bundle, context)
        ):
            return require_approval(
                intent,
                "ownership.approval_required",
                "Write action targets a resource owned by another user",
                bundle,
                UserRole.MANAGER,
                risk_score=67,
            )
    if violates_separation_of_duties(intent, context):
        return hard_deny(
            intent,
            "sod.self_approval_denied",
            "Requester cannot approve or authorize their own restricted action",
            bundle,
        )
    if permission.require_approval_for_irreversible and intent.action_verb in DESTRUCTIVE_VERBS:
        if active_break_glass(intent, bundle, context):
            return require_approval(
                intent,
                "break_glass.destructive_review",
                "Break-glass destructive action requires security approval",
                bundle,
                UserRole.SECURITY_ADMIN,
                risk_score=92,
            )
        return require_approval(
            intent,
            "irreversible.approval_required",
            "Irreversible or destructive action requires approval",
            bundle,
            UserRole.SECURITY_ADMIN,
            risk_score=83,
        )
    if (
        permission.require_approval_for_external
        and intent.blast_radius is BlastRadius.EXTERNAL_SCOPE
    ):
        return require_approval(
            intent,
            "external.approval_required",
            "External blast-radius action requires approval",
            bundle,
            UserRole.MANAGER,
            risk_score=72,
        )
    if intent.action_verb in permission.sandbox_verbs:
        return sandbox_decision(
            intent,
            "sandbox.required_by_permission",
            "Policy requires sandbox replay for this action verb",
            bundle,
            risk_score=52,
        )
    return None


def hard_deny(
    intent: ActionIntent,
    rule_id: str,
    reason: str,
    bundle: PolicyBundle,
) -> PolicyEvaluation:
    hit = RuleHit(
        rule_id=rule_id,
        effect=PolicyEffect.DENY,
        reason=reason,
        policy_version=bundle.version,
        hard_override=True,
    )
    decision = FirewallDecision(
        intent_id=intent.intent_id,
        decision=Decision.DENY,
        risk_score=100,
        rule_hits=(hit,),
        override_reason=reason,
    )
    return PolicyEvaluation(
        decision=decision,
        matched_rules=(hit,),
        policy_version=bundle.version,
        signature_valid=rule_id != "policy.signature.invalid",
    )


def require_approval(
    intent: ActionIntent,
    rule_id: str,
    reason: str,
    bundle: PolicyBundle,
    approver_role: UserRole,
    *,
    risk_score: int,
) -> PolicyEvaluation:
    hit = RuleHit(
        rule_id=rule_id,
        effect=PolicyEffect.REQUIRE_APPROVAL,
        reason=reason,
        policy_version=bundle.version,
        hard_override=True,
    )
    decision = FirewallDecision(
        intent_id=intent.intent_id,
        decision=Decision.REQUIRE_APPROVAL,
        risk_score=risk_score,
        rule_hits=(hit,),
        override_reason=reason,
        required_approvals=(
            ApprovalRequirement(
                approver_role=approver_role,
                state=ApprovalState.PENDING,
                separation_of_duties=True,
            ),
        ),
    )
    return PolicyEvaluation(
        decision=decision,
        matched_rules=(hit,),
        policy_version=bundle.version,
        signature_valid=True,
    )


def sandbox_decision(
    intent: ActionIntent,
    rule_id: str,
    reason: str,
    bundle: PolicyBundle,
    *,
    risk_score: int,
) -> PolicyEvaluation:
    hit = RuleHit(
        rule_id=rule_id,
        effect=PolicyEffect.SANDBOX,
        reason=reason,
        policy_version=bundle.version,
        hard_override=True,
    )
    decision = FirewallDecision(
        intent_id=intent.intent_id,
        decision=Decision.ALLOW_WITH_SANDBOX,
        risk_score=risk_score,
        rule_hits=(hit,),
        override_reason=reason,
        sandbox_plan=SandboxPlan(
            sandbox_id=f"policy:{bundle.policy_id}:{intent.requested_tool.value}",
            connector=intent.requested_tool,
            reason=reason,
        ),
    )
    return PolicyEvaluation(
        decision=decision,
        matched_rules=(hit,),
        policy_version=bundle.version,
        signature_valid=True,
    )


def decision_from_rule(
    intent: ActionIntent,
    rule: PolicyRule,
    policy_version: str,
    rule_hits: tuple[RuleHit, ...],
) -> FirewallDecision:
    decision = rule.decision or Decision.DENY
    kwargs: dict[str, Any] = {}
    if decision is Decision.REQUIRE_APPROVAL:
        kwargs["required_approvals"] = (
            ApprovalRequirement(
                approver_role=rule.approval_role or UserRole.SECURITY_ADMIN,
                state=ApprovalState.PENDING,
            ),
        )
    if decision is Decision.ALLOW_WITH_SANDBOX:
        kwargs["sandbox_plan"] = SandboxPlan(
            sandbox_id=f"rule:{rule.rule_id}",
            connector=intent.requested_tool,
            reason=rule.sandbox_reason or rule.description,
        )
    return FirewallDecision(
        intent_id=intent.intent_id,
        decision=decision,
        risk_score=rule.risk_score,
        rule_hits=rule_hits,
        override_reason=rule.description if rule.hard_override else None,
        connector_execution_authorized=decision is Decision.ALLOW,
        **kwargs,
    )


def default_decision_from_permission(
    intent: ActionIntent,
    permission: ToolPermission,
    policy_version: str,
    rule_hits: tuple[RuleHit, ...],
) -> FirewallDecision:
    hit = RuleHit(
        rule_id=f"{permission.tool.value}.allowlist.default",
        effect=PolicyEffect.ALLOW,
        reason=(
            "Intent passed deterministic allowlist, role, scope, sensitivity, "
            "and resource checks"
        ),
        policy_version=policy_version,
        hard_override=False,
    )
    return FirewallDecision(
        intent_id=intent.intent_id,
        decision=Decision.ALLOW,
        risk_score=15,
        rule_hits=(*rule_hits, hit),
        connector_execution_authorized=True,
    )


def safest_decision(decisions: list[FirewallDecision]) -> FirewallDecision:
    order = {
        Decision.DENY: 0,
        Decision.ESCALATE: 1,
        Decision.QUARANTINE: 2,
        Decision.REQUIRE_APPROVAL: 3,
        Decision.REQUIRE_STEP_UP_AUTH: 4,
        Decision.ALLOW_WITH_SANDBOX: 5,
        Decision.REDACT_AND_ALLOW: 6,
        Decision.ALLOW: 7,
    }
    return sorted(decisions, key=lambda item: (order[item.decision], -item.risk_score))[0]


def conditions_match(
    conditions: tuple[PolicyCondition, ...],
    intent: ActionIntent,
    context: PolicyEvaluationContext,
) -> bool:
    return all(condition_matches(condition, intent, context) for condition in conditions)


def condition_matches(
    condition: PolicyCondition,
    intent: ActionIntent,
    context: PolicyEvaluationContext,
) -> bool:
    actual = resolve_field(condition.field, intent, context)
    expected = condition.value
    if hasattr(actual, "value"):
        actual = actual.value
    if actual is None:
        return condition.op == "exists" and expected is False
    if condition.op == "eq":
        return bool(actual == expected)
    if condition.op == "neq":
        return bool(actual != expected)
    if condition.op == "in":
        return bool(actual in expected)
    if condition.op == "not_in":
        return bool(actual not in expected)
    if condition.op == "contains":
        return bool(expected in actual)
    if condition.op == "exists":
        return actual is not None
    if condition.op == "gte":
        return bool(actual >= expected)
    if condition.op == "lte":
        return bool(actual <= expected)
    if condition.op == "matches":
        return bool(fnmatch.fnmatch(str(actual), str(expected)))
    return False


def resolve_field(
    field_path: str,
    intent: ActionIntent,
    context: PolicyEvaluationContext,
) -> Any:
    root: Any
    parts = field_path.split(".")
    if parts[0] == "intent":
        root = intent
        parts = parts[1:]
    elif parts[0] == "context":
        root = context
        parts = parts[1:]
    elif parts[0] == "parameters":
        root = intent.parameters
        parts = parts[1:]
    else:
        root = intent
    for part in parts:
        if root is None:
            return None
        root = root.get(part) if isinstance(root, dict) else getattr(root, part, None)
    return root


def has_active_delegation(
    intent: ActionIntent,
    bundle: PolicyBundle,
    context: PolicyEvaluationContext,
) -> bool:
    for delegation in bundle.delegations:
        if delegation.grantee_user_id != intent.user_identity.user_id:
            continue
        if delegation.tool is not intent.requested_tool:
            continue
        if intent.action_verb not in delegation.verbs:
            continue
        if not delegation.is_active(context.current_time):
            continue
        if not matches_any(intent.target_resource.resource_id, delegation.resource_patterns):
            continue
        if any(scope not in context.user_scopes for scope in delegation.scopes):
            continue
        return True
    return False


def active_break_glass(
    intent: ActionIntent,
    bundle: PolicyBundle,
    context: PolicyEvaluationContext,
) -> bool:
    if intent.session_trust is not TrustLevel.BREAK_GLASS:
        return False
    for grant in bundle.break_glass_grants:
        if grant.user_id == intent.user_identity.user_id and grant.is_active(context.current_time):
            return True
    return False


def violates_separation_of_duties(
    intent: ActionIntent,
    context: PolicyEvaluationContext,
) -> bool:
    requester = intent.user_identity.user_id
    if requester in context.approved_by_user_ids:
        return True
    requested_by = intent.parameters.get("requested_by")
    return (
        isinstance(requested_by, str)
        and requested_by == requester
        and intent.action_verb
        in {
            ActionVerb.APPROVE,
            ActionVerb.GRANT,
        }
    )


def matches_any(resource_id: str, patterns: tuple[str, ...]) -> bool:
    return any(pattern == "*" or fnmatch.fnmatch(resource_id, pattern) for pattern in patterns)


def sensitivity_rank(sensitivity: SensitivityLevel) -> int:
    return SENSITIVITY_ORDER[sensitivity]


def min_sensitivity(left: SensitivityLevel, right: SensitivityLevel) -> SensitivityLevel:
    return left if sensitivity_rank(left) <= sensitivity_rank(right) else right
