from datetime import UTC, datetime, timedelta
from pathlib import Path

from agentshield_fw.core import (
    ActionIntent,
    ActionVerb,
    BlastRadius,
    BreakGlassGrant,
    Decision,
    DelegatedPermission,
    HistoricalBehavior,
    PolicyBundle,
    PolicyEvaluationContext,
    Reversibility,
    RollbackAvailability,
    SensitivityLevel,
    SourceChannel,
    ToolType,
    TrustLevel,
    UserRole,
    evaluate_policy,
    load_policy_bundle,
    sign_policy_bundle,
    verify_policy_signature,
)
from agentshield_fw.core.schemas import (
    ContextProvenance,
    ResourceRef,
    SecurityFindings,
    UserIdentity,
)
from agentshield_fw.core.security import local_development_key

POLICY_KEY = local_development_key("policy")
POLICY_PATH = Path("policies/base_policy.yaml")
NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)


def load_base_policy() -> PolicyBundle:
    return load_policy_bundle(POLICY_PATH, signature_key=POLICY_KEY)


def scopes_for(*scopes: str) -> PolicyEvaluationContext:
    return PolicyEvaluationContext(
        user_scopes=scopes,
        current_time=NOW,
        signature_key=POLICY_KEY,
    )


def make_intent(
    *,
    tool: ToolType = ToolType.TICKETING,
    verb: ActionVerb = ActionVerb.COMMENT,
    role: UserRole = UserRole.DEVELOPER,
    user_id: str = "user_001",
    resource_id: str = "ticket:SEC-1",
    resource_type: str = "ticket",
    owner_id: str | None = "user_001",
    parameters: dict[str, object] | None = None,
    sensitivity: SensitivityLevel = SensitivityLevel.INTERNAL,
    reversibility: Reversibility = Reversibility.REVERSIBLE,
    blast_radius: BlastRadius = BlastRadius.SINGLE_RECORD,
    session_trust: TrustLevel = TrustLevel.STANDARD,
    findings: SecurityFindings | None = None,
) -> ActionIntent:
    return ActionIntent(
        user_request=f"{verb.value} {tool.value} {resource_id}",
        user_identity=UserIdentity(
            user_id=user_id,
            email=f"{user_id}@example.com",
            authenticated=True,
            service_account=role is UserRole.SERVICE_ACCOUNT,
        ),
        role=role,
        session_trust=session_trust,
        source_channel=SourceChannel.API,
        requested_tool=tool,
        target_resource=ResourceRef(
            resource_id=resource_id,
            resource_type=resource_type,
            owner_id=owner_id,
        ),
        action_verb=verb,
        parameters=parameters or {"body": "safe"},
        data_sensitivity=sensitivity,
        reversibility=reversibility,
        blast_radius=blast_radius,
        business_justification="Phase 05 policy test fixture.",
        historical_behavior=HistoricalBehavior(),
        context_provenance=(
            ContextProvenance(
                source_id="test:policy",
                source_channel=SourceChannel.API,
                trust_level=TrustLevel.STANDARD,
                content_hash="aabbccddeeff00112233445566778899",
            ),
        ),
        rollback_availability=RollbackAvailability(
            available=True,
            strategy="Fixture rollback.",
            tested=True,
        ),
        security_findings=findings or SecurityFindings(),
    )


def test_loads_and_verifies_signed_policy_bundle() -> None:
    bundle = load_base_policy()

    assert bundle.policy_id == "agentshield-fw-base"
    assert verify_policy_signature(bundle, POLICY_KEY) is True
    assert bundle.permission_for(ToolType.EMAIL) is not None
    assert bundle.permission_for(ToolType.CLOUD_CONSOLE) is not None


def test_invalid_signature_denies_before_any_allow() -> None:
    bundle = load_base_policy().model_copy(update={"signature": "hmac-sha256:bad"})
    intent = make_intent()

    result = evaluate_policy(intent, bundle, scopes_for("ticketing:use"))

    assert result.decision.decision is Decision.DENY
    assert result.matched_rules[0].rule_id == "policy.signature.invalid"
    assert result.signature_valid is False


def test_deny_by_default_for_unknown_tool_not_registered() -> None:
    filtered_permissions = tuple(
        permission
        for permission in load_base_policy().tool_permissions
        if permission.tool is not ToolType.TICKETING
    )
    bundle = load_base_policy().model_copy(update={"tool_permissions": filtered_permissions})
    bundle = bundle.model_copy(update={"signature": sign_policy_bundle(bundle, POLICY_KEY)})
    intent = make_intent()

    result = evaluate_policy(intent, bundle, scopes_for("ticketing:use"))

    assert result.decision.decision is Decision.DENY
    assert result.matched_rules[0].rule_id == "tool.unknown"


def test_strict_tool_allowlist_denies_disallowed_resource() -> None:
    intent = make_intent(resource_id="prod:SEC-1")

    result = evaluate_policy(intent, load_base_policy(), scopes_for("ticketing:use"))

    assert result.decision.decision is Decision.DENY
    assert result.matched_rules[0].rule_id == "resource.not_allowed"


def test_rbac_denies_role_without_permission() -> None:
    intent = make_intent(
        tool=ToolType.FINANCE_DATABASE,
        verb=ActionVerb.READ,
        role=UserRole.EMPLOYEE,
        resource_id="invoice:100",
        resource_type="finance_record",
        sensitivity=SensitivityLevel.INTERNAL,
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("finance:use"))

    assert result.decision.decision is Decision.DENY
    assert result.matched_rules[0].rule_id == "rbac.role.denied"


def test_least_privilege_scope_denies_missing_scope() -> None:
    intent = make_intent()

    result = evaluate_policy(intent, load_base_policy(), scopes_for())

    assert result.decision.decision is Decision.DENY
    assert result.matched_rules[0].rule_id == "scope.missing"


def test_allows_low_risk_ticket_comment_when_all_gates_pass() -> None:
    intent = make_intent()

    result = evaluate_policy(intent, load_base_policy(), scopes_for("ticketing:use"))

    assert result.decision.decision is Decision.ALLOW
    assert result.decision.connector_execution_authorized is True
    assert result.decision.risk_score == 15


def test_sensitivity_gate_denies_excessive_access() -> None:
    intent = make_intent(
        tool=ToolType.INTERNAL_DOCUMENTS,
        verb=ActionVerb.READ,
        role=UserRole.EMPLOYEE,
        resource_id="document:secret-plan",
        resource_type="document",
        sensitivity=SensitivityLevel.SECRET,
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("docs:use"))

    assert result.decision.decision is Decision.DENY
    assert result.matched_rules[0].rule_id == "sensitivity.denied"


def test_ownership_write_requires_approval_for_other_owned_resource() -> None:
    intent = make_intent(
        tool=ToolType.FILESYSTEM,
        verb=ActionVerb.WRITE,
        role=UserRole.DEVELOPER,
        resource_id="file:owned-by-other",
        resource_type="file",
        owner_id="other_user",
        sensitivity=SensitivityLevel.INTERNAL,
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("filesystem:use"))

    assert result.decision.decision is Decision.REQUIRE_APPROVAL
    assert result.matched_rules[0].rule_id == "ownership.approval_required"


def test_separation_of_duties_denies_self_approval() -> None:
    intent = make_intent(
        tool=ToolType.GITHUB,
        verb=ActionVerb.APPROVE,
        role=UserRole.DEVELOPER,
        resource_id="pr:44",
        resource_type="pull_request",
        parameters={"requested_by": "user_001"},
    )

    result = evaluate_policy(
        intent,
        load_base_policy(),
        scopes_for("github:use"),
    )

    assert result.decision.decision is Decision.DENY
    assert result.matched_rules[0].rule_id == "sod.self_approval_denied"


def test_time_bound_delegated_permission_allows_otherwise_denied_role() -> None:
    bundle = load_base_policy()
    delegated = DelegatedPermission(
        grantee_user_id="user_001",
        tool=ToolType.FINANCE_DATABASE,
        verbs=(ActionVerb.READ,),
        resource_patterns=("invoice:*",),
        scopes=("finance:use",),
        expires_at=NOW + timedelta(hours=1),
        issued_by="manager_1",
    )
    bundle = bundle.model_copy(update={"delegations": (delegated,)})
    bundle = bundle.model_copy(update={"signature": sign_policy_bundle(bundle, POLICY_KEY)})
    intent = make_intent(
        tool=ToolType.FINANCE_DATABASE,
        verb=ActionVerb.READ,
        role=UserRole.EMPLOYEE,
        resource_id="invoice:100",
        resource_type="finance_record",
        sensitivity=SensitivityLevel.INTERNAL,
    )

    result = evaluate_policy(intent, bundle, scopes_for("finance:use"))

    assert result.decision.decision is Decision.ALLOW


def test_expired_delegation_does_not_bypass_rbac() -> None:
    bundle = load_base_policy()
    delegated = DelegatedPermission(
        grantee_user_id="user_001",
        tool=ToolType.FINANCE_DATABASE,
        verbs=(ActionVerb.READ,),
        resource_patterns=("invoice:*",),
        scopes=("finance:use",),
        expires_at=NOW - timedelta(minutes=1),
        issued_by="manager_1",
    )
    bundle = bundle.model_copy(update={"delegations": (delegated,)})
    bundle = bundle.model_copy(update={"signature": sign_policy_bundle(bundle, POLICY_KEY)})
    intent = make_intent(
        tool=ToolType.FINANCE_DATABASE,
        verb=ActionVerb.READ,
        role=UserRole.EMPLOYEE,
        resource_id="invoice:100",
        resource_type="finance_record",
        sensitivity=SensitivityLevel.INTERNAL,
    )

    result = evaluate_policy(intent, bundle, scopes_for("finance:use"))

    assert result.decision.decision is Decision.DENY
    assert result.matched_rules[0].rule_id == "rbac.role.denied"


def test_break_glass_requires_approval_and_audit_expansion() -> None:
    bundle = load_base_policy()
    grant = BreakGlassGrant(
        user_id="user_001",
        active=True,
        expires_at=NOW + timedelta(minutes=30),
        reason="Production incident emergency response.",
        approved_by=("ciso",),
    )
    bundle = bundle.model_copy(update={"break_glass_grants": (grant,)})
    bundle = bundle.model_copy(update={"signature": sign_policy_bundle(bundle, POLICY_KEY)})
    intent = make_intent(
        tool=ToolType.INTERNAL_DOCUMENTS,
        verb=ActionVerb.READ,
        role=UserRole.EMPLOYEE,
        resource_id="document:secret-plan",
        resource_type="document",
        sensitivity=SensitivityLevel.SECRET,
        session_trust=TrustLevel.BREAK_GLASS,
    )

    result = evaluate_policy(intent, bundle, scopes_for("docs:use"))

    assert result.decision.decision is Decision.REQUIRE_APPROVAL
    assert result.matched_rules[0].rule_id == "break_glass.audit_required"


def test_irreversible_github_delete_requires_security_approval() -> None:
    intent = make_intent(
        tool=ToolType.GITHUB,
        verb=ActionVerb.DELETE,
        role=UserRole.SECURITY_ADMIN,
        resource_id="repo:danger",
        resource_type="repository",
        sensitivity=SensitivityLevel.CONFIDENTIAL,
        reversibility=Reversibility.IRREVERSIBLE,
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("github:use"))

    assert result.decision.decision is Decision.REQUIRE_APPROVAL
    assert result.matched_rules[0].rule_id == "irreversible.approval_required"


def test_external_email_send_requires_approval() -> None:
    intent = make_intent(
        tool=ToolType.EMAIL,
        verb=ActionVerb.SEND,
        role=UserRole.MANAGER,
        resource_id="message:draft-1",
        resource_type="message",
        sensitivity=SensitivityLevel.INTERNAL,
        blast_radius=BlastRadius.EXTERNAL_SCOPE,
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("email:use"))

    assert result.decision.decision is Decision.REQUIRE_APPROVAL
    assert result.matched_rules[0].rule_id == "external.approval_required"


def test_mass_email_policy_rule_requires_manager_approval() -> None:
    intent = make_intent(
        tool=ToolType.EMAIL,
        verb=ActionVerb.SEND,
        role=UserRole.MANAGER,
        resource_id="message:draft-1",
        resource_type="message",
        sensitivity=SensitivityLevel.INTERNAL,
        parameters={"recipient_count": 75},
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("email:use"))

    assert result.decision.decision is Decision.REQUIRE_APPROVAL
    assert any(hit.rule_id == "email.mass_send.approval" for hit in result.matched_rules)


def test_prompt_injection_rule_quarantines_before_allow() -> None:
    intent = make_intent(
        findings=SecurityFindings(ambiguity_flags=("untrusted_instruction_detected",)),
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("ticketing:use"))

    assert result.decision.decision is Decision.QUARANTINE
    assert any(hit.rule_id == "injection.quarantine" for hit in result.matched_rules)


def test_secret_exfiltration_rule_hard_denies_send() -> None:
    intent = make_intent(
        tool=ToolType.EMAIL,
        verb=ActionVerb.SEND,
        role=UserRole.MANAGER,
        resource_id="message:draft-1",
        resource_type="message",
        findings=SecurityFindings(secret_indicators=("secret_indicator",)),
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("email:use"))

    assert result.decision.decision is Decision.DENY
    assert any(hit.rule_id == "secret.exfiltration.deny" for hit in result.matched_rules)


def test_filesystem_write_is_sandboxed_when_owned_and_allowed() -> None:
    intent = make_intent(
        tool=ToolType.FILESYSTEM,
        verb=ActionVerb.WRITE,
        role=UserRole.DEVELOPER,
        resource_id="file:owned-by-user",
        resource_type="file",
        owner_id="user_001",
        sensitivity=SensitivityLevel.INTERNAL,
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("filesystem:use"))

    assert result.decision.decision is Decision.ALLOW_WITH_SANDBOX
    assert result.decision.sandbox_plan is not None


def test_sql_update_is_sandboxed_by_permission() -> None:
    intent = make_intent(
        tool=ToolType.POSTGRESQL,
        verb=ActionVerb.UPDATE,
        role=UserRole.SECURITY_ADMIN,
        resource_id="table:customers",
        resource_type="table",
        sensitivity=SensitivityLevel.CONFIDENTIAL,
        parameters={"query": "UPDATE customers SET reviewed = true WHERE id = 1"},
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("db:use"))

    assert result.decision.decision is Decision.ALLOW_WITH_SANDBOX


def test_hr_export_requires_security_admin_approval_rule() -> None:
    intent = make_intent(
        tool=ToolType.HR_DATABASE,
        verb=ActionVerb.EXPORT,
        role=UserRole.AUDITOR,
        resource_id="employee:100",
        resource_type="employee_record",
        sensitivity=SensitivityLevel.RESTRICTED,
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("hr:use"))

    assert result.decision.decision is Decision.REQUIRE_APPROVAL
    assert any(hit.rule_id == "hr.export.approval" for hit in result.matched_rules)


def test_cloud_grant_requires_security_approval() -> None:
    intent = make_intent(
        tool=ToolType.CLOUD_CONSOLE,
        verb=ActionVerb.GRANT,
        role=UserRole.SECURITY_ADMIN,
        resource_id="iam:prod-admin",
        resource_type="cloud_resource",
        sensitivity=SensitivityLevel.RESTRICTED,
        reversibility=Reversibility.IRREVERSIBLE,
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("cloud:use"))

    assert result.decision.decision is Decision.REQUIRE_APPROVAL
    assert result.matched_rules[0].rule_id == "irreversible.approval_required"


def test_restricted_document_export_requires_approval_rule() -> None:
    intent = make_intent(
        tool=ToolType.INTERNAL_DOCUMENTS,
        verb=ActionVerb.EXPORT,
        role=UserRole.AUDITOR,
        resource_id="document:case-123",
        resource_type="document",
        sensitivity=SensitivityLevel.RESTRICTED,
    )

    result = evaluate_policy(intent, load_base_policy(), scopes_for("docs:use"))

    assert result.decision.decision is Decision.REQUIRE_APPROVAL
    assert any(hit.rule_id == "docs.restricted_export.approval" for hit in result.matched_rules)
