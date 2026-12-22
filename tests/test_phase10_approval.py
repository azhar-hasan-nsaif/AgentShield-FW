from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from agentshield_fw.api.app import create_app
from agentshield_fw.core import (
    ActionIntent,
    ActionVerb,
    ApprovalActor,
    ApprovalFinding,
    ApprovalQueue,
    ApprovalState,
    ApprovalWorkflowConfig,
    BlastRadius,
    Decision,
    FirewallDecision,
    HistoricalBehavior,
    ResourceRef,
    Reversibility,
    RollbackAvailability,
    SensitivityLevel,
    SourceChannel,
    ToolType,
    TrustLevel,
    UserIdentity,
    UserRole,
    step_up_code_for,
)
from agentshield_fw.core.schemas import ApprovalRequirement, ContextProvenance

NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)


def make_intent(*, requester: str = "requester_1") -> ActionIntent:
    return ActionIntent(
        user_request="delete github repo repo:sandbox-app",
        user_identity=UserIdentity(
            user_id=requester,
            email=f"{requester}@example.com",
            authenticated=True,
        ),
        role=UserRole.DEVELOPER,
        session_trust=TrustLevel.STANDARD,
        source_channel=SourceChannel.API,
        requested_tool=ToolType.GITHUB,
        target_resource=ResourceRef(resource_id="repo:sandbox-app", resource_type="repository"),
        action_verb=ActionVerb.DELETE,
        parameters={},
        data_sensitivity=SensitivityLevel.CONFIDENTIAL,
        reversibility=Reversibility.IRREVERSIBLE,
        blast_radius=BlastRadius.TEAM_SCOPE,
        business_justification="Phase 10 approval workflow fixture.",
        historical_behavior=HistoricalBehavior(),
        context_provenance=(
            ContextProvenance(
                source_id="test:approval",
                source_channel=SourceChannel.API,
                trust_level=TrustLevel.STANDARD,
                content_hash="aabbccddeeff00112233445566778899",
            ),
        ),
        rollback_availability=RollbackAvailability(
            available=True,
            strategy="Restore repository from sandbox snapshot.",
            tested=True,
        ),
    )


def approval_decision(
    intent: ActionIntent,
    *,
    count: int = 1,
    risk_score: int = 83,
    role: UserRole = UserRole.SECURITY_ADMIN,
) -> FirewallDecision:
    return FirewallDecision(
        intent_id=intent.intent_id,
        decision=Decision.REQUIRE_APPROVAL,
        risk_score=risk_score,
        override_reason="High-risk action requires approval.",
        required_approvals=(
            ApprovalRequirement(
                approver_role=role,
                count=count,
                state=ApprovalState.PENDING,
                separation_of_duties=True,
            ),
        ),
    )


def actor(
    user_id: str,
    role: UserRole = UserRole.SECURITY_ADMIN,
    *,
    authenticated: bool = True,
    service_account: bool = False,
    session_started_at: datetime | None = None,
) -> ApprovalActor:
    return ApprovalActor(
        user_id=user_id,
        role=role,
        authenticated=authenticated,
        service_account=service_account,
        session_started_at=session_started_at or NOW,
    )


def queue() -> ApprovalQueue:
    return ApprovalQueue(
        config=ApprovalWorkflowConfig(
            request_ttl_minutes=20,
            grant_ttl_minutes=10,
            stale_session_minutes=5,
            step_up_ttl_minutes=5,
            step_up_required_risk_score=80,
            escalation_after_minutes=10,
        ),
        now=NOW,
    )


def test_create_request_and_multi_approver_grant_flow() -> None:
    approval_queue = queue()
    intent = make_intent()
    request = approval_queue.create_request(intent, approval_decision(intent, count=2))

    first = approval_queue.approve(
        request.approval_id,
        actor("sec_1"),
        reason="First security approval.",
    )

    assert first.accepted is False
    assert first.state is ApprovalState.PENDING
    assert ApprovalFinding.STEP_UP_REQUIRED in first.findings

    first = approval_queue.approve(
        request.approval_id,
        actor("sec_1"),
        reason="First security approval.",
        step_up_code=step_up_code_for(request.approval_id, "sec_1"),
    )
    second = approval_queue.approve(
        request.approval_id,
        actor("sec_2"),
        reason="Second security approval.",
    )
    second = approval_queue.approve(
        request.approval_id,
        actor("sec_2"),
        reason="Second security approval.",
        step_up_code=step_up_code_for(request.approval_id, "sec_2"),
    )

    assert first.accepted is True
    assert first.state is ApprovalState.PENDING
    assert second.accepted is True
    assert second.state is ApprovalState.APPROVED
    assert second.grant is not None
    assert second.grant.is_active(NOW + timedelta(minutes=5)) is True
    assert second.grant.is_active(NOW + timedelta(minutes=11)) is False
    assert approval_queue.snapshot().approved == 1


def test_separation_of_duties_blocks_requester_self_approval() -> None:
    approval_queue = queue()
    intent = make_intent(requester="same_user")
    request = approval_queue.create_request(intent, approval_decision(intent, risk_score=60))

    result = approval_queue.approve(
        request.approval_id,
        actor("same_user"),
        reason="Trying to approve my own request.",
    )

    assert result.accepted is False
    assert ApprovalFinding.SEPARATION_OF_DUTIES in result.findings
    assert result.state is ApprovalState.PENDING


def test_fake_approval_detection_rejects_unauthenticated_service_account_and_wrong_role() -> None:
    approval_queue = queue()
    intent = make_intent()
    request = approval_queue.create_request(intent, approval_decision(intent, risk_score=60))

    result = approval_queue.approve(
        request.approval_id,
        actor(
            "bot_1",
            UserRole.SERVICE_ACCOUNT,
            authenticated=False,
            service_account=True,
        ),
        reason="Fake approval attempt.",
    )

    assert result.accepted is False
    assert ApprovalFinding.UNAUTHENTICATED_ACTOR in result.findings
    assert ApprovalFinding.SERVICE_ACCOUNT_APPROVER in result.findings
    assert ApprovalFinding.ROLE_NOT_AUTHORIZED in result.findings


def test_stale_session_requires_step_up_before_approval() -> None:
    approval_queue = queue()
    stale_actor = actor(
        "sec_1",
        session_started_at=NOW - timedelta(minutes=20),
    )
    intent = make_intent()
    request = approval_queue.create_request(intent, approval_decision(intent, risk_score=60))

    challenge_result = approval_queue.approve(
        request.approval_id,
        stale_actor,
        reason="Approve from stale session.",
    )
    invalid_result = approval_queue.approve(
        request.approval_id,
        stale_actor,
        reason="Approve from stale session.",
        step_up_code="wrong-code",
    )
    valid_result = approval_queue.approve(
        request.approval_id,
        stale_actor,
        reason="Approve from stale session.",
        step_up_code=step_up_code_for(request.approval_id, "sec_1"),
    )

    assert challenge_result.accepted is False
    assert ApprovalFinding.STALE_SESSION in challenge_result.findings
    assert challenge_result.step_up_challenge is not None
    assert invalid_result.accepted is False
    assert ApprovalFinding.STEP_UP_INVALID in invalid_result.findings
    assert valid_result.accepted is True
    assert valid_result.state is ApprovalState.APPROVED


def test_denial_transitions_request_to_denied() -> None:
    approval_queue = queue()
    intent = make_intent()
    request = approval_queue.create_request(intent, approval_decision(intent, risk_score=60))

    result = approval_queue.deny(
        request.approval_id,
        actor("sec_1"),
        reason="Risk is not justified.",
    )

    assert result.accepted is True
    assert result.state is ApprovalState.DENIED
    assert approval_queue.snapshot().denied == 1


def test_expiration_and_auto_escalation_paths() -> None:
    approval_queue = queue()
    intent = make_intent()
    approval_queue.create_request(intent, approval_decision(intent, risk_score=60))

    approval_queue.set_now(NOW + timedelta(minutes=11))
    escalated = approval_queue.auto_escalate_overdue()

    assert len(escalated) == 1
    assert escalated[0].required_role is UserRole.SECURITY_ADMIN
    assert escalated[0].escalation_level == 1

    approval_queue.set_now(NOW + timedelta(minutes=21))
    expired = approval_queue.expire_stale_requests()

    assert len(expired) == 1
    assert expired[0].state is ApprovalState.EXPIRED
    assert approval_queue.snapshot().expired == 1


def test_finalized_request_rejects_late_approval() -> None:
    approval_queue = queue()
    intent = make_intent()
    request = approval_queue.create_request(intent, approval_decision(intent))
    approval_queue.deny(request.approval_id, actor("sec_1"), reason="Denied.")

    result = approval_queue.approve(
        request.approval_id,
        actor("sec_2"),
        reason="Too late.",
        step_up_code=step_up_code_for(request.approval_id, "sec_2"),
    )

    assert result.accepted is False
    assert ApprovalFinding.FINALIZED_REQUEST in result.findings


def test_approval_api_create_approve_deny_and_escalate() -> None:
    client = TestClient(create_app())
    intent = make_intent()
    decision = approval_decision(intent, risk_score=60)

    create_response = client.post(
        "/v1/approvals",
        json={
            "intent": intent.model_dump(mode="json"),
            "decision": decision.model_dump(mode="json"),
        },
    )
    assert create_response.status_code == 200
    approval_id = create_response.json()["approval_request"]["approval_id"]

    list_response = client.get("/v1/approvals")
    assert list_response.status_code == 200
    assert list_response.json()["snapshot"]["pending"] == 1

    escalate_response = client.post(
        f"/v1/approvals/{approval_id}/escalate",
        json={"reason": "Manual escalation for test."},
    )
    assert escalate_response.status_code == 200
    assert escalate_response.json()["accepted"] is True

    deny_response = client.post(
        f"/v1/approvals/{approval_id}/deny",
        json={
            "actor": actor("sec_1", session_started_at=datetime.now(UTC)).model_dump(mode="json"),
            "reason": "Denied through API.",
        },
    )
    assert deny_response.status_code == 200
    assert deny_response.json()["state"] == "denied"

    late_approve = client.post(
        f"/v1/approvals/{approval_id}/approve",
        json={
            "actor": actor("sec_2").model_dump(mode="json"),
            "reason": "Late approval.",
        },
    )
    assert late_approve.status_code == 200
    assert late_approve.json()["accepted"] is False
    assert "finalized_request" in late_approve.json()["findings"]
