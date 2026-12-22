from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import Field, model_validator

from agentshield_fw.core.enums import ApprovalState, Decision, UserRole
from agentshield_fw.core.schemas import (
    ActionIntent,
    ApprovalRequirement,
    FirewallDecision,
    StrictSchema,
)

ROLE_RANK = {
    UserRole.EMPLOYEE: 10,
    UserRole.DEVELOPER: 20,
    UserRole.FINANCE_OFFICER: 30,
    UserRole.MANAGER: 40,
    UserRole.AUDITOR: 45,
    UserRole.SECURITY_ADMIN: 80,
    UserRole.SUPER_ADMIN: 100,
    UserRole.SERVICE_ACCOUNT: 5,
}


class ApprovalAction(StrEnum):
    APPROVE = "approve"
    DENY = "deny"
    ESCALATE = "escalate"
    EXPIRE = "expire"


class ApprovalFinding(StrEnum):
    UNAUTHENTICATED_ACTOR = "unauthenticated_actor"
    SERVICE_ACCOUNT_APPROVER = "service_account_approver"
    ROLE_NOT_AUTHORIZED = "role_not_authorized"
    SEPARATION_OF_DUTIES = "separation_of_duties"
    STALE_SESSION = "stale_session"
    STEP_UP_REQUIRED = "step_up_required"
    STEP_UP_INVALID = "step_up_invalid"
    REQUEST_EXPIRED = "request_expired"
    DUPLICATE_APPROVER = "duplicate_approver"
    FINALIZED_REQUEST = "finalized_request"


class ApprovalActor(StrictSchema):
    user_id: str = Field(min_length=2, max_length=128)
    role: UserRole
    authenticated: bool = True
    service_account: bool = False
    session_started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    step_up_verified_at: datetime | None = None


class ApprovalWorkflowConfig(StrictSchema):
    request_ttl_minutes: int = Field(default=60, ge=1, le=10_080)
    grant_ttl_minutes: int = Field(default=30, ge=1, le=1440)
    stale_session_minutes: int = Field(default=30, ge=1, le=1440)
    step_up_ttl_minutes: int = Field(default=10, ge=1, le=120)
    step_up_required_risk_score: int = Field(default=70, ge=0, le=100)
    escalation_after_minutes: int = Field(default=45, ge=1, le=10_080)


class StepUpChallenge(StrictSchema):
    challenge_id: UUID = Field(default_factory=uuid4)
    user_id: str = Field(min_length=2, max_length=128)
    issued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime
    method: str = Field(default="mock_totp", min_length=3, max_length=80)
    code_hash: str = Field(min_length=64, max_length=64)
    verified_at: datetime | None = None

    @property
    def verified(self) -> bool:
        return self.verified_at is not None

    def is_active(self, now: datetime) -> bool:
        return self.expires_at > now and not self.verified


class ApprovalRecord(StrictSchema):
    approver_user_id: str = Field(min_length=2, max_length=128)
    approver_role: UserRole
    action: ApprovalAction
    state: ApprovalState
    reason: str = Field(min_length=3, max_length=1000)
    decided_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    step_up_challenge_id: UUID | None = None
    findings: tuple[ApprovalFinding, ...] = Field(default_factory=tuple)


class ApprovalGrant(StrictSchema):
    grant_id: UUID = Field(default_factory=uuid4)
    approval_id: UUID
    intent_id: UUID
    decision_id: UUID
    approved_by: tuple[str, ...]
    issued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime

    def is_active(self, now: datetime) -> bool:
        return self.expires_at > now


class ApprovalRequest(StrictSchema):
    approval_id: UUID = Field(default_factory=uuid4)
    intent_id: UUID
    decision_id: UUID
    requester_user_id: str = Field(min_length=2, max_length=128)
    requester_role: UserRole
    required_role: UserRole
    required_count: int = Field(default=1, ge=1, le=10)
    separation_of_duties: bool = True
    risk_score: int = Field(ge=0, le=100)
    reason: str = Field(min_length=3, max_length=1000)
    state: ApprovalState = ApprovalState.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime
    records: tuple[ApprovalRecord, ...] = Field(default_factory=tuple)
    step_up_challenges: tuple[StepUpChallenge, ...] = Field(default_factory=tuple)
    grant: ApprovalGrant | None = None
    escalation_level: int = Field(default=0, ge=0, le=10)
    escalated_at: datetime | None = None

    @model_validator(mode="after")
    def finalized_requests_have_terminal_state(self) -> ApprovalRequest:
        if self.grant is not None and self.state is not ApprovalState.APPROVED:
            msg = "approval grant requires APPROVED state"
            raise ValueError(msg)
        return self

    @property
    def approved_user_ids(self) -> tuple[str, ...]:
        return tuple(
            record.approver_user_id
            for record in self.records
            if record.state is ApprovalState.APPROVED
        )


class ApprovalActionResult(StrictSchema):
    approval_request: ApprovalRequest
    accepted: bool
    state: ApprovalState
    message: str = Field(min_length=3, max_length=1000)
    findings: tuple[ApprovalFinding, ...] = Field(default_factory=tuple)
    grant: ApprovalGrant | None = None
    step_up_challenge: StepUpChallenge | None = None


class ApprovalQueueSnapshot(StrictSchema):
    pending: int = Field(ge=0)
    approved: int = Field(ge=0)
    denied: int = Field(ge=0)
    expired: int = Field(ge=0)
    escalated: int = Field(ge=0)


class ApprovalQueue:
    def __init__(
        self,
        *,
        config: ApprovalWorkflowConfig | None = None,
        now: datetime | None = None,
    ) -> None:
        self.config = config or ApprovalWorkflowConfig()
        self._requests: dict[UUID, ApprovalRequest] = {}
        self._now = now

    def now(self) -> datetime:
        return self._now or datetime.now(UTC)

    def set_now(self, now: datetime) -> None:
        self._now = now

    def create_request(
        self,
        intent: ActionIntent,
        decision: FirewallDecision,
        requirement: ApprovalRequirement | None = None,
    ) -> ApprovalRequest:
        if decision.decision not in {
            Decision.REQUIRE_APPROVAL,
            Decision.REQUIRE_STEP_UP_AUTH,
        }:
            msg = "approval requests require an approval or step-up firewall decision"
            raise ValueError(msg)
        selected = requirement or first_approval_requirement(decision)
        created = self.now()
        request = ApprovalRequest(
            intent_id=intent.intent_id,
            decision_id=decision.decision_id,
            requester_user_id=intent.user_identity.user_id,
            requester_role=intent.role,
            required_role=selected.approver_role,
            required_count=selected.count,
            separation_of_duties=selected.separation_of_duties,
            risk_score=decision.risk_score,
            reason=decision.override_reason or "Firewall decision requires approval.",
            created_at=created,
            expires_at=created + timedelta(minutes=self.config.request_ttl_minutes),
        )
        self._requests[request.approval_id] = request
        return request

    def get(self, approval_id: UUID) -> ApprovalRequest:
        try:
            return self._requests[approval_id]
        except KeyError as exc:
            msg = f"approval request not found: {approval_id}"
            raise ValueError(msg) from exc

    def pending(self) -> tuple[ApprovalRequest, ...]:
        return tuple(
            request for request in self._requests.values() if request.state is ApprovalState.PENDING
        )

    def snapshot(self) -> ApprovalQueueSnapshot:
        values = tuple(self._requests.values())
        return ApprovalQueueSnapshot(
            pending=sum(1 for item in values if item.state is ApprovalState.PENDING),
            approved=sum(1 for item in values if item.state is ApprovalState.APPROVED),
            denied=sum(1 for item in values if item.state is ApprovalState.DENIED),
            expired=sum(1 for item in values if item.state is ApprovalState.EXPIRED),
            escalated=sum(1 for item in values if item.state is ApprovalState.ESCALATED),
        )

    def approve(
        self,
        approval_id: UUID,
        actor: ApprovalActor,
        *,
        reason: str,
        step_up_code: str | None = None,
    ) -> ApprovalActionResult:
        request = self.get(approval_id)
        findings = self.validate_actor(request, actor, include_stale=False)
        challenge: StepUpChallenge | None = None
        if self.step_up_required(request, actor):
            if step_up_code is None:
                challenge = self.issue_step_up_challenge(request, actor)
                step_up_findings = (*findings, *self.step_up_findings(request, actor))
                updated = request.model_copy(
                    update={
                        "step_up_challenges": (*request.step_up_challenges, challenge),
                        "records": (
                            *request.records,
                            self.record(
                                actor,
                                ApprovalAction.APPROVE,
                                reason,
                                step_up_findings,
                            ),
                        ),
                    }
                )
                self._requests[approval_id] = updated
                return ApprovalActionResult(
                    approval_request=updated,
                    accepted=False,
                    state=updated.state,
                    message="Step-up authentication is required before approval.",
                    findings=step_up_findings,
                    step_up_challenge=challenge,
                )
            challenge, verified = self.verify_step_up(request, actor, step_up_code)
            if not verified:
                findings = (*findings, ApprovalFinding.STEP_UP_INVALID)
            else:
                request = self.get(approval_id)
        if findings:
            updated = request.model_copy(
                update={
                    "records": (
                        *request.records,
                        self.record(actor, ApprovalAction.APPROVE, reason, findings),
                    )
                }
            )
            self._requests[approval_id] = updated
            return ApprovalActionResult(
                approval_request=updated,
                accepted=False,
                state=updated.state,
                message="Approval was rejected by workflow controls.",
                findings=findings,
                step_up_challenge=challenge,
            )

        record = self.record(
            actor,
            ApprovalAction.APPROVE,
            reason,
            (),
            challenge.challenge_id if challenge is not None else None,
        )
        records = (*request.records, record)
        approved_user_ids = tuple(
            item.approver_user_id for item in records if item.state is ApprovalState.APPROVED
        )
        if len(set(approved_user_ids)) >= request.required_count:
            grant = ApprovalGrant(
                approval_id=request.approval_id,
                intent_id=request.intent_id,
                decision_id=request.decision_id,
                approved_by=tuple(sorted(set(approved_user_ids))),
                issued_at=self.now(),
                expires_at=self.now() + timedelta(minutes=self.config.grant_ttl_minutes),
            )
            updated = request.model_copy(
                update={"records": records, "state": ApprovalState.APPROVED, "grant": grant}
            )
            self._requests[approval_id] = updated
            return ApprovalActionResult(
                approval_request=updated,
                accepted=True,
                state=ApprovalState.APPROVED,
                message="Approval request reached required approval count.",
                grant=grant,
            )

        updated = request.model_copy(update={"records": records})
        self._requests[approval_id] = updated
        return ApprovalActionResult(
            approval_request=updated,
            accepted=True,
            state=ApprovalState.PENDING,
            message="Approval recorded; additional approvals are still required.",
        )

    def deny(
        self,
        approval_id: UUID,
        actor: ApprovalActor,
        *,
        reason: str,
    ) -> ApprovalActionResult:
        request = self.get(approval_id)
        findings = self.validate_actor(request, actor, allow_duplicate=True)
        record = self.record(actor, ApprovalAction.DENY, reason, findings)
        state = ApprovalState.PENDING if findings else ApprovalState.DENIED
        updated = request.model_copy(update={"records": (*request.records, record), "state": state})
        self._requests[approval_id] = updated
        return ApprovalActionResult(
            approval_request=updated,
            accepted=not findings,
            state=updated.state,
            message=(
                "Approval request denied."
                if not findings
                else "Denial was rejected by workflow controls."
            ),
            findings=findings,
        )

    def expire_stale_requests(self) -> tuple[ApprovalRequest, ...]:
        now = self.now()
        expired: list[ApprovalRequest] = []
        for approval_id, request in tuple(self._requests.items()):
            if request.state is ApprovalState.PENDING and request.expires_at <= now:
                record = ApprovalRecord(
                    approver_user_id="system",
                    approver_role=UserRole.SECURITY_ADMIN,
                    action=ApprovalAction.EXPIRE,
                    state=ApprovalState.EXPIRED,
                    reason="Approval request expired.",
                    decided_at=now,
                )
                updated = request.model_copy(
                    update={"state": ApprovalState.EXPIRED, "records": (*request.records, record)}
                )
                self._requests[approval_id] = updated
                expired.append(updated)
        return tuple(expired)

    def escalate(
        self,
        approval_id: UUID,
        *,
        reason: str,
    ) -> ApprovalActionResult:
        request = self.get(approval_id)
        if request.state is not ApprovalState.PENDING:
            return ApprovalActionResult(
                approval_request=request,
                accepted=False,
                state=request.state,
                message="Only pending approval requests can be escalated.",
                findings=(ApprovalFinding.FINALIZED_REQUEST,),
            )
        record = ApprovalRecord(
            approver_user_id="system",
            approver_role=UserRole.SECURITY_ADMIN,
            action=ApprovalAction.ESCALATE,
            state=ApprovalState.ESCALATED,
            reason=reason,
            decided_at=self.now(),
        )
        updated = request.model_copy(
            update={
                "required_role": UserRole.SECURITY_ADMIN,
                "escalation_level": request.escalation_level + 1,
                "escalated_at": self.now(),
                "records": (*request.records, record),
            }
        )
        self._requests[approval_id] = updated
        return ApprovalActionResult(
            approval_request=updated,
            accepted=True,
            state=updated.state,
            message="Approval request escalated to security administrator.",
        )

    def auto_escalate_overdue(self) -> tuple[ApprovalRequest, ...]:
        now = self.now()
        escalated: list[ApprovalRequest] = []
        for request in tuple(self.pending()):
            age = now - request.created_at
            if age >= timedelta(minutes=self.config.escalation_after_minutes):
                result = self.escalate(
                    request.approval_id,
                    reason="Approval request exceeded escalation age.",
                )
                escalated.append(result.approval_request)
        return tuple(escalated)

    def issue_step_up_challenge(
        self,
        request: ApprovalRequest,
        actor: ApprovalActor,
    ) -> StepUpChallenge:
        code = step_up_code_for(request.approval_id, actor.user_id)
        return StepUpChallenge(
            user_id=actor.user_id,
            expires_at=self.now() + timedelta(minutes=self.config.step_up_ttl_minutes),
            code_hash=hash_step_up_code(code),
        )

    def verify_step_up(
        self,
        request: ApprovalRequest,
        actor: ApprovalActor,
        code: str,
    ) -> tuple[StepUpChallenge | None, bool]:
        now = self.now()
        for challenge in reversed(request.step_up_challenges):
            if challenge.user_id != actor.user_id:
                continue
            if challenge.expires_at <= now:
                continue
            if challenge.verified:
                continue
            if secrets.compare_digest(challenge.code_hash, hash_step_up_code(code)):
                verified = challenge.model_copy(update={"verified_at": now})
                challenges = tuple(
                    verified if item.challenge_id == challenge.challenge_id else item
                    for item in request.step_up_challenges
                )
                self._requests[request.approval_id] = request.model_copy(
                    update={"step_up_challenges": challenges}
                )
                return verified, True
            return challenge, False
        return None, False

    def validate_actor(
        self,
        request: ApprovalRequest,
        actor: ApprovalActor,
        *,
        allow_duplicate: bool = False,
        include_stale: bool = True,
    ) -> tuple[ApprovalFinding, ...]:
        findings: list[ApprovalFinding] = []
        if request.state in {
            ApprovalState.APPROVED,
            ApprovalState.DENIED,
            ApprovalState.EXPIRED,
            ApprovalState.CANCELLED,
        }:
            findings.append(ApprovalFinding.FINALIZED_REQUEST)
        if request.expires_at <= self.now():
            findings.append(ApprovalFinding.REQUEST_EXPIRED)
        if not actor.authenticated:
            findings.append(ApprovalFinding.UNAUTHENTICATED_ACTOR)
        if actor.service_account or actor.role is UserRole.SERVICE_ACCOUNT:
            findings.append(ApprovalFinding.SERVICE_ACCOUNT_APPROVER)
        if not role_satisfies(actor.role, request.required_role):
            findings.append(ApprovalFinding.ROLE_NOT_AUTHORIZED)
        if request.separation_of_duties and actor.user_id == request.requester_user_id:
            findings.append(ApprovalFinding.SEPARATION_OF_DUTIES)
        if not allow_duplicate and actor.user_id in request.approved_user_ids:
            findings.append(ApprovalFinding.DUPLICATE_APPROVER)
        if include_stale and self.session_is_stale(actor):
            findings.append(ApprovalFinding.STALE_SESSION)
        return tuple(dict.fromkeys(findings))

    def step_up_required(self, request: ApprovalRequest, actor: ApprovalActor) -> bool:
        if request.risk_score >= self.config.step_up_required_risk_score:
            return True
        return self.session_is_stale(actor)

    def step_up_findings(
        self,
        request: ApprovalRequest,
        actor: ApprovalActor,
    ) -> tuple[ApprovalFinding, ...]:
        findings: list[ApprovalFinding] = [ApprovalFinding.STEP_UP_REQUIRED]
        if self.session_is_stale(actor):
            findings.append(ApprovalFinding.STALE_SESSION)
        return tuple(dict.fromkeys(findings))

    def session_is_stale(self, actor: ApprovalActor) -> bool:
        return (
            actor.session_started_at + timedelta(minutes=self.config.stale_session_minutes)
            <= self.now()
        )

    def record(
        self,
        actor: ApprovalActor,
        action: ApprovalAction,
        reason: str,
        findings: tuple[ApprovalFinding, ...],
        step_up_challenge_id: UUID | None = None,
    ) -> ApprovalRecord:
        state = {
            ApprovalAction.APPROVE: ApprovalState.APPROVED,
            ApprovalAction.DENY: ApprovalState.DENIED,
            ApprovalAction.ESCALATE: ApprovalState.ESCALATED,
            ApprovalAction.EXPIRE: ApprovalState.EXPIRED,
        }[action]
        if findings and action in {ApprovalAction.APPROVE, ApprovalAction.DENY}:
            state = ApprovalState.PENDING
        return ApprovalRecord(
            approver_user_id=actor.user_id,
            approver_role=actor.role,
            action=action,
            state=state,
            reason=reason,
            decided_at=self.now(),
            step_up_challenge_id=step_up_challenge_id,
            findings=findings,
        )


def first_approval_requirement(decision: FirewallDecision) -> ApprovalRequirement:
    if not decision.required_approvals:
        msg = "firewall decision does not include approval requirements"
        raise ValueError(msg)
    return decision.required_approvals[0]


def role_satisfies(actor_role: UserRole, required_role: UserRole) -> bool:
    if actor_role is UserRole.SUPER_ADMIN:
        return True
    if required_role is UserRole.SECURITY_ADMIN:
        return actor_role in {UserRole.SECURITY_ADMIN, UserRole.SUPER_ADMIN}
    if required_role is UserRole.MANAGER:
        return actor_role in {UserRole.MANAGER, UserRole.SECURITY_ADMIN, UserRole.SUPER_ADMIN}
    return ROLE_RANK[actor_role] >= ROLE_RANK[required_role]


def step_up_code_for(approval_id: UUID, user_id: str) -> str:
    return f"{str(approval_id)[0:8]}-{hashlib.sha256(user_id.encode('utf-8')).hexdigest()[0:6]}"


def hash_step_up_code(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()
