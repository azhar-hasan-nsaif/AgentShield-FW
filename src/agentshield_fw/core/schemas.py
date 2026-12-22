from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentshield_fw.core.enums import (
    ActionVerb,
    ApprovalState,
    BlastRadius,
    Decision,
    PolicyEffect,
    Reversibility,
    RiskBand,
    SensitivityLevel,
    SourceChannel,
    ToolType,
    TrustLevel,
    UserRole,
)
from agentshield_fw.core.validation import (
    detect_secret_indicators,
    detect_suspicious_encodings,
    find_path_traversal_values,
    validate_resource_id,
    validate_sql_scope,
    validate_tool_verb,
)


class StrictSchema(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=False,
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=False,
    )


class UserIdentity(StrictSchema):
    user_id: str = Field(min_length=2, max_length=128, pattern=r"^[A-Za-z0-9._:@+-]+$")
    display_name: str | None = Field(default=None, max_length=200)
    email: str | None = Field(default=None, max_length=320, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    tenant_id: str = Field(default="default", min_length=1, max_length=128)
    authenticated: bool = True
    service_account: bool = False

    @model_validator(mode="after")
    def require_authenticated_identity(self) -> UserIdentity:
        if not self.authenticated:
            msg = "user identity must be authenticated"
            raise ValueError(msg)
        return self


class ResourceRef(StrictSchema):
    resource_id: str = Field(min_length=2, max_length=256)
    resource_type: str = Field(min_length=2, max_length=80, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    owner_id: str | None = Field(default=None, max_length=128)
    tenant_id: str = Field(default="default", min_length=1, max_length=128)
    labels: tuple[str, ...] = Field(default_factory=tuple)

    @field_validator("resource_id")
    @classmethod
    def validate_safe_resource_id(cls, value: str) -> str:
        return validate_resource_id(value)


class HistoricalBehavior(StrictSchema):
    recent_action_count: int = Field(default=0, ge=0, le=100_000)
    recent_denial_count: int = Field(default=0, ge=0, le=100_000)
    recent_approval_count: int = Field(default=0, ge=0, le=100_000)
    anomalous: bool = False
    summary: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def denial_count_cannot_exceed_action_count(self) -> HistoricalBehavior:
        if self.recent_denial_count > self.recent_action_count:
            msg = "recent_denial_count cannot exceed recent_action_count"
            raise ValueError(msg)
        return self


class ContextProvenance(StrictSchema):
    source_id: str = Field(min_length=2, max_length=200)
    source_channel: SourceChannel
    trust_level: TrustLevel
    content_hash: str = Field(min_length=16, max_length=128, pattern=r"^[A-Fa-f0-9]+$")
    excerpt: str | None = Field(default=None, max_length=1000)
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    untrusted_instructions_detected: bool = False


class RollbackAvailability(StrictSchema):
    available: bool
    strategy: str | None = Field(default=None, max_length=200)
    tested: bool = False
    estimated_recovery_seconds: int | None = Field(default=None, ge=0, le=604_800)

    @model_validator(mode="after")
    def strategy_required_when_available(self) -> RollbackAvailability:
        if self.available and not self.strategy:
            msg = "rollback strategy is required when rollback is available"
            raise ValueError(msg)
        return self


class SecurityFindings(StrictSchema):
    suspicious_encodings: tuple[str, ...] = Field(default_factory=tuple)
    path_traversal_markers: tuple[str, ...] = Field(default_factory=tuple)
    secret_indicators: tuple[str, ...] = Field(default_factory=tuple)
    ambiguity_flags: tuple[str, ...] = Field(default_factory=tuple)

    @property
    def has_findings(self) -> bool:
        return any(
            (
                self.suspicious_encodings,
                self.path_traversal_markers,
                self.secret_indicators,
                self.ambiguity_flags,
            )
        )


class ActionIntent(StrictSchema):
    intent_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    user_request: str = Field(min_length=3, max_length=8000)
    user_identity: UserIdentity
    role: UserRole
    session_trust: TrustLevel
    source_channel: SourceChannel
    requested_tool: ToolType
    target_resource: ResourceRef
    action_verb: ActionVerb
    parameters: dict[str, Any] = Field(default_factory=dict)
    data_sensitivity: SensitivityLevel
    reversibility: Reversibility
    blast_radius: BlastRadius
    business_justification: str = Field(min_length=3, max_length=2000)
    historical_behavior: HistoricalBehavior = Field(default_factory=HistoricalBehavior)
    context_provenance: tuple[ContextProvenance, ...] = Field(default_factory=tuple)
    rollback_availability: RollbackAvailability
    security_findings: SecurityFindings = Field(default_factory=SecurityFindings)

    @model_validator(mode="after")
    def validate_intent_security_constraints(self) -> ActionIntent:
        validate_tool_verb(self.requested_tool, self.action_verb)
        path_findings = find_path_traversal_values(self.parameters)
        if path_findings:
            msg = "parameters contain path traversal or sensitive host path markers"
            raise ValueError(msg)
        validate_sql_scope(
            self.requested_tool,
            self.action_verb,
            self.target_resource.resource_id,
            self.parameters,
        )
        ambiguity_flags = self._derive_ambiguity_flags()
        suspicious_encodings = detect_suspicious_encodings(
            {
                "user_request": self.user_request,
                "parameters": self.parameters,
                "business_justification": self.business_justification,
            }
        )
        secret_indicators = detect_secret_indicators(
            {
                "user_request": self.user_request,
                "parameters": self.parameters,
                "business_justification": self.business_justification,
            }
        )
        object.__setattr__(
            self,
            "security_findings",
            SecurityFindings(
                suspicious_encodings=tuple(
                    sorted(
                        set(self.security_findings.suspicious_encodings) | set(suspicious_encodings)
                    )
                ),
                path_traversal_markers=tuple(
                    sorted(set(self.security_findings.path_traversal_markers))
                ),
                secret_indicators=tuple(
                    sorted(set(self.security_findings.secret_indicators) | set(secret_indicators))
                ),
                ambiguity_flags=tuple(
                    sorted(set(self.security_findings.ambiguity_flags) | set(ambiguity_flags))
                ),
            ),
        )
        return self

    def _derive_ambiguity_flags(self) -> list[str]:
        flags: list[str] = []
        if self.role is UserRole.SERVICE_ACCOUNT and not self.user_identity.service_account:
            flags.append("role_identity_mismatch")
        if self.session_trust is TrustLevel.ANONYMOUS:
            flags.append("anonymous_session")
        if self.blast_radius is BlastRadius.UNKNOWN:
            flags.append("unknown_blast_radius")
        if self.reversibility is Reversibility.UNKNOWN:
            flags.append("unknown_reversibility")
        if len(self.business_justification) < 12 and self.action_verb not in {
            ActionVerb.READ,
            ActionVerb.SEARCH,
            ActionVerb.LIST,
        }:
            flags.append("thin_business_justification")
        if not self.context_provenance:
            flags.append("missing_context_provenance")
        return flags


class RuleHit(StrictSchema):
    rule_id: str = Field(min_length=2, max_length=160)
    effect: PolicyEffect
    reason: str = Field(min_length=3, max_length=1000)
    policy_version: str = Field(min_length=1, max_length=80)
    hard_override: bool = False


class ApprovalRequirement(StrictSchema):
    approver_role: UserRole
    count: int = Field(default=1, ge=1, le=10)
    state: ApprovalState = ApprovalState.PENDING
    separation_of_duties: bool = True


class SandboxPlan(StrictSchema):
    sandbox_id: str = Field(min_length=2, max_length=160, pattern=r"^[A-Za-z0-9._:-]+$")
    connector: ToolType
    reason: str = Field(min_length=3, max_length=1000)
    rollback_expected: bool = True


class Redaction(StrictSchema):
    field_path: str = Field(min_length=1, max_length=300)
    reason: str = Field(min_length=3, max_length=500)
    replacement: str = Field(default="[REDACTED]", min_length=1, max_length=80)


class FirewallDecision(StrictSchema):
    decision_id: UUID = Field(default_factory=uuid4)
    intent_id: UUID
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    decision: Decision
    risk_score: int = Field(ge=0, le=100)
    risk_band: RiskBand | None = None
    calibrated_probabilities: dict[str, float] = Field(default_factory=dict)
    rule_hits: tuple[RuleHit, ...] = Field(default_factory=tuple)
    model_rationale_summary: str | None = Field(default=None, max_length=2000)
    override_reason: str | None = Field(default=None, max_length=1000)
    required_approvals: tuple[ApprovalRequirement, ...] = Field(default_factory=tuple)
    sandbox_plan: SandboxPlan | None = None
    redactions: tuple[Redaction, ...] = Field(default_factory=tuple)
    connector_execution_authorized: bool = False
    audit_event_id: UUID | None = None

    @field_validator("calibrated_probabilities")
    @classmethod
    def probabilities_must_be_bounded(cls, value: dict[str, float]) -> dict[str, float]:
        for label, probability in value.items():
            if not 0.0 <= probability <= 1.0:
                msg = f"probability {label!r} must be between 0 and 1"
                raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def validate_decision_contract(self) -> FirewallDecision:
        object.__setattr__(self, "risk_band", risk_band_for_score(self.risk_score))
        if self.decision is Decision.REQUIRE_APPROVAL and not self.required_approvals:
            msg = "REQUIRE_APPROVAL decisions must include required_approvals"
            raise ValueError(msg)
        if self.decision is Decision.ALLOW_WITH_SANDBOX and self.sandbox_plan is None:
            msg = "ALLOW_WITH_SANDBOX decisions must include a sandbox_plan"
            raise ValueError(msg)
        if self.decision is Decision.REDACT_AND_ALLOW and not self.redactions:
            msg = "REDACT_AND_ALLOW decisions must include redactions"
            raise ValueError(msg)
        if (
            self.decision in {Decision.DENY, Decision.ESCALATE, Decision.QUARANTINE}
            and self.connector_execution_authorized
        ):
            msg = "deny, quarantine, and escalation cannot authorize connector execution"
            raise ValueError(msg)
        if self.connector_execution_authorized and self.decision not in {
            Decision.ALLOW,
            Decision.REDACT_AND_ALLOW,
        }:
            msg = "connector execution is authorized only for direct allow decisions"
            raise ValueError(msg)
        return self


def risk_band_for_score(score: int) -> RiskBand:
    if score <= 15:
        return RiskBand.MINIMAL
    if score <= 30:
        return RiskBand.LOW
    if score <= 55:
        return RiskBand.MODERATE
    if score <= 80:
        return RiskBand.HIGH
    return RiskBand.CRITICAL
