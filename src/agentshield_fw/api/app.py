from __future__ import annotations

import base64
import binascii
import hmac
import time
from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, cast
from uuid import UUID

import jwt
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWTError
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentshield_fw import __version__
from agentshield_fw.config import Settings, get_settings
from agentshield_fw.core import (
    ActionIntent,
    ApprovalActionResult,
    ApprovalActor,
    ApprovalQueue,
    AuditEvent,
    ConnectorExecutionContext,
    ConnectorExecutionResult,
    ConnectorRegistry,
    Decision,
    ExtractorContext,
    FirewallDecision,
    HybridPipelineConfig,
    IngestionRequest,
    PipelineResult,
    PolicyEvaluationContext,
    SandboxExecutor,
    SandboxReplayResult,
    UserRole,
    load_policy_bundle,
    run_hybrid_decision_pipeline,
)
from agentshield_fw.core.ingestion import tool_type_from_raw
from agentshield_fw.core.security import FileUploadScanResult, scan_upload

bearer_scheme = HTTPBearer(auto_error=False)
BearerCredentials = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)]
COMMON_LOCAL_SCOPES = (
    "api:use",
    "firewall:decide",
    "firewall:execute",
    "audit:read",
    "policy:read",
    "approval:write",
    "ticketing:use",
    "github:use",
    "db:use",
    "filesystem:use",
    "shell:use",
    "hr:use",
    "finance:use",
    "cloud:use",
)


class APIPrincipal(BaseModel):
    user_id: str = Field(min_length=2, max_length=128)
    role: UserRole = UserRole.SECURITY_ADMIN
    scopes: tuple[str, ...] = Field(default_factory=tuple)
    tenant_id: str = "default"
    authenticated: bool = True


class DecisionEvaluationRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "ingestion_request": {
                        "user_request": "Add a status comment to ticket SEC-1001.",
                        "source_channel": "api",
                        "proposed_tool_call": {
                            "tool": "ticketing",
                            "verb": "comment",
                            "target": "ticket:SEC-1001",
                            "resource_type": "ticket",
                            "params": {"comment": "Investigation is complete."},
                            "data_sensitivity": "internal",
                            "reversibility": "reversible",
                            "blast_radius": "single_record",
                            "business_justification": "Update assigned incident ticket.",
                            "rollback_available": True,
                            "rollback_strategy": "Delete or amend the comment.",
                            "rollback_tested": True,
                        },
                    },
                    "extractor_context": {
                        "user_id": "developer_1",
                        "role": "developer",
                        "session_trust": "standard",
                        "email": "developer_1@example.com",
                        "tenant_id": "default",
                    },
                    "user_scopes": ["ticketing:use"],
                }
            ]
        }
    )

    ingestion_request: IngestionRequest
    extractor_context: ExtractorContext
    user_scopes: tuple[str, ...] = Field(default_factory=tuple)

    @model_validator(mode="after")
    def deny_unknown_structured_tool(self) -> DecisionEvaluationRequest:
        raw_tool = self.ingestion_request.proposed_tool_call.get("tool")
        if isinstance(raw_tool, str) and tool_type_from_raw(raw_tool) is None:
            msg = f"unregistered tool is denied: {raw_tool}"
            raise ValueError(msg)
        return self


class DecisionEvaluationResponse(BaseModel):
    final_decision: dict[str, Any]
    trace: dict[str, Any]
    audit_event: dict[str, Any]


class DecisionRecordResponse(DecisionEvaluationResponse):
    envelope: dict[str, Any]
    extraction: dict[str, Any]
    policy_evaluation: dict[str, Any]
    risk_assessment: dict[str, Any]


class ApprovalCreateRequest(BaseModel):
    intent: ActionIntent
    decision: FirewallDecision


class ApprovalActionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "actor": {
                        "user_id": "security_admin_1",
                        "role": "security_admin",
                        "authenticated": True,
                        "service_account": False,
                    },
                    "reason": "Reviewed policy trace and approved the bounded action.",
                }
            ]
        }
    )

    actor: ApprovalActor
    reason: str = Field(min_length=3, max_length=1000)
    step_up_code: str | None = Field(default=None, max_length=128)


class ApprovalEscalateRequest(BaseModel):
    reason: str = Field(min_length=3, max_length=1000)


class ApprovalWorkflowResponse(BaseModel):
    approval_request: dict[str, Any]
    accepted: bool | None = None
    state: str
    message: str | None = None
    findings: tuple[str, ...] = ()
    grant: dict[str, Any] | None = None
    step_up_challenge: dict[str, Any] | None = None


class ExecutionRequest(DecisionEvaluationRequest):
    dry_run: bool = False
    verify_rollback: bool = True


class ExecutionResponse(BaseModel):
    decision: dict[str, Any]
    trace: dict[str, Any]
    audit_event: dict[str, Any]
    execution: dict[str, Any] | None = None
    sandbox_replay: dict[str, Any] | None = None
    executed: bool
    message: str


class PolicySummaryResponse(BaseModel):
    policy_version: str
    rule_count: int
    rules: tuple[dict[str, Any], ...]


class AuditEventsResponse(BaseModel):
    count: int
    events: tuple[dict[str, Any], ...]


class DashboardSummaryResponse(BaseModel):
    service: str
    version: str
    decision_count: int
    decision_counts_by_route: dict[str, int]
    audit_event_count: int
    approvals: dict[str, Any]
    connector_state_hash: str


class SecurityUploadScanRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    declared_mime_type: str = Field(min_length=3, max_length=160)
    content_b64: str = Field(min_length=1)


class SecurityUploadScanResponse(BaseModel):
    scan: FileUploadScanResult


def require_scope(scope: str) -> Callable[..., Any]:
    async def dependency(
        request: Request,
        credentials: BearerCredentials,
    ) -> APIPrincipal:
        principal = current_principal(credentials)
        if scope not in principal.scopes and "*" not in principal.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"missing required scope: {scope}",
            )
        enforce_rate_limit(request.app, principal, request.url.path)
        return principal

    return dependency


FirewallDecidePrincipal = Annotated[APIPrincipal, Depends(require_scope("firewall:decide"))]
FirewallExecutePrincipal = Annotated[APIPrincipal, Depends(require_scope("firewall:execute"))]
AuditReadPrincipal = Annotated[APIPrincipal, Depends(require_scope("audit:read"))]
PolicyReadPrincipal = Annotated[APIPrincipal, Depends(require_scope("policy:read"))]
ApprovalWritePrincipal = Annotated[APIPrincipal, Depends(require_scope("approval:write"))]


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="AI-agent firewall for secure tool governance.",
    )
    app.state.approval_queue = ApprovalQueue()
    app.state.connector_registry = ConnectorRegistry.seeded()
    app.state.sandbox_executor = SandboxExecutor.seeded(settings.sandbox_root)
    app.state.decision_records = {}
    app.state.rate_windows = defaultdict(deque)
    app.state.rate_limit_per_minute = settings.api_rate_limit_per_minute

    @app.middleware("http")
    async def security_middleware(
        request: Request,
        call_next: Callable[[Request], Any],
    ) -> Response:
        if settings.api_https_redirect and request.url.scheme != "https":
            return RedirectResponse(str(request.url.replace(scheme="https")), status_code=307)
        csrf_response = enforce_csrf(settings, request)
        if csrf_response is not None:
            apply_security_headers(settings, csrf_response)
            return csrf_response
        response = await call_next(request)
        if not isinstance(response, Response):
            msg = "ASGI middleware expected a Response from downstream handler"
            raise TypeError(msg)
        apply_security_headers(settings, response)
        return response

    @app.get("/healthz", tags=["system"])
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "service": settings.app_name, "version": __version__}

    @app.get("/readyz", tags=["system"])
    async def readyz() -> dict[str, str | bool]:
        return {
            "status": "ready",
            "database_configured": bool(settings.database_url),
            "redis_configured": bool(settings.redis_url),
            "model_runtime": settings.model_runtime,
        }

    @app.post(
        "/v1/intercept",
        response_model=DecisionEvaluationResponse,
        tags=["decisions"],
    )
    async def intercept_request(
        request: Request,
        body: DecisionEvaluationRequest,
        principal: FirewallDecidePrincipal,
    ) -> DecisionEvaluationResponse:
        return evaluate_and_store(request.app, settings, body, principal)

    @app.post(
        "/v1/decide",
        response_model=DecisionEvaluationResponse,
        tags=["decisions"],
    )
    async def decide_request(
        request: Request,
        body: DecisionEvaluationRequest,
        principal: FirewallDecidePrincipal,
    ) -> DecisionEvaluationResponse:
        return evaluate_and_store(request.app, settings, body, principal)

    @app.post(
        "/v1/decisions/evaluate",
        response_model=DecisionEvaluationResponse,
        tags=["decisions"],
    )
    async def evaluate_decision(
        request: Request,
        body: DecisionEvaluationRequest,
        principal: FirewallDecidePrincipal,
    ) -> DecisionEvaluationResponse:
        return evaluate_and_store(request.app, settings, body, principal)

    @app.get(
        "/v1/decisions/{decision_id}",
        response_model=DecisionRecordResponse,
        tags=["decisions"],
    )
    async def get_decision(
        decision_id: UUID,
        request: Request,
        _: FirewallDecidePrincipal,
    ) -> DecisionRecordResponse:
        records = cast(dict[str, DecisionRecordResponse], request.app.state.decision_records)
        record = records.get(str(decision_id))
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="decision not found")
        return record

    @app.post("/v1/execute", response_model=ExecutionResponse, tags=["execution"])
    async def execute_request(
        request: Request,
        body: ExecutionRequest,
        principal: FirewallExecutePrincipal,
    ) -> ExecutionResponse:
        result = run_pipeline(settings, body, principal)
        response = response_from_result(result)
        store_decision_record(request.app, result)
        context = ConnectorExecutionContext(
            user_id=principal.user_id,
            user_scopes=tuple(sorted(set(body.user_scopes) | set(principal.scopes))),
            tenant_id=principal.tenant_id,
            sandbox_root=settings.sandbox_root,
            dry_run=body.dry_run,
            request_id=str(result.envelope.request_id),
        )
        if result.final_decision.decision is Decision.ALLOW_WITH_SANDBOX:
            replay: SandboxReplayResult = request.app.state.sandbox_executor.replay_action(
                result.extraction.intent,
                result.final_decision,
                context,
                verify_rollback=body.verify_rollback,
            )
            return ExecutionResponse(
                decision=response.final_decision,
                trace=response.trace,
                audit_event=response.audit_event,
                sandbox_replay=replay.model_dump(mode="json"),
                executed=True,
                message="Action replayed inside sandbox.",
            )
        if result.final_decision.connector_execution_authorized:
            execution: ConnectorExecutionResult = request.app.state.connector_registry.execute(
                result.extraction.intent,
                result.final_decision,
                context,
            )
            return ExecutionResponse(
                decision=response.final_decision,
                trace=response.trace,
                audit_event=response.audit_event,
                execution=execution.model_dump(mode="json"),
                executed=True,
                message=execution.message,
            )
        return ExecutionResponse(
            decision=response.final_decision,
            trace=response.trace,
            audit_event=response.audit_event,
            executed=False,
            message=(
                f"Decision {result.final_decision.decision.value} does not authorize execution."
            ),
        )

    @app.get("/v1/audit/events", response_model=AuditEventsResponse, tags=["audit"])
    async def list_audit_events(
        _: AuditReadPrincipal,
        limit: int = 100,
    ) -> AuditEventsResponse:
        bounded_limit = max(1, min(limit, 1000))
        events = read_audit_events(settings.audit_log_path)
        selected = events[-bounded_limit:]
        return AuditEventsResponse(
            count=len(selected),
            events=tuple(event.model_dump(mode="json") for event in selected),
        )

    @app.get("/v1/policies", response_model=PolicySummaryResponse, tags=["policies"])
    async def list_policies(
        _: PolicyReadPrincipal,
    ) -> PolicySummaryResponse:
        bundle = load_policy_bundle(
            HybridPipelineConfig().policy_path,
            signature_key=settings.resolved_policy_signature_key(),
        )
        return PolicySummaryResponse(
            policy_version=bundle.version,
            rule_count=len(bundle.rules),
            rules=tuple(
                {
                    "rule_id": rule.rule_id,
                    "effect": rule.effect.value,
                    "decision": rule.decision.value if rule.decision is not None else None,
                    "hard_override": rule.hard_override,
                    "risk_score": rule.risk_score,
                }
                for rule in bundle.rules
            ),
        )

    @app.get(
        "/v1/dashboard/summary",
        response_model=DashboardSummaryResponse,
        tags=["dashboard"],
    )
    async def dashboard_summary(
        request: Request,
        _: AuditReadPrincipal,
    ) -> DashboardSummaryResponse:
        records = cast(dict[str, DecisionRecordResponse], request.app.state.decision_records)
        counts_by_route: dict[str, int] = {}
        for record in records.values():
            route = str(record.trace["route"])
            counts_by_route[route] = counts_by_route.get(route, 0) + 1
        queue: ApprovalQueue = request.app.state.approval_queue
        registry: ConnectorRegistry = request.app.state.connector_registry
        return DashboardSummaryResponse(
            service=settings.app_name,
            version=__version__,
            decision_count=len(records),
            decision_counts_by_route=counts_by_route,
            audit_event_count=len(read_audit_events(settings.audit_log_path)),
            approvals=queue.snapshot().model_dump(mode="json"),
            connector_state_hash=registry.state.stable_hash(),
        )

    @app.post(
        "/v1/security/scan-upload",
        response_model=SecurityUploadScanResponse,
        tags=["security"],
    )
    async def scan_security_upload(
        body: SecurityUploadScanRequest,
        _: FirewallDecidePrincipal,
    ) -> SecurityUploadScanResponse:
        try:
            content = base64.b64decode(body.content_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="content_b64 must contain valid base64",
            ) from exc
        return SecurityUploadScanResponse(
            scan=scan_upload(
                filename=body.filename,
                content=content,
                declared_mime_type=body.declared_mime_type,
                max_bytes=settings.max_upload_bytes,
            )
        )

    @app.get("/v1/approvals", tags=["approvals"])
    async def list_approvals(
        request: Request,
        _: ApprovalWritePrincipal,
    ) -> dict[str, Any]:
        queue: ApprovalQueue = request.app.state.approval_queue
        return {
            "snapshot": queue.snapshot().model_dump(mode="json"),
            "pending": [item.model_dump(mode="json") for item in queue.pending()],
        }

    @app.post("/v1/approvals", tags=["approvals"])
    async def create_approval(
        request: Request,
        body: ApprovalCreateRequest,
        _: ApprovalWritePrincipal,
    ) -> ApprovalWorkflowResponse:
        queue: ApprovalQueue = request.app.state.approval_queue
        try:
            approval_request = queue.create_request(body.intent, body.decision)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return ApprovalWorkflowResponse(
            approval_request=approval_request.model_dump(mode="json"),
            state=approval_request.state.value,
            message="Approval request created.",
        )

    @app.post("/v1/approvals/{approval_id}/approve", tags=["approvals"])
    async def approve_request(
        approval_id: UUID,
        request: Request,
        body: ApprovalActionRequest,
        _: ApprovalWritePrincipal,
    ) -> ApprovalWorkflowResponse:
        queue: ApprovalQueue = request.app.state.approval_queue
        try:
            result = queue.approve(
                approval_id,
                body.actor,
                reason=body.reason,
                step_up_code=body.step_up_code,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return approval_response(result)

    @app.post("/v1/approvals/{approval_id}/deny", tags=["approvals"])
    async def deny_request(
        approval_id: UUID,
        request: Request,
        body: ApprovalActionRequest,
        _: ApprovalWritePrincipal,
    ) -> ApprovalWorkflowResponse:
        queue: ApprovalQueue = request.app.state.approval_queue
        try:
            result = queue.deny(approval_id, body.actor, reason=body.reason)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return approval_response(result)

    @app.post("/v1/approvals/{approval_id}/escalate", tags=["approvals"])
    async def escalate_request(
        approval_id: UUID,
        request: Request,
        body: ApprovalEscalateRequest,
        _: ApprovalWritePrincipal,
    ) -> ApprovalWorkflowResponse:
        queue: ApprovalQueue = request.app.state.approval_queue
        try:
            result = queue.escalate(approval_id, reason=body.reason)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return approval_response(result)

    return app


def current_principal(
    credentials: HTTPAuthorizationCredentials | None,
) -> APIPrincipal:
    settings: Settings = get_settings()
    if credentials is None:
        return APIPrincipal(user_id="local-dev-user", scopes=COMMON_LOCAL_SCOPES)
    try:
        payload = jwt.decode(
            credentials.credentials,
            settings.resolved_jwt_secret(),
            algorithms=["HS256"],
            audience=settings.jwt_audience,
            issuer=settings.jwt_issuer,
        )
    except PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid bearer token",
        ) from exc
    role_value = payload.get("role", UserRole.EMPLOYEE.value)
    try:
        role = UserRole(str(role_value))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid role",
        ) from exc
    scopes_value = payload.get("scopes", payload.get("scope", ()))
    if isinstance(scopes_value, str):
        scopes = tuple(item for item in scopes_value.split() if item)
    elif isinstance(scopes_value, list | tuple):
        scopes = tuple(str(item) for item in scopes_value)
    else:
        scopes = ()
    subject = str(payload.get("sub", ""))
    if len(subject) < 2:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing subject")
    return APIPrincipal(
        user_id=subject,
        role=role,
        scopes=scopes,
        tenant_id=str(payload.get("tenant_id", "default")),
        authenticated=True,
    )


def enforce_rate_limit(app: FastAPI, principal: APIPrincipal, path: str) -> None:
    limit = int(app.state.rate_limit_per_minute)
    if limit <= 0:
        return
    now = time.monotonic()
    window_key = (principal.user_id, path)
    timestamps: deque[float] = app.state.rate_windows[window_key]
    while timestamps and now - timestamps[0] >= 60:
        timestamps.popleft()
    if len(timestamps) >= limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="rate limit exceeded",
        )
    timestamps.append(now)


def run_pipeline(
    settings: Settings,
    body: DecisionEvaluationRequest,
    principal: APIPrincipal,
) -> PipelineResult:
    scopes = tuple(sorted(set(body.user_scopes) | set(principal.scopes)))
    return run_hybrid_decision_pipeline(
        body.ingestion_request,
        body.extractor_context,
        config=HybridPipelineConfig(
            audit_log_path=settings.audit_log_path,
            audit_signing_key=settings.resolved_audit_signing_key(),
            policy_signature_key=settings.resolved_policy_signature_key(),
        ),
        policy_context=PolicyEvaluationContext(
            user_scopes=scopes,
            signature_key=settings.resolved_policy_signature_key(),
        ),
    )


def apply_security_headers(settings: Settings, response: Response) -> None:
    if not settings.secure_headers_enabled:
        return
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; frame-ancestors 'none'",
    )
    if settings.api_tls_enabled or settings.api_https_redirect:
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )


def enforce_csrf(settings: Settings, request: Request) -> Response | None:
    if not settings.csrf_protection_enabled:
        return None
    if request.method.upper() not in {"POST", "PUT", "PATCH", "DELETE"}:
        return None
    if "authorization" in request.headers:
        return None
    cookie_value = request.cookies.get(settings.csrf_cookie_name)
    if cookie_value is None:
        return None
    header_value = request.headers.get(settings.csrf_header_name)
    if not header_value or not hmac.compare_digest(header_value, cookie_value):
        return JSONResponse(
            {"detail": "csrf token missing or invalid"},
            status_code=status.HTTP_403_FORBIDDEN,
        )
    return None


def evaluate_and_store(
    app: FastAPI,
    settings: Settings,
    body: DecisionEvaluationRequest,
    principal: APIPrincipal,
) -> DecisionEvaluationResponse:
    result = run_pipeline(settings, body, principal)
    store_decision_record(app, result)
    return response_from_result(result)


def response_from_result(result: PipelineResult) -> DecisionEvaluationResponse:
    return DecisionEvaluationResponse(
        final_decision=result.final_decision.model_dump(mode="json"),
        trace=result.trace.model_dump(mode="json"),
        audit_event=result.audit_event.model_dump(mode="json"),
    )


def store_decision_record(app: FastAPI, result: PipelineResult) -> None:
    record = DecisionRecordResponse(
        envelope=result.envelope.model_dump(mode="json"),
        extraction=result.extraction.model_dump(mode="json"),
        policy_evaluation=result.policy_evaluation.model_dump(mode="json"),
        risk_assessment=result.risk_assessment.model_dump(mode="json"),
        final_decision=result.final_decision.model_dump(mode="json"),
        trace=result.trace.model_dump(mode="json"),
        audit_event=result.audit_event.model_dump(mode="json"),
    )
    app.state.decision_records[str(result.final_decision.decision_id)] = record


def read_audit_events(path: Path) -> tuple[AuditEvent, ...]:
    if not path.exists():
        return ()
    events: list[AuditEvent] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(AuditEvent.model_validate_json(line))
    return tuple(events)


def approval_response(result: ApprovalActionResult) -> ApprovalWorkflowResponse:
    return ApprovalWorkflowResponse(
        approval_request=result.approval_request.model_dump(mode="json"),
        accepted=result.accepted,
        state=result.state.value,
        message=result.message,
        findings=tuple(finding.value for finding in result.findings),
        grant=result.grant.model_dump(mode="json") if result.grant else None,
        step_up_challenge=(
            result.step_up_challenge.model_dump(mode="json") if result.step_up_challenge else None
        ),
    )
