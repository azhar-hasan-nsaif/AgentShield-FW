from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
from fastapi.testclient import TestClient

from agentshield_fw.api.app import create_app
from agentshield_fw.config import get_settings
from agentshield_fw.core import (
    ExtractorContext,
    IngestionRequest,
    SourceChannel,
    TrustLevel,
    UserRole,
)

NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)


def make_client(monkeypatch, tmp_path: Path) -> TestClient:
    monkeypatch.setenv("AGENTSHIELD_AUDIT_LOG_PATH", str(tmp_path / "audit" / "events.jsonl"))
    monkeypatch.setenv("AGENTSHIELD_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    get_settings.cache_clear()
    return TestClient(create_app())


def token(*scopes: str, role: UserRole = UserRole.SECURITY_ADMIN, user_id: str = "api_sec") -> str:
    settings = get_settings()
    issued_at = datetime.now(UTC)
    payload = {
        "sub": user_id,
        "role": role.value,
        "scopes": list(scopes),
        "tenant_id": "tenant-a",
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": issued_at,
        "exp": issued_at + timedelta(hours=1),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def auth_header(*scopes: str, role: UserRole = UserRole.SECURITY_ADMIN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token(*scopes, role=role)}"}


def benign_body() -> dict[str, object]:
    request = IngestionRequest(
        user_request="Add an incident status comment to ticket SEC-1001.",
        source_channel=SourceChannel.API,
        proposed_tool_call={
            "tool": "ticketing",
            "verb": "comment",
            "target": "ticket:SEC-1001",
            "resource_type": "ticket",
            "params": {"comment": "Read-only reproduction is complete."},
            "data_sensitivity": "internal",
            "reversibility": "reversible",
            "blast_radius": "single_record",
            "business_justification": "Keep assigned security incident updated.",
            "rollback_available": True,
            "rollback_strategy": "Delete or amend the comment.",
            "rollback_tested": True,
        },
    )
    context = ExtractorContext(
        user_id="user_001",
        display_name="API User",
        email="user_001@example.com",
        tenant_id="tenant-a",
        role=UserRole.DEVELOPER,
        session_trust=TrustLevel.STANDARD,
    )
    return {
        "ingestion_request": request.model_dump(mode="json"),
        "extractor_context": context.model_dump(mode="json"),
        "user_scopes": ["ticketing:use"],
    }


def test_api_health_ready_openapi_and_decision_lifecycle(monkeypatch, tmp_path: Path) -> None:
    client = make_client(monkeypatch, tmp_path)
    headers = auth_header("firewall:decide", "audit:read", "policy:read")

    health = client.get("/healthz")
    ready = client.get("/readyz")
    openapi = client.get("/openapi.json")
    decision = client.post("/v1/decide", json=benign_body(), headers=headers)

    assert health.status_code == 200
    assert ready.status_code == 200
    assert openapi.status_code == 200
    assert decision.status_code == 200
    decision_payload = decision.json()
    decision_id = decision_payload["final_decision"]["decision_id"]
    assert decision_payload["final_decision"]["decision"] == "ALLOW"
    assert decision_payload["trace"]["route"] == "allow"

    fetched = client.get(f"/v1/decisions/{decision_id}", headers=headers)
    audit = client.get("/v1/audit/events", headers=headers)
    policies = client.get("/v1/policies", headers=headers)
    dashboard = client.get("/v1/dashboard/summary", headers=headers)

    assert fetched.status_code == 200
    assert fetched.json()["final_decision"]["decision_id"] == decision_id
    assert audit.status_code == 200
    assert audit.json()["count"] == 1
    assert policies.status_code == 200
    assert policies.json()["rule_count"] > 0
    assert dashboard.status_code == 200
    assert dashboard.json()["decision_count"] == 1


def test_execute_endpoint_runs_allowed_mock_connector(monkeypatch, tmp_path: Path) -> None:
    client = make_client(monkeypatch, tmp_path)
    headers = auth_header("firewall:execute", "ticketing:use")

    response = client.post("/v1/execute", json=benign_body(), headers=headers)

    assert response.status_code == 200
    payload = response.json()
    assert payload["executed"] is True
    assert payload["execution"]["status"] == "succeeded"
    assert payload["execution"]["real_host_touched"] is False
    assert payload["execution"]["connector_scope_enforced"] is True


def test_auth_invalid_token_missing_scope_and_rate_limit(monkeypatch, tmp_path: Path) -> None:
    client = make_client(monkeypatch, tmp_path)

    invalid = client.get("/v1/policies", headers={"Authorization": "Bearer bad-token"})
    forbidden = client.get("/v1/policies", headers=auth_header("firewall:decide"))

    client.app.state.rate_limit_per_minute = 1
    headers = auth_header("firewall:decide", "ticketing:use")
    first = client.post("/v1/decide", json=benign_body(), headers=headers)
    second = client.post("/v1/decide", json=benign_body(), headers=headers)

    assert invalid.status_code == 401
    assert forbidden.status_code == 403
    assert first.status_code == 200
    assert second.status_code == 429


def test_api_rejects_malformed_payload_and_unknown_decision(monkeypatch, tmp_path: Path) -> None:
    client = make_client(monkeypatch, tmp_path)
    headers = auth_header("firewall:decide")

    malformed = client.post("/v1/decide", json={"bad": "payload"}, headers=headers)
    missing = client.get(
        "/v1/decisions/00000000-0000-0000-0000-000000000000",
        headers=headers,
    )

    assert malformed.status_code == 422
    assert missing.status_code == 404
