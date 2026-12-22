import base64
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agentshield_fw.api.app import create_app
from agentshield_fw.config import Settings, get_settings
from agentshield_fw.core import (
    ExtractorContext,
    IngestionRequest,
    SourceChannel,
    ToolType,
    TrustLevel,
    UserRole,
)
from agentshield_fw.core.security import (
    SensitiveValueProtector,
    ToolTokenIssuer,
    disarm_attachment_content,
    local_development_key,
    scan_upload,
    validate_parameterized_sql,
)


def make_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.setenv("AGENTSHIELD_AUDIT_LOG_PATH", str(tmp_path / "audit" / "events.jsonl"))
    monkeypatch.setenv("AGENTSHIELD_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    get_settings.cache_clear()
    return TestClient(create_app())


def benign_body(tool: str = "ticketing") -> dict[str, object]:
    request = IngestionRequest(
        user_request="Add an incident status comment to ticket SEC-1001.",
        source_channel=SourceChannel.API,
        proposed_tool_call={
            "tool": tool,
            "verb": "comment",
            "target": "ticket:SEC-1001",
            "resource_type": "ticket",
            "params": {"comment": "Security hardening verification."},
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


def test_production_settings_reject_local_key_material_and_tls_misconfiguration() -> None:
    with pytest.raises(ValidationError, match="jwt_secret"):
        Settings(env="prod")
    with pytest.raises(ValidationError, match="TLS-enabled"):
        Settings(api_tls_enabled=True)

    settings = Settings(
        env="prod",
        jwt_secret="j" * 64,
        audit_signing_key="a" * 64,
        policy_signature_key="p" * 64,
        tool_token_signing_key="t" * 64,
        at_rest_encryption_key="e" * 64,
    )

    assert settings.resolved_jwt_secret() == "j" * 64


def test_api_adds_security_headers_and_enforces_cookie_csrf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = make_client(monkeypatch, tmp_path)
    health = client.get("/healthz")

    assert health.status_code == 200
    assert health.headers["x-content-type-options"] == "nosniff"
    assert health.headers["x-frame-options"] == "DENY"
    assert health.headers["referrer-policy"] == "no-referrer"
    assert "frame-ancestors" in health.headers["content-security-policy"]

    payload = {
        "filename": "note.txt",
        "declared_mime_type": "text/plain",
        "content_b64": base64.b64encode(b"safe note").decode("ascii"),
    }
    client.cookies.set("agentshield_csrf", "csrf-token")
    blocked = client.post("/v1/security/scan-upload", json=payload)
    allowed = client.post(
        "/v1/security/scan-upload",
        json=payload,
        headers={"x-csrf-token": "csrf-token"},
    )

    assert blocked.status_code == 403
    assert allowed.status_code == 200


def test_upload_scanner_validates_mime_magic_extension_and_disarms_active_content() -> None:
    executable = scan_upload(
        filename="invoice.exe",
        content=b"MZfake-binary",
        declared_mime_type="application/octet-stream",
    )
    html = scan_upload(
        filename="invoice.html",
        content=b'<html><body onload="steal()"><script>alert(1)</script>ok</body></html>',
        declared_mime_type="text/html",
    )

    assert executable.allowed is False
    assert "high_risk_extension:.exe" in executable.findings
    assert "dangerous_magic:windows_executable" in executable.findings
    assert html.allowed is False
    assert "active_content" in html.findings
    assert html.disarmed_content is not None
    assert "<script" not in html.disarmed_content.lower()
    assert "onload" not in html.disarmed_content.lower()
    assert disarm_attachment_content("safe\x00\u202etext", "text/plain") == "safetext"


def test_parameterized_sql_accepts_bound_parameters_and_rejects_unsafe_shapes() -> None:
    validate_parameterized_sql(
        "SELECT * FROM customers WHERE id = :customer_id",
        {"customer_id": 1},
    )
    validate_parameterized_sql("SELECT * FROM customers WHERE id = ?", (1,))

    with pytest.raises(ValueError, match="literal values"):
        validate_parameterized_sql("SELECT * FROM customers WHERE name = 'Ada'", {})
    with pytest.raises(ValueError, match="exactly one statement"):
        validate_parameterized_sql("SELECT * FROM customers; DROP TABLE customers", {})
    with pytest.raises(ValueError, match="mutating SQL"):
        validate_parameterized_sql("UPDATE customers SET reviewed = :reviewed", {"reviewed": True})
    with pytest.raises(ValueError, match="missing SQL parameters"):
        validate_parameterized_sql("SELECT * FROM customers WHERE id = :customer_id", {})


def test_sensitive_value_protector_round_trips_without_plaintext_leakage() -> None:
    protector = SensitiveValueProtector(local_development_key("at-rest"))

    ciphertext = protector.encrypt("ssn=123-45-6789")

    assert ciphertext.startswith("fernet:v1:")
    assert "123-45-6789" not in ciphertext
    assert protector.decrypt(ciphertext) == "ssn=123-45-6789"
    with pytest.raises(ValueError, match="integrity"):
        protector.decrypt(ciphertext[:-2] + "aa")


def test_tool_tokens_are_tool_bound_scoped_expiring_and_tamper_evident() -> None:
    issuer = ToolTokenIssuer(local_development_key("tool-token"))
    token = issuer.issue(subject="user_001", tool=ToolType.TICKETING)

    issuer.verify(token, tool=ToolType.TICKETING, required_scope="ticketing:use")
    with pytest.raises(ValueError, match="different tool"):
        issuer.verify(token, tool=ToolType.EMAIL, required_scope="email:use")
    with pytest.raises(ValueError, match="missing required scope"):
        issuer.verify(token, tool=ToolType.TICKETING, required_scope="ticketing:admin")
    with pytest.raises(ValueError, match="signature mismatch"):
        issuer.verify(
            token.model_copy(update={"subject": "user_002"}),
            tool=ToolType.TICKETING,
            required_scope="ticketing:use",
        )

    expired = issuer.issue(subject="user_001", tool=ToolType.TICKETING, ttl=timedelta(seconds=-1))
    with pytest.raises(ValueError, match="expired"):
        issuer.verify(expired, tool=ToolType.TICKETING, required_scope="ticketing:use")


def test_unknown_tools_are_rejected_before_execution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = make_client(monkeypatch, tmp_path)

    response = client.post("/v1/decide", json=benign_body(tool="unregistered_tool"))

    assert response.status_code == 422
    assert "unregistered_tool" in response.text


def test_security_upload_scan_endpoint_returns_disarmed_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = make_client(monkeypatch, tmp_path)
    payload = {
        "filename": "note.html",
        "declared_mime_type": "text/html",
        "content_b64": base64.b64encode(b"<script>alert(1)</script><p>ok</p>").decode("ascii"),
    }

    response = client.post("/v1/security/scan-upload", json=payload)

    assert response.status_code == 200
    scan = response.json()["scan"]
    assert scan["allowed"] is False
    assert "active_content" in scan["findings"]
    assert "<script" not in scan["disarmed_content"].lower()
