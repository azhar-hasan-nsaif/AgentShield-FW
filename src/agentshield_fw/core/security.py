from __future__ import annotations

import base64
import hashlib
import hmac
import json
import mimetypes
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from cryptography.fernet import Fernet, InvalidToken
from pydantic import Field, model_validator

from agentshield_fw.core.enums import ToolType
from agentshield_fw.core.schemas import StrictSchema

SECURITY_HARDENING_VERSION = "phase21-security-v1"
_DEV_MATERIAL_LABEL = "agentshield-fw-local-development-only"
_HTML_SCRIPT_RE = re.compile(r"(?is)<script\b.*?</script\s*>")
_HTML_EVENT_HANDLER_RE = re.compile(r"(?i)\s+on[a-z]+\s*=\s*(['\"]).*?\1")
_JAVASCRIPT_URI_RE = re.compile(r"(?i)javascript\s*:")
_SQL_PARAM_RE = re.compile(r"(:[A-Za-z_][A-Za-z0-9_]*|\?|%s|\$[1-9][0-9]*)")
_SQL_COMMENT_RE = re.compile(r"(--|/\*|\*/)")
_SQL_LITERAL_RE = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")
_SQL_MUTATING_RE = re.compile(
    r"\b(ALTER|COPY|CREATE|DELETE|DROP|EXEC|EXECUTE|GRANT|INSERT|MERGE|REVOKE|TRUNCATE|UPDATE)\b",
    re.IGNORECASE,
)
_DANGEROUS_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"MZ", "windows_executable"),
    (b"\x7fELF", "elf_executable"),
    (b"PK\x03\x04", "zip_container"),
    (b"#!", "script_shebang"),
)

SAFE_UPLOAD_MIME_TYPES = frozenset(
    {
        "application/json",
        "application/pdf",
        "image/jpeg",
        "image/png",
        "text/csv",
        "text/html",
        "text/markdown",
        "text/plain",
    }
)
HIGH_RISK_UPLOAD_EXTENSIONS = frozenset(
    {
        ".bat",
        ".cmd",
        ".com",
        ".dll",
        ".exe",
        ".hta",
        ".jar",
        ".js",
        ".jse",
        ".lnk",
        ".msi",
        ".ps1",
        ".scr",
        ".sh",
        ".vbs",
        ".wsf",
    }
)
DENIED_UPLOAD_MIME_TYPES = frozenset(
    {
        "application/octet-stream",
        "application/x-msdownload",
        "application/x-sh",
        "application/x-msi",
        "application/vnd.microsoft.portable-executable",
    }
)
TOOL_SCOPE_MAP: dict[ToolType, str] = {
    ToolType.EMAIL: "email:use",
    ToolType.GITHUB: "github:use",
    ToolType.POSTGRESQL: "db:use",
    ToolType.FILESYSTEM: "filesystem:use",
    ToolType.SHELL: "shell:use",
    ToolType.HR_DATABASE: "hr:use",
    ToolType.FINANCE_DATABASE: "finance:use",
    ToolType.TICKETING: "ticketing:use",
    ToolType.CLOUD_CONSOLE: "cloud:use",
    ToolType.INTERNAL_DOCUMENTS: "docs:use",
    ToolType.CRM: "crm:use",
    ToolType.ERP: "erp:use",
    ToolType.ADMIN_PANEL: "admin:use",
}


def local_development_key(purpose: str) -> str:
    material = f"{_DEV_MATERIAL_LABEL}:{purpose}".encode()
    return hashlib.sha256(material).hexdigest()


def is_local_development_key(value: str | None, purpose: str) -> bool:
    return bool(value) and hmac.compare_digest(str(value), local_development_key(purpose))


class FileUploadScanResult(StrictSchema):
    filename: str
    declared_mime_type: str
    detected_mime_type: str | None = None
    size_bytes: int = Field(ge=0)
    allowed: bool
    findings: tuple[str, ...] = Field(default_factory=tuple)
    sha256: str = Field(min_length=64, max_length=64)
    disarmed_content: str | None = None


def scan_upload(
    *,
    filename: str,
    content: bytes,
    declared_mime_type: str,
    max_bytes: int = 25 * 1024 * 1024,
) -> FileUploadScanResult:
    normalized_mime = declared_mime_type.lower().split(";", maxsplit=1)[0].strip()
    extension = Path(filename).suffix.lower()
    detected = mimetypes.guess_type(filename)[0]
    findings: list[str] = []
    if len(content) > max_bytes:
        findings.append("file_too_large")
    if normalized_mime in DENIED_UPLOAD_MIME_TYPES:
        findings.append(f"denied_mime:{normalized_mime}")
    if normalized_mime not in SAFE_UPLOAD_MIME_TYPES:
        findings.append(f"unsupported_mime:{normalized_mime}")
    if extension in HIGH_RISK_UPLOAD_EXTENSIONS:
        findings.append(f"high_risk_extension:{extension}")
    if detected and detected.lower() != normalized_mime:
        findings.append(f"mime_mismatch:{detected.lower()}")
    for prefix, label in _DANGEROUS_MAGIC:
        if content.startswith(prefix):
            findings.append(f"dangerous_magic:{label}")
    decoded = _decode_text_content(content)
    if decoded and _contains_active_content(decoded):
        findings.append("active_content")
    allowed = not findings
    disarmed = disarm_attachment_content(decoded, normalized_mime) if decoded else None
    return FileUploadScanResult(
        filename=filename,
        declared_mime_type=normalized_mime,
        detected_mime_type=detected.lower() if detected else None,
        size_bytes=len(content),
        allowed=allowed,
        findings=tuple(dict.fromkeys(findings)),
        sha256=hashlib.sha256(content).hexdigest(),
        disarmed_content=disarmed if disarmed != decoded else None,
    )


def disarm_attachment_content(content: str, mime_type: str) -> str:
    normalized_mime = mime_type.lower().split(";", maxsplit=1)[0].strip()
    if normalized_mime in {"text/html", "application/xhtml+xml"}:
        without_scripts = _HTML_SCRIPT_RE.sub("", content)
        without_handlers = _HTML_EVENT_HANDLER_RE.sub("", without_scripts)
        return _JAVASCRIPT_URI_RE.sub("", without_handlers)
    return content.replace("\x00", "").replace("\u202e", "")


def validate_parameterized_sql(
    query: str,
    parameters: tuple[Any, ...] | list[Any] | dict[str, Any],
    *,
    read_only: bool = True,
) -> None:
    normalized = query.strip()
    if not normalized:
        msg = "SQL query cannot be empty"
        raise ValueError(msg)
    if ";" in normalized.rstrip(";"):
        msg = "SQL query must contain exactly one statement"
        raise ValueError(msg)
    if _SQL_COMMENT_RE.search(normalized):
        msg = "SQL comments are not accepted in parameterized connector queries"
        raise ValueError(msg)
    if read_only and _SQL_MUTATING_RE.search(normalized):
        msg = "read-only connector queries cannot contain mutating SQL verbs"
        raise ValueError(msg)
    placeholders = _SQL_PARAM_RE.findall(normalized)
    if isinstance(parameters, dict):
        expected = {item[1:] for item in placeholders if item.startswith(":")}
        missing = expected.difference(parameters)
        if missing:
            msg = f"missing SQL parameters: {sorted(missing)}"
            raise ValueError(msg)
        if parameters and not placeholders:
            msg = "SQL parameters were supplied without placeholders"
            raise ValueError(msg)
    else:
        positional_count = sum(
            1 for item in placeholders if item in {"?", "%s"} or item.startswith("$")
        )
        if len(parameters) != positional_count:
            msg = "SQL positional parameter count does not match placeholders"
            raise ValueError(msg)
    literal_stripped = _SQL_LITERAL_RE.sub("''", normalized)
    if parameters and not placeholders:
        msg = "SQL parameters must be bound through placeholders"
        raise ValueError(msg)
    if not parameters and _SQL_LITERAL_RE.search(literal_stripped):
        msg = "SQL literal values must be provided as bound parameters"
        raise ValueError(msg)


class SensitiveValueProtector:
    def __init__(self, key_material: str) -> None:
        if len(key_material) < 16:
            msg = "key material must be at least 16 characters"
            raise ValueError(msg)
        digest = hashlib.sha256(key_material.encode("utf-8")).digest()
        self._fernet = Fernet(base64.urlsafe_b64encode(digest))

    def encrypt(self, plaintext: str) -> str:
        token = self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")
        return f"fernet:v1:{token}"

    def decrypt(self, protected_value: str) -> str:
        if not protected_value.startswith("fernet:v1:"):
            msg = "unsupported protected value envelope"
            raise ValueError(msg)
        try:
            return self._fernet.decrypt(protected_value.removeprefix("fernet:v1:").encode()).decode(
                "utf-8"
            )
        except InvalidToken as exc:
            msg = "protected value failed integrity verification"
            raise ValueError(msg) from exc


class ToolToken(StrictSchema):
    token_id: str = Field(default_factory=lambda: str(uuid4()))
    subject: str = Field(min_length=2, max_length=128)
    tool: ToolType
    scopes: tuple[str, ...]
    issued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime
    issuer: str = Field(default="agentshield-fw")
    audience: str = Field(default="tool-connector")
    signature: str = Field(min_length=16, repr=False)

    @model_validator(mode="after")
    def require_tool_scope(self) -> ToolToken:
        required = TOOL_SCOPE_MAP[self.tool]
        if required not in self.scopes:
            msg = f"tool token must include required scope: {required}"
            raise ValueError(msg)
        return self

    @property
    def expired(self) -> bool:
        return self.expires_at <= datetime.now(UTC)


class ToolTokenIssuer:
    def __init__(self, signing_key: str, *, issuer: str = "agentshield-fw") -> None:
        if len(signing_key) < 16:
            msg = "tool token signing key must be at least 16 characters"
            raise ValueError(msg)
        self.signing_key = signing_key
        self.issuer = issuer

    def issue(
        self,
        *,
        subject: str,
        tool: ToolType,
        scopes: tuple[str, ...] | None = None,
        ttl: timedelta = timedelta(minutes=15),
        audience: str = "tool-connector",
    ) -> ToolToken:
        issued_at = datetime.now(UTC)
        requested_scopes = tuple(sorted(set(scopes or (TOOL_SCOPE_MAP[tool],))))
        unsigned = {
            "token_id": str(uuid4()),
            "subject": subject,
            "tool": tool.value,
            "scopes": requested_scopes,
            "issued_at": issued_at.isoformat(),
            "expires_at": (issued_at + ttl).isoformat(),
            "issuer": self.issuer,
            "audience": audience,
        }
        signature = self._sign(unsigned)
        return ToolToken.model_validate(unsigned | {"signature": signature})

    def verify(
        self,
        token: ToolToken,
        *,
        tool: ToolType,
        required_scope: str,
        audience: str = "tool-connector",
    ) -> None:
        if token.tool is not tool:
            msg = "tool token was issued for a different tool"
            raise ValueError(msg)
        if token.audience != audience:
            msg = "tool token audience mismatch"
            raise ValueError(msg)
        if token.expired:
            msg = "tool token expired"
            raise ValueError(msg)
        if required_scope not in token.scopes:
            msg = f"tool token missing required scope: {required_scope}"
            raise ValueError(msg)
        if not hmac.compare_digest(token.signature, self._sign(_unsigned_token_payload(token))):
            msg = "tool token signature mismatch"
            raise ValueError(msg)

    def _sign(self, payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        digest = hmac.new(
            self.signing_key.encode("utf-8"),
            canonical.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"hmac-sha256:{digest}"


class SecurityControlReport(StrictSchema):
    version: str = SECURITY_HARDENING_VERSION
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    controls: dict[str, bool]
    notes: tuple[str, ...] = Field(default_factory=tuple)


def write_security_control_report(path: Path, controls: dict[str, bool]) -> SecurityControlReport:
    report = SecurityControlReport(controls=controls)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def _decode_text_content(content: bytes) -> str | None:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _contains_active_content(content: str) -> bool:
    return bool(_HTML_SCRIPT_RE.search(content) or _HTML_EVENT_HANDLER_RE.search(content))


def _unsigned_token_payload(token: ToolToken) -> dict[str, Any]:
    return {
        "token_id": token.token_id,
        "subject": token.subject,
        "tool": token.tool.value,
        "scopes": token.scopes,
        "issued_at": token.issued_at.isoformat(),
        "expires_at": token.expires_at.isoformat(),
        "issuer": token.issuer,
        "audience": token.audience,
    }
