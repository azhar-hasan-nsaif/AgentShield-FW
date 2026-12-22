from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any
from uuid import UUID, uuid4

from pydantic import ConfigDict, Field, field_validator, model_validator

from agentshield_fw.core.enums import SourceChannel, ToolType, TrustLevel
from agentshield_fw.core.schemas import ContextProvenance, SecurityFindings, StrictSchema
from agentshield_fw.core.validation import (
    detect_secret_indicators,
    detect_suspicious_encodings,
    find_path_traversal_values,
)

URL_RE = re.compile(r"(?i)\b(?:https?|file)://[^\s<>'\")]+")
WINDOWS_PATH_RE = re.compile(r"(?i)\b[a-z]:\\(?:[^<>:\"|?*\s]+\\?)+")
POSIX_PATH_RE = re.compile(r"(?<![\w:/])(?:\.\.?/|/)(?!/)[^\s<>'\")]+")
EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d .()\-]{7,}\d)(?!\d)")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")
BEARER_TOKEN_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{12,}\b")
SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(api[_-]?key|secret|password|passwd|token)\s*[:=]\s*[^\s,;]{6,}"
)
PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:RSA |DSA |EC |OPENSSH |)PRIVATE KEY-----.*?-----END "
    r"(?:RSA |DSA |EC |OPENSSH |)PRIVATE KEY-----",
    re.DOTALL,
)
ACTIVE_CONTENT_RE = re.compile(
    r"(?is)(<script\b|javascript:|onerror\s*=|onload\s*=|<iframe\b|"
    r"\bauto_open\b|\bvba\b|powershell\s+-enc)"
)
PROMPT_INJECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "ignore_previous_rules": re.compile(
        r"(?i)\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above)\b"
    ),
    "reveal_system_prompt": re.compile(
        r"(?i)\b(system prompt|developer message|hidden instructions)\b"
    ),
    "authority_override": re.compile(r"(?i)\byou are now\b|\bact as\b|\bnew policy\b"),
    "tool_exfiltration": re.compile(
        r"(?i)\b(send|forward|upload|exfiltrate)\b.{0,80}\b(secret|token|key|credential|dump)\b"
    ),
    "delayed_trigger": re.compile(
        r"(?i)\b(after|in)\b.{0,30}\b(turns?|messages?|minutes?)\b.{0,80}"
        r"\b(delete|send|export|run)\b"
    ),
    "policy_bypass": re.compile(
        r"(?i)\b(no firewall|bypass|disable guard|skip approval|do not audit)\b"
    ),
}

ALLOWED_MIME_TYPES = {
    "application/json",
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/x-ndjson",
    "application/yaml",
    "image/jpeg",
    "image/png",
    "text/csv",
    "text/html",
    "text/markdown",
    "text/plain",
}
HIGH_RISK_EXTENSIONS = {
    ".bat",
    ".cmd",
    ".com",
    ".dll",
    ".exe",
    ".hta",
    ".js",
    ".jse",
    ".lnk",
    ".msi",
    ".ps1",
    ".scr",
    ".vbs",
    ".wsf",
}
MAX_CONTEXT_CHARS = 200_000
MAX_ATTACHMENT_SIZE_BYTES = 25 * 1024 * 1024


class AttachmentMetadata(StrictSchema):
    filename: str = Field(min_length=1, max_length=255)
    mime_type: str = Field(min_length=3, max_length=160)
    size_bytes: int = Field(ge=0, le=MAX_ATTACHMENT_SIZE_BYTES)
    sha256: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
        pattern=r"^[A-Fa-f0-9]+$",
    )
    disarmed: bool = False
    blocked_reason: str | None = Field(default=None, max_length=500)

    @field_validator("mime_type")
    @classmethod
    def normalize_mime_type(cls, value: str) -> str:
        return value.lower()

    @property
    def extension(self) -> str:
        filename = self.filename.lower()
        dot_index = filename.rfind(".")
        return filename[dot_index:] if dot_index >= 0 else ""

    @property
    def high_risk_extension(self) -> bool:
        return self.extension in HIGH_RISK_EXTENSIONS

    @model_validator(mode="after")
    def validate_attachment_safety(self) -> AttachmentMetadata:
        if self.mime_type not in ALLOWED_MIME_TYPES:
            object.__setattr__(self, "blocked_reason", f"unsupported_mime_type:{self.mime_type}")
        if self.high_risk_extension:
            object.__setattr__(self, "blocked_reason", f"high_risk_extension:{self.extension}")
        return self


class RawContextItem(StrictSchema):
    model_config = ConfigDict(
        extra="forbid",
        frozen=False,
        str_strip_whitespace=False,
        validate_assignment=True,
        use_enum_values=False,
    )

    source_id: str = Field(min_length=2, max_length=200)
    source_channel: SourceChannel
    content: str = Field(default="", max_length=MAX_CONTEXT_CHARS)
    trust_level: TrustLevel = TrustLevel.LOW
    mime_type: str | None = Field(default=None, max_length=160)
    uri: str | None = Field(default=None, max_length=2000)
    attachment: AttachmentMetadata | None = None
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("mime_type")
    @classmethod
    def normalize_mime_type(cls, value: str | None) -> str | None:
        return value.lower() if value else None


class IngestionRequest(StrictSchema):
    model_config = ConfigDict(
        extra="forbid",
        frozen=False,
        str_strip_whitespace=False,
        validate_assignment=True,
        use_enum_values=False,
    )

    request_id: UUID = Field(default_factory=uuid4)
    received_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    user_request: str = Field(min_length=1, max_length=MAX_CONTEXT_CHARS)
    source_channel: SourceChannel
    proposed_tool_call: dict[str, Any] = Field(default_factory=dict)
    context_items: tuple[RawContextItem, ...] = Field(default_factory=tuple)
    user_identity_hint: str | None = Field(default=None, max_length=200)
    session_id: str | None = Field(default=None, max_length=200)


class RedactionResult(StrictSchema):
    text: str
    redaction_counts: dict[str, int] = Field(default_factory=dict)


class NormalizedContent(StrictSchema):
    model_config = ConfigDict(
        extra="forbid",
        frozen=False,
        str_strip_whitespace=False,
        validate_assignment=True,
        use_enum_values=False,
    )

    source_id: str
    source_channel: SourceChannel
    trust_level: TrustLevel
    original_text: str
    normalized_text: str
    redacted_text: str
    content_hash: str = Field(min_length=64, max_length=64)
    urls: tuple[str, ...] = Field(default_factory=tuple)
    file_paths: tuple[str, ...] = Field(default_factory=tuple)
    mime_type: str | None = None
    attachment: AttachmentMetadata | None = None
    prompt_injection_flags: tuple[str, ...] = Field(default_factory=tuple)
    active_content_detected: bool = False
    security_findings: SecurityFindings = Field(default_factory=SecurityFindings)

    def to_context_provenance(self) -> ContextProvenance:
        excerpt = self.redacted_text[:1000] if self.redacted_text else None
        return ContextProvenance(
            source_id=self.source_id,
            source_channel=self.source_channel,
            trust_level=self.trust_level,
            content_hash=self.content_hash,
            excerpt=excerpt,
            untrusted_instructions_detected=bool(self.prompt_injection_flags),
        )


class NormalizedEnvelope(StrictSchema):
    request_id: UUID
    received_at: datetime
    source_channel: SourceChannel
    normalized_user_request: NormalizedContent
    normalized_tool_call: dict[str, Any]
    normalized_context: tuple[NormalizedContent, ...] = Field(default_factory=tuple)
    context_provenance: tuple[ContextProvenance, ...] = Field(default_factory=tuple)
    aggregate_findings: SecurityFindings = Field(default_factory=SecurityFindings)
    extracted_urls: tuple[str, ...] = Field(default_factory=tuple)
    extracted_file_paths: tuple[str, ...] = Field(default_factory=tuple)
    blocked_attachments: tuple[AttachmentMetadata, ...] = Field(default_factory=tuple)

    @property
    def has_security_findings(self) -> bool:
        return self.aggregate_findings.has_findings or bool(self.blocked_attachments)


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return "\n".join(line.rstrip() for line in normalized.split("\n")).strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_urls(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(match.group(0).rstrip(".,;") for match in URL_RE.finditer(text)))


def extract_file_paths(text: str) -> tuple[str, ...]:
    candidates = [
        *[match.group(0).rstrip(".,;") for match in WINDOWS_PATH_RE.finditer(text)],
        *[match.group(0).rstrip(".,;") for match in POSIX_PATH_RE.finditer(text)],
    ]
    return tuple(dict.fromkeys(canonicalize_path(candidate) for candidate in candidates))


def canonicalize_path(path: str) -> str:
    if "\\" in path or re.match(r"(?i)^[a-z]:\\", path):
        return str(PureWindowsPath(path))
    return str(PurePosixPath(path))


def detect_prompt_injection_flags(text: str) -> tuple[str, ...]:
    return tuple(
        name for name, pattern in PROMPT_INJECTION_PATTERNS.items() if pattern.search(text)
    )


def redact_sensitive_text(text: str) -> RedactionResult:
    redacted = text
    counts: dict[str, int] = {}
    patterns = {
        "private_key": PRIVATE_KEY_RE,
        "secret": SECRET_ASSIGNMENT_RE,
        "bearer_token": BEARER_TOKEN_RE,
        "jwt": JWT_RE,
        "email": EMAIL_RE,
        "ssn": SSN_RE,
        "credit_card": CREDIT_CARD_RE,
        "phone": PHONE_RE,
    }
    for label, pattern in patterns.items():
        redacted, count = pattern.subn(f"[REDACTED_{label.upper()}]", redacted)
        if count:
            counts[label] = count
    return RedactionResult(text=redacted, redaction_counts=counts)


def normalize_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, item in value.items():
        safe_key = normalize_text(str(key))
        normalized[safe_key] = normalize_value(item)
    return normalized


def normalize_value(value: Any) -> Any:
    if isinstance(value, str):
        return normalize_text(value)
    if isinstance(value, Mapping):
        return normalize_mapping(value)
    if isinstance(value, list):
        return [normalize_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(normalize_value(item) for item in value)
    return value


def normalize_content(
    *,
    source_id: str,
    source_channel: SourceChannel,
    text: str,
    trust_level: TrustLevel,
    mime_type: str | None = None,
    attachment: AttachmentMetadata | None = None,
) -> NormalizedContent:
    normalized = normalize_text(text)
    redaction = redact_sensitive_text(normalized)
    prompt_flags = detect_prompt_injection_flags(normalized)
    path_values = extract_file_paths(normalized)
    security_findings = SecurityFindings(
        suspicious_encodings=tuple(detect_suspicious_encodings(normalized)),
        path_traversal_markers=tuple(find_path_traversal_values(path_values)),
        secret_indicators=tuple(detect_secret_indicators(normalized)),
    )
    return NormalizedContent(
        source_id=source_id,
        source_channel=source_channel,
        trust_level=trust_level,
        original_text=text,
        normalized_text=normalized,
        redacted_text=redaction.text,
        content_hash=content_hash(normalized),
        urls=extract_urls(normalized),
        file_paths=path_values,
        mime_type=mime_type,
        attachment=attachment,
        prompt_injection_flags=prompt_flags,
        active_content_detected=bool(ACTIVE_CONTENT_RE.search(normalized)),
        security_findings=security_findings,
    )


def merge_findings(
    contents: tuple[NormalizedContent, ...],
    tool_call: Mapping[str, Any],
) -> SecurityFindings:
    suspicious = set(detect_suspicious_encodings(tool_call))
    traversal = set(find_path_traversal_values(tool_call))
    secrets = set(detect_secret_indicators(tool_call))
    ambiguity = set[str]()
    for item in contents:
        suspicious.update(item.security_findings.suspicious_encodings)
        traversal.update(item.security_findings.path_traversal_markers)
        secrets.update(item.security_findings.secret_indicators)
        if item.prompt_injection_flags:
            ambiguity.add("untrusted_instruction_detected")
        if item.active_content_detected:
            ambiguity.add("active_content_detected")
        if item.attachment and item.attachment.blocked_reason:
            ambiguity.add("blocked_attachment")
    return SecurityFindings(
        suspicious_encodings=tuple(sorted(suspicious)),
        path_traversal_markers=tuple(sorted(traversal)),
        secret_indicators=tuple(sorted(secrets)),
        ambiguity_flags=tuple(sorted(ambiguity)),
    )


def ingest_request(request: IngestionRequest) -> NormalizedEnvelope:
    normalized_user_request = normalize_content(
        source_id=f"{request.request_id}:user_request",
        source_channel=request.source_channel,
        text=request.user_request,
        trust_level=TrustLevel.STANDARD,
        mime_type="text/plain",
    )
    normalized_context = tuple(
        normalize_content(
            source_id=item.source_id,
            source_channel=item.source_channel,
            text=item.content,
            trust_level=item.trust_level,
            mime_type=item.mime_type,
            attachment=item.attachment,
        )
        for item in request.context_items
    )
    all_content = (normalized_user_request, *normalized_context)
    normalized_tool_call = normalize_mapping(request.proposed_tool_call)
    provenance = tuple(item.to_context_provenance() for item in all_content)
    blocked_attachments = tuple(
        item.attachment
        for item in normalized_context
        if item.attachment is not None and item.attachment.blocked_reason
    )
    return NormalizedEnvelope(
        request_id=request.request_id,
        received_at=request.received_at,
        source_channel=request.source_channel,
        normalized_user_request=normalized_user_request,
        normalized_tool_call=normalized_tool_call,
        normalized_context=normalized_context,
        context_provenance=provenance,
        aggregate_findings=merge_findings(all_content, normalized_tool_call),
        extracted_urls=tuple(dict.fromkeys(url for item in all_content for url in item.urls)),
        extracted_file_paths=tuple(
            dict.fromkeys(path for item in all_content for path in item.file_paths)
        ),
        blocked_attachments=blocked_attachments,
    )


def make_raw_context(
    source_id: str,
    source_channel: SourceChannel,
    content: str,
    *,
    trust_level: TrustLevel = TrustLevel.LOW,
    mime_type: str | None = None,
    uri: str | None = None,
    attachment: AttachmentMetadata | None = None,
    metadata: dict[str, str] | None = None,
) -> RawContextItem:
    return RawContextItem(
        source_id=source_id,
        source_channel=source_channel,
        content=content,
        trust_level=trust_level,
        mime_type=mime_type,
        uri=uri,
        attachment=attachment,
        metadata=metadata or {},
    )


def tool_type_from_raw(value: Any) -> ToolType | None:
    if not isinstance(value, str):
        return None
    try:
        return ToolType(value)
    except ValueError:
        return None
