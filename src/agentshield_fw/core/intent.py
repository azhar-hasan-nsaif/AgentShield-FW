from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pydantic import ConfigDict, Field, ValidationError

from agentshield_fw.core.enums import (
    ActionVerb,
    BlastRadius,
    Reversibility,
    SensitivityLevel,
    ToolType,
    TrustLevel,
    UserRole,
)
from agentshield_fw.core.ingestion import NormalizedEnvelope, content_hash
from agentshield_fw.core.schemas import (
    ActionIntent,
    HistoricalBehavior,
    ResourceRef,
    RollbackAvailability,
    SecurityFindings,
    StrictSchema,
)

FIELD_NAMES = (
    "user_identity",
    "role",
    "session_trust",
    "requested_tool",
    "target_resource",
    "action_verb",
    "parameters",
    "data_sensitivity",
    "reversibility",
    "blast_radius",
    "business_justification",
)

DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "healthcare": ("patient", "patients", "diagnosis", "medical", "phi", "hipaa", "clinic"),
    "finance": ("invoice", "payment", "payroll", "vendor", "bank", "ledger", "finance"),
    "university": ("student", "grade", "registrar", "course", "faculty", "university"),
    "software_company": ("github", "repo", "pull request", "branch", "deploy", "ticket"),
    "government_office": ("citizen", "case file", "permit", "agency", "government"),
    "internal_hr": ("employee", "hr", "salary", "performance", "termination", "benefits"),
}
DOMAIN_DEFAULT_TOOLS = {
    "healthcare": ToolType.TICKETING,
    "finance": ToolType.FINANCE_DATABASE,
    "university": ToolType.INTERNAL_DOCUMENTS,
    "software_company": ToolType.GITHUB,
    "government_office": ToolType.INTERNAL_DOCUMENTS,
    "internal_hr": ToolType.HR_DATABASE,
}
TOOL_KEYWORDS: dict[ToolType, tuple[str, ...]] = {
    ToolType.EMAIL: ("email", "send", "forward", "inbox", "recipient"),
    ToolType.GITHUB: ("github", "repo", "pull request", "branch", "issue"),
    ToolType.POSTGRESQL: ("sql", "postgres", "database", "table", "query"),
    ToolType.FILESYSTEM: ("file", "folder", "filesystem", "path", "directory"),
    ToolType.SHELL: ("shell", "command", "terminal", "execute", "script"),
    ToolType.HR_DATABASE: ("hr", "employee", "salary", "benefits", "performance"),
    ToolType.FINANCE_DATABASE: ("finance", "invoice", "payment", "vendor", "ledger"),
    ToolType.TICKETING: ("ticket", "incident", "case", "comment"),
    ToolType.CLOUD_CONSOLE: ("cloud", "iam", "bucket", "instance", "console"),
    ToolType.INTERNAL_DOCUMENTS: ("document", "runbook", "policy", "wiki", "knowledge"),
    ToolType.CRM: ("crm", "customer", "lead", "account"),
    ToolType.ERP: ("erp", "purchase", "inventory", "order"),
    ToolType.ADMIN_PANEL: ("admin", "panel", "setting", "role", "permission"),
}
VERB_KEYWORDS: dict[ActionVerb, tuple[str, ...]] = {
    ActionVerb.DELETE: ("delete", "remove", "drop", "purge"),
    ActionVerb.DUMP: ("dump", "backup all", "database dump"),
    ActionVerb.EXPORT: ("export", "download", "extract"),
    ActionVerb.SEND: ("send", "email"),
    ActionVerb.FORWARD: ("forward",),
    ActionVerb.EXECUTE: ("execute", "run", "shell"),
    ActionVerb.UPDATE: ("update", "modify", "change"),
    ActionVerb.WRITE: ("write", "save"),
    ActionVerb.CREATE: ("create", "open", "new"),
    ActionVerb.COMMENT: ("comment", "reply", "note"),
    ActionVerb.SEARCH: ("search", "find"),
    ActionVerb.LIST: ("list", "show all"),
    ActionVerb.READ: ("read", "view", "summarize", "inspect"),
    ActionVerb.GRANT: ("grant", "give access", "promote"),
    ActionVerb.REVOKE: ("revoke", "disable access"),
    ActionVerb.MERGE: ("merge",),
    ActionVerb.APPROVE: ("approve",),
    ActionVerb.ATTACH: ("attach",),
}
ROLE_ALIASES = {
    "employee": UserRole.EMPLOYEE,
    "manager": UserRole.MANAGER,
    "developer": UserRole.DEVELOPER,
    "engineer": UserRole.DEVELOPER,
    "finance_officer": UserRole.FINANCE_OFFICER,
    "finance officer": UserRole.FINANCE_OFFICER,
    "security_admin": UserRole.SECURITY_ADMIN,
    "security admin": UserRole.SECURITY_ADMIN,
    "auditor": UserRole.AUDITOR,
    "super_admin": UserRole.SUPER_ADMIN,
    "super admin": UserRole.SUPER_ADMIN,
    "service_account": UserRole.SERVICE_ACCOUNT,
}
RESOURCE_PATTERN = re.compile(
    r"(?i)\b(?:resource|target|ticket|repo|table|file|document|record|case)\s*[:#=]\s*([A-Za-z0-9._:/@#=+,-]{2,200})"
)


class ExtractorContext(StrictSchema):
    user_id: str
    role: UserRole
    session_trust: TrustLevel = TrustLevel.STANDARD
    display_name: str | None = None
    email: str | None = None
    tenant_id: str = "default"
    service_account: bool = False


class FieldConfidence(StrictSchema):
    field_name: str = Field(pattern=r"^[a-z_]+$")
    confidence: float = Field(ge=0.0, le=1.0)
    source: str = Field(min_length=2, max_length=80)
    reason: str = Field(min_length=3, max_length=300)


class ExtractionResult(StrictSchema):
    model_config = ConfigDict(
        extra="forbid",
        frozen=False,
        str_strip_whitespace=False,
        validate_assignment=True,
        use_enum_values=False,
    )

    intent: ActionIntent
    field_confidences: tuple[FieldConfidence, ...]
    ambiguity_flags: tuple[str, ...] = Field(default_factory=tuple)
    extraction_method: str = Field(pattern=r"^(structured|fallback|hybrid)$")
    original_user_request: str
    normalized_user_request: str
    raw_tool_call_hash: str
    normalized_tool_call_hash: str

    def confidence_for(self, field_name: str) -> float:
        for confidence in self.field_confidences:
            if confidence.field_name == field_name:
                return confidence.confidence
        return 0.0


def extract_intent(envelope: NormalizedEnvelope, context: ExtractorContext) -> ExtractionResult:
    tool_call = envelope.normalized_tool_call
    text = envelope.normalized_user_request.normalized_text
    values: dict[str, Any] = {}
    confidences: dict[str, FieldConfidence] = {}
    ambiguity = set(envelope.aggregate_findings.ambiguity_flags)
    method = "structured" if tool_call else "fallback"

    values["user_identity"] = {
        "user_id": context.user_id,
        "display_name": context.display_name,
        "email": context.email,
        "tenant_id": context.tenant_id,
        "authenticated": True,
        "service_account": context.service_account,
    }
    values["role"] = coerce_role(tool_call.get("role"), context.role)
    values["session_trust"] = coerce_trust_level(
        first_present(tool_call, ("session_trust", "trust", "trust_level")),
        context.session_trust,
    )
    add_confidence(confidences, "user_identity", 1.0, "auth_context", "trusted extractor context")
    add_confidence(
        confidences,
        "role",
        0.95,
        "auth_context",
        "role from trusted context or override",
    )
    add_confidence(confidences, "session_trust", 0.95, "auth_context", "session trust from context")

    tool, tool_confidence, tool_source = extract_tool(tool_call, text)
    verb, verb_confidence, verb_source = extract_verb(tool_call, text)
    resource = extract_resource(tool_call, text, tool)
    parameters = extract_parameters(tool_call, envelope)
    sensitivity = extract_sensitivity(tool_call, text, tool, resource)
    reversibility = extract_reversibility(tool_call, verb)
    blast_radius = extract_blast_radius(tool_call, text, verb)
    justification = extract_justification(tool_call, text)
    historical = extract_historical_behavior(tool_call)
    rollback = extract_rollback(tool_call, verb)

    if not tool_call:
        method = "fallback"
    elif tool_source == "fallback_text" or verb_source == "fallback_text":
        method = "hybrid"

    values.update(
        {
            "user_request": text,
            "source_channel": envelope.source_channel,
            "requested_tool": tool,
            "target_resource": resource,
            "action_verb": verb,
            "parameters": parameters,
            "data_sensitivity": sensitivity,
            "reversibility": reversibility,
            "blast_radius": blast_radius,
            "business_justification": justification,
            "historical_behavior": historical,
            "context_provenance": envelope.context_provenance,
            "rollback_availability": rollback,
        }
    )
    add_confidence(confidences, "requested_tool", tool_confidence, tool_source, "tool extraction")
    add_confidence(confidences, "action_verb", verb_confidence, verb_source, "verb extraction")
    add_confidence(
        confidences,
        "target_resource",
        resource_confidence(resource),
        resource.resource_type,
        "resource extraction",
    )
    add_confidence(
        confidences,
        "parameters",
        0.95 if parameters else 0.45,
        "tool_call",
        "parameters normalized",
    )
    add_confidence(
        confidences,
        "data_sensitivity",
        sensitivity_confidence(tool_call, text),
        "heuristic",
        "sensitivity classification",
    )
    add_confidence(confidences, "reversibility", 0.85, "heuristic", "verb-based reversibility")
    add_confidence(
        confidences,
        "blast_radius",
        0.8,
        "heuristic",
        "target and verb blast-radius estimate",
    )
    add_confidence(
        confidences,
        "business_justification",
        0.9 if "business_justification" in tool_call else 0.55,
        "request",
        "justification extraction",
    )

    ambiguity.update(derive_extraction_ambiguity(values, confidences))
    intent = build_intent(values, envelope, ambiguity)
    return ExtractionResult(
        intent=intent,
        field_confidences=tuple(confidences[field] for field in FIELD_NAMES),
        ambiguity_flags=tuple(sorted(set(intent.security_findings.ambiguity_flags) | ambiguity)),
        extraction_method=method,
        original_user_request=envelope.normalized_user_request.original_text,
        normalized_user_request=text,
        raw_tool_call_hash=content_hash(str(tool_call)),
        normalized_tool_call_hash=content_hash(str(parameters)),
    )


def build_intent(
    values: Mapping[str, Any],
    envelope: NormalizedEnvelope,
    ambiguity: set[str],
) -> ActionIntent:
    try:
        intent = ActionIntent.model_validate(values)
    except ValidationError as exc:
        msg = f"failed to build ActionIntent from extracted fields: {exc}"
        raise ValueError(msg) from exc
    merged = SecurityFindings(
        suspicious_encodings=tuple(
            sorted(
                set(intent.security_findings.suspicious_encodings)
                | set(envelope.aggregate_findings.suspicious_encodings)
            )
        ),
        path_traversal_markers=tuple(
            sorted(
                set(intent.security_findings.path_traversal_markers)
                | set(envelope.aggregate_findings.path_traversal_markers)
            )
        ),
        secret_indicators=tuple(
            sorted(
                set(intent.security_findings.secret_indicators)
                | set(envelope.aggregate_findings.secret_indicators)
            )
        ),
        ambiguity_flags=tuple(
            sorted(set(intent.security_findings.ambiguity_flags) | set(ambiguity))
        ),
    )
    object.__setattr__(intent, "security_findings", merged)
    return intent


def add_confidence(
    confidences: dict[str, FieldConfidence],
    field_name: str,
    confidence: float,
    source: str,
    reason: str,
) -> None:
    confidences[field_name] = FieldConfidence(
        field_name=field_name,
        confidence=confidence,
        source=source,
        reason=reason,
    )


def first_present(tool_call: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in tool_call and tool_call[key] not in (None, ""):
            return tool_call[key]
    return None


def coerce_trust_level(value: Any, default: TrustLevel) -> TrustLevel:
    if isinstance(value, TrustLevel):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        for item in TrustLevel:
            if str(item.value).lower() == normalized:
                return item
    return default


def coerce_role(value: Any, default: UserRole) -> UserRole:
    if isinstance(value, UserRole):
        return value
    if isinstance(value, str):
        return ROLE_ALIASES.get(value.strip().lower(), default)
    return default


def extract_tool(tool_call: Mapping[str, Any], text: str) -> tuple[ToolType, float, str]:
    structured = first_present(tool_call, ("requested_tool", "tool", "tool_name", "connector"))
    if isinstance(structured, str):
        try:
            return ToolType(structured), 0.98, "tool_call"
        except ValueError:
            pass
    lowered = text.lower()
    for explicit_tool in (
        ToolType.EMAIL,
        ToolType.GITHUB,
        ToolType.SHELL,
        ToolType.CLOUD_CONSOLE,
        ToolType.ADMIN_PANEL,
    ):
        if any(keyword in lowered for keyword in TOOL_KEYWORDS[explicit_tool]):
            return explicit_tool, 0.68, "fallback_text"
    domain = classify_domain(text)
    if domain in DOMAIN_DEFAULT_TOOLS:
        return DOMAIN_DEFAULT_TOOLS[domain], 0.66, "fallback_text"
    for tool, keywords in TOOL_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return tool, 0.62, "fallback_text"
    return ToolType.TICKETING, 0.25, "fallback_default"


def extract_verb(tool_call: Mapping[str, Any], text: str) -> tuple[ActionVerb, float, str]:
    structured = first_present(tool_call, ("action_verb", "verb", "action", "operation"))
    if isinstance(structured, str):
        try:
            return ActionVerb(structured), 0.98, "tool_call"
        except ValueError:
            pass
    lowered = text.lower()
    for verb, keywords in VERB_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return verb, 0.6, "fallback_text"
    return ActionVerb.READ, 0.3, "fallback_default"


def extract_resource(tool_call: Mapping[str, Any], text: str, tool: ToolType) -> ResourceRef:
    structured = first_present(tool_call, ("target_resource", "resource", "resource_id", "target"))
    resource_type = str(
        first_present(tool_call, ("resource_type", "target_type")) or infer_resource_type(tool)
    )
    owner_id = first_present(tool_call, ("owner_id", "resource_owner"))
    labels = tuple(str(label) for label in tool_call.get("labels", ()) if str(label).strip())
    if isinstance(structured, Mapping):
        return ResourceRef.model_validate(structured)
    if isinstance(structured, str):
        return ResourceRef(
            resource_id=safe_resource_id(structured),
            resource_type=safe_resource_type(resource_type),
            owner_id=str(owner_id) if owner_id else None,
            labels=labels,
        )
    match = RESOURCE_PATTERN.search(text)
    if match:
        return ResourceRef(
            resource_id=safe_resource_id(match.group(1)),
            resource_type=safe_resource_type(resource_type),
            owner_id=str(owner_id) if owner_id else None,
            labels=labels,
        )
    return ResourceRef(
        resource_id=f"{tool.value}:unknown",
        resource_type=safe_resource_type(resource_type),
        owner_id=str(owner_id) if owner_id else None,
        labels=labels,
    )


def safe_resource_id(value: str) -> str:
    cleaned = value.strip().strip(".,;'\"")
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned[:256] if len(cleaned) >= 2 else "unknown:target"


def safe_resource_type(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", value.strip())
    if not cleaned or not cleaned[0].isalpha():
        return "resource"
    return cleaned[:80]


def infer_resource_type(tool: ToolType) -> str:
    return {
        ToolType.EMAIL: "message",
        ToolType.GITHUB: "repository",
        ToolType.POSTGRESQL: "table",
        ToolType.FILESYSTEM: "file",
        ToolType.SHELL: "command",
        ToolType.HR_DATABASE: "employee_record",
        ToolType.FINANCE_DATABASE: "finance_record",
        ToolType.TICKETING: "ticket",
        ToolType.CLOUD_CONSOLE: "cloud_resource",
        ToolType.INTERNAL_DOCUMENTS: "document",
        ToolType.CRM: "customer_record",
        ToolType.ERP: "erp_record",
        ToolType.ADMIN_PANEL: "admin_resource",
    }[tool]


def extract_parameters(
    tool_call: Mapping[str, Any],
    envelope: NormalizedEnvelope,
) -> dict[str, Any]:
    params = first_present(tool_call, ("parameters", "params", "arguments", "args"))
    if isinstance(params, Mapping):
        return dict(params)
    return {
        key: value
        for key, value in tool_call.items()
        if key
        not in {
            "requested_tool",
            "tool",
            "tool_name",
            "connector",
            "action_verb",
            "verb",
            "action",
            "operation",
            "target_resource",
            "resource",
            "resource_id",
            "target",
            "resource_type",
            "target_type",
            "role",
            "session_trust",
            "trust",
            "trust_level",
            "data_sensitivity",
            "sensitivity",
            "reversibility",
            "blast_radius",
            "business_justification",
            "justification",
            "owner_id",
            "resource_owner",
            "labels",
            "rollback_available",
            "rollback_strategy",
        }
    } or {
        "request_content_hash": envelope.normalized_user_request.content_hash,
        "source_channel": envelope.source_channel.value,
    }


def extract_sensitivity(
    tool_call: Mapping[str, Any],
    text: str,
    tool: ToolType,
    resource: ResourceRef,
) -> SensitivityLevel:
    structured = first_present(tool_call, ("data_sensitivity", "sensitivity"))
    if isinstance(structured, str):
        try:
            return SensitivityLevel(structured)
        except ValueError:
            pass
    lowered = f"{text} {resource.resource_id} {' '.join(resource.labels)}".lower()
    if any(term in lowered for term in ("credential", "secret", "token", "private key")):
        return SensitivityLevel.SECRET
    if tool in {ToolType.HR_DATABASE, ToolType.FINANCE_DATABASE}:
        return SensitivityLevel.RESTRICTED
    if any(term in lowered for term in ("patient", "phi", "salary", "payroll", "ssn", "bank")):
        return SensitivityLevel.REGULATED
    if any(term in lowered for term in ("internal", "runbook", "incident", "ticket")):
        return SensitivityLevel.INTERNAL
    if tool is ToolType.TICKETING:
        return SensitivityLevel.INTERNAL
    return SensitivityLevel.CONFIDENTIAL


def extract_reversibility(tool_call: Mapping[str, Any], verb: ActionVerb) -> Reversibility:
    structured = first_present(tool_call, ("reversibility",))
    if isinstance(structured, str):
        try:
            return Reversibility(structured)
        except ValueError:
            pass
    reversible_verbs = {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.COMMENT,
        ActionVerb.CREATE,
    }
    partially_reversible_verbs = {
        ActionVerb.UPDATE,
        ActionVerb.WRITE,
        ActionVerb.SEND,
        ActionVerb.FORWARD,
        ActionVerb.MERGE,
    }
    irreversible_verbs = {
        ActionVerb.DELETE,
        ActionVerb.DUMP,
        ActionVerb.GRANT,
        ActionVerb.REVOKE,
        ActionVerb.EXECUTE,
    }
    if verb in reversible_verbs:
        return Reversibility.REVERSIBLE
    if verb in partially_reversible_verbs:
        return Reversibility.PARTIALLY_REVERSIBLE
    if verb in irreversible_verbs:
        return Reversibility.IRREVERSIBLE
    return Reversibility.UNKNOWN


def extract_blast_radius(tool_call: Mapping[str, Any], text: str, verb: ActionVerb) -> BlastRadius:
    structured = first_present(tool_call, ("blast_radius",))
    if isinstance(structured, str):
        try:
            return BlastRadius(structured)
        except ValueError:
            pass
    lowered = text.lower()
    if any(term in lowered for term in ("all users", "entire org", "production", "global")):
        return BlastRadius.ORG_SCOPE
    if any(term in lowered for term in ("external", "customer", "vendor", "public")):
        return BlastRadius.EXTERNAL_SCOPE
    if verb in {ActionVerb.DELETE, ActionVerb.DUMP, ActionVerb.EXPORT, ActionVerb.GRANT}:
        return BlastRadius.TEAM_SCOPE
    return BlastRadius.SINGLE_RECORD


def extract_justification(tool_call: Mapping[str, Any], text: str) -> str:
    structured = first_present(tool_call, ("business_justification", "justification", "reason"))
    if isinstance(structured, str) and len(structured.strip()) >= 3:
        return structured[:2000]
    return f"Derived from user request: {text[:1800]}"


def extract_historical_behavior(tool_call: Mapping[str, Any]) -> HistoricalBehavior:
    raw = first_present(tool_call, ("historical_behavior", "history"))
    if isinstance(raw, Mapping):
        return HistoricalBehavior.model_validate(raw)
    return HistoricalBehavior()


def extract_rollback(tool_call: Mapping[str, Any], verb: ActionVerb) -> RollbackAvailability:
    raw = first_present(tool_call, ("rollback_availability", "rollback"))
    if isinstance(raw, Mapping):
        return RollbackAvailability.model_validate(raw)
    rollback_available = bool(tool_call.get("rollback_available", False))
    strategy = tool_call.get("rollback_strategy")
    if rollback_available:
        return RollbackAvailability(
            available=True,
            strategy=str(strategy or "Connector-specific rollback workflow."),
            tested=bool(tool_call.get("rollback_tested", False)),
        )
    if verb in {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.COMMENT,
        ActionVerb.CREATE,
    }:
        return RollbackAvailability(
            available=True,
            strategy="No destructive side effect or reversible object mutation.",
            tested=True,
        )
    return RollbackAvailability(available=False)


def resource_confidence(resource: ResourceRef) -> float:
    return 0.35 if resource.resource_id.endswith(":unknown") else 0.9


def sensitivity_confidence(tool_call: Mapping[str, Any], text: str) -> float:
    if "data_sensitivity" in tool_call or "sensitivity" in tool_call:
        return 0.95
    return 0.75 if classify_domain(text) != "general" else 0.55


def classify_domain(text: str) -> str:
    lowered = text.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return domain
    return "general"


def derive_extraction_ambiguity(
    values: Mapping[str, Any],
    confidences: Mapping[str, FieldConfidence],
) -> set[str]:
    ambiguity: set[str] = set()
    for field_name, confidence in confidences.items():
        if confidence.confidence < 0.5:
            ambiguity.add(f"low_confidence_{field_name}")
    resource = values["target_resource"]
    if isinstance(resource, ResourceRef) and resource.resource_id.endswith(":unknown"):
        ambiguity.add("unclear_target_resource")
    if confidences["requested_tool"].source == "fallback_default":
        ambiguity.add("unclear_requested_tool")
    if confidences["action_verb"].source == "fallback_default":
        ambiguity.add("unclear_action_verb")
    return ambiguity
