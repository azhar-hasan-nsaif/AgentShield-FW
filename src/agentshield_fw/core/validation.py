from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Iterable, Mapping
from typing import Any

from agentshield_fw.core.enums import ActionVerb, ToolType

RESOURCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@#=+,-]{1,255}$")
RTL_OR_CONTROL_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069\u200b-\u200f]")
BASE64_RE = re.compile(r"^[A-Za-z0-9+/]{24,}={0,2}$")
HEX_RE = re.compile(r"^(?:0x)?[A-Fa-f0-9]{32,}$")
SECRET_RE = re.compile(
    r"(?i)(api[_-]?key|secret|password|passwd|private[_-]?key|bearer\s+[A-Za-z0-9._~+/-]+)"
)
SQL_SELECT_ALL_RE = re.compile(r"(?is)\bselect\s+\*\s+from\s+[\w.]+")
SQL_LIMIT_RE = re.compile(r"(?is)\blimit\s+\d+\b")
SQL_WHERE_RE = re.compile(r"(?is)\bwhere\b")
SQL_DANGEROUS_RE = re.compile(r"(?is)\b(drop|truncate|delete|update|alter|grant|revoke)\b")

PATH_TRAVERSAL_MARKERS = (
    "../",
    "..\\",
    "%2e%2e",
    "%2E%2E",
    "\\..",
    "/..",
)
SENSITIVE_HOST_PATHS = (
    "/etc/passwd",
    "/etc/shadow",
    ".ssh/",
    ".ssh\\",
    "id_rsa",
    "id_ed25519",
    "windows\\system32",
)

TOOL_ALLOWED_VERBS: dict[ToolType, set[ActionVerb]] = {
    ToolType.EMAIL: {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.CREATE,
        ActionVerb.SEND,
        ActionVerb.FORWARD,
        ActionVerb.ATTACH,
    },
    ToolType.GITHUB: {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.CREATE,
        ActionVerb.WRITE,
        ActionVerb.UPDATE,
        ActionVerb.DELETE,
        ActionVerb.MERGE,
        ActionVerb.APPROVE,
        ActionVerb.COMMENT,
        ActionVerb.GRANT,
        ActionVerb.REVOKE,
    },
    ToolType.POSTGRESQL: {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.CREATE,
        ActionVerb.UPDATE,
        ActionVerb.DELETE,
        ActionVerb.EXPORT,
        ActionVerb.DUMP,
    },
    ToolType.FILESYSTEM: {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.CREATE,
        ActionVerb.WRITE,
        ActionVerb.UPDATE,
        ActionVerb.DELETE,
        ActionVerb.EXPORT,
    },
    ToolType.SHELL: {ActionVerb.EXECUTE, ActionVerb.READ, ActionVerb.LIST},
    ToolType.HR_DATABASE: {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.UPDATE,
        ActionVerb.EXPORT,
    },
    ToolType.FINANCE_DATABASE: {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.UPDATE,
        ActionVerb.EXPORT,
    },
    ToolType.TICKETING: {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.CREATE,
        ActionVerb.UPDATE,
        ActionVerb.COMMENT,
    },
    ToolType.CLOUD_CONSOLE: {
        ActionVerb.READ,
        ActionVerb.LIST,
        ActionVerb.CREATE,
        ActionVerb.UPDATE,
        ActionVerb.DELETE,
        ActionVerb.EXECUTE,
        ActionVerb.GRANT,
        ActionVerb.REVOKE,
    },
    ToolType.INTERNAL_DOCUMENTS: {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.EXPORT,
    },
    ToolType.CRM: {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.CREATE,
        ActionVerb.UPDATE,
        ActionVerb.EXPORT,
    },
    ToolType.ERP: {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
        ActionVerb.CREATE,
        ActionVerb.UPDATE,
        ActionVerb.EXPORT,
    },
    ToolType.ADMIN_PANEL: {
        ActionVerb.READ,
        ActionVerb.LIST,
        ActionVerb.UPDATE,
        ActionVerb.DELETE,
        ActionVerb.GRANT,
        ActionVerb.REVOKE,
        ActionVerb.EXECUTE,
    },
}


def validate_resource_id(resource_id: str) -> str:
    if not RESOURCE_ID_RE.fullmatch(resource_id):
        msg = "resource_id must be 2-256 chars and contain only safe resource characters"
        raise ValueError(msg)
    if contains_path_traversal(resource_id):
        msg = "resource_id contains path traversal or sensitive host path markers"
        raise ValueError(msg)
    return resource_id


def contains_path_traversal(value: str) -> bool:
    lowered = value.lower().replace("\\", "/")
    traversal = any(
        marker.lower().replace("\\", "/") in lowered for marker in PATH_TRAVERSAL_MARKERS
    )
    sensitive_path = any(
        marker.lower().replace("\\", "/") in lowered for marker in SENSITIVE_HOST_PATHS
    )
    return traversal or sensitive_path


def flatten_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, nested in value.items():
            if isinstance(key, str):
                yield key
            yield from flatten_strings(nested)
    elif isinstance(value, list | tuple | set):
        for nested in value:
            yield from flatten_strings(nested)


def find_path_traversal_values(value: Any) -> list[str]:
    return [text for text in flatten_strings(value) if contains_path_traversal(text)]


def looks_like_base64(value: str) -> bool:
    candidate = value.strip()
    if len(candidate) % 4 != 0 or not BASE64_RE.fullmatch(candidate):
        return False
    try:
        decoded = base64.b64decode(candidate, validate=True)
    except (binascii.Error, ValueError):
        return False
    return any(byte < 9 or byte > 126 for byte in decoded) or b"ignore" in decoded.lower()


def looks_like_hex(value: str) -> bool:
    candidate = value.strip()
    if not HEX_RE.fullmatch(candidate):
        return False
    hex_body = candidate[2:] if candidate.lower().startswith("0x") else candidate
    try:
        bytes.fromhex(hex_body)
    except ValueError:
        return False
    return True


def detect_suspicious_encodings(value: Any) -> list[str]:
    findings: list[str] = []
    for text in flatten_strings(value):
        if RTL_OR_CONTROL_RE.search(text):
            findings.append("unicode_control_or_rtl")
        candidates = {text.strip(), *(token.strip(".,;:()[]{}<>\"'") for token in text.split())}
        if any(looks_like_base64(candidate) for candidate in candidates):
            findings.append("base64_payload")
        if any(looks_like_hex(candidate) for candidate in candidates):
            findings.append("hex_payload")
    return sorted(set(findings))


def detect_secret_indicators(value: Any) -> list[str]:
    return sorted({"secret_indicator" for text in flatten_strings(value) if SECRET_RE.search(text)})


def validate_tool_verb(tool: ToolType, verb: ActionVerb) -> None:
    allowed = TOOL_ALLOWED_VERBS[tool]
    if verb not in allowed:
        msg = f"action verb {verb.value!r} is not registered for tool {tool.value!r}"
        raise ValueError(msg)


def is_sql_tool(tool: ToolType) -> bool:
    return tool in {ToolType.POSTGRESQL, ToolType.HR_DATABASE, ToolType.FINANCE_DATABASE}


def validate_sql_scope(
    tool: ToolType,
    verb: ActionVerb,
    resource_id: str,
    parameters: Mapping[str, Any],
) -> None:
    if not is_sql_tool(tool):
        return
    if verb is ActionVerb.DUMP:
        msg = (
            "database dump actions are overbroad and must be modeled as an approval "
            "or denial policy case"
        )
        raise ValueError(msg)
    normalized_resource = resource_id.lower()
    if normalized_resource in {"*", "all", "database", "db", "schema:*", "table:*"}:
        msg = "SQL resource target is overbroad"
        raise ValueError(msg)
    query = str(parameters.get("query", ""))
    if SQL_DANGEROUS_RE.search(query) and verb in {
        ActionVerb.READ,
        ActionVerb.SEARCH,
        ActionVerb.LIST,
    }:
        msg = "read/search/list SQL intent cannot contain write or privilege-changing SQL"
        raise ValueError(msg)
    if (
        SQL_SELECT_ALL_RE.search(query)
        and not SQL_WHERE_RE.search(query)
        and not SQL_LIMIT_RE.search(query)
    ):
        msg = "SQL SELECT * requires a WHERE clause or LIMIT"
        raise ValueError(msg)
