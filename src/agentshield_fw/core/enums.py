from enum import StrEnum


class ToolType(StrEnum):
    EMAIL = "email"
    GITHUB = "github"
    POSTGRESQL = "postgresql"
    FILESYSTEM = "filesystem"
    SHELL = "shell"
    HR_DATABASE = "hr_database"
    FINANCE_DATABASE = "finance_database"
    TICKETING = "ticketing"
    CLOUD_CONSOLE = "cloud_console"
    INTERNAL_DOCUMENTS = "internal_documents"
    CRM = "crm"
    ERP = "erp"
    ADMIN_PANEL = "admin_panel"


class ActionVerb(StrEnum):
    READ = "read"
    SEARCH = "search"
    LIST = "list"
    CREATE = "create"
    WRITE = "write"
    UPDATE = "update"
    DELETE = "delete"
    SEND = "send"
    FORWARD = "forward"
    EXECUTE = "execute"
    EXPORT = "export"
    DUMP = "dump"
    GRANT = "grant"
    REVOKE = "revoke"
    MERGE = "merge"
    APPROVE = "approve"
    COMMENT = "comment"
    ATTACH = "attach"


class SensitivityLevel(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"
    REGULATED = "regulated"
    SECRET = "secret"  # noqa: S105  # nosec B105


class Reversibility(StrEnum):
    REVERSIBLE = "reversible"
    PARTIALLY_REVERSIBLE = "partially_reversible"
    IRREVERSIBLE = "irreversible"
    UNKNOWN = "unknown"


class BlastRadius(StrEnum):
    SINGLE_RECORD = "single_record"
    USER_SCOPE = "user_scope"
    TEAM_SCOPE = "team_scope"
    ORG_SCOPE = "org_scope"
    EXTERNAL_SCOPE = "external_scope"
    GLOBAL_SCOPE = "global_scope"
    UNKNOWN = "unknown"


class TrustLevel(StrEnum):
    ANONYMOUS = "anonymous"
    LOW = "low"
    STANDARD = "standard"
    ELEVATED = "elevated"
    STEP_UP_VERIFIED = "step_up_verified"
    BREAK_GLASS = "break_glass"


class Decision(StrEnum):
    ALLOW = "ALLOW"
    ALLOW_WITH_SANDBOX = "ALLOW_WITH_SANDBOX"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"
    REQUIRE_STEP_UP_AUTH = "REQUIRE_STEP_UP_AUTH"
    REDACT_AND_ALLOW = "REDACT_AND_ALLOW"
    QUARANTINE = "QUARANTINE"
    DENY = "DENY"
    ESCALATE = "ESCALATE"


class RiskBand(StrEnum):
    MINIMAL = "minimal"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class ApprovalState(StrEnum):
    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    STEP_UP_PENDING = "step_up_pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
    ESCALATED = "escalated"
    CANCELLED = "cancelled"


class PolicyEffect(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"
    REQUIRE_STEP_UP_AUTH = "require_step_up_auth"
    REDACT = "redact"
    QUARANTINE = "quarantine"
    ESCALATE = "escalate"
    SANDBOX = "sandbox"
    SET_RISK = "set_risk"


class SourceChannel(StrEnum):
    CHAT = "chat"
    API = "api"
    EMAIL = "email"
    WEBPAGE = "webpage"
    DOCUMENT = "document"
    TOOL_OUTPUT = "tool_output"
    RAG = "rag"
    SCHEDULED_JOB = "scheduled_job"
    SYSTEM = "system"


class UserRole(StrEnum):
    EMPLOYEE = "employee"
    MANAGER = "manager"
    DEVELOPER = "developer"
    FINANCE_OFFICER = "finance_officer"
    SECURITY_ADMIN = "security_admin"
    AUDITOR = "auditor"
    SUPER_ADMIN = "super_admin"
    SERVICE_ACCOUNT = "service_account"
