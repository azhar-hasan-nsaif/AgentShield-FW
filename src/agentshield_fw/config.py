from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentshield_fw.core.security import is_local_development_key, local_development_key


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTSHIELD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "local"
    app_name: str = "AgentShield-FW"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    log_level: str = "INFO"
    database_url: str = "sqlite:///./sandbox/agentshield_demo.db"
    redis_url: str = "redis://localhost:6379/0"
    jwt_issuer: str = "agentshield-fw-local"
    jwt_audience: str = "agentshield-fw-api"
    jwt_secret: str = Field(default_factory=lambda: local_development_key("jwt"), repr=False)
    audit_signing_key: str = Field(
        default_factory=lambda: local_development_key("audit"),
        repr=False,
    )
    policy_signature_key: str = Field(
        default_factory=lambda: local_development_key("policy"),
        repr=False,
    )
    tool_token_signing_key: str = Field(
        default_factory=lambda: local_development_key("tool-token"),
        repr=False,
    )
    at_rest_encryption_key: str = Field(
        default_factory=lambda: local_development_key("at-rest"),
        repr=False,
    )
    api_tls_enabled: bool = False
    api_tls_cert_file: Path | None = None
    api_tls_key_file: Path | None = None
    api_https_redirect: bool = False
    secure_headers_enabled: bool = True
    csrf_protection_enabled: bool = True
    csrf_header_name: str = "x-csrf-token"
    csrf_cookie_name: str = "agentshield_csrf"
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, ge=1, le=100 * 1024 * 1024)
    policy_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    safety_model: str = "Llama-Guard-3-1B"
    model_runtime: str = "offline"
    enable_4bit: bool = False
    api_rate_limit_per_minute: int = Field(default=120, ge=0, le=10_000)
    deny_unknown_tools: bool = True
    sandbox_root: Path = Path("./sandbox/runtime")
    audit_log_path: Path = Path("./proof_of_work/audit/events.jsonl")

    @model_validator(mode="after")
    def validate_security_configuration(self) -> "Settings":
        if self.api_tls_enabled and (not self.api_tls_cert_file or not self.api_tls_key_file):
            msg = "TLS-enabled API config requires certificate and key file paths"
            raise ValueError(msg)
        if not self.is_local_env:
            for field_name, purpose in (
                ("jwt_secret", "jwt"),
                ("audit_signing_key", "audit"),
                ("policy_signature_key", "policy"),
                ("tool_token_signing_key", "tool-token"),
                ("at_rest_encryption_key", "at-rest"),
            ):
                if is_local_development_key(getattr(self, field_name), purpose):
                    msg = f"{field_name} must be supplied by environment outside local/test"
                    raise ValueError(msg)
        return self

    @property
    def is_local_env(self) -> bool:
        return self.env.lower() in {"local", "dev", "development", "test", "ci"}

    def resolved_jwt_secret(self) -> str:
        self._reject_local_key_outside_local("jwt_secret", "jwt")
        return self.jwt_secret

    def resolved_audit_signing_key(self) -> str:
        self._reject_local_key_outside_local("audit_signing_key", "audit")
        return self.audit_signing_key

    def resolved_policy_signature_key(self) -> str:
        self._reject_local_key_outside_local("policy_signature_key", "policy")
        return self.policy_signature_key

    def resolved_tool_token_signing_key(self) -> str:
        self._reject_local_key_outside_local("tool_token_signing_key", "tool-token")
        return self.tool_token_signing_key

    def resolved_at_rest_encryption_key(self) -> str:
        self._reject_local_key_outside_local("at_rest_encryption_key", "at-rest")
        return self.at_rest_encryption_key

    def _reject_local_key_outside_local(self, field_name: str, purpose: str) -> None:
        if not self.is_local_env and is_local_development_key(getattr(self, field_name), purpose):
            msg = f"{field_name} must not use local-development key material"
            raise ValueError(msg)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
