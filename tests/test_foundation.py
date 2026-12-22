from fastapi.testclient import TestClient

from agentshield_fw import __version__
from agentshield_fw.api.app import create_app
from agentshield_fw.config import get_settings


def test_version_is_defined() -> None:
    assert __version__ == "0.1.0"


def test_settings_load_with_safe_defaults() -> None:
    settings = get_settings()

    assert settings.app_name == "AgentShield-FW"
    assert settings.deny_unknown_tools is True
    assert "sqlite" in settings.database_url


def test_health_endpoints() -> None:
    client = TestClient(create_app())

    health = client.get("/healthz")
    ready = client.get("/readyz")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
