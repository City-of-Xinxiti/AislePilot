"""HTTP contract for the shopping agent."""

import httpx
import pytest
from fastapi.testclient import TestClient

from aislepilot.config import Settings
from aislepilot.main import create_app


@pytest.fixture
def client():
    with TestClient(create_app(Settings(_env_file=None, environment="test"))) as session:
        yield session


def test_health_does_not_require_a_model_or_rank(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["service"] == "AislePilot"
    assert response.json()["implementation"] == "agent"


def test_chat_reports_model_unavailable(client, monkeypatch):
    async def offline(messages, schema):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(client.app.state.service.agent.model, "structured", offline)
    response = client.post("/v1/chat", json={"message": "Find headphones"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "unavailable"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert "reply" not in response.json()


@pytest.mark.parametrize("payload", [{}, {"message": "  "}, {"message": "x", "session_id": ""}])
def test_invalid_messages_fail_at_the_http_boundary(client, payload):
    response = client.post("/v1/chat", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_validation_errors_do_not_echo_extra_fields_or_credentials(client):
    response = client.post("/v1/chat", json={"message": "hi", "api_key": "do-not-echo-this"})
    assert response.status_code == 422
    assert "do-not-echo-this" not in response.text


def test_openapi_exposes_the_chat_contract(client):
    endpoint = client.get("/openapi.json").json()["paths"]["/v1/chat"]["post"]
    assert "503" in endpoint["responses"]
    assert endpoint["requestBody"]["content"]["application/json"]


def test_local_frontend_cors_is_configured(client):
    response = client.options(
        "/v1/chat",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert response.status_code == 200
    assert response.headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:5173"
