"""Verify only the Pilot shell; no model, tool, memory, or Agent logic is tested here."""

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
    assert response.json()["implementation"] == "skeleton"


def test_chat_is_explicitly_not_implemented(client):
    response = client.post("/v1/chat", json={"message": "Find headphones"})
    assert response.status_code == 501
    assert response.json()["error"]["code"] == "not_implemented"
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
    assert "501" in endpoint["responses"]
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
