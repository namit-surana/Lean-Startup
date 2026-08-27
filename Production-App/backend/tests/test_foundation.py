"""Behavioral tests for the production API foundation."""

from uuid import UUID

from fastapi.testclient import TestClient

from app.core.config import Environment, Settings, get_settings
from app.core.errors import AppError
from app.main import create_app


def _client(environment: Environment = "test") -> TestClient:
    settings = Settings(environment=environment)
    return TestClient(create_app(settings))


def test_liveness_reports_service_identity() -> None:
    with _client() as client:
        response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {
        "status": "alive",
        "service": "Production Document RAG API",
        "version": "0.1.0",
        "environment": "test",
    }


def test_readiness_reports_current_dependency_checks() -> None:
    with _client() as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"api": "ok"}}


def test_request_id_is_generated_and_returned() -> None:
    with _client() as client:
        response = client.get("/health/live")

    request_id = response.headers["x-request-id"]
    assert str(UUID(request_id)) == request_id


def test_valid_caller_request_id_is_propagated() -> None:
    with _client() as client:
        response = client.get(
            "/health/live",
            headers={"x-request-id": "frontend-request-123"},
        )

    assert response.headers["x-request-id"] == "frontend-request-123"


def test_invalid_caller_request_id_is_replaced() -> None:
    with _client() as client:
        response = client.get(
            "/health/live",
            headers={"x-request-id": "unsafe request id with spaces"},
        )

    assert response.headers["x-request-id"] != "unsafe request id with spaces"
    UUID(response.headers["x-request-id"])


def test_not_found_uses_structured_error_and_same_request_id() -> None:
    with _client() as client:
        response = client.get(
            "/does-not-exist",
            headers={"x-request-id": "not-found-123"},
        )

    assert response.status_code == 404
    assert response.json() == {
        "error": {
            "code": "NOT_FOUND",
            "message": "Not Found",
            "request_id": "not-found-123",
        }
    }
    assert response.headers["x-request-id"] == "not-found-123"


def test_interactive_docs_are_disabled_in_production() -> None:
    with _client(environment="production") as client:
        docs_response = client.get("/docs")
        openapi_response = client.get("/openapi.json")

    assert docs_response.status_code == 404
    assert openapi_response.status_code == 404


def test_settings_are_loaded_from_prefixed_environment(monkeypatch) -> None:
    monkeypatch.setenv("RAG_APP_NAME", "Configured API")
    monkeypatch.setenv("RAG_LOG_LEVEL", "DEBUG")
    get_settings.cache_clear()

    try:
        settings = get_settings()
        assert settings.app_name == "Configured API"
        assert settings.log_level == "DEBUG"
    finally:
        get_settings.cache_clear()


def test_expected_application_error_uses_safe_structure() -> None:
    app = create_app(Settings(environment="test"))

    @app.get("/conflict")
    async def conflict() -> None:
        raise AppError(
            status_code=409,
            code="DOCUMENT_ALREADY_EXISTS",
            message="This document has already been uploaded.",
        )

    with TestClient(app) as client:
        response = client.get(
            "/conflict",
            headers={"x-request-id": "conflict-123"},
        )

    assert response.status_code == 409
    assert response.json() == {
        "error": {
            "code": "DOCUMENT_ALREADY_EXISTS",
            "message": "This document has already been uploaded.",
            "request_id": "conflict-123",
        }
    }
