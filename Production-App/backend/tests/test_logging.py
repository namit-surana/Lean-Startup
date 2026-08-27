"""Tests for machine-readable logs and correlation context."""

import json
import logging

from app.core.logging import JsonFormatter, request_id_context


def test_json_formatter_includes_request_and_event_fields() -> None:
    token = request_id_context.set("request-456")
    try:
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="request_completed",
            args=(),
            exc_info=None,
        )
        record.method = "GET"
        record.status_code = 200

        payload = json.loads(JsonFormatter().format(record))
    finally:
        request_id_context.reset(token)

    assert payload["level"] == "INFO"
    assert payload["message"] == "request_completed"
    assert payload["request_id"] == "request-456"
    assert payload["method"] == "GET"
    assert payload["status_code"] == 200
