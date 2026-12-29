"""Unit tests for retry helpers and failure-message checks."""

from unittest.mock import patch

import pytest

from src.resilience import (
    HR_SEARCH_FAILED_MESSAGE,
    IT_SEARCH_FAILED_MESSAGE,
    REQUEST_FAILED_MESSAGE,
    is_user_facing_failure,
    retry_call,
    search_failed,
)


def test_retry_call_returns_first_success():
    calls = {"count": 0}

    def succeed():
        calls["count"] += 1
        return "ok"

    assert retry_call(succeed, label="demo") == "ok"
    assert calls["count"] == 1


def test_retry_call_retries_then_succeeds():
    calls = {"count": 0}

    def flaky():
        calls["count"] += 1
        if calls["count"] < 3:
            raise RuntimeError("temporary")
        return "recovered"

    with patch("src.resilience.time.sleep") as sleep:
        assert retry_call(flaky, label="demo") == "recovered"

    assert calls["count"] == 3
    assert sleep.call_count == 2


def test_retry_call_raises_after_last_attempt():
    def always_fail():
        raise ValueError("still failing")

    with patch("src.resilience.time.sleep"):
        with pytest.raises(ValueError, match="still failing"):
            retry_call(always_fail, label="demo", attempts=2)


def test_is_user_facing_failure_detects_known_messages():
    assert is_user_facing_failure(REQUEST_FAILED_MESSAGE) is True
    assert is_user_facing_failure(f"Note: {REQUEST_FAILED_MESSAGE}") is True
    assert is_user_facing_failure("Employees receive 20 days of leave.") is False
    assert is_user_facing_failure("") is False
    assert is_user_facing_failure(None) is False


def test_search_failed_detects_knowledge_base_errors():
    assert search_failed(IT_SEARCH_FAILED_MESSAGE) is True
    assert search_failed(HR_SEARCH_FAILED_MESSAGE) is True
    assert search_failed("Knowledge base search failed") is True
    assert search_failed("No records found matching your query.") is False
