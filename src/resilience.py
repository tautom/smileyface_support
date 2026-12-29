"""Retry helpers and user-facing error messages."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

from src.config import get_logger

logger = get_logger("resilience")

RETRY_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 0.5

T = TypeVar("T")

MODEL_UNAVAILABLE_MESSAGE = (
    "The assistant could not reach the language model. "
    "Please check your network connection and try again."
)
REQUEST_FAILED_MESSAGE = (
    "The assistant could not complete that request. Please try again."
)
IT_SEARCH_FAILED_MESSAGE = (
    "The IT knowledge base search failed. Please try again in a moment."
)
HR_SEARCH_FAILED_MESSAGE = (
    "The HR knowledge base search failed. Please try again in a moment."
)
TICKET_LOOKUP_FAILED_MESSAGE = (
    "The ticket lookup failed. Please try again in a moment."
)
TICKET_CREATE_FAILED_MESSAGE = (
    "The ticket could not be created. Please try again. "
    "If you already received a ticket number, use that number."
)
NOTION_UNAVAILABLE_MESSAGE = (
    "Ticket lookup and creation are unavailable because the Notion connection "
    "is not configured. Add NOTION_TOKEN to .env and start the program again."
)
CONTACT_CHECK_FAILED_MESSAGE = (
    "The assistant could not verify your employee details. Please try again."
)
CONFIRMATION_CHECK_FAILED_MESSAGE = (
    "The assistant could not confirm your reply. Please try the request again."
)
IT_WORKER_FAILED_MESSAGE = (
    "The IT assistant could not complete this request. Please try again."
)
HR_WORKER_FAILED_MESSAGE = (
    "The HR assistant could not complete this request. Please try again."
)
ESCALATION_FAILED_MESSAGE = (
    "The escalation assistant could not complete this request. Please try again."
)
ORCHESTRATOR_FAILED_MESSAGE = (
    "The assistant could not reach the language model to route this request. "
    "Please check your network connection and try again."
)
TOOL_CALL_FAILED_MESSAGE = (
    "The tool call failed. Please try again."
)

USER_FACING_FAILURES = {
    MODEL_UNAVAILABLE_MESSAGE,
    REQUEST_FAILED_MESSAGE,
    IT_SEARCH_FAILED_MESSAGE,
    HR_SEARCH_FAILED_MESSAGE,
    TICKET_LOOKUP_FAILED_MESSAGE,
    TICKET_CREATE_FAILED_MESSAGE,
    NOTION_UNAVAILABLE_MESSAGE,
    CONTACT_CHECK_FAILED_MESSAGE,
    CONFIRMATION_CHECK_FAILED_MESSAGE,
    IT_WORKER_FAILED_MESSAGE,
    HR_WORKER_FAILED_MESSAGE,
    ESCALATION_FAILED_MESSAGE,
    ORCHESTRATOR_FAILED_MESSAGE,
    TOOL_CALL_FAILED_MESSAGE,
}


def retry_call(fn: Callable[[], T], *, label: str, attempts: int = RETRY_ATTEMPTS) -> T:
    """Run fn, retrying a failed call up to `attempts` times."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_error = exc
            logger.exception("%s failed on attempt %d of %d", label, attempt, attempts)
            if attempt < attempts:
                time.sleep(RETRY_DELAY_SECONDS)
    assert last_error is not None
    raise last_error


def is_user_facing_failure(text: str | None) -> bool:
    """True when a reply is one of the assistant's own failure messages."""
    if not text:
        return False
    stripped = str(text).strip()
    return stripped in USER_FACING_FAILURES or any(
        message in stripped for message in USER_FACING_FAILURES
    )


def search_failed(tool_text: str) -> bool:
    """True when a knowledge-base tool reported a search failure."""
    lowered = tool_text.lower()
    return (
        "knowledge base search failed" in lowered
        or IT_SEARCH_FAILED_MESSAGE.lower() in lowered
        or HR_SEARCH_FAILED_MESSAGE.lower() in lowered
    )
