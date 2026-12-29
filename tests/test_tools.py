"""Unit tests for ticket helpers and tool failure handling."""

from unittest.mock import patch

from src.resilience import IT_SEARCH_FAILED_MESSAGE, NOTION_UNAVAILABLE_MESSAGE
from src.tools import (
    _issue_number,
    create_employee_issue,
    notion_token_configured,
    retrieve_employee_issue,
    search_it_knowledge_base,
)


def test_issue_number_reads_ids_such_as_ibd_26():
    assert _issue_number("IBD-26") == 26
    assert _issue_number("ibd-8") == 8
    assert _issue_number("  IBD-104  ") == 104
    assert _issue_number("no-number") is None


def test_notion_token_configured_requires_a_non_empty_token(monkeypatch):
    monkeypatch.setenv("NOTION_TOKEN", "secret-token")
    assert notion_token_configured() is True

    monkeypatch.setenv("NOTION_TOKEN", "   ")
    assert notion_token_configured() is False


def test_search_it_knowledge_base_returns_failure_message_on_error():
    with patch("src.tools.retrieve_using_rrf_and_return_top_k", side_effect=RuntimeError("qdrant down")):
        result = search_it_knowledge_base.invoke({"query": "wifi"})

    assert result == IT_SEARCH_FAILED_MESSAGE


def test_retrieve_employee_issue_rejects_ids_without_a_number():
    result = retrieve_employee_issue.invoke({"issue_id": "ticket"})

    assert "has no issue number" in result


def test_ticket_tools_stop_when_notion_is_not_configured(monkeypatch):
    monkeypatch.delenv("NOTION_TOKEN", raising=False)

    lookup = retrieve_employee_issue.invoke({"issue_id": "IBD-8"})
    created = create_employee_issue.invoke({
        "title": "Leave question",
        "description": "How many days of leave do I have?",
        "category": "HR Inquiry",
        "status": "Open",
        "priority": "Medium",
        "tags": ["Leave"],
        "affected_systems": [],
        "date_reported": "2026-12-28",
    })

    assert lookup == NOTION_UNAVAILABLE_MESSAGE
    assert created == NOTION_UNAVAILABLE_MESSAGE
