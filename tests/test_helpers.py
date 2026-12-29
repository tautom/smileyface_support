"""Unit tests for contact handling, search scores, and conversation helpers."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.helpers import (
    EmployeeContactCheck,
    _best_hr_fused_score,
    _best_it_fused_score,
    _contact_check_passed,
    _knowledge_base_miss,
    _merge_contact_check,
    _missing_contact_question,
    _synth_final_answer,
    _task_requests_escalation,
    build_context,
)
from tests.conftest import hr_search_state, it_search_state


def _contact(**overrides) -> EmployeeContactCheck:
    values = {
        "employee_id_valid": True,
        "email_valid": True,
        "issue_description_valid": True,
        "employee_id": "Emp1002",
        "email": "test@test.com",
        "issue_description": "My computer is not turning on",
    }
    values.update(overrides)
    return EmployeeContactCheck(**values)


def test_contact_check_passed_requires_all_fields():
    assert _contact_check_passed(_contact()) is True
    assert _contact_check_passed(_contact(email="", email_valid=False)) is False


def test_missing_contact_question_asks_only_for_missing_fields():
    question = _missing_contact_question(
        _contact(email="", email_valid=False, issue_description="", issue_description_valid=False)
    )

    assert "your email address" in question
    assert "a description of the issue" in question
    assert "your employee ID" not in question


def test_merge_contact_check_keeps_prior_id_and_email():
    prior = _contact(issue_description="", issue_description_valid=False)
    reply = _contact(
        employee_id="",
        employee_id_valid=False,
        email="",
        email_valid=False,
        issue_description="Need VPN access",
    )

    merged = _merge_contact_check(prior, reply)

    assert merged.employee_id == "Emp1002"
    assert merged.email == "test@test.com"
    assert merged.issue_description == "Need VPN access"
    assert _contact_check_passed(merged) is True


def test_task_requests_escalation_reads_the_task_line():
    state = {
        "messages": [
            HumanMessage(content="Prior topic: leave balance\nTask: Please escalate this to a human agent.")
        ]
    }

    assert _task_requests_escalation(state) is True
    assert _task_requests_escalation({"messages": [HumanMessage(content="Task: Explain overtime.")]}) is False


def test_best_fused_scores_read_the_latest_search():
    assert _best_hr_fused_score(hr_search_state(0.042)) == 0.042
    assert _best_it_fused_score(it_search_state(0.011)) == 0.011


def test_best_fused_score_ignores_search_after_employee_reply():
    state = hr_search_state(0.042)
    state["messages"].append(HumanMessage(content="Emp1002 test@test.com"))

    assert _best_hr_fused_score(state) is None


def test_knowledge_base_miss_detects_empty_search_results():
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_hr_knowledge_base",
                    "args": {"query": "unknown"},
                    "id": "hr-search-1",
                }],
            ),
            ToolMessage(content="No records found matching your query.", tool_call_id="hr-search-1"),
            AIMessage(content="I could not find that policy."),
        ]
    }

    assert _knowledge_base_miss(state) is True


def test_knowledge_base_miss_ignores_search_failures():
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_it_knowledge_base",
                    "args": {"query": "wifi"},
                    "id": "it-search-1",
                }],
            ),
            ToolMessage(
                content="The IT knowledge base search failed. Please try again in a moment.",
                tool_call_id="it-search-1",
            ),
            AIMessage(content="The IT knowledge base search failed. Please try again in a moment."),
        ]
    }

    assert _knowledge_base_miss(state) is False


def test_build_context_formats_prior_turns():
    context = build_context([
        HumanMessage(content="What is the leave policy?"),
        AIMessage(content="Employees receive 20 days."),
    ])

    assert "Customer: What is the leave policy?" in context
    assert "Assistant: Employees receive 20 days." in context
    assert build_context([]) == ""


def test_synth_final_answer_stores_reply_for_the_next_turn():
    result = _synth_final_answer("Please restart the laptop.")

    assert result["final_answer"] == "Please restart the laptop."
    assert result["messages"][0].content == "Please restart the laptop."
