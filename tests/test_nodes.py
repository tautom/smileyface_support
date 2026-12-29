"""Unit tests for graph routing decisions that do not call a model."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END

from src.helpers import FUSED_SCORE_THRESHOLD
from src.nodes import (
    _invoke_tool,
    has_hr_tool_calls_ask_employee,
    has_it_tool_calls_ask_employee,
    route_escalation,
)
from src.resilience import REQUEST_FAILED_MESSAGE, TOOL_CALL_FAILED_MESSAGE
from tests.conftest import hr_search_state, it_search_state


def test_invoke_tool_returns_failure_message_when_the_tool_raises():
    class BrokenTool:
        def invoke(self, args):
            raise RuntimeError("tool exploded")

    assert _invoke_tool(BrokenTool(), {"query": "wifi"}, "IT search") == TOOL_CALL_FAILED_MESSAGE


def test_hr_router_asks_employee_when_search_score_is_low():
    state = hr_search_state(FUSED_SCORE_THRESHOLD - 0.001)

    assert has_hr_tool_calls_ask_employee(state) == "ask_employee"


def test_hr_router_ends_when_search_score_is_high():
    state = hr_search_state(FUSED_SCORE_THRESHOLD + 0.01)

    assert has_hr_tool_calls_ask_employee(state) == END


def test_it_router_sends_tool_calls_to_the_tools_node():
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_it_knowledge_base",
                    "args": {"query": "wifi"},
                    "id": "it-search-1",
                }],
            )
        ]
    }

    assert has_it_tool_calls_ask_employee(state) == "tools"


def test_it_router_ends_on_user_facing_failure():
    state = {"messages": [AIMessage(content=REQUEST_FAILED_MESSAGE)]}

    assert has_it_tool_calls_ask_employee(state) == END


def test_it_router_asks_employee_when_search_score_is_low():
    state = it_search_state(FUSED_SCORE_THRESHOLD - 0.001)

    assert has_it_tool_calls_ask_employee(state) == "ask_employee"


def test_route_escalation_requires_confirmation_before_creating_a_ticket():
    state = {
        "messages": [
            HumanMessage(content="Please open a ticket."),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "create_employee_issue",
                    "args": {"title": "Leave"},
                    "id": "create-1",
                }],
            ),
        ]
    }

    assert route_escalation(state) == "check_for_escalation"


def test_route_escalation_runs_tools_after_confirmation():
    state = {
        "messages": [
            HumanMessage(content="The employee confirmed escalation to a human agent via a ticket."),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "create_employee_issue",
                    "args": {"title": "Leave"},
                    "id": "create-1",
                }],
            ),
        ]
    }

    assert route_escalation(state) == "escalation_tools"


def test_route_escalation_finishes_after_a_tool_result():
    state = {
        "messages": [
            HumanMessage(content="What is the status of ticket IBD-8?"),
            ToolMessage(content="Ticket IBD-8 is Open.", tool_call_id="lookup-1"),
            AIMessage(content="Ticket IBD-8 is Open."),
        ]
    }

    assert route_escalation(state) == "escalation_done"
