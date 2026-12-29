"""Shared fixtures for SmileyFaceSupport unit tests."""

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


@pytest.fixture
def example():
    """Build a LangSmith-style example with labeled outputs."""

    def _make(outputs: dict, question: str = "What are the overtime policies?"):
        return SimpleNamespace(inputs={"question": question}, outputs=outputs)

    return _make


@pytest.fixture
def run():
    """Build a LangSmith-style run with assistant outputs."""

    def _make(outputs: dict):
        return SimpleNamespace(outputs=outputs)

    return _make


def hr_search_state(score: float, answer: str = "Overtime must be approved.") -> dict:
    """Return an HR subgraph state after one knowledge-base search."""
    return {
        "messages": [
            HumanMessage(content="Task: Explain overtime.\n Active Customer query: overtime"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_hr_knowledge_base",
                    "args": {"query": "overtime"},
                    "id": "hr-search-1",
                }],
            ),
            ToolMessage(
                content=f"Record 1 (fused_score={score:.4f}): overtime policy",
                tool_call_id="hr-search-1",
            ),
            AIMessage(content=answer),
        ]
    }


def it_search_state(score: float, answer: str = "Reconnect to the office Wi-Fi.") -> dict:
    """Return an IT subgraph state after one knowledge-base search."""
    return {
        "messages": [
            HumanMessage(content="Task: Fix Wi-Fi.\n Active Customer query: wifi"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_it_knowledge_base",
                    "args": {"query": "wifi"},
                    "id": "it-search-1",
                }],
            ),
            ToolMessage(
                content=f"Record 1 (fused_score={score:.4f}): wifi steps",
                tool_call_id="it-search-1",
            ),
            AIMessage(content=answer),
        ]
    }
