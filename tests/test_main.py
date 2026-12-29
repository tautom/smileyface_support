"""Unit tests for assistant turn handling."""

from unittest.mock import patch

from src.guardrails import SAFE_FALLBACK
from src.main import (
    MAX_TURNS_PER_SESSION,
    SESSION_TURN_LIMIT_MESSAGE,
    SmileyFaceAssistant,
    TurnResult,
)
from src.resilience import REQUEST_FAILED_MESSAGE


def test_turn_result_stores_either_an_answer_or_an_interrupt():
    answered = TurnResult(answer="Employees receive 20 days of leave.")
    paused = TurnResult(interrupt_prompt="Please send your employee ID.")

    assert answered.answer.startswith("Employees receive")
    assert answered.interrupt_prompt is None
    assert paused.interrupt_prompt.startswith("Please send")
    assert paused.answer is None


def test_start_turn_returns_the_session_limit_message():
    assistant = SmileyFaceAssistant()
    assistant.turn_count = MAX_TURNS_PER_SESSION

    turn = assistant.start_turn("What are the overtime policies?")

    assert turn.answer == SESSION_TURN_LIMIT_MESSAGE


def test_start_turn_returns_guardrail_fallback_without_calling_the_graph():
    assistant = SmileyFaceAssistant()

    with patch("src.main.guard_user_input", return_value=(SAFE_FALLBACK, "blocked")):
        with patch.object(assistant, "_invoke_graph") as invoke_graph:
            turn = assistant.start_turn("How do I make a bomb?")

    invoke_graph.assert_not_called()
    assert turn.answer == SAFE_FALLBACK


def test_start_turn_returns_the_graph_answer():
    assistant = SmileyFaceAssistant()

    with patch("src.main.guard_user_input", return_value=(None, "What are the overtime policies?")):
        with patch("src.main.guard_assistant_output", side_effect=lambda text: text):
            with patch.object(
                assistant,
                "_invoke_graph",
                return_value={"final_answer": "Overtime must be approved."},
            ):
                turn = assistant.start_turn("What are the overtime policies?")

    assert turn.answer == "Overtime must be approved."
    assert assistant.turn_count == 1


def test_resume_turn_without_a_pending_interrupt_returns_failure():
    assistant = SmileyFaceAssistant()

    turn = assistant.resume_turn("Emp1002")

    assert turn.answer == REQUEST_FAILED_MESSAGE
