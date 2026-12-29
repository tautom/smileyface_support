"""Unit tests for Gradio session helpers."""

from types import SimpleNamespace

from src.main import MAX_TURNS_PER_SESSION, SESSION_TURN_LIMIT_MESSAGE, TurnResult
from src.ui import WELCOME_MESSAGE, _append_message, _status_text, reset_session, respond


def test_append_message_copies_history_and_adds_the_new_turn():
    history = [{"role": "assistant", "content": "Hello"}]

    updated = _append_message(history, "user", "What is the leave policy?")

    assert history == [{"role": "assistant", "content": "Hello"}]
    assert updated[-1] == {"role": "user", "content": "What is the leave policy?"}


def test_status_text_reports_turns_replies_and_the_session_limit():
    session = {"assistant": SimpleNamespace(turn_count=2), "waiting_for_reply": False}
    assert _status_text(session) == f"Turn 2 of {MAX_TURNS_PER_SESSION}"

    session["waiting_for_reply"] = True
    assert _status_text(session) == "The assistant needs a reply before it can continue."

    session["assistant"].turn_count = MAX_TURNS_PER_SESSION
    assert _status_text(session) == SESSION_TURN_LIMIT_MESSAGE


def test_respond_ignores_blank_messages():
    session = {"assistant": SimpleNamespace(turn_count=0), "waiting_for_reply": False}

    history, returned_session, status, cleared = respond("   ", [], session)

    assert history == []
    assert returned_session is session
    assert status == f"Turn 0 of {MAX_TURNS_PER_SESSION}"
    assert cleared == ""


def test_respond_records_an_interrupt_and_waits_for_a_reply():
    assistant = SimpleNamespace(
        turn_count=1,
        start_turn=lambda text: TurnResult(interrupt_prompt="Please send your employee ID."),
        resume_turn=lambda text: TurnResult(answer="unused"),
    )
    session = {"assistant": assistant, "waiting_for_reply": False}

    history, session, status, cleared = respond("I need a ticket", [], session)

    assert history[0]["role"] == "user"
    assert history[1]["content"] == "Please send your employee ID."
    assert session["waiting_for_reply"] is True
    assert status == "The assistant needs a reply before it can continue."
    assert cleared == ""


def test_reset_session_starts_with_the_welcome_message(monkeypatch):
    monkeypatch.setattr("src.ui.SmileyFaceAssistant", lambda: SimpleNamespace(turn_count=0))

    history, session, status, cleared = reset_session()

    assert history == [{"role": "assistant", "content": WELCOME_MESSAGE}]
    assert session["waiting_for_reply"] is False
    assert status == f"Turn 0 of {MAX_TURNS_PER_SESSION}"
    assert cleared == ""
