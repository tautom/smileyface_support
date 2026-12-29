"""Gradio chat UI for SmileyFaceSupport."""

from __future__ import annotations

import gradio as gr

from src.config import get_logger
from src.main import (
    MAX_TURNS_PER_SESSION,
    SESSION_TURN_LIMIT_MESSAGE,
    SmileyFaceAssistant,
)
from src.resilience import REQUEST_FAILED_MESSAGE

logger = get_logger("ui")

WELCOME_MESSAGE = (
    "Ask an HR or IT question. If a ticket is needed, the assistant will ask "
    "for your employee ID, email, issue description, and confirmation.\n"
    "Sample Questions to ask are: \n"
    "HR- What are the overtime policies?\n"
    "IT- How do I fix my printer connectivity issue?\n"
    "Mixed query = how do i fix my wifi connectivity issue and what are the bribery policies?\n"
    "HR- when do stock options vest?\n"
    "HR- when will time off expire?\n"
    "What is the status of ticket IBD-8? \n"
    "Escalation - how many days of leave do I have left?"
)

UI_THEME = gr.themes.Base(
    primary_hue="amber",
    secondary_hue="amber",
    neutral_hue="zinc",
).set(
    body_background_fill="#000000",
    body_background_fill_dark="#000000",
    body_text_color="#f5f5f5",
    body_text_color_dark="#f5f5f5",
    body_text_color_subdued="#d4d4d8",
    body_text_color_subdued_dark="#d4d4d8",
    background_fill_primary="#111111",
    background_fill_primary_dark="#111111",
    background_fill_secondary="#1a1a1a",
    background_fill_secondary_dark="#1a1a1a",
    block_background_fill="#111111",
    block_background_fill_dark="#111111",
    block_border_color="#3f3f46",
    block_border_color_dark="#3f3f46",
    block_label_text_color="#f5f5f5",
    block_label_text_color_dark="#f5f5f5",
    block_title_text_color="#f5f5f5",
    block_title_text_color_dark="#f5f5f5",
    input_background_fill="#1a1a1a",
    input_background_fill_dark="#1a1a1a",
    border_color_primary="#3f3f46",
    border_color_primary_dark="#3f3f46",
    color_accent_soft="#3f2a0a",
    color_accent_soft_dark="#3f2a0a",
)

UI_CSS = """
body, .gradio-container, .main, .contain {
    background: #000000 !important;
    color: #f5f5f5 !important;
}
.app-header {
    text-align: center;
    margin: 12px 0 20px 0;
}
.app-title {
    display: inline-block;
    margin: 0;
    padding: 10px 28px;
    color: #111111 !important;
    background: linear-gradient(90deg, #fbbf24, #f59e0b);
    border-radius: 999px;
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    box-shadow: 0 0 24px rgba(251, 191, 36, 0.55);
}
.app-subtitle, .app-status, .prose, .md, label, span, p, h1, h2, h3 {
    color: #f5f5f5 !important;
}
.app-subtitle {
    text-align: center;
    margin-top: 12px;
    color: #e4e4e7 !important;
}
.app-status {
    text-align: center;
    color: #fbbf24 !important;
}
.chatbot, .bubble-wrap, .message, textarea, input {
    color: #f5f5f5 !important;
}
.chatbot .user,
.chatbot .user-row,
.chatbot .message.user,
.bubble .user,
.panel.user-row {
    background-color: #3f2a0a !important;
    border-color: #b45309 !important;
    color: #f5f5f5 !important;
}
.chatbot .user *,
.chatbot .user-row *,
.bubble .user * {
    color: #f5f5f5 !important;
}
textarea, input {
    background: #1a1a1a !important;
}
footer, .footer {
    background: #000000 !important;
    color: #d4d4d8 !important;
}
"""


def _new_session() -> dict:
    return {
        "assistant": SmileyFaceAssistant(),
        "waiting_for_reply": False,
    }


def _status_text(session: dict) -> str:
    assistant = session["assistant"]
    if assistant.turn_count >= MAX_TURNS_PER_SESSION:
        return SESSION_TURN_LIMIT_MESSAGE
    if session["waiting_for_reply"]:
        return "The assistant needs a reply before it can continue."
    return f"Turn {assistant.turn_count} of {MAX_TURNS_PER_SESSION}"


def _append_message(history: list, role: str, content: str) -> list:
    history = list(history or [])
    history.append({"role": role, "content": content})
    return history


def respond(message: str, history: list, session: dict | None):
    """Send one chat message, or resume a pending employee prompt."""
    session = session or _new_session()
    history = list(history or [])
    text = (message or "").strip()
    if not text:
        return history, session, _status_text(session), ""

    history = _append_message(history, "user", text)
    assistant: SmileyFaceAssistant = session["assistant"]

    try:
        if session["waiting_for_reply"]:
            turn = assistant.resume_turn(text)
        else:
            turn = assistant.start_turn(text)
    except Exception:
        logger.exception("UI query failed")
        session["waiting_for_reply"] = False
        history = _append_message(history, "assistant", REQUEST_FAILED_MESSAGE)
        return history, session, _status_text(session), ""

    if turn.interrupt_prompt:
        session["waiting_for_reply"] = True
        history = _append_message(history, "assistant", turn.interrupt_prompt)
    else:
        session["waiting_for_reply"] = False
        history = _append_message(history, "assistant", turn.answer or REQUEST_FAILED_MESSAGE)

    return history, session, _status_text(session), ""


def reset_session():
    session = _new_session()
    history = [{"role": "assistant", "content": WELCOME_MESSAGE}]
    return history, session, _status_text(session), ""


def build_ui() -> gr.Blocks:
    """Create the Gradio chat interface."""
    with gr.Blocks(title="SmileyFaceSupport") as demo:
        gr.HTML(
            """
            <div class="app-header">
              <h1 class="app-title">SmileyFaceSupport</h1>
              <p class="app-subtitle">HR and IT support assistant</p>
            </div>
            """
        )
        session = gr.State(_new_session)
        status = gr.Markdown(_status_text(_new_session()), elem_classes=["app-status"])
        chatbot = gr.Chatbot(
            value=[{"role": "assistant", "content": WELCOME_MESSAGE}],
            height=480,
            label="Conversation",
        )
        with gr.Row():
            message = gr.Textbox(
                placeholder="Type your question or reply",
                label="Message",
                scale=4,
                autofocus=True,
            )
            send = gr.Button("Send", variant="primary", scale=1)
        new_session = gr.Button("New session")

        send.click(
            respond,
            inputs=[message, chatbot, session],
            outputs=[chatbot, session, status, message],
        )
        message.submit(
            respond,
            inputs=[message, chatbot, session],
            outputs=[chatbot, session, status, message],
        )
        new_session.click(
            reset_session,
            outputs=[chatbot, session, status, message],
        )
    return demo


def launch_ui(port: int = 7860) -> None:
    """Start the Gradio UI."""
    logger.info("Starting SmileyFaceSupport UI on port %d", port)
    build_ui().launch(
        server_name="127.0.0.1",
        server_port=port,
        theme=UI_THEME,
        css=UI_CSS,
    )
