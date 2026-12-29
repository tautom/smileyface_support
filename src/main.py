"""
SmileyFaceSupport Multi-Agent System — main entry point.

Usage:
    uv run python -m src.main                      # interactive text mode (default)
    uv run python -m src.main --mode cli           # interactive text mode
    uv run python -m src.main --mode ui            # Gradio web UI
    uv run python -m src.main --query "..."        # single text query
"""

from __future__ import annotations 

import argparse
import sys
import uuid
from langgraph.types import Command
from langchain_core.messages import HumanMessage
from langsmith import traceable

from src.config import LANGSMITH_PROJECT, get_logger
from src.graph import smileyfacesupport_graph
from src.corpus import embed_upload_it_knowledge_base, IT_COLLECTION_NAME, embed_upload_hr_knowledge_base, HR_COLLECTION_NAME
from src.guardrails import guard_assistant_output, guard_user_input
from src.resilience import REQUEST_FAILED_MESSAGE, retry_call
from src.tools import notion_token_configured


logger = get_logger("main")
UPLOAD_ATTEMPTS = 3
MAX_TURNS_PER_SESSION = 10
SESSION_TURN_LIMIT_MESSAGE = (
    "You have reached the maximum of 10 turns for this session. "
    "Please start a new session to continue."
)


def _upload_knowledge_base(upload_fn, collection_name: str, label: str) -> None:
    """Upload one knowledge base, retrying a failed call up to 3 times."""
    last_error = None
    for attempt in range(1, UPLOAD_ATTEMPTS + 1):
        try:
            upload_fn(collection_name)
            logger.info("Uploaded %s knowledge base to Qdrant", label)
            return
        except Exception as exc:
            last_error = exc
            logger.exception(
                "%s knowledge base upload failed on attempt %d of %d",
                label,
                attempt,
                UPLOAD_ATTEMPTS,
            )
    logger.error(
        "Could not load the %s knowledge base after %d attempts. "
        "The assistant cannot start until this data is available. "
        "Check the Hugging Face connection and the knowledge-base files, then start the program again.",
        label,
        UPLOAD_ATTEMPTS,
    )
    if last_error is not None:
        logger.error("Last error: %s", last_error)
    sys.exit(1)


class SmileyFaceAssistant:
    """Wraps the LangGraph multi-agent pipeline 

    Checkpointer is implemented to carry conversation history across turns.
    """

    def __init__(self):
        
        self.thread_id = uuid.uuid4().hex  # single thread per session
        self.turn_count = 0
        self._config = None
        self._pending_interrupts = []
        logger.info("SmileyFaceSupport Assistant ready")


    # ── core query (handles HITL interrupt/resume) ───────
    @traceable(name="smileyfacesupport_query", run_type="chain", project_name=LANGSMITH_PROJECT)
    def query(self, text: str, input_fn=None) -> str:
        """Send a text query through the multi-agent graph.

        If the graph pauses for HITL (support agent needs order ID),
        this method collects user input and resumes the graph.
        """
        if input_fn is None:
            input_fn = lambda prompt: input(f"\nAgent asks: {prompt}\nYou: ").strip()

        try:
            turn = self.start_turn(text)
            while turn.interrupt_prompt:
                user_answer = input_fn(turn.interrupt_prompt)
                turn = self.resume_turn(user_answer)
            return turn.answer or REQUEST_FAILED_MESSAGE
        except (EOFError, KeyboardInterrupt):
            raise
        except Exception:
            logger.exception("Query failed")
            return REQUEST_FAILED_MESSAGE

    def start_turn(self, text: str) -> "TurnResult":
        """Start one user turn and return either an answer or an interrupt prompt."""
        if self.turn_count >= MAX_TURNS_PER_SESSION:
            logger.info("Session turn limit reached after %d turns", self.turn_count)
            return TurnResult(answer=SESSION_TURN_LIMIT_MESSAGE)
        self.turn_count += 1
        logger.info("Session turn %d of %d", self.turn_count, MAX_TURNS_PER_SESSION)

        blocked, text = guard_user_input(text)
        if blocked:
            logger.info("Turn blocked by input guardrails")
            return TurnResult(answer=blocked)

        self._config = {
            "configurable": {"thread_id": self.thread_id},
            "run_name": "smileyfacesupport",
            "tags": ["smileyfacesupport"],
            "metadata": {"thread_id": self.thread_id, "user_query": text},
        }
        try:
            result = self._invoke_graph({"user_query": text}, self._config)
            return self._result_to_turn(result)
        except Exception:
            logger.exception("Query failed")
            self._pending_interrupts = []
            return TurnResult(answer=REQUEST_FAILED_MESSAGE)

    def resume_turn(self, user_answer: str) -> "TurnResult":
        """Resume a paused turn with the employee's reply."""
        interrupts = self._pending_interrupts
        if not interrupts or self._config is None:
            logger.error("Resume requested with no pending interrupt")
            return TurnResult(answer=REQUEST_FAILED_MESSAGE)

        logger.info("HITL resume: user_answer=%r", user_answer)
        blocked, user_answer = guard_user_input(user_answer, check_injection=False)
        if blocked:
            logger.info("Resume blocked by input guardrails")
            self._pending_interrupts = []
            return TurnResult(answer=blocked)
        try:
            if len(interrupts) == 1:
                payload = Command(resume=user_answer)
            else:
                payload = Command(resume={interrupts[0].id: user_answer})
            result = self._invoke_graph(payload, self._config)
            return self._result_to_turn(result)
        except Exception:
            logger.exception("Query resume failed")
            self._pending_interrupts = []
            return TurnResult(answer=REQUEST_FAILED_MESSAGE)

    def _result_to_turn(self, result: dict) -> "TurnResult":
        """Store any pending interrupt, or return the finished answer."""
        interrupts = result.get("__interrupt__") or []
        if interrupts:
            self._pending_interrupts = list(interrupts)
            question = interrupts[0].value
            logger.info("HITL interrupt: %r", question)
            return TurnResult(interrupt_prompt=guard_assistant_output(str(question)))

        self._pending_interrupts = []
        answer = result.get("final_answer", "")
        if not answer:
            answer = "Sorry, I wasn't able to process that. Could you try rephrasing?"
        return TurnResult(answer=guard_assistant_output(answer))

    def _invoke_graph(self, payload, config) -> dict:
        """Invoke the graph, retrying a transient failure."""
        return retry_call(
            lambda: smileyfacesupport_graph.invoke(payload, config),
            label="graph invoke",
        )

    # ── interactive loops ────────────────────────────────
    def text_loop(self) -> None:
        """REPL-style text interaction."""
        print("\n SmileyFaceSupport Assistant  (type 'quit' to exit)\n")
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input or user_input.lower() in ("quit", "exit", "bye"):
                print("Goodbye!")
                break
            try:
                answer = self.query(user_input)
            except (EOFError, KeyboardInterrupt):
                break
            except Exception:
                logger.exception("Text loop query failed")
                answer = REQUEST_FAILED_MESSAGE
            print(f"\nAssistant: {answer}\n")
            if self.turn_count >= MAX_TURNS_PER_SESSION:
                print(SESSION_TURN_LIMIT_MESSAGE)
                break


class TurnResult:
    """One step of a user turn: a finished answer, or a question for the employee."""

    def __init__(self, answer: str | None = None, interrupt_prompt: str | None = None):
        self.answer = answer
        self.interrupt_prompt = interrupt_prompt


# ── CLI ──────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="SmileyFaceSupport Multi-Agent Support System")
    parser.add_argument("--query", type=str, help="Run a single text query and exit")
    parser.add_argument(
        "--mode",
        choices=("cli", "ui"),
        default="cli",
        help="Run the command-line app or the Gradio UI (default: cli)",
    )
    parser.add_argument("--port", type=int, default=7860, help="Port for the Gradio UI")
    args = parser.parse_args()
    # Call embed and upload to Qdrant once at the start of the program
    _upload_knowledge_base(embed_upload_it_knowledge_base, IT_COLLECTION_NAME, "IT")
    _upload_knowledge_base(embed_upload_hr_knowledge_base, HR_COLLECTION_NAME, "HR")
    if not notion_token_configured():
        logger.warning(
            "NOTION_TOKEN is missing. Ticket lookup and ticket creation will fail "
            "until the token is added to .env and the program is started again."
        )
    if args.mode == "ui":
        from src.ui import launch_ui
        launch_ui(port=args.port)
        return
    assistant = SmileyFaceAssistant()
    if args.query:
        print(assistant.query(args.query))
    else:
        assistant.text_loop()

if __name__ == "__main__":
    main()
