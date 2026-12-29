"""Helper functions used by the SmileyFaceSupport graph nodes."""

import re

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from src.config import llm, logger
from src.prompts import confirmation_check_prompt, contact_check_prompt
from src.resilience import (
    CONFIRMATION_CHECK_FAILED_MESSAGE,
    CONTACT_CHECK_FAILED_MESSAGE,
    is_user_facing_failure,
    retry_call,
    search_failed,
)
from src.state import AgentState, SmileyFaceSupportState
from src.tools import search_hr_knowledge_base, search_it_knowledge_base


FUSED_SCORE_THRESHOLD = 0.017

SEARCH_KNOWLEDGE_BASE_TOOLS = {
    search_hr_knowledge_base.name,
    search_it_knowledge_base.name,
}


class EmployeeContactCheck(BaseModel):
    """Whether a reply contains an employee ID, email, and issue description in the required format."""
    employee_id_valid: bool = Field(
        description="True only when the reply contains an ID of Emp followed by digits, such as Emp1002."
    )
    email_valid: bool = Field(
        description="True only when the reply contains one standard email address, such as name@company.com."
    )
    issue_description_valid: bool = Field(
        description="True only when the reply contains an issue description, in format \"My computer is not turning on\"."
    )
    employee_id: str = Field(default="", description="The valid employee ID from the reply, otherwise empty.")
    email: str = Field(default="", description="The valid email from the reply, otherwise empty.")
    issue_description: str = Field(default="", description="The issue description from the reply, otherwise empty.")
    message_to_user: str = Field(
        default="",
        description=(
            "When any required value is invalid, ask only for the missing values: "
            "the employee ID as Emp1002, a valid email, or an issue description. "
            "Empty when the ID, email, and description are all valid."
        ),
    )


def _employee_contact_is_valid(user_reply: str) -> EmployeeContactCheck:
    """Ask the model whether this reply contains an ID, email, and issue description."""
    try:
        result = retry_call(
            lambda: llm.with_structured_output(EmployeeContactCheck).invoke(
                contact_check_prompt(user_reply)
            ),
            label="employee contact check",
        )
    except Exception as exc:
        logger.exception("Employee contact check failed")
        raise RuntimeError(CONTACT_CHECK_FAILED_MESSAGE) from exc
    logger.info("[ask_employee] contact check: %r", result)
    return result


class EscalationConfirmation(BaseModel):
    """Whether the employee agreed to open a ticket for a human agent."""
    confirmed: bool = Field(
        description="True only when the reply clearly agrees to escalate and open a ticket."
    )


def _contact_check_passed(check: EmployeeContactCheck) -> bool:
    return bool(
        check.employee_id_valid
        and check.email_valid
        and check.issue_description_valid
        and check.employee_id
        and check.email
        and check.issue_description
    )


def _human_message_texts(state: AgentState) -> list[str]:
    parts = []
    for message in state["messages"]:
        if isinstance(message, HumanMessage):
            content = message.content if isinstance(message.content, str) else str(message.content or "")
            parts.append(content)
    return parts


def _missing_contact_question(check: EmployeeContactCheck | None) -> str:
    """Ask only for the contact fields that are still missing."""
    missing = []
    if check is None or not (check.employee_id_valid and check.employee_id):
        missing.append("your employee ID in the form Emp1002")
    if check is None or not (check.email_valid and check.email):
        missing.append("your email address")
    if check is None or not (check.issue_description_valid and check.issue_description):
        missing.append("a description of the issue in the format \"My computer is not turning on\"")
    if len(missing) == 1:
        asked = missing[0]
    elif len(missing) == 2:
        asked = f"{missing[0]} and {missing[1]}"
    else:
        asked = f"{missing[0]}, {missing[1]}, and {missing[2]}"
    return (
        "We are unable to resolve this issue. "
        "In order to escalate this to a human agent, "
        f"please reply with {asked}."
        "Eg(in exact format)- Emp1003 test@test.com \"how many days of leave do i have left?\""
    )


def _prior_employee_contact(state: AgentState) -> EmployeeContactCheck | None:
    """Return any ID and email already present in earlier employee messages.

    Issue description is never taken from prior messages.
    """
    parts = _human_message_texts(state)
    if not parts:
        return None
    check = _employee_contact_is_valid("\n".join(parts))
    check.issue_description_valid = False
    check.issue_description = ""
    return check


def _merge_contact_check(
    prior: EmployeeContactCheck | None,
    reply_check: EmployeeContactCheck,
) -> EmployeeContactCheck:
    """Keep a prior ID and email, and take the issue description only from the new reply."""
    employee_id_valid = bool(reply_check.employee_id_valid and reply_check.employee_id)
    email_valid = bool(reply_check.email_valid and reply_check.email)
    employee_id = reply_check.employee_id if employee_id_valid else ""
    email = reply_check.email if email_valid else ""
    if prior is not None:
        if not employee_id_valid and prior.employee_id_valid and prior.employee_id:
            employee_id_valid = True
            employee_id = prior.employee_id
        if not email_valid and prior.email_valid and prior.email:
            email_valid = True
            email = prior.email
    merged = EmployeeContactCheck(
        employee_id_valid=employee_id_valid,
        email_valid=email_valid,
        issue_description_valid=bool(reply_check.issue_description_valid and reply_check.issue_description),
        employee_id=employee_id,
        email=email,
        issue_description=reply_check.issue_description if reply_check.issue_description_valid else "",
        message_to_user="",
    )
    if not _contact_check_passed(merged):
        merged.message_to_user = reply_check.message_to_user or _missing_contact_question(merged)
    return merged


def _employee_confirmed_escalation(user_reply: str) -> bool:
    """Ask the model whether this reply confirms opening a ticket."""
    try:
        result = retry_call(
            lambda: llm.with_structured_output(EscalationConfirmation).invoke(
                confirmation_check_prompt(user_reply)
            ),
            label="escalation confirmation check",
        )
    except Exception as exc:
        logger.exception("Escalation confirmation check failed")
        raise RuntimeError(CONFIRMATION_CHECK_FAILED_MESSAGE) from exc
    logger.info("[ask_employee] confirmation check: %r", result)
    return bool(result.confirmed)


def _confirmed_ticket_message(check: EmployeeContactCheck) -> dict:
    return {"messages": [HumanMessage(content=(
        "The employee confirmed escalation to a human agent via a ticket. "
        f"Their ID and email are: {check.employee_id} {check.email}. "
        f"Issue description: {check.issue_description}. "
        "Call create_employee_issue now and put that ID, email, and description in the ticket. "
        "Do not ask for this information again."
    ))]}


def _declined_ticket_message() -> dict:
    return {"messages": [HumanMessage(content=(
        "The employee did not confirm escalation. "
        "End the conversation by saying exactly ok bye. Do not call any tools."
    ))]}


def _task_requests_escalation(state: AgentState) -> bool:
    """True when this turn's task asks to hand the issue to a human agent."""
    human = next(
        (message for message in reversed(state["messages"]) if isinstance(message, HumanMessage)),
        None,
    )
    if human is None:
        return False
    text = human.content if isinstance(human.content, str) else str(human.content or "")
    # Prior turns are packed into the same message, above the task line.
    task = text.lower().rsplit("task:", 1)[-1]
    return any(phrase in task for phrase in ("escalate", "human agent", "talk to a person", "speak to a human"))


def _knowledge_base_miss(state: AgentState) -> bool:
    """True when a search did not answer the question."""

    last = state["messages"][-1]
    #check for tool calls- redundant check here, but keeping for now
    if not isinstance(last, AIMessage) or last.tool_calls:
        return False
    #do not ask employee if previous message is a tool call that is not a search knowledge base tool(eg- Notion calls)
    last_tool_call = None
    for message in reversed(state["messages"]):
        if isinstance(message, AIMessage) and message.tool_calls:
            last_tool_call = message.tool_calls[-1].get("name")
            break
    if last_tool_call not in SEARCH_KNOWLEDGE_BASE_TOOLS:
        return False
    #check message content for keywords that indicate a knowledge base miss or escalation
    tool_text = " ".join(
        m.content for m in state["messages"] if isinstance(m, ToolMessage)
    ).lower()
    answer = (last.content or "").lower()
    if search_failed(tool_text) or is_user_facing_failure(last.content):
        return False
    return "no records found" in tool_text or any(
        phrase in answer
        for phrase in ("not have enough information to answer", "check with the employee", "not available", "not in the", "could not find", "couldn't find", "ask employee", "provide your employee", "unable to")
    )


def _best_hr_fused_score(state: AgentState) -> float | None:
    """Best fused score from the latest HR search that the employee has not answered yet."""
    messages = state["messages"]
    search_ids = None
    search_index = None
    for index, message in reversed(list(enumerate(messages))):
        if not isinstance(message, AIMessage) or not message.tool_calls:
            continue
        ids = [
            call["id"]
            for call in message.tool_calls
            if call.get("name") == "search_hr_knowledge_base"
        ]
        if ids:
            search_ids = set(ids)
            search_index = index
            break
    if not search_ids or search_index is None:
        return None
    if any(isinstance(message, HumanMessage) for message in messages[search_index + 1:]):
        return None
    scores = []
    for message in messages:
        if not isinstance(message, ToolMessage) or message.tool_call_id not in search_ids:
            continue
        scores.extend(
            float(value)
            for value in re.findall(r"fused_score=([0-9.]+)", str(message.content))
        )
    return max(scores) if scores else None


def _best_it_fused_score(state: AgentState) -> float | None:
    """Best fused score from the latest IT search that the employee has not answered yet."""
    messages = state["messages"]
    search_ids = None
    search_index = None
    for index, message in reversed(list(enumerate(messages))):
        if not isinstance(message, AIMessage) or not message.tool_calls:
            continue
        ids = [
            call["id"]
            for call in message.tool_calls
            if call.get("name") == "search_it_knowledge_base"
        ]
        if ids:
            search_ids = set(ids)
            search_index = index
            break
    if not search_ids or search_index is None:
        return None
    if any(isinstance(message, HumanMessage) for message in messages[search_index + 1:]):
        return None
    scores = []
    for message in messages:
        if not isinstance(message, ToolMessage) or message.tool_call_id not in search_ids:
            continue
        scores.extend(
            float(value)
            for value in re.findall(r"fused_score=([0-9.]+)", str(message.content))
        )
    return max(scores) if scores else None


def build_context(messages: list[AnyMessage]) -> str:
    """Format prior conversation turns as text"""
    if not messages:
        return ""
    parts = []
    for m in messages:
        if isinstance(m, HumanMessage):
            parts.append(f"Customer: {m.content}")
        elif isinstance(m, AIMessage):
            parts.append(f"Assistant: {m.content}")
    if not parts:
        return ""
    return (
        "Prior Conversation Context(history) :\n"
        + "START--------------------------------\n"
        + "\n".join(parts)
        + "\nEND--------------------------------\n\n"
    )


def _escalation_conversation_text(state: SmileyFaceSupportState) -> str:
    return " ".join(str(message.content) for message in state.get("messages", [])).lower()


def _synth_final_answer(answer: str) -> dict:
    """Store the user-facing reply where the next turn can read it."""
    return {"final_answer": answer, "messages": [AIMessage(content=answer)]}
