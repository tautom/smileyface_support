"""
Nodes and subgraphs for the SmileyFaceSupport multi-agent system.
"""
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage, SystemMessage
from src.state import SmileyFaceSupportState
from typing import List
from src.config import logger, llm
from src.state import ClassificationResult, WorkerInput, AgentState
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command, Send, interrupt
from typing import Literal
from src.tools import search_it_knowledge_base, search_hr_knowledge_base
from src.tools import create_employee_issue, retrieve_employee_issue
from src.tools import notion_token_configured
from src.resilience import (
    CONFIRMATION_CHECK_FAILED_MESSAGE,
    CONTACT_CHECK_FAILED_MESSAGE,
    ESCALATION_FAILED_MESSAGE,
    HR_WORKER_FAILED_MESSAGE,
    IT_WORKER_FAILED_MESSAGE,
    MODEL_UNAVAILABLE_MESSAGE,
    NOTION_UNAVAILABLE_MESSAGE,
    ORCHESTRATOR_FAILED_MESSAGE,
    REQUEST_FAILED_MESSAGE,
    TOOL_CALL_FAILED_MESSAGE,
    is_user_facing_failure,
    retry_call,
)
from src.prompts import (
    CONFIRM_ESCALATION_QUESTION,
    ESCALATION_PROMPT,
    HR_WORKER_PROMPT,
    IT_WORKER_PROMPT,
    ORCHESTRATOR_PROMPT,
    synthesizer_prompt,
)
from src.helpers import (
    FUSED_SCORE_THRESHOLD,
    _best_hr_fused_score,
    _best_it_fused_score,
    _confirmed_ticket_message,
    _contact_check_passed,
    _declined_ticket_message,
    _employee_confirmed_escalation,
    _employee_contact_is_valid,
    _escalation_conversation_text,
    _knowledge_base_miss,
    _merge_contact_check,
    _missing_contact_question,
    _prior_employee_contact,
    _synth_final_answer,
    build_context,
)


NOTION_ISSUE_TOOLS = {"retrieve_employee_issue", "create_employee_issue"}


# -------------------------------------------------------------
# Subgraph — IT Worker Tools
# -------------------------------------------------------------
it_worker_tools = [search_it_knowledge_base, create_employee_issue, retrieve_employee_issue]
it_llm = llm.bind_tools(it_worker_tools)
it_tools_by_name = {t.name: t for t in it_worker_tools}

# -------------------------------------------------------------
# Subgraph — IT Agent
# -------------------------------------------------------------

def _invoke_tool(tool, args, label: str) -> str:
    """Run one tool call and return a user-facing failure if it raises."""
    try:
        return str(tool.invoke(args))
    except Exception:
        logger.exception("%s failed", label)
        return TOOL_CALL_FAILED_MESSAGE


def _model_failure_message() -> AIMessage:
    return AIMessage(content=MODEL_UNAVAILABLE_MESSAGE)


def it_agent(state: AgentState) -> dict:
    """Call the IT LLM."""
    print("In it_agent")
    try:
        response = retry_call(
            lambda: it_llm.invoke(state["messages"]),
            label="IT model",
        )
    except Exception:
        logger.exception("IT model failed after retries")
        return {"messages": [_model_failure_message()]}
    logger.info("[it:agent] tool_calls=%s", bool(response.tool_calls))
    logger.info("[it:agent] response: %r", response)

    return {"messages": [response]}


def it_tool_calls(state: AgentState) -> dict:
    """Execute tool calls from the support LLM."""
    print("In it_tool_calls")
    last = state["messages"][-1]
    results = []
    for tc in last.tool_calls:
        name, args = tc["name"], tc["args"]
        logger.info("[it:tools] %s(%s)", name, args)
        if name in it_tools_by_name:
            out = _invoke_tool(it_tools_by_name[name], args, f"IT tool {name}")
        else:
            out = f"Unknown tool: {name}"
        results.append(ToolMessage(content=str(out), tool_call_id=tc["id"]))
    return {"messages": results}


def has_it_tool_calls_ask_employee(state: AgentState) -> str:
    """Route to Tool Calls node. If the last message is a
    ToolMessage, loop back to tool calls."""
    """Route to tools, ask the employee after a knowledge-base miss, or end."""
    print("In has_it_tool_calls_ask_employee")
    last = state["messages"][-1]
    if is_user_facing_failure(getattr(last, "content", None)):
        return END
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    best = _best_it_fused_score(state)
    if best is not None and best < FUSED_SCORE_THRESHOLD:
        logger.info(
            "[it:agent] best fused score %.4f is below %.3f",
            best,
            FUSED_SCORE_THRESHOLD,
        )
        return "ask_employee"
    if _knowledge_base_miss(state):
        return "ask_employee"
    return END


def _contact_failure_message(error: RuntimeError) -> dict:
    """Tell the worker to report a contact or confirmation check failure."""
    return {"messages": [HumanMessage(content=(
        f"{error} Do not call any tools. Tell the employee to try again."
    ))]}


def ask_employee(state: AgentState) -> dict:
    """Collect contact details if needed, confirm escalation, then return to hr/it_agent."""
    logger.info("[ask_employee] Interrupting to collect user info")
    if not notion_token_configured():
        logger.error("[ask_employee] NOTION_TOKEN is missing; ticket flow cannot continue")
        return {"messages": [HumanMessage(content=(
            f"{NOTION_UNAVAILABLE_MESSAGE} "
            "Do not call any tools. Tell the employee that a ticket cannot be opened right now."
        ))]}
    try:
        contact = _prior_employee_contact(state)
        new_replies = []
        if contact is None or not _contact_check_passed(contact):
            question = _missing_contact_question(contact)
            for attempt in range(1, 4):
                user_reply = interrupt(question)
                logger.info("[ask_employee] user replied %r (attempt %d)", user_reply, attempt)
                reply_word = str(user_reply).strip().lower().strip(".!")
                if reply_word in {"quit", "bye", "exit"}:
                    logger.info("[ask_employee] customer asked to exit")
                    return {"messages": [HumanMessage(content=(
                        "The customer asked to exit. "
                        "End the conversation by saying exactly ok bye. Do not call any tools."
                    ))]}
                new_replies.append(str(user_reply))
                reply_check = _employee_contact_is_valid("\n".join(new_replies))
                contact = _merge_contact_check(contact, reply_check)
                if _contact_check_passed(contact):
                    break
                question = contact.message_to_user or _missing_contact_question(contact)
            if contact is None or not _contact_check_passed(contact):
                logger.info("[ask_employee] customer is not responding after 3 attempts")
                return {"messages": [HumanMessage(content=(
                    "The customer is not responding with a valid employee ID, email, and issue description after 3 attempts. "
                    "End the conversation by saying exactly \"You have reached the max of 3 attempts....exiting\". Do not call any tools."
                ))]}

        confirm_reply = interrupt(CONFIRM_ESCALATION_QUESTION)
        logger.info("[ask_employee] confirmation reply %r", confirm_reply)
        if _employee_confirmed_escalation(str(confirm_reply)):
            return _confirmed_ticket_message(contact)
        return _declined_ticket_message()
    except RuntimeError as exc:
        if str(exc) in {CONTACT_CHECK_FAILED_MESSAGE, CONFIRMATION_CHECK_FAILED_MESSAGE}:
            logger.error("[ask_employee] %s", exc)
            return _contact_failure_message(exc)
        raise



it_subgraph = StateGraph(AgentState)
it_subgraph.add_node("agent", it_agent)
it_subgraph.add_node("tools", it_tool_calls)
it_subgraph.add_node("ask_employee", ask_employee)
it_subgraph.add_edge(START, "agent")
it_subgraph.add_conditional_edges("agent", has_it_tool_calls_ask_employee)
it_subgraph.add_edge("tools", "agent")
it_subgraph.add_edge("ask_employee", "agent")
it_subgraph = it_subgraph.compile()



# -------------------------------------------------------------
# Subgraph — HR Worker Tools
# -------------------------------------------------------------
hr_worker_tools = [search_hr_knowledge_base, create_employee_issue, retrieve_employee_issue]
hr_llm = llm.bind_tools(hr_worker_tools)
hr_tools_by_name = {t.name: t for t in hr_worker_tools}

# -------------------------------------------------------------
# Subgraph — HR Agent
# -------------------------------------------------------------
def hr_agent(state: AgentState) -> dict:
    """Call the HR LLM. """
    print("In hr_agent")
    try:
        response = retry_call(
            lambda: hr_llm.invoke(state["messages"]),
            label="HR model",
        )
    except Exception:
        logger.exception("HR model failed after retries")
        return {"messages": [_model_failure_message()]}
    logger.info("[hr:agent] tool_calls=%s", bool(response.tool_calls))
    logger.info("[hr:agent] response: %r", response)

    return {"messages": [response]}


def hr_tool_calls(state: AgentState) -> dict:
    """Execute tool calls from the HR LLM."""
    print("In hr_tool_calls")
    last = state["messages"][-1]
    results = []
    for tc in last.tool_calls:
        name, args = tc["name"], tc["args"]
        logger.info("[hr:tools] %s(%s)", name, args)
        if name in hr_tools_by_name:
            out = _invoke_tool(hr_tools_by_name[name], args, f"HR tool {name}")
        else:
            out = f"Unknown tool: {name}"
        results.append(ToolMessage(content=str(out), tool_call_id=tc["id"]))
    #logger.info("[hr:tools] results: %r", results)
    return {"messages": results}


def has_hr_tool_calls_ask_employee(state: AgentState) -> str:
    """Route to tools, ask the employee after a knowledge-base miss, or end."""
    print("In has_hr_tool_calls_ask_employee")
    last = state["messages"][-1]
    if is_user_facing_failure(getattr(last, "content", None)):
        return END
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    best = _best_hr_fused_score(state)
    if best is not None and best < FUSED_SCORE_THRESHOLD:
        logger.info(
            "[hr:agent] best fused score %.4f is below %.3f",
            best,
            FUSED_SCORE_THRESHOLD,
        )
        return "ask_employee"
    if _knowledge_base_miss(state):
        return "ask_employee"
    return END



hr_subgraph = StateGraph(AgentState)
hr_subgraph.add_node("agent", hr_agent)
hr_subgraph.add_node("tools", hr_tool_calls)
hr_subgraph.add_node("ask_employee", ask_employee)
hr_subgraph.add_edge(START, "agent")
hr_subgraph.add_conditional_edges("agent", has_hr_tool_calls_ask_employee)
hr_subgraph.add_edge("tools", "agent")
hr_subgraph.add_edge("ask_employee", "agent")
hr_subgraph = hr_subgraph.compile()



# -------------------------------------------------------------
#  NODE — IT Worker
# -------------------------------------------------------------
def it_worker_node(state: WorkerInput) -> Command[Literal["synthesizer"]]:
    """IT worker node."""
    print("In it_worker")
    user_query = state.get("user_query", "")
    task_desc = state.get("task_description", user_query)
    logger.info("IT Worker  task=%r", task_desc)

    context = build_context(state.get("messages", []))
    try:
        result = it_subgraph.invoke({"messages": [
            SystemMessage(content=IT_WORKER_PROMPT),
            HumanMessage(content=f"{context} Current Task: {task_desc}\n ")
            #HumanMessage(content=f"{context}Task: {task_desc}\n Active Customer query: {user_query}"),
        ]})
        answer = result["messages"][-1].content
    except GraphBubbleUp:
        raise
    except Exception:
        logger.exception("IT worker failed")
        answer = IT_WORKER_FAILED_MESSAGE

    return Command(
        update={"agent_results": [{"source": "it_support", "response": answer}]},
        goto="synthesizer",
    )



# -------------------------------------------------------------
#  NODE — HR Worker
# -------------------------------------------------------------
def hr_worker_node(state: WorkerInput) -> Command[Literal["synthesizer"]]:
    """HR worker node."""
    print("In hr_worker")
    user_query = state.get("user_query", "")
    task_desc = state.get("task_description", user_query)
    logger.info("HR Worker  task=%r", task_desc)

    context = build_context(state.get("messages", []))
    try:
        result = hr_subgraph.invoke({"messages": [
            SystemMessage(content=HR_WORKER_PROMPT),
            HumanMessage(content=f"{context} Current Task: {task_desc}\n ")
            #HumanMessage(content=f"{context}Task: {task_desc}\n Active Customer query: {user_query}"),
        ]})
        answer = result["messages"][-1].content
    except GraphBubbleUp:
        raise
    except Exception:
        logger.exception("HR worker failed")
        answer = HR_WORKER_FAILED_MESSAGE

    return Command(
        update={"agent_results": [{"source": "hr_support", "response": answer}]},
        goto="synthesizer",
    )

# -------------------------------------------------------------
# Node - Escalation Worker
# -------------------------------------------------------------
escalation_tools = [create_employee_issue, retrieve_employee_issue]
escalation_llm = llm.bind_tools(escalation_tools)
escalation_tools_by_name = {tool.name: tool for tool in escalation_tools}


def escalation_agent_node(state: SmileyFaceSupportState) -> dict:
    """Call the escalation model with the ticket tools."""
    print("In escalation_agent")
    try:
        response = retry_call(
            lambda: escalation_llm.invoke([
                SystemMessage(content=ESCALATION_PROMPT),
                *state.get("messages", []),
            ]),
            label="escalation model",
        )
    except Exception:
        logger.exception("Escalation model failed after retries")
        return {"messages": [AIMessage(content=ESCALATION_FAILED_MESSAGE)]}
    logger.info("[escalation:agent] tool_calls=%s", bool(response.tool_calls))
    logger.info("[escalation:agent] response: %r", response)
    return {"messages": [response]}


def escalation_tool_node(state: SmileyFaceSupportState) -> dict:
    """Run the ticket tool calls from the escalation model."""
    print("In escalation_tools")
    last = state["messages"][-1]
    results = []
    for call in last.tool_calls:
        name, args = call["name"], call["args"]
        logger.info("[escalation:tools] %s(%s)", name, args)
        tool = escalation_tools_by_name.get(name)
        if tool is not None:
            output = _invoke_tool(tool, args, f"escalation tool {name}")
        else:
            output = f"Unknown tool: {name}"
        results.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
    return {"messages": results}


def check_for_escalation_node(state: SmileyFaceSupportState) -> dict:
    """Collect ID, email, and escalation confirmation, then return that reply to the model."""
    text = _escalation_conversation_text(state)
    if "confirmed escalation" in text or "did not confirm" in text or "not responding" in text:
        return {}
    try:
        return ask_employee(state)
    except GraphBubbleUp:
        raise
    except Exception:
        logger.exception("Escalation contact collection failed")
        return {"messages": [AIMessage(content=ESCALATION_FAILED_MESSAGE)]}


def route_escalation(state: SmileyFaceSupportState) -> str:
    """Run tools, ask for confirmation before a new ticket, or finish."""
    last = state["messages"][-1]
    if is_user_facing_failure(getattr(last, "content", None)):
        return "escalation_done"
    text = _escalation_conversation_text(state)
    if getattr(last, "tool_calls", None):
        names = {call["name"] for call in last.tool_calls}
        if "create_employee_issue" in names and "confirmed escalation" not in text:
            return "check_for_escalation"
        return "escalation_tools"
    if "confirmed escalation" in text or "did not confirm" in text or "not responding" in text:
        return "escalation_done"
    messages = state.get("messages", [])
    if len(messages) >= 2 and isinstance(messages[-2], ToolMessage):
        return "escalation_done"
    return "check_for_escalation"


def escalation_done_node(state: SmileyFaceSupportState) -> Command[Literal["synthesizer"]]:
    """Send the escalation reply to the synthesizer."""
    answer = state["messages"][-1].content
    return Command(
        update={"agent_results": [{"source": "escalation", "response": answer}]},
        goto="synthesizer",
    )


def escalation_worker_node(state: WorkerInput) -> Command[Literal["escalation_agent"]]:
    """Add this turn's escalation task to the parent messages and start the escalation agent."""
    print("In escalation_worker")
    user_query = state.get("user_query", "")
    task_desc = state.get("task_description", user_query)
    logger.info("Escalation Worker  task=%r", task_desc)

    context = build_context(state.get("messages", []))
    return Command(
        update={
            "messages": [HumanMessage(content=f"{context}Task: {task_desc}\n Active Customer query: {user_query}")],
            "user_query": user_query,
        },
        goto="escalation_agent",
    ) 




# -------------------------------------------------------------
#  NODE — Orchestrator
# -------------------------------------------------------------

def orchestrator_node(state: SmileyFaceSupportState) -> Command[Literal["hr_worker", "it_worker", "escalation_worker", "synthesizer"]]:
    """Orchestrator node."""

    print("In orchestrator_node")
    user_query = state.get("user_query", "")
    if not user_query and state.get("messages"):
        user_query = state["messages"][-1].content

    logger.info("Orchestrator_node  query=%r", user_query)

    context = build_context(state.get("messages", []))
    try:
        result = retry_call(
            lambda: llm.with_structured_output(ClassificationResult).invoke(
                ORCHESTRATOR_PROMPT + "\n\n" + context + "QUERY: " + user_query
                #ORCHESTRATOR_PROMPT + "\n\n" + "QUERY: " + user_query
            ),
            label="orchestrator model",
        )

    except Exception:
        logger.exception("Orchestrator failed after retries")
        update = {
            "tasks": [],
            "requires_synthesis": False,
            "user_query": user_query,
            "agent_results": [{"source": "orchestrator", "response": ORCHESTRATOR_FAILED_MESSAGE}],
        }
        messages = state.get("messages", [])
        last_human = next(
            (message.content for message in reversed(messages) if isinstance(message, HumanMessage)),
            None,
        )
        if user_query and last_human != user_query:
            update["messages"] = [HumanMessage(content=user_query)]
        return Command(update=update, goto="synthesizer")
    logger.info("Orchestrator result: %r", result)
    # Send result to target workers
    targets:List[Send] = []
    for task in result.tasks:
        targets.append(Send(task.worker, {
            "messages": state.get("messages", []),
            "user_query": user_query,
            "task_description": task.task_description,
        }))

    
    if not targets:
        targets = [Send("synthesizer", {})]

    # The current question is not in messages yet. Append it so the next
    # turn's context includes it. This turn's Send already copied the old list.
    update = {
        "tasks": result.tasks,
        "requires_synthesis": result.requires_synthesis,
        "user_query": user_query,
        "agent_results": [],  # reset stale results from prior turns
    }
    messages = state.get("messages", [])
    last_human = next(
        (message.content for message in reversed(messages) if isinstance(message, HumanMessage)),
        None,
    )
    if user_query and last_human != user_query:
        update["messages"] = [HumanMessage(content=user_query)]

    return Command(update=update, goto=targets)


# -------------------------------------------------------------
#  NODE — Synthesizer
# -------------------------------------------------------------
def synthesizer_node(state: SmileyFaceSupportState) -> dict:
    """Merge results from one or more agents into a single user-facing reply."""
    print("In synthesizer")
    results = state.get("agent_results", [])
    user_query = state.get("user_query", "")

    if not results:
        logger.warning("Synthesizer received no agent results")
        return _synth_final_answer("Sorry, I couldn't process that request. Please try again with a query related to HR or IT.")

    if len(results) == 1:
        logger.info("Synthesizer  single-agent pass-through")
        return _synth_final_answer(results[0]["response"])

    logger.info("Synthesizer  merging %d agent responses", len(results))

    parts = "\n\n".join(
        f"[{r['source'].upper()}]:\n{r['response']}" for r in results
    )
    try:
        merged = retry_call(
            lambda: llm.invoke(synthesizer_prompt(user_query, parts)),
            label="synthesizer model",
        )
        return _synth_final_answer(merged.content)
    except Exception:
        logger.exception("Synthesizer merge failed after retries")
        fallback = "\n\n".join(r["response"] for r in results if r.get("response"))
        return _synth_final_answer(fallback or REQUEST_FAILED_MESSAGE)
