"""
Main Graph for the SmileyFaceSupport multi-agent system.
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.config import get_logger
from src.nodes import (
    orchestrator_node,
    it_worker_node,
    hr_worker_node,
    escalation_worker_node,
    escalation_agent_node,
    escalation_tool_node,
    check_for_escalation_node,
    route_escalation,
    escalation_done_node,
    synthesizer_node,
)
from src.state import SmileyFaceSupportState

logger = get_logger("graph")


def build_graph() -> StateGraph:
    """Create, wire, and compile the SmileyFaceSupport multi-agent graph."""

    builder = StateGraph(SmileyFaceSupportState)

    # ----------------------------------------------------
    # Add nodes
    # ----------------------------------------------------
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("it_worker", it_worker_node)
    builder.add_node("hr_worker", hr_worker_node)
    builder.add_node("escalation_worker", escalation_worker_node)
    builder.add_node("escalation_agent", escalation_agent_node)
    builder.add_node("escalation_tools", escalation_tool_node)
    builder.add_node("check_for_escalation", check_for_escalation_node)
    builder.add_node("escalation_done", escalation_done_node)
    builder.add_node("synthesizer", synthesizer_node)

    # ----------------------------------------------------
    # Add edges
    # ----------------------------------------------------
    #instead of conditional edges, Send is being used to route to the correct agent.
    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges("escalation_agent", route_escalation)
    builder.add_edge("escalation_tools", "escalation_agent")
    builder.add_edge("check_for_escalation", "escalation_agent")
    builder.add_edge("synthesizer", END)
    # ----------------------------------------------------
    # Compile with checkpointer
    # ----------------------------------------------------
    memory = MemorySaver()
    graph = builder.compile(checkpointer=memory)
    logger.info("Graph compiled  (with MemorySaver for conversation persistence and interrupt-based HITL)")
    return graph
# ----------------------------------------------------
# Module-level singleton main graph
# ----------------------------------------------------
smileyfacesupport_graph = build_graph()
