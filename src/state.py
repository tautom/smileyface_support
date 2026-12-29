import operator
from typing import TypedDict, Annotated, Literal
from langchain_core.messages import AnyMessage
from pydantic import BaseModel, Field
from typing import List

def agent_results_reducer(current: list[dict], update: list[dict]) -> list[dict]:
    """Like operator.add, but an empty list signals a reset."""
    if not update:
        return []
    return current + update

class AgentTask(BaseModel):
    """A single task assigned to a specialist worker."""
    worker: Literal["hr_worker", "it_worker", "escalation_worker"] = Field(
        description="Which agent handles this task"
    )
    task_description: str = Field(
        description="What the worker should do"
    )

class SmileyFaceSupportState(TypedDict):
    """State for the SmileyFaceSupport app."""
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    tasks: list[AgentTask]
    requires_synthesis: bool
    agent_results: Annotated[list[dict], agent_results_reducer]
    final_answer: str


class AgentState(TypedDict):
    """Minimal state for the model - tools subgraph loop."""
    messages: Annotated[list[AnyMessage], operator.add]


class ClassificationResult(BaseModel):
    """Orchestrator's routing decision."""
    tasks: List[AgentTask] = Field(description="Tasks to dispatch")
    requires_synthesis: bool = Field(
        description="True when multiple workers must have their results merged"
    )
    reasoning: str = Field(description="Brief explanation of routing decision")

class WorkerInput(TypedDict):
    """Payload delivered to an agent worker node via Send()."""
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    task_description: str



