"""Unit tests for graph state helpers and routing models."""

import pytest
from pydantic import ValidationError

from src.state import AgentTask, ClassificationResult, agent_results_reducer


def test_agent_results_reducer_appends_new_results():
    current = [{"source": "hr", "response": "Leave is 20 days."}]
    update = [{"source": "it", "response": "Restart the VPN client."}]

    assert agent_results_reducer(current, update) == current + update


def test_agent_results_reducer_resets_on_empty_update():
    current = [{"source": "hr", "response": "Leave is 20 days."}]

    assert agent_results_reducer(current, []) == []


def test_classification_result_accepts_known_workers():
    result = ClassificationResult(
        tasks=[
            AgentTask(worker="hr_worker", task_description="Explain overtime."),
            AgentTask(worker="it_worker", task_description="Fix Wi-Fi."),
        ],
        requires_synthesis=True,
        reasoning="The question covers HR and IT.",
    )

    assert [task.worker for task in result.tasks] == ["hr_worker", "it_worker"]
    assert result.requires_synthesis is True


def test_agent_task_rejects_unknown_worker():
    with pytest.raises(ValidationError):
        AgentTask(worker="finance_worker", task_description="Explain payroll.")
