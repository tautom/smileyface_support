"""Unit tests for evaluation scoring helpers."""

from types import SimpleNamespace

from src.evaluations import (
    _needs_answer_quality,
    _task_dict,
    _workers,
    knowledge_base_search_evaluator,
    routing_evaluator,
    synthesis_evaluator,
)
from src.resilience import REQUEST_FAILED_MESSAGE
from src.state import AgentTask


def test_task_dict_and_workers_normalize_routing_records():
    tasks = [
        AgentTask(worker="it_worker", task_description="Fix Wi-Fi."),
        {"worker": "hr_worker", "task_description": "Explain leave."},
        SimpleNamespace(worker="it_worker", task_description="Fix Wi-Fi again."),
    ]

    assert _task_dict(tasks[0])["worker"] == "it_worker"
    assert _workers(tasks) == ["hr_worker", "it_worker"]


def test_routing_and_synthesis_evaluators_score_matches(run, example):
    outputs = {
        "tasks": [{"worker": "hr_worker", "task_description": "Explain overtime."}],
        "requires_synthesis": False,
        "failed": False,
        "answer": "Overtime must be approved.",
    }
    labeled = example({
        "tasks": [{"worker": "hr_worker", "task_description": "Explain the overtime policies."}],
        "requires_synthesis": False,
    })

    assert routing_evaluator(run(outputs), labeled)["score"] == 1.0
    assert synthesis_evaluator(run(outputs), labeled)["score"] == 1.0


def test_routing_evaluator_scores_failed_runs_as_zero(run, example):
    failed = run({"failed": True, "answer": REQUEST_FAILED_MESSAGE, "tasks": []})
    labeled = example({"tasks": [{"worker": "hr_worker"}], "requires_synthesis": False})

    assert routing_evaluator(failed, labeled)["score"] == 0.0
    assert synthesis_evaluator(failed, labeled)["score"] == 0.0


def test_knowledge_base_search_evaluator_requires_matching_tools(run, example):
    hr_example = example({"tasks": [{"worker": "hr_worker"}], "requires_synthesis": False})
    mixed_example = example({
        "tasks": [{"worker": "hr_worker"}, {"worker": "it_worker"}],
        "requires_synthesis": True,
    })
    escalation_example = example({"tasks": [{"worker": "escalation_worker"}], "requires_synthesis": False})

    hr_hit = run({"hr_search_called": True, "it_search_called": False, "failed": False})
    mixed_miss = run({"hr_search_called": True, "it_search_called": False, "failed": False})

    assert knowledge_base_search_evaluator(hr_hit, hr_example)["score"] == 1.0
    assert knowledge_base_search_evaluator(mixed_miss, mixed_example)["score"] == 0.0
    assert knowledge_base_search_evaluator(hr_hit, escalation_example)["score"] == 1.0
    assert _needs_answer_quality(hr_example) is True
    assert _needs_answer_quality(escalation_example) is False
