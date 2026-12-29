"""Evaluate orchestrator routing, knowledge-base search, and DeepEval answer quality.

Run from the project root:
    uv run python -m src.evaluations
"""

from __future__ import annotations

from contextlib import contextmanager

from deepeval import assert_test
from deepeval.metrics import FaithfulnessMetric, HallucinationMetric
from deepeval.test_case import LLMTestCase
from langsmith import Client
from langsmith.evaluation import evaluate

from src.config import LANGSMITH_PROJECT, get_logger
from src.corpus import (
    HR_COLLECTION_NAME,
    IT_COLLECTION_NAME,
    embed_upload_hr_knowledge_base,
    embed_upload_it_knowledge_base,
)
from src.eval_data import EVAL_DATA, ORCHESTRATOR_DATASET_NAME
from src.graph import smileyfacesupport_graph
from src.main import SmileyFaceAssistant, _upload_knowledge_base
from src.resilience import ORCHESTRATOR_FAILED_MESSAGE, REQUEST_FAILED_MESSAGE
from src.tools import search_hr_knowledge_base, search_it_knowledge_base


HR_SEARCH_TOOL = "search_hr_knowledge_base"
IT_SEARCH_TOOL = "search_it_knowledge_base"
DEEPEVAL_THRESHOLD = 0.7
NO_CONTEXT = "No context retrieved."

_faithfulness_metric = None
_hallucination_metric = None

logger = get_logger("evaluation")


def ensure_dataset(client: Client | None = None):
    """Create the LangSmith dataset from EVAL_DATA, or refresh it if it already exists."""
    if client is None:
        client = Client()

    existing = list(client.list_datasets(dataset_name=ORCHESTRATOR_DATASET_NAME))
    if existing:
        dataset = existing[0]
        for example in client.list_examples(dataset_id=dataset.id):
            client.delete_example(example.id)
        logger.info("Refreshing LangSmith dataset '%s'", ORCHESTRATOR_DATASET_NAME)
    else:
        dataset = client.create_dataset(
            dataset_name=ORCHESTRATOR_DATASET_NAME,
            description=(
                "Labeled orchestrator routing examples for SmileyFaceSupport. "
                "Each example expects ClassificationResult workers and requires_synthesis."
            ),
        )
        logger.info("Created LangSmith dataset '%s'", ORCHESTRATOR_DATASET_NAME)

    client.create_examples(
        inputs=[example["inputs"] for example in EVAL_DATA],
        outputs=[example["outputs"] for example in EVAL_DATA],
        dataset_id=dataset.id,
    )
    logger.info("Loaded %d examples into '%s'", len(EVAL_DATA), ORCHESTRATOR_DATASET_NAME)
    return dataset


def _task_dict(task) -> dict:
    """Turn an AgentTask or dict into a plain routing record."""
    if hasattr(task, "model_dump"):
        return task.model_dump()
    if isinstance(task, dict):
        return {
            "worker": task.get("worker", ""),
            "task_description": task.get("task_description", ""),
        }
    return {
        "worker": getattr(task, "worker", ""),
        "task_description": getattr(task, "task_description", ""),
    }


def _workers(tasks) -> list[str]:
    """Return the worker names from a routing decision, in a stable order."""
    return sorted({_task_dict(task)["worker"] for task in (tasks or []) if _task_dict(task)["worker"]})


def _routing_from_state(assistant: SmileyFaceAssistant) -> dict:
    """Read the orchestrator's tasks and any specialist replies from graph state."""
    if assistant._config is None:
        return {"tasks": [], "requires_synthesis": False, "answer": ""}

    snapshot = smileyfacesupport_graph.get_state(assistant._config)
    values = snapshot.values or {}
    answer = values.get("final_answer") or ""
    if not answer:
        answer = "\n\n".join(
            result.get("response", "")
            for result in (values.get("agent_results") or [])
            if result.get("response")
        )
    return {
        "tasks": [_task_dict(task) for task in (values.get("tasks") or [])],
        "requires_synthesis": bool(values.get("requires_synthesis", False)),
        "answer": answer,
    }


@contextmanager
def _record_knowledge_base_searches():
    """Record whether the HR and IT subgraphs called their search tools."""
    called = {HR_SEARCH_TOOL: False, IT_SEARCH_TOOL: False}
    contexts: list[str] = []
    original_hr = search_hr_knowledge_base.func
    original_it = search_it_knowledge_base.func

    def _wrap(original, name: str):
        def wrapped(*args, **kwargs):
            called[name] = True
            result = original(*args, **kwargs)
            if result:
                contexts.append(str(result))
            return result

        return wrapped

    search_hr_knowledge_base.func = _wrap(original_hr, HR_SEARCH_TOOL)
    search_it_knowledge_base.func = _wrap(original_it, IT_SEARCH_TOOL)
    try:
        yield called, contexts
    finally:
        search_hr_knowledge_base.func = original_hr
        search_it_knowledge_base.func = original_it


def run_assistant(inputs: dict) -> dict:
    """Ask one evaluation question and run a fresh SmileyFaceSupport session.

    Escalation questions can pause for employee details. Routing is already
    decided at that point, so the paused turn is left unanswered and the
    orchestrator decision is read from graph state.
    """
    question = inputs["question"]
    assistant = SmileyFaceAssistant()
    with _record_knowledge_base_searches() as (search_calls, contexts):
        turn = assistant.start_turn(question)
    routing = _routing_from_state(assistant)
    answer = turn.answer or routing.get("answer") or ""
    failed = answer in {ORCHESTRATOR_FAILED_MESSAGE, REQUEST_FAILED_MESSAGE}
    retrieval_context = contexts or [NO_CONTEXT]
    return {
        "question": question,
        "answer": answer,
        "interrupt_prompt": turn.interrupt_prompt or "",
        "tasks": routing["tasks"],
        "workers": _workers(routing["tasks"]),
        "requires_synthesis": routing["requires_synthesis"],
        "hr_search_called": search_calls[HR_SEARCH_TOOL],
        "it_search_called": search_calls[IT_SEARCH_TOOL],
        "retrieval_context": retrieval_context,
        "failed": failed,
    }


def _run_failed(run) -> bool:
    """True when the assistant could not produce a routing decision."""
    outputs = run.outputs or {}
    return bool(outputs.get("failed")) or outputs.get("answer") in {
        ORCHESTRATOR_FAILED_MESSAGE,
        REQUEST_FAILED_MESSAGE,
    }


def routing_evaluator(run, example):
    """Score 1.0 when the predicted workers match the labeled workers."""
    if _run_failed(run):
        return {
            "key": "routing_accuracy",
            "score": 0.0,
            "comment": "The assistant did not return a routing decision.",
        }
    predicted = _workers((run.outputs or {}).get("tasks"))
    expected = _workers((example.outputs or {}).get("tasks"))
    score = 1.0 if predicted == expected else 0.0
    return {
        "key": "routing_accuracy",
        "score": score,
        "comment": f"expected {expected or ['none']}, got {predicted or ['none']}",
    }


def synthesis_evaluator(run, example):
    """Score 1.0 when requires_synthesis matches the label."""
    if _run_failed(run):
        return {
            "key": "synthesis_accuracy",
            "score": 0.0,
            "comment": "The assistant did not return a routing decision.",
        }
    predicted = bool((run.outputs or {}).get("requires_synthesis", False))
    expected = bool((example.outputs or {}).get("requires_synthesis", False))
    score = 1.0 if predicted == expected else 0.0
    return {
        "key": "synthesis_accuracy",
        "score": score,
        "comment": f"expected {expected}, got {predicted}",
    }


def knowledge_base_search_evaluator(run, example):
    """Score 1.0 when HR and IT queries called the matching search tool.

    Escalation and unrelated questions do not need a knowledge-base search.
    Mixed HR and IT questions must call both search tools.
    """
    expected_workers = set(_workers((example.outputs or {}).get("tasks")))
    needs_hr = "hr_worker" in expected_workers
    needs_it = "it_worker" in expected_workers
    if not needs_hr and not needs_it:
        return {
            "key": "knowledge_base_search",
            "score": 1.0,
            "comment": "Not an HR or IT query.",
        }
    if _run_failed(run):
        return {
            "key": "knowledge_base_search",
            "score": 0.0,
            "comment": "The assistant did not complete the HR or IT search.",
        }

    outputs = run.outputs or {}
    missing = []
    called = []
    if needs_hr:
        if outputs.get("hr_search_called"):
            called.append(HR_SEARCH_TOOL)
        else:
            missing.append(HR_SEARCH_TOOL)
    if needs_it:
        if outputs.get("it_search_called"):
            called.append(IT_SEARCH_TOOL)
        else:
            missing.append(IT_SEARCH_TOOL)

    if missing:
        return {
            "key": "knowledge_base_search",
            "score": 0.0,
            "comment": f"missing {missing}; called {called or ['none']}",
        }
    return {
        "key": "knowledge_base_search",
        "score": 1.0,
        "comment": f"called {called}",
    }


def _needs_answer_quality(example) -> bool:
    """True when the labeled route is an HR or IT knowledge-base question."""
    workers = set(_workers((example.outputs or {}).get("tasks")))
    return bool(workers & {"hr_worker", "it_worker"})


def _deepeval_test_case(run, example) -> LLMTestCase | None:
    """Build a DeepEval case from the question, answer, and retrieved records."""
    outputs = run.outputs or {}
    question = (example.inputs or {}).get("question") or outputs.get("question") or ""
    answer = outputs.get("answer") or ""
    context = outputs.get("retrieval_context") or [NO_CONTEXT]
    if not question or not answer:
        return None
    return LLMTestCase(
        input=question,
        actual_output=answer,
        retrieval_context=context,
        context=context,
    )


def _faithfulness() -> FaithfulnessMetric:
    """Create the DeepEval faithfulness judge once."""
    global _faithfulness_metric
    if _faithfulness_metric is None:
        _faithfulness_metric = FaithfulnessMetric(threshold=DEEPEVAL_THRESHOLD)
    return _faithfulness_metric


def _hallucination() -> HallucinationMetric:
    """Create the DeepEval hallucination judge once."""
    global _hallucination_metric
    if _hallucination_metric is None:
        _hallucination_metric = HallucinationMetric(threshold=DEEPEVAL_THRESHOLD)
    return _hallucination_metric


def faithfulness_evaluator(run, example):
    """Score how well the answer stays grounded in the retrieved context.

    DeepEval faithfulness is higher-is-better. Escalation and unrelated
    questions are skipped because they do not use the HR or IT knowledge base.
    """
    if not _needs_answer_quality(example):
        return {
            "key": "faithfulness",
            "score": 1.0,
            "comment": "Not an HR or IT query.",
        }
    if _run_failed(run):
        return {
            "key": "faithfulness",
            "score": 0.0,
            "comment": "The assistant did not return an answer to judge.",
        }

    test_case = _deepeval_test_case(run, example)
    if test_case is None:
        return {
            "key": "faithfulness",
            "score": 0.0,
            "comment": "Missing question or answer for DeepEval.",
        }

    metric = _faithfulness()
    try:
        metric.measure(test_case, _show_indicator=False)
    except TypeError:
        metric.measure(test_case)
    except Exception as exc:
        return {
            "key": "faithfulness",
            "score": 0.0,
            "comment": f"DeepEval faithfulness failed: {type(exc).__name__}: {exc}",
        }

    passed = metric.is_successful()
    reason = (metric.reason or "").replace("\n", " ")
    return {
        "key": "faithfulness",
        "score": float(metric.score or 0.0),
        "comment": f"{'PASS' if passed else 'FAIL'} threshold {DEEPEVAL_THRESHOLD}. {reason}".strip(),
    }


def hallucination_evaluator(run, example):
    """Score how much of the answer is unsupported by the retrieved context.

    DeepEval hallucination is lower-is-better. The LangSmith score is inverted
    so 1.0 means no hallucination. Escalation and unrelated questions are skipped.
    """
    if not _needs_answer_quality(example):
        return {
            "key": "hallucination",
            "score": 1.0,
            "comment": "Not an HR or IT query.",
        }
    if _run_failed(run):
        return {
            "key": "hallucination",
            "score": 0.0,
            "comment": "The assistant did not return an answer to judge.",
        }

    test_case = _deepeval_test_case(run, example)
    if test_case is None:
        return {
            "key": "hallucination",
            "score": 0.0,
            "comment": "Missing question or answer for DeepEval.",
        }

    metric = _hallucination()
    try:
        metric.measure(test_case, _show_indicator=False)
    except TypeError:
        metric.measure(test_case)
    except Exception as exc:
        return {
            "key": "hallucination",
            "score": 0.0,
            "comment": f"DeepEval hallucination failed: {type(exc).__name__}: {exc}",
        }

    hallucination_score = float(metric.score or 0.0)
    passed = metric.is_successful()
    reason = (metric.reason or "").replace("\n", " ")
    return {
        "key": "hallucination",
        "score": 1.0 - hallucination_score,
        "comment": (
            f"DeepEval hallucination {hallucination_score:.2f} "
            f"({'PASS' if passed else 'FAIL'} threshold {DEEPEVAL_THRESHOLD}). {reason}"
        ).strip(),
    }


def report_results(results) -> None:
    """Print per-question scores and the average routing result."""
    rows = list(results)
    routing_scores = []
    synthesis_scores = []
    search_scores = []
    faithfulness_scores = []
    hallucination_scores = []

    print("\nOrchestrator routing evaluation")
    print("=" * 72)
    for row in rows:
        example = row["example"]
        run = row["run"]
        question = (example.inputs or {}).get("question", "")
        outputs = run.outputs or {}
        feedback = {
            item.key: item
            for item in (row["evaluation_results"] or {}).get("results", [])
        }
        routing = feedback.get("routing_accuracy")
        synthesis = feedback.get("synthesis_accuracy")
        search = feedback.get("knowledge_base_search")
        faithfulness = feedback.get("faithfulness")
        hallucination = feedback.get("hallucination")
        routing_score = float(getattr(routing, "score", 0.0) or 0.0)
        synthesis_score = float(getattr(synthesis, "score", 0.0) or 0.0)
        search_score = float(getattr(search, "score", 0.0) or 0.0)
        faithfulness_score = float(getattr(faithfulness, "score", 0.0) or 0.0)
        hallucination_score = float(getattr(hallucination, "score", 0.0) or 0.0)
        routing_scores.append(routing_score)
        synthesis_scores.append(synthesis_score)
        search_scores.append(search_score)
        faithfulness_scores.append(faithfulness_score)
        hallucination_scores.append(hallucination_score)

        print(f"Question: {question}")
        print(f"  Predicted workers: {outputs.get('workers') or ['none']}")
        print(f"  Requires synthesis: {outputs.get('requires_synthesis')}")
        print(f"  HR search called: {outputs.get('hr_search_called')}")
        print(f"  IT search called: {outputs.get('it_search_called')}")
        print(f"  Routing accuracy: {routing_score:.1f}  ({getattr(routing, 'comment', '')})")
        print(f"  Synthesis accuracy: {synthesis_score:.1f}  ({getattr(synthesis, 'comment', '')})")
        print(f"  Knowledge-base search: {search_score:.1f}  ({getattr(search, 'comment', '')})")
        print(f"  Faithfulness: {faithfulness_score:.2f}  ({getattr(faithfulness, 'comment', '')})")
        print(f"  Hallucination groundedness: {hallucination_score:.2f}  ({getattr(hallucination, 'comment', '')})")
        if outputs.get("interrupt_prompt"):
            print(f"  Assistant paused: {outputs['interrupt_prompt']}")
        elif outputs.get("answer"):
            answer = outputs["answer"].replace("\n", " ")
            print(f"  Answer: {answer[:180]}")
        if outputs.get("failed") or outputs.get("answer") in {
            ORCHESTRATOR_FAILED_MESSAGE,
            REQUEST_FAILED_MESSAGE,
        }:
            print("  The assistant could not complete this request.")
        print("-" * 72)

    count = len(rows) or 1
    print(f"Examples: {len(rows)}")
    print(f"Average routing accuracy: {sum(routing_scores) / count:.2f}")
    print(f"Average synthesis accuracy: {sum(synthesis_scores) / count:.2f}")
    print(f"Average knowledge-base search: {sum(search_scores) / count:.2f}")
    print(f"Average faithfulness: {sum(faithfulness_scores) / count:.2f}")
    print(f"Average hallucination groundedness: {sum(hallucination_scores) / count:.2f}")
    experiment_name = getattr(results, "experiment_name", None)
    url = getattr(results, "url", None)
    if experiment_name:
        print(f"LangSmith experiment: {experiment_name}")
    if url:
        print(f"LangSmith results: {url}")


def main() -> None:
    """Load the knowledge base, run the assistant on EVAL_DATA, and report scores."""
    _upload_knowledge_base(embed_upload_it_knowledge_base, IT_COLLECTION_NAME, "IT")
    _upload_knowledge_base(embed_upload_hr_knowledge_base, HR_COLLECTION_NAME, "HR")

    client = Client()
    ensure_dataset(client)

    print("Running SmileyFaceSupport on the orchestrator routing dataset...")
    results = evaluate(
        run_assistant,
        data=ORCHESTRATOR_DATASET_NAME,
        evaluators=[
            routing_evaluator,
            synthesis_evaluator,
            knowledge_base_search_evaluator,
            faithfulness_evaluator,
            hallucination_evaluator,
        ],
        experiment_prefix="smileyface-orchestrator-routing",
        metadata={"project": LANGSMITH_PROJECT, "model": "gpt-4o"},
        max_concurrency=0,
        client=client,
    )
    report_results(results)


if __name__ == "__main__":
    main()
