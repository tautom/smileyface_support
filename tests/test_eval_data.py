"""Unit tests for the labeled orchestrator evaluation dataset."""

from src.eval_data import EVAL_DATA, ORCHESTRATOR_DATASET_NAME
from src.state import ClassificationResult

ALLOWED_WORKERS = {"hr_worker", "it_worker", "escalation_worker"}


def test_eval_dataset_has_a_stable_name():
    assert ORCHESTRATOR_DATASET_NAME == "smileyface-orchestrator-routing"


def test_eval_examples_match_the_classification_schema():
    assert EVAL_DATA
    for example in EVAL_DATA:
        assert example["inputs"]["question"]
        outputs = example["outputs"]
        ClassificationResult(
            tasks=outputs["tasks"],
            requires_synthesis=outputs["requires_synthesis"],
            reasoning="Labeled evaluation example.",
        )
        workers = {task["worker"] for task in outputs["tasks"]}
        assert workers <= ALLOWED_WORKERS
        if len(workers) > 1:
            assert outputs["requires_synthesis"] is True
        else:
            assert outputs["requires_synthesis"] is False
