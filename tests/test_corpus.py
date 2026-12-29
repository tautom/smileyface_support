"""Unit tests for corpus loading and rank fusion."""

from src.corpus import build_document, load_hr_dataset, rank_list, rrf


def test_load_hr_dataset_reads_category_and_policy_records():
    records = load_hr_dataset()

    assert records
    assert {"Category", "Policy"} <= set(records[0])
    assert all(record["Category"] and record["Policy"] for record in records)


def test_build_document_includes_ticket_fields():
    document = build_document({
        "user_message": "Laptop will not boot",
        "id": "T-1",
        "category": "Hardware",
        "subcategory": "Laptop",
        "product": "MacBook",
        "environment": "macOS",
        "resolution_steps": "Reset SMC",
        "tags": "boot,power",
    })

    assert "user_message: Laptop will not boot" in document
    assert "resolution_steps: Reset SMC" in document


def test_rank_list_assigns_one_based_ranks():
    class Point:
        def __init__(self, point_id):
            self.id = point_id

    assert rank_list([Point("a"), Point("b")]) == [("a", 1), ("b", 2)]


def test_rrf_ranks_items_that_appear_high_in_both_lists_first():
    fused = rrf([
        [("doc-a", 1), ("doc-b", 2)],
        [("doc-b", 1), ("doc-c", 2)],
    ])

    assert fused[0][0] == "doc-b"
    assert {item_id for item_id, _score in fused} == {"doc-a", "doc-b", "doc-c"}
