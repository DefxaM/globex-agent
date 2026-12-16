import json
from pathlib import Path

from scripts.eval.memory_retrieval_v2 import evaluate_rows, expand_dataset


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_expands_to_buyer_isolated_dev_and_holdout():
    spec = json.loads((ROOT / "eval/memory/v2/benchmark.json").read_text(encoding="utf-8"))
    memories, cases, dislikes = expand_dataset(spec)
    assert len(cases) == 240
    assert sum(case["split"] == "dev" for case in cases) == 168
    assert sum(case["split"] == "holdout" for case in cases) == 72
    assert {case["buyer_id"] for case in cases if case["split"] == "dev"}.isdisjoint(
        {case["buyer_id"] for case in cases if case["split"] == "holdout"}
    )
    assert all(len(ids) == 5 for ids in dislikes.values())
    assert all(memory.buyer_id for memory in memories)


def test_multilabel_metrics_and_empty_query_false_injection_are_separate():
    rows = [
        {"expected_memory_ids": ["a", "b"], "predicted_memory_ids": ["a", "x", "b"], "forbidden_memory_ids": []},
        {"expected_memory_ids": [], "predicted_memory_ids": ["x"], "forbidden_memory_ids": []},
    ]
    metrics = evaluate_rows(rows, 5)
    assert metrics["recall_at_5"] == 1.0
    assert metrics["hit_at_5"] == 1.0
    assert metrics["precision_at_5"] == 2 / 3
    assert metrics["no_relevant_false_injection_rate"] == 1.0
    assert metrics["macro_set_f1"] == 0.4


def test_forbidden_memory_is_a_separate_gate_signal():
    rows = [{"expected_memory_ids": [], "predicted_memory_ids": ["deleted"], "forbidden_memory_ids": ["deleted"]}]
    assert evaluate_rows(rows, 5)["forbidden_hit_rate"] == 1.0
