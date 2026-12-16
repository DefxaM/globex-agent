from collections import Counter, defaultdict
import json
from pathlib import Path

from scripts.eval.build_product_retrieval_800 import BUCKETS, build_cases


ROOT = Path(__file__).resolve().parents[1]


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_generated_800_dataset_has_balanced_buckets_and_group_isolation():
    cases = build_cases(
        _read(ROOT / "data/catalog-v2.jsonl"),
        _read(ROOT / "eval/v2/product_retrieval.jsonl"),
    )
    assert len(cases) == 800
    assert Counter(case["scenario"] for case in cases) == Counter({bucket: 100 for bucket in BUCKETS})
    assert Counter(case["split"] for case in cases) == {"dev": 200, "holdout": 600}
    by_group = defaultdict(set)
    for case in cases:
        by_group[case["group_id"]].add(case["split"])
    assert all(len(splits) == 1 for splits in by_group.values())


def test_versioned_800_dataset_matches_deterministic_builder():
    expected = build_cases(
        _read(ROOT / "data/catalog-v2.jsonl"),
        _read(ROOT / "eval/v2/product_retrieval.jsonl"),
    )
    actual = _read(ROOT / "eval/v4/product_retrieval_800.jsonl")
    assert actual == expected
