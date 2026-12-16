"""构建 800 条分桶商品检索评测集。

数据只来自冻结的 catalog-v2 和既有人工语义题，不调用模型，也不读取被测排序结果。
32 个商品主题各生成 25 条；同一主题只属于一个 split，避免模板和商品主题泄漏。
"""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import re

from app.domain.catalog.exchange_rate import ExchangeRateTable


ROOT = Path(__file__).resolve().parents[2]
BUCKETS = (
    "semantic_usage",
    "exact_title",
    "exact_product_id",
    "exact_sku_id",
    "composite_constraints",
    "negative_constraint",
    "cross_language",
    "empty_result",
)
PROVENANCE = (
    "由冻结 catalog-v2 与既有人工语义题确定性生成；未调用模型生成金标，"
    "未读取被测检索得分"
)
_RATES = ExchangeRateTable().rates_to_cny


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _available(record: dict, ship_to: str | None = None) -> bool:
    return any(int(sku["stock"]) > 0 for sku in record["skus"]) and (
        ship_to is None or ship_to in record["ships_to"]
    )


def _representatives(records: list[dict], *, ship_to: str = "CN") -> list[dict]:
    by_canonical: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_canonical[record["canonical_product_id"]].append(record)
    selected = []
    for canonical_id in sorted(by_canonical):
        choices = [row for row in by_canonical[canonical_id] if _available(row, ship_to)]
        choices = choices or [row for row in by_canonical[canonical_id] if _available(row)]
        if choices:
            selected.append(sorted(choices, key=lambda row: row["product_id"])[0])
    return selected


def _first_available_sku(record: dict) -> dict:
    return next(sku for sku in record["skus"] if int(sku["stock"]) > 0)


def _target_price(record: dict, currency: str = "CNY") -> float:
    sku = _first_available_sku(record)
    return round(float(sku["price_major"]) * _RATES[sku["currency"]] / _RATES[currency], 2)


def _model_family(title: str) -> str:
    match = re.search(r"GX-\d{2}", title)
    if not match:
        raise ValueError(f"标题缺少 GX 系列：{title}")
    return match.group(0)


def _base_case(family: int, bucket: str, index: int, split: str) -> dict:
    return {
        "id": f"r800-f{family:02d}-{bucket}-{index}",
        "family": family,
        "group_id": f"r800-family-{family:02d}",
        "scenario": bucket,
        "split": split,
        "top_k": 5,
        "target_currency": "CNY",
        "provenance": PROVENANCE,
    }


def build_cases(catalog: list[dict], references: list[dict]) -> list[dict]:
    family_records: dict[int, list[dict]] = defaultdict(list)
    for record in catalog:
        if record.get("evaluation_family") is not None:
            family_records[int(record["evaluation_family"])].append(record)
    if sorted(family_records) != list(range(32)):
        raise ValueError("catalog-v2 必须包含连续的 32 个 evaluation_family")

    intent_by_family = {
        int(row["family"]): row for row in references if row.get("kind") == "intent"
    }
    if set(intent_by_family) != set(family_records):
        raise ValueError("既有人工语义题未覆盖全部 32 个主题")

    cases: list[dict] = []
    materials = ("合成聚合物", "金属", "天然纤维", "玻璃", "陶瓷", "天然材料")
    for family, records in sorted(family_records.items()):
        split = "dev" if family < 8 else "holdout"
        representatives = _representatives(records)
        if not representatives:
            raise ValueError(f"主题 {family} 没有可售 canonical 商品")
        intent = intent_by_family[family]
        family_code = _model_family(representatives[0]["title"])
        category = representatives[0]["category"]
        counts = {bucket: 3 for bucket in BUCKETS}
        counts[BUCKETS[family % len(BUCKETS)]] += 1

        # 语义用途：继承既有人工题的 canonical 金标，仅改写外层表达。
        semantic_queries = (
            intent["query"],
            f"请按实际用途推荐：{intent['query']}",
            f"我不确定商品名，需求是：{intent['query']}，请找最符合的型号",
            f"帮我解决这个使用场景：{intent['query']}",
        )
        for index in range(counts["semantic_usage"]):
            case = _base_case(family, "semantic_usage", index, split)
            case.update(
                query=semantic_queries[index],
                ship_to="CN",
                relevant=intent["relevant"],
                relevant_canonical_ids=intent["relevant_canonical_ids"],
                expected_empty=False,
            )
            cases.append(case)

        # 精确标题：每条只对应一个 canonical 商品。
        for index in range(counts["exact_title"]):
            target = representatives[index % len(representatives)]
            case = _base_case(family, "exact_title", index, split)
            case.update(
                query=(
                    target["title"]
                    if index == 0
                    else f"查找准确型号：{target['title']}"
                    if index == 1
                    else f"只看这个完整商品名：{target['title']}"
                    if index == 2
                    else f"精确标题核对：{target['title']}"
                ),
                ship_to="CN",
                relevant=[target["product_id"]],
                relevant_canonical_ids=[target["canonical_product_id"]],
                expected_empty=False,
            )
            cases.append(case)

        # 商品 ID 与 SKU ID 通过结构化字段走权威目录直查，不靠向量猜实体存在性。
        available_listings = sorted(
            [row for row in records if _available(row, "CN")], key=lambda row: row["product_id"]
        )
        for index in range(counts["exact_product_id"]):
            target = available_listings[index]
            case = _base_case(family, "exact_product_id", index, split)
            case.update(
                query=f"精确查询商品 {target['product_id']}",
                product_id=target["product_id"],
                ship_to="CN",
                relevant=[target["product_id"]],
                relevant_canonical_ids=[target["canonical_product_id"]],
                expected_empty=False,
            )
            cases.append(case)

        available_skus = [
            (row, sku)
            for row in available_listings
            for sku in row["skus"]
            if int(sku["stock"]) > 0
        ]
        for index in range(counts["exact_sku_id"]):
            target, sku = available_skus[index]
            case = _base_case(family, "exact_sku_id", index, split)
            case.update(
                query=f"精确查询规格 {sku['sku_id']}",
                product_id=target["product_id"],
                sku_id=sku["sku_id"],
                ship_to="CN",
                relevant=[target["product_id"]],
                relevant_canonical_ids=[target["canonical_product_id"]],
                expected_empty=False,
            )
            cases.append(case)

        # 复合约束：型号语义 + 品类/配送/材质/价格均需满足。
        for index in range(counts["composite_constraints"]):
            target = representatives[index % len(representatives)]
            material = target["material_tags"][0]
            cap = round(_target_price(target) + 0.01, 2)
            case = _base_case(family, "composite_constraints", index, split)
            case.update(
                query=f"{target['title']}，寄到中国，{material}，预算不超过 {cap:.2f} CNY",
                category=target["category"],
                ship_to="CN",
                required_material_tags=[material],
                excluded_material_tags=[],
                price_max_major=cap,
                relevant=[target["product_id"]],
                relevant_canonical_ids=[target["canonical_product_id"]],
                expected_empty=False,
            )
            cases.append(case)

        # 否定条件：要求目标材质，同时排除一个确定不存在于目标商品的材质。
        for index in range(counts["negative_constraint"]):
            target = representatives[index % len(representatives)]
            required = target["material_tags"][0]
            excluded = next(material for material in materials if material not in target["material_tags"])
            case = _base_case(family, "negative_constraint", index, split)
            case.update(
                query=f"{target['title']}，必须是{required}，不要{excluded}",
                category=target["category"],
                ship_to="CN",
                required_material_tags=[required],
                excluded_material_tags=[excluded],
                relevant=[target["product_id"]],
                relevant_canonical_ids=[target["canonical_product_id"]],
                expected_empty=False,
            )
            cases.append(case)

        # 跨语言查询保留品牌与型号锚点，单独检验外语表达对中文目录的召回。
        cross_queries = (
            f"Roamix {family_code} product for {category}",
            f"Find the best Roamix {family_code} model for this use",
            f"Buscar el modelo Roamix {family_code} adecuado",
            f"Je cherche le modèle Roamix {family_code} adapté",
        )
        relevant_reps = representatives[:4]
        for index in range(counts["cross_language"]):
            case = _base_case(family, "cross_language", index, split)
            case.update(
                query=cross_queries[index],
                query_language=("en" if index < 2 else "es" if index == 2 else "fr"),
                ship_to="CN",
                relevant=[row["product_id"] for row in relevant_reps],
                relevant_canonical_ids=[row["canonical_product_id"] for row in relevant_reps],
                expected_empty=False,
            )
            cases.append(case)

        # 三类空结果：不可配送、零预算、排除目标材质；额外题轮转复用不可配送口径。
        empty_specs = (
            {"query": f"{family_code} 寄到 BR", "ship_to": "BR"},
            {"query": f"{family_code} 预算 0 CNY", "ship_to": "CN", "price_max_major": 0.0},
            {
                "query": (
                    f"{family_code}，必须是{representatives[0]['material_tags'][0]}，"
                    f"同时不要{representatives[0]['material_tags'][0]}"
                ),
                "ship_to": "CN",
                "category": category,
                "required_material_tags": [representatives[0]["material_tags"][0]],
                "excluded_material_tags": [representatives[0]["material_tags"][0]],
            },
            {"query": f"{family_code} 必须寄到 BR", "ship_to": "BR"},
        )
        for index in range(counts["empty_result"]):
            case = _base_case(family, "empty_result", index, split)
            case.update(empty_specs[index], relevant=[], relevant_canonical_ids=[], expected_empty=True)
            cases.append(case)

    validate_cases(cases)
    return cases


def validate_cases(cases: list[dict]) -> None:
    if len(cases) != 800 or len({case["id"] for case in cases}) != 800:
        raise ValueError("评测集必须恰好包含 800 个唯一用例")
    buckets = Counter(case["scenario"] for case in cases)
    if buckets != Counter({bucket: 100 for bucket in BUCKETS}):
        raise ValueError(f"分桶数量错误：{dict(buckets)}")
    splits = Counter(case["split"] for case in cases)
    if splits != Counter({"dev": 200, "holdout": 600}):
        raise ValueError(f"切分数量错误：{dict(splits)}")
    family_splits: dict[int, set[str]] = defaultdict(set)
    for case in cases:
        family_splits[int(case["family"])].add(case["split"])
        if bool(case["relevant_canonical_ids"]) == bool(case["expected_empty"]):
            raise ValueError(f"{case['id']} 的空结果标记与金标冲突")
    if any(len(values) != 1 for values in family_splits.values()):
        raise ValueError("同一商品主题跨 split 泄漏")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "eval/v4/product_retrieval_800.jsonl")
    args = parser.parse_args()
    catalog = _read_jsonl(ROOT / "data/catalog-v2.jsonl")
    references = _read_jsonl(ROOT / "eval/v2/product_retrieval.jsonl")
    cases = build_cases(catalog, references)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n" for case in cases),
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "cases": len(cases), "buckets": dict(Counter(c["scenario"] for c in cases)), "splits": dict(Counter(c["split"] for c in cases))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
