"""对真实 Dense 检索证据执行答案生成、双次 LLM Judge 与 RAGAS 0.3.9。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from openai import AsyncOpenAI


ROOT = Path(__file__).resolve().parents[2]


def product_context(product: dict) -> str:
    fields = {
        key: product.get(key)
        for key in ("product_id", "canonical_product_id", "title", "brand", "category", "description", "material_tags", "ships_to", "skus")
    }
    return json.dumps(fields, ensure_ascii=False, sort_keys=True)


async def generate_and_judge(samples: list[dict], model: str, client: AsyncOpenAI) -> tuple[list[dict], list[dict]]:
    prepared, judgements = [], []
    for index, sample in enumerate(samples, 1):
        context_block = "\n".join(f"[{i + 1}] {text}" for i, text in enumerate(sample["retrieved_contexts"]))
        response = await client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": "只根据给定商品证据回答；证据不足时明确说明。不要编造价格、库存、材质或配送范围。"},
                {"role": "user", "content": f"问题：{sample['user_input']}\n\n商品证据：\n{context_block}"},
            ],
        )
        sample["response"] = response.choices[0].message.content or ""
        prepared.append(sample)
        for repetition in range(2):
            judged = await client.chat.completions.create(
                model=model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": (
                        "你是严格的电商RAG评测员。只输出JSON对象，字段为 grounded、relevant、complete、reason。"
                        "前三项必须是布尔值。grounded表示回答中的可核验事实均有检索证据；"
                        "relevant表示直接回答问题；complete表示在现有证据范围内覆盖主要诉求。证据不足时从严判定。"
                    )},
                    {"role": "user", "content": json.dumps({
                        "question": sample["user_input"], "contexts": sample["retrieved_contexts"],
                        "answer": sample["response"], "reference": sample["reference"],
                    }, ensure_ascii=False)},
                ],
            )
            raw = json.loads(judged.choices[0].message.content or "{}")
            if any(type(raw.get(key)) is not bool for key in ("grounded", "relevant", "complete")):
                raise ValueError("Judge 输出布尔合同不完整")
            judgements.append({"case_id": sample["case_id"], "repetition": repetition, **raw})
        print(f"answer+judge: {index}/{len(samples)}", flush=True)
    return prepared, judgements


def mean(values):
    usable = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    return sum(usable) / len(usable) if usable else None


def main(args) -> None:
    load_dotenv(ROOT / ".env")
    args.output.mkdir(parents=True, exist_ok=False)
    llm_base = os.environ["LLM_BASE_URL"].rstrip("/")
    llm_key = os.environ["LLM_API_KEY"]
    llm_model = os.getenv("EVAL_JUDGE_MODEL") or os.environ["LLM_MODEL"]
    embedding_base = os.getenv("EMBEDDING_BASE_URL", llm_base).rstrip("/")
    embedding_key = os.getenv("EMBEDDING_API_KEY", llm_key)
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")

    if args.reuse_prepared:
        reused = json.loads(args.reuse_prepared.read_text(encoding="utf-8"))
        prepared, judgements = reused["samples"], reused["judge"]["rows"]
    else:
        retrieval = json.loads(args.retrieval_report.read_text(encoding="utf-8"))
        catalog = [json.loads(line) for line in args.catalog.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_id = {row["product_id"]: row for row in catalog}
        by_canonical: dict[str, list[dict]] = {}
        for row in catalog:
            by_canonical.setdefault(row["canonical_product_id"], []).append(row)
        dense = retrieval["samples"]["dense"]
        selected = dense[::max(1, len(dense) // args.cases)][:args.cases]
        samples = []
        for row in selected:
            contexts = [product_context(by_id[pid]) for pid in row["ids"] if pid in by_id]
            references = [product_context(product) for canonical in row["gold"] for product in by_canonical.get(canonical, [])]
            samples.append({
                "case_id": row["id"], "user_input": row["query"], "retrieved_contexts": contexts,
                "reference": "\n".join(references),
            })
        async_client = AsyncOpenAI(api_key=llm_key, base_url=llm_base, timeout=120)
        prepared, judgements = asyncio.run(generate_and_judge(samples, llm_model, async_client))

    # RAGAS 依赖仅安装在临时隔离环境；这里使用官方 SingleTurnSample 数据结构与四项标准指标。
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy
    from ragas.run_config import RunConfig

    evaluator = LangchainLLMWrapper(ChatOpenAI(
        model=llm_model, api_key=llm_key, base_url=llm_base, temperature=0, timeout=120,
    ))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
        model=embedding_model, api_key=embedding_key, base_url=embedding_base,
        # DashScope 兼容端点要求 input 为字符串数组，不能接收本地切词后的 token 数组。
        check_embedding_ctx_length=False,
    ))
    metrics = [
        Faithfulness(llm=evaluator),
        # 当前 DeepSeek 兼容网关只接受 n=1；RAGAS 默认 strictness=3 会发 n=3。
        ResponseRelevancy(llm=evaluator, embeddings=embeddings, strictness=1),
        LLMContextPrecisionWithReference(llm=evaluator),
        LLMContextRecall(llm=evaluator),
    ]
    ragas_prepared = prepared[:args.ragas_cases]
    dataset = EvaluationDataset(samples=[SingleTurnSample(**{
        key: sample[key] for key in ("user_input", "retrieved_contexts", "response", "reference")
    }) for sample in ragas_prepared])
    result = evaluate(dataset=dataset, metrics=metrics, run_config=RunConfig(max_workers=1, timeout=180, max_retries=2), raise_exceptions=False)
    frame = result.to_pandas()
    score_columns = [name for name in frame.columns if name not in {"user_input", "retrieved_contexts", "response", "reference"}]
    score_rows = json.loads(frame.to_json(orient="records", force_ascii=False))
    judge_keys = ("grounded", "relevant", "complete")
    ragas_means = {column: mean(frame[column].tolist()) for column in score_columns}
    report = {
        "status": "completed" if all(value is not None for value in ragas_means.values()) else "incomplete",
        "scope": "18条合成商品查询执行双次Judge，其中5条执行RAGAS四指标；使用既有真实Dense召回证据；不含真实买家数据",
        "cases": {"judge": len(prepared), "ragas": len(ragas_prepared)},
        "ragas_version": "0.3.9",
        "models": {"answer_and_judge": llm_model, "embedding": embedding_model},
        "endpoint_hosts": {"llm": urlparse(llm_base).hostname, "embedding": urlparse(embedding_base).hostname},
        "judge": {
            "repetitions": 2,
            "scores": {key: sum(row[key] for row in judgements) / len(judgements) for key in judge_keys},
            "all_dimensions_pass_rate": sum(all(row[key] for key in judge_keys) for row in judgements) / len(judgements),
            "repeat_agreement": sum(
                all(a[key] == b[key] for key in judge_keys)
                for a, b in zip(judgements[::2], judgements[1::2])
            ) / len(prepared),
            "rows": judgements,
        },
        "ragas": {
            "columns": score_columns,
            "means": ragas_means,
            "rows": score_rows,
        },
        "samples": prepared,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitations": ["Judge 与被评答案使用同一模型，未做人类一致性校准", "RAGAS 输出含模型随机性，单次运行不等同生产质量", "上下文来自已完成的Dense检索报告，不重新执行召回"],
    }
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-report", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=ROOT / "data/catalog-v2.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=18)
    parser.add_argument("--ragas-cases", type=int, default=5)
    parser.add_argument("--reuse-prepared", type=Path)
    main(parser.parse_args())
