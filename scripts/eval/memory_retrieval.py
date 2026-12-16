"""长期偏好召回评测：时间近邻基线 vs 真实 Embedding 语义 Top-K。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import time
from urllib.parse import urlparse

from app.application.memory.preference_selector import PreferenceSelector
from app.domain.buyer.preference import BuyerPreference
from app.infrastructure.embedding.openai_embedding_client import OpenAIEmbeddingClient
from app.infrastructure.settings import load_settings


ROOT = Path(__file__).resolve().parents[2]

# 留出问题只用主题定义生成；不依赖线上会话，也不包含买家原文。
TOPICS = [
    ("coffee", "喜欢陶瓷咖啡杯", ["推荐一个喝拿铁的陶瓷杯", "想买咖啡器具，杯子要陶瓷的", "办公室喝咖啡用什么杯子"]),
    ("camp", "偏爱轻量化露营帐篷", ["周末徒步露营想要轻便帐篷", "背包露营装备怎么选", "推荐便携的户外住宿装备"]),
    ("running", "跑步鞋偏爱缓震款", ["想买双保护膝盖的慢跑鞋", "日常跑五公里选什么鞋", "推荐脚感柔和的跑鞋"]),
    ("shirt", "上衣喜欢蓝色亚麻材质", ["夏天通勤上衣怎么选", "想看透气的蓝色衬衫", "推荐天然面料的蓝色上装"]),
    ("luggage", "旅行箱喜欢静音万向轮", ["出差箱子轮子不要太吵", "机场拖行顺滑的行李箱", "推荐带静音轮的旅行箱"]),
    ("headphone", "耳机偏爱开放式佩戴", ["不堵耳道的耳机有什么", "办公听歌想要开放佩戴", "推荐能听见环境声的耳机"]),
    ("tea", "喝茶偏爱无糖乌龙茶", ["想囤一些不甜的茶饮", "推荐清爽无糖的乌龙", "下午喝什么茶不摄入糖"]),
    ("skincare", "护肤品偏爱无香精配方", ["敏感肌面霜不想要香味", "推荐配方温和的护肤品", "想买不含香精的乳液"]),
    ("keyboard", "键盘喜欢静音线性轴", ["办公室机械键盘怕打扰同事", "想要按键顺滑声音小", "推荐安静的线性手感键盘"]),
    ("camera", "相机偏爱轻便微单", ["旅行拍照不想背重设备", "新手买小巧可换镜头相机", "推荐轻便的无反相机"]),
    ("bedding", "床品偏爱纯棉材质", ["睡觉容易出汗选什么床单", "推荐透气的天然材质四件套", "想换一套纯棉床品"]),
    ("book", "阅读偏爱科幻小说", ["假期想看想象力丰富的小说", "推荐一本太空题材读物", "最近有什么科幻书可读"]),
    ("cookware", "锅具偏爱铸铁煎锅", ["在家煎牛排用什么锅", "想买蓄热好的平底锅", "推荐耐用的铸铁锅具"]),
    ("watch", "手表偏爱简约机械表", ["通勤戴的表不要太花哨", "推荐经典机械腕表", "想买设计克制的机械表"]),
    ("chair", "办公椅重视腰部支撑", ["久坐腰酸该换什么椅子", "推荐有人体工学支撑的座椅", "居家办公椅要护腰"]),
    ("speaker", "音箱偏爱自然人声", ["主要听播客和民谣买什么音箱", "想要人声耐听的桌面音响", "推荐声音自然的小音箱"]),
    ("pet", "猫粮偏爱高蛋白配方", ["给成年猫选主粮看重蛋白质", "推荐肉含量高的猫粮", "猫咪日常口粮怎么挑"]),
    ("cycling", "骑行服偏爱高可视反光设计", ["夜间骑车穿什么更安全", "推荐带反光元素的骑行上衣", "晚上通勤骑行想提高可见度"]),
]
DISLIKES = ["不要塑料材质", "不接受含花生食品", "拒绝动物皮草", "不买高糖饮料", "避免强烈香精"]


class CachedEmbedder:
    """只缓存本次评测的合成语句，避免 54 次重复发送同一偏好。"""

    def __init__(self, inner):
        self.inner = inner
        self.cache: dict[str, list[float]] = {}
        self.requested_texts = 0

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_batch([text]))[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(text for text in texts if text not in self.cache))
        if missing:
            vectors = await self.inner.embed_batch(missing)
            self.requested_texts += len(missing)
            self.cache.update(zip(missing, vectors))
        return [self.cache[text] for text in texts]


def percentile(values: list[float], ratio: float = 0.95) -> float | None:
    return sorted(values)[max(0, math.ceil(len(values) * ratio) - 1)] if values else None


async def run(output: Path, top_k: int) -> None:
    output.mkdir(parents=True, exist_ok=False)
    settings = load_settings()
    preferences = [
        BuyerPreference("synthetic-buyer", "like", statement, created_at=f"2026-01-{i + 1:02d}T00:00:00+00:00", memory_id=topic)
        for i, (topic, statement, _) in enumerate(TOPICS)
    ] + [
        BuyerPreference("synthetic-buyer", "dislike", statement, created_at=f"2026-02-{i + 1:02d}T00:00:00+00:00", memory_id=f"deny-{i}")
        for i, statement in enumerate(DISLIKES)
    ]
    cached = CachedEmbedder(OpenAIEmbeddingClient(settings, timeout_seconds=30))
    variants = {
        "latest_first": PreferenceSelector(),
        "semantic": PreferenceSelector(cached, relevance_enabled=True),
    }
    samples = {name: [] for name in variants}
    cases = [
        {"id": f"{topic}-{variant}", "query": query, "gold": topic}
        for topic, _, queries in TOPICS
        for variant, query in enumerate(queries, 1)
    ]
    for case in cases:
        for name, selector in variants.items():
            started = time.monotonic()
            selected = await selector.select(preferences, case["query"], top_k)
            elapsed = (time.monotonic() - started) * 1000
            likes = [p.memory_id for p in selected if p.kind == "like"]
            rank = next((i + 1 for i, memory_id in enumerate(likes) if memory_id == case["gold"]), None)
            samples[name].append({
                **case,
                "selected_like_ids": likes,
                "dislike_count": sum(p.kind == "dislike" for p in selected),
                "hit": rank is not None,
                "reciprocal_rank": 1 / rank if rank else 0,
                "elapsed_ms": elapsed,
            })
        print(f"memory: {len(samples['semantic'])}/{len(cases)}", flush=True)
    summary = {}
    for name, rows in samples.items():
        summary[name] = {
            f"recall_at_{top_k}": sum(row["hit"] for row in rows) / len(rows),
            "mrr": sum(row["reciprocal_rank"] for row in rows) / len(rows),
            "dislike_retention": sum(row["dislike_count"] == len(DISLIKES) for row in rows) / len(rows),
            "p95_ms": percentile([row["elapsed_ms"] for row in rows]),
        }
    source = Path(__file__)
    report = {
        "status": "completed",
        "scope": "54 条合成留出查询；18 条正向偏好与 5 条负向硬约束；不连接真实买家数据",
        "cases": len(cases),
        "top_k": top_k,
        "models": {"embedding": settings.embedding_model},
        "endpoint_host": urlparse(settings.embedding_base_url).hostname,
        "embedding_texts_sent": cached.requested_texts,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "summary": summary,
        "delta": {
            f"recall_at_{top_k}": summary["semantic"][f"recall_at_{top_k}"] - summary["latest_first"][f"recall_at_{top_k}"],
            "mrr": summary["semantic"]["mrr"] - summary["latest_first"]["mrr"],
        },
        "samples": samples,
        "limitations": ["主题级人工金标，不代表生产偏好分布", "Embedding 调用包含网络延迟，基线为纯本地时间近邻"],
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    asyncio.run(run(args.output, args.top_k))
