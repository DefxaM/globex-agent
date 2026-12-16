# -*- coding: utf-8 -*-
"""真并行 fork 验证脚本

用法（先启动服务）：
    uv run uvicorn app.presentation.server:app --port 8000
    uv run python scripts/verify_parallel.py

原理：同一个"三品类分头调研"意图跑两遍——
    并行版：prompt 已要求同一轮一次性发起多个 task_dispatch（2.0 会并发批执行）
    串行版：在 query 里显式要求"一个一个来，做完一个再做下一个"
对比 wall time，并从 WS 事件流的 agent.dispatch.started_at / tool.result.finished_at
判断多次派发的时间区间是否重叠（重叠即真并行）。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import mean
import time
import uuid
from datetime import datetime

import httpx
import websockets

BASE_URL = "http://127.0.0.1:8000"
WS_URL = "ws://127.0.0.1:8000/commerce/events"
BUYER_ID = os.getenv("GLOBEX_BUYER_ID", "buyer-001")
API_TOKEN = os.getenv("GLOBEX_API_TOKEN", "")
AUTH_HEADERS = {"Authorization": f"Bearer {API_TOKEN}"} if API_TOKEN else {}
WS_PROTOCOLS = ["globex-events", f"globex-auth.{API_TOKEN}"] if API_TOKEN else ["globex-events"]

PARALLEL_QUERY = (
    "我下个月去高原露营，请分头调研三类装备：露营照明、登山杖、速干毛巾。"
    "三件事彼此独立，请一次性并行派三个检索子代理去做，最后汇总推荐。"
)
SERIAL_QUERY = (
    "我下个月去高原露营，请调研三类装备：露营照明、登山杖、速干毛巾。"
    "请严格一个一个来：先把露营照明彻底做完，再做登山杖，最后做速干毛巾，"
    "每次只派一个检索子代理，不要同时派多个。"
)


async def collect_events(session_id: str, stop: asyncio.Event) -> list[dict]:
    events: list[dict] = []
    async with websockets.connect(WS_URL, subprotocols=WS_PROTOCOLS) as ws:
        await ws.send(json.dumps({"shopping_session_id": session_id, "buyer_id": BUYER_ID}))
        while not stop.is_set():
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1)
            except asyncio.TimeoutError:
                continue
            events.append(json.loads(raw))
    return events


def _dispatch_intervals(events: list[dict]) -> list[tuple[str, str, str]]:
    """从事件流提取 (agent, started_at, finished_at) 三元组。"""
    intervals = []
    for event in events:
        if event["type"] == "tool.result" and event["payload"].get("tool") == "task_dispatch":
            payload = event["payload"]
            if all(payload.get(field) for field in ("agent", "started_at", "finished_at")):
                intervals.append((payload["agent"], payload["started_at"], payload["finished_at"]))
    return intervals


def _count_overlaps(intervals: list[tuple[str, str, str]]) -> int:
    parsed = [
        (datetime.fromisoformat(start), datetime.fromisoformat(end))
        for _, start, end in intervals
    ]
    overlaps = 0
    for i in range(len(parsed)):
        for j in range(i + 1, len(parsed)):
            start_i, end_i = parsed[i]
            start_j, end_j = parsed[j]
            if start_i < end_j and start_j < end_i:
                overlaps += 1
    return overlaps


def parallel_verdict(result: dict) -> bool:
    """至少两次派发且区间有重叠，才能证明单条意图内发生了真并行。"""
    return result.get("dispatch_count", 0) >= 2 and result.get("overlaps", 0) > 0


async def run_round(label: str, query: str) -> dict:
    session_id = f"parallel-{label}-{uuid.uuid4().hex[:6]}"
    stop = asyncio.Event()
    listener = asyncio.create_task(collect_events(session_id, stop))
    await asyncio.sleep(0.5)

    started = time.monotonic()
    async with httpx.AsyncClient(timeout=900, headers=AUTH_HEADERS) as client:
        response = await client.post(
            f"{BASE_URL}/commerce/intents",
            json={
                "shopping_session_id": session_id,
                "buyer_id": BUYER_ID,
                "locale": "zh-CN",
                "currency": "CNY",
                "raw_query": query,
            },
        )
        response.raise_for_status()
    wall_seconds = time.monotonic() - started

    await asyncio.sleep(1)
    stop.set()
    events = await listener

    intervals = _dispatch_intervals(events)
    return {
        "label": label,
        "wall_seconds": round(wall_seconds, 1),
        "dispatch_count": len(intervals),
        "overlaps": _count_overlaps(intervals),
        "intervals": intervals,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="真并行 fork 验证")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions 必须为正整数")

    pairs = []
    for repetition in range(args.repetitions):
        print(f"== 第 {repetition + 1} 轮并行版（prompt 引导同轮多派） ...", flush=True)
        parallel = await run_round(f"parallel-{repetition}", PARALLEL_QUERY)
        print(f"   wall={parallel['wall_seconds']}s dispatch={parallel['dispatch_count']} overlaps={parallel['overlaps']}")

        print(f"== 第 {repetition + 1} 轮串行版（显式要求逐个来） ...", flush=True)
        serial = await run_round(f"serial-{repetition}", SERIAL_QUERY)
        print(f"   wall={serial['wall_seconds']}s dispatch={serial['dispatch_count']} overlaps={serial['overlaps']}")
        pairs.append({"repetition": repetition, "parallel": parallel, "serial": serial})

    print("\n===== 结论 =====")
    for pair in pairs:
        for result in (pair["parallel"], pair["serial"]):
            print(f"[{result['label']}] wall={result['wall_seconds']}s "
                  f"派发 {result['dispatch_count']} 次，时间区间重叠 {result['overlaps']} 对")
            for agent, start, end in result["intervals"]:
                print(f"   - {agent}: {start} → {end}")
    valid = [pair for pair in pairs if parallel_verdict(pair["parallel"])]
    speedups = [pair["serial"]["wall_seconds"] / pair["parallel"]["wall_seconds"]
                for pair in valid if pair["parallel"]["wall_seconds"]]
    report = {
        "scope": "合成只读三品类调研；并行与串行按轮配对；不代表生产流量",
        "repetitions": args.repetitions,
        "parallel_overlap_success_rate": len(valid) / len(pairs),
        "mean_speedup_on_valid_pairs": mean(speedups) if speedups else None,
        "pairs": pairs,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if len(valid) == len(pairs):
        print(f"\n并行生效：{len(valid)}/{len(pairs)} 轮存在时间重叠，平均加速 {mean(speedups):.2f}x")
    else:
        print(f"\n并行未稳定生效：{len(valid)}/{len(pairs)} 轮存在时间重叠")
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
