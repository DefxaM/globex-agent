# -*- coding: utf-8 -*-
"""category_knowledge

品类洞察 RAG 知识库：复用 AgentScope 2.0 的 KnowledgeBase + QdrantStore + OpenAIEmbeddingModel。

与商品向量索引分开两套 collection：
    globex_products     商品卡向量（模块一：二阶段召回）
    globex_category_kb  品类洞察知识（本模块：RAG 问答）

建库流程支持两种可回滚策略：
    legacy      TextParser → 512/50 长度切分；
    structured  Markdown 标题结构切分 → 每块补标题路径/品类/用途/地域 → 长度兜底。

两种策略使用不同 collection，切换配置即可回滚，不覆盖旧索引。
"""
from __future__ import annotations

import json
import hashlib
import logging
import re
from datetime import date
from pathlib import Path
from typing import Optional

from agentscope.credential import OpenAICredential
from agentscope.embedding import OpenAIEmbeddingModel
from agentscope.message import TextBlock
from agentscope.rag import (
    ApproxTokenChunker,
    Chunk,
    ChunkerBase,
    KnowledgeBase,
    ParserBase,
    QdrantStore,
    Section,
    TextParser,
)

from app.infrastructure.settings import PROJECT_ROOT, Settings

logger = logging.getLogger(__name__)

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"

_KB_DESCRIPTION = (
    "Globex 跨境电商品类洞察知识库：各品类的热卖款型、关键属性判断口径、"
    "价格区间参考、避坑点，以及跨境到手价/免税额度/合规通则。"
)

# 以 Qdrant cosine similarity 为口径；低于此值的“最近邻”只是被迫返回的噪声，
# 必须显式拒答，不能包装成知识库事实。阈值由正式不可回答集校准并以回归测试固定。
MIN_ANSWERABLE_KNOWLEDGE_SCORE = 0.20

LEGACY_CHUNKING_MODE = "legacy"
STRUCTURED_CHUNKING_MODE = "structured"
SUPPORTED_CHUNKING_MODES = {LEGACY_CHUNKING_MODE, STRUCTURED_CHUNKING_MODE}

_REGION_ALIASES: dict[str, tuple[str, ...]] = {
    "US": ("美国", "美國", "美利坚", "美利堅", "united states", "u.s.", "usa", "us"),
    "EU": ("欧盟", "歐盟", "欧洲联盟", "歐洲聯盟", "european union", "eu"),
    "JP": ("日本", "japan", "jp"),
    "SG": ("新加坡", "singapore", "sg"),
    "CN": ("中国", "中國", "china", "cn"),
}

_SECTION_TOPIC_RULES: tuple[tuple[str, str], ...] = (
    (r"政策|法规|法規|合规|合規|关税|關稅|税费|稅費|免税|清关|清關|禁运|禁運", "policy"),
    (r"价格|價格|预算|預算|成本|到手价|到手價", "pricing"),
    (r"避坑|风险|風險|注意事项|注意事項", "risk"),
    (r"参数|參數|选购|選購|判断|判斷|规格|規格", "selection"),
    (r"概览|概覽|适用范围|適用範圍", "overview"),
)


def extract_regions(text: str) -> list[str]:
    """把中英文国家/地区别名归一成稳定代码，供入库元数据和查询过滤共用。"""
    normalized = text.casefold()
    regions: list[str] = []
    for code, aliases in _REGION_ALIASES.items():
        for alias in aliases:
            token = alias.casefold()
            if re.fullmatch(r"[a-z]{2,3}", token):
                matched = re.search(rf"(?<![a-z]){re.escape(token)}(?![a-z])", normalized)
            else:
                matched = token in normalized
            if matched:
                regions.append(code)
                break
    return regions


def normalize_region_query(question: str) -> tuple[str, list[str]]:
    """为短查询补充规范地域词；保留原问题，避免改写丢失用户语义。"""
    regions = extract_regions(question)
    if not regions:
        return question, []
    expansions = {
        "US": "US United States 美国",
        "EU": "EU European Union 欧盟",
        "JP": "JP Japan 日本",
        "SG": "SG Singapore 新加坡",
        "CN": "CN China 中国",
    }
    suffix = " ".join(expansions[region] for region in regions)
    return f"{question}\n[规范地域] {suffix}", regions


def _section_topic(heading_path: str, document_topic: str) -> str:
    for pattern, topic in _SECTION_TOPIC_RULES:
        if re.search(pattern, heading_path, flags=re.IGNORECASE):
            return topic
    return document_topic or "unknown"


def _category_from_document_id(document_id: str) -> str:
    category = re.sub(r"^eval-", "", document_id)
    category = re.sub(
        r"-(?:概览|概覽|参数判断|參數判斷|价格与预算|價格與預算|避坑与合规|避坑與合規)$",
        "",
        category,
    )
    return "general" if category == "cross-border-guide" else category


class MarkdownHeadingParser(ParserBase):
    """按 Markdown 标题层级生成 Section，并保留完整标题路径。"""

    supported_media_types = ["text/markdown"]

    async def parse(self, file: bytes | str, filename: str) -> list[Section]:
        if isinstance(file, bytes):
            text = file.decode("utf-8")
        else:
            try:
                is_file = "\n" not in file and Path(file).is_file()
            except OSError:
                is_file = False
            text = Path(file).read_text(encoding="utf-8") if is_file else file

        source_metadata = getattr(self, "document_metadata", {})
        document_id = str(source_metadata.get("document_id") or Path(filename).stem)
        document_topic = str(source_metadata.get("topic") or "unknown")
        document_region = str(source_metadata.get("region") or "GLOBAL").upper()
        category = str(source_metadata.get("category") or _category_from_document_id(document_id))

        heading_stack: list[str] = []
        current_lines: list[str] = []
        current_path: list[str] = []
        current_level = 0
        sections: list[Section] = []

        def flush() -> None:
            nonlocal current_lines
            body = "\n".join(current_lines).strip()
            if not body:
                current_lines = []
                return
            heading_path = " > ".join(current_path) if current_path else document_id
            regions = extract_regions(f"{heading_path}\n{body}")
            region = regions[0] if len(regions) == 1 else ("MULTI" if regions else document_region)
            sections.append(
                Section(
                    content=TextBlock(text=body),
                    source=filename,
                    metadata={
                        "heading_path": heading_path,
                        "section_title": current_path[-1] if current_path else document_id,
                        "heading_level": current_level,
                        "category": category,
                        "document_type": document_topic,
                        "topic": _section_topic(heading_path, document_topic),
                        "region": region,
                        "regions": regions or ([document_region] if document_region != "GLOBAL" else ["GLOBAL"]),
                        "chunking_mode": STRUCTURED_CHUNKING_MODE,
                    },
                ),
            )
            current_lines = []

        for line in text.splitlines():
            match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
            if not match:
                current_lines.append(line)
                continue
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack[:] = heading_stack[: level - 1]
            heading_stack.append(title)
            current_path = list(heading_stack)
            current_level = level
            current_lines = []
        flush()

        if not sections:
            sections.append(
                Section(
                    content=TextBlock(text=text),
                    source=filename,
                    metadata={
                        "heading_path": document_id,
                        "section_title": document_id,
                        "heading_level": 0,
                        "category": category,
                        "document_type": document_topic,
                        "topic": document_topic,
                        "region": document_region,
                        "regions": [document_region],
                        "chunking_mode": STRUCTURED_CHUNKING_MODE,
                    },
                ),
            )
        return sections


class MarkdownStructureChunker(ChunkerBase):
    """对每个语义 Section 做长度兜底，并给每个子块重复补充结构上下文。"""

    chunker_type = "globex_markdown_structure"

    class Parameters(ChunkerBase.Parameters):
        chunk_size: int = 384
        overlap: int = 50

    def __init__(self, chunk_size: int = 384, overlap: int = 50) -> None:
        if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
            raise ValueError("结构化分块要求 chunk_size > overlap >= 0")
        super().__init__(self.Parameters(chunk_size=chunk_size, overlap=overlap))

    @staticmethod
    def _prefix(metadata: dict) -> str:
        regions = ",".join(metadata.get("regions") or [metadata.get("region", "GLOBAL")])
        return (
            f"[知识路径] {metadata.get('heading_path', '')}\n"
            f"[品类] {metadata.get('category', 'unknown')}\n"
            f"[用途] {metadata.get('topic', 'unknown')}\n"
            f"[地区] {regions}\n"
        )

    async def chunk(self, sections: list[Section]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in sections:
            prefix = self._prefix(section.metadata)
            prefix_tokens = max(1, len(prefix.encode("utf-8")) // 4)
            body_size = max(64, self.parameters.chunk_size - prefix_tokens)
            body_overlap = min(self.parameters.overlap, body_size - 1)
            fallback = ApproxTokenChunker(chunk_size=body_size, overlap=body_overlap)
            body_chunks = await fallback.chunk([section])
            for body_chunk in body_chunks:
                chunks.append(
                    Chunk(
                        content=TextBlock(text=f"{prefix}\n{body_chunk.content.text}"),
                        source=body_chunk.source,
                        chunk_index=0,
                        total_chunks=0,
                        metadata=dict(body_chunk.metadata),
                    ),
                )
        for index, chunk in enumerate(chunks):
            chunk.chunk_index = index
            chunk.total_chunks = len(chunks)
        return chunks


def has_answerable_knowledge(results, min_score: float = MIN_ANSWERABLE_KNOWLEDGE_SCORE) -> bool:
    """判断检索结果是否达到可回答的最低相关性，缺少 score 一律拒答。"""
    scores: list[float] = []
    for item in results:
        try:
            scores.append(float(getattr(item, "score")))
        except (TypeError, ValueError, AttributeError):
            continue
    return bool(scores) and max(scores) >= min_score


def policy_fact_status(metadata: dict, today: date | None = None) -> str:
    """判定政策知识能否被当作确定事实引用。

    非政策类只是选购参考，不套用法规口径。政策类必须来自权威快照、已生效且未过期；
    合成评测资料会明确返回不可作确定事实，避免模型把演示文档包装成法规结论。
    """
    if metadata.get("topic") != "policy":
        return "not_policy"
    if not metadata.get("source_reference"):
        return "missing_source"
    if metadata.get("source_type") != "official_snapshot":
        return "non_authoritative_source"
    today = today or date.today()
    try:
        effective_from = date.fromisoformat(str(metadata.get("effective_from", "")))
        effective_to = date.fromisoformat(str(metadata.get("effective_to", "")))
    except ValueError:
        return "invalid_effective_date"
    if today < effective_from:
        return "not_effective"
    if today > effective_to:
        return "expired"
    return "fact_eligible"


def load_knowledge_metadata(knowledge_dir: Path = KNOWLEDGE_DIR) -> dict[str, dict]:
    """读取 manifest，把来源/时效元数据随 chunk 一起入库。

    ``source`` 保留文件名以兼容既有召回评测；实际来源放在 ``source_reference``，
    防止“评测标注单位”与“引用来源”混为一谈。
    """
    manifest = knowledge_dir / "manifest.jsonl"
    if not manifest.exists():
        # 临时知识库（单测/本地实验）仍应可启动；正式知识库是否缺 manifest
        # 由 scripts/eval/knowledge_quality.py 的数据门禁负责阻断。
        return {
            path.stem: {
                "source": path.name,
                "source_reference": "未登记的临时知识文档",
                "source_type": "unversioned_fixture",
                "published_at": "1970-01-01",
                "effective_from": "1970-01-01",
                "effective_to": "1970-01-01",
                "region": "GLOBAL",
                "version": "unversioned",
                "topic": "unknown",
            }
            for path in knowledge_dir.glob("*.md") if path.name != "README.md"
        }
    metadata: dict[str, dict] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        metadata[entry["document_id"]] = {
            "source": entry["filename"],
            "source_reference": entry["source"],
            "source_type": entry["source_type"],
            "published_at": entry["published_at"],
            "effective_from": entry["effective_from"],
            "effective_to": entry["effective_to"],
            "region": entry["region"],
            "version": entry["version"],
            "topic": entry["topic"],
        }
    return metadata


def _lexical_terms(text: str) -> set[str]:
    """生成适合中文短查询的确定性词项；仅用于向量服务故障时降级。"""
    normalized = text.lower()
    if "多少钱" in normalized or "合理" in normalized:
        normalized += " 价格 预算 区间"
    if "怎么挑" in normalized or "怎么选" in normalized:
        normalized += " 选购 判断 避坑"
    if "自重" in normalized:
        normalized += " 重量 轻量"
    terms = set(re.findall(r"[a-z0-9_]+", normalized))
    for sequence in re.findall(r"[\u4e00-\u9fff]+", normalized):
        if len(sequence) == 1:
            terms.add(sequence)
        else:
            terms.update(sequence[index:index + 2] for index in range(len(sequence) - 1))
    return terms


def keyword_fallback_insights(
    question: str,
    knowledge_dir: Path = KNOWLEDGE_DIR,
    top_k: int = 3,
) -> list[dict]:
    """从版本化 Markdown 中按段落检索，作为 embedding 异常时的可追溯降级。"""
    query_terms = _lexical_terms(question)
    metadata_by_id = load_knowledge_metadata(knowledge_dir)
    candidates: list[tuple[int, str, int, str, dict]] = []
    for path in sorted(knowledge_dir.glob("*.md")):
        if path.name == "README.md":
            continue
        text = path.read_text(encoding="utf-8")
        title_match = re.search(r"^#\s+.+$", text, flags=re.MULTILINE)
        title = title_match.group(0) if title_match else f"# {path.stem}"
        sections = [section.strip() for section in re.split(r"(?=^##\s+)", text, flags=re.MULTILINE) if section.strip()]
        for index, section in enumerate(sections):
            content = section if section.startswith(title) else f"{title}\n\n{section}"
            overlap = query_terms & _lexical_terms(content)
            if not overlap:
                continue
            candidates.append((len(overlap), path.stem, index, content, metadata_by_id.get(path.stem, {})))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    insights: list[dict] = []
    for score, document_id, _, content, metadata in candidates[:max(1, top_k)]:
        insights.append({
            "content": content,
            "source": metadata.get("source", f"{document_id}.md"),
            "score": round(score / max(len(query_terms), 1), 4),
            "metadata": {
                key: metadata[key]
                for key in ("source_reference", "source_type", "published_at", "effective_from", "effective_to", "region", "version", "topic")
                if key in metadata
            },
        })
    return insights


def build_category_knowledge_base(settings: Settings) -> KnowledgeBase:
    """构建品类知识库对象（不建库，建库见 bootstrap_category_knowledge）。"""
    credential = OpenAICredential(
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
    )
    embedding_model = OpenAIEmbeddingModel(
        credential=credential,
        model=settings.embedding_model,
        dimensions=settings.embedding_dim,
        pass_dimensions=False,  # 兼容不接受 dimensions 入参的网关，维度仅用于建 collection
    )
    if settings.qdrant_url:
        vector_store = QdrantStore(url=settings.qdrant_url)
    else:
        local_path = settings.data_dir / "qdrant_kb"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        vector_store = QdrantStore(path=str(local_path))
    chunking_mode = settings.category_kb_chunking_mode
    collection = (
        settings.category_kb_structured_collection
        if chunking_mode == STRUCTURED_CHUNKING_MODE
        else settings.category_kb_collection
    )
    knowledge_base = KnowledgeBase(
        name="category_insight",
        description=_KB_DESCRIPTION,
        embedding_model=embedding_model,
        vector_store=vector_store,
        collection=collection,
    )
    # KnowledgeBase 没有业务配置字段；附加运行标记供 bootstrap/retrieval 选择策略。
    knowledge_base._globex_chunking_mode = chunking_mode
    knowledge_base._globex_chunk_size = settings.category_kb_chunk_size
    knowledge_base._globex_chunk_overlap = settings.category_kb_chunk_overlap
    logger.info("品类知识库配置：mode=%s collection=%s", chunking_mode, collection)
    return knowledge_base


async def bootstrap_category_knowledge(
    knowledge_base: KnowledgeBase,
    knowledge_dir: Optional[Path] = None,
    *,
    chunking_mode: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> int:
    """把 knowledge/*.md 灌入知识库（幂等），返回入库文档数；失败仅告警返回 0。"""
    directory = knowledge_dir or KNOWLEDGE_DIR
    try:
        mode = chunking_mode or getattr(knowledge_base, "_globex_chunking_mode", LEGACY_CHUNKING_MODE)
        if mode not in SUPPORTED_CHUNKING_MODES:
            raise ValueError(f"不支持的知识分块模式：{mode}")
        size = chunk_size or getattr(knowledge_base, "_globex_chunk_size", 384)
        overlap = chunk_overlap if chunk_overlap is not None else getattr(knowledge_base, "_globex_chunk_overlap", 50)
        metadata_by_id = load_knowledge_metadata(directory)
        await knowledge_base.ensure_collection()
        existing = {doc.document_id: doc for doc in await knowledge_base.list_documents()}
        local_ids = {path.stem for path in directory.glob("*.md") if path.name != "README.md"}
        # 此 collection 专用于该知识目录；目录缺失时拒绝执行删除，避免路径配置错误清库。
        if not directory.is_dir():
            raise ValueError("知识目录不存在，拒绝同步")
        expected_manager = "globex_markdown_sync_v2" if mode == STRUCTURED_CHUNKING_MODE else "globex_markdown_sync_v1"
        for document_id, doc in existing.items():
            if document_id not in local_ids and doc.metadata.get("managed_by") == expected_manager:
                await knowledge_base.delete_document(document_id)
        parser: ParserBase
        chunker: ChunkerBase
        if mode == STRUCTURED_CHUNKING_MODE:
            parser = MarkdownHeadingParser()
            chunker = MarkdownStructureChunker(chunk_size=size, overlap=overlap)
        else:
            parser = TextParser()
            chunker = ApproxTokenChunker(chunk_size=512, overlap=50)
        inserted = 0
        for md_file in sorted(directory.glob("*.md")):
            if md_file.name == "README.md":
                continue
            document_id = md_file.stem
            metadata = metadata_by_id[document_id]
            content = md_file.read_text(encoding="utf-8")
            title_match = re.search(r"^#\s+(.+)$", content, flags=re.MULTILINE)
            document_title = title_match.group(1).strip() if title_match else document_id
            metadata = {**metadata, "document_title": document_title}
            if mode == STRUCTURED_CHUNKING_MODE:
                metadata.update(
                    {
                        "document_id": document_id,
                        "category": _category_from_document_id(document_id),
                        "chunking_mode": mode,
                    },
                )
            # legacy 保持历史哈希字节完全不变，部署新代码不会重建或覆盖旧索引。
            strategy_fingerprint = (
                "chunker:512:50:v2"
                if mode == LEGACY_CHUNKING_MODE
                else f"chunker:{size}:{overlap}:structured-v1"
            )
            content_hash = hashlib.sha256(
                md_file.read_bytes()
                + b"\0"
                + json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode()
                + b"\0"
                + strategy_fingerprint.encode()
            ).hexdigest()
            previous = existing.get(document_id)
            if previous is not None and previous.metadata.get("content_sha256") == content_hash:
                continue
            if isinstance(parser, MarkdownHeadingParser):
                parser.document_metadata = metadata
            sections = await parser.parse(str(md_file), filename=md_file.name)
            chunks = await chunker.chunk(sections)
            # SDK 不支持原子换版。先删旧文档再插新版本；失败时允许暂时缺失，不能继续引用过期知识。
            if previous is not None:
                await knowledge_base.delete_document(document_id)
            for chunk in chunks:
                chunk.metadata.update({"content_sha256": content_hash, "managed_by": expected_manager})
            await knowledge_base.insert_document(
                chunks=chunks,
                document_id=document_id,
                document_metadata={**metadata, "content_sha256": content_hash, "managed_by": expected_manager},
            )
            inserted += 1
        logger.info(
            "品类知识库就绪：mode=%s，写入或更新 %d 篇，累计 %d 篇",
            mode,
            inserted,
            len(await knowledge_base.list_documents()),
        )
        return inserted
    except Exception as err:  # noqa: BLE001 —— 知识库不可用不阻塞启动
        logger.warning("品类知识库建库失败，category_insight 将不可用：%s", err)
        return 0
