from __future__ import annotations

import hashlib
import json

import pytest

from app.infrastructure.rag.category_knowledge import (
    MarkdownHeadingParser,
    MarkdownStructureChunker,
    bootstrap_category_knowledge,
    extract_regions,
    load_knowledge_metadata,
    normalize_region_query,
)
from app.infrastructure.settings import load_settings
from app.infrastructure.rag.knowledge_retrieval import structured_scope_filters


def _run_pure_coroutine(coroutine):
    """这些 parser/chunker 协程没有 I/O，可无事件循环执行，避免 Windows socketpair 干扰。"""
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("纯切分协程不应挂起等待 I/O")


def test_markdown_structure_keeps_heading_path_and_region_on_every_chunk():
    parser = MarkdownHeadingParser()
    parser.document_metadata = {
        "document_id": "travel-gear",
        "topic": "category",
        "region": "GLOBAL",
        "category": "travel-gear",
    }
    markdown = (
        "# 旅行装备\n\n"
        "## 跨境政策\n\n"
        "### 美国\n\n"
        + "美国背包需要核对材质、标签和目的地规则。" * 120
    )
    sections = _run_pure_coroutine(parser.parse(markdown.encode("utf-8"), filename="travel-gear.md"))
    us_section = next(section for section in sections if section.metadata["section_title"] == "美国")

    assert us_section.metadata["heading_path"] == "旅行装备 > 跨境政策 > 美国"
    assert us_section.metadata["category"] == "travel-gear"
    assert us_section.metadata["topic"] == "policy"
    assert us_section.metadata["region"] == "US"

    chunks = _run_pure_coroutine(MarkdownStructureChunker(chunk_size=192, overlap=32).chunk([us_section]))
    assert len(chunks) > 1
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.total_chunks == len(chunks) for chunk in chunks)
    assert all("[知识路径] 旅行装备 > 跨境政策 > 美国" in chunk.content.text for chunk in chunks)
    assert all("[地区] US" in chunk.content.text for chunk in chunks)
    assert all(chunk.metadata["regions"] == ["US"] for chunk in chunks)


def test_region_aliases_are_normalized_without_losing_original_query():
    assert extract_regions("该类商品在美国和日本有什么政策") == ["US", "JP"]
    normalized, regions = normalize_region_query("该类商品在美国有什么政策")
    assert normalized.startswith("该类商品在美国有什么政策")
    assert "US United States 美国" in normalized
    assert regions == ["US"]
    assert structured_scope_filters("该类商品在美国有什么政策", regions) == [
        {"regions": "US", "topic": "policy"},
    ]


def test_chunking_configuration_is_reversible_and_collections_are_isolated(monkeypatch):
    monkeypatch.setenv("CATEGORY_KB_CHUNKING_MODE", "structured")
    monkeypatch.setenv("CATEGORY_KB_COLLECTION", "kb_legacy")
    monkeypatch.setenv("CATEGORY_KB_STRUCTURED_COLLECTION", "kb_structured")
    settings = load_settings(require_llm_key=False)
    assert settings.category_kb_chunking_mode == "structured"
    assert settings.category_kb_collection == "kb_legacy"
    assert settings.category_kb_structured_collection == "kb_structured"

    monkeypatch.setenv("CATEGORY_KB_CHUNKING_MODE", "legacy")
    assert load_settings(require_llm_key=False).category_kb_chunking_mode == "legacy"


def test_rollback_guard_rejects_reusing_the_legacy_collection(monkeypatch):
    monkeypatch.setenv("CATEGORY_KB_COLLECTION", "same_collection")
    monkeypatch.setenv("CATEGORY_KB_STRUCTURED_COLLECTION", "same_collection")
    with pytest.raises(ValueError, match="不同 collection"):
        load_settings(require_llm_key=False)


class _PureKnowledgeBase:
    def __init__(self):
        self.documents = {}
        self.insertions = []

    async def ensure_collection(self):
        return None

    async def list_documents(self):
        return list(self.documents.values())

    async def delete_document(self, document_id):
        self.documents.pop(document_id, None)

    async def insert_document(self, chunks, document_id, document_metadata):
        self.insertions.append((chunks, document_id, document_metadata))
        self.documents[document_id] = type("Document", (), {"document_id": document_id, "metadata": document_metadata})()
        return document_id


def test_legacy_bootstrap_keeps_historical_hash_and_metadata_for_rollback(tmp_path):
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    path = knowledge_dir / "guide.md"
    path.write_text("# 通则\n\n旧版知识正文。", encoding="utf-8")
    kb = _PureKnowledgeBase()

    inserted = _run_pure_coroutine(
        bootstrap_category_knowledge(kb, knowledge_dir, chunking_mode="legacy"),
    )
    assert inserted == 1
    chunks, document_id, document_metadata = kb.insertions[0]
    historical_metadata = {
        **load_knowledge_metadata(knowledge_dir)["guide"],
        "document_title": "通则",
    }
    expected_hash = hashlib.sha256(
        path.read_bytes()
        + b"\0"
        + json.dumps(historical_metadata, sort_keys=True, ensure_ascii=False).encode()
        + b"\0chunker:512:50:v2"
    ).hexdigest()

    assert document_id == "guide"
    assert document_metadata["content_sha256"] == expected_hash
    assert document_metadata["managed_by"] == "globex_markdown_sync_v1"
    assert "chunking_mode" not in document_metadata
    assert all(chunk.metadata["managed_by"] == "globex_markdown_sync_v1" for chunk in chunks)


def test_bootstrap_ignores_knowledge_directory_readme(tmp_path):
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "README.md").write_text("# 知识目录说明\n", encoding="utf-8")
    (knowledge_dir / "guide.md").write_text("# 通则\n\n选购知识。", encoding="utf-8")
    kb = _PureKnowledgeBase()

    inserted = _run_pure_coroutine(
        bootstrap_category_knowledge(kb, knowledge_dir, chunking_mode="legacy"),
    )

    assert inserted == 1
    assert set(kb.documents) == {"guide"}


def test_structured_bootstrap_writes_only_v2_metadata(tmp_path):
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "travel-gear.md").write_text(
        "# 旅行装备\n\n## 跨境政策\n\n### 美国\n\n美国材质与标签规则。",
        encoding="utf-8",
    )
    kb = _PureKnowledgeBase()

    inserted = _run_pure_coroutine(
        bootstrap_category_knowledge(
            kb,
            knowledge_dir,
            chunking_mode="structured",
            chunk_size=192,
            chunk_overlap=32,
        ),
    )
    assert inserted == 1
    chunks, _, document_metadata = kb.insertions[0]
    assert document_metadata["managed_by"] == "globex_markdown_sync_v2"
    assert document_metadata["chunking_mode"] == "structured"
    assert document_metadata["category"] == "travel-gear"
    assert chunks[0].metadata["region"] == "US"
    assert chunks[0].metadata["topic"] == "policy"
    assert "[知识路径] 旅行装备 > 跨境政策 > 美国" in chunks[0].content.text
