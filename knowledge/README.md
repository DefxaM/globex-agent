# 品类知识编写约定

知识文档按“可独立维护和发布的用途”组织，不为每个用户问题单独建文档。推荐结构：

```markdown
# 旅行装备

## 跨境政策

### 美国

正文……

### 欧盟

正文……
```

- 一级标题表示品类或知识域。
- 二级标题表示用途，例如选购参数、价格预算、避坑风险、跨境政策。
- 三级标题表示地区或更具体的子主题；地区优先使用明确名称，不把多个国家的独立规则混在同一小节。
- 超长小节允许继续按四级标题拆分；结构化切分仍会以 Token 上限做长度兜底。
- 每份 Markdown 都必须在 `manifest.jsonl` 登记来源、版本、地域、用途和有效期。政策知识只有权威快照且处于有效期内，才允许作为确定事实引用。

运行时默认仍使用 legacy 512/50 切分。候选结构化模式通过以下配置启用，并写入独立 collection：

```dotenv
CATEGORY_KB_CHUNKING_MODE=structured
CATEGORY_KB_STRUCTURED_COLLECTION=globex_category_kb_structured_v1
```

回滚时改回 `CATEGORY_KB_CHUNKING_MODE=legacy` 并重启 API 与 worker；不要让 legacy 与 structured 共用 collection。

