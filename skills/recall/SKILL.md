---
name: recall
description: 在 Markdown 记忆库里按关键词或语义搜索过往记忆。使用场景：需要找回之前的决策、某个踩过的坑、项目背景时。
---

# Recall

主动深挖记忆。每轮对话的 UserPromptSubmit hook 已经自动注入前 3 条高分记忆；`/recall` 用于 hook 没带出来、或需要更多结果的时候。

## Workflow

1. 从 $ARGUMENTS 取搜索词；没有就问要搜什么。
2. 搜索（jieba + FTS5 BM25 与 bge-small-zh 向量做 RRF 融合；索引按 mtime 增量更新）：

   ```bash
   python3 ~/.claude/skills/recall/memsearch.py "$QUERY" -k 10
   ```

   - 按类型过滤：对输出路径 grep `/Procedural/` 等目录
   - 零命中或命中不对：换同义词 / 英文再查一次（向量模型小，语义有限），仍不行再 `rg -l` 兜底
3. 读取最相关的文件（默认最多 10 个），标题带 `[stale]` 的是过时记忆，只作背景，不当结论用。
4. 呈现："找到 X 条关于 [主题] 的记忆"，总结最相关的 2–3 条，注明类型，说明是否还有更多。

## 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| Query | 必填 | 搜索词 |
| Limit | 10 | 最多读取条数 |
| Type | all | Episodic / Semantic / Procedural / Strategic |
