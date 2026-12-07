---
name: remember
description: 把一条值得跨会话保留的信息写进 Markdown 记忆库。使用场景：做了重要决策、踩了坑、用户纠正了做法、确认了关键事实时。
---

# Remember

一条记忆 = 一个文件 = 一个事实。

## Workflow

1. 从 $ARGUMENTS 取要记住的内容；没有就问。
2. **先查重**：`python3 ~/.claude/skills/recall/memsearch.py "主题"`。已有文件覆盖同一件事 → 更新它，不新建。
3. 判断类型，决定子目录：
   - `Episodic/`：发生了什么（一次调试、一次评审）
   - `Semantic/`：事实与知识（"X 接口的限制是…"）
   - `Procedural/`：做法与流程（"部署前先…"）
   - `Strategic/`：决策与方向（"选 A 不选 B，因为…"）
4. 文件名：`YYYY-MM-DD - 一句话结论.md`。相对日期一律换成绝对日期。
5. 按 `templates/note.md` 写 frontmatter。用户明说的标 `basis: stated`，你推断出来的（偏好、意图、规律）标 `basis: inferred`；结论只在某个场合成立就写 `scope:`。**`description` 是召回时唯一被看到的一句话**：写结论或规则，不要写"关于什么"。
6. 正文用 `[[文件名]]` 链 2–4 条相关记忆（候选用第 2 步的搜索结果）。召回 hook 会列出命中条目的出链和反链。
7. 只有**长期规则**或**当前活跃事项**才在 `MEMORY.md` 索引里加一行，活跃事项必须写 `close:`（日期或判据）；索引超过上限就把最旧的活跃项移进 `INDEX-archive.md`。
8. 写完用一句口语化的问法跑一次 `memsearch.py`，确认能召回。

## 什么不该记

- 代码仓库里已经有的（代码结构、git 历史、CLAUDE.md）
- 只对本次对话有用的临时细节
- 密钥、口令、令牌

## 记忆过时

不要删。在 frontmatter 加 `status: stale`，正文顶部用一行 callout 写清为什么过时、被哪条取代。召回时它会排在所有现行记忆之后。

用户只是在某个情境下改了主意（"这次要 X"，平时仍是 Y）时，不要标 stale：新旧两条并存，各写 `scope:`。
