# vault-recall

给 Claude Code 用的 **Markdown 文件记忆系统**：记忆就是一个文件夹里的 `.md` 文件（可以直接放进 Obsidian vault），每次你提问时，hook 自动把最相关的几条记忆注入上下文。

- **文件是真源**：索引只是可随时删除重建的 SQLite 缓存，换工具不用迁移数据
- **中文友好的混合检索**：jieba 分词 + SQLite FTS5 BM25，与 `bge-small-zh` 向量用 RRF 融合；没装向量模型时自动退化为纯 BM25
- **双链召回**：每条命中附带它的 `[[wiki-link]]` 出链和反链，Claude 可以顺藤摸瓜
- **只给路径和一句话摘要**：不把全文塞进上下文，Claude 按需再 Read
- **会弃权**：无主题的短句（"好了吗"、"commit"）不注入；过时记忆排在最后
- **单文件、无服务**：一个 Python 脚本，不需要数据库服务、API key 或常驻进程

> English: a file-based memory system for Claude Code. Memories are plain Markdown files; a `UserPromptSubmit` hook runs hybrid BM25 + vector search (jieba / FTS5 / bge-small-zh, fused with RRF), adds 1-hop wiki-link neighbours, and injects the top few hits as one-line summaries with paths. Tuned for Chinese; swap the embedding model via `VAULT_RECALL_MODEL` for other languages.

## 它注入的样子

你问一句"部署的时候要注意什么"，Claude 在回答前会看到：

```
相关记忆（关键词+语义自动召回，按需 Read 原文；不相关就忽略。↔ 是 wiki-link 邻居，可顺藤读）：
- deploy-migrate-first (2026-01-02 - 部署前先跑迁移) — 部署前必须先跑数据库迁移再重启服务 [Memory/Procedural/2026-01-02 - 部署前先跑迁移.md]
  ↔ 2026-01-01 - 数据库选型
```

## 组成

```
skills/
  recall/memsearch.py   检索引擎 + hook（唯一的代码）
  recall/SKILL.md       /recall：主动深挖记忆
  remember/SKILL.md     /remember：写一条记忆（先查重、写 description、加双链）
  reflect/SKILL.md      /reflect：会话结束时整理决策与踩坑
templates/
  MEMORY.md             有上限的索引（≤3KB，每次会话都会注入）
  INDEX-archive.md      索引退役条目的归档
  note.md               单条记忆的 frontmatter 模板
```

## 安装

需要 Python 3.10+。

```bash
git clone https://github.com/tao1567899-sketch/vault-recall.git
cd vault-recall
pip install -r requirements.txt          # jieba；fastembed + numpy 可选（向量检索）

# 1. 建记忆文件夹（可以放在 Obsidian vault 里）
mkdir -p ~/notes/Memory/{Episodic,Semantic,Procedural,Strategic}
cp templates/MEMORY.md templates/INDEX-archive.md ~/notes/Memory/

# 2. 装 skill
for s in recall remember reflect; do ln -s "$PWD/skills/$s" ~/.claude/skills/$s; done

# 3. 自检（临时目录里跑，不碰你的数据，只需要 jieba）
python3 skills/recall/memsearch.py --selftest
```

4. 在 `~/.claude/settings.json` 里加上环境变量和 hook：

```json
{
  "env": {
    "VAULT_RECALL_DIR": "/Users/you/notes/Memory"
  },
  "hooks": {
    "UserPromptSubmit": [
      {
        "hooks": [
          { "type": "command", "command": "python3 ~/.claude/skills/recall/memsearch.py --hook", "timeout": 5 }
        ]
      }
    ]
  }
}
```

5. 让 Claude Code 的自动记忆也写进同一个文件夹：把 `~/.claude/projects/<项目>/memory` 换成指向 `VAULT_RECALL_DIR` 的软链接，这样只有一个真源。

第一次带向量检索运行时会下载约 100MB 的模型到 `~/.cache/vault-recall/models`。hook 每轮最多给 20 个新文件算向量，所以一次导入大量笔记也不会超过 5 秒超时，会在接下来几轮里补完。

## 配置

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `VAULT_RECALL_DIR` | `~/vault-memory` | 记忆文件夹 |
| `VAULT_RECALL_EXTRA` | 空 | 额外参考资料文件夹，用 `:` 分隔。每轮最多注入 2 条，标题显示其 `status:` |
| `VAULT_RECALL_CACHE` | `~/.cache/vault-recall` | 索引、日志、模型缓存 |
| `VAULT_RECALL_MODEL` | `BAAI/bge-small-zh-v1.5` | fastembed 支持的任意嵌入模型 |
| `VAULT_RECALL_RERANK` | 空（关闭） | 可选的重排模型，建议 `BAAI/bge-reranker-base`（约 1.1GB，每轮多约 1.5 秒）。开启后改由重排分数决定注入哪几条，见下文 |

阈值（每轮条数、分数线）是 `memsearch.py` 顶部的常量，按下面的方法用你自己的日志调。

## 记忆约定

- **一条记忆一个文件**，文件名 `YYYY-MM-DD - 一句话结论.md`，按 Episodic / Semantic / Procedural / Strategic 分目录。
- **`description` 是召回时唯一被看到的一句话**：写成结论或规则（"部署前必须先跑迁移"），不要写成主题（"关于部署"）。
- **用 `[[双链]]` 连 2–4 条相关记忆**。不需要图数据库，链接本身就是图。
- **`MEMORY.md` 有上限**：只放长期规则和当前活跃事项，超过 3KB 就把旧的移进 `INDEX-archive.md`。其余记忆靠检索找到。
- **过时不删**：加 `status: stale`，召回时排在所有现行记忆之后，只在没有别的可选时出现。

## 工作原理

1. **增量索引**：每次调用先按 mtime 同步文件夹，只重建改过的文件。关键词索引先提交，再算向量，hook 超时也不会丢掉关键词索引。
2. **混合检索**：BM25（标题 ×5、description ×3、正文 ×1 加权）和向量余弦各取一个排名，用 RRF 融合。
3. **入选规则**：向量分数过线的直接入选；关键词命中要过分数线、且在向量排名里也出现才入选；BM25 第一名例外，因为专有名词往往是小嵌入模型不认识的精确词。
4. **排序与截断**：BM25 第一名排前面，stale 排最后，最多 3 条；每条附最多 3 个双链邻居。
5. **弃权**：少于 4 个字、斜杠命令、系统消息、没有 ≥2 字有效词的提问，直接不注入。
6. **可选重排**：设了 `VAULT_RECALL_RERANK` 时，第 3、4 步换成重排模型给前 9 名逐条打分（提问 + 标题/description/正文前 300 字），低于 `HOOK_RERANK_FLOOR`（-3.3）的不注入，其余按分数取前 3。模型加载失败时自动退回第 3、4 步。
7. **出错就不注入**：hook 内部任何异常都只写日志，绝不挡住你的提问。

## 校准阈值

每次 hook 运行都会往 `~/.cache/vault-recall/hook.log` 写一行：提问、是否注入、前 6 名的 BM25 和余弦分数。调阈值的方法：

1. 取最近几十条日志，逐条标注前几名里哪些真的有用；
2. 用日志里的分数重放 `select_for_hook`，比较不同阈值下有用的和没用的各注入了多少。

默认值就是这样得出的。在 45 条标注提问上：有用的记忆排第 1 到 4 名的次数分别是 23 / 10 / 9 / 6；无关记忆的余弦最高到 0.58，有用的最低到 0.46，**分数线分不开两者**，抬高门槛只会按比例丢掉有用的。所以改成按排名截断：每轮从 4 条降到 3 条，无关注入少 26%，有用的少 9%。

**重排**：余弦和 BM25 分不开有用与无关，重排模型的分数分得开。同一批 44 条标注提问上，只用分数线时注入有用 60 条、无关 62 条；开启 bge-reranker-base、门槛 -3.3 后为有用 53、无关 44（无关少 29%，有用少 12%）；门槛提到 -1.9 是 44 / 21。换重排模型要重新定门槛。

**测过、没用上的**：拼接上一轮对话再检索（净收益约 0）；换更大的嵌入模型（jina-v2-base-zh 约 +5%，在误差内，加载时间翻倍）；给参考资料补 description（有用/无关前后基本不变）。

## 局限

- 标注只有一个人、样本 44–45 条，上面的数字是方向，不是精确值；用你自己的日志重测。
- hook 只看当前这一句，看不到前面的对话。"两个都做"这种指代上文的短句，召回不到正确的记忆，这是结构性的。
- 向量模型很小（512 维），语义近似一般；搜不到时换同义词或英文再试。
- 面向几百到几千条笔记。每次查询会把全部向量读进内存做一次矩阵乘法，几万条以上需要换成 ANN 索引。

## License

MIT
