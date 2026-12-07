# vault-recall

[中文](README.md) | English

A **Markdown file memory system** for Claude Code: memories are `.md` files in a folder (which can live directly in an Obsidian vault). Every time you ask a question, a hook automatically injects the most relevant few memories into context.

- **Files are the source of truth**: the index is just a SQLite cache that can be deleted and rebuilt at any time, so switching tools requires no data migration
- **Chinese-friendly hybrid retrieval**: jieba tokenization + SQLite FTS5 BM25, fused with `bge-small-zh` vectors via RRF; automatically degrades to pure BM25 when the vector model isn't installed
- **Wiki-link recall**: each hit comes with its `[[wiki-link]]` outlinks and backlinks, so Claude can follow the thread
- **Only paths and one-line summaries**: full text is never stuffed into context; Claude Reads on demand
- **Abstains**: topicless short phrases ("are you done?", "commit") are not injected; stale memories are ranked last
- **Single file, no service**: one Python script; no database service, API key, or long-running process needed

## What it looks like when injected

The header and notes are Chinese because the default setup is tuned for Chinese. For other languages, change `HOOK_HEADER` in `memsearch.py` and set `VAULT_RECALL_MODEL` to an embedding model for your language.

You ask "部署的时候要注意什么" and Claude sees this before answering:

```
相关记忆（关键词+语义自动召回，按需 Read 原文；不相关就忽略。↔ 是 wiki-link 邻居，可顺藤读）：
- deploy-migrate-first (2026-01-02 - 部署前先跑迁移) — 部署前必须先跑数据库迁移再重启服务 [Memory/Procedural/2026-01-02 - 部署前先跑迁移.md]
  ↔ 2026-01-01 - 数据库选型
```

## Layout

```
skills/
  recall/memsearch.py   retrieval engine + hook (the only code)
  recall/SKILL.md       /recall: actively dig into memories
  remember/SKILL.md     /remember: write one memory (dedupe first, write description, add wiki-links)
  reflect/SKILL.md      /reflect: tidy up decisions and pitfalls at the end of a session
templates/
  MEMORY.md             capped index (≤3KB, injected every session)
  INDEX-archive.md      archive of retired index entries
  note.md               frontmatter template for a single memory
```

## Install

Requires Python 3.10+.

```bash
git clone https://github.com/tao1567899-sketch/vault-recall.git
cd vault-recall
pip install -r requirements.txt          # jieba; fastembed + numpy optional (vector retrieval)

# 1. Create the memory folder (can live in an Obsidian vault)
mkdir -p ~/notes/Memory/{Episodic,Semantic,Procedural,Strategic}
cp templates/MEMORY.md templates/INDEX-archive.md ~/notes/Memory/

# 2. Install the skills
for s in recall remember reflect; do ln -s "$PWD/skills/$s" ~/.claude/skills/$s; done

# 3. Self-test (runs in a temp dir, doesn't touch your data, only needs jieba)
python3 skills/recall/memsearch.py --selftest
```

4. Add the environment variable and the hook to `~/.claude/settings.json`:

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

5. Make Claude Code's automatic memory write into the same folder too: replace `~/.claude/projects/<project>/memory` with a symlink pointing to `VAULT_RECALL_DIR`, so there is only one source of truth.

The first run with vector retrieval downloads about 100MB of models to `~/.cache/vault-recall/models`. The hook computes vectors for at most 20 new files per turn, so importing a large batch of notes at once won't blow the 5-second timeout; it finishes over the following turns.

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `VAULT_RECALL_DIR` | `~/vault-memory` | Memory folder |
| `VAULT_RECALL_EXTRA` | empty | Extra reference material folders, separated by `:`. At most 2 are injected per turn, and the title shows their `status:` |
| `VAULT_RECALL_CACHE` | `~/.cache/vault-recall` | Index, logs, model cache |
| `VAULT_RECALL_MODEL` | `BAAI/bge-small-zh-v1.5` | Any embedding model supported by fastembed |
| `VAULT_RECALL_RERANK` | empty (off) | Optional rerank model, recommended `BAAI/bge-reranker-base` (~1.1GB, about 1.5s more per turn). When enabled, the rerank score decides which entries get injected, see below |

Thresholds (entries per turn, score cutoffs) are constants at the top of `memsearch.py`; tune them with your own logs using the method below.

## Memory conventions

- **One memory per file**, filename `YYYY-MM-DD - one-line conclusion.md`, organized into Episodic / Semantic / Procedural / Strategic directories.
- **`description` is the only sentence seen at recall time**: write it as a conclusion or a rule ("run migrations before deploying"), not as a topic ("about deployment").
- **Link 2–4 related memories with `[[wiki-links]]`**. No graph database needed; the links are the graph.
- **`MEMORY.md` is capped**: only long-term rules and currently active items; once it exceeds 3KB, move older entries into `INDEX-archive.md`. Everything else is found through retrieval.
- **Stale isn't deleted**: add `status: stale`; at recall time it ranks after every current memory and only appears when there's nothing else.
- **Separate facts from inferences, scope old conclusions, make active items closable**: optional frontmatter `basis: stated|inferred`, `scope:`, `close:`; `inferred` memories are recalled with an `[inferred]` tag on the title. Borrowed from MindMem ([arXiv 2611.16223](https://arxiv.org/abs/2611.16223)): inferences aren't written back as facts, a change of mind keeps the old interpretation with its context, and open loops must be explicitly closable.

## How it works

1. **Incremental indexing**: each invocation first syncs the folder by mtime and rebuilds only the files that changed. The keyword index is committed before vectors are computed, so a hook timeout doesn't lose the keyword index.
2. **Hybrid retrieval**: BM25 (weighted title ×5, description ×3, body ×1) and vector cosine each produce a ranking, fused with RRF.
3. **Selection rules**: anything above the vector score cutoff is selected directly; a keyword hit must clear the score cutoff and also appear in the vector ranking to be selected; the BM25 #1 is the exception, because proper nouns are often exact terms a small embedding model doesn't know.
4. **Ranking and truncation**: BM25 #1 first, stale last, at most 3 entries; each carries at most 3 wiki-link neighbours.
5. **Abstains**: fewer than 4 characters, slash commands, system messages, or a query with no valid term of ≥2 characters is not injected at all.
6. **Optional rerank**: when `VAULT_RECALL_RERANK` is set, steps 3 and 4 are replaced by a rerank model scoring the top 9 one by one (query + title/description/first 300 characters of body); anything below `HOOK_RERANK_FLOOR` (-3.3) is not injected, and the rest are taken top 3 by score. If the model fails to load, it automatically falls back to steps 3 and 4.
7. **On error, inject nothing**: any exception inside the hook is only written to the log and never blocks your prompt.

## Calibrating thresholds

Every hook run appends a line to `~/.cache/vault-recall/hook.log`: the query, whether anything was injected, and the BM25 and cosine scores of the top 6. To tune thresholds:

1. Take the last few dozen log lines and label which of the top entries were actually useful;
2. Replay `select_for_hook` with the scores from the logs, comparing how many useful and useless entries get injected at different thresholds.

The defaults came out of exactly this. On 45 labelled queries, useful memories ranked 1st to 4th 23 / 10 / 9 / 6 times respectively; irrelevant memories reached cosine 0.58 at most, useful ones dropped to 0.46 at the lowest, **a score cutoff does not separate the two**, and raising the bar only throws away useful entries proportionally. So it switched to truncation by rank: dropping from 4 to 3 entries per turn cut irrelevant injections by 26% and useful ones by 9%.

**Rerank**: cosine and BM25 can't separate useful from irrelevant; the rerank model's scores can. On the same batch of 44 labelled queries, using score cutoffs alone injected 60 useful and 62 irrelevant; with bge-reranker-base enabled and a floor of -3.3 it was 53 useful and 44 irrelevant (29% fewer irrelevant, 12% fewer useful); raising the floor to -1.9 gives 44 / 21. Changing the rerank model means re-deriving the floor.

**Tried and not adopted**: appending the previous turn's conversation before retrieval (net gain about 0); a larger embedding model (jina-v2-base-zh about +5%, within noise, double the load time); adding descriptions to reference material (useful/irrelevant basically unchanged).

## Limitations

- The labels come from a single person on 44–45 samples; the numbers above are directional, not exact — re-measure with your own logs.
- The hook only sees the current sentence, not the preceding conversation. Short phrases that refer back, like "do both", won't recall the right memory; this is structural.
- The embedding model is small (512 dimensions), so semantic similarity is mediocre; when a search misses, try synonyms or English.
- Aimed at hundreds to a few thousand notes. Each query reads all vectors into memory and does one matrix multiply; beyond tens of thousands you'd need to switch to an ANN index.

## License

MIT
