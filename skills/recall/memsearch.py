#!/usr/bin/env python3
"""vault-recall: hybrid search over a folder of Markdown memories, with a Claude Code recall hook.

jieba + SQLite FTS5 BM25, fused (RRF) with bge-small-zh vectors, plus 1-hop [[wiki-link]] neighbours.
Files are the source of truth; the index in $VAULT_RECALL_CACHE is a rebuildable cache.
If fastembed is unavailable, falls back to BM25 only.

  memsearch.py "查询词" [-k 8]     # CLI: L0 list (bm25 / cos, title, description, path)
  memsearch.py --hook              # UserPromptSubmit hook: reads JSON on stdin
  memsearch.py --rebuild           # drop and rebuild the index
  memsearch.py --selftest          # assertions on a throwaway vault (needs only jieba)

Config (environment):
  VAULT_RECALL_DIR     memory folder to index (required)
  VAULT_RECALL_EXTRA   optional reference folders, os.pathsep-separated; hits capped per prompt
  VAULT_RECALL_CACHE   index/log/model cache (default ~/.cache/vault-recall)
  VAULT_RECALL_MODEL   fastembed model (default BAAI/bge-small-zh-v1.5)
  VAULT_RECALL_RERANK  optional fastembed cross-encoder, e.g. BAAI/bge-reranker-base (~1.1GB, +~1.5s/prompt);
                       when set, the hook keeps only candidates scoring >= HOOK_RERANK_FLOOR
"""
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # jieba's pkg_resources deprecation warning
import jieba  # noqa: E402

jieba.setLogLevel(60)


def _dirs(value: str) -> list[Path]:
    return [Path(p).expanduser() for p in value.split(os.pathsep) if p.strip()]


MEMORY_DIR = Path(os.environ.get("VAULT_RECALL_DIR", "~/vault-memory")).expanduser()
EXTRA_DIRS = _dirs(os.environ.get("VAULT_RECALL_EXTRA", ""))   # reference notes, not memories
CACHE_DIR = Path(os.environ.get("VAULT_RECALL_CACHE", "~/.cache/vault-recall")).expanduser()
DB_PATH = CACHE_DIR / "index.db"
LOG_PATH = CACHE_DIR / "hook.log"
MODEL_DIR = CACHE_DIR / "models"  # not $TMPDIR: macOS purges it, and a re-download would time out the hook
SKIP_FILES = {"MEMORY.md", "INDEX-archive.md", "index.md", "log.md"}  # index files, not memories

EMBED_MODEL = os.environ.get("VAULT_RECALL_MODEL", "BAAI/bge-small-zh-v1.5")
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："  # bge-zh retrieval instruction, queries only
EMBED_BODY_CHARS = 400
RRF_K = 60

# Calibrated by replaying hand-labelled prompts from hook.log (see README "Calibrating"):
# relevant hits by rank were 23/10/9/6 of 45, and score floors could not separate relevant from
# unrelated (cosines overlapped at 0.46-0.58), so noise is cut by rank.
HOOK_TOP_K = 3
HOOK_MAX_EXTRA = 2        # reference folders can match dozens of pages; keep memories visible
HOOK_EMBED_LIMIT = 20     # per prompt; a bulk import is embedded over a few prompts, never blows the hook timeout
HOOK_MIN_PROMPT_CHARS = 4
HOOK_MIN_TERMS = 1        # "好了吗" carries no topic: need a token of >= 2 chars
SYSTEM_PROMPT_RE = re.compile(r"^\s*<|<task-notification>|^Below is a conversation log|^This session is being continued")
HOOK_ABS_FLOOR = 6.0      # BM25 top hit must score at least this to admit keyword hits
HOOK_REL_FLOOR = 0.6      # keyword hits must score >= this fraction of the BM25 top hit
HOOK_COS_FLOOR = 0.47     # vector hits admitted on their own above this cosine
# A cross-encoder separates relevant from unrelated where cos/BM25 overlap. On 44 hand-labelled prompts,
# bge-reranker-base with floor -3.3 gave useful 53 / noise 44 vs 60 / 62 with score floors only.
RERANK_MODEL = os.environ.get("VAULT_RECALL_RERANK", "")
HOOK_RERANK_FLOOR = -3.3   # calibrated for bge-reranker-base; recalibrate for another model
RERANK_DOC_CHARS = 300
HOOK_MAX_CHARS = 1300
HOOK_MAX_NEIGHBORS = 3    # per hit: 1-hop wiki-link neighbours (out-links first, then back-links)
HOOK_HEADER = "相关记忆（关键词+语义自动召回，按需 Read 原文；不相关就忽略。↔ 是 wiki-link 邻居，可顺藤读）："
LINK_RE = re.compile(r"\[\[([^\]|#\n]+)")

# Field weights for bm25(): path(unindexed), title, description, body
BM25_WEIGHTS = (0.0, 5.0, 3.0, 1.0)
STOP = set("的 了 是 在 我 你 他 她 它 们 这 那 和 与 及 或 一个 一下 什么 怎么 怎么样 是什么 上次 之前 那个 这个 今天 现在 一直 老是 结论 问题 情况 吗 呢 吧 啊 好了 好了吗 好的 好吧 还在 已经 然后 所以 哪个 哪些 哪里 多少 如何 怎样 为什么 是否 把 被 就 都 也 还 要 会 能 有 没 不 给 让 帮 看看 下 个 上 中 里 对 从 the a an of to and or is are be for in on with it this that how what".split())
TOKEN_RE = re.compile(r"[\w一-鿿]+")

_embedder = None


def get_embedder():
    """Lazy-load the embedding model; None if fastembed is missing or fails (BM25-only fallback)."""
    global _embedder
    if _embedder is None:
        try:
            from fastembed import TextEmbedding
            _embedder = TextEmbedding(EMBED_MODEL, cache_dir=str(MODEL_DIR))
        except Exception as e:  # noqa: BLE001
            log({"ts": time.strftime("%F %T"), "embed_error": repr(e)})
            _embedder = False
    return _embedder or None


_reranker = None


def get_reranker():
    """Lazy-load the optional cross-encoder; None if unset or unavailable (hook falls back to score floors)."""
    global _reranker
    if _reranker is None:
        _reranker = False
        if RERANK_MODEL:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                _reranker = TextCrossEncoder(RERANK_MODEL, cache_dir=str(MODEL_DIR))
            except Exception as e:  # noqa: BLE001
                log({"ts": time.strftime("%F %T"), "rerank_error": repr(e)})
    return _reranker or None


def rerank_select(hits: list[dict], scores: list[float]) -> list[dict]:
    """Keep hits whose cross-encoder score clears the floor, best first; stale memories go last."""
    kept = sorted((h | {"rr": round(float(s), 3)} for h, s in zip(hits, scores) if s >= HOOK_RERANK_FLOOR),
                  key=lambda h: -h["rr"])
    return sorted(kept, key=lambda h: h["title"].endswith("[stale]"))


def tokenize(text: str) -> list[str]:
    toks = []
    for t in jieba.cut_for_search(text.lower()):
        t = t.strip()
        if not t or t in STOP or not TOKEN_RE.fullmatch(t):
            continue
        if t.isascii() and len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]   # skills -> skill; naive plural strip, swap in a stemmer if it ever matters
        toks.append(t)
    return toks


def is_extra(path: str | Path) -> bool:
    return any(d in Path(path).parents for d in EXTRA_DIRS)


def parse_note(path: Path) -> tuple[str, str, str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    title, desc, body = path.stem, "", text
    m = re.match(r"^---\n(.*?)\n---\n?(.*)$", text, re.S)
    if m:
        fm, body = m.group(1), m.group(2)
        n = re.search(r"^name:\s*(.+)$", fm, re.M)
        d = re.search(r"^description:\s*(.+)$", fm, re.M)
        s = re.search(r"^status:\s*(\S+)", fm, re.M)
        name = n.group(1).strip().strip("\"'") if n else ""
        if name and name != path.stem:
            title = f"{name} ({path.stem})"
        if d:
            desc = d.group(1).strip().strip("\"'")
        if re.search(r"^basis:\s*inferred\b", fm, re.M):
            title = f"{title} [inferred]"   # guessed, not stated by the user: confirm before relying on it; before the status tag so [stale] stays last
        if s and (is_extra(path) or s.group(1) == "stale"):
            title = f"{title} [{s.group(1)}]"   # reference pages show their review status; stale memories rank last
    return title, desc or first_prose_line(body), body


def first_prose_line(body: str) -> str:
    """Fallback summary for notes without description: first line outside headings/code/callout headers."""
    in_code = False
    for ln in body.splitlines():
        if ln.lstrip().startswith("```"):
            in_code = not in_code
            continue
        s = ln.strip(" \t>-*")
        if in_code or not s or s.startswith(("#", "|", "[!", "---", "tags:")):
            continue
        return s.replace("**", "")
    return ""


def connect() -> sqlite3.Connection:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.execute("CREATE TABLE IF NOT EXISTS docs(path TEXT PRIMARY KEY, mtime REAL, title TEXT, descr TEXT)")
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(path UNINDEXED, title, descr, body, tokenize='unicode61')")
    db.execute("CREATE TABLE IF NOT EXISTS vecs(path TEXT PRIMARY KEY, v BLOB)")
    db.execute("CREATE TABLE IF NOT EXISTS links(path TEXT, dst TEXT)")   # path's body contains [[dst]]
    db.execute("CREATE TABLE IF NOT EXISTS names(path TEXT, key TEXT)")   # keys a link can use: file stem, name:
    return db


def link_targets(body: str) -> set[str]:
    """[[a/b|alias]] and [[c#heading]] -> {"b", "c"}: Obsidian resolves links by file name."""
    return {m.strip().rsplit("/", 1)[-1].removesuffix(".md") for m in LINK_RE.findall(body)}


def note_keys(path: Path, text: str) -> set[str]:
    n = re.search(r"^name:\s*(.+)$", text.split("\n---", 1)[0], re.M) if text.startswith("---\n") else None
    name = n.group(1).strip().strip("\"'") if n else ""
    return {path.stem} | ({name} if name else set())


def neighbors(db: sqlite3.Connection, path: str, exclude: set[str]) -> list[str]:
    """1-hop graph around a hit: notes it links to, then notes linking to it (only links that resolve)."""
    keys = [k for (k,) in db.execute("SELECT key FROM names WHERE path=?", (path,))]
    out = [d for (d,) in db.execute(
        "SELECT DISTINCT dst FROM links WHERE path=? AND dst IN (SELECT key FROM names)", (path,))]
    back = [Path(s).stem for (s,) in db.execute(
        f"SELECT DISTINCT path FROM links WHERE dst IN ({','.join('?' * len(keys))}) AND path!=?",
        (*keys, path))] if keys else []
    seen, result = set(keys) | exclude, []
    for n in out + back:
        if n not in seen:
            seen.add(n)
            result.append(n)
    return result[:HOOK_MAX_NEIGHBORS]


def sync(db: sqlite3.Connection, embed_limit: int | None = None) -> int:
    """Incremental update by mtime; embeds docs lacking a vector (at most embed_limit). Returns files (re)indexed/removed."""
    on_disk = {str(p): p.stat().st_mtime for root in (MEMORY_DIR, *EXTRA_DIRS) if root.is_dir()
               for p in root.rglob("*.md") if p.name not in SKIP_FILES}
    indexed = dict(db.execute("SELECT path, mtime FROM docs"))
    changed = [p for p, mt in on_disk.items() if indexed.get(p) != mt]
    gone = [p for p in indexed if p not in on_disk]
    for p in changed + gone:
        for table in ("docs", "fts", "vecs", "links", "names"):
            db.execute(f"DELETE FROM {table} WHERE path=?", (p,))
    for p in changed:
        title, desc, body = parse_note(Path(p))
        db.execute("INSERT INTO docs VALUES(?,?,?,?)", (p, on_disk[p], title, desc))
        text = Path(p).read_text(encoding="utf-8", errors="ignore")
        db.executemany("INSERT INTO links VALUES(?,?)", [(p, d) for d in link_targets(body)])
        db.executemany("INSERT INTO names VALUES(?,?)", [(p, k) for k in note_keys(Path(p), text)])
        db.execute("INSERT INTO fts VALUES(?,?,?,?)",
                   (p, " ".join(tokenize(title)), " ".join(tokenize(desc)), " ".join(tokenize(body))))
    db.commit()   # keyword index first: a hook timeout during embedding must not lose it
    embed_missing(db, embed_limit)
    db.commit()
    return len(changed) + len(gone)


def embed_missing(db: sqlite3.Connection, limit: int | None = None) -> None:
    missing = [r[0] for r in db.execute("SELECT path FROM docs WHERE path NOT IN (SELECT path FROM vecs)")][:limit]
    if not missing or not (emb := get_embedder()):
        return
    texts = []
    for p in missing:
        title, desc, body = parse_note(Path(p))
        texts.append(f"{title}\n{desc}\n{body[:EMBED_BODY_CHARS]}")
    for p, v in zip(missing, emb.embed(texts)):
        db.execute("INSERT INTO vecs VALUES(?,?)", (p, v.astype("float32").tobytes()))


def bm25_search(db: sqlite3.Connection, query: str, k: int) -> dict[str, float]:
    terms = list(dict.fromkeys(tokenize(query)))
    if not terms:
        return {}
    match = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
    rows = db.execute(
        f"SELECT path, -bm25(fts, {','.join(map(str, BM25_WEIGHTS))}) AS s FROM fts "
        "WHERE fts MATCH ? ORDER BY s DESC LIMIT ?", (match, k)).fetchall()
    return {p: round(s, 2) for p, s in rows}


def vector_search(db: sqlite3.Connection, query: str, k: int) -> dict[str, float]:
    if not (emb := get_embedder()):
        return {}
    import numpy as np
    rows = db.execute("SELECT path, v FROM vecs").fetchall()
    if not rows:
        return {}
    mat = np.frombuffer(b"".join(v for _, v in rows), dtype="float32").reshape(len(rows), -1)
    q = next(emb.embed([QUERY_PREFIX + query]))
    sims = mat @ (q / np.linalg.norm(q))  # doc vectors from fastembed are already L2-normalised
    top = sims.argsort()[::-1][:k]
    return {rows[i][0]: round(float(sims[i]), 3) for i in top}


def search(db: sqlite3.Connection, query: str, k: int) -> list[dict]:
    """Hybrid: reciprocal-rank fusion of BM25 and vector rankings."""
    bm, vec = bm25_search(db, query, k * 2), vector_search(db, query, k * 2)
    rrf: dict[str, float] = {}
    for ranking in (bm, vec):
        for rank, p in enumerate(ranking):
            rrf[p] = rrf.get(p, 0.0) + 1.0 / (RRF_K + rank + 1)
    meta = {p: (t, d) for p, t, d in db.execute("SELECT path, title, descr FROM docs")}
    ordered = sorted(rrf, key=rrf.get, reverse=True)[:k]
    return [{"path": p, "rrf": round(rrf[p], 4), "bm25": bm.get(p), "cos": vec.get(p),
             "title": meta[p][0], "desc": meta[p][1]} for p in ordered if p in meta]


def rel(path: str) -> str:
    """Path relative to the parent of the indexed folder holding it, so the hint is directly readable."""
    p = Path(path)
    for root in (MEMORY_DIR, *EXTRA_DIRS):
        if root in p.parents:
            return str(p.relative_to(root.parent))
    return path


def log(entry: dict) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def select_for_hook(hits: list[dict]) -> list[dict]:
    """Admit a hit if it clears the vector floor, or clears the keyword floor with vector corroboration
    (it also ranks in the vector top list). The BM25 #1 needs no corroboration, so exact terms still surface."""
    top_bm = max((h["bm25"] or 0.0 for h in hits), default=0.0)
    bm_floor = max(HOOK_ABS_FLOOR, top_bm * HOOK_REL_FLOOR)

    def keyword_ok(h: dict) -> bool:
        bm = h["bm25"] or 0.0
        return bm >= bm_floor and (h["cos"] is not None or bm == top_bm)

    return [h for h in hits if keyword_ok(h) or (h["cos"] or 0.0) >= HOOK_COS_FLOOR]


def hook_context(prompt: str) -> str:
    """The text injected for a prompt, or "" to abstain."""
    if (len(prompt) < HOOK_MIN_PROMPT_CHARS or prompt.startswith(("/", "!")) or SYSTEM_PROMPT_RE.search(prompt)
            or sum(len(t) >= 2 for t in tokenize(prompt[:500])) < HOOK_MIN_TERMS):
        return ""
    db = connect()
    sync(db, HOOK_EMBED_LIMIT)
    hits = search(db, prompt[:500], HOOK_TOP_K * 3)
    chosen, n_extra = [], 0
    if hits and (rr := get_reranker()):
        docs = []
        for h in hits:
            _, desc, body = parse_note(Path(h["path"]))
            docs.append(f"{h['title']}\n{desc}\n{body[:RERANK_DOC_CHARS]}")
        ordered = rerank_select(hits, list(rr.rerank(prompt[:RERANK_DOC_CHARS], docs)))
    else:
        top_bm = max((h["bm25"] or 0.0 for h in hits), default=0.0)
        # the BM25 #1 leads: proper nouns are exact terms a small embedding model doesn't know
        # stale memories go last, so they surface only when nothing current qualifies
        ordered = sorted(select_for_hook(hits), key=lambda h: (h["title"].endswith("[stale]"), (h["bm25"] or 0.0) != top_bm))
    for h in ordered:
        if is_extra(h["path"]):
            if n_extra >= HOOK_MAX_EXTRA:
                continue
            n_extra += 1
        chosen.append(h)
    chosen = chosen[:HOOK_TOP_K]
    log({"ts": time.strftime("%F %T"), "q": prompt[:120], "inject": bool(chosen),
         "top": [(rel(h["path"]), h["bm25"], h["cos"]) for h in hits[:6]],
         "rr": [(rel(h["path"]), h.get("rr")) for h in chosen]})
    if not chosen:
        return ""
    lines = [HOOK_HEADER]
    chosen_stems = {Path(h["path"]).stem for h in chosen}
    for h in chosen:
        lines.append(f"- {h['title']} — {h['desc'][:120]} [{rel(h['path'])}]")
        if nb := neighbors(db, h["path"], chosen_stems):
            lines.append(f"  ↔ {'；'.join(nb)}")
    return "\n".join(lines)[:HOOK_MAX_CHARS]


def run_hook() -> None:
    # Fail closed: any error means no injection, never a blocked prompt.
    try:
        ctx = hook_context((json.load(sys.stdin).get("prompt") or "").strip())
        if ctx:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit",
                                                     "additionalContext": ctx}}, ensure_ascii=False))
    except Exception as e:  # noqa: BLE001
        log({"ts": time.strftime("%F %T"), "error": repr(e)})


def selftest() -> None:
    """Runs on a throwaway vault and cache, BM25 only, so it needs nothing but jieba."""
    global MEMORY_DIR, EXTRA_DIRS, CACHE_DIR, DB_PATH, LOG_PATH, HOOK_ABS_FLOOR, _embedder
    assert "权限" in tokenize("权限模式的决策"), tokenize("权限模式的决策")
    assert "的" not in tokenize("权限模式的决策")
    assert tokenize("Skills") == tokenize("skill") == ["skill"] and tokenize("class") == ["class"]
    assert SYSTEM_PROMPT_RE.search("<task-notification> <task-id>x") and not SYSTEM_PROMPT_RE.search("查下部署流程")
    assert sum(len(t) >= 2 for t in tokenize("好了吗")) < HOOK_MIN_TERMS
    assert sum(len(t) >= 2 for t in tokenize("怎么装skill")) >= HOOK_MIN_TERMS
    assert first_prose_line("> [!note] x\n> 真内容\n") == "真内容"
    assert first_prose_line("```\ncode\n```\n正文") == "正文"
    assert link_targets("见 [[Strategic/a b|别名]] 和 [[c#小节]]，[[d.md]]") == {"a b", "c", "d"}
    assert note_keys(Path("x/2026 - 标题.md"), "---\nname: slug\n---\n正文") == {"2026 - 标题", "slug"}
    h = lambda bm, cos: {"bm25": bm, "cos": cos}  # noqa: E731
    assert select_for_hook([h(3.0, 0.40)]) == []                       # weak on both -> abstain
    assert len(select_for_hook([h(10.0, None), h(7.0, 0.3), h(2.0, 0.2)])) == 2   # BM25 #1 needs no vector
    assert len(select_for_hook([h(10.0, 0.4), h(7.5, None)])) == 1               # uncorroborated keyword hit dropped
    assert len(select_for_hook([h(None, 0.50)])) == 1                  # semantic-only hit admitted
    r = lambda t: {"title": t}  # noqa: E731
    got = rerank_select([r("a"), r("b [stale]"), r("c"), r("d")], [-1.0, 2.0, 0.5, -9.0])
    assert [x["title"] for x in got] == ["c", "a", "b [stale]"], got   # below floor dropped, best first, stale last

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        MEMORY_DIR, EXTRA_DIRS = root / "Memory", [root / "Reference"]
        CACHE_DIR = root / "cache"
        DB_PATH, LOG_PATH = CACHE_DIR / "index.db", CACHE_DIR / "hook.log"
        _embedder = False   # BM25 only: no model download in tests
        HOOK_ABS_FLOOR = 0.0  # BM25 scores of a 4-note corpus sit far below the floor calibrated on a real vault
        notes = {
            "Memory/Procedural/2026-01-02 - 部署前先跑迁移.md":
                "---\nname: deploy-migrate-first\ndescription: 部署前必须先跑数据库迁移再重启服务\n---\n"
                "部署流程：先迁移，再重启。见 [[2026-01-01 - 数据库选型]]。\n",
            "Memory/Strategic/2026-01-01 - 数据库选型.md":
                "---\ndescription: 选 SQLite 而不是 Postgres，单机够用\n---\n数据库选型的理由。\n",
            "Memory/Semantic/旧的部署方式.md":
                "---\ndescription: 部署用手动拷贝\nstatus: stale\n---\n部署：手动拷贝文件。\n",
            "Reference/部署手册.md": "---\nstatus: draft\n---\n部署手册正文。\n",
            "Memory/MEMORY.md": "# index, never indexed\n部署\n",
        }
        for name, text in notes.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        db = connect()
        assert sync(db) == 4, "MEMORY.md must be skipped"
        assert sync(db) == 0, "unchanged files must not be re-indexed"
        assert rel(str(root / "Reference/部署手册.md")) == "Reference/部署手册.md"
        assert parse_note(root / "Memory/Semantic/旧的部署方式.md")[0].endswith("[stale]")
        assert parse_note(root / "Reference/部署手册.md")[0].endswith("[draft]")
        top = search(db, "部署流程", 5)
        assert top and top[0]["path"].endswith("部署前先跑迁移.md"), [t["path"] for t in top]
        ctx = hook_context("部署的时候要注意什么流程")
        assert ctx.startswith(HOOK_HEADER) and "部署前必须先跑数据库迁移" in ctx, ctx
        assert "↔ 2026-01-01 - 数据库选型" in ctx, ctx                # wiki-link neighbour listed
        lines = [ln for ln in ctx.splitlines() if ln.startswith("- ")]
        assert not any("[stale]" in ln for ln in lines[:-1]), lines     # stale never ahead of a current hit
        assert hook_context("好了吗") == "" and hook_context("/recall x") == ""
        assert json.loads(LOG_PATH.read_text(encoding="utf-8").splitlines()[-1])["inject"] is True
        db.close()
        guess = root / "guess.md"
        guess.write_text("---\ndescription: d\nbasis: inferred\nstatus: stale\n---\n正文", encoding="utf-8")
        assert parse_note(guess)[0].endswith("[inferred] [stale]"), parse_note(guess)   # stale stays the last tag
    print("selftest ok")


def main() -> None:
    args = sys.argv[1:]
    if args == ["--hook"]:
        return run_hook()
    if args == ["--selftest"]:
        return selftest()
    if not MEMORY_DIR.is_dir():
        sys.exit(f"VAULT_RECALL_DIR not found: {MEMORY_DIR}")
    if args == ["--rebuild"]:
        DB_PATH.unlink(missing_ok=True)
        print(f"indexed {sync(connect())} files")
        return
    k = 8
    if "-k" in args:
        i = args.index("-k")
        k = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    if not args:
        sys.exit(__doc__)
    db = connect()
    sync(db)
    for h in search(db, " ".join(args), k):
        print(f"bm25={h['bm25'] or '-':>6}  cos={h['cos'] or '-':>5}  {h['title']} — {h['desc'][:70]}\n        {h['path']}")


if __name__ == "__main__":
    main()
