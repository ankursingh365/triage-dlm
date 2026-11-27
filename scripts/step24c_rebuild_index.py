"""TRIAGE - Step 24-3: techqa's source articles added to the corpus, and the new index
(CRADLE, Phase G; it touches Phase T).

Design: claude/step24c-design.md (24-3.D1-D7, approved by Ankur on 2026-11-19). The rule is
claude/step24-design.md section 8 (F1): 24-2 found 1,013 of v1.0's 1,279 grounded items
covered (79.2% < 95%), so "the source articles of every techqa grounded item, as T2 stored
them, are added to the corpus with section 4's rules, and the index is rebuilt."

How to run (repo D:\\PROJECTS\\triage-dlm):

    modal volume put --force triage-data data\\techqa\\sources techqa/sources   once, first
    python scripts\\step24c_rebuild_index.py --test        laptop, a few minutes
    modal run --detach scripts\\step24c_rebuild_index.py    Modal, about 1-1.5 hours

The Modal run is this script's own app ("triage-step24c") with 24-1's container; modal_app.py
is not used. One container (4 CPU, 64 GiB, as 24-1's index stage) does it all, in this order:

  1. LOCK 1, the inputs. v1.0 on its pin and its 1,279 grounded items (24-2's readers). T2's
     stored articles: pool.sha256 holds for every file it lists, pool.json is the pool T7a
     left, every raw text = its raw_sha256 and every clean copy = clean_article(raw) (T2's
     L6, L7), every grounded item's title and revision found among them. 24-1's corpus: the
     15 done records = 24-1's manifest, every file re-hashed (24-1's verify_done), 24-1's
     index manifest unchanged. 24-2's result on its pins.
  2. The 16th file, finewiki_en/raw/techqa_sources.parquet: one row per article an item uses
     (24-3.D1), its clean copy as section 4's markdown (24-3.D2) in FineWiki's columns; 24-1's
     own shard_job cuts it into passages (src/corpus.py) and counts its terms.
  3. LOCK 2: 24-1's format checks, on the added file alone and on all 16 files.
  4. LOCK 6: 24-2's measure on the added articles; with 24-2's result for FineWiki's copy, at
     least 95% of the 1,279 items covered by one copy. Checked before the index is built, so
     a miss costs no build.
  5. The index: 24-1's own index_job, LOCKs 3, 4 and 5, into a new folder (24-3.D4); then
     LOCK 5b: 200 of the added passages, each found by its title and longest sentence.
  6. tables/step24c_rebuild_index.json (the manifest step 25 reads), a CSV of the added
     copy's coverage per item (24-2's format), and the report.

Outputs:
  triage-corpus: finewiki_en/{raw,passages,tokens,done}/techqa_sources.*, bm25_finewiki_en_techqa/
  triage-outputs: step24c_rebuild_index.txt (the report),
      tables/step24c_rebuild_index.json, tables/step24c_rebuild_index.csv
Not changed: the 15 FineWiki files and 24-1's index folder bm25_finewiki_en/, certified.

Fetch the report afterwards:
    modal volume get --force triage-outputs step24c_rebuild_index.txt .

A6: the report prints counts and digests only: no title, question, answer, qid, article file
name or passage.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import time
import traceback
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

try:  # Modal is needed for the run, not for --test
    import modal
except ImportError:  # pragma: no cover
    modal = None

REMOTE_ROOT = "/root/triage"
IN_MODAL = modal is not None and not modal.is_local()
CODE_ROOT = Path(REMOTE_ROOT) if IN_MODAL else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

import numpy as np  # noqa: E402

# ------------------------------------------------------------------------------------
# The earlier steps' code, imported after its pins (24-3.D4: "24-1's own code")
# ------------------------------------------------------------------------------------
STEP24 = ("step24_corpus_index.py", "c43bb6d4a7689b8ad64c399f388d69e71cf769f044ded13560ac5610a694f2b6")
STEP24B = ("step24b_techqa_coverage.py", "91a5883299d977ea5aacbd5b95a3143bce0ca7de96d02eda9f2aa633d5c6dd10")
_MISSING = object()


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    """A step's module, after the sha256 of its LF text. Its `import modal` is made to fail
    while it loads, so it defines no Modal app of its own; everything else is unchanged."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; 24-3 imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"24-3 must use the code that made the earlier steps.")
    saved = sys.modules.get("modal", _MISSING)
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        if saved is _MISSING:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = saved
    return mod


m24 = load_pinned("step24_for_24c", CODE_ROOT / "scripts" / STEP24[0], STEP24[1])
m24b = load_pinned("step24b_for_24c", CODE_ROOT / "scripts" / STEP24B[0], STEP24B[1])

try:  # noqa: E402
    from src import techqa
    from src import techqa_wiki as tw
except Exception as exc:  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    raise

ret, wiki = m24.ret, m24.wiki

# ------------------------------------------------------------------------------------
# Fixed settings
# ------------------------------------------------------------------------------------
STEP = "24-3"
APP_NAME = "triage-step24c"
DESIGN = "claude/step24c-design.md (24-3.D1-D7, approved 2026-11-19); rule: step24-design.md s8"
FORMAT = "triage-step24c/1"
SEED = m24.SEED

CORPUS_VOLUME, DATA_VOLUME, OUTPUTS_VOLUME = m24b.CORPUS_VOLUME, m24b.DATA_VOLUME, m24b.OUTPUTS_VOLUME
ADDED = "techqa_sources.parquet"              # 24-3.D3: the 16th file
INDEX_NAME = "bm25_finewiki_en_techqa"        # 24-3.D4: the new folder
OLD_INDEX = m24.INDEX_NAME                    # 24-1's folder, never written here
FIRST_PID = m24b.PASSAGES_TOTAL               # 44,284,392: the added passages' first id
ADDED_REPO = "techqa T2 stored sources (data/techqa/sources)"   # the added file's record
ADDED_COLUMNS = (("page_id", "int64"), ("title", "string"), ("text", "string"),
                 ("version", "int64"), ("date_modified", "string"))   # = 24-1's COLUMNS

SOURCES = "data/techqa/sources"               # under the root, as in the repo
POOL_FORMAT, ARTICLE_FORMAT = "techqa-pool/1", "techqa-article/1"
POOL_SHA256_PREFIX = "75a8a2b4"               # pool.json as T7a left it (stepT7-composition 3d)
POOL_ARTICLES = 1356                          # collected after T7a

BEFORE_JSON = ("step24b_techqa_coverage.json",
               "f11b61bd4e0abf08f068c2bca9260ec4cb20d3c335702e8ad8ebb61493328e80")
BEFORE_CSV = ("step24b_techqa_coverage.csv",
              "6786014c68c262628f53a3fcecb7157a6b12ada5110a9b9b1fcbe5968282cc55")
BEFORE_COVERED = 1013                         # 24-2's report, 2026-11-19
ADDED_KNOWN = 200                             # LOCK 5b
RULE_MIN = m24b.RULE_MIN                      # 0.95, the rule's own target

REPORT_NAME = "step24c_rebuild_index.txt"
JSON_NAME, CSV_NAME = "step24c_rebuild_index.json", "step24c_rebuild_index.csv"
UPLOAD_CMD = "modal volume put --force triage-data data\\techqa\\sources techqa/sources"
RUN_CMD = "modal run --detach scripts\\step24c_rebuild_index.py"
GET_CMD = f"modal volume get --force {OUTPUTS_VOLUME} {REPORT_NAME} ."
PIP_PINS, PYTHON_VERSION = m24.PIP_PINS, m24.PYTHON_VERSION     # 24-1's container
LOCK_ORDER = ("LOCK 1", "LOCK 2", "LOCK 6", "LOCK 3", "LOCK 4", "LOCK 5", "LOCK 5b")


class LockFailure(Exception):
    """A LOCK failed: the run stops, and nothing is marked complete."""

    def __init__(self, lock: str, message: str):
        super().__init__(f"{lock}: {message}")
        self.lock, self.message = lock, message

    def __reduce__(self):  # picklable across Modal containers
        return (LockFailure, (self.lock, self.message))


FAILURES = (LockFailure, m24.LockFailure, m24b.LockFailure)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return m24.sha256_file(Path(path))[0]


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def plain(obj):
    """JSON-safe copies of numpy scalars, tuples and nested containers."""
    if isinstance(obj, dict):
        return OrderedDict((str(k), plain(v)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


@contextlib.contextmanager
def names_set(module, **values):
    """Some of a module's names set for a while (24-1's INDEX_NAME, STEP, ...), then restored."""
    old = {k: getattr(module, k) for k in values}
    for k, v in values.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


class Paths:
    """Every location the step reads or writes, under one root (24-1's and 24-2's layout)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.c24 = m24.Paths(self.root)
        self.c24b = m24b.Paths(self.root)
        self.sources = self.root / SOURCES
        self.pool_manifest = self.sources / "pool.sha256"
        self.pool = self.sources / "pool.json"
        self.articles = self.sources / "articles"
        self.index = self.c24.corpus / INDEX_NAME
        self.old_index = self.c24.corpus / OLD_INDEX
        self.tables = self.root / "outputs" / "tables"
        self.report = self.root / "outputs" / REPORT_NAME
        self.json = self.tables / JSON_NAME
        self.csv = self.tables / CSV_NAME


@dataclass
class Setup:
    """The pins and the design's numbers; the tests replace them for an invented world."""
    s24b: "m24b.Setup" = field(default_factory=lambda: m24b.Setup())
    pool_prefix: str = POOL_SHA256_PREFIX
    pool_articles: int = POOL_ARTICLES
    before_json: Tuple[str, str] = BEFORE_JSON
    before_csv: Tuple[str, str] = BEFORE_CSV
    before_covered: int = BEFORE_COVERED
    added_known: int = ADDED_KNOWN


# ------------------------------------------------------------------------------------
# LOCK 1 - the inputs
# ------------------------------------------------------------------------------------
def read_items(paths: Paths, setup: Setup) -> Tuple[List[dict], List[str]]:
    """v1.0 on its pin and its grounded items, by 24-2's own readers."""
    items, notes = m24b.read_v1(paths.c24b, setup.s24b)
    try:
        g = m24b.grounded_items(items, setup.s24b)
    except m24b.LockFailure as exc:
        raise LockFailure("LOCK 1", exc.message)
    return g, notes + [f"    grounded items {len(g):,}, each with a title and a passage"]


def read_sources(paths: Paths, setup: Setup) -> dict:
    """T2's stored articles on their own manifest (24-3.D5, part 1)."""
    if not paths.pool_manifest.is_file():
        raise LockFailure("LOCK 1", f"pool.sha256 is missing on {DATA_VOLUME} (techqa/sources). "
                                    f"Upload the folder first: {UPLOAD_CMD}")
    try:
        lines = m24b.read_sha_lines(paths.pool_manifest)
    except m24b.LockFailure as exc:
        raise LockFailure("LOCK 1", exc.message)
    listed: Dict[str, str] = OrderedDict()
    bad = []
    for n, (sha, rel) in enumerate(lines, 1):
        rel = rel.replace("\\", "/")
        if not rel.startswith(SOURCES + "/") or ".." in rel.split("/"):
            raise LockFailure("LOCK 1", f"pool.sha256 line {n} names a file outside {SOURCES}")
        if rel in listed:
            raise LockFailure("LOCK 1", f"pool.sha256 line {n} lists a file a second time")
        listed[rel] = sha
        path = paths.root / rel
        if not path.is_file() or sha256_file(path) != sha:
            bad.append(n)
    if bad:
        raise LockFailure("LOCK 1", f"{len(bad)} file(s) listed in pool.sha256 are missing or "
                                    f"changed (line(s) {', '.join(map(str, bad[:5]))})")
    pool_rel = f"{SOURCES}/pool.json"
    if pool_rel not in listed:
        raise LockFailure("LOCK 1", "pool.sha256 does not list pool.json")
    pool_sha = listed[pool_rel]
    if not pool_sha.startswith(setup.pool_prefix):
        raise LockFailure("LOCK 1", f"pool.json is {pool_sha[:8]}..., not the pool T7a left "
                                    f"({setup.pool_prefix}...)")
    pool = json.loads(paths.pool.read_bytes().decode("utf-8"))
    if pool.get("format") != POOL_FORMAT:
        raise LockFailure("LOCK 1", f"pool.json is not a {POOL_FORMAT} file")
    collected = [e for info in (pool.get("domains") or {}).values()
                 for e in info.get("entries") or [] if e.get("status") == "collected"]
    if len(collected) != setup.pool_articles:
        raise LockFailure("LOCK 1", f"pool.json holds {len(collected)} collected articles, not "
                                    f"{setup.pool_articles}")
    rels = [f"{SOURCES}/articles/{e.get('file')}" for e in collected]
    listed_articles = {r for r in listed if r.startswith(f"{SOURCES}/articles/")}
    if len(set(rels)) != len(rels) or set(rels) != listed_articles:
        raise LockFailure("LOCK 1", f"pool.sha256 lists {len(listed_articles)} article files and "
                                    f"pool.json {len(set(rels))}; they must be the same files")
    off = sum(1 for e, r in zip(collected, rels) if listed[r] != e.get("sha256"))
    if off:
        raise LockFailure("LOCK 1", f"{off} article file(s) differ from pool.json's own sha256")
    keys = Counter((e.get("title"), e.get("revision")) for e in collected)
    if len(keys) != len(collected):
        raise LockFailure("LOCK 1", "pool.json lists one title and revision twice")

    arts: Dict[Tuple[str, int], dict] = OrderedDict()
    fails = Counter()
    for e in collected:
        art = json.loads((paths.articles / e["file"]).read_bytes().decode("utf-8"))
        raw = art.get("raw")
        if not (art.get("format") == ARTICLE_FORMAT and art.get("title") == e.get("title")
                and art.get("revision") == e.get("revision") and isinstance(raw, str)
                and isinstance(art.get("pageid"), int) and not isinstance(art.get("pageid"), bool)
                and art["pageid"] > 0 and isinstance(art.get("timestamp"), str)
                and isinstance(art.get("clean"), dict)):
            fails["format"] += 1
            continue
        if sha256_bytes(raw.encode("utf-8")) != art.get("raw_sha256"):
            fails["raw"] += 1
            continue
        if tw.clean_article(raw) != art["clean"]:
            fails["clean"] += 1
            continue
        arts[(e["title"], e["revision"])] = {
            "title": art["title"], "revision": art["revision"], "pageid": art["pageid"],
            "timestamp": art["timestamp"], "clean": art["clean"], "file": e["file"]}
    if fails:
        parts = [f"{fails['format']} not a {ARTICLE_FORMAT} file with the pool's title and "
                 f"revision" if fails["format"] else "",
                 f"{fails['raw']} raw text off its raw_sha256" if fails["raw"] else "",
                 f"{fails['clean']} clean copy that is not clean_article(raw)" if fails["clean"] else ""]
        raise LockFailure("LOCK 1", "stored article(s): " + "; ".join(p for p in parts if p))
    return {"pool_sha256": pool_sha, "manifest_sha256": sha256_file(paths.pool_manifest),
            "listed": len(listed), "collected": len(collected), "arts": arts}


def map_items(g: List[dict], arts: Dict[Tuple[str, int], dict]) -> Tuple[List[Tuple[str, int]], dict]:
    """24-3.D1: each grounded item's stored article, by its title and revision; each once."""
    per: Counter = Counter()
    miss = same = 0
    for it in g:
        src = it["source"]
        key = (src.get("title"), src.get("revision"))
        if key not in arts:
            miss += 1
            continue
        per[key] += 1
        params = (it.get("generator") or {}).get("params") or {}
        same += int(params.get("article") == arts[key]["file"])
    if miss:
        raise LockFailure("LOCK 1", f"{miss} grounded item(s) whose title and revision match no "
                                    f"stored article")
    used = sorted(per, key=lambda k: (k[0], k[1]))
    return used, {"items": len(g), "articles": len(used), "spares": len(arts) - len(used),
                  "shared": sum(1 for v in per.values() if v > 1), "same_file": same}


def read_corpus(paths: Paths, setup: Setup) -> Tuple[dict, List[dict], str]:
    """24-1's corpus: its manifest, the 15 done records = the manifest, every file of each
    re-hashed by 24-1's own verify_done, and 24-1's index manifest unchanged."""
    s = setup.s24b
    mp = paths.c24.manifest
    if not mp.is_file():
        raise LockFailure("LOCK 1", f"{mp.name} is missing on {OUTPUTS_VOLUME} (tables/)")
    raw = mp.read_bytes()
    man = json.loads(raw.decode("utf-8"))
    if man.get("step") != "24-1" or man.get("hf_revision") != s.hf_revision:
        raise LockFailure("LOCK 1", f"{mp.name} is not 24-1's manifest at the pinned commit")
    files = man.get("files") or {}
    if list(files) != list(s.files):
        raise LockFailure("LOCK 1", f"{mp.name} does not list exactly the {len(s.files)} files")
    records = []
    for name in s.files:
        try:
            rec = m24.verify_done(paths.c24, name)
        except m24.LockFailure as exc:
            raise LockFailure("LOCK 1", f"24-1's corpus: {exc.message}")
        if rec is None:
            raise LockFailure("LOCK 1", f"{name}: 24-1's done record is missing")
        want = files[name]
        if rec["files"]["raw"]["sha256"] != s.raw_pins[name]:
            raise LockFailure("LOCK 1", f"{name}: the raw file is not the corpus pin")
        if (any(rec["files"][k] != want.get(k) for k in ("raw", "passages", "tokens", "vocab"))
                or rec["rows"] != want.get("rows") or rec["passages"] != want.get("passages_count")
                or rec["tokens"] != want.get("tokens_count")):
            raise LockFailure("LOCK 1", f"{name}: the done record is not 24-1's manifest")
        records.append(rec)
    if (man.get("passages") != s.passages_total or man.get("articles") != s.articles_total
            or sum(r["passages"] for r in records) != s.passages_total
            or sum(r["rows"] for r in records) != s.articles_total):
        raise LockFailure("LOCK 1", f"{mp.name}'s counts are not 24-1's ({s.passages_total} "
                                    f"passages, {s.articles_total} articles)")
    old = paths.old_index / "MANIFEST.json"
    if not old.is_file() or json.loads(old.read_text(encoding="utf-8")) != man.get("index"):
        raise LockFailure("LOCK 1", f"24-1's index folder {OLD_INDEX}: MANIFEST.json is missing or "
                                    f"not 24-1's record")
    return man, records, sha256_bytes(raw)


def read_before(paths: Paths, setup: Setup, g: List[dict]) -> Tuple[Dict[str, str], dict]:
    """24-2's result on its pins: one CSV row per grounded qid, its counts its report's."""
    for name, pin in (setup.before_json, setup.before_csv):
        p = paths.tables / name
        if not p.is_file() or sha256_file(p) != pin:
            raise LockFailure("LOCK 1", f"{name} is missing or not 24-2's (pinned {pin[:8]}...)")
    doc = json.loads((paths.tables / setup.before_json[0]).read_text(encoding="utf-8"))
    with open(paths.tables / setup.before_csv[0], encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    status = {r["qid"]: r["status"] for r in rows}
    if len(status) != len(rows) or set(status) != {it["qid"] for it in g}:
        raise LockFailure("LOCK 1", f"{setup.before_csv[0]} does not hold v1.0's grounded qids")
    covered = sum(1 for v in status.values() if v == "covered")
    a = (doc.get("summary") or {}).get("all") or {}
    if (covered != setup.before_covered or a.get("covered") != covered
            or doc.get("grounded") != len(g) or a.get("items") != len(g)):
        raise LockFailure("LOCK 1", f"24-2's counts are not its report's ({setup.before_covered} "
                                    f"of {len(g)} covered)")
    if not (doc.get("rule") or {}).get("fires"):
        raise LockFailure("LOCK 1", "24-2's rule did not fire; 24-3 has nothing to add")
    return status, {"covered": covered, "items": len(g),
                    "share": covered / len(g) if g else 0.0}


# ------------------------------------------------------------------------------------
# The added file (24-3.D2, D3)
# ------------------------------------------------------------------------------------
MARKUP_STARTS = (("table", lambda s: bool(wiki.TABLE_RE.match(s))),
                 ("fence", lambda s: bool(wiki.FENCE_RE.match(s))),
                 ("list", lambda s: bool(wiki.LIST_RE.match(s))),
                 ("heading", lambda s: bool(wiki.HEADING_RE.match(s.strip()))))


def article_markdown(title: str, clean: dict) -> Tuple[str, Counter]:
    """T2's clean copy as section 4's markdown input. Line 1 is "# <title>". Each section
    starts with the heading lines of its path that differ from the previous section's (its
    own heading at least, so a repeated heading still starts a new section), at level 2 +
    depth; its sentences follow as one paragraph line."""
    lines = [f"# {title}"]
    c: Counter = Counter(titles=1)
    prev: List[str] = []
    for sec in clean.get("sections") or []:
        path = [str(h) for h in sec.get("path") or []]
        k = 0
        while k < min(len(prev), len(path)) and prev[k] == path[k]:
            k += 1
        if path and k == len(path):
            k -= 1
        for depth in range(k, len(path)):
            lines.append("#" * (depth + 2) + " " + path[depth])
            c["headings"] += 1
        para = " ".join(str(s) for s in sec.get("sentences") or [])
        para = para.replace("\r", " ").replace("\n", " ")
        for kind, hit in MARKUP_STARTS:
            if hit(para):
                c[f"starts_{kind}"] += 1
                break
        lines.append(para)
        c["paragraphs"] += 1
        prev = path
    return "\n".join(lines), c


def added_parquet(used: List[Tuple[str, int]], arts: Dict[Tuple[str, int], dict]) -> Tuple[bytes, Counter]:
    """The 16th raw file: one row per used article, sorted by title, in FineWiki's columns.
    Written in memory, so its bytes (and sha256) are the same on every attempt."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols: Dict[str, list] = {n: [] for n, _ in ADDED_COLUMNS}
    counts: Counter = Counter()
    for key in used:
        a = arts[key]
        text, c = article_markdown(a["title"], a["clean"])
        counts.update(c)
        for n, v in (("page_id", int(a["pageid"])), ("title", a["title"]), ("text", text),
                     ("version", int(a["revision"])), ("date_modified", a["timestamp"])):
            cols[n].append(v)
    schema = pa.schema([(n, getattr(pa, t)()) for n, t in ADDED_COLUMNS])
    sink = pa.BufferOutputStream()
    pq.write_table(pa.table(cols, schema=schema), sink, compression="zstd")
    return sink.getvalue().to_pybytes(), counts


def build_added(paths: Paths, used, arts, pool_sha: str) -> Tuple[dict, Counter]:
    """The added file through 24-1's own shard_job: passages (src/corpus.py), term counts and
    the done record. Its record names T2's sources and pool.json's sha256, not FineWiki."""
    data, counts = added_parquet(used, arts)
    sha, size = sha256_bytes(data), len(data)
    done = paths.c24.done_file(ADDED)
    if done.exists():
        rec = json.loads(done.read_text(encoding="utf-8"))
        if rec.get("files", {}).get("raw", {}).get("sha256") != sha:
            raise LockFailure("RESUME", f"{ADDED} was finished earlier from other articles; "
                                        f"nothing was overwritten")

    def put(name: str, dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / name
        out.write_bytes(data)
        return out

    with names_set(m24, STEP=STEP, HF_REPO=ADDED_REPO, HF_REVISION=pool_sha):
        rec = m24.shard_job(paths.root, ADDED, size, sha, downloader=put)
    return rec, counts


# ------------------------------------------------------------------------------------
# LOCK 2, LOCK 6, the index, LOCK 5b
# ------------------------------------------------------------------------------------
def lock2(records: List[dict], rec: dict) -> Tuple[dict, dict]:
    """24-1's own format checks, on the added file alone and on all 16 files."""
    alone = m24.check_format([rec])
    every = m24.check_format(records + [rec])
    problems = ([f"the added file: {p}" for p in alone["problems"]]
                + [f"all {len(records) + 1} files: {p}" for p in every["problems"]])
    if problems:
        raise LockFailure("LOCK 2", "; ".join(problems))
    return alone, every


def coverage(paths: Paths, setup: Setup, g: List[dict], before: Dict[str, str]) -> Tuple[dict, List[OrderedDict]]:
    """24-2's measure on the added articles (the 16th file alone). An item is covered in the
    new corpus when one copy of its article covers it: FineWiki's (24-2's result) or the
    added one. Each copy is measured on its own: 24-2's code pools a title's passages in seq
    order, which would interleave two copies of one article."""
    s = replace(setup.s24b, files=(ADDED,))
    wanted = {m24b.title_key(it["source"]["title"]) for it in g}
    articles = m24b.scan_articles(paths.c24b, s, wanted)
    rows = m24b.measure(g, articles)
    summary = m24b.summarize(rows)
    either = {r["qid"] for r in rows if r["status"] == "covered" or before[r["qid"]] == "covered"}
    by_domain = OrderedDict()
    for dom in list(techqa.DOMAINS) + ["all"]:
        mine = [r for r in rows if dom == "all" or r["domain"] == dom]
        by_domain[dom] = OrderedDict([
            ("items", len(mine)),
            ("before", sum(1 for r in mine if before[r["qid"]] == "covered")),
            ("added", sum(1 for r in mine if r["status"] == "covered")),
            ("either", sum(1 for r in mine if r["qid"] in either))])
    n = len(rows)
    share = len(either) / n if n else 0.0
    out = OrderedDict([("added", summary), ("by_domain", by_domain), ("either", len(either)),
                       ("items", n), ("share", share), ("threshold", RULE_MIN),
                       ("passes", share >= RULE_MIN)])
    if not out["passes"]:
        raise _Lock6(out, rows)
    return out, rows


class _Lock6(LockFailure):
    """LOCK 6's failure, carrying its numbers for the report."""

    def __init__(self, out: dict, rows=None):
        super().__init__("LOCK 6", f"{out['either']} of {out['items']} items covered by one copy "
                                   f"({out['share']:.1%}), below the rule's {RULE_MIN:.0%}")
        self.out = out

    def __reduce__(self):
        return (_Lock6, (self.out,))


def build_index(paths: Paths, names: List[str], records: Dict[str, dict],
                log: Callable[[str], None]) -> dict:
    """24-1's own index_job (LOCKs 3, 4, 5) into the new folder (24-3.D4)."""
    with names_set(m24, INDEX_NAME=INDEX_NAME, STEP=STEP):
        out = m24.index_job(paths.root, names, records, log=log)
    if out["offsets"][-1] != sum(int(records[n]["passages"]) for n in names[:-1]):
        raise LockFailure("LOCK 4", "the added passages do not follow FineWiki's")
    return out


def lock5b_problems(res: dict) -> List[str]:
    problems = []
    if not res["tokens_equal"]:
        problems.append("the tokenizer differs from bm25s on the added passages")
    if res["recall10"] < m24.KNOWN_MIN:
        problems.append(f"recall@{m24.KNOWN_K} {res['recall10']:.3f} < {m24.KNOWN_MIN} on the "
                        f"added passages")
    return problems


def known_added(paths: Paths, setup: Setup, names: List[str], offsets: List[int],
                n_added: int) -> dict:
    """LOCK 5b: added passages drawn with the seed, each queried by its title and longest
    sentence (24-1's known_items) in the new index."""
    import bm25s

    rng = np.random.default_rng(SEED)
    rows = rng.choice(n_added, size=min(setup.added_known, n_added), replace=False)
    pids = sorted(int(offsets[-1]) + int(r) for r in rows)
    passages = m24.read_passages(paths.c24, names, offsets, pids)
    texts = [ret.index_text(passages[p]["title"], passages[p]["text"]) for p in sorted(passages)]
    tok = ret.Tokenizer()
    same = tok.tokens_many(texts) == ret.bm25s_reference_tokenize(texts)
    r = bm25s.BM25.load(str(paths.index), mmap=True, load_corpus=False, show_progress=False)
    res = m24.known_items(r, passages, tok)
    del r
    gc.collect()
    res["tokens_equal"] = bool(same)
    res["first_pid"] = int(offsets[-1])
    problems = lock5b_problems(res)
    if problems:
        raise LockFailure("LOCK 5b", "; ".join(problems))
    return res


# ------------------------------------------------------------------------------------
# The outputs and the run
# ------------------------------------------------------------------------------------
def write_once(path: Path, data: bytes) -> str:
    return m24b.write_once(path, data)


def manifest_doc(state: dict, csv_sha: str) -> OrderedDict:
    rec = state["added"]["record"]
    idx = state["index"]
    names = state["names"]
    offsets = idx["offsets"]
    sizes = [int(state["records"][n]["passages"]) for n in names]
    alone, every = state["lock2"]
    keep2 = ("rows", "passages", "title_share", "title_differs", "pipe_passages", "pipe_share",
             "words_min", "words_max", "words_p50", "words_mean", "articles_no_passage",
             "tables", "code_blocks", "headings", "list_items", "sentences", "tokens",
             "zero_token_passages", "latest_modified")
    return plain(OrderedDict([
        ("format", FORMAT), ("step", STEP), ("design", DESIGN),
        ("code", OrderedDict([(STEP24[0], STEP24[1]), (STEP24B[0], STEP24B[1]),
                              ("src/techqa_wiki.py", lf_sha256(Path(tw.__file__))),
                              ("passage_tokenizer_code_digest", m24.code_digest())])),
        ("inputs", OrderedDict([
            ("v1_manifest_sha256", state["v1_manifest_sha256"]),
            ("pool.sha256", state["sources"]["manifest_sha256"]),
            ("pool.json", state["sources"]["pool_sha256"]),
            (m24.MANIFEST_NAME, state["manifest24_sha256"]),
            (state["before_files"][0][0], state["before_files"][0][1]),
            (state["before_files"][1][0], state["before_files"][1][1])])),
        ("sources", OrderedDict([("pool_articles", state["sources"]["collected"]),
                                 ("grounded_items", state["mapping"]["items"]),
                                 ("articles_used", state["mapping"]["articles"]),
                                 ("articles_used_twice_or_more", state["mapping"]["shared"]),
                                 ("spares_left_out", state["mapping"]["spares"])])),
        ("added", OrderedDict([("name", ADDED), ("first_pid", offsets[-1]),
                               ("files", rec["files"]), ("rows", rec["rows"]),
                               ("passages", rec["passages"]), ("tokens", rec["tokens"]),
                               ("vocab", rec["vocab"]), ("markdown", dict(state["added"]["counts"])),
                               ("hf_repo", rec["hf_repo"]), ("hf_revision", rec["hf_revision"]),
                               ("settings_digest", rec["settings_digest"]),
                               ("code_digest", rec["code_digest"])])),
        ("lock2", OrderedDict([("added", OrderedDict((k, alone[k]) for k in keep2)),
                               ("all", OrderedDict((k, every[k]) for k in keep2))])),
        ("index", OrderedDict([
            ("dir", f"{CORPUS_VOLUME}:/{INDEX_NAME}"), ("manifest", idx["manifest"]),
            ("pid_offsets", [OrderedDict([("file", n), ("first_pid", o), ("passages", s)])
                             for n, o, s in zip(names, offsets, sizes)]),
            ("lock3", idx["lock3"]), ("lock3_sample_tokens_equal", idx["lock3_sample_tokens_equal"]),
            ("lock4", idx["lock4"]), ("lock5", idx["lock5"]), ("lock5b", state["lock5b"])])),
        ("coverage", OrderedDict([("before", state["before"]), ("added", state["lock6"]["added"]),
                                  ("by_domain", state["lock6"]["by_domain"]),
                                  ("either", state["lock6"]["either"]),
                                  ("share", state["lock6"]["share"]),
                                  ("threshold", RULE_MIN), ("passes", state["lock6"]["passes"])])),
        ("files", OrderedDict([(CSV_NAME, csv_sha)])),
    ]))


def run(root: Path, setup: Optional[Setup] = None, log: Callable[[str], None] = print) -> dict:
    """The whole step; the report is written whatever happens."""
    setup = setup or Setup()
    paths = Paths(root)
    t0 = time.time()
    state: dict = {"status": "INCOMPLETE", "failure": None, "written": [], "started": now_utc(),
                   "seconds_by": OrderedDict()}

    def lap(name: str, since: float) -> float:
        now = time.time()
        state["seconds_by"][name] = round(now - since, 1)
        return now

    try:
        t = t0
        g, notes = read_items(paths, setup)
        state["v1_notes"] = notes
        state["v1_manifest_sha256"] = setup.s24b.v1_manifest_sha256
        sources = read_sources(paths, setup)
        state["sources"] = {k: v for k, v in sources.items() if k != "arts"}
        used, mapping = map_items(g, sources["arts"])
        state["mapping"] = mapping
        man24, records, man24_sha = read_corpus(paths, setup)
        state["manifest24_sha256"] = man24_sha
        state["corpus"] = {"files": len(records), "passages": sum(r["passages"] for r in records),
                           "articles": sum(r["rows"] for r in records)}
        before, before_counts = read_before(paths, setup, g)
        state["before"] = before_counts
        state["before_files"] = [setup.before_json, setup.before_csv]
        state["lock1"] = "PASS"
        t = lap("lock1", t)

        rec, counts = build_added(paths, used, sources["arts"], sources["pool_sha256"])
        state["added"] = {"record": rec, "counts": counts, "resumed": bool(rec.get("resumed"))}
        t = lap("added", t)

        state["lock2"] = lock2(records, rec)
        try:
            state["lock6"], rows = coverage(paths, setup, g, before)
        except _Lock6 as exc:
            state["lock6"] = exc.out
            raise
        t = lap("lock6", t)

        names = list(setup.s24b.files) + [ADDED]
        recmap = OrderedDict((r["name"], r) for r in records + [rec])
        state["names"], state["records"] = names, recmap
        state["index"] = build_index(paths, names, recmap, log)
        t = lap("index", t)
        state["lock5b"] = known_added(paths, setup, names, state["index"]["offsets"],
                                      int(rec["passages"]))
        t = lap("lock5b", t)

        cb = m24b.csv_bytes(rows)
        jb = json_bytes(manifest_doc(state, sha256_bytes(cb)))
        for path, data in ((paths.json, jb), (paths.csv, cb)):
            state["written"].append((path, sha256_bytes(data), write_once(path, data)))
        state["status"] = "COMPLETE"
    except FAILURES as exc:
        state["failure"] = (exc.lock, exc.message)
    except Exception as exc:  # report the crash
        state["failure"] = ("ERROR", f"{type(exc).__name__}: {exc}")
        state["traceback"] = traceback.format_exc()
    state["seconds"] = round(time.time() - t0, 1)
    text = render_report(state, setup)
    paths.report.parent.mkdir(parents=True, exist_ok=True)
    paths.report.write_text(text, encoding="utf-8")
    log(text)
    locks = OrderedDict((k, lock_status(state, k)) for k in LOCK_ORDER)
    return {"status": state["status"], "failure": state["failure"], "locks": locks,
            "seconds": state["seconds"]}


# ------------------------------------------------------------------------------------
# The report (A6: counts and digests only)
# ------------------------------------------------------------------------------------
def lock_status(state: dict, lock: str) -> str:
    failure = state.get("failure")
    if failure and failure[0] == lock:
        return "FAIL"
    done = {"LOCK 1": bool(state.get("lock1")), "LOCK 2": bool(state.get("lock2")),
            "LOCK 6": bool(state.get("lock6")),
            "LOCK 3": bool(state.get("index")), "LOCK 4": bool(state.get("index")),
            "LOCK 5": bool(state.get("index")), "LOCK 5b": bool(state.get("lock5b"))}
    return "PASS" if done[lock] else "NOT RUN"


def _rule(title: str) -> List[str]:
    return ["", "-" * 78, f"  {title}", "-" * 78]


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def render_report(state: dict, setup: Setup) -> str:
    s24b = setup.s24b
    L = ["=" * 78,
         f"  TRIAGE - step {STEP}: techqa's source articles added to the corpus, and the new",
         "  index (Phase G; touches Phase T)",
         f"  {state['started']}   python {sys.version.split()[0]}", "=" * 78, "",
         "  Design: claude/step24c-design.md (24-3.D1-D7, approved by Ankur 2026-11-19).",
         "  The rule (step 24's design, section 8): 24-2 found fewer than 95% of v1.0's grounded",
         "  items covered, so their source articles, as T2 stored them, are added with",
         "  section 4's rules and the index is rebuilt.",
         f"  Code: 24-1 {STEP24[1][:16]}... and 24-2 {STEP24B[1][:16]}... imported (LF sha256 =",
         f"  the pins); src/techqa_wiki.py {lf_sha256(Path(tw.__file__))[:16]}...; passage and",
         f"  tokenizer code digest {m24.code_digest()[:16]}..."]

    # LOCK 1
    L += _rule("LOCK 1 - the inputs")
    L += state.get("v1_notes", [])
    src = state.get("sources")
    if src:
        L += [f"    T2's stored articles: pool.sha256 {src['manifest_sha256'][:16]}... lists "
              f"{src['listed']:,} files, each = its sha256",
              f"      pool.json {src['pool_sha256'][:16]}... (T7a's {setup.pool_prefix}...); "
              f"{src['collected']:,} articles collected,",
              "      each listed with pool.json's own sha256; every raw text = its raw_sha256,",
              "      every clean copy = clean_article(raw) (T2's L6, L7)"]
    mp = state.get("mapping")
    if mp:
        L += [f"    every grounded item's title and revision found: {mp['items']:,} items -> "
              f"{mp['articles']:,} articles",
              f"      spares left out {mp['spares']:,}; articles used by two or more items "
              f"{mp['shared']:,}; items whose",
              f"      generator names the same article file {mp['same_file']:,} of {mp['items']:,}"]
    if state.get("corpus"):
        c = state["corpus"]
        L += [f"    24-1's corpus: {m24.MANIFEST_NAME} {state['manifest24_sha256'][:16]}... (step "
              f"24-1, commit {s24b.hf_revision[:12]}...)",
              f"      the {c['files']} done records = the manifest; every raw, passage, token and "
              f"vocabulary",
              f"      file re-hashed = its record; {c['passages']:,} passages from "
              f"{c['articles']:,} articles",
              f"      24-1's index folder {OLD_INDEX}: MANIFEST.json = 24-1's record"]
    if state.get("before"):
        b = state["before"]
        L += [f"    24-2's result: {setup.before_json[0]} {setup.before_json[1][:8]}... and .csv "
              f"{setup.before_csv[1][:8]}... = the pins;",
              f"      covered {b['covered']:,} of {b['items']:,} ({_pct(b['share'])}); the rule fired"]
    L.append(f"    {lock_status(state, 'LOCK 1')}")

    # the added file
    L += _rule(f"THE ADDED FILE - {m24.CORPUS_NAME}/raw/{ADDED} (24-3.D1-D3)")
    ad = state.get("added")
    if ad:
        rec, c = ad["record"], ad["counts"]
        L += [f"    articles {rec['rows']:,}, one row each, sorted by title, in FineWiki's columns",
              f"    markdown: {c['titles']:,} title lines, {c['headings']:,} heading lines, "
              f"{c['paragraphs']:,} paragraphs (one per section)",
              f"    paragraphs that start like other markdown: table {c['starts_table']}, code fence "
              f"{c['starts_fence']}, list {c['starts_list']}, heading {c['starts_heading']}"]
        for key, label in (("raw", "raw"), ("passages", "passages"), ("tokens", "tokens"),
                           ("vocab", "vocabulary")):
            f = rec["files"][key]
            L.append(f"    {label:<11}{f['bytes']:>14,} bytes  {f['sha256']}")
        L += [f"    passages {rec['passages']:,} (ids from {s24b.passages_total:,}), "
              f"tokens {rec['tokens']:,}, vocabulary {rec['vocab']:,}",
              f"    its record names {ADDED_REPO} and pool.json's sha256"]
        if ad["resumed"]:
            L.append("    finished earlier: its files were re-hashed = its record (resumed)")
    else:
        L.append("    not built")

    # LOCK 2
    L += _rule("LOCK 2 - the text format (24-1's checks)")
    if state.get("lock2"):
        alone, every = state["lock2"]
        for label, st in (("the added file", alone), (f"all {len(s24b.files) + 1} files", every)):
            L += [f"    {label}: {st['passages']:,} passages from {st['rows']:,} articles; line 1 "
                  f"'# <title>' {st['title_share']:.4%}",
                  f"      table remnants {st['pipe_passages']:,} ({st['pipe_share']:.4%}); words per "
                  f"passage min {st['words_min']}, median {st['words_p50']}, max {st['words_max']};",
                  f"      articles without a passage {st['articles_no_passage']:,}"]
    L.append(f"    {lock_status(state, 'LOCK 2')}")

    # LOCK 6
    L += _rule("LOCK 6 - coverage: 24-2's measure on the new corpus (checked before the index)")
    l6 = state.get("lock6")
    if l6:
        L.append(f"    {'':<14}{'items':>8}{'before':>9}{'added copy':>12}{'either':>9}")
        for dom, r in l6["by_domain"].items():
            L.append(f"    {dom:<14}{r['items']:>8,}{r['before']:>9,}{r['added']:>12,}{r['either']:>9,}")
        a = l6["added"]["all"]
        L += [f"    the added copy: covered {a['covered']:,}, partial {a['partial']:,}, absent "
              f"{a['absent']:,}, not found {a['not_found']:,}, no 5-grams {a['no_grams']:,};",
              f"      gold answer in the added article {a['answer_in_article']:,}",
              f"    covered by one copy: {l6['either']:,} of {l6['items']:,} = {_pct(l6['share'])} "
              f"(needs >= {RULE_MIN:.0%})"]
    L.append(f"    {lock_status(state, 'LOCK 6')}")

    idx = state.get("index")
    yes = lambda ok: "yes" if ok else "NO"
    L += _rule("LOCK 3 - our builder against bm25s, on real passages (24-1's)")
    if idx:
        l3 = idx["lock3"]
        L += [f"    tokenizer = bm25s's on the first {l3['texts']:,} passages and the "
              f"{idx['lock5']['n']:,} sampled: {yes(l3['tokens_equal'] and idx['lock3_sample_tokens_equal'])}",
              f"    {l3['parts']} parts against bm25s's index(): the same {l3['vocab']:,} tokens "
              f"{yes(l3['same_vocab'])}; all {l3['nnz']:,} entries {yes(l3['matrix_equal'])};",
              f"      {l3['queries']} queries {yes(l3['scores_equal'])}"]
    L.append(f"    {lock_status(state, 'LOCK 3')}")
    L += _rule("LOCK 4 - the saved index (24-1's)")
    if idx:
        l4, man = idx["lock4"], idx["manifest"]
        L += [f"    documents N = passages: {l4['num_docs']:,}; vocabulary {l4['terms']:,}, nnz "
              f"{l4['nnz']:,}, avgdl {man['avgdl']:.4f}",
              "    indptr, column order, scores and params (k1 0.9, b 0.4, lucene) checked;",
              f"    loaded with bm25s (mmap): yes{'' if idx['built'] else ' (built earlier; its manifest re-verified)'}"]
    L.append(f"    {lock_status(state, 'LOCK 4')}")
    L += _rule(f"LOCK 5 - known items (24-1's {m24.KNOWN_ITEMS:,} random passages; seed {SEED})")
    if idx:
        l5 = idx["lock5"]
        L.append(f"    recall@1 {l5['recall1']:.3f}   recall@{m24.KNOWN_K} {l5['recall10']:.3f} "
                 f"(needs >= {m24.KNOWN_MIN})   recall@100 {l5['recall100']:.3f}")
    L.append(f"    {lock_status(state, 'LOCK 5')}")
    L += _rule(f"LOCK 5b - known items among the added passages ({setup.added_known:,}; seed {SEED})")
    l5b = state.get("lock5b")
    if l5b:
        L += [f"    tokenizer = bm25s's on them: {yes(l5b['tokens_equal'])}",
              f"    recall@1 {l5b['recall1']:.3f}   recall@{m24.KNOWN_K} {l5b['recall10']:.3f} "
              f"(needs >= {m24.KNOWN_MIN})   recall@100 {l5b['recall100']:.3f}; worst rank "
              f"{l5b['max_rank']:,}"]
    L.append(f"    {lock_status(state, 'LOCK 5b')}")

    if idx:
        man = idx["manifest"]
        first = idx["offsets"][-1]
        L += _rule(f"THE NEW INDEX - {CORPUS_VOLUME}:/{INDEX_NAME}")
        L += [f"    passages {man['num_docs']:,}: FineWiki's ids 0 - {first - 1:,}, the added ones "
              f"{first:,} - {man['num_docs'] - 1:,}",
              f"    {'built in ' + format(idx['seconds']['build'] / 60, '.1f') + ' min' if idx['built'] else 'built earlier; its manifest re-verified'}; "
              f"manifest step {man.get('step')}"]
        for name, info in man["files"].items():
            L.append(f"    {name:<26}{info['bytes']:>15,}  {info['sha256']}")
        L.append(f"    24-1's {OLD_INDEX} is not written by this step")

    L += _rule("PHASE T (Ankur's rule: flag every Phase G step that touches Phase T)")
    L += ["    - Read: v1.0 (frozen) and T2's stored source articles (the dataset chat's files,",
          "      on their own manifest). No T6d, T11 or T12 file was read; the T6d retest is",
          "      not affected.",
          "    - Printed: counts and digests only (A6). No retrieval for any question and no",
          "      detection number: step 25 onward wait for T14 (R1)."]

    L += _rule("WRITTEN")
    if ad:
        L.append(f"    {CORPUS_VOLUME}:/{m24.CORPUS_NAME}/{{raw,passages,tokens,done}}/"
                 f"{ADDED[:-len('.parquet')]}.*")
    if idx:
        L.append(f"    {CORPUS_VOLUME}:/{INDEX_NAME}/ (the files above, settings, pid offsets, MANIFEST.json)")
    for path, sha, how in state.get("written", []):
        L.append(f"    {sha}  tables/{Path(path).name}  ({how})")
    if state["seconds_by"]:
        L.append("    minutes: " + ", ".join(f"{k} {v / 60:.1f}" for k, v in state["seconds_by"].items()))
    L.append(f"    wall clock {state.get('seconds', 0) / 60:.1f} min")
    L.append("    A6: counts and digests only - no title, question, answer, qid, file name or passage.")

    L += ["", "=" * 78]
    if state["status"] == "COMPLETE":
        L.append(f"  RESULT: PASS - STEP {STEP} COMPLETE. The new index is ready for step 25. "
                 f"Send this report to Claude.")
    else:
        lock, msg = state["failure"] or ("ERROR", "unknown")
        L.append(f"  RESULT: FAIL at {lock} - {msg}")
        L.append("  Nothing was marked complete (no table written). Send this report to Claude.")
        if state.get("traceback"):
            L += ["", state["traceback"]]
    L += ["", f"  Fetch this report:  {GET_CMD}", "=" * 78]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------
# Modal: the app, one container (24-1's index stage) and the entry point
# ------------------------------------------------------------------------------------
if modal is not None:
    _image = (
        modal.Image.debian_slim(python_version=PYTHON_VERSION)
        .pip_install(*PIP_PINS)
        .env({"DISABLE_TQDM": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
        .add_local_dir(str(CODE_ROOT / "src"), remote_path=f"{REMOTE_ROOT}/src",
                       ignore=["**/__pycache__/**", "**/*.pyc"])
        .add_local_file(str(CODE_ROOT / "scripts" / STEP24[0]),
                        remote_path=f"{REMOTE_ROOT}/scripts/{STEP24[0]}")
        .add_local_file(str(CODE_ROOT / "scripts" / STEP24B[0]),
                        remote_path=f"{REMOTE_ROOT}/scripts/{STEP24B[0]}")
    )
    try:
        _corpus_vol = modal.Volume.from_name(CORPUS_VOLUME, version=2)
    except TypeError as _exc:  # pragma: no cover
        raise SystemExit("This Modal client is too old for v2 Volumes. Run: pip install -U modal") from _exc
    _data_vol = modal.Volume.from_name(DATA_VOLUME)
    _outputs_vol = modal.Volume.from_name(OUTPUTS_VOLUME)
    app = modal.App(APP_NAME, image=_image)

    @app.function(cpu=4.0, memory=65536, timeout=8 * 3600,
                  volumes={f"{REMOTE_ROOT}/{m24.CORPUS_DIR}": _corpus_vol,
                           f"{REMOTE_ROOT}/data": _data_vol,
                           f"{REMOTE_ROOT}/outputs": _outputs_vol},
                  retries=modal.Retries(max_retries=1, initial_delay=60.0))
    def rebuild_remote() -> dict:
        try:
            return run(Path(REMOTE_ROOT))
        finally:
            _corpus_vol.commit()
            _outputs_vol.commit()

    @app.local_entrypoint()
    def main() -> None:
        print(f"Step {STEP} on Modal (app {APP_NAME}), about 1-1.5 hours. The run continues if "
              f"this terminal disconnects (use --detach).")
        summary = rebuild_remote.remote()
        print(f"\nStep {STEP} {summary['status']}"
              + (f" at {summary['failure'][0]}" if summary["failure"] else ""))
        print(f"Fetch the report:\n    {GET_CMD}")


# ------------------------------------------------------------------------------------
# --test: 24-1 on its own synthetic FineWiki, 24-2 on it, and invented T2 sources
# ------------------------------------------------------------------------------------
SECRET = "SECRETQ"
_DOMS = (("physics", "phy"), ("biology", "bio"), ("programming", "prog"))


def _words(rng, n=700) -> List[str]:
    out = set()
    while len(out) < n:
        out.add("".join(rng.choice(list("bcdfghjklmnpqrstvwz"), int(rng.integers(4, 9)))) + "o")
    return sorted(out)


def _sent(rng, vocab, n=None) -> str:
    ws = list(rng.choice(vocab, int(n or rng.integers(9, 22))))
    return ws[0].capitalize() + " " + " ".join(ws[1:]) + "."


class _World:
    """24-1's synthetic FineWiki run through 24-1 itself; T2-style stored articles (raw text,
    clean_article, pool.json, pool.sha256); a v1.0 whose grounded items use them; and 24-2's
    own run on it all. Items are covered by the added copy, by FineWiki's, or by both."""

    SMALL = dict(KNOWN_ITEMS=150, EXACT_PASSAGES=300, EXACT_QUERIES=30)

    def __init__(self, base: Path, n_per_domain: int = 5):
        import pyarrow.parquet as pq

        self.base = Path(base)
        self.fx = m24._Fixture(self.base / "fw", n_files=3, n_articles=50)
        self.root = self.fx.root
        self.paths = Paths(self.root)
        with m24._patched(FILES=self.fx.names, **self.SMALL):
            s = m24.run_local(self.root, self.fx.listing, self.fx.downloader)
        assert s["status"] == "COMPLETE", s
        man = json.loads(self.paths.c24.manifest.read_text())
        self.fw: Dict[str, dict] = OrderedDict()     # FineWiki title -> page id, passages
        for name in self.fx.names:
            t = pq.read_table(self.paths.c24.passage_file(name)).to_pydict()
            for pid, title, text in zip(t["page_id"], t["title"], t["text"]):
                self.fw.setdefault(title, {"page_id": pid, "texts": []})["texts"].append(text)
        rng = np.random.default_rng(11)
        self.vocab = _words(rng)
        self.n_per_domain = n_per_domain
        self.make_articles(rng)
        self.write_sources()
        self.make_items(rng)
        self.write_v1()
        self.s24b = m24b.Setup(
            v1_manifest_sha256=self.v1_sha, v1_spec=self.spec, grounded=self.n_grounded,
            hf_revision=m24.HF_REVISION, files=self.fx.names,
            raw_pins=OrderedDict((n, self.fx.listing[n][1]) for n in self.fx.names),
            passages_total=man["passages"], articles_total=man["articles"],
            known_n=12, known_groups=3, known_per_group=8)
        out = m24b.run(self.root, self.s24b, log=lambda s: None)
        assert out["status"] == "COMPLETE" and out["fires"], self.paths.c24b.report.read_text()
        self.setup = self.make_setup()

    # ---- the stored articles ----
    def raw_text(self, rng, extra: Optional[str] = None) -> str:
        lead = " ".join(_sent(rng, self.vocab) for _ in range(3))
        out = [lead, "", "== Overview ==", " ".join(_sent(rng, self.vocab) for _ in range(4)),
               "=== Details ===", " ".join(_sent(rng, self.vocab) for _ in range(3)),
               "{\\displaystyle x} is " + _sent(rng, self.vocab).lower()]
        if extra:
            out += ["== History ==", extra]
        out += ["== Uses ==", " ".join(_sent(rng, self.vocab) for _ in range(5)),
                "== See also ==", "Something else", "== References ==", "A reference. Another one."]
        return "\n".join(out)

    def make_articles(self, rng) -> None:
        fw_titles = list(self.fw)
        self.arts: List[dict] = []
        k = 0
        for dom, _p in _DOMS:
            for rank in range(self.n_per_domain + 1):            # the last one is a spare
                k += 1
                shared = k % 3 == 1                              # same title as a FineWiki article
                title = fw_titles[k * 7 % len(fw_titles)] if shared else f"Stored {dom} {rank} Q{k}"
                extra = None
                if k % 6 == 4:                                   # both copies hold this text
                    extra = self.fw[title]["texts"][0]
                art = {"domain": dom, "rank": rank, "title": title,
                       "pageid": int(self.fw[title]["page_id"]) if shared else 900000 + k,
                       "revision": 1_300_000_000 + k,
                       "timestamp": f"2026-10-{1 + k % 27:02d}T10:00:00Z",
                       "raw": self.raw_text(rng, extra), "spare": rank == self.n_per_domain,
                       "shared": shared, "both": extra is not None}
                self.arts.append(art)

    def art_json(self, a: dict) -> bytes:
        clean = a.get("clean_override") or tw.clean_article(a["raw"])
        doc = {"format": ARTICLE_FORMAT, "domain": a["domain"], "rank": a["rank"],
               "title_listed": a["title"], "title": a.get("title_override", a["title"]),
               "pageid": a["pageid"], "revision": a["revision"], "timestamp": a["timestamp"],
               "redirected_from": None, "retrieved": "2026-10-20",
               "url": tw.canonical_url(a["title"]), "permalink": tw.permalink(a["title"], a["revision"]),
               "license": "CC BY-SA 4.0", "raw_sha256": a.get("raw_sha_override") or sha256_bytes(a["raw"].encode("utf-8")),
               "raw": a["raw"], "clean": clean}
        return (json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")

    def write_sources(self) -> None:
        src = self.paths.sources
        (src / "articles").mkdir(parents=True, exist_ok=True)
        domains = OrderedDict()
        files = []
        for a in self.arts:
            stem = tw.slug(a["title"])[:80].rstrip(".-_") or "article"
            a["file"] = f"{a['domain']}/r{a['rank']:04d}_{stem}.json"
            data = self.art_json(a)
            p = src / "articles" / a["file"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            files.append(a["file"])
            entries = domains.setdefault(a["domain"], {"frame_size": 99, "target": self.n_per_domain + 1,
                                                       "entries": []})["entries"]
            entries.append({"rank": a["rank"], "title_listed": a["title"], "page": "P", "path": "x",
                            "status": "collected", "title": a["title"], "revision": a["revision"],
                            "file": a["file"], "sha256": sha256_bytes(data), "sentences": 9,
                            "formula_sentences": 1})
        domains["physics"]["entries"].append({"rank": 99, "title_listed": "Skipped", "page": "P",
                                              "path": "x", "status": "skipped", "reason": "too short"})
        domains["biology"]["entries"].append({"rank": 98, "title_listed": "Other", "page": "P",
                                              "path": "x", "status": "stopped", "file": "x.json",
                                              "sha256": "0" * 64})
        pool = {"format": POOL_FORMAT, "map_sha256": "m", "frame_sha256": "f", "seed": "s",
                "clean_rules": tw.CLEAN_RULES, "license": "CC BY-SA 4.0", "domains": domains}
        (src / "pool.json").write_bytes(json.dumps(pool, indent=1).encode("utf-8"))
        for extra in ("frame_map.json", "frame_map_t7.json", "frame_snapshot.json"):
            (src / extra).write_text('{"x": 1}\n', encoding="utf-8")
        self.write_manifest()

    def write_manifest(self, extra_lines: Sequence[str] = ()) -> None:
        src = self.paths.sources
        rels = [f"{SOURCES}/{n}" for n in ("frame_map.json", "frame_map_t7.json",
                                            "frame_snapshot.json", "pool.json")]
        rels += [f"{SOURCES}/articles/{a['file']}" for a in self.arts]
        lines = [f"{sha256_file(self.root / r)}  {r}" for r in rels] + list(extra_lines)
        (src / "pool.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def rewrite_article(self, i: int, **changes) -> None:
        """Change one stored article and keep pool.json and pool.sha256 consistent."""
        a = self.arts[i]
        a.update(changes)
        data = self.art_json(a)
        (self.paths.articles / a["file"]).write_bytes(data)
        pool = json.loads(self.paths.pool.read_text(encoding="utf-8"))
        for e in pool["domains"][a["domain"]]["entries"]:
            if e.get("file") == a["file"]:
                e["sha256"] = sha256_bytes(data)
        self.paths.pool.write_bytes(json.dumps(pool, indent=1).encode("utf-8"))
        self.write_manifest()
        self.setup = replace(self.setup, pool_prefix=sha256_file(self.paths.pool)[:8])

    # ---- v1.0 ----
    def make_items(self, rng) -> None:
        self.items: List[dict] = []
        self.expect: Dict[str, Tuple[str, str]] = {}          # qid -> (added status, before status)
        n = 0
        for a in self.arts:
            if a["spare"]:
                continue
            clean = tw.clean_article(a["raw"])
            sents = [s for sec in clean["sections"] for s in sec["sentences"]]
            dom, prefix = next(d for d in _DOMS if d[0] == a["domain"])
            kinds = ["added"]
            if a["both"]:
                kinds = ["both"]
            elif a["shared"] and n % 2 == 0:
                kinds = ["fw_only"]
            if n == 1:
                kinds.append("added")                        # a second item on one article
            for kind in kinds:
                n += 1
                if kind in ("both", "fw_only"):
                    passage = " ".join(self.fw[a["title"]]["texts"][0].split()[:24])
                else:
                    passage = " ".join(sents[1:3])
                qid = f"{prefix}_{60000 + n}"
                golds = [passage.split()[3].strip(".,").lower()]
                self.items.append({
                    "qid": qid, "domain": dom, "question": f"{SECRET} {n}?", "gold_answers": golds,
                    "source": {"kind": "grounded", "title": a["title"], "url": "u", "license": "l",
                               "passage": passage, "revision": a["revision"], "accessed": "d"},
                    "generator": {"method": "m", "params": {"article": a["file"], "rank": a["rank"]}}})
                before = "covered" if kind in ("both", "fw_only") else ("absent" if a["shared"] else "not_found")
                self.expect[qid] = ("covered" if kind != "fw_only" else "absent", before)
        self.n_grounded = len(self.items)
        for j in range(3):
            self.items.append({"qid": f"phy_{70000 + j}", "domain": "physics", "question": f"{SECRET} c{j}?",
                               "gold_answers": ["12"], "source": {"kind": "computed"}})

    def write_v1(self, items: Optional[List[dict]] = None) -> None:
        its = items if items is not None else self.items
        d = self.paths.c24b.techqa / "v1.0"
        d.mkdir(parents=True, exist_ok=True)
        f = self.paths.c24b.techqa / m24b.V1_FILE
        f.write_text("".join(json.dumps(it) + "\n" for it in its), encoding="utf-8")
        (d / "MANIFEST.sha256").write_text(f"{sha256_file(f)}  {f.name}\n", encoding="utf-8")
        self.v1_sha = sha256_file(d / "MANIFEST.sha256")
        self.spec = {"split": "v1.0", "manifest": "v1.0/MANIFEST.sha256", "manifest_sha256": self.v1_sha,
                     "counts": dict(Counter(techqa.DATASET_PREFIX + it["domain"] for it in its)),
                     "counts_by_kind": dict(Counter(it["source"]["kind"] for it in its)),
                     "total": len(its), "upload": "v1.0"}

    def make_setup(self) -> Setup:
        t = self.paths.tables
        doc = json.loads((t / BEFORE_JSON[0]).read_text())
        return Setup(s24b=self.s24b, pool_prefix=sha256_file(self.paths.pool)[:8],
                     pool_articles=len(self.arts),
                     before_json=(BEFORE_JSON[0], sha256_file(t / BEFORE_JSON[0])),
                     before_csv=(BEFORE_CSV[0], sha256_file(t / BEFORE_CSV[0])),
                     before_covered=doc["summary"]["all"]["covered"], added_known=12)

    def run(self, setup: Optional[Setup] = None) -> dict:
        with m24._patched(FILES=self.fx.names, **self.SMALL):
            return run(self.root, setup or self.setup, log=lambda s: None)

    def report(self) -> str:
        return self.paths.report.read_text(encoding="utf-8")

    def tree(self, *parts) -> Dict[str, str]:
        base = self.root.joinpath(*parts)
        return {str(p.relative_to(base)): sha256_file(p) for p in sorted(base.rglob("*")) if p.is_file()}


class TestParts(unittest.TestCase):

    def test_markdown(self):
        five = "has five words in it."
        clean = {"sections": [
            {"path": [], "sentences": [f"Lead one {five}", f"Lead two {five}"]},
            {"path": ["A", "B"], "sentences": [f"Under b {five}"]},     # A's own body was empty
            {"path": ["A", "C"], "sentences": [f"Under c {five}"]},
            {"path": ["A"], "sentences": [f"A again {five}"]},        # a second "== A ==" section
            {"path": ["D"], "sentences": [f"Dee one {five}", f"Dee\ntwo {five}"]},
            {"path": ["D"], "sentences": [f"Dee repeated {five}"]},
            {"path": ["D", "E", "F"], "sentences": [f"Deep {five}"]}]}
        text, c = article_markdown("My Title", clean)
        self.assertEqual(text.split("\n"), [
            "# My Title", f"Lead one {five} Lead two {five}", "## A", "### B", f"Under b {five}",
            "### C", f"Under c {five}", "## A", f"A again {five}", "## D",
            f"Dee one {five} Dee two {five}", "## D", f"Dee repeated {five}", "### E", "#### F",
            f"Deep {five}"])
        self.assertEqual((c["titles"], c["headings"], c["paragraphs"]), (1, 8, 7))
        self.assertEqual(sum(v for k, v in c.items() if k.startswith("starts_")), 0)
        passages, counts = wiki.make_passages(text, "My Title")
        self.assertEqual([p["section"] for p in passages],
                         ["", "A > B", "A > C", "A", "D", "D", "D > E > F"])
        self.assertEqual([p["text"] for p in passages][:2],
                         [f"Lead one {five} Lead two {five}", f"Under b {five}"])
        self.assertEqual((counts["title_line"], counts["title_line_differs"]), (1, 0))
        self.assertEqual(article_markdown("T", {"sections": []})[0], "# T")

    def test_markup_starts(self):
        clean = {"sections": [{"path": [], "sentences": ["| a | b | c d e f g."]},
                              {"path": ["S1"], "sentences": ["- item one two three four."]},
                              {"path": ["S2"], "sentences": ["1. First thing here and there."]},
                              {"path": ["S3"], "sentences": ["# Hash heading words here now."]},
                              {"path": ["S4"], "sentences": ["```code fence here and more."]},
                              {"path": ["S5"], "sentences": ["Plain prose, nothing odd here."]}]}
        _text, c = article_markdown("T", clean)
        self.assertEqual((c["starts_table"], c["starts_list"], c["starts_heading"], c["starts_fence"]),
                         (1, 2, 1, 1))

    def test_parquet_is_deterministic(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        arts = OrderedDict()
        for i, t in enumerate(["Zeta", "Alpha", "Mid"]):
            arts[(t, 10 + i)] = {"title": t, "revision": 10 + i, "pageid": 5 + i,
                                 "timestamp": f"2026-10-0{i + 1}T00:00:00Z", "file": f"x/{t}.json",
                                 "clean": {"sections": [{"path": [], "sentences": [f"{t} is a thing."]}]}}
        used = sorted(arts, key=lambda k: (k[0], k[1]))
        a, ca = added_parquet(used, arts)
        b, _cb = added_parquet(used, arts)
        self.assertEqual(a, b)
        t = pq.read_table(pa.BufferReader(a))
        self.assertEqual([(f.name, str(f.type)) for f in t.schema],
                         [("page_id", "int64"), ("title", "string"), ("text", "string"),
                          ("version", "int64"), ("date_modified", "string")])
        self.assertEqual(t.column("title").to_pylist(), ["Alpha", "Mid", "Zeta"])
        self.assertEqual(t.column("page_id").to_pylist(), [6, 7, 5])
        self.assertEqual(t.column("version").to_pylist(), [11, 12, 10])
        self.assertEqual(t.column("text").to_pylist()[0], "# Alpha\nAlpha is a thing.")
        self.assertEqual(t.column("date_modified").to_pylist()[0], "2026-10-02T00:00:00Z")
        self.assertEqual(tuple(n for n, _ in ADDED_COLUMNS), m24.COLUMNS)
        self.assertEqual(ca["titles"], 3)

    def test_map_items(self):
        arts = OrderedDict([(("A", 1), {"file": "p/a.json"}), (("B", 2), {"file": "p/b.json"}),
                            (("C", 3), {"file": "p/c.json"})])
        g = [{"qid": "q1", "source": {"title": "B", "revision": 2},
              "generator": {"params": {"article": "p/b.json"}}},
             {"qid": "q2", "source": {"title": "A", "revision": 1}},
             {"qid": "q3", "source": {"title": "B", "revision": 2},
              "generator": {"params": {"article": "p/other.json"}}}]
        used, m = map_items(g, arts)
        self.assertEqual(used, [("A", 1), ("B", 2)])
        self.assertEqual(m, {"items": 3, "articles": 2, "spares": 1, "shared": 1, "same_file": 1})
        for bad in ({"title": "B", "revision": 3}, {"title": "b", "revision": 2},
                    {"title": "B", "revision": "2"}):
            with self.assertRaises(LockFailure) as cm:
                map_items(g + [{"qid": "q4", "source": bad}], arts)
            self.assertEqual(cm.exception.lock, "LOCK 1")
            self.assertIn("1 grounded item(s) whose title and revision match no", cm.exception.message)

    def test_lock5b_rule(self):
        ok = {"tokens_equal": True, "recall10": m24.KNOWN_MIN}
        self.assertEqual(lock5b_problems(ok), [])
        self.assertEqual(len(lock5b_problems(dict(ok, recall10=m24.KNOWN_MIN - 0.001))), 1)
        self.assertEqual(len(lock5b_problems(dict(ok, tokens_equal=False))), 1)

    def test_pins_and_constants(self):
        for name, pin in (STEP24, STEP24B):
            self.assertEqual(lf_sha256(CODE_ROOT / "scripts" / name), pin)
        self.assertEqual(m24.INDEX_NAME, "bm25_finewiki_en")
        self.assertEqual(OLD_INDEX, "bm25_finewiki_en")
        self.assertNotEqual(INDEX_NAME, OLD_INDEX)
        self.assertEqual(m24.STEP, "24-1")
        self.assertEqual(FIRST_PID, 44_284_392)
        self.assertNotIn(ADDED, m24.FILES)
        self.assertEqual(tuple(m24b.FILES), tuple(m24.FILES))
        self.assertEqual(PIP_PINS, m24.PIP_PINS)
        self.assertEqual((POOL_SHA256_PREFIX, POOL_ARTICLES, BEFORE_COVERED, ADDED_KNOWN, RULE_MIN),
                         ("75a8a2b4", 1356, 1013, 200, 0.95))
        self.assertEqual(hashlib.sha256((BEFORE_JSON[1] + BEFORE_CSV[1]).encode()).hexdigest()[:16],
                         BEFORE_DIGEST)
        self.assertEqual((BEFORE_JSON[0], BEFORE_CSV[0]), (m24b.JSON_NAME, m24b.CSV_NAME))
        self.assertEqual(SOURCES, "data/techqa/sources")
        self.assertEqual(SOURCES, "data/" + UPLOAD_CMD.split()[-1])
        self.assertEqual(UPLOAD_CMD.split()[-3:-1], [DATA_VOLUME, "data\\techqa\\sources"])
        self.assertEqual(SEED, 20260909)
        self.assertEqual(Setup().s24b.grounded, 1279)
        if modal is None:
            self.assertNotIn("modal", sys.modules)
        with self.assertRaises(SystemExit):
            load_pinned("bad_pin_24c", CODE_ROOT / "scripts" / STEP24[0], "0" * 64)
        if modal is not None:
            self.assertIs(sys.modules.get("modal"), modal)
            self.assertIsInstance(app, modal.App)
            self.assertTrue(hasattr(rebuild_remote, "remote"))

    def test_names_set(self):
        with names_set(m24, INDEX_NAME="x", STEP="y"):
            self.assertEqual((m24.INDEX_NAME, m24.STEP), ("x", "y"))
            self.assertEqual(m24.Paths(Path("/r")).index, Path("/r") / "corpus" / "x")
        self.assertEqual((m24.INDEX_NAME, m24.STEP), ("bm25_finewiki_en", "24-1"))
        with self.assertRaises(ZeroDivisionError):
            with names_set(m24, STEP="z"):
                1 / 0
        self.assertEqual(m24.STEP, "24-1")


class TestRun(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="t24c_"))
        self.w = _World(self.tmp)

    def tearDown(self):
        gc.collect()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def assert_failed(self, out, lock, text):
        self.assertEqual(out["status"], "INCOMPLETE")
        self.assertEqual(out["failure"][0], lock, out)
        self.assertIn(text, out["failure"][1])
        self.assertIn(f"RESULT: FAIL at {lock}", self.w.report())
        self.assertFalse(self.w.paths.json.exists() or self.w.paths.csv.exists())

    def test_pass_and_rerun(self):
        import bm25s
        import pyarrow.parquet as pq

        w = self.w
        old_index, fw = w.tree("corpus", OLD_INDEX), w.tree("corpus", m24.CORPUS_NAME)
        out = w.run()
        rep = w.report()
        self.assertEqual(out["status"], "COMPLETE", rep)
        self.assertEqual(list(out["locks"].values()), ["PASS"] * 7)
        self.assertIn("RESULT: PASS - STEP 24-3 COMPLETE", rep)
        # nothing certified moved
        self.assertEqual(w.tree("corpus", OLD_INDEX), old_index)
        now = w.tree("corpus", m24.CORPUS_NAME)
        self.assertEqual({k: v for k, v in now.items() if "techqa_sources" not in k}, fw)
        self.assertEqual(sorted(k for k in now if "techqa_sources" in k),
                         sorted(["raw/techqa_sources.parquet", "passages/techqa_sources.parquet",
                                 "tokens/techqa_sources.npz", "tokens/techqa_sources.vocab.txt",
                                 "done/techqa_sources.json"]))
        # the added file: the used articles once each, no spare, their page ids and revisions
        p = pq.read_table(w.paths.c24.passage_file(ADDED)).to_pydict()
        used = [a for a in w.arts if not a["spare"]]
        self.assertEqual(set(p["title"]), {a["title"] for a in used})
        self.assertEqual({(t, pid, rev) for t, pid, rev in zip(p["title"], p["page_id"], p["rev"])},
                         {(a["title"], a["pageid"], a["revision"]) for a in used})
        self.assertIn("Overview > Details", set(p["section"]))
        self.assertNotIn("See also", " ".join(p["section"]))
        raw = pq.read_table(w.paths.c24.raw_file(ADDED)).to_pydict()
        self.assertEqual(raw["title"], sorted(raw["title"]))
        self.assertEqual(len(raw["title"]), len(used))
        rec = json.loads(w.paths.c24.done_file(ADDED).read_text())
        self.assertEqual((rec["step"], rec["hf_repo"]), ("24-3", ADDED_REPO))
        self.assertEqual(rec["hf_revision"], sha256_file(w.paths.pool))
        # the new index: 24-1's code, the added passages after FineWiki's, found by their text
        man = json.loads((w.paths.index / "MANIFEST.json").read_text())
        fw_total = w.s24b.passages_total
        self.assertEqual((man["step"], man["num_docs"]), ("24-3", fw_total + len(p["title"])))
        offs = json.loads((w.paths.index / "pid_offsets.json").read_text())
        self.assertEqual([o["file"] for o in offs], list(w.fx.names) + [ADDED])
        self.assertEqual(offs[-1]["first_pid"], fw_total)
        st = json.loads((w.paths.index / "retrieval_settings.json").read_text())
        self.assertEqual(st["inputs"][ADDED]["passages"], rec["files"]["passages"]["sha256"])
        r = bm25s.BM25.load(str(w.paths.index), mmap=True, load_corpus=False, show_progress=False)
        for row in (0, len(p["title"]) - 1):
            q = ret.Tokenizer().tokens(ret.index_text(p["title"][row], p["text"][row]))
            self.assertEqual(int(np.argmax(r.get_scores(q))), fw_total + row)
        del r
        # the tables
        doc = json.loads(w.paths.json.read_text())
        self.assertEqual(doc["coverage"]["either"], w.n_grounded)
        self.assertEqual(doc["coverage"]["share"], 1.0)
        self.assertEqual(doc["added"]["first_pid"], fw_total)
        self.assertEqual(doc["sources"]["articles_used"], len(used))
        self.assertEqual(doc["sources"]["articles_used_twice_or_more"], 1)
        self.assertEqual(doc["sources"]["spares_left_out"], len(_DOMS))
        self.assertEqual(doc["files"][CSV_NAME], sha256_file(w.paths.csv))
        self.assertEqual(doc["index"]["manifest"], man)
        self.assertEqual(doc["index"]["lock5b"]["n"], 12)
        self.assertEqual(doc["index"]["lock5b"]["recall10"], 1.0)
        self.assertEqual(doc["inputs"]["pool.json"], sha256_file(w.paths.pool))
        with open(w.paths.csv, encoding="utf-8", newline="") as fh:
            rows = {r["qid"]: r for r in csv.DictReader(fh)}
        self.assertEqual(list(next(iter(rows.values()))), list(m24b.CSV_KEYS))
        self.assertEqual({q: r["status"] for q, r in rows.items()}, {q: e[0] for q, e in w.expect.items()})
        with open(w.paths.tables / BEFORE_CSV[0], encoding="utf-8", newline="") as fh:
            before = {r["qid"]: r["status"] for r in csv.DictReader(fh)}
        self.assertEqual(before, {q: e[1] for q, e in w.expect.items()})
        kinds = Counter(w.expect.values())
        self.assertTrue(kinds[("absent", "covered")] and kinds[("covered", "covered")]
                        and kinds[("covered", "absent")] and kinds[("covered", "not_found")], kinds)
        dom = doc["coverage"]["by_domain"]
        self.assertEqual(dom["all"], {"items": w.n_grounded, "before": sum(1 for e in w.expect.values() if e[1] == "covered"),
                                      "added": sum(1 for e in w.expect.values() if e[0] == "covered"),
                                      "either": w.n_grounded})
        self.assertEqual(sum(dom[d]["items"] for d in techqa.DOMAINS), w.n_grounded)
        # A6
        for a in w.arts:
            self.assertNotIn(a["title"], rep)
            self.assertNotIn(a["file"].split("/")[-1][:12], rep)
        for it in w.items:
            self.assertNotIn(it["qid"], rep)
            if it["source"]["kind"] == "grounded":
                self.assertNotIn(it["source"]["passage"][:25], rep)
        self.assertNotIn(SECRET, rep)
        # the rerun: nothing rebuilt, nothing changed
        tables = (w.paths.json.read_bytes(), w.paths.csv.read_bytes())
        index = w.tree("corpus", INDEX_NAME)
        out2 = w.run()
        rep2 = w.report()
        self.assertEqual(out2["status"], "COMPLETE", rep2)
        self.assertIn("(unchanged)", rep2)
        self.assertIn("finished earlier: its files were re-hashed", rep2)
        self.assertIn("built earlier; its manifest re-verified", rep2)
        self.assertEqual((w.paths.json.read_bytes(), w.paths.csv.read_bytes()), tables)
        self.assertEqual(w.tree("corpus", INDEX_NAME), index)
        w.paths.csv.write_bytes(tables[1] + b"x")
        self.assertEqual(w.run()["failure"][0], "WRITE")

    def test_lock1_sources(self):
        w = self.w
        good = w.paths.pool_manifest.read_bytes()
        w.paths.pool_manifest.unlink()
        out = w.run()
        self.assert_failed(out, "LOCK 1", "pool.sha256 is missing")
        self.assertIn(UPLOAD_CMD, w.report())
        self.assertFalse(w.paths.c24.done_file(ADDED).exists())
        w.paths.pool_manifest.write_bytes(good)
        for setup, text in ((replace(w.setup, pool_prefix="00000000"), "not the pool T7a left"),
                            (replace(w.setup, pool_articles=w.setup.pool_articles + 1),
                             "collected articles, not")):
            self.assert_failed(w.run(setup), "LOCK 1", text)
        art = w.paths.articles / w.arts[4]["file"]
        data = art.read_bytes()
        art.write_bytes(data.replace(b'"format"', b'"format" ', 1))
        self.assert_failed(w.run(), "LOCK 1", "1 file(s) listed in pool.sha256 are missing or changed (line(s) 9)")
        art.write_bytes(data)
        for lines, text in ((["0" * 64 + "  ../elsewhere.json"], "names a file outside"),
                            (["0" * 64 + f"  {SOURCES}/../../elsewhere.json"], "names a file outside"),
                            ([f"{sha256_file(w.paths.pool)}  {SOURCES}/pool.json"], "a second time"),
                            (["not a line"], "is not '<sha256>  <file>'")):
            w.write_manifest(lines)
            self.assert_failed(w.run(), "LOCK 1", text)
        w.write_manifest()
        lines = w.paths.pool_manifest.read_text().splitlines()
        w.paths.pool_manifest.write_text("\n".join(l for l in lines if "pool.json" not in l) + "\n")
        self.assert_failed(w.run(), "LOCK 1", "does not list pool.json")
        w.paths.pool_manifest.write_text("\n".join(lines[:-1]) + "\n")
        self.assert_failed(w.run(), "LOCK 1", "they must be the same files")
        w.write_manifest()
        self.assertEqual(w.run()["status"], "COMPLETE", w.report())

    def test_lock1_articles(self):
        w = self.w
        cases = (
            (dict(raw_sha_override="0" * 64), "1 raw text off its raw_sha256"),
            (dict(clean_override={"rules": "clean-1", "sections": [], "stats": {}}),
             "1 clean copy that is not clean_article(raw)"),
            (dict(title_override="Other title"), "1 not a techqa-article/1 file"),
        )
        for i, (change, text) in enumerate(cases):
            keep = dict(w.arts[2 + i])
            w.rewrite_article(2 + i, **change)
            self.assert_failed(w.run(), "LOCK 1", text)
            w.arts[2 + i].clear()
            w.arts[2 + i].update(keep)
            w.rewrite_article(2 + i)
        pool = json.loads(w.paths.pool.read_text())
        e = pool["domains"]["biology"]["entries"][0]
        e["sha256"] = "1" * 64
        w.paths.pool.write_bytes(json.dumps(pool, indent=1).encode("utf-8"))
        w.write_manifest()
        setup = replace(w.setup, pool_prefix=sha256_file(w.paths.pool)[:8])
        self.assert_failed(w.run(setup), "LOCK 1", "1 article file(s) differ from pool.json's own sha256")
        pool["domains"]["biology"]["entries"][0]["sha256"] = sha256_file(w.paths.articles / e["file"])
        pool["domains"]["biology"]["entries"][1]["revision"] = pool["domains"]["biology"]["entries"][0]["revision"]
        pool["domains"]["biology"]["entries"][1]["title"] = pool["domains"]["biology"]["entries"][0]["title"]
        w.paths.pool.write_bytes(json.dumps(pool, indent=1).encode("utf-8"))
        w.write_manifest()
        setup = replace(w.setup, pool_prefix=sha256_file(w.paths.pool)[:8])
        self.assert_failed(w.run(setup), "LOCK 1", "one title and revision twice")
        pool["format"] = "other/1"
        w.paths.pool.write_bytes(json.dumps(pool, indent=1).encode("utf-8"))
        w.write_manifest()
        setup = replace(w.setup, pool_prefix=sha256_file(w.paths.pool)[:8])
        self.assert_failed(w.run(setup), "LOCK 1", "is not a techqa-pool/1 file")

    def test_lock1_items_and_corpus(self):
        w = self.w
        items = [dict(it) for it in w.items]
        items[0] = dict(items[0], source=dict(items[0]["source"], revision=items[0]["source"]["revision"] + 1))
        w.write_v1(items)
        s = replace(w.setup, s24b=replace(w.s24b, v1_manifest_sha256=w.v1_sha, v1_spec=w.spec))
        self.assert_failed(w.run(s), "LOCK 1", "1 grounded item(s) whose title and revision match no")
        w.write_v1()
        self.assert_failed(w.run(replace(w.setup, s24b=replace(w.s24b, grounded=w.n_grounded + 1))),
                           "LOCK 1", f"{w.n_grounded} grounded items, not {w.n_grounded + 1}")
        self.assert_failed(w.run(replace(w.setup, s24b=replace(w.s24b, v1_manifest_sha256="0" * 64))),
                           "LOCK 1", "does not pin the v1.0 manifest")
        name = w.fx.names[1]
        tok = w.paths.c24.token_file(name)
        data = tok.read_bytes()
        tok.write_bytes(data + b"\0")
        self.assert_failed(w.run(), "LOCK 1", "24-1's corpus: " + name + ": tokens file changed")
        tok.write_bytes(data)
        done = w.paths.c24.done_file(name)
        drec = done.read_bytes()
        done.unlink()
        self.assert_failed(w.run(), "LOCK 1", f"{name}: 24-1's done record is missing")
        done.write_bytes(drec)
        self.assert_failed(w.run(replace(w.setup, s24b=replace(
            w.s24b, raw_pins=OrderedDict(w.s24b.raw_pins, **{name: "0" * 64})))), "LOCK 1",
            "the raw file is not the corpus pin")
        mp = w.paths.c24.manifest
        mgood = mp.read_bytes()
        for edit, text in ((lambda m: m["files"][name].update(tokens_count=1), "the done record is not 24-1's manifest"),
                           (lambda m: m["files"][name]["tokens"].update(sha256="0" * 64),
                            "the done record is not 24-1's manifest"),
                           (lambda m: m["files"][name]["passages"].update(bytes=1),
                            "the done record is not 24-1's manifest"),
                           (lambda m: m.update(passages=m["passages"] + 1), "counts are not 24-1's"),
                           (lambda m: m.update(step="24-3"), "is not 24-1's manifest"),
                           (lambda m: m["files"].pop(name), "does not list exactly the 3 files")):
            m = json.loads(mgood)
            edit(m)
            mp.write_bytes(json_bytes(m))
            self.assert_failed(w.run(), "LOCK 1", text)
        mp.write_bytes(mgood)
        old = w.paths.old_index / "MANIFEST.json"
        ogood = old.read_bytes()
        m = json.loads(ogood)
        m["terms"] += 1
        old.write_bytes(json_bytes(m))
        self.assert_failed(w.run(), "LOCK 1", "MANIFEST.json is missing or not 24-1's record")
        old.write_bytes(ogood)
        self.assertEqual(w.run()["status"], "COMPLETE", w.report())

    def test_lock1_before(self):
        w = self.w
        t = w.paths.tables
        self.assert_failed(w.run(replace(w.setup, before_covered=w.setup.before_covered + 1)),
                           "LOCK 1", "24-2's counts are not its report's")
        cpath = t / BEFORE_CSV[0]
        cgood = cpath.read_bytes()
        cpath.write_bytes(cgood + b"x")
        self.assert_failed(w.run(), "LOCK 1", "step24b_techqa_coverage.csv is missing or not 24-2's")
        lines = cgood.decode().splitlines()
        cpath.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        s = replace(w.setup, before_csv=(BEFORE_CSV[0], sha256_file(cpath)))
        self.assert_failed(w.run(s), "LOCK 1", "does not hold v1.0's grounded qids")
        cpath.write_bytes(cgood)
        jpath = t / BEFORE_JSON[0]
        doc = json.loads(jpath.read_text())
        doc["rule"]["fires"] = False
        jpath.write_bytes(json_bytes(doc))
        s = replace(w.setup, before_json=(BEFORE_JSON[0], sha256_file(jpath)))
        self.assert_failed(w.run(s), "LOCK 1", "24-2's rule did not fire")
        doc["rule"]["fires"] = True
        doc["grounded"] += 1
        jpath.write_bytes(json_bytes(doc))
        s = replace(w.setup, before_json=(BEFORE_JSON[0], sha256_file(jpath)))
        self.assert_failed(w.run(s), "LOCK 1", "24-2's counts are not its report's")
        doc["grounded"] -= 1
        doc["summary"]["all"]["items"] += 1
        jpath.write_bytes(json_bytes(doc))
        s = replace(w.setup, before_json=(BEFORE_JSON[0], sha256_file(jpath)))
        self.assert_failed(w.run(s), "LOCK 1", "24-2's counts are not its report's")
        doc["summary"]["all"]["items"] -= 1
        doc["summary"]["all"]["covered"] += 1
        jpath.write_bytes(json_bytes(doc))
        s = replace(w.setup, before_json=(BEFORE_JSON[0], sha256_file(jpath)))
        self.assert_failed(w.run(s), "LOCK 1", "24-2's counts are not its report's")
        jpath.unlink()
        self.assert_failed(w.run(), "LOCK 1", "step24b_techqa_coverage.json is missing or not 24-2's")

    def test_lock2_and_lock6_stop_before_the_index(self):
        w = self.w
        i = next(k for k, a in enumerate(w.arts) if not a["spare"] and not a["shared"])
        pipes = "Alpha | beta | gamma " + " ".join(w.vocab[:30]) + "."
        raw = w.arts[i]["raw"].replace("== Uses ==", "== Uses ==\n" + pipes)
        raw = raw.replace("== Overview ==", "== Overview ==\n" + pipes)
        w.rewrite_article(i, raw=raw)
        out = w.run()
        self.assert_failed(out, "LOCK 2", "the added file: ")
        self.assertIn("table remnant", out["failure"][1])
        self.assertEqual(out["locks"]["LOCK 6"], "NOT RUN")
        self.assertFalse(w.paths.index.exists())
        # LOCK 6: an item that neither copy covers (14 of 15 < 95%)
        w2 = _World(self.tmp / "second")
        items = [dict(it) for it in w2.items]
        k = next(j for j, it in enumerate(items) if w2.expect.get(it["qid"]) == ("covered", "not_found"))
        items[k] = dict(items[k], source=dict(items[k]["source"], passage=" ".join(w2.vocab[-30:])))
        w2.write_v1(items)
        s = replace(w2.setup, s24b=replace(w2.s24b, v1_manifest_sha256=w2.v1_sha, v1_spec=w2.spec))
        self.w = w2
        out = w2.run(s)
        self.assert_failed(out, "LOCK 6", f"{w2.n_grounded - 1} of {w2.n_grounded} items covered by one copy")
        rep = w2.report()
        self.assertIn("below the rule's 95%", rep)
        n_before = sum(1 for e in w2.expect.values() if e[1] == "covered")
        n_added = sum(1 for e in w2.expect.values() if e[0] == "covered") - 1
        self.assertRegex(rep, r"\n    all\s+%d\s+%d\s+%d\s+%d\n" % (w2.n_grounded, n_before, n_added,
                                                                   w2.n_grounded - 1))
        self.assertEqual((out["locks"]["LOCK 2"], out["locks"]["LOCK 3"]), ("PASS", "NOT RUN"))
        self.assertFalse(w2.paths.index.exists())

    def test_resume_checks(self):
        w = self.w
        self.assertEqual(w.run()["status"], "COMPLETE", w.report())
        gc.collect()
        data_file = w.paths.index / "pid_offsets.json"       # not memory-mapped (Windows)
        good = data_file.read_bytes()
        data_file.write_bytes(good + b"\n")
        self.assert_failed_after_pass(w.run(), "RESUME", "the finished index changed")
        data_file.write_bytes(good)
        pfile = w.paths.c24.passage_file(ADDED)
        pgood = pfile.read_bytes()
        pfile.write_bytes(pgood + b"\0")
        self.assert_failed_after_pass(w.run(), "RESUME", "passages file changed after it was finished")
        pfile.write_bytes(pgood)
        w.rewrite_article(0, raw="A new first sentence of the lead. " + w.arts[0]["raw"])
        self.assert_failed_after_pass(w.run(), "RESUME", "finished earlier from other articles")

    def assert_failed_after_pass(self, out, lock, text):
        self.assertEqual(out["failure"][0], lock, out)
        self.assertIn(text, out["failure"][1])

    def test_lock5b_and_crash(self):
        w = self.w
        real = m24.known_items
        calls = []

        def fake(retriever, passages, tok):
            calls.append(min(passages))
            res = real(retriever, passages, tok)
            return dict(res, recall10=0.5) if min(passages) >= w.s24b.passages_total else res

        with mock.patch.object(m24, "known_items", fake):
            out = w.run()
        self.assert_failed(out, "LOCK 5b", "recall@10 0.500")
        self.assertEqual(len(calls), 2)
        self.assertEqual(out["locks"]["LOCK 5"], "PASS")
        real_job = m24.index_job

        def shifted(*a, **k):
            out = real_job(*a, **k)
            out["offsets"] = out["offsets"][:-1] + [out["offsets"][-1] + 1]
            return out

        with mock.patch.object(m24, "index_job", shifted):
            out = w.run()
        self.assert_failed(out, "LOCK 4", "the added passages do not follow FineWiki's")
        with mock.patch.object(m24b, "summarize", lambda rows: 1 / 0):
            out = w.run()
        self.assertEqual(out["failure"][0], "ERROR")
        self.assertIn("ZeroDivisionError", w.report())


BEFORE_DIGEST = "2d9ff3379aa0482c"     # sha256 of 24-2's two pins in order (a typo guard)


def run_tests() -> int:
    for pkg in ("bm25s", "Stemmer", "pyarrow"):
        try:
            importlib.import_module(pkg)
        except ImportError:
            print(f"Missing package for --test ({pkg}). Install once:\n"
                  f"    pip install bm25s==0.3.15 PyStemmer==3.1.0 pyarrow")
            return 1
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for case in (TestParts, TestRun):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    n, bad = result.testsRun, len(result.failures) + len(result.errors)
    print(f"\n{n} tests, {bad} failures")
    print(f"  script sha256 {lf_sha256(Path(__file__))[:16]}... (line endings as LF)")
    return 0 if result.wasSuccessful() else 1


def cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 24-3: techqa's source articles added, the index rebuilt")
    ap.add_argument("--test", action="store_true", help="run the tests (no data needed)")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    print(f"Upload the stored articles once:  {UPLOAD_CMD}\nRun it on Modal:  {RUN_CMD}")
    return 2


if __name__ == "__main__":
    sys.exit(cli())
