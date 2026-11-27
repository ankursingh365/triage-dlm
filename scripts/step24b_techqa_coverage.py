"""TRIAGE - Step 24-2: techqa's coverage in the corpus (CRADLE, Phase G; it touches Phase T).

Design: claude/step24b-design.md (24-2.D1-D7, approved by Ankur on 2026-11-19). The rule is
claude/step24-design.md section 8 (F1), fixed on 2026-10-29, before the corpus existed.

How to run (repo D:\\PROJECTS\\triage-dlm):

    python scripts\\step24b_techqa_coverage.py --test        laptop, about a minute
    modal run --detach scripts\\step24b_techqa_coverage.py    Modal CPU, about 10-30 minutes

The Modal run is this script's own app ("triage-step24b"), like 24-1; modal_app.py is not
used. One CPU container reads techqa v1.0 (triage-data), 24-1's manifest (triage-outputs)
and 24-1's passage files (triage-corpus), and writes to triage-outputs:

    step24b_techqa_coverage.txt               the report
    tables/step24b_techqa_coverage.json       the counts and the rule's outcome
    tables/step24b_techqa_coverage.csv        one row per grounded item, without text

THE MEASURE (24-2.D2). An item is covered when at least 90% of the distinct word 5-grams of
its stored passage occur among the 5-grams of the corpus passages of the same article. The
article is found by its title, equal after "_" -> " " and Unicode NFC, and its passages are
joined in their order. Words: Unicode NFC, lower-cased, every character that is not a letter
or a digit a space. An item whose title is not in the corpus is not covered.

THE RULE (step 24's design, section 8). Below 95% of v1.0's 1,279 grounded items covered,
their source articles are added to the corpus and the index is rebuilt (24-3); otherwise
nothing changes.

THE LOCKS - the coverage is measured only if all pass
  LOCK 1 inputs  v1.0 on its pin (its manifest, every file listed, the counts); 24-1's
                 manifest: the commit, the 15 raw files = the corpus pins, 44,284,392
                 passages from 6,614,655 articles; every passage file = the manifest's sha256
  LOCK 2 known   200 corpus passages (seed 20260909, 25 row groups), each against its own
                 article: all covered; each against another drawn article: below 50%
                 containment for at least 99% of them
  LOCK 3 items   1,279 grounded items, each with a title and a passage

Fetch the report afterwards:
    modal volume get triage-outputs step24b_techqa_coverage.txt outputs\\step24b_techqa_coverage.txt

A6: the report prints counts and digests only: no title, question, answer, qid or passage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
import unicodedata
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple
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

try:  # noqa: E402
    from src import config, techqa
    from src import dataset_registry as dr
except Exception as exc:  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    raise

# ------------------------------------------------------------------------------------
# Fixed settings
# ------------------------------------------------------------------------------------
STEP = "24-2"
SEED = 20260909                       # = src/config.SEED (checked by --test)
APP_NAME = "triage-step24b"
DESIGN = "claude/step24b-design.md (24-2.D1-D7, approved 2026-11-19); rule: step24-design.md s8"
STEP24 = ("step24_corpus_index.py",   # 24-1's script; --test checks the constants below
          "c43bb6d4a7689b8ad64c399f388d69e71cf769f044ded13560ac5610a694f2b6")

CORPUS_VOLUME, DATA_VOLUME, OUTPUTS_VOLUME = "triage-corpus", "triage-data", "triage-outputs"
CORPUS_DIR, CORPUS_NAME = "corpus", "finewiki_en"
HF_REVISION = "71306a3fed631b8c1a77e5479eb9edddc8866003"
FILES = tuple(f"000_{i:05d}.parquet" for i in range(15))
RAW_PINS = OrderedDict([              # the corpus pins (24-1's report, 2026-10-29)
    ("000_00000.parquet", "8770000c2b1fd62743601ea24cdebd784f943cf3fa7bbe33161521a6f5ca7c74"),
    ("000_00001.parquet", "eb29c5b3d23010c17f225a9a6370049afa90b168f3d70744e5e015729455cb55"),
    ("000_00002.parquet", "b98a10ff8a3f21291e4174564a5cbe186eab66fcca9c53c0920d182f718c5b9a"),
    ("000_00003.parquet", "b8a6177f9c2135ab5182a95f33ada8a14d251eeaa052b006ab0f19fd2f24fd2d"),
    ("000_00004.parquet", "4540721a38ac4ff620b5c4bb44fa3050d5883518c8823204371c0709890e5d78"),
    ("000_00005.parquet", "c25bb40b79ada5cd74377d1b95dcc3276e31a9959caebd8259f0506cc1a7f95f"),
    ("000_00006.parquet", "dc10ef0d900f4b87148a1595fe9895866f960ac2affc94684a04e048813198a7"),
    ("000_00007.parquet", "8f8d47d44c23b79008d97715ec78c1f1c5d3627856182a87cde054e35196aec5"),
    ("000_00008.parquet", "5d4698f29648c267f32de6721ac7b36ea007b6b413dddfb36fd87ab7f64af201"),
    ("000_00009.parquet", "c065b591184aae5eb053786afdc7f20c9d6ccc3a955147db8849cc9bc4ec7e52"),
    ("000_00010.parquet", "2bc2a319352e26f6d8aac5d5c25799fc16949f762a6a5c1ec6fba66389d428ab"),
    ("000_00011.parquet", "c64481777c4ad518969680bdb3f27e8b1c9e782fa831709ee5fc30beb3aa622d"),
    ("000_00012.parquet", "2e5ca443dadb167aea3ebb4cc681b5755e33516e41dfa8c0423ef5e7a225c6de"),
    ("000_00013.parquet", "ce5d84bf8048edd55a1d91ae30d04a5c0336bc84f2926b63b4ecfe32d314e381"),
    ("000_00014.parquet", "0a175e0d593c4a07afde8aacf5b8c86e70e958a31cd80a8f0e43e84397ddab42")])
PASSAGES_TOTAL, ARTICLES_TOTAL = 44_284_392, 6_614_655
MANIFEST_24 = "step24_corpus_index.json"
V1_MANIFEST_SHA256 = "380ad66462738f2243100939d78c08aa9a6bf990c3059f37aeb12d4f530927a2"
V1_FILE = "v1.0/techqa_v1.0.jsonl"   # listed in v1.0's manifest (dataset_registry's note)
GROUNDED = 1279

NGRAM = 5                             # 24-2.D2
COVERED_MIN, PARTIAL_MIN = 0.90, 0.50
RULE_MIN = 0.95                       # step 24's design, section 8
KNOWN_N, KNOWN_GROUPS, KNOWN_PER_GROUP, KNOWN_MIN_WORDS = 200, 25, 16, 10   # LOCK 2
MISMATCH_MAX, MISMATCH_SHARE = 0.50, 0.99
STATUSES = ("covered", "partial", "absent", "not_found", "no_grams")
CSV_KEYS = ("qid", "domain", "title_found", "passage_grams", "containment", "status",
            "answer_in_article")
REPORT_NAME = "step24b_techqa_coverage.txt"
JSON_NAME, CSV_NAME = "step24b_techqa_coverage.json", "step24b_techqa_coverage.csv"
FORMAT = "triage-step24b/1"

PIP_PINS = ("numpy==2.5.3", "pyarrow==26.0.0", "bm25s==0.3.15", "PyStemmer==3.1.0",
            "orjson==3.13.0", "huggingface_hub==1.30.0")   # 24-1's container, unchanged
PYTHON_VERSION = "3.13"


class LockFailure(Exception):
    """A LOCK failed: the run stops, and nothing but the report is written."""

    def __init__(self, lock: str, message: str):
        super().__init__(f"{lock}: {message}")
        self.lock, self.message = lock, message

    def __reduce__(self):  # picklable across Modal containers
        return (LockFailure, (self.lock, self.message))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


class Paths:
    """Every location the step reads or writes, under one root (24-1's layout)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.passages = self.root / CORPUS_DIR / CORPUS_NAME / "passages"
        self.outputs = self.root / "outputs"
        self.tables = self.outputs / "tables"
        self.manifest24 = self.tables / MANIFEST_24
        self.techqa = self.root / "data" / "techqa"
        self.report = self.outputs / REPORT_NAME
        self.json = self.tables / JSON_NAME
        self.csv = self.tables / CSV_NAME


@dataclass
class Setup:
    """The pins and the design's numbers; the tests replace them for an invented corpus."""
    v1_manifest_sha256: str = V1_MANIFEST_SHA256
    v1_spec: dict = field(default_factory=lambda: dict(dr.TECHQA_V1 or {}))
    grounded: int = GROUNDED
    hf_revision: str = HF_REVISION
    files: Tuple[str, ...] = FILES
    raw_pins: Dict[str, str] = field(default_factory=lambda: OrderedDict(RAW_PINS))
    passages_total: int = PASSAGES_TOTAL
    articles_total: int = ARTICLES_TOTAL
    known_n: int = KNOWN_N
    known_groups: int = KNOWN_GROUPS
    known_per_group: int = KNOWN_PER_GROUP


# ------------------------------------------------------------------------------------
# The measure (24-2.D2)
# ------------------------------------------------------------------------------------
def words(text: str) -> List[str]:
    """Unicode NFC, lower-cased; every character that is not a letter or a digit is a space."""
    t = unicodedata.normalize("NFC", text or "").lower()
    return "".join(ch if ch.isalnum() else " " for ch in t).split()


def grams(ws: Sequence[str], n: int = NGRAM) -> Set[Tuple[str, ...]]:
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


def containment(p: Set[tuple], a: Set[tuple]) -> Optional[float]:
    """The share of p's distinct 5-grams found in a; None when p has none."""
    return len(p & a) / len(p) if p else None


def title_key(title: str) -> str:
    return unicodedata.normalize("NFC", str(title or "").replace("_", " "))


def status_of(found: bool, c: Optional[float]) -> str:
    if not found:
        return "not_found"
    if c is None:
        return "no_grams"
    if c >= COVERED_MIN:
        return "covered"
    if c >= PARTIAL_MIN:
        return "partial"
    return "absent"


# ------------------------------------------------------------------------------------
# LOCK 1 - the inputs
# ------------------------------------------------------------------------------------
def read_sha_lines(path: Path) -> List[Tuple[str, str]]:
    """'<sha256>  <file>' lines (sha256sum's format, as every techqa manifest)."""
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        sha = parts[0].lower()
        if len(parts) != 2 or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise LockFailure("LOCK 1", f"{Path(path).name} line {n} is not '<sha256>  <file>'")
        out.append((sha, parts[1].strip().lstrip("*")))
    return out


def read_v1(paths: Paths, setup: Setup) -> Tuple[List[dict], List[str]]:
    """v1.0 on its pin: the manifest, every file it lists, the split file among them, and
    the counts the freeze recorded (as T8's load_v1 checks them)."""
    spec = setup.v1_spec
    if spec.get("manifest_sha256") != setup.v1_manifest_sha256:
        raise LockFailure("LOCK 1", "dataset_registry.TECHQA_V1 does not pin the v1.0 manifest "
                                    "this step was written for")
    mpath = paths.techqa / str(spec.get("manifest"))
    if not mpath.exists():
        raise LockFailure("LOCK 1", f"{mpath.name} is missing on {DATA_VOLUME} (techqa/v1.0)")
    if sha256_file(mpath) != setup.v1_manifest_sha256:
        raise LockFailure("LOCK 1", f"{mpath.name} is not the frozen v1.0 manifest")
    listed = read_sha_lines(mpath)
    names = set()
    for sha, name in listed:
        path = mpath.parent / name
        if not path.exists() or sha256_file(path) != sha:
            raise LockFailure("LOCK 1", f"{name}, listed in {mpath.name}, is missing or changed")
        names.add((mpath.parent / name).resolve())
    split = paths.techqa / V1_FILE
    if split.resolve() not in names:
        raise LockFailure("LOCK 1", f"{mpath.name} does not list {Path(V1_FILE).name}")
    items = techqa.read_jsonl(split)
    qids = [it.get("qid") for it in items]
    if len(set(qids)) != len(qids):
        raise LockFailure("LOCK 1", "v1.0 lists a qid twice")
    counts = Counter(techqa.DATASET_PREFIX + str(it.get("domain")) for it in items)
    kinds = Counter((it.get("source") or {}).get("kind") for it in items)
    if (dict(counts) != dict(spec.get("counts") or {}) or dict(kinds) != dict(spec.get("counts_by_kind") or {})
            or len(items) != spec.get("total")):
        raise LockFailure("LOCK 1", f"v1.0 holds {len(items)} items, not the freeze's counts")
    notes = [f"    v1.0: {mpath.name} {setup.v1_manifest_sha256[:16]}... = the freeze's pin; "
             f"{len(listed)} listed file(s) match; {len(items)} items, counts as the freeze's"]
    return items, notes


def read_corpus(paths: Paths, setup: Setup) -> Tuple[dict, List[str]]:
    """24-1's manifest: its commit, the raw files = the corpus pins, the totals; then every
    passage file = the sha256 the manifest records."""
    if not paths.manifest24.exists():
        raise LockFailure("LOCK 1", f"{MANIFEST_24} is missing on {OUTPUTS_VOLUME} (tables/)")
    raw = paths.manifest24.read_bytes()
    man = json.loads(raw.decode("utf-8"))
    if man.get("step") != "24-1" or man.get("hf_revision") != setup.hf_revision:
        raise LockFailure("LOCK 1", f"{MANIFEST_24} is not 24-1's manifest at the pinned commit")
    files = man.get("files") or {}
    if list(files) != list(setup.files):
        raise LockFailure("LOCK 1", f"{MANIFEST_24} does not list exactly the {len(setup.files)} files")
    for name in setup.files:
        if (files[name].get("raw") or {}).get("sha256") != setup.raw_pins[name]:
            raise LockFailure("LOCK 1", f"{name}: the raw file is not the corpus pin")
    if man.get("passages") != setup.passages_total or man.get("articles") != setup.articles_total \
            or sum(int(files[n].get("passages_count", -1)) for n in setup.files) != setup.passages_total:
        raise LockFailure("LOCK 1", f"{MANIFEST_24}'s counts are not 24-1's "
                                    f"({setup.passages_total} passages, {setup.articles_total} articles)")
    for name in setup.files:
        rec = files[name].get("passages") or {}
        path = paths.passages / name
        if not path.exists() or sha256_file(path) != rec.get("sha256"):
            raise LockFailure("LOCK 1", f"{name}: the passage file is missing or not the manifest's")
    notes = [f"    24-1's manifest {sha256_bytes(raw)[:16]}...: commit {setup.hf_revision[:12]}..., "
             f"the {len(setup.files)} raw files = the corpus pins, {setup.passages_total:,} passages "
             f"from {setup.articles_total:,} articles",
             f"    the {len(setup.files)} passage files = the manifest's sha256"]
    return man, notes


def grounded_items(items: List[dict], setup: Setup) -> List[dict]:
    """LOCK 3: the grounded items, each with a title and a passage."""
    g = [it for it in items if (it.get("source") or {}).get("kind") == "grounded"]
    if len(g) != setup.grounded:
        raise LockFailure("LOCK 3", f"{len(g)} grounded items, not {setup.grounded}")
    bad = [it for it in g if not str((it["source"].get("title") or "")).strip()
           or not str((it["source"].get("passage") or "")).strip()]
    if bad:
        raise LockFailure("LOCK 3", f"{len(bad)} grounded item(s) without a title or a passage")
    return sorted(g, key=lambda it: it["qid"])


# ------------------------------------------------------------------------------------
# The corpus: row groups, the known draw, the articles
# ------------------------------------------------------------------------------------
def layout(paths: Paths, setup: Setup) -> List[Tuple[str, int, int]]:
    """(file, row group, rows) for every row group of the passage files, in order."""
    import pyarrow.parquet as pq

    out = []
    for name in setup.files:
        md = pq.ParquetFile(paths.passages / name).metadata
        out.extend((name, g, md.row_group(g).num_rows) for g in range(md.num_row_groups))
    return out


def draw_known(paths: Paths, setup: Setup, groups: List[Tuple[str, int, int]]) -> List[dict]:
    """LOCK 2's passages: row groups and rows drawn with the seed, in drawn order; the first
    known_n with at least KNOWN_MIN_WORDS words are kept."""
    import pyarrow.parquet as pq

    rng = np.random.default_rng(SEED)
    picks = rng.choice(len(groups), size=min(setup.known_groups, len(groups)), replace=False)
    out = []
    for gi in picks:
        name, g, n = groups[int(gi)]
        rows = rng.choice(n, size=min(setup.known_per_group, n), replace=False)
        tab = pq.ParquetFile(paths.passages / name).read_row_group(g, columns=["title", "text"])
        sub = tab.take(np.asarray(rows, dtype=np.int64)).to_pydict()
        for t, x in zip(sub["title"], sub["text"]):
            if len(out) < setup.known_n and len(words(x)) >= KNOWN_MIN_WORDS:
                out.append({"title": t, "text": x})
    return out


def scan_articles(paths: Paths, setup: Setup, wanted: Set[str]) -> Dict[str, List[Tuple[int, str]]]:
    """Every corpus passage whose title (after "_" -> " " and NFC) is wanted:
    {title key: [(seq, text), ...]}."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    value_set = pa.array(sorted(wanted), type=pa.string())
    out: Dict[str, List[Tuple[int, str]]] = {}
    for name in setup.files:
        pf = pq.ParquetFile(paths.passages / name)
        for g in range(pf.metadata.num_row_groups):
            col = pf.read_row_group(g, columns=["title"]).column("title")
            keys = pc.utf8_normalize(pc.replace_substring(col, "_", " "), form="NFC")
            hits = pc.indices_nonzero(pc.is_in(keys, value_set=value_set))
            if len(hits) == 0:
                continue
            sub = pf.read_row_group(g, columns=["title", "seq", "text"]).take(hits).to_pydict()
            for t, s, x in zip(sub["title"], sub["seq"], sub["text"]):
                out.setdefault(title_key(t), []).append((int(s), x))
    return out


def article_text(passages: List[Tuple[int, str]]) -> str:
    return " ".join(x for _s, x in sorted(passages, key=lambda p: p[0]))


def lock2(known: List[dict], articles: Dict[str, List[Tuple[int, str]]], setup: Setup) -> dict:
    """Each known passage against its own article, and against the next drawn passage's
    article with another title."""
    own, other, problems = [], [], []
    if len(known) < setup.known_n:
        problems.append(f"only {len(known)} known passages of {KNOWN_MIN_WORDS}+ words were drawn")
    keys = [title_key(k["title"]) for k in known]
    cache: Dict[str, set] = {}

    def agrams(key):
        if key not in cache:
            cache[key] = grams(words(article_text(articles.get(key, []))))
        return cache[key]

    for i, k in enumerate(known):
        p = grams(words(k["text"]))
        own.append(containment(p, agrams(keys[i])))
        j = next((j for d in range(1, len(known)) for j in [(i + d) % len(known)]
                  if keys[j] != keys[i]), None)
        other.append(containment(p, agrams(keys[j])) if j is not None else None)
    own_ok = sum(1 for c in own if c is not None and c >= COVERED_MIN)
    low = sum(1 for c in other if c is not None and c < MISMATCH_MAX)
    if own_ok != len(known):
        problems.append(f"{len(known) - own_ok} known passage(s) not covered by their own article")
    if not known or low < math.ceil(MISMATCH_SHARE * len(known) - 1e-9):
        problems.append(f"{len(known) - low} known passage(s) at 50% or more in another article "
                        f"(at most {len(known) - math.ceil(MISMATCH_SHARE * len(known) - 1e-9)} allowed)")
    return {"n": len(known), "own_covered": own_ok, "other_below": low,
            "other_max": max((c for c in other if c is not None), default=None), "problems": problems}


# ------------------------------------------------------------------------------------
# The coverage, the rule and the files
# ------------------------------------------------------------------------------------
def measure(items: List[dict], articles: Dict[str, List[Tuple[int, str]]]) -> List[OrderedDict]:
    rows = []
    cache: Dict[str, Tuple[str, set]] = {}
    for it in items:
        src = it["source"]
        key = title_key(src["title"])
        p = grams(words(src["passage"]))
        found = key in articles
        c = None
        answer = False
        if found:
            if key not in cache:
                text = article_text(articles[key])
                cache[key] = (text, grams(words(text)))
            text, a = cache[key]
            c = containment(p, a)
            answer = bool(techqa.matches_text(it.get("gold_answers") or [], text))
        rows.append(OrderedDict([("qid", it["qid"]), ("domain", it.get("domain")),
                                 ("title_found", found), ("passage_grams", len(p)),
                                 ("containment", c), ("status", status_of(found, c)),
                                 ("answer_in_article", answer)]))
    return rows


def summarize(rows: List[OrderedDict]) -> "OrderedDict":
    out: "OrderedDict" = OrderedDict()
    for dom in list(techqa.DOMAINS) + ["all"]:
        mine = [r for r in rows if dom == "all" or r["domain"] == dom]
        c = Counter(r["status"] for r in mine)
        out[dom] = OrderedDict([("items", len(mine)),
                                ("title_found", sum(r["title_found"] for r in mine))]
                               + [(s, c.get(s, 0)) for s in STATUSES]
                               + [("answer_in_article", sum(r["answer_in_article"] for r in mine))])
    return out


def rule(summary: "OrderedDict") -> Tuple[float, bool]:
    a = summary["all"]
    share = a["covered"] / a["items"] if a["items"] else 0.0
    return share, share < RULE_MIN


def csv_bytes(rows: List[OrderedDict]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_KEYS)
    for r in rows:
        w.writerow([("" if r[k] is None else repr(float(r[k]))) if k == "containment"
                    else ("True" if r[k] else "False") if isinstance(r[k], bool) else r[k]
                    for k in CSV_KEYS])
    return buf.getvalue().encode("utf-8")


def write_once(path: Path, data: bytes) -> str:
    if path.exists():
        if path.read_bytes() == data:
            return "unchanged"
        raise LockFailure("WRITE", f"{path.name} already exists with other content; nothing "
                                   f"was replaced")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return "written"


def run(root: Path, setup: Optional[Setup] = None, log: Callable[[str], None] = print) -> dict:
    """The whole step; the report is written whatever happens."""
    setup = setup or Setup()
    paths = Paths(root)
    t0 = time.time()
    state: dict = {"status": "INCOMPLETE", "failure": None, "notes": [], "written": [],
                   "started": now_utc()}
    try:
        items, notes1 = read_v1(paths, setup)
        man, notes2 = read_corpus(paths, setup)
        state["notes"] = notes1 + notes2
        state["lock1"] = "PASS"
        g = grounded_items(items, setup)
        state["lock3"] = len(g)
        groups = layout(paths, setup)
        known = draw_known(paths, setup, groups)
        wanted = {title_key(it["source"]["title"]) for it in g} | {title_key(k["title"]) for k in known}
        articles = scan_articles(paths, setup, wanted)
        state["articles_found"] = sum(1 for k in {title_key(it["source"]["title"]) for it in g}
                                      if k in articles)
        l2 = lock2(known, articles, setup)
        state["lock2"] = l2
        if l2["problems"]:
            raise LockFailure("LOCK 2", "; ".join(l2["problems"]))
        rows = measure(g, articles)
        summary = summarize(rows)
        share, fires = rule(summary)
        state.update(summary=summary, share=share, fires=fires)
        cb = csv_bytes(rows)
        doc = OrderedDict([
            ("format", FORMAT), ("step", STEP), ("design", DESIGN),
            ("inputs", OrderedDict([("v1_manifest_sha256", setup.v1_manifest_sha256),
                                    ("step24_manifest_sha256", sha256_file(paths.manifest24)),
                                    ("passage_files", OrderedDict(
                                        (n, (man["files"][n].get("passages") or {}).get("sha256"))
                                        for n in setup.files))])),
            ("measure", OrderedDict([("ngram", NGRAM), ("covered_min", COVERED_MIN),
                                     ("partial_min", PARTIAL_MIN), ("words", "NFC, lower-case, "
                                      "non-alphanumeric -> space"), ("title", "'_' -> ' ', NFC")])),
            ("lock2", OrderedDict((k, l2[k]) for k in ("n", "own_covered", "other_below", "other_max"))),
            ("grounded", len(g)), ("summary", summary),
            ("rule", OrderedDict([("threshold", RULE_MIN), ("covered_share", share), ("fires", fires)])),
            ("files", OrderedDict([(CSV_NAME, sha256_bytes(cb))]))])
        jb = json_bytes(doc)
        for path, data in ((paths.json, jb), (paths.csv, cb)):
            state["written"].append((path, sha256_bytes(data), write_once(path, data)))
        state["status"] = "COMPLETE"
    except LockFailure as exc:
        state["failure"] = (exc.lock, exc.message)
    except Exception as exc:  # report the crash
        state["failure"] = ("ERROR", f"{type(exc).__name__}: {exc}")
        state["traceback"] = traceback.format_exc()
    state["seconds"] = round(time.time() - t0, 1)
    text = render_report(state, setup)
    paths.report.parent.mkdir(parents=True, exist_ok=True)
    paths.report.write_text(text, encoding="utf-8")
    log(text)
    return {"status": state["status"], "failure": state["failure"], "fires": state.get("fires"),
            "seconds": state["seconds"]}


def render_report(state: dict, setup: Setup) -> str:
    L = ["=" * 78, f"  TRIAGE - step {STEP}: techqa's coverage in the corpus (Phase G; touches Phase T)",
         f"  {state['started']}   python {sys.version.split()[0]}", "=" * 78]
    if state.get("lock1"):
        L += ["  LOCK 1 - the inputs"] + state["notes"] + ["    PASS", ""]
    l2 = state.get("lock2")
    if l2:
        om = l2["other_max"]
        L += ["  LOCK 2 - the measure on known passages (seed 20260909)",
              f"    {l2['n']} corpus passages of {KNOWN_MIN_WORDS}+ words from {setup.known_groups} "
              f"row groups",
              f"    against their own article: {l2['own_covered']} of {l2['n']} covered "
              f"(at least {COVERED_MIN:.0%} of their 5-grams)",
              f"    against another drawn article: {l2['other_below']} of {l2['n']} below "
              f"{MISMATCH_MAX:.0%} (at least {MISMATCH_SHARE:.0%} needed); the largest "
              + ("-" if om is None else f"{om:.2f}"),
              "    " + ("PASS" if not l2["problems"] else "FAIL"), ""]
    if state.get("lock3") is not None:
        L += ["  LOCK 3 - the items", f"    {state['lock3']:,} grounded items, each with a title "
              f"and a passage", "    PASS", ""]
    if state.get("summary"):
        s = state["summary"]
        L += ["  THE COVERAGE (24-2.D2: covered = at least 90% of the passage's word 5-grams in the",
              "  same article's corpus passages; partial 50-90%; absent below 50%)",
              f"    {'domain':12} {'items':>6} {'found':>6} {'covered':>8} {'partial':>8} "
              f"{'absent':>7} {'no title':>9} {'answer':>7}"]
        for dom, v in s.items():
            L.append(f"    {dom:12} {v['items']:6d} {v['title_found']:6d} {v['covered']:8d} "
                     f"{v['partial']:8d} {v['absent']:7d} {v['not_found']:9d} "
                     f"{v['answer_in_article']:7d}" + (f"   (no 5-grams: {v['no_grams']})"
                                                         if v["no_grams"] else ""))
        L += ["    (found: the title is in the corpus; answer: a testable form of the answer",
              "     occurs in the article's corpus passages - information only)",
              f"    covered: {s['all']['covered']} of {s['all']['items']} = {state['share']:.1%}",
              "",
              "  THE RULE (step 24's design, section 8; fixed 2026-10-29)",
              f"    below {RULE_MIN:.0%} covered -> the source articles are added and the index "
              "is rebuilt (24-3)",
              "    " + (f"FIRES: {state['share']:.1%} < {RULE_MIN:.0%}. Step 24-3 follows (a "
                        "rebuild with T2's stored articles)." if state["fires"] else
                        f"does not fire: {state['share']:.1%} >= {RULE_MIN:.0%}. The corpus and "
                        "the index stay as they are."), ""]
    if state["written"]:
        L.append("  FILES (triage-outputs, written once)")
        for path, sha, how in state["written"]:
            L.append(f"    {sha}  tables/{Path(path).name}  ({how})")
        L.append("")
    L.append(f"  wall clock {state['seconds'] / 60:.1f} min")
    L.append("  A6: counts and digests only - no title, question, answer, qid or passage here.")
    L.append("=" * 78)
    if state["status"] == "COMPLETE":
        L.append("  RESULT: PASS - " + ("the rule FIRES; " if state["fires"] else "the rule does "
                                         "not fire; ") + "send this report to Claude.")
    else:
        lock, msg = state["failure"]
        L.append(f"  RESULT: FAIL at {lock} - {msg}")
        L.append("  Nothing but this report was written. Send it to Claude.")
        if state.get("traceback"):
            L += ["", state["traceback"]]
    L.append("=" * 78)
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------
# Modal: the app, one CPU function and the entry point
# ------------------------------------------------------------------------------------
if modal is not None:
    _image = (
        modal.Image.debian_slim(python_version=PYTHON_VERSION)
        .pip_install(*PIP_PINS)
        .add_local_dir(str(CODE_ROOT / "src"), remote_path=f"{REMOTE_ROOT}/src",
                       ignore=["**/__pycache__/**", "**/*.pyc"])
    )
    try:
        _corpus_vol = modal.Volume.from_name(CORPUS_VOLUME, version=2)
    except TypeError as _exc:  # pragma: no cover
        raise SystemExit("This Modal client is too old for v2 Volumes. Run: pip install -U modal") from _exc
    _data_vol = modal.Volume.from_name(DATA_VOLUME)
    _outputs_vol = modal.Volume.from_name(OUTPUTS_VOLUME)
    app = modal.App(APP_NAME, image=_image)

    @app.function(cpu=2.0, memory=16384, timeout=4 * 3600,
                  volumes={f"{REMOTE_ROOT}/{CORPUS_DIR}": _corpus_vol,
                           f"{REMOTE_ROOT}/data": _data_vol,
                           f"{REMOTE_ROOT}/outputs": _outputs_vol})
    def coverage_remote() -> dict:
        summary = run(Path(REMOTE_ROOT))
        _outputs_vol.commit()
        return summary

    @app.local_entrypoint()
    def main() -> None:
        print(f"Step {STEP} on Modal (app {APP_NAME}). The run continues if this terminal "
              f"disconnects (use --detach).")
        summary = coverage_remote.remote()
        print(f"\nStep {STEP} {summary['status']}"
              + (f" at {summary['failure'][0]}" if summary["failure"] else ""))
        print(f"Fetch the report:\n    modal volume get {OUTPUTS_VOLUME} {REPORT_NAME} "
              f"outputs\\{REPORT_NAME}")


# ------------------------------------------------------------------------------------
# --test: an invented corpus in 24-1's layout and an invented v1.0
# ------------------------------------------------------------------------------------
SECRET = "SECRETQ"


def _vocab(rng, n=900) -> List[str]:
    out = set()
    while len(out) < n:
        out.add("".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), int(rng.integers(3, 9)))))
    return sorted(out)


class _World:
    """15 passage files of invented articles in 24-1's schema, 24-1's manifest over them, and
    a v1.0 whose grounded items are covered, partial, absent or not found by construction."""

    def __init__(self, tmp: Path, per_file: int = 6, n_items: int = 40):
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.root = Path(tmp)
        self.paths = Paths(self.root)
        rng = np.random.default_rng(3)
        self.vocab = _vocab(rng)
        self.articles: Dict[str, List[str]] = OrderedDict()
        schema = pa.schema([("page_id", pa.int64()), ("rev", pa.int64()), ("title", pa.string()),
                            ("section", pa.string()), ("seq", pa.int32()), ("n_words", pa.int32()),
                            ("text", pa.string())])
        files, page = OrderedDict(), 0
        for fi, name in enumerate(FILES):
            cols = {k: [] for k in schema.names}
            for a in range(per_file):
                page += 1
                title = f"Topic {fi:02d} {a}" + (" Caf\u00e9" if (fi, a) == (2, 1) else "")
                stored = {(5, 3): "Topic 05 3_Under", (7, 2): "Topic 07 2 Nai\u0308ve"}.get((fi, a), title)
                title = title_key(stored)            # how an item names it
                texts = []
                for s in range(int(rng.integers(3, 7))):
                    ws = list(rng.choice(self.vocab, int(rng.integers(25, 60))))
                    ws[0] = ws[0].capitalize()
                    texts.append(" ".join(ws) + ". Fact, " + ws[-1] + "!")
                    if s == 1:
                        texts.append("Short note " + " ".join(rng.choice(self.vocab, 4)) + ".")
                self.articles[title] = texts
                for s, t in enumerate(texts):
                    for k, v in (("page_id", page), ("rev", 1000 + page), ("title", stored),
                                 ("section", ""), ("seq", s), ("n_words", len(t.split())), ("text", t)):
                        cols[k].append(v)
            path = self.paths.passages / name
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(cols, schema=schema), path, row_group_size=7)
            files[name] = {"raw": {"path": f"{CORPUS_NAME}/raw/{name}", "sha256": sha256_bytes(name.encode()),
                                   "bytes": 1},
                           "passages": {"path": f"{CORPUS_NAME}/passages/{name}",
                                        "sha256": sha256_file(path), "bytes": path.stat().st_size},
                           "rows": per_file, "passages_count": len(cols["text"])}
        n_pass = sum(f["passages_count"] for f in files.values())
        self.manifest = {"step": "24-1", "hf_revision": "rev0", "files": files,
                         "articles": len(self.articles), "passages": n_pass}
        self.paths.manifest24.parent.mkdir(parents=True, exist_ok=True)
        self.paths.manifest24.write_bytes(json_bytes(self.manifest))
        self.expected: Dict[str, str] = {}
        self.items = self.make_items(rng, n_items)
        self.write_v1()
        self.setup = Setup(v1_manifest_sha256=self.v1_sha, v1_spec=self.spec, grounded=len(
            [i for i in self.items if i["source"]["kind"] == "grounded"]), hf_revision="rev0",
            raw_pins=OrderedDict((n, sha256_bytes(n.encode())) for n in FILES),
            passages_total=n_pass, articles_total=len(self.articles), known_n=40, known_groups=12,
            known_per_group=6)

    def make_items(self, rng, n_items: int) -> List[dict]:
        titles = list(self.articles)
        items = []
        kinds = ["covered"] * 28 + ["corpus_us", "corpus_nfd", "partial", "partial", "absent",
                                    "absent", "not_found", "underscore", "nfc", "cross"]
        kinds += ["covered"] * (n_items - len(kinds))
        for i, kind in enumerate(kinds[:n_items]):
            title = titles[(i * 7) % len(titles)]
            if kind == "corpus_us":
                title = "Topic 05 3 Under"
            if kind == "corpus_nfd":
                title = "Topic 07 2 Na\u00efve"
            texts = self.articles[title]
            ws = texts[0].split()
            answer = next(x.strip(".,!").lower() for x in ws[3:] if len(x.strip(".,!")) >= 4)
            if kind in ("covered", "underscore", "nfc", "corpus_us", "corpus_nfd"):
                passage = " ".join(ws[2:24])
            elif kind == "cross":                               # spans two corpus passages
                passage = " ".join(texts[0].split()[-8:] + texts[1].split()[:14])
            elif kind == "partial":
                p = ws[2:32]                              # two words changed: 20 of 26 5-grams
                p[12], p[13] = "zzqa", "zzqb"
                passage = " ".join(p)
            elif kind == "absent":
                passage = " ".join(rng.choice(self.vocab, 30))
            else:
                passage = " ".join(ws[2:24])
                title = "No Such Article " + str(i)
            if kind == "underscore":
                title = title.replace(" ", "_")
            if kind == "nfc":
                title = "Topic 02 1 Cafe\u0301"                  # the decomposed form
                passage = " ".join(self.articles["Topic 02 1 Caf\u00e9"][0].split()[2:24])
                answer = next(x.strip(".,!").lower() for x in self.articles["Topic 02 1 Caf\u00e9"][0]
                              .split()[3:] if len(x.strip(".,!")) >= 4)
            qid = f"{['phy', 'chem', 'bio', 'eng'][i % 4]}_{70000 + i}"
            dom = ["physics", "chemistry", "biology", "engineering"][i % 4]
            self.expected[qid] = {"covered": "covered", "underscore": "covered", "nfc": "covered",
                                  "corpus_us": "covered", "corpus_nfd": "covered",
                                  "cross": "covered", "partial": "partial", "absent": "absent",
                                  "not_found": "not_found"}[kind]
            items.append({"qid": qid, "domain": dom, "question": f"{SECRET} {i}?",
                          "gold_answers": [answer if kind != "absent" else "qqqqnotthere"],
                          "source": {"kind": "grounded", "title": title, "passage": passage}})
        for j in range(5):
            items.append({"qid": f"cs_{80000 + j}", "domain": "cs", "question": f"{SECRET} c{j}?",
                          "gold_answers": ["123"], "source": {"kind": "computed"}})
        return items

    def write_v1(self, items: Optional[List[dict]] = None) -> None:
        d = self.paths.techqa / "v1.0"
        d.mkdir(parents=True, exist_ok=True)
        f = self.paths.techqa / V1_FILE
        f.write_text("".join(json.dumps(it) + "\n" for it in (items or self.items)), encoding="utf-8")
        (d / "MANIFEST.sha256").write_text(f"{sha256_file(f)}  {f.name}\n", encoding="utf-8")
        self.v1_sha = sha256_file(d / "MANIFEST.sha256")
        its = items or self.items
        self.spec = {"split": "v1.0", "manifest": "v1.0/MANIFEST.sha256", "manifest_sha256": self.v1_sha,
                     "counts": dict(Counter(techqa.DATASET_PREFIX + it["domain"] for it in its)),
                     "counts_by_kind": dict(Counter(it["source"]["kind"] for it in its)),
                     "total": len(its), "upload": "v1.0"}

    def run(self, setup: Optional[Setup] = None) -> dict:
        return run(self.root, setup or self.setup, log=lambda s: None)

    def report(self) -> str:
        return self.paths.report.read_text(encoding="utf-8")

    def rows(self) -> List[dict]:
        with open(self.paths.csv, encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))


class TestMeasure(unittest.TestCase):

    def test_words_grams_containment(self):
        self.assertEqual(words("The C++ ratio, e.g. 3.14-x_y [1]"), ["the", "c", "ratio", "e", "g", "3",
                                                                       "14", "x", "y", "1"])
        self.assertEqual(words("Cafe\u0301 \u00c9T\u00c9"), ["caf\u00e9", "\u00e9t\u00e9"])
        self.assertEqual(grams(list("abcdef")), {tuple("abcde"), tuple("bcdef")})
        self.assertEqual(grams(list("abcd")), set())
        self.assertIsNone(containment(set(), {("a",)}))
        self.assertEqual(containment({1, 2, 3, 4}, {2, 3, 9}), 0.5)
        self.assertEqual(title_key("Cafe\u0301_au_lait"), "Caf\u00e9 au lait")
        self.assertEqual(title_key("A b"), "A b")

    def test_status_bounds(self):
        self.assertEqual(status_of(False, 1.0), "not_found")
        self.assertEqual(status_of(True, None), "no_grams")
        self.assertEqual(status_of(True, 0.90), "covered")
        self.assertEqual(status_of(True, 0.8999), "partial")
        self.assertEqual(status_of(True, 0.50), "partial")
        self.assertEqual(status_of(True, 0.4999), "absent")
        s = summarize([OrderedDict(qid="a", domain="physics", title_found=True, status="covered",
                                   answer_in_article=True)] * 19
                      + [OrderedDict(qid="b", domain="maths", title_found=False, status="not_found",
                                     answer_in_article=False)])
        self.assertEqual(rule(s), (0.95, False))
        s2 = summarize([OrderedDict(qid="a", domain="physics", title_found=True, status="covered",
                                    answer_in_article=True)] * 18
                       + [OrderedDict(qid="b", domain="cs", title_found=True, status="partial",
                                      answer_in_article=False)] * 2)
        self.assertEqual(rule(s2), (0.9, True))
        self.assertEqual(s2["cs"]["partial"], 2)
        self.assertEqual(s2["all"]["title_found"], 20)

    def test_constants_are_24_1s(self):
        path = Path(__file__).resolve().parent / STEP24[0]
        self.assertEqual(lf_sha256(path), STEP24[1])
        spec = importlib.util.spec_from_file_location("step24_for_24b", path)
        m = importlib.util.module_from_spec(spec)
        sys.modules["step24_for_24b"] = m
        spec.loader.exec_module(m)
        for k in ("CORPUS_VOLUME", "OUTPUTS_VOLUME", "CORPUS_DIR", "CORPUS_NAME", "HF_REVISION",
                  "FILES", "PIP_PINS", "PYTHON_VERSION", "REMOTE_ROOT", "SEED"):
            self.assertEqual(getattr(m, k), globals()[k], k)
        self.assertEqual(m.Paths(Path("/r")).passages, Paths(Path("/r")).passages)
        self.assertEqual(m.Paths(Path("/r")).manifest, Paths(Path("/r")).manifest24)
        self.assertEqual(SEED, config.SEED)
        self.assertEqual(list(RAW_PINS), list(FILES))
        self.assertEqual(hashlib.sha256("".join(RAW_PINS.values()).encode()).hexdigest()[:16], RAW_DIGEST)
        self.assertEqual((dr.TECHQA_V1 or {}).get("manifest_sha256"), V1_MANIFEST_SHA256)
        self.assertEqual((dr.TECHQA_V1 or {}).get("counts_by_kind", {}).get("grounded"), GROUNDED)
        if "v1.0" in getattr(techqa, "SPLITS", {}):
            self.assertEqual(techqa.SPLITS["v1.0"], V1_FILE)
        self.assertEqual((NGRAM, COVERED_MIN, PARTIAL_MIN, RULE_MIN), (5, 0.90, 0.50, 0.95))
        self.assertEqual((KNOWN_N, KNOWN_GROUPS, KNOWN_MIN_WORDS, MISMATCH_MAX, MISMATCH_SHARE),
                         (200, 25, 10, 0.50, 0.99))
        self.assertEqual((PASSAGES_TOTAL, ARTICLES_TOTAL), (44_284_392, 6_614_655))


class TestRun(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="t24b_"))
        self.w = _World(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pass_and_rerun(self):
        w = self.w
        out = w.run()
        rep = w.report()
        self.assertEqual(out["status"], "COMPLETE", rep)
        self.assertIn("RESULT: PASS - the rule FIRES", rep)          # 34 of 40 covered = 85%
        rows = {r["qid"]: r for r in w.rows()}
        self.assertEqual({q: r["status"] for q, r in rows.items()}, w.expected)
        for q, r in rows.items():
            self.assertNotIn(q, rep)
            if r["status"] == "covered":
                self.assertGreaterEqual(float(r["containment"]), 0.90)
            if r["status"] == "not_found":
                self.assertEqual((r["title_found"], r["containment"]), ("False", ""))
        for it in w.items:
            self.assertNotIn(it["source"].get("title", "#"), rep)
            if it["source"]["kind"] == "grounded":
                self.assertNotIn(it["source"]["passage"][:30], rep)
        self.assertNotIn(SECRET, rep)
        self.assertNotIn("Topic", rep)
        doc = json.loads(w.paths.json.read_text(encoding="utf-8"))
        s = doc["summary"]["all"]
        n_cov = sum(1 for v in w.expected.values() if v == "covered")
        self.assertEqual((s["items"], s["covered"], s["partial"], s["absent"], s["not_found"]),
                         (40, n_cov, 2, 2, 1))
        self.assertEqual(doc["rule"]["covered_share"], n_cov / 40)
        self.assertTrue(doc["rule"]["fires"])
        self.assertEqual(doc["files"][CSV_NAME], sha256_file(w.paths.csv))
        self.assertEqual(doc["lock2"]["n"], 40)
        self.assertEqual(doc["lock2"]["own_covered"], 40)
        ans = {r["qid"]: r["answer_in_article"] for r in rows.values()}
        self.assertEqual(sum(1 for v in ans.values() if v == "True"), 37)    # not: absent 2, no title 1
        self.assertEqual(s["answer_in_article"], 37)
        self.assertEqual(s["title_found"], 39)
        before = (w.paths.json.read_bytes(), w.paths.csv.read_bytes())
        self.assertEqual(w.run()["status"], "COMPLETE")
        self.assertIn("(unchanged)", w.report())
        self.assertEqual((w.paths.json.read_bytes(), w.paths.csv.read_bytes()), before)
        w.paths.csv.write_bytes(before[1] + b"x")
        self.assertEqual(w.run()["failure"][0], "WRITE")

    def test_rule_does_not_fire(self):
        w = self.w
        keep = [it for it in w.items if w.expected.get(it["qid"]) in ("covered", None)]
        w.items = keep
        w.write_v1(keep)
        setup = replace(w.setup, v1_manifest_sha256=w.v1_sha, v1_spec=w.spec,
                        grounded=sum(1 for i in keep if i["source"]["kind"] == "grounded"))
        out = w.run(setup)
        self.assertEqual(out["status"], "COMPLETE", w.report())
        self.assertFalse(out["fires"])
        self.assertIn("does not fire: 100.0% >= 95%", w.report())

    def test_lock1(self):
        w = self.w
        for setup, msg in (
                (replace(w.setup, v1_manifest_sha256="0" * 64), "does not pin the v1.0 manifest"),
                (replace(w.setup, raw_pins=OrderedDict(w.setup.raw_pins, **{FILES[4]: "0" * 64})),
                 "the raw file is not the corpus pin"),
                (replace(w.setup, passages_total=w.setup.passages_total + 1), "counts are not 24-1's"),
                (replace(w.setup, articles_total=w.setup.articles_total - 1), "counts are not 24-1's"),
                (replace(w.setup, hf_revision="rev1"), "not 24-1's manifest at the pinned commit"),
                (replace(w.setup, v1_spec=dict(w.spec, total=w.spec["total"] + 1)), "not the freeze's counts")):
            out = w.run(setup)
            self.assertEqual(out["failure"][0], "LOCK 1", msg)
            self.assertIn(msg, w.report())
            self.assertFalse(w.paths.json.exists() or w.paths.csv.exists())
        p = w.paths.passages / FILES[9]
        good = p.read_bytes()
        p.write_bytes(good + b"\0")
        self.assertIn("the passage file is missing or not the manifest's", str(w.run()["failure"]))
        p.write_bytes(good)
        f = w.paths.techqa / V1_FILE
        fgood = f.read_bytes()
        f.write_bytes(fgood + b"\n")
        self.assertIn("is missing or changed", str(w.run()["failure"]))
        f.write_bytes(fgood)
        man = w.paths.techqa / "v1.0" / "MANIFEST.sha256"
        mgood = man.read_bytes()
        man.write_bytes(mgood + b"\n")
        self.assertIn("is not the frozen v1.0 manifest", str(w.run()["failure"]))
        man.write_bytes(mgood)
        m24 = json.loads(w.paths.manifest24.read_text())
        m24["files"].pop(FILES[14])
        w.paths.manifest24.write_bytes(json_bytes(m24))
        self.assertIn("does not list exactly the 15 files", str(w.run()["failure"]))
        w.paths.manifest24.unlink()
        self.assertIn("step24_corpus_index.json is missing", str(w.run()["failure"]))
        w.paths.manifest24.write_bytes(json_bytes(w.manifest))
        for edit, msg in ((lambda m: m.update(step="24-x"), "not 24-1's manifest at the pinned commit"),
                          (lambda m: m.update(passages=m["passages"] + 1), "counts are not 24-1's"),
                          (lambda m: (m["files"][FILES[0]].update(passages_count=m["files"][FILES[0]]["passages_count"] + 1),
                                      m["files"][FILES[1]].update(passages_count=m["files"][FILES[1]]["passages_count"] - 2)),
                           "counts are not 24-1's")):
            m24 = json.loads(json_bytes(w.manifest))
            edit(m24)
            w.paths.manifest24.write_bytes(json_bytes(m24))
            self.assertIn(msg, str(w.run()["failure"]))
        w.paths.manifest24.write_bytes(json_bytes(w.manifest))
        for spec, msg in ((dict(w.spec, counts=dict(w.spec["counts"], techqa_physics=w.spec["counts"]["techqa_physics"] + 1,
                                                     techqa_chemistry=w.spec["counts"]["techqa_chemistry"] - 1)),
                           "not the freeze's counts"),
                          (dict(w.spec, counts_by_kind=dict(w.spec["counts_by_kind"], grounded=w.spec["counts_by_kind"]["grounded"] + 1,
                                                            computed=w.spec["counts_by_kind"]["computed"] - 1)),
                           "not the freeze's counts")):
            self.assertIn(msg, str(w.run(replace(w.setup, v1_spec=spec))["failure"]))
        mdir = w.paths.techqa / "v1.0"
        man.unlink()
        self.assertIn("MANIFEST.sha256 is missing on triage-data", str(w.run()["failure"]))
        for text, msg in (("nonsense line\n", "is not '<sha256>  <file>'"),
                          (f"{sha256_file(f)}  other.jsonl\n", "is missing or changed"),
                          (f"{sha256_file(f)}  {f.name}\n".replace(f.name, "../v1.0/" + f.name) + "", None)):
            man.write_text(text, encoding="utf-8")
            setup = replace(w.setup, v1_manifest_sha256=sha256_file(man),
                            v1_spec=dict(w.spec, manifest_sha256=sha256_file(man)))
            out = w.run(setup)
            if msg:
                self.assertIn(msg, str(out["failure"]))
            else:
                self.assertEqual(out["status"], "COMPLETE", w.report())
        (mdir / "other.jsonl").write_text("{}\n", encoding="utf-8")
        man.write_text(f"{sha256_file(mdir / 'other.jsonl')}  other.jsonl\n", encoding="utf-8")
        setup = replace(w.setup, v1_manifest_sha256=sha256_file(man), v1_spec=dict(w.spec, manifest_sha256=sha256_file(man)))
        self.assertIn("does not list techqa_v1.0.jsonl", str(w.run(setup)["failure"]))
        man.write_bytes(mgood)
        dup = w.items + [w.items[0]]
        w.write_v1(dup)
        self.assertIn("lists a qid twice", str(w.run(replace(w.setup, v1_manifest_sha256=w.v1_sha, v1_spec=w.spec))["failure"]))

    def test_lock3(self):
        w = self.w
        out = w.run(replace(w.setup, grounded=w.setup.grounded + 1))
        self.assertEqual(out["failure"], ("LOCK 3", f"{w.setup.grounded} grounded items, not "
                                                    f"{w.setup.grounded + 1}"))
        items = [dict(it) for it in w.items]
        items[3] = dict(items[3], source=dict(items[3]["source"], passage="  "))
        items[5] = dict(items[5], source=dict(items[5]["source"], title=""))
        w.write_v1(items)
        out = w.run(replace(w.setup, v1_manifest_sha256=w.v1_sha, v1_spec=w.spec))
        self.assertEqual(out["failure"], ("LOCK 3", "2 grounded item(s) without a title or a passage"))
        self.assertFalse(w.paths.json.exists())

    def test_lock2(self):
        w = self.w
        me = sys.modules[__name__]
        real = me.article_text
        with mock.patch.object(me, "article_text", lambda ps: real(ps[1:])):     # loses a passage
            out = w.run()
        self.assertEqual(out["failure"][0], "LOCK 2", w.report())
        self.assertIn("not covered by their own article", w.report())
        self.assertNotIn("THE COVERAGE", w.report())
        with mock.patch.object(me, "title_key", lambda t: "same"):               # one article
            out = w.run()
        self.assertEqual(out["failure"][0], "LOCK 2")
        self.assertIn("at 50% or more in another article", w.report())
        out = w.run(replace(w.setup, known_n=10_000))
        self.assertEqual(out["failure"][0], "LOCK 2")
        self.assertIn("known passages of 10+ words were drawn", w.report())
        self.assertFalse(w.paths.json.exists())

    def test_lock2_parts(self):
        arts = {"A": [(0, "a b c d e f g h i j k")], "B": [(0, "l m n o p q r s t u v")],
                "C": [(0, "a b c d e f g h z z z")]}
        known = [{"title": "A", "text": "a b c d e f g h i j k"}, {"title": "B", "text": "l m n o p q r s t u v"}]
        s = Setup(known_n=2)
        self.assertEqual(lock2(known, arts, s)["problems"], [])
        self.assertEqual(lock2(known, arts, s)["other_max"], 0.0)
        known2 = known + [{"title": "C", "text": "a b c d e f g h z z z"}]
        r = lock2(known2, arts, replace(s, known_n=3))
        self.assertEqual(r["other_below"], 2)                 # C against A: 4 of 7 = 0.57
        self.assertTrue(r["problems"])
        r = lock2(known2 * 34, arts, replace(s, known_n=102))   # 1 in 3 high: fails 99%
        self.assertTrue(any("at 50% or more" in p for p in r["problems"]))
        many = [{"title": f"T{i}", "text": " ".join(f"w{i}x{j}" for j in range(12))} for i in range(100)]
        arts2 = {f"T{i}": [(0, many[i]["text"])] for i in range(100)}
        arts2["T5"] = [(0, many[6]["text"])]                  # one passage covered elsewhere
        r = lock2(many, arts2, replace(s, known_n=100))
        self.assertEqual((r["own_covered"], r["other_below"]), (99, 100))
        self.assertEqual(len(r["problems"]), 1)
        half = [{"title": "H", "text": "a b c d e f g h"}, {"title": "K", "text": "p q r s t u v w"}]
        arts3 = {"H": [(0, "a b c d e f g h")], "K": [(0, "a b c d e f x p q r s t u v w")]}
        r = lock2(half, arts3, replace(s, known_n=2))           # H in K: 2 of 4 = exactly 0.50
        self.assertEqual(r["other_below"], 1)
        nine = [{"title": "N", "text": " ".join(f"n{j}" for j in range(14))},
                {"title": "M", "text": " ".join(f"m{j}" for j in range(14))}]
        arts4 = {"N": [(0, " ".join(f"n{j}" for j in range(13)))], "M": [(0, nine[1]["text"])]}
        r = lock2(nine, arts4, replace(s, known_n=2))            # N in its own: 9 of 10 = exactly 0.90
        self.assertEqual((r["own_covered"], r["problems"]), (2, []))
        arts2["T5"] = [(0, many[5]["text"])]
        arts2["T6"] = [(0, many[5]["text"] + " " + many[6]["text"])]
        r = lock2(many, arts2, replace(s, known_n=100))
        self.assertEqual((r["own_covered"], r["other_below"], r["problems"]), (100, 99, []))

    def test_draw_and_scan(self):
        w = self.w
        groups = layout(w.paths, w.setup)
        self.assertEqual(sum(n for _f, _g, n in groups), w.setup.passages_total)
        self.assertEqual(len(groups), sum(math.ceil(f["passages_count"] / 7) for f in w.manifest["files"].values()))
        k1 = draw_known(w.paths, w.setup, groups)
        self.assertEqual(k1, draw_known(w.paths, w.setup, groups))
        self.assertEqual(len(k1), 40)
        self.assertTrue(all(len(words(k["text"])) >= KNOWN_MIN_WORDS for k in k1))
        self.assertGreater(len({k["title"] for k in k1}), 10)
        self.assertEqual([k["title"] for k in k1[:4]],                       # the seed's draw
                         ["Topic 02 0", "Topic 02 1 Caf\u00e9", "Topic 02 0", "Topic 02 0"])
        arts = scan_articles(w.paths, w.setup, {"Topic 03 2", "Topic 02 1 Caf\u00e9", "nothing"})
        self.assertEqual(set(arts), {"Topic 03 2", "Topic 02 1 Caf\u00e9"})
        self.assertEqual(article_text(arts["Topic 03 2"]), " ".join(w.articles["Topic 03 2"]))
        shuffled = list(reversed(arts["Topic 03 2"]))
        self.assertEqual(article_text(shuffled), " ".join(w.articles["Topic 03 2"]))

    def test_crash_is_reported(self):
        w = self.w
        with mock.patch.object(sys.modules[__name__], "summarize", lambda rows: 1 / 0):
            out = w.run()
        self.assertEqual(out["failure"][0], "ERROR")
        self.assertIn("ZeroDivisionError", w.report())
        self.assertFalse(w.paths.json.exists())


RAW_DIGEST = "4dc62cc61e73a1eb"     # sha256 of the 15 corpus pins in order (a typo guard)


def run_tests() -> int:
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for case in (TestMeasure, TestRun):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    n, bad = result.testsRun, len(result.failures) + len(result.errors)
    print(f"\n{n} tests, {bad} failures")
    return 0 if result.wasSuccessful() else 1


def cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 24-2: techqa's coverage in the corpus")
    ap.add_argument("--test", action="store_true", help="run the tests (no data needed)")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    print("Run it on Modal:  modal run --detach scripts\\step24b_techqa_coverage.py")
    return 2


if __name__ == "__main__":
    sys.exit(cli())
