"""TRIAGE - Step 24-1: the retrieval corpus and the BM25 index (CRADLE, Phase G).

Design: claude/step24-design.md (written 2026-10-29, before any corpus file existed).
Decisions (Ankur, 2026-10-27): C1 the corpus is FineWiki (English, August 2025);
C2 BM25 is the DPR / Anserini standard (k1 0.9, b 0.4, Porter, 33 stopwords).
Step 24 prints no detection number and reads no techqa file (design, section 8).

How to run (repo D:\\PROJECTS\\triage-dlm):

    python scripts\\step24_corpus_index.py --test        laptop, about a minute
    modal run --detach scripts\\step24_corpus_index.py    Modal, about 1.5-3 hours

The Modal run is this script's own app ("triage-step24"); modal_app.py is not used.
A small remote orchestrator runs every stage, so the run continues if the laptop
disconnects:

  1. the 15 FineWiki files in parallel: download, LOCK 1 (sha256 = the Hub's),
     passages (src/corpus.py), term counts (src/retrieval.py);
  2. LOCK 2 (the text format), then the index (one container, 64 GiB);
  3. LOCK 3 (our builder = bm25s's own index on real passages), LOCK 4 (the saved
     index), LOCK 5 (known-item retrieval), the manifest and the report.

Outputs:
  triage-corpus (a new v2 Volume): finewiki_en/{raw,passages,tokens,done}/,
      bm25_finewiki_en/ (the bm25s index, settings, pid offsets, MANIFEST.json)
  triage-outputs: step24_corpus_index.txt (the report),
      tables/step24_corpus_index.json (the manifest)

Fetch the report afterwards:
    modal volume get triage-outputs step24_corpus_index.txt outputs\\step24_corpus_index.txt
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

try:  # Modal is needed for the run, not for --test
    import modal
except ImportError:  # pragma: no cover
    modal = None

# ------------------------------------------------------------------------------------
# Where the code lives: the repo on the laptop, /root/triage inside a Modal container
# ------------------------------------------------------------------------------------
REMOTE_ROOT = "/root/triage"
IN_MODAL = modal is not None and not modal.is_local()
CODE_ROOT = Path(REMOTE_ROOT) if IN_MODAL else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

import numpy as np  # noqa: E402

try:  # noqa: E402
    from src import corpus as wiki
    from src import retrieval as ret
except Exception as exc:  # pragma: no cover
    print(f"Could not import src/corpus.py and src/retrieval.py ({exc}).")
    print("Save both new modules into src\\ next to this script's repo.")
    raise

# ------------------------------------------------------------------------------------
# Fixed settings (design, sections 3-7)
# ------------------------------------------------------------------------------------
STEP = "24-1"
SEED = 20260909                      # = src/config.SEED (checked by --test)
APP_NAME = "triage-step24"

HF_REPO = "HuggingFaceFW/finewiki"
HF_REPO_TYPE = "dataset"
HF_REVISION = "71306a3fed631b8c1a77e5479eb9edddc8866003"
HF_SUBDIR = "data/enwiki"
FILES = tuple(f"000_{i:05d}.parquet" for i in range(15))
CARD_PAGES = 6_614_655               # FineWiki's dataset card, English
COLUMNS = ("page_id", "title", "text", "version", "date_modified")

CORPUS_VOLUME = "triage-corpus"      # new, v2
OUTPUTS_VOLUME = "triage-outputs"
CORPUS_DIR = "corpus"                # mount point of triage-corpus under the root
CORPUS_NAME = "finewiki_en"
INDEX_NAME = "bm25_finewiki_en"
REPORT_NAME = "step24_corpus_index.txt"
MANIFEST_NAME = "step24_corpus_index.json"

READ_BATCH = 2_000                   # articles per parquet batch
COUNT_BATCH = 50_000                 # passages per term-count batch
ROW_GROUP = 50_000                   # passages per parquet row group

# LOCK thresholds
TITLE_LINE_MIN = 0.99                # LOCK 2: share of articles whose line 1 is "# ..."
TABLE_REMNANT_MAX = 0.01             # LOCK 2: share of passages containing " | "
EXACT_PASSAGES = 20_000              # LOCK 3: first passages of the first file
EXACT_PARTS = 3
EXACT_QUERIES = 200
KNOWN_ITEMS = 1_000                  # LOCK 5
KNOWN_K = 10
KNOWN_MIN = 0.95
KNOWN_MIN_SENTENCE_WORDS = 8

PIP_PINS = (
    "numpy==2.5.3",
    "pyarrow==26.0.0",
    "bm25s==0.3.15",
    "PyStemmer==3.1.0",
    "orjson==3.13.0",
    "huggingface_hub==1.30.0",
)
PYTHON_VERSION = "3.13"


class LockFailure(Exception):
    """A LOCK failed: the run stops before the next stage and marks nothing complete."""

    def __init__(self, lock: str, message: str):
        super().__init__(f"{lock}: {message}")
        self.lock = lock
        self.message = message

    def __reduce__(self):  # picklable across Modal containers
        return (LockFailure, (self.lock, self.message))


# ------------------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 8 << 20) -> Tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
            size += len(block)
    return h.hexdigest(), size


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_copy(src: Path, dst: Path) -> None:
    """Copy src to dst through a temporary name, so dst is either absent or whole."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dst)


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def stem_of(name: str) -> str:
    return name[: -len(".parquet")] if name.endswith(".parquet") else name


def fmt_int(n: int) -> str:
    return f"{int(n):,}"


def fmt_bytes(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB"


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def versions() -> dict:
    import importlib.metadata as md

    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pyarrow", "bm25s", "PyStemmer", "orjson", "huggingface_hub"):
        try:
            out[pkg] = md.version(pkg)
        except Exception:
            out[pkg] = "missing"
    return out


class Paths:
    """Every location the step reads or writes, under one root."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.corpus = self.root / CORPUS_DIR
        self.raw = self.corpus / CORPUS_NAME / "raw"
        self.passages = self.corpus / CORPUS_NAME / "passages"
        self.tokens = self.corpus / CORPUS_NAME / "tokens"
        self.done = self.corpus / CORPUS_NAME / "done"
        self.index = self.corpus / INDEX_NAME
        self.outputs = self.root / "outputs"
        self.report = self.outputs / REPORT_NAME
        self.manifest = self.outputs / "tables" / MANIFEST_NAME

    def raw_file(self, name: str) -> Path:
        return self.raw / name

    def passage_file(self, name: str) -> Path:
        return self.passages / name

    def token_file(self, name: str) -> Path:
        return self.tokens / f"{stem_of(name)}.npz"

    def vocab_file(self, name: str) -> Path:
        return self.tokens / f"{stem_of(name)}.vocab.txt"

    def done_file(self, name: str) -> Path:
        return self.done / f"{stem_of(name)}.json"


# ------------------------------------------------------------------------------------
# The Hub: the pinned file list and the download (replaced by fakes in --test)
# ------------------------------------------------------------------------------------
def hub_listing() -> Dict[str, Tuple[int, str]]:
    """{file name: (size, LFS sha256)} for data/enwiki at the pinned commit."""
    from huggingface_hub import HfApi

    out: Dict[str, Tuple[int, str]] = {}
    for item in HfApi().list_repo_tree(HF_REPO, path_in_repo=HF_SUBDIR, repo_type=HF_REPO_TYPE,
                                       revision=HF_REVISION):
        lfs = getattr(item, "lfs", None)
        if lfs is None:
            continue  # a folder, or a file kept outside LFS (not a data file)
        name = item.path.rsplit("/", 1)[-1]
        out[name] = (int(item.size), str(lfs.sha256))
    return out


def hub_download(name: str, dest_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(HF_REPO, f"{HF_SUBDIR}/{name}", repo_type=HF_REPO_TYPE,
                           revision=HF_REVISION, local_dir=str(dest_dir))
    return Path(path)


def check_listing(listing: Dict[str, Tuple[int, str]]) -> Dict[str, Tuple[int, str]]:
    """LOCK 1, first half: exactly the 15 expected files, each with a size and sha256."""
    names = sorted(listing)
    if names != sorted(FILES):
        missing = sorted(set(FILES) - set(names))
        extra = sorted(set(names) - set(FILES))
        raise LockFailure("LOCK 1", f"the pinned commit does not hold exactly the {len(FILES)} "
                                    f"expected files (missing {missing}, unexpected {extra})")
    for name in FILES:
        size, sha = listing[name]
        if size <= 0 or len(sha) != 64:
            raise LockFailure("LOCK 1", f"{name}: no valid size / LFS sha256 on the Hub")
    return {name: listing[name] for name in FILES}


# ------------------------------------------------------------------------------------
# One FineWiki file: passages and term counts
# ------------------------------------------------------------------------------------
PASSAGE_SCHEMA_FIELDS = (
    ("page_id", "int64"), ("rev", "int64"), ("title", "string"), ("section", "string"),
    ("seq", "int32"), ("n_words", "int32"), ("text", "string"),
)
WORD_HIST_MAX = 400                  # n_words histogram bins (the last bin is "or more")
PER_ARTICLE_HIST_MAX = 500


def passage_schema():
    import pyarrow as pa

    return pa.schema([(n, getattr(pa, t)()) for n, t in PASSAGE_SCHEMA_FIELDS])


def _iso(value) -> str:
    if value is None:
        return ""
    if hasattr(value, "strftime"):
        if getattr(value, "tzinfo", None) is not None:
            value = value.astimezone(timezone.utc)
        return value.strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(value)


def _as_int(value, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def build_passages(src_parquet: Path, out_parquet: Path) -> dict:
    """FineWiki file -> passage file (design section 4). Returns counts and stats."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    with pq.ParquetFile(src_parquet) as pf:
        return _build_passages(pf, src_parquet.name, out_parquet)


def _build_passages(pf, src_name: str, out_parquet: Path) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    have = set(pf.schema_arrow.names)
    missing = [c for c in COLUMNS if c not in have]
    if missing:
        raise LockFailure("LOCK 1", f"{src_name}: columns missing: {missing}")

    schema = passage_schema()
    counts: Counter = Counter()
    word_hist = np.zeros(WORD_HIST_MAX + 1, dtype=np.int64)
    per_article = np.zeros(PER_ARTICLE_HIST_MAX + 1, dtype=np.int64)
    latest = ""
    rows = 0
    pipes = 0
    buf: Dict[str, list] = {n: [] for n, _ in PASSAGE_SCHEMA_FIELDS}

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(out_parquet, schema, compression="zstd") as writer:
        def flush_rows() -> None:
            if buf["text"]:
                writer.write_table(pa.table({n: buf[n] for n, _ in PASSAGE_SCHEMA_FIELDS},
                                            schema=schema), row_group_size=ROW_GROUP)
                for n in buf:
                    buf[n].clear()

        for batch in pf.iter_batches(batch_size=READ_BATCH, columns=list(COLUMNS)):
            cols = batch.to_pydict()
            for page_id, title, text, rev, modified in zip(
                    cols["page_id"], cols["title"], cols["text"], cols["version"],
                    cols["date_modified"]):
                rows += 1
                title = title or ""
                stamp = _iso(modified)
                if stamp > latest:
                    latest = stamp
                passages, c = wiki.make_passages(text or "", title)
                counts.update(c)
                per_article[min(len(passages), PER_ARTICLE_HIST_MAX)] += 1
                pid_page = _as_int(page_id)
                pid_rev = _as_int(rev)
                for p in passages:
                    buf["page_id"].append(pid_page)
                    buf["rev"].append(pid_rev)
                    buf["title"].append(title)
                    buf["section"].append(p["section"])
                    buf["seq"].append(p["seq"])
                    buf["n_words"].append(p["n_words"])
                    buf["text"].append(p["text"])
                    word_hist[min(p["n_words"], WORD_HIST_MAX)] += 1
                    if " | " in p["text"]:
                        pipes += 1
                if len(buf["text"]) >= ROW_GROUP:
                    flush_rows()
        flush_rows()

    n_passages = int(word_hist.sum())
    if counts["articles"] != rows:
        raise LockFailure("LOCK 2", f"{src_name}: {rows} rows read but "
                                    f"{counts['articles']} articles counted")
    return {
        "rows": rows,
        "passages": n_passages,
        "counts": dict(counts),
        "word_hist": word_hist.tolist(),
        "per_article_hist": per_article.tolist(),
        "pipe_passages": pipes,
        "latest_modified": latest,
    }


def count_terms(index_texts: Iterable[str], tokenizer) -> dict:
    """Term counts for one part of the corpus, in passage order.

    Returns doc (local passage number), term (local id), tf, dl (tokens per passage)
    and vocab (local id -> token, in order of first appearance).
    """
    lv: Dict[str, int] = {}
    docs_out: List[np.ndarray] = []
    terms_out: List[np.ndarray] = []
    tfs_out: List[np.ndarray] = []
    dl: List[int] = []
    flat: List[int] = []
    lens: List[int] = []
    base = 0

    def flush_batch() -> None:
        nonlocal base
        if not lens:
            return
        ids = np.asarray(flat, dtype=np.int64)
        lengths = np.asarray(lens, dtype=np.int64)
        docs = np.repeat(np.arange(base, base + len(lens), dtype=np.int64), lengths)
        if ids.size:
            keys, tf = np.unique((docs << 32) | ids, return_counts=True)
            docs_out.append((keys >> 32).astype(np.int32))
            terms_out.append((keys & 0xFFFFFFFF).astype(np.int32))
            tfs_out.append(tf.astype(np.int32))
        base += len(lens)
        flat.clear()
        lens.clear()

    for text in index_texts:
        toks = tokenizer.tokens(text)
        for t in toks:
            i = lv.get(t)
            if i is None:
                i = len(lv)
                lv[t] = i
            flat.append(i)
        lens.append(len(toks))
        dl.append(len(toks))
        if len(lens) >= COUNT_BATCH:
            flush_batch()
    flush_batch()

    def cat(parts, dtype):
        return np.concatenate(parts).astype(dtype, copy=False) if parts else np.zeros(0, dtype)

    vocab = [None] * len(lv)
    for t, i in lv.items():
        vocab[i] = t
    return {
        "doc": cat(docs_out, np.int32),
        "term": cat(terms_out, np.int32),
        "tf": cat(tfs_out, np.int32),
        "dl": np.asarray(dl, dtype=np.int32),
        "vocab": vocab,
    }


def save_counts(counts: dict, npz_path: Path, vocab_path: Path) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    with open(npz_path, "wb") as f:
        np.savez(f, doc=counts["doc"], term=counts["term"], tf=counts["tf"], dl=counts["dl"])
    with open(vocab_path, "wb") as f:
        f.write("\n".join(counts["vocab"]).encode("utf-8"))


def load_vocab(vocab_path: Path) -> List[str]:
    data = vocab_path.read_bytes().decode("utf-8")
    return data.split("\n") if data else []


def iter_index_texts(passage_parquet: Path) -> Iterable[str]:
    import pyarrow.parquet as pq

    with pq.ParquetFile(passage_parquet) as pf:
        for batch in pf.iter_batches(batch_size=ROW_GROUP, columns=["title", "text"]):
            cols = batch.to_pydict()
            for title, text in zip(cols["title"], cols["text"]):
                yield ret.index_text(title, text)


def code_digest() -> str:
    """sha256 of the passage and tokenizer code (src/corpus.py, src/retrieval.py), line
    endings normalised, so a file processed by other code is never resumed."""
    h = hashlib.sha256()
    for mod in (wiki, ret):
        h.update(Path(mod.__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def verify_done(paths: Paths, name: str) -> Optional[dict]:
    """A finished file's record, if present; its outputs must be unchanged."""
    done = paths.done_file(name)
    if not done.exists():
        return None
    record = json.loads(done.read_text(encoding="utf-8"))
    if record.get("code_digest") != code_digest():
        raise LockFailure("RESUME", f"{name}: finished with other passage or tokenizer code; "
                                    f"nothing was overwritten")
    for key, path in (("raw", paths.raw_file(name)), ("passages", paths.passage_file(name)),
                      ("tokens", paths.token_file(name)), ("vocab", paths.vocab_file(name))):
        want = record["files"][key]
        if not path.exists():
            raise LockFailure("RESUME", f"{name}: {key} file missing although the file was "
                                        f"recorded as finished; nothing was overwritten")
        got, size = sha256_file(path)
        if got != want["sha256"] or size != want["bytes"]:
            raise LockFailure("RESUME", f"{name}: {key} file changed after it was finished; "
                                        f"nothing was overwritten")
    return record


def shard_job(root: Path, name: str, expected_size: int, expected_sha: str,
              downloader: Callable[[str, Path], Path] = hub_download) -> dict:
    """One FineWiki file: download, LOCK 1, passages, term counts, the done record."""
    paths = Paths(root)
    t0 = time.time()
    record = verify_done(paths, name)
    if record is not None:
        if record["files"]["raw"]["sha256"] != expected_sha:
            raise LockFailure("LOCK 1", f"{name}: the finished file's sha256 is not the Hub's")
        record = dict(record)
        record["resumed"] = True
        return record

    with tempfile.TemporaryDirectory(prefix="s24_") as tmpdir:
        tmp = Path(tmpdir)
        local_raw = downloader(name, tmp / "dl")
        sha, size = sha256_file(local_raw)
        if sha != expected_sha or size != expected_size:
            raise LockFailure("LOCK 1", f"{name}: downloaded sha256 {sha[:12]}... / {size} bytes, "
                                        f"the Hub lists {expected_sha[:12]}... / {expected_size}")
        t_dl = time.time()

        local_pass = tmp / "passages.parquet"
        stats = build_passages(local_raw, local_pass)
        t_pass = time.time()

        tok = ret.Tokenizer()
        counts = count_terms(iter_index_texts(local_pass), tok)
        if counts["dl"].size != stats["passages"]:
            raise LockFailure("LOCK 2", f"{name}: {counts['dl'].size} passages counted, "
                                        f"{stats['passages']} written")
        local_npz = tmp / "tokens.npz"
        local_vocab = tmp / "vocab.txt"
        save_counts(counts, local_npz, local_vocab)
        t_tok = time.time()

        files = {}
        for key, src, dst in (("raw", local_raw, paths.raw_file(name)),
                              ("passages", local_pass, paths.passage_file(name)),
                              ("tokens", local_npz, paths.token_file(name)),
                              ("vocab", local_vocab, paths.vocab_file(name))):
            h, nbytes = sha256_file(src)
            atomic_copy(src, dst)
            files[key] = {"path": str(dst.relative_to(paths.corpus)).replace(os.sep, "/"),
                          "sha256": h, "bytes": nbytes}

    record = {
        "name": name,
        "step": STEP,
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "files": files,
        "rows": stats["rows"],
        "passages": stats["passages"],
        "counts": stats["counts"],
        "word_hist": stats["word_hist"],
        "per_article_hist": stats["per_article_hist"],
        "pipe_passages": stats["pipe_passages"],
        "latest_modified": stats["latest_modified"],
        "tokens": int(counts["dl"].astype(np.int64).sum()),
        "entries": int(counts["term"].size),
        "vocab": len(counts["vocab"]),
        "zero_token_passages": int((counts["dl"] == 0).sum()),
        "max_tf": int(counts["tf"].max()) if counts["tf"].size else 0,
        "settings_digest": ret.settings_digest(),
        "code_digest": code_digest(),
        "versions": versions(),
        "seconds": {"download": round(t_dl - t0, 1), "passages": round(t_pass - t_dl, 1),
                    "tokens": round(t_tok - t_pass, 1), "total": round(time.time() - t0, 1)},
        "resumed": False,
    }
    atomic_write_bytes(paths.done_file(name), json_bytes(record))
    return record


# ------------------------------------------------------------------------------------
# The index builder: bm25s's CSC matrix from per-part term counts (design section 5)
# ------------------------------------------------------------------------------------
def global_vocab(vocab_lists: Iterable[List[str]]) -> Tuple[List[str], Dict[str, int]]:
    """The union of the parts' tokens, sorted, so the build is reproducible."""
    seen = set()
    for vocab in vocab_lists:
        seen.update(vocab)
    tokens = sorted(seen)
    return tokens, {t: i for i, t in enumerate(tokens)}


def local_to_global(vocab: List[str], gid: Dict[str, int]) -> np.ndarray:
    return np.fromiter((gid[t] for t in vocab), dtype=np.int32, count=len(vocab))


def idf_lucene(df: np.ndarray, n_docs: int) -> np.ndarray:
    """bm25s's lucene idf: math.log(1 + (N - df + 0.5) / (df + 0.5)), stored as float32."""
    n = int(n_docs)
    return np.fromiter((math.log(1 + (n - d + 0.5) / (d + 0.5)) for d in df.tolist()),
                       dtype=np.float32, count=df.size)


def term_scores(doc: np.ndarray, g: np.ndarray, tf: np.ndarray, dl: np.ndarray,
                idf32: np.ndarray, avgdl: float) -> np.ndarray:
    """BM25 (lucene) score of each (passage, term) entry, in bm25s's arithmetic:
    float64 throughout, rounded to float32 once at the end."""
    s = ret.K1 * ((1 - ret.B) + ret.B * dl.astype(np.float64) / avgdl)
    tf64 = tf.astype(np.float64)
    return (idf32[g].astype(np.float64) * (tf64 / (s[doc] + tf64))).astype(np.float32)


class CscAssembler:
    """Fills the CSC arrays part by part with a counting sort on the term id.

    Parts come in corpus order and each part's entries are in passage order, so the
    document ids within every column come out increasing, as in bm25s's own matrix.
    """

    def __init__(self, df: np.ndarray):
        self.n_terms = int(df.size)
        self.indptr = np.zeros(self.n_terms + 1, dtype=np.int64)
        np.cumsum(df, out=self.indptr[1:])
        nnz = int(self.indptr[-1])
        self.data = np.empty(nnz, dtype=np.float32)
        self.indices = np.empty(nnz, dtype=np.int32)
        self.heads = self.indptr[:-1].copy()

    def add(self, gdoc: np.ndarray, g: np.ndarray, scores: np.ndarray) -> None:
        if g.size == 0:
            return
        order = np.argsort(g, kind="stable")
        g_sorted = g[order]
        cnt = np.bincount(g, minlength=self.n_terms)
        starts = np.cumsum(cnt) - cnt
        pos = self.heads[g_sorted] + (np.arange(g.size, dtype=np.int64) - starts[g_sorted])
        self.data[pos] = scores[order]
        self.indices[pos] = gdoc[order]
        self.heads += cnt

    def finish(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not np.array_equal(self.heads, self.indptr[1:]):
            raise LockFailure("LOCK 4", "the CSC assembly did not fill every column exactly")
        return self.data, self.indices, self.indptr


def build_index(n_parts: int, load_part: Callable[[int, Tuple[str, ...]], dict],
                log: Callable[[str], None] = lambda s: None) -> dict:
    """The whole index from parts loaded on demand (memory: one part at a time).

    load_part(i, fields) returns a dict with the requested fields of part i:
    "vocab" (list of str), "doc", "term", "tf", "dl" (numpy arrays).
    """
    tokens, gid = global_vocab(load_part(i, ("vocab",))["vocab"] for i in range(n_parts))
    n_terms = len(tokens)
    log(f"vocabulary: {n_terms:,} tokens")
    l2g = []
    for i in range(n_parts):
        l2g.append(local_to_global(load_part(i, ("vocab",))["vocab"], gid))

    df = np.zeros(n_terms, dtype=np.int64)
    n_docs = 0
    total = 0
    sizes = []
    for i in range(n_parts):
        part = load_part(i, ("term", "dl"))
        df += np.bincount(l2g[i][part["term"]], minlength=n_terms)
        sizes.append(int(part["dl"].size))
        n_docs += int(part["dl"].size)
        total += int(part["dl"].astype(np.int64).sum())
    if n_docs == 0:
        raise LockFailure("LOCK 4", "no passage to index")
    avgdl = total / n_docs
    idf32 = idf_lucene(df, n_docs)
    log(f"documents {n_docs:,}, tokens {total:,}, nnz {int(df.sum()):,}")

    asm = CscAssembler(df)
    offset = 0
    for i in range(n_parts):
        part = load_part(i, ("doc", "term", "tf", "dl"))
        g = l2g[i][part["term"]]
        scores = term_scores(part["doc"], g, part["tf"], part["dl"], idf32, avgdl)
        gdoc = (part["doc"].astype(np.int64) + offset).astype(np.int32)
        asm.add(gdoc, g, scores)
        offset += sizes[i]
        del part, g, scores, gdoc
    data, indices, indptr = asm.finish()
    return {"data": data, "indices": indices, "indptr": indptr, "tokens": tokens,
            "num_docs": n_docs, "avgdl": avgdl, "total_tokens": total, "df": df,
            "part_sizes": sizes}


def bm25s_object(index: dict):
    """A bm25s.BM25 holding our arrays, with bm25s's vocabulary conventions
    (token -> column id, plus the empty token "" after the last column)."""
    import bm25s

    r = bm25s.BM25(k1=ret.K1, b=ret.B, delta=ret.DELTA, method=ret.METHOD,
                   dtype=ret.DTYPE, int_dtype=ret.INT_DTYPE)
    vocab = {t: i for i, t in enumerate(index["tokens"])}
    if "" not in vocab:            # bm25s's index() adds the empty token the same way
        vocab[""] = len(index["tokens"])
    r.scores = {"data": index["data"], "indices": index["indices"],
                "indptr": index["indptr"], "num_docs": int(index["num_docs"])}
    r.vocab_dict = vocab
    r.unique_token_ids_set = set(vocab.values())
    r.nonoccurrence_array = None
    return r


def compare_with_bm25s(index_texts: List[str], parts: int, queries: List[str]) -> dict:
    """LOCK 3: our tokenizer and builder against bm25s's own code on the same texts."""
    import bm25s

    tok = ret.Tokenizer()
    ours_tokens = tok.tokens_many(index_texts)
    ref_tokens = ret.bm25s_reference_tokenize(index_texts)
    tokens_equal = ours_tokens == ref_tokens

    # ours: the texts in `parts` contiguous parts, counted separately, then merged
    bounds = np.linspace(0, len(index_texts), parts + 1).astype(int)
    counted = [count_terms(index_texts[bounds[k]:bounds[k + 1]], ret.Tokenizer())
               for k in range(parts)]
    ours = build_index(parts, lambda i, fields: counted[i])

    ref = bm25s.BM25(k1=ret.K1, b=ret.B, delta=ret.DELTA, method=ret.METHOD,
                     dtype=ret.DTYPE, int_dtype=ret.INT_DTYPE)
    ref.index(ref_tokens, show_progress=False)
    n_cols = len(ref.scores["indptr"]) - 1      # bm25s's appended empty token has no column
    ref_vocab = {t: i for t, i in ref.vocab_dict.items() if i < n_cols}
    same_vocab = sorted(ref_vocab) == ours["tokens"]
    matrix_equal = False
    if same_vocab:
        perm = np.fromiter((ref_vocab[t] for t in ours["tokens"]), dtype=np.int64,
                           count=len(ours["tokens"]))
        rp = ref.scores["indptr"].astype(np.int64)
        lengths = rp[perm + 1] - rp[perm]
        if np.array_equal(lengths, np.diff(ours["indptr"])):
            starts = np.repeat(rp[perm], lengths)
            within = np.arange(lengths.sum(), dtype=np.int64) - np.repeat(
                np.cumsum(lengths) - lengths, lengths)
            gather = starts + within
            matrix_equal = (np.array_equal(ref.scores["data"][gather], ours["data"])
                            and np.array_equal(ref.scores["indices"][gather].astype(np.int64),
                                               ours["indices"].astype(np.int64))
                            and ref.scores["data"].dtype == ours["data"].dtype == np.float32)
    mine = bm25s_object(ours)
    scores_equal = True
    for q in queries:
        qt = tok.tokens(q)
        if not qt:
            continue
        if not np.array_equal(mine.get_scores(qt), ref.get_scores(qt)):
            scores_equal = False
            break
    return {"texts": len(index_texts), "parts": parts, "tokens_equal": tokens_equal,
            "same_vocab": same_vocab, "vocab": len(ours["tokens"]),
            "nnz": int(ours["indptr"][-1]), "matrix_equal": bool(matrix_equal),
            "queries": len(queries), "scores_equal": scores_equal}


# ------------------------------------------------------------------------------------
# The index job: build, save in bm25s's format, LOCK 3-5, the index manifest
# ------------------------------------------------------------------------------------
INDEX_FILES = ("data.csc.index.npy", "indices.csc.index.npy", "indptr.csc.index.npy",
               "vocab.index.json", "params.index.json", "retrieval_settings.json",
               "pid_offsets.json")


def disk_part_loader(paths: Paths, names: Sequence[str]):
    def load(i: int, fields: Tuple[str, ...]) -> dict:
        name = names[i]
        out = {}
        if "vocab" in fields:
            out["vocab"] = load_vocab(paths.vocab_file(name))
        arrays = [f for f in fields if f != "vocab"]
        if arrays:
            with np.load(paths.token_file(name)) as z:
                for f in arrays:
                    out[f] = z[f]
        return out
    return load


def read_passages(paths: Paths, names: Sequence[str], offsets: List[int],
                  pids: Sequence[int], columns=("title", "section", "text")) -> Dict[int, dict]:
    """The passages with the given global ids (pid = file offset + row)."""
    import pyarrow.parquet as pq

    out: Dict[int, dict] = {}
    pids = sorted(int(p) for p in pids)
    starts = np.asarray(offsets, dtype=np.int64)
    by_file: Dict[int, List[int]] = {}
    for pid in pids:
        k = int(np.searchsorted(starts, pid, side="right") - 1)
        by_file.setdefault(k, []).append(pid)
    for k, group in by_file.items():
        table = pq.read_table(paths.passage_file(names[k]), columns=list(columns))
        rows = [pid - offsets[k] for pid in group]
        sub = table.take(rows).to_pydict()
        for j, pid in enumerate(group):
            out[pid] = {c: sub[c][j] for c in columns}
        del table
    return out


def check_structure(index_dir: Path, n_passages: int, total_tokens: int, n_terms: int) -> dict:
    """LOCK 4 on the saved files, loaded the way step 25 will load them."""
    import bm25s

    r = bm25s.BM25.load(str(index_dir), mmap=True, load_corpus=False, show_progress=False)
    data, indices, indptr = r.scores["data"], r.scores["indices"], r.scores["indptr"]
    problems = []
    if int(r.scores["num_docs"]) != n_passages:
        problems.append(f"num_docs {r.scores['num_docs']} != passages {n_passages}")
    if len(indptr) != n_terms + 1 or int(indptr[0]) != 0 or int(indptr[-1]) != len(data):
        problems.append("indptr does not run from 0 to nnz over every column")
    if len(indices) != len(data):
        problems.append("data and indices differ in length")
    if data.dtype != np.float32 or indices.dtype != np.int32 or indptr.dtype != np.int64:
        problems.append(f"dtypes {data.dtype}/{indices.dtype}/{indptr.dtype}")
    widths = np.diff(np.asarray(indptr))
    if (widths <= 0).any():
        problems.append(f"{int((widths <= 0).sum())} empty or negative columns")
    # within each column the ids must strictly increase; checked in chunks
    col_starts = np.asarray(indptr[:-1], dtype=np.int64)
    bad_order = 0
    bad_values = 0
    max_id = -1
    chunk = 200_000_000
    for a in range(0, len(data), chunk):
        b = min(len(data), a + chunk)
        ids = np.asarray(indices[a:b]).astype(np.int64)
        vals = np.asarray(data[a:b])
        bad_values += int((~np.isfinite(vals) | (vals <= 0)).sum())
        if ids.size:
            max_id = max(max_id, int(ids.max()))
            prev = np.empty_like(ids)
            prev[1:] = ids[:-1]
            prev[0] = int(indices[a - 1]) if a > 0 else -1
            is_start = np.zeros(b - a, dtype=bool)
            lo, hi = np.searchsorted(col_starts, [a, b])
            is_start[col_starts[lo:hi] - a] = True
            bad_order += int((~((ids > prev) | is_start)).sum())
    if bad_order:
        problems.append(f"{bad_order} ids not increasing within their column")
    if bad_values:
        problems.append(f"{bad_values} scores not finite and positive")
    if max_id >= n_passages:
        problems.append(f"an id {max_id} beyond the last passage")
    vocab_ok = (len(r.vocab_dict) == n_terms + 1 and r.vocab_dict.get("") == n_terms)
    if not vocab_ok:
        problems.append("the vocabulary does not hold every column plus the empty token")
    params = json.loads((index_dir / "params.index.json").read_text(encoding="utf-8"))
    for key, want in (("k1", ret.K1), ("b", ret.B), ("method", ret.METHOD),
                      ("dtype", ret.DTYPE), ("int_dtype", ret.INT_DTYPE)):
        if params.get(key) != want:
            problems.append(f"params {key}={params.get(key)!r}, expected {want!r}")
    return {"problems": problems, "num_docs": int(r.scores["num_docs"]), "nnz": int(len(data)),
            "terms": n_terms, "total_tokens": total_tokens, "retriever": r}


def longest_sentence(text: str) -> str:
    sentences = wiki.split_sentences(text)
    if not sentences:
        return text
    return max(sentences, key=lambda s: (len(s.split()), -sentences.index(s)))


def known_items(retriever, passages: Dict[int, dict], tokenizer) -> dict:
    """LOCK 5: each sampled passage, queried by its title and longest sentence."""
    ranks = []
    ties = []
    for pid in sorted(passages):
        p = passages[pid]
        sentence = longest_sentence(p["text"])
        if len(sentence.split()) < KNOWN_MIN_SENTENCE_WORDS:
            sentence = p["text"]
        q = tokenizer.tokens(f"{p['title']} {sentence}")
        if not q:
            ranks.append(10 ** 9)
            ties.append(0)
            continue
        scores = retriever.get_scores(q)
        mine = scores[pid]
        ranks.append(1 + int((scores > mine).sum()))
        ties.append(int((scores == mine).sum()) - 1)
    ranks_a = np.asarray(ranks)
    n = len(ranks)
    return {"n": n,
            "recall1": float((ranks_a <= 1).mean()) if n else 0.0,
            "recall10": float((ranks_a <= KNOWN_K).mean()) if n else 0.0,
            "recall100": float((ranks_a <= 100).mean()) if n else 0.0,
            "mean_ties": float(np.mean(ties)) if n else 0.0,
            "max_rank": int(ranks_a.max()) if n else 0}


def index_manifest(index_dir: Path) -> dict:
    files = {}
    for name in INDEX_FILES:
        h, size = sha256_file(index_dir / name)
        files[name] = {"sha256": h, "bytes": size}
    return files


def verify_index_manifest(index_dir: Path) -> Optional[dict]:
    path = index_dir / "MANIFEST.json"
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    current = index_manifest(index_dir)
    if current != manifest["files"]:
        raise LockFailure("RESUME", "the finished index changed after its manifest was "
                                    "written; nothing was overwritten")
    return manifest


def index_job(root: Path, names: Sequence[str], shard_records: Dict[str, dict],
              log: Callable[[str], None] = print) -> dict:
    """Build (or verify) the index, then LOCK 3, 4 and 5."""
    paths = Paths(root)
    t0 = time.time()
    names = list(names)
    sizes = [int(shard_records[n]["passages"]) for n in names]
    offsets = [0]
    for s in sizes[:-1]:
        offsets.append(offsets[-1] + s)
    n_passages = int(sum(sizes))
    total_tokens = int(sum(int(shard_records[n]["tokens"]) for n in names))

    # LOCK 3 first: our builder against bm25s on real passages (fails fast)
    first = names[0]
    import pyarrow.parquet as pq

    with pq.ParquetFile(paths.passage_file(first)) as pf:
        cols = next(pf.iter_batches(batch_size=EXACT_PASSAGES,
                                    columns=["title", "text"])).to_pydict()
    texts = [ret.index_text(t, x) for t, x in zip(cols["title"], cols["text"])][:EXACT_PASSAGES]
    rng = np.random.default_rng(SEED)
    q_rows = rng.choice(len(texts), size=min(EXACT_QUERIES, len(texts)), replace=False)
    queries = [f"{cols['title'][i]} {longest_sentence(cols['text'][i])}" for i in sorted(q_rows)]
    lock3 = compare_with_bm25s(texts, EXACT_PARTS, queries)
    log(f"LOCK 3 on {len(texts):,} passages: {lock3}")
    if not (lock3["tokens_equal"] and lock3["same_vocab"] and lock3["matrix_equal"]
            and lock3["scores_equal"]):
        raise LockFailure("LOCK 3", f"our builder differs from bm25s on real passages: {lock3}")
    t_lock3 = time.time()

    index_dir = paths.index
    inputs = {n: {k: shard_records[n]["files"][k]["sha256"] for k in ("raw", "passages",
                                                                       "tokens", "vocab")}
              for n in names}
    manifest = verify_index_manifest(index_dir)
    built = False
    if manifest is None:
        if index_dir.exists():
            for leftover in index_dir.iterdir():   # an unfinished earlier attempt
                leftover.unlink()
        index_dir.mkdir(parents=True, exist_ok=True)
        index = build_index(len(names), disk_part_loader(paths, names), log=log)
        if index["num_docs"] != n_passages or index["total_tokens"] != total_tokens:
            raise LockFailure("LOCK 4", "the index's passage or token count differs from the "
                                        "files' records")
        r = bm25s_object(index)
        r.save(str(index_dir))
        settings = dict(ret.settings())
        settings.update({"settings_digest": ret.settings_digest(), "code_digest": code_digest(),
                         "versions": versions(), "hf_repo": HF_REPO, "hf_revision": HF_REVISION,
                         "inputs": inputs,
                         "num_docs": index["num_docs"], "avgdl": index["avgdl"],
                         "total_tokens": index["total_tokens"]})
        atomic_write_bytes(index_dir / "retrieval_settings.json", json_bytes(settings))
        atomic_write_bytes(index_dir / "pid_offsets.json", json_bytes(
            [{"file": n, "first_pid": o, "passages": s} for n, o, s in zip(names, offsets, sizes)]))
        n_terms = len(index["tokens"])
        avgdl = index["avgdl"]
        del index, r
        built = True
    else:
        settings = json.loads((index_dir / "retrieval_settings.json").read_text(encoding="utf-8"))
        if settings.get("settings_digest") != ret.settings_digest():
            raise LockFailure("RESUME", "the finished index was built with other settings")
        if (settings.get("inputs") != inputs or settings.get("code_digest") != code_digest()
                or int(manifest["num_docs"]) != n_passages
                or int(manifest["total_tokens"]) != total_tokens):
            raise LockFailure("RESUME", "the finished index was built from other corpus files "
                                        "or code; nothing was overwritten")
        n_terms = int(manifest["terms"])
        avgdl = float(manifest["avgdl"])
    t_build = time.time()

    lock4 = check_structure(index_dir, n_passages, total_tokens, n_terms)
    retriever = lock4.pop("retriever")
    if lock4["problems"]:
        raise LockFailure("LOCK 4", "; ".join(lock4["problems"]))
    t_lock4 = time.time()

    rng = np.random.default_rng(SEED)
    sample = rng.choice(n_passages, size=min(KNOWN_ITEMS, n_passages), replace=False)
    passages = read_passages(paths, names, offsets, sample)
    tok = ret.Tokenizer()
    # the sampled passages also extend LOCK 3's tokenizer check to every file
    sample_texts = [ret.index_text(passages[p]["title"], passages[p]["text"]) for p in sorted(passages)]
    sample_tokens_equal = tok.tokens_many(sample_texts) == ret.bm25s_reference_tokenize(sample_texts)
    if not sample_tokens_equal:
        raise LockFailure("LOCK 3", "the tokenizer differs from bm25s on the sampled passages")
    lock5 = known_items(retriever, passages, tok)
    log(f"LOCK 5: {lock5}")
    if lock5["recall10"] < KNOWN_MIN:
        raise LockFailure("LOCK 5", f"recall@{KNOWN_K} {lock5['recall10']:.3f} < {KNOWN_MIN}")
    t_lock5 = time.time()

    if manifest is None:
        manifest = {"step": STEP, "files": index_manifest(index_dir),
                    "num_docs": n_passages, "terms": n_terms, "nnz": lock4["nnz"],
                    "avgdl": avgdl, "total_tokens": total_tokens,
                    "settings_digest": ret.settings_digest(),
                    "hf_revision": HF_REVISION, "written": now_utc()}
        atomic_write_bytes(index_dir / "MANIFEST.json", json_bytes(manifest))
    samples = [{"pid": int(p), "title": passages[p]["title"], "section": passages[p]["section"],
                "words": " ".join(passages[p]["text"].split()[:40])}
               for p in sorted(passages)[:5]]
    return {"built": built, "manifest": manifest, "lock3": lock3,
            "lock3_sample_tokens_equal": sample_tokens_equal, "lock4": lock4, "lock5": lock5,
            "offsets": offsets, "samples": samples,
            "seconds": {"lock3": round(t_lock3 - t0, 1), "build": round(t_build - t_lock3, 1),
                        "lock4": round(t_lock4 - t_build, 1), "lock5": round(t_lock5 - t_lock4, 1),
                        "total": round(time.time() - t0, 1)}}


# ------------------------------------------------------------------------------------
# LOCK 2 and the corpus statistics
# ------------------------------------------------------------------------------------
def _percentile(hist: np.ndarray, q: float) -> int:
    total = int(hist.sum())
    if total == 0:
        return 0
    target = q * (total - 1)
    return int(np.searchsorted(np.cumsum(hist), target + 1, side="left"))


def check_format(records: List[dict]) -> dict:
    """LOCK 2 over the 15 files' records."""
    counts: Counter = Counter()
    word_hist = np.zeros(WORD_HIST_MAX + 1, dtype=np.int64)
    per_article = np.zeros(PER_ARTICLE_HIST_MAX + 1, dtype=np.int64)
    rows = passages = pipes = tokens = entries = zero = 0
    latest = ""
    for r in records:
        counts.update(r["counts"])
        word_hist += np.asarray(r["word_hist"], dtype=np.int64)
        per_article += np.asarray(r["per_article_hist"], dtype=np.int64)
        rows += r["rows"]
        passages += r["passages"]
        pipes += r["pipe_passages"]
        tokens += r["tokens"]
        entries += r["entries"]
        zero += r["zero_token_passages"]
        latest = max(latest, r["latest_modified"])
    non_empty = rows - counts["empty_text"]
    title_share = counts["title_line"] / non_empty if non_empty else 0.0
    pipe_share = pipes / passages if passages else 1.0
    problems = []
    if title_share < TITLE_LINE_MIN:
        problems.append(f"only {title_share:.4f} of articles start with a '# ' title line "
                        f"(needs >= {TITLE_LINE_MIN})")
    if pipe_share > TABLE_REMNANT_MAX:
        problems.append(f"{pipe_share:.4f} of passages contain a table remnant ' | ' "
                        f"(allowed <= {TABLE_REMNANT_MAX})")
    if int(word_hist[:wiki.MIN_PASSAGE_WORDS].sum()):
        problems.append("a passage has fewer than 5 words")
    empty_files = [r["name"] for r in records if r["passages"] == 0]
    if empty_files:
        problems.append(f"files with no passage: {empty_files}")
    if counts["articles"] != rows:
        problems.append(f"{rows} articles read but {counts['articles']} counted")
    nz = np.nonzero(word_hist)[0]
    stats = {
        "rows": rows, "non_empty": non_empty, "title_share": title_share,
        "title_line": counts["title_line"], "title_differs": counts["title_line_differs"],
        "title_missing": counts["title_line_missing"], "empty_text": counts["empty_text"],
        "articles_with_passages": counts["articles_with_passages"],
        "passages": passages, "pipe_passages": pipes, "pipe_share": pipe_share,
        "words_total": counts["passage_words"],
        "words_min": int(nz[0]) if nz.size else 0,
        "words_max": int(nz[-1]) if nz.size else 0,
        "words_max_capped": bool(nz.size and nz[-1] == WORD_HIST_MAX),
        "words_p5": _percentile(word_hist, 0.05), "words_p50": _percentile(word_hist, 0.50),
        "words_p95": _percentile(word_hist, 0.95),
        "words_mean": counts["passage_words"] / passages if passages else 0.0,
        "per_article_p50": _percentile(per_article, 0.50),
        "per_article_p95": _percentile(per_article, 0.95),
        "per_article_max": int(np.nonzero(per_article)[0][-1]) if per_article.any() else 0,
        "articles_no_passage": int(per_article[0]),
        "tables": counts["tables_dropped"], "table_lines": counts["table_lines_dropped"],
        "code_blocks": counts["code_blocks_dropped"], "code_lines": counts["code_lines_dropped"],
        "short_dropped": counts["passages_dropped_short"],
        "citations": counts["citations_removed"], "long_cut": counts["long_sentences_cut"],
        "headings": counts["headings"], "list_items": counts["list_items"],
        "sentences": counts["sentences"], "latest_modified": latest,
        "tokens": tokens, "entries": entries, "zero_token_passages": zero,
        "problems": problems,
    }
    return stats


# ------------------------------------------------------------------------------------
# The orchestrator (remote on Modal; local in --test) and the report
# ------------------------------------------------------------------------------------
def outputs_manifest(records: List[dict], index_out: dict, stats: dict) -> dict:
    return {
        "step": STEP,
        "design": "claude/step24-design.md",
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "files": {r["name"]: {"raw": r["files"]["raw"], "passages": r["files"]["passages"],
                              "tokens": r["files"]["tokens"], "vocab": r["files"]["vocab"],
                              "rows": r["rows"], "passages_count": r["passages"],
                              "tokens_count": r["tokens"]} for r in records},
        "index": index_out["manifest"],
        "index_dir": f"{CORPUS_VOLUME}:/{INDEX_NAME}",
        "pid_offsets": index_out["offsets"],
        "articles": stats["rows"],
        "passages": stats["passages"],
        "settings": ret.settings(),
        "settings_digest": ret.settings_digest(),
        "versions": records[0]["versions"] if records else {},
    }


def write_once(path: Path, data: bytes) -> str:
    if path.exists():
        if path.read_bytes() == data:
            return "unchanged"
        raise LockFailure("WRITE", f"{path.name} already exists with other content; "
                                   f"nothing was replaced")
    atomic_write_bytes(path, data)
    return "written"


def orchestrate(root: Path, listing_fn: Callable[[], Dict[str, Tuple[int, str]]],
                run_shards: Callable[[List[str], Dict[str, Tuple[int, str]]], List[dict]],
                run_index: Callable[[List[str], Dict[str, dict]], dict],
                log: Callable[[str], None] = print) -> dict:
    """Every stage in order; the report is written whatever happens."""
    paths = Paths(root)
    t0 = time.time()
    state: dict = {"status": "INCOMPLETE", "failure": None, "lock1": None, "records": None,
                   "stats": None, "index": None, "written": [], "started": now_utc()}
    try:
        expected = check_listing(listing_fn())
        state["expected"] = expected
        log(f"LOCK 1: the 15 files are listed at commit {HF_REVISION[:12]}")
        records = run_shards(list(FILES), expected)
        for r in records:
            if "lock_failure" in r:
                raise LockFailure(*r["lock_failure"])
            if r["files"]["raw"]["sha256"] != expected[r["name"]][1]:
                raise LockFailure("LOCK 1", f"{r['name']}: sha256 differs from the Hub's")
        state["records"] = records
        state["lock1"] = "PASS"
        stats = check_format(records)
        state["stats"] = stats
        if stats["problems"]:
            raise LockFailure("LOCK 2", "; ".join(stats["problems"]))
        log(f"LOCK 2: {stats['passages']:,} passages from {stats['rows']:,} articles")
        index_out = run_index(list(FILES), {r["name"]: r for r in records})
        if "lock_failure" in index_out:
            raise LockFailure(*index_out["lock_failure"])
        state["index"] = index_out
        manifest = outputs_manifest(records, index_out, stats)
        how = write_once(paths.manifest, json_bytes(manifest))
        state["written"].append((paths.manifest, how))
        state["status"] = "COMPLETE"
    except LockFailure as exc:
        state["failure"] = (exc.lock, exc.message)
    except Exception as exc:  # report the crash, then re-raise below
        state["failure"] = ("ERROR", f"{type(exc).__name__}: {exc}")
        state["traceback"] = traceback.format_exc()
    state["seconds"] = round(time.time() - t0, 1)
    text = render_report(state)
    paths.report.parent.mkdir(parents=True, exist_ok=True)
    paths.report.write_text(text, encoding="utf-8")
    log(text)
    return {"status": state["status"], "failure": state["failure"],
            "report": str(paths.report), "seconds": state["seconds"]}


def _rule(title: str) -> List[str]:
    return ["", "-" * 78, f"  {title}", "-" * 78]


def render_report(state: dict) -> str:
    L: List[str] = []
    L += ["=" * 78, "  TRIAGE - Step 24-1: the retrieval corpus and the BM25 index",
          f"  {now_utc()}", "=" * 78, "",
          "  Design: claude/step24-design.md, written before the build. Decisions (Ankur,",
          "  2026-10-27): C1 FineWiki (English, August 2025); C2 BM25 as DPR / Anserini",
          f"  (k1 {ret.K1}, b {ret.B}, Porter stemming, 33 Lucene stopwords). No detection",
          "  number is computed, and no techqa file is read."]
    failure = state.get("failure")
    lock_failed = failure[0] if failure else None

    def status(lock: str, ran: bool) -> str:
        if lock_failed == lock:
            return "FAIL"
        return "PASS" if ran else "NOT RUN"

    # LOCK 1
    L += _rule("LOCK 1 - the inputs: FineWiki at the pinned commit")
    L.append(f"    {HF_REPO} ({HF_REPO_TYPE}), commit {HF_REVISION}")
    records = state.get("records") or []
    if records:
        L.append(f"    {'file':<19}{'bytes':>16}  sha256 (= the Hub's LFS sha256)")
        for r in records:
            raw = r["files"]["raw"]
            L.append(f"    {r['name']:<19}{raw['bytes']:>16,}  {raw['sha256']}")
        L.append(f"    columns {', '.join(COLUMNS)}: present in every file")
        resumed = sum(1 for r in records if r.get("resumed"))
        if resumed:
            L.append(f"    {resumed} of {len(FILES)} files were already finished (resumed, re-hashed)")
    L.append(f"    {status('LOCK 1', state.get('lock1') == 'PASS')}")

    # LOCK 2
    L += _rule("LOCK 2 - the text format and the passages")
    st = state.get("stats")
    if st:
        L += [
            f"    articles read             {st['rows']:>14,}   (dataset card: {CARD_PAGES:,})",
            f"    line 1 is '# <title>'     {st['title_line']:>14,}   "
            f"({st['title_share']:.4%}; needs >= {TITLE_LINE_MIN:.0%})",
            f"      of these, title text differs from the title column: {st['title_differs']:,}",
            f"    articles with passages    {st['articles_with_passages']:>14,}   "
            f"(none: {st['articles_no_passage']:,})",
            f"    passages                  {st['passages']:>14,}",
            f"    words per passage         min {st['words_min']}, p5 {st['words_p5']}, "
            f"median {st['words_p50']}, p95 {st['words_p95']}, "
            f"max {'>=' if st['words_max_capped'] else ''}{st['words_max']}, "
            f"mean {st['words_mean']:.1f}",
            f"    passages per article      median {st['per_article_p50']}, "
            f"p95 {st['per_article_p95']}, max {st['per_article_max']}",
            f"    table remnants (' | ')    {st['pipe_passages']:>14,}   "
            f"({st['pipe_share']:.4%}; allowed <= {TABLE_REMNANT_MAX:.0%})",
            f"    dropped                   tables {st['tables']:,} ({st['table_lines']:,} lines), "
            f"code blocks {st['code_blocks']:,}, passages under 5 words {st['short_dropped']:,}",
            f"    removed                   citation markers {st['citations']:,}",
            f"    kept                      headings {st['headings']:,}, list items "
            f"{st['list_items']:,}, sentences {st['sentences']:,}",
            f"    long sentences cut        {st['long_cut']:,}",
            f"    tokens indexed            {st['tokens']:,} (passages with none: "
            f"{st['zero_token_passages']:,})",
            f"    latest date_modified      {st['latest_modified']}",
        ]
        for p in st["problems"]:
            L.append(f"    problem: {p}")
    L.append(f"    {status('LOCK 2', bool(st) and not st['problems'])}")

    idx = state.get("index")
    # LOCK 3
    L += _rule("LOCK 3 - our builder against bm25s's own code, on real passages")
    if idx:
        l3 = idx["lock3"]
        yes = lambda ok: "yes" if ok else "NO"
        L += [f"    tokenizer = bm25s.tokenize, on the first {l3['texts']:,} passages and the "
              f"{idx['lock5']['n']:,} sampled",
              f"    ones: {yes(l3['tokens_equal'] and idx['lock3_sample_tokens_equal'])}",
              f"    index of the first {l3['texts']:,} passages, built in {l3['parts']} parts, "
              f"against bm25s's index():",
              f"      the same {l3['vocab']:,} tokens: {yes(l3['same_vocab'])}",
              f"      the same ids and float32 scores in all {l3['nnz']:,} entries: "
              f"{yes(l3['matrix_equal'])}",
              f"      the same scores for {l3['queries']} queries: {yes(l3['scores_equal'])}"]
    L.append(f"    {status('LOCK 3', bool(idx))}")

    # LOCK 4
    L += _rule("LOCK 4 - the saved index (loaded as step 25 will load it)")
    if idx:
        l4 = idx["lock4"]
        m = idx["manifest"]
        L += [f"    documents N = passages: {l4['num_docs']:,}",
              f"    vocabulary {l4['terms']:,} (+ the empty token), nnz {l4['nnz']:,}, "
              f"avgdl {m['avgdl']:.4f}",
              "    indptr from 0 to nnz, no empty column; ids strictly increasing within each",
              "    column; every score finite and positive; params k1 0.9, b 0.4, lucene: yes",
              f"    loaded with bm25s (mmap=True): yes{'' if idx['built'] else ' (built earlier; manifest re-verified)'}"]
    L.append(f"    {status('LOCK 4', bool(idx))}")

    # LOCK 5
    L += _rule(f"LOCK 5 - known items ({KNOWN_ITEMS:,} passages, seed {SEED})")
    if idx:
        l5 = idx["lock5"]
        L += ["    query = the passage's title + its longest sentence",
              f"    recall@1 {l5['recall1']:.3f}   recall@{KNOWN_K} {l5['recall10']:.3f} "
              f"(needs >= {KNOWN_MIN})   recall@100 {l5['recall100']:.3f}",
              f"    passages tied with the source passage: mean {l5['mean_ties']:.2f}; "
              f"worst rank {l5['max_rank']:,}"]
    L.append(f"    {status('LOCK 5', bool(idx))}")

    if idx:
        L += _rule("SAMPLE PASSAGES (5 of the sampled ones; first 40 words)")
        for s in idx["samples"]:
            sec = f" > {s['section']}" if s["section"] else ""
            L.append(f"    [{s['pid']:,}] {s['title']}{sec}")
            for line in _wrap(s["words"], 70):
                L.append(f"        {line}")

    L += _rule("PHASE T (Ankur's rule: flag every Phase G step that touches Phase T)")
    L += ["    - No techqa file was read and no techqa item printed; the T5 retest is not",
          "      affected.",
          "    - After T7 (v1.0 frozen): 24-2 measures how many techqa grounded items have",
          "      their evidence passage in this corpus. Rule fixed in the design (section 8):",
          "      below 95%, their source articles are added and the index is rebuilt."]

    L += _rule("WRITTEN")
    if records:
        L.append(f"    {CORPUS_VOLUME}:/{CORPUS_NAME}/raw, passages, tokens, done: "
                 f"{len(records)} files each (sha256 in the manifest)")
    if idx:
        for name, info in idx["manifest"]["files"].items():
            L.append(f"    {CORPUS_VOLUME}:/{INDEX_NAME}/{name:<26}{info['bytes']:>15,}  "
                     f"{info['sha256'][:16]}...")
        L.append(f"    {CORPUS_VOLUME}:/{INDEX_NAME}/MANIFEST.json")
    for path, how in state.get("written", []):
        L.append(f"    {how:<10}{OUTPUTS_VOLUME}:/tables/{Path(path).name}")
    if records:
        slow = max(records, key=lambda r: r.get("seconds", {}).get("total", 0))
        L.append(f"    the slowest file took {slow.get('seconds', {}).get('total', 0) / 60:.1f} min")
    if idx:
        L.append(f"    index stage {idx['seconds']['total'] / 60:.1f} min "
                 f"(build {idx['seconds']['build'] / 60:.1f}, checks "
                 f"{(idx['seconds']['lock3'] + idx['seconds']['lock4'] + idx['seconds']['lock5']) / 60:.1f})")
    L.append(f"    wall clock {state.get('seconds', 0) / 60:.1f} min")

    L += ["", "=" * 78]
    if state["status"] == "COMPLETE":
        L += ["  STEP 24-1 COMPLETE. The corpus and the index are ready for step 25.",
              "  Next in this chat: wait for T7 (dataset chat), then T8-T14."]
    else:
        lock, msg = failure if failure else ("ERROR", "unknown")
        L += [f"  STEP 24-1 STOPPED at {lock}: nothing was marked complete.", ""]
        for line in _wrap(msg, 72):
            L.append(f"    {line}")
        if state.get("traceback"):
            L += ["", "  Traceback:"] + [f"    {x}" for x in state["traceback"].rstrip().split("\n")]
    L += ["", "  Fetch this report:",
          f"      modal volume get {OUTPUTS_VOLUME} {REPORT_NAME} outputs\\{REPORT_NAME}",
          "=" * 78]
    return "\n".join(L) + "\n"


def _wrap(text: str, width: int) -> List[str]:
    import textwrap

    return textwrap.wrap(text, width=width) or [""]


def gather_shards(map_fn: Callable, names: List[str],
                  expected: Dict[str, Tuple[int, str]]) -> List[dict]:
    """Run the 15 files through map_fn (Modal's .map) and collect their records in order.
    A LOCK failure comes back as a record; any other error stops the run here."""
    sizes = [expected[n][0] for n in names]
    shas = [expected[n][1] for n in names]
    out = []
    for name, res in zip(names, map_fn(names, sizes, shas)):
        if isinstance(res, BaseException):
            raise RuntimeError(f"{name}: {type(res).__name__}: {res}")
        out.append(res)
    if len(out) != len(names):
        raise RuntimeError(f"{len(out)} of {len(names)} files returned a result")
    return out


# ------------------------------------------------------------------------------------
# Modal: the app, its three functions and the entry point
# ------------------------------------------------------------------------------------
if modal is not None:
    _image = (
        modal.Image.debian_slim(python_version=PYTHON_VERSION)
        .pip_install(*PIP_PINS)
        .env({"DISABLE_TQDM": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
        .add_local_dir(str(CODE_ROOT / "src"), remote_path=f"{REMOTE_ROOT}/src",
                       ignore=["**/__pycache__/**", "**/*.pyc"])
    )
    try:
        _corpus_vol = modal.Volume.from_name(CORPUS_VOLUME, create_if_missing=True, version=2)
    except TypeError as _exc:  # pragma: no cover
        raise SystemExit("This Modal client is too old for v2 Volumes. "
                         "Run: pip install -U modal") from _exc
    _outputs_vol = modal.Volume.from_name(OUTPUTS_VOLUME)
    app = modal.App(APP_NAME, image=_image)
    _CORPUS_MOUNT = f"{REMOTE_ROOT}/{CORPUS_DIR}"

    @app.function(cpu=2.0, memory=16384, timeout=4 * 3600, max_containers=len(FILES),
                  volumes={_CORPUS_MOUNT: _corpus_vol},
                  retries=modal.Retries(max_retries=2, initial_delay=30.0, backoff_coefficient=2.0))
    def shard_remote(name: str, size: int, sha: str) -> dict:
        try:
            record = shard_job(Path(REMOTE_ROOT), name, size, sha)
        except LockFailure as exc:
            return {"name": name, "lock_failure": [exc.lock, exc.message]}
        _corpus_vol.commit()
        return record

    @app.function(cpu=4.0, memory=65536, timeout=8 * 3600,
                  volumes={_CORPUS_MOUNT: _corpus_vol},
                  retries=modal.Retries(max_retries=1, initial_delay=60.0))
    def index_remote(names: List[str], records: Dict[str, dict]) -> dict:
        _corpus_vol.reload()
        try:
            out = index_job(Path(REMOTE_ROOT), names, records)
        except LockFailure as exc:
            return {"lock_failure": [exc.lock, exc.message]}
        _corpus_vol.commit()
        return out

    @app.function(cpu=1.0, memory=4096, timeout=24 * 3600,
                  volumes={f"{REMOTE_ROOT}/outputs": _outputs_vol},
                  retries=modal.Retries(max_retries=1, initial_delay=60.0))
    def orchestrate_remote() -> dict:
        def run_shards(names, expected):
            return gather_shards(
                lambda n, s, h: shard_remote.map(n, s, h, return_exceptions=True,
                                                 wrap_returned_exceptions=False),
                names, expected)

        def run_index(names, records):
            return index_remote.remote(names, records)

        summary = orchestrate(Path(REMOTE_ROOT), hub_listing, run_shards, run_index)
        _outputs_vol.commit()
        return summary

    @app.local_entrypoint()
    def main() -> None:
        print(f"Step 24-1 on Modal (app {APP_NAME}). The run continues if this terminal "
              f"disconnects (use --detach).")
        summary = orchestrate_remote.remote()
        print(f"\nStep 24-1 {summary['status']}"
              + (f" at {summary['failure'][0]}" if summary["failure"] else ""))
        print(f"Fetch the report:\n    modal volume get {OUTPUTS_VOLUME} {REPORT_NAME} "
              f"outputs\\{REPORT_NAME}")


_REAL_ITER = iter_index_texts     # kept for the tests that replace iter_index_texts


# ------------------------------------------------------------------------------------
# Local runners (the same LOCK handling as the Modal wrappers)
# ------------------------------------------------------------------------------------
def shard_call(root: Path, name: str, size: int, sha: str, downloader) -> dict:
    try:
        return shard_job(root, name, size, sha, downloader=downloader)
    except LockFailure as exc:
        return {"name": name, "lock_failure": [exc.lock, exc.message]}


def index_call(root: Path, names: List[str], records: Dict[str, dict], log=lambda s: None) -> dict:
    try:
        return index_job(root, names, records, log=log)
    except LockFailure as exc:
        return {"lock_failure": [exc.lock, exc.message]}


def run_local(root: Path, listing: Dict[str, Tuple[int, str]], downloader,
              log=lambda s: None) -> dict:
    """The whole step on a local root, as the Modal orchestrator runs it."""
    def run_shards(names, expected):
        return [shard_call(root, n, expected[n][0], expected[n][1], downloader) for n in names]

    def run_index(names, records):
        return index_call(root, names, records, log=log)

    return orchestrate(root, lambda: listing, run_shards, run_index, log=log)


# ------------------------------------------------------------------------------------
# --test: synthetic FineWiki files, every LOCK, the builder against bm25s
# ------------------------------------------------------------------------------------
_WORDS = None


def _vocab(rng: np.random.Generator, n: int = 6000) -> List[str]:
    letters = "abcdefghijklmnopqrstuvwxyz"
    out = set()
    while len(out) < n:
        k = int(rng.integers(3, 10))
        out.add("".join(letters[int(i)] for i in rng.integers(0, 26, size=k)))
    return sorted(out)


def _sentence(rng, words, n_words=None) -> str:
    n = int(n_words or rng.integers(6, 28))
    idx = np.minimum(rng.zipf(1.3, size=n) - 1, len(words) - 1)
    toks = [words[int(i)] for i in idx]
    extras = ["Dr. Smith", "the U.S. Army", "1,538", "3.14", "No. 5", "J. R. Tolkien",
              "\u00c9mile", "St. Louis", "(see below)", "\u201cquoted\u201d", "e.g. this"]
    if rng.random() < 0.3:
        toks.insert(int(rng.integers(0, len(toks))), extras[int(rng.integers(0, len(extras)))])
    s = " ".join(toks)
    s = s[0].upper() + s[1:]
    end = "." if rng.random() < 0.9 else ("?" if rng.random() < 0.5 else "!")
    cite = "" if rng.random() < 0.6 else f"[{int(rng.integers(1, 40))}]"
    return s + end + cite


def _article(rng, words, title: str, title_line=True, pipes_inline=False) -> str:
    lines = []
    if title_line:
        lines.append(f"# {title}")
    for _ in range(int(rng.integers(1, 4))):
        lines.append(" ".join(_sentence(rng, words) for _ in range(int(rng.integers(1, 6)))))
    for s in range(int(rng.integers(0, 4))):
        lines.append("")
        lines.append(f"## Section {s} {words[int(rng.integers(0, 50))]}")
        for _ in range(int(rng.integers(1, 4))):
            lines.append(" ".join(_sentence(rng, words) for _ in range(int(rng.integers(1, 7)))))
        if rng.random() < 0.4:
            for _ in range(int(rng.integers(1, 4))):
                lines.append(f"- {_sentence(rng, words, 5)[:-1]}")
        if rng.random() < 0.3:
            lines += ["| A | B |", "| --- | --- |", f"| {words[1]} | 2,578 |"]
        if pipes_inline:
            lines.append(f"{words[2]} | {words[3]} | {words[4]} | 12")
        if rng.random() < 0.3:
            lines.append("")
            lines.append(f"### Sub {s}")
            lines.append(" ".join(_sentence(rng, words) for _ in range(int(rng.integers(1, 5)))))
    return "\n".join(lines)


def _write_finewiki(path: Path, n_articles: int, seed: int, page0: int, words: List[str],
                    title_line=True, pipes_inline=False, drop_text=False,
                    stamp_type="string") -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    titles = [f"Title {page0 + i} {words[int(rng.integers(0, len(words)))]}" for i in range(n_articles)]
    texts = [_article(rng, words, t, title_line=title_line, pipes_inline=pipes_inline)
             for t in titles]
    if n_articles > 3:
        texts[1] = ""                                   # an empty page
        texts[2] = f"# {titles[2]}\n| x | y |\n| 1 | 2 |"   # a page with tables only
    cols = {
        "text": texts,
        "id": [f"enwiki/{page0 + i}" for i in range(n_articles)],
        "wikiname": ["enwiki"] * n_articles,
        "page_id": [page0 + i for i in range(n_articles)],
        "title": titles,
        "url": [f"https://en.wikipedia.org/wiki/{page0 + i}" for i in range(n_articles)],
        "version": [10_000_000 + page0 + i for i in range(n_articles)],
        "wikitext": ["{{x}}"] * n_articles,
        "infoboxes": ["[]"] * n_articles,
        "has_math": [False] * n_articles,
    }
    if stamp_type == "string":
        cols["date_modified"] = [f"2025-0{1 + (i % 7)}-1{i % 10}T12:00:00Z" for i in range(n_articles)]
    else:
        cols["date_modified"] = pa.array(
            [datetime(2025, 1 + (i % 7), 10 + (i % 10), 12, tzinfo=timezone.utc)
             for i in range(n_articles)], type=pa.timestamp("s", tz="UTC"))
    if drop_text:
        del cols["text"]
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path, row_group_size=64)


class _Fixture:
    """A synthetic Hub: FINEWIKI-like files, a listing and a downloader."""

    def __init__(self, base: Path, n_files: int = 3, n_articles: int = 120, **kw):
        self.base = Path(base)
        self.hub = self.base / "hub"
        self.root = self.base / "root"
        self.names = tuple(f"000_{i:05d}.parquet" for i in range(n_files))
        words = _vocab(np.random.default_rng(7))
        for i, name in enumerate(self.names):
            _write_finewiki(self.hub / name, n_articles, seed=100 + i, page0=1000 * (i + 1),
                            words=words, **kw)
        self.listing = {n: (sha256_file(self.hub / n)[1], sha256_file(self.hub / n)[0])
                        for n in self.names}
        self.root.mkdir(parents=True, exist_ok=True)

    def downloader(self, name: str, dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / name
        shutil.copyfile(self.hub / name, out)
        return out


@contextlib.contextmanager
def _patched(**values):
    g = globals()
    old = {k: g[k] for k in values}
    g.update(values)
    try:
        yield
    finally:
        g.update(old)


def _random_texts(rng, n: int) -> List[str]:
    pieces = ["The", "the", "THE", "and", "of", "Caf\u00e9", "na\u00efve", "1,538", "3.14", "x",
              "I", "A", "don't", "John's", "e-mail", "snake_case", "\u00fcber", "\u03b1\u03b2\u03b3",
              "\u4e2d\u6587", "--", "...", "(", ")", "Running", "runs", "ran", "generalization",
              "International", "s", "t", "2026", "0", "\u00e9t\u00e9", "\u2013", "IS", "Into", "with"]
    out = []
    for _ in range(n):
        k = int(rng.integers(0, 30))
        out.append(" ".join(pieces[int(i)] for i in rng.integers(0, len(pieces), size=k)))
    return out


def _zipf_parts(rng, n_docs: int, parts: int) -> List[List[str]]:
    words = _vocab(rng, 3000) + list(ret.STOPWORDS)
    texts = []
    for d in range(n_docs):
        n = int(rng.integers(0, 60)) if d % 97 else 0          # some passages with no token
        idx = np.minimum(rng.zipf(1.2, size=n) - 1, len(words) - 1)
        texts.append(f"Title {d % 50}\n" + " ".join(words[int(i)] for i in idx) if n else "the of")
    bounds = np.linspace(0, n_docs, parts + 1).astype(int)
    return [texts[bounds[k]:bounds[k + 1]] for k in range(parts)]


def run_tests() -> int:
    try:
        import bm25s
        import pyarrow.parquet as pq
        import Stemmer  # noqa: F401
    except ImportError as exc:
        print(f"Missing package for --test ({exc}). Install once:")
        print("    pip install bm25s==0.3.15 PyStemmer==3.1.0 pyarrow")
        return 1

    results: List[Tuple[str, bool, str]] = []

    def check(name: str, fn: Callable[[], object]) -> None:
        try:
            out = fn()
            ok = out is None or out is True
            results.append((name, ok, "" if ok else f"returned {out!r}"))
        except Exception as exc:  # pragma: no cover
            results.append((name, False, f"{type(exc).__name__}: {exc}\n"
                                         f"{traceback.format_exc(limit=3)}"))

    # ---------------- src/corpus.py ----------------
    def t_title():
        p, c = wiki.make_passages("# Alpha Beta\nOne two three four five six seven.", "Alpha Beta")
        assert c["title_line"] == 1 and c["title_line_differs"] == 0 and len(p) == 1
        p, c = wiki.make_passages("# Alpha  Beta \nOne two three four five six.", "Alpha Beta")
        assert c["title_line_differs"] == 0
        p, c = wiki.make_passages("# Other\nOne two three four five six.", "Alpha")
        assert c["title_line_differs"] == 1 and len(p) == 1
        p, c = wiki.make_passages("One two three four five six seven.", "Alpha")
        assert c["title_line_missing"] == 1 and len(p) == 1
        p, c = wiki.make_passages("", "Alpha")
        assert c["empty_text"] == 1 and p == [] and c["articles"] == 1
        p, c = wiki.make_passages(None, "Alpha")
        assert c["empty_text"] == 1 and p == []
        p, c = wiki.make_passages("\n\n# Alpha\nOne two three four five six.", "Alpha")
        assert c["title_line"] == 1 and len(p) == 1
        p, c = wiki.make_passages("## Not a title\nBody one two three four five.", "Alpha")
        assert c["title_line_missing"] == 1 and c["title_line"] == 0
        assert p[0]["section"] == "Not a title", p
    check("corpus: the '# title' line is recognised, compared and counted", t_title)

    def t_sections():
        t = ("# T\nLead one two three four five.\n\n## History\nH one two three four five.\n"
             "\n### Early\nE one two three four five.\n\n## Legacy\nL one two three four five.")
        p, c = wiki.make_passages(t, "T")
        assert [x["section"] for x in p] == ["", "History", "History > Early", "Legacy"], p
        assert [x["seq"] for x in p] == [0, 1, 2, 3]
        assert c["headings"] == 3
        assert all("#" not in x["text"] for x in p)
    check("corpus: headings open sections; passages never cross them", t_sections)

    def t_drops():
        t = ("# T\nBefore the table one two three four.\n| a | b |\n| --- | --- |\n| 1 | 2 |\n"
             "After the table one two three four.\n```\ncode line one\ncode line two\n```\n"
             "After the code one two three four.\n  | c | d |")
        p, c = wiki.make_passages(t, "T")
        txt = " ".join(x["text"] for x in p)
        assert "|" not in txt and "code line" not in txt and "```" not in txt, txt
        assert c["tables_dropped"] == 2 and c["table_lines_dropped"] == 4, c
        assert c["code_blocks_dropped"] == 1 and c["code_lines_dropped"] == 4, c
        assert "After the code" in txt and "After the table" in txt
        p, c = wiki.make_passages("# T\nText one two three four five.\n```\nnever closed", "T")
        assert c["code_block_unclosed"] == 1
    check("corpus: tables and fenced code are dropped and counted", t_drops)

    def t_lists():
        t = "# T\nItems follow here now:\n- First item text\n  - Nested item text!\n3. Third item;"
        p, c = wiki.make_passages(t, "T")
        assert c["list_items"] == 3, c
        assert p[0]["text"] == ("Items follow here now: First item text. Nested item text! "
                                "Third item;"), p[0]["text"]
    check("corpus: list items lose their marker and end like sentences", t_lists)

    def t_citations():
        line = "Alpha beta.[1][2] Gamma [a] delta [note 3] eps [citation needed], zeta [1990] eta."
        cleaned, n = wiki.clean_inline(line)
        assert cleaned == "Alpha beta. Gamma delta eps, zeta eta.", cleaned
        assert n == 6, n
        cleaned, n = wiki.clean_inline("No markers   here  .")
        assert n == 0 and cleaned == "No markers here ."
    check("corpus: inline citation markers are removed", t_citations)

    def t_sentences():
        s = wiki.split_sentences(
            "He was born in 1990. The value was 5.3. Then c. 1500 it moved. In the U.S. Army "
            "he served. Dr. Who arrived! Why? \u00c9tienne came. J. R. R. Tolkien wrote. "
            "\"Quoted.\" (Bracketed.) Fig. 3 shows it. Done")
        assert s == ["He was born in 1990.", "The value was 5.3.", "Then c. 1500 it moved.",
                     "In the U.S. Army he served.", "Dr. Who arrived!", "Why?",
                     "\u00c9tienne came.", "J. R. R. Tolkien wrote.", "\"Quoted.\"",
                     "(Bracketed.)", "Fig. 3 shows it.", "Done"], s
        assert wiki.split_sentences("") == []
        assert wiki.split_sentences("lower case after. stop here") == ["lower case after. stop here"]
    check("corpus: the sentence rule (abbreviations, initials, acronyms, quotes)", t_sentences)

    def words(n, w="w"):
        return " ".join(f"{w}{i}" for i in range(n))

    def t_pack():
        P = lambda units: [sum(w for _, w in g) for g in wiki.pack([(f"s{i}", w) for i, w in enumerate(units)])]
        assert P([40, 40, 40]) == [120], P([40, 40, 40])         # closes at >= 100
        assert P([60, 80]) == [60, 80]                            # 140 > 130 and 60 >= 50
        assert P([40, 100]) == [140]                              # 40 < 50: keep together
        assert P([100, 10]) == [110]                              # tail < 30 joins previous
        assert P([100, 30]) == [100, 30]                          # tail >= 30 stands
        assert P([10]) == [10]                                    # lone tail stands
        assert P([50, 50, 50, 50, 20]) == [100, 120], P([50, 50, 50, 50, 20])
        assert P([95, 30, 40]) == [125, 40], P([95, 30, 40])      # 95 is not yet 100
        t = f"# T\n{words(3)}.\n\n## S\n{words(60, 'W')}. {words(80, 'W')}."
        p, c = wiki.make_passages(t, "T")
        assert [x["n_words"] for x in p] == [60, 80] and c["passages_dropped_short"] == 1, p
        assert all(x["section"] == "S" for x in p)
    check("corpus: packing (100 target, 130 soft max, 30-word tail, 5-word floor)", t_pack)

    def t_long():
        t = f"# T\n{words(320)}."
        p, c = wiki.make_passages(t, "T")
        assert c["long_sentences_cut"] == 1
        assert [x["n_words"] for x in p] == [100, 100, 120], [x["n_words"] for x in p]
        assert " ".join(x["text"] for x in p) == words(320) + "."
        p, c = wiki.make_passages(f"# T\n{words(170)}.", "T")
        assert [x["n_words"] for x in p] == [100, 70] and c["long_sentences_cut"] == 1, p
        p, c = wiki.make_passages(f"# T\n{words(150)}.", "T")
        assert [x["n_words"] for x in p] == [150] and c["long_sentences_cut"] == 0, p
    check("corpus: a sentence over 150 words is cut into 100-word pieces", t_long)

    def t_counts():
        rng = np.random.default_rng(1)
        vocab = _vocab(rng, 500)
        total = Counter()
        for i in range(40):
            p, c = wiki.make_passages(_article(rng, vocab, f"T{i}"), f"T{i}")
            total.update(c)
            for x in p:
                assert x["n_words"] == len(x["text"].split()) >= wiki.MIN_PASSAGE_WORDS
                assert x["seq"] == p.index(x)
                assert "| " not in x["text"] and not x["text"].startswith("#")
        assert total["articles"] == 40 and total["passages"] > 40
        assert total["passage_words"] > 0 and total["citations_removed"] > 0
    check("corpus: n_words, seq and counts on random articles", t_counts)

    # ---------------- src/retrieval.py ----------------
    def t_tokenizer():
        rng = np.random.default_rng(2)
        texts = _random_texts(rng, 3000) + [
            "", "   ", "The THE the", "Caf\u00e9 caf\u00e9", "1,538 \u00b0C", "John's don't",
            "Running ran runs", "\u00c9mile \u00e9t\u00e9 \u00fcber", "x y z 1 2 3",
            ret.index_text("Title (film)", "Body text, here.")]
        ours = ret.Tokenizer().tokens_many(texts)
        ref = ret.bm25s_reference_tokenize(texts)
        assert ours == ref
        small = ret.Tokenizer(max_cache=5)
        assert small.tokens_many(texts) == ref          # a bounded cache changes nothing
        assert ret.Tokenizer().tokens("The x and 1 Running") == ["x", "1", "run"]
        assert ret.Tokenizer().tokens("John's us as is ms 's") == ["john", "s", "us", "ms", "s"]
        assert all(t for text in texts for t in ret.Tokenizer().tokens(text))   # never empty
    check("retrieval: Tokenizer = bm25s.tokenize on 3,010 texts", t_tokenizer)

    def t_settings():
        assert tuple(sorted(ret.STOPWORDS)) == tuple(sorted(bm25s.stopwords.STOPWORDS_EN))
        assert len(ret.STOPWORDS) == 33
        assert (ret.K1, ret.B, ret.METHOD) == (0.9, 0.4, "lucene")
        assert ret.TOKEN_PATTERN == r"(?u)\b\w+\b" and ret.STEMMER_ALGORITHM == "porter"
        assert ret.SHORT_WORD_MAX == 2 and ret.stem_word("s") == "s" and ret.stem_word("us") == "us"
        assert ret.stem_word("running") == "run" and ret.stem_words(["ponies", "a"]) == ["poni", "a"]

        class _Empty:
            def stemWord(self, w):
                return ""
        saved = ret._STEMMER
        try:
            ret._STEMMER = _Empty()
            assert ret.stem_word("xyz") == "xyz" and ret.stem_word("ab") == "ab"
        finally:
            ret._STEMMER = saved
        assert ret.index_text("A", "b c") == "A\nb c"
        d = ret.settings_digest()
        assert d == ret.settings_digest() and len(d) == 64
        s = ret.settings()
        assert s["k1"] == 0.9 and s["b"] == 0.4 and s["stopwords_before_stemming"]
    check("retrieval: the fixed settings (C2) and their digest", t_settings)

    # ---------------- the builder ----------------
    def t_builder_exact():
        rng = np.random.default_rng(3)
        parts_texts = _zipf_parts(rng, 2400, 3)
        texts = [t for part in parts_texts for t in part]
        queries = [texts[i] for i in range(0, len(texts), 37)] + ["unknownword the", "of"]
        out = compare_with_bm25s(texts, 3, queries)
        assert out["tokens_equal"] and out["same_vocab"] and out["matrix_equal"] \
            and out["scores_equal"], out
        assert out["nnz"] > 10_000
    check("builder: 3 parts = bm25s's own index(), entry for entry; scores identical", t_builder_exact)

    def t_builder_parts():
        rng = np.random.default_rng(4)
        texts = [t for part in _zipf_parts(rng, 900, 1) for t in part]
        built = []
        for k in (1, 2, 5):
            bounds = np.linspace(0, len(texts), k + 1).astype(int)
            counted = [count_terms(texts[bounds[i]:bounds[i + 1]], ret.Tokenizer()) for i in range(k)]
            built.append(build_index(k, lambda i, f, c=counted: c[i]))
        for b in built[1:]:
            assert b["tokens"] == built[0]["tokens"]
            for key in ("data", "indices", "indptr"):
                assert np.array_equal(b[key], built[0][key]), key
            assert b["avgdl"] == built[0]["avgdl"] and b["num_docs"] == 900
    check("builder: the same arrays whether the corpus comes in 1, 2 or 5 parts", t_builder_parts)

    def t_count_batches():
        rng = np.random.default_rng(6)
        texts = [t for part in _zipf_parts(rng, 700, 1) for t in part]
        whole = count_terms(texts, ret.Tokenizer())
        with _patched(COUNT_BATCH=37):
            batched = count_terms(texts, ret.Tokenizer())
        for key in ("doc", "term", "tf", "dl"):
            assert np.array_equal(whole[key], batched[key]), key
        assert whole["vocab"] == batched["vocab"]
        # term counts equal a plain Counter per passage
        tok = ret.Tokenizer()
        for d in (0, 1, 2, 350, 699):
            c = Counter(tok.tokens(texts[d]))
            rows = whole["doc"] == d
            got = {whole["vocab"][t]: int(f) for t, f in zip(whole["term"][rows], whole["tf"][rows])}
            assert got == dict(c) and whole["dl"][d] == sum(c.values()), d
    check("builder: term counts per passage, the same in batches of 37", t_count_batches)

    def t_builder_detects():
        rng = np.random.default_rng(5)
        texts = [t for part in _zipf_parts(rng, 600, 1) for t in part]
        real = ret.B
        try:
            ret.B = 0.75
            counted = [count_terms(texts, ret.Tokenizer())]
            wrong = build_index(1, lambda i, f: counted[0])
        finally:
            ret.B = real
        ref = bm25s.BM25(k1=0.9, b=0.4, method="lucene")
        ref.index(ret.bm25s_reference_tokenize(texts), show_progress=False)
        assert not np.array_equal(np.sort(wrong["data"]), np.sort(ref.scores["data"]))
    check("builder: another b gives other scores (the comparison has power)", t_builder_detects)

    def t_scores_formula():
        # one hand-computed entry: N=2 docs, df=1, tf=2, dl=3, avgdl=2.5
        doc = np.array([0], np.int32); g = np.array([0], np.int32)
        tf = np.array([2], np.int32); dl = np.array([3, 2], np.int32)
        idf = idf_lucene(np.array([1]), 2)
        assert idf[0] == np.float32(math.log(1 + (2 - 1 + 0.5) / (1 + 0.5)))
        s = term_scores(doc, g, tf, dl, idf, 2.5)
        want = np.float32(float(idf[0]) * (2 / (0.9 * ((1 - 0.4) + 0.4 * 3 / 2.5) + 2)))
        assert s.dtype == np.float32 and s[0] == want, (s, want)
    check("builder: the lucene formula on a hand-computed entry", t_scores_formula)

    # ---------------- end to end on a synthetic Hub ----------------
    tmp_root = Path(tempfile.mkdtemp(prefix="s24test_"))
    try:
        def t_shard_checks():
            fx = _Fixture(tmp_root / "shardchk", n_files=1, n_articles=30)
            n = fx.names[0]
            size, sha = fx.listing[n]
            p = Paths(fx.root)
            try:
                shard_job(fx.root, n, size, "e" * 64, fx.downloader)
                raise AssertionError("a wrong sha256 was accepted")
            except LockFailure as exc:
                assert exc.lock == "LOCK 1"
            assert not p.done_file(n).exists() and not p.passage_file(n).exists()
            rec = shard_job(fx.root, n, size, sha, fx.downloader)
            assert rec["resumed"] is False and p.done_file(n).exists()
            again = shard_job(fx.root, n, size, sha, fx.downloader)
            assert again["resumed"] is True and again["files"] == rec["files"]
            try:
                shard_job(fx.root, n, size, "d" * 64, fx.downloader)
                raise AssertionError("a finished file was accepted under another sha256")
            except LockFailure as exc:
                assert exc.lock == "LOCK 1"
            with _patched(iter_index_texts=_skip_first):
                try:
                    shard_job(tmp_root / "shardchk2", n, size, sha, fx.downloader)
                    raise AssertionError("a passage lost between writing and counting was accepted")
                except LockFailure as exc:
                    assert exc.lock == "LOCK 2", exc
            real_make = wiki.make_passages

            def miscount(text, title):
                passages, c = real_make(text, title)
                c["articles"] = 0
                return passages, c
            with _patched(wiki=_RetProxy(wiki, make_passages=miscount)):
                try:
                    shard_job(tmp_root / "shardchk3", n, size, sha, fx.downloader)
                    raise AssertionError("an article count that differs from the rows was accepted")
                except LockFailure as exc:
                    assert exc.lock == "LOCK 2", exc
        check("shard: a wrong sha256, a resumed file, a lost passage and a miscount are "
              "each stopped", t_shard_checks)

        def t_check_format():
            base = {"name": "f", "counts": {"articles": 10, "title_line": 10, "passage_words": 300},
                    "word_hist": [0] * (WORD_HIST_MAX + 1), "per_article_hist":
                    [0] * (PER_ARTICLE_HIST_MAX + 1), "rows": 10, "passages": 3,
                    "pipe_passages": 0, "tokens": 300, "entries": 200,
                    "zero_token_passages": 0, "latest_modified": "2025-08-01T00:00:00Z"}
            base["word_hist"][100] = 3
            base["per_article_hist"][1] = 3
            base["per_article_hist"][0] = 7
            ok = check_format([base])
            assert ok["problems"] == [] and ok["words_p50"] == 100, ok["problems"]
            def bad(**change):
                r = json.loads(json.dumps(base))
                for k, v in change.items():
                    if k.startswith("c_"):
                        r["counts"][k[2:]] = v
                    else:
                        r[k] = v
                return check_format([r])["problems"]
            assert any("title line" in x for x in bad(c_title_line=5))
            assert any("table remnant" in x for x in bad(pipe_passages=1))
            hist = list(base["word_hist"]); hist[4] = 1
            assert any("fewer than 5" in x for x in bad(word_hist=hist))
            assert any("no passage" in x for x in bad(passages=0))
            assert any("counted" in x for x in bad(c_articles=11))
        check("LOCK 2: each format check (title lines, ' | ', short passages, empty files, "
              "counts) reports", t_check_format)

        def t_assembler():
            asm = CscAssembler(np.array([2, 1], dtype=np.int64))
            asm.add(np.array([0], np.int32), np.array([0], np.int32), np.array([1.0], np.float32))
            try:
                asm.finish()
                raise AssertionError("an unfilled column was accepted")
            except LockFailure as exc:
                assert exc.lock == "LOCK 4"
            asm.add(np.array([1, 1], np.int32), np.array([0, 1], np.int32),
                    np.array([2.0, 3.0], np.float32))
            data, ind, ptr = asm.finish()
            assert data.tolist() == [1.0, 2.0, 3.0] and ind.tolist() == [0, 1, 1]
            assert ptr.tolist() == [0, 2, 3]
        check("builder: the assembler stops when a column is not filled exactly", t_assembler)

        def t_gather():
            names = ["a", "b", "c"]
            expected = {"a": (1, "x"), "b": (2, "y"), "c": (3, "z")}
            seen = []

            def ok_map(n, s, h):
                seen.append((list(n), list(s), list(h)))
                return [{"name": x} for x in n]
            assert [r["name"] for r in gather_shards(ok_map, names, expected)] == names
            assert seen == [(names, [1, 2, 3], ["x", "y", "z"])]
            lock = gather_shards(lambda n, s, h: [{"name": "a"}, {"name": "b", "lock_failure":
                                 ["LOCK 1", "m"]}, {"name": "c"}], names, expected)
            assert lock[1]["lock_failure"] == ["LOCK 1", "m"]
            for bad in ([{"name": "a"}, ValueError("boom"), {"name": "c"}], [{"name": "a"}]):
                try:
                    gather_shards(lambda n, s, h, b=bad: b, names, expected)
                    raise AssertionError("an error or a missing result was accepted")
                except RuntimeError:
                    pass
            # a LOCK failure travels through pickling (as Modal sends it)
            import pickle
            exc = pickle.loads(pickle.dumps(LockFailure("LOCK 2", "why")))
            assert isinstance(exc, LockFailure) and exc.lock == "LOCK 2" and exc.message == "why"
        check("modal: results gathered in order; an error or a missing result stops the run",
              t_gather)

        fx = _Fixture(tmp_root / "clean")
        small_batches = dict(ROW_GROUP=64, READ_BATCH=17, COUNT_BATCH=50)
        with _patched(FILES=fx.names, KNOWN_ITEMS=300, EXACT_PASSAGES=400, EXACT_QUERIES=50,
                      **small_batches):
            summary = run_local(fx.root, fx.listing, fx.downloader)
            paths = Paths(fx.root)

            def t_clean():
                assert summary["status"] == "COMPLETE", summary
                text = paths.report.read_text(encoding="utf-8")
                for lock in ("LOCK 1", "LOCK 2", "LOCK 3", "LOCK 4", "LOCK 5"):
                    assert _lock_status(text, lock) == "PASS", (lock, _lock_status(text, lock))
                assert "FAIL" not in text and "STEP 24-1 COMPLETE" in text
                for n in fx.names:
                    assert fx.listing[n][1] in text
                assert "techqa" in text and "No techqa file was read" in text
            check("end to end: a clean synthetic run passes LOCK 1-5 and says COMPLETE", t_clean)

            def t_outputs():
                man = json.loads(paths.manifest.read_text())
                idx_man = json.loads((paths.index / "MANIFEST.json").read_text())
                assert man["index"] == idx_man and man["hf_revision"] == HF_REVISION
                total = 0
                for n in fx.names:
                    rec = json.loads(paths.done_file(n).read_text())
                    rows = pq.read_metadata(paths.passage_file(n)).num_rows
                    assert rows == rec["passages"] == man["files"][n]["passages_count"]
                    total += rows
                    assert sha256_file(paths.raw_file(n))[0] == fx.listing[n][1]
                assert man["passages"] == total == idx_man["num_docs"]
                offs = json.loads((paths.index / "pid_offsets.json").read_text())
                assert [o["first_pid"] for o in offs] == man["pid_offsets"]
                r = bm25s.BM25.load(str(paths.index), mmap=True, show_progress=False)
                assert r.scores["num_docs"] == total and r.k1 == 0.9 and r.b == 0.4
                st = json.loads((paths.index / "retrieval_settings.json").read_text())
                assert st["settings_digest"] == ret.settings_digest()
                # a passage found by its own text, through the saved index
                t = pq.read_table(paths.passage_file(fx.names[1]), columns=["title", "text"])
                row = 3
                q = ret.Tokenizer().tokens(ret.index_text(t["title"][row].as_py(), t["text"][row].as_py()))
                best = int(np.argmax(r.get_scores(q)))
                assert best == man["pid_offsets"][1] + row, (best, man["pid_offsets"])
            check("end to end: passages, offsets, manifests and the saved index agree", t_outputs)

            before = {f: sha256_file(paths.index / f)[0] for f in INDEX_FILES
                      if (paths.index / f).exists()}
            summary2 = run_local(fx.root, fx.listing, fx.downloader)

            def t_rerun():
                assert summary2["status"] == "COMPLETE", summary2
                text = paths.report.read_text(encoding="utf-8")
                assert "3 of 15 files were already finished" in text or "already finished" in text
                assert "unchanged" in text and "built earlier" in text
                after = {f: sha256_file(paths.index / f)[0] for f in INDEX_FILES}
                assert before == after
            check("end to end: a rerun resumes, rebuilds nothing and changes no byte", t_rerun)

            def t_rebuild_identical():
                # the default batch sizes this time: the index must not depend on them
                other = tmp_root / "clean_again"
                fx2 = _Fixture(other)
                with _patched(ROW_GROUP=50_000, READ_BATCH=2_000, COUNT_BATCH=50_000):
                    s = run_local(fx2.root, fx2.listing, fx2.downloader)
                assert s["status"] == "COMPLETE"
                for n in fx.names:
                    assert (pq.read_table(Paths(fx2.root).passage_file(n)).to_pydict()
                            == pq.read_table(paths.passage_file(n)).to_pydict()), n
                p2 = Paths(fx2.root)
                for f in INDEX_FILES:
                    if f == "retrieval_settings.json":   # records the passage files' sha256,
                        continue                         # which depend on the row groups
                    assert sha256_file(p2.index / f)[0] == before[f], f
            check("end to end: other batch sizes give the same passages and byte-identical "
                  "index files", t_rebuild_identical)

            def t_read_passages():
                offs = json.loads((paths.index / "pid_offsets.json").read_text())
                firsts = [o["first_pid"] for o in offs]
                total = sum(o["passages"] for o in offs)
                want = sorted(set(firsts + [f - 1 for f in firsts[1:]] + [total - 1]))
                got = read_passages(paths, list(fx.names), firsts, want)
                for pid in want:
                    k = max(i for i, f in enumerate(firsts) if f <= pid)
                    t = pq.read_table(paths.passage_file(fx.names[k]), columns=["title", "text"])
                    assert got[pid]["text"] == t["text"][pid - firsts[k]].as_py(), pid
                    assert got[pid]["title"] == t["title"][pid - firsts[k]].as_py(), pid
            check("end to end: passages read back by pid at every file boundary", t_read_passages)

            def t_listing_changed():
                listing = dict(fx.listing)
                n = fx.names[0]
                listing[n] = (listing[n][0], "f" * 64)
                s = run_local(fx.root, listing, fx.downloader)
                assert s["status"] == "INCOMPLETE" and s["failure"][0] == "LOCK 1", s
                assert _lock_status(paths.report.read_text(encoding="utf-8"), "LOCK 1") == "FAIL"
                s = run_local(fx.root, fx.listing, fx.downloader)      # and back again
                assert s["status"] == "COMPLETE", s
            check("end to end: a finished file whose Hub sha256 changed stops at LOCK 1",
                  t_listing_changed)

        # ---------------- broken inputs: each stops at its own LOCK ----------------
        def broken(tag: str, mutate_fx=None, expect_lock: str = "", fixture_kw=None, patch=None,
                   pre=None, **run_kw):
            def body():
                fx = _Fixture(tmp_root / tag, **(fixture_kw or {}))
                listing = dict(fx.listing)
                if mutate_fx:
                    listing = mutate_fx(fx, listing) or listing
                values = dict(FILES=fx.names, KNOWN_ITEMS=300, EXACT_PASSAGES=400, EXACT_QUERIES=50)
                values.update(patch or {})
                with _patched(**values):
                    if pre:
                        pre(fx)
                    s = run_local(fx.root, listing, fx.downloader)
                p = Paths(fx.root)
                text = p.report.read_text(encoding="utf-8")
                assert s["status"] == "INCOMPLETE" and s["failure"][0] == expect_lock, s
                assert f"STOPPED at {expect_lock}" in text
                if expect_lock.startswith("LOCK"):
                    assert _lock_status(text, expect_lock) == "FAIL", _lock_status(text, expect_lock)
                    later = [f"LOCK {k}" for k in range(int(expect_lock[-1]) + 1, 6)]
                    assert all(_lock_status(text, l) == "NOT RUN" for l in later), later
                if expect_lock not in ("WRITE",):
                    assert not p.manifest.exists()
                if expect_lock in ("LOCK 1", "LOCK 2", "LOCK 3", "RESUME"):
                    assert not (p.index / "MANIFEST.json").exists() or pre is not None
                return True
            return body

        def bad_sha(fx, listing):
            n = fx.names[1]
            listing[n] = (listing[n][0], "0" * 64)
        check("broken: a file whose sha256 is not the Hub's stops at LOCK 1",
              broken("sha", bad_sha, "LOCK 1"))

        def missing_file(fx, listing):
            listing.pop(fx.names[2])
        check("broken: a listing without one of the files stops at LOCK 1",
              broken("missing", missing_file, "LOCK 1"))

        def extra_file(fx, listing):
            listing["000_00099.parquet"] = (10, "1" * 64)
        check("broken: an unexpected extra file stops at LOCK 1",
              broken("extra", extra_file, "LOCK 1"))

        check("broken: a file without the text column stops at LOCK 1",
              broken("notext", None, "LOCK 1", fixture_kw={"drop_text": True}))

        check("broken: articles without a '# ' title line stop at LOCK 2",
              broken("notitle", None, "LOCK 2", fixture_kw={"title_line": False}))

        check("broken: table rows in another syntax (' | ' left in text) stop at LOCK 2",
              broken("pipes", None, "LOCK 2", fixture_kw={"pipes_inline": True}))

        check("synthetic: timestamp-typed date_modified is read as well",
              lambda: _stamp_case(tmp_root))

        def changed_after(fx):
            # finish one file, then change its passage file behind the record
            n = fx.names[0]
            shard_job(fx.root, n, fx.listing[n][0], fx.listing[n][1], fx.downloader)
            pf = Paths(fx.root).passage_file(n)
            pf.write_bytes(pf.read_bytes() + b"x")
        check("broken: a finished file changed afterwards stops (RESUME), nothing overwritten",
              broken("resume", None, "RESUME", pre=changed_after))

        def wrong_b(*a, **k):
            doc, g, tf, dl, idf32, avgdl = a
            s = ret.K1 * ((1 - 0.75) + 0.75 * dl.astype(np.float64) / avgdl)
            tf64 = tf.astype(np.float64)
            return (idf32[g].astype(np.float64) * (tf64 / (s[doc] + tf64))).astype(np.float32)
        check("broken: a builder with another b stops at LOCK 3 (no index written)",
              broken("lock3", None, "LOCK 3", patch={"term_scores": wrong_b}))

        real_loader = disk_part_loader

        def reversed_loader(paths, names):
            # the full build reads the files in reverse order: its document ids no longer
            # match the pid offsets (LOCK 3 builds in memory and is not affected)
            load = real_loader(paths, names)
            return lambda i, fields: load(len(names) - 1 - i, fields)
        class _LateTokenizer(ret.Tokenizer):
            def tokens(self, text):
                out = super().tokens(text)
                return out + ["zzlate"] if text.startswith("Title 3") else out
        check("broken: a tokenizer that differs on later files stops at LOCK 3 (sample check)",
              broken("lock3late", None, "LOCK 3", patch={"ret": _RetProxy(Tokenizer=_LateTokenizer)}))

        check("broken: misaligned document ids stop at LOCK 5 (known items)",
              broken("lock5", None, "LOCK 5", patch={"disk_part_loader": reversed_loader}))

        def other_manifest(fx):
            p = Paths(fx.root)
            p.manifest.parent.mkdir(parents=True, exist_ok=True)
            p.manifest.write_text("{}\n")
        check("broken: an outputs manifest with other content stops (WRITE), not replaced",
              broken("write", None, "WRITE", pre=other_manifest))

        def t_index_changed():
            fx = _Fixture(tmp_root / "idxchg")
            with _patched(FILES=fx.names, KNOWN_ITEMS=300, EXACT_PASSAGES=400, EXACT_QUERIES=50):
                assert run_local(fx.root, fx.listing, fx.downloader)["status"] == "COMPLETE"
                p = Paths(fx.root)
                params = p.index / "params.index.json"
                params.write_text(params.read_text().replace("0.4", "0.75"))
                s = run_local(fx.root, fx.listing, fx.downloader)
            assert s["status"] == "INCOMPLETE" and s["failure"][0] == "RESUME", s
        check("broken: a finished index changed afterwards stops (RESUME)", t_index_changed)

        def t_code_changed():
            fx = _Fixture(tmp_root / "codechg")
            base = dict(FILES=fx.names, KNOWN_ITEMS=300, EXACT_PASSAGES=400, EXACT_QUERIES=50)
            with _patched(**base):
                assert run_local(fx.root, fx.listing, fx.downloader)["status"] == "COMPLETE"
            with _patched(code_digest=lambda: "0" * 64, **base):
                s = run_local(fx.root, fx.listing, fx.downloader)
            assert s["status"] == "INCOMPLETE" and s["failure"][0] == "RESUME", s
            assert "finished with other passage or tokenizer code" in s["failure"][1], s
            p = Paths(fx.root)
            # the index alone, against corpus records it was not built from
            recs = {n: json.loads(p.done_file(n).read_text()) for n in fx.names}
            recs[fx.names[0]]["files"]["tokens"]["sha256"] = "9" * 64
            with _patched(**base):
                out = index_call(fx.root, list(fx.names), recs)
            assert out.get("lock_failure", [None])[0] == "RESUME", out.get("lock_failure")
        check("broken: other passage code, or an index from other corpus files, stops (RESUME)",
              t_code_changed)

        def t_structure():
            fx = _Fixture(tmp_root / "struct")
            with _patched(FILES=fx.names, KNOWN_ITEMS=300, EXACT_PASSAGES=400, EXACT_QUERIES=50):
                assert run_local(fx.root, fx.listing, fx.downloader)["status"] == "COMPLETE"
            p = Paths(fx.root)
            copy = tmp_root / "struct_copy"
            shutil.copytree(p.index, copy)
            ind = np.load(copy / "indices.csc.index.npy")
            ptr = np.load(copy / "indptr.csc.index.npy")
            k = int(np.argmax(np.diff(ptr) >= 3))
            a = int(ptr[k])
            ind[a], ind[a + 1] = ind[a + 1], ind[a]          # break the order in one column
            np.save(copy / "indices.csc.index.npy", ind)
            man = json.loads((p.index / "MANIFEST.json").read_text())

            def structure(n_docs):
                out = check_structure(copy, n_docs, man["total_tokens"], man["terms"])
                out.pop("retriever")          # release the memory map (Windows) before
                import gc                     # the next file is written
                gc.collect()
                return out
            out = structure(man["num_docs"])
            assert any("not increasing" in x for x in out["problems"]), out["problems"]
            data = np.load(copy / "data.csc.index.npy")
            data[5] = np.nan
            np.save(copy / "data.csc.index.npy", data)
            out = structure(man["num_docs"])
            assert any("finite" in x for x in out["problems"]), out["problems"]
            out = structure(man["num_docs"] + 1)
            assert any("num_docs" in x for x in out["problems"])
            ptr2 = ptr.copy()
            ptr2[k + 1] = ptr2[k]                            # column k now empty
            np.save(copy / "indptr.csc.index.npy", ptr2)
            out = structure(man["num_docs"])
            assert any("empty" in x for x in out["problems"]), out["problems"]
        check("LOCK 4: an unsorted column, a NaN score and a wrong N are each caught", t_structure)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    # ---------------- the Modal app and the constants ----------------
    def t_modal():
        if modal is None:
            return True
        assert isinstance(app, modal.App)
        for name in ("shard_remote", "index_remote", "orchestrate_remote", "main"):
            obj = globals()[name]
            assert hasattr(obj, "remote") or callable(obj), name
        for name in ("shard_remote", "index_remote", "orchestrate_remote"):
            assert hasattr(globals()[name], "map"), name
        assert APP_NAME == "triage-step24" and len(FILES) == 15
        assert FILES[0] == "000_00000.parquet" and FILES[-1] == "000_00014.parquet"
        assert HF_REVISION == "71306a3fed631b8c1a77e5479eb9edddc8866003"
        assert "bm25s==0.3.15" in PIP_PINS and "PyStemmer==3.1.0" in PIP_PINS
        assert CORPUS_VOLUME == "triage-corpus" and OUTPUTS_VOLUME == "triage-outputs"
    check("modal: the app, its three functions and the pinned constants", t_modal)

    def t_seed():
        try:
            from src import config
        except Exception:
            return True
        assert SEED == config.SEED == 20260909
    check("constants: SEED equals src/config.SEED", t_seed)

    print()
    width = max(len(n) for n, _, _ in results)
    n_ok = 0
    for name, ok, msg in results:
        n_ok += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            for line in msg.rstrip().split("\n"):
                print(f"          {line}")
    print()
    print(f"  {n_ok} / {len(results)} tests passed"
          + ("  -  ALL TESTS PASSED" if n_ok == len(results) else "  -  SOME TESTS FAILED"))
    for label, path in (("script", Path(__file__)), ("src/corpus.py", Path(wiki.__file__)),
                        ("src/retrieval.py", Path(ret.__file__))):
        digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        print(f"  {label:<17} sha256 {digest[:16]}... (line endings as LF)")
    print(f"  python {platform.python_version()}")
    return 0 if n_ok == len(results) else 1


def _skip_first(path):
    """iter_index_texts without its first passage (a test of shard_job's count check)."""
    texts = iter(_REAL_ITER(path))
    next(texts, None)
    return texts


class _RetProxy:
    """src.retrieval (or another module) with some names replaced (tests only)."""

    def __init__(self, module=None, **over):
        self._mod = ret if module is None else module
        self._over = over

    def __getattr__(self, name):
        if name in self._over:
            return self._over[name]
        return getattr(self._mod, name)


def _lock_status(text: str, lock: str) -> str:
    """The status line (last non-empty line) of a LOCK's section in a report."""
    lines = text.split("\n")
    title = next(i for i, l in enumerate(lines) if l.startswith(f"  {lock} -"))
    end = next(j for j in range(title + 2, len(lines)) if lines[j] == "-" * 78)
    body = [l.strip() for l in lines[title + 2:end] if l.strip()]
    return body[-1] if body else ""


def _stamp_case(tmp_root: Path) -> bool:
    fx = _Fixture(tmp_root / "stamps", stamp_type="ts", n_files=3, n_articles=60)
    with _patched(FILES=fx.names, KNOWN_ITEMS=200, EXACT_PASSAGES=300, EXACT_QUERIES=30):
        s = run_local(fx.root, fx.listing, fx.downloader)
    assert s["status"] == "COMPLETE", s
    text = Paths(fx.root).report.read_text(encoding="utf-8")
    assert "latest date_modified      2025-07-" in text, text.split("latest date_modified")[1][:40]
    return True


def cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--test", action="store_true", help="run the test suite (laptop)")
    args = parser.parse_args(argv)
    if args.test:
        return run_tests()
    print("Run the step on Modal:\n    modal run --detach scripts\\step24_corpus_index.py\n"
          "or the tests:\n    python scripts\\step24_corpus_index.py --test")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
