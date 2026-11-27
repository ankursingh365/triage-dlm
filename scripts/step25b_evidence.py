"""TRIAGE - Step 25b: retrieval and NLI for every answer - the evidence module's run
(CRADLE, Phase G; it reads Phase T's answers through step 25a).

Design: claude/step25-design.md (approved by Ankur 2026-11-26), stages B-E, with change C1
(section 9). 24a: claude/step24a-preregistration.md (D1-D4 = (A)).

How to run (repo D:\\PROJECTS\\triage-dlm), after step 25a PASSED:

    python scripts\\step25b_evidence.py --test                  laptop, a few minutes
    modal run --detach scripts\\step25b_evidence.py --smoke     Modal, ~15 min, < $1
    modal run --detach scripts\\step25b_evidence.py             Modal, ~2-3 hours, ~$5-10

This script's own app ("triage-step25"); modal_app.py is not used. The stages:

  A  LOCK 1: 25a's record (written by the pinned 25a) and its answers file; 24-1's and 24-3's
     tables on their pins, both index folders re-hashed = their MANIFEST.json = the tables,
     retrieval_settings.json's digest = src\\retrieval.py's, pid offsets = the tables'.
  B  retrieval: BM25 top 30 per query (question + answer) on both indices, the index loaded
     into memory one at a time, in 8 containers (4 CPU, 64 GiB). LOCK 3 runs beside them:
     our top 30 = bm25s's retrieve on 200 queries, 1,000 known passages (title + longest
     sentence) at rank <= 10 in >= 95%, the de-duplication rule on hand-built cases.
  C  passages: every passage file re-hashed = its record, then the texts; the selections
     (24a 4.1: 5 after de-duplication; S-k 1 and 10; S-dup; S-idx) and the NLI pairs.
  D  NLI on an A100: microsoft/deberta-large-mnli (primary) and MoritzLaurer/DeBERTa-v3-
     large-mnli-fever-anli-ling-wanli (S-nli), fp32, labels by name. The first run resolves
     each model's commit and records every file's sha256; later runs refuse another. LOCK 4
     first: known pairs, a pair alone = inside a padded batch (1e-4), rows sum to 1.
  E  features (24a section 4) and LOCK 5: every answer has them, E in [0, 1], the counts =
     25a's, every table written once.

--smoke: 300 answers of each set, 2 retrieval containers, LOCK 3 on 50 queries and 200
known passages; it writes under data:step25/smoke/ and its own report, no table. The NLI
models' records (data:step25/nli_models/) are shared: the full run uses the same commits.

Outputs (full run):
    triage-outputs: tables/step25_evidence.parquet, tables/step25_passages.parquet,
                    tables/step25_nli_models.json, tables/step25_evidence.json, step25_evidence.txt
    triage-data:    step25/ (stage files; resume: a finished stage is re-used only when its
                    record = this run's inputs and code, and never overwritten)

A6: the report prints counts, digests, timings and label-free quantiles of E - no AUROC,
question, answer, qid or passage text. No correctness or mode label is read.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import io
import json
import math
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
# The earlier steps' code and records, after their pins
# ------------------------------------------------------------------------------------
STEP24 = ("step24_corpus_index.py", "c43bb6d4a7689b8ad64c399f388d69e71cf769f044ded13560ac5610a694f2b6")
STEP25A = ("step25a_answers.py", "cca78a45816c5ded8ae5006e6ee0fb9cdeabd34961d00d6e196fd234323a58e9")
TABLE_24C = ("step24c_rebuild_index.json",
             "3d62bf3dbea4c0128d5dbf2ac6942238639743e754e9cc85ebcb240dfdd1747a")
_MISSING = object()


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    """A step's module, after the sha256 of its LF text; its `import modal` fails while it
    loads, so it defines no Modal app of its own (24-3's loader)."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; step 25b imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"Step 25b must use the code that made the earlier steps.")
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


m24 = load_pinned("step24_for_25b", CODE_ROOT / "scripts" / STEP24[0], STEP24[1])
ret = m24.ret
from src import evidence as ev  # noqa: E402

# ------------------------------------------------------------------------------------
# Fixed settings
# ------------------------------------------------------------------------------------
STEP = "25b"
APP_NAME = "triage-step25"
DESIGN = "claude/step25-design.md (approved 2026-11-26), stages B-E, change C1"
FORMAT = "triage-step25/1"
SEED = m24.SEED
CORPUS_VOLUME, DATA_VOLUME, OUTPUTS_VOLUME = m24.CORPUS_VOLUME, "triage-data", m24.OUTPUTS_VOLUME
HF_VOLUME, HF_MOUNT = "triage-hf-cache", "/cache/hf"
TABLE_24 = m24.MANIFEST_NAME                       # step24_corpus_index.json (24-1)
INDICES = OrderedDict([("primary", "bm25_finewiki_en_techqa"),    # 24-3's (24a 4.1)
                       ("sidx", m24.INDEX_NAME)])                  # 24-1's (S-idx)
NLI_MODELS = OrderedDict([("primary", "microsoft/deberta-large-mnli"),
                          ("snli", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")])
NLI_FILES = ("*.json", "*.txt", "*.model", "*.safetensors", "pytorch_model.bin", "spm.model")
SETS = ("fact", "techqa")
SHARDS = 8
SMOKE_PER_SET = 300
SMOKE_SHARDS = 2
LOCK3_QUERIES, LOCK3_KNOWN = 200, 1000
SMOKE_QUERIES, SMOKE_KNOWN = 50, 200
KNOWN_K, KNOWN_MIN = m24.KNOWN_K, m24.KNOWN_MIN   # 10, 0.95 (24-1's LOCK 5)
NLI_BATCH = 64
NLI_ATOL = 1e-4                                    # LOCK 4: alone vs padded batch
HYP_MAX_TOKENS = ev.MAX_LENGTH - 64                # a hypothesis must leave room for a premise
REPORT, SMOKE_REPORT = "step25_evidence.txt", "step25_smoke.txt"
OUT_EVIDENCE, OUT_PASSAGES = "step25_evidence.parquet", "step25_passages.parquet"
OUT_MODELS, OUT_RECORD = "step25_nli_models.json", "step25_evidence.json"
RUN_CMD = "modal run --detach scripts\\step25b_evidence.py"
PIP_PINS = ("numpy==2.4.6", "pyarrow==26.0.0", "bm25s==0.3.15", "PyStemmer==3.1.0",
            "torch==2.14.0", "transformers==4.57.6", "huggingface_hub==0.36.2",
            "tokenizers==0.22.2", "safetensors==0.8.0", "sentencepiece==0.2.1",
            "protobuf==6.33.6")
PYTHON_VERSION = "3.11"
LOCK_ORDER = ("LOCK 1", "LOCK 2", "LOCK 3", "LOCK 4", "LOCK 5")

# the selections of 24a section 4 (index, de-duplicated?, k) and who scores them
VARIANTS = OrderedDict([
    ("main", ("primary", True, ev.K_PRIMARY)),     # E, E_contra, num_found, S-nli
    ("k1", ("primary", True, 1)),                  # S-k
    ("k10", ("primary", True, 10)),                # S-k
    ("nodedup", ("primary", False, ev.K_PRIMARY)),  # S-dup
    ("sidx", ("sidx", True, ev.K_PRIMARY)),        # S-idx
])
PAIRS_OF = OrderedDict([("primary", ("k10", "nodedup", "sidx")),   # k10 holds main and k1
                        ("snli", ("main",))])

# LOCK 4's known pairs: (premise, hypothesis, label)
KNOWN_PAIRS = (
    ("A man is playing a guitar on stage.", "A man is playing a guitar.", "entailment"),
    ("The Eiffel Tower is in Paris, the capital of France.", "The Eiffel Tower is in Paris.",
     "entailment"),
    ("A man is playing a guitar on stage.", "A man is not playing a guitar.", "contradiction"),
    ("The Eiffel Tower is in Paris, the capital of France.", "The Eiffel Tower is not in Paris.",
     "contradiction"),
    ("A man is playing a guitar on stage.", "The man is a famous musician.", "neutral"),
    ("The Eiffel Tower is in Paris, the capital of France.", "The tower was painted last year.",
     "neutral"),
)
DEDUP_CASES = (   # (candidate, kept, same page?, duplicate?)
    ("one two three four five six seven eight nine ten", "one two three four five six seven eight "
     "nine ten eleven", True, True),
    ("one two three four five six seven eight nine ten", "one two three four five six seven eight "
     "nine ten eleven", False, False),
    ("one two three four five six seven eight nine ten", "one two three four five X seven eight "
     "nine ten", True, False),
    ("a b c", "A  B c", True, True),
    ("a b c", "a b d", True, False),
)


class LockFailure(Exception):
    """A LOCK failed: the run stops, and nothing is marked complete."""

    def __init__(self, lock: str, message: str):
        super().__init__(f"{lock}: {message}")
        self.lock, self.message = lock, message

    def __reduce__(self):  # picklable across Modal containers
        return (LockFailure, (self.lock, self.message))


FAILURES = (LockFailure, m24.LockFailure)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return m24.sha256_file(Path(path))[0]


def json_bytes(obj) -> bytes:
    return (json.dumps(plain(obj), indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def canon(obj) -> str:
    """A JSON text for comparing records (key order and tuples do not matter)."""
    return json.dumps(plain(obj), sort_keys=True, ensure_ascii=True)


def plain(obj):
    if isinstance(obj, dict):
        return OrderedDict((str(k), plain(v)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def code_digest() -> str:
    """This script, src/evidence.py and src/retrieval.py: a stage file made by other code
    is never re-used."""
    h = hashlib.sha256()
    for p in (Path(__file__), Path(ev.__file__), Path(ret.__file__)):
        h.update(lf_sha256(p).encode())
    return h.hexdigest()


class Paths:
    """Every location the step reads or writes, under one root."""

    def __init__(self, root: Path, smoke: bool = False):
        self.root = Path(root)
        self.smoke = smoke
        self.c24 = m24.Paths(self.root)
        self.tables = self.root / "outputs" / "tables"
        self.table24 = self.tables / TABLE_24
        self.table24c = self.tables / TABLE_24C[0]
        self.record25a = self.tables / "step25a_answers.json"
        self.answers = self.root / "data" / "step25" / "step25a_answers.jsonl"
        self.models = self.root / "data" / "step25" / "nli_models"
        self.work = self.root / "data" / "step25" / ("smoke" if smoke else "full")
        self.report = self.root / "outputs" / (SMOKE_REPORT if smoke else REPORT)

    def index(self, key: str) -> Path:
        return self.c24.corpus / INDICES[key]

    def shard(self, i: int) -> Path:
        return self.work / "retrieve" / f"shard_{i:02d}.npz"

    def nli(self, key: str) -> Path:
        return self.work / f"nli_{key}.npy"

    def model_record(self, key: str) -> Path:
        return self.models / f"{key}.json"

    def out(self, name: str) -> Path:
        return self.tables / name


@dataclass
class Setup:
    """The pins and the design's numbers; the tests replace them for an invented world."""
    step25a: Tuple[str, str] = STEP25A
    table24c: str = TABLE_24C[1]
    shards: int = SHARDS
    lock3_queries: int = LOCK3_QUERIES
    lock3_known: int = LOCK3_KNOWN
    smoke_per_set: int = SMOKE_PER_SET
    nli_batch: int = NLI_BATCH


def setup_for(smoke: bool) -> Setup:
    if smoke:
        return Setup(shards=SMOKE_SHARDS, lock3_queries=SMOKE_QUERIES, lock3_known=SMOKE_KNOWN)
    return Setup()


# ------------------------------------------------------------------------------------
# Write once, and the resume rule (step 24's)
# ------------------------------------------------------------------------------------
def write_once(path: Path, data: bytes) -> str:
    return m24.write_once(Path(path), data)   # LockFailure("WRITE", ...) on other content


def sidecar(path: Path) -> Path:
    return Path(path).with_name(Path(path).name + ".record.json")


def finished(path: Path, record: dict) -> bool:
    """A stage file is re-used only when its record = this run's (inputs and code) and its
    bytes = the record's sha256; a file with another record is never overwritten."""
    side = sidecar(path)
    if not Path(path).exists() and not side.exists():
        return False
    if not (Path(path).exists() and side.exists()):
        raise LockFailure("RESUME", f"{Path(path).name} is half written; remove it and its "
                                    f"record by hand")
    old = json.loads(side.read_text(encoding="utf-8"))
    if canon(old.get("record")) != canon(record):
        raise LockFailure("RESUME", f"{Path(path).name} was made from other inputs or code; "
                                    f"nothing was overwritten")
    if sha256_file(path) != old.get("sha256"):
        raise LockFailure("RESUME", f"{Path(path).name} changed after it was written")
    return True


def save_stage(path: Path, data: bytes, record: dict) -> None:
    write_once(path, data)
    write_once(sidecar(path), json_bytes({"record": record, "sha256": sha256_bytes(data)}))


def npz_bytes(arrays: Dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def npy_bytes(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return buf.getvalue()


# ------------------------------------------------------------------------------------
# LOCK 1 - the inputs
# ------------------------------------------------------------------------------------
@dataclass
class Inputs:
    rows: List[dict]                   # 25a's rows (all, or the smoke's subset), in order
    all_rows: int
    record25a: dict
    shas: "OrderedDict[str, str]"
    names: Dict[str, List[str]]        # index -> its passage files, in pid order
    offsets: Dict[str, List[int]]      # index -> first pid of each file
    passage_sha: Dict[str, str]        # passage file -> sha256 (24-1's and 24-3's records)
    num_docs: Dict[str, int]
    notes: List[str] = field(default_factory=list)


def smoke_rows(rows: Sequence[dict], per_set: int) -> List[dict]:
    """The smoke run's answers: per set, the first `per_set` by sha256 of a seed and the key."""
    out = []
    for s in SETS:
        mine = [r for r in rows if r["set"] == s]
        key = lambda r: sha256_bytes(f"step25-smoke:{SEED}:{r['arm']}:{r['dataset']}:{r['qid']}".encode())
        chosen = set(id(r) for r in sorted(mine, key=key)[:per_set])
        out += [r for r in mine if id(r) in chosen]
    return out


def read_25a(paths: Paths, setup: Setup) -> Tuple[dict, List[dict], str]:
    for p in (paths.record25a, paths.answers):
        if not p.exists():
            raise LockFailure("LOCK 1", f"{p.name} is missing: run step 25a first")
    raw = paths.record25a.read_bytes()
    rec = json.loads(raw.decode("utf-8"))
    if rec.get("format") != "triage-step25a-record/1" or \
            (rec.get("code") or {}).get(f"scripts/{setup.step25a[0]}") != setup.step25a[1]:
        raise LockFailure("LOCK 1", "step25a_answers.json was not written by the pinned step 25a")
    data = paths.answers.read_bytes()
    if sha256_bytes(data) != (rec.get("files") or {}).get(paths.answers.name):
        raise LockFailure("LOCK 1", "step25a_answers.jsonl differs from 25a's record")
    lines = data.decode("utf-8").splitlines()
    head = json.loads(lines[0])
    rows = [json.loads(x) for x in lines[1:] if x.strip()]
    keys = ("set", "arm", "dataset", "qid", "question", "answer", "query", "hypothesis")
    if head.get("format") != "triage-step25a-answers/1" or len(rows) != rec.get("rows") \
            or any(tuple(r) != keys for r in rows):
        raise LockFailure("LOCK 1", "step25a_answers.jsonl is not 25a's format")
    ids = [(r["set"], r["arm"], r["dataset"], r["qid"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise LockFailure("LOCK 1", "25a's file holds an answer twice")
    for r in rows:   # 25a built them with this module: a changed rule would show here
        if r["query"] != ev.query_text(r["question"], r["answer"]) or \
                r["hypothesis"] != ev.hypothesis(r["question"], r["answer"]):
            raise LockFailure("LOCK 1", "25a's query or hypothesis is not src\\evidence.py's")
    return rec, rows, sha256_bytes(raw)


def check_index(paths: Paths, key: str, want_manifest: dict, want_offsets: List[dict],
                rehash: bool = True) -> int:
    """The index folder = its table. The orchestrator re-hashes every file; the retrieval
    containers, started after it, read MANIFEST.json only."""
    d = paths.index(key)
    try:
        man = m24.verify_index_manifest(d) if rehash else \
            json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
    except m24.LockFailure as exc:
        raise LockFailure("LOCK 1", f"index {INDICES[key]}: {exc.message}")
    except FileNotFoundError:
        man = None
    if man is None or canon(man) != canon(want_manifest):
        raise LockFailure("LOCK 1", f"index {INDICES[key]}'s MANIFEST.json is not its table's")
    st = json.loads((d / "retrieval_settings.json").read_text(encoding="utf-8"))
    if st.get("settings_digest") != ret.settings_digest():
        raise LockFailure("LOCK 1", f"index {INDICES[key]} was built with other retrieval settings")
    offs = json.loads((d / "pid_offsets.json").read_text(encoding="utf-8"))
    if canon(offs) != canon(want_offsets):
        raise LockFailure("LOCK 1", f"index {INDICES[key]}'s pid offsets are not its table's")
    return int(man["num_docs"])


def read_inputs(paths: Paths, setup: Setup, rehash: bool = True) -> Inputs:
    rec25a, rows, rec_sha = read_25a(paths, setup)
    shas = OrderedDict([("step25a_answers.json", rec_sha),
                        ("step25a_answers.jsonl", rec25a["files"][paths.answers.name])])
    for p in (paths.table24c, paths.table24):
        if not p.exists():
            raise LockFailure("LOCK 1", f"{p.name} is missing in outputs/tables")
    raw_c = paths.table24c.read_bytes()
    if sha256_bytes(raw_c) != setup.table24c:
        raise LockFailure("LOCK 1", f"{TABLE_24C[0]} is not 24-3's table (its pin)")
    doc_c = json.loads(raw_c.decode("utf-8"))
    raw_1 = paths.table24.read_bytes()
    if sha256_bytes(raw_1) != (doc_c.get("inputs") or {}).get(TABLE_24):
        raise LockFailure("LOCK 1", f"{TABLE_24} is not the 24-1 table 24-3 was built on")
    doc_1 = json.loads(raw_1.decode("utf-8"))
    shas[TABLE_24C[0]], shas[TABLE_24] = sha256_bytes(raw_c), sha256_bytes(raw_1)

    offs_c = doc_c["index"]["pid_offsets"]
    names_1 = list(doc_1["files"])
    offs_1 = [OrderedDict([("file", n), ("first_pid", o), ("passages", doc_1["files"][n]["passages_count"])])
              for n, o in zip(names_1, doc_1["pid_offsets"])]
    num_docs = {"primary": check_index(paths, "primary", doc_c["index"]["manifest"], offs_c, rehash),
                "sidx": check_index(paths, "sidx", doc_1["index"], offs_1, rehash)}
    names = {"primary": [o["file"] for o in offs_c], "sidx": names_1}
    offsets = {"primary": [int(o["first_pid"]) for o in offs_c], "sidx": [int(x) for x in doc_1["pid_offsets"]]}
    if names["primary"][:len(names_1)] != names_1 or offsets["primary"][:len(names_1)] != offsets["sidx"]:
        raise LockFailure("LOCK 1", "24-3's index does not keep 24-1's passage ids")
    passage_sha = {n: doc_1["files"][n]["passages"]["sha256"] for n in names_1}
    added = doc_c["added"]
    passage_sha[added["name"]] = added["files"]["passages"]["sha256"]
    if set(passage_sha) != set(names["primary"]):
        raise LockFailure("LOCK 1", "a passage file has no record")
    if rehash:
        for name in names["primary"]:
            if sha256_file(paths.c24.passage_file(name)) != passage_sha[name]:
                raise LockFailure("LOCK 1", f"passage file {name} differs from its record")
    want = sum(int(v) for by in rec25a["counts"].values() for c in by.values() for v in c.values())
    if want != len(rows):
        raise LockFailure("LOCK 1", "25a's counts do not add up to its rows")
    chosen = smoke_rows(rows, setup.smoke_per_set) if paths.smoke else rows
    return Inputs(chosen, len(rows), rec25a, shas, names, offsets, passage_sha, num_docs)


def inputs_digest(inp: Inputs, paths: Paths, setup: Setup) -> str:
    blob = json.dumps({"shas": inp.shas, "smoke": paths.smoke, "rows": len(inp.rows),
                       "shards": setup.shards, "k": ev.K_RETRIEVE}, sort_keys=True)
    return sha256_bytes(blob.encode())


# ------------------------------------------------------------------------------------
# Stage B - retrieval, and LOCK 3
# ------------------------------------------------------------------------------------
def load_index(path: Path, mmap: bool = False):
    import bm25s
    return bm25s.BM25.load(str(path), mmap=mmap, load_corpus=False, show_progress=False)


def shard_rows(n: int, shards: int, i: int) -> np.ndarray:
    return np.arange(i, n, shards, dtype=np.int64)


def retrieve_shard(paths: Paths, inp: Inputs, setup: Setup, i: int, digest: str,
                   log: Callable[[str], None] = print) -> dict:
    """One container's share of the queries (rows i, i + shards, ...) on both indices."""
    path = paths.shard(i)
    record = {"stage": "retrieve", "shard": i, "inputs": digest, "code": code_digest()}
    if finished(path, record):
        return {"shard": i, "resumed": True, "seconds": 0.0}
    rows = shard_rows(len(inp.rows), setup.shards, i)
    tok = ret.Tokenizer()
    K = ev.K_RETRIEVE
    pids = np.full((len(rows), len(INDICES), K), -1, dtype=np.int64)
    scores = np.zeros((len(rows), len(INDICES), K), dtype=np.float32)
    ntok = np.zeros((len(rows), len(INDICES)), dtype=np.int32)
    seconds = OrderedDict()
    for j, key in enumerate(INDICES):
        t0 = time.time()
        r = load_index(paths.index(key))
        t1 = time.time()
        for a, row in enumerate(rows):
            p, s, n = ev.retrieve(r, tok, inp.rows[int(row)]["query"], K)
            pids[a, j, :len(p)] = p
            scores[a, j, :len(s)] = s
            ntok[a, j] = n
        seconds[key] = (round(t1 - t0, 1), round(time.time() - t1, 1))
        del r
        gc.collect()
        log(f"  shard {i}: {key} loaded in {seconds[key][0]:.0f} s, {len(rows)} queries in "
            f"{seconds[key][1]:.0f} s")
    save_stage(path, npz_bytes({"rows": rows, "pids": pids, "scores": scores, "ntok": ntok}), record)
    return {"shard": i, "resumed": False, "seconds": seconds, "queries": int(len(rows))}


def read_shards(paths: Paths, n_rows: int, shards: int) -> Dict[str, np.ndarray]:
    K = ev.K_RETRIEVE
    out = {"pids": np.full((n_rows, len(INDICES), K), -1, dtype=np.int64),
           "scores": np.zeros((n_rows, len(INDICES), K), dtype=np.float32),
           "ntok": np.zeros((n_rows, len(INDICES)), dtype=np.int32)}
    seen = np.zeros(n_rows, dtype=bool)
    for i in range(shards):
        with np.load(paths.shard(i), allow_pickle=False) as z:
            rows = z["rows"]
            if seen[rows].any():
                raise LockFailure("LOCK 5", "two retrieval shards hold the same answer")
            seen[rows] = True
            for k in out:
                out[k][rows] = z[k]
    if not seen.all():
        raise LockFailure("LOCK 5", f"{int((~seen).sum())} answers have no retrieval")
    return out


def compare_bm25s(r, tok, queries: Sequence[str]) -> dict:
    """LOCK 3 (a): our top 30 against bm25s's own retrieve: the same scores at every rank,
    the same ids wherever the score is not tied, nothing positive left out."""
    bad, ties, empty = [], 0, 0
    for q in queries:
        mine_p, mine_s, n = ev.retrieve(r, tok, q, ev.K_RETRIEVE)
        if n == 0:
            empty += 1
            continue
        docs, sc = r.retrieve([tok.tokens(q)], k=ev.K_RETRIEVE, show_progress=False, n_threads=1)
        docs, sc = np.asarray(docs[0]), np.asarray(sc[0], dtype=np.float32)
        m = len(mine_p)
        if not np.array_equal(sc[:m], mine_s) or (sc[m:] > 0).any():
            bad.append("scores")
            continue
        for a in range(m):
            tied = (sc == sc[a]).sum() > 1 or (m == ev.K_RETRIEVE and sc[a] == sc[m - 1])
            if tied:
                ties += 1
            elif docs[a] != mine_p[a]:
                bad.append("ids")
                break
    return {"queries": len(queries), "different": len(bad), "tied_positions": ties,
            "no_token": empty}


def known_queries(paths: Paths, inp: Inputs, n: int) -> Tuple[List[int], List[str]]:
    """LOCK 3 (b): passages drawn with the seed from the primary index, each queried by its
    title and longest sentence (24-1's LOCK 5 queries)."""
    rng = np.random.default_rng(SEED + 25)
    pids = sorted(int(p) for p in rng.choice(inp.num_docs["primary"], size=min(n, inp.num_docs["primary"]),
                                             replace=False))
    got = m24.read_passages(paths.c24, inp.names["primary"], inp.offsets["primary"], pids,
                            columns=("title", "text"))
    qs = []
    for p in pids:
        s = m24.longest_sentence(got[p]["text"])
        if len(s.split()) < m24.KNOWN_MIN_SENTENCE_WORDS:
            s = got[p]["text"]
        qs.append(f"{got[p]['title']} {s}")
    return pids, qs


def lock3_problems(res: dict) -> List[str]:
    out = []
    for key, c in res["compare"].items():
        if c["different"]:
            out.append(f"{key}: our top {ev.K_RETRIEVE} differs from bm25s on {c['different']} of "
                       f"{c['queries']} queries")
    if res["known"]["recall10"] < KNOWN_MIN:
        out.append(f"known passages at rank <= {KNOWN_K}: {res['known']['recall10']:.3f} < {KNOWN_MIN}")
    if not res["dedup_cases"]:
        out.append("the de-duplication rule fails a hand-built case")
    return out


def dedup_cases_ok() -> bool:
    """LOCK 3 (c): a lower-ranked passage is skipped only when it is a near copy of a kept
    passage of the same page."""
    for cand, kept, same, dup in DEDUP_CASES:
        got = ev.select([(0, 1, kept), (1, 1 if same else 2, cand)], 2)
        if got != ([0] if dup else [0, 1]):
            return False
    return True


def lock3_job(paths: Paths, inp: Inputs, setup: Setup) -> dict:
    t0 = time.time()
    tok = ret.Tokenizer()
    dedup_ok = dedup_cases_ok()
    rng = np.random.default_rng(SEED + 26)
    pick = sorted(rng.choice(len(inp.rows), size=min(setup.lock3_queries, len(inp.rows)), replace=False))
    queries = [inp.rows[int(i)]["query"] for i in pick]
    kp, kq = known_queries(paths, inp, setup.lock3_known)
    res: dict = {"compare": OrderedDict(), "dedup_cases": dedup_ok}
    for key in INDICES:
        r = load_index(paths.index(key))
        qs = queries if key == "primary" else queries[: max(1, len(queries) // 4)]
        res["compare"][key] = compare_bm25s(r, tok, qs)
        if key == "primary":
            ranks = []
            for p, q in zip(kp, kq):
                got, _s, _n = ev.retrieve(r, tok, q, ev.K_RETRIEVE)
                hit = np.flatnonzero(got == p)
                ranks.append(int(hit[0]) + 1 if hit.size else ev.K_RETRIEVE + 1)
            ranks = np.asarray(ranks)
            res["known"] = {"n": int(len(ranks)), "recall1": float((ranks <= 1).mean()),
                            "recall10": float((ranks <= KNOWN_K).mean()),
                            "recall30": float((ranks <= ev.K_RETRIEVE).mean())}
        del r
        gc.collect()
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------------------------
# Stage C - passages, selections and the NLI pairs
# ------------------------------------------------------------------------------------
def read_rows(path: Path, rows: Sequence[int], columns: Sequence[str]) -> Dict[int, dict]:
    """Some rows of a parquet file, reading only the row groups that hold them."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    starts = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])
    rows = np.asarray(sorted(set(int(r) for r in rows)), dtype=np.int64)
    if rows.size and (rows[0] < 0 or rows[-1] >= starts[-1]):
        raise LockFailure("LOCK 5", f"a passage id beyond {Path(path).name}")
    groups = sorted(set(int(g) for g in np.searchsorted(starts, rows, side="right") - 1))
    out: Dict[int, dict] = {}
    for g in groups:
        t = pf.read_row_group(g, columns=list(columns))
        mine = rows[(rows >= starts[g]) & (rows < starts[g + 1])]
        sub = t.take(pa.array(mine - starts[g])).to_pydict()
        for j, r in enumerate(mine):
            out[int(r)] = {c: sub[c][j] for c in columns}
    return out


def fetch_passages(paths: Paths, inp: Inputs, pids: np.ndarray) -> Dict[int, dict]:
    """Every needed passage (the files were re-hashed = their records in LOCK 1)."""
    want = np.asarray(sorted(set(int(p) for p in pids if p >= 0)), dtype=np.int64)
    names, offs = inp.names["primary"], np.asarray(inp.offsets["primary"], dtype=np.int64)
    which = np.searchsorted(offs, want, side="right") - 1
    out: Dict[int, dict] = {}
    for k, name in enumerate(names):
        mine = want[which == k]
        if mine.size:
            got = read_rows(paths.c24.passage_file(name), mine - offs[k], ("page_id", "title", "text"))
            out.update((int(r) + int(offs[k]), v) for r, v in got.items())
    if len(out) != len(want):
        raise LockFailure("LOCK 5", "a retrieved passage was not found in its file")
    return out


def selections(ret_: Dict[str, np.ndarray], texts: Dict[int, dict]) -> Dict[str, np.ndarray]:
    """For each variant, the chosen passages (as positions 0..29 into that index's list)."""
    n = ret_["pids"].shape[0]
    out = {}
    for v, (key, dedup, k) in VARIANTS.items():
        j = list(INDICES).index(key)
        a = np.full((n, k), -1, dtype=np.int16)
        for row in range(n):
            p = ret_["pids"][row, j]
            cands = [(int(x), int(texts[int(x)]["page_id"]), texts[int(x)]["text"]) for x in p if x >= 0]
            pos = ev.select(cands, k, dedup=dedup)
            a[row, :len(pos)] = pos
        out[v] = a
    return out


def pair_list(ret_: Dict[str, np.ndarray], sel: Dict[str, np.ndarray], model: str) -> np.ndarray:
    """The (row, pid) pairs one NLI model scores, unique, sorted."""
    pairs = set()
    for v in PAIRS_OF[model]:
        j = list(INDICES).index(VARIANTS[v][0])
        rows, cols = np.nonzero(sel[v] >= 0)
        for r_, c in zip(rows, cols):
            pairs.add((int(r_), int(ret_["pids"][r_, j, sel[v][r_, c]])))
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def pair_texts(pairs: np.ndarray, rows: Sequence[dict], texts: Dict[int, dict]) -> Tuple[List[str], List[str]]:
    prem = [ev.premise(texts[int(p)]["title"], texts[int(p)]["text"]) for _r, p in pairs]
    hyp = [rows[int(r_)]["hypothesis"] for r_, _p in pairs]
    return prem, hyp


# ------------------------------------------------------------------------------------
# Stage D - NLI, and LOCK 4
# ------------------------------------------------------------------------------------
def resolve_model(paths: Paths, key: str, download: Callable[[str, Optional[str]], Tuple[str, Path]]) -> Tuple[Path, dict]:
    """The model's files at the recorded commit (the first run records it); every file's
    sha256 = the record's."""
    repo = NLI_MODELS[key]
    rec_path = paths.model_record(key)
    old = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else None
    commit, folder = download(repo, old["commit"] if old else None)
    files = OrderedDict()
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file():
            files[p.relative_to(folder).as_posix()] = sha256_file(p)
    rec = OrderedDict([("repo", repo), ("commit", commit), ("files", files)])
    if old is not None:
        if canon(old) != canon(rec):
            raise LockFailure("LOCK 1", f"NLI model {repo} is not the recorded one (commit or files)")
    else:
        write_once(rec_path, json_bytes(rec))
    return Path(folder), rec


def hub_download(repo: str, commit: Optional[str]) -> Tuple[str, Path]:   # pragma: no cover
    from huggingface_hub import HfApi, snapshot_download
    if commit is None:
        commit = HfApi().model_info(repo).sha
    folder = snapshot_download(repo, revision=commit, allow_patterns=list(NLI_FILES))
    return commit, Path(folder)


def lock4(model, batch: int) -> dict:
    """Known pairs (each its label first), a pair alone = inside a padded batch, rows sum to 1."""
    prem = [p for p, _h, _l in KNOWN_PAIRS]
    hyp = [h for _p, h, _l in KNOWN_PAIRS]
    alone = np.vstack([model.probs([p], [h], batch_size=1) for p, h in zip(prem, hyp)])
    filler_p = [("A long sentence about many different things. " * (5 + 7 * i)).strip() for i in range(8)]
    filler_h = ["Something is said." for _ in filler_p]
    mixed = model.probs(filler_p[:4] + prem + filler_p[4:], filler_h[:4] + hyp + filler_h[4:], batch_size=batch)
    inside = mixed[4:4 + len(prem)]
    labels = [ev.LABELS[int(i)] for i in alone.argmax(axis=1)]
    res = {"labels_right": int(sum(a == w for a, (_p, _h, w) in zip(labels, KNOWN_PAIRS))),
           "pairs": len(KNOWN_PAIRS),
           "batch_max_diff": float(np.abs(alone - inside).max()),
           "sum_max_diff": float(np.abs(np.concatenate([alone, mixed]).sum(axis=1) - 1).max())}
    problems = []
    if res["labels_right"] != res["pairs"]:
        problems.append(f"{res['pairs'] - res['labels_right']} known pairs not given their label")
    if res["batch_max_diff"] > NLI_ATOL:
        problems.append(f"a pair alone and in a padded batch differ by {res['batch_max_diff']:.2e}")
    if res["sum_max_diff"] > 1e-5:
        problems.append("probabilities do not sum to 1")
    res["problems"] = problems
    return res


def nli_job(paths: Paths, key: str, digest: str, batch: int,
            make_model: Callable[[str], object], log: Callable[[str], None] = print) -> dict:
    """One model on its pairs (from the pairs file the passages stage wrote)."""
    path = paths.nli(key)
    pairs_path = paths.work / f"pairs_{key}.jsonl"
    record = {"stage": f"nli_{key}", "inputs": digest, "code": code_digest(),
              "pairs": sha256_file(pairs_path)}
    t0 = time.time()
    model = make_model(key)
    res = {"model": key, "lock4": lock4(model, batch), "describe": getattr(model, "record", None)}
    if res["lock4"]["problems"]:
        raise LockFailure("LOCK 4", f"{NLI_MODELS[key]}: " + "; ".join(res["lock4"]["problems"]))
    long_h = model.too_long(sorted({json.loads(x)["h"] for x in pairs_path.read_text(encoding="utf-8").splitlines()}),
                            HYP_MAX_TOKENS) if hasattr(model, "too_long") else 0
    if long_h:
        raise LockFailure("LOCK 4", f"{long_h} hypotheses longer than {HYP_MAX_TOKENS} tokens")
    if finished(path, record):
        res.update(resumed=True, seconds=round(time.time() - t0, 1))
        return res
    prem, hyp = [], []
    for line in pairs_path.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        prem.append(d["p"])
        hyp.append(d["h"])
    t1 = time.time()
    probs = model.probs(prem, hyp, batch_size=batch).astype(np.float32)
    if probs.shape != (len(prem), 3) or not np.isfinite(probs).all():
        raise LockFailure("LOCK 4", f"{NLI_MODELS[key]} gave {probs.shape} or a non-finite value")
    save_stage(path, npy_bytes(probs), record)
    res.update(resumed=False, pairs=len(prem), seconds=round(time.time() - t0, 1),
               pairs_per_second=round(len(prem) / max(time.time() - t1, 1e-9), 1))
    log(f"  NLI {key}: {len(prem):,} pairs in {time.time() - t1:.0f} s")
    return res


class HFModel(ev.NLIModel):
    """src/evidence.py's wrapper, with the hypothesis-length check and the record."""

    def __init__(self, folder: Path, record: dict):
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        super().__init__(str(folder))
        self.record = record

    def too_long(self, hyps: Sequence[str], limit: int) -> int:
        return sum(len(self.tokenizer(h, add_special_tokens=True)["input_ids"]) > limit for h in hyps)


# ------------------------------------------------------------------------------------
# Stage E - features, LOCK 5, the tables
# ------------------------------------------------------------------------------------
FEATURES = ("E", "E_contra", "E_k1", "E_k10", "E_nodedup", "E_sidx", "E_snli",
            "has_num", "num_found", "n_passages", "n_passages_sidx", "n_retrieved",
            "query_tokens")


def features(rows: Sequence[dict], ret_: Dict[str, np.ndarray], sel: Dict[str, np.ndarray],
             texts: Dict[int, dict], probs: Dict[str, Dict[Tuple[int, int], np.ndarray]]) -> "OrderedDict":
    n = len(rows)
    out = OrderedDict((k, np.zeros(n, dtype=np.float64)) for k in FEATURES)

    def chosen(row: int, v: str) -> List[int]:
        j = list(INDICES).index(VARIANTS[v][0])
        return [int(ret_["pids"][row, j, c]) for c in sel[v][row] if c >= 0]

    for row in range(n):
        def P(v: str, model: str = "primary") -> np.ndarray:
            return np.asarray([probs[model][(row, p)] for p in chosen(row, v)]).reshape(-1, 3)
        e, c = ev.scores_of(P("main"))
        out["E"][row], out["E_contra"][row] = e, c
        out["E_k1"][row] = ev.scores_of(P("k1"))[0]
        out["E_k10"][row] = ev.scores_of(P("k10"))[0]
        out["E_nodedup"][row] = ev.scores_of(P("nodedup"))[0]
        out["E_sidx"][row] = ev.scores_of(P("sidx"))[0]
        out["E_snli"][row] = ev.scores_of(P("main", "snli"))[0]
        main = chosen(row, "main")
        has, found = ev.numbers_found(rows[row]["answer"],
                                      [ev.premise(texts[p]["title"], texts[p]["text"]) for p in main])
        out["has_num"][row], out["num_found"][row] = float(has), float(found)
        out["n_passages"][row] = len(main)
        out["n_passages_sidx"][row] = len(chosen(row, "sidx"))
        out["n_retrieved"][row] = int((ret_["pids"][row, 0] >= 0).sum())
        out["query_tokens"][row] = int(ret_["ntok"][row, 0])
    return out


def lock5(rows: Sequence[dict], feats: "OrderedDict", inp: Inputs, smoke: bool) -> dict:
    problems = []
    for k in ("E", "E_k1", "E_k10", "E_nodedup", "E_sidx", "E_snli"):
        x = feats[k]
        if not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
            problems.append(f"{k} outside [0, 1] or not finite")
    if not (np.abs(feats["E_contra"]) <= 1).all():
        problems.append("E_contra outside [-1, 1]")
    if not smoke and len(rows) != inp.all_rows:
        problems.append(f"{len(rows)} rows, not 25a's {inp.all_rows}")
    got = Counter((r["set"], r["arm"], r["dataset"]) for r in rows)
    if not smoke:
        for s, by in inp.record25a["counts"].items():
            for arm, c in by.items():
                for d, v in c.items():
                    if got[(s, arm, d)] != int(v):
                        problems.append(f"{s} {arm} {d}: {got[(s, arm, d)]} rows, not 25a's {v}")
    no_pass = int((feats["n_passages"] == 0).sum())
    if problems:
        raise LockFailure("LOCK 5", "; ".join(problems[:5]))
    return {"rows": len(rows), "no_passage": no_pass,
            "no_token": int((feats["query_tokens"] == 0).sum())}


def quantile_table(rows: Sequence[dict], x: np.ndarray) -> "OrderedDict":
    """Label-free quantiles of E per model x set."""
    out: "OrderedDict" = OrderedDict()
    for s in SETS:
        for arm in sorted({r["arm"] for r in rows}):
            m = np.asarray([r["set"] == s and r["arm"] == arm for r in rows])
            if m.any():
                out[f"{arm} {s}"] = [float(np.quantile(x[m], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
    return out


def tables(rows, ret_, sel, texts, probs, feats) -> Tuple[bytes, bytes]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    def to_bytes(cols: "OrderedDict") -> bytes:
        buf = io.BytesIO()
        pq.write_table(pa.table(cols), buf, compression="zstd")
        return buf.getvalue()

    ev_cols = OrderedDict([("row", np.arange(len(rows), dtype=np.int64))]
                          + [(k, [r[k] for r in rows]) for k in ("set", "arm", "dataset", "qid")])
    for k, v in feats.items():
        ev_cols[k] = v.astype(np.int64) if k in ("n_passages", "n_passages_sidx", "n_retrieved",
                                                 "query_tokens") else \
            (v.astype(bool) if k in ("has_num", "num_found") else v)
    cols: Dict[str, list] = {k: [] for k in ("row", "index", "rank", "pid", "page_id", "score",
                                              "dedup_rank", "p_entail", "p_neutral", "p_contra",
                                              "s_entail", "s_neutral", "s_contra")}
    for row in range(len(rows)):
        for j, key in enumerate(INDICES):
            dd = {int(c): i for i, c in enumerate(sel["k10" if key == "primary" else "sidx"][row]) if c >= 0}
            for rank in range(ev.K_RETRIEVE):
                pid = int(ret_["pids"][row, j, rank])
                if pid < 0:
                    break
                pp = probs["primary"].get((row, pid))
                sp = probs["snli"].get((row, pid))
                vals = (row, key, rank + 1, pid, int(texts[pid]["page_id"]),
                        float(ret_["scores"][row, j, rank]), dd.get(rank, -1) + 1 if rank in dd else 0)
                for k, v in zip(("row", "index", "rank", "pid", "page_id", "score", "dedup_rank"), vals):
                    cols[k].append(v)
                for prefix, p in (("p", pp), ("s", sp)):
                    for i, lab in enumerate(("entail", "neutral", "contra")):
                        cols[f"{prefix}_{lab}"].append(float(p[i]) if p is not None else float("nan"))
    return to_bytes(ev_cols), to_bytes(OrderedDict(cols))


# ------------------------------------------------------------------------------------
# The run (the orchestration is the same locally and on Modal; only the callers differ)
# ------------------------------------------------------------------------------------
@dataclass
class Runner:
    """How the parallel parts are called: in this process (tests) or on Modal."""
    shards: Callable[[List[int]], List[dict]]
    lock3: Callable[[], dict]
    nli: Callable[[List[str]], List[dict]]


def run(root: Path, smoke: bool, runner_for: Callable[["Paths", Inputs, Setup, str], Runner],
        setup: Optional[Setup] = None, log: Callable[[str], None] = print) -> dict:
    setup = setup or setup_for(smoke)
    paths = Paths(root, smoke)
    t0 = time.time()
    state: dict = {"status": "INCOMPLETE", "failure": None, "written": [], "started": now_utc(),
                   "smoke": smoke, "seconds_by": OrderedDict()}

    def lap(name: str, since: float) -> float:
        now = time.time()
        state["seconds_by"][name] = round(now - since, 1)
        return now

    try:
        t = t0
        inp = read_inputs(paths, setup)
        state["inp"] = inp
        state["lock1"] = "PASS"
        digest = inputs_digest(inp, paths, setup)
        state["digest"] = digest
        t = lap("lock1", t)
        runner = runner_for(paths, inp, setup, digest)

        state["shards"] = runner.shards(list(range(setup.shards)))
        state["lock3"] = runner.lock3()
        problems = lock3_problems(state["lock3"])
        if problems:
            raise LockFailure("LOCK 3", "; ".join(problems))
        t = lap("retrieve", t)

        ret_ = read_shards(paths, len(inp.rows), setup.shards)
        texts = fetch_passages(paths, inp, ret_["pids"].ravel())
        sel = selections(ret_, texts)
        pairs = {}
        for key in NLI_MODELS:
            pairs[key] = pair_list(ret_, sel, key)
            prem, hyp = pair_texts(pairs[key], inp.rows, texts)
            data = "".join(json.dumps({"p": p, "h": h}, ensure_ascii=True) + "\n" for p, h in zip(prem, hyp))
            ppath = paths.work / f"pairs_{key}.jsonl"
            if not finished(ppath, {"stage": f"pairs_{key}", "inputs": digest, "code": code_digest()}):
                save_stage(ppath, data.encode("utf-8"),
                           {"stage": f"pairs_{key}", "inputs": digest, "code": code_digest()})
        state["pairs"] = {k: int(len(v)) for k, v in pairs.items()}
        t = lap("passages", t)

        state["nli"] = runner.nli(list(NLI_MODELS))
        state["lock4"] = "PASS"
        probs = {}
        for key in NLI_MODELS:
            a = np.load(paths.nli(key), allow_pickle=False)
            if a.shape != (len(pairs[key]), 3):
                raise LockFailure("LOCK 4", f"nli_{key}.npy does not hold one row per pair")
            probs[key] = {(int(r_), int(p)): a[i] for i, (r_, p) in enumerate(pairs[key])}
        t = lap("nli", t)

        feats = features(inp.rows, ret_, sel, texts, probs)
        state["lock5"] = lock5(inp.rows, feats, inp, smoke)
        state["quantiles"] = quantile_table(inp.rows, feats["E"])
        state["counts"] = {"has_num": int(feats["has_num"].sum()), "num_found": int(feats["num_found"].sum()),
                           "dedup_changed": int((sel["main"] != sel["nodedup"]).any(axis=1).sum())}
        if not smoke:
            eb, pb = tables(inp.rows, ret_, sel, texts, probs, feats)
            models = OrderedDict((k, json.loads(paths.model_record(k).read_text(encoding="utf-8")))
                                 for k in NLI_MODELS)
            mb = json_bytes(models)
            rec = OrderedDict([("format", FORMAT), ("step", STEP), ("design", DESIGN),
                               ("code", OrderedDict([("scripts/step25b_evidence.py", lf_sha256(Path(__file__))),
                                                     ("src/evidence.py", lf_sha256(Path(ev.__file__))),
                                                     ("src/retrieval.py", lf_sha256(Path(ret.__file__))),
                                                     (f"scripts/{STEP24[0]}", STEP24[1])])),
                               ("inputs", inp.shas), ("rows", len(inp.rows)), ("pairs", state["pairs"]),
                               ("features", list(FEATURES)), ("lock3", {k: v for k, v in state["lock3"].items() if k != "seconds"}),
                               ("lock4", [n["lock4"] for n in state["nli"]]), ("lock5", state["lock5"]),
                               ("files", OrderedDict([(OUT_EVIDENCE, sha256_bytes(eb)),
                                                      (OUT_PASSAGES, sha256_bytes(pb)),
                                                      (OUT_MODELS, sha256_bytes(mb))]))])
            outs = ((OUT_EVIDENCE, eb), (OUT_PASSAGES, pb), (OUT_MODELS, mb), (OUT_RECORD, json_bytes(rec)))
            for name, data in outs:      # write-once, checked for all four before any is written
                if paths.out(name).exists() and paths.out(name).read_bytes() != data:
                    raise LockFailure("WRITE", f"{name} already exists with other content; nothing "
                                               f"was replaced")
            for name, data in outs:
                state["written"].append((name, sha256_bytes(data), write_once(paths.out(name), data)))
        lap("features", t)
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
    return {"status": state["status"], "failure": state["failure"],
            "locks": OrderedDict((k, lock_status(state, k)) for k in LOCK_ORDER),
            "seconds": state["seconds"]}


# ------------------------------------------------------------------------------------
# The report (A6: counts, digests, timings, label-free quantiles)
# ------------------------------------------------------------------------------------
def lock_status(state: dict, lock: str) -> str:
    failure = state.get("failure")
    if failure and failure[0] == lock:
        return "FAIL"
    done = {"LOCK 1": bool(state.get("lock1")), "LOCK 2": bool(state.get("lock1")),
            "LOCK 3": bool(state.get("lock3")),
            "LOCK 4": bool(state.get("lock4")), "LOCK 5": bool(state.get("lock5"))}
    return "PASS" if done[lock] else "NOT RUN"


def _rule(title: str) -> List[str]:
    return ["", "-" * 78, f"  {title}", "-" * 78]


def render_report(state: dict, setup: Setup) -> str:
    smoke = state["smoke"]
    L = ["=" * 78,
         f"  TRIAGE - step 25b{' (SMOKE RUN)' if smoke else ''}: retrieval and NLI for every answer",
         "  (Phase G; reads Phase T's answers through step 25a)",
         f"  {state['started']}   python {sys.version.split()[0]}", "=" * 78, "",
         f"  Design: {DESIGN}.",
         f"  Code: step 24-1 {STEP24[1][:16]}... imported (= its pin); this script "
         f"{lf_sha256(Path(__file__))[:16]}...;",
         f"  src/evidence.py {lf_sha256(Path(ev.__file__))[:16]}..., src/retrieval.py "
         f"{lf_sha256(Path(ret.__file__))[:16]}...; stage digest {code_digest()[:16]}..."]
    inp = state.get("inp")
    L += _rule("LOCK 1 - the inputs")
    if inp:
        L += [f"    step25a_answers.json {inp.shas['step25a_answers.json'][:16]}... written by 25a "
              f"{setup.step25a[1][:12]}... (its pin)",
              f"    step25a_answers.jsonl {inp.shas['step25a_answers.jsonl'][:16]}... = its record; "
              f"{inp.all_rows:,} answers, one each;",
              "      every query and hypothesis = src\\evidence.py's rule",
              f"    {TABLE_24C[0]} {inp.shas[TABLE_24C[0]][:16]}... (its pin); {TABLE_24} "
              f"{inp.shas[TABLE_24][:16]}... (24-3's input)"]
        for key, name in INDICES.items():
            L.append(f"    {name}: every file re-hashed = MANIFEST.json = its table; settings digest "
                     f"= retrieval.py's; {inp.num_docs[key]:,} passages")
        L.append(f"    the {len(inp.names['primary'])} passage files re-hashed = their records (24-1's and "
                 f"24-3's tables)")
        if smoke:
            L.append(f"    SMOKE: {len(inp.rows)} answers ({setup.smoke_per_set} per set, by sha256 of a seed)")
    L.append(f"    {lock_status(state, 'LOCK 1')}")
    L += _rule("LOCK 2 - the answers (checked by step 25a: its report)")
    L.append("    25a's file is bound to 25a's record and code above; no answer is changed here")
    L.append(f"    {lock_status(state, 'LOCK 2')}")

    L += _rule(f"STAGE B - BM25 top {ev.K_RETRIEVE} on both indices ({setup.shards} containers)")
    for s in state.get("shards") or []:
        if s.get("resumed"):
            L.append(f"    shard {s['shard']}: finished earlier (its record = this run's): re-used")
        else:
            secs = "; ".join(f"{k} load {a:.0f} s, queries {b:.0f} s" for k, (a, b) in s["seconds"].items())
            L.append(f"    shard {s['shard']}: {s['queries']:,} answers; {secs}")
    l3 = state.get("lock3")
    L += _rule("LOCK 3 - retrieval")
    if l3:
        for key, c in l3["compare"].items():
            L.append(f"    {INDICES[key]}: our top {ev.K_RETRIEVE} = bm25s's retrieve on {c['queries'] - c['different']} "
                     f"of {c['queries']} queries (tied positions {c['tied_positions']}, no token {c['no_token']})")
        k = l3["known"]
        L += [f"    known passages ({k['n']:,}, title + longest sentence): recall@1 {k['recall1']:.3f}, "
              f"@{KNOWN_K} {k['recall10']:.3f} (needs >= {KNOWN_MIN}), @{ev.K_RETRIEVE} {k['recall30']:.3f}",
              f"    de-duplication rule on {len(DEDUP_CASES)} hand-built cases: "
              f"{'right' if l3['dedup_cases'] else 'WRONG'}",
              f"    {l3['seconds'] / 60:.1f} min"]
    L.append(f"    {lock_status(state, 'LOCK 3')}")

    L += _rule("STAGE C - passages and NLI pairs")
    if state.get("pairs"):
        for k, n in state["pairs"].items():
            L.append(f"    {NLI_MODELS[k]}: {n:,} (answer, passage) pairs")
    L += _rule("STAGE D - NLI, and LOCK 4")
    for n in state.get("nli") or []:
        l4 = n["lock4"]
        d = n.get("describe") or {}
        L += [f"    {NLI_MODELS[n['model']]} commit {str(d.get('commit', '?'))[:12]}..., "
              f"{len(d.get('files', {}))} files = the record",
              f"      known pairs {l4['labels_right']} of {l4['pairs']} given their label; alone vs padded "
              f"batch {l4['batch_max_diff']:.1e} (<= {NLI_ATOL}); rows sum to 1 ({l4['sum_max_diff']:.0e})",
              ("      finished earlier: re-used" if n.get("resumed") else
               f"      {n.get('pairs', 0):,} pairs, {n.get('pairs_per_second', 0):,.0f} pairs/s, "
               f"{n.get('seconds', 0) / 60:.1f} min")]
    L.append(f"    {lock_status(state, 'LOCK 4')}")

    L += _rule("STAGE E - features (24a section 4) and LOCK 5")
    if state.get("lock5"):
        l5 = state["lock5"]
        L += [f"    {l5['rows']:,} answers, every feature present, E in [0, 1]; no indexed query token "
              f"{l5['no_token']:,}, no passage {l5['no_passage']:,} (E = 1)",
              f"    answers holding a number {state['counts']['has_num']:,}; all its numbers in the "
              f"5 passages {state['counts']['num_found']:,}; answers whose 5 changed by "
              f"de-duplication {state['counts']['dedup_changed']:,}",
              "    E = 1 - max P(entail) over 5 passages: quantiles 10/25/50/75/90% (label-free)"]
        for k, q in state["quantiles"].items():
            L.append(f"      {k:<14}" + "  ".join(f"{v:.3f}" for v in q))
    L.append(f"    {lock_status(state, 'LOCK 5')}")

    L += _rule("PHASE T (Ankur's rule: flagged)")
    L += ["    - Reads techqa's questions and answers only through step 25a's file. No Phase T file",
          "      is read or written here; no correctness or mode label is read (no AUROC: step 27).",
          "    - A6: counts, digests and timings only - no question, answer, qid or passage."]
    L += _rule("WRITTEN")
    for name, sha, how in state.get("written", []):
        L.append(f"    {sha}  tables/{name}  ({how})")
    if smoke:
        L.append("    SMOKE: stage files under data:step25/smoke/ and this report; no table")
    if state["seconds_by"]:
        L.append("    minutes: " + ", ".join(f"{k} {v / 60:.1f}" for k, v in state["seconds_by"].items()))
    L.append(f"    wall clock {state.get('seconds', 0) / 60:.1f} min")
    L += ["", "=" * 78]
    L.append("  " + "   ".join(f"{k} {lock_status(state, k)}" for k in LOCK_ORDER))
    if state["status"] == "COMPLETE":
        L.append(f"  RESULT: PASS - {'SMOKE RUN' if smoke else 'STEP 25'} COMPLETE. Send this report to Claude.")
    else:
        lock, msg = state["failure"] or ("ERROR", "unknown")
        L.append(f"  RESULT: FAIL at {lock} - {msg}")
        L.append("  Nothing was marked complete (no table written). Send this report to Claude.")
        if state.get("traceback"):
            L += ["", state["traceback"]]
    name = SMOKE_REPORT if smoke else REPORT
    L += ["", f"  Fetch this report:  modal volume get --force {OUTPUTS_VOLUME} {name} .", "=" * 78]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------
# Local runner (tests): every part in this process
# ------------------------------------------------------------------------------------
def local_runner(make_model: Callable[[Paths], Callable[[str], object]]):
    def runner_for(paths: Paths, inp: Inputs, setup: Setup, digest: str) -> Runner:
        return Runner(
            shards=lambda ids: [retrieve_shard(paths, inp, setup, i, digest, log=lambda s: None) for i in ids],
            lock3=lambda: lock3_job(paths, inp, setup),
            nli=lambda keys: [nli_job(paths, k, digest, setup.nli_batch, make_model(paths), log=lambda s: None)
                              for k in keys])
    return runner_for


# ------------------------------------------------------------------------------------
# Modal: the app, its functions and the entry point
# ------------------------------------------------------------------------------------
if modal is not None:
    _image = (
        modal.Image.debian_slim(python_version=PYTHON_VERSION)
        .pip_install(*PIP_PINS)
        .env({"DISABLE_TQDM": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HOME": HF_MOUNT,
              "TOKENIZERS_PARALLELISM": "false"})
        .add_local_dir(str(CODE_ROOT / "src"), remote_path=f"{REMOTE_ROOT}/src",
                       ignore=["**/__pycache__/**", "**/*.pyc"])
        .add_local_file(str(CODE_ROOT / "scripts" / STEP24[0]),
                        remote_path=f"{REMOTE_ROOT}/scripts/{STEP24[0]}")
    )
    try:
        _corpus_vol = modal.Volume.from_name(CORPUS_VOLUME, version=2)
    except TypeError as _exc:  # pragma: no cover
        raise SystemExit("This Modal client is too old for v2 Volumes. Run: pip install -U modal") from _exc
    _data_vol = modal.Volume.from_name(DATA_VOLUME)
    _outputs_vol = modal.Volume.from_name(OUTPUTS_VOLUME)
    _hf_vol = modal.Volume.from_name(HF_VOLUME)
    _VOLS = {f"{REMOTE_ROOT}/{m24.CORPUS_DIR}": _corpus_vol, f"{REMOTE_ROOT}/data": _data_vol,
             f"{REMOTE_ROOT}/outputs": _outputs_vol}
    app = modal.App(APP_NAME, image=_image)

    def _inputs(smoke: bool):
        paths, setup = Paths(Path(REMOTE_ROOT), smoke), setup_for(smoke)
        return paths, read_inputs(paths, setup, rehash=False), setup

    @app.function(cpu=4.0, memory=65536, timeout=6 * 3600, volumes=_VOLS,
                  retries=modal.Retries(max_retries=1, initial_delay=30.0))
    def shard_remote(i: int, smoke: bool, digest: str) -> dict:
        _data_vol.reload()
        paths, inp, setup = _inputs(smoke)
        try:
            return retrieve_shard(paths, inp, setup, i, digest)
        except FAILURES as exc:
            return {"shard": i, "lock_failure": [exc.lock, exc.message]}
        finally:
            _data_vol.commit()

    @app.function(cpu=4.0, memory=65536, timeout=3 * 3600, volumes=_VOLS)
    def lock3_remote(smoke: bool) -> dict:
        paths, inp, setup = _inputs(smoke)
        return lock3_job(paths, inp, setup)

    @app.function(gpu="A100-40GB", cpu=4.0, memory=32768, timeout=4 * 3600,
                  volumes={**_VOLS, HF_MOUNT: _hf_vol})
    def nli_remote(key: str, smoke: bool, digest: str) -> dict:
        _data_vol.reload()
        paths, setup = Paths(Path(REMOTE_ROOT), smoke), setup_for(smoke)

        def make(k: str):
            folder, rec = resolve_model(paths, k, hub_download)
            return HFModel(folder, rec)
        try:
            return nli_job(paths, key, digest, setup.nli_batch, make)
        except FAILURES as exc:
            return {"model": key, "lock_failure": [exc.lock, exc.message]}
        finally:
            _data_vol.commit()
            _hf_vol.commit()

    def _check(results: List[dict]) -> List[dict]:
        for r in results:
            if isinstance(r, BaseException):
                raise RuntimeError(f"{type(r).__name__}: {r}")
            if r.get("lock_failure"):
                raise LockFailure(*r["lock_failure"])
        return results

    def modal_runner(paths: Paths, inp: Inputs, setup: Setup, digest: str) -> Runner:
        _data_vol.commit()                       # the GPU and CPU containers read data:step25
        lock3_call = lock3_remote.spawn(paths.smoke)

        def shards(ids: List[int]) -> List[dict]:
            n = len(ids)
            return _check(list(shard_remote.map(ids, [paths.smoke] * n, [digest] * n,
                                                return_exceptions=True)))

        def nli(keys: List[str]) -> List[dict]:
            _data_vol.commit()                   # the pairs files, before the GPUs read them
            n = len(keys)
            out = _check(list(nli_remote.map(keys, [paths.smoke] * n, [digest] * n,
                                             return_exceptions=True)))
            _data_vol.reload()
            return out

        def lock3() -> dict:
            _data_vol.reload()                   # the shards' files
            return lock3_call.get()
        return Runner(shards=shards, lock3=lock3, nli=nli)

    @app.function(cpu=4.0, memory=65536, timeout=12 * 3600, volumes=_VOLS,
                  retries=modal.Retries(max_retries=0))
    def orchestrate_remote(smoke: bool) -> dict:
        try:
            return run(Path(REMOTE_ROOT), smoke, modal_runner)
        finally:
            _data_vol.commit()
            _outputs_vol.commit()

    @app.local_entrypoint()
    def main(smoke: bool = False) -> None:
        print(f"Step 25b on Modal (app {APP_NAME}){' - SMOKE RUN' if smoke else ''}. The run continues "
              f"if this terminal disconnects (use --detach).")
        summary = orchestrate_remote.remote(smoke)
        print(f"\nStep 25b {summary['status']}" + (f" at {summary['failure'][0]}" if summary["failure"] else ""))
        name = SMOKE_REPORT if smoke else REPORT
        print(f"Fetch the report:\n    modal volume get --force {OUTPUTS_VOLUME} {name} .")


# ------------------------------------------------------------------------------------
# --test: an invented corpus, both indices built with bm25s, 25a's file, a stub NLI model
# ------------------------------------------------------------------------------------
SECRET = "SECRETQ"
_TOPICS = ("volcano", "glacier", "pianist", "reactor", "falcon", "harbor", "meteor", "saffron",
           "lantern", "copper", "orchid", "canyon")


def _passage_rows(rng, page0: int, n_pages: int, topics: Sequence[str]) -> List[dict]:
    rows = []
    filler = [f"w{i}" for i in range(300)]
    for a in range(n_pages):
        topic = topics[a % len(topics)]
        page = page0 + a
        for seq in range(4):
            words = list(rng.choice(filler, size=40)) + [topic] * (1 + seq % 2) + [f"page{page}"]
            if seq == 1:
                words += ["year", str(1900 + page)]
            rows.append({"page_id": page, "rev": 1, "title": f"Title {topic} {page}", "section": "",
                         "seq": seq, "n_words": len(words), "text": " ".join(words)})
        rows.append(dict(rows[-1], seq=4, text=rows[-1]["text"] + " tail"))   # a near copy
    return rows


def _write_passages(path: Path, rows: List[dict], group: int = 7) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    cols = {n: [r[n] for r in rows] for n, _t in m24.PASSAGE_SCHEMA_FIELDS}
    pq.write_table(pa.table(cols, schema=m24.passage_schema()), str(path), row_group_size=group)


def _build_index(folder: Path, texts: List[str], offsets: List[dict]) -> dict:
    import bm25s

    folder.mkdir(parents=True, exist_ok=True)
    tok = bm25s.tokenize(texts, lower=ret.LOWER, token_pattern=ret.TOKEN_PATTERN,
                         stopwords=list(ret.STOPWORDS), stemmer=ret.stem_words, show_progress=False)
    r = bm25s.BM25(k1=ret.K1, b=ret.B, method=ret.METHOD)
    r.index(tok, show_progress=False)
    r.save(str(folder))
    st = dict(ret.settings(), settings_digest=ret.settings_digest())
    (folder / "retrieval_settings.json").write_bytes(m24.json_bytes(st))
    (folder / "pid_offsets.json").write_bytes(m24.json_bytes(offsets))
    man = {"files": m24.index_manifest(folder), "num_docs": len(texts), "step": "test"}
    (folder / "MANIFEST.json").write_bytes(m24.json_bytes(man))
    return man


class StubNLI:
    """The real interface; probabilities from word overlap (content words of the hypothesis
    found in the premise) and 'not': deterministic, batch-independent."""
    columns = [0, 1, 2]

    def __init__(self, record: Optional[dict] = None, wrong: bool = False, batchy: bool = False,
                 scale: float = 1.0):
        self.record, self.wrong, self.batchy, self.scale, self.calls = record, wrong, batchy, scale, 0

    def one(self, p: str, h: str) -> np.ndarray:
        words = lambda t: {w for w in ev._WORD.findall(t.lower()) if w not in ret.STOPWORDS
                           and w not in ("answer",)}
        hw, pw = words(h), words(p)
        raw = lambda t: set(ev._WORD.findall(t.lower()))
        neg = ("not" in raw(h)) != ("not" in raw(p))
        share = len(hw & pw) / max(len(hw), 1)
        if neg:
            v = np.array([0.05, 0.15, 0.8])
        elif share >= 0.6:
            v = np.array([0.5 + 0.4 * share, 0.05, 0.05])
        else:
            v = np.array([0.1 + 0.2 * share, 0.8 - 0.2 * share, 0.1])
        v = v * np.array([self.scale, 1.0, 1.0])
        v = v / v.sum()
        return v[::-1].copy() if self.wrong else v

    def probs(self, premises, hypotheses, batch_size: int = 64) -> np.ndarray:
        self.calls += 1
        out = np.array([self.one(p, h) for p, h in zip(premises, hypotheses)]).reshape(-1, 3)
        if self.batchy and len(premises) > 1:
            out = out * 0.9 + 0.1 / 3
        return out

    def too_long(self, hyps, limit: int) -> int:
        return sum(len(h.split()) > limit for h in hyps)


class _World:
    """Two 'FineWiki' passage files and techqa's added file; 24-1's index on the first two,
    24-3's on all three; their tables; 25a's record and answers."""

    def __init__(self, root: Path):
        self.root = Path(root)
        rng = np.random.default_rng(3)
        self.paths = Paths(self.root)
        names = ["000_00000.parquet", "000_00001.parquet", "techqa_sources.parquet"]
        groups = [_passage_rows(rng, 100, 6, _TOPICS[:6]), _passage_rows(rng, 200, 6, _TOPICS[6:]),
                  _passage_rows(rng, 900, 3, ("quasar", "isotope", "enzyme"))]
        self.passages: List[dict] = []
        offs, first = [], 0
        for n, g in zip(names, groups):
            _write_passages(self.paths.c24.passage_file(n), g)
            offs.append(OrderedDict([("file", n), ("first_pid", first), ("passages", len(g))]))
            first += len(g)
            self.passages += g
        texts = [ret.index_text(r["title"], r["text"]) for r in self.passages]
        n1 = offs[2]["first_pid"]
        man1 = _build_index(self.paths.index("sidx"), texts[:n1], offs[:2])
        manc = _build_index(self.paths.index("primary"), texts, offs)
        doc1 = {"files": {n: {"passages": {"sha256": sha256_file(self.paths.c24.passage_file(n))},
                              "passages_count": o["passages"]} for n, o in zip(names[:2], offs[:2])},
                "index": man1, "pid_offsets": [o["first_pid"] for o in offs[:2]]}
        self.paths.tables.mkdir(parents=True, exist_ok=True)
        self.paths.table24.write_bytes(m24.json_bytes(doc1))
        docc = {"inputs": {TABLE_24: sha256_file(self.paths.table24)},
                "index": {"manifest": manc, "pid_offsets": offs},
                "added": {"name": names[2], "files": {"passages": {
                    "sha256": sha256_file(self.paths.c24.passage_file(names[2]))}}}}
        self.paths.table24c.write_bytes(m24.json_bytes(docc))
        self.names, self.offs = names, offs
        self.write_25a()
        self.setup = Setup(step25a=("step25a_answers.py", "a" * 64), table24c=sha256_file(self.paths.table24c),
                           shards=3, lock3_queries=12, lock3_known=20, smoke_per_set=4, nli_batch=4)
        self.downloads: List[str] = []
        self.commit_suffix = ""
        self.model_kw: dict = {}

    def reseal(self) -> None:
        """Every MANIFEST.json, both tables and 24-3's pin made again from the folders as they
        are now: a world whose records agree with a changed file."""
        for key in INDICES:
            d = self.paths.index(key)
            man = json.loads((d / "MANIFEST.json").read_text())
            man["files"] = m24.index_manifest(d)
            (d / "MANIFEST.json").write_bytes(m24.json_bytes(man))
        doc1 = json.loads(self.paths.table24.read_text())
        doc1["index"] = json.loads((self.paths.index("sidx") / "MANIFEST.json").read_text())
        self.paths.table24.write_bytes(m24.json_bytes(doc1))
        docc = json.loads(self.paths.table24c.read_text())
        docc["index"]["manifest"] = json.loads((self.paths.index("primary") / "MANIFEST.json").read_text())
        docc["inputs"][TABLE_24] = sha256_file(self.paths.table24)
        self.paths.table24c.write_bytes(m24.json_bytes(docc))
        self.setup = replace(self.setup, table24c=sha256_file(self.paths.table24c))

    def answer_rows(self) -> List[dict]:
        rows = []
        for i, topic in enumerate(_TOPICS + ("quasar", "isotope")):
            for arm in ("llada", "dream"):
                kind = "techqa" if topic in ("quasar", "isotope") or i % 4 == 0 else "fact"
                ds = "phy" if kind == "techqa" else ("triviaqa", "hotpotqa", "commonsenseqa")[i % 3]
                q = f"{SECRET} which page tells of the {topic}?"
                a = f"the {topic} year {1900 + 100 + i}" if arm == "llada" else f"maybe {topic} w{i}"
                rows.append((kind, arm, ds, f"{ds[:3]}_{i:05d}", q, a))
        rows.append(("fact", "llada", "triviaqa", "tri_99999", f"{SECRET} qqqzzz?", "xxyyzz"))
        rows.append(("fact", "dream", "triviaqa", "tri_99998", f"{SECRET} what?", ""))
        return [OrderedDict([("set", k), ("arm", a), ("dataset", d), ("qid", q), ("question", qu),
                             ("answer", an), ("query", ev.query_text(qu, an)),
                             ("hypothesis", ev.hypothesis(qu, an))]) for k, a, d, q, qu, an in rows]

    def write_25a(self, rows: Optional[List[dict]] = None, code: str = "a" * 64) -> None:
        rows = rows or self.answer_rows()
        head = OrderedDict([("format", "triage-step25a-answers/1"), ("rows", len(rows))])
        data = ("\n".join([json.dumps(head)] + [json.dumps(r) for r in rows]) + "\n").encode()
        self.paths.answers.parent.mkdir(parents=True, exist_ok=True)
        self.paths.answers.write_bytes(data)
        counts: dict = {}
        for r in rows:
            counts.setdefault(r["set"], {}).setdefault(r["arm"], {}).setdefault(r["dataset"], 0)
            counts[r["set"]][r["arm"]][r["dataset"]] += 1
        rec = {"format": "triage-step25a-record/1", "code": {"scripts/step25a_answers.py": code},
               "rows": len(rows), "counts": counts, "files": {self.paths.answers.name: sha256_bytes(data)}}
        self.paths.record25a.write_bytes(m24.json_bytes(rec))
        self.rows = rows

    def download(self, repo: str, commit: Optional[str]) -> Tuple[str, Path]:
        self.downloads.append(repo)
        folder = self.root / "hf" / repo.replace("/", "--")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps({"repo": repo}))
        return (commit or ("c0ffee" + repo[-4:])) + self.commit_suffix, folder

    def make_model(self, paths: Paths) -> Callable[[str], object]:
        def make(key: str):
            _folder, rec = resolve_model(paths, key, self.download)
            return StubNLI(rec, scale=0.7 if key == "snli" else 1.0, **self.model_kw)
        return make

    def run(self, smoke: bool = False, setup: Optional[Setup] = None) -> dict:
        return run(self.root, smoke, local_runner(self.make_model), setup=setup or self.setup,
                   log=lambda s: None)

    def report(self, smoke: bool = False) -> str:
        return Paths(self.root, smoke).report.read_text(encoding="utf-8")


def _evidence(paths: Paths) -> dict:
    import pyarrow.parquet as pq
    return pq.read_table(str(paths.out(OUT_EVIDENCE))).to_pydict()


class TestParts(unittest.TestCase):

    def test_pins(self):
        self.assertEqual(lf_sha256(CODE_ROOT / "scripts" / STEP24[0]), STEP24[1])
        self.assertEqual(lf_sha256(CODE_ROOT / "scripts" / STEP25A[0]), STEP25A[1])
        self.assertEqual(TABLE_24C[1], "3d62bf3dbea4c0128d5dbf2ac6942238639743e754e9cc85ebcb240dfdd1747a")
        self.assertEqual((ev.K_RETRIEVE, ev.K_PRIMARY, ev.DEDUP_N, ev.DEDUP_MIN), (30, 5, 5, 0.90))
        self.assertEqual(list(INDICES.values()), ["bm25_finewiki_en_techqa", "bm25_finewiki_en"])

    def test_top_k(self):
        s = np.array([0, 2, 5, 2, 0, 5, 1, 2], dtype=np.float32)
        p, v = ev.top_k(s, 4)
        self.assertEqual(p.tolist(), [2, 5, 1, 3])          # ties by pid
        self.assertEqual(v.tolist(), [5, 5, 2, 2])
        p, v = ev.top_k(s, 30)
        self.assertEqual(p.tolist(), [2, 5, 1, 3, 7, 6])    # only positive scores
        self.assertEqual(ev.top_k(np.zeros(5), 3)[0].size, 0)

    def test_retrieve_empty_token(self):
        class R:
            vocab_dict = {"volcano": 0, "": 1}
            def get_tokens_ids(self, toks):
                return [0 if t == "volcano" else 1 for t in toks]
            def get_scores_from_ids(self, ids):
                assert 1 not in ids, "the empty token reached bm25s"
                return np.array([0.0, 2.0, 1.0], dtype=np.float32)
        p, s, n = ev.retrieve(R(), ret.Tokenizer(), "volcano qqq")
        self.assertEqual((p.tolist(), n), ([1, 2], 1))
        self.assertEqual(ev.retrieve(R(), ret.Tokenizer(), "qqq")[2], 0)

    def test_select(self):
        c = [(0, 1, "a b c d e f g h"), (1, 1, "A b c d e f g h"), (2, 2, "a b c d e f g h"),
             (3, 1, "x y z u v w q r"), (4, 3, "m n o p q r s t")]
        self.assertEqual(ev.select(c, 5), [0, 2, 3, 4])     # 1 is a near copy of 0, same page
        self.assertEqual(ev.select(c, 2), [0, 2])
        self.assertEqual(ev.select(c, 5, dedup=False), [0, 1, 2, 3, 4])
        self.assertTrue(dedup_cases_ok())
        # containment is measured on the lower-ranked passage's 5-grams: 9 of 10 is enough
        long = " ".join(f"t{i}" for i in range(14))
        self.assertTrue(ev.is_duplicate(long, long.replace("t13", "zz")))         # 9/10
        self.assertFalse(ev.is_duplicate(long, long.replace("t12", "zz")))        # 8/10

    def test_numbers_scores_labels(self):
        self.assertEqual(ev.numbers_found("about 1,200.5 kJ and -3", ["it was 1200.5", "then -3 C"]), (True, True))
        self.assertEqual(ev.numbers_found("about 12", ["it was 1200"]), (True, False))
        self.assertEqual(ev.numbers_found("12 and 7", ["it was 12"]), (True, False))   # every number
        self.assertEqual(ev.numbers_found("Paris", ["1"]), (False, False))
        e, c = ev.scores_of(np.array([[0.2, 0.5, 0.3], [0.6, 0.3, 0.1]]))
        self.assertAlmostEqual(e, 0.4)
        self.assertAlmostEqual(c, 0.3 - 0.6)
        self.assertEqual(ev.scores_of(np.zeros((0, 3))), (1.0, 0.0))
        self.assertEqual(ev.label_columns({0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}), [2, 1, 0])
        self.assertEqual(ev.label_columns({"0": "entailment", "1": "neutral", "2": "contradiction"}), [0, 1, 2])
        with self.assertRaises(ValueError):
            ev.label_columns({0: "entailment", 1: "not_entailment"})
        with self.assertRaises(ValueError):
            ev.label_columns({0: "entailment", 1: "neutral", 2: "contradiction", 3: "neutral2"})

    def test_texts(self):
        self.assertEqual(ev.hypothesis(" Q \n here? ", " A  b "), "Q here? Answer: A b")
        self.assertEqual(ev.hypothesis("Q?", ""), "Q? Answer:")
        self.assertEqual(ev.premise("T", "x y"), "T\nx y")

    def test_hf_wrapper(self):
        """src/evidence.py's NLIModel on a tiny random DeBERTa: labels by name, input order
        kept under length sorting, a pair alone = in a padded batch."""
        try:
            import torch  # noqa: F401
            from transformers import (BertTokenizerFast, DebertaV2Config,
                                      DebertaV2ForSequenceClassification)
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"torch/transformers not installed ({exc})")
        tmp = Path(tempfile.mkdtemp(prefix="nli_"))
        try:
            words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(
                {w for p, h, _l in KNOWN_PAIRS for w in ev._WORD.findall((p + " " + h).lower())} | {"long", "x"})
            (tmp / "vocab.txt").write_text("\n".join(words) + "\n")
            BertTokenizerFast(str(tmp / "vocab.txt")).save_pretrained(str(tmp))
            torch.manual_seed(0)
            cfg = DebertaV2Config(vocab_size=len(words), hidden_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, intermediate_size=64, max_position_embeddings=128,
                                  num_labels=3, id2label={0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"},
                                  label2id={"CONTRADICTION": 0, "NEUTRAL": 1, "ENTAILMENT": 2}, pad_token_id=0)
            DebertaV2ForSequenceClassification(cfg).save_pretrained(str(tmp))
            m = ev.NLIModel(str(tmp), device="cpu", max_length=64)
            self.assertEqual(m.columns, [2, 1, 0])
            prem = [p for p, _h, _l in KNOWN_PAIRS] + ["long " * 50]
            hyp = [h for _p, h, _l in KNOWN_PAIRS] + ["x"]
            many = m.probs(prem, hyp, batch_size=3)
            alone = np.vstack([m.probs([p], [h], batch_size=1) for p, h in zip(prem, hyp)])
            self.assertLess(float(np.abs(many - alone).max()), 1e-5)
            self.assertLess(float(np.abs(many.sum(axis=1) - 1).max()), 1e-6)
            enc = m.tokenizer(prem[:1], hyp[:1], return_tensors="pt")
            with torch.no_grad():
                raw = torch.softmax(m.model(**enc).logits, -1).numpy()[0]
            self.assertTrue(np.allclose(alone[0], raw[[2, 1, 0]], atol=1e-6))   # by name
            self.assertEqual(m.probs([], []).shape, (0, 3))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestRun(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="step25b_"))
        self.w = _World(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def assertFails(self, lock: str, needle: str, smoke: bool = False, **kw):
        out = self.w.run(smoke=smoke, **kw)
        self.assertEqual(out["status"], "INCOMPLETE")
        rep = self.w.report(smoke)
        self.assertIn(f"RESULT: FAIL at {lock}", rep)
        self.assertIn(needle, rep)
        self.assertFalse(self.w.paths.out(OUT_EVIDENCE).exists())
        return rep

    def test_full_run(self):
        out = self.w.run()
        rep = self.w.report()
        self.assertEqual(out["status"], "COMPLETE", rep)
        self.assertEqual(list(out["locks"].values()), ["PASS"] * 5)
        e = _evidence(self.w.paths)
        n = len(self.w.rows)
        self.assertEqual(len(e["row"]), n)
        self.assertEqual(e["qid"], [r["qid"] for r in self.w.rows])
        for k in ("E", "E_k1", "E_k10", "E_nodedup", "E_sidx", "E_snli"):
            self.assertTrue(all(0 <= v <= 1 for v in e[k]))
        # no indexed token -> no passage, E = 1, E_contra = 0
        i = [r["qid"] for r in self.w.rows].index("tri_99999")
        self.assertEqual((e["n_passages"][i], e["E"][i], e["E_contra"][i], e["query_tokens"][i]), (0, 1.0, 0.0, 0))
        self.assertIn("no indexed query token 2", rep)
        # E by hand for each answer: retrieval, de-duplication, the stub, 24a's formula
        stub = StubNLI()
        r = load_index(self.w.paths.index("primary"))
        tok = ret.Tokenizer()
        for j, row in enumerate(self.w.rows):
            p, _s, _n = ev.retrieve(r, tok, row["query"])
            cands = [(int(x), self.w.passages[x]["page_id"], self.w.passages[x]["text"]) for x in p]
            keep = [cands[c][0] for c in ev.select(cands, 5)]
            prem = [ev.premise(self.w.passages[x]["title"], self.w.passages[x]["text"]) for x in keep]
            want = ev.scores_of(stub.probs(prem, [row["hypothesis"]] * len(prem)))
            self.assertAlmostEqual(e["E"][j], want[0], places=6)
            self.assertAlmostEqual(e["E_contra"][j], want[1], places=6)
            self.assertEqual(e["num_found"][j], ev.numbers_found(row["answer"], prem)[1])
            self.assertEqual(e["n_passages"][j], len(keep))
            self.assertAlmostEqual(e["E_snli"][j], ev.scores_of(StubNLI(scale=0.7).probs(
                prem, [row["hypothesis"]] * len(prem)))[0], places=6)
            nod = [cands[c][0] for c in range(min(5, len(cands)))]
            pn = [ev.premise(self.w.passages[x]["title"], self.w.passages[x]["text"]) for x in nod]
            self.assertAlmostEqual(e["E_nodedup"][j], ev.scores_of(stub.probs(pn, [row["hypothesis"]] * len(pn)))[0],
                                   places=6)
        self.assertGreater(sum(e["num_found"]), 0)
        self.assertGreater(sum(e["has_num"]), sum(e["num_found"]) - 1)
        self.assertRegex(rep, r"changed by de-duplication [1-9]")   # it mattered somewhere
        # the passages table
        import pyarrow.parquet as pq
        pt = pq.read_table(str(self.w.paths.out(OUT_PASSAGES))).to_pydict()
        self.assertEqual(set(pt["index"]), {"primary", "sidx"})
        skipped = [k for k, (ix, rk, dr) in enumerate(zip(pt["index"], pt["rank"], pt["dedup_rank"]))
                   if ix == "primary" and rk <= 5 and dr == 0]
        self.assertTrue(skipped)                                   # a near copy left out of the 5
        kept = [(r_, dr, pe) for r_, ix, dr, pe in zip(pt["row"], pt["index"], pt["dedup_rank"], pt["p_entail"])
                if ix == "primary" and 1 <= dr <= 10]
        self.assertTrue(all(not math.isnan(pe) for _r, _d, pe in kept))   # every one of the 10 scored
        sn = [pe for ix, dr, pe in zip(pt["index"], pt["dedup_rank"], pt["s_entail"]) if ix == "primary"]
        self.assertTrue(all(not math.isnan(v) for v, dr in zip(sn, [d for ix, d in zip(pt["index"], pt["dedup_rank"])
                                                                    if ix == "primary"]) if 1 <= dr <= 5))
        side = [pid for pid, ix in zip(pt["pid"], pt["index"]) if ix == "sidx"]
        first_added = json.loads(self.w.paths.table24c.read_text())["index"]["pid_offsets"][2]["first_pid"]
        self.assertTrue(all(pid < first_added for pid in side))   # S-idx has no techqa passage
        # models: recorded once; the record table
        models = json.loads(self.w.paths.out(OUT_MODELS).read_text())
        self.assertEqual(list(models), list(NLI_MODELS))
        self.assertEqual(models["primary"]["repo"], NLI_MODELS["primary"])
        rec = json.loads(self.w.paths.out(OUT_RECORD).read_text())
        self.assertEqual(rec["files"][OUT_EVIDENCE], sha256_file(self.w.paths.out(OUT_EVIDENCE)))
        # A6
        text = rep + self.w.paths.out(OUT_RECORD).read_text()
        self.assertNotIn(SECRET, text)
        for row in self.w.rows:
            self.assertNotIn(row["qid"], rep)
        self.assertNotIn("page1", rep)
        # a second run re-uses every stage and writes the same bytes
        out2 = self.w.run()
        self.assertEqual(out2["status"], "COMPLETE", self.w.report())
        rep2 = self.w.report()
        self.assertIn("finished earlier (its record = this run's): re-used", rep2)
        self.assertIn("(unchanged)", rep2)
        self.assertEqual(len(self.w.downloads), 4)              # the record's commit fetched again

    def test_smoke(self):
        out = self.w.run(smoke=True)
        rep = self.w.report(True)
        self.assertEqual(out["status"], "COMPLETE", rep)
        self.assertIn("SMOKE: 8 answers", rep)
        self.assertFalse(self.w.paths.out(OUT_EVIDENCE).exists())
        self.assertTrue((self.tmp / "data" / "step25" / "smoke" / "nli_primary.npy").exists())
        self.assertFalse((self.tmp / "data" / "step25" / "full").exists())
        # the full run afterwards uses the smoke's model records
        self.assertEqual(self.w.run()["status"], "COMPLETE")
        self.assertEqual(json.loads(self.w.paths.model_record("primary").read_text())["commit"],
                         "c0ffee" + NLI_MODELS["primary"][-4:])

    def test_smoke_rows(self):
        rows = self.w.rows
        a, b = smoke_rows(rows, 3), smoke_rows(list(reversed(rows)), 3)
        self.assertEqual(sorted(r["qid"] + r["arm"] for r in a), sorted(r["qid"] + r["arm"] for r in b))
        self.assertEqual(Counter(r["set"] for r in a), Counter({"fact": 3, "techqa": 3}))

    # ---- LOCK 1 -----------------------------------------------------------------
    def test_25a_code(self):
        self.w.write_25a(code="b" * 64)
        self.assertFails("LOCK 1", "not written by the pinned step 25a")

    def test_25a_bytes(self):
        self.w.paths.answers.write_bytes(self.w.paths.answers.read_bytes() + b"\n")
        self.assertFails("LOCK 1", "differs from 25a's record")

    def test_25a_rule(self):
        rows = self.w.answer_rows()
        rows[2]["query"] = rows[2]["query"] + " extra"
        self.w.write_25a(rows)
        self.assertFails("LOCK 1", "query or hypothesis is not src\\evidence.py's")

    def test_table_pin(self):
        self.assertFails("LOCK 1", "is not 24-3's table", setup=replace(self.w.setup, table24c="0" * 64))

    def test_table24(self):
        self.w.paths.table24.write_bytes(self.w.paths.table24.read_bytes() + b" ")
        self.assertFails("LOCK 1", "not the 24-1 table 24-3 was built on")

    def test_index_file(self):
        f = self.w.paths.index("sidx") / "vocab.index.json"
        f.write_bytes(f.read_bytes() + b" ")
        self.assertFails("LOCK 1", "the finished index changed")

    def test_settings(self):
        f = self.w.paths.index("primary") / "retrieval_settings.json"
        st = json.loads(f.read_text())
        st["settings_digest"] = "0" * 64
        f.write_bytes(m24.json_bytes(st))
        man = json.loads((f.parent / "MANIFEST.json").read_text())
        man["files"] = m24.index_manifest(f.parent)
        (f.parent / "MANIFEST.json").write_bytes(m24.json_bytes(man))
        self.assertFails("LOCK 1", "MANIFEST.json is not its table's")   # the table pins the folder
        self.w.reseal()                                                    # ... and if it did not
        self.assertFails("LOCK 1", "built with other retrieval settings")

    def test_offsets(self):
        f = self.w.paths.index("sidx") / "pid_offsets.json"
        offs = json.loads(f.read_text())
        offs[1]["first_pid"] += 1
        f.write_bytes(m24.json_bytes(offs))
        self.w.reseal()
        self.assertFails("LOCK 1", "pid offsets are not its table's")

    def test_half_written(self):
        self.assertEqual(self.w.run(smoke=True)["status"], "COMPLETE")
        sidecar(Paths(self.tmp, True).shard(0)).unlink()
        self.assertFails("RESUME", "is half written", smoke=True)

    def test_passage_file(self):
        f = self.w.paths.c24.passage_file("000_00001.parquet")
        f.write_bytes(f.read_bytes() + b"\0")
        self.assertFails("LOCK 1", "passage file 000_00001.parquet differs from its record")

    def test_model_record(self):
        self.assertEqual(self.w.run(smoke=True)["status"], "COMPLETE")
        self.w.commit_suffix = "x"
        self.assertFails("LOCK 1", "is not the recorded one")

    # ---- LOCK 3 -----------------------------------------------------------------
    def test_lock3_compare(self):
        orig = ev.retrieve

        def bent(r, tok, q, k=ev.K_RETRIEVE):
            p, s, n = orig(r, tok, q, k)
            if len(p) > 2 and s[0] != s[1]:
                p = p.copy()
                p[[0, 1]] = p[[1, 0]]
            return p, s, n
        with mock.patch.object(ev, "retrieve", bent):
            self.assertFails("LOCK 3", "differs from bm25s")

    def test_lock3_short(self):
        orig = ev.retrieve

        def bent(r, tok, q, k=ev.K_RETRIEVE):
            p, s, n = orig(r, tok, q, k)
            return p[:2], s[:2], n                  # a list cut short: bm25s has more positives
        with mock.patch.object(ev, "retrieve", bent):
            self.assertFails("LOCK 3", "differs from bm25s")

    def test_lock3_known(self):
        orig = known_queries

        def bent(paths, inp, n):
            pids, qs = orig(paths, inp, n)
            return [p + 1 for p in pids], qs          # each query then looks for its neighbour
        with mock.patch(f"{__name__}.known_queries", bent):
            self.assertFails("LOCK 3", "known passages at rank")

    def test_lock3_dedup(self):
        with mock.patch.object(ev, "is_duplicate", lambda a, b, n=5, cut=0.9: False):
            self.assertFails("LOCK 3", "de-duplication rule fails")

    # ---- LOCK 4 -----------------------------------------------------------------
    def test_lock4_labels(self):
        self.w.model_kw = {"wrong": True}
        self.assertFails("LOCK 4", "known pairs not given their label")

    def test_lock4_batch(self):
        self.w.model_kw = {"batchy": True}
        self.assertFails("LOCK 4", "padded batch differ")

    def test_lock4_long(self):
        with mock.patch.object(sys.modules[__name__], "HYP_MAX_TOKENS", 3):
            self.assertFails("LOCK 4", "hypotheses longer than 3 tokens")

    # ---- LOCK 5, resume, write-once -------------------------------------------------
    def test_lock5(self):
        orig = ev.scores_of
        with mock.patch.object(ev, "scores_of", lambda p: (orig(p)[0] + 1.5, orig(p)[1])):
            self.assertFails("LOCK 5", "outside [0, 1]")

    def test_resume_conflict(self):
        self.assertEqual(self.w.run()["status"], "COMPLETE")
        side = sidecar(self.w.paths.shard(1))
        d = json.loads(side.read_text())
        d["record"]["inputs"] = "other"
        side.write_bytes(m24.json_bytes(d))
        for name in (OUT_EVIDENCE, OUT_PASSAGES, OUT_MODELS, OUT_RECORD):
            self.w.paths.out(name).unlink()
        self.assertFails("RESUME", "made from other inputs or code")

    def test_resume_changed(self):
        self.assertEqual(self.w.run(smoke=True)["status"], "COMPLETE")
        f = Paths(self.tmp, True).nli("primary")
        f.write_bytes(f.read_bytes() + b"\0")
        self.assertFails("RESUME", "changed after it was written", smoke=True)

    def test_write_once(self):
        self.w.paths.out(OUT_PASSAGES).write_bytes(b"other")
        self.assertFails("WRITE", "already exists with other content")
        self.assertEqual(self.w.paths.out(OUT_PASSAGES).read_bytes(), b"other")


def run_tests() -> int:
    suite = unittest.TestSuite()
    loader = unittest.defaultTestLoader
    for c in (TestParts, TestRun):
        suite.addTests(loader.loadTestsFromTestCase(c))
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    print("\nRESULT: " + ("ALL TESTS PASS" if res.wasSuccessful() else "TESTS FAILED"))
    return 0 if res.wasSuccessful() else 1


def cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 25b - retrieval and NLI for every answer")
    ap.add_argument("--test", action="store_true", help="run the tests (no data needed)")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    print(f"Step 25b runs on Modal:\n    {RUN_CMD} --smoke\n    {RUN_CMD}")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
