"""
TRIAGE - Phase T, step T14: techqa's per-mode table (the domain result).

Pre-registration: claude/stepT13-preregistration.md, approved by Ankur on 2026-11-19 with
T13.D1 = (A) (dCL on the rule's labels primary, the locked-in readings co-primary, the
hand-label safeguard) and T13.D3 = (i) (no "DynHD (unfiltered)" row). Its template is step
23 (claude/step23a-preregistration.md) and 23h's hand-label method (its section 6.1).

How to run (repo D:\\PROJECTS\\triage-dlm) - only after T11-3 is complete (seal and compare):

    python scripts\\stepT14_per_mode.py --test
    the uploads in the delivery note, once
    modal run --detach modal_app.py::run_cpu --script stepT14_per_mode.py
    modal volume get --force triage-outputs stepT14_per_mode.txt .

T11-3's three files were pinned at T14-1b (2026-11-26), after T11-3-5, as T9 pinned T8's
seals after T8-2. With a pin missing the run refuses before reading anything.

WHAT IT COMPUTES (T13 sections 4-8), per model, on T12's frame:
  H3t  dCL = AUROC(inconsistent) - AUROC(locked_in), the rule's labels; 10 tests (P, C,
       TRE, TraceDet, DynHD x 2 models), Holm; supported if p_holm < 0.05 and dCL > 0
  H2t  AUROC(locked_in vs correct): near chance / weak / detects (inverted)
  H1t  dIL = AUROC(interleaving) - AUROC(locked_in), descriptive
  S8t  the pooled hand labels (T6d 60 + T11-3 68 per model), 23h's DesignAUROC
  S1-S10, D7 (the fact-trained rows), D8 (step 23 recomputed exactly; the domain deltas),
  D11 (echo, degenerate, overall, late regret, the circularity check), D10 (the wording)
Pairs form only within one domain x one T12 fold; 1,000 bootstrap resamples, seed 20260909.

THE LOCKS
  1 inputs      T12's files, T11's tables and counts, v1.0, T11-3's labels, results and
                seals, T6c's results and key, step 23's frozen inputs (the 23c freeze)
  2 joins       one row per answer; the correct flags agree; the folds; T11-2's cells;
                60 + 68 labels per model, each a wrong answer with T11's mode
  3 regression  step 23's table and H1-H3 recomputed exactly; T11-3's pooled locked_in
                precision recomputed from its labels file
  4 statistics  step 23's coverage simulation; the weighted engines equal the pair engine
                at unit weights

A6: AUROCs, counts and digests only - no question, gold, answer, qid or note.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import re
import shutil
import sys
import tempfile
import time
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ===========================================================================
# The earlier steps' code, imported after its pins
# ===========================================================================
T12B = ("stepT12b_crossfit.py", "33683bd1056b6fb125c60abfe655347e94fbcacc8885eb784c13d64a77f4a216")
STEP23 = ("step23_per_mode.py", "e4fa7640480e76b4622f761870425355d05238e2d1328e40155ddae946c7aabc")
STEP23H = ("step23h_per_mode_v2.py", "ee61c1569d8e96989d1fec99ab7c24bf5f29e07616d1b82bf24ccf04bea0942f")


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    """A step's module, after the sha256 of its LF text."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; T14 imports its code.")
    got = lf_sha256(path)
    if pin is not None and got != pin:
        raise SystemExit(f"{path.name} has sha256 {got[:16]}..., pinned {pin[:16]}... "
                         f"T14 must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    saved = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod


t12b = load_pinned("stepT12b_for_t14", HERE / T12B[0], T12B[1])
t12a, t11b, t11, t6d = t12b.t12a, t12b.t11b, t12b.t11, t12b.t6d
s23 = load_pinned("step23_for_t14", HERE / STEP23[0], STEP23[1])
s23h = load_pinned("step23h_for_t14", HERE / STEP23H[0], STEP23H[1])
freeze = t12b.freeze

from src import config, techqa                                     # noqa: E402
from src import dataset_registry as dr                             # noqa: E402

# ===========================================================================
# Constants (T13)
# ===========================================================================
STEP = "T14"
PREREG = ("claude/stepT13-preregistration.md (approved 2026-11-19: D1 = (A), D3 = (i); the "
          "128 labels per model reconciled in its section 5.1)")
FORMAT = "techqa-t14/1"
ARMS = ("llada", "dream")
ARM_NAME = {"llada": "LLaDA", "dream": "Dream"}
DOMAINS = tuple(techqa.DOMAINS)
DATASETS = tuple(techqa.DATASET_PREFIX + d for d in DOMAINS)
KINDS = tuple(techqa.KINDS)
K_FOLDS = 5
MODES = tuple(s23.MODES)                       # locked_in, interleaving, inconsistent, echo, degenerate
CLASS = dict(s23.CLASS)                        # correct 0, then 1-5
S_L, S_I, S_C = s23.S_L, s23.S_I, s23.S_INC
SETS = tuple(s23.SETS)                         # "all wrong", then the five modes
DETECTORS = ("P", "C", "TRE", "TraceDet", "DynHD")          # the families (T13.D3)
FACT_ROWS = ("TraceDet (fact-trained)", "DynHD (fact-trained)")   # T13.D7
LATE = ("late regret", "late regret (token ids)")            # T13.D11
ALL_DET = DETECTORS + FACT_ROWS + LATE
TRAINING_FREE = ("P", "C", "TRE")
SCORE_COLUMN = OrderedDict([("P", ("f", "e_all_rounds")), ("C", ("f", "e_content_all_rounds")),
                            ("TRE", ("f", "tre")), ("TraceDet", ("o", "tracedet")),
                            ("DynHD", ("o", "dynhd")),
                            ("TraceDet (fact-trained)", ("o", "tracedet_fact")),
                            ("DynHD (fact-trained)", ("o", "dynhd_fact")),
                            ("late regret", ("f", "late_regret")),
                            ("late regret (token ids)", ("f", "late_regret_ids"))])
ALPHA = 0.05
SIZE = 0.10                                    # the readings' 10-point line (as 23a's H1)
NEAR_CHANCE = s23.NEAR_CHANCE                  # 0.60
DEFINITIONAL_RHO = s23.DEFINITIONAL_RHO        # 0.80
N_BOOT = 1000
SEED = config.SEED
HAND_CLASS = {"L": 1, "I": 2, "C": 3, "X": 0}  # S8t: X is not a positive
ROBUST_WITH_INTERVAL = ("S2", "S4", "S6", "S7", "S9")
SIGN_ONLY = ("S1", "S3", "S10")

# T12's five files (T13 section 9; stepT12-design.md, sections 10 and 12)
T12_FILES = OrderedDict([
    ("t12_features.csv", t12b.T12A_FILES["t12_features.csv"]),
    ("t12_evidence.npz", t12b.T12A_FILES["t12_evidence.npz"]),
    ("t12a.json", t12b.T12A_FILES["t12a.json"]),
    ("t12_oof_scores.csv", "0a712c6b1c2316bb14ee984c797d7759266b1cf390360f3e21c1261fcee65b6a"),
    ("t12b.json", "1dc53934aa58b780b95e7485c62f0e1e85dff7117420b6244b0dddbc5e3910c0")])
FEATURE_NEED = ("arm", "dataset", "qid", "kind", "origin", "correct", "e_all_rounds",
                "e_content_all_rounds", "n_content", "tre", "late_regret", "late_regret_ids")
OOF_NEED = ("arm", "dataset", "qid", "correct", "fold", "tracedet", "dynhd", "tracedet_fact",
            "dynhd_fact")
# T11-3's files, pinned at T14-1b (2026-11-26) from T11-3-5's report and Ankur's Get-FileHash;
# with any pin None the run refuses before reading anything (T11b.D6, T12.D8)
T11B_FILES = OrderedDict([
    ("t11b_labels.jsonl", "837350881f80beda0328be325a2784998c1e934fe40bf800d991ce7358fd5450"),
    ("t11b_results.json", "a45aba28da8b6a7f0210994825001c14473499e35a6f3e6f2954cc409906dc91"),
    ("t11b_seals.jsonl", "4a5e73218b31192596b23105d4d902500425d9cad0ff9fa076efaf31522ab981")])
T11B_UNPINNED = OrderedDict((n, None) for n in T11B_FILES)
T6C_RESULTS_PREFIX = "991d26f5eb44a4c2"        # T10-2's record of T6c's results file
STRATA_9 = tuple(t11b.POOLED)                  # P.L P.I P.C P.X N.L N.I N.C N.Xd N.Xe
FRAME_N = OrderedDict([("pilot", 60), ("non-pilot", 68)])          # T13 section 5.1
SEEN_T6C = {"llada": 19, "dream": 18}          # T13 section 5.2: T6d answers also on T6c's sheet
LENIENT = {"llada": 49, "dream": 21}           # T13 section 7 (S4) = T11-2's lenient_correct
V1_FILE = "v1.0/techqa_v1.0.jsonl"             # listed in v1.0's manifest (dataset_registry's note)
FACT_S8A_PREFIX = "5b30e5bc"                   # 23h's certified JSON (the 23h-1 record)
T10_KEYS = ("t10_results.json",) + tuple(f"t10_correct_{a}.jsonl" for a in ARMS)
EXPECTED = {"llada": (2423, 1622), "dream": (2406, 1612)}          # T12's frame (rows, wrong)
CELLS = {"llada": OrderedDict([("locked_in", 237), ("interleaving", 58), ("inconsistent", 523),
                               ("echo", 271), ("degenerate", 533)]),
         "dream": OrderedDict([("locked_in", 551), ("interleaving", 87), ("inconsistent", 948),
                               ("echo", 8), ("degenerate", 18)])}  # T11-2
T11_ROWS = 2423                                                   # one per v1.0 item
TECHQA_OUT = "t14"                                                # techqa/t14/ on the data Volume
REPORT = "stepT14_per_mode.txt"
JSON_NAME, CSV_NAME = "t14_per_mode.json", "t14_per_mode.csv"
CSV_FIELDS = ("arm", "analysis", "group", "detector", "quantity", "estimate", "ci_lo", "ci_hi",
              "n_pos", "n_neg", "reading")
RUN_CMD = "modal run --detach modal_app.py::run_cpu --script stepT14_per_mode.py"
GET_CMD = f"modal volume get --force triage-outputs {REPORT} ."

_lines: List[str] = []
QUIET = [False]


class Stop(RuntimeError):
    """A LOCK failed or an input is missing: nothing is written but the report."""


def say(text: str = "") -> None:
    _lines.append(text)
    if not QUIET[0]:
        print(text, flush=True)


def rule(char: str = "-") -> None:
    say(char * 78)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=False, ensure_ascii=True, allow_nan=False)
            + "\n").encode("utf-8")


def clean(x):
    """JSON-safe: NaN and infinities become None, numpy scalars Python numbers."""
    if isinstance(x, dict):
        return OrderedDict((str(k), clean(v)) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [clean(v) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ===========================================================================
# Paths and the design (the tests replace them)
# ===========================================================================
@dataclass
class Paths(t12b.Paths):
    @property
    def t14(self) -> Path:
        return Path(self.data_dir) / "techqa" / TECHQA_OUT

    @property
    def t11b_dir(self) -> Path:
        return self.p11b.t11b

    @property
    def v1_dir(self) -> Path:
        return Path(self.data_dir) / "techqa"

    def report_path(self) -> Path:
        return Path(self.out_dir) / REPORT


@dataclass
class Design:
    t12_files: Dict[str, str] = field(default_factory=lambda: OrderedDict(T12_FILES))
    t11_tables: Dict[str, str] = field(default_factory=lambda: dict(t11b.T11_TABLE_SHA256))
    t11_counts: Optional[str] = t11b.T11_COUNTS_SHA256
    t11b_files: Dict[str, Optional[str]] = field(default_factory=lambda: OrderedDict(T11B_FILES))
    t6c_results_prefix: str = T6C_RESULTS_PREFIX
    v1_spec: dict = field(default_factory=lambda: dict(dr.TECHQA_V1 or {}))
    expected: Dict[str, Tuple[int, int]] = field(default_factory=lambda: dict(EXPECTED))
    cells: Dict[str, Dict[str, int]] = field(default_factory=lambda: {a: dict(c) for a, c in CELLS.items()})
    t11_rows: int = T11_ROWS
    frame_n: Dict[str, int] = field(default_factory=lambda: dict(FRAME_N))
    seen_t6c: Dict[str, int] = field(default_factory=lambda: dict(SEEN_T6C))
    lenient: Dict[str, int] = field(default_factory=lambda: dict(LENIENT))
    fact_s8a_prefix: str = FACT_S8A_PREFIX
    threshold: Dict[str, float] = field(default_factory=lambda: dict(t11b.THRESHOLD))
    n_boot: int = N_BOOT
    seed: int = SEED
    fact_ctx: Optional[Callable[[], object]] = None   # None: 23h's Ctx on the repo, step 23's counts
    code_check: Optional[Callable] = None             # None: fact_code_check (the 23c freeze)
    lock4_s23: Optional[Callable] = None              # None: step 23's own LOCK 4
    sims: int = s23.COVERAGE_SIMS                     # LOCK 4's coverage simulations


# ===========================================================================
# LOCK 1 - the inputs
# ===========================================================================
def pinned_bytes(path: Path, pin: Optional[str], what: str, missing_hint: str) -> bytes:
    if not Path(path).exists():
        raise Stop(f"{Path(path).name} is missing ({missing_hint})")
    data = Path(path).read_bytes()
    got = sha256_bytes(data)
    if pin is not None and got != pin:
        raise Stop(f"{Path(path).name} has sha256 {got[:16]}..., not {what}'s {pin[:16]}...")
    return data


def read_csv_bytes(data: bytes, name: str, need: Sequence[str]) -> List[dict]:
    rd = csv.DictReader(io.StringIO(data.decode("utf-8")))
    missing = [c for c in need if c not in (rd.fieldnames or [])]
    if missing:
        raise Stop(f"{name} lacks the column(s) {missing}")
    return list(rd)


def to_float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


@dataclass
class Inputs:
    features: List[dict]
    oof: List[dict]
    t11: Dict[str, Dict[str, dict]]                 # arm -> qid -> T11's row
    t10: Dict[str, Dict[str, bool]]                 # arm -> qid -> T10's correct flag
    items: Dict[str, dict]                          # qid -> v1.0 item
    labels: List[dict]                              # T11-3's pooled labels (no note kept)
    results: dict                                   # t11b_results.json
    seals: List[dict]
    t6c_sheet: set                                  # (arm, qid) on T6c's sheet
    shas: "OrderedDict[str, str]"


def read_v1(paths: Paths, design: Design) -> Tuple[Dict[str, dict], str]:
    """v1.0 on its pin: the manifest, every file it lists, the split file among them, and the
    counts the freeze recorded (24-2's reader, as T8's load_v1 checks them)."""
    spec = design.v1_spec
    why = dr.check_v1_spec(spec) if spec else "techqa v1.0 is not frozen"
    if why:
        raise Stop(why)
    mpath = paths.v1_dir / str(spec["manifest"])
    pinned_bytes(mpath, spec["manifest_sha256"], "the freeze", "techqa/v1.0 on triage-data")
    names = set()
    for sha, name in t12b.t11.t8.read_sha_lines(mpath):
        p = mpath.parent / name
        if not p.exists() or file_sha(p) != sha:
            raise Stop(f"{Path(name).name}, listed in {mpath.name}, is missing or changed")
        names.add(p.resolve())
    split = paths.v1_dir / V1_FILE
    if split.resolve() not in names:
        raise Stop(f"{mpath.name} does not list {Path(V1_FILE).name}")
    rows = techqa.read_jsonl(split)
    items = {it.get("qid"): it for it in rows}
    counts = Counter(techqa.DATASET_PREFIX + str(it.get("domain")) for it in rows)
    kinds = Counter((it.get("source") or {}).get("kind") for it in rows)
    if (len(items) != len(rows) or len(rows) != spec["total"] or dict(counts) != dict(spec["counts"])
            or dict(kinds) != dict(spec["counts_by_kind"])):
        raise Stop(f"v1.0 holds {len(rows)} items, not the freeze's counts")
    return items, file_sha(mpath)


def read_t11_table(paths: Paths, arm: str, pin: Optional[str]) -> Tuple[Dict[str, dict], dict, str]:
    path = paths.p11.modes(arm)
    data = pinned_bytes(path, pin, "T11-2", "T11-2 wrote it on triage-data, techqa/t11/")
    rows = t6d.read_jsonl(data)
    head, body = (rows[0], rows[1:]) if rows else ({}, [])
    if head.get("format") != t11.MODES_FORMAT or head.get("arm") != arm or head.get("n") != len(body):
        raise Stop(f"{path.name} is not T11's table for {arm}")
    by_qid = {r["qid"]: r for r in body}
    if len(by_qid) != len(body):
        raise Stop(f"{path.name} holds a qid twice")
    return by_qid, head, sha256_bytes(data)


def read_t10(paths: Paths, record: dict, shas: dict) -> Dict[str, Dict[str, bool]]:
    """T10's tables and results on the sha256 that T11-2 recorded of them (its tables' header,
    `inputs`); T11-2 had checked them against T10's own writer."""
    out = {}
    rpath = next((p for p in paths.p11.t10_results if p.exists()), None)
    if rpath is None:
        raise Stop("t10_results.json is missing (T10's upload, techqa/t10/)")
    if file_sha(rpath) != record.get("t10_results.json"):
        raise Stop("t10_results.json is not the file T11-2 read")
    shas["t10_results.json"] = record["t10_results.json"]
    for arm in ARMS:
        name = f"t10_correct_{arm}.jsonl"
        data = pinned_bytes(paths.p11.t10_table(arm), record.get(name) or "?", "T11-2's record",
                            "T10's upload, techqa/t10/")
        rows = t6d.read_jsonl(data)
        head = rows[0] if rows else {}
        if (head.get("format") != t11.t10.TABLE_FORMAT or head.get("arm") != arm
                or head.get("n") != len(rows) - 1
                or head.get("t10_results_sha256") != record["t10_results.json"]):
            raise Stop(f"{name} is not T10's table for {arm}")
        out[arm] = {r["qid"]: bool(r["correct"]) for r in rows[1:]}
        shas[name] = sha256_bytes(data)
    return out


def read_t6c_sheet(paths: Paths, design: Design, record: dict, shas: dict) -> set:
    """(arm, qid) on T6c's sheet: T6c's results on the sha256 T10 and T11-2 recorded (T10-2's
    record: 991d26f5...), then T6c's key on the sha256 its results name."""
    rpath, kpath = paths.p6d.t6c_results, paths.p6d.t6c_key
    want = record.get("t6c_results.json")
    if not want or not want.startswith(design.t6c_results_prefix):
        raise Stop("T11-2's record of T6c's results is not T10-2's")
    data = pinned_bytes(rpath, want, "T11-2's record", "techqa/human/t6c/ on triage-data")
    doc = json.loads(data.decode("utf-8"))
    key = pinned_bytes(kpath, (doc.get("sheet") or {}).get("key_sha256") or "?", "T6c's results",
                       "upload it: see the delivery note")
    kdoc = json.loads(key.decode("utf-8"))
    if kdoc.get("format") != t6d.T6C_KEY_FORMAT:
        raise Stop("t6c_key.json is not T6c's key")
    shas["t6c_results.json"], shas["t6c_key.json"] = want, sha256_bytes(key)
    return {(r["arm"], r["qid"]) for r in kdoc.get("items", [])}


def read_t11b(paths: Paths, design: Design, shas: dict) -> Tuple[List[dict], dict, List[dict]]:
    """T11-3's labels, results and seals on the sha256 recorded at T11-3-5; one seal, and the
    results bound to it and to T11's tables."""
    blobs = {}
    for name, pin in design.t11b_files.items():
        blobs[name] = pinned_bytes(paths.t11b_dir / name, pin, "T11-3-5",
                                   "upload T11-3's files: see the delivery note")
        shas[name] = sha256_bytes(blobs[name])
    rows = t6d.read_jsonl(blobs["t11b_labels.jsonl"])
    if not rows or rows[0].get("format") != t11b.LABELS_FORMAT:
        raise Stop("t11b_labels.jsonl is not T11-3's labels file")
    keep = ("arm", "qid", "dataset", "frame", "stratum", "N", "k", "weight", "mode", "label")
    labels = [OrderedDict((k, r.get(k)) for k in keep) for r in rows[1:]]       # the note stays out
    results = json.loads(blobs["t11b_results.json"].decode("utf-8"))
    if results.get("format") != t11b.RESULTS_FORMAT:
        raise Stop("t11b_results.json is not T11-3's results file")
    seals = t6d.read_jsonl(blobs["t11b_seals.jsonl"])
    found = [r for r in seals if r.get("kind") == "seal"]
    if len(found) != 1 or found[0].get("format") != t11b.SEAL_FORMAT:
        raise Stop("t11b_seals.jsonl does not hold T11-3's one seal: T14 runs only after it")
    seal = results.get("seal") or {}
    if (seal.get("files"), seal.get("sealed_at")) != (found[0].get("files"), found[0].get("sealed_at")):
        raise Stop("t11b_results.json was not computed on the sealed sheets")
    rin = results.get("inputs") or {}
    if any(rin.get(f"t11_modes_{a}.jsonl") != design.t11_tables[a] for a in ARMS) \
            or rin.get("t11_counts.json") != design.t11_counts:
        raise Stop("t11b_results.json was computed on other T11 tables")
    return labels, results, seals


def read_inputs(paths: Paths, design: Design) -> Tuple[Inputs, List[str]]:
    """LOCK 1. Every file on its pin; T11-3's files only once T11-3-5 has pinned them."""
    shas: "OrderedDict[str, str]" = OrderedDict()
    unpinned = [n for n, pin in design.t11b_files.items() if pin is None]
    if unpinned:
        raise Stop("T11-3 is not complete: its labels, results and seals files are pinned only "
                   "after T11-3-5 (the seal and --compare). T14 waits; nothing was read")
    t12 = {}
    for name, pin in design.t12_files.items():
        t12[name] = pinned_bytes(paths.t12 / name, pin, "T12", "T12 wrote it on triage-data, techqa/t12/")
        shas[name] = sha256_bytes(t12[name])
    features = read_csv_bytes(t12["t12_features.csv"], "t12_features.csv", FEATURE_NEED)
    oof = read_csv_bytes(t12["t12_oof_scores.csv"], "t12_oof_scores.csv", OOF_NEED)
    tables, heads = {}, {}
    for arm in ARMS:
        tables[arm], heads[arm], shas[f"t11_modes_{arm}.jsonl"] = read_t11_table(
            paths, arm, design.t11_tables[arm])
    cdata = pinned_bytes(paths.p11.counts, design.t11_counts, "T11-2", "beside T11's tables")
    shas["t11_counts.json"] = sha256_bytes(cdata)
    record = dict(heads[ARMS[0]].get("inputs") or {})
    if any(dict(heads[a].get("inputs") or {}) != record for a in ARMS[1:]):
        raise Stop("T11's two tables record different inputs")
    items, shas["v1.0 MANIFEST.sha256"] = read_v1(paths, design)
    if record.get("techqa v1.0 MANIFEST.sha256") != shas["v1.0 MANIFEST.sha256"]:
        raise Stop("T11-2 read another v1.0")
    t10 = read_t10(paths, record, shas)
    labels, results, seals = read_t11b(paths, design, shas)
    sheet = read_t6c_sheet(paths, design, record, shas)
    lines = [f"{n:24} {v[:16]}..." for n, v in shas.items()]
    return Inputs(features, oof, tables, t10, items, labels, results, seals, sheet, shas), lines


# ===========================================================================
# LOCK 2 - the joins
# ===========================================================================
@dataclass
class Arm:
    arm: str
    keys: List[Tuple[str, str]]                     # (dataset, qid), T12a's order
    domain: np.ndarray
    kind: np.ndarray
    fold: np.ndarray
    cls: np.ndarray                                 # 0 correct, CLASS[mode] for a wrong answer
    cls_complete: np.ndarray                        # S10
    lenient: np.ndarray
    cluster: np.ndarray                             # S9: template (computed) or the item
    n_content: np.ndarray
    tercile: np.ndarray
    stable: np.ndarray
    cands: np.ndarray
    scores: np.ndarray                              # (len(ALL_DET), N)
    ranks: np.ndarray
    index: Dict[Tuple[str, str], int]


def template_of(item: dict) -> Optional[str]:
    gen = item.get("generator") or {}
    return gen.get("template_id")


def join_arm(inp: Inputs, arm: str, design: Design) -> Tuple[Arm, List[str]]:
    lines: List[str] = []
    feats = [r for r in inp.features if r["arm"] == arm]
    oofs = {(r["dataset"], r["qid"]): r for r in inp.oof if r["arm"] == arm}
    keys = [(r["dataset"], r["qid"]) for r in feats]
    n_rows, n_wrong = design.expected[arm]
    if len(keys) != n_rows or len(set(keys)) != n_rows or set(keys) != set(oofs):
        raise Stop(f"{arm}: T12's two files do not hold the same {n_rows} answers")
    t11rows, t10 = inp.t11[arm], inp.t10[arm]
    if len(t11rows) != design.t11_rows or set(t11rows) != set(inp.items) or set(t10) != set(inp.items):
        raise Stop(f"{arm}: T10's and T11's tables do not hold one row per v1.0 item")
    bad = Counter()
    dom, kind, fold, cls, cls_c, lenient, cluster = [], [], [], [], [], [], []
    ncont, stable, cands = [], [], []
    for (ds, q), f in zip(keys, feats):
        o, t = oofs[(ds, q)], t11rows.get(q)
        item = inp.items.get(q)
        if t is None or item is None or t.get("dataset") != ds:
            bad["no T11 row or v1.0 item"] += 1
            continue
        wrong = t12b.is_wrong(f["correct"])
        if (t12b.is_wrong(o["correct"]) != wrong or bool(t.get("correct")) == wrong
                or t10[q] == wrong or bool(t.get("empty"))):
            bad["correct flags differ, or an empty answer"] += 1
        if ds not in DATASETS or f["kind"] not in KINDS or t.get("kind") != f["kind"] \
                or (item.get("source") or {}).get("kind") != f["kind"] \
                or techqa.DATASET_PREFIX + str(item.get("domain")) != ds:
            bad["dataset or kind differs"] += 1
            continue
        fo = to_float(o["fold"])
        if not (math.isfinite(fo) and fo == int(fo) and 0 <= int(fo) < K_FOLDS):
            bad["fold not 0-4"] += 1
            continue
        mode = t.get("mode") if wrong else "correct"
        if mode not in CLASS:
            bad["no mode"] += 1
            continue
        mic = t.get("mode_if_complete") if wrong and t.get("mode_if_complete") in MODES else mode
        dom.append(DATASETS.index(ds))
        kind.append(KINDS.index(f["kind"]))
        fold.append(int(fo))
        cls.append(CLASS[mode])
        cls_c.append(CLASS[mic])
        lenient.append(bool(wrong and t.get("lenient_correct")))
        tid = template_of(item) if f["kind"] == "computed" else None
        if f["kind"] == "computed" and not tid:
            bad["a computed item without a template"] += 1
            continue
        cluster.append(f"T|{tid}" if tid else f"Q|{q}")
        ncont.append(to_float(f["n_content"]))
        stable.append(to_float(t.get("stable_top3")) if wrong else float("nan"))
        cands.append(to_float(t.get("cands_top3")) if wrong else float("nan"))
    if any(bad.values()):
        raise Stop(f"{arm}: " + "; ".join(f"{k} {v}" for k, v in sorted(bad.items())))
    in_frame = set(keys)
    missing = [q for q, t in t11rows.items() if (t.get("dataset"), q) not in in_frame]
    if len(missing) != design.t11_rows - n_rows or not all(
            t11rows[q].get("empty") is True and t11rows[q].get("correct") is False and not t10[q]
            for q in missing):
        raise Stop(f"{arm}: T11's rows outside T12's frame are not its empty answers")
    cls = np.asarray(cls, dtype=np.int64)
    counts = OrderedDict((m, int((cls == CLASS[m]).sum())) for m in MODES)
    if int((cls > 0).sum()) != n_wrong or counts != OrderedDict(design.cells[arm]):
        raise Stop(f"{arm}: the wrong answers or the mode cells are not T11-2's")
    domain = np.asarray(dom, dtype=np.int64)
    cl_ids = {}
    for c, d in zip(cluster, domain.tolist()):
        if cl_ids.setdefault(c, d) != d:
            raise Stop(f"{arm}: a template's items lie in two domains")
    cl_index = {c: i for i, c in enumerate(sorted(cl_ids))}
    ncont = np.asarray(ncont, dtype=float)
    n_len = int(np.asarray(lenient, dtype=bool).sum())
    if not np.isfinite(ncont).all() or n_len != design.lenient[arm]:
        raise Stop(f"{arm}: n_content is missing, or lenient_correct is {n_len}, not T11-2's "
                   f"{design.lenient[arm]}")
    terc = np.empty(len(keys), dtype=np.int64)
    for j in range(len(DOMAINS)):
        m = domain == j
        if m.any():
            terc[m] = s23.terciles(ncont[m])
    scores = []
    for det in ALL_DET:
        src, col = SCORE_COLUMN[det]
        rows = feats if src == "f" else [oofs[k] for k in keys]
        v = np.asarray([to_float(r[col]) for r in rows], dtype=float)
        if det in LATE:
            v = s23h.nan_as_zero(v)                  # 23h's P2: undefined late regret scores 0
        elif not np.isfinite(v).all():
            raise Stop(f"{arm}: {det} has a missing score")
        scores.append(v)
    scores = np.vstack(scores)
    ranks = np.vstack([s23.dense_ranks(s) for s in scores])
    arm_obj = Arm(arm, keys, domain, np.asarray(kind, dtype=np.int64), np.asarray(fold, dtype=np.int64),
                  cls, np.asarray(cls_c, dtype=np.int64), np.asarray(lenient, dtype=bool),
                  np.asarray([cl_index[c] for c in cluster], dtype=np.int64), ncont, terc,
                  np.asarray(stable, dtype=float), np.asarray(cands, dtype=float), scores, ranks,
                  {k: i for i, k in enumerate(keys)})
    lines.append(f"{ARM_NAME[arm]}: {n_rows:,} answers ({n_wrong:,} wrong) = T12's frame; every "
                 f"correct flag agrees (T10, T11, T12a, T12b); folds 0-4; the "
                 f"{design.t11_rows - n_rows} answers outside it are T11's empty ones")
    lines.append("  the rule's cells = T11-2's: " + ", ".join(f"{m} {n}" for m, n in counts.items()))
    per_tpl = Counter(template_of(it) for it in inp.items.values()
                      if (it.get("source") or {}).get("kind") == "computed")
    lines.append(f"  correct {int((cls == 0).sum()):,}; lenient_correct among the wrong {n_len} "
                 f"(= T11-2's); S9's clusters {len(cl_ids):,}, of them templates "
                 f"{sum(1 for c in cl_ids if c.startswith('T|'))} (v1.0: {len(per_tpl)} templates, "
                 f"{min(per_tpl.values(), default=0)}-{max(per_tpl.values(), default=0)} items each)")
    return arm_obj, lines


def check_labels(inp: Inputs, arms: Dict[str, Arm], design: Design) -> Tuple[Dict[str, List[dict]], List[str]]:
    """LOCK 2 for T11-3's labels: 60 + 68 per model, k and the weights, each a wrong answer
    with T11's mode."""
    lines, out = [], {}
    for arm in ARMS:
        rows = [r for r in inp.labels if r["arm"] == arm]
        frames = Counter(r["frame"] for r in rows)
        if dict(frames) != dict(design.frame_n):
            raise Stop(f"{arm}: the labels file holds " + ", ".join(f"{f} {n}" for f, n in sorted(frames.items()))
                       + ", not " + ", ".join(f"{f} {n}" for f, n in design.frame_n.items()))
        k = Counter(r["stratum"] for r in rows)
        for r in rows:
            ok = (r["stratum"] in STRATA_9 and r["label"] in HAND_CLASS and r["k"] == k[r["stratum"]]
                  and 0 < r["k"] <= r["N"] and abs(r["weight"] - r["N"] / r["k"]) < 1e-12
                  and r["frame"] == ("pilot" if r["stratum"].startswith("P.") else "non-pilot"))
            i = arms[arm].index.get((r["dataset"], r["qid"]))
            if not ok or i is None or arms[arm].cls[i] == 0 or MODES[arms[arm].cls[i] - 1] != r["mode"]:
                raise Stop(f"{arm}: a labelled answer is not a wrong answer with T11's mode, or its "
                           f"stratum, k or weight is off")
        if len({(r["dataset"], r["qid"]) for r in rows}) != len(rows):
            raise Stop(f"{arm}: an answer is labelled twice")
        seen = sum(1 for r in rows if r["frame"] == "pilot" and (arm, r["qid"]) in inp.t6c_sheet)
        if seen != design.seen_t6c[arm]:
            raise Stop(f"{arm}: {seen} pilot labels are on T6c's sheet, not T13's {design.seen_t6c[arm]}")
        out[arm] = rows
        lines.append(f"{ARM_NAME[arm]}: {len(rows)} labels = " + " + ".join(
            f"{design.frame_n[f]} {f}" for f in design.frame_n) + "; nine strata, k and weights as "
            "the file states; every one a wrong answer with T11's mode")
        lines.append(f"  hand letters L {sum(r['label'] == 'L' for r in rows)}, I "
                     f"{sum(r['label'] == 'I' for r in rows)}, C {sum(r['label'] == 'C' for r in rows)}, X "
                     f"{sum(r['label'] == 'X' for r in rows)}; also on T6c's sheet {seen} (= T13's)")
    return out, lines


# ===========================================================================
# The engines
# ===========================================================================
from src import evaluate as ev                                     # noqa: E402


def evaluate(engine, n_boot: int, seed: int) -> dict:
    """Step 23's `evaluate`, with the resample count a parameter (= it at 1,000; LOCK 4)."""
    pu, ru = engine.bootstrap(seed=seed, n_boot=n_boot)
    return dict(engine=engine,
                pooled=(engine.auroc_pooled(pu), engine.auroc_pooled(ru)),
                groups=(engine.auroc_groups(pu), engine.auroc_groups(ru)),
                mean=(engine.auroc_mean(pu), engine.auroc_mean(ru)))


def arm_engines(a: Arm) -> "OrderedDict[str, object]":
    """The primary analysis and S3, S4, S6, S7, S10, each with its own rows or strata
    (step 23's `arm_engines` on techqa: domains in place of datasets)."""
    n = len(a.keys)
    rows = np.arange(n)
    base = a.domain * K_FOLDS + a.fold                     # domain x fold
    keep4 = ~((a.cls > 0) & a.lenient)
    c = len(CLASS)
    out = OrderedDict()
    out["primary"] = s23.PairEngine(a.ranks, rows, a.cls, base, a.domain, c)
    out["S4"] = s23.PairEngine(a.ranks, rows[keep4], a.cls[keep4], base[keep4], a.domain[keep4], c)
    out["S6"] = s23.PairEngine(a.ranks, rows, a.cls, base * 3 + a.tercile, a.domain, c)
    out["S7"] = s23.PairEngine(a.ranks, rows, a.cls, a.domain, a.domain, c)
    out["S10"] = s23.PairEngine(a.ranks, rows, a.cls_complete, base, a.domain, c)
    for j, kind in enumerate(KINDS):
        m = a.kind == j
        if m.any() and kind != "computed":         # computed: S9's cluster bootstrap (T13 S3)
            out[f"S3 {kind}"] = s23.PairEngine(a.ranks, rows[m], a.cls[m], base[m], a.domain[m], c)
    return out


class ClusterAUROC:
    """S9: pair-weighted AUROCs under a cluster bootstrap (L7). A replicate draws, within
    each domain, as many clusters as the domain holds, with replacement: a template for
    computed items (one to three items), the item itself otherwise. An answer counts as often
    as its cluster was drawn, on both sides of every pair, and pairs form within domain x
    fold. At unit weights it is step 23's pair-weighted AUROC (LOCK 4)."""

    def __init__(self, ranks, cls, stratum, group, cluster, n_classes: int):
        self.ranks = np.atleast_2d(np.asarray(ranks, dtype=np.int64))
        self.n_det = self.ranks.shape[0]
        self.cls = np.asarray(cls, dtype=np.int64)
        _s, self.s = np.unique(np.asarray(stratum), return_inverse=True)
        self.n_str = _s.size
        _g, self.g = np.unique(np.asarray(group), return_inverse=True)
        self.n_groups = _g.size
        _c, self.cl = np.unique(np.asarray(cluster), return_inverse=True)
        self.n_cl = _c.size
        cl_group = np.full(self.n_cl, -1, dtype=np.int64)
        cl_group[self.cl] = self.g
        for i in range(self.cls.size):
            if cl_group[self.cl[i]] != self.g[i]:
                raise ValueError("a cluster lies in more than one group")
        self.group_clusters = [np.flatnonzero(cl_group == gi) for gi in range(self.n_groups)]
        self.n_classes = int(n_classes)
        self.neg = np.flatnonzero(self.cls == 0)
        self.pos = np.flatnonzero(self.cls > 0)
        self.cg = self.cls[self.pos] * self.n_groups + self.g[self.pos]
        big = int(self.ranks.max(initial=0)) + 2
        self.order, self.left, self.right = [], [], []
        for k in range(self.n_det):
            keys = self.s[self.neg] * big + self.ranks[k][self.neg]
            o = np.argsort(keys, kind="stable")
            probe = self.s[self.pos] * big + self.ranks[k][self.pos]
            self.order.append(o)
            self.left.append(np.searchsorted(keys[o], probe, side="left"))
            self.right.append(np.searchsorted(keys[o], probe, side="right"))

    def sums(self, w: np.ndarray):
        """(num (n_det, C, G), den (C, G)) for row weights w."""
        size = self.n_classes * self.n_groups
        wn, wp, sp = w[self.neg], w[self.pos], self.s[self.pos]
        str_w = np.bincount(self.s[self.neg], weights=wn, minlength=self.n_str)
        before = np.concatenate([[0.0], np.cumsum(str_w)[:-1]])
        num = np.zeros((self.n_det, size))
        for k in range(self.n_det):
            cw = np.concatenate([[0.0], np.cumsum(wn[self.order[k]])])
            twice_u = cw[self.left[k]] + cw[self.right[k]] - 2.0 * before[sp]
            num[k] = np.bincount(self.cg, weights=wp * twice_u, minlength=size)
        den = np.bincount(self.cg, weights=wp * str_w[sp], minlength=size)
        return (num.reshape(self.n_det, self.n_classes, self.n_groups),
                den.reshape(self.n_classes, self.n_groups))

    def run(self, seed: int, n_boot: int):
        num0, den0 = self.sums(np.ones(self.cls.size))
        rng = np.random.default_rng(seed)
        nums = np.empty((n_boot,) + num0.shape)
        dens = np.empty((n_boot,) + den0.shape)
        for b in range(n_boot):
            mult = np.zeros(self.n_cl)
            for cl in self.group_clusters:
                np.add.at(mult, cl[rng.integers(0, cl.size, cl.size)], 1.0)
            nums[b], dens[b] = self.sums(mult[self.cl])
        return (num0, den0), (nums, dens)


def weighted_pooled(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """AUROC per (detector, set) from (num, den); set 0 = every positive class, as step 23's
    SETS. Works on one draw (num (D, C, G), den (C, G)) or on stacks of replicates."""
    u = np.concatenate([num[..., 1:, :].sum(axis=-2, keepdims=True), num[..., 1:, :]], axis=-2)
    d = np.concatenate([den[..., 1:, :].sum(axis=-2, keepdims=True), den[..., 1:, :]], axis=-2)
    big_u, big_d = u.sum(axis=-1), d.sum(axis=-1)[..., None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(big_d > 0, big_u / (2.0 * big_d), np.nan)


def s9_engine(a: Arm, mask: Optional[np.ndarray] = None) -> ClusterAUROC:
    m = np.ones(len(a.keys), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    return ClusterAUROC(a.ranks[:, m], a.cls[m], (a.domain * K_FOLDS + a.fold)[m], a.domain[m],
                        a.cluster[m], len(CLASS))


def cluster_pair(eng: ClusterAUROC, design: "Design") -> dict:
    (num0, den0), (nums, dens) = eng.run(design.seed, design.n_boot)
    return dict(engine=eng, pooled=(weighted_pooled(num0, den0), weighted_pooled(nums, dens)))


# ===========================================================================
# S8t - the hand-label check (23h's DesignAUROC on the pooled labels)
# ===========================================================================
def s8t_engine(a: Arm, rows: List[dict], reweight: bool = False):
    """23h's DesignAUROC: the labelled answers as positives (L 1, I 2, C 3; X 0), every
    correct answer as a negative, pairs within domain x fold, the nine design strata. With
    `reweight`, a stratum that lost items is weighted N / (the items it keeps), as 23g-2 did."""
    base = a.domain * K_FOLDS + a.fold
    neg = np.flatnonzero(a.cls == 0)
    idx = np.asarray([a.index[(r["dataset"], r["qid"])] for r in rows], dtype=np.int64)
    kept = Counter(r["stratum"] for r in rows)
    weight = np.asarray([(r["N"] / kept[r["stratum"]]) if reweight else r["weight"] for r in rows])
    sizes = {r["stratum"]: int(r["N"]) for r in rows}
    groups = {int(s): int(s) // K_FOLDS for s in np.unique(base)}
    return s23h.DesignAUROC(a.ranks[:, neg], base[neg], a.ranks[:, idx], base[idx],
                            [HAND_CLASS[r["label"]] for r in rows], weight,
                            [r["stratum"] for r in rows], sizes, groups, n_classes=4)


def s8t_run(a: Arm, rows: List[dict], design: Design, reweight: bool = False) -> dict:
    eng = s8t_engine(a, rows, reweight)
    (num0, den0), (nums, dens) = eng.run(seed=design.seed, n_boot=design.n_boot)
    point, reps = s23h.design_pooled(num0, den0), s23h.design_pooled(nums, dens)
    out = OrderedDict()
    out["n"] = OrderedDict((lab, sum(1 for r in rows if r["label"] == lab)) for lab in ("L", "I", "C", "X"))
    for k, det in enumerate(ALL_DET):
        cell = OrderedDict()
        for name, c in (("L", 1), ("I", 2), ("C", 3)):
            lo, hi, und = s23h.interval(reps[:, k, c])
            cell[name] = OrderedDict([("auroc", float(point[k, c])), ("ci95", [lo, hi]),
                                      ("undefined_replicates", und)])
        for name, (x, y) in (("dCL", (3, 1)), ("dIL", (2, 1))):
            est = float(point[k, x] - point[k, y])
            lo, hi, und = s23h.interval(reps[:, k, x] - reps[:, k, y])
            cell[name] = OrderedDict([("estimate", est), ("ci95", [lo, hi]),
                                      ("undefined_replicates", und)])
        cell["dCL"]["reading"] = s23h.dcl_reading(cell["dCL"]["estimate"], cell["dCL"]["ci95"][0])
        cell["dCL"]["sign"] = s23h.sign_reading(cell["dCL"]["estimate"])
        cell["dIL"]["reading"] = s23h.sign_reading(cell["dIL"]["estimate"])
        hl = cell["L"]
        cell["L"]["H2"] = (s23.h2_reading(hl["auroc"], hl["ci95"][1])
                           if math.isfinite(hl["auroc"]) and math.isfinite(hl["ci95"][1]) else "n/a")
        out[det] = cell
    return out


def s8t_all(a: Arm, rows: List[dict], seen: set, design: Design) -> "OrderedDict":
    unseen = [r for r in rows if not (r["frame"] == "pilot" and (a.arm, r["qid"]) in seen)]
    out = OrderedDict()
    out["pooled"] = s8t_run(a, rows, design)
    out["without the answers also on T6c's sheet"] = s8t_run(a, unseen, design, reweight=True)
    out["pilot (T6d) alone"] = s8t_run(a, [r for r in rows if r["frame"] == "pilot"], design)
    out["non-pilot (T11-3) alone"] = s8t_run(a, [r for r in rows if r["frame"] == "non-pilot"], design)
    return out


def labelled_precision(rows: List[dict]) -> float:
    """T11b.D5's quantity: the design-weighted share of the rule's locked_in answers that the
    annotator read as L (for locked_in, I and X count as false positives)."""
    den = sum(r["weight"] for r in rows if r["mode"] == "locked_in")
    num = sum(r["weight"] for r in rows if r["mode"] == "locked_in" and r["label"] == "L")
    return num / den if den else float("nan")


def branch(inp: Inputs, labels: Dict[str, List[dict]], design: Design) -> Tuple[Dict[str, str], List[str]]:
    """LOCK 3, part 2: T11-3's pooled locked_in precision recomputed from its labels file
    equals its results file's, and the branch it printed follows from it (T11b.D5)."""
    out, lines = {}, []
    for arm in ARMS:
        res = ((inp.results.get("arms") or {}).get(arm) or {})
        want = (((res.get("pooled") or {}).get("precision") or {}).get("locked_in") or {}).get("point")
        got = labelled_precision(labels[arm])
        code = (res.get("t11b_d5") or {}).get("outcome")
        thr = design.threshold[arm]
        # T11b writes its results through T6d's _json_ready, which rounds every float to six
        # decimals (t6d.r6); the recomputed value must give exactly that number (amendment
        # T14-A1, 2026-11-26). The branch below is decided on the unrounded value, as T11b's.
        if want is None or not math.isfinite(got) or t6d.r6(got) != float(want):
            raise Stop(f"{arm}: T11-3's pooled locked_in precision, recomputed from its labels "
                       f"file, is not its results file's")
        if code != ("a" if got >= thr else "b"):
            raise Stop(f"{arm}: T11-3's printed branch does not follow from its precision")
        out[arm] = code
        lines.append(f"{ARM_NAME[arm]}: pooled locked_in precision {got:.3f} (= T11-3's), "
                     f"threshold {thr:.3f} -> branch ({code})")
    return out, lines


# ===========================================================================
# Fact QA - step 23 recomputed (LOCK 3, part 1; T13.D8)
# ===========================================================================
def default_fact_ctx():
    return s23h.Ctx(root=REPO)


def fact_code_check(ctx) -> str:
    """23h's LOCK 1 (a) and (b): step 23's frozen inputs and its certified code."""
    manifest = freeze.load_manifest(ctx.manifest or freeze.MANIFEST_PATH)
    problems = freeze.verify_files(manifest["outputs"], ctx.root, s23h.FROZEN)
    if problems:
        raise Stop("step 23's inputs differ from the step-23c freeze: "
                   + "; ".join(f"{n}: {w}" for n, w in problems))
    report = freeze.diff_code(manifest, src_dir=ctx.p("src"), scripts_dir=ctx.p("scripts"),
                              root=ctx.root, modules=[s23h.MODULE_EVALUATE])
    ev_status = report["modules"].get(s23h.MODULE_EVALUATE, {}).get("status", "not in the record")
    s23_status = report["scripts"].get(s23h.SCRIPT_23, "not in the record")
    if ev_status not in ("unchanged", "text only") or s23_status != "unchanged":
        raise Stop(f"step 23's engine is not the certified one ({s23h.SCRIPT_23}: {s23_status}; "
                   f"{s23h.MODULE_EVALUATE}: {ev_status})")
    return f"{s23h.SCRIPT_23} unchanged; {s23h.MODULE_EVALUATE} {ev_status}"


def fact_recompute(design: Design) -> Tuple[dict, List[str]]:
    """Step 23's table (6 sets x 5 detectors x 2 models) and H1-H3 recomputed through step
    23's own code from its frozen inputs; every value must equal its certified JSON, as 23h's
    LOCK 2 required. Returns the L and dCL values with their bootstrap SDs, for D8."""
    ctx = design.fact_ctx() if design.fact_ctx else default_fact_ctx()
    lines = []
    ok, rows, joined, load_lines = s23h.load_rows(ctx, s23)
    if not ok:
        raise Stop("step 23's rows: " + "; ".join(load_lines))
    cert = json.loads(ctx.p(s23h.IN_STEP23).read_text(encoding="utf-8"))
    out, n_tab, n_ok = {}, 0, 0
    h = {}
    for arm in ARMS:
        b = s23.build_arm(arm, rows, joined)
        res = s23.evaluate(s23.arm_engines(b)["primary"])
        pooled = res["pooled"]
        npos, nneg = res["engine"].set_counts()
        for si, name in enumerate(s23.SETS):
            v = s23.value(pooled, si)
            for k, d in enumerate(s23.DETECTORS):
                want = cert.get("table", {}).get(arm, {}).get(d, {}).get(name, {})
                n_tab += 1
                n_ok += (s23h._exact(float(v["est"][k]), want.get("auroc", "absent"))
                         and s23h._close([float(v["lo"][k]), float(v["hi"][k])], want.get("ci95"))
                         and want.get("n_pos") == int(npos[si].sum())
                         and want.get("n_neg") == int(nneg.sum()))
        dil, dcl = s23.contrast(pooled, S_I, S_L), s23.contrast(pooled, S_C, S_L)
        vl = s23.value(pooled, S_L)
        l_sd = pooled[1][:, :, S_L].std(axis=0, ddof=1)
        out[arm] = OrderedDict()
        for k, d in enumerate(s23.DETECTORS):
            h[(d, arm)] = dict(
                dIL=float(dil["est"][k]), dIL_ci95=[float(dil["lo"][k]), float(dil["hi"][k])],
                dIL_p=s23.two_sided_p(dil["est"][k], dil["sd"][k]),
                dCL=float(dcl["est"][k]), dCL_ci95=[float(dcl["lo"][k]), float(dcl["hi"][k])],
                dCL_p=s23.two_sided_p(dcl["est"][k], dcl["sd"][k]),
                L=float(vl["est"][k]), L_ci95=[float(vl["lo"][k]), float(vl["hi"][k])])
            out[arm][d] = OrderedDict([
                ("L", float(vl["est"][k])), ("L_ci95", [float(vl["lo"][k]), float(vl["hi"][k])]),
                ("L_sd", float(l_sd[k])), ("dCL", float(dcl["est"][k])),
                ("dCL_ci95", [float(dcl["lo"][k]), float(dcl["hi"][k])]),
                ("dCL_sd", float(dcl["sd"][k]))])
    cells = [(d, a) for a in ARMS for d in s23.DETECTORS]
    for tag in ("dIL", "dCL"):
        for c, p in zip(cells, s23.holm([h[c][f"{tag}_p"] for c in cells])):
            h[c][f"{tag}_holm"] = float(p)
    for c in cells:
        h[c]["H1"] = s23.h1_reading(h[c]["dIL"], h[c]["dIL_holm"])
        h[c]["H2"] = s23.h2_reading(h[c]["L"], h[c]["L_ci95"][1])
        h[c]["H3"] = s23.h3_reading(h[c]["dCL"], h[c]["dCL_holm"])
        out[c[1]][c[0]].update(H2=h[c]["H2"], H3=h[c]["H3"])
    hyp = cert.get("hypotheses", {})
    n_h = sum(all(s23h._field_ok(f, v, hyp.get(f"{d}|{a}", {}).get(f, "absent"))
                  for f, v in h[(d, a)].items()) for d, a in cells)
    if n_ok != n_tab or n_h != len(cells):
        raise Stop(f"step 23 recomputed: the table {n_ok} / {n_tab} cells and H1-H3 {n_h} / "
                   f"{len(cells)} as certified")
    lines.append(f"step 23 recomputed through its own code: the table {n_ok} / {n_tab} cells and "
                 f"H1-H3 {n_h} / {len(cells)} exactly as certified")
    return out, lines


def _num(v) -> float:
    return float("nan") if v is None else float(v)


def fact_s8a(design: Design) -> Tuple[Dict[Tuple[str, str], "OrderedDict"], str]:
    """23h's S8a cells on fact QA (Ankur's 23g labels, one annotator), from 23h's certified
    JSON (T13 section 6; the 23h-1 record pins its sha256 prefix)."""
    ctx = design.fact_ctx() if design.fact_ctx else default_fact_ctx()
    path = ctx.p(s23h.OUT_JSON)
    data = pinned_bytes(path, None, "23h", "23h-1 wrote it beside step 23's tables")
    sha = sha256_bytes(data)
    if not sha.startswith(design.fact_s8a_prefix):
        raise Stop(f"{path.name} has sha256 {sha[:16]}..., not 23h's certified "
                   f"{design.fact_s8a_prefix}...")
    out = {}
    try:
        doc = json.loads(data.decode("utf-8"))
        for a in ARMS:
            for d in DETECTORS:
                c = doc["s8a"][a]["cells"][d]
                out[(d, a)] = OrderedDict([
                    ("L", _num(c["L"]["est"])), ("L_ci95", [_num(c["L"]["lo"]), _num(c["L"]["hi"])]),
                    ("dCL", _num(c["dCL"]["est"])),
                    ("dCL_ci95", [_num(c["dCL"]["lo"]), _num(c["dCL"]["hi"])]),
                    ("dCL_reading", str(c["dCL"]["reading"])), ("H2", str(c["H2"]))])
    except (KeyError, TypeError, ValueError, AttributeError):
        raise Stop(f"{path.name} does not hold 23h's S8a cells")
    return out, sha


# ===========================================================================
# LOCK 4 - the statistics (runs first; reads no input)
# ===========================================================================
def _maxdiff(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    ok = ~np.isnan(a)
    return float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0


def _pair_pooled(ranks, cls, stratum, group, rows) -> np.ndarray:
    """Step 23's engine on the given rows (a row may repeat), every row drawn once."""
    eng = s23.PairEngine(ranks, rows, cls[rows], stratum[rows], group[rows], len(CLASS))
    u2 = eng({k: np.arange(v.size) for k, v in eng.cells.items()})
    return eng.auroc_pooled(u2.reshape(eng.n_det, eng.n_classes, eng.n_groups))


def engine_checks(seed: int = 14, problems: int = 60) -> List[Tuple[str, bool]]:
    """T14's own statistics against step 23's engine, on random tie-heavy problems."""
    rng = np.random.default_rng(seed)
    unit = dup = 0.0
    for _ in range(problems):
        n = int(rng.integers(30, 160))
        scores = rng.integers(0, 7, size=(int(rng.integers(1, 4)), n)).astype(float)
        ranks = np.vstack([s23.dense_ranks(x) for x in scores])
        cls = rng.integers(0, len(CLASS), n)
        group = rng.integers(0, 3, n)
        stratum = group * 5 + rng.integers(0, 3, n)
        cluster = group * 1000 + rng.integers(0, max(2, n // 3), n)
        ce = ClusterAUROC(ranks, cls, stratum, group, cluster, len(CLASS))
        unit = max(unit, _maxdiff(_pair_pooled(ranks, cls, stratum, group, np.arange(n)),
                                  weighted_pooled(*ce.sums(np.ones(n)))))
        w = rng.integers(0, 3, n)
        rep = np.repeat(np.arange(n), w)
        if rep.size:
            dup = max(dup, _maxdiff(_pair_pooled(ranks, cls, stratum, group, rep),
                                    weighted_pooled(*ce.sums(w.astype(float)))))
    n = 240
    scores = rng.integers(0, 6, size=(2, n)).astype(float)
    eng = s23.PairEngine(np.vstack([s23.dense_ranks(x) for x in scores]), np.arange(n),
                         rng.integers(0, 4, n), rng.integers(0, 5, n), np.zeros(n, dtype=int), 6)
    mine, theirs = evaluate(eng, N_BOOT, SEED), s23.evaluate(eng)
    same = (N_BOOT == s23.N_BOOT and SEED == s23.SEED and all(
        np.array_equal(mine[k][j], theirs[k][j], equal_nan=True)
        for k in ("pooled", "groups", "mean") for j in (0, 1)))
    return [(f"S9's engine at unit weights = step 23's pair engine ({problems} problems)", unit < 1e-12),
            ("S9's engine at integer weights = step 23's engine on the rows repeated", dup < 1e-12),
            (f"evaluate() at {N_BOOT:,} resamples, seed {SEED} = step 23's evaluate()", same)]


def lock4(design: Design) -> Tuple[bool, "OrderedDict"]:
    rule()
    say("  LOCK 4 - the statistics (runs first; reads no input)")
    rule()
    checks: List[Tuple[str, bool]] = []
    try:
        checks += [("23h: " + n, bool(g)) for n, g in s23h.known_answers(s23)]
    except Exception as exc:                        # a statistic that no longer runs
        checks.append((f"23h's known answers could not run ({type(exc).__name__})", False))
    try:
        checks += engine_checks()
    except Exception as exc:
        checks.append((f"T14's engine checks could not run ({type(exc).__name__})", False))
    for name, good in checks:
        if not good:
            say(f"    FAIL  {name}")
    n_ok = sum(g for _n, g in checks)
    say("    23h's known answers (the weighted AUROC, its bootstrap, the readings) and T14's")
    say(f"    engines: {n_ok} / {len(checks)}")
    say("    step 23's LOCK 4 (its engine, Holm, the p-value, terciles, coverage):")
    saved = s23.say
    s23.say = say
    try:
        ok23, det = (design.lock4_s23 or s23.lock4)(design.sims)
    except Exception as exc:
        ok23, det = False, {"error": type(exc).__name__}
    finally:
        s23.say = saved
    ok = bool(checks) and n_ok == len(checks) and bool(ok23)
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, OrderedDict([("known_answers", f"{n_ok}/{len(checks)}"), ("step23_lock4", clean(det))])


# ===========================================================================
# The analysis (T13 sections 4-8)
# ===========================================================================
def arm_analysis(a: Arm, design: Design) -> "OrderedDict":
    """Every engine of one model, each on the design's seed (T13.D4): the primary, S3, S4, S6,
    S7 and S10 (step 23's engine); S9 and S3's computed rows (the template clusters)."""
    out = OrderedDict()
    for name, eng in arm_engines(a).items():
        out[name] = evaluate(eng, design.n_boot, design.seed)
    out["S9"] = cluster_pair(s9_engine(a), design)
    comp = a.kind == KINDS.index("computed")
    if comp.any():
        out["S3 computed"] = cluster_pair(s9_engine(a, comp), design)
        plain = s23.PairEngine(a.ranks, np.flatnonzero(comp), a.cls[comp],
                               (a.domain * K_FOLDS + a.fold)[comp], a.domain[comp], len(CLASS))
        u2 = plain({k: np.arange(v.size) for k, v in plain.cells.items()})
        want_c = plain.auroc_pooled(u2.reshape(plain.n_det, plain.n_classes, plain.n_groups))
    else:
        want_c = None
    # the cluster engines' point values are the pair engine's (unit weights): checked here too
    if _maxdiff(out["S9"]["pooled"][0], out["primary"]["pooled"][0]) > 1e-12 or (
            want_c is not None and _maxdiff(out["S3 computed"]["pooled"][0], want_c) > 1e-12):
        raise Stop(f"{a.arm}: S9's point values are not the primary's")
    return out


def size_reading(delta: float, p_holm: float) -> str:
    """H3t's readings (T13 section 4): supported with dCL >= 10 points or below, as 23a's H1."""
    if math.isfinite(delta) and delta > 0 and p_holm < ALPHA:
        return "supported, >= 10 pts" if delta >= SIZE else "supported, < 10 pts"
    return "not supported"


def hypotheses(res: Dict[str, dict], codes: Dict[str, str]) -> "OrderedDict":
    """H3t (Holm over the 10 cells, in either branch), H2t and H1t, with step 23's contrast,
    value, p-value and Holm."""
    cells = [(d, a) for a in ARMS for d in DETECTORS]
    h = OrderedDict()
    for a in ARMS:
        pooled = res[a]["primary"]["pooled"]
        dcl, dil = s23.contrast(pooled, S_C, S_L), s23.contrast(pooled, S_I, S_L)
        vl = s23.value(pooled, S_L)
        l_sd = pooled[1][:, :, S_L].std(axis=0, ddof=1)
        for d in DETECTORS:
            k = ALL_DET.index(d)
            h[(d, a)] = OrderedDict([
                ("dCL", float(dcl["est"][k])), ("dCL_ci95", [float(dcl["lo"][k]), float(dcl["hi"][k])]),
                ("dCL_sd", float(dcl["sd"][k])), ("dCL_p", s23.two_sided_p(dcl["est"][k], dcl["sd"][k])),
                ("L", float(vl["est"][k])), ("L_ci95", [float(vl["lo"][k]), float(vl["hi"][k])]),
                ("L_sd", float(l_sd[k])),
                ("dIL", float(dil["est"][k])), ("dIL_ci95", [float(dil["lo"][k]), float(dil["hi"][k])])])
    for c, p in zip(cells, s23.holm([h[c]["dCL_p"] for c in cells])):
        h[c]["dCL_holm"] = float(p)
    for d, a in cells:
        x = h[(d, a)]
        x["H3t"] = size_reading(x["dCL"], x["dCL_holm"])
        x["H2t"] = s23.h2_reading(x["L"], x["L_ci95"][1])
        x["H1t"] = s23h.sign_reading(x["dIL"])
        x["branch"] = codes[a]
        x["status"] = ("confirmatory" if codes[a] == "a" else
                       "descriptive: T11b.D5 branch (b), the hand labels are this model's primary")
    return h


def contrast_row(pair, k: int, x: int = S_C, y: int = S_L) -> "OrderedDict":
    point, reps = pair
    lo, hi, und = s23h.interval(reps[:, k, x] - reps[:, k, y])
    return OrderedDict([("dCL", float(point[k, x] - point[k, y])), ("ci95", [lo, hi]),
                        ("undefined_replicates", und)])


def robustness(res: Dict[str, dict], h: "OrderedDict") -> "OrderedDict":
    """T13 section 7: robust = dCL > 0 with its lower bound > 0 in S2, S4, S6, S7 and S9, for an
    H3t-supported cell; S1, S3 and S10 by sign; every flip is listed beside the cell."""
    out = OrderedDict()
    for (d, a), x in h.items():
        k = ALL_DET.index(d)
        r = res[a]
        rows = OrderedDict()
        rows["S2"] = contrast_row(r["primary"]["mean"], k)
        for name in ("S4", "S6", "S7", "S9"):
            rows[name] = contrast_row(r[name]["pooled"], k)
        point = r["primary"]["groups"][0]
        for gi, g in enumerate(r["primary"]["engine"].group_ids):
            rows[f"S1 {DOMAINS[int(g)]}"] = OrderedDict(
                [("dCL", float(point[k, S_C, gi] - point[k, S_L, gi]))])
        for kind in KINDS:
            if f"S3 {kind}" in r:
                rows[f"S3 {kind}"] = contrast_row(r[f"S3 {kind}"]["pooled"], k)
        rows["S10"] = contrast_row(r["S10"]["pooled"], k)
        positive = x["dCL"] > 0
        flips = [s for s, v in rows.items() if math.isfinite(v["dCL"]) and (v["dCL"] > 0) != positive]
        undefined = [s for s, v in rows.items() if not math.isfinite(v["dCL"])]
        held = all(math.isfinite(rows[s]["dCL"]) and rows[s]["dCL"] > 0 and math.isfinite(rows[s]["ci95"][0])
                   and rows[s]["ci95"][0] > 0 for s in ROBUST_WITH_INTERVAL)
        verdict = ("robust" if held else "not robust") if x["H3t"].startswith("supported") else "not judged"
        out[f"{d}|{a}"] = OrderedDict([("rows", rows), ("verdict", verdict), ("flips", flips),
                                       ("undefined", undefined)])
    return out


def transfer_rows(res: Dict[str, dict]) -> "OrderedDict":
    """T13.D7: dtrain = AUROC(cross-fitted on techqa) - AUROC(fact-trained), paired replicates."""
    out = OrderedDict()
    for a in ARMS:
        point, reps = res[a]["primary"]["pooled"]
        for method, fact in (("TraceDet", FACT_ROWS[0]), ("DynHD", FACT_ROWS[1])):
            i, j = ALL_DET.index(method), ALL_DET.index(fact)
            for s, name in ((0, "all wrong"), (S_L, "locked_in")):
                lo, hi = s23.ci(reps[:, i, s] - reps[:, j, s])
                out[f"{method}|{a}|{name}"] = OrderedDict([
                    ("techqa", float(point[i, s])), ("fact_trained", float(point[j, s])),
                    ("dtrain", float(point[i, s] - point[j, s])), ("ci95", [float(lo), float(hi)])])
    return out


def domain_deltas(h: "OrderedDict", fact: dict) -> "OrderedDict":
    """T13.D8: techqa - fact QA for AUROC(L) and dCL. The question sets are independent, so
    the two bootstrap variances add: estimate +- 1.96 x sqrt(sd_techqa^2 + sd_fact^2)."""
    z = 1.959963984540054
    out = OrderedDict()
    for (d, a), x in h.items():
        f = fact[a][d]
        cell = OrderedDict()
        for q, sd_t, f_sd in (("L", x["L_sd"], f["L_sd"]), ("dCL", x["dCL_sd"], f["dCL_sd"])):
            est, sd = x[q] - f[q], math.sqrt(sd_t ** 2 + f_sd ** 2)
            cell[q] = OrderedDict([("techqa", x[q]), ("fact_qa", f[q]), ("fact_ci95", f[f"{q}_ci95"]),
                                   ("fact_sd", f_sd), ("delta", est), ("sd", sd),
                                   ("ci95", [est - z * sd, est + z * sd])])
        cell["fact_H3"], cell["fact_H2"] = f["H3"], f["H2"]
        out[f"{d}|{a}"] = cell
    return out


def circularity(a: Arm) -> "OrderedDict":
    """23a's check on techqa's wrong answers: Spearman's rho with stable_top3 and cands_top3."""
    wrong = a.cls > 0
    out = OrderedDict()
    for k, det in enumerate(ALL_DET):
        rho = OrderedDict()
        for name, m in (("rho_stable", a.stable), ("rho_cands", a.cands)):
            ok = wrong & np.isfinite(m)
            rho[name] = float(ev.spearman(a.scores[k][ok], m[ok])) if ok.sum() > 2 else float("nan")
        rho["definitional"] = any(math.isfinite(v) and abs(v) > DEFINITIONAL_RHO
                                  for v in (rho["rho_stable"], rho["rho_cands"]))
        out[det] = rho
    return out


def also_reported(res: Dict[str, dict]) -> "OrderedDict":
    """T13.D11: every detector's AUROC on every set (overall, the five modes), with counts."""
    out = OrderedDict()
    for a in ARMS:
        pooled = res[a]["primary"]["pooled"]
        npos, nneg = res[a]["primary"]["engine"].set_counts()
        for k, det in enumerate(ALL_DET):
            for s, name in enumerate(SETS):
                v = s23.value(pooled, s)
                out[f"{det}|{a}|{name}"] = OrderedDict([
                    ("auroc", float(v["est"][k])), ("ci95", [float(v["lo"][k]), float(v["hi"][k])]),
                    ("n_pos", int(npos[s].sum())), ("n_neg", int(nneg.sum()))])
    return out


def late_regret(res: Dict[str, dict]) -> "OrderedDict":
    """T13.D11: late regret on locked_in, as H5's question, untested: its AUROC and its paired
    difference from the five detectors' best on locked_in (by point estimate, on techqa)."""
    out = OrderedDict()
    for a in ARMS:
        point, reps = res[a]["primary"]["pooled"]
        key = [point[ALL_DET.index(d), S_L] for d in DETECTORS]
        best = DETECTORS[int(np.argmax([v if math.isfinite(v) else -np.inf for v in key]))]
        b = ALL_DET.index(best)
        for lr in LATE:
            j = ALL_DET.index(lr)
            lo, hi = s23.ci(reps[:, j, S_L] - reps[:, b, S_L])
            out[f"{lr}|{a}"] = OrderedDict([
                ("auroc_L", float(point[j, S_L])), ("best", best), ("best_auroc_L", float(point[b, S_L])),
                ("delta", float(point[j, S_L] - point[b, S_L])), ("ci95", [float(lo), float(hi)])])
    return out


def cell_counts(a: Arm) -> "OrderedDict":
    """Every class's size (T13.D11: sizes as counts), primary and S10; no share is formed."""
    return OrderedDict([
        ("correct", int((a.cls == 0).sum())),
        ("primary", OrderedDict((m, int((a.cls == CLASS[m]).sum())) for m in MODES)),
        ("S10", OrderedDict((m, int((a.cls_complete == CLASS[m]).sum())) for m in MODES)),
        ("S4_dropped", int(((a.cls > 0) & a.lenient).sum()))])


def wording(h: "OrderedDict", s8: Dict[str, dict], circ: Dict[str, dict], deltas: "OrderedDict",
            s8a: Dict[Tuple[str, str], dict]) -> "OrderedDict":
    """T13 section 8, rule by rule, per cell. Under T11b.D5's branch (b), rules 1-4 read S8t
    (rule 6): S8t's dCL reading stands in for H3t's verdict ("confirmed on hand labels" for
    "supported"), its H2 reading on hand L for H2t's, and 23h's S8a for step 23's."""
    out = OrderedDict()
    for (d, a), x in h.items():
        hand = s8[a]["pooled"][d]
        dcl_h, read_h, h2_h = hand["dCL"]["estimate"], hand["dCL"]["reading"], hand["L"]["H2"]
        fa, dd = s8a[(d, a)], deltas[f"{d}|{a}"]
        w = OrderedDict([("branch", x["branch"])])
        if circ[a][d]["definitional"]:
            w["claim"] = "definitional (|rho| > 0.80): claimed for nothing"
            w["at_chance"] = w["as_on_fact_qa"] = "-"
        elif x["branch"] == "a":
            supported = x["H3t"].startswith("supported")
            if supported and math.isfinite(dcl_h) and dcl_h > 0:
                w["claim"] = ("rule 1: locked-in errors are harder to detect than inconsistent "
                              "errors" + (", confirmed on hand labels" if read_h == "confirmed on hand labels"
                                          else " (hand labels: direction only)"))
            elif supported:
                w["claim"] = ("rule 2: on the rule's labels only (L15: the rule's inconsistent class "
                              "does not transfer; S8t's dCL " + (read_h if math.isfinite(dcl_h) else "n/a") + ")")
            else:
                w["claim"] = "no claim (H3t not supported)"
            w["at_chance"] = (f"rule 3: at chance on the rule's labels; S8t on hand L: {h2_h}"
                              if x["H2t"].startswith("near chance") else "-")
            same = (supported == dd["fact_H3"].startswith("supported") and x["H2t"] == dd["fact_H2"]
                    and math.isfinite(dcl_h) and math.isfinite(fa["dCL"]) and (dcl_h > 0) == (fa["dCL"] > 0))
            w["as_on_fact_qa"] = "rule 4: yes" if same else "rule 4: no"
        else:
            if read_h == "confirmed on hand labels":
                w["claim"] = ("rule 6 (1): locked-in errors are harder to detect than inconsistent "
                              "errors, confirmed on hand labels (S8t, one annotator)")
            else:
                w["claim"] = f"rule 6: no claim (S8t's dCL: {read_h})"
            w["at_chance"] = (f"rule 6 (3): at chance on hand labels (S8t); the rule's labels, "
                              f"descriptive: {x['H2t']}" if h2_h.startswith("near chance") else "-")
            same = read_h == fa["dCL_reading"] and h2_h == fa["H2"]
            w["as_on_fact_qa"] = "rule 6 (4): yes" if same else "rule 6 (4): no"
        out[f"{d}|{a}"] = w
    return out


def analyse(inp: Inputs, arms: Dict[str, Arm], labels: Dict[str, List[dict]], codes: Dict[str, str],
            fact: dict, s8a: dict, design: Design) -> "OrderedDict":
    res = {a: arm_analysis(arms[a], design) for a in ARMS}
    h = hypotheses(res, codes)
    s8 = {a: s8t_all(arms[a], labels[a], inp.t6c_sheet, design) for a in ARMS}
    circ = {a: circularity(arms[a]) for a in ARMS}
    deltas = domain_deltas(h, fact)
    doc = OrderedDict([
        ("format", FORMAT), ("step", STEP), ("prereg", PREREG),
        ("design", OrderedDict([
            ("rows", "T12's frame: every v1.0 answer with a content token"),
            ("labels", "T11's rule (T11-2); hand labels T6d + T11-3 for S8t"),
            ("detectors", list(DETECTORS)), ("fact_trained", list(FACT_ROWS)), ("late", list(LATE)),
            ("strata", "domain x T12 fold"), ("aggregation", "pair-weighted, pooled over strata"),
            ("hand_labels", OrderedDict(design.frame_n)),
            ("n_boot", design.n_boot), ("seed", design.seed), ("alpha", ALPHA),
            ("holm", "H3t: the 10 cells (5 detectors x 2 models), in either T11b.D5 branch"),
            ("robust_with_interval", list(ROBUST_WITH_INTERVAL)), ("sign_only", list(SIGN_ONLY)),
            ("delta_dom", "estimate +- 1.96 x sqrt(sd_techqa^2 + sd_fact^2)"),
            ("undefined_late_regret", "scored 0 (23h's P2)")])),
        ("inputs", inp.shas), ("branch", codes),
        ("cells", OrderedDict((a, cell_counts(arms[a])) for a in ARMS)),
        ("hypotheses", OrderedDict((f"{d}|{a}", x) for (d, a), x in h.items())),
        ("robustness", robustness(res, h)), ("s8t", s8),
        ("s8a_fact", OrderedDict((f"{d}|{a}", v) for (d, a), v in s8a.items())),
        ("domain_deltas", deltas), ("transfer", transfer_rows(res)),
        ("table", also_reported(res)), ("late_regret", late_regret(res)),
        ("circularity", circ), ("wording", wording(h, s8, circ, deltas, s8a))])
    return doc


# ===========================================================================
# The report (A6: AUROCs, counts and digests; no question, gold, answer, qid or note)
# ===========================================================================
PREFIX = {"physics": "phy", "chemistry": "chem", "biology": "bio", "engineering": "eng",
          "cs": "cs", "programming": "prog", "maths": "math"}      # the qid prefixes (techqa.QID_RE)


def pts(x) -> str:
    return "  n/a" if x is None or not math.isfinite(x) else f"{100 * x:5.1f}"


def dpts(x) -> str:
    return "   n/a" if x is None or not math.isfinite(x) else f"{100 * x:+6.1f}"


def ivs(ci, signed: bool = False) -> str:
    f = dpts if signed else pts
    return f"[{f(ci[0]).strip()}, {f(ci[1]).strip()}]"


def section(title: str, char: str = "-") -> None:
    rule(char)
    say("  " + title)
    rule(char)


def report_results(doc: dict) -> None:
    hyp, s8t = doc["hypotheses"], doc["s8t"]
    section("RESULTS - AUROC x 100; 95% percentile intervals; pairs within domain x T12 fold", "=")
    say("  T11b.D5 (T11-3's pooled locked_in precision against D35's threshold):")
    for a in ARMS:
        say(f"    {ARM_NAME[a]:6} branch ({doc['branch'][a]}): " +
            ("the rule's labels are used, with S8t's check" if doc["branch"][a] == "a" else
             "the rule's labels are descriptive; S8t is this model's primary evidence"))
    say("")
    section("H3t - PRIMARY: dCL = AUROC(inconsistent) - AUROC(locked_in), the rule's labels")
    say("  10 tests, Holm at 0.05 (family-wise). Predicted from fact QA: supported in all 10.")
    say(f"    {'model':6} {'det.':9}{'dCL':>7}  {'95% CI':<16}{'p Holm':>9}  {'H3t':21}"
        f"{'fact':>7}  {'fact H3':13} {'branch'}")
    for key, x in hyp.items():
        d, a = key.split("|")
        f = doc["domain_deltas"][key]
        say(f"    {ARM_NAME[a]:6} {d:9}{dpts(x['dCL'])} {ivs(x['dCL_ci95'], True):<16}"
            f"{s23.fmt_p(x['dCL_holm']):>9}  {x['H3t']:21}{dpts(f['dCL']['fact_qa'])}  "
            f"{f['fact_H3']:13} ({x['branch']})")
    say("")
    section("H2t - CO-PRIMARY: AUROC(locked_in vs correct), the rule's labels")
    say("  near chance: upper bound < 60; weak: point < 60; detects: point >= 60; inverted: upper")
    say("  bound < 50. Predicted: the same reading as step 23's cell on fact QA.")
    say(f"    {'model':6} {'det.':9}{'AUROC':>6}  {'95% CI':<14}{'H2t':20}{'fact':>6}  {'fact H2'}")
    for key, x in hyp.items():
        d, a = key.split("|")
        f = doc["domain_deltas"][key]
        say(f"    {ARM_NAME[a]:6} {d:9}{pts(x['L']):>6}  {ivs(x['L_ci95']):<14}{x['H2t']:20}"
            f"{pts(f['L']['fact_qa']):>6}  {f['fact_H2']}")
    for a in ARMS:
        if doc["branch"][a] == "b":
            say(f"  {ARM_NAME[a]}: branch (b) - its H3t and H2t rows are descriptive (T11b.D5); S8t below "
                f"is its primary evidence")
    say("")
    section("H1t - DESCRIPTIVE: dIL = AUROC(interleaving) - AUROC(locked_in)")
    for key, x in hyp.items():
        d, a = key.split("|")
        say(f"    {ARM_NAME[a]:6} {d:9}{dpts(x['dIL'])}  {ivs(x['dIL_ci95'], True):<16}{x['H1t']}")
    say("")
    section("ROBUSTNESS of H3t (T13 section 7): S2 S4 S6 S7 S9 by interval; S1 S3 S10 by sign")
    say("  per row: dCL and its lower bound; 'robust' needs dCL > 0 and the bound > 0 in all five")
    for key, r in doc["robustness"].items():
        d, a = key.split("|")
        rows = r["rows"]
        say(f"    {ARM_NAME[a]:6} {d:9}" + "  ".join(
            f"{s} {dpts(rows[s]['dCL']).strip()} ({dpts(rows[s]['ci95'][0]).strip()})"
            for s in ROBUST_WITH_INTERVAL) + f"  -> {r['verdict']}")
        def sign(name):
            v = rows.get(name, {}).get("dCL", float("nan"))
            return "." if not math.isfinite(v) else "+" if v > 0 else "-"
        say(f"{'':21}S1 " + " ".join(f"{PREFIX[dm]}{sign('S1 ' + dm)}" for dm in DOMAINS)
            + "   S3 " + " ".join(f"{kd[:4]}{sign('S3 ' + kd)}" for kd in KINDS) + f"   S10{sign('S10')}")
        if r["flips"] or r["undefined"]:
            say(f"{'':21}against the primary's sign: {', '.join(r['flips']) or 'none'}; "
                f"undefined: {', '.join(r['undefined']) or 'none'}")
    say("")
    fn = doc["design"]["hand_labels"]
    section(f"S8t - HAND LABELS (one annotator; T6d {fn['pilot']} + T11-3 {fn['non-pilot']} per model; "
            f"design-weighted)")
    say("  positives hand L, I, C (X left out); negatives every correct answer; descriptive")
    for a in ARMS:
        blk = s8t[a]["pooled"]
        n = blk["n"]
        say(f"  {ARM_NAME[a]}: hand L {n['L']}, I {n['I']}, C {n['C']} (X {n['X']} left out)")
        say(f"    {'det.':24}{'L':>6} {'I':>6} {'C':>6}  {'dCL':>6} {'95% CI':<16}{'reading':26}"
            f"{'dIL':>6}  {'H2 on hand L':14}{'23h S8a dCL'}")
        for d in ALL_DET:
            c = blk[d]
            fa = doc["s8a_fact"].get(f"{d}|{a}")
            say(f"    {d:24}{pts(c['L']['auroc']):>6} {pts(c['I']['auroc']):>6} {pts(c['C']['auroc']):>6}"
                f"  {dpts(c['dCL']['estimate'])} {ivs(c['dCL']['ci95'], True):<16}{c['dCL']['reading']:26}"
                f"{dpts(c['dIL']['estimate'])}  {c['L']['H2']:14}"
                + (f"{dpts(fa['dCL']).strip()} {fa['dCL_reading']}" if fa else ""))
        for name in list(s8t[a])[1:]:
            sub = s8t[a][name]
            say(f"    {name} (hand L {sub['n']['L']}, C {sub['n']['C']}): dCL sign " + ", ".join(
                f"{d} {'+' if sub[d]['dCL']['sign'] == 'consistent' else '-' if sub[d]['dCL']['sign'] == 'sign differs' else 'n/a'}"
                for d in DETECTORS))
    say("")
    section("FACT AGAINST TECHNICAL (T13.D8): techqa - fact QA, independent bootstraps")
    say(f"    {'model':6} {'det.':9}{'L tech':>7}{'L fact':>7}{'dL':>7}  {'95% CI':<16}"
        f"{'dCL tech':>9}{'fact':>7}{'d':>7}  {'95% CI'}")
    for key, v in doc["domain_deltas"].items():
        d, a = key.split("|")
        say(f"    {ARM_NAME[a]:6} {d:9}{pts(v['L']['techqa']):>7}{pts(v['L']['fact_qa']):>7}"
            f"{dpts(v['L']['delta']):>7}  {ivs(v['L']['ci95'], True):<16}{dpts(v['dCL']['techqa']):>9}"
            f"{dpts(v['dCL']['fact_qa']):>7}{dpts(v['dCL']['delta']):>7}  {ivs(v['dCL']['ci95'], True)}")
    say("")
    section("FACT-TRAINED ROWS (T13.D7): dtrain = cross-fitted on techqa - trained on fact QA")
    for key, v in doc["transfer"].items():
        m, a, name = key.split("|")
        say(f"    {ARM_NAME[a]:6} {m:9}{name:10}{pts(v['techqa']):>6}{pts(v['fact_trained']):>6}"
            f"{dpts(v['dtrain']):>7}  {ivs(v['ci95'], True)}")
    say("")
    section("ALSO REPORTED (T13.D11), no hypothesis: AUROC by set; every cell's size")
    for a in ARMS:
        cc = doc["cells"][a]
        say(f"  {ARM_NAME[a]}: correct {cc['correct']:,}; " + ", ".join(
            f"{m} {n}" for m, n in cc["primary"].items()) + f"; S4 drops {cc['S4_dropped']}")
        say("    S10 (truncated answers by mode_if_complete): " + ", ".join(
            f"{m} {n}" for m, n in cc["S10"].items()))
        say(f"    {'det.':24}" + "".join(f"{s.replace('all wrong', 'overall'):>13}" for s in SETS))
        for d in ALL_DET:
            say(f"    {d:24}" + "".join(f"{pts(doc['table'][f'{d}|{a}|{s}']['auroc']):>13}" for s in SETS))
    say("  late regret on locked_in (H5's question, untested): against the five's best there")
    for key, v in doc["late_regret"].items():
        lr, a = key.split("|")
        say(f"    {ARM_NAME[a]:6} {lr:24}{pts(v['auroc_L'])}  best {v['best']} {pts(v['best_auroc_L']).strip()}"
            f"  difference {dpts(v['delta']).strip()} {ivs(v['ci95'], True)}")
    say("  circularity (23a): Spearman rho with stable_top3 / cands_top3 on the wrong answers")
    for a in ARMS:
        for d in DETECTORS:
            c = doc["circularity"][a][d]
            say(f"    {ARM_NAME[a]:6} {d:9}{c['rho_stable']:+6.2f} {c['rho_cands']:+6.2f}   "
                f"{'DEFINITIONAL - not claimed' if c['definitional'] else 'no'}")
    say("")
    section("THE WORDING RULE (T13 section 8), per cell")
    for key, w in doc["wording"].items():
        d, a = key.split("|")
        say(f"    {ARM_NAME[a]:6} {d:9}{w['claim']}")
        for part in ("at_chance", "as_on_fact_qa"):
            if w[part] != "-":
                say(f"{'':21}{w[part]}")
    say("  rule 5: per domain (S1) and per kind (S3), descriptive language only (L7).")
    say("")


# ===========================================================================
# The outputs, written once; the report is rewritten by every run
# ===========================================================================
QID_PATTERN = re.compile(r"\b" + techqa.QID_RE.pattern.strip("^$") + r"\b")


def csv_bytes(doc: dict) -> bytes:
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    wr.writeheader()

    def num(v) -> str:
        return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else repr(float(v))

    def put(arm, analysis, group, det, qty, est, ci=(None, None), n_pos="", n_neg="", reading=""):
        wr.writerow(dict(arm=arm, analysis=analysis, group=group, detector=det, quantity=qty,
                         estimate=num(est), ci_lo=num(ci[0]), ci_hi=num(ci[1]), n_pos=n_pos,
                         n_neg=n_neg, reading=reading))
    for key, v in doc["table"].items():
        det, arm, name = key.split("|")
        put(arm, "primary", "pooled", det, f"auroc:{name}", v["auroc"], v["ci95"], v["n_pos"], v["n_neg"])
    for key, x in doc["hypotheses"].items():
        det, arm = key.split("|")
        put(arm, "H3t", "pooled", det, "delta:C-L", x["dCL"], x["dCL_ci95"], reading=x["H3t"])
        put(arm, "H2t", "pooled", det, "auroc:locked_in", x["L"], x["L_ci95"], reading=x["H2t"])
        put(arm, "H1t", "pooled", det, "delta:I-L", x["dIL"], x["dIL_ci95"], reading=x["H1t"])
    for key, r in doc["robustness"].items():
        det, arm = key.split("|")
        for s, v in r["rows"].items():
            put(arm, s.split()[0], s[3:] if s.startswith(("S1 ", "S3 ")) else "pooled", det,
                "delta:C-L", v["dCL"], v.get("ci95", (None, None)), reading=r["verdict"])
    for arm, rows in doc["s8t"].items():
        for analysis, blk in rows.items():
            for det in ALL_DET:
                c = blk[det]
                for lab in ("L", "I", "C"):
                    put(arm, f"S8t {analysis} (one annotator)", "pooled", det, f"auroc:{lab} (hand)",
                        c[lab]["auroc"], c[lab]["ci95"], blk["n"][lab], reading=c["L"]["H2"] if lab == "L" else "")
                put(arm, f"S8t {analysis} (one annotator)", "pooled", det, "delta:C-L (hand)",
                    c["dCL"]["estimate"], c["dCL"]["ci95"], reading=c["dCL"]["reading"])
                put(arm, f"S8t {analysis} (one annotator)", "pooled", det, "delta:I-L (hand)",
                    c["dIL"]["estimate"], c["dIL"]["ci95"], reading=c["dIL"]["reading"])
    for key, v in doc["transfer"].items():
        det, arm, name = key.split("|")
        put(arm, "D7", "pooled", det, f"dtrain:{name}", v["dtrain"], v["ci95"])
    for key, v in doc["domain_deltas"].items():
        det, arm = key.split("|")
        for q in ("L", "dCL"):
            put(arm, "D8", "pooled", det, f"techqa-fact:{q}", v[q]["delta"], v[q]["ci95"])
    for key, v in doc["late_regret"].items():
        det, arm = key.split("|")
        put(arm, "D11", "pooled", det, f"late-best:{v['best']}", v["delta"], v["ci95"])
    return buf.getvalue().encode("utf-8")


def write_outputs(paths: Paths, files: "OrderedDict[str, bytes]") -> List[str]:
    """Write once: a file already there must hold the same bytes; nothing is written unless
    every file can be."""
    lines = []
    for name, data in files.items():
        if QID_PATTERN.search(data.decode("utf-8")):
            raise Stop(f"{name} would hold a qid (A6); nothing was written")
        path = paths.t14 / name
        if path.exists() and path.read_bytes() != data:
            raise Stop(f"{name} already exists with other content; nothing was replaced")
    for name, data in files.items():
        path = paths.t14 / name
        if path.exists():
            lines.append(f"{name:20} sha256 {sha256_bytes(data)}  (unchanged)")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        lines.append(f"{name:20} sha256 {sha256_bytes(data)}  (written)")
    return lines


def save_report(paths: Paths) -> Path:
    text = "\n".join(_lines) + "\n"
    if QID_PATTERN.search(text):                 # A6, a last guard: never save a qid
        text = "T14: the report would have held a qid (A6); it was not saved. Send this to Claude.\n"
    path = paths.report_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ===========================================================================
# The run
# ===========================================================================
def run_t14(paths: Optional[Paths] = None, design: Optional[Design] = None) -> int:
    paths, design = paths or Paths(), design or Design()
    _lines.clear()
    t0 = time.time()
    rule("=")
    say(f"  TRIAGE - Phase T, step {STEP}: techqa's per-mode table (the domain result)")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC; Python {sys.version.split()[0]}, "
        f"numpy {np.__version__}")
    rule("=")
    say(f"  pre-registration: {PREREG}")
    say(f"  {design.n_boot:,} bootstrap resamples, seed {design.seed}; pairs within domain x T12 fold")
    say("  A6: AUROCs, counts and digests only - no question, gold, answer, qid or note.")
    say("")
    code = 2
    try:
        ok4, info4 = lock4(design)
        if not ok4:
            raise Stop("LOCK 4: a statistic does not give its known answer; no input was read")
        section("LOCK 1 - the inputs, on their pins")
        inp, lines1 = read_inputs(paths, design)
        ctx = design.fact_ctx() if design.fact_ctx else default_fact_ctx()
        lines1.append("step 23's inputs (the 23c freeze): " + (design.code_check or fact_code_check)(ctx))
        s8a, s8a_sha = fact_s8a(design)
        lines1.append(f"{Path(s23h.OUT_JSON).name}: sha256 {s8a_sha} (= 23h's {design.fact_s8a_prefix}...)")
        for ln in lines1:
            say("    " + ln)
        say("    PASS")
        say("")
        section("LOCK 2 - the joins")
        arms, lines2 = {}, []
        for arm in ARMS:
            arms[arm], ln = join_arm(inp, arm, design)
            lines2 += ln
        labels, ln = check_labels(inp, arms, design)
        lines2 += ln
        for ln in lines2:
            say("    " + ln)
        say("    PASS")
        say("")
        section("LOCK 3 - regression")
        fact, lines3 = fact_recompute(design)
        codes, ln = branch(inp, labels, design)
        lines3 += ln
        for ln in lines3:
            say("    " + ln)
        say("    PASS")
        say("")
        doc = analyse(inp, arms, labels, codes, fact, s8a, design)
        doc["locks"] = OrderedDict([("1", lines1), ("2", lines2), ("3", lines3), ("4", info4)])
        report_results(doc)
        files = OrderedDict([(JSON_NAME, json_bytes(clean(doc))), (CSV_NAME, csv_bytes(doc))])
        section("FILES (data Volume, techqa/t14/; written once)")
        for ln in write_outputs(paths, files):
            say("    " + ln)
        say("")
        say(f"  T14 COMPLETE in {(time.time() - t0) / 60:.1f} min. Send this report to Claude.")
        code = 0
    except Stop as exc:
        say("")
        say(f"  STOPPED: {exc}")
        say("  Nothing was written but this report. Send it to Claude.")
    rule("=")
    path = save_report(paths)
    print(f"\nSaved to {path}", flush=True)
    return code


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="TRIAGE Phase T, step T14: techqa's per-mode table")
    ap.add_argument("--test", action="store_true", help="run the tests (no data needed)")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    return run_t14()


# ===========================================================================
# Tests: python scripts/stepT14_per_mode.py --test   (invented data only)
# ===========================================================================
SHIFT = {"correct": 0.0, "locked_in": 0.3, "interleaving": 1.1, "inconsistent": 1.6, "echo": 0.8,
         "degenerate": 1.2}
MODE_P = (0.3, 0.1, 0.35, 0.1, 0.15)            # locked_in, interleaving, inconsistent, echo, degenerate
LETTER = {"locked_in": "L", "interleaving": "I", "inconsistent": "C", "echo": "X", "degenerate": "X"}
NOTE = "NOTE-MARKER phy_00001 a note must never leave the labels file"


def _jsonl(rows: Sequence[dict]) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")


def _csv(rows: Sequence[dict], fields: Sequence[str]) -> bytes:
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=list(fields), lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha256_bytes(data)


def _fact_world(root: Path, seed: int = 23) -> Tuple[dict, dict, str]:
    """Step 23's inputs on invented fact-QA rows, its certified JSON written by step 23's own
    main(), and a 23h-format JSON with S8a cells. Returns (expected, primary counts, 23h sha)."""
    rng = np.random.default_rng(seed)
    tab = root / "outputs" / "tables"
    t18, f19, t21, o22 = [], [], [], []
    for arm in ARMS:
        for ds, n in (("triviaqa", 140), ("hotpotqa", 140), ("commonsenseqa", 20)):
            for i in range(n):
                q = f"{ds[:2]}_{i:04d}"
                correct = bool(rng.random() < 0.4)
                mode = "correct" if correct else str(rng.choice(MODES, p=MODE_P))
                v1 = mode if correct or rng.random() < 0.9 else str(rng.choice(MODES[:3]))
                base = dict(arm=arm, dataset=ds, qid=q, correct=str(correct))
                t18.append(dict(base, mode=mode, mode_v1=v1,
                                int_untested="" if correct else str(bool(rng.random() < 0.05)),
                                lenient_correct="" if correct else str(bool(rng.random() < 0.08)),
                                stable_top3="" if correct else f"{rng.random():.3f}",
                                cands_top3="" if correct else f"{rng.random() * 3:.3f}"))
                sh = SHIFT[mode]
                f19.append(dict(base, e_all_rounds=f"{rng.normal(sh, 1):.1f}",
                                e_content_all_rounds=f"{rng.normal(1.1 * sh, 1):.1f}",
                                n_content=str(int(rng.integers(1, 30)))))
                t21.append(dict(base, tre=f"{rng.normal(0.9 * sh, 1):.1f}"))
                o22.append(dict(base, fold=str(i % 5), tracedet=f"{rng.normal(0.8 * sh, 1):.2f}",
                                dynhd=f"{rng.normal(1.2 * sh, 1):.2f}"))
    _write(root / s23h.IN_MODES, _csv(t18, s23.TABLE_COLUMNS))
    _write(root / s23h.IN_FEATURES, _csv(f19, ("arm", "dataset", "qid", "correct", "e_all_rounds",
                                               "e_content_all_rounds", "n_content")))
    _write(root / s23h.IN_TRE, _csv(t21, ("arm", "dataset", "qid", "correct", "tre")))
    _write(root / s23h.IN_OOF, _csv(o22, ("arm", "dataset", "qid", "correct", "fold", "tracedet", "dynhd")))
    expected = {a: {ds: (sum(1 for r in t18 if (r["arm"], r["dataset"]) == (a, ds)),
                         sum(1 for r in t18 if (r["arm"], r["dataset"]) == (a, ds) and r["correct"] == "False"))
                    for ds in s23.DATASETS} for a in ARMS}
    primary = {a: tuple(sum(1 for r in t18 if r["arm"] == a and r["dataset"] in s23.PRIMARY and t(r))
                        for t in (lambda r: r["mode"] == "locked_in", lambda r: r["mode"] == "interleaving",
                                  lambda r: r["correct"] == "True")) for a in ARMS}
    name = f"_t14_s23run_{time.time_ns()}"
    spec = importlib.util.spec_from_file_location(name, str(HERE / STEP23[0]))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    mod.TABLE_CSV, mod.FEATURES_CSV = root / s23h.IN_MODES, root / s23h.IN_FEATURES
    mod.TRE_CSV, mod.OOF_CSV, mod.HAND_CSV = root / s23h.IN_TRE, root / s23h.IN_OOF, tab / "absent.csv"
    mod.OUT_CSV, mod.OUT_JSON = root / s23h.IN_STEP23_CSV, root / s23h.IN_STEP23
    mod.REPORT_PATH = root / "outputs" / "step23_per_mode.txt"
    where = {"step19c features": mod.FEATURES_CSV, "step21a TRE": mod.TRE_CSV,
             "step22c out-of-fold": mod.OOF_CSV}
    mod.SOURCES = tuple((n, where[n], need, fields) for n, _p, need, fields in mod.SOURCES)
    mod.EXPECTED, mod.PRIMARY_COUNTS = expected, primary
    mod.lock3 = lambda rows, joined: (True, dict(skipped="test"))
    mod.lock4 = lambda sims=0: (True, dict(skipped="test"))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise RuntimeError("step 23's main() failed on the fact world:\n" + "\n".join(mod._lines[-20:]))
    readings = ("confirmed on hand labels", "direction only", "reversed")
    s8a = {"s8a": {a: {"cells": {d: {
        "L": {"est": 0.55 + 0.01 * k, "lo": 0.5, "hi": 0.62},
        "dCL": {"est": (0.12 if k != 4 else -0.02), "lo": 0.02, "hi": 0.2, "reading": readings[0 if k < 3 else k - 2]},
        "H2": "weak"} for k, d in enumerate(DETECTORS)}} for a in ARMS}}
    sha = _write(root / s23h.OUT_JSON, (json.dumps(s8a, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    return expected, primary, sha


class _World:
    """A techqa world on invented items: v1.0, T10's tables and results, T6c's results and
    key, T11's tables and counts, T12's five files, T11-3's labels, results and seal, and a
    fact-QA world. `design()` pins them all, as T11-3-5 will pin the real ones."""

    def __init__(self, root: Path, per_domain: int = 45, seed: int = 7, fact: Optional[tuple] = None):
        self.root = Path(root)
        self.rng = rng = np.random.default_rng(seed)
        self.paths = Paths(data_dir=self.root / "data", out_dir=self.root / "outputs", scripts_dir=HERE)
        self.items, self.answers = [], {a: OrderedDict() for a in ARMS}
        for d in DOMAINS:
            for j in range(per_domain):
                kind = KINDS[j % 3]
                it = {"qid": f"{PREFIX[d]}_{j + 1:05d}", "domain": d, "source": {"kind": kind},
                      "question": f"invented question {d} {j}"}
                if kind == "computed":
                    it["generator"] = {"template_id": f"{d}-t{j // 6}"}
                self.items.append(it)
        self.pilot = {it["qid"] for i, it in enumerate(self.items) if i % 3 == 0}
        empty = set(rng.choice(len(self.items), 4, replace=False).tolist())
        for arm in ARMS:
            pos = Counter()
            for i, it in enumerate(self.items):
                q, d = it["qid"], it["domain"]
                is_empty = arm == "dream" and i in empty
                correct = (not is_empty) and bool(rng.random() < 0.35)
                mode = None if correct or is_empty else str(rng.choice(MODES, p=MODE_P))
                a = dict(qid=q, dataset=techqa.DATASET_PREFIX + d, kind=it["source"]["kind"],
                         correct=correct, empty=is_empty, mode=mode,
                         origin="T6b" if q in self.pilot else "T8")
                if not is_empty:
                    a["fold"] = pos[d] % K_FOLDS
                    pos[d] += 1
                    sh = SHIFT[mode or "correct"]
                    a["scores"] = {
                        "e_all_rounds": round(rng.normal(sh, 1), 1),
                        "e_content_all_rounds": round(rng.normal(1.1 * sh, 1), 1),
                        "tre": round(rng.normal(0.9 * sh, 1), 1), "tracedet": round(rng.normal(0.8 * sh, 1), 2),
                        "dynhd": round(rng.normal(1.2 * sh, 1), 2), "tracedet_fact": round(rng.normal(0.4 * sh, 1), 2),
                        "dynhd_fact": round(rng.normal(0.5 * sh, 1), 2),
                        "late_regret": (float("nan") if rng.random() < 0.1 else round(rng.normal(0.2 * sh, 1), 1)),
                        "late_regret_ids": (float("nan") if rng.random() < 0.1 else round(rng.normal(0.2 * sh, 1), 1))}
                    a["n_content"] = int(rng.integers(1, 40))
                if mode:
                    a["stable_top3"] = round(float(rng.random()), 3)
                    a["cands_top3"] = round(float(rng.random() * 3), 3)
                    a["lenient"] = bool(rng.random() < 0.06)
                    a["mic"] = str(rng.choice(MODES[:4])) if mode == "degenerate" else None
                self.answers[arm][q] = a
        self.fact = fact
        self.tweak: Dict[str, object] = {}
        self.build_files()

    # --- the files ---------------------------------------------------------------
    def build_files(self) -> None:
        tq = self.paths.v1_dir
        payload = _jsonl(self.items)
        _write(tq / "v1.0" / "techqa_v1.0.jsonl", payload)
        self.v1_manifest = _write(tq / "v1.0" / "MANIFEST.sha256",
                                  f"{sha256_bytes(payload)}  techqa_v1.0.jsonl\n".encode("utf-8"))
        self.t10_results = _write(tq / "t10" / "t10_results.json", b'{"format": "t10 results (test)"}\n')
        record = OrderedDict([("techqa v1.0 MANIFEST.sha256", self.v1_manifest)])
        key = {"format": self.tweak.get("t6c_key_format", t6d.T6C_KEY_FORMAT),
               "items": [{"arm": a, "qid": q} for a in ARMS for q in sorted(self.pilot)[::4]]}
        kb = (json.dumps(key) + "\n").encode("utf-8")
        _write(self.paths.p6d.t6c_key, kb)
        record["t6c_results.json"] = _write(self.paths.p6d.t6c_results, (json.dumps(
            {"sheet": {"key_sha256": sha256_bytes(kb)}}) + "\n").encode("utf-8"))
        record["t10_results.json"] = self.t10_results
        self.t6c_items = {(r["arm"], r["qid"]) for r in key["items"]}
        for arm in ARMS:
            rows = [{"kind": "header", "format": t11.t10.TABLE_FORMAT, "arm": arm, "n": len(self.items),
                     "t10_results_sha256": self.t10_results}]
            rows += [{"qid": q, "dataset": a["dataset"], "kind": a["kind"], "correct": a["correct"]}
                     for q, a in sorted(self.answers[arm].items())]
            rows[0].update(self.tweak.get("t10_header", {}).get(arm, {}))
            record[f"t10_correct_{arm}.jsonl"] = _write(self.paths.p11.t10_table(arm), _jsonl(rows))
        self.record = record
        self.t11_pins = {}
        for arm in ARMS:
            self.t11_pins[arm] = _write(self.paths.p11.modes(arm), _jsonl(self.t11_rows(arm)))
        self.t11_counts = _write(self.paths.p11.counts, b'{"format": "t11 counts (test)"}\n')
        self.write_t12()
        self.write_t11b()

    def t11_rows(self, arm: str) -> List[dict]:
        rows = [{"kind": "header", "format": t11.MODES_FORMAT, "arm": arm,
                 "inputs": dict(self.record, **self.tweak.get("t11_record", {}).get(arm, {})),
                 "n": len(self.items)}]
        for q, a in sorted(self.answers[arm].items()):
            m = a["mode"]
            rows.append(OrderedDict([
                ("qid", q), ("dataset", a["dataset"]), ("kind", a["kind"]), ("origin", a["origin"]),
                ("correct", a["correct"]), ("empty", a["empty"]), ("stable_top3", a.get("stable_top3")),
                ("cands_top3", a.get("cands_top3")), ("lenient_correct", a.get("lenient") if m else None),
                ("mode", m), ("letter", LETTER.get(m)), ("mode_if_complete", a.get("mic"))]))
        if self.tweak.get("t11_dup") == arm:
            rows.append(dict(rows[-1]))
            rows[0]["n"] = len(rows) - 1
        rows[0].update(self.tweak.get("t11_header", {}).get(arm, {}))
        return rows

    def write_t12(self) -> None:
        feats, oofs = [], []
        for arm in ARMS:
            for q, a in self.answers[arm].items():
                if a["empty"]:
                    continue
                sc = a["scores"]
                base = dict(arm=arm, dataset=a["dataset"], qid=q, correct=str(a["correct"]))
                feats.append(dict(base, kind=a["kind"], origin=a["origin"], n_content=a["n_content"],
                                  **{k: sc[k] for k in ("e_all_rounds", "e_content_all_rounds", "tre",
                                                        "late_regret", "late_regret_ids")}))
                oofs.append(dict(base, fold=a["fold"], **{k: sc[k] for k in ("tracedet", "dynhd",
                                                                             "tracedet_fact", "dynhd_fact")}))
        t12 = self.paths.t12
        self.t12_pins = OrderedDict([
            ("t12_features.csv", _write(t12 / "t12_features.csv", _csv(feats, FEATURE_NEED))),
            ("t12_evidence.npz", _write(t12 / "t12_evidence.npz", b"npz (test)")),
            ("t12a.json", _write(t12 / "t12a.json", b"{}\n")),
            ("t12_oof_scores.csv", _write(t12 / "t12_oof_scores.csv", _csv(oofs, OOF_NEED))),
            ("t12b.json", _write(t12 / "t12b.json", b"{}\n"))])

    def label_rows(self, arm: str) -> Tuple[List[dict], Dict[str, int]]:
        rng = np.random.default_rng(91 if arm == "llada" else 92)
        wrong = [(q, a) for q, a in sorted(self.answers[arm].items()) if a["mode"]]
        by = {}
        for q, a in wrong:
            if a["origin"] == "T6b":
                h = "P." + LETTER[a["mode"]]
            else:
                h = "N." + {"locked_in": "L", "interleaving": "I", "inconsistent": "C",
                            "degenerate": "Xd", "echo": "Xe"}[a["mode"]]
            by.setdefault(h, []).append((q, a))
        alloc = {"P.L": 5, "P.I": 2, "P.C": 3, "P.X": 2, "N.L": 6, "N.I": 2, "N.C": 4, "N.Xd": 2, "N.Xe": 2}
        rows, sizes = [], {}
        for h in STRATA_9:
            pool = by.get(h, [])
            if not pool:
                continue
            take = [pool[i] for i in sorted(rng.choice(len(pool), min(alloc[h], len(pool)), replace=False))]
            sizes[h] = len(pool)
            for q, a in take:
                rl = LETTER[a["mode"]]
                lab = rl if rng.random() < 0.6 else str(rng.choice(("L", "I", "C", "X")))
                rows.append(OrderedDict([("arm", arm), ("qid", q), ("dataset", a["dataset"]),
                                         ("frame", "pilot" if h.startswith("P.") else "non-pilot"),
                                         ("stratum", h), ("mode", a["mode"]), ("label", lab)]))
        k = Counter(r["stratum"] for r in rows)
        for r in rows:
            r["N"], r["k"] = sizes[r["stratum"]], k[r["stratum"]]
            r["weight"] = r["N"] / r["k"]
            r["rule_letter"], r["note"] = LETTER[r["mode"]], NOTE
        return rows, sizes

    def write_t11b(self, outcome: Optional[Dict[str, str]] = None) -> None:
        d = self.paths.t11b_dir
        out = [{"kind": "header", "format": self.tweak.get("labels_format", t11b.LABELS_FORMAT), "note": "test"}]
        self.labels, self.precision = {}, {}
        for arm in ARMS:
            rows, sizes = self.label_rows(arm)
            self.labels[arm] = rows
            out += rows
            est = t11b.estimates11(rows, sizes, t11b.POOLED, 50)
            self.precision[arm] = est["precision"]["locked_in"]["point"]
        self.threshold = {"llada": 0.0, "dream": 1.01}          # LLaDA branch (a), Dream (b)
        files = {"A": "a" * 64, "B": "b" * 64}
        seal = {"kind": "seal", "format": t11b.SEAL_FORMAT, "files": files, "sealed_at": "2026-11-26T10:00:00"}
        results = {"format": self.tweak.get("results_format", t11b.RESULTS_FORMAT),
                   "seal": {"files": files, "sealed_at": seal["sealed_at"], "t6d_retest_sealed_at": "x"},
                   "inputs": {"t11_modes_llada.jsonl": self.t11_pins["llada"],
                              "t11_modes_dream.jsonl": self.t11_pins["dream"],
                              "t11_counts.json": self.t11_counts},
                   "arms": {a: {"pooled": {"precision": {"locked_in": {"point": t6d.r6(self.precision[a])}}},
                                "t11b_d5": {"outcome": (outcome or {}).get(
                                    a, "a" if self.precision[a] >= self.threshold[a] else "b")}}
                            for a in ARMS}}
        self.t11b_pins = OrderedDict([
            ("t11b_labels.jsonl", _write(d / "t11b_labels.jsonl", _jsonl(out))),
            ("t11b_results.json", _write(d / "t11b_results.json", (json.dumps(results) + "\n").encode())),
            ("t11b_seals.jsonl", _write(d / "t11b_seals.jsonl", _jsonl([{"kind": "build"}, seal])))])

    # --- the design --------------------------------------------------------------
    def design(self, **kw) -> Design:
        expected, cells, lenient, seen, frame_n = {}, {}, {}, {}, {}
        for arm in ARMS:
            frame = [a for a in self.answers[arm].values() if not a["empty"]]
            wrong = [a for a in frame if a["mode"]]
            expected[arm] = (len(frame), len(wrong))
            cells[arm] = OrderedDict((m, sum(1 for a in wrong if a["mode"] == m)) for m in MODES)
            lenient[arm] = sum(1 for a in wrong if a["lenient"])
            seen[arm] = sum(1 for r in self.labels[arm] if r["frame"] == "pilot"
                            and (arm, r["qid"]) in self.t6c_items)
            frame_n[arm] = Counter(r["frame"] for r in self.labels[arm])
        assert frame_n["llada"] == frame_n["dream"], "the test world's frames differ by model"
        spec = {"split": "v1.0", "manifest": "v1.0/MANIFEST.sha256", "manifest_sha256": self.v1_manifest,
                "counts": dict(Counter(techqa.DATASET_PREFIX + it["domain"] for it in self.items)),
                "counts_by_kind": dict(Counter(it["source"]["kind"] for it in self.items)),
                "total": len(self.items), "upload": "v1.0"}
        froot, fexp, fprim, fsha = self.fact
        base = dict(t12_files=OrderedDict(self.t12_pins), t11_tables=dict(self.t11_pins),
                    t11_counts=self.t11_counts, t11b_files=OrderedDict(self.t11b_pins),
                    t6c_results_prefix=self.record["t6c_results.json"][:16], v1_spec=spec,
                    expected=expected, cells=cells, t11_rows=len(self.items),
                    frame_n=OrderedDict((f, frame_n["llada"][f]) for f in ("pilot", "non-pilot")),
                    seen_t6c=seen, lenient=lenient, fact_s8a_prefix=fsha[:8],
                    threshold=dict(self.threshold), n_boot=60, seed=5,
                    fact_ctx=lambda: s23h.Ctx(root=froot, expected=fexp, primary_counts=fprim),
                    code_check=lambda ctx: "not run (test)",
                    lock4_s23=lambda sims: (True, {"skipped": "test"}), sims=0)
        base.update(kw)
        return Design(**base)

    def repin(self) -> None:
        """Rebuild the files that hold another file's sha256 after an edit (T11's tables, the
        results), so that a test reaches the LOCK it is aimed at."""
        for arm in ARMS:
            self.t11_pins[arm] = _write(self.paths.p11.modes(arm), _jsonl(self.t11_rows(arm)))
        self.write_t11b()


class _Base(unittest.TestCase):
    """One fact world and one techqa world, built once; each test runs on its own copy."""
    fact_dir: Path = None
    world_dir: Path = None

    @classmethod
    def setUpClass(cls):
        if _Base.world_dir is None:
            top = Path(tempfile.mkdtemp(prefix="t14_"))
            froot = top / "fact"
            fexp, fprim, fsha = _fact_world(froot)
            _Base.fact = (froot, fexp, fprim, fsha)
            _Base.world_dir = top / "world"
            _World(_Base.world_dir, fact=_Base.fact)
            _Base.top = top

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="t14w_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        shutil.copytree(self.world_dir, self.tmp / "w")
        self.w = _World(self.tmp / "w", fact=self.fact)             # same seed: the same world

    def run_quiet(self, design: Optional[Design] = None) -> Tuple[int, str]:
        QUIET[0] = True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = run_t14(self.w.paths, design or self.w.design())
        finally:
            QUIET[0] = False
        return code, self.w.paths.report_path().read_text(encoding="utf-8")

    def assertStops(self, design: Optional[Design], text: str):
        code, rep = self.run_quiet(design)
        self.assertEqual(code, 2, rep[-1500:])
        self.assertIn(text, rep)
        self.assertFalse((self.w.paths.t14 / JSON_NAME).exists())
        self.assertFalse((self.w.paths.t14 / CSV_NAME).exists())
        return rep


class TestPins(unittest.TestCase):
    def test_pinned_code(self):
        for name, pin in (T12B, STEP23, STEP23H):
            self.assertEqual(lf_sha256(HERE / name), pin)

    def test_default_design_refuses_and_holds_t13s_pins(self):
        d = Design()
        self.assertEqual(list(d.t11b_files.items()), [               # T14-1b, 2026-11-26
            ("t11b_labels.jsonl", "837350881f80beda0328be325a2784998c1e934fe40bf800d991ce7358fd5450"),
            ("t11b_results.json", "a45aba28da8b6a7f0210994825001c14473499e35a6f3e6f2954cc409906dc91"),
            ("t11b_seals.jsonl", "4a5e73218b31192596b23105d4d902500425d9cad0ff9fa076efaf31522ab981")])
        self.assertEqual(list(d.t12_files.items()), [            # stepT12-design.md, sections 10 and 12
            ("t12_features.csv", "7226999f8fe2df5fe4911c416dfc33b34d83d6519c5c30d8f95d8579bde531e8"),
            ("t12_evidence.npz", "8d844a91b89937a4ac0881d8ff298199105a51220b626eaa1a263f780cd300fa"),
            ("t12a.json", "11f1c2d28aab129dceadcb303e1851c59402e084275aecb982abbacf97064947"),
            ("t12_oof_scores.csv", "0a712c6b1c2316bb14ee984c797d7759266b1cf390360f3e21c1261fcee65b6a"),
            ("t12b.json", "1dc53934aa58b780b95e7485c62f0e1e85dff7117420b6244b0dddbc5e3910c0")])
        self.assertEqual((d.t11_tables, d.t11_counts), (    # stepT11-design.md, section 9
            {"llada": "f2a4f0f6e8358489fe8fd0ca1f8c264bde584dc5fa12ef4b1a1247d9fc2998bc",
             "dream": "e9635644a3b5d7c73f39789cc2c30608ca7a030c3623cd6b952e361b87e67cfb"},
            "61c008aa26bab82350ec9403a2cd173cdf94f2492a82adc786eef8c691fb1a3b"))
        self.assertEqual((d.n_boot, d.seed, d.sims), (1000, config.SEED, s23.COVERAGE_SIMS))
        self.assertIsNone(d.fact_ctx)
        self.assertIsNone(d.code_check)
        self.assertIsNone(d.lock4_s23)
        self.assertEqual((dict(d.frame_n), d.seen_t6c, d.lenient, d.fact_s8a_prefix),
                         ({"pilot": 60, "non-pilot": 68}, {"llada": 19, "dream": 18},
                          {"llada": 49, "dream": 21}, "5b30e5bc"))
        self.assertEqual(d.expected, {"llada": (2423, 1622), "dream": (2406, 1612)})
        self.assertEqual(d.cells, {"llada": {"locked_in": 237, "interleaving": 58, "inconsistent": 523,
                                             "echo": 271, "degenerate": 533},
                                   "dream": {"locked_in": 551, "interleaving": 87, "inconsistent": 948,
                                             "echo": 8, "degenerate": 18}})
        self.assertEqual((d.t11_rows, d.t6c_results_prefix, d.v1_spec), (2423, "991d26f5eb44a4c2", dr.TECHQA_V1))
        self.assertEqual((ALPHA, SIZE, NEAR_CHANCE, DEFINITIONAL_RHO, HAND_CLASS),
                         (0.05, 0.10, 0.60, 0.80, {"L": 1, "I": 2, "C": 3, "X": 0}))
        self.assertEqual((ROBUST_WITH_INTERVAL, SIGN_ONLY), (("S2", "S4", "S6", "S7", "S9"), ("S1", "S3", "S10")))
        self.assertEqual(STRATA_9, ("P.L", "P.I", "P.C", "P.X", "N.L", "N.I", "N.C", "N.Xd", "N.Xe"))
        self.assertEqual(d.threshold, {"llada": 0.385, "dream": 0.407})


class TestStatistics(unittest.TestCase):
    def test_engine_checks(self):
        self.assertTrue(all(g for _n, g in engine_checks()))

    def test_engine_checks_catch_a_broken_engine(self):
        global weighted_pooled
        saved = weighted_pooled
        weighted_pooled = lambda num, den: saved(num, den) * 1.0000001     # noqa: E731
        try:
            self.assertFalse(all(g for _n, g in engine_checks(problems=5)))
        finally:
            weighted_pooled = saved

    def test_cluster_bootstrap_draws_clusters_within_domains(self):
        cls = np.array([0, 1, 0, 3, 0, 1, 0, 3])
        group = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        cluster = np.array([0, 0, 1, 1, 2, 3, 4, 4])
        ce = ClusterAUROC(np.arange(8)[None, :], cls, group, group, cluster, len(CLASS))
        seen = []
        orig = ce.sums
        ce.sums = lambda w: (seen.append(np.asarray(w).copy()), orig(w))[1]
        ce.run(3, 25)
        for w in seen[1:]:
            self.assertEqual(w[0], w[1])                      # one cluster, one multiplicity
            self.assertEqual(w[6], w[7])
            self.assertEqual(w[:4].sum(), 4)                  # domain 0: 2 clusters x 2 rows, 2 draws
            self.assertEqual(w[2] + w[0], 2)
        with self.assertRaises(ValueError):
            ClusterAUROC(np.arange(4)[None, :], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1], 6)

    def test_size_reading_and_holm(self):
        self.assertEqual(size_reading(0.12, 0.01), "supported, >= 10 pts")
        self.assertEqual(size_reading(0.05, 0.049), "supported, < 10 pts")
        self.assertEqual(size_reading(0.05, 0.05), "not supported")
        self.assertEqual(size_reading(-0.2, 0.0), "not supported")
        self.assertEqual(size_reading(float("nan"), 0.0), "not supported")

    def test_lock4_runs_step23s_own(self):
        QUIET[0] = True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ok, info = lock4(Design())
        finally:
            QUIET[0] = False
        self.assertTrue(ok, info)
        self.assertTrue(info["step23_lock4"]["coverage_auroc"] > 0.9)
        n, of = info["known_answers"].split("/")
        self.assertEqual(n, of)

    def test_wording_rules(self):
        def cell(h3, h2, dcl_h, read_h, h2_h, branch="a", fact_h3="supported", fact_h2="weak",
                 fa_dcl=0.1, fa_read="confirmed on hand labels", fa_h2="weak", definitional=False):
            h = OrderedDict([(("P", "llada"), dict(H3t=h3, H2t=h2, branch=branch))])
            s8 = {"llada": {"pooled": {"P": {"dCL": {"estimate": dcl_h, "reading": read_h},
                                             "L": {"H2": h2_h}}}}}
            circ = {"llada": {"P": {"definitional": definitional}}}
            dd = {"P|llada": {"fact_H3": fact_h3, "fact_H2": fact_h2}}
            s8a = {("P", "llada"): {"dCL": fa_dcl, "dCL_reading": fa_read, "H2": fa_h2}}
            return wording(h, s8, circ, dd, s8a)["P|llada"]
        w = cell("supported, >= 10 pts", "weak", 0.1, "confirmed on hand labels", "weak")
        self.assertTrue(w["claim"].startswith("rule 1") and w["claim"].endswith("confirmed on hand labels"))
        self.assertEqual((w["as_on_fact_qa"], w["at_chance"]), ("rule 4: yes", "-"))
        w = cell("supported, >= 10 pts", "weak", 0.1, "confirmed on hand labels", "weak", fact_h2="detects")
        self.assertEqual(w["as_on_fact_qa"], "rule 4: no")
        w = cell("supported, < 10 pts", "weak", 0.03, "direction only", "weak")
        self.assertIn("direction only", w["claim"])
        self.assertTrue(w["claim"].startswith("rule 1"))
        w = cell("supported, < 10 pts", "near chance", -0.01, "reversed", "near chance")
        self.assertTrue(w["claim"].startswith("rule 2: on the rule's labels only"))
        self.assertTrue(w["at_chance"].startswith("rule 3"))
        self.assertEqual(w["as_on_fact_qa"], "rule 4: no")            # H2 and the sign differ
        w = cell("not supported", "weak", 0.1, "confirmed on hand labels", "weak")
        self.assertEqual(w["claim"], "no claim (H3t not supported)")
        self.assertEqual(w["as_on_fact_qa"], "rule 4: no")
        w = cell("supported, >= 10 pts", "weak", 0.1, "confirmed on hand labels", "weak", definitional=True)
        self.assertTrue(w["claim"].startswith("definitional"))
        w = cell("not supported", "weak", 0.1, "confirmed on hand labels", "near chance", branch="b",
                 fa_h2="near chance")
        self.assertTrue(w["claim"].startswith("rule 6 (1)"))
        self.assertTrue(w["at_chance"].startswith("rule 6 (3)"))
        self.assertEqual(w["as_on_fact_qa"], "rule 6 (4): yes")
        w = cell("supported, >= 10 pts", "weak", 0.1, "direction only", "weak", branch="b")
        self.assertEqual(w["claim"], "rule 6: no claim (S8t's dCL: direction only)")
        self.assertEqual(w["as_on_fact_qa"], "rule 6 (4): no")


class TestFlow(_Base):
    def test_refuses_before_t11_3_is_pinned(self):
        d = self.w.design(t11b_files=OrderedDict(T11B_UNPINNED))
        shutil.rmtree(self.w.paths.data_dir)                  # nothing to read: none is read
        rep = self.assertStops(d, "T11-3 is not complete")
        self.assertIn("nothing was read", rep)

    def test_pass_rerun_and_a6(self):
        code, rep = self.run_quiet()
        self.assertEqual(code, 0, rep[-3000:])
        for part in ("LOCK 4", "LOCK 1", "LOCK 2", "LOCK 3", "H3t - PRIMARY", "H2t - CO-PRIMARY",
                     "S8t - HAND LABELS", "THE WORDING RULE", "(written)"):
            self.assertIn(part, rep)
        jb = (self.w.paths.t14 / JSON_NAME).read_bytes()
        cb = (self.w.paths.t14 / CSV_NAME).read_bytes()
        for text in (rep, jb.decode(), cb.decode()):
            self.assertIsNone(QID_PATTERN.search(text))
            self.assertNotIn("NOTE-MARKER", text)
            self.assertNotIn("invented question", text)
        doc = json.loads(jb)
        self.assertEqual(doc["branch"], {"llada": "a", "dream": "b"})
        self.assertEqual(len(doc["hypotheses"]), 10)
        self.assertTrue(all(w["claim"].startswith(("rule 6", "definitional")) for k, w in doc["wording"].items()
                            if k.endswith("|dream")))
        code2, rep2 = self.run_quiet()
        self.assertEqual(code2, 0)
        self.assertIn("(unchanged)", rep2)
        self.assertEqual((self.w.paths.t14 / JSON_NAME).read_bytes(), jb)

    def test_values_against_evaluate(self):
        code, rep = self.run_quiet()
        self.assertEqual(code, 0, rep[-2000:])
        doc = json.loads((self.w.paths.t14 / JSON_NAME).read_bytes())
        for arm in ARMS:
            ans = [a for a in self.w.answers[arm].values() if not a["empty"]]
            for det, col in (("P", "e_all_rounds"), ("DynHD", "dynhd"), ("late regret", "late_regret")):
                def auc(mode):
                    groups = []
                    for d in DOMAINS:
                        for f in range(K_FOLDS):
                            cell = [a for a in ans if a["dataset"] == techqa.DATASET_PREFIX + d and a["fold"] == f]
                            v = lambda a: 0.0 if not math.isfinite(a["scores"][col]) else a["scores"][col]  # noqa
                            groups.append((np.array([v(a) for a in cell if a["mode"] == mode]),
                                           np.array([v(a) for a in cell if a["correct"]])))
                    return ev.auroc_stratified(groups)
                got = doc["table"][f"{det}|{arm}|locked_in"]["auroc"]
                self.assertAlmostEqual(got, auc("locked_in"), places=12)
                if det in DETECTORS:
                    x = doc["hypotheses"][f"{det}|{arm}"]
                    self.assertAlmostEqual(x["dCL"], auc("inconsistent") - auc("locked_in"), places=12)

    def test_s8t_at_unit_weights_is_the_pair_engine(self):
        inp, _l = read_inputs(self.w.paths, self.w.design())
        a, _l = join_arm(inp, "llada", self.w.design())
        rows = [dict(r, N=1, k=1, weight=1.0, stratum=f"h{i}") for i, r in enumerate(
            x for x in inp.labels if x["arm"] == "llada")]
        eng = s8t_engine(a, rows)
        point = s23h.design_pooled(*eng.sums(*eng.identity()))
        pos = [r for r in rows if r["label"] != "X"]                   # X is not a positive
        idx = np.array([a.index[(r["dataset"], r["qid"])] for r in pos])
        neg = np.flatnonzero(a.cls == 0)
        cls = np.concatenate([np.zeros(neg.size, dtype=int), [HAND_CLASS[r["label"]] for r in pos]])
        allr = np.concatenate([neg, idx])
        pe = s23.PairEngine(a.ranks, allr, cls, (a.domain * K_FOLDS + a.fold)[allr], a.domain[allr], 4)
        u2 = pe({k: np.arange(v.size) for k, v in pe.cells.items()})
        want = pe.auroc_pooled(u2.reshape(pe.n_det, pe.n_classes, pe.n_groups))
        self.assertLess(_maxdiff(point[:, 1:], want[:, 1:]), 1e-12)   # L, I, C (set 0 differs)

    def test_lock1_each_pin(self):
        w = self.w
        cases = [
            (lambda: (w.paths.t12 / "t12a.json").write_bytes(b"[]\n"), "t12a.json has sha256"),
            (lambda: w.paths.p11.t10_table("dream").write_bytes(b"{}\n"), "not T11-2's record"),
            (lambda: (w.paths.v1_dir / "t10" / "t10_results.json").write_bytes(b"{}\n"),
             "t10_results.json is not the file T11-2 read"),
            (lambda: (w.paths.v1_dir / "v1.0" / "techqa_v1.0.jsonl").write_bytes(b"{}\n"),
             "is missing or changed"),
            (lambda: w.paths.p6d.t6c_key.write_bytes(b"{}\n"), "not T6c's results's"),
            (lambda: (w.paths.t11b_dir / "t11b_seals.jsonl").write_bytes(b"{}\n"), "not T11-3-5's"),
            (lambda: w.paths.p11.counts.write_bytes(b"{}\n"), "t11_counts.json has sha256"),
        ]
        for change, text in cases:
            with self.subTest(text=text):
                self.setUp()
                w = self.w
                change()
                self.assertStops(self.w.design(), text)

    def test_lock1_bindings(self):
        # the split file not listed in the manifest
        man = self.w.paths.v1_dir / "v1.0" / "MANIFEST.sha256"
        man.write_bytes(b"")
        self.assertStops(self.w.design(v1_spec=dict(self.w.design().v1_spec, manifest_sha256=file_sha(man))),
                         "does not list techqa_v1.0.jsonl")
        # two seals; a results file bound to another seal; to other T11 tables
        for edit, text in (("two seals", "does not hold T11-3's one seal"),
                           ("other seal", "not computed on the sealed sheets"),
                           ("other T11", "computed on other T11 tables")):
            with self.subTest(edit=edit):
                self.setUp()
                d = self.w.paths.t11b_dir
                if edit == "two seals":
                    rows = t6d.read_jsonl((d / "t11b_seals.jsonl").read_bytes())
                    (d / "t11b_seals.jsonl").write_bytes(_jsonl(rows + [rows[-1]]))
                else:
                    res = json.loads((d / "t11b_results.json").read_bytes())
                    if edit == "other seal":
                        res["seal"]["sealed_at"] = "2026-11-27T10:00:00"
                    else:
                        res["inputs"]["t11_modes_dream.jsonl"] = "0" * 64
                    (d / "t11b_results.json").write_bytes((json.dumps(res) + "\n").encode())
                pins = OrderedDict((n, file_sha(d / n)) for n in T11B_FILES)
                self.assertStops(self.w.design(t11b_files=pins), text)

    def test_lock2_joins(self):
        def flip_t10(w):
            p = w.paths.p11.t10_table("llada")
            rows = t6d.read_jsonl(p.read_bytes())
            rows[5]["correct"] = not rows[5]["correct"]
            w.record["t10_correct_llada.jsonl"] = _write(p, _jsonl(rows))
            w.repin()

        def t11_row(w, pick, change):
            rows = w.t11_rows("dream")
            r = next(r for r in rows[1:] if pick(w.answers["dream"][r["qid"]]))
            change(r)
            w.t11_pins["dream"] = _write(w.paths.p11.modes("dream"), _jsonl(rows))
            w.write_t11b()

        def unempty(w):
            t11_row(w, lambda a: a["empty"], lambda r: r.update(empty=False))

        def empty_in_frame(w):
            t11_row(w, lambda a: a["mode"] and not a["empty"], lambda r: r.update(empty=True))

        def t11_flag(w):
            t11_row(w, lambda a: a["mode"] and not a["empty"], lambda r: r.update(correct=True))

        def no_mode(w):
            t11_row(w, lambda a: a["mode"] and not a["empty"], lambda r: r.update(mode=None))

        def oof_flag(w):
            p = w.paths.t12 / "t12_oof_scores.csv"
            rows = list(csv.DictReader(io.StringIO(p.read_text())))
            rows[4]["correct"] = "True" if rows[4]["correct"] == "False" else "False"
            w.t12_pins["t12_oof_scores.csv"] = _write(p, _csv(rows, OOF_NEED))

        def fold5(w):
            p = w.paths.t12 / "t12_oof_scores.csv"
            rows = list(csv.DictReader(io.StringIO(p.read_text())))
            rows[3]["fold"] = "5"
            w.t12_pins["t12_oof_scores.csv"] = _write(p, _csv(rows, OOF_NEED))

        def v1_edit(w, fn):
            it = next(i for i in w.items if i["source"]["kind"] == "computed")
            fn(it)
            w.build_files()

        def no_template(w):
            v1_edit(w, lambda it: it.pop("generator"))

        def other_domain(w):
            v1_edit(w, lambda it: it.update(domain="maths" if it["domain"] != "maths" else "cs"))

        cases = [(flip_t10, {}, "correct flags differ"),
                 (unempty, {}, "outside T12's frame are not its empty answers"),
                 (empty_in_frame, {}, "correct flags differ, or an empty answer"),
                 (t11_flag, {}, "correct flags differ, or an empty answer"),
                 (oof_flag, {}, "correct flags differ, or an empty answer"),
                 (no_mode, {}, "no mode"),
                 (fold5, {}, "fold not 0-4"),
                 (None, {"cells": {"llada": {"locked_in": 1}, "dream": {}}}, "mode cells are not T11-2's"),
                 (None, {"lenient": {"llada": -1, "dream": -1}}, "lenient_correct is"),
                 (None, {"expected": {"llada": (1, 1), "dream": (1, 1)}}, "do not hold the same"),
                 (None, {"t11_rows": 7}, "one row per v1.0 item"),
                 (no_template, {}, "a computed item without a template"),
                 (other_domain, {}, "dataset or kind differs")]
        for change, kw, text in cases:
            with self.subTest(text=text):
                self.setUp()
                if change:
                    change(self.w)
                self.assertStops(self.w.design(**kw), text)

    def test_lock2_labels(self):
        def edit(fn):
            d = self.w.paths.t11b_dir / "t11b_labels.jsonl"
            rows = t6d.read_jsonl(d.read_bytes())
            fn(rows)
            d.write_bytes(_jsonl(rows))
            pins = OrderedDict(self.w.t11b_pins)
            pins["t11b_labels.jsonl"] = file_sha(d)
            return self.w.design(t11b_files=pins)

        def correct_answer(rows):                 # a degenerate row: MODES[0 - 1] is degenerate too
            q, a = next((q, a) for q, a in self.w.answers["llada"].items() if a["correct"])
            r = next(r for r in rows[1:] if r["arm"] == "llada" and r["mode"] == "degenerate")
            r["qid"], r["dataset"] = q, a["dataset"]

        def weight(rows):
            rows[1]["weight"] += 0.5

        def twice(rows):
            i = next(i for i in range(1, len(rows)) if any(
                r["stratum"] == rows[i]["stratum"] and r["arm"] == rows[i]["arm"] for r in rows[i + 1:]))
            j = next(j for j in range(i + 1, len(rows)) if rows[j]["stratum"] == rows[i]["stratum"]
                     and rows[j]["arm"] == rows[i]["arm"])
            for f in ("qid", "dataset", "mode"):
                rows[j][f] = rows[i][f]

        def foreign(rows):
            h = rows[1]["stratum"]
            for r in rows[1:]:
                if r["stratum"] == h and r["arm"] == rows[1]["arm"]:
                    r["stratum"] = h[:2] + "Z"

        def k_over_n(rows):
            h = rows[1]["stratum"]
            for r in rows[1:]:
                if r["stratum"] == h and r["arm"] == rows[1]["arm"]:
                    r["N"] = r["k"] - 1 if r["k"] > 1 else 0
                    r["weight"] = r["N"] / r["k"]

        def other_mode(rows):
            rows[1]["mode"] = "echo" if rows[1]["mode"] != "echo" else "locked_in"

        for fn, text in ((correct_answer, "not a wrong answer with T11's mode"),
                         (weight, "not a wrong answer with T11's mode"),
                         (other_mode, "not a wrong answer with T11's mode"),
                         (twice, "an answer is labelled twice"),
                         (foreign, "stratum, k or weight is off"),
                         (k_over_n, "stratum, k or weight is off")):
            with self.subTest(fn=fn.__name__):
                self.setUp()
                rep = self.assertStops(edit(fn), text)
                self.assertIsNone(QID_PATTERN.search(rep))
        self.setUp()
        self.assertStops(self.w.design(frame_n={"pilot": 60, "non-pilot": 68}), "the labels file holds")
        self.setUp()
        self.assertStops(self.w.design(seen_t6c={"llada": 99, "dream": 99}), "on T6c's sheet, not T13's")

    def test_lock3(self):
        self.assertStops(self.w.design(threshold={"llada": 1.01, "dream": 1.01}),
                         "printed branch does not follow")
        self.setUp()
        d = self.w.paths.t11b_dir / "t11b_results.json"
        res = json.loads(d.read_bytes())
        res["arms"]["llada"]["pooled"]["precision"]["locked_in"]["point"] += 1e-6
        d.write_bytes((json.dumps(res) + "\n").encode())
        pins = OrderedDict(self.w.t11b_pins)
        pins["t11b_results.json"] = file_sha(d)
        self.assertStops(self.w.design(t11b_files=pins), "recomputed from its labels file")
        # step 23's certified table, one value changed
        froot = Path(self.tmp / "fact")
        shutil.copytree(self.fact[0], froot)
        cert = froot / s23h.IN_STEP23
        doc = json.loads(cert.read_text())
        doc["table"]["dream"]["TRE"]["locked_in"]["auroc"] += 1e-12
        cert.write_text(json.dumps(doc, indent=2))
        self.setUp()
        rep = self.assertStops(self.w.design(fact_ctx=lambda: s23h.Ctx(
            root=froot, expected=self.fact[1], primary_counts=self.fact[2])), "step 23 recomputed")
        self.assertIn("59 / 60", rep)
        # 23h's JSON is not the certified one
        self.setUp()
        self.assertStops(self.w.design(fact_s8a_prefix="ffffffff"), "not 23h's certified")

    def test_write_once(self):
        self.w.paths.t14.mkdir(parents=True)
        (self.w.paths.t14 / JSON_NAME).write_bytes(b"an older version\n")
        code, rep = self.run_quiet()
        self.assertEqual(code, 2)
        self.assertIn("already exists with other content", rep)
        self.assertFalse((self.w.paths.t14 / CSV_NAME).exists())
        with self.assertRaises(Stop):
            write_outputs(self.w.paths, OrderedDict([("x.json", b'{"q": "cs_00012"}')]))

    def test_lock4_failure_stops_before_any_read(self):
        d = self.w.design(lock4_s23=lambda sims: (False, {}))
        shutil.rmtree(self.w.paths.data_dir)
        self.assertStops(d, "LOCK 4: a statistic does not give its known answer")


class TestGuards(_Base):
    """Every remaining guard, each broken on its own (the mutation check asked for them)."""

    def tweaked(self, **tw):
        self.w.tweak.update(tw)
        self.w.build_files()
        return self.w.design()

    def test_headers_and_formats(self):
        cases = [(dict(t11_header={"dream": {"arm": "llada"}}), "is not T11's table for dream"),
                 (dict(t11_header={"llada": {"format": "other"}}), "is not T11's table for llada"),
                 (dict(t11_dup="llada"), "holds a qid twice"),
                 (dict(t11_record={"dream": {"x": "y"}}), "record different inputs"),
                 (dict(t11_record={a: {"techqa v1.0 MANIFEST.sha256": "0" * 64} for a in ARMS}),
                  "T11-2 read another v1.0"),
                 (dict(t10_header={"llada": {"format": "other"}}), "is not T10's table for llada"),
                 (dict(t10_header={"dream": {"t10_results_sha256": "0" * 64}}), "is not T10's table for dream"),
                 (dict(t6c_key_format="other"), "t6c_key.json is not T6c's key"),
                 (dict(labels_format="other"), "is not T11-3's labels file"),
                 (dict(results_format="other"), "is not T11-3's results file")]
        for tw, text in cases:
            with self.subTest(text=text):
                self.setUp()
                self.assertStops(self.tweaked(**tw), text)
        self.setUp()
        self.assertStops(self.w.design(t6c_results_prefix="0" * 16), "is not T10-2's")
        self.setUp()
        d = self.w.design()
        spec = dict(d.v1_spec, counts=dict(d.v1_spec["counts"]))
        spec["counts"]["techqa_cs"] += 1
        spec["counts"]["techqa_maths"] -= 1
        self.assertStops(replace(d, v1_spec=spec), "not the freeze's counts")
        self.setUp()
        d = self.w.design()
        self.assertStops(replace(d, v1_spec=dict(d.v1_spec, manifest_sha256="x" * 64)), "is not a sha256")

    def test_scores_and_templates(self):
        def t12_edit(col, value):
            p = self.w.paths.t12 / "t12_features.csv"
            rows = list(csv.DictReader(io.StringIO(p.read_text())))
            rows[7][col] = value
            self.w.t12_pins["t12_features.csv"] = _write(p, _csv(rows, FEATURE_NEED))
            return self.w.design()
        self.assertStops(t12_edit("e_all_rounds", "nan"), "P has a missing score")
        self.setUp()
        self.assertStops(t12_edit("n_content", "nan"), "n_content is missing")
        self.setUp()
        comp = [it for it in self.w.items if it["source"]["kind"] == "computed"]
        other = next(it for it in comp if it["domain"] != comp[0]["domain"])
        other["generator"]["template_id"] = comp[0]["generator"]["template_id"]
        self.w.build_files()
        self.assertStops(self.w.design(), "a template's items lie in two domains")

    def test_label_k_and_frames(self):
        def edit(fn):
            d = self.w.paths.t11b_dir / "t11b_labels.jsonl"
            rows = t6d.read_jsonl(d.read_bytes())
            fn(rows)
            d.write_bytes(_jsonl(rows))
            return self.w.design(t11b_files=OrderedDict(self.w.t11b_pins, **{"t11b_labels.jsonl": file_sha(d)}))

        def k_off(rows):
            rows[1]["k"] += 1
            rows[1]["weight"] = rows[1]["N"] / rows[1]["k"]

        def swap(rows):
            i = next(i for i, r in enumerate(rows[1:], 1) if r["frame"] == "pilot")
            j = next(j for j, r in enumerate(rows[1:], 1) if r["frame"] == "non-pilot" and r["arm"] == rows[i]["arm"])
            rows[i]["frame"], rows[j]["frame"] = "non-pilot", "pilot"
        for fn in (k_off, swap):
            with self.subTest(fn=fn.__name__):
                self.setUp()
                self.assertStops(edit(fn), "stratum, k or weight is off")

    def test_certified_hypotheses_compared(self):
        froot = Path(self.tmp / "fact")
        shutil.copytree(self.fact[0], froot)
        cert = froot / s23h.IN_STEP23
        doc = json.loads(cert.read_text())
        doc["hypotheses"]["P|llada"]["H3"] = "x"
        cert.write_text(json.dumps(doc, indent=2))
        rep = self.assertStops(self.w.design(fact_ctx=lambda: s23h.Ctx(
            root=froot, expected=self.fact[1], primary_counts=self.fact[2])), "step 23 recomputed")
        self.assertIn("H1-H3 9 / 10", rep)

    def test_freeze_check_is_the_default(self):
        global fact_code_check
        saved = fact_code_check

        def fake(ctx):
            raise Stop("the freeze check ran")
        fact_code_check = fake
        try:
            self.assertStops(self.w.design(code_check=None), "the freeze check ran")
        finally:
            fact_code_check = saved

    def test_freeze_check_rules(self):
        saved = (freeze.load_manifest, freeze.verify_files, freeze.diff_code)
        ctx = s23h.Ctx(root=self.tmp, manifest=self.tmp / "m.json")
        try:
            freeze.load_manifest = lambda path: {"outputs": {}}
            for problems, ev_s, s23_s, ok in (([], "unchanged", "unchanged", True),
                                              ([], "text only", "unchanged", True),
                                              ([("a", "b")], "unchanged", "unchanged", False),
                                              ([], "changed", "unchanged", False),
                                              ([], "unchanged", "changed", False)):
                freeze.verify_files = lambda outs, root, names, _p=problems: _p
                freeze.diff_code = lambda m, _e=ev_s, _s=s23_s, **kw: {
                    "modules": {s23h.MODULE_EVALUATE: {"status": _e}}, "scripts": {s23h.SCRIPT_23: _s}}
                with self.subTest(problems=problems, ev=ev_s, s23=s23_s):
                    if ok:
                        self.assertIn("unchanged", fact_code_check(ctx))
                    else:
                        with self.assertRaises(Stop):
                            fact_code_check(ctx)
        finally:
            freeze.load_manifest, freeze.verify_files, freeze.diff_code = saved

    def test_runtime_point_check(self):
        global cluster_pair
        saved = cluster_pair

        inp, _l = read_inputs(self.w.paths, self.w.design())
        a, _l = join_arm(inp, "dream", self.w.design())
        for whole in (True, False):                       # S9 alone; S3's computed rows alone
            def bent(eng, design, _whole=whole):
                out = saved(eng, design)
                if (eng.cls.size == len(a.keys)) == _whole:
                    point, reps = out["pooled"]
                    out["pooled"] = (point + 1e-9, reps)
                return out
            cluster_pair = bent
            try:
                with self.subTest(whole=whole), self.assertRaises(Stop):
                    arm_analysis(a, self.w.design())
            finally:
                cluster_pair = saved
        self.assertNotIn("note", inp.labels[0])                       # the note is never kept

    def test_report_guard_and_lock4_count(self):
        _lines.clear()
        _lines.append("an answer about cs_00042")
        path = save_report(self.w.paths)
        self.assertNotIn("cs_00042", path.read_text())
        _lines.clear()
        saved = s23h.known_answers
        s23h.known_answers = lambda s: [("broken", False)]
        QUIET[0] = True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ok, _info = lock4(self.w.design())
        finally:
            s23h.known_answers, QUIET[0] = saved, False
        self.assertFalse(ok)

    def test_derived_numbers(self):
        code, rep = self.run_quiet()
        self.assertEqual(code, 0, rep[-2000:])
        doc = json.loads((self.w.paths.t14 / JSON_NAME).read_bytes())
        hyp = doc["hypotheses"]
        keys = list(hyp)
        p = [s23.two_sided_p(hyp[k]["dCL"], hyp[k]["dCL_sd"]) for k in keys]
        for k, pk, hk in zip(keys, p, s23.holm(p)):
            self.assertAlmostEqual(hyp[k]["dCL_p"], pk, places=15)
            self.assertAlmostEqual(hyp[k]["dCL_holm"], float(hk), places=15)
            self.assertEqual(hyp[k]["H2t"], s23.h2_reading(hyp[k]["L"], hyp[k]["L_ci95"][1]))
            self.assertEqual(hyp[k]["H3t"], size_reading(hyp[k]["dCL"], hyp[k]["dCL_holm"]))
            dd = doc["domain_deltas"][k]
            for q, sd_t in (("L", hyp[k]["L_sd"]), ("dCL", hyp[k]["dCL_sd"])):
                self.assertAlmostEqual(dd[q]["sd"], math.sqrt(sd_t ** 2 + dd[q]["fact_sd"] ** 2), places=14)
                self.assertAlmostEqual(dd[q]["ci95"][1] - dd[q]["delta"], 1.959963984540054 * dd[q]["sd"], places=14)
                self.assertAlmostEqual(dd[q]["delta"], dd[q]["techqa"] - dd[q]["fact_qa"], places=15)
        tab = doc["table"]
        for arm in ARMS:
            for m, f in (("TraceDet", FACT_ROWS[0]), ("DynHD", FACT_ROWS[1])):
                for st in ("all wrong", "locked_in"):
                    self.assertAlmostEqual(doc["transfer"][f"{m}|{arm}|{st}"]["dtrain"],
                                           tab[f"{m}|{arm}|{st}"]["auroc"] - tab[f"{f}|{arm}|{st}"]["auroc"], places=15)
            best = max(DETECTORS, key=lambda d: tab[f"{d}|{arm}|locked_in"]["auroc"])
            self.assertEqual(doc["late_regret"][f"late regret|{arm}"]["best"], best)
            for d in DETECTORS:
                self.assertFalse(doc["circularity"][arm][d]["definitional"])
            seen = sum(1 for r in self.w.labels[arm] if r["frame"] == "pilot" and (arm, r["qid"]) in self.w.t6c_items)
            without = doc["s8t"][arm]["without the answers also on T6c's sheet"]["n"]
            self.assertEqual(sum(without.values()), len(self.w.labels[arm]) - seen)
            self.assertEqual(sum(doc["s8t"][arm]["pilot (T6d) alone"]["n"].values()),
                             sum(1 for r in self.w.labels[arm] if r["frame"] == "pilot"))
        self.assertTrue(all(w["claim"].startswith("rule") for k, w in doc["wording"].items() if k.endswith("|llada")))

    def test_sensitivity_points(self):
        """S4, S6, S7 and S10's dCL points against src/evaluate on the world's own answers."""
        code, rep = self.run_quiet()
        self.assertEqual(code, 0, rep[-2000:])
        doc = json.loads((self.w.paths.t14 / JSON_NAME).read_bytes())
        for arm in ARMS:
            ans = [a for a in self.w.answers[arm].values() if not a["empty"]]
            terc = {}
            for d in DOMAINS:
                mine = [a for a in ans if a["dataset"] == techqa.DATASET_PREFIX + d]
                t = s23.terciles([a["n_content"] for a in mine])
                terc.update({a["qid"]: int(x) for a, x in zip(mine, t)})

            def dcl(stratum, keep=lambda a: True, mode_of=lambda a: a["mode"]):
                cells = {}
                for a in ans:
                    if keep(a):
                        cells.setdefault(stratum(a), []).append(a)
                out = []
                for want in ("inconsistent", "locked_in"):
                    out.append(ev.auroc_stratified([
                        (np.array([a["scores"]["e_all_rounds"] for a in c if not a["correct"] and mode_of(a) == want]),
                         np.array([a["scores"]["e_all_rounds"] for a in c if a["correct"]])) for c in cells.values()]))
                return out[0] - out[1]
            base = lambda a: (a["dataset"], a["fold"])                      # noqa: E731
            rows = doc["robustness"][f"P|{arm}"]["rows"]
            self.assertAlmostEqual(rows["S4"]["dCL"], dcl(base, keep=lambda a: a["correct"] or not a["lenient"]), places=12)
            self.assertAlmostEqual(rows["S6"]["dCL"], dcl(lambda a: base(a) + (terc[a["qid"]],)), places=12)
            self.assertAlmostEqual(rows["S7"]["dCL"], dcl(lambda a: a["dataset"]), places=12)
            self.assertAlmostEqual(rows["S10"]["dCL"], dcl(base, mode_of=lambda a: a.get("mic") or a["mode"]), places=12)
            self.assertAlmostEqual(rows["S9"]["dCL"], doc["hypotheses"][f"P|{arm}"]["dCL"], places=12)
            self.assertAlmostEqual(rows["S3 grounded"]["dCL"], dcl(base, keep=lambda a: a["kind"] == "grounded"), places=12)
            self.assertAlmostEqual(rows["S3 computed"]["dCL"], dcl(base, keep=lambda a: a["kind"] == "computed"), places=12)

    def test_s8t_reweighting(self):
        inp, _l = read_inputs(self.w.paths, self.w.design())
        a, _l = join_arm(inp, "llada", self.w.design())
        rows = [r for r in inp.labels if r["arm"] == "llada"][3:]
        eng = s8t_engine(a, rows, reweight=True)
        kept = Counter(r["stratum"] for r in rows)
        self.assertTrue(np.allclose(eng.pos_weight, [r["N"] / kept[r["stratum"]] for r in rows], rtol=0, atol=1e-15))
        eng = s8t_engine(a, rows)
        self.assertTrue(np.allclose(eng.pos_weight, [r["weight"] for r in rows], rtol=0, atol=0))


class TestRules(unittest.TestCase):
    def test_robustness_rule(self):
        def pair(est, lo_shift=0.05, n_boot=40):
            """A (point, reps) pair: set 3 (C) minus set 1 (L) = est, replicates around it."""
            point = np.zeros((len(ALL_DET), len(SETS)))
            point[:, S_C] = 0.5 + est
            point[:, S_L] = 0.5
            reps = np.repeat(point[None], n_boot, axis=0)
            reps[:, :, S_C] += np.linspace(-lo_shift, lo_shift, n_boot)[:, None]
            return point, reps

        class Eng:
            group_ids = np.array([0, 1])

        def res(**over):
            r = {name: {"pooled": pair(0.2)} for name in ("S4", "S6", "S7", "S9", "S10", "S3 grounded")}
            g = np.zeros((len(ALL_DET), len(SETS), 2))
            g[:, S_C, :], g[:, S_L, :] = 0.7, 0.5
            r["primary"] = {"pooled": pair(0.2), "mean": pair(0.2), "groups": (g, None), "engine": Eng()}
            for k, v in over.items():
                r[k]["mean" if k == "primary" else "pooled"] = v
            return {"llada": r}
        h = OrderedDict([(("P", "llada"), {"dCL": 0.2, "H3t": "supported, >= 10 pts"})])
        self.assertEqual(robustness(res(), h)["P|llada"]["verdict"], "robust")
        for name in ("S4", "S6", "S7", "S9"):
            with self.subTest(name=name):
                self.assertEqual(robustness(res(**{name: pair(0.03)}), h)["P|llada"]["verdict"], "not robust")
        self.assertEqual(robustness(res(primary=pair(0.03)), h)["P|llada"]["verdict"], "not robust")  # S2
        r = robustness(res(S10=pair(-0.1)), h)["P|llada"]
        self.assertEqual((r["verdict"], r["flips"]), ("robust", ["S10"]))           # sign only
        h2 = OrderedDict([(("P", "llada"), {"dCL": 0.2, "H3t": "not supported"})])
        self.assertEqual(robustness(res(), h2)["P|llada"]["verdict"], "not judged")

    def test_rule4_sign_alone(self):
        h = OrderedDict([(("P", "llada"), dict(H3t="supported, >= 10 pts", H2t="weak", branch="a"))])
        s8 = {"llada": {"pooled": {"P": {"dCL": {"estimate": 0.1, "reading": "direction only"}, "L": {"H2": "weak"}}}}}
        circ = {"llada": {"P": {"definitional": False}}}
        dd = {"P|llada": {"fact_H3": "supported", "fact_H2": "weak"}}
        for fa, want in ((0.1, "rule 4: yes"), (-0.1, "rule 4: no"), (float("nan"), "rule 4: no")):
            got = wording(h, s8, circ, dd, {("P", "llada"): {"dCL": fa, "dCL_reading": "x", "H2": "weak"}})
            self.assertEqual(got["P|llada"]["as_on_fact_qa"], want)
        dd = {"P|llada": {"fact_H3": "not supported", "fact_H2": "weak"}}
        got = wording(h, s8, circ, dd, {("P", "llada"): {"dCL": 0.1, "dCL_reading": "x", "H2": "weak"}})
        self.assertEqual(got["P|llada"]["as_on_fact_qa"], "rule 4: no")


def run_tests() -> int:
    t0 = time.time()
    suite = unittest.TestSuite()
    for case in (TestPins, TestStatistics, TestRules, TestFlow, TestGuards):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if _Base.world_dir is not None:
        shutil.rmtree(_Base.top, ignore_errors=True)
    n = res.testsRun
    print(f"\nT14 --test: {n - len(res.failures) - len(res.errors)} / {n} passed "
          f"({time.time() - t0:.0f} s)")
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
