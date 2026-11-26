#!/usr/bin/env python3
"""
Step T12-3 - TraceDet and DynHD on techqa v1.0: cross-fitted, and trained on fact QA (script T12b)
==================================================================================================

    python scripts\\stepT12b_crossfit.py --test
    modal run --detach modal_app.py::run_cpu --script stepT12b_crossfit.py
    modal volume get --force triage-outputs stepT12b_crossfit.txt .

Design: claude/stepT12-design.md (T12.D1-D9, approved by Ankur on 2026-11-18, with D3 = (A)
and D5 = the 20% rule; T12-2's result in its section 10). CPU only: about 40-90 minutes
(reading 27,014 trajectories, then 25 fits). RESUMABLE, as step 22c: every finished fit is
appended to a log, and a rerun of the same command skips what is done. No AUROC (rule 4 of
the plan: none before T13).

WHAT IT DOES
============
TraceDet and DynHD, our rebuilds (src\\tracedet.py, src\\dynhd_model.py, DEFAULT configs),
fitted by step 22c's own job function (`run_job`, imported after its pin), on every techqa
v1.0 answer with a content token (T12.D1: LLaDA 2,423, Dream 2,406):

    cross-fitted  T12.D3 (A): per model, techqa pooled, 5 folds stratified by dataset x
                  correct / wrong, seeded from config.SEED + 20,000; every answer is scored
                  once, by a model that never saw it
    fact-trained  T12.D4: per model and method, one model trained on every TriviaQA and
                  HotpotQA answer (LLaDA 11,120, Dream 11,065) with 22c's early-stopping
                  splits, scoring every techqa answer; no techqa label is in its cell
    22c's refit   T12.D7, information: 22c's fit of LLaDA, TriviaQA, TraceDet, fold 0,
                  refitted on the frozen inputs, and its largest score difference from the
                  stored one printed

TraceDet reads the 64 x 64 entropy matrix (padding included); DynHD reads 21c's filtered a_t
(T12a's for techqa), with its question TF-IDF fitted on the training rows only. T12.D5 did not
fire at T12-2 (largest empty-step share 4.6%), so there is no "DynHD (unfiltered)" row.

THE LOCKS - nothing is written unless all pass
==============================================
LOCK 1  inputs  T12a's three files on T12-2's sha256 (t12a.json written by the pinned T12a,
                naming the other two, D5 not fired, the frame); T12a's table and evidence agree
                key for key; T8's manifests on their seals; the frozen fact-QA files (the 23c
                freeze): 18f's table at 22c's certified counts, its keys and labels = 19c's,
                21c's evidence on every row, 22c's stored scores for the refit
LOCK 2  code    T12a and step 22c on their pins; src\\tracedet.py and src\\dynhd_model.py = the
                certified code (PINNED by the 23c freeze); 19c's and 22c's trajectory roots,
                folders and decoders agree
LOCK 3  traces  every trajectory read (fact QA 22,185, techqa 4,829): the decoder, 64 x 64, and
                its mean entropy = the stored e_all_rounds (<= 1e-6 nats, 22c's LOCK 2);
                techqa's files = the sha256 in T8's manifests
LOCK 4  scores  every techqa answer has exactly one cross-fitted and one fact-trained score per
                method, finite and in [0, 1]; every fit scored exactly its held-out rows

FILES (data Volume, techqa/t12/, written once; the log is appended)
    t12_oof_scores.csv  arm, dataset, qid, correct, fold, tracedet, dynhd, tracedet_fact,
                        dynhd_fact
    t12_folds.jsonl     the resume log, one line per finished fit (22c's records)
    t12b.json           every check, the protocol and the fits' diagnostics

BLINDNESS (T12.D8)
    Ankur downloads and opens none of techqa/t12/ before T11-3's seal. The report prints
    counts, digests and the fits' diagnostics: no question, answer, qid, mode or score.
"""

import argparse
import csv
import gc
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
import unittest
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
try:
    from src import config                                                  # noqa: E402
except ImportError as exc:                                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                                    # pragma: no cover
        pass

# ===========================================================================
# The earlier steps' code, imported after its pins
# ===========================================================================

T12A_SCRIPT = HERE / "stepT12a_features.py"
T12A_SHA256 = "a67cd2203c0b97faf5865038e7663da97aa38b9638a98e17bb2223cc6f24b5fc"
STEP22C = ("step22c_crossfit.py", "b4bb7b05ed31274cba49e9936672061e1c52b1d73e9daef22599a900d0c598b2")


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    """A step's module, after the sha256 of its LF text."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; T12b imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"T12b must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


t12a = load_pinned("stepT12a_for_t12b", T12A_SCRIPT, T12A_SHA256)
t11b, t11, t6d, t8 = t12a.t11b, t12a.t11, t12a.t6d, t12a.t8
m22c = load_pinned("step22c_for_t12b", HERE / STEP22C[0], STEP22C[1])
freeze = t12a.freeze

# ===========================================================================
# Constants
# ===========================================================================

DESIGN = ("claude/stepT12-design.md (T12.D1-D9, approved 2026-11-18: D3 = (A), D5 = the 20% "
          "rule; T12-2 in section 10)")
ARMS = tuple(t12a.ARMS)
DATASETS = tuple(t12a.DATASETS)                 # techqa's seven
FACT = ("triviaqa", "hotpotqa")                 # T12.D4: CommonsenseQA stays out
METHODS = tuple(m22c.METHODS)                   # ("tracedet", "dynhd")
K_FOLDS = 5                                     # T12.D3, as 22c
SEED_BASE = config.SEED + 20000                 # T12.D3; 22c used SEED + 0 ... 1,241
REFIT = ("tracedet", "llada", "triviaqa", 0)    # T12.D7, information
D5_FIRES = False                                # T12-2: "does not fire" (largest share 4.6%)
TECHQA_TOTALS = {"llada": (2423, 1622), "dream": (2406, 1612)}   # T12-2's frame, T11's expected
T12A_FILES = OrderedDict([                      # T12-2's report, 2026-11-18
    ("t12_features.csv", "7226999f8fe2df5fe4911c416dfc33b34d83d6519c5c30d8f95d8579bde531e8"),
    ("t12_evidence.npz", "8d844a91b89937a4ac0881d8ff298199105a51220b626eaa1a263f780cd300fa"),
    ("t12a.json", "11f1c2d28aab129dceadcb303e1851c59402e084275aecb982abbacf97064947")])
T8_MANIFESTS = OrderedDict([                    # T8-2's seals (= T9's pins)
    ("llada", "931fd3a684b55444f5ead2a1da61aacb156d0bbcac5e34071d6522f69efa1964"),
    ("dream", "a1e811f3a7b8fd895a6df09150a336b6b6725271324791074af133aeff8a8699")])
MODEL_CODE = OrderedDict([                      # the 23c freeze, PINNED
    ("src/tracedet.py", "33c33ad742862da95067a87d409284f03415569a0a80bfd1e16b668816c30f6c"),
    ("src/dynhd_model.py", "4a2f485846e35a10ce28b8440a6a228545bbb4deb4ef452feaf95fc451b83183")])
SCORE_COLUMNS = ("tracedet", "dynhd", "tracedet_fact", "dynhd_fact")
CSV_KEYS = ("arm", "dataset", "qid", "correct", "fold") + SCORE_COLUMNS
SUMMARY_FORMAT = "techqa-t12b/1"
TABLE_18F = "step18f_final_modes.csv"
OOF22C, JSON22C = "step22c_oof_scores.csv", "step22c_oof.json"
FACT_FILES = (TABLE_18F, t12a.F19C, t12a.E21C, OOF22C, JSON22C)
P_TOL = float(m22c.P_TOL)                       # 1e-6 nats, 22c's LOCK 2
READ_WORKERS = int(m22c.READ_WORKERS)
REPORT = "stepT12b_crossfit.txt"
RUN_CMD = "modal run --detach modal_app.py::run_cpu --script stepT12b_crossfit.py"
GET_CMD = "modal volume get --force triage-outputs stepT12b_crossfit.txt ."

sha256_bytes = t6d.sha256_bytes
file_sha = t6d.file_sha
json_bytes = t6d.json_bytes
write_atomic = t6d.write_atomic


class Stop(RuntimeError):
    """A condition that ends the run; the message says what to do."""


class Incomplete(RuntimeError):
    """Some fits failed; the finished ones are in the log, and a rerun trains the rest."""


_lines: List[str] = []
QUIET = [False]


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(title: str) -> None:
    del _lines[:]
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T12-3 (T12b): {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if not QUIET[0]:
        print(f"\nSaved to {path}")


def call_hook(fn: Callable, arg, what: str) -> None:
    """The freeze's checks stop with SystemExit; here that becomes a reported STOP."""
    try:
        fn(arg)
    except SystemExit as exc:
        raise Stop(f"{what}: {str(exc).strip()}")


def read_table(path: Path, need: Sequence[str]) -> List[dict]:
    """A CSV's rows; every needed column must be in its header (no default is substituted)."""
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in need if c not in (rd.fieldnames or [])]
        if missing:
            raise Stop(f"{Path(path).name} lacks the column(s) {missing}")
        return list(rd)


def is_wrong(value: str) -> bool:
    """22c's reading of a `correct` cell."""
    return str(value).strip() == "False"


# ===========================================================================
# Paths, pins, the design
# ===========================================================================

@dataclass
class Paths(t12a.Paths):
    @property
    def oof_csv(self) -> Path:
        return self.t12 / "t12_oof_scores.csv"

    @property
    def folds_log(self) -> Path:
        return self.t12 / "t12_folds.jsonl"

    @property
    def summary_b(self) -> Path:
        return self.t12 / "t12b.json"

    def t8_manifest(self, arm: str) -> Path:
        return self.p11.t8_manifest(arm)

    @property
    def repo(self) -> Path:
        return Path(self.scripts_dir).parent


@dataclass
class Pins:
    t12a_files: Dict[str, str] = field(default_factory=lambda: OrderedDict(T12A_FILES))
    t8_manifests: Dict[str, str] = field(default_factory=lambda: OrderedDict(T8_MANIFESTS))
    model_code: Dict[str, str] = field(default_factory=lambda: OrderedDict(MODEL_CODE))
    assert_frozen: Callable = freeze.assert_frozen
    assert_code: Callable = freeze.assert_code_unchanged


@dataclass
class Design:
    k_folds: int = K_FOLDS
    seed_base: int = SEED_BASE
    d5_fires: bool = D5_FIRES
    refit: tuple = REFIT
    techqa_totals: Dict[str, Tuple[int, int]] = field(default_factory=lambda: dict(TECHQA_TOTALS))
    fact_expected: Dict[str, Dict[str, Tuple[int, int]]] = field(default_factory=lambda: {
        arm: {ds: tuple(m22c.EXPECTED[arm][ds]) for ds in FACT} for arm in ARMS})


# ===========================================================================
# LOCK 1 - the inputs
# ===========================================================================

@dataclass
class Techqa:
    rows: List[dict]                                # T12a's table, in its order
    keys: List[Tuple[str, str, str]]
    a_filtered: np.ndarray                          # (rows, steps, 3), T12a's evidence
    questions: List[str]
    frame: "OrderedDict"                            # arm -> dataset -> (answers, wrong)
    manifests: Dict[str, Dict[str, dict]]           # arm -> qid -> T8's manifest row
    shas: "OrderedDict[str, str]"


def read_techqa(paths: Paths, pins: Pins, design: Design) -> Techqa:
    shas: "OrderedDict[str, str]" = OrderedDict()
    for name, pin in pins.t12a_files.items():
        path = paths.t12 / name
        if not path.exists():
            raise Stop(f"techqa/t12/{name} is missing (T12-2 wrote it on the data Volume)")
        sha = file_sha(path)
        if sha != pin:
            raise Stop(f"techqa/t12/{name} has sha256 {sha[:16]}..., not T12-2's {pin[:16]}...")
        shas[name] = sha
    doc = json.loads(paths.summary.read_bytes().decode("utf-8"))
    if doc.get("format") != t12a.SUMMARY_FORMAT:
        raise Stop("t12a.json is not T12a's summary")
    if (doc.get("code") or {}).get("scripts/stepT12a_features.py") != T12A_SHA256:
        raise Stop("t12a.json was not written by the pinned T12a")
    for name in ("t12_features.csv", "t12_evidence.npz"):
        if (doc.get("files") or {}).get(name) != shas.get(name):
            raise Stop(f"t12a.json does not name {name} at its sha256")
    d5 = doc.get("d5") or {}
    if d5.get("fires") is not design.d5_fires or d5.get("threshold") != t12a.D5_THRESHOLD:
        raise Stop(f"t12a.json's T12.D5 outcome is not T12-2's (fires: {d5.get('fires')}); "
                   f"T12b is pinned to \"does not fire\"")
    if design.d5_fires:
        raise Stop("T12.D5 fires, and T12b holds no \"DynHD (unfiltered)\" fits: a new tool is needed")
    frame: "OrderedDict" = OrderedDict()
    for arm in ARMS:
        f = (doc.get("frame") or {}).get(arm) or {}
        if list(f) != list(DATASETS):
            raise Stop(f"t12a.json holds no frame for every {arm} dataset")
        frame[arm] = OrderedDict((d, (int(v[0]), int(v[1]))) for d, v in f.items())
        tot = tuple(sum(v[i] for v in frame[arm].values()) for i in (0, 1))
        if tot != tuple(design.techqa_totals[arm]):
            raise Stop(f"t12a.json's {arm} frame is {tot[0]} answers ({tot[1]} wrong), not "
                       f"T12-2's {design.techqa_totals[arm]}")
        if (doc.get("inputs") or {}).get(f"t8_manifest_{arm}.json") != pins.t8_manifests[arm]:
            raise Stop(f"t12a.json was made from another T8 manifest for {arm}")
    with open(paths.features_csv, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        header = list(rd.fieldnames or [])
        rows = list(rd)
    if header != list(t12a.CSV_KEYS):
        raise Stop("t12_features.csv's columns are not T12a's")
    keys = [(r["arm"], r["dataset"], r["qid"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise Stop("t12_features.csv holds a key twice")
    if any(r["correct"] not in ("True", "False") for r in rows):
        raise Stop("t12_features.csv holds a `correct` cell that is not True or False")
    for arm in ARMS:
        for d in DATASETS:
            mine = [r for r in rows if r["arm"] == arm and r["dataset"] == d]
            got = (len(mine), sum(is_wrong(r["correct"]) for r in mine))
            if got != frame[arm][d]:
                raise Stop(f"t12_features.csv has {got[0]} {arm} {d} answers ({got[1]} wrong), not "
                           f"t12a.json's {frame[arm][d]}")
    if len(rows) != sum(sum(v[0] for v in frame[a].values()) for a in ARMS):
        raise Stop("t12_features.csv holds rows outside the frame")
    if not all(math.isfinite(float(r["e_all_rounds"])) for r in rows):
        raise Stop("t12_features.csv holds a non-finite e_all_rounds")
    with np.load(paths.evidence, allow_pickle=False) as z:
        ekeys = [(str(a), str(d), str(q)) for a, d, q in zip(z["arm"], z["dataset"], z["qid"])]
        a_f = np.asarray(z["a_filtered"], dtype=np.float32)
        questions = [str(q) for q in z["question"]]
    if ekeys != keys:
        raise Stop("t12_evidence.npz does not hold T12a's table's keys, in its order")
    if a_f.shape != (len(keys), config.DENOISING_STEPS, 3) or not np.isfinite(a_f).all():
        raise Stop(f"t12_evidence.npz's a_filtered has shape {a_f.shape}, or a non-finite value")
    if not all(q.strip() for q in questions):
        raise Stop("t12_evidence.npz lacks a question")
    manifests: Dict[str, Dict[str, dict]] = {}
    for arm in ARMS:
        path = paths.t8_manifest(arm)
        if not path.exists():
            raise Stop(f"{path.name} is missing (T8-2 wrote it on the data Volume, techqa/t8/)")
        raw = path.read_bytes()
        sha = sha256_bytes(raw)
        if sha != pins.t8_manifests[arm]:
            raise Stop(f"{path.name} has sha256 {sha[:16]}..., not T8's seal "
                       f"{pins.t8_manifests[arm][:16]}...")
        man = json.loads(raw.decode("utf-8"))
        if man.get("format") != t8.MANIFEST_FORMAT or man.get("arm") != arm:
            raise Stop(f"{path.name} is not T8's manifest for {arm}")
        manifests[arm] = {r.get("qid"): r for r in (man.get("items") or [])}
        shas[f"t8_manifest_{arm}.json"] = sha
        for k in keys:
            if k[0] == arm:
                m = manifests[arm].get(k[2]) or {}
                if not m.get("file") or not m.get("npz_sha256"):
                    raise Stop(f"T8's {arm} manifest names no trajectory for an answer in T12a's "
                               f"table")
    return Techqa(rows, keys, a_f, questions, frame, manifests, shas)


@dataclass
class Fact:
    keys: Dict[str, List[Tuple[str, str, str]]]     # arm -> TriviaQA, then HotpotQA, in 18f's order
    wrong: Dict[str, np.ndarray]
    stored_p: Dict[str, List[float]]                # arm -> 19c's e_all_rounds, by row
    a_filtered: Dict[str, np.ndarray]               # arm -> 21c's evidence, by row
    questions: Dict[str, List[str]]
    counts: "OrderedDict"                           # arm -> dataset -> (rows, wrong)
    stored22c: Dict[str, Tuple[int, float]]         # the refit cell: qid -> (fold, stored score)
    stored_best_epoch: Optional[int]
    shas: "OrderedDict[str, str]"


def read_fact(paths: Paths, pins: Pins, design: Design) -> Fact:
    call_hook(pins.assert_frozen, [paths.certified(n) for n in FACT_FILES], "the 23c freeze")
    for n in FACT_FILES:
        if not paths.certified(n).exists():
            raise Stop(f"{n} is missing in outputs/tables (a certified file)")
    shas = OrderedDict((n, file_sha(paths.certified(n))) for n in FACT_FILES)
    order: List[Tuple[str, str, str]] = []
    wrong_of: Dict[Tuple[str, str, str], bool] = {}
    for r in read_table(paths.certified(TABLE_18F), ("arm", "dataset", "qid", "correct")):
        key = (r["arm"], r["dataset"], r["qid"])
        if key[0] not in ARMS or key[1] not in FACT:
            continue
        if key in wrong_of:
            raise Stop(f"{TABLE_18F} holds a key twice")
        if str(r["correct"]).strip() not in ("True", "False"):
            raise Stop(f"{TABLE_18F} holds a `correct` cell that is not True or False")
        order.append(key)
        wrong_of[key] = is_wrong(r["correct"])
    keys = {arm: [k for ds in FACT for k in order if k[0] == arm and k[1] == ds] for arm in ARMS}
    counts: "OrderedDict" = OrderedDict()
    for arm in ARMS:
        counts[arm] = OrderedDict()
        for ds in FACT:
            mine = [k for k in keys[arm] if k[1] == ds]
            counts[arm][ds] = (len(mine), sum(wrong_of[k] for k in mine))
            if counts[arm][ds] != tuple(design.fact_expected[arm][ds]):
                raise Stop(f"{TABLE_18F} has {counts[arm][ds][0]} {arm} {ds} rows "
                           f"({counts[arm][ds][1]} wrong), not 22c's certified "
                           f"{tuple(design.fact_expected[arm][ds])}")
    p19: Dict[Tuple[str, str, str], Tuple[bool, float]] = {}
    for r in read_table(paths.certified(t12a.F19C), ("arm", "dataset", "qid", "correct",
                                                      "e_all_rounds")):
        key = (r["arm"], r["dataset"], r["qid"])
        if key[0] in ARMS and key[1] in FACT:
            p19[key] = (is_wrong(r["correct"]), float(r["e_all_rounds"]))
    if set(p19) != set(wrong_of):
        raise Stop(f"{t12a.F19C}'s TriviaQA and HotpotQA keys are not {TABLE_18F}'s")
    if any(p19[k][0] != wrong_of[k] for k in wrong_of):
        raise Stop(f"{t12a.F19C}'s correct flags are not {TABLE_18F}'s")
    with np.load(paths.certified(t12a.E21C), allow_pickle=False) as z:
        at = {(str(a), str(d), str(q)): i for i, (a, d, q) in
              enumerate(zip(z["arm"], z["dataset"], z["qid"]))}
        if len(at) != len(z["qid"]) or any(k not in at for k in wrong_of):
            raise Stop(f"{t12a.E21C} does not hold every TriviaQA and HotpotQA row once")
        a_all = z["a_filtered"]
        q_all = z["question"]
        a_f, questions = {}, {}
        for arm in ARMS:
            idx = np.array([at[k] for k in keys[arm]], dtype=np.int64)
            a_f[arm] = np.asarray(a_all[idx], dtype=np.float32)
            questions[arm] = [str(q_all[i]) for i in idx]
            if a_f[arm].shape[1:] != (config.DENOISING_STEPS, 3) or not np.isfinite(a_f[arm]).all():
                raise Stop(f"{t12a.E21C}: an evidence row is not finite, or not 64 x 3")
            if not all(q.strip() for q in questions[arm]):
                raise Stop(f"{t12a.E21C} lacks a question")
    method, arm, ds, fold = design.refit
    stored22c: Dict[str, Tuple[int, float]] = {}
    for r in read_table(paths.certified(OOF22C), ("arm", "dataset", "qid", "fold", method)):
        if r["arm"] == arm and r["dataset"] == ds:
            stored22c[r["qid"]] = (int(r["fold"]), float(r[method]))
    if set(stored22c) != {k[2] for k in keys[arm] if k[1] == ds}:
        raise Stop(f"{OOF22C} does not hold 22c's {arm} {ds} scores for exactly its rows")
    diag = json.loads(paths.certified(JSON22C).read_bytes().decode("utf-8"))
    entries = ((diag.get("diagnostics") or {}).get(method) or {}).get(f"{arm}|{ds}") or []
    best = [e.get("best_epoch") for e in entries if e.get("fold") == fold]
    return Fact(keys, {a: np.array([wrong_of[k] for k in keys[a]], dtype=bool) for a in ARMS},
                {a: [p19[k][1] for k in keys[a]] for a in ARMS}, a_f, questions, counts, stored22c,
                int(best[0]) if best and best[0] is not None else None, shas)


# ===========================================================================
# LOCK 2 - the code
# ===========================================================================

def check_code(paths: Paths, pins: Pins) -> List[str]:
    lines = [f"    scripts\\stepT12a_features.py   {T12A_SHA256[:16]}... = its pin (it pins T11b "
             f"{t12a.T11B_SHA256[:12]}...)",
             f"    scripts\\{STEP22C[0]}      {STEP22C[1][:16]}... = its pin (22c's folds, fits and "
             f"resume log)"]
    for rel, pin in pins.model_code.items():
        path = paths.repo / rel
        got = lf_sha256(path) if path.exists() else "missing"
        if got != pin:
            raise Stop(f"{rel} is not the certified code (sha256 {got[:16]}..., pinned "
                       f"{pin[:16]}...): the 23c freeze marks it PINNED, so an edit is a plan "
                       f"decision")
        lines.append(f"    {rel.replace('/', chr(92)):30} {pin[:16]}... = the certified code")
    call_hook(pins.assert_code, list(pins.model_code), "the 23c freeze")
    lines.append("    the 23c freeze: no certified object changed in "
                 + ", ".join(m.split("/")[-1] for m in pins.model_code) + " (PINNED)")
    r19 = t12a.m19c
    for arm in ARMS:
        if (Path(m22c.ROOT[arm]) != Path(r19.ROOT[arm])
                or tuple(m22c.DECODER[arm]) != tuple(r19.DECODER[arm])
                or any(m22c.SUBDIR[arm][d] != r19.SUBDIR[arm][d] for d in FACT)):
            raise Stop(f"step 22c and step 19c read {arm}'s fact-QA trajectories from different "
                       f"places or decoders")
    lines.append("    19c's and 22c's trajectory roots, folders and decoders agree")
    return lines


# ===========================================================================
# LOCK 3 - every trajectory
# ===========================================================================

def read_trace(path: Path, decoder: Sequence[int], sha: Optional[str] = None):
    """Step 22c's read_trace on one path: (status, the entropy matrix as float32 or None).
    With `sha`, the file's bytes must have that sha256 first. Never raises."""
    path = Path(path)
    if not path.exists():
        return "missing", None
    try:
        src = path
        if sha is not None:
            raw = path.read_bytes()
            if sha256_bytes(raw) != sha:
                return "sha256", None
            src = io.BytesIO(raw)
        with np.load(src, allow_pickle=False) as z:
            ent = z["entropy"]
            meta = json.loads(str(z["meta"]))
        dec = (int(meta["gen_length"]), int(meta["steps"]), int(meta["block_length"]))
    except Exception as exc:                                                # noqa: BLE001
        return f"unreadable: {type(exc).__name__}", None
    if dec != tuple(decoder):
        return f"decoder {dec}", None
    if ent.shape != (dec[1], dec[0]):
        return f"shape {ent.shape}", None
    return "ok", ent.astype(np.float32)


def read_traces(jobs: Sequence[tuple], out: np.ndarray, stored: Sequence[float],
                progress: Callable[[int], None] = lambda i: None) -> Tuple[Counter, float]:
    """jobs: (row, path, decoder, sha or None). Fills out[row] with each trace; returns the
    status counts and the largest |mean entropy - stored| over the rows read."""
    status: Counter = Counter()
    worst = 0.0

    def one(job):
        i, path, dec, sha = job
        return i, read_trace(path, dec, sha)

    with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        for n, (i, (st, ent)) in enumerate(pool.map(one, jobs), 1):
            status[st] += 1
            if st == "ok":
                out[i] = ent
                worst = max(worst, abs(float(np.mean(ent)) - float(stored[i])))
            progress(n)
    return status, worst


def lock3(paths: Paths, tq: Techqa, fact: Fact, out: Callable[[str], None] = say):
    """Every trajectory into one array per model: fact QA's rows first, then techqa's."""
    traces, n_fact, lines, bad = {}, {}, [], []
    total = sum(len(fact.keys[a]) for a in ARMS) + len(tq.keys)
    out(f"    reading {total} files, {READ_WORKERS} at a time...")
    t0 = time.time()
    seen = [0]

    def tick(_n):
        seen[0] += 1
        if seen[0] % 6000 == 0:
            out(f"    {seen[0]:6d} / {total}   [{timedelta(seconds=int(time.time() - t0))}]")

    worst = {"fact QA": 0.0, "techqa": 0.0}
    for arm in ARMS:
        dec = tuple(m22c.DECODER[arm])
        nf = len(fact.keys[arm])
        mine = [i for i, k in enumerate(tq.keys) if k[0] == arm]
        A = np.zeros((nf + len(mine), dec[1], dec[0]), dtype=np.float32)
        fjobs = [(j, paths.fact_path(arm, ds, qid), dec, None)
                 for j, (_a, ds, qid) in enumerate(fact.keys[arm])]
        st_f, w_f = read_traces(fjobs, A, fact.stored_p[arm], tick)
        stored_t = [0.0] * nf + [float(tq.rows[i]["e_all_rounds"]) for i in mine]
        tjobs = []
        for j, i in enumerate(mine):
            man = tq.manifests[arm][tq.keys[i][2]]
            tjobs.append((nf + j, Path(paths.data_dir) / man["file"], dec, man["npz_sha256"]))
        st_t, w_t = read_traces(tjobs, A, stored_t, tick)
        worst["fact QA"], worst["techqa"] = max(worst["fact QA"], w_f), max(worst["techqa"], w_t)
        lines.append(f"    {arm:6} fact QA {st_f['ok']:6d} / {nf} ok    techqa {st_t['ok']:5d} / "
                     f"{len(mine)} ok (sha256 = T8's manifest)")
        for kind, st in (("fact QA", st_f), ("techqa", st_t)):
            for s, c in sorted(st.items()):
                if s != "ok":
                    lines.append(f"             {kind}: {c:6d}  {s}")
                    bad.append(f"{arm} {kind}: {c} {s}")
        traces[arm], n_fact[arm] = A, nf
    lines.append(f"    mean entropy vs stored e_all_rounds: largest difference fact QA "
                 f"{worst['fact QA']:.2e}, techqa {worst['techqa']:.2e} nats (limit {P_TOL:g})")
    for kind, w in worst.items():
        if w > P_TOL:
            bad.append(f"{kind}: a mean entropy differs from its stored e_all_rounds by {w:.2e}")
    return traces, n_fact, lines, bad, worst


# ===========================================================================
# The cells, the folds and the jobs
# ===========================================================================

def techqa_folds(datasets: Sequence[str], wrong: Sequence[bool], k: int,
                 seed_parts: tuple) -> np.ndarray:
    """T12.D3 (A): each dataset x correct / wrong stratum, in sorted order, is permuted by one
    seeded generator and dealt round-robin, the deal running on from stratum to stratum, so
    every stratum and every fold differ by at most one row across the k folds."""
    ds = np.asarray(list(datasets))
    w = np.asarray(wrong, dtype=bool)
    rng = np.random.default_rng(list(seed_parts))
    folds = np.full(ds.size, -1, dtype=np.int64)
    offset = 0
    for d, cls in sorted({(str(a), bool(b)) for a, b in zip(ds, w)}):
        idx = np.flatnonzero((ds == d) & (w == cls))
        perm = rng.permutation(idx)
        folds[perm] = (offset + np.arange(perm.size)) % k
        offset += perm.size
    return folds


def job_seed(design: Design, method: str, ai: int, fold: Optional[int] = None) -> int:
    """T12's seeds: SEED + 20,000 + 1,000 * model + 10 * fold + method for the cross-fitted fits;
    + 500 + method for the fact-trained ones."""
    base = design.seed_base + 1000 * ai + METHODS.index(method)
    return base + (500 if fold is None else 10 * fold)


def condition_name(job: dict) -> str:
    return {"techqa": f"techqa fold {job['fold']}", "fact": "fact-trained",
            "refit": f"22c refit fold {job['fold']}"}[job["condition"]]


def build_cells(tq: Techqa, fact: Fact, traces: Dict[str, np.ndarray], design: Design):
    """22c's DATA cells: per model the techqa cell (cross-fitting), the fact cell (fact-QA rows
    train, techqa rows test, with no techqa label in it) and, for the refit's model, 22c's own
    cell, rebuilt as 22c's main() built it."""
    data: "OrderedDict" = OrderedDict()
    for ai, arm in enumerate(ARMS):
        nf = len(fact.keys[arm])
        mine = [i for i, k in enumerate(tq.keys) if k[0] == arm]
        t_keys = [tq.keys[i] for i in mine]
        y_t = np.array([is_wrong(tq.rows[i]["correct"]) for i in mine], dtype=bool)
        AF = np.concatenate([fact.a_filtered[arm], tq.a_filtered[mine]]).astype(np.float32)
        text = list(fact.questions[arm]) + [tq.questions[i] for i in mine]
        A = traces[arm]
        data[(arm, "techqa")] = dict(
            keys=t_keys, y=y_t, A=A[nf:], AF=AF[nf:], text=text[nf:],
            folds=techqa_folds([k[1] for k in t_keys], y_t, design.k_folds, (design.seed_base, ai)))
        data[(arm, "fact")] = dict(
            keys=list(fact.keys[arm]) + t_keys,
            y=np.concatenate([fact.wrong[arm], np.zeros(len(t_keys), dtype=bool)]),
            A=A, AF=AF, text=text,
            folds=np.concatenate([np.ones(nf, dtype=np.int64), np.zeros(len(t_keys), dtype=np.int64)]))
    _m, arm, ds, _fold = design.refit
    idx = np.array([i for i, k in enumerate(fact.keys[arm]) if k[1] == ds], dtype=np.int64)
    y = fact.wrong[arm][idx]
    ai22, di22 = m22c.ARMS.index(arm), m22c.DATASETS.index(ds)
    data[(arm, ds)] = dict(keys=[fact.keys[arm][i] for i in idx], y=y, A=traces[arm][idx],
                           AF=fact.a_filtered[arm][idx], text=[fact.questions[arm][i] for i in idx],
                           folds=m22c.stratified_folds(y, m22c.K_FOLDS, (config.SEED, ai22, di22)))
    for d in data.values():
        d["digest"] = m22c.cell_digest(d["y"], d["A"], d["AF"], d["text"])
    return data


def make_jobs(data, design: Design, code: str) -> List[dict]:
    jobs = []
    for method in METHODS:
        for ai, arm in enumerate(ARMS):
            for fold in range(design.k_folds):
                jobs.append(dict(method=method, arm=arm, dataset="techqa", fold=fold,
                                 seed=job_seed(design, method, ai, fold), condition="techqa"))
            jobs.append(dict(method=method, arm=arm, dataset="fact", fold=0,
                             seed=job_seed(design, method, ai), condition="fact"))
    m, arm, ds, fold = design.refit
    jobs.append(dict(method=m, arm=arm, dataset=ds, fold=fold, condition="refit",
                     seed=m22c.job_seed(m, m22c.ARMS.index(arm), m22c.DATASETS.index(ds), fold)))
    for j in jobs:
        d = data[(j["arm"], j["dataset"])]
        j["sig"] = m22c.signature(j, d["folds"], d["digest"], code)
    return jobs


def train_rows(data, job: dict) -> int:
    return int(np.sum(data[(job["arm"], job["dataset"])]["folds"] != job["fold"]))


def train(jobs: List[dict], data, paths: Paths, out: Callable[[str], None] = say):
    """22c's training loop: the log first, then every missing fit through 22c's executor, each
    finished fit appended to the log and forced to disk before the next."""
    done, stale = m22c.read_log(paths.folds_log, {j["sig"] for j in jobs})
    todo = [j for j in jobs if j["sig"] not in done]
    out(f"  TRAINING - {len(jobs)} fits (TraceDet and DynHD x 2 models: 5 techqa folds and the "
        f"fact-trained model; and 22c's refit); {len(jobs) - len(todo)} already in the log")
    if stale:
        out(f"    {stale} log line(s) from other inputs or code ignored.")
    if m22c.pool_context() is None:
        out("    this OS has no fork: fits run one at a time in this process.")
    else:
        out(f"    {m22c.N_WORKERS} worker processes, one thread each. Largest fits first.")
    todo.sort(key=lambda j: (j["method"] != "tracedet", -train_rows(data, j)))
    failed: List[dict] = []
    if todo:
        m22c.DATA.clear()
        m22c.DATA.update(data)
        paths.folds_log.parent.mkdir(parents=True, exist_ok=True)
        m22c.end_log_line(paths.folds_log)
        t0 = time.time()
        with open(paths.folds_log, "a", encoding="utf-8") as log:
            n = 0
            for job, rec in m22c.execute(todo):
                el = timedelta(seconds=int(time.time() - t0))
                if job is None:
                    out(f"          still training - {len(todo) - n} fit(s) to go   [{el}]")
                    continue
                n += 1
                if isinstance(rec, Exception):
                    failed.append(job)
                    out(f"    {n:3d} / {len(todo)}  {job['method']:<8} {job['arm']:<6} "
                        f"{condition_name(job):<20} FAILED: {type(rec).__name__}: {rec}   [{el}]")
                    continue
                log.write(json.dumps(rec) + "\n")
                log.flush()
                try:
                    os.fsync(log.fileno())
                except OSError:                                             # pragma: no cover
                    pass
                done[rec["sig"]] = rec
                out(f"    {n:3d} / {len(todo)}  {rec['method']:<8} {rec['arm']:<6} "
                    f"{condition_name(rec):<20} {rec['seconds']:7.1f}s   [{el}]")
        m22c.DATA.clear()
    if failed:
        raise Incomplete(f"{len(failed)} fit(s) failed; {sum(j['sig'] in done for j in jobs)} / "
                         f"{len(jobs)} are in the log")
    return done, stale, len(todo)


# ===========================================================================
# LOCK 4 - the scores; the refit (information)
# ===========================================================================

def lock4(jobs: List[dict], done: Dict[str, dict], data, n_fact: Dict[str, int]):
    scores = {arm: {c: np.full(len(data[(arm, "techqa")]["keys"]), np.nan) for c in SCORE_COLUMNS}
              for arm in ARMS}
    hits = {arm: {c: np.zeros(len(data[(arm, "techqa")]["keys"]), dtype=np.int64)
                  for c in SCORE_COLUMNS} for arm in ARMS}
    problems: List[str] = []
    for j in jobs:
        if j["condition"] == "refit":
            continue
        rec = done[j["sig"]]
        arm, tag = j["arm"], f"{j['method']} {j['arm']} {condition_name(j)}"
        te = np.asarray(rec["te"], dtype=np.int64)
        s = np.asarray(rec["scores"], dtype=float)
        n_t = len(data[(arm, "techqa")]["keys"])
        if j["condition"] == "techqa":
            col, idx = j["method"], te
            want = np.flatnonzero(data[(arm, "techqa")]["folds"] == j["fold"])
        else:
            col, idx = j["method"] + "_fact", te - n_fact[arm]
            want = np.arange(n_t) + n_fact[arm]
        if te.size != s.size or not np.array_equal(np.sort(te), want):
            problems.append(f"{tag}: did not score exactly its held-out rows")
            continue
        scores[arm][col][idx] = s
        hits[arm][col][idx] += 1
    saturated: "OrderedDict" = OrderedDict()
    for arm in ARMS:
        for c in SCORE_COLUMNS:
            s, h = scores[arm][c], hits[arm][c]
            if not (h == 1).all():
                problems.append(f"{c} {arm}: {int(np.sum(h != 1))} answer(s) not scored exactly once")
            if not np.isfinite(s).all() or not ((s >= 0) & (s <= 1)).all():
                problems.append(f"{c} {arm}: a score is not finite or not in [0, 1]")
            saturated[f"{c}|{arm}"] = int(np.sum((s == 0) | (s == 1)))
    return scores, problems, saturated


def refit_info(jobs: List[dict], done: Dict[str, dict], data, fact: Fact, design: Design) -> "OrderedDict":
    """T12.D7: 22c's fit refitted, against the stored scores (information, never a LOCK)."""
    j = next(x for x in jobs if x["condition"] == "refit")
    rec = done[j["sig"]]
    m, arm, ds, fold = design.refit
    d = data[(arm, ds)]
    stored_folds = np.array([fact.stored22c[k[2]][0] for k in d["keys"]], dtype=np.int64)
    te = np.asarray(rec["te"], dtype=np.int64)
    s = np.asarray(rec["scores"], dtype=float)
    stored = np.array([fact.stored22c[d["keys"][i][2]][1] for i in te], dtype=float)
    diff = float(np.max(np.abs(s - stored))) if te.size else float("nan")
    return OrderedDict([("method", m), ("arm", arm), ("dataset", ds), ("fold", fold),
                        ("rows", int(te.size)),
                        ("folds_equal_22c", bool(np.array_equal(stored_folds, d["folds"]))),
                        ("largest_abs_difference", diff), ("identical", int(np.sum(s == stored))),
                        ("best_epoch", (rec.get("diag") or {}).get("best_epoch")),
                        ("best_epoch_22c", fact.stored_best_epoch)])


# ===========================================================================
# The files
# ===========================================================================

def cell(v) -> str:
    return t12a.cell(v)


def csv_bytes(tq: Techqa, data, scores) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_KEYS)
    pos = {arm: {k: i for i, k in enumerate(data[(arm, "techqa")]["keys"])} for arm in ARMS}
    for r, k in zip(tq.rows, tq.keys):
        i = pos[k[0]][k]
        w.writerow([cell(x) for x in (k[0], k[1], k[2], r["correct"] == "True",
                                      int(data[(k[0], "techqa")]["folds"][i]))]
                   + [cell(float(scores[k[0]][c][i])) for c in SCORE_COLUMNS])
    return buf.getvalue().encode("utf-8")


def fit_rows(jobs: List[dict], done: Dict[str, dict], data) -> List["OrderedDict"]:
    out = []
    for j in jobs:
        rec = done[j["sig"]]
        out.append(OrderedDict([("method", j["method"]), ("arm", j["arm"]),
                                ("condition", j["condition"]), ("fold", j["fold"]),
                                ("seed", j["seed"]), ("train", train_rows(data, j)),
                                ("test", len(rec["te"])), ("diag", rec.get("diag")),
                                ("seconds", rec.get("seconds"))]))
    return out


def fold_summary(data, design: Design) -> "OrderedDict":
    out = OrderedDict()
    for arm in ARMS:
        d = data[(arm, "techqa")]
        f = d["folds"]
        sizes = [int(np.sum(f == k)) for k in range(design.k_folds)]
        strata = {(k[1], bool(y)) for k, y in zip(d["keys"], d["y"])}
        balanced = all(
            np.ptp([int(np.sum((f == k) & np.array([kk[1] == s[0] for kk in d["keys"]])
                               & (d["y"] == s[1]))) for k in range(design.k_folds)]) <= 1
            for s in strata)
        out[arm] = OrderedDict([("rows_per_fold", sizes), ("strata", len(strata)),
                                ("strata_within_one", bool(balanced)),
                                ("every_fold_used", bool(set(f.tolist()) == set(range(design.k_folds))))])
    return out


# ===========================================================================
# The run (Modal)
# ===========================================================================

def run_t12b(paths: Optional[Paths] = None, pins: Optional[Pins] = None,
             design: Optional[Design] = None) -> int:
    paths, pins, design = paths or Paths(), pins or Pins(), design or Design()
    banner("TraceDet and DynHD on every answer, cross-fitted and fact-trained (T12.D3, D4, D7)")
    report = paths.report(REPORT)
    t_start = time.time()
    try:
        tq = read_techqa(paths, pins, design)
        fact = read_fact(paths, pins, design)
        say("  LOCK 1 - the inputs")
        say("    T12a's files, on T12-2's sha256 (t12a.json written by the pinned T12a, naming the")
        say("    other two):")
        for name in pins.t12a_files:
            say(f"      {name:20} {tq.shas[name]}")
        say("    T12.D5 at T12-2: does not fire - no \"DynHD (unfiltered)\" row")
        for arm in ARMS:
            say(f"    T8's {arm} manifest {tq.shas[f't8_manifest_{arm}.json'][:16]}... = T8's seal "
                f"(and t12a.json's input)")
        for arm in ARMS:
            n, w = (sum(v[i] for v in tq.frame[arm].values()) for i in (0, 1))
            say(f"    {arm:6} techqa: {n} answers, {w} wrong, per dataset as T12a's frame; "
                f"table and evidence key for key")
        say("    fact QA, on the 23c freeze: " + ", ".join(FACT_FILES))
        for arm in ARMS:
            say(f"    {arm:6} " + "   ".join(f"{ds} {v[0]} ({v[1]} wrong)"
                                         for ds, v in fact.counts[arm].items())
                + f"   = 22c's certified counts; {len(fact.keys[arm])} in all")
        say("    keys and labels = 19c's; 21c's evidence on every row, finite, every question "
            "present;")
        say(f"    22c's stored {design.refit[1]} {design.refit[2]} scores on exactly its rows")
        say("    PASS")
        say("")
        say("  LOCK 2 - the code")
        for ln in check_code(paths, pins):
            say(ln)
        code = m22c.source_digest()
        say(f"    22c's resume key for the model code (sha1): {code}")
        say("    PASS")
        say("")
        say("  LOCK 3 - every trajectory: decoder, 64 x 64, mean entropy = the stored e_all_rounds")
        traces, n_fact, lines3, bad3, worst3 = lock3(paths, tq, fact)
        for ln in lines3:
            say(ln)
        if bad3:
            raise Stop("LOCK 3: " + "; ".join(bad3[:4]) + ". Nothing was trained")
        say("    PASS")
        say("")
        data = build_cells(tq, fact, traces, design)
        del traces
        gc.collect()
        folds = fold_summary(data, design)
        say(f"  THE FOLDS (T12.D3 (A)): per model, {design.k_folds} folds stratified by dataset x "
            f"correct / wrong,")
        say(f"  seeded from SEED + {design.seed_base - config.SEED}")
        for arm, v in folds.items():
            say(f"    {arm:6} rows per fold " + " ".join(str(x) for x in v["rows_per_fold"])
                + f"; {v['strata']} strata, each split within one row: "
                + ("yes" if v["strata_within_one"] else "NO"))
        if not all(v["strata_within_one"] and v["every_fold_used"] for v in folds.values()):
            raise Stop("the folds are not stratified as T12.D3 (A) says. Nothing was trained")
        say("")
        jobs = make_jobs(data, design, code)
        done, stale, trained = train(jobs, data, paths)
        say("")
        say("  THE FITS (22c's diagnostics; no AUROC)")
        say(f"    {'method':9} {'model':6} {'fit':20} {'train':>6} {'test':>6}   diagnostics"
            f"{'':26}seconds")
        fits = fit_rows(jobs, done, data)
        for f in fits:
            dg = f["diag"] or {}
            if f["method"] == "tracedet":
                txt = (f"best epoch {dg.get('best_epoch', 0):3d}, mask {dg.get('mask_mean', 0):.3f} "
                       f"({dg.get('mask_spread', 0):.3f})")
            else:
                txt = (f"best epochs ref {dg.get('epochs_reference', 0):3d} / det "
                       f"{dg.get('epochs_detector', 0):3d}")
            say(f"    {f['method']:9} {f['arm']:6} {condition_name(f):20} {f['train']:6d} "
                f"{f['test']:6d}   {txt:36} {float(f['seconds'] or 0):7.1f}")
        say("    (TraceDet: the epoch kept and its mask's mean selection probability and spread;")
        say("     DynHD: the epochs kept by its two stages)")
        say("")
        scores, bad4, saturated = lock4(jobs, done, data, n_fact)
        say("  LOCK 4 - every techqa answer: one cross-fitted and one fact-trained score per method")
        for c in SCORE_COLUMNS:
            n_all = sum(len(data[(a, "techqa")]["keys"]) for a in ARMS)
            sat = sum(saturated[f"{c}|{a}"] for a in ARMS)
            say(f"    {c:14} {n_all} scores; exactly 0 or 1 (float32 rounding, tied in AUROC): "
                f"{sat}")
        if bad4:
            for p in bad4[:8]:
                say(f"      FAIL {p}")
            raise Stop("LOCK 4: the scores are incomplete. Nothing was written")
        say("    PASS")
        say("")
        ref = refit_info(jobs, done, data, fact, design)
        say("  22c'S FIT, REFITTED (T12.D7, information; not a LOCK)")
        say(f"    {ref['method']}, {ref['arm']}, {ref['dataset']}, fold {ref['fold']}: "
            f"{ref['rows']} held-out answers; 22c's stored fold assignment: "
            + ("the same" if ref["folds_equal_22c"] else "DIFFERENT"))
        say(f"    largest |score - stored| {ref['largest_abs_difference']:.2e}; identical "
            f"{ref['identical']} of {ref['rows']}; best epoch {ref['best_epoch']} (22c: "
            f"{ref['best_epoch_22c']})")
        say("    " + ("today's container reproduces September's fit exactly"
                      if ref["largest_abs_difference"] == 0 and ref["folds_equal_22c"]
                      else "the refit differs from September's: information for T13 (the "
                           "techqa scores above are unaffected)"))
        say("")
        csv_b = csv_bytes(tq, data, scores)
        summary = OrderedDict([
            ("format", SUMMARY_FORMAT), ("design", DESIGN),
            ("inputs", OrderedDict(list(tq.shas.items()) + list(fact.shas.items()))),
            ("code", OrderedDict([("scripts/stepT12b_crossfit.py", lf_sha256(Path(__file__))),
                                  ("scripts/stepT12a_features.py", T12A_SHA256),
                                  ("scripts/" + STEP22C[0], STEP22C[1])]
                                 + list(pins.model_code.items())
                                 + [("model_source_sha1", code)])),
            ("protocol", OrderedDict([
                ("k_folds", design.k_folds), ("strata", "dataset x correct / wrong"),
                ("fold_seed", [design.seed_base, "model index"]), ("seed_base", design.seed_base),
                ("job_seed", "seed_base + 1000 * model + 10 * fold + method; fact-trained "
                             "seed_base + 1000 * model + 500 + method"),
                ("dynhd_val_frac", float(m22c.DYNHD_VAL_FRAC)),
                ("configs", "src/tracedet.py and src/dynhd_model.py DEFAULT"),
                ("job_function", "step22c_crossfit.run_job"), ("d5_fires", design.d5_fires),
                ("fact_datasets", list(FACT)), ("refit", list(design.refit))])),
            ("frame", tq.frame), ("fact_rows", fact.counts), ("folds", folds),
            ("fits", fits), ("lock4", OrderedDict([("scores_exactly_0_or_1", saturated)])),
            ("refit", ref), ("files", OrderedDict([("t12_oof_scores.csv", sha256_bytes(csv_b))])),
            ("checks", OrderedDict([("lock1", True), ("lock2", True), ("lock3", True),
                                    ("lock4", True)])),
            ("lock3_largest_difference", OrderedDict(worst3))])
        files = OrderedDict([(paths.oof_csv, csv_b),
                             (paths.summary_b, json_bytes(t6d._json_ready(summary)))])
        problems, status = t6d.write_once(files)
        if problems:
            raise Stop("; ".join(problems) + ". Nothing was written; a file once written is never "
                       "replaced")
    except (Stop, t12a.Stop, t11b.Stop, t11.Stop, t6d.Stop) as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        say("  RESULT: FAIL - nothing was written. Send this report to Claude.")
        say("=" * 78)
        save_report(report)
        return 2
    except Incomplete as exc:
        say("")
        say(f"  STATUS: INCOMPLETE - {exc}.")
        say("=" * 78)
        say("  RESULT: INCOMPLETE - run the same command again: finished fits are kept, only")
        say("  the missing ones are trained. If the same fit fails twice, send this report.")
        say("=" * 78)
        save_report(report)
        return 3
    say("  FILES (data Volume, written once)")
    for path, b in files.items():
        say(f"    {sha256_bytes(b)}  {paths.rel(path)}  ({status[path]})")
    say(f"    {paths.rel(paths.folds_log)}: the resume log ({len(jobs)} fits; {trained} trained "
        f"in this run, {len(jobs) - trained} from the log)")
    say("")
    say(f"  wall clock {(time.time() - t_start) / 60:.1f} min")
    say("  A6: no question, gold, answer, qid, mode or score is printed here; no AUROC (rule 4).")
    say("  Do NOT download or open techqa/t12/ before T11-3's seal (T12.D8).")
    say("=" * 78)
    say("  RESULT: PASS - send this report to Claude.")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# Tests - T12a's test world after a T12-2 PASS (T11b's invented items, and a
# fact-QA corner of 12 answers per cell), with 18f's table and 22c's stored
# scores made by step 22c's own functions
# ===========================================================================

SECRETS = t12a.SECRETS
# torch is never imported in this process before 22c's workers fork (as in 22c's main())
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _fake_job(job: dict) -> dict:
    """Stands in for 22c's run_job without training: every held-out row gets a score that is a
    fixed function of its row and of the fit's seed, so a test can see where each score went."""
    d = m22c.DATA[(job["arm"], job["dataset"])]
    te = np.flatnonzero(d["folds"] == job["fold"])
    scores = [((int(i) * 7919 + int(job["seed"])) % 997) / 996.0 for i in te]
    diag = (dict(best_epoch=3, mask_mean=0.25, mask_spread=0.01) if job["method"] == "tracedet"
            else dict(epochs_reference=2, epochs_detector=4))
    return dict(job, te=te.tolist(), scores=scores, diag=diag, seconds=0.5)


def _fake_nan_job(job: dict) -> dict:
    rec = _fake_job(job)
    if job["method"] == "dynhd" and job["condition"] == "fact" and job["arm"] == "dream":
        rec["scores"][0] = float("nan")
    return rec


def _fake_big_job(job: dict) -> dict:
    rec = _fake_job(job)
    if job["condition"] == "techqa" and job["fold"] == 1 and job["arm"] == "llada":
        rec["scores"][-1] = 1.5
    return rec


def _fake_wide_job(job: dict) -> dict:
    """The fact-trained fit scores one fact-QA row too."""
    rec = _fake_job(job)
    if job["condition"] == "fact" and job["method"] == "tracedet" and job["arm"] == "llada":
        rec["te"] = [0] + rec["te"][1:]
    return rec


def _fake_twice_job(job: dict) -> dict:
    """Fold 2's fit scores one row of fold 3 as well as its own."""
    rec = _fake_job(job)
    if job["condition"] == "techqa" and job["fold"] == 2 and job["method"] == "dynhd":
        d = m22c.DATA[(job["arm"], job["dataset"])]
        extra = int(np.flatnonzero(d["folds"] == 3)[0])
        rec["te"] = rec["te"] + [extra]
        rec["scores"] = rec["scores"] + [0.5]
    return rec


def _fake_fail_job(job: dict) -> dict:
    if job["method"] == "dynhd" and job["arm"] == "dream" and job.get("fold") == 2 \
            and job["condition"] == "techqa":
        raise ValueError("an invented failure")
    return _fake_job(job)


class _World:
    """T12a's test world after a T12-2 PASS, with a fact-QA corner of 12 answers per cell, and
    the two kinds of frozen file that T12b reads and T12a does not: 18f's table (in an order
    other than 19c's) and 22c's stored scores for the refit's cell, made by 22c's own code."""

    def __init__(self, case: unittest.TestCase, per_cell: int = 12):
        self.case = case
        self.a = t12a._World(case)
        t12a._fact_world(self.a.paths, per_cell=per_cell)
        assert self.a.run() == 0, self.a.report()
        p = self.a.paths
        self.paths = Paths(data_dir=p.data_dir, out_dir=p.out_dir, scripts_dir=HERE)
        self.per_cell = per_cell
        self.write_18f()
        self.write_22c()
        self.calls: List[tuple] = []
        self.pins = Pins(t12a_files=OrderedDict((n, file_sha(self.paths.t12 / n)) for n in T12A_FILES),
                         t8_manifests=OrderedDict((a, self.a.wb.w.manifest_sha[a]) for a in ARMS),
                         assert_frozen=lambda ps: self.calls.append(("frozen", [Path(x).name for x in ps])),
                         assert_code=lambda ms: self.calls.append(("code", list(ms))))
        self.keep_t12a()
        s = self.summary_a()
        self.design = Design(
            techqa_totals={a: tuple(sum(v[i] for v in s["frame"][a].values()) for i in (0, 1))
                           for a in ARMS},
            fact_expected={a: {ds: (per_cell, per_cell // 2) for ds in FACT} for a in ARMS})

    def summary_a(self) -> dict:
        return json.loads(self.paths.summary.read_text(encoding="utf-8"))

    def keep_t12a(self) -> None:
        self.t12a_bytes = {n: (self.paths.t12 / n).read_bytes() for n in T12A_FILES}

    def restore_t12a(self) -> None:
        for n, b in self.t12a_bytes.items():
            (self.paths.t12 / n).write_bytes(b)

    def edit_t12a(self, features: Optional[Callable] = None, evidence: Optional[Callable] = None,
                  summary: Optional[Callable] = None) -> Pins:
        """T12a's files with one edit, t12a.json naming the edited files, and the pins that
        follow: so only the check the edit is aimed at can fire."""
        self.restore_t12a()
        doc = json.loads(self.t12a_bytes["t12a.json"])
        if features:
            rows = list(csv.DictReader(io.StringIO(self.t12a_bytes["t12_features.csv"].decode())))
            header = list(rows[0])
            rows, header = features(rows, header)
            buf = io.StringIO()
            dw = csv.DictWriter(buf, fieldnames=header, lineterminator="\n", extrasaction="ignore")
            dw.writeheader()
            dw.writerows(rows)
            self.paths.features_csv.write_bytes(buf.getvalue().encode())
            doc["files"]["t12_features.csv"] = file_sha(self.paths.features_csv)
        if evidence:
            with np.load(io.BytesIO(self.t12a_bytes["t12_evidence.npz"]), allow_pickle=False) as z:
                arrays = OrderedDict((k, np.array(z[k])) for k in ("arm", "dataset", "qid", "question",
                                                                   "a_filtered", "a_unfiltered", "kept"))
            evidence(arrays)
            self.paths.evidence.write_bytes(t12a.npz_bytes(arrays))
            doc["files"]["t12_evidence.npz"] = file_sha(self.paths.evidence)
        if summary:
            summary(doc)
        self.paths.summary.write_bytes(json_bytes(doc))
        return replace(self.pins, t12a_files=OrderedDict((n, file_sha(self.paths.t12 / n))
                                                         for n in T12A_FILES))

    def write_18f(self) -> None:
        rows = read_table(self.paths.certified(t12a.F19C), ("arm", "dataset", "qid", "correct"))
        rng = np.random.default_rng(11)
        order = rng.permutation(len(rows))
        with open(self.paths.certified(TABLE_18F), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["arm", "dataset", "qid", "correct", "mode"])
            for i in order:
                r = rows[i]
                w.writerow([r["arm"], r["dataset"], r["qid"], r["correct"], "x"])

    def traj_root(self, arm: str) -> Path:
        return Path(self.paths.data_dir) / Path(m22c.ROOT[arm]).relative_to(config.DATA_DIR)

    def cell22c(self, arm: str = "llada", ds: str = "triviaqa") -> dict:
        """22c's cell, built as 22c's main() builds it, with 22c's own read_trace."""
        table = read_table(self.paths.certified(TABLE_18F), ("arm", "dataset", "qid", "correct"))
        keys = [(r["arm"], r["dataset"], r["qid"]) for r in table if r["arm"] == arm and r["dataset"] == ds]
        wrong = {(r["arm"], r["dataset"], r["qid"]): r["correct"].strip() == "False" for r in table}
        with np.load(self.paths.certified(t12a.E21C), allow_pickle=False) as z:
            at = {(str(a), str(d), str(q)): i for i, (a, d, q) in enumerate(zip(z["arm"], z["dataset"], z["qid"]))}
            AF = np.stack([z["a_filtered"][at[k]] for k in keys]).astype(np.float32)
            text = [str(z["question"][at[k]]) for k in keys]
        with mock.patch.dict(m22c.ROOT, {a: self.traj_root(a) for a in ARMS}):
            A = np.stack([m22c.read_trace(k)[2] for k in keys])
        y = np.array([wrong[k] for k in keys])
        ai, di = m22c.ARMS.index(arm), m22c.DATASETS.index(ds)
        return dict(keys=keys, y=y, A=A, AF=AF, text=text,
                    folds=m22c.stratified_folds(y, m22c.K_FOLDS, (config.SEED, ai, di)))

    def write_22c(self, change: Optional[Callable] = None) -> None:
        arm, ds = "llada", "triviaqa"
        d = self.cell22c(arm, ds)
        job = dict(method="tracedet", arm=arm, dataset=ds, fold=0,
                   seed=m22c.job_seed("tracedet", 0, 0, 0), sig="w")
        m22c.DATA.clear()
        m22c.DATA[(arm, ds)] = d
        try:
            if HAS_TORCH:
                out = [r for j, r in m22c.execute([job]) if j is not None]
                rec = out[0]
                assert not isinstance(rec, Exception), rec
            else:                                                           # pragma: no cover
                te = np.flatnonzero(d["folds"] == 0)
                rec = dict(job, te=te.tolist(), scores=[0.5] * te.size, diag=dict(best_epoch=1))
        finally:
            m22c.DATA.clear()
        score = np.full(len(d["keys"]), 0.5)
        score[np.asarray(rec["te"], dtype=np.int64)] = rec["scores"]
        rows = [[k[0], k[1], k[2], not y, int(f), repr(float(s)), repr(0.5)]
                for k, y, f, s in zip(d["keys"], d["y"], d["folds"], score)]
        if change:
            change(rows)
        with open(self.paths.certified(OOF22C), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["arm", "dataset", "qid", "correct", "fold", "tracedet", "dynhd"])
            w.writerows(rows)
        diag = {"tracedet": {f"{arm}|{ds}": [dict(rec["diag"], fold=k, seconds=1.0) if k == 0 else
                                             dict(best_epoch=99, fold=k, seconds=1.0) for k in range(5)]}}
        (self.paths.certified(JSON22C)).write_text(json.dumps({"diagnostics": diag}), encoding="utf-8")
        self.refit_scores = {d["keys"][i][2]: s for i, s in zip(rec["te"], rec["scores"])}
        self.refit_best = rec["diag"].get("best_epoch")

    def run(self, fake: Optional[Callable] = _fake_job, **kw) -> int:
        QUIET[0] = True
        try:
            if fake is None:
                return run_t12b(paths=self.paths, pins=kw.pop("pins", self.pins),
                                design=kw.pop("design", self.design))
            with mock.patch.object(m22c, "run_job", fake):
                return run_t12b(paths=self.paths, pins=kw.pop("pins", self.pins),
                                design=kw.pop("design", self.design))
        finally:
            QUIET[0] = False

    def report(self) -> str:
        return self.paths.report(REPORT).read_text(encoding="utf-8")

    def scores(self) -> List[dict]:
        return read_table(self.paths.oof_csv, CSV_KEYS)

    def summary(self) -> dict:
        return json.loads(self.paths.summary_b.read_text(encoding="utf-8"))

    def log(self) -> List[dict]:
        out = []
        for x in self.paths.folds_log.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(x))
            except json.JSONDecodeError:
                pass
        return out

    def techqa_rows(self) -> List[dict]:
        return t12a.read_csv_rows(self.paths.features_csv)

    def assert_nothing_written(self) -> None:
        self.case.assertFalse(self.paths.oof_csv.exists())
        self.case.assertFalse(self.paths.summary_b.exists())


class TestPins(unittest.TestCase):

    def test_pins_and_constants(self):
        self.assertEqual(lf_sha256(T12A_SCRIPT), T12A_SHA256)
        self.assertEqual(lf_sha256(HERE / STEP22C[0]), STEP22C[1])
        for rel, pin in MODEL_CODE.items():
            self.assertEqual(lf_sha256(HERE.parent / rel), pin, rel)
        self.assertEqual(list(T12A_FILES), ["t12_features.csv", "t12_evidence.npz", "t12a.json"])
        self.assertEqual(hashlib.sha256(json.dumps([T12A_FILES, T8_MANIFESTS]).encode()).hexdigest()[:16],
                         PINS_DIGEST)
        self.assertEqual([v[:8] for v in T12A_FILES.values()], ["7226999f", "8d844a91", "11f1c2d2"])
        self.assertEqual([v[:8] for v in T8_MANIFESTS.values()], ["931fd3a6", "a1e811f3"])
        self.assertEqual(TECHQA_TOTALS, {"llada": (2423, 1622), "dream": (2406, 1612)})
        self.assertEqual(SEED_BASE, config.SEED + 20000)
        self.assertEqual(REFIT, ("tracedet", "llada", "triviaqa", 0))
        self.assertIs(D5_FIRES, False)
        self.assertEqual((K_FOLDS, FACT, METHODS), (5, ("triviaqa", "hotpotqa"), ("tracedet", "dynhd")))
        d = Design()
        self.assertEqual(d.fact_expected, {"llada": {"triviaqa": (3750, 2315), "hotpotqa": (7370, 5907)},
                                           "dream": {"triviaqa": (3742, 2089), "hotpotqa": (7323, 6026)}})
        self.assertEqual(sum(v[0] for v in d.fact_expected["llada"].values()), 11120)
        self.assertEqual(sum(v[0] for v in d.fact_expected["dream"].values()), 11065)
        self.assertEqual(Pins().assert_frozen, freeze.assert_frozen)
        self.assertEqual(Pins().assert_code, freeze.assert_code_unchanged)
        self.assertEqual(P_TOL, 1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny_step.py"
            path.write_bytes(b"X = 3\r\n")
            with self.assertRaises(SystemExit):
                load_pinned("tiny_other_for_t12b", path, "0" * 64)
            self.assertEqual(load_pinned("tiny_for_t12b", path,
                                         hashlib.sha256(b"X = 3\n").hexdigest()).X, 3)
            with self.assertRaises(SystemExit):
                load_pinned("tiny_none_for_t12b", Path(tmp) / "none.py", "0" * 64)


class TestParts(unittest.TestCase):

    def test_folds(self):
        rng = np.random.default_rng(3)
        ds = [str(x) for x in rng.choice(["a", "b", "c"], 203, p=[0.5, 0.3, 0.2])]
        w = rng.random(203) < 0.66
        f = techqa_folds(ds, w, 5, (7, 0))
        self.assertEqual(set(f.tolist()), set(range(5)))
        self.assertLessEqual(np.ptp([int(np.sum(f == k)) for k in range(5)]), 1)
        for d in "abc":
            for c in (True, False):
                sel = (np.array(ds) == d) & (w == c)
                self.assertLessEqual(np.ptp([int(np.sum(sel & (f == k))) for k in range(5)]), 1)
        self.assertTrue(np.array_equal(f, techqa_folds(ds, w, 5, (7, 0))))
        self.assertFalse(np.array_equal(f, techqa_folds(ds, w, 5, (7, 1))))
        self.assertFalse(np.array_equal(f, techqa_folds(ds, w, 5, (8, 0))))
        g = techqa_folds(ds, ~w, 5, (7, 0))
        self.assertLessEqual(np.ptp([int(np.sum(g == k)) for k in range(5)]), 1)
        # the deal runs on across strata: with every stratum of one row, still one row per fold
        self.assertEqual(sorted(techqa_folds(list("abcde"), [True] * 5, 5, (1,)).tolist()), [0, 1, 2, 3, 4])

    def test_job_seeds(self):
        d = Design()
        seeds = [job_seed(d, m, ai, k) for m in METHODS for ai in range(2) for k in range(5)]
        seeds += [job_seed(d, m, ai) for m in METHODS for ai in range(2)]
        self.assertEqual(len(set(seeds)), 24)
        self.assertTrue(all(s >= config.SEED + 20000 for s in seeds))
        self.assertEqual(job_seed(d, "dynhd", 1, 4), config.SEED + 20000 + 1000 + 40 + 1)
        self.assertEqual(job_seed(d, "tracedet", 1), config.SEED + 20000 + 1000 + 500)
        old = {m22c.job_seed(m, a, di, k) for m in METHODS for a in range(2) for di in range(3)
               for k in range(5)}
        self.assertFalse(set(seeds) & old)
        self.assertEqual(max(old), config.SEED + 1241)

    def test_read_trace(self):
        w = t12a._World(self)
        man = w.wb.w.manifests["llada"]
        q = sorted(man)[0]
        path = Path(w.paths.data_dir) / man[q]["file"]
        dec = tuple(m22c.DECODER["llada"])
        st, ent = read_trace(path, dec, man[q]["npz_sha256"])
        self.assertEqual(st, "ok")
        self.assertEqual(ent.dtype, np.float32)
        traj = t12a.logging_patch.Trajectory.load(path)
        self.assertTrue(np.array_equal(ent, np.asarray(traj.entropy, dtype=np.float32)))
        self.assertEqual(read_trace(path, dec, "0" * 64), ("sha256", None))
        self.assertEqual(read_trace(path, (64, 64, 16))[0], "decoder (64, 64, 32)")
        self.assertEqual(read_trace(Path(w.paths.data_dir) / "none.npz", dec), ("missing", None))
        bad = Path(w.paths.data_dir) / "bad.npz"
        bad.write_bytes(b"not a zip")
        self.assertTrue(read_trace(bad, dec)[0].startswith("unreadable"))
        odd = Path(w.paths.data_dir) / "odd.npz"
        np.savez(odd, entropy=np.zeros((64, 32), np.float32),
                 meta=np.array(json.dumps({"gen_length": 64, "steps": 64, "block_length": 32})))
        self.assertEqual(read_trace(odd, dec)[0], "shape (64, 32)")


class TestFlow(unittest.TestCase):

    def test_pass_and_rerun(self):
        w = _World(self)
        self.assertEqual(w.run(), 0, w.report())
        rep = w.report()
        self.assertIn("RESULT: PASS", rep)
        for s in SECRETS:
            self.assertNotIn(s, rep)
        rows, trows = w.scores(), w.techqa_rows()
        for r in trows:
            self.assertNotIn(r["qid"], rep)
        self.assertEqual([(r["arm"], r["dataset"], r["qid"], r["correct"]) for r in rows],
                         [(r["arm"], r["dataset"], r["qid"], r["correct"]) for r in trows])
        with open(w.paths.oof_csv, encoding="utf-8") as fh:
            self.assertEqual(fh.readline().strip(), ",".join(CSV_KEYS))
        log = {(r["method"], r["arm"], r["condition"], r["fold"]): r for r in w.log()}
        self.assertEqual(len(log), 25)
        for r in rows:
            for c in SCORE_COLUMNS:
                if len(r[c]) > 6:
                    self.assertNotIn(r[c], rep)
        for arm in ARMS:
            mine = [r for r in rows if r["arm"] == arm]
            ds = [r["dataset"] for r in mine]
            y = [r["correct"] == "False" for r in mine]
            folds = techqa_folds(ds, y, 5, (SEED_BASE, ARMS.index(arm)))
            self.assertEqual([int(r["fold"]) for r in mine], folds.tolist())
            for m in METHODS:
                for k in range(5):
                    rec = log[(m, arm, "techqa", k)]
                    self.assertEqual(rec["seed"], job_seed(Design(), m, ARMS.index(arm), k))
                    for i, s in zip(rec["te"], rec["scores"]):
                        self.assertEqual(int(mine[i]["fold"]), k)
                        self.assertEqual(float(mine[i][m]), s)
                rec = log[(m, arm, "fact", 0)]
                nf = 2 * w.per_cell
                self.assertEqual(sorted(rec["te"]), list(range(nf, nf + len(mine))))
                for i, s in zip(rec["te"], rec["scores"]):
                    self.assertEqual(float(mine[i - nf][m + "_fact"]), s)
                self.assertEqual(rec["seed"], job_seed(Design(), m, ARMS.index(arm)))
        s = w.summary()
        self.assertEqual(s["files"]["t12_oof_scores.csv"], file_sha(w.paths.oof_csv))
        self.assertEqual(s["format"], SUMMARY_FORMAT)
        self.assertEqual(len(s["fits"]), 25)
        self.assertTrue(s["refit"]["folds_equal_22c"])
        self.assertEqual(s["refit"]["best_epoch_22c"], w.refit_best)
        self.assertIn(("code", list(MODEL_CODE)), w.calls)
        self.assertIn(("frozen", list(FACT_FILES)), w.calls)
        self.assertIn("THE FITS", rep)
        self.assertIn("0 already in the log", rep)
        self.assertIn("LOCK 4 - every techqa answer", rep)
        before = {p.name: p.read_bytes() for p in w.paths.t12.iterdir()}
        self.assertEqual(w.run(), 0, w.report())
        self.assertIn("25 already in the log", w.report())
        self.assertIn("(unchanged)", w.report())
        self.assertEqual({p.name: p.read_bytes() for p in w.paths.t12.iterdir()}, before)
        w.paths.summary_b.write_bytes(before["t12b.json"] + b" ")
        self.assertNotEqual(w.run(), 0)
        self.assertIn("already exists with DIFFERENT content", w.report())

    @unittest.skipUnless(HAS_TORCH, "needs torch")
    def test_real_fits(self):
        w = _World(self)
        self.assertEqual(w.run(fake=None), 0, w.report())
        rep = w.report()
        self.assertIn("today's container reproduces September's fit exactly", rep)
        s = w.summary()
        self.assertEqual(s["refit"]["largest_abs_difference"], 0.0)
        self.assertEqual(s["refit"]["best_epoch"], w.refit_best)
        self.assertEqual(s["refit"]["best_epoch_22c"], w.refit_best)
        rows = w.scores()
        for r in rows:
            for c in SCORE_COLUMNS:
                self.assertTrue(0.0 <= float(r[c]) <= 1.0)
        # one techqa fold and the fact-trained fit again, on cells built here from the files:
        # 22c's job function must give T12b's scores
        trows = w.techqa_rows()
        b = w.a.wb.w
        arm = "llada"
        mine = [r for r in trows if r["arm"] == arm]
        A = np.stack([np.asarray(t12a.logging_patch.Trajectory.load(
            w.paths.data_dir / b.manifests[arm][r["qid"]]["file"]).entropy, dtype=np.float32) for r in mine])
        with np.load(w.paths.evidence, allow_pickle=False) as z:
            at = {(str(a), str(q)): i for i, (a, q) in enumerate(zip(z["arm"], z["qid"]))}
            AF = np.stack([z["a_filtered"][at[(arm, r["qid"])]] for r in mine]).astype(np.float32)
            text = [str(z["question"][at[(arm, r["qid"])]]) for r in mine]
        y = np.array([r["correct"] == "False" for r in mine])
        folds = np.array([int(r["fold"]) for r in rows if r["arm"] == arm])
        cell = dict(keys=list(range(len(mine))), y=y, A=A, AF=AF, text=text, folds=folds)
        fact_keys = [k for k in read_table(w.paths.certified(TABLE_18F), ("arm",)) if k["arm"] == arm
                     and k["dataset"] in FACT]
        fk = [(r["arm"], r["dataset"], r["qid"]) for ds in FACT for r in fact_keys if r["dataset"] == ds]
        with np.load(w.paths.certified(t12a.E21C), allow_pickle=False) as z:
            at2 = {(str(a), str(d), str(q)): i for i, (a, d, q) in enumerate(zip(z["arm"], z["dataset"], z["qid"]))}
            fAF = np.stack([z["a_filtered"][at2[k]] for k in fk]).astype(np.float32)
            ftext = [str(z["question"][at2[k]]) for k in fk]
        with mock.patch.dict(m22c.ROOT, {a: w.traj_root(a) for a in ARMS}):
            fA = np.stack([m22c.read_trace(k)[2] for k in fk])
        fy = np.array([r["correct"].strip() == "False" for ds in FACT for r in fact_keys if r["dataset"] == ds])
        nf = len(fk)
        fact_cell = dict(keys=list(range(nf + len(mine))), y=np.concatenate([fy, y]),     # techqa's TRUE labels
                         A=np.concatenate([fA, A]), AF=np.concatenate([fAF, AF]), text=ftext + text,
                         folds=np.concatenate([np.ones(nf, np.int64), np.zeros(len(mine), np.int64)]))
        jobs = [dict(method="tracedet", arm=arm, dataset="tq", fold=0, seed=job_seed(Design(), "tracedet", 0, 0)),
                dict(method="dynhd", arm=arm, dataset="tq", fold=3, seed=job_seed(Design(), "dynhd", 0, 3)),
                dict(method="dynhd", arm=arm, dataset="fq", fold=0, seed=job_seed(Design(), "dynhd", 0))]
        m22c.DATA.clear()
        m22c.DATA.update({(arm, "tq"): cell, (arm, "fq"): fact_cell})
        try:
            out = {(j["method"], j["dataset"]): r for j, r in m22c.execute(jobs) if j is not None}
        finally:
            m22c.DATA.clear()
        mine_out = [r for r in rows if r["arm"] == arm]
        for (m, ds), rec in out.items():
            self.assertNotIsInstance(rec, Exception)
            col = m if ds == "tq" else m + "_fact"
            for i, sc in zip(rec["te"], rec["scores"]):
                j = i if ds == "tq" else i - nf
                self.assertEqual(float(mine_out[j][col]), sc, (m, ds))

    def test_input_checks(self):
        w = _World(self)
        cases = [
            (replace(w.pins, t12a_files=OrderedDict(w.pins.t12a_files, **{"t12a.json": "0" * 64})),
             None, "techqa/t12/t12a.json has sha256"),
            (replace(w.pins, t8_manifests=OrderedDict(w.pins.t8_manifests, dream="0" * 64)), None,
             "t12a.json was made from another T8 manifest for dream"),
            (None, replace(w.design, d5_fires=True), "T12.D5 outcome is not T12-2's"),
            (None, replace(w.design, techqa_totals=dict(w.design.techqa_totals, llada=(1, 1))),
             "t12a.json's llada frame is"),
            (None, replace(w.design, fact_expected={a: {ds: (12, 5) for ds in FACT} for a in ARMS}),
             "not 22c's certified"),
        ]
        for pins, design, msg in cases:
            kw = {}
            if pins is not None:
                kw["pins"] = pins
            if design is not None:
                kw["design"] = design
            self.assertEqual(w.run(**kw), 2, msg)
            self.assertIn(msg, w.report())
            self.assertIn("RESULT: FAIL", w.report())
            w.assert_nothing_written()
            self.assertFalse(w.paths.folds_log.exists())

        def differ(_x):
            raise SystemExit("STOPPED - certified inputs differ from the step-23c freeze")
        self.assertEqual(w.run(pins=replace(w.pins, assert_frozen=differ)), 2)
        self.assertIn("the 23c freeze: STOPPED - certified inputs differ", w.report())
        self.assertNotIn("LOCK 3", w.report())

    def test_fact_files(self):
        w = _World(self)
        p19 = w.paths.certified(t12a.F19C)
        good = p19.read_bytes()
        rows = read_table(p19, ("arm",))
        flipped = [dict(r) for r in rows]
        flipped[3]["correct"] = "True" if flipped[3]["correct"] == "False" else "False"
        with open(p19, "w", newline="", encoding="utf-8") as fh:
            dw = csv.DictWriter(fh, fieldnames=list(rows[0]))
            dw.writeheader()
            dw.writerows(flipped)
        self.assertEqual(w.run(), 2)
        self.assertIn("correct flags are not step18f_final_modes.csv's", w.report())
        lower = [dict(r) for r in rows]
        k = next(n for n, r in enumerate(lower) if r["correct"] == "False" and r["dataset"] == "hotpotqa")
        lower[k]["correct"] = "false"
        with open(p19, "w", newline="", encoding="utf-8") as fh:
            dw = csv.DictWriter(fh, fieldnames=list(rows[0]))
            dw.writeheader()
            dw.writerows(lower)
        self.assertEqual(w.run(), 2)
        self.assertIn("correct flags are not step18f_final_modes.csv's", w.report())
        p19.write_bytes(good)
        p18 = w.paths.certified(TABLE_18F)
        good18 = p18.read_bytes()
        lines = good18.decode().splitlines()
        dup = next(x for x in lines[1:] if x.split(",")[1] == "hotpotqa")
        p18.write_text("\n".join(lines + [dup]) + "\n", encoding="utf-8")
        self.assertEqual(w.run(), 2)
        self.assertIn("holds a key twice", w.report())
        p18.write_bytes(good18)
        w.write_22c(change=lambda rows: rows.pop())
        self.assertEqual(w.run(), 2)
        self.assertIn("does not hold 22c's llada triviaqa scores for exactly its rows", w.report())
        w.write_22c()
        e21 = w.paths.certified(t12a.E21C)
        with np.load(e21, allow_pickle=False) as z:
            ev = {k: z[k] for k in z.files}
        keep = np.ones(len(ev["qid"]), dtype=bool)
        keep[np.flatnonzero((ev["dataset"] == "hotpotqa") & (ev["arm"] == "dream"))[3]] = False
        np.savez_compressed(e21, **{k: v[keep] for k, v in ev.items()})
        self.assertEqual(w.run(), 2)
        self.assertIn("does not hold every TriviaQA and HotpotQA row once", w.report())
        np.savez_compressed(e21, **ev)
        i = int(np.flatnonzero((ev["dataset"] == "triviaqa") & (ev["arm"] == "llada"))[2])
        nan_ev = dict(ev, a_filtered=ev["a_filtered"].copy())
        nan_ev["a_filtered"][i, 0, 0] = np.nan
        np.savez_compressed(e21, **nan_ev)
        self.assertEqual(w.run(), 2)
        self.assertIn("an evidence row is not finite", w.report())
        blank_ev = dict(ev, question=np.array([" " if j == i else q for j, q in enumerate(ev["question"].tolist())]))
        np.savez_compressed(e21, **blank_ev)
        self.assertEqual(w.run(), 2)
        self.assertIn("step21c_dynhd_evidence.npz lacks a question", w.report())
        np.savez_compressed(e21, **ev)
        bad = [r for r in rows if not (r["arm"] == "dream" and r["dataset"] == "triviaqa"
                                       and r["qid"].endswith("_005"))]
        with open(p19, "w", newline="", encoding="utf-8") as fh:
            dw = csv.DictWriter(fh, fieldnames=list(rows[0]))
            dw.writeheader()
            dw.writerows(bad)
        self.assertEqual(w.run(), 2)
        self.assertIn("TriviaQA and HotpotQA keys are not step18f_final_modes.csv's", w.report())
        p19.write_bytes(good)
        t18 = good18.decode().splitlines()
        j = next(n for n, x in enumerate(t18) if n and x.split(",")[1] == "triviaqa")
        t18[j] = ",".join(t18[j].split(",")[:3] + ["maybe", "x"])
        p18.write_text("\n".join(t18) + "\n", encoding="utf-8")
        self.assertEqual(w.run(), 2)
        self.assertIn("holds a `correct` cell that is not True or False", w.report())
        p18.write_bytes(good18)
        j22 = w.paths.certified(JSON22C)
        jgood = j22.read_bytes()
        j22.unlink()
        self.assertEqual(w.run(), 2)
        self.assertIn("step22c_oof.json is missing in outputs/tables", w.report())
        j22.write_bytes(jgood)
        w.assert_nothing_written()
        self.assertTrue(all(c[0] != "code" for c in w.calls))
        self.assertEqual(w.run(), 0, w.report())

    def test_techqa_files(self):
        w = _World(self)
        ev = w.paths.evidence
        good = ev.read_bytes()
        with np.load(ev, allow_pickle=False) as z:
            arrays = OrderedDict((k, z[k]) for k in ("arm", "dataset", "qid", "question", "a_filtered",
                                                     "a_unfiltered", "kept"))
        arrays["qid"] = arrays["qid"][::-1].copy()
        ev.write_bytes(t12a.npz_bytes(arrays))
        pins = replace(w.pins, t12a_files=OrderedDict(w.pins.t12a_files, **{"t12_evidence.npz": file_sha(ev)}))
        self.assertEqual(w.run(pins=pins), 2)
        self.assertIn("t12a.json does not name t12_evidence.npz", w.report())
        ev.write_bytes(good)
        doc = w.summary_a()
        man = w.paths.t8_manifest("llada")
        mgood = man.read_bytes()
        mdoc = json.loads(mgood)
        mdoc["items"] = [r for r in mdoc["items"] if r["qid"] != w.techqa_rows()[0]["qid"]]
        man.write_bytes(json.dumps(mdoc).encode())
        pins = replace(w.pins, t8_manifests=OrderedDict(w.pins.t8_manifests, llada=file_sha(man)))
        doc["inputs"]["t8_manifest_llada.json"] = file_sha(man)
        sb = w.paths.summary
        sgood = sb.read_bytes()
        sb.write_bytes(json_bytes(doc))
        pins = replace(pins, t12a_files=OrderedDict(pins.t12a_files, **{"t12a.json": file_sha(sb)}))
        self.assertEqual(w.run(pins=pins), 2)
        self.assertIn("names no trajectory for an answer", w.report())
        man.write_bytes(mgood)
        sb.write_bytes(sgood)
        for edit, msg in (
                (lambda d: d.update(format="x"), "t12a.json is not T12a's summary"),
                (lambda d: d["code"].update({"scripts/stepT12a_features.py": "0" * 64}),
                 "not written by the pinned T12a"),
                (lambda d: d["d5"].update(threshold=0.25), "T12.D5 outcome is not T12-2's"),
                (lambda d: d["frame"]["dream"].popitem(), "holds no frame for every dream dataset")):
            d = json.loads(sgood)
            edit(d)
            sb.write_bytes(json_bytes(d))
            pins = replace(w.pins, t12a_files=OrderedDict(w.pins.t12a_files, **{"t12a.json": file_sha(sb)}))
            self.assertEqual(w.run(pins=pins), 2, msg)
            self.assertIn(msg, w.report())
        sb.write_bytes(sgood)
        fc = w.paths.features_csv
        fgood = fc.read_bytes()

        def yes(t):
            rows = list(csv.DictReader(io.StringIO(t)))
            rows[7]["correct"] = "Yes"
            buf = io.StringIO()
            dw = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
            dw.writeheader()
            dw.writerows(rows)
            return buf.getvalue()
        for edit, msg in ((yes, "not True or False"),
                          (lambda t: t.replace("arm,dataset", "model,dataset", 1), "columns are not T12a's")):
            fc.write_text(edit(fgood.decode()), encoding="utf-8")
            pins = replace(w.pins, t12a_files=OrderedDict(w.pins.t12a_files, **{"t12_features.csv": file_sha(fc)}))
            d = json.loads(sgood)
            d["files"]["t12_features.csv"] = file_sha(fc)
            sb.write_bytes(json_bytes(d))
            pins = replace(pins, t12a_files=OrderedDict(pins.t12a_files, **{"t12a.json": file_sha(sb)}))
            self.assertEqual(w.run(pins=pins), 2, msg)
            self.assertIn(msg, w.report())
        fc.write_bytes(fgood)
        sb.write_bytes(sgood)

        def dup(rows, header):
            return rows + [rows[2]], header

        def flip(rows, header):
            rows[4]["correct"] = "True" if rows[4]["correct"] == "False" else "False"
            return rows, header

        def extra(rows, header):
            return rows + [dict(rows[0], arm="other")], header

        def nan_p(rows, header):
            rows[9]["e_all_rounds"] = "nan"
            return rows, header

        def rev(a):
            for k in ("arm", "dataset", "qid", "question", "a_filtered", "a_unfiltered", "kept"):
                a[k] = a[k][::-1].copy()

        def nan_e(a):
            a["a_filtered"][3, 5, 1] = np.nan

        def blank(a):
            a["question"] = np.array([" " if i == 6 else q for i, q in enumerate(a["question"].tolist())])

        def fires(d):
            d["d5"]["fires"] = True
        for kw, design, msg in (
                (dict(features=dup), None, "holds a key twice"),
                (dict(features=flip), None, "not t12a.json's"),
                (dict(features=extra), None, "holds rows outside the frame"),
                (dict(features=nan_p), None, "non-finite e_all_rounds"),
                (dict(evidence=rev), None, "does not hold T12a's table's keys, in its order"),
                (dict(evidence=nan_e), None, "or a non-finite value"),
                (dict(evidence=blank), None, "t12_evidence.npz lacks a question"),
                (dict(summary=fires), replace(w.design, d5_fires=True),
                 "holds no \"DynHD (unfiltered)\" fits")):
            pins = w.edit_t12a(**kw)
            self.assertEqual(w.run(pins=pins, design=design or w.design), 2, msg)
            self.assertIn(msg, w.report())
        w.restore_t12a()
        w.paths.evidence.unlink()
        self.assertEqual(w.run(), 2)
        self.assertIn("techqa/t12/t12_evidence.npz is missing", w.report())
        w.restore_t12a()
        mp = w.paths.t8_manifest("dream")
        mgood = mp.read_bytes()
        mp.write_bytes(mgood + b" ")
        self.assertEqual(w.run(), 2)
        self.assertIn("not T8's seal", w.report())
        mdoc = json.loads(mgood)
        mdoc["format"] = "x"
        mp.write_bytes(json.dumps(mdoc).encode())
        pins = w.edit_t12a(summary=lambda d: d["inputs"].update({"t8_manifest_dream.json": file_sha(mp)}))
        pins = replace(pins, t8_manifests=OrderedDict(w.pins.t8_manifests, dream=file_sha(mp)))
        self.assertEqual(w.run(pins=pins), 2)
        self.assertIn("is not T8's manifest for dream", w.report())
        mp.unlink()
        self.assertEqual(w.run(pins=pins), 2)
        self.assertIn("t8_manifest_dream.json is missing", w.report())
        mp.write_bytes(mgood)
        w.restore_t12a()
        w.assert_nothing_written()
        self.assertEqual(w.run(), 0, w.report())

    def test_code_checks(self):
        w = _World(self)
        self.assertEqual(w.run(pins=replace(w.pins, model_code=OrderedDict(
            [("src/tracedet.py", "0" * 64), ("src/dynhd_model.py", MODEL_CODE["src/dynhd_model.py"])]))), 2)
        self.assertIn("src/tracedet.py is not the certified code", w.report())

        def refuse(_x):
            raise SystemExit("STOPPED - pre-existing code changed since the freeze: tracedet")
        self.assertEqual(w.run(pins=replace(w.pins, assert_code=refuse)), 2)
        self.assertIn("the 23c freeze: STOPPED - pre-existing code changed", w.report())
        with mock.patch.dict(m22c.SUBDIR, {"dream": dict(m22c.SUBDIR["dream"], hotpotqa="elsewhere")}):
            self.assertEqual(w.run(), 2)
        self.assertIn("read dream's fact-QA trajectories from different places", w.report())
        with mock.patch.dict(m22c.ROOT, {"llada": Path("/elsewhere")}):
            self.assertEqual(w.run(), 2)
        self.assertIn("read llada's fact-QA trajectories", w.report())
        with mock.patch.dict(m22c.DECODER, {"llada": (64, 64, 64)}):
            self.assertEqual(w.run(), 2)
        self.assertIn("read llada's fact-QA trajectories", w.report())
        w.assert_nothing_written()
        self.assertFalse(w.paths.folds_log.exists())

    def test_traces(self):
        w = _World(self)
        b = w.a.wb.w
        q = w.techqa_rows()[5]
        path = w.paths.data_dir / b.manifests[q["arm"]][q["qid"]]["file"]
        good = path.read_bytes()
        path.write_bytes(good + b"\0")
        self.assertEqual(w.run(), 2)
        rep = w.report()
        self.assertIn("techqa:      1  sha256", rep)
        self.assertIn("LOCK 3: ", rep)
        self.assertNotIn("TRAINING", rep)
        path.write_bytes(good)
        fk = read_table(w.paths.certified(TABLE_18F), ("arm",))
        r = [x for x in fk if x["arm"] == "dream" and x["dataset"] == "hotpotqa"][2]
        fpath = w.paths.fact_path("dream", "hotpotqa", r["qid"])
        fgood = fpath.read_bytes()
        traj = t12a.logging_patch.Trajectory.load(fpath)
        traj.entropy = (np.asarray(traj.entropy, dtype=np.float64) + 1e-3).astype(np.float32)
        traj.save(fpath)
        self.assertEqual(w.run(), 2)
        self.assertIn("fact QA: a mean entropy differs from its stored e_all_rounds", w.report())
        fpath.write_bytes(fgood)
        traj = t12a.logging_patch.Trajectory.load(fpath)
        traj.entropy = (np.asarray(traj.entropy, dtype=np.float64) + 5e-7).astype(np.float32)
        traj.save(fpath)
        self.assertEqual(w.run(), 0, w.report())          # within 22c's 1e-6 nats
        fpath.write_bytes(fgood)
        fpath.unlink()
        self.assertEqual(w.run(), 2)
        self.assertIn("fact QA:      1  missing", w.report())
        fpath.write_bytes(fgood)
        q0 = w.techqa_rows()[0]
        tpath = w.paths.data_dir / b.manifests[q0["arm"]][q0["qid"]]["file"]
        tgood = tpath.read_bytes()
        traj = t12a.logging_patch.Trajectory.load(tpath)
        traj.entropy = (np.asarray(traj.entropy, dtype=np.float64) + 1e-3).astype(np.float32)
        traj.save(tpath)
        with mock.patch.object(sys.modules[__name__], "read_trace",
                               lambda p, dec, sha=None: real_read(p, dec, None)):
            self.assertEqual(w.run(), 2)
        self.assertIn("techqa: a mean entropy differs", w.report())
        tpath.write_bytes(tgood)
        with mock.patch.dict(m22c.DECODER, {"dream": (64, 64, 32)}), \
                mock.patch.dict(t12a.m19c.DECODER, {"dream": (64, 64, 32)}):
            self.assertEqual(w.run(), 2)
        self.assertIn("decoder (64, 64, 64)", w.report())

    def test_lock4(self):
        for fake, msg in ((_fake_nan_job, "dynhd_fact dream: a score is not finite"),
                          (_fake_big_job, "tracedet llada: a score is not finite or not in [0, 1]"),
                          (_fake_wide_job, "tracedet llada fact-trained: did not score exactly its held-out"),
                          (_fake_twice_job, "techqa fold 2: did not score exactly its held-out rows")):
            w = _World(self)
            self.assertEqual(w.run(fake=fake), 2, msg)
            rep = w.report()
            self.assertIn(msg, rep)
            self.assertIn("LOCK 4: the scores are incomplete", rep)
            w.assert_nothing_written()
            self.assertEqual(len(w.log()), 25)

    def test_lock4_parts(self):
        data = {(a, "techqa"): dict(keys=[0, 1, 2, 3], folds=np.array([0, 1, 0, 1])) for a in ARMS}
        jobs, done = [], {}
        for m in METHODS:
            for a in ARMS:
                for k in (0, 1):
                    j = dict(method=m, arm=a, condition="techqa", fold=k, sig=f"{m}{a}{k}")
                    te = [i for i in range(4) if data[(a, "techqa")]["folds"][i] == k]
                    done[j["sig"]] = dict(te=te, scores=[0.0 if k == 0 else 1.0] * 2)
                    jobs.append(j)
                j = dict(method=m, arm=a, condition="fact", fold=0, sig=f"{m}{a}f")
                done[j["sig"]] = dict(te=[10, 11, 12, 13], scores=[0.25, 0.5, 0.75, 1.0])
                jobs.append(j)
        scores, problems, sat = lock4(jobs, done, data, {a: 10 for a in ARMS})
        self.assertEqual(problems, [])
        self.assertEqual(scores["dream"]["dynhd"].tolist(), [0.0, 1.0, 0.0, 1.0])
        self.assertEqual(scores["llada"]["tracedet_fact"].tolist(), [0.25, 0.5, 0.75, 1.0])
        self.assertEqual(sat["tracedet|llada"], 4)
        self.assertEqual(sat["tracedet_fact|dream"], 1)
        short = [j for j in jobs if j["sig"] != "tracedetdream0"]
        self.assertIn("tracedet dream: 2 answer(s) not scored exactly once",
                      lock4(short, done, data, {a: 10 for a in ARMS})[1])
        done["dynhdllada1"] = dict(te=[1, 3], scores=[0.5])
        self.assertTrue(any("dynhd llada techqa fold 1" in p for p in lock4(jobs, done, data, {a: 10 for a in ARMS})[1]))

    def test_resume(self):
        w = _World(self)
        self.assertEqual(w.run(fake=_fake_fail_job), 3)
        rep = w.report()
        self.assertIn("RESULT: INCOMPLETE", rep)
        self.assertIn("1 fit(s) failed; 24 / 25 are in the log", rep)
        self.assertIn("FAILED: ValueError: an invented failure", rep)
        w.assert_nothing_written()
        self.assertEqual(len(w.log()), 24)
        with open(w.paths.folds_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"sig": "stale", "te": []}) + "\n" + '{"sig": "cut"')
        self.assertEqual(w.run(), 0, w.report())
        rep = w.report()
        self.assertIn("24 already in the log", rep)
        self.assertIn("1 log line(s) from other inputs or code ignored", rep)
        self.assertIn("1 trained in this run, 24 from the log", rep)
        self.assertEqual(len(w.log()), 26)            # the stale line, then the retrained fit

    def test_refit_info(self):
        w = _World(self)

        def nudge(rows):
            for r in rows:
                if r[4] == 0:
                    r[5] = repr(float(r[5]) * 0.5)
                    break
        w.write_22c(change=nudge)
        self.assertEqual(w.run(), 0, w.report())
        rep = w.report()
        self.assertIn("the refit differs from September's", rep)
        s = w.summary()
        self.assertGreater(s["refit"]["largest_abs_difference"], 0)
        self.assertTrue(s["refit"]["folds_equal_22c"])
        w2 = _World(self)

        def refold(rows):
            for r in rows:
                if r[4] == 1:
                    r[4] = 2
                    break
        w2.write_22c(change=refold)
        self.assertEqual(w2.run(), 0, w2.report())
        self.assertIn("22c's stored fold assignment: DIFFERENT", w2.report())
        self.assertFalse(w2.summary()["refit"]["folds_equal_22c"])

    def test_lock3_unit(self):
        """LOCK 3 on invented files whose entropies differ row by row: every trace lands in its
        row, each stored value is its own row's, and 22c's 1e-6 nats is the limit."""
        tmp = Path(tempfile.mkdtemp(prefix="t12b_l3_"))
        try:
            paths = Paths(data_dir=tmp / "data", out_dir=tmp / "out", scripts_dir=HERE)
            rng = np.random.default_rng(9)
            fk, fp, tk, trows, tman, ents = {}, {}, [], [], {}, {}
            for arm in ARMS:
                fk[arm], fp[arm], tman[arm] = [], [], {}
                for j in range(3):
                    qid = f"tr{arm[0]}_{j}"
                    e = (rng.random((config.DENOISING_STEPS, config.GEN_LENGTH)) * (j + 1)).astype(np.float32)
                    t12a.fact_traj(arm, qid, f"q {j}?", "Paris it is", e).save(paths.fact_path(arm, "triviaqa", qid))
                    fk[arm].append((arm, "triviaqa", qid))
                    fp[arm].append(float(np.mean(e)))
                    ents[(arm, qid)] = e
                for j in range(2):
                    qid = f"tq{arm[0]}_{j}"
                    e = (rng.random((config.DENOISING_STEPS, config.GEN_LENGTH)) * (j + 2)).astype(np.float32)
                    f = paths.data_dir / "tq" / arm / f"{qid}.npz"
                    t12a.fact_traj(arm, qid, f"t {j}?", "12.5 kJ", e).save(f)
                    tman[arm][qid] = {"file": f.relative_to(paths.data_dir).as_posix(), "npz_sha256": file_sha(f)}
                    tk.append((arm, "techqa_physics", qid))
                    trows.append({"e_all_rounds": repr(float(np.mean(e)))})
                    ents[(arm, qid)] = e
            fact = Fact(fk, {a: np.zeros(3, bool) for a in ARMS}, fp, {}, {}, OrderedDict(), {}, None,
                        OrderedDict())
            tq = Techqa(trows, tk, np.zeros((4, 64, 3), np.float32), ["q"] * 4, OrderedDict(), tman,
                        OrderedDict())
            traces, n_fact, _lines3, bad, worst = lock3(paths, tq, fact, out=lambda x: None)
            self.assertEqual(bad, [])
            self.assertEqual(n_fact, {a: 3 for a in ARMS})
            for arm in ARMS:
                order = [k[2] for k in fk[arm]] + [k[2] for k in tk if k[0] == arm]
                for i, qid in enumerate(order):
                    self.assertTrue(np.array_equal(traces[arm][i], ents[(arm, qid)]), (arm, qid))
            self.assertLessEqual(max(worst.values()), 1e-6)
            swapped = [dict(r) for r in trows]
            swapped[0]["e_all_rounds"], swapped[1]["e_all_rounds"] = trows[1]["e_all_rounds"], trows[0]["e_all_rounds"]
            bad2 = lock3(paths, replace(tq, rows=swapped), fact, out=lambda x: None)[3]
            self.assertTrue(any(b.startswith("techqa: a mean entropy differs") for b in bad2), bad2)
            for bump, failed in ((3e-6, True), (5e-7, False)):
                near = dict(fp, dream=[fp["dream"][0], fp["dream"][1] + bump, fp["dream"][2]])
                bad3 = lock3(paths, tq, replace(fact, stored_p=near), out=lambda x: None)[3]
                self.assertEqual(any(b.startswith("fact QA: a mean entropy differs") for b in bad3), failed, bump)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_fold_guard(self):
        w = _World(self)
        me = sys.modules[__name__]
        with mock.patch.object(me, "techqa_folds", lambda ds, wr, k, sp: np.zeros(len(ds), dtype=np.int64)):
            self.assertEqual(w.run(), 2)
        self.assertIn("the folds are not stratified as T12.D3 (A) says", w.report())
        w.assert_nothing_written()
        self.assertFalse(w.paths.folds_log.exists())

    def test_folds_across_processes(self):
        """The folds must not depend on the process's string hashing (PYTHONHASHSEED)."""
        import subprocess
        code = ("import importlib.util, json, sys; "
                f"spec = importlib.util.spec_from_file_location('t12b_sub', {str(Path(__file__))!r}); "
                "m = importlib.util.module_from_spec(spec); sys.modules['t12b_sub'] = m; "
                "spec.loader.exec_module(m); "
                "ds = ['techqa_' + 'pcbegrm'[i % 7] for i in range(60)]; "
                "w = [(i * 7) % 3 != 0 for i in range(60)]; "
                "print(json.dumps(m.techqa_folds(ds, w, 5, (m.SEED_BASE, 1)).tolist()))")
        ds = ["techqa_" + "pcbegrm"[i % 7] for i in range(60)]
        wr = [(i * 7) % 3 != 0 for i in range(60)]
        here = techqa_folds(ds, wr, 5, (SEED_BASE, 1)).tolist()
        import os as _os
        for seed in ("1", "2"):
            env = dict(_os.environ, PYTHONHASHSEED=seed)
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                                 cwd=str(HERE.parent), timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            self.assertEqual(json.loads(out.stdout.strip().splitlines()[-1]), here)

    def test_cells(self):
        w = _World(self)
        tq = read_techqa(w.paths, w.pins, w.design)
        fact = read_fact(w.paths, w.pins, w.design)
        traces = {}
        for arm in ARMS:
            n = len(fact.keys[arm]) + sum(1 for k in tq.keys if k[0] == arm)
            traces[arm] = np.random.default_rng(ARMS.index(arm)).random((n, 64, 64)).astype(np.float32)
        data = build_cells(tq, fact, traces, w.design)
        for arm in ARMS:
            nf = len(fact.keys[arm])
            c, f = data[(arm, "techqa")], data[(arm, "fact")]
            self.assertTrue(np.shares_memory(c["A"], traces[arm]))
            self.assertTrue(np.array_equal(f["y"][nf:], np.zeros(len(c["keys"]), bool)))
            self.assertTrue(np.array_equal(f["folds"], np.r_[np.ones(nf), np.zeros(len(c["keys"]))]))
            self.assertEqual([k[1] for k in fact.keys[arm]], ["triviaqa"] * 12 + ["hotpotqa"] * 12)
            self.assertTrue(np.array_equal(c["AF"], tq.a_filtered[[i for i, k in enumerate(tq.keys) if k[0] == arm]]))
            self.assertEqual(c["text"], [tq.questions[i] for i, k in enumerate(tq.keys) if k[0] == arm])
            self.assertTrue(np.array_equal(c["A"], traces[arm][nf:]))
        # no techqa label in the fact cell: flipping every techqa label leaves it unchanged
        flipped = replace(tq, rows=[dict(r, correct="True" if r["correct"] == "False" else "False")
                                    for r in tq.rows])
        data2 = build_cells(flipped, fact, traces, w.design)
        for arm in ARMS:
            self.assertEqual(data2[(arm, "fact")]["digest"], data[(arm, "fact")]["digest"])
            self.assertNotEqual(data2[(arm, "techqa")]["digest"], data[(arm, "techqa")]["digest"])
        ref = data[("llada", "triviaqa")]
        own = w.cell22c()
        self.assertEqual(ref["keys"], own["keys"])
        self.assertTrue(np.array_equal(ref["folds"], own["folds"]))
        self.assertTrue(np.array_equal(ref["y"], own["y"]))
        jobs = make_jobs(data, w.design, "code")
        self.assertEqual(len(jobs), 25)
        self.assertEqual(len({j["sig"] for j in jobs}), 25)
        self.assertEqual([j for j in jobs if j["condition"] == "refit"][0]["seed"], config.SEED)
        self.assertEqual({j["seed"] for j in jobs if j["condition"] == "fact"},
                         {config.SEED + 20500, config.SEED + 20501, config.SEED + 21500, config.SEED + 21501})


real_read = read_trace
PINS_DIGEST = "d8f81bf9e850dcbb"         # sha256 of T12-2's and T8's pins as written above (a typo guard)


def run_tests() -> int:
    QUIET[0] = True
    try:
        suite = unittest.TestSuite()
        loader = unittest.TestLoader()
        for case in (TestPins, TestParts, TestFlow):
            suite.addTests(loader.loadTestsFromTestCase(case))
        result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    finally:
        QUIET[0] = False
    n = result.testsRun
    bad = len(result.failures) + len(result.errors)
    print(f"\n{n} tests, {bad} failures" + ("" if HAS_TORCH else " (torch missing: one test skipped)"))
    return 0 if result.wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true", help="run the tests (no data needed)")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    return run_t12b()


if __name__ == "__main__":
    sys.exit(main())
