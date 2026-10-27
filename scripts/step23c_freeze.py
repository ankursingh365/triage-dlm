#!/usr/bin/env python3
"""
Step 23c - freeze the certified Phase C-F outputs (Phase F2 begins)
===================================================================

    python scripts/step23c_freeze.py --test                       # laptop: regression tests
    modal run modal_app.py::run_cpu --script step23c_freeze.py    # Modal: BUILD, later VERIFY
    python scripts/step23c_freeze.py --code                       # laptop: code diff only

CPU only, about 5-10 minutes on Modal, most of it hashing the ~25,000
trajectories. Trains nothing and prints no new AUROC.

Why this step exists
--------------------
Phase F2 (this chat) and Phase T (the dataset chat) now extend the shared
modules that produced Phase F's numbers. The plan's rules from 2026-09-30:
certified outputs are frozen; old step scripts are not edited; a shared module
is extended, never changed in meaning, and an edit is followed by a regression
test. This step makes those rules checkable. The library is src/freeze.py;
this script builds the record once and verifies it on every later run.

Two modes, chosen by whether the manifest exists
------------------------------------------------
BUILD, the first run. LOCKs 1-4 prove that the files on the Volume are the ones
that produced the numbers in claude/phase-f-complete.md. Only then does LOCK 6
write the manifest. A failed LOCK writes nothing.

VERIFY, every later run. Every frozen file and trajectory is hashed again, and
the code is compared object by object. LOCK 2's AUROC recompute and LOCK 3's
classify() check run again with TODAY's modules. That is the regression test
for src/evaluate.py and src/label_failure_mode.py. The trajectory-based checks
(src/gold_match.py, src/features.py) arrive with step 23f, the first step that
edits those modules. src/tracedet.py, src/dynhd.py and src/dynhd_model.py are
pinned: editing them means re-running step 22c, which is a plan decision.

THE LOCKS (BUILD)
=================
  LOCK 1  inventory: the certified files later steps read are all present,
          and the outputs are counted per step (9-23; 23c onward excluded)
  LOCK 2  the certified tables:
            - the label table (18f): rows and wrong answers per arm x dataset,
              primary counts, no duplicate key, known modes
            - the score tables (19c, 21a, 22c) join it one to one, agree on
              every correct flag, are finite, folds 0-4
            - step 23's 60 primary AUROCs (2 arms x 5 detectors x 6 sets),
              recomputed from those tables, equal the stored ones (|d| <= 1e-12),
              equal src/evaluate.auroc_stratified, and round to the numbers
              published in claude/phase-f-complete.md; step 23's CSV holds 671
              rows
  LOCK 3  the code: classify() reproduces every stored wrong answer's mode
          under M3 and under M0; config's seed and decoder constants; every
          src/ module fingerprinted, with a pinned self-check of the
          fingerprint itself
  LOCK 4  the trajectories: every file hashed, none empty; every one of the
          24,579 analysed answers has its trajectory; every LLaDA hand-labelled
          item has its pilot trajectory
  CHECK 5 (information, not a gate) the Phase C caches against the sha256
          prefixes that the dataset chat's T3a rebuild reported
  LOCK 6  the manifest: written once, atomically; read back; every output
          and cache hashed again and equal; the trajectory list's digest
          equal

OUTPUTS
=======
  outputs/tables/frozen_phaseF_manifest.json       the freeze (written once)
  outputs/tables/frozen_phaseF_trajectories.jsonl  one line per frozen trajectory
  outputs/step23c_freeze.txt                       the BUILD report
  outputs/step23c_verify.txt                       the latest VERIFY report

Fetch the manifest to the laptop for --code:
  modal volume get triage-outputs tables/frozen_phaseF_manifest.json outputs\\tables\\
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
try:
    from src import config
    from src import evaluate as ev
    from src import freeze
    from src import label_failure_mode as lfm
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  The certified design - every value is quoted from steps 18f, 19a and 23
# ---------------------------------------------------------------------------
ARMS = ("llada", "dream")
DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")
PRIMARY = ("triviaqa", "hotpotqa")
EXPECTED = {                                     # (rows, wrong), step 19a
    "llada": {"triviaqa": (3750, 2315), "hotpotqa": (7370, 5907),
              "commonsenseqa": (1197, 198)},
    "dream": {"triviaqa": (3742, 2089), "hotpotqa": (7323, 6026),
              "commonsenseqa": (1197, 246)},
}
PRIMARY_COUNTS = {"llada": (1484, 308, 2898), "dream": (3164, 242, 2950)}   # L, I, correct
MODES = ("locked_in", "interleaving", "inconsistent", "echo", "degenerate")
SETS = ("all wrong",) + MODES
DETECTORS = ("P", "C", "TRE", "TraceDet", "DynHD")
K_FOLDS = 5
PER_MODE_ROWS = 671                              # step 23's CSV, run 2026-09-27
TOL = 1e-12                                      # step 23's LOCK 4 tolerance

# Phase F's published table (claude/phase-f-complete.md): AUROC x 100, one
# decimal, as step 23 printed it. Dream's single degenerate answer was not
# published, so it is checked by count only.
PUBLISHED = {
    "llada": {"correct": 2898, "cells": {
        "all wrong":    (8222, ("58.0", "71.0", "72.6", "78.2", "78.9")),
        "locked_in":    (1484, ("42.4", "57.7", "55.4", "66.0", "66.9")),
        "interleaving": (308,  ("49.5", "63.2", "64.7", "70.8", "67.9")),
        "inconsistent": (4209, ("56.6", "78.9", "77.1", "84.8", "84.7")),
        "echo":         (1866, ("67.7", "60.3", "72.9", "75.5", "77.8")),
        "degenerate":   (355,  ("97.1", "95.4", "97.6", "71.3", "75.3"))}},
    "dream": {"correct": 2950, "cells": {
        "all wrong":    (8115, ("72.0", "78.2", "82.0", "80.2", "80.5")),
        "locked_in":    (3164, ("61.8", "69.9", "71.1", "71.3", "72.1")),
        "interleaving": (242,  ("64.3", "69.4", "76.1", "69.2", "68.7")),
        "inconsistent": (4524, ("78.9", "85.6", "89.7", "87.7", "87.3")),
        "echo":         (184,  ("87.8", "49.4", "85.8", "64.3", "72.1")),
        "degenerate":   (1,    None)}},
}

CONFIG_EXPECTED = dict(SEED=20260909, RUN_TAG="g64s64b32", GEN_LENGTH=64,
                       DENOISING_STEPS=64, BLOCK_LENGTH=32)

# Trajectory layout (steps 11-13; read the same way by 18f and 22c).
TRAJ_ROOT = {"llada": f"phasec/{config.RUN_TAG}",
             "dream": f"phasec_dream/dream_g{config.GEN_LENGTH}s{config.DENOISING_STEPS}_origin"}
SUBDIR = {"llada": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa_brief"},
          "dream": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa"}}
PILOT_DIR = f"step9/{config.RUN_TAG}"            # LLaDA's hand-labelled items (S8)
PHASE_C_GENERATED = {"triviaqa": 3750, "hotpotqa": 7370, "commonsenseqa": 1197}

# The dataset chat's T3a run 2 (2026-10-03) rebuilt Phase C's two caches with
# src/data.py's own load_records on pinned Hub files and reported these sha256
# prefixes "as load_records writes them on Modal".
T3A_CACHE_SHA256 = {"triviaqa_validation_7500_20260909.json": "f17630fa248d98a1",
                    "hotpotqa_validation_15000_20260909.json": "1c4b8fe337c31b7a"}

# The certified tables later steps read. A missing one fails LOCK 1.
REQUIRED_TABLES = (
    "step18f_final_modes.csv", "step18f_hand_eval.csv", "step19a_final_modes.csv",
    "step19c_features.csv", "step21a_tre_scores.csv", "step21c_dynhd_evidence.npz",
    "step22_overall.json", "step22c_oof_scores.csv", "step22c_oof.json",
    "step22c_folds.jsonl", "step23_per_mode.csv", "step23_per_mode.json",
)
LABEL_COLUMNS = ("arm", "dataset", "qid", "correct", "mode", "mode_v1", "truncated",
                 "stable_top3", "cands_top3", "q_overlap", "copy_run",
                 "gold_ever", "gold_testable", "gold_ever_v1", "gold_testable_v1")
SOURCES = (   # (name, file, {field: column}) - as step 23 joined them
    ("step19c features", "step19c_features.csv",
     {"P": "e_all_rounds", "C": "e_content_all_rounds"}),
    ("step21a TRE", "step21a_tre_scores.csv", {"TRE": "tre"}),
    ("step22c out-of-fold", "step22c_oof_scores.csv",
     {"TraceDet": "tracedet", "DynHD": "dynhd", "fold": "fold"}),
)

# A fixed snippet and the digest its fingerprints must have on every Python
# this project runs (3.11 on Modal, 3.13 on the laptop). Pinned 2026-10-05 on
# CPython 3.11.15, 3.12.3 and 3.13.13: identical on all three.
FINGERPRINT_SNIPPET = '''
"""module docstring"""
import math
from typing import Dict
LIMIT: int = 3
CUTS = {"a": dict(s=0.63, c=3.0), "b": (1, 2.5, None)}
@staticmethod
def f(x, *args, y=2, **kw) -> Dict[str, float]:
    """doc"""
    lam = lambda z: z ** 2 if z else -z
    total = sum(v for v in (x, y) if v is not None)
    try:
        return {f"{x!r:>4}": total / LIMIT, "s": f"{{literal}} {y=}"}
    except (ZeroDivisionError, TypeError) as exc:
        raise ValueError(str(exc)) from None
class K(dict):
    """doc"""
    WIDTH = 2
    async def g(self, a, /, b, *, c=None):
        async with self as s:
            yield [i async for i in s]
    def h(self):
        match self.WIDTH:
            case 2 | 3: return {**self}
            case _: return None
'''
FINGERPRINT_PIN = "1518a40ea4617f3a4140475cdccd67c477acfcca8578a23a6cbb642a47270fc3"


# ---------------------------------------------------------------------------
#  Report plumbing
# ---------------------------------------------------------------------------
_lines: List[str] = []
QUIET = False


def say(text: str = "") -> None:
    if not QUIET:
        print(text, flush=True)
    _lines.append(text)


def rule(char: str = "=") -> None:
    say(char * 78)


def section(title: str) -> None:
    rule("-")
    say(f"  {title}")
    rule("-")


def verdict(ok: bool) -> bool:
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok


@dataclass
class Ctx:
    """Every place this step reads or writes. Tests point it at a temporary repo."""
    root: Path
    out_dir: Path
    tab_dir: Path
    traj_dir: Path
    raw_dir: Path
    src_dir: Path
    scripts_dir: Path
    expected: dict = field(default_factory=lambda: EXPECTED)
    primary_counts: dict = field(default_factory=lambda: PRIMARY_COUNTS)
    published: Optional[dict] = field(default_factory=lambda: PUBLISHED)
    per_mode_rows: Optional[int] = PER_MODE_ROWS
    required: Tuple[str, ...] = REQUIRED_TABLES
    check_config: bool = True
    workers: int = freeze.HASH_WORKERS

    @property
    def manifest(self) -> Path:
        return self.tab_dir / freeze.MANIFEST_NAME

    @property
    def traj_list(self) -> Path:
        return self.tab_dir / freeze.TRAJ_LIST_NAME

    @staticmethod
    def default() -> "Ctx":
        return Ctx(root=config.REPO_ROOT, out_dir=config.OUT_DIR, tab_dir=config.TAB_DIR,
                   traj_dir=config.TRAJ_DIR, raw_dir=config.RAW_DIR,
                   src_dir=freeze.SRC_DIR, scripts_dir=freeze.SCRIPTS_DIR)


def _read_csv(path: Path, need: Tuple[str, ...]) -> Tuple[Optional[List[dict]], str]:
    """(rows, "") or (None, reason). Validates the header; never substitutes defaults."""
    if not path.is_file():
        return None, f"{path.name} not found"
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in need if c not in (reader.fieldnames or [])]
        if missing:
            return None, f"{path.name} lacks columns {missing}"
        return list(reader), ""


def _flag(v) -> Optional[bool]:
    v = (v or "").strip()
    return True if v == "True" else False if v == "False" else None


def _float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------
#  The recompute engine (exact; equal to step 23's pair engine)
# ---------------------------------------------------------------------------
def twice_u(pos: np.ndarray, neg_sorted: np.ndarray) -> int:
    """2 x Mann-Whitney U of positives over negatives, ties counting 1/2."""
    below = np.searchsorted(neg_sorted, pos, side="left")
    below_or_equal = np.searchsorted(neg_sorted, pos, side="right")
    return int(2 * below.sum() + (below_or_equal - below).sum())


def pooled_auroc(groups: List[Tuple[np.ndarray, np.ndarray]]) -> float:
    """Pair-weighted AUROC over strata: sum of 2U over 2 x sum of pairs.

    Integer sums first and one division at the end - the arithmetic of step
    23's engine (`u.sum() / (2.0 * den)`), so the result is bit for bit its.
    """
    num = den = 0
    for pos, neg in groups:
        if len(pos) == 0 or len(neg) == 0:
            continue
        num += twice_u(np.asarray(pos, dtype=float), np.sort(np.asarray(neg, dtype=float)))
        den += len(pos) * len(neg)
    return num / (2.0 * den) if den else float("nan")


def recompute_cells(labels: dict, scores: dict, arm: str) -> dict:
    """{(detector, set): (auroc, auroc_via_evaluate, n_pos, n_neg)} on one arm's
    primary rows; a positive meets only negatives of its dataset x fold."""
    keys = [k for k in labels if k[0] == arm and k[1] in PRIMARY]
    stratum = np.array([PRIMARY.index(k[1]) * K_FOLDS + int(scores[k]["fold"]) for k in keys])
    mode = np.array([labels[k]["mode"] for k in keys])
    correct = mode == "correct"
    out = {}
    for d in DETECTORS:
        s = np.array([scores[k][d] for k in keys], dtype=float)
        for name in SETS:
            pos_mask = ~correct if name == "all wrong" else mode == name
            groups = [(s[pos_mask & (stratum == g)], s[correct & (stratum == g)])
                      for g in sorted(set(stratum.tolist()))]
            out[(d, name)] = (pooled_auroc(groups), ev.auroc_stratified(groups),
                              int(pos_mask.sum()), int(correct.sum()))
    return out


# ---------------------------------------------------------------------------
#  LOCK 1 - inventory
# ---------------------------------------------------------------------------
def lock1_inventory(ctx: Ctx, files: dict) -> bool:
    section("LOCK 1 - inventory: the certified files later steps read are present")
    names = {p.name: p for p in files["outputs"]}
    ok = True
    for name in ctx.required:
        p = names.get(name)
        good = p is not None and p.stat().st_size > 0
        ok = ok and good
        say(f"    {name:<34} {'ok' if good else 'MISSING or empty'}")
    per_step = Counter()
    for p in files["outputs"]:
        m = freeze._STEP_NAME.match(p.name)
        per_step[f"step {int(m.group(1))}" if m else "analysis"] += 1
    say("    certified outputs by plan step: "
        + ", ".join(f"{k} {v}" for k, v in sorted(per_step.items(),
                                                   key=lambda kv: (len(kv[0]), kv[0]))))
    say(f"    outputs {len(files['outputs']):,} files · data/raw caches "
        f"{len(files['raw']):,} · trajectories {len(files['trajectories']):,}")
    excluded = [t for t in freeze.EXCLUDED_TRAJECTORY_TOPS if (ctx.traj_dir / t).exists()]
    say(f"    excluded trajectory roots present: {', '.join(excluded) if excluded else 'none'}")
    ok = ok and len(files["trajectories"]) > 0
    return verdict(ok)


# ---------------------------------------------------------------------------
#  LOCK 2 - the certified tables
# ---------------------------------------------------------------------------
def lock2_tables(ctx: Ctx, title: str = "LOCK 2") -> Tuple[bool, dict]:
    section(f"{title} - the certified tables: labels, joins, step 23's 60 primary AUROCs")
    ok = True
    rows, why = _read_csv(ctx.tab_dir / "step18f_final_modes.csv", LABEL_COLUMNS)
    if rows is None:
        say(f"    {why}")
        return verdict(False), {}
    labels, bad = {}, Counter()
    for r in rows:
        key = (r["arm"], r["dataset"], r["qid"])
        if key in labels:
            bad["duplicate keys"] += 1
            continue
        if r["arm"] not in ARMS or r["dataset"] not in DATASETS:
            bad["unknown arm / dataset"] += 1
            continue
        correct, m = _flag(r["correct"]), r["mode"].strip()
        if correct is None:
            bad["unparseable correct"] += 1
            continue
        if m not in ("correct",) + MODES or r["mode_v1"].strip() not in ("correct",) + MODES:
            bad["unknown mode"] += 1
            continue
        if correct != (m == "correct"):
            bad["correct <=> mode violations"] += 1
        labels[key] = dict(correct=correct, mode=m, raw=r)
    say("    arm     dataset           rows  expected    wrong  expected")
    for arm in ARMS:
        for ds in DATASETS:
            sel = [v for k, v in labels.items() if k[0] == arm and k[1] == ds]
            got = (len(sel), sum(not v["correct"] for v in sel))
            want = tuple(ctx.expected[arm][ds])
            ok = ok and got == want
            say(f"    {arm:<7} {ds:<15} {got[0]:6d}  {want[0]:8d}   {got[1]:6d}  {want[1]:8d}"
                f"   {'ok' if got == want else 'MISMATCH'}")
    for label in ("duplicate keys", "unknown arm / dataset", "unparseable correct",
                  "unknown mode", "correct <=> mode violations"):
        say(f"    {label:<38} {bad[label]:6d}")
        ok = ok and bad[label] == 0
    for arm in ARMS:
        sel = [v for k, v in labels.items() if k[0] == arm and k[1] in PRIMARY]
        got = (sum(v["mode"] == "locked_in" for v in sel),
               sum(v["mode"] == "interleaving" for v in sel), sum(v["correct"] for v in sel))
        ok = ok and got == tuple(ctx.primary_counts[arm])
        say(f"    primary {arm:<6} locked_in / interleaving / correct  {got[0]:,} / {got[1]:,} "
            f"/ {got[2]:,}   {'= step 18f' if got == tuple(ctx.primary_counts[arm]) else 'MISMATCH'}")

    # --- the score tables join the labels one to one -----------------------------
    scores = {k: {} for k in labels}
    say(f"    {'source':<22} {'rows':>6}  {'missing':>7}  {'extra':>5}  {'dup':>3}  "
        f"{'labels differ':>13}  {'not finite':>10}")
    for name, fname, fields in SOURCES:
        data, why = _read_csv(ctx.tab_dir / fname,
                              ("arm", "dataset", "qid", "correct") + tuple(fields.values()))
        if data is None:
            say(f"    {why}")
            return verdict(False), {}
        seen, dup, extra, differ, nonfinite = set(), 0, 0, 0, 0
        for r in data:
            key = (r["arm"], r["dataset"], r["qid"])
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            if key not in labels:
                extra += 1
                continue
            differ += _flag(r["correct"]) != labels[key]["correct"]
            for f, col in fields.items():
                v = _float(r[col])
                nonfinite += not math.isfinite(v)
                scores[key][f] = v
        missing = sum(1 for k in labels if k not in seen)
        good = missing == extra == dup == differ == nonfinite == 0
        ok = ok and good
        say(f"    {name:<22} {len(data):6d}  {missing:7d}  {extra:5d}  {dup:3d}  "
            f"{differ:13d}  {nonfinite:10d}   {'ok' if good else 'FAIL'}")
    folds_ok = all(scores[k].get("fold") in {float(f) for f in range(K_FOLDS)} for k in labels)
    ok = ok and folds_ok
    say(f"    fold on every row is one of 0-{K_FOLDS - 1}: {'ok' if folds_ok else 'FAIL'}")
    if not ok:
        return verdict(False), {}

    # --- step 23's primary cells -----------------------------------------------------
    stored, why = _read_csv(ctx.tab_dir / "step23_per_mode.csv",
                            ("arm", "analysis", "group", "detector", "quantity",
                             "estimate", "n_pos", "n_neg"))
    if stored is None:
        say(f"    {why}")
        return verdict(False), {}
    if ctx.per_mode_rows is not None:
        good = len(stored) == ctx.per_mode_rows
        ok = ok and good
        say(f"    step23_per_mode.csv rows: {len(stored)} (certified {ctx.per_mode_rows})"
            f"   {'ok' if good else 'MISMATCH'}")
    lookup = {(r["arm"], r["detector"], r["quantity"]): r for r in stored
              if r["analysis"] == "primary" and r["group"] == "pooled"}
    worst_stored = worst_ev = 0.0
    cells = n_cells = n_pub = pub_ok = 0
    mismatches: List[str] = []
    recomputed: Dict[str, dict] = {}
    for arm in ARMS:
        res = recompute_cells(labels, scores, arm)
        recomputed[arm] = {}
        for d in DETECTORS:
            for name in SETS:
                auc, auc_ev, n_pos, n_neg = res[(d, name)]
                recomputed[arm][f"{d}|{name}"] = dict(auroc=auc, n_pos=n_pos, n_neg=n_neg)
                n_cells += 1
                row = lookup.get((arm, d, f"auroc:{name}"))
                if row is None:
                    mismatches.append(f"{arm} {d} {name}: no stored row")
                    continue
                st = _float(row["estimate"])
                d_st = abs(auc - st) if math.isfinite(auc) and math.isfinite(st) else \
                    (0.0 if math.isfinite(auc) == math.isfinite(st) else math.inf)
                d_ev = abs(auc - auc_ev) if math.isfinite(auc) else 0.0
                worst_stored, worst_ev = max(worst_stored, d_st), max(worst_ev, d_ev)
                same_n = (int(row["n_pos"]), int(row["n_neg"])) == (n_pos, n_neg)
                if d_st <= TOL and d_ev <= TOL and same_n:
                    cells += 1
                else:
                    mismatches.append(f"{arm} {d} {name}: recomputed {auc!r}, stored "
                                      f"{row['estimate']}, n {n_pos}/{n_neg} vs "
                                      f"{row['n_pos']}/{row['n_neg']}")
                if ctx.published is not None:
                    n_want, values = ctx.published[arm]["cells"][name]
                    n_pub += 1
                    good_n = n_pos == n_want and n_neg == ctx.published[arm]["correct"]
                    good_v = values is None or f"{100 * auc:.1f}" == values[DETECTORS.index(d)]
                    if good_n and good_v:
                        pub_ok += 1
                    else:
                        mismatches.append(f"{arm} {d} {name}: {100 * auc:.1f} (n {n_pos}) vs "
                                          f"published {values[DETECTORS.index(d)] if values else '-'}"
                                          f" (n {n_want})")
    say(f"    primary cells recomputed = stored (|d| <= {TOL:g}, same n): {cells} / {n_cells}"
        f"   largest |d| {worst_stored:.1e}")
    say(f"    recompute = src/evaluate.auroc_stratified:                largest |d| {worst_ev:.1e}")
    if ctx.published is not None:
        say(f"    = Phase F's published table (1 decimal, n):            {pub_ok} / {n_pub}")
    for m in mismatches[:12]:
        say(f"      {m}")
    ok = ok and cells == n_cells and worst_ev <= TOL \
        and (ctx.published is None or pub_ok == n_pub)
    return verdict(ok), dict(labels=labels, scores=scores, recomputed=recomputed,
                             cells_equal=f"{cells}/{n_cells}", largest_diff=worst_stored)


# ---------------------------------------------------------------------------
#  LOCK 3 - the code
# ---------------------------------------------------------------------------
def classify_check(labels: dict) -> Tuple[Counter, List[str]]:
    """classify() on every stored wrong answer, under M3 (`mode`) and M0 (`mode_v1`)."""
    bad, examples = Counter(), []
    for key, v in labels.items():
        if v["correct"]:
            continue
        r = v["raw"]
        for label, ge, gt in (("mode", "gold_ever", "gold_testable"),
                              ("mode_v1", "gold_ever_v1", "gold_testable_v1")):
            row = {k: _float(r[k]) for k in lfm.NUMERIC}
            row.update(truncated=_flag(r["truncated"]), gold_ever=_flag(r[ge]),
                       gold_testable=_flag(r[gt]))
            if None in (row["truncated"], row["gold_ever"], row["gold_testable"]):
                bad[f"{label}: unparseable flag"] += 1
                continue
            got = lfm.classify(row, key[0])
            if got != r[label].strip():
                bad[label] += 1
                if len(examples) < 5:
                    examples.append(f"{key}: {label} stored {r[label]!r}, classify() {got!r}")
    return bad, examples


def fingerprint_pin() -> str:
    """Digest of FINGERPRINT_SNIPPET's fingerprints (pinned in this file)."""
    return hashlib.sha256(json.dumps(freeze.fingerprint_source(FINGERPRINT_SNIPPET),
                                            sort_keys=True).encode()).hexdigest()


def lock3_code(ctx: Ctx, tables: dict, title: str = "LOCK 3",
               record: bool = True) -> Tuple[bool, dict]:
    section(f"{title} - the code: classify() reproduces every stored mode; constants; fingerprints")
    ok = True
    bad, examples = classify_check(tables["labels"])
    n_wrong = sum(not v["correct"] for v in tables["labels"].values())
    say(f"    wrong answers checked: {n_wrong:,} (M3 mode and M0 mode_v1)")
    for label in ("mode", "mode_v1", "mode: unparseable flag", "mode_v1: unparseable flag"):
        say(f"    classify() != stored {label:<28} {bad[label]:6d}")
    for e in examples:
        say(f"      {e}")
    ok = ok and sum(bad.values()) == 0
    if ctx.check_config:
        for name, want in CONFIG_EXPECTED.items():
            got = getattr(config, name, None)
            ok = ok and got == want
            say(f"    config.{name:<16} {got!r:<14} {'ok' if got == want else 'CHANGED, was ' + repr(want)}")
    pin = fingerprint_pin()
    pin_ok = pin == FINGERPRINT_PIN
    ok = ok and pin_ok
    say(f"    fingerprint self-check on Python {platform.python_version()}: "
        f"{'= pinned digest' if pin_ok else 'DIFFERS from the pin: ' + pin[:16]}")
    code = {}
    if record:
        code = freeze.code_record(ctx.src_dir, ctx.scripts_dir, ctx.root)
        say(f"    src/ modules fingerprinted: {len(code['src'])}; certified step scripts "
            f"hashed: {len(code['scripts'])}")
        for name, rec in code["src"].items():
            dep = freeze.depends_on(name)
            tag = ("PINNED" if str(dep["check"]).startswith("PINNED") else
                   "unmapped" if str(dep["check"]).startswith("UNMAPPED") else
                   "Phase T" if name.startswith("src/techqa") else "mapped")
            err = f"  PARSE ERROR {rec['error']}" if "error" in rec else ""
            say(f"      {name:<34} {len(rec['objects']):4d} objects  {tag}{err}")
            ok = ok and not err
    return verdict(ok), code


# ---------------------------------------------------------------------------
#  LOCK 4 - the trajectories
# ---------------------------------------------------------------------------
def lock4_trajectories(ctx: Ctx, files: dict, tables: dict) -> Tuple[bool, dict]:
    section("LOCK 4 - the trajectories: hashed; every analysed answer and hand item has one")
    paths = files["trajectories"]
    t0 = time.time()

    def progress(i, n):
        say(f"      {i:6,d} / {n:,} hashed   [{time.time() - t0:5.0f} s]")

    hashed = freeze.hash_files(paths, ctx.workers, progress)
    entries = [(freeze.rel(p, ctx.root), hashed[p][0], hashed[p][1]) for p in paths]
    names = {e[0] for e in entries}
    empty = [e[0] for e in entries if e[2] == 0]
    base = freeze.rel(ctx.traj_dir, ctx.root)
    missing_rows = [k for k in tables["labels"]
                    if f"{base}/{TRAJ_ROOT[k[0]]}/{SUBDIR[k[0]][k[1]]}/{k[2]}.npz" not in names]
    hand, why = _read_csv(ctx.tab_dir / "step18f_hand_eval.csv", ("arm", "dataset", "qid"))
    ok = hand is not None
    pilot_missing = [] if hand is None else [
        (r["dataset"], r["qid"]) for r in hand if r["arm"] == "llada"
        and f"{base}/{PILOT_DIR}/{r['dataset']}_{r['qid']}.npz" not in names]
    n_hand = 0 if hand is None else sum(r["arm"] == "llada" for r in hand)
    dirs = defaultdict(list)
    for name, sha, size in entries:
        dirs[name.rsplit("/", 1)[0]].append((name, sha, size))
    dir_summary = {d: dict(files=len(v), bytes=sum(x[2] for x in v),
                           digest=freeze.tree_digest((x[0], x[1]) for x in v))
                   for d, v in sorted(dirs.items())}
    say(f"    files hashed: {len(entries):,} in {time.time() - t0:.0f} s; "
        f"{sum(e[2] for e in entries) / 2**30:.2f} GiB; folders {len(dir_summary)}")
    say(f"    empty files: {len(empty)}")
    say(f"    analysed answers without a trajectory: {len(missing_rows)} of {len(tables['labels']):,}")
    for k in missing_rows[:5]:
        say(f"      {k}")
    say(f"    LLaDA hand-labelled items without a pilot trajectory: {len(pilot_missing)} of {n_hand}"
        + ("" if hand is not None else f"   ({why})"))
    say("    Phase C folders (information: files on disk vs questions generated):")
    for arm in ARMS:
        for ds in DATASETS:
            d = f"{TRAJ_ROOT[arm]}/{SUBDIR[arm][ds]}"
            n = dir_summary.get(f"{base}/{d}", {}).get("files", 0)
            want = PHASE_C_GENERATED[ds]
            say(f"      {d:<52} {n:6,d}   {'= generated' if n == want else f'generated {want:,}'}")
    ok = ok and not empty and not missing_rows and not pilot_missing and len(entries) > 0
    return verdict(ok), dict(entries=entries, dirs=dir_summary)


# ---------------------------------------------------------------------------
#  CHECK 5 - the Phase C caches against T3a's rebuild (information)
# ---------------------------------------------------------------------------
def check5_caches(ctx: Ctx, raw_records: dict) -> dict:
    section("CHECK 5 (information, not a gate) - Phase C caches vs the dataset chat's T3a rebuild")
    base = freeze.rel(ctx.raw_dir, ctx.root)
    out = {}
    for name, prefix in T3A_CACHE_SHA256.items():
        rec = raw_records.get(f"{base}/{name}")
        if rec is None:
            status = "absent from data/raw"
        elif rec["sha256"].startswith(prefix):
            status = "= T3a rebuild"
        else:
            status = f"DIFFERS: {rec['sha256'][:16]} vs T3a {prefix}"
        out[name] = status
        say(f"    {name:<44} {status}")
    say("    A difference does not touch Phase F; it would mean T3a's D11 reference")
    say("    was measured on a different rebuild, and is reported to the dataset chat.")
    say("")
    return out


# ---------------------------------------------------------------------------
#  BUILD
# ---------------------------------------------------------------------------
def build(ctx: Ctx) -> int:
    rule()
    say("  TRIAGE - Step 23c: freeze the certified Phase C-F outputs   [BUILD]")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}   Python {platform.python_version()}")
    rule()
    say("")
    say("  No manifest exists, so this run builds it. LOCKs 1-4 prove the files on the")
    say("  Volume produced Phase F's published numbers; only then is anything written.")
    say("")
    files = freeze.discover(ctx.out_dir, ctx.raw_dir, ctx.traj_dir)
    if not lock1_inventory(ctx, files):
        return stop("LOCK 1 FAILED. A certified table is missing; nothing frozen.")
    ok2, tables = lock2_tables(ctx)
    if not ok2:
        return stop("LOCK 2 FAILED. These are not the certified tables; nothing frozen.")
    ok3, code = lock3_code(ctx, tables)
    if not ok3:
        return stop("LOCK 3 FAILED. The code does not reproduce the certified labels; nothing frozen.")
    ok4, traj = lock4_trajectories(ctx, files, tables)
    if not ok4:
        return stop("LOCK 4 FAILED. The trajectories are incomplete; nothing frozen.")
    out_records = freeze.file_records(files["outputs"], ctx.root, ctx.workers)
    raw_records = freeze.file_records(files["raw"], ctx.root, ctx.workers, with_rows=False)
    caches = check5_caches(ctx, raw_records)

    section("LOCK 6 - the manifest: written once, read back, every file hashed again")
    list_rel = freeze.rel(ctx.traj_list, ctx.root)
    lines = [json.dumps({"path": n, "sha256": s, "bytes": b}, sort_keys=True)
             for n, s, b in traj["entries"]]
    freeze.write_lines_atomic(ctx.traj_list, lines, overwrite=True)  # the manifest is the commit point
    manifest = {
        "schema": freeze.SCHEMA_VERSION, "frozen_by": freeze.FREEZE_STEP,
        "created_utc": freeze.now_utc(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__},
        "rule": "Certified outputs never change. Pre-existing code changes need regression "
                "evidence (DEPENDS). Paths are relative to the repo root.",
        "outputs": out_records, "raw_caches": raw_records,
        "trajectories": {"count": len(traj["entries"]),
                         "bytes": sum(e[2] for e in traj["entries"]),
                         "digest": freeze.tree_digest((e[0], e[1]) for e in traj["entries"]),
                         "dirs": traj["dirs"], "list": list_rel,
                         "list_sha256": freeze.sha256_file(ctx.traj_list)[0],
                         "excluded_tops": list(freeze.EXCLUDED_TRAJECTORY_TOPS)},
        "code": code,
        "depends": freeze.DEPENDS,
        "certified_checks": {"primary_cells_equal": tables["cells_equal"],
                             "largest_diff": tables["largest_diff"],
                             "recomputed": tables["recomputed"],
                             "phase_c_caches_vs_t3a": caches},
        "history": [{"utc": freeze.now_utc(), "event": "built by step 23c"}],
    }
    try:
        freeze.write_json_atomic(ctx.manifest, manifest, overwrite=False)
    except FileExistsError as exc:
        say(f"    {exc}")
        return stop("LOCK 6 FAILED. A manifest appeared during the run; nothing overwritten.")
    back = freeze.load_manifest(ctx.manifest)
    problems = freeze.verify_files({**back["outputs"], **back["raw_caches"]}, ctx.root,
                                   workers=ctx.workers)
    list_ok = freeze.sha256_file(ctx.traj_list)[0] == back["trajectories"]["list_sha256"] \
        and len(freeze.read_trajectory_list(ctx.traj_list)) == back["trajectories"]["count"]
    say(f"    manifest: {freeze.rel(ctx.manifest, ctx.root)}")
    say(f"      outputs {len(back['outputs']):,} · caches {len(back['raw_caches']):,} · "
        f"trajectories {back['trajectories']['count']:,} · src modules {len(back['code']['src'])}")
    say(f"    re-hashed outputs and caches that differ: {len(problems)}")
    say(f"    trajectory list read back, digest and count equal: {'ok' if list_ok else 'FAIL'}")
    if not verdict(not problems and list_ok):
        return stop("LOCK 6 FAILED. The written record does not read back.")
    rule()
    say("  STEP 23c BUILD COMPLETE. Phase C-F outputs are frozen.")
    say("")
    say("  Run the same command once more: it must say VERIFY ... PASS.")
    say("  Then: step 23d - human kappa with the labmate, and the two owed audits.")
    rule()
    return 0


# ---------------------------------------------------------------------------
#  VERIFY
# ---------------------------------------------------------------------------
def verify(ctx: Ctx) -> Tuple[int, str]:
    rule()
    say("  TRIAGE - Step 23c: verify the freeze   [VERIFY]")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}   Python {platform.python_version()}")
    rule()
    say("")
    manifest = freeze.load_manifest(ctx.manifest)
    say(f"  manifest built {manifest['created_utc']} on Python {manifest['environment']['python']}")
    say("")
    fail = False

    section("V1 - outputs and caches: every frozen file present and unchanged")
    records = {**manifest["outputs"], **manifest["raw_caches"]}
    problems = freeze.verify_files(records, ctx.root, workers=ctx.workers)
    for name, why in problems[:20]:
        say(f"    {name}: {why}")
    now_out = {freeze.rel(p, ctx.root) for p in freeze.discover_outputs(ctx.out_dir)}
    new_names = sorted(now_out - set(manifest["outputs"]))
    say(f"    frozen files checked: {len(records):,}; missing or changed: {len(problems)}")
    if new_names:
        say(f"    WARNING - new files carrying a certified step name ({len(new_names)}): "
            + ", ".join(n.rsplit('/', 1)[-1] for n in new_names[:6]))
        say("      a new step writes under its own step number (23c onward, T*)")
    fail |= not verdict(not problems)

    section("V2 - trajectories: every frozen file unchanged, none added to a frozen folder")
    t0 = time.time()
    tp, new_folders = freeze.verify_trajectories(
        manifest, ctx.root, ctx.traj_dir, ctx.traj_list, ctx.workers,
        lambda i, n: say(f"      {i:6,d} / {n:,} hashed   [{time.time() - t0:5.0f} s]"))
    for name, why in tp[:20]:
        say(f"    {name}: {why}")
    say(f"    frozen trajectories: {manifest['trajectories']['count']:,}; problems: {len(tp)}")
    for folder, n in sorted(new_folders.items()):
        say(f"    new folder (information): {folder} ({n} files)")
    fail |= not verdict(not tp)

    attention = False
    if not fail:
        ok2, tables = lock2_tables(ctx, title="V3")
        fail |= not ok2
        if ok2:
            ok3, _ = lock3_code(ctx, tables, title="V4", record=False)
            fail |= not ok3
    section("V5 - code: today's src/ against the fingerprints recorded at the freeze")
    report = freeze.diff_code(manifest, ctx.src_dir, ctx.scripts_dir, ctx.root)
    for line in freeze.format_code_diff(report):
        say(line)
    needs = freeze.needs_evidence(report)
    if needs:
        attention = True
        say("    ATTENTION - pre-existing code changed in: " + ", ".join(needs))
        say("      V3 and V4 above are the regression evidence for evaluate.py and")
        say("      label_failure_mode.py; any other module needs its 'needs' check.")
    say("")
    status = "FAIL" if fail else ("ATTENTION" if attention else "PASS")
    rule()
    say(f"  STEP 23c VERIFY: {status}")
    if status == "PASS":
        say("  Every certified output, cache and trajectory is unchanged, and no code that")
        say("  existed at the freeze has changed.")
    rule()
    return (1 if fail else 0), status


def stop(message: str) -> int:
    say("")
    rule()
    say(f"  {message}")
    rule()
    return 1


def code_only(ctx: Ctx) -> int:
    """--code: compare the laptop's src/ with a downloaded manifest."""
    manifest = freeze.load_manifest(ctx.manifest)
    rule()
    say("  TRIAGE - Step 23c: code diff against the freeze   [--code]")
    rule()
    report = freeze.diff_code(manifest, ctx.src_dir, ctx.scripts_dir, ctx.root)
    for line in freeze.format_code_diff(report):
        say(line)
    needs = freeze.needs_evidence(report)
    say("")
    say("  ATTENTION - pre-existing code changed in: " + ", ".join(needs) if needs
        else "  No code that existed at the freeze has changed.")
    return 1 if needs else 0


# ---------------------------------------------------------------------------
#  Regression tests (no data needed)
# ---------------------------------------------------------------------------
_SAMPLE_MODULE = '''"""A module."""
import os
THRESH = 0.5

def a(x):
    """doc a"""
    return x + 1  # comment

def b(y):
    return y * 2

class C:
    WIDTH = 3
    def m(self):
        return self.WIDTH
'''


def _synthetic_repo(tmp: Path, seed: int = 7, n: int = 60) -> Ctx:
    """A miniature repo whose tables obey every certified relation."""
    rng = np.random.default_rng(seed)
    root = tmp / "repo"
    out, tab = root / "outputs", root / "outputs" / "tables"
    traj, raw = root / "data" / "trajectories", root / "data" / "raw"
    src, scripts = root / "src", root / "scripts"
    for d in (tab, traj, raw, src, scripts):
        d.mkdir(parents=True, exist_ok=True)
    (src / "mod_a.py").write_text(_SAMPLE_MODULE, encoding="utf-8")
    (scripts / "step18f_gold_matcher.py").write_text("print('certified')\n", encoding="utf-8")
    labels, feats, tre, oof = [], [], [], []
    expected, primary = {}, {}
    for arm in ARMS:
        expected[arm] = {}
        for ds in DATASETS:
            nrow = n + (5 if ds == "commonsenseqa" else 0)
            wrong_n = 0
            for i in range(nrow):
                qid = f"{ds[:2]}{i:04d}"
                correct = rng.random() < 0.35
                r = dict(arm=arm, dataset=ds, qid=qid, correct=str(correct))
                meas = dict(stable_top3=round(float(rng.random()), 4),
                            cands_top3=round(float(rng.uniform(1, 6)), 3),
                            q_overlap=round(float(rng.random()) * 0.9, 3),
                            copy_run=int(rng.integers(0, 9)))
                flags = dict(truncated=bool(rng.random() < 0.05),
                             gold_ever=bool(rng.random() < 0.15), gold_testable=bool(rng.random() < 0.9))
                v1 = dict(gold_ever=bool(rng.random() < 0.1), gold_testable=flags["gold_testable"])
                if correct:
                    r.update(mode="correct", mode_v1="correct")
                else:
                    wrong_n += 1
                    r["mode"] = lfm.classify({**meas, **flags}, arm)
                    r["mode_v1"] = lfm.classify({**meas, **flags, **v1}, arm)
                r.update({k: repr(v) if isinstance(v, float) else str(v) for k, v in meas.items()})
                r.update(truncated=str(flags["truncated"]), gold_ever=str(flags["gold_ever"]),
                         gold_testable=str(flags["gold_testable"]),
                         gold_ever_v1=str(v1["gold_ever"]), gold_testable_v1=str(v1["gold_testable"]),
                         int_untested="", lenient_correct="")
                labels.append(r)
                base = dict(arm=arm, dataset=ds, qid=qid, correct=str(correct))
                feats.append({**base, "e_all_rounds": repr(float(rng.normal())),
                              "e_content_all_rounds": repr(float(rng.normal(0.3 * (not correct))))})
                tre.append({**base, "tre": repr(float(rng.normal()))})
                oof.append({**base, "fold": str(int(rng.integers(0, K_FOLDS))),
                            "tracedet": repr(float(rng.random())), "dynhd": repr(float(rng.random()))})
                f = traj / TRAJ_ROOT[arm] / SUBDIR[arm][ds] / f"{qid}.npz"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(rng.bytes(64))
            expected[arm][ds] = (nrow, wrong_n)

    def write(name, rows):
        with open(tab / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write("step18f_final_modes.csv", labels)
    write("step19c_features.csv", feats)
    write("step21a_tre_scores.csv", tre)
    write("step22c_oof_scores.csv", oof)
    ctx = Ctx(root=root, out_dir=out, tab_dir=tab, traj_dir=traj, raw_dir=raw, src_dir=src,
              scripts_dir=scripts, expected=expected, primary_counts={}, published=None,
              per_mode_rows=None, check_config=False, workers=4,
              required=("step18f_final_modes.csv", "step23_per_mode.csv", "step18f_hand_eval.csv"))
    lab = {(r["arm"], r["dataset"], r["qid"]): dict(mode=r["mode"]) for r in labels}
    sc = {}
    for rows_, cols in ((feats, {"P": "e_all_rounds", "C": "e_content_all_rounds"}),
                        (tre, {"TRE": "tre"}),
                        (oof, {"TraceDet": "tracedet", "DynHD": "dynhd", "fold": "fold"})):
        for r in rows_:
            sc.setdefault((r["arm"], r["dataset"], r["qid"]), {}).update(
                {f: float(r[c]) for f, c in cols.items()})
    per_mode = []
    for arm in ARMS:
        sel = [v for k, v in lab.items() if k[0] == arm and k[1] in PRIMARY]
        primary[arm] = (sum(v["mode"] == "locked_in" for v in sel),
                        sum(v["mode"] == "interleaving" for v in sel),
                        sum(v["mode"] == "correct" for v in sel))
        for (d, name), (auc, _, npos, nneg) in recompute_cells(lab, sc, arm).items():
            per_mode.append(dict(arm=arm, analysis="primary", group="pooled", detector=d,
                                 quantity=f"auroc:{name}", estimate=repr(float(auc)),
                                 ci_lo="0.1", ci_hi="0.9", n_pos=str(npos), n_neg=str(nneg),
                                 p="", p_holm=""))
    per_mode.append(dict(arm="llada", analysis="S7", group="pooled", detector="P",
                         quantity="auroc:locked_in", estimate="0.5", ci_lo="", ci_hi="",
                         n_pos="", n_neg="", p="", p_holm=""))
    write("step23_per_mode.csv", per_mode)
    ctx.primary_counts = primary
    hand = [dict(arm="llada", n="1", dataset="triviaqa", qid="tr0001", consensus="L", excluded=""),
            dict(arm="dream", n="2", dataset="hotpotqa", qid="ho0002", consensus="I", excluded="")]
    write("step18f_hand_eval.csv", hand)
    pilot = traj / PILOT_DIR / "triviaqa_tr0001.npz"
    pilot.parent.mkdir(parents=True, exist_ok=True)
    pilot.write_bytes(b"pilot")
    (out / "step18f_gold_matcher.txt").write_text("report\n", encoding="utf-8")
    (out / "stepT3b_build.txt").write_text("not certified\n", encoding="utf-8")
    (raw / "triviaqa_validation_7500_20260909.json").write_text("[]\n", encoding="utf-8")
    return ctx


def _quiet_capture(fn, *args):
    """Run a BUILD / VERIFY function without printing: (result, report lines)."""
    global QUIET
    QUIET, saved = True, len(_lines)
    try:
        result = fn(*args)
        return result, list(_lines[saved:])
    finally:
        QUIET = False
        del _lines[saved:]


def _quiet_run(fn, *args):
    """Run a BUILD / VERIFY function without printing; returns its result."""
    return _quiet_capture(fn, *args)[0]


def _test() -> None:
    passed = failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        passed += bool(cond)
        failed += not cond
        print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not cond else ""))

    print("Step 23c regression tests")
    # --- names ----------------------------------------------------------------------
    yes = ["step9_base_rate.txt", "step10c_answer_key.csv", "step18f_final_modes.csv",
           "step23_per_mode.json", "step23b_x.csv", "step12c_final_modes.csv",
           "analysis_power_and_supply.txt", "step2c_block_fill.txt"]
    no = ["step23c_freeze.txt", "step23h_table.csv", "stepT3b_build.txt", "step24_index.txt",
          "frozen_phaseF_manifest.json", "step123_x.txt", ".step9_hidden", "readme.md"]
    check("certified names: steps 9-23 in, 23c+/T*/24+/manifest out",
          all(freeze.is_certified_name(x) for x in yes)
          and not any(freeze.is_certified_name(x) for x in no),
          str([x for x in yes if not freeze.is_certified_name(x)]
              + [x for x in no if freeze.is_certified_name(x)]))
    # --- fingerprints -------------------------------------------------------------
    base = freeze.fingerprint_source(_SAMPLE_MODULE)
    text_only = _SAMPLE_MODULE.replace('"""doc a"""', '"""a new docstring"""') \
        .replace("# comment", "# another comment").replace("\n\ndef b", "\n\n\n# note\ndef b")
    reordered = _SAMPLE_MODULE.replace("def a(x):\n    \"\"\"doc a\"\"\"\n    return x + 1  # comment\n\n", "") \
        + "\ndef a(x):\n    return x + 1\n"
    check("docstrings, comments, blank lines and order are not code",
          freeze.fingerprint_source(text_only) == base
          and freeze.fingerprint_source(reordered)["objects"] == base["objects"])
    check("an edited function body is a change",
          freeze.fingerprint_source(_SAMPLE_MODULE.replace("x + 1", "x + 2"))["objects"]["def a"]
          != base["objects"]["def a"])
    pin = fingerprint_pin()
    check("fingerprint digest equals the pin (Python version independence)",
          pin == FINGERPRINT_PIN, f"got {pin}")
    # --- diff_code ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "scripts").mkdir()
        (root / "src" / "mod_a.py").write_text(_SAMPLE_MODULE, encoding="utf-8")
        (root / "src" / "mod_b.py").write_text("X = 1\n", encoding="utf-8")
        (root / "scripts" / "step18f_x.py").write_text("print(1)\n", encoding="utf-8")
        manifest = {"code": freeze.code_record(root / "src", root / "scripts", root)}
        edited = (_SAMPLE_MODULE.replace("return y * 2", "return y * 3")
                  .replace("return self.WIDTH", "return self.WIDTH + 1")
                  .replace("THRESH = 0.5", "THRESH = 0.5\nEXTRA = 1")
                  + "\ndef added(z):\n    return z\n")
        (root / "src" / "mod_a.py").write_text(edited, encoding="utf-8")
        (root / "src" / "mod_b.py").unlink()
        (root / "src" / "mod_c.py").write_text("Y = 2\n", encoding="utf-8")
        (root / "scripts" / "step18f_x.py").write_text("print(2)\n", encoding="utf-8")
        rep = freeze.diff_code(manifest, root / "src", root / "scripts", root)
        a = rep["modules"]["src/mod_a.py"]
        check("diff_code sorts changed / added / removed modules and objects",
              a["status"] == "changed" and a["changed"] == ["def C.m", "def b"]
              and a["added"] == ["= EXTRA", "def added"] and a["removed"] == []
              and rep["modules"]["src/mod_b.py"]["status"] == "removed module"
              and rep["modules"]["src/mod_c.py"]["status"] == "added module"
              and rep["scripts"]["scripts/step18f_x.py"] == "edited"
              and freeze.needs_evidence(rep) == ["src/mod_a.py", "src/mod_b.py"], str(a))
        (root / "src" / "mod_a.py").write_text(_SAMPLE_MODULE + "\ndef extra():\n    return 0\n",
                                               encoding="utf-8")
        rep = freeze.diff_code(manifest, root / "src", root / "scripts", root,
                               modules=["src/mod_a.py"])
        check("additions alone make a module 'extended', which needs no evidence",
              rep["modules"]["src/mod_a.py"]["status"] == "extended"
              and freeze.needs_evidence(rep) == [])
    # --- counting -------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.csv"
        p.write_text('a,b\n1,"two\nlines"\n3,4\n', encoding="utf-8")
        q = Path(td) / "t.jsonl"
        q.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
        check("row counts: a quoted newline is one CSV row; blank JSONL lines skipped",
              freeze.count_rows(p) == 2 and freeze.count_rows(q) == 2)
        r = Path(td) / "m.json"
        freeze.write_json_atomic(r, {"x": 1})
        try:
            freeze.write_json_atomic(r, {"x": 2})
            refused = False
        except FileExistsError:
            refused = True
        check("the manifest writer refuses to overwrite",
              refused and json.loads(r.read_text())["x"] == 1)
    # --- the AUROC engine -----------------------------------------------------------
    rng = np.random.default_rng(3)
    groups = [(rng.integers(0, 5, size=int(rng.integers(0, 9))).astype(float),
               rng.integers(0, 5, size=int(rng.integers(1, 9))).astype(float)) for _ in range(12)]
    brute_num = sum(sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
                    for pos, neg in groups)
    brute_den = sum(len(pos) * len(neg) for pos, neg in groups)
    got = pooled_auroc(groups)
    check("pooled AUROC = brute force = evaluate.auroc_stratified (tie-heavy strata)",
          abs(got - brute_num / brute_den) < 1e-15 and abs(got - ev.auroc_stratified(groups)) <= TOL)
    # --- BUILD and VERIFY on a synthetic repo ----------------------------------------
    with tempfile.TemporaryDirectory() as td:
        ctx = _synthetic_repo(Path(td))
        code = _quiet_run(build, ctx)
        m = json.loads(ctx.manifest.read_text()) if ctx.manifest.exists() else {}
        out_names = [n.rsplit("/", 1)[-1] for n in m.get("outputs", {})]
        check("BUILD passes and writes the manifest and the trajectory list",
              code == 0 and ctx.manifest.exists() and ctx.traj_list.exists())
        check("the manifest holds certified outputs only (no T*, no 23c, no manifest)",
              "step18f_gold_matcher.txt" in out_names and "stepT3b_build.txt" not in out_names
              and not any(x.startswith(("frozen_", "step23c")) for x in out_names), str(out_names))
        check("rows are recorded for tables",
              m["outputs"]["outputs/tables/step18f_final_modes.csv"]["rows"]
              == sum(sum(v[0] for v in ctx.expected[a].values()) for a in ARMS))
        code, status = _quiet_run(verify, ctx)
        check("VERIFY right after BUILD: PASS", code == 0 and status == "PASS", status)
        # code may grow
        (ctx.src_dir / "mod_a.py").write_text(_SAMPLE_MODULE + "\ndef later():\n    return 1\n",
                                              encoding="utf-8")
        code, status = _quiet_run(verify, ctx)
        check("an addition to src/ keeps VERIFY at PASS", status == "PASS", status)
        (ctx.src_dir / "mod_a.py").write_text(_SAMPLE_MODULE.replace("x + 1", "x - 1"),
                                              encoding="utf-8")
        code, status = _quiet_run(verify, ctx)
        check("a change to pre-existing code: ATTENTION, exit code 0", code == 0
              and status == "ATTENTION", status)
        (ctx.src_dir / "mod_a.py").write_text(_SAMPLE_MODULE, encoding="utf-8")
        # a new folder (Phase T's root) is information; a write into a frozen folder fails
        newf = ctx.traj_dir / "techqa" / config.RUN_TAG / "phy_10001.npz"
        newf.parent.mkdir(parents=True)
        newf.write_bytes(b"x")
        code, status = _quiet_run(verify, ctx)
        check("a file under techqa/ leaves VERIFY at PASS", status == "PASS", status)
        intruder = ctx.traj_dir / TRAJ_ROOT["llada"] / "triviaqa" / "zz9999.npz"
        intruder.write_bytes(b"x")
        code, status = _quiet_run(verify, ctx)
        check("a new file inside a frozen trajectory folder: FAIL", code == 1 and status == "FAIL")
        intruder.unlink()
        victim = sorted((ctx.traj_dir / TRAJ_ROOT["dream"] / "hotpotqa").glob("*.npz"))[0]
        saved = victim.read_bytes()
        victim.write_bytes(saved + b"!")
        code, status = _quiet_run(verify, ctx)
        check("a changed trajectory: FAIL", status == "FAIL")
        victim.write_bytes(saved)
        table = ctx.tab_dir / "step21a_tre_scores.csv"
        saved = table.read_bytes()
        table.write_bytes(saved.replace(b"\n", b"\r\n", 1))
        code, status = _quiet_run(verify, ctx)
        check("a changed certified table (one line ending): FAIL", status == "FAIL")
        table.write_bytes(saved)
        code, status = _quiet_run(verify, ctx)
        check("restored: PASS again", status == "PASS", status)
        # assert_frozen, the call later steps make
        try:
            freeze.assert_frozen([ctx.tab_dir / "step18f_final_modes.csv"], ctx.manifest, ctx.root)
            ok_unchanged = True
        except SystemExit:
            ok_unchanged = False
        stops = 0
        for paths in ([ctx.tab_dir / "not_frozen.csv"],):
            try:
                freeze.assert_frozen(paths, ctx.manifest, ctx.root)
            except SystemExit:
                stops += 1
        table.write_bytes(saved + b"x")
        try:
            freeze.assert_frozen([table], ctx.manifest, ctx.root)
        except SystemExit:
            stops += 1
        table.write_bytes(saved)
        try:
            freeze.load_manifest(Path(td) / "nowhere.json")
        except SystemExit:
            stops += 1
        check("assert_frozen: passes unchanged; stops on a changed, unknown or absent record",
              ok_unchanged and stops == 3)
    # --- BUILD refuses inconsistent inputs and writes nothing -------------------------
    def broken(mutate) -> Tuple[int, bool, str]:
        """BUILD on a repo broken by `mutate`: (exit code, manifest written, stop line)."""
        with tempfile.TemporaryDirectory() as td:
            ctx = _synthetic_repo(Path(td))
            mutate(ctx)
            code, lines = _quiet_capture(build, ctx)
            stopped = next((x.strip() for x in lines if "FAILED." in x), "")
            return code, ctx.manifest.exists(), stopped

    def bump_estimate(ctx):
        p = ctx.tab_dir / "step23_per_mode.csv"
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        rows[3]["estimate"] = repr(float(rows[3]["estimate"]) + 1e-9)
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def flip_mode(ctx):
        p = ctx.tab_dir / "step18f_final_modes.csv"
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        r = next(r for r in rows if r["mode"] == "inconsistent" and r["dataset"] == "commonsenseqa")
        r["mode"] = "locked_in"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def drop_feature(ctx):
        p = ctx.tab_dir / "step19c_features.csv"
        lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
        p.write_text("".join(lines[:5] + lines[6:]), encoding="utf-8")

    def drop_trajectory(ctx):
        next((ctx.traj_dir / TRAJ_ROOT["llada"] / "hotpotqa").glob("*.npz")).unlink()

    def drop_pilot(ctx):
        (ctx.traj_dir / PILOT_DIR / "triviaqa_tr0001.npz").unlink()

    for name, lock, mut in (("a stored AUROC off by 1e-9", "LOCK 2", bump_estimate),
                            ("a stored mode classify() does not give", "LOCK 3", flip_mode),
                            ("a score row missing from a join", "LOCK 2", drop_feature),
                            ("an analysed answer without its trajectory", "LOCK 4", drop_trajectory),
                            ("a hand item without its pilot trajectory", "LOCK 4", drop_pilot)):
        code, written, stopped = broken(mut)
        check(f"BUILD stops at {lock}, writes no manifest: {name}",
              code == 1 and not written and stopped.startswith(lock), stopped)

    print(f"\n{passed} passed, {failed} failed")
    if failed:
        sys.exit(1)
    print("\nALL TESTS PASSED")


# ---------------------------------------------------------------------------
def main() -> None:
    args = sys.argv[1:]
    if "--test" in args:
        _test()
        return
    ctx = Ctx.default()
    if "--code" in args:
        code = code_only(ctx)
        sys.exit(code)
    t0 = time.time()
    if ctx.manifest.exists():
        code, _ = verify(ctx)
        report = ctx.out_dir / "step23c_verify.txt"
    else:
        code = build(ctx)
        report = ctx.out_dir / "step23c_freeze.txt"
    say(f"  wall clock {time.time() - t0:.0f} s")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {report}")
    sys.exit(code)


if __name__ == "__main__":
    main()
