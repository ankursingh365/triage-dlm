#!/usr/bin/env python3
"""
Step 23h-1 - the per-mode table v2
===================================

    python scripts/step23h_per_mode_v2.py --test                      laptop, no data
    modal run modal_app.py::run_cpu --script step23h_per_mode_v2.py   Modal, a few minutes

CPU only. Trains nothing. Reads step 23's certified tables (18f, 19c, 21a,
22c, the hand evaluation and step 23's own results), 23f run 2's table, 23g-2's
outputs, 23d's human consensus, and the trajectories of the hand-labelled LLaDA
items. Runs after step 23g-2, once.

What this step is
-----------------
claude/step23h-preregistration.md (approved by Ankur on 2026-10-24, before 23g-2
ran and before any 23h number existed) fixes everything below. It builds on
step 23's pre-registration (23a), on 23e's hypotheses and gate, and on 23g's
amendment G4 (one annotator). No detector, label, stratum, margin or test is
chosen here.

  1. H4, H4b   frozen vs dropped vs locked-in: the five detectors' AUROCs,
               DESCRIBED, never tested - 23f's counts-first gate failed
  2. H5        late regret (A1) as a detector on locked-in errors, against the
               best of the five on locked-in in step 23's certified table, on
               identical pairs; LLaDA HotpotQA and Dream; Holm over the two
               arms. The only test in 23h
  3. S9        H1 recomputed without the interleaving answers whose gold occurs
               in the question (frozen-untestable)
  4. S8a       the rule-independent check on Ankur's 23g labels (ONE
               ANNOTATOR): design-weighted AUROCs of hand L, I and C against
               every correct answer; dIL, dCL and H2's reading
  5. S8b       the two-annotator reference: step 23's own S8, re-run with 23d's
               human consensus in place of the certified consensus
  6. Chimera and F-w within each mode (descriptive)
  7. the framing, re-checked by the rule of section 8
The engine is step 23's, imported after a hash check: pairs only within
dataset x step-22c fold, AUROC with ties 1/2, 1,000 class-stratified bootstrap
replicates (seed config.SEED), one replicate shared by every detector.

THE LOCKS - nothing but this report is written unless all four pass
  LOCK 1  inputs: step 23's tables and results match the step-23c freeze;
          step 23's script and src/evaluate.py are the certified versions;
          23g-2's labels are REBUILT by 23g-2's own pinned code from the
          sealed sheets and must equal step23g_ankur_labels.csv byte for byte;
          23d's human consensus and 23f's table are the files 23g-2 read
  LOCK 2  step 23 reproduced from the same inputs with its own engine: every
          AUROC and count of its certified table, its H1-H3 contrasts and
          readings, and its S8 with the certified consensus, EXACTLY; their
          intervals and p-values to 1e-9 (a floating-point sum may round
          differently in another numpy build; any real difference is larger)
  LOCK 3  joins: 23f's table and the 23g items join the certified rows one to
          one; frozen + dropped + frozen-untestable = interleaving, with 23f
          run 2's counts; every trajectory S8 reads is the frozen file
  LOCK 4  known answers: the design-weighted AUROC, its bootstrap (whole
          strata resampled, S1 held fixed), undefined late regret scored 0,
          the paired difference, Holm, the MDE formula, the readings

OUTPUTS - written once: a rerun must reproduce every byte and never replaces one
  outputs/tables/step23h_per_mode_v2.csv    every AUROC and contrast, long format
  outputs/tables/step23h_per_mode_v2.json   every number, check and reading
The report, outputs/step23h_per_mode_v2.txt, is rewritten by every run.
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
import os
import platform
import re
import shutil
import sys
import tempfile
import textwrap
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
try:
    from src import config
    from src import evaluate as ev
    from src import freeze
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is this script saved in scripts/, next to src/?")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Pre-registered settings (claude/step23h-preregistration.md)
# ---------------------------------------------------------------------------
STEP = "23h-1"
PREREG = "claude/step23h-preregistration.md"
ARMS = ("llada", "dream")
ARM_NAME = {"llada": "LLaDA", "dream": "Dream"}
PRIMARY = ("triviaqa", "hotpotqa")                # step 23's rows; CommonsenseQA stays out
DS_NAME = {"triviaqa": "TriviaQA", "hotpotqa": "HotpotQA"}
DETECTORS = ("P", "C", "TRE", "TraceDet", "DynHD")  # step 23's five (LOCK 1 checks)
LR = "late regret"
LR_IDS = "late regret (token ids)"

# H5's cells, and the confirmatory cells of F-w and Chimera (amendment A1:
# LLaDA TriviaQA is exploration data for late regret, F-w and Chimera).
H5_CELLS = {"llada": ("hotpotqa",), "dream": ("triviaqa", "hotpotqa")}
CONFIRMATORY = H5_CELLS
EXPLORATION = ("llada", "triviaqa")
CLAIM_MODES = ("locked_in", "interleaving", "inconsistent")
HAND_CLASS = {"L": 1, "I": 2, "C": 3}             # S8's positive classes (X is left out)

ALPHA = 0.05                                     # H5: Holm over the two arms
NEAR_CHANCE = 0.60                               # H2's line, as step 23
TOL = 1e-9                                       # LOCK 2: intervals and p-values (relative)
MDE_AUC = 0.65                                   # 23e section 7: Hanley-McNeil at AUC 0.65,
MDE_Z = 1.959964 + 0.841621                      # two-sided alpha 0.05, 80% power
# 23f run 2's MDEs (claude/phase-f2-progress.md), printed beside the recomputed ones.
MDE_23F = {"llada": dict(H4=0.841, H4b=0.839), "dream": dict(H4=0.349, H4b=0.343)}

# ---------------------------------------------------------------------------
#  Inputs, relative to the repo root (outputs/ is the triage-outputs Volume)
# ---------------------------------------------------------------------------
SCRIPT_23 = "scripts/step23_per_mode.py"          # certified: its sha256 is in the freeze
MODULE_EVALUATE = "src/evaluate.py"               # certified: object fingerprints in the freeze
IN_MODES = "outputs/tables/step18f_final_modes.csv"
IN_FEATURES = "outputs/tables/step19c_features.csv"
IN_TRE = "outputs/tables/step21a_tre_scores.csv"
IN_OOF = "outputs/tables/step22c_oof_scores.csv"
IN_HAND = "outputs/tables/step18f_hand_eval.csv"
IN_STEP23 = "outputs/tables/step23_per_mode.json"
IN_STEP23_CSV = "outputs/tables/step23_per_mode.csv"
FROZEN = (IN_MODES, IN_FEATURES, IN_TRE, IN_OOF, IN_HAND, IN_STEP23, IN_STEP23_CSV)
SCORE_FILES = {"step19c features": IN_FEATURES, "step21a TRE": IN_TRE,
               "step22c out-of-fold": IN_OOF}

SCRIPT_23G2 = "scripts/step23g_estimates.py"     # 23g-2, as delivered 2026-10-24
PINNED_23G2 = "0c8502f97e72d5a9161a92126fda74c41c9cbd88872bc67412a659de1e90ecb4"
IN_COUNTS = "outputs/tables/step23f_counts.csv"   # 23f run 2: frozen, F-w, Chimera, late regret
IN_LABELS = "outputs/tables/step23g_ankur_labels.csv"
IN_G2JSON = "outputs/tables/step23g_estimates.json"
IN_HUMAN = "outputs/tables/step23d_human_consensus.csv"

# The trajectories of the hand-labelled LLaDA items (step 23's S8 rule).
PILOT_REL = f"data/trajectories/step9/{config.RUN_TAG}"
PHASEC_REL = f"data/trajectories/phasec/{config.RUN_TAG}"

OUT_CSV = "outputs/tables/step23h_per_mode_v2.csv"
OUT_JSON = "outputs/tables/step23h_per_mode_v2.json"
OUT_REPORT = "outputs/step23h_per_mode_v2.txt"
CSV_FIELDS = ("arm", "analysis", "group", "detector", "quantity", "estimate", "ci_lo",
              "ci_hi", "n_pos", "n_neg", "p", "p_holm")


# ===========================================================================
#  The report and small helpers
# ===========================================================================
_lines: List[str] = []


def say(text: str = "") -> None:
    """One report line: printed (Modal streams it) and kept for the report."""
    text = text.rstrip()
    print(text, flush=True)
    _lines.append(text)


def rule(char: str = "=") -> None:
    say(char * 78)


def say_wrapped(text: str, indent: str = "    ", width: int = 86) -> None:
    """A long report line, wrapped at `width` with a hanging indent."""
    for line in textwrap.wrap(text, width=width, initial_indent=indent,
                              subsequent_indent=indent + "  ", break_long_words=False,
                              break_on_hyphens=False):
        say(line)


@dataclass
class Ctx:
    """Every path and expectation in one place, so --test can run the step on
    a synthetic repo. None means the certified value: step 23's EXPECTED and
    PRIMARY_COUNTS, 23g-1's RUN2, and 23g-2's own pinned settings."""
    root: Path
    manifest: Optional[Path] = None              # None: freeze.MANIFEST_PATH
    g2ctx: Optional[Callable] = None             # (23g-2 module, root) -> its Ctx
    expected: Optional[dict] = None              # {arm: {dataset: (rows, wrong)}}
    primary_counts: Optional[dict] = None        # {arm: (locked_in, interleaving, correct)}
    run2: Optional[dict] = None                  # {(arm, dataset): {flag: count}}

    def p(self, rel: str) -> Path:
        return self.root / rel


def finish(ctx: Ctx, code: int) -> int:
    path = ctx.p(OUT_REPORT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {path}")
    return code


def stop(ctx: Ctx, which: str) -> int:
    rule()
    say(f"  {which} FAILED. Nothing but this report is written.")
    rule()
    return finish(ctx, 1)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_of(path: Path) -> Optional[str]:
    path = Path(path)
    return sha256_bytes(path.read_bytes()) if path.is_file() else None


def content_sha(path: Path) -> Optional[str]:
    """sha256 of a script with CRLF read as LF; None if the file is missing."""
    path = Path(path)
    if not path.is_file():
        return None
    return sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def read_csv(path: Path) -> List[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def csv_header(path: Path) -> Tuple[str, ...]:
    with open(path, encoding="utf-8", newline="") as fh:
        return tuple(next(csv.reader(fh), []))


def _bool(value) -> Optional[bool]:
    text = str(value).strip()
    return True if text == "True" else False if text == "False" else None


def _float(value) -> float:
    """A float, or NaN for an empty or unreadable cell (23f writes NaN as 'nan')."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


_IMPORTED: Dict[str, object] = {}


def load_script(path: Path, tag: str):
    """Import a step script as a module - never run it - once per file and
    content. sys.path is restored afterwards."""
    key = f"{tag}:{Path(path).resolve()}:{content_sha(path)}"
    if key in _IMPORTED:
        return _IMPORTED[key]
    name = f"_step23h_{tag}_{len(_IMPORTED)}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    _IMPORTED[key] = module
    return module


def silently(fn, *args, **kwargs):
    """Call fn with stdout captured: another step's report lines stay out of
    this report. Returns (value, captured text)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        value = fn(*args, **kwargs)
    return value, buf.getvalue()


def write_once(files: Dict[Path, bytes]) -> Tuple[List[str], Dict[Path, str]]:
    """Write each file unless an identical one exists; never replace a different
    one. With any problem nothing is written. Every file is read back."""
    status: Dict[Path, str] = {}
    problems: List[str] = []
    for path, data in files.items():
        if path.exists():
            if path.read_bytes() == data:
                status[path] = "unchanged"
            else:
                problems.append(f"{path.name} already exists with DIFFERENT content")
        else:
            status[path] = "written"
    if problems:
        return problems, {}
    for path, data in files.items():
        if status[path] == "written":
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
    for path, data in files.items():
        if sha256_of(path) != sha256_bytes(data):
            problems.append(f"{path.name} reads back with a different sha256")
    return problems, status


# ===========================================================================
#  The design-weighted AUROC of S8a (section 6.1). LOCK 4 checks it on known
#  answers and against src/evaluate before any S8a number is computed.
# ===========================================================================
class DesignAUROC:
    """Design-weighted, pair-weighted AUROCs of hand-labelled positives.

    The positives are the items of a stratified sample. Each item carries its
    design stratum h, the weight N_h / k_h, a pair stratum (dataset x fold), a
    class (S8a: L 1, I 2, C 3; 0 = not a positive, e.g. an X item) and, through
    its pair stratum, a group (the dataset). The negatives are every correct
    answer, each with its pair stratum. Scores enter as integer ranks, as in
    step 23's engine, so every comparison is exact. For one draw, per
    (detector, class, group):

        num = sum over drawn positives i of  w_i * 2U_i
              2U_i = (#negatives of i's stratum below i) + (#at or below i)
        den = sum over drawn positives i of  w_i * n_neg(i's stratum)

    and AUROC = num / (2 den). With every weight 1 this is step 23's
    pair-weighted AUROC (LOCK 4 holds it to src/evaluate.auroc_stratified).

    The bootstrap draws, per replicate, first the negatives of every pair
    stratum within that stratum (sorted stratum order), then every design
    stratum that was not taken whole, within itself (sorted names): ALL its
    items together, X items included, so a class's count varies as it would
    in a new sample. A design stratum taken whole (k = N) is held fixed, as in
    23g-2. An item drawn m times counts m times."""

    def __init__(self, neg_ranks, neg_stratum, pos_ranks, pos_stratum, pos_class, pos_weight,
                 pos_design, design_sizes: Dict[str, int], groups: Dict[int, int],
                 n_classes: int = 4):
        self.neg_ranks = np.atleast_2d(np.asarray(neg_ranks, dtype=np.int64))
        self.pos_ranks = np.atleast_2d(np.asarray(pos_ranks, dtype=np.int64))
        self.n_det = self.neg_ranks.shape[0]
        self.big = int(max(self.neg_ranks.max(initial=0), self.pos_ranks.max(initial=0))) + 2
        neg_stratum = np.asarray(neg_stratum, dtype=np.int64)
        pos_stratum = np.asarray(pos_stratum, dtype=np.int64)
        self.strata = np.unique(np.concatenate([neg_stratum, pos_stratum]))
        neg_s = np.searchsorted(self.strata, neg_stratum)
        self.pos_s = np.searchsorted(self.strata, pos_stratum)
        self.neg_cells = [np.flatnonzero(neg_s == i) for i in range(self.strata.size)]
        self.n_neg = np.array([c.size for c in self.neg_cells], dtype=np.int64)
        self.before2 = 2 * np.concatenate([[0], np.cumsum(self.n_neg)[:-1]]).astype(np.int64)
        g_of_s = np.array([int(groups[int(s)]) for s in self.strata], dtype=np.int64)
        self.group_ids = np.unique(g_of_s)
        self.pos_g = np.searchsorted(self.group_ids, g_of_s[self.pos_s])
        self.n_groups = self.group_ids.size
        self.pos_class = np.asarray(pos_class, dtype=np.int64)
        self.pos_weight = np.asarray(pos_weight, dtype=float)
        self.n_classes = int(n_classes)
        design = np.asarray(pos_design)
        self.design_cells = [(h, np.flatnonzero(design == h))
                             for h in sorted(set(design.tolist()))]
        self.census = {}
        for h, cell in self.design_cells:
            k, n_frame = cell.size, int(design_sizes[h])
            if not 0 < k <= n_frame:
                raise ValueError(f"design stratum {h}: {k} items from a frame of {n_frame}")
            self.census[h] = k == n_frame

    def draw(self, rng) -> Tuple[List[np.ndarray], np.ndarray]:
        """One replicate's draw: (negatives drawn per pair stratum, positives drawn)."""
        neg = [rng.integers(0, c.size, c.size) if c.size else np.empty(0, dtype=np.int64)
               for c in self.neg_cells]
        parts = [cell if self.census[h] else cell[rng.integers(0, cell.size, cell.size)]
                 for h, cell in self.design_cells]
        pos = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        return neg, pos

    def identity(self) -> Tuple[List[np.ndarray], np.ndarray]:
        return ([np.arange(c.size) for c in self.neg_cells],
                np.concatenate([cell for _h, cell in self.design_cells])
                if self.design_cells else np.empty(0, dtype=np.int64))

    def sums(self, neg_draw: List[np.ndarray], pos: np.ndarray):
        """(num, den) of one draw: num (n_det, n_classes, n_groups), den
        (n_classes, n_groups)."""
        neg = (np.concatenate([cell[d] for cell, d in zip(self.neg_cells, neg_draw)])
               if self.neg_cells else np.empty(0, dtype=np.int64))
        neg_s = np.concatenate([np.full(d.size, i, dtype=np.int64)
                                for i, d in enumerate(neg_draw)]) if neg_draw else neg
        size = self.n_classes * self.n_groups
        cg = self.pos_class[pos] * self.n_groups + self.pos_g[pos]
        w = self.pos_weight[pos]
        s_pos = self.pos_s[pos]
        den = np.bincount(cg, weights=w * self.n_neg[s_pos], minlength=size)
        num = np.zeros((self.n_det, size))
        for k in range(self.n_det):
            keys = neg_s * self.big + self.neg_ranks[k][neg]
            keys.sort()
            probe = s_pos * self.big + self.pos_ranks[k][pos]
            twice_u = (np.searchsorted(keys, probe, side="left")
                       + np.searchsorted(keys, probe, side="right") - self.before2[s_pos])
            num[k] = np.bincount(cg, weights=w * twice_u, minlength=size)
        return (num.reshape(self.n_det, self.n_classes, self.n_groups),
                den.reshape(self.n_classes, self.n_groups))

    def run(self, seed: int = config.SEED, n_boot: int = ev.N_BOOT):
        """((num, den) of the sample, (nums, dens) of n_boot replicates)."""
        num0, den0 = self.sums(*self.identity())
        rng = np.random.default_rng(seed)
        nums = np.empty((n_boot,) + num0.shape)
        dens = np.empty((n_boot,) + den0.shape)
        for b in range(n_boot):
            nums[b], dens[b] = self.sums(*self.draw(rng))
        return (num0, den0), (nums, dens)


def design_pooled(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """AUROC per (detector, class), pooled over the groups; NaN where a class
    has no pair. Works on one draw or on a stack of replicates."""
    n, d = num.sum(axis=-1), den.sum(axis=-1)
    d = d[..., None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, n / (2.0 * d), np.nan)


def design_groups(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """AUROC per (detector, class, group); NaN where a cell has no pair."""
    d = den[..., None, :, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, num / (2.0 * d), np.nan)


def interval(reps: np.ndarray) -> Tuple[float, float, int]:
    """(lo, hi, undefined): the 2.5 / 97.5 percentiles over the replicates in
    which the value is defined, and how many were not."""
    r = np.asarray(reps, dtype=float).ravel()
    ok = np.isfinite(r)
    if not ok.any():
        return float("nan"), float("nan"), int(r.size)
    lo, hi = np.percentile(r[ok], ev.CI_LEVELS)
    return float(lo), float(hi), int(r.size - ok.sum())


# ===========================================================================
#  Small pre-registered rules
# ===========================================================================
def nan_as_zero(values) -> np.ndarray:
    """Section 4 (P2): an undefined late regret scores 0 - no late regret could
    be observed on that answer."""
    v = np.asarray(values, dtype=float)
    return np.where(np.isfinite(v), v, 0.0)


def mde(n1: int, n2: int, n_neg: int) -> float:
    """23e section 7's minimum detectable difference of two AUROCs against the
    same correct answers: Hanley-McNeil SEs at AUC 0.65, variances added,
    two-sided alpha 0.05 and 80% power."""
    if min(n1, n2, n_neg) < 1:
        return float("nan")
    se1 = ev.hanley_mcneil_se(MDE_AUC, n1, n_neg)
    se2 = ev.hanley_mcneil_se(MDE_AUC, n2, n_neg)
    return MDE_Z * math.sqrt(se1 * se1 + se2 * se2)


def h5_reading(delta: float, p_holm: float) -> str:
    """Section 4's readings of the one test."""
    if not (math.isfinite(delta) and math.isfinite(p_holm)):
        return "n/a"
    if p_holm < ALPHA:
        return ("supported: late regret detects locked-in errors better than the best "
                "detector" if delta > 0 else
                "supported: late regret is weaker than the best detector")
    return "not supported: no difference shown"


def s9_reading(est: float, lo: float) -> str:
    """Section 5: robust if dIL stays above 0 with its lower bound above 0."""
    return "robust to S9" if (est > 0 and lo > 0) else "not robust to S9"


def dcl_reading(est: float, lo: float) -> str:
    """Section 6.1: dCL on hand labels."""
    if not math.isfinite(est):
        return "n/a"
    if est > 0 and math.isfinite(lo) and lo > 0:
        return "confirmed on hand labels"
    return "direction only" if est > 0 else "reversed"


def sign_reading(est: float) -> str:
    """Step 23's S8 reading: a direction check."""
    if not math.isfinite(est):
        return "n/a"
    return "consistent" if est > 0 else "sign differs"


def framing_v2(dcl: Dict[Tuple[str, str], str], hand_l_hi: Dict[str, float],
               s9: Dict[Tuple[str, str], str], h5: Dict[str, str]) -> dict:
    """Section 8's rule.

    dcl        S8a's dCL reading per (detector, arm)
    hand_l_hi  S8a's upper 95% bound of AUROC(hand L) for LLaDA's P, C and TRE
    s9         S9's reading per H1-supported (detector, arm)
    h5         H5's reading per arm"""
    not_confirmed = sorted(f"{d}/{a}" for (d, a), r in dcl.items()
                           if r != "confirmed on hand labels")
    weakest = ("holds on hand labels: the same ordering holds on the hand-labelled wrong "
               "answers (one annotator)" if dcl and not not_confirmed else
               "the classifier-label result stands; on hand labels it is not confirmed for "
               + ", ".join(not_confirmed))
    chance = {d: ("holds on hand labels" if math.isfinite(hi) and hi < NEAR_CHANCE
                  else "worded 'on the classifier's labels'")
              for d, hi in hand_l_hi.items()}
    caveats = sorted(f"{d}/{a}" for (d, a), r in s9.items() if r != "robust to S9")
    return dict(weakest_mode=weakest, weakest_mode_not_confirmed=not_confirmed,
                at_chance_llada=chance, s9_caveat=caveats, h5=dict(h5),
                new_categories="no claim: Frozen fails the gate; the F and B marks have no "
                               "kappa (G4)",
                unchanged="Phase F's certified table, 18f's modes, 23f's flags and 23g's "
                          "estimates")


# ---------------------------------------------------------------------------
#  How numbers are printed (AUROC points, as step 23)
# ---------------------------------------------------------------------------
def _fin(x) -> bool:
    """A number that can be printed (None is step 23's JSON for NaN)."""
    return x is not None and math.isfinite(x)


def pt(x: float) -> str:
    return "  n/a" if not _fin(x) else f"{100 * x:5.1f}"


def dpt(x: float) -> str:
    return "   n/a" if not _fin(x) else f"{100 * x:+6.1f}"


def ivl(lo: float, hi: float, signed: bool = False) -> str:
    if not (_fin(lo) and _fin(hi)):
        return "[   n/a      ]"
    f = "{:+5.1f}" if signed else "{:4.1f}"
    return "[" + f.format(100 * lo) + ", " + f.format(100 * hi) + "]"


def span(lo: float, hi: float) -> str:
    """A compact interval for a dense table cell, in whole AUROC points: '50-60'."""
    return "n/a" if not (_fin(lo) and _fin(hi)) else f"{100 * lo:.0f}-{100 * hi:.0f}"


def fmt_p(p: float) -> str:
    if not math.isfinite(p):
        return "     n/a"
    return "  <1e-15" if p < 1e-15 else f"{p:8.1e}"


# ===========================================================================
#  LOCK 4 - known answers
# ===========================================================================
def known_answers(s23) -> List[Tuple[str, bool]]:
    """Each new statistic on a case computed by hand, or against
    src/evaluate; and the two pieces of step 23's engine that H5 uses in a new
    way (the paired difference of two detectors, Holm over two arms). LOCK 4
    runs them; --test runs them too."""
    out: List[Tuple[str, bool]] = []

    def check(name: str, good) -> None:
        out.append((name, bool(good)))

    def one(neg, pos, w, cls=None, n_classes=2, neg_s=None, pos_s=None, design=None,
            sizes=None, groups=None):
        neg_s = np.zeros(len(neg), dtype=int) if neg_s is None else np.asarray(neg_s)
        pos_s = np.zeros(len(pos), dtype=int) if pos_s is None else np.asarray(pos_s)
        cls = np.ones(len(pos), dtype=int) if cls is None else np.asarray(cls)
        design = ["S5"] * len(pos) if design is None else design
        sizes = sizes or {h: 10 * len(pos) for h in set(design)}
        strata = set(np.concatenate([neg_s, pos_s]).tolist())
        groups = groups or {s: 0 for s in strata}
        return DesignAUROC(np.asarray([neg]), neg_s, np.asarray([pos]), pos_s, cls, w,
                           design, sizes, groups, n_classes)

    # weights: negatives 1..4; a positive above all (weight 1), one below all (weight 3)
    d = one([1, 2, 3, 4], [5, 0], [1.0, 3.0])
    a = design_pooled(*d.sums(*d.identity()))[0, 1]
    check("weighted AUROC: (1 * 8 + 3 * 0) / (2 * (1 * 4 + 3 * 4)) = 0.25, not the raw 0.5",
          abs(a - 0.25) < 1e-15)
    d = one([1, 2, 3], [2], [1.0])
    check("a tie counts 1/2: rank 2 against 1, 2, 3 gives (1 + 2) / (2 * 3) = 0.5",
          abs(design_pooled(*d.sums(*d.identity()))[0, 1] - 0.5) < 1e-15)
    d = one([1, 9], [5, 5], [1.0, 1.0], neg_s=[0, 1], pos_s=[0, 1], groups={0: 0, 1: 1})
    num, den = d.sums(*d.identity())
    check("pairs only within a stratum: 1.0 in one, 0.0 in the other, 0.5 pooled",
          np.allclose(design_groups(num, den)[0, 1], [1.0, 0.0])
          and abs(design_pooled(num, den)[0, 1] - 0.5) < 1e-15)
    d = one([1, 2], [3], [1.0], cls=[2], n_classes=3)
    p = design_pooled(*d.sums(*d.identity()))[0]
    check("a class with no item has no AUROC (NaN, never 0)",
          math.isnan(p[1]) and abs(p[2] - 1.0) < 1e-15)

    # with every weight 1 the estimator is step 23's: src/evaluate.auroc_stratified
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(100):
        n_neg, n_pos = int(rng.integers(5, 60)), int(rng.integers(1, 40))
        neg = rng.integers(0, 6, n_neg)
        pos = rng.integers(0, 6, n_pos)
        neg_s = rng.integers(0, 4, n_neg)
        pos_s = rng.integers(0, 4, n_pos)
        d = one(neg, pos, np.ones(n_pos), neg_s=neg_s, pos_s=pos_s)
        got = design_pooled(*d.sums(*d.identity()))[0, 1]
        want = ev.auroc_stratified([(pos[pos_s == s], neg[neg_s == s]) for s in range(4)])
        if math.isnan(want) != math.isnan(got):
            worst = 1.0
        elif not math.isnan(want):
            worst = max(worst, abs(want - got))
    check("with equal weights it equals evaluate.auroc_stratified (100 random tie-heavy cases)",
          worst < 1e-12)

    # the bootstrap: whole design strata resampled, a stratum taken whole held fixed
    design = ["S1", "S1", "S5", "S5", "S5", "S5"]
    d = one([1, 2, 3, 4, 5], [6, 6, 6, 0, 0, 0], np.ones(6), cls=[1, 1, 1, 2, 1, 2],
            n_classes=3, design=design, sizes={"S1": 2, "S5": 40})
    r = np.random.default_rng(11)
    draws = [d.draw(r) for _ in range(300)]
    s1_fixed = all(sorted(pos[:2].tolist()) == [0, 1] for _neg, pos in draws)
    s5_inside = all(set(pos[2:].tolist()) <= {2, 3, 4, 5} and pos.size == 6 for _neg, pos in draws)
    class_counts = {int(np.sum(d.pos_class[pos] == 1)) for _neg, pos in draws}
    check("a stratum taken whole is held fixed; the others are drawn within themselves",
          d.census == {"S1": True, "S5": False} and s1_fixed and s5_inside)
    check("whole strata are drawn, X items too, so a class's count varies by replicate",
          len(class_counts) > 1)
    d2 = one([1, 2, 3, 4, 5], [6, 0], [1.0, 1.0], neg_s=[0, 0, 0, 1, 1], pos_s=[0, 1],
             groups={0: 0, 1: 0})
    r2 = np.random.default_rng(5)
    negs = [d2.draw(r2)[0] for _ in range(200)]
    check("the negatives are drawn with replacement within their pair stratum, keeping "
          "its size", all(len(n) == 2 and n[0].size == 3 and n[1].size == 2
                          and set(n[0].tolist()) <= {0, 1, 2} and set(n[1].tolist()) <= {0, 1}
                          for n in negs) and any(len(set(n[0].tolist())) < 3 for n in negs))
    a1 = d.run(seed=3, n_boot=50)[1][0]
    a2 = d.run(seed=3, n_boot=50)[1][0]
    a3 = d.run(seed=4, n_boot=50)[1][0]
    check("the replicates reproduce from the seed; another seed gives others",
          np.array_equal(a1, a2) and not np.array_equal(a1, a3))
    try:
        one([1], [2, 3], [1.0, 1.0], design=["S1", "S1"], sizes={"S1": 1})
        refused = False
    except ValueError:
        refused = True
    check("a design stratum with more items than its frame is refused", refused)
    lo, hi, undefined = interval(np.array([np.nan, 0.2, 0.4, 0.6, np.nan]))
    check("an interval leaves out the replicates where the value is undefined, and counts them",
          undefined == 2 and abs(lo - 0.21) < 1e-12 and abs(hi - 0.59) < 1e-12)

    # H5's test: the paired difference of two detectors, and Holm over the arms
    reps = np.zeros((4, 3, 2))                    # 4 replicates, 3 detectors, 2 sets
    reps[:, 0, 1] = [0.70, 0.72, 0.74, 0.76]
    reps[:, 2, 1] = [0.60, 0.61, 0.62, 0.63]
    point = np.zeros((3, 2))
    point[0, 1], point[2, 1] = 0.73, 0.615
    t = paired(s23, dict(pooled=(point, reps)), 0, 2, 1)
    diffs = np.array([0.10, 0.11, 0.12, 0.13])
    sd = float(np.sqrt(np.sum((diffs - 0.115) ** 2) / 3))
    check("H5's paired difference: estimate, percentile interval, bootstrap SD and "
          "two-sided normal p, on four replicates by hand",
          abs(t["est"] - 0.115) < 1e-12 and abs(t["sd"] - sd) < 1e-12
          and abs(t["lo"] - (0.10 + 0.075 * 0.01)) < 1e-12
          and abs(t["hi"] - (0.12 + 0.925 * 0.01)) < 1e-12
          and abs(t["p"] - math.erfc(0.115 / sd / math.sqrt(2))) < 1e-9)
    same = paired(s23, dict(pooled=(point, np.repeat(point[None], 4, axis=0))), 0, 2, 1)
    check("a difference that never varies has SD 0 and p 0, as step 23",
          same["sd"] == 0.0 and same["p"] == 0.0 and same["lo"] == same["hi"])
    check("Holm over two arms: (0.01, 0.04) -> (0.02, 0.04); (0.03, 0.02) -> (0.04, "
          "0.04); a missing p counts as 1",
          np.allclose(s23.holm([0.01, 0.04]), [0.02, 0.04])
          and np.allclose(s23.holm([0.03, 0.02]), [0.04, 0.04])
          and np.allclose(s23.holm([0.01, float("nan")]), [0.02, 1.0]))

    # the small rules
    check("undefined late regret scores 0 (P2); defined values are kept",
          nan_as_zero([float("nan"), 0.25, 0.0]).tolist() == [0.0, 0.25, 0.0])
    check("the MDE formula gives 23f's 0.841 (LLaDA, H4) and 0.349 (Dream, H4)",
          abs(mde(1, 231, 2898) - 0.841) < 0.0005 and abs(mde(6, 176, 2950) - 0.349) < 0.0005
          and abs(mde(1, 1484, 2898) - 0.839) < 0.0005
          and abs(mde(6, 3164, 2950) - 0.343) < 0.0005)
    check("H5's readings: Holm p < 0.05 decides; the sign gives the direction",
          h5_reading(0.03, 0.01).startswith("supported: late regret detects")
          and h5_reading(-0.03, 0.01).startswith("supported: late regret is weaker")
          and h5_reading(0.03, 0.2).startswith("not supported")
          and h5_reading(0.03, 0.06).startswith("not supported")
          and h5_reading(0.03, 0.049).startswith("supported")
          and h5_reading(float("nan"), 0.01) == "n/a")
    check("S9 and S8's readings",
          s9_reading(0.02, 0.001) == "robust to S9"
          and s9_reading(0.02, -0.01) == "not robust to S9"
          and dcl_reading(0.1, 0.02) == "confirmed on hand labels"
          and dcl_reading(0.1, -0.02) == "direction only" and dcl_reading(-0.1, -0.2) == "reversed"
          and dcl_reading(float("nan"), 0.1) == "n/a"
          and sign_reading(0.01) == "consistent" and sign_reading(0.0) == "sign differs")
    f = framing_v2({("P", "llada"): "confirmed on hand labels",
                    ("TRE", "dream"): "direction only"},
                   {"P": 0.55, "C": 0.60, "TRE": float("nan")},
                   {("P", "llada"): "robust to S9", ("TRE", "dream"): "not robust to S9"},
                   {"llada": "not supported: no difference shown"})
    check("the framing rule: unconfirmed cells named, at chance only below 60, S9 caveats",
          f["weakest_mode_not_confirmed"] == ["TRE/dream"]
          and f["at_chance_llada"] == {"P": "holds on hand labels",
                                       "C": "worded 'on the classifier's labels'",
                                       "TRE": "worded 'on the classifier's labels'"}
          and f["s9_caveat"] == ["TRE/dream"]
          and framing_v2({("P", "llada"): "confirmed on hand labels"}, {}, {}, {})[
              "weakest_mode"].startswith("holds on hand labels"))
    return out


def lock4(s23) -> Tuple[bool, dict]:
    rule("-")
    say("  LOCK 4 - known answers")
    rule("-")
    try:
        checks = known_answers(s23)
    except Exception as exc:                              # a statistic that no longer runs
        checks = [(f"the known answers could not run ({type(exc).__name__}: {exc})", False)]
    for name, good in checks:
        if not good:
            say(f"    FAIL  {name}")
    ok = bool(checks) and all(good for _n, good in checks)
    say(f"    {sum(good for _n, good in checks)} / {len(checks)} known answers reproduced")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, dict(reproduced=sum(good for _n, good in checks), of=len(checks))


# ===========================================================================
#  LOCK 1 - the inputs
# ===========================================================================
def _rebuild_labels(ctx: Ctx, g2) -> Tuple[Optional[bytes], object, str]:
    """23g-2's LOCK 1 and LOCK 2, re-run by 23g-2's own code on the sealed
    sheets, with their report lines kept out of this report. Returns (the
    labels CSV they rebuild or None, 23g-1's module, why not)."""
    g2ctx = (ctx.g2ctx or (lambda module, root: module.Ctx(root=root)))(g2, ctx.root)
    saved = list(g2._lines)
    try:
        g2._lines.clear()
        (ok_a, st_a), _out = silently(g2.lock1, g2ctx)
        if not ok_a:
            return None, None, "23g-2's LOCK 1 fails"
        (ok_b, lab), _out = silently(g2.lock2, g2ctx, st_a)
        if not ok_b:
            return None, st_a["g1"], "23g-2's LOCK 2 fails"
        return g2.labels_bytes(lab["items"]), st_a["g1"], ""
    except Exception as exc:                              # a crash is a failed LOCK
        return None, None, f"23g-2's LOCKs raised {type(exc).__name__}: {exc}"
    finally:
        g2._lines[:] = saved


def lock1(ctx: Ctx) -> Tuple[bool, dict]:
    rule("-")
    say("  LOCK 1 - the inputs: the freeze, the certified code, 23g-2's labels")
    rule("-")
    st: Dict[str, object] = {}

    # (a) step 23's tables and its results: the step-23c freeze
    mpath = Path(ctx.manifest or freeze.MANIFEST_PATH)
    if not mpath.is_file():
        say(f"    no freeze manifest at {mpath}")
        say("    FAIL")
        say("")
        return False, st
    try:
        manifest = freeze.load_manifest(mpath)
        problems = freeze.verify_files(manifest["outputs"], ctx.root, FROZEN)
    except (SystemExit, KeyError, ValueError) as exc:
        say(f"    the freeze manifest is unreadable ({type(exc).__name__})")
        say("    FAIL")
        say("")
        return False, st
    for name, why in problems:
        say_wrapped(f"{name}: {why}")
    ok = not problems
    say("    step 18f's labels, the 19c / 21a / 22c scores, the hand evaluation and")
    say(f"    step 23's results ({len(FROZEN)} files): "
        f"{'match the freeze' if ok else 'DIFFER FROM THE FREEZE'}")

    # (b) the certified code: step 23's script (file sha256) and src/evaluate.py
    #     (object fingerprints), against the record the freeze made of them
    try:
        report = freeze.diff_code(manifest, src_dir=ctx.p("src"),
                                  scripts_dir=ctx.p("scripts"), root=ctx.root,
                                  modules=[MODULE_EVALUATE])
    except (KeyError, TypeError) as exc:
        report = {"modules": {}, "scripts": {}}
        say(f"    the freeze's code record is unreadable ({type(exc).__name__})")
    ev_status = report["modules"].get(MODULE_EVALUATE, {}).get("status", "not in the record")
    s23_status = report["scripts"].get(SCRIPT_23, "not in the record")
    code_ok = ev_status in ("unchanged", "text only") and s23_status == "unchanged"
    say(f"    {SCRIPT_23}: {s23_status}; {MODULE_EVALUATE}: {ev_status}")
    if not code_ok:
        say("    FAIL - step 23's engine is not the certified one")
        say("")
        return False, st
    s23 = load_script(ctx.p(SCRIPT_23), "s23")
    rel = (lambda p: freeze.rel(Path(p), config.REPO_ROOT))
    same = (tuple(s23.DETECTORS) == DETECTORS and tuple(s23.PRIMARY) == PRIMARY
            and tuple(s23.ARMS) == ARMS and s23.SEED == config.SEED
            and s23.N_BOOT == ev.N_BOOT
            and Path(s23.TABLE_CSV).name == Path(IN_MODES).name
            and Path(s23.FEATURES_CSV).name == Path(IN_FEATURES).name
            and Path(s23.TRE_CSV).name == Path(IN_TRE).name
            and Path(s23.OOF_CSV).name == Path(IN_OOF).name
            and Path(s23.HAND_CSV).name == Path(IN_HAND).name
            and Path(s23.OUT_JSON).name == Path(IN_STEP23).name
            and Path(s23.OUT_CSV).name == Path(IN_STEP23_CSV).name
            and rel(s23.PILOT_DIR) == PILOT_REL and rel(s23.LLADA_PHASEC) == PHASEC_REL
            and {name for name, _p, _n, _f in s23.SOURCES} == set(SCORE_FILES)
            and all(Path(p).name == Path(SCORE_FILES[name]).name
                    for name, p, _n, _f in s23.SOURCES))
    ok = ok and same
    say("    step 23's detectors, rows, seed, replicates, files and trajectory folders")
    say(f"    are the ones read here: {'yes' if same else 'NO'}")

    # (c) 23g-2: its pinned script rebuilds the labels from the sealed sheets
    got = content_sha(ctx.p(SCRIPT_23G2))
    if got != PINNED_23G2:
        say(f"    {SCRIPT_23G2}: NOT 23g-2 AS DELIVERED")
        say(f"    (content sha256 {(got or 'missing')[:12]}..., pinned {PINNED_23G2[:12]}...)")
        say("    FAIL")
        say("")
        return False, st
    g2 = load_script(ctx.p(SCRIPT_23G2), "g2")
    missing = [Path(r).name for r in (IN_LABELS, IN_G2JSON) if not ctx.p(r).is_file()]
    if missing:
        say(f"    23g-2's outputs are not on the Volume yet ({', '.join(missing)}):")
        say("    run step 23g-2 first.")
        say("    FAIL")
        say("")
        return False, st
    rebuilt, g1, why = _rebuild_labels(ctx, g2)
    labels_ok = rebuilt is not None and rebuilt == ctx.p(IN_LABELS).read_bytes()
    say(f"    23g-2 (content sha256 {PINNED_23G2[:12]}...): its LOCK 1 and 2 re-run on the")
    say(f"    sealed sheets, and the labels it rebuilds equal {Path(IN_LABELS).name}")
    say(f"    byte for byte: {'yes' if labels_ok else 'NO'}" + (f" ({why})" if why else ""))
    try:
        g2json = json.loads(ctx.p(IN_G2JSON).read_text(encoding="utf-8"))
        inputs = g2json.get("inputs", {}) if isinstance(g2json, dict) else {}
    except (OSError, ValueError):
        g2json, inputs = {}, {}
    rec_ok = (isinstance(g2json, dict) and g2json.get("step") == "23g-2"
              and g2json.get("script_content_sha256") == PINNED_23G2
              and inputs.get(IN_HUMAN) is not None
              and inputs.get(IN_HUMAN) == sha256_of(ctx.p(IN_HUMAN))
              and inputs.get(IN_COUNTS) == sha256_of(ctx.p(IN_COUNTS)))
    say(f"    {Path(IN_G2JSON).name} is 23g-2's, and 23d's human consensus and 23f's table")
    say(f"    are the files it read (their sha256): {'yes' if rec_ok else 'NO'}")
    ok = ok and labels_ok and rec_ok

    # (d) the frozen trajectory list, for the trajectories S8 reads
    entries: Dict[str, str] = {}
    try:
        info = manifest["trajectories"]
        list_path = ctx.p(info["list"])
        if list_path.is_file() and freeze.sha256_file(list_path)[0] == info["list_sha256"]:
            entries = {e["path"]: e["sha256"] for e in freeze.read_trajectory_list(list_path)}
    except (KeyError, TypeError, ValueError):
        entries = {}
    ok = ok and bool(entries)
    say("    the frozen trajectory list: "
        + (f"{len(entries):,} files, as frozen" if entries else "MISSING OR CHANGED"))
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    if not ok:
        return False, st
    st.update(s23=s23, g2=g2, g1=g1, g2json=g2json, entries=entries,
              labels=read_csv(ctx.p(IN_LABELS)), counts=read_csv(ctx.p(IN_COUNTS)),
              cert=json.loads(ctx.p(IN_STEP23).read_text(encoding="utf-8")),
              inputs={r: sha256_of(ctx.p(r))
                      for r in (*FROZEN, IN_COUNTS, IN_LABELS, IN_G2JSON, IN_HUMAN)})
    st["inputs"].update({SCRIPT_23: sha256_of(ctx.p(SCRIPT_23)),
                         SCRIPT_23G2 + " (content)": PINNED_23G2})
    return True, st


# ===========================================================================
#  Step 23's inputs, read as step 23 reads them (its lock1 and lock2, with
#  this step's paths). LOCK 2 then holds the result to step 23's numbers.
# ===========================================================================
def load_rows(ctx: Ctx, s23) -> Tuple[bool, dict, dict, List[str]]:
    lines: List[str] = []
    expected = ctx.expected or s23.EXPECTED
    primary = ctx.primary_counts or s23.PRIMARY_COUNTS
    path = ctx.p(IN_MODES)
    header = csv_header(path)
    missing = [c for c in s23.TABLE_COLUMNS if c not in header]
    if missing:
        return False, {}, {}, [f"{path.name} lacks {missing}"]
    rows, bad = {}, Counter()
    for r in read_csv(path):
        key = (r["arm"], r["dataset"], r["qid"])
        if key in rows:
            bad["duplicate keys"] += 1
            continue
        if r["arm"] not in s23.ARMS or r["dataset"] not in s23.DATASETS:
            bad["unknown arm / dataset"] += 1
            continue
        correct = s23._flag(r["correct"])
        mode, mode_v1 = r["mode"].strip(), r["mode_v1"].strip()
        if correct is None:
            bad["unparseable 'correct'"] += 1
            continue
        if mode not in s23.CLASS or mode_v1 not in s23.CLASS:
            bad["unknown mode"] += 1
            continue
        if correct != (mode == "correct") or correct != (mode_v1 == "correct"):
            bad["correct <=> mode violations"] += 1
        lenient = untested = False
        if not correct:
            lenient = s23._flag(r["lenient_correct"])
            untested = s23._flag(r["int_untested"])
            if lenient is None or untested is None:
                bad["unparseable flag on a wrong answer"] += 1
        rows[key] = dict(correct=correct, cls=s23.CLASS[mode], cls_v1=s23.CLASS[mode_v1],
                         lenient=bool(lenient), untested=bool(untested),
                         stable=float("nan") if correct else s23._float(r["stable_top3"]),
                         cands=float("nan") if correct else s23._float(r["cands_top3"]))
    ok = not any(bad.values())
    for label, n in sorted(bad.items()):
        lines.append(f"{label}: {n}")

    def count(arm, test) -> int:
        return sum(1 for k, v in rows.items() if k[0] == arm and k[1] in PRIMARY and test(v))
    cells_ok = all((sum(1 for k in rows if k[:2] == (arm, ds)),
                    sum(1 for k, v in rows.items() if k[:2] == (arm, ds) and not v["correct"]))
                   == tuple(expected[arm][ds]) for arm in s23.ARMS for ds in s23.DATASETS)
    prim_ok = all((count(arm, lambda v: v["cls"] == s23.S_L),
                   count(arm, lambda v: v["cls"] == s23.S_I),
                   count(arm, lambda v: v["correct"])) == tuple(primary[arm])
                  for arm in s23.ARMS)
    ok = ok and cells_ok and prim_ok
    lines.append(f"step 18f: {len(rows):,} rows")
    lines.append(f"  every arm x dataset's rows and wrong answers as step 23 recorded: "
                 f"{'yes' if cells_ok else 'NO'}")
    lines.append(f"  the primary locked_in / interleaving / correct as step 23 recorded: "
                 f"{'yes' if prim_ok else 'NO'}")
    lines.append(f"{'source':<22}{'rows':>6}{'missing':>9}{'extra':>7}{'twice':>7}"
                 f"{'label differs':>15}{'not finite':>12}")
    joined = {k: {} for k in rows}
    for name, _path, need, fields in s23.SOURCES:
        spath = ctx.p(SCORE_FILES[name])
        miss = [c for c in need if c not in csv_header(spath)]
        if miss:
            return False, rows, joined, lines + [f"{spath.name} lacks {miss}"]
        seen, dup, extra, disagree, nonfinite = set(), 0, 0, 0, 0
        data = read_csv(spath)
        for r in data:
            key = (r["arm"], r["dataset"], r["qid"])
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            if key not in rows:
                extra += 1
                continue
            if s23._flag(r["correct"]) != rows[key]["correct"]:
                disagree += 1
            for field, col in fields.items():
                v = s23._float(r[col])
                nonfinite += not math.isfinite(v)
                joined[key][field] = v
        absent = sum(1 for k in rows if k not in seen)
        good = absent == extra == dup == disagree == nonfinite == 0
        ok = ok and good
        lines.append(f"{name:<22}{len(data):>6,}{absent:>9}{extra:>7}{dup:>7}{disagree:>15}"
                     f"{nonfinite:>12}   {'ok' if good else 'FAIL'}")
    folds_ok = ({joined[k].get("fold") for k in rows}
                <= {float(f) for f in range(s23.K_FOLDS)})
    ok = ok and folds_ok
    lines.append(f"every row's fold is one of 0-{s23.K_FOLDS - 1}: "
                 f"{'yes' if folds_ok else 'NO'}")
    return ok, rows, joined, lines


def final_tokens_match(ctx: Ctx, ds: str, qid: str, entries: Dict[str, str],
                       problems: List[str]) -> str:
    """Step 23's rule for a LLaDA hand item: 'same' if its Phase C trajectory
    ends in the tokens of the pilot trajectory the annotators read. Every file
    read must be the frozen one (else a problem is recorded)."""
    from src import logging_patch
    finals = []
    for label, rel in (("pilot", f"{PILOT_REL}/{ds}_{qid}.npz"),
                       ("Phase C", f"{PHASEC_REL}/{ds}/{qid}.npz")):
        path = ctx.p(rel)
        if not path.is_file():
            return f"{label} trajectory missing"
        if entries.get(rel) != freeze.sha256_file(path)[0]:
            problems.append(f"{rel}: not the frozen file")
        try:
            finals.append(np.asarray(logging_patch.Trajectory.load(path).final_ids))
        except Exception as exc:                            # pragma: no cover
            return f"{label} trajectory unreadable ({type(exc).__name__})"
    return ("same" if np.array_equal(finals[0], finals[1])
            else "final tokens differ from the pilot")


def hand_items(ctx: Ctx, rows: dict, rel: str, column: str, labels: Sequence[str],
               entries: Dict[str, str]) -> Tuple[list, Counter, List[str]]:
    """S8's positives, by step 23's rule (23a, addendum item 7): the items
    with a letter in `labels` on TriviaQA or HotpotQA that are wrong answers of
    the Phase C table - LLaDA's only with the pilot's final tokens. In the
    file's order, as step 23 reads it."""
    tally, items, problems = Counter(), [], []
    for r in read_csv(ctx.p(rel)):
        lab = (r.get(column) or "").strip()
        arm, ds, qid = r.get("arm", ""), r.get("dataset", ""), r.get("qid", "")
        if lab not in labels or arm not in ARMS or ds not in PRIMARY:
            continue
        key = (arm, ds, qid)
        if key not in rows:
            tally[(arm, lab, "not in the Phase C table")] += 1
            continue
        if rows[key]["correct"]:
            tally[(arm, lab, "correct in Phase C")] += 1
            continue
        if arm == "llada":
            status = final_tokens_match(ctx, ds, qid, entries, problems)
            if status != "same":
                tally[(arm, lab, status)] += 1
                continue
        tally[(arm, lab, "used")] += 1
        items.append((arm, key, lab))
    return items, tally, problems


def _undefined(x) -> bool:
    """NaN here, null in step 23's JSON."""
    return x is None or (isinstance(x, float) and math.isnan(x))


def _exact(a, b) -> bool:
    """Exactly equal, or both undefined. A list matches element by element."""
    if _undefined(a) or _undefined(b):
        return _undefined(a) and _undefined(b)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))
                and len(a) == len(b) and all(_exact(x, y) for x, y in zip(a, b)))
    return a == b


def _close(a, b) -> bool:
    """Equal to TOL (relative; 1e-15 absolute near 0), or both undefined. A
    string or a flag must be equal."""
    if _undefined(a) or _undefined(b):
        return _undefined(a) and _undefined(b)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))
                and len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b)))
    if any(isinstance(x, (str, bool)) or not isinstance(x, (int, float)) for x in (a, b)):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=TOL, abs_tol=1e-15)


def _field_ok(field: str, a, b) -> bool:
    """LOCK 2's rule: an interval, p or Holm p to TOL; anything else exactly."""
    return (_close if field.endswith(("_ci95", "_p", "_holm")) else _exact)(a, b)


# ===========================================================================
#  LOCK 2 - step 23 reproduced
# ===========================================================================
def lock2(ctx: Ctx, st: dict) -> Tuple[bool, dict]:
    rule("-")
    say("  LOCK 2 - step 23 reproduced: its table, H1-H3 and S8, recomputed exactly")
    rule("-")
    s23, cert = st["s23"], st["cert"]
    ok, rows, joined, lines = load_rows(ctx, s23)
    for line in lines:
        say(f"    {line}")
    if not ok:
        say("    FAIL")
        say("")
        return False, {}
    bundles = {a: s23.build_arm(a, rows, joined) for a in ARMS}
    primary = {}
    n_tab = n_tab_ok = 0
    for a in ARMS:
        res = s23.evaluate(s23.arm_engines(bundles[a])["primary"])
        primary[a] = res
        npos, nneg = res["engine"].set_counts()
        for s, name in enumerate(s23.SETS):
            v = s23.value(res["pooled"], s)
            for k, d in enumerate(DETECTORS):
                want = cert.get("table", {}).get(a, {}).get(d, {}).get(name, {})
                good = (_exact(float(v["est"][k]), want.get("auroc", "absent"))
                        and _close([float(v["lo"][k]), float(v["hi"][k])], want.get("ci95"))
                        and want.get("n_pos") == int(npos[s].sum())
                        and want.get("n_neg") == int(nneg.sum()))
                n_tab += 1
                n_tab_ok += good
    # H1-H3, as step 23 computed them (Holm over the 10 cells)
    cells = [(d, a) for a in ARMS for d in DETECTORS]
    h = {}
    for a in ARMS:
        pooled = primary[a]["pooled"]
        dil = s23.contrast(pooled, s23.S_I, s23.S_L)
        dcl = s23.contrast(pooled, s23.S_INC, s23.S_L)
        vl = s23.value(pooled, s23.S_L)
        for k, d in enumerate(DETECTORS):
            h[(d, a)] = dict(
                dIL=float(dil["est"][k]),
                dIL_ci95=[float(dil["lo"][k]), float(dil["hi"][k])],
                dIL_p=s23.two_sided_p(dil["est"][k], dil["sd"][k]),
                dCL=float(dcl["est"][k]),
                dCL_ci95=[float(dcl["lo"][k]), float(dcl["hi"][k])],
                dCL_p=s23.two_sided_p(dcl["est"][k], dcl["sd"][k]),
                L=float(vl["est"][k]), L_ci95=[float(vl["lo"][k]), float(vl["hi"][k])])
    for tag in ("dIL", "dCL"):
        for c, p in zip(cells, s23.holm([h[c][f"{tag}_p"] for c in cells])):
            h[c][f"{tag}_holm"] = float(p)
    for c in cells:
        h[c]["H1"] = s23.h1_reading(h[c]["dIL"], h[c]["dIL_holm"])
        h[c]["H2"] = s23.h2_reading(h[c]["L"], h[c]["L_ci95"][1])
        h[c]["H3"] = s23.h3_reading(h[c]["dCL"], h[c]["dCL_holm"])
    hyp = cert.get("hypotheses", {})
    n_h_ok = sum(all(_field_ok(f, v, hyp.get(f"{d}|{a}", {}).get(f, "absent"))
                     for f, v in h[(d, a)].items()) for d, a in cells)
    # S8 with the certified consensus (the hand evaluation)
    items, tally, traj_problems = hand_items(ctx, rows, IN_HAND, "consensus", ("L", "I"),
                                             st["entries"])
    cert_hand = cert.get("hand", {})
    tally_ok = ({f"{a}|{lab}|{why}": n for (a, lab, why), n in tally.items()}
                == cert_hand.get("tally"))
    n_s8 = n_s8_ok = 0
    if items:
        hand = s23.evaluate(s23.hand_engine(bundles, items))
        dh = s23.contrast(hand["pooled"], 2, 1)
        vl, vi = s23.value(hand["pooled"], 1), s23.value(hand["pooled"], 2)
        for k, d in enumerate(DETECTORS):
            want = cert_hand.get("pooled", {}).get(d, {})
            n_s8 += 1
            consistent = math.isfinite(dh["est"][k]) and dh["est"][k] > 0
            n_s8_ok += (_exact(float(vl["est"][k]), want.get("L", "absent"))
                        and _exact(float(vi["est"][k]), want.get("I", "absent"))
                        and _exact(float(dh["est"][k]), want.get("dIL", "absent"))
                        and _close([float(dh["lo"][k]), float(dh["hi"][k])],
                                   want.get("dIL_ci95"))
                        and want.get("consistent") is bool(consistent))
    s8_ok = tally_ok and n_s8 == len(DETECTORS) == n_s8_ok and not traj_problems
    ok = (n_tab_ok == n_tab == len(ARMS) * len(s23.SETS) * len(DETECTORS)
          and n_h_ok == len(cells) and s8_ok)
    say(f"    the table: {n_tab_ok} / {n_tab} cells as step 23's (AUROC and counts exact,")
    say(f"    interval to {TOL:.0e})")
    say(f"    H1, H2, H3: {n_h_ok} / {len(cells)} cells as step 23's (estimates and readings "
        f"exact;")
    say(f"    intervals, p and Holm p to {TOL:.0e})")
    say(f"    S8 with the certified consensus: items as step 23 used them: "
        f"{'yes' if tally_ok else 'NO'};")
    say(f"    {n_s8_ok} / {len(DETECTORS)} detectors as step 23's")
    for line in traj_problems[:6]:
        say(f"      {line}")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, dict(rows=rows, joined=joined, bundles=bundles, primary=primary, h=h,
                    checks=dict(table=f"{n_tab_ok}/{n_tab}",
                                hypotheses=f"{n_h_ok}/{len(cells)}",
                                s8=f"{n_s8_ok}/{len(DETECTORS)}", s8_items=tally_ok))


# ===========================================================================
#  LOCK 3 - joins: 23f's flags, 23g's items, S8b's items
# ===========================================================================
FLAG_COUNTS = ("frozen", "frozen_untestable", "dropped", "weak_frozen", "chimera")


def lock3(ctx: Ctx, st: dict, data: dict) -> Tuple[bool, dict]:
    rule("-")
    say("  LOCK 3 - joins: 23f's flags, 23g's items and S8b's items on step 23's rows")
    rule("-")
    s23, rows, bundles = st["s23"], data["rows"], data["bundles"]
    run2 = ctx.run2 or st["g1"].RUN2
    t23 = {(r["arm"], r["dataset"], r["qid"]): r for r in st["counts"]}
    flags: Dict[str, dict] = {}
    bad = Counter()
    # one to one: no 23f row twice, and none outside step 23's rows
    ours = {k for a in ARMS for k in bundles[a]["keys"]}
    if len(t23) != len(st["counts"]):
        bad["23f rows written twice"] += len(st["counts"]) - len(t23)
    if any(k not in ours for k in t23):
        bad["23f rows that are not step 23's"] += sum(1 for k in t23 if k not in ours)
    for a in ARMS:
        b = bundles[a]
        n = len(b["keys"])
        f = dict(frozen=np.full(n, "", dtype=object), weak=np.zeros(n, dtype=bool),
                 chimera=np.zeros(n, dtype=bool), lr=np.full(n, np.nan),
                 lr_ids=np.full(n, np.nan))
        for i, key in enumerate(b["keys"]):
            r = t23.get(key)
            if r is None:
                bad["not in 23f's table"] += 1
                continue
            correct = rows[key]["correct"]
            if _bool(r["correct"]) != correct:
                bad["correctness differs from 18f"] += 1
                continue
            f["lr"][i] = _float(r["late_regret"])
            f["lr_ids"][i] = _float(r["late_regret_ids"])
            if correct:
                continue
            mode = s23.MODES[rows[key]["cls"] - 1]
            status = r["frozen"]
            weak, chim = _bool(r["weak_frozen"]), _bool(r["chimera"])
            if (r["mode"] != mode or status not in ("frozen", "frozen_untestable", "dropped", "")
                    or (status != "") != (mode == "interleaving")
                    or weak is None or chim is None):
                bad["a wrong answer's mode or flags inconsistent"] += 1
                continue
            f["frozen"][i], f["weak"][i], f["chimera"][i] = status, weak, chim
        flags[a] = f
        for ds in PRIMARY:
            m = b["ds"] == PRIMARY.index(ds)
            got = dict(frozen=int(np.sum(m & (f["frozen"] == "frozen"))),
                       frozen_untestable=int(np.sum(m & (f["frozen"] == "frozen_untestable"))),
                       dropped=int(np.sum(m & (f["frozen"] == "dropped"))),
                       weak_frozen=int(np.sum(m & f["weak"])),
                       chimera=int(np.sum(m & f["chimera"])))
            want = {k: run2[(a, ds)][k] for k in FLAG_COUNTS}
            if got != want:
                bad[f"{a} {ds}: flag counts {got} differ from 23f run 2's {want}"] += 1
            interleaving = int(np.sum(m & (b["cls"] == s23.S_I)))
            if got["frozen"] + got["frozen_untestable"] + got["dropped"] != interleaving:
                bad[f"{a} {ds}: frozen + dropped + frozen-untestable is not interleaving's "
                    f"{interleaving}"] += 1
    ok = not bad
    say(f"    23f's table and step 23's {len(ours):,} rows: one to one; correctness, modes")
    say("    and flags consistent; frozen + dropped + frozen-untestable = interleaving in")
    say(f"    every cell; the flag counts 23f run 2's: {'yes' if ok else 'NO'}")
    for line, n in sorted(bad.items())[:8]:
        say_wrapped(line + (f" ({n})" if n > 1 else ""), indent="      ")
    undefined = {a: dict(correct=int(np.sum(np.isnan(flags[a]["lr"]) & (bundles[a]["cls"] == 0))),
                         wrong=int(np.sum(np.isnan(flags[a]["lr"]) & (bundles[a]["cls"] > 0))))
                 for a in ARMS}
    say_wrapped("late regret undefined (H5 scores it 0, P2): "
                + "; ".join(f"{ARM_NAME[a]} {undefined[a]['correct']} correct, "
                            f"{undefined[a]['wrong']} wrong" for a in ARMS))

    # 23g's items: each a wrong answer of step 23's rows, with a fold
    items_g: Dict[str, List[dict]] = {a: [] for a in ARMS}
    g_bad = 0
    for r in st["labels"]:
        a, key = r["arm"], (r["arm"], r["dataset"], r["qid"])
        b = bundles.get(a)
        i = b["index"].get(key) if b else None
        if (i is None or b["cls"][i] == 0 or r["label"] not in ("L", "I", "C", "X")
                or _bool(r["in_23f_reports"]) is None):
            g_bad += 1
            continue
        items_g[a].append(dict(index=i, label=r["label"], stratum=r["stratum"],
                               N=int(r["stratum_size"]), weight=float(r["weight"]),
                               printed=_bool(r["in_23f_reports"]), dataset=r["dataset"]))
    g_ok = g_bad == 0 and all(items_g[a] for a in ARMS)
    ok = ok and g_ok
    say(f"    23g's items: {sum(len(v) for v in items_g.values())} wrong answers of step 23's "
        f"rows, each with its")
    say(f"    fold and weight: {'yes' if g_ok else f'NO ({g_bad} do not join)'}")

    # S8b's items: 23d's human consensus, by step 23's rule. A missing column
    # would silently leave S8b empty, so the columns are checked first.
    lacks = [c for c in ("arm", "dataset", "qid", "human_consensus")
             if c not in csv_header(ctx.p(IN_HUMAN))]
    if lacks:
        say(f"    {Path(IN_HUMAN).name} lacks {lacks}")
        items_b, tally_b, traj_problems = [], Counter(), ["the human consensus is unreadable"]
    else:
        items_b, tally_b, traj_problems = hand_items(ctx, rows, IN_HUMAN, "human_consensus",
                                                     ("L", "I", "C"), st["entries"])
    ok = ok and not traj_problems
    used = Counter((a, lab) for a, _k, lab in items_b)
    say_wrapped("S8b's items (23d's human consensus, step 23's rule): "
                + "; ".join(f"{ARM_NAME[a]} " + ", ".join(f"{lab} {used[(a, lab)]}"
                                                          for lab in "LIC") for a in ARMS))
    say(f"    every trajectory read is the frozen file: {'yes' if not traj_problems else 'NO'}")
    for line in traj_problems[:6]:
        say(f"      {line}")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, dict(flags=flags, undefined=undefined, items_g=items_g, items_b=items_b,
                    tally_b={f"{a}|{lab}|{why}": n for (a, lab, why), n in tally_b.items()})


# ===========================================================================
#  The analyses (sections 3-7 of the pre-registration)
# ===========================================================================
def _v(value: dict, k: int) -> dict:
    """One detector's (est, lo, hi) from step 23's value()."""
    return dict(est=float(value["est"][k]), lo=float(value["lo"][k]), hi=float(value["hi"][k]))


def paired(s23, res: dict, k1: int, k2: int, s: int) -> dict:
    """AUROC(detector k1) - AUROC(detector k2) on set s, from the replicates
    both share, with step 23's conventions: the percentile interval, the
    bootstrap SD and the two-sided p from z = estimate / SD."""
    point, reps = res["pooled"]
    est = float(point[k1, s] - point[k2, s])
    r = reps[:, k1, s] - reps[:, k2, s]
    lo, hi = (float(x) for x in s23.ci(r))
    sd = float(np.std(r, ddof=1))
    return dict(est=est, lo=lo, hi=hi, sd=sd, p=float(s23.two_sided_p(est, sd)))


def hand_engine3(s23, bundles: dict, items: list):
    """Step 23's hand engine (both arms; strata arm x dataset x fold; one group
    per arm) with three positive classes: L 1, I 2, C 3."""
    offset, mats, total = {}, [], 0
    for a in ARMS:
        offset[a] = total
        mats.append(bundles[a]["ranks"])
        total += len(bundles[a]["keys"])
    rows, cls, strat, grp = [], [], [], []
    for ai, a in enumerate(ARMS):
        b = bundles[a]
        neg = np.flatnonzero(b["cls"] == 0)
        rows.append(offset[a] + neg)
        cls.append(np.zeros(neg.size, dtype=np.int64))
        strat.append(ai * 100 + b["ds"][neg] * s23.K_FOLDS + b["fold"][neg])
        grp.append(np.full(neg.size, ai))
    for a, key, lab in items:
        b, ai = bundles[a], ARMS.index(a)
        i = b["index"][key]
        rows.append(np.array([offset[a] + i]))
        cls.append(np.array([HAND_CLASS[lab]]))
        strat.append(np.array([ai * 100 + b["ds"][i] * s23.K_FOLDS + b["fold"][i]]))
        grp.append(np.array([ai]))
    return s23.PairEngine(np.hstack(mats), np.concatenate(rows), np.concatenate(cls),
                          np.concatenate(strat), np.concatenate(grp), n_classes=4)


def s8a_design(s23, b: dict, items: List[dict], reweight: bool):
    """S8a's design for one arm's items. With `reweight`, each stratum's weight
    is N / (the items it keeps) - the sensitivity without the printed items."""
    K = s23.K_FOLDS
    base = b["ds"] * K + b["fold"]
    pos_idx = np.array([it["index"] for it in items], dtype=np.int64)
    kept = Counter(it["stratum"] for it in items)
    by_stratum = {it["stratum"]: (it["N"] / kept[it["stratum"]] if reweight else it["weight"])
                  for it in items}
    weights = np.array([by_stratum[it["stratum"]] for it in items])
    neg_idx = np.flatnonzero(b["cls"] == 0)
    strata = np.unique(np.concatenate([base[neg_idx], base[pos_idx]]))
    da = DesignAUROC(b["ranks"][:, neg_idx], base[neg_idx], b["ranks"][:, pos_idx],
                     base[pos_idx], [HAND_CLASS.get(it["label"], 0) for it in items], weights,
                     [it["stratum"] for it in items], {it["stratum"]: it["N"] for it in items},
                     {int(s): int(s) // K for s in strata}, n_classes=4)
    (num0, den0), (nums, dens) = da.run(config.SEED, ev.N_BOOT)
    return dict(design=da, A0=design_pooled(num0, den0), A=design_pooled(nums, dens),
                G0=design_groups(num0, den0),
                n=Counter(it["label"] for it in items),
                census=sorted(h for h, c in da.census.items() if c),
                weights={h: float(w) for h, w in sorted(by_stratum.items())})


def s8a_readings(r: dict, s23) -> dict:
    """Per detector: AUROC of hand L, I and C with intervals; dIL and dCL with
    intervals and readings; H2's reading on hand L; each dataset's signs."""
    out = {}
    A0, A, G0 = r["A0"], r["A"], r["G0"]
    for k, d in enumerate(DETECTORS):
        x = {}
        for lab, c in HAND_CLASS.items():
            lo, hi, und = interval(A[:, k, c])
            x[lab] = dict(est=float(A0[k, c]), lo=lo, hi=hi, undefined=und)
        for name, c1 in (("dIL", 2), ("dCL", 3)):
            lo, hi, und = interval(A[:, k, c1] - A[:, k, 1])
            x[name] = dict(est=float(A0[k, c1] - A0[k, 1]), lo=lo, hi=hi, undefined=und)
        x["dCL"]["reading"] = dcl_reading(x["dCL"]["est"], x["dCL"]["lo"])
        x["dIL"]["reading"] = sign_reading(x["dIL"]["est"])
        L = x["L"]
        x["H2"] = (s23.h2_reading(L["est"], L["hi"])
                   if math.isfinite(L["est"]) and math.isfinite(L["hi"]) else "n/a")
        x["by_dataset"] = {
            PRIMARY[int(g)]: dict(dIL=sign_reading(float(G0[k, 2, gi] - G0[k, 1, gi])),
                                  dCL=sign_reading(float(G0[k, 3, gi] - G0[k, 1, gi])))
            for gi, g in enumerate(r["design"].group_ids)}
        out[d] = x
    return out


def run_analyses(ctx: Ctx, st: dict, data: dict, joins: dict) -> dict:
    s23, cert = st["s23"], st["cert"]
    K = s23.K_FOLDS
    out: Dict[str, dict] = dict(h4={}, h5={}, s9={}, s8a={}, flags={})
    for a in ARMS:
        b, f = data["bundles"][a], joins["flags"][a]
        n = len(b["keys"])
        idx = np.arange(n)
        base = b["ds"] * K + b["fold"]
        lr0, lri0 = nan_as_zero(f["lr"]), nan_as_zero(f["lr_ids"])
        r_lr, r_lri = s23.dense_ranks(lr0), s23.dense_ranks(lri0)

        # --- section 3: frozen, dropped, locked_in (described, never tested) ------
        cls4 = np.full(n, -1, dtype=np.int64)
        cls4[b["cls"] == 0] = 0
        cls4[f["frozen"] == "frozen"] = 1
        cls4[f["frozen"] == "dropped"] = 2
        cls4[b["cls"] == s23.S_L] = 3
        m = cls4 >= 0
        names6 = DETECTORS + (LR,)
        res = s23.evaluate(s23.PairEngine(np.vstack([b["ranks"], r_lr]), idx[m], cls4[m],
                                          base[m], b["ds"][m], 4))
        npos, nneg = res["engine"].set_counts()
        counts = dict(frozen=int(npos[1].sum()), dropped=int(npos[2].sum()),
                      locked_in=int(npos[3].sum()), correct=int(nneg.sum()))
        scores6 = np.vstack([b["scores"], lr0])
        frozen_items = []
        for i in np.flatnonzero(f["frozen"] == "frozen"):
            same = (b["cls"] == 0) & (base == base[i])
            frozen_items.append(dict(
                dataset=PRIMARY[int(b["ds"][i])], fold=int(b["fold"][i]),
                rank={d: ev.auroc([scores6[k][i]], scores6[k][same])
                      for k, d in enumerate(names6)}))
        # frozen: a point estimate and no interval (section 3: 1 and 6 answers)
        out["h4"][a] = dict(
            counts=counts,
            mde=dict(H4=mde(counts["frozen"], counts["dropped"], counts["correct"]),
                     H4b=mde(counts["frozen"], counts["locked_in"], counts["correct"])),
            auroc={d: dict(frozen=dict(est=float(res["pooled"][0][k, 1])),
                           dropped=_v(s23.value(res["pooled"], 2), k),
                           locked_in=_v(s23.value(res["pooled"], 3), k))
                   for k, d in enumerate(names6)},
            frozen_items=frozen_items)

        # --- section 4: H5 ----------------------------------------------------------
        names7 = (LR, LR_IDS) + DETECTORS
        ranks7 = np.vstack([r_lr, r_lri, b["ranks"]])

        def h5_res(mask, strata):
            return s23.evaluate(s23.PairEngine(ranks7, idx[mask], b["cls"][mask], strata[mask],
                                               b["ds"][mask], len(s23.CLASS)))
        table = cert["table"][a]
        locked = {d: table[d]["locked_in"]["auroc"] for d in DETECTORS}
        comp = max(DETECTORS, key=lambda d: (locked[d] if locked[d] is not None else -1.0))
        kc = 2 + DETECTORS.index(comp)
        cells = np.isin(b["ds"], [PRIMARY.index(ds) for ds in H5_CELLS[a]])
        main = h5_res(cells, base)
        npos, nneg = main["engine"].set_counts()
        undefined = ~np.isfinite(f["lr"])
        h5 = dict(comparator=comp, comparator_certified_auroc=locked[comp],
                  cells=list(H5_CELLS[a]),
                  n=dict(locked_in=int(npos[s23.S_L].sum()), correct=int(nneg.sum())),
                  undefined=dict(locked_in=int(np.sum(cells & undefined & (b["cls"] == s23.S_L))),
                                 correct=int(np.sum(cells & undefined & (b["cls"] == 0)))),
                  test=paired(s23, main, 0, kc, s23.S_L),
                  auroc={name: _v(s23.value(main["pooled"], s23.S_L), k)
                         for k, name in enumerate(names7)},
                  late_regret_by_set={sname: _v(s23.value(main["pooled"], s), 0)
                                      for s, sname in enumerate(s23.SETS)},
                  versus={d: paired(s23, main, 0, 2 + j, s23.S_L)
                          for j, d in enumerate(DETECTORS)})
        finite = cells & np.isfinite(f["lr"])
        h5["undefined_left_out"] = paired(s23, h5_res(finite, base), 0, kc, s23.S_L)
        h5["length_terciles"] = paired(s23, h5_res(cells, base * 3 + b["tercile"]), 0, kc,
                                       s23.S_L)
        if a == EXPLORATION[0]:
            expl = h5_res(b["ds"] == PRIMARY.index(EXPLORATION[1]), base)
            h5["exploration"] = dict(test=paired(s23, expl, 0, kc, s23.S_L),
                                     late_regret=_v(s23.value(expl["pooled"], s23.S_L), 0),
                                     comparator=_v(s23.value(expl["pooled"], s23.S_L), kc))
        out["h5"][a] = h5

        # --- section 5: S9 ----------------------------------------------------------
        keep = f["frozen"] != "frozen_untestable"
        res9 = s23.evaluate(s23.PairEngine(b["ranks"], idx[keep], b["cls"][keep], base[keep],
                                           b["ds"][keep], len(s23.CLASS)))
        d9 = s23.contrast(res9["pooled"], s23.S_I, s23.S_L)
        s9 = dict(removed=int(np.sum(~keep)), cells={})
        for k, d in enumerate(DETECTORS):
            supported = str(cert["hypotheses"][f"{d}|{a}"]["H1"]).startswith("supported")
            est, lo, hi = float(d9["est"][k]), float(d9["lo"][k]), float(d9["hi"][k])
            s9["cells"][d] = dict(est=est, lo=lo, hi=hi,
                                  certified=cert["hypotheses"][f"{d}|{a}"]["dIL"],
                                  h1_supported=supported,
                                  reading=s9_reading(est, lo) if supported else None)
        out["s9"][a] = s9

        # --- section 6.1: S8a --------------------------------------------------------
        items = joins["items_g"][a]
        full = s8a_design(s23, b, items, reweight=False)
        unprinted = [it for it in items if not it["printed"]]
        part = s8a_design(s23, b, unprinted, reweight=True) if unprinted else None
        out["s8a"][a] = dict(
            n={lab: int(full["n"].get(lab, 0)) for lab in ("L", "I", "C", "X")},
            census=full["census"], weights=full["weights"], cells=s8a_readings(full, s23),
            unprinted=None if part is None else dict(
                n={lab: int(part["n"].get(lab, 0)) for lab in ("L", "I", "C", "X")},
                left_out=len(items) - len(unprinted), census=part["census"],
                missing=sorted({it["stratum"] for it in items}
                               - {it["stratum"] for it in unprinted}),
                cells=s8a_readings(part, s23)))

        # --- section 7: Chimera and F-w within each mode --------------------------
        out["flags"][a] = {}
        for flag, arr in (("Chimera", f["chimera"]), ("F-w", f["weak"])):
            clsf = np.full(n, -1, dtype=np.int64)
            clsf[b["cls"] == 0] = 0
            for i_m, mode in enumerate(CLAIM_MODES):
                code = s23.CLASS[mode]
                clsf[(b["cls"] == code) & arr] = 1 + 2 * i_m
                clsf[(b["cls"] == code) & ~arr] = 2 + 2 * i_m
            ranks_f = b["ranks"] if flag == "Chimera" else np.vstack([b["ranks"], r_lr])
            names_f = DETECTORS if flag == "Chimera" else DETECTORS + (LR,)
            sets = [("confirmatory",
                     np.isin(b["ds"], [PRIMARY.index(ds) for ds in CONFIRMATORY[a]]))]
            if a == EXPLORATION[0]:
                sets.append(("exploration", b["ds"] == PRIMARY.index(EXPLORATION[1])))
            out["flags"][a][flag] = {}
            for cname, cm in sets:
                mm = cm & (clsf >= 0)
                resf = s23.evaluate(s23.PairEngine(ranks_f, idx[mm], clsf[mm], base[mm],
                                                   b["ds"][mm], 7))
                npos, nneg = resf["engine"].set_counts()
                block = {}
                for i_m, mode in enumerate(CLAIM_MODES):
                    for tag, s in (("flagged", 1 + 2 * i_m), ("unflagged", 2 + 2 * i_m)):
                        block[f"{mode}|{tag}"] = dict(
                            n=int(npos[s].sum()),
                            auroc={d: _v(s23.value(resf["pooled"], s), k)
                                   for k, d in enumerate(names_f)})
                out["flags"][a][flag][cname] = dict(correct=int(nneg.sum()), cells=block)

    # --- H5's Holm over the two arms, and its readings ----------------------------
    p_holm = s23.holm([out["h5"][a]["test"]["p"] for a in ARMS])
    for a, p in zip(ARMS, p_holm):
        out["h5"][a]["test"]["p_holm"] = float(p)
        out["h5"][a]["reading"] = h5_reading(out["h5"][a]["test"]["est"], float(p))

    # --- section 6.2: S8b ------------------------------------------------------------
    # Step 23's own S8 - its hand engine, L and I only - with 23d's human
    # consensus; the C items, added as information, in a second engine (L, I,
    # C), so that the first is step 23's computation as it ran.
    items_b = joins["items_b"]
    s8b = dict(items={f"{a}|{lab}": sum(1 for aa, _k, ll in items_b if aa == a and ll == lab)
                      for a in ARMS for lab in ("L", "I", "C")}, tally=joins["tally_b"])
    items_li = [it for it in items_b if it[2] in ("L", "I")]
    if items_li:
        res_li = s23.evaluate(s23.hand_engine(data["bundles"], items_li))
        res_c = s23.evaluate(hand_engine3(s23, data["bundles"], items_b))
        groups = res_li["engine"].group_ids.tolist()
        dil = s23.contrast(res_li["pooled"], 2, 1)
        dcl = s23.contrast(res_c["pooled"], 3, 1)
        pooled = {}
        for k, d in enumerate(DETECTORS):
            x = dict(L=_v(s23.value(res_li["pooled"], 1), k),
                     I=_v(s23.value(res_li["pooled"], 2), k),
                     C=_v(s23.value(res_c["pooled"], 3), k))
            x["dIL"] = dict(_v(dil, k), reading=sign_reading(float(dil["est"][k])))
            x["dCL"] = dict(_v(dcl, k), reading="information only")
            x["by_arm"] = {}
            for ai, a in enumerate(ARMS):
                if ai in groups:
                    pair = s23.group_pair(res_li, groups.index(ai))
                    est = float(pair[0][k, 2] - pair[0][k, 1])
                    x["by_arm"][a] = dict(dIL=est, reading=sign_reading(est))
            pooled[d] = x
        s8b["pooled"] = pooled
    out["s8b"] = s8b

    # --- section 8: the framing ------------------------------------------------------
    out["framing"] = framing_v2(
        {(d, a): out["s8a"][a]["cells"][d]["dCL"]["reading"] for d in DETECTORS for a in ARMS},
        {d: out["s8a"]["llada"]["cells"][d]["L"]["hi"] for d in ("P", "C", "TRE")},
        {(d, a): x["reading"] for a in ARMS for d, x in out["s9"][a]["cells"].items()
         if x["reading"] is not None},
        {a: out["h5"][a]["reading"] for a in ARMS})
    return out


# ===========================================================================
#  The report
# ===========================================================================
def _ci(x: dict, signed: bool = False) -> str:
    return ivl(x["lo"], x["hi"], signed)


def _yes(reading: str) -> str:
    """A sign reading as step 23's S8 table prints it."""
    return {"consistent": "yes", "sign differs": "NO"}.get(reading, "n/a")


def report(out: dict, joins: dict) -> None:
    say_block = (lambda *lines: [say(line) for line in lines])

    # 1 --------------------------------------------------------------------------
    rule("-")
    say("  1. FROZEN, DROPPED AND LOCKED-IN (H4, H4b): DESCRIBED, NEVER TESTED")
    rule("-")
    say_block("    23f's counts-first gate failed on both arms, so these contrasts are reported",
              "    with their counts and the MDE they would have had (23e section 7). Frozen",
              "    has too few answers for an interval; dropped and locked-in have step 23's.")
    for a in ARMS:
        x = out["h4"][a]
        c = x["counts"]
        say("")
        say(f"    {ARM_NAME[a]}: frozen {c['frozen']}, dropped {c['dropped']:,}, "
            f"locked_in {c['locked_in']:,}, correct {c['correct']:,}")
        say(f"      MDE  H4  (frozen vs dropped)    {x['mde']['H4']:.3f}   "
            f"(23f run 2: {MDE_23F[a]['H4']:.3f})")
        say(f"           H4b (frozen vs locked_in)  {x['mde']['H4b']:.3f}   "
            f"(23f run 2: {MDE_23F[a]['H4b']:.3f})")
        say(f"      {'detector':<14}{'frozen':>7}   {'dropped [95% CI]':<22}"
            f"{'locked_in [95% CI]':<22}{'fz-dr':>7}{'fz-lk':>7}")
        for d, v in x["auroc"].items():
            fz, dr, lk = v["frozen"]["est"], v["dropped"], v["locked_in"]
            label = d + ("*" if d == LR else "")
            say(f"      {label:<14}{pt(fz):>7}   {pt(dr['est']) + ' ' + _ci(dr):<22}"
                f"{pt(lk['est']) + ' ' + _ci(lk):<22}{dpt(fz - dr['est']):>7}"
                f"{dpt(fz - lk['est']):>7}")
        for it in x["frozen_items"]:
            say(f"      a frozen answer ({DS_NAME[it['dataset']]}, fold {it['fold']}), percentile "
                f"among that fold's correct answers:")
            say("        " + ", ".join(f"{d}{'*' if d == LR else ''} {pt(v).strip()}"
                                       for d, v in it["rank"].items()))
    say("")
    say("    fz-dr, fz-lk: frozen minus dropped, frozen minus locked_in (H4, H4b), described.")
    say("    * late regret partly defines F-s: DEFINITIONAL, printed and never claimed.")
    say("")

    # 2 --------------------------------------------------------------------------
    rule("-")
    say("  2. H5 - LATE REGRET AS A DETECTOR OF LOCKED-IN ERRORS (23h's one test)")
    rule("-")
    say_block("    Late regret (A1), undefined values scored 0 (P2), against the best of the",
              "    five detectors on locked-in in step 23's certified table, on identical",
              "    pairs. Holm over the two arms; two-sided.")
    for a in ARMS:
        h = out["h5"][a]
        t = h["test"]
        cells = " + ".join(DS_NAME[ds] for ds in h["cells"])
        note = "; TriviaQA is exploration data, A1" if a == EXPLORATION[0] else ""
        both = "" if set(h["cells"]) == set(PRIMARY) else ", both datasets"
        say("")
        say(f"    {ARM_NAME[a]} ({cells}{note}): locked_in {h['n']['locked_in']:,}, "
            f"correct {h['n']['correct']:,}")
        say(f"      late regret undefined, scored 0 (P2): locked_in "
            f"{h['undefined']['locked_in']:,}, correct {h['undefined']['correct']:,}")
        lr, cp = h["auroc"][LR], h["auroc"][h["comparator"]]
        say(f"      {'late regret':<20}{pt(lr['est']):>6} {_ci(lr)}")
        say(f"      {'comparator ' + h['comparator']:<20}{pt(cp['est']):>6} {_ci(cp)}   "
            f"(step 23's table{both}: {pt(h['comparator_certified_auroc']).strip()})")
        say(f"      {'difference':<20}{dpt(t['est']):>6} {_ci(t, True)}   p "
            f"{fmt_p(t['p']).strip()}   Holm p {fmt_p(t['p_holm']).strip()}")
        say(f"      reading: {h['reading']}")
        sens = [("undefined left out", h["undefined_left_out"]),
                ("length terciles", h["length_terciles"])]
        if "exploration" in h:
            sens.append(("TriviaQA (exploration)", h["exploration"]["test"]))
        for name, v in sens:
            say(f"      {'sensitivity, ' + name:<36}{dpt(v['est']):>6} {_ci(v, True)}")
        say_wrapped("late regret minus each detector on locked-in: "
                    + ", ".join(f"{d} {dpt(v['est']).strip()}" for d, v in h["versus"].items()),
                    indent="      ")
        say_wrapped("late regret on each set: "
                    + ", ".join(f"{s} {pt(v['est']).strip()}"
                                for s, v in h["late_regret_by_set"].items()), indent="      ")
        say(f"      token-id version on locked-in: {pt(h['auroc'][LR_IDS]['est']).strip()} "
            f"{_ci(h['auroc'][LR_IDS])}")
    say("")

    # 3 --------------------------------------------------------------------------
    rule("-")
    say("  3. S9 - H1 WITHOUT THE FROZEN-UNTESTABLE ANSWERS")
    rule("-")
    say("    dIL = AUROC(interleaving) - AUROC(locked_in), for all ten cells; judged for")
    say("    step 23's H1-supported cells.")
    for a in ARMS:
        s9 = out["s9"][a]
        say("")
        say(f"    {ARM_NAME[a]} ({s9['removed']} interleaving answers removed)")
        say(f"      {'detector':<10}{'certified':>10}   {'S9 [95% CI]':<26}reading")
        for d, x in s9["cells"].items():
            say(f"      {d:<10}{dpt(x['certified']):>10}   "
                f"{dpt(x['est']) + ' ' + _ci(x, True):<26}"
                f"{x['reading'] or '(H1 not supported; not judged)'}")
    say("")

    # 4 --------------------------------------------------------------------------
    rule("-")
    say("  4. S8a - HAND LABELS, 23g (ONE ANNOTATOR; design-weighted)")
    rule("-")
    say_block("    Ankur's 23g letters (one annotator, who designed the study and has read",
              "    23f's reports); each item weighted N / k; hand L, I and C against every",
              "    correct answer of the arm, pairs within dataset x fold. X items are drawn",
              "    in the bootstrap with their strata but are not positives.")
    for a in ARMS:
        x = out["s8a"][a]
        say("")
        say(f"    {ARM_NAME[a]}: hand L {x['n']['L']}, I {x['n']['I']}, C {x['n']['C']} "
            f"(X {x['n']['X']} left out); held fixed: {', '.join(x['census']) or 'none'}")
        for d, c in x["cells"].items():
            say(f"      {d:<9} L {pt(c['L']['est'])} {_ci(c['L'])}   I {pt(c['I']['est'])} "
                f"{_ci(c['I'])}   C {pt(c['C']['est'])} {_ci(c['C'])}")
            say(f"      {'':<9} dIL {dpt(c['dIL']['est'])} {_ci(c['dIL'], True)}  "
                f"{c['dIL']['reading']}")
            say(f"      {'':<9} dCL {dpt(c['dCL']['est'])} {_ci(c['dCL'], True)}  "
                f"{c['dCL']['reading']};  H2 on hand L: {c['H2']}")
        u = x["unprinted"]
        if u is not None:
            say_wrapped(f"without the {u['left_out']} items in 23f's reports"
                        + (f" ({', '.join(u['missing'])} left with no item)"
                           if u["missing"] else "")
                        + ", dCL: "
                        + ", ".join(f"{d} {dpt(c['dCL']['est']).strip()} ({c['dCL']['reading']})"
                                    for d, c in u["cells"].items()), indent="      ")
        dss = list(next(iter(x["cells"].values()))["by_dataset"])
        say(f"      {'each dataset alone':<20}"
            + "".join(f"{DS_NAME[ds] + ' ' + q:>15}" for ds in dss for q in ("dIL", "dCL")))
        for d, c in x["cells"].items():
            say(f"        {d:<18}" + "".join(f"{_yes(c['by_dataset'][ds][q]):>15}"
                                             for ds in dss for q in ("dIL", "dCL")))
    say("")
    say("    each dataset alone: sign only, yes = the difference is above 0.")
    say("")

    # 5 --------------------------------------------------------------------------
    rule("-")
    say("  5. S8b - HAND LABELS, 23d (TWO ANNOTATORS; the reference; sign only)")
    rule("-")
    s8b = out["s8b"]
    say("    Step 23's S8 with 23d's human consensus (Ankur + labmate, adjudicated) in")
    say("    place of the certified consensus.")
    say("    Items used: " + "; ".join(f"{ARM_NAME[a]} " + ", ".join(
        f"{lab} {s8b['items'][f'{a}|{lab}']}" for lab in "LIC") for a in ARMS))
    if "pooled" not in s8b:
        say("    No L or I item qualifies: S8b not computed.")
    else:
        say(f"      {'detector':<10}{'L':>6}{'I':>7}{'C*':>7}{'dIL':>8}  {'95% CI':<16}"
            f"{'both':>5}{'LLaDA':>7}{'Dream':>7}{'dCL*':>8}")
        for d, x in s8b["pooled"].items():
            arms = [_yes(x["by_arm"][a]["reading"]) if a in x["by_arm"] else "n/a"
                    for a in ARMS]
            say(f"      {d:<10}{pt(x['L']['est']):>6}{pt(x['I']['est']):>7}"
                f"{pt(x['C']['est']):>7}{dpt(x['dIL']['est']):>8}  {_ci(x['dIL'], True):<16}"
                f"{_yes(x['dIL']['reading']):>5}{arms[0]:>7}{arms[1]:>7}"
                f"{dpt(x['dCL']['est']):>8}")
        say("      both / LLaDA / Dream: dIL > 0, step 23's S8 reading (arms pooled, and each")
        say("      arm). * C and dCL, from the consensus C items, are information only.")
    say("")

    # 6 --------------------------------------------------------------------------
    rule("-")
    say("  6. CHIMERA AND F-w WITHIN EACH MODE (descriptive; no test, no claim)")
    rule("-")
    say("    AUROC of the flagged and the unflagged answers of each mode against correct")
    say("    answers; under each row, its 95% interval in whole points.")
    for a in ARMS:
        for flag, blocks in out["flags"][a].items():
            for cname, blk in blocks.items():
                say("")
                cells = (" + ".join(DS_NAME[ds] for ds in CONFIRMATORY[a])
                         if cname == "confirmatory"
                         else f"{DS_NAME[EXPLORATION[1]]}, exploration (sensitivity)")
                say(f"    {ARM_NAME[a]} {flag} ({cells}; correct {blk['correct']:,})")
                names = list(next(iter(blk["cells"].values()))["auroc"])
                say(f"      {'':<12}{'n':>5}"
                    + "".join(f"{('regret*' if d == LR else d):>10}" for d in names))
                for mode in CLAIM_MODES:
                    say(f"      {mode}")
                    for tag in ("flagged", "unflagged"):
                        v = blk["cells"][f"{mode}|{tag}"]
                        say(f"        {tag:<10}{v['n']:>5}"
                            + "".join(f"{pt(v['auroc'][d]['est']):>10}" for d in names))
                        say(f"        {'':<15}"
                            + "".join(f"{span(v['auroc'][d]['lo'], v['auroc'][d]['hi']):>10}"
                                      for d in names))
    say("")
    say("    * late regret defines F-w: DEFINITIONAL, printed and never claimed.")
    say("")

    # 7 --------------------------------------------------------------------------
    f = out["framing"]
    rule("-")
    say("  7. THE FRAMING, RE-CHECKED (section 8)")
    rule("-")
    say("    'Locked-in errors are the weakest mode for every trajectory detector':")
    say_wrapped(f["weakest_mode"], indent="      ")
    say("    'Training-free detectors are at chance on them for LLaDA', on hand labels:")
    say_wrapped("; ".join(f"{d}: {r}" for d, r in f["at_chance_llada"].items()),
                indent="      ")
    say_wrapped("S9: " + ("every H1-supported cell is robust" if not f["s9_caveat"]
                          else "H1 support kept with a caveat for " + ", ".join(f["s9_caveat"])))
    say_wrapped("H5: " + "; ".join(f"{ARM_NAME[a]} {r}" for a, r in f["h5"].items()))
    say_wrapped(f"Frozen, F-w and Chimera: {f['new_categories']}.")
    say_wrapped(f"Unchanged under any outcome: {f['unchanged']}.")
    say("    Every S8a figure rests on one annotator (G4); S8b's signs are the two-")
    say("    annotator reference and change none of these readings.")
    say("")

# ===========================================================================
#  Outputs
# ===========================================================================
def _clean(x):
    """JSON-ready: string keys, NaN as null, numpy scalars and arrays as Python's."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def records(out: dict) -> List[dict]:
    """The long-format table: one row per AUROC or contrast."""
    rows: List[dict] = []

    def rec(arm, analysis, group, detector, quantity, x, n_pos="", n_neg="", p="", p_holm=""):
        def num(v):
            if isinstance(v, str):
                return v
            return repr(float(v)) if v is not None and math.isfinite(float(v)) else "nan"
        rows.append(dict(arm=arm, analysis=analysis, group=group, detector=detector,
                         quantity=quantity, estimate=num(x.get("est")), ci_lo=num(x.get("lo")),
                         ci_hi=num(x.get("hi")), n_pos=n_pos, n_neg=n_neg, p=num(p),
                         p_holm=num(p_holm)))
    for a in ARMS:
        h4 = out["h4"][a]
        for d, v in h4["auroc"].items():
            for s in ("frozen", "dropped", "locked_in"):
                rec(a, "H4", "pooled", d, f"auroc:{s}", v[s], h4["counts"][s],
                    h4["counts"]["correct"])
        h5 = out["h5"][a]
        rec(a, "H5", "+".join(h5["cells"]), f"{LR}-{h5['comparator']}", "delta:locked_in",
            h5["test"], h5["n"]["locked_in"], h5["n"]["correct"], h5["test"]["p"],
            h5["test"]["p_holm"])
        for name, v in h5["auroc"].items():
            rec(a, "H5", "+".join(h5["cells"]), name, "auroc:locked_in", v,
                h5["n"]["locked_in"], h5["n"]["correct"])
        for name in ("undefined_left_out", "length_terciles"):
            rec(a, f"H5:{name}", "+".join(h5["cells"]), f"{LR}-{h5['comparator']}",
                "delta:locked_in", h5[name])
        if "exploration" in h5:
            rec(a, "H5:exploration", EXPLORATION[1], f"{LR}-{h5['comparator']}",
                "delta:locked_in", h5["exploration"]["test"])
        for d, x in out["s9"][a]["cells"].items():
            rec(a, "S9", "pooled", d, "delta:interleaving-locked_in", x)
        for d, c in out["s8a"][a]["cells"].items():
            for lab in ("L", "I", "C"):
                rec(a, "S8a", "pooled", d, f"auroc:{lab} (hand)", c[lab], out["s8a"][a]["n"][lab])
            rec(a, "S8a", "pooled", d, "delta:I-L (hand)", c["dIL"])
            rec(a, "S8a", "pooled", d, "delta:C-L (hand)", c["dCL"])
        for flag, blocks in out["flags"][a].items():
            for cname, blk in blocks.items():
                for key, v in blk["cells"].items():
                    for d, x in v["auroc"].items():
                        rec(a, f"{flag}:{cname}", key, d, "auroc", x, v["n"], blk["correct"])
    for d, x in out["s8b"].get("pooled", {}).items():
        for lab in ("L", "I", "C"):
            rec("both", "S8b", "pooled", d, f"auroc:{lab} (hand)", x[lab])
        rec("both", "S8b", "pooled", d, "delta:I-L (hand)", x["dIL"])
        rec("both", "S8b", "pooled", d, "delta:C-L (hand)", x["dCL"])
    return rows


# ===========================================================================
#  BUILD
# ===========================================================================
def build(ctx: Ctx) -> int:
    _lines.clear()
    t0 = time.time()
    rule()
    say(f"  TRIAGE - Step {STEP}: the per-mode table v2")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    rule()
    say("")
    say(f"  Pre-registration: {PREREG}, approved by Ankur on")
    say("  2026-10-24, before 23g-2 ran and before any 23h number existed.")
    say("  Engine: step 23's - pairs within dataset x step-22c fold, ties 1/2, 1,000")
    say(f"  class-stratified bootstrap replicates, seed {config.SEED}. AUROC x 100.")
    say("")

    ok1, st = lock1(ctx)
    if not ok1:
        return stop(ctx, "LOCK 1")
    ok2, data = lock2(ctx, st)
    if not ok2:
        return stop(ctx, "LOCK 2")
    ok3, joins = lock3(ctx, st, data)
    if not ok3:
        return stop(ctx, "LOCK 3")
    ok4, info4 = lock4(st["s23"])
    if not ok4:
        return stop(ctx, "LOCK 4")

    out = run_analyses(ctx, st, data, joins)
    report(out, joins)

    result = dict(
        step=STEP, preregistration=PREREG, script_content_sha256=content_sha(Path(__file__)),
        python=platform.python_version(), numpy=np.__version__,
        protocol=dict(engine="step 23's PairEngine, imported", strata="dataset x step-22c fold",
                      n_boot=ev.N_BOOT, seed=config.SEED, alpha=ALPHA, h5_cells=H5_CELLS,
                      confirmatory=CONFIRMATORY, undefined_late_regret="scored 0 (P2)",
                      s8a="design-weighted; whole 23g strata resampled; S1 held fixed"),
        inputs=st["inputs"],
        checks=dict(lock2=data["checks"], lock3=dict(undefined=joins["undefined"]),
                    lock4=info4),
        **out)
    json_b = (json.dumps(_clean(result), indent=1, sort_keys=True) + "\n").encode("utf-8")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records(out))
    csv_b = buf.getvalue().encode("utf-8")
    files = {ctx.p(OUT_CSV): csv_b, ctx.p(OUT_JSON): json_b}
    rule("-")
    say("  WRITTEN - once: a rerun must reproduce every byte, and never replaces one")
    rule("-")
    problems, status = write_once(files)
    for path in files:
        say(f"    {status.get(path, 'not written'):<11} {freeze.rel(path, ctx.root)}")
    for line in problems:
        say(f"      {line}")
    if problems:
        say("    FAIL")
        say("")
        say("  Nothing was replaced. Results already written are never overwritten.")
        return stop(ctx, "WRITING")
    say(f"    {Path(OUT_CSV).name:<28} {len(csv_b):>9,} bytes  sha256 {sha256_bytes(csv_b)}")
    say(f"    {Path(OUT_JSON).name:<28} {len(json_b):>9,} bytes  sha256 {sha256_bytes(json_b)}")
    say("")
    rule()
    say(f"  STEP 23h-1 COMPLETE ({(time.time() - t0) / 60:.1f} min). With it, 23h - the last")
    say("  step of Phase F2 - is complete.")
    say("")
    say("  Fetch this report:")
    say("      modal volume get triage-outputs step23h_per_mode_v2.txt "
        "outputs\\step23h_per_mode_v2.txt")
    rule()
    return finish(ctx, 0)


# ===========================================================================
#  Regression tests:  python scripts/step23h_per_mode_v2.py --test
# ===========================================================================
# The synthetic repo is 23g-2's own - 23f's four synthetic cells (23f run 1 and
# run 2 run on them), 23d's sheets and keys, 23g-1 run for real (13 items per
# sheet) and Ankur's two answer sheets filled in from 23g-2's TEST_ANSWERS -
# with what step 23 reads added to it: 21a and 22c scores, a hand evaluation,
# the LLaDA pilot trajectories it points to, and a 23d human consensus. 23g-2
# and step 23 itself (its own main(), pointed at the synthetic repo) are run on
# it for real, and the freeze is written over all of it. Every number 23h
# reports is then recomputed from these files by plain loops.
TESTED_23 = "e4fa7640480e76b4622f761870425355d05238e2d1328e40155ddae946c7aabc"
STALE = "an older version\n"                       # a file already on disk

# Late regret undefined (23f writes 'nan'): one locked_in and one correct answer
# in each arm's H5 cells.
NAN_LR = (("llada", "hotpotqa", "hq_lenient"), ("llada", "hotpotqa", "hq_c2"),
          ("dream", "triviaqa", "tq_lenient"), ("dream", "hotpotqa", "hq_c3"))
# The LLaDA pilot trajectories: copies of the Phase C file, one whose final
# tokens differ; tq_nearfs has none.
PILOT_SAME = (("hotpotqa", "hq_weak"), ("hotpotqa", "hq_lenient"), ("triviaqa", "tq_space"),
              ("triviaqa", "tq_tail"), ("hotpotqa", "hq_dropped"), ("hotpotqa", "hq_punct"))
PILOT_DIFFER = (("hotpotqa", "hq_mild"),)
# Step 18f's hand evaluation (the certified consensus): arm, dataset, qid,
# letter, and what step 23's rule does with it ("" = not read: letter or dataset).
HAND_ROWS = (
    ("llada", "hotpotqa", "hq_weak", "L", "used"),
    ("llada", "hotpotqa", "hq_lenient", "L", "used"),
    ("llada", "triviaqa", "tq_space", "L", "used"),
    ("llada", "triviaqa", "tq_tail", "I", "used"),
    ("llada", "hotpotqa", "hq_dropped", "I", "used"),
    ("llada", "hotpotqa", "hq_mild", "L", "final tokens differ from the pilot"),
    ("llada", "triviaqa", "tq_nearfs", "I", "pilot trajectory missing"),
    ("llada", "triviaqa", "tq_c1", "L", "correct in Phase C"),
    ("llada", "hotpotqa", "hq_ghost", "I", "not in the Phase C table"),
    ("llada", "hotpotqa", "hq_punct", "C", ""),
    ("llada", "commonsenseqa", "cq_frozen", "I", ""),
    ("dream", "triviaqa", "tq_weak", "L", "used"),
    ("dream", "hotpotqa", "hq_eosfw", "L", "used"),
    ("dream", "triviaqa", "tq_dropped", "I", "used"),
    ("dream", "hotpotqa", "hq_nearfs", "I", "used"),
    ("dream", "hotpotqa", "hq_c4", "I", "correct in Phase C"),
    ("dream", "triviaqa", "tq_echo", "X", ""),
)
# 23d's human consensus: arm, dataset, qid, Ankur, the labmate, the consensus,
# and what step 23's rule does with it in S8b (L, I and C read).
HUMAN_ROWS = (
    ("llada", "hotpotqa", "hq_weak", "L", "L", "L", "used"),
    ("llada", "triviaqa", "tq_tail", "I", "L", "I", "used"),
    ("llada", "hotpotqa", "hq_punct", "C", "C", "C", "used"),
    ("llada", "triviaqa", "tq_space", "L", "C", "C", "used"),
    ("llada", "hotpotqa", "hq_mild", "L", "L", "L", "final tokens differ from the pilot"),
    ("llada", "triviaqa", "tq_nearfs", "I", "I", "I", "pilot trajectory missing"),
    ("llada", "triviaqa", "tq_c2", "L", "L", "L", "correct in Phase C"),
    ("llada", "hotpotqa", "hq_lenient", "X", "X", "X", ""),
    ("llada", "commonsenseqa", "cq_dropped", "L", "L", "L", ""),
    ("dream", "triviaqa", "tq_weak", "L", "L", "L", "used"),
    ("dream", "hotpotqa", "hq_lenient", "L", "I", "L", "used"),
    ("dream", "triviaqa", "tq_dropped", "I", "I", "I", "used"),
    ("dream", "hotpotqa", "hq_tail", "I", "I", "I", "used"),
    ("dream", "triviaqa", "tq_chimera", "C", "C", "C", "used"),
    ("dream", "hotpotqa", "hq_nearch", "C", "L", "C", "used"),
    ("dream", "hotpotqa", "hq_ghost", "L", "L", "L", "not in the Phase C table"),
)
# The pre-registered design, written out again here so that the tests never
# read it from the constants they test.
T_H5 = {"llada": ("hotpotqa",), "dream": ("triviaqa", "hotpotqa")}
T_CONF = {"llada": ("hotpotqa",), "dream": ("triviaqa", "hotpotqa")}
T_EXPL = ("llada", "triviaqa")
T_MODES = ("locked_in", "interleaving", "inconsistent")
T_HAND = ("L", "I", "C")
# The synthetic detectors: a mode-dependent shift plus noise, so that every
# contrast has a sign; TRE rounded to one decimal, so that ties occur.
SHIFT = {"correct": 0.0, "locked_in": 0.3, "interleaving": 1.1, "inconsistent": 1.5,
         "echo": 0.7, "degenerate": 0.9}


def _quiet(fn, *args):
    """Run fn with stdout captured: (its return value, the report lines)."""
    _lines.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        code = fn(*args)
    return code, list(_lines)


def _tree_bytes(root: Path) -> Dict[str, bytes]:
    """Every file under root and its bytes: a broken case must change one."""
    return {freeze.rel(p, root): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _csv_write(path: Path, rows: Sequence[dict], fields: Sequence[str],
               term: str = "\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), lineterminator=term)
        writer.writeheader()
        writer.writerows(rows)


def _csv_edit(path: Path, change: Callable[[List[dict]], None]) -> None:
    """Edit a CSV in place, keeping its columns and its line endings."""
    term = "\r\n" if b"\r\n" in path.read_bytes() else "\n"
    rows, fields = read_csv(path), csv_header(path)
    change(rows)
    _csv_write(path, rows, fields, term)


def _add_step23_inputs(root: Path) -> None:
    """What step 23 and 23h read beyond 23g-2's synthetic repo."""
    from src import logging_patch
    rows18 = read_csv(root / IN_MODES)

    def add_csqa(rows: List[dict]) -> None:           # step 23 joins every 18f row
        by_key = {(r["arm"], r["dataset"], r["qid"]): r for r in rows}
        for r in rows18:
            if r["dataset"] == "commonsenseqa":
                src = by_key[("llada", "triviaqa", r["qid"].replace("cq_", "tq_"))]
                rows.append(dict(src, arm=r["arm"], dataset=r["dataset"], qid=r["qid"],
                                 correct=r["correct"], mode=r["mode"],
                                 int_untested=r["int_untested"]))
    _csv_edit(root / IN_FEATURES, add_csqa)

    rng = np.random.default_rng(2310)
    tre, oof, position = [], [], Counter()
    for r in rows18:
        cell = (r["arm"], r["dataset"])
        fold = position[cell] % 2                     # two folds: every stratum has negatives
        position[cell] += 1
        shift = SHIFT[r["mode"]]
        base = dict(arm=r["arm"], dataset=r["dataset"], qid=r["qid"], correct=r["correct"])
        tre.append(dict(base, tre=f"{rng.normal(shift, 1.0):.1f}"))
        oof.append(dict(base, fold=fold, tracedet=f"{rng.normal(0.8 * shift, 1.0):.2f}",
                        dynhd=f"{rng.normal(1.2 * shift, 1.0):.2f}"))
    _csv_write(root / IN_TRE, tre, ("arm", "dataset", "qid", "correct", "tre"))
    _csv_write(root / IN_OOF, oof, ("arm", "dataset", "qid", "correct", "fold", "tracedet",
                                    "dynhd"))
    _csv_write(root / IN_HAND, [dict(arm=a, n=n, dataset=ds, qid=q, consensus=lab)
                                for n, (a, ds, q, lab, _w) in enumerate(HAND_ROWS, 1)],
               ("arm", "n", "dataset", "qid", "consensus"))
    _csv_write(root / IN_HUMAN,
               [dict(arm=a, n=n, dataset=ds, qid=q, ankur=x, labmate=y, human_consensus=c,
                     source="agreed" if x == y else "adjudicated", reason="",
                     adopted="" if x == y else c)
                for n, (a, ds, q, x, y, c, _w) in enumerate(HUMAN_ROWS, 1)],
               ("arm", "n", "dataset", "qid", "ankur", "labmate", "human_consensus", "source",
                "reason", "adopted"))
    for ds, qid in PILOT_SAME:
        (root / PILOT_REL).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / PHASEC_REL / ds / f"{qid}.npz",
                        root / PILOT_REL / f"{ds}_{qid}.npz")
    for ds, qid in PILOT_DIFFER:
        import dataclasses
        traj = logging_patch.Trajectory.load(root / PHASEC_REL / ds / f"{qid}.npz")
        final = np.array(traj.final_ids, copy=True)
        final[0] += 1
        dataclasses.replace(traj, final_ids=final).save(root / PILOT_REL / f"{ds}_{qid}.npz")

    def set_nan(rows: List[dict]) -> None:
        for r in rows:
            if (r["arm"], r["dataset"], r["qid"]) in NAN_LR:
                r["late_regret"] = r["late_regret_ids"] = "nan"
    _csv_edit(root / IN_COUNTS, set_nan)


def _set_entropy(root: Path) -> None:
    """Synthetic P and C scores in 19c, written after 23g-2 has run and before
    step 23 (no step in between reads them): P follows the hand letter of each
    23g item, so that S8a has a confirmed dCL and a hand-L bound below 60; C
    follows the mode, as the other detectors do."""
    letters = {(r["arm"], r["dataset"], r["qid"]): r["label"]
               for r in read_csv(root / IN_LABELS)}
    rng = np.random.default_rng(2311)

    def change(rows: List[dict]) -> None:
        for r in rows:
            shift = {"L": -1.5, "I": 1.0, "C": 3.0}.get(
                letters.get((r["arm"], r["dataset"], r["qid"])), 0.0)
            r["e_all_rounds"] = f"{rng.normal(shift, 0.5):.3f}"
            r["e_content_all_rounds"] = f"{rng.normal(SHIFT[r['mode']], 1.0):.2f}"
    _csv_edit(root / IN_FEATURES, change)


def _freeze(root: Path, g1, like, m23f) -> None:
    """The synthetic step-23c freeze: 23g-1's (23f's tables, 23d's files, today's
    src/ as the frozen code, the certified scripts' sha256, the cells'
    trajectories), plus the tables step 23 read and wrote and the pilot
    trajectories. Rewritten after a deliberate edit, so that a test reaches the
    LOCK it means to break."""
    ctx = g1._ctx_for(root, like)
    g1._write_manifest(ctx, m23f)
    manifest = json.loads(ctx.manifest.read_text(encoding="utf-8"))
    for rel in (IN_TRE, IN_OOF, IN_HAND, IN_STEP23, IN_STEP23_CSV):
        if (root / rel).is_file():
            manifest["outputs"][rel] = dict(sha256=freeze.sha256_file(root / rel)[0],
                                            bytes=(root / rel).stat().st_size)
    info = manifest["trajectories"]
    list_path = root / info["list"]
    entries = freeze.read_trajectory_list(list_path)
    for p in sorted((root / PILOT_REL).glob("*.npz")):
        entries.append(dict(path=freeze.rel(p, root), sha256=freeze.sha256_file(p)[0],
                            bytes=p.stat().st_size))
    freeze.write_lines_atomic(list_path, [json.dumps(e, sort_keys=True) for e in entries],
                              overwrite=True)
    info.update(list_sha256=freeze.sha256_file(list_path)[0], count=len(entries))
    ctx.manifest.write_text(json.dumps(manifest), encoding="utf-8")


def _counts(root: Path) -> Tuple[dict, dict]:
    """Step 18f's (rows, wrong) per arm x dataset, and the primary locked_in /
    interleaving / correct counts, by plain counting."""
    rows = read_csv(root / IN_MODES)
    expected = {a: {ds: (sum(1 for r in rows if (r["arm"], r["dataset"]) == (a, ds)),
                         sum(1 for r in rows if (r["arm"], r["dataset"]) == (a, ds)
                             and r["correct"] == "False"))
                    for ds in ("triviaqa", "hotpotqa", "commonsenseqa")} for a in ARMS}
    prim = {a: tuple(sum(1 for r in rows if r["arm"] == a and r["dataset"] in PRIMARY and test(r))
                     for test in (lambda r: r["mode"] == "locked_in",
                                  lambda r: r["mode"] == "interleaving",
                                  lambda r: r["correct"] == "True"))
            for a in ARMS}
    return expected, prim


def _run_step23(root: Path, expected: dict, primary: dict) -> Tuple[int, List[str]]:
    """Step 23's own main(), run on the synthetic repo: its paths pointed at it,
    its recorded counts replaced by the fixture's; its LOCK 3 (steps 22 and 22c's
    stored results, which the fixture lacks) and LOCK 4 (simulations) skipped."""
    name = f"_step23h_s23run_{time.time_ns()}"
    spec = importlib.util.spec_from_file_location(name, str(root / SCRIPT_23))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    saved = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    tab = root / "outputs" / "tables"
    mod.TABLE_CSV, mod.FEATURES_CSV = root / IN_MODES, root / IN_FEATURES
    mod.TRE_CSV, mod.OOF_CSV, mod.HAND_CSV = root / IN_TRE, root / IN_OOF, root / IN_HAND
    mod.STEP22_JSON, mod.STEP22C_JSON = tab / "step22_overall.json", tab / "step22c_oof.json"
    mod.OUT_CSV, mod.OUT_JSON = root / IN_STEP23_CSV, root / IN_STEP23
    mod.REPORT_PATH = root / "outputs" / "step23_per_mode.txt"
    mod.LLADA_PHASEC, mod.PILOT_DIR = root / PHASEC_REL, root / PILOT_REL
    paths = {"step19c features": mod.FEATURES_CSV, "step21a TRE": mod.TRE_CSV,
             "step22c out-of-fold": mod.OOF_CSV}
    mod.SOURCES = tuple((n, paths[n], need, fields) for n, _p, need, fields in mod.SOURCES)
    mod.EXPECTED, mod.PRIMARY_COUNTS = expected, primary
    mod.lock3 = lambda rows, joined: (True, dict(step22_exact="not run (test)",
                                                 step22c_exact="not run (test)"))
    mod.lock4 = lambda sims=0: (True, dict(skipped="test"))
    code = 1
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    return code, list(mod._lines)


def _units(root: Path, arm: str) -> List[dict]:
    """One arm's TriviaQA + HotpotQA rows in step 18f's order, with every score,
    label and flag read from the files alone (late regret's P2 applied here)."""
    def table(rel):
        return {(r["arm"], r["dataset"], r["qid"]): r for r in read_csv(root / rel)}
    f19, f21, f22, t23 = table(IN_FEATURES), table(IN_TRE), table(IN_OOF), table(IN_COUNTS)
    out = []
    for r in read_csv(root / IN_MODES):
        if r["arm"] != arm or r["dataset"] not in PRIMARY:
            continue
        k = (r["arm"], r["dataset"], r["qid"])
        lr, lri = float(t23[k]["late_regret"]), float(t23[k]["late_regret_ids"])
        ds = PRIMARY.index(r["dataset"])
        fold = int(float(f22[k]["fold"]))
        out.append(dict(
            key=k, ds=ds, stratum=(ds, fold), mode=r["mode"], correct=r["correct"] == "True",
            frozen=t23[k]["frozen"], weak=t23[k]["weak_frozen"] == "True",
            chimera=t23[k]["chimera"] == "True", lr_defined=not math.isnan(lr),
            s={"P": float(f19[k]["e_all_rounds"]), "C": float(f19[k]["e_content_all_rounds"]),
               "TRE": float(f21[k]["tre"]), "TraceDet": float(f22[k]["tracedet"]),
               "DynHD": float(f22[k]["dynhd"]), LR: 0.0 if math.isnan(lr) else lr,
               LR_IDS: 0.0 if math.isnan(lri) else lri}))
    return out


def _auc(pos: List[dict], neg: List[dict], name: str) -> float:
    """Pair-weighted AUROC within strata, by src/evaluate.auroc_stratified."""
    strata = sorted({u["stratum"] for u in pos} | {u["stratum"] for u in neg})
    return ev.auroc_stratified([(np.array([u["s"][name] for u in pos if u["stratum"] == s]),
                                 np.array([u["s"][name] for u in neg if u["stratum"] == s]))
                                for s in strata])


def _near(a, b, tol: float = 1e-12) -> bool:
    """Equal to tol, or both undefined (None is the JSON's NaN)."""
    a = float("nan") if a is None else float(a)
    b = float("nan") if b is None else float(b)
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol


def _h5_expected(units: List[dict], comp: str) -> dict:
    """H5's test by plain loops: step 23's class-stratified bootstrap written
    out (every (stratum, class) cell of the analysis, in sorted order, drawn
    within itself), the difference of the pooled AUROCs on locked_in, its
    percentile interval, bootstrap SD and two-sided normal p."""
    cls = {m: i + 1 for i, m in enumerate(("locked_in", "interleaving", "inconsistent", "echo",
                                           "degenerate"))}
    code = [0 if u["correct"] else cls[u["mode"]] for u in units]
    cells = [(s, c, [u for u, cu in zip(units, code) if u["stratum"] == s and cu == c])
             for s in sorted({u["stratum"] for u in units})
             for c in sorted({cu for u, cu in zip(units, code) if u["stratum"] == s})]

    def delta(draw) -> float:
        neg = {s: m for (s, c, _x), m in zip(cells, draw) if c == 0}
        num, den = {LR: 0, comp: 0}, 0
        for (s, c, _x), pos in zip(cells, draw):
            if c != 1:
                continue
            nv = neg.get(s, [])
            den += len(pos) * len(nv)
            for name in num:
                v = np.array([u["s"][name] for u in nv])
                num[name] += sum(2 * int(np.sum(v < u["s"][name])) + int(np.sum(v == u["s"][name]))
                                 for u in pos)
        return num[LR] / (2 * den) - num[comp] / (2 * den)
    est = delta([m for _s, _c, m in cells])
    rng = np.random.default_rng(config.SEED)
    reps = np.array([delta([[m[i] for i in rng.integers(0, len(m), len(m))]
                            for _s, _c, m in cells]) for _ in range(ev.N_BOOT)])
    lo, hi = np.percentile(reps, ev.CI_LEVELS)
    sd = float(np.std(reps, ddof=1))
    p = math.erfc(abs(est) / sd / math.sqrt(2)) if sd > 0 else (0.0 if est != 0 else 1.0)
    return dict(est=est, lo=float(lo), hi=float(hi), sd=sd, p=p)


def _s8a_expected(negs: List[dict], items: List[dict]) -> Tuple[dict, List[dict]]:
    """S8a by plain loops: weights N / k (k = the items each 23g stratum holds
    in `items`), pairs within dataset x fold, and the bootstrap as
    pre-registered - the negatives within their stratum, then every 23g stratum
    not taken whole, both in sorted order. Returns (point, replicates), each
    {(detector, label): AUROC}."""
    k = Counter(it["design"] for it in items)
    size = {it["design"]: it["N"] for it in items}
    w = [it["N"] / k[it["design"]] for it in items]
    neg_of: Dict[tuple, List[dict]] = {}
    for u in negs:
        neg_of.setdefault(u["stratum"], []).append(u)
    strata = sorted(set(neg_of) | {it["unit"]["stratum"] for it in items})

    def values(neg_by, pos) -> dict:
        out = {}
        for d in DETECTORS:
            for lab in T_HAND:
                num = den = 0.0
                for it, wi in pos:
                    if it["label"] != lab:
                        continue
                    v = np.array([u["s"][d] for u in neg_by.get(it["unit"]["stratum"], [])])
                    x = it["unit"]["s"][d]
                    num += wi * (2 * int(np.sum(v < x)) + int(np.sum(v == x)))
                    den += wi * v.size
                out[(d, lab)] = num / (2 * den) if den > 0 else float("nan")
        return out
    point = values(neg_of, list(zip(items, w)))
    rng = np.random.default_rng(config.SEED)
    reps = []
    for _ in range(ev.N_BOOT):
        neg_by = {}
        for s in strata:
            m = neg_of.get(s, [])
            neg_by[s] = [m[i] for i in rng.integers(0, len(m), len(m))] if m else []
        pos = []
        for h in sorted(k):
            cell = [(it, wi) for it, wi in zip(items, w) if it["design"] == h]
            pos += cell if k[h] == size[h] else [cell[i] for i in rng.integers(0, len(cell),
                                                                                  len(cell))]
        reps.append(values(neg_by, pos))
    return point, reps


def _test() -> int:
    ok = True

    def check(name: str, good, detail: str = "") -> None:
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {'PASS' if good else 'FAIL'}  {name}"
              + (f"   [{detail}]" if detail and not good else ""))

    print("Step 23h-1 - regression tests")
    print("")
    print("  The scripts the tests run, as shipped:")
    got = content_sha(REPO / SCRIPT_23G2)
    check(f"{SCRIPT_23G2} is 23g-2 as delivered", got == PINNED_23G2,
          f"content sha256 {(got or 'missing')[:12]}, pinned {PINNED_23G2[:12]}")
    got = content_sha(REPO / SCRIPT_23)
    check(f"{SCRIPT_23} is the step 23 these tests were built on", got == TESTED_23,
          f"content sha256 {(got or 'missing')[:12]}, tested {TESTED_23[:12]}")
    if not ok:
        print("")
        print("  The tests run these scripts on a synthetic repo; nothing else was tested.")
        return 1
    g2 = load_script(REPO / SCRIPT_23G2, "g2")
    got = content_sha(REPO / g2.SCRIPT_23G1)
    check(f"{g2.SCRIPT_23G1} is the script that drew the sample", got == g2.PINNED_23G1,
          f"content sha256 {(got or 'missing')[:12]}, pinned {g2.PINNED_23G1[:12]}")
    if not ok:
        return 1
    g1 = load_script(REPO / g2.SCRIPT_23G1, "g1")
    for rel, want in g1.PINNED.items():
        got = content_sha(REPO / rel)
        check(f"{rel} is the shipped version (23g-1 imports it)", got == want,
              f"content sha256 {(got or 'missing')[:12]}, pinned {want[:12]}")
    if not ok:
        return 1
    m23f = load_script(REPO / g1.SCRIPT_23F, "s23f")
    s23 = load_script(REPO / SCRIPT_23, "s23")
    print("")
    print("  LOCK 4's known answers (the run repeats them):")
    for name, good in known_answers(s23):
        check(name, good)

    work = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    try:
        root0 = Path(work.name)
        base = root0 / "base"
        print("")
        print("  A synthetic repo: 23g-1, 23g-2 and step 23 run for real on 23f's synthetic")
        print("  cells, with 21a / 22c scores, a hand evaluation, pilot trajectories and a 23d")
        print("  human consensus added:")
        t0 = time.time()
        g1ctx = g1._synthetic_repo(base, m23f)
        for rel in (SCRIPT_23, SCRIPT_23G2, g2.SCRIPT_23G1):
            shutil.copyfile(REPO / rel, base / rel)
        _add_step23_inputs(base)
        _freeze(base, g1, g1ctx, m23f)
        code, _l, out = g1._quiet(g1.build, g1ctx)
        check("23g-1 passes on the synthetic repo", code == 0,
              next((ln for ln in out.splitlines() if "FAIL" in ln), ""))
        for c in g2.SHEET_CODES:
            path = base / g2.SEALED[c]["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(g2._fill_answers(g1, c, g1.TEST_PER_ARM), encoding="utf-8")
        code2, lines2, _o = g2._quiet(g2.build, g2._ctx_for(base, g1))
        check("23g-2 passes on it and writes its labels and estimates", code2 == 0,
              next((ln for ln in lines2 if "FAIL" in ln), ""))
        _set_entropy(base)
        expected, primary = _counts(base)
        code3, lines3 = _run_step23(base, expected, primary)
        check("step 23's own main() passes on it and writes its table and results",
              code3 == 0 and (base / IN_STEP23).is_file(),
              next((ln for ln in lines3 if "FAIL" in ln), ""))
        if code or code2 or code3:
            return 1
        _freeze(base, g1, g1ctx, m23f)

        def ctx_for(root: Path) -> Ctx:
            return Ctx(root=root, manifest=root / "outputs" / "tables" / freeze.MANIFEST_NAME,
                       g2ctx=lambda m, r: m._ctx_for(r, g1), expected=expected,
                       primary_counts=primary, run2={c: dict(v) for c, v in g1ctx.run2.items()})

        clean = root0 / "clean"
        shutil.copytree(base, clean)
        cctx = ctx_for(clean)
        code, lines = _quiet(build, cctx)
        report = "\n".join(lines)
        check("a clean synthetic run passes every LOCK and writes both outputs",
              code == 0 and "STEP 23h-1 COMPLETE" in report and cctx.p(OUT_CSV).is_file()
              and cctx.p(OUT_JSON).is_file(), next((ln for ln in lines if "FAIL" in ln), ""))
        if code != 0:
            return 1
        data = json.loads(cctx.p(OUT_JSON).read_text(encoding="utf-8"))
        cert = json.loads(cctx.p(IN_STEP23).read_text(encoding="utf-8"))
        check("LOCK 2: step 23's table, H1-H3 and S8 reproduced (60 cells, 10 cells, 5 "
              "detectors)", data["checks"]["lock2"] == dict(table="60/60", hypotheses="10/10",
                                                             s8="5/5", s8_items=True))
        check("LOCK 3: undefined late regret counted per arm (one correct, one wrong)",
              data["checks"]["lock3"]["undefined"]
              == {a: dict(correct=1, wrong=1) for a in ARMS})
        units = {a: _units(clean, a) for a in ARMS}

        # --- section 3: frozen, dropped, locked_in -----------------------------------
        bad: List[str] = []
        for a in ARMS:
            u = units[a]
            neg = [x for x in u if x["correct"]]
            sets = dict(frozen=[x for x in u if x["frozen"] == "frozen"],
                        dropped=[x for x in u if x["frozen"] == "dropped"],
                        locked_in=[x for x in u if x["mode"] == "locked_in" and not x["correct"]])
            h4 = data["h4"][a]
            if h4["counts"] != dict({s: len(v) for s, v in sets.items()}, correct=len(neg)):
                bad.append(f"{a} counts {h4['counts']}")
            for name in DETECTORS + (LR,):
                for s, pos in sets.items():
                    if not _near(h4["auroc"][name][s]["est"], _auc(pos, neg, name)):
                        bad.append(f"{a} {name} {s}")
                if set(h4["auroc"][name]["frozen"]) != {"est"}:
                    bad.append(f"{a} {name}: frozen has an interval")
            for it, x in zip(h4["frozen_items"], sets["frozen"]):
                same = [y["s"] for y in neg if y["stratum"] == x["stratum"]]
                for name in DETECTORS + (LR,):
                    want = ev.auroc([x["s"][name]], [y[name] for y in same])
                    if not _near(it["rank"][name], want):
                        bad.append(f"{a} frozen percentile {name}")

            def hm(auc, n1, n2):
                q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
                return (auc * (1 - auc) + (n1 - 1) * (q1 - auc * auc)
                        + (n2 - 1) * (q2 - auc * auc)) / (n1 * n2)
            n = h4["counts"]
            for tag, other in (("H4", "dropped"), ("H4b", "locked_in")):
                want = 2.801585 * math.sqrt(hm(0.65, n["frozen"], n["correct"])
                                            + hm(0.65, n[other], n["correct"]))
                if not _near(h4["mde"][tag], want, 1e-9):
                    bad.append(f"{a} MDE {tag}")
        check("H4: the counts, every AUROC on frozen, dropped and locked_in (late regret "
              "with P2), each frozen answer's percentile and the MDEs equal plain loops; "
              "frozen has no interval", not bad, "; ".join(bad[:3]))

        # --- section 4: H5 -------------------------------------------------------------
        bad = []
        for a in ARMS:
            h5 = data["h5"][a]
            comp = max(DETECTORS, key=lambda d: cert["table"][a][d]["locked_in"]["auroc"])
            u = [x for x in units[a] if PRIMARY[x["ds"]] in T_H5[a]]
            neg = [x for x in u if x["correct"]]
            lock = [x for x in u if x["mode"] == "locked_in" and not x["correct"]]
            if h5["comparator"] != comp or tuple(h5["cells"]) != T_H5[a]:
                bad.append(f"{a} comparator {h5['comparator']} or cells {h5['cells']}")
            if (h5["n"] != dict(locked_in=len(lock), correct=len(neg))
                    or h5["undefined"] != dict(locked_in=sum(not x["lr_defined"] for x in lock),
                                               correct=sum(not x["lr_defined"] for x in neg))):
                bad.append(f"{a} counts")
            want = _h5_expected(u, comp)
            if not all(_near(h5["test"][f], want[f]) for f in ("est", "lo", "hi", "sd", "p")):
                bad.append(f"{a} test {h5['test']} vs {want}")
            for d in DETECTORS:
                if not _near(h5["versus"][d]["est"], _auc(lock, neg, LR) - _auc(lock, neg, d)):
                    bad.append(f"{a} versus {d}")
            for name in (LR, LR_IDS) + DETECTORS:
                if not _near(h5["auroc"][name]["est"], _auc(lock, neg, name)):
                    bad.append(f"{a} AUROC {name}")
            fin = [x for x in u if x["lr_defined"]]
            fneg, flock = ([x for x in fin if x["correct"]],
                           [x for x in fin if x["mode"] == "locked_in" and not x["correct"]])
            if not _near(h5["undefined_left_out"]["est"],
                         _auc(flock, fneg, LR) - _auc(flock, fneg, comp)):
                bad.append(f"{a} undefined left out")
            if a == T_EXPL[0]:
                e = [x for x in units[a] if PRIMARY[x["ds"]] == T_EXPL[1]]
                eneg = [x for x in e if x["correct"]]
                elock = [x for x in e if x["mode"] == "locked_in" and not x["correct"]]
                if not _near(h5["exploration"]["test"]["est"],
                             _auc(elock, eneg, LR) - _auc(elock, eneg, comp)):
                    bad.append("exploration")
        p = [data["h5"][a]["test"]["p"] for a in ARMS]
        lo_i = int(np.argmin(p))
        holm2 = [0.0, 0.0]
        holm2[lo_i] = min(1.0, 2 * p[lo_i])
        holm2[1 - lo_i] = max(holm2[lo_i], min(1.0, p[1 - lo_i]))
        check("H5: comparator, counts, the test (estimate, interval, SD, p) by an "
              "independent bootstrap, every paired difference and sensitivity equal plain "
              "loops", not bad, "; ".join(bad[:2]))
        check("H5: Holm over the two arms, and the readings",
              all(_near(data["h5"][a]["test"]["p_holm"], holm2[i]) for i, a in enumerate(ARMS))
              and all(data["h5"][a]["reading"] == h5_reading(data["h5"][a]["test"]["est"],
                                                             holm2[i])
                      for i, a in enumerate(ARMS)))

        # --- section 5: S9 -------------------------------------------------------------
        bad = []
        for a in ARMS:
            u = units[a]
            neg = [x for x in u if x["correct"]]
            inter = [x for x in u if x["mode"] == "interleaving" and not x["correct"]
                     and x["frozen"] != "frozen_untestable"]
            lock = [x for x in u if x["mode"] == "locked_in" and not x["correct"]]
            s9 = data["s9"][a]
            if s9["removed"] != sum(x["frozen"] == "frozen_untestable" for x in u):
                bad.append(f"{a} removed")
            for d in DETECTORS:
                x = s9["cells"][d]
                hyp = cert["hypotheses"][f"{d}|{a}"]
                sup = hyp["H1"].startswith("supported")
                if (not _near(x["est"], _auc(inter, neg, d) - _auc(lock, neg, d))
                        or x["certified"] != hyp["dIL"] or x["h1_supported"] != sup
                        or x["reading"] != (s9_reading(x["est"], x["lo"]) if sup else None)):
                    bad.append(f"{a} {d}")
        check("S9: the answers removed and every dIL equal plain loops; judged only where "
              "step 23's H1 is supported", not bad, "; ".join(bad[:3]))

        # --- section 6.1: S8a ----------------------------------------------------------
        labels = read_csv(clean / IN_LABELS)
        bad = []
        for a in ARMS:
            index = {x["key"]: x for x in units[a]}
            items = [dict(unit=index[(r["arm"], r["dataset"], r["qid"])], label=r["label"],
                          design=r["stratum"], N=int(r["stratum_size"]),
                          printed=r["in_23f_reports"] == "True", weight=float(r["weight"]))
                     for r in labels if r["arm"] == a]
            k = Counter(it["design"] for it in items)
            if any(abs(it["weight"] - it["N"] / k[it["design"]]) > 1e-12 for it in items):
                bad.append(f"{a} weights in the labels CSV")
            negs = [x for x in units[a] if x["correct"]]
            for tag, subset in (("all", items), ("unprinted", [it for it in items
                                                               if not it["printed"]])):
                got = (data["s8a"][a]["cells"] if tag == "all"
                       else data["s8a"][a]["unprinted"]["cells"])
                point, reps = _s8a_expected(negs, subset)
                for d in DETECTORS:
                    series = {lab: np.array([r[(d, lab)] for r in reps]) for lab in T_HAND}
                    series["dIL"] = series["I"] - series["L"]
                    series["dCL"] = series["C"] - series["L"]
                    est = {lab: point[(d, lab)] for lab in T_HAND}
                    est["dIL"], est["dCL"] = est["I"] - est["L"], est["C"] - est["L"]
                    for q in ("L", "I", "C", "dIL", "dCL"):
                        r_ = series[q][np.isfinite(series[q])]
                        lo, hi = (np.percentile(r_, ev.CI_LEVELS) if r_.size
                                  else (float("nan"), float("nan")))
                        x = got[d][q]
                        if not (_near(x["est"], est[q]) and _near(x["lo"], lo)
                                and _near(x["hi"], hi)
                                and x["undefined"] == int(ev.N_BOOT - r_.size)):
                            bad.append(f"{a} {tag} {d} {q}: {x} vs {est[q]}, {lo}, {hi}")
                    if got[d]["dCL"]["reading"] != dcl_reading(got[d]["dCL"]["est"],
                                                               got[d]["dCL"]["lo"]):
                        bad.append(f"{a} {tag} {d} dCL reading")
            s8 = data["s8a"][a]
            if (s8["n"] != {lab: sum(it["label"] == lab for it in items) for lab in "LICX"}
                    or s8["census"] != sorted(h for h in k if k[h] == next(
                        it["N"] for it in items if it["design"] == h))
                    or s8["unprinted"]["left_out"] != sum(it["printed"] for it in items)):
                bad.append(f"{a} counts or census")
        check("S8a: every design-weighted AUROC, dIL and dCL - point, interval, undefined "
              "draws - equals an independent bootstrap, with and without the printed items",
              not bad, "; ".join(bad[:2]))
        check("S8a's census is S1 on both arms (taken whole, held fixed), and an emptied "
              "stratum is reported", all(data["s8a"][a]["census"] == ["S1"] for a in ARMS)
              and "S1" in data["s8a"]["llada"]["unprinted"]["missing"])

        # --- section 6.2: S8b ----------------------------------------------------------
        want_items = Counter((a, c) for a, _ds, _q, _x, _y, c, why in HUMAN_ROWS if why == "used")
        want_tally = {f"{a}|{c}|{why}": n for (a, c, why), n in Counter(
            (a, c, why) for a, _ds, _q, _x, _y, c, why in HUMAN_ROWS if why).items()}
        s8b = data["s8b"]
        bad = []
        if s8b["items"] != {f"{a}|{lab}": want_items[(a, lab)] for a in ARMS for lab in "LIC"}:
            bad.append(f"items {s8b['items']}")
        if s8b["tally"] != want_tally:
            bad.append(f"tally {s8b['tally']}")
        both = {}
        for a in ARMS:
            for x in units[a]:
                both[x["key"]] = dict(x, stratum=(a,) + x["stratum"])
        negs = [x for x in both.values() if x["correct"]]
        pos = {lab: [both[(a, ds, q)] for a, ds, q, _x, _y, c, why in HUMAN_ROWS
                     if why == "used" and c == lab] for lab in "LIC"}
        for d in DETECTORS:
            x = s8b["pooled"][d]
            v = {lab: _auc(pos[lab], negs, d) for lab in "LIC"}
            if not (all(_near(x[lab]["est"], v[lab]) for lab in "LIC")
                    and _near(x["dIL"]["est"], v["I"] - v["L"])
                    and _near(x["dCL"]["est"], v["C"] - v["L"])):
                bad.append(f"pooled {d}")
            for a in ARMS:
                pa = {lab: [y for y in pos[lab] if y["key"][0] == a] for lab in "LI"}
                na = [y for y in negs if y["key"][0] == a]
                if not _near(x["by_arm"][a]["dIL"], _auc(pa["I"], na, d) - _auc(pa["L"], na, d)):
                    bad.append(f"{a} {d}")
        check("S8b: the human-consensus items by step 23's rule (pilot tokens, Phase C table) "
              "and every AUROC equal plain loops", not bad, "; ".join(bad[:2]))

        # --- section 7: Chimera and F-w within each mode -------------------------------
        bad = []
        for a in ARMS:
            blocks = [("confirmatory", set(T_CONF[a]))]
            if a == T_EXPL[0]:
                blocks.append(("exploration", {T_EXPL[1]}))
            for flag, attr in (("Chimera", "chimera"), ("F-w", "weak")):
                names = DETECTORS + ((LR,) if flag == "F-w" else ())
                for cname, dss in blocks:
                    u = [x for x in units[a] if PRIMARY[x["ds"]] in dss]
                    neg = [x for x in u if x["correct"]]
                    blk = data["flags"][a][flag][cname]
                    if blk["correct"] != len(neg):
                        bad.append(f"{a} {flag} {cname} correct")
                    for mode in T_MODES:
                        for tag, want in (("flagged", True), ("unflagged", False)):
                            pos = [x for x in u if not x["correct"] and x["mode"] == mode
                                   and x[attr] is want]
                            cell = blk["cells"][f"{mode}|{tag}"]
                            if cell["n"] != len(pos) or not all(
                                    _near(cell["auroc"][nm]["est"], _auc(pos, neg, nm))
                                    for nm in names):
                                bad.append(f"{a} {flag} {cname} {mode} {tag}")
        check("Chimera and F-w: every count and AUROC within each mode equals plain loops "
              "(LLaDA TriviaQA as its own row)", not bad, "; ".join(bad[:3]))

        # --- section 8, the outputs, the report -----------------------------------------
        f = data["framing"]
        dcl = {(d, a): data["s8a"][a]["cells"][d]["dCL"]["reading"] for d in DETECTORS
               for a in ARMS}
        check("the fixture holds a confirmed dCL (P, both arms) and a hand-L bound below 60 "
              "for LLaDA's P but not its hand I, so the framing test can tell them apart",
              all(data["s8a"][a]["cells"]["P"]["dCL"]["reading"] == "confirmed on hand labels"
                  for a in ARMS)
              and data["s8a"]["llada"]["cells"]["P"]["L"]["hi"] < 0.60
              <= data["s8a"]["llada"]["cells"]["P"]["I"]["hi"])
        check("the framing follows section 8 from the readings above",
              f["weakest_mode_not_confirmed"] == sorted(f"{d}/{a}" for (d, a), r in dcl.items()
                                                       if r != "confirmed on hand labels")
              and f["at_chance_llada"] == {
                  d: ("holds on hand labels" if _fin(data["s8a"]["llada"]["cells"][d]["L"]["hi"])
                      and data["s8a"]["llada"]["cells"][d]["L"]["hi"] < 0.60
                      else "worded 'on the classifier's labels'") for d in ("P", "C", "TRE")}
              and f["h5"] == {a: data["h5"][a]["reading"] for a in ARMS})
        rows_csv = read_csv(cctx.p(OUT_CSV))
        h5row = next(r for r in rows_csv if r["arm"] == "dream" and r["analysis"] == "H5"
                     and r["quantity"] == "delta:locked_in")
        check("the CSV: its columns, and H5's row equal to the JSON's",
              csv_header(cctx.p(OUT_CSV)) == CSV_FIELDS
              and float(h5row["estimate"]) == data["h5"]["dream"]["test"]["est"]
              and float(h5row["p_holm"]) == data["h5"]["dream"]["test"]["p_holm"])
        check("the JSON records the inputs: 23g-2's labels and JSON, 23d's consensus, 23f's "
              "table, step 23's script and 23g-2's pinned content",
              data["inputs"][IN_LABELS] == sha256_of(cctx.p(IN_LABELS))
              and data["inputs"][IN_HUMAN] == sha256_of(cctx.p(IN_HUMAN))
              and data["inputs"][IN_COUNTS] == sha256_of(cctx.p(IN_COUNTS))
              and data["inputs"][SCRIPT_23] == sha256_of(cctx.p(SCRIPT_23))
              and data["inputs"][SCRIPT_23G2 + " (content)"] == PINNED_23G2
              and data["step"] == STEP and data["preregistration"] == PREREG)
        all_qids = sorted({r["qid"] for r in read_csv(clean / IN_MODES)}
                          | {q for _a, _d, q, *_r in HAND_ROWS + HUMAN_ROWS})
        check("the report is aggregate: it names no qid",
              not g1.forbidden_in(report, [], all_qids))
        check("the report: one annotator on S8a, two on S8b, DEFINITIONAL on late regret's "
              "own flags, H5 the one test",
              all(t in report for t in (
                  "4. S8a - HAND LABELS, 23g (ONE ANNOTATOR; design-weighted)",
                  "5. S8b - HAND LABELS, 23d (TWO ANNOTATORS; the reference; sign only)",
                  "late regret partly defines F-s: DEFINITIONAL",
                  "late regret defines F-w: DEFINITIONAL",
                  "2. H5 - LATE REGRET AS A DETECTOR OF LOCKED-IN ERRORS (23h's one test)",
                  "Every S8a figure rests on one annotator (G4)")))
        before = {p_: p_.read_bytes() for p_ in (cctx.p(OUT_CSV), cctx.p(OUT_JSON))}
        code_r, lines_r = _quiet(build, cctx)
        check("a rerun passes and reproduces every byte, writing nothing new",
              code_r == 0 and all(p_.read_bytes() == b for p_, b in before.items())
              and sum(ln.strip().startswith("unchanged ") for ln in lines_r) == 2
              and not any(ln.strip().startswith("written ") for ln in lines_r))

        # --- each LOCK stops a broken input ---------------------------------------------
        print("")
        print("  Each LOCK stops a broken input, and nothing is written:")
        cases = [0]

        def broken(name: str, edit: Callable[[Path], None], lock: str, expect: str = "",
                   refreeze: bool = False, stale: Sequence[str] = (),
                   change: Optional[Callable[[Ctx], None]] = None,
                   patch: Optional[Callable[[], Callable[[], None]]] = None) -> None:
            """Copy the synthetic repo, break one thing, run the step: it must stop
            at `lock` and write neither output (a `stale` file found there stays as
            it was). `refreeze` rewrites the freeze after the edit; `change` edits
            the Ctx; `patch` replaces a statistic and returns its undo."""
            cases[0] += 1
            root = root0 / f"case{cases[0]:02d}"
            shutil.copytree(base, root)
            before = _tree_bytes(root)
            edit(root)
            if change is None and patch is None and _tree_bytes(root) == before:
                raise ValueError(f"case {cases[0]}: the edit changed nothing")
            if refreeze:
                _freeze(root, g1, g1ctx, m23f)
            c = ctx_for(root)
            if change:
                change(c)
            undo = patch() if patch else None
            try:
                code_b, lines_b = _quiet(build, c)
            finally:
                if undo:
                    undo()
            text = "\n".join(lines_b)
            stopped = (code_b == 1 and f"{lock} FAILED" in text
                       and (not expect or re.search(expect, text) is not None))
            kept = {c.p(rel) for rel in stale}
            nothing = (all(not p_.exists() for p_ in (c.p(OUT_CSV), c.p(OUT_JSON))
                           if p_ not in kept)
                       and all(p_.read_text(encoding="utf-8") == STALE for p_ in kept))
            check(name, stopped and nothing,
                  next((ln.strip() for ln in lines_b if "FAILED" in ln), "no stop"))

        def edit_text(rel: str, old: str, new: str) -> Callable[[Path], None]:
            def edit(root: Path) -> None:
                p_ = root / rel
                text = p_.read_text(encoding="utf-8")
                if old not in text:
                    raise ValueError(f"{rel}: {old!r} not found")
                p_.write_text(text.replace(old, new, 1), encoding="utf-8")
            return edit

        def append_text(rel: str, extra: str) -> Callable[[Path], None]:
            def edit(root: Path) -> None:
                with open(root / rel, "a", encoding="utf-8", newline="") as fh:
                    fh.write(extra)
            return edit

        def edit_csv(rel: str, change_: Callable[[List[dict]], None]) -> Callable[[Path], None]:
            return lambda root: _csv_edit(root / rel, change_)

        def edit_json(rel: str, change_: Callable[[dict], None]) -> Callable[[Path], None]:
            def edit(root: Path) -> None:
                obj = json.loads((root / rel).read_text(encoding="utf-8"))
                change_(obj)
                (root / rel).write_text(json.dumps(obj, indent=2), encoding="utf-8")
            return edit

        def first(cond: Callable[[dict], bool], field: str, value) -> Callable[[List[dict]], None]:
            def change_(rows_: List[dict]) -> None:
                next(r for r in rows_ if cond(r))[field] = value
            return change_

        def key_is(arm: str, ds: str, qid: str) -> Callable[[dict], bool]:
            return lambda r: (r["arm"], r["dataset"], r["qid"]) == (arm, ds, qid)

        broken("21a's scores changed after the freeze stop at LOCK 1",
               edit_csv(IN_TRE, first(key_is("dream", "hotpotqa", "hq_c1"), "tre", "9.9")),
               "LOCK 1", expect="DIFFER FROM THE FREEZE")
        broken("step 23's results changed after the freeze stop at LOCK 1",
               edit_json(IN_STEP23, lambda o: o["table"]["llada"]["P"]["locked_in"].update(
                   auroc=0.123456789)), "LOCK 1", expect="DIFFER FROM THE FREEZE")
        broken("an edited copy of step 23's script stops at LOCK 1",
               append_text(SCRIPT_23, "# edited\n"), "LOCK 1",
               expect=r"scripts/step23_per_mode\.py: edited")
        broken("src/evaluate.py with a changed object stops at LOCK 1",
               edit_text(MODULE_EVALUATE, "def auroc(", "def auroc_renamed("), "LOCK 1",
               expect=r"src/evaluate\.py: changed")
        broken("23g-2's labels with one letter changed stop at LOCK 1: the rebuild differs",
               edit_csv(IN_LABELS, lambda rows_: rows_[0].update(
                   label="I" if rows_[0]["label"] != "I" else "L")), "LOCK 1",
               expect=r"byte for byte: NO")
        broken("23d's human consensus changed after 23g-2 read it stops at LOCK 1",
               edit_csv(IN_HUMAN, first(key_is("llada", "hotpotqa", "hq_weak"),
                                        "human_consensus", "I")), "LOCK 1",
               expect=r"are the files it read \(their sha256\): NO")
        broken("23f's table changed after 23g-1 read it stops at LOCK 1",
               edit_csv(IN_COUNTS, first(key_is("dream", "triviaqa", "tq_c1"), "late_regret",
                                         "0.5")), "LOCK 1",
               expect=r"are the files it read \(their sha256\): NO")
        broken("a 23g-2 JSON from another script stops at LOCK 1",
               edit_json(IN_G2JSON, lambda o: o.update(script_content_sha256="0" * 64)),
               "LOCK 1", expect=r"are the files it read \(their sha256\): NO")
        broken("a 23g-2 JSON of another step stops at LOCK 1",
               edit_json(IN_G2JSON, lambda o: o.update(step="23g-1")),
               "LOCK 1", expect=r"are the files it read \(their sha256\): NO")
        broken("a 23g-2 JSON that read another 23f table stops at LOCK 1",
               edit_json(IN_G2JSON, lambda o: o["inputs"].update({IN_COUNTS: "0" * 64})),
               "LOCK 1", expect=r"are the files it read \(their sha256\): NO")
        broken("a 23g-2 JSON that read another human consensus stops at LOCK 1",
               edit_json(IN_G2JSON, lambda o: o["inputs"].update({IN_HUMAN: "0" * 64})),
               "LOCK 1", expect=r"are the files it read \(their sha256\): NO")

        def no_outputs(root: Path) -> None:
            (root / IN_LABELS).unlink()
            (root / IN_G2JSON).unlink()
        broken("23g-2's outputs not on the Volume stop at LOCK 1, saying run 23g-2 first",
               no_outputs, "LOCK 1", expect="run step 23g-2 first")
        broken("an edited copy of 23g-2's script stops at LOCK 1",
               append_text(SCRIPT_23G2, "# edited\n"), "LOCK 1",
               expect="NOT 23g-2 AS DELIVERED")
        broken("no freeze manifest stops at LOCK 1",
               lambda root: (root / "outputs" / "tables" / freeze.MANIFEST_NAME).unlink(),
               "LOCK 1", expect="no freeze manifest")
        broken("a changed frozen trajectory list stops at LOCK 1",
               append_text("outputs/tables/" + freeze.TRAJ_LIST_NAME, "\n"), "LOCK 1",
               expect="MISSING OR CHANGED")

        def flip(o: dict) -> None:
            x = o["hypotheses"]["TRE|dream"]
            x["H1"] = "not supported" if x["H1"].startswith("supported") else "supported, < 10 pts"
        broken("step 23's results with one AUROC changed by 1e-12 (refrozen) stop at LOCK 2: "
               "AUROCs are compared exactly",
               edit_json(IN_STEP23, lambda o: o["table"]["llada"]["TRE"]["locked_in"].update(
                   auroc=o["table"]["llada"]["TRE"]["locked_in"]["auroc"] + 1e-12)),
               "LOCK 2", refreeze=True, expect=r"the table: 59 / 60")
        broken("step 23's results with one count changed (refrozen) stop at LOCK 2",
               edit_json(IN_STEP23, lambda o: o["table"]["dream"]["TRE"]["interleaving"].update(
                   n_pos=o["table"]["dream"]["TRE"]["interleaving"]["n_pos"] + 1)),
               "LOCK 2", refreeze=True, expect=r"the table: 59 / 60")
        broken("step 23's results with one interval changed by 1e-6 (refrozen) stop at LOCK 2",
               edit_json(IN_STEP23, lambda o: o["table"]["llada"]["DynHD"]["all wrong"].update(
                   ci95=[o["table"]["llada"]["DynHD"]["all wrong"]["ci95"][0] + 1e-6,
                         o["table"]["llada"]["DynHD"]["all wrong"]["ci95"][1]])),
               "LOCK 2", refreeze=True, expect=r"the table: 59 / 60")
        broken("step 23's results with S8's dIL changed (refrozen) stop at LOCK 2",
               edit_json(IN_STEP23, lambda o: o["hand"]["pooled"]["TRE"].update(
                   dIL=o["hand"]["pooled"]["TRE"]["dIL"] + 1e-9)),
               "LOCK 2", refreeze=True, expect=r"4 / 5 detectors as step 23's")
        broken("step 23's results with S8's reading flipped (refrozen) stop at LOCK 2",
               edit_json(IN_STEP23, lambda o: o["hand"]["pooled"]["P"].update(
                   consistent=not o["hand"]["pooled"]["P"]["consistent"])),
               "LOCK 2", refreeze=True, expect=r"4 / 5 detectors as step 23's")
        broken("step 23's results with one H1 reading changed (refrozen) stop at LOCK 2",
               edit_json(IN_STEP23, flip), "LOCK 2", refreeze=True,
               expect=r"H1, H2, H3: 9 / 10")
        broken("step 23's results with S8's items changed (refrozen) stop at LOCK 2",
               edit_json(IN_STEP23, lambda o: o["hand"]["tally"].update(
                   {"llada|L|used": o["hand"]["tally"]["llada|L|used"] + 1})),
               "LOCK 2", refreeze=True, expect=r"items as step 23 used them: NO")
        broken("a row missing from 21a's scores (refrozen) stops at LOCK 2",
               edit_csv(IN_TRE, lambda rows_: rows_.pop(5)), "LOCK 2", refreeze=True,
               expect=r"step21a TRE\s+[\d,]+\s+1\s+0\s+0\s")

        def resave(root: Path) -> None:
            import dataclasses
            from src import logging_patch
            p_ = root / PILOT_REL / "hotpotqa_hq_weak.npz"
            traj = logging_patch.Trajectory.load(p_)
            dataclasses.replace(traj, question=traj.question + " ").save(p_)
        broken("a pilot trajectory that is not the frozen file stops at LOCK 2",
               resave, "LOCK 2", expect=r"hotpotqa_hq_weak\.npz: not the frozen file")

        def other_counts(c: Ctx) -> None:
            c.expected = {a: dict(v) for a, v in c.expected.items()}
            rows_, wrong = c.expected["dream"]["triviaqa"]
            c.expected["dream"]["triviaqa"] = (rows_ + 1, wrong)
        broken("step 18f's counts other than step 23's stop at LOCK 2",
               lambda root: None, "LOCK 2", change=other_counts,
               expect=r"as step 23 recorded: NO")

        def renamed_consensus(root: Path) -> None:
            text = (root / IN_HUMAN).read_text(encoding="utf-8")
            (root / IN_HUMAN).write_text(text.replace("human_consensus", "consensus", 1),
                                         encoding="utf-8")
            g2j = json.loads((root / IN_G2JSON).read_text(encoding="utf-8"))
            g2j["inputs"][IN_HUMAN] = sha256_of(root / IN_HUMAN)
            (root / IN_G2JSON).write_text(json.dumps(g2j, indent=1, sort_keys=True) + "\n",
                                          encoding="utf-8")
        broken("a human consensus without its human_consensus column stops at LOCK 3",
               renamed_consensus, "LOCK 3", expect=r"lacks \['human_consensus'\]")

        def other_run2(c: Ctx) -> None:
            c.run2[("llada", "hotpotqa")]["dropped"] += 1
        broken("23f run 2's counts other than the table's stop at LOCK 3",
               lambda root: None, "LOCK 3", change=other_run2,
               expect=r"differ from 23f run 2's")

        def patch_global(name: str, value) -> Callable[[], Callable[[], None]]:
            def apply() -> Callable[[], None]:
                g = globals()
                saved = g[name]
                g[name] = value

                def undo() -> None:
                    g[name] = saved
                return undo
            return apply

        def patch_attr(cls, name: str, value) -> Callable[[], Callable[[], None]]:
            def apply() -> Callable[[], None]:
                saved = cls.__dict__[name]
                setattr(cls, name, value)
                return lambda: setattr(cls, name, saved)
            return apply

        broken("undefined late regret left undefined stops at LOCK 4",
               lambda root: None, "LOCK 4",
               patch=patch_global("nan_as_zero", lambda v: np.asarray(v, dtype=float)),
               expect="FAIL  undefined late regret scores 0")
        init = DesignAUROC.__init__

        def unweighted(self, *args, **kwargs):
            init(self, *args, **kwargs)
            self.pos_weight = np.ones_like(self.pos_weight)
        broken("an S8a AUROC that ignores the design weights stops at LOCK 4",
               lambda root: None, "LOCK 4", patch=patch_attr(DesignAUROC, "__init__", unweighted),
               expect="FAIL  weighted AUROC")

        def draw_all(self, rng):
            neg = [rng.integers(0, c.size, c.size) if c.size else np.empty(0, dtype=np.int64)
                   for c in self.neg_cells]
            parts = [cell[rng.integers(0, cell.size, cell.size)] for _h, cell in self.design_cells]
            return neg, (np.concatenate(parts) if parts else np.empty(0, dtype=np.int64))
        broken("a bootstrap that resamples S1 too stops at LOCK 4",
               lambda root: None, "LOCK 4", patch=patch_attr(DesignAUROC, "draw", draw_all),
               expect="FAIL  a stratum taken whole is held fixed")

        def older(rel: str) -> Callable[[Path], None]:
            def edit(root: Path) -> None:
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(STALE, encoding="utf-8")
            return edit
        for rel in (OUT_CSV, OUT_JSON):
            broken(f"a different {Path(rel).name} already on disk is never replaced; nothing "
                   f"is written", older(rel), "WRITING", stale=(rel,))

        # a comment in src/evaluate.py is allowed: its fingerprints are unchanged
        root = root0 / "textonly"
        shutil.copytree(base, root)
        append_text(MODULE_EVALUATE, "\n# a comment only\n")(root)
        code_t, lines_t = _quiet(build, ctx_for(root))
        check("a comment added to src/evaluate.py passes LOCK 1 ('text only') and the run "
              "completes", code_t == 0 and any("src/evaluate.py: text only" in ln
                                                for ln in lines_t),
              next((ln.strip() for ln in lines_t if "FAILED" in ln), ""))
        print(f"  ({time.time() - t0:.0f} s on the synthetic repo)")
    finally:
        work.cleanup()
    print("")
    print("  ALL TESTS PASSED" if ok else "  SOME TESTS FAILED")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 23h-1: the per-mode table v2")
    ap.add_argument("--test", action="store_true",
                    help="regression tests on a synthetic repo, no data")
    args = ap.parse_args(argv)
    if args.test:
        return _test()
    return build(Ctx(root=config.REPO_ROOT))


if __name__ == "__main__":
    sys.exit(main())
