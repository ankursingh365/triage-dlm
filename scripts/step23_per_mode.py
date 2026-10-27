#!/usr/bin/env python3
"""
Step 23b - the per-failure-mode table: THE RESULT
=================================================

    python scripts/step23_per_mode.py --test
    modal run modal_app.py::run_cpu --script step23_per_mode.py

CPU only, a few minutes. Trains nothing. Reads the label and score tables,
plus the trajectories of LLaDA's hand-labelled items (S8), and nothing else.

What this step answers
----------------------
Do trajectory-based hallucination detectors see LOCKED-IN errors - wrong
answers the model holds from the first denoising round to the last? The
thesis predicts that they do not: such a trajectory contains no hesitation
for an entropy- or trajectory-based detector to read. The same detectors
should work on INTERLEAVING, where the trajectory held the right answer and
then dropped it.

Everything below was fixed in claude/step23a-preregistration.md (2026-09-26,
with an addendum of operational definitions written 2026-09-27) BEFORE any
per-mode number existed. This script implements that document and nothing
else: no detector, label, stratum, margin or test is chosen here.

The analysis, in one screen
---------------------------
  rows         TriviaQA + HotpotQA, both arms (CommonsenseQA stays out)
  labels       step18f_final_modes.csv (gate 2 = M3)
  positives    the wrong answers of ONE mode; negatives = the correct answers
  detectors    P   Ave Entropy, TraceDet's definition       (step 19c / 20)
               C   Ave Entropy, content positions only      (step 19c)
               TRE                                          (step 21a)
               TraceDet, DynHD - our reimplementations, out-of-fold (22c)
  AUROC        ties 1/2; a positive is compared only with negatives of the
               SAME dataset and the SAME step-22c fold, so one model ranks
               both sides of every pair; pair-weighted over those strata;
               the five detectors are scored on identical pairs
  intervals    1,000 class-stratified bootstrap replicates, seed config.SEED,
               drawn inside every (stratum x class) cell; one replicate is
               shared by all detectors and modes, so every contrast is paired
  H1 primary   dIL = AUROC(interleaving) - AUROC(locked_in) > 0
               10 tests (5 detectors x 2 arms), Holm; predicted >= 10 points
               for P, C and TRE
  H2           locked_in near chance: upper 95% bound < 0.60
  H3           dCL = AUROC(inconsistent) - AUROC(locked_in) > 0, Holm
  S1-S8        each dataset alone; mean of the two; M0 labels; without
               lenient-correct; without untestable; length terciles; no fold
               strata; the hand labels (rule-independent)
  circularity  Spearman rho with stable_top3 / cands_top3 on wrong answers;
               |rho| > 0.80 flags a detector 'definitional'

THE LOCKS
=========
  LOCK 4  runs FIRST, on simulated data: the fast pair engine equals
          src/evaluate.auroc_stratified (random, tie-heavy strata) on the
          point AND on every bootstrap replicate; Holm and the p-value on
          known answers; 95% interval coverage of one fold-stratified AUROC
          and of a paired mode contrast, 400 simulated datasets each
  LOCK 1  the labels: certified cells, known modes, and step 18f's primary
          counts (LLaDA 1,484 / 308 / 2,898; Dream 3,164 / 242 / 2,950)
  LOCK 2  the scores: steps 19c, 21a and 22c join the label table one to
          one, agree on every correct flag, are finite; folds 0-4
  LOCK 3  the scores are the certified ones: step 22's per-dataset AUROCs
          (P, C, TRE) and step 22c's (TraceDet, DynHD), reproduced EXACTLY

OUTPUTS
=======
  outputs/tables/step23_per_mode.csv   every AUROC and contrast, long format
  outputs/tables/step23_per_mode.json  every number, check and verdict
  outputs/step23_per_mode.txt          this report

Regression tests (no data needed):  python scripts/step23_per_mode.py --test
"""

import csv
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
try:
    from src import config
    from src import evaluate as ev
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Inputs and outputs
# ---------------------------------------------------------------------------
TABLE_CSV = config.TAB_DIR / "step18f_final_modes.csv"
FEATURES_CSV = config.TAB_DIR / "step19c_features.csv"
TRE_CSV = config.TAB_DIR / "step21a_tre_scores.csv"
OOF_CSV = config.TAB_DIR / "step22c_oof_scores.csv"
STEP22_JSON = config.TAB_DIR / "step22_overall.json"
STEP22C_JSON = config.TAB_DIR / "step22c_oof.json"
HAND_CSV = config.TAB_DIR / "step18f_hand_eval.csv"

OUT_CSV = config.TAB_DIR / "step23_per_mode.csv"
OUT_JSON = config.TAB_DIR / "step23_per_mode.json"
REPORT_PATH = config.OUT_DIR / "step23_per_mode.txt"

# LLaDA's hand-labelled items were read by the annotators from the PILOT
# trajectories (step 9). S8 uses such an item only if its Phase C trajectory
# ends in the same tokens.
LLADA_PHASEC = config.TRAJ_DIR / "phasec" / config.RUN_TAG
LLADA_SUBDIR = {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa"}
PILOT_DIR = config.TRAJ_DIR / "step9" / config.RUN_TAG

# ---------------------------------------------------------------------------
#  The design - every value below is quoted from the pre-registration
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
# Step 18f run 2, primary rows: (locked_in, interleaving, correct).
PRIMARY_COUNTS = {"llada": (1484, 308, 2898), "dream": (3164, 242, 2950)}

MODES = ("locked_in", "interleaving", "inconsistent", "echo", "degenerate")
CLASS = {"correct": 0, **{m: i + 1 for i, m in enumerate(MODES)}}
# A "set" is a positive class, or all of them: set 0 = every wrong answer,
# set j = MODES[j - 1]. So a mode's set index equals its class code.
SETS = ("all wrong",) + MODES
S_L, S_I, S_INC = CLASS["locked_in"], CLASS["interleaving"], CLASS["inconsistent"]

DETECTORS = ("P", "C", "TRE", "TraceDet", "DynHD")
DETECTOR_TEXT = {
    "P": "Ave Entropy, TraceDet's definition (all positions x all rounds)",
    "C": "Ave Entropy, content positions only",
    "TRE": "TRE (step 21a, exact)",
    "TraceDet": "TraceDet, our reimplementation, out-of-fold (step 22c)",
    "DynHD": "DynHD, our reimplementation, out-of-fold (step 22c)",
}
TRAINING_FREE = ("P", "C", "TRE")
K_FOLDS = 5

NEAR_CHANCE = 0.60           # H2: 'near chance' if the upper 95% bound is below
PREDICTED_SIZE = 0.10        # H1: the predicted size of dIL (P, C, TRE)
ALPHA = 0.05                 # family-wise, Holm, per hypothesis
DEFINITIONAL_RHO = 0.80      # 19c's near-copy line
N_BOOT = ev.N_BOOT
SEED = config.SEED
COVERAGE_SIMS = 400
COVERAGE_BAND = (0.91, 0.99)

# The sensitivity analyses, in the order they are printed. S1 and S2 come
# from the primary's replicates; the others resample on their own.
SENSITIVITY = (
    ("S1_triviaqa", "S1 TriviaQA only"),
    ("S1_hotpotqa", "S1 HotpotQA only"),
    ("S2", "S2 mean of the two"),
    ("S3", "S3 M0 labels"),
    ("S4", "S4 no lenient-correct"),
    ("S5", "S5 no untestable"),
    ("S6", "S6 length terciles"),
    ("S7", "S7 no fold strata"),
    ("S8", "S8 hand labels"),
)
ROBUST_WITH_INTERVAL = ("S2", "S3", "S4", "S5", "S6", "S7")
ROBUST_SIGN_ONLY = ("S1_triviaqa", "S1_hotpotqa", "S8")

_lines: list = []


def say(text: str = "") -> None:
    print(text, flush=True)
    _lines.append(text)


def rule(char: str = "=") -> None:
    say(char * 78)


def finish(code: int) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {REPORT_PATH}")
    sys.exit(code)


# ===========================================================================
#  The pair engine
# ===========================================================================

class PairEngine:
    """Pair-weighted AUROCs of many detectors on many positive classes at once.

    One ANALYSIS is a set of rows. Every row carries
        a class     0 = a correct answer (the negatives); 1..K = a positive
                    class (a failure mode, or a hand label)
        a stratum   a positive is only ever compared with the negatives of
                    its own stratum (dataset x fold, in the primary)
        a group     the unit of a per-group value (the dataset, for S1/S2);
                    every stratum lies inside exactly one group
    and every detector enters as DENSE INTEGER RANKS of its scores, ties
    kept, so every comparison below is exact.

    For one draw of the rows the engine returns, per (detector, class, group),
    TWICE the Mann-Whitney U summed over the group's strata:

        2U = sum over positives of (#negatives below) + (#negatives at or below)

    an integer, so nothing is lost to rounding. The number of pairs D per
    (class, group) is fixed by the class-stratified design - every replicate
    keeps each (stratum x class) cell's size - so AUROC = 2U / 2D for every
    aggregation, and src/evaluate.auroc_stratified is reproduced exactly
    (LOCK 4).

    Speed: one sort of the drawn negatives per detector and two searchsorted
    calls for all drawn positives, whatever the number of strata. A negative
    of stratum s is keyed s * BIG + rank, so a positive's position in the
    sorted keys also counts every negative of the lower strata; that count is
    fixed per stratum (`before`) and subtracted.
    """

    def __init__(self, ranks: np.ndarray, rows, cls, stratum, group,
                 n_classes: int = 0):
        self.ranks = np.asarray(ranks, dtype=np.int64)          # (n_det, N)
        rows = np.asarray(rows, dtype=np.int64)
        cls = np.asarray(cls, dtype=np.int64)
        stratum = np.asarray(stratum, dtype=np.int64)
        group = np.asarray(group, dtype=np.int64)
        if not (rows.size == cls.size == stratum.size == group.size):
            raise ValueError("rows, cls, stratum and group differ in length")
        self.n_det = self.ranks.shape[0]
        self.big = int(self.ranks.max(initial=0)) + 2
        s_ids, s_of_row = np.unique(stratum, return_inverse=True)
        n_str = s_ids.size
        g_of_s = np.empty(n_str, dtype=np.int64)
        for s in range(n_str):
            gs = np.unique(group[s_of_row == s])
            if gs.size != 1:
                raise ValueError("a pair stratum lies in more than one group")
            g_of_s[s] = gs[0]
        self.group_ids, g_idx = np.unique(g_of_s, return_inverse=True)
        self.n_groups = self.group_ids.size
        # At least `n_classes` classes, so an analysis in which a class happens
        # to be empty still has the same shape (its AUROC is then NaN).
        self.n_classes = max(int(cls.max(initial=0)) + 1, int(n_classes))

        self.stratum_group = g_idx.astype(np.int64)          # stratum -> group index
        # Cells in (stratum, class) order - the order the bootstrap draws them.
        self.cells, self.cell_info, self.neg_names, self.pos_names = {}, {}, [], []
        neg_s, pos_s, pos_c, pos_g = [], [], [], []
        n_neg = np.zeros(n_str, dtype=np.int64)
        n_pos = np.zeros((self.n_classes, n_str), dtype=np.int64)
        for s in range(n_str):
            in_s = s_of_row == s
            for c in np.unique(cls[in_s]):
                members = rows[in_s & (cls == c)]
                name = f"s{s}|c{c}"
                self.cells[name] = members
                self.cell_info[name] = (s, int(c))
                if c == 0:
                    self.neg_names.append(name)
                    n_neg[s] = members.size
                    neg_s.append(np.full(members.size, s))
                else:
                    self.pos_names.append(name)
                    n_pos[c, s] = members.size
                    pos_s.append(np.full(members.size, s))
                    pos_c.append(np.full(members.size, c))
                    pos_g.append(np.full(members.size, g_idx[s]))

        def cat(parts):
            return (np.concatenate(parts).astype(np.int64) if parts
                    else np.empty(0, dtype=np.int64))

        neg_s, pos_s, pos_c, pos_g = cat(neg_s), cat(pos_s), cat(pos_c), cat(pos_g)
        before = np.concatenate([[0], np.cumsum(n_neg)[:-1]]).astype(np.int64)
        self.neg_key = neg_s * self.big
        self.pos_key = pos_s * self.big
        self.pos_before2 = 2 * before[pos_s]
        self.pos_cg = pos_c * self.n_groups + pos_g
        # Pairs, positives and negatives per (class, group): fixed by design.
        self.pairs = np.zeros((self.n_classes, self.n_groups))
        self.n_pos = np.zeros((self.n_classes, self.n_groups), dtype=np.int64)
        self.n_neg = np.zeros(self.n_groups, dtype=np.int64)
        for s in range(n_str):
            self.pairs[:, g_idx[s]] += n_pos[:, s] * n_neg[s]
            self.n_pos[:, g_idx[s]] += n_pos[:, s]
            self.n_neg[g_idx[s]] += n_neg[s]

    # --- the statistic --------------------------------------------------------

    def __call__(self, idx: dict) -> np.ndarray:
        """Twice-U per (detector, class, group) for one draw, flattened."""
        empty = np.empty(0, dtype=np.int64)
        neg = (np.concatenate([self.cells[n][idx[n]] for n in self.neg_names])
               if self.neg_names else empty)
        pos = (np.concatenate([self.cells[n][idx[n]] for n in self.pos_names])
               if self.pos_names else empty)
        size = self.n_classes * self.n_groups
        out = np.zeros((self.n_det, size))
        for k in range(self.n_det):
            r = self.ranks[k]
            keys = self.neg_key + r[neg]
            keys.sort()
            probe = self.pos_key + r[pos]
            twice_u = (np.searchsorted(keys, probe, side="left")
                       + np.searchsorted(keys, probe, side="right")
                       - self.pos_before2)
            out[k] = np.bincount(self.pos_cg, weights=twice_u, minlength=size)
        return out.ravel()

    def bootstrap(self, seed: int = SEED, n_boot: int = N_BOOT):
        """(point, replicates) of twice-U, shaped (n_det, C, G) and
        (n_boot, n_det, C, G), through src/evaluate.bootstrap_statistic."""
        strata = {name: members.size for name, members in self.cells.items()}
        point, reps = ev.bootstrap_statistic(strata, self, seed, n_boot)
        shape = (self.n_det, self.n_classes, self.n_groups)
        return point.reshape(shape), reps.reshape((-1,) + shape)

    # --- from twice-U to AUROCs ------------------------------------------------

    def _sets(self, u2: np.ndarray):
        """Prepend set 0 (every positive class) to the class axis."""
        over = u2[..., 1:, :].sum(axis=-2, keepdims=True)
        u = np.concatenate([over, u2[..., 1:, :]], axis=-2)
        d = np.concatenate([self.pairs[1:].sum(axis=0, keepdims=True),
                            self.pairs[1:]], axis=0)
        return u, d

    def auroc_groups(self, u2: np.ndarray) -> np.ndarray:
        """AUROC per (detector, set, group); NaN where a group has no pairs."""
        u, d = self._sets(u2)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(d > 0, u / (2.0 * d), np.nan)

    def auroc_pooled(self, u2: np.ndarray) -> np.ndarray:
        """AUROC per (detector, set), pair-weighted over every stratum."""
        u, d = self._sets(u2)
        den = d.sum(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, u.sum(axis=-1) / (2.0 * den), np.nan)

    def auroc_mean(self, u2: np.ndarray) -> np.ndarray:
        """AUROC per (detector, set): unweighted mean over the groups."""
        g = self.auroc_groups(u2)
        ok = ~np.isnan(g)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(ok.any(axis=-1),
                            np.where(ok, g, 0.0).sum(axis=-1) / ok.sum(axis=-1),
                            np.nan)

    def set_counts(self):
        """(n_pos per set and group, n_neg per group)."""
        n = self.n_pos[1:]
        return np.concatenate([n.sum(axis=0, keepdims=True), n], axis=0), self.n_neg


# ===========================================================================
#  Tests, verdicts and small helpers
# ===========================================================================

def dense_ranks(x) -> np.ndarray:
    """0, 1, 2, ... in score order; equal scores share a rank."""
    return np.unique(np.asarray(x, dtype=float), return_inverse=True)[1].astype(np.int64)


def two_sided_p(estimate: float, sd: float) -> float:
    """Normal approximation with the bootstrap SD, two-sided."""
    if not (math.isfinite(estimate) and math.isfinite(sd)):
        return float("nan")
    if sd <= 0:
        return 0.0 if estimate != 0 else 1.0
    return math.erfc(abs(estimate) / sd / math.sqrt(2.0))


def holm(p) -> np.ndarray:
    """Holm's step-down adjusted p-values (family-wise), in input order. A
    missing p-value counts as 1 - it can never make another test pass."""
    p = np.asarray(p, dtype=float)
    p = np.where(np.isfinite(p), p, 1.0)
    order = np.argsort(p, kind="stable")
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def terciles(values) -> np.ndarray:
    """0 / 1 / 2 by the 1/3 and 2/3 quantiles; ties go to the lower bin."""
    v = np.asarray(values, dtype=float)
    q1, q2 = np.quantile(v, [1.0 / 3.0, 2.0 / 3.0])
    return (v > q1).astype(np.int64) + (v > q2).astype(np.int64)


def h1_reading(delta: float, p_holm: float) -> str:
    """'>= 10 pts' is the predicted size; '< 10 pts' is real but smaller."""
    if delta > 0 and p_holm < ALPHA:
        return ("supported, >= 10 pts" if delta >= PREDICTED_SIZE
                else "supported, < 10 pts")
    return "not supported"


def h2_reading(point: float, hi: float) -> str:
    if hi < NEAR_CHANCE:
        r = "near chance"
    elif point < NEAR_CHANCE:
        r = "weak"
    else:
        r = "detects"
    return r + (", inverted" if hi < 0.5 else "")


def h3_reading(delta: float, p_holm: float) -> str:
    return "supported" if delta > 0 and p_holm < ALPHA else "not supported"


def framing(cells: dict) -> tuple:
    """The addendum's operational rule. `cells`: {(detector, arm): (h1_ok,
    h2_reading)}. Returns (verdict, cells showing the blind spot)."""
    shown = [c for c, (h1_ok, h2) in cells.items()
             if h1_ok and h2.startswith("near chance")]
    tf = [(d, a) for d in TRAINING_FREE for a in ARMS]
    if not any(cells[c][0] for c in tf) and not any(
            cells[c][1].startswith("near chance") for c in tf):
        return "withdrawn", shown
    if all(c in shown for c in tf):
        return "holds for every training-free detector on both arms", shown
    return "restricted to the cells listed", shown


def ci(reps: np.ndarray):
    """(2.5, 97.5) percentiles along axis 0 - src/evaluate's convention."""
    lo, hi = np.percentile(reps, ev.CI_LEVELS, axis=0)
    return lo, hi


def fmt_p(p: float) -> str:
    if not math.isfinite(p):
        return "     n/a"
    return "  <1e-15" if p < 1e-15 else f"{p:8.1e}"


def pts(x: float) -> str:
    return "  n/a" if not math.isfinite(x) else f"{100 * x:5.1f}"


def dpts(x: float) -> str:
    return "   n/a" if not math.isfinite(x) else f"{100 * x:+6.1f}"


# ===========================================================================
#  LOCK 4 - the statistics, on simulated data (runs first)
# ===========================================================================

def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def lock4(sims: int = COVERAGE_SIMS) -> tuple:
    """Known answers and coverage. Returns (ok, details)."""
    rng = np.random.default_rng(23)
    ok = True
    det = {}

    def check(name: str, good: bool, note: str = "") -> None:
        nonlocal ok
        ok = ok and bool(good)
        det[name] = bool(good)
        say(f"    {'ok  ' if good else 'FAIL'}  {name}{('   ' + note) if note else ''}")

    # (1) The engine against src/evaluate on random, tie-heavy problems:
    # every (detector, set, group), the pooled value and the group mean.
    worst = 0.0
    for _ in range(200):
        n = int(rng.integers(40, 300))
        n_det = int(rng.integers(1, 4))
        scores = rng.integers(0, 8, size=(n_det, n)).astype(float)
        ranks = np.vstack([dense_ranks(s) for s in scores])
        cls = rng.integers(0, 4, n)
        n_groups = int(rng.integers(1, 3))
        group = rng.integers(0, n_groups, n)
        stratum = group * 10 + rng.integers(0, int(rng.integers(1, 5)), n)
        rows = np.arange(n)
        eng = PairEngine(ranks, rows, cls, stratum, group)
        u2 = eng(dict((k, np.arange(v.size)) for k, v in eng.cells.items()))
        u2 = u2.reshape(eng.n_det, eng.n_classes, eng.n_groups)
        got_g, got_p = eng.auroc_groups(u2), eng.auroc_pooled(u2)
        got_m = eng.auroc_mean(u2)
        for k in range(eng.n_det):
            for si in range(eng.n_classes):          # set 0 = all positives
                want_by_g = []
                for gi, g in enumerate(eng.group_ids):
                    gl = []
                    for s in np.unique(stratum[group == g]):
                        neg = scores[k][(stratum == s) & (cls == 0)]
                        sel = (cls > 0) if si == 0 else (cls == si)
                        pos = scores[k][(stratum == s) & sel]
                        gl.append((pos, neg))
                    want_by_g.append(gl)
                    want = ev.auroc_stratified(gl)
                    got = got_g[k, si, gi]
                    if math.isnan(want) != math.isnan(got):
                        worst = max(worst, 1.0)
                    elif not math.isnan(want):
                        worst = max(worst, abs(want - got))
                allg = [p for gl in want_by_g for p in gl]
                want_p = ev.auroc_stratified(allg)
                if not math.isnan(want_p):
                    worst = max(worst, abs(want_p - got_p[k, si]))
                vals = [ev.auroc_stratified(gl) for gl in want_by_g]
                vals = [v for v in vals if not math.isnan(v)]
                if vals:
                    worst = max(worst, abs(np.mean(vals) - got_m[k, si]))
    check("pair engine = evaluate.auroc_stratified (200 random tie-heavy problems)",
          worst < 1e-12, f"largest difference {worst:.1e}")

    # (2) ... and on every bootstrap replicate (resamples create ties too):
    # the same draws, scored once by the engine and once by auroc_stratified.
    n = 240
    scores = rng.integers(0, 6, size=(2, n)).astype(float)
    ranks = np.vstack([dense_ranks(s) for s in scores])
    cls = rng.integers(0, 3, n)
    group = rng.integers(0, 2, n)
    stratum = group * 5 + rng.integers(0, 5, n)
    eng = PairEngine(ranks, np.arange(n), cls, stratum, group)
    _pt, reps = eng.bootstrap(seed=5, n_boot=60)
    fast = eng.auroc_groups(reps).reshape(60, -1)

    def slow(idx):
        out = []
        for k in range(eng.n_det):
            for si in range(eng.n_classes):            # set 0 = every positive
                for gi in range(eng.n_groups):
                    gl = []
                    for st in np.flatnonzero(eng.stratum_group == gi):
                        nn = f"s{st}|c0"
                        neg = (scores[k][eng.cells[nn][idx[nn]]] if nn in eng.cells
                               else np.empty(0))
                        parts = [eng.cells[nm][idx[nm]]
                                 for nm, (ss, cc) in eng.cell_info.items()
                                 if ss == st and cc > 0 and (si == 0 or cc == si)]
                        pos = (scores[k][np.concatenate(parts)] if parts
                               else np.empty(0))
                        gl.append((pos, neg))
                    out.append(ev.auroc_stratified(gl))
        return out

    _p2, slow_reps = ev.bootstrap_statistic(
        {nm: m.size for nm, m in eng.cells.items()}, slow, 5, n_boot=60)
    both = ~np.isnan(fast) & ~np.isnan(slow_reps)
    same_nan = np.array_equal(np.isnan(fast), np.isnan(slow_reps))
    diff = float(np.max(np.abs(fast[both] - slow_reps[both]))) if both.any() else 0.0
    check("pair engine = evaluate.auroc_stratified on 60 bootstrap replicates",
          same_nan and diff < 1e-12, f"largest difference {diff:.1e}")

    # (3) Pairing: a detector against an identical copy differs by 0 everywhere.
    eng2 = PairEngine(np.vstack([ranks[0], ranks[0]]), np.arange(n), cls, stratum, group)
    _pt, reps = eng2.bootstrap(seed=6, n_boot=100)
    a = eng2.auroc_pooled(reps)
    check("paired replicates: a detector minus its copy is 0 in every replicate",
          np.all(a[:, 0] == a[:, 1]))

    # (4) Holm and the p-value on known answers.
    got = holm([0.01, 0.04, 0.03, 0.005])
    check("Holm: (0.01, 0.04, 0.03, 0.005) -> (0.03, 0.06, 0.06, 0.02)",
          np.allclose(got, [0.03, 0.06, 0.06, 0.02], atol=1e-15))
    check("p-value: z = 1.959964 -> 0.05; z = 0 -> 1",
          abs(two_sided_p(1.959964, 1.0) - 0.05) < 1e-6
          and two_sided_p(0.0, 1.0) == 1.0)
    check("terciles: ties go to the lower bin",
          terciles([1, 1, 1, 2, 3, 3, 4, 5, 9]).tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2])

    # (5) Coverage of a fold-stratified AUROC, and of a paired mode contrast
    # sharing its correct answers - the two intervals step 23 rests on.
    truth_l = _phi(0.2 / math.sqrt(2.0))
    truth_d = _phi(0.9 / math.sqrt(2.0)) - truth_l
    hits_a = hits_d = 0
    for k in range(sims):
        neg = rng.normal(0.0, 1.0, 250)
        pl = rng.normal(0.2, 1.0, 150)
        pi = rng.normal(0.9, 1.0, 60)
        s = np.concatenate([neg, pl, pi])
        c = np.concatenate([np.zeros(250), np.ones(150), np.full(60, 2)]).astype(int)
        folds = rng.integers(0, 5, s.size)
        e = PairEngine(dense_ranks(s)[None, :], np.arange(s.size), c, folds,
                       np.zeros(s.size, dtype=int))
        _pt, reps = e.bootstrap(seed=k)
        pooled = e.auroc_pooled(reps)[:, 0, :]              # (n_boot, sets)
        lo, hi = ev.percentile_ci(pooled[:, 1])
        hits_a += lo <= truth_l <= hi
        lo, hi = ev.percentile_ci(pooled[:, 2] - pooled[:, 1])
        hits_d += lo <= truth_d <= hi
    cov_a, cov_d = hits_a / sims, hits_d / sims
    check(f"coverage, one fold-stratified AUROC (true {100 * truth_l:.1f})",
          COVERAGE_BAND[0] <= cov_a <= COVERAGE_BAND[1],
          f"{cov_a:.3f} of {sims} in [{COVERAGE_BAND[0]}, {COVERAGE_BAND[1]}]")
    check(f"coverage, paired mode contrast (true {100 * truth_d:+.1f})",
          COVERAGE_BAND[0] <= cov_d <= COVERAGE_BAND[1],
          f"{cov_d:.3f} of {sims} in [{COVERAGE_BAND[0]}, {COVERAGE_BAND[1]}]")
    det["coverage_auroc"] = cov_a
    det["coverage_contrast"] = cov_d
    return ok, det


# ===========================================================================
#  Loading - LOCKs 1, 2 and 3
# ===========================================================================

TABLE_COLUMNS = ("arm", "dataset", "qid", "correct", "mode", "mode_v1",
                 "int_untested", "lenient_correct", "stable_top3", "cands_top3")
SOURCES = (
    # (name, path, required columns, {field: column})
    ("step19c features", FEATURES_CSV,
     ("arm", "dataset", "qid", "correct", "e_all_rounds", "e_content_all_rounds",
      "n_content"),
     {"P": "e_all_rounds", "C": "e_content_all_rounds", "n_content": "n_content"}),
    ("step21a TRE", TRE_CSV, ("arm", "dataset", "qid", "correct", "tre"),
     {"TRE": "tre"}),
    ("step22c out-of-fold", OOF_CSV,
     ("arm", "dataset", "qid", "correct", "fold", "tracedet", "dynhd"),
     {"TraceDet": "tracedet", "DynHD": "dynhd", "fold": "fold"}),
)


def _read_csv(path: Path, need: tuple) -> list:
    if not path.exists():
        say(f"    {path.name} not found. Has its step been run?")
        finish(1)
    with open(path, encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in need if c not in (rd.fieldnames or [])]
        if missing:
            say(f"    {path.name} lacks {missing}. No default is substituted.")
            finish(1)
        return list(rd)


def _flag(v):
    v = (v or "").strip()
    return True if v == "True" else False if v == "False" else None


def _float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def lock1() -> tuple:
    """The label table. Returns (ok, {key: labels})."""
    rule("-")
    say("  LOCK 1 - the labels (step 18f): certified cells, known modes, primary counts")
    rule("-")
    rows, bad = {}, Counter()
    for r in _read_csv(TABLE_CSV, TABLE_COLUMNS):
        key = (r["arm"], r["dataset"], r["qid"])
        if key in rows:
            bad["duplicate keys"] += 1
            continue
        if r["arm"] not in ARMS or r["dataset"] not in DATASETS:
            bad["unknown arm / dataset"] += 1
            continue
        correct = _flag(r["correct"])
        mode, mode_v1 = r["mode"].strip(), r["mode_v1"].strip()
        if correct is None:
            bad["unparseable 'correct'"] += 1
            continue
        if mode not in CLASS or mode_v1 not in CLASS:
            bad["unknown mode"] += 1
            continue
        if correct != (mode == "correct") or correct != (mode_v1 == "correct"):
            bad["correct <=> mode violations"] += 1
        lenient = untested = False
        if not correct:
            lenient, untested = _flag(r["lenient_correct"]), _flag(r["int_untested"])
            if lenient is None or untested is None:
                bad["unparseable flag on a wrong answer"] += 1
        rows[key] = dict(correct=correct, cls=CLASS[mode], cls_v1=CLASS[mode_v1],
                         lenient=bool(lenient), untested=bool(untested),
                         stable=float("nan") if correct else _float(r["stable_top3"]),
                         cands=float("nan") if correct else _float(r["cands_top3"]))
    ok = True
    say("    arm     dataset           rows  expected    wrong  expected")
    for arm in ARMS:
        for ds in DATASETS:
            sel = [v for k, v in rows.items() if k[0] == arm and k[1] == ds]
            got = (len(sel), sum(not v["correct"] for v in sel))
            good = got == EXPECTED[arm][ds]
            ok = ok and good
            say(f"    {arm:<7} {ds:<15} {got[0]:6d}  {EXPECTED[arm][ds][0]:8d}   "
                f"{got[1]:6d}  {EXPECTED[arm][ds][1]:8d}   "
                f"{'ok' if good else 'MISMATCH'}")
    for label in ("duplicate keys", "unknown arm / dataset", "unparseable 'correct'",
                  "unknown mode", "correct <=> mode violations",
                  "unparseable flag on a wrong answer"):
        say(f"    {label:<38} {bad[label]:6d}")
        ok = ok and bad[label] == 0
    say("    primary rows (TQA + HQA)     locked_in  interleaving  correct")
    for arm in ARMS:
        sel = [v for k, v in rows.items() if k[0] == arm and k[1] in PRIMARY]
        got = (sum(v["cls"] == S_L for v in sel), sum(v["cls"] == S_I for v in sel),
               sum(v["correct"] for v in sel))
        good = got == PRIMARY_COUNTS[arm]
        ok = ok and good
        say(f"    {arm:<28} {got[0]:9,d}  {got[1]:12,d}  {got[2]:7,d}   "
            f"{'= step 18f' if good else 'MISMATCH, step 18f: ' + str(PRIMARY_COUNTS[arm])}")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, rows


def lock2(rows: dict) -> tuple:
    """Join the scores to the labels. Returns (ok, {key: {field: value}})."""
    rule("-")
    say("  LOCK 2 - the scores join the labels one to one")
    rule("-")
    joined = {k: {} for k in rows}
    ok = True
    say(f"    {'source':<22} {'rows':>6}  {'missing':>7}  {'extra':>5}  {'dup':>3}  "
        f"{'labels differ':>13}  {'not finite':>10}")
    for name, path, need, fields in SOURCES:
        seen = set()
        dup = extra = disagree = bad = 0
        data = _read_csv(path, need)
        for r in data:
            key = (r["arm"], r["dataset"], r["qid"])
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            if key not in rows:
                extra += 1
                continue
            if _flag(r["correct"]) != rows[key]["correct"]:
                disagree += 1
            for field, col in fields.items():
                v = _float(r[col])
                bad += not math.isfinite(v)
                joined[key][field] = v
        missing = sum(1 for k in rows if k not in seen)
        good = missing == extra == dup == disagree == bad == 0
        ok = ok and good
        say(f"    {name:<22} {len(data):6d}  {missing:7d}  {extra:5d}  {dup:3d}  "
            f"{disagree:13d}  {bad:10d}   {'ok' if good else 'FAIL'}")
    folds = Counter(joined[k].get("fold") for k in rows)
    good = set(folds) <= {float(f) for f in range(K_FOLDS)}
    ok = ok and good
    say(f"    fold on every row is one of 0-{K_FOLDS - 1}: {'ok' if good else 'FAIL'}")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, joined


def lock3(rows: dict, joined: dict) -> tuple:
    """Reproduce steps 22 and 22c's per-dataset AUROCs exactly."""
    rule("-")
    say("  LOCK 3 - the scores are the certified ones (steps 22 and 22c, exactly)")
    rule("-")
    try:
        s22 = json.loads(STEP22_JSON.read_text(encoding="utf-8"))["results"]
        s22c = json.loads(STEP22C_JSON.read_text(encoding="utf-8"))["results"]
    except (OSError, KeyError, ValueError) as exc:
        say(f"    cannot read the stored results ({type(exc).__name__}: {exc})")
        say("    FAIL")
        say("")
        return False, {}
    same = Counter()
    total = Counter()
    worst = 0.0
    for arm in ARMS:
        for ds in DATASETS:
            keys = [k for k in rows if k[0] == arm and k[1] == ds]
            wrong = np.array([not rows[k]["correct"] for k in keys])
            for d in DETECTORS:
                s = np.array([joined[k][d] for k in keys])
                got = 100 * ev.auroc(s[wrong], s[~wrong])
                try:
                    want = (s22[arm]["per_dataset"][ds][d]["auroc"] if d in TRAINING_FREE
                            else s22c[arm][d.lower()]["per_dataset"][ds])
                except (KeyError, TypeError):
                    want = float("nan")
                src = "22" if d in TRAINING_FREE else "22c"
                total[src] += 1
                same[src] += got == want
                if math.isfinite(want):
                    worst = max(worst, abs(got - want))
                else:
                    worst = float("inf")
    ok = same["22"] == total["22"] and same["22c"] == total["22c"]
    say(f"    P, C, TRE vs step 22 per dataset        {same['22']:3d} / {total['22']} exact")
    say(f"    TraceDet, DynHD vs step 22c per dataset  {same['22c']:3d} / {total['22c']} exact")
    say(f"    largest difference {worst:.1e} AUROC points")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, dict(step22_exact=f"{same['22']}/{total['22']}",
                    step22c_exact=f"{same['22c']}/{total['22c']}")


# ===========================================================================
#  The analyses
# ===========================================================================

def build_arm(arm: str, rows: dict, joined: dict) -> dict:
    """Arrays over one arm's primary rows (TQA + HQA), in the table's order."""
    keys = [k for k in rows if k[0] == arm and k[1] in PRIMARY]
    b = dict(arm=arm, keys=keys, index={k: i for i, k in enumerate(keys)})
    b["ds"] = np.array([PRIMARY.index(k[1]) for k in keys], dtype=np.int64)
    b["fold"] = np.array([int(joined[k]["fold"]) for k in keys], dtype=np.int64)
    for f in ("cls", "cls_v1"):
        b[f] = np.array([rows[k][f] for k in keys], dtype=np.int64)
    for f in ("lenient", "untested"):
        b[f] = np.array([rows[k][f] for k in keys], dtype=bool)
    for f in ("stable", "cands"):
        b[f] = np.array([rows[k][f] for k in keys], dtype=float)
    b["n_content"] = np.array([joined[k]["n_content"] for k in keys], dtype=float)
    b["scores"] = np.vstack([[joined[k][d] for k in keys] for d in DETECTORS])
    b["ranks"] = np.vstack([dense_ranks(s) for s in b["scores"]])
    b["tercile"] = np.empty(len(keys), dtype=np.int64)
    for j in range(len(PRIMARY)):
        m = b["ds"] == j
        b["tercile"][m] = terciles(b["n_content"][m])
    return b


def arm_engines(b: dict) -> dict:
    """The primary analysis and S3-S7, each with its own pair strata."""
    n = len(b["keys"])
    rows = np.arange(n)
    base = b["ds"] * K_FOLDS + b["fold"]                 # dataset x fold
    wrong = b["cls"] > 0
    keep4 = ~(wrong & b["lenient"])
    keep5 = ~(wrong & b["untested"])
    c = len(CLASS)
    return {
        "primary": PairEngine(b["ranks"], rows, b["cls"], base, b["ds"], c),
        "S3": PairEngine(b["ranks"], rows, b["cls_v1"], base, b["ds"], c),
        "S4": PairEngine(b["ranks"], rows[keep4], b["cls"][keep4], base[keep4],
                         b["ds"][keep4], c),
        "S5": PairEngine(b["ranks"], rows[keep5], b["cls"][keep5], base[keep5],
                         b["ds"][keep5], c),
        "S6": PairEngine(b["ranks"], rows, b["cls"], base * 3 + b["tercile"],
                         b["ds"], c),
        "S7": PairEngine(b["ranks"], rows, b["cls"], b["ds"], b["ds"], c),
    }


def evaluate(engine: PairEngine) -> dict:
    """Point and replicate AUROCs: pooled, per group and group mean."""
    pu, ru = engine.bootstrap()
    return dict(engine=engine,
                pooled=(engine.auroc_pooled(pu), engine.auroc_pooled(ru)),
                groups=(engine.auroc_groups(pu), engine.auroc_groups(ru)),
                mean=(engine.auroc_mean(pu), engine.auroc_mean(ru)))


def contrast(pair: tuple, a: int, b: int) -> dict:
    """AUROC(set a) - AUROC(set b), per detector, on paired replicates."""
    point, reps = pair
    est = point[:, a] - point[:, b]
    r = reps[:, :, a] - reps[:, :, b]
    lo, hi = ci(r)
    sd = r.std(axis=0, ddof=1)
    return dict(est=est, lo=lo, hi=hi, sd=sd)


def value(pair: tuple, s: int) -> dict:
    """AUROC of set s, per detector, with its interval."""
    point, reps = pair
    lo, hi = ci(reps[:, :, s])
    return dict(est=point[:, s], lo=lo, hi=hi)


def group_pair(res: dict, g: int) -> tuple:
    """The (point, replicates) pair of one group, shaped like `pooled`."""
    point, reps = res["groups"]
    return point[:, :, g], reps[:, :, :, g]


def llada_final_tokens_match(ds: str, qid: str) -> str:
    """'same' if the Phase C trajectory ends in the pilot's final tokens."""
    from src import logging_patch
    paths = (("pilot", PILOT_DIR / f"{ds}_{qid}.npz"),
             ("Phase C", LLADA_PHASEC / LLADA_SUBDIR[ds] / f"{qid}.npz"))
    finals = []
    for label, path in paths:
        try:
            finals.append(np.asarray(logging_patch.Trajectory.load(path).final_ids))
        except FileNotFoundError:
            return f"{label} trajectory missing"
        except Exception as exc:                            # pragma: no cover
            return f"{label} trajectory unreadable ({type(exc).__name__})"
    return ("same" if np.array_equal(finals[0], finals[1])
            else "final tokens differ from the pilot")


def hand_items(rows: dict) -> tuple:
    """S8's positives: consensus L / I items on TQA + HQA that are wrong
    answers of the Phase C table (LLaDA: with the pilot's final tokens)."""
    tally = Counter()
    if not HAND_CSV.exists():
        return [], tally, False
    items = []
    for r in _read_csv(HAND_CSV, ("arm", "n", "dataset", "qid", "consensus")):
        lab = r["consensus"].strip()
        arm, ds, qid = r["arm"], r["dataset"], r["qid"]
        if lab not in ("L", "I") or arm not in ARMS or ds not in PRIMARY:
            continue
        key = (arm, ds, qid)
        if key not in rows:
            tally[(arm, lab, "not in the Phase C table")] += 1
            continue
        if rows[key]["correct"]:
            tally[(arm, lab, "correct in Phase C")] += 1
            continue
        if arm == "llada":
            status = llada_final_tokens_match(ds, qid)
            if status != "same":
                tally[(arm, lab, status)] += 1
                continue
        tally[(arm, lab, "used")] += 1
        items.append((arm, key, lab))
    return items, tally, True


def hand_engine(bundles: dict, items: list) -> PairEngine:
    """Both arms in one engine; strata arm x dataset x fold, groups = arms."""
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
        strat.append(ai * 100 + b["ds"][neg] * K_FOLDS + b["fold"][neg])
        grp.append(np.full(neg.size, ai))
    for a, key, lab in items:
        b, ai = bundles[a], ARMS.index(a)
        i = b["index"][key]
        rows.append(np.array([offset[a] + i]))
        cls.append(np.array([1 if lab == "L" else 2]))
        strat.append(np.array([ai * 100 + b["ds"][i] * K_FOLDS + b["fold"][i]]))
        grp.append(np.array([ai]))
    return PairEngine(np.hstack(mats), np.concatenate(rows), np.concatenate(cls),
                      np.concatenate(strat), np.concatenate(grp), n_classes=3)


def echo_engine(b: dict) -> PairEngine:
    """Exploratory: LLaDA HotpotQA; sets = all wrong, echo, other wrong."""
    m = b["ds"] == PRIMARY.index("hotpotqa")
    rows = np.flatnonzero(m)
    c = b["cls"][m]
    cls3 = np.where(c == 0, 0, np.where(c == CLASS["echo"], 1, 2))
    return PairEngine(b["ranks"], rows, cls3, b["fold"][m],
                      np.zeros(rows.size, dtype=np.int64), n_classes=3)


# ===========================================================================
#  Main
# ===========================================================================

def stop(message: str) -> None:
    rule()
    say(f"  {message}")
    rule()
    finish(1)


def iv(lo: float, hi: float, signed: bool = False) -> str:
    """An interval in AUROC points."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "[   n/a      ]"
    f = "{:+5.1f}" if signed else "{:4.1f}"
    return "[" + f.format(100 * lo) + ", " + f.format(100 * hi) + "]"


def star(d: dict, k: int) -> str:
    """A contrast in points, '*' when its 95% interval excludes 0."""
    e, lo, hi = d["est"][k], d["lo"][k], d["hi"][k]
    if not math.isfinite(e):
        return "    n/a "
    return f"{100 * e:+6.1f}" + ("*" if (lo > 0 or hi < 0) else " ")


def main() -> None:
    t_start = time.time()
    rule()
    say("  TRIAGE - Step 23b: the per-failure-mode table")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}")
    rule()
    say("")
    say("  Pre-registered in claude/step23a-preregistration.md before any per-mode")
    say("  number existed. Rows: TriviaQA + HotpotQA. A wrong answer is compared")
    say("  only with correct answers of its own dataset and step-22c fold.")
    say(f"  {N_BOOT:,} class-stratified bootstrap replicates, seed {SEED}.")
    say("")

    rule("-")
    say("  LOCK 4 - the statistics, on simulated data (runs first)")
    rule("-")
    ok4, det4 = lock4()
    say(f"    {'PASS' if ok4 else 'FAIL'}")
    say("")
    if not ok4:
        stop("LOCK 4 FAILED. The statistics are not trusted; nothing computed.")
    ok1, rows = lock1()
    if not ok1:
        stop("LOCK 1 FAILED. These are not the certified labels; nothing computed.")
    ok2, joined = lock2(rows)
    if not ok2:
        stop("LOCK 2 FAILED. The scores do not join the labels; nothing computed.")
    ok3, det3 = lock3(rows, joined)
    if not ok3:
        stop("LOCK 3 FAILED. The scores are not the certified ones; nothing computed.")

    bundles = {a: build_arm(a, rows, joined) for a in ARMS}
    records = []

    def rec(arm, analysis, group, detector, quantity, est, lo, hi,
            n_pos="", n_neg="", p="", p_holm=""):
        def num(x):
            if isinstance(x, str):
                return x
            return repr(float(x)) if math.isfinite(x) else "nan"
        records.append(dict(arm=arm, analysis=analysis, group=group,
                            detector=detector, quantity=quantity,
                            estimate=num(est), ci_lo=num(lo), ci_hi=num(hi),
                            n_pos=n_pos, n_neg=n_neg, p=num(p), p_holm=num(p_holm)))

    # --- the rows ---------------------------------------------------------------
    rule("-")
    say("  THE ROWS - TriviaQA + HotpotQA; share = % of the arm's wrong answers")
    rule("-")
    counts = {}
    say("    " + " " * 16 + "".join(f"{a.upper():>11}{'':7}" for a in ARMS))
    for a in ARMS:
        b = bundles[a]
        w = b["cls"] > 0
        counts[a] = dict(correct=int(np.sum(~w)), wrong=int(np.sum(w)),
                         lenient_correct=int(np.sum(w & b["lenient"])),
                         untestable=int(np.sum(w & b["untested"])),
                         **{m: int(np.sum(b["cls"] == CLASS[m])) for m in MODES})
    for label in ("correct", "wrong"):
        say(f"    {label:<16}" + "".join(f"{counts[a][label]:>11,d}       " for a in ARMS))
    for m in MODES + ("lenient_correct", "untestable"):
        cells = []
        for a in ARMS:
            n, w = counts[a][m], counts[a]["wrong"]
            cells.append(f"{n:>11,d} {100 * n / w:5.1f}%")
        tail = "   (flag)" if m in ("lenient_correct", "untestable") else ""
        say(f"    {m:<16}" + "".join(cells) + tail)
    say("")

    # --- the bootstrap ----------------------------------------------------------
    rule("-")
    say(f"  BOOTSTRAP - {N_BOOT:,} replicates per analysis")
    rule("-")
    res = {}
    for a in ARMS:
        res[a] = {}
        for name, eng in arm_engines(bundles[a]).items():
            t0 = time.time()
            res[a][name] = evaluate(eng)
            say(f"    {a:<6} {name:<8} {len(eng.cells):4d} cells   {time.time() - t0:6.1f} s")
    items, tally, have_hand = hand_items(rows)
    hand = evaluate(hand_engine(bundles, items)) if items else None
    echo = evaluate(echo_engine(bundles["llada"]))
    say(f"    S8 hand labels ({len(items)} items) and the exploratory echo split done")
    say("")

    # --- the table --------------------------------------------------------------
    rule("-")
    say("  THE TABLE - AUROC x 100; positives = the wrong answers of one mode,")
    say("  negatives = the correct answers; pairs within dataset x fold")
    rule("-")
    table = {}
    for a in ARMS:
        r = res[a]["primary"]
        npos, nneg = r["engine"].set_counts()
        say(f"  {a.upper()}   ({int(nneg.sum()):,} correct answers)")
        say("    positives            n" + "".join(f"{d:>9}" for d in DETECTORS))
        table[a] = {}
        for s, name in enumerate(SETS):
            v = value(r["pooled"], s)
            say(f"    {name:<14} {int(npos[s].sum()):7,d}"
                + "".join(f"{pts(v['est'][k]):>9}" for k in range(len(DETECTORS))))
            for k, d in enumerate(DETECTORS):
                table[a].setdefault(d, {})[name] = dict(
                    auroc=float(v["est"][k]), ci95=[float(v["lo"][k]), float(v["hi"][k])],
                    n_pos=int(npos[s].sum()), n_neg=int(nneg.sum()))
                rec(a, "primary", "pooled", d, f"auroc:{name}", v["est"][k], v["lo"][k],
                    v["hi"][k], int(npos[s].sum()), int(nneg.sum()))
        say(f"    {'95% intervals':<14}" + "".join(f"{x:>16}" for x in
                                               ("locked_in", "interleaving", "inconsistent")))
        for k, d in enumerate(DETECTORS):
            cells = [iv(value(r["pooled"], s)["lo"][k], value(r["pooled"], s)["hi"][k])
                     for s in (S_L, S_I, S_INC)]
            say(f"    {d:<14}" + "".join(f"{c:>16}" for c in cells))
        say("")

    # --- H1, H2, H3 -------------------------------------------------------------
    h = {}
    cells = [(d, a) for a in ARMS for d in DETECTORS]
    for a in ARMS:
        pooled = res[a]["primary"]["pooled"]
        dil, dcl, vl = contrast(pooled, S_I, S_L), contrast(pooled, S_INC, S_L), value(pooled, S_L)
        for k, d in enumerate(DETECTORS):
            h[(d, a)] = dict(
                dIL=float(dil["est"][k]), dIL_ci95=[float(dil["lo"][k]), float(dil["hi"][k])],
                dIL_p=two_sided_p(dil["est"][k], dil["sd"][k]),
                dCL=float(dcl["est"][k]), dCL_ci95=[float(dcl["lo"][k]), float(dcl["hi"][k])],
                dCL_p=two_sided_p(dcl["est"][k], dcl["sd"][k]),
                L=float(vl["est"][k]), L_ci95=[float(vl["lo"][k]), float(vl["hi"][k])])
    for tag in ("dIL", "dCL"):
        for c, p in zip(cells, holm([h[c][f"{tag}_p"] for c in cells])):
            h[c][f"{tag}_holm"] = float(p)
    for c in cells:
        h[c]["H1"] = h1_reading(h[c]["dIL"], h[c]["dIL_holm"])
        h[c]["H2"] = h2_reading(h[c]["L"], h[c]["L_ci95"][1])
        h[c]["H3"] = h3_reading(h[c]["dCL"], h[c]["dCL_holm"])
        d, a = c
        rec(a, "primary", "pooled", d, "delta:interleaving-locked_in", h[c]["dIL"],
            *h[c]["dIL_ci95"], p=h[c]["dIL_p"], p_holm=h[c]["dIL_holm"])
        rec(a, "primary", "pooled", d, "delta:inconsistent-locked_in", h[c]["dCL"],
            *h[c]["dCL_ci95"], p=h[c]["dCL_p"], p_holm=h[c]["dCL_holm"])

    rule("-")
    say("  H1 (PRIMARY) - AUROC(interleaving) minus AUROC(locked_in), Holm over 10")
    say("  predicted: supported everywhere; >= 10 points for P, C and TRE")
    rule("-")
    say("    arm    detector     dIL   95% CI            Holm p   reading")
    for d, a in cells:
        x = h[(d, a)]
        say(f"    {a:<6} {d:<9} {dpts(x['dIL'])}   {iv(*x['dIL_ci95'], signed=True):<16} "
            f"{fmt_p(x['dIL_holm'])}   {x['H1']}")
    say("")
    rule("-")
    say("  H2 (CO-PRIMARY) - AUROC(locked_in): near chance = upper 95% bound < 60")
    say("  predicted: near chance everywhere")
    rule("-")
    say("    arm    detector   AUROC   95% CI         reading                as predicted")
    for d, a in cells:
        x = h[(d, a)]
        say(f"    {a:<6} {d:<9} {pts(x['L'])}   {iv(*x['L_ci95']):<13}  {x['H2']:<22} "
            f"{'yes' if x['H2'].startswith('near chance') else 'NO'}")
    say("")
    rule("-")
    say("  H3 (KEY SECONDARY) - AUROC(inconsistent) minus AUROC(locked_in), Holm over 10")
    rule("-")
    say("    arm    detector     dCL   95% CI            Holm p   reading")
    for d, a in cells:
        x = h[(d, a)]
        say(f"    {a:<6} {d:<9} {dpts(x['dCL'])}   {iv(*x['dCL_ci95'], signed=True):<16} "
            f"{fmt_p(x['dCL_holm'])}   {x['H3']}")
    say("")

    # --- sensitivity --------------------------------------------------------------
    rule("-")
    say("  SENSITIVITY - dIL x 100 under each analysis (* = 95% interval excludes 0)")
    rule("-")
    sens, robust = {}, {}
    for a in ARMS:
        r = res[a]
        eng = r["primary"]["engine"]
        t = {"primary": contrast(r["primary"]["pooled"], S_I, S_L)}
        for gi, g in enumerate(eng.group_ids):
            ds = PRIMARY[int(g)]
            pair = group_pair(r["primary"], gi)
            t[f"S1_{ds}"] = contrast(pair, S_I, S_L)
            npos, nneg = eng.set_counts()
            for s, name in enumerate(SETS):
                v = value(pair, s)
                for k, d in enumerate(DETECTORS):
                    rec(a, f"S1_{ds}", ds, d, f"auroc:{name}", v["est"][k], v["lo"][k],
                        v["hi"][k], int(npos[s, gi]), int(nneg[gi]))
        t["S2"] = contrast(r["primary"]["mean"], S_I, S_L)
        for s, name in enumerate(SETS):
            v = value(r["primary"]["mean"], s)
            for k, d in enumerate(DETECTORS):
                rec(a, "S2", "mean of the two", d, f"auroc:{name}", v["est"][k],
                    v["lo"][k], v["hi"][k])
        for name in ("S3", "S4", "S5", "S6", "S7"):
            t[name] = contrast(r[name]["pooled"], S_I, S_L)
            npos, nneg = r[name]["engine"].set_counts()
            for s, sname in enumerate(SETS):
                v = value(r[name]["pooled"], s)
                for k, d in enumerate(DETECTORS):
                    rec(a, name, "pooled", d, f"auroc:{sname}", v["est"][k], v["lo"][k],
                        v["hi"][k], int(npos[s].sum()), int(nneg.sum()))
        if hand is not None and ARMS.index(a) in hand["engine"].group_ids.tolist():
            gi = hand["engine"].group_ids.tolist().index(ARMS.index(a))
            t["S8"] = contrast(group_pair(hand, gi), 2, 1)
        else:
            nan = np.full(len(DETECTORS), np.nan)
            t["S8"] = dict(est=nan, lo=nan, hi=nan, sd=nan)
        sens[a] = t
        for name, _label in SENSITIVITY:
            for k, d in enumerate(DETECTORS):
                rec(a, name, "pooled" if name not in ("S1_triviaqa", "S1_hotpotqa")
                    else name[3:], d, "delta:interleaving-locked_in", t[name]["est"][k],
                    t[name]["lo"][k], t[name]["hi"][k])
        say(f"  {a.upper()}")
        say("    analysis             " + "".join(f"{d:>9}" for d in DETECTORS))
        for name, label in (("primary", "primary"),) + SENSITIVITY:
            say(f"    {label:<21}" + "".join(f"{star(t[name], k):>9}"
                                            for k in range(len(DETECTORS))))
        for k, d in enumerate(DETECTORS):
            if not h[(d, a)]["H1"].startswith("supported"):
                robust[(d, a)] = dict(robust=None, failed=[], sign_differs=[])
                continue
            failed = [n for n in ROBUST_WITH_INTERVAL
                      if not (t[n]["est"][k] > 0 and t[n]["lo"][k] > 0)]
            differs = [n for n in ROBUST_SIGN_ONLY
                       if math.isfinite(t[n]["est"][k]) and not t[n]["est"][k] > 0]
            robust[(d, a)] = dict(robust=not failed, failed=failed, sign_differs=differs)
        parts = []
        for d in DETECTORS:
            x = robust[(d, a)]
            if x["robust"] is None:
                parts.append(f"{d} n/a")
            else:
                verdict_ = "yes" if x["robust"] else "NO (" + ", ".join(x["failed"]) + ")"
                if x["sign_differs"]:
                    verdict_ += " [sign differs: " + ", ".join(x["sign_differs"]) + "]"
                parts.append(f"{d} {verdict_}")
        say("    robust (S2-S7 interval above 0; H1-supported cells only):")
        say("      " + " | ".join(parts))
        say("")

    # --- circularity ---------------------------------------------------------------
    rule("-")
    say("  CIRCULARITY - Spearman rho with the label-defining measures, wrong answers")
    rule("-")
    say("    arm    detector   rho(stable_top3)  rho(cands_top3)   definitional?")
    circ = {}
    for a in ARMS:
        b = bundles[a]
        w = b["cls"] > 0
        n_s = int(np.sum(w & np.isfinite(b["stable"])))
        n_c = int(np.sum(w & np.isfinite(b["cands"])))
        say(f"    ({a}: {n_s:,} / {n_c:,} of {int(w.sum()):,} wrong answers have a "
            f"finite stable_top3 / cands_top3)")
    for a in ARMS:
        b = bundles[a]
        w = b["cls"] > 0
        for k, d in enumerate(DETECTORS):
            rho = {}
            for m in ("stable", "cands"):
                ok_ = w & np.isfinite(b[m])
                rho[m] = (ev.spearman(b["scores"][k][ok_], b[m][ok_]) if ok_.sum() > 2
                          else float("nan"))
            flag = any(math.isfinite(v) and abs(v) > DEFINITIONAL_RHO for v in rho.values())
            circ[(d, a)] = dict(rho_stable=rho["stable"], rho_cands=rho["cands"],
                                definitional=flag)
            fr = lambda v: "   n/a" if not math.isfinite(v) else f"{v:+6.2f}"  # noqa: E731
            say(f"    {a:<6} {d:<9} {fr(rho['stable']):>17} {fr(rho['cands']):>16}   "
                f"{'YES - not claimed' if flag else 'no'}")
    say("")

    # --- S8 in detail ---------------------------------------------------------------
    rule("-")
    say("  S8 - THE HAND LABELS (rule-independent; a direction check)")
    rule("-")
    hand_out = dict(available=have_hand, tally={f"{a}|{l}|{why}": n
                                                for (a, l, why), n in tally.items()})
    if not have_hand:
        say(f"    {HAND_CSV.name} not found - S8 not run.")
    else:
        for a in ARMS:
            for lab in ("L", "I"):
                used = tally[(a, lab, "used")]
                why = [f"{n} {w}" for (aa, ll, w), n in tally.items()
                       if aa == a and ll == lab and w != "used"]
                say(f"    {a:<6} {lab}: {used:3d} used" + (f"   not used: {'; '.join(why)}"
                                                         if why else ""))
        if hand is not None:
            say("")
            say("    detector    L (hand)   I (hand)     dIL   95% CI            consistent")
            dh = contrast(hand["pooled"], 2, 1)
            vl, vi = value(hand["pooled"], 1), value(hand["pooled"], 2)
            hand_out["pooled"] = {}
            npos, nneg = hand["engine"].set_counts()
            for k, d in enumerate(DETECTORS):
                cons = math.isfinite(dh["est"][k]) and dh["est"][k] > 0
                say(f"    {d:<10} {pts(vl['est'][k]):>9}  {pts(vi['est'][k]):>9}   "
                    f"{dpts(dh['est'][k])}   {iv(dh['lo'][k], dh['hi'][k], True):<16}  "
                    f"{'yes' if cons else 'NO'}")
                hand_out["pooled"][d] = dict(
                    L=float(vl["est"][k]), I=float(vi["est"][k]), dIL=float(dh["est"][k]),
                    dIL_ci95=[float(dh["lo"][k]), float(dh["hi"][k])], consistent=cons)
                rec("both", "S8", "pooled", d, "auroc:L (hand)", vl["est"][k], vl["lo"][k],
                    vl["hi"][k], int(npos[1].sum()), int(nneg.sum()))
                rec("both", "S8", "pooled", d, "auroc:I (hand)", vi["est"][k], vi["lo"][k],
                    vi["hi"][k], int(npos[2].sum()), int(nneg.sum()))
                rec("both", "S8", "pooled", d, "delta:interleaving-locked_in", dh["est"][k],
                    dh["lo"][k], dh["hi"][k])
            say("    (arms pooled, pairs within arm x dataset x fold; per arm: SENSITIVITY S8)")
    say("")

    # --- exploratory ----------------------------------------------------------------
    rule("-")
    say("  EXPLORATORY (labelled so) - LLaDA HotpotQA: where do the rebuilds gain")
    say("  over TRE? (step 22c: +7.5 / +7.8 overall)")
    rule("-")
    iT = DETECTORS.index("TRE")
    npos, nneg = echo["engine"].set_counts()
    names = ("all wrong", "echo", "other wrong")
    say("    positives           n      TRE  TraceDet     DynHD")
    for s, name in enumerate(names):
        v = value(echo["pooled"], s)
        iA, iB = DETECTORS.index("TraceDet"), DETECTORS.index("DynHD")
        say(f"    {name:<14} {int(npos[s].sum()):6,d}  {pts(v['est'][iT]):>7}"
            f"  {pts(v['est'][iA]):>8}  {pts(v['est'][iB]):>8}")
    say("    differences         TraceDet - TRE [95% CI]     DynHD - TRE [95% CI]")
    explo = {}
    for s, name in enumerate(names):
        point, reps = echo["pooled"]
        row = []
        for d in ("TraceDet", "DynHD"):
            k = DETECTORS.index(d)
            est = point[k, s] - point[iT, s]
            lo, hi = ev.percentile_ci(reps[:, k, s] - reps[:, iT, s])
            row.append(f"{dpts(est)} {iv(lo, hi, True)}")
            explo[f"{d}-TRE|{name}"] = dict(delta=float(est), ci95=[lo, hi])
            rec("llada", "exploratory_echo", "hotpotqa", f"{d}-TRE", f"delta:{name}",
                est, lo, hi, int(npos[s].sum()), int(nneg.sum()))
        say(f"    {name:<14} {row[0]:>27}  {row[1]:>25}")
    say("")

    # --- summary ------------------------------------------------------------------
    rule()
    say("  SUMMARY - against the pre-registration")
    rule()
    tf = [(d, a) for d in TRAINING_FREE for a in ARMS]
    n_h1 = sum(h[c]["H1"].startswith("supported") for c in cells)
    n_h1_tf = sum(h[c]["H1"].startswith("supported") for c in tf)
    n_size_tf = sum(h[c]["H1"] == "supported, >= 10 pts" for c in tf)
    n_h2 = sum(h[c]["H2"].startswith("near chance") for c in cells)
    n_h2_tf = sum(h[c]["H2"].startswith("near chance") for c in tf)
    n_h3 = sum(h[c]["H3"] == "supported" for c in cells)
    say(f"    H1  dIL > 0 (Holm)          {n_h1:2d} / 10    training-free {n_h1_tf} / 6"
        f"   (>= 10 pts: {n_size_tf} / 6)")
    say(f"    H2  locked_in near chance   {n_h2:2d} / 10    training-free {n_h2_tf} / 6")
    say(f"    H3  dCL > 0 (Holm)          {n_h3:2d} / 10")
    # A definitional cell is not claimed (pre-registration): it counts as
    # showing nothing, whatever its H1 and H2 readings are.
    claim = {c: ((h[c]["H1"].startswith("supported"), h[c]["H2"])
                 if not circ[c]["definitional"] else (False, "not claimed"))
             for c in cells}
    verdict, shown = framing(claim)
    say("    blind spot shown (H1 supported AND H2 near chance, not definitional):")
    for a in ARMS:
        ds_ = [d for d in DETECTORS if (d, a) in shown]
        say(f"      {a:<6} {', '.join(ds_) if ds_ else 'none'}")
    flagged = [f"{d}/{a}" for (d, a), x in circ.items() if x["definitional"]]
    say("    circularity: " + (f"no detector crosses |rho| {DEFINITIONAL_RHO}" if not flagged
                              else "FLAGGED, not claimed: " + ", ".join(flagged)))
    say(f"    framing 'trajectory methods are blind to locked-in errors': {verdict}")
    say("")

    # --- write ------------------------------------------------------------------------
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = ["arm", "analysis", "group", "detector", "quantity", "estimate", "ci_lo",
              "ci_hi", "n_pos", "n_neg", "p", "p_holm"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(records)

    def key(c):
        return f"{c[0]}|{c[1]}"

    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return float(x) if math.isfinite(x) else None
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, np.bool_):
            return bool(x)
        return x

    OUT_JSON.write_text(json.dumps(clean(dict(
        created=datetime.now().isoformat(timespec="seconds"),
        preregistration="claude/step23a-preregistration.md",
        protocol=dict(rows=list(PRIMARY), detectors=DETECTOR_TEXT,
                      strata="dataset x step-22c fold", n_boot=N_BOOT, seed=SEED,
                      near_chance=NEAR_CHANCE, predicted_size=PREDICTED_SIZE,
                      alpha=ALPHA, definitional_rho=DEFINITIONAL_RHO),
        checks=dict(lock4=det4, lock1=True, lock2=True, lock3=det3),
        counts=counts, table=table,
        hypotheses={key(c): h[c] for c in cells},
        sensitivity={a: {n: dict(dIL={d: dict(est=sens[a][n]["est"][k],
                                                  ci95=[sens[a][n]["lo"][k], sens[a][n]["hi"][k]])
                                          for k, d in enumerate(DETECTORS)})
                         for n in ("primary",) + tuple(x for x, _ in SENSITIVITY)}
                     for a in ARMS},
        robustness={key(c): robust[c] for c in cells},
        circularity={key(c): circ[c] for c in cells},
        hand=hand_out, exploratory_echo_llada_hotpotqa=explo,
        summary=dict(H1=n_h1, H1_training_free=n_h1_tf, H1_size_training_free=n_size_tf,
                     H2=n_h2, H2_training_free=n_h2_tf, H3=n_h3,
                     blind_spot_shown=[key(c) for c in shown], framing=verdict,
                     definitional=flagged),
        wall_clock_min=round((time.time() - t_start) / 60, 1))), indent=2),
        encoding="utf-8")
    say(f"  written: {OUT_CSV.name} ({len(records)} rows), {OUT_JSON.name}")
    say("")
    rule()
    say("  STEP 23b COMPLETE - the per-failure-mode table, as pre-registered.")
    say("")
    say("  Phase F ends here. HARD STOP before step 24: the guide meeting sees")
    say("  this table beside the published numbers.")
    rule()
    finish(0)


# ===========================================================================
#  Regression tests:  python scripts/step23_per_mode.py --test
# ===========================================================================

def _synthetic_bundle(seed: int, arm: str, n: int = 900) -> dict:
    """A fake arm: every class present, detector 0 separates the modes the
    way the thesis predicts, the other four are noise."""
    rng = np.random.default_rng(seed)
    b = dict(arm=arm)
    b["ds"] = rng.integers(0, 2, n)
    b["fold"] = rng.integers(0, K_FOLDS, n)
    b["cls"] = rng.choice(len(CLASS), n, p=[0.3, 0.15, 0.1, 0.3, 0.1, 0.05])
    b["cls_v1"] = b["cls"].copy()
    flip = (b["cls"] == S_I) & (rng.random(n) < 0.2)
    b["cls_v1"][flip] = S_INC
    wrong = b["cls"] > 0
    b["lenient"] = wrong & (rng.random(n) < 0.05)
    b["untested"] = wrong & (rng.random(n) < 0.05)
    b["stable"] = np.where(wrong, rng.random(n), np.nan)
    b["cands"] = np.where(wrong, 1 + 5 * rng.random(n), np.nan)
    b["n_content"] = rng.integers(1, 12, n).astype(float)
    shift = np.array([0.0, 0.1, 1.5, 1.0, 1.0, 1.0])[b["cls"]]
    b["scores"] = np.vstack([rng.normal(shift, 1.0)]
                            + [rng.normal(0, 1, n) for _ in range(len(DETECTORS) - 1)])
    b["ranks"] = np.vstack([dense_ranks(x) for x in b["scores"]])
    b["tercile"] = np.empty(n, dtype=np.int64)
    for j in range(2):
        m = b["ds"] == j
        b["tercile"][m] = terciles(b["n_content"][m])
    b["keys"] = [(arm, PRIMARY[d], f"q{i}") for i, d in enumerate(b["ds"])]
    b["index"] = {k: i for i, k in enumerate(b["keys"])}
    return b


def _test() -> None:
    ok = True

    def check(name, good):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {'PASS' if good else 'FAIL'}  {name}")

    print("  LOCK 4, as the full run does it:")
    ok4, _det = lock4()
    check("LOCK 4 - pair engine, Holm, p-value, terciles, coverage", ok4)

    check("H1 readings", h1_reading(0.12, 0.001) == "supported, >= 10 pts"
          and h1_reading(0.05, 0.01) == "supported, < 10 pts"
          and h1_reading(0.12, 0.2) == "not supported"
          and h1_reading(-0.12, 0.001) == "not supported")
    check("H2 readings", h2_reading(0.55, 0.58) == "near chance"
          and h2_reading(0.58, 0.61) == "weak" and h2_reading(0.65, 0.70) == "detects"
          and h2_reading(0.40, 0.45) == "near chance, inverted")
    check("H3 readings", h3_reading(0.05, 0.01) == "supported"
          and h3_reading(0.05, 0.2) == "not supported"
          and h3_reading(-0.05, 0.001) == "not supported")
    every = {(d, a): (True, "near chance") for d in DETECTORS for a in ARMS}
    v, shown = framing(every)
    check("framing: every cell shows the blind spot -> holds",
          v.startswith("holds") and len(shown) == 10)
    v, shown = framing({c: (False, "detects") for c in every})
    check("framing: nothing supported -> withdrawn", v == "withdrawn" and not shown)
    part = dict(every)
    part[("TRE", "dream")] = (True, "weak")
    v, shown = framing(part)
    check("framing: one training-free cell only weak -> restricted, cell left out",
          v.startswith("restricted") and ("TRE", "dream") not in shown and len(shown) == 9)
    v, shown = framing({(d, a): (d not in TRAINING_FREE,
                                 "near chance" if d not in TRAINING_FREE else "detects")
                        for d in DETECTORS for a in ARMS})
    check("framing: only the rebuilds show it -> withdrawn for the framing",
          v == "withdrawn" and len(shown) == 4)
    check("Holm: a missing p-value counts as 1",
          np.allclose(holm([0.01, float("nan")]), [0.02, 1.0]))

    b = _synthetic_bundle(1, "llada")
    engines = arm_engines(b)
    check("the primary and S3-S7 are built",
          set(engines) == {"primary", "S3", "S4", "S5", "S6", "S7"})
    npos, _ = engines["primary"].set_counts()
    wrong = b["cls"] > 0
    check("S4 drops exactly the lenient-correct wrong answers",
          npos[0].sum() - engines["S4"].set_counts()[0][0].sum()
          == int(np.sum(wrong & b["lenient"])))
    check("S5 drops exactly the untestable wrong answers",
          npos[0].sum() - engines["S5"].set_counts()[0][0].sum()
          == int(np.sum(wrong & b["untested"])))
    want = sum(int(np.sum((b["ds"] == j) & (b["cls"] == c)))
               * int(np.sum((b["ds"] == j) & (b["cls"] == 0)))
               for j in range(2) for c in range(1, len(CLASS)))
    check("S7 compares every within-dataset pair, folds ignored",
          engines["S7"].pairs[1:].sum() == want)
    check("S3 moves labels only: same positives in all, different by mode",
          engines["S3"].set_counts()[0][0].sum() == npos[0].sum()
          and engines["S3"].set_counts()[0][S_I].sum() < npos[S_I].sum())
    r = evaluate(engines["primary"])
    dil = contrast(r["pooled"], S_I, S_L)
    check("a detector built to show the effect shows it (dIL > 0.3, interval above 0)",
          dil["est"][0] > 0.3 and dil["lo"][0] > 0)
    check("noise detectors do not (all |dIL| < 0.15)",
          np.all(np.abs(dil["est"][1:]) < 0.15))
    check("S2 = the mean of the two per-dataset AUROCs",
          abs(r["mean"][0][0, S_L] - np.mean(r["groups"][0][0, S_L, :])) < 1e-12)
    # Shared correct answers make AUROC(I) and AUROC(L) covary positively, so
    # the paired difference varies LESS than two independent estimates would.
    var_i = np.var(r["pooled"][1][:, 0, S_I], ddof=1)
    var_l = np.var(r["pooled"][1][:, 0, S_L], ddof=1)
    check("replicates are paired: SD(dIL) < SD of an unpaired difference",
          dil["sd"][0] < math.sqrt(var_i + var_l))

    b2 = _synthetic_bundle(2, "dream", n=700)
    bundles = {"llada": b, "dream": b2}
    items = ([("llada", b["keys"][i], "L") for i in np.flatnonzero(b["cls"] == S_L)[:9]]
             + [("dream", b2["keys"][i], "I") for i in np.flatnonzero(b2["cls"] == S_I)[:7]])
    he = hand_engine(bundles, items)
    hp, hn = he.set_counts()
    check("hand engine: positives are the items, negatives every correct answer",
          hp[1].sum() == 9 and hp[2].sum() == 7
          and hn.sum() == int(np.sum(b["cls"] == 0) + np.sum(b2["cls"] == 0)))
    check("hand engine: one group per arm, strata never mix the arms",
          he.group_ids.tolist() == [0, 1])
    ee = echo_engine(b)
    ep, _en = ee.set_counts()
    hq = b["ds"] == 1
    check("echo split: HotpotQA only; echo and the other wrong answers",
          ep[1].sum() == int(np.sum(hq & (b["cls"] == CLASS["echo"])))
          and ep[2].sum() == int(np.sum(hq & (b["cls"] > 0) & (b["cls"] != CLASS["echo"]))))
    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        _test()
    else:
        main()
