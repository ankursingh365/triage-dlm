#!/usr/bin/env python3
"""
Step T6e - the size of techqa v1.0 (claude/stepT6-preregistration.md, 10.4; D6, D37)
=====================================================================================

    python scripts\\stepT6e_power.py --test
    python scripts\\stepT6e_power.py --compute      # after T6d's --compare

The question (D37). How many items must techqa v1.0 hold, so that the contrast that
held everywhere on fact QA - DeltaCL = AUROC(inconsistent) - AUROC(locked_in), per arm,
pooled over techqa, with one mode's wrong answers as positives and the correct answers
as negatives - is detected with 80% power?

THE RULE (section 10.4, fixed on 2026-10-27, before any answer was read)
    alpha 0.05, two-sided, over the 10 detector x arm cells; planning uses the strictest
    Holm step, alpha / 10. Hanley and McNeil's standard errors, at AUROC 0.65 for both
    modes; the correlation from shared negatives is ignored, which is conservative:

        MDE(N) = (z(1 - 0.0025) + z(0.80)) * sqrt(SE_C^2 + SE_L^2)
        n_L = N e s_L,   n_C = N e s_C,   n_neg = N (1 - e)

    e is the certified matcher's error rate on the frame (D31); s_L and s_C are the
    rule's shares of locked_in and inconsistent among the wrong answers (T6d's
    classify_calibrated on every frame answer). For an arm where T6d's transfer did not
    hold, T6d's design-weighted hand shares are used instead.
    N*: the smallest N, in steps of 100 and not below the current batch, with an MDE of
    at most 0.10 in both arms. Cap: 2,500 items. If N* is larger, the recommendation is
    2,500, and the MDE reached there is reported.
    For information: the MDE for H1 (DeltaIL) at the recommended size; per domain and
    per answer type (descriptive cells); feasibility (the T2 frames, the computed
    templates, T7's verification sample). Claude computes and recommends; Ankur
    decides (D6).

DETAILS THIS TOOL FIXES (the pre-registration's section 10.9, written before it runs)
    - z from the standard normal quantile function (statistics.NormalDist): the sum is
      3.648655. The counts n_L, n_C and n_neg are expected values, not rounded.
    - An MDE is not defined when a count is below 2 (as in 18f and 19a), and such an N
      does not reach the target.
    - The candidates are N = 100, 200, ... from the first multiple of 100 not below the
      batch (t4_batch1: 489 items, so from 500). N* is searched up to 20,000, for
      information beyond the cap.
    - "Among the wrong answers" counts every wrong answer of the frame, the empty ones
      too: n_L must count the locked-in answers among N e wrong ones.
    - The hand shares (transfer failed) are T6d's design-weighted shares among the
      labelled wrong answers, times their share of all wrong answers.
    - The descriptive cells use each cell's own pilot rates (e and the rule's shares,
      from the frame's answers of that domain or answer type) at N times the cell's
      share of the batch.
    - Feasibility is at the batch's composition (per domain and kind): grounded items
      against the domain's T2 frame (one item per article); computed items against
      the registered templates, three items each at most; executed items have no cap.
      T7's verification sample is the plan's rule: 25 per (domain, kind) stratum or
      10% of the new items, whichever is larger, and at least 300; Ankur's time at
      8-10 hours per 300 items, plus 1.5 hours for a retest of 100.

THE CHECKS, before anything is computed
    LOCK 1  known answers: section 10.4's planning table reproduces exactly (N* at 0.10
            and 0.12, the MDE at 1,000 and 2,000, for its three rows of rates).
    LOCK 2  the inputs: the batch and S1 against their pins; the frame from T5c's items
            file, against its manifest; T6c's results (the frozen matcher, certified in
            both arms, on this batch, T5c file and frame); T6d's seal, results, key and
            measures file, each against the next (sha256); the measures' answers are
            frame answers; e and the rule's shares, recomputed from the measures file,
            equal T6c's and T6d's figures.

A6: the report prints counts, rates and digests only - never a question, gold or answer.

WRITES  data\\techqa\\t6\\t6e_power.json (once; a rerun reproduces it) and the report
        outputs\\stepT6e_power.txt.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Dict, List, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config, techqa                                                 # noqa: E402
    from src import techqa_match as tm                                             # noqa: E402
    from src import techqa_pilot as tp                                             # noqa: E402
    from src import techqa_templates as tt                                         # noqa: E402
except ImportError as exc:                                                         # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                                           # pragma: no cover
        pass

# ===========================================================================
# The registered rule (section 10.4, D37) and the details of section 10.9
# ===========================================================================

PREREG = "claude/stepT6-preregistration.md, section 10.4 (D6, D37); details in 10.9"
MATCHER_DIGEST = "d83fc7e923164b1b1e91282b4045519114f68234277544e60f4bdb8b496929d6"
ARMS = ("llada", "dream")
ARM_NAME = {"llada": "LLaDA", "dream": "Dream"}
ALPHA = 0.05
CELLS = 10                                    # detector x arm cells; Holm's strictest step
POWER = 0.80
AUC = 0.65
TARGET = 0.10                                 # D37, approved 2026-10-27
CAP = 2500
STEP = 100
SEARCH_MAX = 20_000
Z_SUM = NormalDist().inv_cdf(1 - ALPHA / (2 * CELLS)) + NormalDist().inv_cdf(POWER)

# Section 10.4's planning table: (row, e, s_L, s_C, N* at 0.10, N* at 0.12, MDE at 1,000, at 2,000)
PLANNING = (("LLaDA (fact-QA rates)", 0.739, 0.180, 0.512, 1900, 1300, 0.135, 0.095),
            ("Dream (fact-QA rates)", 0.730, 0.390, 0.557, 1300, 1000, 0.114, 0.080),
            ("LLaDA, more degenerate", 0.60, 0.15, 0.40, 2300, 1600, 0.149, 0.105))

# Feasibility (information): the T2 frames (articles in the mapped sections, T2b result,
# 2026-10-01), the templates' item cap, and T7's verification rule (the plan, T7 section).
FRAMES = {"physics": 1360, "chemistry": 1180, "biology": 1141, "engineering": 1311,
          "cs": 430, "programming": 109, "maths": 1157}
ITEMS_PER_TEMPLATE_MAX = 3
T7_PER_STRATUM, T7_SHARE, T7_MIN = 25, 0.10, 300
T7_HOURS_PER_300 = (8.0, 10.0)
T7_RETEST_HOURS = 1.5
DOMAIN_LABEL = {"cs": "computer science", "maths": "mathematics"}      # T5's words

T5C_FORMAT = "techqa-t5c-items/1"
T6C_RESULTS_FORMAT = "techqa-t6c-results/1"
T6D_RESULTS_FORMAT = "techqa-t6d-results/1"
T6D_KEY_FORMAT = "techqa-t6d-key/1"
T6D_MEASURES_FORMAT = "techqa-t6d-measures/1"
T6D_SEAL_FORMAT = "techqa-t6d-seal/1"
OUT_FORMAT = "techqa-t6e-power/1"
TOL = 5e-7                                    # the r6 rounding of T6c's and T6d's files


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> Optional[str]:
    return sha256_bytes(Path(path).read_bytes()) if Path(path).is_file() else None


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def read_jsonl(data: bytes) -> List[dict]:
    return [json.loads(ln) for ln in data.decode("utf-8").splitlines() if ln.strip()]


def write_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def r6(x) -> Optional[float]:
    return None if x is None or not math.isfinite(x) else round(float(x), 6)


def fmt(x, nd: int = 3) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x:.{nd}f}"


class Stop(RuntimeError):
    """A condition that ends the run; the message says what to do."""


_lines: List[str] = []
QUIET = [False]


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(title: str) -> None:
    del _lines[:]
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T6e: {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if not QUIET[0]:
        print(f"\nSaved to {path}")


# ===========================================================================
# The formula
# ===========================================================================

def hm_se(auc: float, n_pos: float, n_neg: float) -> float:
    """Hanley and McNeil's (1982) standard error of an AUROC (18f's and 19a's form)."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc * auc)
           + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)
    return math.sqrt(var)


def mde(n_a: float, n_b: float, n_neg: float, auc: float = AUC) -> float:
    """The minimum detectable difference between two modes' AUROCs; not defined (NaN)
    when a count is below 2."""
    if min(n_a, n_b, n_neg) < 2:
        return float("nan")
    return Z_SUM * math.sqrt(hm_se(auc, n_a, n_neg) ** 2 + hm_se(auc, n_b, n_neg) ** 2)


def counts(n: float, e: float, s_a: float, s_b: float) -> Tuple[float, float, float]:
    return n * e * s_a, n * e * s_b, n * (1 - e)


def mde_at(n: float, e: float, s_a: float, s_b: float) -> float:
    return mde(*counts(n, e, s_a, s_b))


def reaches(value: float, target: float = TARGET) -> bool:
    return math.isfinite(value) and value <= target


def first_n(e: float, s_a: float, s_b: float, start: int, target: float = TARGET,
            stop: int = SEARCH_MAX) -> Optional[int]:
    """The smallest N in start, start + 100, ... (at most `stop`) whose MDE reaches the
    target; None if none does."""
    for n in range(start, stop + 1, STEP):
        if reaches(mde_at(n, e, s_a, s_b), target):
            return n
    return None


def start_of(batch_n: int) -> int:
    """The first multiple of 100 not below the batch."""
    return int(math.ceil(batch_n / STEP) * STEP)


def planning_problems() -> List[str]:
    """LOCK 1: section 10.4's planning table, recomputed."""
    bad = []
    for row, e, s_l, s_c, n10, n12, m1000, m2000 in PLANNING:
        got = (first_n(e, s_l, s_c, 500, 0.10), first_n(e, s_l, s_c, 500, 0.12),
               round(mde_at(1000, e, s_l, s_c), 3), round(mde_at(2000, e, s_l, s_c), 3))
        if got != (n10, n12, m1000, m2000):
            bad.append(f"{row}: got {got}, the pre-registration says {(n10, n12, m1000, m2000)}")
    if round(Z_SUM, 3) != 3.649:
        bad.append(f"z(1 - 0.0025) + z(0.80) is {Z_SUM}, not 3.649")
    return bad


# ===========================================================================
# Paths and inputs
# ===========================================================================

@dataclass
class Paths:
    data_dir: Path = field(default_factory=lambda: config.DATA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)
    batch: Optional[Path] = None

    @property
    def techqa_dir(self) -> Path:
        return Path(self.data_dir) / "techqa"

    @property
    def t5c_items(self) -> Path:
        return self.techqa_dir / "checks" / "t5c_items.jsonl"

    @property
    def t5c_manifest(self) -> Path:
        return self.techqa_dir / "checks" / "t5c.sha256"

    @property
    def t6c_results(self) -> Path:
        return self.techqa_dir / "human" / "t6c" / "t6c_results.json"

    @property
    def t6d(self) -> Path:
        return self.techqa_dir / "human" / "t6d"

    @property
    def t6d_results(self) -> Path:
        return self.t6d / "t6d_results.json"

    @property
    def t6d_key(self) -> Path:
        return self.t6d / "t6d_key.json"

    @property
    def t6d_measures(self) -> Path:
        return self.t6d / "t6d_measures.jsonl"

    @property
    def t6d_seals(self) -> Path:
        return self.t6d / "t6d_seals.jsonl"

    @property
    def out(self) -> Path:
        return self.techqa_dir / "t6" / "t6e_power.json"

    def batch_path(self) -> Path:
        return Path(self.batch) if self.batch else tp.batch_path()

    def report(self) -> Path:
        return Path(self.out_dir) / "stepT6e_power.txt"


@dataclass
class Pins:
    batch: Optional[str] = tp.BATCH_SHA256
    s1: Optional[str] = tp.S1_SHA256


@dataclass
class Arm:
    frame: int
    wrong: int
    empty: int
    modes: "Counter"                       # rule's modes among the wrong answers
    transfer: bool
    hand: Dict[str, float]                 # T6d's hand shares among all wrong answers (L, I, C)
    e: float
    rule: Dict[str, float]                 # the rule's shares among all wrong answers (L, I, C)

    @property
    def used(self) -> Dict[str, float]:
        return self.rule if self.transfer else self.hand

    @property
    def source(self) -> str:
        return "the rule's shares (T6d: transfer held)" if self.transfer else \
            "T6d's hand shares (T6d: transfer did not hold)"


@dataclass
class Inputs:
    batch: List[dict]                      # every item of t4_batch1
    frame: List[str]
    measures: Dict[str, Dict[str, dict]]   # arm -> qid -> T6d's measures row
    arms: Dict[str, Arm]
    shas: "OrderedDict[str, str]"


def read_batch(paths: Paths, pins: Pins) -> Tuple[List[dict], List[str], str]:
    try:
        s1_items = tp.load_s1(paths.batch_path(), pins.batch, pins.s1)
    except FileNotFoundError as exc:
        raise Stop(f"the batch is missing: {exc}")
    except tp.PinError as exc:
        raise Stop(f"S1: {exc}")
    raw = paths.batch_path().read_bytes()
    items = read_jsonl(raw)
    return items, sorted(it["qid"] for it in s1_items), sha256_bytes(raw)


def read_frame(paths: Paths, s1: Sequence[str]) -> Tuple[List[str], str]:
    if not paths.t5c_items.exists() or not paths.t5c_manifest.exists():
        raise Stop(f"{paths.t5c_items.name} or {paths.t5c_manifest.name} is missing: T5c writes them")
    sha = file_sha(paths.t5c_items)
    if paths.t5c_manifest.read_text(encoding="utf-8").split()[:1] != [sha]:
        raise Stop(f"{paths.t5c_items.name} does not match its manifest {paths.t5c_manifest.name}")
    rows = read_jsonl(paths.t5c_items.read_bytes())
    if not rows or rows[0].get("kind") != "header" or rows[0].get("format") != T5C_FORMAT:
        raise Stop(f"{paths.t5c_items.name} is not T5c's items file")
    body = rows[1:]
    if sorted(r["qid"] for r in body if r.get("s1")) != sorted(s1):
        raise Stop(f"the S1 rows of {paths.t5c_items.name} are not the S1 items")
    return sorted(r["qid"] for r in body if r.get("s1") and r.get("status") == "valid"), sha


def need(path: Path, what: str) -> bytes:
    if not path.exists():
        raise Stop(f"{path.name} is missing: {what}")
    return path.read_bytes()


def load_inputs(paths: Paths, pins: Pins) -> Inputs:
    batch, s1, batch_sha = read_batch(paths, pins)
    frame, t5c_sha = read_frame(paths, s1)
    if not frame:
        raise Stop("the frame is empty")
    shas: "OrderedDict[str, str]" = OrderedDict([
        ("t4_batch1.jsonl", batch_sha), ("S1 qids", tp.qids_digest(s1)), ("t5c_items.jsonl", t5c_sha),
        ("frame qids", tp.qids_digest(frame))])
    # T6c: the matcher certified on this frame
    raw = need(paths.t6c_results, "T6c's --compare writes it")
    shas["t6c_results.json"] = sha256_bytes(raw)
    t6c = json.loads(raw.decode("utf-8"))
    if t6c.get("format") != T6C_RESULTS_FORMAT or (t6c.get("matcher") or {}).get("code_digest") != MATCHER_DIGEST:
        raise Stop("t6c_results.json is not T6c's results for the frozen matcher")
    if t6c.get("certified") is not True:
        raise Stop("T6c did not certify the matcher in both arms; T6e waits (D33)")
    for name in ("t4_batch1.jsonl", "t5c_items.jsonl", "frame qids"):
        if (t6c.get("inputs") or {}).get(name) != shas[name]:
            raise Stop(f"T6c ran on another {name} than the one here")
    # T6d: sealed, compared; results, key and measures each against the next
    seals = read_jsonl(need(paths.t6d_seals, "T6d's --seal writes it"))
    seal = [r for r in seals if r.get("kind") == "seal" and r.get("format") == T6D_SEAL_FORMAT]
    if len(seal) != 1:
        raise Stop("t6d_seals.jsonl holds no single T6d seal")
    raw = need(paths.t6d_results, "T6d's --compare writes it")
    shas["t6d_results.json"] = sha256_bytes(raw)
    res = json.loads(raw.decode("utf-8"))
    if res.get("format") != T6D_RESULTS_FORMAT:
        raise Stop("t6d_results.json is not T6d's results")
    if (res.get("seal") or {}).get("files") != seal[0]["files"]:
        raise Stop("t6d_results.json was not computed from the sealed T6d answer sheets")
    key_raw = need(paths.t6d_key, "download it as T6d's seal report says")
    m_raw = need(paths.t6d_measures, "download it as T6d's seal report says")
    shas["t6d_key.json"], shas["t6d_measures.jsonl"] = sha256_bytes(key_raw), sha256_bytes(m_raw)
    key = json.loads(key_raw.decode("utf-8"))
    if key.get("format") != T6D_KEY_FORMAT or res.get("key_sha256") != shas["t6d_key.json"]:
        raise Stop("t6d_key.json is not the key T6d's results were computed with")
    if key.get("measures_sha256") != shas["t6d_measures.jsonl"] or res.get("measures_sha256") != shas["t6d_measures.jsonl"]:
        raise Stop("t6d_measures.jsonl is not the file T6d's key and results were built with")
    rows = read_jsonl(m_raw)
    if not rows or rows[0].get("format") != T6D_MEASURES_FORMAT:
        raise Stop("t6d_measures.jsonl is not T6d's measures file")
    for name in ("t4_batch1.jsonl", "t5c_items.jsonl", "frame qids", "t6c_results.json"):
        if (rows[0].get("inputs") or {}).get(name) != shas[name]:
            raise Stop(f"T6d ran on another {name} than the one here")
    measures: Dict[str, Dict[str, dict]] = {arm: {} for arm in ARMS}
    fset = set(frame)
    for r in rows[1:]:
        if r.get("arm") not in measures or r.get("qid") not in fset:
            raise Stop("t6d_measures.jsonl holds an answer outside the frame")
        measures[r["arm"]][r["qid"]] = r
    arms = {}
    for arm in ARMS:
        m = measures[arm]
        wrong = len(m)
        a6c = (t6c.get("arms") or {}).get(arm) or {}
        a6d = (res.get("arms") or {}).get(arm) or {}
        t6e_in = a6d.get("t6e_inputs") or {}
        if a6c.get("frame") != len(frame):
            raise Stop(f"T6c's frame for {arm} is not this frame")
        e = wrong / len(frame)
        for name, got in (("T6c's matcher_wrong_share_of_frame", a6c.get("matcher_wrong_share_of_frame")),
                          ("T6d's e", t6e_in.get("e_matcher_wrong_share"))):
            if got is None or abs(got - e) > TOL:
                raise Stop(f"{arm}: the wrong answers in T6d's measures file give e = {e:.6f}, {name} "
                           f"is {got}")
        modes = Counter(r["mode"] for r in m.values() if r.get("mode"))
        rule = {"L": modes["locked_in"] / wrong if wrong else 0.0,
                "I": modes["interleaving"] / wrong if wrong else 0.0,
                "C": modes["inconsistent"] / wrong if wrong else 0.0}
        for x, name in (("L", "s_L_rule_among_all_wrong"), ("C", "s_C_rule_among_all_wrong")):
            if t6e_in.get(name) is None or abs(t6e_in[name] - rule[x]) > TOL:
                raise Stop(f"{arm}: the rule's share {x} recomputed ({rule[x]:.6f}) is not T6d's "
                           f"({t6e_in.get(name)})")
        frac = t6e_in.get("measured_share_of_wrong")
        shares = ((a6d.get("estimates") or {}).get("shares_hand") or {})
        try:
            hand = {x: float(shares[x]["point"]) * float(frac) for x in ("L", "I", "C")}
        except (KeyError, TypeError, ValueError):
            hand = {x: float("nan") for x in ("L", "I", "C")}
        transfer = (res.get("transfer") or {}).get(arm)
        if not isinstance(transfer, bool):
            raise Stop(f"t6d_results.json has no transfer verdict for {arm}")
        arms[arm] = Arm(frame=len(frame), wrong=wrong,
                        empty=sum(1 for r in m.values() if r.get("empty")), modes=modes,
                        transfer=transfer, hand=hand, e=e, rule=rule)
    return Inputs(batch, frame, measures, arms, shas)


# ===========================================================================
# The computation
# ===========================================================================

def cell_rates(inp: Inputs, arm: str, members: Sequence[str]) -> Tuple[float, float, float, int]:
    """(e, s_L, s_C, frame items) of one cell, from the frame's answers of its items."""
    fset = set(inp.frame)
    mine = [q for q in members if q in fset]
    m = inp.measures[arm]
    wrong = [m[q] for q in mine if q in m]
    if not mine:
        return float("nan"), float("nan"), float("nan"), 0
    n_l = sum(1 for r in wrong if r.get("mode") == "locked_in")
    n_c = sum(1 for r in wrong if r.get("mode") == "inconsistent")
    e = len(wrong) / len(mine)
    return (e, (n_l / len(wrong)) if wrong else 0.0, (n_c / len(wrong)) if wrong else 0.0, len(mine))


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def compute(inp: Inputs) -> "OrderedDict":
    n0 = len(inp.batch)
    start = start_of(n0)
    out = OrderedDict()
    out["batch_items"] = n0
    out["candidates"] = f"N = {start}, {start + STEP}, ... (steps of {STEP}, not below the batch)"
    per_arm = OrderedDict()
    for arm in ARMS:
        a = inp.arms[arm]
        s = a.used
        star = first_n(a.e, s["L"], s["C"], start)
        curve = OrderedDict()
        for n in range(start, CAP + 1, STEP):
            n_l, n_c, n_neg = counts(n, a.e, s["L"], s["C"])
            curve[str(n)] = OrderedDict([("n_L", n_l), ("n_C", n_c), ("n_neg", n_neg),
                                         ("mde", mde(n_l, n_c, n_neg))])
        per_arm[arm] = OrderedDict([
            ("frame", a.frame), ("wrong", a.wrong), ("empty", a.empty), ("e", a.e),
            ("transfer", a.transfer), ("shares_source", a.source),
            ("rule_shares", a.rule), ("hand_shares", a.hand), ("shares_used", s),
            ("n_star", star), ("curve", curve)])
    stars = [per_arm[arm]["n_star"] for arm in ARMS]
    n_star = None if any(x is None for x in stars) else max(stars)
    rec = CAP if n_star is None or n_star > CAP else n_star
    out["arms"] = per_arm
    out["n_star"] = n_star
    out["binding_arm"] = None if n_star is None else max(ARMS, key=lambda arm: per_arm[arm]["n_star"] or 0)
    out["recommendation"] = rec
    out["capped"] = n_star is None or n_star > CAP
    out["mde_at_recommendation"] = OrderedDict(
        (arm, mde_at(rec, inp.arms[arm].e, inp.arms[arm].used["L"], inp.arms[arm].used["C"])) for arm in ARMS)
    out["mde_h1_at_recommendation"] = OrderedDict(
        (arm, mde_at(rec, inp.arms[arm].e, inp.arms[arm].used["I"], inp.arms[arm].used["L"])) for arm in ARMS)
    # descriptive cells: per domain and per answer type, at the recommendation
    by_domain: Dict[str, List[str]] = {}
    by_type: Dict[str, List[str]] = {}
    for it in inp.batch:
        by_domain.setdefault(it["domain"], []).append(it["qid"])
        by_type.setdefault(tm.rule_of(it), []).append(it["qid"])
    cells = OrderedDict()
    for kind, groups, order in (("domain", by_domain, techqa.DOMAINS), ("type", by_type, ("term", "number", "code"))):
        for g in order:
            members = groups.get(g, [])
            share = len(members) / n0
            row = OrderedDict([("kind", kind), ("cell", g), ("batch_share", share), ("items_at_rec", rec * share)])
            for arm in ARMS:
                e, s_l, s_c, nf = cell_rates(inp, arm, members)
                row[arm] = OrderedDict([("frame_items", nf), ("e", e), ("s_L", s_l), ("s_C", s_c),
                                        ("mde", mde_at(rec * share, e, s_l, s_c) if nf else float("nan"))])
            cells[f"{kind}:{g}"] = row
    out["cells"] = cells
    # feasibility, at the batch's composition
    strata = Counter((it["domain"], it["source"]["kind"]) for it in inp.batch)
    templates = Counter(t.domain for t in tt.REGISTRY.values())
    feas = OrderedDict()
    new_total = 0
    for (dom, kind), cnt in sorted(strata.items(), key=lambda x: (techqa.DOMAINS.index(x[0][0]),
                                                                  techqa.KINDS.index(x[0][1]))):
        needed = round_half_up(rec * cnt / n0)
        new = max(0, needed - cnt)
        new_total += new
        if kind == "grounded":
            limit, what = FRAMES.get(dom), "T2 frame articles, one item each"
        elif kind == "computed":
            limit, what = templates.get(dom, 0) * ITEMS_PER_TEMPLATE_MAX, \
                f"{templates.get(dom, 0)} templates x {ITEMS_PER_TEMPLATE_MAX} items"
        else:
            limit, what = None, "no cap: snippets are written"
        feas[f"{dom}/{kind}"] = OrderedDict([("batch", cnt), ("needed", needed), ("new", new),
                                             ("limit", limit), ("limit_is", what),
                                             ("within", None if limit is None else needed <= limit)])
    sample = max(T7_PER_STRATUM * len(strata), int(math.ceil(T7_SHARE * new_total)), T7_MIN)
    out["feasibility"] = OrderedDict([
        ("strata", feas), ("new_items", new_total),
        ("t7_verification_sample", sample),
        ("t7_hours", [sample * T7_HOURS_PER_300[0] / 300 + T7_RETEST_HOURS,
                      sample * T7_HOURS_PER_300[1] / 300 + T7_RETEST_HOURS])])
    return out


def _json_ready(obj):
    if isinstance(obj, dict):
        return OrderedDict((str(k), _json_ready(v)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, float):
        return r6(obj)
    return obj


def out_bytes(inp: Inputs, result: "OrderedDict") -> bytes:
    return json_bytes(_json_ready(OrderedDict([
        ("format", OUT_FORMAT), ("prereg", PREREG),
        ("rule", OrderedDict([("contrast", "DeltaCL = AUROC(inconsistent) - AUROC(locked_in), per arm, pooled"),
                              ("alpha", ALPHA), ("cells", CELLS), ("power", POWER), ("auroc", AUC),
                              ("z_sum", Z_SUM), ("target_mde", TARGET), ("cap", CAP), ("step", STEP)])),
        ("inputs", inp.shas),
        ("result", result),
        ("decision", "Claude computes and recommends; Ankur decides (D6)")])))


# ===========================================================================
# --compute
# ===========================================================================

def run_compute(paths: Optional[Paths] = None, pins: Optional[Pins] = None) -> int:
    paths = paths or Paths()
    pins = pins or Pins()
    banner("the size (D6, D37)")
    try:
        bad = planning_problems()
        if bad:
            raise Stop("LOCK 1 failed: " + "; ".join(bad))
        inp = load_inputs(paths, pins)
        result = compute(inp)
        data = out_bytes(inp, result)
        if paths.out.exists() and paths.out.read_bytes() != data:
            raise Stop(f"{paths.out.name} exists with other content: an input changed. Nothing was "
                       f"written; send this report to Claude")
        status = "unchanged" if paths.out.exists() else "written"
        if status == "written":
            write_atomic(paths.out, data)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.report())
        return 2
    say("  LOCK 1 - known answers: section 10.4's planning table reproduces exactly")
    for row, e, s_l, s_c, n10, n12, m1000, m2000 in PLANNING:
        say(f"    {row:24} e {e:.3f} s_L {s_l:.3f} s_C {s_c:.3f}: N* {n10:,} at 0.10, {n12:,} at 0.12; "
            f"MDE {m1000:.3f} at 1,000, {m2000:.3f} at 2,000")
    say(f"    z(1 - 0.0025) + z(0.80) = {Z_SUM:.6f}")
    say("  LOCK 2 - the inputs")
    for name, sha in inp.shas.items():
        say(f"    {name:22} {sha}")
    say("    the batch and S1 = their pins; the frame = T5c's; T6c certified both arms on it; T6d's")
    say("    seal, results, key and measures agree; e and the rule's shares recomputed = T6c's and T6d's")
    say("    PASS")
    say("")
    say("  THE INPUTS (the frame of D31)")
    for arm in ARMS:
        a = inp.arms[arm]
        s = a.used
        say(f"    {ARM_NAME[arm]:6} frame {a.frame}, wrong {a.wrong} (e {fmt(a.e)}; {a.empty} empty)")
        say(f"           rule's shares among all wrong: L {fmt(a.rule['L'])}, C {fmt(a.rule['C'])}, "
            f"I {fmt(a.rule['I'])}; hand: L {fmt(a.hand['L'])}, C {fmt(a.hand['C'])}, I {fmt(a.hand['I'])}")
        say(f"           used: {a.source}: s_L {fmt(s['L'])}, s_C {fmt(s['C'])}")
    say("")
    say(f"  THE CURVE: MDE of DeltaCL (80% power, alpha 0.05 / {CELLS}, AUROC {AUC}); target {TARGET:.2f}")
    say(f"    {'N':>5}" + "".join(f"   {ARM_NAME[a] + ':':7}{'n_L':>6}{'n_C':>6}{'n_neg':>7}{'MDE':>7}"
                                   for a in ARMS))
    shown = sorted({result["recommendation"], start_of(len(inp.batch))}
                   | set(range(start_of(len(inp.batch)), CAP + 1, 500)))
    for n in shown:
        cells = ""
        for arm in ARMS:
            c = result["arms"][arm]["curve"].get(str(n))
            if c is None:
                a = inp.arms[arm]
                n_l, n_c, n_neg = counts(n, a.e, a.used["L"], a.used["C"])
                c = {"n_L": n_l, "n_C": n_c, "n_neg": n_neg, "mde": mde(n_l, n_c, n_neg)}
            cells += f"   {'':7}{c['n_L']:6.0f}{c['n_C']:6.0f}{c['n_neg']:7.0f}{fmt(c['mde']):>7}"
        say(f"    {n:5,}" + cells)
    say("")
    for arm in ARMS:
        st = result["arms"][arm]["n_star"]
        say(f"  N* {ARM_NAME[arm]:6}: " + (f"{st:,}" if st else f"not reached by {SEARCH_MAX:,}"))
    n_star = result["n_star"]
    rec = result["recommendation"]
    say("  N* (both arms): " + (f"{n_star:,}" if n_star else "not reached")
        + (f"; binding arm {ARM_NAME[result['binding_arm']]}" if result["binding_arm"] else ""))
    say("")
    say("  INFORMATION (no criterion)")
    say("    H1 (DeltaIL) at the recommendation: " + "; ".join(
        f"{ARM_NAME[a]} MDE {fmt(result['mde_h1_at_recommendation'][a])}" for a in ARMS)
        + " (descriptive on techqa, T13)")
    say("    per domain and answer type, at the recommendation (the cell's own pilot rates):")
    say(f"      {'cell':20}{'items':>7}" + "".join(f"   {ARM_NAME[a] + ':':7}{'e':>6}{'s_L':>6}{'s_C':>6}{'MDE':>7}"
                                                 for a in ARMS))
    for name, row in result["cells"].items():
        label = DOMAIN_LABEL.get(row["cell"], row["cell"])
        parts = ""
        for arm in ARMS:
            c = row[arm]
            parts += (f"   {'':7}{fmt(c['e'], 2):>6}{fmt(c['s_L'], 2):>6}{fmt(c['s_C'], 2):>6}"
                      f"{fmt(c['mde']):>7}")
        say(f"      {label:20}{row['items_at_rec']:7.0f}" + parts)
    f = result["feasibility"]
    say(f"    feasibility at {rec:,} items, at the batch's composition ({len(inp.batch)} items now):")
    for name, s in f["strata"].items():
        dom, kind = name.split("/")
        lim = "-" if s["limit"] is None else f"{s['limit']:,}"
        flag = "" if s["within"] in (None, True) else (
            "   MORE TEMPLATES NEEDED (from the pool)" if kind == "computed" else "   OVER THE FRAME")
        say(f"      {DOMAIN_LABEL.get(dom, dom) + ' ' + kind:28} now {s['batch']:4d}, needed {s['needed']:6,} "
            f"(new {s['new']:6,}); limit {lim:>6} ({s['limit_is']}){flag}")
    say(f"      T7's verification sample: {f['t7_verification_sample']} items; Ankur's time about "
        f"{f['t7_hours'][0]:.1f}-{f['t7_hours'][1]:.1f} hours, the retest included")
    say("")
    say(f"  FILE {paths.out.name}  sha256 {file_sha(paths.out)}  ({status})")
    say("=" * 78)
    if result["capped"]:
        say(f"  RECOMMENDATION (Claude): {CAP:,} items, the cap. MDE there: " + ", ".join(
            f"{ARM_NAME[a]} {fmt(result['mde_at_recommendation'][a])}" for a in ARMS)
            + f" (target {TARGET} not reached in every arm)")
    else:
        say(f"  RECOMMENDATION (Claude): {rec:,} items. MDE there: " + ", ".join(
            f"{ARM_NAME[a]} {fmt(result['mde_at_recommendation'][a])}" for a in ARMS))
    say("  DECISION: Ankur's (D6). Send this report to Claude, with the size you choose.")
    say("  (A6: no question, gold or answer is printed here.)")
    say("=" * 78)
    save_report(paths.report())
    return 0


# ===========================================================================
# Tests
# ===========================================================================

T6D_TOOL = "stepT6d_mode_transfer.py"
T6D_TOOL_SHA256 = "317a50833ed954757688fafdf2b9205c1c8656a1cc26c021ca81fb2f6005b985"


def _t6d():
    """The T6d tool, for its test tree (a full T6c / T6d flow on invented items)."""
    path = REPO_ROOT / "scripts" / T6D_TOOL
    if not path.exists() or sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n")) != T6D_TOOL_SHA256:
        return None
    name = "_stepT6e_t6d"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Flow:
    """T6d's own test tree, run through build, labels, seal and compare. `change`
    maps (sheet, n) to the letter written instead of the rule's."""

    def __init__(self, case: unittest.TestCase, change_fn=None):
        self.t6d = _t6d()
        if self.t6d is None:
            case.skipTest(f"scripts\\{T6D_TOOL} is not here (or not the pinned one)")
        orig = self.t6d._Tree.write_t6c

        def write_t6c(tree, verdicts, certified=(True, True)):
            """T6d's test tree, with the field T6c's real results carry and T6e reads."""
            orig(tree, verdicts, certified)
            res = json.loads(tree.paths.t6c_results.read_text(encoding="utf-8"))
            for arm in ARMS:
                wrong = sum(1 for v in verdicts[arm].values() if not v.correct)
                res["arms"][arm]["matcher_wrong_share_of_frame"] = r6(wrong / len(tree.frame))
            write_atomic(tree.paths.t6c_results, json_bytes(res))
        with mock.patch.object(self.t6d._Tree, "write_t6c", write_t6c):
            self.tree = self.t6d._Tree(case)
        tree = self.tree
        assert tree.build() == 0
        key = tree.key()
        change = change_fn(key) if change_fn else {}
        tree.fill(change)
        assert tree.run(self.t6d.run_seal) == 0
        assert tree.run(self.t6d.run_compare, pins=tree.pins, design=tree.design) == 0
        self.paths = Paths(data_dir=tree.paths.data_dir, out_dir=tree.paths.out_dir, batch=tree.paths.batch)
        self.pins = Pins(batch=None, s1=None)
        self.case = case

    def compute(self) -> int:
        QUIET[0] = True
        try:
            return run_compute(self.paths, self.pins)
        finally:
            QUIET[0] = False

    def result(self) -> dict:
        return json.loads(self.paths.out.read_text(encoding="utf-8"))

    def report(self) -> str:
        return self.paths.report().read_text(encoding="utf-8")

    def t6d_results(self) -> dict:
        return json.loads(self.paths.t6d_results.read_text(encoding="utf-8"))


class TestFormula(unittest.TestCase):

    def test_planning_table_reproduces(self):
        self.assertEqual(planning_problems(), [])
        self.assertAlmostEqual(Z_SUM, 2.807034 + 0.841621, places=5)

    def test_same_formula_as_18f(self):
        path = REPO_ROOT / "scripts" / "step18f_gold_matcher.py"
        if not path.exists():
            self.skipTest("step18f_gold_matcher.py is not here")
        spec = importlib.util.spec_from_file_location("_stepT6e_18f", str(path))
        m18f = importlib.util.module_from_spec(spec)
        sys.modules["_stepT6e_18f"] = m18f
        saved = list(sys.path)
        try:
            spec.loader.exec_module(m18f)
        finally:
            sys.path[:] = saved
        for args in ((0.65, 30, 100), (0.65, 486, 1500), (0.5, 7, 9), (0.8, 2, 2)):
            self.assertAlmostEqual(hm_se(*args), m18f.hanley_mcneil_se(*args), places=12)
        # 18f's MDE (alpha 0.05, no Holm) times the ratio of the z sums is ours
        ratio = Z_SUM / m18f.Z_SUM
        for n in ((1406, 264, 2898), (50, 60, 300)):
            self.assertAlmostEqual(mde(*n), m18f.mde(*n) * ratio, places=9)

    def test_search_cap_and_undefined(self):
        self.assertTrue(reaches(0.10))                                  # at most the target
        self.assertFalse(reaches(0.1000001))
        self.assertFalse(reaches(float("nan")))
        self.assertEqual(start_of(489), 500)
        self.assertEqual(start_of(500), 500)
        self.assertEqual(start_of(501), 600)
        self.assertIsNone(first_n(0.7, 0.0, 0.5, 500))                 # no locked_in at all
        self.assertTrue(math.isnan(mde(1.9, 100, 100)))
        n = first_n(0.739, 0.180, 0.512, 500)
        self.assertEqual(n, 1900)
        self.assertGreater(mde_at(n - STEP, 0.739, 0.180, 0.512), TARGET)
        self.assertLessEqual(mde_at(n, 0.739, 0.180, 0.512), TARGET)
        # a rate that needs more than the cap: found by the search, beyond 2,500
        n2 = first_n(0.5, 0.08, 0.3, 500)
        self.assertGreater(n2, CAP)


class TestCompute(unittest.TestCase):

    def test_compute_by_hand(self):
        """compute() on inputs built by hand: the binding arm, the recommendation, H1,
        a cell and a fractional feasibility count."""
        batch = ([{"qid": f"p{i}", "domain": "physics", "answer_type": "term", "source": {"kind": "grounded"}}
                  for i in range(300)]
                 + [{"qid": f"c{i}", "domain": "chemistry", "answer_type": "number", "source": {"kind": "computed"}}
                    for i in range(189)])
        frame = [it["qid"] for it in batch]
        modes = ("locked_in",) * 4 + ("inconsistent",) * 5 + ("interleaving",) + ("echo",)   # per 11 wrong

        def arm_rows(every: int) -> Dict[str, dict]:
            wrong = [q for i, q in enumerate(frame) if i % every]
            return {q: {"qid": q, "mode": modes[j % len(modes)], "empty": False} for j, q in enumerate(wrong)}
        measures = {"llada": arm_rows(4), "dream": arm_rows(3)}
        arms = {}
        for arm in ARMS:
            m = measures[arm]
            cnt = Counter(r["mode"] for r in m.values())
            rule = {x: cnt[mm] / len(m) for x, mm in (("L", "locked_in"), ("I", "interleaving"),
                                                     ("C", "inconsistent"))}
            arms[arm] = Arm(frame=len(frame), wrong=len(m), empty=0, modes=cnt, transfer=True, hand=dict(rule),
                            e=len(m) / len(frame), rule=rule)
        inp = Inputs(batch, frame, measures, arms, OrderedDict())
        res = compute(inp)
        stars = {arm: first_n(arms[arm].e, arms[arm].rule["L"], arms[arm].rule["C"], 500) for arm in ARMS}
        self.assertEqual({arm: res["arms"][arm]["n_star"] for arm in ARMS}, stars)
        self.assertEqual(res["n_star"], max(stars.values()))
        self.assertEqual(res["binding_arm"], max(ARMS, key=lambda a: stars[a]))
        self.assertEqual(res["recommendation"], min(max(stars.values()), CAP))
        self.assertEqual(res["capped"], max(stars.values()) > CAP)
        rec = res["recommendation"]
        a = arms["llada"]
        self.assertAlmostEqual(res["mde_h1_at_recommendation"]["llada"],
                               mde(rec * a.e * a.rule["I"], rec * a.e * a.rule["L"], rec * (1 - a.e)))
        cell = res["cells"]["domain:chemistry"]["dream"]
        chem = [it["qid"] for it in batch if it["domain"] == "chemistry"]
        wrong = [q for q in chem if q in measures["dream"]]
        self.assertAlmostEqual(cell["e"], len(wrong) / len(chem))
        f = res["feasibility"]["strata"]["chemistry/computed"]
        self.assertEqual(f["needed"], round_half_up(rec * 189 / 489))
        self.assertEqual((round_half_up(2.5), round_half_up(2.4999), round_half_up(3.5)), (3, 2, 4))
        self.assertEqual(start_of(len(batch)), 500)
        # rates that need more than the cap: the recommendation is the cap, N* is still reported
        for arm in ARMS:
            arms[arm].rule = {"L": 0.04, "I": 0.01, "C": 0.30}
        res = compute(Inputs(batch, frame, measures, arms, OrderedDict()))
        self.assertGreater(res["n_star"], CAP)
        self.assertEqual(res["recommendation"], CAP)
        self.assertTrue(res["capped"])
        for arm in ARMS:
            self.assertGreater(res["mde_at_recommendation"][arm], TARGET)

    def test_lock1_stops_the_run(self):
        flow = _Flow(self)
        bad = (("a wrong row", 0.739, 0.180, 0.512, 1800, 1300, 0.135, 0.095),)
        with mock.patch.object(sys.modules[__name__], "PLANNING", bad):
            self.assertEqual(flow.compute(), 2)
        self.assertIn("LOCK 1 failed", flow.report())
        self.assertFalse(flow.paths.out.exists())

    def test_flow_rule_shares(self):
        flow = _Flow(self)
        self.assertEqual(flow.compute(), 0, flow.report())
        res = flow.result()["result"]
        t6d = flow.t6d_results()
        frame = len(flow.tree.frame)
        for arm in ARMS:
            a = res["arms"][arm]
            ti = t6d["arms"][arm]["t6e_inputs"]
            self.assertAlmostEqual(a["e"], ti["e_matcher_wrong_share"], places=6)
            self.assertAlmostEqual(a["shares_used"]["L"], ti["s_L_rule_among_all_wrong"], places=6)
            self.assertAlmostEqual(a["shares_used"]["C"], ti["s_C_rule_among_all_wrong"], places=6)
            self.assertTrue(a["transfer"])
            # by hand, from the scenarios
            wrong = [q for q in flow.tree.frame if flow.tree.scenario[(arm, q)] != "correct"]
            self.assertEqual(a["wrong"], len(wrong))
            self.assertAlmostEqual(a["e"], round(len(wrong) / frame, 6))
            want = first_n(len(wrong) / frame, a["shares_used"]["L"], a["shares_used"]["C"], start_of(24))
            self.assertEqual(a["n_star"], want)
        rec = res["recommendation"]
        self.assertTrue(rec <= CAP)
        self.assertEqual(rec, res["n_star"])                            # not capped here
        self.assertFalse(res["capped"])
        self.assertEqual(res["batch_items"], 24)
        # a rerun writes nothing new; A6
        data = flow.paths.out.read_bytes()
        self.assertEqual(flow.compute(), 0)
        self.assertEqual(flow.paths.out.read_bytes(), data)
        self.assertIn("(unchanged)", flow.report())
        for secret in ("SECRETQ", "SECRETA", "SECRETN", "Zorbium", "Quuxome", "TITLE-"):
            self.assertNotIn(secret, flow.report())
        self.assertIn("RECOMMENDATION (Claude)", flow.report())
        self.assertIn("DECISION: Ankur's (D6)", flow.report())

    def test_flow_transfer_failed_uses_hand_shares(self):
        def all_l_as_c(key):
            return {("A", int(it["n"])): "C" for it in key["items"] if it["sheet"] == "A" and it["stratum"] == "L"}
        flow = _Flow(self, all_l_as_c)
        t6d = flow.t6d_results()
        self.assertFalse(t6d["transfer"]["llada"])
        self.assertTrue(t6d["transfer"]["dream"])
        self.assertEqual(flow.compute(), 0, flow.report())
        res = flow.result()["result"]
        ll = res["arms"]["llada"]
        ti = t6d["arms"]["llada"]["t6e_inputs"]
        self.assertFalse(ll["transfer"])
        self.assertAlmostEqual(ll["shares_used"]["L"], ti["s_L_hand_among_all_wrong"], places=6)
        self.assertAlmostEqual(ll["shares_used"]["C"], ti["s_C_hand_among_all_wrong"], places=6)
        self.assertEqual(ll["shares_used"]["L"], 0.0)                    # no hand L at all on sheet A
        self.assertIsNone(ll["n_star"])
        self.assertTrue(res["capped"])
        self.assertEqual(res["recommendation"], CAP)
        self.assertIn("the cap", flow.report())
        self.assertIn("T6d's hand shares", flow.report())

    def test_cells_and_feasibility_by_hand(self):
        flow = _Flow(self)
        self.assertEqual(flow.compute(), 0, flow.report())
        res = flow.result()["result"]
        rec = res["recommendation"]
        items = flow.tree.items
        # the physics domain cell, LLaDA, from the scenarios
        phys = [it["qid"] for it in items if it["domain"] == "physics"]
        fr = [q for q in phys if q in flow.tree.frame]
        wrong = [q for q in fr if flow.tree.scenario[("llada", q)] != "correct"]
        m = {r["qid"]: r for r in read_jsonl(flow.paths.t6d_measures.read_bytes())[1:] if r["arm"] == "llada"}
        n_l = sum(1 for q in wrong if m[q]["mode"] == "locked_in")
        cell = res["cells"]["domain:physics"]
        self.assertEqual(cell["llada"]["frame_items"], len(fr))
        self.assertAlmostEqual(cell["llada"]["e"], round(len(wrong) / len(fr), 6))
        self.assertAlmostEqual(cell["llada"]["s_L"], round(n_l / len(wrong), 6))
        self.assertAlmostEqual(cell["batch_share"], round(len(phys) / len(items), 6))
        # feasibility: needed = round half up of rec x stratum / batch
        f = res["feasibility"]["strata"]
        n_pg = sum(1 for it in items if it["domain"] == "physics" and it["source"]["kind"] == "grounded")
        self.assertEqual(f["physics/grounded"]["needed"], round_half_up(rec * n_pg / len(items)))
        self.assertEqual(f["physics/grounded"]["limit"], FRAMES["physics"])
        n_tpl = sum(1 for t in tt.REGISTRY.values() if t.domain == "physics")
        self.assertEqual(f["physics/computed"]["limit"], n_tpl * 3)          # "one to three items each"
        self.assertIsNone(f["programming/executed"]["limit"])
        new = res["feasibility"]["new_items"]
        self.assertEqual(res["feasibility"]["t7_verification_sample"],
                         max(25 * len(f), math.ceil(0.10 * new), 300))

    def test_inconsistent_inputs_stop(self):
        flow = _Flow(self)
        p = flow.paths

        def expect(fragment: str):
            self.assertEqual(flow.compute(), 2)
            self.assertIn(fragment, flow.report())
            self.assertFalse(p.out.exists())
        # T6c not certified
        raw = p.t6c_results.read_bytes()
        res = json.loads(raw)
        res["certified"] = False
        write_atomic(p.t6c_results, json_bytes(res))
        expect("T6e waits")
        write_atomic(p.t6c_results, raw)
        # another T6c results file than the one T6d ran on
        p.t6c_results.write_bytes(raw + b"\n")
        expect("T6d ran on another t6c_results.json")
        write_atomic(p.t6c_results, raw)
        # T6d's error rate differs from the measures file's
        rb0 = p.t6d_results.read_bytes()
        r0 = json.loads(rb0)
        r0["arms"]["llada"]["t6e_inputs"]["e_matcher_wrong_share"] = 0.5
        write_atomic(p.t6d_results, json_bytes(r0))
        expect("T6d's e is 0.5")
        write_atomic(p.t6d_results, rb0)
        # a measures file that is not the key's
        mb = p.t6d_measures.read_bytes()
        p.t6d_measures.write_bytes(mb + b"\n")
        expect("is not the file T6d's key and results were built with")
        p.t6d_measures.write_bytes(mb)
        # the results were not computed from the sealed sheets
        rb = p.t6d_results.read_bytes()
        r = json.loads(rb)
        r["seal"]["files"]["A"] = "0" * 64
        write_atomic(p.t6d_results, json_bytes(r))
        expect("not computed from the sealed")
        write_atomic(p.t6d_results, rb)
        # T6d's rule share disagrees with the measures file
        r = json.loads(rb)
        r["arms"]["dream"]["t6e_inputs"]["s_C_rule_among_all_wrong"] += 0.01
        write_atomic(p.t6d_results, json_bytes(r))
        expect("the rule's share C recomputed")
        write_atomic(p.t6d_results, rb)
        # not sealed
        sb = p.t6d_seals.read_bytes()
        p.t6d_seals.write_bytes(b"")
        expect("no single T6d seal")
        p.t6d_seals.write_bytes(sb)
        # the T5c manifest
        man = p.t5c_manifest.read_bytes()
        p.t5c_manifest.write_bytes(b"0" * 64 + b"  x\n")
        expect("does not match its manifest")
        p.t5c_manifest.write_bytes(man)
        # all restored: it runs; then a changed input stops the rerun and keeps the file
        self.assertEqual(flow.compute(), 0, flow.report())
        kept = p.out.read_bytes()
        r = json.loads(rb)
        r["transfer"]["dream"] = False
        r["key_sha256"] = file_sha(p.t6d_key)
        write_atomic(p.t6d_results, json_bytes(r))
        self.assertEqual(flow.compute(), 2)
        self.assertIn("exists with other content", flow.report())
        self.assertEqual(p.out.read_bytes(), kept)


def run_tests() -> int:
    QUIET[0] = True
    stream = io.StringIO()
    suite = unittest.TestSuite()
    for case in (TestFormula, TestCompute):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    QUIET[0] = False
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Step T6e: the size of techqa v1.0 (D6, D37).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--compute", action="store_true", help="after T6d's --compare: N* and the table")
    args = ap.parse_args()
    if args.test:
        return run_tests()
    return run_compute()


if __name__ == "__main__":
    sys.exit(main())
