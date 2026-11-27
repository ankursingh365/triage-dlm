"""
TRIAGE - Step 27b: the evidence-only detector, evaluated (CRADLE, Phase G; touches Phase T).

Design: claude/step27-design.md (approved by Ankur 2026-11-26, 27.D1-D3 = (A)), section 3 (the
registered analysis, claude/step24a-preregistration.md) and section 4 (S-hyp, amendment A1:
added after the label-free distributions, before any AUROC; not pre-registered).

    python scripts\\step27b_evidence_eval.py --test
    modal run --detach modal_app.py::run_cpu --script step27b_evidence_eval.py
    modal volume get --force triage-outputs step27b_evidence_eval.txt .

THE FIRST AUROC OF ANY EVIDENCE SCORE. Step 23's pair engine, imported through T14 (pinned):
ties 1/2, pairs within dataset x 22c fold (fact QA) or domain x T12 fold (techqa), 1,000
class-stratified bootstrap resamples, seed config.SEED, one resample shared by every detector.

REGISTERED (section 3), reported first:
  counts and MDEs; H6e = AUROC_L(E) - AUROC_L(bar), 4 cells, one Holm family; E per mode, per
  dataset / domain, beside the five trajectory detectors; the gold-evidence bound on the covered
  answers; S-idx, S-dup, S-k, S-nli, S-score, S4, S6, S7; techqa's hand-label row (descriptive);
  CommonsenseQA and techqa computed / executed, descriptive (27.D2).
S-HYP (section 4), reported second, in its own section and rows (analysis = "S-hyp"): no family,
  no robustness rule, no wording rule.

LOCKs
  1 inputs      T14's readers (T12, T11, T10, v1.0, T11-3; step 23's frozen inputs);
                steps 25, 26, 27a's records on their pins and their tables = the records
  2 joins       every scored answer has its evidence row, one to one; the counts = the frames
  3 regression  step 23's table and H1-H3 recomputed exactly (T14's fact_recompute); T14's
                techqa primary AUROCs recomputed = this step's on the same rows; the bars =
                24a section 12's choice rule; T14's LOCK 4
  4 tables      written once; no question, answer, passage or qid in the report

A6: AUROCs, counts and digests only.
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
import unittest
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

T14 = ("stepT14_per_mode.py", "e5d6026108efa2a75773a2390b1cc3f1f925e4664887c83b86d0564ebca4ffc7")


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; step 27b imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"Step 27b must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    saved = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod


t14 = load_pinned("stepT14_for_27b", HERE / T14[0], T14[1])
s23, s23h, t12b = t14.s23, t14.s23h, t14.t12b
from src import config  # noqa: E402
from src import evaluate as sev  # noqa: E402

STEP = "27b"
DESIGN = "claude/step27-design.md (approved 2026-11-26, 27.D1-D3 = (A)); 24a; amendment A1 (S-hyp)"
FORMAT = "triage-step27b/1"
SHYP_LABEL = "S-hyp (added after label-free distributions, before any AUROC; not pre-registered)"
ARMS = ("llada", "dream")
ARM = {"llada": "LLaDA", "dream": "Dream"}
TRAJ = tuple(s23.DETECTORS)                      # P, C, TRE, TraceDet, DynHD
SETS = tuple(s23.SETS)                           # all wrong, then the five modes
S_L = s23.S_L
K = s23.K_FOLDS
BARS = {("fact", "llada"): "DynHD", ("fact", "dream"): "DynHD",       # 24a section 5
        ("techqa", "llada"): "TraceDet", ("techqa", "dream"): "TRE"}    # 24a section 12 (T14)
FACT_BAR_L = {"llada": 0.669, "dream": 0.721}    # step 23, to 3 decimals (24a section 5)
REG = OrderedDict([("E", "E"), ("E (S-score)", "E_contra"), ("E (S-k1)", "E_k1"), ("E (S-k10)", "E_k10"),
                   ("E (S-dup)", "E_nodedup"), ("E (S-idx)", "E_sidx"), ("E (S-nli)", "E_snli")])
HYP = OrderedDict([("E (S-hyp)", "E_hyp")])
GOLD = OrderedDict([("E_gold", "E_gold"), ("E_gold (S-hyp)", "E_gold_hyp")])
SENS_DET = ("E (S-idx)", "E (S-dup)", "E (S-k1)", "E (S-k10)", "E (S-nli)", "E (S-score)")
ROBUST_WITH_INTERVAL = ("E (S-idx)", "E (S-dup)", "S4", "S6", "S7")     # 24a section 7
SIGN_ONLY = ("E (S-k1)", "E (S-k10)", "E (S-nli)", "E (S-score)")
ALPHA = 0.05
SIZE = 0.05                                      # 24a section 5: ">= 5 points"
MDE_AUC, MDE_POWER, MDE_FAMILY = 0.65, 0.80, 4
RECORDS = OrderedDict([   # (record, its pin, the tables it names)
    ("step25_evidence.json", ("00f12c5283ced61d2a02f4fceeb64890c2769b3b87e654452f33298268c8a8c9",
                              ("step25_evidence.parquet",))),
    ("step26_gold_evidence.json", ("a6a2c0607da3817bbaa6f556344eed8cfe12aa31315288078d3bf2fcbd50f5fe",
                                   ("step26_gold_evidence.parquet",))),
    ("step27a_shyp.json", ("ded62c7032c43beda640d69f50c9ef39b24594e617fbb6f07321f9526cc40a04",
                           ("step27a_shyp.parquet",)))])
REPORT = "step27b_evidence_eval.txt"
OUT_JSON, OUT_CSV = "step27b_evidence_eval.json", "step27b_evidence_eval.csv"
GET_CMD = f"modal volume get --force triage-outputs {REPORT} ."
CSV_FIELDS = ("analysis", "cell", "arm", "rows", "detector", "quantity", "set", "group", "estimate",
              "ci_lo", "ci_hi", "p", "p_holm", "reading", "n_pos", "n_neg")
QID_RE = re.compile(r"\b(phy|chem|bio|eng|cs|prog|math)_\d{5}\b")

_lines: List[str] = []
QUIET = [False]


class Stop(RuntimeError):
    pass


STOPS = (Stop, t14.Stop)


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


def section(title: str, char: str = "-") -> None:
    say("")
    say(char * 78)
    say(f"  {title}")
    say(char * 78)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pct(x: float) -> str:
    return "  n/a" if not (isinstance(x, float) and math.isfinite(x)) else f"{100 * x:5.1f}"


def dpct(x: float) -> str:
    return "   n/a" if not math.isfinite(x) else f"{100 * x:+6.1f}"


def iv(lo: float, hi: float, signed: bool = False) -> str:
    f = dpct if signed else pct
    return f"[{f(lo).strip()}, {f(hi).strip()}]"


def mde(n_pos: int, n_neg: int, family: int = MDE_FAMILY) -> float:
    """24a section 5's conservative MDE: two independent AUROCs at 0.65 (Hanley-McNeil),
    80% power, two-sided at the strictest Holm step alpha / family."""
    if min(n_pos, n_neg) < 1:
        return float("nan")
    se = sev.hanley_mcneil_se(MDE_AUC, n_pos, n_neg)
    z = NormalDist().inv_cdf(1 - ALPHA / family / 2) + NormalDist().inv_cdf(MDE_POWER)
    return z * math.sqrt(2.0) * se


def h6e_reading(delta: float, p_holm: float) -> str:
    if math.isfinite(delta) and delta > 0 and math.isfinite(p_holm) and p_holm < ALPHA:
        return "supported, >= 5 pts" if delta >= SIZE else "supported, < 5 pts"
    return "not supported"


# ===========================================================================
# Inputs
# ===========================================================================
@dataclass
class Setup:
    t14: object = field(default_factory=lambda: t14.Design())
    records: Dict[str, tuple] = field(default_factory=lambda: OrderedDict(RECORDS))
    fact_bar_l: Dict[str, float] = field(default_factory=lambda: dict(FACT_BAR_L))
    bars: Dict[tuple, str] = field(default_factory=lambda: dict(BARS))
    n_boot: int = sev.N_BOOT
    seed: int = config.SEED


def read_evidence(tables: Path, setup: Setup) -> Tuple[Dict[tuple, dict], "OrderedDict"]:
    """Steps 25, 26 and 27a's tables, each through its record on its pin."""
    import pyarrow.parquet as pq
    shas: "OrderedDict" = OrderedDict()
    cols: Dict[str, dict] = {}
    for rec_name, (pin, names) in setup.records.items():
        p = tables / rec_name
        if not p.exists():
            raise Stop(f"{rec_name} is missing in outputs/tables")
        raw = p.read_bytes()
        if sha256_bytes(raw) != pin:
            raise Stop(f"{rec_name} is not its step's record (its pin)")
        rec = json.loads(raw.decode("utf-8"))
        shas[rec_name] = pin
        for n in names:
            got = t14.file_sha(tables / n) if (tables / n).exists() else None
            if got is None or got != rec["files"][n]:
                raise Stop(f"{n} differs from {rec_name}")
            shas[n] = got
            cols[n] = pq.read_table(str(tables / n)).to_pydict()
    ev25 = cols["step25_evidence.parquet"]
    n = len(ev25["row"])
    out: Dict[tuple, dict] = {}
    for i in range(n):
        key = (ev25["set"][i], ev25["arm"][i], ev25["dataset"][i], ev25["qid"][i])
        if key in out or ev25["row"][i] != i:
            raise Stop("step 25's table holds an answer twice, or out of order")
        out[key] = {c: float(ev25[c][i]) for c in REG.values()}
        out[key]["E_gold"] = out[key]["E_gold_hyp"] = float("nan")
    hy = cols["step27a_shyp.parquet"]
    if len(hy["row"]) != n:
        raise Stop("27a's table does not hold one row per answer")
    for i in range(n):
        key = (hy["set"][i], hy["arm"][i], hy["dataset"][i], hy["qid"][i])
        if key not in out or hy["row"][i] != i or hy["analysis"][i] != "S-hyp":
            raise Stop("27a's table is not step 25's answers, in order")
        out[key]["E_hyp"] = float(hy["E_hyp"][i])
        out[key]["E_gold_hyp"] = float(hy["E_gold_hyp"][i])
    g = cols["step26_gold_evidence.parquet"]
    keys = list(out)
    for j in range(len(g["row"])):
        r = int(g["row"][j])
        key = (g["set"][j], g["arm"][j], g["dataset"][j], g["qid"][j])
        if keys[r] != key:
            raise Stop("step 26's table is not step 25's answers")
        out[key]["E_gold"] = float(g["E_gold"][j])
        if not math.isfinite(out[key]["E_gold_hyp"]):
            raise Stop("27a lacks E_gold_hyp for an answer step 26 covers")
    if sum(math.isfinite(v["E_gold_hyp"]) for v in out.values()) != len(g["row"]):
        raise Stop("27a's covered answers are not step 26's")
    return out, shas


# ===========================================================================
# The cells
# ===========================================================================
@dataclass
class Cell:
    name: str                    # "fact" | "techqa" | "csqa" | "techqa computed+executed"
    arm: str
    keys: List[tuple]            # (set, arm, dataset, qid)
    cls: np.ndarray
    base: np.ndarray             # pair stratum
    group: np.ndarray
    group_names: List[str]
    lenient: np.ndarray
    tercile: np.ndarray
    traj: np.ndarray             # (5, N) in TRAJ order
    ev: Dict[str, np.ndarray]    # evidence column -> (N,)
    bar: str


def evidence_arrays(keys: Sequence[tuple], evid: Dict[tuple, dict]) -> Dict[str, np.ndarray]:
    miss = [k for k in keys if k not in evid]
    if miss:
        raise Stop(f"{len(miss)} scored answers have no evidence row")
    cols = list(REG.values()) + list(HYP.values()) + list(GOLD.values())
    return {c: np.asarray([evid[k][c] for k in keys], dtype=float) for c in cols}


def fact_cells(setup: Setup, evid: Dict[tuple, dict]) -> Tuple[Dict[str, Cell], Dict[str, Cell], List[str]]:
    ctx = setup.t14.fact_ctx() if setup.t14.fact_ctx else t14.default_fact_ctx()
    with contextlib.redirect_stdout(io.StringIO()):
        ok, rows, joined, lines = s23h.load_rows(ctx, s23)
    if not ok:
        raise Stop("step 23's rows: " + "; ".join(lines))
    prim, csqa = {}, {}
    for arm in ARMS:
        b = s23.build_arm(arm, rows, joined)
        keys = [("fact",) + k for k in b["keys"]]
        prim[arm] = Cell("fact", arm, keys, b["cls"], b["ds"] * K + b["fold"], b["ds"], list(s23.PRIMARY),
                         b["lenient"], b["tercile"], b["scores"], evidence_arrays(keys, evid),
                         setup.bars[("fact", arm)])
        ck = [k for k in rows if k[0] == arm and k[1] == "commonsenseqa"]
        keys_c = [("fact",) + k for k in ck]
        fold = np.asarray([int(joined[k]["fold"]) for k in ck], dtype=np.int64)
        csqa[arm] = Cell("csqa", arm, keys_c, np.asarray([rows[k]["cls"] for k in ck], dtype=np.int64),
                         fold, np.zeros(len(ck), dtype=np.int64), ["commonsenseqa"],
                         np.asarray([rows[k]["lenient"] for k in ck], dtype=bool), np.zeros(len(ck), dtype=np.int64),
                         np.vstack([[joined[k][d] for k in ck] for d in TRAJ]), evidence_arrays(keys_c, evid),
                         setup.bars[("fact", arm)])
    n_all = sum(len(c.keys) for c in prim.values()) + sum(len(c.keys) for c in csqa.values())
    return prim, csqa, [f"step 23's rows through 23h's loader: {n_all:,} fact-QA answers, every one joined "
                        f"to its evidence row"]


def techqa_cells(setup: Setup, evid: Dict[tuple, dict], paths) -> Tuple[dict, dict, dict, dict, List[str]]:
    inp, lines1 = t14.read_inputs(paths, setup.t14)
    arms, lines = {}, []
    for arm in ARMS:
        arms[arm], ln = t14.join_arm(inp, arm, setup.t14)
        lines += ln
    labels, ln = t14.check_labels(inp, arms, setup.t14)
    lines += ln
    grounded, other = {}, {}
    gk, ck_ = t14.KINDS.index("grounded"), [t14.KINDS.index(k) for k in ("computed", "executed")]
    for arm in ARMS:
        a = arms[arm]
        keys_all = [("techqa", arm, ds, q) for ds, q in a.keys]
        ev_all = evidence_arrays(keys_all, evid)
        for name, m, store in (("techqa", a.kind == gk, grounded),
                               ("techqa computed+executed", np.isin(a.kind, ck_), other)):
            idx = np.flatnonzero(m)
            store[arm] = Cell(name, arm, [keys_all[i] for i in idx], a.cls[idx], (a.domain * K + a.fold)[idx],
                              a.domain[idx], list(t14.DATASETS), a.lenient[idx], a.tercile[idx],
                              a.scores[:len(TRAJ), idx], {c: v[idx] for c, v in ev_all.items()},
                              setup.bars[("techqa", arm)])
    return grounded, other, arms, labels, lines1 + lines


# ===========================================================================
# The engines
# ===========================================================================
def det_matrix(cell: Cell, names: Sequence[str]) -> np.ndarray:
    rows = []
    for d in names:
        if d in TRAJ:
            rows.append(cell.traj[TRAJ.index(d)])
        else:
            rows.append(cell.ev[{**REG, **HYP, **GOLD}[d]])
    return np.vstack(rows)


def engine(cell: Cell, names: Sequence[str], mask: Optional[np.ndarray] = None, variant: str = "primary"):
    n = len(cell.keys)
    m = np.ones(n, dtype=bool) if mask is None else mask
    if variant == "S4":
        m = m & ~((cell.cls > 0) & cell.lenient)
    strata = {"primary": cell.base, "S4": cell.base, "S6": cell.base * 3 + cell.tercile, "S7": cell.group}[variant]
    scores = det_matrix(cell, names)
    if not np.isfinite(scores[:, m]).all():
        raise Stop(f"{cell.arm} {cell.name}: a score is missing")
    ranks = np.vstack([s23.dense_ranks(s) for s in scores])
    idx = np.flatnonzero(m)
    return s23.PairEngine(ranks, idx, cell.cls[idx], strata[idx], cell.group[idx], len(s23.CLASS))


def run_engine(eng, setup: Setup) -> dict:
    return t14.evaluate(eng, setup.n_boot, setup.seed)


def auc(res: dict, k: int, s: int) -> dict:
    point, reps = res["pooled"]
    lo, hi, und = s23h.interval(reps[:, k, s])
    return {"est": float(point[k, s]), "lo": lo, "hi": hi, "undefined": und}


def delta(res: dict, k1: int, k2: int, s: int = S_L) -> dict:
    point, reps = res["pooled"]
    r = reps[:, k1, s] - reps[:, k2, s]
    lo, hi, und = s23h.interval(r)
    ok = np.isfinite(r)
    sd = float(np.std(r[ok], ddof=1)) if ok.sum() > 1 else float("nan")
    est = float(point[k1, s] - point[k2, s])
    return {"est": est, "lo": lo, "hi": hi, "sd": sd, "p": s23.two_sided_p(est, sd), "undefined": und}


def counts(res: dict) -> Tuple[List[int], int]:
    npos, nneg = res["engine"].set_counts()
    return [int(npos[s].sum()) for s in range(len(SETS))], int(nneg.sum())


# ===========================================================================
# The analysis
# ===========================================================================
PRIMARY_NAMES = ("bar", "E") + tuple(d for d in REG if d != "E") + TRAJ


def names_for(cell: Cell, extra: Sequence[str] = ()) -> List[str]:
    return [cell.bar] + list(REG) + [d for d in TRAJ if d != cell.bar] + list(extra)


def analyse_cell(cell: Cell, setup: Setup) -> "OrderedDict":
    names = names_for(cell, list(HYP))
    kb, kE = 0, names.index("E")
    out: "OrderedDict" = OrderedDict([("names", names)])
    res = run_engine(engine(cell, names), setup)
    out["res"] = res
    pos, neg = counts(res)
    out["n"] = OrderedDict([("sets", dict(zip(SETS, pos))), ("correct", neg)])
    out["mde"] = mde(pos[S_L], neg)
    out["auroc"] = OrderedDict((d, OrderedDict((s, auc(res, k, j)) for j, s in enumerate(SETS)))
                               for k, d in enumerate(names))
    gp, gr = res["groups"]
    out["groups"] = OrderedDict()
    for gi, gname in enumerate(cell.group_names):
        if np.isfinite(gp[kE, S_L, gi]) or np.isfinite(gp[kE, 0, gi]):
            out["groups"][gname] = OrderedDict(
                (d, OrderedDict([("all wrong", float(gp[k, 0, gi])), ("locked_in", float(gp[k, S_L, gi]))]))
                for k, d in enumerate(names) if d in (cell.bar, "E", "E (S-hyp)"))
    out["h6e"] = delta(res, kE, kb)
    out["sens"] = OrderedDict((d, delta(res, names.index(d), kb)) for d in SENS_DET)
    out["shyp"] = delta(res, names.index("E (S-hyp)"), kb)
    out["shyp_vs_E"] = delta(res, names.index("E (S-hyp)"), kE)
    for v in ("S4", "S6", "S7"):
        rv = run_engine(engine(cell, [cell.bar, "E"], variant=v), setup)
        out["sens"][v] = delta(rv, 1, 0)
        out["sens"][v]["bar_L"] = float(rv["pooled"][0][0, S_L])
    cov = np.isfinite(cell.ev["E_gold"])
    if cov.any():
        gnames = [cell.bar, "E", "E_gold", "E (S-hyp)", "E_gold (S-hyp)"]
        rg = run_engine(engine(cell, gnames, mask=cov), setup)
        pg, ng = counts(rg)
        out["gold"] = OrderedDict([("n", OrderedDict([("locked_in", pg[S_L]), ("all wrong", pg[0]), ("correct", ng)]))]
                                  + [(d, OrderedDict([("all wrong", auc(rg, k, 0)), ("locked_in", auc(rg, k, S_L))]))
                                     for k, d in enumerate(gnames)])
    return out


def hand_row(a, rows: List[dict], cell: Cell, setup: Setup) -> "OrderedDict":
    """techqa's hand-label row (descriptive, 27.D3): T11-3 + T6d's labels of grounded answers, the
    grounded correct answers as negatives, 23h's DesignAUROC (T14's S8t engine)."""
    gk = t14.KINDS.index("grounded")
    names = [cell.bar, "E", "E (S-hyp)"]
    full = []
    for d in names:
        if d in TRAJ:
            full.append(a.scores[TRAJ.index(d)])
        else:
            col = {**REG, **HYP}[d]
            full.append(np.asarray([cell_lookup(cell, a, i, col) for i in range(len(a.keys))], dtype=float))
    full = np.vstack(full)
    ranks = np.vstack([s23.dense_ranks(np.where(np.isfinite(s), s, -1e300)) for s in full])
    cls = np.where(a.kind == gk, a.cls, -1)
    a2 = replace(a, ranks=ranks, cls=cls)
    mine = [r for r in rows if a.kind[a.index[(r["dataset"], r["qid"])]] == gk]
    if not mine:
        return OrderedDict([("n", 0)])
    eng = t14.s8t_engine(a2, mine)
    (num0, den0), (nums, dens) = eng.run(seed=setup.seed, n_boot=setup.n_boot)
    point, reps = s23h.design_pooled(num0, den0), s23h.design_pooled(nums, dens)
    out = OrderedDict([("n", OrderedDict((lab, sum(1 for r in mine if r["label"] == lab)) for lab in "LICX"))])
    for k, d in enumerate(names):
        lo, hi, _u = s23h.interval(reps[:, k, 1])
        out[d] = OrderedDict([("L", float(point[k, 1])), ("ci95", [lo, hi])])
    for k, d in ((1, "E"), (2, "E (S-hyp)")):
        est = float(point[k, 1] - point[0, 1])
        lo, hi, _u = s23h.interval(reps[:, k, 1] - reps[:, 0, 1])
        out[f"delta {d}"] = OrderedDict([("estimate", est), ("ci95", [lo, hi]),
                                         ("reading", s23h.dcl_reading(est, lo))])
    return out


def cell_lookup(cell: Cell, a, i: int, col: str) -> float:
    key = ("techqa", a.arm) + tuple(a.keys[i])
    j = cell._index.get(key) if hasattr(cell, "_index") else None
    return float(cell.ev[col][j]) if j is not None else float("nan")


def robustness(c: "OrderedDict") -> str:
    flips = [v for v in ROBUST_WITH_INTERVAL if not (c["sens"][v]["est"] > 0 and c["sens"][v]["lo"] > 0)]
    flips += [v for v in SIGN_ONLY if not c["sens"][v]["est"] > 0]
    return "robust" if not flips else "not robust (" + ", ".join(flips) + ")"


# ===========================================================================
# LOCK 3 - regression
# ===========================================================================
def regression(setup: Setup, fact_cells_: Dict[str, Cell], arms: dict, techqa_grounded: Dict[str, Cell]) -> List[str]:
    with contextlib.redirect_stdout(io.StringIO()):
        fact, lines = t14.fact_recompute(setup.t14)
    for arm in ARMS:
        c = fact_cells_[arm]
        res = run_engine(engine(c, list(TRAJ)), setup)
        for k, d in enumerate(TRAJ):
            if not s23h._exact(float(res["pooled"][0][k, S_L]), fact[arm][d]["L"]):
                raise Stop(f"{arm}: this step's engine does not give step 23's certified AUROC_L of {d}")
        if round(fact[arm][c.bar]["L"], 3) != setup.fact_bar_l[arm]:
            raise Stop(f"{arm}: step 23's AUROC_L of {c.bar} is not 24a's {setup.fact_bar_l[arm]}")
    lines.append("this step's engine on step 23's rows = step 23's certified AUROC_L, all 5 detectors, both "
                 "models; the bar's = 24a's " + " / ".join(f"{100 * setup.fact_bar_l[a]:.1f}" for a in ARMS))
    for arm in ARMS:
        a = arms[arm]
        t = t14.evaluate(t14.arm_engines(a)["primary"], setup.n_boot, setup.seed)
        want = {d: float(t["pooled"][0][t14.ALL_DET.index(d), S_L]) for d in TRAJ}
        full = Cell("techqa all", arm, [("techqa", arm) + tuple(k) for k in a.keys], a.cls, a.domain * K + a.fold,
                    a.domain, list(t14.DATASETS), a.lenient, a.tercile, a.scores[:len(TRAJ)], {}, "")
        mine = run_engine(engine(full, list(TRAJ)), setup)
        for k, d in enumerate(TRAJ):
            if not s23h._exact(float(mine["pooled"][0][k, S_L]), want[d]):
                raise Stop(f"{arm}: this step's engine does not give T14's AUROC_L of {d}")
        best = max(TRAJ, key=lambda d: want[d])
        if best != setup.bars[("techqa", arm)]:
            raise Stop(f"{arm}: T14's best AUROC_L is {best}, not 24a's bar {setup.bars[('techqa', arm)]}")
    lines.append("T14's techqa AUROC_L recomputed = this step's engine, all 5 detectors; the bars = 24a's "
                 "rule (LLaDA TraceDet, Dream TRE)")
    return lines


# ===========================================================================
# The report
# ===========================================================================
def report_registered(doc: dict) -> None:
    section("REGISTERED ANALYSIS (24a) - counts and MDEs before any AUROC", "=")
    say(f"    {'cell':<26}{'locked_in':>10}{'correct':>9}{'MDE':>8}   (24a: Hanley-McNeil, 0.65, 80%, alpha/4)")
    for (cn, arm), c in doc["cells"].items():
        say(f"    {cn + ', ' + ARM[arm]:<26}{c['n']['sets']['locked_in']:>10,}{c['n']['correct']:>9,}"
            f"{100 * c['mde']:>7.1f}")
    section("H6e - evidence alone vs the bar on locked-in errors (secondary; Holm over 4 cells)")
    say(f"    {'cell':<26}{'bar':<10}{'bar L':>7}{'E L':>7}{'delta':>8}  {'95% CI':<16}{'p':>8}{'Holm':>8}  reading")
    for (cn, arm), c in doc["cells"].items():
        h = c["h6e"]
        say(f"    {cn + ', ' + ARM[arm]:<26}{c['bar']:<10}{pct(c['auroc'][c['bar']]['locked_in']['est']):>7}"
            f"{pct(c['auroc']['E']['locked_in']['est']):>7}{dpct(h['est']):>8}  {iv(h['lo'], h['hi'], True):<16}"
            f"{h['p']:>8.4f}{h['p_holm']:>8.4f}  {h['reading']}")
    for (cn, arm), c in doc["cells"].items():
        if c["h6e"]["reading"].startswith("supported"):
            say(f"    robustness, {cn} {ARM[arm]}: {c['robust']}")
    section("Descriptive: AUROC x 100 [95% CI] per set (E beside the bar and the other detectors)")
    for (cn, arm), c in doc["cells"].items():
        say(f"  {cn}, {ARM[arm]}  (n: " + ", ".join(f"{s} {n:,}" for s, n in c["n"]["sets"].items())
            + f", correct {c['n']['correct']:,})")
        say(f"    {'detector':<16}" + "".join(f"{s[:12]:>14}" for s in SETS))
        for d in [x for x in c["names"] if x != "E (S-hyp)"]:
            say(f"    {d:<16}" + "".join(f"{pct(c['auroc'][d][s]['est']):>14}" for s in SETS))
        say("    E's intervals:  " + "  ".join(f"{s[:6]} {iv(c['auroc']['E'][s]['lo'], c['auroc']['E'][s]['hi'])}"
                                             for s in SETS))
        for g, row in c["groups"].items():
            say(f"      {g:<22} all wrong: E {pct(row['E']['all wrong'])}, bar {pct(row[c['bar']]['all wrong'])}; "
                f"locked_in: E {pct(row['E']['locked_in'])}, bar {pct(row[c['bar']]['locked_in'])}")
    section("Gold-evidence bound (24a 4.3), descriptive, on the answers with gold evidence")
    for (cn, arm), c in doc["cells"].items():
        g = c.get("gold")
        if not g:
            continue
        say(f"  {cn}, {ARM[arm]}: locked_in {g['n']['locked_in']:,}, all wrong {g['n']['all wrong']:,}, "
            f"correct {g['n']['correct']:,}")
        for d in (c["bar"], "E", "E_gold"):
            say(f"    {d:<14} all wrong {pct(g[d]['all wrong']['est'])} {iv(g[d]['all wrong']['lo'], g[d]['all wrong']['hi'])}"
                f"   locked_in {pct(g[d]['locked_in']['est'])} {iv(g[d]['locked_in']['lo'], g[d]['locked_in']['hi'])}")
    section("Registered sensitivity rows: delta of AUROC_L vs the bar [95% CI]")
    for (cn, arm), c in doc["cells"].items():
        say(f"  {cn}, {ARM[arm]}: primary {dpct(c['h6e']['est']).strip()}")
        items = [f"{k} {dpct(v['est']).strip()} {iv(v['lo'], v['hi'], True)}" for k, v in c["sens"].items()]
        for j in range(0, len(items), 3):
            say("    " + "   ".join(items[j:j + 3]))
    section("techqa grounded - the hand-label row (descriptive, 27.D3); fact QA's is with step 28")
    for arm, h in doc["hand"].items():
        if not h.get("n"):
            continue
        say(f"  {ARM[arm]}: labels L {h['n']['L']}, I {h['n']['I']}, C {h['n']['C']}, X {h['n']['X']}")
        d = h["delta E"]
        say(f"    hand-L AUROC: E {pct(h['E']['L'])}, bar {pct(h[doc['cells'][('techqa', arm)]['bar']]['L'])}; "
            f"delta {dpct(d['estimate'])} {iv(*d['ci95'], True)}: {d['reading']}")
    section("Controls, descriptive (27.D2; step 30 gives the fixed reading)")
    for (cn, arm), c in doc["controls"].items():
        a = c["auroc"]
        say(f"  {cn}, {ARM[arm]}: all wrong {c['n']['sets']['all wrong']:,} / correct {c['n']['correct']:,}: "
            f"E {pct(a['E']['all wrong']['est'])} {iv(a['E']['all wrong']['lo'], a['E']['all wrong']['hi'])}, "
            f"bar {pct(a[c['bar']]['all wrong']['est'])}")


def report_shyp(doc: dict) -> None:
    section(f"S-HYP - {SHYP_LABEL}", "=")
    say("  Not part of the registered analysis: no Holm family, no robustness rule, no wording rule.")
    say("  Step 28 uses the registered E (24a), whatever these rows show.")
    say("")
    say(f"    {'cell':<26}{'E L':>7}{'E_hyp L':>9}{'E_hyp - bar':>13}  {'95% CI':<16}{'p (unadj.)':>11}"
        f"{'E_hyp - E':>11}")
    for (cn, arm), c in doc["cells"].items():
        h, v = c["shyp"], c["shyp_vs_E"]
        say(f"    {cn + ', ' + ARM[arm]:<26}{pct(c['auroc']['E']['locked_in']['est']):>7}"
            f"{pct(c['auroc']['E (S-hyp)']['locked_in']['est']):>9}{dpct(h['est']):>13}  {iv(h['lo'], h['hi'], True):<16}"
            f"{h['p']:>11.4f}{dpct(v['est']):>11}")
    say("")
    say("")
    say(f"    E_hyp per set   {'':<14}" + "".join(f"{s[:12]:>14}" for s in SETS))
    for (cn, arm), c in doc["cells"].items():
        say(f"    {cn + ', ' + ARM[arm]:<30}" + "".join(f"{pct(c['auroc']['E (S-hyp)'][s]['est']):>14}" for s in SETS))
    say("")
    say("    gold bound under S-hyp (gold-covered answers):")
    for (cn, arm), c in doc["cells"].items():
        g = c.get("gold")
        if g:
            say(f"      {cn + ', ' + ARM[arm]:<26} E_gold_hyp: all wrong {pct(g['E_gold (S-hyp)']['all wrong']['est'])}, "
                f"locked_in {pct(g['E_gold (S-hyp)']['locked_in']['est'])};  E_hyp: locked_in "
                f"{pct(g['E (S-hyp)']['locked_in']['est'])}")
    for arm, h in doc["hand"].items():
        if h.get("n"):
            d = h["delta E (S-hyp)"]
            say(f"    techqa hand-L, {ARM[arm]}: E_hyp - bar {dpct(d['estimate'])} {iv(*d['ci95'], True)}: {d['reading']}")


# ===========================================================================
# Outputs
# ===========================================================================
def csv_rows(doc: dict) -> List[dict]:
    out = []

    def add(analysis, cn, arm, rows, det, qty, s, g, est, lo=None, hi=None, p=None, ph=None, rd="", npos="", nneg=""):
        out.append(dict(analysis=analysis, cell=cn, arm=arm, rows=rows, detector=det, quantity=qty, set=s, group=g,
                        estimate=est, ci_lo=lo, ci_hi=hi, p=p, p_holm=ph, reading=rd, n_pos=npos, n_neg=nneg))
    for kind, cells in (("cells", doc["cells"]), ("controls", doc["controls"])):
        for (cn, arm), c in cells.items():
            for d, by in c["auroc"].items():
                an = "S-hyp" if d == "E (S-hyp)" else "registered"
                for s, v in by.items():
                    add(an, cn, arm, "all", d, "auroc", s, "pooled", v["est"], v["lo"], v["hi"],
                        npos=c["n"]["sets"][s], nneg=c["n"]["correct"])
            if kind == "cells":
                h = c["h6e"]
                add("registered", cn, arm, "all", "E", "H6e delta vs bar", "locked_in", "pooled", h["est"], h["lo"],
                    h["hi"], h["p"], h["p_holm"], h["reading"])
                for k, v in c["sens"].items():
                    add("registered", cn, arm, k if k in ("S4", "S6", "S7") else "all", k if k in SENS_DET else "E",
                        "delta vs bar", "locked_in", "pooled", v["est"], v["lo"], v["hi"], v["p"])
                h = c["shyp"]
                add("S-hyp", cn, arm, "all", "E (S-hyp)", "delta vs bar", "locked_in", "pooled", h["est"], h["lo"],
                    h["hi"], h["p"], None, "S-hyp: no family")
                for d, v in (c.get("gold") or {}).items():
                    if d == "n":
                        continue
                    an = "S-hyp" if "S-hyp" in d else "registered"
                    for s, x in v.items():
                        add(an, cn, arm, "gold-covered", d, "auroc", s, "pooled", x["est"], x["lo"], x["hi"])
    return out


def to_csv(rows: List[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if v is None else (repr(v) if isinstance(v, float) else v)) for k, v in r.items()})
    return buf.getvalue().encode("utf-8")


def strip(doc):
    if isinstance(doc, dict):
        return OrderedDict((("|".join(k) if isinstance(k, tuple) else str(k)), strip(v))
                           for k, v in doc.items() if k not in ("res",))
    if isinstance(doc, (list, tuple)):
        return [strip(v) for v in doc]
    if isinstance(doc, (np.floating, np.integer)):
        return doc.item()
    if isinstance(doc, float) and not math.isfinite(doc):
        return None
    return doc


def write_once(path: Path, data: bytes) -> str:
    if path.exists():
        if path.read_bytes() == data:
            return "unchanged"
        raise Stop(f"{path.name} already exists with other content; nothing was replaced")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return "written"


# ===========================================================================
# The run
# ===========================================================================
def run_27b(paths=None, setup: Optional[Setup] = None) -> int:
    paths, setup = paths or t14.Paths(), setup or Setup()
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - step 27b: the evidence-only detector, evaluated (Phase G; touches Phase T)")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC; Python {sys.version.split()[0]}, numpy {np.__version__}")
    say("=" * 78)
    say(f"  Design: {DESIGN}")
    say(f"  Code: T14 {T14[1][:12]}... imported (= its pin; through it steps 23 and 23h); this script "
        f"{lf_sha256(Path(__file__))[:16]}...")
    say(f"  {setup.n_boot:,} bootstrap resamples, seed {setup.seed}. AUROC x 100. The first AUROC of any evidence score.")
    code = 2
    try:
        tables = Path(paths.out_dir) / "tables"
        section("LOCK 4 (T14's) - the statistics give their known answers")
        with contextlib.redirect_stdout(io.StringIO()):
            ok4, _info = t14.lock4(setup.t14)
        if not ok4:
            raise Stop("LOCK 4: a statistic does not give its known answer")
        say("    PASS")
        section("LOCK 1 - the inputs")
        evid, shas = read_evidence(tables, setup)
        for n, s in shas.items():
            say(f"    {n:<34}{s[:16]}...")
        prim, csqa, lf = fact_cells(setup, evid)
        tq, tq_other, arms, labels, lt = techqa_cells(setup, evid, paths)
        ctx = setup.t14.fact_ctx() if setup.t14.fact_ctx else t14.default_fact_ctx()
        say("    step 23's inputs (the 23c freeze): " + (setup.t14.code_check or t14.fact_code_check)(ctx))
        say("    T14's readers: T12, T11, T10, v1.0, T11-3 on their pins")
        say("    PASS")
        section("LOCK 2 - the joins")
        for ln in lf + [x for x in lt if not re.match(r"^\S+\s+[0-9a-f]{16}\.\.\.$", x)]:
            say("    " + ln)
        for arm in ARMS:
            n_ev = sum(1 for k in evid if k[1] == arm)
            n_sc = len(prim[arm].keys) + len(csqa[arm].keys) + len(tq[arm].keys) + len(tq_other[arm].keys)
            say(f"    {ARM[arm]}: {n_sc:,} scored answers joined one to one; step 25's rows {n_ev:,}")
            if n_sc != n_ev:
                raise Stop(f"{arm}: {n_ev - n_sc} evidence rows match no scored answer")
        say("    PASS")
        section("LOCK 3 - regression")
        for ln in regression(setup, prim, arms, tq):
            say("    " + ln)
        say("    PASS")

        doc: dict = OrderedDict([("format", FORMAT), ("step", STEP), ("design", DESIGN), ("inputs", shas),
                                 ("n_boot", setup.n_boot), ("seed", setup.seed)])
        cells = OrderedDict()
        for arm in ARMS:
            cells[("fact", arm)] = analyse_cell(prim[arm], setup)
            cells[("fact", arm)]["bar"] = prim[arm].bar
        for arm in ARMS:
            cells[("techqa", arm)] = analyse_cell(tq[arm], setup)
            cells[("techqa", arm)]["bar"] = tq[arm].bar
        keys = list(cells)
        for c, p in zip(keys, s23.holm([cells[c]["h6e"]["p"] for c in keys])):
            cells[c]["h6e"]["p_holm"] = float(p)
            cells[c]["h6e"]["reading"] = h6e_reading(cells[c]["h6e"]["est"], float(p))
            cells[c]["robust"] = robustness(cells[c]) if cells[c]["h6e"]["reading"].startswith("supported") else "n/a"
        doc["cells"] = cells
        controls = OrderedDict()
        for arm in ARMS:
            for cn, cell in (("commonsenseqa", csqa[arm]), ("techqa computed+executed", tq_other[arm])):
                names = [cell.bar, "E", "E (S-hyp)"]
                res = run_engine(engine(cell, names), setup)
                pos, neg = counts(res)
                controls[(cn, arm)] = OrderedDict([
                    ("bar", cell.bar), ("names", names), ("n", OrderedDict([("sets", dict(zip(SETS, pos))), ("correct", neg)])),
                    ("auroc", OrderedDict((d, OrderedDict((s, auc(res, k, j)) for j, s in enumerate(SETS)))
                                          for k, d in enumerate(names)))])
        doc["controls"] = controls
        hand = OrderedDict()
        for arm in ARMS:
            cell = tq[arm]
            cell._index = {k: i for i, k in enumerate(cell.keys)}
            hand[arm] = hand_row(arms[arm], labels[arm], cell, setup)
        doc["hand"] = hand
        report_registered(doc)
        report_shyp(doc)
        section("PHASE T (Ankur's rule: flagged)")
        say("    - techqa's cells use T11's labels, T12's folds and out-of-fold scores, T11-3's hand labels and")
        say("      T14's bars, all certified (Phase T complete). Nothing in Phase T is written.")
        say("    - A6: AUROCs, counts and digests only.")
        jb = (json.dumps(strip(doc), indent=1, sort_keys=False) + "\n").encode("utf-8")
        cb = to_csv(csv_rows(doc))
        text = "\n".join(_lines)
        if QID_RE.search(text):
            raise Stop("LOCK 4: the report would print a qid")
        section("LOCK 4 - written once")
        outs = ((tables / OUT_JSON, jb), (tables / OUT_CSV, cb))
        for p, d in outs:
            if p.exists() and p.read_bytes() != d:
                raise Stop(f"{p.name} already exists with other content; nothing was replaced")
        for p, d in outs:
            say(f"    {sha256_bytes(d)}  tables/{p.name} ({write_once(p, d)})")
        say("")
        say("  STEP 27b COMPLETE. Send this report to Claude.")
        code = 0
    except STOPS as exc:
        say("")
        say(f"  STOPPED: {exc}")
        say("  Nothing was written but this report. Send it to Claude.")
    say("=" * 78)
    say(f"  Fetch this report:  {GET_CMD}")
    path = Path(paths.out_dir) / REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    return code


# ===========================================================================
# --test: T14's invented worlds, with invented evidence tables made to the real formats
# ===========================================================================
SHIFT_E = {0: 0.0, 1: 0.9, 2: 0.3, 3: 0.5, 4: 0.2, 5: 0.6}


class _Base(unittest.TestCase):
    top: Path = None

    @classmethod
    def setUpClass(cls):
        if _Base.top is None:
            top = Path(tempfile.mkdtemp(prefix="s27b_"))
            froot = top / "fact"
            _Base.fact = (froot,) + tuple(t14._fact_world(froot))
            _Base.top = top
            t14._World(top / "world", fact=_Base.fact)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="s27bw_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        shutil.copytree(self.top / "world", self.tmp / "w")
        shutil.copytree(self.top / "fact", self.tmp / "fact")
        fact = (self.tmp / "fact",) + tuple(self.fact[1:])
        self.w = t14._World(self.tmp / "w", fact=fact)
        self.paths = self.w.paths
        d = self.w.design()
        froot, fexp, fprim, _sha = fact
        d = replace(d, fact_ctx=lambda: s23h.Ctx(root=froot, expected=fexp, primary_counts=fprim))
        dynhd = self.fact_l(d)
        self.setup = Setup(t14=d, n_boot=60, seed=5, fact_bar_l={a: round(dynhd[a], 3) for a in ARMS},
                           bars={**{("fact", a): "DynHD" for a in ARMS},
                                 **{("techqa", a): self.best(d, a) for a in ARMS}})
        (self.tmp / "w" / "outputs" / "tables").mkdir(parents=True, exist_ok=True)
        self.setup = _write_tables_into(self.tmp, self.setup)

    def fact_l(self, d) -> Dict[str, float]:
        with contextlib.redirect_stdout(io.StringIO()):
            fact, _ = t14.fact_recompute(replace(d, n_boot=60, seed=5))
        return {a: fact[a]["DynHD"]["L"] for a in ARMS}

    def best(self, d, arm) -> str:
        with contextlib.redirect_stdout(io.StringIO()):
            inp, _ = t14.read_inputs(self.w.paths, d)
            a, _ = t14.join_arm(inp, arm, d)
        t = t14.evaluate(t14.arm_engines(a)["primary"], 60, 5)
        return max(TRAJ, key=lambda x: float(t["pooled"][0][t14.ALL_DET.index(x), S_L]))

    def run_quiet(self, setup: Optional[Setup] = None) -> Tuple[int, str]:
        QUIET[0] = True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = run_27b(self.paths, setup or self.setup)
        finally:
            QUIET[0] = False
        return code, (Path(self.paths.out_dir) / REPORT).read_text(encoding="utf-8")

    def stops(self, needle: str, setup: Optional[Setup] = None) -> str:
        code, rep = self.run_quiet(setup)
        self.assertEqual(code, 2, rep[-2000:])
        self.assertIn(needle, rep)
        self.assertFalse((Path(self.paths.out_dir) / "tables" / OUT_JSON).exists())
        return rep


def _write_tables_into(tmp: Path, setup: Setup) -> Setup:
    """Evidence tables in the techqa world's outputs/tables, for the fact rows of the fact world
    and the techqa rows of the techqa world."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(11)
    w = tmp / "w"
    tables = w / "outputs" / "tables"
    with contextlib.redirect_stdout(io.StringIO()):
        _ok, rows, _j, _l = s23h.load_rows(setup.t14.fact_ctx(), s23)
    keys, cls = [], []
    for k in rows:
        keys.append(("fact",) + k)
        cls.append(rows[k]["cls"])
    paths = t14.Paths(data_dir=w / "data", out_dir=w / "outputs", scripts_dir=HERE)
    with contextlib.redirect_stdout(io.StringIO()):
        inp, _ = t14.read_inputs(paths, setup.t14)
        for arm in ARMS:
            a, _ = t14.join_arm(inp, arm, setup.t14)
            for (ds, q), c in zip(a.keys, a.cls):
                keys.append(("techqa", arm, ds, q))
                cls.append(int(c))
    n = len(keys)
    base = np.asarray([SHIFT_E[int(c)] for c in cls])
    cols = OrderedDict([("row", np.arange(n)), ("set", [k[0] for k in keys]), ("arm", [k[1] for k in keys]),
                        ("dataset", [k[2] for k in keys]), ("qid", [k[3] for k in keys])])
    for c in REG.values():
        cols[c] = np.clip(rng.random(n) * 0.6 + base * 0.4, -1 if c == "E_contra" else 0, 1)
    cols["E_hyp_src"] = np.clip(cols["E"] * 0.5 + 0.5 * rng.random(n), 0, 1)
    hy = OrderedDict([(k, cols[k]) for k in ("row", "set", "arm", "dataset", "qid")])
    hy["E_hyp"] = cols.pop("E_hyp_src")
    hy["E_hyp_contra"] = np.zeros(n)
    cov = np.asarray([k[2] in ("triviaqa", "hotpotqa") or (k[0] == "techqa" and i % 2 == 0)
                      for i, k in enumerate(keys)])
    eg = np.clip(rng.random(n) * 0.3 + base * 0.7, 0, 1)
    hy["E_gold_hyp"] = np.where(cov, eg * 0.9, np.nan)
    hy["E_gold_hyp_contra"] = np.where(cov, 0.0, np.nan)
    hy["analysis"] = ["S-hyp"] * n
    gidx = np.flatnonzero(cov)
    gold = OrderedDict([("row", gidx)] + [(k, [cols[k][i] for i in gidx]) for k in ("set", "arm", "dataset", "qid")]
                       + [("E_gold", eg[gidx])])
    recs = OrderedDict()
    for rec, tname, c in (("step25_evidence.json", "step25_evidence.parquet", cols),
                          ("step26_gold_evidence.json", "step26_gold_evidence.parquet", gold),
                          ("step27a_shyp.json", "step27a_shyp.parquet", hy)):
        b = io.BytesIO()
        pq.write_table(pa.table(c), b)
        (tables / tname).write_bytes(b.getvalue())
        rb = json.dumps({"files": {tname: sha256_bytes(b.getvalue())}}).encode()
        (tables / rec).write_bytes(rb)
        recs[rec] = (sha256_bytes(rb), (tname,))
    return replace(setup, records=recs)


class TestParts(unittest.TestCase):

    def test_pin(self):
        self.assertEqual(lf_sha256(HERE / T14[0]), T14[1])
        self.assertEqual(TRAJ, ("P", "C", "TRE", "TraceDet", "DynHD"))
        self.assertEqual(SETS[S_L], "locked_in")

    def test_mde(self):
        # 24a section 5's table: 0.042 (LLaDA) and 0.033 (Dream)
        self.assertEqual(round(mde(1484, 2898), 3), 0.042)
        self.assertEqual(round(mde(3164, 2950), 3), 0.033)

    def test_readings(self):
        self.assertEqual(h6e_reading(0.06, 0.01), "supported, >= 5 pts")
        self.assertEqual(h6e_reading(0.02, 0.01), "supported, < 5 pts")
        self.assertEqual(h6e_reading(0.06, 0.2), "not supported")
        self.assertEqual(h6e_reading(-0.06, 0.001), "not supported")


class TestRun(_Base):

    def test_pass(self):
        code, rep = self.run_quiet()
        self.assertEqual(code, 0, rep[-3000:])
        doc = json.loads((Path(self.paths.out_dir) / "tables" / OUT_JSON).read_text())
        self.assertEqual(list(doc["cells"]), ["fact|llada", "fact|dream", "techqa|llada", "techqa|dream"])
        # the registered section comes before S-hyp's, and S-hyp is labelled
        self.assertLess(rep.index("REGISTERED ANALYSIS"), rep.index("S-HYP - "))
        self.assertIn(SHYP_LABEL, rep)
        self.assertNotIn("E (S-hyp)", rep[:rep.index("S-HYP - ")])
        # H6e by hand: AUROC_L of E and of the bar on the cell's pairs (src/evaluate's stratified AUROC)
        c = doc["cells"]["fact|llada"]
        self.assertAlmostEqual(c["h6e"]["est"], c["auroc"]["E"]["locked_in"]["est"]
                               - c["auroc"]["DynHD"]["locked_in"]["est"], places=12)
        self.check_by_hand()
        for k, cc in doc["cells"].items():
            self.assertEqual(len(set(cc["names"])), len(cc["names"]))
            self.assertAlmostEqual(cc["shyp"]["est"], cc["auroc"]["E (S-hyp)"]["locked_in"]["est"]
                                   - cc["auroc"][cc["bar"]]["locked_in"]["est"], places=12)
        # S4, S6, S7: the bar's AUROC_L = step 23's own engines for them (its arm_engines)
        with contextlib.redirect_stdout(io.StringIO()):
            _ok, rows, joined, _l = s23h.load_rows(self.setup.t14.fact_ctx(), s23)
        for arm in ARMS:
            b = s23.build_arm(arm, rows, joined)
            engs = s23.arm_engines(b)
            for v in ("S4", "S6", "S7"):
                r = t14.evaluate(engs[v], 60, 5)
                self.assertTrue(s23h._exact(doc["cells"][f"fact|{arm}"]["sens"][v]["bar_L"],
                                            float(r["pooled"][0][TRAJ.index("DynHD"), S_L])), (arm, v))
        holm = s23.holm([doc["cells"][k]["h6e"]["p"] for k in doc["cells"]])
        self.assertEqual([round(doc["cells"][k]["h6e"]["p_holm"], 12) for k in doc["cells"]],
                         [round(float(x), 12) for x in holm])
        rows = list(csv.DictReader(io.StringIO((Path(self.paths.out_dir) / "tables" / OUT_CSV).read_text())))
        self.assertEqual({r["analysis"] for r in rows}, {"registered", "S-hyp"})
        self.assertTrue(all(r["analysis"] == "S-hyp" for r in rows if "S-hyp" in r["detector"]))
        self.assertTrue(all("S-hyp" in r["detector"] for r in rows if r["analysis"] == "S-hyp"))
        self.assertIsNone(QID_RE.search(rep))
        code2, rep2 = self.run_quiet()
        self.assertEqual(code2, 0)
        self.assertIn("(unchanged)", rep2)

    def check_by_hand(self):
        """E's pooled AUROC_L on LLaDA fact QA from first principles: every (locked_in, correct)
        pair within a dataset x fold stratum, ties 1/2."""
        import pyarrow.parquet as pq
        doc = json.loads((Path(self.paths.out_dir) / "tables" / OUT_JSON).read_text())
        t = pq.read_table(str(Path(self.paths.out_dir) / "tables" / "step25_evidence.parquet")).to_pydict()
        e = {(s, a, d, q): v for s, a, d, q, v in zip(t["set"], t["arm"], t["dataset"], t["qid"], t["E"])}
        with contextlib.redirect_stdout(io.StringIO()):
            _ok, rows, joined, _l = s23h.load_rows(self.setup.t14.fact_ctx(), s23)
        num = den = 0.0
        for ds in s23.PRIMARY:
            for f in range(K):
                ks = [k for k in rows if k[0] == "llada" and k[1] == ds and int(joined[k]["fold"]) == f]
                pos = [e[("fact",) + k] for k in ks if rows[k]["cls"] == S_L]
                neg = [e[("fact",) + k] for k in ks if rows[k]["cls"] == 0]
                for p in pos:
                    for q in neg:
                        num += 1.0 if p > q else (0.5 if p == q else 0.0)
                        den += 1
        self.assertAlmostEqual(doc["cells"]["fact|llada"]["auroc"]["E"]["locked_in"]["est"], num / den, places=12)

    def test_record_pin(self):
        recs = OrderedDict(self.setup.records)
        recs["step26_gold_evidence.json"] = ("0" * 64, recs["step26_gold_evidence.json"][1])
        self.stops("is not its step's record", replace(self.setup, records=recs))

    def test_table_changed(self):
        p = Path(self.paths.out_dir) / "tables" / "step27a_shyp.parquet"
        p.write_bytes(p.read_bytes() + b"x")
        self.stops("step27a_shyp.parquet differs from step27a_shyp.json")

    def test_bar_rule(self):
        bars = dict(self.setup.bars)
        bars[("techqa", "llada")] = next(d for d in TRAJ if d != bars[("techqa", "llada")])
        self.stops("not 24a's bar", replace(self.setup, bars=bars))

    def test_fact_bar_value(self):
        self.stops("is not 24a's", replace(self.setup, fact_bar_l={"llada": 0.5, "dream": 0.5}))

    def test_regression(self):
        orig = det_matrix

        def bent(cell, names):
            m = orig(cell, names)
            if list(names) == list(TRAJ) and cell.name == "fact":
                m = m.copy()
                m[TRAJ.index("TRE")] = -m[TRAJ.index("TRE")]
            return m
        with mock.patch(f"{__name__}.det_matrix", bent):
            self.stops("does not give step 23's certified AUROC_L of TRE")

    def test_regression_techqa(self):
        orig = det_matrix

        def bent(cell, names):
            m = orig(cell, names)
            if list(names) == list(TRAJ) and cell.name == "techqa all":
                m = m.copy()
                m[0] = -m[0]
            return m
        with mock.patch(f"{__name__}.det_matrix", bent):
            self.stops("does not give T14's AUROC_L of P")

    def test_missing_evidence(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        tables = Path(self.paths.out_dir) / "tables"
        t = pq.read_table(str(tables / "step25_evidence.parquet")).to_pydict()
        orig = read_evidence

        def bent(tb, setup):
            out, shas = orig(tb, setup)
            out.pop(next(iter(out)))
            return out, shas
        with mock.patch(f"{__name__}.read_evidence", bent):
            self.stops("scored answers have no evidence row")
        del pa, t

    def test_extra_evidence(self):
        orig = read_evidence

        def bent(tb, setup):
            out, shas = orig(tb, setup)
            k = next(iter(out))
            out[("fact", k[1], "triviaqa", "zz_9999")] = dict(out[k])
            return out, shas
        with mock.patch(f"{__name__}.read_evidence", bent):
            self.stops("evidence rows match no scored answer")

    def test_shyp_label(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        tables = Path(self.paths.out_dir) / "tables"
        t = pq.read_table(str(tables / "step27a_shyp.parquet")).to_pydict()
        t["analysis"] = ["registered"] * len(t["analysis"])
        b = io.BytesIO()
        pq.write_table(pa.table(t), b)
        (tables / "step27a_shyp.parquet").write_bytes(b.getvalue())
        rb = json.dumps({"files": {"step27a_shyp.parquet": sha256_bytes(b.getvalue())}}).encode()
        (tables / "step27a_shyp.json").write_bytes(rb)
        recs = OrderedDict(self.setup.records)
        recs["step27a_shyp.json"] = (sha256_bytes(rb), ("step27a_shyp.parquet",))
        self.stops("27a's table is not step 25's answers", replace(self.setup, records=recs))

    def test_write_once(self):
        p = Path(self.paths.out_dir) / "tables" / OUT_CSV
        p.write_bytes(b"other")
        self.stops("already exists with other content")


def run_tests() -> int:
    suite = unittest.TestSuite()
    for c in (TestParts, TestRun):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(c))
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    print("\nRESULT: " + ("ALL TESTS PASS" if res.wasSuccessful() else "TESTS FAILED"))
    return 0 if res.wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 27b - the evidence-only detector, evaluated")
    ap.add_argument("--test", action="store_true")
    if ap.parse_args(argv).test:
        return run_tests()
    return run_27b()


if __name__ == "__main__":
    sys.exit(main())
