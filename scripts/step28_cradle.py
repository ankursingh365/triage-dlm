"""
TRIAGE - Step 28: CRADLE - the fusion of trajectory and evidence, and H6 (Phase H; touches
Phase T).

Design: claude/step28-design.md (approved by Ankur 2026-11-27, 28.D1-D3 = (A)); the method is
claude/step24a-preregistration.md sections 4.4, 5, 6, 7 and 8; S-hyp is amendment A1.

    python scripts\\step28_cradle.py --test
    modal run --detach modal_app.py::run_cpu --script step28_cradle.py
    modal volume get --force triage-outputs step28_cradle.txt .

THE FUSION (24a 4.4): scikit-learn LogisticRegression (L2, C = 1.0, lbfgs), features standardised
on the training folds, trained on wrong vs correct over all answers (no mode label), 5-fold
out-of-fold: fact QA per model x dataset with 22c's folds; techqa per model, all kinds pooled
(28.D1), with T12's folds. Features (24a D3): P, C, TRE, TraceDet, DynHD (certified out-of-fold
scores), E, num_found, has_num.

H6 (primary): AUROC_L(CRADLE) - AUROC_L(bar) on step 27's four cells, step 27's engine, one Holm
family. The hand-label check (24a 6): fact QA through 23h's S8a design engine (23g's labels),
techqa grounded through T14's S8t engine. Sensitivity (24a 7): CRADLE refitted with each
evidence variant, S-num, and S4 / S6 / S7. The wording (24a 8), provisional until step 29's
leakage LOCK. S-hyp (28.D2): CRADLE refitted with E_hyp, in its own section.

LOCKs
  1 inputs      step 27b's (pinned): its readers, joins and tables; step 27b's own tables on
                their sha256; 23h's LOCKs 1-3 for the fact-QA hand labels
  2 folds       every answer scored once, by a model that did not see its fold; folds 0-4; the
                features by name; a refit with the modes shuffled among the wrong answers gives
                the same scores
  3 regression  step 27b's H6e recomputed = its table; the bars' AUROC_L = 24a's
  4 tables      written once; A6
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
import sys
import unittest
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

STEP27B = ("step27b_evidence_eval.py", "5da844034d29810c0e03bf143311a011c3e79294dc0c9d27780835cdb16b699d")
STEP27B_TABLES = OrderedDict([
    ("step27b_evidence_eval.json", "70b2e32678f4dde20983eb19cd0d0d93d23c69e6c37f3fb7a2f914a03853cb41"),
    ("step27b_evidence_eval.csv", "1ee85dce7e8e4aae831b6ecad1750b322001436a40d4d2daf20975f1abc35d27")])


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; step 28 imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"Step 28 must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    saved = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod


m27 = load_pinned("step27b_for_28", HERE / STEP27B[0], STEP27B[1])
t14, s23, s23h = m27.t14, m27.s23, m27.s23h
from src import evaluate as sev  # noqa: E402

STEP = "28"
DESIGN = "claude/step28-design.md (approved 2026-11-27, 28.D1-D3 = (A)); 24a 4.4-8; amendment A1"
FORMAT = "triage-step28/1"
SHYP_LABEL = m27.SHYP_LABEL
ARMS, ARM, TRAJ, SETS, S_L, K = m27.ARMS, m27.ARM, m27.TRAJ, m27.SETS, m27.S_L, m27.K
ALPHA, SIZE = m27.ALPHA, m27.SIZE
C_REG = 1.0
FEATURES = TRAJ + ("E", "num_found", "has_num")
# CRADLE's variants: name -> (evidence column in place of E, keep the number features?)
VARIANTS = OrderedDict([("CRADLE", ("E", True)), ("CRADLE (S-idx)", ("E_sidx", True)),
                        ("CRADLE (S-dup)", ("E_nodedup", True)), ("CRADLE (S-k1)", ("E_k1", True)),
                        ("CRADLE (S-k10)", ("E_k10", True)), ("CRADLE (S-nli)", ("E_snli", True)),
                        ("CRADLE (S-score)", ("E_contra", True)), ("CRADLE (S-num)", ("E", False)),
                        ("CRADLE (S-hyp)", ("E_hyp", True))])
REGISTERED = tuple(v for v in VARIANTS if v != "CRADLE (S-hyp)")
SENS = tuple(v for v in REGISTERED if v != "CRADLE")
ROBUST_WITH_INTERVAL = ("CRADLE (S-idx)", "CRADLE (S-dup)", "S4", "S6", "S7")
SIGN_ONLY = ("CRADLE (S-k1)", "CRADLE (S-k10)", "CRADLE (S-nli)", "CRADLE (S-score)", "CRADLE (S-num)")
REPORT = "step28_cradle.txt"
OUT_SCORES, OUT_JSON, OUT_CSV = "step28_cradle_scores.csv", "step28_cradle.json", "step28_cradle.csv"
GET_CMD = f"modal volume get --force triage-outputs {REPORT} ."
QID_RE = m27.QID_RE

_lines: List[str] = []
QUIET = [False]


class Stop(RuntimeError):
    pass


STOPS = (Stop, m27.Stop, t14.Stop)


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


def section(title: str, char: str = "-") -> None:
    say("")
    say(char * 78)
    say(f"  {title}")
    say(char * 78)


pct, dpct, iv, sha256_bytes = m27.pct, m27.dpct, m27.iv, m27.sha256_bytes


# ===========================================================================
# Setup and inputs
# ===========================================================================
def real_fact_hand(ctx) -> Dict[str, dict]:   # pragma: no cover (needs 23g's files; Ankur's run)
    """23h's own LOCKs 1-3 on the repo: per model, its bundle (step 23's rows), 23g's items and
    23f's frozen flags."""
    with contextlib.redirect_stdout(io.StringIO()):
        ok1, st = s23h.lock1(ctx)
        ok2, data = s23h.lock2(ctx, st) if ok1 else (False, None)
        ok3, joins = s23h.lock3(ctx, st, data) if ok2 else (False, None)
    if not (ok1 and ok2 and ok3):
        raise Stop("23h's LOCKs 1-3 (the fact-QA hand labels) do not pass: " +
                   " / ".join(s23h._lines[-6:]))
    return {a: {"bundle": data["bundles"][a], "items": joins["items_g"][a],
                "frozen": joins["flags"][a]["frozen"]} for a in ARMS}


@dataclass
class Setup:
    s27: object = field(default_factory=lambda: m27.Setup())
    step27b_tables: Dict[str, str] = field(default_factory=lambda: OrderedDict(STEP27B_TABLES))
    fact_hand: Callable = real_fact_hand
    n_boot: int = sev.N_BOOT
    seed: int = 20260909


def read_numbers(tables: Path) -> Dict[tuple, Tuple[float, float]]:
    """num_found and has_num from step 25's table (its sha256 was checked by step 27b's reader)."""
    import pyarrow.parquet as pq
    t = pq.read_table(str(tables / "step25_evidence.parquet"),
                      columns=["set", "arm", "dataset", "qid", "has_num", "num_found"]).to_pydict()
    return {k: (float(n), float(h)) for k, n, h in zip(zip(t["set"], t["arm"], t["dataset"], t["qid"]),
                                                        t["num_found"], t["has_num"])}


def check_27b(tables: Path, setup: Setup) -> dict:
    for name, pin in setup.step27b_tables.items():
        p = tables / name
        if not p.exists() or t14.file_sha(p) != pin:
            raise Stop(f"{name} is not step 27b's table (its pin)")
    return json.loads((tables / "step27b_evidence_eval.json").read_text(encoding="utf-8"))


# ===========================================================================
# The fusion
# ===========================================================================
@dataclass
class FitSet:
    name: str                    # "fact|llada|triviaqa", "techqa|dream", ...
    keys: List[tuple]
    fold: np.ndarray
    wrong: np.ndarray
    traj: np.ndarray             # (5, N)
    ev: Dict[str, np.ndarray]
    num: np.ndarray              # (2, N): num_found, has_num
    cls: np.ndarray


def features(fs: FitSet, variant: str) -> np.ndarray:
    col, nums = VARIANTS[variant]
    cols = [fs.traj[i] for i in range(len(TRAJ))] + [fs.ev[col]]
    if nums:
        cols += [fs.num[0], fs.num[1]]
    X = np.vstack(cols).T.astype(float)
    if not np.isfinite(X).all():
        raise Stop(f"{fs.name}: a feature is missing")
    return X


def fit_oof(fs: FitSet, variant: str, wrong: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Out-of-fold P(wrong) for every answer of one fit set: fold f is scored by a model fitted
    on the other four, standardised on them."""
    from sklearn.linear_model import LogisticRegression
    X = features(fs, variant)
    y = (fs.wrong if wrong is None else wrong).astype(int)
    out = np.full(len(fs.keys), np.nan)
    coefs = []
    for f in range(K):
        te, tr = fs.fold == f, fs.fold != f
        if not te.any():
            continue
        if len(np.unique(y[tr])) < 2:
            raise Stop(f"{fs.name}: fold {f}'s training rows hold one class only")
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        m = LogisticRegression(C=C_REG, penalty="l2", solver="lbfgs", max_iter=1000)
        m.fit((X[tr] - mu) / sd, y[tr])
        out[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
        coefs.append(m.coef_[0].copy())
    if not np.isfinite(out).all():
        raise Stop(f"{fs.name}: an answer was not scored")
    return out, coefs


def fit_sets(prim, csqa, arms, evid, nums) -> List[FitSet]:
    out = []

    def make(name, keys, fold, cls, traj):
        ev = m27.evidence_arrays(keys, evid)
        num = np.asarray([nums[k] for k in keys], dtype=float).T
        return FitSet(name, list(keys), np.asarray(fold, dtype=np.int64), np.asarray(cls) > 0, traj, ev, num,
                      np.asarray(cls, dtype=np.int64))
    for arm in ARMS:
        c = prim[arm]
        for gi, ds in enumerate(c.group_names):
            m = c.group == gi
            idx = np.flatnonzero(m)
            out.append(make(f"fact|{arm}|{ds}", [c.keys[i] for i in idx], (c.base % K)[idx], c.cls[idx],
                            c.traj[:, idx]))
        q = csqa[arm]
        out.append(make(f"fact|{arm}|commonsenseqa", q.keys, q.base % K, q.cls, q.traj))
        a = arms[arm]
        out.append(make(f"techqa|{arm}", [("techqa", arm) + tuple(k) for k in a.keys], a.fold, a.cls,
                        a.scores[:len(TRAJ)]))
    return out


def lock2(sets: List[FitSet]) -> List[str]:
    seen = set()
    for fs in sets:
        if not set(np.unique(fs.fold).tolist()) <= set(range(K)):
            raise Stop(f"{fs.name}: a fold outside 0-4")
        for k in fs.keys:
            if k in seen:
                raise Stop("an answer lies in two fit sets")
            seen.add(k)
    if any("mode" in f or "cls" in f for f in FEATURES):
        raise Stop("a mode label is among the features")
    lines = [f"{len(sets)} fit sets, {len(seen):,} answers, each in one; folds 0-4; features: "
             + ", ".join(FEATURES)]
    rng = np.random.default_rng(28)
    fs = sets[0]
    a, _ = fit_oof(fs, "CRADLE")
    shuffled = fs.cls.copy()
    w = np.flatnonzero(shuffled > 0)
    shuffled[w] = rng.permutation(shuffled[w])
    b, _ = fit_oof(replace(fs, cls=shuffled), "CRADLE", wrong=shuffled > 0)
    if not np.array_equal(a, b):
        raise Stop("CRADLE's scores change when the modes are shuffled among the wrong answers")
    lines.append(f"{fs.name}: refit with the modes shuffled among the wrong answers = the same scores, bit "
                 f"for bit (no mode reaches the fusion)")
    return lines


# ===========================================================================
# Evaluation (step 27b's engine)
# ===========================================================================
def column(cell, d: str) -> np.ndarray:
    if d in TRAJ:
        return cell.traj[TRAJ.index(d)]
    if d in VARIANTS:
        return cell.ev[d]
    return cell.ev[{**m27.REG, **m27.HYP, **m27.GOLD}[d]]


def engine(cell, names: Sequence[str], variant: str = "primary", mask: Optional[np.ndarray] = None):
    n = len(cell.keys)
    m = np.ones(n, dtype=bool) if mask is None else mask
    if variant == "S4":
        m = m & ~((cell.cls > 0) & cell.lenient)
    strata = {"primary": cell.base, "S4": cell.base, "S6": cell.base * 3 + cell.tercile, "S7": cell.group}[variant]
    scores = np.vstack([column(cell, d) for d in names])
    if not np.isfinite(scores[:, m]).all():
        raise Stop(f"{cell.arm} {cell.name}: a score is missing")
    ranks = np.vstack([s23.dense_ranks(s) for s in scores])
    idx = np.flatnonzero(m)
    return s23.PairEngine(ranks, idx, cell.cls[idx], strata[idx], cell.group[idx], len(s23.CLASS))


def attach(cell, scores: Dict[tuple, Dict[str, float]]) -> None:
    for v in VARIANTS:
        cell.ev[v] = np.asarray([scores[k][v] for k in cell.keys], dtype=float)


def analyse(cell, setup: Setup) -> "OrderedDict":
    names = [cell.bar, "CRADLE", "E"] + list(SENS) + [d for d in TRAJ if d != cell.bar] + ["CRADLE (S-hyp)"]
    kb, kc, ke = 0, 1, 2
    res = m27.run_engine(engine(cell, names), setup)
    pos, neg = m27.counts(res)
    out = OrderedDict([("bar", cell.bar), ("names", names),
                       ("n", OrderedDict([("sets", dict(zip(SETS, pos))), ("correct", neg)])),
                       ("mde", m27.mde(pos[S_L], neg))])
    out["auroc"] = OrderedDict((d, OrderedDict((s, m27.auc(res, k, j)) for j, s in enumerate(SETS)))
                               for k, d in enumerate(names))
    gp, _gr = res["groups"]
    out["groups"] = OrderedDict(
        (g, OrderedDict((d, OrderedDict([("all wrong", float(gp[k, 0, gi])), ("locked_in", float(gp[k, S_L, gi]))]))
                        for k, d in ((kb, cell.bar), (kc, "CRADLE"), (ke, "E"))))
        for gi, g in enumerate(cell.group_names) if np.isfinite(gp[kc, 0, gi]))
    out["h6"] = m27.delta(res, kc, kb)
    out["cradle_vs_E"] = m27.delta(res, kc, ke)
    out["gain_over"] = OrderedDict((d, m27.delta(res, kc, names.index(d))) for d in TRAJ)
    out["sens"] = OrderedDict((v, m27.delta(res, names.index(v), kb)) for v in SENS)
    for v in ("S4", "S6", "S7"):
        rv = m27.run_engine(engine(cell, [cell.bar, "CRADLE"], variant=v), setup)
        out["sens"][v] = m27.delta(rv, 1, 0)
    out["shyp"] = m27.delta(res, names.index("CRADLE (S-hyp)"), kb)
    out["shyp_vs_cradle"] = m27.delta(res, names.index("CRADLE (S-hyp)"), kc)
    return out


def h6_reading(delta: float, p_holm: float) -> str:
    return m27.h6e_reading(delta, p_holm)


def robustness(c: "OrderedDict") -> str:
    flips = [v for v in ROBUST_WITH_INTERVAL if not (c["sens"][v]["est"] > 0 and c["sens"][v]["lo"] > 0)]
    flips += [v for v in SIGN_ONLY if not c["sens"][v]["est"] > 0]
    return "robust" if not flips else "not robust (" + ", ".join(flips) + ")"


def wording(h6: str, hand: Optional[dict]) -> str:
    """24a section 8, rules 1-2 (rule 3 is step 30's, rule 4 step 29's)."""
    if not h6.startswith("supported"):
        return "No evidence that CRADLE beats the best trajectory detector on locked-in errors here."
    d = (hand or {}).get("delta CRADLE") or {}
    est = d.get("estimate", float("nan"))
    if not (isinstance(est, float) and math.isfinite(est) and est > 0):
        return "CRADLE detects locked-in errors better than the best trajectory detector, on the rule's labels only."
    tail = ", confirmed on hand labels" if d.get("reading") == "confirmed on hand labels" else ""
    return f"CRADLE detects locked-in errors better than the best trajectory detector{tail}."


# ===========================================================================
# The hand labels (24a section 6)
# ===========================================================================
HAND_NAMES = ("bar", "CRADLE", "E", "CRADLE (S-hyp)")


def hand_cells(point, reps, names) -> "OrderedDict":
    out = OrderedDict()
    for k, d in enumerate(names):
        lo, hi, _u = s23h.interval(reps[:, k, 1])
        out[d] = OrderedDict([("L", float(point[k, 1])), ("ci95", [lo, hi])])
    for k, d in ((1, "CRADLE"), (2, "E"), (3, "CRADLE (S-hyp)")):
        est = float(point[k, 1] - point[0, 1])
        lo, hi, _u = s23h.interval(reps[:, k, 1] - reps[:, 0, 1])
        out[f"delta {d}"] = OrderedDict([("estimate", est), ("ci95", [lo, hi]),
                                         ("reading", s23h.dcl_reading(est, lo))])
    return out


def fact_hand(hand: dict, cell, scores: Dict[tuple, Dict[str, float]], setup: Setup) -> "OrderedDict":
    """23h's S8a design (23g's items, Ankur's labels) with CRADLE, E and the bar as detectors."""
    b, items = hand["bundle"], hand["items"]
    keys = [("fact",) + tuple(k) for k in b["keys"]]
    idx = {k: i for i, k in enumerate(cell.keys)}
    if set(keys) != set(cell.keys):
        raise Stop(f"{cell.arm}: 23h's rows are not step 27b's fact-QA cell")
    names = [cell.bar, "CRADLE", "E", "CRADLE (S-hyp)"]
    mat = np.vstack([column(cell, d)[[idx[k] for k in keys]] for d in names])
    b2 = dict(b, ranks=np.vstack([s23.dense_ranks(s) for s in mat]))
    with contextlib.redirect_stdout(io.StringIO()):
        r = s23h.s8a_design(s23, b2, items, reweight=False)
    out = OrderedDict([("n", OrderedDict((lab, int(r["n"].get(lab, 0))) for lab in "LICX"))])
    out.update(hand_cells(r["A0"], r["A"], ["bar", "CRADLE", "E", "CRADLE (S-hyp)"]))
    fz = []
    frozen = np.asarray(hand["frozen"])
    for i in np.flatnonzero(frozen == "frozen"):
        k = keys[i]
        j = idx[k]
        same = (cell.cls == 0) & (cell.base == cell.base[j])
        fz.append(OrderedDict((d, float(sev.auroc([column(cell, d)[j]], column(cell, d)[same])))
                              for d in (cell.bar, "CRADLE", "E")))
    out["frozen"] = fz
    return out


def techqa_hand(a, rows: List[dict], cell, setup: Setup) -> "OrderedDict":
    gk = t14.KINDS.index("grounded")
    names = [cell.bar, "CRADLE", "E", "CRADLE (S-hyp)"]
    pos = {k: i for i, k in enumerate(cell.keys)}
    full = []
    for d in names:
        v = column(cell, d)
        full.append(np.asarray([v[pos[("techqa", a.arm) + tuple(k)]] if ("techqa", a.arm) + tuple(k) in pos else -1e300
                                for k in a.keys], dtype=float))
    ranks = np.vstack([s23.dense_ranks(s) for s in full])
    a2 = replace(a, ranks=ranks, cls=np.where(a.kind == gk, a.cls, -1))
    mine = [r for r in rows if a.kind[a.index[(r["dataset"], r["qid"])]] == gk]
    eng = t14.s8t_engine(a2, mine)
    (num0, den0), (nums, dens) = eng.run(seed=setup.seed, n_boot=setup.n_boot)
    out = OrderedDict([("n", OrderedDict((lab, sum(1 for r in mine if r["label"] == lab)) for lab in "LICX"))])
    out.update(hand_cells(s23h.design_pooled(num0, den0), s23h.design_pooled(nums, dens),
                          ["bar", "CRADLE", "E", "CRADLE (S-hyp)"]))
    return out


# ===========================================================================
# The report and the files
# ===========================================================================
def report(doc: dict) -> None:
    section("REGISTERED ANALYSIS (24a) - H6, the primary test: CRADLE vs the bar on locked-in errors", "=")
    say(f"    {'cell':<24}{'bar':<10}{'bar L':>7}{'E L':>7}{'CRADLE L':>10}{'delta':>8}  {'95% CI':<16}"
        f"{'Holm p':>8}  reading")
    for (cn, arm), c in doc["cells"].items():
        h = c["h6"]
        say(f"    {cn + ', ' + ARM[arm]:<24}{c['bar']:<10}{pct(c['auroc'][c['bar']]['locked_in']['est']):>7}"
            f"{pct(c['auroc']['E']['locked_in']['est']):>7}{pct(c['auroc']['CRADLE']['locked_in']['est']):>10}"
            f"{dpct(h['est']):>8}  {iv(h['lo'], h['hi'], True):<16}{h['p_holm']:>8.4f}  {h['reading']}")
    for (cn, arm), c in doc["cells"].items():
        if c["h6"]["reading"].startswith("supported"):
            say(f"    robustness, {cn} {ARM[arm]}: {c['robust']}")
    section("The hand-label check (24a 6): delta of hand-L AUROC vs the bar")
    for (cn, arm), c in doc["cells"].items():
        h = c.get("hand")
        if not h:
            continue
        d, e = h["delta CRADLE"], h["delta E"]
        say(f"  {cn}, {ARM[arm]} (L {h['n']['L']}, I {h['n']['I']}, C {h['n']['C']}, X {h['n']['X']}): "
            f"CRADLE {pct(h['CRADLE']['L'])}, E {pct(h['E']['L'])}, bar {pct(h['bar']['L'])}")
        say(f"    CRADLE - bar {dpct(d['estimate'])} {iv(*d['ci95'], True)}: {d['reading']};   E - bar "
            f"{dpct(e['estimate'])} {iv(*e['ci95'], True)}: {e['reading']}")
    section("The wording (24a 8) - provisional until step 29's leakage LOCK passes")
    for (cn, arm), c in doc["cells"].items():
        say(f"  {cn}, {ARM[arm]}: {c['wording']}")
    section("Descriptive: AUROC x 100 per set")
    for (cn, arm), c in doc["cells"].items():
        say(f"  {cn}, {ARM[arm]}")
        say(f"    {'detector':<18}" + "".join(f"{s[:12]:>13}" for s in SETS))
        for d in [cell for cell in c["names"] if cell != "CRADLE (S-hyp)" and cell not in SENS]:
            say(f"    {d:<18}" + "".join(f"{pct(c['auroc'][d][s]['est']):>13}" for s in SETS))
        a = c["auroc"]["CRADLE"]
        say("    CRADLE's intervals: " + "  ".join(f"{s[:6]} {iv(a[s]['lo'], a[s]['hi'])}" for s in SETS))
        for g, row in c["groups"].items():
            say(f"      {g:<20} locked_in: CRADLE {pct(row['CRADLE']['locked_in'])}, E {pct(row['E']['locked_in'])}, "
                f"bar {pct(row[c['bar']]['locked_in'])};  all wrong: CRADLE {pct(row['CRADLE']['all wrong'])}")
        gains = [f"{d} {dpct(v['est']).strip()} {iv(v['lo'], v['hi'], True)}" for d, v in c["gain_over"].items()]
        say("    CRADLE's gain on locked_in over: " + ", ".join(gains[:3]))
        say("      " + ", ".join(gains[3:]))
        say(f"    CRADLE - E on locked_in {dpct(c['cradle_vs_E']['est']).strip()} "
            f"{iv(c['cradle_vs_E']['lo'], c['cradle_vs_E']['hi'], True)}")
    section("Registered sensitivity rows: CRADLE (variant) - bar on locked_in [95% CI]")
    for (cn, arm), c in doc["cells"].items():
        say(f"  {cn}, {ARM[arm]}: primary {dpct(c['h6']['est']).strip()}")
        items = [f"{k.replace('CRADLE ', '')} {dpct(v['est']).strip()} {iv(v['lo'], v['hi'], True)}"
                 for k, v in c["sens"].items()]
        for j in range(0, len(items), 4):
            say("    " + "   ".join(items[j:j + 4]))
    section("Frozen (23f; listed, never tested): each answer's AUROC against its stratum's correct answers")
    for (cn, arm), c in doc["cells"].items():
        for i, f in enumerate((c.get("hand") or {}).get("frozen") or []):
            say(f"    {ARM[arm]} frozen #{i + 1}: " + ", ".join(f"{d} {pct(v)}" for d, v in f.items()))
    section("The fitted coefficients (standardised features; mean [min, max] over the 5 folds)")
    for name, co in doc["coefficients"].items():
        say(f"    {name:<28}" + "  ".join(f"{f} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]" for f, (m, lo, hi) in co.items()))
    section("Controls, descriptive (step 30 gives the fixed reading)")
    for (cn, arm), c in doc["controls"].items():
        a = c["auroc"]
        say(f"  {cn}, {ARM[arm]}: all wrong {c['n']['sets']['all wrong']:,} / correct {c['n']['correct']:,}: CRADLE "
            f"{pct(a['CRADLE']['all wrong']['est'])} {iv(a['CRADLE']['all wrong']['lo'], a['CRADLE']['all wrong']['hi'])}, "
            f"bar {pct(a[c['bar']]['all wrong']['est'])}, E {pct(a['E']['all wrong']['est'])}")
    section(f"S-HYP - {SHYP_LABEL}", "=")
    say("  CRADLE refitted with E_hyp in place of E (28.D2). Not in H6's family, the robustness rule or")
    say("  the wording.")
    say(f"    {'cell':<24}{'CRADLE L':>10}{'S-hyp L':>9}{'S-hyp - bar':>13}  {'95% CI':<16}{'p (unadj.)':>11}"
        f"{'S-hyp - CRADLE':>16}")
    for (cn, arm), c in doc["cells"].items():
        h, v = c["shyp"], c["shyp_vs_cradle"]
        say(f"    {cn + ', ' + ARM[arm]:<24}{pct(c['auroc']['CRADLE']['locked_in']['est']):>10}"
            f"{pct(c['auroc']['CRADLE (S-hyp)']['locked_in']['est']):>9}{dpct(h['est']):>13}  "
            f"{iv(h['lo'], h['hi'], True):<16}{h['p']:>11.4f}{dpct(v['est']):>16}")
    for (cn, arm), c in doc["cells"].items():
        h = c.get("hand")
        if h:
            d = h["delta CRADLE (S-hyp)"]
            say(f"    hand-L, {cn} {ARM[arm]}: S-hyp - bar {dpct(d['estimate'])} {iv(*d['ci95'], True)}: {d['reading']}")


def csv_rows(doc: dict) -> List[dict]:
    out = []
    for group in ("cells", "controls"):
        for (cn, arm), c in doc[group].items():
            for d, by in c["auroc"].items():
                an = "S-hyp" if "S-hyp" in d else "registered"
                for s, v in by.items():
                    out.append(dict(analysis=an, cell=cn, arm=arm, rows="all", detector=d, quantity="auroc", set=s,
                                    group="pooled", estimate=v["est"], ci_lo=v["lo"], ci_hi=v["hi"], p=None, p_holm=None,
                                    reading="", n_pos=c["n"]["sets"][s], n_neg=c["n"]["correct"]))
            if group == "cells":
                h = c["h6"]
                out.append(dict(analysis="registered", cell=cn, arm=arm, rows="all", detector="CRADLE",
                                quantity="H6 delta vs bar", set="locked_in", group="pooled", estimate=h["est"],
                                ci_lo=h["lo"], ci_hi=h["hi"], p=h["p"], p_holm=h["p_holm"], reading=h["reading"],
                                n_pos="", n_neg=""))
                for k, v in c["sens"].items():
                    out.append(dict(analysis="registered", cell=cn, arm=arm, rows=k if k in ("S4", "S6", "S7") else "all",
                                    detector=k if k in VARIANTS else "CRADLE", quantity="delta vs bar", set="locked_in",
                                    group="pooled", estimate=v["est"], ci_lo=v["lo"], ci_hi=v["hi"], p=v["p"],
                                    p_holm=None, reading="", n_pos="", n_neg=""))
                h = c["shyp"]
                out.append(dict(analysis="S-hyp", cell=cn, arm=arm, rows="all", detector="CRADLE (S-hyp)",
                                quantity="delta vs bar", set="locked_in", group="pooled", estimate=h["est"],
                                ci_lo=h["lo"], ci_hi=h["hi"], p=h["p"], p_holm=None, reading="S-hyp: no family",
                                n_pos="", n_neg=""))
    return out


def scores_csv(scores: Dict[tuple, Dict[str, float]]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["set", "arm", "dataset", "qid"] + list(VARIANTS))
    for k in sorted(scores):
        w.writerow(list(k) + [repr(float(scores[k][v])) for v in VARIANTS])
    return buf.getvalue().encode("utf-8")


# ===========================================================================
# The run
# ===========================================================================
def run_28(paths=None, setup: Optional[Setup] = None) -> int:
    paths, setup = paths or t14.Paths(), setup or Setup()
    s27 = replace(setup.s27, n_boot=setup.n_boot, seed=setup.seed)
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - step 28: CRADLE - the fusion, and H6 (Phase H; touches Phase T)")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC; Python {sys.version.split()[0]}, numpy {np.__version__}")
    say("=" * 78)
    say(f"  Design: {DESIGN}")
    say(f"  Code: step 27b {STEP27B[1][:12]}... imported (= its pin; through it T14, 23 and 23h); this script "
        f"{lf_sha256(Path(__file__))[:16]}...")
    say(f"  Fusion: logistic regression, L2, C = {C_REG}, standardised on the training folds; 5-fold out-of-fold.")
    say(f"  {setup.n_boot:,} bootstrap resamples, seed {setup.seed}. AUROC x 100.")
    code = 2
    try:
        tables = Path(paths.out_dir) / "tables"
        section("LOCK 1 - the inputs")
        with contextlib.redirect_stdout(io.StringIO()):
            ok4, _ = t14.lock4(s27.t14)
        if not ok4:
            raise Stop("T14's LOCK 4: a statistic does not give its known answer")
        doc27 = check_27b(tables, setup)
        evid, shas = m27.read_evidence(tables, s27)
        nums = read_numbers(tables)
        prim, csqa, lf = m27.fact_cells(s27, evid)
        tq, tq_other, arms, labels, lt = m27.techqa_cells(s27, evid, paths)
        ctx = s27.t14.fact_ctx() if s27.t14.fact_ctx else t14.default_fact_ctx()
        hand_fact = setup.fact_hand(ctx)
        for n, s in list(shas.items()) + list(setup.step27b_tables.items()):
            say(f"    {n:<34}{s[:16]}...")
        say("    step 27b's readers: step 23's rows (23h's loader), T14's techqa inputs; 23h's LOCKs 1-3 for 23g's labels")
        say("    PASS")
        section("LOCK 2 - the fit sets and the folds")
        sets = fit_sets(prim, csqa, arms, evid, nums)
        for ln in lf + lock2(sets):
            say("    " + ln)
        say("    PASS")
        section("LOCK 3 - regression (step 27b's results recomputed)")
        for arm in ARMS:
            for cn, cell in (("fact", prim[arm]), ("techqa", tq[arm])):
                r = m27.run_engine(m27.engine(cell, [cell.bar, "E"]), s27)
                d = m27.delta(r, 1, 0)
                want = doc27["cells"][f"{cn}|{arm}"]["h6e"]["est"]
                if not s23h._exact(d["est"], want):
                    raise Stop(f"{cn} {arm}: step 27b's H6e is not recomputed exactly")
        say("    step 27b's H6e delta recomputed exactly on all 4 cells (same rows, engine and seed)")
        say("    PASS")

        # the fusion
        scores: Dict[tuple, Dict[str, float]] = {}
        coefs: "OrderedDict" = OrderedDict()
        for fs in sets:
            for v in VARIANTS:
                s, co = fit_oof(fs, v)
                for k, x in zip(fs.keys, s):
                    scores.setdefault(k, {})[v] = float(x)
                if v == "CRADLE":
                    c = np.vstack(co)
                    coefs[fs.name] = OrderedDict((f, (float(c[:, j].mean()), float(c[:, j].min()), float(c[:, j].max())))
                                                 for j, f in enumerate(FEATURES))
        if len(scores) != len(evid) or any(len(v) != len(VARIANTS) for v in scores.values()):
            raise Stop("LOCK 2: not every answer has every CRADLE score")

        doc = OrderedDict([("format", FORMAT), ("step", STEP), ("design", DESIGN),
                           ("inputs", OrderedDict(list(shas.items()) + list(setup.step27b_tables.items()))),
                           ("features", list(FEATURES)), ("C", C_REG), ("n_boot", setup.n_boot), ("seed", setup.seed)])
        cells = OrderedDict()
        for arm in ARMS:
            attach(prim[arm], scores)
            cells[("fact", arm)] = analyse(prim[arm], s27)
            cells[("fact", arm)]["hand"] = fact_hand(hand_fact[arm], prim[arm], scores, setup)
        for arm in ARMS:
            attach(tq[arm], scores)
            cells[("techqa", arm)] = analyse(tq[arm], s27)
            cells[("techqa", arm)]["hand"] = techqa_hand(arms[arm], labels[arm], tq[arm], setup)
        keys = list(cells)
        for c, p in zip(keys, s23.holm([cells[c]["h6"]["p"] for c in keys])):
            x = cells[c]
            x["h6"]["p_holm"] = float(p)
            x["h6"]["reading"] = h6_reading(x["h6"]["est"], float(p))
            x["robust"] = robustness(x) if x["h6"]["reading"].startswith("supported") else "n/a"
            x["wording"] = wording(x["h6"]["reading"], x.get("hand"))
        doc["cells"] = cells
        controls = OrderedDict()
        for arm in ARMS:
            for cn, cell in (("commonsenseqa", csqa[arm]), ("techqa computed+executed", tq_other[arm])):
                attach(cell, scores)
                names = [cell.bar, "CRADLE", "E", "CRADLE (S-hyp)"]
                res = m27.run_engine(engine(cell, names), s27)
                pos, neg = m27.counts(res)
                controls[(cn, arm)] = OrderedDict([
                    ("bar", cell.bar), ("n", OrderedDict([("sets", dict(zip(SETS, pos))), ("correct", neg)])),
                    ("auroc", OrderedDict((d, OrderedDict((s, m27.auc(res, k, j)) for j, s in enumerate(SETS)))
                                          for k, d in enumerate(names))),
                    ("cradle_vs_bar_all_wrong", m27.delta(res, 1, 0, 0))])
        doc["controls"] = controls
        doc["coefficients"] = coefs
        report(doc)
        section("PHASE T (Ankur's rule: flagged)")
        say("    - techqa uses T12's folds and out-of-fold scores, T11's labels, T11-3's hand labels and T14's")
        say("      bars, all certified. Nothing in Phase T is written.")
        say("    - A6: AUROCs, coefficients, counts and digests only.")
        jb = (json.dumps(m27.strip(doc), indent=1) + "\n").encode("utf-8")
        cb = m27.to_csv(csv_rows(doc))
        sb = scores_csv(scores)
        if QID_RE.search("\n".join(_lines)):
            raise Stop("LOCK 4: the report would print a qid")
        section("LOCK 4 - written once")
        outs = ((tables / OUT_SCORES, sb), (tables / OUT_JSON, jb), (tables / OUT_CSV, cb))
        for p, d in outs:
            if p.exists() and p.read_bytes() != d:
                raise Stop(f"{p.name} already exists with other content; nothing was replaced")
        for p, d in outs:
            say(f"    {sha256_bytes(d)}  tables/{p.name} ({m27.write_once(p, d)})")
        say("")
        say("  STEP 28 COMPLETE. Send this report to Claude.")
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
# --test: step 27b's invented worlds, step 25's table with the number columns, step 27b run first
# ===========================================================================
def _add_numbers(tables: Path, setup27) -> object:
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pq.read_table(str(tables / "step25_evidence.parquet")).to_pydict()
    n = len(t["row"])
    rng = np.random.default_rng(3)
    t["has_num"] = (rng.random(n) < 0.3).tolist()
    t["num_found"] = [bool(h and rng.random() < 0.5) for h in t["has_num"]]
    b = io.BytesIO()
    pq.write_table(pa.table(t), b)
    (tables / "step25_evidence.parquet").write_bytes(b.getvalue())
    rb = json.dumps({"files": {"step25_evidence.parquet": sha256_bytes(b.getvalue())}}).encode()
    (tables / "step25_evidence.json").write_bytes(rb)
    recs = OrderedDict(setup27.records)
    recs["step25_evidence.json"] = (sha256_bytes(rb), ("step25_evidence.parquet",))
    return replace(setup27, records=recs)


def _permuted(b: dict, items: List[dict], frozen, seed: int = 4):
    """The same bundle with its rows in another order (and the items' indices remapped)."""
    n = len(b["keys"])
    perm = np.random.default_rng(seed).permutation(n)
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n)
    b2 = {}
    for k, v in b.items():
        if k == "keys":
            b2[k] = [v[i] for i in perm]
        elif k == "index":
            b2[k] = {key: int(inv[i]) for key, i in v.items()}
        elif isinstance(v, np.ndarray) and v.ndim == 1 and v.size == n:
            b2[k] = v[perm]
        elif isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == n:
            b2[k] = v[:, perm]
        else:
            b2[k] = v
    return b2, [dict(it, index=int(inv[it["index"]])) for it in items], np.asarray(frozen)[perm]


def _fake_hand(prim_keys_fn, permute: bool = False):
    """23g-shaped items on the invented fact rows: 3 strata, 30 wrong answers per model, and
    two frozen answers."""
    def provider(ctx):
        with contextlib.redirect_stdout(io.StringIO()):
            _ok, rows, joined, _l = s23h.load_rows(ctx, s23)
        rng = np.random.default_rng(9)
        out = {}
        for a in ARMS:
            b = s23.build_arm(a, rows, joined)
            wrong = np.flatnonzero(b["cls"] > 0)
            pick = rng.choice(wrong, size=30, replace=False)
            items = []
            for j, i in enumerate(pick):
                h = f"S{j % 3}"
                lab = {1: "L", 2: "I", 3: "C"}.get(int(b["cls"][i]), "X") if rng.random() < 0.8 else "X"
                items.append(dict(index=int(i), label=lab, stratum=h, N=40 + 10 * (j % 3), k=10,
                                  weight=(40 + 10 * (j % 3)) / 10, printed=False))
            frozen = np.full(len(b["keys"]), "", dtype=object)
            frozen[wrong[:2]] = "frozen"
            if permute:
                b, items, frozen = _permuted(b, items, frozen)
            out[a] = {"bundle": b, "items": items, "frozen": frozen}
        return out
    return provider


class _Base(m27._Base):
    def setUp(self):
        super().setUp()
        tables = Path(self.paths.out_dir) / "tables"
        s27 = _add_numbers(tables, self.setup)
        QUIET[0] = m27.QUIET[0] = True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = m27.run_27b(self.paths, s27)
        finally:
            m27.QUIET[0] = False
        assert code == 0, (Path(self.paths.out_dir) / m27.REPORT).read_text()[-2000:]
        self.setup28 = Setup(s27=s27, step27b_tables=OrderedDict(
            (n, t14.file_sha(tables / n)) for n in STEP27B_TABLES), fact_hand=_fake_hand(None), n_boot=60, seed=5)

    def run28(self, setup: Optional[Setup] = None) -> Tuple[int, str]:
        QUIET[0] = True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = run_28(self.paths, setup or self.setup28)
        finally:
            QUIET[0] = False
        return code, (Path(self.paths.out_dir) / REPORT).read_text(encoding="utf-8")

    def stops(self, needle: str, setup: Optional[Setup] = None) -> str:
        code, rep = self.run28(setup)
        self.assertEqual(code, 2, rep[-2000:])
        self.assertIn(needle, rep)
        self.assertFalse((Path(self.paths.out_dir) / "tables" / OUT_JSON).exists())
        return rep


class TestParts(unittest.TestCase):

    def test_pin(self):
        self.assertEqual(lf_sha256(HERE / STEP27B[0]), STEP27B[1])
        self.assertEqual(FEATURES, ("P", "C", "TRE", "TraceDet", "DynHD", "E", "num_found", "has_num"))

    def test_wording(self):
        sup = "supported, >= 5 pts"
        self.assertTrue(wording("not supported", None).startswith("No evidence"))
        self.assertTrue(wording(sup, {"delta CRADLE": {"estimate": -0.01, "reading": "reversed"}})
                        .endswith("on the rule's labels only."))
        self.assertTrue(wording(sup, {"delta CRADLE": {"estimate": 0.03, "reading": "direction only"}})
                        .endswith("trajectory detector."))
        self.assertIn("confirmed on hand labels",
                      wording(sup, {"delta CRADLE": {"estimate": 0.03, "reading": "confirmed on hand labels"}}))

    def test_fit_oof(self):
        """Fold f's score comes from a model fitted on the other folds only: changing fold 0's
        labels leaves fold 0's scores unchanged and changes the others'."""
        rng = np.random.default_rng(1)
        n = 400
        fold = np.arange(n) % K
        traj = rng.normal(size=(5, n))
        y = traj[0] + rng.normal(size=n) > 0
        ev = {c: rng.random(n) for c in ("E", "E_sidx", "E_nodedup", "E_k1", "E_k10", "E_snli", "E_contra", "E_hyp")}
        fs = FitSet("x", [("f", "a", "d", str(i)) for i in range(n)], fold, y, traj, ev,
                    np.vstack([rng.random(n) < 0.5, rng.random(n) < 0.5]).astype(float), y.astype(int))
        a, co = fit_oof(fs, "CRADLE")
        y2 = y.copy()
        y2[fold == 0] = ~y2[fold == 0]
        b, _ = fit_oof(replace(fs, wrong=y2), "CRADLE")
        self.assertTrue(np.array_equal(a[fold == 0], b[fold == 0]))
        self.assertFalse(np.allclose(a[fold != 0], b[fold != 0]))
        self.assertEqual(len(co), K)
        self.assertEqual(features(fs, "CRADLE (S-num)").shape, (n, 6))
        self.assertTrue(np.array_equal(features(fs, "CRADLE (S-idx)")[:, 5], ev["E_sidx"]))
        # by hand for fold 2: standardise on the other folds, fit, predict
        from sklearn.linear_model import LogisticRegression
        X = features(fs, "CRADLE")
        tr, te = fold != 2, fold == 2
        mu, sd = X[tr].mean(0), X[tr].std(0)
        m = LogisticRegression(C=1.0, max_iter=1000).fit((X[tr] - mu) / sd, y[tr])
        self.assertTrue(np.allclose(a[te], m.predict_proba((X[te] - mu) / sd)[:, 1]))


class TestRun(_Base):

    def test_pass(self):
        code, rep = self.run28()
        self.assertEqual(code, 0, rep[-3000:])
        tables = Path(self.paths.out_dir) / "tables"
        doc = json.loads((tables / OUT_JSON).read_text())
        self.assertEqual(list(doc["cells"]), ["fact|llada", "fact|dream", "techqa|llada", "techqa|dream"])
        c = doc["cells"]["techqa|dream"]
        self.assertAlmostEqual(c["h6"]["est"], c["auroc"]["CRADLE"]["locked_in"]["est"]
                               - c["auroc"][c["bar"]]["locked_in"]["est"], places=12)
        holm = s23.holm([doc["cells"][k]["h6"]["p"] for k in doc["cells"]])
        self.assertEqual([round(doc["cells"][k]["h6"]["p_holm"], 12) for k in doc["cells"]],
                         [round(float(x), 12) for x in holm])
        for k, cc in doc["cells"].items():
            self.assertEqual(cc["wording"], wording(cc["h6"]["reading"], cc["hand"]))
            self.assertIn("delta CRADLE", cc["hand"])
        self.assertEqual(len(doc["cells"]["fact|llada"]["hand"]["frozen"]), 2)
        self.assertLess(rep.index("REGISTERED ANALYSIS"), rep.index("S-HYP - "))
        self.assertNotIn("CRADLE (S-hyp)", rep[:rep.index("S-HYP - ")])
        rows = list(csv.DictReader(io.StringIO((tables / OUT_CSV).read_text())))
        self.assertTrue(all(r["analysis"] == "S-hyp" for r in rows if "S-hyp" in r["detector"]))
        self.assertTrue(all("S-hyp" in r["detector"] for r in rows if r["analysis"] == "S-hyp"))
        sc = list(csv.DictReader(io.StringIO((tables / OUT_SCORES).read_text())))
        self.assertEqual(len(sc), len(m27.read_evidence(tables, self.setup28.s27)[0]))
        self.assertIsNone(QID_RE.search(rep))
        self.check_scores_by_hand(sc)
        for k, cc in doc["cells"].items():
            h = cc["hand"]
            for d in ("CRADLE", "E", "CRADLE (S-hyp)"):
                self.assertAlmostEqual(h[f"delta {d}"]["estimate"], h[d]["L"] - h["bar"]["L"], places=12)
        self.assertTrue(any(doc["cells"][k]["auroc"][v]["locked_in"]["est"] != doc["cells"][k]["auroc"]["CRADLE"]["locked_in"]["est"]
                            for k in doc["cells"] for v in SENS))
        code2, rep2 = self.run28()
        self.assertEqual(code2, 0)
        self.assertIn("(unchanged)", rep2)

    def check_scores_by_hand(self, sc):
        """CRADLE's score of the LLaDA TriviaQA answers: refit by hand from the certified columns."""
        from sklearn.linear_model import LogisticRegression
        import pyarrow.parquet as pq
        tables = Path(self.paths.out_dir) / "tables"
        t = pq.read_table(str(tables / "step25_evidence.parquet")).to_pydict()
        ev = {(s, a, d, q): (e, nf, hn) for s, a, d, q, e, nf, hn in
              zip(t["set"], t["arm"], t["dataset"], t["qid"], t["E"], t["num_found"], t["has_num"])}
        with contextlib.redirect_stdout(io.StringIO()):
            _ok, rows, joined, _l = s23h.load_rows(self.setup28.s27.t14.fact_ctx(), s23)
        keys = [k for k in rows if k[0] == "llada" and k[1] == "triviaqa"]
        X = np.asarray([[joined[k][d] for d in TRAJ] + [ev[("fact",) + k][0], float(ev[("fact",) + k][1]),
                                                        float(ev[("fact",) + k][2])] for k in keys])
        y = np.asarray([not rows[k]["correct"] for k in keys]).astype(int)
        fold = np.asarray([int(joined[k]["fold"]) for k in keys])
        got = {(r["set"], r["arm"], r["dataset"], r["qid"]): float(r["CRADLE"]) for r in sc}
        for f in range(K):
            tr, te = fold != f, fold == f
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd = np.where(sd > 0, sd, 1.0)
            p = LogisticRegression(C=1.0, max_iter=1000).fit((X[tr] - mu) / sd, y[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
            for k, v in zip([k for k, m in zip(keys, te) if m], p):
                self.assertAlmostEqual(got[("fact",) + k], v, places=12)

    def test_hand_order(self):
        """23h's bundle in another row order gives the same hand-label results."""
        code, _ = self.run28()
        self.assertEqual(code, 0)
        tables = Path(self.paths.out_dir) / "tables"
        a = json.loads((tables / OUT_JSON).read_text())
        for n in (OUT_JSON, OUT_CSV, OUT_SCORES):
            (tables / n).unlink()
        code, rep = self.run28(replace(self.setup28, fact_hand=_fake_hand(None, permute=True)))
        self.assertEqual(code, 0, rep[-2000:])
        b = json.loads((tables / OUT_JSON).read_text())
        for arm in ARMS:     # the point values (the bootstrap draws follow the row order)
            ha, hb = a["cells"][f"fact|{arm}"]["hand"], b["cells"][f"fact|{arm}"]["hand"]
            for d in ("bar", "CRADLE", "E", "CRADLE (S-hyp)"):
                self.assertAlmostEqual(ha[d]["L"], hb[d]["L"], places=12)
            for d in ("CRADLE", "E", "CRADLE (S-hyp)"):
                self.assertAlmostEqual(ha[f"delta {d}"]["estimate"], hb[f"delta {d}"]["estimate"], places=12)
            self.assertEqual(ha["frozen"], hb["frozen"])

    def test_write_once_all(self):
        p = Path(self.paths.out_dir) / "tables" / OUT_CSV
        p.write_bytes(b"other")
        self.stops("already exists with other content")
        self.assertFalse((Path(self.paths.out_dir) / "tables" / OUT_SCORES).exists())

    def test_27b_pin(self):
        self.stops("is not step 27b's table", replace(self.setup28, step27b_tables=OrderedDict(
            (n, "0" * 64) for n in STEP27B_TABLES)))

    def test_regression(self):
        orig = m27.delta

        def bent(res, k1, k2, s=S_L):
            d = orig(res, k1, k2, s)
            return dict(d, est=d["est"] + 1e-6) if (k1, k2) == (1, 0) else d
        with mock.patch.object(m27, "delta", bent):
            self.stops("step 27b's H6e is not recomputed exactly")

    def test_mode_leak(self):
        orig = fit_oof

        def leaky(fs, variant, wrong=None):
            s, co = orig(fs, variant, wrong)
            return s + 1e-3 * fs.cls, co
        with mock.patch(f"{__name__}.fit_oof", leaky):
            self.stops("scores change when the modes are shuffled")

    def test_hand_rows_mismatch(self):
        base = self.setup28.fact_hand

        def bad(ctx):
            out = base(ctx)
            b = dict(out["llada"]["bundle"])
            b["keys"] = b["keys"][1:]
            out["llada"] = dict(out["llada"], bundle=b)
            return out
        self.stops("23h's rows are not step 27b's fact-QA cell", replace(self.setup28, fact_hand=bad))

    def test_hand_lock(self):
        def fail(ctx):
            raise Stop("23h's LOCKs 1-3 (the fact-QA hand labels) do not pass: x")
        self.stops("23h's LOCKs 1-3", replace(self.setup28, fact_hand=fail))

    def test_write_once(self):
        p = Path(self.paths.out_dir) / "tables" / OUT_SCORES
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
    ap = argparse.ArgumentParser(description="Step 28 - CRADLE, the fusion, and H6")
    ap.add_argument("--test", action="store_true")
    if ap.parse_args(argv).test:
        return run_tests()
    return run_28()


if __name__ == "__main__":
    sys.exit(main())
