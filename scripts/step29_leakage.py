"""
TRIAGE - Step 29: the leakage LOCK (Phase H; touches Phase T).

Design: claude/step29-design.md (approved by Ankur 2026-11-27, 29.D1 = (A)); the method is
claude/step24a-preregistration.md section 7, with amendment A2 (section 14, made after step 28's
results and before this step ran).

    python scripts\\step29_leakage.py --test
    modal run --detach modal_app.py::run_cpu --script step29_leakage.py
    modal volume get --force triage-outputs step29_leakage.txt .

TEST 1 (24a 7, unchanged): within each fold's training rows, the wrong / correct labels are
  shuffled and CRADLE is refitted (step 28's code). Its AUROC on the true labels (all wrong vs
  correct) must lie in [0.45, 0.55] for every model x dataset (TriviaQA, HotpotQA,
  CommonsenseQA, techqa): 8 values.
TEST 2 (amendment A2): E, num_found and has_num are permuted together among the answers of each
  stratum (dataset x fold; techqa domain x fold) and CRADLE is refitted. On every H6 cell,
  AUROC_L(CRADLE, permuted) - AUROC_L(trajectory-only fusion) must have a 95% interval holding 0.
  The trajectory-only fusion is step 28's fusion with the five trajectory features only.
ORIGINAL COMPARISON (24a 7 as registered, reported, labelled; not the LOCK under A2):
  AUROC_L(CRADLE, permuted) - AUROC_L(bar), 95% interval holding 0 on every cell.
DESCRIPTIVE: the evidence's contribution, AUROC(CRADLE) - AUROC(trajectory-only fusion), per
  cell, on locked-in and on all wrong answers.

LOCKs
  1 inputs      step 28's (pinned): step 27b's readers and tables; step 28's three tables on
                their sha256
  2 the draws   shuffles stay within each fold's training rows (class counts kept); permutations
                stay within their strata (each stratum's values kept as a multiset)
  3 regression  CRADLE refitted = step 28's scores exactly; step 28's H6 recomputed exactly
  4 LEAKAGE     tests 1 and 2: PASS, or FAIL (then steps 30 and 31 wait until it is explained)
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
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

STEP28 = ("step28_cradle.py", "b07eb60f69f2c5ca57dd4e30100b000b86d738e751dc2fba39c0999cbdb16906")
STEP28_TABLES = OrderedDict([
    ("step28_cradle_scores.csv", "a79d315381aae0221f6db0f2bb89cdafc5f5d68ca560fbb4dc2f0fa45fcf45ae"),
    ("step28_cradle.json", "0fa62046e9e56ff7f76d3b27e6cd1bbd6aec1ddf958f57c9919d97021b928b96"),
    ("step28_cradle.csv", "8fb1a68dcafaae8dba31c918ffb33d7783210318d0a62bad3ce32b3737e9fb27")])


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; step 29 imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"Step 29 must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    saved = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod


m28 = load_pinned("step28_for_29", HERE / STEP28[0], STEP28[1])
m27, t14, s23, s23h = m28.m27, m28.t14, m28.s23, m28.s23h
from src import config  # noqa: E402

STEP = "29"
DESIGN = "claude/step29-design.md (approved 2026-11-27, 29.D1 = (A)); 24a 7 with amendment A2 (24a 14)"
FORMAT = "triage-step29/1"
ARMS, ARM, TRAJ, SETS, S_L, K = m28.ARMS, m28.ARM, m28.TRAJ, m28.SETS, m28.S_L, m28.K
BAND = (0.45, 0.55)
SEED_OFFSET = 29
EVIDENCE = ("E", "num_found", "has_num")
REPORT = "step29_leakage.txt"
OUT_JSON, OUT_CSV = "step29_leakage.json", "step29_leakage.csv"
GET_CMD = f"modal volume get --force triage-outputs {REPORT} ."
pct, dpct, iv, sha256_bytes = m28.pct, m28.dpct, m28.iv, m28.sha256_bytes

_lines: List[str] = []
QUIET = [False]


class Stop(RuntimeError):
    pass


STOPS = (Stop, m28.Stop, m27.Stop, t14.Stop)


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


def section(title: str, char: str = "-") -> None:
    say("")
    say(char * 78)
    say(f"  {title}")
    say(char * 78)


@dataclass
class Setup:
    s28: object = field(default_factory=lambda: m28.Setup())
    step28_tables: Dict[str, str] = field(default_factory=lambda: OrderedDict(STEP28_TABLES))
    seed: int = config.SEED + SEED_OFFSET


# ===========================================================================
# Fitting with given training labels (step 28's model, standardisation and folds)
# ===========================================================================
def oof(fs, X: np.ndarray, train_labels: Callable[[int, np.ndarray], np.ndarray]) -> np.ndarray:
    """Out-of-fold P(wrong): fold f scored by a model fitted on the other folds with the labels
    train_labels(f, training row indices) gives. With the true labels this is step 28's fit_oof."""
    from sklearn.linear_model import LogisticRegression
    out = np.full(len(fs.keys), np.nan)
    for f in range(K):
        te, tr = fs.fold == f, np.flatnonzero(fs.fold != f)
        if not te.any():
            continue
        y = np.asarray(train_labels(f, tr)).astype(int)
        if len(np.unique(y)) < 2:
            raise Stop(f"{fs.name}: fold {f}'s training labels hold one class only")
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        m = LogisticRegression(C=m28.C_REG, penalty="l2", solver="lbfgs", max_iter=1000)
        m.fit((X[tr] - mu) / sd, y)
        out[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
    if not np.isfinite(out).all():
        raise Stop(f"{fs.name}: an answer was not scored")
    return out


def traj_X(fs) -> np.ndarray:
    return np.asarray(fs.traj, dtype=float).T


def shuffled_labels(fs, rng) -> Tuple[Callable, List[str]]:
    """Test 1: each fold's training labels, shuffled among its training rows."""
    cache, problems = {}, []
    for f in range(K):
        tr = np.flatnonzero(fs.fold != f)
        y = fs.wrong[tr].copy()
        rng.shuffle(y)
        if y.sum() != fs.wrong[tr].sum():
            problems.append(f"{fs.name}: a shuffle changed the class counts")
        cache[f] = y
    return (lambda f, tr: cache[f]), problems


def strata_of(fs) -> np.ndarray:
    """Test 2's strata: fold within a fact-QA dataset; domain x fold for techqa."""
    if fs.name.startswith("techqa"):
        dom = np.asarray([k[2] for k in fs.keys])
        return np.asarray([f"{d}|{f}" for d, f in zip(dom, fs.fold)])
    return np.asarray([str(f) for f in fs.fold])


def permuted(fs, rng) -> Tuple[object, List[str]]:
    """Test 2: E, num_found and has_num permuted together within each stratum."""
    st = strata_of(fs)
    perm = np.arange(len(fs.keys))
    for s in sorted(set(st.tolist())):
        idx = np.flatnonzero(st == s)
        perm[idx] = idx[rng.permutation(idx.size)]
    ev = dict(fs.ev)
    ev["E"] = fs.ev["E"][perm]
    num = fs.num[:, perm]
    problems = []
    for s in sorted(set(st.tolist())):
        idx = st == s
        if not np.array_equal(np.sort(ev["E"][idx]), np.sort(fs.ev["E"][idx])):
            problems.append(f"{fs.name}: a permutation left its stratum")
    if np.array_equal(perm, np.arange(len(perm))):
        problems.append(f"{fs.name}: the permutation changed nothing")
    return replace(fs, ev=ev, num=num), problems


# ===========================================================================
# Evaluation
# ===========================================================================
def engine(cell, names: Sequence[str]):
    scores = np.vstack([cell.ev[d] if d in cell.ev and d not in m27.REG.values() else m28.column(cell, d)
                        for d in names])
    if not np.isfinite(scores).all():
        raise Stop(f"{cell.arm} {cell.name}: a score is missing")
    ranks = np.vstack([s23.dense_ranks(s) for s in scores])
    idx = np.arange(len(cell.keys))
    return s23.PairEngine(ranks, idx, cell.cls, cell.base, cell.group, len(s23.CLASS))


def put(cell, scores: Dict[tuple, Dict[str, float]], names: Sequence[str]) -> None:
    for n in names:
        cell.ev[n] = np.asarray([scores[k][n] for k in cell.keys], dtype=float)


T1, PERM, TRAJF = "CRADLE (labels shuffled)", "CRADLE (evidence permuted)", "trajectory-only fusion"


def run_29(paths=None, setup: Optional[Setup] = None) -> int:
    paths, setup = paths or t14.Paths(), setup or Setup()
    s28 = setup.s28
    s27 = replace(s28.s27, n_boot=s28.n_boot, seed=s28.seed)
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - step 29: the leakage LOCK (Phase H; touches Phase T)")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC; Python {sys.version.split()[0]}, numpy {np.__version__}")
    say("=" * 78)
    say(f"  Design: {DESIGN}")
    say("  Amendment A2 (24a section 14) was made after step 28's results and before this step ran: test 2's")
    say("  LOCK compares against the trajectory-only fusion; 24a's original comparison is reported, labelled.")
    say(f"  Code: step 28 {STEP28[1][:12]}... imported (= its pin); this script {lf_sha256(Path(__file__))[:16]}...")
    say(f"  {s28.n_boot:,} bootstrap resamples, seed {s28.seed}; shuffles and permutations seed {setup.seed}.")
    code = 2
    try:
        tables = Path(paths.out_dir) / "tables"
        section("LOCK 1 - the inputs")
        for name, pin in setup.step28_tables.items():
            if not (tables / name).exists() or t14.file_sha(tables / name) != pin:
                raise Stop(f"{name} is not step 28's table (its pin)")
            say(f"    {name:<34}{pin[:16]}...")
        doc28 = json.loads((tables / "step28_cradle.json").read_text(encoding="utf-8"))
        with open(tables / "step28_cradle_scores.csv", encoding="utf-8", newline="") as fh:
            sc28 = {(r["set"], r["arm"], r["dataset"], r["qid"]): float(r["CRADLE"]) for r in csv.DictReader(fh)}
        m28.check_27b(tables, s28)
        evid, shas = m27.read_evidence(tables, s27)
        nums = m28.read_numbers(tables)
        prim, csqa, _lf = m27.fact_cells(s27, evid)
        tq, _other, arms, _labels, _lt = m27.techqa_cells(s27, evid, paths)
        sets = m28.fit_sets(prim, csqa, arms, evid, nums)
        say(f"    step 28's readers: {len(sets)} fit sets, {sum(len(f.keys) for f in sets):,} answers")
        say("    PASS")

        section("LOCK 3 - regression: step 28 refitted")
        scores: Dict[tuple, Dict[str, float]] = {}
        for fs in sets:
            s, _co = m28.fit_oof(fs, "CRADLE")
            for k, x in zip(fs.keys, s):
                if repr(float(x)) != repr(sc28[k]):
                    raise Stop("CRADLE refitted is not step 28's score")
                scores.setdefault(k, {})["CRADLE"] = float(x)
        for arm in ARMS:
            for cn, cell in (("fact", prim[arm]), ("techqa", tq[arm])):
                put(cell, scores, ["CRADLE"])
                d = m27.delta(m27.run_engine(engine(cell, [cell.bar, "CRADLE"]), s27), 1, 0)
                if not s23h._exact(d["est"], doc28["cells"][f"{cn}|{arm}"]["h6"]["est"]):
                    raise Stop(f"{cn} {arm}: step 28's H6 is not recomputed exactly")
        say("    CRADLE's out-of-fold scores = step 28's, every answer, bit for bit; H6 recomputed exactly")
        say("    PASS")

        section("LOCK 2 - the draws")
        rng = np.random.default_rng(setup.seed)
        problems: List[str] = []
        for fs in sets:
            lab, p1 = shuffled_labels(fs, rng)
            problems += p1
            s1 = oof(fs, m28.features(fs, "CRADLE"), lab)
            fp, p2 = permuted(fs, rng)
            problems += p2
            s2 = oof(fp, m28.features(fp, "CRADLE"), lambda f, tr: fp.wrong[tr])
            s3 = oof(fs, traj_X(fs), lambda f, tr: fs.wrong[tr])
            for k, a, b, c in zip(fs.keys, s1, s2, s3):
                scores[k].update({T1: float(a), PERM: float(b), TRAJF: float(c)})
        if problems:
            raise Stop("; ".join(problems[:4]))
        say("    every shuffle stays within one fold's training rows (class counts kept); every permutation")
        say("    stays within its stratum (dataset x fold; techqa domain x fold), E and the number features together")
        say("    PASS")

        # ---- test 1 -----------------------------------------------------------
        t1 = OrderedDict()
        full = {}
        for arm in ARMS:
            a = arms[arm]
            keys = [("techqa", arm) + tuple(k) for k in a.keys]
            full[arm] = m27.Cell("techqa all", arm, keys, a.cls, a.domain * K + a.fold, a.domain, list(t14.DATASETS),
                                 a.lenient, a.tercile, a.scores[:len(TRAJ)], m27.evidence_arrays(keys, evid), "")
        for arm in ARMS:
            for cell, groups in ((prim[arm], True), (csqa[arm], False), (full[arm], False)):
                put(cell, scores, [T1])
                res = m27.run_engine(engine(cell, [T1]), s27)
                if groups:
                    gp, gr = res["groups"]
                    for gi, g in enumerate(cell.group_names):
                        lo, hi, _u = s23h.interval(gr[:, 0, 0, gi])
                        t1[f"{arm}|{g}"] = {"auroc": float(gp[0, 0, gi]), "lo": lo, "hi": hi}
                else:
                    v = m27.auc(res, 0, 0)
                    t1[f"{arm}|{'commonsenseqa' if cell.name == 'csqa' else 'techqa'}"] = {
                        "auroc": v["est"], "lo": v["lo"], "hi": v["hi"]}
        for v in t1.values():
            v["pass"] = bool(BAND[0] <= v["auroc"] <= BAND[1])
        t1_pass = all(v["pass"] for v in t1.values())

        # ---- test 2, the original comparison, the evidence's contribution ----------
        t2 = OrderedDict()
        for arm in ARMS:
            for cn, cell in (("fact", prim[arm]), ("techqa", tq[arm])):
                put(cell, scores, [PERM, TRAJF, "CRADLE"])
                names = [cell.bar, "CRADLE", PERM, TRAJF]
                res = m27.run_engine(engine(cell, names), s27)
                a2 = m27.delta(res, 2, 3)
                orig = m27.delta(res, 2, 0)
                contrib = m27.delta(res, 1, 3)
                contrib_all = m27.delta(res, 1, 3, 0)
                t2[f"{cn}|{arm}"] = OrderedDict([
                    ("auroc_L", OrderedDict((d, m27.auc(res, k, S_L)["est"]) for k, d in enumerate(names))),
                    ("A2", dict(a2, passes=bool(a2["lo"] <= 0 <= a2["hi"]), side=side(a2))),
                    ("original", dict(orig, holds_zero=bool(orig["lo"] <= 0 <= orig["hi"]))),
                    ("contribution_locked_in", contrib), ("contribution_all_wrong", contrib_all)])
        t2_pass = all(v["A2"]["passes"] for v in t2.values())
        lock = "PASS" if (t1_pass and t2_pass) else "FAIL"

        section("TEST 1 (24a 7, unchanged) - labels shuffled within each fold's training rows")
        say(f"    CRADLE's AUROC (all wrong vs correct, true labels) must lie in [{BAND[0]:.2f}, {BAND[1]:.2f}]")
        for k, v in t1.items():
            arm, ds = k.split("|")
            say(f"    {ARM[arm]:<6}{ds:<16}{pct(v['auroc'])} {iv(v['lo'], v['hi'])}  {'pass' if v['pass'] else 'FAIL'}")
        say(f"    TEST 1: {'PASS' if t1_pass else 'FAIL'}")
        section("TEST 2 (amendment A2, the LOCK) - evidence permuted within strata, vs trajectory-only fusion")
        say(f"    {'cell':<22}{'perm CRADLE L':>14}{'traj fusion L':>15}{'delta':>8}  {'95% CI':<16}result")
        for k, v in t2.items():
            cn, arm = k.split("|")
            a = v["A2"]
            say(f"    {cn + ', ' + ARM[arm]:<22}{pct(v['auroc_L'][PERM]):>14}{pct(v['auroc_L'][TRAJF]):>15}"
                f"{dpct(a['est']):>8}  {iv(a['lo'], a['hi'], True):<16}{'pass' if a['passes'] else 'FAIL'} ({a['side']})")
        say(f"    TEST 2: {'PASS' if t2_pass else 'FAIL'}")
        section("ORIGINAL COMPARISON (24a 7 as registered) - permuted CRADLE vs the bar; not the LOCK under A2")
        for k, v in t2.items():
            cn, arm = k.split("|")
            o = v["original"]
            say(f"    {cn + ', ' + ARM[arm]:<22}perm CRADLE {pct(v['auroc_L'][PERM])} - bar {pct(v['auroc_L'][v_bar(v)])} = "
                f"{dpct(o['est']).strip()} {iv(o['lo'], o['hi'], True)}: "
                f"{'holds 0 (would pass)' if o['holds_zero'] else 'excludes 0 (would fail as registered)'}")
        section("DESCRIPTIVE - the evidence's contribution: CRADLE - trajectory-only fusion")
        say(f"    {'cell':<22}{'CRADLE L':>9}{'traj L':>8}{'locked_in delta':>17}  {'95% CI':<16}{'all wrong delta':>16}  95% CI")
        for k, v in t2.items():
            cn, arm = k.split("|")
            c, ca = v["contribution_locked_in"], v["contribution_all_wrong"]
            say(f"    {cn + ', ' + ARM[arm]:<22}{pct(v['auroc_L']['CRADLE']):>9}{pct(v['auroc_L'][TRAJF]):>8}"
                f"{dpct(c['est']):>17}  {iv(c['lo'], c['hi'], True):<16}{dpct(ca['est']):>16}  {iv(ca['lo'], ca['hi'], True)}")
        section("THE LEAKAGE LOCK", "=")
        say(f"    test 1 {'PASS' if t1_pass else 'FAIL'}, test 2 (A2) {'PASS' if t2_pass else 'FAIL'}  ->  LEAKAGE LOCK {lock}")
        if lock == "PASS":
            say("    Step 28's wording stands (no longer provisional on leakage); steps 30 and 31 may run.")
        else:
            say("    24a 8 rule 4: no CRADLE sentence is written, and steps 30-31 wait, until the cause is found")
            say("    and fixed by a recorded amendment.")
        section("PHASE T (Ankur's rule: flagged)")
        say("    - techqa uses T12's folds and the certified techqa inputs (through step 28). Nothing in")
        say("      Phase T is written. A6: AUROCs, counts and digests only.")
        doc = OrderedDict([("format", FORMAT), ("step", STEP), ("design", DESIGN), ("seed", setup.seed),
                           ("inputs", OrderedDict(list(shas.items()) + list(setup.step28_tables.items()))),
                           ("test1", t1), ("test1_pass", t1_pass), ("test2", t2), ("test2_pass", t2_pass),
                           ("lock", lock)])
        jb = (json.dumps(m27.strip(doc), indent=1) + "\n").encode("utf-8")
        rows = []
        for k, v in t1.items():
            rows.append(dict(analysis="test 1", key=k, quantity="AUROC all wrong", estimate=v["auroc"], ci_lo=v["lo"],
                             ci_hi=v["hi"], result="pass" if v["pass"] else "FAIL"))
        for k, v in t2.items():
            for name, q, r in (("A2", "perm CRADLE - trajectory fusion, L", "pass" if v["A2"]["passes"] else "FAIL"),
                               ("original", "perm CRADLE - bar, L (24a as registered)",
                                "holds 0" if v["original"]["holds_zero"] else "excludes 0"),
                               ("contribution_locked_in", "CRADLE - trajectory fusion, L", ""),
                               ("contribution_all_wrong", "CRADLE - trajectory fusion, all wrong", "")):
                x = v[name]
                rows.append(dict(analysis="test 2 (A2)" if name == "A2" else ("original comparison" if name == "original"
                                                                             else "descriptive"),
                                 key=k, quantity=q, estimate=x["est"], ci_lo=x["lo"], ci_hi=x["hi"], result=r))
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=["analysis", "key", "quantity", "estimate", "ci_lo", "ci_hi", "result"],
                           lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
        cb = buf.getvalue().encode("utf-8")
        if m28.QID_RE.search("\n".join(_lines)):
            raise Stop("the report would print a qid")
        section("WRITTEN (once)")
        outs = ((tables / OUT_JSON, jb), (tables / OUT_CSV, cb))
        for p, d in outs:
            if p.exists() and p.read_bytes() != d:
                raise Stop(f"{p.name} already exists with other content; nothing was replaced")
        for p, d in outs:
            say(f"    {sha256_bytes(d)}  tables/{p.name} ({m27.write_once(p, d)})")
        say("")
        say(f"  STEP 29 COMPLETE - LEAKAGE LOCK {lock}. Send this report to Claude.")
        code = 0 if lock == "PASS" else 1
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


def side(d: dict) -> str:
    """Where the interval lies: a leak would push it above 0; noise features can push it below."""
    if d["lo"] > 0:
        return "above 0: permuted evidence helps (leakage-like)"
    if d["hi"] < 0:
        return "below 0: permuted evidence hurts (noise features), not a leak"
    return "holds 0"


def v_bar(v: dict) -> str:
    return next(iter(v["auroc_L"]))


# ===========================================================================
# --test: step 28's worlds, after step 28 ran
# ===========================================================================
class _Base(m28._Base):
    def setUp(self):
        super().setUp()
        code, rep = self.run28()
        assert code == 0, rep[-2000:]
        tables = Path(self.paths.out_dir) / "tables"
        self.setup29 = Setup(s28=self.setup28, step28_tables=OrderedDict(
            (n, t14.file_sha(tables / n)) for n in STEP28_TABLES), seed=7)

    def run29(self, setup: Optional[Setup] = None) -> Tuple[int, str]:
        QUIET[0] = True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = run_29(self.paths, setup or self.setup29)
        finally:
            QUIET[0] = False
        return code, (Path(self.paths.out_dir) / REPORT).read_text(encoding="utf-8")

    def stops(self, needle: str, setup: Optional[Setup] = None) -> str:
        code, rep = self.run29(setup)
        self.assertEqual(code, 2, rep[-2000:])
        self.assertIn(needle, rep)
        self.assertFalse((Path(self.paths.out_dir) / "tables" / OUT_JSON).exists())
        return rep


class TestParts(unittest.TestCase):

    def test_pin(self):
        self.assertEqual(lf_sha256(HERE / STEP28[0]), STEP28[1])
        self.assertEqual(BAND, (0.45, 0.55))

    def _fs(self, n=500, seed=1):
        rng = np.random.default_rng(seed)
        traj = rng.normal(size=(5, n))
        y = traj[0] + rng.normal(size=n) > 0
        ev = {c: rng.random(n) for c in ("E", "E_sidx", "E_nodedup", "E_k1", "E_k10", "E_snli", "E_contra", "E_hyp")}
        keys = [("techqa", "llada", f"techqa_d{i % 3}", f"q{i}") for i in range(n)]
        return m28.FitSet("techqa|llada", keys, np.arange(n) % K, y, traj, ev,
                          np.vstack([rng.random(n) < 0.5, rng.random(n) < 0.5]).astype(float), y.astype(int))

    def test_oof_matches_step28(self):
        fs = self._fs()
        a, _ = m28.fit_oof(fs, "CRADLE")
        b = oof(fs, m28.features(fs, "CRADLE"), lambda f, tr: fs.wrong[tr])
        self.assertTrue(np.array_equal(a, b))

    def test_draws(self):
        fs = self._fs()
        rng = np.random.default_rng(3)
        lab, probs = shuffled_labels(fs, rng)
        self.assertFalse(probs)
        for f in range(K):
            tr = np.flatnonzero(fs.fold != f)
            self.assertEqual(int(lab(f, tr).sum()), int(fs.wrong[tr].sum()))
            self.assertFalse(np.array_equal(lab(f, tr), fs.wrong[tr]))
        fp, probs = permuted(fs, rng)
        self.assertFalse(probs)
        st = strata_of(fs)
        self.assertEqual(len(set(st.tolist())), 15)              # 3 domains x 5 folds
        for s in set(st.tolist()):
            m = st == s
            self.assertTrue(np.array_equal(np.sort(fp.ev["E"][m]), np.sort(fs.ev["E"][m])))
        # E and the number features move together, row for row
        pos = {float(e): i for i, e in enumerate(fs.ev["E"])}
        src = np.asarray([pos[float(e)] for e in fp.ev["E"]])
        self.assertTrue(np.array_equal(fp.num, fs.num[:, src]))
        self.assertTrue(np.array_equal(fp.traj, fs.traj))

    def test_shuffled_is_near_chance(self):
        from src import evaluate as sev
        fs = self._fs(2000, seed=4)
        lab, _ = shuffled_labels(fs, np.random.default_rng(5))
        s = oof(fs, m28.features(fs, "CRADLE"), lab)
        a = sev.auroc(s[fs.wrong], s[~fs.wrong])
        self.assertTrue(0.44 <= a <= 0.56, a)
        t = oof(fs, m28.features(fs, "CRADLE"), lambda f, tr: fs.wrong[tr])
        self.assertGreater(sev.auroc(t[fs.wrong], t[~fs.wrong]), 0.7)


class TestRun(_Base):

    def test_pass(self):
        code, rep = self.run29()
        tables = Path(self.paths.out_dir) / "tables"
        self.assertIn(code, (0, 1), rep[-3000:])
        doc = json.loads((tables / OUT_JSON).read_text())
        self.assertEqual(len(doc["test1"]), 8)
        self.assertEqual(list(doc["test2"]), ["fact|llada", "techqa|llada", "fact|dream", "techqa|dream"])
        for k, v in doc["test2"].items():
            L = v["auroc_L"]
            self.assertAlmostEqual(v["A2"]["est"], L[PERM] - L[TRAJF], places=12)
            self.assertAlmostEqual(v["original"]["est"], L[PERM] - L[next(iter(L))], places=12)
            self.assertAlmostEqual(v["contribution_locked_in"]["est"], L["CRADLE"] - L[TRAJF], places=12)
            self.assertEqual(v["A2"]["passes"], v["A2"]["lo"] <= 0 <= v["A2"]["hi"])
            self.assertEqual(v["original"]["holds_zero"], v["original"]["lo"] <= 0 <= v["original"]["hi"])
        self.assertEqual(doc["lock"], "PASS" if (doc["test1_pass"] and doc["test2_pass"]) else "FAIL")
        self.assertEqual(code, 0 if doc["lock"] == "PASS" else 1)
        self.assertLess(rep.index("TEST 2 (amendment A2"), rep.index("ORIGINAL COMPARISON (24a 7 as registered)"))
        self.assertIn("not the LOCK under A2", rep)
        for v in doc["test2"].values():
            a = v["A2"]
            want = "holds 0" if a["lo"] <= 0 <= a["hi"] else ("above" if a["lo"] > 0 else "below")
            self.assertTrue(a["side"].startswith(want))
        self.check_test1(doc)
        code2, rep2 = self.run29()
        self.assertIn("(unchanged)", rep2)

    def check_test1(self, doc):
        """Test 1's 8 cells, each a proper AUROC, and its reading = the band."""
        self.assertTrue(all(0.0 <= v["auroc"] <= 1.0 for v in doc["test1"].values()))
        self.assertEqual(sorted(doc["test1"]), sorted(f"{a}|{d}" for a in ARMS
                                                      for d in ("triviaqa", "hotpotqa", "commonsenseqa", "techqa")))
        for v in doc["test1"].values():
            self.assertEqual(v["pass"], BAND[0] <= v["auroc"] <= BAND[1])
        self.assertEqual(doc["test1_pass"], all(v["pass"] for v in doc["test1"].values()))

    def test_leak_fails_lock(self):
        """A leaking fit (the test fold's own labels in training) puts test 1 out of its band."""
        orig = oof

        def leaky(fs, X, train_labels):
            if np.array_equal(X, traj_X(fs)):
                return orig(fs, X, train_labels)
            return np.where(fs.wrong, 0.9, 0.1) + 1e-3 * np.arange(len(fs.keys)) / len(fs.keys)
        with mock.patch(f"{__name__}.oof", leaky):
            code, rep = self.run29()
        self.assertEqual(code, 1, rep[-2000:])
        self.assertIn("LEAKAGE LOCK FAIL", rep)
        self.assertIn("TEST 1: FAIL", rep)

    def test_evidence_leak_fails_test2(self):
        orig = permuted

        def no_perm(fs, rng):
            fp, _ = orig(fs, rng)
            return fs, []                       # the 'permuted' evidence is the real one
        with mock.patch(f"{__name__}.permuted", no_perm), mock.patch(f"{__name__}.BAND", (0.0, 1.0)):
            code, rep = self.run29()
        self.assertEqual(code, 1, rep[-2000:])
        self.assertIn("TEST 1: PASS", rep)
        self.assertIn("TEST 2: FAIL", rep)
        self.assertIn("LEAKAGE LOCK FAIL", rep)

    def test_step28_pin(self):
        self.stops("is not step 28's table", replace(self.setup29, step28_tables=OrderedDict(
            (n, "0" * 64) for n in STEP28_TABLES)))

    def test_regression(self):
        p = Path(self.paths.out_dir) / "tables" / "step28_cradle_scores.csv"
        rows = p.read_text().splitlines()
        parts = rows[1].split(",")
        parts[4] = repr(float(parts[4]) + 1e-9)
        rows[1] = ",".join(parts)
        p.write_text("\n".join(rows) + "\n")
        self.stops("CRADLE refitted is not step 28's score", replace(self.setup29, step28_tables=OrderedDict(
            [(n, t14.file_sha(Path(self.paths.out_dir) / "tables" / n)) for n in STEP28_TABLES])))

    def test_draw_check(self):
        with mock.patch(f"{__name__}.permuted", lambda fs, rng: (fs, ["x: a permutation left its stratum"])):
            self.stops("a permutation left its stratum")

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
    ap = argparse.ArgumentParser(description="Step 29 - the leakage LOCK")
    ap.add_argument("--test", action="store_true")
    if ap.parse_args(argv).test:
        return run_tests()
    return run_29()


if __name__ == "__main__":
    sys.exit(main())
