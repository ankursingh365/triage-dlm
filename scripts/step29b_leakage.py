"""
TRIAGE - Step 29b: the leakage LOCK under amendment A3 (Phase H; touches Phase T).

Amendment A3 (claude/step24a-preregistration.md section 15, approved by Ankur 2026-11-27, made
after step 29's result): test 1 averages over R = 50 independent label shuffles, because one
shuffle's AUROC varies with the random direction of the noise fit far beyond its bootstrap
interval (SD about 0.047; claude/phase-h-progress.md, 29-2). Test 2 (amendment A2) is
unchanged and recomputed exactly.

    python scripts\\step29b_leakage.py --test
    modal run --detach modal_app.py::run_cpu --script step29b_leakage.py
    modal volume get --force triage-outputs step29b_leakage.txt .

TEST 1 (A3): for r = 1..50, each fold's training labels are shuffled (seed config.SEED + 29000 +
  r) and CRADLE is refitted as in step 28. Per model x dataset (8 cells), the MEAN over the 50
  draws of CRADLE's AUROC (all wrong vs correct, true labels, pairs within the strata) must lie in
  [0.45, 0.55]. Reported: mean, SD, min, max, the share of draws above 0.55, and step 29's single
  shuffle as "24a section 7 as registered (one shuffle)".
TEST 2 (A2, unchanged): step 29's draws replayed with its seed; its four deltas must equal step 29's
  table exactly; the reading is step 29's.

LOCKs: 1 inputs (step 29's code and tables on their pins, through it steps 28 and 27b); 2 the
draws (each shuffle within one fold's training rows, class counts kept); 3 regression (CRADLE =
step 28's scores; test 2 = step 29's exactly; this step's point AUROC = the bootstrap engine's
point); 4 THE LEAKAGE LOCK: test 1 (A3) and test 2 (A2).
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
from typing import Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

STEP29 = ("step29_leakage.py", "b230a43ea6cfb561e716ce366d8b49bc4477b14e889aa2c0b1a7938a9a2898d5")
STEP29_TABLES = OrderedDict([
    ("step29_leakage.json", "e8892b7e176f3ce20c8a097796164b82edb3526b56fddb3d3f3b38245a2b8d61"),
    ("step29_leakage.csv", "70c8161aa7745bfe41d900ab003030580e45a4cfc069722415a688e54e012a68")])


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; step 29b imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"Step 29b must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    saved = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod


m29 = load_pinned("step29_for_29b", HERE / STEP29[0], STEP29[1])
m28, m27, t14, s23, s23h = m29.m28, m29.m27, m29.t14, m29.s23, m29.s23h
from src import config  # noqa: E402

STEP = "29b"
DESIGN = ("claude/step29-design.md; 24a 7 with amendments A2 (24a 14) and A3 (24a 15, approved 2026-11-27, "
          "after step 29's result)")
FORMAT = "triage-step29b/1"
ARMS, ARM, K = m29.ARMS, m29.ARM, m29.K
BAND = m29.BAND
R_DRAWS = 50
SCORE_TOL = 1e-4          # P(wrong) refitted vs step 28: lbfgs may stop an iteration apart on another machine
DELTA_TOL = 1e-3          # step 29's test-2 deltas replayed (0.1 AUROC points), same readings
SEED_BASE = config.SEED + 29000
REPORT = "step29b_leakage.txt"
OUT_JSON, OUT_CSV = "step29b_leakage.json", "step29b_leakage.csv"
GET_CMD = f"modal volume get --force triage-outputs {REPORT} ."
pct, dpct, iv, sha256_bytes = m29.pct, m29.dpct, m29.iv, m29.sha256_bytes
T1, PERM, TRAJF = m29.T1, m29.PERM, m29.TRAJF

_lines: List[str] = []
QUIET = [False]


class Stop(RuntimeError):
    pass


STOPS = (Stop, m29.Stop, m28.Stop, m27.Stop, t14.Stop)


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
    s29: object = field(default_factory=lambda: m29.Setup())
    step29_tables: Dict[str, str] = field(default_factory=lambda: OrderedDict(STEP29_TABLES))
    draws: int = R_DRAWS
    seed_base: int = SEED_BASE


def lock_of(t1_pass: bool, t2_pass: bool) -> str:
    return "PASS" if (t1_pass and t2_pass) else "FAIL"


def point_auroc(cell, names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """The engine's point AUROCs, pooled (det, set) and per group (det, set, group), without a
    bootstrap (step 23's PairEngine on the full draw)."""
    eng = m29.engine(cell, names)
    u2 = eng({k: np.arange(v.size) for k, v in eng.cells.items()})
    u2 = u2.reshape(eng.n_det, eng.n_classes, eng.n_groups)
    return eng.auroc_pooled(u2), eng.auroc_groups(u2)


def run_29b(paths=None, setup: Optional[Setup] = None) -> int:
    paths, setup = paths or t14.Paths(), setup or Setup()
    s29 = setup.s29
    s28 = s29.s28
    s27 = replace(s28.s27, n_boot=s28.n_boot, seed=s28.seed)
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - step 29b: the leakage LOCK under amendment A3 (Phase H; touches Phase T)")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC; Python {sys.version.split()[0]}, numpy {np.__version__}")
    say("=" * 78)
    say(f"  Design: {DESIGN}")
    say("  A3 was made after step 29's result (test 1 failed below the band on 3 of 8 cells): test 1 now")
    say(f"  averages {setup.draws} shuffles. Test 2 (A2) is unchanged. Step 29's one-shuffle test 1 stays reported.")
    say(f"  Code: step 29 {STEP29[1][:12]}... imported (= its pin); this script {lf_sha256(Path(__file__))[:16]}...")
    code = 2
    try:
        tables = Path(paths.out_dir) / "tables"
        section("LOCK 1 - the inputs")
        for name, pin in list(setup.step29_tables.items()) + list(s29.step28_tables.items()):
            if not (tables / name).exists() or t14.file_sha(tables / name) != pin:
                raise Stop(f"{name} is not its step's table (its pin)")
            say(f"    {name:<34}{pin[:16]}...")
        doc29 = json.loads((tables / "step29_leakage.json").read_text(encoding="utf-8"))
        with open(tables / "step28_cradle_scores.csv", encoding="utf-8", newline="") as fh:
            sc28 = {(r["set"], r["arm"], r["dataset"], r["qid"]): float(r["CRADLE"]) for r in csv.DictReader(fh)}
        m28.check_27b(tables, s28)
        evid, shas = m27.read_evidence(tables, s27)
        nums = m28.read_numbers(tables)
        prim, csqa, _lf = m27.fact_cells(s27, evid)
        tq, _o, arms, _l, _lt = m27.techqa_cells(s27, evid, paths)
        sets = m28.fit_sets(prim, csqa, arms, evid, nums)
        say("    PASS")

        section("LOCK 3 - regression (step 28's scores; step 29's test 2, replayed)")
        scores: Dict[tuple, Dict[str, float]] = {}
        diffs = []
        for fs in sets:
            s, _co = m28.fit_oof(fs, "CRADLE")
            for k, x in zip(fs.keys, s):
                diffs.append(abs(float(x) - sc28[k]))
                scores.setdefault(k, {})["CRADLE"] = sc28[k]          # step 28's own scores are used
        diffs = np.asarray(diffs)
        if not (diffs <= SCORE_TOL).all():
            raise Stop(f"CRADLE refitted is not step 28's score (max difference {diffs.max():.2e} > {SCORE_TOL})")
        n_exact = int((diffs == 0).sum())
        rng = np.random.default_rng(s29.seed)               # step 29's draws, in its order
        for fs in sets:
            _lab, _p = m29.shuffled_labels(fs, rng)
            fp, _p2 = m29.permuted(fs, rng)
            s2 = m29.oof(fp, m28.features(fp, "CRADLE"), lambda f, tr: fp.wrong[tr])
            s3 = m29.oof(fs, m29.traj_X(fs), lambda f, tr: fs.wrong[tr])
            for k, b, c in zip(fs.keys, s2, s3):
                scores[k].update({PERM: float(b), TRAJF: float(c)})
        t2 = OrderedDict()
        replay_gap: List[float] = []
        for arm in ARMS:
            for cn, cell in (("fact", prim[arm]), ("techqa", tq[arm])):
                m29.put(cell, scores, [PERM, TRAJF, "CRADLE"])
                res = m27.run_engine(m29.engine(cell, [cell.bar, "CRADLE", PERM, TRAJF]), s27)
                a2 = m27.delta(res, 2, 3)
                want = doc29["test2"][f"{cn}|{arm}"]["A2"]
                gap = max(abs(a2[q] - want[q]) for q in ("est", "lo", "hi"))
                replay_gap.append(gap)
                if not gap <= DELTA_TOL or bool(a2["lo"] <= 0 <= a2["hi"]) != bool(want["passes"]):
                    raise Stop(f"{cn} {arm}: step 29's test 2 is not replayed (difference {gap:.2e} > {DELTA_TOL}, "
                               f"or another reading)")
                pa, _g = point_auroc(cell, [cell.bar, "CRADLE", PERM, TRAJF])
                if not s23h._exact(float(pa[2, m29.S_L] - pa[3, m29.S_L]), a2["est"]):
                    raise Stop("this step's point AUROC is not the bootstrap engine's point")
                t2[f"{cn}|{arm}"] = dict(a2, passes=bool(a2["lo"] <= 0 <= a2["hi"]), side=m29.side(a2))
        t2_pass = all(v["passes"] for v in t2.values())
        say(f"    CRADLE refitted vs step 28's scores: {n_exact:,} of {diffs.size:,} identical, max difference "
            f"{diffs.max():.1e} (<= {SCORE_TOL}); step 28's own scores are used")
        say(f"    step 29's test 2 replayed (its seed, its order): max difference {max(replay_gap):.1e} "
            f"(<= {DELTA_TOL}), the same readings")
        say("    (logistic regression's floating-point rounding can differ in the last bits between Modal machines)")
        say("    the point AUROCs used below = the bootstrap engine's point values")
        say("    PASS")

        # ---- test 1 under A3 ----------------------------------------------------
        full = {}
        for arm in ARMS:
            a = arms[arm]
            keys = [("techqa", arm) + tuple(k) for k in a.keys]
            full[arm] = m27.Cell("techqa all", arm, keys, a.cls, a.domain * K + a.fold, a.domain, list(t14.DATASETS),
                                 a.lenient, a.tercile, a.scores[:len(m29.TRAJ)], m27.evidence_arrays(keys, evid), "")
        cells_t1 = OrderedDict()
        for arm in ARMS:
            for g in prim[arm].group_names:
                cells_t1[f"{arm}|{g}"] = (prim[arm], g)
            cells_t1[f"{arm}|commonsenseqa"] = (csqa[arm], None)
            cells_t1[f"{arm}|techqa"] = (full[arm], None)
        draws = {k: [] for k in cells_t1}
        problems: List[str] = []
        for r in range(1, setup.draws + 1):
            rng_r = np.random.default_rng(setup.seed_base + r)
            for fs in sets:
                lab, p1 = m29.shuffled_labels(fs, rng_r)
                problems += p1
                s1 = m29.oof(fs, m28.features(fs, "CRADLE"), lab)
                for k, x in zip(fs.keys, s1):
                    scores[k][T1] = float(x)
            for key, (cell, g) in cells_t1.items():
                m29.put(cell, scores, [T1])
                pooled, groups = point_auroc(cell, [T1])
                v = float(groups[0, 0, cell.group_names.index(g)]) if g else float(pooled[0, 0])
                draws[key].append(v)
        if problems:
            raise Stop("LOCK 2: " + "; ".join(problems[:3]))
        section("LOCK 2 - the draws")
        say(f"    {setup.draws} draws x {len(sets)} fit sets x 5 folds: every shuffle within one fold's training rows,")
        say(f"    class counts kept; draw r uses seed {setup.seed_base} + r")
        say("    PASS")
        t1 = OrderedDict()
        for key, v in draws.items():
            a = np.asarray(v)
            t1[key] = OrderedDict([("mean", float(a.mean())), ("sd", float(a.std(ddof=1)) if a.size > 1 else 0.0),
                                   ("min", float(a.min())), ("max", float(a.max())),
                                   ("share_above_055", float((a > BAND[1]).mean())),
                                   ("share_below_045", float((a < BAND[0]).mean())),
                                   ("one_shuffle_step29", doc29["test1"][key]["auroc"]),
                                   ("pass", bool(BAND[0] <= a.mean() <= BAND[1]))])
        t1_pass = all(v["pass"] for v in t1.values())
        lock = lock_of(t1_pass, t2_pass)

        section(f"TEST 1 (amendment A3) - the mean over {setup.draws} label shuffles must lie in "
                f"[{BAND[0]:.2f}, {BAND[1]:.2f}]")
        say(f"    {'cell':<22}{'mean':>7}{'SD':>7}{'min':>7}{'max':>7}{'> 0.55':>8}{'< 0.45':>8}   {'one shuffle (24a)':>18}  result")
        for key, v in t1.items():
            arm, ds = key.split("|")
            say(f"    {ARM[arm] + ' ' + ds:<22}{pct(v['mean']):>7}{100 * v['sd']:>7.1f}{pct(v['min']):>7}{pct(v['max']):>7}"
                f"{100 * v['share_above_055']:>7.0f}%{100 * v['share_below_045']:>7.0f}%   {pct(v['one_shuffle_step29']):>18}  "
                f"{'pass' if v['pass'] else 'FAIL'}")
        say(f"    TEST 1 (A3): {'PASS' if t1_pass else 'FAIL'}")
        say(f"    24a section 7 as registered (one shuffle, step 29): {'PASS' if doc29['test1_pass'] else 'FAIL'}")
        section("TEST 2 (amendment A2, unchanged) - replayed from step 29")
        for key, v in t2.items():
            cn, arm = key.split("|")
            say(f"    {cn + ', ' + ARM[arm]:<22}{dpct(v['est'])} {iv(v['lo'], v['hi'], True)}  "
                f"{'pass' if v['passes'] else 'FAIL'} ({v['side']})")
        say(f"    TEST 2 (A2): {'PASS' if t2_pass else 'FAIL'}")
        section("THE LEAKAGE LOCK", "=")
        say(f"    test 1 (A3) {'PASS' if t1_pass else 'FAIL'}, test 2 (A2) {'PASS' if t2_pass else 'FAIL'}  ->  "
            f"LEAKAGE LOCK {lock}")
        if lock == "PASS":
            say("    Step 28's wording stands (no longer provisional on leakage); steps 30 and 31 may run.")
        else:
            say("    24a 8 rule 4: no CRADLE sentence is written, and steps 30-31 wait.")
        section("PHASE T (Ankur's rule: flagged)")
        say("    - techqa uses T12's folds and the certified techqa inputs (through steps 28-29). Nothing in")
        say("      Phase T is written. A6: AUROCs, counts and digests only.")
        doc = OrderedDict([("format", FORMAT), ("step", STEP), ("design", DESIGN), ("draws", setup.draws),
                           ("seed_base", setup.seed_base),
                           ("inputs", OrderedDict(list(setup.step29_tables.items()) + list(s29.step28_tables.items()))),
                           ("test1_A3", t1), ("test1_pass", t1_pass), ("test1_draws", draws),
                           ("test2_A2", t2), ("test2_pass", t2_pass), ("lock", lock)])
        jb = (json.dumps(m27.strip(doc), indent=1) + "\n").encode("utf-8")
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["test", "cell", "mean_or_estimate", "sd", "min_or_lo", "max_or_hi", "result"])
        for key, v in t1.items():
            w.writerow(["test 1 (A3)", key, repr(v["mean"]), repr(v["sd"]), repr(v["min"]), repr(v["max"]),
                        "pass" if v["pass"] else "FAIL"])
        for key, v in t2.items():
            w.writerow(["test 2 (A2)", key, repr(v["est"]), "", repr(v["lo"]), repr(v["hi"]),
                        "pass" if v["passes"] else "FAIL"])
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
        say(f"  STEP 29b COMPLETE - LEAKAGE LOCK {lock}. Send this report to Claude.")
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


# ===========================================================================
# --test
# ===========================================================================
class _Base(m29._Base):
    def setUp(self):
        super().setUp()
        code, rep = self.run29()
        assert code in (0, 1), rep[-2000:]
        tables = Path(self.paths.out_dir) / "tables"
        self.setup29b = Setup(s29=self.setup29, step29_tables=OrderedDict(
            (n, t14.file_sha(tables / n)) for n in STEP29_TABLES), draws=6, seed_base=900)

    def run29b(self, setup: Optional[Setup] = None) -> Tuple[int, str]:
        QUIET[0] = True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = run_29b(self.paths, setup or self.setup29b)
        finally:
            QUIET[0] = False
        return code, (Path(self.paths.out_dir) / REPORT).read_text(encoding="utf-8")

    def stops(self, needle: str, setup: Optional[Setup] = None) -> str:
        code, rep = self.run29b(setup)
        self.assertEqual(code, 2, rep[-2000:])
        self.assertIn(needle, rep)
        self.assertFalse((Path(self.paths.out_dir) / "tables" / OUT_JSON).exists())
        return rep


class TestParts(unittest.TestCase):

    def test_pin(self):
        self.assertEqual(lf_sha256(HERE / STEP29[0]), STEP29[1])
        self.assertEqual((R_DRAWS, BAND), (50, (0.45, 0.55)))
        self.assertEqual([lock_of(a, b) for a, b in ((True, True), (True, False), (False, True), (False, False))],
                         ["PASS", "FAIL", "FAIL", "FAIL"])


class TestRun(_Base):

    def test_pass(self):
        code, rep = self.run29b()
        self.assertIn(code, (0, 1), rep[-3000:])
        tables = Path(self.paths.out_dir) / "tables"
        doc = json.loads((tables / OUT_JSON).read_text())
        d29 = json.loads((tables / "step29_leakage.json").read_text())
        self.assertEqual(len(doc["test1_A3"]), 8)
        for key, v in doc["test1_A3"].items():
            a = np.asarray(doc["test1_draws"][key])
            self.assertEqual(a.size, 6)
            self.assertAlmostEqual(v["mean"], float(a.mean()), places=12)
            self.assertEqual(v["pass"], BAND[0] <= a.mean() <= BAND[1])
            self.assertEqual(v["one_shuffle_step29"], d29["test1"][key]["auroc"])
            self.assertGreater(float(a.std()), 0.0)                   # the draws differ
        for key, v in doc["test2_A2"].items():
            self.assertAlmostEqual(v["est"], d29["test2"][key]["A2"]["est"], places=15)
        self.assertEqual(doc["lock"], "PASS" if (doc["test1_pass"] and doc["test2_pass"]) else "FAIL")
        self.assertEqual(code, 0 if doc["lock"] == "PASS" else 1)
        self.assertIn("24a section 7 as registered (one shuffle, step 29)", rep)
        self.check_first_draw(doc)
        code2, rep2 = self.run29b()
        self.assertIn("(unchanged)", rep2)

    def check_first_draw(self, doc):
        """Draw 1's LLaDA TriviaQA value from first principles: the shuffled-label refit, then every
        (wrong, correct) pair within a dataset x fold stratum, ties 1/2."""
        tables = Path(self.paths.out_dir) / "tables"
        s28 = self.setup29b.s29.s28
        s27 = replace(s28.s27, n_boot=s28.n_boot, seed=s28.seed)
        evid, _ = m27.read_evidence(tables, s27)
        prim, csqa, _ = m27.fact_cells(s27, evid)
        _tq, _o, arms, _l, _lt = m27.techqa_cells(s27, evid, self.paths)
        sets = m28.fit_sets(prim, csqa, arms, evid, m28.read_numbers(tables))
        rng = np.random.default_rng(self.setup29b.seed_base + 1)
        got = None
        for fs in sets:
            lab, _ = m29.shuffled_labels(fs, rng)
            s = m29.oof(fs, m28.features(fs, "CRADLE"), lab)
            if fs.name == "fact|llada|triviaqa":
                got = (fs, s)
        fs, s = got
        num = den = 0.0
        for f in range(K):
            m = fs.fold == f
            pos, neg = s[m & fs.wrong], s[m & ~fs.wrong]
            for p in pos:
                num += float((neg < p).sum()) + 0.5 * float((neg == p).sum())
                den += neg.size
        self.assertAlmostEqual(doc["test1_draws"]["llada|triviaqa"][0], num / den, places=12)

    def test_leak_fails(self):
        orig = m29.oof

        def leaky(fs, X, train_labels):
            if np.array_equal(X, m29.traj_X(fs)):
                return orig(fs, X, train_labels)
            return np.where(fs.wrong, 0.9, 0.1) + 1e-6 * np.arange(len(fs.keys))
        with mock.patch.object(m29, "oof", leaky):
            code, rep = self.run29b()
        self.assertEqual(code, 2, rep[-2000:])           # step 29's test 2 no longer replays
        self.assertIn("not replayed", rep)

    def test_leak_in_test1_fails(self):
        orig = m29.shuffled_labels

        def leaky(fs, rng):
            lab, p = orig(fs, rng)
            return (lambda f, tr: fs.wrong[tr]), p           # the true labels: a leak
        calls = [0]

        def first_after_replay(fs, rng):
            calls[0] += 1
            return orig(fs, rng) if calls[0] <= 8 else leaky(fs, rng)
        with mock.patch.object(m29, "shuffled_labels", first_after_replay):
            code, rep = self.run29b()
        self.assertEqual(code, 1, rep[-2000:])
        self.assertIn("TEST 1 (A3): FAIL", rep)
        self.assertIn("LEAKAGE LOCK FAIL", rep)

    def test_step29_pin(self):
        self.stops("is not its step's table", replace(self.setup29b, step29_tables=OrderedDict(
            (n, "0" * 64) for n in STEP29_TABLES)))

    def test_replay(self):
        p = Path(self.paths.out_dir) / "tables" / "step29_leakage.json"
        d = json.loads(p.read_text())
        k = next(iter(d["test2"]))
        d["test2"][k]["A2"]["est"] += 1e-2
        p.write_text(json.dumps(d))
        self.stops("not replayed", replace(self.setup29b, step29_tables=OrderedDict(
            [("step29_leakage.json", t14.file_sha(p)),
             ("step29_leakage.csv", self.setup29b.step29_tables["step29_leakage.csv"])])))

    def test_cradle_regression(self):
        tables = Path(self.paths.out_dir) / "tables"
        p = tables / "step28_cradle_scores.csv"
        rows = p.read_text().splitlines()
        parts = rows[1].split(",")
        parts[4] = repr(float(parts[4]) + 1e-3)
        rows[1] = ",".join(parts)
        p.write_text("\n".join(rows) + "\n")
        s29 = replace(self.setup29b.s29, step28_tables=OrderedDict(
            [(n, t14.file_sha(tables / n)) for n in m29.STEP28_TABLES]))
        self.stops("CRADLE refitted is not step 28's score", replace(self.setup29b, s29=s29))

    def test_tolerance(self):
        """Last-bit differences in the refit (another machine's rounding) pass and are reported."""
        orig = m28.fit_oof

        def jitter(fs, variant, wrong=None):
            s, co = orig(fs, variant, wrong)
            return s * (1 + 1e-13), co
        with mock.patch.object(m28, "fit_oof", jitter):
            code, rep = self.run29b()
        self.assertIn(code, (0, 1), rep[-2000:])
        self.assertIn("max difference", rep)
        self.assertNotIn("STOPPED", rep)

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
    ap = argparse.ArgumentParser(description="Step 29b - the leakage LOCK under amendment A3")
    ap.add_argument("--test", action="store_true")
    if ap.parse_args(argv).test:
        return run_tests()
    return run_29b()


if __name__ == "__main__":
    sys.exit(main())
