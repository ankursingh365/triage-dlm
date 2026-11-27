"""
TRIAGE - Step 31: ablations and timing (Phase H; touches Phase T). Descriptive only.

Design: claude/step31-design.md (approved by Ankur 2026-11-27, 31.D1-D3 = (A)); the method is
claude/step24a-preregistration.md section 7 ("ablations and timing"). No test, no family, no
wording rule; the registered results of steps 27-30 are not changed.

    python scripts\\step31_ablations.py --test
    modal run --detach modal_app.py::run_cpu --script step31_ablations.py
    modal volume get --force triage-outputs step31_ablations.txt .

ABLATIONS (31.D1): step 28's logistic regression, fit sets and folds, with feature subsets; each
variant against full CRADLE on the same pairs (step 27's engine, shared bootstrap), on the four
H6 cells and the four controls: AUROC on locked-in and on all wrong answers, and the difference
from full CRADLE with its 95% interval. Variants: full CRADLE (step 28's certified scores),
trajectory only, evidence only, E alone (no fit), and full without P / C / TRE / TraceDet / DynHD
/ E / the number features.

TIMING (31.D2): the per-answer cost from the runs already made (steps 25, 26, 27a), batched
throughput, labelled so; single-answer latency is measured by step 32's demo.

LOCKs: 1 inputs (step 30's code and tables on their pins; step 29b's LEAKAGE LOCK = PASS);
2 regression (full = step 28's scores; trajectory only = step 29's within 1e-4); 3 written once.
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

STEP30 = ("step30_controls.py", "4793939e8defb138f15c90a8fdaeed31d7cb76bdfb6af0aea5bc8133bff42c07")
STEP30_TABLES = OrderedDict([
    ("step30_controls.json", "a5641fb4b5deff7e88ec9f379375d03482981531fc004dd4b8fd7b6eaea8de45"),
    ("step30_controls.csv", "0ca5b0425bd4d3e18016f26605bdc1d60379fdc0b9eb41686bcdd73073f43e8b")])


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; step 31 imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"Step 31 must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    saved = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod


m30 = load_pinned("step30_for_31", HERE / STEP30[0], STEP30[1])
m29b, m29, m28, m27, t14 = m30.m29b, m30.m29, m30.m28, m30.m27, m30.t14

STEP = "31"
DESIGN = "claude/step31-design.md (approved 2026-11-27, 31.D1-D3 = (A)); 24a 7; descriptive only"
FORMAT = "triage-step31/1"
ARMS, ARM, TRAJ, SETS, S_L, K = m29.ARMS, m29.ARM, m29.TRAJ, m29.SETS, m29.S_L, m29.K
FEATURES = tuple(m28.FEATURES)          # P, C, TRE, TraceDet, DynHD, E, num_found, has_num
FULL = "full CRADLE"
ABLATIONS = OrderedDict([               # name -> feature columns (None: E alone, no fit)
    ("trajectory only", TRAJ),
    ("evidence only", ("E", "num_found", "has_num")),
    ("E alone (no fit)", None),
    ("without P", tuple(f for f in FEATURES if f != "P")),
    ("without C", tuple(f for f in FEATURES if f != "C")),
    ("without TRE", tuple(f for f in FEATURES if f != "TRE")),
    ("without TraceDet", tuple(f for f in FEATURES if f != "TraceDet")),
    ("without DynHD", tuple(f for f in FEATURES if f != "DynHD")),
    ("without E", tuple(f for f in FEATURES if f != "E")),
    ("without the number features", tuple(f for f in FEATURES if f not in ("num_found", "has_num")))])
REFIT_TOL = 1e-4
# 31.D2 (A): the recorded costs (report lines of steps 25, 26, 27a; batched)
TIMING = OrderedDict([
    ("BM25 retrieval, one index in memory", "0.36-0.42 s per query (step 25: 300 queries in 104-126 s per index)"),
    ("index load, once per container", "26-114 s per index (step 25)"),
    ("NLI, DeBERTa-large fp32, A100", "59-142 pairs/s (steps 25, 26, 27a); E needs 5 pairs: 0.04-0.09 s per answer"),
    ("trajectory scores and the fusion", "CPU seconds per thousand answers (steps 19c-22c, 28); negligible per answer"),
    ("the answer itself (64 denoising steps)", "not timed here: step 32's demo measures a whole answer end to end")])
REPORT = "step31_ablations.txt"
OUT_JSON, OUT_CSV = "step31_ablations.json", "step31_ablations.csv"
GET_CMD = f"modal volume get --force triage-outputs {REPORT} ."
pct, dpct, iv, sha256_bytes = m29.pct, m29.dpct, m29.iv, m29.sha256_bytes

_lines: List[str] = []
QUIET = [False]


class Stop(RuntimeError):
    pass


STOPS = (Stop, m30.Stop, m29b.Stop, m29.Stop, m28.Stop, m27.Stop, t14.Stop)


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
    s30: object = field(default_factory=lambda: m30.Setup())
    step30_tables: Dict[str, str] = field(default_factory=lambda: OrderedDict(STEP30_TABLES))


def columns(fs, feats: Sequence[str]) -> np.ndarray:
    X = m28.features(fs, "CRADLE")                     # FEATURES order
    return X[:, [FEATURES.index(f) for f in feats]]


def run_31(paths=None, setup: Optional[Setup] = None) -> int:
    paths, setup = paths or t14.Paths(), setup or Setup()
    s30 = setup.s30
    s29b = s30.s29b
    s29 = s29b.s29
    s28 = s29.s28
    s27 = replace(s28.s27, n_boot=s28.n_boot, seed=s28.seed)
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - step 31: ablations and timing (Phase H; touches Phase T) - descriptive only")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC; Python {sys.version.split()[0]}, numpy {np.__version__}")
    say("=" * 78)
    say(f"  Design: {DESIGN}")
    say("  No test, no family, no wording rule; the registered results of steps 27-30 are unchanged.")
    say(f"  Code: step 30 {STEP30[1][:12]}... imported (= its pin); this script {lf_sha256(Path(__file__))[:16]}...")
    say(f"  {s28.n_boot:,} bootstrap resamples, seed {s28.seed}. AUROC x 100.")
    code = 2
    try:
        tables = Path(paths.out_dir) / "tables"
        section("LOCK 1 - the inputs")
        pins = (list(setup.step30_tables.items()) + list(s30.step29b_tables.items())
                + list(s29b.step29_tables.items()) + list(s29.step28_tables.items()))
        for name, pin in pins:
            if not (tables / name).exists() or t14.file_sha(tables / name) != pin:
                raise Stop(f"{name} is not its step's table (its pin)")
            say(f"    {name:<34}{pin[:16]}...")
        d29b = json.loads((tables / "step29b_leakage.json").read_text(encoding="utf-8"))
        d29 = json.loads((tables / "step29_leakage.json").read_text(encoding="utf-8"))
        if not s30.lock_ok(d29b):
            raise Stop("step 29b's LEAKAGE LOCK did not pass")
        with open(tables / "step28_cradle_scores.csv", encoding="utf-8", newline="") as fh:
            sc28 = {(r["set"], r["arm"], r["dataset"], r["qid"]): float(r["CRADLE"]) for r in csv.DictReader(fh)}
        evid, _shas = m27.read_evidence(tables, s27)
        nums = m28.read_numbers(tables)
        prim, csqa, _lf = m27.fact_cells(s27, evid)
        tq, tq_other, arms, _l, _lt = m27.techqa_cells(s27, evid, paths)
        sets = m28.fit_sets(prim, csqa, arms, evid, nums)
        say(f"    step 29b's LEAKAGE LOCK: {d29b.get('lock')}")
        say("    PASS")

        scores: Dict[tuple, Dict[str, float]] = {k: {FULL: v} for k, v in sc28.items()}
        for fs in sets:
            for name, feats in ABLATIONS.items():
                if feats is None:
                    s = fs.ev["E"]
                else:
                    s = m29.oof(fs, columns(fs, feats), lambda f, tr: fs.wrong[tr])
                for k, x in zip(fs.keys, s):
                    scores[k][name] = float(x)
        section("LOCK 2 - regression")
        gap = []
        for arm in ARMS:
            for cn, cell in (("fact", prim[arm]), ("techqa", tq[arm])):
                m29.put(cell, scores, ["trajectory only"])
                pa, _g = m29b.point_auroc(cell, ["trajectory only"])
                gap.append(abs(float(pa[0, S_L]) - d29["test2"][f"{cn}|{arm}"]["auroc_L"][m29.TRAJF]))
        if max(gap) > REFIT_TOL:
            raise Stop(f"'trajectory only' differs from step 29's trajectory-only fusion ({max(gap):.1e} > {REFIT_TOL})")
        say(f"    full CRADLE = step 28's certified scores; 'trajectory only' = step 29's fusion within {max(gap):.1e} "
            f"(<= {REFIT_TOL}) on the 4 H6 cells")
        say("    PASS")

        cells = OrderedDict()
        for arm in ARMS:
            cells[("fact", arm)] = prim[arm]
            cells[("techqa grounded", arm)] = tq[arm]
        for arm in ARMS:
            cells[("commonsenseqa", arm)] = csqa[arm]
            cells[("techqa computed+executed", arm)] = tq_other[arm]
        names = [FULL] + list(ABLATIONS)
        out = OrderedDict()
        for (cn, arm), cell in cells.items():
            m29.put(cell, scores, names)
            res = m27.run_engine(m29.engine(cell, names), s27)
            pos, neg = m27.counts(res)
            row = OrderedDict([("n", OrderedDict([("locked_in", pos[S_L]), ("all wrong", pos[0]), ("correct", neg)])),
                               ("auroc", OrderedDict()), ("delta", OrderedDict())])
            for k, d in enumerate(names):
                row["auroc"][d] = OrderedDict([("locked_in", m27.auc(res, k, S_L)), ("all wrong", m27.auc(res, k, 0))])
                if k:
                    row["delta"][d] = OrderedDict([("locked_in", m27.delta(res, k, 0, S_L)),
                                                   ("all wrong", m27.delta(res, k, 0, 0))])
            out[f"{cn}|{arm}"] = row

        section("ABLATIONS - AUROC, and the difference from full CRADLE [95% CI]")
        for key, row in out.items():
            cn, arm = key.split("|")
            n = row["n"]
            say(f"  {cn}, {ARM[arm]}  (locked_in {n['locked_in']:,}, all wrong {n['all wrong']:,}, correct {n['correct']:,})")
            say(f"    {'variant':<30}{'L':>6}  {'L - full':>9} {'95% CI':<16}{'all':>6}  {'all - full':>10} 95% CI")
            for d in names:
                a = row["auroc"][d]
                if d == FULL:
                    say(f"    {d:<30}{pct(a['locked_in']['est']):>6}  {'':>9} {'':<16}{pct(a['all wrong']['est']):>6}")
                    continue
                dl, da = row["delta"][d]["locked_in"], row["delta"][d]["all wrong"]
                say(f"    {d:<30}{pct(a['locked_in']['est']):>6}  {dpct(dl['est']):>9} {iv(dl['lo'], dl['hi'], True):<16}"
                    f"{pct(a['all wrong']['est']):>6}  {dpct(da['est']):>10} {iv(da['lo'], da['hi'], True)}")
        section("TIMING (31.D2) - the price of the evidence, from the recorded runs (batched throughput)")
        for k, v in TIMING.items():
            say(f"    {k:<42}{v}")
        say("    Single-answer, end-to-end latency: measured live by step 32's demo.")
        section("OPEN ITEMS (31.D3) - not run this semester")
        say("    - block length (the plan's question 7), and 31b (the crosswalk with The Detectability Gap)")
        section("PHASE T (Ankur's rule: flagged)")
        say("    - techqa uses T12's folds and the certified inputs. Nothing in Phase T is written.")
        say("    - A6: AUROCs, counts and digests only.")
        doc = OrderedDict([("format", FORMAT), ("step", STEP), ("design", DESIGN), ("inputs", OrderedDict(pins)),
                           ("variants", OrderedDict((k, list(v) if v else "E (raw)") for k, v in ABLATIONS.items())),
                           ("cells", out), ("timing", TIMING)])
        jb = (json.dumps(m27.strip(doc), indent=1) + "\n").encode("utf-8")
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["cell", "arm", "variant", "set", "auroc", "delta_vs_full", "ci_lo", "ci_hi"])
        for key, row in out.items():
            cn, arm = key.split("|")
            for d in names:
                for s in ("locked_in", "all wrong"):
                    x = row["delta"].get(d, {}).get(s)
                    w.writerow([cn, arm, d, s, repr(row["auroc"][d][s]["est"]),
                                repr(x["est"]) if x else "", repr(x["lo"]) if x else "", repr(x["hi"]) if x else ""])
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
        say("  STEP 31 COMPLETE. Send this report to Claude.")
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
# --test
# ===========================================================================
class _Base(m30._Base):
    def setUp(self):
        super().setUp()
        code, rep = self.run30()
        assert code == 0, rep[-2000:]
        tables = Path(self.paths.out_dir) / "tables"
        self.setup31 = Setup(s30=self.setup30, step30_tables=OrderedDict(
            (n, t14.file_sha(tables / n)) for n in STEP30_TABLES))

    def run31(self, setup: Optional[Setup] = None) -> Tuple[int, str]:
        QUIET[0] = True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = run_31(self.paths, setup or self.setup31)
        finally:
            QUIET[0] = False
        return code, (Path(self.paths.out_dir) / REPORT).read_text(encoding="utf-8")

    def stops(self, needle: str, setup: Optional[Setup] = None) -> str:
        code, rep = self.run31(setup)
        self.assertEqual(code, 2, rep[-2000:])
        self.assertIn(needle, rep)
        self.assertFalse((Path(self.paths.out_dir) / "tables" / OUT_JSON).exists())
        return rep


class TestParts(unittest.TestCase):

    def test_pin_and_variants(self):
        self.assertEqual(lf_sha256(HERE / STEP30[0]), STEP30[1])
        self.assertEqual(len(ABLATIONS) + 1, 11)
        for name, feats in ABLATIONS.items():
            if name.startswith("without "):
                self.assertTrue(set(feats) < set(FEATURES))
        self.assertEqual(ABLATIONS["without the number features"], TRAJ + ("E",))
        for f in ("P", "C", "TRE", "TraceDet", "DynHD", "E"):       # each drops exactly its feature
            self.assertEqual(set(FEATURES) - set(ABLATIONS[f"without {f}"]), {f})


class TestRun(_Base):

    def test_pass(self):
        code, rep = self.run31()
        self.assertEqual(code, 0, rep[-3000:])
        tables = Path(self.paths.out_dir) / "tables"
        doc = json.loads((tables / OUT_JSON).read_text())
        self.assertEqual(len(doc["cells"]), 8)
        d28 = json.loads((tables / "step28_cradle.json").read_text())
        d27 = json.loads((tables / "step27b_evidence_eval.json").read_text())
        for k, row in doc["cells"].items():
            for d, by in row["delta"].items():
                for s in ("locked_in", "all wrong"):
                    self.assertAlmostEqual(by[s]["est"], row["auroc"][d][s]["est"] - row["auroc"][FULL][s]["est"], places=12)
        # full CRADLE and E alone = steps 28 and 27b's certified AUROCs on the same cells
        for arm in ARMS:
            for cn, c28, c27 in (("fact", f"fact|{arm}", f"fact|{arm}"), ("techqa grounded", f"techqa|{arm}", f"techqa|{arm}")):
                row = doc["cells"][f"{cn}|{arm}"]
                self.assertAlmostEqual(row["auroc"][FULL]["locked_in"]["est"],
                                       d28["cells"][c28]["auroc"]["CRADLE"]["locked_in"]["est"], places=12)
                self.assertAlmostEqual(row["auroc"]["E alone (no fit)"]["locked_in"]["est"],
                                       d27["cells"][c27]["auroc"]["E"]["locked_in"]["est"], places=12)
        self.assertIn("TIMING (31.D2)", rep)
        self.assertIn("OPEN ITEMS (31.D3)", rep)
        code2, rep2 = self.run31()
        self.assertIn("(unchanged)", rep2)

    def test_variant_by_hand(self):
        """'without DynHD' for LLaDA TriviaQA: step 28's model on the 7 other features, by hand."""
        from sklearn.linear_model import LogisticRegression
        self.assertEqual(self.run31()[0], 0)
        tables = Path(self.paths.out_dir) / "tables"
        s28 = self.setup31.s30.s29b.s29.s28
        s27 = replace(s28.s27, n_boot=s28.n_boot, seed=s28.seed)
        evid, _ = m27.read_evidence(tables, s27)
        prim, csqa, _ = m27.fact_cells(s27, evid)
        _tq, _o, arms, _l, _lt = m27.techqa_cells(s27, evid, self.paths)
        fs = [f for f in m28.fit_sets(prim, csqa, arms, evid, m28.read_numbers(tables)) if f.name == "fact|llada|triviaqa"][0]
        X = np.delete(m28.features(fs, "CRADLE"), FEATURES.index("DynHD"), axis=1)   # by hand, not via ABLATIONS
        self.assertEqual(X.shape[1], 7)
        self.assertTrue(np.array_equal(columns(fs, ABLATIONS["without DynHD"]), X))
        got = m29.oof(fs, X, lambda f, tr: fs.wrong[tr])
        for f in range(K):
            tr, te = fs.fold != f, fs.fold == f
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd = np.where(sd > 0, sd, 1.0)
            p = LogisticRegression(C=1.0, max_iter=1000).fit((X[tr] - mu) / sd, fs.wrong[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
            self.assertTrue(np.allclose(got[te], p, atol=1e-12))

    def test_lock_required(self):
        s30 = replace(self.setup31.s30, lock_ok=lambda d: False)
        self.stops("LEAKAGE LOCK did not pass", replace(self.setup31, s30=s30))

    def test_pin30(self):
        self.stops("is not its step's table", replace(self.setup31, step30_tables=OrderedDict(
            (n, "0" * 64) for n in STEP30_TABLES)))

    def test_refit(self):
        orig = m29.oof

        def bent(fs, X, tl):
            s = orig(fs, X, tl)
            return s[::-1].copy() if X.shape[1] == len(TRAJ) else s
        with mock.patch.object(m29, "oof", bent):
            self.stops("differs from step 29's trajectory-only fusion")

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
    ap = argparse.ArgumentParser(description="Step 31 - ablations and timing")
    ap.add_argument("--test", action="store_true")
    if ap.parse_args(argv).test:
        return run_tests()
    return run_31()


if __name__ == "__main__":
    sys.exit(main())
