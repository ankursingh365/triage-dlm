"""
TRIAGE - Step 30: the negative controls (Phase H; touches Phase T).

Design: claude/step30-design.md (approved by Ankur 2026-11-27, 30.D1 = (A)); the method is
claude/step24a-preregistration.md section 7 with amendment A4 (section 16, made after step 28's
descriptive controls were seen).

    python scripts\\step30_controls.py --test
    modal run --detach modal_app.py::run_cpu --script step30_controls.py
    modal volume get --force triage-outputs step30_controls.txt .

CONTROLS: CommonsenseQA and techqa's computed + executed answers, per model. Retrieval cannot
verify a computation, so evidence should add about nothing there.

THE FIXED READING (A4): on all wrong answers, CRADLE - trajectory-only fusion (step 29's fusion
without the evidence features): "no evidence gain" if its 95% interval holds 0; otherwise the
gain (or loss) is named. 24a's registered form, CRADLE - bar, is computed and reported, labelled
"24a section 7 as registered (includes the trajectory-fusion gain)". Descriptive: locked-in too;
E against chance; computed and executed apart.

LOCKs: 1 inputs (step 29b's code and tables on their pins, and its LEAKAGE LOCK = PASS: 24a lets
steps 30-31 run only then); 2 rows (= step 27b's controls); 3 regression (the trajectory-only
fusion's AUROC_L on the H6 cells = step 29's within 1e-4; CRADLE = step 28's scores); 4 written once.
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

STEP29B = ("step29b_leakage.py", "ed1632f6fb7e6262313a9cb3e1b8b39eb2ef8a81e0d37ef64875bde286cd4f4d")
STEP29B_TABLES = OrderedDict([
    ("step29b_leakage.json", "234c5ecb1bc4a4bf983cea717511d995b6ab9d6cfeae49d8a9f4baaff02e1516"),
    ("step29b_leakage.csv", "924661211dabfc880a9bd07c6ef0659cbe64cc2a63f4b56836f1c4501f1e8790")])


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; step 30 imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"Step 30 must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    saved = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod


m29b = load_pinned("step29b_for_30", HERE / STEP29B[0], STEP29B[1])
m29, m28, m27, t14, s23, s23h = m29b.m29, m29b.m28, m29b.m27, m29b.t14, m29b.s23, m29b.s23h

STEP = "30"
DESIGN = "claude/step30-design.md (approved 2026-11-27, 30.D1 = (A)); 24a 7 with amendment A4 (24a 16)"
FORMAT = "triage-step30/1"
ARMS, ARM, TRAJ, SETS, S_L, K = m29.ARMS, m29.ARM, m29.TRAJ, m29.SETS, m29.S_L, m29.K
TRAJF = m29.TRAJF
REFIT_TOL = 1e-4
REPORT = "step30_controls.txt"
OUT_JSON, OUT_CSV = "step30_controls.json", "step30_controls.csv"
GET_CMD = f"modal volume get --force triage-outputs {REPORT} ."
pct, dpct, iv, sha256_bytes = m29.pct, m29.dpct, m29.iv, m29.sha256_bytes

_lines: List[str] = []
QUIET = [False]


class Stop(RuntimeError):
    pass


STOPS = (Stop, m29b.Stop, m29.Stop, m28.Stop, m27.Stop, t14.Stop)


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
    s29b: object = field(default_factory=lambda: m29b.Setup())
    step29b_tables: Dict[str, str] = field(default_factory=lambda: OrderedDict(STEP29B_TABLES))
    lock_ok: Callable[[dict], bool] = lambda d: d.get("lock") == "PASS"


def reading(d: dict) -> str:
    """The fixed reading: the interval holds 0, or the difference is named."""
    if d["lo"] <= 0 <= d["hi"]:
        return "no evidence gain"
    return "evidence gain (named in the wording)" if d["lo"] > 0 else "evidence loss (named in the wording)"


def registered_reading(d: dict) -> str:
    if d["lo"] <= 0 <= d["hi"]:
        return "no gain over the bar"
    return "gain over the bar" if d["lo"] > 0 else "below the bar"


def kind_cell(a, arm: str, kinds: Sequence[str], evid, bar: str, name: str):
    idx = np.flatnonzero(np.isin(a.kind, [t14.KINDS.index(k) for k in kinds]))
    keys = [("techqa", arm) + tuple(a.keys[i]) for i in idx]
    return m27.Cell(name, arm, keys, a.cls[idx], (a.domain * K + a.fold)[idx], a.domain[idx], list(t14.DATASETS),
                    a.lenient[idx], a.tercile[idx], a.scores[:len(TRAJ), idx], m27.evidence_arrays(keys, evid), bar)


def run_30(paths=None, setup: Optional[Setup] = None) -> int:
    paths, setup = paths or t14.Paths(), setup or Setup()
    s29 = setup.s29b.s29
    s28 = s29.s28
    s27 = replace(s28.s27, n_boot=s28.n_boot, seed=s28.seed)
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - step 30: the negative controls (Phase H; touches Phase T)")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC; Python {sys.version.split()[0]}, numpy {np.__version__}")
    say("=" * 78)
    say(f"  Design: {DESIGN}")
    say("  Amendment A4 (24a section 16), made after step 28's descriptive controls were seen: the fixed")
    say("  reading uses CRADLE - trajectory-only fusion; 24a's CRADLE - bar is reported, labelled.")
    say(f"  Code: step 29b {STEP29B[1][:12]}... imported (= its pin); this script {lf_sha256(Path(__file__))[:16]}...")
    say(f"  {s28.n_boot:,} bootstrap resamples, seed {s28.seed}. AUROC x 100.")
    code = 2
    try:
        tables = Path(paths.out_dir) / "tables"
        section("LOCK 1 - the inputs, and the leakage LOCK")
        pins = list(setup.step29b_tables.items()) + list(setup.s29b.step29_tables.items()) + list(s29.step28_tables.items())
        for name, pin in pins:
            if not (tables / name).exists() or t14.file_sha(tables / name) != pin:
                raise Stop(f"{name} is not its step's table (its pin)")
            say(f"    {name:<34}{pin[:16]}...")
        d29b = json.loads((tables / "step29b_leakage.json").read_text(encoding="utf-8"))
        d29 = json.loads((tables / "step29_leakage.json").read_text(encoding="utf-8"))
        if not setup.lock_ok(d29b):
            raise Stop("step 29b's LEAKAGE LOCK did not pass: 24a lets steps 30-31 run only after it")
        say(f"    step 29b's LEAKAGE LOCK: {d29b.get('lock')}")
        with open(tables / "step28_cradle_scores.csv", encoding="utf-8", newline="") as fh:
            sc28 = {(r["set"], r["arm"], r["dataset"], r["qid"]): float(r["CRADLE"]) for r in csv.DictReader(fh)}
        evid, _shas = m27.read_evidence(tables, s27)
        nums = m28.read_numbers(tables)
        prim, csqa, _lf = m27.fact_cells(s27, evid)
        tq, tq_other, arms, _l, _lt = m27.techqa_cells(s27, evid, paths)
        sets = m28.fit_sets(prim, csqa, arms, evid, nums)
        say("    PASS")

        section("LOCK 3 - regression")
        scores: Dict[tuple, Dict[str, float]] = {k: {"CRADLE": v} for k, v in sc28.items()}
        for fs in sets:
            s3 = m29.oof(fs, m29.traj_X(fs), lambda f, tr: fs.wrong[tr])
            for k, c in zip(fs.keys, s3):
                scores[k][TRAJF] = float(c)
        gap = []
        for arm in ARMS:
            for cn, cell in (("fact", prim[arm]), ("techqa", tq[arm])):
                m29.put(cell, scores, ["CRADLE", TRAJF])
                pa, _g = m29b.point_auroc(cell, [TRAJF])
                gap.append(abs(float(pa[0, S_L]) - d29["test2"][f"{cn}|{arm}"]["auroc_L"][TRAJF]))
        if max(gap) > REFIT_TOL:
            raise Stop(f"the trajectory-only fusion refitted differs from step 29's (AUROC_L by {max(gap):.1e} > {REFIT_TOL})")
        say(f"    the trajectory-only fusion refitted: its AUROC_L on the 4 H6 cells = step 29's within {max(gap):.1e} "
            f"(<= {REFIT_TOL}); CRADLE = step 28's certified scores")
        say("    PASS")

        section("LOCK 2 - the control rows")
        cells = OrderedDict()
        for arm in ARMS:
            a = arms[arm]
            cells[("commonsenseqa", arm)] = csqa[arm]
            cells[("techqa computed+executed", arm)] = tq_other[arm]
            cells[("techqa computed", arm)] = kind_cell(a, arm, ("computed",), evid, tq_other[arm].bar, "techqa computed")
            cells[("techqa executed", arm)] = kind_cell(a, arm, ("executed",), evid, tq_other[arm].bar, "techqa executed")
            n_ce = len(cells[("techqa computed", arm)].keys) + len(cells[("techqa executed", arm)].keys)
            if n_ce != len(tq_other[arm].keys):
                raise Stop(f"{arm}: computed + executed is not step 27b's control")
            say(f"    {ARM[arm]}: CommonsenseQA {len(csqa[arm].keys):,}; techqa computed "
                f"{len(cells[('techqa computed', arm)].keys):,} + executed {len(cells[('techqa executed', arm)].keys):,} = "
                f"{len(tq_other[arm].keys):,} (= step 27b's)")
        say("    PASS")

        out = OrderedDict()
        for (cn, arm), cell in cells.items():
            m29.put(cell, scores, ["CRADLE", TRAJF])
            names = [cell.bar, "CRADLE", TRAJF, "E"]
            res = m27.run_engine(m29.engine(cell, names), s27)
            pos, neg = m27.counts(res)
            a4 = m27.delta(res, 1, 2, 0)
            reg = m27.delta(res, 1, 0, 0)
            a4L, regL = m27.delta(res, 1, 2, S_L), m27.delta(res, 1, 0, S_L)
            e_all = m27.auc(res, 3, 0)
            out[f"{cn}|{arm}"] = OrderedDict([
                ("bar", cell.bar), ("n", OrderedDict([("all wrong", pos[0]), ("locked_in", pos[S_L]), ("correct", neg)])),
                ("auroc_all_wrong", OrderedDict((d, m27.auc(res, k, 0)) for k, d in enumerate(names))),
                ("A4", dict(a4, reading=reading(a4))), ("registered", dict(reg, reading=registered_reading(reg))),
                ("A4_locked_in", a4L), ("registered_locked_in", regL),
                ("E_vs_chance", dict(e_all, reading="holds 0.5" if e_all["lo"] <= 0.5 <= e_all["hi"] else
                                     ("above 0.5" if e_all["lo"] > 0.5 else "below 0.5"))),
                ("fixed_reading_applies", cn in ("commonsenseqa", "techqa computed+executed"))])

        section("THE FIXED READING (amendment A4) - CRADLE - trajectory-only fusion, all wrong answers")
        say(f"    {'control':<34}{'CRADLE':>8}{'traj':>7}{'delta':>8}  {'95% CI':<16}reading")
        for key, v in out.items():
            if not v["fixed_reading_applies"]:
                continue
            cn, arm = key.split("|")
            a = v["auroc_all_wrong"]
            d = v["A4"]
            say(f"    {cn + ', ' + ARM[arm]:<34}{pct(a['CRADLE']['est']):>8}{pct(a[TRAJF]['est']):>7}{dpct(d['est']):>8}  "
                f"{iv(d['lo'], d['hi'], True):<16}{d['reading']}")
        section("24a section 7 AS REGISTERED - CRADLE - bar (includes the trajectory-fusion gain)")
        for key, v in out.items():
            if not v["fixed_reading_applies"]:
                continue
            cn, arm = key.split("|")
            d = v["registered"]
            say(f"    {cn + ', ' + ARM[arm]:<34}CRADLE - {v['bar']} {dpct(d['est']).strip()} {iv(d['lo'], d['hi'], True)}: "
                f"{d['reading']}")
        section("DESCRIPTIVE - locked-in, E against chance, computed and executed apart")
        say(f"    {'control':<34}{'n wrong':>8}{'E all wrong':>13}  {'95% CI':<16}{'vs 0.5':<11}{'A4 on locked_in':>16}")
        for key, v in out.items():
            cn, arm = key.split("|")
            e, dl = v["E_vs_chance"], v["A4_locked_in"]
            say(f"    {cn + ', ' + ARM[arm]:<34}{v['n']['all wrong']:>8,}{pct(e['est']):>13}  {iv(e['lo'], e['hi']):<16}"
                f"{e['reading']:<11}{dpct(dl['est']):>10} {iv(dl['lo'], dl['hi'], True)}")
        section("THE WORDING (24a 8, rule 3)")
        named = [k for k, v in out.items() if v["fixed_reading_applies"] and v["A4"]["reading"] != "no evidence gain"]
        if not named:
            say("    Every control: no evidence gain. Evidence adds nothing where retrieval cannot verify the answer,")
            say("    as 24a expected; no control is named beside the primary result.")
        else:
            for k in named:
                cn, arm = k.split("|")
                say(f"    {cn}, {ARM[arm]}: {out[k]['A4']['reading']} ({dpct(out[k]['A4']['est']).strip()} points), named "
                    f"beside the primary result")
        section("PHASE T (Ankur's rule: flagged)")
        say("    - techqa computed / executed use T11's labels and T12's folds (certified). Nothing in Phase T is")
        say("      written. A6: AUROCs, counts and digests only.")
        doc = OrderedDict([("format", FORMAT), ("step", STEP), ("design", DESIGN),
                           ("inputs", OrderedDict(pins)), ("controls", out), ("named", named)])
        jb = (json.dumps(m27.strip(doc), indent=1) + "\n").encode("utf-8")
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["analysis", "control", "arm", "set", "quantity", "estimate", "ci_lo", "ci_hi", "reading"])
        for key, v in out.items():
            cn, arm = key.split("|")
            for an, q, s, x in (("A4 fixed reading", "CRADLE - trajectory fusion", "all wrong", v["A4"]),
                                ("24a as registered", "CRADLE - bar", "all wrong", v["registered"]),
                                ("descriptive", "CRADLE - trajectory fusion", "locked_in", v["A4_locked_in"]),
                                ("descriptive", "CRADLE - bar", "locked_in", v["registered_locked_in"]),
                                ("descriptive", "E AUROC", "all wrong", v["E_vs_chance"])):
                w.writerow([an, cn, arm, s, q, repr(x["est"]), repr(x["lo"]), repr(x["hi"]), x.get("reading", "")])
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
        say("  STEP 30 COMPLETE. Send this report to Claude.")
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
class _Base(m29b._Base):
    def setUp(self):
        super().setUp()
        code, rep = self.run29b()
        assert code in (0, 1), rep[-2000:]
        tables = Path(self.paths.out_dir) / "tables"
        self.setup30 = Setup(s29b=self.setup29b, step29b_tables=OrderedDict(
            (n, t14.file_sha(tables / n)) for n in STEP29B_TABLES), lock_ok=lambda d: True)

    def run30(self, setup: Optional[Setup] = None) -> Tuple[int, str]:
        QUIET[0] = True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = run_30(self.paths, setup or self.setup30)
        finally:
            QUIET[0] = False
        return code, (Path(self.paths.out_dir) / REPORT).read_text(encoding="utf-8")

    def stops(self, needle: str, setup: Optional[Setup] = None) -> str:
        code, rep = self.run30(setup)
        self.assertEqual(code, 2, rep[-2000:])
        self.assertIn(needle, rep)
        self.assertFalse((Path(self.paths.out_dir) / "tables" / OUT_JSON).exists())
        return rep


class TestParts(unittest.TestCase):

    def test_pin(self):
        self.assertEqual(lf_sha256(HERE / STEP29B[0]), STEP29B[1])

    def test_readings(self):
        self.assertEqual(reading({"lo": -0.01, "hi": 0.02}), "no evidence gain")
        self.assertTrue(reading({"lo": 0.01, "hi": 0.02}).startswith("evidence gain"))
        self.assertTrue(reading({"lo": -0.03, "hi": -0.01}).startswith("evidence loss"))
        self.assertEqual(registered_reading({"lo": 0.01, "hi": 0.03}), "gain over the bar")


class TestRun(_Base):

    def test_pass(self):
        code, rep = self.run30()
        self.assertEqual(code, 0, rep[-3000:])
        tables = Path(self.paths.out_dir) / "tables"
        doc = json.loads((tables / OUT_JSON).read_text())
        self.assertEqual(len(doc["controls"]), 8)
        for k, v in doc["controls"].items():
            a = v["auroc_all_wrong"]
            self.assertAlmostEqual(v["A4"]["est"], a["CRADLE"]["est"] - a[TRAJF]["est"], places=12)
            self.assertAlmostEqual(v["registered"]["est"], a["CRADLE"]["est"] - a[v["bar"]]["est"], places=12)
            self.assertEqual(v["A4"]["reading"], reading(v["A4"]))
        self.assertEqual(doc["named"], [k for k, v in doc["controls"].items()
                                        if v["fixed_reading_applies"] and v["A4"]["reading"] != "no evidence gain"])
        self.assertLess(rep.index("THE FIXED READING (amendment A4)"), rep.index("24a section 7 AS REGISTERED"))
        self.assertIn("includes the trajectory-fusion gain", rep)
        # CRADLE in the controls = step 28's certified scores (the by-hand check of one control's AUROC)
        d28 = json.loads((tables / "step28_cradle.json").read_text())
        for arm in ARMS:
            self.assertAlmostEqual(doc["controls"][f"commonsenseqa|{arm}"]["auroc_all_wrong"]["CRADLE"]["est"],
                                   d28["controls"][f"commonsenseqa|{arm}"]["auroc"]["CRADLE"]["all wrong"]["est"], places=12)
        code2, rep2 = self.run30()
        self.assertIn("(unchanged)", rep2)

    def test_lock_required(self):
        self.stops("LEAKAGE LOCK did not pass", replace(self.setup30, lock_ok=lambda d: False))

    def test_default_lock_rule(self):
        self.assertFalse(Setup().lock_ok({"lock": "FAIL"}))
        self.assertTrue(Setup().lock_ok({"lock": "PASS"}))

    def test_pin29b(self):
        self.stops("is not its step's table", replace(self.setup30, step29b_tables=OrderedDict(
            (n, "0" * 64) for n in STEP29B_TABLES)))

    def test_refit(self):
        orig = m29.oof

        def bent(fs, X, tl):
            return orig(fs, X, tl)[::-1].copy()
        with mock.patch.object(m29, "oof", bent):
            self.stops("trajectory-only fusion refitted differs")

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
    ap = argparse.ArgumentParser(description="Step 30 - the negative controls")
    ap.add_argument("--test", action="store_true")
    if ap.parse_args(argv).test:
        return run_tests()
    return run_30()


if __name__ == "__main__":
    sys.exit(main())
