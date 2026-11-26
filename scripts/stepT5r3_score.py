#!/usr/bin/env python3
r"""
Round 3 (D43): the same computation as round 2's scoring, over round 3's
sealed sheets in data\techqa\human\t5r3\; S1 is 175 grounded items.

Phase T, step T5, round 3 - scoring the sealed sheets
=====================================================

    python scripts\stepT5r3_score.py --test
    python scripts\stepT5r3_score.py --score --opened no

Reads the sealed sheets through the T5 tool's
own functions, configured by the round's worksheet script
(both pinned by code digest), and computes what round 1's T5c computed for
accuracy, under the same registered criterion. There is no reliability figure:
round 2 has no retest (D42).

WHAT IT COMPUTES (rules S1-S6, written 2026-11-17 before this script ran)
-------------------------------------------------------------------------
S1  Primary: Ankur's share of valid = y over the 325 S1 items in Phase 2, with a
    Wilson 95% interval; criterion >= 0.90 required, 0.95 target; the point
    estimate decides (section 8's wording, T5c's criterion_text).
S2  Also: the stratum-weighted estimate with the frame's stratum sizes (round 3: Q1's 831 items) (a
    stratified bootstrap interval, 10,000 draws, seed 20260909, not registered
    and labelled so); accuracy per domain, per kind, and per grounded domain,
    with Wilson intervals; the counts of each reason code.
S3  Phase 1, descriptive and "not strictly blind": the shares of c / w / a / d
    over all 365 items, per part, over S1, and without the exposed items.
S4  The 40 forced items apart (keeps, T4c2 fixes, T5d fixes).
S5  D24: every item marked n is "invalid", the rest "valid";
    data\techqa\checks\t5r2_items.jsonl lists every item with its codes and
    status (no answer, no note), write-once and deterministic.
S6  --opened records Ankur's answer (no / yes / unsure) to whether he opened
    the sample, the batch, drafts\, checks\, the T4c2 spec or the .v2 block
    before his Phase 2 seal. It is printed; it changes no figure.

D43 (Ankur, 2026-11-17): the criterion fails, so T7's grounded items are revised
and checked again (round 3); the report says so when it fails.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import unittest
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                             # pragma: no cover
        pass

from src import config, techqa                                       # noqa: E402

r2 = importlib.import_module("stepT5r3_human_worksheet")   # round 3's tool
t5c = importlib.import_module("stepT5c_score")
t5 = r2.t5

R2_CODE = "09ef4c9f4f8cf058a4bab8fa88de6c372e398b9daa3e2f9c88ca975ae7e1b8ce"
T5C_CODE = "a02082c111ee1753ca69d473a165f5ba4501efae937d021a1626dd6af88f3f1a"
WHO = "ankur"
ITEMS_FORMAT = "techqa-t5r3-items/1"
OPENED = ("no", "yes", "unsure")
REQUIRED, TARGET = 0.90, 0.95

# Round 3's records (the packet report and the three seal reports, 2026-11-17/18).
RECORDS: "OrderedDict[str, str]" = OrderedDict([
    ("t5_sample.json", "fe4ba9fb731a26845d40b1d6d7ab63d607448bc6c0b9a2989bd47fd97eb9d08e"),
    ("t5_packet_index.json", "67ac060645540a2b188d8f61274e2659141d1f701b370f51c367cbd44e2afec5"),
    ("seal 1A", "e4c830e6d31211df84db8e5edd80a40042be84ab0b3a5c06138f234d42014dc7"),
    ("seal 1B", "adb74438636002a65eced499e97c6c3257ef62d3eeabc72bab2c42784a67a828"),
    ("seal 2", "7e6a67d93e330d5723394fefb016317beb5b72624919ecd31b7944c6529c1c3a"),
])
ITEMS_SHA256 = "2d9655d220c3db781998142f34f05bcc6df4814fe8c3ccd6be0416caea2217d3"

_lines: List[str] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    _lines.append(text)


class Stop(RuntimeError):
    pass


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n")).hexdigest()


def items_path(paths) -> Path:
    return paths.techqa_dir / "checks" / "t5r3_items.jsonl"


# ---------------------------------------------------------------------------

def collect(paths) -> dict:
    """The sealed data, every file checked against its seal and RECORDS."""
    r2.configure()
    r2.guard(paths)
    st = t5.load_state(paths, t5.PINS)
    for stage in t5.STAGES:
        if (stage, WHO) not in st.seals:
            raise Stop(f"stage {stage} is not sealed; scoring waits for the Phase 2 seal")
    got = OrderedDict([
        ("t5_sample.json", t5.file_sha(paths.sample)),
        ("t5_packet_index.json", t5.file_sha(paths.index))])
    for stage in t5.STAGES:
        rec = st.seals[(stage, WHO)]
        data = t5.sealed_text(paths, st, stage, WHO)          # checks the file against its seal
        if hashlib.sha256(data).hexdigest() != rec["sha256"]:
            raise Stop(f"the returned sheet of stage {stage} is not the sealed file")
        got[f"seal {stage}"] = rec["sha256"]
    bad = [k for k, v in RECORDS.items() if got.get(k) != v]
    if bad:
        raise Stop(f"not the recorded files: {', '.join(bad)}")
    batch = [json.loads(x) for x in paths.batch.read_text(encoding="utf-8").splitlines() if x]
    return dict(st=st, rows=st.rows, files=got,
                marks=t5.phase2_marks(paths, st, WHO),
                answers=t5.phase1_answers(paths, st, WHO),
                sizes=Counter((it["domain"], it["source"]["kind"]) for it in r2.frame_and_forced(
                    batch, t5.read_jsonl(paths.decisions), t5.read_jsonl(paths.r2items))[0]))


def acc_line(label: str, rows: Sequence[dict], marks: Dict[str, dict]) -> None:
    k = sum(1 for r in rows if marks[r["n"]]["valid"] == "y")
    n = len(rows)
    lo, hi = t5c.wilson(k, n)
    say(f"    {label:<24} {k:4d} / {n:<4d} = {k / n:.3f}  {t5c.fmt_ci(lo, hi)}")


def items_bytes(d: dict) -> bytes:
    marks = d["marks"]
    head = OrderedDict([
        ("kind", "header"), ("format", ITEMS_FORMAT), ("round", 3), ("who", WHO),
        ("status_rule", "invalid when Phase 2 marked the item valid = n (D24); else valid"),
        ("inputs", d["files"]),
        ("counts", OrderedDict([
            ("items", len(d["rows"])), ("s1", sum(1 for r in d["rows"] if r["s1"])),
            ("s1_valid", sum(1 for r in d["rows"] if r["s1"] and marks[r["n"]]["valid"] == "y")),
            ("invalid", sum(1 for r in d["rows"] if marks[r["n"]]["valid"] == "n"))]))])
    lines = [json.dumps(head, ensure_ascii=False)]
    for r in d["rows"]:
        m = marks[r["n"]]
        lines.append(json.dumps(OrderedDict([
            ("qid", r["qid"]), ("n", r["n"]), ("part", r["part"]), ("s1", r["s1"]),
            ("domain", r["domain"]), ("kind", r["kind"]), ("forced", r["forced"]),
            ("exposed", bool(r.get("exposed_by"))),
            ("phase2", OrderedDict([("match", m["match"]), ("valid", m["valid"]),
                                    ("reason", m["reason"])])),
            ("status", "invalid" if m["valid"] == "n" else "valid")]), ensure_ascii=False))
    return ("\n".join(lines) + "\n").encode("utf-8")


def run_score(opened: str, paths=None, items_pin: Optional[str] = None) -> int:
    paths = paths or r2.Paths()
    items_pin = ITEMS_SHA256 if items_pin is None else items_pin
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T5, round 3: scoring the sealed sheets")
    say("=" * 78)
    report = paths.out_dir / "stepT5r3_score.txt"
    try:
        for name, mod, pin in (("stepT5r3_human_worksheet.py", r2, R2_CODE),
                               ("stepT5c_score.py", t5c, T5C_CODE)):
            if code_digest(Path(mod.__file__)) != pin:
                raise Stop(f"{name} is not the pinned file")
        d = collect(paths)
    except (Stop, t5.Stop, r2.r2.Stop) as exc:
        say(f"  STATUS: STOPPED - {exc}")
        paths.out_dir.mkdir(parents=True, exist_ok=True)
        report.write_text("\n".join(_lines) + "\n", encoding="utf-8")
        return 2
    rows, marks = d["rows"], d["marks"]
    s1 = [r for r in rows if r["s1"]]
    say("  THE SEALED SHEETS (each read through its seal record)")
    for k, v in d["files"].items():
        say(f"    {k:<22} {v}  = the record")
    say(f"  opened before the Phase 2 seal (S6): {opened}")
    say("")
    k = sum(1 for r in s1 if marks[r["n"]]["valid"] == "y")
    lo, hi = t5c.wilson(k, len(s1))
    verdict = t5c.criterion_text(k / len(s1), lo, REQUIRED, TARGET)
    say("  ACCURACY (primary; an author check, not independent, not blind)")
    say(f"    S1, Phase 2: {k} of {len(s1)} valid = {k / len(s1):.3f}, Wilson 95% "
        f"{t5c.fmt_ci(lo, hi)}")
    say(f"    criterion >= {REQUIRED:.2f} (target {TARGET:.2f}): {verdict}")
    groups = {}
    for r in s1:
        groups.setdefault((r["domain"], r["kind"]), []).append(marks[r["n"]]["valid"] == "y")
    total = sum(d["sizes"][g] for g in groups)
    shares = {g: d["sizes"][g] / total for g in groups}
    point = sum(shares[g] * sum(v) / len(v) for g, v in groups.items())
    boot = t5c.stratified_accuracy_bootstrap(groups, shares)
    blo, bhi, _ = t5c.percentile(boot)
    say(f"    stratum-weighted (the frame's sizes): {point:.3f}, stratified bootstrap "
        f"{t5c.fmt_ci(blo, bhi)} (interval not registered)")
    say("  by domain")
    for dom in techqa.DOMAINS:
        acc_line(dom, [r for r in s1 if r["domain"] == dom], marks)
    say("  by kind")
    for kind in techqa.KINDS:
        sub = [r for r in s1 if r["kind"] == kind]
        if sub:
            acc_line(kind, sub, marks)
    say("  grounded, by domain")
    for dom in techqa.DOMAINS:
        acc_line(dom, [r for r in s1 if r["domain"] == dom and r["kind"] == "grounded"], marks)
    rc = Counter(marks[r["n"]]["reason"] for r in rows if marks[r["n"]]["valid"] == "n")
    rc1 = Counter(marks[r["n"]]["reason"] for r in s1 if marks[r["n"]]["valid"] == "n")
    say("  reason codes of the n marks: S1 " + ", ".join(f"{c} {rc1[c]}" for c in "WMAUO")
        + "; all items " + ", ".join(f"{c} {rc[c]}" for c in "WMAUO"))
    say("")
    say("  FORCED ITEMS (S4; not in the estimate)")
    forced = [r for r in rows if r["forced"]]
    for label, sub in (("all forced", forced),
                       ("  added (not drawn)", [r for r in forced if not r["s1"]])):
        acc_line(label, sub, marks)
    bad = [r["qid"] for r in forced if marks[r["n"]]["valid"] == "n"]
    say(f"    forced items marked n: {', '.join(bad) if bad else 'none'}")
    say("")
    say('  PHASE 1 (S3; descriptive, "not strictly blind"): match codes c / w / a / d')
    for label, sub in (("all items", rows),
                       ("  part A", [r for r in rows if r["part"] == "1A"]),
                       ("  part B", [r for r in rows if r["part"] == "1B"]),
                       ("S1", s1),
                       ("all, without exposed", [r for r in rows if not r.get("exposed_by")])):
        c = Counter(marks[r["n"]]["match"] for r in sub)
        say(f"    {label:<24} n {len(sub):3d}   " + "  ".join(
            f"{x} {c[x]:3d} ({c[x] / len(sub):.3f})" for x in "cwad"))
    say("")
    data = items_bytes(d)
    digest = hashlib.sha256(data).hexdigest()
    path = items_path(paths)
    fails = []
    if items_pin not in ("PIN_ITEMS", digest):
        fails.append(f"the items file has sha256 {digest[:16]}..., Claude's sandbox built "
                     f"{items_pin[:16]}...")
    if path.exists() and path.read_bytes() != data:
        fails.append(f"{path.name} exists with other content")
    if fails:
        for f in fails:
            say(f"  STOPPED - {f}")
        report.write_text("\n".join(_lines) + "\n", encoding="utf-8")
        return 2
    if not path.exists():
        t5.write_atomic(path, data)
        t5.write_atomic(path.with_suffix(".sha256"), f"{digest}  {path.name}\n".encode())
    n_inv = sum(1 for r in rows if marks[r["n"]]["valid"] == "n")
    say(f"  D24 (S5): {n_inv} items invalid ({sum(1 for r in s1 if marks[r['n']]['valid'] == 'n')}"
        f" of them S1); {path.name} sha256 {digest}")
    say("")
    if k / len(s1) < REQUIRED:
        say("  T5 round 3's LOCK FAILS (Q6). D43: option B - T7's grounded items that no")
        say("  human checked leave v1.0.")
    else:
        say("  T5 round 3's LOCK passes (Q6): D43's option A stands; D24, then the freeze.")
    say("  STATUS: SCORED - send this report to Claude.")
    say("  (No question, gold, answer or note is printed.)")
    say("=" * 78)
    report.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {report}")
    return 0


class Tests(unittest.TestCase):

    def test_pins(self):
        self.assertEqual(code_digest(Path(r2.__file__)), R2_CODE)
        self.assertEqual(code_digest(Path(t5c.__file__)), T5C_CODE)

    def test_criterion_wording(self):
        self.assertTrue(t5c.criterion_text(0.88, 0.84, 0.90, 0.95).startswith("FAILS"))
        self.assertIn("does not clear", t5c.criterion_text(0.92, 0.88, 0.90, 0.95))

    def test_wilson(self):
        lo, hi = t5c.wilson(286, 325)
        self.assertAlmostEqual(lo, 0.840, places=3)
        self.assertAlmostEqual(hi, 0.911, places=3)
        lo, hi = t5c.wilson(163, 175)
        self.assertAlmostEqual(lo, 0.884, places=3)

    def test_items_file_has_no_text(self):
        d = dict(files={"x": "y"}, rows=[{"qid": "a_1", "n": "001", "part": "1A", "s1": True,
                                          "domain": "physics", "kind": "grounded",
                                          "forced": None}],
                 marks={"001": {"match": "a", "valid": "n", "reason": "A", "note": "SECRET"}})
        b = items_bytes(d)
        self.assertNotIn(b"SECRET", b)
        self.assertIn(b'"status": "invalid"', b)
        self.assertEqual(b, items_bytes(d))


def main() -> int:
    ap = argparse.ArgumentParser(description="T5 round 3 - scoring")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--score", action="store_true")
    ap.add_argument("--opened", choices=OPENED)
    a = ap.parse_args()
    if a.test:
        return 0 if unittest.main(argv=[sys.argv[0], "-v"], exit=False).result.wasSuccessful() else 1
    if not a.opened:
        ap.error("--score needs --opened no|yes|unsure")
    return run_score(a.opened)


if __name__ == "__main__":
    sys.exit(main())
