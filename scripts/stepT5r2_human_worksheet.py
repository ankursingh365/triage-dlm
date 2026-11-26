#!/usr/bin/env python3
r"""
Phase T, step T5, round 2 - the human check of the second batch
===============================================================

    python scripts\stepT5r2_human_worksheet.py --test
    python scripts\stepT5r2_human_worksheet.py --packet            # the sample + part A
    python scripts\stepT5r2_human_worksheet.py --status
    python scripts\stepT5r2_human_worksheet.py --check-return 1A   # then 1B, then 2
    python scripts\stepT5r2_human_worksheet.py --seal 1A           # then 1B, then 2
    python scripts\stepT5r2_human_worksheet.py --release           # restore a missing file

Runs on the laptop; no GPU, no network. Round 2 checks the split "t4_batch2"
(2,017 items) the way round 1 checked "t4_batch1": Phase 1 closed book in two
parts, then Phase 2 open book, every returned sheet checked and sealed.

Why a new script
----------------
`scripts\stepT5_human_worksheet.py` is sealed, and its constants are round 1's.
This file **imports** it (code digest pinned) and runs its own functions - the
draw, the sheets, the blind and display locks, the parsers, the seals - after
setting the values below. No sheet logic is written twice.

**Round 1's folder, `data\techqa\human\t5\`, is never read or written here.**
Round 2 lives in `data\techqa\human\t5r2\`, and its reports are
`outputs\stepT5r2_*.txt`. The sheet files have the tool's own names
(`T5_1A_questions.txt`, ...): tell the rounds apart by the folder.

THE RULES OF ROUND 2 (written 2026-11-16, before the first draw)
================================================================
R1  The frame is t4_batch2 (pinned). The 13 (domain, kind) strata each give
    k = 25 items, ranked by sha256("techqa-T5r2:20261116:" + qid): 325 items
    (S1). Round 1's k = 50 for biology was 50 per domain; biology here is one
    stratum like the others, as claude/stepT7-composition.md section 4 planned.
R2  Forced items (H2, as in round 1: every keep and every fix of the
    adjudication), added when S1 did not draw them, reported apart and not in
    the accuracy estimate: T4c2's 14 keeps; T4c2's 24 fixed items; and the 8
    items T5d fixed after round 1, which no human has seen in their new form.
R3  The order within a part is by sha256("techqa-T5r2-order:20261116:" + qid).
    Parts, display, blind rule, marks, check and seal: H3 and H5-H9, unchanged.
R4  One annotator from the start: Ankur (A1's D23 is permanent). There is no
    labmate slot, so nothing needs amending. Part B is released when part A is
    sealed, Phase 2 when part B is sealed.
R5  No retest (D42, Ankur, 2026-11-15). The only test-retest is round 1's.
R6  Criterion, as registered and as amended by A1: accuracy = Ankur's share of
    valid = y over the S1 items in Phase 2; >= 0.90 required, 0.95 target,
    Wilson 95%; an author check, not independent and not blind.
R7  D24: every item marked valid = n is fixed or dropped, none kept.
R8  Known limits, stated now: (a) Ankur saw the round-1 versions of T5d's 8
    items with their golds, so his Phase 1 answers to them are not closed-book
    in the full sense; (b) the T4 reports he has read name qids and codes, never
    a question or a gold; (c) the index file's "inputs" keys carry the T5
    tool's own names - "t4_batch1.jsonl" holds t4_batch2's sha256 and
    "t4c_decisions.jsonl" holds t4c2_decisions' - because the sealed tool
    writes them; "split" and the sample's "batch_sha256" are round 2's.

Until his Phase 2 is sealed, Ankur opens neither t5r2\t5_sample.json, the
batch, drafts\, checks\ nor t4c2_spec.jsonl.
A6: the reports print item numbers, qids and counts - no question, no gold.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src import techqa                                               # noqa: E402

t5 = importlib.import_module("stepT5_human_worksheet")

T5_CODE_SHA256 = "72fca19d5dd27a240261d4e3bb5400ce5428fd9708ac28340c958e5c988e1a7c"
SPLIT = "t4_batch2"
BATCH_SHA256 = "f4bd33a623bc8bc40a963767d21923ef3d6154e72f54227276c9da7f41bf0adf"
DECISIONS_SHA256 = "2507face98420a755cdafb3ac0bd3b53f68b87d9f1af1451044632ae44e84b02"
T5D_SHA256 = "df23ae092bcdeefe6d42f11415b20aa03e6830338ac42162830138d37a549894"
SAMPLE_SEED = "techqa-T5r2:20261116:"
ORDER_SEED = "techqa-T5r2-order:20261116:"
WHO = "ankur"
N_S1, N_KEEPS, N_T4C2_FIXES, N_T5D_FIXES = 325, 14, 24, 8
# The tool's own key names (R8 c).
PINS = {"t4_batch1.jsonl": BATCH_SHA256, "t4c_decisions.jsonl": DECISIONS_SHA256}
# L5: the files of Claude's sandbox build (Python 3.13, Linux), 2026-11-16.
PACKET_PINS: Optional[Dict[str, str]] = {
    "t5_sample.json":
        "e9e457ca13f19ad6d16421d35bb58d50065242bcabea22fc4d98d05eec94e804",
    "T5_briefing.txt":
        "66bd7a1c362ee74d0415d56dbd4f0daef001722fb6a247c0b5bb488717f8e270",
    "T5_1A_questions.txt":
        "12cc6e407e943adb548425939fec10b2267487b882d1b8bf73615d6b43e52f62",
    "T5_1A_answers_ankur.txt":
        "f13c31f6f318ab9e8e482f24f2818acbf1406112430bac89b2b098cff2015dba",
    "T5_1B_questions.txt":
        "142c715bdf7772c7100e135d515a47cd4abbe2544c88d0a0d639c387fbf0a569",
    "T5_1B_answers_ankur.txt":
        "f9216ae1317babfe011d3f84df8885b14679e7a6b4104154b2775d306a4b6328",
}

CRITERIA = OrderedDict([
    ("round", 2),
    ("primary", "accuracy: Ankur's share of valid = y over the S1 items in Phase 2, reported "
                "as an author check, not an independent or blind one (A1, D23)"),
    ("accuracy_required", 0.90),
    ("accuracy_target", 0.95),
    ("accuracy_interval", "Wilson score, 95%"),
    ("reliability", "none in round 2: the retest was dropped by D42 (Ankur, 2026-11-15); "
                    "the only test-retest is round 1's, on 100 of its 350 items"),
    ("invalid_items", "D24: every item marked valid = n is fixed or dropped; none is kept"),
    ("annotators", [WHO]),
    ("decides", "the point estimate"),
])


class Stop(RuntimeError):
    pass


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n")).hexdigest()


@dataclass
class Paths(t5.Paths):
    """Round 2's tree. Nothing here points into human\\t5\\."""

    @property
    def t5(self) -> Path:
        return self.techqa_dir / "human" / "t5r2"

    @property
    def batch(self) -> Path:
        return self.techqa_dir / "drafts" / f"{SPLIT}.jsonl"

    @property
    def decisions(self) -> Path:
        return self.techqa_dir / "checks" / "t4c2_decisions.jsonl"

    @property
    def t5d(self) -> Path:
        return self.techqa_dir / "human" / "t5d" / "t5d_outcomes.jsonl"

    def report(self, name: str) -> Path:
        return self.out_dir / name.replace("stepT5_", "stepT5r2_", 1)


def read_inputs(paths: Paths, pins: Dict[str, str]) -> "t5.Inputs":
    """Round 2's inputs, in the shape the tool expects (R1, R2)."""
    if SPLIT not in techqa.SPLITS:
        raise t5.Stop(f'src\\techqa.py has no split "{SPLIT}"; run '
                      f"stepT4d2_assemble_batch.py --register")
    if techqa.split_path(SPLIT).resolve() != paths.batch.resolve():
        raise t5.Stop(f'the split "{SPLIT}" points to {techqa.split_path(SPLIT)}')
    for p in (paths.batch, paths.decisions, paths.t5d):
        if not p.exists():
            raise t5.Stop(f"{p} is missing")
    fails: List[str] = []
    for name, p, pin in ((paths.batch.name, paths.batch, pins["t4_batch1.jsonl"]),
                         (paths.decisions.name, paths.decisions, pins["t4c_decisions.jsonl"]),
                         (paths.t5d.name, paths.t5d, pins.get("t5d", T5D_SHA256))):
        if t5.file_sha(p) != pin:
            fails.append(f"{name}: sha256 {t5.file_sha(p)[:16]}..., expected {pin[:16]}...")
    manifest = paths.batch.with_suffix(".sha256")
    listed = manifest.read_text(encoding="utf-8").split()[:1] if manifest.exists() else []
    if listed != [t5.file_sha(paths.batch)]:
        fails.append(f"{paths.batch.name} does not match its manifest")
    dec = [d for d in t5.read_jsonl(paths.decisions) if d.get("kind") != "header"]
    keeps = [d["qid"] for d in dec if d.get("outcome") == "keep"]
    fixes = [d["fix"]["new_qid"] for d in dec if d.get("outcome") == "fix"]
    t5d = [r["new_item"]["qid"] for r in t5.read_jsonl(paths.t5d)
           if r.get("kind") != "header" and r.get("outcome") == "fix"]
    items = t5.read_jsonl(paths.batch)
    qids = {it["qid"] for it in items}
    for q in keeps + fixes + t5d:
        if q not in qids:
            fails.append(f"{q}: forced into T5, but not in the batch")
    inp = t5.Inputs(items, keeps, fixes + t5d, fails)
    inp.t5d = t5d                                   # for this script's own report
    return inp


# R3/H6 (b): the briefing is round 1's, with three passages reworded - two because
# a sample item's gold occurred in them (which words is not recorded: that would
# itself be a hint), one because round 2 has no second person to keep apart from.
BRIEFING_LINES = OrderedDict([
    ("An invented example (", ["An invented example (not in the set):"]),
    ("For every question you will mark", ["For every question you will mark:"]),
    ("- Work alone. Do not discuss", ["- Work alone. Do not discuss any question with anyone until you have",
                                      "  returned your Phase 2 marks."]),
    ("  until you have returned your Phase 2 marks. Ankur", []),
    ("  about the procedure only.", []),
])


def briefing_text(rows) -> str:
    out: List[str] = []
    used = set()
    for ln in _briefing_round1(rows).rstrip("\n").split("\n"):
        for start, new in BRIEFING_LINES.items():
            if ln.startswith(start):
                out += new
                used.add(start)
                break
        else:
            out.append(ln)
    if used != set(BRIEFING_LINES):
        raise t5.Stop("round 1's briefing is not the text round 2's rewording expects")
    return "\n".join(out) + "\n"


_briefing_round1 = t5.briefing_text


def configure() -> None:
    """Round 2's values in the sealed tool (R1-R6). Idempotent."""
    t5.SPLIT = SPLIT
    t5.PINS = dict(PINS)
    t5.SAMPLE_SEED, t5.ORDER_SEED = SAMPLE_SEED, ORDER_SEED
    t5.K_BY_STRATUM = {}
    t5.WHO = (WHO,)
    t5.AMENDMENTS = {}
    t5.CRITERIA = CRITERIA
    t5.PACKET_PINS = PACKET_PINS
    t5.read_inputs = read_inputs
    t5.briefing_text = briefing_text
    if not getattr(t5.say, "round2", False):
        first_say = t5.say

        def say(text: str = "") -> None:               # R5: the tool's line assumes a retest
            first_say(text.replace(
                "'s Phase 2 sheet and retest are sealed: T5c (scoring) comes next",
                "'s Phase 2 sheet is sealed; round 2 has no retest (D42). Send the seal "
                "report to Claude: scoring comes next"))
        say.round2 = True
        t5.say = say
    if not getattr(t5.banner, "round2", False):
        first = t5.banner

        def banner(title: str) -> None:
            first(f"ROUND 2 - {title}")
        banner.round2 = True
        t5.banner = banner


def guard(paths: Paths) -> None:
    got = code_digest(Path(t5.__file__))
    if got != T5_CODE_SHA256:
        raise Stop(f"stepT5_human_worksheet.py has code digest {got[:16]}..., the pinned one "
                   f"is {T5_CODE_SHA256[:16]}... - tell Claude; nothing was done")
    if paths.t5.name != "t5r2" or paths.t5 == t5.Paths(paths.techqa_dir, paths.out_dir).t5:
        raise Stop("round 2 must not touch round 1's folder")


def next_lines(paths: Paths) -> List[str]:
    return [
        "  NEXT (round 2: Ankur alone, R4)",
        f"    1. Your files are in {paths.outbox(WHO)}:",
        "         T5_briefing.txt, T5_1A_questions.txt, T5_1A_answers_ankur.txt",
        "       Part A is closed book: no books, notes, internet, AI assistant or code.",
        f"    2. When part A is filled in, save the answer sheet in {paths.returned_dir}",
        "       under the same name, then run",
        "         python scripts\\stepT5r2_human_worksheet.py --check-return 1A",
        "         python scripts\\stepT5r2_human_worksheet.py --seal 1A",
        "       The seal releases part B; part B's seal releases Phase 2.",
        "    3. Until your Phase 2 is sealed, open neither t5r2\\t5_sample.json, the batch,",
        "       drafts\\, checks\\ nor t4c2_spec.jsonl.",
    ]


def run_packet(paths: Optional[Paths] = None, pins=None, packet_pins=t5._DEFAULT) -> int:
    paths = paths or Paths()
    configure()
    try:
        guard(paths)
    except Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2
    echo = t5._echo[0]
    t5._echo[0] = False
    try:
        code = t5.run_packet(paths, pins or t5.PINS, packet_pins)
    finally:
        t5._echo[0] = echo
    report = paths.report("stepT5_packet.txt")
    lines = report.read_text(encoding="utf-8").splitlines()
    out: List[str] = []
    for ln in lines:
        if ln.startswith("  NEXT"):                       # the tool's NEXT names a labmate
            break
        if ln.startswith("  T4c       :"):
            ln = (f"  forced    : T4c2's {N_KEEPS} keeps and {N_T4C2_FIXES} fixes, and T5d's "
                  f"{N_T5D_FIXES} fixes (R2)")
        if ln.startswith("  forced (H2):"):
            ln = ln.replace("items from T4c (", "items (").replace(
                "fixed)", "fixed, T5d's 8 among them)")
        out.append(ln)
    if code == 0:
        out += next_lines(paths)
        out += ["  (A6: this report prints no question and no gold answer.)", "=" * 78]
    report.write_text("\n".join(out) + "\n", encoding="utf-8")
    if echo:
        print("\n".join(out))
        print(f"\nSaved to {report}")
    return code


def run(mode: str, stage: Optional[str] = None, paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    configure()
    try:
        guard(paths)
    except Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2
    if mode == "status":
        return t5.run_status(paths, t5.PINS)
    if mode == "release":
        return t5.run_release(paths, t5.PINS)
    if mode == "check":
        return t5.run_check(stage, WHO, paths, t5.PINS)
    return t5.run_seal(stage, WHO, paths, t5.PINS)


# ===========================================================================
# Tests
# ===========================================================================

class Tests(unittest.TestCase):

    def setUp(self):
        configure()

    def test_round_2_values_are_set_in_the_tool(self):
        self.assertEqual(t5.SPLIT, "t4_batch2")
        self.assertEqual(t5.WHO, ("ankur",))
        self.assertEqual(t5.k_for("biology", "grounded"), 25)
        self.assertEqual(t5.AMENDMENTS, {})
        self.assertIs(t5.read_inputs, read_inputs)
        self.assertNotEqual(t5.rank_key(t5.SAMPLE_SEED, "phy_10100"),
                            t5.rank_key("techqa-T5:20260909:", "phy_10100"))

    def test_the_briefing_is_round_1s_but_for_three_passages(self):
        rows = [{"n": "001", "part": "1A"}, {"n": "002", "part": "1B"}]
        old = _briefing_round1(rows).split("\n")
        new = briefing_text(rows).split("\n")
        self.assertEqual(len(old) - len(new), 1)
        self.assertEqual(len([ln for ln in new if ln not in old]), 4)
        self.assertNotIn("Ankur", "\n".join(new))

    def test_round_1_folder_is_out_of_reach(self):
        p = Paths()
        self.assertEqual(p.t5.name, "t5r2")
        for q in (p.sample, p.index, p.seals, p.returned_dir, p.outbox(WHO)):
            self.assertIn("t5r2", q.parts)
            self.assertNotIn("t5", q.parts)
        self.assertEqual(p.report("stepT5_seal_2_ankur.txt").name, "stepT5r2_seal_2_ankur.txt")
        guard(p)

    def test_no_retest_and_one_annotator(self):
        st = t5.State({}, {}, [], {("1A", WHO): {}, ("1B", WHO): {},
                                   ("2", WHO): {"sealed_at": "2026-01-01T00:00:00+05:30"}},
                      {("1B", WHO): {}, ("2", WHO): {}})
        self.assertEqual(t5.annotators(st), (WHO,))
        self.assertEqual(t5.due_releases(st), [])               # no stage R, ever
        st2 = t5.State({}, {}, [], {("1A", WHO): {}}, {})
        self.assertEqual(t5.due_releases(st2), [("1B", WHO)])

    def test_the_draw_takes_25_per_stratum_and_adds_forced_items(self):
        items = [{"qid": f"{p}_{s}{i:04d}", "domain": d, "source": {"kind": k}}
                 for d, p in (("physics", "phy"), ("biology", "bio"))
                 for k, s in (("grounded", 1), ("computed", 2)) if not (d, k) == ("biology", "computed")
                 for i in range(60)]
        ranked = sorted((it for it in items if it["qid"].startswith("bio")),
                        key=lambda it: t5.rank_key(SAMPLE_SEED, it["qid"]))
        last = ranked[-1]["qid"]
        rows = t5.draw_sample(items, [last], [])
        self.assertEqual(Counter((r["domain"], r["kind"]) for r in rows if r["s1"]),
                         {("physics", "grounded"): 25, ("physics", "computed"): 25,
                          ("biology", "grounded"): 25})
        added = [r for r in rows if not r["s1"]]
        self.assertEqual([r["qid"] for r in added], [last])
        self.assertEqual(added[0]["forced"], "keep")
        self.assertEqual([r["n"] for r in rows], [f"{i:03d}" for i in range(1, 77)])


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T5, round 2")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--packet", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--check-return", choices=t5.STAGES, metavar="STAGE")
    mode.add_argument("--seal", choices=t5.STAGES, metavar="STAGE")
    mode.add_argument("--release", action="store_true")
    ap.add_argument("--who", choices=(WHO,), default=WHO, help="always ankur in round 2")
    args = ap.parse_args()
    if args.test:
        return 0 if unittest.main(argv=[sys.argv[0], "-v"], exit=False
                                  ).result.wasSuccessful() else 1
    if args.packet:
        return run_packet()
    if args.status:
        return run("status")
    if args.release:
        return run("release")
    if args.check_return:
        return run("check", args.check_return)
    return run("seal", args.seal)


if __name__ == "__main__":
    sys.exit(main())
