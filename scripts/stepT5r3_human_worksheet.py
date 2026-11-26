#!/usr/bin/env python3
r"""
Phase T, step T5, round 3 - the human check of the revised grounded items (D43)
===============================================================================

    python scripts\stepT5r3_human_worksheet.py --test
    python scripts\stepT5r3_human_worksheet.py --packet
    python scripts\stepT5r3_human_worksheet.py --status
    python scripts\stepT5r3_human_worksheet.py --check-return 1A   # then 1B, then 2
    python scripts\stepT5r3_human_worksheet.py --seal 1A           # then 1B, then 2
    python scripts\stepT5r3_human_worksheet.py --release

Round 2 failed (0.880; grounded 0.789). D43: T7's grounded items were revised
(T7r) and this round checks the revised ones. Like round 2's tool, this file
imports the sealed T5 tool and runs its own draw, sheets, locks, parsers and
seals; it also reuses round 2's briefing (stepT5r2_human_worksheet.py, pinned).
Round 3 lives in `data\techqa\human\t5r3\`; rounds 1 and 2 are never touched.

THE RULES OF ROUND 3 (claude/stepT7-composition.md, D43; written 2026-11-17)
===========================================================================
Q1  The frame: the grounded items of t4_batch3 (pinned) that no human has
    seen - T7r's reviewed items, kept (619) or fixed (213) - less any item whose
    gold its own domain label shows on the sheet (H6 a; one, prog_10079, a
    question whose answer is "programming"). 831 items. Round 2's items and
    round 2's D24 fixes are not in it.
Q2  S1: in each of the 7 domains, the frame's items ranked by
    sha256("techqa-T5r3:20261117:" + qid), the first 25: 175 items.
Q3  Forced (H2): round 2's D24 fixes still in the batch (23; 21 grounded, 2
    computed; math_10182, which T7r's adjudication kept, among them), reported
    apart and not in the estimate. Ankur saw their earlier versions.
Q4  Order sha256("techqa-T5r3-order:20261117:" + qid); parts, display, blind
    rule, marks, check and seal: H3 and H5-H9. Part B holds the 2 computed
    forced items only.
Q5  One annotator (Ankur); no retest (D42).
Q6  Criterion: valid = y over the 175 S1 items in Phase 2 >= 0.90, Wilson 95%;
    the point estimate decides. If it fails, option B (D43).
Q7  D24 for every item marked n.
Until his Phase 2 is sealed, Ankur opens neither t5r3\t5_sample.json, the
batch, drafts\ nor checks\. A6: reports print numbers, qids and counts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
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

r2 = importlib.import_module("stepT5r2_human_worksheet")
t5 = r2.t5

T5_CODE = "72fca19d5dd27a240261d4e3bb5400ce5428fd9708ac28340c958e5c988e1a7c"
R2_CODE = "747f948ec3e21de7a48fe057d42111ca0574f0b99b4e7efd08f670554e5fc57c"
SPLIT = "t4_batch3"
BATCH_SHA256 = "0a7f2d88ea17c8a4977d6446f3b18bfb140a59e507d6558fc2c52883a898063d"
T7R_DECISIONS = "6fa126124fd170d6a759d41f93f3b5474e667a334a908a93523400c08e63407a"
R2_ITEMS = "8682be19defe7e1413df619b010eca8685e60c5e9dfc27bc97f74b3cf673b191"
ADJ = "5bbb827a57a2992a6f50b1eb14e6efd4f67f6f1194bdbf2b9c2b234e0d228450"
SAMPLE_SEED = "techqa-T5r3:20261117:"
ORDER_SEED = "techqa-T5r3-order:20261117:"
WHO = "ankur"
K = 25
N_FRAME, N_S1, N_FORCED = 831, 175, 23
PINS = {"t4_batch1.jsonl": BATCH_SHA256, "t4c_decisions.jsonl": T7R_DECISIONS}
# L5: Claude's sandbox build (Python 3.13, Linux), 2026-11-17.
PACKET_PINS: Optional[Dict[str, str]] = {
    "t5_sample.json":
        "fe4ba9fb731a26845d40b1d6d7ab63d607448bc6c0b9a2989bd47fd97eb9d08e",
    "T5_briefing.txt":
        "7c68ca6586b2eddbcaf92a64963ea773fd8aa2d880738964ba83b6bae2d55cb6",
    "T5_1A_questions.txt":
        "cc9d56b6cef33d56fb331733379f69364fd5fe3e0ffe79da005c05bcf64bccc0",
    "T5_1A_answers_ankur.txt":
        "d1f851af20cee8564b245cb1a25b78ba9056bca4ae7e601444ede095660b2bcd",
    "T5_1B_questions.txt":
        "815689fecf0a3340dabe37e15d1b30ec62dafa58654e22929925fa4a45c632ee",
    "T5_1B_answers_ankur.txt":
        "21133588ab6669bb3643f31580c2eedaa53481d500abab259c4c0207a133a855",
}

CRITERIA = OrderedDict([
    ("round", 3),
    ("primary", "accuracy: Ankur's share of valid = y over the 175 S1 items (grounded only) "
                "in Phase 2; an author check, not independent or blind (A1, D23)"),
    ("accuracy_required", 0.90),
    ("accuracy_target", 0.95),
    ("accuracy_interval", "Wilson score, 95%"),
    ("if_it_fails", "option B (D43): T7's grounded items that no human checked leave v1.0"),
    ("reliability", "none: no retest (D42)"),
    ("invalid_items", "D24: every item marked valid = n is fixed or dropped"),
    ("annotators", [WHO]),
    ("decides", "the point estimate"),
])


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n")).hexdigest()


@dataclass
class Paths(r2.Paths):
    @property
    def t5(self) -> Path:
        return self.techqa_dir / "human" / "t5r3"

    @property
    def batch(self) -> Path:
        return self.techqa_dir / "drafts" / f"{SPLIT}.jsonl"

    @property
    def decisions(self) -> Path:
        return self.techqa_dir / "checks" / "t7r_decisions.jsonl"

    @property
    def r2items(self) -> Path:
        return self.techqa_dir / "checks" / "t5r2_items.jsonl"

    @property
    def adjudication(self) -> Path:
        return self.techqa_dir / "checks" / "t7r_adjudication.jsonl"

    def report(self, name: str) -> Path:
        return self.out_dir / name.replace("stepT5_", "stepT5r3_", 1)


def frame_and_forced(items, decisions, r2_rows):
    seen = {r["qid"] for r in r2_rows if r.get("kind") != "header"}
    d24 = {d["fix"]["new_qid"] for d in decisions
           if d.get("group") == "d24" and d.get("outcome") == "fix"}
    qids = {it["qid"] for it in items}
    forced = [q for q in sorted(d24) if q in qids]
    frame = [it for it in items if t5.kind_of(it) == "grounded"
             and it["qid"] not in seen and it["qid"] not in d24
             and not label_shows_gold(it)]
    return frame, forced


def label_shows_gold(it: dict) -> bool:
    """Q1: the sheet shows each item's domain label (H5); an item whose gold is
    that label (e.g. 'programming') cannot be shown blind (H6 a)."""
    return t5.GoldMatcher(it["gold_answers"]).shows(t5.NormText(f"({t5.label_of(it['domain'])})"))


def briefing_text(rows) -> str:
    """Round 2's briefing with one more passage reworded: a number pattern in its
    example (H6 b) matched a sample item's answer form."""
    text = r2.briefing_text(rows)
    old = "Which gas makes up about 78% of the air we breathe?"
    if text.count(old) != 1:
        raise t5.Stop("round 2's briefing is not the text round 3's rewording expects")
    return text.replace(old, "Which gas makes up nearly 78% of the air we breathe?")


def read_inputs(paths: Paths, pins: Dict[str, str]):
    if SPLIT not in techqa.SPLITS or techqa.split_path(SPLIT).resolve() != paths.batch.resolve():
        raise t5.Stop(f'src\\techqa.py does not name the split "{SPLIT}" (T4d3 --register)')
    for p in (paths.batch, paths.decisions, paths.r2items, paths.adjudication):
        if not p.exists():
            raise t5.Stop(f"{p} is missing")
    fails: List[str] = []
    for name, p, pin in ((paths.batch.name, paths.batch, pins["t4_batch1.jsonl"]),
                         (paths.decisions.name, paths.decisions, pins["t4c_decisions.jsonl"]),
                         (paths.r2items.name, paths.r2items, R2_ITEMS),
                         (paths.adjudication.name, paths.adjudication, ADJ)):
        if t5.file_sha(p) != pin:
            fails.append(f"{name}: sha256 {t5.file_sha(p)[:16]}..., expected {pin[:16]}...")
    manifest = paths.batch.with_suffix(".sha256")
    if not manifest.exists() or manifest.read_text(encoding="utf-8").split()[:1] != [t5.file_sha(paths.batch)]:
        fails.append(f"{paths.batch.name} does not match its manifest")
    items = t5.read_jsonl(paths.batch)
    frame, forced = frame_and_forced(items, t5.read_jsonl(paths.decisions),
                                     t5.read_jsonl(paths.r2items))
    if (len(frame), len(forced)) != (N_FRAME, N_FORCED):
        fails.append(f"frame {len(frame)}, forced {len(forced)}; expected {N_FRAME}, {N_FORCED}")
    by = {it["qid"]: it for it in items}
    inp = t5.Inputs(frame + [by[q] for q in forced], [], forced, fails)
    return inp


def draw_sample(items, keeps, fixes):
    """Q2-Q4: S1 from the frame only; the forced items added apart."""
    forced = OrderedDict([(q, "keep") for q in keeps] + [(q, "fix") for q in fixes])
    frame = [it for it in items if it["qid"] not in forced]
    by_qid = {it["qid"]: it for it in items}
    rows: List[dict] = []
    for dom in techqa.DOMAINS:
        ranked = sorted((it for it in frame if it["domain"] == dom),
                        key=lambda it: t5.rank_key(SAMPLE_SEED, it["qid"]))
        if len(ranked) < K:
            raise t5.Stop(f"{dom}: {len(ranked)} frame items, fewer than {K}")
        for r, it in enumerate(ranked[:K]):
            rows.append({"qid": it["qid"], "domain": dom, "kind": "grounded", "s1": True,
                         "forced": None, "stratum_rank": r})
    for q, why in forced.items():
        it = by_qid[q]
        rows.append({"qid": q, "domain": it["domain"], "kind": t5.kind_of(it), "s1": False,
                     "forced": why, "stratum_rank": None})
    out: List[dict] = []
    for part, kinds in t5.PARTS.items():
        mine = sorted((r for r in rows if r["kind"] in kinds),
                      key=lambda r: t5.rank_key(ORDER_SEED, r["qid"]))
        for r in mine:
            out.append(dict(r, part=part, n=f"{len(out) + 1:03d}"))
    return out


def k_for(domain: str, kind: str) -> int:
    return K if kind == "grounded" else 0


def lock_sample(rows, inp) -> List[str]:
    fails = []
    got = Counter((r["domain"], r["kind"]) for r in rows if r["s1"])
    for d in techqa.DOMAINS:
        if got[(d, "grounded")] != K:
            fails.append(f"{d}: {got[(d, 'grounded')]} drawn, expected {K}")
    if any(r["kind"] != "grounded" for r in rows if r["s1"]):
        fails.append("S1 holds a non-grounded item")
    qids = [r["qid"] for r in rows]
    if len(set(qids)) != len(qids):
        fails.append("a qid occurs twice")
    forced = set(inp.keeps) | set(inp.fixes)
    if {r["qid"] for r in rows if not r["s1"]} != forced or any(r["s1"] and r["qid"] in forced
                                                                for r in rows):
        fails.append("the forced items are not exactly the added ones")
    if [r["n"] for r in rows] != [f"{i:03d}" for i in range(1, len(rows) + 1)]:
        fails.append("the numbers are not 001.. in order")
    if draw_sample(inp.items, inp.keeps, inp.fixes) != list(rows):
        fails.append("a second draw differs")
    return fails


def configure() -> None:
    r2.configure()                                    # the one-annotator, no-retest tool
    t5.SPLIT = SPLIT
    t5.PINS = dict(PINS)
    t5.SAMPLE_SEED, t5.ORDER_SEED = SAMPLE_SEED, ORDER_SEED
    t5.CRITERIA = CRITERIA
    t5.PACKET_PINS = PACKET_PINS
    t5.read_inputs = read_inputs
    t5.draw_sample = draw_sample
    t5.lock_sample = lock_sample
    t5.k_for = k_for
    t5.briefing_text = briefing_text
    if not getattr(t5.say, "round3", False):
        prev = t5.say

        def say(text: str = "") -> None:
            prev(text.replace("ROUND 2 - ", "ROUND 3 - ").replace(
                "round 2 has no retest (D42)", "round 3 has no retest (D42)"))
        say.round3 = True
        say.round2 = True                      # r2.configure() must not wrap it again
        t5.say = say


def guard(paths: Paths) -> None:
    if code_digest(Path(t5.__file__)) != T5_CODE or code_digest(Path(r2.__file__)) != R2_CODE:
        raise r2.Stop("the T5 tool or round 2's tool is not the pinned file; nothing was done")
    if paths.t5.name != "t5r3":
        raise r2.Stop("round 3 must not touch another round's folder")


def next_lines(paths: Paths) -> List[str]:
    return [
        "  NEXT (round 3: Ankur alone)",
        f"    1. Your files are in {paths.outbox(WHO)}:",
        "         T5_briefing.txt, T5_1A_questions.txt, T5_1A_answers_ankur.txt",
        "       The briefing is round 2's (one example reworded). Part A is closed book.",
        f"    2. Save the filled answer sheet in {paths.returned_dir} under the same name, then",
        "         python scripts\\stepT5r3_human_worksheet.py --check-return 1A",
        "         python scripts\\stepT5r3_human_worksheet.py --seal 1A",
        "       Part B (2 items) follows, then Phase 2.",
        "    3. Until your Phase 2 is sealed, open neither t5r3\\t5_sample.json, the batch,",
        "       drafts\\ nor checks\\.",
    ]


def run_packet(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    configure()
    try:
        guard(paths)
    except r2.Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2
    echo = t5._echo[0]
    t5._echo[0] = False
    try:
        code = t5.run_packet(paths, t5.PINS, PACKET_PINS)
    finally:
        t5._echo[0] = echo
    report = paths.report("stepT5_packet.txt")
    out = []
    for ln in report.read_text(encoding="utf-8").splitlines():
        if ln.startswith("  NEXT"):
            break
        ln = ln.replace("ROUND 2 - ", "ROUND 3 - ")
        if ln.startswith("  forced    :") or ln.startswith("  T4c       :"):
            ln = f"  forced    : round 2's D24 fixes still in the batch ({N_FORCED}) (Q3)"
        if ln.startswith("  forced (H2):"):
            ln = ln.split(";")[0].replace("items (0 kept", "items (round 2's D24 fixes").replace(
                "items from T4c (0 kept", "items (round 2's D24 fixes") + ";" + ";".join(ln.split(";")[1:])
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
    except r2.Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2
    if mode == "status":
        return t5.run_status(paths, t5.PINS)
    if mode == "release":
        return t5.run_release(paths, t5.PINS)
    if mode == "check":
        return t5.run_check(stage, WHO, paths, t5.PINS)
    return t5.run_seal(stage, WHO, paths, t5.PINS)


class Tests(unittest.TestCase):

    def setUp(self):
        configure()

    def test_values(self):
        self.assertEqual(t5.SPLIT, "t4_batch3")
        self.assertEqual(t5.WHO, ("ankur",))
        self.assertIs(t5.draw_sample, draw_sample)
        self.assertEqual(k_for("biology", "grounded"), 25)
        self.assertEqual(k_for("physics", "computed"), 0)

    def test_folder(self):
        p = Paths()
        for q in (p.sample, p.index, p.seals, p.returned_dir, p.outbox(WHO)):
            self.assertIn("t5r3", q.parts)
        guard(p)

    def test_draw_keeps_forced_out_of_s1(self):
        items = [{"qid": f"{pre}_1{i:04d}", "domain": d, "source": {"kind": "grounded"}}
                 for d, pre in zip(techqa.DOMAINS, ("phy", "chem", "bio", "eng", "cs", "prog", "math"))
                 for i in range(30)]
        items.append({"qid": "phy_20001", "domain": "physics", "source": {"kind": "computed"}})
        forced = ["phy_10003", "phy_20001"]
        rows = draw_sample(items, [], forced)
        s1 = [r for r in rows if r["s1"]]
        self.assertEqual(len(s1), 175)
        self.assertFalse({r["qid"] for r in s1} & set(forced))
        self.assertEqual([r["qid"] for r in rows if not r["s1"]].count("phy_20001"), 1)
        self.assertEqual(rows[-1]["part"], "1B")
        inp = t5.Inputs(items, [], forced, [])
        self.assertEqual(lock_sample(rows, inp), [])

    def test_label_leak_is_left_out(self):
        it = {"qid": "prog_10001", "domain": "programming", "gold_answers": ["programming"]}
        self.assertTrue(label_shows_gold(it))
        it2 = dict(it, gold_answers=["recursion"])
        self.assertFalse(label_shows_gold(it2))

    def test_frame(self):
        items = [{"qid": q, "domain": "physics", "source": {"kind": k},
                  "gold_answers": ["x"]} for q, k in
                 (("phy_10001", "grounded"), ("phy_10002", "grounded"), ("phy_10003", "grounded"),
                  ("phy_20001", "computed"))]
        dec = [{"group": "d24", "outcome": "fix", "fix": {"new_qid": "phy_10003"}}]
        frame, forced = frame_and_forced(items, dec, [{"kind": "header"}, {"qid": "phy_10002"}])
        self.assertEqual([it["qid"] for it in frame], ["phy_10001"])
        self.assertEqual(forced, ["phy_10003"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T5, round 3")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--packet", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--check-return", choices=t5.STAGES, metavar="STAGE")
    mode.add_argument("--seal", choices=t5.STAGES, metavar="STAGE")
    mode.add_argument("--release", action="store_true")
    ap.add_argument("--who", choices=(WHO,), default=WHO)
    a = ap.parse_args()
    if a.test:
        return 0 if unittest.main(argv=[sys.argv[0], "-v"], exit=False).result.wasSuccessful() else 1
    if a.packet:
        return run_packet()
    if a.status:
        return run("status")
    if a.release:
        return run("release")
    if a.check_return:
        return run("check", a.check_return)
    return run("seal", a.seal)


if __name__ == "__main__":
    sys.exit(main())
