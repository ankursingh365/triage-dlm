#!/usr/bin/env python3
"""
Phase T, steps T5a-T5b - the blind human check: sample, sheets and seals
========================================================================

    python scripts\\stepT5_human_worksheet.py --test       # regression tests only
    python scripts\\stepT5_human_worksheet.py --packet     # T5a: sample + first sheets
    python scripts\\stepT5_human_worksheet.py --status     # who has what, and what next
    python scripts\\stepT5_human_worksheet.py --amend A1   # record amendment A1 (once)
    python scripts\\stepT5_human_worksheet.py --check-return 1A --who ankur
    python scripts\\stepT5_human_worksheet.py --seal 1A --who ankur
    python scripts\\stepT5_human_worksheet.py --release    # release what is due now
        (the stages are 1A, 1B, 2 and, under A1, R - the retest)

Runs on the laptop; no GPU, no network. T5 checks the batch after T4 (the split
"t4_batch1") with two people: each first answers a stratified sample of items
closed-book, then sees every gold and marks whether the item is valid. The
labmate's marks carry the accuracy claim; Ankur's are reported apart, because
the T3b and T3c build reports showed him every canonical answer (D19).
Amendment A1 (below) changes this: no second annotator is available, so T5
runs on Ankur's labels alone, and a test-retest of 100 items (stage R) gives
the reliability figure that a second annotator would have given.

    T5a  the packet (--packet): the sample, the briefing and the part-A sheets
    T5b  the annotation: every returned sheet is checked (--check-return) and
         sealed (--seal); a seal releases the next sheets once they are due.
         Under A1 the retest (stage R) follows, no earlier than 14 days after
         the Phase 2 seal (--release)
    T5c  scoring and T5's LOCK - a later script, which reads the sealed sheets
    T5d  the consensus of both people on every item either marked invalid
         (D21); under A1, Ankur fixes or drops every item he marked invalid
         (D24), after the retest is sealed

The criteria T5c applies were fixed before any sheet existed:
claude/stepT5-preregistration.md (accuracy >= 0.90; kappa >= 0.61). A1 keeps
the accuracy criterion and replaces the kappa between two people by an
intra-rater kappa, Phase 2 against the retest, with the same numbers.

THE RULES (written 2026-10-10, before this script was first run)
================================================================
H1  Sample (S1). In t4_batch1 (pinned), each (domain, kind) stratum's items are
    ranked by sha256("techqa-T5:20260909:" + qid) and the first k are taken:
    k = 50 for biology's grounded items, 25 for every other stratum. 350 items;
    they are also T6's pilot set.
H2  Forced items (S2). The 17 items T4c sent to T5 (12 kept, 5 fixed, under their
    new qids) are added when H1 did not draw them. An added item is reported apart
    and is not in the accuracy estimate.
H3  Parts and order. Phase 1 has two parts: A, the grounded items; B, the computed
    and executed items. Within a part the items are ordered by
    sha256("techqa-T5-order:20260909:" + qid) and numbered 001, 002, ... through
    part A, then part B. Both people get the same sheets in the same order.
H4  Release. Part A goes to both people with the briefing. Part B is released when
    both part-A sheets are sealed, and Phase 2 when both part-B sheets are sealed.
    So nobody sees a part-B question, or any gold, before both have answered what
    comes before it - and the labmate's files on Ankur's laptop never run ahead of
    his own work.
H5  Display. Every question verbatim and in full. A Phase 1 item shows its number
    and domain only - never its qid, kind, source or answer. Phase 2 shows the
    question, the person's own Phase 1 answer, the gold with every accepted form,
    the number rule (computed), how the output was obtained (executed), and the
    source with its full passage (grounded).
H6  Blind. (a) No item's gold - any gold_match M3 target - occurs in its own block
    (domain label and question). (b) No sample item's gold occurs in the briefing.
    (c) No gold of a part's items, or of a later part's, occurs in the fixed text
    of that part's sheets. (d) An item whose gold occurs in another question shown
    no later than its own part is "exposed": t5_sample.json lists it, and T5c
    reports the Phase 1 figures with and without exposed items. Item numbers are
    structure, not text, and are not matched.
H7  Return and seal, as in step 23d. A returned sheet is final. --check-return
    checks completeness and format only; it compares nothing with a gold. A sheet
    with problems goes back for the listed items only. --seal records the file's
    sha256 and refuses a different file for a sheet already sealed. The sha256 is
    copied into the project doc before T5c runs.
H8  Phase 2 marks: match c / w / a / d; valid y / n; reason W / M / A / U / O,
    only with n; note, required with O. Match a needs valid n with reason W, M or
    A; match d is used exactly for the items answered "?" in Phase 1.
H9  A6 holds: reports print item numbers, qids and counts, never a question or a
    gold, and they do not say which items are exposed.

Why Phase 1 has two parts (found on 2026-10-10 in Claude's sandbox, before any
sheet existed): on one sheet, a sample item's gold would occur in another sample
item's question at 109 places; 66 of them are a computed or executed question
naming the answer of a grounded one - T3c wrote its templates from the same
articles. Part B comes after part A is sealed, which removes those 66. The rest
are listed under H6 (d).

THE LOCKS OF --packet
=====================
  L1 inputs     t4_batch1 and t4c_decisions match their pins; the batch matches
                its manifest; T4c's forced items are its keeps and fixes
  L2 sample     H1-H3: stratum sizes, every forced item exactly once, numbers
                001.. contiguous, parts by kind; a second draw is identical
  L3 blind      H6 (a)-(c); the exposures of H6 (d) are counted, not failures
  L4 display    every sheet parsed back: every item once, in order, its question
                exactly; each answer sheet lists exactly its part's numbers
  L5 reproduce  building twice gives the same bytes, equal to PACKET_PINS
                (Claude's sandbox build)
Nothing is written unless every LOCK passes. Once a sheet is sealed, --packet
refuses to run.

--seal checks that the index, the sample and the inputs are unchanged, that the
sheet was released to that person, that the returned file passes
--check-return, and that no other file is sealed for it. A release that falls
due is built, checked against the index (part B) or parsed back (Phase 2 and
the retest), written, and then recorded in t5_seals.jsonl. --seal and --amend
make the releases that fall due; so does --release, which is how the retest is
released (it falls due with the clock, not with a seal).

AMENDMENT A1 (decided 2026-10-19, written 2026-10-24, before any Phase 2 sheet)
=================================================================================
No second annotator is available for T5, or for any later step. Ankur answered
three forms on 2026-10-19 (claude/stepT5-preregistration.md, section 11):
  D23  Ankur annotates every T5 item alone, permanently, and marks 100 items
       again no earlier than 14 days after his Phase 2 seal (stage R, the
       test-retest);
  D24  every item he marks invalid, in Phase 2 or in the retest, is fixed or
       dropped, never kept.
--amend A1 records A1 in t5_seals.jsonl, with the time and this script's code
digest. From then on:
A1.1  Annotators: Ankur only. The labmate's slot is closed: its sheets are never
      released, checked or sealed. (The part-A files already written to
      out\\labmate\\ stay there, unused.)
A1.2  Release (replaces H4): a stage is released to Ankur once he has sealed
      the stage before it - part B after part A, Phase 2 after part B, and the
      retest no earlier than 14 days after the Phase 2 seal (--release).
A1.3  The primary claim (replaces D19's): accuracy is Ankur's share of
      valid = y over the S1 items in Phase 2, with the registered criteria
      (>= 0.90 required, 0.95 target, Wilson 95%), reported as an author
      check - not an independent check, and not blind.
A1.4  Reliability (replaces the kappa between two people): intra-rater kappa on
      valid, Phase 2 against the retest, for the S1 items - the retest's table
      weighted by the design weights of A1.5 - with the registered numbers
      (>= 0.61 required, 0.80 target; the gate needs at least 10 retest items
      marked n in Phase 2 or in the retest).
A1.5  The retest (stage R). From the 350 S1 items: every item marked n in
      Phase 2 (at most 50, ranked by sha256("techqa-T5-retest:20260909:" +
      qid)), then the items marked y, ranked by the same key, until there are
      100. Each stratum h has the design weight N_h / k_h. The items are shown
      exactly as in the Phase 2 sheet, in a new order (sha256(
      "techqa-T5-retest-order:20260909:" + qid)) and with new numbers R001..,
      without the Phase 2 marks and without the stratum. Marks: valid, reason
      and note, with Phase 2's codes and rules. t5_retest.json maps the
      numbers to the items; Ankur does not open it before the retest is sealed.
A1.6  Invalid items (replaces D21, D24): every item marked valid = n, in
      Phase 2 or in the retest, is fixed (a new qid, D5; check_item, T4a's
      checks and T4b's verifier again; Ankur approves the text) or dropped.
      None is kept. T5d comes after the retest is sealed.
Everything else - the sample, the sheets, the parts, the order, the Phase 1 and
Phase 2 marks, the rules H5-H9, the seals and A6 - is unchanged. --amend
refuses once any Phase 2 sheet exists, and once the labmate has sealed a sheet.

FILES (under data\\techqa\\human\\t5\\)
=====================================
    t5_sample.json         the sample: number, qid, part, S1 / forced, exposure
    t5_packet_index.json   sha256 of every file of the packet, and the criteria
    t5_seals.jsonl         every seal, release and amendment, in order
    t5_retest.json         under A1: the retest's items and strata (written when
                           the retest is released; not opened before its seal)
    out\\labmate\\, out\\ankur\\   the files to give each person, stage by stage
    returned\\              the sheets that come back, under the same names
    reports: outputs\\stepT5_packet.txt, stepT5_check_<stage>_<who>.txt,
             stepT5_seal_<stage>_<who>.txt, stepT5_status.txt,
             stepT5_amend_<id>.txt, stepT5_release.txt
Before his own Phase 2 is sealed, Ankur opens neither t5_sample.json, the batch
nor any file in checks\\ (they show which item is which), and none of the
labmate's files: he sends them as they are, and --check-return shows him only
item numbers. Under A1 this holds until the retest is sealed; from his Phase 2
seal until then he also leaves his Phase 2 sheet and marks closed, does not
open t5_retest.json, and reads no model answers to the S1 items (T6).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config                                             # noqa: E402
    from src import gold_match as gm                                   # noqa: E402
    from src import techqa                                             # noqa: E402
except ImportError as exc:                                             # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                               # pragma: no cover
        pass

# ===========================================================================
# Constants, pins and the pre-registered criteria
# ===========================================================================

SPLIT = "t4_batch1"
PINS: Dict[str, str] = {
    "t4_batch1.jsonl": "f2269ba9b1596ca0b4695deb2056652fde34fc37f145805c2d1a2395e0f9aad1",
    "t4c_decisions.jsonl": "714bf184e29ae9b7da696d30e3197099d16163e805ced988718b2cdec37f7b60",
}
SAMPLE_SEED = "techqa-T5:20260909:"                 # H1
ORDER_SEED = "techqa-T5-order:20260909:"            # H3
K_DEFAULT = 25
K_BY_STRATUM: Dict[Tuple[str, str], int] = {("biology", "grounded"): 50}
PARTS: "OrderedDict[str, Tuple[str, ...]]" = OrderedDict(
    [("1A", ("grounded",)), ("1B", ("computed", "executed"))])
PART_NAME = {"1A": "A", "1B": "B"}
STAGES = ("1A", "1B", "2")
WHO = ("labmate", "ankur")
MATCH_CODES = ("c", "w", "a", "d")
VALID_CODES = ("y", "n")
REASON_CODES = ("W", "M", "A", "U", "O")
A_REASONS = ("W", "M", "A")
DONT_KNOW = "?"
DOMAIN_LABEL = {"cs": "computer science", "maths": "mathematics"}
SAMPLE_FORMAT = "techqa-t5-sample/1"
INDEX_FORMAT = "techqa-t5-packet/1"
SEAL_FORMAT = "techqa-t5-seal/1"
RETEST_FORMAT = "techqa-t5-retest/1"
STAGE_R = "R"                                       # the retest (A1.5)
RETEST_SEED = "techqa-T5-retest:20260909:"
RETEST_ORDER_SEED = "techqa-T5-retest-order:20260909:"
RETEST_N = 100
RETEST_MAX_N = 50
RETEST_MIN_DAYS = 14
RETEST_MAP = "t5_retest.json"
ALL_STAGES = STAGES + (STAGE_R,)
SEP1 = "-" * 80                                     # between Phase 1 items
SEP2 = "=" * 80                                     # between Phase 2 items
WIKI_OLDID = "https://en.wikipedia.org/w/index.php?oldid={rev}"

# Fixed before any sheet existed (claude/stepT5-preregistration.md). T5c reads
# them from the packet index, so they cannot drift from what was registered.
CRITERIA: "OrderedDict[str, object]" = OrderedDict([
    ("primary", "accuracy: the labmate's share of valid = y over the S1 items"),
    ("accuracy_required", 0.90),
    ("accuracy_target", 0.95),
    ("accuracy_interval", "Wilson score, 95%"),
    ("agreement", "Cohen's kappa on valid, labmate vs ankur, over every T5 item"),
    ("kappa_required", 0.61),
    ("kappa_target", 0.80),
    ("kappa_needs_invalid_items", 10),
    ("kappa_intervals", "analytic and percentile bootstrap; the wider lower bound quoted"),
    ("bootstrap_draws", 10000),
    ("bootstrap_seed", 20260909),
    ("decides", "the point estimate"),
])

# Amendments to the registered design, each recorded once by --amend before it
# applies (claude/stepT5-preregistration.md, "Amendment A1"). T5c reads the
# packet index's CRITERIA together with every recorded amendment.
AMENDMENT_FORMAT = "techqa-t5-amendment/1"
AMENDMENTS: Dict[str, "OrderedDict[str, object]"] = {
    "A1": OrderedDict([
        ("format", AMENDMENT_FORMAT),
        ("id", "A1"),
        ("decided", "2026-10-19"),
        ("written", "2026-10-24"),
        ("decisions", "D23: no second annotator - Ankur annotates every T5 item alone, "
                      "permanently, and marks 100 items again no earlier than 14 days after "
                      "his Phase 2 seal (stage R, a test-retest). D24: every item he marks "
                      "valid = n, in Phase 2 or in the retest, is fixed or dropped, never "
                      "kept. (Ankur's answers to three forms on 2026-10-19, reconciled "
                      "2026-10-24.)"),
        ("reason", "no second annotator is available for T5 or any later step"),
        ("annotators", ["ankur"]),
        ("closed", ["labmate"]),
        ("release", "a stage is released to Ankur once he has sealed the stage before it; "
                    "the retest no earlier than 14 days after his Phase 2 seal"),
        ("primary", "accuracy: Ankur's share of valid = y over the S1 items in Phase 2, "
                    "reported as an author check, not an independent or blind one"),
        ("accuracy_required", 0.90),
        ("accuracy_target", 0.95),
        ("accuracy_interval", "Wilson score, 95%"),
        ("reliability", "intra-rater Cohen's kappa on valid, Phase 2 against the retest, for "
                        "the S1 items: the retest's 2x2 table weighted by the design weights "
                        "N_h / k_h, with a 95% percentile bootstrap within the strata (10,000 "
                        "draws, seed 20260909); the unweighted kappa over the retest items, "
                        "with its analytic and bootstrap intervals, secondary"),
        ("reliability_required", 0.61),
        ("reliability_target", 0.80),
        ("reliability_needs_invalid_items", 10),
        ("retest", OrderedDict([
            ("items", 100), ("from_invalid_at_most", 50), ("min_days_after_phase2", 14),
            ("population", "the 350 S1 items"), ("rank_seed", RETEST_SEED),
            ("order_seed", RETEST_ORDER_SEED),
            ("shows", "each item's Phase 2 block, renumbered R001.., without the Phase 2 "
                      "marks and without the stratum"),
            ("marks", "valid, reason and note, with Phase 2's codes and rules")])),
        ("invalid_items", "every item Ankur marks valid = n, in Phase 2 or in the retest, is "
                          "fixed (a new qid, D5; check_item, T4a's checks and T4b's verifier "
                          "again; Ankur approves the text) or dropped; none is kept; T5d comes "
                          "after the retest is sealed"),
        ("decides", "the point estimate"),
        ("unchanged", "the sample, the sheets, the parts, the order, the Phase 1 and Phase 2 "
                      "marks, H5-H9, the seals and A6"),
        ("made", "before any Phase 2 sheet existed"),
    ]),
}

# L5: the files of Claude's sandbox build (Python 3.11, Linux), 2026-10-10.
PACKET_PINS: Optional[Dict[str, str]] = {
    "t5_sample.json": "74e9b69b2f251cebe21f6d8976e2c8bc96ebff8cd13f10e7b9d1a88ff0dc5a13",
    "T5_briefing.txt": "512d7d56a26801000f3dbbe7378a3f666d11d36157037b141dbf3e32772a7e15",
    "T5_1A_questions.txt": "7192e45c88010c1a2f9bdfa03a4eb2e5feaf58c4a84b38aefef15b7bd32a2d22",
    "T5_1A_answers_labmate.txt": "52c465368a547ff11437486a51c1938983f667087f7eeabd3da5078496216426",
    "T5_1A_answers_ankur.txt": "216e8166d9fce1dd8604094e226df9d63acecb702cf9e6b517671273b2a3bee1",
    "T5_1B_questions.txt": "c1650ed8704b3ff017c3c671f5abdb20b2e8843255f324414571adbdac021a3c",
    "T5_1B_answers_labmate.txt": "74ee3b53848dc6678e88b25c8bbf3b6be4dd480d1def1eba7c03d150476f44a3",
    "T5_1B_answers_ankur.txt": "a3110b2bf7db4c62e97cc05e11d85564ea5a8a47d627f3c02260b1885507fda6",
}


# ===========================================================================
# Small helpers
# ===========================================================================

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> Optional[str]:
    return sha256_bytes(path.read_bytes()) if path.exists() else None


def code_digest(data: bytes) -> str:
    """sha256 of a script's text with CRLF turned into LF and trailing newlines
    removed: the same on Windows and Linux."""
    return sha256_bytes(data.decode("utf-8").replace("\r\n", "\n").rstrip("\n").encode("utf-8"))


def rank_key(seed: str, qid: str) -> str:
    return sha256_bytes((seed + qid).encode("utf-8"))


def kind_of(item: dict) -> str:
    return item["source"]["kind"]


def label_of(domain: str) -> str:
    return DOMAIN_LABEL.get(domain, domain)


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")


def jsonl_line(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n"


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# The clock, a list so that the tests can move it (the retest's 14 days).
_clock: List[Callable[[], datetime]] = [lambda: datetime.now().astimezone()]


def now_iso() -> str:
    return _clock[0]().isoformat(timespec="seconds")


def amendment_sha(body: dict) -> str:
    """sha256 of an amendment's canonical JSON (sorted keys, UTF-8)."""
    return sha256_bytes(json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8"))


class Stop(RuntimeError):
    """A condition that ends the run before any check."""


_lines: List[str] = []
_echo = [True]


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


def save_report(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if _echo[0]:
        print(f"\nSaved to {path}")


def banner(title: str) -> None:
    _lines.clear()
    say("=" * 78)
    say(f"  TRIAGE - Phase T, step T5: {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)


# ===========================================================================
# Paths
# ===========================================================================

@dataclass
class Paths:
    techqa_dir: Path = field(default_factory=lambda: techqa.TECHQA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)

    @property
    def t5(self) -> Path:
        return self.techqa_dir / "human" / "t5"

    @property
    def batch(self) -> Path:
        return self.techqa_dir / "drafts" / "t4_batch1.jsonl"

    @property
    def decisions(self) -> Path:
        return self.techqa_dir / "checks" / "t4c_decisions.jsonl"

    @property
    def sample(self) -> Path:
        return self.t5 / "t5_sample.json"

    @property
    def index(self) -> Path:
        return self.t5 / "t5_packet_index.json"

    @property
    def seals(self) -> Path:
        return self.t5 / "t5_seals.jsonl"

    @property
    def retest(self) -> Path:
        return self.t5 / "t5_retest.json"

    def outbox(self, who: str) -> Path:
        return self.t5 / "out" / who

    @property
    def returned_dir(self) -> Path:
        return self.t5 / "returned"

    def report(self, name: str) -> Path:
        return self.out_dir / name


def questions_name(part: str) -> str:
    return f"T5_{part}_questions.txt"


def answers_name(part: str, who: str) -> str:
    return f"T5_{part}_answers_{who}.txt"


def sheet2_name(who: str) -> str:
    return f"T5_2_sheet_{who}.txt"


def marks_name(who: str) -> str:
    return f"T5_2_marks_{who}.txt"


def retest_sheet_name(who: str) -> str:
    return f"T5_R_sheet_{who}.txt"


def retest_marks_name(who: str) -> str:
    return f"T5_R_marks_{who}.txt"


def returned_name(stage: str, who: str) -> str:
    if stage == STAGE_R:
        return retest_marks_name(who)
    return answers_name(stage, who) if stage in PARTS else marks_name(who)


BRIEFING = "T5_briefing.txt"


# ===========================================================================
# Inputs (L1)
# ===========================================================================

@dataclass
class Inputs:
    items: List[dict]
    keeps: List[str]
    fixes: List[str]
    fails: List[str]


def read_inputs(paths: Paths, pins: Dict[str, str]) -> Inputs:
    """The batch and T4c's decisions. A missing file or an unregistered split
    stops the run; a changed file is an L1 failure."""
    if SPLIT not in techqa.SPLITS:
        raise Stop(f'src\\techqa.py has no split "{SPLIT}"; save the version delivered with T4d')
    if techqa.split_path(SPLIT).resolve() != paths.batch.resolve():
        raise Stop(f'the split "{SPLIT}" points to {techqa.split_path(SPLIT)}, '
                   f'not to {paths.batch}')
    for p in (paths.batch, paths.decisions):
        if not p.exists():
            raise Stop(f"{p} is missing")
    fails: List[str] = []
    for name, p in (("t4_batch1.jsonl", paths.batch), ("t4c_decisions.jsonl", paths.decisions)):
        if file_sha(p) != pins[name]:
            fails.append(f"{name}: sha256 {file_sha(p)[:16]}..., expected {pins[name][:16]}...")
    manifest = paths.batch.with_suffix(".sha256")
    listed = manifest.read_text(encoding="utf-8").split()[:1] if manifest.exists() else []
    if listed != [file_sha(paths.batch)]:
        fails.append("t4_batch1.jsonl does not match its manifest t4_batch1.sha256")
    rows = read_jsonl(paths.decisions)
    if not rows or rows[0].get("kind") != "header":
        raise Stop("t4c_decisions.jsonl has no header")
    dec = rows[1:]
    keeps = [d["qid"] for d in dec if d.get("outcome") == "keep"]
    fixes = [d["fix"]["new_qid"] for d in dec if d.get("outcome") == "fix"]
    if rows[0].get("built", {}).get("t5_forced") != keeps:
        fails.append("t4c_decisions.jsonl: its T5 list is not exactly the kept items")
    items = read_jsonl(paths.batch)
    qids = {it["qid"] for it in items}
    for q in keeps + fixes:
        if q not in qids:
            fails.append(f"{q}: forced into T5 by T4c, but not in the batch")
    return Inputs(items, keeps, fixes, fails)


# ===========================================================================
# The sample (H1-H3)
# ===========================================================================

def k_for(domain: str, kind: str) -> int:
    return K_BY_STRATUM.get((domain, kind), K_DEFAULT)


def stratum_order(key: Tuple[str, str]) -> Tuple[int, int]:
    return (techqa.DOMAINS.index(key[0]), techqa.KINDS.index(key[1]))


def draw_sample(items: Sequence[dict], keeps: Sequence[str], fixes: Sequence[str]) -> List[dict]:
    """The T5 sample, in sheet order, numbered. One row per item:
    n, qid, domain, kind, part, s1 (drawn by H1), forced (keep / fix / None),
    stratum_rank (0-based rank in its stratum; None for an added forced item)."""
    strata: Dict[Tuple[str, str], List[dict]] = {}
    for it in items:
        strata.setdefault((it["domain"], kind_of(it)), []).append(it)
    forced = OrderedDict([(q, "keep") for q in keeps] + [(q, "fix") for q in fixes])
    rows: List[dict] = []
    drawn = set()
    for key in sorted(strata, key=stratum_order):
        ranked = sorted(strata[key], key=lambda it: rank_key(SAMPLE_SEED, it["qid"]))
        k = k_for(*key)
        if len(ranked) < k:
            raise Stop(f"stratum {key} holds {len(ranked)} items, fewer than k = {k}")
        for r, it in enumerate(ranked[:k]):
            rows.append({"qid": it["qid"], "domain": it["domain"], "kind": key[1], "s1": True,
                         "forced": forced.get(it["qid"]), "stratum_rank": r})
            drawn.add(it["qid"])
    by_qid = {it["qid"]: it for it in items}
    for q, why in forced.items():
        if q not in drawn and q in by_qid:
            it = by_qid[q]
            rows.append({"qid": q, "domain": it["domain"], "kind": kind_of(it), "s1": False,
                         "forced": why, "stratum_rank": None})
    out: List[dict] = []
    for part, kinds in PARTS.items():
        mine = sorted((r for r in rows if r["kind"] in kinds),
                      key=lambda r: rank_key(ORDER_SEED, r["qid"]))
        for r in mine:
            out.append(dict(r, part=part, n=f"{len(out) + 1:03d}"))
    return out


def lock_sample(rows: Sequence[dict], inp: Inputs) -> List[str]:
    """L2: H1-H3 on the drawn rows."""
    fails = []
    kinds = Counter((it["domain"], kind_of(it)) for it in inp.items)
    got = Counter((r["domain"], r["kind"]) for r in rows if r["s1"])
    for key in kinds:
        if got[key] != k_for(*key):
            fails.append(f"stratum {key}: {got[key]} drawn, expected {k_for(*key)}")
    qids = [r["qid"] for r in rows]
    if len(set(qids)) != len(qids):
        fails.append("a qid occurs twice in the sample")
    for q in list(inp.keeps) + list(inp.fixes):
        if qids.count(q) != 1:
            fails.append(f"{q}: a forced item is not in the sample exactly once")
    if [r["n"] for r in rows] != [f"{i:03d}" for i in range(1, len(rows) + 1)]:
        fails.append("the item numbers are not 001.. in order")
    for part, kinds_ in PARTS.items():
        if any(r["part"] == part and r["kind"] not in kinds_ for r in rows):
            fails.append(f"part {part} holds an item of another kind")
    seen_parts = [r["part"] for r in rows]
    if seen_parts != sorted(seen_parts, key=list(PARTS).index):
        fails.append("the parts are not in order")
    if draw_sample(inp.items, inp.keeps, inp.fixes) != list(rows):
        fails.append("a second draw differs")
    return fails


# ===========================================================================
# Gold matching for H6 (gold_match M3, as the item rule's leakage test)
# ===========================================================================

class GoldMatcher:
    """Does a text show a testable form of these golds? The test of
    techqa.matches_text (gold_match M3), compiled once for many texts."""

    def __init__(self, golds: Sequence[str]):
        self.phrases = []
        self.words = []
        for kind, value in gm.targets(list(golds), "M3"):
            if kind == "phrase":
                self.phrases.append(re.compile(r"\b" + re.escape(value) + r"\b"))
            else:
                self.words.append(frozenset(value))

    def shows(self, text: "NormText") -> bool:
        if not text.norm:
            return False
        if any(p.search(text.norm) for p in self.phrases):
            return True
        return any(w <= text.words for w in self.words)


class NormText:
    def __init__(self, text: str):
        self.norm = gm.normalise(text)
        self.words = frozenset(self.norm.split())


def paragraphs(text: str) -> List[str]:
    return [p for p in re.split(r"\n[ \t]*\n", text) if p.strip()]


def block_text(row: dict, item: dict) -> str:
    """What the sheet shows of an item, numbers aside: its domain label and its
    question."""
    return f"({label_of(row['domain'])})\n{item['question']}"


def lock_blind(rows: Sequence[dict], by_qid: Dict[str, dict], briefing: str,
               fixed: Dict[str, List[str]]) -> Tuple[List[str], Dict[str, List[str]], int]:
    """L3: H6 (a)-(c) as failures; H6 (d) as the exposure lists. `fixed` maps a
    part to the fixed texts of its sheets. Also returns how many places the
    split into parts removes (a part-A gold in a part-B question)."""
    fails: List[str] = []
    order = list(PARTS)
    match = {r["n"]: GoldMatcher(by_qid[r["qid"]]["gold_answers"]) for r in rows}
    blocks = {r["n"]: NormText(block_text(r, by_qid[r["qid"]])) for r in rows}
    for r in rows:                                                          # (a)
        if match[r["n"]].shows(blocks[r["n"]]):
            fails.append(f"item {r['n']} ({r['qid']}): its gold occurs in its own question")
    for i, para in enumerate(paragraphs(briefing), 1):                      # (b)
        t = NormText(para)
        for r in rows:
            if match[r["n"]].shows(t):
                fails.append(f"the briefing, paragraph {i}, shows the gold of item {r['n']} "
                             f"({r['qid']})")
    for part, texts in fixed.items():                                       # (c)
        later = [r for r in rows if order.index(r["part"]) >= order.index(part)]
        for i, piece in enumerate(texts, 1):
            for para in paragraphs(piece):
                t = NormText(para)
                for r in later:
                    if match[r["n"]].shows(t):
                        fails.append(f"the fixed text of part {PART_NAME[part]} (piece {i}) "
                                     f"shows the gold of item {r['n']} ({r['qid']})")
    exposed: Dict[str, List[str]] = OrderedDict()                          # (d)
    removed = 0
    for x in rows:
        hits = []
        for y in rows:
            if y is x or not match[x["n"]].shows(blocks[y["n"]]):
                continue
            if order.index(y["part"]) <= order.index(x["part"]):
                hits.append(y["n"])
            else:
                removed += 1
        if hits:
            exposed[x["n"]] = hits
    return fails, exposed, removed


# ===========================================================================
# The texts: briefing, Phase 1 sheets, answer sheets
# ===========================================================================

def part_span(rows: Sequence[dict], part: str) -> Tuple[str, str, int]:
    ns = [r["n"] for r in rows if r["part"] == part]
    return ns[0], ns[-1], len(ns)


def briefing_text(rows: Sequence[dict]) -> str:
    a0, a1, na = part_span(rows, "1A")
    b0, b1, nb = part_span(rows, "1B")
    lines = [
        "TRIAGE - TechQA - T5: a human check of a question set",
        "=====================================================",
        "",
        "Thank you for your help. This packet asks you to check a set of short",
        "technical questions. Each should have a single short answer: a word, a name,",
        "a term or a number. The questions will be used to test language models, so",
        "every question must have one clear and correct answer. Your work measures",
        "how many do.",
        "",
        "The work has two phases.",
        "",
        "PHASE 1, CLOSED BOOK. You answer the questions yourself, before you see any",
        "official answer. Phase 1 comes in two parts:",
        f"  part A, questions {a0} to {a1} ({na} questions): facts and terms;",
        f"  part B, questions {b0} to {b1} ({nb} questions): calculations and short",
        "  programs.",
        "You receive part B after you have returned part A.",
        "",
        "PHASE 2, OPEN BOOK. You receive a sheet that shows, for every question, your",
        "own answer, the official answer and where the official answer comes from.",
        "You then mark whether the question and its official answer are right.",
        "",
        "Expected time: about 8 to 10 hours in all, spread over several days. Work in",
        "sessions of about 50 questions, with a break between them.",
        "",
        "RULES",
        "- Work alone. Do not discuss any question with anyone, Ankur included,",
        "  until you have returned your Phase 2 marks. Ankur answers questions",
        "  about the procedure only.",
        "- Phase 1 is closed book: no books, notes, internet or AI assistant (such",
        "  as ChatGPT, Gemini or Copilot), and do not run any code. A calculator",
        "  is allowed; a phone's calculator app is fine.",
        "- Phase 2 is open book: books, Wikipedia and other web pages are allowed,",
        "  and so is running code. AI assistants are not, and neither are",
        "  AI-written summaries in search results.",
        "- A returned sheet is final. Keep no copy to edit later.",
        "- Fill in the answer sheets with a plain-text editor such as Notepad (turn",
        "  on View > Word wrap). Keep the file name and the numbers, and save as",
        "  UTF-8 text.",
        "",
        "PHASE 1: HOW TO ANSWER",
        "- Each question has a number. Write your answer on the line with the same",
        "  number in your answer sheet, after \"answer:\".",
        "- Answer as briefly as possible.",
        "- For a calculation, give the number in the unit and with the rounding that",
        "  the question asks for. Writing the unit is optional.",
        "- If you do not know, write a single question mark: ?",
        "  A guess is welcome, but never leave a line empty. Spend at most about two",
        "  minutes on one question; then write ? and move on.",
        "- Answer the questions in order, and answer from what you know: do not take",
        "  an answer from the wording of another question.",
        "",
        "An invented example (these four questions are not in the set):",
        "  001  Which planet is known as the Red Planet?",
        "  002  At a steady speed, a train covers 150 km in 2.5 hours. What is its",
        "       speed, in km/h? Give the answer to one decimal place.",
        "  003  Which gas makes up about 78% of the air we breathe?",
        "  004  Who discovered the electron in 1897?",
        "The answer sheet, filled in:",
        "  001 | answer: Mars",
        "  002 | answer: 60.0",
        "  003 | answer: N2",
        "  004 | answer: ?",
        "",
        "PHASE 2: WHAT YOU WILL MARK (full instructions come with the Phase 2 sheet)",
        "For every question you will mark four things:",
        "  match   how your Phase 1 answer compares with the official answer",
        "            c  the same: the official answer or one of its listed forms",
        "            w  different, and yours is wrong",
        "            a  different, but yours is right",
        "            d  you wrote ?",
        "  valid   y  the question is clear, it has one right answer, the official",
        "             answer is that answer, and its usual forms are listed",
        "          n  anything else",
        "  reason  only when valid is n",
        "            W  the official answer is wrong",
        "            M  more than one different answer is right",
        "            A  a usual form of the answer is missing from the list",
        "            U  the question is unclear or contains a mistake",
        "            O  another problem (explain it in the note)",
        "  note    optional, except with reason O",
        "",
        "The example continued. Suppose the official answers are: Mars; 60.0;",
        "nitrogen, with no other form listed; J. J. Thomson. The marks would be:",
        "  001 | match: c | valid: y | reason:   | note:",
        "  002 | match: c | valid: y | reason:   | note:",
        "  003 | match: a | valid: n | reason: A | note: N2 is a usual name for it",
        "  004 | match: d | valid: y | reason:   | note:",
        "A question you could not answer can still be valid, as 004 is.",
    ]
    return "\n".join(lines) + "\n"


def sheet1_head(part: str) -> List[str]:
    title = f"TRIAGE - TechQA - T5, Phase 1, part {PART_NAME[part]} (closed book)"
    head = [title, "=" * len(title),
            f"Write each answer in your answer sheet for part {PART_NAME[part]}, on the line",
            "with the same number. The rules are in T5_briefing.txt: work alone; no books,",
            "notes, internet or AI assistant; no running of code; a calculator is allowed."]
    if part == "1B":
        head += ["For a calculation, give the number in the unit and with the rounding the",
                 "question asks for. For a program, write the one line it prints."]
    head += ["Write ? if you do not know."]
    return head


def sheet1_foot(part: str) -> str:
    return f"End of part {PART_NAME[part]}."


def questions_sheet(part: str, rows: Sequence[dict], by_qid: Dict[str, dict]) -> str:
    out = sheet1_head(part) + [""]
    for r in rows:
        if r["part"] != part:
            continue
        out += [SEP1, f"{r['n']}  ({label_of(r['domain'])})", "",
                by_qid[r["qid"]]["question"], ""]
    out += [SEP1, sheet1_foot(part)]
    return "\n".join(out) + "\n"


def answers_head(part: str, who: str, sheet_sha: str) -> List[str]:
    return [f"# TRIAGE - TechQA - T5, Phase 1, part {PART_NAME[part]}: the answers of the {who}",
            f"# Questions: {questions_name(part)}, sha256 {sheet_sha[:16]}",
            "# Write each answer after \"answer:\" on its line; write ? if you do not know.",
            "# Lines that start with # are ignored. Do not change the numbers or these lines."]


def answers_sheet(part: str, who: str, rows: Sequence[dict], sheet_sha: str) -> str:
    out = answers_head(part, who, sheet_sha)
    out += [f"{r['n']} | answer:" for r in rows if r["part"] == part]
    return "\n".join(out) + "\n"


def fixed_texts(rows: Sequence[dict]) -> Dict[str, List[str]]:
    """H6 (c): the fixed text of each part's sheets (numbered lines aside)."""
    out: Dict[str, List[str]] = OrderedDict()
    for part in PARTS:
        pieces = ["\n".join(sheet1_head(part)), sheet1_foot(part)]
        for who in WHO:
            pieces.append("\n".join(answers_head(part, who, "0" * 64)[:1] + answers_head(
                part, who, "0" * 64)[2:]))
        out[part] = pieces
    return out


# ===========================================================================
# Parsing a sheet back (L4)
# ===========================================================================

NUM_LINE_RE = re.compile(r"^(\d{3})  \((.+)\)$")


def parse_questions_sheet(text: str) -> Tuple[List[str], List[Tuple[str, str, str]], List[str]]:
    """(head lines, [(n, label, question)], foot lines)."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    cuts = [i for i, ln in enumerate(lines) if ln == SEP1]
    if not cuts:
        return lines, [], []
    blocks = []
    for a, b in zip(cuts, cuts[1:]):
        chunk = lines[a + 1:b]
        m = NUM_LINE_RE.match(chunk[0]) if chunk else None
        if not m or len(chunk) < 4 or chunk[1] != "" or chunk[-1] != "":
            blocks.append(("???", "", "\n".join(chunk)))
            continue
        blocks.append((m.group(1), m.group(2), "\n".join(chunk[2:-1])))
    return lines[:cuts[0]], blocks, lines[cuts[-1] + 1:]


def lock_display(rows: Sequence[dict], by_qid: Dict[str, dict],
                 files: Dict[str, bytes]) -> List[str]:
    """L4 on the Phase 1 sheets and the empty answer sheets."""
    fails = []
    for part in PARTS:
        mine = [r for r in rows if r["part"] == part]
        text = files[questions_name(part)].decode("utf-8")
        head, blocks, foot = parse_questions_sheet(text)
        if head != sheet1_head(part) + [""] or foot != [sheet1_foot(part)]:
            fails.append(f"{questions_name(part)}: its head or foot does not parse back")
        if len(blocks) != len(mine):
            fails.append(f"{questions_name(part)}: {len(blocks)} items, expected {len(mine)}")
        for r, (n, lab, q) in zip(mine, blocks):
            if n != r["n"] or lab != label_of(r["domain"]):
                fails.append(f"{questions_name(part)}: item {r['n']} is numbered or "
                             f"labelled wrongly")
            elif q != by_qid[r["qid"]]["question"]:
                fails.append(f"{questions_name(part)}: item {r['n']} ({r['qid']}) does not "
                             f"show its question exactly")
        sheet_sha = sha256_bytes(files[questions_name(part)])
        for who in WHO:
            name = answers_name(part, who)
            res = parse_phase1(files[name], part, who, sheet_sha, [r["n"] for r in mine])
            empty = [p for p in res.problems if p.endswith(NO_ANSWER)]
            if len(empty) != len(mine) or len(res.problems) != len(mine):
                fails.append(f"{name}: does not parse back as an empty sheet of part "
                             f"{PART_NAME[part]}")
    return fails


# ===========================================================================
# Returned sheets: Phase 1 answers and Phase 2 marks (H7, H8)
# ===========================================================================

ANSWER_RE = re.compile(r"^(\d{3})\s*\|\s*answer:(.*)$")
MARK_RE = re.compile(r"^(\d{3})\s*\|\s*match:([^|]*)\|\s*valid:([^|]*)\|\s*reason:([^|]*)"
                     r"\|\s*note:(.*)$")
NO_ANSWER = "no answer (write ? if you do not know)"


@dataclass
class Parsed:
    values: Dict[str, object]
    problems: List[str]


def decode_return(data: bytes) -> Tuple[Optional[str], Optional[str]]:
    """(text, None) or (None, why). UTF-8 with or without a BOM; CRLF or LF."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return None, ("the file is saved as UTF-16 ('Unicode'); open it in Notepad and "
                      "save it again with Encoding: UTF-8")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None, "the file is not UTF-8 text; save it again with Encoding: UTF-8"
    return text.replace("\r\n", "\n").replace("\r", "\n"), None


def _numbered(text: str, line_re: re.Pattern, head: List[str], numbers: Sequence[str]):
    """Split a returned sheet into its header check, its numbered lines and the
    problems common to both sheets."""
    problems: List[str] = []
    lines = [ln.rstrip() for ln in text.split("\n")]
    comments = [ln for ln in lines if ln.lstrip().startswith("#")]
    if comments[:2] != head[:2]:
        problems.append("the two header lines were changed, or the file is another sheet")
    found: Dict[str, re.Match] = {}
    want = set(numbers)
    for i, ln in enumerate(lines, 1):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        m = line_re.match(ln.strip())
        if not m:
            problems.append(f"line {i}: not a numbered line of this sheet")
            continue
        n = m.group(1)
        if n not in want:
            problems.append(f"line {i}: number {n} is not an item of this sheet")
        elif n in found:
            problems.append(f"{n}: two lines")
        else:
            found[n] = m
    for n in numbers:
        if n not in found:
            problems.append(f"{n}: the line is missing")
    return found, problems


def parse_phase1(data: bytes, part: str, who: str, sheet_sha: str,
                 numbers: Sequence[str]) -> Parsed:
    text, why = decode_return(data)
    if text is None:
        return Parsed({}, [why])
    found, problems = _numbered(text, ANSWER_RE, answers_head(part, who, sheet_sha), numbers)
    answers: Dict[str, object] = OrderedDict()
    for n in numbers:
        if n in found:
            a = found[n].group(2).strip()
            answers[n] = a
            if not a:
                problems.append(f"{n}: {NO_ANSWER}")
    return Parsed(answers, problems)


def marks_head(who: str, sheet_sha: str) -> List[str]:
    return [f"# TRIAGE - TechQA - T5, Phase 2: the marks of the {who}",
            f"# Sheet: {sheet2_name(who)}, sha256 {sheet_sha[:16]}",
            "# match: c w a d | valid: y n | reason (only with n): W M A U O | note: free text",
            "# Lines that start with # are ignored. Do not change the numbers or these lines."]


def marks_sheet(who: str, rows: Sequence[dict], sheet_sha: str) -> str:
    out = marks_head(who, sheet_sha)
    out += [f"{r['n']} | match:  | valid:  | reason:  | note:" for r in rows]
    return "\n".join(out) + "\n"


def parse_phase2(data: bytes, who: str, sheet_sha: str, numbers: Sequence[str],
                 phase1: Dict[str, str]) -> Parsed:
    """H8. `phase1` maps every number to the sealed Phase 1 answer."""
    text, why = decode_return(data)
    if text is None:
        return Parsed({}, [why])
    found, problems = _numbered(text, MARK_RE, marks_head(who, sheet_sha), numbers)
    marks: Dict[str, object] = OrderedDict()
    for n in numbers:
        if n not in found:
            continue
        m = found[n]
        match, valid = m.group(2).strip().lower(), m.group(3).strip().lower()
        reason, note = m.group(4).strip().upper(), m.group(5).strip()
        marks[n] = {"match": match, "valid": valid, "reason": reason, "note": note}
        if match not in MATCH_CODES:
            problems.append(f"{n}: match must be one of {' '.join(MATCH_CODES)}")
        if valid not in VALID_CODES:
            problems.append(f"{n}: valid must be y or n")
        if reason and reason not in REASON_CODES:
            problems.append(f"{n}: reason must be one of {' '.join(REASON_CODES)}")
        if valid == "n" and not reason:
            problems.append(f"{n}: valid is n, so a reason is needed")
        if valid == "y" and reason:
            problems.append(f"{n}: valid is y, so the reason must be empty")
        if reason == "O" and not note:
            problems.append(f"{n}: reason O needs a note")
        if match == "a" and not (valid == "n" and reason in A_REASONS):
            problems.append(f"{n}: match a needs valid n with reason W, M or A")
        dk = phase1.get(n) == DONT_KNOW
        if match in MATCH_CODES and (match == "d") != dk:
            problems.append(f"{n}: match d is for the items answered ? in Phase 1, and only "
                            f"for those")
    return Parsed(marks, problems)


# ===========================================================================
# The Phase 2 sheet (H5)
# ===========================================================================

H_QUESTION = ">> QUESTION"
H_YOURS = ">> YOUR PHASE 1 ANSWER"
H_GOLD = ">> OFFICIAL ANSWER"
H_SOURCE = ">> SOURCE"
H_COMPUTED = ">> HOW THE OFFICIAL ANSWER WAS COMPUTED"
H_EXECUTED = ">> HOW THE OFFICIAL ANSWER WAS OBTAINED"
HEADINGS = (H_QUESTION, H_YOURS, H_GOLD, H_SOURCE, H_COMPUTED, H_EXECUTED)
NO_FORMS = "Also accepted: none"


def decimals_of(tolerance: float) -> int:
    """A tolerance of half a unit in the last place: 0.5 -> 0, 0.05 -> 1, ..."""
    return -(Decimal(repr(tolerance)) * 2).normalize().as_tuple().exponent


def number_rule(item: dict) -> str:
    d = decimals_of(item["tolerance"])
    to = "a whole number" if d == 0 else f"{d} decimal place{'s' if d > 1 else ''}"
    unit = f" in {item['unit']}" if item["unit"] else ""
    return (f"Number rule: a number{unit}, rounded half-up to {to}, counts as this answer "
            f"if it equals {item['gold_answers'][0]}.")


def run_line(item: dict) -> str:
    seeds = item["generator"]["params"].get("hash_seeds") or []
    s = " and ".join(str(x) for x in seeds)
    return (f"The code was run with Python 3 under each of the hash seeds {s}; every run "
            f"printed exactly the official answer.")


def values_line(item: dict) -> str:
    params = item["generator"]["params"]
    return ("Values used by the generator (its own names): "
            + ", ".join(f"{k} = {v}" for k, v in params.items()))


# The marks valid / reason / note and the rules for judging, shared by the
# Phase 2 sheet and the retest sheet (the Phase 2 text is as on 2026-10-10).
VALID_LINES = [
    "  valid   y  the question is clear, it has one right answer, the official",
    "             answer is that answer, and its usual forms are listed",
    "          n  anything else",
    "  reason  only when valid is n; leave it empty when valid is y",
    "            W  the official answer is wrong",
    "            M  more than one different answer is right",
    "            A  a usual form of the answer is missing from the list",
    "            U  the question is unclear or contains a mistake",
    "            O  another problem (explain it in the note)",
    "  note    optional, except with reason O",
]
JUDGE_LINES = [
    "HOW TO JUDGE",
    "- Judge with any source you trust, not only the one shown. The source shows",
    "  where the official answer was taken from; it is not a proof.",
    "- A question about facts must make sense without the source. If it only makes",
    "  sense with the passage in front of you, mark n with reason U.",
    "- A calculation is right if the values it states, worked through correctly",
    "  and rounded as asked, give the official answer.",
    "- For a program, the official answer is the one line it prints. You may run",
    "  it with Python 3.",
    "- A question can be valid even if it is hard, or if you could not answer it.",
    "",
]


def sheet2_head(who: str) -> List[str]:
    title = f"TRIAGE - TechQA - T5, Phase 2 (open book): the sheet of the {who}"
    return [
        title, "-" * len(title),
        "For every question below you see your own Phase 1 answer, the official answer",
        "with every form that is also accepted, and where the official answer comes",
        f"from. Mark each question in your marks sheet, {marks_name(who)}, on the line",
        "with the same number. Open book: books, Wikipedia and other web pages, and",
        "running the code are allowed; AI assistants and AI-written search summaries",
        "are not. Work alone, as in Phase 1. Your Phase 1 answers stay as they are.",
        "",
        "THE MARKS",
        "  match   how your Phase 1 answer compares with the official answer",
        "            c  the same: your answer is the official answer or one of its",
        "               listed forms (ignore capitals, punctuation and a / an / the).",
        "               For a number: rounded half-up to the decimals of the official",
        "               answer, in the unit the question asks for, it equals it",
        "            w  different, and yours is wrong",
        "            a  different, but yours is right",
        "            d  you wrote ?",
    ] + VALID_LINES + [
        "Two rules link the marks: match a needs valid n with reason W, M or A; and",
        "match d is for the questions you answered with ?, and only for those.",
        "",
    ] + JUDGE_LINES


def block_head2(r: dict) -> str:
    return f"{r['n']}  ({label_of(r['domain'])})  part {PART_NAME[r['part']]}"


def sheet2_block(r: dict, item: dict, answer: str, head: Optional[str] = None) -> List[str]:
    """One item's block of the Phase 2 sheet; the retest uses it with its own
    first line (`head`)."""
    out = [SEP2, head or block_head2(r), "",
           H_QUESTION, item["question"], "", H_YOURS, answer, "", H_GOLD, item["gold_answers"][0]]
    forms = item["gold_answers"][1:]
    out += (["Also accepted:"] + [f"  {f}" for f in forms]) if forms else [NO_FORMS]
    kind = kind_of(item)
    if kind == "computed":
        out.append(number_rule(item))
    out.append("")
    src = item["source"]
    if kind == "grounded":
        out += [H_SOURCE, f'Wikipedia, "{src["title"]}", revision {src["revision"]}',
                WIKI_OLDID.format(rev=src["revision"]), src["passage"], ""]
    elif kind == "computed":
        out += [H_COMPUTED, f"Formula: {item['checks']['formula']}", values_line(item), ""]
    else:
        out += [H_EXECUTED, run_line(item), ""]
    return out


def phase2_sheet(who: str, rows: Sequence[dict], by_qid: Dict[str, dict],
                 phase1: Dict[str, str]) -> str:
    out = sheet2_head(who)
    for r in rows:
        out += sheet2_block(r, by_qid[r["qid"]], phase1[r["n"]])
    out += [SEP2, "End of the Phase 2 sheet."]
    return "\n".join(out) + "\n"


def parse_sections(chunk: List[str]) -> Dict[str, List[str]]:
    """A Phase 2 block's sections: a heading opens a section when the line
    before it is empty; the section's own last empty line is dropped."""
    out: Dict[str, List[str]] = OrderedDict()
    cur = None
    for i, ln in enumerate(chunk):
        if ln in HEADINGS and i > 0 and chunk[i - 1] == "":
            cur = ln
            out[cur] = []
        elif cur is not None:
            out[cur].append(ln)
    for k, v in out.items():
        if v and v[-1] == "":
            out[k] = v[:-1]
    return out


def block_sections(it: dict, answer: str) -> "OrderedDict[str, List[str]]":
    """What a block must show, section by section (L4)."""
    want = OrderedDict([(H_QUESTION, it["question"].split("\n")), (H_YOURS, [answer])])
    gold = [it["gold_answers"][0]]
    forms = it["gold_answers"][1:]
    gold += (["Also accepted:"] + [f"  {f}" for f in forms]) if forms else [NO_FORMS]
    kind = kind_of(it)
    if kind == "computed":
        gold.append(number_rule(it))
    want[H_GOLD] = gold
    src = it["source"]
    if kind == "grounded":
        want[H_SOURCE] = [f'Wikipedia, "{src["title"]}", revision {src["revision"]}',
                          WIKI_OLDID.format(rev=src["revision"])] + src["passage"].split("\n")
    elif kind == "computed":
        want[H_COMPUTED] = [f"Formula: {it['checks']['formula']}", values_line(it)]
    else:
        want[H_EXECUTED] = [run_line(it)]
    return want


def lock_blocks(text: str, name: str, head: List[str], rows: Sequence[dict],
                by_qid: Dict[str, dict], answers: Dict[str, str],
                head_of: Callable[[dict], str], foot: str) -> List[str]:
    """L4 for a sheet of blocks: its head, then every item once, in order, with
    its first line, question, the person's answer, the gold and every form, and
    its full source; then the foot."""
    fails = []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    cuts = [i for i, ln in enumerate(lines) if ln == SEP2]
    if lines[:cuts[0] if cuts else len(lines)] != head:
        fails.append(f"{name}: the head does not parse back")
    chunks = [lines[a + 1:b] for a, b in zip(cuts, cuts[1:])]
    tail = lines[cuts[-1] + 1:] if cuts else []
    if len(chunks) != len(rows) or tail != [foot]:
        return fails + [f"{name}: {len(chunks)} items, expected {len(rows)}"]
    for r, chunk in zip(rows, chunks):
        first = head_of(r)
        if chunk[:1] != [first] or parse_sections(chunk) != block_sections(by_qid[r["qid"]],
                                                                           answers[r["n"]]):
            fails.append(f"{name}: item {first.split()[0]} ({r['qid']}) does not show "
                         f"everything, exactly")
    return fails


def lock_phase2(text: str, who: str, rows: Sequence[dict], by_qid: Dict[str, dict],
                phase1: Dict[str, str]) -> List[str]:
    """L4 for a Phase 2 sheet."""
    return lock_blocks(text, sheet2_name(who), sheet2_head(who), rows, by_qid, phase1,
                       block_head2, "End of the Phase 2 sheet.")


# ===========================================================================
# The retest (A1.5)
# ===========================================================================

RETEST_RE = re.compile(r"^(R\d{3})\s*\|\s*valid:([^|]*)\|\s*reason:([^|]*)\|\s*note:(.*)$")
RETEST_FOOT = "End of the retest sheet."


def retest_block_head(r: dict) -> str:
    return f"{r['r']}  ({label_of(r['domain'])})"


def retest_head(who: str) -> List[str]:
    title = f"TRIAGE - TechQA - T5, retest (open book): the sheet of {who}"
    return [
        title, "-" * len(title),
        "Every question below is one you marked in Phase 2, at least 14 days ago. A",
        "fixed rule chose them; they come in a new order, with new numbers. Each block",
        "shows what your Phase 2 sheet showed: the question, your Phase 1 answer, the",
        "official answer with every form that is also accepted, and where it comes",
        "from. Judge each question again from the start, as if you saw it for the",
        f"first time, and write your marks in {retest_marks_name(who)}, on the line",
        "with the same number. There is no match mark this time. Until this sheet is",
        "sealed, leave your Phase 2 sheet and marks closed, and do not open",
        f"{RETEST_MAP}. Open book, as in Phase 2: books, Wikipedia and other web",
        "pages, and running the code are allowed; AI assistants and AI-written search",
        "summaries are not. Work alone.",
        "",
        "THE MARKS",
    ] + VALID_LINES + [""] + JUDGE_LINES


def retest_sheet(who: str, rrows: Sequence[dict], by_qid: Dict[str, dict],
                 phase1: Dict[str, str]) -> str:
    out = retest_head(who)
    for r in rrows:
        out += sheet2_block(r, by_qid[r["qid"]], phase1[r["n"]], head=retest_block_head(r))
    out += [SEP2, RETEST_FOOT]
    return "\n".join(out) + "\n"


def lock_retest(text: str, who: str, rrows: Sequence[dict], by_qid: Dict[str, dict],
                phase1: Dict[str, str]) -> List[str]:
    """L4 for the retest sheet."""
    return lock_blocks(text, retest_sheet_name(who), retest_head(who), rrows, by_qid, phase1,
                       retest_block_head, RETEST_FOOT)


def retest_marks_head(who: str, sheet_sha: str) -> List[str]:
    return [f"# TRIAGE - TechQA - T5, retest: the marks of {who}",
            f"# Sheet: {retest_sheet_name(who)}, sha256 {sheet_sha[:16]}",
            "# valid: y n | reason (only with n): W M A U O | note: free text",
            "# Lines that start with # are ignored. Do not change the numbers or these lines."]


def retest_marks_sheet(who: str, rrows: Sequence[dict], sheet_sha: str) -> str:
    out = retest_marks_head(who, sheet_sha)
    out += [f"{r['r']} | valid:  | reason:  | note:" for r in rrows]
    return "\n".join(out) + "\n"


def parse_retest(data: bytes, who: str, sheet_sha: str, numbers: Sequence[str]) -> Parsed:
    """The retest marks: valid y / n; reason W / M / A / U / O, only with n;
    note, required with O (H8 without the match mark)."""
    text, why = decode_return(data)
    if text is None:
        return Parsed({}, [why])
    found, problems = _numbered(text, RETEST_RE, retest_marks_head(who, sheet_sha), numbers)
    marks: Dict[str, object] = OrderedDict()
    for n in numbers:
        if n not in found:
            continue
        m = found[n]
        valid, reason = m.group(2).strip().lower(), m.group(3).strip().upper()
        note = m.group(4).strip()
        marks[n] = {"valid": valid, "reason": reason, "note": note}
        if valid not in VALID_CODES:
            problems.append(f"{n}: valid must be y or n")
        if reason and reason not in REASON_CODES:
            problems.append(f"{n}: reason must be one of {' '.join(REASON_CODES)}")
        if valid == "n" and not reason:
            problems.append(f"{n}: valid is n, so a reason is needed")
        if valid == "y" and reason:
            problems.append(f"{n}: valid is y, so the reason must be empty")
        if reason == "O" and not note:
            problems.append(f"{n}: reason O needs a note")
    return Parsed(marks, problems)


def draw_retest(rows: Sequence[dict], marks: Dict[str, dict]
                ) -> Tuple[List[dict], "OrderedDict[str, OrderedDict]"]:
    """A1.5. The S1 items in two strata by their Phase 2 mark - N (valid n) and
    Y (valid y) - each ranked by sha256(RETEST_SEED + qid); the first k_N =
    min(N, 50) of N and the first k_Y = min(Y, 100 - k_N) of Y are taken, put
    in the order of sha256(RETEST_ORDER_SEED + qid) and numbered R001... Returns
    the rows and, per stratum, its size N_h and k_h (design weight N_h / k_h)."""
    s1 = [r for r in rows if r["s1"]]
    strata = OrderedDict((h, [r for r in s1 if marks[r["n"]]["valid"] == v])
                         for h, v in (("N", "n"), ("Y", "y")))
    k_n = min(len(strata["N"]), RETEST_MAX_N)
    k = {"N": k_n, "Y": min(len(strata["Y"]), RETEST_N - k_n)}
    picked: List[dict] = []
    info: "OrderedDict[str, OrderedDict]" = OrderedDict()
    for h, members in strata.items():
        ranked = sorted(members, key=lambda r: rank_key(RETEST_SEED, r["qid"]))
        for i, r in enumerate(ranked[:k[h]]):
            picked.append(OrderedDict([("qid", r["qid"]), ("n", r["n"]), ("domain", r["domain"]),
                                       ("kind", r["kind"]), ("part", r["part"]),
                                       ("stratum", h), ("stratum_rank", i)]))
        info[h] = OrderedDict([("population", len(members)), ("drawn", k[h])])
    picked.sort(key=lambda r: rank_key(RETEST_ORDER_SEED, r["qid"]))
    return [OrderedDict([("r", f"R{i:03d}")] + list(r.items()))
            for i, r in enumerate(picked, 1)], info


def retest_map_bytes(who: str, rrows: Sequence[dict], info: dict, phase2_seal: dict) -> bytes:
    """t5_retest.json: no time stamp in it, so it can be rebuilt byte for byte."""
    return json_bytes(OrderedDict([
        ("format", RETEST_FORMAT), ("amendment", "A1"), ("who", who),
        ("rule", "A1.5 of scripts/stepT5_human_worksheet.py"),
        ("seeds", {"rank": RETEST_SEED, "order": RETEST_ORDER_SEED}),
        ("items_wanted", RETEST_N), ("invalid_at_most", RETEST_MAX_N),
        ("population", "the S1 items"),
        ("phase2", OrderedDict([("marks", phase2_seal["file"]),
                                ("marks_sha256", phase2_seal["sha256"]),
                                ("sheet_sha256", phase2_seal["sheet_sha256"]),
                                ("sealed_at", phase2_seal["sealed_at"])])),
        ("strata", info),
        ("weights", "N_h / k_h, that is population / drawn"),
        ("items", list(rrows))]))


# ===========================================================================
# The packet (T5a)
# ===========================================================================

@dataclass
class Packet:
    rows: List[dict]
    by_qid: Dict[str, dict]
    files: "OrderedDict[str, bytes]"           # every sheet of the packet, 1A and 1B
    sample: bytes
    fails: Dict[str, List[str]]
    exposed: Dict[str, List[str]]
    removed: int


def stage_files(stage: str, who: str) -> List[str]:
    """The files given to one person when a Phase 1 stage is released."""
    first = [BRIEFING] if stage == "1A" else []
    return first + [questions_name(stage), answers_name(stage, who)]


def build_packet(inp: Inputs) -> Packet:
    by_qid = {it["qid"]: it for it in inp.items}
    rows = draw_sample(inp.items, inp.keeps, inp.fixes)
    files: "OrderedDict[str, bytes]" = OrderedDict()
    files[BRIEFING] = briefing_text(rows).encode("utf-8")
    for part in PARTS:
        q = questions_sheet(part, rows, by_qid).encode("utf-8")
        files[questions_name(part)] = q
        for who in WHO:
            files[answers_name(part, who)] = answers_sheet(part, who, rows,
                                                           sha256_bytes(q)).encode("utf-8")
    blind, exposed, removed = lock_blind(rows, by_qid, files[BRIEFING].decode("utf-8"),
                                         fixed_texts(rows))
    sample = OrderedDict([
        ("format", SAMPLE_FORMAT), ("split", SPLIT), ("batch_sha256", PINS["t4_batch1.jsonl"]),
        ("rules", "H1-H3 of scripts/stepT5_human_worksheet.py"),
        ("seeds", {"sample": SAMPLE_SEED, "order": ORDER_SEED}),
        ("k", {"default": K_DEFAULT, **{f"{d}/{k}": v for (d, k), v in K_BY_STRATUM.items()}}),
        ("parts", {p: list(k) for p, k in PARTS.items()}),
        ("items", [dict(r, exposed_by=exposed.get(r["n"], [])) for r in rows]),
        ("exposed", {p: sum(1 for r in rows if r["part"] == p and r["n"] in exposed)
                     for p in PARTS}),
        ("removed_by_parts", removed)])
    fails: Dict[str, List[str]] = OrderedDict()
    fails["L2"] = lock_sample(rows, inp)
    fails["L3"] = blind
    fails["L4"] = lock_display(rows, by_qid, files)
    return Packet(rows, by_qid, files, json_bytes(sample), fails, exposed, removed)


def index_bytes(pk: Packet) -> bytes:
    stages = OrderedDict()
    for part in PARTS:
        names = []
        for who in WHO:
            names += [n for n in stage_files(part, who) if n not in names]
        stages[part] = OrderedDict((n, sha256_bytes(pk.files[n])) for n in names)
    idx = OrderedDict([
        ("format", INDEX_FORMAT), ("split", SPLIT), ("inputs", dict(PINS)),
        ("script_code_digest", code_digest(Path(__file__).read_bytes())),
        ("sample", {"file": "t5_sample.json", "sha256": sha256_bytes(pk.sample)}),
        ("stages", stages),
        ("parts", {p: dict(zip(("first", "last", "items"), part_span(pk.rows, p)))
                   for p in PARTS}),
        ("criteria", CRITERIA)])
    return json_bytes(idx)


def packet_pins_of(pk: Packet) -> Dict[str, str]:
    out = OrderedDict([("t5_sample.json", sha256_bytes(pk.sample))])
    out.update((n, sha256_bytes(b)) for n, b in pk.files.items())
    return out


def lock_line(key: str, name: str, fails: List[str]) -> None:
    say(f"    {key:<4}{name:<11} {'PASS' if not fails else 'FAIL'}")
    for m in fails[:15]:
        say(f"         {m}")
    if len(fails) > 15:
        say(f"         ... and {len(fails) - 15} more")


def read_seals(paths: Paths) -> List[dict]:
    return read_jsonl(paths.seals) if paths.seals.exists() else []


def describe_sample(pk: Packet, inp: Inputs) -> None:
    rows = pk.rows
    say("")
    say("  THE SAMPLE (H1-H3)")
    say("    domain        grounded  computed  executed   drawn  forced+  total")
    for d in list(techqa.DOMAINS) + ["all"]:
        mine = [r for r in rows if d == "all" or r["domain"] == d]
        k = Counter(r["kind"] for r in mine)
        s1 = sum(1 for r in mine if r["s1"])
        say(f"    {d:<12} {k['grounded']:9d} {k['computed']:9d} {k['executed']:9d} "
            f"{s1:7d} {len(mine) - s1:8d} {len(mine):6d}")
    added = [r["qid"] for r in rows if not r["s1"]]
    forced = [r for r in rows if r["forced"]]
    say(f"  forced (H2): {len(forced)} items from T4c ({len(inp.keeps)} kept, {len(inp.fixes)} "
        f"fixed); {len(forced) - len(added)} drawn by H1, {len(added)} added"
        + (f": {', '.join(added)}" if added else ""))
    for part in PARTS:
        a, b, n = part_span(rows, part)
        say(f"  part {PART_NAME[part]}: items {a}-{b} ({n}; {', '.join(PARTS[part])})")
    say("")
    say("  EXPOSURE (H6 d; the items are listed in t5_sample.json, not here)")
    for part in PARTS:
        n = sum(1 for r in rows if r["part"] == part and r["n"] in pk.exposed)
        say(f"    part {PART_NAME[part]}: {n} items show their gold in another question "
            f"seen no later")
    say(f"    removed by the split into parts: {pk.removed} places (a part-A gold in a "
        f"part-B question)")


_DEFAULT = object()


def run_packet(paths: Optional[Paths] = None, pins: Optional[Dict[str, str]] = None,
               packet_pins=_DEFAULT) -> int:
    """The CLI's --packet. The tests pass a temporary tree, their own pins and
    no packet pins; everything else is the real code path."""
    paths = paths or Paths()
    pins = pins or PINS
    packet_pins = PACKET_PINS if packet_pins is _DEFAULT else packet_pins
    banner("T5a, the packet of the blind human check")
    try:
        records = read_seals(paths)
        sealed = [s for s in records if s.get("kind") == "seal"]
        if sealed:
            raise Stop(f"{len(sealed)} sheet(s) are sealed, so the packet is frozen; "
                       f"--packet does not run again")
        if any(s.get("kind") == "amendment" for s in records):
            raise Stop("an amendment is recorded, so the packet is frozen; --packet does "
                       "not run again")
        inp = read_inputs(paths, pins)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.report("stepT5_packet.txt"))
        return 2
    say(f"  batch     : {paths.batch.name}  {len(inp.items)} items")
    say(f"  T4c       : {len(inp.keeps)} kept and {len(inp.fixes)} fixed items, forced into T5")
    say("  drawing the sample and building the sheets ...")
    pk = build_packet(inp)
    fails: Dict[str, List[str]] = OrderedDict((f"L{i}", []) for i in range(1, 6))
    fails["L1"] = inp.fails
    fails.update(pk.fails)
    again = build_packet(read_inputs(paths, pins))
    if packet_pins_of(again) != packet_pins_of(pk):
        fails["L5"].append("two builds differ")
    if packet_pins is not None:
        for name, sha in packet_pins_of(pk).items():
            if packet_pins.get(name) != sha:
                fails["L5"].append(f"{name}: sha256 {sha[:16]}..., Claude's build "
                                   f"{str(packet_pins.get(name))[:16]}...")
    describe_sample(pk, inp)
    failed = any(fails.values())
    written: List[Path] = []
    if not failed:
        planned = [(paths.sample, pk.sample)]
        planned += [(paths.outbox(w) / n, pk.files[n]) for w in WHO for n in stage_files("1A", w)]
        planned += [(paths.index, index_bytes(pk))]
        clash = [p for p, b in planned if p.exists() and p.read_bytes() != b]
        if clash:                      # e.g. Ankur's own answer sheet, already being filled in
            say("")
            say(f"  STATUS: STOPPED - {clash[0]} exists with other bytes (filled in?). Nothing")
            say("  was written; move that file somewhere safe, then run --packet again.")
            save_report(paths.report("stepT5_packet.txt"))
            return 2
        for p, b in planned:
            write_atomic(p, b)
            written.append(p)
        paths.returned_dir.mkdir(parents=True, exist_ok=True)
    say("")
    say("=" * 78)
    say("  LOCKS")
    for i, name in enumerate(["inputs", "sample", "blind", "display", "reproduce"], 1):
        lock_line(f"L{i}", name, fails[f"L{i}"])
    say("")
    if failed:
        say("  STATUS: FAIL - nothing was written; send this report to Claude.")
    else:
        say(f"  STATUS: PASS - the T5 packet: {len(pk.rows)} items "
            f"({sum(1 for r in pk.rows if r['s1'])} drawn + "
            f"{sum(1 for r in pk.rows if not r['s1'])} forced).")
        say("    files (sha256):")
        for p in written:
            say(f"      {file_sha(p)}  {p.relative_to(paths.t5)}")
        say("")
        say("  NEXT")
        say(f"    1. Give the labmate the 3 files in {paths.outbox('labmate')}")
        say("       (the briefing, the part-A questions and the part-A answer sheet).")
        say(f"    2. Ankur: do your own part A, from {paths.outbox('ankur')}, under the same")
        say("       rules. Until your own Phase 2 is sealed, open neither t5_sample.json, the")
        say("       batch, checks\\ nor any of the labmate's files: send those as they are.")
        say(f"    3. Save each sheet that comes back in {paths.returned_dir} under its own")
        say("       name, then run --check-return 1A --who <labmate|ankur>, and --seal.")
        say("    Part B is released to both of you when both part-A sheets are sealed.")
    say("  (A6: this report prints no question and no gold answer.)")
    say("=" * 78)
    save_report(paths.report("stepT5_packet.txt"))
    return 1 if failed else 0


# ===========================================================================
# T5b: state, checks, seals and releases
# ===========================================================================

@dataclass
class State:
    index: dict
    sample: dict
    rows: List[dict]
    seals: Dict[Tuple[str, str], dict]
    releases: Dict[Tuple[str, str], dict]
    amendments: Dict[str, dict] = field(default_factory=dict)


def load_state(paths: Paths, pins: Dict[str, str]) -> State:
    """The packet as written, checked against its index and the pinned inputs,
    with every seal, release and amendment recorded so far."""
    if not paths.index.exists() or not paths.sample.exists():
        raise Stop("no packet yet: run --packet first")
    index = json.loads(paths.index.read_text(encoding="utf-8"))
    if index.get("format") != INDEX_FORMAT:
        raise Stop("t5_packet_index.json is not a T5 packet index")
    if file_sha(paths.sample) != index["sample"]["sha256"]:
        raise Stop("t5_sample.json was changed after the packet was built")
    if index.get("inputs") != {k: pins[k] for k in index.get("inputs", {})}:
        raise Stop("the packet was built from other inputs than the pinned ones")
    for name, p in (("t4_batch1.jsonl", paths.batch), ("t4c_decisions.jsonl", paths.decisions)):
        if file_sha(p) != pins[name]:
            raise Stop(f"{name} changed after the packet was built")
    sample = json.loads(paths.sample.read_text(encoding="utf-8"))
    seals: Dict[Tuple[str, str], dict] = {}
    releases: Dict[Tuple[str, str], dict] = {}
    amendments: Dict[str, dict] = {}
    for rec in read_seals(paths):
        kind = rec.get("kind")
        if kind == "amendment":
            known = AMENDMENTS.get(rec.get("id"))
            if known is None or rec.get("body") != json.loads(json.dumps(known)) \
                    or rec.get("sha256") != amendment_sha(known):
                raise Stop(f"t5_seals.jsonl: amendment {rec.get('id')!r} is not the one this "
                           f"script records")
            amendments[rec["id"]] = rec
        elif kind in ("seal", "release"):
            key = (rec.get("stage"), rec.get("who"))
            if key[0] not in ALL_STAGES or key[1] not in WHO:
                raise Stop(f"t5_seals.jsonl: a {kind} record of an unknown sheet {key!r}")
            if key[0] == STAGE_R and "A1" not in amendments:
                raise Stop("t5_seals.jsonl: a retest record before amendment A1")
            (seals if kind == "seal" else releases)[key] = rec
        else:
            raise Stop(f"t5_seals.jsonl: a record of unknown kind {kind!r}")
    for (stage, _), rec in releases.items():
        if stage == STAGE_R and paths.retest.exists() \
                and file_sha(paths.retest) != rec["files"].get(RETEST_MAP):
            raise Stop(f"{RETEST_MAP} was changed after the retest was released; delete it and "
                       f"run --status, which writes it again as it was released")
    return State(index, sample, sample["items"], seals, releases, amendments)


def annotators(st: State) -> Tuple[str, ...]:
    """The people whose sheets count: both, or Ankur alone under A1."""
    if "A1" in st.amendments:
        return tuple(w for w in WHO if w not in AMENDMENTS["A1"]["closed"])
    return WHO


def is_released(st: State, stage: str, who: str) -> bool:
    if who not in annotators(st):
        return False
    return stage == "1A" or (stage, who) in st.releases


def numbers_of(st: State, stage: str) -> List[str]:
    return [r["n"] for r in st.rows if stage == "2" or r["part"] == stage]


def retest_numbers(st: State, who: str) -> List[str]:
    return [f"R{i:03d}" for i in range(1, st.releases[(STAGE_R, who)]["items"] + 1)]


def sealed_text(paths: Paths, st: State, stage: str, who: str) -> bytes:
    rec = st.seals[(stage, who)]
    p = paths.returned_dir / rec["file"]
    data = p.read_bytes() if p.exists() else b""
    if sha256_bytes(data) != rec["sha256"]:
        raise Stop(f"{p} is not the file sealed on {rec['sealed_at']} (sha256 "
                   f"{rec['sha256'][:16]}...); a sealed sheet must stay as it was")
    return data


def phase1_answers(paths: Paths, st: State, who: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for part in PARTS:
        rec = st.seals[(part, who)]
        res = parse_phase1(sealed_text(paths, st, part, who), part, who, rec["sheet_sha256"],
                           numbers_of(st, part))
        out.update(res.values)
    return out


def phase2_marks(paths: Paths, st: State, who: str) -> Dict[str, dict]:
    """The sealed Phase 2 marks, by item number."""
    rec = st.seals[("2", who)]
    res = parse_phase2(sealed_text(paths, st, "2", who), who, rec["sheet_sha256"],
                       numbers_of(st, "2"), phase1_answers(paths, st, who))
    if res.problems:
        raise Stop("the sealed Phase 2 marks do not parse: " + "; ".join(res.problems[:3]))
    return res.values


def sheet_name_for(stage: str, who: str) -> str:
    if stage in PARTS:
        return questions_name(stage)
    return retest_sheet_name(who) if stage == STAGE_R else sheet2_name(who)


def sheet_sha_for(st: State, stage: str, who: str) -> str:
    if stage in PARTS:
        return st.index["stages"][stage][questions_name(stage)]
    return st.releases[(stage, who)]["files"][sheet_name_for(stage, who)]


def check_return(paths: Paths, st: State, stage: str, who: str) -> Tuple[bytes, Parsed]:
    """H7: completeness and format only."""
    if who not in annotators(st):
        raise Stop(f"the {who}'s slot is closed by amendment A1: T5 runs on Ankur's labels "
                   f"only")
    if not is_released(st, stage, who):
        raise Stop(f"stage {stage} has not been released to the {who} yet (see --status)")
    p = paths.returned_dir / returned_name(stage, who)
    if not p.exists():
        raise Stop(f"{p} is missing: save the returned sheet there, under this name")
    data = p.read_bytes()
    if stage in PARTS:
        res = parse_phase1(data, stage, who, sheet_sha_for(st, stage, who),
                           numbers_of(st, stage))
    elif stage == STAGE_R:
        res = parse_retest(data, who, sheet_sha_for(st, stage, who), retest_numbers(st, who))
    else:
        res = parse_phase2(data, who, sheet_sha_for(st, stage, who), numbers_of(st, stage),
                           phase1_answers(paths, st, who))
    return data, res


def summary_line(stage: str, res: Parsed) -> str:
    if stage in PARTS:
        dk = sum(1 for a in res.values.values() if a == DONT_KNOW)
        return f"{len(res.values)} lines; {dk} answered ?"
    return f"{len(res.values)} lines"


def run_check(stage: str, who: str, paths: Optional[Paths] = None,
              pins: Optional[Dict[str, str]] = None) -> int:
    paths = paths or Paths()
    pins = pins or PINS
    banner(f"T5b, check of a returned sheet ({stage}, {who})")
    report = paths.report(f"stepT5_check_{stage}_{who}.txt")
    try:
        st = load_state(paths, pins)
        data, res = check_return(paths, st, stage, who)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say(f"  file   : {returned_name(stage, who)}  sha256 {sha256_bytes(data)}")
    say(f"  read   : {summary_line(stage, res)}")
    say("  (H7: completeness and format only; nothing is compared with a gold.)")
    say("")
    if res.problems:
        say(f"  PROBLEMS ({len(res.problems)})")
        for m in res.problems[:200]:
            say(f"    {m}")
        say("")
        say("  STATUS: INCOMPLETE - send the sheet back for the listed items only;")
        say("  nothing else on it may change. Then check it again.")
    else:
        say(f"  STATUS: PASS - complete. Next: --seal {stage} --who {who}")
    say("=" * 78)
    save_report(report)
    return 1 if res.problems else 0


def release_path(paths: Paths, who: str, name: str) -> Path:
    """Where a released file is written: the retest's map beside the sample,
    every other file in the person's out folder."""
    return paths.retest if name == RETEST_MAP else paths.outbox(who) / name


def shown_path(who: str, name: str) -> str:
    return name if name == RETEST_MAP else str(Path("out") / who / name)


def release_files(paths: Paths, st: State, inp: Inputs, stage: str, who: str,
                  pk: Optional[Packet] = None) -> "OrderedDict[str, bytes]":
    """The files of one person's release, checked before anything is written:
    part B against the packet index, Phase 2 and the retest by parsing them
    back (L4)."""
    if stage == STAGE_R:
        by_qid = {it["qid"]: it for it in inp.items}
        answers = phase1_answers(paths, st, who)
        rrows, info = draw_retest(st.rows, phase2_marks(paths, st, who))
        text = retest_sheet(who, rrows, by_qid, answers)
        fails = lock_retest(text, who, rrows, by_qid, answers)
        if fails:
            raise Stop("the retest sheet does not parse back: " + "; ".join(fails[:3]))
        sheet = text.encode("utf-8")
        marks = retest_marks_sheet(who, rrows, sha256_bytes(sheet)).encode("utf-8")
        return OrderedDict([(retest_sheet_name(who), sheet), (retest_marks_name(who), marks),
                            (RETEST_MAP, retest_map_bytes(who, rrows, info,
                                                          st.seals[("2", who)]))])
    if stage == "1B":
        pk = pk or build_packet(inp)
        files = OrderedDict((n, pk.files[n]) for n in stage_files("1B", who))
        for n, b in files.items():
            if sha256_bytes(b) != st.index["stages"]["1B"].get(n):
                raise Stop(f"{n} would differ from the packet index; nothing released")
        return files
    by_qid = {it["qid"]: it for it in inp.items}
    answers = phase1_answers(paths, st, who)
    text = phase2_sheet(who, st.rows, by_qid, answers)
    fails = lock_phase2(text, who, st.rows, by_qid, answers)
    if fails:
        raise Stop("the Phase 2 sheet does not parse back: " + "; ".join(fails[:3]))
    sheet = text.encode("utf-8")
    marks = marks_sheet(who, st.rows, sha256_bytes(sheet)).encode("utf-8")
    return OrderedDict([(sheet2_name(who), sheet), (marks_name(who), marks)])


def do_release(paths: Paths, st: State, pins: Dict[str, str],
               due: Sequence[Tuple[str, str]]) -> "OrderedDict[Tuple[str, str], Dict[str, bytes]]":
    """Build and check every due release, write the files, then record them.
    The files go first: if anything fails before the record, the next
    --release (or --seal, --amend) simply releases again (the same bytes)."""
    inp = read_inputs(paths, pins)
    if inp.fails:
        raise Stop("an input changed: " + "; ".join(inp.fails))
    pk = build_packet(inp) if any(s == "1B" for s, _ in due) else None
    released: "OrderedDict[Tuple[str, str], Dict[str, bytes]]" = OrderedDict()
    for stage, who in due:
        released[(stage, who)] = release_files(paths, st, inp, stage, who, pk)
    for (stage, who), files in released.items():
        for n, b in files.items():
            write_atomic(release_path(paths, who, n), b)
    with open(paths.seals, "a", encoding="utf-8", newline="\n") as fh:
        for (stage, who), files in released.items():
            rec = OrderedDict([
                ("format", SEAL_FORMAT), ("kind", "release"), ("stage", stage), ("who", who),
                ("files", OrderedDict((n, sha256_bytes(b)) for n, b in files.items())),
                ("released_at", now_iso())])
            if stage == STAGE_R:
                rec["items"] = len(json.loads(files[RETEST_MAP].decode("utf-8"))["items"])
            fh.write(jsonl_line(rec))
    return released


def restore_missing(paths: Paths, st: State, pins: Dict[str, str]) -> List[str]:
    """Write again any released file that is missing from its out folder (moved
    or deleted), after checking that the rebuilt bytes are the recorded ones."""
    missing = [(key, n) for key, rec in sorted(st.releases.items())
               for n in rec["files"] if not release_path(paths, key[1], n).exists()]
    if not missing:
        return []
    inp = read_inputs(paths, pins)
    built: Dict[Tuple[str, str], Dict[str, bytes]] = {}
    restored = []
    for (stage, who), n in missing:
        if (stage, who) not in built:
            built[(stage, who)] = release_files(paths, st, inp, stage, who)
        data = built[(stage, who)][n]
        if sha256_bytes(data) != st.releases[(stage, who)]["files"][n]:
            raise Stop(f"{shown_path(who, n)} cannot be rebuilt as it was released")
        write_atomic(release_path(paths, who, n), data)
        restored.append(shown_path(who, n))
    return restored


def retest_due(st: State, who: str) -> Optional[datetime]:
    """When the retest falls due: 14 days after the Phase 2 seal (A1.2)."""
    rec = st.seals.get(("2", who))
    if rec is None:
        return None
    return datetime.fromisoformat(rec["sealed_at"]) + timedelta(days=RETEST_MIN_DAYS)


def retest_is_due(st: State, who: str) -> bool:
    due = retest_due(st, who)
    return due is not None and _clock[0]() >= due


def shown_time(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M") + f" (UTC{t.strftime('%z')[:3]}:{t.strftime('%z')[3:]})"


def due_releases(st: State) -> List[Tuple[str, str]]:
    """The (stage, person) releases that fall due now: under H4, a stage for
    both people once both have sealed the stage before it; under A1, a stage
    for Ankur once he has sealed the stage before it, and the retest once 14
    days have passed since his Phase 2 seal."""
    due: List[Tuple[str, str]] = []
    people = annotators(st)
    for stage, before in (("1B", "1A"), ("2", "1B")):
        if all((before, w) in st.seals for w in people):
            due += [(stage, w) for w in people if (stage, w) not in st.releases]
    if "A1" in st.amendments:
        due += [(STAGE_R, w) for w in people
                if (STAGE_R, w) not in st.releases and retest_is_due(st, w)]
    return due


def say_released(st: State, released: Dict[Tuple[str, str], Dict[str, bytes]]) -> None:
    if not released:
        return
    say("")
    for (stage, who), files in released.items():
        say(f"  RELEASED: stage {stage} for {who}")
        for n, b in files.items():
            say(f"    {sha256_bytes(b)}  {shown_path(who, n)}"
                + ("  (do not open it before the retest is sealed)" if n == RETEST_MAP else ""))
    if len(annotators(st)) > 1:
        say("  Send each person only the files in their own folder, and do not open the")
        say("  labmate's files yourself: send them as they are.")
    else:
        say("  Your next sheets are in the out\\ankur\\ folder.")


def run_seal(stage: str, who: str, paths: Optional[Paths] = None,
             pins: Optional[Dict[str, str]] = None) -> int:
    paths = paths or Paths()
    pins = pins or PINS
    banner(f"T5b, seal of a returned sheet ({stage}, {who})")
    report = paths.report(f"stepT5_seal_{stage}_{who}.txt")
    try:
        st = load_state(paths, pins)
        data, res = check_return(paths, st, stage, who)
        if res.problems:
            raise Stop(f"the sheet is not complete ({len(res.problems)} problems); run "
                       f"--check-return {stage} --who {who}")
        sha = sha256_bytes(data)
        old = st.seals.get((stage, who))
        if old is not None and old["sha256"] != sha:
            raise Stop(f"refused: another file was sealed for this sheet on {old['sealed_at']} "
                       f"(sha256 {old['sha256'][:16]}...); a returned sheet is final")
        new = old is None
        if new:
            rec = OrderedDict([
                ("format", SEAL_FORMAT), ("kind", "seal"), ("stage", stage), ("who", who),
                ("file", returned_name(stage, who)), ("sha256", sha),
                ("items", len(res.values)),
                ("sheet", sheet_name_for(stage, who)),
                ("sheet_sha256", sheet_sha_for(st, stage, who)), ("sealed_at", now_iso())])
            if stage in PARTS:
                rec["dont_know"] = sum(1 for a in res.values.values() if a == DONT_KNOW)
            with open(paths.seals, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(jsonl_line(rec))
            st = load_state(paths, pins)
        due = due_releases(st)
        released = do_release(paths, st, pins, due) if due else OrderedDict()
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say(f"  file      : {returned_name(stage, who)}")
    say(f"  sha256    : {sha}")
    say(f"  read      : {summary_line(stage, res)}")
    say(f"  {'sealed now' if new else 'already sealed (the same file); nothing changed'}")
    say_released(st, released)
    say("")
    say_next(paths, load_state(paths, pins))
    say("  STATUS: PASS - send this report to Claude; the sha256 goes into the project doc.")
    say("=" * 78)
    save_report(report)
    return 0


def run_amend(aid: str, paths: Optional[Paths] = None,
              pins: Optional[Dict[str, str]] = None) -> int:
    """--amend: record an amendment once, then make any release that falls due
    under it. It is refused once a Phase 2 sheet exists for anyone, or once a
    person whose slot it closes has sealed a sheet."""
    paths = paths or Paths()
    pins = pins or PINS
    banner(f"T5b, amendment {aid}")
    report = paths.report(f"stepT5_amend_{aid}.txt")
    try:
        if aid not in AMENDMENTS:
            raise Stop(f"this script knows no amendment {aid!r}")
        body = AMENDMENTS[aid]
        st = load_state(paths, pins)
        new = aid not in st.amendments
        if new:
            phase2 = sorted({w for (s, w) in list(st.seals) + list(st.releases) if s == "2"})
            if phase2:
                raise Stop(f"refused: a Phase 2 sheet already exists ({', '.join(phase2)}); "
                           f"{aid} could only be made before any Phase 2 sheet existed")
            closed = sorted(f"{s} ({w})" for (s, w) in st.seals if w in body["closed"])
            if closed:
                raise Stop(f"refused: sheets of a slot {aid} closes are sealed: "
                           f"{', '.join(closed)}")
            rec = OrderedDict([
                ("format", SEAL_FORMAT), ("kind", "amendment"), ("id", aid),
                ("sha256", amendment_sha(body)), ("body", body),
                ("script_code_digest", code_digest(Path(__file__).read_bytes())),
                ("made_at", now_iso())])
            with open(paths.seals, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(jsonl_line(rec))
            st = load_state(paths, pins)
        due = due_releases(st)
        released = do_release(paths, st, pins, due) if due else OrderedDict()
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    rec = st.amendments[aid]
    say(f"  amendment : {aid}, sha256 {rec['sha256']}")
    say(f"  recorded  : {rec['made_at']}" + ("  (now)" if new else
                                              "  (earlier; nothing changed)"))
    say(f"  script    : code digest {rec['script_code_digest'][:16]}...")
    say("")
    say("  WHAT IT CHANGES (the full text is in the pre-registration)")
    say("    annotators : " + ", ".join(body["annotators"]) + "; closed: "
        + ", ".join(body["closed"]))
    say(f"    release    : {body['release']}")
    say(f"    primary    : {body['primary']}")
    say(f"    criteria   : accuracy >= {body['accuracy_required']:.2f} required, "
        f"{body['accuracy_target']:.2f} target ({body['accuracy_interval']})")
    say(f"    reliability: {body['reliability']}")
    say(f"                 kappa >= {body['reliability_required']:.2f} required, "
        f"{body['reliability_target']:.2f} target; the gate needs at least "
        f"{body['reliability_needs_invalid_items']} items marked n")
    rt = body["retest"]
    say(f"    retest     : {rt['items']} items (at most {rt['from_invalid_at_most']} marked n in "
        f"Phase 2), no earlier than {rt['min_days_after_phase2']} days after the Phase 2 seal")
    say(f"    invalid    : {body['invalid_items']}")
    say_released(st, released)
    say("")
    say_next(paths, load_state(paths, pins))
    say("  STATUS: PASS - send this report to Claude.")
    say("  (A6: this report prints no question and no gold answer.)")
    say("=" * 78)
    save_report(report)
    return 0


def say_next(paths: Paths, st: State) -> None:
    people = annotators(st)
    a1 = "A1" in st.amendments
    cols = STAGES + ((STAGE_R,) if a1 else ())
    say("  WHERE THINGS STAND" + ("  (amendment A1: Ankur alone)" if a1 else ""))
    say("    who        1A          1B          Phase 2" + ("     Retest" if a1 else ""))
    for w in WHO:
        if w not in people:
            say(f"    {w:<10} closed by amendment A1")
            continue
        cells = []
        for s in cols:
            due = retest_due(st, w) if s == STAGE_R else None
            cells.append("sealed" if (s, w) in st.seals else
                         "released" if is_released(st, s, w) else
                         "due now" if due is not None and retest_is_due(st, w) else
                         f"from {due:%Y-%m-%d}" if due is not None else "-")
        say(f"    {w:<10} " + "".join(f"{c:<12}" for c in cells).rstrip())
    todo = []
    for w in people:
        if (cols[-1], w) in st.seals:
            todo.append(f"{w}: done - every sheet is sealed")
            continue
        for i, s in enumerate(cols):
            if is_released(st, s, w) and (s, w) not in st.seals:
                todo.append(f"{w}: return and seal {returned_name(s, w)} "
                            f"(files in {paths.outbox(w)})")
                break
            nxt = cols[i + 1] if i + 1 < len(cols) else None
            if (s, w) in st.seals and nxt and not is_released(st, nxt, w):
                other = [x for x in people if (s, x) not in st.seals]
                if nxt == STAGE_R and not retest_is_due(st, w):
                    todo.append(f"{w}: waiting - the retest is released on or after "
                                f"{shown_time(retest_due(st, w))}, {RETEST_MIN_DAYS} days after "
                                f"the Phase 2 seal; then run --release")
                elif nxt == STAGE_R or not other:
                    todo.append(f"{w}: stage {nxt} is due now - run --release")
                else:
                    todo.append(f"{w}: waiting - stage {nxt} is released when "
                                f"{' and '.join(other)} has sealed stage {s} too")
                break
    if all((cols[-1], w) in st.seals for w in people):
        todo = [("both Phase 2 sheets are sealed" if len(people) > 1 else
                 f"{people[0]}'s Phase 2 sheet and retest are sealed")
                + ": T5c (scoring) comes next"]
    say("  NEXT")
    for t in todo:
        say(f"    {t}")


def run_release(paths: Optional[Paths] = None, pins: Optional[Dict[str, str]] = None) -> int:
    """--release: make every release that falls due now - under A1, the retest
    once 14 days have passed since the Phase 2 seal - and write again any
    released file that is missing."""
    paths = paths or Paths()
    pins = pins or PINS
    banner("T5b, release")
    report = paths.report("stepT5_release.txt")
    try:
        st = load_state(paths, pins)
        restored = restore_missing(paths, st, pins)
        due = due_releases(st)
        released = do_release(paths, st, pins, due) if due else OrderedDict()
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    for name in restored:
        say(f"  restored {name} (it was missing; the bytes are the released ones)")
    if not released:
        say("  Nothing falls due now.")
    say_released(st, released)
    say("")
    say_next(paths, load_state(paths, pins))
    say("  STATUS: PASS - send this report to Claude.")
    say("  (A6: this report prints no question and no gold answer.)")
    say("=" * 78)
    save_report(report)
    return 0


def run_status(paths: Optional[Paths] = None, pins: Optional[Dict[str, str]] = None) -> int:
    paths = paths or Paths()
    pins = pins or PINS
    banner("T5b, status")
    try:
        st = load_state(paths, pins)
        restored = restore_missing(paths, st, pins)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.report("stepT5_status.txt"))
        return 2
    for aid, rec in sorted(st.amendments.items()):
        say(f"  amendment {aid:<5} {rec['sha256']}  {rec['made_at']}")
    for (s, w), rec in sorted(st.seals.items()):
        say(f"  sealed   {s:<3} {w:<8} {rec['sha256']}  {rec['sealed_at']}")
    for name in restored:
        say(f"  restored {name} (it was missing; the bytes are the released ones)")
    say("")
    say_next(paths, st)
    say("=" * 78)
    save_report(paths.report("stepT5_status.txt"))
    return 0


# ===========================================================================
# --test: regression tests (no network)
# ===========================================================================

def _g(qid, domain, question, golds, title="Some article", passage=None):
    return {"qid": qid, "domain": domain, "subdomain": "x", "question": question,
            "gold_answers": golds, "answer_type": "term", "numeric_value": None,
            "unit": None, "tolerance": None,
            "source": {"kind": "grounded", "title": title, "url": "https://en.wikipedia.org/x",
                       "license": "CC BY-SA 4.0",
                       "passage": passage or f"A passage that names {golds[0]} once.",
                       "revision": 1234567, "accessed": "2026-10-01"},
            "generator": {"method": "chat", "template_id": None, "seed": None, "params": {}},
            "checks": {}, "verified_by_human": None}


def _c(qid, domain, question, gold, tol=0.05, unit="J"):
    it = _g(qid, domain, question, [gold, f"{gold} {unit}"])
    it.update(answer_type="number", numeric_value=float(gold), unit=unit, tolerance=tol)
    it["source"].update(kind="computed", passage=None)
    it["generator"] = {"method": "template", "template_id": "t.v1", "seed": 1,
                       "params": {"x": "12", "y": "3.5"}}
    it["checks"] = {"formula": "E = x * y"}
    return it


def _e(qid, question_code, output):
    it = _g(qid, "programming", f"What does this Python code print?\n\n```python\n"
                                f"{question_code}\n```", [output])
    it.update(answer_type="code_output")
    it["source"].update(kind="executed", passage=None, title="snippet", url=None,
                        revision=None, accessed=None)
    it["generator"] = {"method": "python-exec", "template_id": None, "seed": None,
                       "params": {"hash_seeds": [0, 20260909], "candidate": "S1",
                                  "stratum": "short"}}
    return it


def _fixture() -> List[dict]:
    """A miniature batch: physics (4 grounded, 4 computed), biology (5 grounded),
    programming (4 grounded, 4 executed). Golds are invented and distinct."""
    return [
        _g("phy_10001", "physics", "Which quantity is measured in pascals?", ["pressure"]),
        _g("phy_10002", "physics", "Which particle carries the strong force?", ["gluon"]),
        _g("phy_10003", "physics", "Which scale starts at absolute zero?", ["kelvin scale"]),
        _g("phy_10004", "physics", "Which law relates voltage and current?", ["ohm's law"]),
        _c("phy_20001", "physics", "What energy, in joules, is 12 times 3.5 J?", "42.0"),
        _c("phy_20002", "physics", "A lamp uses 2.25 W for 4 s. What energy, in joules?", "9.00",
           tol=0.005),
        _c("phy_20003", "physics", "What is 7.5 times 30 J, in joules?", "225", tol=0.5),
        _c("phy_20004", "physics", "What is 0.125 times 80 J, in joules?", "10.0"),
        _g("bio_10001", "biology", "Which organelle makes ATP?", ["mitochondrion", "mitochondria"]),
        _g("bio_10002", "biology", "Which molecule carries amino acids to ribosomes?", ["tRNA"]),
        _g("bio_10003", "biology", "Which gland makes insulin?", ["pancreas"]),
        _g("bio_10004", "biology", "Which pigment makes leaves green?", ["chlorophyll"]),
        _g("bio_10005", "biology", "Which vessels carry blood to the heart?", ["veins"]),
        _g("prog_10001", "programming", "Which keyword skips to a loop's next turn?",
           ["continue"]),
        _g("prog_10002", "programming", "Which structure is last in, first out?", ["stack"]),
        _g("prog_10003", "programming", "Which sort repeatedly swaps neighbours?", ["bubble sort"]),
        _g("prog_10004", "programming", "Which notation describes growth rates?", ["big O"]),
        _e("prog_30001", "print(6 * 7 + 100)", "142"),
        _e("prog_30002", "print('ab' * 3)", "ababab"),
        _e("prog_30003", "print(len('hello world'))", "11"),
        _e("prog_30004", "print([x * 2 for x in range(1, 4)])", "[2, 4, 6]"),
    ]


class _Tree:
    """A temporary techqa tree with the miniature batch and T4c decisions that
    kept phy_10004 and bio_10005 and fixed one item into prog_10004."""

    def __init__(self, case: unittest.TestCase, items: Optional[List[dict]] = None,
                 k: Optional[Dict[Tuple[str, str], int]] = None):
        self.tmp = tempfile.TemporaryDirectory()
        case.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paths = p = Paths(techqa_dir=root / "techqa", out_dir=root / "outputs")
        self.items = items if items is not None else _fixture()
        self.write_batch()
        head = {"kind": "header", "built": {"t5_forced": ["phy_10004", "bio_10005"]}}
        dec = [head,
               {"kind": "decision", "qid": "phy_10004", "outcome": "keep", "fix": None},
               {"kind": "decision", "qid": "bio_10005", "outcome": "keep", "fix": None},
               {"kind": "decision", "qid": "prog_10009", "outcome": "fix",
                "fix": {"new_qid": "prog_10004"}}]
        write_atomic(p.decisions, "".join(jsonl_line(d) for d in dec).encode("utf-8"))
        self.pins = {"t4_batch1.jsonl": file_sha(p.batch),
                     "t4c_decisions.jsonl": file_sha(p.decisions)}
        old = techqa.SPLITS.get(SPLIT)
        techqa.SPLITS[SPLIT] = str(p.batch)                     # an absolute path wins
        case.addCleanup(techqa.SPLITS.__setitem__, SPLIT, old)
        me = sys.modules[__name__]
        for pt in (mock.patch.object(me, "K_DEFAULT", 2),
                   mock.patch.object(me, "K_BY_STRATUM", k or {("biology", "grounded"): 3}),
                   mock.patch.object(me, "PINS", self.pins)):
            pt.start()
            case.addCleanup(pt.stop)

    def write_batch(self):
        p = self.paths
        data = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in self.items)
        write_atomic(p.batch, data.encode("utf-8"))
        write_atomic(p.batch.with_suffix(".sha256"),
                     f"{file_sha(p.batch)}  data/techqa/drafts/t4_batch1.jsonl\n".encode("utf-8"))

    def run(self, fn, *args):
        _echo[0] = False
        try:
            return fn(*args, paths=self.paths, pins=self.pins)
        finally:
            _echo[0] = True

    def packet(self) -> int:
        _echo[0] = False
        try:
            return run_packet(self.paths, self.pins, packet_pins=None)
        finally:
            _echo[0] = True

    def fill(self, stage: str, who: str, value=None) -> Path:
        """Fill the released sheet of `who` and save it in returned/. `value`
        maps a number to an answer (Phase 1) or a mark line tail (Phase 2, R)."""
        src = self.paths.outbox(who) / returned_name(stage, who)
        lines = src.read_text(encoding="utf-8").split("\n")
        out = []
        for ln in lines:
            m = re.match(r"^(R?\d{3}) \|", ln)
            if m and stage in PARTS:
                v = (value or {}).get(m.group(1), "an answer")
                ln = f"{ln} {v}"
            elif m and stage == STAGE_R:
                v = (value or {}).get(m.group(1), "valid: y | reason:  | note:")
                ln = f"{m.group(1)} | {v}"
            elif m:
                v = (value or {}).get(m.group(1), "match: w | valid: y | reason:  | note:")
                ln = f"{m.group(1)} | {v}"
            out.append(ln)
        dest = self.paths.returned_dir / returned_name(stage, who)
        write_atomic(dest, "\n".join(out).encode("utf-8"))
        return dest


def report_text(paths: Paths, name: str) -> str:
    return paths.report(name).read_text(encoding="utf-8")


T0 = datetime(2026, 10, 24, 10, 52, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))


def _set_clock(case: unittest.TestCase, when: datetime) -> None:
    """Move the script's clock for the rest of a test."""
    old = _clock[0]
    _clock[0] = lambda: when
    case.addCleanup(_clock.__setitem__, 0, old)


def _assert_a6(case: unittest.TestCase, paths: Paths, names: Sequence[str],
               items: Sequence[dict]) -> None:
    for name in names:                                                   # A6
        text = report_text(paths, name)
        for it in items:
            case.assertNotIn(it["question"], text, name)
            for g in it["gold_answers"]:
                if g.isalpha() and len(g) >= 4:
                    case.assertNotIn(g, text, name)


def lock_state(report: str, key: str) -> str:
    for ln in report.splitlines():
        parts = ln.split()
        if parts[:1] == [key] and parts[-1] in ("PASS", "FAIL"):
            return parts[-1]
    return "?"


class TestSample(unittest.TestCase):

    def test_draw_strata_forced_order(self):
        tree = _Tree(self)
        inp = read_inputs(tree.paths, tree.pins)
        self.assertEqual(inp.fails, [])
        rows = draw_sample(inp.items, inp.keeps, inp.fixes)
        s1 = Counter((r["domain"], r["kind"]) for r in rows if r["s1"])
        self.assertEqual(s1, Counter({("physics", "grounded"): 2, ("physics", "computed"): 2,
                                      ("biology", "grounded"): 3, ("programming", "grounded"): 2,
                                      ("programming", "executed"): 2}))
        forced = {r["qid"]: r["forced"] for r in rows if r["forced"]}
        self.assertEqual(forced, {"phy_10004": "keep", "bio_10005": "keep", "prog_10004": "fix"})
        self.assertEqual([r["n"] for r in rows], [f"{i:03d}" for i in range(1, len(rows) + 1)])
        self.assertEqual([r["part"] for r in rows],
                         sorted((r["part"] for r in rows), key=list(PARTS).index))
        for r in rows:
            self.assertIn(r["kind"], PARTS[r["part"]])
        self.assertEqual(lock_sample(rows, inp), [])
        # the ranking is the documented one
        phys = sorted([it for it in inp.items if it["qid"].startswith("phy_1")],
                      key=lambda it: rank_key(SAMPLE_SEED, it["qid"]))
        drawn = [r["qid"] for r in rows if r["domain"] == "physics" and r["kind"] == "grounded"
                 and r["s1"]]
        self.assertEqual(sorted(drawn), sorted(it["qid"] for it in phys[:2]))
        bad = [dict(r) for r in rows]
        bad[0]["n"] = "099"
        self.assertTrue(lock_sample(bad, inp))

    def test_matcher_is_the_item_rule(self):
        golds = [["pressure"], ["kelvin scale"], ["ohm's law"], ["142"], ["big O"],
                 ["mitochondrion", "mitochondria"]]
        texts = ["The pressure is high.", "a scale named after Kelvin", "Ohm's law holds",
                 "it was 142 m", "Big-O notation", "the mitochondria of cells", "kelvin",
                 "scale kelvin", ""]
        for g in golds:
            m = GoldMatcher(g)
            for t in texts:
                self.assertEqual(m.shows(NormText(t)), techqa.matches_text(g, t), (g, t))


ALL_FIXTURE_STRATA = {("physics", "grounded"): 4, ("physics", "computed"): 4,
                      ("biology", "grounded"): 5, ("programming", "grounded"): 4,
                      ("programming", "executed"): 4}


class TestBlind(unittest.TestCase):

    def test_blind_rules(self):
        tree = _Tree(self, k=ALL_FIXTURE_STRATA)                 # every item is drawn
        inp = read_inputs(tree.paths, tree.pins)
        rows = draw_sample(inp.items, inp.keeps, inp.fixes)
        self.assertEqual(len(rows), len(inp.items))
        n_of = {r["qid"]: r["n"] for r in rows}

        def blind(items, briefing="Nothing here.", fixed=None):
            by_qid = {it["qid"]: it for it in items}
            return lock_blind(rows, by_qid, briefing, fixed or fixed_texts(rows))

        fails, exposed, removed = blind(inp.items)
        self.assertEqual((fails, dict(exposed), removed), ([], {}, 0))
        # (b) a gold in the briefing
        fails, _, _ = blind(inp.items, "Intro.\n\nThe word gluon here.")
        self.assertEqual(fails, [f"the briefing, paragraph 2, shows the gold of item "
                                 f"{n_of['phy_10002']} (phy_10002)"])
        # (c) a part-B gold in part A's fixed text fails; a part-A gold in part B's does not
        fx = fixed_texts(rows)
        fx["1A"].append("Mention ababab here.")                           # prog_30002, part B
        fx["1B"].append("Mention the pancreas here.")                     # bio_10003, part A
        fails, _, _ = blind(inp.items, fixed=fx)
        self.assertEqual(len(fails), 1)
        self.assertIn(f"item {n_of['prog_30002']} (prog_30002)", fails[0])
        # (a) its own question; (d) exposure within a part; the split removes B -> A
        items = json.loads(json.dumps(inp.items))
        by = {it["qid"]: it for it in items}
        by["phy_10002"]["question"] = "Which particle, the gluon, carries the strong force?"
        by["phy_20001"]["question"] = "Under pressure, what is 12 times 3.5 J, in joules?"
        by["bio_10003"]["question"] = "Which gland, beside the stack of organs, makes insulin?"
        by["prog_30003"]["question"] += "\n# 142 is not printed"
        fails, exposed, removed = blind(items)
        self.assertEqual(fails, [f"item {n_of['phy_10002']} (phy_10002): its gold occurs in "
                                 f"its own question"])
        self.assertEqual(removed, 1)                                      # phy_20001 -> phy_10001
        self.assertEqual(dict(exposed), {n_of["prog_10002"]: [n_of["bio_10003"]],
                                         n_of["prog_30001"]: [n_of["prog_30003"]]})


class TestSheets(unittest.TestCase):

    def test_round_trip_and_returns(self):
        tree = _Tree(self)
        inp = read_inputs(tree.paths, tree.pins)
        pk = build_packet(inp)
        self.assertEqual(pk.fails, {"L2": [], "L3": [], "L4": []})
        q = pk.files[questions_name("1B")]
        head, blocks, foot = parse_questions_sheet(q.decode("utf-8"))
        b_rows = [r for r in pk.rows if r["part"] == "1B"]
        self.assertEqual([b[0] for b in blocks], [r["n"] for r in b_rows])
        for (n, lab, text), r in zip(blocks, b_rows):
            self.assertEqual(text, pk.by_qid[r["qid"]]["question"])      # code blocks intact
        # a changed question is caught by L4
        broken = OrderedDict(pk.files)
        broken[questions_name("1B")] = q.replace(b"print(", b"print (", 1)
        self.assertTrue(lock_display(pk.rows, pk.by_qid, broken))
        # Phase 1 returns: complete, CRLF + BOM, empty line, missing, duplicate, other sheet
        nums = [r["n"] for r in b_rows]
        sha = sha256_bytes(q)
        tmpl = pk.files[answers_name("1B", "labmate")].decode("utf-8")
        full = "\n".join(ln + " 42" if re.match(r"^\d{3} \|", ln) else ln
                         for ln in tmpl.split("\n"))
        def probs(text, who="labmate"):
            return parse_phase1(text.encode("utf-8"), "1B", who, sha, nums).problems

        self.assertEqual(probs(full), [])
        crlf = b"\xef\xbb\xbf" + full.replace("\n", "\r\n").encode("utf-8")
        res = parse_phase1(crlf, "1B", "labmate", sha, nums)
        self.assertEqual(res.problems, [])
        self.assertEqual(set(res.values.values()), {"42"})
        one_empty = full.replace(f"{nums[0]} | answer: 42", f"{nums[0]} | answer:")
        self.assertEqual(probs(one_empty), [f"{nums[0]}: {NO_ANSWER}"])
        missing = full.replace(f"{nums[1]} | answer: 42\n", "")
        self.assertIn(f"{nums[1]}: the line is missing", probs(missing))
        dup = full + f"\n{nums[2]} | answer: 7"
        self.assertIn(f"{nums[2]}: two lines", probs(dup))
        self.assertTrue(probs(full, "ankur"))                         # another person's sheet
        utf16 = full.encode("utf-16")
        self.assertIn("UTF-16", parse_phase1(utf16, "1B", "labmate", sha, nums).problems[0])

    def test_phase2_rules(self):
        nums = ["001", "002", "003", "004", "005"]
        p1 = {"001": "Mars", "002": "?", "003": "N2", "004": "x", "005": "y"}
        body = ["001 | match: c | valid: y | reason:  | note:",
                "002 | match: d | valid: y | reason:  | note:",
                "003 | match: a | valid: n | reason: A | note: a usual name",
                "004 | match: w | valid: n | reason: O | note: typo in the unit",
                "005 | match: W | valid: Y | reason:  | note: |pipes| are fine in a note"]
        text = "\n".join(marks_head("labmate", "f" * 64) + body)
        res = parse_phase2(text.encode("utf-8"), "labmate", "f" * 64, nums, p1)
        self.assertEqual(res.problems, [])
        self.assertEqual(res.values["005"]["note"], "|pipes| are fine in a note")
        bad = ["001 | match: d | valid: y | reason:  | note:",          # d without ?
               "002 | match: w | valid: y | reason:  | note:",          # ? without d
               "003 | match: a | valid: y | reason:  | note:",          # a with y
               "004 | match: w | valid: n | reason: O | note:",         # O without note
               "005 | match: c | valid: y | reason: W | note:"]         # reason with y
        text = "\n".join(marks_head("labmate", "f" * 64) + bad)
        probs = parse_phase2(text.encode("utf-8"), "labmate", "f" * 64, nums, p1).problems
        for n in nums:
            self.assertTrue(any(p.startswith(n) for p in probs), n)

    def test_phase2_sheet_shows_everything(self):
        tree = _Tree(self)
        inp = read_inputs(tree.paths, tree.pins)
        pk = build_packet(inp)
        answers = {r["n"]: ("?" if i % 3 == 0 else f"answer {i}") for i, r in enumerate(pk.rows)}
        text = phase2_sheet("labmate", pk.rows, pk.by_qid, answers)
        self.assertEqual(lock_phase2(text, "labmate", pk.rows, pk.by_qid, answers), [])
        g = next(r for r in pk.rows if r["kind"] == "grounded")
        passage = pk.by_qid[g["qid"]]["source"]["passage"]
        self.assertIn(passage, text)
        cut = text.replace(passage, passage[:-5], 1)
        self.assertTrue(lock_phase2(cut, "labmate", pk.rows, pk.by_qid, answers))
        c = next((r for r in pk.rows if r["kind"] == "computed"), None)
        if c is not None:
            self.assertIn(number_rule(pk.by_qid[c["qid"]]), text)
        self.assertEqual(decimals_of(0.5), 0)
        self.assertEqual(decimals_of(0.05), 1)
        self.assertEqual(decimals_of(5e-05), 4)


class TestFlow(unittest.TestCase):

    def test_packet_seal_release(self):
        tree = _Tree(self)
        p = tree.paths
        self.assertEqual(tree.packet(), 0)
        rep = report_text(p, "stepT5_packet.txt")
        self.assertIn("STATUS: PASS", rep)
        for it in tree.items:                                            # A6
            self.assertNotIn(it["question"], rep)
            for g in it["gold_answers"]:
                if g.isalpha() and len(g) >= 4:
                    self.assertNotIn(g, rep)
        self.assertEqual(sorted(x.name for x in p.outbox("labmate").iterdir()),
                         sorted(stage_files("1A", "labmate")))
        self.assertFalse((p.outbox("labmate") / questions_name("1B")).exists())
        first = {x: x.read_bytes() for x in p.t5.rglob("*") if x.is_file()}
        self.assertEqual(tree.packet(), 0)                               # same bytes again
        self.assertEqual({x: x.read_bytes() for x in p.t5.rglob("*") if x.is_file()}, first)
        mine = p.outbox("ankur") / answers_name("1A", "ankur")           # being filled in
        mine.write_bytes(mine.read_bytes().replace(b"001 | answer:", b"001 | answer: x"))
        kept = mine.read_bytes()
        self.assertEqual(tree.packet(), 2)                               # never overwritten
        self.assertEqual(mine.read_bytes(), kept)
        mine.write_bytes(first[mine])
        # 1B is not released before both 1A sheets are sealed
        tree.fill("1A", "labmate")
        self.assertEqual(tree.run(run_check, "1A", "labmate"), 0)
        self.assertEqual(tree.run(run_seal, "1A", "labmate"), 0)
        self.assertEqual(tree.run(run_check, "1B", "labmate"), 2)
        self.assertFalse((p.outbox("labmate") / questions_name("1B")).exists())
        self.assertEqual(tree.run(run_status), 0)
        self.assertIn("labmate: waiting - stage 1B is released when ankur has sealed stage 1A",
                      report_text(p, "stepT5_status.txt"))
        # a different file for a sealed sheet is refused; the same one is a no-op
        tree.fill("1A", "labmate", {"001": "changed"})
        self.assertEqual(tree.run(run_seal, "1A", "labmate"), 2)
        self.assertIn("refused", report_text(p, "stepT5_seal_1A_labmate.txt"))
        tree.fill("1A", "labmate")
        self.assertEqual(tree.run(run_seal, "1A", "labmate"), 0)
        self.assertIn("already sealed", report_text(p, "stepT5_seal_1A_labmate.txt"))
        # an incomplete sheet cannot be sealed
        dest = tree.fill("1A", "ankur")
        dest.write_text(dest.read_text(encoding="utf-8").replace("an answer", "", 1),
                        encoding="utf-8")
        self.assertEqual(tree.run(run_check, "1A", "ankur"), 1)
        self.assertEqual(tree.run(run_seal, "1A", "ankur"), 2)
        tree.fill("1A", "ankur")
        self.assertEqual(tree.run(run_seal, "1A", "ankur"), 0)
        for w in WHO:                                                    # 1B released to both
            self.assertEqual((p.outbox(w) / questions_name("1B")).read_bytes(),
                             build_packet(read_inputs(p, tree.pins)).files[questions_name("1B")])
        gone = p.outbox("labmate") / answers_name("1B", "labmate")      # moved away: restored
        kept = gone.read_bytes()
        gone.unlink()
        self.assertEqual(tree.run(run_status), 0)
        self.assertEqual(gone.read_bytes(), kept)
        self.assertIn("restored", report_text(p, "stepT5_status.txt"))
        # Phase 2 only after both 1B sheets; it shows each person's own answers
        b_nums = [r["n"] for r in draw_sample(*self._inp(tree)) if r["part"] == "1B"]
        tree.fill("1B", "labmate", {b_nums[0]: "?"})
        self.assertEqual(tree.run(run_seal, "1B", "labmate"), 0)
        self.assertFalse((p.outbox("labmate") / sheet2_name("labmate")).exists())
        tree.fill("1B", "ankur")
        self.assertEqual(tree.run(run_seal, "1B", "ankur"), 0)
        sheet = (p.outbox("labmate") / sheet2_name("labmate")).read_text(encoding="utf-8")
        self.assertIn(f"{H_YOURS}\n?\n", sheet)
        self.assertNotIn(f"{H_YOURS}\n?\n",
                         (p.outbox("ankur") / sheet2_name("ankur")).read_text(encoding="utf-8"))
        # Phase 2 marks: d is required exactly where ? was written
        self.assertEqual(self._seal2(tree, "labmate", b_nums[0]), 0)
        self.assertEqual(self._seal2(tree, "ankur", None), 0)
        st = load_state(p, tree.pins)
        self.assertEqual(len(st.seals), 6)
        self.assertEqual(len(st.releases), 4)
        self.assertEqual(tree.packet(), 2)                               # frozen now
        self.assertEqual(tree.run(run_status), 0)
        self.assertIn("T5c (scoring) comes next", report_text(p, "stepT5_status.txt"))
        _set_clock(self, datetime.now().astimezone() + timedelta(days=30))
        self.assertEqual(tree.run(run_release), 0)                       # no retest without A1
        self.assertIn("Nothing falls due now.", report_text(p, "stepT5_release.txt"))
        self.assertFalse(p.retest.exists())
        # a sealed file that changes afterwards stops the next command
        (p.returned_dir / answers_name("1A", "ankur")).write_bytes(b"changed")
        self.assertEqual(tree.run(run_check, "2", "ankur"), 2)

    @staticmethod
    def _inp(tree):
        inp = read_inputs(tree.paths, tree.pins)
        return inp.items, inp.keeps, inp.fixes

    def _seal2(self, tree, who, dk):
        tree.fill("2", who)
        dest = tree.paths.returned_dir / marks_name(who)
        self.assertEqual(tree.run(run_check, "2", who), 1 if dk else 0)
        if dk:
            text = dest.read_text(encoding="utf-8").replace(
                f"{dk} | match: w", f"{dk} | match: d")
            dest.write_text(text, encoding="utf-8")
        return tree.run(run_seal, "2", who)

    def test_changed_input_writes_nothing(self):
        tree = _Tree(self)
        tree.items[0]["question"] += " "
        tree.write_batch()
        self.assertEqual(tree.packet(), 1)                               # L1: not the pinned batch
        self.assertEqual(lock_state(report_text(tree.paths, "stepT5_packet.txt"), "L1"), "FAIL")
        self.assertFalse(tree.paths.index.exists())
        techqa.SPLITS[SPLIT] = str(tree.paths.techqa_dir / "elsewhere.jsonl")
        self.assertEqual(tree.packet(), 2)                               # the split elsewhere


class TestAmendment(unittest.TestCase):
    """A1: Ankur alone. Recorded once, before any Phase 2 sheet; his stages no
    longer wait; the labmate's slot is closed; tampering is caught."""

    def _seal(self, tree, stage, who="ankur", value=None):
        tree.fill(stage, who, value)
        return tree.run(run_seal, stage, who)

    def test_single_annotator_flow(self):
        tree = _Tree(self)
        p = tree.paths
        self.assertEqual(tree.packet(), 0)
        before = {x: x.read_bytes() for x in p.t5.rglob("*") if x.is_file()}
        # under H4, Ankur's sealed part A releases nothing while the labmate is missing
        self.assertEqual(self._seal(tree, "1A"), 0)
        self.assertFalse((p.outbox("ankur") / questions_name("1B")).exists())
        # A1: recorded once; Ankur's part B is released at once
        self.assertEqual(tree.run(run_amend, "A1"), 0)
        rep = report_text(p, "stepT5_amend_A1.txt")
        self.assertIn("(now)", rep)
        self.assertIn("RELEASED: stage 1B for ankur", rep)
        pk = build_packet(read_inputs(p, tree.pins))
        for n in stage_files("1B", "ankur"):
            self.assertEqual((p.outbox("ankur") / n).read_bytes(), pk.files[n])
        self.assertFalse((p.outbox("labmate") / questions_name("1B")).exists())
        for x, b in before.items():                    # the packet itself is untouched
            if x.name != "t5_seals.jsonl":
                self.assertEqual(x.read_bytes(), b, x)
        n_lines = len(read_seals(p))
        self.assertEqual(tree.run(run_amend, "A1"), 0)                  # a second time: no-op
        self.assertIn("nothing changed", report_text(p, "stepT5_amend_A1.txt"))
        self.assertEqual(len(read_seals(p)), n_lines)
        # the labmate's slot is closed
        tree.fill("1A", "labmate")
        self.assertEqual(tree.run(run_check, "1A", "labmate"), 2)
        self.assertIn("closed by amendment A1", report_text(p, "stepT5_check_1A_labmate.txt"))
        self.assertEqual(tree.run(run_seal, "1A", "labmate"), 2)
        # part B, then Phase 2: Ankur alone, with his own answers on his sheet
        b_nums = [r["n"] for r in load_state(p, tree.pins).rows if r["part"] == "1B"]
        self.assertEqual(self._seal(tree, "1B", value={b_nums[0]: "?"}), 0)
        rep = report_text(p, "stepT5_seal_1B_ankur.txt")
        self.assertIn("RELEASED: stage 2 for ankur", rep)
        self.assertIn("Your next sheets are in the out\\ankur\\ folder.", rep)
        sheet = (p.outbox("ankur") / sheet2_name("ankur")).read_text(encoding="utf-8")
        self.assertIn(f"{H_YOURS}\n?\n", sheet)
        self.assertFalse((p.outbox("labmate") / sheet2_name("labmate")).exists())
        tree.fill("2", "ankur")
        dest = p.returned_dir / marks_name("ankur")
        dest.write_text(dest.read_text(encoding="utf-8").replace(
            f"{b_nums[0]} | match: w", f"{b_nums[0]} | match: d"), encoding="utf-8")
        self.assertEqual(tree.run(run_seal, "2", "ankur"), 0)
        self.assertEqual(tree.run(run_status), 0)
        status = report_text(p, "stepT5_status.txt")
        self.assertIn("ankur: waiting - the retest is released on or after", status)
        self.assertNotIn("T5c (scoring) comes next", status)              # the retest first
        self.assertIn("labmate    closed by amendment A1", status)
        self.assertIn("amendment A1", status)
        st = load_state(p, tree.pins)
        self.assertEqual((len(st.seals), len(st.releases)), (3, 2))
        self.assertEqual(tree.packet(), 2)                               # frozen
        _assert_a6(self, p, ("stepT5_amend_A1.txt", "stepT5_seal_1B_ankur.txt",
                             "stepT5_status.txt"), tree.items)
        # a tampered amendment record stops every command
        recs = p.seals.read_text(encoding="utf-8").replace('"closed": ["labmate"]',
                                                            '"closed": []')
        p.seals.write_text(recs, encoding="utf-8")
        self.assertEqual(tree.run(run_status), 2)
        self.assertIn("is not the one this script records", report_text(p, "stepT5_status.txt"))

    def test_refused_when_too_late(self):
        tree = _Tree(self)
        p = tree.paths
        self.assertEqual(tree.packet(), 0)
        self.assertEqual(self._seal(tree, "1A", "labmate"), 0)          # the labmate has sealed
        self.assertEqual(tree.run(run_amend, "A1"), 2)
        self.assertIn("sheets of a slot A1 closes are sealed",
                      report_text(p, "stepT5_amend_A1.txt"))
        tree2 = _Tree(self)
        p2 = tree2.paths
        self.assertEqual(tree2.packet(), 0)
        with open(p2.seals, "a", encoding="utf-8", newline="\n") as fh:  # a Phase 2 sheet exists
            fh.write(jsonl_line({"format": SEAL_FORMAT, "kind": "release", "stage": "2",
                                 "who": "ankur", "files": {}, "released_at": "x"}))
        self.assertEqual(tree2.run(run_amend, "A1"), 2)
        self.assertIn("a Phase 2 sheet already exists", report_text(p2, "stepT5_amend_A1.txt"))
        self.assertEqual(load_state(p2, tree2.pins).amendments, {})

    def test_amend_before_any_seal(self):
        tree = _Tree(self)
        p = tree.paths
        self.assertEqual(tree.packet(), 0)
        self.assertEqual(tree.run(run_amend, "A1"), 0)                  # nothing is due yet
        self.assertNotIn("RELEASED", report_text(p, "stepT5_amend_A1.txt"))
        self.assertIn("ankur: return and seal T5_1A_answers_ankur.txt",
                      report_text(p, "stepT5_amend_A1.txt"))
        self.assertEqual(self._seal(tree, "1A"), 0)                      # his part B follows
        self.assertIn("RELEASED: stage 1B for ankur", report_text(p, "stepT5_seal_1A_ankur.txt"))
        self.assertTrue((p.outbox("ankur") / questions_name("1B")).exists())

    def test_amendment_text(self):
        body = AMENDMENTS["A1"]
        self.assertEqual(body["annotators"], ["ankur"])
        self.assertEqual(body["closed"], ["labmate"])
        self.assertEqual((body["accuracy_required"], body["accuracy_target"]),
                         (CRITERIA["accuracy_required"], CRITERIA["accuracy_target"]))
        self.assertEqual((body["reliability_required"], body["reliability_target"],
                          body["reliability_needs_invalid_items"]),
                         (CRITERIA["kappa_required"], CRITERIA["kappa_target"],
                          CRITERIA["kappa_needs_invalid_items"]))
        rt = body["retest"]
        self.assertEqual((rt["items"], rt["from_invalid_at_most"], rt["min_days_after_phase2"],
                          rt["rank_seed"], rt["order_seed"]),
                         (RETEST_N, RETEST_MAX_N, RETEST_MIN_DAYS, RETEST_SEED,
                          RETEST_ORDER_SEED))
        self.assertEqual(amendment_sha(json.loads(json.dumps(body))), amendment_sha(body))


class TestRetest(unittest.TestCase):
    """A1.5: the retest. Due only 14 days after the Phase 2 seal; drawn by the
    registered rule; shown as in Phase 2 without the Phase 2 number, mark or
    stratum; checked, sealed and restored like every sheet; A6 holds."""

    def _through_phase2(self, tree: _Tree, invalid: Sequence[str]) -> State:
        """Packet, A1, parts A and B, then Phase 2 with the qids `invalid` marked n."""
        p = tree.paths
        self.assertEqual(tree.packet(), 0)
        self.assertEqual(tree.run(run_amend, "A1"), 0)
        for stage in PARTS:
            tree.fill(stage, "ankur")
            self.assertEqual(tree.run(run_seal, stage, "ankur"), 0)
        n_of = {r["qid"]: r["n"] for r in load_state(p, tree.pins).rows}
        tree.fill("2", "ankur", {n_of[q]: "match: w | valid: n | reason: W | note:"
                                 for q in invalid})
        self.assertEqual(tree.run(run_seal, "2", "ankur"), 0)
        return load_state(p, tree.pins)

    def test_time_gate_rule_sheet_and_seal(self):
        me = sys.modules[__name__]
        for pt in (mock.patch.object(me, "RETEST_N", 6), mock.patch.object(me, "RETEST_MAX_N", 2)):
            pt.start()
            self.addCleanup(pt.stop)
        tree = _Tree(self)
        p = tree.paths
        _set_clock(self, T0)
        s1 = sorted(r["qid"] for r in draw_sample(*TestFlow._inp(tree)) if r["s1"])
        invalid = s1[:3]                                     # three S1 items marked n
        self._through_phase2(tree, invalid)
        self.assertIn("released on or after 2026-11-07 10:52 (UTC+05:30)",
                      report_text(p, "stepT5_seal_2_ankur.txt"))
        # 13 days and 23 hours later: nothing is due
        _set_clock(self, T0 + timedelta(days=13, hours=23))
        self.assertEqual(tree.run(run_release), 0)
        rep = report_text(p, "stepT5_release.txt")
        self.assertIn("Nothing falls due now.", rep)
        self.assertIn("from 2026-11-07", rep)
        self.assertFalse((p.outbox("ankur") / retest_sheet_name("ankur")).exists())
        self.assertFalse(p.retest.exists())
        self.assertEqual(tree.run(run_check, STAGE_R, "ankur"), 2)
        # 14 days: released, by the registered rule
        _set_clock(self, T0 + timedelta(days=14))
        self.assertEqual(tree.run(run_status), 0)
        self.assertIn("ankur: stage R is due now - run --release",
                      report_text(p, "stepT5_status.txt"))
        self.assertEqual(tree.run(run_release), 0)
        rep = report_text(p, "stepT5_release.txt")
        self.assertIn("RELEASED: stage R for ankur", rep)
        self.assertIn("ankur: return and seal T5_R_marks_ankur.txt", rep)
        m = json.loads(p.retest.read_text(encoding="utf-8"))
        def ranked(qs, seed):
            return sorted(qs, key=lambda q: rank_key(seed, q))
        want_n = ranked(invalid, RETEST_SEED)[:2]
        want_y = ranked([q for q in s1 if q not in invalid], RETEST_SEED)[:4]
        self.assertEqual([x["qid"] for x in m["items"]], ranked(want_n + want_y,
                                                                RETEST_ORDER_SEED))
        self.assertEqual([x["r"] for x in m["items"]], [f"R{i:03d}" for i in range(1, 7)])
        self.assertEqual({x["qid"] for x in m["items"] if x["stratum"] == "N"}, set(want_n))
        self.assertEqual(m["strata"], {"N": {"population": 3, "drawn": 2},
                                       "Y": {"population": len(s1) - 3, "drawn": 4}})
        st = load_state(p, tree.pins)
        self.assertEqual(st.releases[(STAGE_R, "ankur")]["items"], 6)
        self.assertEqual(st.releases[(STAGE_R, "ankur")]["files"][RETEST_MAP],
                         file_sha(p.retest))
        # the sheet: each Phase 2 block, without the Phase 2 number, mark or stratum
        sheet = (p.outbox("ankur") / retest_sheet_name("ankur")).read_text(encoding="utf-8")
        by_qid = {it["qid"]: it for it in tree.items}
        answers = phase1_answers(p, st, "ankur")
        self.assertEqual(lock_retest(sheet, "ankur", m["items"], by_qid, answers), [])
        cut = sheet.replace(by_qid[m["items"][0]["qid"]]["question"], "Changed?", 1)
        self.assertTrue(lock_retest(cut, "ankur", m["items"], by_qid, answers))
        for x in m["items"]:
            self.assertIn(f"\n{x['r']}  ({label_of(x['domain'])})\n", sheet)
            self.assertNotIn(f"\n{x['n']}  (", sheet)
        for word in ("  part A", "  part B", "stratum", "reason: W", "match:"):
            self.assertNotIn(word, sheet)
        # marks: an incomplete sheet is refused; a complete one is sealed once
        tree.fill(STAGE_R, "ankur", {"R002": "valid: n | reason:  | note:"})
        self.assertEqual(tree.run(run_check, STAGE_R, "ankur"), 1)
        self.assertIn("R002: valid is n, so a reason is needed",
                      report_text(p, "stepT5_check_R_ankur.txt"))
        self.assertEqual(tree.run(run_seal, STAGE_R, "ankur"), 2)
        tree.fill(STAGE_R, "ankur", {"R002": "valid: n | reason: U | note:"})
        self.assertEqual(tree.run(run_check, STAGE_R, "ankur"), 0)
        self.assertEqual(tree.run(run_seal, STAGE_R, "ankur"), 0)
        tree.fill(STAGE_R, "ankur")
        self.assertEqual(tree.run(run_seal, STAGE_R, "ankur"), 2)        # a returned sheet is final
        self.assertEqual(tree.run(run_status), 0)
        status = report_text(p, "stepT5_status.txt")
        self.assertIn("ankur's Phase 2 sheet and retest are sealed: T5c (scoring) comes next",
                      status)
        st = load_state(p, tree.pins)
        self.assertEqual((len(st.seals), len(st.releases)), (4, 3))
        # missing files come back as they were released
        kept = {n: release_path(p, "ankur", n).read_bytes()
                for n in st.releases[(STAGE_R, "ankur")]["files"]}
        for n in kept:
            release_path(p, "ankur", n).unlink()
        self.assertEqual(tree.run(run_status), 0)
        for n, b in kept.items():
            self.assertEqual(release_path(p, "ankur", n).read_bytes(), b)
        # a changed map stops every command; deleting it and --status restores it
        p.retest.write_text(p.retest.read_text(encoding="utf-8").replace('"N"', '"Y"', 1),
                            encoding="utf-8")
        self.assertEqual(tree.run(run_status), 2)
        self.assertIn("t5_retest.json was changed after the retest was released",
                      report_text(p, "stepT5_status.txt"))
        self.assertEqual(tree.run(run_check, STAGE_R, "ankur"), 2)
        p.retest.unlink()
        self.assertEqual(tree.run(run_status), 0)
        self.assertEqual(p.retest.read_bytes(), kept[RETEST_MAP])
        _assert_a6(self, p, ("stepT5_release.txt", "stepT5_seal_2_ankur.txt",
                             "stepT5_check_R_ankur.txt", "stepT5_seal_R_ankur.txt",
                             "stepT5_status.txt"), tree.items)

    def test_draw_rule(self):
        rows = [{"qid": f"phy_{10000 + i}", "n": f"{i + 1:03d}", "domain": "physics",
                 "kind": "grounded", "part": "1A", "s1": i < 300} for i in range(310)]
        for invalid in (set(), {f"{i:03d}" for i in range(1, 301, 7)},
                        {f"{i:03d}" for i in range(1, 301, 2)}):
            marks = {r["n"]: {"valid": "n" if r["n"] in invalid else "y"} for r in rows}
            got, info = draw_retest(rows, marks)
            n_pop = sum(1 for r in rows if r["s1"] and r["n"] in invalid)
            k_n = min(n_pop, RETEST_MAX_N)
            self.assertEqual(len(got), RETEST_N)
            self.assertEqual(info, {"N": {"population": n_pop, "drawn": k_n},
                                    "Y": {"population": 300 - n_pop, "drawn": RETEST_N - k_n}})
            self.assertTrue(all(int(x["n"]) <= 300 for x in got))              # S1 only
            self.assertEqual(sum(1 for x in got if x["stratum"] == "N"), k_n)
            self.assertEqual([x["qid"] for x in got],
                             sorted((x["qid"] for x in got),
                                    key=lambda q: rank_key(RETEST_ORDER_SEED, q)))
            self.assertEqual(draw_retest(rows, marks)[0], got)                 # reproducible

    def test_retest_marks_rules(self):
        nums = ["R001", "R002", "R003", "R004"]
        good = ["R001 | valid: y | reason:  | note:",
                "R002 | valid: N | reason: m | note:",
                "R003 | valid: n | reason: O | note: the unit is wrong",
                "R004 | valid: y | reason:  | note: |pipes| are fine"]
        text = "\n".join(retest_marks_head("ankur", "e" * 64) + good)
        res = parse_retest(text.encode("utf-8"), "ankur", "e" * 64, nums)
        self.assertEqual(res.problems, [])
        self.assertEqual((res.values["R002"]["valid"], res.values["R002"]["reason"]), ("n", "M"))
        bad = ["R001 | valid:  | reason:  | note:",                       # no valid
               "R002 | valid: n | reason:  | note:",                      # n without a reason
               "R003 | valid: n | reason: O | note:",                     # O without a note
               "R004 | valid: y | reason: W | note:"]                     # a reason with y
        text = "\n".join(retest_marks_head("ankur", "e" * 64) + bad)
        probs = parse_retest(text.encode("utf-8"), "ankur", "e" * 64, nums).problems
        for n in nums:
            self.assertTrue(any(x.startswith(n) for x in probs), n)
        text = "\n".join(marks_head("ankur", "e" * 64) + good)              # the Phase 2 sheet
        self.assertTrue(parse_retest(text.encode("utf-8"), "ankur", "e" * 64, nums).problems)

    def test_phase2_text_unchanged(self):
        """The Phase 2 head is the one of 2026-10-10 (the v1 script), byte for byte."""
        want = {"labmate": "8e927f500b9014a01f2c4d99c2aa648e8782ebe5d24a7b615d2245621eb4f885",
                "ankur": "7afd2ff1568bd80ef1b78c008eafbf72500efa17650794dcb81013925a13dd2f"}
        for w, sha in want.items():
            self.assertEqual(sha256_bytes("\n".join(sheet2_head(w)).encode("utf-8")), sha, w)


class TestRealPacket(unittest.TestCase):
    """The real batch, in a temporary copy: the whole --packet path."""

    def test_real_packet(self):
        real = Paths()
        if not real.batch.exists() or not real.decisions.exists():
            self.skipTest("t4_batch1 or T4c's decisions are not here")
        tmp = Path(tempfile.mkdtemp())
        try:
            paths = Paths(techqa_dir=tmp / "techqa", out_dir=tmp / "out")
            manifest = real.batch.with_suffix(".sha256")
            for src, dst in ((real.batch, paths.batch),
                             (manifest, paths.batch.with_suffix(".sha256")),
                             (real.decisions, paths.decisions)):
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dst)
            with mock.patch.dict(techqa.SPLITS, {SPLIT: str(paths.batch)}):
                inp = read_inputs(paths, PINS)
                self.assertEqual(inp.fails, [])
                pk = build_packet(inp)
                self.assertEqual(pk.fails, {"L2": [], "L3": [], "L4": []})
                self.assertEqual(sum(1 for r in pk.rows if r["s1"]), 350)
                self.assertEqual(len(pk.rows), 353)
                self.assertEqual(sorted(r["qid"] for r in pk.rows if not r["s1"]),
                                 ["chem_10029", "cs_10021", "eng_10030"])
                self.assertEqual(part_span(pk.rows, "1A")[2], 203)
                if PACKET_PINS is not None:
                    self.assertEqual(packet_pins_of(pk), PACKET_PINS)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def run_tests() -> int:
    suite = unittest.TestSuite()
    for case in (TestSample, TestBlind, TestSheets, TestFlow, TestAmendment, TestRetest,
                 TestRealPacket):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    n, f, e = result.testsRun, len(result.failures), len(result.errors)
    s = len(result.skipped)
    print(f"\n  {n} tests, {f} failures, {e} errors, {s} skipped")
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase T, steps T5a-T5b - the blind human check")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--packet", action="store_true", help="T5a: the sample and the first sheets")
    mode.add_argument("--status", action="store_true", help="who has what, and what comes next")
    mode.add_argument("--check-return", choices=ALL_STAGES, metavar="STAGE",
                      help="check a returned sheet (1A, 1B, 2 or R)")
    mode.add_argument("--seal", choices=ALL_STAGES, metavar="STAGE",
                      help="seal a returned sheet (1A, 1B, 2 or R) and release what is due")
    mode.add_argument("--amend", choices=sorted(AMENDMENTS), metavar="ID",
                      help="record an amendment once (A1: Ankur's labels only, with a retest)")
    mode.add_argument("--release", action="store_true",
                      help="release what is due now (under A1, the retest 14 days after Phase 2)")
    ap.add_argument("--who", choices=WHO, help="whose sheet: labmate or ankur")
    args = ap.parse_args()
    if (args.check_return or args.seal) and not args.who:
        ap.error("--check-return and --seal need --who labmate or --who ankur")
    if args.test:
        return run_tests()
    if args.packet:
        return run_packet()
    if args.status:
        return run_status()
    if args.amend:
        return run_amend(args.amend)
    if args.release:
        return run_release()
    if args.check_return:
        return run_check(args.check_return, args.who)
    return run_seal(args.seal, args.who)


if __name__ == "__main__":
    sys.exit(main())