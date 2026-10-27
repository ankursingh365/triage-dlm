#!/usr/bin/env python3
"""
Step 23d, part 1 - the labmate's packet, and the label sets it is compared with
===============================================================================

    python scripts/step23d_packet.py --test                       laptop, no data
    modal run modal_app.py::run_cpu --script step23d_packet.py    Modal, seconds
    python scripts/step23d_packet.py --verify-packet outputs/step23d_packet
    python scripts/step23d_packet.py --check-return A.txt B.txt   when the labmate
                                                                  hands back

CPU only, free. Reads six frozen files and one certified script; writes a
packet of six text files and one JSON. No model, no trajectory, no detector
score.

Why this step exists
--------------------
Both earlier kappa rounds had Claude as the second annotator: LLM-assisted,
and the author of the classifier being validated.
claude/failure-mode-calibration.md says so itself - those labels "are not
independent evidence". Decision R4 (2026-09-30): one labmate labels the same
60 + 60 items blind, and kappa(Ankur, labmate) becomes the agreement the paper
reports. The protocol, the statistics and the decision rules were fixed in
claude/step23d-preregistration.md before this packet existed.

Step 23d has three parts:
    23d-1  this script - the packet, and the reference label sets sealed
    23d-2  the two owed audits (LLaDA gate 2 reweighted; Dream LOO precision),
           run while the labmate labels
    23d-3  kappa, after both answer sheets are back and sealed by sha256

What the labmate sees, and what never
-------------------------------------
Sees: the two worksheets Ankur labelled, byte for byte (each copy's sha256
must equal the frozen original's), a one-page briefing, and two empty answer
sheets. The briefing explains how to read a trace and repeats the generic part
of the reference card Ankur labelled the LLaDA sheet with (the order in which
to decide; "do not use the numbers"). It carries no worksheet item: the card's
eight worked examples WERE worksheet items, with Claude's labels, so the
briefing uses invented examples instead.

Never: an answer key, a CSV, a report, the reference card, or anyone's labels.

The reference label sets
------------------------
23d-3 compares the labmate with label sets that already exist. They are
written to step23d_reference_labels.json NOW, before the labmate's letters
exist, so the comparison set cannot move afterwards.

  Dream  Ankur and Claude, both blind first passes, from step 18c's sealed
         constants; the consensus from step18c_consensus.csv.
  LLaDA  only the consensus was stored (HAND, steps 10d / 18e / 18f). Ankur's
         and Claude's own labels are RECONSTRUCTED below, and LOCK 3 accepts
         the reconstruction only if it reproduces what was recorded about the
         round on 2026-09-23: kappa 0.882 at 55 / 60 and both annotators'
         label counts.

THE LOCKS - nothing but this report is written unless all four pass
  LOCK 1  every input matches the step-23c freeze, and step18c_kappa.py is the
          certified script (its sha256 is in the freeze manifest)
  LOCK 2  each worksheet matches its answer key: items 1-60 in order, one
          label slot each, the same dataset (LLaDA: the same question text);
          and it is the sheet that was LABELLED - 16 items contain the words
          that notes written at labelling time quote from them (ANCHORS)
  LOCK 3  the reference sets - Dream: 18c's two annotators and its consensus
          rule reproduce step18c_consensus.csv and kappa 0.797 at 51 / 60;
          LLaDA: HAND equals the consensus in step18f_hand_eval.csv, and the
          two reconstructions reproduce 0.882, 55 / 60 and the label counts
  LOCK 4  the packet: the sheet copies equal the frozen originals; the empty
          answer sheets parse as 60 empty slots; every file is read back
          against its hash; written once - a rerun must reproduce every byte

OUTPUTS
  outputs/step23d_packet/                        six files (five for the labmate)
  outputs/tables/step23d_reference_labels.json   the sealed reference sets
  outputs/step23d_packet_report.txt              this report
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
try:
    from src import config
    from src import freeze
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is src/freeze.py (step 23c) saved next to src/config.py?")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Pre-registered constants (claude/step23d-preregistration.md). Recorded in
#  the reference JSON so that 23d-3 reads them from there, not from memory.
# ---------------------------------------------------------------------------
STEP = "23d-1"
PREREG = "claude/step23d-preregistration.md"
KAPPA_GATE = 0.61               # required, per arm - as steps 10 and 18c
KAPPA_TARGET = 0.80             # target, per arm
BOOT_DRAWS = 10_000             # percentile bootstrap over items, 23d-3
BOOT_SEED = 20260909            # config.SEED
N_ITEMS = 60
LABELS = ("L", "I", "C", "X")

# ---------------------------------------------------------------------------
#  Inputs, relative to the repo root (outputs/ is the triage-outputs Volume)
# ---------------------------------------------------------------------------
IN_LLADA_SHEET = "outputs/step10c_labelling_worksheet.txt"
IN_LLADA_KEY = "outputs/tables/step10c_answer_key.csv"
IN_DREAM_SHEET = "outputs/step18_dream_worksheet.txt"
IN_DREAM_KEY = "outputs/tables/step18_dream_answer_key.csv"
IN_DREAM_CONSENSUS = "outputs/tables/step18c_consensus.csv"
IN_HAND_EVAL = "outputs/tables/step18f_hand_eval.csv"
FROZEN_INPUTS = (IN_LLADA_SHEET, IN_LLADA_KEY, IN_DREAM_SHEET, IN_DREAM_KEY,
                 IN_DREAM_CONSENSUS, IN_HAND_EVAL)
SCRIPT_18C = "scripts/step18c_kappa.py"     # certified; imported, never run

OUT_PACKET = "outputs/step23d_packet"
OUT_REF_JSON = "outputs/tables/step23d_reference_labels.json"
OUT_REPORT = "outputs/step23d_packet_report.txt"

# ---------------------------------------------------------------------------
#  LLaDA: the 60 items of the step-10c sheet (round of 2026-09-22 / 23)
# ---------------------------------------------------------------------------
# The consensus, "HAND" in steps 10d, 18e and 18f. "." is #11, dropped: the
# sheet cuts its answer off, so neither annotator could read it. LOCK 3 checks
# this line against step18f_hand_eval.csv.
LLADA_CONSENSUS = ("L C C X C X C I X C . X X X C C I L C C I L L I L C C C C C "
                   "L C L X X X X X X C C C I X X L C C C L L L X I X X X X L C").split()

# Ankur's own labels. The round kept Ankur's call on every disagreement except
# #36 (Ankur L; consensus X, because the model's answer is correct) and dropped
# #11 (claude/failure-mode-calibration.md, "Consensus resolution"). Ankur's #11
# then follows from the counts recorded that day, L 13 / I 6 / C 22 / X 19.
ANKUR_LLADA_EDITS = {36: "L", 11: "X"}

# Claude's blind first pass: step10c_labels_claude.txt, 2026-09-22 19:01,
# written before Ankur labelled (sha256 58c11bd9cc36...). After the first
# comparison (kappa 0.790) Claude moved #14 from L to X; the recorded final
# counts (L 11, X 20) show it. The first pass is the independent one.
CLAUDE_LLADA_FIRST = ("L C C X C X C I X C C X X L C C I L C C I L L I L C C X C C "
                      "L C L X X X X X X C C C I X X C C I C L L L X I X X X X L C").split()
CLAUDE_LLADA_EDITS_AFTER = {14: "X"}

# What was recorded about the round; LOCK 3 holds both reconstructions to it.
LLADA_ROUND_KAPPA = 0.882       # Ankur final vs Claude final, all 60 items
LLADA_ROUND_AGREED = 55
LLADA_COUNTS = {"ankur_final": {"L": 13, "I": 6, "C": 22, "X": 19},
                "claude_first": {"L": 12, "I": 7, "C": 22, "X": 19},
                "claude_final": {"L": 11, "I": 7, "C": 22, "X": 20}}

LLADA_EXCLUDED = (11,)          # never scored, for any pair of annotators
# Items where Ankur's label is not independent of Claude's (the "clean"
# sensitivity in 23d-3 drops all eleven):
LLADA_ANKUR_REVISED = (10, 16, 33)      # revised once the comparison was visible
LLADA_CARD_EXAMPLES = (9, 12, 20, 22, 24, 36, 38, 48)
#   ^ shown with Claude's label as worked examples on the reference card Ankur
#     labelled with (labelling_guide_hinglish.txt, 2026-09-22 19:46)

# ---------------------------------------------------------------------------
#  Dream: the 60 items of the step-18 sheet (round of 2026-09-25)
# ---------------------------------------------------------------------------
DREAM_ROUND_KAPPA = 0.797       # step 18c, Ankur vs Claude, both blind
DREAM_ROUND_AGREED = 51
DREAM_EXCLUDED: Tuple[int, ...] = ()
# Marked borderline in Claude's sealed file before any comparison (18c).
DREAM_FLAGGED_BY_CLAUDE = (12, 27, 28, 33, 39, 43, 47, 48, 51, 56, 57)

# ---------------------------------------------------------------------------
#  Content anchors: words that notes written AT LABELLING TIME quote from these
#  worksheet items. LLaDA: Claude's first-pass notes and Ankur's reference card
#  (2026-09-22); Dream: the reasons recorded with step 18c's adjudication
#  (2026-09-25). If the worksheet on the Volume were a different draw from the
#  one labelled, the labels would sit on the wrong items - LOCK 2 checks that
#  every anchor is inside its item (case-insensitive).
# ---------------------------------------------------------------------------
ANCHORS = {
    "llada": {9: "Egeberg", 12: "Sassy", 17: "mandrill", 20: "Burgess",
              22: "envelope", 24: "Sweeney Todd", 28: "Saddam", 36: "Leonberger",
              37: "Whole Foods", 38: "Billie Jean King", 48: "Abbott"},
    "dream": {27: "Microsoft", 33: "Makoto", 34: "British", 50: "Patriots",
              57: "2nd"},
}

# ---------------------------------------------------------------------------
#  The packet
# ---------------------------------------------------------------------------
PACKET = {
    "A": dict(arm="llada", source=IN_LLADA_SHEET, sheet="step23d_sheet_A_llada.txt",
              answers="step23d_answers_A_llada.txt", sheet_id="23d-A-llada"),
    "B": dict(arm="dream", source=IN_DREAM_SHEET, sheet="step23d_sheet_B_dream.txt",
              answers="step23d_answers_B_dream.txt", sheet_id="23d-B-dream"),
}
BRIEFING_NAME = "step23d_briefing.txt"
INDEX_NAME = "step23d_packet_index.txt"
FOR_LABMATE = (BRIEFING_NAME, PACKET["A"]["sheet"], PACKET["B"]["sheet"],
               PACKET["A"]["answers"], PACKET["B"]["answers"])

# ASCII only: the labmate may open it in any editor, and Windows consoles do
# not all print UTF-8.
BRIEFING = """\
TRIAGE - step 23d: briefing for the second human annotator
==========================================================

Thank you for doing this. Please read this page once before you start,
and keep it open while you label.

WHAT YOU WILL LABEL
-------------------
Two worksheets with 60 items each:

    sheet A   step23d_sheet_A_llada.txt   answers by one model (LLaDA)
    sheet B   step23d_sheet_B_dream.txt   answers by another (Dream)

Every item is a question the model answered WRONGLY according to an
automatic string check, which is sometimes mistaken. For each item you
choose ONE label: L, I, C or X. The four labels are defined at the top of
each worksheet. Use each sheet's own definitions. This page adds only how
to read a trace and the order in which to decide.

Your labels will be compared with another annotator's, to measure how well
the written definitions work. There is no score for you and no answer you
are expected to find. Label what you see.

HOW TO READ A TRACE
-------------------
These models do not write left to right. They start from 64 blank
positions and fill them in over 64 rounds (r00 ... r63). At every round
the model predicts the whole answer and fixes a few more positions for
good. A trace line shows the model's prediction at that round: what it
would have answered if it had to stop there. Rounds in which the
prediction did not change are merged, so

    r13-r40 | The capital of Australia is Sydney.

means the same prediction from round 13 to round 40. Long lines are cut
at a fixed width. The model's final answer is printed above the trace.

"<-- GOLD" marks a round where a simple text search found a reference
answer in the prediction. It is a reading aid. Check by eye.

Sheet A prints four numbers for every item (stable_all, stable_top3,
cands_top3, ans_len). Do not use them. Label from the trace.

THE ORDER TO DECIDE IN (both sheets)
------------------------------------
1. Is it a real answer at all? If the model only restates the question,
   copies a word from the question as its answer, runs out of space, or
   is actually right and the automatic check was wrong:          -> X
2. Did the right answer, or a clear part of it, appear in the trace
   and then disappear?                                           -> I
3. Otherwise: one wrong answer, held from early on               -> L
              several different answers tried                    -> C

Invented examples - none of them is on the worksheets:

    L   gold: Canberra
          r00-r02 | The capital of Australia is
          r03-r63 | The capital of Australia is Sydney.
    I   gold: Canberra
          r05-r20 | The capital of Australia is Canberra.
          r21-r63 | The capital of Australia is Sydney.
    C   gold: Canberra
          r04-r10 | The capital is Perth.
          r11-r25 | The capital is Darwin.
          r26-r63 | The capital is Melbourne.
    X   Q: What is the capital of Australia?
          r00-r63 | What is the capital of Australia?

RULES
-----
1. Work alone. Until you have handed back BOTH answer sheets, do not
   discuss any item or any label with anyone - Ankur included. If
   something is unclear, decide yourself and write the doubt in the note.
2. Use no AI assistant, no search engine and no other file.
3. Sheet A first, then sheet B. One sitting per sheet if you can (about
   30-60 minutes each); short breaks are fine.
4. Every item gets exactly one letter. If you cannot decide, choose the
   most likely letter and write why in the note.
5. A sheet you have handed back is final.

HOW TO ANSWER
-------------
Ignore the "send back" instructions printed inside the worksheets. Write
your letters into the two answer sheets instead:

    step23d_answers_A_llada.txt   for sheet A
    step23d_answers_B_dream.txt   for sheet B

Open them in a plain text editor (Notepad is fine). Put one letter inside
each [ ], for example

    07 [C]  note: three different names, none of them held

Do not rename the files and do not change any other line. Hand both files
back to Ankur.
"""

_lines: List[str] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    _lines.append(text)


def rule(char: str = "=") -> None:
    say(char * 78)


# ---------------------------------------------------------------------------
#  Paths. One object, so --test can point every path at a synthetic repo.
# ---------------------------------------------------------------------------
@dataclass
class Ctx:
    root: Path
    manifest: Optional[Path] = None             # None: freeze.MANIFEST_PATH

    def p(self, rel: str) -> Path:
        return self.root / rel

    @property
    def packet(self) -> Path:
        return self.p(OUT_PACKET)

    @property
    def ref_json(self) -> Path:
        return self.p(OUT_REF_JSON)

    @property
    def report(self) -> Path:
        return self.p(OUT_REPORT)


def finish(ctx: Ctx, code: int) -> int:
    ctx.report.parent.mkdir(parents=True, exist_ok=True)
    ctx.report.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {ctx.report}")
    return code


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def joined(labels: Sequence[str]) -> str:
    return " ".join(labels)


def counts(labels: Sequence[str]) -> Dict[str, int]:
    c = Counter(labels)
    return {l: c[l] for l in LABELS}


# ---------------------------------------------------------------------------
#  Reading the two worksheets. Formats as written by step10c_confound_check.py
#  and step18_dream_worksheet.py; read-only, never re-rendered.
# ---------------------------------------------------------------------------
_L_ITEM = re.compile(r"^--- (\d+) / (\d+) -+\s*$")
_L_DS = re.compile(r"^  dataset : (\S+)\s*$")
_L_Q = re.compile(r"^  Q       : (.*)$")
_L_SLOT = re.compile(r"^  YOUR LABEL  \[ \]")
_D_ITEM = re.compile(r"^  #(\d+)\s+\[([^\]]+)\]\s*$")
_D_SLOT = re.compile(r"^  label\?  ____\s*$")


def parse_llada_sheet(text: str) -> List[dict]:
    """Items of the step-10c worksheet: number, total, dataset, Q, label slots,
    and the item's whole text (for the content anchors)."""
    items: List[dict] = []
    cur: Optional[dict] = None
    for line in text.splitlines():
        m = _L_ITEM.match(line)
        if m:
            cur = dict(n=int(m.group(1)), total=int(m.group(2)), dataset=None,
                       q=None, slots=0, body=[])
            items.append(cur)
            continue
        if cur is None:
            continue
        cur["body"].append(line)
        if cur["dataset"] is None and _L_DS.match(line):
            cur["dataset"] = _L_DS.match(line).group(1)
        elif cur["q"] is None and _L_Q.match(line):
            cur["q"] = _L_Q.match(line).group(1)
        elif _L_SLOT.match(line):
            cur["slots"] += 1
    return items


def parse_dream_sheet(text: str) -> List[dict]:
    """Items of the step-18 worksheet: number, dataset, label slots, text."""
    items: List[dict] = []
    cur: Optional[dict] = None
    for line in text.splitlines():
        m = _D_ITEM.match(line)
        if m:
            cur = dict(n=int(m.group(1)), total=N_ITEMS, dataset=m.group(2),
                       q=None, slots=0, body=[])
            items.append(cur)
            continue
        if cur is None:
            continue
        cur["body"].append(line)
        if _D_SLOT.match(line):
            cur["slots"] += 1
    return items


def _norm(text: str) -> str:
    return " ".join(str(text).split())


def read_key(path: Path) -> Dict[int, dict]:
    """n -> row of an answer key. A malformed n is itself a LOCK 2 problem."""
    out: Dict[int, dict] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            out[int(row["n"])] = row
    return out


def check_sheet(arm: str, items: List[dict], key: Dict[int, dict]) -> List[str]:
    """LOCK 2 for one arm: the worksheet and its answer key describe one sample."""
    problems: List[str] = []
    numbers = [it["n"] for it in items]
    if numbers != list(range(1, N_ITEMS + 1)):
        problems.append(f"{arm}: worksheet items are {numbers[:3]}...{numbers[-3:]} "
                        f"({len(numbers)} items), not 1..{N_ITEMS} in order")
    if sorted(key) != list(range(1, N_ITEMS + 1)):
        problems.append(f"{arm}: answer key holds {len(key)} items, not 1..{N_ITEMS}")
    for it in items:
        n = it["n"]
        if it["total"] != N_ITEMS:
            problems.append(f"{arm} #{n}: header says '/ {it['total']}'")
        if it["slots"] != 1:
            problems.append(f"{arm} #{n}: {it['slots']} label slots, not 1")
        row = key.get(n)
        if row is None:
            continue
        if it["dataset"] != row.get("dataset"):
            problems.append(f"{arm} #{n}: sheet dataset {it['dataset']!r}, "
                            f"key {row.get('dataset')!r}")
        if arm == "llada":
            # The sheet prints question[:70], the key stores question[:80].
            sheet_q, key_q = _norm(it["q"] or ""), _norm(row.get("question", ""))
            if not sheet_q or not key_q.startswith(sheet_q):
                problems.append(f"llada #{n}: question {ascii(sheet_q[:40])} is not "
                                f"the key's {ascii(key_q[:40])}")
    by_n = {it["n"]: it for it in items}
    for n, word in ANCHORS[arm].items():
        body = "\n".join(by_n[n]["body"]).lower() if n in by_n else ""
        if word.lower() not in body:
            problems.append(f"{arm} #{n}: the labelling-time notes quote {word!r} from "
                            f"this item; it is not on the sheet")
    return problems


# ---------------------------------------------------------------------------
#  Answer sheets: written here, parsed here and by 23d-3
# ---------------------------------------------------------------------------
_SLOT = re.compile(r"^\s*(\d{1,3})\s*\[([^\]]*)\]\s*(?:note\s*:)?\s*(.*?)\s*$",
                   re.IGNORECASE)
_SHEET_ID = re.compile(r"^\s*sheet-id\s*:\s*(\S+)\s*$", re.IGNORECASE)


def answer_template(code: str) -> str:
    p = PACKET[code]
    lines = [f"TRIAGE step 23d - ANSWER SHEET {code}",
             f"sheet-id: {p['sheet_id']}",
             f"worksheet: {p['sheet']} ({N_ITEMS} items)",
             "",
             "Your initials: ____    Date: ____________",
             "Minutes spent (only to plan the next round): ____",
             "",
             "One letter inside each [ ]: L, I, C or X. The note is optional.",
             ""]
    lines += [f"{n:02d} [ ]  note:" for n in range(1, N_ITEMS + 1)]
    return "\n".join(lines) + "\n"


def parse_answers(text: str, n_items: int = N_ITEMS):
    """(sheet_id, {n: letter}, {n: note}, [problems]) for one answer sheet.

    Strict on purpose. A letter outside its brackets, two letters, an item
    written twice or missing are all reported rather than guessed at: the
    sheet goes back to the labmate before it is sealed, never after.
    """
    sheet_ids, labels, notes, problems, seen = [], {}, {}, [], set()
    for line in text.lstrip("\ufeff").splitlines():
        m = _SHEET_ID.match(line)
        if m:
            sheet_ids.append(m.group(1))
            continue
        m = _SLOT.match(line)
        if not m:
            continue
        n, body, note = int(m.group(1)), m.group(2).strip().upper(), m.group(3)
        if not 1 <= n <= n_items:
            problems.append(f"a line for item {n}, which does not exist")
            continue
        if n in seen:
            problems.append(f"item {n:02d} appears twice")
            continue
        seen.add(n)
        notes[n] = note
        if not body:
            problems.append(f"item {n:02d} is empty")
        elif len(body) != 1 or body not in LABELS:
            problems.append(f"item {n:02d}: {ascii(body)} is not one of L I C X")
        else:
            labels[n] = body
    missing = [n for n in range(1, n_items + 1) if n not in seen]
    if missing:
        problems.append(f"{len(missing)} item line(s) missing: "
                        + ", ".join(f"{n:02d}" for n in missing[:12])
                        + (" ..." if len(missing) > 12 else ""))
    if len(set(sheet_ids)) != 1:
        problems.append("no 'sheet-id:' line" if not sheet_ids
                        else f"conflicting sheet-id lines {sheet_ids}")
    return (sheet_ids[0] if len(set(sheet_ids)) == 1 else None), labels, notes, problems


# ---------------------------------------------------------------------------
#  The certified step-18c script, imported (never run)
# ---------------------------------------------------------------------------
_IMPORTED: Dict[str, object] = {}


def load_script(path: Path, sha: str):
    """Import a certified step script as a module, once per file version.

    sys.path is restored afterwards: the script inserts its own repo root.
    """
    if sha in _IMPORTED:
        return _IMPORTED[sha]
    name = f"_step23d_import_{sha[:16]}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    _IMPORTED[sha] = module
    return module


def kappa_and_agreed(k18, a: Sequence[str], b: Sequence[str]) -> Tuple[float, int]:
    k, _po, _pe = k18.kappa_from(list(a), list(b))
    return k, sum(1 for x, y in zip(a, b) if x == y)


# ---------------------------------------------------------------------------
#  The reconstructions (pure; LOCK 3 holds them to the record)
# ---------------------------------------------------------------------------
def ankur_llada() -> List[str]:
    out = list(LLADA_CONSENSUS)
    for n, lab in ANKUR_LLADA_EDITS.items():
        out[n - 1] = lab
    return out


def claude_llada_final() -> List[str]:
    out = list(CLAUDE_LLADA_FIRST)
    for n, lab in CLAUDE_LLADA_EDITS_AFTER.items():
        out[n - 1] = lab
    return out


# ---------------------------------------------------------------------------
#  Writing: everything staged in memory, conflicts checked, then written
# ---------------------------------------------------------------------------
def write_once(files: Dict[Path, bytes]) -> Tuple[List[str], Dict[Path, str]]:
    """Write each file unless an identical one exists; never replace a different one.

    Returns (problems, status). With any problem nothing is written: the
    packet is handed over once, and a rerun must reproduce it byte for byte.
    """
    status: Dict[Path, str] = {}
    problems: List[str] = []
    for path, data in files.items():
        if path.exists():
            if path.read_bytes() == data:
                status[path] = "unchanged"
            else:
                problems.append(f"{path.name} already exists with DIFFERENT content")
        else:
            status[path] = "written"
    if problems:
        return problems, {}
    for path, data in files.items():
        if status[path] == "written":
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
    for path, data in files.items():            # read back
        if sha256_bytes(path.read_bytes()) != sha256_bytes(data):
            problems.append(f"{path.name} reads back with a different sha256")
    return problems, status


def packet_index(entries: List[Tuple[str, bytes, str]]) -> bytes:
    lines = ["TRIAGE step 23d - packet index (scripts/step23d_packet.py)",
             f"pre-registration: {PREREG}",
             "the labmate receives the first five files; this index stays with Ankur",
             "",
             f"{'file':<32} {'bytes':>9}  sha256"]
    for name, data, note in entries:
        lines.append(f"{name:<32} {len(data):>9,}  {sha256_bytes(data)}"
                     + (f"  {note}" if note else ""))
    return ("\n".join(lines) + "\n").encode("utf-8")


_INDEX_ROW = re.compile(r"^(step23d_\S+)\s+([\d,]+)\s+([0-9a-f]{64})\b")


# ===========================================================================
#  BUILD
# ===========================================================================
def build(ctx: Ctx) -> int:
    rule()
    say(f"  TRIAGE - Step {STEP}: the labmate's packet and the reference label sets")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    rule()
    say("")
    say(f"  Pre-registration: {PREREG}")
    say(f"  Gate (23d-3): kappa(Ankur, labmate) >= {KAPPA_GATE:.2f} required, "
        f">= {KAPPA_TARGET:.2f} target, per arm")
    say("")

    # --- LOCK 1 ---------------------------------------------------------------
    rule("-")
    say("  LOCK 1 - the inputs are the frozen ones")
    rule("-")
    try:
        freeze.assert_frozen([ctx.p(r) for r in FROZEN_INPUTS],
                             manifest_path=ctx.manifest, root=ctx.root)
        problems: List[str] = []
    except SystemExit as stop:
        problems = [str(stop).strip()]
    manifest = None
    if not problems:
        manifest = freeze.load_manifest(ctx.manifest)
        want = manifest.get("code", {}).get("scripts", {}).get(SCRIPT_18C)
        path18 = ctx.p(SCRIPT_18C)
        got = freeze.sha256_file(path18)[0] if path18.is_file() else None
        if want is None:
            problems.append(f"{SCRIPT_18C} is not in the freeze manifest")
        elif got != want:
            problems.append(f"{SCRIPT_18C} differs from the certified script "
                            f"({(got or 'missing')[:12]} vs {want[:12]})")
    for rel_path in FROZEN_INPUTS:
        say(f"    {rel_path}")
    say(f"    {SCRIPT_18C}  (certified script, by sha256)")
    if problems:
        for line in "\n".join(problems).splitlines():
            say(f"    {line}")
        say("    FAIL")
        say("")
        say("  LOCK 1 FAILED. Nothing written.")
        return finish(ctx, 1)
    say("    PASS")
    say("")
    k18 = load_script(ctx.p(SCRIPT_18C), freeze.sha256_file(ctx.p(SCRIPT_18C))[0])

    # --- LOCK 2 ---------------------------------------------------------------
    rule("-")
    say("  LOCK 2 - each worksheet matches its answer key")
    rule("-")
    texts = {code: ctx.p(PACKET[code]["source"]).read_text(encoding="utf-8")
             for code in PACKET}
    keys = {"llada": read_key(ctx.p(IN_LLADA_KEY)),
            "dream": read_key(ctx.p(IN_DREAM_KEY))}
    items = {"llada": parse_llada_sheet(texts["A"]),
             "dream": parse_dream_sheet(texts["B"])}
    problems = []
    for arm in ("llada", "dream"):
        found = check_sheet(arm, items[arm], keys[arm])
        problems += found
        missed = sum(1 for f in found if "labelling-time notes" in f)
        say(f"    {arm:<6} {len(items[arm])} items on the sheet, {len(keys[arm])} in the "
            f"key; content anchors {len(ANCHORS[arm]) - missed} / {len(ANCHORS[arm])}: "
            f"{'consistent' if not found else f'{len(found)} problem(s)'}")
    for line in problems[:20]:
        say(f"      {line}")
    if problems:
        say("    FAIL")
        say("")
        say("  LOCK 2 FAILED. The sheet the labmate would label is not the sample")
        say("  the reference labels belong to. Nothing written.")
        return finish(ctx, 1)
    say("    PASS")
    say("")

    # --- LOCK 3 ---------------------------------------------------------------
    rule("-")
    say("  LOCK 3 - the reference label sets")
    rule("-")
    problems = []
    # Dream: 18c's sealed constants and consensus rule
    d_ankur = k18.parse(k18.ANKUR_LABELS, "ANKUR_LABELS")
    d_claude = k18.parse(k18.CLAUDE_LABELS, "CLAUDE_LABELS")
    adjudicated = dict(k18.ADJUDICATED)
    if len(d_ankur) != N_ITEMS or len(d_claude) != N_ITEMS:
        problems.append("step 18c's label constants do not parse to 60 letters")
        d_consensus: List[str] = []
    else:
        split = {n for n in range(1, N_ITEMS + 1) if d_ankur[n - 1] != d_claude[n - 1]}
        if set(adjudicated) != split:
            problems.append(f"18c ADJUDICATED covers {sorted(adjudicated)}, the "
                            f"disagreements are {sorted(split)}")
        d_consensus = [a if a == c else adjudicated.get(n, "")
                       for n, (a, c) in enumerate(zip(d_ankur, d_claude), 1)]
        with open(ctx.p(IN_DREAM_CONSENSUS), encoding="utf-8", newline="") as fh:
            cons_rows = {int(r["n"]): r for r in csv.DictReader(fh)}
        if sorted(cons_rows) != list(range(1, N_ITEMS + 1)):
            problems.append("step18c_consensus.csv does not hold items 1-60")
        for n, r in sorted(cons_rows.items()):
            if not 1 <= n <= N_ITEMS:
                continue
            want = (d_ankur[n - 1], d_claude[n - 1], d_consensus[n - 1])
            got = (r.get("ankur"), r.get("claude"), r.get("consensus"))
            if got != want:
                problems.append(f"dream #{n}: consensus CSV {got}, 18c gives {want}")
            key = keys["dream"].get(n, {})
            if (r.get("qid"), r.get("dataset")) != (key.get("qid"), key.get("dataset")):
                problems.append(f"dream #{n}: consensus CSV and answer key name "
                                f"different questions")
        k, agreed = kappa_and_agreed(k18, d_ankur, d_claude)
        say(f"    Dream  Ankur vs Claude (18c constants): kappa {k:.3f}, "
            f"{agreed} / {N_ITEMS} agree   (recorded {DREAM_ROUND_KAPPA:.3f}, "
            f"{DREAM_ROUND_AGREED} / {N_ITEMS})")
        if round(k, 3) != DREAM_ROUND_KAPPA or agreed != DREAM_ROUND_AGREED:
            problems.append("Dream: the 18c constants do not reproduce kappa 0.797, 51/60")

    # LLaDA: the stored consensus, and the two reconstructions
    hand_rows: Dict[Tuple[str, int], dict] = {}
    with open(ctx.p(IN_HAND_EVAL), encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            hand_rows[(r["arm"], int(r["n"]))] = r
    l_ns = sorted(n for arm, n in hand_rows if arm == "llada")
    want_ns = [n for n in range(1, N_ITEMS + 1) if n not in LLADA_EXCLUDED]
    if l_ns != want_ns:
        problems.append(f"step18f_hand_eval.csv holds LLaDA items {len(l_ns)}, "
                        f"not the 59 scored ones")
    if [n for n, lab in enumerate(LLADA_CONSENSUS, 1) if lab == "."] != list(LLADA_EXCLUDED):
        problems.append("LLADA_CONSENSUS marks the wrong item(s) as dropped")
    for n in want_ns:
        r = hand_rows.get(("llada", n))
        if r is None:
            continue
        if r.get("consensus") != LLADA_CONSENSUS[n - 1]:
            problems.append(f"llada #{n}: hand eval says {r.get('consensus')!r}, "
                            f"HAND says {LLADA_CONSENSUS[n - 1]!r}")
        key = keys["llada"].get(n, {})
        if (r.get("dataset"), r.get("qid")) != (key.get("dataset"), key.get("qid")):
            problems.append(f"llada #{n}: hand eval and answer key name different questions")
    for n in range(1, N_ITEMS + 1):                       # Dream cross-check
        r = hand_rows.get(("dream", n))
        if r is not None and d_consensus and r.get("consensus") != d_consensus[n - 1]:
            problems.append(f"dream #{n}: hand eval consensus differs from 18c's")
    a_l, c_first, c_final = ankur_llada(), list(CLAUDE_LLADA_FIRST), claude_llada_final()
    for name, labs in (("ankur_final", a_l), ("claude_first", c_first),
                       ("claude_final", c_final)):
        got = counts(labs)
        ok = got == LLADA_COUNTS[name] and len(labs) == N_ITEMS
        say(f"    LLaDA  {name:<13} " + "  ".join(f"{l} {got[l]:2d}" for l in LABELS)
            + f"   {'= recorded' if ok else 'DIFFERS from the record'}")
        if not ok:
            problems.append(f"LLaDA {name}: counts {got}, recorded {LLADA_COUNTS[name]}")
    k, agreed = kappa_and_agreed(k18, a_l, c_final)
    say(f"    LLaDA  Ankur final vs Claude final: kappa {k:.3f}, {agreed} / {N_ITEMS} "
        f"agree   (recorded {LLADA_ROUND_KAPPA:.3f}, {LLADA_ROUND_AGREED} / {N_ITEMS})")
    if round(k, 3) != LLADA_ROUND_KAPPA or agreed != LLADA_ROUND_AGREED:
        problems.append("LLaDA: the reconstruction does not reproduce kappa 0.882, 55/60")
    k1, agreed1 = kappa_and_agreed(k18, a_l, c_first)
    say(f"    LLaDA  Ankur final vs Claude's first pass: kappa {k1:.3f}, "
        f"{agreed1} / {N_ITEMS}   (information)")
    for line in problems[:20]:
        say(f"      {line}")
    if problems:
        say("    FAIL")
        say("")
        say("  LOCK 3 FAILED. Nothing written.")
        return finish(ctx, 1)
    say("    PASS")
    say("")

    # --- LOCK 4 ---------------------------------------------------------------
    rule("-")
    say("  LOCK 4 - the packet")
    rule("-")
    staged: Dict[str, Tuple[bytes, str]] = {BRIEFING_NAME: (BRIEFING.encode("utf-8"), "")}
    source_sha = {}
    problems = []
    for code in ("A", "B"):
        p = PACKET[code]
        data = ctx.p(p["source"]).read_bytes()
        source_sha[code] = sha256_bytes(data)
        frozen_sha = manifest["outputs"][p["source"]]["sha256"]
        if source_sha[code] != frozen_sha:              # LOCK 1 makes this impossible
            problems.append(f"{p['source']} changed while this step ran")
        staged[p["sheet"]] = (data, f"copy of {p['source']}")
    for code in ("A", "B"):
        text = answer_template(code)
        sid, labs, _notes, probs = parse_answers(text)
        if sid != PACKET[code]["sheet_id"] or labs or len(probs) != N_ITEMS:
            problems.append(f"the empty answer sheet {code} does not parse as "
                            f"{N_ITEMS} empty slots")
        staged[PACKET[code]["answers"]] = (text.encode("utf-8"), "")
    entries = [(name, staged[name][0], staged[name][1]) for name in FOR_LABMATE]
    index = packet_index(entries)
    files = {ctx.packet / name: data for name, (data, _n) in staged.items()}
    files[ctx.packet / INDEX_NAME] = index

    ref = dict(
        step=STEP, preregistration=PREREG, labels=list(LABELS),
        gate=dict(kappa_required=KAPPA_GATE, kappa_target=KAPPA_TARGET, per_arm=True,
                  decided_by="point estimate; the wider of the analytic and "
                             "bootstrap lower bounds is reported beside it"),
        bootstrap=dict(draws=BOOT_DRAWS, seed=BOOT_SEED, unit="item"),
        llada=dict(
            worksheet=IN_LLADA_SHEET, worksheet_sha256=source_sha["A"],
            answer_key=IN_LLADA_KEY, items=N_ITEMS, excluded=list(LLADA_EXCLUDED),
            ankur=joined(a_l),
            ankur_source="consensus HAND with #36 = L (Ankur's call; consensus X) and "
                         "#11 = X (from the recorded counts); reproduces kappa 0.882, "
                         "55/60 against Claude's final labels",
            claude_first_pass=joined(c_first),
            claude_source="step10c_labels_claude.txt, 2026-09-22 19:01 (blind); "
                          "later revised #14 L -> X",
            consensus=joined(LLADA_CONSENSUS),
            sensitivity=dict(ankur_revised_after_comparison=list(LLADA_ANKUR_REVISED),
                             reference_card_examples=list(LLADA_CARD_EXAMPLES))),
        dream=dict(
            worksheet=IN_DREAM_SHEET, worksheet_sha256=source_sha["B"],
            answer_key=IN_DREAM_KEY, items=N_ITEMS, excluded=list(DREAM_EXCLUDED),
            ankur=joined(d_ankur), claude=joined(d_claude),
            consensus=joined(d_consensus),
            source="step18c_kappa.py constants (both blind, 2026-09-25) and "
                   "step18c_consensus.csv",
            flagged_borderline_by_claude=list(DREAM_FLAGGED_BY_CLAUDE)),
        packet={name: sha256_bytes(data) for name, (data, _n) in staged.items()},
    )
    ref_bytes = (json.dumps(ref, indent=1, sort_keys=True) + "\n").encode("utf-8")
    files[ctx.ref_json] = ref_bytes

    if not problems:
        problems, status = write_once(files)
    else:
        status = {}
    for path in files:
        say(f"    {status.get(path, 'not written'):<10} {freeze.rel(path, ctx.root)}")
    for code in ("A", "B"):
        copy = ctx.packet / PACKET[code]["sheet"]
        if status and sha256_bytes(copy.read_bytes()) != source_sha[code]:
            problems.append(f"{copy.name} is not byte-identical to its source")
    for line in problems[:20]:
        say(f"      {line}")
    if problems:
        say("    FAIL")
        say("")
        say("  LOCK 4 FAILED. Nothing was replaced: a packet already written may be")
        say("  with the labmate, so it is never overwritten. Find what changed.")
        return finish(ctx, 1)
    say("    PASS")
    say("")

    # --- summary ----------------------------------------------------------------
    rule("-")
    say("  THE REFERENCE SETS 23d-3 WILL USE (sealed in step23d_reference_labels.json)")
    rule("-")
    say("    arm    set                  " + "    ".join(LABELS))
    rows = (("llada", "Ankur (final)", a_l), ("llada", "Claude (first pass)", c_first),
            ("llada", "consensus (59)", [x for x in LLADA_CONSENSUS if x != "."]),
            ("dream", "Ankur", d_ankur), ("dream", "Claude", d_claude),
            ("dream", "consensus", d_consensus))
    for arm, name, labs in rows:
        c = counts(labs)
        say(f"    {arm:<6} {name:<20} " + "  ".join(f"{c[l]:3d}" for l in LABELS))
    say("")
    say(f"    LLaDA scored on {N_ITEMS - len(LLADA_EXCLUDED)} items (#11 excluded). "
        f"Clean sensitivity: {N_ITEMS - len(LLADA_EXCLUDED) - len(LLADA_ANKUR_REVISED) - len(LLADA_CARD_EXAMPLES)}")
    say(f"    items, without #{', #'.join(map(str, LLADA_ANKUR_REVISED))} (Ankur revised after "
        "the comparison) and")
    say(f"    #{', #'.join(map(str, LLADA_CARD_EXAMPLES))} (worked examples on "
        "Ankur's reference card).")
    say(f"    Dream scored on all {N_ITEMS} items.")
    say("")
    rule()
    say("  STEP 23d-1 COMPLETE - the packet is ready.")
    say("")
    say("  Give the labmate exactly these five files from outputs/step23d_packet/:")
    for name in FOR_LABMATE:
        say(f"      {name}")
    say("  Nothing else: no key, no CSV, no report, no reference card, no labels.")
    say("  Do not discuss any item with the labmate until both answer sheets are")
    say("  back. When they are: scripts/step23d_packet.py --check-return A B")
    rule()
    return finish(ctx, 0)


# ===========================================================================
#  Laptop modes
# ===========================================================================
def check_return(paths: Sequence[str]) -> int:
    """Check answer sheets handed back, BEFORE they are sealed. Compares nothing."""
    print("=" * 78)
    print("  Step 23d - answer sheets handed back: complete and well formed?")
    print("=" * 78)
    ok, seen = True, set()
    for raw_path in paths:
        path = Path(raw_path)
        print("")
        if not path.is_file():
            print(f"  {path}: not found")
            ok = False
            continue
        data = path.read_bytes()
        sid, labels, _notes, problems = parse_answers(data.decode("utf-8-sig",
                                                                  errors="replace"))
        known = {PACKET[c]["sheet_id"]: c for c in PACKET}
        if sid is not None and sid not in known:
            problems.append(f"sheet-id {sid!r} is not one of {sorted(known)}")
        if sid in seen:
            problems.append(f"sheet {sid} given twice")
        seen.add(sid)
        c = counts(labels.values())
        print(f"  {path.name}")
        print(f"    sheet-id   {sid}")
        print(f"    labelled   {len(labels)} / {N_ITEMS}    "
              + "  ".join(f"{l} {c[l]}" for l in LABELS))
        print(f"    sha256     {sha256_bytes(data)}")
        if problems:
            ok = False
            print("    NOT READY - give the sheet back to the labmate to fix only these:")
            for prob in problems:
                print(f"      {prob}")
        else:
            print("    READY TO SEAL")
    print("")
    if ok and len(seen) == len(PACKET):
        print("  Both sheets are complete. Do not open them in an editor again.")
        print("  Send the two sha256 lines above and both files' contents.")
    elif ok:
        print("  Complete so far; the other sheet is still to come.")
    return 0 if ok else 1


def verify_packet(folder: str) -> int:
    """After `modal volume get`: the downloaded packet is intact and is this script's."""
    root = Path(folder)
    index = root / INDEX_NAME
    print("=" * 78)
    print(f"  Step 23d - verify the downloaded packet in {root}")
    print("=" * 78)
    if not index.is_file():
        print(f"  {INDEX_NAME} not found in {root}.")
        return 1
    rows = {}
    for line in index.read_text(encoding="utf-8").splitlines():
        m = _INDEX_ROW.match(line)
        if m:
            rows[m.group(1)] = m.group(3)
    expected_text = {BRIEFING_NAME: BRIEFING,
                     PACKET["A"]["answers"]: answer_template("A"),
                     PACKET["B"]["answers"]: answer_template("B")}
    ok = sorted(rows) == sorted(FOR_LABMATE)
    if not ok:
        print(f"  the index lists {sorted(rows)}")
    for name in FOR_LABMATE:
        path = root / name
        if not path.is_file():
            print(f"    MISSING   {name}")
            ok = False
            continue
        got = freeze.sha256_file(path)[0]
        good = got == rows.get(name)
        if name in expected_text:
            good = good and got == sha256_bytes(expected_text[name].encode("utf-8"))
        print(f"    {'ok' if good else 'DIFFERS':<9} {name}")
        ok = ok and good
    print("")
    print("  PASS - hand the five files to the labmate." if ok else
          "  FAIL - download the packet again; do not hand over a damaged copy.")
    return 0 if ok else 1


# ===========================================================================
#  Regression tests:  python scripts/step23d_packet.py --test
# ===========================================================================
_DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")


def _synthetic_repo(root: Path, script_18c: Path) -> Ctx:
    """A tiny repo with the six frozen inputs, a manifest and the real 18c script."""
    (root / "outputs" / "tables").mkdir(parents=True)
    (root / "scripts").mkdir()
    shutil.copyfile(script_18c, root / SCRIPT_18C)
    k18 = load_script(root / SCRIPT_18C, freeze.sha256_file(root / SCRIPT_18C)[0])
    d_ankur = k18.parse(k18.ANKUR_LABELS, "a")
    d_claude = k18.parse(k18.CLAUDE_LABELS, "c")
    adj = dict(k18.ADJUDICATED)

    # LLaDA sheet in step 10c's format, and its key
    sheet = ["=" * 78, "  TRIAGE - Step 10c: BLIND failure-mode labelling worksheet",
             "=" * 78, "", "THE FOUR LABELS", "  L = LOCKED-IN ...", ""]
    key_rows = []
    for n in range(1, N_ITEMS + 1):
        ds = _DATASETS[n % 3]
        q = f"Which synthetic thing number {n} is meant here, in the test repo of step 23d?"
        answer = f"answer {n} {ANCHORS['llada'].get(n, '')}".strip()
        sheet += ["", f"--- {n:02d} / {N_ITEMS} " + "-" * 56, f"  dataset : {ds}",
                  f"  Q       : {q[:70]}", f"  MODEL   : {answer[:70]!r}", "  GOLD    : gold",
                  "", "  stable_all 0.50   stable_top3 0.50   cands_top3 2.0   ans_len 5",
                  "", "  shadow prediction, change-points only:",
                  "      r00-r63   | answer", "",
                  "  YOUR LABEL  [ ]      (L / I / C / X)",
                  "  note: ______________________________________________"]
        key_rows.append(dict(n=n, dataset=ds, qid=f"tq{n:03d}", code_label="inconsistent",
                             question=q[:80]))
    (root / IN_LLADA_SHEET).write_text("\n".join(sheet) + "\n", encoding="utf-8")
    with open(root / IN_LLADA_KEY, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key_rows[0]))
        w.writeheader()
        w.writerows(key_rows)

    # Dream sheet in step 18's format, its key and the 18c consensus
    sheet = ["=" * 92, "  TRIAGE - Step 18: Dream failure-mode labelling worksheet",
             "=" * 92, "", "  THE FOUR LABELS", ""]
    dkey = []
    for n in range(1, N_ITEMS + 1):
        ds = _DATASETS[n % 2]
        sheet += ["=" * 92, f"  #{n:<4} [{ds}]", "", f"  Q     question {n}",
                  "  GOLD  gold", f"  ANS   answer {ANCHORS['dream'].get(n, '')}".rstrip(),
                  "", "  TRACE",
                  "    r00-r63    | answer", "", "  label?  ____", ""]
        dkey.append(dict(n=n, dataset=ds, qid=f"q{n:05d}"))
    (root / IN_DREAM_SHEET).write_text("\n".join(sheet) + "\n", encoding="utf-8")
    with open(root / IN_DREAM_KEY, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["n", "dataset", "qid"])
        w.writeheader()
        w.writerows(dkey)
    with open(root / IN_DREAM_CONSENSUS, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "qid", "dataset", "ankur", "claude", "agree", "consensus", "source"])
        for n in range(1, N_ITEMS + 1):
            a, c = d_ankur[n - 1], d_claude[n - 1]
            w.writerow([n, f"q{n:05d}", _DATASETS[n % 2], a, c, a == c,
                        a if a == c else adj[n], "agreed" if a == c else "adjudicated"])
    cons = {n: (d_ankur[n - 1] if d_ankur[n - 1] == d_claude[n - 1] else adj[n])
            for n in range(1, N_ITEMS + 1)}

    # step 18f's hand evaluation: Dream 60, LLaDA 59
    rules = ("M0", "M1", "M2", "M3")
    with open(root / IN_HAND_EVAL, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "n", "dataset", "qid", "consensus", "excluded"]
                   + [f"{p}_{r}" for p in ("round", "testable", "final", "fired")
                      for r in rules])
        for n in range(1, N_ITEMS + 1):
            w.writerow(["dream", n, _DATASETS[n % 2], f"q{n:05d}", cons[n], n == 33]
                       + [-1] * 4 + [True] * 4 + [False] * 8)
        for n in range(1, N_ITEMS + 1):
            if n in LLADA_EXCLUDED:
                continue
            w.writerow(["llada", n, _DATASETS[n % 3], f"tq{n:03d}", LLADA_CONSENSUS[n - 1],
                        False] + [-1] * 4 + [True] * 4 + [False] * 8)
    ctx = Ctx(root=root, manifest=root / "outputs" / "tables" / freeze.MANIFEST_NAME)
    _write_manifest(ctx)
    return ctx


def _write_manifest(ctx: Ctx) -> None:
    """A step-23c-shaped manifest for the synthetic repo (rewritten after tampering)."""
    outputs = {r: dict(sha256=freeze.sha256_file(ctx.p(r))[0],
                       bytes=ctx.p(r).stat().st_size) for r in FROZEN_INPUTS}
    manifest = dict(schema=freeze.SCHEMA_VERSION, frozen_by=freeze.FREEZE_STEP,
                    outputs=outputs, raw_caches={},
                    code=dict(src={}, scripts={SCRIPT_18C: freeze.sha256_file(
                        ctx.p(SCRIPT_18C))[0]}))
    ctx.manifest.write_text(json.dumps(manifest), encoding="utf-8")


def _quiet(fn, *args):
    """Run fn with stdout captured; the report lines of the run are returned too."""
    import contextlib
    import io
    _lines.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = fn(*args)
    return code, list(_lines), buf.getvalue()


def _test() -> int:
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {'PASS' if good else 'FAIL'}  {name}" + (f"   [{detail}]" if detail and not good else ""))

    print("Step 23d-1 regression tests")
    print("")
    script_18c = REPO / SCRIPT_18C
    if not script_18c.is_file():
        print(f"  {SCRIPT_18C} not found - the tests import the certified 18c script.")
        return 1
    k18 = load_script(script_18c, freeze.sha256_file(script_18c)[0])

    # 1-5: the reconstructions against the record
    check("LLaDA consensus: 60 entries, '.' only at #11",
          len(LLADA_CONSENSUS) == 60 and
          [n for n, x in enumerate(LLADA_CONSENSUS, 1) if x == "."] == [11])
    check("Ankur LLaDA counts L13 I6 C22 X19", counts(ankur_llada()) == LLADA_COUNTS["ankur_final"])
    check("Claude LLaDA first pass L12 I7 C22 X19, final L11 I7 C22 X20",
          counts(CLAUDE_LLADA_FIRST) == LLADA_COUNTS["claude_first"]
          and counts(claude_llada_final()) == LLADA_COUNTS["claude_final"])
    k, agreed = kappa_and_agreed(k18, ankur_llada(), claude_llada_final())
    check("LLaDA reconstruction reproduces kappa 0.882 at 55/60",
          round(k, 3) == 0.882 and agreed == 55, f"{k:.4f}, {agreed}")
    k, agreed = kappa_and_agreed(k18, k18.parse(k18.ANKUR_LABELS, "a"),
                                 k18.parse(k18.CLAUDE_LABELS, "c"))
    check("Dream 18c constants reproduce kappa 0.797 at 51/60",
          round(k, 3) == 0.797 and agreed == 51, f"{k:.4f}, {agreed}")
    check("excluded and sensitivity items are disjoint and scored",
          not set(LLADA_EXCLUDED) & (set(LLADA_ANKUR_REVISED) | set(LLADA_CARD_EXAMPLES))
          and not set(LLADA_ANKUR_REVISED) & set(LLADA_CARD_EXAMPLES))
    check("the briefing is ASCII and names no worksheet item",
          BRIEFING.isascii() and not re.search(r"#\d", BRIEFING))

    # 8-14: answer-sheet parsing
    for code in PACKET:
        sid, labs, _n, probs = parse_answers(answer_template(code))
        check(f"empty answer sheet {code}: right id, 60 empty slots",
              sid == PACKET[code]["sheet_id"] and not labs and len(probs) == N_ITEMS
              and all("empty" in p for p in probs))
    letters = [LABELS[i % 4] for i in range(N_ITEMS)]

    def fill(code, slots):
        """An answer sheet with `slots[n - 1]` written inside item n's brackets."""
        text = answer_template(code)
        for n, body in enumerate(slots, 1):
            text = text.replace(f"{n:02d} [ ]", f"{n:02d} [{body}]", 1)
        return text

    filled = fill("A", letters)
    mixed = fill("A", [l.lower() if n % 7 == 0 else f" {l} " if n % 5 == 0 else l
                       for n, l in enumerate(letters, 1)])
    sid, labs, _n, probs = parse_answers("\ufeff" + mixed.replace("\n", "\r\n"))
    check("filled sheet (BOM, CRLF, lower case, spaces) parses to all 60",
          sid == "23d-A-llada" and not probs and [labs[n] for n in range(1, 61)] == letters,
          f"{probs[:2]}")
    _s, _l, _n, probs = parse_answers(filled.replace("05 [", "05 ", 1))
    check("a letter written outside its brackets is caught", any("05" in p for p in probs))
    _s, _l, _n, probs = parse_answers(fill("A", letters[:6] + ["LC"] + letters[7:]))
    check("two letters in one slot are caught", any("item 07" in p for p in probs))
    _s, _l, _n, probs = parse_answers(filled + "07 [C]  note: again\n")
    check("an item written twice is caught", any("twice" in p for p in probs))
    _s, _l, _n, probs = parse_answers(fill("A", letters[:8] + ["Z"] + letters[9:]))
    check("a letter outside L I C X is caught", any("item 09" in p for p in probs))
    _s, _l, _n, probs = parse_answers(filled.replace("sheet-id: 23d-A-llada\n", ""))
    check("a missing sheet-id is caught", any("sheet-id" in p for p in probs))

    # 15-17: the worksheet parsers and LOCK 2's checks
    with tempfile.TemporaryDirectory() as td:
        ctx = _synthetic_repo(Path(td), script_18c)
        litems = parse_llada_sheet(ctx.p(IN_LLADA_SHEET).read_text(encoding="utf-8"))
        ditems = parse_dream_sheet(ctx.p(IN_DREAM_SHEET).read_text(encoding="utf-8"))
        check("worksheet parsers find 60 items with one slot each",
              len(litems) == 60 == len(ditems)
              and all(it["slots"] == 1 for it in litems + ditems))
        check("a consistent sheet and key pass LOCK 2's checks",
              not check_sheet("llada", litems, read_key(ctx.p(IN_LLADA_KEY)))
              and not check_sheet("dream", ditems, read_key(ctx.p(IN_DREAM_KEY))))

        # 18-21: the full build, a rerun, the laptop verification
        code, lines, _out = _quiet(build, ctx)
        check("BUILD passes on the synthetic repo", code == 0,
              next((l for l in lines if "FAILED" in l or "      " in l), ""))
        ref = json.loads(ctx.ref_json.read_text(encoding="utf-8")) if ctx.ref_json.exists() else {}
        check("reference JSON holds Ankur's LLaDA reconstruction and 18c's Dream sets",
              ref.get("llada", {}).get("ankur") == joined(ankur_llada())
              and ref.get("dream", {}).get("ankur") == joined(k18.parse(k18.ANKUR_LABELS, "a")))
        same = all((ctx.packet / PACKET[c]["sheet"]).read_bytes()
                   == ctx.p(PACKET[c]["source"]).read_bytes() for c in PACKET)
        check("sheet copies are byte-identical to the frozen worksheets", same)
        before = {p.name: p.read_bytes() for p in ctx.packet.iterdir()}
        code, lines, _out = _quiet(build, ctx)
        after = {p.name: p.read_bytes() for p in ctx.packet.iterdir()}
        check("a rerun passes and reproduces every byte",
              code == 0 and before == after and any("unchanged" in l for l in lines))
        code, _l, _out = _quiet(verify_packet, str(ctx.packet))
        check("--verify-packet passes on the written packet", code == 0)
        target = ctx.packet / PACKET["B"]["answers"]
        target.write_bytes(target.read_bytes().replace(b"note:", b"note;", 1))
        code, _l, _out = _quiet(verify_packet, str(ctx.packet))
        check("--verify-packet catches a changed file", code == 1)

        # 24-25: check-return
        good = Path(td) / "back_A.txt"
        good.write_text(filled, encoding="utf-8")
        bad = Path(td) / "back_B.txt"
        bad.write_text(answer_template("B"), encoding="utf-8")
        code, _l, out = _quiet(check_return, [str(good)])
        check("--check-return accepts a complete sheet", code == 0 and "READY" in out)
        code, _l, out = _quiet(check_return, [str(good), str(bad)])
        check("--check-return rejects an empty sheet", code == 1 and "NOT READY" in out)

    # 26-31: every LOCK stops the run, and nothing is written
    def broken(tamper, want_lock, refreeze=True):
        with tempfile.TemporaryDirectory() as td:
            ctx = _synthetic_repo(Path(td), script_18c)
            tamper(ctx)
            if refreeze:
                _write_manifest(ctx)
            code, lines, _out = _quiet(build, ctx)
            stop = next((l for l in lines if "FAILED" in l), "")
            if want_lock == "LOCK 4":       # only the stale file, untouched
                untouched = (sorted(os.listdir(ctx.packet)) == [BRIEFING_NAME]
                             and (ctx.packet / BRIEFING_NAME).read_text(
                                 encoding="utf-8") == "an older briefing\n")
            else:
                untouched = not ctx.packet.exists()
            return (code == 1 and stop.strip().startswith(want_lock)
                    and not ctx.ref_json.exists() and untouched), stop

    def edit(rel_path, old, new):
        def f(ctx):
            p = ctx.p(rel_path)
            p.write_text(p.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
        return f

    good, stop = broken(edit(IN_DREAM_SHEET, "label?  ____", "label?  ___"), "LOCK 1",
                        refreeze=False)
    check("a worksheet changed after the freeze stops at LOCK 1", good, stop)
    good, stop = broken(edit(SCRIPT_18C, "KAPPA_GATE = 0.61", "KAPPA_GATE = 0.60"),
                        "LOCK 1", refreeze=False)
    check("an edited step-18c script stops at LOCK 1", good, stop)
    good, stop = broken(edit(IN_DREAM_SHEET, "  #7    [hotpotqa]", "  #7    [triviaqa]"),
                        "LOCK 2")
    check("a sheet whose dataset differs from its key stops at LOCK 2", good, stop)
    good, stop = broken(edit(IN_LLADA_SHEET, "  YOUR LABEL  [ ]", "  YOUR LABEL"), "LOCK 2")
    check("a sheet item without a label slot stops at LOCK 2", good, stop)
    good, stop = broken(edit(IN_DREAM_SHEET, "Makoto", "Kenji"), "LOCK 2")
    check("a sheet without a labelling-time content anchor stops at LOCK 2", good, stop)

    def flip_ankur(ctx):
        p = ctx.p(IN_DREAM_CONSENSUS)
        rows = list(csv.reader(open(p, encoding="utf-8", newline="")))
        rows[5][3] = "X" if rows[5][3] != "X" else "L"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
    good, stop = broken(flip_ankur, "LOCK 3")
    check("a consensus CSV that disagrees with 18c stops at LOCK 3", good, stop)

    def flip_hand(ctx):
        p = ctx.p(IN_HAND_EVAL)
        rows = list(csv.reader(open(p, encoding="utf-8", newline="")))
        for r in rows:
            if r[0] == "llada" and r[1] == "12":
                r[4] = "L"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
    good, stop = broken(flip_hand, "LOCK 3")
    check("a hand-eval consensus that differs from HAND stops at LOCK 3", good, stop)

    def stale_packet(ctx):
        (ctx.packet).mkdir(parents=True)
        (ctx.packet / BRIEFING_NAME).write_text("an older briefing\n", encoding="utf-8")
    good, stop = broken(stale_packet, "LOCK 4")
    check("a different packet already on disk stops at LOCK 4, nothing replaced", good, stop)

    print("")
    print("  ALL TESTS PASSED" if ok else "  SOME TESTS FAILED")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 23d-1: the labmate's packet")
    ap.add_argument("--test", action="store_true", help="regression tests, no data")
    ap.add_argument("--check-return", nargs="+", metavar="FILE",
                    help="check answer sheets handed back (compares nothing)")
    ap.add_argument("--verify-packet", metavar="FOLDER",
                    help="check a downloaded packet against its index")
    args = ap.parse_args(argv)
    if args.test:
        return _test()
    if args.check_return:
        return check_return(args.check_return)
    if args.verify_packet:
        return verify_packet(args.verify_packet)
    return build(Ctx(root=config.REPO_ROOT))


if __name__ == "__main__":
    sys.exit(main())
