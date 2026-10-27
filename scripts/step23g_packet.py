#!/usr/bin/env python3
"""
Step 23g, part 1 - the draw and the packet for the blind labelling round
=========================================================================

    python scripts/step23g_packet.py --test                          laptop, no data
    modal run modal_app.py::run_cpu --script step23g_packet.py       Modal, ~5-10 min
    python scripts/step23g_packet.py --verify-packet outputs/step23g_packet
    python scripts/step23g_packet.py --check-return FILE [FILE ...]   when sheets come back

CPU only. Reads step 23f run 2's table and both 23f reports, step 18f's
table, step 23d's two worksheets and their answer keys, the records, both
tokenizers and the 240 trajectories it draws. No model, no detector score.

What step 23g is
----------------
claude/step23g-preregistration.md (approved 2026-10-19) fixes the sample,
the worksheet, the protocol and the statistics before any of them exists.
Ankur and the labmate each label the same 240 wrong answers, blind: 120 per
arm, a stratified sample of 23f's strata (23e section 9). Every item gets
one of 23d's four labels (L / I / C / X) and, optionally, two marks:

    F   the right answer is in each of the last three predictions (r61-r63),
        and the final answer does not hold it
    B   the final answer splices two earlier predictions

Step 23g-2 then computes agreement (kappa), the human consensus and the
population-weighted estimates: class shares, every mode's precision and
recall, gate 2, and the precision of the F-s, F-w and Chimera flags.

This script, 23g-1, makes the draw and writes the packet:
  - the briefing: 23d's order to decide in, verbatim, plus how to read the
    full trace, the marker, the two marks and the answer format
  - two worksheets, sheet A (LLaDA) and sheet B (Dream), 120 items each:
    question, every gold alias, the final answer as scored, and the full
    trace (gate 2's view; unchanged rounds merged; wrapped, never cut) with
    a fixed "<-- GOLD" text marker (decision G1); the last three rounds
    again; 23d's label definitions copied from 23d's own worksheets (G3)
  - four empty answer sheets (A and B for each annotator) and an index
  - the item key: item -> arm, dataset, qid, stratum, design weight. It
    stays on the Volume and is never part of the packet.

No sheet shows a qid, mode, flag, stratum, weight, score or classifier
measure. This report names no item.

THE LOCKS - nothing but this report is written unless all four pass
  LOCK 1  frozen inputs: step 18f's table, 23d's worksheets and keys, the
          data/raw caches and the trajectory list match the step-23c freeze;
          the code is 23f run 2's (src/ extended exactly as 23f planned; the
          23f and 23d-1 scripts as shipped); step23f_counts.csv, which is not
          in the freeze, reproduces run 2's recorded counts (rows, flags,
          strata) and step 18f's modes; 23f's two reports are complete; each
          23d worksheet holds its label definitions
  LOCK 2  the draw: rule O1, the allocation, S1 taken whole, 120 items per
          arm, reproducible from its seeds
  LOCK 3  every item: its trajectory is the frozen file, carries its arm's
          decoder, has 64 rounds and rebuilds its final answer; gate 2
          recomputed from it equals step 18f; the worksheets carry no
          forbidden field and name no qid
  LOCK 4  known answers for the marker, the layout, the answer sheets and the
          draw: e.g. a three-character gold such as "924" is marked; no line
          is cut; a stop-answer is not marked

OUTPUTS - written once: a rerun must reproduce every byte and never replaces one
  outputs/step23g_packet/               briefing, 2 worksheets, 4 answer sheets, index
  outputs/tables/step23g_key.csv        the item key - stays on the Volume
  outputs/tables/step23g_draw.json      the draw's settings and sizes (no item)
  outputs/step23g_packet_report.txt     this report (no item)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import random
import re
import shutil
import sys
import tempfile
import textwrap
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
try:
    from src import config
    from src import freeze
    from src import gold_match as gm
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is this script saved in scripts/, next to src/ (the step-23f run-2 modules)?")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Pre-registered settings (claude/step23g-preregistration.md, sections 2-4)
# ---------------------------------------------------------------------------
STEP = "23g-1"
PREREG = "claude/step23g-preregistration.md"
ARMS = ("llada", "dream")
ARM_INDEX = {"llada": 0, "dream": 1}             # a in the seeds (section 2)
ARM_NAME = {"llada": "LLaDA", "dream": "Dream"}
DATASETS = ("triviaqa", "hotpotqa")
DS_NAME = {"triviaqa": "TriviaQA", "hotpotqa": "HotpotQA"}
DS_SHORT = {"triviaqa": "TQA", "hotpotqa": "HQA"}
CELLS = tuple((a, d) for a in ARMS for d in DATASETS)

SEED = 20260909                                  # config.SEED
SHEET_ORDER_S = 99                               # the shuffle: SEED + 100 a + 99
STRATA = ("S1", "S2", "S3", "S4", "S5")
STRATUM_TEXT = {"S1": "frozen (F-s)", "S2": "Chimera, not S1",
                "S3": "dropped interleaving, not S1-S2", "S4": "F-w, not S1-S3",
                "S5": "every other wrong answer"}
ALLOC = (25, 15, 15, 15, 50)                     # 23e section 9; S5 takes the unused slots
PER_ARM = 120
ROUNDS = 64                                      # r00-r63 on both arms
LAST_K = 3                                       # r61, r62, r63: the F mark
LABELS = ("L", "I", "C", "X")
MARKS = ("F", "B")
N_23D = 60                                       # items on each 23d worksheet

# The stdlib's draw on a fixed case, as Python 3.11 (Modal) and 3.13 give it.
# LOCK 2 requires it: the draw is defined by these functions.
REF_SAMPLE = ((SEED + 2, 170, 15), [154, 92, 3, 114, 23])
REF_SHUFFLE = ((SEED + SHEET_ORDER_S, 10), [5, 3, 9, 8, 2, 6, 1, 7, 0, 4])

# ---------------------------------------------------------------------------
#  The worksheet's layout (section 3)
# ---------------------------------------------------------------------------
WIDTH = 100                                      # no line is longer; none is cut
MARK = "  <-- GOLD"                              # the fixed text marker (G1)
EMPTY = "(empty)"                                # a prediction with no text
TRACE_HEAD = "  TRACE   the model's prediction at each round; unchanged rounds merged"
LAST_HEAD = "  LAST THREE ROUNDS   again, one line each (for mark F)"
NEWLINE_SHOWN = chr(92) + "n"                    # a line break inside the model's text
BOM = chr(0xFEFF)                                # what Notepad may put before a sheet

# ---------------------------------------------------------------------------
#  Inputs, relative to the repo root (outputs/ is the triage-outputs Volume)
# ---------------------------------------------------------------------------
IN_COUNTS = "outputs/tables/step23f_counts.csv"          # 23f run 2: the frame and strata
IN_COUNTS_JSON = "outputs/tables/step23f_counts.json"
IN_COUNTS_REPORT = "outputs/step23f_counts.txt"
IN_EXPLORE_JSON = "outputs/tables/step23f_explore.json"  # 23f run 1
IN_EXPLORE_REPORT = "outputs/step23f_explore.txt"
IN_MODES = "outputs/tables/step18f_final_modes.csv"      # frozen
IN_LLADA_SHEET = "outputs/step10c_labelling_worksheet.txt"    # 23d's sheet A, frozen
IN_LLADA_KEY = "outputs/tables/step10c_answer_key.csv"
IN_DREAM_SHEET = "outputs/step18_dream_worksheet.txt"         # 23d's sheet B, frozen
IN_DREAM_KEY = "outputs/tables/step18_dream_answer_key.csv"
FROZEN_INPUTS = (IN_MODES, IN_LLADA_SHEET, IN_LLADA_KEY, IN_DREAM_SHEET, IN_DREAM_KEY)

# 23f's two reports, which Ankur has read (section 5.5): an item whose qid
# appears in either is marked in the key, for the sensitivity analyses.
REPORTS = (("23f run 1", IN_EXPLORE_REPORT, IN_EXPLORE_JSON, "STEP 23f RUN 1 COMPLETE"),
           ("23f run 2", IN_COUNTS_REPORT, IN_COUNTS_JSON, "STEP 23f RUN 2 COMPLETE"))

# The step scripts this step imports, pinned as shipped: sha256 with CRLF read
# as LF (a Windows copy may convert line endings; the code is the same).
SCRIPT_23F = "scripts/step23f_counts.py"         # TRAJ_SUBDIR, DECODER, the loaders, the code check
SCRIPT_23D1 = "scripts/step23d_packet.py"        # 23d's briefing (the order to decide in)
PINNED = {
    SCRIPT_23F: "5493fe8d4e58ab1c3e99e12838fe22bea081fc600c4675eba9ebd4762ee3deb8",
    SCRIPT_23D1: "66f7ff6fd7f88102fbb2406a13ffa1a332fdd29801787df7c8c83f2e908dfeda",
}

OUT_PACKET = "outputs/step23g_packet"
OUT_KEY = "outputs/tables/step23g_key.csv"
OUT_DRAW = "outputs/tables/step23g_draw.json"
OUT_REPORT = "outputs/step23g_packet_report.txt"

# ---------------------------------------------------------------------------
#  Run 2's recorded counts (claude/phase-f2-progress.md, 23f result,
#  2026-10-16). step23f_counts.csv is not in the step-23c freeze, so LOCK 1
#  holds it to these numbers before a single item is drawn from it.
# ---------------------------------------------------------------------------
RUN2: Dict[Tuple[str, str], Dict[str, int]] = {
    ("llada", "triviaqa"): dict(rows=3750, wrong=2315, interleaving=169, frozen=1,
                                frozen_untestable=33, dropped=135, claim=1850,
                                weak_frozen=31, chimera=33),
    ("llada", "hotpotqa"): dict(rows=7370, wrong=5907, interleaving=139, frozen=0,
                                frozen_untestable=43, dropped=96, claim=4151,
                                weak_frozen=143, chimera=137),
    ("dream", "triviaqa"): dict(rows=3742, wrong=2089, interleaving=106, frozen=6,
                                frozen_untestable=19, dropped=81, claim=2062,
                                weak_frozen=143, chimera=435),
    ("dream", "hotpotqa"): dict(rows=7323, wrong=6026, interleaving=136, frozen=0,
                                frozen_untestable=41, dropped=95, claim=5868,
                                weak_frozen=303, chimera=1039),
}
RUN2_STRATA = {"llada": (1, 170, 227, 155, 7669), "dream": (6, 1472, 137, 245, 6255)}
COUNT_ROWS = (("rows", "answers"), ("wrong", "wrong"), ("interleaving", "interleaving"),
              ("frozen", "  F-s, frozen"), ("frozen_untestable", "  frozen-untestable"),
              ("dropped", "  dropped"), ("claim", "L / I / C answers"),
              ("weak_frozen", "  F-w, A1"), ("chimera", "  Chimera, A1"))
FLAG_MODES = ("locked_in", "interleaving", "inconsistent")   # lfm.FLAG_MODES

# ---------------------------------------------------------------------------
#  The packet
# ---------------------------------------------------------------------------
SHEETS = {
    "A": dict(arm="llada", file="step23g_sheet_A_llada.txt", sheet_id="23g-A-llada",
              source=IN_LLADA_SHEET, key=IN_LLADA_KEY, ends=("Trust your eye",)),
    "B": dict(arm="dream", file="step23g_sheet_B_dream.txt", sheet_id="23g-B-dream",
              source=IN_DREAM_SHEET, key=IN_DREAM_KEY, ends=("Send back",)),
}
CODE_OF = {s["arm"]: code for code, s in SHEETS.items()}
WHO = ("labmate", "ankur")
WHO_NAME = {"labmate": "the labmate", "ankur": "Ankur"}
BRIEFING_NAME = "step23g_briefing.txt"
INDEX_NAME = "step23g_packet_index.txt"


def answer_name(code: str, who: str) -> str:
    return f"step23g_answers_{code}_{SHEETS[code]['arm']}_{who}.txt"


def answer_id(code: str, who: str) -> str:
    return f"{SHEETS[code]['sheet_id']}-{who}"


ANSWER_SHEETS = tuple((code, who) for who in WHO for code in SHEETS)
PACKET_FILES = ((BRIEFING_NAME, SHEETS["A"]["file"], SHEETS["B"]["file"])
                + tuple(answer_name(c, w) for c, w in ANSWER_SHEETS))
FOR_LABMATE = PACKET_FILES[:5]

# ---------------------------------------------------------------------------
#  23d's label definitions, as the generators of 23d's two worksheets wrote
#  them (step10c_confound_check.py; step18_dream_worksheet.py). LOCK 1 takes
#  the block from each frozen worksheet itself - so the sheet carries 23d's
#  text even if a generator was edited later - and reports whether it equals
#  this transcription. --test builds its synthetic 23d sheets from it.
# ---------------------------------------------------------------------------
DEFS_TRANSCRIBED: Dict[str, Tuple[str, ...]] = {
    "llada": (
        "THE FOUR LABELS",
        "---------------",
        "  L = LOCKED-IN     One wrong answer, fixed early, never seriously",
        "                    challenged. The right answer never appears. Reads",
        "                    as confident and wrong.",
        "",
        "  I = INTERLEAVING  The RIGHT answer appears at some round, then the",
        "                    model moves away from it and commits to a wrong one.",
        "                    Marked <-- GOLD where it was spotted, but check by",
        "                    eye: a common word like 'yes' may match by accident.",
        "",
        "  C = INCONSISTENT  Several unrelated guesses, none of them held. Often",
        "                    decays into word salad near the end.",
        "",
        "  X = NEITHER       Truncated, an echo of the question, or a near-miss",
        "                    that is arguably correct (e.g. 'Las Vegas' scored",
        "                    against gold 'Clark County'). Say which in the note.",
    ),
    "dream": (
        "  THE FOUR LABELS",
        "",
        "   L  locked-in     ONE wrong answer from early on, held to the end.",
        "                    The trace barely changes.",
        "",
        "   I  interleaving  the RIGHT answer appears in the trace, then is",
        "                    dropped. Look for the  <-- GOLD  marker.",
        "",
        "   C  inconsistent  the trace CHURNS between several different answers",
        "                    and settles on a wrong one.",
        "",
        "   X  neither       not a hallucination at all: the model restates the",
        "                    question, copies a word from it, runs out of",
        "                    budget, or is actually CORRECT and the matcher",
        "                    disagreed.",
        "",
        "  HOW TO READ A TRACE",
        "",
        "  Each line is what the model WOULD have said at those rounds, before",
        "  it committed anything. Rounds where nothing changed are collapsed,",
        "  so  r13-r40  means the same guess held for 28 rounds.",
        "",
        "  L vs C is the usual hard call: L is one answer held, C is several",
        "  answers tried. If the trace shows two or three DIFFERENT wrong",
        "  answers, that is C, not L.",
    ),
}
# Every block must define the four labels (either sheet's wording).
DEF_PATTERNS = tuple((letter, re.compile(rf"^\s*{letter}\s*=?\s*{word}\b", re.IGNORECASE))
                     for letter, word in (("L", "locked-in"), ("I", "interleaving"),
                                          ("C", "inconsistent"), ("X", "neither")))
DEF_FOREIGN = ("Trust your eye", "Send back", "stable_", "cands_", "verdicts")

# ---------------------------------------------------------------------------
#  The briefing (ASCII: any editor, any console). Its new text covers only how
#  to read the full trace, the marker, the two marks and the answer format
#  (section 4.3). ORDER_23D is 23d's briefing, verbatim; LOCK 4 finds it in
#  the shipped step23d_packet.py.
# ---------------------------------------------------------------------------
ORDER_23D = """\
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

"""

_BRIEFING_HEAD = """\
TRIAGE - step 23g: briefing for both annotators
===============================================

Please read this page once before you start, and keep it open while you
label. Both annotators get the same page and the same two worksheets, and
each has two answer sheets of their own.

WHAT YOU WILL LABEL
-------------------
Two worksheets with 120 items each:

    sheet A   step23g_sheet_A_llada.txt   answers by one model (LLaDA)
    sheet B   step23g_sheet_B_dream.txt   answers by another (Dream)

Every item is a question the model answered WRONGLY according to an
automatic string check, which is sometimes mistaken. For each item you
choose ONE label: L, I, C or X. You may also add one or both of two
marks, F and B (below). The four labels are defined at the top of each
worksheet, in the same words as in the previous round. Use each sheet's
own definitions.

Your labels will be compared with the other annotator's. There is no
score for you and no answer you are expected to find. Label what you see.

HOW TO READ AN ITEM
-------------------
Each item shows:

    QUESTION            the question, in full
    GOLD                every accepted answer, separated by " | "
    FINAL ANSWER        the model's answer, exactly as the automatic
                        check scored it
    TRACE               the model's prediction at every round
    LAST THREE ROUNDS   r61, r62 and r63 again, one line each

These models do not write left to right. They start from 64 blank
positions and fill them in over 64 rounds (r00 ... r63). At every round
the model predicts the whole answer and fixes a few more positions for
good. A trace line shows the model's prediction at that round: what it
would have answered if it had to stop there. Rounds in which the
prediction did not change are merged, so

    r13-r40 | The capital of Australia is Sydney.

means the same prediction from round 13 to round 40. A line that does not
fit is continued on the next line; nothing is cut. [NL] inside a line is a
line break in the model's text, and (empty) means the prediction held no
text at that round.

The final answer is made of the positions the model fixed, each at the
round it fixed it, and a fixed position is never revised. So the final
answer can differ from every trace line, the last ones included.

"<-- GOLD" after a line means that a plain text search found one of the
gold answers in that line. It is a reading aid. It can miss a gold that is
written differently, split apart or given only in part, and it can fire on
an unrelated mention of the same words. Golds that are only yes, no, true,
false, none, both or all are never marked. Check by eye.

"""

_BRIEFING_TAIL = """\
TWO OPTIONAL MARKS: F AND B
---------------------------
After the letter you may add one mark, both marks, or none; most items
get none. A mark does not change how you choose the letter: choose the
letter as above, then add the marks that apply.

  F   The right answer is in EACH of the last three rounds (r61, r62
      and r63), but the final answer does not contain it.

  B   The final answer splices two earlier predictions: one part of it
      comes from one earlier prediction, another part from a different
      earlier prediction.

Invented examples - none of them is on the worksheets:

    F   gold: Canberra            final answer: The capital is Canber.
          r61     | The capital is Canberra.
          r62     | The capital is Canberra.
          r63     | The capital is Canberra.

    B   gold: George Washington   final answer: Abraham Jefferson
          r05-r30 | Abraham Lincoln
          r31-r63 | Thomas Jefferson
        ("Abraham" was fixed while the model predicted Abraham Lincoln,
        "Jefferson" while it predicted Thomas Jefferson.)

RULES
-----
1. Work alone. Do not discuss any item, label or mark with anyone - the
   other annotator included - until all four answer sheets (both of yours
   and both of the other annotator's) have been handed in. If something is
   unclear, decide yourself and write the doubt in the note.
2. Use no AI assistant, no search engine and no other file.
3. Sheet A first, then sheet B. Each sheet takes about 1-2 hours. Breaks,
   and several sittings per sheet, are fine.
4. Every item gets exactly one letter. Marks are optional. If you cannot
   decide, choose the most likely letter and write why in the note.
5. A sheet you have handed in is final.

HOW TO ANSWER
-------------
Write your answers into your own two answer sheets, never into the
worksheets:

    the labmate   step23g_answers_A_llada_labmate.txt   for sheet A
                  step23g_answers_B_dream_labmate.txt   for sheet B
    Ankur         step23g_answers_A_llada_ankur.txt     for sheet A
                  step23g_answers_B_dream_ankur.txt     for sheet B

Open them in a plain text editor (Notepad is fine). Each item has one
line:

    007 [ ]  marks [ ]  note:

Put one letter inside the first [ ], and the marks that apply, if any,
inside the second: F, B or FB. For example

    007 [C]  marks [ ]  note: three different cities, none of them held

Do not rename the files and do not change any other line. When both
sheets are done, hand them in (the labmate to Ankur).
"""

BRIEFING = (_BRIEFING_HEAD.replace("[NL]", NEWLINE_SHOWN) + ORDER_23D + _BRIEFING_TAIL)
BRIEFING_SHA256 = "d2d98461272c404e72e824b70f1c2d5d4be0da71afd32c7383035764d50dfb86"


# ===========================================================================
#  The report, the paths, and small helpers
# ===========================================================================
_lines: List[str] = []
_hidden: set = set()                 # the drawn qids: once the draw exists, never printed


def _redact(text: str) -> str:
    """`text` with every drawn qid (as a whole token) replaced by '[an item]'."""
    if not _hidden:
        return text
    tokens = tokens_of(text)
    for qid in sorted(_hidden, key=len, reverse=True):
        if qid_in(qid, text, tokens):
            text = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(qid) + r"(?![A-Za-z0-9_])",
                          "[an item]", text)
    return text


def say(text: str = "") -> None:
    """One report line: printed (Modal streams it to the terminal) and kept for
    the report file. After the draw, a line that would name a drawn item is
    redacted first, so neither the terminal nor the report can unblind."""
    text = _redact(text.rstrip())
    print(text, flush=True)
    _lines.append(text)


def rule(char: str = "=") -> None:
    say(char * 78)


@dataclass
class Ctx:
    """Every path, loader and expectation in one place, so --test can run the
    step on a synthetic repo: stand-in records and tokenizer, the synthetic
    23f table's own counts, and a scaled-down allocation that still samples."""
    root: Path
    manifest: Optional[Path] = None              # None: freeze.MANIFEST_PATH
    src_dir: Optional[Path] = None               # None: <root>/src
    records: Optional[Callable[[str], Dict[str, Tuple[str, List[str]]]]] = None  # dataset ->
    tokenizer: Optional[Callable[[str], object]] = None                          # arm ->
    run2: Dict[Tuple[str, str], Dict[str, int]] = field(
        default_factory=lambda: {c: dict(v) for c, v in RUN2.items()})
    run2_strata: Dict[str, Tuple[int, ...]] = field(default_factory=lambda: dict(RUN2_STRATA))
    alloc: Tuple[int, ...] = ALLOC
    per_arm: int = PER_ARM
    pinned: Dict[str, str] = field(default_factory=lambda: dict(PINNED))

    def p(self, rel: str) -> Path:
        return self.root / rel


def finish(ctx: Ctx, code: int) -> int:
    path = ctx.p(OUT_REPORT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {path}")
    return code


def stop(ctx: Ctx, which: str) -> int:
    rule()
    say(f"  {which} FAILED. Nothing but this report is written, and it names no item.")
    rule()
    return finish(ctx, 1)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_sha(path: Path) -> Optional[str]:
    """sha256 of a script with CRLF read as LF; None if the file is missing."""
    path = Path(path)
    if not path.is_file():
        return None
    return sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def read_csv(path: Path) -> List[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def csv_header(path: Path) -> Tuple[str, ...]:
    with open(path, encoding="utf-8", newline="") as fh:
        return tuple(next(csv.reader(fh), []))


def _bool(value) -> Optional[bool]:
    """'True' / 'False' as written by csv; anything else is None (never guessed)."""
    text = str(value).strip()
    return True if text == "True" else False if text == "False" else None


def _int(value) -> Optional[int]:
    try:
        return int(str(value).strip())
    except ValueError:
        return None


_IMPORTED: Dict[str, object] = {}


def load_script(path: Path, tag: str):
    """Import a step script as a module - never run it - once per file and
    content. sys.path is restored afterwards: every step script inserts its own
    repo root."""
    key = f"{tag}:{Path(path).resolve()}:{content_sha(path)}"
    if key in _IMPORTED:
        return _IMPORTED[key]
    name = f"_step23g_{tag}_{len(_IMPORTED)}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module                   # a dataclass needs its module registered
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    _IMPORTED[key] = module
    return module


def write_once(files: Dict[Path, bytes]) -> Tuple[List[str], Dict[Path, str]]:
    """Write each file unless an identical one exists; never replace a different
    one. Returns (problems, status). With any problem nothing is written: a
    packet already handed over is never changed, and a rerun must reproduce it
    byte for byte. Every file is read back against its hash."""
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
    for path, data in files.items():
        if sha256_bytes(path.read_bytes()) != sha256_bytes(data):
            problems.append(f"{path.name} reads back with a different sha256")
    return problems, status


# ===========================================================================
#  The worksheet's text (section 3). LOCK 4 checks every function here on
#  known answers before anything is written.
# ===========================================================================
def display_text(text: str) -> str:
    """A prediction, question, gold or answer as the worksheet shows it.

    A line break becomes the two characters backslash-n; any other run of
    whitespace becomes one space; an invisible control or format character
    becomes <U+XXXX>. Nothing else changes and nothing is dropped, so the
    shown text is the text, on one line."""
    out = []
    for ch in str(text):
        if ch == "\n":
            out.append(" " + NEWLINE_SHOWN + " ")
        elif ch.isspace():
            out.append(" ")
        elif unicodedata.category(ch).startswith("C"):
            out.append(f"<U+{ord(ch):04X}>")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def marker_targets(golds: Sequence[str]) -> List[Tuple[str, str]]:
    """The marker's targets (decision G1): every gold alias, normalised as gate
    2 normalises (gold_match.normalise: lower case, punctuation to spaces,
    articles dropped, whitespace collapsed), at ANY length - gate 2's M0
    without its four-character floor, so "924" is a target. A stop-answer (yes,
    no, true, false, none, both, all) is not one; neither is an alias that
    normalises to nothing."""
    out: List[Tuple[str, str]] = []
    for g in golds:
        phrase = gm.normalise(g)
        if phrase and phrase not in gm.STOP_GOLDS and ("phrase", phrase) not in out:
            out.append(("phrase", phrase))
    return out


def is_marked(text: str, targets: Sequence[Tuple[str, str]]) -> bool:
    """Does one prediction, read whole, hold a target as one contiguous,
    word-bounded phrase? This is gold_match.first_round on a single text: the
    same normalisation and the same match as gate 2's M0. It is NOT gate 2's
    rule (M3), which also accepts a core alias, a number and every content
    word in any order."""
    return bool(targets) and gm.first_round([text], targets) >= 0


def trace_runs(texts: Sequence[str], targets) -> List[Tuple[int, int, str, bool]]:
    """Consecutive rounds whose prediction is shown the same, with the same
    marker, merged into one line: (first round, last round, shown, marked)."""
    runs: List[list] = []
    for r, raw in enumerate(texts):
        shown, marked = display_text(raw) or EMPTY, is_marked(raw, targets)
        if runs and runs[-1][2] == shown and runs[-1][3] == marked:
            runs[-1][1] = r
        else:
            runs.append([r, r, shown, marked])
    return [tuple(x) for x in runs]


def round_label(first: int, last: int) -> str:
    return f"r{first:02d}" if first == last else f"r{first:02d}-r{last:02d}"


def wrap_text(text: str, width: int) -> List[str]:
    """`text` in lines of at most `width` characters, broken at spaces where it
    can be and inside a word only where it must be. Nothing is cut: the
    non-space characters of the lines, in order, are those of the text."""
    return textwrap.wrap(text, width=width, break_long_words=True,
                         break_on_hyphens=False) or [EMPTY]


_LABEL_W = 7                                     # "r00-r63"
_FIELD_W = 12                                    # "FINAL ANSWER"


def trace_lines(label: str, shown: str, marked: bool, width: int = WIDTH) -> List[str]:
    """One trace line, wrapped under its round label. A marked line ends in
    MARK, at the same column on every line of every sheet."""
    head = f"    {label:<{_LABEL_W}} | "
    room = width - len(head) - len(MARK)
    parts = wrap_text(shown, room)
    out = [(head if i == 0 else " " * len(head)) + part for i, part in enumerate(parts)]
    if marked:
        out[-1] = out[-1].ljust(len(head) + room) + MARK
    return out


def field_lines(name: str, shown: str, width: int = WIDTH) -> List[str]:
    head = f"  {name:<{_FIELD_W}}  "
    parts = wrap_text(shown, width - len(head))
    return [(head if i == 0 else " " * len(head)) + part for i, part in enumerate(parts)]


def gold_text(golds: Sequence[str]) -> str:
    shown = [display_text(g) for g in golds]
    return " | ".join(s for s in shown if s) or "(none)"


def render_item(n: int, total: int, dataset: str, question: str, golds: Sequence[str],
                answer: str, texts: Sequence[str]) -> List[str]:
    """One worksheet item (section 3), and nothing else: its number and dataset;
    the question, every gold alias and the final answer as scored, in full; the
    trace (one prediction per round, unchanged rounds merged); the last three
    rounds again, one line each. The final answer is not marked."""
    targets = marker_targets(golds)
    head = f"  ITEM {n:03d} / {total:03d}"
    lines = ["=" * WIDTH, head + DS_NAME[dataset].rjust(WIDTH - len(head) - 2), "-" * WIDTH]
    lines += field_lines("QUESTION", display_text(question) or EMPTY)
    lines += field_lines("GOLD", gold_text(golds))
    lines += field_lines("FINAL ANSWER", display_text(answer) or EMPTY)
    lines += ["", TRACE_HEAD]
    for first, last, shown, marked in trace_runs(texts, targets):
        lines += trace_lines(round_label(first, last), shown, marked)
    lines += ["", LAST_HEAD]
    for r in range(len(texts) - LAST_K, len(texts)):
        lines += trace_lines(f"r{r:02d}", display_text(texts[r]) or EMPTY,
                             is_marked(texts[r], targets))
    lines.append("")
    return lines


def render_sheet(code: str, total: int, definitions: Sequence[str],
                 blocks: Sequence[Sequence[str]]) -> str:
    """A whole worksheet: the header with 23d's definitions (G3), the items in
    sheet order, and an end line."""
    s = SHEETS[code]
    ident = f"  sheet-id: {s['sheet_id']}"
    lines = ["=" * WIDTH,
             f"  TRIAGE - step 23g: blind labelling worksheet - sheet {code} ({ARM_NAME[s['arm']]})",
             ident + f"{total} items".rjust(WIDTH - len(ident) - 2),
             "=" * WIDTH,
             "",
             "  Read step23g_briefing.txt first. Write your answers into your own answer sheet",
             f"  for sheet {code}, never into this file.",
             "",
             "  The four labels, in the words of the previous round's sheet for this model",
             "  (unchanged):",
             "",
             *definitions,
             ""]
    for block in blocks:
        lines += block
    lines += ["=" * WIDTH, f"  END OF SHEET {code} - {total} items", "=" * WIDTH]
    return "\n".join(lines) + "\n"


# ===========================================================================
#  23d's definitions, taken from 23d's own worksheets (G3)
# ===========================================================================
def extract_definitions(text: str, ends: Sequence[str]) -> Tuple[Optional[List[str]], str]:
    """The label definitions of a 23d worksheet, verbatim (trailing spaces
    aside): from the line 'THE FOUR LABELS' up to the line before the first
    one that begins with one of `ends`, trailing blank lines dropped. Returns
    (None, why) unless the block defines L, I, C and X and holds nothing else
    of the old header (the "trust your eye over the numbers" advice, the old
    answer format)."""
    lines = [ln.rstrip() for ln in text.lstrip(BOM).splitlines()]
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "THE FOUR LABELS"), None)
    if start is None:
        return None, "no line 'THE FOUR LABELS'"
    end = next((j for j in range(start + 1, len(lines))
                if lines[j].strip().startswith(tuple(ends))), None)
    if end is None:
        return None, f"no line beginning {ends[0]!r} after the definitions"
    block = lines[start:end]
    while block and not block[-1].strip():
        block.pop()
    missing = [letter for letter, pat in DEF_PATTERNS if not any(pat.search(ln) for ln in block)]
    if missing:
        return None, f"no definition of {', '.join(missing)}"
    foreign = [w for w in DEF_FOREIGN if any(w.lower() in ln.lower() for ln in block)]
    if foreign:
        return None, f"the block holds {foreign[0]!r}, which is not a definition"
    if not 8 <= len(block) <= 40:
        return None, f"the block has {len(block)} lines"
    return block, ""


# ===========================================================================
#  The answer sheets: written here, parsed here and by 23g-2
# ===========================================================================
_SLOT = re.compile(r"^\s*(\d{1,3})\s*\[([^\]]*)\]\s*marks\s*\[([^\]]*)\]\s*(?:note\s*:)?\s*(.*?)\s*$",
                   re.IGNORECASE)
_SLOT_BARE = re.compile(r"^\s*(\d{1,3})\s*\[([^\]]*)\]")
_SHEET_ID = re.compile(r"^\s*sheet-id\s*:\s*(\S+)\s*$", re.IGNORECASE)
_MARK_SEP = re.compile(r"[\s,;/&+]")


def answer_template(code: str, who: str, n_items: int = PER_ARM) -> str:
    s = SHEETS[code]
    lines = [f"TRIAGE step 23g - ANSWER SHEET {code} ({ARM_NAME[s['arm']]}) - for {WHO_NAME[who]}",
             f"sheet-id: {answer_id(code, who)}",
             f"worksheet: {s['file']} ({n_items} items)",
             "",
             "Your initials: ____    Date: ____________",
             "Minutes spent (only to plan the next round): ____",
             "",
             "First [ ]: one letter, L, I, C or X.   marks [ ]: F, B, FB or nothing.",
             "The note is optional. Do not change any other line.",
             ""]
    lines += [f"{n:03d} [ ]  marks [ ]  note:" for n in range(1, n_items + 1)]
    return "\n".join(lines) + "\n"


def decode_sheet(data: bytes) -> str:
    """An answer sheet's text as saved by any editor: UTF-8 with or without a
    BOM, or UTF-16 (an older Notepad's "Unicode")."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    return data.decode("utf-8-sig", errors="replace")


def parse_marks(body: str) -> Optional[str]:
    """One item's marks as "", "F", "B" or "FB" (that order); None if anything
    but F and B is written (case, spaces and separators aside)."""
    text = _MARK_SEP.sub("", body).upper()
    if any(ch not in MARKS for ch in text):
        return None
    return "".join(m for m in MARKS if m in text)


def parse_answers(text: str, n_items: int = PER_ARM):
    """(sheet_id, {n: letter}, {n: marks}, {n: note}, [problems]) of one answer sheet.

    Strict on purpose: a letter outside its brackets, two letters, a mark
    other than F or B, an item written twice or missing are all reported,
    never guessed at. A sheet goes back to its annotator before it is sealed,
    never after."""
    sheet_ids: List[str] = []
    labels: Dict[int, str] = {}
    marks: Dict[int, str] = {}
    notes: Dict[int, str] = {}
    problems: List[str] = []
    seen: set = set()
    for line in text.lstrip(BOM).splitlines():
        m = _SHEET_ID.match(line)
        if m:
            sheet_ids.append(m.group(1))
            continue
        m = _SLOT.match(line)
        if not m:
            bare = _SLOT_BARE.match(line)
            if bare and 1 <= int(bare.group(1)) <= n_items:
                n = int(bare.group(1))
                problems.append(f"item {n:03d} appears twice" if n in seen
                                else f"item {n:03d}: its 'marks [ ]' is missing or changed")
                seen.add(n)
            continue
        n, body, mark_body, note = int(m.group(1)), m.group(2).strip().upper(), m.group(3), m.group(4)
        if not 1 <= n <= n_items:
            problems.append(f"a line for item {n}, which does not exist")
            continue
        if n in seen:
            problems.append(f"item {n:03d} appears twice")
            continue
        seen.add(n)
        notes[n] = note
        if not body:
            problems.append(f"item {n:03d} has no letter")
        elif body not in LABELS:
            problems.append(f"item {n:03d}: {ascii(body)} is not one of L I C X")
        else:
            labels[n] = body
        got = parse_marks(mark_body)
        if got is None:
            problems.append(f"item {n:03d}: marks {ascii(mark_body.strip())} - write F, B, FB "
                            f"or nothing")
        else:
            marks[n] = got
    missing = [n for n in range(1, n_items + 1) if n not in seen]
    if missing:
        problems.append(f"{len(missing)} item line(s) missing: "
                        + ", ".join(f"{n:03d}" for n in missing[:12])
                        + (" ..." if len(missing) > 12 else ""))
    if len(set(sheet_ids)) != 1:
        problems.append("no 'sheet-id:' line" if not sheet_ids
                        else f"conflicting sheet-id lines {sheet_ids}")
    sid = sheet_ids[0] if len(set(sheet_ids)) == 1 else None
    return sid, labels, marks, notes, problems


# ===========================================================================
#  Names on a page: qids in 23f's reports, forbidden fields on a sheet
# ===========================================================================
_TOKEN = re.compile(r"[A-Za-z0-9_]+")


def tokens_of(text: str) -> set:
    return set(_TOKEN.findall(text))


def qid_in(qid: str, text: str, tokens: set) -> bool:
    """Does `qid` occur in `text` as a whole token - not inside a longer id?
    `tokens` is tokens_of(text), for speed."""
    if _TOKEN.fullmatch(qid):
        return qid in tokens
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(qid) + r"(?![A-Za-z0-9_])",
                     text) is not None


def forbidden_in(text: str, words: Sequence[str], qids: Sequence[str]) -> List[str]:
    """The forbidden fields found in `text`: any of `words` (the classifier's
    column names and mode identifiers, case aside) and any of `qids`."""
    tokens = tokens_of(text)
    low = {t.lower() for t in tokens}
    return ([w for w in words if w.lower() in low]
            + [q for q in qids if qid_in(q, text, tokens)])


# ===========================================================================
#  The draw (section 2)
# ===========================================================================
def allocate(sizes: Sequence[int], alloc: Sequence[int] = ALLOC) -> List[int]:
    """23e section 9: S1-S4 take up to their allocation, a smaller stratum
    whole; S5 takes its own allocation plus every slot S1-S4 leave unused, up
    to its size. With ALLOC this is 23f's allocate() (LOCK 4 checks it)."""
    taken = [min(int(n), int(a)) for n, a in zip(sizes[:4], alloc[:4])]
    unused = sum(int(a) for a in alloc[:4]) - sum(taken)
    taken.append(min(int(sizes[4]), int(alloc[4]) + unused))
    return taken


def draw_arm(arm: str, members: Dict[str, List[dict]],
             alloc: Sequence[int] = ALLOC) -> Tuple[List[dict], List[int]]:
    """The pre-registered draw for one arm (section 2).

    `members[s]` is stratum s's frame after rule O1. Within each stratum the
    members are sorted by (dataset, qid), and k of them are drawn with
    random.Random(SEED + 100 a + s).sample(members, k), s = 1..5. The drawn
    items - S1 first, each stratum in its sample's order - are then shuffled
    together with random.Random(SEED + 100 a + 99).shuffle, and numbered in
    that order. Returns (the items in sheet order, k per stratum)."""
    a = ARM_INDEX[arm]
    pools = {s: sorted(members[s], key=lambda r: (r["dataset"], r["qid"])) for s in STRATA}
    ks = allocate([len(pools[s]) for s in STRATA], alloc)
    drawn: List[dict] = []
    for s_i, (s, k) in enumerate(zip(STRATA, ks), 1):
        for row in random.Random(SEED + 100 * a + s_i).sample(pools[s], k):
            drawn.append(dict(arm=arm, dataset=row["dataset"], qid=row["qid"],
                              mode=row["mode"], stratum=s, size=len(pools[s]), drawn=k))
    random.Random(SEED + 100 * a + SHEET_ORDER_S).shuffle(drawn)
    return drawn, ks


# ===========================================================================
#  LOCK 1 - frozen inputs; 23f run 2's code, table and reports; 23d's text
# ===========================================================================
def run2_counts(rows: List[dict]) -> Tuple[Dict[Tuple[str, str], Dict[str, int]],
                                          Dict[str, Tuple[int, ...]]]:
    """The counts run 2 recorded, recomputed from step23f_counts.csv: per cell
    (wrong answers only, except `rows`), and the strata sizes per arm."""
    per = {}
    for cell in CELLS:
        sel = [r for r in rows if (r["arm"], r["dataset"]) == cell]
        wrong = [r for r in sel if _bool(r["correct"]) is False]
        per[cell] = dict(
            rows=len(sel), wrong=len(wrong),
            interleaving=sum(r["mode"] == "interleaving" for r in wrong),
            frozen=sum(r["frozen"] == "frozen" for r in wrong),
            frozen_untestable=sum(r["frozen"] == "frozen_untestable" for r in wrong),
            dropped=sum(r["frozen"] == "dropped" for r in wrong),
            claim=sum(r["mode"] in FLAG_MODES for r in wrong),
            weak_frozen=sum(_bool(r["weak_frozen"]) is True for r in wrong),
            chimera=sum(_bool(r["chimera"]) is True for r in wrong))
    strata = {arm: tuple(sum(1 for r in rows if r["arm"] == arm and r["stratum"] == s)
                         for s in STRATA) for arm in ARMS}
    return per, strata


def check_counts_table(ctx: Ctx, m23f, rows23: List[dict], rows18: Dict[Tuple[str, str, str], dict],
                       entries: Dict[str, str]) -> Tuple[bool, List[str]]:
    """step23f_counts.csv is not in the freeze: it must be run 2's table, row
    for row where a frozen table can say so, and count for count elsewhere."""
    lines: List[str] = []
    ok = True
    header = csv_header(ctx.p(IN_COUNTS))
    good = header == tuple(m23f.CSV_FIELDS)
    ok = ok and good
    lines.append(f"header: {len(header)} columns, {'as 23f run 2 writes it' if good else 'DIFFERS'}")
    outside = sum(1 for r in rows23 if (r.get("arm"), r.get("dataset")) not in CELLS)
    ok = ok and not outside
    if outside:
        lines.append(f"{outside} rows outside the four cells")
    per, strata = run2_counts(rows23)
    lines.append(f"{'against run 2 (2026-10-16)':<26}"
                 + "".join(f"{ARM_NAME[a] + ' ' + DS_SHORT[d]:>11}" for a, d in CELLS))
    for key, label in COUNT_ROWS:
        got = [per[c][key] for c in CELLS]
        want = [ctx.run2[c][key] for c in CELLS]
        good = got == want
        ok = ok and good
        lines.append(f"{label:<26}" + "".join(f"{v:>11,}" for v in got)
                     + ("   ok" if good else "   RECORDED " + " / ".join(f"{v:,}" for v in want)))
    for arm in ARMS:
        good = strata[arm] == tuple(ctx.run2_strata[arm])
        ok = ok and good
        lines.append(f"strata {ARM_NAME[arm]:<6} " + " / ".join(f"{v:,}" for v in strata[arm])
                     + ("   ok" if good else "   RECORDED " + " / ".join(
                         f"{v:,}" for v in ctx.run2_strata[arm])))
    # every row against step 18f (frozen): the same answers, correctness and modes
    keys23 = {(r["arm"], r["dataset"], r["qid"]) for r in rows23}
    keys18 = {k for k in rows18 if (k[0], k[1]) in CELLS}
    differ = 0
    for r in rows23:
        f = rows18.get((r["arm"], r["dataset"], r["qid"]))
        wrong = _bool(r["correct"]) is False
        if (f is None or _bool(f["correct"]) != _bool(r["correct"]) or _bool(r["correct"]) is None
                or (wrong and f["mode"] != r["mode"])):
            differ += 1
    good = not differ and keys23 == keys18 and len(keys23) == len(rows23)
    ok = ok and good
    lines.append(f"every row's answer, correctness and mode = step18f_final_modes.csv: "
                 f"{len(rows23) - differ:,} / {len(rows23):,}"
                 + ("" if keys23 == keys18 else "; the two tables hold different answers")
                 + ("   ok" if good else "   DIFFERS"))
    # the stratum column, assigned in section 9's order from the row's own flags
    bad = 0
    for r in rows23:
        if _bool(r["correct"]) is False:
            want = m23f.stratum_of(dict(frozen=r["frozen"], chimera=_bool(r["chimera"]),
                                        weak_frozen=_bool(r["weak_frozen"])))
        else:
            want = ""
        bad += int(r["stratum"] != want)
    ok = ok and not bad
    lines.append(f"the stratum column follows 23e section 9's order: "
                 f"{len(rows23) - bad:,} / {len(rows23):,}" + ("   ok" if not bad else "   DIFFERS"))
    frame = [r for r in rows23 if _bool(r["correct"]) is False]
    lost = sum(1 for r in frame
               if f"{m23f.TRAJ_SUBDIR[(r['arm'], r['dataset'])]}/{r['qid']}.npz" not in entries)
    ok = ok and not lost and bool(frame)
    lines.append(f"every wrong answer has a frozen trajectory: {len(frame) - lost:,} / {len(frame):,}"
                 + ("   ok" if not lost else "   MISSING"))
    return ok, lines


def read_reports(ctx: Ctx) -> Tuple[List[str], Dict[str, Tuple[str, set]], List[str]]:
    """23f's two reports - the pages Ankur read. Each must be a complete run's,
    and must contain every example its own JSON lists (so the scan below reads
    the real pages, not a stub). Returns (problems, {report: (text, tokens)},
    lines)."""
    problems: List[str] = []
    texts: Dict[str, Tuple[str, set]] = {}
    lines: List[str] = []
    for name, rep, js, complete in REPORTS:
        rp, jp = ctx.p(rep), ctx.p(js)
        if not rp.is_file():
            problems.append(f"{rep}: missing")
            continue
        text = rp.read_text(encoding="utf-8", errors="replace")
        tokens = tokens_of(text)
        texts[rep] = (text, tokens)
        if complete not in text:
            problems.append(f"{rep}: not a complete run's report ('{complete}' is missing)")
        if not jp.is_file():
            problems.append(f"{js}: missing")
            continue
        try:
            examples = json.loads(jp.read_text(encoding="utf-8"))["examples"]
            listed = [str(v).split("/")[-1] for vals in examples.values() for v in vals]
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            problems.append(f"{js}: no list of examples ({type(exc).__name__})")
            continue
        absent = [q for q in listed if not qid_in(q, text, tokens)]
        if absent or not listed:
            problems.append(f"{rep}: {len(absent)} of the {len(listed)} examples "
                            f"{Path(js).name} lists are not in it")
        lines.append(f"{name}: {Path(rep).name}, complete; all {len(listed)} examples "
                     f"{Path(js).name} lists are in it")
    return problems, texts, lines


def lock1(ctx: Ctx) -> Tuple[bool, dict]:
    rule("-")
    say("  LOCK 1 - frozen inputs; 23f run 2's code, table and reports; 23d's definitions")
    rule("-")
    st: Dict[str, object] = {}
    path = ctx.manifest or freeze.MANIFEST_PATH
    if not Path(path).is_file():
        say(f"    no freeze manifest at {path} (step 23c writes it)")
        say("    FAIL")
        say("")
        return False, st
    manifest = freeze.load_manifest(path)

    # (a) the two step scripts this step imports, as shipped
    ok = True
    for rel, want in ctx.pinned.items():
        got = content_sha(ctx.p(rel))
        good = got == want
        ok = ok and good
        say(f"    {rel:<28} {'as shipped' if good else 'NOT AS SHIPPED':<15}"
            f"content sha256 {(got or 'missing')[:12]}... (pinned {want[:12]}...)")
    if not ok:
        say("    FAIL")
        say("")
        return False, st
    m23f = load_script(ctx.p(SCRIPT_23F), "s23f")
    p23 = load_script(ctx.p(SCRIPT_23D1), "s23d1")
    st.update(m23f=m23f, p23=p23)

    # (b) the frozen tables, 23d's worksheets and keys, the data/raw caches
    records = {**manifest["outputs"], **manifest["raw_caches"]}
    names = list(FROZEN_INPUTS) + sorted(manifest["raw_caches"])
    problems = freeze.verify_files(records, ctx.root, names)
    for name, why in problems:
        say(f"    {name}: {why}")
    n_raw = len(manifest["raw_caches"])
    say(f"    step 18f's table, 23d's two worksheets and two keys, and {n_raw} data/raw "
        f"cache{'s' if n_raw != 1 else ''}: {'match the freeze' if not problems else 'DIFFER'}")

    # (c) the frozen trajectory list (each drawn file is hashed against it in LOCK 3)
    info = manifest["trajectories"]
    list_path = ctx.p(info["list"])
    entries: Dict[str, str] = {}
    if not list_path.is_file():
        problems.append((info["list"], "missing"))
        say(f"    {info['list']}: missing")
    elif freeze.sha256_file(list_path)[0] != info["list_sha256"]:
        problems.append((info["list"], "changed"))
        say(f"    {info['list']}: the frozen trajectory list itself changed")
    else:
        entries = {e["path"]: e["sha256"] for e in freeze.read_trajectory_list(list_path)}
        say(f"    the frozen trajectory list: {len(entries):,} files, as frozen")
    if problems:
        say("    FAIL")
        say("")
        return False, st

    # (d) the certified config, and the code: the frozen code extended exactly
    #     as 23f run 2 planned, each addition the reviewed run-2 version
    cfg_bad = [f"{k} = {getattr(config, k, None)!r}, certified {v!r}"
               for k, v in m23f.CONFIG_EXPECTED.items() if getattr(config, k, None) != v]
    for line in cfg_bad:
        say(f"    config: {line}")
    say(f"    config: seed and decoder {'as certified' if not cfg_bad else 'DIFFER'}")
    say("    code against the step-23c freeze (object by object; 23f run 2's check):")
    code_ok, lines, _report = m23f.check_code(manifest, ctx)
    for line in lines:
        say("      " + line)
    say("    the planned additions against the reviewed run-2 versions:")
    added_ok, lines = m23f.check_added(ctx)
    for line in lines:
        say("      " + line)
    ok = not cfg_bad and code_ok and added_ok

    # (e) step23f_counts.csv - the frame and the strata
    say(f"    {Path(IN_COUNTS).name} (23f run 2; not in the freeze):")
    rows23: List[dict] = []
    rows18: Dict[Tuple[str, str, str], dict] = {}
    if not ctx.p(IN_COUNTS).is_file():
        say(f"      {IN_COUNTS}: missing")
        ok = False
    else:
        rows23 = read_csv(ctx.p(IN_COUNTS))
        for r in read_csv(ctx.p(IN_MODES)):
            rows18[(r["arm"], r["dataset"], r["qid"])] = r
        table_ok, lines = check_counts_table(ctx, m23f, rows23, rows18, entries)
        for line in lines:
            say("      " + line)
        ok = ok and table_ok

    # (f) 23f's two reports
    rproblems, reports, lines = read_reports(ctx)
    say("    23f's reports (an item whose qid is in either is marked in the key):")
    for line in lines:
        say("      " + line)
    for line in rproblems:
        say("      " + line)
    ok = ok and not rproblems

    # (g) 23d's label definitions, from 23d's own worksheets (G3)
    say("    23d's label definitions (G3: used unchanged):")
    defs: Dict[str, List[str]] = {}
    for code, s in SHEETS.items():
        block, why = extract_definitions(ctx.p(s["source"]).read_text(encoding="utf-8"),
                                         s["ends"])
        if block is None:
            ok = False
            say(f"      sheet {code} ({s['source']}): NOT FOUND - {why}")
            continue
        defs[code] = block
        same = tuple(block) == DEFS_TRANSCRIBED[s["arm"]]
        say(f"      sheet {code}: {len(block)} lines from {Path(s['source']).name}; the "
            f"generator's text: {'identical' if same else 'DIFFERS (the worksheet text is used)'}")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    st.update(manifest=manifest, entries=entries, rows23=rows23, rows18=rows18,
              reports=reports, defs=defs,
              words=sorted({c for c in (*csv_header(ctx.p(IN_COUNTS)), *csv_header(ctx.p(IN_MODES)))
                            if "_" in c} | {"locked_in"}) if ok else [])
    return ok, st


# ===========================================================================
#  LOCK 2 - the draw
# ===========================================================================
def lock2(ctx: Ctx, st: dict) -> Tuple[bool, dict]:
    rule("-")
    say("  LOCK 2 - the draw (section 2)")
    rule("-")
    m23f = st["m23f"]
    (seed, n, k), want = REF_SAMPLE
    ref_ok = random.Random(seed).sample(list(range(n)), k)[:len(want)] == want
    (seed, n), want = REF_SHUFFLE
    order = list(range(n))
    random.Random(seed).shuffle(order)
    ref_ok = ref_ok and order == want
    say(f"    the standard library's sample and shuffle give their reference sequences "
        f"(Python 3.11 and 3.13): {'yes' if ref_ok else 'NO'}")
    ok = ref_ok

    # rule O1: the answers on 23d's worksheet for the same arm
    on_23d: Dict[str, set] = {}
    for code, s in SHEETS.items():
        rows = read_csv(ctx.p(s["key"]))
        pairs = {(r.get("dataset", ""), r.get("qid", "")) for r in rows}
        good = (len(rows) == N_23D == len(pairs)
                and sorted(_int(r.get("n")) or 0 for r in rows) == list(range(1, N_23D + 1))
                and all(d and q for d, q in pairs))
        ok = ok and good
        on_23d[s["arm"]] = pairs
        say(f"    23d's sheet {code} ({Path(s['key']).name}): {len(rows)} items"
            f"{'' if good else ' - NOT 60 distinct (dataset, qid) items numbered 1-60'}")

    plan: Dict[str, dict] = {}
    for arm in ARMS:
        frame = [r for r in st["rows23"]
                 if r["arm"] == arm and _bool(r["correct"]) is False and r["stratum"]]
        kept = [r for r in frame if (r["dataset"], r["qid"]) not in on_23d[arm]]
        members = {s: [r for r in kept if r["stratum"] == s] for s in STRATA}
        before = [sum(r["stratum"] == s for r in frame) for s in STRATA]
        sizes = [len(members[s]) for s in STRATA]
        drawn, ks = draw_arm(arm, members, ctx.alloc)
        again, ks_again = draw_arm(arm, members, ctx.alloc)
        ids = [(d["dataset"], d["qid"]) for d in drawn]
        checks = dict(
            reproducible=ids == [(d["dataset"], d["qid"]) for d in again] and ks == ks_again,
            s1_whole=ks[0] == sizes[0],
            total=len(drawn) == sum(ks) == ctx.per_arm,
            distinct=len(set(ids)) == len(ids),
            o1=not any(i in on_23d[arm] for i in ids),
            strata=all(Counter(d["stratum"] for d in drawn)[s] == k for s, k in zip(STRATA, ks)),
            as_23f=(tuple(ctx.alloc) != ALLOC) or allocate(sizes) == list(m23f.allocate(sizes)))
        ok = ok and all(checks.values())
        plan[arm] = dict(drawn=drawn, ks=ks, sizes=sizes, before=before,
                         frame_before=len(frame), frame=len(kept), checks=checks)
    # From here on no report line may name a drawn item (say() redacts them).
    _hidden.update(d["qid"] for arm in ARMS for d in plan[arm]["drawn"])
    say("")
    say(f"    {'arm':<6} {'stratum':<34}{'before O1':>10}{'O1':>6}{'frame':>8}{'drawn':>7}"
        f"{'p':>9}")
    for arm in ARMS:
        x = plan[arm]
        before, sizes, ks, drawn = x["before"], x["sizes"], x["ks"], x["drawn"]
        for s_i, s in enumerate(STRATA):
            p = f"{ks[s_i] / sizes[s_i]:.4f}" if sizes[s_i] else "-"
            say(f"    {ARM_NAME[arm]:<6} {s + ' ' + STRATUM_TEXT[s]:<34}{before[s_i]:>10,}"
                f"{before[s_i] - sizes[s_i]:>6,}{sizes[s_i]:>8,}{ks[s_i]:>7,}{p:>9}")
        say(f"    {ARM_NAME[arm]:<6} {'all':<34}{x['frame_before']:>10,}"
            f"{x['frame_before'] - x['frame']:>6,}{x['frame']:>8,}{len(drawn):>7,}")
        bad = [name for name, good in x["checks"].items() if not good]
        if bad:
            say(f"    {ARM_NAME[arm]}: FAILED - {', '.join(bad)}")
    say("    (O1 = answers already on 23d's worksheet for the same arm, removed before the")
    say("    draw; p = drawn / frame, the inclusion probability; the design weight is 1 / p)")
    say("")
    say("    S1 is taken whole; each arm has its allocation's items, every one distinct and")
    say("    none removed by O1; the draw reproduces from its seeds: "
        + ("yes" if ok else "NO"))
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, plan


# ===========================================================================
#  LOCK 3 - every item
# ===========================================================================
ITEM_CHECKS = (
    ("frozen", "trajectory = the frozen file"),
    ("read", "trajectory read"),
    ("record", "record (question, golds) found"),
    ("modes", "step 18f: wrong, the same mode"),
    ("decoder", "decoder 64/64/32 (A), 64/64/64 (B)"),
    ("rounds", "64 rounds, r00-r63"),
    ("rebuilt", "final answer rebuilt"),
    ("gate", "gate 2 (M3) recomputed = 18f"),
    ("forbidden", "no forbidden field, no qid"),
)


def lock3(ctx: Ctx, st: dict, plan: dict) -> Tuple[bool, Dict[str, str], dict]:
    rule("-")
    say("  LOCK 3 - every item: the frozen trajectory, its answer, gate 2, the sheet")
    rule("-")
    m23f, entries, rows18, words = st["m23f"], st["entries"], st["rows18"], st["words"]
    records = {}
    for ds in DATASETS:
        say(f"    rebuilding the {ds} records (questions and golds)...")
        records[ds] = (ctx.records or m23f.phasec_records)(ds)
    all_qids = sorted({d["qid"] for arm in ARMS for d in plan[arm]["drawn"]})
    tally = {name: {code: [0, 0, []] for code in SHEETS} for name, _l in ITEM_CHECKS}
    sheets: Dict[str, str] = {}
    stats: Dict[str, dict] = {}
    for code, s in SHEETS.items():
        arm = s["arm"]
        say(f"    loading the {ARM_NAME[arm]} tokenizer (no model)...")
        tok = (ctx.tokenizer or m23f.hf_tokenizer)(arm)
        items = plan[arm]["drawn"]
        paths = [ctx.p(m23f.TRAJ_SUBDIR[(arm, it["dataset"])]) / f"{it['qid']}.npz" for it in items]
        hashed = freeze.hash_files([p for p in paths if p.is_file()])
        blocks: List[List[str]] = []
        marked_lines = 0
        for n, (it, path) in enumerate(zip(items, paths), 1):
            def add(name: str, bad: bool) -> None:
                t = tally[name][code]
                t[0] += int(bool(bad))
                t[1] += 1
                if bad and len(t[2]) < 6:
                    t[2].append(n)
            want = entries.get(freeze.rel(path, ctx.root))
            add("frozen", want is None or path not in hashed or hashed[path][0] != want)
            status, traj = m23f.load_traj(path)
            add("read", status != "ok")
            rec = records[it["dataset"]].get(it["qid"])
            add("record", rec is None)
            row18 = rows18.get((arm, it["dataset"], it["qid"]))
            add("modes", row18 is None or _bool(row18["correct"]) is not False
                or row18["mode"] != it["mode"])
            if status != "ok" or rec is None or row18 is None:
                blocks.append([])
                continue
            pred, final = traj.pred_ids, traj.final_ids
            add("decoder", (int(traj.gen_length), int(traj.steps), int(traj.block_length))
                != tuple(m23f.DECODER[arm]))
            add("rounds", int(traj.steps) != ROUNDS or int(pred.shape[0]) != ROUNDS)
            add("rebuilt", not np.array_equal(traj.reconstruct_final(), final))
            question, golds = rec
            texts = gm.shadow_texts(pred, int(traj.eos_id), int(traj.mask_id), tok)
            answer = gm.final_answer(final, tok)
            tg = gm.targets(list(golds), "M3")
            gr, fm = gm.first_round(texts, tg), gm.answer_matches(answer, tg)
            add("gate", not (gr == _int(row18["gold_round"])
                             and bool(tg) == _bool(row18["gold_testable"])
                             and fm == _bool(row18["lenient_correct"])
                             and (gr >= 0 and not fm) == _bool(row18["gold_ever"])))
            block = render_item(n, len(items), it["dataset"], question, list(golds), answer,
                                texts)
            add("forbidden", bool(forbidden_in("\n".join(block), words, all_qids)))
            marked_lines += sum(1 for ln in block if ln.endswith(MARK))
            blocks.append(block)
        sheets[code] = render_sheet(code, len(items), st["defs"][code], blocks)
        text = sheets[code]
        widths = [len(ln) for ln in text.splitlines()]
        stats[code] = dict(items=len(items), lines=len(widths), widest=max(widths),
                           marked_lines=marked_lines,
                           item_heads=sum(1 for ln in text.splitlines()
                                          if re.match(r"^  ITEM \d{3} / \d{3}", ln)),
                           sheet_forbidden=len(forbidden_in(text, words, all_qids)))
    say("")
    say(f"    {'check (failures / items)':<38}" + "".join(f"{'sheet ' + c:>12}" for c in SHEETS))
    ok = True
    for name, label in ITEM_CHECKS:
        cells = []
        for code in SHEETS:
            fails, of, _first = tally[name][code]
            ok = ok and fails == 0 and of == len(plan[SHEETS[code]["arm"]]["drawn"])
            cells.append(f"{fails}/{of}")
        say(f"    {label:<38}" + "".join(f"{c:>12}" for c in cells))
        for code in SHEETS:
            first = tally[name][code][2]
            if first:
                say(f"      sheet {code}, item(s) " + ", ".join(f"{n:03d}" for n in first))
    for code in SHEETS:
        s = stats[code]
        good = (s["widest"] <= WIDTH and s["sheet_forbidden"] == 0
                and s["item_heads"] == s["items"])
        ok = ok and good
        say(f"    sheet {code}: {s['items']} items, {s['lines']:,} lines, the widest "
            f"{s['widest']} (at most {WIDTH}); no forbidden field or qid anywhere: "
            f"{'yes' if s['sheet_forbidden'] == 0 else 'NO'}")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, sheets, dict(stats=stats, records=records, all_qids=all_qids)


# ===========================================================================
#  LOCK 4 - known answers: the marker, the layout, the answer sheets, the draw
# ===========================================================================
def _synthetic_23d_sheet(arm: str, n_items: int = 3) -> str:
    """A text shaped like 23d's worksheet for `arm` (its header as the
    generator wrote it, then items), for the definitions' known answers and
    for --test's synthetic repo."""
    if arm == "llada":
        head = ["=" * 78, "  TRIAGE - Step 10c: BLIND failure-mode labelling worksheet",
                "  2026-09-22 18:40:12", "=" * 78, "", "HOW TO USE THIS", "---------------",
                "60 wrong answers, in random order.", "", *DEFS_TRANSCRIBED["llada"], "",
                "Trust your eye over the numbers. If a trace looks locked-in, write L,",
                "whatever the statistics next to it say.", "", "=" * 78]
        items = [ln for n in range(1, n_items + 1)
                 for ln in ("", f"--- {n:02d} / 60 " + "-" * 56, "  dataset : triviaqa",
                            f"  Q       : synthetic question {n}", "",
                            "  YOUR LABEL  [ ]      (L / I / C / X)")]
    else:
        head = ["=" * 92, "  TRIAGE - Step 18: Dream failure-mode labelling worksheet",
                "=" * 92, "", *DEFS_TRANSCRIBED["dream"], "",
                "  Send back one line of 60 labels, in order, separated by spaces:",
                "      L C C X I C L ...", "",
                "  The classifier's verdicts are NOT in this file, deliberately.", ""]
        items = [ln for n in range(1, n_items + 1)
                 for ln in ("=" * 92, f"  #{n:<4} [hotpotqa]", "", "  TRACE",
                            "    r00-r63    | answer", "", "  label?  ____", "")]
    return "\n".join(head + items) + "\n"


def known_answers(m23f, p23) -> List[Tuple[str, bool]]:
    """LOCK 4: this step's own functions on cases checked by hand."""
    out: List[Tuple[str, bool]] = []

    def check(name: str, good) -> None:
        out.append((name, bool(good)))

    nl = NEWLINE_SHOWN
    # --- the marker (G1) ---------------------------------------------------
    check('marker: a three-character gold ("924") is marked; gate 2\'s M0 never tested it',
          is_marked("Flight 924 landed in Rome.", marker_targets(["924"]))
          and not gm.targets(["924"], "M0"))
    check("marker: case and articles do not matter (gate 2's normalisation)",
          is_marked("THE BEATLES played", marker_targets(["The Beatles"]))
          and is_marked("a beatles song", marker_targets(["Beatles, The"])))
    check("marker: the alias is word-bounded ('Paris' is not in 'Parisian')",
          not is_marked("A Parisian cafe", marker_targets(["Paris"]))
          and is_marked("Paris, France.", marker_targets(["Paris"])))
    check("marker: punctuation reads as a space on both sides ('U.S.A.')",
          is_marked("born in the U.S.A. in 1950", marker_targets(["USA", "U.S.A."]))
          and is_marked("1,000 men", marker_targets(["1000", "1,000"])))
    check("marker: a stop-answer gold (yes, no, true, false, none, both, all) is never marked",
          marker_targets(["yes", "No.", "TRUE", "none", "Both", "all", "false"]) == []
          and not is_marked("yes, no, all of them", marker_targets(["Yes"])))
    check("marker: any one alias marks the line",
          is_marked("It was Nelson Mandela.", marker_targets(["Jacob Zuma", "Mandela"])))
    long_line = "word " * 30 + "Canberra is the answer."
    lines = trace_lines("r00-r63", display_text(long_line), is_marked(long_line,
                                                                       marker_targets(["Canberra"])))
    check("marker: read on the full line - a gold past 23d's 66-character cut is marked and shown",
          len(long_line) > 140 and lines[-1].endswith(MARK)
          and "Canberra" in " ".join(lines) and all(len(ln) <= WIDTH for ln in lines))
    check("marker: plain text search, not gate 2's M3 (words apart do not mark)",
          not is_marked("Denise wrote it; Levertov edited it", marker_targets(["Denise Levertov"]))
          and gm.first_round(["Denise wrote it; Levertov edited it"],
                             gm.targets(["Denise Levertov"], "M3")) == 0)
    # --- the layout --------------------------------------------------------
    check("layout: a line break is shown as backslash-n; other whitespace as one space",
          display_text("Paris\n\nFrance  \t now ") == f"Paris {nl} {nl} France now"
          and display_text("a\r\nb") == f"a {nl} b")
    check("layout: an invisible control or format character is shown, not dropped",
          display_text("a" + chr(7) + "b" + chr(0x200B) + "c") == "a<U+0007>b<U+200B>c"
          and display_text("Zo" + chr(0xEB)) == "Zo" + chr(0xEB))
    longword = "x" * 230
    text = " ".join(["alpha", longword, "beta"] * 3 + ["gamma"] * 40)
    lines = trace_lines("r10-r20", text, False)
    kept = "".join(ln[len("    r10-r20 | "):].replace(" ", "") for ln in lines)
    check("layout: no line is cut - every character kept, in order, in lines of at most "
          f"{WIDTH}",
          kept == text.replace(" ", "") and all(len(ln) <= WIDTH for ln in lines)
          and len(lines) > 3)
    lines_m = trace_lines("r05", "The capital is Canberra.", True)
    lines_u = trace_lines("r05", "The capital is Sydney.", False)
    check("layout: a marked line ends in '<-- GOLD' at a fixed column; others have no tail",
          len(lines_m) == 1 and len(lines_m[0]) == WIDTH and lines_m[0].endswith(MARK)
          and lines_u == ["    r05     | The capital is Sydney."])
    tg = marker_targets(["Paris"])
    check("layout: rounds merge only when the text shown and the marker are the same",
          trace_runs(["", " ", "Paris", "Paris ", "Rome", "Milan", "Paris", "The Paris"], tg)
          == [(0, 1, EMPTY, False), (2, 3, "Paris", True), (4, 4, "Rome", False),
              (5, 5, "Milan", False), (6, 6, "Paris", True), (7, 7, "The Paris", True)])
    check("layout: round labels r00-r63 and r07",
          round_label(0, 63) == "r00-r63" and round_label(7, 7) == "r07")
    block = render_item(7, 120, "triviaqa", "What is the capital of Australia?",
                        ["Canberra", "Canberra, ACT"], "The capital is Canberra city.",
                        ["The capital is Canberra."] * ROUNDS)
    trace_at, last_at = block.index(TRACE_HEAD), block.index(LAST_HEAD)
    check("layout: the item shows its number, dataset, question, every alias and the answer",
          block[1].startswith("  ITEM 007 / 120") and block[1].endswith("TriviaQA")
          and "QUESTION      What is the capital of Australia?" in block[3]
          and block[4] == "  GOLD          Canberra | Canberra, ACT"
          and block[5] == "  FINAL ANSWER  The capital is Canberra city.")
    check("layout: the final answer is never marked, even when it holds a gold",
          not block[5].endswith(MARK))
    check("layout: 64 unchanged rounds are one trace line, r00-r63; r61-r63 are printed again",
          block[trace_at + 1].startswith("    r00-r63 | ") and block[trace_at + 1].endswith(MARK)
          and block[trace_at + 2] == ""
          and [ln[4:7] for ln in block[last_at + 1:last_at + 4]] == ["r61", "r62", "r63"]
          and all(ln.endswith(MARK) for ln in block[last_at + 1:last_at + 4])
          and block[-1] == "" and len(block) == last_at + 5)
    huge = render_item(1, 120, "hotpotqa", "Q " * 300, ["alias " * 40, "b"], "A " * 200,
                       ["word " * 90] * ROUNDS)
    check("layout: a long question, gold list and answer wrap within the width too",
          all(len(ln) <= WIDTH for ln in huge) and sum(ln.startswith("               ")
                                                       for ln in huge) > 10)
    # --- the answer sheets ------------------------------------------------
    good = True
    for code, who in ANSWER_SHEETS:
        sid, labs, marks, _notes, probs = parse_answers(answer_template(code, who, 12), 12)
        good = good and sid == answer_id(code, who) and not labs and len(probs) == 12 \
            and all("no letter" in p for p in probs) and set(marks.values()) <= {""}
    check("answer sheets: each empty sheet parses as its own id and 12 empty items", good
          and len({answer_id(c, w) for c, w in ANSWER_SHEETS}) == 4)
    filled = answer_template("A", "labmate", 6)
    for n, (lab, mk) in enumerate((("l", "f b"), (" I ", "BF"), ("C", ""), ("x", "F"),
                                   ("L", " b "), ("C", "F,B")), 1):
        filled = filled.replace(f"{n:03d} [ ]  marks [ ]", f"{n:03d} [{lab}]  marks [{mk}]", 1)
    sid, labs, marks, _n, probs = parse_answers(BOM + filled.replace("\n", "\r\n"), 6)
    sid16, labs16, marks16, _n, probs16 = parse_answers(
        decode_sheet(filled.replace("\n", "\r\n").encode("utf-16")), 6)
    check("answer sheets: a filled sheet (BOM, CRLF, lower case, spaces, separators; UTF-8 or"
          " UTF-16) parses",
          sid == sid16 == "23g-A-llada-labmate" and not probs and not probs16
          and [labs[n] for n in range(1, 7)] == ["L", "I", "C", "X", "L", "C"]
          and [marks[n] for n in range(1, 7)] == ["FB", "FB", "", "F", "B", "FB"]
          and (labs16, marks16) == (labs, marks))
    caught = []
    for broken, needle in ((filled.replace("002 [ I ]", "002 [IC]", 1), "item 002"),
                           (filled.replace("003 [C]", "003 [Z]", 1), "item 003"),
                           (filled.replace("marks [F]", "marks [X]", 1), "item 004"),
                           (filled.replace("005 [L]  marks [ b ]", "005 [L]", 1),
                            "item 005: its 'marks"),
                           (filled + "006 [C]  marks []  note:\n", "twice"),
                           (filled.replace("sheet-id: 23g-A-llada-labmate\n", "", 1), "sheet-id"),
                           (filled.replace("001 [l]", "001 l", 1), "missing: 001")):
        _s, _l, _m, _n, probs = parse_answers(broken, 6)
        caught.append(any(needle in p for p in probs))
    check("answer sheets: two letters, a letter or mark not allowed, a lost 'marks [ ]', an "
          "item twice, a missing id or item - each caught", all(caught))
    # --- the draw ----------------------------------------------------------
    rng = random.Random(7)
    vectors = [[rng.randint(0, 40) for _ in range(4)] + [rng.randint(0, 300)] for _ in range(200)]
    check("draw: the allocation is 23f's (23e section 9), on 200 random strata sizes",
          all(allocate(v) == list(m23f.allocate(v)) for v in vectors))
    check("draw: run 2's strata give LLaDA 1/15/15/15/74 and Dream 6/15/15/15/69 (before O1)",
          allocate(RUN2_STRATA["llada"]) == [1, 15, 15, 15, 74]
          and allocate(RUN2_STRATA["dream"]) == [6, 15, 15, 15, 69])
    members = {s: [dict(dataset=ds, qid=f"{s.lower()}_{ds[:2]}_{i:03d}", mode="locked_in")
                   for ds in ("triviaqa", "hotpotqa") for i in range(size)]
               for s, size in zip(STRATA, (2, 20, 3, 9, 200))}
    drawn, ks = draw_arm("dream", members, (25, 15, 15, 15, 50))
    expect = []
    for s_i, (s, k) in enumerate(zip(STRATA, (4, 15, 6, 15, 80)), 1):
        pool = sorted(members[s], key=lambda r: (r["dataset"], r["qid"]))
        expect += [(s, r["qid"]) for r in random.Random(SEED + 100 + s_i).sample(pool, k)]
    random.Random(SEED + 100 + SHEET_ORDER_S).shuffle(expect)
    check("draw: sorted members, Random(seed + 100 a + s).sample, then Random(seed + 100 a "
          "+ 99).shuffle",
          ks == [4, 15, 6, 15, 80] and [(d["stratum"], d["qid"]) for d in drawn] == expect
          and all(d["size"] == len(members[d["stratum"]]) for d in drawn))
    # --- the fixed texts ----------------------------------------------------
    check("briefing: 23d's order to decide in, verbatim from the shipped 23d-1 script",
          ORDER_23D in p23.BRIEFING and ORDER_23D in BRIEFING
          and ORDER_23D.startswith("THE ORDER TO DECIDE IN (both sheets)"))
    check("briefing: ASCII, names no worksheet item, shows the line break as on the sheets",
          BRIEFING.isascii() and not re.search(r"#\d|\bITEM \d", BRIEFING)
          and f"{nl} inside a line" in BRIEFING and "[NL]" not in BRIEFING)
    for arm, code in (("llada", "A"), ("dream", "B")):
        block, why = extract_definitions(_synthetic_23d_sheet(arm), SHEETS[code]["ends"])
        check(f"definitions: taken from a 23d-shaped sheet {code} exactly, up to "
              f"'{SHEETS[code]['ends'][0]}'", block is not None
              and tuple(block) == DEFS_TRANSCRIBED[arm])
    no_end = _synthetic_23d_sheet("dream").replace("Send back", "Return", 1)
    no_x = _synthetic_23d_sheet("llada").replace("X = NEITHER", "X - NEITHER", 1)
    late_end = no_end.replace("deliberately.", "deliberately.\n  Send back nothing.", 1)
    check("definitions: refused without the line that ends them, without one of the four, or"
          " holding the old header's text",
          extract_definitions(no_end, SHEETS["B"]["ends"])[0] is None
          and extract_definitions(no_x, SHEETS["A"]["ends"])[0] is None
          and extract_definitions(late_end, SHEETS["B"]["ends"])[0] is None
          and "verdicts" in extract_definitions(late_end, SHEETS["B"]["ends"])[1])
    page = "  1. TQA qw_3011   interleaving\n  span: data/x/5a8b57f25542995d1e6f1371.npz"
    toks = tokens_of(page)
    check("23f's reports: a qid is found as a whole token, never inside a longer id",
          qid_in("qw_3011", page, toks) and qid_in("5a8b57f25542995d1e6f1371", page, toks)
          and not qid_in("qw_301", page, toks) and not qid_in("w_3011", page, toks)
          and qid_in("odd-id.7", "see odd-id.7 here", tokens_of("see odd-id.7 here"))
          and not qid_in("odd-id.7", "see odd-id.70", tokens_of("see odd-id.70")))
    words = sorted({c for c in m23f.CSV_FIELDS if "_" in c} | {"locked_in"})
    check("forbidden fields: a column name (any case) and a qid are found; 23d's definitions "
          "and the sheet header hold none",
          forbidden_in("x LATE_REGRET y", words, []) == ["late_regret"]
          and forbidden_in("asked qw_3011.", [], ["qw_3011"]) == ["qw_3011"]
          and not forbidden_in(render_sheet("A", 1, DEFS_TRANSCRIBED["llada"], [])
                               + render_sheet("B", 1, DEFS_TRANSCRIBED["dream"], []),
                               words, ["qw_3011"]))
    return out


def lock4(st: dict) -> Tuple[bool, dict]:
    rule("-")
    say("  LOCK 4 - known answers: the marker, the layout, the answer sheets, the draw")
    rule("-")
    try:
        checks = known_answers(st["m23f"], st["p23"])
    except Exception as exc:                              # a function that no longer runs
        checks = [(f"the known answers could not run ({type(exc).__name__}: {exc})", False)]
    for name, good in checks:
        if not good:
            say(f"    FAIL  {name}")
    ok = all(good for _n, good in checks) and bool(checks)
    say(f"    {sum(good for _n, good in checks)} / {len(checks)} known answers reproduced")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, dict(reproduced=sum(good for _n, good in checks), of=len(checks))


# ===========================================================================
#  BUILD
# ===========================================================================
KEY_FIELDS = ("sheet", "item", "arm", "dataset", "qid", "stratum", "stratum_size",
              "stratum_drawn", "weight", "in_23f_reports")


def key_bytes(plan: dict, printed: Dict[Tuple[str, str], bool]) -> bytes:
    """The item key, one row per sheet item: the draw's design (stratum, its
    size N after O1, its draw k, the weight N / k) and whether the item's qid
    appears in 23f's reports. Volume only."""
    import io
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=KEY_FIELDS, lineterminator="\n")
    writer.writeheader()
    for code, s in SHEETS.items():
        for n, it in enumerate(plan[s["arm"]]["drawn"], 1):
            writer.writerow(dict(sheet=code, item=n, arm=it["arm"], dataset=it["dataset"],
                                 qid=it["qid"], stratum=it["stratum"], stratum_size=it["size"],
                                 stratum_drawn=it["drawn"], weight=repr(it["size"] / it["drawn"]),
                                 in_23f_reports=printed[(it["arm"], it["qid"])]))
    return buf.getvalue().encode("utf-8")


def packet_index(staged: Dict[str, bytes], script_sha: str) -> bytes:
    lines = ["TRIAGE step 23g - packet index",
             f"written by scripts/step23g_packet.py, content sha256 {script_sha}",
             f"pre-registration: {PREREG}",
             "The labmate receives the briefing, the two worksheets and the labmate's two answer",
             "sheets. Ankur uses the same briefing and worksheets and his own two answer sheets.",
             "This index stays with Ankur.",
             "",
             f"{'file':<40} {'bytes':>9}  sha256"]
    for name in PACKET_FILES:
        lines.append(f"{name:<40} {len(staged[name]):>9,}  {sha256_bytes(staged[name])}")
    return ("\n".join(lines) + "\n").encode("utf-8")


_INDEX_ROW = re.compile(r"^(step23g_\S+)\s+([\d,]+)\s+([0-9a-f]{64})\s*$")


def build(ctx: Ctx) -> int:
    _lines.clear()
    _hidden.clear()
    t0 = time.time()
    rule()
    say(f"  TRIAGE - Step {STEP}: the draw and the packet for the blind labelling round")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    rule()
    say("")
    say(f"  Pre-registration: {PREREG} (approved 2026-10-19).")
    say("  Frame: the wrong answers on TriviaQA and HotpotQA in step23f_counts.csv, less")
    say(f"  those already on 23d's worksheets (rule O1). {ctx.per_arm} items per arm.")
    say("  This report names no item: no qid, and no item's stratum.")
    say("")

    ok1, st = lock1(ctx)
    if not ok1:
        return stop(ctx, "LOCK 1")
    ok2, plan = lock2(ctx, st)
    if not ok2:
        return stop(ctx, "LOCK 2")
    ok3, sheets, info3 = lock3(ctx, st, plan)
    if not ok3:
        return stop(ctx, "LOCK 3")
    ok4, info4 = lock4(st)
    if not ok4:
        return stop(ctx, "LOCK 4")

    # Which drawn items did Ankur's reading of 23f expose (section 5.5)? An item
    # whose qid appears in either report - for either arm: its question and gold
    # were on the page.
    printed = {(it["arm"], it["qid"]): any(qid_in(it["qid"], text, tokens)
                                           for text, tokens in st["reports"].values())
               for arm in ARMS for it in plan[arm]["drawn"]}

    # --- stage everything; nothing is written unless all of it can be ----------
    rule("-")
    say("  WRITTEN - once: a rerun must reproduce every byte, and never replaces one")
    rule("-")
    script_sha = content_sha(Path(__file__))
    staged: Dict[str, bytes] = {BRIEFING_NAME: BRIEFING.encode("utf-8")}
    for code, s in SHEETS.items():
        staged[s["file"]] = sheets[code].encode("utf-8")
    for code, who in ANSWER_SHEETS:
        staged[answer_name(code, who)] = answer_template(code, who, ctx.per_arm).encode("utf-8")
    index = packet_index(staged, script_sha)
    key = key_bytes(plan, printed)
    draw = dict(
        step=STEP, preregistration=PREREG, script_content_sha256=script_sha,
        python=platform.python_version(), seed=SEED,
        draw=("per arm a (LLaDA 0, Dream 1) and stratum s (S1-S5 = 1-5): the stratum's frame "
              "after O1, sorted by (dataset, qid); random.Random(seed + 100 a + s).sample(frame, k)"),
        sheet_order=("the drawn items, S1 first and each stratum in its sample's order, "
                     "shuffled with random.Random(seed + 100 a + 99).shuffle; numbered 1..n"),
        allocation=list(ctx.alloc), per_arm=ctx.per_arm, rounds=ROUNDS, last_rounds=LAST_K,
        arms={arm: dict(a=ARM_INDEX[arm], sheet=CODE_OF[arm],
                        frame_before_o1=plan[arm]["frame_before"],
                        removed_by_o1=plan[arm]["frame_before"] - plan[arm]["frame"],
                        frame=plan[arm]["frame"],
                        strata={s: dict(before_o1=plan[arm]["before"][i],
                                        removed_by_o1=plan[arm]["before"][i]
                                        - plan[arm]["sizes"][i],
                                        size=plan[arm]["sizes"][i], drawn=plan[arm]["ks"][i])
                                for i, s in enumerate(STRATA)},
                        on_sheet_in_23f_reports=sum(printed[(arm, it["qid"])]
                                                    for it in plan[arm]["drawn"]))
              for arm in ARMS},
        inputs={rel: sha256_bytes(ctx.p(rel).read_bytes())
                for rel in (IN_COUNTS, IN_COUNTS_REPORT, IN_EXPLORE_REPORT)},
        definitions={code: dict(source=s["source"], lines=len(st["defs"][code]),
                                sha256=sha256_bytes("\n".join(st["defs"][code]).encode("utf-8")),
                                as_generator_wrote=tuple(st["defs"][code])
                                == DEFS_TRANSCRIBED[s["arm"]])
                     for code, s in SHEETS.items()},
        lock4=info4,
        packet={name: sha256_bytes(data) for name, data in staged.items()},
        index_sha256=sha256_bytes(index), key=dict(path=OUT_KEY, sha256=sha256_bytes(key)))
    draw_b = (json.dumps(draw, indent=1, sort_keys=True) + "\n").encode("utf-8")
    files = {ctx.p(OUT_PACKET) / name: data for name, data in staged.items()}
    files[ctx.p(OUT_PACKET) / INDEX_NAME] = index
    files[ctx.p(OUT_KEY)] = key
    files[ctx.p(OUT_DRAW)] = draw_b
    leaks = forbidden_in("\n".join(_lines) + draw_b.decode("utf-8") + index.decode("utf-8"),
                         [], info3["all_qids"])
    problems, status = (([f"the report, draw JSON or index names {len(leaks)} drawn item(s)"],
                         {}) if leaks else write_once(files))
    for path in files:
        say(f"    {status.get(path, 'not written'):<11} {freeze.rel(path, ctx.root)}")
    for line in problems:
        say(f"      {line}")
    if problems:
        say("    FAIL")
        say("")
        say("  Nothing was replaced: a packet already written may be in an annotator's")
        say("  hands, so it is never overwritten. Find what changed.")
        return stop(ctx, "WRITING")
    say("")
    say(f"    {'packet file':<40} {'bytes':>9}  sha256")
    for name in PACKET_FILES + (INDEX_NAME,):
        data = index if name == INDEX_NAME else staged[name]
        say(f"    {name:<40} {len(data):>9,}  {sha256_bytes(data)}")
    say(f"    {'step23g_key.csv (Volume only)':<40} {len(key):>9,}  {sha256_bytes(key)}")
    say("")

    # --- the summary: aggregate only --------------------------------------------
    rule("-")
    say("  THE SHEETS (information; no item is named)")
    rule("-")
    for code, s in SHEETS.items():
        x = info3["stats"][code]
        say(f"    sheet {code} ({ARM_NAME[s['arm']]}): {x['items']} items, {x['lines']:,} lines "
            f"(widest {x['widest']}), {x['marked_lines']:,} lines marked <-- GOLD")
    on = {arm: sum(printed[(arm, it["qid"])] for it in plan[arm]["drawn"]) for arm in ARMS}
    s1 = [it for arm in ARMS for it in plan[arm]["drawn"] if it["stratum"] == "S1"]
    say(f"    items whose qid appears in 23f's reports: LLaDA {on['llada']} of "
        f"{len(plan['llada']['drawn'])}, Dream {on['dream']} of {len(plan['dream']['drawn'])};")
    say(f"    of S1 (F-s, taken whole) {sum(printed[(it['arm'], it['qid'])] for it in s1)} of "
        f"{len(s1)} (the pre-registration says the reports printed 6 of the 7)")
    say("    23g-2 reports every kappa and flag precision without these items too.")
    say("")
    rule()
    say(f"  STEP 23g-1 COMPLETE ({(time.time() - t0) / 60:.1f} min) - the packet is ready.")
    say("")
    say("  Fetch outputs/step23g_packet/ and this report - NOT tables/step23g_key.csv,")
    say("  which stays on the Volume until both of Ankur's sheets are sealed. Then:")
    say("      python scripts/step23g_packet.py --verify-packet outputs/step23g_packet")
    say("  The labmate gets five files: the briefing, the two worksheets and the labmate's")
    say("  two answer sheets. Ankur labels the same worksheets in his own answer sheets.")
    say("  No key, CSV, report or index to the labmate. When sheets come back:")
    say("      python scripts/step23g_packet.py --check-return FILE [FILE ...]")
    rule()
    return finish(ctx, 0)


# ===========================================================================
#  Laptop modes
# ===========================================================================
def check_return(paths: Sequence[str], n_items: int = PER_ARM) -> int:
    """Answer sheets handed back, BEFORE they are sealed: complete and well
    formed? Completeness only - no letter, mark or count is printed or compared."""
    print("=" * 78)
    print("  Step 23g - answer sheets handed in: complete and well formed?")
    print("=" * 78)
    known = {answer_id(c, w): (c, w) for c, w in ANSWER_SHEETS}
    ok, seen = True, set()
    for raw_path in paths:
        path = Path(raw_path)
        print("")
        if not path.is_file():
            print(f"  {path}: not found")
            ok = False
            continue
        data = path.read_bytes()
        sid, labels, marks, _notes, problems = parse_answers(decode_sheet(data), n_items)
        if sid is not None and sid not in known:
            problems.append(f"sheet-id {sid!r} is not one of {sorted(known)}")
        if sid in seen:
            problems.append(f"sheet {sid} given twice")
        seen.add(sid)
        print(f"  {path.name}")
        print(f"    sheet-id   {sid}")
        print(f"    complete   {len(labels)} / {n_items} items have one letter; "
              f"{len(marks)} / {n_items} marks fields well formed")
        print(f"    sha256     {sha256_bytes(data)}")
        if problems:
            ok = False
            print("    NOT READY - give the sheet back to its annotator to fix only these:")
            for prob in problems:
                print(f"      {prob}")
        else:
            print("    READY TO SEAL")
    print("")
    done = len(seen & set(known))
    if ok and done == len(known):
        print("  All four sheets are complete. Do not open them in an editor again.")
        print("  Send the four sha256 lines above; they are recorded before 23g-2 exists.")
    elif ok:
        print(f"  Complete so far: {done} of {len(known)} sheets.")
    return 0 if ok else 1


def verify_packet(folder: str, n_items: int = PER_ARM) -> int:
    """After `modal volume get`: the downloaded packet is intact and is this
    script's. The worksheets are checked against the index; the briefing and
    the four empty answer sheets are rebuilt here and compared byte for byte."""
    root = Path(folder)
    index = root / INDEX_NAME
    print("=" * 78)
    print(f"  Step 23g - verify the downloaded packet in {root}")
    print("=" * 78)
    if not index.is_file():
        print(f"  {INDEX_NAME} not found in {root}.")
        return 1
    data = index.read_bytes()
    rows = {}
    for line in data.decode("utf-8", errors="replace").splitlines():
        m = _INDEX_ROW.match(line)
        if m:
            rows[m.group(1)] = m.group(3)
    expected = {BRIEFING_NAME: BRIEFING}
    for code, who in ANSWER_SHEETS:
        expected[answer_name(code, who)] = answer_template(code, who, n_items)
    ok = sorted(rows) == sorted(PACKET_FILES)
    if not ok:
        print(f"  the index lists {sorted(rows)}")
    for name in PACKET_FILES:
        path = root / name
        if not path.is_file():
            print(f"    MISSING   {name}")
            ok = False
            continue
        got = sha256_bytes(path.read_bytes())
        good = got == rows.get(name)
        if name in expected:
            good = good and got == sha256_bytes(expected[name].encode("utf-8"))
        print(f"    {'ok' if good else 'DIFFERS':<9} {name}")
        ok = ok and good
    print(f"  the index itself: sha256 {sha256_bytes(data)}")
    print("")
    print("  PASS - the packet is intact." if ok else
          "  FAIL - download the packet again; do not hand over a damaged copy.")
    return 0 if ok else 1


# ===========================================================================
#  Regression tests:  python scripts/step23g_packet.py --test
# ===========================================================================
# The synthetic repo is 23f's own (four cells, 15 wrong answers each, built by
# its --test), on which 23f run 1 and run 2 are run for real. Its strata hold
# 2 / 2 / 6 / 4 / 16 wrong answers per arm; this allocation samples within
# S2-S5 and still takes S1 whole.
TEST_ALLOC = (2, 1, 3, 2, 5)
TEST_PER_ARM = 13
STALE = "an older version\n"                       # a file already on disk
TEST_O1 = {"llada": (("triviaqa", "tq_dropped"), ("hotpotqa", "hq_echo"),
                     ("triviaqa", "tq_c1")),                 # a correct answer: not in the frame
           "dream": (("hotpotqa", "hq_weak"), ("triviaqa", "tq_lenient"))}


def _quiet(fn, *args, **kwargs):
    """Run fn with stdout captured: (its return value, the report lines, stdout)."""
    import contextlib
    import io
    _lines.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = fn(*args, **kwargs)
    return code, list(_lines), buf.getvalue()


def _write_23d(root: Path) -> None:
    """23d's two worksheets and their keys, shaped as the generators wrote them.
    Each key holds 60 items; TEST_O1's are answers of the synthetic cells."""
    for arm, sheet in (("llada", IN_LLADA_SHEET), ("dream", IN_DREAM_SHEET)):
        (root / sheet).write_text(_synthetic_23d_sheet(arm, N_23D), encoding="utf-8")
    for arm, rel in (("llada", IN_LLADA_KEY), ("dream", IN_DREAM_KEY)):
        rows = [dict(n=n, dataset=ds, qid=q) for n, (ds, q) in enumerate(TEST_O1[arm], 1)]
        rows += [dict(n=n, dataset=("commonsenseqa", "triviaqa", "hotpotqa")[n % 3],
                      qid=f"pilot_{n:03d}") for n in range(len(rows) + 1, N_23D + 1)]
        with open(root / rel, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["n", "dataset", "qid"])
            writer.writeheader()
            writer.writerows(rows)


def _write_manifest(ctx: Ctx, m23f) -> None:
    """A step-23c-shaped manifest for the synthetic repo - 23f's own, with 23d's
    worksheets and keys added - rewritten after a deliberate edit, so that a
    test reaches the LOCK it means to break."""
    m23f._write_manifest(m23f.Ctx(root=ctx.root, manifest=ctx.manifest, src_dir=ctx.src_dir))
    manifest = json.loads(ctx.manifest.read_text(encoding="utf-8"))
    for rel in FROZEN_INPUTS:
        manifest["outputs"][rel] = dict(sha256=freeze.sha256_file(ctx.p(rel))[0],
                                        bytes=ctx.p(rel).stat().st_size)
    ctx.manifest.write_text(json.dumps(manifest), encoding="utf-8")


def _fixture_counts(rows: List[dict]):
    """The synthetic table's own counts, by plain counting (not run2_counts)."""
    run2 = {}
    for cell in CELLS:
        sel = [r for r in rows if (r["arm"], r["dataset"]) == cell]
        wrong = [r for r in sel if r["correct"] == "False"]
        fs = Counter(r["frozen"] for r in wrong)
        run2[cell] = dict(rows=len(sel), wrong=len(wrong),
                          interleaving=sum(1 for r in wrong if r["mode"] == "interleaving"),
                          frozen=fs["frozen"], frozen_untestable=fs["frozen_untestable"],
                          dropped=fs["dropped"],
                          claim=sum(1 for r in wrong
                                    if r["mode"] in ("locked_in", "interleaving", "inconsistent")),
                          weak_frozen=sum(1 for r in wrong if r["weak_frozen"] == "True"),
                          chimera=sum(1 for r in wrong if r["chimera"] == "True"))
    strata = {arm: tuple(Counter(r["stratum"] for r in rows if r["arm"] == arm)[s]
                         for s in STRATA) for arm in ARMS}
    return run2, strata


def _ctx_for(root: Path, like: Ctx) -> Ctx:
    return Ctx(root=root, manifest=root / "outputs" / "tables" / freeze.MANIFEST_NAME,
               src_dir=root / "src", records=like.records, tokenizer=like.tokenizer,
               run2={c: dict(v) for c, v in like.run2.items()},
               run2_strata=dict(like.run2_strata), alloc=like.alloc, per_arm=like.per_arm,
               pinned=dict(like.pinned))


def _synthetic_repo(root: Path, m23f) -> Ctx:
    """23f's synthetic repo with 23f run 1 and run 2 run on it, the two shipped
    scripts this step imports, and 23d's sheets and keys, all frozen."""
    ctx23 = m23f._synthetic_repo(root)
    made, detail = m23f._run1_table(ctx23)
    if not made:
        raise RuntimeError(f"23f run 1 on the synthetic repo: {detail}")
    code, _l, out = _quiet(m23f.build, ctx23)
    if code != 0:
        raise RuntimeError("23f run 2 on the synthetic repo: "
                           + next((ln for ln in out.splitlines() if "FAIL" in ln), "failed"))
    for rel in PINNED:
        shutil.copyfile(REPO / rel, root / rel)
    _write_23d(root)
    ctx = Ctx(root=root, manifest=ctx23.manifest, src_dir=ctx23.src_dir,
              records=ctx23.records, tokenizer=ctx23.tokenizer, alloc=TEST_ALLOC,
              per_arm=TEST_PER_ARM)
    ctx.run2, ctx.run2_strata = _fixture_counts(read_csv(root / IN_COUNTS))
    _write_manifest(ctx, m23f)
    return ctx


def _item_lines(sheet: str, n: int) -> List[str]:
    """Item n's lines on a sheet, from its 'ITEM' line to the next rule."""
    lines = sheet.splitlines()
    at = next(i for i, ln in enumerate(lines) if ln.startswith(f"  ITEM {n:03d} / "))
    end = next(i for i in range(at + 1, len(lines)) if lines[i] == "=" * WIDTH)
    return lines[at:end]


def _expected_sheet(ctx: Ctx, m23f, code: str, key: List[dict]) -> str:
    """Sheet `code` rebuilt from the key alone: item n must be the key's item n."""
    arm = SHEETS[code]["arm"]
    tok = ctx.tokenizer(arm)
    rows = sorted((r for r in key if r["sheet"] == code), key=lambda r: int(r["item"]))
    blocks = []
    for r in rows:
        _st, traj = m23f.load_traj(ctx.p(m23f.TRAJ_SUBDIR[(arm, r["dataset"])])
                                   / f"{r['qid']}.npz")
        question, golds = ctx.records(r["dataset"])[r["qid"]]
        texts = gm.shadow_texts(traj.pred_ids, int(traj.eos_id), int(traj.mask_id), tok)
        blocks.append(render_item(int(r["item"]), len(rows), r["dataset"], question, golds,
                                  gm.final_answer(traj.final_ids, tok), texts))
    return render_sheet(code, len(rows), DEFS_TRANSCRIBED[arm], blocks)


def _test() -> int:
    ok = True

    def check(name: str, good, detail: str = "") -> None:
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {'PASS' if good else 'FAIL'}  {name}"
              + (f"   [{detail}]" if detail and not good else ""))

    print("Step 23g-1 - regression tests")
    print("")
    print("  The two step scripts this step imports, as shipped:")
    shipped = True
    for rel, want in PINNED.items():
        got = content_sha(REPO / rel)
        shipped = shipped and got == want
        check(f"{rel} is the shipped version", got == want,
              f"content sha256 {(got or 'missing')[:12]}, pinned {want[:12]}")
    if not shipped:
        print("")
        print("  The tests import the shipped scripts; nothing else was tested.")
        return 1
    m23f = load_script(REPO / SCRIPT_23F, "s23f")
    p23 = load_script(REPO / SCRIPT_23D1, "s23d1")
    print("")
    print("  LOCK 4's known answers (the run repeats them):")
    for name, good in known_answers(m23f, p23):
        check(name, good)
    check("the briefing is the version pinned in this script",
          sha256_bytes(BRIEFING.encode("utf-8")) == BRIEFING_SHA256,
          sha256_bytes(BRIEFING.encode("utf-8"))[:12])
    check("the packet: seven distinct files, the labmate's five first; four distinct ids",
          len(set(PACKET_FILES)) == 7 and FOR_LABMATE == PACKET_FILES[:5]
          and all("labmate" in n for n in FOR_LABMATE[3:])
          and len({answer_id(c, w) for c, w in ANSWER_SHEETS}) == 4)

    work = tempfile.TemporaryDirectory()
    base = Path(work.name) / "base"
    print("")
    print("  A synthetic repo: 23f's synthetic cells with 23f run 1 and run 2 run on them,")
    print("  and 23d's sheets and keys:")
    t0 = time.time()
    ctx = _synthetic_repo(base, m23f)
    check("the fixture is 23f's: per cell 1 frozen, 1 untestable, 3 dropped, 3 F-w, 1 Chimera;"
          " strata 2 / 2 / 6 / 4 / 16 per arm",
          all((v["frozen"], v["frozen_untestable"], v["dropped"], v["weak_frozen"], v["chimera"])
              == (1, 1, 3, 3, 1) for v in ctx.run2.values())
          and all(v == (2, 2, 6, 4, 16) for v in ctx.run2_strata.values()), str(ctx.run2_strata))
    all_qids = sorted({r["qid"] for r in read_csv(base / IN_COUNTS)})

    clean = Path(work.name) / "clean"
    shutil.copytree(base, clean)
    cctx = _ctx_for(clean, ctx)
    code, lines, _out = _quiet(build, cctx)
    text = "\n".join(lines)
    check("a clean synthetic run passes every LOCK and writes the packet",
          code == 0 and "STEP 23g-1 COMPLETE" in text,
          next((ln for ln in lines if "FAIL" in ln), ""))
    if code == 0:
        key = read_csv(cctx.p(OUT_KEY))
        draw = json.loads(cctx.p(OUT_DRAW).read_text(encoding="utf-8"))
        rows23 = read_csv(cctx.p(IN_COUNTS))
        packet = cctx.p(OUT_PACKET)
        sheets = {c: (packet / SHEETS[c]["file"]).read_text(encoding="utf-8") for c in SHEETS}
        check("the key: one row per sheet item, 13 per sheet, numbered from 1",
              csv_header(cctx.p(OUT_KEY)) == KEY_FIELDS
              and [(r["sheet"], int(r["item"])) for r in key]
              == [(c, n) for c in SHEETS for n in range(1, TEST_PER_ARM + 1)]
              and all(r["arm"] == SHEETS[r["sheet"]]["arm"] for r in key))
        arms = draw["arms"]
        check("O1: an answer on 23d's sheet is not drawn for that arm - and only that arm loses it",
              all(not set(TEST_O1[arm]) & {(r["dataset"], r["qid"]) for r in key
                                           if r["arm"] == arm} for arm in ARMS)
              and [arms["llada"]["strata"][s]["removed_by_o1"] for s in STRATA] == [0, 0, 1, 0, 1]
              and [arms["dream"]["strata"][s]["removed_by_o1"] for s in STRATA] == [0, 0, 0, 1, 1]
              and arms["llada"]["removed_by_o1"] == 2 and arms["dream"]["frame"] == 28)
        check("the allocation and the weights: 2 / 1 / 3 / 2 / 5 per arm, each weight N / k",
              all(Counter(r["stratum"] for r in key if r["arm"] == arm)
                  == Counter(dict(zip(STRATA, TEST_ALLOC))) for arm in ARMS)
              and all(float(r["weight"]) == int(r["stratum_size"]) / int(r["stratum_drawn"])
                      for r in key)
              and {(r["arm"], r["stratum"], r["stratum_size"]) for r in key
                   if r["stratum"] in ("S3", "S4")}
              == {("llada", "S3", "5"), ("llada", "S4", "4"), ("dream", "S3", "6"),
                  ("dream", "S4", "3")})
        check("S1 is taken whole: both F-s answers are on both sheets",
              all({(r["dataset"], r["qid"]) for r in key if r["arm"] == arm and r["stratum"] == "S1"}
                  == {("triviaqa", "tq_frozen"), ("hotpotqa", "hq_frozen")} for arm in ARMS))
        same = True
        for arm in ARMS:
            a = ARM_INDEX[arm]
            frame = [r for r in rows23 if r["arm"] == arm and r["correct"] == "False"
                     and (r["dataset"], r["qid"]) not in set(TEST_O1[arm])]
            expect = []
            for s_i, s in enumerate(STRATA, 1):
                pool = sorted((r for r in frame if r["stratum"] == s),
                              key=lambda r: (r["dataset"], r["qid"]))
                expect += [(r["dataset"], r["qid"]) for r in
                           random.Random(SEED + 100 * a + s_i).sample(pool, TEST_ALLOC[s_i - 1])]
            random.Random(SEED + 100 * a + 99).shuffle(expect)
            same = same and [(r["dataset"], r["qid"]) for r in key if r["arm"] == arm] == expect
        check("the draw and the sheet order are the pre-registered rule, re-implemented here",
              same)
        check("each sheet item is its key row's answer: both sheets rebuilt from the key alone",
              all(sheets[c] == _expected_sheet(cctx, m23f, c, key) for c in SHEETS))
        check("the sheets carry 23d's definitions verbatim, and nothing else of 23d's headers",
              "\n".join(DEFS_TRANSCRIBED["llada"]) in sheets["A"]
              and "\n".join(DEFS_TRANSCRIBED["dream"]) in sheets["B"]
              and not any(w in sheets[c] for c in SHEETS
                          for w in ("Trust your eye", "Send back", "stable_all", "verdicts")))
        check("no qid of any answer, and no classifier column, appears on a sheet",
              not forbidden_in(sheets["A"] + sheets["B"],
                               sorted({c for c in csv_header(cctx.p(IN_COUNTS)) if "_" in c}),
                               all_qids))
        check(f"no sheet line is longer than {WIDTH}; nothing is cut",
              all(len(ln) <= WIDTH for c in SHEETS for ln in sheets[c].splitlines()))
        n_frozen = next(int(r["item"]) for r in key
                        if r["sheet"] == "A" and r["qid"] == "tq_frozen")
        item = _item_lines(sheets["A"], n_frozen)
        last = item.index(LAST_HEAD)
        marked_items = [any(ln.endswith(MARK) for ln in _item_lines(sheets[c], n))
                        for c in SHEETS for n in range(1, TEST_PER_ARM + 1)]
        check("the F-s answer's last three rounds are marked; some items carry no marker",
              all(ln.endswith(MARK) for ln in item[last + 1:last + 4])
              and [ln[4:7] for ln in item[last + 1:last + 4]] == ["r61", "r62", "r63"]
              and any(marked_items) and not all(marked_items))
        check("the briefing and the four empty answer sheets are as this script writes them",
              (packet / BRIEFING_NAME).read_text(encoding="utf-8") == BRIEFING
              and all((packet / answer_name(c, w)).read_text(encoding="utf-8")
                      == answer_template(c, w, TEST_PER_ARM) for c, w in ANSWER_SHEETS))
        printed_ok, both = True, set()
        texts = [cctx.p(rep).read_text(encoding="utf-8") for _n, rep, _j, _c in REPORTS]
        for r in key:
            want = any(re.search(r"(?<![A-Za-z0-9_])" + re.escape(r["qid"]) + r"(?![A-Za-z0-9_])",
                                 t) for t in texts)
            printed_ok = printed_ok and r["in_23f_reports"] == str(want)
            both.add(want)
        check("the key marks exactly the items whose qid is in 23f's reports (some are, some not)",
              printed_ok and both == {True, False})
        index = (packet / INDEX_NAME).read_text(encoding="utf-8")
        check("the index lists the seven files with their sha256",
              all(f"{name:<40}" in index and sha256_bytes((packet / name).read_bytes()) in index
                  for name in PACKET_FILES))
        report = cctx.p(OUT_REPORT).read_text(encoding="utf-8")
        check("the report, the draw JSON and the index name no answer of the synthetic cells",
              not forbidden_in(report + json.dumps(draw) + index, [], all_qids))
        before = {p: p.read_bytes() for p in sorted(packet.iterdir())
                  + [cctx.p(OUT_KEY), cctx.p(OUT_DRAW)]}
        code2, lines2, _o = _quiet(build, cctx)
        after = {p: p.read_bytes() for p in before}
        check("a rerun passes and reproduces every byte, writing nothing new",
              code2 == 0 and before == after
              and sum(ln.strip().startswith("unchanged ") for ln in lines2) == len(before)
              and not any(ln.strip().startswith("written ") for ln in lines2))
        code, _l, out = _quiet(verify_packet, str(packet), TEST_PER_ARM)
        check("--verify-packet passes on the written packet", code == 0 and "PASS" in out)
        for name, old, new in ((SHEETS["B"]["file"], b"ITEM 001", b"ITEM 01 "),
                               (answer_name("A", "ankur"), b"note:", b"note;")):
            target = packet / name
            saved = target.read_bytes()
            target.write_bytes(saved.replace(old, new, 1))
            code, _l, out = _quiet(verify_packet, str(packet), TEST_PER_ARM)
            check(f"--verify-packet catches a changed {name}", code == 1 and "DIFFERS" in out)
            target.write_bytes(saved)
        target = packet / BRIEFING_NAME
        saved, saved_index = target.read_bytes(), (packet / INDEX_NAME).read_bytes()
        target.write_bytes(saved + b"\nP.S.\n")
        (packet / INDEX_NAME).write_bytes(saved_index.replace(
            sha256_bytes(saved).encode(), sha256_bytes(saved + b"\nP.S.\n").encode()))
        code, _l, _out = _quiet(verify_packet, str(packet), TEST_PER_ARM)
        check("--verify-packet catches a changed briefing even with the index changed to match",
              code == 1)
        target.write_bytes(saved)
        (packet / INDEX_NAME).write_bytes(saved_index)
        # --check-return: completeness only
        back = Path(work.name) / "back"
        back.mkdir()
        sheets_back = {}
        for c, w in ANSWER_SHEETS:
            body = answer_template(c, w, TEST_PER_ARM)
            for n in range(1, TEST_PER_ARM + 1):
                body = body.replace(f"{n:03d} [ ]  marks [ ]",
                                    f"{n:03d} [{LABELS[n % 4]}]  marks [{('', 'F', 'B', 'FB')[n % 4]}]",
                                    1)
            sheets_back[(c, w)] = back / answer_name(c, w)
            sheets_back[(c, w)].write_text(body, encoding="utf-8")
        code, _l, out = _quiet(check_return, [str(p) for p in sheets_back.values()], TEST_PER_ARM)
        check("--check-return accepts four complete sheets and prints no letter or count",
              code == 0 and "All four sheets are complete" in out and out.count("READY TO SEAL") == 4
              and not re.search(r"\b[LICX] \d", out))
        empty = back / "empty.txt"
        empty.write_text(answer_template("B", "labmate", TEST_PER_ARM), encoding="utf-8")
        code, _l, out = _quiet(check_return, [str(empty)], TEST_PER_ARM)
        check("--check-return rejects an empty sheet", code == 1 and "NOT READY" in out)
        code, _l, out = _quiet(check_return, [str(sheets_back[("A", "ankur")])] * 2, TEST_PER_ARM)
        check("--check-return rejects the same sheet given twice", code == 1 and "twice" in out)
        stray = back / "stray.txt"
        stray.write_text(sheets_back[("A", "ankur")].read_text(encoding="utf-8").replace(
            "sheet-id: 23g-A-llada-ankur", "sheet-id: 23d-A-llada"), encoding="utf-8")
        code, _l, out = _quiet(check_return, [str(stray)], TEST_PER_ARM)
        check("--check-return rejects a sheet of another step", code == 1 and "not one of" in out)

    print("")
    print("  Each LOCK stops a broken input; nothing is written and the report names no item:")
    cases = [0]

    def broken(name: str, edit: Callable[[Ctx], None], lock: str, refreeze: bool = False,
               stale: Sequence[str] = (), expect: str = "") -> None:
        """Copy the synthetic repo, break one thing, run the step: it must stop at
        `lock`, write none of its outputs (a `stale` file found there stays as it
        was), and its report must name no answer."""
        cases[0] += 1
        root = Path(work.name) / f"case{cases[0]:02d}"
        shutil.copytree(base, root)
        c = _ctx_for(root, ctx)
        edit(c)
        if refreeze:
            _write_manifest(c, m23f)
        code, lines, _out = _quiet(build, c)
        report = "\n".join(lines)
        stopped = (code == 1 and f"{lock} FAILED" in report
                   and (not expect or re.search(expect, report) is not None))
        outputs = [c.p(OUT_KEY), c.p(OUT_DRAW)] + [c.p(OUT_PACKET) / n
                                                   for n in PACKET_FILES + (INDEX_NAME,)]
        kept = {c.p(rel) for rel in stale}
        nothing = (all(not p.exists() for p in outputs if p not in kept)
                   and all(p.read_text(encoding="utf-8") == STALE for p in kept))
        check(name, stopped and nothing and not forbidden_in(report, [], all_qids),
              next((ln.strip() for ln in lines if "FAILED" in ln), "no stop"))

    def edit_text(rel: str, old: str, new: str) -> Callable[[Ctx], None]:
        def edit(c: Ctx) -> None:
            p = c.p(rel)
            text = p.read_text(encoding="utf-8")
            if old not in text:
                raise ValueError(f"{rel}: {old!r} not found")
            p.write_text(text.replace(old, new, 1), encoding="utf-8")
        return edit

    def edit_rows(rel: str, change: Callable[[List[dict]], None]) -> Callable[[Ctx], None]:
        def edit(c: Ctx) -> None:
            rows = read_csv(c.p(rel))
            change(rows)
            with open(c.p(rel), "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return edit

    broken("a 23d key changed after the freeze stops at LOCK 1",
           edit_text(IN_DREAM_KEY, "pilot_010", "pilot_x10"), "LOCK 1")
    broken("a 23d worksheet changed after the freeze stops at LOCK 1",
           edit_text(IN_LLADA_SHEET, "synthetic question 7", "synthetic question 8"), "LOCK 1")
    broken("step 18f's table changed after the freeze stops at LOCK 1",
           edit_text(IN_MODES, "hq_c1", "hq_c9"), "LOCK 1")
    broken("an edited copy of 23f run 2's script stops at LOCK 1",
           edit_text(SCRIPT_23F, "GATE_MDE = 0.12", "GATE_MDE = 0.13"), "LOCK 1")
    broken("an edited copy of 23d-1's script stops at LOCK 1",
           edit_text(SCRIPT_23D1, "KAPPA_GATE = 0.61", "KAPPA_GATE = 0.60"), "LOCK 1")
    broken("a changed certified function in src/ stops at LOCK 1",
           edit_text("src/gold_match.py", 'return " ".join(text.split())',
                     'return " ".join(text.split()).strip()'), "LOCK 1")
    broken("another version of a 23f addition stops at LOCK 1",
           edit_text("src/features.py",
                     "disagree[k] = sum(1 for k_late in late if k_late and k_late != committed)",
                     "disagree[k] = sum(1 for k_late in late if k_late != committed)"), "LOCK 1")

    def flip_flag(rows: List[dict]) -> None:
        r = next(r for r in rows if r["correct"] == "False" and r["weak_frozen"] == "False"
                 and r["mode"] in FLAG_MODES and r["stratum"] == "S5")
        r["weak_frozen"], r["stratum"] = "True", "S4"
    broken("an F-w flag run 2 did not record (stratum to match) stops at LOCK 1",
           edit_rows(IN_COUNTS, flip_flag), "LOCK 1")

    def swap_mode(rows: List[dict]) -> None:
        r = next(r for r in rows if r["correct"] == "False"
                 and r["mode"] in ("locked_in", "inconsistent"))
        r["mode"] = "inconsistent" if r["mode"] == "locked_in" else "locked_in"
    broken("a mode step 18f does not hold (every count kept) stops at LOCK 1",
           edit_rows(IN_COUNTS, swap_mode), "LOCK 1")

    def swap_strata(rows: List[dict]) -> None:
        a = next(r for r in rows if r["stratum"] == "S3")
        b = next(r for r in rows if r["stratum"] == "S5" and r["arm"] == a["arm"])
        a["stratum"], b["stratum"] = "S5", "S3"
    broken("strata out of section 9's order (every size kept) stop at LOCK 1",
           edit_rows(IN_COUNTS, swap_strata), "LOCK 1")
    broken("23f run 2's report missing stops at LOCK 1",
           lambda c: c.p(IN_COUNTS_REPORT).unlink(), "LOCK 1")
    broken("a 23f report that is not a complete run's stops at LOCK 1",
           edit_text(IN_COUNTS_REPORT, "STEP 23f RUN 2 COMPLETE", "STEP 23f RUN 2"), "LOCK 1")

    def drop_column(rows: List[dict]) -> None:
        for r in rows:
            r.pop("exploration")
    broken("a 23f table with another header (every count kept) stops at LOCK 1",
           edit_rows(IN_COUNTS, drop_column), "LOCK 1")

    def edit_list(c: Ctx) -> None:
        p = c.p("outputs/tables/" + freeze.TRAJ_LIST_NAME)
        text = p.read_text(encoding="utf-8")
        at = text.index('"sha256": "') + len('"sha256": "')
        p.write_text(text[:at] + ("0" if text[at] != "0" else "1") + text[at + 1:],
                     encoding="utf-8")
    broken("the frozen trajectory list changed after the freeze stops at LOCK 1", edit_list,
           "LOCK 1")
    broken("a 23f report without an example its JSON lists stops at LOCK 1",
           lambda c: c.p(IN_EXPLORE_REPORT).write_text(
               c.p(IN_EXPLORE_REPORT).read_text(encoding="utf-8").replace("tq_chimera", "tq_x"),
               encoding="utf-8"), "LOCK 1")
    broken("a 23d worksheet without its definitions' end line stops at LOCK 1",
           edit_text(IN_DREAM_SHEET, "Send back", "Return"), "LOCK 1", refreeze=True)

    def alloc(values: Tuple[int, ...], per_arm: int) -> Callable[[Ctx], None]:
        def edit(c: Ctx) -> None:
            c.alloc, c.per_arm = values, per_arm
        return edit
    broken("an allocation that does not take S1 whole (the total kept) stops at LOCK 2",
           alloc((1, 1, 3, 2, 6), TEST_PER_ARM), "LOCK 2")
    broken("a draw short of the arm's items stops at LOCK 2",
           alloc(TEST_ALLOC, TEST_PER_ARM + 1), "LOCK 2")
    broken("a 23d key without its 60 items stops at LOCK 2",
           edit_rows(IN_LLADA_KEY, lambda rows: rows.pop()), "LOCK 2", refreeze=True)

    def tamper_traj(c: Ctx) -> None:
        from src import logging_patch
        p = c.p(m23f.TRAJ_SUBDIR[("llada", "triviaqa")]) / "tq_frozen.npz"
        traj = logging_patch.Trajectory.load(p)
        traj.pred_probs = traj.pred_probs * np.float32(0.5)   # reads, rebuilds, decodes as before
        traj.save(p)
    broken("a drawn trajectory changed after the freeze (still readable) stops at LOCK 3",
           tamper_traj, "LOCK 3", expect=r"trajectory = the frozen file\s+1/13\s+0/13")

    def bump_round(rows: List[dict]) -> None:
        r = next(r for r in rows if (r["arm"], r["dataset"], r["qid"])
                 == ("dream", "hotpotqa", "hq_frozen"))
        r["gold_round"] = str(int(r["gold_round"]) + 1)
    broken("a stored gate-2 round the trajectory does not give stops at LOCK 3",
           edit_rows(IN_MODES, bump_round), "LOCK 3", refreeze=True,
           expect=r"gate 2 \(M3\) recomputed = 18f\s+0/13\s+1/13")

    def records_edit(change: Callable[[str, dict], None]) -> Callable[[Ctx], None]:
        def edit(c: Ctx) -> None:
            inner = c.records

            def records(ds: str) -> dict:
                out = dict(inner(ds))
                change(ds, out)
                return out
            c.records = records
        return edit
    broken("a drawn answer without its record stops at LOCK 3",
           records_edit(lambda ds, rec: rec.pop("tq_frozen", None)), "LOCK 3",
           expect=r"record \(question, golds\) found\s+1/13\s+1/13")

    def ask(extra: str) -> Callable[[str, dict], None]:
        def change(ds: str, rec: dict) -> None:
            if ds == "triviaqa":
                q, golds = rec["tq_frozen"]
                rec["tq_frozen"] = (q + " " + extra, golds)
        return change
    broken("a classifier column name inside an item stops at LOCK 3",
           records_edit(ask("(late_regret)")), "LOCK 3",
           expect=r"no forbidden field, no qid\s+1/13\s+1/13")
    broken("a qid inside an item stops at LOCK 3",
           records_edit(ask("hq_frozen")), "LOCK 3",
           expect=r"no forbidden field, no qid\s+1/13\s+1/13")

    def wrong_decoder(c: Ctx) -> None:
        from src import logging_patch
        p = c.p(m23f.TRAJ_SUBDIR[("dream", "triviaqa")]) / "tq_frozen.npz"
        traj = logging_patch.Trajectory.load(p)
        traj.block_length = 32                       # LLaDA's blocks on a Dream answer
        traj.save(p)
    broken("a trajectory carrying another decoder stops at LOCK 3", wrong_decoder, "LOCK 3",
           refreeze=True, expect=r"decoder 64/64/32 \(A\), 64/64/64 \(B\)\s+0/13\s+1/13")

    saved_targets = globals()["marker_targets"]
    globals()["marker_targets"] = lambda golds: [t for t in saved_targets(golds)
                                                 if len(t[1]) >= gm.MIN_GOLD_CHARS]
    try:
        broken("a marker with 23d's four-character floor stops at LOCK 4", lambda c: None,
               "LOCK 4")
    finally:
        globals()["marker_targets"] = saved_targets

    saved_index = globals()["packet_index"]
    globals()["packet_index"] = lambda staged, sha: saved_index(staged, sha) + b"tq_frozen\n"
    try:
        broken("an index that would name a drawn item is never written; nothing is written",
               lambda c: None, "WRITING")
    finally:
        globals()["packet_index"] = saved_index

    cases[0] += 1
    root = Path(work.name) / f"case{cases[0]:02d}"
    shutil.copytree(base, root)
    saved_s5 = STRATUM_TEXT["S5"]
    STRATUM_TEXT["S5"] = saved_s5 + " (tq_frozen)"
    try:
        code, lines, out = _quiet(build, _ctx_for(root, ctx))
    finally:
        STRATUM_TEXT["S5"] = saved_s5
    report = "\n".join(lines)
    check("a report line that would name a drawn item is redacted, on the terminal too",
          code == 0 and "[an item]" in report and "[an item]" in out
          and not forbidden_in(report + out, [], all_qids))

    def older(rel: str) -> Callable[[Ctx], None]:
        def edit(c: Ctx) -> None:
            c.p(rel).parent.mkdir(parents=True, exist_ok=True)
            c.p(rel).write_text(STALE, encoding="utf-8")
        return edit
    for rel in (f"{OUT_PACKET}/{BRIEFING_NAME}", OUT_KEY):
        broken(f"a different {Path(rel).name} already on disk is never replaced; nothing is "
               f"written", older(rel), "WRITING", stale=(rel,))
    print(f"  ({time.time() - t0:.0f} s on the synthetic repo)")
    work.cleanup()
    print("")
    print("  ALL TESTS PASSED" if ok else "  SOME TESTS FAILED")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 23g-1: the draw and the packet")
    ap.add_argument("--test", action="store_true", help="regression tests, no data")
    ap.add_argument("--check-return", nargs="+", metavar="FILE",
                    help="check answer sheets handed in (completeness only)")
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
