#!/usr/bin/env python3
"""
Step T11-3 - blind hand labels on v1.0's non-pilot wrong answers (script T11b)
==============================================================================

    python scripts\\stepT11b_hand_labels.py --test
    modal run --detach modal_app.py::run_cpu --script stepT11b_hand_labels.py   # the build
    python scripts\\stepT11b_hand_labels.py --check-return   # your two answer sheets: complete?
    python scripts\\stepT11b_hand_labels.py --seal           # only after T6d's retest is sealed
    python scripts\\stepT11b_hand_labels.py --compare        # only after the seal

Pre-registration: claude/stepT11b-preregistration.md (approved by Ankur 2026-11-18:
T11b.D1-D7, with D2 = 68 answers per model).

WHAT IT DOES
============
T6d labelled 60 wrong answers per model from the pilot. T11-3 labels a second, disjoint
sample from the 2,081 non-pilot items per model, with T6d's worksheet, definitions,
letters and estimators, and pools the two samples.

THE FRAME (T11b.D1), per model
    The non-pilot wrong answers that have a content token (T11's tables), minus every
    answer on T10's sheet. T10's sheet is rebuilt by T10's own draw, and it must give
    the sheet and key sha256 that T10's results file records.

THE DRAW (T11b.D2), per model
    Strata: the rule's letter, with X split by mode - L 30, I 10, C 12, X-degenerate 8,
    X-echo 8 (68). A smaller stratum is taken whole; its unused slots go to L, then C
    (T6d's rule). In each stratum the answers are ranked by
    sha256("techqa-T11b:20260909:" + arm + ":" + qid), first k. Weights N_h / k_h.
    Each sheet is ordered by sha256("techqa-T11b-order:20260909:" + arm + ":" + qid).

THE BUILD (Modal, CPU; no arguments: modal_app.py's run_cpu)
    LOCK 1  inputs   T11's own input checks (v1.0, T9's certificate, T8's answers and
                     manifests, T10's tables and results); T11's two tables and counts on
                     T11-2's sha256; T10's sheet rebuilt = T10's
    LOCK 2  code     T11, T10 and T6d on their pins; T11's code check (T6d's 25 objects,
                     Phase F's cuts, the step scripts, the registry and its basis)
    LOCK 3  draw     no pilot answer, no answer from T10's sheet, no empty answer
    LOCK 4  sheets   every drawn answer's trajectory passes T6d's eleven checks again and
                     gives T11's measures and mode; every block reads back; no line longer
                     than 23g's width; no qid or measure name on a sheet; the briefing is
                     the one section 8 of the pre-registration records
    Writes once, on the data Volume: techqa/human/t11b/out/ (the briefing, two worksheets,
    two empty answer sheets, an index) and techqa/human/t11b/t11b_key.json.

ON THE LAPTOP
    --check-return  the packet against its index; your two answer sheets complete and
                    well formed. It compares nothing.
    --seal          both sheets at once, their sha256 recorded before any comparison
                    exists. It refuses until T6d's retest is sealed (T11b.D6). Final.
    --compare       after the seal, with the key and T11's tables downloaded then: the
                    draw rebuilt from T11's tables; per model T6d's estimators on this
                    sample, on T6d's sample (recomputed from T6d's labels file, and
                    required to give T6d's results file's figures exactly) and on both
                    pooled; D35's thresholds for information; and T11b.D5's outcome.
                    Writes t11b_results.json and t11b_labels.jsonl (the pooled labels, for
                    T13).

BLINDNESS (T11b.D6)
    The sheets never show the rule's letter, the stratum, a measure or a qid. Until the
    seal, open only the packet: not T11's tables, not the key, not T6d's labels file.
    Reports print counts, codes and digests: no question, gold, answer or note.

FILES on the laptop: data\\techqa\\human\\t11b\\ - out\\ (the packet), returned\\ (your filled
answer sheets), t11b_seals.jsonl, t11b_key.json, t11b_results.json, t11b_labels.jsonl.
Reports: outputs\\stepT11b_<mode>.txt.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import re
import shutil
import sys
import tempfile
import types
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
try:
    from src import config                                                  # noqa: E402
except ImportError as exc:                                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                                    # pragma: no cover
        pass

# ===========================================================================
# T11, imported after its pin (it pins T10, T8 and T6d in turn)
# ===========================================================================

T11_SCRIPT = HERE / "stepT11_failure_modes.py"
T11_SHA256 = "f6e9b04f4ca471211858ab6270d2e4e2df40103fa9f1a36782e782c06f55e6a5"


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    """A step's module, after the sha256 of its LF text."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; T11b imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"T11b must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


t11 = load_pinned("stepT11_for_t11b", T11_SCRIPT, T11_SHA256)
t10, t6d, t8 = t11.t10, t11.t6d, t11.t8

# ===========================================================================
# Constants and pins (claude/stepT11b-preregistration.md)
# ===========================================================================

PREREG = "claude/stepT11b-preregistration.md (T11-3; T11b.D1-D7)"
# T11-2's files (Modal, 2026-11-18; claude/stepT11-design.md, section 9)
T11_TABLE_SHA256 = {"llada": "f2a4f0f6e8358489fe8fd0ca1f8c264bde584dc5fa12ef4b1a1247d9fc2998bc",
                    "dream": "e9635644a3b5d7c73f39789cc2c30608ca7a030c3623cd6b952e361b87e67cfb"}
T11_COUNTS_SHA256 = "61c008aa26bab82350ec9403a2cd173cdf94f2492a82adc786eef8c691fb1a3b"
# T6d's labels and results files, as the T6 log records them (eight hex digits)
T6D_LABELS_PREFIX = "dfa24213"
T6D_RESULTS_PREFIX = "4131a673"
# The estimates T6d's results hold, which --compare recomputes from T6d's labels file
T6D_ESTIMATES = ("n", "strata_kept", "census", "shares_hand", "precision", "recall",
                 "kappa_unweighted", "kappa_weighted", "mode_by_label", "mode_by_label_weighted")

ARMS = t11.ARMS
ARM_NAME = t6d.ARM_NAME
LETTERS = t6d.LETTERS                            # L, I, C, X: the hand letters
MODES = t6d.MODES
MODE_LETTER = t6d.MODE_LETTER
STRATA = ("L", "I", "C", "Xd", "Xe")             # T11b.D2: X split by mode
STRATUM_OF_MODE = {"locked_in": "L", "interleaving": "I", "inconsistent": "C",
                   "degenerate": "Xd", "echo": "Xe"}
ALLOCATION = OrderedDict([("L", 30), ("I", 10), ("C", 12), ("Xd", 8), ("Xe", 8)])
POOLED = tuple("P." + h for h in LETTERS) + tuple("N." + h for h in STRATA)
DRAW_SEED = "techqa-T11b:20260909:"
ORDER_SEED = "techqa-T11b-order:20260909:"
SEED, DRAWS = t6d.SEED, t6d.DRAWS
WHO = t6d.WHO
THRESHOLD = t6d.THRESHOLD                        # D35: 0.385, 0.407 - information only
FACTQA = t6d.FACTQA                              # 23g's fact-QA figures, one annotator
KEY_FORMAT = "techqa-t11b-key/1"
SEAL_FORMAT = "techqa-t11b-seal/1"
RESULTS_FORMAT = "techqa-t11b-results/1"
LABELS_FORMAT = "techqa-t11b-labels/1"
BRIEFING = "T11b_briefing.txt"
INDEX = "T11b_packet_index.txt"
SHEETS: "OrderedDict[str, dict]" = OrderedDict([
    ("A", {"arm": "llada", "file": "T11b_sheet_A_llada.txt", "answers": "T11b_answers_A_llada.txt",
           "sheet_id": "T11b-A-llada"}),
    ("B", {"arm": "dream", "file": "T11b_sheet_B_dream.txt", "answers": "T11b_answers_B_dream.txt",
           "sheet_id": "T11b-B-dream"}),
])
CODE_OF = {s["arm"]: code for code, s in SHEETS.items()}
RETEST_DUE = t11.RETEST_DUE
T10_LAST_KEY = "t10_results.json"                # T11's shas: T10's own keys come before it
# LOCK 4: a drawn answer's trajectory, measured again, gives T11's row on these fields
SAME_AS_T11 = tuple(t11.MEASURES) + ("n_content", "truncated", "empty", "mode", "letter")
# The briefing for two sheets of 68 (section 8 of the pre-registration records it)
BRIEFING_SHA256 = "0eac1280d9ea14117ab5b02488c8e0e60df6a416eec69b35c050ed2643d247d3"

sha256_bytes = t6d.sha256_bytes
file_sha = t6d.file_sha
json_bytes = t6d.json_bytes
jsonl_bytes = t6d.jsonl_bytes
read_jsonl = t6d.read_jsonl
write_atomic = t6d.write_atomic
rank_key = t6d.rank_key
fmt = t6d.fmt
r6 = t6d.r6


class Stop(RuntimeError):
    """A condition that ends the run; the message says what to do."""


_lines: List[str] = []
QUIET = [False]
_clock: List[Callable[[], datetime]] = [lambda: datetime.now().astimezone()]


def now_iso() -> str:
    return _clock[0]().isoformat(timespec="seconds")


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(title: str) -> None:
    del _lines[:]
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T11-3 (T11b): {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if not QUIET[0]:
        print(f"\nSaved to {path}")


# ===========================================================================
# Paths, pins, the design
# ===========================================================================

@dataclass
class Paths:
    data_dir: Path = field(default_factory=lambda: config.DATA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)
    scripts_dir: Path = field(default_factory=lambda: HERE)

    @property
    def p11(self):
        return t11.Paths(data_dir=Path(self.data_dir), out_dir=Path(self.out_dir),
                         scripts_dir=Path(self.scripts_dir))

    @property
    def p6d(self):
        return self.p11.p6d

    @property
    def techqa_dir(self) -> Path:
        return Path(self.data_dir) / "techqa"

    @property
    def t11b(self) -> Path:
        return self.techqa_dir / "human" / "t11b"

    @property
    def outbox(self) -> Path:
        return self.t11b / "out"

    @property
    def returned(self) -> Path:
        return self.t11b / "returned"

    @property
    def key(self) -> Path:
        return self.t11b / "t11b_key.json"

    @property
    def seals(self) -> Path:
        return self.t11b / "t11b_seals.jsonl"

    @property
    def results(self) -> Path:
        return self.t11b / "t11b_results.json"

    @property
    def labels(self) -> Path:
        return self.t11b / "t11b_labels.jsonl"

    def report(self, name: str) -> Path:
        return Path(self.out_dir) / name

    def rel(self, path: Path) -> str:
        return Path(path).relative_to(Path(self.data_dir)).as_posix()


@dataclass
class Pins:
    t11_tables: Optional[Dict[str, str]] = field(default_factory=lambda: dict(T11_TABLE_SHA256))
    t11_counts: Optional[str] = T11_COUNTS_SHA256
    t6d_labels_prefix: Optional[str] = T6D_LABELS_PREFIX
    t6d_results_prefix: Optional[str] = T6D_RESULTS_PREFIX
    briefing: Optional[str] = BRIEFING_SHA256
    t11: object = field(default_factory=lambda: t11.Pins())


@dataclass
class Design:
    alloc: "OrderedDict[str, int]" = field(default_factory=lambda: OrderedDict(ALLOCATION))
    draws: int = DRAWS
    t10_base: object = field(default_factory=lambda: t10.BASE_ALLOCATION)   # to rebuild T10's sheet
    t10_cap: int = t10.CENSUS_CAP


# ===========================================================================
# LOCK 1 - the inputs
# ===========================================================================

@dataclass
class Inputs:
    t11: object                                     # T11's Inputs, checked by T11's own code
    modes: Dict[str, Dict[str, dict]]               # arm -> qid -> T11's table row
    t10_sheet: set                                  # {(arm, qid)} on T10's sheet
    shas: "OrderedDict[str, str]"
    notes: List[str] = field(default_factory=list)


def read_t11_table(paths: Paths, arm: str, inp, pins: Pins) -> Tuple[Dict[str, dict], str]:
    path = paths.p11.modes(arm)
    if not path.exists():
        raise Stop(f"{path.name} is missing (T11-2 wrote it on the data Volume, techqa/t11/; on the "
                   f"laptop it is downloaded only after T11-3's seal)")
    data_ = path.read_bytes()
    sha = sha256_bytes(data_)
    pin = None if pins.t11_tables is None else pins.t11_tables[arm]
    if pin is not None and sha != pin:
        raise Stop(f"{path.name} has sha256 {sha[:16]}..., not T11-2's {pin[:16]}...")
    rows = read_jsonl(data_)
    head, body = (rows[0], rows[1:]) if rows else ({}, [])
    if head.get("format") != t11.MODES_FORMAT or head.get("arm") != arm or head.get("n") != len(body):
        raise Stop(f"{path.name} is not T11's table for {arm}")
    hin = head.get("inputs") or {}
    if any(hin.get(k) != v for k, v in inp.shas.items()):
        raise Stop(f"{path.name} was made from other inputs than the ones checked here")
    if [r.get("qid") for r in body] != sorted(inp.items):
        raise Stop(f"{path.name} does not hold one row per v1.0 item")
    if any(r["correct"] != bool(inp.verdicts[arm][r["qid"]].correct) for r in body):
        raise Stop(f"{path.name}: its verdicts are not T10's")
    return {r["qid"]: r for r in body}, sha


def read_t11_counts(paths: Paths, pins: Pins) -> str:
    path = paths.p11.counts
    if not path.exists():
        raise Stop(f"{path.name} is missing (T11-2 wrote it beside the tables, techqa/t11/)")
    data_ = path.read_bytes()
    sha = sha256_bytes(data_)
    if pins.t11_counts is not None and sha != pins.t11_counts:
        raise Stop(f"{path.name} has sha256 {sha[:16]}..., not T11-2's {pins.t11_counts[:16]}...")
    doc = json.loads(data_.decode("utf-8"))
    if doc.get("format") != t11.COUNTS_FORMAT or doc.get("certified") is not True:
        raise Stop(f"{path.name} is not T11's certified counts file")
    return sha


def t10_sheet(paths: Paths, inp, design: Design) -> Tuple[set, str, str]:
    """T10's sheet, rebuilt by T10's own draw on the inputs T11 checked; its sheet and key
    must be the bytes T10's results file records."""
    keys = []
    for k in inp.shas:
        if k == T10_LAST_KEY:
            break
        keys.append(k)
    shas10 = OrderedDict((k, inp.shas[k]) for k in keys)
    frame = sorted(set(inp.items) - set(inp.pilot))
    inp10 = t10.Inputs(inp.items, list(inp.pilot), frame, inp.answers, inp.verdicts, shas10, [])
    built = t10.build(inp10, design.t10_base, design.t10_cap)
    path = next(p for p in paths.p11.t10_results if p.exists())      # T11's LOCK 1 read it
    doc = json.loads(path.read_bytes().decode("utf-8"))
    sheet_sha, key_sha = sha256_bytes(built.files[t10.SHEET]), sha256_bytes(built.files[t10.KEY])
    rec = doc.get("sheet") or {}
    if (rec.get("sha256"), rec.get("key_sha256")) != (sheet_sha, key_sha):
        raise Stop("T10's sheet cannot be rebuilt as T10's results record it (sheet and key "
                   "sha256); send this report to Claude")
    return {(r["arm"], r["qid"]) for r in built.sample.rows}, sheet_sha, key_sha


def load(paths: Paths, pins: Pins, design: Design, need_manifests: bool,
         t11_loader: Optional[Callable] = None) -> Inputs:
    t11_loader = t11_loader or t11.load_inputs
    inp = t11_loader(paths.p11, need_manifests)                     # raises t11.Stop
    shas = OrderedDict(inp.shas)
    modes = {}
    for arm in ARMS:
        modes[arm], shas[f"t11_modes_{arm}.jsonl"] = read_t11_table(paths, arm, inp, pins)
    shas["t11_counts.json"] = read_t11_counts(paths, pins)
    sheet, shas["T10 sheet (rebuilt)"], shas["T10 key (rebuilt)"] = t10_sheet(paths, inp, design)
    return Inputs(inp, modes, sheet, shas, list(inp.notes))


# ===========================================================================
# The frame and the draw (T11b.D1, D2) - LOCK 3
# ===========================================================================

@dataclass
class Sample:
    items: List["OrderedDict"]                              # sheet A, then B, in sheet order
    strata: Dict[str, "OrderedDict[str, OrderedDict]"]      # arm -> stratum -> N, k
    unused: Dict[str, int]
    left_out: Dict[str, "OrderedDict[str, int]"]            # arm -> reason -> answers


def frame_of(inp: Inputs) -> Tuple[Dict[str, "OrderedDict[str, List[str]]"],
                                   Dict[str, "OrderedDict[str, int]"]]:
    """arm -> stratum -> sorted qids; and arm -> why the other wrong answers are not in it."""
    frames, left = {}, {}
    for arm in ARMS:
        members = OrderedDict((h, []) for h in STRATA)
        out = OrderedDict([("pilot", 0), ("empty", 0), ("on T10's sheet", 0), ("no mode", 0)])
        for q, r in sorted(inp.modes[arm].items()):
            if r["correct"]:
                continue
            if r["origin"] != "T8":
                out["pilot"] += 1
            elif r["empty"]:
                out["empty"] += 1
            elif (arm, q) in inp.t10_sheet:
                out["on T10's sheet"] += 1
            elif STRATUM_OF_MODE.get(r["mode"]) is None:
                out["no mode"] += 1
            else:
                members[STRATUM_OF_MODE[r["mode"]]].append(q)
        frames[arm], left[arm] = members, out
    return frames, left


def draw(inp: Inputs, design: Design) -> Sample:
    frames, left = frame_of(inp)
    items: List[OrderedDict] = []
    strata, unused = {}, {}
    for arm in ARMS:
        members = frames[arm]
        k, spare = t6d.allocate({h: len(v) for h, v in members.items()}, design.alloc)
        unused[arm] = spare
        strata[arm] = OrderedDict()
        picked = []
        for h, qs in members.items():
            take = sorted(qs, key=lambda q: rank_key(DRAW_SEED, arm, q))[:k[h]]
            strata[arm][h] = OrderedDict([("N", len(qs)), ("k", len(take))])
            picked += [(q, h) for q in take]
        picked.sort(key=lambda x: rank_key(ORDER_SEED, arm, x[0]))
        for n, (q, h) in enumerate(picked, 1):
            s, r = strata[arm][h], inp.modes[arm][q]
            items.append(OrderedDict([
                ("sheet", CODE_OF[arm]), ("n", f"{n:03d}"), ("arm", arm), ("qid", q),
                ("dataset", r["dataset"]), ("stratum", h), ("mode", r["mode"]),
                ("N", s["N"]), ("k", s["k"]), ("weight", s["N"] / s["k"])]))
    return Sample(items, strata, unused, left)


def lock_draw(sample: Sample, inp: Inputs) -> List[str]:
    """LOCK 3: no pilot answer, no answer from T10's sheet, no empty answer, no correct one."""
    bad = []
    for it in sample.items:
        arm, q = it["arm"], it["qid"]
        r = inp.modes[arm][q]
        if q in set(inp.t11.pilot) or r["origin"] != "T8":
            bad.append(f"{arm} {q}: a pilot answer")
        if (arm, q) in inp.t10_sheet:
            bad.append(f"{arm} {q}: on T10's sheet")
        if r["empty"] or r["correct"]:
            bad.append(f"{arm} {q}: not a measured wrong answer")
        if STRATUM_OF_MODE.get(r["mode"]) != it["stratum"]:
            bad.append(f"{arm} {q}: in another stratum than its mode's")
    return bad


# ===========================================================================
# The texts: briefing, worksheets, answer sheets, index
# ===========================================================================

# T6d's briefing (NEW_TOP, NEW_TAIL) with T11-3's framing: the title, the file names, the
# item counts, the time, the files to leave closed; rule 6 is T11b.D6's timing, in place of
# T6d's retest rule. A test checks that the rest is T6d's word for word.
TOP = """\
TRIAGE - step T11-3: briefing
=============================

Please read this page once before you start, and keep it open while you
label.

WHAT YOU WILL LABEL
-------------------
Two worksheets:

    sheet A   T11b_sheet_A_llada.txt   {n_a} answers by one model (LLaDA)
    sheet B   T11b_sheet_B_dream.txt   {n_b} answers by another (Dream)

Every item is a question the model answered WRONGLY according to an
automatic string check, which is sometimes mistaken. For each item you
choose ONE label: L, I, C or X. The four labels are defined at the top
of each worksheet, in the same words as in the previous round. Use each
sheet's own definitions.

There is no score for you and no answer you are expected to find. Label
what you see.

"""

TAIL = """\
RULES
-----
1. Work alone. Do not discuss any item or label with anyone until both
   answer sheets are sealed. If something is unclear, decide yourself and
   write the doubt in the note.
2. Use no AI assistant, no search engine and no other file than this
   briefing, the two worksheets and your two answer sheets. The key and
   T11's tables are not on the laptop until after the seal; do not fetch
   them before. Do not open t6d_labels.jsonl either.
3. Sheet A first, then sheet B. Each sheet takes about 1.2-1.7 hours.
   Breaks, and several sittings per sheet, are fine.
4. Every item gets exactly one letter. If you cannot decide, choose the
   most likely letter and write why in the note.
5. A sheet you have sealed is final. This round has no retest.
6. Start only after T6d's retest is sealed (on or after 2026-11-25,
   19:27 IST); --seal refuses before that.

HOW TO ANSWER
-------------
Write your answers into your own two answer sheets, never into the
worksheets:

    T11b_answers_A_llada.txt   for sheet A
    T11b_answers_B_dream.txt   for sheet B

Open them in a plain text editor (Notepad is fine). Each item has one
line:

    007 [ ]  note:

Put one letter inside the [ ]. For example

    007 [C]  note: three different cities, none of them held

Do not rename the files and do not change any other line. Save the
filled copies in the folder returned (next to out), under the same
names. When both sheets are done, run --check-return, then --seal.
"""


def briefing_text(m23g, n_a: int, n_b: int) -> str:
    how_to_read, order = t6d.briefing_parts(m23g)            # 23g's and 23d's text, verbatim
    return TOP.format(n_a=n_a, n_b=n_b) + how_to_read + order + TAIL


def briefing_problem(b: bytes, n_of: Dict[str, int], pin: Optional[str]) -> Optional[str]:
    """For two sheets of 68, the briefing must be the one section 8 records."""
    if pin is None or n_of != {c: sum(ALLOCATION.values()) for c in SHEETS}:
        return None
    if sha256_bytes(b) != pin:
        return "the briefing is not the one the pre-registration records (section 8)"
    return None


def sheet_head(m23g, code: str, total: int) -> List[str]:
    s = SHEETS[code]
    width = m23g.WIDTH
    ident = f"  sheet-id: {s['sheet_id']}"
    return ["=" * width,
            f"  TRIAGE - step T11-3: blind labelling worksheet - sheet {code} ({ARM_NAME[s['arm']]})",
            ident + f"{total} items".rjust(width - len(ident) - 2),
            "=" * width,
            "",
            f"  Read {BRIEFING} first. Write your answers into your own answer sheet",
            f"  for sheet {code}, never into this file.",
            "",
            "  The four labels, in the words of the previous round's sheet for this model",
            "  (unchanged):",
            "",
            *m23g.DEFS_TRANSCRIBED[s["arm"]],
            ""]


def sheet_text(m23g, code: str, blocks: Sequence[Sequence[str]]) -> str:
    """A whole worksheet, laid out as T6d's (and 23g's) are."""
    total = len(blocks)
    lines = sheet_head(m23g, code, total)
    for block in blocks:
        lines += list(block)
    width = m23g.WIDTH
    lines += ["=" * width, f"  END OF SHEET {code} - {total} items", "=" * width]
    return "\n".join(lines) + "\n"


def answer_template(code: str, n_items: int) -> str:
    s = SHEETS[code]
    lines = [f"TRIAGE step T11-3 - ANSWER SHEET {code} ({ARM_NAME[s['arm']]})",
             f"sheet-id: {s['sheet_id']}-{WHO}",
             f"worksheet: {s['file']} ({n_items} items)",
             "",
             "Your initials: ____    Date: ____________",
             "Minutes spent (only to plan the next round): ____",
             "",
             "[ ]: one letter, L, I, C or X. The note is optional.",
             "Do not change any other line.",
             ""]
    lines += [f"{n:03d} [ ]  note:" for n in range(1, n_items + 1)]
    return "\n".join(lines) + "\n"


def index_bytes(files: "OrderedDict[str, bytes]") -> bytes:
    lines = ["TRIAGE step T11-3 - packet index",
             f"pre-registration: {PREREG}",
             "The key is not in the packet: fetch it only after the seal.",
             "",
             f"{'file':<30} {'bytes':>9}  sha256"]
    for name, b in files.items():
        lines.append(f"{name:<30} {len(b):>9,}  {sha256_bytes(b)}")
    return ("\n".join(lines) + "\n").encode("utf-8")


_INDEX_ROW = re.compile(r"^(T11b_\S+)\s+([\d,]+)\s+([0-9a-f]{64})\s*$")


def read_index(paths: Paths) -> Tuple["OrderedDict[str, str]", str]:
    path = paths.outbox / INDEX
    if not path.exists():
        raise Stop(f"out\\{INDEX} is missing: download the packet first (New-Item -ItemType "
                   f"Directory -Force data\\techqa\\human\\t11b ; modal volume get --force triage-data "
                   f"techqa/human/t11b/out data\\techqa\\human\\t11b)")
    raw = path.read_bytes()
    rows = OrderedDict()
    for ln in raw.decode("utf-8").splitlines():
        m = _INDEX_ROW.match(ln)
        if m:
            rows[m.group(1)] = m.group(3)
    want = [BRIEFING] + [s["file"] for s in SHEETS.values()] + [s["answers"] for s in SHEETS.values()]
    if list(rows) != want:
        raise Stop(f"out\\{INDEX} is not T11-3's packet index")
    return rows, sha256_bytes(raw)


def key_bytes(sample: Sample, design: Design, shas, sheets_sha: Dict[str, str]) -> bytes:
    """t11b_key.json: no time stamp, so a rerun gives the same bytes."""
    return json_bytes(OrderedDict([
        ("format", KEY_FORMAT),
        ("note", "the T11-3 key: do not open it before both sheets are sealed"),
        ("prereg", PREREG), ("inputs", shas),
        ("seeds", OrderedDict([("draw", DRAW_SEED), ("order", ORDER_SEED)])),
        ("allocation", OrderedDict(design.alloc)), ("spare_to", list(t6d.SPARE_TO)),
        ("arms", OrderedDict((arm, OrderedDict([
            ("strata", sample.strata[arm]), ("unused_slots", sample.unused[arm]),
            ("left_out", sample.left_out[arm])])) for arm in ARMS)),
        ("sheets", OrderedDict((code, OrderedDict([
            ("arm", s["arm"]), ("file", s["file"]), ("sha256", sheets_sha[code]),
            ("items", sum(1 for r in sample.items if r["sheet"] == code))]))
            for code, s in SHEETS.items())),
        ("items", sample.items)]))


# ===========================================================================
# The build (Modal) - LOCKs 1-4
# ===========================================================================

@dataclass
class Built:
    sample: Sample
    files: "OrderedDict[Path, bytes]"
    inp: Inputs


def build(paths: Paths, pins: Pins, design: Design, tokenizers: Callable[[str], object],
          t11_loader: Optional[Callable] = None,
          out: Callable[[str], None] = say) -> Built:
    """LOCKs 1-4 and the packet; each LOCK is reported as it passes."""
    inp = load(paths, pins, design, True, t11_loader)
    out("  LOCK 1 - the inputs")
    for ln in inp.notes:
        out("  " + ln)
    for name, sha in inp.shas.items():
        out(f"    {name:30} {sha}")
    out("    T11's two tables and its counts are T11-2's files; T10's sheet, rebuilt by T10's own")
    out("    draw, gives the sheet and key sha256 that T10's results record")
    out("    PASS")
    out("")
    code, code_lines = t11.check_code(paths.p11, pins.t11)
    out("  LOCK 2 - the code")
    out(f"    scripts\\stepT11_failure_modes.py {T11_SHA256[:16]}... = its pin")
    for ln in code_lines:
        out(ln)
    out("    PASS")
    out("")
    sample = draw(inp, design)
    bad = lock_draw(sample, inp)
    if bad:
        raise Stop("LOCK 3: " + "; ".join(bad[:4]) + ". Nothing was written")
    out("  LOCK 3 - the draw: no pilot answer, no answer from T10's sheet, no empty or correct "
        "answer")
    for arm in ARMS:
        n_frame = sum(s["N"] for s in sample.strata[arm].values())
        left = sample.left_out[arm]
        out(f"    {arm:6} frame {n_frame} wrong answers; left out: "
            + ", ".join(f"{k} {v}" for k, v in left.items()))
    out("    PASS")
    out("")
    m23g = code.m23g
    blocks: Dict[str, List[List[str]]] = OrderedDict((c, []) for c in SHEETS)
    fails: List[str] = []
    for arm in ARMS:
        mine = [it for it in sample.items if it["arm"] == arm]
        view = types.SimpleNamespace(items=inp.t11.items, records=inp.t11.records,
                                     manifests=inp.t11.manifests, answers=inp.t11.answers,
                                     verdicts=inp.t11.verdicts,
                                     wrong={arm: sorted(it["qid"] for it in mine)})
        m = t6d.measure_arm(arm, view, paths.p6d, code, tokenizers(arm))
        fails += [f"{arm} {c}: {len(qs)} answer(s)" for c, qs in m.fails.items() if qs]
        for it in mine:
            q = it["qid"]
            row, t11row = m.rows.get(q), inp.modes[arm][q]
            if row is None or any(row[k] != t11row[k] for k in SAME_AS_T11):
                fails.append(f"{arm}: a drawn trajectory does not give T11's measures and mode")
                continue
            blocks[CODE_OF[arm]].append(t6d.render_block(
                m23g, int(it["n"]), len(mine), it["dataset"], inp.t11.records[q],
                inp.t11.answers[arm][q]["answer"], m.texts[q]))
    if fails:
        raise Stop("LOCK 4: " + "; ".join(fails[:4]) + ". Nothing was written")
    texts = OrderedDict((c, sheet_text(m23g, c, blocks[c])) for c in SHEETS)
    all_qids = sorted({q for arm in ARMS for q in inp.modes[arm]})
    checks = t6d.lock_sheets(m23g, texts, blocks, all_qids)
    if checks:
        raise Stop("LOCK 4: " + "; ".join(checks[:4]) + ". Nothing was written")
    n_of = {c: len(blocks[c]) for c in SHEETS}
    packet: "OrderedDict[str, bytes]" = OrderedDict()
    packet[BRIEFING] = briefing_text(m23g, n_of["A"], n_of["B"]).encode("utf-8")
    problem = briefing_problem(packet[BRIEFING], n_of, pins.briefing)
    if problem:
        raise Stop(f"LOCK 4: {problem}. Nothing was written")
    out("  LOCK 4 - every drawn answer's trajectory passes T6d's eleven checks again and gives "
        "T11's")
    out("    measures and mode; every block reads back from its sheet; no line wider than 23g's; "
        "no qid")
    out("    or measure name on a sheet; the briefing is T6d's rule text with T11-3's framing")
    out("    PASS")
    out("")
    for c, s in SHEETS.items():
        packet[s["file"]] = texts[c].encode("utf-8")
    for c, s in SHEETS.items():
        packet[s["answers"]] = answer_template(c, n_of[c]).encode("utf-8")
    packet[INDEX] = index_bytes(packet)
    files: "OrderedDict[Path, bytes]" = OrderedDict((paths.outbox / name, b)
                                                    for name, b in packet.items())
    files[paths.key] = key_bytes(sample, design, inp.shas,
                                 {c: sha256_bytes(packet[s["file"]]) for c, s in SHEETS.items()})
    return Built(sample, files, inp)


def run_build(paths: Optional[Paths] = None, pins: Optional[Pins] = None,
              design: Optional[Design] = None, tokenizers: Optional[Callable] = None,
              t11_loader: Optional[Callable] = None) -> int:
    paths, pins, design = paths or Paths(), pins or Pins(), design or Design()
    tokenizers = tokenizers or t6d.hf_tokenizer
    banner("build: the frame, the draw and the two sheets (T11b.D1-D3)")
    report = paths.report("stepT11b_build.txt")
    try:
        built = build(paths, pins, design, tokenizers, t11_loader)
        problems, status = t6d.write_once(built.files)
        if problems:
            raise Stop("; ".join(problems) + ". Nothing was written; a packet once built is never "
                       "changed")
    except (Stop, t11.Stop, t6d.Stop) as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        say("  RESULT: FAIL - nothing was written. Send this report to Claude.")
        say("=" * 78)
        save_report(report)
        return 2
    s = built.sample
    say("  THE SHEETS (T11b.D2, D3)")
    for code, sh in SHEETS.items():
        n = sum(1 for r in s.items if r["sheet"] == code)
        say(f"    sheet {code} ({ARM_NAME[sh['arm']]}): {n} answers"
            + (f"; {s.unused[sh['arm']]} slots unused" if s.unused[sh["arm"]] else ""))
    say("    The strata sizes are in the key; no report prints them before the seal.")
    say("")
    say("  FILES (on the data Volume, written once)")
    for path, b in built.files.items():
        say(f"    {sha256_bytes(b)}  {paths.rel(path)}  ({status[path]})")
    say("")
    say("  NEXT - only after T6d's retest is sealed (on or after " + RETEST_DUE + "):")
    say("    1. Download only the packet (the out folder):")
    say("         New-Item -ItemType Directory -Force data\\techqa\\human\\t11b")
    say("         modal volume get --force triage-data techqa/human/t11b/out data\\techqa\\human\\t11b")
    say("    2. Do NOT download t11b_key.json or T11's tables before the seal.")
    say(f"    3. Read out\\{BRIEFING}; label sheet A, then sheet B, in copies of the two answer")
    say("       sheets saved in returned\\; then --check-return and --seal.")
    say("  (A6: no question, gold, answer, drawn qid or stratum size is printed here.)")
    say("=" * 78)
    say("  RESULT: BUILT - send this report to Claude.")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# The laptop: check-return and seal
# ===========================================================================

def read_records(paths: Paths) -> List[dict]:
    return read_jsonl(paths.seals.read_bytes()) if paths.seals.exists() else []


def append_record(paths: Paths, rec: dict) -> None:
    paths.seals.parent.mkdir(parents=True, exist_ok=True)
    with open(paths.seals, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def record_of(recs: Sequence[dict], kind: str) -> Optional[dict]:
    found = [r for r in recs if r.get("kind") == kind]
    if len(found) > 1:
        raise Stop(f"t11b_seals.jsonl holds {len(found)} {kind} records; send it to Claude")
    return found[0] if found else None


def check_packet(paths: Paths) -> Tuple["OrderedDict[str, str]", str, List[str]]:
    rows, index_sha = read_index(paths)
    notes = []
    for name, want in rows.items():
        got = file_sha(paths.outbox / name)
        if name in (BRIEFING,) + tuple(s["file"] for s in SHEETS.values()):
            if got != want:
                raise Stop(f"out\\{name} is {'missing' if got is None else 'changed'}; download the "
                           f"packet again (modal volume get --force triage-data "
                           f"techqa/human/t11b/out data\\techqa\\human\\t11b)")
        elif got != want:
            notes.append(f"out\\{name} differs from the index (fill in the copy in returned\\, "
                         f"not this one)")
    return rows, index_sha, notes


def sheet_counts(paths: Paths) -> Dict[str, int]:
    out = {}
    for code, s in SHEETS.items():
        text = (paths.outbox / s["file"]).read_text(encoding="utf-8")
        out[code] = sum(1 for ln in text.split("\n") if t6d.ITEM_HEAD_RE.match(ln))
    return out


def read_returned(paths: Paths, n_of: Dict[str, int]):
    out = {}
    for code, s in SHEETS.items():
        path = paths.returned / s["answers"]
        if not path.exists():
            out[code] = (None, {}, {}, [f"returned\\{s['answers']} is not there yet"])
            continue
        raw = path.read_bytes()
        labels, notes, problems = t6d.parse_answers(raw, s["sheet_id"], n_of[code])
        out[code] = (raw, labels, notes, problems)
    return out


def t6d_retest_seal(paths: Paths) -> Optional[dict]:
    """T6d's retest seal record (T6d's own seals file), or None."""
    try:
        return t6d.record_of(t6d.read_records(paths.p6d), "retest_seal")
    except t6d.Stop as exc:
        raise Stop(f"T6d's seals file: {exc}")


def run_check(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    banner("check of the returned answer sheets (completeness and format only)")
    report = paths.report("stepT11b_check.txt")
    try:
        _rows, index_sha, notes = check_packet(paths)
        n_of = sheet_counts(paths)
        got = read_returned(paths, n_of)
        retest = t6d_retest_seal(paths)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say(f"  packet : out\\{INDEX} sha256 {index_sha}; the briefing and both worksheets match it")
    for n in notes:
        say(f"           note: {n}")
    if retest is None:
        say("  NOTE   : T6d's retest is not sealed yet. T11-3's labels come after it, and --seal "
            "refuses until then (T11b.D6)")
    complete = True
    for code, (raw, labels, _notes, problems) in got.items():
        s = SHEETS[code]
        if raw is None:
            say(f"  sheet {code}: returned\\{s['answers']} is not there yet")
            complete = False
            continue
        say(f"  sheet {code}: returned\\{s['answers']}, sha256 {sha256_bytes(raw)}")
        if problems:
            complete = False
            say(f"    {len(problems)} problems:")
            for p in problems[:40]:
                say(f"      {p}")
        else:
            cnt = Counter(labels.values())
            say(f"    read: {len(labels)} of {n_of[code]} letters ("
                + ", ".join(f"{x} {cnt[x]}" for x in LETTERS) + ")")
    say("  STATUS: " + ("COMPLETE - run --seal when you are sure; a sealed sheet is final."
                        if complete else "INCOMPLETE - fix what is listed, then run --check-return "
                                         "again."))
    say("=" * 78)
    save_report(report)
    return 0 if complete else 1


def run_seal(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    banner("seal of the two answer sheets")
    report = paths.report("stepT11b_seal.txt")
    try:
        recs = read_records(paths)
        old = record_of(recs, "seal")
        retest = t6d_retest_seal(paths)
        if old is None and retest is None:
            raise Stop("T6d's retest is not sealed yet: T11-3's labels come after it (T11b.D6). "
                       "Nothing was sealed")
        rows, index_sha, _notes = check_packet(paths)
        n_of = sheet_counts(paths)
        got = read_returned(paths, n_of)
        for code, (raw, _l, _n, problems) in got.items():
            if raw is None or problems:
                raise Stop(f"sheet {code} is not complete; run --check-return")
        files = OrderedDict((code, sha256_bytes(got[code][0])) for code in SHEETS)
        if old is not None and old["files"] != files:
            raise Stop(f"refused: other files were sealed on {old['sealed_at']}; a sealed sheet is "
                       f"final")
        new = old is None
        if new:
            old = OrderedDict([
                ("format", SEAL_FORMAT), ("kind", "seal"), ("who", WHO), ("files", files),
                ("items", OrderedDict((code, n_of[code]) for code in SHEETS)),
                ("worksheets", OrderedDict((code, rows[s["file"]]) for code, s in SHEETS.items())),
                ("briefing", rows[BRIEFING]), ("index_sha256", index_sha),
                ("t6d_retest_sealed_at", retest["sealed_at"]), ("sealed_at", now_iso())])
            append_record(paths, old)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    for code, s in SHEETS.items():
        say(f"  sheet {code}: returned\\{s['answers']}  sha256 {old['files'][code]}")
    say(f"  sealed : {old['sealed_at']}" + ("  (now)" if new else "  (earlier; the same files)")
        + f"; T6d's retest was sealed {old['t6d_retest_sealed_at']}")
    say("  STATUS: PASS - send this report to Claude. Then download the key and T11's files:")
    say("    modal volume get --force triage-data techqa/human/t11b/t11b_key.json "
        "data\\techqa\\human\\t11b\\")
    say("    New-Item -ItemType Directory -Force data\\techqa\\t11")
    for name in ("t11_modes_llada.jsonl", "t11_modes_dream.jsonl", "t11_counts.json"):
        say(f"    modal volume get --force triage-data techqa/t11/{name} data\\techqa\\t11\\")
    say("  and run --compare. Do not open any of them.")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# The statistics (T11b.D4): T6d's estimators, generalised to named strata
# ===========================================================================

class Survey11(t6d.Survey):
    """T6d's Survey with the strata named by the caller: the weights, the stratified
    bootstrap and the estimators are T6d's own methods. On T6d's four strata it gives
    T6d's figures exactly (a test checks)."""

    def __init__(self, rows: Sequence[dict], sizes: Dict[str, int], strata: Sequence[str],
                 draws: int = DRAWS, seed: int = SEED):
        self.rows = list(rows)
        self.sizes = dict(sizes)
        self.by_h = OrderedDict((h, np.array([i for i, r in enumerate(self.rows)
                                              if r["stratum"] == h], dtype=int)) for h in strata)
        if sum(int(ix.size) for ix in self.by_h.values()) != len(self.rows):
            raise Stop("a labelled answer's stratum is not one of the strata")
        self.k = {h: int(ix.size) for h, ix in self.by_h.items()}
        self.wh = {h: (self.sizes.get(h, 0) / self.k[h]) if self.k[h] else 0.0 for h in strata}
        self.w = np.array([self.wh[r["stratum"]] for r in self.rows], dtype=float)
        self.census = {h for h in strata if self.k[h] and self.k[h] == self.sizes.get(h, 0)}
        self.draws = draws
        rng = np.random.default_rng(seed)
        self.idx: Dict[str, Optional[np.ndarray]] = {}
        for h, ix in self.by_h.items():
            if not ix.size:
                continue
            self.idx[h] = None if h in self.census else ix[rng.integers(0, ix.size,
                                                                        size=(draws, ix.size))]


def estimates11(rows: Sequence[dict], sizes: Dict[str, int], strata: Sequence[str],
                draws: int) -> "OrderedDict":
    """T6d's `estimates`, with named strata, the rule's letter read from the mode, and the
    hand letters within each rule mode (Q3, Q4)."""
    sv = Survey11(rows, sizes, strata, draws)
    rule = [MODE_LETTER[r["mode"]] for r in sv.rows]
    hand = [r["label"] for r in sv.rows]
    mode = [r["mode"] for r in sv.rows]

    def ind(cond):
        return np.array([1.0 if c else 0.0 for c in cond])
    ones = np.ones(len(sv.rows))
    out = OrderedDict()
    out["n"] = len(sv.rows)
    out["strata_kept"] = OrderedDict((h, sv.k[h]) for h in strata)
    out["census"] = sorted(sv.census)
    out["shares_hand"] = OrderedDict((c, sv.ratio(ind(y == c for y in hand), ones)) for c in LETTERS)
    out["precision"], out["recall"] = OrderedDict(), OrderedDict()
    for m in MODES:
        hit = ind(mm == m and y == MODE_LETTER[m] for mm, y in zip(mode, hand))
        out["precision"][m] = sv.ratio(hit, ind(mm == m for mm in mode))
        out["recall"][m] = sv.ratio(hit, ind(y == MODE_LETTER[m] for y in hand))
    hit_x = ind(h == "X" and y == "X" for h, y in zip(rule, hand))
    out["precision"]["X (echo + degenerate)"] = sv.ratio(hit_x, ind(h == "X" for h in rule))
    out["recall"]["X (echo + degenerate)"] = sv.ratio(hit_x, ind(y == "X" for y in hand))
    out["kappa_unweighted"] = t6d.kappa_items(rule, hand, draws)
    out["kappa_weighted"] = sv.kappa_weighted(rule, hand)
    out["mode_by_label"] = OrderedDict(
        (m, OrderedDict((c, sum(1 for mm, y in zip(mode, hand) if mm == m and y == c))
                        for c in LETTERS)) for m in MODES)
    out["mode_by_label_weighted"] = OrderedDict(
        (m, OrderedDict((c, sv.total(ind(mm == m and y == c for mm, y in zip(mode, hand))))
                        for c in LETTERS)) for m in MODES)
    out["hand_by_mode"] = OrderedDict(
        (m, OrderedDict((c, sv.ratio(ind(mm == m and y == c for mm, y in zip(mode, hand)),
                                     ind(mm == m for mm in mode))) for c in LETTERS)) for m in MODES)
    return out


# ===========================================================================
# The laptop: compare (T11b.D4, D5)
# ===========================================================================

@dataclass
class Compared:
    key: dict
    key_sha: str
    items: List[dict]                       # this sample, with label and note
    t6d_items: Dict[str, List[dict]]        # arm -> T6d's labelled answers
    t6d_labels_sha: str
    t6d_results: dict                       # T6d's results file (its figures, recomputed here)
    t6d_results_sha: str
    seal: dict
    inp: Inputs


def read_t6d_labels(paths: Paths, pins: Pins, inp: Inputs) -> Tuple[Dict[str, List[dict]], str]:
    """T6d's labels file (written by T6d's --compare): its pilot sample with strata, weights,
    the rule's mode and Ankur's letter."""
    path = paths.p6d.labels
    if not path.exists():
        raise Stop(f"{path.name} is missing: T6d's --compare wrote it in data\\techqa\\human\\t6d\\")
    raw = path.read_bytes()
    sha = sha256_bytes(raw)
    if pins.t6d_labels_prefix is not None and not sha.startswith(pins.t6d_labels_prefix):
        raise Stop(f"{path.name} has sha256 {sha[:16]}..., not the {pins.t6d_labels_prefix}... T6d "
                   f"wrote")
    rows = read_jsonl(raw)
    if not rows or rows[0].get("format") != t6d.LABELS_FORMAT:
        raise Stop(f"{path.name} is not T6d's labels file")
    pilot = set(inp.t11.pilot)
    out: Dict[str, List[dict]] = {arm: [] for arm in ARMS}
    sizes: Dict[Tuple[str, str], set] = {}
    seen = set()
    for r in rows[1:]:
        if r.get("arm") not in out or r.get("qid") not in pilot or r.get("stratum") not in LETTERS \
                or r.get("label") not in LETTERS or MODE_LETTER.get(r.get("mode")) != r["stratum"]:
            raise Stop(f"{path.name}: a row is not a labelled pilot answer of T6d's draw")
        if (r["arm"], r["qid"]) in seen:
            raise Stop(f"{path.name}: an answer is labelled twice")
        seen.add((r["arm"], r["qid"]))
        if inp.modes[r["arm"]][r["qid"]]["mode"] != r["mode"]:
            raise Stop(f"{path.name}: a row has another mode than T11's table (T11's LOCK 3 found "
                       f"them equal)")
        sizes.setdefault((r["arm"], r["stratum"]), set()).add((r["N"], r["k"]))
        out[r["arm"]].append(r)
    if any(len(v) != 1 for v in sizes.values()):
        raise Stop(f"{path.name}: a stratum has two sizes")
    for (arm, h), v in sizes.items():
        n_h, k_h = next(iter(v))
        if k_h != sum(1 for r in out[arm] if r["stratum"] == h) or not 0 < k_h <= n_h:
            raise Stop(f"{path.name}: the {arm} stratum {h} does not hold its k = {k_h} answers")
    return out, sha


def read_t6d_results(paths: Paths, pins: Pins, design: Design) -> Tuple[dict, str]:
    """T6d's results file: --compare recomputes its figures from T6d's labels file."""
    path = paths.p6d.results
    if not path.exists():
        raise Stop(f"{path.name} is missing: T6d's --compare wrote it in data\\techqa\\human\\t6d\\")
    raw = path.read_bytes()
    sha = sha256_bytes(raw)
    if pins.t6d_results_prefix is not None and not sha.startswith(pins.t6d_results_prefix):
        raise Stop(f"{path.name} has sha256 {sha[:16]}..., not the {pins.t6d_results_prefix}... "
                   f"T6d wrote")
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("format") != t6d.RESULTS_FORMAT:
        raise Stop(f"{path.name} is not T6d's results file")
    if (doc.get("bootstrap") or {}).get("draws") != design.draws:
        raise Stop(f"{path.name} was computed with another number of bootstrap draws")
    return doc, sha


def compared(paths: Paths, pins: Pins, design: Design,
             t11_loader: Optional[Callable] = None) -> Compared:
    recs = read_records(paths)
    seal = record_of(recs, "seal")
    if seal is None:
        raise Stop("the sheets are not sealed yet: --compare runs only after --seal")
    _rows, index_sha, _notes = check_packet(paths)
    if index_sha != seal["index_sha256"]:
        raise Stop("out\\ holds another packet than the one sealed")
    if not paths.key.exists():
        raise Stop("t11b_key.json is missing: download it now (modal volume get --force triage-data "
                   "techqa/human/t11b/t11b_key.json data\\techqa\\human\\t11b\\)")
    kraw = paths.key.read_bytes()
    key = json.loads(kraw.decode("utf-8"))
    if key.get("format") != KEY_FORMAT:
        raise Stop("t11b_key.json is not T11-3's key")
    for code, s in SHEETS.items():
        if key["sheets"][code]["sha256"] != seal["worksheets"][code]:
            raise Stop(f"the key was not built with the sealed worksheet {s['file']}")
    if OrderedDict(key.get("allocation") or {}) != OrderedDict(design.alloc):
        raise Stop("the key's allocation is not T11b.D2's")
    inp = load(paths, pins, design, False, t11_loader)
    for name, sha in inp.shas.items():
        if key["inputs"].get(name) != sha:
            raise Stop(f"the build ran on another {name} than the one here")
    redo = draw(inp, design)
    if json.loads(json.dumps(redo.items)) != key["items"]:
        raise Stop("the draw, re-run from T11's tables, is not the key's")
    for arm in ARMS:
        if json.loads(json.dumps(redo.strata[arm])) != key["arms"][arm]["strata"]:
            raise Stop(f"the {arm} strata, re-run, are not the key's")
    items = []
    for code, s in SHEETS.items():
        path = paths.returned / s["answers"]
        if file_sha(path) != seal["files"][code]:
            raise Stop(f"returned\\{s['answers']} is not the file sealed on {seal['sealed_at']}")
        mine = [it for it in key["items"] if it["sheet"] == code]
        labels, notes, problems = t6d.parse_answers(path.read_bytes(), s["sheet_id"], len(mine))
        if problems:
            raise Stop("the sealed answers do not parse: " + "; ".join(problems[:3]))
        for it in mine:
            n = int(it["n"])
            items.append(dict(it, label=labels[n], note=notes.get(n, "")))
    t6d_items, t6d_sha = read_t6d_labels(paths, pins, inp)
    t6d_doc, t6d_res_sha = read_t6d_results(paths, pins, design)
    return Compared(key, sha256_bytes(kraw), items, t6d_items, t6d_sha, t6d_doc, t6d_res_sha,
                    seal, inp)


def pooled_rows(c: Compared, arm: str) -> Tuple[List[dict], Dict[str, int]]:
    rows, sizes = [], {}
    for r in c.t6d_items[arm]:
        rows.append(dict(r, stratum="P." + r["stratum"], frame="pilot"))
        sizes["P." + r["stratum"]] = r["N"]
    for h, s in c.key["arms"][arm]["strata"].items():
        sizes["N." + h] = s["N"]
    for r in c.items:
        if r["arm"] == arm:
            rows.append(dict(r, stratum="N." + r["stratum"], frame="non-pilot"))
    return rows, sizes


def arm_results(c: Compared, arm: str, draws: int) -> "OrderedDict":
    strata = c.key["arms"][arm]["strata"]
    mine = [r for r in c.items if r["arm"] == arm]
    sample = estimates11(mine, {h: s["N"] for h, s in strata.items()}, STRATA, draws)
    t6 = c.t6d_items[arm]
    t6d_sizes = {r["stratum"]: r["N"] for r in t6}
    pilot = estimates11(t6, t6d_sizes, LETTERS, draws)
    want = ((c.t6d_results.get("arms") or {}).get(arm) or {}).get("estimates") or {}
    got = json.loads(json.dumps(t6d._json_ready(pilot)))
    if any(got[k] != want.get(k) for k in T6D_ESTIMATES):
        raise Stop(f"{arm}: T6d's figures, recomputed from its labels file, are not the ones in "
                   f"t6d_results.json")
    rows, sizes = pooled_rows(c, arm)
    pooled = estimates11(rows, sizes, POOLED, draws)
    code, text = d5_outcome(arm, pooled["precision"]["locked_in"]["point"])
    return OrderedDict([("strata", strata), ("sample", sample), ("t6d_pilot", pilot),
                        ("pooled", pooled), ("threshold_d35", THRESHOLD[arm]),
                        ("t11b_d5", OrderedDict([("outcome", code), ("text", text)]))])


def d5_outcome(arm: str, p: float) -> Tuple[str, str]:
    """T11b.D5 (1) and (2): the pooled locked_in precision's point estimate against D35's
    threshold for the model."""
    thr = THRESHOLD[arm]
    if p is None or not np.isfinite(p):
        return "-", "not defined (no locked_in answer labelled)"
    if p >= thr:
        return "a", (f"(a) {fmt(p)} >= {thr:.3f}: T13 uses the rule's L and I classes, with L15's "
                     f"caveats and the hand-label check on the pooled sample")
    return "b", (f"(b) {fmt(p)} < {thr:.3f}: the per-mode results on the rule's labels are "
                 f"descriptive; the pooled hand labels are the primary techqa evidence")


def results_bytes(res: Dict[str, "OrderedDict"], c: Compared, draws: int) -> bytes:
    return json_bytes(t6d._json_ready(OrderedDict([
        ("format", RESULTS_FORMAT), ("prereg", PREREG),
        ("note", "one annotator; design-weighted; estimates only, no gate (T11b.D4); T11b.D5's "
                 "outcome per model"),
        ("seal", OrderedDict([("files", c.seal["files"]), ("sealed_at", c.seal["sealed_at"]),
                              ("t6d_retest_sealed_at", c.seal["t6d_retest_sealed_at"])])),
        ("key_sha256", c.key_sha), ("t6d_labels_sha256", c.t6d_labels_sha),
        ("t6d_results_sha256", c.t6d_results_sha),
        ("inputs", c.inp.shas),
        ("bootstrap", OrderedDict([("draws", draws), ("seed", SEED),
                                   ("census", "a stratum taken whole is held fixed")])),
        ("factqa_23g", FACTQA), ("arms", res)])))


def labels_bytes(c: Compared) -> bytes:
    out = [OrderedDict([("kind", "header"), ("format", LABELS_FORMAT),
                        ("note", "T11-3 and T6d: every labelled wrong answer of techqa v1.0 (one "
                                 "annotator), with its frame, stratum and design weight, for T13; "
                                 "a data file, not a report")])]
    for arm in ARMS:
        rows, sizes = pooled_rows(c, arm)
        k = Counter(r["stratum"] for r in rows)
        for r in sorted(rows, key=lambda r: (r["frame"], r["qid"])):
            out.append(OrderedDict([
                ("arm", arm), ("qid", r["qid"]), ("dataset", r["dataset"]), ("frame", r["frame"]),
                ("stratum", r["stratum"]), ("N", sizes[r["stratum"]]), ("k", k[r["stratum"]]),
                ("weight", sizes[r["stratum"]] / k[r["stratum"]]), ("mode", r["mode"]),
                ("rule_letter", MODE_LETTER[r["mode"]]), ("label", r["label"]),
                ("note", r.get("note", ""))]))
    return jsonl_bytes(out)


def _row(name: str, e: dict) -> str:
    raw = e.get("raw", (0, 0))
    return f"    {name:28} {t6d.ci_text(e):>26}   ({raw[0]} of {raw[1]})"


def report_arm(arm: str, r: "OrderedDict") -> None:
    say("")
    say(f"  {arm.upper()}")
    say("    stratum   N_h   k_h")
    for h, s in r["strata"].items():
        say(f"    {h:6} {s['N']:6d} {s['k']:5d}")
    for title, e in (("THIS SAMPLE (non-pilot frame)", r["sample"]),
                     ("T6d's SAMPLE (pilot frame), recomputed", r["t6d_pilot"]),
                     ("POOLED (both frames)", r["pooled"])):
        say(f"  {title}: {e['n']} labelled answers")
        say("    precision (the rule's class, judged the same by hand):")
        for m in ("locked_in", "interleaving", "inconsistent", "echo", "degenerate",
                  "X (echo + degenerate)"):
            say(_row(m, e["precision"][m]))
        say("    recall:")
        for m in ("locked_in", "interleaving", "inconsistent", "X (echo + degenerate)"):
            say(_row(m, e["recall"][m]))
        ku, kw = e["kappa_unweighted"], e["kappa_weighted"]
        say(f"    kappa, rule letter against hand letter: unweighted {t6d.ci_text(ku)};")
        say(f"           design-weighted {t6d.ci_text(kw)}")
        say("    hand letters by the rule's mode (design-weighted shares; raw counts):")
        say(f"      {'':14}" + "".join(f"{x:>8}" for x in LETTERS) + f"{'n':>6}")
        for m in MODES:
            hb, raw = e["hand_by_mode"][m], e["mode_by_label"][m]
            say(f"      {m:14}" + "".join(f"{fmt(hb[x]['point']):>8}" for x in LETTERS)
                + f"{sum(raw.values()):6d}")
        say("    hand class shares: " + ", ".join(f"{x} {fmt(e['shares_hand'][x]['point'])}"
                                                  for x in LETTERS))
    fq = FACTQA[arm]["precision"]
    say(f"  for comparison: fact QA (23g, one annotator) locked_in {fq['locked_in'][0]:.3f}, "
        f"interleaving {fq['interleaving'][0]:.3f}; D35's threshold {r['threshold_d35']:.3f} "
        f"(information)")
    say(f"  T11b.D5: {r['t11b_d5']['text']}")


def run_compare(paths: Optional[Paths] = None, pins: Optional[Pins] = None,
                design: Optional[Design] = None, t11_loader: Optional[Callable] = None) -> int:
    paths, pins, design = paths or Paths(), pins or Pins(), design or Design()
    banner("compare: the rule's letters against Ankur's sealed labels, and pooled with T6d")
    report = paths.report("stepT11b_compare.txt")
    try:
        c = compared(paths, pins, design, t11_loader)
        res = OrderedDict((arm, arm_results(c, arm, design.draws)) for arm in ARMS)
        out = OrderedDict([(paths.results, results_bytes(res, c, design.draws)),
                           (paths.labels, labels_bytes(c))])
        problems, _status = t6d.write_once(out)
        if problems:
            raise Stop("; ".join(problems) + ". Nothing was written")
    except (Stop, t11.Stop, t6d.Stop) as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say(f"  sealed {c.seal['sealed_at']} (T6d's retest sealed {c.seal['t6d_retest_sealed_at']}); "
        f"one annotator")
    say(f"  key {c.key_sha[:16]}...: the draw, re-run from T11's tables, is the key's")
    say(f"  T6d's labels {c.t6d_labels_sha[:16]}...: its figures, recomputed here, are those of "
        f"t6d_results.json")
    say(f"  ({c.t6d_results_sha[:16]}...), every estimate and interval")
    say("  Estimates only, no gate (T11b.D4). Design-weighted, with a stratified bootstrap 95%")
    say(f"  interval ({design.draws} draws, seed {SEED}).")
    for arm in ARMS:
        report_arm(arm, res[arm])
    say("")
    say(f"  FILES  {paths.results.name}  sha256 {file_sha(paths.results)}")
    say(f"         {paths.labels.name}  sha256 {file_sha(paths.labels)}  (holds the notes: a data "
        f"file)")
    say("  (A6: no question, gold, answer, qid or note is printed here.)")
    say("=" * 78)
    say("  RESULT: COMPARED - send this report to Claude.")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# Tests - T11's test world (invented items, stand-in trajectories)
# ===========================================================================

SECRETS = t11.SECRETS
T10_TEST_BASE = OrderedDict([(("term", "correct"), 1), (("term", "wrong"), 1),
                             (("number", "correct"), 1), (("number", "wrong"), 1),
                             (("code", "correct"), 1), (("code", "wrong"), 1)])


class _World:
    """T11's test world after a T11-2 PASS, plus T6d's labels file and seals file."""

    def __init__(self, case: unittest.TestCase, retest_sealed: bool = True):
        self.w = t11._World(case)
        assert self.w.run() == 0, self.w.report()
        p = self.w.paths
        self.paths = Paths(data_dir=p.data_dir, out_dir=p.out_dir, scripts_dir=HERE)
        self.design = Design(alloc=OrderedDict([("L", 2), ("I", 1), ("C", 2), ("Xd", 1), ("Xe", 1)]),
                             draws=200, t10_base=T10_TEST_BASE)
        self.pins = Pins(t11_tables={a: sha256_bytes(p.modes(a).read_bytes()) for a in ARMS},
                         t11_counts=sha256_bytes(p.counts.read_bytes()), t6d_labels_prefix=None,
                         t6d_results_prefix=None, t11=self.w.pins)
        self.write_t6d_labels()
        self.write_t6d_seals(retest_sealed)

    def modes(self, arm: str) -> Dict[str, dict]:
        rows = self.w.table(arm)[1:]
        return {r["qid"]: r for r in rows}

    def write_t6d_labels(self, change: Optional[Callable] = None, results: bool = False) -> None:
        """A T6d-format labels file: every measured pilot wrong answer, each its own
        stratum's member, labelled with the rule's letter (L for degenerate)."""
        out = [OrderedDict([("kind", "header"), ("format", t6d.LABELS_FORMAT), ("note", "x")])]
        for arm in ARMS:
            m = self.modes(arm)
            pilot = [q for q in self.w.pilot if not m[q]["correct"] and not m[q]["empty"]]
            by_h = Counter(m[q]["letter"] for q in pilot)
            more = {"L": 3}                          # T6d's L stratum sampled, not taken whole
            for q in pilot:
                h = m[q]["letter"]
                label = "L" if m[q]["mode"] == "degenerate" else h
                n_h = by_h[h] + more.get(h, 0)
                out.append(OrderedDict([
                    ("sheet", "A" if arm == "llada" else "B"), ("n", "001"), ("arm", arm),
                    ("dataset", m[q]["dataset"]), ("qid", q), ("stratum", h), ("mode", m[q]["mode"]),
                    ("N", n_h), ("k", by_h[h]), ("weight", n_h / by_h[h]), ("label", label),
                    ("note", "SECRETN pilot")]))
        if change:
            change(out)
        write_atomic(self.paths.p6d.labels, jsonl_bytes(out))
        if change is None or results:
            self.write_t6d_results(out[1:])

    def write_t6d_results(self, rows: Sequence[dict]) -> None:
        """T6d's results file as T6d's --compare writes its estimates: T6d's own
        `estimates` on the labelled rows, in the labels file's order."""
        arms = OrderedDict()
        for arm in ARMS:
            mine = [r for r in rows if r["arm"] == arm]
            arms[arm] = OrderedDict([("estimates", t6d.estimates(
                mine, {r["stratum"]: r["N"] for r in mine}, self.design.draws))])
        doc = OrderedDict([("format", t6d.RESULTS_FORMAT),
                           ("bootstrap", OrderedDict([("draws", self.design.draws)])),
                           ("arms", arms)])
        write_atomic(self.paths.p6d.results, json_bytes(t6d._json_ready(doc)))

    def write_t6d_seals(self, retest_sealed: bool) -> None:
        recs = [{"format": "techqa-t6d-seal/1", "kind": "seal", "sealed_at": "2026-11-11T19:26:59+05:30"}]
        if retest_sealed:
            recs.append({"format": "techqa-t6d-seal/1", "kind": "retest_seal",
                         "sealed_at": "2026-11-25T20:00:00+05:30"})
        write_atomic(self.paths.p6d.seals, jsonl_bytes(recs))

    def run(self, fn, **kw):
        QUIET[0] = True
        try:
            return fn(paths=self.paths, **kw)
        finally:
            QUIET[0] = False

    def build(self, **kw) -> int:
        return self.run(run_build, pins=kw.pop("pins", self.pins), design=self.design,
                        tokenizers=lambda arm: t6d.StubTokenizer(), t11_loader=self.w.loader, **kw)

    def compare(self, **kw) -> int:
        return self.run(run_compare, pins=kw.pop("pins", self.pins), design=self.design,
                        t11_loader=self.w.loader, **kw)

    def key(self) -> dict:
        return json.loads(self.paths.key.read_text(encoding="utf-8"))

    def fill(self, change: Optional[Dict[Tuple[str, int], str]] = None, crlf: bool = True) -> None:
        """Answer every item with the rule's letter (L on a degenerate answer), except the
        (sheet, n) in `change`."""
        key = self.key()
        for code, s in SHEETS.items():
            mine = {int(it["n"]): it for it in key["items"] if it["sheet"] == code}
            lines = (self.paths.outbox / s["answers"]).read_text(encoding="utf-8").split("\n")
            out = []
            for ln in lines:
                m = re.match(r"^(\d{3}) \[ \]", ln)
                if m:
                    n = int(m.group(1))
                    it = mine[n]
                    x = "L" if it["mode"] == "degenerate" else MODE_LETTER[it["mode"]]
                    x = (change or {}).get((code, n), x)
                    ln = f"{n:03d} [{x}]  note: SECRETN {n}"
                out.append(ln)
            write_atomic(self.paths.returned / s["answers"],
                         ("\r\n" if crlf else "\n").join(out).encode("utf-8"))

    def report(self, name: str) -> str:
        return self.paths.report(name).read_text(encoding="utf-8")


class TestPins(unittest.TestCase):

    def test_pins(self):
        self.assertEqual(lf_sha256(T11_SCRIPT), T11_SHA256)
        real = Pins()
        self.assertEqual(real.t11_tables, {
            "llada": "f2a4f0f6e8358489fe8fd0ca1f8c264bde584dc5fa12ef4b1a1247d9fc2998bc",
            "dream": "e9635644a3b5d7c73f39789cc2c30608ca7a030c3623cd6b952e361b87e67cfb"})
        self.assertEqual(real.t11_counts,
                         "61c008aa26bab82350ec9403a2cd173cdf94f2492a82adc786eef8c691fb1a3b")
        self.assertEqual((real.t6d_labels_prefix, real.t6d_results_prefix), ("dfa24213", "4131a673"))
        self.assertEqual(real.briefing, BRIEFING_SHA256)
        self.assertEqual((real.t11.key_prefix, real.t11.measures_prefix), ("68509fde", "ee7cf6ff"))
        d = Design()
        self.assertEqual((list(d.alloc.items()), d.draws, d.t10_base, d.t10_cap),
                         (list(ALLOCATION.items()), 10_000, t10.BASE_ALLOCATION, 50))
        self.assertEqual((DRAW_SEED, ORDER_SEED), ("techqa-T11b:20260909:", "techqa-T11b-order:20260909:"))
        self.assertEqual(sum(ALLOCATION.values()), 68)
        self.assertEqual(STRATUM_OF_MODE, {"locked_in": "L", "interleaving": "I", "inconsistent": "C",
                                           "degenerate": "Xd", "echo": "Xe"})
        self.assertEqual(set(STRATUM_OF_MODE), set(MODES))
        self.assertEqual(list(ALLOCATION.items()),
                         [("L", 30), ("I", 10), ("C", 12), ("Xd", 8), ("Xe", 8)])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tiny_step.py"
            path.write_bytes(b"X = 2\r\n")
            with self.assertRaises(SystemExit):
                load_pinned("tiny_other_for_t11b", path, "0" * 64)
            self.assertEqual(load_pinned("tiny_for_t11b", path,
                                         hashlib.sha256(b"X = 2\n").hexdigest()).X, 2)
            with self.assertRaises(SystemExit):
                load_pinned("tiny_none_for_t11b", Path(d) / "none.py", "0" * 64)


    def test_d5_outcome(self):
        for arm in ARMS:
            thr = THRESHOLD[arm]
            self.assertEqual(d5_outcome(arm, thr)[0], "a")                 # at the threshold
            self.assertEqual(d5_outcome(arm, 1.0)[0], "a")
            self.assertEqual(d5_outcome(arm, np.nextafter(thr, 0))[0], "b")
            self.assertEqual(d5_outcome(arm, 0.0)[0], "b")
            self.assertEqual(d5_outcome(arm, float("nan"))[0], "-")
            self.assertEqual(d5_outcome(arm, None)[0], "-")
        self.assertIn("primary techqa evidence", d5_outcome("llada", 0.2)[1])
        self.assertIn("T13 uses the rule's L and I classes", d5_outcome("dream", 0.5)[1])

    def test_briefing_problem(self):
        b = b"a briefing"
        full = {c: 68 for c in SHEETS}
        self.assertIsNone(briefing_problem(b, full, sha256_bytes(b)))
        self.assertIn("not the one the pre-registration records",
                      briefing_problem(b + b"x", full, sha256_bytes(b)))
        self.assertIsNone(briefing_problem(b + b"x", dict(full, B=67), sha256_bytes(b)))
        self.assertIsNone(briefing_problem(b + b"x", full, None))


class TestStatistics(unittest.TestCase):

    def test_t6d_figures_on_four_strata(self):
        """Survey11 and estimates11 on T6d's four strata = T6d's own estimates, exactly."""
        rng = np.random.default_rng(7)
        rows, sizes = [], {"L": 40, "I": 9, "C": 30, "X": 25}
        modes = {"L": ["locked_in"], "I": ["interleaving"], "C": ["inconsistent"],
                 "X": ["echo", "degenerate"]}
        for h, k in (("L", 12), ("I", 9), ("C", 7), ("X", 6)):
            for i in range(k):
                rows.append({"stratum": h, "mode": modes[h][i % len(modes[h])],
                             "label": LETTERS[int(rng.integers(0, 4))]})
        want = t6d.estimates(rows, sizes, 300)
        got = estimates11(rows, sizes, LETTERS, 300)
        for k in ("n", "strata_kept", "census", "shares_hand", "precision", "recall",
                  "kappa_unweighted", "kappa_weighted", "mode_by_label", "mode_by_label_weighted"):
            self.assertEqual(json.dumps(t6d._json_ready(got[k])),
                             json.dumps(t6d._json_ready(want[k])), k)
        hb = got["hand_by_mode"]["locked_in"]
        self.assertAlmostEqual(hb["L"]["point"], got["precision"]["locked_in"]["point"])
        with self.assertRaisesRegex(Stop, "not one of the strata"):
            Survey11(rows + [{"stratum": "Q", "mode": "echo", "label": "X"}], sizes, LETTERS)


class TestFlow(unittest.TestCase):

    def test_build_fill_seal_compare(self):
        w = _World(self)
        self.assertEqual(w.build(), 0, w.report("stepT11b_build.txt"))
        rep = w.report("stepT11b_build.txt")
        self.assertIn("RESULT: BUILT", rep)
        for s in SECRETS:
            self.assertNotIn(s, rep)
        key = w.key()
        modes = {a: w.modes(a) for a in ARMS}
        for it in key["items"]:
            r = modes[it["arm"]][it["qid"]]
            self.assertEqual(r["origin"], "T8")
            self.assertFalse(r["correct"] or r["empty"])
            self.assertEqual(STRATUM_OF_MODE[r["mode"]], it["stratum"])
        sheets = {c: (w.paths.outbox / s["file"]).read_text(encoding="utf-8") for c, s in SHEETS.items()}
        for c, text in sheets.items():
            for it in key["items"]:
                self.assertNotIn(it["qid"], text)
            for word in ("locked_in", "stable_top3", "degenerate"):
                self.assertNotIn(word, text)
        self.assertIn("T6d's retest", (w.paths.outbox / BRIEFING).read_text(encoding="utf-8"))
        # every block is its own item's: T6d's render_block on the item's trajectory, in order
        code = t6d.load_code(w.paths.p6d, t6d.Pins())
        for c, sh in SHEETS.items():
            arm = sh["arm"]
            mine = [it for it in key["items"] if it["sheet"] == c]
            view = types.SimpleNamespace(items=w.w.items, records=w.w.records,
                                         manifests=w.w.manifests, answers=w.w.answers,
                                         verdicts=w.w.verdicts,
                                         wrong={arm: sorted(it["qid"] for it in mine)})
            m = t6d.measure_arm(arm, view, w.paths.p6d, code, t6d.StubTokenizer())
            want = [t6d.render_block(code.m23g, int(it["n"]), len(mine), it["dataset"],
                                     w.w.records[it["qid"]], w.w.answers[arm][it["qid"]]["answer"],
                                     m.texts[it["qid"]]) for it in mine]
            _head, got, _tail = t6d.split_blocks(sheets[c], code.m23g.WIDTH)
            self.assertEqual(got, want, c)
            heads = [ln for ln in sheets[c].split("\n") if t6d.ITEM_HEAD_RE.match(ln)]
            self.assertEqual([t6d.ITEM_HEAD_RE.match(ln).group(1) for ln in heads],
                             [f"{i:03d}" for i in range(1, len(mine) + 1)])
            self.assertIn(f"sheet-id: {sh['sheet_id']}-ankur",
                          (w.paths.outbox / sh["answers"]).read_text(encoding="utf-8"))
        # the draw: T10's sheet answers are left out
        t10_key = json.loads(w.w.paths.p10.key.read_text(encoding="utf-8"))
        on_sheet = {(r["arm"], r["qid"]) for r in t10_key["items"]}
        self.assertTrue(on_sheet)
        self.assertFalse(on_sheet & {(it["arm"], it["qid"]) for it in key["items"]})
        # a rebuild reproduces every byte
        before = {p: p.read_bytes() for p in w.paths.t11b.rglob("*") if p.is_file()}
        self.assertEqual(w.build(), 0)
        self.assertIn("(unchanged)", w.report("stepT11b_build.txt"))
        self.assertEqual({p: p.read_bytes() for p in w.paths.t11b.rglob("*") if p.is_file()}, before)
        # the laptop
        self.assertEqual(w.run(run_check), 1)                         # nothing returned yet
        w.fill()
        self.assertEqual(w.run(run_check), 0, w.report("stepT11b_check.txt"))
        self.assertEqual(w.run(run_seal), 0, w.report("stepT11b_seal.txt"))
        self.assertEqual(w.compare(), 0, w.report("stepT11b_compare.txt"))
        for name in ("stepT11b_check.txt", "stepT11b_seal.txt", "stepT11b_compare.txt"):
            rep = w.report(name)
            for s in SECRETS:
                self.assertNotIn(s, rep, name)
            for it in key["items"]:
                self.assertNotIn(it["qid"], rep, name)
        res = json.loads(w.paths.results.read_text(encoding="utf-8"))
        for arm in ARMS:
            a = res["arms"][arm]
            for part in ("sample", "pooled"):
                prec = a[part]["precision"]
                self.assertEqual(prec["locked_in"]["point"], 1.0, (arm, part))
                self.assertEqual(prec["degenerate"]["point"], 0.0, (arm, part))   # all read as L
            self.assertEqual(a["t11b_d5"]["outcome"], "a")
            self.assertEqual(a["sample"]["n"], sum(1 for it in key["items"] if it["arm"] == arm))
            self.assertEqual(a["pooled"]["n"], a["sample"]["n"] + a["t6d_pilot"]["n"])
            hb = a["pooled"]["hand_by_mode"]["degenerate"]
            if a["pooled"]["mode_by_label"]["degenerate"]["L"]:
                self.assertEqual(hb["L"]["point"], 1.0)
        labels = read_jsonl(w.paths.labels.read_bytes())
        self.assertEqual(labels[0]["format"], LABELS_FORMAT)
        body = labels[1:]
        self.assertEqual(len(body), sum(res["arms"][a]["pooled"]["n"] for a in ARMS))
        t6 = read_jsonl(w.paths.p6d.labels.read_bytes())[1:]
        for arm in ARMS:
            rows = [r for r in body if r["arm"] == arm]
            self.assertEqual(sum(1 for r in rows if r["frame"] == "pilot"),
                             sum(1 for r in t6 if r["arm"] == arm))
            for h in {r["stratum"] for r in rows}:
                mine = [r for r in rows if r["stratum"] == h]
                self.assertEqual({r["k"] for r in mine}, {len(mine)})
                self.assertAlmostEqual(sum(r["weight"] for r in mine), mine[0]["N"])
                if h.startswith("N."):
                    self.assertEqual(mine[0]["N"], key["arms"][arm]["strata"][h[2:]]["N"])
                else:
                    self.assertEqual(mine[0]["N"], next(r["N"] for r in t6 if r["arm"] == arm
                                                        and r["stratum"] == h[2:]))
            # the estimates by hand from the labels file's weights: pooled, and each frame alone
            for part, keep in (("pooled", lambda r: True), ("sample", lambda r: r["frame"] != "pilot"),
                               ("t6d_pilot", lambda r: r["frame"] == "pilot")):
                sub = [r for r in rows if keep(r)]
                for mm in MODES:
                    den = sum(r["weight"] for r in sub if r["mode"] == mm)
                    num = sum(r["weight"] for r in sub if r["mode"] == mm
                              and r["label"] == MODE_LETTER[mm])
                    got = res["arms"][arm][part]["precision"][mm]["point"]
                    if den:
                        self.assertAlmostEqual(got, num / den, places=6, msg=(arm, part, mm))
                    else:
                        self.assertIsNone(got)
                shares = res["arms"][arm][part]["shares_hand"]
                tot = sum(r["weight"] for r in sub)
                for x in LETTERS:
                    self.assertAlmostEqual(shares[x]["point"],
                                           sum(r["weight"] for r in sub if r["label"] == x) / tot,
                                           places=6, msg=(arm, part, x))
        # compare again: the same files; a changed answer sheet after the seal is refused
        self.assertEqual(w.compare(), 0)
        w.fill(change={("A", 1): "C"})
        self.assertNotEqual(w.compare(), 0)
        self.assertIn("is not the file sealed", w.report("stepT11b_compare.txt"))

    def test_seal_waits_for_t6d_retest(self):
        w = _World(self, retest_sealed=False)
        self.assertEqual(w.build(), 0, w.report("stepT11b_build.txt"))
        w.fill()
        self.assertEqual(w.run(run_check), 0)
        self.assertIn("T6d's retest is not sealed yet", w.report("stepT11b_check.txt"))
        self.assertNotEqual(w.run(run_seal), 0)
        self.assertIn("T6d's retest is not sealed yet", w.report("stepT11b_seal.txt"))
        self.assertFalse(w.paths.seals.exists())
        w.write_t6d_seals(True)
        self.assertEqual(w.run(run_seal), 0)
        rec = record_of(read_records(w.paths), "seal")
        self.assertEqual(rec["t6d_retest_sealed_at"], "2026-11-25T20:00:00+05:30")
        w.fill(change={("B", 1): "I"})
        self.assertNotEqual(w.run(run_seal), 0)                       # a sealed sheet is final
        self.assertIn("refused", w.report("stepT11b_seal.txt"))

    def test_estimates_follow_the_labels(self):
        w = _World(self)
        self.assertEqual(w.build(), 0)
        key = w.key()
        flip = {}
        for it in key["items"]:
            if it["mode"] == "locked_in":
                flip[(it["sheet"], int(it["n"]))] = "C"              # every rule L read as C
        w.fill(change=flip)
        self.assertEqual(w.run(run_seal), 0)
        self.assertEqual(w.compare(), 0, w.report("stepT11b_compare.txt"))
        res = json.loads(w.paths.results.read_text(encoding="utf-8"))
        for arm in ARMS:
            a = res["arms"][arm]
            self.assertEqual(a["sample"]["precision"]["locked_in"]["point"], 0.0)
            pooled = a["pooled"]["precision"]["locked_in"]["point"]
            self.assertLess(pooled, 1.0)
            self.assertEqual(a["t11b_d5"]["outcome"], "a" if pooled >= THRESHOLD[arm] else "b")
        self.assertIn("T11b.D5: (", w.report("stepT11b_compare.txt"))

    def test_input_checks(self):
        w = _World(self)
        good = w.pins
        for pins, msg in ((replace(good, t11_tables={"llada": "0" * 64,
                                                     "dream": good.t11_tables["dream"]}),
                           "not T11-2's"),
                          (replace(good, t11_counts="0" * 64), "t11_counts.json has sha256")):
            self.assertNotEqual(w.build(pins=pins), 0)
            self.assertIn(msg, w.report("stepT11b_build.txt"))
        # T10's sheet must rebuild as T10 recorded it
        w2 = Design(alloc=w.design.alloc, draws=200, t10_base=OrderedDict(
            (h, 2) for h in T10_TEST_BASE))
        self.assertNotEqual(w.run(run_build, pins=good, design=w2,
                                  tokenizers=lambda arm: t6d.StubTokenizer(),
                                  t11_loader=w.w.loader), 0)
        self.assertIn("T10's sheet cannot be rebuilt", w.report("stepT11b_build.txt"))
        self.assertFalse(w.paths.t11b.exists())

    def test_table_checks(self):
        w = _World(self)
        table = w.paths.p11.modes("dream")
        good = table.read_bytes()
        lines = good.decode("utf-8").splitlines()

        def put(fix):
            rows = [json.loads(x) for x in lines]
            fix(rows)
            b = jsonl_bytes(rows)
            write_atomic(table, b)
            return replace(w.pins, t11_tables=dict(w.pins.t11_tables, dream=sha256_bytes(b)))
        for fix, msg in ((lambda rows: rows[0].update(format="x"), "not T11's table"),
                         (lambda rows: rows[0]["inputs"].update({"frame qids": "x"}),
                          "made from other inputs"),
                         (lambda rows: rows.pop(), "not T11's table"),
                         (lambda rows: rows.insert(1, rows.pop()), "one row per v1.0 item"),
                         (lambda rows: rows[2].update(correct=not rows[2]["correct"]),
                          "its verdicts are not T10's"),
                         (lambda rows: rows[0].update(arm="llada"), "not T11's table for dream"),
                         (lambda rows: rows[0].update(n=rows[0]["n"] + 1), "not T11's table for dream")):
            pins = put(fix)
            self.assertNotEqual(w.build(pins=pins), 0)
            self.assertIn(msg, w.report("stepT11b_build.txt"))
        write_atomic(table, good)
        table.unlink()
        self.assertNotEqual(w.build(), 0)
        self.assertIn("t11_modes_dream.jsonl is missing", w.report("stepT11b_build.txt"))
        write_atomic(table, good)
        counts = w.paths.p11.counts
        cgood = counts.read_bytes()
        doc = json.loads(cgood.decode("utf-8"))
        for fix in (lambda d: d.update(certified=False), lambda d: d.update(format="x")):
            d = json.loads(json.dumps(doc))
            fix(d)
            write_atomic(counts, json_bytes(d))
            self.assertNotEqual(w.build(pins=replace(w.pins, t11_counts=sha256_bytes(json_bytes(d)))), 0)
            self.assertIn("is not T11's certified counts file", w.report("stepT11b_build.txt"))
        counts.unlink()
        self.assertNotEqual(w.build(), 0)
        self.assertIn("t11_counts.json is missing", w.report("stepT11b_build.txt"))
        write_atomic(counts, cgood)
        self.assertEqual(w.build(), 0, w.report("stepT11b_build.txt"))

    def test_lock4_catches_a_changed_trajectory(self):
        w = _World(self)
        self.assertEqual(w.build(), 0)
        key = w.key()
        it = next(i for i in key["items"] if i["arm"] == "llada")
        shutil.rmtree(w.paths.t11b)
        path = w.paths.data_dir / w.w.manifests["llada"][it["qid"]]["file"]
        good = path.read_bytes()
        t6d.scenario_traj("llada", w.w.items[it["qid"]], "incons").save(path)
        self.assertNotEqual(w.build(), 0)
        rep = w.report("stepT11b_build.txt")
        self.assertIn("LOCK 4: llada file: 1 answer(s)", rep)
        self.assertIn("LOCK 3 - the draw", rep)                       # LOCKs 1-3 were reported
        self.assertFalse(w.paths.t11b.exists())
        # the same trajectory file, but T11's row says otherwise: the measures are compared too
        path.write_bytes(good)
        real = t6d.measure_arm

        def shifted(arm, inp, p, code, tok):
            m = real(arm, inp, p, code, tok)
            if arm == "dream":
                q = sorted(m.rows)[0]
                m.rows[q] = OrderedDict(m.rows[q], copy_run=m.rows[q]["copy_run"] + 1)
            return m
        with mock.patch.object(t6d, "measure_arm", shifted):
            self.assertNotEqual(w.build(), 0)
        self.assertIn("dream: a drawn trajectory does not give T11's measures and mode",
                      w.report("stepT11b_build.txt"))
        self.assertFalse(w.paths.t11b.exists())
        real_render = t6d.render_block

        def with_qid(*a):
            return real_render(*a) + ["  phy_71001"]                       # a qid of v1.0
        with mock.patch.object(t6d, "render_block", with_qid):
            self.assertNotEqual(w.build(), 0)
        self.assertIn("forbidden name(s) on the sheet", w.report("stepT11b_build.txt"))
        real_build = t10.build
        for name in (t10.KEY, t10.SHEET):
            def other(*a, name=name):
                b = real_build(*a)
                b.files[name] = b.files[name] + b" "
                return b
            with mock.patch.object(t10, "build", other):
                self.assertNotEqual(w.build(), 0)
            self.assertIn("T10's sheet cannot be rebuilt", w.report("stepT11b_build.txt"))
        self.assertFalse(w.paths.t11b.exists())
        with mock.patch.object(t6d, "lock_sheets", lambda *a: ["sheet A: a line of 101 characters"]):
            self.assertNotEqual(w.build(), 0)
        self.assertIn("LOCK 4: sheet A: a line of 101 characters", w.report("stepT11b_build.txt"))
        with mock.patch.object(sys.modules[__name__], "briefing_problem", lambda *a: "the briefing x"):
            self.assertNotEqual(w.build(), 0)
        self.assertIn("LOCK 4: the briefing x", w.report("stepT11b_build.txt"))
        self.assertFalse(w.paths.t11b.exists())
        self.assertEqual(w.build(), 0)
        self.assertEqual(w.key(), key)
        brief = w.paths.outbox / BRIEFING
        brief.write_bytes(brief.read_bytes() + b"x")
        self.assertNotEqual(w.build(), 0)
        self.assertIn("T11b_briefing.txt already exists with DIFFERENT content",
                      w.report("stepT11b_build.txt"))

    def test_briefing(self):
        """T6d's briefing word for word, but for T11-3's framing; the pin for 68 + 68."""
        code = t6d.load_code(t6d.Paths(), t6d.Pins())
        text = briefing_text(code.m23g, 68, 68)
        how_to_read, order = t6d.briefing_parts(code.m23g)
        self.assertIn(how_to_read + order, text)
        t6 = t6d.NEW_TOP + t6d.NEW_TAIL
        para = t6[t6.index("Every item is"):t6.index("RULES")]
        self.assertIn(para, TOP)
        answer = t6d.NEW_TAIL[t6d.NEW_TAIL.index("HOW TO ANSWER"):].replace("T6d_answers", "T11b_answers")
        self.assertTrue(text.endswith(answer))
        rules = t6d.NEW_TAIL[:t6d.NEW_TAIL.index("HOW TO ANSWER")]
        for part in (rules[rules.index("1. Work alone"):rules.index("2. ")],
                     rules[rules.index("2. Use no AI"):rules.index(" The key and")],
                     "3. Sheet A first, then sheet B.",
                     "   Breaks, and several sittings per sheet, are fine.\n",
                     rules[rules.index("4. Every item"):rules.index("5. ")],
                     "5. A sheet you have sealed is final."):
            self.assertIn(part, TAIL, part)
        self.assertIn("Do not open t6d_labels.jsonl", text)
        self.assertIn("T6d's retest is sealed (on or after 2026-11-25,\n   19:27 IST)", text)
        own = TOP.format(n_a=68, n_b=68) + TAIL                     # 23g's part is 23g's
        self.assertLessEqual(max(len(ln) for ln in own.split("\n")),
                             max(len(ln) for ln in t6.split("\n")))     # 73, T6d's rule 1
        self.assertEqual(sha256_bytes(text.encode("utf-8")), BRIEFING_SHA256)
        for name in [BRIEFING] + [s[k] for s in SHEETS.values() for k in ("file", "answers")]:
            self.assertTrue(_INDEX_ROW.match(f"{name:<30} {1:>9,}  {'0' * 64}"), name)

    def test_compare_checks(self):
        w = _World(self)
        self.assertEqual(w.build(), 0)
        w.fill()
        self.assertNotEqual(w.compare(), 0)
        self.assertIn("not sealed yet", w.report("stepT11b_compare.txt"))
        self.assertEqual(w.run(run_seal), 0)
        kraw = w.paths.key.read_bytes()
        key = json.loads(kraw.decode("utf-8"))
        key["items"][0]["stratum"] = "C" if key["items"][0]["stratum"] != "C" else "L"
        write_atomic(w.paths.key, json_bytes(key))
        self.assertNotEqual(w.compare(), 0)
        self.assertIn("is not the key's", w.report("stepT11b_compare.txt"))
        write_atomic(w.paths.key, kraw)
        labels = w.paths.p6d.labels
        good = labels.read_bytes()

        def pair(rows):
            """Two rows of one arm and stratum."""
            for i in range(1, len(rows)):
                for j in range(i + 1, len(rows)):
                    if (rows[i]["arm"], rows[i]["stratum"]) == (rows[j]["arm"], rows[j]["stratum"]):
                        return i, j

        def same_stratum(rows, i):
            return [r for r in rows[1:] if (r["arm"], r["stratum"]) == (rows[i]["arm"],
                                                                        rows[i]["stratum"])]
        for change, msg in ((lambda rows: rows[0].update(format="x"), "not T6d's labels file"),
                            (lambda rows: rows[1].update(label="Q"), "not a labelled pilot answer"),
                            (lambda rows: rows[1].update(qid="bio_71003"),        # not a pilot qid
                             "not a labelled pilot answer"),
                            (lambda rows: rows[1].update(mode="interleaving"),    # not its stratum
                             "not a labelled pilot answer"),
                            (lambda rows: rows.append(dict(rows[1])), "labelled twice"),
                            (lambda rows: rows[1].update(mode="echo", stratum="X")
                             if rows[1]["mode"] != "echo" else rows[1].update(mode="locked_in",
                                                                              stratum="L"),
                             "another mode than T11's"),
                            (lambda rows: rows[pair(rows)[0]].update(N=rows[pair(rows)[0]]["N"] + 1),
                             "two sizes"),
                            (lambda rows: [r.update(k=r["k"] + 1) for r in same_stratum(rows, 1)],
                             "does not hold its k"),
                            (lambda rows: rows.pop(pair(rows)[1]), "does not hold its k"),
                            (lambda rows: rows[1].update(label="I" if rows[1]["label"] != "I" else "C"),
                             "are not the ones in t6d_results.json")):
            w.write_t6d_labels(change)
            self.assertNotEqual(w.compare(), 0, msg)
            self.assertIn(msg, w.report("stepT11b_compare.txt"))
        write_atomic(labels, good)
        self.assertNotEqual(w.compare(pins=replace(w.pins, t6d_labels_prefix="00000000")), 0)
        self.assertIn("t6d_labels.jsonl has sha256", w.report("stepT11b_compare.txt"))
        labels.unlink()
        self.assertNotEqual(w.compare(), 0)
        self.assertIn("t6d_labels.jsonl is missing", w.report("stepT11b_compare.txt"))
        write_atomic(labels, good)
        # T6d's results: its figures must come out again from its labels file
        results = w.paths.p6d.results
        rgood = results.read_bytes()
        doc = json.loads(rgood.decode("utf-8"))
        for fix, msg in ((lambda d: d.update(format="x"), "not T6d's results file"),
                         (lambda d: d["bootstrap"].update(draws=10_000), "number of bootstrap draws"),
                         (lambda d: d["arms"]["dream"]["estimates"]["kappa_unweighted"].update(
                             ci=[0.0, 1.0]),
                          "dream: T6d's figures, recomputed from its labels file, are not the ones")):
            d = json.loads(json.dumps(doc))
            fix(d)
            write_atomic(results, json_bytes(d))
            self.assertNotEqual(w.compare(), 0, msg)
            self.assertIn(msg, w.report("stepT11b_compare.txt"))
        write_atomic(results, rgood)
        self.assertNotEqual(w.compare(pins=replace(w.pins, t6d_results_prefix="00000000")), 0)
        self.assertIn("t6d_results.json has sha256", w.report("stepT11b_compare.txt"))
        results.unlink()
        self.assertNotEqual(w.compare(), 0)
        self.assertIn("t6d_results.json is missing", w.report("stepT11b_compare.txt"))
        write_atomic(results, rgood)
        w.paths.key.unlink()
        self.assertNotEqual(w.compare(), 0)
        self.assertIn("t11b_key.json is missing", w.report("stepT11b_compare.txt"))
        write_atomic(w.paths.key, kraw)
        self.assertEqual(w.compare(), 0, w.report("stepT11b_compare.txt"))

    def test_frame_and_lock_draw(self):
        w = _World(self)
        inp = load(w.paths, w.pins, w.design, True, w.w.loader)
        sample = draw(inp, w.design)
        self.assertEqual(lock_draw(sample, inp), [])
        frames, left = frame_of(inp)
        for arm in ARMS:
            m = inp.modes[arm]
            wrong = [q for q in m if not m[q]["correct"]]
            self.assertEqual(sum(len(v) for v in frames[arm].values()) + sum(left[arm].values()),
                             len(wrong))
            self.assertEqual(left[arm]["pilot"], sum(1 for q in wrong if q in set(inp.t11.pilot)))
            self.assertEqual(left[arm]["on T10's sheet"],
                             sum(1 for a, q in inp.t10_sheet if a == arm and not m[q]["correct"]
                                 and m[q]["origin"] == "T8" and not m[q]["empty"]))
        self.assertGreater(left["dream"]["empty"], 0)
        # a forged draw: each kind of answer that must not be on a sheet
        dm = inp.modes["dream"]
        cases = (("dream", next(q for q in sorted(dm) if dm[q]["origin"] == "T6b"), "a pilot answer"),
                 ("dream", next(q for a, q in sorted(inp.t10_sheet) if a == "dream"),
                  "on T10's sheet"),
                 ("dream", next(q for q in sorted(dm) if dm[q]["empty"]),
                  "not a measured wrong answer"),
                 ("dream", next(q for q in sorted(dm) if dm[q]["correct"] and dm[q]["origin"] == "T8"),
                  "not a measured wrong answer"))
        for arm, q, msg in cases:
            it = dict(sample.items[0], arm=arm, qid=q)
            bad = lock_draw(Sample([it], sample.strata, sample.unused, sample.left_out), inp)
            self.assertTrue(any(msg in b for b in bad), (msg, bad))
        it = dict(sample.items[0], stratum="Xe" if sample.items[0]["stratum"] != "Xe" else "L")
        bad = lock_draw(Sample([it], sample.strata, sample.unused, sample.left_out), inp)
        self.assertTrue(any("in another stratum" in b for b in bad), bad)
        # a wrong answer without a mode is left out and counted
        q0 = frames["llada"]["L"][0]
        inp.modes["llada"][q0] = dict(inp.modes["llada"][q0], mode="unknown", letter=None)
        frames2, left2 = frame_of(inp)
        self.assertEqual(left2["llada"]["no mode"], 1)
        self.assertNotIn(q0, frames2["llada"]["L"])
        # with LOCK 3 broken, the build stops before writing
        with mock.patch.object(sys.modules[__name__], "lock_draw", lambda s, i: ["x 1: a pilot answer"]):
            self.assertNotEqual(w.build(), 0)
        self.assertIn("LOCK 3: x 1: a pilot answer", w.report("stepT11b_build.txt"))
        self.assertFalse(w.paths.t11b.exists())

    def test_draw_follows_the_seeds(self):
        """The key, against T11b.D2 recomputed here with hashlib: the first k by the draw
        hash, k by T6d's allocation rule, the sheet order by the order hash, N_h / k_h."""
        w = _World(self)
        self.assertEqual(w.build(), 0)
        key = w.key()
        inp = load(w.paths, w.pins, w.design, False, w.w.loader)
        frames, _left = frame_of(inp)

        def h(seed, arm, q):
            return hashlib.sha256((seed + arm + ":" + q).encode("utf-8")).hexdigest()
        for arm in ARMS:
            sizes = {x: len(v) for x, v in frames[arm].items()}
            k, _spare = t6d.allocate(sizes, w.design.alloc)
            mine = [it for it in key["items"] if it["arm"] == arm]
            for x in STRATA:
                want = sorted(frames[arm][x], key=lambda q: h("techqa-T11b:20260909:", arm, q))[:k[x]]
                got = [it["qid"] for it in mine if it["stratum"] == x]
                self.assertEqual(sorted(got), sorted(want), (arm, x))
                self.assertEqual(key["arms"][arm]["strata"][x], {"N": sizes[x], "k": k[x]})
            self.assertEqual([it["qid"] for it in mine],
                             sorted((it["qid"] for it in mine),
                                    key=lambda q: h("techqa-T11b-order:20260909:", arm, q)))
            self.assertEqual([it["n"] for it in mine], [f"{i:03d}" for i in range(1, len(mine) + 1)])
            for it in mine:
                self.assertEqual(it["weight"], it["N"] / it["k"])
                self.assertEqual(it["sheet"], CODE_OF[arm])
        self.assertTrue(any(it["N"] > it["k"] for it in key["items"]))      # a stratum sampled

    def test_draw_unit(self):
        """T11b.D2 on an invented frame large enough that the hash ranking matters."""
        sizes = {"L": 9, "I": 8, "C": 8, "Xd": 7, "Xe": 1}
        mode_of = {h: m for m, h in STRATUM_OF_MODE.items()}
        modes = {}
        for arm in ARMS:
            rows, i = {}, 0
            for h, n in sizes.items():
                for _ in range(n):
                    rows[f"phy_{95000 + i}"] = {"correct": False, "origin": "T8", "empty": False,
                                                "mode": mode_of[h], "dataset": "techqa_physics"}
                    i += 1
            modes[arm] = rows
        inp = Inputs(types.SimpleNamespace(pilot=[]), modes, set(), OrderedDict())
        alloc = OrderedDict([("L", 3), ("I", 2), ("C", 3), ("Xd", 2), ("Xe", 2)])
        sample = draw(inp, Design(alloc=alloc))
        differs = 0
        for arm in ARMS:
            self.assertEqual(sample.unused[arm], 0)
            want_k = {"L": 4, "I": 2, "C": 3, "Xd": 2, "Xe": 1}            # Xe's spare slot to L
            for h in STRATA:
                members = sorted(q for q in modes[arm] if STRATUM_OF_MODE[modes[arm][q]["mode"]] == h)
                want = sorted(members, key=lambda q: hashlib.sha256(
                    ("techqa-T11b:20260909:" + arm + ":" + q).encode("utf-8")).hexdigest())[:want_k[h]]
                got = [it["qid"] for it in sample.items if it["arm"] == arm and it["stratum"] == h]
                self.assertEqual(sorted(got), sorted(want), (arm, h))
                self.assertEqual(sample.strata[arm][h], {"N": sizes[h], "k": want_k[h]})
                differs += sorted(want) != members[:want_k[h]]
                for it in sample.items:
                    if it["qid"] in got and it["arm"] == arm:
                        self.assertEqual(STRATUM_OF_MODE[it["mode"]], h)
                        self.assertEqual(it["weight"], sizes[h] / want_k[h])
            mine = [it["qid"] for it in sample.items if it["arm"] == arm]
            self.assertEqual(mine, sorted(mine, key=lambda q: hashlib.sha256(
                ("techqa-T11b-order:20260909:" + arm + ":" + q).encode("utf-8")).hexdigest()))
        self.assertGreater(differs, 0)                  # the ranking is not the alphabetical one

    def test_compare_refuses(self):
        w = _World(self)
        self.assertEqual(w.build(), 0)
        w.fill()
        self.assertEqual(w.run(run_seal), 0)
        kraw = w.paths.key.read_bytes()
        for fix, msg in ((lambda k: k.update(format="x"), "is not T11-3's key"),
                         (lambda k: k["sheets"]["A"].update(sha256="0" * 64),
                          "the key was not built with the sealed worksheet T11b_sheet_A_llada.txt"),
                         (lambda k: k["allocation"].update(L=99), "the key's allocation is not T11b.D2's"),
                         (lambda k: k["inputs"].update({"t11_counts.json": "0" * 64}),
                          "the build ran on another t11_counts.json"),
                         (lambda k: k["items"].reverse(), "the draw, re-run from T11's tables, is not"),
                         (lambda k: k["arms"]["dream"]["strata"]["L"].update(N=99),
                          "the dream strata, re-run, are not the key's")):
            k = json.loads(kraw.decode("utf-8"))
            fix(k)
            write_atomic(w.paths.key, json_bytes(k))
            self.assertNotEqual(w.compare(), 0, msg)
            self.assertIn(msg, w.report("stepT11b_compare.txt"))
        write_atomic(w.paths.key, kraw)
        index = w.paths.outbox / INDEX
        good = index.read_bytes()
        index.write_bytes(good + b"\n")                                 # the same rows, other bytes
        self.assertNotEqual(w.compare(), 0)
        self.assertIn("out\\ holds another packet than the one sealed", w.report("stepT11b_compare.txt"))
        write_atomic(index, good)
        self.assertEqual(w.compare(), 0, w.report("stepT11b_compare.txt"))
        with mock.patch.object(t6d, "parse_answers", lambda raw, sid, n: ({}, {}, ["item 001 x"])):
            self.assertNotEqual(w.compare(), 0)
        self.assertIn("the sealed answers do not parse: item 001 x", w.report("stepT11b_compare.txt"))
        # T6d's files changed after a compare: the results would differ, and are not replaced
        before = w.paths.results.read_bytes()
        w.write_t6d_labels(lambda rows: [r.update(label="C") for r in rows[1:]
                                         if r["mode"] == "locked_in"], results=True)
        self.assertNotEqual(w.compare(), 0)
        self.assertIn("t11b_results.json already exists with DIFFERENT content",
                      w.report("stepT11b_compare.txt"))
        self.assertEqual(w.paths.results.read_bytes(), before)
        rec = record_of(read_records(w.paths), "seal")
        append_record(w.paths, rec)
        self.assertNotEqual(w.compare(), 0)
        self.assertIn("holds 2 seal records", w.report("stepT11b_compare.txt"))

    def test_packet_checks(self):
        w = _World(self)
        self.assertEqual(w.run(run_check), 2)
        self.assertIn("T11b_packet_index.txt is missing: download the packet first",
                      w.report("stepT11b_check.txt"))
        self.assertEqual(w.build(), 0)
        w.fill()
        answers = w.paths.outbox / SHEETS["A"]["answers"]
        answers.write_bytes(answers.read_bytes() + b"x")                # edited in out\ by mistake
        self.assertEqual(w.run(run_check), 0)
        self.assertIn("differs from the index (fill in the copy in returned", w.report("stepT11b_check.txt"))
        index = w.paths.outbox / INDEX
        good = index.read_bytes()
        index.write_bytes(b"\n".join(ln for ln in good.split(b"\n") if b"T11b_briefing" not in ln))
        self.assertEqual(w.run(run_check), 2)
        self.assertIn("is not T11-3's packet index", w.report("stepT11b_check.txt"))
        write_atomic(index, good)
        brief = (w.paths.outbox / BRIEFING).read_bytes()
        (w.paths.outbox / BRIEFING).unlink()
        self.assertEqual(w.run(run_seal), 2)
        self.assertIn("T11b_briefing.txt is missing; download the packet again", w.report("stepT11b_seal.txt"))
        self.assertFalse(w.paths.seals.exists())
        write_atomic(w.paths.outbox / BRIEFING, brief)
        self.assertEqual(w.run(run_check), 0)
        recs = read_jsonl(w.paths.p6d.seals.read_bytes())
        write_atomic(w.paths.p6d.seals, jsonl_bytes(recs + recs[-1:]))
        self.assertEqual(w.run(run_check), 2)
        self.assertIn("T6d's seals file: t6d_seals.jsonl holds 2 retest_seal records",
                      w.report("stepT11b_check.txt"))

    def test_outcome_b(self):
        """Every locked_in answer, pilot and non-pilot, read as C: outcome (b) for both."""
        w = _World(self)
        w.write_t6d_labels(lambda rows: [r.update(label="C") for r in rows[1:]
                                         if r["mode"] == "locked_in"], results=True)
        self.assertEqual(w.build(), 0)
        flip = {(it["sheet"], int(it["n"])): "C" for it in w.key()["items"]
                if it["mode"] == "locked_in"}
        w.fill(change=flip)
        self.assertEqual(w.run(run_seal), 0)
        self.assertEqual(w.compare(), 0, w.report("stepT11b_compare.txt"))
        res = json.loads(w.paths.results.read_text(encoding="utf-8"))
        for arm in ARMS:
            self.assertEqual(res["arms"][arm]["pooled"]["precision"]["locked_in"]["point"], 0.0)
            self.assertEqual(res["arms"][arm]["t11b_d5"]["outcome"], "b")
        self.assertIn("T11b.D5: (b) 0.000 < 0.385", w.report("stepT11b_compare.txt"))

    def test_answer_sheet_problems(self):
        w = _World(self)
        self.assertEqual(w.build(), 0)
        w.fill(change={("A", 1): "Q"})
        self.assertEqual(w.run(run_check), 1)
        self.assertIn("is not one of L I C X", w.report("stepT11b_check.txt"))
        self.assertNotEqual(w.run(run_seal), 0)
        self.assertIn("not complete", w.report("stepT11b_seal.txt"))
        sheet = w.paths.outbox / SHEETS["B"]["file"]
        sheet.write_bytes(sheet.read_bytes() + b"x")
        self.assertNotEqual(w.run(run_check), 0)
        self.assertIn("is changed; download the packet again", w.report("stepT11b_check.txt"))


def run_tests() -> int:
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    print(f"  stepT11b_hand_labels.py sha256 {lf_sha256(Path(__file__))[:16]}...; "
          f"stepT11_failure_modes.py {T11_SHA256[:16]}... = its pin (line endings as LF)")
    return 0 if result.wasSuccessful() else 1


# ===========================================================================
# main
# ===========================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step T11-3: blind hand labels on v1.0's non-pilot "
                                             "wrong answers.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="tests with invented items (laptop)")
    mode.add_argument("--build", action="store_true",
                      help="the build here (Modal's run_cpu does this without a flag)")
    mode.add_argument("--check-return", action="store_true", help="your answer sheets: complete?")
    mode.add_argument("--seal", action="store_true", help="seal them (after T6d's retest seal)")
    mode.add_argument("--compare", action="store_true", help="only after the seal")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    if args.check_return:
        return run_check()
    if args.seal:
        return run_seal()
    if args.compare:
        return run_compare()
    if args.build or t8.on_modal():
        return run_build()
    print("Nothing done. On the laptop: --test, --check-return, --seal or --compare. The build, on")
    print("Modal:  modal run --detach modal_app.py::run_cpu --script stepT11b_hand_labels.py")
    return 2


if __name__ == "__main__":
    sys.exit(main())
