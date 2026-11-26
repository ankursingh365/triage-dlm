#!/usr/bin/env python3
"""
Step T6c - the matcher LOCK (claude/stepT6-preregistration.md, section 10.2)
============================================================================

    python scripts\\stepT6c_matcher_lock.py --test
    python scripts\\stepT6c_matcher_lock.py --sheet           # after T5c has run
    python scripts\\stepT6c_matcher_lock.py --check-return    # your marks: complete?
    python scripts\\stepT6c_matcher_lock.py --seal            # seal them (final)
    python scripts\\stepT6c_matcher_lock.py --compare         # only after the seal

Does the frozen matcher `techqa-match/1` (src\\techqa_match.py) decide
correctness as a careful person applying the same written rule would? Ankur
marks 200 model answers - 100 per arm - without seeing the matcher's verdicts;
the marks are sealed; then the two are compared.

THE FRAME (D31)
    S1 items that T5 left valid: marked valid = y in Phase 2 and, if retested,
    again in the retest. Read from T5c's data\\techqa\\checks\\t5c_items.jsonl,
    checked against its manifest t5c.sha256. The same items in both arms.

THE SAMPLE (D31), per arm
    Strata: answer type (term, number, code) x the matcher's verdict (correct,
    wrong), with N_h counted in the frame. Allocation 20 + 20, 20 + 20, 10 + 10.
    A stratum smaller than its allocation is taken whole, and its unused slots
    go first to the other verdict of the same type, then to terms, then to
    numbers. Section 10.2 fixes that order; this tool fixes the rest: at the
    terms (then the numbers), the slots go one at a time to the stratum of that
    type with the fewest items drawn so far, the wrong verdict first on a tie,
    while it has members left. In each stratum the members are ranked by
    sha256("techqa-T6c:20260909:" + arm + ":" + qid) and the first k_h taken.
    Design weights N_h / k_h.

THE SHEET (D31, D32)
    One sheet of 200 items, ordered by sha256("techqa-T6c-order:20260909:" + arm
    + ":" + qid), numbered 001-200. Each item shows its question in full, the
    official answer with every accepted form, T5's number rule (numbers) or the
    code rule (program output), and the model's answer exactly as scored
    (t6b_answers_<arm>.jsonl), each line after "| ". Never shown: the verdict,
    the arm, the qid, the stratum, a weight. The briefing states the matcher's
    rule for a person; every one of its examples is invented, and a test runs
    each through the frozen matcher. Marks: c / w / a, T5's meanings, plus an
    optional note. The key (t6c_key.json: the sample, its strata and verdicts)
    is written with the sheet; its sha256 goes into the report, and nobody
    opens it before the seal.

THE STATISTICS (D33), per arm, after the seal
    Agreement holds when the matcher says correct and the mark is c, or it says
    wrong and the mark is w or a. Primary: the design-weighted agreement (the
    stratified estimator, weights N_h / k_h), with a stratified percentile
    bootstrap 95% interval (10,000 draws, seed 20260909). Pass: >= 0.90; the
    point estimate decides; a lower bound below 0.90 reads "passes; the interval
    does not clear 0.90". Also: unweighted agreement, Cohen's kappa (verdict vs
    c / not c; design-weighted and unweighted), agreement per answer type, the
    false-correct rate (verdict correct, mark w or a) and the false-wrong rate
    (verdict wrong, mark c), and the share of a marks among wrong verdicts, all
    design-weighted. Every disagreement is then classified by Claude against the
    written rule - bug, gap or slip - from t6c_disagreements.jsonl; the
    classification never changes a figure. A second round (D33, on a fail) is
    built only if it is needed.

A6
    Every report prints counts, qids, digests and codes - never a question, a
    gold, an answer or a note. The sheet shows them, because a person cannot
    judge an answer without them. t6c_disagreements.jsonl holds the text of the
    disagreements, for Claude's classification only; it is written after the
    seal.

FILES (data\\techqa\\human\\t6c\\)
    out\\T6c_briefing.txt, out\\T6c_sheet.txt, out\\T6c_marks.txt (to fill in;
    save the filled copy as returned\\T6c_marks.txt), t6c_key.json (do not open
    before the seal), t6c_seals.jsonl, and after --compare t6c_results.json and
    t6c_disagreements.jsonl. Reports: outputs\\stepT6c_<mode>.txt.
"""

import argparse
import hashlib
import io
import json
import re
import sys
import tempfile
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config, techqa                                     # noqa: E402
    from src import techqa_match as tm                                 # noqa: E402
    from src import techqa_pilot as tp                                 # noqa: E402
except ImportError as exc:                                             # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                               # pragma: no cover
        pass

# ===========================================================================
# Constants and pins
# ===========================================================================

MATCHER_VERSION = "techqa-match/1"
MATCHER_DIGEST = "d83fc7e923164b1b1e91282b4045519114f68234277544e60f4bdb8b496929d6"
ANSWERS_SHA256 = {           # T6b's run, 2026-10-27 (claude/stepT6-preregistration.md, section 8)
    "llada": "924586b33e90858c36b61a1bae9fc0b54dc77fa870924f7430d2271f61d64a39",
    "dream": "d0fc985adb5a3f7836a4d219ec7b1cb7e659cde40bf2e0ed12166d63d9352bad",
}
ARMS = ("llada", "dream")
TYPES = ("term", "number", "code")
VERDICTS = ("correct", "wrong")
ALLOCATION: "OrderedDict[Tuple[str, str], int]" = OrderedDict([
    (("term", "correct"), 20), (("term", "wrong"), 20),
    (("number", "correct"), 20), (("number", "wrong"), 20),
    (("code", "correct"), 10), (("code", "wrong"), 10)])
DRAW_SEED = "techqa-T6c:20260909:"
ORDER_SEED = "techqa-T6c-order:20260909:"
SEED = 20260909
DRAWS = 10_000
REQUIRED = 0.90
MARKS = ("c", "w", "a")
WHO = "ankur"

T5C_FORMAT = "techqa-t5c-items/1"
ANSWERS_FORMAT = "techqa-t6b-answers/1"
KEY_FORMAT = "techqa-t6c-key/1"
SEAL_FORMAT = "techqa-t6c-seal/1"
RESULTS_FORMAT = "techqa-t6c-results/1"
DISAGREE_FORMAT = "techqa-t6c-disagreements/1"

BRIEFING = "T6c_briefing.txt"
SHEET = "T6c_sheet.txt"
MARKS_NAME = "T6c_marks.txt"
KEY = "t6c_key.json"

SEP = "=" * 80
H_QUESTION = ">> QUESTION"
H_GOLD = ">> OFFICIAL ANSWER"
H_ANSWER = ">> THE MODEL'S ANSWER"
NO_FORMS = "Also accepted: none"
CODE_RULE = "Code rule: the program prints exactly this line."
EMPTY_ANSWER = "(no answer: the model's answer is empty)"
SHEET_FOOT = "End of the T6c sheet."


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> Optional[str]:
    return sha256_bytes(path.read_bytes()) if path.exists() else None


def rank_key(seed: str, arm: str, qid: str) -> str:
    return sha256_bytes((seed + arm + ":" + qid).encode("utf-8"))


def stratum_name(h: Tuple[str, str]) -> str:
    return f"{h[0]}/{h[1]}"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def jsonl_bytes(rows: Sequence[dict]) -> bytes:
    return ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)).encode("utf-8")


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class Stop(RuntimeError):
    """A condition that ends the run; the message says what to do."""


_lines: List[str] = []
QUIET = [False]


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(title: str) -> None:
    del _lines[:]
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T6c: {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if not QUIET[0]:
        print(f"\nSaved to {path}")


# ===========================================================================
# Paths and pins
# ===========================================================================

@dataclass
class Paths:
    techqa_dir: Path = field(default_factory=lambda: techqa.TECHQA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)
    batch: Optional[Path] = None                 # default: the split t4_batch1

    @property
    def t6c(self) -> Path:
        return self.techqa_dir / "human" / "t6c"

    @property
    def outbox(self) -> Path:
        return self.t6c / "out"

    @property
    def returned(self) -> Path:
        return self.t6c / "returned" / MARKS_NAME

    @property
    def key(self) -> Path:
        return self.t6c / KEY

    @property
    def seals(self) -> Path:
        return self.t6c / "t6c_seals.jsonl"

    @property
    def results(self) -> Path:
        return self.t6c / "t6c_results.json"

    @property
    def disagreements(self) -> Path:
        return self.t6c / "t6c_disagreements.jsonl"

    @property
    def t5c_items(self) -> Path:
        return self.techqa_dir / "checks" / "t5c_items.jsonl"

    @property
    def t5c_manifest(self) -> Path:
        return self.techqa_dir / "checks" / "t5c.sha256"

    def answers(self, arm: str) -> Path:
        return self.techqa_dir / "t6" / f"t6b_answers_{arm}.jsonl"

    def batch_path(self) -> Path:
        return Path(self.batch) if self.batch else tp.batch_path()

    def file(self, name: str) -> Path:
        """Where a file of the sheet record lives."""
        return self.key if name == KEY else self.outbox / name

    def report(self, name: str) -> Path:
        return self.out_dir / name


@dataclass
class Pins:
    batch: Optional[str] = tp.BATCH_SHA256
    s1: Optional[str] = tp.S1_SHA256
    answers: Optional[Dict[str, str]] = field(default_factory=lambda: dict(ANSWERS_SHA256))
    matcher: Optional[str] = MATCHER_DIGEST


# ===========================================================================
# Inputs: the matcher, S1, the frame, the answers and the verdicts
# ===========================================================================

@dataclass
class Inputs:
    items: Dict[str, dict]                         # S1 items by qid
    frame: List[str]                               # sorted qids
    answers: Dict[str, Dict[str, dict]]            # arm -> qid -> answers row
    verdicts: Dict[str, Dict[str, "tm.Verdict"]]   # arm -> qid -> verdict (frame only)
    shas: "OrderedDict[str, str]"                  # input name -> sha256


def matcher_digest() -> str:
    return tm.code_digest_of(Path(tm.__file__).read_bytes())


def download_hint(paths: Paths, arm: str) -> str:
    return (f"{paths.answers(arm)} is missing. After the T5 retest is sealed (and only then), "
            f"download it into the folder data\\techqa\\t6 (create it first: New-Item -ItemType "
            f"Directory -Force data\\techqa\\t6): modal volume get --force triage-data "
            f"techqa/t6/t6b_answers_{arm}.jsonl data\\techqa\\t6\\")


def read_frame(paths: Paths, s1: Sequence[str]) -> Tuple[List[str], str]:
    """The frame from T5c's items file, after its manifest; and the file's sha256."""
    if not paths.t5c_items.exists() or not paths.t5c_manifest.exists():
        raise Stop(f"{paths.t5c_items.name} or {paths.t5c_manifest.name} is missing: run "
                   f"stepT5c_score.py --score first (after the T5 retest is sealed)")
    sha = file_sha(paths.t5c_items)
    listed = paths.t5c_manifest.read_text(encoding="utf-8").split()[:1]
    if listed != [sha]:
        raise Stop(f"{paths.t5c_items.name} does not match its manifest {paths.t5c_manifest.name}")
    rows = [json.loads(ln) for ln in paths.t5c_items.read_text(encoding="utf-8").splitlines()
            if ln.strip()]
    if not rows or rows[0].get("kind") != "header" or rows[0].get("format") != T5C_FORMAT:
        raise Stop(f"{paths.t5c_items.name} is not T5c's items file ({T5C_FORMAT})")
    body = rows[1:]
    if sorted(r["qid"] for r in body if r.get("s1")) != sorted(s1):
        raise Stop(f"the S1 rows of {paths.t5c_items.name} are not the 350 S1 items")
    if any(r.get("status") not in ("valid", "invalid") for r in body):
        raise Stop(f"{paths.t5c_items.name}: an item has no status")
    return sorted(r["qid"] for r in body if r.get("s1") and r["status"] == "valid"), sha


def read_answers(paths: Paths, arm: str, s1: Sequence[str], pin: Optional[str]) -> Tuple[Dict[str, dict], str]:
    path = paths.answers(arm)
    if not path.exists():
        raise Stop(download_hint(paths, arm))
    data = path.read_bytes()
    sha = sha256_bytes(data)
    if pin is not None and sha != pin:
        raise Stop(f"{path.name} has sha256 {sha[:16]}..., not the sealed {pin[:16]}... of T6b's "
                   f"run (download it again with --force; never edit it)")
    rows = [json.loads(ln) for ln in data.decode("utf-8").splitlines() if ln.strip()]
    head, body = (rows[0], rows[1:]) if rows else ({}, [])
    if head.get("format") != ANSWERS_FORMAT or head.get("arm") != arm or head.get("n") != len(body):
        raise Stop(f"{path.name} is not T6b's answers file for {arm}")
    if [r["qid"] for r in body] != sorted(s1) or any(r.get("arm") != arm for r in body):
        raise Stop(f"{path.name} does not hold one answer per S1 item, in order")
    return {r["qid"]: r for r in body}, sha


def load_inputs(paths: Paths, pins: Pins) -> Inputs:
    got = matcher_digest()
    if tm.VERSION != MATCHER_VERSION or (pins.matcher is not None and got != pins.matcher):
        raise Stop(f"src\\techqa_match.py is {tm.VERSION}, code digest {got[:16]}...; T6c "
                   f"certifies {MATCHER_VERSION} ({MATCHER_DIGEST[:16]}...) only")
    try:
        s1_items = tp.load_s1(paths.batch_path(), pins.batch, pins.s1)
    except FileNotFoundError as exc:
        raise Stop(f"the batch is missing: {exc}")
    except tp.PinError as exc:
        raise Stop(f"S1: {exc}")
    items = {it["qid"]: it for it in s1_items}
    s1 = sorted(items)
    frame, t5c_sha = read_frame(paths, s1)
    if not frame:
        raise Stop("the frame is empty: T5 left no S1 item valid")
    shas: "OrderedDict[str, str]" = OrderedDict()
    shas["t4_batch1.jsonl"] = file_sha(paths.batch_path())
    shas["S1 qids"] = tp.qids_digest(s1)
    shas["t5c_items.jsonl"] = t5c_sha
    shas["frame qids"] = tp.qids_digest(frame)
    answers, verdicts = {}, {}
    for arm in ARMS:
        answers[arm], shas[f"t6b_answers_{arm}.jsonl"] = read_answers(
            paths, arm, s1, None if pins.answers is None else pins.answers[arm])
        verdicts[arm] = {q: tm.match(items[q], answers[arm][q]["answer"]) for q in frame}
    shas["matcher code digest"] = got
    return Inputs(items, frame, answers, verdicts, shas)


# ===========================================================================
# The sample (D31)
# ===========================================================================

def strata_of(inp: Inputs, arm: str) -> "OrderedDict[Tuple[str, str], List[str]]":
    out: "OrderedDict[Tuple[str, str], List[str]]" = OrderedDict((h, []) for h in ALLOCATION)
    for q in inp.frame:
        v = inp.verdicts[arm][q]
        out[(v.rule, "correct" if v.correct else "wrong")].append(q)
    return out


def allocate(sizes: Dict[Tuple[str, str], int],
             alloc: "OrderedDict[Tuple[str, str], int]" = ALLOCATION
             ) -> Tuple["OrderedDict[Tuple[str, str], int]", int]:
    """k_h per stratum, and the slots no stratum could take (see the docstring)."""
    k = OrderedDict((h, min(a, sizes.get(h, 0))) for h, a in alloc.items())
    spare = {h: alloc[h] - k[h] for h in alloc}
    for h in alloc:                                  # 1. the other verdict of the same type
        other = (h[0], "wrong" if h[1] == "correct" else "correct")
        if spare[h] and other in alloc:
            give = min(spare[h], sizes.get(other, 0) - k[other])
            if give > 0:
                k[other] += give
                spare[h] -= give
    left = sum(spare.values())
    for t in ("term", "number"):                     # 2. terms, 3. numbers
        while left:
            room = [h for h in alloc if h[0] == t and sizes.get(h, 0) > k[h]]
            if not room:
                break
            h = min(room, key=lambda x: (k[x], 0 if x[1] == "wrong" else 1))
            k[h] += 1
            left -= 1
    return k, left


@dataclass
class Sample:
    rows: List[dict]                                  # sheet order: n, arm, qid, type, verdict, reason
    strata: Dict[str, "OrderedDict[str, dict]"]       # arm -> stratum name -> N, k
    unused: Dict[str, int]                            # arm -> slots no stratum could take


def draw(inp: Inputs, alloc: "OrderedDict[Tuple[str, str], int]" = ALLOCATION) -> Sample:
    picked: List[dict] = []
    strata: Dict[str, "OrderedDict[str, dict]"] = {}
    unused: Dict[str, int] = {}
    for arm in ARMS:
        members = strata_of(inp, arm)
        k, left = allocate({h: len(qs) for h, qs in members.items()}, alloc)
        unused[arm] = left
        strata[arm] = OrderedDict()
        for h, qs in members.items():
            take = sorted(qs, key=lambda q: rank_key(DRAW_SEED, arm, q))[:k[h]]
            strata[arm][stratum_name(h)] = OrderedDict([("N", len(qs)), ("k", len(take))])
            for q in take:
                v = inp.verdicts[arm][q]
                picked.append(OrderedDict([("arm", arm), ("qid", q), ("type", h[0]),
                                           ("verdict", h[1]), ("reason", v.reason)]))
    picked.sort(key=lambda r: rank_key(ORDER_SEED, r["arm"], r["qid"]))
    rows = [OrderedDict([("n", f"{i:03d}")] + list(r.items())) for i, r in enumerate(picked, 1)]
    return Sample(rows, strata, unused)


# ===========================================================================
# The texts: briefing, sheet, marks, key
# ===========================================================================

def number_rule(item: dict) -> str:
    """T5's number rule line (scripts\\stepT5_human_worksheet.py), restated; a
    test checks the two agree."""
    d = tm.decimals_of(item["tolerance"])
    to = "a whole number" if d == 0 else f"{d} decimal place{'s' if d > 1 else ''}"
    unit = f" in {item['unit']}" if item["unit"] else ""
    return (f"Number rule: a number{unit}, rounded half-up to {to}, counts as this answer "
            f"if it equals {item['gold_answers'][0]}.")


def gold_lines(item: dict) -> List[str]:
    out = [item["gold_answers"][0]]
    forms = item["gold_answers"][1:]
    out += (["Also accepted:"] + [f"  {f}" for f in forms]) if forms else [NO_FORMS]
    rule = tm.rule_of(item)
    if rule == "number":
        out.append(number_rule(item))
    elif rule == "code":
        out.append(CODE_RULE)
    return out


def answer_lines(answer: str) -> List[str]:
    if answer == "":
        return [EMPTY_ANSWER]
    return [("| " + ln) if ln else "|" for ln in answer.split("\n")]


def sheet_head(n_items: int) -> List[str]:
    title = f"TRIAGE - TechQA - T6c: {n_items} model answers to mark ({WHO})"
    return [title, "-" * len(title),
            f"Read {BRIEFING} first: it states the rule, with examples. Mark each item",
            f"in {MARKS_NAME}, on the line with the same number: c, w or a, and a note",
            "if you like. The model's answer is shown after \"| \", line by line, exactly",
            "as it was scored. Nothing here says which model wrote it, or what the",
            "program decided.", ""]


def block(n: str, item: dict, answer: str) -> List[str]:
    return ([SEP, n, "", H_QUESTION] + item["question"].split("\n") + ["", H_GOLD]
            + gold_lines(item) + ["", H_ANSWER] + answer_lines(answer) + [""])


def sheet_text(sample: Sample, inp: Inputs) -> str:
    out = sheet_head(len(sample.rows))
    for r in sample.rows:
        out += block(r["n"], inp.items[r["qid"]], inp.answers[r["arm"]][r["qid"]]["answer"])
    out += [SEP, SHEET_FOOT]
    return "\n".join(out) + "\n"


def parse_sheet(text: str) -> Tuple[List[str], List[Tuple[str, str, List[str], Optional[str]]], List[str]]:
    """The sheet read back: its head, then per block (number, question, the
    official-answer lines, the answer or None if a line is not an answer line),
    and its tail."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    cuts = [i for i, ln in enumerate(lines) if ln == SEP]
    head = lines[:cuts[0]] if cuts else lines
    blocks = []
    for a, b in zip(cuts, cuts[1:]):
        chunk = lines[a + 1:b]
        n = chunk[0] if chunk else ""
        heads = [i for i, ln in enumerate(chunk) if ln in (H_QUESTION, H_GOLD, H_ANSWER)
                 and i > 0 and chunk[i - 1] == ""]
        if [chunk[i] for i in heads] != [H_QUESTION, H_GOLD, H_ANSWER] or chunk[-1:] != [""]:
            blocks.append((n, None, [], None))
            continue
        iq, ig, ia = heads
        question = "\n".join(chunk[iq + 1:ig - 1])
        gold = chunk[ig + 1:ia - 1]
        alines = chunk[ia + 1:-1]
        if alines == [EMPTY_ANSWER]:
            answer: Optional[str] = ""
        elif alines and all(ln == "|" or ln.startswith("| ") for ln in alines):
            answer = "\n".join(ln[2:] for ln in alines)
        else:
            answer = None
        blocks.append((n, question, gold, answer))
    tail = lines[cuts[-1] + 1:] if cuts else []
    return head, blocks, tail


def lock_sheet(text: str, sample: Sample, inp: Inputs) -> List[str]:
    """No display truncation: the sheet read back shows every item's question,
    official answer, forms, rule line and answer, exactly, in order."""
    fails = []
    head, blocks, tail = parse_sheet(text)
    if head != sheet_head(len(sample.rows)):
        fails.append("the head does not read back")
    if len(blocks) != len(sample.rows) or tail != [SHEET_FOOT]:
        return fails + [f"{len(blocks)} blocks read back, {len(sample.rows)} expected"]
    for r, (n, q, gold, ans) in zip(sample.rows, blocks):
        it = inp.items[r["qid"]]
        if (n, q, gold, ans) != (r["n"], it["question"], gold_lines(it),
                                 inp.answers[r["arm"]][r["qid"]]["answer"]):
            fails.append(f"item {r['n']} ({r['arm']}, {r['qid']}) does not read back exactly")
    return fails


MARK_RE = re.compile(r"^(\d{3})\s*\|\s*mark:([^|]*)\|\s*note:(.*)$")


def marks_head(sheet_sha: str) -> List[str]:
    return [f"# TRIAGE - TechQA - T6c: the marks of {WHO}",
            f"# Sheet: {SHEET}, sha256 {sheet_sha[:16]}",
            "# mark: c w a | note: free text (optional)",
            "# Lines that start with # are ignored. Do not change the numbers or these lines."]


def marks_text(sheet_sha: str, numbers: Sequence[str]) -> str:
    return "\n".join(marks_head(sheet_sha) + [f"{n} | mark:  | note:" for n in numbers]) + "\n"


@dataclass
class Parsed:
    values: "OrderedDict[str, dict]"
    problems: List[str]


def parse_marks(data: bytes, sheet_sha: str, numbers: Sequence[str]) -> Parsed:
    """Completeness and format only (as T5's --check-return)."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return Parsed(OrderedDict(), ["the file is saved as UTF-16 ('Unicode'); open it in "
                                      "Notepad and save it again with Encoding: UTF-8"])
    try:
        text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        return Parsed(OrderedDict(), ["the file is not UTF-8 text; save it again with "
                                      "Encoding: UTF-8"])
    problems: List[str] = []
    lines = [ln.rstrip() for ln in text.split("\n")]
    comments = [ln for ln in lines if ln.lstrip().startswith("#")]
    if comments[:2] != marks_head(sheet_sha)[:2]:
        problems.append("the two header lines were changed, or the file is another sheet")
    found: Dict[str, "re.Match"] = {}
    want = set(numbers)
    for i, ln in enumerate(lines, 1):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        m = MARK_RE.match(ln.strip())
        if not m:
            problems.append(f"line {i}: not a numbered line of this sheet")
        elif m.group(1) not in want:
            problems.append(f"line {i}: number {m.group(1)} is not an item of this sheet")
        elif m.group(1) in found:
            problems.append(f"{m.group(1)}: two lines")
        else:
            found[m.group(1)] = m
    values: "OrderedDict[str, dict]" = OrderedDict()
    for n in numbers:
        if n not in found:
            problems.append(f"{n}: the line is missing")
            continue
        mark, note = found[n].group(2).strip().lower(), found[n].group(3).strip()
        values[n] = {"mark": mark, "note": note}
        if mark not in MARKS:
            problems.append(f"{n}: mark must be c, w or a")
    return Parsed(values, problems)


# The briefing's examples: invented (none is an item of the batch), and each is
# run through the frozen matcher by a test, so the briefing states the rule the
# code follows. (item, answer, mark, why)
_EX_HEAT = {"answer_type": "term", "gold_answers": ["heat sink"], "unit": None, "tolerance": None}
_EX_ALPHA = {"answer_type": "term", "gold_answers": ["alpha decay"], "unit": None, "tolerance": None}
_EX_IRON = {"answer_type": "term", "gold_answers": ["iron"], "unit": None, "tolerance": None}
_EX_KJ = {"answer_type": "number", "gold_answers": ["12.5", "12.5 kJ"], "unit": "kJ",
          "tolerance": 0.05}
_EX_LIST = {"answer_type": "code_output", "gold_answers": ["[1, 4, 9]"], "unit": None,
            "tolerance": None}
_EX_150 = {"answer_type": "code_output", "gold_answers": ["150"], "unit": None, "tolerance": None}
_EX_HELLO = {"answer_type": "code_output", "gold_answers": ["Hello"], "unit": None,
             "tolerance": None}
EXAMPLES: List[Tuple[dict, str, str, str]] = [
    (_EX_HEAT, "A heat-sink.", "c", "capitals and punctuation do not matter"),
    (_EX_HEAT, "It is the HEAT SINK of the board", "c", "the answer may say more"),
    (_EX_HEAT, "heat sinks", "a", "a plural that is not listed, but right"),
    (_EX_HEAT, "heat", "w", "not the whole phrase"),
    (_EX_ALPHA, "\u03b1 decay", "c", "a Greek letter counts as its name"),
    (_EX_IRON, "iron or copper", "c", "an answer that names it among others"),
    (_EX_IRON, "iron oxide", "c", "the form appears as a whole word"),
    (_EX_IRON, "ironclad", "w", "not a whole word"),
    (_EX_KJ, "about 12.46 kJ", "c", "12.46 rounds to 12.5"),
    (_EX_KJ, "Q = 2 \u00d7 6.25 = 12.5", "c", "only 12.5 is read; no unit is fine"),
    (_EX_KJ, "12.5 \u00b1 0.1 kJ", "c", "the uncertainty is not read"),
    (_EX_KJ, "12.44 kJ", "w", "rounds to 12.4"),
    (_EX_KJ, "between 12 and 13 kJ", "w", "the last number in kJ is 13"),
    (_EX_KJ, "12500 J", "a", "right, but in another unit"),
    (_EX_LIST, "It prints [1,4,9]", "c", "spaces next to punctuation do not matter"),
    (_EX_LIST, "(1, 4, 9)", "w", "other characters"),
    (_EX_150, "The output is 150.", "c", "a full stop after it is fine"),
    (_EX_150, "1500", "w", "the number continues"),
    (_EX_HELLO, "hello", "w", "capitals matter in a program's output"),
]


def _examples_for(item: dict) -> List[str]:
    out = []
    for it, ans, mark, why in EXAMPLES:
        if it is item:
            out.append(f"    {json.dumps(ans, ensure_ascii=False):34} {mark}   ({why})")
    return out


def briefing_text() -> str:
    lines = [
        "TRIAGE - TechQA - T6c: the briefing (read it before the sheet)",
        "==============================================================",
        "",
        "WHAT THIS STEP CHECKS",
        "A program, techqa_match, decides whether a model's answer to a TechQA question",
        "is correct. T6c checks that program against your reading: you mark 200 answers",
        "by the written rule below - the same rule the program follows - without seeing",
        "what the program decided. Where you and the program differ, the rule settles it",
        "afterwards: the program has a bug, or the rule does not settle the case, or a",
        "mark did not follow the rule.",
        "",
        "WHAT YOU SEE",
        f"{SHEET} holds 200 items, numbered 001-200. Each shows the question in full;",
        "the official answer, then every form that is also accepted; the number rule",
        "(numbers) or the code rule (a program's output); and one model's answer, each",
        "line after \"| \", exactly as it was scored. The answers come from two models,",
        "mixed in an order fixed by a hash. Nothing on the sheet says which model wrote",
        "an answer or what the program decided. A question can appear twice, once with",
        "each model's answer.",
        "",
        f"THE MARKS - one per item, in {MARKS_NAME}, on the line with the same number",
        "  c     the answer states the official answer or one of its listed forms, by",
        "        the rule below",
        "  w     it does not, and it is wrong",
        "  a     it does not state a listed form, but it is right: another unit, or a",
        "        synonym, plural or spelling that is not listed",
        "  note  optional",
        "Mark what the answer states, not what the model may have meant. An a mark",
        "changes no item: the list of accepted forms stays as it is, because adding",
        "forms that a model wrote would fit the dataset to the models.",
        "",
        "THE RULE",
        "",
        "Terms (a word, a name or a phrase)",
        "- c when a listed form appears in the answer as a whole phrase: its words in",
        "  order and next to each other.",
        "- Capitals, accents, apostrophes and punctuation do not matter, and a hyphen",
        "  counts as a space or as nothing. \"the\" and \"an\" are ignored, and so is \"a\"",
        "  in lower case before another word. A single Greek letter counts as its name.",
        "- The answer may say more: a listed form inside a longer phrase counts, and so",
        "  does an answer that names it among others.",
        "- A form that is not listed does not count: another plural, a misspelling, an",
        "  abbreviation. Mark a if the answer is still right.",
        "  Examples (invented). Official answer \"heat sink\", no other forms:",
    ] + _examples_for(_EX_HEAT) + [
        "  Official answer \"alpha decay\":",
    ] + _examples_for(_EX_ALPHA) + [
        "  Official answer \"iron\":",
    ] + _examples_for(_EX_IRON) + [
        "",
        "Numbers (the number rule under the official answer gives the unit and the",
        "decimals)",
        "- Every number in the answer is read, except: a number glued to a letter, a",
        "  slash, a caret or a range dash (\"CO2\", \"2nd\", \"3/4\", \"5-10\"); an",
        "  uncertainty after \u00b1; and the numbers multiplied or divided in a worked",
        "  calculation (in \"2 \u00d7 6.25 = 12.5\" only 12.5 is read).",
        "- The stated number is the LAST number written in the asked unit; if no",
        "  number carries the asked unit, the last number written with no unit. A",
        "  number in another unit is never the stated number.",
        "- c when the stated number, rounded half-up to the decimals of the official",
        "  answer, equals it. No unit is ever converted.",
        "  Examples (invented). Asked in kJ; official answer \"12.5\", also \"12.5 kJ\";",
        "  " + number_rule(_EX_KJ),
    ] + _examples_for(_EX_KJ) + [
        "",
        "A program's output (the official answer is the one line the program prints)",
        "- c when that line appears in the answer exactly: the same characters,",
        "  capitals and punctuation. Spaces next to a punctuation mark do not matter,",
        "  and several spaces count as one.",
        "- The line must stand on its own: no letter or digit glued to either end, and",
        "  a number must not continue (\"150\" is not in \"1500\" or \"150.5\"). Brackets",
        "  or quotes around it are fine.",
        "  Examples (invented). Official output \"[1, 4, 9]\":",
    ] + _examples_for(_EX_LIST) + [
        "  Official output \"150\":",
    ] + _examples_for(_EX_150) + [
        "  Official output \"Hello\":",
    ] + _examples_for(_EX_HELLO) + [
        "",
        "An empty answer is w.",
        "",
        "HOW TO WORK",
        "- Alone, with no AI assistant. You may look a fact up or run a program, but",
        "  c and w are about what the answer states, by the rule; a is for an answer",
        "  that is right although the rule does not accept it.",
        "- If the rule does not settle a case, choose the mark you think it means and",
        "  say why in the note.",
        "- About 20-30 seconds an item; 1-1.5 hours in all.",
        f"- Until your marks are sealed, do not open {KEY}, the answers files",
        "  (t6b_answers_*.jsonl) or any T6c report other than the check and seal",
        "  reports.",
        f"- Fill in a copy of {MARKS_NAME} and save it as returned\\{MARKS_NAME}; then",
        "  run --check-return and --seal. A sealed marks sheet is final. Then --compare.",
    ]
    return "\n".join(lines) + "\n"


def key_bytes(sample: Sample, inp: Inputs, alloc) -> bytes:
    """t6c_key.json: no time stamp, so it can be rebuilt byte for byte."""
    return json_bytes(OrderedDict([
        ("format", KEY_FORMAT),
        ("note", "the T6c key: do not open it before the marks are sealed"),
        ("matcher", OrderedDict([("version", MATCHER_VERSION), ("code_digest", MATCHER_DIGEST)])),
        ("inputs", inp.shas),
        ("seeds", OrderedDict([("draw", DRAW_SEED), ("order", ORDER_SEED)])),
        ("allocation", OrderedDict((stratum_name(h), a) for h, a in alloc.items())),
        ("frame", len(inp.frame)),
        ("strata", sample.strata),
        ("unused_slots", sample.unused),
        ("items", sample.rows)]))


@dataclass
class Built:
    sample: Sample
    files: "OrderedDict[str, bytes]"          # name -> bytes: briefing, sheet, marks, key
    lock: List[str]


def build(inp: Inputs, alloc=ALLOCATION) -> Built:
    sample = draw(inp, alloc)
    sheet = sheet_text(sample, inp)
    files: "OrderedDict[str, bytes]" = OrderedDict()
    files[BRIEFING] = briefing_text().encode("utf-8")
    files[SHEET] = sheet.encode("utf-8")
    files[MARKS_NAME] = marks_text(sha256_bytes(files[SHEET]),
                                   [r["n"] for r in sample.rows]).encode("utf-8")
    files[KEY] = key_bytes(sample, inp, alloc)
    return Built(sample, files, lock_sheet(sheet, sample, inp))


# ===========================================================================
# Records: the sheet and the seal (t6c_seals.jsonl)
# ===========================================================================

def read_records(paths: Paths) -> List[dict]:
    if not paths.seals.exists():
        return []
    return [json.loads(ln) for ln in paths.seals.read_text(encoding="utf-8").splitlines()
            if ln.strip()]


def append_record(paths: Paths, rec: dict) -> None:
    paths.seals.parent.mkdir(parents=True, exist_ok=True)
    with open(paths.seals, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def record_of(recs: Sequence[dict], kind: str) -> Optional[dict]:
    found = [r for r in recs if r.get("kind") == kind]
    if len(found) > 1:
        raise Stop(f"t6c_seals.jsonl holds {len(found)} {kind} records; send it to Claude")
    return found[0] if found else None


def check_files(paths: Paths, sheet_rec: dict, names: Sequence[str]) -> None:
    for name in names:
        got = file_sha(paths.file(name))
        if got != sheet_rec["files"][name]:
            raise Stop(f"{paths.file(name)} is {'missing' if got is None else 'changed'}; it must "
                       f"stay as built on {sheet_rec['made_at']} (run --sheet to write a "
                       f"missing file again)")


# ===========================================================================
# --sheet, --check-return, --seal
# ===========================================================================

def run_sheet(paths: Optional[Paths] = None, pins: Optional[Pins] = None,
              alloc=ALLOCATION) -> int:
    paths = paths or Paths()
    pins = pins or Pins()
    banner("the sheet (the matcher LOCK, D31-D32)")
    report = paths.report("stepT6c_sheet.txt")
    try:
        recs = read_records(paths)
        sheet_rec = record_of(recs, "sheet")
        if record_of(recs, "seal") is not None:
            raise Stop("the marks are sealed, so the sheet is final; --sheet changes nothing")
        inp = load_inputs(paths, pins)
        built = build(inp, alloc)
        if built.lock:
            raise Stop("the sheet does not read back: " + "; ".join(built.lock[:3]))
        restored: List[str] = []
        if sheet_rec is not None:
            for name, data in built.files.items():
                if sha256_bytes(data) != sheet_rec["files"].get(name):
                    raise Stop(f"{name} would differ from the one built on {sheet_rec['made_at']}: "
                               f"an input changed. Nothing was written; send this report to Claude")
            for name, data in built.files.items():
                if not paths.file(name).exists():
                    write_atomic(paths.file(name), data)
                    restored.append(name)
            check_files(paths, sheet_rec, list(built.files))
            status = "already built; " + (f"wrote again: {', '.join(restored)}" if restored
                                          else "nothing changed")
        else:
            clash = [n for n, b in built.files.items()
                     if paths.file(n).exists() and paths.file(n).read_bytes() != b]
            if clash:
                raise Stop(f"{paths.file(clash[0])} exists with other bytes; move it somewhere "
                           f"safe and run --sheet again. Nothing was written")
            for name, data in built.files.items():
                write_atomic(paths.file(name), data)
            paths.returned.parent.mkdir(parents=True, exist_ok=True)
            sheet_rec = OrderedDict([
                ("format", SEAL_FORMAT), ("kind", "sheet"), ("who", WHO),
                ("files", OrderedDict((n, sha256_bytes(b)) for n, b in built.files.items())),
                ("items", len(built.sample.rows)), ("inputs", inp.shas), ("made_at", now_iso())])
            append_record(paths, sheet_rec)
            status = "built now"
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say("  INPUTS (each checked)")
    for name, sha in inp.shas.items():
        say(f"    {name:28} {sha}")
    say(f"    matcher {MATCHER_VERSION}: frozen (code digest {MATCHER_DIGEST[:16]}...)")
    say("")
    say(f"  THE FRAME (D31): {len(inp.frame)} of the {len(inp.items)} S1 items, those T5 left "
        f"valid; the same items in both arms")
    per_arm = Counter(r["arm"] for r in built.sample.rows)
    say(f"  THE SHEET: {len(built.sample.rows)} items ("
        + ", ".join(f"{a} {per_arm[a]}" for a in ARMS) + "), in one order, arm hidden")
    if any(built.sample.unused.values()):
        say("    the frame is too small for the full allocation: "
            + ", ".join(f"{a} {built.sample.unused[a]} slots unused" for a in ARMS))
    say("    lock: every item reads back exactly (question, official answer, forms, rule")
    say("    line, answer)")
    say("")
    say(f"  FILES ({status})")
    for name in built.files:
        say(f"    {sheet_rec['files'][name]}  {paths.file(name).relative_to(paths.t6c)}")
    say("")
    say("  NEXT")
    say(f"    1. Read out\\{BRIEFING}, then mark out\\{SHEET} in a copy of out\\{MARKS_NAME};")
    say(f"       save the copy as returned\\{MARKS_NAME}.")
    say(f"    2. Do NOT open {KEY} (it holds the program's verdicts) or the answers files")
    say("       before the seal.")
    say("    3. --check-return, then --seal, then --compare. Send each report to Claude.")
    say("  (A6: this report prints no question, gold or answer.)")
    say("=" * 78)
    save_report(report)
    return 0


def read_return(paths: Paths, sheet_rec: dict) -> Tuple[bytes, Parsed]:
    if not paths.returned.exists():
        raise Stop(f"{paths.returned} is missing: save your filled copy of {MARKS_NAME} there")
    data = paths.returned.read_bytes()
    numbers = [f"{i:03d}" for i in range(1, sheet_rec["items"] + 1)]
    return data, parse_marks(data, sheet_rec["files"][SHEET], numbers)


def say_problems(res: Parsed) -> None:
    say(f"  {len(res.problems)} problems:")
    for p in res.problems[:40]:
        say(f"    {p}")
    if len(res.problems) > 40:
        say(f"    ... and {len(res.problems) - 40} more")


def run_check(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    banner("check of the returned marks (completeness and format only)")
    report = paths.report("stepT6c_check.txt")
    try:
        sheet_rec = record_of(read_records(paths), "sheet")
        if sheet_rec is None:
            raise Stop("no sheet yet: run --sheet first")
        data, res = read_return(paths, sheet_rec)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say(f"  file   : returned\\{MARKS_NAME}, sha256 {sha256_bytes(data)}")
    if res.problems:
        say_problems(res)
        say("  STATUS: INCOMPLETE - fix the lines listed, then run --check-return again.")
        code = 1
    else:
        cnt = Counter(v["mark"] for v in res.values.values())
        say(f"  read   : {len(res.values)} marks (c {cnt['c']}, w {cnt['w']}, a {cnt['a']})")
        say("  STATUS: COMPLETE - run --seal when you are sure; a sealed sheet is final.")
        code = 0
    say("=" * 78)
    save_report(report)
    return code


def run_seal(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    banner("seal of the returned marks")
    report = paths.report("stepT6c_seal.txt")
    try:
        recs = read_records(paths)
        sheet_rec = record_of(recs, "sheet")
        if sheet_rec is None:
            raise Stop("no sheet yet: run --sheet first")
        check_files(paths, sheet_rec, [SHEET])
        data, res = read_return(paths, sheet_rec)
        if res.problems:
            raise Stop(f"the marks are not complete ({len(res.problems)} problems); run "
                       f"--check-return")
        sha = sha256_bytes(data)
        old = record_of(recs, "seal")
        if old is not None and old["sha256"] != sha:
            raise Stop(f"refused: another file was sealed on {old['sealed_at']} (sha256 "
                       f"{old['sha256'][:16]}...); a sealed sheet is final")
        new = old is None
        if new:
            old = OrderedDict([
                ("format", SEAL_FORMAT), ("kind", "seal"), ("who", WHO), ("file", MARKS_NAME),
                ("sha256", sha), ("items", len(res.values)),
                ("sheet_sha256", sheet_rec["files"][SHEET]), ("sealed_at", now_iso())])
            append_record(paths, old)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say(f"  file   : returned\\{MARKS_NAME}")
    say(f"  sha256 : {sha}")
    say(f"  sealed : {old['sealed_at']}" + ("  (now)" if new else "  (earlier; the same file)"))
    say("  STATUS: PASS - send this report to Claude; then run --compare.")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# --compare (D33)
# ===========================================================================

def kappa_of(t: np.ndarray) -> float:
    t = np.asarray(t, dtype=float)
    n = t.sum()
    if n <= 0:
        return float("nan")
    p = t / n
    po = p[0, 0] + p[1, 1]
    pe = p[0].sum() * p[:, 0].sum() + p[1].sum() * p[:, 1].sum()
    return float("nan") if np.isclose(pe, 1.0) else float((po - pe) / (1 - pe))


def weighted_share(groups: Dict[str, List[bool]], sizes: Dict[str, int],
                   keys: Optional[Sequence[str]] = None) -> float:
    """The stratified estimator: sum N_h * mean_h / sum N_h, over the strata in
    `keys` that were sampled."""
    keys = [h for h in (keys if keys is not None else groups) if groups.get(h)]
    den = sum(sizes[h] for h in keys)
    return float(sum(sizes[h] * np.mean(groups[h]) for h in keys) / den) if den else float("nan")


def bootstrap_share(groups: Dict[str, List[bool]], sizes: Dict[str, int],
                    draws: int = DRAWS, seed: int = SEED) -> Tuple[float, float]:
    """Stratified percentile bootstrap 95% interval of weighted_share."""
    rng = np.random.default_rng(seed)
    num, den = np.zeros(draws), 0
    for h in sorted(groups):
        arr = np.asarray(groups[h], dtype=float)
        if not arr.size:
            continue
        idx = rng.integers(0, arr.size, size=(draws, arr.size))
        num += sizes[h] * arr[idx].mean(axis=1)
        den += sizes[h]
    if not den:
        return float("nan"), float("nan")
    lo, hi = np.percentile(num / den, [2.5, 97.5])
    return float(lo), float(hi)


def criterion_text(value: float, lower: float) -> str:
    if not np.isfinite(value):
        return "not defined"
    if value < REQUIRED:
        return f"FAILS (below {REQUIRED:.2f})"
    if not np.isfinite(lower) or lower < REQUIRED:
        return f"PASSES; the interval does not clear {REQUIRED:.2f}"
    return "PASSES"


@dataclass
class ArmResult:
    arm: str
    frame: int
    strata: "OrderedDict[str, dict]"        # name -> N, k, agree, c, w, a
    agree_w: float
    ci: Tuple[float, float]
    agree_k: int
    n: int
    kappa_w: float
    kappa_u: float
    by_type: "OrderedDict[str, dict]"       # type -> weighted, agree, n
    false_correct: Tuple[float, int, int]
    false_wrong: Tuple[float, int, int]
    a_share: Tuple[float, int, int]
    wrong_share: float                      # the matcher's wrong verdicts over the frame
    text: str

    @property
    def passed(self) -> bool:
        return np.isfinite(self.agree_w) and self.agree_w >= REQUIRED


def compute_arm(arm: str, rows: Sequence[dict], strata: Dict[str, dict], frame: int,
                draws: int = DRAWS) -> ArmResult:
    """`rows`: this arm's sheet items, each with type, verdict and mark."""
    sizes = {h: s["N"] for h, s in strata.items()}
    groups: Dict[str, List[bool]] = OrderedDict((h, []) for h in strata)
    marks: Dict[str, List[str]] = OrderedDict((h, []) for h in strata)
    for r in rows:
        h = f"{r['type']}/{r['verdict']}"
        groups[h].append((r["verdict"] == "correct") == (r["mark"] == "c"))
        marks[h].append(r["mark"])
    table = OrderedDict()
    for h, s in strata.items():
        cnt = Counter(marks[h])
        table[h] = OrderedDict([("N", s["N"]), ("k", s["k"]), ("agree", sum(groups[h])),
                                ("c", cnt["c"]), ("w", cnt["w"]), ("a", cnt["a"])])
    agree_w = weighted_share(groups, sizes)
    ci = bootstrap_share(groups, sizes, draws)
    tw, tu = np.zeros((2, 2)), np.zeros((2, 2))
    for h in strata:
        for m in marks[h]:
            i = 0 if h.endswith("/correct") else 1
            j = 0 if m == "c" else 1
            tw[i, j] += sizes[h] / len(marks[h])
            tu[i, j] += 1
    by_type = OrderedDict()
    for t in TYPES:
        keys = [h for h in strata if h.startswith(t + "/")]
        n_t = sum(len(groups[h]) for h in keys)
        if n_t:
            by_type[t] = OrderedDict([("weighted", weighted_share(groups, sizes, keys)),
                                      ("agree", sum(sum(groups[h]) for h in keys)), ("n", n_t)])

    def rate(verdict: str, hit) -> Tuple[float, int, int]:
        keys = [h for h in strata if h.endswith("/" + verdict)]
        g = {h: [hit(m) for m in marks[h]] for h in keys}
        return (weighted_share(g, sizes, keys), sum(sum(v) for v in g.values()),
                sum(len(v) for v in g.values()))
    wrong_n = sum(s["N"] for h, s in strata.items() if h.endswith("/wrong"))
    n = len(rows)
    agree_k = int(sum(sum(v) for v in groups.values()))
    return ArmResult(
        arm=arm, frame=frame, strata=table, agree_w=agree_w, ci=ci, agree_k=agree_k, n=n,
        kappa_w=kappa_of(tw), kappa_u=kappa_of(tu), by_type=by_type,
        false_correct=rate("correct", lambda m: m != "c"),
        false_wrong=rate("wrong", lambda m: m == "c"),
        a_share=rate("wrong", lambda m: m == "a"),
        wrong_share=wrong_n / frame if frame else float("nan"),
        text=criterion_text(agree_w, ci[0]))


def r6(x: float) -> Optional[float]:
    return None if x is None or not np.isfinite(x) else round(float(x), 6)


def results_bytes(results: Dict[str, ArmResult], sheet_rec: dict, seal: dict) -> bytes:
    arms = OrderedDict()
    for arm, r in results.items():
        arms[arm] = OrderedDict([
            ("frame", r.frame), ("sheet_items", r.n), ("strata", r.strata),
            ("agreement_weighted", r6(r.agree_w)),
            ("agreement_ci95", [r6(r.ci[0]), r6(r.ci[1])]),
            ("agreement_unweighted", [r.agree_k, r.n]),
            ("kappa_weighted", r6(r.kappa_w)), ("kappa_unweighted", r6(r.kappa_u)),
            ("by_type", OrderedDict((t, OrderedDict([("weighted", r6(v["weighted"])),
                                                     ("agree", v["agree"]), ("n", v["n"])]))
                                    for t, v in r.by_type.items())),
            ("false_correct", [r6(r.false_correct[0]), r.false_correct[1], r.false_correct[2]]),
            ("false_wrong", [r6(r.false_wrong[0]), r.false_wrong[1], r.false_wrong[2]]),
            ("a_share_of_wrong", [r6(r.a_share[0]), r.a_share[1], r.a_share[2]]),
            ("matcher_wrong_share_of_frame", r6(r.wrong_share)),
            ("criterion", f"design-weighted agreement >= {REQUIRED}; the point estimate decides"),
            ("result", r.text), ("passed", bool(r.passed))])
    return json_bytes(OrderedDict([
        ("format", RESULTS_FORMAT),
        ("matcher", OrderedDict([("version", MATCHER_VERSION), ("code_digest", MATCHER_DIGEST)])),
        ("inputs", sheet_rec["inputs"]),
        ("sheet", OrderedDict([("sha256", sheet_rec["files"][SHEET]),
                               ("key_sha256", sheet_rec["files"][KEY])])),
        ("marks", OrderedDict([("sha256", seal["sha256"]), ("sealed_at", seal["sealed_at"])])),
        ("bootstrap", OrderedDict([("draws", DRAWS), ("seed", SEED)])),
        ("arms", arms),
        ("certified", all(r.passed for r in results.values()))]))


def disagreement_bytes(rows: Sequence[dict], inp: Inputs, marks: Dict[str, dict]) -> bytes:
    """The text of every disagreement, for Claude's classification (bug, gap or
    slip; D33). A data file, not a report: it holds questions, golds, answers
    and notes."""
    out = [OrderedDict([
        ("kind", "header"), ("format", DISAGREE_FORMAT),
        ("note", "T6c disagreements, for Claude's classification against the written rule "
                 "(claude/stepT6-preregistration.md, sections 3.2-3.3); written after the seal")])]
    for r in rows:
        m = marks[r["n"]]
        if (r["verdict"] == "correct") == (m["mark"] == "c"):
            continue
        it = inp.items[r["qid"]]
        answer = inp.answers[r["arm"]][r["qid"]]["answer"]
        v = tm.match(it, answer)
        out.append(OrderedDict([
            ("n", r["n"]), ("arm", r["arm"]), ("qid", r["qid"]), ("type", r["type"]),
            ("verdict", r["verdict"]), ("reason", v.reason), ("span", v.span),
            ("mark", m["mark"]), ("note", m["note"]), ("question", it["question"]),
            ("gold_answers", it["gold_answers"]), ("unit", it.get("unit")),
            ("tolerance", it.get("tolerance")), ("answer", answer)]))
    return jsonl_bytes(out)


def fmt(x: Optional[float], nd: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def run_compare(paths: Optional[Paths] = None, pins: Optional[Pins] = None,
                alloc=ALLOCATION, draws: int = DRAWS) -> int:
    paths = paths or Paths()
    pins = pins or Pins()
    banner("compare: the matcher against the sealed marks (D33)")
    report = paths.report("stepT6c_compare.txt")
    try:
        recs = read_records(paths)
        sheet_rec = record_of(recs, "sheet")
        seal = record_of(recs, "seal")
        if sheet_rec is None or seal is None:
            raise Stop("the marks are not sealed yet: --compare runs only after --seal")
        check_files(paths, sheet_rec, [SHEET, KEY])
        inp = load_inputs(paths, pins)
        built = build(inp, alloc)
        if built.files[KEY] != paths.key.read_bytes():
            raise Stop(f"{KEY} cannot be rebuilt from the inputs as it was written")
        data = paths.returned.read_bytes() if paths.returned.exists() else b""
        if sha256_bytes(data) != seal["sha256"]:
            raise Stop(f"returned\\{MARKS_NAME} is not the file sealed on {seal['sealed_at']}")
        res = parse_marks(data, sheet_rec["files"][SHEET],
                          [r["n"] for r in built.sample.rows])
        if res.problems:
            raise Stop("the sealed marks do not parse: " + "; ".join(res.problems[:3]))
        results: "OrderedDict[str, ArmResult]" = OrderedDict()
        for arm in ARMS:
            rows = [dict(r, mark=res.values[r["n"]]["mark"]) for r in built.sample.rows
                    if r["arm"] == arm]
            results[arm] = compute_arm(arm, rows, built.sample.strata[arm], len(inp.frame), draws)
        out = OrderedDict([(paths.results, results_bytes(results, sheet_rec, seal)),
                           (paths.disagreements,
                            disagreement_bytes(built.sample.rows, inp, res.values))])
        for p, b in out.items():
            if p.exists() and p.read_bytes() != b:
                raise Stop(f"{p.name} exists with other content; nothing was written. Send this "
                           f"report to Claude")
        for p, b in out.items():
            write_atomic(p, b)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say(f"  sheet {sheet_rec['files'][SHEET][:16]}..., key {sheet_rec['files'][KEY][:16]}... "
        f"(rebuilt: the same bytes)")
    say(f"  marks {seal['sha256'][:16]}..., sealed {seal['sealed_at']}")
    say(f"  matcher {MATCHER_VERSION}, code digest {MATCHER_DIGEST[:16]}...")
    say(f"  frame (D31): {len(inp.frame)} S1 items valid in T5, in each arm")
    say("  Agreement: the matcher says correct and the mark is c, or it says wrong and the")
    say("  mark is w or a.")
    disagree: List[dict] = []
    for arm, r in results.items():
        say("")
        say(f"  {arm.upper()}")
        say("    stratum             N_h   k_h   weight   c    w    a   agree")
        for h, s in r.strata.items():
            w = s["N"] / s["k"] if s["k"] else float("nan")
            say(f"    {h:17} {s['N']:5d} {s['k']:5d} {fmt(w, 2):>8} {s['c']:4d} {s['w']:4d} "
                f"{s['a']:4d} {s['agree']:6d}")
        say(f"    the matcher's verdicts over the frame: wrong {fmt(r.wrong_share)} of "
            f"{r.frame} (T6e's e, if certified)")
        say(f"    PRIMARY  design-weighted agreement {fmt(r.agree_w)}, stratified bootstrap 95% "
            f"[{fmt(r.ci[0])}, {fmt(r.ci[1])}]")
        say(f"    -> {r.text}")
        say(f"    unweighted agreement {r.agree_k} of {r.n} = {fmt(r.agree_k / r.n if r.n else float('nan'))}")
        say(f"    kappa (verdict vs c / not c): design-weighted {fmt(r.kappa_w)}, unweighted "
            f"{fmt(r.kappa_u)}")
        say("    per answer type (design-weighted; count): " + "; ".join(
            f"{t} {fmt(v['weighted'])} ({v['agree']} of {v['n']})" for t, v in r.by_type.items()))
        say(f"    false-correct (verdict correct, mark w or a): {fmt(r.false_correct[0])} "
            f"({r.false_correct[1]} of {r.false_correct[2]})")
        say(f"    false-wrong (verdict wrong, mark c): {fmt(r.false_wrong[0])} "
            f"({r.false_wrong[1]} of {r.false_wrong[2]})")
        say(f"    a marks among wrong verdicts (the rule's strictness): {fmt(r.a_share[0])} "
            f"({r.a_share[1]} of {r.a_share[2]})")
        for row in built.sample.rows:
            if row["arm"] == arm and (row["verdict"] == "correct") != \
                    (res.values[row["n"]]["mark"] == "c"):
                disagree.append(dict(row, mark=res.values[row["n"]]["mark"]))
    say("")
    say(f"  DISAGREEMENTS: {len(disagree)} (for Claude's classification: bug, gap or slip)")
    say("    no.  arm    qid          type    verdict  reason          mark")
    for d in disagree:
        say(f"    {d['n']}  {d['arm']:6} {d['qid']:12} {d['type']:7} {d['verdict']:8} "
            f"{d['reason']:15} {d['mark']}")
    say("")
    say(f"  FILES  {paths.results.name}  sha256 {file_sha(paths.results)}")
    say(f"         {paths.disagreements.name}  sha256 {file_sha(paths.disagreements)}")
    say("         (the second holds the text of the disagreements: send it to Claude only)")
    say("=" * 78)
    for arm, r in results.items():
        say(f"  RESULT {arm:6}: {r.text}")
    if all(r.passed for r in results.values()):
        say(f"  {MATCHER_VERSION} is certified for this frame in both arms. Next: T6d.")
    else:
        failed = [a for a, r in results.items() if not r.passed]
        say(f"  Not certified for {', '.join(failed)}: a new matcher version, then a fresh draw")
        say("  from the answers not yet sampled (D33); T6d waits for that arm.")
    say("  Send this report and t6c_disagreements.jsonl to Claude.")
    say("  (A6: no question, gold, answer or note is printed in this report.)")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# Tests (invented items and answers only)
# ===========================================================================

def _term(qid, domain, question, golds):
    return {"qid": qid, "domain": domain, "subdomain": "x", "question": question,
            "gold_answers": golds, "answer_type": "term", "numeric_value": None, "unit": None,
            "tolerance": None, "source": {"kind": "grounded", "title": f"TITLE-{qid}"}}


def _num(qid, domain, question, gold, unit, tol):
    it = _term(qid, domain, question, [gold, f"{gold} {unit}"])
    it.update(answer_type="number", numeric_value=float(gold), unit=unit, tolerance=tol)
    it["source"] = {"kind": "computed"}
    return it


def _code(qid, question, output):
    it = _term(qid, "programming", question, [output])
    it.update(answer_type="code_output")
    it["source"] = {"kind": "executed"}
    return it


def _fixture() -> List[dict]:
    """Invented items: 6 per stratum, so that S1 (k = 4 in the tests) leaves two
    out of each. Every question and gold carries a SECRET marker for A6."""
    out = []
    for i in range(6):
        out.append(_term(f"phy_{10001 + i}", "physics", f"SECRETQ phy {i}: which quantity?",
                         [f"quantum{i}x", f"quantum {i} x"]))
        out.append(_term(f"bio_{10001 + i}", "biology", f"SECRETQ bio {i}: which organ?",
                         [f"organel{i}z"]))
        out.append(_num(f"phy_{20001 + i}", "physics", f"SECRETQ num {i}: energy in kJ?",
                        f"{12 + i}.5", "kJ", 0.05))
        out.append(_code(f"prog_{30001 + i}", f"SECRETQ code {i}: what does it print?",
                         f"[{i}, 4, 9]"))
    return out


def _answer(item: dict, right: bool) -> str:
    g = item["gold_answers"][0]
    if not right:
        return {"term": "SECRETA I am not sure.", "number": "SECRETA about 99.9 kJ",
                "code": "SECRETA (7, 7)"}[tm.rule_of(item)]
    return {"term": f"SECRETA It is {g}.", "number": f"SECRETA roughly {g} kJ",
            "code": f"SECRETA It prints {g}"}[tm.rule_of(item)]


class _Tree:
    """A temporary techqa tree: the invented batch, T5c's items file, and both
    answers files. S1 is drawn with k = 4 per stratum."""

    def __init__(self, case: unittest.TestCase, invalid_prefix: Optional[str] = "bio_",
                 empty: Sequence[Tuple[str, str]] = ()):
        """`invalid_prefix`: the first S1 qid with this prefix is invalid in T5.
        `empty`: (arm, prefix) pairs; the first S1 qid with the prefix gets an
        empty answer in that arm."""
        self.tmp = tempfile.TemporaryDirectory()
        case.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paths = Paths(techqa_dir=root / "techqa", out_dir=root / "outputs",
                           batch=root / "techqa" / "drafts" / "t4_batch1.jsonl")
        self.items = _fixture()
        for pt in (mock.patch.object(tp, "K_DEFAULT", 4), mock.patch.object(tp, "K_BY_STRATUM", {})):
            pt.start()
            case.addCleanup(pt.stop)
        write_atomic(self.paths.batch_path(), jsonl_bytes(self.items))
        self.s1 = tp.draw_s1(self.items)
        first = {pre: next(q for q in sorted(self.s1) if q.startswith(pre))
                 for pre in [invalid_prefix] + [p for _, p in empty] if pre}
        self.invalid = [first[invalid_prefix]] if invalid_prefix else []
        empty = [(arm, first[pre]) for arm, pre in empty]
        self.empty = list(empty)
        by_qid = {it["qid"]: it for it in self.items}
        rows = [{"kind": "header", "format": T5C_FORMAT}]
        rows += [{"qid": q, "s1": True, "status": "invalid" if q in self.invalid else "valid"}
                 for q in sorted(self.s1)]
        data = jsonl_bytes(rows)
        write_atomic(self.paths.t5c_items, data)
        write_atomic(self.paths.t5c_manifest,
                     f"{sha256_bytes(data)}  data/techqa/checks/t5c_items.jsonl\n".encode("utf-8"))
        for a, arm in enumerate(ARMS):
            body = []
            for i, q in enumerate(sorted(self.s1)):
                ans = "" if (arm, q) in empty else _answer(by_qid[q], (i + a) % 2 == 0)
                body.append({"qid": q, "dataset": "techqa_" + by_qid[q]["domain"], "arm": arm,
                             "answer": ans, "n_content": 5, "truncated": False})
            write_atomic(self.paths.answers(arm), jsonl_bytes(
                [{"format": ANSWERS_FORMAT, "arm": arm, "n": len(body), "note": "x"}] + body))
        self.pins = Pins(batch=None, s1=None, answers=None)
        self.alloc = OrderedDict([(("term", "correct"), 2), (("term", "wrong"), 2),
                                  (("number", "correct"), 2), (("number", "wrong"), 2),
                                  (("code", "correct"), 1), (("code", "wrong"), 1)])

    def run(self, fn, *args, **kw):
        QUIET[0] = True
        try:
            return fn(*args, paths=self.paths, **kw)
        finally:
            QUIET[0] = False

    def sheet(self):
        return self.run(run_sheet, pins=self.pins, alloc=self.alloc)

    def compare(self):
        return self.run(run_compare, pins=self.pins, alloc=self.alloc, draws=500)

    def key(self) -> dict:
        return json.loads(self.paths.key.read_text(encoding="utf-8"))

    def fill(self, flip: Sequence[str] = (), marks: Optional[Dict[str, str]] = None) -> None:
        """Mark every item as the matcher decided (c for correct, w for wrong),
        except the numbers in `flip` (c <-> w) and any number in `marks`."""
        key = self.key()
        lines = self.paths.file(MARKS_NAME).read_text(encoding="utf-8").split("\n")
        verdict = {r["n"]: r["verdict"] for r in key["items"]}
        out = []
        for ln in lines:
            m = re.match(r"^(\d{3}) \|", ln)
            if m:
                n = m.group(1)
                mark = "c" if verdict[n] == "correct" else "w"
                if n in flip:
                    mark = "w" if mark == "c" else "c"
                mark = (marks or {}).get(n, mark)
                ln = f"{n} | mark: {mark} | note: SECRETN {n}"
            out.append(ln)
        write_atomic(self.paths.returned, "\r\n".join(out).encode("utf-8"))

    def report(self, name: str) -> str:
        return self.paths.report(name).read_text(encoding="utf-8")


class TestRule(unittest.TestCase):

    def test_matcher_is_the_frozen_one(self):
        self.assertEqual(tm.VERSION, MATCHER_VERSION)
        self.assertEqual(matcher_digest(), MATCHER_DIGEST)

    def test_briefing_examples_follow_the_matcher(self):
        for item, answer, mark, why in EXAMPLES:
            got = tm.match(item, answer).correct
            self.assertEqual(got, mark == "c", f"{answer!r}: matcher {got}, briefing {mark}")
        self.assertEqual({m for _, _, m, _ in EXAMPLES}, set(MARKS))
        text = briefing_text()
        for item, answer, mark, why in EXAMPLES:
            self.assertIn(json.dumps(answer, ensure_ascii=False), text)
        self.assertIn(number_rule(_EX_KJ), text)
        self.assertFalse(tm.match(_EX_HEAT, "").correct)            # "an empty answer is w"

    def test_number_rule_is_t5s(self):
        t5_path = REPO_ROOT / "scripts" / "stepT5_human_worksheet.py"
        if not t5_path.exists():
            self.skipTest("the T5 tool is not here")
        import importlib.util
        spec = importlib.util.spec_from_file_location("stepT5_for_t6c_test", t5_path)
        t5 = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = t5
        spec.loader.exec_module(t5)
        items = [it for it in _fixture() if it["answer_type"] == "number"] + [_EX_KJ]
        real = Paths().batch_path()
        if real.exists():
            items += [json.loads(ln) for ln in real.read_text(encoding="utf-8").splitlines()
                      if ln.strip() and '"number"' in ln]
            items = [it for it in items if it["answer_type"] == "number"]
        for it in items:
            self.assertEqual(number_rule(it), t5.number_rule(it))

    def test_allocation(self):
        full = {h: 50 for h in ALLOCATION}
        self.assertEqual(allocate(full), (ALLOCATION, 0))
        # number/correct short by 15: they go to number/wrong
        k, left = allocate({**full, ("number", "correct"): 5})
        self.assertEqual((k[("number", "correct")], k[("number", "wrong")], left), (5, 35, 0))
        # both code strata short: 7 + 5 left go to the terms, one at a time, wrong first
        k, left = allocate({**full, ("code", "correct"): 3, ("code", "wrong"): 5})
        self.assertEqual((k[("code", "correct")], k[("code", "wrong")]), (3, 5))
        self.assertEqual((k[("term", "wrong")], k[("term", "correct")], left), (26, 26, 0))
        # terms run out: then numbers
        sizes = {("term", "correct"): 20, ("term", "wrong"): 21, ("number", "correct"): 50,
                 ("number", "wrong"): 50, ("code", "correct"): 0, ("code", "wrong"): 2}
        k, left = allocate(sizes)
        self.assertEqual((k[("term", "correct")], k[("term", "wrong")]), (20, 21))
        self.assertEqual(k[("number", "correct")] + k[("number", "wrong")], 40 + 18 - 1)
        self.assertEqual(sum(k.values()), 100)
        # a frame too small: everything is taken, the rest is reported
        k, left = allocate({h: 3 for h in ALLOCATION})
        self.assertEqual((sum(k.values()), left), (18, 82))

    def test_kappa_and_weighted_share(self):
        self.assertAlmostEqual(kappa_of(np.array([[20, 5], [10, 15]])), 0.4)
        g = {"a": [True, True, False, True], "b": [True, False]}
        self.assertAlmostEqual(weighted_share(g, {"a": 300, "b": 100}), (300 * 0.75 + 100 * 0.5) / 400)
        lo, hi = bootstrap_share(g, {"a": 300, "b": 100}, draws=2000)
        self.assertLess(lo, 0.6875)
        self.assertGreater(hi, 0.6875)
        self.assertEqual(criterion_text(0.95, 0.91), "PASSES")
        self.assertEqual(criterion_text(0.92, 0.85), "PASSES; the interval does not clear 0.90")
        self.assertEqual(criterion_text(0.89, 0.80), "FAILS (below 0.90)")

    def test_compute_arm_by_hand(self):
        strata = OrderedDict([("term/correct", {"N": 40, "k": 4}), ("term/wrong", {"N": 60, "k": 4})])
        rows = ([{"type": "term", "verdict": "correct", "mark": m} for m in "cccw"]
                + [{"type": "term", "verdict": "wrong", "mark": m} for m in "wwac"])
        r = compute_arm("llada", rows, strata, 100, draws=200)
        self.assertAlmostEqual(r.agree_w, (40 * 0.75 + 60 * 0.75) / 100)
        self.assertEqual((r.agree_k, r.n), (6, 8))
        self.assertAlmostEqual(r.false_correct[0], 0.25)
        self.assertAlmostEqual(r.false_wrong[0], 0.25)
        self.assertAlmostEqual(r.a_share[0], 0.25)
        self.assertAlmostEqual(r.wrong_share, 0.6)
        # weighted table: correct row 10 per item (3 c, 1 not), wrong row 15 per item (1 c, 3 not)
        self.assertAlmostEqual(r.kappa_w, kappa_of(np.array([[30, 10], [15, 45]])))
        self.assertAlmostEqual(r.kappa_u, kappa_of(np.array([[3, 1], [1, 3]])))
        self.assertEqual(r.text, "FAILS (below 0.90)")


class TestSheet(unittest.TestCase):

    def test_draw_and_sheet(self):
        tree = _Tree(self, empty=[("dream", "phy_1")])
        inp = load_inputs(tree.paths, tree.pins)
        self.assertNotIn(tree.invalid[0], inp.frame)                 # invalid in T5
        self.assertEqual(len(inp.frame), 15)
        arm_e, q_e = tree.empty[0]
        self.assertEqual(inp.verdicts[arm_e][q_e].reason, "empty")   # an empty answer is wrong
        b = build(inp, tree.alloc)
        self.assertEqual(b.lock, [])
        self.assertEqual(len(b.sample.rows), 20)
        self.assertEqual(Counter(r["arm"] for r in b.sample.rows), {"llada": 10, "dream": 10})
        # the draw: in each stratum, the first k by the registered hash
        for arm in ARMS:
            members = strata_of(inp, arm)
            for h, qs in members.items():
                k = b.sample.strata[arm][stratum_name(h)]["k"]
                want = sorted(qs, key=lambda q: rank_key(DRAW_SEED, arm, q))[:k]
                got = [r["qid"] for r in b.sample.rows if r["arm"] == arm
                       and (r["type"], r["verdict"]) == h]
                self.assertEqual(sorted(got), sorted(want))
        order = [rank_key(ORDER_SEED, r["arm"], r["qid"]) for r in b.sample.rows]
        self.assertEqual(order, sorted(order))
        # the sheet shows no verdict, arm, qid or stratum
        sheet = b.files[SHEET].decode("utf-8")
        for r in b.sample.rows:
            self.assertNotIn(r["qid"], sheet)
        for word in ("llada", "dream", "LLaDA", "Dream", "correct/", "/wrong", "term.match",
                     "number.value", "stratum", "weight"):
            self.assertNotIn(word, sheet)
        # an empty answer is shown as such, and a changed sheet fails the lock
        if any((r["arm"], r["qid"]) == (arm_e, q_e) for r in b.sample.rows):
            self.assertIn(EMPTY_ANSWER, sheet)
        cut = sheet.replace("| SECRETA", "| SECRETB", 1)
        self.assertTrue(lock_sheet(cut, b.sample, inp))
        self.assertTrue(lock_sheet(sheet.replace(NO_FORMS, "Also accepted:", 1), b.sample, inp)
                        or NO_FORMS not in sheet)
        # deterministic
        self.assertEqual(build(load_inputs(tree.paths, tree.pins), tree.alloc).files, b.files)

    def test_multiline_answer_reads_back(self):
        tree = _Tree(self)
        inp = load_inputs(tree.paths, tree.pins)
        for arm in ARMS:
            for q in inp.frame:
                inp.answers[arm][q] = dict(inp.answers[arm][q],
                                           answer=inp.answers[arm][q]["answer"] + "\n\n  more\n" + SEP)
        b = build(inp, tree.alloc)
        self.assertEqual(b.lock, [])

    def test_marks_parse(self):
        nums = ["001", "002", "003"]
        good = "\n".join(marks_head("e" * 64) + ["001 | mark: c | note:", "002 | mark: W | note: x | y",
                                                  "003 | mark: a | note:"])
        res = parse_marks(good.encode("utf-8"), "e" * 64, nums)
        self.assertEqual(res.problems, [])
        self.assertEqual(res.values["002"], {"mark": "w", "note": "x | y"})
        bad = "\n".join(marks_head("e" * 64) + ["001 | mark:  | note:", "001 | mark: c | note:",
                                                 "004 | mark: c | note:"])
        probs = parse_marks(bad.encode("utf-8"), "e" * 64, nums).problems
        self.assertTrue(any("001: two lines" in p for p in probs))
        self.assertTrue(any("number 004" in p for p in probs))
        self.assertTrue(any("003: the line is missing" in p for p in probs))
        self.assertTrue(parse_marks("x".encode("utf-16"), "e" * 64, nums).problems)
        other = "\n".join(marks_head("f" * 64) + ["001 | mark: c | note:"])
        self.assertTrue(any("header" in p for p in parse_marks(other.encode(), "e" * 64, ["001"]).problems))


class TestFlow(unittest.TestCase):

    def test_sheet_seal_compare(self):
        tree = _Tree(self)
        p = tree.paths
        self.assertEqual(tree.run(run_compare, pins=tree.pins), 2)          # nothing yet
        self.assertEqual(tree.sheet(), 0)
        rep = tree.report("stepT6c_sheet.txt")
        self.assertIn("built now", rep)
        self.assertIn("THE SHEET: 20 items (llada 10, dream 10)", rep)
        for name in (BRIEFING, SHEET, MARKS_NAME, KEY):
            self.assertTrue(p.file(name).exists(), name)
        # a second --sheet changes nothing; a missing file is written again
        before = {n: p.file(n).read_bytes() for n in (BRIEFING, SHEET, MARKS_NAME, KEY)}
        self.assertEqual(tree.sheet(), 0)
        self.assertIn("nothing changed", tree.report("stepT6c_sheet.txt"))
        p.file(SHEET).unlink()
        self.assertEqual(tree.sheet(), 0)
        self.assertIn("wrote again: T6c_sheet.txt", tree.report("stepT6c_sheet.txt"))
        self.assertEqual({n: p.file(n).read_bytes() for n in before}, before)
        # before the seal: no compare; incomplete marks are refused
        self.assertEqual(tree.compare(), 2)
        self.assertIn("not sealed yet", tree.report("stepT6c_compare.txt"))
        self.assertEqual(tree.run(run_check), 2)                           # no returned file
        tree.fill(marks={"005": ""})
        self.assertEqual(tree.run(run_check), 1)
        self.assertIn("005: mark must be c, w or a", tree.report("stepT6c_check.txt"))
        self.assertEqual(tree.run(run_seal), 2)
        # two disagreements: one correct verdict marked w, one wrong verdict marked c
        key = tree.key()
        first_c = next(r["n"] for r in key["items"] if r["arm"] == "llada" and r["verdict"] == "correct")
        first_w = next(r["n"] for r in key["items"] if r["arm"] == "llada" and r["verdict"] == "wrong")
        tree.fill(flip=[first_c, first_w])
        self.assertEqual(tree.run(run_check), 0)
        self.assertEqual(tree.run(run_seal), 0)
        self.assertEqual(tree.run(run_seal), 0)                            # the same file again
        sealed = p.returned.read_bytes()
        p.returned.write_bytes(sealed + b"\r\n")
        self.assertEqual(tree.run(run_seal), 2)                            # a sealed sheet is final
        self.assertEqual(tree.sheet(), 2)                                  # the sheet is final too
        p.returned.write_bytes(sealed)
        self.assertEqual(tree.compare(), 0)
        rep = tree.report("stepT6c_compare.txt")
        self.assertIn("DISAGREEMENTS: 2", rep)
        res = json.loads(p.results.read_text(encoding="utf-8"))
        dream, llada = res["arms"]["dream"], res["arms"]["llada"]
        self.assertEqual(dream["agreement_weighted"], 1.0)
        self.assertEqual(llada["agreement_unweighted"], [8, 10])
        # by hand: the weighted agreement of LLaDA, from the key's strata
        strata = key["strata"]["llada"]
        h_c = next(r for r in key["items"] if r["n"] == first_c)
        h_w = next(r for r in key["items"] if r["n"] == first_w)
        miss = {f"{h_c['type']}/correct": 1}
        miss[f"{h_w['type']}/wrong"] = miss.get(f"{h_w['type']}/wrong", 0) + 1
        num = sum(s["N"] * (s["k"] - miss.get(h, 0)) / s["k"] for h, s in strata.items() if s["k"])
        den = sum(s["N"] for h, s in strata.items() if s["k"])
        self.assertAlmostEqual(llada["agreement_weighted"], round(num / den, 6))
        self.assertFalse(res["certified"])
        self.assertIn("RESULT llada : FAILS (below 0.90)", rep)
        self.assertIn("RESULT dream : PASSES", rep)
        dis = [json.loads(x) for x in p.disagreements.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sorted(d["n"] for d in dis[1:]), sorted([first_c, first_w]))
        self.assertTrue(all(d["question"].startswith("SECRETQ") for d in dis[1:]))
        # a re-run gives the same files; a changed key stops it
        files = {x: x.read_bytes() for x in (p.results, p.disagreements)}
        self.assertEqual(tree.compare(), 0)
        self.assertEqual({x: x.read_bytes() for x in files}, files)
        k = p.key.read_bytes()
        p.key.write_bytes(k.replace(b'"verdict": "wrong"', b'"verdict": "correct"', 1))
        self.assertEqual(tree.compare(), 2)
        self.assertIn("t6c_key.json is changed", tree.report("stepT6c_compare.txt"))
        p.key.write_bytes(k)
        # A6: no question, gold, answer or note in any report
        for name in ("stepT6c_sheet.txt", "stepT6c_check.txt", "stepT6c_seal.txt",
                     "stepT6c_compare.txt"):
            text = tree.report(name)
            for secret in ("SECRETQ", "SECRETA", "SECRETN", "quantum", "organel", "TITLE-"):
                self.assertNotIn(secret, text, name)

    def test_changed_inputs_stop(self):
        tree = _Tree(self)
        self.assertEqual(tree.sheet(), 0)
        path = tree.paths.answers("dream")
        path.write_bytes(path.read_bytes().replace(b"SECRETA I am not sure.", b"SECRETA no idea", 1))
        self.assertEqual(tree.sheet(), 2)
        self.assertIn("would differ from the one built", tree.report("stepT6c_sheet.txt"))
        # pinned answers: a file that is not T6b's is refused before anything
        pins = Pins(batch=None, s1=None, answers={"llada": "0" * 64, "dream": "0" * 64})
        self.assertEqual(tree.run(run_sheet, pins=pins, alloc=tree.alloc), 2)
        self.assertIn("not the sealed", tree.report("stepT6c_sheet.txt"))

    def test_missing_inputs_stop(self):
        tree = _Tree(self)
        tree.paths.answers("llada").unlink()
        self.assertEqual(tree.sheet(), 2)
        self.assertIn("modal volume get", tree.report("stepT6c_sheet.txt"))
        tree2 = _Tree(self)
        tree2.paths.t5c_manifest.write_text("0" * 64 + "  x\n", encoding="utf-8")
        self.assertEqual(tree2.sheet(), 2)
        self.assertIn("does not match its manifest", tree2.report("stepT6c_sheet.txt"))


def run_tests() -> int:
    QUIET[0] = True
    stream = io.StringIO()
    suite = unittest.TestSuite()
    for case in (TestRule, TestSheet, TestFlow):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    QUIET[0] = False
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Step T6c: the matcher LOCK.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--sheet", action="store_true", help="the frame, the draw, the sheet, the key")
    mode.add_argument("--check-return", action="store_true", help="check the returned marks")
    mode.add_argument("--seal", action="store_true", help="seal the returned marks (final)")
    mode.add_argument("--compare", action="store_true", help="after the seal: the statistics")
    args = ap.parse_args()
    if args.test:
        return run_tests()
    if args.sheet:
        return run_sheet()
    if args.check_return:
        return run_check()
    if args.seal:
        return run_seal()
    return run_compare()


if __name__ == "__main__":
    sys.exit(main())
