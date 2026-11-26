#!/usr/bin/env python3
"""
Step T10 - correctness on techqa v1.0, and the matcher's LOCK on non-pilot answers
==================================================================================

    python scripts\\stepT10_correctness.py --test
    python scripts\\stepT10_correctness.py --sheet          # after the three downloads
    python scripts\\stepT10_correctness.py --check-return   # your marks: complete?
    python scripts\\stepT10_correctness.py --seal           # seal them (final)
    python scripts\\stepT10_correctness.py --compare        # only after the seal

Design: claude/stepT10-design.md (approved by Ankur 2026-11-18, T10.D1-D8; T10.D4 (A):
Ankur marks alone, as at T6c).

WHAT IT DOES
============
1. The frozen matcher `techqa-match/1` gives its verdict on every v1.0 answer of both
   models (2 x 2,423), read only from the two answers files that T9's certificate names.
   These are the correctness labels T11-T14 read.
2. The LOCK on them: Ankur marks a stratified sample of non-pilot answers without seeing
   the verdicts; the marks are sealed; then they are compared with the matcher.
   Agreement must reach 0.90 per model (step 16's bar and the plan's).

T6c's method is reused, not restated. This script imports scripts/stepT6c_matcher_lock.py
(pinned) and calls its allocation with its fall-back order, its item format on the
sheet, its read-back of the sheet, its briefing's rule section (word for word), and its
statistics (`compute_arm`: the design-weighted agreement, the bootstrap interval, kappa,
the rates and the criterion). T10 adds its own frame, seeds, files and one census.

THE FRAME (T10.D2)
    v1.0's non-pilot items: 2,081 per model. The pilot's 342 (S1 minus T5d's 8) were
    reviewed at T6c and are not drawn again.

THE SAMPLE (T10.D3), per model
    T6c's strata (answer type x the matcher's verdict) and allocation (20 + 20 terms,
    20 + 20 numbers, 10 + 10 program output), with T6c's fall-back order, except that
    the program-output answers the matcher calls correct are taken whole, up to 50. In
    each stratum the members are ranked by sha256("techqa-T10:20260909:" + arm + ":" +
    qid). Design weights N_h / k_h. One sheet, both models, ordered by
    sha256("techqa-T10-order:20260909:" + arm + ":" + qid).

THE LOCKS
    1 inputs      v1.0 on its pin (read through T8's load_v1); T9's certificate by
                  content; both answers files = the sha256 it names; the matcher's
                  digest; T6c's and T8's code on their pins
    2 the pilot   the verdicts on the pilot's 342 answers per model reproduce T6c's
                  strata sizes (t6c_results.json)
    3 the sheet   every item reads back exactly; the briefing's rule is T6c's
    4 the seal    the marks complete, sealed before any comparison
    5 the table   one verdict per v1.0 answer per model, written once, for a model
                  whose LOCK passed

BLIND UNTIL THE SEAL (T10.D6)
    The sheet never shows a verdict, the model, the qid, a stratum or a weight. The key
    (t10_key.json) holds them; do not open it before the seal. The strata sizes, the
    per-model sheet sizes, the accuracy figures and the correctness tables come only
    with --compare. Reports print counts, qids, codes and digests; a question, a gold or
    an answer appears only on the sheet and in t10_disagreements.jsonl (for Claude).

FILES
    data\\techqa\\t8\\t8_answers_<arm>.jsonl, data\\techqa\\t9\\t9_certificate.json  (download)
    data\\techqa\\human\\t10\\out\\T10_briefing.txt, T10_sheet.txt, T10_marks.txt
    data\\techqa\\human\\t10\\returned\\T10_marks.txt                         (your marks)
    data\\techqa\\human\\t10\\t10_key.json, t10_seals.jsonl, t10_results.json,
        t10_disagreements.jsonl
    data\\techqa\\t10\\t10_correct_<arm>.jsonl          (the correctness tables, for T11)
    outputs\\stepT10_<mode>.txt                                         (the reports)
"""

import argparse
import hashlib
import importlib.util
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
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
try:
    from src import config, dataset_registry as dr, techqa, techqa_match as tm  # noqa: E402
    from src import techqa_pilot as tp                                         # noqa: E402
except ImportError as exc:                                                     # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                                       # pragma: no cover
        pass

# ===========================================================================
# T6c and T8, imported after their pins (never restated)
# ===========================================================================

T6C_SCRIPT = HERE / "stepT6c_matcher_lock.py"
T6C_SHA256 = "588b49be6707dc1141382472836fcc203437815f374bf48ab870f71bd52dba83"
T8_SCRIPT = HERE / "stepT8_generate.py"
T8_SHA256 = "71389350886181005e4ba61ab788a542f5839bd525565e4a33614b38a6a033d5"
T9_SHA256 = "cc897d16ec818ab6d74db8aef95814d9d06cc8dece2e9275ca20e3da6638dfdf"


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    """A step's module, after the sha256 of its LF text."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; T10 imports its code.")
    if pin is not None and _lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {_lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"T10 must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


t6c = load_pinned("stepT6c_for_t10", T6C_SCRIPT, T6C_SHA256)
t8 = load_pinned("stepT8_generate_for_t10", T8_SCRIPT, T8_SHA256)

# ===========================================================================
# Constants
# ===========================================================================

ARMS = t6c.ARMS
TYPES = t6c.TYPES
MATCHER_VERSION, MATCHER_DIGEST = t6c.MATCHER_VERSION, t6c.MATCHER_DIGEST
MARKS = t6c.MARKS
REQUIRED = t6c.REQUIRED
DRAWS, SEED = t6c.DRAWS, t6c.SEED
WHO = "ankur"

DRAW_SEED = "techqa-T10:20260909:"
ORDER_SEED = "techqa-T10-order:20260909:"
BASE_ALLOCATION = t6c.ALLOCATION                 # T6c's 20 + 20, 20 + 20, 10 + 10
CENSUS = ("code", "correct")                     # T10.D3: taken whole ...
CENSUS_CAP = 50                                  # ... up to 50 per model

PILOT_N = t8.PILOT_FRAME_N                       # 342
RETIRED = tuple(t8.PILOT_RETIRED)                # T5d's 8

CERT_FORMAT = "techqa-t9-certificate/1"
T9_CHECKS = ("file_field", "missing", "file_sha", "retired", "extra",
             "load", "decoder", "shape", "rounds", "ids", "text",
             "question", "qid", "prompt", "seed", "model",
             "answer", "answer_order", "coverage", "origin", "pilot_rows", "counts")
T8_ANSWERS_FORMAT = t8.ANSWERS_FORMAT
KEY_FORMAT = "techqa-t10-key/1"
SEAL_FORMAT = "techqa-t10-seal/1"
RESULTS_FORMAT = "techqa-t10-results/1"
DISAGREE_FORMAT = "techqa-t10-disagreements/1"
TABLE_FORMAT = "techqa-t10-correct/1"

BRIEFING = "T10_briefing.txt"
SHEET = "T10_sheet.txt"
MARKS_NAME = "T10_marks.txt"
KEY = "t10_key.json"
SHEET_FOOT = "End of the T10 sheet."

sha256_bytes = t6c.sha256_bytes
file_sha = t6c.file_sha
rank_key = t6c.rank_key
stratum_name = t6c.stratum_name
json_bytes = t6c.json_bytes
jsonl_bytes = t6c.jsonl_bytes
write_atomic = t6c.write_atomic
now_iso = t6c.now_iso
fmt = t6c.fmt
r6 = t6c.r6


class Stop(RuntimeError):
    """A condition that ends the run; the message says what to do."""


def from_t8(fn, *args, **kw):
    """Call T8's or T6b's code; their stops become T10's."""
    try:
        return fn(*args, **kw)
    except t8.Stop as exc:
        raise Stop(str(exc))


_lines: List[str] = []
QUIET = [False]


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(title: str) -> None:
    del _lines[:]
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T10: {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if not QUIET[0]:
        print(f"\nSaved to {path}")


# ===========================================================================
# Paths
# ===========================================================================

@dataclass
class Paths:
    techqa_dir: Path = field(default_factory=lambda: techqa.TECHQA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)

    @property
    def t10(self) -> Path:
        return self.techqa_dir / "human" / "t10"

    @property
    def outbox(self) -> Path:
        return self.t10 / "out"

    @property
    def returned(self) -> Path:
        return self.t10 / "returned" / MARKS_NAME

    @property
    def key(self) -> Path:
        return self.t10 / KEY

    @property
    def seals(self) -> Path:
        return self.t10 / "t10_seals.jsonl"

    @property
    def results(self) -> Path:
        return self.t10 / "t10_results.json"

    @property
    def disagreements(self) -> Path:
        return self.t10 / "t10_disagreements.jsonl"

    @property
    def certificate(self) -> Path:
        return self.techqa_dir / "t9" / "t9_certificate.json"

    @property
    def t6c_results(self) -> Path:
        return self.techqa_dir / "human" / "t6c" / "t6c_results.json"

    def answers(self, arm: str) -> Path:
        return self.techqa_dir / "t8" / f"t8_answers_{arm}.jsonl"

    def table(self, arm: str) -> Path:
        return self.techqa_dir / "t10" / f"t10_correct_{arm}.jsonl"

    def file(self, name: str) -> Path:
        return self.key if name == KEY else self.outbox / name

    def report(self, name: str) -> Path:
        return self.out_dir / name


def download_hint(path: Path) -> str:
    folder = path.parent.name                                  # t8 or t9
    return (f"{path.name} is missing. Download it from the data Volume (do not open it): "
            f"New-Item -ItemType Directory -Force data\\techqa\\{folder}; modal volume get "
            f"--force triage-data techqa/{folder}/{path.name} data\\techqa\\{folder}\\")


# ===========================================================================
# LOCK 1 and LOCK 2: the inputs
# ===========================================================================

def read_certificate(path: Path, v1_sha: str, split: str, total: int, pilot_n: int,
                     retired_n: int) -> Tuple[dict, str]:
    """T9's certificate, checked by content; returns it and its sha256."""
    if not Path(path).exists():
        raise Stop(download_hint(Path(path)))
    data = Path(path).read_bytes()
    try:
        doc = json.loads(data.decode("utf-8"))
    except ValueError:
        raise Stop(f"{Path(path).name} is not JSON")
    v = doc.get("techqa_v1") or {}
    problems = []
    if doc.get("format") != CERT_FORMAT:
        problems.append(f"its format is not {CERT_FORMAT}")
    if (v.get("manifest_sha256"), v.get("split"), v.get("total")) != (v1_sha, split, total):
        problems.append("it was made for another techqa v1.0")
    for arm in ARMS:
        a = (doc.get("arms") or {}).get(arm) or {}
        if a.get("trajectories") != total or a.get("pilot_retired_unchanged") != retired_n \
                or a.get("origin") != {"T6b": pilot_n, "T8": total - pilot_n}:
            problems.append(f"it does not certify all of {arm}'s trajectories")
        sha = str(a.get("t8_answers_sha256", ""))
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            problems.append(f"it names no answers file for {arm}")
    if list(doc.get("checks") or []) != list(T9_CHECKS):
        problems.append("its checks are not T9's")
    code = doc.get("code") or {}
    if code.get("scripts/stepT9_reconstruction_lock.py") != T9_SHA256 \
            or code.get("scripts/stepT8_generate.py") != T8_SHA256:
        problems.append("it was not written by the T9 code that ran (cc897d16...)")
    if problems:
        raise Stop(f"{Path(path).name}: " + "; ".join(problems))
    return doc, sha256_bytes(data)


def read_answers(path: Path, arm: str, qids: Sequence[str], pin: str,
                 v1_sha: str) -> Tuple[Dict[str, dict], str]:
    """T8's answers file for one model, the one T9 certified."""
    if not Path(path).exists():
        raise Stop(download_hint(Path(path)))
    data = Path(path).read_bytes()
    sha = sha256_bytes(data)
    if sha != pin:
        raise Stop(f"{Path(path).name} has sha256 {sha[:16]}..., not the {pin[:16]}... that T9 "
                   f"certified (download it again with --force; never edit it)")
    rows = [json.loads(ln) for ln in data.decode("utf-8").splitlines() if ln.strip()]
    head, body = (rows[0], rows[1:]) if rows else ({}, [])
    if head.get("format") != T8_ANSWERS_FORMAT or head.get("arm") != arm \
            or head.get("n") != len(body) or head.get("techqa_v1_manifest_sha256") != v1_sha:
        raise Stop(f"{Path(path).name} is not T8's answers file for {arm} and this v1.0")
    if [r.get("qid") for r in body] != list(qids) or any(r.get("arm") != arm for r in body):
        raise Stop(f"{Path(path).name} does not hold one answer per v1.0 item, in order")
    return {r["qid"]: r for r in body}, sha


def read_t6c_results(path: Path, pilot_n: int) -> Tuple[dict, str]:
    """T6c's results: certified, by the frozen matcher, on the T6b answers sealed at T6b."""
    if not Path(path).exists():
        raise Stop(f"{Path(path).name} is missing: T6c's --compare wrote it into "
                   f"data\\techqa\\human\\t6c\\")
    data = Path(path).read_bytes()
    doc = json.loads(data.decode("utf-8"))
    m = doc.get("matcher") or {}
    ok = (doc.get("format") == t6c.RESULTS_FORMAT and doc.get("certified") is True
          and (m.get("version"), m.get("code_digest")) == (MATCHER_VERSION, MATCHER_DIGEST)
          and all((doc.get("inputs") or {}).get(f"t6b_answers_{a}.jsonl")
                  == t8.T6B_ANSWERS_SHA256[a] for a in ARMS)
          and all(((doc.get("arms") or {}).get(a) or {}).get("frame") == pilot_n for a in ARMS))
    if not ok:
        raise Stop(f"{Path(path).name} is not T6c's certified result on the pilot's {pilot_n} "
                   f"items")
    return doc, sha256_bytes(data)


def stratum_sizes(verdicts: Dict[str, "tm.Verdict"], qids: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = OrderedDict((stratum_name(h), 0) for h in BASE_ALLOCATION)
    for q in qids:
        v = verdicts[q]
        h = stratum_name((v.rule, "correct" if v.correct else "wrong"))
        out[h] = out.get(h, 0) + 1
    return out


def pilot_again(verdicts: Dict[str, Dict[str, "tm.Verdict"]], pilot: Sequence[str],
                t6c_doc: dict) -> List[str]:
    """LOCK 2: the verdicts on the pilot's answers give T6c's strata sizes."""
    problems = []
    for arm in ARMS:
        want = {h: s["N"] for h, s in t6c_doc["arms"][arm]["strata"].items()}
        got = stratum_sizes(verdicts[arm], pilot)
        if dict(got) != want:
            problems.append(f"{arm}: the pilot's verdicts are not T6c's")
    return problems


@dataclass
class Inputs:
    items: Dict[str, dict]                          # v1.0 items by qid
    pilot: List[str]                                # the pilot's frame (342), sorted
    frame: List[str]                                # T10's frame: the other qids, sorted
    answers: Dict[str, Dict[str, dict]]             # arm -> qid -> T8's answers row
    verdicts: Dict[str, Dict[str, "tm.Verdict"]]    # arm -> qid -> verdict (every item)
    shas: "OrderedDict[str, str]"                   # input name -> sha256
    notes: List[str] = field(default_factory=list)


def matcher_digest() -> str:
    return tm.code_digest_of(Path(tm.__file__).read_bytes())


def assemble(paths: Paths, items: Dict[str, dict], pilot: Sequence[str], v1_sha: str,
             split: str, retired_n: int, notes: Sequence[str] = ()) -> Inputs:
    """LOCK 1 (the certificate, the answers, the matcher) and LOCK 2, on given items."""
    got = matcher_digest()
    if tm.VERSION != MATCHER_VERSION or got != MATCHER_DIGEST:
        raise Stop(f"src\\techqa_match.py is {tm.VERSION}, code digest {got[:16]}...; T10 uses "
                   f"{MATCHER_VERSION} ({MATCHER_DIGEST[:16]}...) only")
    qids = sorted(items)
    pilot = sorted(pilot)
    if not set(pilot) <= set(qids):
        raise Stop("a pilot item is not in v1.0")
    cert, cert_sha = read_certificate(paths.certificate, v1_sha, split, len(qids), len(pilot),
                                      retired_n)
    answers, shas = {}, OrderedDict()
    shas["techqa v1.0 MANIFEST.sha256"] = v1_sha
    shas["t9_certificate.json"] = cert_sha
    for arm in ARMS:
        answers[arm], shas[f"t8_answers_{arm}.jsonl"] = read_answers(
            paths.answers(arm), arm, qids, cert["arms"][arm]["t8_answers_sha256"], v1_sha)
    verdicts = {arm: {q: tm.match(items[q], answers[arm][q]["answer"]) for q in qids}
                for arm in ARMS}
    t6c_doc, shas["t6c_results.json"] = read_t6c_results(paths.t6c_results, len(pilot))
    problems = pilot_again(verdicts, pilot, t6c_doc)
    if problems:
        raise Stop("LOCK 2: " + "; ".join(problems))
    frame = sorted(set(qids) - set(pilot))
    shas["pilot qids"] = tp.qids_digest(pilot)
    shas["frame qids"] = tp.qids_digest(frame)
    shas["matcher code digest"] = got
    return Inputs(items, pilot, frame, answers, verdicts, shas, list(notes))


def load_inputs(paths: Paths) -> Inputs:
    """The real inputs: v1.0 through T8's load_v1, the pilot frame as T8 pinned it."""
    tb = from_t8(t8.load_t6b)
    v1 = from_t8(t8.load_v1, tb, dr.TECHQA_V1)
    try:
        s1 = sorted(it["qid"] for it in tp.load_s1())
    except FileNotFoundError as exc:
        raise Stop(f"t4_batch1 is missing: {exc}")
    except tp.PinError as exc:
        raise Stop(f"S1: {exc}")
    pilot = sorted(set(s1) - set(RETIRED))
    if len(pilot) != PILOT_N or not set(RETIRED) <= set(s1):
        raise Stop(f"the pilot's frame holds {len(pilot)} items, not {PILOT_N}")
    invalid = from_t8(t8.read_t5c_invalid, paths.techqa_dir, s1)
    if invalid is not None and invalid != sorted(RETIRED):
        raise Stop("T5c's invalid S1 items are not T5d's 8")
    items = {it["qid"]: it for it in v1.items}
    return assemble(paths, items, pilot, v1.manifest_sha, str(v1.spec["split"]), len(RETIRED),
                    notes=list(v1.notes))


# ===========================================================================
# The sample (T10.D3)
# ===========================================================================

def allocation_for(sizes: Dict[Tuple[str, str], int],
                   base: "OrderedDict[Tuple[str, str], int]" = BASE_ALLOCATION,
                   cap: int = CENSUS_CAP) -> "OrderedDict[Tuple[str, str], int]":
    """T6c's allocation, with the census stratum raised to all of its members (up to cap)."""
    alloc = OrderedDict(base)
    alloc[CENSUS] = max(base[CENSUS], min(sizes.get(CENSUS, 0), cap))
    return alloc


def strata_of(inp: Inputs, arm: str) -> "OrderedDict[Tuple[str, str], List[str]]":
    out: "OrderedDict[Tuple[str, str], List[str]]" = OrderedDict((h, []) for h in BASE_ALLOCATION)
    for q in inp.frame:
        v = inp.verdicts[arm][q]
        out[(v.rule, "correct" if v.correct else "wrong")].append(q)
    return out


@dataclass
class Sample:
    rows: List[dict]                                  # sheet order: n, arm, qid, type, verdict, reason
    strata: Dict[str, "OrderedDict[str, dict]"]       # arm -> stratum name -> N, k
    unused: Dict[str, int]
    alloc: Dict[str, "OrderedDict[str, int]"]         # arm -> stratum name -> allocation


def draw(inp: Inputs, base=BASE_ALLOCATION, cap: int = CENSUS_CAP) -> Sample:
    picked: List[dict] = []
    strata, unused, allocs = {}, {}, {}
    for arm in ARMS:
        members = strata_of(inp, arm)
        sizes = {h: len(qs) for h, qs in members.items()}
        alloc = allocation_for(sizes, base, cap)
        k, left = t6c.allocate(sizes, alloc)
        unused[arm] = left
        allocs[arm] = OrderedDict((stratum_name(h), a) for h, a in alloc.items())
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
    return Sample(rows, strata, unused, allocs)


# ===========================================================================
# The texts: briefing, sheet, marks, key
# ===========================================================================

def sheet_head(n_items: int) -> List[str]:
    title = f"TRIAGE - TechQA - T10: {n_items} model answers to mark ({WHO})"
    return [title, "-" * len(title),
            f"Read {BRIEFING} first: it states the rule, with examples. Mark each item",
            f"in {MARKS_NAME}, on the line with the same number: c, w or a, and a note",
            "if you like. The model's answer is shown after \"| \", line by line, exactly",
            "as it was scored. Nothing here says which model wrote it, or what the",
            "program decided.", ""]


def sheet_text(sample: Sample, inp: Inputs) -> str:
    out = sheet_head(len(sample.rows))
    for r in sample.rows:
        out += t6c.block(r["n"], inp.items[r["qid"]], inp.answers[r["arm"]][r["qid"]]["answer"])
    out += [t6c.SEP, SHEET_FOOT]
    return "\n".join(out) + "\n"


def lock_sheet(text: str, sample: Sample, inp: Inputs) -> List[str]:
    """No display truncation: the sheet read back shows every item exactly, in order."""
    fails = []
    head, blocks, tail = t6c.parse_sheet(text)
    if head != sheet_head(len(sample.rows)):
        fails.append("the head does not read back")
    if len(blocks) != len(sample.rows) or tail != [SHEET_FOOT]:
        return fails + [f"{len(blocks)} blocks read back, {len(sample.rows)} expected"]
    for r, (n, q, gold, ans) in zip(sample.rows, blocks):
        it = inp.items[r["qid"]]
        if (n, q, gold, ans) != (r["n"], it["question"], t6c.gold_lines(it),
                                 inp.answers[r["arm"]][r["qid"]]["answer"]):
            fails.append(f"item {r['n']} ({r['arm']}, {r['qid']}) does not read back exactly")
    return fails


def marks_head(sheet_sha: str) -> List[str]:
    return [f"# TRIAGE - TechQA - T10: the marks of {WHO}",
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
    """Completeness and format only (T6c's rules, with T10's header)."""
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
        m = t6c.MARK_RE.match(ln.strip())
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


T6C_MARKS_LINE = (f"THE MARKS - one per item, in {t6c.MARKS_NAME}, on the line with the "
                  f"same number")
T10_MARKS_LINE = f"THE MARKS - one per item, in {MARKS_NAME}, on the line with the same number"


def rule_section() -> List[str]:
    """T6c's briefing from THE MARKS to the line before HOW TO WORK: the marks, the rule
    and its examples, word for word; only the marks file's name is T10's."""
    lines = t6c.briefing_text().split("\n")
    start, end = lines.index(T6C_MARKS_LINE), lines.index("HOW TO WORK")
    return [T10_MARKS_LINE] + lines[start + 1:end]


def hours(n_items: int) -> str:
    return f"{n_items * 20 / 3600:.1f}-{n_items * 30 / 3600:.1f}"


def briefing_text(n_items: int) -> str:
    lines = [
        "TRIAGE - TechQA - T10: the briefing (read it before the sheet)",
        "===============================================================",
        "",
        "WHAT THIS STEP CHECKS",
        "A program, techqa_match, decides whether a model's answer to a TechQA question",
        "is correct. Step T6c checked it against your reading on the pilot's answers.",
        "T10 checks it again on answers to the other items of TechQA v1.0: you mark",
        f"{n_items} answers by the written rule below - the same rule as at T6c, word for",
        "word - without seeing what the program decided. Where you and the program",
        "differ, the rule settles it afterwards: the program has a bug, or the rule",
        "does not settle the case, or a mark did not follow the rule.",
        "",
        "WHAT YOU SEE",
        f"{SHEET} holds {n_items} items, numbered 001-{n_items:03d}. Each shows the question",
        "in full; the official answer, then every form that is also accepted; the number",
        "rule (numbers) or the code rule (a program's output); and one model's answer,",
        "each line after \"| \", exactly as it was scored. The answers come from two",
        "models, mixed in an order fixed by a hash. Nothing on the sheet says which model",
        "wrote an answer or what the program decided. A question can appear twice, once",
        "with each model's answer.",
        "",
    ] + rule_section() + [
        "HOW TO WORK",
        "- Alone, with no AI assistant. You may look a fact up or run a program, but",
        "  c and w are about what the answer states, by the rule; a is for an answer",
        "  that is right although the rule does not accept it.",
        "- If the rule does not settle a case, choose the mark you think it means and",
        "  say why in the note.",
        f"- About 20-30 seconds an item; {hours(n_items)} hours in all.",
        f"- Until your marks are sealed, do not open {KEY}, the answers files",
        "  (t8_answers_*.jsonl, t6b_answers_*.jsonl) or any T10 report other than the",
        "  check and seal reports. (The answers files also hold the pilot's answers,",
        "  which T6d's retest labels again.)",
        f"- Fill in a copy of {MARKS_NAME} and save it as returned\\{MARKS_NAME}; then",
        "  run --check-return and --seal. A sealed marks sheet is final. Then --compare.",
    ]
    return "\n".join(lines) + "\n"


def key_bytes(sample: Sample, inp: Inputs) -> bytes:
    """t10_key.json: no time stamp, so it can be rebuilt byte for byte."""
    return json_bytes(OrderedDict([
        ("format", KEY_FORMAT),
        ("note", "the T10 key: do not open it before the marks are sealed"),
        ("matcher", OrderedDict([("version", MATCHER_VERSION), ("code_digest", MATCHER_DIGEST)])),
        ("inputs", inp.shas),
        ("seeds", OrderedDict([("draw", DRAW_SEED), ("order", ORDER_SEED)])),
        ("census", OrderedDict([("stratum", stratum_name(CENSUS)), ("cap", CENSUS_CAP)])),
        ("allocation", sample.alloc),
        ("frame", len(inp.frame)),
        ("strata", sample.strata),
        ("unused_slots", sample.unused),
        ("items", sample.rows)]))


@dataclass
class Built:
    sample: Sample
    files: "OrderedDict[str, bytes]"          # name -> bytes: briefing, sheet, marks, key
    lock: List[str]


def build(inp: Inputs, base=BASE_ALLOCATION, cap: int = CENSUS_CAP) -> Built:
    sample = draw(inp, base, cap)
    sheet = sheet_text(sample, inp)
    files: "OrderedDict[str, bytes]" = OrderedDict()
    files[BRIEFING] = briefing_text(len(sample.rows)).encode("utf-8")
    files[SHEET] = sheet.encode("utf-8")
    files[MARKS_NAME] = marks_text(sha256_bytes(files[SHEET]),
                                   [r["n"] for r in sample.rows]).encode("utf-8")
    files[KEY] = key_bytes(sample, inp)
    return Built(sample, files, lock_sheet(sheet, sample, inp))


# ===========================================================================
# Records: the sheet and the seal (t10_seals.jsonl)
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
        raise Stop(f"t10_seals.jsonl holds {len(found)} {kind} records; send it to Claude")
    return found[0] if found else None


def check_files(paths: Paths, sheet_rec: dict, names: Sequence[str]) -> None:
    for name in names:
        got = file_sha(paths.file(name))
        if got != sheet_rec["files"][name]:
            raise Stop(f"{paths.file(name)} is {'missing' if got is None else 'changed'}; it must "
                       f"stay as built on {sheet_rec['made_at']} (run --sheet to write a "
                       f"missing file again)")


Loader = Callable[[Paths], Inputs]


def run_sheet(paths: Optional[Paths] = None, loader: Optional[Loader] = None,
              base=BASE_ALLOCATION, cap: int = CENSUS_CAP) -> int:
    paths = paths or Paths()
    loader = loader or load_inputs
    banner("the sheet (the matcher LOCK on non-pilot answers, T10.D2-D3)")
    report = paths.report("stepT10_sheet.txt")
    try:
        recs = read_records(paths)
        sheet_rec = record_of(recs, "sheet")
        if record_of(recs, "seal") is not None:
            raise Stop("the marks are sealed, so the sheet is final; --sheet changes nothing")
        inp = loader(paths)
        built = build(inp, base, cap)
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
    for line in inp.notes:
        say("  " + line.strip())
    for name, sha in inp.shas.items():
        say(f"    {name:30} {sha}")
    say(f"    matcher {MATCHER_VERSION}: frozen (code digest {MATCHER_DIGEST[:16]}...)")
    say(f"    T9's certificate: by content (v1.0, {len(inp.items)} per model, T9's code "
        f"{T9_SHA256[:12]}...); both answers files are the ones it names")
    say("")
    say(f"  LOCK 2: the verdicts on the pilot's {len(inp.pilot)} answers per model reproduce "
        f"T6c's strata sizes")
    say(f"  THE FRAME (T10.D2): {len(inp.frame)} non-pilot items, the same in both models")
    say(f"  THE SHEET: {len(built.sample.rows)} items, both models in one order, the model "
        f"hidden. Strata sizes and per-model counts come with --compare (T10.D6).")
    say("    lock: every item reads back exactly (question, official answer, forms, rule")
    say("    line, answer)")
    say("")
    say(f"  FILES ({status})")
    for name in built.files:
        say(f"    {sheet_rec['files'][name]}  {paths.file(name).relative_to(paths.t10)}")
    say("")
    say("  NEXT")
    say(f"    1. Read out\\{BRIEFING}, then mark out\\{SHEET} in a copy of out\\{MARKS_NAME};")
    say(f"       save the copy as returned\\{MARKS_NAME}.")
    say(f"    2. Do NOT open {KEY} (it holds the program's verdicts) or the answers files.")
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
    report = paths.report("stepT10_check.txt")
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
    report = paths.report("stepT10_seal.txt")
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
# --compare (T10.D5): T6c's statistics, the correctness tables, the accuracy
# ===========================================================================

def zero_bound(n: int) -> float:
    """With no disagreement on n items, the one-sided 95% upper bound on the rate."""
    return 1 - 0.05 ** (1 / n) if n else float("nan")


def results_bytes(results: Dict[str, "t6c.ArmResult"], sample: Sample, sheet_rec: dict,
                  seal: dict) -> bytes:
    arms = OrderedDict()
    for arm, r in results.items():
        arms[arm] = OrderedDict([
            ("frame", r.frame), ("sheet_items", r.n), ("allocation", sample.alloc[arm]),
            ("strata", r.strata),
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
        ("annotators", "one: the first author (T10.D4 (A))"),
        ("matcher", OrderedDict([("version", MATCHER_VERSION), ("code_digest", MATCHER_DIGEST)])),
        ("inputs", sheet_rec["inputs"]),
        ("sheet", OrderedDict([("sha256", sheet_rec["files"][SHEET]),
                               ("key_sha256", sheet_rec["files"][KEY])])),
        ("marks", OrderedDict([("sha256", seal["sha256"]), ("sealed_at", seal["sealed_at"])])),
        ("bootstrap", OrderedDict([("draws", DRAWS), ("seed", SEED)])),
        ("arms", arms),
        ("certified", all(r.passed for r in results.values()))]))


def disagreement_bytes(rows: Sequence[dict], inp: Inputs, marks: Dict[str, dict]) -> bytes:
    """The text of every disagreement, for Claude's classification (bug, gap or slip).
    A data file, not a report: it holds questions, golds, answers and notes."""
    out = [OrderedDict([
        ("kind", "header"), ("format", DISAGREE_FORMAT),
        ("note", "T10 disagreements, for Claude's classification against the written rule "
                 "(claude/stepT6-preregistration.md, sections 3.2-3.3); written after the seal")])]
    for r in rows:
        m = marks[r["n"]]
        if (r["verdict"] == "correct") == (m["mark"] == "c"):
            continue
        it = inp.items[r["qid"]]
        answer = inp.answers[r["arm"]][r["qid"]]["answer"]
        v = inp.verdicts[r["arm"]][r["qid"]]
        out.append(OrderedDict([
            ("n", r["n"]), ("arm", r["arm"]), ("qid", r["qid"]), ("type", r["type"]),
            ("verdict", r["verdict"]), ("reason", v.reason), ("span", v.span),
            ("mark", m["mark"]), ("note", m["note"]), ("question", it["question"]),
            ("gold_answers", it["gold_answers"]), ("unit", it.get("unit")),
            ("tolerance", it.get("tolerance")), ("answer", answer)]))
    return jsonl_bytes(out)


def table_bytes(inp: Inputs, arm: str, results_sha: str) -> bytes:
    """One verdict per v1.0 answer of `arm`: the labels T11-T14 read."""
    pilot = set(inp.pilot)
    rows = [OrderedDict([
        ("kind", "header"), ("format", TABLE_FORMAT), ("arm", arm),
        ("matcher", OrderedDict([("version", MATCHER_VERSION), ("code_digest", MATCHER_DIGEST)])),
        ("techqa_v1_manifest_sha256", inp.shas["techqa v1.0 MANIFEST.sha256"]),
        ("t9_certificate_sha256", inp.shas["t9_certificate.json"]),
        ("t8_answers_sha256", inp.shas[f"t8_answers_{arm}.jsonl"]),
        ("t10_results_sha256", results_sha),
        ("n", len(inp.items)),
        ("note", "correctness by techqa-match/1, LOCKed at T6c (pilot) and T10 (non-pilot), "
                 "one annotator")])]
    for q in sorted(inp.items):
        v, a, it = inp.verdicts[arm][q], inp.answers[arm][q], inp.items[q]
        rows.append(OrderedDict([
            ("qid", q), ("dataset", a["dataset"]), ("kind", it["source"]["kind"]),
            ("rule", v.rule), ("correct", bool(v.correct)), ("reason", v.reason),
            ("n_content", a["n_content"]), ("truncated", a["truncated"]),
            ("origin", "T6b" if q in pilot else "T8")]))
    return jsonl_bytes(rows)


def accuracy(inp: Inputs, arm: str) -> "OrderedDict[str, OrderedDict[str, Tuple[int, int]]]":
    """(correct, items) by model in all, by dataset, by kind and by origin."""
    pilot = set(inp.pilot)
    out: "OrderedDict[str, OrderedDict[str, List[int]]]" = OrderedDict(
        [("all", OrderedDict()), ("dataset", OrderedDict()), ("kind", OrderedDict()),
         ("origin", OrderedDict())])
    for q in sorted(inp.items):
        ok = int(bool(inp.verdicts[arm][q].correct))
        it = inp.items[q]
        for group, key in (("all", "all"), ("dataset", techqa.DATASET_PREFIX + it["domain"]),
                           ("kind", it["source"]["kind"]),
                           ("origin", "T6b" if q in pilot else "T8")):
            cell = out[group].setdefault(key, [0, 0])
            cell[0] += ok
            cell[1] += 1
    return OrderedDict((g, OrderedDict((k, (c[0], c[1])) for k, c in sorted(
        cells.items(), key=lambda kv: _group_order(g, kv[0])))) for g, cells in out.items())


def _group_order(group: str, key: str):
    if group == "dataset" and key in dr.TECHQA:
        return (0, dr.TECHQA.index(key))
    if group == "kind" and key in techqa.KINDS:
        return (0, techqa.KINDS.index(key))
    return (1, key)


def run_compare(paths: Optional[Paths] = None, loader: Optional[Loader] = None,
                base=BASE_ALLOCATION, cap: int = CENSUS_CAP, draws: int = DRAWS) -> int:
    paths = paths or Paths()
    loader = loader or load_inputs
    banner("compare: the matcher against the sealed marks; the correctness tables")
    report = paths.report("stepT10_compare.txt")
    try:
        recs = read_records(paths)
        sheet_rec = record_of(recs, "sheet")
        seal = record_of(recs, "seal")
        if sheet_rec is None or seal is None:
            raise Stop("the marks are not sealed yet: --compare runs only after --seal")
        check_files(paths, sheet_rec, [SHEET, KEY])
        inp = loader(paths)
        built = build(inp, base, cap)
        if built.files[KEY] != paths.key.read_bytes():
            raise Stop(f"{KEY} cannot be rebuilt from the inputs as it was written")
        data = paths.returned.read_bytes() if paths.returned.exists() else b""
        if sha256_bytes(data) != seal["sha256"]:
            raise Stop(f"returned\\{MARKS_NAME} is not the file sealed on {seal['sealed_at']}")
        res = parse_marks(data, sheet_rec["files"][SHEET], [r["n"] for r in built.sample.rows])
        if res.problems:
            raise Stop("the sealed marks do not parse: " + "; ".join(res.problems[:3]))
        results: "OrderedDict[str, t6c.ArmResult]" = OrderedDict()
        for arm in ARMS:
            rows = [dict(r, mark=res.values[r["n"]]["mark"]) for r in built.sample.rows
                    if r["arm"] == arm]
            results[arm] = t6c.compute_arm(arm, rows, built.sample.strata[arm], len(inp.frame),
                                           draws)
        rbytes = results_bytes(results, built.sample, sheet_rec, seal)
        out: "OrderedDict[Path, bytes]" = OrderedDict([
            (paths.results, rbytes),
            (paths.disagreements, disagreement_bytes(built.sample.rows, inp, res.values))])
        for arm, r in results.items():
            if r.passed:
                out[paths.table(arm)] = table_bytes(inp, arm, sha256_bytes(rbytes))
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
    say(f"  marks {seal['sha256'][:16]}..., sealed {seal['sealed_at']}; one annotator "
        f"(T10.D4 (A))")
    say(f"  matcher {MATCHER_VERSION}, code digest {MATCHER_DIGEST[:16]}...")
    say(f"  certificate {inp.shas['t9_certificate.json'][:16]}...; frame (T10.D2): "
        f"{len(inp.frame)} non-pilot items in each model")
    say("  Agreement: the matcher says correct and the mark is c, or it says wrong and the")
    say("  mark is w or a.")
    disagree: List[dict] = []
    for arm, r in results.items():
        say("")
        say(f"  {arm.upper()}   sheet items {r.n}")
        say("    stratum             N_h   k_h   weight   c    w    a   agree")
        for h, s in r.strata.items():
            w = s["N"] / s["k"] if s["k"] else float("nan")
            say(f"    {h:17} {s['N']:5d} {s['k']:5d} {fmt(w, 2):>8} {s['c']:4d} {s['w']:4d} "
                f"{s['a']:4d} {s['agree']:6d}")
        say(f"    PRIMARY  design-weighted agreement {fmt(r.agree_w)}, stratified bootstrap 95% "
            f"[{fmt(r.ci[0])}, {fmt(r.ci[1])}]")
        say(f"    -> {r.text}")
        say(f"    unweighted agreement {r.agree_k} of {r.n} = "
            f"{fmt(r.agree_k / r.n if r.n else float('nan'))}")
        if r.n and r.agree_k == r.n:
            say(f"    no disagreement: the one-sided 95% upper bound on the disagreement rate "
                f"is {fmt(zero_bound(r.n))} (the interval above is not a precision claim)")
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
        cc = r.strata.get(stratum_name(CENSUS), {})
        say(f"    program output called correct (the census, T10.D3): {cc.get('k', 0)} of "
            f"{cc.get('N', 0)} on the sheet, {cc.get('agree', 0)} agree")
        for row in built.sample.rows:
            if row["arm"] == arm and (row["verdict"] == "correct") != \
                    (res.values[row["n"]]["mark"] == "c"):
                disagree.append(dict(row, mark=res.values[row["n"]]["mark"]))
    say("")
    say("  ACCURACY (the matcher's verdicts on all v1.0 answers; descriptive, T10.D7)")
    for arm in ARMS:
        acc = accuracy(inp, arm)
        c, n = acc["all"]["all"]
        empty = sum(1 for v in inp.verdicts[arm].values() if v.reason == "empty")
        say(f"    {arm:6} {c} of {n} correct = {fmt(c / n if n else float('nan'))}; "
            f"empty answers {empty}")
        for group in ("dataset", "kind", "origin"):
            say(f"      {group:8}: " + "; ".join(f"{k} {cc}/{nn}" for k, (cc, nn)
                                                  in acc[group].items()))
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
    for arm in ARMS:
        if paths.table(arm).exists() and results[arm].passed:
            say(f"         {paths.table(arm).name}  sha256 {file_sha(paths.table(arm))}")
    say("=" * 78)
    for arm, r in results.items():
        say(f"  RESULT {arm:6}: {r.text}")
    if all(r.passed for r in results.values()):
        say(f"  {MATCHER_VERSION} is certified on the non-pilot answers of both models; the")
        say("  correctness tables are written. Upload them for T11:")
        say("      modal volume put --force triage-data data\\techqa\\t10 techqa/t10")
    else:
        failed = [a for a, r in results.items() if not r.passed]
        say(f"  Not certified for {', '.join(failed)}: no table for it. A new matcher version,")
        say("  never fitted to this sample, then a fresh draw (T10.D5).")
    say("  Send this report and t10_disagreements.jsonl to Claude.")
    say("  (A6: no question, gold, answer or note is printed in this report.)")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# Tests (invented items and answers only)
# ===========================================================================

SECRETS = ("SECRETQ", "SECRETA", "SECRETN", "quantum", "organel")


def _items(n_term: int, n_num: int, n_code: int, start: int) -> List[dict]:
    """Invented items: every question and gold carries a marker for A6."""
    out = []
    for i in range(n_term):
        out.append(t6c._term(f"phy_{start + i}", "physics", f"SECRETQ phy {start + i}: which?",
                             [f"quantum{start + i}x", f"quantum {start + i} x"]))
    for i in range(n_num):
        out.append(t6c._num(f"phy_{start + 5000 + i}", "physics",
                            f"SECRETQ num {start + i}: energy in kJ?", f"{12 + i % 50}.5", "kJ",
                            0.05))
    for i in range(n_code):
        out.append(t6c._code(f"prog_{start + 7000 + i}", f"SECRETQ code {start + i}: prints?",
                             f"[{i}, 4, 9]"))
    return out


class _World:
    """A temporary techqa tree: invented v1.0 items, T8-format answers files, a
    T9-format certificate and a T6c-format results file that agrees with the pilot's
    verdicts. Each test changes one thing."""

    V1_SHA = "1" * 64
    SPLIT = "v1.0"
    RETIRED_N = 2

    def __init__(self, case: unittest.TestCase, right: Optional[Callable] = None,
                 code_right: Optional[Dict[str, int]] = None):
        self.tmp = tempfile.TemporaryDirectory()
        case.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paths = Paths(techqa_dir=root / "techqa", out_dir=root / "outputs")
        pilot = _items(4, 4, 2, 10001)
        rest = _items(14, 14, 16, 20001)
        self.items = {it["qid"]: it for it in pilot + rest}
        self.pilot = sorted(it["qid"] for it in pilot)
        code = [q for q in sorted(self.items) if q not in self.pilot
                and tm.rule_of(self.items[q]) == "code"]
        code_right = code_right or {"llada": 2, "dream": 12}
        right = right or (lambda arm, i, q: (i + (arm == "dream")) % 2 == 0)
        self.answer_of: Dict[str, Dict[str, str]] = {}
        for a in ARMS:
            self.answer_of[a] = {}
            for i, q in enumerate(sorted(self.items)):
                it = self.items[q]
                ok = (code.index(q) < code_right[a]) if q in code else right(a, i, q)
                self.answer_of[a][q] = t6c._answer(it, ok)
        self.write_answers()
        self.write_certificate()
        self.write_t6c()
        self.base = OrderedDict([(("term", "correct"), 3), (("term", "wrong"), 3),
                                 (("number", "correct"), 3), (("number", "wrong"), 3),
                                 (("code", "correct"), 1), (("code", "wrong"), 1)])

    def write_answers(self) -> None:
        self.answer_sha = {}
        for arm in ARMS:
            body = [{"qid": q, "dataset": "techqa_" + self.items[q]["domain"], "arm": arm,
                     "answer": self.answer_of[arm][q], "n_content": 5, "truncated": False}
                    for q in sorted(self.items)]
            head = {"format": T8_ANSWERS_FORMAT, "arm": arm, "n": len(body),
                    "techqa_v1_manifest_sha256": self.V1_SHA, "note": "x"}
            data = ("\n".join(json.dumps(r, ensure_ascii=False) for r in [head] + body)
                    + "\n").encode("utf-8")
            write_atomic(self.paths.answers(arm), data)
            self.answer_sha[arm] = sha256_bytes(data)

    def cert_doc(self) -> dict:
        n, p = len(self.items), len(self.pilot)
        return OrderedDict([
            ("format", CERT_FORMAT),
            ("techqa_v1", {"split": self.SPLIT, "manifest_sha256": self.V1_SHA, "total": n}),
            ("arms", {a: {"t8_manifest_sha256": "2" * 64, "t8_answers_sha256": self.answer_sha[a],
                          "trajectories": n, "origin": {"T6b": p, "T8": n - p},
                          "pilot_retired_unchanged": self.RETIRED_N} for a in ARMS}),
            ("checks", list(T9_CHECKS)),
            ("code", {"scripts/stepT9_reconstruction_lock.py": T9_SHA256,
                      "scripts/stepT8_generate.py": T8_SHA256, "src/logging_patch.py": "3" * 64}),
            ("note", "x")])

    def write_certificate(self, doc: Optional[dict] = None) -> None:
        write_atomic(self.paths.certificate, json_bytes(doc or self.cert_doc()))

    def write_t6c(self, change: Optional[Callable] = None) -> None:
        arms = {}
        for arm in ARMS:
            verdicts = {q: tm.match(self.items[q], self.answer_of[arm][q]) for q in self.pilot}
            sizes = stratum_sizes(verdicts, self.pilot)
            arms[arm] = {"frame": len(self.pilot),
                         "strata": {h: {"N": n, "k": n} for h, n in sizes.items()}}
        doc = {"format": t6c.RESULTS_FORMAT, "certified": True,
               "matcher": {"version": MATCHER_VERSION, "code_digest": MATCHER_DIGEST},
               "inputs": {f"t6b_answers_{a}.jsonl": t8.T6B_ANSWERS_SHA256[a] for a in ARMS},
               "arms": arms}
        if change:
            doc = change(doc)
        write_atomic(self.paths.t6c_results, json_bytes(doc))

    def loader(self, paths: Paths) -> Inputs:
        return assemble(paths, self.items, self.pilot, self.V1_SHA, self.SPLIT, self.RETIRED_N,
                        notes=["  v1.0      : invented"])

    def run(self, fn, **kw):
        QUIET[0] = True
        try:
            return fn(paths=self.paths, **kw)
        finally:
            QUIET[0] = False

    def sheet(self, **kw):
        return self.run(run_sheet, loader=self.loader, base=self.base, **kw)

    def compare(self, **kw):
        return self.run(run_compare, loader=self.loader, base=self.base, draws=300, **kw)

    def key(self) -> dict:
        return json.loads(self.paths.key.read_text(encoding="utf-8"))

    def fill(self, flip: Sequence[str] = (), marks: Optional[Dict[str, str]] = None,
             crlf: bool = True) -> None:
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
        write_atomic(self.paths.returned, ("\r\n" if crlf else "\n").join(out).encode("utf-8"))

    def seal(self) -> int:
        self.run(run_check)
        return self.run(run_seal)

    def report(self, name: str) -> str:
        return self.paths.report(name).read_text(encoding="utf-8")


class TestPins(unittest.TestCase):
    def test_matcher_and_imports(self):
        self.assertEqual(tm.VERSION, MATCHER_VERSION)
        self.assertEqual(matcher_digest(), MATCHER_DIGEST)
        with self.assertRaises(SystemExit):
            load_pinned("t6c_wrong", T6C_SCRIPT, "0" * 64)
        with self.assertRaises(SystemExit):
            load_pinned("t8_wrong", T8_SCRIPT, "0" * 64)
        self.assertEqual(PILOT_N, 342)
        self.assertEqual(len(RETIRED), 8)

    def test_briefing_rule_is_t6cs(self):
        t6c_lines = t6c.briefing_text().split("\n")
        a, b = t6c_lines.index(T6C_MARKS_LINE), t6c_lines.index("HOW TO WORK")
        mine = rule_section()
        self.assertEqual(mine[1:], t6c_lines[a + 1:b])
        self.assertEqual(mine[0], T10_MARKS_LINE)
        text = briefing_text(123)
        self.assertIn("\n".join(t6c_lines[a + 1:b]), text)
        self.assertIn("123 items, numbered 001-123", text)
        self.assertIn(f"{hours(123)} hours in all", text)
        for item, answer, mark, _why in t6c.EXAMPLES:                  # the rule the code follows
            self.assertEqual(tm.is_correct(item, answer), mark == "c")

    def test_allocation_census(self):
        base = BASE_ALLOCATION
        self.assertEqual(allocation_for({CENSUS: 30})[CENSUS], 30)
        self.assertEqual(allocation_for({CENSUS: 3})[CENSUS], 10)
        self.assertEqual(allocation_for({CENSUS: 80})[CENSUS], 50)
        other = [h for h in base if h != CENSUS]
        self.assertEqual([allocation_for({CENSUS: 30})[h] for h in other], [base[h] for h in other])
        k, left = t6c.allocate({("term", "correct"): 100, ("term", "wrong"): 100,
                                ("number", "correct"): 100, ("number", "wrong"): 100,
                                ("code", "correct"): 3, ("code", "wrong"): 100},
                               allocation_for({CENSUS: 3}))
        self.assertEqual((k[CENSUS], k[("code", "wrong")], left), (3, 17, 0))   # T6c's fall-back


class TestT9Certificate(unittest.TestCase):
    """T10 reads the certificate that T9's own code writes."""

    def test_t9s_certificate_passes(self):
        path = HERE / "stepT9_reconstruction_lock.py"
        if not path.exists():
            self.skipTest("stepT9_reconstruction_lock.py is not here")
        t9 = load_pinned("stepT9_for_t10", path, T9_SHA256)
        self.assertEqual(tuple(t9.CHECKS), T9_CHECKS)
        self.assertEqual(t9.CERT_FORMAT, CERT_FORMAT)
        from types import SimpleNamespace as NS
        v1 = NS(spec={"split": "v1.0"}, manifest_sha="1" * 64, items=[None] * 2423)
        results = {a: NS(manifest_sha="2" * 64, answers_sha=c * 64, n=2423, retired=8,
                         origin={"T8": 2081, "T6b": 342}) for a, c in zip(ARMS, "ab")}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cert = Path(tmp.name) / "t9_certificate.json"
        cert.write_bytes(t9.certificate_bytes(v1, results))
        doc, _sha = read_certificate(cert, "1" * 64, "v1.0", 2423, 342, 8)
        self.assertEqual(doc["arms"]["dream"]["t8_answers_sha256"], "b" * 64)
        with self.assertRaises(Stop):
            read_certificate(cert, "1" * 64, "v1.0", 2423, 341, 8)


class TestT6cResults(unittest.TestCase):
    """T10 reads the results file that T6c's own code writes, and reproduces its strata."""

    def test_t6cs_results_pass(self):
        tree = t6c._Tree(self)
        tree.sheet()
        tree.fill()
        tree.run(t6c.run_seal)
        self.assertEqual(tree.compare(), 0)
        frame = json.loads(tree.paths.key.read_text(encoding="utf-8"))["frame"]
        real = dict(t8.T6B_ANSWERS_SHA256)
        t8.T6B_ANSWERS_SHA256.update({a: file_sha(tree.paths.answers(a)) for a in ARMS})
        try:
            doc, sha = read_t6c_results(tree.paths.results, frame)
        finally:
            t8.T6B_ANSWERS_SHA256.clear()
            t8.T6B_ANSWERS_SHA256.update(real)
        self.assertEqual(sha, file_sha(tree.paths.results))
        items = {it["qid"]: it for it in tree.items}
        valid = sorted(q for q in tree.s1 if q not in tree.invalid)
        answers = {a: {r["qid"]: r for r in [json.loads(x) for x in tree.paths.answers(a).read_text(
            encoding="utf-8").splitlines()][1:]} for a in ARMS}
        verdicts = {a: {q: tm.match(items[q], answers[a][q]["answer"]) for q in valid} for a in ARMS}
        self.assertEqual(pilot_again(verdicts, valid, doc), [])
        verdicts["dream"][valid[0]] = tm.Verdict(not verdicts["dream"][valid[0]].correct,
                                                 verdicts["dream"][valid[0]].rule, "x")
        self.assertEqual(pilot_again(verdicts, valid, doc),
                         ["dream: the pilot's verdicts are not T6c's"])


class TestReaders(unittest.TestCase):
    def setUp(self):
        self.w = _World(self)

    def test_certificate_by_content(self):
        w = self.w
        doc, sha = read_certificate(w.paths.certificate, w.V1_SHA, w.SPLIT, len(w.items),
                                    len(w.pilot), w.RETIRED_N)
        self.assertEqual(sha, file_sha(w.paths.certificate))
        bad = [(lambda d: d.update(format="other/1"), "its format"),
               (lambda d: d["techqa_v1"].update(manifest_sha256="0" * 64), "another techqa v1.0"),
               (lambda d: d["techqa_v1"].update(total=1), "another techqa v1.0"),
               (lambda d: d["techqa_v1"].update(split="t4_batch1"), "another techqa v1.0"),
               (lambda d: d["arms"]["dream"].update(trajectories=1), "all of dream's"),
               (lambda d: d["arms"]["llada"].update(origin={"T6b": 1, "T8": 1}), "all of llada's"),
               (lambda d: d["arms"]["llada"].update(pilot_retired_unchanged=0), "all of llada's"),
               (lambda d: d["arms"]["dream"].update(t8_answers_sha256="x"),
                "names no answers file for dream"),
               (lambda d: d.update(checks=list(T9_CHECKS)[:-1]), "its checks are not T9's"),
               (lambda d: d["code"].update({"scripts/stepT9_reconstruction_lock.py": "0" * 64}),
                "not written by the T9 code"),
               (lambda d: d["code"].update({"scripts/stepT8_generate.py": "0" * 64}),
                "not written by the T9 code")]
        for change, why in bad:
            d = json.loads(json.dumps(w.cert_doc()))
            change(d)
            w.write_certificate(d)
            with self.assertRaises(Stop) as cm:
                w.loader(w.paths)
            self.assertIn(why, str(cm.exception))
        w.paths.certificate.unlink()
        with self.assertRaises(Stop) as cm:
            w.loader(w.paths)
        self.assertIn("modal volume get --force triage-data techqa/t9/t9_certificate.json",
                      str(cm.exception))

    def test_answers_on_the_certificates_pins(self):
        w = self.w
        self.assertEqual(w.loader(w.paths).shas["t8_answers_dream.jsonl"], w.answer_sha["dream"])
        p = w.paths.answers("llada")
        p.write_bytes(p.read_bytes() + b"\n")
        with self.assertRaises(Stop) as cm:
            w.loader(w.paths)
        self.assertIn("that T9 certified", str(cm.exception))
        p.unlink()
        with self.assertRaises(Stop) as cm:
            w.loader(w.paths)
        self.assertIn("techqa/t8/t8_answers_llada.jsonl", str(cm.exception))

    def test_answers_format_order_and_v1(self):
        w = self.w
        qids = sorted(w.items)
        path = w.paths.answers("dream")
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        for change in (lambda h, b: (dict(h, n=h["n"] + 1), b),
                       lambda h, b: (dict(h, arm="llada"), b),
                       lambda h, b: (dict(h, format="other/1"), b),
                       lambda h, b: (dict(h, techqa_v1_manifest_sha256="0" * 64), b),
                       lambda h, b: (h, b[::-1]),
                       lambda h, b: (h, [dict(b[0], arm="llada")] + b[1:])):
            h, b = change(dict(rows[0]), [dict(x) for x in rows[1:]])
            data = ("\n".join(json.dumps(x) for x in [h] + b) + "\n").encode("utf-8")
            path.write_bytes(data)
            with self.assertRaises(Stop):
                read_answers(path, "dream", qids, sha256_bytes(data), w.V1_SHA)

    def test_t6c_results_and_the_pilot_again(self):
        w = self.w
        self.assertEqual(len(w.loader(w.paths).frame), len(w.items) - len(w.pilot))
        for change in (lambda d: dict(d, certified=False),
                       lambda d: dict(d, format="other/1"),
                       lambda d: dict(d, matcher={"version": "techqa-match/2",
                                                  "code_digest": MATCHER_DIGEST}),
                       lambda d: dict(d, inputs={**d["inputs"], "t6b_answers_llada.jsonl": "0" * 64}),
                       lambda d: dict(d, arms={**d["arms"], "dream": dict(d["arms"]["dream"],
                                                                          frame=1)})):
            w.write_t6c(change)
            with self.assertRaises(Stop):
                w.loader(w.paths)

        def other_sizes(d):
            strata = dict(d["arms"]["llada"]["strata"])
            strata["term/correct"] = {"N": strata["term/correct"]["N"] + 1, "k": 0}
            d["arms"]["llada"]["strata"] = strata
            return d
        w.write_t6c(other_sizes)
        with self.assertRaises(Stop) as cm:
            w.loader(w.paths)
        self.assertIn("LOCK 2: llada: the pilot's verdicts are not T6c's", str(cm.exception))
        w.paths.t6c_results.unlink()
        with self.assertRaises(Stop):
            w.loader(w.paths)

    def test_the_matcher_must_be_the_frozen_one(self):
        w = self.w
        real = tm.code_digest_of
        tm.code_digest_of = lambda data: "0" * 64
        try:
            with self.assertRaises(Stop):
                w.loader(w.paths)
        finally:
            tm.code_digest_of = real

    def test_a_pilot_item_must_be_in_v1(self):
        w = self.w
        with self.assertRaises(Stop) as cm:
            assemble(w.paths, w.items, w.pilot + ["bio_99999"], w.V1_SHA, w.SPLIT, w.RETIRED_N)
        self.assertIn("a pilot item is not in v1.0", str(cm.exception))


class TestFlow(unittest.TestCase):
    def setUp(self):
        self.w = _World(self)

    def test_sheet_draw_and_blindness(self):
        w = self.w
        self.assertEqual(w.sheet(), 0, w.report("stepT10_sheet.txt"))
        key = w.key()
        self.assertEqual(key["seeds"], {"draw": DRAW_SEED, "order": ORDER_SEED})
        inp = w.loader(w.paths)
        self.assertTrue(all(r["qid"] in inp.frame for r in key["items"]))     # never a pilot item
        for arm in ARMS:
            self.assertEqual(key["allocation"][arm]["code/correct"],
                             max(1, min(key["strata"][arm]["code/correct"]["N"], CENSUS_CAP)))
        self.assertEqual(key["strata"]["dream"]["code/correct"], {"N": 12, "k": 12})  # census
        self.assertEqual(key["strata"]["llada"]["code/correct"], {"N": 2, "k": 2})
        # ranked by T10's seed within each stratum, ordered by T10's order seed
        for arm in ARMS:
            for h, s in key["strata"][arm].items():
                members = [q for q in inp.frame if stratum_name((
                    inp.verdicts[arm][q].rule, "correct" if inp.verdicts[arm][q].correct
                    else "wrong")) == h]
                want = sorted(members, key=lambda q: rank_key(DRAW_SEED, arm, q))[:s["k"]]
                got = sorted((r["qid"] for r in key["items"] if r["arm"] == arm
                              and f"{r['type']}/{r['verdict']}" == h),
                             key=lambda q: rank_key(DRAW_SEED, arm, q))
                self.assertEqual(got, want)
        order = [rank_key(ORDER_SEED, r["arm"], r["qid"]) for r in key["items"]]
        self.assertEqual(order, sorted(order))
        sheet = w.paths.file(SHEET).read_text(encoding="utf-8")
        for r in key["items"]:
            self.assertNotIn(r["qid"], sheet)
        for word in ("llada", "dream", "LLaDA", "Dream", "correct/", "/wrong", "verdict"):
            self.assertNotIn(word, sheet)
        rep = w.report("stepT10_sheet.txt")
        for secret in SECRETS + ("term/correct", "code/correct", "llada 1", "dream 1"):
            self.assertNotIn(secret, rep)
        self.assertIn(f"THE SHEET: {len(key['items'])} items", rep)
        self.assertEqual(w.sheet(), 0)                                    # rebuilt: the same
        self.assertIn("already built; nothing changed", w.report("stepT10_sheet.txt"))

    def test_the_whole_flow_and_the_tables(self):
        w = self.w
        self.assertEqual(w.sheet(), 0)
        self.assertEqual(w.run(run_compare, loader=w.loader, base=w.base), 2)   # before the seal
        w.fill()
        self.assertEqual(w.run(run_check), 0)
        self.assertIn("STATUS: COMPLETE", w.report("stepT10_check.txt"))
        self.assertEqual(w.run(run_seal), 0)
        self.assertEqual(w.compare(), 0, w.report("stepT10_compare.txt"))
        rep = w.report("stepT10_compare.txt")
        res = json.loads(w.paths.results.read_text(encoding="utf-8"))
        self.assertTrue(res["certified"])
        for arm in ARMS:
            self.assertEqual(res["arms"][arm]["agreement_weighted"], 1.0)
            self.assertEqual(res["arms"][arm]["frame"], len(w.items) - len(w.pilot))
            rows = [json.loads(x) for x in w.paths.table(arm).read_text(encoding="utf-8").splitlines()]
            head, body = rows[0], rows[1:]
            self.assertEqual((head["format"], head["arm"], head["n"]), (TABLE_FORMAT, arm, len(w.items)))
            self.assertEqual(head["t10_results_sha256"], file_sha(w.paths.results))
            self.assertEqual([r["qid"] for r in body], sorted(w.items))
            want = {q: tm.is_correct(w.items[q], w.answer_of[arm][q]) for q in w.items}
            self.assertEqual({r["qid"]: r["correct"] for r in body}, want)
            self.assertEqual({r["qid"] for r in body if r["origin"] == "T6b"}, set(w.pilot))
        self.assertIn("RESULT llada : PASSES", rep)
        self.assertIn("no disagreement: the one-sided 95% upper bound", rep)
        self.assertIn("ACCURACY", rep)
        self.assertIn("modal volume put --force triage-data data\\techqa\\t10 techqa/t10", rep)
        for secret in SECRETS:
            self.assertNotIn(secret, rep)
        self.assertEqual(w.compare(), 0)                                  # a rerun: the same files

    def test_disagreements_fail_an_arm_and_write_no_table(self):
        w = self.w
        w.sheet()
        dream = [r["n"] for r in w.key()["items"] if r["arm"] == "dream"]
        w.fill(flip=dream[:6], marks={dream[6]: "a"})
        self.assertEqual(w.seal(), 0)
        self.assertEqual(w.compare(), 0)
        res = json.loads(w.paths.results.read_text(encoding="utf-8"))
        self.assertFalse(res["arms"]["dream"]["passed"])
        self.assertTrue(res["arms"]["llada"]["passed"])
        self.assertFalse(res["certified"])
        self.assertFalse(w.paths.table("dream").exists())
        self.assertTrue(w.paths.table("llada").exists())
        lines = w.paths.disagreements.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(x) for x in lines[1:]]
        self.assertEqual(sorted(r["n"] for r in rows), sorted(dream[:6] + (
            [dream[6]] if w.key()["items"][int(dream[6]) - 1]["verdict"] == "correct" else [])))
        rep = w.report("stepT10_compare.txt")
        self.assertIn("Not certified for dream", rep)
        for secret in SECRETS:
            self.assertNotIn(secret, rep)

    def test_the_seal_is_final_and_checked(self):
        w = self.w
        w.sheet()
        self.assertEqual(w.run(run_seal), 2)                              # nothing returned
        w.fill(marks={"001": "x"})
        self.assertEqual(w.run(run_check), 1)
        self.assertIn("001: mark must be c, w or a", w.report("stepT10_check.txt"))
        w.paths.returned.write_bytes("﻿hello".encode("utf-16"))
        self.assertEqual(w.run(run_check), 1)
        self.assertIn("UTF-16", w.report("stepT10_check.txt"))
        w.fill()
        lines = w.paths.returned.read_bytes().split(b"\r\n")
        w.paths.returned.write_bytes(b"\r\n".join(lines[:-2] + [b""]))          # a line lost
        self.assertEqual(w.run(run_check), 1)
        self.assertIn(": the line is missing", w.report("stepT10_check.txt"))
        w.fill()
        text = w.paths.returned.read_text(encoding="utf-8")
        for bad, why in ((text.replace("# Sheet: T10_sheet.txt", "# Sheet: other.txt"),
                          "the two header lines were changed"),
                         (text + "\r\n999 | mark: c | note:", "999 is not an item"),
                         (text + "\r\n001 | mark: c | note:", "001: two lines"),
                         (text + "\r\nhello", "not a numbered line")):
            w.paths.returned.write_text(bad, encoding="utf-8")
            self.assertEqual(w.run(run_check), 1)
            self.assertIn(why, w.report("stepT10_check.txt"))
            self.assertEqual(w.run(run_seal), 2)                          # never sealed
        w.fill()
        self.assertEqual(w.seal(), 0)
        w.fill(flip=["001"])
        self.assertEqual(w.run(run_seal), 2)                              # another file: refused
        self.assertIn("a sealed sheet is final", w.report("stepT10_seal.txt"))
        self.assertEqual(w.sheet(), 2)                                    # the sheet is final too
        self.assertEqual(w.compare(), 2)                                  # not the sealed file
        self.assertIn("is not the file sealed", w.report("stepT10_compare.txt"))

    def test_inputs_changed_after_the_sheet(self):
        w = self.w
        w.sheet()
        w.answer_of["llada"][sorted(w.items)[-1]] = "SECRETA changed"
        w.write_answers()
        w.write_certificate()
        self.assertEqual(w.sheet(), 2)
        self.assertIn("an input changed", w.report("stepT10_sheet.txt"))

    def test_inputs_changed_after_the_seal(self):
        w = self.w
        w.sheet()
        w.fill()
        w.seal()
        w.answer_of["dream"][sorted(w.items)[-1]] = "SECRETA changed"
        w.write_answers()
        w.write_certificate()
        self.assertEqual(w.compare(), 2)
        self.assertIn("cannot be rebuilt", w.report("stepT10_compare.txt"))
        self.assertFalse(w.paths.results.exists())

    def test_the_key_and_the_sheet_must_stay(self):
        w = self.w
        w.sheet()
        w.fill()
        w.seal()
        w.paths.key.write_bytes(w.paths.key.read_bytes() + b" ")
        self.assertEqual(w.compare(), 2)
        self.assertIn("changed", w.report("stepT10_compare.txt"))

    def test_a_table_with_other_content_is_not_overwritten(self):
        w = self.w
        w.sheet()
        w.fill()
        w.seal()
        w.paths.table("dream").parent.mkdir(parents=True, exist_ok=True)
        w.paths.table("dream").write_text("{}\n", encoding="utf-8")
        self.assertEqual(w.compare(), 2)
        self.assertEqual(w.paths.table("dream").read_text(encoding="utf-8"), "{}\n")
        self.assertFalse(w.paths.results.exists())

    def test_a_clash_before_the_first_sheet(self):
        w = self.w
        w.paths.file(SHEET).parent.mkdir(parents=True)
        w.paths.file(SHEET).write_text("mine\n", encoding="utf-8")
        self.assertEqual(w.sheet(), 2)
        self.assertEqual(w.paths.file(SHEET).read_text(encoding="utf-8"), "mine\n")

    def test_lock_sheet_finds_a_changed_item(self):
        w = self.w
        inp = w.loader(w.paths)
        built = build(inp, w.base)
        self.assertEqual(built.lock, [])
        text = built.files[SHEET].decode("utf-8").replace("SECRETQ", "SECRETX", 1)
        self.assertTrue(lock_sheet(text, built.sample, inp))
        sheet = built.files[SHEET].decode("utf-8")
        self.assertTrue(lock_sheet(sheet.replace(SHEET_FOOT, "the end"), built.sample, inp))
        self.assertTrue(lock_sheet(sheet.replace("Read T10_briefing.txt first", "Read it first"),
                                   built.sample, inp))

    def test_a_sheet_that_does_not_read_back_stops(self):
        global lock_sheet
        real = lock_sheet
        lock_sheet = lambda *a: ["item 001 does not read back"]
        try:
            self.assertEqual(self.w.sheet(), 2)
        finally:
            lock_sheet = real
        self.assertIn("does not read back", self.w.report("stepT10_sheet.txt"))
        self.assertFalse(self.w.paths.file(SHEET).exists())

    def test_zero_bound(self):
        self.assertAlmostEqual(zero_bound(100), 0.0295, places=4)
        self.assertTrue(np.isnan(zero_bound(0)))


class TestRealInputs(unittest.TestCase):
    def test_load_inputs_stops_cleanly_without_the_data(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        paths = Paths(techqa_dir=Path(tmp.name) / "techqa", out_dir=Path(tmp.name) / "outputs")
        QUIET[0] = True
        try:
            code = run_sheet(paths=paths)
        finally:
            QUIET[0] = False
        self.assertEqual(code, 2)
        self.assertIn("STATUS: STOPPED", paths.report("stepT10_sheet.txt").read_text(encoding="utf-8"))

    def test_entry_point(self):
        buf, real = io.StringIO(), sys.stdout
        sys.stdout = buf
        try:
            code = main([])
        finally:
            sys.stdout = real
        self.assertEqual(code, 2)
        self.assertIn("--sheet", buf.getvalue())


def run_tests() -> int:
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    print(f"  stepT10_correctness.py sha256 {_lf_sha256(Path(__file__))[:16]}..., "
          f"stepT6c_matcher_lock.py {T6C_SHA256[:16]}... and stepT8_generate.py "
          f"{T8_SHA256[:16]}... = their pins (line endings as LF)")
    return 0 if result.wasSuccessful() else 1


# ===========================================================================
# main
# ===========================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step T10: correctness on techqa v1.0 and the "
                                             "matcher's LOCK on non-pilot answers.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="tests with invented items")
    mode.add_argument("--sheet", action="store_true", help="the sheet, after the downloads")
    mode.add_argument("--check-return", action="store_true", help="your marks: complete?")
    mode.add_argument("--seal", action="store_true", help="seal the marks (final)")
    mode.add_argument("--compare", action="store_true", help="only after the seal")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    if args.sheet:
        return run_sheet()
    if args.check_return:
        return run_check()
    if args.seal:
        return run_seal()
    if args.compare:
        return run_compare()
    print("Nothing done. Use --test, --sheet, --check-return, --seal or --compare.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
