#!/usr/bin/env python3
"""
Step T5d - the items T5 marked invalid (claude/stepT5-preregistration.md, 11.6; D24)
=====================================================================================

    python scripts\\stepT5d_invalid_items.py --test
    python scripts\\stepT5d_invalid_items.py --collect          # after the retest seal
    python scripts\\stepT5d_invalid_items.py --check-outcomes   # checks Claude's draft
    python scripts\\stepT5d_invalid_items.py --record           # writes the record (your approval)

What T5d is for (D24). T5 marked 8 of the 350 sampled items invalid. Every one of them
gets **one outcome, fix or drop, with a reason**. A fix takes a new qid (D5) and goes
through `techqa.check_item` and T4's checks again; the fixed items join T7's new items
for T4b's verifier. Nothing in `data\\techqa\\human\\t5\\` is touched, and no sealed mark
and no T5c figure changes: T5d writes its own files, and T5c's "kept unchanged" share
(342 of 350) already stands beside them.

--collect  reads the sealed Phase 2 and retest marks through the T5 tool's own parsers,
    after the T5 tool's own state check, and writes:
      data\\techqa\\human\\t5d\\t5d_items.jsonl   every invalid item in full, with both
          passes' marks and notes. It holds question and gold text, so it goes to Claude
          and is not a report (A6).
      outputs\\stepT5d_collect.txt  qids, reason codes and counts only.
    It runs only once the retest is sealed, so that no T5 judgement can be influenced.

--check-outcomes  reads data\\techqa\\human\\t5d\\t5d_outcomes_draft.jsonl, which Claude
    drafts from the items file and Ankur reads, and checks it without writing anything:
      - exactly one outcome per invalid item, and no other qid;
      - the outcome is fix or drop, with a reason in words;
      - a fix carries a whole new item that passes `techqa.check_item`;
      - its qid is new (D5): the right prefix for its domain, the same number range as
        the original's kind, free in the batch and in the draft;
      - it keeps the original's domain, source kind and answer type, so the stratum
        counts do not move;
      - its question differs from the original's. For reasons A and W, unchanged
        accepted forms are only a warning: a missing form can also be fixed by
        narrowing the question so that the stored forms are the whole answer;
      - `verified_by_human` is null, because T7's sample verifies the new item.

--record  checks the draft again and writes the record:
      data\\techqa\\human\\t5d\\t5d_outcomes.jsonl and t5d.sha256.
    Running it is Ankur's approval of the outcomes, and the report says so. The record is
    written once; a rerun reproduces it and never replaces a different file.

A6: the reports print qids, codes and counts. The items file and the outcomes hold item
text by necessity; both are data files, not reports.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config, techqa                                                 # noqa: E402
except ImportError as exc:                                                         # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                                           # pragma: no cover
        pass

HERE = Path(__file__).resolve().parent
T5_SCRIPT = HERE / "stepT5_human_worksheet.py"
T5_CODE_DIGEST = "72fca19d5dd27a240261d4e3bb5400ce5428fd9708ac28340c958e5c988e1a7c"   # v2
WHO = "ankur"
STAGES = ("1A", "1B", "2", "R")
PREREG = "claude/stepT5-preregistration.md, section 11.6 (D24)"
ITEMS_FORMAT = "techqa-t5d-items/1"
DRAFT_FORMAT = "techqa-t5d-outcomes-draft/1"
RECORD_FORMAT = "techqa-t5d-outcomes/1"
OUTCOMES = ("fix", "drop")
REASON_MEANING = OrderedDict([
    ("W", "the official answer is wrong"),
    ("M", "more than one different answer is right"),
    ("A", "a usual form of the answer is missing from the list"),
    ("U", "the question is unclear or contains a mistake"),
    ("O", "another problem (the note explains it)")])
KIND_DECADE = {"grounded": 1, "computed": 2, "executed": 3}
DOMAIN_LABEL = {"cs": "computer science", "maths": "mathematics"}      # T5's words
QUIET = [False]
_lines: List[str] = []


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> Optional[str]:
    return sha256_bytes(Path(path).read_bytes()) if Path(path).is_file() else None


def code_digest(data: bytes) -> str:
    """sha256 of the source with line endings and trailing blanks normalised."""
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return sha256_bytes("\n".join(ln.rstrip() for ln in text.split("\n")).strip().encode("utf-8"))


def jsonl_bytes(rows: Sequence[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=False) + "\n"
                   for r in rows).encode("utf-8")


def read_jsonl(data: bytes) -> List[dict]:
    out = []
    for i, ln in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError as exc:
            raise Stop(f"line {i} of the file is not JSON: {exc}")
    return out


def write_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class Stop(RuntimeError):
    """A condition that ends the run; the message says what to do."""


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(title: str) -> None:
    del _lines[:]
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T5d: {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if not QUIET[0]:
        print(f"\nSaved to {path}")


def load_t5(path: Path = T5_SCRIPT, digest: Optional[str] = T5_CODE_DIGEST):
    """Import the T5 tool as a module - never run it - after a code check."""
    if not path.exists():
        raise Stop(f"{path.name} is missing; T5d reads the sealed sheets with its parsers")
    got = code_digest(path.read_bytes())
    if digest is not None and got != digest:
        raise Stop(f"{path.name} is not version 2 of the T5 tool (code digest {got[:16]}..., "
                   f"expected {digest[:16]}...)")
    name = "stepT5_worksheet_for_t5d"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    return module


# ===========================================================================
# Paths
# ===========================================================================

@dataclass
class Paths:
    data_dir: Path = field(default_factory=lambda: config.DATA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)

    @property
    def t5d(self) -> Path:
        return Path(self.data_dir) / "techqa" / "human" / "t5d"

    @property
    def items(self) -> Path:
        return self.t5d / "t5d_items.jsonl"

    @property
    def draft(self) -> Path:
        return self.t5d / "t5d_outcomes_draft.jsonl"

    @property
    def record(self) -> Path:
        return self.t5d / "t5d_outcomes.jsonl"

    @property
    def manifest(self) -> Path:
        return self.t5d / "t5d.sha256"

    def report(self, name: str) -> Path:
        return Path(self.out_dir) / name


# ===========================================================================
# --collect
# ===========================================================================

@dataclass
class Invalid:
    qid: str
    n: str                                  # the Phase 2 item number
    item: dict
    phase1: str
    phase2: dict                            # match, valid, reason, note
    retest: Optional[dict]                  # r, valid, reason, note
    s1: bool
    part: str
    domain: str
    kind: str


@dataclass
class Collected:
    invalid: List[Invalid]
    rows: List[dict]                        # the sample rows
    by_qid: Dict[str, dict]                 # every batch item
    files: "OrderedDict[str, str]"
    n_s1: int
    kept: int
    reserved: set = field(default_factory=set)      # every qid ever used, the retired ones too


def collect(t5, paths: Paths) -> Collected:
    """Every item either pass marked n, read through the T5 tool's own checks."""
    t5_paths = t5.Paths()
    try:
        st = t5.load_state(t5_paths, t5.PINS)
    except t5.Stop as exc:
        raise Stop(f"the T5 packet does not load: {exc}")
    if "A1" not in st.amendments:
        raise Stop("amendment A1 is not recorded in t5_seals.jsonl")
    for stage in STAGES:
        if (stage, WHO) not in st.seals:
            if stage == "R":
                raise Stop("the retest (stage R) is not sealed yet. T5d reviews the invalid "
                           "items, so it runs only after the retest is sealed (section 11.6)")
            raise Stop(f"stage {stage} is not sealed")
    try:
        inp = t5.read_inputs(t5_paths, t5.PINS)
        if inp.fails:
            raise Stop("the T5 inputs do not match their pins: " + "; ".join(inp.fails[:3]))
        phase1 = t5.phase1_answers(t5_paths, st, WHO)
        marks2 = t5.phase2_marks(t5_paths, st, WHO)
        rec = st.seals[("R", WHO)]
        res = t5.parse_retest(t5.sealed_text(t5_paths, st, "R", WHO), WHO, rec["sheet_sha256"],
                              t5.retest_numbers(st, WHO))
    except t5.Stop as exc:
        raise Stop(str(exc))
    if res.problems:
        raise Stop("the sealed retest marks do not parse: " + "; ".join(res.problems[:3]))
    if not t5_paths.retest.exists():
        raise Stop(f"{t5_paths.retest.name} is missing; run stepT5_human_worksheet.py --status")
    if t5.file_sha(t5_paths.retest) != st.releases[("R", WHO)]["files"][t5.RETEST_MAP]:
        raise Stop(f"{t5_paths.retest.name} is not the file that was released")
    rmap = json.loads(t5_paths.retest.read_text(encoding="utf-8"))
    if rmap["phase2"]["marks_sha256"] != st.seals[("2", WHO)]["sha256"]:
        raise Stop("t5_retest.json was drawn from other Phase 2 marks than the sealed ones")
    by_qid = {it["qid"]: it for it in inp.items}
    by_n = {r["n"]: r for r in st.rows}
    retest_of = {x["qid"]: x for x in rmap["items"]}
    invalid: List[Invalid] = []
    for r in st.rows:
        n = r["n"]
        m2 = marks2[n]
        rr = retest_of.get(r["qid"])
        mr = dict(res.values[rr["r"]], r=rr["r"]) if rr else None
        if m2["valid"] != "n" and not (mr and mr["valid"] == "n"):
            continue
        it = by_qid.get(r["qid"])
        if it is None:
            raise Stop(f"{r['qid']}: marked invalid but not in the batch")
        invalid.append(Invalid(
            qid=r["qid"], n=n, item=it, phase1=phase1[n],
            phase2={k: m2[k] for k in ("match", "valid", "reason", "note")},
            retest=mr, s1=bool(r["s1"]), part=r.get("part", ""),
            domain=it["domain"], kind=t5.kind_of(it)))
    if len(by_n) != len(st.rows):                                   # a sanity check on the packet
        raise Stop("the sample rows are not numbered uniquely")
    files: "OrderedDict[str, str]" = OrderedDict()
    for stage in STAGES:
        files[st.seals[(stage, WHO)]["file"]] = st.seals[(stage, WHO)]["sha256"]
    files[t5.RETEST_MAP] = t5.file_sha(t5_paths.retest)
    files["t5_sample.json"] = t5.file_sha(t5_paths.sample)
    files["t4_batch1.jsonl"] = t5.file_sha(t5_paths.batch)
    files["t4c_decisions.jsonl"] = t5.file_sha(t5_paths.decisions)
    n_s1 = sum(1 for r in st.rows if r["s1"])
    kept = n_s1 - sum(1 for v in invalid if v.s1)
    # Every qid ever used, so that a fix cannot take back a retired one (D5). T4c dropped
    # one item and replaced five, and their numbers must stay retired.
    reserved = set(by_qid)
    if t5_paths.decisions.exists():
        for row in read_jsonl(t5_paths.decisions.read_bytes()):
            for q in (row.get("qid"), (row.get("fix") or {}).get("new_qid")):
                if isinstance(q, str) and techqa.QID_RE.match(q):
                    reserved.add(q)
            for q in row.get("fix_qids") or []:
                if isinstance(q, str) and techqa.QID_RE.match(q):
                    reserved.add(q)
    # The items T5d retires are in the batch already, so they are reserved by that.
    return Collected(invalid, list(st.rows), by_qid, files, n_s1, kept, reserved)


def items_bytes(c: Collected, t5_digest: str) -> bytes:
    head = OrderedDict([
        ("kind", "header"), ("format", ITEMS_FORMAT), ("prereg", PREREG),
        ("note", "T5d: every item a T5 pass marked invalid, in full, with both passes' "
                 "marks and notes. Holds question and gold text: a data file for Claude, "
                 "not a report"),
        ("who", WHO), ("t5_tool_code_digest", t5_digest),
        ("inputs", c.files),
        ("counts", OrderedDict([("s1", c.n_s1), ("invalid", len(c.invalid)),
                                ("invalid_in_s1", sum(1 for v in c.invalid if v.s1)),
                                ("kept_unchanged_in_s1", c.kept)]))])
    rows = [head]
    for v in sorted(c.invalid, key=lambda x: x.n):
        rows.append(OrderedDict([
            ("qid", v.qid), ("n", v.n), ("s1", v.s1), ("part", v.part),
            ("domain", v.domain), ("kind", v.kind), ("answer_type", v.item["answer_type"]),
            ("phase1_answer", v.phase1), ("phase2", v.phase2), ("retest", v.retest),
            ("item", v.item)]))
    return jsonl_bytes(rows)


def run_collect(paths: Optional[Paths] = None, t5=None) -> int:
    paths = paths or Paths()
    banner("collect: the items a T5 pass marked invalid (D24)")
    report = paths.report("stepT5d_collect.txt")
    try:
        t5 = t5 or load_t5()
        t5_digest = code_digest(T5_SCRIPT.read_bytes()) if T5_SCRIPT.exists() else "n/a"
        c = collect(t5, paths)
        data = items_bytes(c, t5_digest)
        if paths.items.exists() and paths.items.read_bytes() != data:
            raise Stop(f"{paths.items.name} exists with other content: a sealed sheet or an "
                       f"input changed. Nothing was written; send this report to Claude")
        status = "unchanged" if paths.items.exists() else "written"
        if status == "written":
            write_atomic(paths.items, data)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say("  THE SEALED SHEETS (read through the T5 tool's own parsers, after its state check)")
    for name, sha in c.files.items():
        say(f"    {name:28} {sha}")
    say("")
    say(f"  S1 items {c.n_s1}; invalid {len(c.invalid)} "
        f"({sum(1 for v in c.invalid if v.s1)} in S1); kept unchanged under D24 {c.kept} "
        f"({c.kept / c.n_s1:.3f})")
    say("")
    say("  THE INVALID ITEMS (every one gets one outcome, fix or drop)")
    say(f"    {'no.':>4} {'qid':12} {'domain':17} {'kind':9} {'type':11} "
        f"{'Phase 2':>8} {'retest':>8}  note")
    for v in sorted(c.invalid, key=lambda x: x.n):
        r = v.retest
        p2 = f"{v.phase2['valid']}/{v.phase2['reason'] or '-'}"
        rt = "-" if r is None else f"{r['valid']}/{r['reason'] or '-'}"
        note = "yes" if (v.phase2["note"] or (r and r["note"])) else "none"
        say(f"    {v.n:>4} {v.qid:12} {DOMAIN_LABEL.get(v.domain, v.domain):17} {v.kind:9} "
            f"{v.item['answer_type']:11} {p2:>8} {rt:>8}  {note}")
    say("")
    say("  THE REASON CODES GIVEN")
    both = Counter()
    for v in c.invalid:
        if v.phase2["valid"] == "n":
            both[v.phase2["reason"]] += 1
    for code, meaning in REASON_MEANING.items():
        say(f"    {code}  {both[code]:2}  {meaning}")
    say("    (the Phase 2 marks; the retest repeated every one of them)"
        if all(v.retest and v.retest["valid"] == "n" for v in c.invalid if v.phase2["valid"] == "n")
        else "    (the Phase 2 marks)")
    say("")
    say("  WHERE THE ITEMS SIT (T7 makes up whatever is dropped)")
    for (dom, kind), k in sorted(Counter((v.domain, v.kind) for v in c.invalid).items()):
        say(f"    {DOMAIN_LABEL.get(dom, dom):17} {kind:9} {k}")
    say("")
    say(f"  FILE  {paths.items.name}  sha256 {file_sha(paths.items)}  ({status})")
    say("        It holds the questions, the official answers and your notes, so it goes to")
    say("        Claude. It is a data file, not a report.")
    say("")
    say("  NEXT")
    say("    1. Send this report and the items file to Claude.")
    say("    2. Claude drafts one outcome per item - fix (with the whole new item) or drop,")
    say("       with a reason - as t5d_outcomes_draft.jsonl, and you read it.")
    say("    3. --check-outcomes, then --record, which is your approval.")
    say("=" * 78)
    say("  RESULT: COLLECTED")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# The outcomes: checking a draft
# ===========================================================================

def read_items_file(paths: Paths) -> Tuple[dict, "OrderedDict[str, dict]"]:
    if not paths.items.exists():
        raise Stop(f"{paths.items.name} is missing; run --collect first")
    rows = read_jsonl(paths.items.read_bytes())
    if not rows or rows[0].get("format") != ITEMS_FORMAT:
        raise Stop(f"{paths.items.name} is not T5d's items file")
    return rows[0], OrderedDict((r["qid"], r) for r in rows[1:])


def decade_of(qid: str) -> int:
    return int(str(qid).split("_")[1][0])


def free_qids(reserved, domain: str, kind: str, used: Sequence[str],
              how_many: int = 1) -> List[str]:
    """The next free numbers for a fix: the item's own prefix and kind range.
    `reserved` holds every qid ever used, so a retired number is never taken back."""
    prefix = techqa.PREFIX[domain]
    taken = {int(q.split("_")[1]) for q in list(reserved) + list(used)
             if q.split("_")[0] == prefix}
    base = KIND_DECADE[kind] * 10_000
    out = []
    n = base + 1
    while len(out) < how_many:
        if n not in taken:
            out.append(f"{prefix}_{n:05d}")
        n += 1
    return out


def check_outcomes(paths: Paths, t5) -> Tuple[List[dict], List[str], List[str], Collected, dict]:
    """(rows, problems, warnings, the collected state, the draft's header)."""
    c = collect(t5, paths)
    head, invalid = read_items_file(paths)
    if head["inputs"] != c.files:
        raise Stop(f"{paths.items.name} was written from other sealed files than the ones "
                   f"here; run --collect again")
    if not paths.draft.exists():
        raise Stop(f"{paths.draft.name} is not there yet. Claude drafts it from "
                   f"{paths.items.name}; save it in {paths.t5d.name}\\ under that name")
    rows = read_jsonl(paths.draft.read_bytes())
    if not rows or rows[0].get("format") != DRAFT_FORMAT:
        raise Stop(f"{paths.draft.name} has no header with format {DRAFT_FORMAT}")
    dhead, body = rows[0], rows[1:]
    problems: List[str] = []
    warnings: List[str] = []
    if dhead.get("items_sha256") != file_sha(paths.items):
        problems.append(f"the draft was written from another {paths.items.name} "
                        f"(it names {str(dhead.get('items_sha256'))[:16]}..., here "
                        f"{file_sha(paths.items)[:16]}...)")
    seen: Dict[str, dict] = OrderedDict()
    for row in body:
        q = row.get("qid")
        if q not in invalid:
            problems.append(f"{q}: not one of the invalid items")
            continue
        if q in seen:
            problems.append(f"{q}: two outcomes")
            continue
        seen[q] = row
    for q in invalid:
        if q not in seen:
            problems.append(f"{q}: no outcome")
    new_qids: List[str] = []
    for q, row in seen.items():
        src = invalid[q]["item"]
        reason2 = invalid[q]["phase2"]["reason"]
        out = row.get("outcome")
        if out not in OUTCOMES:
            problems.append(f"{q}: outcome must be fix or drop")
            continue
        if not str(row.get("reason", "")).strip():
            problems.append(f"{q}: the outcome needs a reason in words")
        if out == "drop":
            if row.get("new_item") is not None:
                problems.append(f"{q}: a drop carries no new item")
            continue
        new = row.get("new_item")
        if not isinstance(new, dict):
            problems.append(f"{q}: a fix needs the whole new item in new_item")
            continue
        nq = new.get("qid")
        if not isinstance(nq, str) or not techqa.QID_RE.match(nq):
            problems.append(f"{q}: the new qid {nq!r} is not a qid")
            continue
        if nq in c.reserved:
            problems.append(f"{q}: the qid {nq} has been used before (the batch, T4c's "
                            f"decisions, or an item T5d retires); D5 needs a new one")
        if nq in new_qids:
            problems.append(f"{q}: the new qid {nq} is used twice in the draft")
        new_qids.append(nq)
        if new.get("domain") != src["domain"]:
            problems.append(f"{q}: the fix changes the domain ({src['domain']} -> "
                            f"{new.get('domain')}); the stratum must stay")
        src_kind = invalid[q]["kind"]
        new_kind = (new.get("source") or {}).get("kind")
        if new_kind != src_kind:
            problems.append(f"{q}: the fix changes the kind ({src_kind} -> {new_kind})")
        elif decade_of(nq) != KIND_DECADE[src_kind]:
            problems.append(f"{q}: the new qid {nq} is outside the {src_kind} number range "
                            f"({KIND_DECADE[src_kind]}xxxx)")
        if new.get("answer_type") != src["answer_type"]:
            problems.append(f"{q}: the fix changes the answer type ({src['answer_type']} -> "
                            f"{new.get('answer_type')})")
        if new.get("verified_by_human") is not None:
            problems.append(f"{q}: verified_by_human must be null; T7's sample verifies the fix")
        if str(new.get("question", "")).strip() == str(src["question"]).strip():
            problems.append(f"{q}: the fix has the same question as the item it replaces")
        if reason2 in ("A", "W") and \
                list(new.get("gold_answers") or []) == list(src["gold_answers"]):
            warnings.append(f"{q}: reason {reason2} is about the accepted forms, and the forms "
                            f"are unchanged - the question must be what was narrowed; check "
                            f"that this is meant")
        bad = techqa.check_item(new)
        for code, message in bad:
            if str(code).startswith("warn."):
                warnings.append(f"{q} -> {nq}: {code}: {message}")
            else:
                problems.append(f"{q} -> {nq}: check_item {code}: {message}")
    return body, problems, warnings, c, dhead


def record_bytes(body: Sequence[dict], c: Collected, dhead: dict, items_sha: str) -> bytes:
    fixes = [r for r in body if r.get("outcome") == "fix"]
    drops = [r for r in body if r.get("outcome") == "drop"]
    head = OrderedDict([
        ("kind", "header"), ("format", RECORD_FORMAT), ("prereg", PREREG),
        ("note", "T5d's outcomes under D24, approved by Ankur by running --record. The "
                 "fixed items join T7's new items for T4's checks and T4b's verifier, and "
                 "every fix has verified_by_human null until T7's sample. T7's build takes "
                 "this file as its instruction: the item each outcome names is left out of "
                 "v1.0, and a fix's new item goes in once it has passed. No sealed sheet and "
                 "no T5c figure changes"),
        ("who", WHO), ("inputs", c.files), ("items_sha256", items_sha),
        ("drafted_by", dhead.get("drafted_by", "claude")),
        ("counts", OrderedDict([("invalid", len(body)), ("fix", len(fixes)),
                                ("drop", len(drops))])),
        ("new_qids", [r["new_item"]["qid"] for r in fixes]),
        ("dropped_strata", OrderedDict(
            (r["qid"], f"{c.by_qid[r['qid']]['domain']}/"
                       f"{c.by_qid[r['qid']]['source']['kind']}") for r in drops))])
    return jsonl_bytes([head] + [OrderedDict(sorted(r.items(), key=lambda kv: (
        ("qid", "outcome", "reason", "new_item").index(kv[0])
        if kv[0] in ("qid", "outcome", "reason", "new_item") else 9))) for r in body])


def _run_check(paths: Paths, t5, write: bool) -> int:
    name = "stepT5d_record.txt" if write else "stepT5d_check.txt"
    banner("record: the outcomes of the invalid items (D24)" if write
           else "check of Claude's draft outcomes")
    report = paths.report(name)
    try:
        t5 = t5 or load_t5()
        body, problems, warnings, c, dhead = check_outcomes(paths, t5)
        items_sha = file_sha(paths.items)
        if write and problems:
            raise Stop(f"{len(problems)} problems in the draft; nothing was written. Run "
                       f"--check-outcomes, send its report to Claude, and record once it is clean")
        if write:
            data = record_bytes(body, c, dhead, items_sha)
            if paths.record.exists() and paths.record.read_bytes() != data:
                raise Stop(f"{paths.record.name} exists with other content: a different draft "
                           f"was recorded before. Nothing was written; send this to Claude")
            status = "unchanged" if paths.record.exists() else "written"
            if status == "written":
                write_atomic(paths.record, data)
                write_atomic(paths.manifest,
                             f"{sha256_bytes(data)}  {paths.record.name}\n".encode("utf-8"))
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    counts = Counter(r.get("outcome") for r in body)
    say(f"  draft : {paths.draft.name}, sha256 {file_sha(paths.draft)}")
    say(f"  items : {paths.items.name}, sha256 {items_sha}")
    say(f"  read  : {len(body)} outcomes - fix {counts['fix']}, drop {counts['drop']}")
    say("")
    say(f"    {'qid':12} {'reason code':11} {'outcome':8} {'new qid':12} what the fix changes")
    for r in body:
        q = r.get("qid")
        src = c.by_qid.get(q, {})
        code = ""
        try:
            code = read_items_file(paths)[1][q]["phase2"]["reason"]
        except (Stop, KeyError):
            pass
        new = r.get("new_item") or {}
        changed = []
        if new:
            if str(new.get("question", "")) != str(src.get("question", "")):
                changed.append("question")
            if list(new.get("gold_answers") or []) != list(src.get("gold_answers") or []):
                changed.append("accepted forms")
            if (new.get("source") or {}).get("passage") != (src.get("source") or {}).get("passage"):
                changed.append("passage")
            if new.get("numeric_value") != src.get("numeric_value") or \
                    new.get("tolerance") != src.get("tolerance"):
                changed.append("number rule")
        say(f"    {q:12} {code:11} {r.get('outcome', ''):8} {new.get('qid', '-'):12} "
            + (", ".join(changed) if changed else "-"))
    say("")
    if problems:
        say(f"  PROBLEMS: {len(problems)}")
        for p in problems[:40]:
            say(f"    {p}")
    else:
        say("  PROBLEMS: none. Every invalid item has one outcome; every fix has a new qid in")
        say("    its own stratum and passes techqa.check_item, and keeps verified_by_human null.")
    if warnings:
        say(f"  WARNINGS (they do not stop the record): {len(warnings)}")
        for w in warnings[:20]:
            say(f"    {w}")
    say("")
    if write:
        say(f"  FILE  {paths.record.name}  sha256 {file_sha(paths.record)}  ({status})")
        say(f"        {paths.manifest.name}  written beside it")
        say("  By running --record you approve these outcomes (D24). The fixed items join T7's")
        say("  new items for T4's checks and T4b's verifier; T5c's figures do not change, and")
        say("  no sealed sheet was touched.")
        say("=" * 78)
        say("  RESULT: RECORDED - send this report to Claude.")
    else:
        say("  NEXT: send this report to Claude. Once it says no problems, run --record, which")
        say("  is your approval of the outcomes.")
        say("=" * 78)
        say("  STATUS: " + ("CLEAN" if not problems else "PROBLEMS - do not record yet"))
    say("=" * 78)
    save_report(report)
    return 0 if not problems else 1


def run_check(paths: Optional[Paths] = None, t5=None) -> int:
    return _run_check(paths or Paths(), t5, write=False)


def run_record(paths: Optional[Paths] = None, t5=None) -> int:
    return _run_check(paths or Paths(), t5, write=True)


# ===========================================================================
# Tests (invented items and marks only)
# ===========================================================================

def _item(qid: str, domain: str, kind: str = "grounded", answer_type: str = "term",
          question: str = "", golds: Sequence[str] = ("Zorbium",)) -> dict:
    gold = list(golds)
    passage = (f"The invented substance {gold[0]} was described in 1931 by a working group. "
               f"It glows under pressure and is used in teaching models of matter.")
    it = OrderedDict([
        ("qid", qid), ("domain", domain), ("subdomain", "materials"),
        ("question", question or f"Which invented substance glows under pressure in {qid}?"),
        ("gold_answers", gold), ("answer_type", answer_type),
        ("numeric_value", None), ("unit", None), ("tolerance", None),
        ("source", OrderedDict([("kind", kind), ("title", f"Article {qid}"),
                                ("url", "https://en.wikipedia.org/w/index.php?oldid=1"),
                                ("license", "CC BY-SA 4.0"), ("passage", passage),
                                ("revision", 1), ("accessed", "2026-09-01")])),
        ("generator", OrderedDict([("method", "chat-draft-from-passage"), ("template_id", None),
                                   ("seed", None), ("params", {})])),
        ("checks", OrderedDict([("t3b_rules", "pass")])),
        ("verified_by_human", None)])
    return json.loads(json.dumps(it))


def _computed(qid: str, template_id: str, seed: int) -> dict:
    """A real computed item, so that `techqa.check_item` re-runs its template."""
    from src import techqa_templates as tt
    d = tt.instantiate(template_id, seed)
    t = tt.REGISTRY[template_id]
    it = OrderedDict([
        ("qid", qid), ("domain", t.domain), ("subdomain", t.subdomain),
        ("question", d["question"]), ("gold_answers", d["gold_answers"]),
        ("answer_type", "number"), ("numeric_value", d["numeric_value"]), ("unit", d["unit"]),
        ("tolerance", d["tolerance"]),
        ("source", OrderedDict([("kind", "computed"), ("title", None), ("url", None),
                                ("license", None), ("passage", None), ("revision", None),
                                ("accessed", None)])),
        ("generator", OrderedDict([("method", "template"), ("template_id", template_id),
                                   ("seed", seed), ("params", d["params"])])),
        ("checks", OrderedDict([("t3b_rules", "pass")])),
        ("verified_by_human", None)])
    return json.loads(json.dumps(it))


COMPUTED_TEMPLATE = "phy.kinetic_energy.v1"


class _Fake:
    """A stand-in T5 tool: it returns a fixed state, so the T5d logic can be
    tested without the real packet."""

    RETEST_MAP = "t5_retest.json"
    Stop = Stop

    def __init__(self, tmp: Path, items: Sequence[dict], invalid2: Dict[str, str],
                 invalid_r: Dict[str, str], notes: Optional[Dict[str, str]] = None):
        self.tmp = tmp
        self.items = [json.loads(json.dumps(it)) for it in items]
        self.invalid2 = dict(invalid2)                     # qid -> reason
        self.invalid_r = dict(invalid_r)
        self.notes = dict(notes or {})
        self.release_sha: Optional[str] = None       # the tests can break the release record
        self.PINS = {}

    # the pieces T5d calls
    def Paths(self):                                                        # noqa: N802
        return self

    @property
    def retest(self):
        p = self.tmp / "t5_retest.json"
        if not p.exists():
            write_atomic(p, json.dumps({"items": [
                {"r": f"R{i:03d}", "qid": q, "n": f"{j + 1:03d}", "stratum": "N"}
                for i, (j, q) in enumerate(
                    ((j, it["qid"]) for j, it in enumerate(self.items)
                     if it["qid"] in self.invalid_r), 1)],
                "phase2": {"marks_sha256": "s2"}, "strata": {}}).encode())
        return p

    sample = property(lambda self: self.tmp / "t5_sample.json")
    batch = property(lambda self: self.tmp / "t4_batch1.jsonl")
    decisions = property(lambda self: self.tmp / "t4c_decisions.jsonl")

    def load_state(self, paths, pins):
        rows = [{"n": f"{i:03d}", "qid": it["qid"], "s1": True, "part": "A"}
                for i, it in enumerate(self.items, 1)]
        seals = {(s, WHO): {"file": f"T5_{s}.txt", "sha256": f"sha-{s}", "sheet_sha256": f"sheet-{s}",
                            "sealed_at": "2026-11-10T00:00:00+05:30"} for s in STAGES}
        seals[("2", WHO)]["sha256"] = "s2"
        releases = {("R", WHO): {"items": len(self.invalid_r), "files": {self.RETEST_MAP: None}}}
        releases[("R", WHO)]["files"][self.RETEST_MAP] = self.release_sha or file_sha(self.retest)
        return type("St", (), {"rows": rows, "seals": seals, "releases": releases,
                               "amendments": {"A1": {"sha256": "a1"}}, "index": {},
                               "sample": {}})()

    def read_inputs(self, paths, pins):
        for p, text in ((self.sample, "{}"), (self.batch, ""), (self.decisions, "")):
            if not p.exists():
                write_atomic(p, text.encode())
        return type("Inp", (), {"items": self.items, "keeps": [], "fixes": [], "fails": []})()

    def phase1_answers(self, paths, st, who):
        return {r["n"]: "an invented answer" for r in st.rows}

    def phase2_marks(self, paths, st, who):
        out = {}
        for r in st.rows:
            bad = self.invalid2.get(r["qid"])
            out[r["n"]] = {"match": "w" if bad else "c", "valid": "n" if bad else "y",
                           "reason": bad or "", "note": self.notes.get(r["qid"], "")}
        return out

    def retest_numbers(self, st, who):
        return [f"R{i:03d}" for i in range(1, len(self.invalid_r) + 1)]

    def sealed_text(self, paths, st, stage, who):
        return b""

    def parse_retest(self, data, who, sheet_sha, numbers):
        rmap = json.loads(self.retest.read_text())
        vals = OrderedDict()
        for x in rmap["items"]:
            bad = self.invalid_r.get(x["qid"])
            vals[x["r"]] = {"valid": "n" if bad else "y", "reason": bad or "",
                            "note": self.notes.get(x["qid"], "")}
        return type("P", (), {"values": vals, "problems": []})()

    def file_sha(self, path):
        return file_sha(path)

    def kind_of(self, item):
        return item["source"]["kind"]


class _Tree:
    def __init__(self, case: unittest.TestCase, invalid2=None, invalid_r=None, notes=None,
                 items=None):
        self.tmp = tempfile.TemporaryDirectory()
        case.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paths = Paths(data_dir=root / "data", out_dir=root / "outputs")
        self.items = items or (
            [_item("bio_10022", "biology", golds=["Quuxome"]),
             _item("eng_10008", "engineering", golds=["Frobnium"]),
             _item("phy_10003", "physics", golds=["Zorbium"]),
             _computed("phy_20004", COMPUTED_TEMPLATE, 11)])
        self.t5 = _Fake(root, self.items,
                        invalid2 if invalid2 is not None else {"bio_10022": "M", "eng_10008": "A"},
                        invalid_r if invalid_r is not None else {"bio_10022": "M"},
                        notes or {"bio_10022": "two gases fit", "eng_10008": "plural missing"})
        self.case = case

    def run(self, fn, **kw):
        QUIET[0] = True
        try:
            return fn(paths=self.paths, t5=self.t5, **kw)
        finally:
            QUIET[0] = False

    def report(self, name: str) -> str:
        return self.paths.report(name).read_text(encoding="utf-8")

    def invalid(self) -> "OrderedDict[str, dict]":
        return read_items_file(self.paths)[1]

    def draft(self, rows: Sequence[dict], items_sha: Optional[str] = None) -> None:
        head = OrderedDict([("kind", "header"), ("format", DRAFT_FORMAT),
                            ("drafted_by", "claude"),
                            ("items_sha256", items_sha or file_sha(self.paths.items))])
        write_atomic(self.paths.draft, jsonl_bytes([head] + list(rows)))

    def fix_for(self, qid: str, **over) -> dict:
        src = self.invalid()[qid]["item"]
        kind = src["source"]["kind"]
        nq = free_qids({it["qid"]: it for it in self.items}, src["domain"], kind, [])[0]
        if kind == "computed":                       # a fix is another draw of the template
            new = _computed(nq, src["generator"]["template_id"], src["generator"]["seed"] + 1)
        else:
            new = json.loads(json.dumps(src))
            new["qid"] = nq
            new["question"] = src["question"].replace("Which", "Which single")
            new["gold_answers"] = list(src["gold_answers"]) + [src["gold_answers"][0] + "s"]
        new.update(over)
        return OrderedDict([("qid", qid), ("outcome", "fix"),
                            ("reason", "the question is tightened and a form is added"),
                            ("new_item", new)])


class TestCollect(unittest.TestCase):

    def test_collect_finds_both_passes(self):
        tree = _Tree(self, invalid2={"bio_10022": "M"}, invalid_r={"eng_10008": "U"})
        self.assertEqual(tree.run(run_collect), 0, tree.report("stepT5d_collect.txt"))
        inv = tree.invalid()
        self.assertEqual(sorted(inv), ["bio_10022", "eng_10008"])     # n in either pass
        self.assertEqual(inv["bio_10022"]["phase2"]["reason"], "M")
        self.assertEqual(inv["eng_10008"]["phase2"]["valid"], "y")
        self.assertEqual(inv["eng_10008"]["retest"]["reason"], "U")
        head = read_items_file(tree.paths)[0]
        self.assertEqual(head["counts"], {"s1": 4, "invalid": 2, "invalid_in_s1": 2,
                                          "kept_unchanged_in_s1": 2})
        # the notes are what Claude drafts from, so they must be in the file
        self.assertEqual(inv["bio_10022"]["phase2"]["note"], "two gases fit")
        self.assertEqual(inv["eng_10008"]["retest"]["note"], "plural missing")
        self.assertEqual(inv["bio_10022"]["phase1_answer"], "an invented answer")
        self.assertEqual(inv["eng_10008"]["item"]["qid"], "eng_10008")
        rep = tree.report("stepT5d_collect.txt")
        for secret in ("Quuxome", "Frobnium", "Zorbium", "glows under pressure", "two gases fit"):
            self.assertNotIn(secret, rep)
        for q in inv:
            self.assertIn(q, rep)
        # a rerun reproduces the file; a changed mark stops it
        data = tree.paths.items.read_bytes()
        self.assertEqual(tree.run(run_collect), 0)
        self.assertEqual(tree.paths.items.read_bytes(), data)
        self.assertIn("(unchanged)", tree.report("stepT5d_collect.txt"))
        tree.t5.invalid2 = {"bio_10022": "W"}
        self.assertEqual(tree.run(run_collect), 2)
        self.assertIn("exists with other content", tree.report("stepT5d_collect.txt"))
        self.assertEqual(tree.paths.items.read_bytes(), data)

    def test_a_fix_cannot_take_back_a_retired_qid(self):
        """The qid of an item T5d retires, and every qid in T4c's decisions, stay used."""
        tree = _Tree(self)
        write_atomic(tree.t5.decisions, jsonl_bytes([
            {"kind": "header", "fix_qids": ["bio_10002"]},
            {"qid": "bio_10001", "outcome": "drop"},
            {"qid": "eng_10001", "outcome": "fix", "fix": {"new_qid": "eng_10002"}}]))
        self.assertEqual(tree.run(run_collect), 0, tree.report("stepT5d_collect.txt"))
        c = collect(tree.t5, tree.paths)
        for q in ("bio_10001", "bio_10002", "eng_10001", "eng_10002", "bio_10022", "eng_10008"):
            self.assertIn(q, c.reserved, q)
        self.assertEqual(free_qids(c.reserved, "biology", "grounded", []), ["bio_10003"])
        for taken in ("bio_10001", "bio_10002", "bio_10022"):
            bad = tree.fix_for("bio_10022")
            bad["new_item"]["qid"] = taken
            tree.draft([bad, OrderedDict([("qid", "eng_10008"), ("outcome", "drop"),
                                          ("reason", "x")])])
            self.assertEqual(tree.run(run_check), 1, taken)
            self.assertIn("has been used before", tree.report("stepT5d_check.txt"))

    def test_a_check_item_warning_does_not_stop_the_record(self):
        tree = _Tree(self)
        self.assertEqual(tree.run(run_collect), 0)
        fix = tree.fix_for("bio_10022")
        with mock.patch.object(techqa, "check_item",
                               lambda it, run_code=True: [("warn.style", "a style note")]):
            tree.draft([fix, OrderedDict([("qid", "eng_10008"), ("outcome", "drop"),
                                          ("reason", "x")])])
            self.assertEqual(tree.run(run_check), 0)
            self.assertIn("WARNINGS", tree.report("stepT5d_check.txt"))
            self.assertIn("warn.style", tree.report("stepT5d_check.txt"))
            self.assertEqual(tree.run(run_record), 0)
        self.assertTrue(tree.paths.record.exists())

    def test_the_state_checks_stop_the_run(self):
        """A1, the input pins, the released retest map, and an items file written from
        other sealed sheets."""
        tree = _Tree(self)
        self.assertEqual(tree.run(run_collect), 0)
        state = tree.t5.load_state(None, None)
        no_a1 = type("St", (), {k: getattr(state, k) for k in
                                ("rows", "seals", "releases", "index", "sample")})()
        no_a1.amendments = {}
        with mock.patch.object(tree.t5, "load_state", lambda p, q: no_a1):
            self.assertEqual(tree.run(run_check), 2)
        self.assertIn("A1 is not recorded", tree.report("stepT5d_check.txt"))
        bad_inp = type("Inp", (), {"items": tree.items, "keeps": [], "fixes": [],
                                   "fails": ["t4_batch1.jsonl: sha256 beef..."]})()
        with mock.patch.object(tree.t5, "read_inputs", lambda p, q: bad_inp):
            self.assertEqual(tree.run(run_check), 2)
        self.assertIn("do not match their pins", tree.report("stepT5d_check.txt"))
        tree.draft([tree.fix_for("bio_10022"),
                    OrderedDict([("qid", "eng_10008"), ("outcome", "drop"), ("reason", "x")])])
        self.assertEqual(tree.run(run_check), 0, tree.report("stepT5d_check.txt"))
        tree.t5.release_sha = "0" * 64
        self.assertEqual(tree.run(run_check), 2)
        self.assertIn("not the file that was released", tree.report("stepT5d_check.txt"))
        tree.t5.release_sha = None
        # the items file was written from other sealed sheets
        rows = read_jsonl(tree.paths.items.read_bytes())
        rows[0]["inputs"] = dict(rows[0]["inputs"], **{"t5_sample.json": "0" * 64})
        write_atomic(tree.paths.items, jsonl_bytes(rows))
        self.assertEqual(tree.run(run_check), 2)
        self.assertIn("other sealed files", tree.report("stepT5d_check.txt"))

    def test_refuses_before_the_retest_seal(self):
        tree = _Tree(self)
        state = tree.t5.load_state(None, None)
        del state.seals[("R", WHO)]
        with mock.patch.object(tree.t5, "load_state", lambda p, q: state):
            self.assertEqual(tree.run(run_collect), 2)
        self.assertIn("not sealed yet", tree.report("stepT5d_collect.txt"))
        self.assertFalse(tree.paths.items.exists())

    def test_free_qids_and_decades(self):
        qids = {it["qid"] for it in _Tree(self).items}
        self.assertEqual(free_qids(qids, "biology", "grounded", []), ["bio_10001"])
        self.assertEqual(free_qids(qids, "biology", "grounded", ["bio_10001"]), ["bio_10002"])
        self.assertEqual(free_qids(qids, "chemistry", "computed", [], 2),
                         ["chem_20001", "chem_20002"])
        self.assertEqual(free_qids(qids, "physics", "computed", []), ["phy_20001"])
        self.assertEqual(decade_of("prog_30007"), 3)
        batch = config.DATA_DIR / "techqa" / "drafts" / "t4_batch1.jsonl"
        dec = config.DATA_DIR / "techqa" / "checks" / "t4c_decisions.jsonl"
        if not (batch.exists() and dec.exists()):
            self.skipTest("the real batch is not here")
        reserved = {it["qid"] for it in read_jsonl(batch.read_bytes())}
        rows = read_jsonl(dec.read_bytes())
        for row in rows:
            for q in (row.get("qid"), (row.get("fix") or {}).get("new_qid")):
                if isinstance(q, str) and techqa.QID_RE.match(q):
                    reserved.add(q)
        # bio_10023 was dropped at T4c and bio_10062 replaced: both numbers stay retired
        self.assertIn("bio_10023", reserved)
        self.assertIn("bio_10062", reserved)
        self.assertEqual(free_qids(reserved, "biology", "grounded", []), ["bio_10072"])
        self.assertEqual(free_qids(reserved, "physics", "grounded", []), ["phy_10037"])


class TestOutcomes(unittest.TestCase):

    def setUp(self):
        self.tree = _Tree(self)
        self.assertEqual(self.tree.run(run_collect), 0)

    def test_a_clean_draft_checks_and_records(self):
        tree = self.tree
        rows = [tree.fix_for("bio_10022"),
                OrderedDict([("qid", "eng_10008"), ("outcome", "drop"),
                             ("reason", "the question cannot be made unambiguous")])]
        tree.draft(rows)
        self.assertEqual(tree.run(run_check), 0, tree.report("stepT5d_check.txt"))
        self.assertIn("PROBLEMS: none", tree.report("stepT5d_check.txt"))
        self.assertEqual(tree.run(run_record), 0, tree.report("stepT5d_record.txt"))
        rec = read_jsonl(tree.paths.record.read_bytes())
        self.assertEqual(rec[0]["format"], RECORD_FORMAT)
        self.assertEqual(rec[0]["counts"], {"invalid": 2, "fix": 1, "drop": 1})
        self.assertEqual(rec[0]["new_qids"], ["bio_10001"])
        self.assertEqual(tree.paths.manifest.read_text().split()[0], file_sha(tree.paths.record))
        self.assertEqual(tree.run(run_record), 0)                   # again: unchanged
        self.assertIn("(unchanged)", tree.report("stepT5d_record.txt"))
        rep = tree.report("stepT5d_record.txt")
        self.assertIn("question, accepted forms", rep)
        self.assertIn("By running --record you approve", rep)

    def test_every_rule_is_checked(self):
        tree = self.tree
        good = tree.fix_for("bio_10022")
        drop = OrderedDict([("qid", "eng_10008"), ("outcome", "drop"), ("reason", "cannot fix")])

        def problems(rows, items_sha=None) -> List[str]:
            tree.draft(rows, items_sha)
            rc = tree.run(run_check)
            rep = tree.report("stepT5d_check.txt")
            self.assertIn(rc, (0, 1))
            return [ln.strip() for ln in rep.split("\n") if ln.startswith("    ") and
                    ("PROBLEMS" not in ln)] if "PROBLEMS: " in rep and "none" not in rep else []

        def says(rows, fragment, items_sha=None):
            tree.draft(rows, items_sha)
            self.assertEqual(tree.run(run_check), 1, fragment)
            self.assertIn(fragment, tree.report("stepT5d_check.txt"))
            self.assertFalse(tree.paths.record.exists())
        says([good], "eng_10008: no outcome")
        says([good, drop, dict(good)], "bio_10022: two outcomes")
        says([good, drop, OrderedDict([("qid", "phy_10003"), ("outcome", "drop"),
                                       ("reason", "x")])], "not one of the invalid items")
        says([good, OrderedDict([("qid", "eng_10008"), ("outcome", "keep"), ("reason", "x")])],
             "outcome must be fix or drop")
        says([good, OrderedDict([("qid", "eng_10008"), ("outcome", "drop"), ("reason", "  ")])],
             "needs a reason in words")
        says([good, OrderedDict([("qid", "eng_10008"), ("outcome", "drop"), ("reason", "x"),
                                 ("new_item", {"qid": "eng_10036"})])], "a drop carries no new item")
        # a fix that keeps the old qid, or takes one already in the batch
        bad = tree.fix_for("bio_10022")
        bad["new_item"]["qid"] = "bio_10022"
        says([bad, drop], "has been used before")
        bad = tree.fix_for("bio_10022")
        bad["new_item"]["qid"] = "bio_20001"
        says([bad, drop], "outside the grounded number range")
        bad = tree.fix_for("bio_10022")
        bad["new_item"]["qid"] = "not-a-qid"
        says([bad, drop], "is not a qid")
        # a fix that moves the stratum, the type or the kind
        bad = tree.fix_for("bio_10022", domain="physics")
        says([bad, drop], "changes the domain")
        bad = tree.fix_for("bio_10022", answer_type="number")
        says([bad, drop], "changes the answer type")
        bad = tree.fix_for("bio_10022")
        bad["new_item"]["source"] = dict(bad["new_item"]["source"], kind="computed")
        says([bad, drop], "changes the kind")
        # an unchanged question
        bad = tree.fix_for("bio_10022")
        bad["new_item"]["question"] = tree.invalid()["bio_10022"]["item"]["question"]
        says([bad, drop], "same question as the item it replaces")
        # reason A with unchanged forms is a warning, not a problem: narrowing the
        # question is the other way to repair a missing form
        tree.t5.invalid2 = {"bio_10022": "A", "eng_10008": "A"}
        tree.paths.items.unlink()
        self.assertEqual(tree.run(run_collect), 0)
        keep = tree.fix_for("bio_10022")
        keep["new_item"]["gold_answers"] = list(
            tree.invalid()["bio_10022"]["item"]["gold_answers"])
        tree.draft([keep, drop])
        self.assertEqual(tree.run(run_check), 0)
        rep = tree.report("stepT5d_check.txt")
        self.assertIn("WARNINGS", rep)
        self.assertIn("the forms are unchanged", rep)
        self.assertFalse(tree.paths.record.exists())
        # verified_by_human, and check_item itself
        bad = tree.fix_for("bio_10022", verified_by_human={"who": "ankur"})
        says([bad, drop], "verified_by_human must be null")
        bad = tree.fix_for("bio_10022", gold_answers=["Blorptium"])     # not in the passage
        tree.draft([bad, drop])
        rc = tree.run(run_check)
        self.assertEqual(rc, 1)
        self.assertIn("check_item", tree.report("stepT5d_check.txt"))
        # a draft written from another items file
        says([tree.fix_for("bio_10022"), drop], "was written from another", items_sha="0" * 64)
        del problems

    def test_record_refuses_a_second_draft(self):
        tree = self.tree
        first = [tree.fix_for("bio_10022"),
                 OrderedDict([("qid", "eng_10008"), ("outcome", "drop"), ("reason", "cannot fix")])]
        tree.draft(first)
        self.assertEqual(tree.run(run_record), 0)
        data = tree.paths.record.read_bytes()
        second = [tree.fix_for("bio_10022"),
                  OrderedDict([("qid", "eng_10008"), ("outcome", "drop"), ("reason", "another "
                                                                                    "reason")])]
        tree.draft(second)
        self.assertEqual(tree.run(run_record), 2)
        self.assertIn("exists with other content", tree.report("stepT5d_record.txt"))
        self.assertEqual(tree.paths.record.read_bytes(), data)

    def test_record_refuses_a_draft_with_problems(self):
        tree = self.tree
        tree.draft([tree.fix_for("bio_10022")])                   # eng_10008 has no outcome
        self.assertEqual(tree.run(run_record), 2)
        self.assertIn("problems in the draft", tree.report("stepT5d_record.txt"))
        self.assertFalse(tree.paths.record.exists())

    def test_a_number_item_can_be_fixed(self):
        """A computed item is fixed by another draw of its template: the question,
        the forms and the number all change, and check_item re-runs the template."""
        tree = _Tree(self, invalid2={"phy_20004": "M"}, invalid_r={})
        self.assertEqual(tree.run(run_collect), 0)
        fix = tree.fix_for("phy_20004")
        new, src = fix["new_item"], tree.invalid()["phy_20004"]["item"]
        self.assertEqual(new["qid"], "phy_20001")
        self.assertEqual(new["generator"]["seed"], src["generator"]["seed"] + 1)
        self.assertNotEqual(new["question"], src["question"])
        self.assertNotEqual(new["numeric_value"], src["numeric_value"])
        tree.draft([fix])
        self.assertEqual(tree.run(run_check), 0, tree.report("stepT5d_check.txt"))
        self.assertEqual(tree.run(run_record), 0)
        self.assertEqual(read_jsonl(tree.paths.record.read_bytes())[0]["new_qids"], ["phy_20001"])
        self.assertIn("number rule", tree.report("stepT5d_record.txt"))


class TestOnThisMachine(unittest.TestCase):

    def test_the_t5_tool_is_version_2(self):
        if not T5_SCRIPT.exists():
            self.skipTest("the T5 tool is not here")
        self.assertEqual(code_digest(T5_SCRIPT.read_bytes()), T5_CODE_DIGEST)


def run_tests() -> int:
    QUIET[0] = True
    stream = io.StringIO()
    suite = unittest.TestSuite()
    for case in (TestCollect, TestOutcomes, TestOnThisMachine):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    QUIET[0] = False
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Step T5d: the items T5 marked invalid (D24).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--collect", action="store_true", help="after the retest seal: the items")
    mode.add_argument("--check-outcomes", action="store_true", help="check Claude's draft")
    mode.add_argument("--record", action="store_true", help="write the record (your approval)")
    args = ap.parse_args()
    if args.test:
        return run_tests()
    if args.collect:
        return run_collect()
    if args.check_outcomes:
        return run_check()
    return run_record()


if __name__ == "__main__":
    sys.exit(main())