#!/usr/bin/env python3
"""
Phase T, step T3d - assemble T3's first batch
=============================================

    python scripts\\stepT3d_assemble_batch.py --test     # regression tests only
    python scripts\\stepT3d_assemble_batch.py --build    # assemble and check the batch

Runs on the laptop; no GPU, no network. Reads the certified outputs of T3b
(grounded items) and T3c (computed and executed items), each with its
manifest, the T3b packet (for the D11 target) and the qid registry. Writes
data\\techqa\\drafts\\t3_batch1.jsonl, which src\\techqa.py registers as the
split "t3_batch1", so data.load_records can read it.

WHAT T3d IS
===========
The last part of T3. The 490 items of the first batch go into one file:
70 per domain, with biology all grounded and every other domain 35 grounded
plus 35 computed (executed for programming), as D4 planned. The whole batch
is then checked once more, and it is loaded through the pipeline's own
loader, prompt builder, leakage guard and data_quality filter, as T1 did for
the pilot. T3d changes no item. A fix needs a new qid (D5) and belongs to T4.

THE RULES (written 2026-10-05, before this script was first run)
================================================================
A1  Inputs. Exactly the certified files: t3b_grounded.jsonl (T3b-3) and
    t3c_items.jsonl (T3c), each matching both its pinned sha256 and its own
    manifest, and the T3b packet, pinned, for the D11 target.
A2  Content. The batch is the union of the two files. Every item is copied
    byte for byte from its source line; nothing is added, dropped or edited.
A3  Order. Domains in techqa.DOMAINS order; within a domain, qid order. So a
    domain's grounded items (1nnnn) come first, then its computed (2nnnn) or
    executed (3nnnn) items.
A4  Split. The file is data\\techqa\\drafts\\t3_batch1.jsonl with a .sha256
    manifest. src\\techqa.py registers it as the split "t3_batch1"; "t1_pilot"
    is unchanged.
A5  Gate. This is T3's gate in the steps table, checked on the whole batch.
    Every item passes techqa.check_item, with templates re-instantiated (both
    routes) and snippets re-run (both hash seeds). Every grounded domain's
    median overlap-1 lies in the D11 band, and no item exceeds the cap.
A6  No gold answer in the report. From T3d on, reports print qids and counts
    only, because T5 asks people to answer before they see the gold.

THE LOCKS
=========
  L1 inputs     both item files match their pinned sha256 and their
                manifests; the packet matches its pinned sha256
  L2 items      every item passes techqa.check_item (templates re-instantiated,
                snippets re-run); every line is in the canonical form
  L3 mix        D4: 70 per domain; biology all grounded; the other six 35
                grounded + 35 computed (programming: executed); every answer
                type allowed for its kind
  L4 split      techqa.check_split over the whole batch: no duplicate qid and no
                near-duplicate question (shared answers are warnings)
  L5 D11        per grounded domain, the median overlap-1 lies in the band; no
                item exceeds the cap; each item's stored overlap is reproduced
  L6 qids       every qid is in the registry with the same question, answers,
                kind and batch; every registry row of this batch is in it
  L7 loader     data.load_records("techqa_<domain>", split="t3_batch1") returns
                the domain's items in file order, with the right dataset, split,
                answers and evidence; a seeded sample is the same twice
  L8 prompt     data.build_prompt_text and data.assert_evidence_withheld pass
                for every record, and every prompt ends with TriviaQA's
                instruction
  L9 quality    data_quality.clean_records keeps every record unchanged
  L10 reproduce assembling twice gives the same bytes

L7-L9 read the batch from its real place on disk, so the file is written
before they run. If one of them fails, the file and its manifest are put back
as they were before the run.

FILES
=====
    in   data\\techqa\\drafts\\t3b_grounded.jsonl, .sha256          (T3b-3)
         data\\techqa\\drafts\\t3c_items.jsonl, .sha256             (T3c)
         data\\techqa\\drafts\\t3b_packet.jsonl                     (T3b-1)
         data\\techqa\\qid_registry.jsonl                          (T3b, T3c)
         src\\techqa.py (the split "t3_batch1"), src\\techqa_templates.py,
         src\\techqa_sandbox.py, src\\data.py, src\\data_quality.py
    out  data\\techqa\\drafts\\t3_batch1.jsonl (+ .sha256)
         outputs\\stepT3d_batch.txt

Nothing here reads a model output, a detector score or a label.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import statistics
import sys
import tempfile
import unittest
from unittest import mock
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config                                             # noqa: E402
    from src import data                                               # noqa: E402
    from src import data_quality                                       # noqa: E402
    from src import techqa                                             # noqa: E402
    from src import techqa_sandbox as sb                               # noqa: E402
    from src import techqa_templates as tt                             # noqa: E402
except ImportError as exc:                                             # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                               # pragma: no cover
        pass

# ===========================================================================
# Constants
# ===========================================================================

BATCH = "t3-batch1"                 # the registry's name for this batch (T3b, T3c)
SPLIT = "t3_batch1"                 # the loader's name for the assembled file (A4)
REGISTRY_FORMAT = "techqa-qid/1"

# A1: the certified inputs. T3b-3 and T3c were run on Ankur's laptop and gave
# exactly these bytes (2026-10-05, 10:57 and 12:43 IST); so did Claude's sandbox.
PINS: Dict[str, str] = {
    "t3b_grounded.jsonl": "909c92fff9a1872e855782952ace17941964a314c06fc56bd0928eb86f7cd4d5",
    "t3c_items.jsonl": "e7917be20a083fc58c56e3c9f9d2220e92b75579335dde5f901fb1360be42773",
    "t3b_packet.jsonl": "5e2a86b2ab5e2b3c9793376cc3e9fafdb0c9a9d4c1a77509e6bfd766fdd06884",
}

# D4 for the first batch: items per kind in each domain (L3).
MIX: Dict[str, Dict[str, int]] = OrderedDict(
    (d, {"grounded": 70} if d == "biology"
     else {"grounded": 35, "executed": 35} if d == "programming"
     else {"grounded": 35, "computed": 35})
    for d in techqa.DOMAINS)

PROMPT_END = "Answer as briefly as possible."      # TriviaQA's instruction (data.py)
SAMPLE_N = 10                                      # L7: the seeded-sample check


@dataclass
class Paths:
    """Every file the step reads or writes; the tests use a temporary tree."""
    techqa_dir: Path = techqa.TECHQA_DIR
    out_dir: Path = config.OUT_DIR

    @property
    def drafts(self) -> Path:
        return self.techqa_dir / "drafts"

    @property
    def t3b_items(self) -> Path:
        return self.drafts / "t3b_grounded.jsonl"

    @property
    def t3c_items(self) -> Path:
        return self.drafts / "t3c_items.jsonl"

    @property
    def packet(self) -> Path:
        return self.drafts / "t3b_packet.jsonl"

    @property
    def registry(self) -> Path:
        return self.techqa_dir / "qid_registry.jsonl"

    @property
    def batch(self) -> Path:
        return self.drafts / "t3_batch1.jsonl"

    @property
    def report(self) -> Path:
        return self.out_dir / "stepT3d_batch.txt"


def manifest_of(path: Path) -> Path:
    """'x.jsonl' -> 'x.sha256', as T3b and T3c write their manifests."""
    return path.with_suffix(".sha256")


class Stop(RuntimeError):
    """The run cannot go on; the message says why and what to do."""


_lines: List[str] = []
_echo = [True]                      # the end-to-end tests turn printing off


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


def save_report(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if _echo[0]:
        print(f"\nSaved to {path}")


def sha256_bytes(data_bytes: bytes) -> str:
    return hashlib.sha256(data_bytes).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def write_atomic(path: Path, data_bytes: bytes) -> None:
    """Temporary file, then replace: an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data_bytes)
    os.replace(tmp, path)


def _sha(obj) -> str:
    """The registry's hash of a question or an answer list (as T3b and T3c)."""
    return sha256_bytes(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def read_jsonl(path: Path) -> List[dict]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise Stop(f"{Path(path).name} line {n} is not valid JSON ({exc})") from None
    return rows


def item_lines(path: Path) -> List[Tuple[dict, bytes]]:
    """(item, its exact line with the final LF) for every line of an item file.
    A2 copies these bytes; the parsed item is used only to sort and check."""
    out = []
    for n, raw in enumerate(Path(path).read_bytes().split(b"\n"), 1):
        if not raw.strip():
            continue
        try:
            out.append((json.loads(raw.decode("utf-8")), raw + b"\n"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise Stop(f"{Path(path).name} line {n} is not valid JSON ({exc})") from None
    return out


def median(values: Sequence[float]) -> Optional[float]:
    return statistics.median(values) if values else None


def kind_of(item: dict) -> str:
    return item["source"]["kind"]


# ===========================================================================
# Inputs (A1) and assembly (A2, A3)
# ===========================================================================

@dataclass
class Inputs:
    grounded: List[Tuple[dict, bytes]]
    t3c: List[Tuple[dict, bytes]]
    target: dict
    registry: Dict[str, dict]
    shas: Dict[str, str]
    fails: List[str] = field(default_factory=list)          # L1


def read_inputs(paths: Paths, pins: Dict[str, str]) -> Inputs:
    """Read and pin every input. A missing file stops the run; a changed file
    is an L1 failure, and the run goes on so the report shows the rest."""
    fails, shas = [], {}
    for path, needs_manifest in ((paths.t3b_items, True), (paths.t3c_items, True),
                                 (paths.packet, False)):
        if not path.exists():
            raise Stop(f"{path} is missing")
        shas[path.name] = digest = sha256_file(path)
        if digest != pins[path.name]:
            fails.append(f"{path.name}: sha256 {digest[:16]}..., but the certified file has "
                         f"{pins[path.name][:16]}...")
        if needs_manifest:
            m = manifest_of(path)
            if not m.exists():
                fails.append(f"{m.name} is missing")
            elif m.read_text(encoding="utf-8").split()[:1] != [digest]:
                fails.append(f"{path.name} does not match its manifest {m.name}")
    if not paths.registry.exists():
        raise Stop(f"{paths.registry} is missing")
    head = read_jsonl(paths.packet)[:1]
    if not head or head[0].get("kind") != "header" or "d11_target" not in head[0]:
        raise Stop(f"{paths.packet.name} has no header with the D11 target")
    registry = {r["qid"]: r for r in read_jsonl(paths.registry)}
    return Inputs(item_lines(paths.t3b_items), item_lines(paths.t3c_items),
                  head[0]["d11_target"], registry, shas, fails)


def assemble(grounded: Sequence[Tuple[dict, bytes]],
             t3c: Sequence[Tuple[dict, bytes]]) -> List[Tuple[dict, bytes]]:
    """A2 + A3: every input line exactly once, sorted by domain, then qid.
    Nothing is de-duplicated here: a repeated qid must reach L4 and fail."""
    rank = {d: i for i, d in enumerate(techqa.DOMAINS)}
    rows = list(grounded) + list(t3c)
    return sorted(rows, key=lambda r: (rank.get(r[0].get("domain"), len(rank)),
                                       str(r[0].get("qid"))))


def batch_bytes(rows: Sequence[Tuple[dict, bytes]]) -> bytes:
    return b"".join(line for _, line in rows)


# ===========================================================================
# The LOCKs
# ===========================================================================

def lock_items(rows: Sequence[Tuple[dict, bytes]], run_code: bool = True) -> List[str]:
    """L2. techqa.check_item on every item, and the canonical form of its line."""
    fails = []
    for it, line in rows:
        for code, msg in techqa.check_item(it, run_code=run_code):
            if not code.startswith("warn."):
                fails.append(f"{it.get('qid')}: {code} - {msg}")
        try:
            canonical = (techqa.dumps(it) + "\n").encode("utf-8")
        except ValueError as exc:
            fails.append(f"{it.get('qid')}: {exc}")
            continue
        if canonical != line:
            fails.append(f"{it.get('qid')}: the line is not in techqa's canonical form")
    return fails


def lock_mix(items: Sequence[dict], mix: Dict[str, Dict[str, int]]) -> List[str]:
    """L3. D4's kinds per domain, and the answer types each kind allows."""
    fails = []
    for d in sorted({it.get("domain") for it in items} - set(mix), key=str):
        fails.append(f"{d}: a domain outside the batch plan")
    for d, want in mix.items():
        got = dict(Counter(kind_of(it) for it in items if it["domain"] == d))
        if got != want:
            fails.append(f"{d}: kinds {got}, expected {want}")
    for it in items:
        if it["answer_type"] not in techqa.KIND_ANSWER_TYPES.get(kind_of(it), ()):
            fails.append(f"{it['qid']}: answer type {it['answer_type']!r} for kind "
                         f"{kind_of(it)!r}")
    return fails


def lock_split(items: Sequence[dict]) -> Tuple[List[str], List[str]]:
    """L4. Across the whole batch. Warnings name the pair only (A6). The balance
    per domain is L3's job, by kind; so check_split runs without per_domain."""
    fails, warns = [], []
    for where, code, msg in techqa.check_split(list(items)):
        if code == "warn.same_answer":
            warns.append(f"{where}: the same canonical answer")
        elif code.startswith("warn."):
            warns.append(f"{where}: {code}")
        else:
            fails.append(f"{where}: {code} - {msg}")
    return fails, warns


def item_overlap(item: dict) -> Optional[float]:
    """overlap-1 against the evidence step 26 sees ("Title: passage"), as T3b."""
    src = item["source"]
    return techqa.evidence_overlap(item["question"], [f"{src['title']}: {src['passage']}"])


def lock_d11(items: Sequence[dict], target: dict) -> Tuple[List[str], Dict[str, dict]]:
    """L5. The D11 band per grounded domain, the cap per item, and T3b's stored
    overlap reproduced exactly."""
    lo, hi = target["domain_median_band"]
    cap = target["item_cap"]
    fails, per = [], OrderedDict()
    for d in techqa.DOMAINS:
        ovs = []
        for it in items:
            if it["domain"] != d or kind_of(it) != "grounded":
                continue
            ov = item_overlap(it)
            if ov is None:
                fails.append(f"{it['qid']}: the question has no content word")
                continue
            ovs.append(ov)
            if ov > cap:
                fails.append(f"{it['qid']}: overlap {ov:.3f} above the cap {cap:.3f}")
            stored = (it.get("checks") or {}).get("overlap_1")
            if stored != ov:
                fails.append(f"{it['qid']}: stored overlap {stored} but {ov} recomputed")
        if not ovs:
            continue
        m = median(ovs)
        per[d] = {"n": len(ovs), "median": m, "max": max(ovs)}
        if not lo <= m <= hi:
            fails.append(f"{d}: median overlap {m:.3f} outside the band [{lo:.3f}, {hi:.3f}]")
    return fails, per


def lock_registry(items: Sequence[dict], registry: Dict[str, dict]) -> List[str]:
    """L6. D5: the registry ties each qid to one question and one answer list."""
    fails = []
    for it in items:
        q, reg = it["qid"], registry.get(it["qid"])
        if reg is None:
            fails.append(f"{q}: not in the registry")
            continue
        if reg.get("format") != REGISTRY_FORMAT or reg.get("batch") != BATCH:
            fails.append(f"{q}: registry row of format {reg.get('format')!r}, "
                         f"batch {reg.get('batch')!r}")
        if reg.get("kind") != kind_of(it):
            fails.append(f"{q}: the registry says kind {reg.get('kind')!r}")
        if reg.get("question_sha256") != _sha(it["question"]) \
                or reg.get("gold_sha256") != _sha(it["gold_answers"]):
            fails.append(f"{q}: the registry holds a different question or answers")
    batch_qids = {it["qid"] for it in items}
    for q in sorted(q for q, r in registry.items() if r.get("batch") == BATCH):
        if q not in batch_qids:
            fails.append(f"{q}: registered for {BATCH} but not in the batch")
    return fails


def expected_record(item: dict) -> dict:
    """What data._norm_techqa must make of an item (L7)."""
    src = item["source"]
    grounded = kind_of(item) == "grounded"
    return {"question": item["question"].strip(),
            "gold_answers": list(OrderedDict.fromkeys(item["gold_answers"])),
            "evidence_titles": [src["title"]] if grounded else [],
            "evidence_passages": [f"{src['title']}: {src['passage']}"] if grounded else []}


def lock_loader(items: Sequence[dict], domains: Sequence[str],
                split: str = SPLIT) -> Tuple[List[str], Dict[str, list]]:
    """L7. Every domain back through src/data.py's own loader."""
    fails, loaded = [], OrderedDict()
    for d in domains:
        name = techqa.DATASET_PREFIX + d
        try:
            recs = data.load_records(name, split=split)
        except (ValueError, FileNotFoundError) as exc:
            fails.append(f"{name}: {exc}")
            continue
        loaded[name] = recs
        want = [it for it in items if it["domain"] == d]
        if [r.qid for r in recs] != [it["qid"] for it in want]:
            fails.append(f"{name}: the loaded qids are not the file's, in file order")
            continue
        for r, it in zip(recs, want):
            got = {"question": r.question, "gold_answers": list(r.gold_answers),
                   "evidence_titles": list(r.evidence_titles),
                   "evidence_passages": list(r.evidence_passages)}
            if r.dataset != name or r.split != split:
                fails.append(f"{r.qid}: dataset {r.dataset!r}, split {r.split!r}")
            elif got != expected_record(it):
                diff = [k for k in got if got[k] != expected_record(it)[k]]
                fails.append(f"{r.qid}: the record differs from the item in {diff}")
        n = min(SAMPLE_N, max(len(want) - 1, 1))
        a = data.load_records(name, n=n, seed=config.SEED, split=split)
        b = data.load_records(name, n=n, seed=config.SEED, split=split)
        order = {it["qid"]: i for i, it in enumerate(want)}
        qa = [r.qid for r in a]
        if qa != [r.qid for r in b] or len(qa) != n \
                or [order.get(q, -1) for q in qa] != sorted(order.get(q, -1) for q in qa):
            fails.append(f"{name}: a seeded sample of {n} is not reproducible or not in "
                         f"file order")
    return fails, loaded


def lock_prompt(loaded: Dict[str, list]) -> List[str]:
    """L8. The real prompt builder and the real leakage guard."""
    fails = []
    for recs in loaded.values():
        for r in recs:
            prompt = data.build_prompt_text(r.question, r.choices)
            try:
                data.assert_evidence_withheld(prompt, r)
            except AssertionError as exc:
                fails.append(f"{r.qid}: {exc}")
            if not prompt.endswith(PROMPT_END):
                fails.append(f"{r.qid}: the prompt does not end with {PROMPT_END!r}")
    return fails


def lock_quality(loaded: Dict[str, list]) -> List[str]:
    """L9. data_quality.clean_records must keep every TechQA record unchanged."""
    fails = []
    for name, recs in loaded.items():
        before = [dataclasses.asdict(r) for r in recs]
        kept, excluded, _report = data_quality.clean_records(
            [dataclasses.replace(r, gold_answers=list(r.gold_answers)) for r in recs])
        if excluded or [dataclasses.asdict(r) for r in kept] != before:
            fails.append(f"{name}: clean_records excluded {len(excluded)} or changed records")
    return fails


# ===========================================================================
# Report (A6: never a gold answer)
# ===========================================================================

def code_lines(item: dict) -> int:
    return techqa.code_of(item).count("\n") + 1


def describe(items: Sequence[dict], d11: Dict[str, dict], target: dict) -> None:
    """Counts and lengths per domain. Question words are counted per kind,
    because an executed item's prose is one fixed line and its code is extra."""
    def med(values: List[float]) -> str:
        return f"{median(values):6.1f}" if values else "     -"

    say("")
    say("  THE BATCH (D4)")
    say("    domain        grounded  computed  executed  total  def/fact  subdomains   "
        "question words      code   aliases")
    say("                                                                             "
        "grounded computed  lines    (mean)")
    for d in list(techqa.DOMAINS) + ["all"]:
        its = [it for it in items if d == "all" or it["domain"] == d]
        if not its:
            continue
        k = Counter(kind_of(it) for it in its)
        by = {kind: [it for it in its if kind_of(it) == kind] for kind in techqa.KINDS}
        types = Counter((it["generator"].get("params") or {}).get("type")
                        for it in by["grounded"])
        words = {kind: [techqa.word_count(techqa.question_prose(it)) for it in by[kind]]
                 for kind in ("grounded", "computed")}
        aliases = sum(len(it["gold_answers"]) for it in its) / len(its)
        say(f"    {d:<12} {k['grounded']:9d} {k['computed']:9d} {k['executed']:9d} "
            f"{len(its):6d}  {types['definition']:3d}/{types['fact']:<4d} "
            f"{len({it['subdomain'] for it in its}):10d}     {med(words['grounded'])}   "
            f"{med(words['computed'])}  {med([code_lines(it) for it in by['executed']])}  "
            f"{aliases:7.2f}")
    types = Counter((kind_of(it), it["answer_type"]) for it in items)
    say("    answer types: " + ", ".join(f"{kind} {atype} {n}"
                                         for (kind, atype), n in sorted(types.items())))
    lo, hi = target["domain_median_band"]
    say("")
    say(f"  D11 - grounded question-evidence overlap (band [{lo:.3f}, {hi:.3f}], "
        f"cap {target['item_cap']:.3f})")
    say("    domain          n   median     max")
    for d, st in d11.items():
        say(f"    {d:<12} {st['n']:4d}   {st['median']:.3f}   {st['max']:.3f}")


def lock_line(key: str, name: str, fails: List[str]) -> None:
    say(f"    {key:<4}{name:<11} {'PASS' if not fails else 'FAIL'}")
    for m in fails[:15]:
        say(f"         {m}")
    if len(fails) > 15:
        say(f"         ... and {len(fails) - 15} more")


# ===========================================================================
# --build
# ===========================================================================

def run_build(paths: Paths = Paths(), pins: Optional[Dict[str, str]] = None,
              mix: Optional[Dict[str, Dict[str, int]]] = None) -> int:
    """The CLI's --build. The tests pass a temporary tree, their own pins and a
    small mix; everything else is the real code path."""
    pins = pins or PINS
    mix = mix or MIX
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T3d: assemble T3's first batch")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    try:
        if SPLIT not in techqa.SPLITS:
            raise Stop(f'src\\techqa.py has no split "{SPLIT}"; save the src\\techqa.py '
                       f"delivered with T3d")
        if techqa.split_path(SPLIT).resolve() != paths.batch.resolve():
            raise Stop(f'the split "{SPLIT}" points to {techqa.split_path(SPLIT)}, '
                       f"not to {paths.batch}")
        inp = read_inputs(paths, pins)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.report)
        return 2

    fails: Dict[str, List[str]] = OrderedDict((f"L{i}", []) for i in range(1, 11))
    fails["L1"] = inp.fails
    say(f"  T3b items : {paths.t3b_items.name}  {len(inp.grounded)} lines  sha256 "
        f"{inp.shas[paths.t3b_items.name][:16]}...")
    say(f"  T3c items : {paths.t3c_items.name}  {len(inp.t3c)} lines  sha256 "
        f"{inp.shas[paths.t3c_items.name][:16]}...")
    say(f"  packet    : {paths.packet.name}  sha256 {inp.shas[paths.packet.name][:16]}...")
    say(f"  registry  : {len(inp.registry)} qids")
    say("  re-running every template and snippet (L2) ...")

    rows = assemble(inp.grounded, inp.t3c)
    items = [it for it, _ in rows]
    out = batch_bytes(rows)
    again = read_inputs(paths, pins)                                        # L10
    if batch_bytes(assemble(again.grounded, again.t3c)) != out:
        fails["L10"].append("two assemblies differ")

    fails["L2"] = lock_items(rows, run_code=True)
    fails["L3"] = lock_mix(items, mix)
    fails["L4"], warnings = lock_split(items)
    fails["L5"], d11 = lock_d11(items, inp.target)
    fails["L6"] = lock_registry(items, inp.registry)
    describe(items, d11, inp.target)

    written = False
    pre = [k for k in ("L1", "L2", "L3", "L4", "L5", "L6", "L10") if fails[k]]
    if pre:
        for k in ("L7", "L8", "L9"):
            fails[k] = ["not run: " + ", ".join(pre) + " failed"]
    else:
        manifest = manifest_of(paths.batch)
        before = {p: (p.read_bytes() if p.exists() else None) for p in (paths.batch, manifest)}
        write_atomic(paths.batch, out)
        write_atomic(manifest, f"{sha256_bytes(out)}  data/techqa/drafts/{paths.batch.name}\n"
                     .encode("utf-8"))
        fails["L7"], loaded = lock_loader(items, list(mix))
        fails["L8"] = lock_prompt(loaded)
        fails["L9"] = lock_quality(loaded)
        say("")
        say(f'  LOADER (split "{SPLIT}", {paths.batch.name})')
        say("    " + ", ".join(f"{name[len(techqa.DATASET_PREFIX):]} {len(recs)}"
                              for name, recs in loaded.items())
            + f"  ({sum(len(r) for r in loaded.values())} records)")
        if fails["L7"] or fails["L8"] or fails["L9"]:
            for p, old in before.items():                  # put back what was there
                if old is None:
                    p.unlink(missing_ok=True)
                else:
                    write_atomic(p, old)
        else:
            written = True

    say("")
    if warnings:
        say(f"  WARNINGS ({len(warnings)}; not failures)")
        for w in warnings[:30]:
            say(f"    {w}")
        say("")
    say("=" * 78)
    say("  LOCKS")
    names = ["inputs", "items", "mix", "split", "D11", "qids", "loader", "prompt",
             "quality", "reproduce"]
    for i, name in enumerate(names, 1):
        lock_line(f"L{i}", name, fails[f"L{i}"])
    say("")
    failed = any(fails.values())
    if failed:
        say("  STATUS: FAIL - nothing was written; send this report to Claude.")
    else:
        k = Counter(kind_of(it) for it in items)
        say(f"  STATUS: PASS - the first batch is the split \"{SPLIT}\": {len(items)} items "
            f"({k['grounded']} grounded, {k['computed']} computed, {k['executed']} executed). "
            f"Ready for T4.")
        say(f"    batch  : {paths.batch}")
        say(f"    sha256 : {sha256_bytes(out)}")
    say("  (A6: this report prints no gold answer.)")
    say("=" * 78)
    save_report(paths.report)
    assert written or failed
    return 1 if failed else 0


# ===========================================================================
# --test: regression tests (no network)
# ===========================================================================

LICENSE = "CC BY-SA 4.0"
TEST_MIX = OrderedDict([("physics", {"grounded": 2, "computed": 2}),
                        ("programming", {"grounded": 2, "executed": 2})])
EXEC_QUESTION = "What does this Python code print?\n\n```python\n{code}\n```"   # as at T1


def _grounded(qid: str, domain: str, question: str, golds: List[str], title: str,
              passage: str, gtype: str) -> dict:
    it = OrderedDict([
        ("qid", qid), ("domain", domain), ("subdomain", "test"), ("question", question),
        ("gold_answers", golds), ("answer_type", "term"), ("numeric_value", None),
        ("unit", None), ("tolerance", None),
        ("source", OrderedDict([("kind", "grounded"), ("title", title),
                                ("url", "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")),
                                ("license", LICENSE), ("passage", passage),
                                ("revision", 1), ("accessed", "2026-10-01")])),
        ("generator", OrderedDict([("method", "chat-draft-from-passage"),
                                   ("template_id", None), ("seed", None),
                                   ("params", OrderedDict([("batch", BATCH),
                                                           ("type", gtype)]))])),
        ("checks", OrderedDict()), ("verified_by_human", None)])
    it["checks"] = OrderedDict([("t3b_rules", "pass"), ("overlap_1", item_overlap(it))])
    return it


def _computed(qid: str, template_id: str, seed: int) -> dict:
    t = tt.REGISTRY[template_id]
    f = tt.instantiate(template_id, seed)
    return OrderedDict([
        ("qid", qid), ("domain", t.domain), ("subdomain", t.subdomain),
        ("question", f["question"]), ("gold_answers", f["gold_answers"]),
        ("answer_type", "number"), ("numeric_value", f["numeric_value"]),
        ("unit", f["unit"]), ("tolerance", f["tolerance"]),
        ("source", OrderedDict([("kind", "computed"), ("title", f"TechQA template {template_id}"),
                                ("url", "https://en.wikipedia.org/wiki/Momentum"),
                                ("license", LICENSE), ("passage", None),
                                ("revision", 1), ("accessed", "2026-10-01")])),
        ("generator", OrderedDict([("method", "template"), ("template_id", template_id),
                                   ("seed", seed), ("params", f["params"])])),
        ("checks", OrderedDict([("t3c_rules", "pass")])), ("verified_by_human", None)])


def _executed(qid: str, code: str) -> dict:
    run = sb.execute(code)
    assert run.ok, run.detail
    return OrderedDict([
        ("qid", qid), ("domain", "programming"), ("subdomain", "test"),
        ("question", EXEC_QUESTION.format(code=code)), ("gold_answers", [run.output]),
        ("answer_type", "code_output"), ("numeric_value", None), ("unit", None),
        ("tolerance", None),
        ("source", OrderedDict([("kind", "executed"), ("title", "TechQA snippet"),
                                ("url", None), ("license", LICENSE), ("passage", None),
                                ("revision", None), ("accessed", None)])),
        ("generator", OrderedDict([("method", "python-exec"), ("template_id", None),
                                   ("seed", None),
                                   ("params", OrderedDict([("hash_seeds", list(sb.HASH_SEEDS))]))])),
        ("checks", OrderedDict([("t3c_rules", "pass")])), ("verified_by_human", None)])


def _fixture() -> Tuple[List[dict], List[dict]]:
    """A miniature first batch: T3b-like grounded items and T3c-like items."""
    grounded = [
        _grounded("phy_10001", "physics", "Which elementary particle carries the strong force "
                  "between quarks?", ["gluon", "gluons"], "Gluon",
                  "A gluon is an elementary particle that mediates the strong interaction "
                  "between quarks.", "definition"),
        _grounded("phy_10002", "physics", "Which physical quantity measures how fast work is "
                  "performed?", ["power"], "Power (physics)",
                  "In physics, power is the rate at which work is done or energy is "
                  "transferred.", "fact"),
        _grounded("prog_10001", "programming", "Which Python keyword hands a value back from a "
                  "generator each time it is resumed?", ["yield"],
                  "Generator (computer programming)",
                  "In Python, the yield keyword makes a function a generator that returns a "
                  "value to its caller each time it is resumed.", "definition"),
        _grounded("prog_10002", "programming", "Which data structure removes its most recently "
                  "added element first?", ["stack", "stacks"], "Stack (abstract data type)",
                  "A stack is a collection in which the most recently added element is the "
                  "first one removed.", "fact"),
    ]
    t3c = [_computed("phy_20001", "phy.r0028_momentum.v1", 11),
           _computed("phy_20002", "phy.r0028_momentum.v1", 12),
           _executed("prog_30001", "print(17 ** 3 % 1000)"),
           _executed("prog_30002", 'def f(s):\n    return s[::-1].upper()\n\nprint(f("abcdef"))')]
    return grounded, t3c


def _registry_rows(items: Sequence[dict]) -> List[dict]:
    return [OrderedDict([("format", REGISTRY_FORMAT), ("qid", it["qid"]), ("kind", kind_of(it)),
                         ("batch", BATCH), ("question_sha256", _sha(it["question"])),
                         ("gold_sha256", _sha(it["gold_answers"])), ("first_built", "2026-10-05")])
            for it in sorted(items, key=lambda i: i["qid"])]


def _write_items(path: Path, items: Sequence[dict]) -> str:
    digest = techqa.write_jsonl(path, items)
    manifest_of(path).write_text(f"{digest}  data/techqa/drafts/{path.name}\n", encoding="utf-8")
    return digest


class _Tree:
    """A temporary techqa tree with the miniature batch, and the split pointed at it."""

    def __init__(self, case: unittest.TestCase):
        self.tmp = tempfile.TemporaryDirectory()
        case.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paths = Paths(techqa_dir=root / "techqa", out_dir=root / "outputs")
        self.paths.drafts.mkdir(parents=True)
        self.grounded, self.t3c = _fixture()
        self.pins = {self.paths.t3b_items.name: _write_items(self.paths.t3b_items, self.grounded),
                     self.paths.t3c_items.name: _write_items(self.paths.t3c_items, self.t3c)}
        head = OrderedDict([("kind", "header"), ("format", "techqa-t3b-packet/1"),
                            ("d11_target", {"domain_median_band": [0.0, 1.0], "item_cap": 1.0})])
        self.paths.packet.write_text(json.dumps(head) + "\n", encoding="utf-8")
        self.pins[self.paths.packet.name] = sha256_file(self.paths.packet)
        self.write_registry(self.grounded + self.t3c)
        old = techqa.SPLITS.get(SPLIT)
        techqa.SPLITS[SPLIT] = str(self.paths.batch)          # an absolute path wins
        case.addCleanup(techqa.SPLITS.__setitem__, SPLIT, old)

    def write_registry(self, items: Sequence[dict]) -> None:
        self.paths.registry.write_text("".join(json.dumps(r) + "\n" for r in _registry_rows(items)),
                                       encoding="utf-8")

    def build(self, **kw) -> int:
        _echo[0] = False
        try:
            return run_build(self.paths, kw.pop("pins", self.pins), kw.pop("mix", TEST_MIX))
        finally:
            _echo[0] = True


class TestAssembly(unittest.TestCase):

    def test_order_and_bytes(self):
        tree = _Tree(self)
        inp = read_inputs(tree.paths, tree.pins)
        self.assertEqual(inp.fails, [])
        rows = assemble(inp.grounded, inp.t3c)
        self.assertEqual([it["qid"] for it, _ in rows],
                         ["phy_10001", "phy_10002", "phy_20001", "phy_20002",
                          "prog_10001", "prog_10002", "prog_30001", "prog_30002"])
        source = tree.paths.t3b_items.read_bytes() + tree.paths.t3c_items.read_bytes()
        for _, line in rows:                                   # A2: byte for byte
            self.assertIn(line, source)
        self.assertEqual(lock_items(rows), [])

    def test_inputs_pinned(self):
        tree = _Tree(self)
        pins = dict(tree.pins, **{tree.paths.t3c_items.name: "0" * 64})
        self.assertTrue(read_inputs(tree.paths, pins).fails)              # not the certified file
        manifest_of(tree.paths.t3b_items).write_text("f" * 64 + "  x\n", encoding="utf-8")
        self.assertTrue(any("manifest" in f for f in read_inputs(tree.paths, tree.pins).fails))
        tree.paths.packet.unlink()
        with self.assertRaises(Stop):
            read_inputs(tree.paths, tree.pins)

    def test_mix_split_d11_registry(self):
        tree = _Tree(self)
        items = tree.grounded + tree.t3c
        self.assertEqual(lock_mix(items, TEST_MIX), [])
        self.assertTrue(lock_mix(items[1:], TEST_MIX))                     # one grounded short
        fails, warns = lock_split(items)
        self.assertEqual(fails, [])
        twin = json.loads(json.dumps(items[0]))
        twin["qid"] = "phy_10003"
        self.assertTrue(any("near_duplicate" in f for f in lock_split(items + [twin])[0]))
        self.assertTrue(any("duplicate_qid" in f for f in lock_split(items + [items[0]])[0]))
        same = json.loads(json.dumps(items[1]))
        same["qid"], same["question"] = "phy_10009", "Which quantity is energy per unit time?"
        w = lock_split(items + [same])[1]
        self.assertTrue(w and all("power" not in x for x in w))           # A6: no gold shown
        target = {"domain_median_band": [0.0, 1.0], "item_cap": 1.0}
        self.assertEqual(lock_d11(items, target)[0], [])
        self.assertTrue(lock_d11(items, {"domain_median_band": [0.99, 1.0], "item_cap": 1.0})[0])
        self.assertTrue(lock_d11(items, {"domain_median_band": [0.0, 1.0], "item_cap": 0.1})[0])
        reg = {r["qid"]: r for r in _registry_rows(items)}
        self.assertEqual(lock_registry(items, reg), [])
        changed = json.loads(json.dumps(items[0]))
        changed["question"] = changed["question"].replace("carries", "transmits")
        self.assertTrue(lock_registry([changed] + items[1:], reg))        # D5
        self.assertTrue(lock_registry(items[1:], reg))                     # row without item

    def test_items_rules(self):
        tree = _Tree(self)
        rows = assemble(*[[(it, (techqa.dumps(it) + "\n").encode("utf-8")) for it in part]
                          for part in (tree.grounded, tree.t3c)])
        bad = json.loads(json.dumps(tree.t3c[0]))
        bad["gold_answers"] = ["99999"]                                    # not what it computes
        line = (techqa.dumps(bad) + "\n").encode("utf-8")
        self.assertTrue(lock_items(rows + [(bad, line)]))
        loose = (json.dumps(tree.grounded[0], sort_keys=True) + "\n").encode("utf-8")  # key order
        self.assertTrue(any("canonical" in f for f in lock_items([(tree.grounded[0], loose)])))


class TestBuild(unittest.TestCase):

    def test_end_to_end_pass(self):
        tree = _Tree(self)
        self.assertEqual(tree.build(), 0)
        self.assertTrue(tree.paths.batch.exists())
        digest = manifest_of(tree.paths.batch).read_text(encoding="utf-8").split()[0]
        self.assertEqual(digest, sha256_file(tree.paths.batch))
        recs = data.load_records("techqa_programming", split=SPLIT)
        self.assertEqual([r.qid for r in recs], ["prog_10001", "prog_10002", "prog_30001",
                                                 "prog_30002"])
        self.assertTrue(recs[0].evidence_passages and not recs[2].evidence_passages)
        report = tree.paths.report.read_text(encoding="utf-8")
        self.assertIn("STATUS: PASS", report)
        for it in tree.grounded + tree.t3c:                                # A6
            self.assertNotIn(f" {it['gold_answers'][0]} ", report.replace("\n", " "))
        first = tree.paths.batch.read_bytes()
        self.assertEqual(tree.build(), 0)                                  # same bytes again
        self.assertEqual(tree.paths.batch.read_bytes(), first)

    def test_failure_writes_nothing(self):
        tree = _Tree(self)
        tree.write_registry(tree.grounded + tree.t3c[:-1])                 # a qid unregistered
        self.assertEqual(tree.build(), 1)
        self.assertFalse(tree.paths.batch.exists())
        self.assertIn("L6", tree.paths.report.read_text(encoding="utf-8"))

    def test_loader_failure_restores_the_old_file(self):
        tree = _Tree(self)
        self.assertEqual(tree.build(), 0)
        good = tree.paths.batch.read_bytes()
        with mock.patch.object(sys.modules[__name__], "lock_loader",
                               return_value=(["forced failure"], {})):
            self.assertEqual(tree.build(), 1)
        self.assertEqual(tree.paths.batch.read_bytes(), good)

    def test_stops(self):
        tree = _Tree(self)
        techqa.SPLITS[SPLIT] = str(tree.paths.drafts / "elsewhere.jsonl")
        self.assertEqual(tree.build(), 2)                                  # split points elsewhere
        techqa.SPLITS[SPLIT] = str(tree.paths.batch)
        tree.paths.registry.unlink()
        self.assertEqual(tree.build(), 2)


class TestRealSplit(unittest.TestCase):

    def test_split_registered(self):
        self.assertIn(SPLIT, techqa.SPLITS)
        self.assertEqual(techqa.split_path(SPLIT), techqa.TECHQA_DIR / "drafts" / "t3_batch1.jsonl")
        self.assertEqual(techqa.SPLITS["t1_pilot"], "pilot/t1_style_pilot.jsonl")   # unchanged

    def test_mix_is_d4(self):
        self.assertEqual(list(MIX), list(techqa.DOMAINS))
        self.assertEqual({sum(m.values()) for m in MIX.values()}, {70})
        self.assertEqual(sum(m.get("grounded", 0) for m in MIX.values()), 280)
        self.assertEqual(sum(m.get("computed", 0) for m in MIX.values()), 175)
        self.assertEqual(sum(m.get("executed", 0) for m in MIX.values()), 35)


def run_tests() -> int:
    suite = unittest.TestSuite()
    for case in (TestAssembly, TestBuild, TestRealSplit):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    n, f, e = result.testsRun, len(result.failures), len(result.errors)
    print(f"\n  {n} tests, {f} failures, {e} errors")
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T3d - assemble T3's first batch")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--build", action="store_true", help="assemble and check the batch")
    args = ap.parse_args()
    return run_tests() if args.test else run_build()


if __name__ == "__main__":
    sys.exit(main())
