#!/usr/bin/env python3
r"""
Phase T, step T4d2 - the second batch after T4
==============================================

    python scripts\stepT4d2_assemble_batch.py --register   # name the split in src\techqa.py
    python scripts\stepT4d2_assemble_batch.py --test       # regression tests only
    python scripts\stepT4d2_assemble_batch.py --build      # assemble and check the batch

Runs on the laptop; no GPU, no network. T4's second round is over: T4a2 flagged
one item, T4b2's verifier did not agree on 38, Claude's audit added one, and T4c2
decided all 40 (14 kept, 24 fixed, 2 dropped); the 24 fixed items then agreed
with the verifier, 24 of 24. T4d2 writes the batch that results,
`data\techqa\drafts\t4_batch2.jsonl`, registered as the split "t4_batch2". **T5's
second round draws its 325 items from this file**, and v1.0 is this file plus
what is left of t4_batch1. It changes no item.

THE RULES (written 2026-11-15, before this script was first run)
================================================================
B1  Inputs. The certified files, each pinned: T7e's batch, T4c2's fixed items
    and decisions, T4a2's flags, T4b2's disagreements, T5d's record, T4d's batch,
    the T3b packet (the D11 target) and the registry as T4c2 left it. T4c2's
    verifier run must match its own manifest, be made from the fixed items'
    requests with the pinned model, and agree on every fixed item.
B2  Content. t7_batch1 without the 26 qids T4c2 retired, plus T4c2's 24 fixed
    items, plus the 8 items T5d fixed (they went through T4a2 and T4b2 with this
    round, as `t5d_outcomes.jsonl` instructed). 2,017 items. Every line from a
    file is copied byte for byte; T5d's items, which live inside its record, are
    written in the canonical form (`techqa.dumps`).
B3  Order. T3d's: domains in techqa.DOMAINS order; within a domain, qid order.
B4  Mix. T7e's mix (section 3 of claude/stepT7-composition.md), minus T4c2's
    drops, plus T5d's fixes by domain. No refill.
B5  The gate. Every flag, disagreement and audit item has a decision; a keep is
    in the batch unchanged; a fix is replaced by its new item; a drop is gone.
B6  T5d in the registry. Its 8 fixes get rows of batch "t5d-fix1" and their 8
    originals get retirement marks (retired_by "T5d"), which T5d itself did not
    write. Without those rows and marks the registry is byte for byte what T4c2
    left. The originals stay in t4_batch1's file, which is sealed; v1.0 leaves
    them out.
B7  v1.0's size. t4_batch1 without T5d's 8 originals (481) and this batch
    (2,017) share no qid and make 2,498 items.
B8  Every LOCK of T3d runs on the new batch (its functions are imported, the
    file's code digest pinned), as at T4d and T7e.
A6: the report prints qids and counts, never a question or an answer.

THE LOCKS
=========
  L1 inputs   L2 gate   L3 items   L4 mix   L5 split (and B7)   L6 D11
  L7 qids     L8 loader L9 prompt  L10 quality   L11 reproduce
L8-L10 read the batch from disk, so the file is written first; if one of them
fails, the file is removed again. The registry is written last.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from src import config                                            # noqa: E402
    from src import techqa                                           # noqa: E402
except ImportError as exc:                                           # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

t3d = importlib.import_module("stepT3d_assemble_batch")

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                             # pragma: no cover
        pass

# ---------------------------------------------------------------------------
# Pins and constants
# ---------------------------------------------------------------------------

T3D_CODE_SHA256 = "2427d1fdb000500a16536952a06ec159a4fd954c6c0b372bdbb81f907de73a5f"
SPLIT = "t4_batch2"
BATCHES = ("t7-batch1", "t4c2-fix1", "t5d-fix1")       # the registry's names
T5D_BATCH, T5D_DATE = "t5d-fix1", "2026-11-12"          # T5d was recorded on 2026-11-12
REGISTRY_FORMAT = "techqa-qid/1"
RETIRE_KEYS = ("retired_on", "retired_by", "retired_as", "replaced_by")
MODEL = "google/gemma-4-31B-it"
REVISION = "842da3794eaa0b77d5f08bae87a17459d91ff475"

PINS: Dict[str, str] = {
    "t7_batch1.jsonl": "2d99d1d365c5a13758f7d0fd00a1e9330a396e38cea9e006512fc3bbb18f37c5",
    "t4c2_fixed.jsonl": "f20ed70a5221e8cdd3725e83ac97bddcc5b2e21f586a58c85252b68d04325fdc",
    "t4c2_decisions.jsonl": "2507face98420a755cdafb3ac0bd3b53f68b87d9f1af1451044632ae44e84b02",
    "t4a2_flags.jsonl": "d73c3f654d0230ed1a302993f967b2c54ac1cbe02c5f234c1beed5a39ee63126",
    "t4b2_disagreements.jsonl":
        "db00b3cb380a85b7b8255711d9c64f4a23ac37036c956592b34e1543291e5ab4",
    "t5d_outcomes.jsonl": "df23ae092bcdeefe6d42f11415b20aa03e6830338ac42162830138d37a549894",
    "t4_batch1.jsonl": "f2269ba9b1596ca0b4695deb2056652fde34fc37f145805c2d1a2395e0f9aad1",
    "t3b_packet.jsonl": "5e2a86b2ab5e2b3c9793376cc3e9fafdb0c9a9d4c1a77509e6bfd766fdd06884",
    "qid_registry.jsonl": "d12bfb4a69173c54c8c71aba3a890509b271d759837d4c8146b8fbdf82fb60b5",
    "t4c2_requests": "5dffbb5fb71dfab0f47d30b94fd626679068b02d106ab3d0fa4edfa16cc7e0b0",
}
BATCH_SHA256 = "f4bd33a623bc8bc40a963767d21923ef3d6154e72f54227276c9da7f41bf0adf"

# T7e's mix (section 3): what t7_batch1 holds.
T7_MIX: Dict[str, Dict[str, int]] = OrderedDict(
    (d, {"grounded": 283} if d == "biology"
     else {"grounded": 74, "executed": 214} if d == "programming"
     else {"grounded": 144, "computed": 144})
    for d in techqa.DOMAINS)
N_T7, N_BATCH, N_V1, N_KEPT_T4 = 2011, 2017, 2498, 481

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


class Stop(RuntimeError):
    """A refusal: nothing was written."""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_digest(path: Path) -> str:
    return sha(path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n"))


def canon_bytes(rows: Sequence[dict]) -> bytes:
    """The registry's and the decisions' form (as T4c): sorted keys, one line each."""
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                   for r in rows).encode("utf-8")


def kind_of(item: dict) -> str:
    return item["source"]["kind"]


@dataclass(frozen=True)
class Paths:
    techqa_dir: Path = techqa.TECHQA_DIR
    out_dir: Path = config.OUT_DIR

    def drafts(self, name: str) -> Path:
        return self.techqa_dir / "drafts" / name

    def checks(self, name: str) -> Path:
        return self.techqa_dir / "checks" / name

    @property
    def t5d(self) -> Path:
        return self.techqa_dir / "human" / "t5d" / "t5d_outcomes.jsonl"

    @property
    def registry(self) -> Path:
        return self.techqa_dir / "qid_registry.jsonl"

    @property
    def batch(self) -> Path:
        return self.drafts(f"{SPLIT}.jsonl")

    @property
    def report(self) -> Path:
        return self.out_dir / "stepT4d2_batch.txt"


# ---------------------------------------------------------------------------
# --register: the split's two lines in src\techqa.py
# ---------------------------------------------------------------------------

REG_AFTER = ('    "t7_batch1": "drafts/t7_batch1.jsonl",',
             '    "t7_batch1": "scripts/stepT7e_assemble_batch.py --build",')
REG_NEW = ('    "t4_batch2": "drafts/t4_batch2.jsonl",          # [T4d2] added 2026-11-15',
           '    "t4_batch2": "scripts/stepT4d2_assemble_batch.py --build",')


def register_text(src: str) -> Tuple[str, str]:
    """(new text, status): one line after each of t7_batch1's two lines; the
    file's own line ends are kept; registering twice changes nothing."""
    nl = "\r\n" if "\r\n" in src else "\n"
    lines = src.replace("\r\n", "\n").split("\n")
    if all(new in lines for new in REG_NEW):
        return src, "already registered"
    if any('"t4_batch2"' in ln for ln in lines):
        raise Stop('src\\techqa.py names "t4_batch2" in another way; send the file to Claude')
    for after, new in zip(REG_AFTER, REG_NEW):
        at = [i for i, ln in enumerate(lines) if ln.startswith(after)]
        if len(at) != 1:
            raise Stop(f"src\\techqa.py: the line {after.strip()} was not found once")
        lines.insert(at[0] + 1, new)
    return nl.join(lines), "registered"


def run_register(target: Optional[Path] = None) -> int:
    target = target or REPO_ROOT / "src" / "techqa.py"
    try:
        src = target.read_bytes().decode("utf-8")
        new, status = register_text(src)
        if status == "registered":
            backup = target.with_name(target.name + ".before_t4d2")
            if not backup.exists():
                backup.write_bytes(src.encode("utf-8"))
            t3d.write_atomic(target, new.encode("utf-8"))
        print(f'  {status}: src\\techqa.py names the split "{SPLIT}"')
        return 0
    except Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2


def check_split_registered() -> Optional[str]:
    if techqa.SPLITS.get(SPLIT) == f"drafts/{SPLIT}.jsonl":
        return None
    return (f'src\\techqa.py does not name the split "{SPLIT}"; run\n'
            f"      python scripts\\stepT4d2_assemble_batch.py --register")


# ---------------------------------------------------------------------------
# Inputs (B1)
# ---------------------------------------------------------------------------

@dataclass
class Inputs:
    t7: List[Tuple[dict, bytes]]
    fixed: List[Tuple[dict, bytes]]
    t5d: List[Tuple[str, dict, bytes]]          # (old qid, new item, canonical line)
    t4: List[dict]
    header: dict
    decisions: List[dict]
    flags: List[dict]
    dis: List[dict]
    verify: List[dict]
    registry: List[dict]                        # as T4c2 left it (T4d2's own work removed)
    registry_now: bytes
    target: dict
    shas: "OrderedDict[str, str]" = field(default_factory=OrderedDict)
    fails: List[str] = field(default_factory=list)


def strip(rows: Sequence[dict]) -> List[dict]:
    """The registry without T4d2's rows and marks (B6)."""
    out = []
    for r in rows:
        if r.get("batch") == T5D_BATCH:
            continue
        if r.get("retired_by") == "T5d":
            r = {k: v for k, v in r.items() if k not in RETIRE_KEYS}
        out.append(r)
    return out


def read_inputs(paths: Paths, pins: Optional[Dict[str, str]] = None) -> Inputs:
    pins = PINS if pins is None else pins
    files = OrderedDict([
        ("t7_batch1.jsonl", paths.drafts("t7_batch1.jsonl")),
        ("t4c2_fixed.jsonl", paths.drafts("t4c2_fixed.jsonl")),
        ("t4c2_decisions.jsonl", paths.checks("t4c2_decisions.jsonl")),
        ("t4a2_flags.jsonl", paths.checks("t4a2_flags.jsonl")),
        ("t4b2_disagreements.jsonl", paths.checks("t4b2_disagreements.jsonl")),
        ("t5d_outcomes.jsonl", paths.t5d),
        ("t4_batch1.jsonl", paths.drafts("t4_batch1.jsonl")),
        ("t3b_packet.jsonl", paths.drafts("t3b_packet.jsonl")),
        ("t4c2_raw.jsonl", paths.checks("t4c2_raw.jsonl")),
        ("t4c2_verify.jsonl", paths.checks("t4c2_verify.jsonl")),
        ("t4c2_disagreements.jsonl", paths.checks("t4c2_disagreements.jsonl")),
        ("t4c2_verify.sha256", paths.checks("t4c2_verify.sha256")),
        ("qid_registry.jsonl", paths.registry)])
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise Stop(f"{len(missing)} input file(s) are missing: {', '.join(missing)}")
    fails: List[str] = []
    shas: "OrderedDict[str, str]" = OrderedDict()
    for name, path in files.items():
        shas[name] = sha(path.read_bytes())
        if name in pins and name != "qid_registry.jsonl" and shas[name] != pins[name]:
            fails.append(f"{name}: sha256 {shas[name][:16]}..., the certified file has "
                         f"{pins[name][:16]}...")
    registry_now = paths.registry.read_bytes()
    registry = strip(t3d.read_jsonl(paths.registry))
    if "qid_registry.jsonl" in pins and sha(canon_bytes(registry)) != pins["qid_registry.jsonl"]:
        fails.append("qid_registry.jsonl: without T4d2's own rows it is not the registry "
                     "T4c2 left")
    listed = {ln.split()[1].split("/")[-1]: ln.split()[0] for ln in
              files["t4c2_verify.sha256"].read_text(encoding="utf-8").splitlines() if ln.strip()}
    for name in ("t4c2_raw.jsonl", "t4c2_verify.jsonl", "t4c2_disagreements.jsonl"):
        if listed.get(name) != shas[name]:
            fails.append(f"{name} does not match t4c2_verify.sha256")
    meta = t3d.read_jsonl(files["t4c2_raw.jsonl"])[0].get("meta", {})
    if "t4c2_requests" in pins and meta.get("requests_sha256") != pins["t4c2_requests"]:
        fails.append("t4c2_raw.jsonl: made from other requests than the fixed items'")
    if meta.get("model") != MODEL or meta.get("snapshot") != REVISION:
        fails.append("t4c2_raw.jsonl: not the pinned verifier")
    head = t3d.read_jsonl(files["t3b_packet.jsonl"])[:1]
    if not head or "d11_target" not in head[0]:
        raise Stop("t3b_packet.jsonl has no header with the D11 target")
    dec = t3d.read_jsonl(files["t4c2_decisions.jsonl"])
    header = dec[0] if dec and dec[0].get("kind") == "header" else {}
    decisions = [d for d in dec if d.get("kind") != "header"]
    spec_header = {}
    spec = paths.drafts("t4c2_spec.jsonl")
    if not header and spec.is_file():                   # T4c2's decisions carry no header
        spec_header = t3d.read_jsonl(spec)[0]
    t5d = []
    for r in t3d.read_jsonl(files["t5d_outcomes.jsonl"]):
        if r.get("kind") == "header":
            continue
        if r.get("outcome") != "fix":
            fails.append(f"{r.get('qid')}: T5d outcome {r.get('outcome')!r}; T4d2 knows fixes only")
            continue
        t5d.append((r["qid"], r["new_item"], (techqa.dumps(r["new_item"]) + "\n").encode("utf-8")))
    return Inputs(t3d.item_lines(files["t7_batch1.jsonl"]),
                  t3d.item_lines(files["t4c2_fixed.jsonl"]), t5d,
                  t3d.read_jsonl(files["t4_batch1.jsonl"]), header or spec_header, decisions,
                  t3d.read_jsonl(files["t4a2_flags.jsonl"]),
                  t3d.read_jsonl(files["t4b2_disagreements.jsonl"]),
                  t3d.read_jsonl(files["t4c2_verify.jsonl"]), registry, registry_now,
                  head[0]["d11_target"], shas, fails)


# ---------------------------------------------------------------------------
# Assembly (B2, B3) and T4d2's own LOCKs
# ---------------------------------------------------------------------------

def retired_qids(decisions: Sequence[dict]) -> List[str]:
    return [d["qid"] for d in decisions if d.get("outcome") in ("fix", "drop")]


def assemble(inp: Inputs) -> List[Tuple[dict, bytes]]:
    gone = set(retired_qids(inp.decisions))
    base = [r for r in inp.t7 if r[0].get("qid") not in gone]
    return t3d.assemble(base, list(inp.fixed) + [(it, line) for _, it, line in inp.t5d])


def lock_gate(inp: Inputs, rows: Sequence[Tuple[dict, bytes]]) -> List[str]:
    """L2 (B5)."""
    fails = []
    audit = set((inp.header.get("audit") or {}))
    want = {f["qid"] for f in inp.flags} | {d["qid"] for d in inp.dis}
    got = [d.get("qid") for d in inp.decisions]
    if len(set(got)) != len(got):
        fails.append("a qid has two decisions")
    if not want <= set(got):
        fails.append(f"no decision for {sorted(want - set(got))}")
    for q in sorted(set(got) - want):
        d = next(x for x in inp.decisions if x["qid"] == q)
        on_audit = d.get("sources") and all(s[0] == "audit" for s in d["sources"])
        if not on_audit or d.get("outcome") == "keep" or (audit and q not in audit):
            fails.append(f"{q}: a decision for an item nothing flagged")
    line_of = {it["qid"]: line for it, line in rows}
    t7_line = {it["qid"]: line for it, line in inp.t7}
    fixed_line = {it["qid"]: line for it, line in inp.fixed}
    outcome = {d["qid"]: d for d in inp.decisions}
    for q, line in t7_line.items():
        d = outcome.get(q)
        if d is None or d.get("outcome") == "keep":
            if line_of.get(q) != line:
                fails.append(f"{q}: a {'kept' if d else 'unflagged'} item is missing or changed")
        elif q in line_of:
            fails.append(f"{q}: retired at T4c2 ({d.get('outcome')}), but in the batch")
    for q in outcome:
        if q not in t7_line:
            fails.append(f"{q}: decided, but not an item of t7_batch1")
    new = {d["fix"]["new_qid"]: d["qid"] for d in inp.decisions if d.get("outcome") == "fix"}
    if set(new) != set(fixed_line):
        fails.append("t4c2_fixed.jsonl does not hold exactly the decided fixes")
    for q in new:
        if line_of.get(q) != fixed_line.get(q):
            fails.append(f"{q}: the fixed item is missing or changed")
    verified = {r.get("qid"): r for r in inp.verify}
    if set(verified) != set(new):
        fails.append(f"the verifier run covers {len(verified)} items, not the "
                     f"{len(new)} fixes")
    for q, r in verified.items():
        if r.get("agree") is not True:
            fails.append(f"{q}: the fixed item did not agree with the verifier ({r.get('codes')})")
    t4_qids = {it["qid"] for it in inp.t4}
    for old, it, line in inp.t5d:
        if line_of.get(it["qid"]) != line:
            fails.append(f"{it['qid']}: T5d's fixed item is missing or changed")
        if old not in t4_qids:
            fails.append(f"{old}: T5d replaced it, but it is not in t4_batch1")
        if old in line_of:
            fails.append(f"{old}: replaced by T5d, but in the batch")
    return fails


def expected_mix(inp: Inputs) -> Dict[str, Dict[str, int]]:
    """B4."""
    mix = OrderedDict((d, dict(m)) for d, m in T7_MIX.items())
    by_qid = {it["qid"]: it for it, _ in inp.t7}
    for d in inp.decisions:
        if d.get("outcome") == "drop" and d["qid"] in by_qid:
            it = by_qid[d["qid"]]
            mix[it["domain"]][kind_of(it)] -= 1
    for _, it, _ in inp.t5d:
        mix[it["domain"]][kind_of(it)] = mix[it["domain"]].get(kind_of(it), 0) + 1
    return mix


def lock_v1(inp: Inputs, items: Sequence[dict], counts=(N_KEPT_T4, N_BATCH, N_V1)) -> List[str]:
    """B7."""
    gone = {old for old, _, _ in inp.t5d}
    kept = [it["qid"] for it in inp.t4 if it["qid"] not in gone]
    qids = [it["qid"] for it in items]
    fails = []
    if (len(kept), len(qids), len(set(kept) | set(qids))) != tuple(counts):
        fails.append(f"v1.0: {len(kept)} of t4_batch1 + {len(qids)} here = "
                     f"{len(set(kept) | set(qids))} qids; expected {counts[0]} + {counts[1]} "
                     f"= {counts[2]}")
    both = sorted(set(kept) & set(qids))
    if both:
        fails.append(f"{len(both)} qid(s) are in both batches (first: {both[0]})")
    return fails


def registry_after(inp: Inputs) -> List[dict]:
    """B6."""
    rows = {r["qid"]: dict(r) for r in inp.registry}
    for old, it, _ in inp.t5d:
        if old in rows:
            rows[old].update([("retired_on", T5D_DATE), ("retired_by", "T5d"),
                              ("retired_as", "fix"), ("replaced_by", it["qid"])])
        rows[it["qid"]] = {"format": REGISTRY_FORMAT, "qid": it["qid"], "kind": kind_of(it),
                           "batch": T5D_BATCH, "question_sha256": t3d._sha(it["question"]),
                           "gold_sha256": t3d._sha(it["gold_answers"]),
                           "first_built": T5D_DATE, "replaces": old}
    return [rows[q] for q in sorted(rows)]


def lock_registry(inp: Inputs, items: Sequence[dict], after: Sequence[dict]) -> List[str]:
    """L7. Every item's row matches it, in one of the three batches, and is not
    retired; every active row of those batches is in the batch; B6."""
    fails = []
    registry = {r["qid"]: r for r in after}
    before = {r["qid"]: r for r in inp.registry}
    for old, it, _ in inp.t5d:
        if it["qid"] in before:
            fails.append(f"{it['qid']}: T5d's new qid was already in the registry")
        if old not in before:
            fails.append(f"{old}: T5d's original is not in the registry")
        elif any(k in before[old] for k in RETIRE_KEYS):
            fails.append(f"{old}: already retired before T4d2")
    if canon_bytes(strip(after)) != canon_bytes(inp.registry):
        fails.append("without T4d2's rows and marks the registry is not what T4c2 left")
    for it in items:
        q, reg = it["qid"], registry.get(it["qid"])
        if reg is None:
            fails.append(f"{q}: not in the registry")
            continue
        if reg.get("format") != REGISTRY_FORMAT or reg.get("batch") not in BATCHES:
            fails.append(f"{q}: registry row of format {reg.get('format')!r}, "
                         f"batch {reg.get('batch')!r}")
        if reg.get("kind") != kind_of(it):
            fails.append(f"{q}: the registry says kind {reg.get('kind')!r}")
        if reg.get("question_sha256") != t3d._sha(it["question"]) \
                or reg.get("gold_sha256") != t3d._sha(it["gold_answers"]):
            fails.append(f"{q}: the registry holds a different question or answers")
        if any(k in reg for k in RETIRE_KEYS):
            fails.append(f"{q}: retired in the registry, but in the batch")
    qids = {it["qid"] for it in items}
    for q, r in sorted(registry.items()):
        if r.get("batch") in BATCHES and not any(k in r for k in RETIRE_KEYS) and q not in qids:
            fails.append(f"{q}: an active row of {r.get('batch')}, but not in the batch")
    return fails


# ---------------------------------------------------------------------------
# --build
# ---------------------------------------------------------------------------

def describe(items: Sequence[dict], mix: Dict[str, Dict[str, int]], inp: Inputs) -> None:
    say("")
    say("  THE BATCH AFTER T4, ROUND 2 (section 3's mix, minus T4c2's drops, plus T5d's fixes)")
    say(f"    {'domain':12s} {'grounded':>9} {'computed':>9} {'executed':>9} {'total':>7}"
        f"   {'planned':>7}")
    for d in techqa.DOMAINS:
        got = Counter(kind_of(it) for it in items if it["domain"] == d)
        want = sum(mix[d].values())
        say(f"    {d:12s} {got['grounded']:9d} {got['computed']:9d} {got['executed']:9d} "
            f"{sum(got.values()):7d}   {want:7d}"
            + ("" if sum(got.values()) == want else "   MISMATCH"))
    k = Counter(kind_of(it) for it in items)
    say(f"    {'all':12s} {k['grounded']:9d} {k['computed']:9d} {k['executed']:9d} "
        f"{len(items):7d}   {sum(sum(m.values()) for m in mix.values()):7d}")
    n = Counter(d.get("outcome") for d in inp.decisions)
    say("")
    say(f"  T4, ROUND 2: {len(inp.decisions)} decisions - {n['keep']} keep, {n['fix']} fix, "
        f"{n['drop']} drop; {sum(1 for r in inp.verify if r.get('agree') is True)} of "
        f"{len(inp.verify)} fixed items agreed with the verifier")
    say(f"    T5d's fixes in this batch: {' '.join(it['qid'] for _, it, _ in inp.t5d)}")
    say(f"    forced into T5 round 2's sample (the keeps): "
        f"{' '.join(d['qid'] for d in inp.decisions if d.get('outcome') == 'keep')}")
    by = Counter((it["domain"], kind_of(it)) for it in items)
    say(f"    strata for T5 round 2 (domain x kind): {len(by)}; the smallest holds "
        f"{min(by.values())} items")


def run_build(paths: Optional[Paths] = None, pins: Optional[Dict[str, str]] = None,
              batch_pin: Optional[str] = None, run_code: bool = True,
              counts=(N_KEPT_T4, N_BATCH, N_V1), loader: bool = True) -> int:
    paths = paths or Paths()
    batch_pin = BATCH_SHA256 if batch_pin is None else batch_pin
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T4d2: the second batch after T4")
    say(f"  {datetime.now():%Y-%m-%d %H:%M:%S}   python {sys.version.split()[0]}")
    say("=" * 78)
    try:
        if code_digest(Path(t3d.__file__)) != T3D_CODE_SHA256:
            raise Stop("stepT3d_assemble_batch.py is not the sealed T3d script")
        if loader:
            msg = check_split_registered()
            if msg:
                raise Stop(msg)
            if techqa.split_path(SPLIT).resolve() != paths.batch.resolve():
                raise Stop(f'the split "{SPLIT}" points to {techqa.split_path(SPLIT)}')
        inp = read_inputs(paths, pins)
        rows = assemble(inp)
        items = [it for it, _ in rows]
        data_bytes = t3d.batch_bytes(rows)
        digest = sha(data_bytes)
        mix = expected_mix(inp)
        after = registry_after(inp)
        fails: "OrderedDict[str, List[str]]" = OrderedDict()
        fails["L1"] = list(inp.fails)
        fails["L2"] = lock_gate(inp, rows)
        fails["L3"] = t3d.lock_items(rows, run_code=run_code)
        fails["L4"] = t3d.lock_mix(items, mix)
        fails["L5"], warns = t3d.lock_split(items)
        fails["L5"] += lock_v1(inp, items, counts)
        fails["L6"], d11 = t3d.lock_d11(items, inp.target)
        fails["L7"] = lock_registry(inp, items, after)
        fails["L11"] = []
        if t3d.batch_bytes(assemble(inp)) != data_bytes:
            fails["L11"].append("two assemblies differ")
        if batch_pin not in ("PIN_BATCH", digest):
            fails["L11"].append(f"the batch has sha256 {digest[:16]}..., Claude's sandbox "
                                f"built {batch_pin[:16]}...")
        out = paths.batch
        manifest = t3d.manifest_of(out)
        wrote = False
        early = [m for v in fails.values() for m in v]
        if not early and loader:
            if out.is_file() and out.read_bytes() != data_bytes:
                raise Stop(f"{out.name} exists with other content: an input changed")
            if not out.is_file():
                t3d.write_atomic(out, data_bytes)
                t3d.write_atomic(manifest, f"{digest}  {out.name}\n".encode("utf-8"))
                wrote = True
            f8, loaded = t3d.lock_loader(items, techqa.DOMAINS, split=SPLIT)
            fails["L8"] = f8
            fails["L9"] = t3d.lock_prompt(loaded) if loaded else ["the loader failed"]
            fails["L10"] = t3d.lock_quality(loaded) if loaded else ["the loader failed"]
            if wrote and (fails["L8"] or fails["L9"] or fails["L10"]):
                out.unlink()
                manifest.unlink()

        say("")
        say("  INPUTS")
        for name, digest_in in inp.shas.items():
            say(f"    {name:28s} {digest_in[:16]}...  "
                f"{'pinned' if name in PINS else 'by manifest'}")
        describe(items, mix, inp)
        was_say, t3d.say = t3d.say, say
        try:
            if warns:
                say("")
                say(f"  WARNINGS ({len(warns)}, not failures)")
                for line in warns[:12]:
                    say(f"    {line}")
            say("")
            say("  LOCKS")
            names = {"L1": "inputs", "L2": "gate", "L3": "items", "L4": "mix", "L5": "split",
                     "L6": "D11", "L7": "qids", "L8": "loader", "L9": "prompt",
                     "L10": "quality", "L11": "reproduce"}
            for key in names:
                if key in fails:
                    t3d.lock_line(key, names[key], fails[key])
                else:
                    say(f"    {key:<4}{names[key]:<11} not run")
        finally:
            t3d.say = was_say
        say("")
        if any(fails.values()) or not loader:
            say("  NOTHING WAS WRITTEN. Send this report to Claude." if any(fails.values())
                else "  (dry run: no file written)")
            say("=" * 78)
            say("  RESULT: " + ("LOCK FAILED" if any(fails.values()) else "DRY RUN PASS"))
            say("=" * 78)
            save_report(paths.report)
            return 1 if any(fails.values()) else 0
        reg_b = canon_bytes(after)
        if inp.registry_now != reg_b:
            t3d.write_atomic(paths.registry, reg_b)
        say(f"  FILE  {out.name}  sha256 {digest}  ({'written' if wrote else 'unchanged'})")
        say(f"        {len(items)} items; with t4_batch1's {counts[0]} kept items, v1.0 holds "
            f"{counts[2]}")
        say(f"  REGISTRY  {len(after)} qids ({len(inp.t5d)} added as {T5D_BATCH}, "
            f"{len(inp.t5d)} retired by T5d)  sha256 {sha(reg_b)[:16]}...")
        say("")
        say("  NEXT")
        say("    T5 round 2: Claude sends the worksheet tool for this batch.")
        say("  (A6: this report prints no question and no answer.)")
        say("=" * 78)
        say("  RESULT: ASSEMBLED")
        say("=" * 78)
        save_report(paths.report)
        return 0
    except (Stop, t3d.Stop if hasattr(t3d, "Stop") else Stop) as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        save_report(paths.report)
        return 2


# ===========================================================================
# Tests
# ===========================================================================

def _item(qid: str, domain: str = "physics", kind: str = "grounded") -> dict:
    return {"qid": qid, "domain": domain, "question": f"q of {qid}", "gold_answers": [qid],
            "source": {"kind": kind}}


def _row(it: dict) -> Tuple[dict, bytes]:
    return it, (json.dumps(it) + "\n").encode()


def _reg(it: dict, batch: str) -> dict:
    return {"format": REGISTRY_FORMAT, "qid": it["qid"], "kind": kind_of(it), "batch": batch,
            "question_sha256": t3d._sha(it["question"]),
            "gold_sha256": t3d._sha(it["gold_answers"]), "first_built": "x"}


def _fixture() -> Inputs:
    t7 = [_item(f"phy_1010{i}") for i in range(5)]
    fixed = _item("phy_10110")
    old, new = _item("phy_10001"), _item("phy_10050")
    dec = [{"qid": "phy_10100", "outcome": "keep", "sources": [["T4a", "c", "d"]]},
           {"qid": "phy_10101", "outcome": "fix", "sources": [["T4b", "c", ""]],
            "fix": {"new_qid": "phy_10110"}},
           {"qid": "phy_10102", "outcome": "drop", "sources": [["T4b", "c", ""]]}]
    registry = ([_reg(it, "t7-batch1") for it in t7] + [_reg(fixed, "t4c2-fix1")]
                + [_reg(old, "t3-batch1"), _reg(_item("phy_10002"), "t3-batch1")])
    for r in registry:
        if r["qid"] == "phy_10101":
            r.update(retired_on="d", retired_by="T4c2", retired_as="fix", replaced_by="phy_10110")
        if r["qid"] == "phy_10102":
            r.update(retired_on="d", retired_by="T4c2", retired_as="drop", replaced_by=None)
    registry.sort(key=lambda r: r["qid"])
    return Inputs([_row(it) for it in t7], [_row(fixed)],
                  [("phy_10001", new, _row(new)[1])], [old, _item("phy_10002")], {}, dec,
                  [{"qid": "phy_10100"}], [{"qid": "phy_10101"}, {"qid": "phy_10102"}],
                  [{"qid": "phy_10110", "agree": True}], registry, b"", {})


class Tests(unittest.TestCase):

    def setUp(self):
        _echo[0] = False
        self.addCleanup(lambda: _echo.__setitem__(0, True))

    def test_assembly_and_gate(self):
        inp = _fixture()
        rows = assemble(inp)
        self.assertEqual([it["qid"] for it, _ in rows],
                         ["phy_10050", "phy_10100", "phy_10103", "phy_10104", "phy_10110"])
        self.assertEqual(lock_gate(inp, rows), [])
        self.assertTrue(lock_gate(inp, rows[1:]))                    # T5d's fix missing
        self.assertTrue(lock_gate(inp, rows + [inp.t7[1]]))          # a retired item is back
        inp.verify[0]["agree"] = False
        self.assertTrue(lock_gate(inp, rows))

    def test_gate_needs_every_flag_decided_and_no_stray_decision(self):
        inp = _fixture()
        inp.dis.append({"qid": "phy_10103"})
        self.assertTrue(any("no decision" in m for m in lock_gate(inp, assemble(inp))))
        inp = _fixture()
        inp.decisions.append({"qid": "phy_10103", "outcome": "drop",
                              "sources": [["T4b", "c", ""]]})
        self.assertTrue(any("nothing flagged" in m for m in lock_gate(inp, assemble(inp))))
        inp.decisions[-1]["sources"] = [["audit", "c", "d"]]         # an audit drop is allowed
        self.assertFalse(any("nothing flagged" in m for m in lock_gate(inp, assemble(inp))))

    def test_mix_follows_drops_and_t5d(self):
        inp = _fixture()
        mix = expected_mix(inp)
        self.assertEqual(mix["physics"]["grounded"], T7_MIX["physics"]["grounded"] - 1 + 1)
        self.assertEqual(sum(sum(m.values()) for m in T7_MIX.values()), N_T7)

    def test_registry(self):
        inp = _fixture()
        items = [it for it, _ in assemble(inp)]
        after = registry_after(inp)
        self.assertEqual(lock_registry(inp, items, after), [])
        by = {r["qid"]: r for r in after}
        self.assertEqual(by["phy_10001"]["replaced_by"], "phy_10050")
        self.assertEqual(by["phy_10050"]["replaces"], "phy_10001")
        self.assertNotIn("retired_by", by["phy_10002"])
        self.assertEqual(by["phy_10101"]["retired_by"], "T4c2")       # T4c2's marks stay
        self.assertEqual(strip(after), inp.registry)
        self.assertEqual(registry_after(Inputs(**{**inp.__dict__, "registry": strip(after)})),
                         after)                                       # a second run: the same
        self.assertTrue(lock_registry(inp, items, inp.registry))      # T5d's rows missing
        self.assertTrue(lock_registry(inp, items[:-1], after))        # an active row left out

    def test_v1_counts(self):
        inp = _fixture()
        items = [it for it, _ in assemble(inp)]
        self.assertEqual(lock_v1(inp, items, (1, 5, 6)), [])
        self.assertTrue(lock_v1(inp, items, (2, 5, 7)))
        self.assertTrue(lock_v1(inp, items + [_item("phy_10002")], (1, 6, 6)))

    def test_register_is_idempotent_and_keeps_line_ends(self):
        src = ("SPLITS = {\r\n" + REG_AFTER[0] + "          # [T7e]\r\n}\r\nB = {\r\n"
               + REG_AFTER[1] + "\r\n}\r\n")
        new, status = register_text(src)
        self.assertEqual(status, "registered")
        self.assertNotIn("\n", new.replace("\r\n", ""))
        for line in REG_NEW:
            self.assertIn(line, new)
        self.assertEqual(register_text(new), (new, "already registered"))
        with self.assertRaises(Stop):
            register_text("nothing here\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T4d2 - the second batch after T4")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.register:
        return run_register()
    if args.test:
        return 0 if unittest.main(argv=[sys.argv[0], "-v"], exit=False
                                  ).result.wasSuccessful() else 1
    return run_build()


if __name__ == "__main__":
    sys.exit(main())
