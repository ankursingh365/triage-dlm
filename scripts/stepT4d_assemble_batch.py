#!/usr/bin/env python3
"""
Phase T, step T4d - the first batch after T4
============================================

    python scripts\\stepT4d_assemble_batch.py --test     # regression tests only
    python scripts\\stepT4d_assemble_batch.py --build    # assemble and check the batch

Runs on the laptop; no GPU, no network. T4c decided every T4a flag and T4b
disagreement: 12 items kept, 5 fixed under new qids, 1 dropped; the 5 fixed items
then agreed with T4b's verifier. T4d writes the batch that results,
data\\techqa\\drafts\\t4_batch1.jsonl, which src\\techqa.py registers as the split
"t4_batch1", and runs every check of T3d on it again. It changes no item.

THE RULES (written 2026-10-10, before this script was first run)
================================================================
B1  Inputs. Exactly the certified files: T3d's batch, T4c's fixed items, T4c's
    decisions and the registry after T4c, each pinned; T4a's flags and T4b's
    disagreements, pinned; T4c's verifier run (raw, verify, disagreements), each
    matching T4c's manifest; the T3b packet, pinned, for the D11 target.
B2  Content. The batch is t3_batch1 without the qids T4c retired (fixed or
    dropped), plus T4c's fixed items. Every line is copied byte for byte from its
    source; nothing is added or edited.
B3  Order. As T3d's A3: domains in techqa.DOMAINS order; within a domain, qid order.
    A fixed item (the next free grounded qid) follows its domain's grounded items.
B4  Split. The file is data\\techqa\\drafts\\t4_batch1.jsonl with a .sha256
    manifest; src\\techqa.py registers it as "t4_batch1". "t1_pilot" and
    "t3_batch1" are unchanged.
B5  T4's gate (the steps table): every T4a flag and every T4b disagreement has a
    T4c decision; a keep is in the batch unchanged and forced into T5's sample;
    a fix is replaced by its new item, which agreed with T4b's verifier; a drop is
    gone. No refill: a domain may hold fewer than 70 items (biology: 69).
B6  Every LOCK of T3d runs again on the new batch: T3d's own lock functions are
    imported (hash-checked). D4's mix is T3d's minus T4c's drops; the registry
    rule allows T3's rows and T4c's, and refuses a retired qid.
A6 still holds: the report prints qids and counts, never a gold answer.

THE LOCKS
=========
  L1 inputs     every input matches its pin or its manifest; the verifier run is
                T4c's (request digest, model commit)
  L2 gate       B5: decisions cover exactly the T4a flags and T4b disagreements;
                keeps and unflagged items unchanged; each fix replaced by its new
                item; drops gone; the five fixed items agreed, none disagreed
  L3 items      every item passes techqa.check_item (templates re-instantiated,
                snippets re-run); every line is in the canonical form
  L4 mix        D4 minus the drops, by domain and kind; answer types per kind
  L5 split      techqa.check_split: no duplicate qid, no near-duplicate question
  L6 D11        per grounded domain, the median overlap-1 in the band; no item
                above the cap; every stored overlap reproduced
  L7 qids       every item's registry row has its question, answers and kind, in
                batch "t3-batch1" or "t4c-fix1", not retired; every active row of
                those batches is in the batch
  L8 loader     data.load_records("techqa_<domain>", split="t4_batch1") gives each
                domain's items in file order; a seeded sample is the same twice
  L9 prompt     data.build_prompt_text and data.assert_evidence_withheld pass, and
                every prompt ends with TriviaQA's instruction
  L10 quality   data_quality.clean_records keeps every record unchanged
  L11 reproduce assembling twice gives the same bytes
L8-L10 read the batch from its real place on disk, so the file is written before
they run; if one of them fails, the file and its manifest are put back.

FILES
=====
    in   data\\techqa\\drafts\\t3_batch1.jsonl, .sha256             (T3d)
         data\\techqa\\drafts\\t4c_fixed.jsonl, .sha256             (T4c)
         data\\techqa\\checks\\t4c_decisions.jsonl                  (T4c)
         data\\techqa\\checks\\t4c_raw.jsonl, t4c_verify.jsonl,
             t4c_disagreements.jsonl, t4c_verify.sha256            (T4c's verifier run)
         data\\techqa\\checks\\t4a_flags.jsonl, t4b_disagreements.jsonl
         data\\techqa\\qid_registry.jsonl                           (after T4c)
         data\\techqa\\drafts\\t3b_packet.jsonl                     (the D11 target)
         scripts\\stepT3d_assemble_batch.py                         (imported)
    out  data\\techqa\\drafts\\t4_batch1.jsonl (+ .sha256)
         outputs\\stepT4d_batch.txt
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config                                             # noqa: E402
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
# Constants and pins
# ===========================================================================

SPLIT = "t4_batch1"
T3_BATCH, FIX_BATCH = "t3-batch1", "t4c-fix1"              # registry batch names
REGISTRY_FORMAT = "techqa-qid/1"
RETIRE_KEYS = ("retired_on", "retired_by", "retired_as", "replaced_by")
MODEL = "google/gemma-4-31B-it"
REVISION = "842da3794eaa0b77d5f08bae87a17459d91ff475"
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

# B1. Every value was produced on Ankur's laptop and reproduced in Claude's sandbox.
PINS: Dict[str, str] = {
    "t3_batch1.jsonl": "d9217f8398811770714b94a38a088314b46139122a16856d9d0bf118b5837d64",
    "t4c_fixed.jsonl": "2ba615110ccd185f9d890a38e20eb951e770fd202aff75230339d93ac0e02cd3",
    "t4c_decisions.jsonl": "714bf184e29ae9b7da696d30e3197099d16163e805ced988718b2cdec37f7b60",
    "qid_registry.jsonl": "aee03e26ae83fb74e1a3af20cd6d0686b3f5398c61edba41bbbdcd549b8f8087",
    "t3b_packet.jsonl": "5e2a86b2ab5e2b3c9793376cc3e9fafdb0c9a9d4c1a77509e6bfd766fdd06884",
    "t4a_flags.jsonl": "dbc92296a2f0ea0f590b50e8a8dfcee4bc38fe4f353d7babcd362ac405e77f79",
    "t4b_disagreements.jsonl": "898ebd65069310bb5fa2977a75038790e8b7e2938c9fd0163642c976e0bc9a5b",
    "t4c_disagreements.jsonl": EMPTY_SHA256,            # T4c's verifier: no disagreement
    "t4c_requests": "ff9b0b9c2e40dc1c6849e94c81371c385c36ebec4f5addea76e84d2b95e2765a",
}
# T3d's script, imported for its LOCK functions, by code digest (sha256 of the text
# with CRLF turned into LF and trailing newlines removed).
T3D_CODE = "2427d1fdb000500a16536952a06ec159a4fd954c6c0b372bdbb81f907de73a5f"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> Optional[str]:
    return sha256_bytes(path.read_bytes()) if path.exists() else None


def code_digest(data: bytes) -> str:
    return sha256_bytes(data.decode("utf-8").replace("\r\n", "\n").rstrip("\n").encode("utf-8"))


def _sha(obj) -> str:
    """The registry's hash of a question or an answer list (as T3b, T3c, T4c)."""
    return sha256_bytes(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8"))


class Stop(RuntimeError):
    """A condition that ends the run before any check."""


def load_t3d(code: str = T3D_CODE, scripts_dir: Path = REPO_ROOT / "scripts"):
    """T3d's script, imported by path after checking its code digest."""
    path = scripts_dir / "stepT3d_assemble_batch.py"
    if not path.exists():
        raise Stop(f"{path} is missing; T4d imports its LOCK functions.")
    got = code_digest(path.read_bytes())
    if got != code:
        raise Stop(f"{path.name} is not the delivered T3d script (code digest {got[:16]}..., "
                   f"expected {code[:16]}...).")
    mod = sys.modules.get("stepT3d_assemble_batch")
    if mod is not None and Path(getattr(mod, "__file__", "")).resolve() == path.resolve():
        return mod
    spec = importlib.util.spec_from_file_location("stepT3d_assemble_batch", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stepT3d_assemble_batch"] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class Paths:
    techqa_dir: Path = field(default_factory=lambda: techqa.TECHQA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)

    def drafts(self, name: str) -> Path:
        return self.techqa_dir / "drafts" / name

    def checks(self, name: str) -> Path:
        return self.techqa_dir / "checks" / name

    @property
    def registry(self) -> Path:
        return self.techqa_dir / "qid_registry.jsonl"

    @property
    def batch(self) -> Path:
        return self.drafts("t4_batch1.jsonl")

    @property
    def report(self) -> Path:
        return self.out_dir / "stepT4d_batch.txt"


def manifest_of(path: Path) -> Path:
    return path.with_suffix(".sha256")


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


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def kind_of(item: dict) -> str:
    return item["source"]["kind"]


# ===========================================================================
# Inputs (B1)
# ===========================================================================

@dataclass
class Inputs:
    t3: list                       # [(item, line)] of t3_batch1
    fixed: list                    # [(item, line)] of t4c_fixed
    header: dict                   # t4c_decisions' header
    decisions: List[dict]
    registry: Dict[str, dict]
    target: dict
    flags: List[dict]
    t4b_dis: List[dict]
    verify: List[dict]
    fails: List[str]


def read_inputs(t3d, paths: Paths, pins: Dict[str, str]) -> Inputs:
    """Read and pin every input. A missing file stops the run; a changed file is
    an L1 failure, and the run goes on so the report shows the rest."""
    fails: List[str] = []
    files = OrderedDict([
        ("t3_batch1.jsonl", paths.drafts("t3_batch1.jsonl")),
        ("t4c_fixed.jsonl", paths.drafts("t4c_fixed.jsonl")),
        ("t4c_decisions.jsonl", paths.checks("t4c_decisions.jsonl")),
        ("qid_registry.jsonl", paths.registry),
        ("t3b_packet.jsonl", paths.drafts("t3b_packet.jsonl")),
        ("t4a_flags.jsonl", paths.checks("t4a_flags.jsonl")),
        ("t4b_disagreements.jsonl", paths.checks("t4b_disagreements.jsonl")),
        ("t4c_disagreements.jsonl", paths.checks("t4c_disagreements.jsonl")),
        ("t4c_verify.jsonl", paths.checks("t4c_verify.jsonl")),
        ("t4c_raw.jsonl", paths.checks("t4c_raw.jsonl")),
        ("t4c_verify.sha256", paths.checks("t4c_verify.sha256"))])
    for name, path in files.items():
        if not path.exists():
            raise Stop(f"{path} is missing")
        if name in pins and file_sha(path) != pins[name]:
            fails.append(f"{name}: sha256 {file_sha(path)[:16]}..., expected {pins[name][:16]}...")
    for name in ("t3_batch1.jsonl", "t4c_fixed.jsonl"):                 # their manifests
        m = manifest_of(files[name])
        if not m.exists() or m.read_text(encoding="utf-8").split()[:1] != [file_sha(files[name])]:
            fails.append(f"{name} does not match its manifest {m.name}")
    listed = {ln.split()[1].split("/")[-1]: ln.split()[0] for ln in
              files["t4c_verify.sha256"].read_text(encoding="utf-8").splitlines() if ln.strip()}
    for name in ("t4c_raw.jsonl", "t4c_verify.jsonl", "t4c_disagreements.jsonl"):
        if listed.get(name) != file_sha(files[name]):
            fails.append(f"{name} does not match t4c_verify.sha256")
    meta = read_jsonl(files["t4c_raw.jsonl"])[0].get("meta", {})
    if meta.get("requests_sha256") != pins["t4c_requests"]:
        fails.append("t4c_raw.jsonl: made from other requests than T4c's fixed items")
    if meta.get("model") != MODEL or meta.get("snapshot") != REVISION:
        fails.append("t4c_raw.jsonl: not the pinned verifier")
    head = read_jsonl(files["t3b_packet.jsonl"])[:1]
    if not head or "d11_target" not in head[0]:
        raise Stop("t3b_packet.jsonl has no header with the D11 target")
    dec = read_jsonl(files["t4c_decisions.jsonl"])
    if not dec or dec[0].get("kind") != "header":
        raise Stop("t4c_decisions.jsonl has no header")
    return Inputs(t3d.item_lines(files["t3_batch1.jsonl"]),
                  t3d.item_lines(files["t4c_fixed.jsonl"]), dec[0], dec[1:],
                  {r["qid"]: r for r in read_jsonl(paths.registry)}, head[0]["d11_target"],
                  read_jsonl(files["t4a_flags.jsonl"]),
                  read_jsonl(files["t4b_disagreements.jsonl"]),
                  read_jsonl(files["t4c_verify.jsonl"]), fails)


# ===========================================================================
# Assembly (B2, B3) and the T4d-specific LOCKs
# ===========================================================================

def retired_qids(decisions: Sequence[dict]) -> List[str]:
    return [d["qid"] for d in decisions if d.get("outcome") in ("fix", "drop")]


def assemble(t3d, inp: Inputs) -> list:
    """B2 + B3: t3_batch1 without the retired qids, plus the fixed items, in T3d's
    order. Nothing is de-duplicated here: a repeated qid must reach L5 and fail."""
    gone = set(retired_qids(inp.decisions))
    return t3d.assemble([r for r in inp.t3 if r[0].get("qid") not in gone], inp.fixed)


def lock_gate(inp: Inputs, rows: list) -> List[str]:
    """L2, T4's gate (B5)."""
    fails = []
    want = {f["qid"] for f in inp.flags} | {d["qid"] for d in inp.t4b_dis}
    got = [d.get("qid") for d in inp.decisions]
    if sorted(got) != sorted(want) or len(set(got)) != len(got):
        fails.append(f"the decisions cover {sorted(set(got) ^ want)} wrongly")
    line_of = {it["qid"]: line for it, line in rows}
    t3_line = {it["qid"]: line for it, line in inp.t3}
    fixed_line = {it["qid"]: line for it, line in inp.fixed}
    outcome = {d["qid"]: d for d in inp.decisions}
    for q, line in t3_line.items():
        d = outcome.get(q)
        if d is None or d.get("outcome") == "keep":
            if line_of.get(q) != line:
                fails.append(f"{q}: a {'kept' if d else 'unflagged'} item is missing or changed")
        elif q in line_of:
            fails.append(f"{q}: retired at T4c ({d.get('outcome')}), but in the batch")
    new = {d["fix"]["new_qid"]: d["qid"] for d in inp.decisions if d.get("outcome") == "fix"}
    if set(new) != set(fixed_line):
        fails.append(f"the fixed items {sorted(fixed_line)} are not the decided fixes "
                     f"{sorted(new)}")
    for q in new:
        if line_of.get(q) != fixed_line.get(q):
            fails.append(f"{q}: the fixed item is missing or changed")
    keeps = [d["qid"] for d in inp.decisions if d.get("outcome") == "keep"]
    if inp.header.get("built", {}).get("t5_forced") != keeps:
        fails.append("the decisions' T5 list is not exactly the kept items")
    if inp.header.get("built", {}).get("fixed_sha256") != sha256_bytes(
            b"".join(line for _, line in inp.fixed)):
        fails.append("t4c_fixed.jsonl is not the file T4c's decisions recorded")
    verified = {r.get("qid"): r for r in inp.verify}
    if set(verified) != set(new):
        fails.append(f"the verifier run covers {sorted(verified)}, not the fixes {sorted(new)}")
    for q, r in verified.items():
        if r.get("agree") is not True:
            fails.append(f"{q}: the fixed item did not agree with the verifier ({r.get('codes')})")
    return fails


def expected_mix(t3d, inp: Inputs) -> Dict[str, Dict[str, int]]:
    """D4's mix (T3d's MIX) minus T4c's drops; a fix keeps its kind."""
    mix = OrderedDict((d, dict(m)) for d, m in t3d.MIX.items())
    by_qid = {it["qid"]: it for it, _ in inp.t3}
    for d in inp.decisions:
        if d.get("outcome") == "drop" and d["qid"] in by_qid:
            it = by_qid[d["qid"]]
            mix[it["domain"]][kind_of(it)] -= 1
    return mix


def lock_registry(items: Sequence[dict], registry: Dict[str, dict]) -> List[str]:
    """L7. D5 after T4c: every item's row matches it, in one of the two batches,
    and is not retired; every active row of those batches is in the batch."""
    fails = []
    for it in items:
        q, reg = it["qid"], registry.get(it["qid"])
        if reg is None:
            fails.append(f"{q}: not in the registry")
            continue
        if reg.get("format") != REGISTRY_FORMAT or reg.get("batch") not in (T3_BATCH, FIX_BATCH):
            fails.append(f"{q}: registry row of format {reg.get('format')!r}, "
                         f"batch {reg.get('batch')!r}")
        if reg.get("kind") != kind_of(it):
            fails.append(f"{q}: the registry says kind {reg.get('kind')!r}")
        if reg.get("question_sha256") != _sha(it["question"]) \
                or reg.get("gold_sha256") != _sha(it["gold_answers"]):
            fails.append(f"{q}: the registry holds a different question or answers")
        if any(k in reg for k in RETIRE_KEYS):
            fails.append(f"{q}: retired in the registry, but in the batch")
    qids = {it["qid"] for it in items}
    for q, r in sorted(registry.items()):
        active = r.get("batch") in (T3_BATCH, FIX_BATCH) and not any(k in r for k in RETIRE_KEYS)
        if active and q not in qids:
            fails.append(f"{q}: an active row of {r.get('batch')}, but not in the batch")
    return fails


# ===========================================================================
# --build
# ===========================================================================

def lock_line(key: str, name: str, fails: List[str]) -> None:
    say(f"    {key:<4}{name:<11} {'PASS' if not fails else 'FAIL'}")
    for m in fails[:15]:
        say(f"         {m}")
    if len(fails) > 15:
        say(f"         ... and {len(fails) - 15} more")


def describe(items: Sequence[dict], d11: Dict[str, dict], target: dict, mix: dict) -> None:
    say("")
    say("  THE BATCH AFTER T4 (D4, minus T4c's drops)")
    say("    domain        grounded  computed  executed  total   planned")
    for d in list(techqa.DOMAINS) + ["all"]:
        its = [it for it in items if d == "all" or it["domain"] == d]
        k = Counter(kind_of(it) for it in its)
        plan = sum(sum(m.values()) for m in mix.values()) if d == "all" else sum(mix[d].values())
        say(f"    {d:<12} {k['grounded']:9d} {k['computed']:9d} {k['executed']:9d} "
            f"{len(its):6d}  {plan:8d}")
    lo, hi = target["domain_median_band"]
    say("")
    say(f"  D11 - grounded question-evidence overlap (band [{lo:.3f}, {hi:.3f}], "
        f"cap {target['item_cap']:.3f})")
    say("    domain          n   median     max")
    for d, st in d11.items():
        say(f"    {d:<12} {st['n']:4d}   {st['median']:.3f}   {st['max']:.3f}")


def run_build(paths: Optional[Paths] = None, pins: Optional[Dict[str, str]] = None,
              t3d=None) -> int:
    """The CLI's --build. The tests pass a temporary tree and their own pins;
    everything else is the real code path."""
    paths = paths or Paths()
    pins = pins or PINS
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T4d: the first batch after T4")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    try:
        t3d = t3d or load_t3d()
        if SPLIT not in techqa.SPLITS:
            raise Stop(f'src\\techqa.py has no split "{SPLIT}"; save the src\\techqa.py '
                       f"delivered with T4d")
        if techqa.split_path(SPLIT).resolve() != paths.batch.resolve():
            raise Stop(f'the split "{SPLIT}" points to {techqa.split_path(SPLIT)}, '
                       f"not to {paths.batch}")
        inp = read_inputs(t3d, paths, pins)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.report)
        return 2

    fails: Dict[str, List[str]] = OrderedDict((f"L{i}", []) for i in range(1, 12))
    fails["L1"] = inp.fails
    outcomes = Counter(d.get("outcome") for d in inp.decisions)
    say(f"  T3d batch : t3_batch1.jsonl  {len(inp.t3)} items")
    say(f"  T4c       : {len(inp.decisions)} decisions - keep {outcomes['keep']}, fix "
        f"{outcomes['fix']}, drop {outcomes['drop']}; {len(inp.fixed)} fixed items, "
        f"{sum(1 for r in inp.verify if r.get('agree') is True)} of them verified")
    say(f"  registry  : {len(inp.registry)} qids, "
        f"{sum(1 for r in inp.registry.values() if any(k in r for k in RETIRE_KEYS))} retired")
    say("  re-running every template and snippet (L3) ...")

    rows = assemble(t3d, inp)
    items = [it for it, _ in rows]
    out = t3d.batch_bytes(rows)
    if t3d.batch_bytes(assemble(t3d, read_inputs(t3d, paths, pins))) != out:      # L11
        fails["L11"].append("two assemblies differ")
    mix = expected_mix(t3d, inp)
    fails["L2"] = lock_gate(inp, rows)
    fails["L3"] = t3d.lock_items(rows, run_code=True)
    fails["L4"] = t3d.lock_mix(items, mix)
    fails["L5"], warnings = t3d.lock_split(items)
    fails["L6"], d11 = t3d.lock_d11(items, inp.target)
    fails["L7"] = lock_registry(items, inp.registry)
    describe(items, d11, inp.target, mix)

    written = False
    pre = [k for k in ("L1", "L2", "L3", "L4", "L5", "L6", "L7", "L11") if fails[k]]
    if pre:
        for k in ("L8", "L9", "L10"):
            fails[k] = ["not run: " + ", ".join(pre) + " failed"]
    else:
        manifest = manifest_of(paths.batch)
        before = {p: (p.read_bytes() if p.exists() else None) for p in (paths.batch, manifest)}
        write_atomic(paths.batch, out)
        write_atomic(manifest, f"{sha256_bytes(out)}  data/techqa/drafts/{paths.batch.name}\n"
                     .encode("utf-8"))
        fails["L8"], loaded = t3d.lock_loader(items, list(techqa.DOMAINS), split=SPLIT)
        fails["L9"] = t3d.lock_prompt(loaded)
        fails["L10"] = t3d.lock_quality(loaded)
        say("")
        say(f'  LOADER (split "{SPLIT}", {paths.batch.name})')
        say("    " + ", ".join(f"{name[len(techqa.DATASET_PREFIX):]} {len(recs)}"
                              for name, recs in loaded.items())
            + f"  ({sum(len(r) for r in loaded.values())} records)")
        if fails["L8"] or fails["L9"] or fails["L10"]:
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
    names = ["inputs", "gate", "items", "mix", "split", "D11", "qids", "loader", "prompt",
             "quality", "reproduce"]
    for i, name in enumerate(names, 1):
        lock_line(f"L{i}", name, fails[f"L{i}"])
    say("")
    failed = any(fails.values())
    if failed:
        say("  STATUS: FAIL - nothing was written; send this report to Claude.")
    else:
        k = Counter(kind_of(it) for it in items)
        say(f"  STATUS: PASS - the batch after T4 is the split \"{SPLIT}\": {len(items)} items "
            f"({k['grounded']} grounded, {k['computed']} computed, {k['executed']} executed). "
            f"T4 is complete.")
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

def _canon(rows: Sequence[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                   for r in rows).encode("utf-8")


class _Tree:
    """A temporary techqa tree: T3d's miniature batch, after a miniature T4c that
    kept phy_10001, fixed phy_10002 as phy_10003 and dropped prog_10002."""

    def __init__(self, case: unittest.TestCase, t3d):
        self.t3d = t3d
        self.tmp = tempfile.TemporaryDirectory()
        case.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paths = p = Paths(techqa_dir=root / "techqa", out_dir=root / "outputs")
        grounded, t3c = t3d._fixture()
        t3 = sorted(grounded + t3c, key=lambda i: (i["domain"] != "physics", i["qid"]))
        (root / "techqa" / "drafts").mkdir(parents=True)
        t3d._write_items(p.drafts("t3_batch1.jsonl"), t3)
        old = next(i for i in grounded if i["qid"] == "phy_10002")
        fix = json.loads(json.dumps(old))
        fix["qid"] = "phy_10003"
        fix["question"] = "Which physical quantity is the rate at which work is done?"
        fix["generator"]["params"].update(batch=FIX_BATCH, fixed_from="phy_10002",
                                          fixed_on="2026-10-10")
        fix["checks"] = {"t4c_rules": "pass", "overlap_1": t3d.item_overlap(fix)}
        t3d._write_items(p.drafts("t4c_fixed.jsonl"), [fix])
        self.fixed = fix
        flags = [{"qid": "phy_10001", "domain": "physics", "kind": "grounded",
                  "flags": [{"code": "stable.time_word", "detail": "still"}]},
                 {"qid": "phy_10002", "domain": "physics", "kind": "grounded",
                  "flags": [{"code": "leak.stem", "detail": "question word 'work'"}]},
                 {"qid": "prog_10002", "domain": "programming", "kind": "grounded",
                  "flags": [{"code": "unique.marker", "detail": "one of the"}]}]
        write_atomic(p.checks("t4a_flags.jsonl"), _canon(flags))
        write_atomic(p.checks("t4b_disagreements.jsonl"), b"")
        dec = [{"kind": "decision", "qid": "phy_10001", "outcome": "keep", "fix": None},
               {"kind": "decision", "qid": "phy_10002", "outcome": "fix",
                "fix": {"new_qid": "phy_10003"}},
               {"kind": "decision", "qid": "prog_10002", "outcome": "drop", "fix": None}]
        head = {"kind": "header", "built": {
            "fixed_sha256": file_sha(p.drafts("t4c_fixed.jsonl")), "t5_forced": ["phy_10001"]}}
        write_atomic(p.checks("t4c_decisions.jsonl"), _canon([head] + dec))
        self.reqs = "1" * 64
        raw = _canon([{"kind": "header", "meta": {"model": MODEL, "snapshot": REVISION,
                                                   "requests_sha256": self.reqs}}])
        write_atomic(p.checks("t4c_raw.jsonl"), raw)
        write_atomic(p.checks("t4c_verify.jsonl"), _canon(
            [{"qid": "phy_10003", "agree": True, "codes": ["answer.agree", "judge.supported"]}]))
        write_atomic(p.checks("t4c_disagreements.jsonl"), b"")
        self.write_manifest()
        reg = t3d._registry_rows(t3)
        for r in reg:
            if r["qid"] in ("phy_10002", "prog_10002"):
                r.update(retired_on="2026-10-10", retired_by="T4c",
                         retired_as="fix" if r["qid"] == "phy_10002" else "drop",
                         replaced_by="phy_10003" if r["qid"] == "phy_10002" else None)
        reg.append({"format": REGISTRY_FORMAT, "qid": "phy_10003", "kind": "grounded",
                    "batch": FIX_BATCH, "question_sha256": _sha(fix["question"]),
                    "gold_sha256": _sha(fix["gold_answers"]), "first_built": "2026-10-10",
                    "replaces": "phy_10002"})
        write_atomic(p.registry, _canon(sorted(reg, key=lambda r: r["qid"])))
        packet = {"kind": "header", "d11_target": {"domain_median_band": [0.0, 1.0],
                                                    "item_cap": 1.0}}
        write_atomic(p.drafts("t3b_packet.jsonl"), _canon([packet]))
        self.pins = {n: file_sha(x) for n, x in (
            ("t3_batch1.jsonl", p.drafts("t3_batch1.jsonl")),
            ("t4c_fixed.jsonl", p.drafts("t4c_fixed.jsonl")),
            ("t4c_decisions.jsonl", p.checks("t4c_decisions.jsonl")),
            ("qid_registry.jsonl", p.registry), ("t3b_packet.jsonl", p.drafts("t3b_packet.jsonl")),
            ("t4a_flags.jsonl", p.checks("t4a_flags.jsonl")),
            ("t4b_disagreements.jsonl", p.checks("t4b_disagreements.jsonl")),
            ("t4c_disagreements.jsonl", p.checks("t4c_disagreements.jsonl")))}
        self.pins["t4c_requests"] = self.reqs
        old_split = techqa.SPLITS.get(SPLIT)
        techqa.SPLITS[SPLIT] = str(p.batch)                     # an absolute path wins
        case.addCleanup(techqa.SPLITS.__setitem__, SPLIT, old_split)
        mix = OrderedDict([("physics", {"grounded": 2, "computed": 2}),
                           ("programming", {"grounded": 2, "executed": 2})])
        patcher = mock.patch.object(t3d, "MIX", mix)            # the T3d test mix, not D4's
        patcher.start()
        case.addCleanup(patcher.stop)

    def write_manifest(self):
        p = self.paths
        write_atomic(p.checks("t4c_verify.sha256"), "".join(
            f"{file_sha(p.checks(n))}  data/techqa/checks/{n}\n"
            for n in ("t4c_raw.jsonl", "t4c_verify.jsonl", "t4c_disagreements.jsonl"))
            .encode("utf-8"))

    def build(self, **kw) -> int:
        _echo[0] = False
        try:
            with mock.patch.object(techqa, "DOMAINS", ("physics", "programming")):
                return run_build(self.paths, kw.get("pins", self.pins), self.t3d)
        finally:
            _echo[0] = True


def lock_state(report: Path, key: str) -> str:
    """PASS or FAIL, as the report prints it for one LOCK."""
    for ln in report.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if parts[:1] == [key] and parts[-1] in ("PASS", "FAIL"):
            return parts[-1]
    return "?"


class _Case(unittest.TestCase):

    def setUp(self):
        try:
            self.t3d = load_t3d()
        except Stop as exc:
            self.skipTest(str(exc))


class TestAssembly(_Case):

    def test_assembly_order_bytes_and_gate(self):
        tree = _Tree(self, self.t3d)
        inp = read_inputs(self.t3d, tree.paths, tree.pins)
        self.assertEqual(inp.fails, [])
        rows = assemble(self.t3d, inp)
        self.assertEqual([it["qid"] for it, _ in rows],
                         ["phy_10001", "phy_10003", "phy_20001", "phy_20002",
                          "prog_10001", "prog_30001", "prog_30002"])
        source = (tree.paths.drafts("t3_batch1.jsonl").read_bytes()
                  + tree.paths.drafts("t4c_fixed.jsonl").read_bytes())
        for _, line in rows:                                                # B2
            self.assertIn(line, source)
        self.assertEqual(lock_gate(inp, rows), [])
        self.assertEqual(expected_mix(self.t3d, inp)["programming"], {"grounded": 1, "executed": 2})
        missing = [r for r in rows if r[0]["qid"] != "phy_10001"]         # a keep lost
        self.assertTrue(any("phy_10001" in m for m in lock_gate(inp, missing)))
        dropped_back = rows + [r for r in inp.t3 if r[0]["qid"] == "prog_10002"]
        self.assertTrue(any("retired" in m for m in lock_gate(inp, dropped_back)))

    def test_registry_lock(self):
        tree = _Tree(self, self.t3d)
        inp = read_inputs(self.t3d, tree.paths, tree.pins)
        items = [it for it, _ in assemble(self.t3d, inp)]
        self.assertEqual(lock_registry(items, inp.registry), [])
        old = [it for it, _ in inp.t3 if it["qid"] == "prog_10002"]
        self.assertTrue(any("retired" in m for m in lock_registry(items + old, inp.registry)))
        self.assertTrue(any("active row" in m for m in lock_registry(items[1:], inp.registry)))


class TestBuild(_Case):

    def test_end_to_end_pass(self):
        tree = _Tree(self, self.t3d)
        self.assertEqual(tree.build(), 0)
        p = tree.paths
        self.assertEqual(manifest_of(p.batch).read_text(encoding="utf-8").split()[0],
                         file_sha(p.batch))
        rep = p.report.read_text(encoding="utf-8")
        self.assertIn("STATUS: PASS", rep)
        self.assertIn("T4 is complete", rep)
        for word in ("power", "gluon", "yield", "stack"):                  # A6
            self.assertNotIn(f" {word} ", rep.replace("\n", " "))
        first = p.batch.read_bytes()
        self.assertEqual(tree.build(), 0)                                    # same bytes again
        self.assertEqual(p.batch.read_bytes(), first)

    def test_a_disagreement_fails_and_writes_nothing(self):
        tree = _Tree(self, self.t3d)
        p = tree.paths
        write_atomic(p.checks("t4c_verify.jsonl"), _canon(
            [{"qid": "phy_10003", "agree": False, "codes": ["answer.mismatch"]}]))
        tree.write_manifest()
        self.assertEqual(tree.build(), 1)
        self.assertFalse(p.batch.exists())
        self.assertEqual(lock_state(p.report, "L2"), "FAIL")
        self.assertEqual(lock_state(p.report, "L8"), "FAIL")              # not run

    def test_changed_input_and_stops(self):
        tree = _Tree(self, self.t3d)
        p = tree.paths
        p.drafts("t4c_fixed.jsonl").write_bytes(p.drafts("t4c_fixed.jsonl").read_bytes() + b"\n")
        self.assertEqual(tree.build(), 1)
        self.assertEqual(lock_state(p.report, "L1"), "FAIL")
        p.checks("t4c_raw.jsonl").unlink()
        self.assertEqual(tree.build(), 2)                                    # a missing file
        techqa.SPLITS[SPLIT] = str(p.drafts("elsewhere.jsonl"))
        self.assertEqual(tree.build(), 2)                                    # split elsewhere


class TestRealSplit(unittest.TestCase):

    def test_split_registered(self):
        self.assertEqual(techqa.split_path(SPLIT), techqa.TECHQA_DIR / "drafts" / "t4_batch1.jsonl")
        self.assertEqual(techqa.SPLITS["t1_pilot"], "pilot/t1_style_pilot.jsonl")   # unchanged
        self.assertEqual(techqa.SPLITS["t3_batch1"], "drafts/t3_batch1.jsonl")     # unchanged

    def test_real_inputs(self):
        """The real files, in a temporary copy: everything but the loader, which
        needs the split at its real place (--build runs it)."""
        real = Paths()
        try:
            t3d = load_t3d()
        except Stop as exc:
            self.skipTest(str(exc))
        names = ["drafts/t3_batch1.jsonl", "drafts/t3_batch1.sha256", "drafts/t4c_fixed.jsonl",
                 "drafts/t4c_fixed.sha256", "drafts/t3b_packet.jsonl",
                 "checks/t4c_decisions.jsonl", "checks/t4a_flags.jsonl",
                 "checks/t4b_disagreements.jsonl", "checks/t4c_raw.jsonl",
                 "checks/t4c_verify.jsonl", "checks/t4c_disagreements.jsonl",
                 "checks/t4c_verify.sha256", "qid_registry.jsonl"]
        if not all((real.techqa_dir / n).exists() for n in names):
            self.skipTest("T4c's outputs are not here yet")
        tmp = Path(tempfile.mkdtemp())
        try:
            paths = Paths(techqa_dir=tmp / "techqa", out_dir=tmp / "out")
            for n in names:
                (paths.techqa_dir / n).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(real.techqa_dir / n, paths.techqa_dir / n)
            inp = read_inputs(t3d, paths, PINS)
            self.assertEqual(inp.fails, [])
            rows = assemble(t3d, inp)
            items = [it for it, _ in rows]
            self.assertEqual(len(items), 489)
            self.assertEqual(lock_gate(inp, rows), [])
            self.assertEqual(t3d.lock_mix(items, expected_mix(t3d, inp)), [])
            self.assertEqual(lock_registry(items, inp.registry), [])
            self.assertEqual(t3d.lock_d11(items, inp.target)[0], [])
            self.assertEqual(t3d.lock_split(items)[0], [])
            self.assertEqual(sha256_bytes(t3d.batch_bytes(rows)), BATCH_SHA256)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


BATCH_SHA256 = "f2269ba9b1596ca0b4695deb2056652fde34fc37f145805c2d1a2395e0f9aad1"  # sandbox build


def run_tests() -> int:
    suite = unittest.TestSuite()
    for case in (TestAssembly, TestBuild, TestRealSplit):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    n, f, e = result.testsRun, len(result.failures), len(result.errors)
    s = len(result.skipped)
    print(f"\n  {n} tests, {f} failures, {e} errors, {s} skipped")
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T4d - the first batch after T4")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--build", action="store_true", help="assemble and check the batch")
    args = ap.parse_args()
    return run_tests() if args.test else run_build()


if __name__ == "__main__":
    sys.exit(main())
