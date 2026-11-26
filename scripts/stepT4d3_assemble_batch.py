#!/usr/bin/env python3
r"""
Phase T, step T4d3 - the batch after T7r (D43), and T7r's adjudication
======================================================================

    python scripts\stepT4d3_assemble_batch.py --register   # name the split in src\techqa.py
    python scripts\stepT4d3_assemble_batch.py --test
    python scripts\stepT4d3_assemble_batch.py --build

Runs on the laptop; no GPU, no network. T7r revised T7's grounded items and the
verifier agreed on 239 of its 243 fixed items. This step records Claude's
adjudication of the other 4 (written below, before the build) and writes the
batch that results, `data\techqa\drafts\t4_batch3.jsonl`, the split
"t4_batch3". **Round 3 of T5 draws from this file**, and v1.0 is this file plus
what is left of t4_batch1. It changes no item.

THE ADJUDICATION OF T7r'S 4 DISAGREEMENTS (Claude, 2026-11-17; T4c's rubric)
---------------------------------------------------------------------------
Three are rewords of Claude's that singled the answer out with a fact the stored
passage does not contain, so the item is no longer answerable from its passage
(answer.not_in_passage, judge.not_supported). Reworded against the passage
alone, each has the second right answer that round 2 found; so they are dropped.
The fourth is the checker's error: "evolution functions that obey superposition"
is the definition of linear, and naming "linear" would leak the answer; it is
kept and forced into round 3.

RULES (written 2026-11-17, before the first run)
------------------------------------------------
C1  Inputs pinned: t4_batch2, T7r's fixed items and decisions, t4_batch1, T5d's
    record, the T3b packet, and the registry as T7r left it; T7r's verifier run
    must match its manifest, be made from the fixed items' requests with the
    pinned model, and its disagreements must be exactly the 4 adjudicated here.
C2  Content: t4_batch2 without T7r's 311 retired qids, plus T7r's 243 fixed
    items, without the 3 dropped here: 1,946 items. Lines copied byte for byte.
C3  Order and every lock of T3d, as at T4d2 (T3d imported, its digest pinned).
C4  Mix: t4_batch2's, minus every drop (T7r's 68 and these 3).
C5  Registry: the 3 drops get retirement marks (retired_by "T7r-adj"); without
    them the registry is byte for byte what T7r left.
C6  v1.0 = t4_batch1 without T5d's 8 originals (481) + this batch: 2,427 items,
    no shared qid.
A6 for round 3: the report prints qids and counts only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import unittest
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src import config, techqa                                       # noqa: E402

t3d = importlib.import_module("stepT3d_assemble_batch")
t4d2 = importlib.import_module("stepT4d2_assemble_batch")

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                             # pragma: no cover
        pass

T3D_CODE = "2427d1fdb000500a16536952a06ec159a4fd954c6c0b372bdbb81f907de73a5f"
T4D2_CODE = "fa6fe063ce6baca9ed01c4a4841afd2dd4a843659e49a81d1dcf37118cbd8a7c"
SPLIT = "t4_batch3"
DATE = "2026-11-17"
RETIRED_BY = "T7r-adj"
RETIRE_KEYS = ("retired_on", "retired_by", "retired_as", "replaced_by")
BATCHES = ("t7-batch1", "t4c2-fix1", "t5d-fix1", "t7r-fix1")
MODEL, REVISION = "google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"
N_BATCH, N_KEPT_T4, N_V1 = 1946, 481, 2427

PINS: Dict[str, str] = {
    "t4_batch2.jsonl": "f4bd33a623bc8bc40a963767d21923ef3d6154e72f54227276c9da7f41bf0adf",
    "t7r_fixed.jsonl": "1539b419a8f7a10ff2714daf3762a83225c5efada1fa53cfa77ee3f83cadad23",
    "t7r_decisions.jsonl": "6fa126124fd170d6a759d41f93f3b5474e667a334a908a93523400c08e63407a",
    "t4_batch1.jsonl": "f2269ba9b1596ca0b4695deb2056652fde34fc37f145805c2d1a2395e0f9aad1",
    "t5d_outcomes.jsonl": "df23ae092bcdeefe6d42f11415b20aa03e6830338ac42162830138d37a549894",
    "t3b_packet.jsonl": "5e2a86b2ab5e2b3c9793376cc3e9fafdb0c9a9d4c1a77509e6bfd766fdd06884",
    "qid_registry.jsonl": "87c98556119c7b4ad8da82eb8ab5fa4fba8df8f92a13f24f1fe2dac0fc10ca57",
    "t7r_requests": "6afe8ed83ea452f102c261d9594f8c77fed17a76ce812c6e616c069dfad3adfa",
}
BATCH_SHA256 = "0a7f2d88ea17c8a4977d6446f3b18bfb140a59e507d6558fc2c52883a898063d"

ADJUDICATION = [
    OrderedDict([("qid", "chem_10211"), ("outcome", "drop"),
                 ("codes", ["answer.not_in_passage", "judge.not_supported"]),
                 ("reason", "Claude's reword names a fact (the smell of crushed garlic) the "
                            "passage does not hold; against the passage alone, other garlic "
                            "organosulfur compounds answer it (round 2, M)")]),
    OrderedDict([("qid", "bio_10434"), ("outcome", "drop"),
                 ("codes", ["judge.not_supported"]),
                 ("reason", "Claude's reword names a role (uterine contraction) the passage "
                            "does not hold; against the passage alone, vasopressin answers it "
                            "too (round 2, M)")]),
    OrderedDict([("qid", "cs_10203"), ("outcome", "drop"),
                 ("codes", ["answer.not_in_passage", "judge.not_supported"]),
                 ("reason", "Claude's reword names the capacitor cell, which the passage does "
                            "not hold; against the passage alone, SRAM answers it too")]),
    OrderedDict([("qid", "math_10182"), ("outcome", "keep"),
                 ("codes", ["answer.not_in_passage", "judge.not_supported"]),
                 ("reason", "the checker's error: obeying superposition is the definition of a "
                            "linear evolution function, and naming 'linear' would leak the "
                            "answer; forced into round 3")]),
]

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
    pass


sha = t4d2.sha
canon_bytes = t4d2.canon_bytes
kind_of = t4d2.kind_of


def code_digest(path: Path) -> str:
    return sha(path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n"))


class Paths(t4d2.Paths):
    @property
    def batch(self) -> Path:
        return self.drafts(f"{SPLIT}.jsonl")

    @property
    def adjudication(self) -> Path:
        return self.checks("t7r_adjudication.jsonl")

    @property
    def report(self) -> Path:
        return self.out_dir / "stepT4d3_batch.txt"


# ---------------------------------------------------------------------------
# --register
# ---------------------------------------------------------------------------

REG_AFTER = ('    "t4_batch2": "drafts/t4_batch2.jsonl",',
             '    "t4_batch2": "scripts/stepT4d2_assemble_batch.py --build",')
REG_NEW = ('    "t4_batch3": "drafts/t4_batch3.jsonl",          # [T4d3] added 2026-11-17',
           '    "t4_batch3": "scripts/stepT4d3_assemble_batch.py --build",')


def register_text(src: str) -> Tuple[str, str]:
    nl = "\r\n" if "\r\n" in src else "\n"
    lines = src.replace("\r\n", "\n").split("\n")
    if all(new in lines for new in REG_NEW):
        return src, "already registered"
    if any('"t4_batch3"' in ln for ln in lines):
        raise Stop('src\\techqa.py names "t4_batch3" in another way; send the file to Claude')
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
            backup = target.with_name(target.name + ".before_t4d3")
            if not backup.exists():
                backup.write_bytes(src.encode("utf-8"))
            t3d.write_atomic(target, new.encode("utf-8"))
        print(f'  {status}: src\\techqa.py names the split "{SPLIT}"')
        return 0
    except Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------

def strip(rows: Sequence[dict]) -> List[dict]:
    out = []
    for r in rows:
        if r.get("retired_by") == RETIRED_BY:
            r = {k: v for k, v in r.items() if k not in RETIRE_KEYS}
        out.append(r)
    return out


def registry_after(before: Sequence[dict]) -> List[dict]:
    drops = {a["qid"] for a in ADJUDICATION if a["outcome"] == "drop"}
    out = []
    for r in before:
        r = dict(r)
        if r["qid"] in drops:
            r.update([("retired_on", DATE), ("retired_by", RETIRED_BY), ("retired_as", "drop"),
                      ("replaced_by", None)])
        out.append(r)
    return out


def assemble(batch2_rows, fixed_rows, decisions) -> List[Tuple[dict, bytes]]:
    gone = {d["qid"] for d in decisions if d.get("outcome") in ("fix", "drop")}
    gone |= {a["qid"] for a in ADJUDICATION if a["outcome"] == "drop"}
    base = [r for r in batch2_rows if r[0]["qid"] not in gone]
    return t3d.assemble(base, [r for r in fixed_rows if r[0]["qid"] not in gone])


def expected_mix(batch2: Sequence[dict], fixed: Sequence[dict], decisions) -> Dict[str, Dict[str, int]]:
    mix = OrderedDict((d, Counter()) for d in techqa.DOMAINS)
    for it in batch2:
        mix[it["domain"]][kind_of(it)] += 1
    by = {it["qid"]: it for it in list(batch2) + list(fixed)}
    drops = [d["qid"] for d in decisions if d.get("outcome") == "drop"]
    drops += [a["qid"] for a in ADJUDICATION if a["outcome"] == "drop"]
    for q in drops:
        mix[by[q]["domain"]][kind_of(by[q])] -= 1
    return OrderedDict((d, {k: v for k, v in m.items() if v}) for d, m in mix.items())


def lock_gate(fixed, verify_rows, dis_rows) -> List[str]:
    fails = []
    fq = {it["qid"] for it in fixed}
    vq = {r.get("qid") for r in verify_rows}
    if vq != fq:
        fails.append(f"the verifier covers {len(vq)} items, not the {len(fq)} fixed ones")
    dis = {r.get("qid") for r in verify_rows if r.get("agree") is not True}
    adj = {a["qid"] for a in ADJUDICATION}
    if dis != adj:
        fails.append(f"disagreements {sorted(dis)} are not the adjudicated {sorted(adj)}")
    if {r.get("qid") for r in dis_rows} != dis:
        fails.append("t7r_disagreements.jsonl does not list the disagreements")
    want = {a["qid"]: a["codes"] for a in ADJUDICATION}
    for r in dis_rows:
        if sorted(r.get("codes") or []) != sorted(want.get(r.get("qid"), [])):
            fails.append(f"{r.get('qid')}: the verifier's codes are not the ones adjudicated")
    return fails


def lock_registry(before, after, items) -> List[str]:
    fails = []
    if canon_bytes(strip(after)) != canon_bytes(before):
        fails.append("without T4d3's marks the registry is not what T7r left")
    reg = {r["qid"]: r for r in after}
    for it in items:
        r = reg.get(it["qid"])
        if r is None:
            fails.append(f"{it['qid']}: not in the registry")
            continue
        if r.get("batch") not in BATCHES or any(k in r for k in RETIRE_KEYS):
            fails.append(f"{it['qid']}: registry batch {r.get('batch')!r} or retired")
        if r.get("question_sha256") != t3d._sha(it["question"]) \
                or r.get("gold_sha256") != t3d._sha(it["gold_answers"]):
            fails.append(f"{it['qid']}: the registry holds a different question or answers")
    qids = {it["qid"] for it in items}
    for q, r in reg.items():
        if r.get("batch") in BATCHES and not any(k in r for k in RETIRE_KEYS) and q not in qids:
            fails.append(f"{q}: an active row of {r.get('batch')}, but not in the batch")
    return fails


# ---------------------------------------------------------------------------
# --build
# ---------------------------------------------------------------------------

def run_build(paths: Optional[Paths] = None, pins=None, batch_pin=None, run_code=True,
              loader=True) -> int:
    paths = paths or Paths()
    pins = PINS if pins is None else pins
    batch_pin = BATCH_SHA256 if batch_pin is None else batch_pin
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T4d3: T7r's adjudication and the batch after T7r")
    say(f"  {datetime.now():%Y-%m-%d %H:%M:%S}   python {sys.version.split()[0]}")
    say("=" * 78)
    try:
        if code_digest(Path(t3d.__file__)) != T3D_CODE or code_digest(Path(t4d2.__file__)) != T4D2_CODE:
            raise Stop("T3d's or T4d2's script is not the pinned one")
        if loader and techqa.SPLITS.get(SPLIT) != f"drafts/{SPLIT}.jsonl":
            raise Stop(f'src\\techqa.py does not name the split "{SPLIT}"; run --register')
        files = OrderedDict([
            ("t4_batch2.jsonl", paths.drafts("t4_batch2.jsonl")),
            ("t7r_fixed.jsonl", paths.drafts("t7r_fixed.jsonl")),
            ("t7r_decisions.jsonl", paths.checks("t7r_decisions.jsonl")),
            ("t4_batch1.jsonl", paths.drafts("t4_batch1.jsonl")),
            ("t5d_outcomes.jsonl", paths.t5d),
            ("t3b_packet.jsonl", paths.drafts("t3b_packet.jsonl")),
            ("t7r_raw.jsonl", paths.checks("t7r_raw.jsonl")),
            ("t7r_verify.jsonl", paths.checks("t7r_verify.jsonl")),
            ("t7r_disagreements.jsonl", paths.checks("t7r_disagreements.jsonl")),
            ("t7r_verify.sha256", paths.checks("t7r_verify.sha256")),
            ("qid_registry.jsonl", paths.registry)])
        missing = [str(p) for p in files.values() if not p.is_file()]
        if missing:
            raise Stop(f"missing: {', '.join(missing)}")
        fails: "OrderedDict[str, List[str]]" = OrderedDict()
        fails["L1"] = []
        shas = OrderedDict((n, sha(p.read_bytes())) for n, p in files.items())
        before_now = t3d.read_jsonl(paths.registry)
        before = strip(before_now)
        shas["qid_registry.jsonl"] = sha(canon_bytes(before))
        for n, v in shas.items():
            if n in pins and v != pins[n]:
                fails["L1"].append(f"{n}: sha256 {v[:16]}..., pinned {pins[n][:16]}...")
        listed = {ln.split()[1].split("/")[-1]: ln.split()[0] for ln in
                  files["t7r_verify.sha256"].read_text(encoding="utf-8").splitlines() if ln.strip()}
        for n in ("t7r_raw.jsonl", "t7r_verify.jsonl", "t7r_disagreements.jsonl"):
            if listed.get(n) != shas[n]:
                fails["L1"].append(f"{n} does not match t7r_verify.sha256")
        meta = t3d.read_jsonl(files["t7r_raw.jsonl"])[0].get("meta", {})
        if meta.get("requests_sha256") != pins["t7r_requests"]:
            fails["L1"].append("t7r_raw.jsonl: made from other requests than the fixed items'")
        if meta.get("model") != MODEL or meta.get("snapshot") != REVISION:
            fails["L1"].append("t7r_raw.jsonl: not the pinned verifier")
        b2_rows = t3d.item_lines(files["t4_batch2.jsonl"])
        fx_rows = t3d.item_lines(files["t7r_fixed.jsonl"])
        decisions = t3d.read_jsonl(files["t7r_decisions.jsonl"])
        target = t3d.read_jsonl(files["t3b_packet.jsonl"])[0]["d11_target"]
        b2 = [it for it, _ in b2_rows]
        fixed = [it for it, _ in fx_rows]
        fails["L2"] = lock_gate(fixed, t3d.read_jsonl(files["t7r_verify.jsonl"]),
                                t3d.read_jsonl(files["t7r_disagreements.jsonl"]))
        rows = assemble(b2_rows, fx_rows, decisions)
        items = [it for it, _ in rows]
        data = t3d.batch_bytes(rows)
        digest = sha(data)
        mix = expected_mix(b2, fixed, decisions)
        fails["L3"] = t3d.lock_items(rows, run_code=run_code)
        fails["L4"] = t3d.lock_mix(items, mix)
        fails["L5"], warns = t3d.lock_split(items)
        t5d_old = {r["qid"] for r in t3d.read_jsonl(paths.t5d) if r.get("outcome") == "fix"}
        kept = [it["qid"] for it in t3d.read_jsonl(files["t4_batch1.jsonl"]) if it["qid"] not in t5d_old]
        qids = [it["qid"] for it in items]
        if (len(kept), len(qids), len(set(kept) | set(qids))) != (N_KEPT_T4, N_BATCH, N_V1):
            fails["L5"].append(f"v1.0: {len(kept)} + {len(qids)} = {len(set(kept) | set(qids))}, "
                               f"expected {N_KEPT_T4} + {N_BATCH} = {N_V1}")
        fails["L6"], _ = t3d.lock_d11(items, target)
        after = registry_after(before)
        fails["L7"] = lock_registry(before, after, items)
        fails["L11"] = []
        if t3d.batch_bytes(assemble(b2_rows, fx_rows, decisions)) != data:
            fails["L11"].append("two assemblies differ")
        if batch_pin not in ("PIN_BATCH", digest):
            fails["L11"].append(f"the batch has sha256 {digest[:16]}..., Claude's sandbox "
                                f"built {batch_pin[:16]}...")
        out, manifest = paths.batch, t3d.manifest_of(paths.batch)
        wrote = False
        if not any(fails.values()) and loader:
            if out.is_file() and out.read_bytes() != data:
                raise Stop(f"{out.name} exists with other content")
            if not out.is_file():
                t3d.write_atomic(out, data)
                t3d.write_atomic(manifest, f"{digest}  {out.name}\n".encode("utf-8"))
                wrote = True
            f8, loaded = t3d.lock_loader(items, techqa.DOMAINS, split=SPLIT)
            fails["L8"] = f8
            fails["L9"] = t3d.lock_prompt(loaded) if loaded else ["the loader failed"]
            fails["L10"] = t3d.lock_quality(loaded) if loaded else ["the loader failed"]
            if wrote and (f8 or fails["L9"] or fails["L10"]):
                out.unlink()
                manifest.unlink()
        say("")
        say("  T7r's ADJUDICATION (4 verifier disagreements)")
        for a in ADJUDICATION:
            say(f"    {a['qid']:<12} {a['outcome']:<5} {', '.join(a['codes'])}")
        say("")
        say("  THE BATCH (grounded / computed / executed)")
        for d in techqa.DOMAINS:
            c = Counter(kind_of(it) for it in items if it["domain"] == d)
            say(f"    {d:<12} {c['grounded']:5d} {c['computed']:5d} {c['executed']:5d}")
        say(f"    all          {len(items)} items; with t4_batch1's {N_KEPT_T4}, v1.0 = "
            f"{len(set(kept) | set(qids))}")
        if warns:
            say(f"  WARNINGS: {len(warns)} (same canonical answer across items; not failures)")
        say("")
        say("  LOCKS")
        names = {"L1": "inputs", "L2": "gate", "L3": "items", "L4": "mix", "L5": "split",
                 "L6": "D11", "L7": "qids", "L8": "loader", "L9": "prompt",
                 "L10": "quality", "L11": "reproduce"}
        was, t3d.say = t3d.say, say
        try:
            for k, n in names.items():
                if k in fails:
                    t3d.lock_line(k, n, fails[k])
                else:
                    say(f"    {k:<4}{n:<11} not run")
        finally:
            t3d.say = was
        if any(fails.values()) or not loader:
            say("")
            say("  NOTHING WAS WRITTEN. Send this report to Claude." if any(fails.values())
                else "  (dry run)")
            save_report(paths.report)
            return 1 if any(fails.values()) else 0
        adj_b = canon_bytes(ADJUDICATION)
        if paths.adjudication.is_file() and paths.adjudication.read_bytes() != adj_b:
            raise Stop("t7r_adjudication.jsonl exists with other content")
        if not paths.adjudication.is_file():
            t3d.write_atomic(paths.adjudication, adj_b)
        reg_b = canon_bytes(after)
        if canon_bytes(before_now) != reg_b:
            t3d.write_atomic(paths.registry, reg_b)
        say("")
        say(f"  FILE  {out.name}  sha256 {digest}  ({'written' if wrote else 'unchanged'})")
        say(f"  REGISTRY  {len(after)} qids, 3 retired by T7r-adj")
        say("  NEXT: round 3 of T5 - Claude sends its tool.")
        say("  (A6 for round 3: no question and no answer is printed.)")
        say("=" * 78)
        say("  RESULT: ASSEMBLED")
        say("=" * 78)
        save_report(paths.report)
        return 0
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.report)
        return 2


class Tests(unittest.TestCase):

    def test_adjudication_shape(self):
        self.assertEqual(Counter(a["outcome"] for a in ADJUDICATION), {"drop": 3, "keep": 1})
        for a in ADJUDICATION:
            self.assertGreater(len(a["reason"].split()), 8)

    def test_registry_marks_and_strip(self):
        before = [{"qid": "chem_10211", "batch": "t7r-fix1"}, {"qid": "x_1", "batch": "t7-batch1"}]
        after = registry_after(before)
        self.assertEqual(after[0]["retired_by"], RETIRED_BY)
        self.assertEqual(strip(after), before)

    def test_gate(self):
        fixed = [{"qid": a["qid"]} for a in ADJUDICATION] + [{"qid": "phy_10999"}]
        ver = [{"qid": a["qid"], "agree": False} for a in ADJUDICATION] + \
              [{"qid": "phy_10999", "agree": True}]
        dis = [{"qid": a["qid"], "codes": a["codes"]} for a in ADJUDICATION]
        self.assertEqual(lock_gate(fixed, ver, dis), [])
        ver[-1]["agree"] = False
        self.assertTrue(lock_gate(fixed, ver, dis))

    def test_register(self):
        src = "S = {\r\n" + REG_AFTER[0] + "   # x\r\n}\r\nB = {\r\n" + REG_AFTER[1] + "\r\n}\r\n"
        new, st = register_text(src)
        self.assertEqual(st, "registered")
        self.assertEqual(register_text(new), (new, "already registered"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T4d3")
    mode = ap.add_mutually_exclusive_group(required=True)
    for m in ("--register", "--test", "--build"):
        mode.add_argument(m, action="store_true")
    a = ap.parse_args()
    if a.register:
        return run_register()
    if a.test:
        return 0 if unittest.main(argv=[sys.argv[0], "-v"], exit=False).result.wasSuccessful() else 1
    return run_build()


if __name__ == "__main__":
    sys.exit(main())
