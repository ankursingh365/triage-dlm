#!/usr/bin/env python3
r"""
Phase T, step T7e - assemble v1.0's new batch
=============================================

    python scripts\stepT7e_assemble_batch.py --test     # regression tests only
    python scripts\stepT7e_assemble_batch.py --plan     # read-only: inputs and the mix
    python scripts\stepT7e_assemble_batch.py --build    # assemble and check the batch

Runs on the laptop; no GPU, no network. Reads the twenty files T7c and
T7d built - fourteen grounded (seven domains, each with its spare file), five
computed and one executed - and writes `data\techqa\drafts\t7_batch1.jsonl`, which
`src\techqa.py` registers as the split "t7_batch1" so that `data.load_records`
can read it. T4a then runs over that split.

Why a new script
----------------
Old step scripts are not edited, and T3d's assembly is written once, for T3's
batch and D4's mix. This script **imports** `scripts\stepT3d_assemble_batch.py`
and calls that file's `assemble`, `batch_bytes` and every LOCK, so A2-A6 and
L2-L9 are T3d's, not a second implementation. It refuses to start if that
file's code digest is not the pinned one.

What it sets of its own
-----------------------
1. **The inputs.** Twenty files instead of two. The six T7d files are pinned
   by sha256 - they came out byte-identical on Ankur's laptop and in Claude's
   sandbox - and every input's sha256 is printed. The fourteen grounded files are
   not pinned: T7c wrote no manifest for them, so their certification is the
   registry, which holds one row per qid with the question's and the answers'
   sha256, and L6 compares every item against it.
2. **The mix.** Section 3 of claude/stepT7-composition.md, not D4: biology 283
   grounded; chemistry, computer science, engineering, mathematics and physics
   144 grounded + 144 computed each; programming 74 grounded + 214 executed.
   2,011 items in all.
3. **The split.** "t7_batch1". `src\techqa.py` must already name it, the way
   T3d and T4d added theirs; the run stops with the two lines to add if not.

A6: the report prints qids, counts and medians. No question, no answer.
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
BATCH = "t7-batch1"                 # the registry's name for this batch (T7c, T7d)
SPLIT = "t7_batch1"                 # the loader's name for the assembled file
PREREG = "claude/stepT7-composition.md"
DECISION = ("D38, D39 (Ankur, 2026-11-12), D41 (Ankur, 2026-11-15); the mix of section 3; "
            "A2-A6 and L2-L9 of T3d")

GROUNDED_DOMAINS = ("biology", "chemistry", "cs", "engineering", "maths", "physics",
                    "programming")
SPARE_DOMAINS = GROUNDED_DOMAINS        # 81 spare-article items: 10 in six domains, 21 in biology
COMPUTED_DOMAINS = ("chemistry", "cs", "engineering", "maths", "physics")

# The six T7d files, byte-identical on Ankur's laptop (2026-11-15, 01:40-01:52
# IST) and in Claude's sandbox.
PINS: Dict[str, str] = {
    "t7d_computed_physics.jsonl":
        "4bb73061e818435aa30e530c04647e8749c3eed029c3f2d32f671502fcc73329",
    "t7d_computed_chemistry.jsonl":
        "b1f5350d54cf9b67bad70d45ce98d18ccd3147db197350b1862fe69415b09185",
    "t7d_computed_engineering.jsonl":
        "2a1e5126f526d4a971c5c23b984c7f01b2a9d3f88dff1307c02966a6c4dfd7bf",
    "t7d_computed_cs.jsonl":
        "44025641d52d31dc7f1f4200f95a295e6ec2ce214db22f49c423bad201e9c881",
    "t7d_computed_maths.jsonl":
        "fa281f72cf80abe0bc48e00d9c4a6503229cd5e7f7418649f66772ecf941a4d4",
    "t7d_executed.jsonl":
        "48a89251b1182626f2d9dbb04efad0ad0d369dbd04fc71918cea41c057d47f8d",
}

# Section 3's composition for the new batch (L3).
MIX: Dict[str, Dict[str, int]] = OrderedDict(
    (d, {"grounded": 283} if d == "biology"
     else {"grounded": 74, "executed": 214} if d == "programming"
     else {"grounded": 144, "computed": 144})
    for d in techqa.DOMAINS)
TOTAL = sum(sum(v.values()) for v in MIX.values())                   # 2,011

_lines: List[str] = []
_echo = [True]


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(what: str) -> None:
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T7e: {what}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    say(f"  report: {path}")


class Stop(RuntimeError):
    """A refusal: nothing was written."""


@dataclass(frozen=True)
class Paths:
    techqa_dir: Path = techqa.TECHQA_DIR
    out_dir: Path = config.OUT_DIR

    @property
    def drafts(self) -> Path:
        return self.techqa_dir / "drafts"

    @property
    def registry(self) -> Path:
        return self.techqa_dir / "qid_registry.jsonl"

    @property
    def packet(self) -> Path:
        return self.drafts / "t3b_packet.jsonl"

    @property
    def batch(self) -> Path:
        return self.drafts / f"{SPLIT}.jsonl"

    def grounded(self, domain: str, spare: bool = False) -> Path:
        return self.drafts / f"t7c_grounded_{domain}{'_spare' if spare else ''}.jsonl"

    def computed(self, domain: str) -> Path:
        return self.drafts / f"t7d_computed_{domain}.jsonl"

    @property
    def executed(self) -> Path:
        return self.drafts / "t7d_executed.jsonl"

    def report(self, mode: str) -> Path:
        return self.out_dir / f"stepT7e_{mode}.txt"


def input_paths(paths: Paths) -> List[Path]:
    """The twenty files, in the order the report lists them."""
    out = [paths.grounded(d) for d in GROUNDED_DOMAINS]
    out += [paths.grounded(d, spare=True) for d in SPARE_DOMAINS]
    out += [paths.computed(d) for d in COMPUTED_DOMAINS]
    out.append(paths.executed)
    return out


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")
                          .rstrip(b"\n")).hexdigest()


def check_t3d_pin() -> Optional[str]:
    path = Path(t3d.__file__)
    got = code_digest(path)
    if T3D_CODE_SHA256 in ("PIN_ME", got):
        return None
    return (f"{path.name} has code digest {got[:16]}..., the pinned one is "
            f"{T3D_CODE_SHA256[:16]}... - T3d's assembly is sealed and must not change")


def check_split_registered() -> Optional[str]:
    if techqa.SPLITS.get(SPLIT) == f"drafts/{SPLIT}.jsonl":
        return None
    return (f'src\\techqa.py does not name the split {SPLIT!r}. Add these two lines, the '
            f'way T3d and T4d added theirs, and run again:\n'
            f'      SPLITS:          "{SPLIT}": "drafts/{SPLIT}.jsonl",'
            f'          # [T7e] added 2026-11-15\n'
            f'      SPLIT_BUILDERS:  "{SPLIT}": '
            f'"scripts/stepT7e_assemble_batch.py --build",')


# ---------------------------------------------------------------------------
# Inputs (rule 1)
# ---------------------------------------------------------------------------

@dataclass
class Inputs:
    rows: List[Tuple[dict, bytes]]
    target: dict
    registry: Dict[str, dict]
    shas: "OrderedDict[str, str]" = field(default_factory=OrderedDict)
    counts: "OrderedDict[str, int]" = field(default_factory=OrderedDict)
    fails: List[str] = field(default_factory=list)


def read_inputs(paths: Paths, pins: Dict[str, str] = None) -> Inputs:
    """Every input read once, pinned where a pin exists, and its sha256 kept
    for the report. A missing file stops the run; a changed pinned file is a
    failure, and the run goes on so that the report shows the rest."""
    pins = PINS if pins is None else pins
    fails: List[str] = []
    shas: "OrderedDict[str, str]" = OrderedDict()
    counts: "OrderedDict[str, int]" = OrderedDict()
    rows: List[Tuple[dict, bytes]] = []
    missing = [p.name for p in input_paths(paths) if not p.exists()]
    if missing:
        raise Stop(f"{len(missing)} input file(s) are missing: {', '.join(missing)}")
    for path in input_paths(paths):
        shas[path.name] = digest = t3d.sha256_file(path)
        if path.name in pins and digest != pins[path.name]:
            fails.append(f"{path.name}: sha256 {digest[:16]}..., but the certified file "
                         f"has {pins[path.name][:16]}...")
        lines = t3d.item_lines(path)
        counts[path.name] = len(lines)
        rows += lines
    if not paths.registry.exists():
        raise Stop(f"{paths.registry} is missing")
    if not paths.packet.exists():
        raise Stop(f"{paths.packet} is missing")
    head = t3d.read_jsonl(paths.packet)[:1]
    if not head or head[0].get("kind") != "header" or "d11_target" not in head[0]:
        raise Stop(f"{paths.packet.name} has no header with the D11 target")
    registry = {r["qid"]: r for r in t3d.read_jsonl(paths.registry)}
    return Inputs(rows, head[0]["d11_target"], registry, shas, counts, fails)


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------

@dataclass
class Built:
    rows: List[Tuple[dict, bytes]]
    items: List[dict]
    data_bytes: bytes
    fails: "OrderedDict[str, List[str]]"
    warns: List[str]
    d11: Dict[str, dict]
    loaded: Dict[str, list]


def build(inputs: Inputs, paths: Paths, run_code: bool = True) -> Built:
    """T3d's assembly and LOCKs, with this batch's name, split and mix."""
    rows = t3d.assemble(inputs.rows, [])
    items = [it for it, _ in rows]
    data_bytes = t3d.batch_bytes(rows)
    fails: "OrderedDict[str, List[str]]" = OrderedDict()
    fails["L1"] = list(inputs.fails)
    if len(items) != TOTAL:
        fails["L1"].append(f"{len(items)} items in all, the batch plan says {TOTAL}")
    fails["L2"] = t3d.lock_items(rows, run_code=run_code)
    fails["L3"] = t3d.lock_mix(items, MIX)
    fails["L4"], warns = t3d.lock_split(items)
    fails["L5"], d11 = t3d.lock_d11(items, inputs.target)
    was_batch, t3d.BATCH = t3d.BATCH, BATCH
    try:
        fails["L6"] = t3d.lock_registry(items, inputs.registry)
    finally:
        t3d.BATCH = was_batch
    # The loader reads the split from disk, so L7-L9 run after the file exists.
    return Built(rows, items, data_bytes, fails, warns, d11, OrderedDict())


def check_loader(built: Built, paths: Paths) -> None:
    """L7-L9, once the batch file is on disk."""
    fails, loaded = t3d.lock_loader(built.items, techqa.DOMAINS, split=SPLIT)
    built.fails["L7"] = fails
    built.loaded = loaded
    built.fails["L8"] = t3d.lock_prompt(loaded) if loaded else ["the loader failed"]
    built.fails["L9"] = t3d.lock_quality(loaded) if loaded else ["the loader failed"]


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def report_inputs(inputs: Inputs) -> None:
    say("")
    say(f"  INPUTS ({len(inputs.shas)} files; the six T7d files are pinned)")
    for name, digest in inputs.shas.items():
        pin = "pinned  " if name in PINS else "registry"
        say(f"    {name:38s} {inputs.counts[name]:5d} items  {digest[:16]}...  {pin}")
    say(f"    {'total':38s} {sum(inputs.counts.values()):5d} items")


def report_mix(items: Sequence[dict]) -> None:
    say("")
    say("  MIX (section 3, L3)")
    say(f"    {'domain':12s} {'grounded':>9} {'computed':>9} {'executed':>9} {'total':>7}"
        f"   {'planned':>7}")
    for domain in [d for d in techqa.DOMAINS if d in MIX]:
        got = Counter(t3d.kind_of(it) for it in items if it["domain"] == domain)
        want = sum(MIX[domain].values())
        say(f"    {domain:12s} {got.get('grounded', 0):9d} {got.get('computed', 0):9d} "
            f"{got.get('executed', 0):9d} {sum(got.values()):7d}   {want:7d}"
            + ("" if sum(got.values()) == want else "   MISMATCH"))
    kinds = Counter(t3d.kind_of(it) for it in items)
    say(f"    {'all':12s} {kinds.get('grounded', 0):9d} {kinds.get('computed', 0):9d} "
        f"{kinds.get('executed', 0):9d} {len(items):7d}   {TOTAL:7d}")
    share = {k: 100 * v / max(1, len(items)) for k, v in kinds.items()}
    say(f"    kind mix     {share.get('grounded', 0):.1f} % grounded, "
        f"{share.get('computed', 0):.1f} % computed, {share.get('executed', 0):.1f} % "
        f"executed (the pilot's 57.1 / 35.8 / 7.2)")


def report_build(built: Built, inputs: Inputs) -> None:
    report_mix(built.items)
    was_batch, t3d.BATCH = t3d.BATCH, BATCH
    was_say, t3d.say = t3d.say, say          # T3d's tables land in this report
    try:
        t3d.describe(built.items, built.d11, inputs.target)
    finally:
        t3d.BATCH = was_batch
        t3d.say = was_say
    if built.warns:
        say("")
        say(f"  WARNINGS ({len(built.warns)}, not failures)")
        for line in built.warns[:12]:
            say(f"    {line}")
        if len(built.warns) > 12:
            say(f"    ... and {len(built.warns) - 12} more")
    say("")
    say("  LOCKS")
    names = {"L1": "inputs", "L2": "items", "L3": "mix", "L4": "split", "L5": "D11",
             "L6": "qids", "L7": "loader", "L8": "prompt", "L9": "quality"}
    was_say, t3d.say = t3d.say, say
    try:
        for key in ("L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9"):
            if key in built.fails:
                t3d.lock_line(key, names[key], built.fails[key])
    finally:
        t3d.say = was_say


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def run_plan(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    banner("plan: the inputs and the mix")
    try:
        for message in (check_t3d_pin(), check_split_registered()):
            if message:
                raise Stop(message)
        inputs = read_inputs(paths)
        report_inputs(inputs)
        items = [it for it, _ in inputs.rows]
        report_mix(items)
        fails = list(inputs.fails)
        if len(items) != TOTAL:
            fails.append(f"{len(items)} items in all, the batch plan says {TOTAL}")
        fails += t3d.lock_mix(items, MIX)
        for line in fails:
            say(f"  FAIL {line}")
        say("")
        say("  NEXT")
        say("    python scripts\\stepT7e_assemble_batch.py --build" if not fails
            else "    send this report to Claude")
        say("=" * 78)
        say("  RESULT: " + ("LOCK FAILED" if fails else "READY"))
        say("=" * 78)
        save_report(paths.report("plan"))
        return 1 if fails else 0
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        save_report(paths.report("plan"))
        return 2


def run_build(paths: Optional[Paths] = None, run_code: bool = True) -> int:
    paths = paths or Paths()
    banner(f"assemble {SPLIT} ({TOTAL} items)")
    try:
        for message in (check_t3d_pin(), check_split_registered()):
            if message:
                raise Stop(message)
        if techqa.split_path(SPLIT).resolve() != paths.batch.resolve():
            raise Stop(f'the split "{SPLIT}" points to {techqa.split_path(SPLIT)}, '
                       f'not to {paths.batch}')
        inputs = read_inputs(paths)
        report_inputs(inputs)
        built = build(inputs, paths, run_code=run_code)
        hard = [m for v in built.fails.values() for m in v]
        if hard:
            report_build(built, inputs)
            say("")
            say("  NOTHING WAS WRITTEN. Send this report to Claude.")
            say("=" * 78)
            say("  RESULT: LOCK FAILED")
            say("=" * 78)
            save_report(paths.report("build"))
            return 1
        out, digest = paths.batch, t3d.sha256_bytes(built.data_bytes)
        status = "unchanged"
        if out.is_file() and out.read_bytes() != built.data_bytes:
            raise Stop(f"{out.name} exists with other content: an input changed")
        if not out.is_file():
            out.parent.mkdir(parents=True, exist_ok=True)
            t3d.write_atomic(out, built.data_bytes)
            t3d.write_atomic(t3d.manifest_of(out),
                             f"{digest}  {out.name}\n".encode("utf-8"))
            status = "written"
        check_loader(built, paths)                     # L7-L9 read the file
        report_build(built, inputs)
        late = [m for key in ("L7", "L8", "L9") for m in built.fails.get(key, [])]
        if late:
            say("")
            say(f"  {out.name} is on disk, but the loader checks failed. "
                f"Send this report to Claude.")
            say("=" * 78)
            say("  RESULT: LOCK FAILED")
            say("=" * 78)
            save_report(paths.report("build"))
            return 1
        say("")
        say(f"  FILE  {out.name}  sha256 {digest}  ({status})")
        say(f"        manifest {t3d.manifest_of(out).name}")
        say(f"        split {SPLIT!r} loads through src\\data.py for all seven domains")
        say("")
        say("  NEXT")
        say("    python scripts\\stepT4a_auto_checks.py --check   (on this split)")
        say("=" * 78)
        say("  RESULT: ASSEMBLED")
        say("=" * 78)
        save_report(paths.report("build"))
        return 0
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        save_report(paths.report("build"))
        return 2


# ===========================================================================
# Tests
# ===========================================================================

class Tests(unittest.TestCase):

    def setUp(self):
        _echo[0] = False
        _lines.clear()
        self.addCleanup(lambda: _echo.__setitem__(0, True))

    def test_mix_adds_up_to_the_plan(self):
        self.assertEqual(TOTAL, 2011)
        self.assertEqual(sum(MIX[d].get("grounded", 0) for d in MIX), 1077)
        self.assertEqual(sum(MIX[d].get("computed", 0) for d in MIX), 720)
        self.assertEqual(sum(MIX[d].get("executed", 0) for d in MIX), 214)
        self.assertEqual(set(MIX), set(techqa.DOMAINS))

    def test_input_list_is_twenty_files(self):
        names = [p.name for p in input_paths(Paths())]
        self.assertEqual(len(names), 20)
        self.assertEqual(len(set(names)), 20)
        for d in GROUNDED_DOMAINS:
            self.assertIn(f"t7c_grounded_{d}_spare.jsonl", names)
        self.assertIn("t7c_grounded_biology_spare.jsonl", names)
        self.assertIn("t7d_executed.jsonl", names)
        self.assertEqual(sorted(n for n in names if n in PINS), sorted(PINS))

    def test_split_message_names_both_lines(self):
        was = techqa.SPLITS.pop(SPLIT, None)
        try:
            message = check_split_registered()
        finally:
            if was is not None:
                techqa.SPLITS[SPLIT] = was
        self.assertIsNotNone(message)
        self.assertIn("SPLIT_BUILDERS", message)
        self.assertIn(f'"{SPLIT}": "drafts/{SPLIT}.jsonl"', message)

    def test_missing_input_stops(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = Paths(techqa_dir=Path(tmp) / "techqa", out_dir=Path(tmp) / "out")
            paths.drafts.mkdir(parents=True)
            with self.assertRaises(Stop) as caught:
                read_inputs(paths)
            self.assertIn("missing", str(caught.exception))

    def test_a_changed_pinned_file_is_an_l1_failure(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = Paths(techqa_dir=Path(tmp) / "techqa", out_dir=Path(tmp) / "out")
            paths.drafts.mkdir(parents=True)
            for path in input_paths(paths):
                path.write_text("", encoding="utf-8")
            paths.registry.write_text("", encoding="utf-8")
            paths.packet.write_text(json.dumps(
                {"kind": "header", "d11_target": {"domain_median_band": [0.5, 0.78],
                                                  "item_cap": 1.0}}) + "\n",
                encoding="utf-8")
            inputs = read_inputs(paths)
            self.assertEqual(len(inputs.fails), len(PINS))
            self.assertTrue(all("certified file" in m for m in inputs.fails))
            self.assertEqual(sum(inputs.counts.values()), 0)

    def test_plan_fails_when_the_total_or_the_mix_is_short(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = Paths(techqa_dir=Path(tmp) / "techqa", out_dir=Path(tmp) / "out")
            paths.drafts.mkdir(parents=True)
            for path in input_paths(paths):
                path.write_text("", encoding="utf-8")
            paths.registry.write_text("", encoding="utf-8")
            paths.packet.write_text(json.dumps(
                {"kind": "header", "d11_target": {"domain_median_band": [0.5, 0.78],
                                                  "item_cap": 1.0}}) + "\n",
                encoding="utf-8")
            from unittest import mock
            with mock.patch.dict(PINS, {}, clear=True):
                self.assertEqual(run_plan(paths), 1)
            body = "\n".join(_lines)
            self.assertIn(f"the batch plan says {TOTAL}", body)
            self.assertIn("RESULT: LOCK FAILED", body)

    def test_build_checks_the_mix_and_the_total(self):
        grounded, t3c_items = t3d._fixture()
        rows = [(it, (techqa.dumps(it) + "\n").encode("utf-8"))
                for it in grounded + t3c_items]
        inputs = Inputs(rows, {"domain_median_band": [0.0, 1.0], "item_cap": 1.0},
                        {}, OrderedDict(), OrderedDict(), [])
        built = build(inputs, Paths(), run_code=False)
        self.assertTrue(any("the batch plan says" in m for m in built.fails["L1"]))
        self.assertTrue(built.fails["L3"], "T3's mix is not T7's")
        self.assertEqual(built.items, [it for it, _ in built.rows])


    def test_the_split_points_at_the_batch_file(self):
        self.assertEqual(techqa.split_path(SPLIT),
                         techqa.TECHQA_DIR / "drafts" / f"{SPLIT}.jsonl")
        self.assertIsNone(check_split_registered())

    def test_end_to_end_on_a_temporary_tree(self):
        from unittest import mock
        grounded, t3c_items = t3d._fixture()
        items = grounded + t3c_items
        mix = OrderedDict()
        for it in items:
            mix.setdefault(it["domain"], Counter())[t3d.kind_of(it)] += 1
        mix = OrderedDict((d, dict(c)) for d, c in mix.items())
        rows = [(it, (techqa.dumps(it) + "\n").encode("utf-8")) for it in items]
        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = Paths(techqa_dir=Path(tmp) / "techqa", out_dir=Path(tmp) / "out")
            paths.drafts.mkdir(parents=True)
            inputs = Inputs(rows, {"domain_median_band": [0.0, 1.0], "item_cap": 1.0},
                            {r["qid"]: dict(r, batch=BATCH)
                             for r in t3d._registry_rows(items)},
                            OrderedDict(), OrderedDict(), [])
            with mock.patch.object(sys.modules[__name__], "read_inputs",
                                   return_value=inputs), \
                 mock.patch.object(sys.modules[__name__], "MIX", mix), \
                 mock.patch.object(sys.modules[__name__], "TOTAL", len(items)), \
                 mock.patch.object(sys.modules[__name__], "check_loader",
                                   lambda built, paths: None), \
                 mock.patch.object(techqa, "SPLITS",
                                   dict(techqa.SPLITS,
                                        **{SPLIT: f"drafts/{SPLIT}.jsonl"})), \
                 mock.patch.object(techqa, "TECHQA_DIR", paths.techqa_dir):
                self.assertEqual(run_build(paths, run_code=False), 0)
                self.assertTrue(paths.batch.is_file())
                self.assertTrue(t3d.manifest_of(paths.batch).is_file())
                body = "\n".join(_lines)
                self.assertIn("(written)", body)
                self.assertIn("RESULT: ASSEMBLED", body)
                self.assertIn("THE BATCH", body)          # T3d's table, in this report
                self.assertIn("L6  qids", body)           # and T3d's LOCK lines
                self.assertEqual(run_build(paths, run_code=False), 0)
                self.assertIn("(unchanged)", "\n".join(_lines))
                paths.batch.write_bytes(b"{}\n")
                self.assertEqual(run_build(paths, run_code=False), 2)
                self.assertIn("an input changed", "\n".join(_lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--plan", action="store_true", help="read-only: inputs and the mix")
    mode.add_argument("--build", action="store_true", help="assemble and check the batch")
    args = ap.parse_args()
    if args.test:
        sys.exit(0 if unittest.main(argv=[sys.argv[0], "-v"], exit=False
                                    ).result.wasSuccessful() else 1)
    sys.exit(run_plan() if args.plan else run_build())


if __name__ == "__main__":
    main()