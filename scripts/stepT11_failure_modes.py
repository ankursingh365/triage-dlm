#!/usr/bin/env python3
"""
Step T11 - failure modes on techqa v1.0
=======================================

    python scripts\\stepT11_failure_modes.py --test     # laptop: tests (invented items)
    python scripts\\stepT11_failure_modes.py --check    # laptop: the inputs and pins
    modal run --detach modal_app.py::run_cpu --script stepT11_failure_modes.py   # the run

Design: claude/stepT11-design.md (approved by Ankur 2026-11-18: T11.D1-D8). T11.D6 (B),
the blind hand-label round on v1.0, is a later part (T11-3) with its own
pre-registration; this script does not draw it.

WHAT IT DOES
============
Every v1.0 answer that T10's correctness table calls wrong, on both models, gets the
certified failure-mode rule's measures and mode (T11.D1). The rule, in its order:

    1. truncated                                          -> degenerate
    2. question echo (q_overlap >= e AND copy_run >= r)   -> echo
    3. gold testable AND gold ever in the trace (gate 2)  -> interleaving
    4. stable_top3 >= s AND cands_top3 <= c               -> locked_in
    5. otherwise                                          -> inconsistent

with Phase F's cuts (LLaDA s 0.26, c 3.4; Dream s 0.63, c 3.0; both e 0.75, r 6),
because T6d's transfer check held (D35). Echo and degenerate are letter X.

The method is not restated. This script imports scripts/stepT6d_mode_transfer.py
(pinned) and runs its `measure_arm` - T6d's eleven trajectory checks and its measures -
on every wrong answer. The mode is then read through src/dataset_registry.py's
`classify` (basis "transfer", T8.D5), and it must equal T6d's
`classify_calibrated(..., allow_uncalibrated=True)` on every row.

For a truncated wrong answer it also records `mode_if_complete`: the rule's mode with
its first test skipped (T11.D5). The column is descriptive. No count, cell or later
step uses it unless T13 pre-registers how.

The correctness labels are T10's (T11.D2). This script imports
scripts/stepT10_correctness.py (pinned), recomputes the frozen matcher's verdicts the
way T10 did, and requires T10's two tables to be exactly the bytes T10's own writer
gives on these inputs.

THE LOCKS (a failed LOCK writes nothing)
========================================
  1 inputs        v1.0 on its pin; T9's certificate by content; T8's answers files and
                  manifests = the certificate's; T6c's results and the pilot again
                  (T10's own checks); T10's results certified on these inputs; T10's two
                  tables = T10's writer's bytes; T6d's key and measures file (their
                  recorded sha256 prefixes), made on the pilot's frame and T6b's answers
  2 code          T10 and T6d on their pins; T6d's LOCK 1 (the rule's 25 certified
                  objects, Phase F's cuts, gate 2's constants, steps 17a, 17d, 18f and
                  23g-1 on their pins); src/dataset_registry.py on its pin, with the
                  basis "transfer" on every techqa cell of both models
  3 pilot again   on the pilot's wrong answers, every field of every row = T6d's
                  measures file (T11.D3)
  4 trajectories  T6d's eleven checks on every wrong answer: the file = T8's manifest
                  (sha256) and its path; it reads; question, seed, model, decoder,
                  shape; the reconstruction; the decoded answer = the sealed one; the
                  content count and the 64-token flag = the answers file's
  5 the tables    one row per v1.0 item per model; every wrong answer measured or
                  counted apart (empty); both classify paths agree; written once

LOCK 4 runs before LOCK 3, because the regression compares the rows LOCK 4 measures.

BLINDNESS (T11.D7)
==================
The report prints counts, codes and digests: no question, gold or answer, and no qid's
mode. T11's tables hold the rule's letters for the pilot's answers, T6d's sheet items
among them. Do not download or open them before T6d's retest is sealed (due on or
after 2026-11-25, 19:27 IST).

FILES
=====
  techqa/t11/t11_modes_<arm>.jsonl   one row per v1.0 item (techqa-t11-modes/1), written once
  techqa/t11/t11_counts.json         the counts T12 and T13 read (techqa-t11-counts/1)
  outputs/stepT11_failure_modes.txt  the report (the triage-outputs Volume)
  outputs\\stepT11_check.txt          --check's report (the laptop)
"""

import argparse
import hashlib
import importlib.util
import io
import json
import re
import sys
import tempfile
import time
import types
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
try:
    from src import config, data, features, techqa                           # noqa: E402
    from src import dataset_registry as dr                                  # noqa: E402
    from src import gold_match as gm                                        # noqa: E402
    from src import label_failure_mode as lfm                               # noqa: E402
    from src import techqa_match as tm                                      # noqa: E402
    from src import techqa_pilot as tp                                      # noqa: E402
except ImportError as exc:                                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                                    # pragma: no cover
        pass

# ===========================================================================
# T10 and T6d, imported after their pins (never restated)
# ===========================================================================

T10_SCRIPT = HERE / "stepT10_correctness.py"
T10_SHA256 = "2e3f0e191106fe2668b580713237638e4e97ff0dc15c0d83ad47d64a4975151e"
T6D_SCRIPT = HERE / "stepT6d_mode_transfer.py"
T6D_SHA256 = "317a50833ed954757688fafdf2b9205c1c8656a1cc26c021ca81fb2f6005b985"
REGISTRY_SHA256 = "349cb306f9c16ed85779dcdc4e696eee8c4452a8e5635ddfcc3b33b7bf0d9ee0"   # T8-2's


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    """A step's module, after the sha256 of its LF text."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; T11 imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"T11 must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


t10 = load_pinned("stepT10_for_t11", T10_SCRIPT, T10_SHA256)
t6d = load_pinned("stepT6d_for_t11", T6D_SCRIPT, T6D_SHA256)
t8 = t10.t8                                      # T8's module, as T10 pinned it

# ===========================================================================
# Constants
# ===========================================================================

ARMS = t10.ARMS
MATCHER_VERSION, MATCHER_DIGEST = t10.MATCHER_VERSION, t10.MATCHER_DIGEST
# T6d's build (Modal, 2026-11-10): the project records these two files by their first
# eight hex digits only (claude/stepT6-preregistration.md, the T6 log). The report
# prints both in full.
T6D_KEY_PREFIX = "68509fde"
T6D_MEASURES_PREFIX = "ee7cf6ff"
MODES_FORMAT = "techqa-t11-modes/1"
COUNTS_FORMAT = "techqa-t11-counts/1"
REPORT = "stepT11_failure_modes.txt"
CHECK_REPORT = "stepT11_check.txt"
MODES = tuple(lfm.MODES) + ("unknown",)
LETTERS = ("L", "I", "C", "X")
REQUIRED = tuple(lfm.REQUIRED)
MEASURES = ("stable_top3", "cands_top3", "q_overlap", "copy_run", "gold_testable", "gold_ever",
            "gold_round", "lenient_correct")
ROW_KEYS = (("qid", "dataset", "kind", "type", "origin", "correct", "reason", "n_content",
             "truncated", "empty") + MEASURES + ("int_untested", "mode", "letter",
                                                 "mode_if_complete"))
ORIGINS = ("T6b", "T8")
RETEST_DUE = "2026-11-25, 19:27 IST"
UPLOAD_T10 = ("modal volume put --force triage-data data\\techqa\\t10 techqa/t10",
              "modal volume put --force triage-data data\\techqa\\human\\t10\\t10_results.json "
              "techqa/t10/t10_results.json")
RUN_CMD = "modal run --detach modal_app.py::run_cpu --script stepT11_failure_modes.py"
GET_CMD = "modal volume get --force triage-outputs stepT11_failure_modes.txt ."

sha256_bytes = t6d.sha256_bytes
json_bytes = t6d.json_bytes
jsonl_bytes = t6d.jsonl_bytes
write_atomic = t6d.write_atomic
fmt = t6d.fmt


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
    say(f"  TRIAGE - TechQA - step T11: {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if not QUIET[0]:
        print(f"\nSaved to {path}")


# ===========================================================================
# Paths and pins
# ===========================================================================

@dataclass
class Paths:
    data_dir: Path = field(default_factory=lambda: config.DATA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)
    scripts_dir: Path = field(default_factory=lambda: HERE)

    @property
    def techqa_dir(self) -> Path:
        return Path(self.data_dir) / "techqa"

    @property
    def p10(self):
        return t10.Paths(techqa_dir=self.techqa_dir, out_dir=Path(self.out_dir))

    @property
    def p6d(self):
        return t6d.Paths(data_dir=Path(self.data_dir), out_dir=Path(self.out_dir),
                         scripts_dir=Path(self.scripts_dir))

    def t8_manifest(self, arm: str) -> Path:
        return t8.manifest_path(arm, self.techqa_dir / "t8")

    def t10_table(self, arm: str) -> Path:
        return self.p10.table(arm)

    @property
    def t10_results(self) -> List[Path]:
        """Where T10's results file is read: on the Volume where the upload puts it, or
        on the laptop where T10's --compare wrote it."""
        return [self.techqa_dir / "t10" / "t10_results.json",
                self.techqa_dir / "human" / "t10" / "t10_results.json"]

    @property
    def t11_dir(self) -> Path:
        return self.techqa_dir / "t11"

    def modes(self, arm: str) -> Path:
        return self.t11_dir / f"t11_modes_{arm}.jsonl"

    @property
    def counts(self) -> Path:
        return self.t11_dir / "t11_counts.json"

    def report(self, name: str) -> Path:
        return Path(self.out_dir) / name

    def rel(self, path: Path) -> str:
        return Path(path).relative_to(Path(self.data_dir)).as_posix()


@dataclass
class Pins:
    registry: Optional[str] = REGISTRY_SHA256
    key_prefix: Optional[str] = T6D_KEY_PREFIX
    measures_prefix: Optional[str] = T6D_MEASURES_PREFIX
    t6d: object = field(default_factory=lambda: t6d.Pins())


# ===========================================================================
# LOCK 2 - the code
# ===========================================================================

def check_code(paths: Paths, pins: Pins) -> Tuple[object, List[str]]:
    """T6d's LOCK 1, the registry's pin and its basis on techqa. Returns T6d's Code."""
    lines = [f"    scripts\\stepT10_correctness.py   {T10_SHA256[:16]}... = its pin (it pins "
             f"T6c {t10.T6C_SHA256[:12]}... and T8 {t10.T8_SHA256[:12]}...)",
             f"    scripts\\stepT6d_mode_transfer.py {T6D_SHA256[:16]}... = its pin"]
    try:
        code = t6d.load_code(paths.p6d, pins.t6d)
    except t6d.Stop as exc:
        raise Stop(f"T6d's code check: {exc}")
    lines += code.lines
    got = lf_sha256(Path(dr.__file__))
    if pins.registry is not None and got != pins.registry:
        raise Stop(f"src\\dataset_registry.py has sha256 {got[:16]}..., pinned "
                   f"{pins.registry[:16]}... (T8-2's registry); it must not change")
    lines.append(f"    src\\dataset_registry.py {got[:16]}... = its pin")
    off = [f"{a}/{d}" for a in ARMS for d in dr.TECHQA
           if dr.mode_rule_basis(a, d) != dr.BASIS_TRANSFER]
    if off:
        raise Stop("the mode rule's basis is not 'transfer' on " + ", ".join(off[:3])
                   + " (T8.D5, D35)")
    lines.append(f"    the rule's basis on techqa: transfer, on all {len(ARMS) * len(dr.TECHQA)} "
                 f"model x dataset cells (T8.D5)")
    return code, lines


# ===========================================================================
# LOCK 1 - the inputs
# ===========================================================================

@dataclass
class Inputs:
    items: Dict[str, dict]                          # v1.0 items by qid
    records: Dict[str, "data.QARecord"]             # the pipeline's record of each
    pilot: List[str]                                # the pilot's frame (342), sorted
    answers: Dict[str, Dict[str, dict]]             # arm -> qid -> T8's answers row
    verdicts: Dict[str, Dict[str, "tm.Verdict"]]    # arm -> qid -> the matcher's verdict
    wrong: Dict[str, List[str]]                     # arm -> sorted qids called wrong
    manifests: Dict[str, Dict[str, dict]]           # arm -> qid -> T8's manifest row
    tables: Dict[str, Dict[str, dict]]              # arm -> qid -> T10's table row
    shas: "OrderedDict[str, str]"                   # input name -> sha256
    notes: List[str] = field(default_factory=list)


def read_t10_results(paths: Paths, inp10) -> Tuple[Path, dict, str]:
    """T10's results: certified, both models passed, by the frozen matcher, on these inputs."""
    path = next((p for p in paths.t10_results if p.exists()), None)
    if path is None:
        raise Stop("t10_results.json is missing. Upload T10's results with its tables:\n      "
                   + "\n      ".join(UPLOAD_T10))
    data_ = path.read_bytes()
    try:
        doc = json.loads(data_.decode("utf-8"))
    except ValueError:
        raise Stop(f"{path.name} is not JSON")
    problems = []
    if doc.get("format") != t10.RESULTS_FORMAT:
        problems.append(f"its format is not {t10.RESULTS_FORMAT}")
    if doc.get("certified") is not True:
        problems.append("it does not certify the matcher")
    for arm in ARMS:
        if ((doc.get("arms") or {}).get(arm) or {}).get("passed") is not True:
            problems.append(f"{arm} did not pass")
    m = doc.get("matcher") or {}
    if (m.get("version"), m.get("code_digest")) != (MATCHER_VERSION, MATCHER_DIGEST):
        problems.append(f"its matcher is not {MATCHER_VERSION}")
    if dict(doc.get("inputs") or {}) != dict(inp10.shas):
        problems.append("it was computed on other inputs (v1.0, the certificate, the answers, "
                        "T6c's results or the pilot)")
    if problems:
        raise Stop(f"{path.name}: " + "; ".join(problems))
    return path, doc, sha256_bytes(data_)


def _first_difference(got: bytes, want: bytes) -> str:
    g = [json.loads(x) for x in got.decode("utf-8").splitlines() if x.strip()]
    w = [json.loads(x) for x in want.decode("utf-8").splitlines() if x.strip()]
    if not g or not w or g[0] != w[0]:
        return "its header differs"
    by_g = {r.get("qid"): r for r in g[1:]}
    for r in w[1:]:
        o = by_g.get(r["qid"])
        if o != r:
            keys = sorted(k for k in set(r) | set(o or {}) if (o or {}).get(k) != r.get(k))
            return f"first difference at {r['qid']} ({', '.join(keys) or 'the row'})"
    return "its rows differ in number or order"


def read_t10_table(paths: Paths, arm: str, inp10, results_sha: str) -> Tuple[Dict[str, dict], str]:
    """T10's correctness table = the bytes T10's own writer gives on these inputs."""
    path = paths.t10_table(arm)
    if not path.exists():
        raise Stop(f"{path.name} is missing. Upload T10's tables first:\n      "
                   + "\n      ".join(UPLOAD_T10))
    got = path.read_bytes()
    want = t10.table_bytes(inp10, arm, results_sha)
    if got != want:
        raise Stop(f"{path.name} is not the table T10 wrote from these inputs: "
                   + _first_difference(got, want))
    rows = [json.loads(x) for x in got.decode("utf-8").splitlines() if x.strip()]
    return {r["qid"]: r for r in rows[1:]}, sha256_bytes(got)


def read_t8_manifest(path: Path, arm: str, cert: dict, v1_sha: str, qids: Sequence[str],
                     pilot: Sequence[str]) -> Tuple[Dict[str, dict], str]:
    """T8's manifest for one model: the file T9's certificate names, for this v1.0."""
    path = Path(path)
    if not path.exists():
        raise Stop(f"{path.name} is missing (T8-2 wrote it on the data Volume, techqa/t8/)")
    data_ = path.read_bytes()
    sha = sha256_bytes(data_)
    want = ((cert.get("arms") or {}).get(arm) or {}).get("t8_manifest_sha256")
    if sha != want:
        raise Stop(f"{path.name} has sha256 {sha[:16]}..., not the {str(want)[:16]}... that T9 "
                   f"certified")
    doc = json.loads(data_.decode("utf-8"))
    if doc.get("format") != t8.MANIFEST_FORMAT or doc.get("arm") != arm:
        raise Stop(f"{path.name} is not T8's manifest for {arm}")
    if (doc.get("techqa_v1") or {}).get("manifest_sha256") != v1_sha:
        raise Stop(f"{path.name} was made for another techqa v1.0")
    rows = list(doc.get("items") or [])
    if [r.get("qid") for r in rows] != list(qids):
        raise Stop(f"{path.name} does not list one trajectory per v1.0 item, in order")
    in_pilot = set(pilot)
    if any(r.get("origin") != ("T6b" if r["qid"] in in_pilot else "T8") for r in rows):
        raise Stop(f"{path.name}: a row's origin is not the pilot's split (T6b / T8)")
    return {r["qid"]: r for r in rows}, sha


def assemble(paths: Paths, items: Dict[str, dict], records: Dict[str, "data.QARecord"],
             pilot: Sequence[str], v1_sha: str, split: str, retired_n: int,
             notes: Sequence[str] = (), need_manifests: bool = True) -> Inputs:
    """LOCK 1 on given items: T10's own input checks, then T10's results and tables, then
    T8's manifests."""
    if set(records) != set(items):
        raise Stop("the records are not v1.0's items")
    try:
        inp10 = t10.assemble(paths.p10, items, pilot, v1_sha, split, retired_n, notes)
        cert, _sha = t10.read_certificate(paths.p10.certificate, v1_sha, split, len(items),
                                          len(pilot), retired_n)
    except t10.Stop as exc:
        raise Stop(str(exc))
    shas = OrderedDict(inp10.shas)
    _path, _doc, results_sha = read_t10_results(paths, inp10)
    shas["t10_results.json"] = results_sha
    tables = {}
    for arm in ARMS:
        tables[arm], shas[f"t10_correct_{arm}.jsonl"] = read_t10_table(paths, arm, inp10, results_sha)
    qids = sorted(items)
    manifests: Dict[str, Dict[str, dict]] = {}
    for arm in ARMS:
        path = paths.t8_manifest(arm)
        if not need_manifests and not path.exists():
            continue
        manifests[arm], shas[f"t8_manifest_{arm}.json"] = read_t8_manifest(
            path, arm, cert, v1_sha, qids, pilot)
    wrong = {arm: sorted(q for q, v in inp10.verdicts[arm].items() if not v.correct)
             for arm in ARMS}
    return Inputs(items, dict(records), sorted(pilot), inp10.answers, inp10.verdicts, wrong,
                  manifests, tables, shas, list(notes))


def load_inputs(paths: Paths, need_manifests: bool = True) -> Inputs:
    """The real inputs: v1.0 through T8's load_v1 (with its records), the pilot's frame as
    T8 and T10 pinned it."""
    try:
        tb = t10.from_t8(t8.load_t6b)
        v1 = t10.from_t8(t8.load_v1, tb, dr.TECHQA_V1)
        try:
            s1_items = list(tp.load_s1())
            s1 = sorted(it["qid"] for it in s1_items)
        except FileNotFoundError as exc:
            raise Stop(f"t4_batch1 is missing: {exc}")
        except tp.PinError as exc:
            raise Stop(f"S1: {exc}")
        pilot = sorted(set(s1) - set(t10.RETIRED))
        if len(pilot) != t10.PILOT_N or not set(t10.RETIRED) <= set(s1):
            raise Stop(f"the pilot's frame holds {len(pilot)} items, not {t10.PILOT_N}")
        invalid = t10.from_t8(t8.read_t5c_invalid, paths.techqa_dir, s1)
        if invalid is not None and invalid != sorted(t10.RETIRED):
            raise Stop("T5c's invalid S1 items are not T5d's 8")
    except t10.Stop as exc:
        raise Stop(str(exc))
    items = {it["qid"]: it for it in v1.items}
    # Information for LOCK 3: T6d measured the pilot with t4_batch1's items, T11 with v1.0's
    batch = {it["qid"]: it for it in s1_items}
    other = [q for q in pilot if (batch[q].get("question"), batch[q].get("gold_answers"))
             != (items.get(q, {}).get("question"), items.get(q, {}).get("gold_answers"))]
    notes = list(v1.notes) + [
        f"  pilot     : {len(pilot) - len(other)} of {len(pilot)} pilot items have t4_batch1's "
        f"question and accepted forms in v1.0" + (f" (first other: {other[0]})" if other else "")]
    return assemble(paths, items, v1.records, pilot, v1.manifest_sha, str(v1.spec["split"]),
                    len(t10.RETIRED), notes=notes, need_manifests=need_manifests)


def read_t6d(paths: Paths, pins: Pins, inp: Inputs
             ) -> Tuple[Dict[str, Dict[str, dict]], "OrderedDict[str, str]"]:
    """T6d's measures file, through T6d's own readers: its key's file, on the pilot's frame
    and T6b's answers, by Phase F's cuts and the frozen matcher, one row per pilot wrong
    answer of each model."""
    p6 = paths.p6d
    try:
        key, kraw = t6d.load_key(p6)
        head, rows = t6d.load_measures(p6, key)
    except t6d.Stop as exc:
        raise Stop(f"T6d's files: {exc}")
    ksha, msha = sha256_bytes(kraw), sha256_bytes(p6.measures.read_bytes())
    if pins.key_prefix is not None and not ksha.startswith(pins.key_prefix):
        raise Stop(f"t6d_key.json has sha256 {ksha[:16]}..., not the {pins.key_prefix}... T6d's "
                   f"build wrote")
    if pins.measures_prefix is not None and not msha.startswith(pins.measures_prefix):
        raise Stop(f"t6d_measures.jsonl has sha256 {msha[:16]}..., not the "
                   f"{pins.measures_prefix}... T6d's build wrote")
    hin = head.get("inputs") or {}
    problems = []
    if hin.get("frame qids") != inp.shas.get("pilot qids"):
        problems.append("it was made on another frame than the pilot's")
    if any(hin.get(f"t6b_answers_{a}.jsonl") != t8.T6B_ANSWERS_SHA256[a] for a in ARMS):
        problems.append("it was made on other answers than T6b's sealed ones")
    if ((head.get("rule") or {}).get("cuts")) != t6d.CUTS:
        problems.append("its cuts are not Phase F's")
    m = head.get("matcher") or {}
    if (m.get("version"), m.get("code_digest")) != (MATCHER_VERSION, MATCHER_DIGEST):
        problems.append(f"its matcher is not {MATCHER_VERSION}")
    for arm in ARMS:
        want = {q for q in inp.pilot if not inp.verdicts[arm][q].correct}
        if set(rows.get(arm) or {}) != want:
            problems.append(f"its {arm} rows are not the pilot's wrong answers")
    if problems:
        raise Stop("t6d_measures.jsonl: " + "; ".join(problems))
    shas = OrderedDict([("t6d_key.json", ksha), ("t6d_measures.jsonl", msha)])
    return {arm: dict(rows[arm]) for arm in ARMS}, shas


# ===========================================================================
# LOCKs 3 and 4, and the rule: every wrong answer
# ===========================================================================

@dataclass
class ArmResult:
    arm: str
    rows: "OrderedDict[str, OrderedDict]"          # the table's rows, every v1.0 item
    fails: Dict[str, List[str]]                    # LOCK 4: check -> qids
    missing: List[str]                             # wrong answers without a measured row
    pilot_n: int = 0                               # pilot rows compared with T6d's (LOCK 3)
    pilot_diff: Dict[str, List[str]] = field(default_factory=dict)   # field -> qids
    disagree: List[str] = field(default_factory=list)                # the classify paths differ
    seconds: float = 0.0

    @property
    def lock3(self) -> bool:
        return self.pilot_n > 0 and not self.pilot_diff


_ABSENT = object()


def measure(arm: str, inp: Inputs, paths: Paths, code, tok,
            t6d_rows: Dict[str, dict]) -> ArmResult:
    """T6d's measure_arm on every wrong answer (LOCK 4), the regression against T6d's
    rows (LOCK 3), and one table row per v1.0 item."""
    t0 = time.time()
    m = t6d.measure_arm(arm, inp, paths.p6d, code, tok)
    res = ArmResult(arm, OrderedDict(), {c: list(qs) for c, qs in m.fails.items()},
                    [q for q in inp.wrong[arm] if q not in m.rows])
    for q in sorted(t6d_rows):
        res.pilot_n += 1
        got, want = m.rows.get(q), t6d_rows[q]
        if got is None:
            res.pilot_diff.setdefault("(no row)", []).append(q)
            continue
        for k in sorted(set(got) | set(want)):
            if got.get(k, _ABSENT) != want.get(k, _ABSENT):
                res.pilot_diff.setdefault(k, []).append(q)
    in_pilot = set(inp.pilot)
    for q in sorted(inp.items):
        it, ans, v = inp.items[q], inp.answers[arm][q], inp.verdicts[arm][q]
        ds = tp.dataset_of(it)
        row = OrderedDict([("qid", q), ("dataset", ds), ("kind", tp.kind_of(it)),
                           ("type", v.rule), ("origin", "T6b" if q in in_pilot else "T8"),
                           ("correct", bool(v.correct)), ("reason", v.reason),
                           ("n_content", int(ans["n_content"])),
                           ("truncated", bool(ans["truncated"])), ("empty", False)])
        for k in MEASURES + ("int_untested", "mode", "letter", "mode_if_complete"):
            row[k] = None
        mr = None if v.correct else m.rows.get(q)
        if mr is not None:
            row["empty"] = bool(mr["empty"])
            if not mr["empty"]:
                for k in MEASURES:
                    row[k] = mr[k]
                req = OrderedDict((k, mr[k]) for k in REQUIRED)
                if dr.classify(req, arm, ds) != mr["mode"]:
                    res.disagree.append(q)
                row["int_untested"] = bool(lfm.int_untested(req))
                row["mode"], row["letter"] = mr["mode"], mr["letter"]
                if mr["truncated"]:
                    row["mode_if_complete"] = dr.classify(OrderedDict(req, truncated=False), arm, ds)
        res.rows[q] = row
    res.seconds = time.time() - t0
    return res


# ===========================================================================
# LOCK 5 - the tables and the counts
# ===========================================================================

def tally(rows: Sequence[dict]) -> "OrderedDict":
    wrong = [r for r in rows if not r["correct"]]
    measured = [r for r in wrong if not r["empty"]]
    modes = Counter(r["mode"] for r in measured)
    letters = Counter(r["letter"] for r in measured if r["letter"])
    degen = Counter(r["mode_if_complete"] for r in measured if r["mode"] == "degenerate")
    return OrderedDict([
        ("items", len(rows)), ("correct", len(rows) - len(wrong)), ("wrong", len(wrong)),
        ("empty", len(wrong) - len(measured)), ("measured", len(measured)),
        ("modes", OrderedDict((x, modes.get(x, 0)) for x in MODES)),
        ("letters", OrderedDict((x, letters.get(x, 0)) for x in LETTERS)),
        ("truncated", sum(1 for r in measured if r["truncated"])),
        ("int_untested", sum(1 for r in measured if r["int_untested"])),
        ("gate2_fires", sum(1 for r in measured if r["gold_testable"] and r["gold_ever"])),
        ("lenient_correct", sum(1 for r in measured if r["lenient_correct"])),
        ("mode_if_complete", OrderedDict((x, degen.get(x, 0)) for x in MODES))])


def arm_counts(res: ArmResult) -> "OrderedDict":
    rows = list(res.rows.values())
    out = OrderedDict([("all", tally(rows))])
    out["by_dataset"] = OrderedDict((d, tally([r for r in rows if r["dataset"] == d]))
                                    for d in dr.TECHQA)
    out["by_kind"] = OrderedDict((k, tally([r for r in rows if r["kind"] == k]))
                                 for k in techqa.KINDS)
    out["by_origin"] = OrderedDict((o, tally([r for r in rows if r["origin"] == o]))
                                   for o in ORIGINS)
    # T12's EXPECTED (22c's form): per dataset, the answers with a content token, and the
    # wrong ones among them
    out["expected"] = OrderedDict((d, [c["items"] - c["empty"], c["wrong"] - c["empty"]])
                                  for d, c in out["by_dataset"].items())
    return out


def rule_doc(arm: str) -> "OrderedDict":
    return OrderedDict([
        ("entry", "src/dataset_registry.py classify(row, arm, dataset), basis transfer (T8.D5) = "
                  "label_failure_mode.classify_calibrated(row, arm, dataset, "
                  "allow_uncalibrated=True)"),
        ("cuts", t6d.CUTS[arm]),
        ("measures", "features.label_measures; q_overlap and copy_run by step 17a (llada) or "
                     "17d (dream), through T6d's measure_arm"),
        ("gate2", "gold_match M3, run 2 (18f: gold_all_rules, held_and_dropped)"),
        ("mode_if_complete", "for a truncated wrong answer only: the rule with its first test "
                             "skipped; descriptive (T11.D5)")])


def code_doc() -> "OrderedDict":
    return OrderedDict([("scripts/stepT11_failure_modes.py", lf_sha256(Path(__file__))),
                        ("scripts/stepT10_correctness.py", T10_SHA256),
                        ("scripts/stepT6d_mode_transfer.py", T6D_SHA256),
                        ("src/dataset_registry.py", lf_sha256(Path(dr.__file__)))])


def modes_bytes(inp: Inputs, res: ArmResult) -> bytes:
    head = OrderedDict([
        ("kind", "header"), ("format", MODES_FORMAT), ("arm", res.arm),
        ("rule", rule_doc(res.arm)),
        ("matcher", OrderedDict([("version", MATCHER_VERSION), ("code_digest", MATCHER_DIGEST)])),
        ("inputs", inp.shas), ("code", code_doc()), ("n", len(res.rows)),
        ("note", "T11: the rule's mode for every wrong answer of techqa v1.0, for T12-T14. "
                 "Do not open before T6d's retest is sealed (T11.D7)")])
    return jsonl_bytes([head] + [res.rows[q] for q in sorted(res.rows)])


def counts_bytes(inp: Inputs, results: Dict[str, ArmResult], tables: Dict[str, str]) -> bytes:
    return json_bytes(OrderedDict([
        ("format", COUNTS_FORMAT),
        ("note", "T11's counts: the rule's labels on techqa v1.0 (one row per item in "
                 "t11_modes_<arm>.jsonl). For T12's EXPECTED and T13's planning; L15 bars the "
                 "class shares from the paper"),
        ("matcher", OrderedDict([("version", MATCHER_VERSION), ("code_digest", MATCHER_DIGEST)])),
        ("inputs", inp.shas), ("code", code_doc()),
        ("tables", OrderedDict((f"t11_modes_{a}.jsonl", tables[a]) for a in ARMS)),
        ("arms", OrderedDict((a, arm_counts(results[a])) for a in ARMS)),
        ("certified", True)]))


# ===========================================================================
# The run (Modal) and its report
# ===========================================================================

def report_inputs(inp: Inputs) -> None:
    say("  LOCK 1 - the inputs")
    for ln in inp.notes:
        say("  " + ln)
    for name, sha in inp.shas.items():
        say(f"    {name:30} {sha}")
    say(f"    T10's results: {MATCHER_VERSION} certified on both models, on these inputs; the "
        f"two tables are the bytes T10's writer gives on them")
    if inp.manifests:
        say("    T8's manifests: the files T9's certificate names, one row per v1.0 item")
    say(f"    the pilot's frame: {len(inp.pilot)} items; v1.0: {len(inp.items)} items")
    say("    wrong answers (T10's verdicts): "
        + ", ".join(f"{a} {len(inp.wrong[a])}" for a in ARMS))


def report_lock4(results: Dict[str, ArmResult], inp: Inputs) -> bool:
    say("  LOCK 4 - every wrong answer's trajectory (T6d's eleven checks)")
    say(f"    {'check':14}" + "".join(f"{a:>14}" for a in ARMS))
    ok = True
    for c in t6d.CHECKS:
        cells = []
        for a in ARMS:
            n, bad = len(inp.wrong[a]), len(results[a].fails.get(c, []))
            ok = ok and bad == 0
            cells.append(f"{n - bad}/{n}")
        say(f"    {c:14}" + "".join(f"{x:>14}" for x in cells))
    for a in ARMS:
        r = results[a]
        for c in t6d.CHECKS:
            if r.fails.get(c):
                say(f"      FAIL {a} {c}: " + " ".join(r.fails[c][:12]))
        if r.missing:
            ok = False
            say(f"      FAIL {a}: {len(r.missing)} wrong answers have no row (first: {r.missing[0]})")
    say("    PASS" if ok else "    FAIL")
    return ok


def report_lock3(results: Dict[str, ArmResult]) -> bool:
    say("  LOCK 3 - the pilot again: every field of every row = T6d's measures file")
    ok = True
    for a in ARMS:
        r = results[a]
        bad = len({q for qs in r.pilot_diff.values() for q in qs})
        ok = ok and r.lock3
        say(f"    {a:6} {r.pilot_n - bad} of {r.pilot_n} rows identical")
        for k, qs in sorted(r.pilot_diff.items()):
            say(f"      differ on {k}: {len(qs)} rows (first: {qs[0]})")
    say("    PASS" if ok else "    FAIL")
    return ok


def _cell(c: dict) -> str:
    m = c["modes"]
    return (f"{c['items']:6d} {c['wrong']:6d} {c['empty']:6d} {m['locked_in']:6d} "
            f"{m['interleaving']:6d} {m['inconsistent']:6d} {m['echo']:6d} {m['degenerate']:6d} "
            f"{m['unknown']:6d} {str(c['int_untested']) + '/' + str(c['measured']):>10}")


def report_counts(results: Dict[str, ArmResult]) -> None:
    say("  COUNTS - the rule's labels on techqa v1.0 (for T12's EXPECTED and T13's planning;")
    say("  L15 bars the class shares from the paper)")
    head = (f"    {'':18} {'items':>6} {'wrong':>6} {'empty':>6} {'L':>6} {'I':>6} {'C':>6} "
            f"{'echo':>6} {'degen':>6} {'unk':>6} untestable")
    for a in ARMS:
        c = arm_counts(results[a])
        al = c["all"]
        say("")
        say(f"  {a.upper()}")
        say(head)
        say(f"    {'all':18} " + _cell(al))
        for group in ("by_dataset", "by_kind", "by_origin"):
            for k, cell in c[group].items():
                say(f"    {k:18} " + _cell(cell))
        mic = al["mode_if_complete"]
        n_meas = al["measured"]
        say("    letters: " + " · ".join(f"{x} {al['letters'][x]}" for x in LETTERS))
        say(f"    at the 64-token limit (wrong, measured): {al['truncated']} of {n_meas} -> "
            f"degenerate; with the first test skipped (mode_if_complete, T11.D5): "
            + ", ".join(f"{x} {mic[x]}" for x in MODES if mic[x]))
        say(f"    gate 2 fires (gold testable and ever in the trace): {al['gate2_fires']} of "
            f"{n_meas} = {fmt(al['gate2_fires'] / n_meas if n_meas else float('nan'))}")
        say(f"    untestable for interleaving (int_untested): {al['int_untested']} of {n_meas}")
        say("    lenient_correct (wrong by techqa-match/1, gate 2's matcher accepts the final "
            "answer): " + ", ".join(f"{k} {v['lenient_correct']}" for k, v in c["by_kind"].items()))
        say("    echo by kind: " + ", ".join(f"{k} {v['modes']['echo']}" for k, v in c["by_kind"].items()))
        say("    EXPECTED for T12 (answers with content, wrong among them): "
            + "; ".join(f"{d.replace('techqa_', '')} {v[0]}/{v[1]}" for d, v in c["expected"].items()))


def run_t11(paths: Optional[Paths] = None, loader: Optional[Callable] = None,
            pins: Optional[Pins] = None,
            tokenizers: Optional[Callable[[str], object]] = None) -> int:
    """T11-2: the whole step, on Modal's CPU function."""
    paths, pins = paths or Paths(), pins or Pins()
    loader = loader or load_inputs
    tokenizers = tokenizers or t6d.hf_tokenizer
    banner("failure modes on every wrong answer of v1.0 (T11-2)")
    t0 = time.time()
    rc = 1
    try:
        inp = loader(paths, True)
        t6d_rows, t6d_shas = read_t6d(paths, pins, inp)
        inp.shas.update(t6d_shas)
        report_inputs(inp)
        say(f"    T6d: its key and measures file are the ones its build wrote "
            f"({pins.key_prefix}... and {pins.measures_prefix}...), made on the pilot's frame and "
            f"T6b's answers; one row per pilot wrong answer: "
            + ", ".join(f"{a} {len(t6d_rows[a])}" for a in ARMS))
        say("    PASS")
        say("")
        code, lines = check_code(paths, pins)
        say("  LOCK 2 - the code")
        for ln in lines:
            say(ln)
        say("    PASS")
        say("")
        results: Dict[str, ArmResult] = {}
        for a in ARMS:
            results[a] = measure(a, inp, paths, code, tokenizers(a), t6d_rows[a])
        if not report_lock4(results, inp):
            raise Stop("LOCK 4 failed: a trajectory is not what T8 sealed, or does not give its "
                       "sealed answer. Nothing was written")
        say("")
        if not report_lock3(results):
            raise Stop("LOCK 3 failed: on the pilot's wrong answers the rule does not reproduce "
                       "T6d's measures file. Nothing was written")
        say("")
        say("  LOCK 5 - the tables")
        for a in ARMS:
            r = results[a]
            if r.disagree:
                raise Stop(f"{a}: dataset_registry.classify and classify_calibrated differ on "
                           f"{len(r.disagree)} rows (first: {r.disagree[0]}). Nothing was written")
            if list(r.rows) != sorted(inp.items):
                raise Stop(f"{a}: the table does not hold one row per v1.0 item")
            al = tally(list(r.rows.values()))
            if al["wrong"] != len(inp.wrong[a]) or al["measured"] + al["empty"] != al["wrong"]:
                raise Stop(f"{a}: the wrong answers are not all measured or counted apart")
        mb = OrderedDict((a, modes_bytes(inp, results[a])) for a in ARMS)
        files: "OrderedDict[Path, bytes]" = OrderedDict((paths.modes(a), mb[a]) for a in ARMS)
        files[paths.counts] = counts_bytes(inp, results, {a: sha256_bytes(mb[a]) for a in ARMS})
        problems, status = t6d.write_once(files)
        if problems:
            raise Stop("; ".join(problems) + ". Nothing was written; a table once written is "
                       "never replaced")
        for a in ARMS:
            say(f"    {a:6} {len(results[a].rows)} rows, one per v1.0 item; both classify paths "
                f"agree on every measured row ({results[a].seconds:.0f} s)")
        for path, b in files.items():
            say(f"    {sha256_bytes(b)}  {paths.rel(path)}  ({status[path]})")
        say("    PASS")
        say("")
        report_counts(results)
        rc = 0
    except Stop as exc:
        say("")
        say(f"  STOPPED - {exc}")
    say("")
    say(f"  wall clock: {(time.time() - t0) / 60:.1f} min")
    say("  A6: no question, gold or answer is printed here, and no qid's mode (T11.D7).")
    say("=" * 78)
    if rc == 0:
        say("  RESULT: PASS - every wrong answer of both models has the rule's mode; the tables")
        say("  are written. Send this report. Do NOT download or open techqa/t11/ before T6d's")
        say(f"  retest is sealed (due on or after {RETEST_DUE}).")
    else:
        say("  RESULT: FAIL - nothing was written. Send this report to Claude.")
    say("=" * 78)
    save_report(paths.report(REPORT))
    return rc


def run_check(paths: Optional[Paths] = None, loader: Optional[Callable] = None,
              pins: Optional[Pins] = None) -> int:
    """The laptop's pre-flight: the code, v1.0, T10's files, and T6d's if they are here."""
    paths, pins = paths or Paths(), pins or Pins()
    loader = loader or load_inputs
    banner("--check, the inputs before Modal")
    stopped = False
    try:
        inp = loader(paths, False)
        report_inputs(inp)
        if len(inp.manifests) < len(ARMS):
            say("    T8's manifests are not on this laptop: the Modal run checks them on the Volume")
        if paths.p6d.key.exists() and paths.p6d.measures.exists():
            t6d_rows, shas = read_t6d(paths, pins, inp)
            say(f"    T6d: key {shas['t6d_key.json'][:16]}..., measures "
                f"{shas['t6d_measures.jsonl'][:16]}... = the files its build wrote; one row per "
                f"pilot wrong answer: " + ", ".join(f"{a} {len(t6d_rows[a])}" for a in ARMS))
        else:
            say("    T6d's key and measures file are not on this laptop: the Modal run reads them "
                "on the Volume")
        say("    PASS")
        say("")
        _code, lines = check_code(paths, pins)
        say("  LOCK 2 - the code")
        for ln in lines:
            say(ln)
        say("    PASS")
    except Stop as exc:
        say("")
        say(f"  STOPPED - {exc}")
        stopped = True
    say("")
    say("=" * 78)
    if stopped:
        say("  T11 run : NOT READY - send this report to Claude")
    else:
        say("  T11 run : READY")
        say("  1. If not done yet, upload T10's tables and its results file:")
        for c in UPLOAD_T10:
            say("       " + c)
        say("  2. The run (CPU, about 10-30 min):")
        say("       " + RUN_CMD)
        say("  3. When it has finished, the report only:")
        say("       " + GET_CMD)
    say("=" * 78)
    save_report(paths.report(CHECK_REPORT))
    return 1 if stopped else 0


# ===========================================================================
# Tests - invented items, stand-in trajectories (no techqa item is read)
# ===========================================================================

SECRETS = ("SECRETQ", "SECRETA", "SECRETB", "SECRETN", "Zorbium", "zorbium", "Quuxome", "TITLE-")
SCENARIOS = ("correct", "locked", "inter", "incons", "echo", "degen", "empty", "lenient",
             "degen_incons", "correct", "locked", "incons", "correct")
EXPECT = {"locked": "locked_in", "inter": "interleaving", "incons": "inconsistent",
          "echo": "echo", "degen": "degenerate", "degen_incons": "degenerate"}


def _items11() -> List[dict]:
    out = []
    for i in range(6):
        out.append(t6d._term(f"phy_{71001 + i}", "physics",
                             f"SECRETQ phy {i} which invented quantity glows under pressure?",
                             [f"Zorbium{i}x", f"zorbium {i} x"]))
        out.append(t6d._term(f"bio_{71001 + i}", "biology",
                             f"SECRETQ bio {i} which invented organelle stores light?",
                             [f"Quuxome{i}z"]))
        out.append(t6d._num(f"phy_{81001 + i}", "physics",
                            f"SECRETQ num {i} what energy in kJ does the invented engine use?",
                            f"{12 + i}.5", "kJ", 0.05))
        out.append(t6d._code(f"prog_{91001 + i}",
                             f"SECRETQ code {i} what does the invented program print?",
                             f"[{i}, 4, 9]" if i % 2 == 0 else f"[{i}]"))
    return out


def _traj(arm: str, it: dict, sc: str):
    if sc == "degen_incons":                     # truncated, and inconsistent before it
        alts = [(0, 9, "qqqq rrrr SECRETB " * 4), (10, 19, "ssss tttt SECRETB " * 4),
                (20, 29, "uuuu vvvv SECRETB " * 4), (30, 39, "wwww yyyy SECRETB " * 4)]
        return t6d.make_traj(arm, it["qid"], it["question"], ("SECRETA on and on " * 5)[:64],
                             phases=alts)
    return t6d.scenario_traj(arm, it, sc)


class _World:
    """A temporary data folder: invented v1.0 items and their trajectories, T8-format
    answers files and manifests, a T9-format certificate, T6c's results, T10's tables and
    results written by T10's own flow, and T6d's key and measures file written by T6d's
    own code on the pilot's wrong answers."""

    V1_SHA = "1" * 64
    SPLIT = "v1.0"
    RETIRED_N = 2

    def __init__(self, case: unittest.TestCase):
        self.tmp = tempfile.TemporaryDirectory()
        case.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paths = Paths(data_dir=root / "data", out_dir=root / "outputs", scripts_dir=HERE)
        self.items = {it["qid"]: it for it in _items11()}
        self.qids = sorted(self.items)
        self.pilot = sorted(q for q in self.qids if q[-1] in "12")    # 8 of the 24
        self.records = {}
        for q, it in self.items.items():
            rec = data._norm_techqa(it)
            rec.split = self.SPLIT
            self.records[q] = rec
        self.tok = t6d.StubTokenizer()
        self.scenario: Dict[Tuple[str, str], str] = {}
        roots = {k: self.paths.data_dir / Path(v).relative_to(config.DATA_DIR)
                 for k, v in tp.TRAJ_ROOTS.items()}
        self.answer_sha, self.manifest_sha = {}, {}
        self.answers: Dict[str, Dict[str, dict]] = {}
        self.manifests: Dict[str, Dict[str, dict]] = {}
        for a, arm in enumerate(ARMS):
            body, man = [], []
            for j, q in enumerate(self.qids):
                it = self.items[q]
                sc = SCENARIOS[(j + 3 * a) % len(SCENARIOS)]
                if sc == "lenient" and (tm.rule_of(it) != "term" or len(it["gold_answers"]) < 2):
                    sc = "inter"                     # only a two-word term alias can be reversed
                self.scenario[(arm, q)] = sc
                traj = _traj(arm, it, sc)
                path = tp.traj_path(arm, it, roots)
                traj.save(path)
                lab = features.label_measures(traj)
                body.append({"qid": q, "dataset": tp.dataset_of(it), "arm": arm,
                             "answer": gm.final_answer(traj.final_ids, self.tok),
                             "n_content": int(lab.get("n_content", 0)),
                             "truncated": bool(lab.get("truncated", False))})
                man.append({"qid": q, "dataset": tp.dataset_of(it),
                            "question_sha256": tp.question_sha256(it["question"].strip()),
                            "prompt_sha256": "x",
                            "file": tp.traj_path(arm, it).relative_to(config.DATA_DIR).as_posix(),
                            "npz_sha256": sha256_bytes(path.read_bytes()), "seed": tp.seed_for(q),
                            "elapsed_s": 0.01, "origin": "T6b" if q in self.pilot else "T8"})
            head = {"format": t8.ANSWERS_FORMAT, "arm": arm, "n": len(body),
                    "techqa_v1_manifest_sha256": self.V1_SHA, "note": "x"}
            ab = ("\n".join(json.dumps(r, ensure_ascii=False) for r in [head] + body)
                  + "\n").encode("utf-8")
            write_atomic(self.paths.p10.answers(arm), ab)
            self.answer_sha[arm] = sha256_bytes(ab)
            doc = {"format": t8.MANIFEST_FORMAT, "arm": arm,
                   "techqa_v1": {"split": self.SPLIT, "manifest": "v1.0/MANIFEST.sha256",
                                 "manifest_sha256": self.V1_SHA, "total": len(self.qids)},
                   "items": man}
            mb = (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
            write_atomic(self.paths.t8_manifest(arm), mb)
            self.manifest_sha[arm] = sha256_bytes(mb)
            self.answers[arm] = {r["qid"]: r for r in body}
            self.manifests[arm] = {r["qid"]: r for r in man}
        self.verdicts = {arm: {q: tm.match(self.items[q], self.answers[arm][q]["answer"])
                               for q in self.qids} for arm in ARMS}
        self.write_certificate()
        self.write_t6c()
        self.run_t10()
        self.write_t6d()

    # -- the earlier steps' files ------------------------------------------------
    def write_certificate(self) -> None:
        n, p = len(self.qids), len(self.pilot)
        doc = OrderedDict([
            ("format", t10.CERT_FORMAT),
            ("techqa_v1", {"split": self.SPLIT, "manifest_sha256": self.V1_SHA, "total": n}),
            ("arms", {a: {"t8_manifest_sha256": self.manifest_sha[a],
                          "t8_answers_sha256": self.answer_sha[a], "trajectories": n,
                          "origin": {"T6b": p, "T8": n - p},
                          "pilot_retired_unchanged": self.RETIRED_N} for a in ARMS}),
            ("checks", list(t10.T9_CHECKS)),
            ("code", {"scripts/stepT9_reconstruction_lock.py": t10.T9_SHA256,
                      "scripts/stepT8_generate.py": t10.T8_SHA256, "src/logging_patch.py": "3" * 64}),
            ("note", "x")])
        write_atomic(self.paths.p10.certificate, json_bytes(doc))

    def write_t6c(self) -> None:
        arms = {}
        for arm in ARMS:
            sizes = t10.stratum_sizes({q: self.verdicts[arm][q] for q in self.pilot}, self.pilot)
            arms[arm] = {"frame": len(self.pilot),
                         "strata": {h: {"N": n, "k": n} for h, n in sizes.items()}}
        doc = {"format": t10.t6c.RESULTS_FORMAT, "certified": True,
               "matcher": {"version": MATCHER_VERSION, "code_digest": MATCHER_DIGEST},
               "inputs": {f"t6b_answers_{a}.jsonl": t8.T6B_ANSWERS_SHA256[a] for a in ARMS},
               "arms": arms}
        write_atomic(self.paths.p10.t6c_results, json_bytes(doc))

    def loader10(self, p10):
        return t10.assemble(p10, self.items, self.pilot, self.V1_SHA, self.SPLIT, self.RETIRED_N,
                            notes=["  v1.0      : invented"])

    def run_t10(self) -> None:
        """T10's own flow: the sheet, marks that agree with every verdict, the seal, the
        comparison; then the upload of its results beside its tables."""
        p10 = self.paths.p10
        base = OrderedDict([(("term", "correct"), 1), (("term", "wrong"), 1),
                            (("number", "correct"), 1), (("number", "wrong"), 1),
                            (("code", "correct"), 1), (("code", "wrong"), 1)])
        t10.QUIET[0] = True
        try:
            assert t10.run_sheet(paths=p10, loader=self.loader10, base=base) == 0
            key = json.loads(p10.key.read_text(encoding="utf-8"))
            verdict = {r["n"]: r["verdict"] for r in key["items"]}
            out = []
            for ln in p10.file(t10.MARKS_NAME).read_text(encoding="utf-8").split("\n"):
                m = re.match(r"^(\d{3}) \|", ln)
                if m:
                    n = m.group(1)
                    ln = f"{n} | mark: {'c' if verdict[n] == 'correct' else 'w'} | note: SECRETN"
                out.append(ln)
            write_atomic(p10.returned, "\n".join(out).encode("utf-8"))
            assert t10.run_check(paths=p10) == 0
            assert t10.run_seal(paths=p10) == 0
            assert t10.run_compare(paths=p10, loader=self.loader10, base=base, draws=60) == 0
        finally:
            t10.QUIET[0] = False
        write_atomic(self.paths.t10_results[0], p10.results.read_bytes())

    def write_t6d(self, change: Optional[Callable[[Dict[str, Dict[str, dict]]], None]] = None
                  ) -> None:
        """T6d's measures file and key, by T6d's own measure_arm on the pilot's wrong answers."""
        p6 = self.paths.p6d
        code = t6d.load_code(p6, t6d.Pins())
        ns = types.SimpleNamespace(
            items=self.items, records=self.records, manifests=self.manifests,
            answers=self.answers, verdicts=self.verdicts,
            wrong={a: sorted(q for q in self.pilot if not self.verdicts[a][q].correct) for a in ARMS})
        rows = {a: t6d.measure_arm(a, ns, p6, code, self.tok).rows for a in ARMS}
        if change:
            change(rows)
        shas = OrderedDict([("t4_batch1.jsonl", "x"), ("S1 qids", "x"), ("t5c_items.jsonl", "x"),
                            ("frame qids", tp.qids_digest(self.pilot))]
                           + [(f"t6b_answers_{a}.jsonl", t8.T6B_ANSWERS_SHA256[a]) for a in ARMS]
                           + [("matcher code digest", MATCHER_DIGEST)])
        mb = t6d.measures_bytes(shas, rows)
        write_atomic(p6.measures, mb)
        kb = json_bytes(OrderedDict([("format", t6d.KEY_FORMAT), ("measures_sha256", sha256_bytes(mb))]))
        write_atomic(p6.key, kb)
        self.pins = Pins(key_prefix=sha256_bytes(kb)[:8], measures_prefix=sha256_bytes(mb)[:8])

    # -- running T11 ------------------------------------------------------------
    def loader(self, paths: Paths, need_manifests: bool = True) -> Inputs:
        return assemble(paths, self.items, self.records, self.pilot, self.V1_SHA, self.SPLIT,
                        self.RETIRED_N, notes=["  v1.0      : invented"],
                        need_manifests=need_manifests)

    def run(self, **kw) -> int:
        QUIET[0] = True
        try:
            return run_t11(paths=self.paths, loader=self.loader,
                           pins=kw.pop("pins", self.pins),
                           tokenizers=lambda arm: t6d.StubTokenizer(), **kw)
        finally:
            QUIET[0] = False

    def check(self, **kw) -> int:
        QUIET[0] = True
        try:
            return run_check(paths=self.paths, loader=self.loader,
                             pins=kw.pop("pins", self.pins), **kw)
        finally:
            QUIET[0] = False

    def report(self, name: str = REPORT) -> str:
        return self.paths.report(name).read_text(encoding="utf-8")

    def table(self, arm: str) -> List[dict]:
        return [json.loads(x) for x in self.paths.modes(arm).read_text(encoding="utf-8").splitlines()]

    def outputs(self) -> Dict[str, bytes]:
        return {p.name: p.read_bytes() for p in sorted(self.paths.t11_dir.glob("*"))} \
            if self.paths.t11_dir.exists() else {}


class TestPins(unittest.TestCase):

    def test_pins_and_basis(self):
        self.assertEqual(lf_sha256(T10_SCRIPT), T10_SHA256)
        self.assertEqual(lf_sha256(T6D_SCRIPT), T6D_SHA256)
        self.assertEqual(lf_sha256(Path(dr.__file__)), REGISTRY_SHA256)
        self.assertEqual(t6d.rule_problems(), [])
        self.assertEqual(t6d.CUTS, lfm.CUTS)
        _code, lines = check_code(Paths(), Pins())
        text = "\n".join(lines)
        self.assertIn("transfer, on all 14 model x dataset cells", text)
        self.assertIn("label_failure_mode 8 objects", text)

    def test_code_lock_catches_changes(self):
        with mock.patch.object(dr, "mode_rule_basis", lambda a, d: dr.BASIS_NONE):
            with self.assertRaisesRegex(Stop, "basis is not 'transfer'"):
                check_code(Paths(), Pins())
        with self.assertRaisesRegex(Stop, "dataset_registry.py has sha256"):
            check_code(Paths(), Pins(registry="0" * 64))
        with mock.patch.dict(lfm.CUTS["dream"], {"c_cut": 3.1}):
            with self.assertRaisesRegex(Stop, "T6d's code check"):
                check_code(Paths(), Pins())


class TestReaders(unittest.TestCase):

    def test_t8_manifest_checks(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t8_manifest_llada.json"
            rows = [{"qid": "a", "origin": "T6b"}, {"qid": "b", "origin": "T8"}]
            doc = {"format": t8.MANIFEST_FORMAT, "arm": "llada",
                   "techqa_v1": {"manifest_sha256": "v"}, "items": rows}

            def put(x):
                b = (json.dumps(x) + "\n").encode("utf-8")
                path.write_bytes(b)
                return {"arms": {"llada": {"t8_manifest_sha256": sha256_bytes(b)}}}

            cert = put(doc)
            got, _sha = read_t8_manifest(path, "llada", cert, "v", ["a", "b"], ["a"])
            self.assertEqual(sorted(got), ["a", "b"])
            with self.assertRaisesRegex(Stop, "not the"):
                read_t8_manifest(path, "llada", {"arms": {}}, "v", ["a", "b"], ["a"])
            for change, msg in ((lambda x: x.update(format="other"), "not T8's manifest"),
                                (lambda x: x.update(arm="dream"), "not T8's manifest"),
                                (lambda x: x.update(techqa_v1={"manifest_sha256": "w"}), "another"),
                                (lambda x: x.update(items=rows[::-1]), "in order"),
                                (lambda x: x.update(items=[dict(rows[0], origin="T8"), rows[1]]),
                                 "origin")):
                bad = json.loads(json.dumps(doc))
                change(bad)
                c = put(bad)
                with self.assertRaisesRegex(Stop, msg):
                    read_t8_manifest(path, "llada", c, "v", ["a", "b"], ["a"])
            path.unlink()
            with self.assertRaisesRegex(Stop, "missing"):
                read_t8_manifest(path, "llada", cert, "v", ["a", "b"], ["a"])


class TestFlow(unittest.TestCase):

    def test_pass_and_tables(self):
        w = _World(self)
        self.assertEqual(w.run(), 0, w.report())
        rep = w.report()
        self.assertIn("RESULT: PASS", rep)
        for s in SECRETS:
            self.assertNotIn(s, rep)
        out = w.outputs()
        self.assertEqual(sorted(out), ["t11_counts.json", "t11_modes_dream.jsonl",
                                       "t11_modes_llada.jsonl"])
        for name, b in out.items():
            for s in SECRETS:
                self.assertNotIn(s.encode(), b, name)
        seen = Counter()
        for arm in ARMS:
            rows = w.table(arm)
            head, body = rows[0], rows[1:]
            self.assertEqual((head["format"], head["arm"], head["n"]), (MODES_FORMAT, arm, 24))
            self.assertEqual([r["qid"] for r in body], w.qids)
            self.assertEqual(head["rule"]["cuts"], lfm.CUTS[arm])
            for r in body:
                self.assertEqual(tuple(r), ROW_KEYS)
                sc = w.scenario[(arm, r["qid"])]
                v = w.verdicts[arm][r["qid"]]
                self.assertEqual(r["correct"], bool(v.correct))
                self.assertEqual(r["origin"], "T6b" if r["qid"] in w.pilot else "T8")
                if r["correct"]:
                    self.assertEqual(sc, "correct")
                    self.assertTrue(all(r[k] is None for k in MEASURES + ("mode", "letter",
                                                                          "mode_if_complete",
                                                                          "int_untested")))
                    continue
                if sc == "empty":
                    self.assertTrue(r["empty"])
                    self.assertIsNone(r["mode"])
                    seen["empty"] += 1
                    continue
                self.assertFalse(r["empty"])
                if sc == "inter" and not r["gold_testable"]:      # gate 2 cannot test it
                    self.assertIn(r["mode"], ("locked_in", "inconsistent"))
                elif sc in EXPECT:
                    self.assertEqual(r["mode"], EXPECT[sc], (arm, r["qid"], sc))
                    seen[sc] += 1
                self.assertEqual(r["letter"], lfm.MODE_TO_LETTER[r["mode"]])
                self.assertEqual(r["int_untested"], not r["gold_testable"])
                if sc == "degen":
                    self.assertEqual(r["mode_if_complete"], "locked_in")
                elif sc == "degen_incons":
                    self.assertEqual(r["mode_if_complete"], "inconsistent")
                else:
                    self.assertIsNone(r["mode_if_complete"])
                if sc == "lenient":
                    self.assertTrue(r["lenient_correct"])
                    seen["lenient"] += 1
                if r["qid"].startswith("prog_") and r["qid"][-1] in "246":   # gold "[1]", "[3]", "[5]"
                    self.assertTrue(r["int_untested"])
                    seen["untested"] += 1
        for sc in ("locked", "inter", "incons", "echo", "degen", "degen_incons", "empty",
                   "lenient", "untested"):
            self.assertGreater(seen[sc], 0, sc)
        counts = json.loads(out["t11_counts.json"].decode("utf-8"))
        self.assertTrue(counts["certified"])
        for arm in ARMS:
            c = counts["arms"][arm]
            al = c["all"]
            self.assertEqual(al["wrong"], sum(1 for q in w.qids if not w.verdicts[arm][q].correct))
            self.assertEqual(al["measured"] + al["empty"], al["wrong"])
            self.assertEqual(sum(al["modes"].values()), al["measured"])
            self.assertEqual(sum(al["letters"].values()), al["measured"] - al["modes"]["unknown"])
            for group in ("by_dataset", "by_kind", "by_origin"):
                self.assertEqual(sum(x["wrong"] for x in c[group].values()), al["wrong"], group)
                self.assertEqual(sum(x["items"] for x in c[group].values()), 24, group)
            self.assertEqual(sum(al["mode_if_complete"].values()), al["modes"]["degenerate"])
            for d, (n, k) in c["expected"].items():
                cell = c["by_dataset"][d]
                self.assertEqual((n, k), (cell["items"] - cell["empty"], cell["wrong"] - cell["empty"]))
            self.assertEqual(counts["tables"][f"t11_modes_{arm}.jsonl"],
                             sha256_bytes(out[f"t11_modes_{arm}.jsonl"]))
            meas = [r for r in w.table(arm)[1:] if not r["correct"] and not r["empty"]]
            for key, test in (("gate2_fires", lambda r: r["gold_testable"] and r["gold_ever"]),
                              ("lenient_correct", lambda r: r["lenient_correct"]),
                              ("int_untested", lambda r: r["int_untested"]),
                              ("truncated", lambda r: r["truncated"])):
                self.assertEqual(al[key], sum(1 for r in meas if test(r)), (arm, key))
        for key in ("gate2_fires", "lenient_correct", "int_untested", "truncated"):
            self.assertGreater(counts["arms"]["llada"]["all"][key], 0, key)
        self.assertIn("LOCK 3 - the pilot again", rep)
        n_pilot = sum(1 for q in w.pilot if not w.verdicts["llada"][q].correct)
        self.assertIn(f"llada  {n_pilot} of {n_pilot} rows identical", rep)
        # a rerun reproduces every byte and replaces nothing
        self.assertEqual(w.run(), 0, w.report())
        self.assertEqual(w.outputs(), out)
        self.assertIn("(unchanged)", w.report())

    def test_lock3_catches_a_changed_t6d_row(self):
        w = _World(self)

        def change(rows):
            q = sorted(rows["dream"])[0]
            rows["dream"][q]["copy_run"] = (rows["dream"][q]["copy_run"] or 0) + 1
        w.write_t6d(change)
        self.assertNotEqual(w.run(), 0)
        rep = w.report()
        self.assertIn("LOCK 3 failed", rep)
        self.assertIn("differ on copy_run: 1 rows", rep)
        self.assertEqual(w.outputs(), {})

    def test_lock4_catches_a_changed_trajectory(self):
        w = _World(self)
        q = next(q for q in w.qids if q not in w.pilot and not w.verdicts["llada"][q].correct
                 and w.scenario[("llada", q)] == "locked")
        it = w.items[q]
        path = w.paths.data_dir / w.manifests["llada"][q]["file"]
        t6d.scenario_traj("llada", it, "incons").save(path)
        self.assertNotEqual(w.run(), 0)
        rep = w.report()
        self.assertIn("LOCK 4 failed", rep)
        self.assertIn(f"FAIL llada file: {q}", rep)
        self.assertEqual(w.outputs(), {})

    def test_classify_paths_must_agree(self):
        w = _World(self)
        real = dr.classify

        def other(row, arm, dataset):
            mode = real(row, arm, dataset)
            return "inconsistent" if mode == "locked_in" and arm == "dream" else mode
        with mock.patch.object(dr, "classify", other):
            self.assertNotEqual(w.run(), 0)
        self.assertIn("dream: dataset_registry.classify and classify_calibrated differ", w.report())
        self.assertEqual(w.outputs(), {})

    def test_written_once(self):
        w = _World(self)
        write_atomic(w.paths.counts, b"{}\n")
        self.assertNotEqual(w.run(), 0)
        self.assertIn("already exists with DIFFERENT content", w.report())
        self.assertEqual(sorted(w.outputs()), ["t11_counts.json"])

    def test_t10_files(self):
        w = _World(self)
        table = w.paths.t10_table("dream")
        good = table.read_bytes()
        lines = good.decode("utf-8").splitlines()
        row = json.loads(lines[3])
        row["correct"] = not row["correct"]
        lines[3] = json.dumps(row, ensure_ascii=False)
        write_atomic(table, ("\n".join(lines) + "\n").encode("utf-8"))
        self.assertNotEqual(w.run(), 0)
        self.assertIn(f"is not the table T10 wrote from these inputs: first difference at "
                      f"{row['qid']} (correct)", w.report())
        write_atomic(table, good)
        res = w.paths.t10_results[0]
        good_res = res.read_bytes()
        for change, msg in ((lambda d: d.update(certified=False), "does not certify"),
                            (lambda d: d["arms"]["llada"].update(passed=False), "llada did not pass"),
                            (lambda d: d.update(matcher={"version": "x"}), "its matcher"),
                            (lambda d: d["inputs"].update({"frame qids": "x"}), "other inputs"),
                            (lambda d: d.update(format="x"), "its format")):
            doc = json.loads(good_res.decode("utf-8"))
            change(doc)
            write_atomic(res, json_bytes(doc))
            self.assertNotEqual(w.run(), 0)
            self.assertIn(msg, w.report())
        self.assertEqual(w.outputs(), {})
        write_atomic(res, good_res)
        table.unlink()
        self.assertNotEqual(w.run(), 0)
        self.assertIn("t10_correct_dream.jsonl is missing. Upload T10's tables first", w.report())
        write_atomic(table, good)
        res.unlink()                                  # the laptop: T10's own copy in human\t10
        self.assertEqual(w.run(), 0, w.report())
        w.paths.t10_results[1].unlink()
        self.assertNotEqual(w.run(), 0)
        self.assertIn("t10_results.json is missing", w.report())

    def test_t6d_files(self):
        w = _World(self)
        good = w.pins
        for pins, msg in ((Pins(key_prefix="00000000", measures_prefix=good.measures_prefix),
                           "t6d_key.json has sha256"),
                          (Pins(key_prefix=good.key_prefix, measures_prefix="00000000"),
                           "t6d_measures.jsonl has sha256")):
            self.assertNotEqual(w.run(pins=pins), 0)
            self.assertIn(msg, w.report())
        p6 = w.paths.p6d
        raw = p6.measures.read_bytes()
        write_atomic(p6.measures, raw + b"\n")
        self.assertNotEqual(w.run(), 0)
        self.assertIn("not the file the key was built with", w.report())
        lines = raw.decode("utf-8").splitlines()
        for change, msg in ((lambda h: h["inputs"].update({"frame qids": "x"}), "another frame"),
                            (lambda h: h["inputs"].update({"t6b_answers_dream.jsonl": "x"}),
                             "other answers"),
                            (lambda h: h["rule"]["cuts"]["llada"].update(s_cut=0.3), "cuts"),
                            (lambda h: h["matcher"].update(code_digest="x"), "its matcher")):
            head = json.loads(lines[0])
            change(head)
            mb = ("\n".join([json.dumps(head, ensure_ascii=False)] + lines[1:]) + "\n").encode("utf-8")
            write_atomic(p6.measures, mb)
            write_atomic(p6.key, json_bytes(OrderedDict([("format", t6d.KEY_FORMAT),
                                                         ("measures_sha256", sha256_bytes(mb))])))
            self.assertNotEqual(w.run(pins=Pins(key_prefix=None, measures_prefix=None)), 0)
            self.assertIn(msg, w.report())
        w.write_t6d(lambda rows: rows["llada"].pop(sorted(rows["llada"])[0]))
        self.assertNotEqual(w.run(), 0)
        self.assertIn("its llada rows are not the pilot's wrong answers", w.report())
        self.assertEqual(w.outputs(), {})

    def test_missing_manifest_stops_the_run(self):
        w = _World(self)
        w.paths.t8_manifest("dream").unlink()
        self.assertNotEqual(w.run(), 0)
        self.assertIn("t8_manifest_dream.json is missing", w.report())
        self.assertEqual(w.outputs(), {})

    def test_records_must_be_the_items(self):
        w = _World(self)
        records = dict(w.records)
        records.pop(w.qids[0])
        with self.assertRaisesRegex(Stop, "the records are not"):
            assemble(w.paths, w.items, records, w.pilot, w.V1_SHA, w.SPLIT, w.RETIRED_N)

    def test_a_wrong_answer_without_a_row(self):
        w = _World(self)
        real = t6d.measure_arm
        q = next(q for q in w.pilot if not w.verdicts["llada"][q].correct)

        def drop(arm, inp, paths, code, tok):
            m = real(arm, inp, paths, code, tok)
            if arm == "llada":
                m.rows.pop(q)
            return m
        with mock.patch.object(t6d, "measure_arm", drop):
            self.assertNotEqual(w.run(), 0)
        rep = w.report()
        self.assertIn(f"FAIL llada: 1 wrong answers have no row (first: {q})", rep)
        self.assertIn("LOCK 4 failed", rep)
        self.assertEqual(w.outputs(), {})

    def test_a_failed_check_with_a_row(self):
        w = _World(self)
        real = t6d.measure_arm
        q = next(q for q in w.qids if q not in w.pilot and not w.verdicts["dream"][q].correct)

        def seed_fails(arm, inp, paths, code, tok):
            m = real(arm, inp, paths, code, tok)
            if arm == "dream":
                m.fails["seed"].append(q)                    # the row is still there
            return m
        with mock.patch.object(t6d, "measure_arm", seed_fails):
            self.assertNotEqual(w.run(), 0)
        rep = w.report()
        self.assertIn(f"FAIL dream seed: {q}", rep)
        self.assertIn("LOCK 4 failed", rep)
        self.assertEqual(w.outputs(), {})

    def test_lock5_invariants(self):
        w = _World(self)
        real = measure

        def short(*a, **k):
            r = real(*a, **k)
            r.rows.popitem()
            return r

        def flipped(*a, **k):
            r = real(*a, **k)
            q = next(q for q, row in r.rows.items() if not row["correct"])
            r.rows[q]["correct"] = True
            return r
        for fn, msg in ((short, "does not hold one row per v1.0 item"),
                        (flipped, "not all measured or counted apart")):
            with mock.patch.object(sys.modules[__name__], "measure", fn):
                self.assertNotEqual(w.run(), 0)
            self.assertIn(msg, w.report())
        self.assertEqual(w.outputs(), {})

    def test_load_inputs_on_the_real_path(self):
        """load_inputs with T8's and techqa_pilot's readers replaced by the invented
        world: the pilot is S1 without the retired qids, and T5c's invalid ones are those."""
        w = _World(self)
        retired = ("bio_79998", "bio_79999")
        s1 = sorted([w.items[q] for q in w.pilot] + [{"qid": q} for q in retired],
                    key=lambda it: it["qid"])
        v1 = types.SimpleNamespace(items=[w.items[q] for q in w.qids], records=w.records,
                                   manifest_sha=w.V1_SHA, spec={"split": w.SPLIT},
                                   notes=["  v1.0      : invented"])
        patches = [mock.patch.object(t8, "load_t6b", lambda *a, **k: object()),
                   mock.patch.object(t8, "load_v1", lambda tb, spec: v1),
                   mock.patch.object(t10, "RETIRED", retired),
                   mock.patch.object(t10, "PILOT_N", len(w.pilot))]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        def run_with(load_s1, invalid):
            with mock.patch.object(tp, "load_s1", load_s1), \
                    mock.patch.object(t8, "read_t5c_invalid", lambda d, s: invalid):
                QUIET[0] = True
                try:
                    return run_t11(paths=w.paths, pins=w.pins,
                                   tokenizers=lambda arm: t6d.StubTokenizer())
                finally:
                    QUIET[0] = False

        def gone():
            raise FileNotFoundError("t4_batch1.jsonl")
        self.assertNotEqual(run_with(gone, None), 0)
        self.assertIn("t4_batch1 is missing", w.report())
        self.assertNotEqual(run_with(lambda: s1, [retired[0]]), 0)
        self.assertIn("T5c's invalid S1 items are not T5d's 8", w.report())
        self.assertNotEqual(run_with(lambda: s1[1:], None), 0)
        self.assertIn("the pilot's frame holds", w.report())
        self.assertEqual(w.outputs(), {})
        self.assertEqual(run_with(lambda: s1, sorted(retired)), 0, w.report())
        self.assertIn("pilot     : 8 of 8 pilot items have t4_batch1's question and accepted "
                      "forms in v1.0", w.report())
        other = [dict(it, gold_answers=["SECRETA other"]) if it["qid"] == w.pilot[0] else it
                 for it in s1]
        self.assertEqual(run_with(lambda: other, sorted(retired)), 0, w.report())
        self.assertIn(f"7 of 8 pilot items have t4_batch1's question and accepted forms in v1.0 "
                      f"(first other: {w.pilot[0]})", w.report())

    def test_load_pinned_refuses_other_code(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tiny_step.py"
            path.write_bytes(b"X = 1\r\n")
            with self.assertRaises(SystemExit):
                load_pinned("tiny_other_for_t11", path, "0" * 64)
            mod = load_pinned("tiny_for_t11", path, hashlib.sha256(b"X = 1\n").hexdigest())
            self.assertEqual(mod.X, 1)                         # CRLF is read as LF
            with self.assertRaises(SystemExit):
                load_pinned("tiny_none_for_t11", Path(d) / "none.py", "0" * 64)

    def test_check_mode(self):
        w = _World(self)
        self.assertEqual(w.check(), 0, w.report(CHECK_REPORT))
        rep = w.report(CHECK_REPORT)
        self.assertIn("T8's manifests: the files T9's certificate names", rep)
        self.assertNotIn("not on this laptop", rep)
        for arm in ARMS:
            w.paths.t8_manifest(arm).unlink()
        w.paths.t10_results[0].unlink()                 # the laptop holds T10's own copy only
        self.assertEqual(w.check(), 0, w.report(CHECK_REPORT))
        rep = w.report(CHECK_REPORT)
        self.assertIn("T11 run : READY", rep)
        self.assertIn("T8's manifests are not on this laptop", rep)
        self.assertIn("T6d: key", rep)
        self.assertIn(RUN_CMD, rep)
        for s in SECRETS:
            self.assertNotIn(s, rep)
        w.paths.p6d.key.unlink()
        self.assertEqual(w.check(), 0)
        self.assertIn("T6d's key and measures file are not on this laptop", w.report(CHECK_REPORT))
        self.assertNotEqual(w.check(pins=Pins(registry="0" * 64)), 0)
        self.assertIn("NOT READY", w.report(CHECK_REPORT))
        self.assertEqual(w.outputs(), {})


def run_tests() -> int:
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    print(f"  stepT11_failure_modes.py sha256 {lf_sha256(Path(__file__))[:16]}...; "
          f"stepT10_correctness.py {T10_SHA256[:16]}... and stepT6d_mode_transfer.py "
          f"{T6D_SHA256[:16]}... = their pins (line endings as LF)")
    return 0 if result.wasSuccessful() else 1


# ===========================================================================
# main
# ===========================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step T11: failure modes on techqa v1.0.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="tests with invented items (laptop)")
    mode.add_argument("--check", action="store_true", help="the inputs and pins (laptop)")
    mode.add_argument("--run", action="store_true",
                      help="the step here (Modal's run_cpu does this without a flag)")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    if args.check:
        return run_check()
    if args.run or t8.on_modal():
        return run_t11()
    print("Nothing done. On the laptop use --test or --check. On Modal:")
    print("    " + RUN_CMD)
    return 2


if __name__ == "__main__":
    sys.exit(main())
