#!/usr/bin/env python3
"""
Step T8 - techqa v1.0 on both models (LLaDA-8B, Dream-7B)
=========================================================

    python scripts\\stepT8_generate.py --test     # laptop: tests (stand-ins, invented items)
    python scripts\\stepT8_generate.py --check    # laptop: inputs and pins, no GPU
    modal run --detach modal_app.py::run --script stepT8_lock3.py      # LOCK 3 alone, now
    modal run --detach modal_app.py::run --script stepT8_generate.py   # the run, after the freeze

Design: claude/stepT8-design.md (approved by Ankur 2026-11-16, T8.D1-D6, and T8.D7:
LOCK 3 runs on its own before the freeze). **--detach is not optional** (modal_app.py).

WHAT IT DOES
============
One trajectory per model for every v1.0 item that has none. The pilot's 342 valid
items keep the trajectories step T6b made on 2026-10-27; everything else in v1.0 is
generated here - the items of t4_batch2, the items of t4_batch1 that were not in the
pilot, and the 8 items T5d fixed (D25's top-up). Then one manifest per model that
lists all of v1.0's trajectories, and one answers file.

The pilot's method is not restated. This script imports scripts/stepT6b_generate.py
(pinned) and calls its own backends (the samplers, the seeding, the prompts), its
`load_inputs` (the pilot's records), `preflight`, `generate_arm` and `verify_arm`
(T6b's nine checks and its row formats).

THE LOCKS (a failed LOCK stops the run for that model; nothing is marked complete)
==================================================================================
  1 inputs      the code pins (T6b, techqa_pilot, the two samplers, the matcher), the
                decoder, the pilot's sealed files, and v1.0 against the freeze's pin
  2 the pilot   every pilot trajectory is the file T6b's manifest names; the pilot's
                items in v1.0 are exactly its 342 valid items, with their questions
                unchanged; the rows rebuilt from the files equal T6b's sealed rows
  3 generator   24 pilot items per model, generated again in memory, equal the stored
                trajectories bit for bit (and 3 of them twice, to tell drift from
                nondeterminism)
  4 new files   T6b's nine checks on every new trajectory; no Dream hook error
  5 complete    one trajectory per model for every v1.0 item; the manifests written once

LOCK 3 ALONE (T8.D7)
====================
`stepT8_lock3.py` runs LOCK 1 (without v1.0), LOCK 2 (the pilot's files) and LOCK 3, and
writes nothing but its report and a line of the run log. It needs only the pilot's
files, so it runs before the freeze: if the container changed since 2026-10-27, that is
found while T5 round 2 is still being annotated.

BLINDNESS
=========
Reports print counts, qids, digests, timings and library versions only: never a
question, a gold or an answer. Nothing here scores an answer (T10) or labels a mode
(T11).
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import shutil
import sys
import tempfile
import time
import unittest
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from src import (config, data, dataset_registry as dr, logging_patch, techqa,
                     techqa_match as tm, techqa_pilot as tp)
except ImportError as exc:
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
#  Pins
# ---------------------------------------------------------------------------
# T6b's script and techqa_pilot: their sha256 as delivered (LF), as recorded in
# claude/stepT6-preregistration.md section 9.
T6B_SCRIPT = HERE / "stepT6b_generate.py"
T6B_SHA256 = "ad89141781c39ee8deebb053ed90a85069a977d3d52fbb8e4033dfc359d64488"
PILOT_MODULE_SHA256 = "512a5b7a7ecc9a748f197aa2a0a22a0d57185c08d69ebd8e8da16ac976d312db"
# The samplers that made Phase C and the pilot: code digests (CRLF read as LF,
# trailing newlines dropped). Equal to Claude's copies of September 2026.
SAMPLER_DIGESTS = {
    "src/logging_patch.py": "d6da093eff5523ce9a62ec81299afbcf782f4464f4039d23342694968e5a02f8",
    "src/model_utils.py": "835344051cf697fbc84366b16a4a85aa28d3a9da3253a70c190d8106c5aeb1ea",
    "scripts/step13c_dream_port.py": "c0ddbb6df0c38563189479fe485f1494062a819a352d8e1fd48ef5509bb92dac",
}
# T6b's sealed outputs (claude/stepT6-preregistration.md section 8).
T6B_MANIFEST_SHA256 = {
    "llada": "3ff99d36b20d126e42f58506473ff70c4d27dbce209c9bc11cd90bed9014f659",
    "dream": "921374e56aaec4e7d3fb64e49810e2b46d3024cdbadb192667888d6a2a4c5de5",
}
T6B_ANSWERS_SHA256 = {
    "llada": "924586b33e90858c36b61a1bae9fc0b54dc77fa870924f7430d2271f61d64a39",
    "dream": "d0fc985adb5a3f7836a4d219ec7b1cb7e659cde40bf2e0ed12166d63d9352bad",
}
T6B_MANIFEST_FORMAT = "techqa-t6b-manifest/1"
T6B_ANSWERS_FORMAT = "techqa-t6b-answers/1"
# The 8 pilot items T5 marked invalid; T5d replaced each under a new qid (D24), so
# they are not in v1.0 (claude/stepT5-preregistration.md 11.6b-c).
PILOT_RETIRED = ("bio_10020", "bio_10022", "bio_10031", "bio_10042", "bio_10065",
                 "chem_10018", "eng_10008", "math_10016")
T5D_NEW = ("bio_10072", "bio_10073", "bio_10074", "bio_10075", "bio_10076",
           "chem_10037", "eng_10037", "math_10037")
PILOT_FRAME_N = 342
T5C_FORMAT = "techqa-t5c-items/1"

# LOCK 3 (T8.D3)
REGEN_PREFIX = "techqa-T8-regen:20260909:"
REGEN_PER_KIND = 8
REPEAT_N = 3
ARRAYS_PATH = ("pred_ids", "mask_state")
ARRAYS_FLOAT = ("pred_probs", "entropy")
META_EXACT = ("question", "question_id", "seed", "steps", "gen_length", "block_length",
              "temperature", "mask_id", "eos_id", "vocab_size")

# Files
T8_DIR = techqa.TECHQA_DIR / "t8"
MANIFEST_FORMAT = "techqa-t8-manifest/1"
ANSWERS_FORMAT = "techqa-t8-answers/1"
RUNLOG_NAME = "t8_runs.jsonl"
REPORT = config.OUT_DIR / "stepT8_generation.txt"
LOCK3_REPORT = config.OUT_DIR / "stepT8_lock3.txt"
CHECK_REPORT = config.OUT_DIR / "stepT8_check.txt"
PACKAGES = ("torch", "transformers", "accelerate", "tokenizers", "safetensors",
            "huggingface_hub", "numpy", "bitsandbytes")
USD_PER_HOUR = 2.10

_lines: List[str] = []
QUIET = False


def say(text: str = "") -> None:
    if not QUIET:
        print(text, flush=True)
    _lines.append(text)


class Stop(Exception):
    """A condition under which nothing more may run; the message says why."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def lf_sha256(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def code_digest(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n"))


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ===========================================================================
#  T6b, imported (never restated)
# ===========================================================================

def load_t6b(path: Path = T6B_SCRIPT, pin: Optional[str] = T6B_SHA256):
    """Step T6b's module, after its pin. Its output goes to this report."""
    path = Path(path)
    if not path.exists():
        raise Stop(f"{path.name} is missing; T8 imports T6b's own code.")
    if pin is not None and lf_sha256(path) != pin:
        raise Stop(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                   f"T8 must use the T6b code that made the pilot.")
    name = "stepT6b_generate_for_t8"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    mod.say = say                          # T6b's progress lines go into T8's report
    mod.Stop = Stop                        # and its stops are T8's (one exception type)
    return mod


def check_code(tb, pins: Optional[Mapping[str, str]] = None) -> List[str]:
    """LOCK 1, the code: raises Stop on the first mismatch, returns report lines."""
    lines = []
    pilot = Path(tp.__file__)
    if lf_sha256(pilot) != PILOT_MODULE_SHA256:
        raise Stop(f"src/techqa_pilot.py has sha256 {lf_sha256(pilot)[:16]}..., pinned "
                   f"{PILOT_MODULE_SHA256[:16]}... (the pilot's roots, seeds and S1)")
    lines.append(f"  code      : stepT6b_generate.py {T6B_SHA256[:12]}..., techqa_pilot.py "
                 f"{PILOT_MODULE_SHA256[:12]}... = their pins")
    for rel, want in (pins or SAMPLER_DIGESTS).items():
        got = code_digest(config.REPO_ROOT / rel)
        if got != want:
            raise Stop(f"{rel} has code digest {got[:16]}..., pinned {want[:16]}... The "
                       f"samplers must be the ones that made Phase C and the pilot.")
    lines.append("  samplers  : logging_patch, model_utils, step13c_dream_port = their pins "
                 "(Phase C's code)")
    lines.append(tb.check_matcher())
    decoder = (config.GEN_LENGTH, config.DENOISING_STEPS, config.BLOCK_LENGTH, config.RUN_TAG)
    models = (config.MODEL_LLADA, config.MODEL_DREAM)
    if decoder != (64, 64, 32, "g64s64b32") or models != ("GSAI-ML/LLaDA-8B-Instruct",
                                                          "Dream-org/Dream-v0-Instruct-7B"):
        raise Stop("src/config.py's decoder or model names are not the pilot's")
    lines.append("  decoder   : gen 64, steps 64; LLaDA block 32 (tag g64s64b32); Dream alg "
                 "origin (tag " + tp.DREAM_TAG + ")")
    return lines


def check_freeze_record() -> List[str]:
    """Where the step-23c freeze manifest is present, the samplers against it."""
    from src import freeze
    path = freeze.MANIFEST_PATH
    if not path.exists():
        if on_modal():
            raise Stop(f"{path.name} is missing on the outputs Volume")
        return [f"  freeze    : {path.name} is not here (the Modal run checks it)"]
    try:
        manifest = freeze.load_manifest(path)
    except SystemExit as exc:
        raise Stop(f"{path.name} cannot be read as the step-23c manifest ({str(exc).strip()})")
    report = freeze.diff_code(manifest, modules=["src/logging_patch.py", "src/model_utils.py"])
    states = {m: e["status"] for m, e in report["modules"].items()}
    bad = [m for m, s in states.items() if s not in ("unchanged", "text only")]
    if bad or len(states) != 2:
        raise Stop("the samplers differ from the step-23c freeze: "
                   + ", ".join(f"{m} {states.get(m, 'not recorded')}" for m in
                               ("src/logging_patch.py", "src/model_utils.py")))
    port = report["scripts"].get("scripts/step13c_dream_port.py", "not recorded")
    return [f"  freeze    : logging_patch {states['src/logging_patch.py']}, model_utils "
            f"{states['src/model_utils.py']} since the step-23c freeze; step13c_dream_port.py "
            f"{port} against its recorded bytes (its code digest is pinned above)"]


def on_modal() -> bool:
    """T6b's test: the repo is at Modal's mount point, or a Modal task is running."""
    return str(config.REPO_ROOT) == "/root/triage" or "MODAL_TASK_ID" in os.environ


# ===========================================================================
#  The pilot (T6b's sealed side)
# ===========================================================================

def _jsonl(raw: bytes) -> List[dict]:
    return [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]


@dataclass
class Pilot:
    items: Dict[str, dict]                         # S1, by qid
    records: Dict[str, "data.QARecord"]            # the pilot's own records (t4_batch1)
    frame: List[str]                               # S1 minus PILOT_RETIRED (342), sorted
    retired: List[str]
    manifests: Dict[str, Dict[str, dict]] = field(default_factory=dict)   # arm -> qid -> row
    manifest_sha: Dict[str, str] = field(default_factory=dict)
    answers: Dict[str, Dict[str, dict]] = field(default_factory=dict)     # arm -> qid -> row
    answers_sha: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


def read_t6b_manifest(path: Path, arm: str, s1: Sequence[str], pin: Optional[str]
                      ) -> Tuple[Dict[str, dict], str]:
    if not Path(path).exists():
        raise Stop(f"{Path(path).name} is missing (T6b writes it on the data Volume, "
                   f"techqa/t6/)")
    raw = Path(path).read_bytes()
    sha = sha256_bytes(raw)
    if pin is not None and sha != pin:
        raise Stop(f"{Path(path).name} has sha256 {sha[:16]}..., not the {pin[:16]}... "
                   f"T6b sealed")
    doc = json.loads(raw.decode("utf-8"))
    rows = doc.get("items") or []
    if doc.get("format") != T6B_MANIFEST_FORMAT or doc.get("arm") != arm:
        raise Stop(f"{Path(path).name} is not T6b's manifest for {arm}")
    if [r["qid"] for r in rows] != sorted(s1):
        raise Stop(f"{Path(path).name} does not list one trajectory per S1 item, in order")
    return {r["qid"]: r for r in rows}, sha


def read_t6b_answers(path: Path, arm: str, s1: Sequence[str], pin: Optional[str]
                     ) -> Tuple[Dict[str, dict], str]:
    if not Path(path).exists():
        raise Stop(f"{Path(path).name} is missing (T6b writes it on the data Volume, "
                   f"techqa/t6/)")
    raw = Path(path).read_bytes()
    sha = sha256_bytes(raw)
    if pin is not None and sha != pin:
        raise Stop(f"{Path(path).name} has sha256 {sha[:16]}..., not the {pin[:16]}... "
                   f"T6b sealed")
    rows = _jsonl(raw)
    head, body = (rows[0], rows[1:]) if rows else ({}, [])
    if head.get("format") != T6B_ANSWERS_FORMAT or head.get("arm") != arm \
            or head.get("n") != len(body):
        raise Stop(f"{Path(path).name} is not T6b's answers file for {arm}")
    if [r["qid"] for r in body] != sorted(s1):
        raise Stop(f"{Path(path).name} does not hold one answer per S1 item, in order")
    return {r["qid"]: r for r in body}, sha


def read_t5c_invalid(techqa_dir: Path, s1: Sequence[str]) -> Optional[List[str]]:
    """The S1 items T5c marked invalid, from T5c's items file after its manifest;
    None when the file is not here."""
    items = Path(techqa_dir) / "checks" / "t5c_items.jsonl"
    manifest = Path(techqa_dir) / "checks" / "t5c.sha256"
    if not items.exists() or not manifest.exists():
        return None
    sha = sha256_bytes(items.read_bytes())
    if manifest.read_text(encoding="utf-8").split()[:1] != [sha]:
        raise Stop(f"{items.name} does not match its manifest {manifest.name}")
    rows = _jsonl(items.read_bytes())
    if not rows or rows[0].get("format") != T5C_FORMAT:
        raise Stop(f"{items.name} is not T5c's items file ({T5C_FORMAT})")
    body = rows[1:]
    if sorted(r["qid"] for r in body if r.get("s1")) != sorted(s1):
        raise Stop(f"the S1 rows of {items.name} are not the S1 items")
    return sorted(r["qid"] for r in body if r.get("s1") and r.get("status") == "invalid")


def pilot_side(tb, inputs, t6_dir: Path, arms: Sequence[str] = tp.ARMS,
               manifest_pins: Optional[Mapping[str, str]] = None,
               answers_pins: Optional[Mapping[str, str]] = None,
               retired: Optional[Sequence[str]] = None, frame_n: Optional[int] = None,
               techqa_dir: Optional[Path] = None, need_answers: bool = True) -> Pilot:
    """The pilot, from T6b's inputs (`tb.load_inputs()` in a real run) and T6b's
    sealed manifests and answers. Raises Stop on the first problem. The entry
    points pass the pins and PILOT_RETIRED / PILOT_FRAME_N; None skips a check."""
    manifest_pins = manifest_pins or {}
    answers_pins = answers_pins or {}
    retired = list(retired or [])
    s1 = sorted(it["qid"] for it in inputs.items)
    missing = sorted(set(retired) - set(s1))
    if missing:
        raise Stop(f"the retired pilot items {missing} are not in S1")
    frame = sorted(set(s1) - set(retired))
    if frame_n is not None and len(frame) != frame_n:
        raise Stop(f"the pilot's frame holds {len(frame)} items, not {frame_n}")
    notes = list(inputs.notes)
    notes.append(f"  frame     : S1 minus T5d's {len(retired)} replaced items = {len(frame)} "
                 f"pilot items that stay in v1.0")
    invalid = read_t5c_invalid(techqa_dir or techqa.TECHQA_DIR, s1)
    if invalid is None:
        notes.append("  T5c       : t5c_items.jsonl is not here - the 8 pinned qids are used")
    elif invalid != sorted(retired):
        raise Stop(f"T5c's invalid items {invalid} are not the pinned {sorted(retired)}")
    else:
        notes.append(f"  T5c       : t5c_items.jsonl marks exactly these {len(invalid)} S1 items "
                     f"invalid")
    pilot = Pilot({it["qid"]: it for it in inputs.items}, dict(inputs.records), frame,
                  sorted(retired), notes=notes)
    for arm in arms:
        pilot.manifests[arm], pilot.manifest_sha[arm] = read_t6b_manifest(
            tp.manifest_path(arm, t6_dir), arm, s1, manifest_pins.get(arm))
        if need_answers:
            pilot.answers[arm], pilot.answers_sha[arm] = read_t6b_answers(
                tp.answers_path(arm, t6_dir), arm, s1, answers_pins.get(arm))
    shas = ", ".join(f"{a} {pilot.manifest_sha[a][:12]}..." for a in arms)
    pilot.notes.append(f"  T6b       : manifests {shas} = their seals"
                       + ("; answers files = their seals" if need_answers else ""))
    return pilot


def real_pins() -> dict:
    """The pilot's pins as the entry points pass them (module values, read now)."""
    return dict(manifest_pins=T6B_MANIFEST_SHA256, answers_pins=T6B_ANSWERS_SHA256,
                retired=PILOT_RETIRED, frame_n=PILOT_FRAME_N)


def file_field(path: Path) -> str:
    """How T6b's manifest names a trajectory file (its `verify_arm`)."""
    try:
        return Path(path).relative_to(config.DATA_DIR).as_posix()
    except ValueError:
        return Path(path).name


def lock2_files(pilot: Pilot, arm: str, roots: Mapping[str, Path]) -> List[str]:
    """Every pilot trajectory is the file T6b's manifest names, unchanged."""
    problems = []
    for qid, row in sorted(pilot.manifests[arm].items()):
        path = tp.traj_path(arm, pilot.items[qid], roots)
        if row.get("file") != file_field(path):
            problems.append(f"{arm} {qid}: T6b's manifest names another file")
        elif not path.exists():
            problems.append(f"{arm} {qid}: the trajectory is missing")
        elif sha256_bytes(path.read_bytes()) != row.get("npz_sha256"):
            problems.append(f"{arm} {qid}: the trajectory changed since T6b")
    return problems


# ===========================================================================
#  LOCK 3 - the generator reproduces the pilot
# ===========================================================================

CATEGORIES = ("exact", "floats", "path", "final", "meta")


def regen_sample(pilot: Pilot, arm: str, per_kind: int = REGEN_PER_KIND) -> List[dict]:
    """The first `per_kind` items of each kind among the pilot's frame, ranked by
    sha256(REGEN_PREFIX + arm + ":" + qid). The same 24 per model in both modes."""
    out = []
    for kind in techqa.KINDS:
        members = [pilot.items[q] for q in pilot.frame if tp.kind_of(pilot.items[q]) == kind]
        ranked = sorted(members, key=lambda it: sha256_bytes(
            (REGEN_PREFIX + arm + ":" + it["qid"]).encode("utf-8")))
        if len(ranked) < per_kind:
            raise Stop(f"the pilot's frame holds {len(ranked)} {kind} items, fewer than "
                       f"the {per_kind} LOCK 3 needs")
        out.extend(ranked[:per_kind])
    return out


def compare_traj(tb, stored, new, arm: str) -> dict:
    """How a regenerated trajectory differs from a stored one.

    category: exact, or the worst of floats (pred_probs / entropy only),
    path (pred_ids or mask_state too), final (the committed answer differs) and
    meta (question, prompt, seed, decoder, ids or model differ)."""
    meta = [k for k in META_EXACT if getattr(stored, k) != getattr(new, k)]
    if [int(t) for t in stored.prompt_ids] != [int(t) for t in new.prompt_ids]:
        meta.append("prompt_ids")
    if not (tb.model_matches(stored.model_id, arm) and tb.model_matches(new.model_id, arm)):
        meta.append("model")
    shapes = [n for n in ARRAYS_PATH + ARRAYS_FLOAT + ("final_ids",)
              if tuple(np.shape(getattr(stored, n))) != tuple(np.shape(getattr(new, n)))]
    if shapes:
        meta.append("shape")
        return {"category": "meta", "meta": meta, "path": [], "floats": [], "final": False,
                "max_float_diff": float("nan")}
    final = not np.array_equal(stored.final_ids, new.final_ids)
    path = [n for n in ARRAYS_PATH if not np.array_equal(getattr(stored, n), getattr(new, n))]
    floats, worst = [], 0.0
    for n in ARRAYS_FLOAT:
        a = np.asarray(getattr(stored, n), dtype=np.float64)
        b = np.asarray(getattr(new, n), dtype=np.float64)
        if not np.array_equal(a, b, equal_nan=True):
            floats.append(n)
            worst = max(worst, float(np.nanmax(np.abs(a - b))))
    category = ("meta" if meta else "final" if final else "path" if path
                else "floats" if floats else "exact")
    return {"category": category, "meta": meta, "path": path, "floats": floats,
            "final": final, "max_float_diff": worst}


@dataclass
class Lock3:
    arm: str
    qids: List[str] = field(default_factory=list)
    categories: Dict[str, List[str]] = field(default_factory=lambda: {c: [] for c in CATEGORIES})
    max_float_diff: float = 0.0
    repeat: Dict[str, bool] = field(default_factory=dict)
    hook_errors: Dict[str, int] = field(default_factory=dict)
    loaded: str = ""
    model_commit: Optional[str] = None
    label_same: int = 0
    seconds: float = 0.0

    @property
    def passed(self) -> bool:
        return (bool(self.qids) and len(self.categories["exact"]) == len(self.qids)
                and all(self.repeat.values()) and not self.hook_errors)

    def summary(self) -> dict:
        return {"items": len(self.qids), **{c: len(v) for c, v in self.categories.items()},
                "max_float_diff": self.max_float_diff,
                "repeat_equal": sum(self.repeat.values()), "repeat_n": len(self.repeat),
                "hook_errors": len(self.hook_errors), "model_commit": self.model_commit,
                "passed": self.passed}


def model_commit(backend) -> Optional[str]:
    cfg = getattr(getattr(backend, "model", None), "config", None)
    value = getattr(cfg, "_commit_hash", None)
    return str(value) if value else None


def load_once(backend) -> str:
    """Load the model; later `load()` calls (T6b's generate_arm) return the same label."""
    label = backend.load()
    backend.load = lambda: label
    return label


def lock3(tb, arm: str, backend, pilot: Pilot, roots: Mapping[str, Path],
          per_kind: int = REGEN_PER_KIND, repeat_n: int = REPEAT_N, loaded: str = "") -> Lock3:
    """Regenerate the sample with the loaded backend and compare, bit for bit."""
    res = Lock3(arm, loaded=loaded, model_commit=model_commit(backend))
    sample = regen_sample(pilot, arm, per_kind)
    backend.hook_errors.clear()
    t0 = time.time()
    first = {}
    for it in sample:
        qid = it["qid"]
        stored = logging_patch.Trajectory.load(tp.traj_path(arm, it, roots))
        new = backend.generate(pilot.records[qid], tp.seed_for(qid))
        d = compare_traj(tb, stored, new, arm)
        res.qids.append(qid)
        res.categories[d["category"]].append(qid)
        if d["max_float_diff"] == d["max_float_diff"]:
            res.max_float_diff = max(res.max_float_diff, d["max_float_diff"])
        res.label_same += int(str(stored.quant_config) == str(new.quant_config))
        first[qid] = new
    for it in sample[:repeat_n]:
        qid = it["qid"]
        again = backend.generate(pilot.records[qid], tp.seed_for(qid))
        res.repeat[qid] = compare_traj(tb, first[qid], again, arm)["category"] == "exact"
    res.hook_errors = dict(backend.hook_errors)
    backend.hook_errors.clear()
    res.seconds = time.time() - t0
    return res


def container_info() -> dict:
    """The software the run used. modal_app.py pins no version, so it is recorded."""
    info = {"python": platform.python_version(), "packages": {}}
    for name in PACKAGES:
        try:
            info["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            info["packages"][name] = None
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        info["cuda"] = info["cudnn"] = info["gpu"] = None
    return info


# ===========================================================================
#  techqa v1.0 (the freeze's hand-over, dataset_registry.TECHQA_V1)
# ===========================================================================

@dataclass
class V1:
    spec: Mapping
    items: List[dict]                              # sorted by qid
    records: Dict[str, "data.QARecord"]
    manifest_sha: str
    notes: List[str] = field(default_factory=list)


def read_sha_lines(path: Path) -> List[Tuple[str, str]]:
    """'<sha256>  <file>' lines (sha256sum's format, as every techqa manifest)."""
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        sha = parts[0].lower()
        if len(parts) != 2 or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise Stop(f"{Path(path).name} line {n} is not '<sha256>  <file>'")
        out.append((sha, parts[1].strip().lstrip("*")))
    return out


def resolve_listed(manifest: Path, name: str) -> Path:
    """A file a manifest lists: beside the manifest, or relative to the repo."""
    near = Path(manifest).parent / name
    return near if near.exists() else config.REPO_ROOT / name.replace("\\", "/")


def load_v1(tb, spec: Optional[Mapping]) -> V1:
    """LOCK 1 for v1.0: the manifest on its pin, every file it lists, the split the
    loader reads covered by it, the counts, and the records as the loader builds them."""
    why = dr.check_v1_spec(spec)
    if why:
        raise Stop(why + ". The full run waits for T7's freeze; LOCK 3 alone does not.")
    mpath = techqa.TECHQA_DIR / str(spec["manifest"])
    upload = (f"modal volume put --force triage-data data\\techqa\\{spec['upload']} "
              f"techqa/{spec['upload']}")
    if not mpath.exists():
        raise Stop(f"{mpath.name} is missing. On Modal, upload v1.0 first:\n    {upload}")
    msha = sha256_bytes(mpath.read_bytes())
    if msha != spec["manifest_sha256"]:
        raise Stop(f"{mpath.name} has sha256 {msha[:16]}..., the freeze pinned "
                   f"{str(spec['manifest_sha256'])[:16]}... Upload v1.0 again:\n    {upload}")
    covered = set()
    listed = read_sha_lines(mpath)
    for sha, name in listed:
        path = resolve_listed(mpath, name)
        if not path.exists():
            raise Stop(f"{name}, listed in {mpath.name}, is missing:\n    {upload}")
        if sha256_bytes(path.read_bytes()) != sha:
            raise Stop(f"{name} does not match {mpath.name}:\n    {upload}")
        covered.add(path.resolve())
    split = str(spec["split"])
    try:
        split_file = techqa.split_path(split)
    except ValueError as exc:
        raise Stop(f"src/techqa.py does not register v1.0's split ({exc})")
    if split_file.resolve() not in covered:
        raise Stop(f"the split {split!r} reads {split_file.name}, which {mpath.name} does not list")
    items = sorted(techqa.read_split(split), key=lambda it: it["qid"])
    qids = [it["qid"] for it in items]
    if len(set(qids)) != len(qids):
        raise Stop("v1.0 lists a qid twice")
    counts = {name: 0 for name in dr.TECHQA}
    kinds = {kind: 0 for kind in techqa.KINDS}
    for it in items:
        name = techqa.DATASET_PREFIX + str(it.get("domain"))
        if name not in counts:
            raise Stop(f"{it['qid']}: domain {it.get('domain')!r} is not a techqa domain")
        counts[name] += 1
        kind = (it.get("source") or {}).get("kind")
        if kind not in kinds:
            raise Stop(f"{it['qid']}: kind {kind!r} is not a techqa kind")
        kinds[kind] += 1
    if counts != dict(spec["counts"]) or kinds != dict(spec["counts_by_kind"]) \
            or len(items) != spec["total"]:
        raise Stop(f"v1.0 holds {len(items)} items ({counts}; {kinds}), the freeze recorded "
                   f"{spec['total']} ({dict(spec['counts'])}; {dict(spec['counts_by_kind'])})")
    records = {}
    for it in items:
        rec = data._norm_techqa(it)
        rec.split = split
        records[it["qid"]] = rec
    loaded = {}
    for name in dr.TECHQA:
        for rec in data.load_records(name, split=split):
            loaded[rec.qid] = rec
    if set(loaded) != set(qids):
        raise Stop(f"data.load_records(split={split!r}) returns {len(loaded)} of the "
                   f"{len(qids)} v1.0 items")
    diff = [q for q in qids if loaded[q].to_json() != records[q].to_json()]
    if diff:
        raise Stop(f"data.load_records builds {len(diff)} v1.0 records differently "
                   f"(first: {diff[0]})")
    notes = [f"  v1.0      : {mpath.name} sha256 {msha[:16]}... = the freeze's pin; "
             f"{len(listed)} listed files match",
             f"  v1.0      : split {split!r}, {len(items)} items; counts per dataset and per kind "
             f"as the freeze recorded",
             f"  loader    : data.load_records(split={split!r}) gives the same {len(items)} records"]
    notes += tb.check_records(items, records, False)
    return V1(spec, items, records, msha, notes)


def lock2_membership(pilot: Pilot, v1: V1) -> Tuple[List[str], List[dict]]:
    """The pilot's items in v1.0 are exactly its frame, with their questions
    unchanged (D5); the retired ones are absent. Returns (problems, new items)."""
    by_qid = {it["qid"]: it for it in v1.items}
    problems = []
    for q in pilot.frame:
        if q not in by_qid:
            problems.append(f"{q}: a pilot item that should stay in v1.0 is missing")
            continue
        qsha = tp.question_sha256(v1.records[q].question)
        for arm, rows in sorted(pilot.manifests.items()):
            if rows[q]["question_sha256"] != qsha:
                problems.append(f"{arm} {q}: the question differs from the pilot's (D5)")
    for q in pilot.retired:
        if q in by_qid:
            problems.append(f"{q}: replaced by T5d, yet in v1.0")
    frame = set(pilot.frame)
    return problems, [by_qid[q] for q in sorted(by_qid) if q not in frame]


# ===========================================================================
#  The runs
# ===========================================================================

@dataclass
class ArmRun:
    arm: str
    lock3: Optional[Lock3] = None
    todo: int = 0
    before: int = 0
    generated: int = 0
    gen_seconds: float = 0.0
    hook_errors: Dict[str, int] = field(default_factory=dict)
    failures: Dict[str, List[str]] = field(default_factory=dict)
    verified: int = 0
    empty: int = 0
    truncated: int = 0
    by_dataset: Dict[str, Dict[str, int]] = field(default_factory=dict)
    by_kind: Dict[str, Dict[str, int]] = field(default_factory=dict)
    pilot_rows_differ: List[str] = field(default_factory=list)
    manifest_sha: str = ""
    answers_sha: str = ""
    written: str = ""
    stopped: str = ""
    generated_qids: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.stopped and bool(self.written)


def run_lock3_only(tb, pilot: Pilot, backends: Mapping, roots: Mapping[str, Path],
                   lock_dir: Path, per_kind: int = REGEN_PER_KIND,
                   repeat_n: int = REPEAT_N) -> Tuple[int, Dict[str, ArmRun]]:
    """LOCK 2 on the pilot's files, then LOCK 3 for each model. Writes nothing."""
    arms = [a for a in tp.ARMS if a in backends]
    problems = [p for a in arms for p in lock2_files(pilot, a, roots)]
    if problems:
        raise Stop(f"LOCK 2: {len(problems)} pilot trajectories are not T6b's files "
                   f"(first: {problems[0]})")
    say(f"  LOCK 2    : all {sum(len(pilot.manifests[a]) for a in arms)} pilot trajectories "
        f"are the files T6b's manifests name, unchanged")
    if "dream" in arms and not Path(lock_dir).exists():
        raise Stop(f"{Path(lock_dir).name}: step 13c's LOCK directory is missing")
    runs = {}
    for a in arms:
        say(f"  {a}: loading the model for LOCK 3")
        b = backends[a]
        label = load_once(b)
        say(f"  {a}: loaded ({label})")
        runs[a] = ArmRun(a, lock3=lock3(tb, a, b, pilot, roots, per_kind, repeat_n, label))
        b.unload()
        say(f"  {a}: LOCK 3 {'PASS' if runs[a].lock3.passed else 'FAIL'} "
            f"({len(runs[a].lock3.categories['exact'])} of {len(runs[a].lock3.qids)} exact)")
    ok = all(r.lock3.passed for r in runs.values())
    return (0 if ok else 1), runs


def _counts(rows: Sequence[dict], items: Mapping[str, dict], key: str) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for r in rows:
        it = items[r["qid"]]
        group = tp.dataset_of(it) if key == "dataset" else tp.kind_of(it)
        cell = out.setdefault(group, {"items": 0, "empty": 0, "truncated": 0})
        cell["items"] += 1
        cell["empty"] += int(r["answer"] == "")
        cell["truncated"] += int(bool(r["truncated"]))
    return out


def write_once(path: Path, payload: bytes) -> str:
    path = Path(path)
    if path.exists():
        if path.read_bytes() == payload:
            return "unchanged"
        raise Stop(f"{path.name} exists with other content - nothing is overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    return "written"


def manifest_path(arm: str, t8_dir: Path) -> Path:
    return Path(t8_dir) / f"t8_manifest_{arm}.json"


def answers_path(arm: str, t8_dir: Path) -> Path:
    return Path(t8_dir) / f"t8_answers_{arm}.jsonl"


def verify_all(tb, arm: str, backend, v1: V1, roots: Mapping[str, Path]):
    """T6b's `verify_arm` over every v1.0 item, into a temporary folder, so that
    the nine checks and the row formats are T6b's own. Returns (result, decoder,
    manifest rows, answer rows)."""
    tmp = Path(tempfile.mkdtemp(prefix="t8_verify_"))
    try:
        res = tb.ArmResult(arm)
        tb.verify_arm(arm, backend, tb.Inputs(v1.items, v1.records, []), roots, tmp, res)
        doc = json.loads(tp.manifest_path(arm, tmp).read_text(encoding="utf-8"))
        answers = _jsonl(tp.answers_path(arm, tmp).read_bytes())[1:]
        return res, doc["decoder"], doc["items"], answers
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_t8(tb, pilot: Pilot, v1: V1, backends: Mapping, roots: Mapping[str, Path],
           t8_dir: Path, lock_dir: Path, per_kind: int = REGEN_PER_KIND,
           repeat_n: int = REPEAT_N) -> Tuple[int, Dict[str, ArmRun]]:
    """The full run: LOCK 2, then per model LOCK 3, the generation, LOCK 4, LOCK 5."""
    arms = [a for a in tp.ARMS if a in backends]
    problems = [p for a in arms for p in lock2_files(pilot, a, roots)]
    member, new_items = lock2_membership(pilot, v1)
    problems += member
    if problems:
        raise Stop(f"LOCK 2: {len(problems)} problems (first: {problems[0]})")
    say(f"  LOCK 2    : the {len(pilot.frame)} pilot items are in v1.0 with their questions "
        f"unchanged; the {len(pilot.retired)} replaced ones are not; their trajectories are "
        f"T6b's files")
    present = sorted(q for q in T5D_NEW if q in {it["qid"] for it in v1.items})
    say(f"  T5d fixes : {len(present)} of T5d's {len(T5D_NEW)} new qids are in v1.0 "
        f"(information)")
    new_records = {it["qid"]: v1.records[it["qid"]] for it in new_items}
    todo = tb.preflight(tb.Inputs(new_items, new_records, []), roots, lock_dir, arms)
    by_qid = {it["qid"]: it for it in v1.items}
    frame = set(pilot.frame)
    runs: Dict[str, ArmRun] = {}
    for a in arms:
        b = backends[a]
        r = runs[a] = ArmRun(a, todo=len(todo[a]), before=len(new_items) - len(todo[a]))
        say(f"  {a:6}    : {len(v1.items)} v1.0 items = {len(frame)} from the pilot + "
            f"{len(new_items)} new; {r.before} new on disk, {r.todo} to generate")
        if todo[a]:
            say(f"  {a}: loading the model (LOCK 3 first)")
            label = load_once(b)
            r.lock3 = lock3(tb, a, b, pilot, roots, per_kind, repeat_n, label)
            say(f"  {a}: LOCK 3 {'PASS' if r.lock3.passed else 'FAIL'} "
                f"({len(r.lock3.categories['exact'])} of {len(r.lock3.qids)} exact)")
            if not r.lock3.passed:
                b.unload()
                r.stopped = "LOCK 3: the generator does not reproduce the pilot - nothing generated"
                continue
            res = tb.ArmResult(a, before=r.before)
            tb.generate_arm(a, b, tb.Inputs(new_items, new_records, []), todo[a], roots, res)
            r.generated, r.gen_seconds = res.generated, res.gen_seconds
            r.hook_errors = dict(res.hook_errors)
            r.generated_qids = [it["qid"] for it in todo[a]]
        res, decoder, rows, answers = verify_all(tb, a, b, v1, roots)
        r.failures, r.verified = res.failures, res.verified
        r.empty, r.truncated = res.empty, res.truncated
        r.by_dataset = _counts(answers, by_qid, "dataset")
        r.by_kind = _counts(answers, by_qid, "kind")
        rows_by, ans_by = {x["qid"]: x for x in rows}, {x["qid"]: x for x in answers}
        r.pilot_rows_differ = sorted(
            q for q in frame
            if rows_by.get(q) != pilot.manifests[a][q] or ans_by.get(q) != pilot.answers[a][q])
        if r.pilot_rows_differ:
            r.stopped = (f"LOCK 2: {len(r.pilot_rows_differ)} pilot rows rebuilt from the files "
                         f"differ from T6b's sealed rows")
        elif r.hook_errors:
            r.stopped = f"LOCK 4: Dream hook errors on {len(r.hook_errors)} items"
        elif r.failures or r.verified != len(v1.items):
            r.stopped = f"LOCK 4: {len(v1.items) - r.verified} trajectories fail a check"
        elif sorted(rows_by) != sorted(by_qid) or len(rows) != len(v1.items):
            r.stopped = "LOCK 5: the trajectories do not cover v1.0 one to one"
        if r.stopped:
            continue
        counts = {name: 0 for name in dr.TECHQA}
        kinds = {kind: 0 for kind in techqa.KINDS}
        for it in v1.items:
            counts[tp.dataset_of(it)] += 1
            kinds[tp.kind_of(it)] += 1
        doc = {"format": MANIFEST_FORMAT, "arm": a, "model": tb.MODEL_ID[a], "decoder": decoder,
               "techqa_v1": {"split": v1.spec["split"], "manifest": v1.spec["manifest"],
                             "manifest_sha256": v1.manifest_sha, "total": len(v1.items)},
               "pilot": {"t6b_manifest_sha256": pilot.manifest_sha[a],
                         "t6b_answers_sha256": pilot.answers_sha[a],
                         "frame": len(pilot.frame), "retired": pilot.retired},
               "matcher": {"version": tm.VERSION, "digest": tb.MATCHER_DIGEST},
               "seed_prefix": tp.SEED_PREFIX,
               "code": {"scripts/stepT6b_generate.py": T6B_SHA256,
                        "src/techqa_pilot.py": PILOT_MODULE_SHA256, **SAMPLER_DIGESTS},
               "counts": counts, "counts_by_kind": kinds,
               "origin": {"T6b": len(frame), "T8": len(v1.items) - len(frame)},
               "items": [dict(rows_by[q], origin="T6b" if q in frame else "T8")
                         for q in sorted(by_qid)]}
        mbytes = (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
        head = {"format": ANSWERS_FORMAT, "arm": a, "n": len(answers),
                "techqa_v1_manifest_sha256": v1.manifest_sha,
                "note": "model answers to techqa v1.0 items: read only under T10's design"}
        abytes = ("\n".join(json.dumps(x, ensure_ascii=False)
                            for x in [head] + [ans_by[q] for q in sorted(by_qid)]) + "\n"
                  ).encode("utf-8")
        mpath, apath = manifest_path(a, t8_dir), answers_path(a, t8_dir)
        clash = [p.name for p, b_ in ((mpath, mbytes), (apath, abytes))
                 if p.exists() and p.read_bytes() != b_]
        if clash:
            r.stopped = f"LOCK 5: {', '.join(clash)} exists with other content - nothing overwritten"
            continue
        states = {write_once(mpath, mbytes), write_once(apath, abytes)}
        r.written = "unchanged" if states == {"unchanged"} else "written"
        r.manifest_sha, r.answers_sha = sha256_bytes(mbytes), sha256_bytes(abytes)
    ok = all(r.passed for r in runs.values())
    return (0 if ok else 1), runs


def append_runlog(t8_dir: Path, entry: Mapping) -> None:
    path = Path(t8_dir) / RUNLOG_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


def runlog_entry(mode: str, runs: Mapping[str, ArmRun], info: Mapping, code: int,
                 stopped: str = "") -> dict:
    arms = {}
    for a, r in runs.items():
        arms[a] = {"lock3": r.lock3.summary() if r.lock3 else None, "todo": r.todo,
                   "generated": r.generated,
                   "generated_qids_sha256": tp.qids_digest(r.generated_qids) if r.generated_qids else None,
                   "written": r.written, "manifest_sha256": r.manifest_sha or None,
                   "answers_sha256": r.answers_sha or None, "stopped": r.stopped or None}
    return {"time_utc": now_utc(), "mode": mode, "result": "PASS" if code == 0 else "FAIL",
            "stopped": stopped or None, "arms": arms, "container": dict(info),
            "script_sha256": lf_sha256(Path(__file__))}


# ===========================================================================
#  The report (counts, qids, digests, timings and versions only)
# ===========================================================================

def report_lock3(r: Lock3) -> None:
    n = len(r.qids)
    say(f"    LOCK 3     : {'PASS' if r.passed else 'FAIL'} - {len(r.categories['exact'])} of {n} "
        f"pilot items regenerated bit for bit ({r.seconds:.0f} s)")
    if r.model_commit:
        say(f"      model revision   : {r.model_commit}")
    for c in CATEGORIES[1:]:
        if r.categories[c]:
            say(f"      differ ({c:6}) : {len(r.categories[c])}   {' '.join(r.categories[c][:12])}")
    if r.categories["floats"] or r.categories["path"]:
        say(f"      largest float difference: {r.max_float_diff:.3e}")
    say(f"      repeated in this container: {sum(r.repeat.values())} of {len(r.repeat)} equal "
        f"bit for bit")
    say(f"      precision label as the pilot's: {r.label_same} of {n}")
    if r.hook_errors:
        say(f"      HOOK ERRORS: {len(r.hook_errors)} items")


def lock3_reading(r: Lock3) -> str:
    """What a LOCK 3 result means, in one line, for the report."""
    if r.passed:
        return "the container reproduces the pilot exactly"
    if not all(r.repeat.values()):
        return ("the container is not deterministic: the same item generated twice differs, so "
                "a bit-for-bit LOCK cannot pass here - decide with Ankur before any rerun")
    if r.categories["meta"]:
        return "the inputs differ from the pilot's (prompt, seed, decoder or model) - stop"
    if r.categories["final"] or r.categories["path"]:
        return ("the container is deterministic but generates other trajectories than in "
                "October - the software or the model changed; decide with Ankur")
    return ("only floating-point values differ, the paths and answers are the pilot's - the "
            "software changed; decide with Ankur")


def report_container(info: Mapping) -> None:
    pk = info.get("packages", {})
    say(f"  container : python {info.get('python')}; " + ", ".join(
        f"{k} {v}" for k, v in pk.items() if v))
    say(f"              cuda {info.get('cuda')}, cudnn {info.get('cudnn')}, gpu {info.get('gpu')}")


def report_arm(r: ArmRun, n_v1: int) -> None:
    say("")
    say(f"  MODEL {r.arm.upper()}")
    if r.lock3:
        report_lock3(r.lock3)
        say(f"      reading: {lock3_reading(r.lock3)}")
    say(f"    new items      : {r.before} on disk before, {r.generated} generated now"
        + (f" ({r.gen_seconds / max(r.generated, 1):.2f} s/item, "
           f"${r.gen_seconds / 3600 * USD_PER_HOUR:.2f})" if r.generated else ""))
    if r.verified or r.failures:
        say(f"    checked        : {r.verified} of {n_v1} pass T6b's nine checks")
        for c, qs in sorted(r.failures.items()):
            say(f"      FAIL {c:12} {len(qs)}   {' '.join(qs[:12])}")
    if r.by_dataset:
        say("    per dataset    : items / empty answers / at the 64-token limit (counts only)")
        for name in dr.TECHQA:
            c = r.by_dataset.get(name, {"items": 0, "empty": 0, "truncated": 0})
            say(f"      {name:22} {c['items']:5d} {c['empty']:5d} {c['truncated']:5d}")
        say("    per kind       :")
        for kind in techqa.KINDS:
            c = r.by_kind.get(kind, {"items": 0, "empty": 0, "truncated": 0})
            say(f"      {kind:22} {c['items']:5d} {c['empty']:5d} {c['truncated']:5d}")
    if r.pilot_rows_differ:
        say(f"    pilot rows that differ from T6b's: {len(r.pilot_rows_differ)}   "
            f"{' '.join(r.pilot_rows_differ[:12])}")
    if r.written:
        say(f"    manifest       : t8_manifest_{r.arm}.json  sha256 {r.manifest_sha}  ({r.written})")
        say(f"    answers        : t8_answers_{r.arm}.jsonl  sha256 {r.answers_sha}  ({r.written})")
    if r.stopped:
        say(f"    STOPPED        : {r.stopped}")


def save(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {path}")


def header(title: str) -> None:
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T8: {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   ({now_utc()})")
    say("=" * 78)


def modal_lock3(t6_dir: Optional[Path] = None, t8_dir: Optional[Path] = None) -> int:
    """LOCK 3 alone, on Modal (stepT8_lock3.py). Needs only the pilot's files."""
    t0 = time.time()
    header("LOCK 3 alone - does today's container reproduce the pilot? (T8.D7)")
    runs: Dict[str, ArmRun] = {}
    stopped, code = "", 1
    try:
        tb = load_t6b()
        for line in check_code(tb) + check_freeze_record():
            say(line)
        pilot = pilot_side(tb, tb.load_inputs(), Path(t6_dir or tp.T6_DIR), **real_pins())
        for line in pilot.notes:
            say(line)
        say("")
        code, runs = run_lock3_only(tb, pilot, {"llada": tb.LladaBackend(),
                                               "dream": tb.DreamBackend()},
                                    tp.TRAJ_ROOTS, tp.DREAM_LOCK_DIR)
    except Stop as exc:
        stopped = str(exc)
        say("")
        say(f"STOPPED - {exc}")
    info = container_info()
    say("")
    report_container(info)
    for r in runs.values():
        say("")
        say(f"  MODEL {r.arm.upper()}")
        say(f"    loaded       : {r.lock3.loaded}")
        report_lock3(r.lock3)
        say(f"      reading: {lock3_reading(r.lock3)}")
    say("")
    say(f"  wall clock: {(time.time() - t0) / 60:.1f} min. Nothing was written but this report and "
        f"one line of {RUNLOG_NAME}.")
    say("  No question, gold or answer is printed here.")
    say("=" * 78)
    if code == 0:
        say("  RESULT: PASS - both models regenerate their pilot items bit for bit. The full run")
        say("  can start the day v1.0 is frozen.")
    else:
        say("  RESULT: FAIL - send this report. Nothing was changed, and the pilot is untouched.")
    say("=" * 78)
    try:
        append_runlog(Path(t8_dir or T8_DIR), runlog_entry("lock3", runs, info, code, stopped))
    except OSError as exc:
        say(f"  (run log not written: {exc})")
    save(LOCK3_REPORT)
    return code


def modal_full(t6_dir: Optional[Path] = None, t8_dir: Optional[Path] = None) -> int:
    """The full run, on Modal, after the freeze."""
    t0 = time.time()
    header("techqa v1.0 x LLaDA, Dream")
    runs: Dict[str, ArmRun] = {}
    stopped, code, n_v1 = "", 1, 0
    try:
        why = dr.check_v1_spec(dr.TECHQA_V1)
        if why:
            raise Stop(why + ". The full run waits for T7's freeze; LOCK 3 alone does not "
                             "(stepT8_lock3.py).")
        tb = load_t6b()
        for line in check_code(tb) + check_freeze_record():
            say(line)
        pilot = pilot_side(tb, tb.load_inputs(), Path(t6_dir or tp.T6_DIR), **real_pins())
        for line in pilot.notes:
            say(line)
        v1 = load_v1(tb, dr.TECHQA_V1)
        n_v1 = len(v1.items)
        for line in v1.notes:
            say(line)
        say("")
        code, runs = run_t8(tb, pilot, v1, {"llada": tb.LladaBackend(), "dream": tb.DreamBackend()},
                            tp.TRAJ_ROOTS, Path(t8_dir or T8_DIR), tp.DREAM_LOCK_DIR)
    except Stop as exc:
        stopped = str(exc)
        say("")
        say(f"STOPPED - {exc}")
    info = container_info()
    say("")
    report_container(info)
    for r in runs.values():
        report_arm(r, n_v1)
    say("")
    say(f"  wall clock: {(time.time() - t0) / 60:.1f} min")
    say("  No question, gold or answer is printed here, and nothing is scored (T10) or")
    say("  labelled (T11).")
    say("=" * 78)
    if code == 0:
        say(f"  RESULT: PASS - {len(runs)} models x {n_v1} items; every trajectory checked; the")
        say("  manifests list all of v1.0. Next: T9.")
    else:
        say("  RESULT: FAIL - send this report. Nothing is deleted, and a rerun resumes.")
    say("=" * 78)
    try:
        append_runlog(Path(t8_dir or T8_DIR), runlog_entry("full", runs, info, code, stopped))
    except OSError as exc:
        say(f"  (run log not written: {exc})")
    save(REPORT)
    return code


# ===========================================================================
#  --check: the laptop's pre-flight (no GPU, no model)
# ===========================================================================

def run_check() -> int:
    header("--check, the inputs before Modal")
    ok_lock3, ok_full, why_full = True, True, ""
    try:
        tb = load_t6b()
        for line in check_code(tb) + check_freeze_record():
            say(line)
        cells = {basis: sum(1 for a in dr.ARMS for d in dr.DATASETS
                            if dr.mode_rule_basis(a, d) == basis) for basis in dr.BASES}
        say(f"  registry  : {len(dr.DATASETS)} datasets; mode rule fitted {cells['fitted']}, "
            f"transfer {cells['transfer']}, none {cells['none']} (model x dataset cells)")
        inputs = tb.load_inputs()
        here = [a for a in tp.ARMS if tp.manifest_path(a).exists() and tp.answers_path(a).exists()]
        pilot = pilot_side(tb, inputs, tp.T6_DIR, arms=here, **real_pins())
        for line in pilot.notes:
            say(line)
        if len(here) < len(tp.ARMS):
            say("  T6b files : not all on this laptop - the Modal runs check them on the Volume")
        for path in (HERE / "step13c_dream_port.py", HERE / "stepT8_lock3.py",
                     config.REPO_ROOT / "modal_app.py"):
            say(f"  file      : {path.name} {'found' if path.exists() else 'MISSING'}")
            ok_lock3 = ok_lock3 and path.exists()
        why = dr.check_v1_spec(dr.TECHQA_V1)
        if why:
            ok_full, why_full = False, why
        else:
            v1 = load_v1(tb, dr.TECHQA_V1)
            for line in v1.notes:
                say(line)
            problems, new_items = lock2_membership(pilot, v1)
            if problems:
                raise Stop(f"LOCK 2: {problems[0]}")
            say(f"  v1.0      : {len(pilot.frame)} pilot items with their questions unchanged; "
                f"{len(new_items)} to generate per model")
    except Stop as exc:
        say(f"\n  STOPPED - {exc}")
        ok_lock3 = ok_full = False
        why_full = why_full or str(exc)
    say("")
    say("=" * 78)
    if ok_lock3:
        say("  LOCK 3 alone : READY")
        say("      modal run --detach modal_app.py::run --script stepT8_lock3.py")
    else:
        say("  LOCK 3 alone : NOT READY - see above")
    if ok_full:
        spec = dr.TECHQA_V1
        say("  full run     : READY. Upload v1.0, then start the run:")
        say(f"      modal volume put --force triage-data data\\techqa\\{spec['upload']} "
            f"techqa/{spec['upload']}")
        say("      modal run --detach modal_app.py::run --script stepT8_generate.py")
    else:
        say(f"  full run     : NOT READY - {why_full}")
    say("=" * 78)
    save(CHECK_REPORT)
    return 0 if ok_lock3 else 1


# ===========================================================================
#  Tests - stand-in models and invented items (no techqa item is read)
# ===========================================================================

import ast as _ast
import contextlib as _contextlib
import types as _types

SECRET_Q = "Which invented alloy hums zyxwvut?"
SECRET_GOLD = "Quuxonium"
SECRET_ANSWER = "Frobnium is my answer"
SECRET_NEW_Q = "What does the invented engine burn qwertyz?"
SECRET_NEW_ANSWER = "Glarbine indeed"
TEST_SPLIT = "t8test_v1"


def _inv(tb, qid: str, domain: str, kind: str, question: str, gold: str) -> dict:
    it = tb._item(qid, domain, question, gold)
    it["source"]["kind"] = kind
    it["answer_type"] = {"grounded": "term", "computed": "number", "executed": "code_output"}[kind]
    return it


def _tree(root: Path) -> Dict[str, str]:
    root = Path(root)
    return {p.relative_to(root).as_posix(): sha256_bytes(p.read_bytes())
            for p in sorted(root.rglob("*")) if p.is_file()} if root.exists() else {}


class World:
    """One test's tree: trajectory roots, T6b's and T8's folders, Dream's gate, and a
    techqa folder with a v1.0 split and its manifest. The pilot is written by T6b's
    own `run()`, so LOCK 2 and LOCK 3 meet files that T6b's code wrote."""

    S1 = [("phy_10001", "physics", "grounded"), ("chem_10001", "chemistry", "grounded"),
          ("bio_10001", "biology", "grounded"), ("eng_10001", "engineering", "grounded"),
          ("cs_10001", "cs", "grounded"), ("prog_10001", "programming", "grounded"),
          ("math_10001", "maths", "grounded"), ("phy_20001", "physics", "computed"),
          ("chem_20001", "chemistry", "computed"), ("eng_20001", "engineering", "computed"),
          ("prog_30001", "programming", "executed"), ("prog_30002", "programming", "executed")]
    RETIRED = ["chem_10001"]
    NEW = [("phy_10002", "physics", "grounded"), ("cs_20001", "cs", "computed"),
           ("bio_10002", "biology", "grounded"), ("math_20001", "maths", "computed"),
           ("prog_30003", "programming", "executed"), ("chem_10002", "chemistry", "grounded")]

    def __init__(self, tb, backends: Optional[Callable] = None):
        self.tb = tb
        self.tmp = Path(tempfile.mkdtemp(prefix="t8test_"))
        self.roots = {"llada": self.tmp / "traj" / "techqa" / "g64s64b32",
                      "dream": self.tmp / "traj" / "techqa_dream" / "dream_g64s64_origin"}
        self.lock = self.tmp / "traj" / "dream_lock" / "dream_g64s64_origin"
        self.lock.mkdir(parents=True)
        self.t6, self.t8, self.techqa = self.tmp / "t6", self.tmp / "t8", self.tmp / "techqa"
        # Every question, gold and answer carries a marker word, so a report that
        # printed any of them would be caught by the blindness test.
        self.items = {qid: _inv(tb, qid, dom, kind,
                                SECRET_Q if qid == "phy_10001" else f"Which invented {qid} hums zyxwvut?",
                                SECRET_GOLD if qid == "phy_10001" else f"Quuxonium {qid}")
                      for qid, dom, kind in self.S1}
        self.new = {qid: _inv(tb, qid, dom, kind,
                              SECRET_NEW_Q if qid == "phy_10002" else f"What does {qid} burn qwertyz?",
                              f"Quuxonium new {qid}")
                    for qid, dom, kind in self.NEW}
        self.backends = backends or self.stub_backends
        s1 = sorted(self.items.values(), key=lambda it: it["qid"])
        recs = tb.records_for(s1)
        self.inputs = tb.Inputs(s1, recs, tb.check_records(s1, recs, False))
        code, _ = tb.run(self.inputs, self.backends(), self.roots, self.t6, self.lock,
                         matcher_pin=tb.matcher_digest())
        assert code == 0, "T6b's own run failed in the test world"
        self.m_pins = {a: sha256_bytes(tp.manifest_path(a, self.t6).read_bytes()) for a in tp.ARMS}
        self.a_pins = {a: sha256_bytes(tp.answers_path(a, self.t6).read_bytes()) for a in tp.ARMS}
        self.v1_items = [it for q, it in sorted(self.items.items()) if q not in self.RETIRED] \
            + sorted(self.new.values(), key=lambda it: it["qid"])
        self.write_v1()

    @staticmethod
    def answer_of(qid: str) -> str:
        return {"phy_10001": SECRET_ANSWER, "phy_10002": SECRET_NEW_ANSWER}.get(
            qid, f"Frobnium {qid[-2:]}")

    @staticmethod
    def dream_answer_of(qid: str) -> str:
        return "" if qid.endswith("2") else f"Glarbine {qid[-1]}"

    def stub_backends(self, faults=None, cls=None):
        cls = cls or self.tb._SeedingStub
        return {"llada": cls("llada", self.answer_of, faults),
                "dream": cls("dream", self.dream_answer_of, faults)}

    def write_v1(self, items: Optional[List[dict]] = None) -> None:
        folder = self.techqa / "v1.0"
        folder.mkdir(parents=True, exist_ok=True)
        rows = items if items is not None else self.v1_items
        payload = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in rows).encode("utf-8")
        (folder / "techqa_v1.0.jsonl").write_bytes(payload)
        (folder / "techqa_v1.0.sha256").write_text(
            f"{sha256_bytes(payload)}  techqa_v1.0.jsonl\n", encoding="utf-8")
        counts = {name: 0 for name in dr.TECHQA}
        kinds = {kind: 0 for kind in techqa.KINDS}
        for it in rows:
            counts[techqa.DATASET_PREFIX + it["domain"]] += 1
            kinds[it["source"]["kind"]] += 1
        self.spec = {"split": TEST_SPLIT, "manifest": "v1.0/techqa_v1.0.sha256",
                     "manifest_sha256": sha256_bytes((folder / "techqa_v1.0.sha256").read_bytes()),
                     "counts": counts, "counts_by_kind": kinds, "total": len(rows),
                     "upload": "v1.0"}

    @_contextlib.contextmanager
    def techqa_here(self):
        old_dir, old_splits = techqa.TECHQA_DIR, dict(techqa.SPLITS)
        techqa.TECHQA_DIR = self.techqa
        techqa.SPLITS[TEST_SPLIT] = "v1.0/techqa_v1.0.jsonl"
        try:
            yield
        finally:
            techqa.TECHQA_DIR = old_dir
            techqa.SPLITS.clear()
            techqa.SPLITS.update(old_splits)

    def pilot(self, **kw) -> Pilot:
        args = dict(manifest_pins=self.m_pins, answers_pins=self.a_pins, retired=self.RETIRED,
                    frame_n=None, techqa_dir=self.techqa)
        args.update(kw)
        return pilot_side(self.tb, self.inputs, self.t6, **args)

    def v1(self, spec: Optional[Mapping] = None) -> V1:
        with self.techqa_here():
            return load_v1(self.tb, dict(spec or self.spec))

    def run(self, backends=None, pilot=None, v1=None, per_kind=2, repeat_n=1):
        return run_t8(self.tb, pilot or self.pilot(), v1 or self.v1(),
                      backends or self.backends(), self.roots, self.t8, self.lock,
                      per_kind=per_kind, repeat_n=repeat_n)

    def close(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


class _Base(unittest.TestCase):
    tb = None

    @classmethod
    def setUpClass(cls):
        cls.tb = load_t6b()

    def setUp(self):
        del _lines[:]

    def text(self) -> str:
        return "\n".join(_lines)


class TestRegistry(_Base):
    def test_order_and_names(self):
        self.assertEqual(dr.DATASETS[:3], ("triviaqa", "hotpotqa", "commonsenseqa"))
        self.assertEqual(dr.DATASETS[3:], tuple("techqa_" + d for d in techqa.DOMAINS))
        self.assertEqual(len(set(dr.DATASETS)), 10)
        self.assertTrue(all(d in techqa.DATASETS for d in dr.TECHQA))
        self.assertEqual(set(dr.FAMILY), set(dr.DATASETS))
        self.assertEqual(set(dr.MATCHER), set(dr.DATASETS))
        self.assertEqual([dr.FAMILY[d] for d in dr.DATASETS],
                         ["fact", "fact", "commonsense"] + ["technical"] * 7)
        self.assertEqual([dr.MATCHER[d] for d in dr.DATASETS], ["string"] * 3 + [tm.VERSION] * 7)
        self.assertEqual(set(dr.MATCHER_NOTE), set(dr.MATCHER.values()))

    def test_techqa_folders_are_t6bs(self):
        for arm in dr.ARMS:
            for name in dr.TECHQA:
                item = {"qid": "x_00001", "domain": techqa.DATASETS[name]}
                self.assertEqual(dr.traj_path(arm, name, "x_00001"), tp.traj_path(arm, item))

    def test_fact_folders_are_the_certified_steps(self):
        src = (HERE / "step19c_features.py").read_text(encoding="utf-8")
        tree = _ast.parse(src)
        found = {}
        for node in tree.body:
            if isinstance(node, _ast.Assign) and isinstance(node.targets[0], _ast.Name):
                found[node.targets[0].id] = node.value
        self.assertEqual(_ast.literal_eval(found["SUBDIR"]), dr.PHASEC_SUBDIR)
        self.assertEqual(_ast.unparse(found["LLADA_ROOT"]),
                         'config.TRAJ_DIR / "phasec" / config.RUN_TAG'.replace('"', "'"))
        self.assertIn("phasec_dream", _ast.unparse(found["DREAM_ROOT"]))
        self.assertEqual(dr.ROOTS["llada"]["phasec"], config.TRAJ_DIR / "phasec" / config.RUN_TAG)
        self.assertEqual(dr.ROOTS["dream"]["phasec"],
                         config.TRAJ_DIR / "phasec_dream" / f"dream_g{config.GEN_LENGTH}"
                                                           f"s{config.DENOISING_STEPS}_origin")

    def test_one_basis_per_cell(self):
        from src import label_failure_mode as lfm
        fitted = {(a, d) for a in dr.ARMS for d in dr.DATASETS if dr.mode_rule_basis(a, d) == "fitted"}
        self.assertEqual(fitted, set(lfm.CALIBRATED))
        self.assertEqual(set(lfm.CALIBRATED), {(a, d) for a in ("llada", "dream")
                                               for d in ("triviaqa", "hotpotqa")})
        transfer = {(a, d) for a in dr.ARMS for d in dr.DATASETS
                    if dr.mode_rule_basis(a, d) == "transfer"}
        self.assertEqual(transfer, {(a, d) for a in dr.ARMS for d in dr.TECHQA})
        self.assertEqual([d for d in dr.DATASETS if dr.mode_rule_basis("llada", d) == "none"],
                         ["commonsenseqa"])
        with self.assertRaises(ValueError):
            dr.mode_rule_basis("gpt", "triviaqa")
        with self.assertRaises(ValueError):
            dr.traj_dir("llada", "squad")

    def test_classify_is_the_certified_rule(self):
        from src import label_failure_mode as lfm
        rows = [dict(stable_top3=0.9, cands_top3=1.0, q_overlap=0.1, copy_run=0, truncated=False,
                     gold_ever=False, gold_testable=True),
                dict(stable_top3=0.1, cands_top3=5.0, q_overlap=0.1, copy_run=0, truncated=False,
                     gold_ever=False, gold_testable=True),
                dict(stable_top3=0.5, cands_top3=2.0, q_overlap=0.1, copy_run=0, truncated=False,
                     gold_ever=True, gold_testable=True),
                dict(stable_top3=0.5, cands_top3=2.0, q_overlap=0.9, copy_run=9, truncated=False,
                     gold_ever=False, gold_testable=True),
                dict(stable_top3=0.5, cands_top3=2.0, q_overlap=0.1, copy_run=0, truncated=True,
                     gold_ever=False, gold_testable=True)]
        for arm in dr.ARMS:
            for d in ("triviaqa", "techqa_physics", "techqa_programming"):
                self.assertEqual([dr.classify(r, arm, d) for r in rows],
                                 [lfm.classify(r, arm) for r in rows])
            with self.assertRaisesRegex(ValueError, "no basis"):       # the registry's own refusal
                dr.classify(rows[0], arm, "commonsenseqa")

    def test_v1_spec_is_checked(self):
        self.assertIn("not frozen", dr.check_v1_spec(None))
        good = {"split": "v1", "manifest": "v1.0/x.sha256", "manifest_sha256": "a" * 64,
                "counts": {d: 2 for d in dr.TECHQA}, "total": 14, "upload": "v1.0",
                "counts_by_kind": {"grounded": 8, "computed": 4, "executed": 2}}
        self.assertIsNone(dr.check_v1_spec(good))
        for change in ({"total": 15}, {"manifest_sha256": "xyz"}, {"manifest_sha256": "A" * 64},
                       {"counts": {d: 2 for d in dr.TECHQA[:6]}}, {"extra": 1},
                       {"counts": {**good["counts"], "techqa_cs": 0, "techqa_physics": 4}},
                       {"counts": {**good["counts"], "techqa_cs": 2.0}},
                       {"counts_by_kind": {"grounded": 12, "computed": 2}},
                       {"counts_by_kind": {"grounded": 9, "computed": 3, "executed": 2.0}},
                       {"counts_by_kind": {"grounded": 14, "computed": 0, "executed": 0}},
                       {"counts_by_kind": {"grounded": 9, "computed": 4, "executed": 2}},
                       {"counts": {**{d: 2 for d in dr.TECHQA[:6]}, "techqa_astronomy": 2}},
                       {"counts_by_kind": {"grounded": 8, "computed": 4, "guessed": 2}}):
            self.assertIsNotNone(dr.check_v1_spec({**good, **change}), change)
        no_upload = dict(good)
        del no_upload["upload"]
        self.assertIsNotNone(dr.check_v1_spec(no_upload))


class TestT8(_Base):
    def setUp(self):
        super().setUp()
        self.w = World(self.tb)
        del _lines[:]

    def tearDown(self):
        self.w.close()

    # ---- LOCK 3 alone -------------------------------------------------------
    def test_lock3_alone_passes_and_writes_nothing(self):
        before = _tree(self.w.tmp)
        code, runs = run_lock3_only(self.tb, self.w.pilot(), self.w.backends(), self.w.roots,
                                    self.w.lock, per_kind=2, repeat_n=2)
        self.assertEqual(code, 0, self.text())
        for r in runs.values():
            self.assertTrue(r.lock3.passed)
            self.assertEqual(len(r.lock3.qids), 6)
            self.assertEqual(sum(r.lock3.repeat.values()), 2)
        self.assertEqual(_tree(self.w.tmp), before)

    def test_regen_sample(self):
        pilot = self.w.pilot()
        for arm in tp.ARMS:
            s = regen_sample(pilot, arm, 2)
            self.assertEqual([tp.kind_of(it) for it in s], ["grounded"] * 2 + ["computed"] * 2
                             + ["executed"] * 2)
            self.assertTrue(all(it["qid"] in pilot.frame for it in s))
            self.assertEqual(s, regen_sample(pilot, arm, 2))
            grounded = sorted((q for q in pilot.frame if tp.kind_of(pilot.items[q]) == "grounded"),
                              key=lambda q: sha256_bytes((REGEN_PREFIX + arm + ":" + q).encode()))
            self.assertEqual([it["qid"] for it in s[:2]], grounded[:2])
        frame_grounded = [q for q in pilot.frame if tp.kind_of(pilot.items[q]) == "grounded"]
        orders = {arm: sorted(frame_grounded, key=lambda q, a=arm: sha256_bytes(
            (REGEN_PREFIX + a + ":" + q).encode())) for arm in tp.ARMS}
        self.assertNotEqual(orders["llada"], orders["dream"])     # the arm is in the key
        self.assertNotIn("chem_10001", [it["qid"] for a in tp.ARMS for it in regen_sample(pilot, a, 2)])
        with self.assertRaises(Stop):                              # 2 executed items in the frame
            regen_sample(pilot, "llada", 3)
        one = Pilot(pilot.items, pilot.records, sorted(set(pilot.frame) - {"eng_20001"}),
                    pilot.retired, pilot.manifests)
        with self.assertRaises(Stop):                              # the frame, not S1, is drawn from
            regen_sample(one, "llada", 3)

    def test_lock3_float_drift_fails_and_generates_nothing_for_that_model(self):
        class Drift(self.tb._SeedingStub):
            def generate(self, rec, seed):
                t = super().generate(rec, seed)
                t.pred_probs = (t.pred_probs * np.float32(1.000001)).astype(np.float32)
                return t
        b = self.w.backends()
        b["llada"] = Drift("llada", self.w.answer_of)
        code, runs = self.w.run(b)
        self.assertEqual(code, 1)
        l3 = runs["llada"].lock3
        self.assertFalse(l3.passed)
        self.assertEqual(len(l3.categories["floats"]), 6)
        self.assertGreater(l3.max_float_diff, 0)
        self.assertIn("LOCK 3", runs["llada"].stopped)
        self.assertEqual(runs["llada"].generated, 0)
        self.assertFalse(tp.traj_path("llada", self.w.new["phy_10002"], self.w.roots).exists())
        self.assertTrue(runs["dream"].passed)
        self.assertIn("only floating-point", lock3_reading(l3))

    def test_lock3_answer_drift_is_a_final_difference(self):
        b = self.w.backends()
        b["dream"] = self.tb._SeedingStub("dream", lambda q: "changed")
        code, runs = run_lock3_only(self.tb, self.w.pilot(), b, self.w.roots, self.w.lock,
                                    per_kind=2, repeat_n=1)
        self.assertEqual(code, 1)
        self.assertEqual(len(runs["dream"].lock3.categories["final"]), 6)
        self.assertIn("deterministic but", lock3_reading(runs["dream"].lock3))

    def test_lock3_tells_nondeterminism_apart(self):
        class Noisy(self.tb._SeedingStub):
            calls = 0

            def generate(self, rec, seed):
                t = super().generate(rec, seed)
                Noisy.calls += 1
                t.entropy = t.entropy + np.float32(Noisy.calls * 1e-3)
                return t
        b = self.w.backends()
        b["llada"] = Noisy("llada", self.w.answer_of)
        _, runs = run_lock3_only(self.tb, self.w.pilot(), b, self.w.roots, self.w.lock,
                                 per_kind=2, repeat_n=2)
        r = runs["llada"].lock3
        self.assertFalse(r.passed)
        self.assertEqual(sum(r.repeat.values()), 0)
        self.assertIn("not deterministic", lock3_reading(r))

    def test_lock3_meta_difference(self):
        class OtherSeed(self.tb._SeedingStub):
            def generate(self, rec, seed):
                t = super().generate(rec, seed)
                t.seed = seed + 1
                return t
        class OtherPrompt(self.tb._SeedingStub):
            def generate(self, rec, seed):
                t = super().generate(rec, seed)
                t.prompt_ids = list(t.prompt_ids) + [7]
                return t
        b = self.w.backends()
        b["llada"] = OtherSeed("llada", self.w.answer_of)
        b["dream"] = OtherPrompt("dream", self.w.dream_answer_of)
        _, runs = run_lock3_only(self.tb, self.w.pilot(), b, self.w.roots, self.w.lock,
                                 per_kind=2, repeat_n=1)
        for a in tp.ARMS:
            self.assertEqual(len(runs[a].lock3.categories["meta"]), 6)
            self.assertIn("inputs differ", lock3_reading(runs[a].lock3))

    def test_lock3_other_model_or_shape_is_meta(self):
        class OtherModel(self.tb._SeedingStub):
            def generate(self, rec, seed):
                t = super().generate(rec, seed)
                t.model_id = "someone/Other-8B"
                return t

        class OtherShape(self.tb._SeedingStub):
            def generate(self, rec, seed):
                t = super().generate(rec, seed)
                t.entropy = np.concatenate([t.entropy, t.entropy[-1:]], axis=0)
                return t
        b = self.w.backends()
        b["llada"] = OtherModel("llada", self.w.answer_of)
        b["dream"] = OtherShape("dream", self.w.dream_answer_of)
        _, runs = run_lock3_only(self.tb, self.w.pilot(), b, self.w.roots, self.w.lock,
                                 per_kind=2, repeat_n=1)
        for a in tp.ARMS:
            self.assertEqual(len(runs[a].lock3.categories["meta"]), 6)
            self.assertFalse(runs[a].lock3.passed)
        path = tp.traj_path("llada", self.w.items["phy_10001"], self.w.roots)
        stored, other = logging_patch.Trajectory.load(path), logging_patch.Trajectory.load(path)
        self.assertEqual(compare_traj(self.tb, stored, other, "llada")["category"], "exact")
        other.model_id = "someone/Other-8B"
        self.assertEqual(compare_traj(self.tb, stored, other, "llada")["meta"], ["model"])
        other = logging_patch.Trajectory.load(path)
        other.pred_ids = other.pred_ids[:-1]
        d = compare_traj(self.tb, stored, other, "llada")
        self.assertEqual((d["category"], d["meta"]), ("meta", ["shape"]))

    def test_lock3_needs_items_and_counts_only_its_own_hook_errors(self):
        self.assertFalse(Lock3("llada").passed)                    # nothing compared
        self.assertFalse(ArmRun("llada", written="written", stopped="LOCK 4: x").passed)
        b = self.w.backends()["llada"]
        load_once(b)
        b.hook_errors["left over"] = 1
        r = lock3(self.tb, "llada", b, self.w.pilot(), self.w.roots, per_kind=2, repeat_n=1)
        self.assertTrue(r.passed)
        self.assertEqual(b.hook_errors, {})                         # generation starts clean

    def test_lock3_path_difference(self):
        class OtherOrder(self.tb._SeedingStub):
            def generate(self, rec, seed):
                t = super().generate(rec, seed)
                t.mask_state = t.mask_state.copy()
                t.mask_state[0, -1] = 0
                return t
        b = self.w.backends()
        b["dream"] = OtherOrder("dream", self.w.dream_answer_of)
        _, runs = run_lock3_only(self.tb, self.w.pilot(), b, self.w.roots, self.w.lock,
                                 per_kind=2, repeat_n=1)
        self.assertEqual(len(runs["dream"].lock3.categories["path"]), 6)
        self.assertTrue(runs["llada"].lock3.passed)

    def test_lock3_needs_the_repeat_and_no_hook_error(self):
        class Flaky(self.tb._SeedingStub):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.seen = set()

            def generate(self, rec, seed):
                t = super().generate(rec, seed)
                if rec.qid in self.seen:
                    t.entropy = t.entropy + np.float32(0.5)
                self.seen.add(rec.qid)
                return t

        class Hooky(self.tb._SeedingStub):
            def generate(self, rec, seed):
                self.hook_errors[rec.qid] = 1
                return super().generate(rec, seed)
        b = self.w.backends()
        b["llada"] = Flaky("llada", self.w.answer_of)
        b["dream"] = Hooky("dream", self.w.dream_answer_of)
        code, runs = run_lock3_only(self.tb, self.w.pilot(), b, self.w.roots, self.w.lock,
                                    per_kind=2, repeat_n=2)
        self.assertEqual(code, 1)
        l, d = runs["llada"].lock3, runs["dream"].lock3
        self.assertEqual((len(l.categories["exact"]), sum(l.repeat.values()), l.passed), (6, 0, False))
        self.assertEqual((len(d.categories["exact"]), len(d.hook_errors), d.passed), (6, 6, False))

    def test_lock3_alone_needs_dreams_gate(self):
        self.w.lock.rmdir()
        with self.assertRaises(Stop):
            run_lock3_only(self.tb, self.w.pilot(), self.w.backends(), self.w.roots, self.w.lock,
                           per_kind=2)

    # ---- the full run ---------------------------------------------------------
    def test_full_run_then_resume(self):
        b1 = self.w.backends()
        code, runs = self.w.run(b1)
        self.assertEqual([b1[a].loads for a in tp.ARMS], [1, 1])     # loaded once per model
        self.assertEqual(code, 0, self.text())
        for a in tp.ARMS:
            r = runs[a]
            self.assertEqual((r.generated, r.written, r.verified), (6, "written", 17))
            self.assertEqual((r.todo, r.before), (6, 0))
            self.assertTrue(r.lock3.passed)
        doc = json.loads(manifest_path("llada", self.w.t8).read_text(encoding="utf-8"))
        self.assertEqual(doc["origin"], {"T6b": 11, "T8": 6})
        self.assertEqual([x["qid"] for x in doc["items"]], sorted(it["qid"] for it in self.w.v1_items))
        self.assertEqual(sum(doc["counts"].values()), 17)
        b2 = self.w.backends()
        code2, runs2 = self.w.run(b2)
        self.assertEqual(code2, 0, self.text())
        for a in tp.ARMS:
            self.assertEqual((runs2[a].generated, runs2[a].written, runs2[a].lock3), (0, "unchanged", None))
            self.assertEqual(b2[a].loads, 0)
            self.assertEqual(runs2[a].manifest_sha, runs[a].manifest_sha)

    def test_pilot_rows_are_t6bs_and_files_untouched(self):
        pilot_files = {a: {q: sha256_bytes(tp.traj_path(a, self.w.items[q], self.w.roots).read_bytes())
                           for q in self.w.items} for a in tp.ARMS}
        code, _ = self.w.run()
        self.assertEqual(code, 0, self.text())
        for a in tp.ARMS:
            m6 = {x["qid"]: x for x in json.loads(tp.manifest_path(a, self.w.t6).read_text(
                encoding="utf-8"))["items"]}
            a6 = {x["qid"]: x for x in _jsonl(tp.answers_path(a, self.w.t6).read_bytes())[1:]}
            m8 = {x["qid"]: x for x in json.loads(manifest_path(a, self.w.t8).read_text(
                encoding="utf-8"))["items"]}
            a8 = {x["qid"]: x for x in _jsonl(answers_path(a, self.w.t8).read_bytes())[1:]}
            for q in self.w.items:
                if q in self.w.RETIRED:
                    self.assertNotIn(q, m8)
                    continue
                self.assertEqual({k: v for k, v in m8[q].items() if k != "origin"}, m6[q])
                self.assertEqual(m8[q]["origin"], "T6b")
                self.assertEqual(a8[q], a6[q])
            self.assertEqual(m8["phy_10002"]["origin"], "T8")
            self.assertEqual(m8["phy_10002"]["seed"], tp.seed_for("phy_10002"))
            now = {q: sha256_bytes(tp.traj_path(a, self.w.items[q], self.w.roots).read_bytes())
                   for q in self.w.items}
            self.assertEqual(now, pilot_files[a])

    def test_report_and_runlog_are_blind(self):
        code, runs = self.w.run()
        self.assertEqual(code, 0)
        for r in runs.values():
            report_arm(r, 17)
            report_lock3(r.lock3)
        entry = json.dumps(runlog_entry("full", runs, {"python": "x"}, code))
        text = self.text() + entry
        _, runs3 = run_lock3_only(self.tb, self.w.pilot(), self.w.backends(), self.w.roots,
                                  self.w.lock, per_kind=2)
        for r in runs3.values():
            report_lock3(r.lock3)
            say(lock3_reading(r.lock3))
        text = self.text() + entry + json.dumps(runlog_entry("lock3", runs3, {}, 0))
        for secret in (SECRET_Q, SECRET_GOLD, SECRET_ANSWER, SECRET_NEW_Q, SECRET_NEW_ANSWER,
                       "zyxwvut", "Quuxonium", "Frobnium", "qwertyz", "Glarbine"):
            self.assertNotIn(secret, text)
        self.assertIn(SECRET_NEW_ANSWER, answers_path("llada", self.w.t8).read_text(encoding="utf-8"))
        self.assertIn("Glarbine", answers_path("dream", self.w.t8).read_text(encoding="utf-8"))

    def test_runlog_appends(self):
        code, runs = self.w.run()
        append_runlog(self.w.t8, runlog_entry("full", runs, {}, code))
        append_runlog(self.w.t8, runlog_entry("lock3", runs, {}, code))
        rows = _jsonl((self.w.t8 / RUNLOG_NAME).read_bytes())
        self.assertEqual([r["mode"] for r in rows], ["full", "lock3"])
        self.assertEqual(rows[0]["arms"]["llada"]["generated"], 6)

    # ---- LOCK 1 and LOCK 2 ----------------------------------------------------
    def test_changed_pilot_file_stops_before_anything(self):
        path = tp.traj_path("llada", self.w.items["phy_20001"], self.w.roots)
        t = logging_patch.Trajectory.load(path)
        t.entropy = t.entropy + np.float32(1.0)
        t.save(path)
        with self.assertRaises(Stop) as cm:
            self.w.run()
        self.assertIn("changed since T6b", str(cm.exception))
        self.assertFalse(tp.traj_path("dream", self.w.new["phy_10002"], self.w.roots).exists())
        with self.assertRaises(Stop):
            run_lock3_only(self.tb, self.w.pilot(), self.w.backends(), self.w.roots, self.w.lock,
                           per_kind=2)

    def test_changed_pilot_question_stops(self):
        items = [dict(it) for it in self.w.v1_items]
        items[0] = {**items[0], "question": items[0]["question"] + " Really?"}
        self.w.write_v1(items)
        with self.assertRaises(Stop) as cm:
            self.w.run()
        self.assertIn("D5", str(cm.exception))

    def test_retired_item_in_v1_stops(self):
        self.w.write_v1(self.w.v1_items + [self.w.items["chem_10001"]])
        with self.assertRaises(Stop) as cm:
            self.w.run()
        self.assertIn("replaced by T5d", str(cm.exception))

    def test_missing_pilot_item_stops(self):
        self.w.write_v1([it for it in self.w.v1_items if it["qid"] != "eng_10001"])
        with self.assertRaises(Stop) as cm:
            self.w.run()
        self.assertIn("missing", str(cm.exception))

    def test_v1_loader_and_duplicates(self):
        real = data.load_records

        def short(name, *a, **k):
            return [r for r in real(name, *a, **k) if r.qid != "bio_10002"]
        data.load_records = short
        try:
            with self.assertRaises(Stop) as cm:
                self.w.v1()
            self.assertIn("returns", str(cm.exception))
        finally:
            data.load_records = real
        self.w.write_v1(self.w.v1_items + [self.w.new["bio_10002"]])
        with self.assertRaises(Stop) as cm:
            self.w.v1()
        self.assertIn("twice", str(cm.exception))

    def test_v1_records_are_the_loaders_and_pass_t6bs_checks(self):
        real_read, real_load, real_check = techqa.read_split, data.load_records, self.tb.check_records
        try:
            techqa.read_split = lambda split: [dict(it, domain="astrology") if it["qid"] == "bio_10002"
                                               else it for it in real_read(split)]
            with self.assertRaises(Stop) as cm:
                self.w.v1()
            self.assertIn("not a techqa domain", str(cm.exception))
            techqa.read_split = lambda split: [
                dict(it, source=dict(it["source"], kind="guessed")) if it["qid"] == "bio_10002"
                else it for it in real_read(split)]
            with self.assertRaises(Stop) as cm:
                self.w.v1()
            self.assertIn("not a techqa kind", str(cm.exception))
            techqa.read_split = real_read

            def edited(name, *a, **k):
                out = real_load(name, *a, **k)
                for r in out:
                    if r.qid == "bio_10002":
                        r.question = r.question + " (edited)"
                return out
            data.load_records = edited
            with self.assertRaises(Stop) as cm:
                self.w.v1()
            self.assertIn("differently", str(cm.exception))
            data.load_records = real_load

            calls = []
            self.tb.check_records = lambda items, records, via_loader: (
                calls.append((len(items), len(records), via_loader)) or ["  quality   : (checked)"])
            v1 = self.w.v1()
            n = len(self.w.v1_items)
            self.assertEqual(calls, [(n, n, False)])
            self.assertIn("  quality   : (checked)", v1.notes)
        finally:
            techqa.read_split, data.load_records, self.tb.check_records = real_read, real_load, real_check

    def test_lock5_needs_every_v1_item_in_the_list(self):
        global verify_all
        real = verify_all

        def short(tb, arm, backend, v1, roots):
            res, decoder, rows, answers = real(tb, arm, backend, v1, roots)
            return (res, decoder, [r for r in rows if r["qid"] != "phy_10002"],
                    [r for r in answers if r["qid"] != "phy_10002"])
        verify_all = short
        try:
            code, runs = self.w.run()
        finally:
            verify_all = real
        self.assertEqual(code, 1)
        for a in tp.ARMS:
            self.assertIn("LOCK 5", runs[a].stopped)
            self.assertFalse(manifest_path(a, self.w.t8).exists())

    def test_v1_pins_and_files(self):
        with self.assertRaises(Stop):
            self.w.v1({**self.w.spec, "manifest_sha256": "0" * 64})
        counts = dict(self.w.spec["counts"])
        counts["techqa_cs"], counts["techqa_physics"] = counts["techqa_cs"] + 1, counts["techqa_physics"] - 1
        with self.assertRaises(Stop) as cm:                         # per dataset, same total
            self.w.v1({**self.w.spec, "counts": counts})
        self.assertIn("the freeze recorded", str(cm.exception))
        kinds = dict(self.w.spec["counts_by_kind"])
        kinds["grounded"], kinds["computed"] = kinds["grounded"] - 1, kinds["computed"] + 1
        with self.assertRaises(Stop) as cm:                         # the kinds are checked too
            self.w.v1({**self.w.spec, "counts_by_kind": kinds})
        self.assertIn("the freeze recorded", str(cm.exception))
        (self.w.techqa / "v1.0" / "techqa_v1.0.jsonl").write_text("{}\n", encoding="utf-8")
        with self.assertRaises(Stop) as cm:
            self.w.v1()
        self.assertIn("does not match", str(cm.exception))
        (self.w.techqa / "v1.0" / "techqa_v1.0.jsonl").unlink()
        with self.assertRaises(Stop) as cm:
            self.w.v1()
        self.assertIn("is missing", str(cm.exception))
        with self.assertRaises(Stop):
            self.w.v1(None)

    def test_split_must_be_the_manifested_file(self):
        other = self.w.techqa / "v1.0" / "other.jsonl"
        other.write_bytes((self.w.techqa / "v1.0" / "techqa_v1.0.jsonl").read_bytes())
        with self.w.techqa_here():
            techqa.SPLITS[TEST_SPLIT] = "v1.0/other.jsonl"
            with self.assertRaises(Stop) as cm:
                load_v1(self.tb, self.w.spec)
        self.assertIn("does not list", str(cm.exception))

    def test_t6b_seals_and_code_pins(self):
        with self.assertRaises(Stop):
            self.w.pilot(manifest_pins={"llada": "0" * 64, "dream": "0" * 64})
        with self.assertRaises(Stop):
            self.w.pilot(answers_pins={"llada": "0" * 64, "dream": "0" * 64})
        with self.assertRaises(Stop):
            load_t6b(pin="0" * 64)
        with self.assertRaises(Stop):
            check_code(self.tb, pins={"src/logging_patch.py": "0" * 64})
        self.assertTrue(any("samplers" in x for x in check_code(self.tb)))
        with self.assertRaises(Stop):
            self.w.pilot(retired=["bio_99999"])
        with self.assertRaises(Stop):
            self.w.pilot(frame_n=342)
        global PILOT_MODULE_SHA256
        old = PILOT_MODULE_SHA256
        PILOT_MODULE_SHA256 = "0" * 64
        try:
            with self.assertRaises(Stop):
                check_code(self.tb)
        finally:
            PILOT_MODULE_SHA256 = old
        old_len = config.GEN_LENGTH
        config.GEN_LENGTH = 128
        try:
            with self.assertRaises(Stop):
                check_code(self.tb)
        finally:
            config.GEN_LENGTH = old_len

    def _reseal(self, arm: str, kind: str, change: Callable[[list], list]) -> dict:
        """Rewrite one of T6b's files through `change`; return the new pins."""
        if kind == "manifest":
            path = tp.manifest_path(arm, self.w.t6)
            doc = json.loads(path.read_text(encoding="utf-8"))
            doc["items"] = change(doc["items"])
            path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        else:
            path = tp.answers_path(arm, self.w.t6)
            rows = _jsonl(path.read_bytes())
            body = change(rows[1:])
            rows = [{**rows[0], "n": len(body)}] + body
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        pins = dict(self.w.m_pins if kind == "manifest" else self.w.a_pins)
        pins[arm] = sha256_bytes(path.read_bytes())
        return pins

    def test_t6b_files_must_be_whole(self):
        pins = self._reseal("dream", "answers", lambda rows: rows[1:])
        with self.assertRaises(Stop) as cm:
            self.w.pilot(answers_pins=pins)
        self.assertIn("one answer per S1 item", str(cm.exception))
        pins = self._reseal("llada", "manifest", lambda rows: rows[::-1])
        with self.assertRaises(Stop) as cm:
            self.w.pilot(manifest_pins=pins)
        self.assertIn("in order", str(cm.exception))

    def test_t6b_manifest_must_be_the_models_own(self):
        path = tp.manifest_path("llada", self.w.t6)
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["arm"] = "dream"
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        pins = dict(self.w.m_pins, llada=sha256_bytes(path.read_bytes()))
        with self.assertRaises(Stop) as cm:
            self.w.pilot(manifest_pins=pins)
        self.assertIn("is not T6b's manifest for llada", str(cm.exception))

    def test_t6b_answers_header_counts_its_rows(self):
        path = tp.answers_path("llada", self.w.t6)
        rows = _jsonl(path.read_bytes())
        rows[0]["n"] += 1
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        pins = dict(self.w.a_pins, llada=sha256_bytes(path.read_bytes()))
        with self.assertRaises(Stop) as cm:
            self.w.pilot(answers_pins=pins)
        self.assertIn("not T6b's answers file", str(cm.exception))

    def test_crlf_copies_match_their_pins(self):
        """A Windows checkout may hold CRLF copies; every pin is on the LF text."""
        def crlf(src, dst: Path) -> Path:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(Path(src).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            return dst
        t6b = crlf(T6B_SCRIPT, self.w.tmp / "crlf" / "scripts" / T6B_SCRIPT.name)
        self.assertNotEqual(sha256_bytes(t6b.read_bytes()), T6B_SHA256)
        name = "stepT6b_generate_for_t8"
        saved, path_before = sys.modules.get(name), list(sys.path)
        try:
            self.assertTrue(hasattr(load_t6b(t6b), "verify_arm"))
        finally:
            sys.path[:] = path_before
            if saved is not None:
                sys.modules[name] = saved
        other = self.w.tmp / "crlf_other"
        self.assertEqual(lf_sha256(crlf(tp.__file__, other / "techqa_pilot.py")), PILOT_MODULE_SHA256)
        for rel, pin in SAMPLER_DIGESTS.items():
            self.assertEqual(code_digest(crlf(config.REPO_ROOT / rel, other / Path(rel).name)), pin)

    def test_lock2_reads_t6bs_file_names_and_needs_every_file(self):
        def rename(rows):
            rows = [dict(r) for r in rows]
            rows[0]["file"] = "elsewhere.npz"
            return rows
        pins = self._reseal("llada", "manifest", rename)
        with self.assertRaises(Stop) as cm:
            run_lock3_only(self.tb, self.w.pilot(manifest_pins=pins), self.w.backends(),
                           self.w.roots, self.w.lock, per_kind=2)
        self.assertIn("another file", str(cm.exception))
        tp.traj_path("dream", self.w.items["math_10001"], self.w.roots).unlink()
        with self.assertRaises(Stop) as cm:
            self.w.run(pilot=self.w.pilot(manifest_pins=pins))
        self.assertIn("LOCK 2", str(cm.exception))

    def test_hook_error_in_generation_fails_lock4(self):
        new = set(self.w.new)

        class Hooky(self.tb._SeedingStub):
            def generate(self, rec, seed):
                if rec.qid in new:
                    self.hook_errors[rec.qid] = 1
                return super().generate(rec, seed)
        b = self.w.backends()
        b["dream"] = Hooky("dream", self.w.dream_answer_of)
        code, runs = self.w.run(b)
        self.assertEqual(code, 1)
        self.assertTrue(runs["dream"].lock3.passed)
        self.assertIn("hook errors", runs["dream"].stopped)
        self.assertFalse(manifest_path("dream", self.w.t8).exists())

    def test_check_mode_in_a_test_world(self):
        global PILOT_RETIRED, PILOT_FRAME_N, T6B_MANIFEST_SHA256, T6B_ANSWERS_SHA256, CHECK_REPORT
        saved = (PILOT_RETIRED, PILOT_FRAME_N, T6B_MANIFEST_SHA256, T6B_ANSWERS_SHA256,
                 CHECK_REPORT, tp.T6_DIR, dr.TECHQA_V1, self.tb.load_inputs)
        PILOT_RETIRED, PILOT_FRAME_N = tuple(self.w.RETIRED), 11
        T6B_MANIFEST_SHA256, T6B_ANSWERS_SHA256 = self.w.m_pins, self.w.a_pins
        CHECK_REPORT = self.w.tmp / "check.txt"
        tp.T6_DIR = self.w.t6
        global load_t6b
        real_load = load_t6b
        load_t6b = lambda *a, **k: self.tb
        self.tb.load_inputs = lambda: self.w.inputs
        try:
            with self.w.techqa_here():
                dr.TECHQA_V1 = None
                self.assertEqual(run_check(), 0)
                self.assertIn("full run     : NOT READY", self.text())
                self.assertIn("LOCK 3 alone : READY", self.text())
                del _lines[:]
                T6B_MANIFEST_SHA256 = {"llada": "0" * 64, "dream": "0" * 64}
                self.assertEqual(run_check(), 1)
                self.assertIn("not the 0000000000000000... T6b sealed", self.text())
                T6B_MANIFEST_SHA256 = self.w.m_pins
                del _lines[:]
                dr.TECHQA_V1 = dict(self.w.spec)
                self.assertEqual(run_check(), 0)
                self.assertIn("full run     : READY", self.text())
                self.assertIn("6 to generate per model", self.text())
                for secret in ("zyxwvut", "Quuxonium", "Frobnium", "qwertyz", "Glarbine"):
                    self.assertNotIn(secret, self.text())
                del _lines[:]
                PILOT_RETIRED = ("bio_10001",)
                self.assertEqual(run_check(), 1)
                self.assertIn("NOT READY", self.text())
        finally:
            (PILOT_RETIRED, PILOT_FRAME_N, T6B_MANIFEST_SHA256, T6B_ANSWERS_SHA256,
             CHECK_REPORT, tp.T6_DIR, dr.TECHQA_V1, self.tb.load_inputs) = saved
            load_t6b = real_load

    def test_freeze_record(self):
        from src import freeze
        rec = freeze.code_record(freeze.SRC_DIR, freeze.SCRIPTS_DIR, config.REPO_ROOT)
        path = self.w.tmp / "frozen.json"
        old = freeze.MANIFEST_PATH
        freeze.MANIFEST_PATH = path
        try:
            self.assertIn("not here", check_freeze_record()[0])
            global on_modal
            real_on_modal = on_modal
            on_modal = lambda: True
            try:
                with self.assertRaises(Stop) as cm:
                    check_freeze_record()
                self.assertIn("missing on the outputs Volume", str(cm.exception))
            finally:
                on_modal = real_on_modal
            doc = {"schema": freeze.SCHEMA_VERSION, "frozen_by": freeze.FREEZE_STEP, "code": rec}
            path.write_text(json.dumps(doc), encoding="utf-8")
            line = check_freeze_record()[0]
            self.assertIn("logging_patch unchanged", line)
            self.assertIn("step13c_dream_port.py unchanged", line)
            objects = rec["src"]["src/logging_patch.py"]["objects"]
            objects["def get_num_transfer_tokens"] = "0" * 64
            rec["src"]["src/logging_patch.py"]["file_sha256"] = "0" * 64
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(Stop) as cm:
                check_freeze_record()
            self.assertIn("logging_patch.py changed", str(cm.exception))
            path.write_text(json.dumps({**doc, "schema": 99}), encoding="utf-8")
            with self.assertRaises(Stop):
                check_freeze_record()
        finally:
            freeze.MANIFEST_PATH = old

    def test_t5c_cross_check(self):
        checks = self.w.techqa / "checks"
        checks.mkdir(parents=True)

        def write(invalid, fmt=T5C_FORMAT, drop=()):
            rows = [{"kind": "header", "format": fmt}] + [
                {"qid": q, "s1": True, "status": "invalid" if q in invalid else "valid"}
                for q in sorted(self.w.items) if q not in drop]
            b = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
            (checks / "t5c_items.jsonl").write_bytes(b)
            (checks / "t5c.sha256").write_text(f"{sha256_bytes(b)}  t5c_items.jsonl\n",
                                               encoding="utf-8")
        write(self.w.RETIRED)
        self.assertTrue(any("marks exactly" in n for n in self.w.pilot().notes))
        for args, why in ((dict(invalid=["bio_10001"]), "are not the pinned"),
                          (dict(invalid=self.w.RETIRED, fmt="other/1"), "is not T5c's items file"),
                          (dict(invalid=self.w.RETIRED, drop=["bio_10001"]), "are not the S1 items")):
            write(**args)
            with self.assertRaises(Stop) as cm:
                self.w.pilot()
            self.assertIn(why, str(cm.exception))
        write(self.w.RETIRED)
        (checks / "t5c.sha256").write_text("0" * 64 + "  t5c_items.jsonl\n", encoding="utf-8")
        with self.assertRaises(Stop) as cm:
            self.w.pilot()
        self.assertIn("does not match its manifest", str(cm.exception))

    # ---- LOCK 4 and LOCK 5 ----------------------------------------------------
    def test_bad_new_trajectory_fails_lock4_and_writes_no_manifest(self):
        code, runs = self.w.run(self.w.backends(faults={"cs_20001": "reconstruct"}))
        self.assertEqual(code, 1)
        for a in tp.ARMS:
            self.assertIn("LOCK 4", runs[a].stopped)
            self.assertEqual(runs[a].failures.get("reconstruct"), ["cs_20001"])
            self.assertFalse(manifest_path(a, self.w.t8).exists())

    def test_manifest_with_other_content_is_not_overwritten(self):
        path = manifest_path("dream", self.w.t8)
        path.parent.mkdir(parents=True)
        path.write_text("{}\n", encoding="utf-8")
        code, runs = self.w.run()
        self.assertEqual(code, 1)
        self.assertIn("LOCK 5", runs["dream"].stopped)
        self.assertEqual(path.read_text(encoding="utf-8"), "{}\n")
        self.assertFalse(answers_path("dream", self.w.t8).exists())
        self.assertTrue(runs["llada"].passed)

    def test_new_file_with_another_question_stops(self):
        path = tp.traj_path("llada", self.w.new["bio_10002"], self.w.roots)
        other = logging_patch.Trajectory.load(tp.traj_path("llada", self.w.items["bio_10001"],
                                                           self.w.roots))
        other.save(path)
        with self.assertRaises(Stop) as cm:
            self.w.run()
        self.assertIn("another question", str(cm.exception))

    def test_pilot_rows_must_match_t6bs(self):
        b = self.w.backends()

        class OtherTok(self.tb.StubTokenizer):
            def decode(self, ids, skip_special_tokens=False):
                return "X" + super().decode(ids, skip_special_tokens)
        b["llada"].tok = OtherTok()
        code, runs = self.w.run(b)
        self.assertEqual(code, 1)
        self.assertIn("LOCK 2", runs["llada"].stopped)
        self.assertEqual(len(runs["llada"].pilot_rows_differ), 11)

    def test_write_once(self):
        p = self.w.tmp / "x" / "f.json"
        self.assertEqual(write_once(p, b"a"), "written")
        self.assertEqual(write_once(p, b"a"), "unchanged")
        with self.assertRaises(Stop):
            write_once(p, b"b")
        self.assertEqual(p.read_bytes(), b"a")

    # ---- entry points -----------------------------------------------------------
    def test_entry_points_do_nothing_off_modal(self):
        if on_modal():
            self.skipTest("running on Modal")
        for fn in (lambda: main([]), self._wrapper_main):
            buf, real = io.StringIO(), sys.stdout
            sys.stdout = buf
            try:
                code = fn()
            finally:
                sys.stdout = real
            self.assertEqual(code, 2)
            self.assertIn("modal run --detach", buf.getvalue())

    def _wrapper_main(self):
        spec = importlib.util.spec_from_file_location("stepT8_lock3_test", HERE / "stepT8_lock3.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.main()

    def test_full_run_refuses_without_the_freeze(self):
        old = dr.TECHQA_V1
        dr.TECHQA_V1 = None
        try:
            self.assertIn("waits", str(self._stop(lambda: load_v1(self.tb, dr.TECHQA_V1))))
        finally:
            dr.TECHQA_V1 = old

    def _stop(self, fn):
        try:
            fn()
        except Stop as exc:
            return exc
        self.fail("no Stop")


# ---------------------------------------------------------------------------
#  The rehearsal: the REAL samplers (logging_patch, step 13c's port) on tiny models
# ---------------------------------------------------------------------------

class _TinyTok:
    eos_token_id, mask_token_id = 157, 158

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True,
                            return_tensors=None):
        ids = [156] + [3 + (ord(c) % 150) for c in messages[0]["content"]] + [156]
        if return_tensors == "pt":
            import torch
            return torch.tensor([ids])
        return ids

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for t in ids:
            t = int(t)
            if t in (157, 158):
                out.append("" if skip_special_tokens else "<|eot_id|>")
            elif t >= 3:
                out.append(chr(97 + (t - 3) % 26))
        return "".join(out)

    def __len__(self):
        return 160


def _tiny_models(torch):
    V, D = 160, 24

    class TinyLM(torch.nn.Module):
        def __init__(self, seed: int, name: str):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.emb = torch.nn.Parameter(torch.randn(V, D, generator=g))
            self.pos = torch.nn.Parameter(torch.randn(256, D, generator=g))
            self.out = torch.nn.Parameter(torch.randn(D, V, generator=g))
            self.config = _types.SimpleNamespace(_name_or_path=name, _commit_hash="rehearsal")

        @property
        def device(self):
            return torch.device("cpu")

        def forward(self, x):
            h = self.emb[x] + self.pos[: x.shape[1]]
            h = torch.tanh(h + h.mean(1, keepdim=True))
            return _types.SimpleNamespace(logits=h @ self.out)

    class TinyDream(TinyLM):
        extra_draw = False

        def diffusion_generate(self, inputs, max_new_tokens, steps, temperature=0.0,
                               alg="origin", return_dict_in_generate=True,
                               generation_tokens_hook_func=None,
                               generation_logits_hook_func=None):
            """Dream's 'origin' sampler in miniature: a masked position is revealed at
            step i with probability 1 - s/t, drawn with torch.rand."""
            mask = _TinyTok.mask_token_id
            x = torch.cat([inputs, torch.full((1, max_new_tokens), mask, dtype=torch.long)], 1)
            ts = torch.linspace(1, 1e-3, steps + 1)
            x = generation_tokens_hook_func(None, x, None)
            if self.extra_draw:
                torch.rand(1)
            for i in range(steps):
                m = x == mask
                logits = self.forward(x).logits
                logits = torch.cat([logits[:, :1], logits[:, :-1]], 1)
                logits = generation_logits_hook_func(i, x, logits)
                p = 1 - ts[i + 1] / ts[i] if i < steps - 1 else 1
                x0 = torch.zeros_like(x[m]) + mask
                move = torch.rand(*x0.shape) < p
                if bool(move.any()):
                    x0[move] = logits[m][move].argmax(-1)
                x[m] = x0.clone()
                x = generation_tokens_hook_func(i, x, logits)
            return _types.SimpleNamespace(sequences=x)

    return TinyLM, TinyDream


def _rehearsal_backends(tb, torch, llada_model, dream_model):
    class Llada(tb.LladaBackend):
        def load(self):
            self.model, self.tok, self.label, self.mask_id = (llada_model, _TinyTok(),
                                                              "0  FULL PRECISION (rehearsal)", 158)
            return self.label

        def load_tokenizer(self):
            self.tok = self.tok or _TinyTok()

        def unload(self):
            self.model = None

    class Dream(tb.DreamBackend):
        def load(self):
            self.port, self.tok, self.model, self.mask_id = (self._port(), _TinyTok(),
                                                             dream_model, 158)
            return "bf16 (rehearsal)"

        def load_tokenizer(self):
            self.tok = self.tok or _TinyTok()

        def unload(self):
            self.model = None

    return {"llada": Llada(), "dream": Dream()}


class TestRehearsal(_Base):
    """T6b's own code writes a pilot with the real samplers on tiny models; T8 then
    runs on top of it. Skipped where torch is not installed."""

    def setUp(self):
        super().setUp()
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        self.torch = torch
        torch.set_num_threads(1)
        TinyLM, TinyDream = _tiny_models(torch)
        self.models = (TinyLM(1, config.MODEL_LLADA), TinyDream(2, config.MODEL_DREAM))
        tb = self.tb
        self.w = World(tb, backends=lambda faults=None, cls=None: _rehearsal_backends(
            tb, torch, *self.models))
        del _lines[:]

    def tearDown(self):
        self.w.close()

    def test_lock3_then_the_full_run(self):
        code, runs = run_lock3_only(self.tb, self.w.pilot(), self.w.backends(), self.w.roots,
                                    self.w.lock, per_kind=2, repeat_n=2)
        self.assertEqual(code, 0, self.text())
        for r in runs.values():
            self.assertEqual(len(r.lock3.categories["exact"]), 6)
            self.assertEqual(r.lock3.model_commit, "rehearsal")
        code, runs = self.w.run()
        self.assertEqual(code, 0, self.text())
        self.assertEqual([runs[a].generated for a in tp.ARMS], [6, 6])
        self.assertTrue(all(runs[a].passed for a in tp.ARMS))

    def test_only_dreams_trajectory_depends_on_the_seed(self):
        """Why LOCK 3 compares seeds: Dream's 'origin' sampler draws its reveals; LLaDA at
        temperature 0 draws nothing (src/techqa_pilot.py's docstring)."""
        rec = self.w.pilot().records["phy_10001"]
        s = tp.seed_for("phy_10001")
        b = self.w.backends()
        for a in tp.ARMS:
            b[a].load()
        same = {a: b[a].generate(rec, s) for a in tp.ARMS}
        again = {a: b[a].generate(rec, s) for a in tp.ARMS}
        other = {a: b[a].generate(rec, s + 1) for a in tp.ARMS}
        for a in tp.ARMS:
            self.assertEqual(compare_traj(self.tb, same[a], again[a], a)["category"], "exact")
        self.assertTrue(np.array_equal(same["llada"].pred_ids, other["llada"].pred_ids))
        self.assertTrue(np.array_equal(same["llada"].mask_state, other["llada"].mask_state))
        self.assertFalse(np.array_equal(same["dream"].mask_state, other["dream"].mask_state))
        reveals = {a: set(np.diff(same[a].mask_state.astype(int).sum(axis=1)).tolist())
                   for a in tp.ARMS}
        self.assertEqual(len(reveals["llada"]), 1)                   # one position a round
        self.assertGreater(len(reveals["dream"]), 1)                 # a random number a round

    def test_lock3_catches_a_changed_model(self):
        with self.torch.no_grad():
            self.models[0].out.add_(1e-3)
        self.models[1].extra_draw = True
        code, runs = run_lock3_only(self.tb, self.w.pilot(), self.w.backends(), self.w.roots,
                                    self.w.lock, per_kind=2, repeat_n=1)
        self.assertEqual(code, 1)
        self.assertFalse(runs["llada"].lock3.passed)
        self.assertFalse(runs["dream"].lock3.passed)
        self.assertEqual(sum(runs["dream"].lock3.repeat.values()), 1)


def run_tests() -> int:
    global QUIET
    QUIET = True
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    QUIET = False
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    print(f"  stepT8_generate.py sha256 {lf_sha256(Path(__file__))[:16]}..., "
          f"stepT8_lock3.py {lf_sha256(HERE / 'stepT8_lock3.py')[:16]}..., "
          f"dataset_registry.py {lf_sha256(Path(dr.__file__))[:16]}... (line endings as LF)")
    return 0 if result.wasSuccessful() else 1


# ===========================================================================
#  main
# ===========================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step T8: techqa v1.0 on both models.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="tests with stand-ins (laptop)")
    mode.add_argument("--check", action="store_true", help="the inputs and pins, no GPU (laptop)")
    mode.add_argument("--lock3", action="store_true",
                      help="LOCK 3 alone (Modal; stepT8_lock3.py passes it)")
    mode.add_argument("--generate", action="store_true",
                      help="the full run here (Modal does this without a flag)")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    if args.check:
        return run_check()
    if args.lock3:
        return modal_lock3()
    if args.generate or on_modal():
        return modal_full()
    print("Nothing done. On the laptop use --test or --check. On Modal:")
    print("    modal run --detach modal_app.py::run --script stepT8_lock3.py      (LOCK 3 alone)")
    print("    modal run --detach modal_app.py::run --script stepT8_generate.py   (after the freeze)")
    return 2


if __name__ == "__main__":
    sys.exit(main())
