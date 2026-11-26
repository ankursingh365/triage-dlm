#!/usr/bin/env python3
"""
Step T9 - the reconstruction LOCK on every techqa trajectory
============================================================

    python scripts\\stepT9_reconstruction_lock.py --test     # laptop: tests (invented items)
    python scripts\\stepT9_reconstruction_lock.py --check    # laptop: the inputs and pins
    modal run --detach modal_app.py::run_cpu --script stepT9_reconstruction_lock.py   # after T8-2

Design: claude/stepT9-design.md (approved by Ankur 2026-11-16, T9.D1-D6).

WHAT IT DOES
============
Step T8 generates a trajectory per model for every techqa v1.0 item and seals one
manifest and one answers file per model. T9 then reads the data Volume again, in a fresh
CPU container, and checks every trajectory against what T8 sealed, against v1.0 and
against itself. It loads the two tokenizers and no model. If every LOCK passes, it writes
a certificate, once, naming the four files it certified. Step T10 scores only certified
answers files.

T8 already applied T6b's nine checks to every trajectory when it generated them. T9 adds
four things (design section 1):
  1 the files at rest, after the Volume commit;
  2 another code path: step 14's method on src/logging_patch.py (ids and decoded text,
    with each model's tokenizer, on both models). T6b's code is used only where it is
    the definition: the scored answer and the prompt;
  3 the answers T10 will score: T8's answers file = the answers decoded from the files;
  4 a certificate that T10 checks.

THE LOCKS (a failed LOCK certifies nothing)
===========================================
  1 inputs          v1.0 on its pin; T8's four files on T9's pins, and T8's run log
                    holding the PASS that wrote them; the code pins (T8's script, which
                    pins T6b, techqa_pilot, the samplers and the matcher)
  2 at rest         every file = its manifest's sha256; the pilot's 8 retired files =
                    T6b's; no other .npz in the two roots
  3 reconstruction  the decoder, the shapes, all 64 rounds; reconstruct_final() =
                    final_ids, as ids and as decoded text
  4 questions       the question's sha256 = v1.0's = the manifest's; the stored qid; the
                    prompt ids = the manifest's = rebuilt from v1.0's record; the seed;
                    the model
  5 answers         one row per item, in the manifest's order; the answer, its content
                    tokens and the 64-token flag = those decoded from the file
  6 complete        v1.0's qids, one row each; origin T6b = the pilot's frame; the
                    pilot's rows = T6b's sealed rows; the manifest's counts = v1.0's

PROVENANCE (information, not a LOCK)
====================================
Per model, the report counts the trajectories by origin (T6b, T8) and by the precision
label each file records, and T8's run log by mode. T8-2 resumed 1,246 LLaDA files that an
earlier attempt had written; the labels say on which card each was written.

BLINDNESS
=========
Reports and the certificate hold counts, qids and digests only: never a question, a gold
or an answer. Nothing is scored (T10) or labelled (T11).
"""

import argparse
import hashlib
import importlib.util
import io
import json
import sys
import time
import unittest
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
try:
    from src import config, dataset_registry as dr, logging_patch, techqa, techqa_pilot as tp
except ImportError as exc:
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

T8_SCRIPT = HERE / "stepT8_generate.py"
T8_SHA256 = "71389350886181005e4ba61ab788a542f5839bd525565e4a33614b38a6a033d5"


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_t8(path: Path = T8_SCRIPT, pin: Optional[str] = T8_SHA256):
    """Step T8's module, after its pin. T9 reads v1.0, the pilot and the file layout the
    way T8 did, and shares T8's report lines and its Stop."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; T9 imports T8's own code.")
    if pin is not None and _lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {_lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"T9 must read v1.0 and the files the way T8 wrote them.")
    name = "stepT8_generate_for_t9"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


t8 = load_t8()
say, Stop, sha256_bytes, lf_sha256 = t8.say, t8.Stop, t8.sha256_bytes, t8.lf_sha256

ARMS = tp.ARMS

# T8's four sealed files (T9.D4), from T8-2's report (outputs/stepT8_generation.txt,
# Modal, 2026-11-18, RESULT: PASS - 2 models x 2423 items).
T8_MANIFEST_SHA256: Dict[str, Optional[str]] = {
    "llada": "931fd3a684b55444f5ead2a1da61aacb156d0bbcac5e34071d6522f69efa1964",
    "dream": "a1e811f3a7b8fd895a6df09150a336b6b6725271324791074af133aeff8a8699"}
T8_ANSWERS_SHA256: Dict[str, Optional[str]] = {
    "llada": "d2b9f3e5f928e5c08de633e5637a6b4b2656b25d295bfa8ad4e9d62c9bcc1660",
    "dream": "60e356db7a8923024016fe06e06250c583fb8d930463d96fecf0467c0e650ceb"}

T8_DIR = t8.T8_DIR
T9_DIR = techqa.TECHQA_DIR / "t9"
CERT_NAME = "t9_certificate.json"
CERT_FORMAT = "techqa-t9-certificate/1"
REPORT = config.OUT_DIR / "stepT9_reconstruction_lock.txt"
CHECK_REPORT = config.OUT_DIR / "stepT9_check.txt"

# LOCK -> (name, its checks). A failure is recorded per check, with the qids.
LOCKS: Dict[int, Tuple[str, Tuple[str, ...]]] = {
    2: ("at rest", ("file_field", "missing", "file_sha", "retired", "extra")),
    3: ("reconstruction", ("load", "decoder", "shape", "rounds", "ids", "text")),
    4: ("questions", ("question", "qid", "prompt", "seed", "model")),
    5: ("answers", ("answer", "answer_order")),
    6: ("complete", ("coverage", "origin", "pilot_rows", "counts")),
}
CHECKS = tuple(c for _n, (_name, cs) in sorted(LOCKS.items()) for c in cs)
PASS_TEXT = {
    2: "{n} files = T8's manifest; {retired} retired pilot files = T6b's; no other file",
    3: "{n} rebuild exactly, ids and decoded text; decoder, shapes and 64 rounds as Phase C's",
    4: "question, qid, prompt, seed and model on all {n}",
    5: "all {n} answer rows = the answers decoded from the files",
    6: "v1.0's qids, one row each; origin and the pilot's rows as T6b sealed them; the counts "
       "as the freeze recorded",
}


# ===========================================================================
#  The checks
# ===========================================================================

@dataclass
class ArmCheck:
    arm: str
    n: int = 0                                     # v1.0 trajectories checked
    fails: Dict[str, List[str]] = field(default_factory=dict)
    retired: int = 0                               # retired pilot files still T6b's
    origin: Dict[str, int] = field(default_factory=dict)
    labels: Dict[str, Dict[str, int]] = field(default_factory=dict)   # origin -> label -> n
    manifest_sha: str = ""
    answers_sha: str = ""
    seconds: float = 0.0

    def fail(self, check: str, qid: str) -> None:
        self.fails.setdefault(check, []).append(qid)

    @property
    def passed(self) -> bool:
        return self.n > 0 and not self.fails


def decoder_differs(traj, arm: str) -> bool:
    """Phase C's decoder: generation length 64, 64 steps, LLaDA blocks of 32 (Dream's
    trajectories record the whole canvas as one block), temperature 0."""
    block = config.BLOCK_LENGTH if arm == "llada" else config.GEN_LENGTH
    return ((int(traj.gen_length), int(traj.steps), int(traj.block_length))
            != (config.GEN_LENGTH, config.DENOISING_STEPS, block)
            or float(traj.temperature) != 0.0)


def content_tokens(traj) -> int:
    """Answer tokens other than EOS and mask (features.label_measures' count)."""
    special = (int(traj.eos_id), int(traj.mask_id))
    return sum(1 for t in traj.final_ids.tolist() if int(t) not in special)


def npz_files(root: Path) -> List[Path]:
    root = Path(root)
    return sorted(root.rglob("*.npz")) if root.exists() else []


def read_t8(arm: str, t8_dir: Path, v1, manifest_pin: Optional[str],
            answers_pin: Optional[str]) -> Tuple[dict, List[dict]]:
    """LOCK 1 for one model's T8 files: their pins, formats, model and v1.0."""
    if not manifest_pin or not answers_pin:
        raise Stop("T8's sealed files are not pinned in this script yet (T9.D4): T9 runs after "
                   "T8-2, with the four sha256 from T8's report")
    mpath, apath = t8.manifest_path(arm, t8_dir), t8.answers_path(arm, t8_dir)
    for path, pin in ((mpath, manifest_pin), (apath, answers_pin)):
        if not path.exists():
            raise Stop(f"{path.name} is missing (T8-2 writes it on the data Volume, techqa/t8/)")
        sha = sha256_bytes(path.read_bytes())
        if sha != pin:
            raise Stop(f"{path.name} has sha256 {sha[:16]}..., not the {pin[:16]}... T8 sealed")
    doc = json.loads(mpath.read_bytes().decode("utf-8"))
    if doc.get("format") != t8.MANIFEST_FORMAT or doc.get("arm") != arm:
        raise Stop(f"{mpath.name} is not T8's manifest for {arm}")
    if (doc.get("techqa_v1") or {}).get("manifest_sha256") != v1.manifest_sha:
        raise Stop(f"{mpath.name} was made for another techqa v1.0")
    rows = t8._jsonl(apath.read_bytes())
    head, body = (rows[0], rows[1:]) if rows else ({}, [])
    if head.get("format") != t8.ANSWERS_FORMAT or head.get("arm") != arm \
            or head.get("n") != len(body) \
            or head.get("techqa_v1_manifest_sha256") != v1.manifest_sha:
        raise Stop(f"{apath.name} is not T8's answers file for {arm} and this v1.0")
    return doc, body


def check_runlog(t8_dir: Path, manifest_pins: Mapping[str, str],
                 answers_pins: Mapping[str, str]) -> str:
    """LOCK 1: T8's run log holds a PASS full run that wrote exactly the pinned files."""
    path = Path(t8_dir) / t8.RUNLOG_NAME
    if not path.exists():
        raise Stop(f"{path.name} is missing: T8's run log must show the run that wrote its files")
    entries = t8._jsonl(path.read_bytes())
    modes: Dict[str, int] = {}
    for entry in entries:
        key = f"{entry.get('mode')} {entry.get('result')}"
        modes[key] = modes.get(key, 0) + 1
    for entry in reversed(entries):
        arms = entry.get("arms") or {}
        if entry.get("mode") == "full" and entry.get("result") == "PASS" and all(
                (arms.get(a) or {}).get("manifest_sha256") == manifest_pins[a]
                and (arms.get(a) or {}).get("answers_sha256") == answers_pins[a] for a in ARMS):
            return (f"  T8 run    : the PASS full run of {entry.get('time_utc')} wrote these four "
                    f"files ({path.name}: " + ", ".join(f"{k} {n}" for k, n in sorted(modes.items()))
                    + ")")
    raise Stop(f"{path.name} holds no PASS full run of T8 that wrote these four files")


def check_arm(tb, arm: str, backend, v1, pilot, roots: Mapping[str, Path], doc: dict,
              answers: Sequence[dict]) -> ArmCheck:
    """LOCKs 2-6 for one model. `backend` gives the tokenizer, the prompt and the scored
    answer (T6b's definitions); everything else is read from the files."""
    t0 = time.time()
    r = ArmCheck(arm)
    tok = backend.tok
    rows = list(doc.get("items") or [])
    rows_by = {x["qid"]: x for x in rows}
    ans_by = {x["qid"]: x for x in answers}
    v1_by = {it["qid"]: it for it in v1.items}
    qids = sorted(v1_by)
    frame = set(pilot.frame)

    # LOCK 6: v1.0's qids, one row each, in order; the answers in the same order
    listed = [x["qid"] for x in rows]
    if listed != qids:
        for q in sorted(set(qids) ^ set(listed)) or ["(order)"]:
            r.fail("coverage", q)
    if [x["qid"] for x in answers] != listed:
        r.fail("answer_order", "(order)")
    if doc.get("counts") != dict(v1.spec["counts"]) \
            or doc.get("counts_by_kind") != dict(v1.spec["counts_by_kind"]) \
            or (doc.get("techqa_v1") or {}).get("total") != len(qids) \
            or doc.get("origin") != {"T6b": len(frame), "T8": len(qids) - len(frame)}:
        r.fail("counts", "(manifest)")

    expected = set()
    shape = (config.DENOISING_STEPS, config.GEN_LENGTH)
    for q in qids:
        rec = v1.records[q]
        path = tp.traj_path(arm, v1_by[q], roots)
        expected.add(path.resolve())
        row = rows_by.get(q)
        if row is None:
            continue                                   # counted under coverage
        r.n += 1
        origin = "T6b" if q in frame else "T8"
        r.origin[row.get("origin")] = r.origin.get(row.get("origin"), 0) + 1
        if row.get("origin") != origin:
            r.fail("origin", q)
        if q in frame and ({k: v for k, v in row.items() if k != "origin"} != pilot.manifests[arm].get(q)
                           or ans_by.get(q) != pilot.answers[arm].get(q)):
            r.fail("pilot_rows", q)
        # LOCK 2
        if row.get("file") != t8.file_field(path):
            r.fail("file_field", q)
        if not path.exists():
            r.fail("missing", q)
            continue
        if sha256_bytes(path.read_bytes()) != row.get("npz_sha256"):
            r.fail("file_sha", q)
        # LOCK 3
        try:
            traj = logging_patch.Trajectory.load(path)
        except Exception:
            r.fail("load", q)
            continue
        label = str(traj.quant_config) or "(no label)"
        by_label = r.labels.setdefault(origin, {})
        by_label[label] = by_label.get(label, 0) + 1
        if decoder_differs(traj, arm):
            r.fail("decoder", q)
        arrays = (traj.pred_ids, traj.pred_probs, traj.entropy, traj.mask_state)
        if any(tuple(np.shape(a)) != shape for a in arrays) \
                or tuple(np.shape(traj.final_ids)) != shape[1:]:
            r.fail("shape", q)
            continue
        if not bool(np.all(np.asarray(traj.pred_probs).max(axis=1) > 0)):
            r.fail("rounds", q)
        rebuilt = traj.reconstruct_final()
        if not np.array_equal(rebuilt, traj.final_ids):
            r.fail("ids", q)
        if tok.decode([int(t) for t in rebuilt]) != tok.decode([int(t) for t in traj.final_ids]):
            r.fail("text", q)
        # LOCK 4
        qsha = tp.question_sha256(rec.question)
        if tp.question_sha256(traj.question) != qsha or row.get("question_sha256") != qsha:
            r.fail("question", q)
        if traj.question_id != q:
            r.fail("qid", q)
        prompt = [int(t) for t in traj.prompt_ids]
        if prompt != backend.prompt_ids(rec) \
                or row.get("prompt_sha256") != tp.sha256_text(json.dumps(prompt)):
            r.fail("prompt", q)
        if int(traj.seed) != tp.seed_for(q) or row.get("seed") != int(traj.seed):
            r.fail("seed", q)
        if not tb.model_matches(traj.model_id, arm):
            r.fail("model", q)
        # LOCK 5
        n_content = content_tokens(traj)
        want = {"qid": q, "dataset": rec.dataset, "arm": arm,
                "answer": backend.answer(traj.final_ids), "n_content": n_content,
                "truncated": n_content >= config.GEN_LENGTH - 2}
        if ans_by.get(q) != want:
            r.fail("answer", q)

    # LOCK 2: the pilot's retired files, and nothing else in the root
    for q in pilot.retired:
        path = tp.traj_path(arm, pilot.items[q], roots)
        expected.add(path.resolve())
        if path.exists() and sha256_bytes(path.read_bytes()) == pilot.manifests[arm][q]["npz_sha256"]:
            r.retired += 1
        else:
            r.fail("retired", q)
    for path in npz_files(roots[arm]):
        if path.resolve() not in expected:
            r.fail("extra", f"{path.parent.name}/{path.stem}")
    r.seconds = time.time() - t0
    return r


def certificate_bytes(v1, results: Mapping[str, ArmCheck]) -> bytes:
    """What T10 checks before it reads an answers file. No time in it, so a rerun of the
    same code on the same files reproduces it byte for byte."""
    doc = {"format": CERT_FORMAT,
           "techqa_v1": {"split": v1.spec["split"], "manifest_sha256": v1.manifest_sha,
                         "total": len(v1.items)},
           "arms": {a: {"t8_manifest_sha256": results[a].manifest_sha,
                        "t8_answers_sha256": results[a].answers_sha,
                        "trajectories": results[a].n, "origin": results[a].origin,
                        "pilot_retired_unchanged": results[a].retired}
                    for a in ARMS},
           "checks": list(CHECKS),
           "code": {"scripts/stepT9_reconstruction_lock.py": lf_sha256(Path(__file__)),
                    "scripts/stepT8_generate.py": T8_SHA256,
                    "src/logging_patch.py": t8.SAMPLER_DIGESTS["src/logging_patch.py"]},
           "note": "step T10 scores only the answers files named here"}
    return (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def run_t9(tb, v1, pilot, backends: Mapping, roots: Mapping[str, Path], t8_dir: Path,
           t9_dir: Path, manifest_pins: Mapping[str, Optional[str]],
           answers_pins: Mapping[str, Optional[str]]) -> Tuple[int, Dict[str, ArmCheck], str]:
    """LOCK 1 on T8's files, then LOCKs 2-6 per model; the certificate on a PASS."""
    docs = {a: read_t8(a, t8_dir, v1, manifest_pins.get(a), answers_pins.get(a)) for a in ARMS}
    say(check_runlog(t8_dir, manifest_pins, answers_pins))
    say("  T8 files  : manifests " + ", ".join(f"{a} {manifest_pins[a][:12]}..." for a in ARMS)
        + "; answers files = their pins")
    results: Dict[str, ArmCheck] = {}
    for a in ARMS:
        b = backends[a]
        say(f"  {a}: loading the tokenizer (no model)")
        b.load_tokenizer()
        results[a] = check_arm(tb, a, b, v1, pilot, roots, *docs[a])
        results[a].manifest_sha, results[a].answers_sha = manifest_pins[a], answers_pins[a]
        say(f"  {a}: {'PASS' if results[a].passed else 'FAIL'} ({results[a].n} trajectories, "
            f"{results[a].seconds:.0f} s)")
    ok = all(r.passed for r in results.values())
    cert = t8.write_once(Path(t9_dir) / CERT_NAME, certificate_bytes(v1, results)) if ok else ""
    return (0 if ok else 1), results, cert


# ===========================================================================
#  The report (counts, qids and digests only)
# ===========================================================================

def header(title: str) -> None:
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T9: {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   ({t8.now_utc()})")
    say("=" * 78)


def report_arm(r: ArmCheck, n_v1: int) -> None:
    say("")
    say(f"  MODEL {r.arm.upper()}   {r.n} of {n_v1} v1.0 trajectories checked ({r.seconds:.0f} s); "
        f"origin T6b {r.origin.get('T6b', 0)}, T8 {r.origin.get('T8', 0)}")
    for lock, (name, checks) in sorted(LOCKS.items()):
        bad = [(c, r.fails[c]) for c in checks if c in r.fails]
        if not bad:
            say(f"    LOCK {lock} {name:15}: PASS - " + PASS_TEXT[lock].format(n=r.n, retired=r.retired))
            continue
        say(f"    LOCK {lock} {name:15}: FAIL")
        for c, qs in bad:
            say(f"      FAIL {c:12} {len(qs):5d}   {' '.join(qs[:12])}")
    say("    precision labels (information): origin, trajectories, the label each file records")
    for origin in sorted(r.labels):
        for label, n in sorted(r.labels[origin].items()):
            say(f"      {origin:4} {n:5d}   {label}")


def modal_run(t8_dir: Optional[Path] = None, t9_dir: Optional[Path] = None) -> int:
    """The LOCK, on Modal's CPU function, after T8-2."""
    t0 = time.time()
    header("the reconstruction LOCK on every techqa trajectory")
    results: Dict[str, ArmCheck] = {}
    code, cert, n_v1 = 1, "", 0
    try:
        tb = t8.load_t6b()
        for line in t8.check_code(tb) + t8.check_freeze_record():
            say(line)
        say(f"  T8 code   : stepT8_generate.py {T8_SHA256[:12]}... = its pin")
        v1 = t8.load_v1(tb, dr.TECHQA_V1)
        n_v1 = len(v1.items)
        for line in v1.notes:
            say(line)
        pilot = t8.pilot_side(tb, tb.load_inputs(), tp.T6_DIR, **t8.real_pins())
        for line in pilot.notes:
            say(line)
        say("")
        code, results, cert = run_t9(tb, v1, pilot, {"llada": tb.LladaBackend(),
                                                     "dream": tb.DreamBackend()},
                                     tp.TRAJ_ROOTS, Path(t8_dir or T8_DIR), Path(t9_dir or T9_DIR),
                                     T8_MANIFEST_SHA256, T8_ANSWERS_SHA256)
    except Stop as exc:
        say("")
        say(f"STOPPED - {exc}")
    for r in results.values():
        report_arm(r, n_v1)
    say("")
    say(f"  wall clock: {(time.time() - t0) / 60:.1f} min")
    say("  No question, gold or answer is printed here, and nothing is scored (T10).")
    say("=" * 78)
    if code == 0:
        say(f"  RESULT: PASS - {len(results)} models x {n_v1} trajectories certified; {CERT_NAME} "
            f"{cert}.")
        say("  Next: T10.")
    else:
        say("  RESULT: FAIL - nothing is certified. Send this report; nothing was changed.")
    say("=" * 78)
    t8.save(REPORT)
    return code


def run_check() -> int:
    """The laptop's pre-flight: the code pins, and whether T9 can run yet."""
    header("--check, the inputs before Modal")
    stopped, ready, why = False, True, ""
    try:
        tb = t8.load_t6b()
        for line in t8.check_code(tb) + t8.check_freeze_record():
            say(line)
        say(f"  T8 code   : stepT8_generate.py {T8_SHA256[:12]}... = its pin")
        pins = [T8_MANIFEST_SHA256.get(a) for a in ARMS] + [T8_ANSWERS_SHA256.get(a) for a in ARMS]
        if dr.check_v1_spec(dr.TECHQA_V1):
            ready, why = False, "techqa v1.0 is not frozen yet, so T8-2 has not run (T9 runs after it)"
        elif not all(pins):
            ready, why = False, "T8's four sealed files are not pinned in this script yet (T9.D4, after T8-2)"
        else:
            v1 = t8.load_v1(tb, dr.TECHQA_V1)
            for line in v1.notes:
                say(line)
            here = [a for a in ARMS if t8.manifest_path(a, T8_DIR).exists()
                    and t8.answers_path(a, T8_DIR).exists()]
            for a in here:
                read_t8(a, T8_DIR, v1, T8_MANIFEST_SHA256[a], T8_ANSWERS_SHA256[a])
                say(f"  T8 {a:6} : its manifest and answers file = their pins")
            if len(here) < len(ARMS):
                say("  T8 files  : not all on this laptop - the Modal run checks them on the Volume")
    except Stop as exc:
        say(f"\n  STOPPED - {exc}")
        stopped, ready = True, False
        why = why or str(exc)
    say("")
    say("=" * 78)
    if ready:
        say("  T9 run : READY")
        say("      modal run --detach modal_app.py::run_cpu --script stepT9_reconstruction_lock.py")
    else:
        say(f"  T9 run : NOT READY - {why}")
    say("=" * 78)
    t8.save(CHECK_REPORT)
    return 1 if stopped else 0


# ===========================================================================
#  Tests - T8's test world: invented items, stand-in models (no techqa item is read)
# ===========================================================================

class TWorld:
    """T8's test world after T8's full run: the pilot written by T6b's code, the rest by
    T8's, T8's manifests, answers files and run log, and the pins T9 would carry."""

    def __init__(self, tb, backends: Optional[Callable] = None):
        self.tb = tb
        self.w = t8.World(tb, backends)
        code, runs = self.w.run()
        assert code == 0, "T8's run failed in the test world"
        t8.append_runlog(self.w.t8, t8.runlog_entry("full", runs, {}, code))
        self.t9 = self.w.tmp / "t9"
        self.all_items = {**self.w.items, **self.w.new}
        self.pins()

    def pins(self) -> None:
        self.m_pins = {a: sha256_bytes(t8.manifest_path(a, self.w.t8).read_bytes()) for a in ARMS}
        self.a_pins = {a: sha256_bytes(t8.answers_path(a, self.w.t8).read_bytes()) for a in ARMS}

    def reseal(self) -> None:
        """New pins, and a run-log line naming them, as if T8 had written these files."""
        self.pins()
        t8.append_runlog(self.w.t8, {
            "mode": "full", "result": "PASS", "time_utc": "test",
            "arms": {a: {"manifest_sha256": self.m_pins[a], "answers_sha256": self.a_pins[a]}
                     for a in ARMS}})

    def path(self, arm: str, qid: str) -> Path:
        return tp.traj_path(arm, self.all_items[qid], self.w.roots)

    def edit_manifest(self, arm: str, rows: Optional[Callable] = None,
                      doc: Optional[Callable] = None) -> None:
        path = t8.manifest_path(arm, self.w.t8)
        d = json.loads(path.read_text(encoding="utf-8"))
        if rows:
            d["items"] = rows([dict(x) for x in d["items"]])
        if doc:
            d = doc(d)
        path.write_bytes((json.dumps(d, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
        self.reseal()

    def edit_answers(self, arm: str, rows: Optional[Callable] = None,
                     head: Optional[Callable] = None) -> None:
        path = t8.answers_path(arm, self.w.t8)
        lines = t8._jsonl(path.read_bytes())
        body = rows([dict(x) for x in lines[1:]]) if rows else lines[1:]
        top = dict(lines[0], n=len(body))
        if head:
            top = head(top)
        path.write_bytes(("\n".join(json.dumps(x, ensure_ascii=False) for x in [top] + body)
                          + "\n").encode("utf-8"))
        self.reseal()

    def tamper(self, arm: str, qid: str, change: Callable) -> None:
        """Change a trajectory and give T8's manifest its new sha256, so that only the
        LOCK under test can fail."""
        path = self.path(arm, qid)
        traj = logging_patch.Trajectory.load(path)
        change(traj)
        traj.save(path)
        sha = sha256_bytes(path.read_bytes())
        self.edit_manifest(arm, rows=lambda xs: [dict(x, npz_sha256=sha) if x["qid"] == qid else x
                                                 for x in xs])

    def run(self, backends=None, m_pins=None, a_pins=None):
        return run_t9(self.tb, self.w.v1(), self.w.pilot(), backends or self.w.backends(),
                      self.w.roots, self.w.t8, self.t9, m_pins or self.m_pins,
                      a_pins or self.a_pins)

    def close(self) -> None:
        self.w.close()


SECRETS = (t8.SECRET_Q, t8.SECRET_GOLD, t8.SECRET_ANSWER, t8.SECRET_NEW_Q, t8.SECRET_NEW_ANSWER,
           "zyxwvut", "Quuxonium", "Frobnium", "qwertyz", "Glarbine")


class _Base(unittest.TestCase):
    tb = None

    @classmethod
    def setUpClass(cls):
        cls.tb = t8.load_t6b()

    def setUp(self):
        del t8._lines[:]

    def text(self) -> str:
        return "\n".join(t8._lines)


class TestT9(_Base):
    def setUp(self):
        super().setUp()
        self.x = TWorld(self.tb)
        del t8._lines[:]

    def tearDown(self):
        self.x.close()

    # ---- a PASS, and the certificate ----------------------------------------
    def test_pass_and_the_certificate_written_once(self):
        code, res, cert = self.x.run()
        self.assertEqual((code, cert), (0, "written"), self.text())
        for a in ARMS:
            r = res[a]
            self.assertEqual((r.n, r.retired, r.fails), (17, 1, {}))
            self.assertEqual(r.origin, {"T6b": 11, "T8": 6})
        for a in ARMS:
            self.assertEqual(res[a].labels, {"T6b": {"0  FULL PRECISION (stub)": 11},
                                             "T8": {"0  FULL PRECISION (stub)": 6}})
        doc = json.loads((self.x.t9 / CERT_NAME).read_text(encoding="utf-8"))
        self.assertEqual(doc["format"], CERT_FORMAT)
        self.assertEqual({a: doc["arms"][a]["t8_answers_sha256"] for a in ARMS}, self.x.a_pins)
        self.assertEqual({a: doc["arms"][a]["t8_manifest_sha256"] for a in ARMS}, self.x.m_pins)
        self.assertEqual(doc["techqa_v1"]["total"], 17)
        self.assertEqual(doc["checks"], list(CHECKS))
        before = (self.x.t9 / CERT_NAME).read_bytes()
        code, _res, cert = self.x.run()
        self.assertEqual((code, cert), (0, "unchanged"))
        self.assertEqual((self.x.t9 / CERT_NAME).read_bytes(), before)

    def test_a_certificate_with_other_content_is_not_overwritten(self):
        path = self.x.t9 / CERT_NAME
        path.parent.mkdir(parents=True)
        path.write_text("{}\n", encoding="utf-8")
        with self.assertRaises(Stop):
            self.x.run()
        self.assertEqual(path.read_text(encoding="utf-8"), "{}\n")

    def test_an_empty_check_does_not_pass(self):
        self.assertFalse(ArmCheck("llada").passed)
        self.assertTrue(ArmCheck("llada", n=1).passed)
        self.assertFalse(ArmCheck("llada", n=1, fails={"ids": ["x"]}).passed)

    # ---- LOCK 1 ----------------------------------------------------------------
    def test_lock1_t8s_files_on_their_pins(self):
        x = self.x
        with self.assertRaises(Stop) as cm:
            x.run(m_pins={"llada": None, "dream": None})
        self.assertIn("not pinned", str(cm.exception))
        with self.assertRaises(Stop) as cm:
            x.run(m_pins={**x.m_pins, "dream": "0" * 64})
        self.assertIn("T8 sealed", str(cm.exception))
        with self.assertRaises(Stop):
            x.run(a_pins={**x.a_pins, "llada": "0" * 64})
        t8.answers_path("dream", x.w.t8).unlink()
        with self.assertRaises(Stop) as cm:
            x.run()
        self.assertIn("is missing", str(cm.exception))
        self.assertFalse((x.t9 / CERT_NAME).exists())

    def test_lock1_the_run_log_must_show_the_pass(self):
        x = self.x
        log = x.w.t8 / t8.RUNLOG_NAME
        entry = {"mode": "full", "result": "FAIL", "time_utc": "test",
                 "arms": {a: {"manifest_sha256": x.m_pins[a], "answers_sha256": x.a_pins[a]}
                          for a in ARMS}}
        for lines, why in (([], "holds no PASS"),
                           ([entry], "holds no PASS"),
                           ([dict(entry, result="PASS", mode="lock3")], "holds no PASS"),
                           ([dict(entry, result="PASS", arms={"llada": entry["arms"]["llada"]})],
                            "holds no PASS"),
                           ([dict(entry, result="PASS", arms={
                               a: dict(entry["arms"][a], answers_sha256="0" * 64) for a in ARMS})],
                            "holds no PASS")):
            log.write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")
            with self.assertRaises(Stop) as cm:
                x.run()
            self.assertIn(why, str(cm.exception))
        log.unlink()
        with self.assertRaises(Stop) as cm:
            x.run()
        self.assertIn("is missing", str(cm.exception))
        x.reseal()
        self.assertEqual(x.run()[0], 0)

    def test_provenance_labels_per_origin(self):
        x = self.x
        x.tamper("llada", "cs_20001", lambda t: setattr(t, "quant_config", "0  FULL PRECISION, "
                                                       "no quantisation (79 GiB card)"))
        x.tamper("dream", "phy_10002", lambda t: setattr(t, "quant_config", ""))
        code, res, _ = x.run()
        self.assertEqual(code, 0, self.text())                    # metadata, not a LOCK
        self.assertEqual(res["llada"].labels["T8"], {
            "0  FULL PRECISION (stub)": 5, "0  FULL PRECISION, no quantisation (79 GiB card)": 1})
        self.assertEqual(res["dream"].labels["T8"], {"0  FULL PRECISION (stub)": 5, "(no label)": 1})
        self.assertIn("full PASS", self.text())

    def test_lock1_formats_model_and_v1(self):
        x = self.x
        x.edit_manifest("llada", doc=lambda d: dict(d, arm="dream"))
        with self.assertRaises(Stop) as cm:
            x.run()
        self.assertIn("is not T8's manifest for llada", str(cm.exception))
        x.edit_manifest("llada", doc=lambda d: dict(d, arm="llada", format="other/1"))
        with self.assertRaises(Stop):
            x.run()
        x.edit_manifest("llada", doc=lambda d: dict(
            d, format=t8.MANIFEST_FORMAT, techqa_v1=dict(d["techqa_v1"], manifest_sha256="0" * 64)))
        with self.assertRaises(Stop) as cm:
            x.run()
        self.assertIn("another techqa v1.0", str(cm.exception))

    def test_lock1_answers_header(self):
        x = self.x
        path = t8.answers_path("dream", x.w.t8)
        sealed = path.read_bytes()
        for change in (lambda h: dict(h, n=h["n"] + 1), lambda h: dict(h, arm="llada"),
                       lambda h: dict(h, format="other/1"),
                       lambda h: dict(h, techqa_v1_manifest_sha256="0" * 64)):
            x.edit_answers("dream", head=change)
            with self.assertRaises(Stop) as cm:
                x.run()
            self.assertIn("is not T8's answers file for dream", str(cm.exception))
            path.write_bytes(sealed)
            x.reseal()
        x.edit_answers("dream")                          # the header T8 wrote, rewritten
        self.assertEqual(path.read_bytes(), sealed)
        self.assertEqual(x.run()[0], 0)

    def test_lock1_t8s_code_on_its_pin(self):
        with self.assertRaises(SystemExit):
            load_t8(pin="0" * 64)
        crlf = self.x.w.tmp / "crlf" / "scripts" / T8_SCRIPT.name
        crlf.parent.mkdir(parents=True)
        crlf.write_bytes(T8_SCRIPT.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        self.assertNotEqual(sha256_bytes(crlf.read_bytes()), T8_SHA256)
        name = "stepT8_generate_for_t9"
        saved, path_before = sys.modules.get(name), list(sys.path)
        try:
            self.assertTrue(hasattr(load_t8(crlf), "load_v1"))       # pins are on the LF text
        finally:
            sys.path[:] = path_before
            if saved is not None:
                sys.modules[name] = saved

    # ---- LOCK 2 ----------------------------------------------------------------
    def test_lock2_the_files_at_rest(self):
        x = self.x
        p = x.path("llada", "cs_20001")
        p.write_bytes(p.read_bytes() + b"\0")                        # changed after the seal
        x.path("dream", "bio_10002").unlink()                        # lost
        q = x.path("dream", "chem_10001")                            # a retired pilot file
        q.write_bytes(q.read_bytes() + b"\0")
        x.path("llada", "phy_10001").with_name("phy_99999.npz").write_bytes(b"x")
        code, res, cert = x.run()
        self.assertEqual((code, cert), (1, ""))
        self.assertEqual(res["llada"].fails.get("file_sha"), ["cs_20001"])
        self.assertEqual(res["llada"].fails.get("extra"), ["techqa_physics/phy_99999"])
        self.assertEqual(res["dream"].fails.get("missing"), ["bio_10002"])
        self.assertEqual(res["dream"].fails.get("retired"), ["chem_10001"])
        self.assertEqual(res["dream"].retired, 0)
        self.assertFalse((x.t9 / CERT_NAME).exists())
        x.path("dream", "chem_10001").unlink()                       # a retired file lost
        self.assertEqual(x.run()[1]["dream"].fails.get("retired"), ["chem_10001"])

    def test_lock2_the_manifest_names_the_file(self):
        x = self.x
        x.edit_manifest("dream", rows=lambda xs: [dict(r, file="elsewhere.npz") if r["qid"] == "prog_30003"
                                                  else r for r in xs])
        code, res, _ = x.run()
        self.assertEqual(code, 1)
        self.assertEqual(res["dream"].fails, {"file_field": ["prog_30003"]})

    # ---- LOCK 3 ----------------------------------------------------------------
    def test_lock3_reconstruction_decoder_shapes_rounds(self):
        x = self.x

        def bad_final(t):
            t.final_ids = t.final_ids.copy()
            t.final_ids[0] = t.final_ids[0] + 1
        x.tamper("llada", "cs_20001", bad_final)
        x.tamper("dream", "phy_10002", lambda t: setattr(t, "block_length", 32))
        x.tamper("dream", "math_20001", lambda t: setattr(t, "pred_probs", np.zeros_like(t.pred_probs)))
        x.tamper("llada", "prog_30003", lambda t: setattr(t, "entropy", t.entropy[:-1]))
        x.tamper("dream", "bio_10002", lambda t: setattr(t, "temperature", 0.5))
        bad = x.path("llada", "math_20001")
        bad.write_bytes(b"not a trajectory")
        x.edit_manifest("llada", rows=lambda xs: [dict(r, npz_sha256=sha256_bytes(bad.read_bytes()))
                                                  if r["qid"] == "math_20001" else r for r in xs])
        code, res, _ = x.run()
        self.assertEqual(code, 1)
        lf, df = res["llada"].fails, res["dream"].fails
        self.assertEqual((lf.get("ids"), lf.get("text"), lf.get("shape"), lf.get("load")),
                         (["cs_20001"], ["cs_20001"], ["prog_30003"], ["math_20001"]))
        self.assertEqual((df.get("decoder"), df.get("rounds")),
                         (["bio_10002", "phy_10002"], ["math_20001"]))

    def test_lock3_the_text_is_compared_too(self):
        class Drifting(self.tb.StubTokenizer):
            calls = 0

            def decode(self, ids, skip_special_tokens=False):
                Drifting.calls += 1
                return str(Drifting.calls) + super().decode(ids, skip_special_tokens)
        b = self.x.w.backends()
        b["llada"].tok = Drifting()
        code, res, _ = self.x.run(backends=b)
        self.assertEqual(code, 1)
        self.assertEqual(len(res["llada"].fails.get("text", [])), 17)
        self.assertNotIn("ids", res["llada"].fails)
        self.assertTrue(res["dream"].passed)

    # ---- LOCK 4 ----------------------------------------------------------------
    def test_lock4_question_qid_prompt_seed_model(self):
        x = self.x
        x.tamper("llada", "cs_20001", lambda t: setattr(t, "question", t.question + "?"))
        x.tamper("llada", "bio_10002", lambda t: setattr(t, "prompt_ids", list(t.prompt_ids) + [7]))
        x.tamper("dream", "cs_20001", lambda t: setattr(t, "seed", int(t.seed) + 1))
        x.edit_manifest("dream", rows=lambda xs: [dict(r, seed=r["seed"] + 1) if r["qid"] == "cs_20001"
                                                  else r for r in xs])   # the row agrees; the rule not
        x.tamper("dream", "bio_10002", lambda t: setattr(t, "model_id", "someone/Other-7B"))
        x.tamper("dream", "math_20001", lambda t: setattr(t, "question_id", "math_29999"))
        code, res, _ = x.run()
        self.assertEqual(code, 1)
        lf, df = res["llada"].fails, res["dream"].fails
        self.assertEqual((lf.get("question"), lf.get("prompt")), (["cs_20001"], ["bio_10002"]))
        self.assertEqual((df.get("seed"), df.get("model"), df.get("qid")),
                         (["cs_20001"], ["bio_10002"], ["math_20001"]))

    def test_lock4_the_manifest_rows_must_match_the_files(self):
        x = self.x
        change = {"cs_20001": {"question_sha256": "0" * 64}, "bio_10002": {"prompt_sha256": "0" * 64},
                  "math_20001": {"seed": 1}}
        x.edit_manifest("llada", rows=lambda xs: [dict(r, **change.get(r["qid"], {})) for r in xs])
        code, res, _ = x.run()
        self.assertEqual(res["llada"].fails, {"question": ["cs_20001"], "prompt": ["bio_10002"],
                                              "seed": ["math_20001"]})
        self.assertTrue(res["dream"].passed)

    def test_lock4_the_prompt_is_rebuilt_from_v1(self):
        class OtherPrompt(self.tb._SeedingStub):
            def prompt_ids(self, rec):
                return super().prompt_ids(rec) + [5]
        b = self.x.w.backends()
        b["dream"] = OtherPrompt("dream", self.x.w.dream_answer_of)
        code, res, _ = self.x.run(backends=b)
        self.assertEqual(len(res["dream"].fails.get("prompt", [])), 17)

    # ---- LOCK 5 ----------------------------------------------------------------
    def test_lock5_the_answers_are_the_files_answers(self):
        x = self.x

        def edit(rows):
            for r in rows:
                if r["qid"] == "cs_20001":
                    r["answer"] = r["answer"] + " (edited)"
                if r["qid"] == "bio_10002":
                    r["truncated"] = not r["truncated"]
                if r["qid"] == "math_20001":
                    r["n_content"] = r["n_content"] + 1
                if r["qid"] == "prog_30003":
                    r["dataset"] = "techqa_physics"
            return rows
        x.edit_answers("llada", rows=edit)
        x.edit_answers("dream", rows=lambda rows: rows[::-1])
        code, res, _ = x.run()
        self.assertEqual(code, 1)
        self.assertEqual(res["llada"].fails,
                         {"answer": ["bio_10002", "cs_20001", "math_20001", "prog_30003"]})
        self.assertEqual(res["dream"].fails, {"answer_order": ["(order)"]})

    def test_lock5_the_64_token_flag(self):
        tb = self.tb

        def long(qid):
            return "L" * 62 if qid.endswith("1") else "short"
        x = TWorld(tb, backends=lambda faults=None, cls=None: {
            "llada": tb._SeedingStub("llada", long, faults),
            "dream": tb._SeedingStub("dream", long, faults)})
        try:
            code, _res, _ = x.run()
            self.assertEqual(code, 0, self.text())
            rows = t8._jsonl(t8.answers_path("llada", x.w.t8).read_bytes())[1:]
            self.assertEqual(sorted({(r["n_content"], r["truncated"]) for r in rows}),
                             [(5, False), (62, True)])
        finally:
            x.close()

    def test_lock5_the_scored_answer_is_t6bs(self):
        class OtherAnswer(self.tb._SeedingStub):
            def answer(self, final_ids):
                return "[" + super().answer(final_ids) + "]"
        b = self.x.w.backends()
        b["llada"] = OtherAnswer("llada", self.x.w.answer_of)
        code, res, _ = self.x.run(backends=b)
        self.assertEqual(len(res["llada"].fails.get("answer", [])), 17)

    # ---- LOCK 6 ----------------------------------------------------------------
    def test_lock6_coverage_origin_pilot_rows_counts(self):
        x = self.x
        x.edit_manifest("dream", rows=lambda xs: [r for r in xs if r["qid"] != "cs_20001"])
        x.edit_manifest("llada", rows=lambda xs: [
            dict(r, origin="T6b") if r["qid"] == "phy_10002" else
            dict(r, elapsed_s=99.0) if r["qid"] == "phy_10001" else r for r in xs])
        code, res, _ = x.run()
        self.assertEqual(code, 1)
        self.assertEqual(res["dream"].fails.get("coverage"), ["cs_20001"])
        self.assertEqual(res["dream"].fails.get("answer_order"), ["(order)"])
        self.assertEqual(res["dream"].n, 16)
        self.assertEqual(res["llada"].fails, {"origin": ["phy_10002"], "pilot_rows": ["phy_10001"]})

    def test_lock6_the_order_and_the_pilots_answers(self):
        x = self.x
        x.edit_manifest("llada", rows=lambda xs: xs[::-1])
        x.edit_answers("llada", rows=lambda xs: xs[::-1])
        x.edit_answers("dream", rows=lambda xs: [dict(r, n_content=r["n_content"] + 1)
                                                 if r["qid"] == "eng_10001" else r for r in xs])
        code, res, _ = x.run()
        self.assertEqual(res["llada"].fails, {"coverage": ["(order)"]})
        self.assertEqual(res["dream"].fails, {"pilot_rows": ["eng_10001"], "answer": ["eng_10001"]})

    def test_lock6_the_counts_are_v1s(self):
        x = self.x
        for change in (lambda d: dict(d, counts={**d["counts"], "techqa_cs": 9}),
                       lambda d: dict(d, counts_by_kind={**d["counts_by_kind"], "grounded": 1}),
                       lambda d: dict(d, origin={"T6b": 12, "T8": 5}),
                       lambda d: dict(d, techqa_v1=dict(d["techqa_v1"], total=18))):
            path = t8.manifest_path("llada", x.w.t8)
            before = path.read_bytes()
            x.edit_manifest("llada", doc=change)
            code, res, _ = x.run()
            self.assertEqual(res["llada"].fails, {"counts": ["(manifest)"]})
            path.write_bytes(before)
            x.reseal()

    # ---- the report, --check and the entry point --------------------------------
    def test_report_and_certificate_are_blind(self):
        x = self.x
        code, res, _ = x.run()
        for r in res.values():
            report_arm(r, 17)
        x.tamper("llada", "phy_10001", lambda t: setattr(t, "question", t.question + "!"))
        x.tamper("dream", "phy_10002", lambda t: setattr(t, "question", t.question + "!"))
        x.edit_answers("llada", rows=lambda rows: [dict(r, answer=r["answer"] + ".")
                                                   if r["qid"] == "phy_10002" else r for r in rows])
        _code, res2, _ = x.run()
        for r in res2.values():
            report_arm(r, 17)
        text = self.text() + (x.t9 / CERT_NAME).read_text(encoding="utf-8")
        self.assertIn("FAIL question", text)
        self.assertIn("FAIL answer", text)
        for secret in SECRETS:
            self.assertNotIn(secret, text)

    def test_report_lines(self):
        x = self.x
        x.path("dream", "bio_10002").unlink()
        _code, res, _ = x.run()
        report_arm(res["llada"], 17)
        report_arm(res["dream"], 17)
        text = self.text()
        self.assertIn("      T6b     11   0  FULL PRECISION (stub)", text)
        self.assertIn("      T8       6   0  FULL PRECISION (stub)", text)
        self.assertIn("LOCK 3 reconstruction : PASS - 17 rebuild exactly", text)
        self.assertIn("LOCK 2 at rest        : FAIL", text)
        self.assertIn("FAIL missing", text)

    def test_check_mode(self):
        global T8_MANIFEST_SHA256, T8_ANSWERS_SHA256, T8_DIR, CHECK_REPORT
        saved = (T8_MANIFEST_SHA256, T8_ANSWERS_SHA256, T8_DIR, CHECK_REPORT, dr.TECHQA_V1)
        CHECK_REPORT = self.x.w.tmp / "check9.txt"
        T8_DIR = self.x.w.t8
        try:
            with self.x.w.techqa_here():
                dr.TECHQA_V1 = None
                self.assertEqual(run_check(), 0)
                self.assertIn("T9 run : NOT READY - techqa v1.0 is not frozen yet", self.text())
                del t8._lines[:]
                dr.TECHQA_V1 = dict(self.x.w.spec)
                T8_MANIFEST_SHA256 = {"llada": None, "dream": None}
                self.assertEqual(run_check(), 0)
                self.assertIn("not pinned", self.text())
                del t8._lines[:]
                T8_MANIFEST_SHA256, T8_ANSWERS_SHA256 = dict(self.x.m_pins), dict(self.x.a_pins)
                self.assertEqual(run_check(), 0)
                self.assertIn("T9 run : READY", self.text())
                for line in ("  code      : stepT6b_generate.py", "  samplers  :", "  freeze    :",
                             "  T8 code   : stepT8_generate.py 713893508861"):
                    self.assertIn(line, self.text())
                self.assertIn("T8 dream  : its manifest and answers file = their pins", self.text())
                for secret in SECRETS:
                    self.assertNotIn(secret, self.text())
                del t8._lines[:]
                T8_ANSWERS_SHA256 = {"llada": "0" * 64, "dream": "0" * 64}
                self.assertEqual(run_check(), 1)
                self.assertIn("T9 run : NOT READY", self.text())
        finally:
            T8_MANIFEST_SHA256, T8_ANSWERS_SHA256, T8_DIR, CHECK_REPORT, dr.TECHQA_V1 = saved

    def test_the_modal_run_in_a_test_world(self):
        global T8_MANIFEST_SHA256, T8_ANSWERS_SHA256, T8_DIR, T9_DIR, REPORT
        x, tb = self.x, self.tb
        saved9 = (T8_MANIFEST_SHA256, T8_ANSWERS_SHA256, T8_DIR, T9_DIR, REPORT)
        saved = (tp.TRAJ_ROOTS, tp.T6_DIR, dr.TECHQA_V1, t8.load_t6b, t8.PILOT_RETIRED,
                 t8.PILOT_FRAME_N, t8.T6B_MANIFEST_SHA256, t8.T6B_ANSWERS_SHA256,
                 tb.load_inputs, tb.LladaBackend, tb.DreamBackend)
        stubs = x.w.backends()
        try:
            T8_MANIFEST_SHA256, T8_ANSWERS_SHA256 = dict(x.m_pins), dict(x.a_pins)
            T8_DIR, T9_DIR, REPORT = x.w.t8, x.t9, x.w.tmp / "report9.txt"
            tp.TRAJ_ROOTS, tp.T6_DIR, dr.TECHQA_V1 = x.w.roots, x.w.t6, dict(x.w.spec)
            t8.load_t6b = lambda *a, **k: tb
            t8.PILOT_RETIRED, t8.PILOT_FRAME_N = tuple(x.w.RETIRED), 11
            t8.T6B_MANIFEST_SHA256, t8.T6B_ANSWERS_SHA256 = x.w.m_pins, x.w.a_pins
            tb.load_inputs = lambda: x.w.inputs
            tb.LladaBackend, tb.DreamBackend = (lambda: stubs["llada"]), (lambda: stubs["dream"])
            with x.w.techqa_here():
                self.assertEqual(modal_run(), 0, self.text())
                text = REPORT.read_text(encoding="utf-8")
                self.assertIn("RESULT: PASS - 2 models x 17 trajectories certified", text)
                for line in ("  code      : stepT6b_generate.py", "  freeze    :",
                             "  T8 code   : stepT8_generate.py", "  v1.0      :", "  T6b       :",
                             "  T8 run    : the PASS full run", "LOCK 6 complete       : PASS"):
                    self.assertIn(line, text)
                for secret in SECRETS:
                    self.assertNotIn(secret, text)
                self.assertTrue((x.t9 / CERT_NAME).exists())
                x.path("llada", "cs_20001").unlink()
                del t8._lines[:]
                self.assertEqual(modal_run(), 1)
                self.assertIn("RESULT: FAIL - nothing is certified", REPORT.read_text(encoding="utf-8"))
                dr.TECHQA_V1 = None
                del t8._lines[:]
                self.assertEqual(modal_run(), 1)
                self.assertIn("STOPPED - techqa v1.0 is not frozen yet", REPORT.read_text(encoding="utf-8"))
        finally:
            T8_MANIFEST_SHA256, T8_ANSWERS_SHA256, T8_DIR, T9_DIR, REPORT = saved9
            (tp.TRAJ_ROOTS, tp.T6_DIR, dr.TECHQA_V1, t8.load_t6b, t8.PILOT_RETIRED,
             t8.PILOT_FRAME_N, t8.T6B_MANIFEST_SHA256, t8.T6B_ANSWERS_SHA256,
             tb.load_inputs, tb.LladaBackend, tb.DreamBackend) = saved

    def test_entry_point_does_nothing_off_modal(self):
        if t8.on_modal():
            self.skipTest("running on Modal")
        buf, real = io.StringIO(), sys.stdout
        sys.stdout = buf
        try:
            code = main([])
        finally:
            sys.stdout = real
        self.assertEqual(code, 2)
        self.assertIn("modal_app.py::run_cpu --script stepT9_reconstruction_lock.py", buf.getvalue())


class TestRehearsal(_Base):
    """T6b's own code writes a pilot and T8's writes the rest, with the REAL samplers on
    tiny models; T9 then checks the files. Skipped where torch is not installed."""

    def setUp(self):
        super().setUp()
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        torch.set_num_threads(1)
        TinyLM, TinyDream = t8._tiny_models(torch)
        models = (TinyLM(1, config.MODEL_LLADA), TinyDream(2, config.MODEL_DREAM))
        tb = self.tb
        self.x = TWorld(tb, backends=lambda faults=None, cls=None: t8._rehearsal_backends(
            tb, torch, *models))
        del t8._lines[:]

    def tearDown(self):
        self.x.close()

    def test_t9_on_files_the_real_samplers_wrote(self):
        code, res, cert = self.x.run()
        self.assertEqual((code, cert), (0, "written"), self.text())
        for a in ARMS:
            self.assertEqual((res[a].n, res[a].retired), (17, 1))

    def test_a_trajectory_moved_one_reveal_fails(self):
        def swap(t):
            m = t.mask_state.copy()
            later = int(np.argmax(m.sum(axis=0) > 1))         # a position revealed after round 1
            m[0, later] = 0                                   # ... now revealed in round 0
            t.mask_state = m
        self.x.tamper("dream", "cs_20001", swap)
        code, res, _ = self.x.run()
        self.assertEqual(code, 1)
        self.assertIn("cs_20001", res["dream"].fails.get("ids", []) + res["dream"].fails.get("text", []))


def run_tests() -> int:
    t8.QUIET = True
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    t8.QUIET = False
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    print(f"  stepT9_reconstruction_lock.py sha256 {lf_sha256(Path(__file__))[:16]}..., "
          f"stepT8_generate.py {T8_SHA256[:16]}... = its pin (line endings as LF)")
    return 0 if result.wasSuccessful() else 1


# ===========================================================================
#  main
# ===========================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step T9: the reconstruction LOCK on every "
                                             "techqa trajectory.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="tests with invented items (laptop)")
    mode.add_argument("--check", action="store_true", help="the inputs and pins, no GPU (laptop)")
    mode.add_argument("--run", action="store_true",
                      help="the LOCK here (Modal's run_cpu does this without a flag)")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    if args.check:
        return run_check()
    if args.run or t8.on_modal():
        return modal_run()
    print("Nothing done. On the laptop use --test or --check. On Modal, after T8-2:")
    print("    modal run --detach modal_app.py::run_cpu --script stepT9_reconstruction_lock.py")
    return 2


if __name__ == "__main__":
    sys.exit(main())
