#!/usr/bin/env python3
"""
Step T6b - the pilot's trajectories: the 350 S1 items x LLaDA-8B and Dream-7B
=============================================================================

    python scripts\\stepT6b_generate.py --test      # laptop: tests, with stand-in models
    python scripts\\stepT6b_generate.py --check     # laptop: inputs and pins, no GPU
    modal run --detach modal_app.py::run --script stepT6b_generate.py

A100, about 30 minutes and about $1 in all: two model loads from the cache
Volume, 350 LLaDA generations at Phase C's 2.01 s and 350 Dream generations at
1.76 s, then a check of every file. **--detach is not optional** (modal_app.py).

WHAT IT DOES
============
1. Inputs, each against its pin: t4_batch1 (on the data Volume), S1 drawn by
   T5's rule H1 (`src/techqa_pilot.py`), and the matcher's code digest - the
   matcher was frozen before any model answered any TechQA item, and this run
   refuses to start if src/techqa_match.py is not that version. The records are
   built by the pipeline's own loader (`data.load_records`), pass
   `data_quality.clean_records` unchanged and pass the evidence guard.
2. Generation, Phase C's decoders unchanged: LLaDA with `logging_patch.
   generate_with_logging` (gen 64, steps 64, block 32, temperature 0, full
   precision - a quantised load stops the run), then Dream with step 13c's
   port (`generate_with_logging_dream`, alg "origin", gen 64, steps 64), only
   after step 13c's reconstruction LOCK directory is found. Prompts are Phase
   C's: "<question>\\n\\nAnswer as briefly as possible." in each model's chat
   template. Before every item, python, numpy and torch are seeded with
   `techqa_pilot.seed_for(qid)`, so each trajectory can be regenerated on its
   own (Dream's sampler draws random numbers; LLaDA's does not).
3. Resume by file, as in Phase C: an item whose .npz exists is skipped - after
   its stored question is compared with the item's. A file whose question
   differs stops the run; nothing is ever overwritten.
4. A check of every trajectory: the question and qid, the decoder settings, the
   array shapes, all 64 rounds recorded, the reconstruction (Step 6's
   `reconstruct_final` equals `final_ids`), the prompt ids rebuilt from the
   item, the model and the seed.
5. Two files per arm on the data Volume, under data/techqa/t6/:
       t6b_manifest_<arm>.json    per item: question, prompt and file sha256
       t6b_answers_<arm>.jsonl    per item: the answer as scored (cleaned)
   Their sha256 go in the report, so the answers are sealed from today.

BLINDNESS (claude/stepT6-preregistration.md)
============================================
The report prints counts, qids, digests and timings only: never a question, a
gold or an answer. Nothing scores an answer here - correctness is T6c's. Until
the T5 retest is sealed, nobody downloads data/techqa/t6/ or any trajectory:
reading a model's answer to an S1 item would refresh Ankur's memory of the
items the retest is drawn from.
"""

import argparse
import gc
import importlib.util
import io
import json
import os
import sys
import time
import unittest
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from src import (config, data, data_quality, gold_match as gm, logging_patch,
                     techqa, techqa_match as tm, techqa_pilot as tp)
except ImportError as exc:
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

HERE = Path(__file__).resolve().parent
MATCHER_DIGEST = "d83fc7e923164b1b1e91282b4045519114f68234277544e60f4bdb8b496929d6"
REPORT = config.OUT_DIR / "stepT6b_generation.txt"
CHECK_REPORT = config.OUT_DIR / "stepT6b_check.txt"
MANIFEST_FORMAT = "techqa-t6b-manifest/1"
ANSWERS_FORMAT = "techqa-t6b-answers/1"
SEC_PER_Q = {"llada": 2.01, "dream": 1.76}        # measured in Phase C, A100
USD_PER_HOUR = 2.10
PROGRESS_EVERY = 25
MODEL_ID = {"llada": config.MODEL_LLADA, "dream": config.MODEL_DREAM}
ALG = "origin"                                    # step 13c / 13d
REMOTE_ROOT = "/root/triage"                      # modal_app.py

_lines: List[str] = []
QUIET = False                                     # the tests collect the lines without printing


def say(text: str = "") -> None:
    if not QUIET:
        print(text, flush=True)
    _lines.append(text)


class Stop(Exception):
    """A condition under which nothing more may run; the message says why."""


def on_modal() -> bool:
    return str(config.REPO_ROOT) == REMOTE_ROOT or "MODAL_TASK_ID" in os.environ


# ===========================================================================
# Inputs
# ===========================================================================

@dataclass
class Inputs:
    items: List[dict]                                  # S1, sorted by qid
    records: Dict[str, "data.QARecord"]                # qid -> the pipeline's record
    notes: List[str] = field(default_factory=list)     # one line per input check


def matcher_digest() -> str:
    return tm.code_digest_of(Path(tm.__file__).read_bytes())


def records_for(items: Sequence[dict]) -> Dict[str, "data.QARecord"]:
    """The pipeline's record of each item, built as `data._load_techqa` builds it."""
    out = {}
    for it in items:
        rec = data._norm_techqa(it)
        rec.split = tp.SPLIT
        out[it["qid"]] = rec
    return out


def check_records(items: Sequence[dict], records: Dict[str, "data.QARecord"],
                  via_loader: bool) -> List[str]:
    """The record checks; raises Stop on the first failure, returns report lines."""
    lines = []
    if via_loader:
        wanted = {it["qid"] for it in items}
        loaded = {}
        for name in sorted(techqa.DATASETS):
            for rec in data.load_records(name, split=tp.SPLIT):
                if rec.qid in wanted:
                    loaded[rec.qid] = rec
        if set(loaded) != wanted:
            raise Stop(f"data.load_records returned {len(loaded)} of the {len(wanted)} S1 items")
        diff = [q for q in wanted if loaded[q].to_json() != records[q].to_json()]
        if diff:
            raise Stop(f"data.load_records builds {len(diff)} S1 records differently "
                       f"(first: {sorted(diff)[0]})")
        lines.append(f"  loader    : data.load_records(split={tp.SPLIT!r}) gives the same "
                     f"{len(loaded)} records")
    recs = [records[it["qid"]] for it in items]
    if any(not (r.question and r.gold_answers) for r in recs):
        raise Stop("an S1 record has no question or no gold answer")
    kept, _exc, _rep = data_quality.clean_records(recs)
    same = len(kept) == len(recs) and all(a.to_json() == b.to_json() for a, b in zip(recs, kept))
    if not same:
        raise Stop("data_quality.clean_records changed or dropped an S1 record")
    lines.append(f"  quality   : clean_records keeps all {len(recs)} records unchanged")
    for r in recs:
        try:
            data.assert_evidence_withheld(data.build_prompt_text(r.question, r.choices), r)
        except Exception as exc:
            raise Stop(f"{r.qid}: the evidence guard refused the prompt ({type(exc).__name__})")
    lines.append(f"  guard     : no prompt carries its item's evidence ({len(recs)} of {len(recs)})")
    return lines


def load_inputs(path: Optional[Path] = None, batch_sha: Optional[str] = tp.BATCH_SHA256,
                s1_sha: Optional[str] = tp.S1_SHA256, via_loader: bool = True) -> Inputs:
    path = Path(path) if path else tp.batch_path()
    try:
        items = tp.load_s1(path, batch_sha, s1_sha)
    except FileNotFoundError:
        raise Stop(f"{path} is missing. On Modal it must be on the data Volume first:\n"
                   f"    modal volume put --force triage-data "
                   f"data\\techqa\\drafts\\{path.name} techqa/drafts/{path.name}")
    except tp.PinError as exc:
        raise Stop(f"{exc}. Upload the pinned batch again (the command above) and re-run.")
    notes = [f"  batch     : {path.name}, sha256 {tp.sha256_bytes(path.read_bytes())[:16]}... "
             f"= its pin",
             f"  S1        : {len(items)} items by T5's rule H1, digest "
             f"{tp.qids_digest(it['qid'] for it in items)[:16]}... = its pin"]
    records = records_for(items)
    notes += check_records(items, records, via_loader)
    return Inputs(items, records, notes)


def check_matcher(pinned: str = MATCHER_DIGEST) -> str:
    got = matcher_digest()
    if got != pinned:
        raise Stop(f"src/techqa_match.py has digest {got[:16]}..., pinned {pinned[:16]}... "
                   f"The matcher must be the version frozen before generation; save it "
                   f"again from the files Claude sent.")
    return f"  matcher   : {tm.VERSION}, digest {got[:16]}... = its pin (frozen before generation)"


# ===========================================================================
# Backends: the two models, behind one small interface
# ===========================================================================

def check_decoder(traj, arm: str) -> List[str]:
    """Problems with a trajectory's decoder settings (empty when it is Phase C's)."""
    bad = []
    if (int(traj.gen_length), int(traj.steps)) != (config.GEN_LENGTH, config.DENOISING_STEPS):
        bad.append(f"gen {traj.gen_length} steps {traj.steps}")
    want_block = config.BLOCK_LENGTH if arm == "llada" else config.GEN_LENGTH
    if int(traj.block_length) != want_block:
        bad.append(f"block {traj.block_length}")
    if float(traj.temperature) != 0.0:
        bad.append(f"temperature {traj.temperature}")
    return bad


class Backend:
    """One model. `generate` returns a logging_patch.Trajectory."""
    arm = ""

    def __init__(self):
        self.tok = None
        self.hook_errors: Dict[str, int] = {}

    def load(self) -> str:
        raise NotImplementedError

    def load_tokenizer(self) -> None:
        raise NotImplementedError

    def prompt_ids(self, rec) -> List[int]:
        raise NotImplementedError

    def generate(self, rec, seed: int):
        raise NotImplementedError

    def answer(self, final_ids) -> str:
        return gm.final_answer(final_ids, self.tok)

    def unload(self) -> None:
        pass


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def require_full_precision(label: str) -> None:
    if not str(label).startswith("0"):
        raise Stop(f"LLaDA loaded as config {label!r}, not full precision. Quantisation "
                   f"changes the logits this project measures; run on an A100 "
                   f"(modal run --detach modal_app.py::run --script stepT6b_generate.py).")


class LladaBackend(Backend):
    arm = "llada"

    def load(self) -> str:
        from src import model_utils
        self.model, self.tok, self.label = model_utils.load_model_and_tokenizer(
            config.MODEL_LLADA, log=say)
        require_full_precision(self.label)
        self.mask_id = model_utils.resolve_mask_id(self.tok, config.MODEL_LLADA)
        return f"{self.label}; mask id {self.mask_id}"

    def load_tokenizer(self) -> None:
        if self.tok is None:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(config.MODEL_LLADA, trust_remote_code=True)

    def prompt_ids(self, rec) -> List[int]:
        return list(map(int, data.build_prompt_ids(self.tok, rec)))

    def generate(self, rec, seed: int):
        config.set_seeds(seed)
        _answer, traj = logging_patch.generate_with_logging(
            self.model, self.tok, data.build_prompt_ids(self.tok, rec),
            gen_length=config.GEN_LENGTH, steps=config.DENOISING_STEPS,
            block_length=config.BLOCK_LENGTH, temperature=0.0,
            question=rec.question, question_id=rec.qid,
            quant_config=self.label, seed=seed, mask_id=self.mask_id)
        return traj

    def unload(self) -> None:
        self.model = None
        _free_gpu()


class DreamBackend(Backend):
    arm = "dream"

    def _port(self):
        spec = importlib.util.spec_from_file_location("dream_port", HERE / "step13c_dream_port.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["dream_port"] = mod
        spec.loader.exec_module(mod)
        return mod

    def load(self) -> str:
        import torch
        from transformers import AutoModel
        self.port = self._port()
        self.load_tokenizer()
        self.model = AutoModel.from_pretrained(
            config.MODEL_DREAM, torch_dtype=torch.bfloat16,
            trust_remote_code=True, device_map="cuda").eval()
        self.mask_id = int(self.tok.mask_token_id)
        return f"bf16, no quantisation; mask id {self.mask_id}; eos id {self.tok.eos_token_id}"

    def load_tokenizer(self) -> None:
        if self.tok is None:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(config.MODEL_DREAM, trust_remote_code=True)

    def _ids(self, rec):
        """Step 13d's `build_ids`, for a non-CommonsenseQA record."""
        text = data.build_prompt_text(rec.question, rec.choices)
        try:
            return self.tok.apply_chat_template([{"role": "user", "content": text}],
                                                add_generation_prompt=True, return_tensors="pt")
        except Exception:
            return self.tok(text, return_tensors="pt")["input_ids"]

    def prompt_ids(self, rec) -> List[int]:
        return [int(t) for t in self._ids(rec)[0].tolist()]

    def generate(self, rec, seed: int):
        config.set_seeds(seed)
        _answer, traj, _seen, errs = self.port.generate_with_logging_dream(
            self.model, self.tok, self._ids(rec).to(self.model.device),
            gen_length=config.GEN_LENGTH, steps=config.DENOISING_STEPS,
            alg=ALG, mask_id=self.mask_id, question=rec.question,
            question_id=rec.qid, seed=seed)
        if errs:
            self.hook_errors[rec.qid] = len(errs)
        return traj

    def unload(self) -> None:
        self.model = None
        _free_gpu()


# ===========================================================================
# The run
# ===========================================================================

CHECKS = ("file", "question", "decoder", "shape", "rounds", "reconstruct", "prompt",
          "model", "seed")


@dataclass
class ArmResult:
    arm: str
    before: int = 0                    # on disk when the run started
    generated: int = 0
    gen_seconds: float = 0.0
    loaded: str = ""
    failures: Dict[str, List[str]] = field(default_factory=dict)   # check -> qids
    verified: int = 0
    empty: int = 0
    truncated: int = 0
    manifest_sha: str = ""
    answers_sha: str = ""
    hook_errors: Dict[str, int] = field(default_factory=dict)


def preflight(inputs: Inputs, roots: Dict[str, Path], lock_dir: Path,
              arms: Sequence[str]) -> Dict[str, List[dict]]:
    """Stops on anything that must not be built on; returns the items to generate."""
    if "dream" in arms and not Path(lock_dir).exists():
        raise Stop(f"{lock_dir} is missing, so step 13c's reconstruction LOCK has not run "
                   f"for this Dream configuration. No Dream trajectory is generated "
                   f"without it (step 13d's rule).")
    todo: Dict[str, List[dict]] = {}
    for arm in arms:
        todo[arm] = []
        for it in inputs.items:
            path = tp.traj_path(arm, it, roots)
            if not path.exists():
                todo[arm].append(it)
                continue
            try:
                traj = logging_patch.Trajectory.load(path)
            except Exception as exc:
                raise Stop(f"{arm} {it['qid']}: {path.name} exists but cannot be read "
                           f"({type(exc).__name__}). Move it aside and re-run; it is "
                           f"never overwritten.")
            rec = inputs.records[it["qid"]]
            if traj.question != rec.question or traj.question_id != rec.qid:
                raise Stop(f"{arm} {it['qid']}: the stored trajectory was generated for "
                           f"another question. An item's text never changes under its qid "
                           f"(D5); find out why before anything is regenerated.")
    return todo


def generate_arm(arm: str, backend: Backend, inputs: Inputs, todo: List[dict],
                 roots: Dict[str, Path], result: ArmResult) -> None:
    if not todo:
        return
    say(f"  {arm}: loading {MODEL_ID[arm]}")
    result.loaded = backend.load()
    say(f"  {arm}: loaded ({result.loaded})")
    t0 = time.time()
    for i, it in enumerate(todo, 1):
        rec = inputs.records[it["qid"]]
        traj = backend.generate(rec, tp.seed_for(it["qid"]))
        bad = check_decoder(traj, arm)
        if bad:
            raise Stop(f"{arm} {it['qid']}: generated with {', '.join(bad)}, not Phase C's "
                       f"decoder. Nothing was saved for it.")
        traj.save(tp.traj_path(arm, it, roots))
        result.generated += 1
        if i % PROGRESS_EVERY == 0 or i == len(todo):
            el = time.time() - t0
            say(f"    {arm} {i:4d} / {len(todo)}   {el / i:5.2f} s/item   "
                f"${el / 3600 * USD_PER_HOUR:5.2f} so far")
    result.gen_seconds = time.time() - t0
    result.hook_errors = dict(backend.hook_errors)
    backend.unload()


def verify_arm(arm: str, backend: Backend, inputs: Inputs, roots: Dict[str, Path],
               t6_dir: Path, result: ArmResult) -> None:
    """Every check on every trajectory, then the manifest and the answers file."""
    if backend.tok is None:
        backend.load_tokenizer()
    fails: Dict[str, List[str]] = {}
    rows, answers = [], []

    def fail(check: str, qid: str) -> None:
        fails.setdefault(check, []).append(qid)

    for it in inputs.items:
        qid = it["qid"]
        rec = inputs.records[qid]
        path = tp.traj_path(arm, it, roots)
        try:
            traj = logging_patch.Trajectory.load(path)
        except Exception:
            fail("file", qid)
            continue
        if traj.question != rec.question or traj.question_id != qid:
            fail("question", qid)
        if check_decoder(traj, arm):
            fail("decoder", qid)
        shape = (config.DENOISING_STEPS, config.GEN_LENGTH)
        arrays = (traj.pred_ids, traj.pred_probs, traj.entropy, traj.mask_state)
        if any(tuple(a.shape) != shape for a in arrays) or tuple(traj.final_ids.shape) != shape[1:]:
            fail("shape", qid)
            continue
        if not bool(np.all(traj.pred_probs.max(axis=1) > 0)):
            fail("rounds", qid)
        if not np.array_equal(traj.reconstruct_final(), traj.final_ids):
            fail("reconstruct", qid)
        if [int(t) for t in traj.prompt_ids] != backend.prompt_ids(rec):
            fail("prompt", qid)
        if not model_matches(traj.model_id, arm):
            fail("model", qid)
        if int(traj.seed) != tp.seed_for(qid):
            fail("seed", qid)
        final = [int(t) for t in traj.final_ids.tolist()]
        n_content = sum(1 for t in final if t not in (int(traj.eos_id), int(traj.mask_id)))
        answer = backend.answer(traj.final_ids)
        truncated = n_content >= config.GEN_LENGTH - 2          # features.label_measures
        result.empty += int(answer == "")
        result.truncated += int(truncated)
        rows.append({"qid": qid, "dataset": rec.dataset,
                     "question_sha256": tp.question_sha256(rec.question),
                     "prompt_sha256": tp.sha256_text(json.dumps([int(t) for t in traj.prompt_ids])),
                     "file": path.relative_to(config.DATA_DIR).as_posix()
                     if _is_under(path, config.DATA_DIR) else path.name,
                     "npz_sha256": tp.sha256_bytes(path.read_bytes()),
                     "seed": int(traj.seed), "elapsed_s": round(float(traj.elapsed_s), 3)})
        answers.append({"qid": qid, "dataset": rec.dataset, "arm": arm, "answer": answer,
                        "n_content": n_content, "truncated": truncated})
    result.failures = fails
    result.verified = len(inputs.items) - len(set(q for qs in fails.values() for q in qs))
    t6_dir = Path(t6_dir)
    t6_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"format": MANIFEST_FORMAT, "arm": arm, "model": MODEL_ID[arm],
                "decoder": {"gen_length": config.GEN_LENGTH, "steps": config.DENOISING_STEPS,
                            "block_length": config.BLOCK_LENGTH if arm == "llada" else None,
                            "temperature": 0.0, "alg": ALG if arm == "dream" else None,
                            "tag": config.RUN_TAG if arm == "llada" else tp.DREAM_TAG},
                "split": tp.SPLIT, "batch_sha256": tp.BATCH_SHA256, "s1_sha256": tp.S1_SHA256,
                "matcher": {"version": tm.VERSION, "digest": MATCHER_DIGEST},
                "seed_prefix": tp.SEED_PREFIX, "items": rows}
    mpath = tp.manifest_path(arm, t6_dir)
    mpath.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    apath = tp.answers_path(arm, t6_dir)
    head = {"format": ANSWERS_FORMAT, "arm": arm, "n": len(answers),
            "note": "model answers to S1 items: not to be opened before the T5 retest is sealed"}
    apath.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [head] + answers) + "\n",
                     encoding="utf-8")
    result.manifest_sha = tp.sha256_bytes(mpath.read_bytes())
    result.answers_sha = tp.sha256_bytes(apath.read_bytes())


def model_matches(model_id: str, arm: str) -> bool:
    """The hub id, or a local snapshot path of the same model (transformers may
    record either in `config._name_or_path`)."""
    want = MODEL_ID[arm]
    return model_id == want or want.split("/")[-1] in str(model_id)


def _is_under(path: Path, root: Path) -> bool:
    try:
        Path(path).relative_to(root)
        return True
    except ValueError:
        return False


def run(inputs: Inputs, backends: Dict[str, Backend], roots: Optional[Dict[str, Path]] = None,
        t6_dir: Optional[Path] = None, lock_dir: Optional[Path] = None,
        matcher_pin: str = MATCHER_DIGEST) -> Tuple[int, Dict[str, ArmResult]]:
    roots = roots or tp.TRAJ_ROOTS
    t6_dir = Path(t6_dir or tp.T6_DIR)
    lock_dir = Path(lock_dir or tp.DREAM_LOCK_DIR)
    arms = [a for a in tp.ARMS if a in backends]
    t_start = time.time()
    say("=" * 78)
    say("  TRIAGE - TechQA - step T6b: the pilot's trajectories (S1 x LLaDA, Dream)")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    say("=" * 78)
    say(f"  decoder   : gen {config.GEN_LENGTH}, steps {config.DENOISING_STEPS}; LLaDA block "
        f"{config.BLOCK_LENGTH} (tag {config.RUN_TAG}); Dream alg {ALG} (tag {tp.DREAM_TAG})")
    say("  prompt    : the question, then \"Answer as briefly as possible.\", in each model's "
        "chat template")
    say(f"  seeds     : techqa_pilot.seed_for(qid), set before every item")
    for line in inputs.notes:
        say(line)
    say(check_matcher(matcher_pin))
    todo = preflight(inputs, roots, lock_dir, arms)
    if "dream" in arms:
        say(f"  Dream gate: step 13c's LOCK directory is present ({lock_dir.name})")
    results = {a: ArmResult(a, before=len(inputs.items) - len(todo[a])) for a in arms}
    for a in arms:
        say(f"  {a:6}    : {results[a].before} of {len(inputs.items)} on disk, "
            f"{len(todo[a])} to generate (about {len(todo[a]) * SEC_PER_Q[a] / 60:.0f} min)")
    say("")
    say("  GENERATING")
    for a in arms:
        generate_arm(a, backends[a], inputs, todo[a], roots, results[a])
        if not todo[a]:
            say(f"  {a}: nothing to generate")
    say("")
    say("  CHECKING EVERY TRAJECTORY")
    for a in arms:
        verify_arm(a, backends[a], inputs, roots, t6_dir, results[a])
    ok = all(not r.failures and not r.hook_errors and r.verified == len(inputs.items)
             for r in results.values())
    report(inputs, results, t6_dir, ok, time.time() - t_start)
    return (0 if ok else 1), results


def report(inputs: Inputs, results: Dict[str, ArmResult], t6_dir: Path, ok: bool,
           seconds: float) -> None:
    n = len(inputs.items)
    for a, r in results.items():
        say("")
        say(f"  ARM {a.upper()}  ({MODEL_ID[a]})")
        if r.loaded:
            say(f"    loaded       : {r.loaded}")
        say(f"    on disk before : {r.before}")
        say(f"    generated now  : {r.generated}"
            + (f"   ({r.gen_seconds / max(r.generated, 1):.2f} s/item, "
               f"${r.gen_seconds / 3600 * USD_PER_HOUR:.2f})" if r.generated else ""))
        say(f"    checked        : {r.verified} of {n} pass every check")
        for c in CHECKS:
            qs = r.failures.get(c, [])
            say(f"      {c:12} {n - len(qs):4d} of {n}"
                + (f"   FAIL: {' '.join(qs[:12])}" if qs else ""))
        if r.hook_errors:
            say(f"    HOOK ERRORS    : {len(r.hook_errors)} items "
                f"({' '.join(sorted(r.hook_errors)[:12])}) - our bug, not the model's")
        say(f"    empty answers  : {r.empty}   (count only)")
        say(f"    answers at the 64-token limit: {r.truncated}   (count only)")
        say(f"    manifest       : {tp.manifest_path(a, t6_dir).name}  sha256 {r.manifest_sha}")
        say(f"    answers        : {tp.answers_path(a, t6_dir).name}  sha256 {r.answers_sha}")
    say("")
    say(f"  wall clock: {seconds / 60:.1f} min")
    say("  No question, gold or answer is printed in this report, and nothing here scores")
    say("  an answer (T6c does). The answers are sealed by the sha256 above.")
    say("")
    say("=" * 78)
    if ok:
        say(f"  RESULT: PASS - {len(results)} arms x {n} items, every trajectory checked.")
        say("  Next: send this report. Do NOT download data/techqa/t6/ or any trajectory")
        say("  before the T5 retest is sealed (the retest is released on or after")
        say("  2026-11-08 16:12 IST, then answered and sealed).")
    else:
        say("  RESULT: FAIL - see the checks above. Send this report; nothing is deleted.")
    say("=" * 78)


def save(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {path}")


# ===========================================================================
# --check: the laptop's pre-flight (no GPU, no model)
# ===========================================================================

def run_check() -> int:
    say("=" * 78)
    say("  TRIAGE - TechQA - step T6b --check: the inputs, before Modal")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    say("=" * 78)
    ok = True
    try:
        inputs = load_inputs()
        for line in inputs.notes:
            say(line)
        try:
            t5 = tp.t5_s1_qids()
        except tp.PinError:
            t5 = "unpinned"
        if t5 is None:
            say("  T5 sample : t5_sample.json is not here - skipped")
        elif t5 == "unpinned":
            say("  T5 sample : t5_sample.json does NOT match its pin - stop and send this report")
            ok = False
        elif t5 == [it["qid"] for it in inputs.items]:
            say(f"  T5 sample : the S1 rows of t5_sample.json are the same {len(t5)} qids")
        else:
            say("  T5 sample : DIFFERENT from S1 drawn here - stop and send this report")
            ok = False
        say(check_matcher())
        counts = {}
        for it in inputs.items:
            counts[tp.dataset_of(it)] = counts.get(tp.dataset_of(it), 0) + 1
        say("  datasets  : " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
        port = HERE / "step13c_dream_port.py"
        say(f"  Dream port: scripts/{port.name} {'found' if port.exists() else 'MISSING'}")
        ok = ok and port.exists()
        app = config.REPO_ROOT / "modal_app.py"
        say(f"  Modal app : {app.name} {'found' if app.exists() else 'MISSING'}")
        ok = ok and app.exists()
    except Stop as exc:
        say(f"\n  STOPPED - {exc}")
        ok = False
    say("")
    say("=" * 78)
    if ok:
        say("  RESULT: READY. Upload the batch to the data Volume, then start the run:")
        say("    modal volume put --force triage-data "
            "data\\techqa\\drafts\\t4_batch1.jsonl techqa/drafts/t4_batch1.jsonl")
        say("    modal run --detach modal_app.py::run --script stepT6b_generate.py")
    else:
        say("  RESULT: NOT READY - see above.")
    say("=" * 78)
    save(CHECK_REPORT)
    return 0 if ok else 1


# ===========================================================================
# Tests - stand-in models, invented items
# ===========================================================================

class StubTokenizer:
    """Characters as token ids; eos and mask ids outside that range."""
    eos_token_id = 900001
    mask_token_id = 900002

    def __init__(self, special: str = "<|eot_id|>"):
        self.special = special

    def encode_text(self, text: str) -> List[int]:
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = []
        for t in ids:
            t = int(t)
            if t in (self.eos_token_id, self.mask_token_id):
                out.append("" if skip_special_tokens else self.special)
            else:
                out.append(chr(t))
        return "".join(out)


class StubBackend(Backend):
    """A model that 'answers' with a fixed text per qid, revealing one position
    per round from the left, so that the reconstruction holds."""

    def __init__(self, arm: str, answer_of: Callable[[str], str], faults: Optional[dict] = None):
        super().__init__()
        self.arm = arm
        self.answer_of = answer_of
        self.faults = faults or {}
        self.loads = 0
        self.seeds: List[int] = []
        self.label = "0  FULL PRECISION (stub)"

    def load(self) -> str:
        self.loads += 1
        self.load_tokenizer()
        return self.label

    def load_tokenizer(self) -> None:
        self.tok = self.tok or StubTokenizer()

    def prompt_ids(self, rec) -> List[int]:
        return self.tok.encode_text(f"[{self.arm}] " + data.build_prompt_text(rec.question, rec.choices))

    def generate(self, rec, seed: int):
        import random
        self.seeds.append(seed)
        assert random.random() == _random_after_seed(seed), "seeds were not set before the item"
        steps, gl = config.DENOISING_STEPS, config.GEN_LENGTH
        text = self.answer_of(rec.qid)
        ids = (self.tok.encode_text(text) + [StubTokenizer.eos_token_id] * gl)[:gl]
        final = np.array(ids, dtype=np.int32)
        pred = np.tile(final, (steps, 1)).astype(np.int32)
        mask = np.ones((steps, gl), np.uint8)
        for r in range(steps):
            mask[r, :r] = 0                       # position i revealed during round i
        probs = np.full((steps, gl), 0.9, np.float32)
        if self.faults.get(rec.qid) == "rounds":
            probs[5] = 0.0
        if self.faults.get(rec.qid) == "reconstruct":
            final = final.copy()
            final[0] = final[0] + 1
        traj = logging_patch.Trajectory(
            pred_ids=pred, pred_probs=probs, entropy=np.zeros((steps, gl), np.float32),
            mask_state=mask, final_ids=final, question=rec.question, question_id=rec.qid,
            prompt_ids=self.prompt_ids(rec), model_id=MODEL_ID[self.arm], quant_config=self.label,
            seed=seed, steps=steps, gen_length=gl,
            block_length=config.BLOCK_LENGTH if self.arm == "llada" else gl,
            temperature=0.0, mask_id=StubTokenizer.mask_token_id,
            eos_id=StubTokenizer.eos_token_id, vocab_size=1000000, elapsed_s=0.01)
        return traj


def _random_after_seed(seed: int) -> float:
    import random
    state = random.getstate()
    random.seed(seed)
    v = random.random()
    random.setstate(state)
    return v


class _SeedingStub(StubBackend):
    def generate(self, rec, seed: int):
        config.set_seeds(seed)                    # what the real backends do
        return super().generate(rec, seed)


def _item(qid: str, domain: str, question: str, gold: str) -> dict:
    return {"qid": qid, "domain": domain, "subdomain": "test", "question": question,
            "gold_answers": [gold], "answer_type": "term", "numeric_value": None, "unit": None,
            "tolerance": None,
            "source": {"kind": "grounded", "title": "Invented", "url": "", "license": "CC0 1.0",
                       "passage": "", "revision": 0, "accessed": ""},
            "generator": {"method": "test", "template_id": None, "seed": None, "params": {}},
            "checks": {}, "verified_by_human": False}


class TestT6b(unittest.TestCase):
    SECRET_Q = "Which invented gas glows zyxwvut?"
    SECRET_GOLD = "Quuxonium"
    SECRET_ANSWER = "Frobnium is my answer"

    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())
        self.roots = {"llada": self.tmp / "traj" / "techqa" / "g64s64b32",
                      "dream": self.tmp / "traj" / "techqa_dream" / "dream_g64s64_origin"}
        self.lock = self.tmp / "traj" / "dream_lock" / "dream_g64s64_origin"
        self.lock.mkdir(parents=True)
        self.t6 = self.tmp / "t6"
        items = [_item("phy_10001", "physics", self.SECRET_Q, self.SECRET_GOLD),
                 _item("chem_10002", "chemistry", "What is the invented acid called?", "Plumbic"),
                 _item("bio_10003", "biology", "Name the invented organelle.", "Blorpsome")]
        self.items = sorted(items, key=lambda it: it["qid"])
        records = records_for(self.items)
        self.inputs = Inputs(self.items, records, check_records(self.items, records, False))
        del _lines[:]

    def backends(self, faults=None, cls=_SeedingStub):
        return {"llada": cls("llada", lambda q: self.SECRET_ANSWER if q == "phy_10001" else "x",
                             faults),
                "dream": cls("dream", lambda q: "", faults)}

    def run_(self, backends, pin=None):
        del _lines[:]
        code, res = run(self.inputs, backends, self.roots, self.t6, self.lock,
                        matcher_pin=pin or matcher_digest())
        return code, res, "\n".join(_lines)

    def test_full_run_then_resume(self):
        code, res, text = self.run_(self.backends())
        self.assertEqual(code, 0, text)
        self.assertEqual([res[a].generated for a in ("llada", "dream")], [3, 3])
        self.assertIn("RESULT: PASS", text)
        files = sorted(p.name for p in self.roots["llada"].rglob("*.npz"))
        self.assertEqual(files, ["bio_10003.npz", "chem_10002.npz", "phy_10001.npz"])
        m1 = res["llada"].manifest_sha
        b2 = self.backends()
        code, res2, text2 = self.run_(b2)
        self.assertEqual(code, 0, text2)
        self.assertEqual([res2[a].generated for a in ("llada", "dream")], [0, 0])
        self.assertEqual(b2["llada"].loads, 0)              # nothing to generate: no model load
        self.assertEqual(res2["llada"].manifest_sha, m1)

    def test_answers_and_manifest_files(self):
        code, res, _ = self.run_(self.backends())
        lines = tp.answers_path("llada", self.t6).read_text(encoding="utf-8").splitlines()
        head, rows = json.loads(lines[0]), [json.loads(x) for x in lines[1:]]
        self.assertEqual(head["format"], ANSWERS_FORMAT)
        self.assertEqual([r["qid"] for r in rows], [it["qid"] for it in self.items])
        self.assertEqual({r["qid"]: r["answer"] for r in rows}["phy_10001"], self.SECRET_ANSWER)
        self.assertEqual(res["dream"].empty, 3)
        man = json.loads(tp.manifest_path("dream", self.t6).read_text(encoding="utf-8"))
        self.assertEqual(man["matcher"]["digest"], MATCHER_DIGEST)
        self.assertEqual(man["items"][0]["seed"], tp.seed_for(man["items"][0]["qid"]))

    def test_report_prints_no_question_gold_or_answer(self):
        _, _, text = self.run_(self.backends())
        for secret in (self.SECRET_Q, self.SECRET_GOLD, self.SECRET_ANSWER, "zyxwvut",
                       "Quuxonium", "Frobnium", "Plumbic", "Blorpsome"):
            self.assertNotIn(secret, text)

    def test_seed_set_before_every_item(self):
        with self.assertRaises(AssertionError):            # a backend that does not seed
            self.run_(self.backends(cls=StubBackend))
        for p in self.tmp.joinpath("traj").rglob("*.npz"):
            p.unlink()
        b = self.backends()
        self.assertEqual(self.run_(b)[0], 0)
        self.assertEqual(sorted(b["llada"].seeds), sorted(tp.seed_for(it["qid"]) for it in self.items))

    def test_changed_question_stops_and_overwrites_nothing(self):
        self.run_(self.backends())
        path = tp.traj_path("llada", self.items[0], self.roots)
        before = path.read_bytes()
        self.inputs.records[self.items[0]["qid"]].question = "A different question?"
        with self.assertRaises(Stop) as cm:
            self.run_(self.backends())
        self.assertIn("another question", str(cm.exception))
        self.assertEqual(path.read_bytes(), before)

    def test_matcher_not_frozen_stops_before_anything(self):
        with self.assertRaises(Stop):
            self.run_(self.backends(), pin="0" * 64)
        self.assertFalse(self.roots["llada"].exists())

    def test_missing_dream_lock_stops_before_anything(self):
        self.lock.rmdir()
        with self.assertRaises(Stop) as cm:
            self.run_(self.backends())
        self.assertIn("LOCK", str(cm.exception))
        self.assertFalse(self.roots["llada"].exists())

    def test_quantised_llada_stops(self):
        with self.assertRaises(Stop):
            require_full_precision("A  all on GPU, NF4 + double quant")
        require_full_precision("0  FULL PRECISION, no quantisation (40 GiB card)")

    def test_bad_trajectories_are_reported(self):
        faults = {"phy_10001": "reconstruct", "bio_10003": "rounds"}
        code, res, text = self.run_(self.backends(faults))
        self.assertEqual(code, 1)
        self.assertEqual(res["llada"].failures.get("reconstruct"), ["phy_10001"])
        self.assertEqual(res["llada"].failures.get("rounds"), ["bio_10003"])
        self.assertIn("RESULT: FAIL", text)

    def test_wrong_decoder_stops_unsaved(self):
        class Bad(_SeedingStub):
            def generate(self, rec, seed):
                t = super().generate(rec, seed)
                t.steps = 32
                return t
        with self.assertRaises(Stop):
            self.run_({"llada": Bad("llada", lambda q: "x")})
        self.assertEqual(list(self.roots["llada"].rglob("*.npz")), [])

    def test_check_decoder(self):
        class T:
            gen_length, steps, block_length, temperature = 64, 64, 32, 0.0
        self.assertEqual(check_decoder(T, "llada"), [])
        self.assertTrue(check_decoder(T, "dream"))          # Dream's block is gen_length

    def test_off_modal_without_a_mode_does_nothing(self):
        if on_modal():
            self.skipTest("running on Modal")
        old = sys.argv
        try:
            sys.argv = ["stepT6b_generate.py"]
            buf = io.StringIO()
            real = sys.stdout
            sys.stdout = buf
            try:
                code = main()
            finally:
                sys.stdout = real
        finally:
            sys.argv = old
        self.assertEqual(code, 2)
        self.assertIn("--check", buf.getvalue())


class TestRealCallSignatures(unittest.TestCase):
    """The real backends call the real sampler and the real Dream port with
    arguments those functions accept, and with Phase C's values. No torch and no
    model needed: the call is recorded, then bound to the real signature."""

    def _rec(self):
        return records_for([_item("phy_10001", "physics", "What is the invented unit?", "x")])["phy_10001"]

    def test_llada_call(self):
        import inspect
        real = logging_patch.generate_with_logging
        seen = {}

        def record(*args, **kwargs):
            seen["args"], seen["kwargs"] = args, kwargs
            return "", "TRAJ"
        b = LladaBackend()
        b.model, b.tok, b.label, b.mask_id = object(), _ChatStub(), "0  FULL PRECISION", 126336
        logging_patch.generate_with_logging = record
        try:
            out = b.generate(self._rec(), 12345)
        finally:
            logging_patch.generate_with_logging = real
        self.assertEqual(out, "TRAJ")
        inspect.signature(real).bind(*seen["args"], **seen["kwargs"])
        kw = seen["kwargs"]
        self.assertEqual((kw["gen_length"], kw["steps"], kw["block_length"], kw["temperature"]),
                         (config.GEN_LENGTH, config.DENOISING_STEPS, config.BLOCK_LENGTH, 0.0))
        self.assertEqual((kw["seed"], kw["mask_id"], kw["question_id"]), (12345, 126336, "phy_10001"))
        self.assertEqual(seen["args"][2], b.prompt_ids(self._rec()))

    def test_dream_call(self):
        import inspect
        b = DreamBackend()
        port = b._port()
        real = port.generate_with_logging_dream
        seen = {}

        def record(*args, **kwargs):
            seen["args"], seen["kwargs"] = args, kwargs
            return "", "TRAJ", list(range(64)), []
        port.generate_with_logging_dream = record
        b.port, b.model, b.tok, b.mask_id = port, _DeviceStub(), _ChatStub(tensor=True), 151666
        out = b.generate(self._rec(), 777)
        self.assertEqual(out, "TRAJ")
        inspect.signature(real).bind(*seen["args"], **seen["kwargs"])
        kw = seen["kwargs"]
        self.assertEqual((kw["gen_length"], kw["steps"], kw["alg"], kw["seed"], kw["mask_id"]),
                         (config.GEN_LENGTH, config.DENOISING_STEPS, "origin", 777, 151666))
        self.assertEqual(seen["args"][2].moved_to, "cuda:0")
        self.assertEqual(b.prompt_ids(self._rec()), seen["args"][2].ids)


class _FakeTensor:
    def __init__(self, ids):
        self.ids = list(ids)
        self.moved_to = None

    def __getitem__(self, i):
        assert i == 0
        return self

    def tolist(self):
        return list(self.ids)

    def to(self, device):
        t = _FakeTensor(self.ids)
        t.moved_to = device
        return t


class _ChatStub:
    """apply_chat_template as LLaDA's (a list) or Dream's (a 1 x n tensor) tokenizer."""
    def __init__(self, tensor: bool = False):
        self.tensor = tensor

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True,
                            return_tensors=None):
        assert add_generation_prompt and messages[0]["role"] == "user"
        ids = [ord(c) for c in "<user>" + messages[0]["content"] + "<assistant>"]
        return _FakeTensor(ids) if (self.tensor and return_tensors == "pt") else ids


class _DeviceStub:
    device = "cuda:0"


class TestOnTheRealBatch(unittest.TestCase):
    """Runs only where t4_batch1 is present (Ankur's laptop, Claude's sandbox)."""

    def setUp(self):
        if not tp.batch_path().exists():
            self.skipTest("t4_batch1 is not here")

    def test_inputs(self):
        inputs = load_inputs()
        self.assertEqual(len(inputs.items), tp.S1_N)
        self.assertEqual(len(inputs.records), tp.S1_N)
        try:
            t5 = tp.t5_s1_qids()
        except tp.PinError:
            t5 = None                     # --check reports a T5 file that fails its pin
        if t5 is not None:
            self.assertEqual(t5, [it["qid"] for it in inputs.items])

    def test_seeds_are_32_bit_and_distinct(self):
        seeds = [tp.seed_for(it["qid"]) for it in load_inputs(via_loader=False).items]
        self.assertTrue(all(0 <= s < 2 ** 32 for s in seeds))
        self.assertEqual(len(set(seeds)), len(seeds))


def run_tests() -> int:
    global QUIET
    QUIET = True
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    return 0 if result.wasSuccessful() else 1


# ===========================================================================
# main
# ===========================================================================

def run_modal() -> int:
    try:
        inputs = load_inputs()
        code, _ = run(inputs, {"llada": LladaBackend(), "dream": DreamBackend()})
    except Stop as exc:
        say("")
        say(f"STOPPED - {exc}")
        code = 1
    save(REPORT)
    return code


def main() -> int:
    ap = argparse.ArgumentParser(description="Step T6b: the pilot's trajectories.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="tests with stand-in models")
    mode.add_argument("--check", action="store_true", help="the inputs and pins, no GPU")
    mode.add_argument("--generate", action="store_true",
                      help="generate here (Modal does this without a flag)")
    args = ap.parse_args()
    if args.test:
        return run_tests()
    if args.check:
        return run_check()
    if args.generate or on_modal():
        return run_modal()
    print("Nothing done. On the laptop use --test or --check; the generation runs on Modal:")
    print("    modal run --detach modal_app.py::run --script stepT6b_generate.py")
    return 2


if __name__ == "__main__":
    sys.exit(main())
