#!/usr/bin/env python3
"""
Phase T, step T4c - adjudication of T4a's flags and T4b's disagreement (D17)
============================================================================

    python scripts\\stepT4c_adjudicate.py --test        # regression tests, no GPU
    python scripts\\stepT4c_adjudicate.py --build       # apply the decisions (laptop)
    modal run --detach scripts\\stepT4c_adjudicate.py   # T4b's verifier on the fixed items
        (add --gpu H100:2 if no A100-80GB is free)
    python scripts\\stepT4c_adjudicate.py --analyse     # re-read a saved raw file

T4a flagged 17 items and T4b's verifier disagreed on one more. Under D17 every one
of these 18 items gets exactly one outcome, with a written reason. Claude wrote the
decisions in data\\techqa\\drafts\\t4c_spec.jsonl; this script checks them against
the flags they answer and applies them. It changes no existing item: a fix is a new
item under a new qid (D5), and the old qid is marked retired in the registry.

THE RUBRIC (claude/phase-t-techqa-plan.md, fixed 2026-10-05 before any flag or
disagreement was seen)
=================================================================================
  keep  the item is correct and has one answer; the flag or disagreement is the
        checker's error, and the reason names that error. Every keep is forced
        into T5's human sample.
  fix   a defect that rewording, an added alias or a stated convention cures. The
        fixed item takes a new qid, passes every check and T4b again, and the old
        qid is marked retired in the registry.
  drop  a defect that cannot be cured.
How each check's question was read is written in the spec's header (2026-10-10,
with the decisions). A fixed item takes the next free number in its domain's
grounded series, in batch order, as at T1 (bio_00007 -> bio_00011).

THE LOCKS of --build
====================
  L1 inputs     the batch, T4a's flags, T4b's files, the spec and the registry match
                their pins (the registry may already carry this build's changes)
  L2 coverage   one decision per adjudicated item: exactly the qids T4a flagged or
                T4b did not agree on, each quoting its own flags and codes; an allowed
                outcome; a reason; every keep forced into T5; every fix a new qid
  L3 items      every fixed item passes techqa.check_item, keeps its passage, type and
                domain, stores its overlap, changes its question or its aliases, and
                takes the next free qid
  L4 checks     T4a's checks K1-K6 over the batch after T4c (dropped and replaced
                items removed, fixed items in their place): every flag is one T4c has
                adjudicated - a kept item's own flags, a fix's expected flags - and
                there is no near-duplicate and no rule failure
  L5 registry   the old rows unchanged apart from the retirement marks; one new row
                per fixed qid; the pre-T4c registry re-serialises to its own bytes
  L6 reproduce  building twice gives the same bytes, and the fixed items are the
                bytes Claude's sandbox built (FIXED_SHA256)
The verifier run uses T4b's own rules and LOCKs: this script imports
scripts\\stepT4b_openbook_verify.py (hash-checked) for the prompts, the requests and
analyse(), and runs the same model commit with the same settings on Modal.

FILES
=====
    in   data\\techqa\\drafts\\t3_batch1.jsonl            T3d's batch
         data\\techqa\\checks\\t4a_flags.jsonl            T4a
         data\\techqa\\checks\\t4b.sha256, t4b_disagreements.jsonl   T4b
         data\\techqa\\drafts\\t4c_spec.jsonl             the decisions (Claude)
         data\\techqa\\qid_registry.jsonl
         scripts\\stepT4a_auto_checks.py, scripts\\stepT4b_openbook_verify.py (imported)
         T3a's two Parquet files in data\\techqa\\checks\\d11\\source\\ (K3)
    out  data\\techqa\\drafts\\t4c_fixed.jsonl, t4c_fixed.sha256   the fixed items
         data\\techqa\\checks\\t4c_decisions.jsonl        the decisions as applied
         data\\techqa\\qid_registry.jsonl                 new rows, retirement marks
         outputs\\stepT4c_build.txt
         data\\techqa\\checks\\t4c_raw.jsonl, t4c_verify.jsonl,
             t4c_disagreements.jsonl, t4c_verify.sha256    the verifier run
         outputs\\stepT4c_verify.txt

Reports print qids, outcomes, codes and counts - never a question, a gold answer, a
verifier answer or a reason (rule A6), because T5 asks people to answer before
they see the gold. The spec and the decisions file hold all of these: they are not
for T5's annotators.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:                    # on the laptop; the Modal container carries only this file
    from src import config                                             # noqa: E402
    from src import techqa                                             # noqa: E402
    LOCAL = True
except ImportError:                                                    # pragma: no cover
    LOCAL = False
try:
    import modal
except ImportError:                                                    # pragma: no cover
    modal = None

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                               # pragma: no cover
        pass

# ===========================================================================
# Pins
# ===========================================================================

BATCH_SHA256 = "d9217f8398811770714b94a38a088314b46139122a16856d9d0bf118b5837d64"     # T3d
T4A_FLAGS_SHA256 = "dbc92296a2f0ea0f590b50e8a8dfcee4bc38fe4f353d7babcd362ac405e77f79"  # T4a
T4B_FILES = (                                    # T4b's manifest, as on Ankur's laptop
    ("t4b_raw.jsonl", "b5dbf405d2bda7ed8f67e78081be031dc996e8c79324a275caf083ccff185be1"),
    ("t4b_verify.jsonl", "2116b59e16b71cf7b351ca6ef2fe1c4b08d5b1ff97af8f4c188db3e01fe720d4"),
    ("t4b_disagreements.jsonl",
     "898ebd65069310bb5fa2977a75038790e8b7e2938c9fd0163642c976e0bc9a5b"))
SPEC_SHA256 = "946911d00ed8ba576a2e7b66cba1fd048949b89a1db063f31c4d68dad43e7059"       # Claude
REGISTRY_BEFORE_SHA256 = "5ddb9027cfef84a16e7ec41c4214ead8e8213d7c436db24a9cb7077bc1e35216"
FIXED_SHA256 = "2ba615110ccd185f9d890a38e20eb951e770fd202aff75230339d93ac0e02cd3"  # sandbox build

# The two step scripts T4c imports, by code digest: sha256 of the text with CRLF
# turned into LF and trailing newlines removed, so an editor's line endings do not
# matter and any change to the code does.
STEP_CODE = {
    "stepT4a_auto_checks": "f6166990794b3557b5630ebf430c2879aef07d09964d6f229ab1573a29e3eb07",
    "stepT4b_openbook_verify": "576d4f46ea445bcfa26987e64cc1f79843fa187a7308fdef717abbc8bc4adcb2",
}

SPEC_FORMAT = "techqa-t4c/1"
REGISTRY_FORMAT = "techqa-qid/1"
FIX_BATCH = "t4c-fix1"
DATE = "2026-10-10"                              # the decisions' date; no clock is read
OUTCOMES = ("keep", "fix", "drop")
RETIRE_KEYS = ("retired_on", "retired_by", "retired_as", "replaced_by")

# The verifier, as in T4b (D16). same_verifier() compares every value with T4b's own.
MODEL = "google/gemma-4-31B-it"
REVISION = "842da3794eaa0b77d5f08bae87a17459d91ff475"
VLLM_VERSION = "0.29.0"
PIP_PINS = (f"vllm=={VLLM_VERSION}", "transformers==5.16.1", "huggingface_hub==1.30.0")
BASE_IMAGE = "nvidia/cuda:12.9.0-devel-ubuntu22.04"
GPU = "A100-80GB:2"
TENSOR_PARALLEL = 2
MAX_MODEL_LEN = 8192
SEED = 0
# The arguments of the generation calls, which must read the same in T4b's _generate.
CALL_TEXT = ('dtype="bfloat16", max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.90',
             "SamplingParams(temperature=0.0, max_tokens=r[\"max_tokens\"], seed=SEED)",
             'chat_template_kwargs={"enable_thinking": False}',
             "snapshot_download(MODEL, revision=REVISION)")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def code_digest(data: bytes) -> str:
    return sha256_text(data.decode("utf-8").replace("\r\n", "\n").rstrip("\n"))


def canon(obj) -> str:
    """One canonical JSON line: sorted keys, UTF-8 (as T3b, T3c and the registry)."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def canon_bytes(rows: Sequence[dict]) -> bytes:
    return "".join(canon(r) + "\n" for r in rows).encode("utf-8")


def _sha(obj) -> str:
    """The registry's hash of a question or an answer list (as T3b and T3c)."""
    return sha256_text(canon(obj))


class Stop(RuntimeError):
    """A condition that ends the run before any file is written."""


# ===========================================================================
# The GPU part (runs in the Modal container; it only generates text)
# ===========================================================================

def _generate(requests: List[dict], requests_sha256: str, prompt_texts_sha256: dict,
              limit: int = 0, out_dir: str = "/out") -> dict:
    """T4b's generation, on the fixed items: the same model commit, decoding and
    call arguments (CALL_TEXT). The prompts were built on the laptop by T4b's own
    build_requests, so the prompt texts' sha256 comes from there."""
    import torch
    import transformers
    import vllm
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams

    t0 = time.time()
    path = snapshot_download(MODEL, revision=REVISION)                # the cached weights
    t_download = time.time() - t0
    try:
        hf_vol.commit()
    except Exception as exc:                                           # pragma: no cover
        print(f"(could not commit the weights volume: {exc})")
    llm = LLM(model=path, tokenizer=path, tensor_parallel_size=TENSOR_PARALLEL,
              dtype="bfloat16", max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.90,
              seed=SEED)
    t_load = time.time() - t0 - t_download
    convs = [[{"role": "user", "content": r["prompt"]}] for r in requests]
    params = [SamplingParams(temperature=0.0, max_tokens=r["max_tokens"], seed=SEED)
              for r in requests]
    outs = llm.chat(convs, sampling_params=params, use_tqdm=True,
                    chat_template_kwargs={"enable_thinking": False})
    t_gen = time.time() - t0 - t_download - t_load
    rows = []
    for r, o in zip(requests, outs):                    # vLLM keeps the input order
        c = o.outputs[0]
        rows.append(OrderedDict([("id", r["id"]), ("prompt_sha256", sha256_text(r["prompt"])),
                                 ("text", c.text), ("finish_reason", c.finish_reason),
                                 ("n_tokens", len(c.token_ids))]))
    meta = OrderedDict([
        ("model", MODEL), ("revision_requested", REVISION),
        ("snapshot", Path(path).name), ("vllm", vllm.__version__),
        ("torch", torch.__version__), ("transformers", transformers.__version__),
        ("gpu_name", torch.cuda.get_device_name(0)), ("gpu_count", torch.cuda.device_count()),
        ("tensor_parallel", TENSOR_PARALLEL), ("max_model_len", MAX_MODEL_LEN), ("seed", SEED),
        ("temperature", 0.0), ("thinking", False),
        ("seconds", OrderedDict([("download", round(t_download, 1)), ("load", round(t_load, 1)),
                                 ("generate", round(t_gen, 1))])),
        ("requests_sha256", requests_sha256), ("n_requests", len(requests)),
        ("limit", limit), ("prompt_texts_sha256", prompt_texts_sha256),
        ("step", "T4c")])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(x, ensure_ascii=False) + "\n"
                   for x in [OrderedDict([("kind", "header"), ("meta", meta)])] + rows)
    (out / f"t4c_raw_{requests_sha256[:16]}.jsonl").write_bytes(data.encode("utf-8"))
    try:
        out_vol.commit()
    except Exception as exc:                                           # pragma: no cover
        print(f"(could not commit the output volume: {exc})")
    return {"meta": meta, "rows": rows}


if modal is not None:
    app = modal.App("techqa-t4c")
    image = (modal.Image.from_registry(BASE_IMAGE, add_python="3.12")      # = T4b's image
             .entrypoint([])
             .pip_install(*PIP_PINS)
             .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/root/.cache/huggingface"}))
    hf_vol = modal.Volume.from_name("techqa-hf-cache", create_if_missing=True)
    vllm_vol = modal.Volume.from_name("techqa-vllm-cache", create_if_missing=True)
    out_vol = modal.Volume.from_name("techqa-t4b-out", create_if_missing=True)

    @app.function(image=image, gpu=GPU, timeout=60 * 60,
                  volumes={"/root/.cache/huggingface": hf_vol, "/root/.cache/vllm": vllm_vol,
                           "/out": out_vol})
    def generate(requests: List[dict], requests_sha256: str, prompt_texts_sha256: dict,
                 limit: int = 0) -> dict:
        return _generate(requests, requests_sha256, prompt_texts_sha256, limit)

    @app.local_entrypoint()
    def main(gpu: str = "") -> None:
        run_remote(gpu=gpu)


# ===========================================================================
# Files, imports, small helpers (laptop)
# ===========================================================================

@dataclass
class Paths:
    techqa_dir: Path = field(default_factory=lambda: techqa.TECHQA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)
    scripts_dir: Path = REPO_ROOT / "scripts"

    def drafts(self, name: str) -> Path:
        return self.techqa_dir / "drafts" / name

    def checks(self, name: str) -> Path:
        return self.techqa_dir / "checks" / name

    @property
    def batch(self) -> Path:
        return self.drafts("t3_batch1.jsonl")

    @property
    def spec(self) -> Path:
        return self.drafts("t4c_spec.jsonl")

    @property
    def fixed(self) -> Path:
        return self.drafts("t4c_fixed.jsonl")

    @property
    def fixed_manifest(self) -> Path:
        return self.drafts("t4c_fixed.sha256")

    @property
    def registry(self) -> Path:
        return self.techqa_dir / "qid_registry.jsonl"

    @property
    def decisions(self) -> Path:
        return self.checks("t4c_decisions.jsonl")

    @property
    def raw(self) -> Path:
        return self.checks("t4c_raw.jsonl")

    @property
    def verify(self) -> Path:
        return self.checks("t4c_verify.jsonl")

    @property
    def disagreements(self) -> Path:
        return self.checks("t4c_disagreements.jsonl")

    @property
    def verify_manifest(self) -> Path:
        return self.checks("t4c_verify.sha256")

    @property
    def build_report(self) -> Path:
        return self.out_dir / "stepT4c_build.txt"

    @property
    def verify_report(self) -> Path:
        return self.out_dir / "stepT4c_verify.txt"


@dataclass(frozen=True)
class Pins:
    batch: str = BATCH_SHA256
    flags: str = T4A_FLAGS_SHA256
    t4b: Tuple[Tuple[str, str], ...] = T4B_FILES
    spec: str = SPEC_SHA256
    registry_before: str = REGISTRY_BEFORE_SHA256
    fixed: str = FIXED_SHA256
    step_code: Tuple[Tuple[str, str], ...] = tuple(STEP_CODE.items())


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


def file_sha(path: Path) -> Optional[str]:
    return sha256_bytes(path.read_bytes()) if path.exists() else None


def load_step(name: str, pins: Pins = Pins(), scripts_dir: Path = REPO_ROOT / "scripts"):
    """Import scripts/<name>.py by path, after checking its code digest."""
    path = scripts_dir / f"{name}.py"
    if not path.exists():
        raise Stop(f"{path} is missing; T4c imports it.")
    want = dict(pins.step_code)[name]
    got = code_digest(path.read_bytes())
    if got != want:
        raise Stop(f"{path.name} is not the delivered {name} (code digest {got[:16]}..., "
                   f"expected {want[:16]}...).")
    mod = sys.modules.get(name)
    if mod is not None and Path(getattr(mod, "__file__", "")).resolve() == path.resolve():
        return mod
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def same_verifier(t4b) -> List[str]:
    """Every difference between this file's verifier and T4b's."""
    diffs = []
    for k in ("MODEL", "REVISION", "VLLM_VERSION", "PIP_PINS", "BASE_IMAGE", "GPU",
              "TENSOR_PARALLEL", "MAX_MODEL_LEN", "SEED"):
        if getattr(t4b, k) != globals()[k]:
            diffs.append(f"{k}: T4b {getattr(t4b, k)!r}, here {globals()[k]!r}")
    theirs, mine = inspect.getsource(t4b._generate), inspect.getsource(_generate)
    for text in CALL_TEXT:
        if text not in theirs or text not in mine:
            diffs.append(f"the generation call differs from T4b's at: {text}")
    return diffs


def kind_of(item: dict) -> str:
    return item["source"]["kind"]


def item_overlap(item: dict) -> Optional[float]:
    """overlap-1 against the evidence step 26 sees ("Title: passage"), as T3b and T3d."""
    src = item["source"]
    return techqa.evidence_overlap(item["question"], [f"{src['title']}: {src['passage']}"])


# ===========================================================================
# The decisions and the fixed items
# ===========================================================================

def read_spec(path: Path) -> Tuple[dict, List[dict]]:
    rows = read_jsonl(path)
    if not rows or rows[0].get("kind") != "header" or rows[0].get("format") != SPEC_FORMAT:
        raise Stop(f"{path.name}: the first line is not a {SPEC_FORMAT} header")
    if any(r.get("kind") != "decision" for r in rows[1:]):
        raise Stop(f"{path.name}: every line after the header must be a decision")
    return rows[0], rows[1:]


def adjudicated(flag_rows: Sequence[dict], dis_rows: Sequence[dict]) -> "OrderedDict[str, list]":
    """qid -> the flags and codes T4c must answer, as [check, code, detail]."""
    out: "OrderedDict[str, list]" = OrderedDict()
    for f in flag_rows:
        out.setdefault(f["qid"], []).extend(["T4a", x["code"], x["detail"]] for x in f["flags"])
    for d in dis_rows:
        out.setdefault(d["qid"], []).extend(["T4b", c, ""] for c in d["codes"])
    return out


def lock_coverage(decisions: Sequence[dict], want: Dict[str, list],
                  batch: Dict[str, dict]) -> List[str]:
    """L2."""
    fails = []
    got = [d.get("qid") for d in decisions]
    for q, n in Counter(got).items():
        if n > 1:
            fails.append(f"{q}: {n} decisions")
    for q in want:
        if q not in got:
            fails.append(f"{q}: flagged, but no decision")
    for q in got:
        if q not in want:
            fails.append(f"{q}: a decision, but nothing to adjudicate")
    for d in decisions:
        q = d.get("qid")
        if q not in want:
            continue
        if d.get("sources") != want[q]:
            fails.append(f"{q}: the decision quotes other flags or codes than T4a and T4b gave")
        if d.get("domain") != batch[q]["domain"]:
            fails.append(f"{q}: domain {d.get('domain')!r}")
        outcome = d.get("outcome")
        if outcome not in OUTCOMES:
            fails.append(f"{q}: outcome {outcome!r}")
            continue
        if not isinstance(d.get("reason"), str) or len(d["reason"].split()) < 8:
            fails.append(f"{q}: no written reason")
        if d.get("t5_forced") is not (outcome == "keep"):
            fails.append(f"{q}: t5_forced must be {outcome == 'keep'} for a {outcome}")
        fix = d.get("fix")
        if outcome != "fix":
            if fix is not None:
                fails.append(f"{q}: a {outcome} carries a fix")
            continue
        if not isinstance(fix, dict) or not isinstance(fix.get("new_qid"), str):
            fails.append(f"{q}: a fix without a new qid")
            continue
        if fix.get("question") is None and fix.get("gold_answers") is None:
            fails.append(f"{q}: a fix that changes neither the question nor the aliases")
        if not isinstance(fix.get("expected_flags"), list) or not all(
                isinstance(x, list) and len(x) == 2 for x in fix["expected_flags"]):
            fails.append(f"{q}: expected_flags must be a list of [code, detail]")
    return fails


def next_free(rows: Sequence[dict], prefix: str) -> int:
    """The next free number of a domain's grounded series (1nnnn)."""
    nums = [int(r["qid"].split("_")[1]) for r in rows
            if r["qid"].startswith(prefix + "_") and 10000 < int(r["qid"].split("_")[1]) < 20000]
    return (max(nums) if nums else 10000) + 1


def build_fixed(decisions: Sequence[dict], batch: Dict[str, dict],
                registry_before: Sequence[dict]) -> Tuple[List[dict], List[str]]:
    """L3. The fixed items, in batch order, each a copy of its old item with the
    new qid and the new question or aliases."""
    fails, fixed, nxt = [], [], {}
    known = {r["qid"] for r in registry_before}
    for d in decisions:
        if d.get("outcome") != "fix" or not isinstance(d.get("fix"), dict):
            continue
        old, fix = batch[d["qid"]], d["fix"]
        if kind_of(old) != "grounded":
            fails.append(f"{d['qid']}: only grounded items are fixed by rewording here")
            continue
        prefix = techqa.PREFIX[old["domain"]]
        n = nxt.get(prefix) or next_free(registry_before, prefix)
        nxt[prefix] = n + 1
        want = f"{prefix}_{n:05d}"
        if fix["new_qid"] != want:
            fails.append(f"{d['qid']}: new qid {fix['new_qid']}, but the next free one is {want}")
        if fix["new_qid"] in known:
            fails.append(f"{fix['new_qid']}: already in the registry")
        new = copy.deepcopy(old)
        new["qid"] = fix["new_qid"]
        if fix.get("question") is not None:
            new["question"] = fix["question"]
        if fix.get("gold_answers") is not None:
            new["gold_answers"] = list(fix["gold_answers"])
        if new["question"] == old["question"] and new["gold_answers"] == old["gold_answers"]:
            fails.append(f"{d['qid']}: the fix changes nothing")
        params = OrderedDict(old["generator"]["params"])
        params["batch"] = FIX_BATCH
        params["fixed_from"] = old["qid"]
        params["fixed_on"] = DATE
        new["generator"] = OrderedDict(old["generator"])
        new["generator"]["params"] = params
        ov = item_overlap(new)
        new["checks"] = OrderedDict([("t4c_rules", "pass"), ("overlap_1", ov)])
        new["verified_by_human"] = None
        if ov is None:
            fails.append(f"{new['qid']}: the question has no content word")
        for code, msg in techqa.check_item(new, run_code=True):
            fails.append(f"{new['qid']}: {code} - {msg}")
        if new["source"] != old["source"] or new["domain"] != old["domain"] \
                or new["generator"]["params"].get("type") != old["generator"]["params"].get("type"):
            fails.append(f"{new['qid']}: passage, domain or type changed")
        fixed.append(new)
    return fixed, fails


def after_t4c(batch: Sequence[dict], decisions: Sequence[dict],
              fixed: Sequence[dict]) -> List[dict]:
    """The batch after T4c, in batch order: each fixed item in its old item's place,
    dropped items gone. (T4d writes the new split; this list is for L4.)"""
    by_old = {f["generator"]["params"]["fixed_from"]: f for f in fixed}
    gone = {d["qid"] for d in decisions if d.get("outcome") in ("fix", "drop")}
    out = []
    for it in batch:
        if it["qid"] in by_old:
            out.append(by_old[it["qid"]])
        elif it["qid"] not in gone:
            out.append(it)
    return out


def lock_checks(items: Sequence[dict], decisions: Sequence[dict],
                run_flags: Callable[[Sequence[dict]], Dict[str, list]]) -> List[str]:
    """L4. Every flag T4a's checks raise on the batch after T4c must be one that
    T4c has adjudicated; any other flag, or a missing expected one, fails."""
    allowed: Dict[str, list] = {}
    for d in decisions:
        if d.get("outcome") == "keep":
            allowed[d["qid"]] = sorted([c, x] for chk, c, x in d["sources"] if chk == "T4a")
        elif d.get("outcome") == "fix":
            allowed[d["fix"]["new_qid"]] = sorted([c, x] for c, x in d["fix"]["expected_flags"])
    got = run_flags(items)
    fails = []
    for it in items:
        q = it["qid"]
        have = sorted([c, x] for c, x in got.get(q, []))
        if have != allowed.get(q, []):
            fails.append(f"{q}: flags {[c for c, _ in have]}, adjudicated "
                         f"{[c for c, _ in allowed.get(q, [])]}")
    return fails


def t4a_flagger(t4a, paths: Paths, ext=None) -> Callable[[Sequence[dict]], Dict[str, list]]:
    """T4a's own checks K1-K6 (run_checks), with K3 against T3a's pinned files."""
    if ext is None:
        t4a_paths = t4a.Paths(techqa_dir=paths.techqa_dir, out_dir=paths.out_dir)
        ext = t4a.ExternalIndex(t4a.external_questions(
            t4a_paths, {"triviaqa": t4a.TQA_NOCONTEXT, "hotpotqa": t4a.HQA_DISTRACTOR}))

    def run(items: Sequence[dict]) -> Dict[str, list]:
        res = t4a.run_checks(list(items), ext, ["-"])
        return {r["qid"]: [[f["code"], f["detail"]] for f in r["flags"]] for r in res.log}
    return run


# ===========================================================================
# The registry
# ===========================================================================

def strip_t4c(rows: Sequence[dict]) -> List[dict]:
    """The registry as it was before T4c: without T4c's rows and marks."""
    return [{k: v for k, v in r.items() if k not in RETIRE_KEYS}
            for r in rows if r.get("batch") != FIX_BATCH]


def registry_after(before: Sequence[dict], decisions: Sequence[dict],
                   fixed: Sequence[dict]) -> List[dict]:
    rows = {r["qid"]: dict(r) for r in before}
    for d in decisions:
        if d.get("outcome") in ("fix", "drop") and d["qid"] in rows:
            rows[d["qid"]].update([
                ("retired_on", DATE), ("retired_by", "T4c"), ("retired_as", d["outcome"]),
                ("replaced_by", d["fix"]["new_qid"] if d["outcome"] == "fix" else None)])
    for it in fixed:
        rows[it["qid"]] = {"format": REGISTRY_FORMAT, "qid": it["qid"], "kind": kind_of(it),
                           "batch": FIX_BATCH, "question_sha256": _sha(it["question"]),
                           "gold_sha256": _sha(it["gold_answers"]), "first_built": DATE,
                           "replaces": it["generator"]["params"]["fixed_from"]}
    return [rows[q] for q in sorted(rows)]


def lock_registry(before: Sequence[dict], after: Sequence[dict], decisions: Sequence[dict],
                  fixed: Sequence[dict]) -> List[str]:
    """L5."""
    fails = []
    b = {r["qid"]: r for r in before}
    a = {r["qid"]: r for r in after}
    retired = {d["qid"] for d in decisions if d.get("outcome") in ("fix", "drop")}
    for q, r in b.items():
        if q not in a:
            fails.append(f"{q}: lost from the registry")
            continue
        rest = {k: v for k, v in a[q].items() if k not in RETIRE_KEYS}
        if rest != r:
            fails.append(f"{q}: registry row changed")
        if (q in retired) != all(k in a[q] for k in RETIRE_KEYS):
            fails.append(f"{q}: retirement mark {'missing' if q in retired else 'unexpected'}")
    new = sorted(set(a) - set(b))
    if new != sorted(it["qid"] for it in fixed):
        fails.append(f"new registry rows {new}, fixed items {sorted(it['qid'] for it in fixed)}")
    return fails


# ===========================================================================
# --build
# ===========================================================================

@dataclass
class Build:
    header: dict
    decisions: List[dict]
    fixed: List[dict]
    after: List[dict]
    registry_bytes: bytes
    fixed_bytes: bytes
    decisions_bytes: bytes
    fails: Dict[str, List[str]]
    registry_state: str = ""
    ran: Tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5", "L6")


def assemble(paths: Paths, pins: Pins, run_flags: Optional[Callable] = None) -> Build:
    """Everything --build checks and would write, as a pure function of the files
    (and of T4a's checks, passed in as run_flags)."""
    fails = OrderedDict((k, []) for k in ("L1", "L2", "L3", "L4", "L5", "L6"))
    for path, pin, name in ((paths.batch, pins.batch, "the batch"),
                            (paths.checks("t4a_flags.jsonl"), pins.flags, "T4a's flags"),
                            (paths.spec, pins.spec, "the spec")):
        got = file_sha(path)
        if got is None:
            raise Stop(f"{path} is missing ({name}).")
        if got != pin:
            fails["L1"].append(f"{path.name}: sha256 {got[:16]}..., expected {pin[:16]}...")
    manifest = paths.checks("t4b.sha256")
    if not manifest.exists():
        raise Stop(f"{manifest} is missing (T4b's manifest).")
    listed = {ln.split()[1].split("/")[-1]: ln.split()[0]
              for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()}
    for name, pin in pins.t4b:
        if listed.get(name) != pin:
            fails["L1"].append(f"t4b.sha256: {name} is listed as {str(listed.get(name))[:16]}...")
    dis_path = paths.checks("t4b_disagreements.jsonl")
    if file_sha(dis_path) != dict(pins.t4b)["t4b_disagreements.jsonl"]:
        fails["L1"].append(f"{dis_path.name}: not the file T4b's manifest lists")

    batch_rows = techqa.read_jsonl(paths.batch)
    batch = OrderedDict((it["qid"], it) for it in batch_rows)
    header, decisions = read_spec(paths.spec)
    want = adjudicated(read_jsonl(paths.checks("t4a_flags.jsonl")),
                       read_jsonl(dis_path) if dis_path.exists() else [])
    fails["L2"] += lock_coverage(decisions, want, batch)

    current = read_jsonl(paths.registry)
    before = strip_t4c(current)
    if sha256_bytes(canon_bytes(before)) != pins.registry_before:
        fails["L1"].append("qid_registry.jsonl: without T4c's own changes it is not the "
                           "registry T3c left (sha256 differs)")
    if fails["L1"] or fails["L2"]:
        return Build(header, decisions, [], [], b"", b"", b"", fails, ran=("L1", "L2"))

    fixed, f3 = build_fixed(decisions, batch, before)
    fails["L3"] += f3
    after = registry_after(before, decisions, fixed)
    fails["L5"] += lock_registry(before, after, decisions, fixed)
    reg_b = canon_bytes(after)
    cur_b = canon_bytes(current)
    state = ("already applied" if cur_b == reg_b else
             "to apply" if cur_b == canon_bytes(before) else "")
    if not state:
        fails["L5"].append("qid_registry.jsonl holds part of T4c's changes, or other ones")
    ran = ("L1", "L2", "L3", "L5", "L6")
    if run_flags is not None and not fails["L3"]:
        fails["L4"] += lock_checks(after_t4c(batch_rows, decisions, fixed), decisions, run_flags)
        ran += ("L4",)

    fixed_b = "".join(techqa.dumps(it) + "\n" for it in fixed).encode("utf-8")
    dec = [OrderedDict(header, built=OrderedDict([
        ("spec_sha256", file_sha(paths.spec)), ("fixed_sha256", sha256_bytes(fixed_b)),
        ("registry_after_sha256", sha256_bytes(reg_b)),
        ("t5_forced", [d["qid"] for d in decisions if d.get("t5_forced")])]))]
    by_new = {it["qid"]: it for it in fixed}
    for d in decisions:
        row = OrderedDict(d)
        if d.get("outcome") == "fix":
            new = by_new.get(d["fix"]["new_qid"])
            old = batch[d["qid"]]
            if new is not None:
                row["applied"] = OrderedDict([
                    ("question_changed", new["question"] != old["question"]),
                    ("aliases_changed", new["gold_answers"] != old["gold_answers"]),
                    ("overlap_old", old["checks"].get("overlap_1")),
                    ("overlap_new", new["checks"]["overlap_1"])])
        dec.append(row)
    dec_b = canon_bytes(dec)

    again, _ = build_fixed(decisions, batch, before)                # L6
    if "".join(techqa.dumps(it) + "\n" for it in again).encode("utf-8") != fixed_b \
            or canon_bytes(registry_after(before, decisions, again)) != reg_b:
        fails["L6"].append("two builds differ")
    if pins.fixed and sha256_bytes(fixed_b) != pins.fixed:
        fails["L6"].append(f"t4c_fixed.jsonl would be {sha256_bytes(fixed_b)[:16]}..., but "
                           f"Claude's sandbox built {pins.fixed[:16]}...")
    return Build(header, decisions, fixed, after, reg_b, fixed_b, dec_b, fails, state, ran)


def report_build(b: Build, batch_rows: Sequence[dict], paths: Paths) -> int:
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T4c: adjudication of the T4a flags and T4b disagreements")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    say(f"  decisions : {len(b.decisions)} (spec sha256 {str(file_sha(paths.spec))[:16]}..., "
        f"dated {b.header.get('date')})")
    outcomes = Counter(d.get("outcome") for d in b.decisions)
    say("  outcomes  : " + ", ".join(f"{o} {outcomes[o]}" for o in OUTCOMES))
    say("")
    say("  BY CHECK (an item may carry more than one flag)")
    by_code: Dict[str, Counter] = {}
    for d in b.decisions:
        for chk, code, _ in d.get("sources", []):
            by_code.setdefault(f"{chk} {code}", Counter())[d.get("outcome")] += 1
    for code in sorted(by_code):
        c = by_code[code]
        say(f"    {code:<26} {sum(c.values()):3d}   " +
            ", ".join(f"{o} {c[o]}" for o in OUTCOMES if c[o]))
    say("")
    say("  DECISIONS")
    for d in b.decisions:
        tail = f"-> {d['fix']['new_qid']}" if d.get("outcome") == "fix" else \
            ("(forced into T5)" if d.get("outcome") == "keep" else "")
        codes = "+".join(code for _, code, _ in d.get("sources", []))
        say(f"    {d.get('qid', '?'):<12} {d.get('outcome', '?'):<5} {tail:<18} {codes}")
    if b.fixed:
        say("")
        say("  THE BATCH AFTER T4c (for T4d; dropped and replaced items removed)")
        after = after_t4c(batch_rows, b.decisions, b.fixed)
        say("    domain        items  grounded  median overlap-1 (D11 band [0.500, 0.778])")
        for dom in techqa.DOMAINS:
            its = [it for it in after if it["domain"] == dom]
            ovs = [item_overlap(it) for it in its if kind_of(it) == "grounded"]
            med = f"{statistics.median(ovs):.3f}" if ovs else "-"
            say(f"    {dom:<12} {len(its):6d}  {len(ovs):8d}  {med:>8}")
        say(f"    {'all':<12} {len(after):6d}")
    say("")
    say("=" * 78)
    say("  LOCKS")
    names = ("inputs", "coverage", "items", "checks", "registry", "reproduce")
    for (k, msgs), name in zip(b.fails.items(), names):
        state = "FAIL" if msgs else "PASS" if k in b.ran else "not run"
        say(f"    {k} {name:<11} {state}")
        for m in msgs[:15]:
            say(f"         {m}")
    failed = any(b.fails.values()) or len(b.ran) < len(b.fails)        # every LOCK must run
    say("")
    if failed:
        say("  STATUS: FAIL - nothing was written. Send this report to Claude.")
    else:
        say(f"  STATUS: PASS - {outcomes['keep']} kept (forced into T5), {outcomes['fix']} fixed "
            f"under new qids, {outcomes['drop']} dropped. Registry: {b.registry_state}.")
        say(f"    fixed     : {paths.fixed}  (sha256 {sha256_bytes(b.fixed_bytes)[:16]}...)")
        say(f"    decisions : {paths.decisions}")
        say(f"    registry  : {paths.registry}  (sha256 {sha256_bytes(b.registry_bytes)[:16]}...)")
        say("    next      : modal run --detach scripts\\stepT4c_adjudicate.py")
    say("  (A6: this report prints no question, gold answer or reason.)")
    say("=" * 78)
    save_report(paths.build_report)
    return 1 if failed else 0


def run_build(paths: Optional[Paths] = None, pins: Pins = Pins(),
              run_flags: Optional[Callable] = None) -> int:
    paths = paths or Paths()
    try:
        if run_flags is None:
            t4a = load_step("stepT4a_auto_checks", pins, paths.scripts_dir)
            print("  T4a's checks K1-K6 on the batch after T4c (K3 reads T3a's two Parquet "
                  "files) ...")
            run_flags = t4a_flagger(t4a, paths)
        b = assemble(paths, pins, run_flags)
    except Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2
    code = report_build(b, techqa.read_jsonl(paths.batch), paths)
    if code == 0:
        write_atomic(paths.fixed, b.fixed_bytes)
        write_atomic(paths.fixed_manifest, f"{sha256_bytes(b.fixed_bytes)}  "
                     f"data/techqa/drafts/{paths.fixed.name}\n".encode("utf-8"))
        write_atomic(paths.decisions, b.decisions_bytes)
        if b.registry_state == "to apply":
            write_atomic(paths.registry, b.registry_bytes)
    return code


# ===========================================================================
# The verifier run on the fixed items (T4b's rules)
# ===========================================================================

def load_fixed(paths: Paths, pins: Pins = Pins()) -> Tuple[List[dict], List[str]]:
    """The fixed items --build wrote, checked against its manifest and decisions."""
    if not paths.fixed.exists() or not paths.decisions.exists():
        raise Stop(f"{paths.fixed.name} or {paths.decisions.name} is missing; run --build first.")
    data = paths.fixed.read_bytes()
    digest, fails = sha256_bytes(data), []
    head = read_jsonl(paths.decisions)[0]
    if head.get("built", {}).get("fixed_sha256") != digest:
        fails.append(f"{paths.fixed.name} is not the file --build recorded")
    listed = paths.fixed_manifest.read_text(encoding="utf-8").split()[0] \
        if paths.fixed_manifest.exists() else None
    if listed != digest:
        fails.append(f"{paths.fixed.name} does not match {paths.fixed_manifest.name}")
    if pins.fixed and digest != pins.fixed:
        fails.append(f"{paths.fixed.name}: sha256 {digest[:16]}..., "
                     f"Claude built {pins.fixed[:16]}...")
    return techqa.read_jsonl(paths.fixed), fails


def report_verify(res, header: dict, paths: Paths, n_items: int) -> int:
    meta = header.get("meta", {})
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T4c: T4b's verifier on the fixed items")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    say(f"  model     : {meta.get('model')} @ {str(meta.get('snapshot'))[:12]}  (vLLM "
        f"{meta.get('vllm')}, torch {meta.get('torch')}, transformers {meta.get('transformers')})")
    say(f"  GPUs      : {meta.get('gpu_count')} x {meta.get('gpu_name')}, tensor parallel "
        f"{meta.get('tensor_parallel')};  seconds: {json.dumps(meta.get('seconds'))}")
    say(f"  requests  : {meta.get('n_requests')}  "
        f"(sha256 {str(meta.get('requests_sha256'))[:16]}...)")
    say("")
    say("  OUTCOMES (grounded: answer mode and judge mode; rules V2-V4 of T4b)")
    for r in res.rows:
        verdict = "agree   " if r["agree"] else "DISAGREE"
        say(f"    {r['qid']:<12} {verdict}  {', '.join(r['codes'])}")
    say("")
    say(f"  DISAGREEMENTS (back to T4c): {len(res.disagreements)}")
    say("")
    say("=" * 78)
    say("  LOCKS (T4b's analyse)")
    for k, name in zip(res.fails, ("inputs", "model", "coverage", "outcomes")):
        say(f"    {k} {name:<11} {'PASS' if not res.fails[k] else 'FAIL'}")
        for m in res.fails[k][:10]:
            say(f"         {m}")
    failed = any(res.fails.values())
    say("")
    if failed:
        say("  STATUS: FAIL - the raw outputs are kept; nothing else was written. Send this "
            "report to Claude.")
    else:
        n_ok = n_items - len(res.disagreements)
        say(f"  STATUS: PASS - {n_ok} of {n_items} fixed items agree with the verifier; "
            f"{len(res.disagreements)} go back to T4c.")
        say(f"    verify : {paths.verify}")
    say("  (A6: this report prints no gold answer and no verifier answer.)")
    say("=" * 78)
    save_report(paths.verify_report)
    return 1 if failed else 0


def finish_verify(paths: Paths, t4b, pins: Pins = Pins()) -> int:
    fixed, input_fails = load_fixed(paths, pins)
    lines = techqa.read_jsonl(paths.raw)
    header, raw = lines[0], lines[1:]
    reqs = t4b.build_requests(t4b.select_items(fixed))
    res = t4b.analyse(fixed, reqs, header, raw, input_fails + same_verifier(t4b))
    code = report_verify(res, header, paths, len(fixed))
    if code == 0:
        vb, db = t4b.jsonl_bytes(res.rows), t4b.jsonl_bytes(res.disagreements)
        write_atomic(paths.verify, vb)
        write_atomic(paths.disagreements, db)
        write_atomic(paths.verify_manifest, "".join(
            f"{sha256_bytes(b)}  data/techqa/checks/{p.name}\n"
            for p, b in ((paths.raw, paths.raw.read_bytes()), (paths.verify, vb),
                         (paths.disagreements, db))).encode("utf-8"))
    return code


def run_remote(gpu: str = "", paths: Optional[Paths] = None, pins: Pins = Pins()) -> int:
    """`modal run`: build the requests here with T4b's code, generate on Modal,
    save the raw outputs at once, then analyse with T4b's rules."""
    paths = paths or Paths()
    try:
        t4b = load_step("stepT4b_openbook_verify", pins, paths.scripts_dir)
        diffs = same_verifier(t4b)
        if diffs:
            raise Stop("this verifier is not T4b's: " + "; ".join(diffs))
        fixed, fails = load_fixed(paths, pins)
        if fails:
            raise Stop(fails[0])
    except Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2
    reqs = t4b.build_requests(t4b.select_items(fixed))
    digest = t4b.requests_digest(reqs)
    print(f"  {len(fixed)} fixed items -> {len(reqs)} requests (sha256 {digest[:16]}...)")
    print(f"  model {MODEL} @ {REVISION[:12]}, vLLM {VLLM_VERSION}, GPU {gpu or GPU}")
    print("  If this terminal loses its connection, the run goes on (--detach). Fetch it with:")
    print(f"    modal volume get techqa-t4b-out t4c_raw_{digest[:16]}.jsonl {paths.raw}")
    print("    python scripts\\stepT4c_adjudicate.py --analyse")
    fn = generate.with_options(gpu=gpu) if gpu else generate
    out = fn.remote([{k: r[k] for k in ("id", "prompt", "max_tokens")} for r in reqs], digest,
                    t4b.prompt_texts_sha256(), 0)
    write_atomic(paths.raw, t4b.raw_bytes(out["meta"], out["rows"]))     # = the Volume's copy
    print(f"  raw outputs saved: {paths.raw}")
    return finish_verify(paths, t4b, pins)


def run_analyse(paths: Optional[Paths] = None, pins: Pins = Pins()) -> int:
    paths = paths or Paths()
    if not paths.raw.exists():
        print(f"  {paths.raw} is missing; run the verifier first (modal run ...).")
        return 2
    try:
        t4b = load_step("stepT4b_openbook_verify", pins, paths.scripts_dir)
        return finish_verify(paths, t4b, pins)
    except Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2


# ===========================================================================
# --test: regression tests (no GPU, no download)
# ===========================================================================

def _grounded(qid: str, domain: str, question: str, golds: List[str], title: str,
              passage: str, rank: int) -> dict:
    return OrderedDict([
        ("qid", qid), ("domain", domain), ("subdomain", "test"), ("question", question),
        ("gold_answers", golds), ("answer_type", "term"), ("numeric_value", None),
        ("unit", None), ("tolerance", None),
        ("source", OrderedDict([("kind", "grounded"), ("title", title),
                                ("url", "https://en.wikipedia.org/wiki/X"),
                                ("license", "CC BY-SA 4.0"), ("passage", passage),
                                ("revision", 1), ("accessed", "2026-10-01")])),
        ("generator", OrderedDict([("method", "chat-draft-from-passage"), ("template_id", None),
                                   ("seed", None), ("params", OrderedDict([
                                       ("batch", "t3-batch1"), ("rank", rank), ("type", "fact"),
                                       ("passage_ids", ["s0.1"]), ("passed_over", [])]))])),
        ("checks", OrderedDict([("t3b_rules", "pass"), ("overlap_1", None)])),
        ("verified_by_human", None)])


def _mini() -> List[dict]:
    """Five grounded items: one kept, one fixed by rewording, one fixed by an
    alias, one dropped, one never flagged."""
    items = [
        _grounded("phy_10001", "physics", "Which instrument at rest in a rotating frame "
                  "will generally detect a nonzero acceleration?", ["accelerometer"],
                  "Frame", "An accelerometer at rest in a rotating frame will detect a "
                  "non-zero acceleration.", 0),
        _grounded("phy_10002", "physics", "Which gas, still released from tailings, can be "
                  "reduced by a clay cover?", ["radon"], "Radon",
                  "The release of radon may be reduced by covering tailings with clay.", 1),
        _grounded("phy_10003", "physics", "Which name appears engraved in Greek letters on "
                  "the medal?", ["Archimedes"], "Medal",
                  "In Greek letters the word Ἀρχιμηδους, or \"of Archimedes,\" is "
                  "inscribed.", 2),
        _grounded("phy_10004", "physics", "What is the general name for a cell made through "
                  "hematopoiesis?", ["blood cell", "hematocyte"], "Blood cell",
                  "A blood cell or hematocyte is a cell produced through hematopoiesis.", 3),
        _grounded("phy_10005", "physics", "Which particle carries the strong force between "
                  "quarks?", ["gluon"], "Gluon",
                  "A gluon is an elementary particle that carries the strong force.", 4)]
    for it in items:
        it["checks"]["overlap_1"] = item_overlap(it)
    return items


def _mini_spec() -> Tuple[dict, List[dict]]:
    header = OrderedDict([("kind", "header"), ("format", SPEC_FORMAT), ("date", DATE)])
    dec = [
        OrderedDict([("kind", "decision"), ("qid", "phy_10001"), ("domain", "physics"),
                     ("sources", [["T4a", "leak.stem", "question word 'acceleration'"]]),
                     ("outcome", "fix"), ("reason", "The root and the word instrument form "
                                                     "the answer by the -meter pattern."),
                     ("t5_forced", False),
                     ("fix", OrderedDict([("new_qid", "phy_10006"), ("question",
                         "Which instrument at rest in a rotating frame will generally detect "
                         "a nonzero rate of change of velocity?"), ("gold_answers", None),
                         ("expected_flags", [])]))]),
        OrderedDict([("kind", "decision"), ("qid", "phy_10002"), ("domain", "physics"),
                     ("sources", [["T4a", "stable.time_word", "still"]]), ("outcome", "keep"),
                     ("reason", "Still is concessive here, and the answer cannot change "
                                "over time."), ("t5_forced", True), ("fix", None)]),
        OrderedDict([("kind", "decision"), ("qid", "phy_10003"), ("domain", "physics"),
                     ("sources", [["T4b", "answer.mismatch", ""]]), ("outcome", "fix"),
                     ("reason", "The verifier quoted the Greek inscription, a right answer the "
                                "aliases missed."), ("t5_forced", False),
                     ("fix", OrderedDict([("new_qid", "phy_10007"), ("question", None),
                                          ("gold_answers", ["Archimedes", "Ἀρχιμηδους"]),
                                          ("expected_flags", [])]))]),
        OrderedDict([("kind", "decision"), ("qid", "phy_10004"), ("domain", "physics"),
                     ("sources", [["T4a", "leak.stem", "question word 'hematopoiesis'"]]),
                     ("outcome", "drop"), ("reason", "Both properties in the passage name the "
                                                     "answer, so no rewording cures it."),
                     ("t5_forced", False), ("fix", None)])]
    return header, dec


def _mini_flags(items: Sequence[dict]) -> Dict[str, list]:
    """A stand-in for T4a's checks: the stem, time-word and Greek facts of the mini set."""
    out: Dict[str, list] = {}
    for it in items:
        q = it["question"]
        f = []
        if "acceleration" in q and "accelerometer" in it["gold_answers"]:
            f.append(["leak.stem", "question word 'acceleration'"])
        if " still " in f" {q} ":
            f.append(["stable.time_word", "still"])
        if "hematopoiesis" in q:
            f.append(["leak.stem", "question word 'hematopoiesis'"])
        out[it["qid"]] = f
    return out


class _Tree:
    """A temporary repo tree with the mini batch, flags, T4b files, spec, registry."""

    def __init__(self, items=None, spec=None, mutate=None):
        self.dir = Path(tempfile.mkdtemp())
        self.paths = Paths(techqa_dir=self.dir / "techqa", out_dir=self.dir / "out",
                           scripts_dir=self.dir / "scripts")
        items = items or _mini()
        header, dec = spec or _mini_spec()
        if mutate:
            mutate(items, dec)
        p = self.paths
        batch_sha = techqa.write_jsonl(p.batch, items)
        flags = [OrderedDict([("qid", it["qid"]), ("domain", it["domain"]), ("kind", "grounded"),
                              ("flags", [OrderedDict([("code", c), ("detail", x)])
                                         for c, x in _mini_flags([it])[it["qid"]]])])
                 for it in _mini() if _mini_flags([it])[it["qid"]]]
        write_atomic(p.checks("t4a_flags.jsonl"), canon_bytes(flags))
        dis = canon_bytes([OrderedDict([("qid", "phy_10003"), ("domain", "physics"),
                                        ("kind", "grounded"), ("codes", ["answer.mismatch"])])])
        write_atomic(p.checks("t4b_disagreements.jsonl"), dis)
        t4b_files = (("t4b_raw.jsonl", "a" * 64), ("t4b_verify.jsonl", "b" * 64),
                     ("t4b_disagreements.jsonl", sha256_bytes(dis)))
        write_atomic(p.checks("t4b.sha256"), "".join(
            f"{s}  data/techqa/checks/{n}\n" for n, s in t4b_files).encode("utf-8"))
        write_atomic(p.spec, canon_bytes([header] + dec))
        reg = [{"format": REGISTRY_FORMAT, "qid": it["qid"], "kind": "grounded",
                "batch": "t3-batch1", "question_sha256": _sha(it["question"]),
                "gold_sha256": _sha(it["gold_answers"]), "first_built": "2026-10-05"}
               for it in sorted(_mini(), key=lambda i: i["qid"])]
        write_atomic(p.registry, canon_bytes(reg))
        self.pins = Pins(batch=batch_sha, flags=file_sha(p.checks("t4a_flags.jsonl")),
                         t4b=t4b_files, spec=file_sha(p.spec),
                         registry_before=file_sha(p.registry), fixed="")

    def build(self, run_flags=_mini_flags) -> int:
        _echo[0] = False
        try:
            return run_build(self.paths, self.pins, run_flags)
        finally:
            _echo[0] = True

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


class TestDecisions(unittest.TestCase):

    def test_coverage(self):
        items = {it["qid"]: it for it in _mini()}
        _, dec = _mini_spec()
        want = adjudicated(
            [{"qid": "phy_10001", "flags": [{"code": "leak.stem",
                                             "detail": "question word 'acceleration'"}]},
             {"qid": "phy_10002", "flags": [{"code": "stable.time_word", "detail": "still"}]},
             {"qid": "phy_10004", "flags": [{"code": "leak.stem",
                                             "detail": "question word 'hematopoiesis'"}]}],
            [{"qid": "phy_10003", "codes": ["answer.mismatch"]}])
        self.assertEqual(lock_coverage(dec, want, items), [])
        bad = copy.deepcopy(dec)
        bad[1]["t5_forced"] = False                                   # a keep not in T5
        bad[3]["outcome"] = "maybe"
        bad[0]["sources"] = [["T4a", "leak.stem", "question word 'other'"]]
        msgs = " | ".join(lock_coverage(bad + [dec[0]], want, items))
        for part in ("t5_forced", "outcome 'maybe'", "other flags", "2 decisions"):
            self.assertIn(part, msgs)
        self.assertIn("no decision", " ".join(lock_coverage(dec[:2], want, items)))

    def test_fixed_items(self):
        items = {it["qid"]: it for it in _mini()}
        _, dec = _mini_spec()
        reg = [{"qid": q} for q in items]
        fixed, fails = build_fixed(dec, items, reg)
        self.assertEqual(fails, [])
        self.assertEqual([f["qid"] for f in fixed], ["phy_10006", "phy_10007"])
        a, b = fixed
        self.assertEqual(a["gold_answers"], ["accelerometer"])            # question reworded
        self.assertNotEqual(a["question"], items["phy_10001"]["question"])
        self.assertEqual(b["question"], items["phy_10003"]["question"])   # aliases added
        self.assertEqual(b["generator"]["params"]["fixed_from"], "phy_10003")
        self.assertEqual(b["generator"]["params"]["batch"], FIX_BATCH)
        self.assertEqual(a["source"], items["phy_10001"]["source"])
        self.assertEqual(a["checks"]["overlap_1"], item_overlap(a))
        self.assertEqual(next_free([{"qid": "phy_10035"}, {"qid": "phy_20035"}], "phy"), 10036)
        leak = copy.deepcopy(dec)                                        # a fix that leaks
        leak[0]["fix"]["question"] = "Which accelerometer detects acceleration?"
        self.assertTrue(any("leak" in m for m in build_fixed(leak, items, reg)[1]))
        skip = copy.deepcopy(dec)                                        # a qid out of order
        skip[0]["fix"]["new_qid"] = "phy_10009"
        self.assertTrue(any("next free" in m for m in build_fixed(skip, items, reg)[1]))

    def test_registry(self):
        items = _mini()
        _, dec = _mini_spec()
        before = [{"format": REGISTRY_FORMAT, "qid": it["qid"], "kind": "grounded",
                   "batch": "t3-batch1"} for it in items]
        fixed, _ = build_fixed(dec, {it["qid"]: it for it in items}, before)
        after = registry_after(before, dec, fixed)
        self.assertEqual(lock_registry(before, after, dec, fixed), [])
        by = {r["qid"]: r for r in after}
        self.assertEqual(by["phy_10001"]["replaced_by"], "phy_10006")
        self.assertEqual(by["phy_10004"]["retired_as"], "drop")
        self.assertIsNone(by["phy_10004"]["replaced_by"])
        self.assertNotIn("retired_on", by["phy_10002"])                    # a keep
        self.assertEqual(by["phy_10007"]["replaces"], "phy_10003")
        self.assertEqual(strip_t4c(after), before)                         # reversible
        broken = copy.deepcopy(after)
        broken[0]["kind"] = "computed"
        self.assertTrue(lock_registry(before, broken, dec, fixed))

    def test_checks_lock(self):
        items = _mini()
        _, dec = _mini_spec()
        fixed, _ = build_fixed(dec, {it["qid"]: it for it in items}, [{"qid": i["qid"]}
                                                                         for i in items])
        post = after_t4c(items, dec, fixed)
        self.assertEqual([i["qid"] for i in post], ["phy_10006", "phy_10002", "phy_10007",
                                                    "phy_10005"])
        self.assertEqual(lock_checks(post, dec, _mini_flags), [])

        def extra(xs):
            out = _mini_flags(xs)
            out["phy_10005"] = [["unique.marker", "such as"]]
            return out
        self.assertTrue(any("phy_10005" in m for m in lock_checks(post, dec, extra)))


class TestBuild(unittest.TestCase):

    def test_end_to_end_and_rerun(self):
        t = _Tree()
        try:
            self.assertEqual(t.build(), 0)
            p = t.paths
            fixed = techqa.read_jsonl(p.fixed)
            self.assertEqual([f["qid"] for f in fixed], ["phy_10006", "phy_10007"])
            reg = {r["qid"]: r for r in read_jsonl(p.registry)}
            self.assertEqual(reg["phy_10001"]["retired_as"], "fix")
            self.assertEqual(reg["phy_10006"]["batch"], FIX_BATCH)
            head = read_jsonl(p.decisions)[0]
            self.assertEqual(head["built"]["t5_forced"], ["phy_10002"])
            rep = p.build_report.read_text(encoding="utf-8")
            self.assertIn("STATUS: PASS - 1 kept (forced into T5), 2 fixed under new qids, "
                          "1 dropped", rep)
            for word in ("accelerometer", "Archimedes", "radon", "concessive", "velocity"):
                self.assertNotIn(word, rep)                                      # A6
            reg_sha = file_sha(p.registry)
            self.assertEqual(t.build(), 0)                                       # a re-run
            self.assertEqual(file_sha(p.registry), reg_sha)
            self.assertIn("already applied", p.build_report.read_text(encoding="utf-8"))
        finally:
            t.close()

    def test_changed_inputs_fail_and_write_nothing(self):
        t = _Tree()
        try:
            p = t.paths
            p.spec.write_bytes(p.spec.read_bytes() + b"\n")                   # L1
            self.assertEqual(t.build(), 1)
            self.assertFalse(p.fixed.exists())
            self.assertIn("L1 inputs      FAIL", p.build_report.read_text(encoding="utf-8"))
        finally:
            t.close()

        def drop_one(items, dec):                                            # L2
            del dec[1]
        t = _Tree(mutate=drop_one)
        try:
            t.pins = Pins(**{**t.pins.__dict__, "spec": file_sha(t.paths.spec)})
            self.assertEqual(t.build(), 1)
            self.assertIn("phy_10002: flagged, but no decision",
                          t.paths.build_report.read_text(encoding="utf-8"))
            self.assertFalse(t.paths.fixed.exists())
        finally:
            t.close()

    def test_unexpected_flag_fails(self):
        t = _Tree()
        try:
            def more(xs):
                out = _mini_flags(xs)
                out["phy_10006"] = [["stable.time_word", "now"]]
                return out
            self.assertEqual(t.build(more), 1)
            self.assertIn("L4 checks      FAIL", t.paths.build_report.read_text(encoding="utf-8"))
        finally:
            t.close()


class TestVerifier(unittest.TestCase):

    def setUp(self):
        try:
            self.t4b = load_step("stepT4b_openbook_verify")
        except Stop as exc:
            self.skipTest(str(exc))

    def test_same_verifier_as_t4b(self):
        self.assertEqual(same_verifier(self.t4b), [])

    def test_analyse_with_t4b_rules(self):
        t = _Tree()
        try:
            self.assertEqual(t.build(), 0)
            p = t.paths
            fixed, fails = load_fixed(p, t.pins)
            self.assertEqual(fails, [])
            reqs = self.t4b.build_requests(self.t4b.select_items(fixed))
            self.assertEqual(len(reqs), 4)                                     # answer + judge
            texts = {"phy_10006:answer": "An accelerometer", "phy_10006:judge": "SUPPORTED\nok",
                     "phy_10007:answer": "Ἀρχιμηδους",
                     "phy_10007:judge": "SUPPORTED\nok"}
            meta = OrderedDict([
                ("model", MODEL), ("snapshot", REVISION), ("vllm", VLLM_VERSION),
                ("tensor_parallel", TENSOR_PARALLEL), ("gpu_count", 2), ("gpu_name", "A100"),
                ("requests_sha256", self.t4b.requests_digest(reqs)), ("n_requests", len(reqs)),
                ("limit", 0), ("prompt_texts_sha256", self.t4b.prompt_texts_sha256())])
            rows = [OrderedDict([("id", r["id"]), ("prompt_sha256", sha256_text(r["prompt"])),
                                 ("text", texts[r["id"]]), ("finish_reason", "stop"),
                                 ("n_tokens", 3)]) for r in reqs]
            write_atomic(p.raw, self.t4b.raw_bytes(meta, rows))
            _echo[0] = False
            try:
                code = finish_verify(p, self.t4b, t.pins)
            finally:
                _echo[0] = True
            self.assertEqual(code, 0)
            rep = p.verify_report.read_text(encoding="utf-8")
            self.assertIn("STATUS: PASS - 2 of 2 fixed items agree", rep)       # the Greek alias
            self.assertNotIn("Ἀρχιμηδους", rep)                                 # A6
            self.assertEqual(p.verify_manifest.read_text(encoding="utf-8").count("\n"), 3)
            p.fixed.write_bytes(p.fixed.read_bytes() + b"\n")                  # a changed file
            _echo[0] = False
            try:
                self.assertEqual(finish_verify(p, self.t4b, t.pins), 1)
            finally:
                _echo[0] = True
        finally:
            t.close()


class TestRealSpec(unittest.TestCase):
    """The delivered spec on the real batch: every LOCK but K3, which needs T3a's
    Parquet files (--build runs it)."""

    def test_real_build(self):
        real = Paths()
        need = [real.batch, real.spec, real.registry, real.checks("t4a_flags.jsonl"),
                real.checks("t4b.sha256"), real.checks("t4b_disagreements.jsonl")]
        if not all(x.exists() for x in need):
            self.skipTest("the T3d batch, the T4a/T4b files or the spec are not here")
        try:
            t4a = load_step("stepT4a_auto_checks")
        except Stop as exc:
            self.skipTest(str(exc))
        tmp = Path(tempfile.mkdtemp())
        try:
            paths = Paths(techqa_dir=tmp / "techqa", out_dir=tmp / "out")
            for src in need:
                dst = paths.techqa_dir / src.relative_to(real.techqa_dir)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dst)
            pins = Pins()
            current = strip_t4c(read_jsonl(paths.registry))                 # if already built
            write_atomic(paths.registry, canon_bytes(current))

            class NoExt:
                def best(self, text):
                    return None
            b = assemble(paths, pins, t4a_flagger(t4a, paths, NoExt()))
            self.assertEqual({k: v for k, v in b.fails.items() if v}, {})
            self.assertEqual(Counter(d["outcome"] for d in b.decisions),
                             Counter({"keep": 12, "fix": 5, "drop": 1}))
            self.assertEqual([f["qid"] for f in b.fixed],
                             ["phy_10036", "chem_10036", "bio_10071", "eng_10036", "math_10036"])
            self.assertEqual(len(after_t4c(techqa.read_jsonl(paths.batch), b.decisions, b.fixed)),
                             489)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestModalApp(unittest.TestCase):

    @unittest.skipIf(modal is None, "the modal package is not installed here")
    def test_app_definition(self):
        self.assertEqual(app.name, "techqa-t4c")
        self.assertIsInstance(generate, modal.Function)
        self.assertEqual(GPU, "A100-80GB:2")


def run_tests() -> int:
    suite = unittest.TestSuite()
    for case in (TestDecisions, TestBuild, TestVerifier, TestRealSpec, TestModalApp):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    n, f, e = result.testsRun, len(result.failures), len(result.errors)
    s = len(result.skipped)
    print(f"\n  {n} tests, {f} failures, {e} errors, {s} skipped")
    return 0 if result.wasSuccessful() else 1


def cli() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T4c - adjudication (D17)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests (no GPU)")
    mode.add_argument("--build", action="store_true", help="apply the decisions")
    mode.add_argument("--analyse", action="store_true",
                      help="analyse a saved raw file (after `modal volume get`)")
    args = ap.parse_args()
    if args.test:
        return run_tests()
    if args.build:
        return run_build()
    return run_analyse()


if __name__ == "__main__":
    sys.exit(cli())
