#!/usr/bin/env python3
"""
Phase T, step T4b - the independent verifier (Gemma 4 31B on Modal)
===================================================================

    python scripts\\stepT4b_openbook_verify.py --test        # regression tests, no GPU
    modal run --detach scripts\\stepT4b_openbook_verify.py   # the verifier run (GPU)
        (add --gpu H100:2 if no A100-80GB is free; add --limit 3 for a smoke run)
    python scripts\\stepT4b_openbook_verify.py --analyse     # re-read a saved raw file

The verifier is google/gemma-4-31B-it (D16), pinned to one Hugging Face commit and
run with vLLM on 2x A100-80GB. It only generates text. Everything else runs on the
laptop: the prompts are built from the split "t3_batch1", the verifier's programs
run in the project's sandbox, and agreement is decided by the rules below. The raw
outputs are saved before any analysis, so a parser can be re-run (--analyse)
without a second GPU run.

This file defines its own Modal app ("techqa-t4b") with its own image, so
modal_app.py, which the other chat owns, is not touched. Weights are cached in
the Modal Volume "techqa-hf-cache" (about 62 GB, downloaded once); the raw outputs
are also written to the Volume "techqa-t4b-out", so a run that loses its laptop
connection can be fetched with `modal volume get`.

THE RULES (written 2026-10-05 in claude/phase-t-techqa-plan.md, before any output)
=================================================================================
V1  Model and decoding (D16). google/gemma-4-31B-it at commit 842da379...
    (2026-07-20), vLLM 0.29.0, bf16, tensor parallel 2. Temperature 0, thinking
    off (the chat template's default), seed 0. The prompt texts below are fixed.
    Logged in the raw file: the sha256 of each prompt text, the sha256 of every
    prompt sent, every raw output, the model commit, the vLLM version and the GPU
    type.
V2  Grounded, answer mode. The verifier sees "Title: passage" (the evidence as
    step 26 sees it) and the question, never the gold, and answers with the
    shortest phrase from the passage or NOT IN PASSAGE (128 new tokens). It
    agrees when its answer has at most ten words and contains a testable form of
    a gold alias (techqa.matches_text), or is a gold alias after normalising.
    (The second clause was added on 2026-10-06, before any verifier output: a
    dry run with the golds themselves as answers showed that four items, whose
    canonical answers are acronyms with no M3 target, could never agree.)
V3  Grounded, judge mode. The verifier sees the passage, the question and the
    canonical gold, and gives SUPPORTED, NOT SUPPORTED or AMBIGUOUS plus one
    sentence of reason (128 new tokens). It agrees on SUPPORTED. A grounded item
    agrees only when V2 and V3 both agree.
V4  Computed. The verifier sees the question alone and writes one Python program
    (standard library only) that prints the final number (1,024 new tokens). The
    first ```python block runs in techqa_sandbox under both hash seeds, here on
    the laptop. It agrees when the first number on the last printed line, with
    commas removed and rounded half-up to the gold's decimals, equals the gold.
V5  Nothing changes here. A disagreement only sends the item to T4c, where every
    disagreement is adjudicated (D17); executed items are not re-checked (D18).

Parsing details, fixed with the rules: a thought block (<|channel>thought ...
<channel|>) is removed if one appears; the answer is the first non-empty line,
without quotes, a leading "Answer:" and a final full stop; the verdict is the
first of NOT SUPPORTED / SUPPORTED / AMBIGUOUS to appear, case-insensitively.

THE LOCKS
=========
  L1 inputs     the batch matches T3d's sha256; the raw file was made from exactly
                the requests built now (their sha256 matches, as a whole and
                prompt by prompt) and from the prompt texts below
  L2 model      the run used the pinned model commit, vLLM version and two GPUs
  L3 coverage   one raw output for every request, and no other
  L4 outcomes   every item has an outcome from the allowed codes; every program
                was examined
The verifier's disagreements are not failures: they are T4b's result.

Reports print qids, codes and counts, never a gold answer or a verifier answer
(rule A6), because T5 asks people to answer before they see the gold.

FILES
=====
    in   data\\techqa\\drafts\\t3_batch1.jsonl (T3d)
    out  data\\techqa\\checks\\t4b_raw.jsonl           header + one line per request
                                                     (the same bytes as the Volume's copy)
         data\\techqa\\checks\\t4b_verify.jsonl        one line per verified item
         data\\techqa\\checks\\t4b_disagreements.jsonl the items T4c adjudicates
         data\\techqa\\checks\\t4b.sha256              manifest of the three
         outputs\\stepT4b_verify.txt
    (a run with --limit writes t4b_smoke_* files and outputs\\stepT4b_smoke.txt)

Nothing here reads a target model's output, a detector score or a label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:                    # on the laptop; the Modal container carries only this file
    from src import config                                             # noqa: E402
    from src import gold_match as gm                                   # noqa: E402
    from src import techqa                                             # noqa: E402
    from src import techqa_sandbox as sb                               # noqa: E402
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
# Constants (V1)
# ===========================================================================

SPLIT = "t3_batch1"
BATCH_SHA256 = "d9217f8398811770714b94a38a088314b46139122a16856d9d0bf118b5837d64"  # T3d

MODEL = "google/gemma-4-31B-it"
REVISION = "842da3794eaa0b77d5f08bae87a17459d91ff475"    # main, 2026-07-20; read twice
VLLM_VERSION = "0.29.0"                                   # 2026-09-09; Gemma 4 since 0.19
PIP_PINS = (f"vllm=={VLLM_VERSION}", "transformers==5.16.1", "huggingface_hub==1.30.0")
BASE_IMAGE = "nvidia/cuda:12.9.0-devel-ubuntu22.04"       # as Modal's own vLLM example
GPU = "A100-80GB:2"                                       # D16; --gpu H100:2 if needed
TENSOR_PARALLEL = 2
MAX_MODEL_LEN = 8192
SEED = 0
MAX_TOKENS = {"answer": 128, "judge": 128, "program": 1024}
MAX_ANSWER_WORDS = 10                                     # V2

ANSWER_PROMPT = (
    "Answer the question using only the passage below.\n"
    "Reply with the shortest phrase from the passage that answers the question, and "
    "nothing else.\n"
    "If the passage does not contain the answer, reply exactly: NOT IN PASSAGE\n"
    "\n"
    "Passage:\n"
    "{evidence}\n"
    "\n"
    "Question: {question}")
JUDGE_PROMPT = (
    "Read the passage, the question and the proposed answer.\n"
    "On the first line, write exactly one verdict:\n"
    "SUPPORTED - the passage states that the proposed answer is the answer to the "
    "question, and it supports no other answer;\n"
    "NOT SUPPORTED - the passage does not state that the proposed answer is the answer "
    "to the question;\n"
    "AMBIGUOUS - the passage supports more than one different answer to the question.\n"
    "On the second line, give one sentence of reason.\n"
    "\n"
    "Passage:\n"
    "{evidence}\n"
    "\n"
    "Question: {question}\n"
    "\n"
    "Proposed answer: {answer}")
PROGRAM_PROMPT = (
    "Write one Python program that computes the answer to the question below.\n"
    "Use only the values and constants given in the question, and only the Python "
    "standard library (math, fractions, decimal).\n"
    "The program must print only the final number, rounded exactly as the question "
    "asks, with no units or other text.\n"
    "Reply with the program in a single ```python code block and nothing else.\n"
    "\n"
    "Question: {question}")
PROMPTS = OrderedDict([("answer", ANSWER_PROMPT), ("judge", JUDGE_PROMPT),
                       ("program", PROGRAM_PROMPT)])

CODES = {
    "answer": ("answer.agree", "answer.mismatch", "answer.not_in_passage", "answer.too_long",
               "answer.empty"),
    "judge": ("judge.supported", "judge.not_supported", "judge.ambiguous", "judge.unparsed"),
    "program": ("program.agree", "program.mismatch", "program.no_code", "program.static",
                "program.run_error", "program.no_number"),
}
AGREE = {"answer.agree", "judge.supported", "program.agree"}

THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.S)
VERDICT_RE = re.compile(r"\b(NOT\s+SUPPORTED|SUPPORTED|AMBIGUOUS)\b", re.I)
CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.S | re.I)
NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
ANSWER_PREFIX_RE = re.compile(r"^(?:final\s+)?answer\s*:\s*", re.I)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def prompt_texts_sha256() -> "OrderedDict[str, str]":
    """V1: the sha256 of each fixed prompt text, logged in the raw file's header."""
    return OrderedDict((k, sha256_text(v)) for k, v in PROMPTS.items())


# ===========================================================================
# The GPU part (runs in the Modal container; it only generates text)
# ===========================================================================

def _generate(requests: List[dict], requests_sha256: str, limit: int = 0,
              out_dir: str = "/out") -> dict:
    """Load the pinned model once and answer every request, in order.
    Imports live here: the laptop never needs vLLM. The header records the
    smoke-run limit (0 = the full run), so the copy written to the Volume and the
    copy saved on the laptop are the same bytes."""
    import torch
    import transformers
    import vllm
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams

    t0 = time.time()
    path = snapshot_download(MODEL, revision=REVISION)                # into the Volume
    t_download = time.time() - t0
    try:
        hf_vol.commit()                                                # keep the weights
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
        ("limit", limit), ("prompt_texts_sha256", prompt_texts_sha256())])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"t4b_raw_{requests_sha256[:16]}.jsonl").write_bytes(raw_bytes(meta, rows))
    try:
        out_vol.commit()
    except Exception as exc:                                           # pragma: no cover
        print(f"(could not commit the output volume: {exc})")
    return {"meta": meta, "rows": rows}


if modal is not None:
    app = modal.App("techqa-t4b")
    image = (modal.Image.from_registry(BASE_IMAGE, add_python="3.12")
             .entrypoint([])
             .pip_install(*PIP_PINS)
             .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/root/.cache/huggingface"}))
    hf_vol = modal.Volume.from_name("techqa-hf-cache", create_if_missing=True)
    vllm_vol = modal.Volume.from_name("techqa-vllm-cache", create_if_missing=True)
    out_vol = modal.Volume.from_name("techqa-t4b-out", create_if_missing=True)

    @app.function(image=image, gpu=GPU, timeout=60 * 60,
                  volumes={"/root/.cache/huggingface": hf_vol, "/root/.cache/vllm": vllm_vol,
                           "/out": out_vol})
    def generate(requests: List[dict], requests_sha256: str, limit: int = 0) -> dict:
        return _generate(requests, requests_sha256, limit)

    @app.local_entrypoint()
    def main(limit: int = 0, gpu: str = "") -> None:
        run_remote(limit=limit, gpu=gpu)


# ===========================================================================
# The laptop part: requests, parsing, agreement
# ===========================================================================

def evidence(item: dict) -> str:
    """The gold evidence exactly as data._norm_techqa builds it for step 26."""
    src = item["source"]
    return f"{src['title']}: {src['passage']}"


def select_items(items: Sequence[dict], limit: int = 0) -> List[dict]:
    """Grounded and computed items in batch order (D18); with `limit`, the first
    `limit` of each kind (a smoke run)."""
    out, seen = [], Counter()
    for it in items:
        k = it["source"]["kind"]
        if k not in ("grounded", "computed"):
            continue
        if limit and seen[k] >= limit:
            continue
        seen[k] += 1
        out.append(it)
    return out


def build_requests(items: Sequence[dict]) -> List[dict]:
    reqs = []
    for it in items:
        q = it["qid"]
        if it["source"]["kind"] == "grounded":
            ev = evidence(it)
            reqs.append(OrderedDict([("id", f"{q}:answer"), ("qid", q), ("mode", "answer"),
                                     ("prompt", ANSWER_PROMPT.format(evidence=ev,
                                                                     question=it["question"])),
                                     ("max_tokens", MAX_TOKENS["answer"])]))
            reqs.append(OrderedDict([("id", f"{q}:judge"), ("qid", q), ("mode", "judge"),
                                     ("prompt", JUDGE_PROMPT.format(
                                         evidence=ev, question=it["question"],
                                         answer=it["gold_answers"][0])),
                                     ("max_tokens", MAX_TOKENS["judge"])]))
        else:
            reqs.append(OrderedDict([("id", f"{q}:program"), ("qid", q), ("mode", "program"),
                                     ("prompt", PROGRAM_PROMPT.format(question=it["question"])),
                                     ("max_tokens", MAX_TOKENS["program"])]))
    return reqs


def requests_digest(reqs: Sequence[dict]) -> str:
    return sha256_text(json.dumps([[r["id"], r["prompt"], r["max_tokens"]] for r in reqs],
                                  ensure_ascii=False))


def clean(text: Optional[str]) -> str:
    return THOUGHT_RE.sub("", text or "").strip()


def parse_answer(text: Optional[str]) -> str:
    """V2: the first non-empty line, without quotes, "Answer:" and a final stop."""
    line = next((ln.strip() for ln in clean(text).splitlines() if ln.strip()), "")
    line = ANSWER_PREFIX_RE.sub("", line.strip("*`\"' "))
    while True:                     # quotes, markdown and a final full stop, in any order
        trimmed = line.strip().strip("*`\"'").strip()
        trimmed = trimmed[:-1] if trimmed.endswith(".") else trimmed
        if trimmed == line:
            return line
        line = trimmed


def answer_code(golds: Sequence[str], answer: str) -> str:
    """V2. The answer agrees when it contains a testable form of a gold alias, or
    when it is a gold alias (after gold_match.normalise): a short canonical
    answer such as an acronym has no M3 target of its own."""
    if not answer:
        return "answer.empty"
    norm = gm.normalise(answer)
    if norm == "not in passage":
        return "answer.not_in_passage"
    if not (techqa.matches_text(golds, answer) or norm in {gm.normalise(g) for g in golds}):
        return "answer.mismatch"
    if techqa.word_count(answer) > MAX_ANSWER_WORDS:
        return "answer.too_long"
    return "answer.agree"


def parse_verdict(text: Optional[str]) -> Tuple[str, str]:
    """V3: the first verdict to appear, and the text after it as the reason."""
    t = clean(text)
    m = VERDICT_RE.search(t)
    if not m:
        return "UNPARSED", t[:300]
    verdict = " ".join(m.group(1).upper().split())
    return verdict, t[m.end():].strip(" \t\r\n:-*.")[:300]


def verdict_code(verdict: str) -> str:
    return {"SUPPORTED": "judge.supported", "NOT SUPPORTED": "judge.not_supported",
            "AMBIGUOUS": "judge.ambiguous"}.get(verdict, "judge.unparsed")


def extract_code(text: Optional[str]) -> Optional[str]:
    m = CODE_RE.search(clean(text))
    return m.group(1).strip("\r\n") if m else None


def printed_number(stdout: str) -> Optional[Decimal]:
    """V4: the first number on the last non-empty printed line, commas removed."""
    lines = [ln for ln in (stdout or "").splitlines() if ln.strip()]
    if not lines:
        return None
    m = NUM_RE.search(lines[-1].replace(",", ""))
    if not m:
        return None
    try:
        return Decimal(m.group(0))
    except InvalidOperation:                                           # pragma: no cover
        return None


def gold_decimals(canonical: str) -> int:
    return len(canonical.split(".", 1)[1]) if "." in canonical else 0


def number_agrees(value: Decimal, canonical: str) -> bool:
    q = Decimal(1).scaleb(-gold_decimals(canonical))
    gold = Decimal(canonical.replace(",", ""))
    try:
        return value.quantize(q, rounding=ROUND_HALF_UP) == gold.quantize(q)
    except InvalidOperation:                                           # a huge or odd value
        return False


def program_outcome(item: dict, text: Optional[str]) -> OrderedDict:
    code = extract_code(text)
    out = OrderedDict([("code", None), ("program", code), ("static", []), ("run", None),
                       ("stdout", None), ("value", None)])
    if code is None:
        out["code"] = "program.no_code"
        return out
    problems = sb.static_check(code)
    if problems:
        out["static"], out["code"] = problems, "program.static"
        return out
    res = sb.execute(code)
    out["run"] = res.detail
    if not res.ok:
        out["code"] = "program.run_error"
        return out
    out["stdout"] = res.output
    value = printed_number(res.output)
    if value is None:
        out["code"] = "program.no_number"
        return out
    out["value"] = str(value)
    out["code"] = "program.agree" if number_agrees(value, item["gold_answers"][0]) \
        else "program.mismatch"
    return out


@dataclass
class Analysis:
    rows: List[dict]
    disagreements: List[dict]
    fails: Dict[str, List[str]] = field(default_factory=dict)


def analyse(items: Sequence[dict], reqs: Sequence[dict], header: dict,
            raw: Sequence[dict], batch_ok: List[str]) -> Analysis:
    """V2-V4 and the LOCKs, as a pure function of the items, the requests, the
    raw header and the raw rows (the programs are run here)."""
    fails = OrderedDict((k, []) for k in ("L1", "L2", "L3", "L4"))
    fails["L1"] += batch_ok
    meta = header.get("meta", {})
    if meta.get("requests_sha256") != requests_digest(reqs):
        fails["L1"].append("the raw file was made from other requests (sha256 differs)")
    if meta.get("prompt_texts_sha256") != prompt_texts_sha256():
        fails["L1"].append("the raw file was made with other prompt texts (sha256 differs)")
    sent = {r["id"]: sha256_text(r["prompt"]) for r in reqs}
    other = [r["id"] for r in raw if r["id"] in sent and r.get("prompt_sha256") != sent[r["id"]]]
    if other:
        fails["L1"].append(f"{len(other)} outputs answer another prompt (first: {other[0]})")
    if meta.get("model") != MODEL or meta.get("snapshot") != REVISION:
        fails["L2"].append(f"model {meta.get('model')!r} at {meta.get('snapshot')!r}, expected "
                           f"{MODEL} at {REVISION[:12]}...")
    if str(meta.get("vllm") or "").split("+")[0] != VLLM_VERSION \
            or meta.get("tensor_parallel") != TENSOR_PARALLEL \
            or (meta.get("gpu_count") or 0) < TENSOR_PARALLEL:          # "+cu…" suffix allowed
        fails["L2"].append(f"vllm {meta.get('vllm')}, tensor parallel "
                           f"{meta.get('tensor_parallel')}, {meta.get('gpu_count')} GPUs")
    by_id = OrderedDict()
    for r in raw:
        if r["id"] in by_id:
            fails["L3"].append(f"{r['id']}: two raw outputs")
        by_id[r["id"]] = r
    want = [r["id"] for r in reqs]
    missing = [i for i in want if i not in by_id]
    extra = [i for i in by_id if i not in set(want)]
    if missing:
        fails["L3"].append(f"{len(missing)} requests have no output (first: {missing[0]})")
    if extra:
        fails["L3"].append(f"{len(extra)} outputs match no request (first: {extra[0]})")

    rows, dis = [], []
    by_qid = {it["qid"]: it for it in items}
    for qid in OrderedDict.fromkeys(r["qid"] for r in reqs):
        it = by_qid[qid]
        kind = it["source"]["kind"]
        row = OrderedDict([("qid", qid), ("domain", it["domain"]), ("kind", kind)])
        if kind == "grounded":
            a = by_id.get(f"{qid}:answer", {})
            j = by_id.get(f"{qid}:judge", {})
            ans = parse_answer(a.get("text"))
            verdict, reason = parse_verdict(j.get("text"))
            row["answer"] = OrderedDict([("text", ans),
                                         ("code", answer_code(it["gold_answers"], ans)),
                                         ("finish_reason", a.get("finish_reason"))])
            row["judge"] = OrderedDict([("verdict", verdict), ("reason", reason),
                                        ("code", verdict_code(verdict)),
                                        ("finish_reason", j.get("finish_reason"))])
            codes = [row["answer"]["code"], row["judge"]["code"]]
        else:
            p = by_id.get(f"{qid}:program", {})
            row["program"] = program_outcome(it, p.get("text"))
            row["program"]["finish_reason"] = p.get("finish_reason")
            codes = [row["program"]["code"]]
        allowed = set(CODES["answer"] + CODES["judge"] + CODES["program"])
        for c in codes:
            if c not in allowed:
                fails["L4"].append(f"{qid}: outcome {c!r}")
        row["codes"] = codes
        row["agree"] = all(c in AGREE for c in codes)
        rows.append(row)
        if not row["agree"]:
            dis.append(OrderedDict([("qid", qid), ("domain", it["domain"]), ("kind", kind),
                                    ("codes", [c for c in codes if c not in AGREE])]))
    return Analysis(rows, dis, fails)


# ===========================================================================
# Files, report, the two entry points
# ===========================================================================

@dataclass
class Paths:
    techqa_dir: Path = field(default_factory=lambda: techqa.TECHQA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)
    smoke: bool = False

    @property
    def batch(self) -> Path:
        return self.techqa_dir / "drafts" / "t3_batch1.jsonl"

    def _f(self, name: str) -> Path:
        prefix = "t4b_smoke" if self.smoke else "t4b"
        return self.techqa_dir / "checks" / f"{prefix}_{name}"

    @property
    def raw(self) -> Path:
        return self._f("raw.jsonl")

    @property
    def verify(self) -> Path:
        return self._f("verify.jsonl")

    @property
    def disagreements(self) -> Path:
        return self._f("disagreements.jsonl")

    @property
    def manifest(self) -> Path:
        return self.techqa_dir / "checks" / ("t4b_smoke.sha256" if self.smoke else "t4b.sha256")

    @property
    def report(self) -> Path:
        return self.out_dir / ("stepT4b_smoke.txt" if self.smoke else "stepT4b_verify.txt")


_lines: List[str] = []
_echo = [True]


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def jsonl_bytes(rows: Sequence[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def raw_bytes(meta: dict, rows: Sequence[dict]) -> bytes:
    """The raw file: a header line, then one line per request. The GPU writes it
    to the Volume and the laptop saves it with this same function."""
    return jsonl_bytes([OrderedDict([("kind", "header"), ("meta", meta)])] + list(rows))


def load_batch(paths: Paths) -> Tuple[List[dict], List[str]]:
    if not paths.batch.exists():
        raise SystemExit(f"{paths.batch} is missing; T3d writes it.")
    digest = sha256_bytes(paths.batch.read_bytes())
    fails = [] if digest == BATCH_SHA256 else [
        f"{paths.batch.name}: sha256 {digest[:16]}..., but T3d's batch has {BATCH_SHA256[:16]}..."]
    return techqa.read_jsonl(paths.batch), fails


def report(res: Analysis, header: dict, paths: Paths, limit: int) -> int:
    meta = header.get("meta", {})
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T4b: the independent verifier"
        + ("  (SMOKE RUN)" if limit else ""))
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    say(f"  model     : {meta.get('model')} @ {str(meta.get('snapshot'))[:12]}  (vLLM "
        f"{meta.get('vllm')}, torch {meta.get('torch')}, transformers {meta.get('transformers')})")
    say(f"  GPUs      : {meta.get('gpu_count')} x {meta.get('gpu_name')}, tensor parallel "
        f"{meta.get('tensor_parallel')};  seconds: {json.dumps(meta.get('seconds'))}")
    say(f"  requests  : {meta.get('n_requests')}  "
        f"(sha256 {str(meta.get('requests_sha256'))[:16]}...)"
        + (f";  smoke run, first {limit} of each kind" if limit else ""))
    say("")
    say("  AGREEMENT BY DOMAIN (grounded: V2 and V3; computed: V4)")
    say("    domain        grounded agree     computed agree")
    for d in list(techqa.DOMAINS) + ["all"]:
        rs = [r for r in res.rows if d == "all" or r["domain"] == d]
        if not rs:
            continue
        g = [r for r in rs if r["kind"] == "grounded"]
        c = [r for r in rs if r["kind"] == "computed"]

        def cell(xs):
            return f"{sum(r['agree'] for r in xs):4d} / {len(xs):<4d}" if xs else "      -    "
        say(f"    {d:<12} {cell(g):>16}   {cell(c):>16}")
    say("")
    codes = Counter(c for r in res.rows for c in r["codes"])
    say("  OUTCOMES")
    for mode in ("answer", "judge", "program"):
        line = ", ".join(f"{c.split('.', 1)[1]} {codes[c]}" for c in CODES[mode] if codes[c])
        if line:
            say(f"    {mode:<8} {line}")
    truncated = sum(1 for r in res.rows for k in ("answer", "judge", "program")
                    if k in r and r[k].get("finish_reason") == "length")
    say(f"    outputs cut at the token limit: {truncated}")
    say("")
    say(f"  DISAGREEMENTS FOR T4c: {len(res.disagreements)}")
    for d in res.disagreements:
        say(f"    {d['qid']:<12} {', '.join(d['codes'])}")
    say("")
    say("=" * 78)
    say("  LOCKS")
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
        n = len(res.rows)
        say(f"  STATUS: PASS - {n - len(res.disagreements)} of {n} items agree with the "
            f"verifier; {len(res.disagreements)} go to T4c.")
        say(f"    verify : {paths.verify}")
    say("  (A6: this report prints no gold answer and no verifier answer.)")
    say("=" * 78)
    paths.report.parent.mkdir(parents=True, exist_ok=True)
    paths.report.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if _echo[0]:
        print(f"\nSaved to {paths.report}")
    return 1 if failed else 0


def finish(paths: Paths, items: List[dict], batch_fails: List[str], limit: int) -> int:
    """Analyse the saved raw file and write the results (both entry points)."""
    lines = techqa.read_jsonl(paths.raw)
    header, raw = lines[0], lines[1:]
    limit = header.get("meta", {}).get("limit", limit) or 0   # the raw file knows its run
    reqs = build_requests(select_items(items, limit))
    res = analyse(items, reqs, header, raw, batch_fails)
    code = report(res, header, paths, limit)
    if code == 0:
        vb, db = jsonl_bytes(res.rows), jsonl_bytes(res.disagreements)
        write_atomic(paths.verify, vb)
        write_atomic(paths.disagreements, db)
        write_atomic(paths.manifest, "".join(
            f"{sha256_bytes(b)}  data/techqa/checks/{p.name}\n"
            for p, b in ((paths.raw, paths.raw.read_bytes()), (paths.verify, vb),
                         (paths.disagreements, db))).encode("utf-8"))
    return code


def run_remote(limit: int = 0, gpu: str = "", paths: Optional[Paths] = None) -> int:
    """`modal run`: build the requests here, generate on Modal, save the raw
    outputs at once, then analyse."""
    paths = paths or Paths(smoke=bool(limit))
    items, batch_fails = load_batch(paths)
    if batch_fails:
        print("  STOPPED - " + batch_fails[0])
        return 2
    reqs = build_requests(select_items(items, limit))
    digest = requests_digest(reqs)
    n_g = sum(1 for r in reqs if r["mode"] == "answer")
    n_c = sum(1 for r in reqs if r["mode"] == "program")
    print(f"  {n_g} grounded and {n_c} computed items -> {len(reqs)} requests "
          f"(sha256 {digest[:16]}...)")
    print(f"  model {MODEL} @ {REVISION[:12]}, vLLM {VLLM_VERSION}, GPU {gpu or GPU}")
    print("  If this terminal loses its connection, the run goes on (--detach). Fetch it with:")
    print(f"    modal volume get techqa-t4b-out t4b_raw_{digest[:16]}.jsonl {paths.raw}")
    print("    python scripts\\stepT4b_openbook_verify.py --analyse"
          + (f" --limit {limit}" if limit else ""))
    fn = generate.with_options(gpu=gpu) if gpu else generate
    out = fn.remote([{k: r[k] for k in ("id", "prompt", "max_tokens")} for r in reqs], digest,
                    limit)
    write_atomic(paths.raw, raw_bytes(out["meta"], out["rows"]))          # = the Volume's copy
    print(f"  raw outputs saved: {paths.raw}")
    return finish(paths, items, batch_fails, limit)


def run_analyse(limit: int = 0, paths: Optional[Paths] = None) -> int:
    paths = paths or Paths(smoke=bool(limit))
    if not paths.raw.exists():
        print(f"  {paths.raw} is missing; run the verifier first (modal run ...).")
        return 2
    items, batch_fails = load_batch(paths)
    return finish(paths, items, batch_fails, limit)


# ===========================================================================
# --test: regression tests (no Modal, no GPU)
# ===========================================================================

def _grounded(qid: str, question: str, golds: List[str], title: str, passage: str) -> dict:
    return OrderedDict([
        ("qid", qid), ("domain", "physics"), ("subdomain", "test"), ("question", question),
        ("gold_answers", golds), ("answer_type", "term"), ("numeric_value", None),
        ("unit", None), ("tolerance", None),
        ("source", OrderedDict([("kind", "grounded"), ("title", title), ("url", "https://x"),
                                ("license", "CC BY-SA 4.0"), ("passage", passage),
                                ("revision", 1), ("accessed", "2026-10-01")])),
        ("generator", OrderedDict()), ("checks", OrderedDict()), ("verified_by_human", None)])


def _computed(qid: str, question: str, gold: str) -> dict:
    return OrderedDict([
        ("qid", qid), ("domain", "physics"), ("subdomain", "test"), ("question", question),
        ("gold_answers", [gold, gold + " J"]), ("answer_type", "number"),
        ("numeric_value", float(gold)), ("unit", "J"), ("tolerance", 0.05),
        ("source", OrderedDict([("kind", "computed"), ("title", "TechQA template x"),
                                ("url", "https://x"), ("license", "CC BY-SA 4.0"),
                                ("passage", None), ("revision", 1), ("accessed", "2026-10-01")])),
        ("generator", OrderedDict()), ("checks", OrderedDict()), ("verified_by_human", None)])


def _items() -> List[dict]:
    return [
        _grounded("phy_10001", "Which elementary particle carries the strong force between "
                  "quarks?", ["gluon", "gluons"], "Gluon",
                  "A gluon is an elementary particle that mediates the strong interaction."),
        _grounded("phy_10002", "Which quantity measures how fast work is performed?",
                  ["power"], "Power (physics)", "Power is the rate at which work is done."),
        _computed("phy_20001", "A 2.00 kg ball moves at 3.15 m/s. What is its kinetic energy, "
                  "in joules? Give the answer to one decimal place.", "9.9"),
        _computed("phy_20002", "What is 12.0 times 11.5, in joules? Give the answer to one "
                  "decimal place.", "138.0"),
        OrderedDict([("qid", "prog_30001"), ("domain", "programming"),
                     ("source", OrderedDict([("kind", "executed")]))]),
    ]


def _meta(reqs: Sequence[dict]) -> dict:
    return OrderedDict([("kind", "header"), ("meta", OrderedDict([
        ("model", MODEL), ("snapshot", REVISION), ("vllm", VLLM_VERSION),
        ("tensor_parallel", TENSOR_PARALLEL), ("gpu_count", 2), ("gpu_name", "A100"),
        ("requests_sha256", requests_digest(reqs)), ("n_requests", len(reqs)),
        ("prompt_texts_sha256", prompt_texts_sha256())]))])


def _raw(reqs: Sequence[dict], texts: Dict[str, str]) -> List[dict]:
    """Raw rows as _generate writes them, with the verifier's texts given."""
    return [OrderedDict([("id", r["id"]), ("prompt_sha256", sha256_text(r["prompt"])),
                         ("text", texts.get(r["id"], "")), ("finish_reason", "stop"),
                         ("n_tokens", 5)]) for r in reqs]


GOOD = {
    "phy_10001:answer": "gluon",
    "phy_10001:judge": "SUPPORTED\nThe passage says a gluon mediates the strong interaction.",
    "phy_10002:answer": "The rate at which work is done, called power, is described here "
                        "in a sentence that is far too long.",
    "phy_10002:judge": "**Ambiguous** - it could also be energy flow.",
    "phy_20001:program": "```python\nm = 2.00\nv = 3.15\nprint(round(0.5 * m * v * v, 1))\n```",
    "phy_20002:program": "Here you go:\n```python\nprint(f'{12.0 * 11.6:,.1f} J')\n```",
}


class TestParsers(unittest.TestCase):

    def test_answer(self):
        self.assertEqual(parse_answer('  "Gluon".\nextra'), "Gluon")
        self.assertEqual(parse_answer("Answer: **gluons**"), "gluons")
        self.assertEqual(parse_answer("<|channel>thought\nhmm<channel|>gluon"), "gluon")
        golds = ["gluon", "gluons"]
        self.assertEqual(answer_code(golds, "gluon"), "answer.agree")
        self.assertEqual(answer_code(golds, "NOT IN PASSAGE"), "answer.not_in_passage")
        self.assertEqual(answer_code(golds, ""), "answer.empty")
        self.assertEqual(answer_code(golds, "photon"), "answer.mismatch")
        acronym = ["CPU", "central processing unit", "central processing units"]
        self.assertEqual(answer_code(acronym, "CPU"), "answer.agree")         # no M3 target
        self.assertEqual(answer_code(acronym, "the C.P.U."), "answer.mismatch")
        self.assertEqual(answer_code(acronym, "a central processing unit"), "answer.agree")
        self.assertEqual(answer_code(golds, "the gluon, which " + "is very " * 5 + "small"),
                         "answer.too_long")

    def test_verdict(self):
        self.assertEqual(parse_verdict("SUPPORTED\nreason")[0], "SUPPORTED")
        self.assertEqual(parse_verdict("**Not supported.** The passage...")[0], "NOT SUPPORTED")
        self.assertEqual(parse_verdict("Verdict: ambiguous")[0], "AMBIGUOUS")
        self.assertEqual(parse_verdict("UNSUPPORTED claim")[0], "UNPARSED")
        self.assertEqual(parse_verdict("SUPPORTED - x\nreason")[1], "x\nreason")
        self.assertEqual(verdict_code("UNPARSED"), "judge.unparsed")

    def test_program_parts(self):
        self.assertEqual(extract_code("```python\nprint(1)\n```"), "print(1)")
        self.assertEqual(extract_code("```\nprint(2)\n```"), "print(2)")
        self.assertIsNone(extract_code("print(3)"))
        self.assertEqual(printed_number("1,234.5 J\n"), Decimal("1234.5"))
        self.assertEqual(printed_number("x\n9.81 m/s^2"), Decimal("9.81"))
        self.assertEqual(printed_number("1.2e3"), Decimal("1.2e3"))
        self.assertIsNone(printed_number("none"))
        self.assertTrue(number_agrees(Decimal("91.85023"), "91.9"))
        self.assertTrue(number_agrees(Decimal("91.85"), "91.9"))              # half-up
        self.assertFalse(number_agrees(Decimal("91.849"), "91.9"))
        self.assertTrue(number_agrees(Decimal("4608"), "4608.0"))
        self.assertTrue(number_agrees(Decimal("1.2e3"), "1200"))
        self.assertEqual(gold_decimals("53.220"), 3)

    def test_program_outcomes(self):
        it = _computed("phy_20001", "q?", "9.9")
        self.assertEqual(program_outcome(it, GOOD["phy_20001:program"])["code"], "program.agree")
        self.assertEqual(program_outcome(it, "no code")["code"], "program.no_code")
        self.assertEqual(program_outcome(it, "```python\nimport os\nprint(1)\n```")["code"],
                         "program.static")
        self.assertEqual(program_outcome(it, "```python\nprint(1/0)\n```")["code"],
                         "program.run_error")
        self.assertEqual(program_outcome(it, "```python\nprint('x')\n```")["code"],
                         "program.no_number")
        self.assertEqual(program_outcome(it, "```python\nprint(9.94)\n```")["code"],
                         "program.agree")                                  # 9.94 -> 9.9
        self.assertEqual(program_outcome(it, "```python\nprint(9.96)\n```")["code"],
                         "program.mismatch")                               # 9.96 -> 10.0


class TestRequests(unittest.TestCase):

    def test_requests(self):
        items = _items()
        sel = select_items(items)
        self.assertEqual([i["qid"] for i in sel], ["phy_10001", "phy_10002", "phy_20001",
                                                   "phy_20002"])            # executed: none
        self.assertEqual([i["qid"] for i in select_items(items, 1)], ["phy_10001", "phy_20001"])
        reqs = build_requests(sel)
        self.assertEqual([r["id"] for r in reqs],
                         ["phy_10001:answer", "phy_10001:judge", "phy_10002:answer",
                          "phy_10002:judge", "phy_20001:program", "phy_20002:program"])
        a = reqs[0]["prompt"]
        self.assertIn("Gluon: A gluon is an elementary particle", a)       # step 26's evidence
        self.assertNotIn("gluons", a)                                       # V2: no gold
        self.assertIn("Proposed answer: gluon", reqs[1]["prompt"])           # V3: canonical gold
        self.assertNotIn("9.9", reqs[4]["prompt"].replace("3.15", ""))       # V4: no gold
        self.assertEqual([r["max_tokens"] for r in reqs], [128, 128, 128, 128, 1024, 1024])
        self.assertEqual(requests_digest(reqs), requests_digest(build_requests(sel)))
        self.assertNotEqual(requests_digest(reqs), requests_digest(reqs[:-1]))

    def test_prompts_are_fixed(self):
        # the sha256 of each fixed prompt text, so that any edit shows up here
        got = {k: sha256_text(v)[:16] for k, v in PROMPTS.items()}
        self.assertEqual(got, PROMPT_SHA16)


# The first 16 hex digits of each prompt's sha256, pinned when the rules were written.
PROMPT_SHA16 = {"answer": "42890066011e75b7", "judge": "8fbc17b221d8e538",
                "program": "d1b0ba104bef5f65"}


class TestAnalysis(unittest.TestCase):

    def _run(self, texts: Dict[str, str], header: Optional[dict] = None) -> Analysis:
        items = _items()
        reqs = build_requests(select_items(items))
        return analyse(items, reqs, header or _meta(reqs), _raw(reqs, texts), [])

    def test_outcomes(self):
        res = self._run(GOOD)
        self.assertEqual({k: v for k, v in res.fails.items() if v}, {})
        by = {r["qid"]: r for r in res.rows}
        self.assertTrue(by["phy_10001"]["agree"])
        self.assertEqual(by["phy_10002"]["codes"], ["answer.too_long", "judge.ambiguous"])
        self.assertTrue(by["phy_20001"]["agree"])
        self.assertEqual(by["phy_20002"]["codes"], ["program.mismatch"])   # 139.2, not 138.0
        self.assertEqual([d["qid"] for d in res.disagreements], ["phy_10002", "phy_20002"])

    def test_locks(self):
        items = _items()
        reqs = build_requests(select_items(items))
        bad = _meta(reqs)
        bad["meta"]["snapshot"] = "0" * 40
        self.assertTrue(self._run(GOOD, bad).fails["L2"])
        local = _meta(reqs)
        local["meta"]["vllm"] = VLLM_VERSION + "+cu130"                  # a local tag is fine
        self.assertFalse(self._run(GOOD, local).fails["L2"])
        local["meta"]["vllm"] = "0.29.1"
        self.assertTrue(self._run(GOOD, local).fails["L2"])
        other = _meta(reqs[:-1])
        self.assertTrue(self._run(GOOD, other).fails["L1"])
        edited = _meta(reqs)
        edited["meta"]["prompt_texts_sha256"]["judge"] = "0" * 64        # another prompt text
        self.assertTrue(self._run(GOOD, edited).fails["L1"])
        swapped = _raw(reqs, GOOD)
        swapped[0]["prompt_sha256"] = swapped[1]["prompt_sha256"]         # answers another prompt
        res = analyse(items, reqs, _meta(reqs), swapped, [])
        self.assertTrue(any("another prompt" in m for m in res.fails["L1"]))
        raw = _raw(reqs[:-1], GOOD)
        res = analyse(items, reqs, _meta(reqs), raw + [{"id": "zzz", "text": ""}], [])
        self.assertTrue(any("no output" in m for m in res.fails["L3"]))
        self.assertTrue(any("match no request" in m for m in res.fails["L3"]))
        self.assertFalse(res.fails["L1"])                                 # "zzz" is L3's case


class TestFiles(unittest.TestCase):

    def test_analyse_writes_and_hides_golds(self):
        with tempfile.TemporaryDirectory() as d:
            paths = Paths(techqa_dir=Path(d) / "techqa", out_dir=Path(d) / "out")
            items = [i for i in _items() if i["source"]["kind"] != "executed"]
            techqa.write_jsonl(paths.batch, items)
            reqs = build_requests(select_items(items))
            write_atomic(paths.raw, jsonl_bytes([_meta(reqs)] + _raw(reqs, GOOD)))
            _echo[0] = False
            try:
                code = finish(paths, items, [], 0)
            finally:
                _echo[0] = True
            self.assertEqual(code, 0)
            rows = techqa.read_jsonl(paths.verify)
            self.assertEqual(len(rows), 4)
            self.assertEqual([x["qid"] for x in techqa.read_jsonl(paths.disagreements)],
                             ["phy_10002", "phy_20002"])
            rep = paths.report.read_text(encoding="utf-8")
            self.assertIn("STATUS: PASS - 2 of 4 items agree", rep)
            for word in ("gluon", "power", "9.9", "138.0", "139.2"):
                self.assertNotIn(word, rep)                                  # A6
            self.assertEqual(paths.manifest.read_text(encoding="utf-8").count("\n"), 3)
            # a smoke run: the limit comes from the raw file's own header, so
            # `--analyse` without `--limit` still rebuilds the same requests
            smoke = Paths(techqa_dir=paths.techqa_dir, out_dir=paths.out_dir, smoke=True)
            reqs1 = build_requests(select_items(items, 1))
            head = _meta(reqs1)
            head["meta"]["limit"] = 1
            write_atomic(smoke.raw, jsonl_bytes([head] + _raw(reqs1, GOOD)))
            _echo[0] = False
            try:
                self.assertEqual(finish(smoke, items, [], 0), 0)
            finally:
                _echo[0] = True
            self.assertIn("STATUS: PASS - 2 of 2 items agree",
                          smoke.report.read_text(encoding="utf-8"))
            self.assertEqual(len(techqa.read_jsonl(paths.verify)), 4)        # untouched


class TestModalApp(unittest.TestCase):

    @unittest.skipIf(modal is None, "the modal package is not installed here")
    def test_app_definition(self):
        self.assertEqual(app.name, "techqa-t4b")
        self.assertIsInstance(generate, modal.Function)
        self.assertEqual(GPU, "A100-80GB:2")
        self.assertEqual(PIP_PINS[0], "vllm==0.29.0")


def run_tests() -> int:
    suite = unittest.TestSuite()
    for case in (TestParsers, TestRequests, TestAnalysis, TestFiles, TestModalApp):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    n, f, e = result.testsRun, len(result.failures), len(result.errors)
    s = len(result.skipped)
    print(f"\n  {n} tests, {f} failures, {e} errors, {s} skipped")
    return 0 if result.wasSuccessful() else 1


def cli() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T4b - the independent verifier")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests (no Modal)")
    mode.add_argument("--analyse", action="store_true",
                      help="analyse a saved raw file (after `modal volume get`)")
    ap.add_argument("--limit", type=int, default=0, help="the smoke run's limit, if any")
    args = ap.parse_args()
    if args.test:
        return run_tests()
    return run_analyse(limit=args.limit)


if __name__ == "__main__":
    sys.exit(cli())
