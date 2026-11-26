#!/usr/bin/env python3
r"""
Phase T, step T4c2 - adjudication, round 2
==========================================

    python scripts\stepT4c2_adjudicate.py --install     # the six .v2 templates
    python scripts\stepT4c2_adjudicate.py --test        # regression tests
    python scripts\stepT4c2_adjudicate.py --build       # apply Claude's 40 decisions
    modal run --detach scripts\stepT4c2_adjudicate.py   # the verifier on the fixed items
    python scripts\stepT4c2_adjudicate.py --analyse     # re-read a saved raw file

Round 2's adjudicated items are the 38 on which T4b2's verifier did not agree,
the one T4a2 flagged, and one that Claude's audit found (40). The decisions are
Claude's, written in `data\techqa\drafts\t4c2_spec.jsonl` under T4c's rubric -
keep, fix or drop, each with its reason. This script applies them.

**A6: the spec, the fixed items and the decisions hold questions and answers.
T5's annotator does not open them.** The reports print qids, codes and counts.

What is T4c's, and what is new
------------------------------
T4c is pinned to round 1 and fixes grounded items only. This file imports it
(pinned digest) for `adjudicated`, `item_overlap`, `kind_of`, `_sha`,
`canon_bytes` and `t4a_flagger`; it takes round 2 and v1.0's item set from
T4a2's `read_inputs`; and its verifier is T4b's own `_generate`, `build_requests`
and `analyse`, as in T4b2. Its own rules (written 2026-11-15, before its build):

A1  **Coverage.** One decision for each qid T4a2 flagged or T4b2 did not agree
    on, quoting exactly their flags and codes; plus the audit items the spec's
    header names with their evidence, which may only be fixed or dropped.
A2  **A grounded fix** keeps its passage, type and domain and changes its
    question or its answers (T4c's L3).
A3  **A computed fix** is the item's own seed drawn from a corrected template:
    `<id>.v2` for `<id>.v1`, registered in `src\techqa_templates.py`. The article
    it cites does not change. `check_item` rebuilds a computed item from its
    template and seed, so this is the only way a computed item can be cured.
A4  **qids.** A fixed item takes the next free number of its domain's series
    (1nnnn grounded, 2nnnn computed), in batch order; nothing in the registry,
    in v1.0 or in T5d's record may hold it. Old qids are retired, never reused.
A5  **Checks (L4).** T4a's K1-K6 run over v1.0 as it stands after these
    decisions (2,498 items). Every flag must be one that an adjudication - round
    1's or this one - has answered; any other flag, or a missing expected one,
    fails.
A6' **Registry.** Fixed and dropped qids get retirement marks, fixed items get
    rows of batch "t4c2-fix1"; without them the registry is byte for byte what
    it was. T5d's 8 fixes are registered at T4d2, not here.
A7  **Write-once**, with the fixed items pinned by sha256: the bytes Claude's
    sandbox built from the same inputs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import sys
import unittest
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts", Path("/root")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import stepT4b_openbook_verify as t4b                                 # noqa: E402

try:                    # the laptop; the Modal container carries this file and T4b's
    from src import config, techqa                                   # noqa: E402
    from src import techqa_templates as tt                           # noqa: E402
    import stepT4a_auto_checks as t4a                                # noqa: E402
    import stepT4a2_auto_checks as t4a2                              # noqa: E402
    t4c = importlib.import_module("stepT4c_adjudicate")
    LOCAL = True
except ImportError:                                                  # pragma: no cover
    LOCAL = False
try:
    import modal
except ImportError:                                                  # pragma: no cover
    modal = None

# ---------------------------------------------------------------------------
# Pins
# ---------------------------------------------------------------------------

CODE_PINS = {
    "stepT4b_openbook_verify.py":
        "576d4f46ea445bcfa26987e64cc1f79843fa187a7308fdef717abbc8bc4adcb2",
    "stepT4c_adjudicate.py":
        "2732d0a011f163e48b5dba23696c6ebc8b2b0380965653d543e9507ccc0412e1",
    "stepT4a2_auto_checks.py":
        "07423446cb71140889f7d07ecced186cb815e73e1fb1f8bd45d8453a9d71df67",
}
FILE_PINS = {
    "t4c2_spec.jsonl": "d4064641c5b674fe75b20630d24c7286008939940a0143300d54d2ab9a4ee8bd",
    "t4a2_flags.jsonl": "d73c3f654d0230ed1a302993f967b2c54ac1cbe02c5f234c1beed5a39ee63126",
    "t4b2_disagreements.jsonl": "db00b3cb380a85b7b8255711d9c64f4a23ac37036c956592b34e1543291e5ab4",
    "t4b2_verify.jsonl": "832c1ae8d94e28f887287348d8bed9cf507a5ff9bb4d30ef242b9629c86ba747",
    "t4c_decisions.jsonl": "714bf184e29ae9b7da696d30e3197099d16163e805ced988718b2cdec37f7b60",
}
FIXED_SHA256 = "f20ed70a5221e8cdd3725e83ac97bddcc5b2e21f586a58c85252b68d04325fdc"
SPEC_FORMAT = "techqa-t4c2/1"
FIX_BATCH = "t4c2-fix1"
DATE = "2026-11-15"
RETIRE_KEYS = ("retired_on", "retired_by", "retired_as", "replaced_by")
N_DECISIONS, N_FIX, N_KEEP, N_DROP = 40, 24, 14, 2
N_AFTER = 2498
TEMPLATES = 306
VOLUME_OUT = "techqa-t4b-out"

_lines: List[str] = []
_echo = [True]


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


def save_report(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    say(f"  report: {path}")


class Stop(RuntimeError):
    """The run cannot go on; nothing was written."""


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")
                          .rstrip(b"\n")).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ===========================================================================
# The GPU part: T4b's own _generate, in T4b's own image (as T4b2)
# ===========================================================================

if modal is not None:
    app = modal.App("techqa-t4c2")
    image = (modal.Image.from_registry(t4b.BASE_IMAGE, add_python="3.12")
             .entrypoint([])
             .pip_install(*t4b.PIP_PINS)
             .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/root/.cache/huggingface"})
             .add_local_file(str(Path(t4b.__file__).resolve()),
                             "/root/stepT4b_openbook_verify.py"))
    hf_vol = modal.Volume.from_name("techqa-hf-cache", create_if_missing=True)
    vllm_vol = modal.Volume.from_name("techqa-vllm-cache", create_if_missing=True)
    out_vol = modal.Volume.from_name(VOLUME_OUT, create_if_missing=True)

    @app.function(image=image, gpu=t4b.GPU, timeout=60 * 60,
                  volumes={"/root/.cache/huggingface": hf_vol, "/root/.cache/vllm": vllm_vol,
                           "/out": out_vol})
    def generate(requests: List[dict], requests_sha256: str, limit: int = 0) -> dict:
        import stepT4b_openbook_verify as verifier          # T4b's file, in /root
        return verifier._generate(requests, requests_sha256, limit)

    @app.local_entrypoint()
    def main(gpu: str = "") -> None:
        sys.exit(run_remote(gpu=gpu))


# ===========================================================================
# Paths
# ===========================================================================

class Paths:
    def __init__(self, techqa_dir: Optional[Path] = None, out_dir: Optional[Path] = None):
        self.techqa_dir = techqa_dir or techqa.TECHQA_DIR
        self.out_dir = out_dir or config.OUT_DIR
        self.smoke = False

    def _c(self, name: str) -> Path:
        return self.techqa_dir / "checks" / name

    def _d(self, name: str) -> Path:
        return self.techqa_dir / "drafts" / name

    spec = property(lambda s: s._d("t4c2_spec.jsonl"))
    fixed = property(lambda s: s._d("t4c2_fixed.jsonl"))
    fixed_manifest = property(lambda s: s._d("t4c2_fixed.sha256"))
    decisions = property(lambda s: s._c("t4c2_decisions.jsonl"))
    registry = property(lambda s: s.techqa_dir / "qid_registry.jsonl")
    flags = property(lambda s: s._c("t4a2_flags.jsonl"))
    dis = property(lambda s: s._c("t4b2_disagreements.jsonl"))
    ver = property(lambda s: s._c("t4b2_verify.jsonl"))
    round1 = property(lambda s: s._c("t4c_decisions.jsonl"))
    raw = property(lambda s: s._c("t4c2_raw.jsonl"))
    verify = property(lambda s: s._c("t4c2_verify.jsonl"))
    disagreements = property(lambda s: s._c("t4c2_disagreements.jsonl"))
    manifest = property(lambda s: s._c("t4c2_verify.sha256"))
    build_report = property(lambda s: s.out_dir / "stepT4c2_build.txt")
    report = property(lambda s: s.out_dir / "stepT4c2_verify.txt")


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def items_bytes(items: Sequence[dict]) -> bytes:
    return "".join(techqa.dumps(it) + "\n" for it in items).encode("utf-8")


# ===========================================================================
# The decisions (A1-A4)
# ===========================================================================

def lock_inputs(paths: Paths, pins: Dict[str, str] = None, code: Dict[str, str] = None
                ) -> List[str]:
    pins = FILE_PINS if pins is None else pins
    code = CODE_PINS if code is None else code
    fails = []
    for name, pin in code.items():
        got = code_digest(REPO_ROOT / "scripts" / name)
        if got != pin:
            fails.append(f"{name}: code digest {got[:16]}..., pinned {pin[:16]}...")
    for path in (paths.spec, paths.flags, paths.dis, paths.ver, paths.round1):
        if not path.is_file():
            raise Stop(f"{path} is missing")
        if path.name in pins and file_sha(path) != pins[path.name]:
            fails.append(f"{path.name}: sha256 {file_sha(path)[:16]}..., pinned "
                         f"{pins[path.name][:16]}...")
    return fails


def read_spec(path: Path) -> Tuple[dict, List[dict]]:
    rows = read_jsonl(path)
    if not rows or rows[0].get("kind") != "header" or rows[0].get("format") != SPEC_FORMAT:
        raise Stop(f"{path.name}: the first line is not a {SPEC_FORMAT} header")
    if any(r.get("kind") != "decision" for r in rows[1:]):
        raise Stop(f"{path.name}: every line after the header must be a decision")
    return rows[0], rows[1:]


def lock_coverage(header: dict, decisions: Sequence[dict], want: Dict[str, list],
                  batch: Dict[str, dict]) -> List[str]:
    """A1."""
    fails = []
    audit = header.get("audit") or {}
    got = [d.get("qid") for d in decisions]
    for q, n in Counter(got).items():
        if n > 1:
            fails.append(f"{q}: {n} decisions")
    for q in want:
        if q not in got:
            fails.append(f"{q}: flagged, but no decision")
    for d in decisions:
        q, outcome = d.get("qid"), d.get("outcome")
        if q not in batch:
            fails.append(f"{q}: not a round-2 item")
            continue
        src = d.get("sources") or []
        if q in want:
            if src != want[q]:
                fails.append(f"{q}: the decision quotes other flags or codes than T4a2 and "
                             f"T4b2 gave")
        elif q in audit:
            if not src or any(s[0] != "audit" for s in src) or outcome == "keep":
                fails.append(f"{q}: an audit item is fixed or dropped, on audit evidence")
        else:
            fails.append(f"{q}: a decision, but nothing to adjudicate")
        if d.get("domain") != batch[q]["domain"]:
            fails.append(f"{q}: domain {d.get('domain')!r}")
        if outcome not in ("keep", "fix", "drop"):
            fails.append(f"{q}: outcome {outcome!r}")
            continue
        if not isinstance(d.get("reason"), str) or len(d["reason"].split()) < 8:
            fails.append(f"{q}: no written reason")
        if d.get("t5_forced") is not (outcome == "keep"):
            fails.append(f"{q}: t5_forced must be {outcome == 'keep'} for a {outcome}")
        fix = d.get("fix")
        if (outcome == "fix") != isinstance(fix, dict):
            fails.append(f"{q}: a fix block goes with a fix, and only with one")
    for q in audit:
        if q not in got:
            fails.append(f"{q}: in the header's audit, but no decision")
    return fails


def next_free(taken: Sequence[str], prefix: str, series: int) -> int:
    lo = series * 10000
    nums = [int(q.split("_")[1]) for q in taken
            if q.startswith(prefix + "_") and lo < int(q.split("_")[1]) < lo + 10000]
    return (max(nums) if nums else lo) + 1


def build_fixed(decisions: Sequence[dict], batch: Dict[str, dict], taken: Sequence[str]
                ) -> Tuple[List[dict], List[str]]:
    """A2-A4. The fixed items, in batch order."""
    fails, fixed, nxt = [], [], {}
    known = set(taken)
    order = {q: i for i, q in enumerate(batch)}
    for d in sorted((d for d in decisions if d.get("outcome") == "fix"
                     and isinstance(d.get("fix"), dict) and d.get("qid") in batch),
                    key=lambda d: order[d["qid"]]):
        old, fix = batch[d["qid"]], d["fix"]
        kind = t4c.kind_of(old)
        prefix, series = techqa.PREFIX[old["domain"]], {"grounded": 1, "computed": 2}.get(kind)
        if series is None:
            fails.append(f"{d['qid']}: an executed item is not fixed here")
            continue
        n = nxt.get((prefix, series)) or next_free(taken, prefix, series)
        nxt[(prefix, series)] = n + 1
        want = f"{prefix}_{n:05d}"
        if fix.get("new_qid") != want:
            fails.append(f"{d['qid']}: new qid {fix.get('new_qid')}, the next free one is {want}")
        if fix.get("new_qid") in known:
            fails.append(f"{fix.get('new_qid')}: already taken")
        new = copy.deepcopy(old)
        new["qid"] = fix.get("new_qid")
        if kind == "grounded":
            if fix.get("question") is None and fix.get("gold_answers") is None:
                fails.append(f"{d['qid']}: a fix that changes neither question nor answers")
            if fix.get("question") is not None:
                new["question"] = fix["question"]
            if fix.get("gold_answers") is not None:
                new["gold_answers"] = list(fix["gold_answers"])
            if new["question"] == old["question"] and new["gold_answers"] == old["gold_answers"]:
                fails.append(f"{d['qid']}: the fix changes nothing")
            params = OrderedDict(old["generator"]["params"])
            params.update([("batch", FIX_BATCH), ("fixed_from", old["qid"]), ("fixed_on", DATE)])
            new["generator"] = OrderedDict(old["generator"])
            new["generator"]["params"] = params
            ov = t4c.item_overlap(new)
            new["checks"] = OrderedDict([("t4c2_rules", "pass"), ("overlap_1", ov)])
            if ov is None:
                fails.append(f"{new['qid']}: the question has no content word")
            if new["generator"]["params"].get("type") != old["generator"]["params"].get("type"):
                fails.append(f"{new['qid']}: type changed")
        else:
            v1, v2, seed = old["generator"]["template_id"], fix.get("template_id"), fix.get("seed")
            if not (v1.endswith(".v1") and v2 == v1[:-3] + ".v2"):
                fails.append(f"{d['qid']}: {v2} is not the .v2 of {v1}")
                continue
            if v2 not in tt.REGISTRY:
                fails.append(f"{d['qid']}: {v2} is not registered - run --install first")
                continue
            if seed != old["generator"]["seed"]:
                fails.append(f"{d['qid']}: the fix must draw with the item's own seed")
                continue
            t = tt.REGISTRY[v2]
            fresh = tt.instantiate(v2, seed)
            for key in ("question", "gold_answers", "numeric_value", "unit", "tolerance"):
                new[key] = fresh[key]
            new["source"] = OrderedDict(old["source"])
            new["source"]["title"] = f"TechQA template {v2}"
            new["generator"] = OrderedDict([("method", "template"), ("template_id", v2),
                                            ("seed", seed), ("params", fresh["params"])])
            new["checks"] = OrderedDict([
                ("formula", t.formula), ("accepted_draw", fresh["draws"]),
                ("seed_key", old["checks"].get("seed_key")), ("batch", FIX_BATCH),
                ("fixed_from", old["qid"]), ("fixed_on", DATE)])
            if new["question"] == old["question"] and new["gold_answers"] == old["gold_answers"]:
                fails.append(f"{d['qid']}: the fix changes nothing")
            if {k: v for k, v in new["source"].items() if k != "title"} != \
                    {k: v for k, v in old["source"].items() if k != "title"}:
                fails.append(f"{new['qid']}: the cited article changed")
        new["verified_by_human"] = None
        if kind == "grounded" and new["source"] != old["source"]:
            fails.append(f"{new['qid']}: the passage changed")
        if new["domain"] != old["domain"]:
            fails.append(f"{new['qid']}: the domain changed")
        for code, msg in techqa.check_item(new, run_code=True):
            fails.append(f"{new['qid']}: {code} - {msg}")
        fixed.append(new)
    return fixed, fails


def fixed_from(item: dict) -> str:
    return (item["generator"]["params"].get("fixed_from")
            or item["checks"].get("fixed_from"))


def after(v1: Sequence[dict], decisions: Sequence[dict], fixed: Sequence[dict]) -> List[dict]:
    """v1.0 after T4c2: each fixed item in its old item's place, drops gone."""
    by_old = {fixed_from(f): f for f in fixed}
    gone = {d["qid"] for d in decisions if d.get("outcome") in ("fix", "drop")}
    return [by_old.get(it["qid"], it) for it in v1 if it["qid"] in by_old or it["qid"] not in gone]


def lock_checks(items: Sequence[dict], decisions: Sequence[dict], round1: Sequence[dict],
                run_flags: Callable) -> List[str]:
    """A5."""
    allowed: Dict[str, list] = {}
    for d in list(round1) + list(decisions):
        if d.get("kind", "decision") != "decision":
            continue
        if d.get("outcome") == "keep":
            allowed[d["qid"]] = sorted([c, x] for chk, c, x in d["sources"] if chk == "T4a")
        elif d.get("outcome") == "fix":
            allowed[d["fix"]["new_qid"]] = sorted([c, x] for c, x in d["fix"]["expected_flags"])
    got = run_flags(items)
    fails = []
    for it in items:
        have = sorted([c, x] for c, x in got.get(it["qid"], []))
        if have != allowed.get(it["qid"], []):
            fails.append(f"{it['qid']}: flags {[c for c, _ in have]}, adjudicated "
                         f"{[c for c, _ in allowed.get(it['qid'], [])]}")
    return fails


# ----- the registry (A6') ---------------------------------------------------

def strip(rows: Sequence[dict]) -> List[dict]:
    """The registry without T4c2's rows and marks."""
    out = []
    for r in rows:
        if r.get("batch") == FIX_BATCH:
            continue
        if r.get("retired_by") == "T4c2":
            r = {k: v for k, v in r.items() if k not in RETIRE_KEYS}
        out.append(r)
    return out


def registry_after(before: Sequence[dict], decisions: Sequence[dict],
                   fixed: Sequence[dict]) -> List[dict]:
    rows = {r["qid"]: dict(r) for r in before}
    for d in decisions:
        if d.get("outcome") in ("fix", "drop") and d["qid"] in rows:
            rows[d["qid"]].update([
                ("retired_on", DATE), ("retired_by", "T4c2"), ("retired_as", d["outcome"]),
                ("replaced_by", d["fix"]["new_qid"] if d["outcome"] == "fix" else None)])
    for it in fixed:
        rows[it["qid"]] = {"format": "techqa-qid/1", "qid": it["qid"], "kind": t4c.kind_of(it),
                           "batch": FIX_BATCH, "question_sha256": t4c._sha(it["question"]),
                           "gold_sha256": t4c._sha(it["gold_answers"]), "first_built": DATE,
                           "replaces": fixed_from(it)}
    return [rows[q] for q in sorted(rows)]


# ===========================================================================
# --install: the six .v2 templates go into src\techqa_templates.py
# ===========================================================================

V2_BLOCK = "t4c2_templates_v2.py"
V2_DIGEST = "542fc3f8979b1ee291d9aeb478487705c2cc894e9630bda945a4a0b7194ebdbe"
V2_MARK = "# T4c2 - corrected versions of six T7 templates (2026-11-15)"
V2_BEFORE = "# Instantiation"


def install_text(src: str, block: str) -> Tuple[str, str]:
    """(new text, status). The block goes in front of the "Instantiation" banner;
    the file's own line ends are kept. Installing twice changes nothing."""
    nl = "\r\n" if "\r\n" in src else "\n"
    lines = src.replace("\r\n", "\n").split("\n")
    body = block.replace("\r\n", "\n").strip("\n").split("\n")
    if V2_MARK in lines:
        i = lines.index(V2_MARK) - 1
        if lines[i:i + len(body)] != body:
            raise Stop("src\\techqa_templates.py holds another T4c2 block; send it to Claude")
        return src, "already installed"
    if any(".v2\"" in ln for ln in lines):
        raise Stop("src\\techqa_templates.py already names a .v2 template")
    at = [i for i, ln in enumerate(lines) if ln == V2_BEFORE]
    if len(at) != 1 or not lines[at[0] - 1].startswith("# ====="):
        raise Stop('the "# Instantiation" banner was not found once in src\\techqa_templates.py')
    cut = at[0] - 1
    new = lines[:cut] + body + ["", ""] + lines[cut:]
    return nl.join(new), "installed"


def run_install(paths: Optional[Paths] = None, target: Optional[Path] = None) -> int:
    paths = paths or Paths()
    target = target or REPO_ROOT / "src" / "techqa_templates.py"
    block = paths._d(V2_BLOCK)
    try:
        if not block.is_file():
            raise Stop(f"{block} is missing")
        if code_digest(block) != V2_DIGEST:
            raise Stop(f"{block.name} is not the file Claude sent")
        src = target.read_bytes().decode("utf-8")
        new, status = install_text(src, block.read_bytes().decode("utf-8"))
        if status == "installed":
            backup = target.with_name(target.name + ".before_t4c2")
            if not backup.exists():
                backup.write_bytes(src.encode("utf-8"))
            t4c.write_atomic(target, new.encode("utf-8"))
        importlib.reload(tt)
        n = len(tt.REGISTRY)
        print(f"  {status}: src\\techqa_templates.py holds {n} templates ({TEMPLATES} expected)")
        return 0 if n == TEMPLATES else 1
    except Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2


# ===========================================================================
# --build
# ===========================================================================

def run_build(paths: Optional[Paths] = None, ext=None, pins=None, code=None,
              fixed_pin: Optional[str] = None, counts=None) -> int:
    paths = paths or Paths()
    fixed_pin = FIXED_SHA256 if fixed_pin is None else fixed_pin
    counts = counts or (N_DECISIONS, N_FIX, N_KEEP, N_DROP, N_AFTER, TEMPLATES)
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T4c2: adjudication, round 2 - the build")
    say("=" * 78)
    try:
        fails: "OrderedDict[str, List[str]]" = OrderedDict((f"L{i}", []) for i in range(1, 7))
        fails["L1"] = lock_inputs(paths, pins, code)
        if len(tt.REGISTRY) != counts[5]:
            fails["L1"].append(f"src\\techqa_templates.py holds {len(tt.REGISTRY)} templates, "
                               f"{counts[5]} expected - the six .v2 templates of "
                               f"t4c2_templates_v2.py are installed first: python scripts\\stepT4c2_adjudicate.py --install")
        inputs = t4a2.read_inputs(t4a2.Paths(techqa_dir=paths.techqa_dir,
                                             out_dir=paths.out_dir))
        fails["L1"] += inputs.fails
        batch = OrderedDict((it["qid"], it) for it in inputs.round2)
        header, decisions = read_spec(paths.spec)
        want = t4c.adjudicated(read_jsonl(paths.flags), read_jsonl(paths.dis))
        fails["L2"] = lock_coverage(header, decisions, want, batch)
        n = Counter(d.get("outcome") for d in decisions)
        if (len(decisions), n["fix"], n["keep"], n["drop"]) != tuple(counts[:4]):
            fails["L2"].append(f"{len(decisions)} decisions ({dict(n)}), expected "
                               f"{counts[0]}: {counts[1]} fix, {counts[2]} keep, {counts[3]} drop")
        before_now = read_jsonl(paths.registry)
        before = strip(before_now)
        taken = ({r["qid"] for r in before} | {it["qid"] for it in inputs.v1})
        fixed, fails["L3"] = build_fixed(decisions, batch, sorted(taken))
        v1_after = after(inputs.v1, decisions, fixed)
        if len(v1_after) != counts[4]:
            fails["L3"].append(f"v1.0 after T4c2 holds {len(v1_after)} items, {counts[4]} expected")
        ran_l4 = not any(fails.values())
        if ran_l4:
            if ext is None:
                run_flags = t4c.t4a_flagger(t4a, t4c.Paths(techqa_dir=paths.techqa_dir,
                                                           out_dir=paths.out_dir))
            else:
                run_flags = t4c.t4a_flagger(t4a, None, ext=ext)
            fails["L4"] = lock_checks(v1_after, decisions, read_jsonl(paths.round1), run_flags)
        reg_after = registry_after(before, decisions, fixed)
        if t4c.canon_bytes(strip(reg_after)) != t4c.canon_bytes(before):
            fails["L5"].append("without T4c2's rows and marks the registry is not what it was")
        new_rows = sorted(set(r["qid"] for r in reg_after) - set(r["qid"] for r in before))
        if new_rows != sorted(it["qid"] for it in fixed):
            fails["L5"].append("the registry's new rows are not exactly the fixed items")
        fixed_b = items_bytes(fixed)
        again, _ = build_fixed(decisions, batch, sorted(taken))
        if items_bytes(again) != fixed_b:
            fails["L6"].append("two builds of the fixed items differ")
        digest = hashlib.sha256(fixed_b).hexdigest()
        if fixed_pin not in ("PIN_FIXED", digest):
            fails["L6"].append(f"the fixed items have sha256 {digest[:16]}..., Claude's sandbox "
                               f"built {fixed_pin[:16]}...")

        say(f"  decisions : {len(decisions)} - {n['keep']} keep, {n['fix']} fix, {n['drop']} drop")
        kinds = Counter((d["outcome"], t4c.kind_of(batch[d["qid"]])) for d in decisions
                        if d.get("qid") in batch)
        for (outcome, kind), k in sorted(kinds.items()):
            say(f"    {outcome:5s} {kind:9s} {k}")
        say("  by item (qid, outcome, new qid):")
        for d in decisions:
            new = (d.get("fix") or {}).get("new_qid") or ""
            src = ",".join(sorted({s[1] for s in d.get("sources", [])}))
            say(f"    {d['qid']:<12} {d['outcome']:<5} {new:<12} {src}")
        say(f"  v1.0 after T4c2: {len(v1_after)} items; forced into T5's sample: "
            f"{sum(1 for d in decisions if d.get('t5_forced'))} keeps")
        say("")
        say("  LOCKS")
        names = ("inputs", "coverage", "fixed items", "checks", "registry", "reproduce")
        for k, name in zip(fails, names):
            skipped = k == "L4" and not ran_l4
            say(f"    {k} {name:<12} "
                f"{'not run' if skipped else 'PASS' if not fails[k] else 'FAIL'}")
            for m in fails[k][:12]:
                say(f"         {m}")
            if len(fails[k]) > 12:
                say(f"         ... and {len(fails[k]) - 12} more")
        if any(fails.values()):
            say("")
            say("  STATUS: FAIL - nothing was written; send this report to Claude.")
            save_report(paths.build_report)
            return 1
        dec_b = t4c.canon_bytes(decisions)
        reg_b = t4c.canon_bytes(reg_after)
        status = "unchanged"
        for path, data in ((paths.fixed, fixed_b), (paths.decisions, dec_b),
                           (paths.fixed_manifest,
                            f"{digest}  data/techqa/drafts/{paths.fixed.name}\n".encode())):
            if path.is_file():
                if path.read_bytes() != data:
                    raise Stop(f"{path.name} exists with other content")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                t4c.write_atomic(path, data)
                status = "written"
        if t4c.canon_bytes(before_now) != reg_b:
            t4c.write_atomic(paths.registry, reg_b)
        say("")
        say(f"  STATUS: PASS ({status})")
        say(f"    fixed items : {paths.fixed.name}  sha256 {digest}")
        say(f"    registry    : {len(reg_after)} qids ({len(fixed)} added, "
            f"{n['fix'] + n['drop']} retired)")
        say("  NEXT")
        say("    modal run --detach scripts\\stepT4c2_adjudicate.py")
        say("  (A6: this report prints no question and no answer.)")
        say("=" * 78)
        save_report(paths.build_report)
        return 0
    except (Stop, t4a2.Stop, t4c.Stop) as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.build_report)
        return 2


# ===========================================================================
# The verifier on the fixed items
# ===========================================================================

def load_fixed(paths: Paths) -> List[dict]:
    if not paths.fixed.is_file() or not paths.fixed_manifest.is_file():
        raise Stop("the build has not run: t4c2_fixed.jsonl is missing")
    if file_sha(paths.fixed) not in paths.fixed_manifest.read_text(encoding="utf-8").split():
        raise Stop("t4c2_fixed.jsonl does not match its manifest")
    return read_jsonl(paths.fixed)


def finish(paths: Paths) -> int:
    fixed = load_fixed(paths)
    lines = read_jsonl(paths.raw)
    header, raw = lines[0], lines[1:]
    reqs = t4b.build_requests(t4b.select_items(fixed))
    res = t4b.analyse(fixed, reqs, header, raw, [])
    code = t4b.report(res, header, paths, 0)
    text = paths.report.read_text(encoding="utf-8").replace(
        "step T4b: the independent verifier",
        "step T4c2: the independent verifier on the fixed items", 1).replace(
        "go to T4c.", "go back to Claude.", 1)
    paths.report.write_text(text, encoding="utf-8")
    if code != 0:
        return code
    vb, db = t4b.jsonl_bytes(res.rows), t4b.jsonl_bytes(res.disagreements)
    for path, data in ((paths.verify, vb), (paths.disagreements, db), (paths.manifest, "".join(
            f"{t4b.sha256_bytes(b)}  data/techqa/checks/{p.name}\n"
            for p, b in ((paths.raw, paths.raw.read_bytes()), (paths.verify, vb),
                         (paths.disagreements, db))).encode("utf-8"))):
        if path.is_file() and path.read_bytes() != data:
            print(f"  STOPPED - {path.name} exists with other content")
            return 2
        t4b.write_atomic(path, data)
    print(f"  {len(fixed) - len(res.disagreements)} of {len(fixed)} fixed items agree with the "
          f"verifier; {len(res.disagreements)} disagree")
    return 0


def run_remote(gpu: str = "", paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    try:
        fixed = load_fixed(paths)
    except Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2
    if paths.raw.is_file():
        print(f"  {paths.raw.name} exists already: python scripts\\stepT4c2_adjudicate.py --analyse")
        return 2
    reqs = t4b.build_requests(t4b.select_items(fixed))
    digest = t4b.requests_digest(reqs)
    print(f"  {len(fixed)} fixed items -> {len(reqs)} requests (sha256 {digest[:16]}...)")
    print("  If this terminal loses its connection, the run goes on (--detach). Fetch it with:")
    print(f"    modal volume get {VOLUME_OUT} t4b_raw_{digest[:16]}.jsonl {paths.raw}")
    print("    python scripts\\stepT4c2_adjudicate.py --analyse")
    fn = generate.with_options(gpu=gpu) if gpu else generate
    out = fn.remote([{k: r[k] for k in ("id", "prompt", "max_tokens")} for r in reqs], digest, 0)
    t4b.write_atomic(paths.raw, t4b.raw_bytes(out["meta"], out["rows"]))
    print(f"  raw outputs saved: {paths.raw}")
    return finish(paths)


def run_analyse(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    if not paths.raw.is_file():
        print(f"  {paths.raw} is missing; run the verifier first.")
        return 2
    try:
        return finish(paths)
    except Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2


# ===========================================================================
# --test
# ===========================================================================

class _NoExt:
    sets: List = []

    @staticmethod
    def best(text):
        return None


class Tests(unittest.TestCase):

    def setUp(self):
        _echo[0] = False
        self.addCleanup(lambda: _echo.__setitem__(0, True))

    def _d(self, qid, outcome, sources, fix=None, domain="physics"):
        return OrderedDict([("kind", "decision"), ("qid", qid), ("domain", domain),
                            ("outcome", outcome), ("sources", sources),
                            ("reason", "a written reason of at least eight words, as required"),
                            ("t5_forced", outcome == "keep"), ("fix", fix)])

    def test_coverage(self):
        batch = {"phy_10001": {"domain": "physics"}, "phy_10002": {"domain": "physics"},
                 "phy_20001": {"domain": "physics"}}
        want = {"phy_10001": [["T4b", "judge.ambiguous", ""]]}
        ok = [self._d("phy_10001", "keep", want["phy_10001"])]
        self.assertEqual(lock_coverage({}, ok, want, batch), [])
        self.assertTrue(lock_coverage({}, [], want, batch))
        extra = ok + [self._d("phy_10002", "drop", [["audit", "x", "y"]])]
        self.assertTrue(any("nothing to adjudicate" in m
                            for m in lock_coverage({}, extra, want, batch)))
        self.assertEqual(lock_coverage({"audit": {"phy_10002": "why"}}, extra, want, batch), [])
        kept = ok + [self._d("phy_10002", "keep", [["audit", "x", "y"]])]
        self.assertTrue(lock_coverage({"audit": {"phy_10002": "why"}}, kept, want, batch))
        wrong = [self._d("phy_10001", "keep", [["T4b", "answer.mismatch", ""]])]
        self.assertTrue(any("other flags" in m for m in lock_coverage({}, wrong, want, batch)))

    def test_install_is_idempotent_and_keeps_line_ends(self):
        src = "a = 1\r\n\r\n\r\n# =====\r\n# Instantiation\r\n# =====\r\nb = 2\r\n"
        block = "# ====\n" + V2_MARK + "\n# ====\nx = 3\n"
        new, status = install_text(src, block)
        self.assertEqual(status, "installed")
        self.assertNotIn("\n", new.replace("\r\n", ""))
        self.assertLess(new.index("x = 3"), new.index("# Instantiation"))
        self.assertEqual(install_text(new, block), (new, "already installed"))
        with self.assertRaises(Stop):
            install_text(new, block.replace("x = 3", "x = 4"))
        with self.assertRaises(Stop):
            install_text("no banner\n", block)

    def test_next_free_by_series(self):
        taken = ["chem_10005", "chem_10181", "chem_20179", "cs_10003"]
        self.assertEqual(next_free(taken, "chem", 1), 10182)
        self.assertEqual(next_free(taken, "chem", 2), 20180)
        self.assertEqual(next_free(taken, "bio", 2), 20001)

    def test_registry_marks_and_strip(self):
        before = [{"qid": "phy_10001", "batch": "t7-batch1"},
                  {"qid": "phy_10002", "batch": "t3-batch1", "retired_by": "T4c",
                   "retired_on": "x", "retired_as": "drop", "replaced_by": None}]
        dec = [self._d("phy_10001", "fix", [], {"new_qid": "phy_10003"})]
        item = {"qid": "phy_10003", "question": "q", "gold_answers": ["a"],
                "source": {"kind": "grounded"},
                "generator": {"params": {"fixed_from": "phy_10001"}}, "checks": {}}
        rows = registry_after(before, dec, [item])
        self.assertEqual([r["qid"] for r in rows], ["phy_10001", "phy_10002", "phy_10003"])
        self.assertEqual(rows[0]["replaced_by"], "phy_10003")
        self.assertEqual(rows[2]["replaces"], "phy_10001")
        self.assertEqual(strip(rows), before)             # round 1's marks stay

    def test_after_replaces_in_place_and_drops(self):
        v1 = [{"qid": q} for q in ("a_1", "a_2", "a_3")]
        fixed = [{"qid": "a_9", "generator": {"params": {}}, "checks": {"fixed_from": "a_2"}}]
        dec = [{"qid": "a_2", "outcome": "fix"}, {"qid": "a_3", "outcome": "drop"}]
        self.assertEqual([it["qid"] for it in after(v1, dec, fixed)], ["a_1", "a_9"])

    def test_a_computed_fix_is_the_v2_at_the_same_seed(self):
        v2s = [tid for tid in tt.REGISTRY if tid.endswith(".v2")]
        self.assertEqual(len(v2s), 6, "the six .v2 templates are installed")
        tid = "cs.r0103_cpu_time.v1"
        seed = 986280045
        f1 = tt.instantiate(tid, seed)
        old = OrderedDict([
            ("qid", "cs_20081"), ("domain", "cs"), ("subdomain", "computer architecture"),
            ("question", f1["question"]), ("gold_answers", f1["gold_answers"]),
            ("answer_type", "number"), ("numeric_value", f1["numeric_value"]),
            ("unit", f1["unit"]), ("tolerance", f1["tolerance"]),
            ("source", OrderedDict([("kind", "computed"), ("title", f"TechQA template {tid}"),
                                    ("url", "u"), ("license", "CC BY-SA 4.0"),
                                    ("passage", None), ("revision", 1),
                                    ("accessed", "2026-11-12")])),
            ("generator", OrderedDict([("method", "template"), ("template_id", tid),
                                       ("seed", seed), ("params", f1["params"])])),
            ("checks", OrderedDict([("formula", "f"), ("accepted_draw", 1), ("seed_key", "k")])),
            ("verified_by_human", None)])
        dec = [self._d("cs_20081", "fix", [], {"new_qid": "cs_20002",
                                               "template_id": "cs.r0103_cpu_time.v2",
                                               "seed": seed, "expected_flags": []}, "cs")]
        fixed, fails = build_fixed(dec, {"cs_20081": old}, ["cs_20001"])
        self.assertEqual(fails, [])
        new = fixed[0]
        self.assertEqual(new["generator"]["params"], old["generator"]["params"])
        self.assertEqual(new["unit"], "s")
        self.assertIn("seconds", new["question"])
        self.assertEqual(fixed_from(new), "cs_20081")
        bad = [self._d("cs_20081", "fix", [], {"new_qid": "cs_20002",
                                               "template_id": "cs.r0142_effective_access_time.v2",
                                               "seed": seed, "expected_flags": []}, "cs")]
        self.assertTrue(build_fixed(bad, {"cs_20081": old}, ["cs_20001"])[1])

    def test_isotope_v2_abundances_sum_to_100(self):
        from decimal import Decimal
        for seed in range(40):
            p = tt.instantiate("chem.r0054_average_atomic_mass.v2", seed)["params"]
            self.assertEqual(Decimal(p["a1"]) + Decimal(p["a2"]), 100)

    def test_lock_checks_needs_every_flag_adjudicated(self):
        items = [{"qid": "a_1"}, {"qid": "a_2"}]
        dec = [self._d("a_1", "keep", [["T4a", "stable.time_word", "current"]])]
        run = lambda its: {"a_1": [["stable.time_word", "current"]]}
        self.assertEqual(lock_checks(items, dec, [], run), [])
        run2 = lambda its: {"a_1": [["stable.time_word", "current"]],
                            "a_2": [["leak.stem", "x"]]}
        self.assertTrue(lock_checks(items, dec, [], run2))
        self.assertTrue(lock_checks(items, [], [], run))
        self.assertEqual(lock_checks(items, [], dec, run), [], "round 1's keeps count")

    @unittest.skipIf(modal is None, "modal is not installed")
    def test_the_modal_app(self):
        self.assertIsInstance(generate, modal.Function)
        self.assertEqual(app.name, "techqa-t4c2")


def cli() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T4c2 - adjudication, round 2")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--install", action="store_true")
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    if args.test:
        return 0 if unittest.main(argv=[sys.argv[0], "-v"], exit=False
                                  ).result.wasSuccessful() else 1
    if args.install:
        return run_install()
    return run_build() if args.build else run_analyse()


if __name__ == "__main__":
    sys.exit(cli())
