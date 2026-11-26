#!/usr/bin/env python3
r"""
Phase T, step T7r - the revision of T7's grounded items after T5 round 2 (D43)
==============================================================================

    python scripts\stepT7r_revise.py --install     # the two .v2 templates
    python scripts\stepT7r_revise.py --test
    python scripts\stepT7r_revise.py --build       # apply Claude's 316 decisions
    modal run --detach scripts\stepT7r_revise.py   # the verifier on the fixed items
    python scripts\stepT7r_revise.py --analyse     # re-read a saved raw file

T5 round 2 failed its accuracy criterion (0.880 < 0.90; grounded 0.789). D43
(Ankur, 2026-11-17): revise T7's grounded items, run T4 again on what changes,
then check them in a round 3. Claude reviewed every grounded item of t4_batch2
that no human had seen (884) under rules G1-G4, and drafted D24's outcome for
each of round 2's 42 invalid items; the decisions are in
`data\techqa\drafts\t7r_spec.jsonl`. This script applies them. The rules G0-G5
are in claude/stepT7-composition.md, section 3q (D43), written before the review.

**A6 for round 3: the spec and the fixed items hold questions and answers.
Round 3 samples from them, so Ankur does not open them.** The reports print
qids, codes and counts.

What it reuses (code digests pinned): T4c2's `build_fixed` (the fixed item's
shape, `check_item`, the .v2 redraw at the item's own seed), `lock_checks`
(T4a's K1-K6 over v1.0, with every flag adjudicated), `finish` (T4b's analysis
of a verifier run); T4c's `t4a_flagger`, `kind_of`, `_sha`, `canon_bytes`.

THE LOCKS OF --build
--------------------
L1 inputs   every input on its pin; the templates registered (308)
L2 cover    each decision names a reviewed item (G0's third group), one of round
            2's 42 invalid items, or a sibling of a D24 template; every invalid
            item has a decision, and none is kept (D24); each decision is
            well-formed (forms add at least one new form; a reword changes the
            question; a template fix names the .v2 of the item's template)
L3 fixed    the fixed items: new qids, next free per domain and series in batch
            order; `check_item`; passage, type and domain unchanged
L4 checks   T4a's K1-K6 over v1.0 as it stands after T7r; every flag adjudicated
L5 registry 'T7r' retirement marks and rows of batch "t7r-fix1"; without them the
            registry is byte for byte what it was
L6 again    a second build gives the same bytes, equal to the sandbox's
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
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts", Path("/root")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import stepT4b_openbook_verify as t4b                                 # noqa: E402

try:
    from src import config, techqa                                   # noqa: E402
    from src import techqa_templates as tt                           # noqa: E402
    import stepT4a_auto_checks as t4a                                # noqa: E402
    t4c = importlib.import_module("stepT4c_adjudicate")
    t4c2 = importlib.import_module("stepT4c2_adjudicate")
    LOCAL = True
except ImportError:                                                  # pragma: no cover
    LOCAL = False
try:
    import modal
except ImportError:                                                  # pragma: no cover
    modal = None

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                             # pragma: no cover
        pass

CODE_PINS = {
    "stepT4b_openbook_verify.py": "576d4f46ea445bcfa26987e64cc1f79843fa187a7308fdef717abbc8bc4adcb2",
    "stepT4c_adjudicate.py": "2732d0a011f163e48b5dba23696c6ebc8b2b0380965653d543e9507ccc0412e1",
    "stepT4c2_adjudicate.py": "768dda9aa3868852e9429fb427a3193bdf48afe707f2cb9c8e2a19f43f9055e7",
    "stepT4a_auto_checks.py": "f6166990794b3557b5630ebf430c2879aef07d09964d6f229ab1573a29e3eb07",
}
FILE_PINS = OrderedDict([
    ("t7r_spec.jsonl", "a213146aebdf86fa2b1f10dd8b0b6f69c7d09d25a377b1e835e4187eb013f113"),
    ("t4_batch2.jsonl", "f4bd33a623bc8bc40a963767d21923ef3d6154e72f54227276c9da7f41bf0adf"),
    ("t4_batch1.jsonl", "f2269ba9b1596ca0b4695deb2056652fde34fc37f145805c2d1a2395e0f9aad1"),
    ("t5r2_items.jsonl", "8682be19defe7e1413df619b010eca8685e60c5e9dfc27bc97f74b3cf673b191"),
    ("t5d_outcomes.jsonl", "df23ae092bcdeefe6d42f11415b20aa03e6830338ac42162830138d37a549894"),
    ("t4c_decisions.jsonl", "714bf184e29ae9b7da696d30e3197099d16163e805ced988718b2cdec37f7b60"),
    ("t4c2_decisions.jsonl", "2507face98420a755cdafb3ac0bd3b53f68b87d9f1af1451044632ae44e84b02"),
    ("qid_registry.jsonl", "1d4001d9e99f75bb721493fdfcb05342085127be064056dd8614810f9fbd9fb1"),
])
FIXED_SHA256 = "1539b419a8f7a10ff2714daf3762a83225c5efada1fa53cfa77ee3f83cadad23"
SPEC_FORMAT = "techqa-t7r/1"
FIX_BATCH = "t7r-fix1"
DATE = "2026-11-17"
RETIRED_BY = "T7r"
RETIRE_KEYS = ("retired_on", "retired_by", "retired_as", "replaced_by")
TEMPLATES = 308
ACTIONS = ("forms", "reword", "template", "drop")
GROUPS = ("review", "d24", "sibling")
VOLUME_OUT = "techqa-t4b-out"

V2_BLOCK = "t7r_templates_v2.py"
V2_DIGEST = "3e013165452e5dbaee71abd07ea230c9aafd15d7c5ded229371d9a5cd23daab4"
V2_MARK = "# T7r - corrected versions of two T7 templates (2026-11-17)"
V2_BEFORE = "# Instantiation"

_lines: List[str] = []
_echo = [True]


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


def save_report(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    if _echo[0]:
        print(f"\nSaved to {path}")


class Stop(RuntimeError):
    """The run cannot go on; nothing was written."""


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n")).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ===========================================================================
# The verifier (T4b's own _generate, in T4b's image, as T4b2 and T4c2)
# ===========================================================================

if modal is not None:
    app = modal.App("techqa-t7r")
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
        import stepT4b_openbook_verify as verifier
        return verifier._generate(requests, requests_sha256, limit)

    @app.local_entrypoint()
    def main(gpu: str = "") -> None:
        sys.exit(run_remote(gpu=gpu))


# ===========================================================================
# Paths
# ===========================================================================

if LOCAL:
    class Paths(t4c2.Paths):
        spec = property(lambda s: s._d("t7r_spec.jsonl"))
        fixed = property(lambda s: s._d("t7r_fixed.jsonl"))
        fixed_manifest = property(lambda s: s._d("t7r_fixed.sha256"))
        decisions = property(lambda s: s._c("t7r_decisions.jsonl"))
        raw = property(lambda s: s._c("t7r_raw.jsonl"))
        verify = property(lambda s: s._c("t7r_verify.jsonl"))
        disagreements = property(lambda s: s._c("t7r_disagreements.jsonl"))
        manifest = property(lambda s: s._c("t7r_verify.sha256"))
        build_report = property(lambda s: s.out_dir / "stepT7r_build.txt")
        report = property(lambda s: s.out_dir / "stepT7r_verify.txt")
        batch2 = property(lambda s: s._d("t4_batch2.jsonl"))
        batch1 = property(lambda s: s._d("t4_batch1.jsonl"))
        r2items = property(lambda s: s._c("t5r2_items.jsonl"))
        t5d = property(lambda s: s.techqa_dir / "human" / "t5d" / "t5d_outcomes.jsonl")
        t4c_dec = property(lambda s: s._c("t4c_decisions.jsonl"))
        t4c2_dec = property(lambda s: s._c("t4c2_decisions.jsonl"))

        def pinned(self) -> "OrderedDict[str, Path]":
            return OrderedDict([
                ("t7r_spec.jsonl", self.spec), ("t4_batch2.jsonl", self.batch2),
                ("t4_batch1.jsonl", self.batch1), ("t5r2_items.jsonl", self.r2items),
                ("t5d_outcomes.jsonl", self.t5d), ("t4c_decisions.jsonl", self.t4c_dec),
                ("t4c2_decisions.jsonl", self.t4c2_dec), ("qid_registry.jsonl", self.registry)])


# ===========================================================================
# --install
# ===========================================================================

def install_text(src: str, block: str) -> Tuple[str, str]:
    nl = "\r\n" if "\r\n" in src else "\n"
    lines = src.replace("\r\n", "\n").split("\n")
    body = block.replace("\r\n", "\n").strip("\n").split("\n")
    if V2_MARK in lines:
        i = lines.index(V2_MARK) - 1
        if lines[i:i + len(body)] != body:
            raise Stop("src\\techqa_templates.py holds another T7r block; send it to Claude")
        return src, "already installed"
    at = [i for i, ln in enumerate(lines) if ln == V2_BEFORE]
    if len(at) != 1 or not lines[at[0] - 1].startswith("# ====="):
        raise Stop('the "# Instantiation" banner was not found once in src\\techqa_templates.py')
    cut = at[0] - 1
    return nl.join(lines[:cut] + body + ["", ""] + lines[cut:]), "installed"


def run_install(paths=None, target: Optional[Path] = None) -> int:
    paths = paths or Paths()
    target = target or REPO_ROOT / "src" / "techqa_templates.py"
    block = paths._d(V2_BLOCK)
    try:
        if not block.is_file():
            raise Stop(f"{block} is missing")
        if V2_DIGEST != "PIN_V2" and code_digest(block) != V2_DIGEST:
            raise Stop(f"{block.name} is not the file Claude sent")
        src = target.read_bytes().decode("utf-8")
        new, status = install_text(src, block.read_bytes().decode("utf-8"))
        if status == "installed":
            backup = target.with_name(target.name + ".before_t7r")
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
# The decisions
# ===========================================================================

def norm(s: str) -> str:
    return " ".join(s.lower().split())


def lock_cover(head: dict, rows: Sequence[dict], batch: Dict[str, dict],
               review: Sequence[str], d24: Sequence[str]) -> List[str]:
    fails = []
    got = [r.get("qid") for r in rows]
    for q, n in Counter(got).items():
        if n > 1:
            fails.append(f"{q}: {n} decisions")
    review_s, d24_s = set(review), set(d24)
    d24_templates = {batch[q]["generator"]["template_id"] for q in d24
                     if q in batch and t4c.kind_of(batch[q]) == "computed"}
    for q in d24:
        if q not in got:
            fails.append(f"{q}: marked invalid in round 2, but no decision (D24)")
    if head.get("review_population") != len(review) or sorted(head.get("d24_items", [])) != sorted(d24):
        fails.append("the spec's header does not describe these inputs")
    for r in rows:
        q, g, a = r.get("qid"), r.get("group"), r.get("action")
        it = batch.get(q)
        if it is None:
            fails.append(f"{q}: not an item of t4_batch2")
            continue
        if g not in GROUPS or a not in ACTIONS:
            fails.append(f"{q}: group {g!r}, action {a!r}")
            continue
        if g == "review" and q not in review_s:
            fails.append(f"{q}: a review decision for an item a human already saw, or not grounded")
        if g == "d24" and q not in d24_s:
            fails.append(f"{q}: a D24 decision for an item round 2 did not mark invalid")
        if g == "sibling" and (q in d24_s or t4c.kind_of(it) != "computed"
                               or it["generator"]["template_id"] not in d24_templates):
            fails.append(f"{q}: not a sibling of a D24 template")
        if r.get("domain") != it["domain"]:
            fails.append(f"{q}: domain {r.get('domain')!r}")
        if not isinstance(r.get("reason"), str) or len(r["reason"].split()) < 4:
            fails.append(f"{q}: no written reason")
        kind = t4c.kind_of(it)
        if a in ("forms", "reword") and kind != "grounded":
            fails.append(f"{q}: {a} applies to grounded items")
        if a == "template" and kind != "computed":
            fails.append(f"{q}: a template fix applies to computed items")
        if a == "forms":
            have = {norm(x) for x in it["gold_answers"]}
            new = [f for f in r.get("add_forms") or [] if norm(f) not in have]
            if not new:
                fails.append(f"{q}: the forms add nothing")
        if a == "reword" and (not r.get("question") or r["question"] == it["question"]):
            fails.append(f"{q}: the reword does not change the question")
        if a == "template":
            v1 = it["generator"]["template_id"]
            if not (v1.endswith(".v1") and r.get("template_id") == v1[:-3] + ".v2"):
                fails.append(f"{q}: {r.get('template_id')} is not the .v2 of {v1}")
    return fails


def to_t4c2(rows: Sequence[dict], batch: Dict[str, dict], taken: Sequence[str]) -> List[dict]:
    """T4c2-shaped decisions; the new qids are the next free, in batch order."""
    order = {q: i for i, q in enumerate(batch)}
    nxt: Dict[Tuple[str, int], int] = {}
    out = []
    for r in sorted(rows, key=lambda r: order.get(r["qid"], 10 ** 9)):
        it = batch[r["qid"]]
        d = OrderedDict([("kind", "decision"), ("qid", r["qid"]), ("domain", it["domain"]),
                         ("group", r["group"]), ("action", r["action"]),
                         ("outcome", "drop" if r["action"] == "drop" else "fix"),
                         ("sources", [["T7r", r["group"], r["action"]]]),
                         ("reason", r["reason"]), ("fix", None)])
        if r["action"] != "drop":
            prefix = techqa.PREFIX[it["domain"]]
            series = 1 if t4c.kind_of(it) == "grounded" else 2
            n = nxt.get((prefix, series)) or t4c2.next_free(taken, prefix, series)
            nxt[(prefix, series)] = n + 1
            fix = OrderedDict([("new_qid", f"{prefix}_{n:05d}"), ("expected_flags", [])])
            if r["action"] == "forms":
                have = {norm(x) for x in it["gold_answers"]}
                add = []
                for f in r["add_forms"]:
                    if norm(f) not in have:
                        have.add(norm(f))
                        add.append(f)
                fix["gold_answers"] = list(it["gold_answers"]) + add
            elif r["action"] == "reword":
                fix["question"] = r["question"]
                if r.get("gold_answers"):
                    fix["gold_answers"] = list(r["gold_answers"])
            else:
                fix["template_id"] = r["template_id"]
                fix["seed"] = it["generator"]["seed"]
            d["fix"] = fix
        out.append(d)
    return out


def build_fixed(decisions: Sequence[dict], batch: Dict[str, dict], taken: Sequence[str]
                ) -> Tuple[List[dict], List[str]]:
    """T4c2's build_fixed with T7r's batch name and date; the rule label is T7r's."""
    saved = (t4c2.FIX_BATCH, t4c2.DATE)
    t4c2.FIX_BATCH, t4c2.DATE = FIX_BATCH, DATE
    try:
        fixed, fails = t4c2.build_fixed(decisions, batch, taken)
    finally:
        t4c2.FIX_BATCH, t4c2.DATE = saved
    for it in fixed:
        if "t4c2_rules" in it["checks"]:
            it["checks"] = OrderedDict(("t7r_rules" if k == "t4c2_rules" else k, v)
                                       for k, v in it["checks"].items())
    return fixed, fails


def strip(rows: Sequence[dict]) -> List[dict]:
    out = []
    for r in rows:
        if r.get("batch") == FIX_BATCH:
            continue
        if r.get("retired_by") == RETIRED_BY:
            r = {k: v for k, v in r.items() if k not in RETIRE_KEYS}
        out.append(r)
    return out


def registry_after(before: Sequence[dict], decisions: Sequence[dict],
                   fixed: Sequence[dict]) -> List[dict]:
    rows = {r["qid"]: dict(r) for r in before}
    for d in decisions:
        if d["qid"] in rows:
            rows[d["qid"]].update([
                ("retired_on", DATE), ("retired_by", RETIRED_BY), ("retired_as", d["outcome"]),
                ("replaced_by", d["fix"]["new_qid"] if d["outcome"] == "fix" else None)])
    for it in fixed:
        rows[it["qid"]] = {"format": "techqa-qid/1", "qid": it["qid"], "kind": t4c.kind_of(it),
                           "batch": FIX_BATCH, "question_sha256": t4c._sha(it["question"]),
                           "gold_sha256": t4c._sha(it["gold_answers"]), "first_built": DATE,
                           "replaces": t4c2.fixed_from(it)}
    return [rows[q] for q in sorted(rows)]


def items_bytes(items: Sequence[dict]) -> bytes:
    return "".join(techqa.dumps(it) + "\n" for it in items).encode("utf-8")


# ===========================================================================
# --build
# ===========================================================================

def run_build(paths=None, ext=None, pins=None, fixed_pin: Optional[str] = None) -> int:
    paths = paths or Paths()
    pins = FILE_PINS if pins is None else pins
    fixed_pin = FIXED_SHA256 if fixed_pin is None else fixed_pin
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T7r: the revision of T7's grounded items (D43) - build")
    say("=" * 78)
    try:
        fails: "OrderedDict[str, List[str]]" = OrderedDict((f"L{i}", []) for i in range(1, 7))
        for name, pin in CODE_PINS.items():
            if code_digest(REPO_ROOT / "scripts" / name) != pin:
                fails["L1"].append(f"{name}: not the pinned script")
        for name, p in paths.pinned().items():
            if not p.is_file():
                raise Stop(f"{p} is missing")
            got = (hashlib.sha256(t4c.canon_bytes(strip(read_jsonl(p)))).hexdigest()
                   if name == "qid_registry.jsonl" else file_sha(p))   # T7r's own rows aside
            if pins.get(name) is not None and got != pins[name]:
                fails["L1"].append(f"{name}: sha256 {got[:16]}..., pinned {pins[name][:16]}...")
        if len(tt.REGISTRY) != TEMPLATES:
            fails["L1"].append(f"src\\techqa_templates.py holds {len(tt.REGISTRY)} templates, "
                               f"{TEMPLATES} expected - run --install first")
        spec = read_jsonl(paths.spec)
        if not spec or spec[0].get("format") != SPEC_FORMAT:
            raise Stop("t7r_spec.jsonl has no techqa-t7r/1 header")
        head, rows = spec[0], spec[1:]
        batch = OrderedDict((it["qid"], it) for it in read_jsonl(paths.batch2))
        r2 = read_jsonl(paths.r2items)[1:]
        seen = {x["qid"] for x in r2}
        review = [q for q, it in batch.items() if t4c.kind_of(it) == "grounded" and q not in seen]
        d24 = [x["qid"] for x in r2 if x["status"] == "invalid"]
        fails["L2"] = lock_cover(head, rows, batch, review, d24)
        t5d_old = {r["qid"] for r in read_jsonl(paths.t5d) if r.get("outcome") == "fix"}
        v1 = [it for it in read_jsonl(paths.batch1) if it["qid"] not in t5d_old] + list(batch.values())
        before_now = read_jsonl(paths.registry)
        before = strip(before_now)
        taken = sorted({r["qid"] for r in before} | {it["qid"] for it in v1})
        decisions = to_t4c2(rows, batch, taken) if not fails["L2"] else []
        fixed, fails["L3"] = build_fixed(decisions, batch, taken)
        v1_after = t4c2.after(v1, decisions, fixed)
        ran_l4 = not any(fails.values())
        if ran_l4:
            run_flags = (t4c.t4a_flagger(t4a, t4c.Paths(techqa_dir=paths.techqa_dir,
                                                         out_dir=paths.out_dir))
                         if ext is None else t4c.t4a_flagger(t4a, None, ext=ext))
            allowed = [d for d in read_jsonl(paths.t4c2_dec)] + list(decisions)
            fails["L4"] = t4c2.lock_checks(v1_after, allowed, read_jsonl(paths.t4c_dec), run_flags)
        reg_after = registry_after(before, decisions, fixed)
        if t4c.canon_bytes(strip(reg_after)) != t4c.canon_bytes(before):
            fails["L5"].append("without T7r's rows and marks the registry is not what it was")
        fixed_b = items_bytes(fixed)
        again, _ = build_fixed(to_t4c2(rows, batch, taken) if decisions else [], batch, taken)
        if items_bytes(again) != fixed_b:
            fails["L6"].append("two builds of the fixed items differ")
        digest = hashlib.sha256(fixed_b).hexdigest()
        if fixed_pin not in ("PIN_FIXED", digest):
            fails["L6"].append(f"the fixed items have sha256 {digest[:16]}..., Claude's sandbox "
                               f"built {fixed_pin[:16]}...")

        n = Counter((d["group"], d["action"]) for d in decisions)
        say(f"  reviewed (G0, no human had seen them): {len(review)} grounded items")
        say(f"    kept unchanged {len(review) - sum(v for (g, _), v in n.items() if g == 'review')}"
            f", forms {n[('review', 'forms')]}, reworded {n[('review', 'reword')]}, "
            f"dropped {n[('review', 'drop')]}")
        say(f"  D24, round 2's invalid items: {len(d24)} - forms {n[('d24', 'forms')]}, "
            f"reworded {n[('d24', 'reword')]}, template {n[('d24', 'template')]}, "
            f"dropped {n[('d24', 'drop')]}; their template siblings {n[('sibling', 'template')]}")
        say(f"  fixed items: {len(fixed)} (new qids); dropped: "
            f"{sum(1 for d in decisions if d['outcome'] == 'drop')}")
        by_dom = Counter((it["domain"], t4c.kind_of(it)) for it in v1_after)
        say(f"  v1.0 after T7r: {len(v1_after)} items")
        for dom in techqa.DOMAINS:
            say(f"    {dom:<12} grounded {by_dom[(dom, 'grounded')]:4d}  computed "
                f"{by_dom[(dom, 'computed')]:4d}  executed {by_dom[(dom, 'executed')]:4d}")
        say("")
        say("  LOCKS")
        for k, name in zip(fails, ("inputs", "cover", "fixed", "checks", "registry", "again")):
            state = "not run" if k == "L4" and not ran_l4 else ("PASS" if not fails[k] else "FAIL")
            say(f"    {k} {name:<9} {state}")
            for m in fails[k][:12]:
                say(f"         {m}")
            if len(fails[k]) > 12:
                say(f"         ... and {len(fails[k]) - 12} more")
        if any(fails.values()):
            say("")
            say("  STATUS: FAIL - nothing was written; send this report to Claude.")
            save_report(paths.build_report)
            return 1
        for path, data in ((paths.fixed, fixed_b), (paths.decisions, t4c.canon_bytes(decisions)),
                           (paths.fixed_manifest,
                            f"{digest}  data/techqa/drafts/{paths.fixed.name}\n".encode())):
            if path.is_file() and path.read_bytes() != data:
                raise Stop(f"{path.name} exists with other content")
            if not path.is_file():
                t4c.write_atomic(path, data)
        reg_b = t4c.canon_bytes(reg_after)
        if t4c.canon_bytes(before_now) != reg_b:
            t4c.write_atomic(paths.registry, reg_b)
        say("")
        say("  STATUS: PASS")
        say(f"    fixed items : {paths.fixed.name}  sha256 {digest}")
        say(f"    registry    : {len(reg_after)} qids ({len(fixed)} added, "
            f"{len(decisions)} retired)")
        say("  NEXT")
        say("    modal run --detach scripts\\stepT7r_revise.py")
        say("  (A6 for round 3: this report prints no question and no answer.)")
        say("=" * 78)
        save_report(paths.build_report)
        return 0
    except (Stop, t4c2.Stop, t4c.Stop) as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.build_report)
        return 2


# ===========================================================================
# The verifier run
# ===========================================================================

def finish(paths) -> int:
    code = t4c2.finish(paths)
    if paths.report.is_file():
        paths.report.write_text(paths.report.read_text(encoding="utf-8").replace(
            "step T4c2", "step T7r"), encoding="utf-8")
    return code


def run_remote(gpu: str = "", paths=None) -> int:
    paths = paths or Paths()
    try:
        fixed = t4c2.load_fixed(paths)
    except t4c2.Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2
    if paths.raw.is_file():
        print(f"  {paths.raw.name} exists already: python scripts\\stepT7r_revise.py --analyse")
        return 2
    reqs = t4b.build_requests(t4b.select_items(fixed))
    digest = t4b.requests_digest(reqs)
    print(f"  {len(fixed)} fixed items -> {len(reqs)} requests (sha256 {digest[:16]}...)")
    print("  If this terminal loses its connection, the run goes on (--detach). Fetch it with:")
    print(f"    modal volume get {VOLUME_OUT} t4b_raw_{digest[:16]}.jsonl {paths.raw}")
    print("    python scripts\\stepT7r_revise.py --analyse")
    fn = generate.with_options(gpu=gpu) if gpu else generate
    out = fn.remote([{k: r[k] for k in ("id", "prompt", "max_tokens")} for r in reqs], digest, 0)
    t4b.write_atomic(paths.raw, t4b.raw_bytes(out["meta"], out["rows"]))
    print(f"  raw outputs saved: {paths.raw}")
    return finish(paths)


def run_analyse(paths=None) -> int:
    paths = paths or Paths()
    if not paths.raw.is_file():
        print(f"  {paths.raw} is missing; run the verifier first.")
        return 2
    try:
        return finish(paths)
    except t4c2.Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2


# ===========================================================================
# Tests
# ===========================================================================

def _g(qid, golds=("alpha",), question="Which thing is alpha?"):
    return {"qid": qid, "domain": "physics", "question": question, "gold_answers": list(golds),
            "source": {"kind": "grounded"}, "generator": {"params": {"type": "fact"}}}


class Tests(unittest.TestCase):

    def setUp(self):
        _echo[0] = False
        self.addCleanup(lambda: _echo.__setitem__(0, True))

    def test_cover(self):
        batch = {"phy_10001": dict(_g("phy_10001")), "phy_10002": dict(_g("phy_10002"))}
        rows = [{"qid": "phy_10001", "domain": "physics", "group": "review", "action": "forms",
                 "add_forms": ["Alpha", "beta"], "reason": "G1: usual forms were missing"}]
        head = {"review_population": 1, "d24_items": ["phy_10002"]}
        fails = lock_cover(head, rows, batch, ["phy_10001"], ["phy_10002"])
        self.assertTrue(any("no decision (D24)" in m for m in fails))
        rows.append({"qid": "phy_10002", "domain": "physics", "group": "d24", "action": "drop",
                     "reason": "M: two answers fit equally"})
        self.assertEqual(lock_cover(head, rows, batch, ["phy_10001"], ["phy_10002"]), [])
        rows[0]["add_forms"] = ["ALPHA"]
        self.assertTrue(any("add nothing" in m for m in
                            lock_cover(head, rows, batch, ["phy_10001"], ["phy_10002"])))
        rows[0]["group"] = "d24"
        self.assertTrue(lock_cover(head, rows, batch, ["phy_10001"], ["phy_10002"]))

    def test_to_t4c2_numbers_and_forms(self):
        batch = OrderedDict([("phy_10001", _g("phy_10001")), ("phy_10002", _g("phy_10002")),
                             ("phy_10003", _g("phy_10003"))])
        rows = [{"qid": "phy_10003", "group": "review", "action": "forms",
                 "add_forms": ["beta", "Beta", "alpha"], "reason": "x"},
                {"qid": "phy_10001", "group": "review", "action": "drop", "reason": "x"},
                {"qid": "phy_10002", "group": "review", "action": "reword",
                 "question": "Q2?", "gold_answers": None, "reason": "x"}]
        d = to_t4c2(rows, batch, ["phy_10001", "phy_10002", "phy_10003", "phy_10099"])
        self.assertEqual([x["qid"] for x in d], ["phy_10001", "phy_10002", "phy_10003"])
        self.assertIsNone(d[0]["fix"])
        self.assertEqual(d[1]["fix"]["new_qid"], "phy_10100")
        self.assertEqual(d[2]["fix"]["new_qid"], "phy_10101")
        self.assertEqual(d[2]["fix"]["gold_answers"], ["alpha", "beta"])
        self.assertNotIn("gold_answers", d[1]["fix"])

    def test_registry(self):
        before = [{"qid": "phy_10001", "batch": "t7-batch1"},
                  {"qid": "phy_10002", "batch": "t7-batch1", "retired_by": "T4c2",
                   "retired_on": "x", "retired_as": "drop", "replaced_by": None}]
        dec = [{"qid": "phy_10001", "outcome": "fix", "fix": {"new_qid": "phy_10003"}}]
        it = dict(_g("phy_10003"), checks={}, generator={"params": {"fixed_from": "phy_10001"}})
        rows = registry_after(before, dec, [it])
        self.assertEqual(rows[0]["retired_by"], "T7r")
        self.assertEqual(rows[2]["replaces"], "phy_10001")
        self.assertEqual(strip(rows), before)

    def test_install(self):
        src = "a\n\n\n# =====\n# Instantiation\n# =====\nb\n"
        block = "# ====\n" + V2_MARK + "\n# ====\nx = 1\n"
        new, st = install_text(src, block)
        self.assertEqual(st, "installed")
        self.assertLess(new.index("x = 1"), new.index("# Instantiation"))
        self.assertEqual(install_text(new, block), (new, "already installed"))

    def test_templates_installed(self):
        for tid in ("cs.r0137_text_mode_cells.v2", "phy.r0081_caesium_cycles.v2"):
            self.assertIn(tid, tt.REGISTRY, "run --install first")
        a = tt.instantiate("phy.r0081_caesium_cycles.v1", 5)
        b = tt.instantiate("phy.r0081_caesium_cycles.v2", 5)
        self.assertEqual(a["params"], b["params"])
        self.assertEqual(a["gold_answers"], b["gold_answers"])
        self.assertNotIn("whole", b["question"])


def cli() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T7r")
    mode = ap.add_mutually_exclusive_group(required=True)
    for m in ("--install", "--test", "--build", "--analyse"):
        mode.add_argument(m, action="store_true")
    a = ap.parse_args()
    if a.install:
        return run_install()
    if a.test:
        return 0 if unittest.main(argv=[sys.argv[0], "-v"], exit=False).result.wasSuccessful() else 1
    return run_build() if a.build else run_analyse()


if __name__ == "__main__":
    sys.exit(cli())
