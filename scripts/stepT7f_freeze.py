#!/usr/bin/env python3
r"""
Phase T, step T7f - round 3's D24, then the freeze of techqa v1.0
=================================================================

    python scripts\stepT7f_freeze.py --test
    python scripts\stepT7f_freeze.py --build       # D24 on round 3's 12 invalid items
    modal run --detach scripts\stepT7f_freeze.py   # the verifier on the 8 fixed items
    python scripts\stepT7f_freeze.py --analyse     # re-read a saved raw file
    python scripts\stepT7f_freeze.py --freeze      # write data\techqa\v1.0\ (write-once)

Round 3 passed (163 of 175 = 0.931, Wilson [0.884, 0.960]; "passes; the interval
does not clear 0.90"). D24: each of its 12 invalid items is fixed or dropped.
Running --build is Ankur's approval of the outcomes below, as T5d's --record
was in round 1. Then the verifier checks the fixed items, and --freeze writes
v1.0, which T8 runs on.

D24 FOR ROUND 3 (Claude's draft, 2026-11-18, from Ankur's Phase 2 notes)
------------------------------------------------------------------------
Missing usual forms (A) are added; "more than one right answer" (M) is dropped,
and so is bio_10284, whose missing form shares a stem with its question (T4a's
leak check refused it at T7r).

THE FREEZE (rules F1-F7, written 2026-11-18 before the first run)
-----------------------------------------------------------------
F1  v1.0 = t4_batch1 without T5d's 8 originals (481) + t4_batch3 without round
    3's 12 invalid items (1,934) + round 3's 8 fixed items: 2,423 items, in
    T3d's order (domains, then qid). Every line copied byte for byte.
F2  The registry's active qids are exactly v1.0's qids.
F3  T3d's checks on the whole of v1.0: every item rebuilt or re-run (L3), no
    near-duplicate (L5), the loader, the prompt, the quality checks.
F4  The verifier agreed on every fixed item.
F5  data\techqa\v1.0\ holds techqa_v1.0.jsonl, DATASHEET.md, LICENSE.txt and
    MANIFEST.sha256 (the sha256 of the other three). Write-once.
F6  src\techqa.py names the split "v1.0" (path "v1.0/techqa_v1.0.jsonl").
F7  The report prints counts and digests: the handover T8 needs (its F4): the
    split name, the manifest and its sha256, the counts, the folder to upload.
"""

from __future__ import annotations

import argparse
import contextlib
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
    import stepT4a_auto_checks as t4a                                # noqa: E402
    t7r = importlib.import_module("stepT7r_revise")
    t3d = importlib.import_module("stepT3d_assemble_batch")
    t4c, t4c2 = t7r.t4c, t7r.t4c2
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
    "stepT7r_revise.py": "48170aa9580a69823955780edd3de076a100c70039bfb26219942be72aee3485",
    "stepT3d_assemble_batch.py": "2427d1fdb000500a16536952a06ec159a4fd954c6c0b372bdbb81f907de73a5f",
}
FILE_PINS = OrderedDict([
    ("t4_batch3.jsonl", "0a7f2d88ea17c8a4977d6446f3b18bfb140a59e507d6558fc2c52883a898063d"),
    ("t4_batch1.jsonl", "f2269ba9b1596ca0b4695deb2056652fde34fc37f145805c2d1a2395e0f9aad1"),
    ("t5r3_items.jsonl", "2d9655d220c3db781998142f34f05bcc6df4814fe8c3ccd6be0416caea2217d3"),
    ("t5r2_items.jsonl", "8682be19defe7e1413df619b010eca8685e60c5e9dfc27bc97f74b3cf673b191"),
    ("t5d_outcomes.jsonl", "df23ae092bcdeefe6d42f11415b20aa03e6830338ac42162830138d37a549894"),
    ("t4c_decisions.jsonl", "714bf184e29ae9b7da696d30e3197099d16163e805ced988718b2cdec37f7b60"),
    ("t4c2_decisions.jsonl", "2507face98420a755cdafb3ac0bd3b53f68b87d9f1af1451044632ae44e84b02"),
    ("t7r_decisions.jsonl", "6fa126124fd170d6a759d41f93f3b5474e667a334a908a93523400c08e63407a"),
    ("t7r_adjudication.jsonl", "5bbb827a57a2992a6f50b1eb14e6efd4f67f6f1194bdbf2b9c2b234e0d228450"),
    ("qid_registry.jsonl", "b2bd8e707fec4fc050d5d6a6ac266e72f3ef8505119e256eab30c8e9676e600d"),
])
FIXED_SHA256 = "e0fe16af6385ac3539871fb3542bf1750d963b8e3505833a5f0efc49ea766c1f"
V1_SHA256 = "6d5b8658c3230a1c4f897b71bafb6993f10fbf5e078842fd064b2abee44a41ef"
FIX_BATCH, DATE, RETIRED_BY = "t5r3-fix1", "2026-11-18", "T5r3-D24"
SPLIT, V1_REL = "v1.0", "v1.0/techqa_v1.0.jsonl"
N_V1 = 2423
ACTIVE_BATCHES = ("t3-batch1", "t4c-fix1", "t7-batch1", "t4c2-fix1", "t5d-fix1", "t7r-fix1",
                  FIX_BATCH)
VOLUME_OUT = "techqa-t4b-out"

D24 = [
    ("math_10199", "forms", ["its dimensions"], "A: 'its dimensions' is the listed form with 'its'"),
    ("cs_10072", "forms", ["reverse preorder"], "A: the usual form of 'reverse preordering'"),
    ("cs_10131", "forms", ["Serial ATA"], "A: the usual full name"),
    ("bio_10345", "drop", None, "M: hormones also reach intracellular receptors by endocytosis"),
    ("bio_10284", "drop", None, "A: the usual form ('fluorescence signal') shares a stem with "
                                "the question, which T4a's leak check refuses"),
    ("phy_10157", "forms", ["geometric optics"], "A: a usual spelling"),
    ("prog_10118", "forms", ["radical-and-stroke sorting"], "A: the usual name"),
    ("eng_10146", "drop", None, "M: droop (primary frequency) control also fits"),
    ("cs_10191", "drop", None, "M: the SD card specification also fits"),
    ("chem_10045", "forms", ["humulene epoxides"], "A: the usual name"),
    ("cs_10068", "forms", ["beamforming", "beamformed signal"], "A: the usual technical name"),
    ("prog_10059", "forms", ["ad hoc polymorphism"], "A: names the same case"),
]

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
    pass


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def code_digest(path: Path) -> str:
    return sha(path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n"))


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ===========================================================================
# The verifier (as T4c2 and T7r)
# ===========================================================================

if modal is not None:
    app = modal.App("techqa-t7f")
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


if LOCAL:
    class Paths(t4c2.Paths):
        fixed = property(lambda s: s._d("t5r3_fixed.jsonl"))
        fixed_manifest = property(lambda s: s._d("t5r3_fixed.sha256"))
        decisions = property(lambda s: s._c("t5r3_d24.jsonl"))
        raw = property(lambda s: s._c("t5r3_raw.jsonl"))
        verify = property(lambda s: s._c("t5r3_verify.jsonl"))
        disagreements = property(lambda s: s._c("t5r3_disagreements.jsonl"))
        manifest = property(lambda s: s._c("t5r3_verify.sha256"))
        build_report = property(lambda s: s.out_dir / "stepT7f_build.txt")
        report = property(lambda s: s.out_dir / "stepT7f_verify.txt")
        freeze_report = property(lambda s: s.out_dir / "stepT7f_freeze.txt")
        v1_dir = property(lambda s: s.techqa_dir / "v1.0")

        def pinned(self) -> "OrderedDict[str, Path]":
            return OrderedDict([
                ("t4_batch3.jsonl", self._d("t4_batch3.jsonl")),
                ("t4_batch1.jsonl", self._d("t4_batch1.jsonl")),
                ("t5r3_items.jsonl", self._c("t5r3_items.jsonl")),
                ("t5r2_items.jsonl", self._c("t5r2_items.jsonl")),
                ("t5d_outcomes.jsonl", self.techqa_dir / "human" / "t5d" / "t5d_outcomes.jsonl"),
                ("t4c_decisions.jsonl", self._c("t4c_decisions.jsonl")),
                ("t4c2_decisions.jsonl", self._c("t4c2_decisions.jsonl")),
                ("t7r_decisions.jsonl", self._c("t7r_decisions.jsonl")),
                ("t7r_adjudication.jsonl", self._c("t7r_adjudication.jsonl")),
                ("qid_registry.jsonl", self.registry)])


@contextlib.contextmanager
def as_t5r3():
    """T7r's functions, with this step's batch name, date and retirement tag."""
    saved = (t7r.FIX_BATCH, t7r.DATE, t7r.RETIRED_BY)
    t7r.FIX_BATCH, t7r.DATE, t7r.RETIRED_BY = FIX_BATCH, DATE, RETIRED_BY
    try:
        yield
    finally:
        t7r.FIX_BATCH, t7r.DATE, t7r.RETIRED_BY = saved


def spec_rows(batch: Dict[str, dict]) -> List[dict]:
    rows = []
    for q, action, forms, why in D24:
        r = {"qid": q, "domain": batch[q]["domain"], "group": "d24", "action": action,
             "reason": why}
        if forms:
            r["add_forms"] = forms
        rows.append(r)
    return rows


def lock_cover(batch: Dict[str, dict], r3_rows: Sequence[dict]) -> List[str]:
    invalid = sorted(r["qid"] for r in r3_rows if r.get("status") == "invalid")
    mine = sorted(q for q, *_ in D24)
    fails = []
    if invalid != mine:
        fails.append(f"round 3 marked {invalid}; D24 here covers {mine}")
    for q, action, forms, why in D24:
        it = batch.get(q)
        if it is None:
            fails.append(f"{q}: not in t4_batch3")
            continue
        if action == "forms":
            have = {t7r.norm(x) for x in it["gold_answers"]}
            if not [f for f in forms if t7r.norm(f) not in have]:
                fails.append(f"{q}: the forms add nothing")
    return fails


def load_inputs(paths) -> dict:
    files = paths.pinned()
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise Stop(f"missing: {', '.join(missing)}")
    fails = []
    for name, pin in CODE_PINS.items():
        if code_digest(REPO_ROOT / "scripts" / name) != pin:
            fails.append(f"{name}: not the pinned script")
    before_now = read_jsonl(paths.registry)
    with as_t5r3():
        before = t7r.strip(before_now)
    for name, p in files.items():
        got = sha(t4c.canon_bytes(before)) if name == "qid_registry.jsonl" else sha(p.read_bytes())
        if got != FILE_PINS[name]:
            fails.append(f"{name}: sha256 {got[:16]}..., pinned {FILE_PINS[name][:16]}...")
    batch3 = OrderedDict((it["qid"], it) for it in read_jsonl(files["t4_batch3.jsonl"]))
    t5d_old = {r["qid"] for r in read_jsonl(files["t5d_outcomes.jsonl"]) if r.get("outcome") == "fix"}
    b1 = [it for it in read_jsonl(files["t4_batch1.jsonl"]) if it["qid"] not in t5d_old]
    return dict(files=files, fails=fails, before=before, before_now=before_now, batch3=batch3,
                b1=b1, t5d_old=t5d_old, r3=read_jsonl(files["t5r3_items.jsonl"])[1:])


# ===========================================================================
# --build: D24
# ===========================================================================

def run_build(paths=None, ext=None, fixed_pin: Optional[str] = None) -> int:
    paths = paths or Paths()
    fixed_pin = FIXED_SHA256 if fixed_pin is None else fixed_pin
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T7f: D24 on round 3's invalid items - build")
    say("=" * 78)
    try:
        inp = load_inputs(paths)
        fails: "OrderedDict[str, List[str]]" = OrderedDict((f"L{i}", []) for i in range(1, 6))
        fails["L1"] = inp["fails"]
        batch = inp["batch3"]
        fails["L2"] = lock_cover(batch, inp["r3"])
        v1 = inp["b1"] + list(batch.values())
        taken = sorted({r["qid"] for r in inp["before"]} | {it["qid"] for it in v1})
        with as_t5r3():
            decisions = t7r.to_t4c2(spec_rows(batch), batch, taken) if not fails["L2"] else []
            fixed, fails["L3"] = t7r.build_fixed(decisions, batch, taken)
            reg_after = t7r.registry_after(inp["before"], decisions, fixed)
            if t4c.canon_bytes(t7r.strip(reg_after)) != t4c.canon_bytes(inp["before"]):
                fails["L5"].append("without this step's rows the registry is not what it was")
            again, _ = t7r.build_fixed(t7r.to_t4c2(spec_rows(batch), batch, taken)
                                       if decisions else [], batch, taken)
        for it in fixed:
            it["checks"] = OrderedDict(("t5r3_d24" if k == "t7r_rules" else k, v)
                                       for k, v in it["checks"].items())
        for it in again:
            it["checks"] = OrderedDict(("t5r3_d24" if k == "t7r_rules" else k, v)
                                       for k, v in it["checks"].items())
        v1_after = t4c2.after(v1, decisions, fixed)
        if not any(fails.values()):
            run_flags = (t4c.t4a_flagger(t4a, t4c.Paths(techqa_dir=paths.techqa_dir,
                                                         out_dir=paths.out_dir))
                         if ext is None else t4c.t4a_flagger(t4a, None, ext=ext))
            allowed = (read_jsonl(inp["files"]["t4c2_decisions.jsonl"])
                       + read_jsonl(inp["files"]["t7r_decisions.jsonl"]) + list(decisions))
            fails["L4"] = t4c2.lock_checks(v1_after, allowed,
                                           read_jsonl(inp["files"]["t4c_decisions.jsonl"]), run_flags)
        fixed_b = t7r.items_bytes(fixed)
        digest = sha(fixed_b)
        if t7r.items_bytes(again) != fixed_b:
            fails["L5"].append("two builds of the fixed items differ")
        if fixed_pin not in ("PIN_FIXED", digest):
            fails["L5"].append(f"the fixed items have sha256 {digest[:16]}..., Claude's sandbox "
                               f"built {fixed_pin[:16]}...")
        n = Counter(d["action"] for d in decisions)
        say(f"  round 3's invalid items: {len(D24)} - forms {n['forms']}, dropped {n['drop']}")
        for d in decisions:
            say(f"    {d['qid']:<12} {d['action']:<5} {(d.get('fix') or {}).get('new_qid') or ''}")
        say(f"  v1.0 after D24: {len(v1_after)} items")
        say("")
        say("  LOCKS")
        for k, name in zip(fails, ("inputs", "cover", "fixed", "checks", "again")):
            state = "not run" if k == "L4" and any(fails[x] for x in ("L1", "L2", "L3")) else \
                ("PASS" if not fails[k] else "FAIL")
            say(f"    {k} {name:<8} {state}")
            for msg in fails[k][:12]:
                say(f"         {msg}")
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
        if t4c.canon_bytes(inp["before_now"]) != reg_b:
            t4c.write_atomic(paths.registry, reg_b)
        say("")
        say("  STATUS: PASS - running --build was Ankur's approval of these outcomes (D24)")
        say(f"    fixed items : {paths.fixed.name}  sha256 {digest}")
        say(f"    registry    : {len(reg_after)} qids")
        say("  NEXT:  modal run --detach scripts\\stepT7f_freeze.py")
        say("=" * 78)
        save_report(paths.build_report)
        return 0
    except (Stop, t4c2.Stop, t4c.Stop) as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.build_report)
        return 2


def run_remote(gpu: str = "", paths=None) -> int:
    paths = paths or Paths()
    try:
        fixed = t4c2.load_fixed(paths)
    except t4c2.Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2
    if paths.raw.is_file():
        print(f"  {paths.raw.name} exists already: python scripts\\stepT7f_freeze.py --analyse")
        return 2
    reqs = t4b.build_requests(t4b.select_items(fixed))
    digest = t4b.requests_digest(reqs)
    print(f"  {len(fixed)} fixed items -> {len(reqs)} requests (sha256 {digest[:16]}...)")
    print(f"    if cut off: modal volume get {VOLUME_OUT} t4b_raw_{digest[:16]}.jsonl {paths.raw}")
    print("    then: python scripts\\stepT7f_freeze.py --analyse")
    fn = generate.with_options(gpu=gpu) if gpu else generate
    out = fn.remote([{k: r[k] for k in ("id", "prompt", "max_tokens")} for r in reqs], digest, 0)
    t4b.write_atomic(paths.raw, t4b.raw_bytes(out["meta"], out["rows"]))
    return finish(paths)


def finish(paths) -> int:
    code = t4c2.finish(paths)
    if paths.report.is_file():
        paths.report.write_text(paths.report.read_text(encoding="utf-8").replace(
            "step T4c2", "step T7f"), encoding="utf-8")
    return code


def run_analyse(paths=None) -> int:
    paths = paths or Paths()
    if not paths.raw.is_file():
        print(f"  {paths.raw} is missing; run the verifier first.")
        return 2
    return finish(paths)


# ===========================================================================
# --freeze
# ===========================================================================

def datasheet(items: Sequence[dict], digests: Dict[str, str]) -> str:
    c = Counter((it["domain"], it["source"]["kind"]) for it in items)
    k = Counter(it["source"]["kind"] for it in items)
    rows = "\n".join(
        f"| {d} | {c[(d, 'grounded')]} | {c[(d, 'computed')]} | {c[(d, 'executed')]} | "
        f"{sum(c[(d, x)] for x in ('grounded', 'computed', 'executed'))} |" for d in techqa.DOMAINS)
    null_src = sum(1 for it in items if it["source"]["kind"] == "computed"
                   and it["source"].get("url") is None)
    return f"""# techqa v1.0 — datasheet

Frozen 2026-11-18. {len(items)} short-answer technical questions in seven domains, for
evaluating hallucination detection in diffusion language models (M.Tech thesis, LNMIIT).
One JSON object per line in `techqa_v1.0.jsonl`; `MANIFEST.sha256` pins every file.

## Composition

| domain | grounded | computed | executed | total |
|---|---|---|---|---|
{rows}
| **all** | **{k['grounded']}** | **{k['computed']}** | **{k['executed']}** | **{len(items)}** |

- **grounded:** a question answerable from one pinned English Wikipedia passage (stored
  with the item: title, revision, URL, passage); answers drafted by an LLM (Claude).
- **computed:** a question instantiated from a code template at a recorded seed; the gold
  is computed exactly and rebuilt by `techqa.check_item`. {null_src} computed items cite no
  article (D41): their provenance is their template.
- **executed:** a short program whose printed output is the gold, obtained by running it.
- Biology has grounded items only (D39). The planned size was 2,500 (D6); repairs and
  removals after human checks left {len(items)}.

## How the items were checked

1. Automatic checks on every item (T4a: answer leakage, time-sensitive wording,
   near-duplicates, overlap with TriviaQA and HotpotQA, item rules).
2. An open model of another family (Gemma 4 31B) answered every grounded item from its
   passage and every computed item from its question; every disagreement was adjudicated
   (kept, fixed or dropped).
3. Human checks by **one annotator, the first author** (an author check, not independent
   and not blind): closed-book answer first, then an open-book validity judgement.

| round | sample | valid | 95% CI (Wilson) | criterion ≥ 0.90 |
|---|---|---|---|---|
| 1 (first 489 items) | 350 | 0.977 | 0.956–0.988 | passes |
| 2 (the 2,011 items added) | 325 | 0.880 | 0.840–0.911 | **fails**: grounded 0.789 |
| 3 (the revised grounded items) | 175 grounded | 0.931 | 0.884–0.960 | passes; the interval does not clear 0.90 |

After round 2 failed, every grounded item of that batch no human had seen was reviewed
and revised (missing answer forms added, questions with more than one answer reworded or
removed), checked again automatically and by the verifier, and sampled again in round 3.
Every item judged invalid in any round was fixed or removed. Round 1 had a 100-item retest
(every mark repeated; κ gate not applicable, 8 invalid items); rounds 2 and 3 were not
retested (D42).

## Known limitations

- One annotator; no inter-annotator agreement. The annotator built the items.
- Missing accepted forms are the commonest remaining defect (9 of round 3's 12 invalid
  items); a correct answer phrased in an unlisted way may be scored wrong.
- Grounded sources are English Wikipedia only; some sampled topics are weakly technical.
- All items share one drafter's style.

## Licence

Grounded passages and the questions derived from them: CC BY-SA 4.0 (English Wikipedia;
the revision of each source is recorded with its item). See `LICENSE.txt`.

## Files

| file | sha256 |
|---|---|
| techqa_v1.0.jsonl | {digests['techqa_v1.0.jsonl']} |
"""


LICENSE = """techqa v1.0

The dataset (techqa_v1.0.jsonl and DATASHEET.md) is licensed under the Creative Commons
Attribution-ShareAlike 4.0 International licence (CC BY-SA 4.0):
https://creativecommons.org/licenses/by-sa/4.0/

Grounded items quote and derive from English Wikipedia articles, which are available
under CC BY-SA 4.0; each such item records its article's title, URL and revision.
Computed and executed items are generated from code templates and programs written for
this dataset.
"""


def register_text(src: str) -> Tuple[str, str]:
    nl = "\r\n" if "\r\n" in src else "\n"
    lines = src.replace("\r\n", "\n").split("\n")
    new = (f'    "{SPLIT}": "{V1_REL}",          # [T7f] techqa v1.0, frozen 2026-11-18',
           f'    "{SPLIT}": "scripts/stepT7f_freeze.py --freeze",')
    after = ('    "t4_batch3": "drafts/t4_batch3.jsonl",',
             '    "t4_batch3": "scripts/stepT4d3_assemble_batch.py --build",')
    if all(n in lines for n in new):
        return src, "already registered"
    if any(f'"{SPLIT}"' in ln for ln in lines):
        raise Stop(f'src\\techqa.py names "{SPLIT}" in another way')
    for a, n in zip(after, new):
        at = [i for i, ln in enumerate(lines) if ln.startswith(a)]
        if len(at) != 1:
            raise Stop(f"src\\techqa.py: {a.strip()} not found once")
        lines.insert(at[0] + 1, n)
    return nl.join(lines), "registered"


def run_freeze(paths=None, v1_pin: Optional[str] = None, run_code: bool = True) -> int:
    paths = paths or Paths()
    v1_pin = V1_SHA256 if v1_pin is None else v1_pin
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T7f: the freeze of techqa v1.0")
    say("=" * 78)
    try:
        inp = load_inputs(paths)
        fails: "OrderedDict[str, List[str]]" = OrderedDict()
        fails["F1 inputs"] = [f for f in inp["fails"] if not f.startswith("qid_registry")]
        t4c2.load_fixed(paths)                          # the file against its manifest
        fixed_rows = t3d.item_lines(paths.fixed)
        if FIXED_SHA256 != "PIN_FIXED" and sha(paths.fixed.read_bytes()) != FIXED_SHA256:
            fails["F1 inputs"].append("t5r3_fixed.jsonl is not the built file")
        decisions = read_jsonl(paths.decisions)
        fails["F4 verifier"] = []
        if not paths.verify.is_file():
            fails["F4 verifier"].append("the verifier has not run on the fixed items")
        else:
            listed = {ln.split()[1].split("/")[-1]: ln.split()[0] for ln in
                      paths.manifest.read_text(encoding="utf-8").splitlines() if ln.strip()}
            for p in (paths.raw, paths.verify, paths.disagreements):
                if listed.get(p.name) != sha(p.read_bytes()):
                    fails["F4 verifier"].append(f"{p.name} does not match its manifest")
            ver = {r["qid"]: r for r in read_jsonl(paths.verify)}
            if set(ver) != {it["qid"] for it, _ in fixed_rows}:
                fails["F4 verifier"].append("the verifier run does not cover the fixed items")
            bad = [q for q, r in ver.items() if r.get("agree") is not True]
            if bad:
                fails["F4 verifier"].append(f"the verifier disagreed on {bad}: back to Claude")
        gone = {d["qid"] for d in decisions}
        b1_rows = [r for r in t3d.item_lines(inp["files"]["t4_batch1.jsonl"])
                   if r[0]["qid"] not in inp["t5d_old"]]
        b3_rows = [r for r in t3d.item_lines(inp["files"]["t4_batch3.jsonl"])
                   if r[0]["qid"] not in gone]
        rows = t3d.assemble(b1_rows + b3_rows, fixed_rows)
        items = [it for it, _ in rows]
        data = t3d.batch_bytes(rows)
        digest = sha(data)
        qids = [it["qid"] for it in items]
        fails["F1 inputs"] += [] if len(qids) == len(set(qids)) == N_V1 else \
            [f"v1.0 holds {len(qids)} items ({len(set(qids))} qids), {N_V1} expected"]
        reg = read_jsonl(paths.registry)
        active = {r["qid"] for r in reg if r.get("batch") in ACTIVE_BATCHES
                  and not any(k in r for k in t7r.RETIRE_KEYS)}
        fails["F2 registry"] = [] if active == set(qids) else \
            [f"active registry qids {len(active)}, v1.0 {len(qids)}; differ by "
             f"{sorted(active ^ set(qids))[:6]}"]
        by_reg = {r["qid"]: r for r in reg}
        for it in items:
            r = by_reg.get(it["qid"], {})
            if r.get("question_sha256") != t3d._sha(it["question"]) or \
                    r.get("gold_sha256") != t3d._sha(it["gold_answers"]):
                fails["F2 registry"].append(f"{it['qid']}: registry holds another text")
        fails["F3 items"] = t3d.lock_items(rows, run_code=run_code)
        split_fails, warns = t3d.lock_split(items)
        fails["F3 split"] = split_fails
        if v1_pin not in ("PIN_V1", digest):
            fails["F1 inputs"].append(f"v1.0 has sha256 {digest[:16]}..., Claude's sandbox "
                                      f"built {v1_pin[:16]}...")
        out = paths.v1_dir
        files = OrderedDict()
        files["techqa_v1.0.jsonl"] = data
        files["DATASHEET.md"] = datasheet(items, {"techqa_v1.0.jsonl": digest}).encode("utf-8")
        files["LICENSE.txt"] = LICENSE.encode("utf-8")
        manifest = "".join(f"{sha(b)}  {n}\n" for n, b in files.items()).encode("utf-8")
        early = any(fails.values())
        if not early:
            out.mkdir(parents=True, exist_ok=True)
            for n, b in list(files.items()) + [("MANIFEST.sha256", manifest)]:
                p = out / n
                if p.is_file() and p.read_bytes() != b:
                    raise Stop(f"v1.0\\{n} exists with other content: v1.0 is write-once")
                if not p.is_file():
                    t4c.write_atomic(p, b)
            target = REPO_ROOT / "src" / "techqa.py"
            src = target.read_bytes().decode("utf-8")
            new, status = register_text(src)
            if status == "registered":
                backup = target.with_name(target.name + ".before_t7f")
                if not backup.exists():
                    backup.write_bytes(src.encode("utf-8"))
                t4c.write_atomic(target, new.encode("utf-8"))
                importlib.reload(techqa)
            fails["F6 loader"], loaded = t3d.lock_loader(items, techqa.DOMAINS, split=SPLIT)
            fails["F6 prompt"] = t3d.lock_prompt(loaded) if loaded else ["the loader failed"]
            fails["F6 quality"] = t3d.lock_quality(loaded) if loaded else ["the loader failed"]
        c = Counter((it["domain"], it["source"]["kind"]) for it in items)
        say("  techqa v1.0 (grounded / computed / executed / all)")
        for d in techqa.DOMAINS:
            say(f"    {d:<12} {c[(d, 'grounded')]:5d} {c[(d, 'computed')]:5d} "
                f"{c[(d, 'executed')]:5d} {sum(c[(d, x)] for x in ('grounded', 'computed', 'executed')):6d}")
        k = Counter(it["source"]["kind"] for it in items)
        say(f"    {'all':<12} {k['grounded']:5d} {k['computed']:5d} {k['executed']:5d} {len(items):6d}")
        say("")
        say("  LOCKS")
        for name, f in fails.items():
            say(f"    {name:<12} {'PASS' if not f else 'FAIL'}")
            for m in f[:10]:
                say(f"         {m}")
        if any(fails.values()):
            say("")
            say("  STATUS: FAIL - send this report to Claude." +
                ("" if early else " (The v1.0 files were written; tell Claude before anything else.)"))
            save_report(paths.freeze_report)
            return 1
        say("")
        say("  STATUS: FROZEN - techqa v1.0")
        say("  HANDOVER TO T8 (its design, section 9, F4):")
        say(f"    1. split           : \"{SPLIT}\"  (data.load_records(\"techqa_<domain>\", split=\"{SPLIT}\"))")
        say(f"    2. manifest        : data\\techqa\\v1.0\\MANIFEST.sha256  sha256 {sha(manifest)}")
        say(f"       techqa_v1.0.jsonl sha256 {digest}")
        say(f"    3. counts          : {len(items)} items; " + ", ".join(
            f"{d} {sum(c[(d, x)] for x in ('grounded', 'computed', 'executed'))}"
            for d in techqa.DOMAINS))
        say("    4. upload          : the folder data\\techqa\\v1.0\\ and src\\techqa.py")
        say("=" * 78)
        save_report(paths.freeze_report)
        return 0
    except (Stop, t4c2.Stop, t4c.Stop) as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.freeze_report)
        return 2


class Tests(unittest.TestCase):

    def setUp(self):
        _echo[0] = False
        self.addCleanup(lambda: _echo.__setitem__(0, True))

    def test_d24_shape(self):
        self.assertEqual(len(D24), 12)
        self.assertEqual(Counter(a for _, a, *_ in D24), {"forms": 8, "drop": 4})
        self.assertEqual(len({q for q, *_ in D24}), 12)

    def test_as_t5r3_restores(self):
        before = (t7r.FIX_BATCH, t7r.DATE, t7r.RETIRED_BY)
        with as_t5r3():
            self.assertEqual(t7r.RETIRED_BY, RETIRED_BY)
        self.assertEqual((t7r.FIX_BATCH, t7r.DATE, t7r.RETIRED_BY), before)

    def test_register(self):
        src = ('S = {\r\n    "t4_batch3": "drafts/t4_batch3.jsonl",   # x\r\n}\r\nB = {\r\n'
               '    "t4_batch3": "scripts/stepT4d3_assemble_batch.py --build",\r\n}\r\n')
        new, st = register_text(src)
        self.assertEqual(st, "registered")
        self.assertIn('"v1.0": "v1.0/techqa_v1.0.jsonl"', new)
        self.assertEqual(register_text(new), (new, "already registered"))

    def test_split_path_resolves_into_v1_folder(self):
        p = (techqa.TECHQA_DIR / V1_REL).resolve()
        self.assertEqual(p.parent.name, "v1.0")


def cli() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T7f")
    mode = ap.add_mutually_exclusive_group(required=True)
    for m in ("--test", "--build", "--analyse", "--freeze"):
        mode.add_argument(m, action="store_true")
    a = ap.parse_args()
    if a.test:
        return 0 if unittest.main(argv=[sys.argv[0], "-v"], exit=False).result.wasSuccessful() else 1
    if a.build:
        return run_build()
    if a.analyse:
        return run_analyse()
    return run_freeze()


if __name__ == "__main__":
    sys.exit(cli())
