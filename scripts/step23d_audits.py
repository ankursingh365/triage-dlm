#!/usr/bin/env python3
"""
Step 23d, part 2 - the two owed label audits
============================================

    python scripts/step23d_audits.py --test                       laptop, no data
    modal run modal_app.py::run_cpu --script step23d_audits.py    Modal, a few minutes

CPU only, free. Reads frozen tables, the 300 pilot trajectories (metadata and
final tokens only) and the certified step-18e script. No model, no detector
score. Nothing here depends on the labmate's labels; it runs while the labmate
labels. Methods fixed in claude/step23d-preregistration.md, sections 9 and 10,
before any number below existed.

Why this step exists
--------------------
Two label-quality items were left open when Phase D and Phase F closed:

  A  Gate 2 (the gold matcher that decides "interleaving") has only RAW
     precision and recall on LLaDA: 5/9 and 5/6 under the matcher as shipped.
     Both hand-label sheets over-sample the rare modes, so a raw rate is a
     statement about the sheet, not about the model's wrong answers. The rates
     are reweighted here to the population each sheet was drawn from - for
     LLaDA and, with the same code, for Dream - under M3 (the matcher 18f
     adopted) and M0 (the shipped one, for continuity with 18d).

  B  Dream's refitted cuts (step 18e) were chosen to keep the population-
     weighted precision of locked_in at 0.85 or more, but only in-sample
     precision (0.907) and RAW leave-one-out agreement (27/33) were reported.
     Here: the leave-one-out precision itself, population-weighted, with two
     intervals.

The LLaDA design, corrected
---------------------------
LLaDA's 59 hand labels come from step 10c's sheet. Step 10c took every pilot
wrong answer that step 10 called locked_in or interleaving (stratum R, all of
it), then filled the other slots with a seeded random sample of the rest
(stratum O). Two earlier docs named step 10b's stable_frac deciles instead;
10b's 80-item sheet was never the kappa round. LOCK 2 does not take either
claim on trust: it re-runs 10c's draw from its own inputs and seed, and only a
draw that reproduces the 60 sheet items, in order, gives the weights.

THE LOCKS - nothing but this report is written unless all four pass
  LOCK 1  every input matches the step-23c freeze: the tables, every data/raw
          cache, the 300 pilot trajectories (and no new file among them), and
          the certified step-18e script
  LOCK 2  step 10c's draw, re-run from step10_modes.csv, the pilot records and
          trajectories and seed 20260909, gives exactly the 60 items of
          step10c_answer_key.csv in the same order, each with its recorded
          step-10 mode
  LOCK 3  18e's own functions, imported, reproduce step 18e: the stored modes
          with gate 1 off, the join, the pool, the feasible set, the pick, the
          in-sample and leave-one-out agreement and the LOO picks - every
          figure found verbatim in the certified 18e report, and the cuts and
          agreements equal step18e_dream_cuts.json
  LOCK 4  the vectorised fit used for the procedure bootstrap picks exactly
          what 18e's fit() picks: on the full pool, on every LOO pool, and on
          200 random bootstrap pools

OUTPUTS
  outputs/tables/step23d_audits.json        every number, the design weights
                                            23d-3 needs, the LOO predictions
  outputs/tables/step23d_audit_items.csv    one row per hand-labelled item
  outputs/step23d_audits.txt                this report
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import shutil
import sys
import tempfile
import textwrap
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
try:
    from src import config
    from src import freeze
    from src import logging_patch
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is src/freeze.py (step 23c) saved next to src/config.py?")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Pre-registered settings (claude/step23d-preregistration.md, sections 9-10)
# ---------------------------------------------------------------------------
STEP = "23d-2"
PREREG = "claude/step23d-preregistration.md"
BOOT_SEED = 20260909            # every bootstrap below starts from this seed
EVAL_DRAWS = 10_000             # stratified bootstrap over items (audits A, B)
PROC_DRAWS = 2_000              # bootstrap of the whole LOO refit (audit B)
LOCK4_RANDOM_POOLS = 200        # random pools on which the two fits must agree
MIN_PRECISION_CRITERION = 0.85  # step 18e's criterion, read against audit B
RULES = ("M3", "M0")            # M3 adopted by 18f (primary); M0 as shipped
DREAM_NOT_INDEPENDENT = (33,)   # 18f: its I label was adjudicated from the old
                                # matcher's miss, so it cannot test a matcher
LLADA_DROPPED = (11,)           # the 10c sheet cut its answer off; never labelled

# Step 10c's draw, copied from step10c_confound_check.py.
P10C_DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")
P10C_N_PER_DATASET = 100        # N_PER_DATASET
P10C_N_WORKSHEET = 60           # N_WORKSHEET
P10C_SEED = 20260909            # LABEL_SEED
P10C_RARE = ("locked_in", "interleaving")

# ---------------------------------------------------------------------------
#  Inputs and outputs, relative to the repo root
# ---------------------------------------------------------------------------
IN_STEP10_MODES = "outputs/tables/step10_modes.csv"
IN_LLADA_KEY = "outputs/tables/step10c_answer_key.csv"
IN_HAND_EVAL = "outputs/tables/step18f_hand_eval.csv"
IN_DREAM_MODES = "outputs/tables/step17d_dream_modes.csv"
IN_DREAM_CONSENSUS = "outputs/tables/step18c_consensus.csv"
IN_18E_JSON = "outputs/tables/step18e_dream_cuts.json"
IN_18E_REPORT = "outputs/step18e_refit_dream_cuts.txt"
FROZEN_INPUTS = (IN_STEP10_MODES, IN_LLADA_KEY, IN_HAND_EVAL, IN_DREAM_MODES,
                 IN_DREAM_CONSENSUS, IN_18E_JSON, IN_18E_REPORT)
SCRIPT_18E = "scripts/step18e_refit_dream_cuts.py"
PILOT_DIR = f"data/trajectories/step9/{config.RUN_TAG}"
CODE_INFO = ("src/data.py", "src/data_quality.py", "src/logging_patch.py")

OUT_JSON = "outputs/tables/step23d_audits.json"
OUT_ITEMS = "outputs/tables/step23d_audit_items.csv"
OUT_REPORT = "outputs/step23d_audits.txt"

LABELS = ("L", "I", "C", "X")

_lines: List[str] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    _lines.append(text)


def rule(char: str = "=") -> None:
    say(char * 78)


@dataclass
class Ctx:
    """Every path in one place, so --test can point the step at a synthetic repo."""
    root: Path
    manifest: Optional[Path] = None             # None: freeze.MANIFEST_PATH
    records: Optional[Callable[[], Set[Tuple[str, str]]]] = None   # None: src.data
    proc_draws: int = PROC_DRAWS                # --test runs fewer; the real run never
    lock4_pools: int = LOCK4_RANDOM_POOLS

    def p(self, rel: str) -> Path:
        return self.root / rel


def finish(ctx: Ctx, code: int) -> int:
    path = ctx.p(OUT_REPORT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {path}")
    return code


def _bool(value: str) -> bool:
    text = str(value).strip().lower()
    if text not in ("true", "false"):
        raise ValueError(f"not a boolean: {value!r}")
    return text == "true"


def read_csv(path: Path) -> List[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
#  The certified step-18e script, imported (never run as a script)
# ---------------------------------------------------------------------------
class _Stopped(Exception):
    """Raised in place of 18e's finish(): an import must never write 18e's report."""


def load_18e(path: Path):
    """Import 18e under a private name. Its finish() is replaced so that nothing
    it calls can overwrite the certified 18e report, and sys.path is restored."""
    name = f"_step23d_18e_{freeze.sha256_file(path)[0][:16]}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved

    def _no_write(code: int):
        raise _Stopped(f"18e's loader stopped (exit {code}); see the lines above")

    module.finish = _no_write
    module.REPORT_PATH = Path(os.devnull)
    return module


# ===========================================================================
#  LOCK 1 helpers
# ===========================================================================
def verify_pilot_trajectories(manifest: dict, ctx: Ctx) -> Tuple[List[str], List[Path]]:
    """The pilot trajectories against the frozen list, and nothing new among them."""
    info = manifest["trajectories"]
    list_path = ctx.p(info["list"])
    if not list_path.is_file():
        return [f"{info['list']}: the frozen trajectory list is missing"], []
    if freeze.sha256_file(list_path)[0] != info["list_sha256"]:
        return [f"{info['list']}: the frozen trajectory list itself changed"], []
    prefix = PILOT_DIR + "/"
    frozen = {e["path"]: e["sha256"] for e in freeze.read_trajectory_list(list_path)
              if e["path"].startswith(prefix) and e["path"].endswith(".npz")}
    present = sorted(ctx.p(PILOT_DIR).glob("*.npz"))
    names = {freeze.rel(p, ctx.root): p for p in present}
    problems = [f"{n}: missing" for n in sorted(set(frozen) - set(names))]
    problems += [f"{n}: a new file in a frozen folder" for n in sorted(set(names) - set(frozen))]
    common = sorted(set(frozen) & set(names))
    hashed = freeze.hash_files([names[n] for n in common])
    problems += [f"{n}: changed" for n in common if hashed[names[n]][0] != frozen[n]]
    if not frozen:
        problems.append(f"no trajectory under {PILOT_DIR} in the freeze")
    return problems, present


# ===========================================================================
#  LOCK 2 - step 10c's draw, re-run
# ===========================================================================
def phase_b_records() -> Set[Tuple[str, str]]:
    """(dataset, qid) of the records step 10c held: the first 100 kept of n = 200."""
    from src import data, data_quality
    keys: Set[Tuple[str, str]] = set()
    for dataset in P10C_DATASETS:
        recs = data.load_records(dataset, n=P10C_N_PER_DATASET * 2, seed=config.SEED)
        kept, _excluded, _report = data_quality.clean_records(recs)
        for rec in kept[:P10C_N_PER_DATASET]:
            keys.add((dataset, rec.qid))
    return keys


def reproduce_10c(present: Sequence[Path], modes: Dict[Tuple[str, str], dict],
                  records: Set[Tuple[str, str]]) -> dict:
    """Step 10c's worksheet draw, line for line, minus the measures it printed.

    10c kept a trajectory when it had a record, a step-10 row and at least one
    content position (`three_measures` returns {} otherwise), stopped on a
    decoder-config mismatch, and drew from the wrong, non-degenerate rows:

        rare = locked_in + interleaving          (all of them)
        rest = the others, shuffled              (seeded)
        sample = rare + rest[:60 - len(rare)], shuffled again
    """
    want = (config.GEN_LENGTH, config.DENOISING_STEPS, config.BLOCK_LENGTH)
    rows, skipped, config_bad = [], Counter(), []
    for path in sorted(present):
        stem = path.stem
        dataset = stem.split("_", 1)[0]
        qid = stem.split("_", 1)[1] if "_" in stem else stem
        if (dataset, qid) not in records:
            skipped["no record"] += 1
            continue
        prev = modes.get((dataset, qid))
        if prev is None:
            skipped["no step-10 row"] += 1
            continue
        traj = logging_patch.Trajectory.load(path)
        got = (int(traj.gen_length), int(traj.steps), int(traj.block_length))
        if got != want:
            config_bad.append(path.name)
            continue
        final = traj.final_ids.tolist()
        if not [t for t in final if t not in (traj.eos_id, traj.mask_id)]:
            skipped["no content position"] += 1
            continue
        rows.append(dict(dataset=dataset, qid=qid,
                         correct=prev["correct"].lower() == "true", mode=prev["mode"]))
    wrong = [r for r in rows if not r["correct"] and r["mode"] != "degenerate"]
    rng = random.Random(P10C_SEED)
    rare = [r for r in wrong if r["mode"] in P10C_RARE]
    rest = [r for r in wrong if r not in rare]
    rng.shuffle(rest)
    sample = rare + rest[: max(0, P10C_N_WORKSHEET - len(rare))]
    rng.shuffle(sample)
    return dict(rows=len(rows), wrong=len(wrong), rare=rare, rest=rest, sample=sample,
                skipped=dict(skipped), config_bad=config_bad)


# ===========================================================================
#  Weighted rates and the stratified bootstrap
# ===========================================================================
def stratified_sums(groups: Dict[str, Tuple[float, np.ndarray]], draws: int,
                    seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted column sums: observed (k,), and (draws, k) after resampling items
    with replacement WITHIN each stratum (the unit that was sampled).

    groups: stratum -> (weight of one item in it, (n_items, k) indicator matrix).
    """
    rng = np.random.default_rng(seed)
    k = next(iter(groups.values()))[1].shape[1]
    observed = np.zeros(k)
    boot = np.zeros((draws, k))
    for name in sorted(groups):
        weight, rows = groups[name]
        if rows.shape[0] == 0:
            continue
        observed += weight * rows.sum(axis=0)
        idx = rng.integers(0, rows.shape[0], size=(draws, rows.shape[0]))
        boot += weight * rows[idx].sum(axis=1)
    return observed, boot


def _num(x):
    """A float for the JSON, or None where the value is undefined (NaN)."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def ratio(num, den):
    """num / den, NaN where den is 0 - an undefined rate is never reported as 0."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    ok = den != 0
    out[ok] = num[ok] / den[ok]
    return out


def interval(values: np.ndarray) -> dict:
    """Percentile 95% interval over the defined draws; the undefined ones counted."""
    v = values[~np.isnan(values)]
    if v.size == 0:
        return dict(lo=None, hi=None, undefined=int(values.size))
    lo, hi = np.percentile(v, [2.5, 97.5])
    return dict(lo=float(lo), hi=float(hi), undefined=int(values.size - v.size))


# columns of the gate-2 indicator matrix
_G_TP, _G_FIRE_LIC, _G_FIRE_ALL, _G_POS, _G_ALL = range(5)


def gate_rows(items: List[dict], rule_name: str) -> np.ndarray:
    """One row per item: [fire on I, fire on L/I/C, fire, consensus I, 1]."""
    out = np.zeros((len(items), 5))
    for i, it in enumerate(items):
        fired, lab = it["fired"][rule_name], it["consensus"]
        out[i] = [fired and lab == "I", fired and lab in ("L", "I", "C"), fired,
                  lab == "I", 1.0]
    return out


def gate_stats(sums: np.ndarray) -> Dict[str, np.ndarray]:
    sums = np.atleast_2d(sums)
    return dict(precision_lic=ratio(sums[:, _G_TP], sums[:, _G_FIRE_LIC]),
                precision_all=ratio(sums[:, _G_TP], sums[:, _G_FIRE_ALL]),
                recall=ratio(sums[:, _G_TP], sums[:, _G_POS]),
                share_hand=ratio(sums[:, _G_POS], sums[:, _G_ALL]),
                share_gate=ratio(sums[:, _G_FIRE_ALL], sums[:, _G_ALL]))


def raw_gate_counts(items: List[dict], rule_name: str) -> dict:
    c = Counter()
    for it in items:
        fired, lab = it["fired"][rule_name], it["consensus"]
        c["I"] += lab == "I"
        c["tp"] += fired and lab == "I"
        c["fire_LC"] += fired and lab in ("L", "C")
        c["fire_X"] += fired and lab == "X"
    return dict(c)


def audit_gate(items: List[dict], weights: Dict[str, float]) -> dict:
    """Audit A for one arm: point, interval and raw counts per matcher."""
    out = {}
    for rule_name in RULES:
        groups = {}
        for stratum in sorted({it["stratum"] for it in items}):
            members = [it for it in items if it["stratum"] == stratum]
            groups[stratum] = (weights[stratum], gate_rows(members, rule_name))
        observed, boot = stratified_sums(groups, EVAL_DRAWS, BOOT_SEED)
        point = {k: float(v[0]) if not np.isnan(v[0]) else None
                 for k, v in gate_stats(observed).items()}
        cis = {k: interval(v) for k, v in gate_stats(boot).items()}
        out[rule_name] = dict(point=point, interval=cis, raw=raw_gate_counts(items, rule_name))
    return out


# ===========================================================================
#  Audit B - the vectorised fit (LOCK 4 holds it to 18e's fit)
# ===========================================================================
class VectorFit:
    """18e's fit() evaluated on the whole grid at once.

    Bit-for-bit, not approximately: for every grid point 18e adds the weights
    of the flagged items in pool order, starting from 0.0. Here each item's
    contribution is a row that holds its weight where it is flagged and 0.0
    elsewhere, and the rows are added in the same order - adding 0.0 leaves a
    positive float unchanged, so every sum carries the same bits. The pick is
    18e's max over (recall, class size, s, -c) on exact floats. LOCK 4 checks
    this against 18e's own fit() before any bootstrap uses it.
    """

    def __init__(self, e, items: List[tuple], w: dict, shares: list):
        stable, cands = np.array(e.STABLE_GRID), np.array(e.CANDS_GRID)
        self.s_flat = np.repeat(stable, len(cands))      # index a * len(cands) + b,
        self.c_flat = np.tile(cands, len(stable))        # the order of 18e's loops
        share = np.array([x for row in shares for x in row], dtype=float)
        self.band = (e.SHARE_LO <= share) & (share <= e.SHARE_HI)
        self.min_precision = e.MIN_PRECISION
        n, size = len(items), self.s_flat.size
        self.tp, self.fp, self.fn = (np.zeros((n, size)) for _ in range(3))
        for k, (_num, lab, r) in enumerate(items):
            if lab not in ("L", "C"):
                continue
            flagged = (r["stable_top3"] >= self.s_flat) & (r["cands_top3"] <= self.c_flat)
            wt = w.get(r["qid"], 0.0)
            if lab == "L":
                self.tp[k] = np.where(flagged, wt, 0.0)
                self.fn[k] = np.where(flagged, 0.0, wt)
            else:
                self.fp[k] = np.where(flagged, wt, 0.0)

    def pick(self, order: Sequence[int]) -> Optional[Tuple[float, float]]:
        """(s_cut, c_cut) that 18e's fit() would choose for the pool items[order]."""
        tp, fp, fn = (np.zeros(self.s_flat.size) for _ in range(3))
        for k in order:
            tp += self.tp[k]
            fp += self.fp[k]
            fn += self.fn[k]
        size = tp + fp
        precision = np.where(size != 0, tp / np.where(size != 0, size, 1.0), 0.0)
        found = tp + fn
        recall = np.where(found != 0, tp / np.where(found != 0, found, 1.0), 0.0)
        feasible = np.flatnonzero(self.band & (precision >= self.min_precision))
        if feasible.size == 0:
            return None
        best = feasible[np.lexsort((-self.c_flat[feasible], self.s_flat[feasible],
                                    size[feasible], recall[feasible]))[-1]]
        return float(self.s_flat[best]), float(self.c_flat[best])


def fit_18e(e, pool: List[tuple], w: dict, shares: list) -> Optional[Tuple[float, float]]:
    best, _feasible = e.fit(pool, w, e.CUTS_LLADA, shares)
    return None if not best else (best[2], -best[3])


def resample_sheet(strata: Dict[str, List[int]], rng: np.random.Generator) -> List[int]:
    """One stratified bootstrap draw of sheet positions, sorted (copies adjacent)."""
    out: List[int] = []
    for name in sorted(strata):
        members = strata[name]
        out += [members[i] for i in rng.integers(0, len(members), size=len(members))]
    return sorted(out)


# ===========================================================================
#  BUILD
# ===========================================================================
def build(ctx: Ctx) -> int:
    rule()
    say(f"  TRIAGE - Step {STEP}: the two owed label audits")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    rule()
    say("")
    say(f"  Methods: {PREREG}, sections 9 and 10 (written before this run).")
    say(f"  Bootstraps: seed {BOOT_SEED}; {EVAL_DRAWS:,} draws over items within strata;")
    say(f"  {ctx.proc_draws:,} draws of the whole leave-one-out refit.")
    say("")

    # --- LOCK 1 ---------------------------------------------------------------
    rule("-")
    say("  LOCK 1 - the inputs are the frozen ones")
    rule("-")
    problems: List[str] = []
    try:
        freeze.assert_frozen([ctx.p(r) for r in FROZEN_INPUTS],
                             manifest_path=ctx.manifest, root=ctx.root)
    except SystemExit as stop:
        problems.append(str(stop).strip())
    present: List[Path] = []
    manifest = None
    if not problems:
        manifest = freeze.load_manifest(ctx.manifest)
        raw = freeze.verify_files(manifest["raw_caches"], ctx.root)
        problems += [f"{name}: {why}" for name, why in raw]
        traj_problems, present = verify_pilot_trajectories(manifest, ctx)
        problems += traj_problems
        want = manifest.get("code", {}).get("scripts", {}).get(SCRIPT_18E)
        path18 = ctx.p(SCRIPT_18E)
        got = freeze.sha256_file(path18)[0] if path18.is_file() else None
        if want is None:
            problems.append(f"{SCRIPT_18E} is not in the freeze manifest")
        elif got != want:
            problems.append(f"{SCRIPT_18E} differs from the certified script")
        say(f"    {len(FROZEN_INPUTS)} tables and reports; {len(manifest['raw_caches'])} "
            f"data/raw caches; {len(present)} pilot trajectories; {SCRIPT_18E}")
    for line in "\n".join(problems).splitlines()[:25]:
        say(f"    {line}")
    if problems:
        say("    FAIL")
        say("")
        say("  LOCK 1 FAILED. Nothing written.")
        return finish(ctx, 1)
    code = freeze.diff_code(manifest, src_dir=ctx.p("src"), scripts_dir=ctx.p("scripts"),
                            root=ctx.root, modules=list(CODE_INFO))
    say("    code that re-runs step 10c's selection (information; LOCK 2 is the test):")
    for name in CODE_INFO:
        say(f"      {name:<24} {code['modules'].get(name, {}).get('status', 'absent')}")
    say("    PASS")
    say("")

    # --- LOCK 2 ---------------------------------------------------------------
    rule("-")
    say("  LOCK 2 - the LLaDA round's design: step 10c's draw, re-run")
    rule("-")
    modes = {(r["dataset"], r["qid"]): r for r in read_csv(ctx.p(IN_STEP10_MODES))}
    try:
        records = (ctx.records or phase_b_records)()
        draw = reproduce_10c(present, modes, records)
    except Exception as exc:                      # a clear stop, not a traceback
        say(f"    could not re-run the draw: {type(exc).__name__}: {exc}")
        say("    FAIL")
        say("")
        say("  LOCK 2 FAILED. Nothing written.")
        return finish(ctx, 1)
    key = {int(r["n"]): r for r in read_csv(ctx.p(IN_LLADA_KEY))}
    got = [(r["dataset"], r["qid"], r["mode"]) for r in draw["sample"]]
    want = [(key[n]["dataset"], key[n]["qid"], key[n]["code_label"])
            for n in sorted(key)]
    problems = []
    if draw["config_bad"]:
        problems.append(f"{len(draw['config_bad'])} trajectories are not {config.RUN_TAG}")
    if sorted(key) != list(range(1, P10C_N_WORKSHEET + 1)):
        problems.append(f"the answer key holds {len(key)} items, not 1-{P10C_N_WORKSHEET}")
    if got != want:
        first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b),
                     min(len(got), len(want)))
        problems.append(f"the re-run draw differs from the answer key from item "
                        f"#{first + 1} on ({len(got)} drawn, {len(want)} on the sheet)")
    hand = read_csv(ctx.p(IN_HAND_EVAL))
    for r in hand:
        if r["arm"] != "llada":
            continue
        row = key.get(int(r["n"]))
        if row is None or (row["dataset"], row["qid"]) != (r["dataset"], r["qid"]):
            problems.append(f"llada hand item #{r['n']} is not item #{r['n']} of the key")
    hand_n = {arm: sorted(int(r["n"]) for r in hand if r["arm"] == arm)
              for arm in ("llada", "dream")}
    if hand_n["llada"] != [n for n in range(1, P10C_N_WORKSHEET + 1) if n not in LLADA_DROPPED]:
        problems.append(f"step18f_hand_eval.csv holds {len(hand_n['llada'])} LLaDA items, "
                        f"not the 59 labelled ones")
    if hand_n["dream"] != list(range(1, 61)):
        problems.append(f"step18f_hand_eval.csv holds {len(hand_n['dream'])} Dream items, not 60")
    n_rare, n_rest = len(draw["rare"]), len(draw["rest"])
    say(f"    pilot rows kept {draw['rows']} (skipped: "
        + (", ".join(f"{k} {v}" for k, v in sorted(draw["skipped"].items())) or "none")
        + f"); wrong and not degenerate {draw['wrong']}")
    say(f"    stratum R (step-10 locked_in / interleaving, all taken)  {n_rare}")
    say(f"    stratum O (the rest, {P10C_N_WORKSHEET - n_rare} drawn at random)          {n_rest}")
    say(f"    the re-run draw equals the answer key, item for item: "
        f"{'yes' if got == want else 'NO'}")
    for line in problems:
        say(f"      {line}")
    if problems:
        say("    FAIL")
        say("")
        say("  LOCK 2 FAILED. The sampling design is not known exactly, so no weighted")
        say("  LLaDA rate can be computed. Nothing written.")
        return finish(ctx, 1)
    say("    PASS")
    say("")

    # --- LOCK 3 ---------------------------------------------------------------
    rule("-")
    say("  LOCK 3 - step 18e, reproduced by its own imported functions")
    rule("-")
    e = load_18e(ctx.p(SCRIPT_18E))
    problems = []
    try:
        dream = e.wrong(e.load(ctx.p(IN_DREAM_MODES), "Dream"))
    except _Stopped as stop:
        problems.append(str(stop))
        dream = []
    bad = sum(1 for r in dream if e.classify(r, e.CUTS_LLADA, gate1_fixed=False) != r["mode"])
    cons: Dict[str, Tuple[int, str]] = {}
    for r in read_csv(ctx.p(IN_DREAM_CONSENSUS)):
        if r.get("consensus") and r.get("qid"):
            cons[r["qid"]] = (int(r["n"]), r["consensus"])
    by_qid = {r["qid"]: r for r in dream}
    joined = [(n, lab, by_qid[q]) for q, (n, lab) in cons.items() if q in by_qid]
    pool = [(n, lab, r) for n, lab, r in joined if not e.upstream(r, e.CUTS_LLADA)]
    upstream = [(n, lab, r) for n, lab, r in joined if e.upstream(r, e.CUTS_LLADA)]
    fittable = sum(1 for _n, lab, _r in pool if lab in ("L", "C"))
    w = e.make_weights(joined, dream)
    shares = e.arm_share_table(dream, e.CUTS_LLADA)
    best, feasible = e.fit(pool, w, e.CUTS_LLADA, shares)
    lines_needed: List[str] = [
        f"  Dream {len(dream):6d} wrong answers",
        f"    {'Dream':<6} {len(dream) - bad:6d} / {len(dream):<6d} reproduced",
        f"  {len(joined)}/{len(cons)} consensus items joined to a Dream row.",
        f"  {len(pool)} items reach the cuts; {len(upstream)} are decided upstream.",
        f"    of those, {fittable} have consensus L or C - the only two verdicts",
        f"    feasible grid points   {len(feasible)} of {len(e.STABLE_GRID) * len(e.CANDS_GRID)}",
    ]
    loo: List[dict] = []
    loo_picks: Counter = Counter()
    s_pick = c_pick = None
    in_hits = loo_hits = 0
    if not best:
        problems.append("18e's criterion finds no feasible pair on these inputs")
    else:
        rec, _size, s_pick, neg_c, prec, share = best
        c_pick = -neg_c
        cuts_new = dict(e.CUTS_LLADA, s_cut=s_pick, c_cut=c_pick)
        in_hits = sum(1 for _n, lab, r in pool if lab in ("L", "C")
                      and (e.cut_verdict(r, cuts_new) == "locked_in") == (lab == "L"))
        for i, (n, lab, r) in enumerate(pool):        # 18e's leave-one-out, verbatim
            if lab not in ("L", "C"):
                continue
            b = fit_18e(e, pool[:i] + pool[i + 1:], w, shares)
            pred = None
            if b:
                loo_picks[b] += 1
                pred = e.cut_verdict(r, dict(e.CUTS_LLADA, s_cut=b[0], c_cut=b[1]))
                loo_hits += (pred == "locked_in") == (lab == "L")
            loo.append(dict(n=n, qid=r["qid"], label=lab, stratum=r["mode"],
                            weight=w[r["qid"]], pick=list(b) if b else None,
                            prediction=pred))
        lines_needed += [
            f"    chosen                 s={s_pick:.2f}  c={c_pick:.1f}   precision "
            f"{prec:.3f}  recall {rec:.3f}  share {share:.1%}",
            f"    in-sample            {in_hits}/{fittable} = {in_hits / fittable:.1%}",
            f"    leave-one-out        {loo_hits}/{fittable} = {loo_hits / fittable:.1%}"
            f"   <- the honest number"]
        for (s2, c2), k in loo_picks.most_common(5):
            lines_needed.append(f"      s={s2:.2f} c={c2:.1f}   {k:3d} folds"
                                + ("   <- the full-sample pick"
                                   if (s2, c2) == (s_pick, c_pick) else ""))
    report_lines = {ln.rstrip() for ln in
                    ctx.p(IN_18E_REPORT).read_text(encoding="utf-8").splitlines()}
    missing = [ln for ln in lines_needed if ln.rstrip() not in report_lines]
    if bad:
        problems.append(f"{bad} Dream rows are not reproduced by 18e's classify() "
                        f"with gate 1 off")
    by_n_cons = {n: (q, lab) for q, (n, lab) in cons.items()}
    for r in hand:
        if r["arm"] != "dream":
            continue
        q_lab = by_n_cons.get(int(r["n"]))
        if q_lab != (r["qid"], r["consensus"]) or r["qid"] not in by_qid:
            problems.append(f"dream hand item #{r['n']} does not match the consensus "
                            f"CSV and a Dream wrong answer")
        if _bool(r["excluded"]) != (int(r["n"]) in DREAM_NOT_INDEPENDENT):
            problems.append(f"dream hand item #{r['n']}: 18f's 'excluded' flag differs "
                            f"from {DREAM_NOT_INDEPENDENT}")
    for ln in missing:
        problems.append(f"not in the 18e report: {ln.strip()!r}")
    cuts_json = json.loads(ctx.p(IN_18E_JSON).read_text(encoding="utf-8"))
    if best:
        expect = dict(s_cut=s_pick, c_cut=c_pick, n_fit=fittable,
                      loo=round(loo_hits / fittable, 4), in_sample=round(in_hits / fittable, 4))
        found = dict(s_cut=cuts_json["cuts"]["s_cut"], c_cut=cuts_json["cuts"]["c_cut"],
                     n_fit=cuts_json["n_fit"], loo=cuts_json["loo_agreement"],
                     in_sample=cuts_json["in_sample_agreement"])
        if expect != found:
            problems.append(f"step18e_dream_cuts.json says {found}, the re-run gives {expect}")
    say(f"    Dream wrong answers {len(dream):,}; gate 1 off reproduces "
        f"{len(dream) - bad:,} / {len(dream):,} stored modes")
    say(f"    sheet items joined {len(joined)} / {len(cons)}; reach the cuts {len(pool)}; "
        f"fittable (L or C) {fittable}")
    if best:
        say(f"    pick s={s_pick:.2f} c={c_pick:.1f}; feasible pairs {len(feasible)}; "
            f"in-sample {in_hits}/{fittable}; leave-one-out {loo_hits}/{fittable}")
    say(f"    lines of the certified 18e report found verbatim: "
        f"{len(lines_needed) - len(missing)} / {len(lines_needed)}")
    for line in problems[:20]:
        say(f"      {line}")
    if problems:
        say("    FAIL")
        say("")
        say("  LOCK 3 FAILED. These are not step 18e's inputs, or not its code.")
        say("  Nothing written.")
        return finish(ctx, 1)
    say("    PASS")
    say("")

    # --- LOCK 4 ---------------------------------------------------------------
    rule("-")
    say("  LOCK 4 - the vectorised fit picks what 18e's fit() picks")
    rule("-")
    sheet = sorted(joined, key=lambda t: t[0])           # sheet order, by item number
    sheet_by_n = {n: (n, lab, r) for n, lab, r in sheet}
    reach = {n for n, _lab, _r in pool}
    strata = {}
    for n, _lab, r in sheet:
        strata.setdefault(r["mode"], []).append(n)
    vf_items = list(sheet)
    vf_index = {n: k for k, (n, _lab, _r) in enumerate(vf_items)}
    vf = VectorFit(e, vf_items, w, shares)

    def as_pool(ns: Sequence[int]) -> List[tuple]:
        return [sheet_by_n[n] for n in ns if n in reach]

    checks = []
    pool_order = [n for n, _lab, _r in pool]
    checks.append(("the full pool", pool_order))
    for n in pool_order:
        if sheet_by_n[n][1] in ("L", "C"):
            checks.append((f"pool without #{n}", [m for m in pool_order if m != n]))
    rng = np.random.default_rng(BOOT_SEED)
    for k in range(ctx.lock4_pools):
        checks.append((f"random pool {k + 1}", [n for n in resample_sheet(strata, rng)
                                                if n in reach]))
    disagree = []
    for name, ns in checks:
        a = fit_18e(e, as_pool(ns), w, shares)
        b = vf.pick([vf_index[n] for n in ns])
        if a != b:
            disagree.append(f"{name}: 18e {a}, vectorised {b}")
    say(f"    pools compared {len(checks)} (full 1, leave-one-out {fittable}, random "
        f"{ctx.lock4_pools}); different picks {len(disagree)}")
    for line in disagree[:10]:
        say(f"      {line}")
    if disagree:
        say("    FAIL")
        say("")
        say("  LOCK 4 FAILED. The procedure bootstrap cannot use the vectorised fit.")
        say("  Nothing written.")
        return finish(ctx, 1)
    say("    PASS")
    say("")

    # --- the hand-labelled items --------------------------------------------------
    llada_items, dream_items = [], []
    dream_mode = {r["qid"]: r["mode"] for r in dream}
    for r in hand:
        item = dict(arm=r["arm"], n=int(r["n"]), dataset=r["dataset"], qid=r["qid"],
                    consensus=r["consensus"],
                    fired={x: _bool(r[f"fired_{x}"]) for x in RULES})
        if r["arm"] == "llada":
            item["stratum"] = "R" if key[item["n"]]["code_label"] in P10C_RARE else "O"
            llada_items.append(item)
        elif r["arm"] == "dream":
            item["stratum"] = dream_mode.get(r["qid"], "?")
            item["excluded"] = item["n"] in DREAM_NOT_INDEPENDENT
            dream_items.append(item)

    # LLaDA design weights: inverse inclusion probability over LABELLED items
    labelled = Counter(it["stratum"] for it in llada_items)
    pop_llada = {"R": n_rare, "O": n_rest}
    w_llada = {s: pop_llada[s] / labelled[s] for s in pop_llada if labelled[s]}
    unlabelled = [n for n in sorted(key) if n not in {it["n"] for it in llada_items}]
    # Dream: 18c / 18e's post-stratified weights over step 17d's modes
    pop_dream = Counter(r["mode"] for r in dream)
    n_wrong = len(dream)
    scored = [it for it in dream_items if not it["excluded"]]
    on_scored = Counter(it["stratum"] for it in scored)
    w_dream_a = {m: (pop_dream[m] / n_wrong) / on_scored[m] for m in on_scored}
    on_sheet = Counter(it["stratum"] for it in dream_items)
    w_dream_60 = {m: (pop_dream[m] / n_wrong) / on_sheet[m] for m in on_sheet}

    # --- AUDIT A ------------------------------------------------------------------
    rule("-")
    say("  AUDIT A - gate 2 (interleaving), population-weighted")
    rule("-")
    say("  A fire = the gold held in some round and absent from the final answer (18f).")
    say("  precision (L/I/C): over items whose consensus is L, I or C (18f's criterion);")
    say("  precision (all): fires on X counted as false; recall: share of I items found.")
    say("")
    a_llada = audit_gate(llada_items, w_llada)
    a_dream = audit_gate(scored, w_dream_a)
    say(f"    LLaDA  population: {n_rare + n_rest} pilot wrong answers (R {n_rare}, O {n_rest});")
    say(f"           labelled R {labelled['R']}, O {labelled['O']} (unlabelled: "
        + ", ".join(f"#{n}" for n in unlabelled) + ");"
        f" weights R {w_llada.get('R', 0):.3f}, O {w_llada.get('O', 0):.3f}")
    say(f"    Dream  population: {n_wrong:,} wrong answers in {len(pop_dream)} step-17d "
        f"strata; scored {len(scored)} (#33 excluded, as in 18f)")
    say("")
    say("    arm    matcher  precision (L/I/C)       precision (all)         "
        "recall")
    for arm, res in (("LLaDA", a_llada), ("Dream", a_dream)):
        for rule_name in RULES:
            r = res[rule_name]
            cells = []
            for k in ("precision_lic", "precision_all", "recall"):
                p, ci = r["point"][k], r["interval"][k]
                cells.append("   n/a" if p is None else
                             f"{p:5.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}]"
                             if ci["lo"] is not None else f"{p:5.3f} [n/a]")
            say(f"    {arm:<6} {rule_name:<8} {cells[0]:<23} {cells[1]:<23} {cells[2]}")
    say("")
    say("    interleaving share of wrong answers (weighted):  hand labels  /  gate")
    for arm, res in (("LLaDA", a_llada), ("Dream", a_dream)):
        for rule_name in RULES:
            r = res[rule_name]["point"]
            say(f"    {arm:<6} {rule_name:<8} {100 * r['share_hand']:5.1f}%  /  "
                f"{100 * r['share_gate']:5.1f}%")
    say("")
    say("    raw counts:  I items | fires on I | fires on L/C | fires on X")
    for arm, res in (("LLaDA", a_llada), ("Dream", a_dream)):
        for rule_name in RULES:
            c = res[rule_name]["raw"]
            say(f"    {arm:<6} {rule_name:<8} {c.get('I', 0):3d} | {c.get('tp', 0):3d} | "
                f"{c.get('fire_LC', 0):3d} | {c.get('fire_X', 0):3d}")
    c0 = a_llada["M0"]["raw"]
    tp0, fires0 = c0.get("tp", 0), c0.get("tp", 0) + c0.get("fire_LC", 0)
    say("")
    note = (f"continuity with 18d (LLaDA, the gate as shipped): 18d printed raw precision "
            f"5/9 (5/7 without X) and recall 5/6; M0 here gives "
            f"{tp0}/{fires0 + c0.get('fire_X', 0)} ({tp0}/{fires0} without X) and recall "
            f"{tp0}/{c0.get('I', 0)}. A difference can come only from 18f's run-2 rule: a "
            f"round match counts only when the final answer does not match.")
    for line in textwrap.wrap(note, 74):
        say("    " + line)
    say("")

    # --- AUDIT B ------------------------------------------------------------------
    rule("-")
    say("  AUDIT B - Dream locked_in: out-of-sample (leave-one-out) precision")
    rule("-")
    pred_l = {d["n"]: d["prediction"] == "locked_in" for d in loo}
    loo_n = {d["n"] for d in loo}
    groups = {}
    for m in sorted(strata):
        rows = np.array([[pred_l.get(n, False) and sheet_by_n[n][1] == "L",
                          pred_l.get(n, False),
                          n in loo_n and sheet_by_n[n][1] == "L"] for n in strata[m]],
                        dtype=float)
        groups[m] = (w[sheet_by_n[strata[m][0]][2]["qid"]], rows)
    observed, boot = stratified_sums(groups, EVAL_DRAWS, BOOT_SEED)
    p_loo, r_loo = float(ratio(observed[0], observed[1])), float(ratio(observed[0], observed[2]))
    eval_p, eval_r = interval(ratio(boot[:, 0], boot[:, 1])), interval(ratio(boot[:, 0], boot[:, 2]))
    prec_in, rec_in, _sz = e.score(pool, w, dict(e.CUTS_LLADA, s_cut=s_pick, c_cut=c_pick))

    # the procedure bootstrap: the whole leave-one-out refit inside every draw
    rng = np.random.default_rng(BOOT_SEED)
    proc_p, proc_r = np.full(ctx.proc_draws, np.nan), np.full(ctx.proc_draws, np.nan)
    for d in range(ctx.proc_draws):
        ns = [n for n in resample_sheet(strata, rng) if n in reach]
        copies = Counter(ns)
        tp = pp = pos = 0.0
        for n in sorted(copies):
            lab, r = sheet_by_n[n][1], sheet_by_n[n][2]
            if lab not in ("L", "C"):
                continue
            pick = vf.pick([vf_index[m] for m in ns if m != n])   # every copy left out
            said_l = pick is not None and e.cut_verdict(
                r, dict(e.CUTS_LLADA, s_cut=pick[0], c_cut=pick[1])) == "locked_in"
            wt = copies[n] * w[r["qid"]]
            tp += wt * (said_l and lab == "L")
            pp += wt * said_l
            pos += wt * (lab == "L")
        proc_p[d] = tp / pp if pp else np.nan
        proc_r[d] = tp / pos if pos else np.nan
    proc_pi, proc_ri = interval(proc_p), interval(proc_r)
    no_pred = sum(1 for d in loo if d["prediction"] is None)

    def fmt(ci):
        return "n/a" if ci["lo"] is None else f"[{ci['lo']:.3f}, {ci['hi']:.3f}]"

    say(f"    cuts s={s_pick:.2f} c={c_pick:.1f}; {fittable} fittable items; weights = 18e's")
    say(f"    in-sample (18e)            precision {prec_in:.3f}   recall {rec_in:.3f}")
    say(f"    leave-one-out              precision {p_loo:.3f}   recall {r_loo:.3f}"
        f"   agreement {loo_hits}/{fittable}" + (f"   (folds with no fit: {no_pred})"
                                                   if no_pred else ""))
    say(f"      primary interval   (items resampled, LOO predictions fixed, {EVAL_DRAWS:,})")
    say(f"                         precision {fmt(eval_p)}   recall {fmt(eval_r)}")
    say(f"      secondary interval (the LOO refit inside every draw, {ctx.proc_draws:,})")
    say(f"                         precision {fmt(proc_pi)}   recall {fmt(proc_ri)}"
        + (f"   (undefined draws {proc_pi['undefined']})" if proc_pi["undefined"] else ""))
    say(f"    optimism (in-sample - LOO precision)  {prec_in - p_loo:+.3f}")
    say("")
    lo_vals = [x["lo"] for x in (eval_p, proc_pi) if x["lo"] is not None]
    if np.isnan(p_loo):
        reading = ("undefined: no leave-one-out fold predicted locked_in, so there is no "
                   "out-of-sample precision to read")
    elif p_loo >= MIN_PRECISION_CRITERION:
        reading = "the out-of-sample precision is consistent with the criterion"
        if lo_vals and min(lo_vals) < MIN_PRECISION_CRITERION:
            reading += (f"; the interval reaches below {MIN_PRECISION_CRITERION:.2f}, so sixty "
                        "items cannot establish it - 23g's enlarged sample tests it again")
    else:
        reading = (f"the out-of-sample precision is below {MIN_PRECISION_CRITERION:.2f}; "
                   "60 items cannot establish the criterion - 23g's enlarged sample tests it "
                   "again. Nothing is refitted in 23d")
    for i, line in enumerate(textwrap.wrap(f"reading (pre-registered): {reading}.", 72)):
        say(("    " if i == 0 else "      ") + line)
    say("")

    # --- write -----------------------------------------------------------------
    rule("-")
    say("  WRITING")
    rule("-")
    out = dict(
        step=STEP, preregistration=PREREG,
        settings=dict(seed=BOOT_SEED, eval_draws=EVAL_DRAWS, proc_draws=ctx.proc_draws,
                      lock4_random_pools=ctx.lock4_pools, interval="percentile 95%",
                      rules=list(RULES), dream_not_independent=list(DREAM_NOT_INDEPENDENT)),
        inputs={r: manifest["outputs"][r]["sha256"] for r in FROZEN_INPUTS},
        design=dict(
            llada=dict(source="step 10c: stratum R forced in, stratum O a seeded random "
                              "sample; reproduced by LOCK 2",
                       population=dict(R=n_rare, O=n_rest), labelled=dict(labelled),
                       unlabelled=unlabelled, weights=w_llada,
                       items={str(it["n"]): it["stratum"] for it in llada_items}),
            dream=dict(source="step 18's quotas by step-17d mode; post-stratified weights "
                              "(18c, 18e)",
                       population=dict(pop_dream), n_wrong=n_wrong,
                       weights_all60=w_dream_60, weights_scored=w_dream_a,
                       items={str(it["n"]): it["stratum"] for it in dream_items})),
        audit_a=dict(llada=a_llada, dream=a_dream),
        audit_b=dict(cuts=dict(s_cut=s_pick, c_cut=c_pick), fittable=fittable,
                     in_sample=dict(precision=prec_in, recall=rec_in),
                     loo=dict(precision=_num(p_loo), recall=_num(r_loo), agreement=loo_hits,
                              folds_without_fit=no_pred),
                     interval_primary=dict(precision=eval_p, recall=eval_r),
                     interval_secondary=dict(precision=proc_pi, recall=proc_ri),
                     criterion=MIN_PRECISION_CRITERION, reading=reading,
                     loo_items=loo, loo_picks={f"{s:.2f}/{c:.1f}": k
                                               for (s, c), k in loo_picks.items()}),
    )
    path_json = ctx.p(OUT_JSON)
    path_json.parent.mkdir(parents=True, exist_ok=True)
    path_json.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    path_items = ctx.p(OUT_ITEMS)
    loo_by_n = {d["n"]: d for d in loo}
    with open(path_items, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["arm", "n", "dataset", "qid", "stratum", "weight", "consensus",
                     "fired_M3", "fired_M0", "audit_a_scored", "reaches_cuts",
                     "loo_pick", "loo_prediction"])
        for it in llada_items:
            wr.writerow(["llada", it["n"], it["dataset"], it["qid"], it["stratum"],
                         repr(w_llada[it["stratum"]]), it["consensus"], it["fired"]["M3"],
                         it["fired"]["M0"], True, "", "", ""])
        for it in dream_items:
            d = loo_by_n.get(it["n"], {})
            pick = d.get("pick")
            wr.writerow(["dream", it["n"], it["dataset"], it["qid"], it["stratum"],
                         repr(w_dream_60[it["stratum"]]), it["consensus"],
                         it["fired"]["M3"], it["fired"]["M0"], not it["excluded"],
                         it["n"] in reach, "" if not pick else f"{pick[0]:.2f}/{pick[1]:.1f}",
                         d.get("prediction") or ""])
    for path in (path_json, path_items):
        say(f"    {freeze.rel(path, ctx.root)}")
    say("")
    rule()
    say("  STEP 23d-2 COMPLETE - both owed audits computed.")
    say("  Next: 23d-3 (kappa), once the labmate's two answer sheets are back and sealed.")
    rule()
    return finish(ctx, 0)


# ===========================================================================
#  Regression tests:  python scripts/step23d_audits.py --test
# ===========================================================================
def _load_fresh(path: Path, tag: str):
    """A separate instance of a script module (fixtures run 18e's own main())."""
    name = f"_step23d_fixture_{tag}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    return module


def _draw_10c_original(rows: List[dict]) -> List[dict]:
    """The worksheet lines of step10c_confound_check.py, copied verbatim (fixture)."""
    wrong = [r for r in rows if not r["correct"] and r["mode"] != "degenerate"]
    rng = random.Random(20260909)
    rare = [r for r in wrong if r["mode"] in ("locked_in", "interleaving")]
    rest = [r for r in wrong if r not in rare]
    rng.shuffle(rest)
    sample = rare + rest[: max(0, 60 - len(rare))]
    rng.shuffle(sample)                      # so modes are not grouped
    return sample


def _synthetic_repo(root: Path, script_18e: Path) -> Ctx:
    """A small repo: the pilot (300 trajectories), the LLaDA key drawn by 10c's own
    lines, a Dream arm whose 18e outputs are written by 18e's own main()."""
    rnd = random.Random(7)
    tab = root / "outputs" / "tables"
    tab.mkdir(parents=True)
    (root / "scripts").mkdir()
    shutil.copyfile(script_18e, root / SCRIPT_18E)
    pilot = root / PILOT_DIR
    pilot.mkdir(parents=True)

    # --- the pilot: 300 trajectories, step 10's modes, records -----------------
    modes10, rows10, records = [], [], set()
    choices = (["locked_in"] * 8 + ["interleaving"] * 5 + ["inconsistent"] * 22
               + ["unclassified"] * 30 + ["untestable"] * 2 + ["degenerate"] * 9)
    for ds in P10C_DATASETS:
        for i in range(P10C_N_PER_DATASET):
            qid = f"{ds[:2]}{i:03d}"
            correct = rnd.random() < 0.5
            mode = "correct" if correct else rnd.choice(choices)
            empty = i == 7                         # one answer with no content position
            final = np.array([2, 2, 2, 2] if empty else [5, 6, 7, 2], dtype=np.int32)
            logging_patch.Trajectory(
                pred_ids=np.zeros((2, 4), np.int32), pred_probs=np.zeros((2, 4), np.float32),
                entropy=np.zeros((2, 4), np.float32), mask_state=np.zeros((2, 4), np.uint8),
                final_ids=final, steps=config.DENOISING_STEPS, gen_length=config.GEN_LENGTH,
                block_length=config.BLOCK_LENGTH, mask_id=9, eos_id=2,
            ).save(pilot / f"{ds}_{qid}.npz")
            modes10.append(dict(dataset=ds, qid=qid, correct=str(correct), mode=mode))
            if i != 13:                            # one trajectory without a record
                records.add((ds, qid))
            if (ds, qid) in records and not empty:
                rows10.append(dict(dataset=ds, qid=qid, correct=correct, mode=mode))
    with open(tab / "step10_modes.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["dataset", "qid", "correct", "mode"])
        wr.writeheader()
        wr.writerows(modes10)
    rows10.sort(key=lambda r: f"{r['dataset']}_{r['qid']}")       # sorted glob order
    sample = _draw_10c_original(rows10)
    with open(tab / "step10c_answer_key.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["n", "dataset", "qid", "code_label"])
        for n, r in enumerate(sample, 1):
            wr.writerow([n, r["dataset"], r["qid"], r["mode"]])

    # --- Dream: an arm, the 60-item sheet, the consensus ----------------------------
    e = _load_fresh(root / SCRIPT_18E, f"gen{rnd.random():.6f}")
    dream_rows = []
    for i in range(3000):
        kind = rnd.choices("LCIX", weights=(48, 40, 5, 7))[0]
        if kind == "L":
            s, c = rnd.uniform(0.60, 1.0), round(rnd.uniform(1.5, 3.0), 2)
        else:
            s, c = rnd.uniform(0.05, 0.70), round(rnd.uniform(2.6, 5.5), 2)
        r = dict(qid=f"q{i:05d}", dataset=rnd.choice(("triviaqa", "hotpotqa")),
                 stable_top3=round(s, 2), cands_top3=c,
                 q_overlap=0.9 if kind == "X" else 0.1, copy_run=8 if kind == "X" else 1,
                 correct=False, truncated=kind == "X" and i % 5 == 0,
                 gold_ever=kind == "I", gold_testable=rnd.random() > 0.04, bad=False)
        r["mode"] = e.classify(r, e.CUTS_LLADA, gate1_fixed=False)
        r["kind"] = kind
        dream_rows.append(r)
    cols = ["dataset", "qid", "correct", "mode", "stable_top3", "cands_top3", "q_overlap",
            "copy_run", "truncated", "gold_ever", "gold_testable"]
    with open(tab / "step17d_dream_modes.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(cols)
        for r in dream_rows:
            wr.writerow([r[c] for c in cols])
        for i in range(500):                        # correct answers are in the file too
            wr.writerow(["triviaqa", f"c{i:05d}", True, "correct", 0.9, 1.5, 0.1, 1,
                         False, False, True])
    quota = {"locked_in": 18, "inconsistent": 15, "interleaving": 12, "echo": 8,
             "untestable": 4, "degenerate": 3}
    picked, by_mode = [], {}
    for r in dream_rows:
        by_mode.setdefault(r["mode"], []).append(r)
    for m, k in quota.items():
        picked += rnd.sample(by_mode.get(m, []), min(k, len(by_mode.get(m, []))))
    rest = [r for r in dream_rows if r not in picked]
    picked += rnd.sample(rest, 60 - len(picked))
    rnd.shuffle(picked)
    with open(tab / "step18c_consensus.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["n", "qid", "dataset", "ankur", "claude", "agree", "consensus", "source"])
        for n, r in enumerate(picked, 1):
            lab = r["kind"]
            wr.writerow([n, r["qid"], r["dataset"], lab, lab, True, lab, "agreed"])

    # --- 18f's hand evaluation: LLaDA 59, Dream 60 ----------------------------------
    rules4 = ("M0", "M1", "M2", "M3")
    with open(tab / "step18f_hand_eval.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["arm", "n", "dataset", "qid", "consensus", "excluded"]
                    + [f"{p}_{x}" for p in ("round", "testable", "final", "fired")
                       for x in rules4])
        for n, r in enumerate(sample, 1):
            if n == 11:
                continue                            # dropped, as in the real round
            lab = ("I" if r["mode"] == "interleaving" and n % 4 else
                   "L" if r["mode"] == "locked_in" else rnd.choice("LCCX"))
            f0 = lab == "I" and n % 3 != 0 or (lab == "X" and n % 7 == 0)
            f3 = f0 or (lab in "IC" and n % 5 == 0)
            wr.writerow(["llada", n, r["dataset"], r["qid"], lab, False] + [-1] * 4
                        + [True] * 4 + [False] * 4 + [f0, f0, f0, f3])
        for n, r in enumerate(picked, 1):
            lab = r["kind"]
            f0 = lab == "I"
            f3 = f0 or (lab == "C" and n % 9 == 0)
            wr.writerow(["dream", n, r["dataset"], r["qid"], lab, n == 33] + [-1] * 4
                        + [True] * 4 + [False] * 4 + [f0, f0, f0, f3])

    # --- step 18e's certified outputs, written by 18e's own main() -------------------
    e.DREAM_CSV = tab / "step17d_dream_modes.csv"
    e.CONSENSUS_CSV = tab / "step18c_consensus.csv"
    e.LLADA_CSVS = [tab / "absent_llada.csv"]
    e.LLADA_CAL_CSV = tab / "absent_llada_cal.csv"
    e.LLADA_KEY_CSV = tab / "absent_llada_key.csv"
    e.OUT_CSV = tab / "step18e_dream_modes.csv"
    e.CUTS_JSON = tab / "step18e_dream_cuts.json"
    e.REPORT_PATH = root / IN_18E_REPORT
    try:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            e.main()
    except SystemExit:
        pass

    ctx = Ctx(root=root, manifest=tab / freeze.MANIFEST_NAME,
              records=lambda: set(records))
    _write_manifest(ctx)
    return ctx


def _write_manifest(ctx: Ctx) -> None:
    """A step-23c-shaped manifest for the synthetic repo (rewritten after tampering)."""
    tab = ctx.p("outputs/tables")
    outputs = {r: dict(sha256=freeze.sha256_file(ctx.p(r))[0],
                       bytes=ctx.p(r).stat().st_size) for r in FROZEN_INPUTS}
    raw = ctx.p("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    cache = raw / "cache.json"
    if not cache.exists():
        cache.write_text("{}\n", encoding="utf-8")
    entries = [dict(path=freeze.rel(p, ctx.root), sha256=freeze.sha256_file(p)[0],
                    bytes=p.stat().st_size) for p in sorted(ctx.p(PILOT_DIR).glob("*.npz"))]
    traj_list = tab / freeze.TRAJ_LIST_NAME
    freeze.write_lines_atomic(traj_list, [json.dumps(x, sort_keys=True) for x in entries],
                              overwrite=True)
    manifest = dict(schema=freeze.SCHEMA_VERSION, frozen_by=freeze.FREEZE_STEP,
                    outputs=outputs,
                    raw_caches={freeze.rel(cache, ctx.root): dict(
                        sha256=freeze.sha256_file(cache)[0], bytes=cache.stat().st_size)},
                    trajectories=dict(list=freeze.rel(traj_list, ctx.root),
                                      list_sha256=freeze.sha256_file(traj_list)[0],
                                      count=len(entries)),
                    code=dict(src={}, scripts={SCRIPT_18E: freeze.sha256_file(
                        ctx.p(SCRIPT_18E))[0]}))
    ctx.manifest.write_text(json.dumps(manifest), encoding="utf-8")


def _quiet(fn, *args):
    import contextlib
    import io
    _lines.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        code = fn(*args)
    return code, list(_lines)


def _test() -> int:
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {'PASS' if good else 'FAIL'}  {name}"
              + (f"   [{detail}]" if detail and not good else ""))

    print("Step 23d-2 regression tests")
    print("")
    script_18e = REPO / SCRIPT_18E
    if not script_18e.is_file():
        print(f"  {SCRIPT_18E} not found - the tests import the certified 18e script.")
        return 1

    # 1-4: the estimators, on cases that can be checked by hand
    items = ([dict(stratum="R", consensus="I", fired={"M3": True, "M0": True})] * 2
             + [dict(stratum="R", consensus="C", fired={"M3": True, "M0": False})]
             + [dict(stratum="O", consensus="I", fired={"M3": False, "M0": False})]
             + [dict(stratum="O", consensus="X", fired={"M3": True, "M0": False})]
             + [dict(stratum="O", consensus="L", fired={"M3": False, "M0": False})] * 3)
    res = audit_gate(items, {"R": 1.0, "O": 3.0})
    p = res["M3"]["point"]
    # tp 2 (R); fires on L/I/C 3 (R); fires 3 + 3 (X in O); I weight 2 + 3 = 5
    check("weighted precision over L/I/C = 2/3", abs(p["precision_lic"] - 2 / 3) < 1e-12)
    check("weighted precision counting X = 2/6", abs(p["precision_all"] - 2 / 6) < 1e-12)
    check("weighted recall = 2/5 (the O item weighs 3)", abs(p["recall"] - 2 / 5) < 1e-12)
    ci = res["M3"]["interval"]["recall"]
    check("the bootstrap interval brackets the estimate", ci["lo"] <= p["recall"] <= ci["hi"])
    again = audit_gate(items, {"R": 1.0, "O": 3.0})
    check("the bootstrap is seeded (identical on a second run)", again == res)
    none_fire = [dict(stratum="R", consensus="L", fired={"M3": False, "M0": False})]
    check("an undefined rate is None, never 0",
          audit_gate(none_fire, {"R": 1.0})["M3"]["point"]["precision_lic"] is None)

    # One synthetic repo, built once (18e's own main() runs inside it); every test
    # below works on a fresh copy of it.
    base_dir = tempfile.TemporaryDirectory()
    base = _synthetic_repo(Path(base_dir.name) / "repo", script_18e)

    def fresh(td: str) -> Ctx:
        root = Path(td) / "repo"
        shutil.copytree(base.root, root)
        return Ctx(root=root, manifest=root / "outputs" / "tables" / freeze.MANIFEST_NAME,
                   records=base.records, proc_draws=300, lock4_pools=40)

    check("the fixture's 18e run wrote its report and cuts",
          base.p(IN_18E_REPORT).exists() and base.p(IN_18E_JSON).exists())
    with tempfile.TemporaryDirectory() as td:
        ctx = fresh(td)

        # the full build
        code, lines = _quiet(build, ctx)
        check("BUILD passes on the synthetic repo", code == 0,
              next((l for l in lines if "FAILED" in l), ""))
        out = json.loads(ctx.p(OUT_JSON).read_text(encoding="utf-8")) if code == 0 else {}
        check("LOCK 4 compared the full, every LOO and 40 random pools: no different pick",
              any("different picks 0" in l for l in lines))
        b = out.get("audit_b", {})
        check("audit B: LOO precision within [0, 1] and both intervals present",
              0 <= b.get("loo", {}).get("precision", -1) <= 1
              and b.get("interval_primary", {}).get("precision", {}).get("lo") is not None
              and b.get("interval_secondary", {}).get("precision", {}).get("lo") is not None)
        design = out.get("design", {}).get("llada", {})
        pop, lab, wts = (design.get(k, {}) for k in ("population", "labelled", "weights"))
        check("LLaDA design: each stratum weighs N / n_labelled; only #11 unlabelled",
              design.get("unlabelled") == [11] and all(
                  abs(wts.get(s, 0) - pop.get(s, 0) / lab.get(s, 1)) < 1e-12 for s in ("R", "O"))
              and pop.get("R") == sum(1 for r in csv.DictReader(open(
                  ctx.p(IN_LLADA_KEY), encoding="utf-8")) if r["code_label"] in P10C_RARE),
              f"{design.get('weights')}")
        first = (ctx.p(OUT_JSON).read_bytes(), ctx.p(OUT_ITEMS).read_bytes())
        code, _lines = _quiet(build, ctx)
        check("a rerun reproduces the JSON and the item table byte for byte",
              code == 0 and first == (ctx.p(OUT_JSON).read_bytes(),
                                      ctx.p(OUT_ITEMS).read_bytes()))

    # every LOCK stops the run, and nothing is written
    def broken(tamper, want_lock, refreeze=True):
        with tempfile.TemporaryDirectory() as td:
            ctx = fresh(td)
            tamper(ctx)
            if refreeze:
                _write_manifest(ctx)
            code, lines = _quiet(build, ctx)
            stop = next((l for l in lines if "FAILED" in l), "")
            return (code == 1 and stop.strip().startswith(want_lock)
                    and not ctx.p(OUT_JSON).exists() and not ctx.p(OUT_ITEMS).exists()), stop

    def append_to(rel_path, text):
        def f(ctx):
            with open(ctx.p(rel_path), "a", encoding="utf-8") as fh:
                fh.write(text)
        return f

    good, stop = broken(append_to(IN_STEP10_MODES, "triviaqa,tr999,False,locked_in\n"),
                        "LOCK 1", refreeze=False)
    check("a table changed after the freeze stops at LOCK 1", good, stop)

    def drop_trajectory(ctx):
        next(iter(sorted(ctx.p(PILOT_DIR).glob("*.npz")))).unlink()
    good, stop = broken(drop_trajectory, "LOCK 1", refreeze=False)
    check("a missing pilot trajectory stops at LOCK 1", good, stop)

    def new_trajectory(ctx):
        src = next(iter(sorted(ctx.p(PILOT_DIR).glob("*.npz"))))
        shutil.copyfile(src, src.with_name("triviaqa_zz999.npz"))
    good, stop = broken(new_trajectory, "LOCK 1", refreeze=False)
    check("a new file among the frozen pilot trajectories stops at LOCK 1", good, stop)

    good, stop = broken(append_to(SCRIPT_18E, "\n# edited\n"), "LOCK 1", refreeze=False)
    check("an edited step-18e script stops at LOCK 1", good, stop)

    def swap_key(ctx):
        rows = list(csv.reader(open(ctx.p(IN_LLADA_KEY), encoding="utf-8", newline="")))
        rows[3][1:], rows[4][1:] = rows[4][1:], rows[3][1:]
        with open(ctx.p(IN_LLADA_KEY), "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
    good, stop = broken(swap_key, "LOCK 2")
    check("an answer key that is not 10c's draw stops at LOCK 2", good, stop)

    def relabel_10(ctx):
        rows = list(csv.reader(open(ctx.p(IN_STEP10_MODES), encoding="utf-8", newline="")))
        for r in rows[1:]:          # a row the draw sees: it has a record and content
            if r[2] == "False" and r[3] == "inconsistent" and r[1][-3:] not in ("007", "013"):
                r[3] = "locked_in"
                break
        with open(ctx.p(IN_STEP10_MODES), "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
    good, stop = broken(relabel_10, "LOCK 2")
    check("a step-10 mode that changes the strata stops at LOCK 2", good, stop)

    def edit_report(ctx):
        p = ctx.p(IN_18E_REPORT)
        text = p.read_text(encoding="utf-8")
        p.write_text(text.replace("leave-one-out        ", "leave-one-out       X", 1),
                     encoding="utf-8")
    good, stop = broken(edit_report, "LOCK 3")
    check("an 18e report that the re-run does not reproduce stops at LOCK 3", good, stop)

    def edit_cuts(ctx):
        p = ctx.p(IN_18E_JSON)
        cuts = json.loads(p.read_text(encoding="utf-8"))
        cuts["n_fit"] += 1
        p.write_text(json.dumps(cuts), encoding="utf-8")
    good, stop = broken(edit_cuts, "LOCK 3")
    check("an 18e cuts file that the re-run does not reproduce stops at LOCK 3", good, stop)

    base_dir.cleanup()
    print("")
    print("  ALL TESTS PASSED" if ok else "  SOME TESTS FAILED")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 23d-2: the two owed label audits")
    ap.add_argument("--test", action="store_true", help="regression tests, no data")
    args = ap.parse_args(argv)
    if args.test:
        return _test()
    return build(Ctx(root=config.REPO_ROOT))


if __name__ == "__main__":
    sys.exit(main())
