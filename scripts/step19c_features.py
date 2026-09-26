#!/usr/bin/env python3
"""
Step 19c - the feature matrix, both arms
========================================

    modal run modal_app.py::run_cpu --script step19c_features.py

CPU only, a few minutes (all 24,579 trajectories, read 32 at a time), free.
Writes the table every detector in Phases E-H reads. Changes no label.

WHAT IT PRODUCES
================
    step19c_features.csv          one row per generation, both arms: the keys
                                  and labels from step 19a, 23 trajectory
                                  features, and the 2 echo measures
    step19c_feature_registry.json every feature's group, role, screen values
                                  and FINAL role after screening

Feature definitions live in `src/features.py`, once. This script only runs them,
proves them against what is already published, and screens them.

THE LOCKS - nothing is written unless both pass
===============================================
LOCK 1  `features.label_measures` must reproduce `stable_top3`, `cands_top3`
        and `truncated` EXACTLY as stored in step19a_final_modes.csv, for every
        row of both arms. Those values assigned every failure mode in the
        project; a feature module that recomputed them even slightly
        differently would describe different trajectories from the ones the
        labels describe. Stored values went through csv as full-precision
        reprs, so exact equality is the right test.

LOCK 2  every trajectory must rebuild its own final answer from the logged
        arrays (the step 6 / 14 / 17d gate), and carry the decoder settings of
        its arm - LLaDA gen 64 / steps 64 / block 32, Dream gen 64 / steps 64
        with no blocks. Every file is being read anyway; re-checking costs
        nothing and catches a corrupted or misplaced file.

THE SCREENS
===========
Computed per arm; a flag fires if it fires on EITHER arm.

    NAN        share of rows where the feature is undefined (> 20% -> SPARSE)
    CONSTANT   coefficient of variation < 0.02 -> the schedule, not the model
    LENGTH     |Spearman with n_content| > 0.80 -> mostly answer length
    NEAR-COPY  |Spearman with stable_top3 or cands_top3| > 0.80 on WRONG
               answers -> inherits the definitional circularity; a DETECTOR
               feature that trips it is demoted and may not be used in any
               per-mode evaluation

DELIBERATELY NOT DONE: NO AUROCS
================================
No feature is scored against correctness here, and nothing is split by
correct/wrong or by mode except to define the NEAR-COPY population. Step 20's
LOCK requires the Ave Entropy definition to be fixed from TraceDet's text
BEFORE its AUROC is seen. Printing feature AUROCs now would show which entropy
variant lands in 62-65 first - the forking path that would make that LOCK
meaningless. Separation is measured in steps 20-23, not here.
"""

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from src import config, features, logging_patch
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is src/features.py saved next to src/config.py?")
    sys.exit(1)

WORKERS = 32
TABLE_CSV = config.TAB_DIR / "step19a_final_modes.csv"
OUT_CSV = config.TAB_DIR / "step19c_features.csv"
REGISTRY_JSON = config.TAB_DIR / "step19c_feature_registry.json"
REPORT_PATH = config.OUT_DIR / "step19c_features.txt"

LLADA_ROOT = config.TRAJ_DIR / "phasec" / config.RUN_TAG
DREAM_ROOT = (config.TRAJ_DIR / "phasec_dream"
              / f"dream_g{config.GEN_LENGTH}s{config.DENOISING_STEPS}_origin")
ROOT = {"llada": LLADA_ROOT, "dream": DREAM_ROOT}
SUBDIR = {"llada": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa_brief"},
          "dream": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa"}}
# (gen_length, steps, block_length) each arm was generated with.
DECODER = {"llada": (64, 64, 32), "dream": (64, 64, 64)}

NAN_SPARSE = 0.20
CV_MIN = 0.02
RHO_MAX = 0.80

_lines: list = []


def say(text: str = "") -> None:
    print(text, flush=True)
    _lines.append(text)


def rule(char: str = "=") -> None:
    say(char * 78)


def finish(code: int) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {REPORT_PATH}")
    sys.exit(code)


def rankdata(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=ranks) / counts)[inv]


def spearman(a, b) -> float:
    """Pairwise-complete Spearman: rows where either side is NaN are dropped."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def load_table() -> list:
    if not TABLE_CSV.exists():
        say(f"  {TABLE_CSV.name} not found. Run step 19a first.")
        finish(1)
    with open(TABLE_CSV, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def process(r: dict):
    """Load, gate, measure one row. Never raises - failures are returned and
    counted, so one bad file cannot hide in a crash traceback."""
    arm, ds, qid = r["arm"], r["dataset"], r["qid"]
    sub = SUBDIR.get(arm, {}).get(ds)
    if not sub:
        return r, "no-subdir", None, None
    path = ROOT[arm] / sub / f"{qid}.npz"
    if not path.exists():
        return r, "missing", None, None
    try:
        traj = logging_patch.Trajectory.load(path)
    except Exception as exc:                                 # pragma: no cover
        return r, f"unreadable: {type(exc).__name__}", None, None
    got = (int(traj.gen_length), int(traj.steps), int(traj.block_length))
    if got != DECODER[arm]:
        return r, f"decoder {got}", None, None
    if not np.array_equal(traj.reconstruct_final(), traj.final_ids):
        return r, "reconstruction", None, None
    return r, "ok", features.label_measures(traj), features.compute(traj)


def main() -> None:
    rule()
    say("  TRIAGE - Step 19c: the feature matrix, both arms")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}")
    rule()
    say("")
    say(f"  {len(features.REGISTRY)} trajectory features + "
        f"{len(features.TABLE_FEATURES)} echo measures joined from the table.")
    say("  No reveal-timing feature exists: step 19b found both schedules")
    say("  uninformative (LLaDA fixed, Dream a coin).")
    say("")
    say("    role               n   features")
    by_role = defaultdict(list)
    for name, (_g, role, _d) in {**features.REGISTRY,
                                  **features.TABLE_FEATURES}.items():
        by_role[role].append(name)
    for role in (features.DETECTOR, features.DEFINITIONAL, features.CONTROL,
                 features.BASELINE):
        names = by_role.get(role, [])
        say(f"    {role:<17} {len(names):3d}   " + ", ".join(names[:4])
            + (" ..." if len(names) > 4 else ""))
    say("")

    table = load_table()
    say(f"  {len(table)} rows in the step 19a table. Reading "
        f"{WORKERS} at a time...")
    results = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, res in enumerate(pool.map(process, table), 1):
            results.append(res)
            if i % 5000 == 0:
                say(f"    {i:6d} / {len(table)}")
    say("")

    # --- LOCK 2 --------------------------------------------------------------
    rule("-")
    say("  LOCK 2 - every file present, readable, on its arm's decoder, and")
    say("           rebuilding its own final answer")
    rule("-")
    status = Counter((r["arm"], s) for r, s, _l, _f in results)
    lock2 = True
    for arm in ("llada", "dream"):
        n = sum(c for (a, _s), c in status.items() if a == arm)
        ok = status[(arm, "ok")]
        say(f"    {arm:<6} {ok:6d} / {n:<6d} ok")
        for (a, s), c in sorted(status.items()):
            if a == arm and s != "ok":
                say(f"             {c:6d}  {s}")
                lock2 = False
    say(f"    {'PASS' if lock2 else 'FAIL'}")
    say("")

    # --- LOCK 1 --------------------------------------------------------------
    rule("-")
    say("  LOCK 1 - label_measures reproduces the stored label inputs EXACTLY")
    rule("-")
    lock1 = True
    mism = Counter()
    worst = 0.0
    seen = Counter()
    examples = []
    for r, s, lab, _f in results:
        if s != "ok":
            continue
        key = (r["arm"], r["dataset"])
        seen[key] += 1
        stored_s = float(r["stable_top3"])
        stored_c = float(r["cands_top3"])
        stored_t = str(r["truncated"]).strip().lower() == "true"
        bad = (lab["stable_top3"] != stored_s or lab["cands_top3"] != stored_c
               or lab["truncated"] != stored_t)
        if bad:
            mism[key] += 1
            worst = max(worst, abs(lab["stable_top3"] - stored_s),
                        abs(lab["cands_top3"] - stored_c))
            if len(examples) < 5:
                examples.append((key, r["qid"], stored_s, lab["stable_top3"],
                                 stored_c, lab["cands_top3"]))
    say("")
    say("    arm     dataset          rows    exact   mismatch")
    for key in sorted(seen):
        say(f"    {key[0]:<7} {key[1]:<15} {seen[key]:6d}  "
            f"{seen[key]-mism[key]:6d}   {mism[key]:6d}")
    if mism:
        lock1 = False
        say("")
        say(f"    largest difference: {worst:.3e}")
        for key, qid, s0, s1, c0, c1 in examples:
            say(f"      {key[0]}/{key[1]}/{qid}: stable {s0!r} vs {s1!r}, "
                f"cands {c0!r} vs {c1!r}")
    say(f"    {'PASS' if lock1 else 'FAIL'}")
    say("")

    if not (lock1 and lock2):
        rule()
        say("  A LOCK FAILED. Nothing is written.")
        say("  A feature matrix that does not describe the same trajectories")
        say("  the labels were assigned from would make every later result")
        say("  describe something other than what it claims to.")
        rule()
        finish(1)

    # --- write -----------------------------------------------------------------
    names = features.FEATURE_NAMES
    tnames = list(features.TABLE_FEATURES)
    rows_out = []
    for r, _s, _l, f in results:
        row = {k: r[k] for k in ("arm", "dataset", "qid", "correct", "mode",
                                 "int_untested")}
        row.update({k: f[k] for k in names})
        for k in tnames:
            row[k] = float(r[k])
        rows_out.append(row)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    rule("-")
    say(f"  BOTH LOCKS PASSED - {len(rows_out)} rows written to")
    say(f"    {OUT_CSV}")
    rule("-")
    say("")

    # --- screens ------------------------------------------------------------------
    rule("-")
    say("  SCREENS - per arm; a flag fires if it fires on either")
    rule("-")
    say("")
    all_meta = {**features.REGISTRY, **features.TABLE_FEATURES}
    cols = defaultdict(lambda: defaultdict(list))
    for row in rows_out:
        for k in names + tnames:
            cols[row["arm"]][k].append(float(row[k]))
        cols[row["arm"]]["_wrong"].append(str(row["correct"]).lower() != "true")

    registry = {}
    say("    feature                role              NaN      CV    rho(len)"
        "  rho(def)   final role")
    for k in names + tnames:
        group, role, desc = all_meta[k]
        scr = {}
        flags = set()
        for arm in ("llada", "dream"):
            x = np.array(cols[arm][k], dtype=float)
            wrong = np.array(cols[arm]["_wrong"], dtype=bool)
            nan = float(np.isnan(x).mean())
            xv = x[~np.isnan(x)]
            mu = float(np.mean(xv)) if xv.size else float("nan")
            cv = (float(np.std(xv) / abs(mu))
                  if xv.size and mu not in (0.0,) and not math.isnan(mu)
                  else float("nan"))
            rl = (spearman(x, cols[arm]["n_content"])
                  if k != "n_content" else float("nan"))
            rd = float("nan")
            if role != features.DEFINITIONAL:
                rd = max((abs(spearman(x[wrong],
                                       np.array(cols[arm][d])[wrong]))
                          for d in ("stable_top3", "cands_top3")),
                         key=lambda v: -1 if math.isnan(v) else v)
            scr[arm] = dict(nan=round(nan, 4),
                            cv=None if math.isnan(cv) else round(cv, 4),
                            rho_len=None if math.isnan(rl) else round(rl, 3),
                            rho_def=None if math.isnan(rd) else round(rd, 3))
            if nan > NAN_SPARSE:
                flags.add("SPARSE")
            if (xv.size and float(np.std(xv)) == 0.0) or \
                    (not math.isnan(cv) and cv < CV_MIN):
                flags.add("CONSTANT")
            if not math.isnan(rl) and abs(rl) > RHO_MAX:
                flags.add("LENGTH")
            if not math.isnan(rd) and rd > RHO_MAX:
                flags.add("NEAR-COPY")

        final = role
        if role == features.DETECTOR:
            if "CONSTANT" in flags:
                final = "EXCLUDED_CONSTANT"
            elif "LENGTH" in flags:
                final = "EXCLUDED_LENGTH"
            elif "NEAR-COPY" in flags:
                final = "NEAR_COPY"
        registry[k] = dict(group=group, role=role, final_role=final,
                           flags=sorted(flags), screens=scr, description=desc)

        l, d = scr["llada"], scr["dream"]
        nan_w = max(l["nan"], d["nan"])
        cvs = [x for x in (l["cv"], d["cv"]) if x is not None]
        rls = [abs(x) for x in (l["rho_len"], d["rho_len"]) if x is not None]
        rds = [x for x in (l["rho_def"], d["rho_def"]) if x is not None]
        cv_s = f"{min(cvs):6.3f}" if cvs else "     -"
        rl_s = f"{max(rls):7.2f}" if rls else "      -"
        rd_s = f"{max(rds):7.2f}" if rds else "      -"
        say(f"    {k:<22} {role:<16} {nan_w:5.1%}  {cv_s}  {rl_s}  "
            f"{rd_s}   {final}")
    say("")
    say(f"    NaN: worst arm.  CV: smallest arm.  rho(len): largest |Spearman|")
    say(f"    with n_content.  rho(def): largest |Spearman| with stable_top3 or")
    say(f"    cands_top3 on wrong answers. Thresholds: SPARSE > {NAN_SPARSE:.0%},")
    say(f"    CONSTANT < {CV_MIN}, LENGTH and NEAR-COPY > {RHO_MAX}.")
    say("")

    final_roles = Counter(v["final_role"] for v in registry.values())
    usable = [k for k, v in registry.items() if v["final_role"] == features.DETECTOR]
    demoted = [k for k, v in registry.items()
               if v["role"] == features.DETECTOR and v["final_role"] != features.DETECTOR]
    say("  After screening:")
    for role, c in sorted(final_roles.items()):
        say(f"    {role:<20} {c:3d}")
    say("")
    say(f"  Usable as per-mode detector inputs ({len(usable)}):")
    for k in usable:
        say(f"    {k}")
    if demoted:
        say("")
        say(f"  Demoted from DETECTOR ({len(demoted)}):")
        for k in demoted:
            say(f"    {k:<22} {registry[k]['final_role']:<18} "
                f"{', '.join(registry[k]['flags'])}")
    say("")

    REGISTRY_JSON.write_text(json.dumps(dict(
        created=datetime.now().isoformat(timespec="seconds"),
        thresholds=dict(nan_sparse=NAN_SPARSE, cv_min=CV_MIN, rho_max=RHO_MAX),
        features=registry), indent=2), encoding="utf-8")
    say(f"  registry written to {REGISTRY_JSON}")
    say("")

    rule()
    say("  STEP 19c COMPLETE. The matrix exists; nothing has been scored.")
    say("")
    say("  Next: step 20 - Ave Entropy, defined from TraceDet's own text")
    say("  BEFORE its AUROC is computed, must land in 62-65 on LLaDA.")
    rule()
    finish(0)


# ---------------------------------------------------------------------------
#  Regression tests:  python step19c_features.py --test
# ---------------------------------------------------------------------------

def _traj(pred, probs, ents, ms, final, gen, steps, block=32, eos=2, mask=99):
    return logging_patch.Trajectory(
        pred_ids=np.asarray(pred, dtype=np.int32),
        pred_probs=np.asarray(probs, dtype=np.float32),
        entropy=np.asarray(ents, dtype=np.float32),
        mask_state=np.asarray(ms, dtype=np.uint8),
        final_ids=np.asarray(final, dtype=np.int32),
        steps=steps, gen_length=gen, block_length=block,
        mask_id=mask, eos_id=eos)


def _test() -> None:
    ok = True

    def check(name, got, want, tol=1e-9):
        nonlocal ok
        if isinstance(want, float) and math.isnan(want):
            good = isinstance(got, float) and math.isnan(got)
        elif isinstance(want, (int, float)) and isinstance(got, (int, float)):
            good = abs(got - want) <= tol
        else:
            good = got == want
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  {name}: {got!r} (want {want!r})")

    # Hand-built: 3 positions, 4 rounds. Position 0 content, revealed round 0.
    # Position 1 content, revealed round 3, history 5,6,6,6.
    # Position 2 padding (EOS) - must be ignored everywhere.
    steps, gen = 4, 3
    pred = [[7, 5, 2], [7, 6, 2], [7, 6, 2], [7, 6, 2]]
    ms = [[1, 1, 1], [0, 1, 0], [0, 1, 0], [0, 1, 0]]
    ents = [[0.1, 2.0, 0.0], [0.1, 1.0, 0.0], [0.1, 1.0, 0.0], [0.1, 0.5, 0.0]]
    probs = [[0.9, 0.3, 1.0], [0.9, 0.5, 1.0], [0.9, 0.6, 1.0], [0.9, 0.8, 1.0]]
    t = _traj(pred, probs, ents, ms, [7, 6, 2], gen, steps)
    lab = features.label_measures(t)
    check("n_content ignores EOS", lab["n_content"], 2)
    # pos0: life 1, held 1 -> 1.0 ; pos1: life 4, history 5,6,6,6 -> held 3/4
    # top-3 of 2 positions is both: stable (1.0+0.75)/2, cands (1+2)/2
    check("stable_top3 by hand", lab["stable_top3"], 0.875)
    check("cands_top3 by hand", lab["cands_top3"], 1.5)
    f = features.compute(t)
    check("compute returns every registered feature, in order",
          list(f), features.FEATURE_NAMES)
    check("definitional features equal label_measures",
          (f["stable_top3"], f["cands_top3"]),
          (lab["stable_top3"], lab["cands_top3"]))
    # flip rate: pos0 life 1 -> 0/1 = 0; pos1 one flip in 3 transitions = 1/3
    check("flip rate is per round of life", f["flip_rate_mean"], (0 + 1 / 3) / 2)
    # first hit: pos0 at 0/1 = 0; pos1 committed 6 first seen at t=1 -> 1/4
    check("first_hit is a fraction of life", f["first_hit_top3"], (0 + 0.25) / 2)
    # regret: pos0 revealed round 0, committed 7, post rounds 1..3 all 7 -> 0
    # pos1 revealed at round 3 = last round -> no post rounds -> NaN, not 0
    check("regret is zero when the model keeps agreeing", f["regret_top3"], 0.0)
    check("regret_rate pools only real post-reveal rounds", f["regret_rate"], 0.0)
    check("e_all_rounds includes padding", f["e_all_rounds"],
          float(np.mean(np.asarray(ents, dtype=np.float32))), tol=1e-6)
    check("e_mean_r0 is the first look at content",
          f["e_mean_r0"], (0.1 + 2.0) / 2, tol=1e-6)
    # window needs steps > 8: absent here -> NaN
    check("window feature undefined on a 4-round trajectory",
          f["w_distinct_top3"], float("nan"))
    # A regret case: a revealed position whose later argmax disagrees.
    pred2 = [[7, 5, 2], [7, 6, 2], [8, 6, 2], [7, 6, 2]]
    t2 = _traj(pred2, probs, ents, ms, [7, 6, 2], gen, steps)
    f2 = features.compute(t2)
    check("regret: 1 disagreeing post-reveal round of 3", f2["regret_rate"], 1 / 3)
    # pos1 has NO post-reveal rounds. If it were defaulted to 0 the top-3 mean
    # would be (1/3 + 0)/2 = 1/6; as NaN it drops out and the mean is 1/3.
    check("a position with no post-reveal rounds is NaN, not a defaulted 0",
          f2["regret_top3"], 1 / 3)
    check("regret_ever counts positions that ever disagree", f2["regret_ever"], 1.0)
    check("spearman handles NaN pairwise",
          spearman([1, 2, float("nan"), 4], [2, 4, 5, 8]), 1.0)
    check("no content -> empty dict",
          features.compute(_traj([[2, 2]], [[1, 1]], [[0, 0]], [[1, 1]],
                                 [2, 2], 2, 1)), {})
    print("\n  " + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        _test()
    main()
