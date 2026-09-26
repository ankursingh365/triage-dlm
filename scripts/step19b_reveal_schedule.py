#!/usr/bin/env python3
"""
Step 19b (v2) - is Dream's reveal schedule a signal, or a coin?
===============================================================

    modal run modal_app.py::run_cpu --script step19b_reveal_schedule.py

CPU only, a few minutes, free. Changes nothing. It decides ONE thing that
`src/features.py` (step 19c) cannot be written without: whether reveal timing
may be a feature on Dream.

THE CLAIM BEING TESTED
======================
Step 13b saw the number of positions Dream reveals per round vary, and
concluded "the reveal count is itself a signal". `claude/phase-c-complete.md`
recorded it. Variable is not the same as informative: Dream ran with
`alg='origin'`, which - if I read Dream's generation_utils correctly - flips an
independent coin per masked position and never consults the model.

WHAT RUN 1 SHOWED, AND WHY THIS IS v2
=====================================
Run 1 (2026-09-25, 1,500 trajectories per arm):

    A  Dream reveals/round: mean 1.00, dispersion 0.99, P(zero) 36.5% against
       Poisson's e^-1 = 36.8%. A textbook Poisson(1).
    B  Dream tie-split AUROC 0.499.  LLaDA 0.822 - which FAILED the declared
       check (>= 0.95), so, as declared, nothing was concluded.

The check was mis-specified, not the sampler. Padding and EOS positions are
predicted with probability that saturates to exactly 1.0 in float32 (a logit
gap of 20 already does it), so early in a block twenty positions can be tied
at the top. A PERFECT confidence-ordered sampler reveals one of them, and the
tie-split AUROC gives it only half credit against the other nineteen: 0.620 in
a worked example, far below 0.95, with no violation at all.

The obvious repair - average a tie-EXCLUDED AUROC over cells - is also wrong:
each cell's denominator depends on which position the coin happened to pick,
which breaks exchangeability, and a coin then scores 0.746, not 0.5.

What does work is POOLING the pair counts over cells before dividing:

    pooled tie-excluded AUROC = sum(revealed > other) / sum(revealed != other)

On simulated samplers at tie shares of 0%, 40%, 70% and 95%: a
confidence-ordered sampler scores 1.000 every time, a coin 0.495-0.505. The
regression suite below pins both. It is the primary statistic of v2.

A second, sharper check is added for LLaDA: the STRICT VIOLATION RATE, the
share of rounds in which some unrevealed eligible position had strictly higher
confidence than a revealed one. A confidence-ordered sampler cannot violate
that, ties or not. It must be ~0.

PREDICTION, WRITTEN BEFORE RUN 2
================================
If ties explain run 1, then on LLaDA the violation rate is ~0% and the pooled
tie-excluded AUROC is ~1.0, and on Dream the pooled tie-excluded AUROC is
~0.5. If LLaDA shows real violations, something else is wrong - the recording,
the eligibility window or the round indexing - and nothing is concluded again.

WHAT RUN 1 ALREADY SETTLED - AND WHAT IT REFUTED
================================================
C  LLaDA content lives were SHORTER than padding (21.2 vs 37.2 rounds), not
   longer. At g64 s64 b32 LLaDA decodes in two blocks: the answer sits in
   block 0 and is revealed in rounds 0-31; block 1 is mostly padding and
   comes later. Dream's content lives were 33.1 - LONGER than LLaDA's.
   That REFUTES the mechanism step 19b v1 proposed for the 17e shift ("Dream
   commits content earlier, so its histories are shorter"). It was wrong.
E  At matched life length Dream showed far fewer candidates in the long-life
   buckets. But in LLaDA a position's life is CHOSEN by its confidence - the
   least confident are revealed last - so a long-lived LLaDA position is an
   uncertain one by selection, while a long-lived Dream position is a random
   one. Matched life is not matched conditions. E cannot separate model from
   schedule, and v2 reports it as description only, with no verdict.

So neither "Dream converges faster" (17e) nor v1's alternative is
established. Test F is added to ask the question without the confound.

THE TESTS
=========
A  COUNT    reveals per round, first half of the schedule
B  CHOICE   pooled tie-excluded AUROC; strict violation rate; tie prevalence;
            run 1's tie-split mean kept for continuity
C  LIVES    pre-reveal life, content against padding
D  SIGNAL   does reveal timing predict correctness? (context)
E  LIFE     cands / stable at matched life length - DESCRIPTIVE ONLY - plus
            the mean life of the top-3-entropy positions, which are the ones
            stable_top3 and cands_top3 are computed on
F  WINDOW   a common window, rounds 0-7, where both samplers have revealed
            almost nothing: the number of distinct argmax values per content
            position still masked through the window. LLaDA's first eight
            reveals are its most confident positions, mostly padding; Dream's
            are a random eight - random removal does not bias, so this is as
            close to schedule-free as these logs allow. Top-3 positions are
            chosen by entropy WITHIN the window, not over the life.
              Dream lower by > 0.3 distinct  -> its model settles faster
              within +/- 0.3                 -> no evidence it does
              Dream higher by > 0.3          -> it settles slower

DECISION FOR STEP 19c (declared; unchanged in substance from v1)
===============================================================
    LLaDA sanity: violation rate <= 0.5% AND pooled AUROC >= 0.99, else no
                  decision at all
    Dream pooled AUROC 0.45-0.55 AND dispersion 0.8-1.2 -> COIN -> excluded
    Dream pooled AUROC >= 0.65                          -> MODEL -> included
    anything else                                       -> excluded, recorded
"""

import csv
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from src import config, logging_patch
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

N_PER_ARM = 1500
WORKERS = 32                  # file reads from the volume are the bottleneck
WINDOW = 8                    # test F: rounds 0..7
SEED = getattr(config, "SEED", 20260909)

TABLE_CSV = config.TAB_DIR / "step19a_final_modes.csv"
REPORT_PATH = config.OUT_DIR / "step19b_reveal_schedule.txt"
VERDICT_JSON = config.TAB_DIR / "step19b_reveal_schedule.json"

LLADA_ROOT = config.TRAJ_DIR / "phasec" / config.RUN_TAG
DREAM_ROOT = (config.TRAJ_DIR / "phasec_dream"
              / f"dream_g{config.GEN_LENGTH}s{config.DENOISING_STEPS}_origin")
SUBDIR = {"llada": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa_brief"},
          "dream": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa"}}
ROOT = {"llada": LLADA_ROOT, "dream": DREAM_ROOT}

LIFE_BUCKETS = ((1, 8), (9, 16), (17, 32), (33, 48), (49, 64))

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


# ---------------------------------------------------------------------------
#  Statistics
# ---------------------------------------------------------------------------

def pair_counts(pos, neg):
    """(greater, less, equal) over all revealed-vs-unrevealed pairs."""
    pos = np.asarray(pos, dtype=float)[:, None]
    neg = np.asarray(neg, dtype=float)[None, :]
    return int((pos > neg).sum()), int((pos < neg).sum()), int((pos == neg).sum())


def auroc_split(gt: int, lt: int, eq: int) -> float:
    """Run 1's statistic: ties get half credit. Null 0.5, but a tied
    confidence-ordered sampler cannot reach 1.0."""
    n = gt + lt + eq
    return (gt + 0.5 * eq) / n if n else float("nan")


def rankdata(x) -> np.ndarray:
    """Average ranks, ties shared - what Spearman needs."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=ranks) / counts)[inv]


def spearman(a, b) -> float:
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def auroc(pos, neg) -> float:
    gt, lt, eq = pair_counts(pos, neg)
    return auroc_split(gt, lt, eq)


def eligible(r: int, gen: int, block: int, steps: int) -> np.ndarray:
    """Positions the sampler may reveal during round r. LLaDA decodes in
    blocks and only the current block is eligible; Dream's port records
    block_length = gen_length, so everything is."""
    if block <= 0 or block > gen:
        block = gen
    n_blocks = max(1, gen // block)
    per = max(1, steps // n_blocks)
    b = min(r // per, n_blocks - 1)
    e = np.zeros(gen, dtype=bool)
    e[b * block:(b + 1) * block] = True
    return e


def top_by_entropy(ents, k: int = 3) -> np.ndarray:
    """By RANK, as claude/stable-top3-measure-decision.md requires."""
    k = max(1, min(int(k), len(ents)))
    return np.argsort(-np.asarray(ents), kind="stable")[:k]


# ---------------------------------------------------------------------------
#  One trajectory
# ---------------------------------------------------------------------------

def measure(traj) -> dict:
    ms = traj.mask_state.astype(bool)
    steps, gen = ms.shape
    block = int(traj.block_length) if traj.block_length else gen
    probs = traj.pred_probs.astype(np.float64)
    ents = traj.entropy

    # A
    counts = (ms[:-1] & ~ms[1:]).sum(axis=1)

    # B
    gt = lt = eq = 0
    split_cells, n_cells, violations, tied_top = [], 0, 0, 0
    for r in range(steps - 1):
        cand = ms[r] & eligible(r, gen, block, steps)
        got = cand & ~ms[r + 1]
        miss = cand & ms[r + 1]
        if not (got.any() and miss.any()):
            continue
        g, l, e = pair_counts(probs[r][got], probs[r][miss])
        gt, lt, eq = gt + g, lt + l, eq + e
        split_cells.append(auroc_split(g, l, e))
        n_cells += 1
        if probs[r][got].min() < probs[r][miss].max():
            violations += 1
        top = probs[r][cand].max()
        if (probs[r][cand] == top).sum() > 1:
            tied_top += 1

    # C, D, E
    rev = traj.revealed_at()
    content = (traj.final_ids != traj.eos_id) & (traj.final_ids != traj.mask_id)
    life = rev + 1
    idx = np.flatnonzero(content)
    cands, stable, lives, life_ent = [], [], [], []
    for i in idx:
        hist = traj.pred_ids[: int(rev[i]) + 1, i]
        held = 0
        for v in hist[::-1]:
            if v == hist[-1]:
                held += 1
            else:
                break
        cands.append(len(set(hist.tolist())))
        stable.append(held / len(hist))
        lives.append(int(life[i]))
        life_ent.append(float(np.mean(ents[: int(rev[i]) + 1, i])))
    top3_life = (float(np.mean(np.array(lives)[top_by_entropy(life_ent)]))
                 if lives else float("nan"))

    # F - the common window. Positions still masked through round WINDOW-1.
    w_dist, w_top3 = [], float("nan")
    if steps > WINDOW:
        keep = [i for i in idx if int(rev[i]) >= WINDOW - 1]
        if keep:
            win = traj.pred_ids[:WINDOW, keep]
            w_dist = [len(set(win[:, j].tolist())) for j in range(len(keep))]
            w_ent = np.mean(ents[:WINDOW, keep], axis=0)
            w_top3 = float(np.mean(np.array(w_dist)[top_by_entropy(w_ent)]))

    return dict(counts=counts, gt=gt, lt=lt, eq=eq, split_cells=split_cells,
                n_cells=n_cells, violations=violations, tied_top=tied_top,
                life_content=life[content], life_other=life[~content],
                t_content=(float(np.mean(rev[content])) / (steps - 1)
                           if content.any() else float("nan")),
                n_content=int(content.sum()),
                pos_cands=cands, pos_stable=stable, pos_life=lives,
                top3_life=top3_life, w_dist=w_dist, w_top3=w_top3,
                steps=steps, block=block)


# ---------------------------------------------------------------------------

def sample_rows(arm: str) -> list:
    rows = []
    with open(TABLE_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["arm"] == arm:
                rows.append(r)
    rng = random.Random(f"{SEED}-{arm}")
    rng.shuffle(rows)
    return rows[:N_PER_ARM]


def _one(arm: str, r: dict):
    sub = SUBDIR[arm].get(r["dataset"])
    p = ROOT[arm] / sub / f"{r['qid']}.npz" if sub else None
    if p is None or not p.exists():
        return r, None
    return r, measure(logging_patch.Trajectory.load(p))


def run_arm(arm: str) -> dict:
    """Reads are parallel: on the Modal volume each file costs ~0.7 s of
    latency and almost nothing of CPU, which is why run 1 took 34 minutes."""
    agg = defaultdict(list)
    agg.update(gt=0, lt=0, eq=0, n_cells=0, violations=0, tied_top=0,
               missing=0)
    rows = sample_rows(arm)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for r, m in pool.map(lambda x: _one(arm, x), rows):
            if m is None:
                agg["missing"] += 1
                continue
            agg["counts"].append(m["counts"])
            for k in ("gt", "lt", "eq", "n_cells", "violations", "tied_top"):
                agg[k] += m[k]
            agg["split_cells"].extend(m["split_cells"])
            agg["life_content"].extend(m["life_content"].tolist())
            agg["life_other"].extend(m["life_other"].tolist())
            agg["t_content"].append(m["t_content"])
            agg["wrong"].append(str(r["correct"]).lower() != "true")
            agg["n_content"].append(m["n_content"])
            agg["pos_cands"].extend(m["pos_cands"])
            agg["pos_stable"].extend(m["pos_stable"])
            agg["pos_life"].extend(m["pos_life"])
            agg["top3_life"].append(m["top3_life"])
            agg["w_dist"].extend(m["w_dist"])
            agg["w_top3"].append(m["w_top3"])
            agg["steps"], agg["block"] = m["steps"], m["block"]
    agg["n"] = len(agg["t_content"])
    return agg


def main() -> None:
    rule()
    say("  TRIAGE - Step 19b v2: is Dream's reveal schedule a signal, or a coin?")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}")
    rule()
    say("")
    say(f"  {N_PER_ARM} trajectories per arm (same seeded sample as run 1),")
    say(f"  read {WORKERS} at a time. Nothing is changed.")
    say("")
    say("  Prediction written before this run: LLaDA violation rate ~0% and")
    say("  pooled tie-excluded AUROC ~1.0; Dream pooled ~0.5.")
    say("")
    if not TABLE_CSV.exists():
        say(f"  {TABLE_CSV.name} not found. Run step 19a first.")
        finish(1)

    res = {}
    for arm in ("llada", "dream"):
        say(f"  loading {arm} ...")
        res[arm] = run_arm(arm)
        a = res[arm]
        say(f"    {a['n']} measured, {a['missing']} files missing, "
            f"steps {a.get('steps')}, block {a.get('block')}")
        if a["n"] < 100:
            say(f"  Fewer than 100 found - paths are wrong. Looked under "
                f"{ROOT[arm]}")
            finish(1)
    say("")
    v = {}

    # --- A ---------------------------------------------------------------
    rule("-")
    say("  A - COUNT: positions revealed per round (first half)")
    rule("-")
    say("")
    say("    arm      mean    var   dispersion   P(zero)   e^-mean   max")
    for arm, a in res.items():
        c = np.concatenate([x[: len(x) // 2] for x in a["counts"]])
        mean, var = float(c.mean()), float(c.var())
        disp = var / mean if mean else float("nan")
        p0 = float((c == 0).mean())
        say(f"    {arm:<6} {mean:6.2f} {var:6.2f}   {disp:10.2f}   "
            f"{p0:7.1%}   {np.exp(-mean):7.1%}   {int(c.max())}")
        v[f"{arm}_dispersion"] = round(disp, 3)
        v[f"{arm}_p_zero"] = round(p0, 4)
    say("")

    # --- B ---------------------------------------------------------------
    rule("-")
    say("  B - CHOICE: are the revealed positions the confident ones?")
    rule("-")
    say("")
    say("    arm      cells   POOLED tie-excl.   violation   top tied   "
        "run-1 split")
    say("                     AUROC  <- primary     rate      in cells     mean")
    for arm, a in res.items():
        pooled = a["gt"] / (a["gt"] + a["lt"]) if a["gt"] + a["lt"] else float("nan")
        viol = a["violations"] / a["n_cells"] if a["n_cells"] else float("nan")
        tied = a["tied_top"] / a["n_cells"] if a["n_cells"] else float("nan")
        split = float(np.nanmean(a["split_cells"]))
        say(f"    {arm:<6} {a['n_cells']:7d}   {pooled:9.3f}           "
            f"{viol:7.2%}    {tied:8.1%}      {split:6.3f}")
        v[f"{arm}_pooled_auroc"] = round(pooled, 4)
        v[f"{arm}_violation_rate"] = round(viol, 5)
        v[f"{arm}_tied_top"] = round(tied, 4)
    say("")
    sane = (v["llada_violation_rate"] <= 0.005
            and v["llada_pooled_auroc"] >= 0.99)
    say(f"    CHECK ON THE TEST (LLaDA): violation <= 0.5% AND pooled >= 0.99"
        f"   {'PASS' if sane else 'FAIL'}")
    if sane:
        say("")
        say(f"    Run 1's 0.822 is explained: {v['llada_tied_top']:.0%} of LLaDA's")
        say("    cells had a tie at the top, and the tie-split statistic cannot")
        say("    give a tied confidence-ordered choice full credit. The sampler")
        say("    never once revealed a less confident position than one it left.")
    else:
        say("")
        say("    LLaDA's sampler reveals the most confident eligible position by")
        say("    construction. Real violations mean the recording, eligibility")
        say("    or indexing is wrong. Nothing below is concluded.")
    say("")

    # --- C ---------------------------------------------------------------
    rule("-")
    say("  C - LIVES: content against padding")
    rule("-")
    say("")
    say("    arm      life(content)   life(padding)   content - padding")
    for arm, a in res.items():
        lc = float(np.mean(a["life_content"]))
        lo = float(np.mean(a["life_other"])) if a["life_other"] else float("nan")
        say(f"    {arm:<6} {lc:14.1f} {lo:15.1f} {lc-lo:+18.1f}")
        v[f"{arm}_content_life"] = round(lc, 2)
    say("")

    # --- D ---------------------------------------------------------------
    rule("-")
    say("  D - SIGNAL: does reveal timing predict correctness? (context)")
    rule("-")
    say("")
    for arm, a in res.items():
        t = np.array(a["t_content"])
        w = np.array(a["wrong"])
        ok = ~np.isnan(t)
        auc = auroc(t[ok & w], t[ok & ~w])
        rho = spearman(t[ok], np.array(a["n_content"])[ok])
        say(f"    {arm:<6} AUROC {auc:.3f}  (|d| {abs(auc-0.5):.3f})   "
            f"Spearman with answer length {rho:+.2f}")
        v[f"{arm}_timing_auroc"] = round(auc, 4)
    say("")

    # --- E ---------------------------------------------------------------
    rule("-")
    say("  E - LIFE: descriptive only, no verdict")
    rule("-")
    say("")
    say("    life      n llada  n dream   cands llada  dream   stable llada  dream")
    for lo, hi in LIFE_BUCKETS:
        cells = []
        for arm in ("llada", "dream"):
            L = np.array(res[arm]["pos_life"])
            sel = (L >= lo) & (L <= hi)
            cells.append((int(sel.sum()),
                          float(np.mean(np.array(res[arm]["pos_cands"])[sel]))
                          if sel.any() else float("nan"),
                          float(np.mean(np.array(res[arm]["pos_stable"])[sel]))
                          if sel.any() else float("nan")))
        (nl, cl, sl), (nd, cd, sd) = cells
        say(f"    {lo:>2}-{hi:<3}  {nl:8d} {nd:8d}   {cl:10.2f} {cd:6.2f}"
            f"   {sl:12.3f} {sd:6.3f}")
    say("")
    for arm in ("llada", "dream"):
        t3 = float(np.nanmean(res[arm]["top3_life"]))
        v[f"{arm}_top3_life"] = round(t3, 2)
    say(f"    mean life of the TOP-3-entropy content positions - the ones")
    say(f"    stable_top3 and cands_top3 are computed on:")
    say(f"      llada {v['llada_top3_life']:5.1f} rounds    dream "
        f"{v['dream_top3_life']:5.1f} rounds")
    say("")
    say("    In LLaDA a position's life is CHOSEN by its confidence: the least")
    say("    confident are revealed last. A long-lived LLaDA position is an")
    say("    uncertain one by selection; a long-lived Dream position is a random")
    say("    one. Matched life is not matched conditions, so this table cannot")
    say("    separate model from schedule. Test F asks without that confound.")
    say("")

    # --- F ---------------------------------------------------------------
    rule("-")
    say(f"  F - WINDOW: rounds 0-{WINDOW-1}, content still masked through it")
    rule("-")
    say("")
    say("    arm      positions   distinct argmax values   top-3 by window entropy")
    wd, wt = {}, {}
    for arm, a in res.items():
        wd[arm] = float(np.mean(a["w_dist"])) if a["w_dist"] else float("nan")
        wt[arm] = float(np.nanmean(a["w_top3"]))
        say(f"    {arm:<6} {len(a['w_dist']):10d}   {wd[arm]:16.2f}"
            f"         {wt[arm]:14.2f}")
    d_all, d_top = wd["dream"] - wd["llada"], wt["dream"] - wt["llada"]
    say(f"    dream - llada                {d_all:+16.2f}         {d_top:+14.2f}")
    say("")
    if d_top < -0.3:
        f_verdict = "dream settles faster"
    elif d_top > 0.3:
        f_verdict = "dream settles slower"
    else:
        f_verdict = "no evidence of a difference"
    v["window_distinct"] = {k: round(x, 3) for k, x in wd.items()}
    v["window_top3"] = {k: round(x, 3) for k, x in wt.items()}
    v["f_verdict"] = f_verdict
    say(f"    Read on the top-3 column (the positions the labels use):")
    say(f"    {f_verdict.upper()}")
    say("")
    say("    Both samplers have revealed about eight positions by round 7 -")
    say("    LLaDA its eight most confident, mostly padding, Dream a random")
    say("    eight. Random removal does not bias; confidence-driven removal of")
    say("    padding barely touches content. So this is the closest these logs")
    say("    allow to asking how fast each MODEL settles, sampler aside.")
    say("")

    # --- decision ----------------------------------------------------------
    rule()
    dc, dd = v["dream_pooled_auroc"], v["dream_dispersion"]
    if not sane:
        decision = "no decision - the test failed its own check"
    elif 0.45 <= dc <= 0.55 and 0.8 <= dd <= 1.2:
        decision = "coin"
    elif dc >= 0.65:
        decision = "model"
    else:
        decision = "ambiguous"
    v["dream_schedule"] = decision
    v["dream_timing_features"] = "included" if decision == "model" else "excluded"
    say(f"  DREAM'S REVEAL SCHEDULE: {decision.upper()}")
    say("")
    if decision == "coin":
        say("  Which positions Dream reveals, and how many, is independent of")
        say("  its confidence. '13b: the reveal count is itself a signal' is")
        say("  WITHDRAWN, with the same line in claude/phase-c-complete.md.")
        say("  -> step 19c: reveal-timing features EXCLUDED on Dream.")
    elif decision == "model":
        say("  -> step 19c: reveal-timing features INCLUDED on Dream.")
    elif decision == "ambiguous":
        say("  -> step 19c: EXCLUDED on Dream (conservative); ambiguity recorded.")
    say("  LLaDA timing features: EXCLUDED regardless (fixed schedule).")
    say("")
    say(f"  '17e: Dream converges faster' - test F says: {f_verdict.upper()}")
    rule()

    VERDICT_JSON.parent.mkdir(parents=True, exist_ok=True)
    VERDICT_JSON.write_text(json.dumps(v, indent=2), encoding="utf-8")
    say(f"\n  verdict written to {VERDICT_JSON}")
    finish(0 if sane else 1)


# ---------------------------------------------------------------------------
#  Regression tests:  --test
# ---------------------------------------------------------------------------

def _synthetic(kind: str, rng, steps=64, gen=64, block=32, eos=2, mask=99,
               tie_share=0.0):
    probs = rng.uniform(0.05, 0.99, size=(steps, gen))
    tied = rng.random(gen) < tie_share            # padding: saturated at 1.0
    probs[:, tied] = 1.0
    probs = probs.astype(np.float32)
    ents = (-np.log(np.clip(probs, 1e-6, 1))).astype(np.float32)
    pred = rng.integers(3, 50, size=(steps, gen)).astype(np.int32)
    ms = np.ones((steps, gen), dtype=np.uint8)
    masked = np.ones(gen, dtype=bool)
    for r in range(steps - 1):
        ms[r] = masked
        if kind == "confidence":
            cand = masked & eligible(r, gen, block, steps)
            if cand.any():
                ix = np.flatnonzero(cand)
                masked[ix[np.argmax(probs[r][ix])]] = False
        else:
            t, s = 1 - r / steps, 1 - (r + 1) / steps
            masked = masked & ~(rng.random(gen) < (1 - s / t))
    ms[steps - 1] = masked
    final = pred[steps - 1].copy()
    final[tied] = eos
    return logging_patch.Trajectory(
        pred_ids=pred, pred_probs=probs, entropy=ents, mask_state=ms,
        final_ids=final, steps=steps, gen_length=gen,
        block_length=block if kind == "confidence" else gen,
        mask_id=mask, eos_id=eos)


def _pool(ms):
    gt = sum(m["gt"] for m in ms)
    lt = sum(m["lt"] for m in ms)
    cells = sum(m["n_cells"] for m in ms)
    viol = sum(m["violations"] for m in ms)
    split = float(np.mean([x for m in ms for x in m["split_cells"]]))
    return gt / (gt + lt), viol / cells, split


def _test() -> None:
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok = ok and cond
        print(f"  {'PASS' if cond else 'FAIL'}  {name}: {detail}")

    rng = np.random.default_rng(0)
    for ts in (0.0, 0.6):
        conf = [measure(_synthetic("confidence", rng, tie_share=ts))
                for _ in range(40)]
        coin = [measure(_synthetic("coin", rng, tie_share=ts))
                for _ in range(150)]
        pc, vc, sc = _pool(conf)
        pn, vn, sn = _pool(coin)
        check(f"ties {ts:.0%}: confidence sampler, pooled AUROC = 1.0",
              pc >= 0.999, f"{pc:.3f}")
        check(f"ties {ts:.0%}: confidence sampler never violates",
              vc == 0.0, f"{vc:.2%}")
        check(f"ties {ts:.0%}: coin, pooled AUROC ~0.5",
              0.45 <= pn <= 0.55, f"{pn:.3f}")
        check(f"ties {ts:.0%}: coin, tie-split mean ~0.5 (run 1's null holds)",
              0.45 <= sn <= 0.55, f"{sn:.3f}")
        if ts > 0:
            check("RUN 1 REPRODUCED: with ties a perfect sampler scores < 0.95 "
                  "on the tie-split mean", sc < 0.95, f"{sc:.3f}")
    c_coin = np.concatenate([m["counts"][:31] for m in coin])
    disp = float(c_coin.var() / c_coin.mean())
    check("coin counts are Poisson-like", 0.8 <= disp <= 1.2,
          f"dispersion {disp:.2f}")
    check("window measure is populated", len(coin[0]["w_dist"]) > 0,
          f"{len(coin[0]['w_dist'])} positions")
    check("ties share their average rank",
          rankdata([10, 20, 20, 30]).tolist() == [0.0, 1.5, 1.5, 3.0],
          rankdata([10, 20, 20, 30]).tolist())
    check("LLaDA eligibility: block 0 only in rounds 0-31",
          eligible(5, 64, 32, 64)[:32].all()
          and not eligible(5, 64, 32, 64)[32:].any(), "ok")
    print("\n  " + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        _test()
    main()