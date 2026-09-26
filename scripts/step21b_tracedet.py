#!/usr/bin/env python3
"""
Step 21b - TraceDet, reimplemented, checked under TraceDet's own protocol
=========================================================================

    modal run modal_app.py::run_cpu --script step21b_tracedet.py

CPU only (PyTorch), about 20-40 minutes, free. Reads `step19c_features.csv`,
`step21a_tre_scores.csv` and all 24,579 entropy traces. Writes no per-question
score: see "What this step does not do".

Why a protocol check, and not a score for every row
---------------------------------------------------
TraceDet released no code. `src/tracedet.py` rebuilds it from the paper and
lists every choice the paper left open. A reimplementation can only be trusted
as far as it reproduces the original under the original's conditions, so this
step does exactly that: TraceDet's protocol - "400 QA pairs ... partitioned
into 200 validation and 200 testing instances" per dataset, one model per
model x dataset, trained on the 200 and scored on the other 200 - repeated
over R = 10 independent draws, on our trajectories and our labels.

What this step does not do
--------------------------
It does not produce the TraceDet scores for the per-failure-mode table. Those
need a protocol that scores EVERY wrong answer (e.g. 5-fold cross-fitting),
and that protocol is question 3 on the guide-meeting list, to be decided
before Phase F. Training on 200 questions when thousands exist would also
understate the method.

THE GATE - declared before computation
======================================
One draw gives one "TraceDet experiment": the unweighted mean over the three
datasets of the test AUROC. TraceDet's published LLaDA figure at L = 64 -
(74.1 + 63.7 + 77.1) / 3 = 71.63 - is one such experiment from their pipeline.
Over our R draws, with mean m and standard deviation s, the 95% prediction
interval for a single experiment is

    m +/- t(0.975, R-1) * s * sqrt(1 + 1/R)          t(0.975, 9) = 2.262

  CONSISTENT      71.63 inside the interval: the reimplementation behaves like
                  TraceDet at the precision a 200-question test measures.
  NOT CONSISTENT  outside. The reimplementation is NOT tuned toward the
                  published number - that would fit the anchor, not the method.
                  The gap is recorded and the decision (use with a caveat, ask
                  the authors for code, or drop) goes to the guide meeting.

TraceDet also searched a grid of ~5,760 settings with selection on its own
200-question validation set; `src/tracedet.py` fixes one setting from the
reported best ranges. Selection on 200 questions is optimistic, so their
number is expected to sit above ours if anything.

DESCRIPTIVE - reported, not gated
=================================
  * TraceDet w/o Masking against its published 69.03 (Table 2, L = 64)
  * Dream against TraceDet's published Dream L = 64 figures (82.27, and 80.10
    w/o Masking) - our Dream decoder is not TraceDet's, as at step 20
  * the selection mask: mean selection probability and its spread across
    steps. A flat profile at the prior tau means the extractor selected
    nothing - the information bottleneck collapsed to its prior
  * the training-free baselines scored on the SAME 200-question test sets:
    Ave Entropy (P, C) and TRE - so a trained method and a training-free one
    are compared on identical questions

THE LOCKS - no model is trained unless all pass
===============================================
  LOCK 1  step19c_features.csv is the table step 19a certified
  LOCK 2  step21a_tre_scores.csv holds exactly the table's rows and labels
  LOCK 3  every entropy trace: present, its arm's decoder, shape (64, 64),
          and `e_all_rounds` recomputed equal to the stored column

OUTPUTS
=======
  outputs/tables/step21b_tracedet.json    every draw, every method, the gate
  outputs/step21b_tracedet.txt            this report

Regression tests (no data needed):  python scripts/step21b_tracedet.py --test
"""

import csv
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from src import config
    from src import tracedet
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is src/tracedet.py saved next to src/config.py, and torch installed?")
    sys.exit(1)

import torch                                                # noqa: E402

# ---------------------------------------------------------------------------
#  Inputs and outputs
# ---------------------------------------------------------------------------
FEATURES_CSV = config.TAB_DIR / "step19c_features.csv"
TRE_CSV = config.TAB_DIR / "step21a_tre_scores.csv"
OUT_JSON = config.TAB_DIR / "step21b_tracedet.json"
REPORT_PATH = config.OUT_DIR / "step21b_tracedet.txt"

ROOT = {"llada": config.TRAJ_DIR / "phasec" / config.RUN_TAG,
        "dream": (config.TRAJ_DIR / "phasec_dream"
                  / f"dream_g{config.GEN_LENGTH}s{config.DENOISING_STEPS}_origin")}
SUBDIR = {"llada": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa_brief"},
          "dream": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa"}}
DECODER = {"llada": (64, 64, 32), "dream": (64, 64, 64)}
WORKERS = 32

ARMS = ("llada", "dream")
DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")
EXPECTED = {
    "llada": {"triviaqa": (3750, 2315), "hotpotqa": (7370, 5907),
              "commonsenseqa": (1197, 198)},
    "dream": {"triviaqa": (3742, 2089), "hotpotqa": (7323, 6026),
              "commonsenseqa": (1197, 246)},
}

# TraceDet Table 2 (arXiv 2510.01274 v1), L = 64 columns, AUROC %.
PUBLISHED_L64 = {
    "llada": {"tracedet": {"triviaqa": 74.1, "hotpotqa": 63.7, "commonsenseqa": 77.1},
              "no_mask": {"triviaqa": 70.3, "hotpotqa": 61.6, "commonsenseqa": 75.2}},
    "dream": {"tracedet": {"triviaqa": 86.7, "hotpotqa": 76.0, "commonsenseqa": 84.1},
              "no_mask": {"triviaqa": 87.1, "hotpotqa": 74.1, "commonsenseqa": 79.1}},
}
N_TRAIN = N_TEST = 200
R_DRAWS = 10
T_975 = {9: 2.2621571627982}          # t quantile for R - 1 degrees of freedom
P_TOL = 1e-6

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


# ===========================================================================
#  Statistics
# ===========================================================================

def auroc(pos, neg) -> float:
    """P(a random positive outscores a random negative), ties counting 1/2."""
    pos = np.asarray(pos, dtype=float)
    neg = np.sort(np.asarray(neg, dtype=float))
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    below = np.searchsorted(neg, pos, side="left")
    below_or_equal = np.searchsorted(neg, pos, side="right")
    return float((below.sum() + 0.5 * (below_or_equal - below).sum())
                 / (pos.size * neg.size))


def auroc_of(scores, wrong) -> float:
    s = np.asarray(scores, dtype=float)
    w = np.asarray(wrong, dtype=bool)
    return 100 * auroc(s[w], s[~w])


def prediction_interval(x) -> tuple:
    """95% prediction interval for ONE further draw: m +/- t * s * sqrt(1+1/R)."""
    x = np.asarray(x, dtype=float)
    r = x.size
    m, s = float(x.mean()), float(x.std(ddof=1))
    half = T_975[r - 1] * s * math.sqrt(1 + 1 / r)
    return m, s, m - half, m + half


def draw(n_rows: int, wrong: np.ndarray, seed_parts: tuple):
    """Disjoint (train, test) index arrays of 200 each, TraceDet's protocol.

    Deterministic in `seed_parts`. A split lacking either class cannot train
    or be scored; it is redrawn, deterministically, and the redraws counted.
    """
    redraws = 0
    while True:
        rng = np.random.default_rng(list(seed_parts) + [redraws])
        idx = rng.permutation(n_rows)[:N_TRAIN + N_TEST]
        tr, te = idx[:N_TRAIN], idx[N_TRAIN:]
        if 0 < wrong[tr].sum() < N_TRAIN and 0 < wrong[te].sum() < N_TEST:
            return tr, te, redraws
        redraws += 1


# ===========================================================================
#  Loading
# ===========================================================================

def read_trace(job: dict):
    """(job, status, entropy matrix or None, recomputed e_all_rounds)."""
    arm = job["arm"]
    path = ROOT[arm] / SUBDIR[arm][job["dataset"]] / f"{job['qid']}.npz"
    if not path.exists():
        return job, "missing", None, None
    try:
        with np.load(path, allow_pickle=False) as z:
            ent = z["entropy"]
            meta = json.loads(str(z["meta"]))
        dec = (int(meta["gen_length"]), int(meta["steps"]), int(meta["block_length"]))
    except Exception as exc:                                 # pragma: no cover
        return job, f"unreadable: {type(exc).__name__}", None, None
    if dec != DECODER[arm]:
        return job, f"decoder {dec}", None, None
    if ent.shape != (dec[1], dec[0]):
        return job, f"shape {ent.shape}", None, None
    return job, "ok", ent.astype(np.float32), float(np.mean(ent))


def load_csv(path: Path, need: tuple) -> list:
    if not path.exists():
        say(f"  {path.name} not found.")
        finish(1)
    with open(path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in need if c not in (reader.fieldnames or [])]
        if missing:
            say(f"  {path.name} lacks {missing}. Refusing to substitute defaults.")
            finish(1)
        return list(reader)


# ===========================================================================
#  Main
# ===========================================================================

def main() -> None:
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t_start = time.time()
    rule()
    say("  TRIAGE - Step 21b: TraceDet, reimplemented, under its own protocol")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}   torch {torch.__version__}, "
        f"{torch.get_num_threads()} threads")
    rule()
    say("")
    say("  No code was released; src/tracedet.py rebuilds it from the paper.")
    say(f"  Protocol: 200 train / 200 test per dataset, {R_DRAWS} independent")
    say("  draws, one model per model x dataset x draw. Gate declared in the")
    say("  docstring before any model was trained.")
    say("")

    # --- LOCK 1 ---------------------------------------------------------------
    rule("-")
    say("  LOCK 1 - the table is the one step 19a certified")
    rule("-")
    table = load_csv(FEATURES_CSV, ("arm", "dataset", "qid", "correct", "mode",
                                    "e_all_rounds", "e_content_all_rounds"))
    rows = {}
    ok1 = True
    for r in table:
        c = r["correct"].strip()
        key = (r["arm"], r["dataset"], r["qid"])
        if c not in ("True", "False") or key in rows:
            ok1 = False
            continue
        rows[key] = dict(arm=r["arm"], dataset=r["dataset"], qid=r["qid"],
                         wrong=c == "False", p=float(r["e_all_rounds"]),
                         c=float(r["e_content_all_rounds"]))
    for arm in ARMS:
        for ds in DATASETS:
            sel = [x for x in rows.values() if x["arm"] == arm and x["dataset"] == ds]
            got = (len(sel), sum(x["wrong"] for x in sel))
            good = got == EXPECTED[arm][ds]
            ok1 = ok1 and good
            say(f"    {arm:<6} {ds:<15} rows {got[0]:6d}  wrong {got[1]:6d}   "
                f"{'ok' if good else 'MISMATCH ' + str(EXPECTED[arm][ds])}")
    ok1 = ok1 and len(rows) == sum(v[0] for a in ARMS for v in EXPECTED[a].values())
    say(f"    {'PASS' if ok1 else 'FAIL'}")
    say("")

    # --- LOCK 2 ---------------------------------------------------------------
    rule("-")
    say("  LOCK 2 - step 21a's TRE scores cover exactly the table's rows")
    rule("-")
    tre_rows = load_csv(TRE_CSV, ("arm", "dataset", "qid", "correct", "tre"))
    seen = set()
    bad = 0
    for r in tre_rows:
        key = (r["arm"], r["dataset"], r["qid"])
        x = rows.get(key)
        if x is None or key in seen or (r["correct"] == "True") == x["wrong"]:
            bad += 1
            continue
        seen.add(key)
        x["tre"] = float(r["tre"])
    ok2 = bad == 0 and len(seen) == len(rows)
    say(f"    {len(seen)} of {len(rows)} rows matched, {bad} mismatched")
    say(f"    {'PASS' if ok2 else 'FAIL'}")
    say("")
    if not (ok1 and ok2):
        rule()
        say("  A LOCK FAILED. No trace read, no model trained.")
        rule()
        finish(1)

    # --- LOCK 3: the traces -----------------------------------------------------
    rule("-")
    say("  LOCK 3 - every entropy trace: present, decoder, shape, e_all_rounds")
    rule("-")
    jobs = [dict(arm=x["arm"], dataset=x["dataset"], qid=x["qid"])
            for x in rows.values()]
    say(f"    reading {len(jobs)} files, {WORKERS} at a time...")
    status = Counter()
    worst = 0.0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, (job, s, ent, p) in enumerate(pool.map(read_trace, jobs), 1):
            status[(job["arm"], s)] += 1
            if s == "ok":
                x = rows[(job["arm"], job["dataset"], job["qid"])]
                x["A"] = ent
                worst = max(worst, abs(p - x["p"]))
            if i % 5000 == 0:
                say(f"    {i:6d} / {len(jobs)}")
    ok3 = True
    for arm in ARMS:
        n = sum(1 for x in rows.values() if x["arm"] == arm)
        say(f"    {arm:<6} {status[(arm, 'ok')]:6d} / {n} ok")
        for (a, s), c in sorted(status.items()):
            if a == arm and s != "ok":
                say(f"             {c:6d}  {s}")
                ok3 = False
    say(f"    e_all_rounds recomputed: largest difference {worst:.2e} nats")
    ok3 = ok3 and worst <= P_TOL
    say(f"    {'PASS' if ok3 else 'FAIL'}")
    say("")
    if not ok3:
        rule()
        say("  LOCK 3 FAILED. No model trained.")
        rule()
        finish(1)

    # --- the draws ------------------------------------------------------------------
    rule("-")
    say(f"  TRACEDET PROTOCOL - {R_DRAWS} draws x 3 datasets x 2 arms, two models")
    say("  per draw (TraceDet, w/o Masking); AUROC on each draw's 200 test rows")
    rule("-")
    results = {}
    methods = ("tracedet", "no_mask", "ave_p", "ave_c", "tre")
    for ai, arm in enumerate(ARMS):
        results[arm] = {}
        for di, ds in enumerate(DATASETS):
            sel = [x for x in rows.values() if x["arm"] == arm and x["dataset"] == ds]
            sel.sort(key=lambda x: x["qid"])
            A = np.stack([x["A"] for x in sel])
            wrong = np.array([x["wrong"] for x in sel])
            per = {m: [] for m in methods}
            profiles, redraws = [], 0
            epochs = {"tracedet": [], "no_mask": []}
            for r in range(R_DRAWS):
                tr, te, rd = draw(len(sel), wrong, (config.SEED, ai, di, r))
                redraws += rd
                seed = config.SEED + 1000 * ai + 100 * di + r
                s_td, prof, ep_td = tracedet.fit_predict(A[tr], wrong[tr], A[te],
                                                         seed=seed)
                s_nm, _, ep_nm = tracedet.fit_predict(A[tr], wrong[tr], A[te],
                                                      seed=seed, masking=False)
                epochs["tracedet"].append(ep_td)
                epochs["no_mask"].append(ep_nm)
                per["tracedet"].append(auroc_of(s_td, wrong[te]))
                per["no_mask"].append(auroc_of(s_nm, wrong[te]))
                for m, key in (("ave_p", "p"), ("ave_c", "c"), ("tre", "tre")):
                    per[m].append(auroc_of([sel[i][key] for i in te], wrong[te]))
                profiles.append(prof)
            prof = np.mean(profiles, axis=0)
            results[arm][ds] = dict(per_draw=per, redraws=redraws,
                                    best_epochs=epochs,
                                    mask_mean=float(prof.mean()),
                                    mask_spread=float(prof.max() - prof.min()),
                                    mask_profile=[float(v) for v in prof])
            say(f"    {arm:<6} {ds:<15} TraceDet {np.mean(per['tracedet']):5.1f}"
                f" +/- {np.std(per['tracedet'], ddof=1):4.1f}   w/o Mask "
                f"{np.mean(per['no_mask']):5.1f}   TRE {np.mean(per['tre']):5.1f}"
                f"   epochs {np.mean(epochs['tracedet']):4.0f}/"
                f"{np.mean(epochs['no_mask']):3.0f}   ({time.time() - t_start:5.0f} s)")
    say("")

    # --- the gate ---------------------------------------------------------------------
    report = {}
    for arm in ARMS:
        exp = {m: np.mean([results[arm][ds]["per_draw"][m] for ds in DATASETS], axis=0)
               for m in methods}                 # one 3-dataset mean per draw
        pub = {m: sum(PUBLISHED_L64[arm][m].values()) / 3
               for m in ("tracedet", "no_mask")}
        rule("-")
        say(f"  {arm.upper()} - one experiment = the 3-dataset mean of one draw")
        rule("-")
        say("    method          mean    sd   95% PI for one experiment   "
            "published   inside")
        report[arm] = {}
        for m, label in (("tracedet", "TraceDet"), ("no_mask", "w/o Masking")):
            mu, sd, lo, hi = prediction_interval(exp[m])
            inside = lo <= pub[m] <= hi
            report[arm][m] = dict(mean=mu, sd=sd, pi95=[lo, hi], published=pub[m],
                                  inside=inside, per_draw=[float(v) for v in exp[m]])
            say(f"    {label:<13} {mu:6.1f} {sd:5.1f}   [{lo:5.1f}, {hi:5.1f}]"
                f"               {pub[m]:5.1f}      {'yes' if inside else 'NO'}")
        for m, label in (("ave_p", "Ave Entropy P"), ("ave_c", "Ave Entropy C"),
                         ("tre", "TRE")):
            mu, sd = float(np.mean(exp[m])), float(np.std(exp[m], ddof=1))
            report[arm][m] = dict(mean=mu, sd=sd, per_draw=[float(v) for v in exp[m]])
            say(f"    {label:<13} {mu:6.1f} {sd:5.1f}   (training-free, same test rows)")
        diff = exp["tracedet"] - exp["tre"]
        report[arm]["tracedet_minus_tre"] = dict(mean=float(diff.mean()),
                                                 sd=float(diff.std(ddof=1)))
        say(f"    TraceDet - TRE on the same draws: {diff.mean():+5.1f} "
            f"(sd {diff.std(ddof=1):4.1f})")
        say("")
        say("    selection mask (prior tau = 0.25): mean p / spread across steps")
        for ds in DATASETS:
            rr = results[arm][ds]
            say(f"      {ds:<15} {rr['mask_mean']:.3f} / {rr['mask_spread']:.3f}")
        say("")

    verdict = report["llada"]["tracedet"]["inside"]
    rule("-")
    say(f"  GATE  LLaDA TraceDet: published {report['llada']['tracedet']['published']:.2f}"
        f" in [{report['llada']['tracedet']['pi95'][0]:.2f}, "
        f"{report['llada']['tracedet']['pi95'][1]:.2f}]  ->  "
        f"{'CONSISTENT' if verdict else 'NOT CONSISTENT'}")
    rule("-")
    say("")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(dict(
        created=datetime.now().isoformat(timespec="seconds"),
        protocol=dict(n_train=N_TRAIN, n_test=N_TEST, draws=R_DRAWS,
                      early_stopping="20% of the 200 training rows, BCE"),
        config=tracedet.DEFAULT.__dict__, torch=torch.__version__,
        verdict="CONSISTENT" if verdict else "NOT CONSISTENT",
        summary=report, per_dataset=results, seed=config.SEED), indent=2),
        encoding="utf-8")
    say(f"  written: {OUT_JSON.name}")
    say("")

    rule()
    if verdict:
        say("  STEP 21b COMPLETE. The reimplementation is consistent with TraceDet")
        say("  at the precision a 200-question test measures.")
    else:
        say("  STEP 21b COMPLETE - reimplementation NOT consistent with the")
        say("  published number. Nothing is tuned toward it; the gap and the")
        say("  choice (caveat / ask the authors / drop) go to the guide meeting.")
    say("")
    say("  Next: step 21c - DynHD (no code released).")
    rule()
    finish(0)


# ===========================================================================
#  Regression tests:  python scripts/step21b_tracedet.py --test
# ===========================================================================

def _test() -> None:
    ok = True

    def check(name, got, want, tol=1e-9):
        nonlocal ok
        if isinstance(want, bool) or not isinstance(want, (int, float)):
            good = got == want
        else:
            good = abs(got - want) <= tol
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  {name}: {got!r} (want {want!r})")

    torch.set_num_threads(max(1, os.cpu_count() or 1))

    # Sinusoidal encoding: row 0 is sin(0)=0 / cos(0)=1 alternating.
    enc = tracedet.sinusoidal(8, 4)
    check("sinusoidal shape", enc.shape, (8, 4))
    check("sinusoidal row 0", enc[0].tolist(), [0.0, 1.0, 0.0, 1.0])

    # Bernoulli KL: zero at the prior, positive away from it.
    kl = tracedet.bernoulli_kl(torch.tensor([0.25, 0.9, 0.01]), 0.25)
    check("KL is zero at the prior", abs(float(kl[0])) < 1e-6, True)
    check("KL positive away from the prior", bool((kl[1:] > 0).all()), True)
    want = 0.9 * math.log(0.9 / 0.25) + 0.1 * math.log(0.1 / 0.75)
    check("KL by hand at p = 0.9", float(kl[1]), want, 1e-5)

    # A strong, step-localised signal must be learnable by both variants,
    # and training must be deterministic under the seed.
    rng = np.random.default_rng(0)

    def make(n):
        y = rng.random(n) < 0.5
        A = rng.gamma(1.5, 0.5, size=(n, 16, 12)).astype(np.float32)
        A[y, 10:14, 0:4] += 1.5
        return A, y

    Atr, ytr = make(120)
    Ate, yte = make(120)
    cfg = tracedet.Config(max_epochs=30)
    s1, prof, ep1 = tracedet.fit_predict(Atr, ytr, Ate, seed=3, cfg=cfg)
    s2, _, _ = tracedet.fit_predict(Atr, ytr, Ate, seed=3, cfg=cfg)
    check("deterministic under a seed", bool(np.array_equal(s1, s2)), True)
    check("probabilities in [0, 1]", bool(((s1 >= 0) & (s1 <= 1)).all()), True)
    check("one score per test row", s1.shape, (120,))
    check("mask profile has one value per step", prof.shape, (16,))
    check("TraceDet learns a strong signal", auroc_of(s1, yte) > 90, True)
    check("kept epoch within the budget", 1 <= ep1 <= 30, True)
    s3, prof3, _ = tracedet.fit_predict(Atr, ytr, Ate, seed=3, cfg=cfg,
                                        masking=False)
    check("w/o Masking learns a strong signal", auroc_of(s3, yte) > 90, True)
    check("w/o Masking has no mask", prof3, None)

    # Early-stopping split: stratified, disjoint, both classes on both sides.
    y = np.zeros(200, dtype=bool)
    y[:33] = True
    fit, val = tracedet.early_stopping_split(y, 0.2, seed=5)
    check("early-stopping split sizes", (fit.size, val.size), (160, 40))
    check("early-stopping split disjoint", len(set(fit) & set(val)), 0)
    check("validation positives = round(0.2 x 33)", int(y[val].sum()), 7)

    # Draws: disjoint, 200 / 200, deterministic, both classes present.
    wrong = np.zeros(1000, dtype=bool)
    wrong[:40] = True                                # rare positives
    tr, te, rd = draw(1000, wrong, (1, 2, 3))
    tr2, te2, _ = draw(1000, wrong, (1, 2, 3))
    check("draw sizes", (tr.size, te.size), (200, 200))
    check("train and test disjoint", len(set(tr) & set(te)), 0)
    check("draw deterministic", bool(np.array_equal(tr, tr2) and np.array_equal(te, te2)),
          True)
    check("both classes in both halves",
          bool(0 < wrong[tr].sum() < 200 and 0 < wrong[te].sum() < 200), True)

    # Prediction interval by hand.
    x = np.array([70.0, 72.0, 68.0, 71.0, 69.0, 73.0, 70.0, 71.0, 69.0, 72.0])
    m, s, lo, hi = prediction_interval(x)
    half = 2.2621571627982 * x.std(ddof=1) * math.sqrt(1.1)
    check("prediction interval by hand", (round(lo, 9), round(hi, 9)),
          (round(m - half, 9), round(m + half, 9)))

    # The published anchors average as stated in the docstring.
    check("LLaDA TraceDet L=64 mean", round(sum(PUBLISHED_L64["llada"]["tracedet"]
                                                .values()) / 3, 2), 71.63)
    check("LLaDA w/o Masking L=64 mean", round(sum(PUBLISHED_L64["llada"]["no_mask"]
                                                   .values()) / 3, 2), 69.03)

    print("\n  " + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        _test()
    main()
