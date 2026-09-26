#!/usr/bin/env python3
"""
Step 21a - TRE, the training-free trajectory baseline, both arms
================================================================

    modal run modal_app.py::run_cpu --script step21a_tre.py

CPU only, free. Reads `step19c_features.csv` and all 24,579 trajectories.
Writes one score per generation. Changes no label and no feature.

Why TRE comes first in step 21
------------------------------
Step 21 has to put the strongest published trajectory detectors on OUR rows,
because published AUROCs in this literature are not comparable with each
other: DynHD and TRE both reprint TraceDet's baseline rows digit for digit
while evaluating on different splits with different labellers
(claude/step20-ave-entropy-definition.md). Of the candidates:

    TraceDet   no public code          reimplemented from the paper - 21b
    DynHD      no public code (TRE's   reimplemented from the paper - 21c
               authors say so)
    TRE        closed form, no         computed EXACTLY from our logs - here
               training, one run

TRE reports 82.7 average AUROC on LLaDA - within 1.5 points of DynHD's 84.2 -
and is the only strong method whose definition leaves nothing to guess. It
needs per-round, per-position entropy and which positions were revealed when:
exactly the two arrays `src/logging_patch.py` recorded. No new GPU run.

The definition (src/baselines.py, quoted from arXiv 2607.22661)
---------------------------------------------------------------
    TRE = sum_{t=1..T} (t/T) * sum_{i revealed at step t} H_t(i)

"entropy mass", a SUM, because risk depends "on the amount of uncertain
content being revealed"; linear weights, so late reveals count most; "a larger
score indicates a higher hallucination risk". Fixed readings where the paper
is silent: our round r is its step t = r + 1; H_t(i) is the entropy logged in
the round that revealed i; padding and EOS are NOT excluded - the paper
excludes nothing.

THE LOCKS - no AUROC is computed unless all pass
================================================
  LOCK 1  step19c_features.csv is the table step 19a certified (the same
          counts step 20 checked)
  LOCK 2  every trajectory, both arms: present, readable, its arm's decoder,
          a well-formed reveal log (all masked at round 0, nothing re-masked),
          LLaDA revealing exactly one position per round, the stored
          `e_all_rounds` recomputed bit-for-bit (<= 1e-6 nats), and the
          stored answer length recounted from `final_ids` - the row and the
          file describe the same generation
  LOCK 3  TRE computed two independent ways - round by round from the reveal
          mask (`baselines.tre`) and position by position from
          `Trajectory.revealed_at` (`baselines.tre_by_position`) - agrees on
          every trajectory, for TRE and its content-only variant

WHAT IS REPORTED - overall AUROC per arm and dataset, nothing per mode
=======================================================================
Per-failure-mode AUROCs are step 23, after gate 2 is repaired (18f). Here:

  TRE             the published method, with a 95% bootstrap interval
  context         Ave Entropy as defined at step 20 (P) and its content-only
                  variant (C), on the same rows
  sensitivity     T1 content positions only; T2 uniform weights (w_t = 1);
                  Spearman(TRE, answer length). Declared here; none replaces
                  TRE.
  published       TRE's own L = 64 AUROCs - DESCRIPTIVE, not a gate: TRE
                  scored 800 questions per dataset with GPT-4o-mini labels
                  and DISCARDED every question whose two judgments
                  conflicted. Removing contested items removes hard cases, so
                  their population is not ours and their numbers are expected
                  to sit above ours. TRE also does not state its block length;
                  ours is 32 on LLaDA.

Expectations written down before the run (hypotheses, not gates)
  H1  TRE > Ave Entropy (P) on LLaDA - TRE's own ablation: revealing-token
      mass beats the all-token mean.
  H2  our TRE AUROC is below TRE's published L = 64 values (their filtering).

OUTPUTS
=======
  outputs/tables/step21a_tre_scores.csv   arm, dataset, qid, correct, tre,
                                          tre_content, tre_uniform
  outputs/tables/step21a_tre.json         every AUROC, interval, check
  outputs/step21a_tre.txt                 this report

Regression tests (no data needed):  python scripts/step21a_tre.py --test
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
    from src import baselines, config, logging_patch
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is src/baselines.py saved next to src/config.py?")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Inputs and outputs
# ---------------------------------------------------------------------------
FEATURES_CSV = config.TAB_DIR / "step19c_features.csv"
OUT_SCORES = config.TAB_DIR / "step21a_tre_scores.csv"
OUT_JSON = config.TAB_DIR / "step21a_tre.json"
REPORT_PATH = config.OUT_DIR / "step21a_tre.txt"

ROOT = {"llada": config.TRAJ_DIR / "phasec" / config.RUN_TAG,
        "dream": (config.TRAJ_DIR / "phasec_dream"
                  / f"dream_g{config.GEN_LENGTH}s{config.DENOISING_STEPS}_origin")}
SUBDIR = {"llada": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa_brief"},
          "dream": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa"}}
DECODER = {"llada": (64, 64, 32), "dream": (64, 64, 64)}   # gen, steps, block
WORKERS = 32

ARMS = ("llada", "dream")
DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")

# What step 19a certified: (rows, wrong). Identical to step 20's LOCK 1.
EXPECTED = {
    "llada": {"triviaqa": (3750, 2315), "hotpotqa": (7370, 5907),
              "commonsenseqa": (1197, 198)},
    "dream": {"triviaqa": (3742, 2089), "hotpotqa": (7323, 6026),
              "commonsenseqa": (1197, 246)},
}
REQUIRED_COLUMNS = ("arm", "dataset", "qid", "correct", "mode", "n_content",
                    "e_all_rounds", "e_content_all_rounds")

# TRE's Table 1 (arXiv 2607.22661), AUROC %, per dataset (L = 128, L = 64),
# and the published six-column average. Column order as printed there:
# "TriviaQA 128 | 64 | HotpotQA 128 | 64 | CSQA 128 | 64 | Avg".
TRE_PUBLISHED = {
    "llada": {"triviaqa": (82.2, 86.5), "hotpotqa": (85.6, 88.1),
              "commonsenseqa": (79.0, 75.0), "avg": 82.7},
    "dream": {"triviaqa": (83.9, 84.8), "hotpotqa": (80.6, 81.0),
              "commonsenseqa": (77.7, 78.4), "avg": 81.1},
}
L64 = 1
TRE_TEST_N = 800                      # test questions per dataset in TRE

N_BOOT = 1000
P_TOL = 1e-6                          # nats, stored vs recomputed Ave Entropy
IMPL_RTOL = 1e-9                      # the two TRE implementations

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
#  Statistics (the same definitions as step 20; consolidated in step 22's
#  src/evaluate.py, which must reproduce both scripts' numbers)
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


def hanley_mcneil_se(a: float, n_pos: float, n_neg: float) -> float:
    """Hanley & McNeil (1982) standard error of an AUROC `a` (a fraction)."""
    q1 = a / (2.0 - a)
    q2 = 2.0 * a * a / (1.0 + a)
    var = (a * (1.0 - a) + (n_pos - 1.0) * (q1 - a * a)
           + (n_neg - 1.0) * (q2 - a * a)) / (n_pos * n_neg)
    return math.sqrt(var)


def bootstrap(groups: list, seed: int, n_boot: int = N_BOOT) -> np.ndarray:
    """(n_boot, k) AUROCs in points; positives and negatives resampled
    separately inside each group, so class sizes stay fixed."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(groups)))
    for b in range(n_boot):
        for j, (pos, neg) in enumerate(groups):
            out[b, j] = 100 * auroc(rng.choice(pos, pos.size),
                                    rng.choice(neg, neg.size))
    return out


def ci(x) -> tuple:
    lo, hi = np.percentile(np.asarray(x, dtype=float), [2.5, 97.5])
    return float(lo), float(hi)


def rankdata(x) -> np.ndarray:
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


# ===========================================================================
#  One trajectory
# ===========================================================================

def process(job: dict):
    """Load, check and score one trajectory. Never raises: a failure is a
    status, counted, so one bad file cannot hide in a crash traceback."""
    arm, ds, qid = job["arm"], job["dataset"], job["qid"]
    path = ROOT[arm] / SUBDIR[arm][ds] / f"{qid}.npz"
    if not path.exists():
        return job, "missing", None
    try:
        traj = logging_patch.Trajectory.load(path)
    except Exception as exc:                                 # pragma: no cover
        return job, f"unreadable: {type(exc).__name__}", None
    got = (int(traj.gen_length), int(traj.steps), int(traj.block_length))
    if got != DECODER[arm]:
        return job, f"decoder {got}", None
    shape = (got[1], got[0])
    if traj.entropy.shape != shape or traj.mask_state.shape != shape:
        return job, f"shape {traj.entropy.shape}", None
    problem = baselines.reveal_log_problem(traj.mask_state)
    if problem:
        return job, f"reveal log: {problem}", None
    per_round = baselines.revealing(traj.mask_state).sum(axis=1)
    if arm == "llada" and not (per_round == 1).all():
        return job, "llada not one reveal per round", None

    content = (traj.final_ids != traj.eos_id) & (traj.final_ids != traj.mask_id)
    rev_at = traj.revealed_at()
    return job, "ok", dict(
        ave_entropy=baselines.ave_entropy(traj.entropy),
        n_content=int(content.sum()),
        tre=baselines.tre(traj.entropy, traj.mask_state),
        tre_content=baselines.tre(traj.entropy, traj.mask_state,
                                  positions=content),
        tre_uniform=baselines.tre(traj.entropy, traj.mask_state,
                                  weighting="uniform"),
        tre_check=baselines.tre_by_position(traj.entropy, rev_at),
        tre_content_check=baselines.tre_by_position(traj.entropy, rev_at,
                                                    positions=content))


# ===========================================================================
#  Main
# ===========================================================================

def load_table() -> list:
    if not FEATURES_CSV.exists():
        say(f"  {FEATURES_CSV.name} not found. Run step 19c first.")
        finish(1)
    with open(FEATURES_CSV, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            say(f"  {FEATURES_CSV.name} lacks columns {missing}. Refusing to "
                f"substitute defaults.")
            finish(1)
        return list(reader)


def lock_table(table: list):
    """LOCK 1 - step 20's check, unchanged."""
    ok = True
    rows = []
    keys = Counter()
    bad_correct = bad_mode = bad_float = 0
    for r in table:
        keys[(r["arm"], r["dataset"], r["qid"])] += 1
        c = r["correct"].strip()
        if c not in ("True", "False"):
            bad_correct += 1
            continue
        if (c == "True") != (r["mode"] == "correct"):
            bad_mode += 1
        try:
            vals = [float(r[k]) for k in ("e_all_rounds", "e_content_all_rounds",
                                          "n_content")]
        except ValueError:
            bad_float += 1
            continue
        if not all(math.isfinite(v) for v in vals):
            bad_float += 1
            continue
        rows.append(dict(arm=r["arm"], dataset=r["dataset"], qid=r["qid"],
                         wrong=c == "False", mode=r["mode"], p=vals[0],
                         c=vals[1], n=vals[2]))
    say("    arm     dataset           rows  expected    wrong  expected")
    for arm in ARMS:
        for ds in DATASETS:
            sel = [x for x in rows if x["arm"] == arm and x["dataset"] == ds]
            got = (len(sel), sum(x["wrong"] for x in sel))
            good = got == EXPECTED[arm][ds]
            ok = ok and good
            say(f"    {arm:<7} {ds:<15} {got[0]:6d}  {EXPECTED[arm][ds][0]:8d}   "
                f"{got[1]:6d}  {EXPECTED[arm][ds][1]:8d}   "
                f"{'ok' if good else 'MISMATCH'}")
    extra = sum(1 for r in table if r["arm"] not in ARMS
                or r["dataset"] not in DATASETS)
    dup = sum(1 for v in keys.values() if v > 1)
    for label, n in (("duplicate keys", dup), ("unparseable 'correct'", bad_correct),
                     ("correct <=> mode violations", bad_mode),
                     ("non-finite scores", bad_float), ("unknown arm/dataset", extra)):
        say(f"    {label:<30} {n:6d}")
        ok = ok and n == 0
    return ok, rows


def groups_for(rows: list, arm: str, key: str) -> list:
    out = []
    for ds in DATASETS:
        sel = [x for x in rows if x["arm"] == arm and x["dataset"] == ds]
        out.append((np.array([x[key] for x in sel if x["wrong"]], dtype=float),
                    np.array([x[key] for x in sel if not x["wrong"]], dtype=float)))
    return out


def aurocs(groups: list) -> list:
    return [100 * auroc(pos, neg) for pos, neg in groups]


def main() -> None:
    rule()
    say("  TRIAGE - Step 21a: TRE, the training-free trajectory baseline")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}")
    rule()
    say("")
    say("  TRE (arXiv 2607.22661) = sum over steps t of (t/T) x the SUMMED")
    say("  entropy of the positions revealed at step t. No training, one run.")
    say("  Computed from the logged entropy and reveal record - no GPU.")
    say("")

    # --- transcription ----------------------------------------------------------
    rule("-")
    say("  TRANSCRIPTION - TRE's published columns reproduce its published Avg")
    rule("-")
    trans_ok = True
    for arm in ARMS:
        t = TRE_PUBLISHED[arm]
        mean6 = sum(v for ds in DATASETS for v in t[ds]) / 6
        good = abs(mean6 - t["avg"]) <= 0.05 + 1e-9
        trans_ok = trans_ok and good
        say(f"    {arm:<6} six columns average {mean6:6.3f}, published "
            f"{t['avg']:.1f}   {'ok' if good else 'MISMATCH'}")
    say(f"    {'PASS' if trans_ok else 'FAIL'}")
    say("")

    # --- LOCK 1 -----------------------------------------------------------------
    rule("-")
    say("  LOCK 1 - the table is the one step 19a certified")
    rule("-")
    lock1, rows = lock_table(load_table())
    say(f"    {'PASS' if lock1 else 'FAIL'}")
    say("")
    if not (trans_ok and lock1):
        rule()
        say("  A LOCK FAILED. No trajectory read, no AUROC computed.")
        rule()
        finish(1)

    # --- read every trajectory ----------------------------------------------------
    rule("-")
    say("  LOCK 2 - every trajectory: present, decoder, reveal log, and the")
    say("           row and the file describe the same generation")
    rule("-")
    say(f"    reading {len(rows)} files, {WORKERS} at a time...")
    by_key = {(x["arm"], x["dataset"], x["qid"]): x for x in rows}
    jobs = [dict(arm=x["arm"], dataset=x["dataset"], qid=x["qid"]) for x in rows]
    results = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, res in enumerate(pool.map(process, jobs), 1):
            results.append(res)
            if i % 5000 == 0:
                say(f"    {i:6d} / {len(rows)}")
    status = Counter((j["arm"], s) for j, s, _m in results)
    lock2 = True
    for arm in ARMS:
        n = sum(1 for x in rows if x["arm"] == arm)
        say(f"    {arm:<6} {status[(arm, 'ok')]:6d} / {n} ok")
        for (a, s), c in sorted(status.items()):
            if a == arm and s != "ok":
                say(f"             {c:6d}  {s}")
                lock2 = False
    worst_p = 0.0
    exact_p = n_ok = len_bad = 0
    for j, s, m in results:
        if s != "ok":
            continue
        n_ok += 1
        x = by_key[(j["arm"], j["dataset"], j["qid"])]
        x.update(m)
        d = abs(m["ave_entropy"] - x["p"])
        worst_p = max(worst_p, d)
        exact_p += m["ave_entropy"] == x["p"]
        len_bad += m["n_content"] != int(x["n"])
    say(f"    Ave Entropy recomputed: {exact_p} of {n_ok} bit-exact, largest "
        f"difference {worst_p:.2e} nats")
    say(f"    answer length recounted from final_ids: {n_ok - len_bad} of {n_ok} "
        f"agree")
    lock2 = lock2 and worst_p <= P_TOL and len_bad == 0
    say(f"    {'PASS' if lock2 else 'FAIL'}")
    say("")
    if not lock2:
        rule()
        say("  LOCK 2 FAILED. The table and the files do not describe the same")
        say("  generations. No AUROC computed.")
        rule()
        finish(1)

    # --- LOCK 3 -------------------------------------------------------------------
    rule("-")
    say("  LOCK 3 - TRE two independent ways: round by round (reveal mask) and")
    say("           position by position (Trajectory.revealed_at)")
    rule("-")
    worst = {"tre": 0.0, "tre_content": 0.0}
    for x in rows:
        for k in worst:
            scale = max(1.0, abs(x[k]))
            worst[k] = max(worst[k], abs(x[k] - x[k + "_check"]) / scale)
    lock3 = all(v <= IMPL_RTOL for v in worst.values())
    for k, v in worst.items():
        say(f"    {k:<12} largest relative disagreement {v:.2e}  "
            f"(limit {IMPL_RTOL:g})")
    say(f"    {'PASS' if lock3 else 'FAIL'}")
    say("")
    if not lock3:
        rule()
        say("  LOCK 3 FAILED. The two implementations of TRE disagree; one of")
        say("  them does not compute the published formula. No AUROC computed.")
        rule()
        finish(1)

    # --- RESULTS --------------------------------------------------------------------
    rule("-")
    say("  TRE - overall AUROC per dataset; positives = wrong answers")
    rule("-")
    report = {}
    for arm in ARMS:
        g = groups_for(rows, arm, "tre")
        a = aurocs(g)
        boot = bootstrap(g, config.SEED)
        a_p = aurocs(groups_for(rows, arm, "p"))
        a_c = aurocs(groups_for(rows, arm, "c"))
        pub = TRE_PUBLISHED[arm]
        say(f"  {arm.upper()}")
        say("    dataset          wrong  correct    TRE   95% CI          "
            "AveEnt P   AveEnt C")
        for j, ds in enumerate(DATASETS):
            lo, hi = ci(boot[:, j])
            say(f"    {ds:<15} {len(g[j][0]):6d}   {len(g[j][1]):6d}   {a[j]:5.1f}"
                f"   [{lo:5.1f}, {hi:5.1f}]     {a_p[j]:5.1f}      {a_c[j]:5.1f}")
        lo, hi = ci(boot.mean(axis=1))
        say(f"    {'MEAN (unweighted)':<31} {np.mean(a):5.1f}   [{lo:5.1f}, {hi:5.1f}]"
            f"     {np.mean(a_p):5.1f}      {np.mean(a_c):5.1f}")
        say("")
        say("    against TRE's published L = 64 values (DESCRIPTIVE - their")
        say("    labels discard contested questions; not our population):")
        pub_rows = {}
        for j, ds in enumerate(DATASETS):
            rows_ds = [x for x in rows if x["arm"] == arm and x["dataset"] == ds]
            p_wrong = sum(x["wrong"] for x in rows_ds) / len(rows_ds)
            val = pub[ds][L64]
            half = 196 * hanley_mcneil_se(val / 100, TRE_TEST_N * p_wrong,
                                          TRE_TEST_N * (1 - p_wrong))
            pub_rows[ds] = dict(published=val, ours=a[j], sampling_half_width=half)
            say(f"      {ds:<15} ours {a[j]:5.1f}   published {val:5.1f} "
                f"(+/- {half:4.1f} at n=800)   diff {a[j] - val:+5.1f}")
        pub_mean = sum(pub[ds][L64] for ds in DATASETS) / len(DATASETS)
        say(f"      {'mean':<15} ours {np.mean(a):5.1f}   published {pub_mean:5.1f}"
            f"                   diff {np.mean(a) - pub_mean:+5.1f}")
        say("")
        report[arm] = dict(
            tre=dict(per_dataset=dict(zip(DATASETS, a)), mean=float(np.mean(a)),
                     ci95_mean=list(ci(boot.mean(axis=1))),
                     ci95_per_dataset={ds: list(ci(boot[:, j]))
                                       for j, ds in enumerate(DATASETS)}),
            ave_entropy_p=dict(zip(DATASETS, a_p)),
            ave_entropy_c=dict(zip(DATASETS, a_c)),
            published_l64=pub_rows, published_l64_mean=pub_mean)

    # --- SENSITIVITY ------------------------------------------------------------------
    rule("-")
    say("  SENSITIVITY - declared before the run; none replaces TRE")
    rule("-")
    say("    arm    variant                          trivia  hotpot    csqa    MEAN")
    for arm in ARMS:
        report[arm]["sensitivity"] = {}
        for key, label in (("tre", "TRE (published definition)"),
                           ("tre_content", "T1 content positions only"),
                           ("tre_uniform", "T2 uniform weights, w_t = 1")):
            a = aurocs(groups_for(rows, arm, key))
            report[arm]["sensitivity"][key] = dict(zip(DATASETS, a))
            say(f"    {arm:<6} {label:<31} " + "  ".join(f"{v:6.1f}" for v in a)
                + f"  {np.mean(a):6.1f}")
        rho = spearman([x["tre"] for x in rows if x["arm"] == arm],
                       [x["n"] for x in rows if x["arm"] == arm])
        report[arm]["spearman_tre_length"] = rho
        say(f"    {arm:<6} Spearman(TRE, answer length) {rho:+.3f}")
        say("")

    # --- expectations -------------------------------------------------------------------
    rule("-")
    say("  EXPECTATIONS written before the run")
    rule("-")
    h1 = report["llada"]["tre"]["mean"] > float(np.mean(
        list(report["llada"]["ave_entropy_p"].values())))
    h2 = report["llada"]["tre"]["mean"] < report["llada"]["published_l64_mean"]
    say(f"    H1  TRE > Ave Entropy (P) on LLaDA        "
        f"{'held' if h1 else 'did NOT hold'}")
    say(f"    H2  ours below TRE's published L = 64     "
        f"{'held' if h2 else 'did NOT hold'}")
    say("")

    # --- write --------------------------------------------------------------------------
    OUT_SCORES.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_SCORES, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "dataset", "qid", "correct", "tre", "tre_content",
                    "tre_uniform"])
        for x in rows:
            w.writerow([x["arm"], x["dataset"], x["qid"], not x["wrong"],
                        repr(x["tre"]), repr(x["tre_content"]),
                        repr(x["tre_uniform"])])
    OUT_JSON.write_text(json.dumps(dict(
        created=datetime.now().isoformat(timespec="seconds"),
        source="TRE, arXiv 2607.22661, Table 1; definition in src/baselines.py",
        definition=("sum over steps t=1..T of (t/T) x the summed entropy of the "
                    "positions revealed at step t; padding and EOS included; "
                    "higher = more likely wrong"),
        checks=dict(transcription=trans_ok, lock1=lock1, lock2=lock2, lock3=lock3,
                    impl_worst_relative=worst),
        results=report, expectations=dict(h1_tre_beats_ave_entropy=h1,
                                          h2_below_published=h2),
        n_boot=N_BOOT, seed=config.SEED), indent=2), encoding="utf-8")
    say(f"  written: {OUT_SCORES.name}, {OUT_JSON.name}")
    say("")

    rule()
    say("  STEP 21a COMPLETE. TRE is computed exactly, on every row, both arms.")
    say("")
    say("  Next: step 21b - TraceDet, reimplemented from its paper (no code")
    say("  was released), checked against its own published L = 64 numbers.")
    rule()
    finish(0)


# ===========================================================================
#  Regression tests:  python scripts/step21a_tre.py --test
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

    # A 3-position, 3-round log. Round 0 reveals position 1; round 1 reveals
    # position 0; position 2 stays masked and is revealed in the last round.
    ms = np.array([[1, 1, 1],
                   [1, 0, 1],
                   [0, 0, 1]], dtype=np.uint8)
    ent = np.array([[0.9, 0.2, 2.0],
                    [0.6, 0.1, 1.5],
                    [0.1, 0.1, 1.2]], dtype=np.float32)
    check("well-formed reveal log", baselines.reveal_log_problem(ms), None)
    rev = baselines.revealing(ms)
    check("each position revealed exactly once",
          rev.sum(axis=0).tolist(), [1, 1, 1])
    check("revealing rounds", [int(np.flatnonzero(rev[:, i])[0]) for i in range(3)],
          [1, 0, 2])
    # TRE by hand: position 1 at t=1 (w 1/3, H 0.2); position 0 at t=2
    # (w 2/3, H 0.6); position 2 at t=3 (w 1, H 1.2).
    want = (1 / 3) * 0.2 + (2 / 3) * 0.6 + 1.0 * 1.2
    check("TRE by hand", baselines.tre(ent, ms), want, 1e-6)
    check("uniform weights by hand", baselines.tre(ent, ms, weighting="uniform"),
          0.2 + 0.6 + 1.2, 1e-6)
    check("content-only drops position 2",
          baselines.tre(ent, ms, positions=[True, True, False]),
          (1 / 3) * 0.2 + (2 / 3) * 0.6, 1e-6)
    check("the second implementation agrees",
          baselines.tre_by_position(ent, np.array([1, 0, 2])),
          baselines.tre(ent, ms), 1e-12)
    # revealed_at from the project's Trajectory class matches `revealing`.
    t = logging_patch.Trajectory(
        pred_ids=np.zeros((3, 3), np.int32), pred_probs=np.zeros((3, 3), np.float32),
        entropy=ent, mask_state=ms, final_ids=np.zeros(3, np.int32))
    check("Trajectory.revealed_at agrees with revealing()",
          t.revealed_at().tolist(), [1, 0, 2])

    # Malformed logs are refused, never scored.
    check("re-masking refused",
          baselines.reveal_log_problem(np.array([[1, 1], [0, 1], [1, 0]])) is not None,
          True)
    check("unmasked at round 0 refused",
          baselines.reveal_log_problem(np.array([[0, 1], [0, 0]])) is not None, True)
    try:
        baselines.tre(ent, ms, weighting="exponential")
        check("unknown weighting raises", False, True)
    except ValueError:
        check("unknown weighting raises", True, True)

    # Ave Entropy here is step 20's expression exactly.
    check("ave_entropy is np.mean of the float32 matrix",
          baselines.ave_entropy(ent), float(np.mean(ent)), 0.0)

    # Random logs: two implementations agree; LLaDA-like logs reveal one/round.
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(200):
        T, L = 16, 16
        order = rng.permutation(L)
        ms_r = np.ones((T, L), np.uint8)
        for r in range(T):
            ms_r[r, order[:r]] = 0
        e = rng.gamma(1.5, 0.7, size=(T, L)).astype(np.float32)
        ra = np.empty(L, int)
        ra[order] = np.arange(L)
        worst = max(worst, abs(baselines.tre(e, ms_r)
                               - baselines.tre_by_position(e, ra)))
    check("implementations agree on 200 random one-per-round logs",
          worst <= 1e-12, True)

    # AUROC and the transcription check.
    check("auroc perfect", auroc([2, 3], [0, 1]), 1.0)
    check("auroc ties", auroc([1, 1], [1]), 0.5)
    for arm in ARMS:
        tp = TRE_PUBLISHED[arm]
        six = [v for ds in DATASETS for v in tp[ds]]
        check(f"{arm}: TRE's six columns round to its Avg",
              abs(sum(six) / 6 - tp["avg"]) <= 0.05 + 1e-9, True)

    print("\n  " + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        _test()
    main()
