#!/usr/bin/env python3
"""
Step 20 - LOCK: reproduce TraceDet's Ave Entropy baseline on LLaDA
==================================================================

    modal run modal_app.py::run_cpu --script step20_ave_entropy_lock.py

CPU only, free. Reads `step19c_features.csv` and re-reads LLaDA's 12,317
trajectories (two of their five arrays). Changes no label and no feature.

Why this step exists
--------------------
Every number after this point is a detector's AUROC on our trajectories and
our labels. If the pipeline that produces them were broken - a label join off
by a row, a score read with the wrong sign, entropy taken at the wrong
positions - every later table would still print, and every one would be wrong.
The one external check available is a baseline someone else has published on
the same model and datasets: TraceDet's Ave Entropy. This step computes it from
TraceDet's own words and asks whether it lands where they reported it.

WHAT TRACEDET SAYS (arXiv 2510.01274 v1, ICLR 2026)
===================================================
  The definition, in full (baselines):
    "Ave Entropy uses the average of step-wise entropies as a naive confidence
     measure."
  What a step's entropy is taken over (method):
    "the D-LLM predicts all masked tokens from s_t and generates a full token
     sequence ... from distribution P_theta(r_0 | r_{T-t}, p_0)"
    "we define the action trace using distributional statistics, specifically
     the token-wise entropy trace derived from P_theta"
  Nothing in the paper or its appendix excludes padding, EOS, or positions
  that are already decoded.
  Evaluation: 400 validation-split questions per dataset, "partitioned into 200
  validation and 200 testing instances"; hallucination labels from a Qwen3-8B
  judge (open-domain QA) or direct comparison (multiple choice); AUROC.

THE DEFINITION, FIXED HERE BEFORE ANY AUROC IS COMPUTED
=======================================================
  Primary (P). For one question: at each of the T = 64 denoising rounds, the
  mean over ALL L = 64 generated positions of the Shannon entropy (nats) of the
  model's full-vocabulary distribution; then the mean of those 64 step-wise
  values. Padding, EOS and already-decoded positions are included, because the
  text includes a "full token sequence" and excludes nothing. With equal
  positions per round this is the mean of the whole (T x L) entropy matrix -
  exactly `e_all_rounds` in src/features.py, registered at step 19c as
  BASELINE_SUPPORT for this purpose.

  Direction: a HIGHER Ave Entropy means MORE likely hallucinated. The positive
  class is a wrong answer. Declared, not chosen: an AUROC below 50 is reported
  as below 50.

THE ANCHOR - corrected from the plan
====================================
  TraceDet Table 2, LLaDA-8B-Instruct, Ave Entropy (AUROC %):

      TriviaQA  128 / 64    61.3 / 68.3
      HotpotQA  128 / 64    56.2 / 58.1
      CSQA      128 / 64    63.8 / 68.8          'Ave' over all six: 62.8

  The plan's 62-65 band was built around 62.8, the mean over BOTH generation
  lengths. Every trajectory in this project is L = 64. The like-for-like anchor
  is the mean of the three L = 64 columns: (68.3 + 58.1 + 68.8) / 3 = 65.07.

THE GATE - declared before computation
======================================
  TraceDet's numbers each rest on 200 test questions. By Hanley & McNeil
  (1982), at our per-dataset wrong rates, a 200-question AUROC near these
  values carries a standard error of 3.7-5.4 points; their three-dataset mean,
  2.7 points. The plan's 3-point band was narrower than the reference's own
  measurement error, so a pass or a fail inside it would have been noise.

      band = 65.07 +/- 1.96 * sqrt(SE_TraceDet^2 + SE_ours^2)

  with both SEs from Hanley & McNeil at the ANCHOR values and from COUNTS only.
  No score is read to set it. With step 19a's counts it is [59.45, 70.68],
  recorded in claude/step20-ave-entropy-definition.md before this script ran.

  PASS   our three-dataset mean (unweighted, as TraceDet's 'Ave') is inside
         the band: our pipeline is indistinguishable from TraceDet's at the
         precision TraceDet measured. Step 21 may start.
  FAIL   outside. Step 21 is blocked. The sensitivity rows below are the
         declared diagnostics; the primary definition is NOT replaced by
         whichever variant lands.

SENSITIVITY - declared here, reported after the verdict, cannot change it
=========================================================================
  M  masked positions only: each round's entropy averaged over the positions
     still masked entering it (the positions the model is predicting)
  C  content positions only - src/features.py's rule (`e_content_all_rounds`)
  E  the primary score with echo and degenerate wrong answers removed: these
     are format failures, and their share depends on the prompt
  L  answer length alone (`n_content`), longer = more suspicious - a CONTROL.
     19c measured Spearman(e_all_rounds, n_content) up to 0.80: this row says
     how much of the baseline's separation length alone would deliver.

KNOWN PROTOCOL DIFFERENCES - none can be matched from the text
==============================================================
  1. Labels. TraceDet: Qwen3-8B judge (90% / 84% agreement with humans on
     TriviaQA / HotpotQA). Ours: string matching, 96% against hand labels; the
     same judge was measured and rejected at step 15. Label noise pulls AUROC
     toward 50, so cleaner labels predict a slightly HIGHER AUROC here.
  2. Test set. TraceDet: 200 random questions per dataset. Ours: every
     question generated - 3,750 / 7,370 / 1,197.
  3. Decoder. TraceDet states neither block length nor remasking settings.
     Ours: steps 64, block 32, low-confidence remasking, temperature 0.
  4. Prompt. TraceDet states none. Ours: src/data.py, context withheld,
     "Answer as briefly as possible."; CommonsenseQA the 'brief' variant.
  5. Hardware. TraceDet: A40. Ours: A100, bf16 weights, fp32 softmax.

THE LOCKS - no AUROC is computed unless all pass
================================================
  TRANSCRIPTION  the six published Table 2 values average to the published
                 'Ave' (62.8 LLaDA, 65.3 Dream) - catches a mistyped constant
  LOCK 1         step19c_features.csv is the table step 19a certified: rows
                 and wrong answers per arm and dataset, unique keys, correct
                 <=> mode == 'correct', every score finite
  LOCK 2         every LLaDA trajectory: present, readable, decoder
                 (64, 64, 32), shape (64, 64), LLaDA's fixed schedule (exactly
                 64 - t positions masked entering round t), and `e_all_rounds`
                 recomputed from the raw array equal to the stored column
                 (<= 1e-6 nats) - the score being evaluated is the one the
                 feature module wrote, for the row it claims to describe

OUTPUTS
=======
  outputs/tables/step20_ave_entropy.json         definition, anchor, band,
                                                 every AUROC, verdict
  outputs/tables/step20_ave_entropy_scores.csv   LLaDA per-question P and M
  outputs/step20_ave_entropy_lock.txt            this report

Regression tests (no data needed):  python scripts/step20_ave_entropy_lock.py --test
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
    from src import config
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import src/config.py ({exc}).")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Inputs and outputs
# ---------------------------------------------------------------------------
FEATURES_CSV = config.TAB_DIR / "step19c_features.csv"
OUT_JSON = config.TAB_DIR / "step20_ave_entropy.json"
OUT_SCORES = config.TAB_DIR / "step20_ave_entropy_scores.csv"
REPORT_PATH = config.OUT_DIR / "step20_ave_entropy_lock.txt"

LLADA_ROOT = config.TRAJ_DIR / "phasec" / config.RUN_TAG
LLADA_SUBDIR = {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                "commonsenseqa": "commonsenseqa_brief"}
LLADA_DECODER = (64, 64, 32)          # (gen_length, steps, block_length)
WORKERS = 32

ARMS = ("llada", "dream")
DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")

# ---------------------------------------------------------------------------
#  The published numbers. TraceDet Table 2, "AUROC(%) comparison between
#  TraceDet and our proposed baselines (Ave Entropy, TraceDet w/o Masking)".
#  Per dataset: (L = 128, L = 64), in the table's own column order. Column
#  order confirmed independently: DynHD (arXiv 2603.16459) reprints TraceDet's
#  Table 1 rows under headers "TriviaQA (128, 64) | HotpotQA (128, 64) |
#  CSQA (128, 64)", and Table 2 shares Table 1's columns.
# ---------------------------------------------------------------------------
TRACEDET_AVE_ENTROPY = {
    "llada": {"triviaqa": (61.3, 68.3), "hotpotqa": (56.2, 58.1),
              "commonsenseqa": (63.8, 68.8), "ave": 62.8},
    "dream": {"triviaqa": (59.1, 69.9), "hotpotqa": (50.8, 57.8),
              "commonsenseqa": (77.1, 76.9), "ave": 65.3},
}
L64 = 1                               # index of the L = 64 column
TRACEDET_TEST_N = 200                 # test questions per dataset
SUPERSEDED_BAND = (62.0, 65.0)        # the plan's band, on the 6-column mean

# What step 19a certified (its printed output, 2026-09-25): rows, wrong.
EXPECTED = {
    "llada": {"triviaqa": (3750, 2315), "hotpotqa": (7370, 5907),
              "commonsenseqa": (1197, 198)},
    "dream": {"triviaqa": (3742, 2089), "hotpotqa": (7323, 6026),
              "commonsenseqa": (1197, 246)},
}
# The band the gate must reproduce - written in the project doc BEFORE the run.
PREREGISTERED_BAND = (59.45, 70.68)

Z95 = 1.959963984540054
N_BOOT = 1000
P_TOL = 1e-6                          # nats; float32 spacing near 1 nat ~1.2e-7
FORMAT_FAILURES = ("echo", "degenerate")
REQUIRED_COLUMNS = ("arm", "dataset", "qid", "correct", "mode", "n_content",
                    "e_all_rounds", "e_content_all_rounds")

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
    """P(a random positive outscores a random negative), ties counting 1/2.

    The exact Mann-Whitney statistic, O((m + n) log n): for every positive,
    `searchsorted` counts the negatives strictly below it and those equal to
    it. Returns NaN if either class is empty.
    """
    pos = np.asarray(pos, dtype=float)
    neg = np.sort(np.asarray(neg, dtype=float))
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    below = np.searchsorted(neg, pos, side="left")
    below_or_equal = np.searchsorted(neg, pos, side="right")
    wins = below.sum() + 0.5 * (below_or_equal - below).sum()
    return float(wins / (pos.size * neg.size))


def hanley_mcneil_se(a: float, n_pos: float, n_neg: float) -> float:
    """Standard error of an AUROC `a` (a fraction) from n_pos positives and
    n_neg negatives. Hanley & McNeil (1982), Radiology 143:29-36, eq. 2:
    Q1 = a/(2-a) goes with the positives, Q2 = 2a^2/(1+a) with the negatives.
    Depends on counts and `a` only - never on a score."""
    q1 = a / (2.0 - a)
    q2 = 2.0 * a * a / (1.0 + a)
    var = (a * (1.0 - a) + (n_pos - 1.0) * (q1 - a * a)
           + (n_neg - 1.0) * (q2 - a * a)) / (n_pos * n_neg)
    return math.sqrt(var)


def declare_gate(counts: dict) -> dict:
    """The acceptance band for the three-dataset mean, in AUROC points.

    `counts` is {dataset: (rows, wrong)} for LLaDA. TraceDet's per-dataset SE
    assumes a 200-question test set with OUR wrong rate (theirs is not
    reported); ours uses our full counts. Both are evaluated at TraceDet's
    L = 64 values, so the band is fixed by published numbers and counts alone.
    """
    per = {}
    for ds in DATASETS:
        rows, wrong = counts[ds]
        p_wrong = wrong / rows
        a = TRACEDET_AVE_ENTROPY["llada"][ds][L64] / 100.0
        se_td = hanley_mcneil_se(a, TRACEDET_TEST_N * p_wrong,
                                 TRACEDET_TEST_N * (1.0 - p_wrong))
        se_us = hanley_mcneil_se(a, wrong, rows - wrong)
        per[ds] = dict(anchor=100 * a, p_wrong=p_wrong,
                       se_tracedet=100 * se_td, se_ours=100 * se_us,
                       half_width=100 * Z95 * math.hypot(se_td, se_us))
    k = len(DATASETS)
    anchor = sum(per[ds]["anchor"] for ds in DATASETS) / k
    se_td = math.sqrt(sum(per[ds]["se_tracedet"] ** 2 for ds in DATASETS)) / k
    se_us = math.sqrt(sum(per[ds]["se_ours"] ** 2 for ds in DATASETS)) / k
    half = Z95 * math.hypot(se_td, se_us)
    return dict(anchor=anchor, se_tracedet=se_td, se_ours=se_us,
                half_width=half, lo=anchor - half, hi=anchor + half,
                per_dataset=per)


def bootstrap_mean(groups: list, seed: int, n_boot: int = N_BOOT):
    """Percentile bootstrap of per-dataset AUROCs and their unweighted mean.

    Positives and negatives are resampled separately inside each dataset, so
    class sizes stay fixed - the same conditioning as the Hanley-McNeil
    variance the gate uses. Returns an (n_boot, k) array, AUROC in points.
    """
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
    """Average ranks (ties share their mean rank). Same as step 19c."""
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
#  Ave Entropy from the raw arrays
# ===========================================================================

def schedule_is_fixed(mask_state) -> bool:
    """LLaDA at gen 64 / steps 64 / block 32 reveals exactly one position per
    round (step 19b: 0.00% violations), so exactly G - t positions are masked
    entering round t. Anything else is a different decoder or a damaged file.
    """
    ms = np.asarray(mask_state)
    steps, gen = ms.shape
    return (steps == gen and bool(np.isin(ms, (0, 1)).all())
            and np.array_equal(ms.sum(axis=1), np.arange(gen, 0, -1)))


def ave_entropy_variants(entropy, mask_state) -> dict:
    """The primary score and variant M for one trajectory.

    P: `float(np.mean(entropy))` - the SAME expression, on the same float32
       array, as `e_all_rounds` in src/features.py, so LOCK 2 can demand
       equality with the stored column rather than closeness.
    M: per round, the mean over positions still masked entering it; then the
       mean over rounds. Accumulated in float64. Every round has at least one
       masked position on LLaDA (the schedule check guarantees it).
    """
    ent = np.asarray(entropy)
    masked = np.asarray(mask_state).astype(bool)
    per_round = ((ent.astype(np.float64) * masked).sum(axis=1)
                 / masked.sum(axis=1))
    return {"p_all": float(np.mean(ent)), "m_masked": float(per_round.mean())}


def read_llada(row: dict):
    """Load, check and score one LLaDA trajectory. Never raises: a failure is
    returned as a status and counted, so one bad file cannot hide in a crash.
    Reads only `entropy`, `mask_state` and `meta` from the .npz."""
    path = LLADA_ROOT / LLADA_SUBDIR[row["dataset"]] / f"{row['qid']}.npz"
    if not path.exists():
        return row, "missing", None
    try:
        with np.load(path, allow_pickle=False) as z:
            ent = z["entropy"]
            ms = z["mask_state"]
            meta = json.loads(str(z["meta"]))
        decoder = (int(meta["gen_length"]), int(meta["steps"]),
                   int(meta["block_length"]))
    except Exception as exc:                                 # pragma: no cover
        return row, f"unreadable: {type(exc).__name__}", None
    if decoder != LLADA_DECODER:
        return row, f"decoder {decoder}", None
    if ent.shape != (decoder[1], decoder[0]) or ms.shape != ent.shape:
        return row, f"shape {ent.shape}", None
    if not schedule_is_fixed(ms):
        return row, "schedule", None
    return row, "ok", ave_entropy_variants(ent, ms)


# ===========================================================================
#  The table
# ===========================================================================

def load_table() -> list:
    """step19c_features.csv, header validated. Nothing is defaulted."""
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


def check_transcription() -> bool:
    """Each arm's six published values must average to its published 'Ave'
    (to the table's one decimal). A single mistyped value off by more than
    0.3 points moves the mean by more than the 0.05 rounding allowance."""
    ok = True
    for arm in ARMS:
        t = TRACEDET_AVE_ENTROPY[arm]
        six = [v for ds in DATASETS for v in t[ds]]
        mean6 = sum(six) / 6
        good = abs(mean6 - t["ave"]) <= 0.05 + 1e-9
        ok = ok and good
        say(f"    {arm:<6} six columns average {mean6:6.3f}, published "
            f"{t['ave']:.1f}   {'ok' if good else 'MISMATCH'}")
    return ok


def lock_table(table: list):
    """LOCK 1. Returns (ok, parsed rows grouped by arm)."""
    ok = True
    parsed = defaultdict(list)
    keys = Counter()
    bad_correct = bad_mode = bad_float = 0
    for r in table:
        keys[(r["arm"], r["dataset"], r["qid"])] += 1
        c = r["correct"].strip()
        if c not in ("True", "False"):
            bad_correct += 1
            continue
        correct = c == "True"
        if correct != (r["mode"] == "correct"):
            bad_mode += 1
        try:
            p = float(r["e_all_rounds"])
            cc = float(r["e_content_all_rounds"])
            n = float(r["n_content"])
        except ValueError:
            bad_float += 1
            continue
        if not all(math.isfinite(v) for v in (p, cc, n)):
            bad_float += 1
            continue
        parsed[r["arm"]].append(dict(dataset=r["dataset"], qid=r["qid"],
                                     wrong=not correct, mode=r["mode"],
                                     p=p, c=cc, n=n, p_raw=r["e_all_rounds"]))
    dup = sum(1 for v in keys.values() if v > 1)
    say("    arm     dataset           rows  expected    wrong  expected")
    for arm in ARMS:
        for ds in DATASETS:
            rows = [x for x in parsed[arm] if x["dataset"] == ds]
            n_rows, n_wrong = len(rows), sum(x["wrong"] for x in rows)
            want = EXPECTED[arm][ds]
            good = (n_rows, n_wrong) == want
            ok = ok and good
            say(f"    {arm:<7} {ds:<15} {n_rows:6d}  {want[0]:8d}   {n_wrong:6d}  "
                f"{want[1]:8d}   {'ok' if good else 'MISMATCH'}")
    extra = sum(1 for r in table if r["arm"] not in ARMS
                or r["dataset"] not in DATASETS)
    for label, n in (("duplicate keys", dup), ("unparseable 'correct'", bad_correct),
                     ("correct <=> mode violations", bad_mode),
                     ("non-finite scores", bad_float), ("unknown arm/dataset", extra)):
        say(f"    {label:<30} {n:6d}")
        ok = ok and n == 0
    return ok, parsed


# ===========================================================================
#  Main
# ===========================================================================

def groups_for(rows: list, key: str, keep=None) -> list:
    """[(positives, negatives)] per dataset for score `key`."""
    out = []
    for ds in DATASETS:
        sel = [x for x in rows if x["dataset"] == ds and (keep is None or keep(x))]
        out.append((np.array([x[key] for x in sel if x["wrong"]], dtype=float),
                    np.array([x[key] for x in sel if not x["wrong"]], dtype=float)))
    return out


def aurocs(groups: list) -> list:
    return [100 * auroc(pos, neg) for pos, neg in groups]


def main() -> None:
    rule()
    say("  TRIAGE - Step 20: LOCK - TraceDet's Ave Entropy on LLaDA")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}")
    rule()
    say("")
    say("  Definition (TraceDet, arXiv 2510.01274): \"Ave Entropy uses the")
    say("  average of step-wise entropies as a naive confidence measure.\"")
    say("  Fixed here: mean over all 64 rounds of the mean entropy over all 64")
    say("  generated positions - padding, EOS and decoded positions included,")
    say("  since the text excludes nothing. Higher = more likely wrong.")
    say("")
    say("  Anchor: TraceDet Table 2, LLaDA, the three L = 64 columns")
    t = TRACEDET_AVE_ENTROPY["llada"]
    for ds in DATASETS:
        say(f"    {ds:<15} {t[ds][L64]:5.1f}      (L = 128: {t[ds][0]:.1f})")
    anchor64 = sum(t[ds][L64] for ds in DATASETS) / len(DATASETS)
    say(f"    {'mean':<15} {anchor64:5.2f}      (six-column 'Ave' {t['ave']:.1f} mixes"
        f" in L = 128,")
    say("                                which this project never ran)")
    say("")

    # --- transcription --------------------------------------------------------
    rule("-")
    say("  TRANSCRIPTION - published columns reproduce the published 'Ave'")
    rule("-")
    trans_ok = check_transcription()
    say(f"    {'PASS' if trans_ok else 'FAIL'}")
    say("")

    # --- LOCK 1 ---------------------------------------------------------------
    rule("-")
    say("  LOCK 1 - the table is the one step 19a certified")
    rule("-")
    table = load_table()
    lock1, parsed = lock_table(table)
    say(f"    {'PASS' if lock1 else 'FAIL'}")
    say("")
    if not (trans_ok and lock1):
        rule()
        say("  A LOCK FAILED before the gate could be declared. No AUROC computed.")
        rule()
        finish(1)

    # --- the gate, declared from counts alone -----------------------------------
    llada = parsed["llada"]
    counts = {ds: (sum(1 for x in llada if x["dataset"] == ds),
                   sum(1 for x in llada if x["dataset"] == ds and x["wrong"]))
              for ds in DATASETS}
    gate = declare_gate(counts)
    rule("-")
    say("  THE GATE - declared now, from published values and counts; no score")
    say("  has been read")
    rule("-")
    say("    dataset          anchor   SE(TraceDet, n=200)   SE(ours)   +/- 95%")
    for ds in DATASETS:
        g = gate["per_dataset"][ds]
        say(f"    {ds:<15} {g['anchor']:6.1f}   {g['se_tracedet']:12.2f}"
            f"          {g['se_ours']:6.2f}    {g['half_width']:6.2f}")
    say(f"    {'3-dataset mean':<15} {gate['anchor']:6.2f}   "
        f"{gate['se_tracedet']:12.2f}          {gate['se_ours']:6.2f}    "
        f"{gate['half_width']:6.2f}")
    say("")
    say(f"    PASS band for our 3-dataset mean: [{gate['lo']:.2f}, {gate['hi']:.2f}]")
    band_ok = (round(gate["lo"], 2), round(gate["hi"], 2)) == PREREGISTERED_BAND
    say(f"    pre-registered in the project doc:  [{PREREGISTERED_BAND[0]:.2f}, "
        f"{PREREGISTERED_BAND[1]:.2f}]   {'identical' if band_ok else 'DIFFERENT'}")
    say("")
    if not band_ok:
        rule()
        say("  The band computed from the table differs from the pre-registered")
        say("  one. The table is not the one the gate was declared on. Stopping.")
        rule()
        finish(1)

    # --- LOCK 2 -----------------------------------------------------------------
    rule("-")
    say("  LOCK 2 - every LLaDA trajectory: present, decoder (64, 64, 32), fixed")
    say("           schedule, and e_all_rounds recomputed == the stored column")
    rule("-")
    say(f"    reading {len(llada)} files, {WORKERS} at a time...")
    results = []
    by_qid = {(x["dataset"], x["qid"]): x for x in llada}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        jobs = [dict(dataset=x["dataset"], qid=x["qid"]) for x in llada]
        for i, res in enumerate(pool.map(read_llada, jobs), 1):
            results.append(res)
            if i % 3000 == 0:
                say(f"    {i:6d} / {len(llada)}")
    status = Counter(s for _r, s, _m in results)
    lock2 = status.get("ok", 0) == len(llada)
    say(f"    {status.get('ok', 0):6d} / {len(llada)} ok")
    for s, c in sorted(status.items()):
        if s != "ok":
            say(f"    {c:6d}  {s}")
    exact = close = 0
    worst = 0.0
    for r, s, m in results:
        if s != "ok":
            continue
        x = by_qid[(r["dataset"], r["qid"])]
        x["m"] = m["m_masked"]
        diff = abs(m["p_all"] - x["p"])
        worst = max(worst, diff)
        exact += m["p_all"] == x["p"]
        close += diff <= P_TOL
    n_ok = status.get("ok", 0)
    say(f"    e_all_rounds recomputed: {exact} bit-exact, {close} within "
        f"{P_TOL:g} nats, of {n_ok}; largest difference {worst:.2e}")
    lock2 = lock2 and close == n_ok
    say(f"    {'PASS' if lock2 else 'FAIL'}")
    say("")
    if not lock2:
        rule()
        say("  LOCK 2 FAILED. The score column does not describe the files it")
        say("  claims to, or the files are not the ones generated. No AUROC.")
        rule()
        finish(1)

    # --- PRIMARY ----------------------------------------------------------------
    rule("-")
    say("  PRIMARY - Ave Entropy (P) on LLaDA, L = 64; positives = wrong answers")
    rule("-")
    g_p = groups_for(llada, "p")
    a_p = aurocs(g_p)
    mean_p = float(np.mean(a_p))
    boot = bootstrap_mean(g_p, config.SEED)
    say("    dataset          wrong  correct   AUROC   95% CI           TraceDet"
        "   diff")
    for j, ds in enumerate(DATASETS):
        lo, hi = ci(boot[:, j])
        td = t[ds][L64]
        say(f"    {ds:<15} {len(g_p[j][0]):6d}   {len(g_p[j][1]):6d}   {a_p[j]:5.1f}"
            f"   [{lo:5.1f}, {hi:5.1f}]      {td:5.1f}   {a_p[j] - td:+5.1f}")
    lo, hi = ci(boot.mean(axis=1))
    say(f"    {'MEAN (unweighted)':<31} {mean_p:5.1f}   [{lo:5.1f}, {hi:5.1f}]"
        f"      {gate['anchor']:5.1f}   {mean_p - gate['anchor']:+5.1f}")
    say("")
    say("    per dataset against its own +/- 95% (descriptive, not the gate):")
    for j, ds in enumerate(DATASETS):
        g = gate["per_dataset"][ds]
        inside = abs(a_p[j] - g["anchor"]) <= g["half_width"]
        say(f"      {ds:<15} {a_p[j]:5.1f} vs {g['anchor']:.1f} +/- "
            f"{g['half_width']:.1f}   {'inside' if inside else 'OUTSIDE'}")
    say("")
    passed = gate["lo"] <= mean_p <= gate["hi"]
    rule("-")
    say(f"  GATE   {mean_p:.2f} in [{gate['lo']:.2f}, {gate['hi']:.2f}]  ->  "
        f"{'PASS' if passed else 'FAIL'}")
    rule("-")
    old = SUPERSEDED_BAND[0] <= mean_p <= SUPERSEDED_BAND[1]
    say(f"    (for the record, the superseded plan band {SUPERSEDED_BAND[0]:.0f}-"
        f"{SUPERSEDED_BAND[1]:.0f}, built on the")
    say(f"     six-column mean: {'inside' if old else 'outside'}. Not a gate - "
        f"see the docstring.)")
    say("")

    # --- SENSITIVITY --------------------------------------------------------------
    rule("-")
    say("  SENSITIVITY - declared before the run; none can change the verdict")
    rule("-")
    def fmt_out(x):
        """Keep every correct answer and every wrong one that is not a
        format failure."""
        return not (x["wrong"] and x["mode"] in FORMAT_FAILURES)

    variants = [
        ("P", "all positions, all rounds (primary)", "p", None),
        ("M", "masked positions only", "m", None),
        ("C", "content positions only", "c", None),
        ("E", "P, echo + degenerate wrong removed", "p", fmt_out),
        ("L", "answer length alone (CONTROL)", "n", None),
    ]
    say("    variant                                    trivia  hotpot    csqa"
        "    MEAN")
    sens = {}
    for code, label, key, keep in variants:
        a = aurocs(groups_for(llada, key, keep))
        sens[code] = dict(label=label, per_dataset=dict(zip(DATASETS, a)),
                          mean=float(np.mean(a)))
        say(f"    {code}  {label:<38} " + "  ".join(f"{v:6.1f}" for v in a)
            + f"  {np.mean(a):6.1f}")
    n_e = [len(p) for p, _n in groups_for(llada, "p", fmt_out)]
    say("")
    say("    E keeps " + ", ".join(f"{ds} {n}" for ds, n in zip(DATASETS, n_e))
        + " wrong answers.")
    rho = spearman([x["p"] for x in llada], [x["n"] for x in llada])
    say(f"    Spearman(P, answer length), all LLaDA rows: {rho:+.3f}")
    say("")

    # --- DREAM -----------------------------------------------------------------------
    rule("-")
    say("  DREAM - descriptive only: TraceDet does not state Dream's decoder, and")
    say("  ours (alg='origin') reveals by coin. Not a gate.")
    rule("-")
    dream = parsed["dream"]
    g_d = groups_for(dream, "p")
    a_d = aurocs(g_d)
    td_d = TRACEDET_AVE_ENTROPY["dream"]
    say("    dataset          wrong  correct   AUROC   TraceDet L=64   diff")
    for j, ds in enumerate(DATASETS):
        say(f"    {ds:<15} {len(g_d[j][0]):6d}   {len(g_d[j][1]):6d}   {a_d[j]:5.1f}"
            f"        {td_d[ds][L64]:5.1f}      {a_d[j] - td_d[ds][L64]:+5.1f}")
    anchor_d = sum(td_d[ds][L64] for ds in DATASETS) / len(DATASETS)
    say(f"    {'MEAN (unweighted)':<31} {np.mean(a_d):5.1f}        {anchor_d:5.1f}"
        f"      {np.mean(a_d) - anchor_d:+5.1f}")
    say("")

    # --- write -----------------------------------------------------------------------
    OUT_SCORES.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_SCORES, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "dataset", "qid", "correct", "ave_entropy_all",
                    "ave_entropy_masked"])
        for x in llada:
            w.writerow(["llada", x["dataset"], x["qid"], not x["wrong"],
                        x["p_raw"], repr(x["m"])])
    OUT_JSON.write_text(json.dumps(dict(
        created=datetime.now().isoformat(timespec="seconds"),
        source="TraceDet, arXiv 2510.01274 v1, Table 2",
        definition=("mean over all T rounds of the mean Shannon entropy (nats) "
                    "over all L generated positions; padding, EOS and decoded "
                    "positions included; higher = more likely wrong"),
        anchor_l64=dict(per_dataset={ds: t[ds][L64] for ds in DATASETS},
                        mean=gate["anchor"]),
        gate=dict(lo=gate["lo"], hi=gate["hi"], half_width=gate["half_width"],
                  se_tracedet=gate["se_tracedet"], se_ours=gate["se_ours"],
                  per_dataset=gate["per_dataset"]),
        primary=dict(per_dataset=dict(zip(DATASETS, a_p)), mean=mean_p,
                     ci95_mean=list(ci(boot.mean(axis=1))),
                     ci95_per_dataset={ds: list(ci(boot[:, j]))
                                       for j, ds in enumerate(DATASETS)}),
        verdict="PASS" if passed else "FAIL",
        superseded_band_62_65="inside" if old else "outside",
        sensitivity=sens, spearman_p_length=rho,
        dream_descriptive=dict(per_dataset=dict(zip(DATASETS, a_d)),
                               mean=float(np.mean(a_d)), tracedet_l64=anchor_d),
        n_boot=N_BOOT, seed=config.SEED), indent=2), encoding="utf-8")
    say(f"  written: {OUT_JSON.name}, {OUT_SCORES.name}")
    say("")

    rule()
    if passed:
        say("  STEP 20 PASSED. Ave Entropy, defined from TraceDet's text before it")
        say("  was computed, is indistinguishable from their published value at")
        say("  the precision they measured it. The pipeline - trajectories,")
        say("  labels, scoring - is anchored to an external number.")
        say("")
        say("  Next: step 21 - TRE, TraceDet and DynHD on the same rows.")
    else:
        say("  STEP 20 FAILED. Step 21 is BLOCKED.")
        say("  Do not replace the primary definition with a sensitivity variant.")
        say("  Diagnose with the declared rows above, then record the cause.")
    rule()
    finish(0 if passed else 1)


# ===========================================================================
#  Regression tests:  python scripts/step20_ave_entropy_lock.py --test
# ===========================================================================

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

    # AUROC against the O(m n) definition, with heavy ties.
    rng = np.random.default_rng(0)
    for trial in range(5):
        pos = rng.integers(0, 6, 40).astype(float)
        neg = rng.integers(0, 6, 55).astype(float)
        brute = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
        check(f"auroc == brute force with ties (trial {trial})",
              auroc(pos, neg), float(brute), tol=1e-12)
    check("perfect separation", auroc([3, 4], [1, 2]), 1.0)
    check("reversed separation", auroc([1, 2], [3, 4]), 0.0)
    check("all tied is 0.5", auroc([1, 1], [1, 1, 1]), 0.5)
    check("empty class is NaN", auroc([], [1.0]), float("nan"))

    # Hanley-McNeil, by hand: a = 0.9, 100 / 100.
    q1, q2 = 0.9 / 1.1, 2 * 0.81 / 1.9
    want = math.sqrt((0.09 + 99 * (q1 - 0.81) + 99 * (q2 - 0.81)) / 1e4)
    check("hanley_mcneil_se by hand", hanley_mcneil_se(0.9, 100, 100), want, 1e-15)

    # The gate reproduces the pre-registered band from step 19a's counts.
    g = declare_gate(EXPECTED["llada"])
    check("anchor is the mean of the L = 64 columns", round(g["anchor"], 4), 65.0667)
    check("pre-registered band", (round(g["lo"], 2), round(g["hi"], 2)),
          PREREGISTERED_BAND)

    # Transcription of both arms.
    for arm in ARMS:
        tt = TRACEDET_AVE_ENTROPY[arm]
        six = [v for ds in DATASETS for v in tt[ds]]
        check(f"{arm}: six columns round to the published Ave",
              abs(sum(six) / 6 - tt["ave"]) <= 0.05 + 1e-9, True)

    # Fixed schedule: G - t masked entering round t.
    G = 4
    ms = np.array([[1, 1, 1, 1], [1, 0, 1, 1], [1, 0, 1, 0], [0, 0, 1, 0]],
                  dtype=np.uint8)
    check("fixed schedule accepted", schedule_is_fixed(ms), True)
    ms_bad = ms.copy()
    ms_bad[3] = [0, 0, 0, 0]
    check("a round with nothing masked is rejected", schedule_is_fixed(ms_bad), False)
    check("non-square rejected", schedule_is_fixed(np.ones((3, 4), np.uint8)), False)

    # Variants by hand. Round 0: all four masked; round 3: only position 2.
    ent = np.array([[1.0, 2.0, 3.0, 4.0],
                    [0.5, 0.1, 2.0, 1.0],
                    [0.5, 0.1, 1.0, 0.2],
                    [0.2, 0.1, 0.4, 0.2]], dtype=np.float32)
    v = ave_entropy_variants(ent, ms)
    check("P is np.mean of the float32 matrix", v["p_all"], float(np.mean(ent)))
    m_by_hand = float(np.mean([(1 + 2 + 3 + 4) / 4,   # round 0: all masked
                         (0.5 + 2.0 + 1.0) / 3,        # round 1: 0, 2, 3
                         (0.5 + 1.0) / 2,              # round 2: 0, 2
                         0.4]))                         # round 3: 2
    check("M is the mean of per-round masked means", v["m_masked"], m_by_hand, 1e-6)
    check("P differs from M when decoded positions carry entropy",
          abs(v["p_all"] - v["m_masked"]) > 1e-3, True)

    # Spearman sanity.
    check("spearman monotone = 1", spearman([1, 2, 3, 4], [10, 20, 30, 45]), 1.0)

    # Bootstrap: deterministic under the seed, and centred on the point value.
    grp = [(rng.normal(1, 1, 300), rng.normal(0, 1, 300))]
    b1, b2 = bootstrap_mean(grp, 7, 200), bootstrap_mean(grp, 7, 200)
    check("bootstrap reproducible under a seed", bool(np.array_equal(b1, b2)), True)
    point = 100 * auroc(*grp[0])
    lo, hi = ci(b1[:, 0])
    check("bootstrap interval contains the point estimate", lo < point < hi, True)

    print("\n  " + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        _test()
    main()
