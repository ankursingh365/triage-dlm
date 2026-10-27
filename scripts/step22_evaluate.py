#!/usr/bin/env python3
"""
Step 22 - one audited copy of the statistics, then the overall table
====================================================================

    modal run modal_app.py::run_cpu --script step22_evaluate.py

CPU only, free, about two minutes. Reads three tables and two JSON files - no
trajectory file is opened. Changes no label, no feature and no score.

Why this step exists
--------------------
Step 23 - the per-failure-mode table, the thesis result - will compute dozens
of AUROCs and contrasts. Until now every step carried a private `auroc` and a
private bootstrap (20, 21a, 21b, 21d). A private copy that drifts changes a
headline number without crashing anything. `src/evaluate.py` is the single
copy from here on, and this step proves it before anything new is computed
with it:

  * it passes known-answer tests, including the coverage of its intervals;
  * it reproduces, bit for bit, the stored results of steps 20 and 21a.

Then it produces the plan's step-22 deliverable for the detectors that already
have a score on every answer - AUROC with 95% intervals, AUPRC, AURAC - and the
PAIRED intervals step 21a promised for its point comparisons (P -> C -> TRE).

Blindness
---------
Nothing here is computed per failure mode. The per-mode table is step 23, and
it waits for two things: gate 2 repaired (step 18f, which changes which wrong
answers count as interleaving) and the analysis written down before any
per-mode number exists. The only label this step reads is correct / wrong.

THE LOCKS - no result is computed unless all three pass
=======================================================
  LOCK 1  known answers, on synthetic data, inside the run (not only --test):
            AUROC       = brute-force pair count, ties 1/2
            AUPRC       = an independent step-wise loop (and scikit-learn
                          when it is importable)
            AURAC       = brute-force average over every order of the ties
            stratified  = pair-weighted mean of the per-stratum AUROCs
            Hanley-McNeil SE at a hand-computed value
            pairing     = a detector against itself differs by exactly 0 in
                          every replicate
            coverage    = 95% intervals cover the true AUROC, and the true
                          difference between two failure modes sharing one
                          set of correct answers, in 91-99% of 400 simulated
                          datasets each (binormal, true values known)
  LOCK 2  the tables are the ones step 19a certified (same counts as steps 20
          and 21a); TRE's scores join the feature table one-to-one on
          (arm, dataset, qid) and agree on correct / wrong
  LOCK 3  reproduction: src/evaluate.py recomputes step 20's primary result
          (LLaDA, Ave Entropy P - per-dataset AUROC, mean, every interval)
          and step 21a's TRE results (both arms) EXACTLY from the stored
          scores and seed, and step 21a's Ave Entropy P and C points

RESULTS - overall only, per arm x dataset
=========================================
  detectors   P    Ave Entropy, TraceDet's definition (step 20)
              C    Ave Entropy over content positions only (step 20, row C)
              TRE  Temporal-weighted Revealing Entropy (step 21a)
  metrics     AUROC with its 95% interval (steps 20/21a's bootstrap, so TRE's
              interval is the one 21a printed), the pair-weighted AUROC over
              the three datasets, AUPRC beside its chance level (the wrong-
              answer rate), AURAC beside its (the accuracy)
  paired      C - P, TRE - C, TRE - P per dataset and for the unweighted
              mean, with 95% intervals from ONE shared resample per arm

The trained rebuilds (TraceDet, DynHD) have scores only on their 200 / 200 and
1,400 / 300 / 300 test draws; scores on every answer come with step 22c.

OUTPUTS
=======
  outputs/tables/step22_overall.csv    one row per arm x dataset x detector
  outputs/tables/step22_overall.json   every number above, every check
  outputs/step22_evaluate.txt          this report

Regression tests (no data needed):  python scripts/step22_evaluate.py --test
"""

import csv
import itertools
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from src import config
    from src import evaluate as ev
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is src/evaluate.py saved next to src/config.py?")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Inputs and outputs
# ---------------------------------------------------------------------------
FEATURES_CSV = config.TAB_DIR / "step19c_features.csv"
TRE_CSV = config.TAB_DIR / "step21a_tre_scores.csv"
STEP20_JSON = config.TAB_DIR / "step20_ave_entropy.json"
STEP21A_JSON = config.TAB_DIR / "step21a_tre.json"

OUT_CSV = config.TAB_DIR / "step22_overall.csv"
OUT_JSON = config.TAB_DIR / "step22_overall.json"
REPORT_PATH = config.OUT_DIR / "step22_evaluate.txt"

ARMS = ("llada", "dream")
DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")

# What step 19a certified: (rows, wrong). Identical to steps 20 and 21a.
EXPECTED = {
    "llada": {"triviaqa": (3750, 2315), "hotpotqa": (7370, 5907),
              "commonsenseqa": (1197, 198)},
    "dream": {"triviaqa": (3742, 2089), "hotpotqa": (7323, 6026),
              "commonsenseqa": (1197, 246)},
}
FEATURE_COLUMNS = ("arm", "dataset", "qid", "correct", "mode",
                   "e_all_rounds", "e_content_all_rounds")
TRE_COLUMNS = ("arm", "dataset", "qid", "correct", "tre")

# Detector registry: name -> (column, label). Every score is oriented
# higher = more likely wrong already; nothing is negated here.
DETECTORS = {
    "P": ("e_all_rounds", "Ave Entropy, TraceDet's definition"),
    "C": ("e_content_all_rounds", "Ave Entropy, content positions only"),
    "TRE": ("tre", "Temporal-weighted Revealing Entropy"),
}
CONTRASTS = (("C", "P"), ("TRE", "C"), ("TRE", "P"))

N_BOOT = ev.N_BOOT
COVERAGE_SIMS = 400
COVERAGE_BAND = (0.91, 0.99)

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
#  LOCK 1 - known answers
# ===========================================================================

def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _ap_loop(pos, neg) -> float:
    """Average precision by an explicit loop over distinct thresholds - an
    implementation independent of the vectorised one under test."""
    scores = sorted(set(list(pos) + list(neg)), reverse=True)
    ap, recall_prev = 0.0, 0.0
    for t in scores:
        tp = sum(1 for p in pos if p >= t)
        fp = sum(1 for n in neg if n >= t)
        recall = tp / len(pos)
        ap += (recall - recall_prev) * (tp / (tp + fp))
        recall_prev = recall
    return ap


def _aurac_brute(pos, neg) -> float:
    """Mean AURAC over every rejection order consistent with the scores."""
    items = [(s, 0.0) for s in pos] + [(s, 1.0) for s in neg]
    n = len(items)
    total, count = 0.0, 0
    for perm in itertools.permutations(range(n)):
        s = [items[i][0] for i in perm]
        if any(s[i] < s[i + 1] for i in range(n - 1)):
            continue                                # not highest-first
        c = [items[i][1] for i in perm]
        total += sum(sum(c[k:]) / (n - k) for k in range(n)) / n
        count += 1
    return total / count


def lock1(sims: int = COVERAGE_SIMS) -> tuple:
    """Known-answer tests. Returns (ok, details)."""
    rng = np.random.default_rng(12345)
    ok = True
    det = {}

    def check(name: str, good: bool, note: str = "") -> None:
        nonlocal ok
        ok = ok and good
        det[name] = bool(good)
        say(f"    {'ok  ' if good else 'FAIL'}  {name}{('   ' + note) if note else ''}")

    # AUROC against the pair count, on tie-heavy integer scores.
    worst = 0.0
    for _ in range(300):
        pos = rng.integers(0, 6, rng.integers(1, 30)).astype(float)
        neg = rng.integers(0, 6, rng.integers(1, 30)).astype(float)
        brute = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
        worst = max(worst, abs(ev.auroc(pos, neg) - brute))
    check("AUROC = pair count, ties 1/2 (300 cases)", worst < 1e-12,
          f"largest difference {worst:.1e}")

    s = rng.normal(size=500)
    y = rng.random(500) < 0.3
    check("auroc_from_labels = auroc", ev.auroc_from_labels(s, y)
          == ev.auroc(s[y], s[~y]))
    check("AUROC 1 / 0 / 0.5 at perfect / inverted / constant",
          ev.auroc([2, 3], [0, 1]) == 1.0 and ev.auroc([0, 1], [2, 3]) == 0.0
          and ev.auroc([1, 1], [1, 1, 1]) == 0.5)
    try:
        ev.auroc([0.1, float("nan")], [0.2])
        refused = False
    except ValueError:
        refused = True
    check("a NaN score is refused, not ranked", refused)

    # Stratified AUROC = the pair-weighted mean.
    groups = [(rng.normal(0.5, 1, n1), rng.normal(0, 1, n0))
              for n1, n0 in ((40, 90), (200, 30), (15, 15))]
    want = (sum(ev.auroc(p, q) * len(p) * len(q) for p, q in groups)
            / sum(len(p) * len(q) for p, q in groups))
    check("stratified AUROC = pair-weighted mean",
          abs(ev.auroc_stratified(groups) - want) < 1e-12
          and ev.auroc_stratified(groups[:1]) == ev.auroc(*groups[0]))

    # AUPRC against the loop, and scikit-learn when present.
    worst = 0.0
    for _ in range(100):
        pos = rng.integers(0, 5, rng.integers(1, 25)).astype(float)
        neg = rng.integers(0, 5, rng.integers(1, 25)).astype(float)
        worst = max(worst, abs(ev.average_precision(pos, neg) - _ap_loop(pos, neg)))
    check("AUPRC = independent loop (100 tie-heavy cases)", worst < 1e-12,
          f"largest difference {worst:.1e}")
    try:
        from sklearn.metrics import average_precision_score
        worst = 0.0
        for _ in range(100):
            pos = rng.integers(0, 5, rng.integers(1, 25)).astype(float)
            neg = rng.integers(0, 5, rng.integers(1, 25)).astype(float)
            yy = np.r_[np.ones(pos.size), np.zeros(neg.size)]
            worst = max(worst, abs(ev.average_precision(pos, neg)
                                   - average_precision_score(yy, np.r_[pos, neg])))
        check("AUPRC = scikit-learn average_precision_score", worst < 1e-12,
              f"largest difference {worst:.1e}")
    except ImportError:
        say("    --    scikit-learn not importable; loop check stands alone")

    # AURAC against every order of the ties (small cases).
    worst = 0.0
    for _ in range(40):
        pos = rng.integers(0, 3, rng.integers(1, 4)).astype(float)
        neg = rng.integers(0, 3, rng.integers(1, 4)).astype(float)
        worst = max(worst, abs(ev.aurac(pos, neg) - _aurac_brute(pos, neg)))
    check("AURAC = mean over every tie order (40 cases)", worst < 1e-12,
          f"largest difference {worst:.1e}")

    # Hanley-McNeil at a value computed by hand: AUROC 0.5, 100 vs 100.
    check("Hanley-McNeil SE(0.5; 100, 100) = 0.040927",
          abs(ev.hanley_mcneil_se(0.5, 100, 100) - math.sqrt(0.001675)) < 1e-12)

    # Pairing: a detector against itself differs by 0 in every replicate.
    x = rng.normal(size=300)
    pos_i, neg_i = np.arange(120), np.arange(120, 300)

    def self_diff(idx):
        p, q = x[pos_i[idx["pos"]]], x[neg_i[idx["neg"]]]
        return [ev.auroc(p, q) - ev.auroc(p, q)]

    _pt, reps = ev.bootstrap_statistic({"pos": 120, "neg": 180}, self_diff, 7,
                                       n_boot=200)
    check("paired resample: self-difference is 0 in all replicates",
          np.all(reps == 0.0))

    # Coverage 1: one AUROC, steps 20/21a's bootstrap.
    truth = _phi(0.8 / math.sqrt(2.0))
    hits = 0
    for k in range(sims):
        pos, neg = rng.normal(0.8, 1, 150), rng.normal(0, 1, 250)
        lo, hi = ev.percentile_ci(ev.bootstrap_aurocs([(pos, neg)], seed=k)[:, 0])
        hits += lo <= 100 * truth <= hi
    cov1 = hits / sims
    check(f"coverage, one AUROC (true {100 * truth:.1f})",
          COVERAGE_BAND[0] <= cov1 <= COVERAGE_BAND[1],
          f"{cov1:.3f} of {sims} in [{COVERAGE_BAND[0]}, {COVERAGE_BAND[1]}]")

    # Coverage 2: two failure modes against ONE set of correct answers - the
    # step-23 contrast. True difference known in closed form.
    truth2 = _phi(0.2 / math.sqrt(2.0)) - _phi(0.9 / math.sqrt(2.0))
    hits = 0
    for k in range(sims):
        a, b, c = rng.normal(0.2, 1, 150), rng.normal(0.9, 1, 60), rng.normal(0, 1, 250)

        def contrast(idx, a=a, b=b, c=c):
            neg = c[idx["correct"]]
            return [ev.auroc(a[idx["mode_a"]], neg) - ev.auroc(b[idx["mode_b"]], neg)]

        _p, reps = ev.bootstrap_statistic({"mode_a": 150, "mode_b": 60,
                                           "correct": 250}, contrast, seed=k)
        lo, hi = ev.percentile_ci(reps[:, 0])
        hits += lo <= truth2 <= hi
    cov2 = hits / sims
    check(f"coverage, mode contrast sharing correct answers (true {100 * truth2:+.1f})",
          COVERAGE_BAND[0] <= cov2 <= COVERAGE_BAND[1],
          f"{cov2:.3f} of {sims} in [{COVERAGE_BAND[0]}, {COVERAGE_BAND[1]}]")

    # Informational: are index draws the same stream as Generator.choice here?
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    arr = np.arange(1000.0)
    same = all(np.array_equal(r1.choice(arr, arr.size),
                              arr[r2.integers(0, arr.size, arr.size)])
               for _ in range(20))
    say(f"    info  index draws equal Generator.choice draws on this numpy "
        f"({np.__version__}): {'yes' if same else 'no'}")
    det["coverage_single"] = cov1
    det["coverage_contrast"] = cov2
    det["index_equals_choice"] = same
    return ok, det


# ===========================================================================
#  LOCK 2 - the tables
# ===========================================================================

def _read(path: Path, need: tuple) -> list:
    if not path.exists():
        say(f"    {path.name} not found. Has its step been run?")
        finish(1)
    with open(path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in need if c not in (reader.fieldnames or [])]
        if missing:
            say(f"    {path.name} lacks columns {missing}. Refusing to "
                f"substitute defaults.")
            finish(1)
        return list(reader)


def lock2() -> tuple:
    """Parse, count and join. Returns (ok, rows in the feature table's order)."""
    ok = True
    feats = _read(FEATURES_CSV, FEATURE_COLUMNS)
    tre = _read(TRE_CSV, TRE_COLUMNS)
    tre_by_key = {}
    dup_tre = 0
    for r in tre:
        key = (r["arm"], r["dataset"], r["qid"])
        dup_tre += key in tre_by_key
        tre_by_key[key] = r

    rows = []
    keys = Counter()
    bad_correct = bad_mode = bad_float = unjoined = disagree = 0
    for r in feats:
        key = (r["arm"], r["dataset"], r["qid"])
        keys[key] += 1
        c = r["correct"].strip()
        if c not in ("True", "False"):
            bad_correct += 1
            continue
        if (c == "True") != (r["mode"] == "correct"):
            bad_mode += 1
        t = tre_by_key.get(key)
        if t is None:
            unjoined += 1
            continue
        if t["correct"].strip() != c:
            disagree += 1
        try:
            vals = {"e_all_rounds": float(r["e_all_rounds"]),
                    "e_content_all_rounds": float(r["e_content_all_rounds"]),
                    "tre": float(t["tre"])}
        except ValueError:
            bad_float += 1
            continue
        if not all(math.isfinite(v) for v in vals.values()):
            bad_float += 1
            continue
        rows.append(dict(arm=r["arm"], dataset=r["dataset"], qid=r["qid"],
                         wrong=c == "False", **vals))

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
    extra = sum(1 for r in feats if r["arm"] not in ARMS
                or r["dataset"] not in DATASETS)
    dup = sum(1 for v in keys.values() if v > 1)
    orphan_tre = len(set(tre_by_key) - set(keys))
    for label, n in (("duplicate keys (features)", dup),
                     ("duplicate keys (TRE)", dup_tre),
                     ("unparseable 'correct'", bad_correct),
                     ("correct <=> mode violations", bad_mode),
                     ("feature rows without a TRE score", unjoined),
                     ("TRE rows without a feature row", orphan_tre),
                     ("TRE and features disagree on correct", disagree),
                     ("non-finite scores", bad_float),
                     ("unknown arm/dataset", extra)):
        say(f"    {label:<38} {n:6d}")
        ok = ok and n == 0
    return ok, rows


# ===========================================================================
#  LOCK 3 - reproduction of steps 20 and 21a
# ===========================================================================

def groups_for(rows: list, arm: str, column: str) -> list:
    """[(wrong, correct)] per dataset, in the table's row order - the order
    steps 20 and 21a used, which their bootstrap draws depend on."""
    out = []
    for ds in DATASETS:
        sel = [x for x in rows if x["arm"] == arm and x["dataset"] == ds]
        out.append((np.array([x[column] for x in sel if x["wrong"]], dtype=float),
                    np.array([x[column] for x in sel if not x["wrong"]], dtype=float)))
    return out


def _load_json(path: Path) -> dict:
    if not path.exists():
        say(f"    {path.name} not found. Has its step been run?")
        finish(1)
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(groups: list) -> dict:
    """What steps 20 / 21a stored: per-dataset AUROC, mean, every interval."""
    a = [100 * ev.auroc(p, q) for p, q in groups]
    boot = ev.bootstrap_aurocs(groups, config.SEED)
    return dict(per_dataset=dict(zip(DATASETS, a)), mean=float(np.mean(a)),
                ci95_mean=list(ev.percentile_ci(boot.mean(axis=1))),
                ci95_per_dataset={ds: list(ev.percentile_ci(boot[:, j]))
                                  for j, ds in enumerate(DATASETS)}), boot


def _compare(label: str, got, want, tally: dict) -> None:
    """Exact comparison of nested numbers; counts bit-exact matches."""
    if isinstance(want, dict):
        for k in want:
            _compare(f"{label}.{k}", got[k], want[k], tally)
    elif isinstance(want, (list, tuple)):
        for i, (g, w) in enumerate(zip(got, want)):
            _compare(f"{label}[{i}]", g, w, tally)
    else:
        tally["n"] += 1
        diff = abs(float(got) - float(want))
        tally["exact"] += diff == 0.0
        if diff > tally["worst"]:
            tally["worst"], tally["where"] = diff, label


def lock3(rows: list) -> tuple:
    ok = True
    s20 = _load_json(STEP20_JSON)
    s21 = _load_json(STEP21A_JSON)
    if int(s20.get("seed", -1)) != config.SEED or int(s21.get("seed", -1)) != config.SEED:
        say(f"    seed stored in the JSON files differs from config.SEED "
            f"({config.SEED}); the intervals cannot be reproduced")
        return False, {}
    report = {}

    tally = dict(n=0, exact=0, worst=0.0, where="")
    got, _ = _summary(groups_for(rows, "llada", "e_all_rounds"))
    _compare("step20.primary", got, {k: s20["primary"][k] for k in
                                     ("per_dataset", "mean", "ci95_mean",
                                      "ci95_per_dataset")}, tally)
    good = tally["exact"] == tally["n"]
    ok = ok and good
    say(f"    step 20  LLaDA Ave Entropy P: {tally['exact']} of {tally['n']} "
        f"stored numbers reproduced bit for bit   {'ok' if good else 'FAIL'}")
    if not good:
        say(f"             largest difference {tally['worst']:.3e} at {tally['where']}")
    say(f"             mean {got['mean']:.2f}  [{got['ci95_mean'][0]:.1f}, "
        f"{got['ci95_mean'][1]:.1f}]")
    report["step20"] = dict(numbers=tally["n"], exact=tally["exact"],
                            worst=tally["worst"])

    for arm in ARMS:
        tally = dict(n=0, exact=0, worst=0.0, where="")
        got, _ = _summary(groups_for(rows, arm, "tre"))
        want = s21["results"][arm]["tre"]
        _compare(f"step21a.{arm}.tre", got, {k: want[k] for k in
                                            ("per_dataset", "mean", "ci95_mean",
                                             "ci95_per_dataset")}, tally)
        for col, key in (("e_all_rounds", "ave_entropy_p"),
                         ("e_content_all_rounds", "ave_entropy_c")):
            pts = {ds: 100 * ev.auroc(p, q) for ds, (p, q)
                   in zip(DATASETS, groups_for(rows, arm, col))}
            _compare(f"step21a.{arm}.{key}", pts, s21["results"][arm][key], tally)
        good = tally["exact"] == tally["n"]
        ok = ok and good
        say(f"    step 21a {arm:<5} TRE, P, C: {tally['exact']} of {tally['n']} "
            f"stored numbers reproduced bit for bit   {'ok' if good else 'FAIL'}")
        if not good:
            say(f"             largest difference {tally['worst']:.3e} at "
                f"{tally['where']}")
        say(f"             TRE mean {got['mean']:.2f}  [{got['ci95_mean'][0]:.1f}, "
            f"{got['ci95_mean'][1]:.1f}]")
        report[f"step21a_{arm}"] = dict(numbers=tally["n"], exact=tally["exact"],
                                        worst=tally["worst"])
    return ok, report


# ===========================================================================
#  The overall table
# ===========================================================================

def overall(rows: list, arm: str) -> dict:
    """Every metric for every detector on one arm."""
    res = {"per_dataset": {}, "summary": {}, "paired": {}}
    groups = {d: groups_for(rows, arm, col) for d, (col, _l) in DETECTORS.items()}
    for d in DETECTORS:
        summ, boot = _summary(groups[d])
        res["summary"][d] = dict(
            mean=summ["mean"], ci95_mean=summ["ci95_mean"],
            pair_weighted=100 * ev.auroc_stratified(groups[d]))
        for j, ds in enumerate(DATASETS):
            pos, neg = groups[d][j]
            res["per_dataset"].setdefault(ds, {})[d] = dict(
                n_wrong=int(pos.size), n_correct=int(neg.size),
                auroc=summ["per_dataset"][ds],
                ci95=summ["ci95_per_dataset"][ds],
                auprc=100 * ev.average_precision(pos, neg),
                wrong_rate=100 * pos.size / (pos.size + neg.size),
                aurac=100 * ev.aurac(pos, neg),
                accuracy=100 * neg.size / (pos.size + neg.size))

    # Paired differences: one shared resample per arm. Strata are
    # (dataset, class); every detector indexes the same draw.
    strata, arrays = {}, {}
    for j, ds in enumerate(DATASETS):
        for cls, k in (("wrong", 0), ("correct", 1)):
            name = f"{ds}|{cls}"
            strata[name] = groups["P"][j][k].size
            arrays[name] = {d: groups[d][j][k] for d in DETECTORS}

    def stat(idx):
        a = {d: [ev.auroc(arrays[f"{ds}|wrong"][d][idx[f"{ds}|wrong"]],
                          arrays[f"{ds}|correct"][d][idx[f"{ds}|correct"]])
                 for ds in DATASETS] for d in DETECTORS}
        out = []
        for hi_d, lo_d in CONTRASTS:
            diffs = [100 * (x - y) for x, y in zip(a[hi_d], a[lo_d])]
            out.extend(diffs + [float(np.mean(diffs))])
        return out

    point, reps = ev.bootstrap_statistic(strata, stat, config.SEED)
    width = len(DATASETS) + 1
    for i, (hi_d, lo_d) in enumerate(CONTRASTS):
        entry = {}
        for j, name in enumerate(list(DATASETS) + ["mean"]):
            col = i * width + j
            entry[name] = dict(diff=float(point[col]),
                               ci95=list(ev.percentile_ci(reps[:, col])))
        res["paired"][f"{hi_d}-{lo_d}"] = entry
    return res


def print_overall(arm: str, res: dict) -> None:
    say(f"  {arm.upper()}")
    say("    dataset        detector   AUROC   95% CI          AUPRC (chance)"
        "   AURAC (accuracy)")
    for ds in DATASETS:
        for d in DETECTORS:
            m = res["per_dataset"][ds][d]
            say(f"    {ds:<14} {d:<8} {m['auroc']:6.1f}   [{m['ci95'][0]:5.1f}, "
                f"{m['ci95'][1]:5.1f}]    {m['auprc']:5.1f} ({m['wrong_rate']:4.1f})"
                f"      {m['aurac']:5.1f} ({m['accuracy']:4.1f})")
    say("")
    say("    detector   mean of 3   95% CI          pair-weighted")
    for d in DETECTORS:
        s = res["summary"][d]
        say(f"    {d:<8}   {s['mean']:6.1f}     [{s['ci95_mean'][0]:5.1f}, "
            f"{s['ci95_mean'][1]:5.1f}]    {s['pair_weighted']:6.1f}")
    say("")
    say("    paired differences, AUROC points (one shared resample)")
    say("    contrast     trivia                hotpot                csqa"
        "                  MEAN")
    for key, entry in res["paired"].items():
        cells = [f"{entry[n]['diff']:+5.1f} [{entry[n]['ci95'][0]:+5.1f},"
                 f"{entry[n]['ci95'][1]:+5.1f}]" for n in list(DATASETS) + ["mean"]]
        say(f"    {key:<10}   " + "  ".join(cells))
    say("")


def write_outputs(results: dict, checks: dict) -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "dataset", "detector", "n_wrong", "n_correct",
                    "auroc", "ci_lo", "ci_hi", "auprc", "wrong_rate", "aurac",
                    "accuracy"])
        for arm in ARMS:
            for ds in DATASETS:
                for d in DETECTORS:
                    m = results[arm]["per_dataset"][ds][d]
                    w.writerow([arm, ds, d, m["n_wrong"], m["n_correct"],
                                f"{m['auroc']:.4f}", f"{m['ci95'][0]:.4f}",
                                f"{m['ci95'][1]:.4f}", f"{m['auprc']:.4f}",
                                f"{m['wrong_rate']:.4f}", f"{m['aurac']:.4f}",
                                f"{m['accuracy']:.4f}"])
    OUT_JSON.write_text(json.dumps(dict(
        created=datetime.now().isoformat(timespec="seconds"),
        conventions=("positive = wrong answer; higher score = more likely wrong; "
                     "AUROC ties 1/2; class-stratified percentile bootstrap"),
        detectors={d: dict(column=c, label=l) for d, (c, l) in DETECTORS.items()},
        checks=checks, results=results, n_boot=N_BOOT, seed=config.SEED),
        indent=2), encoding="utf-8")
    say(f"  written: {OUT_CSV.name}, {OUT_JSON.name}")


# ===========================================================================
#  Main
# ===========================================================================

def main() -> None:
    rule()
    say("  TRIAGE - Step 22: src/evaluate.py, LOCKed, then the overall table")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}")
    rule()
    say("")
    say("  One audited copy of AUROC, AUPRC, AURAC and the bootstrap. Nothing")
    say("  here is computed per failure mode - that is step 23, after 18f.")
    say("")

    rule("-")
    say("  LOCK 1 - known answers (synthetic; includes interval coverage)")
    rule("-")
    ok1, det1 = lock1()
    say(f"    {'PASS' if ok1 else 'FAIL'}")
    say("")
    if not ok1:
        rule()
        say("  LOCK 1 FAILED. src/evaluate.py does not compute what it claims.")
        say("  No table read.")
        rule()
        finish(1)

    rule("-")
    say("  LOCK 2 - the tables step 19a certified, TRE joined one-to-one")
    rule("-")
    ok2, rows = lock2()
    say(f"    {'PASS' if ok2 else 'FAIL'}")
    say("")
    if not ok2:
        rule()
        say("  LOCK 2 FAILED. The tables are not the certified ones. No AUROC.")
        rule()
        finish(1)

    rule("-")
    say("  LOCK 3 - reproduce steps 20 and 21a from their stored scores and seed")
    rule("-")
    ok3, det3 = lock3(rows)
    say(f"    {'PASS' if ok3 else 'FAIL'}")
    say("")
    if not ok3:
        rule()
        say("  LOCK 3 FAILED. src/evaluate.py does not reproduce the numbers")
        say("  already reported. Do not use it until the difference is found.")
        rule()
        finish(1)

    rule("-")
    say("  OVERALL - every answer; positives = wrong answers; points (x 100)")
    rule("-")
    say("  AUPRC's chance level is the wrong-answer rate, AURAC's the accuracy;")
    say("  both are printed beside them. Intervals: steps 20/21a's bootstrap.")
    say("")
    results = {}
    for arm in ARMS:
        results[arm] = overall(rows, arm)
        print_overall(arm, results[arm])

    checks = dict(lock1=ok1, lock1_detail=det1, lock2=ok2, lock3=ok3,
                  lock3_detail=det3)
    write_outputs(results, checks)
    say("")
    rule()
    say("  STEP 22 COMPLETE. src/evaluate.py is the single copy of the statistics.")
    say("")
    say("  Next: step 18f - repair gate 2 (the gold matcher) before any")
    say("  per-failure-mode number exists.")
    rule()
    finish(0)


# ===========================================================================
#  Regression tests:  python scripts/step22_evaluate.py --test
# ===========================================================================

def _test() -> None:
    say("  step 22 regression tests - LOCK 1 on synthetic data only")
    ok, _det = lock1(sims=150)
    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        _test()
    else:
        main()
