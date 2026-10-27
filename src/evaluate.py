"""
Evaluation statistics for TRIAGE - the single copy.
===================================================

Every AUROC, interval and contrast reported from step 22 onward is computed by
this module and by nothing else.

    from src import evaluate as ev
    a = ev.auroc(scores_of_wrong_answers, scores_of_correct_answers)

Why one copy
------------
Steps 20, 21a, 21b and 21d each carried a private `auroc` and bootstrap. Step 23
- the per-failure-mode table, the thesis result - computes dozens of AUROCs and
contrasts, and a private copy that drifts would change a headline number
without crashing anything. So the statistics live here once, and step 22 LOCKs
this module against the stored results of steps 20 and 21a, bit for bit,
before anything new is computed with it.

Conventions - every function follows them
-----------------------------------------
positive class
    A WRONG answer (a hallucination). Scores are oriented so that HIGHER means
    MORE LIKELY WRONG. A detector whose natural direction is the reverse is
    negated once, by the caller, where the detector is registered - never
    inside a metric.
AUROC
    P(score of a random positive > score of a random negative), ties counting
    1/2 - the Mann-Whitney U statistic divided by n_pos * n_neg. Functions
    return a fraction; reports print points (x 100).
bootstrap
    Stratified by class: positives and negatives are resampled separately,
    with replacement, so every replicate keeps the observed class sizes. That
    is the conditioning of the Hanley-McNeil variance, and it keeps a rare
    class (e.g. interleaving, 3-4% of wrong answers) from vanishing in a
    replicate. 1,000 replicates; percentile intervals (2.5, 97.5); the seed
    is config.SEED unless a caller says otherwise.
pairing
    Two detectors, or two failure modes, compared on the same answers share
    every resample. The interval of their difference then reflects only what
    differs between them, not the luck of the draw they have in common.

Contents
--------
    auroc, auroc_from_labels  the statistic; searchsorted, O(n log n)
    auroc_stratified          pair-weighted mean over strata (datasets):
                              positives and negatives are only ever compared
                              within the same dataset
    average_precision         AUPRC, step-wise (scikit-learn's definition)
    aurac                     area under the rejection-accuracy curve
    hanley_mcneil_se          analytic standard error; a cross-check
    bootstrap_aurocs          steps 20 / 21a's bootstrap, call for call
    bootstrap_statistic       generic stratified bootstrap over index draws;
                              paired detector differences, mode contrasts
    percentile_ci             the interval
    rankdata, spearman        average ranks; Spearman's rho

Nothing here substitutes a default for a missing value: a NaN score is refused,
because searchsorted would silently rank it above every real score.
"""

import math
from typing import Callable, Dict, Mapping, Sequence, Tuple

import numpy as np

N_BOOT = 1000
CI_LEVELS = (2.5, 97.5)


# ---------------------------------------------------------------------------
#  Guards
# ---------------------------------------------------------------------------

def _as_scores(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    if a.size and not np.all(np.isfinite(a)):
        bad = int(np.count_nonzero(~np.isfinite(a)))
        raise ValueError(f"{name}: {bad} non-finite score(s); refusing to rank "
                         f"them - fix or exclude the rows explicitly")
    return a


# ---------------------------------------------------------------------------
#  The statistics
# ---------------------------------------------------------------------------

def auroc(pos, neg) -> float:
    """P(a random positive outscores a random negative), ties counting 1/2.

    `pos` are the scores of wrong answers, `neg` of correct ones. Returns a
    fraction, or NaN when either class is empty.

    The arithmetic is deliberately identical to steps 20 and 21a - integer
    counts summed first, one division at the end - so their stored results
    reproduce bit for bit.
    """
    pos = _as_scores(pos, "pos")
    neg = np.sort(_as_scores(neg, "neg"))
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    below = np.searchsorted(neg, pos, side="left")
    below_or_equal = np.searchsorted(neg, pos, side="right")
    return float((below.sum() + 0.5 * (below_or_equal - below).sum())
                 / (pos.size * neg.size))


def auroc_from_labels(scores, is_positive) -> float:
    """AUROC from one score vector and a boolean positive-class mask."""
    s = _as_scores(scores, "scores")
    y = np.asarray(is_positive, dtype=bool).ravel()
    if s.size != y.size:
        raise ValueError(f"{s.size} scores but {y.size} labels")
    return auroc(s[y], s[~y])


def auroc_stratified(groups: Sequence[Tuple[np.ndarray, np.ndarray]]) -> float:
    """Pair-weighted mean AUROC over strata.

    `groups` is [(pos, neg), ...], one pair per stratum (dataset). Only
    positive-negative pairs from the SAME stratum are compared, so a shift in
    score level between datasets cannot masquerade as detection. Equals

        sum_s U_s / sum_s (n_pos_s * n_neg_s)

    i.e. the per-stratum AUROCs weighted by their number of pairs. A stratum
    with no positives or no negatives contributes no pairs.
    """
    num = den = 0.0
    for pos, neg in groups:
        n_pairs = len(pos) * len(neg)
        if n_pairs == 0:
            continue
        num += auroc(pos, neg) * n_pairs
        den += n_pairs
    return num / den if den else float("nan")


def average_precision(pos, neg) -> float:
    """Area under the precision-recall curve, positives = wrong answers.

    Step-wise, as scikit-learn's `average_precision_score`: one threshold per
    distinct score (tied scores enter together),

        AP = sum_k (R_k - R_{k-1}) * P_k.

    Its chance level is the positive rate, NOT 0.5 - report it beside AP.
    """
    pos = _as_scores(pos, "pos")
    neg = _as_scores(neg, "neg")
    if pos.size == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(pos.size), np.zeros(neg.size)])
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], y[order]
    last_of_run = np.concatenate([np.flatnonzero(np.diff(s)), [s.size - 1]])
    tp = np.cumsum(y)[last_of_run]
    seen = last_of_run + 1.0
    precision = tp / seen
    recall = tp / pos.size
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def aurac(pos, neg) -> float:
    """Area under the rejection-accuracy curve.

    Answers are rejected most-suspicious first (highest score first). After
    rejecting k of n answers, the accuracy of the n - k kept answers is the
    fraction of them that are correct. AURAC is the mean of that accuracy
    over k = 0, 1, ..., n - 1 - the area under the curve of kept-answer
    accuracy against the fraction rejected (a left Riemann sum on steps of
    1/n). A detector that rejects wrong answers first scores above the base
    accuracy; a random one scores about the base accuracy.

    Tied scores have no order, so within a run of ties rejection removes the
    run's correct answers in proportion: after taking j of a run of g answers
    holding c correct, j * c / g correct answers are gone - the expected count
    under a random order of the tied answers. Because the number kept, n - k,
    does not depend on that order, this gives the expected AURAC over all tie
    orders exactly, not approximately.
    """
    pos = _as_scores(pos, "pos")
    neg = _as_scores(neg, "neg")
    n = pos.size + neg.size
    if n == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    correct = np.concatenate([np.zeros(pos.size), np.ones(neg.size)])
    order = np.argsort(-scores, kind="mergesort")
    s, c = scores[order], correct[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(s)) + 1])
    sizes = np.diff(np.concatenate([starts, [n]]))
    run_correct = np.add.reduceat(c, starts)
    before = np.concatenate([[0.0], np.cumsum(run_correct)[:-1]])
    k = np.arange(n)                                   # answers rejected
    run = np.searchsorted(starts, k, side="right") - 1
    removed = before[run] + (k - starts[run]) * run_correct[run] / sizes[run]
    kept_accuracy = (neg.size - removed) / (n - k)
    return float(kept_accuracy.mean())


def hanley_mcneil_se(a: float, n_pos: float, n_neg: float) -> float:
    """Hanley & McNeil (1982) standard error of an AUROC `a` (a fraction)."""
    q1 = a / (2.0 - a)
    q2 = 2.0 * a * a / (1.0 + a)
    var = (a * (1.0 - a) + (n_pos - 1.0) * (q1 - a * a)
           + (n_neg - 1.0) * (q2 - a * a)) / (n_pos * n_neg)
    return math.sqrt(var)


# ---------------------------------------------------------------------------
#  Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_aurocs(groups: Sequence[Tuple[np.ndarray, np.ndarray]], seed: int,
                     n_boot: int = N_BOOT) -> np.ndarray:
    """(n_boot, k) AUROCs IN POINTS, one column per (pos, neg) group.

    Steps 20 and 21a's bootstrap, call for call: one generator; for each
    replicate and each group in order, positives drawn first, then negatives,
    both with `Generator.choice`. Keep it that way - step 22 reproduces their
    stored intervals with it. Returns points (x 100), as they did.
    """
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(groups)))
    for b in range(n_boot):
        for j, (pos, neg) in enumerate(groups):
            out[b, j] = 100 * auroc(rng.choice(pos, pos.size),
                                    rng.choice(neg, neg.size))
    return out


def bootstrap_statistic(strata: Mapping[str, int],
                        statistic: Callable[[Dict[str, np.ndarray]], Sequence[float]],
                        seed: int, n_boot: int = N_BOOT):
    """Stratified bootstrap of any statistic built from index draws.

    `strata` maps a stratum name (e.g. "hotpotqa|locked_in") to its size.
    Each replicate draws, for every stratum in the mapping's order, that many
    indices with replacement, and calls `statistic(idx)` with the dict of
    index arrays. The statistic indexes whatever score vectors it closes
    over, so two detectors - or two failure modes sharing the same correct
    answers - see exactly the same resample: the pairing is structural.

    Returns (point, replicates): `statistic` on the identity draw, shape (m,),
    and an (n_boot, m) array. A stratum of size 0 draws nothing.
    """
    sizes = {k: int(v) for k, v in strata.items()}
    point = np.asarray(statistic({k: np.arange(n) for k, n in sizes.items()}),
                       dtype=float).ravel()
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, point.size))
    for b in range(n_boot):
        idx = {k: (rng.integers(0, n, n) if n else np.empty(0, dtype=np.int64))
               for k, n in sizes.items()}
        out[b] = np.asarray(statistic(idx), dtype=float).ravel()
    return point, out


def percentile_ci(x, levels: Tuple[float, float] = CI_LEVELS) -> Tuple[float, float]:
    """The (2.5, 97.5) percentile interval of bootstrap replicates."""
    lo, hi = np.percentile(np.asarray(x, dtype=float), levels)
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
#  Ranks
# ---------------------------------------------------------------------------

def rankdata(x) -> np.ndarray:
    """Average ranks (0-based), ties sharing their mean rank."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=ranks) / counts)[inv]


def spearman(a, b) -> float:
    """Spearman's rank correlation; NaN when either input is constant."""
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])
