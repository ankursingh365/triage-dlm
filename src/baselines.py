"""
Published hallucination-detection baselines - the single copy of each definition.
================================================================================

    from src import baselines
    score = baselines.tre(traj.entropy, traj.mask_state)

Every baseline the per-failure-mode table compares against is defined here,
once, from its authors' own text. Scripts import these functions; they never
restate them. (Step 19a moved the failure-mode rule into one module for the
same reason: four copies of a rule are four chances to drift apart, and a
drift does not crash - it silently changes numbers.)

    ave_entropy   TraceDet's "Ave Entropy" (Chang et al., ICLR 2026).
                  Definition fixed at step 20; identical to
                  `features.e_all_rounds`.
    tre           TRE (Weng, Qian, Tan, Liu; arXiv 2607.22661). Step 21a.
    (TraceDet and DynHD follow at steps 21b and 21c.)

Conventions every baseline here obeys
-------------------------------------
* Inputs are the logged arrays of `logging_patch.Trajectory`: `entropy`
  (rounds x positions, nats, full-vocabulary Shannon entropy) and
  `mask_state` (1 = the position was still masked ENTERING the round).
* Our round r (0-based) is step t = r + 1 in the papers' notation, t = 1..T.
  The entropy logged in round r is the distribution that round's reveals were
  made from (`logging_patch` records before the reveal).
* Higher score = more likely hallucinated. A baseline's direction is fixed
  by its paper, never chosen after its AUROC is seen.
* Where a paper is silent about padding, EOS or already-decoded positions, it
  is implemented WITHOUT an exclusion - the literal reading. The project's own
  content-only rule is available only as a separately named variant, so a
  reader can always tell which number is the published method.
"""

from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
#  The reveal log
# ---------------------------------------------------------------------------

def reveal_log_problem(mask_state) -> Optional[str]:
    """Why this `mask_state` cannot define reveals, or None if it can.

    A reveal is well defined only if every position starts masked, a position
    once unmasked stays unmasked (neither sampler in this project re-masks a
    committed token), and the values are 0/1. The final round reveals
    whatever is still masked, so "fully revealed at the end" needs no check.
    """
    ms = np.asarray(mask_state)
    if ms.ndim != 2 or ms.shape[0] < 1:
        return f"shape {ms.shape}"
    if not np.isin(ms, (0, 1)).all():
        return "values other than 0/1"
    if not (ms[0] == 1).all():
        return "a position unmasked before round 0"
    if (np.diff(ms.astype(np.int8), axis=0) > 0).any():
        return "a position re-masked after being revealed"
    return None


def revealing(mask_state) -> np.ndarray:
    """(rounds, positions) bool: True where the position is revealed DURING
    that round - masked entering it, and unmasked entering the next. Whatever
    is still masked entering the last round is revealed in it.

    Each position is True in exactly one round when `reveal_log_problem` is
    None. Same convention as `Trajectory.revealed_at`.
    """
    ms = np.asarray(mask_state).astype(bool)
    after = np.vstack([ms[1:], np.zeros((1, ms.shape[1]), dtype=bool)])
    return ms & ~after


# ---------------------------------------------------------------------------
#  Ave Entropy - TraceDet (Chang et al., ICLR 2026, arXiv 2510.01274)
# ---------------------------------------------------------------------------

def ave_entropy(entropy) -> float:
    """"Ave Entropy uses the average of step-wise entropies as a naive
    confidence measure." Mean over all rounds of the mean over ALL generated
    positions = the mean of the whole matrix. Written as the SAME expression
    as `features.e_all_rounds`, on the same float32 array, so the two agree
    bit for bit (step 20, LOCK 2)."""
    return float(np.mean(entropy))


# ---------------------------------------------------------------------------
#  TRE - Weng, Qian, Tan, Liu, arXiv 2607.22661
# ---------------------------------------------------------------------------

def tre(entropy, mask_state, positions=None, weighting: str = "linear") -> float:
    """TRE, "a parameter-free and single-run metric that estimates
    hallucination risk directly from the entropy signals of a single
    generation":

        TRE = sum_{t=1..T} w_t * H~_t,      w_t = t / T
        H~_t = sum_{i in G_t} H_t(i)        ("entropy mass", a SUM)

    G_t is the set of positions revealed at step t; H_t(i) the Shannon
    entropy of position i's distribution at that step. "The weight increases
    linearly with the diffusion step", so late reveals count most. "A larger
    score indicates a higher hallucination risk."

    Fixed readings (none is stated otherwise in the paper):
      * step t = our round r + 1, T = number of rounds;
      * H_t(i) for a revealing position is the entropy logged in the round
        that revealed it - the distribution its token was committed from;
      * every revealing position counts, padding and EOS included - the paper
        excludes nothing;
      * a SUM over positions, not a mean - the paper chose mass on purpose:
        risk depends "on the amount of uncertain content being revealed".

    Variants, for sensitivity only - never "TRE":
      positions  boolean mask over positions to keep (e.g. content only)
      weighting  "uniform" sets every w_t = 1
    """
    ent = np.asarray(entropy, dtype=np.float64)
    rev = revealing(mask_state)
    steps = ent.shape[0]
    if weighting == "linear":
        w = np.arange(1, steps + 1, dtype=np.float64) / steps
    elif weighting == "uniform":
        w = np.ones(steps, dtype=np.float64)
    else:
        raise ValueError(f"weighting must be 'linear' or 'uniform', not {weighting!r}")
    if positions is not None:
        rev = rev & np.asarray(positions, dtype=bool)[None, :]
    return float((w[:, None] * ent * rev).sum())


def tre_by_position(entropy, revealed_at, positions=None) -> float:
    """TRE computed a second, independent way: position by position, from the
    round each was revealed in (`Trajectory.revealed_at`), rather than round
    by round from the reveal mask. Exists only so a LOCK can require the two
    to agree; analysis code calls `tre`."""
    ent = np.asarray(entropy, dtype=np.float64)
    steps, gen = ent.shape
    keep = (np.ones(gen, dtype=bool) if positions is None
            else np.asarray(positions, dtype=bool))
    total = 0.0
    for i in range(gen):
        if keep[i]:
            r = int(revealed_at[i])
            total += (r + 1) / steps * ent[r, i]
    return float(total)