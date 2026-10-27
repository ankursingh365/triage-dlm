"""
Trajectory features - the per-question numbers every TRIAGE detector reads.
===========================================================================

    from src import features
    row = features.compute(traj)          # dict: feature name -> float

One function per trajectory, no model, no tokenizer. Everything here is derived
from the four logged arrays of `logging_patch.Trajectory`.

The rules every feature obeys
-----------------------------
Each is binding, and each is here because a real result was wrong without it.

1. **Content positions only.** A content position is one whose FINAL token is
   neither EOS nor the mask token - the same definition the failure-mode labels
   use. Padding is 82% of masked positions and its entropy is near zero; an
   average over it measures the padding schedule (phase C, finding 1).

2. **No absolute round numbers.** Every window is a position's OWN pre-reveal
   life, or a fixed window that both samplers leave almost untouched (rounds
   0-7). `claude/schedule-relative-measurement.md`.

3. **No reveal timing.** Step 19b measured both samplers directly. LLaDA's
   schedule is fixed - exactly one position per round, always the most
   confident (violation rate 0.00% over 93,000 rounds). Dream's (`origin`) is a
   coin - Poisson(1) counts, choice independent of confidence (pooled AUROC
   0.500 over 59,440 rounds). Neither carries information in WHEN a position is
   revealed, so no feature is built from it.

4. **Counts over a life become rates.** A life's length is chosen by
   confidence on LLaDA and by a coin on Dream, so a raw count over it partly
   measures the sampler. `flip_rate` divides by the rounds available.

5. **Top-k is by RANK.** `claude/stable-top3-measure-decision.md`.

6. **Nothing is defaulted.** Undefined is NaN, never 0 - a feature with no
   post-reveal rounds has no regret, which is not the same as zero regret.

Roles
-----
Every feature carries a role, and the role decides where it may be used.

    DETECTOR          a candidate input to a hallucination detector
    DEFINITIONAL      used by `label_failure_mode` to ASSIGN the failure mode.
                      A detector that reads one of these is blind on locked_in
                      BY CONSTRUCTION - locked_in is defined as high
                      stable_top3 and low cands_top3 - and a per-mode result
                      built on it would be an artefact of the class definition.
                      Never a detector input in any per-mode evaluation.
    CONTROL           a nuisance quantity to screen against (answer length)
    BASELINE_SUPPORT  exists so step 20 can match a published baseline's
                      definition, which may not exclude padding

Step 19c's script additionally screens every DETECTOR feature against the
DEFINITIONAL ones; a near-copy (|Spearman| > 0.80 on wrong answers) inherits
the circularity and is demoted.

Step 23f ADDED `late_regret` at the end of this module, outside REGISTRY, so
the step-19c matrix is unchanged (claude/step23e-preregistration.md).
"""

from typing import Dict

import numpy as np

WINDOW = 8        # rounds 0..7: both samplers have revealed ~8 positions

DETECTOR = "DETECTOR"
DEFINITIONAL = "DEFINITIONAL"
CONTROL = "CONTROL"
BASELINE = "BASELINE_SUPPORT"

# name: (group, role, description). Order is the column order of the matrix.
REGISTRY: Dict[str, tuple] = {
    # --- uncertainty level ----------------------------------------------
    "e_mean_life":     ("entropy", DETECTOR,
                        "mean over content positions of entropy averaged over "
                        "the position's pre-reveal life"),
    "e_max_life":      ("entropy", DETECTOR,
                        "max over content positions of life-mean entropy"),
    "e_top3_life":     ("entropy", DETECTOR,
                        "life-mean entropy of the three highest-entropy "
                        "positions (the positions the labels are measured on)"),
    "e_mean_commit":   ("entropy", DETECTOR,
                        "mean entropy at the round each position was committed"),
    "e_top3_commit":   ("entropy", DETECTOR,
                        "commit-round entropy of the top-3 positions"),
    "p_mean_commit":   ("entropy", DETECTOR,
                        "mean argmax probability at commitment"),
    "p_min_commit":    ("entropy", DETECTOR,
                        "least confident commitment in the answer"),
    "e_mean_r0":       ("entropy", DETECTOR,
                        "mean entropy at round 0, the model's first look, when "
                        "every position is masked in both samplers"),
    # --- uncertainty dynamics -------------------------------------------
    "e_slope_top3":    ("dynamics", DETECTOR,
                        "slope of entropy across normalised life, top-3 "
                        "positions; negative = uncertainty resolving"),
    "e_std_top3":      ("dynamics", DETECTOR,
                        "standard deviation of entropy across life, top-3"),
    # --- stability and churn --------------------------------------------
    "stable_top3":     ("stability", DEFINITIONAL,
                        "share of life holding the committed token, top-3 "
                        "(defines locked_in)"),
    "cands_top3":      ("stability", DEFINITIONAL,
                        "distinct argmax values across life, top-3 "
                        "(defines locked_in)"),
    "stable_mean":     ("stability", DETECTOR,
                        "share of life holding the committed token, all "
                        "content positions"),
    "flip_rate_mean":  ("stability", DETECTOR,
                        "argmax changes per round of life, all content"),
    "flip_rate_top3":  ("stability", DETECTOR,
                        "argmax changes per round of life, top-3"),
    "first_hit_top3":  ("stability", DETECTOR,
                        "fraction of life elapsed before the committed token "
                        "first appeared as argmax, top-3"),
    "w_distinct_top3": ("stability", DETECTOR,
                        "distinct argmax values in rounds 0-7, top-3 by "
                        "window entropy, positions still masked through it"),
    # --- regret: Finding B ------------------------------------------------
    "regret_rate":     ("regret", DETECTOR,
                        "post-reveal rounds in which the model's argmax "
                        "disagrees with the token it committed, pooled"),
    "regret_top3":     ("regret", DETECTOR,
                        "post-reveal disagreement rate, top-3 positions"),
    "regret_ever":     ("regret", DETECTOR,
                        "among content positions with post-reveal rounds, the "
                        "share that ever disagree with their own committed "
                        "token after committing it"),
    # --- controls and baseline support -----------------------------------
    "n_content":       ("control", CONTROL,
                        "content positions in the answer (answer length)"),
    "e_all_rounds":    ("baseline", BASELINE,
                        "entropy averaged over ALL positions and ALL rounds, "
                        "padding included - no exclusion"),
    "e_content_all_rounds": ("baseline", BASELINE,
                        "entropy averaged over content positions and ALL "
                        "rounds, not life-restricted"),
}

# Text-derived, written by the labelling pipeline, joined from the table rather
# than recomputed here: they need the tokenizer and the question.
TABLE_FEATURES = {
    "q_overlap": ("echo", DEFINITIONAL, "share of answer words found in the "
                  "question (defines echo)"),
    "copy_run":  ("echo", DEFINITIONAL, "longest run of answer words copied "
                  "contiguously from the question (defines echo)"),
}

FEATURE_NAMES = list(REGISTRY)


def top_by_entropy(ents, k: int = 3) -> np.ndarray:
    """Indices of the k highest-entropy positions, selected by RANK.
    Identical to step 17a / 17d so the definitional features reproduce."""
    k = max(1, min(int(k), len(ents)))
    return np.argsort(-np.asarray(ents), kind="stable")[:k]


def label_measures(traj) -> dict:
    """n_content, stable_top3, cands_top3, truncated - VERBATIM from the
    `measure()` of step 17a (LLaDA) and step 17d (Dream).

    Restated operation for operation, in the same order and the same dtypes,
    so step 19c can LOCK this module against the values the labels were
    assigned from. A "tidier" rewrite that changed float32 accumulation or the
    tie order of the top-3 selection could move a row across a cut.
    """
    final = traj.final_ids.tolist()
    pos = [i for i, t in enumerate(final) if t not in (traj.eos_id, traj.mask_id)]
    if not pos:
        return {}
    rev = traj.revealed_at()
    fr, ent, cn = [], [], []
    for i in pos:
        r = int(rev[i])
        hist = traj.pred_ids[: r + 1, i].tolist()
        committed = hist[-1]
        held = 0
        for v in reversed(hist):
            if v == committed:
                held += 1
            else:
                break
        fr.append(held / len(hist))
        ent.append(float(np.mean(traj.entropy[: r + 1, i])))
        cn.append(len(set(hist)))
    fr, ent, cn = np.array(fr), np.array(ent), np.array(cn)
    sel = top_by_entropy(ent, 3)
    return {"n_content": len(pos),
            "stable_top3": float(np.mean(fr[sel])),
            "cands_top3": float(np.mean(cn[sel])),
            "truncated": len(pos) >= traj.gen_length - 2}


def _nanmean(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else float("nan")


def compute(traj) -> dict:
    """Every feature in REGISTRY for one trajectory, or {} if the answer has
    no content positions (such rows are not in the analysis table)."""
    lab = label_measures(traj)
    if not lab:
        return {}

    steps = traj.pred_ids.shape[0]
    final = traj.final_ids
    content = (final != traj.eos_id) & (final != traj.mask_id)
    pos = np.flatnonzero(content)
    rev = traj.revealed_at()
    ent = traj.entropy
    prob = traj.pred_probs
    pred = traj.pred_ids

    e_life, e_commit, p_commit, e_r0 = [], [], [], []
    stable, flip_rate, first_hit, slope, sd = [], [], [], [], []
    reg_num = reg_den = 0
    regret, ever = [], []
    w_dist, w_ent = [], []

    for i in pos:
        r = int(rev[i])
        hist = pred[: r + 1, i]
        c = hist[-1]
        life = r + 1

        # Same expression as label_measures, so the top-3 set is identical.
        e_life.append(float(np.mean(ent[: r + 1, i])))
        e_commit.append(float(ent[r, i]))
        p_commit.append(float(prob[r, i]))
        e_r0.append(float(ent[0, i]))

        held = 0
        for v in hist[::-1]:
            if v == c:
                held += 1
            else:
                break
        stable.append(held / life)
        flips = int(np.sum(hist[1:] != hist[:-1])) if life > 1 else 0
        flip_rate.append(flips / max(1, life - 1))
        first_hit.append(int(np.argmax(hist == c)) / life)

        if life >= 3:
            t = np.arange(life, dtype=float) / (life - 1)
            y = ent[: r + 1, i].astype(float)
            slope.append(float(np.cov(t, y, bias=True)[0, 1] / np.var(t)))
        else:
            slope.append(float("nan"))
        sd.append(float(np.std(ent[: r + 1, i])) if life >= 2 else float("nan"))

        post = pred[r + 1:, i]
        if post.size:
            k = int(np.sum(post != c))
            reg_num += k
            reg_den += post.size
            regret.append(k / post.size)
            ever.append(1.0 if k else 0.0)
        else:
            regret.append(float("nan"))

        if r >= WINDOW - 1 and steps > WINDOW:
            w_dist.append(len(set(pred[:WINDOW, i].tolist())))
            w_ent.append(float(np.mean(ent[:WINDOW, i])))

    e_life = np.array(e_life)
    top = top_by_entropy(e_life, 3)

    def at_top(x):
        return _nanmean(np.asarray(x, dtype=float)[top])

    out = {
        "e_mean_life": float(np.mean(e_life)),
        "e_max_life": float(np.max(e_life)),
        "e_top3_life": at_top(e_life),
        "e_mean_commit": float(np.mean(e_commit)),
        "e_top3_commit": at_top(e_commit),
        "p_mean_commit": float(np.mean(p_commit)),
        "p_min_commit": float(np.min(p_commit)),
        "e_mean_r0": float(np.mean(e_r0)),
        "e_slope_top3": at_top(slope),
        "e_std_top3": at_top(sd),
        "stable_top3": lab["stable_top3"],
        "cands_top3": lab["cands_top3"],
        "stable_mean": float(np.mean(stable)),
        "flip_rate_mean": float(np.mean(flip_rate)),
        "flip_rate_top3": at_top(flip_rate),
        "first_hit_top3": at_top(first_hit),
        "w_distinct_top3": (_nanmean(np.array(w_dist)[top_by_entropy(w_ent, 3)])
                            if w_dist else float("nan")),
        "regret_rate": reg_num / reg_den if reg_den else float("nan"),
        "regret_top3": at_top(regret),
        "regret_ever": float(np.mean(ever)) if ever else float("nan"),
        "n_content": float(lab["n_content"]),
        "e_all_rounds": float(np.mean(ent)),
        "e_content_all_rounds": float(np.mean(ent[:, pos])),
    }
    assert list(out) == FEATURE_NAMES, "compute() and REGISTRY disagree"
    return out


# ===========================================================================
#  Step 23f addition - late regret, the measure behind the weak form of Frozen
# ===========================================================================
# ADDED in step 23f (claude/step23e-preregistration.md, section 4.2). It is NOT
# in REGISTRY: step 19c's feature matrix, and every result read from it, stay
# exactly as certified. Step 23f writes late regret to its own table.
#
# The regret features above pool every round after a position's reveal, so an
# early disagreement that the model later abandons counts the same as one it
# still holds when decoding ends. Late regret looks only at the last rounds:
# does the model, at the END, still disagree with tokens it has committed?

LATE_ROUNDS = 8      # the last 8 rounds of the trajectory: rounds 56-63 of 64


def late_regret_pairs(traj, rounds: int = LATE_ROUNDS, key=None):
    """The (position, round) pairs behind late regret, per content position.

    A pair is a content position i and a round t among the last `rounds`
    rounds such that i was committed BEFORE t (revealed at r < t). Whether the
    pair DISAGREES compares the model's argmax at i in round t with the token
    it committed there - the argmax at its reveal round, as in `compute()`'s
    regret features:

        key=None   any different token id disagrees - the definition as first
                   written, kept as a sensitivity row
        key=f      amendment A1, the content guard (2026-10-16): `f` maps a
                   token id to its content key, "" for a token without content
                   (`gold_match.content_keyer`). The pair disagrees only when
                   the late argmax carries content AND its key differs from
                   the committed token's. The same word with or without a
                   leading space agrees; an EOS, newline or punctuation argmax
                   never disagrees.

    Returns (positions, disagreements, pairs): three int arrays over the content
    positions, in canvas order. A position committed in the window's last round
    or later has no pair. The pairs do not depend on `key`.
    """
    steps = traj.pred_ids.shape[0]
    final = traj.final_ids
    pos = np.flatnonzero((final != traj.eos_id) & (final != traj.mask_id))
    rev = traj.revealed_at()
    pred = traj.pred_ids
    start = max(0, steps - int(rounds))
    disagree = np.zeros(pos.size, dtype=np.int64)
    pairs = np.zeros(pos.size, dtype=np.int64)
    for k, i in enumerate(pos):
        r = int(rev[i])
        window = pred[max(start, r + 1):, i]
        pairs[k] = window.size
        if key is None:
            disagree[k] = int(np.sum(window != pred[r, i]))
        else:
            committed = key(int(pred[r, i]))
            late = [key(int(v)) for v in window.tolist()]
            disagree[k] = sum(1 for k_late in late if k_late and k_late != committed)
    return pos, disagree, pairs


def late_regret(traj, rounds: int = LATE_ROUNDS, key=None) -> float:
    """Late regret: disagreeing pairs over all pairs (see `late_regret_pairs`;
    `key` selects the amended comparison).

    One pooled rate over (position, round) pairs, so an answer does not score
    higher merely for being longer. NaN - never 0 - when the answer has no
    such pair at all: no regret is measurable there, which is not zero regret.
    """
    _pos, disagree, pairs = late_regret_pairs(traj, rounds, key)
    total = int(pairs.sum())
    return float(disagree.sum()) / total if total else float("nan")