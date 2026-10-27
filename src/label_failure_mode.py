"""
Failure-mode labelling - the single copy of the rule.
=====================================================

Every wrong answer in TRIAGE is assigned a failure mode by this module and by
nothing else.

    from src.label_failure_mode import classify, int_untested
    mode = classify(row, arm="dream")

Why one copy
------------
Until step 19a the rule lived in four scripts - 17c, 17d, 18d and 18e - each
restating `classify()` so it could be LOCKed against the others. That was worth
doing once: 16,781 rows reproduced with zero mismatches proves the four agree.
After that, four copies are four chances to drift apart, and a drift would not
crash anything - it would silently relabel rows. Every script from Phase E on
imports this module instead of restating the rule.

The rule
--------
Applied in this order; the first test that fires decides.

    1. truncated                               -> degenerate
    2. question echo: overlap >= e_cut AND
                      copied run >= r_cut      -> echo
    3. gold testable AND gold ever in trace    -> interleaving
    4. stable_top3 >= s_cut AND
       cands_top3  <= c_cut                    -> locked_in
    5. otherwise                               -> inconsistent

Gate 1, repaired at step 18e
----------------------------
Step 3 used to be preceded by "gold not testable -> untestable", which RETURNED:
an answer whose gold could not be tested for interleaving was removed from the
analysis as though it were not a hallucination. Those are different claims -
"we cannot test whether the right answer appeared" is not "this answer is not
wrong" - and the Dream hand labels settled it: three of the four sampled
untestable answers are locked-in. 500 rows across the two arms were being
deleted.

Such a row now skips only the test it genuinely cannot run and continues to
steps 4-5. `int_untested(row)` records that interleaving was not testable on it,
so every per-mode table can be reported with and without those rows.
`classify()` can no longer return "untestable"; the name survives only in
`LEGACY_MODES` so older CSVs can still be read.

Gate 2, repaired at step 18f
----------------------------
`gold_ever` used to be a whole-string match: a gold of `Makoto, born July 15,
1980` never matched a trace holding `Makoto Kinaka`, and a gold shorter than
four characters was never testable at all - recall about 40% on Dream (step
18d). Step 18f repaired it in `src/gold_match.py`: matcher M3 (core aliases,
numbers of three or more digits, all content words of a multi-word alias in
any order), and a round match counts only when the final answer itself does
not match. The rule in this module did not change - only the `gold_ever` and
`gold_testable` flags it reads (`step18f_final_modes.csv`). Step 18e had shown
that the repair does not move the fitted cuts.

Two operating points
--------------------
The cuts differ by arm. Step 17e measured Dream's stable_top3 higher and its
cands_top3 lower than LLaDA's (4.00 -> 2.50); under LLaDA's cuts that swept 71%
of Dream's wrong answers into locked_in against 43% by hand. Each arm's cuts were
therefore fitted and validated against that arm's own blind, two-annotator hand
labels, and the labels stand on that validation.

WHY the distributions differ is not established, and this docstring no longer
claims to know. An earlier version said Dream's schedule was "adaptive" and that
Dream "converges faster". Step 19b tested both, 1,500 trajectories per arm:

  * Dream's schedule (alg='origin') is a COIN: Poisson(1) counts per round
    (dispersion 0.99, P(0) 36.5% against e^-1 = 36.8%) and a choice of position
    independent of the model's confidence (pooled tie-excluded AUROC 0.500 over
    59,440 rounds). LLaDA's, by contrast, always reveals the most confident
    eligible position (0.00% violations over 93,000 rounds). Neither schedule
    carries information in its timing.
  * "Converges faster" found no support in the one comparison built to avoid the
    schedule confound - rounds 0-7, where both samplers have revealed almost
    nothing (Dream minus LLaDA, top-3 distinct argmax: -0.24, inside the declared
    +/-0.3 band, and in the direction an answer-length selection effect alone
    would produce: Dream answers average ~4 content tokens, LLaDA's ~19).

See claude/dream-reveal-schedule-question.md.

Nothing in this module substitutes a default for a missing or unparseable value.
A row that cannot be measured is "unknown", and `validate_row` refuses a row
that lacks a field outright.

Step 23f additions
------------------
At the end of this module, ADDED in step 23f (claude/step23e-preregistration.md):

  * `CALIBRATED` and `classify_calibrated()` - the (arm, dataset) guard. New code
    calls `classify_calibrated(row, arm, dataset)`, which refuses a dataset the
    cuts were never validated on. `classify()` itself is unchanged.
  * the SECONDARY flags Frozen (strong and weak form) and Chimera. They are
    reported beside a mode and never replace it: MODES stays five.
"""

from typing import Mapping

import numpy as np

# ---------------------------------------------------------------------------
#  Cuts. Exact decimals - never np.arange; see claude/numeric-thresholds-rule.md.
# ---------------------------------------------------------------------------
CUTS = {
    # Step 17c. Fitted on LLaDA's 60-item round (kappa 0.882) with a declared
    # asymmetric criterion; echo operating point fixed on exact grids.
    "llada": dict(s_cut=0.26, c_cut=3.4, e_cut=0.75, r_cut=6),
    # Step 18e. Refitted on Dream's 60-item round (kappa 0.797): maximise
    # population-weighted recall s.t. precision >= 0.85 and the arm share
    # inside the hand labels' bootstrap interval. Chosen in 30 of 33 LOO folds;
    # LOO agreement 81.8%; arm share 39.6% against 43.2% by hand. Only s_cut
    # and c_cut were free - e_cut and r_cut are LLaDA's.
    "dream": dict(s_cut=0.63, c_cut=3.0, e_cut=0.75, r_cut=6),
}
ARMS = tuple(CUTS)

# What this module can emit.
MODES = ("locked_in", "interleaving", "inconsistent", "echo", "degenerate")
# What older CSVs may contain. Read-only.
LEGACY_MODES = MODES + ("untestable",)

# The worksheet's four letters. X is "not a hallucination we model".
MODE_TO_LETTER = {"locked_in": "L", "interleaving": "I", "inconsistent": "C",
                  "echo": "X", "degenerate": "X", "untestable": "X"}

NUMERIC = ("stable_top3", "cands_top3", "q_overlap", "copy_run")
BOOLEAN = ("truncated", "gold_ever", "gold_testable")
REQUIRED = NUMERIC + BOOLEAN


def validate_row(row: Mapping) -> None:
    """Raise if a field the rule reads is absent. Never fills one in.

    step 17e's loader defaulted a missing column to 0.0; `n_content` did not
    exist for LLaDA, read 0.00 everywhere, and was then reported as the largest
    drift between the arms. An absent field is a schema error, and it is
    reported as one.
    """
    missing = [k for k in REQUIRED if k not in row]
    if missing:
        raise KeyError(f"row lacks {missing}; refusing to substitute defaults")


def _measurable(row: Mapping) -> bool:
    return all(isinstance(row[k], (int, float)) and row[k] == row[k]
               for k in NUMERIC)                       # rejects None and NaN


def upstream(row: Mapping, cuts: Mapping) -> str:
    """The verdict reached BEFORE the cuts are consulted, or "" if they decide.

    Kept separate so a calibration script can sweep s_cut and c_cut without
    re-deciding the upstream classes, and so no cut can change an upstream
    verdict by accident.
    """
    validate_row(row)
    if row["truncated"]:
        return "degenerate"
    if not _measurable(row):
        return "unknown"
    if row["q_overlap"] >= cuts["e_cut"] and row["copy_run"] >= cuts["r_cut"]:
        return "echo"
    if row["gold_testable"] and row["gold_ever"]:
        return "interleaving"
    return ""


def cut_verdict(row: Mapping, cuts: Mapping) -> str:
    """Steps 4-5 alone. Both comparisons inclusive, on exact decimals."""
    if (row["stable_top3"] >= cuts["s_cut"]
            and row["cands_top3"] <= cuts["c_cut"]):
        return "locked_in"
    return "inconsistent"


def classify_with(row: Mapping, cuts: Mapping) -> str:
    """The rule under explicit cuts. For LOCKs and calibration only - analysis
    code should call `classify(row, arm)` so it cannot pass the wrong cuts."""
    return upstream(row, cuts) or cut_verdict(row, cuts)


def classify(row: Mapping, arm: str) -> str:
    """The failure mode of one WRONG answer under its arm's operating point.

    Returns one of MODES, or "unknown" for a row whose measures could not be
    computed. Never "untestable" - see the module docstring.
    """
    if arm not in CUTS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    return classify_with(row, CUTS[arm])


def int_untested(row: Mapping) -> bool:
    """True when interleaving could not be tested on this row (gate 1)."""
    validate_row(row)
    return not row["gold_testable"]


def classify_legacy(row: Mapping, cuts: Mapping) -> str:
    """The rule AS SHIPPED before step 18e, with the untestable early return.

    Exists only so step 19a can LOCK this module against the CSVs that were
    written before the repair. Do not use it for analysis.
    """
    validate_row(row)
    if row["truncated"]:
        return "degenerate"
    if not _measurable(row):
        return "unknown"
    if row["q_overlap"] >= cuts["e_cut"] and row["copy_run"] >= cuts["r_cut"]:
        return "echo"
    if not row["gold_testable"]:
        return "untestable"
    if row["gold_ever"]:
        return "interleaving"
    return cut_verdict(row, cuts)


# ===========================================================================
#  Step 23f additions - the calibration guard and the secondary flags
# ===========================================================================
# Everything below was ADDED in step 23f (claude/step23e-preregistration.md).
# Nothing above changed: `classify()`, the cuts and the five MODES are exactly
# as certified, and step 23f's LOCK checks that object by object against the
# step-23c freeze ("extended", never "changed").

# ---------------------------------------------------------------------------
#  The calibration guard
# ---------------------------------------------------------------------------
# The (arm, dataset) pairs whose cuts were validated, against that arm's blind
# hand labels, for per-mode use. CUTS is keyed by arm only, so `classify()`
# would label ANY dataset with fact-QA cuts - and step 17d showed that cuts do
# not transfer silently (LLaDA's swept 71% of Dream into locked_in, against 43%
# by hand).
#
# CommonsenseQA is left out: its mode split is known to be miscalibrated
# (~4.6-token answers, claude/phase-c-complete.md), and it stays out of every
# per-mode table. A techqa dataset enters only through step T6's transfer check
# or a validated refit (step T8), by an edit to this set that the step making
# it records.
CALIBRATED = frozenset({("llada", "triviaqa"), ("llada", "hotpotqa"),
                        ("dream", "triviaqa"), ("dream", "hotpotqa")})


def classify_calibrated(row: Mapping, arm: str, dataset: str,
                        allow_uncalibrated: bool = False) -> str:
    """`classify(row, arm)`, but only on a dataset the arm's cuts were validated on.

    The entry point for every step from 23f on. A step that labels an
    uncalibrated dataset ON PURPOSE (T6's transfer check) passes
    `allow_uncalibrated=True` and reports that it did. Raises ValueError
    otherwise. `classify()` keeps its certified signature, so nothing that
    produced a certified table changes.
    """
    if (arm, dataset) not in CALIBRATED and not allow_uncalibrated:
        raise ValueError(
            f"({arm!r}, {dataset!r}) is not in CALIBRATED: the {arm} cuts were never "
            f"validated on {dataset}. Pass allow_uncalibrated=True only in a step "
            f"that tests their transfer, and report it.")
    return classify(row, arm)


# ---------------------------------------------------------------------------
#  Secondary flags: Frozen (strong and weak form) and Chimera
# ---------------------------------------------------------------------------
# The modes whose answers carry a claim the flags can test. Echo restates the
# question and degenerate ran out of budget; neither commits to an answer.
FLAG_MODES = ("locked_in", "interleaving", "inconsistent")

FROZEN_K = 3                      # decision E2: the gold held in the last 3 rounds
FROZEN_K_SENSITIVITY = (1, 8)     # the final round alone; the last 8 rounds
FROZEN_STATUSES = ("frozen", "frozen_untestable", "dropped")
WEAK_QUANTILE = 95.0              # decision E3: the cut is this percentile of the
                                  # arm's CORRECT answers - no label is read to set it
CHIMERA_HOLD = 3                  # a candidate is a state held >= 3 consecutive rounds


def frozen_status(mode: str, held_end: bool, gold_in_question: bool) -> str:
    """The strong form of Frozen for one wrong answer (23e section 4.1).

        mode is not interleaving       ""                    no claim to test
        the gold occurs in the question  "frozen_untestable"   reported apart
        the gold is held at the end      "frozen"
        otherwise                        "dropped"

    So interleaving = frozen + dropped + frozen_untestable, by construction.
    The question guard decides on its own: an answer whose gold the question
    already contains is untestable whether or not the gold is held at the end.
    """
    if mode != "interleaving":
        return ""
    if gold_in_question:
        return "frozen_untestable"
    return "frozen" if held_end else "dropped"


def weak_frozen_cut(late_regret_of_correct, quantile: float = WEAK_QUANTILE) -> float:
    """The weak form's cut (23e section 4.2): the `quantile` percentile (numpy,
    linear interpolation) of late regret over CORRECT answers, undefined values
    left out. NaN if no correct answer has a defined late regret."""
    x = np.asarray(list(late_regret_of_correct), dtype=float)
    x = x[~np.isnan(x)]
    if not x.size:
        return float("nan")
    return float(np.percentile(x, quantile, method="linear"))


def weak_frozen(mode: str, late_regret: float, cut: float) -> bool:
    """The weak form of Frozen (23e section 4.2): late regret STRICTLY above the
    cut, on a wrong answer whose mode carries a claim (FLAG_MODES). An undefined
    late regret or cut is never flagged. With a cut of 0 this is "any late
    regret", which the reporting step must say."""
    if mode not in FLAG_MODES:
        return False
    value, threshold = float(late_regret), float(cut)
    if value != value or threshold != threshold:          # NaN
        return False
    return value > threshold


def chimera_rounds(revealed_at, span_end: int, before: int) -> int:
    """How many leading rounds Chimera's candidates are drawn from.

    The rounds before `before` (56, where the late window starts) in which the
    answer span was still OPEN: entered with at least one span position masked,
    i.e. up to and including the round its last position was revealed. After
    that the span's committed tokens are fixed, and a state held then only
    shows the model agreeing with its own commitment - not an earlier answer it
    held. (Revision of 23e section 4.3, conditions 1 and 4, made 2026-10-16
    before run 1: with the window ending at 56 for every answer, condition 4
    failed by construction whenever the span was complete before round 54 -
    every LLaDA answer inside its first 32-position block, which is decoded in
    rounds 0-31.)
    """
    if span_end <= 0:
        return 0
    complete = int(np.max(np.asarray(revealed_at)[:int(span_end)]))
    return max(0, min(complete + 1, int(before)))


def held_states(states, hold: int = CHIMERA_HOLD) -> list:
    """Chimera's candidates (23e section 4.3, condition 1).

    `states` is (rounds, positions): row t is the argmax vector over the answer
    span at round t - token ids as first written, or their content keys under
    amendment A1 (`gold_match.content_key`), so that two rounds differing only
    by a leading space or a full stop hold the same state. The caller passes
    only the rounds of the candidate window (`chimera_rounds`), so a run that
    continues past it counts up to its edge. A candidate is a distinct state
    held for at least `hold` consecutive rounds. Returns (state, first_round,
    last_round) for the first qualifying run of each distinct state, in order
    of appearance; a state is a tuple of plain Python values.
    """
    s = np.asarray(states)
    out, seen = [], set()
    n = s.shape[0] if s.ndim == 2 else 0
    start = 0
    for t in range(1, n + 1):
        if t == n or not np.array_equal(s[t], s[start]):
            if t - start >= hold:
                key = tuple(s[start].tolist())
                if key not in seen:
                    seen.add(key)
                    out.append((key, start, t - 1))
            start = t
    return out


def word_index(word_start) -> np.ndarray:
    """The word number of every token (0 for the first word), from per-token
    word-start flags (`gold_match.word_starts`)."""
    idx = np.cumsum(np.asarray(word_start, dtype=bool)).astype(np.int64)
    return idx - idx[0] if idx.size else idx


def chimera(final_span, candidates, word_ids, blank=None) -> dict:
    """Chimera, conditions 2-4 (23e section 4.3), for one wrong answer.

        final_span   the committed tokens of the answer span - token ids, or
                     their content keys under amendment A1
        candidates   `held_states(...)` of the same span, in the same terms
                     (condition 1)
        word_ids     `word_index(...)` of the final span's tokens
        blank        amendment A1: the key of a token WITHOUT content (""). A
                     position whose committed token has it can be neither p
                     nor q, so a splice cannot rest on a full stop or an end
                     token. None - as first written - lets every position count.

    The answer is a chimera when two different candidates A and B and two
    positions p != q exist such that the final token at p is A's and not B's
    and the final token at q is B's and not A's (condition 2), with p and q in
    the same word or in adjacent words (condition 3), and the final state was
    not itself a candidate (condition 4): it splices two answers the model held
    without ever holding the splice.

    Returns
        flag     conditions 2, 3 and 4 all hold
        near     condition 2 holds but 3 or 4 fails (section 5's near-miss)
        cond2, cond3, cond4, n_candidates
        witness  (index of A, index of B, p, q): the first pair meeting 2 and 3,
                 or else the first pair meeting 2, at its closest p and q;
                 None if no pair meets 2
    """
    final = tuple(v.item() if hasattr(v, "item") else v for v in final_span)
    words = np.asarray(word_ids, dtype=np.int64)
    states = [c[0] for c in candidates]
    n = len(final)
    cond4 = final not in set(states)
    cond2 = cond3 = False
    witness = near_witness = None
    for a in range(len(states)):
        for b in range(a + 1, len(states)):
            first, second = states[a], states[b]
            if len(first) != n or len(second) != n:
                continue                               # not the same span
            p_set = [p for p in range(n) if final[p] == first[p] != second[p]
                     and (blank is None or final[p] != blank)]
            q_set = [q for q in range(n) if final[q] == second[q] != first[q]
                     and (blank is None or final[q] != blank)]
            if not (p_set and q_set):
                continue
            cond2 = True
            p, q = min(((p, q) for p in p_set for q in q_set),
                       key=lambda pq: (abs(int(words[pq[0]]) - int(words[pq[1]])), pq))
            if abs(int(words[p]) - int(words[q])) <= 1:
                cond3 = True
                witness = (a, b, p, q)
                break
            if near_witness is None:
                near_witness = (a, b, p, q)
        if cond3:
            break
    flag = cond2 and cond3 and cond4
    return dict(flag=flag, near=cond2 and not flag, cond2=cond2, cond3=cond3,
                cond4=cond4, n_candidates=len(states),
                witness=witness if witness is not None else near_witness)