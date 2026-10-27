#!/usr/bin/env python3
"""
Step 18f - repair gate 2 (the gold matcher), then the final modes table
======================================================================

    modal run modal_app.py::run_cpu --script step18f_gold_matcher.py

CPU only, free, roughly 30-45 minutes (it reads every wrong answer's
trajectory once and decodes its 64 shadow guesses). No model, no GPU.

Why now
-------
The thesis result (step 23) contrasts locked_in with interleaving. A wrong
answer is interleaving when the correct answer appeared in the model's shadow
guess at some round and was later dropped - and "appeared" was decided by a
whole-string match that step 18d measured at roughly 40% recall on Dream.
Missed interleaving cases do not vanish: they fall through to the cuts, mostly
into locked_in (67% of the Dream misses). So an unrepaired gate 2 would
contaminate exactly the class the thesis says is special. It is repaired
before any per-mode number exists - nothing in this step reads a detector
score.

What this step does
-------------------
  1. LOCKs the table step 19a certified and the rule module against it.
  2. Recomputes the gold test for every wrong answer, both arms, under four
     cumulative matchers (src/gold_match.py):
         M0  the rule as shipped: whole alias, contiguous, >= 4 characters
         M1  + core alias (text before the first comma / parenthesis /
               semicolon): "Makoto, born July 15, 1980" -> "Makoto"
         M2  + numbers of >= 3 digits: "924"
         M3  + all content words of a multi-word alias, any order:
               "Denise" ... "Levertov"
     and LOCKs M0 against the stored flags: it must reproduce gold_ever and
     gold_testable on EVERY wrong row, which proves the records, tokenizers
     and decoding here are the ones the labels were built from.
  3. Scores the four matchers against the blind two-annotator hand labels:
     Dream's 60 (step 18c consensus) and LLaDA's 59 (step 10, read from the
     pilot trajectories the annotators actually saw).
  4. Adopts one matcher by the criterion below, relabels every wrong answer
     with src/label_failure_mode.py (cuts unchanged), and writes the table
     Phase F reads.

AMENDMENT - run 2 (2026-09-26), before any per-mode number exists
=================================================================
Run 1 adopted M3 by the criterion below. Its item list showed why that was
not yet right: LLaDA hand item #36, labelled X because its answer "The
Leonberger is considered a giant dog breed." is CORRECT (the string matcher
missed it), "fired" under M3 - the gold's words are in the final answer
itself. Interleaving means the correct answer was held and then DROPPED; M0
never had to say so, because a wrong answer cannot contain its gold as a
whole alias, but a looser matcher can match the final answer.

So from run 2 a round match counts as interleaving only when the FINAL
answer does not match under the same rule. A wrong answer whose final text
does match is flagged LENIENT-CORRECT (a correctness question - reported,
never counted as interleaving) and keeps the rest of its labels. Under M0
this changes nothing: the step prints how many wrong answers M0 matches in
their own final answer, and that number should be 0. The criterion and its
thresholds are unchanged. No detector score had been read when this was
written - only the hand-label table and the mode shares of run 1.

THE CRITERION - written before the run
======================================
Adopt the MOST PERMISSIVE matcher (M3 > M2 > M1 > M0) that satisfies both:

  (a) precision >= 0.85 against the hand labels, both arms pooled, over the
      items whose consensus is locked_in, interleaving or inconsistent
      (a fire - gold held in some round AND absent from the final answer -
      on an L or C item is a false interleaving). 0.85 is the floor
      step 18e used for the cuts. Items labelled X (neither - echo,
      degenerate, or an answer that is actually correct) are reported, not
      scored: no gold matcher can fix a correctness-label error.
      Dream item #33 is excluded: its I label was adjudicated partly FROM
      the old matcher's miss, so it cannot test the matcher (step 18d).
  (b) Dream's interleaving share after relabelling lies inside the hand
      labels' 95% interval, 3.1% - 21.5% of wrong answers (step 18c,
      population-weighted). LLaDA has no such interval yet.

M0 is the fallback. Recall is reported for every matcher; it does not decide
(the sheets hold 14 and 6 interleaving items - too few to rank on recall, and
the rules are nested, so recall can only rise down the list).

THE LOCKS - nothing is written unless all pass
==============================================
  LOCK 1  step19a_final_modes.csv: the certified counts; every wrong row's
          stored mode reproduced by classify() from its stored flags
  LOCK 2  every wrong row has its record (golds) and its trajectory, and M0
          reproduces the stored gold_ever AND gold_testable on every one
  LOCK 3  the hand labels join: Dream consensus to Dream wrong rows; LLaDA's
          worksheet key to pilot trajectories, and on those M0 reproduces
          the gold_ever step 10 stored

OUTPUTS
=======
  outputs/tables/step18f_final_modes.csv   step 19a's table, relabelled; keeps
                                           mode_v1 / gold_ever_v1 /
                                           gold_testable_v1 beside the new
                                           columns, and gold_round, gold_rule,
                                           lenient_correct
  outputs/tables/step18f_hand_eval.csv     every hand-labelled item under
                                           every matcher
  outputs/tables/step18f_gold_matcher.json every number and check
  outputs/step18f_gold_matcher.txt         this report

Still owed after this step (label-quality items, not blocking step 23): the
reweighted LLaDA gate audit and Dream's leave-one-out weighted-precision
interval.

Regression tests (no data needed):  python scripts/step18f_gold_matcher.py --test
"""

import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from src import config
    from src import gold_match as gm
    from src.label_failure_mode import MODES, classify
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is src/gold_match.py saved next to src/config.py?")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Inputs and outputs
# ---------------------------------------------------------------------------
TABLE_CSV = config.TAB_DIR / "step19a_final_modes.csv"
DREAM_CONSENSUS_CSV = config.TAB_DIR / "step18c_consensus.csv"
LLADA_KEY_CSV = config.TAB_DIR / "step10c_answer_key.csv"
LLADA_PILOT_CSV = config.TAB_DIR / "step10_modes.csv"

OUT_CSV = config.TAB_DIR / "step18f_final_modes.csv"
OUT_HAND = config.TAB_DIR / "step18f_hand_eval.csv"
OUT_JSON = config.TAB_DIR / "step18f_gold_matcher.json"
REPORT_PATH = config.OUT_DIR / "step18f_gold_matcher.txt"

ROOT = {"llada": config.TRAJ_DIR / "phasec" / config.RUN_TAG,
        "dream": (config.TRAJ_DIR / "phasec_dream"
                  / f"dream_g{config.GEN_LENGTH}s{config.DENOISING_STEPS}_origin")}
SUBDIR = {"llada": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa_brief"},
          "dream": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa"}}
PILOT_DIR = config.TRAJ_DIR / "step9" / config.RUN_TAG
MODEL = {"llada": config.MODEL_LLADA, "dream": config.MODEL_DREAM}

ARMS = ("llada", "dream")
DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")
PRIMARY_DATASETS = ("triviaqa", "hotpotqa")   # the per-mode table; CSQA stays out

# Phase C questions: load_records(ds, n=2*want) -> clean -> first `want`
# (None = the whole validation split), exactly as steps 12, 12b and 17d.
PHASEC_WANT = {"triviaqa": 3750, "hotpotqa": 7500, "commonsenseqa": None}
PILOT_WANT = 100                     # step 9 / 10: first 100 of n = 200

EXPECTED = {
    "llada": {"triviaqa": (3750, 2315), "hotpotqa": (7370, 5907),
              "commonsenseqa": (1197, 198)},
    "dream": {"triviaqa": (3742, 2089), "hotpotqa": (7323, 6026),
              "commonsenseqa": (1197, 246)},
}
NUMERIC = ("stable_top3", "cands_top3", "q_overlap", "copy_run")
BOOLEAN = ("truncated", "gold_ever", "gold_testable")
TABLE_COLUMNS = ("arm", "dataset", "qid", "correct", "mode", "int_untested",
                 *NUMERIC, *BOOLEAN)

# LLaDA's 60-item round, consensus of two blind passes (kappa 0.882), copied
# verbatim from step10d_fit_and_apply.py (also restated in steps 12 and 18d).
# "." is item #11, dropped there: the worksheet truncated its answer.
LLADA_HAND = ("L C C X C X C I X C . X X X C C I L C C I L L I L C C C C C "
              "L C L X X X X X X C C C I X X L C C C L L L X I X X X X L C").split()
DREAM_NOT_INDEPENDENT = {33}         # step 18d: circular for the matcher

PRECISION_FLOOR = 0.85
DREAM_HAND_INTERLEAVING_CI = (3.1, 21.5)   # % of wrong answers, step 18c

# Power, exactly as step 19a (and claude/sample-size-power-decision.md).
AUC_ASSUMED = 0.65
Z_SUM = 1.959964 + 0.841621
CLAIMED_EFFECT = 0.10

WORKERS = 32
PROGRESS_EVERY = 4000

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


def _bool(v: str):
    s = str(v).strip()
    if s == "True":
        return True
    if s == "False":
        return False
    return None


# ===========================================================================
#  LOCK 1 - the table and the rule module
# ===========================================================================

def load_table() -> list:
    if not TABLE_CSV.exists():
        say(f"    {TABLE_CSV.name} not found. Run step 19a first.")
        finish(1)
    with open(TABLE_CSV, encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in TABLE_COLUMNS if c not in (rd.fieldnames or [])]
        if missing:
            say(f"    {TABLE_CSV.name} lacks {missing}. No default is substituted.")
            finish(1)
        return list(rd)


def lock1(table: list):
    ok = True
    rows, keys = [], Counter()
    bad = Counter()
    for r in table:
        keys[(r["arm"], r["dataset"], r["qid"])] += 1
        correct = _bool(r["correct"])
        if correct is None:
            bad["unparseable 'correct'"] += 1
            continue
        if correct != (r["mode"] == "correct"):
            bad["correct <=> mode violations"] += 1
        row = dict(r)
        row["correct"] = correct
        if not correct:
            try:
                for c in NUMERIC:
                    row[c] = float(r[c]) if r[c] not in ("", "None", "nan") else float("nan")
            except ValueError:
                bad["unparseable measure"] += 1
                continue
            for c in BOOLEAN:
                row[c] = _bool(r[c])
                if row[c] is None:
                    bad[f"unparseable {c}"] += 1
        rows.append(row)
    say("    arm     dataset           rows  expected    wrong  expected")
    for arm in ARMS:
        for ds in DATASETS:
            sel = [x for x in rows if x["arm"] == arm and x["dataset"] == ds]
            got = (len(sel), sum(not x["correct"] for x in sel))
            good = got == EXPECTED[arm][ds]
            ok = ok and good
            say(f"    {arm:<7} {ds:<15} {got[0]:6d}  {EXPECTED[arm][ds][0]:8d}   "
                f"{got[1]:6d}  {EXPECTED[arm][ds][1]:8d}   "
                f"{'ok' if good else 'MISMATCH'}")
    bad["duplicate keys"] = sum(1 for v in keys.values() if v > 1)
    bad["unknown arm/dataset"] = sum(1 for r in rows if r["arm"] not in ARMS
                                     or r["dataset"] not in DATASETS)
    # classify() from the stored flags must give the stored mode.
    mism = 0
    for r in rows:
        if not r["correct"] and any(r[c] is None for c in BOOLEAN):
            continue
        if not r["correct"] and classify(r, r["arm"]) != r["mode"]:
            mism += 1
    bad["classify() != stored mode"] = mism
    for label in ("duplicate keys", "unparseable 'correct'",
                  "correct <=> mode violations", "unparseable measure",
                  "unparseable truncated", "unparseable gold_ever",
                  "unparseable gold_testable", "unknown arm/dataset",
                  "classify() != stored mode"):
        say(f"    {label:<34} {bad[label]:6d}")
        ok = ok and bad[label] == 0
    return ok, rows


# ===========================================================================
#  Records, tokenizers, trajectories
# ===========================================================================

def load_records(want: dict, n_factor: int = 2) -> dict:
    """(dataset, qid) -> gold aliases, rebuilt exactly as the labels were."""
    from src import data, data_quality
    out = {}
    for ds, w in want.items():
        recs = data.load_records(ds, n=None if w is None else w * n_factor,
                                 seed=config.SEED)
        kept, _e, _r = data_quality.clean_records(recs)
        chosen = kept if w is None else kept[:w]
        for rec in chosen:
            out[(ds, rec.qid)] = list(rec.gold_answers)
    return out


def load_tokenizers() -> dict:
    from transformers import AutoTokenizer
    return {arm: AutoTokenizer.from_pretrained(MODEL[arm], trust_remote_code=True)
            for arm in ARMS}


def _read_traj(path: Path):
    """Never raises: a failure is a status, counted and reported."""
    from src import logging_patch
    try:
        t = logging_patch.Trajectory.load(path)
        return "ok", (t.pred_ids, t.final_ids, int(t.eos_id), int(t.mask_id))
    except FileNotFoundError:
        return "missing", None
    except Exception as exc:                                # pragma: no cover
        return f"unreadable: {type(exc).__name__}", None


def gold_all_rules(texts: list, answer: str, golds: list) -> dict:
    """{rule: (gold_round, testable, final_match, text_at_round)} for M0..M3.

    gold_round   first round whose shadow guess matches (-1: none)
    final_match  the final answer itself matches under the same rule
    The interleaving flag is gold_round >= 0 AND NOT final_match (run 2).
    """
    out = {}
    for r in gm.RULES:
        tg = gm.targets(golds, r)
        gr = gm.first_round(texts, tg)
        out[r] = (gr, bool(tg), gm.answer_matches(answer, tg),
                  texts[gr] if gr >= 0 else "")
    return out


def held_and_dropped(entry) -> bool:
    """The run-2 interleaving flag for one (gold_round, testable, final_match,
    text) entry."""
    return entry[0] >= 0 and not entry[2]


# ===========================================================================
#  Hand labels
# ===========================================================================

def load_dream_consensus() -> dict:
    if not DREAM_CONSENSUS_CSV.exists():
        return {}
    out = {}
    with open(DREAM_CONSENSUS_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            lab = (r.get("consensus") or "").strip()
            if lab in ("L", "I", "C", "X") and r.get("qid"):
                out[r["qid"]] = (int(r["n"]), lab)
    return out


def load_llada_key() -> dict:
    out = {}
    if not LLADA_KEY_CSV.exists():
        return out
    with open(LLADA_KEY_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                out[int(r["n"])] = (r["dataset"], r["qid"])
            except (KeyError, TypeError, ValueError):
                continue
    return out


def load_llada_pilot_flags() -> dict:
    out = {}
    if not LLADA_PILOT_CSV.exists():
        return out
    with open(LLADA_PILOT_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[(r.get("dataset", ""), r.get("qid", ""))] = r
    return out


def score_matchers(items: list) -> dict:
    """items: [{consensus, fired: {rule: bool}, excluded: bool}]."""
    res = {}
    for r in gm.RULES:
        tp = fp = fn = x_fired = x_n = 0
        for it in items:
            if it["excluded"]:
                continue
            f = it["fired"][r]
            lab = it["consensus"]
            if lab == "X":
                x_n += 1
                x_fired += f
            elif lab == "I":
                tp += f
                fn += not f
            else:
                fp += f
        res[r] = dict(tp=tp, fp=fp, fn=fn, x_fired=x_fired, x_n=x_n,
                      precision=tp / (tp + fp) if tp + fp else float("nan"),
                      recall=tp / (tp + fn) if tp + fn else float("nan"))
    return res


# ===========================================================================
#  Power, as step 19a
# ===========================================================================

def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc * auc)
           + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)
    return math.sqrt(var)


def mde(n_a: int, n_b: int, n_neg: int, auc: float = AUC_ASSUMED) -> float:
    if min(n_a, n_b, n_neg) < 2:
        return float("nan")
    return Z_SUM * math.sqrt(hanley_mcneil_se(auc, n_a, n_neg) ** 2
                             + hanley_mcneil_se(auc, n_b, n_neg) ** 2)


# ===========================================================================
#  Main
# ===========================================================================

def relabel(rows: list, flags: dict, rule_name: str) -> dict:
    """{key: mode} for every wrong row under one matcher."""
    out = {}
    for r in rows:
        if r["correct"]:
            continue
        key = (r["arm"], r["dataset"], r["qid"])
        entry = flags[key][rule_name]
        rr = dict(r)
        rr["gold_ever"] = held_and_dropped(entry)
        rr["gold_testable"] = entry[1]
        out[key] = classify(rr, r["arm"])
    return out


def shares(rows: list, modes: dict, arm: str, datasets=DATASETS) -> Counter:
    return Counter(modes[(r["arm"], r["dataset"], r["qid"])] for r in rows
                   if not r["correct"] and r["arm"] == arm
                   and r["dataset"] in datasets)


def main() -> None:
    t0 = time.time()
    rule()
    say("  TRIAGE - Step 18f: repair gate 2 (the gold matcher)")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}")
    rule()
    say("")
    say("  Interleaving = the correct answer appeared in the shadow guess and was")
    say("  dropped. Four nested matchers decide 'appeared'; the hand labels and")
    say("  the criterion in this script's docstring pick one. No detector score")
    say("  is read.")
    say("")
    for r in gm.RULES:
        say(f"    {r}  {gm.RULE_TEXT[r]}")
    say("")

    # --- LOCK 1 --------------------------------------------------------------
    rule("-")
    say("  LOCK 1 - the table step 19a certified; classify() reproduces it")
    rule("-")
    ok1, rows = lock1(load_table())
    say(f"    {'PASS' if ok1 else 'FAIL'}")
    say("")
    if not ok1:
        rule()
        say("  LOCK 1 FAILED. Nothing read, nothing written.")
        rule()
        finish(1)

    # --- records and tokenizers ---------------------------------------------
    rule("-")
    say("  LOCK 2 - golds, trajectories, and M0 against the stored flags")
    rule("-")
    say("    rebuilding the Phase C records (golds)...")
    golds = load_records(PHASEC_WANT)
    say(f"    {len(golds):,} records")
    say("    loading the two tokenizers (no model)...")
    toks = load_tokenizers()
    wrong = [r for r in rows if not r["correct"]]
    no_rec = [r for r in wrong if (r["dataset"], r["qid"]) not in golds]
    say(f"    wrong answers {len(wrong):,}; without a record {len(no_rec)}")

    say(f"    reading {len(wrong):,} trajectories, {WORKERS} at a time...")
    paths = [ROOT[r["arm"]] / SUBDIR[r["arm"]][r["dataset"]] / f"{r['qid']}.npz"
             for r in wrong]
    flags, answers, status = {}, {}, Counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, (r, (st, payload)) in enumerate(zip(wrong, pool.map(_read_traj, paths)), 1):
            key = (r["arm"], r["dataset"], r["qid"])
            status[(r["arm"], st)] += 1
            if st == "ok" and (r["dataset"], r["qid"]) in golds:
                pred, final_ids, eos, mask = payload
                tok = toks[r["arm"]]
                texts = gm.shadow_texts(pred, eos, mask, tok)
                answers[key] = gm.final_answer(final_ids, tok)
                flags[key] = gold_all_rules(texts, answers[key],
                                            golds[(r["dataset"], r["qid"])])
            if i % PROGRESS_EVERY == 0:
                el = timedelta(seconds=int(time.time() - t0))
                say(f"    {i:6d} / {len(wrong)}   [{el}]")
    for arm in ARMS:
        n = sum(1 for r in wrong if r["arm"] == arm)
        say(f"    {arm:<6} {status[(arm, 'ok')]:6d} / {n} trajectories read")
        for (a, st), c in sorted(status.items()):
            if a == arm and st != "ok":
                say(f"             {c:6d}  {st}")
    ok2 = (not no_rec) and len(flags) == len(wrong)

    ever_bad = test_bad = 0
    examples = []
    for r in wrong:
        key = (r["arm"], r["dataset"], r["qid"])
        if key not in flags:
            continue
        gr, testable, _fm, _t = flags[key]["M0"]
        if (gr >= 0) != r["gold_ever"]:
            ever_bad += 1
            if len(examples) < 5:
                examples.append((key, "gold_ever", r["gold_ever"], gr >= 0))
        if testable != r["gold_testable"]:
            test_bad += 1
            if len(examples) < 5:
                examples.append((key, "gold_testable", r["gold_testable"], testable))
    say(f"    M0 reproduces stored gold_ever     : {len(flags) - ever_bad:6d} / {len(flags)}")
    say(f"    M0 reproduces stored gold_testable : {len(flags) - test_bad:6d} / {len(flags)}")
    m0_final = sum(1 for v in flags.values() if v["M0"][2])
    say(f"    wrong answers whose final text M0 matches (should be 0): {m0_final}")
    for key, col, stored, got in examples:
        say(f"      e.g. {key} {col}: stored {stored}, M0 {got}")
    ok2 = ok2 and ever_bad == 0 and test_bad == 0
    say(f"    {'PASS' if ok2 else 'FAIL'}")
    say("")
    if not ok2:
        rule()
        say("  LOCK 2 FAILED. The golds, tokenizers or trajectories here are not")
        say("  the ones the stored labels were built from, so no new matcher can")
        say("  be compared with the old one. Nothing written.")
        rule()
        finish(1)

    # --- LOCK 3: hand labels -------------------------------------------------
    rule("-")
    say("  LOCK 3 - the hand labels join, and M0 reproduces them on LLaDA's pilot")
    rule("-")
    items = []
    cons = load_dream_consensus()
    dream_wrong = {r["qid"]: r for r in wrong if r["arm"] == "dream"}
    joined_d = 0
    for qid, (n, lab) in sorted(cons.items(), key=lambda kv: kv[1][0]):
        r = dream_wrong.get(qid)
        if r is None:
            continue
        joined_d += 1
        key = ("dream", r["dataset"], qid)
        items.append(dict(arm="dream", n=n, dataset=r["dataset"], qid=qid,
                          consensus=lab, excluded=n in DREAM_NOT_INDEPENDENT,
                          rounds={k: v[0] for k, v in flags[key].items()},
                          testable={k: v[1] for k, v in flags[key].items()},
                          final={k: v[2] for k, v in flags[key].items()},
                          fired={k: held_and_dropped(v)
                                 for k, v in flags[key].items()}))
    say(f"    Dream: {joined_d} of {len(cons)} consensus items joined to a wrong answer")
    ok3 = len(cons) == 60 and joined_d == len(cons)

    key_map = load_llada_key()
    pilot_prev = load_llada_pilot_flags()
    hand_n = [i for i in range(1, 61) if LLADA_HAND[i - 1] in ("L", "I", "C", "X")]
    need = {key_map[i] for i in hand_n if i in key_map}
    pilot_golds = {}
    if need:
        say("    rebuilding LLaDA's pilot records (steps 9-10)...")
        pilot_golds = load_records({ds: PILOT_WANT for ds in DATASETS})
    joined_l = lock_l = not_stored = 0
    for i in hand_n:
        if i not in key_map:
            continue
        ds, qid = key_map[i]
        path = PILOT_DIR / f"{ds}_{qid}.npz"
        st, payload = _read_traj(path)
        g = pilot_golds.get((ds, qid))
        if st != "ok" or g is None:
            say(f"      LLaDA #{i}: {ds}/{qid} - trajectory {st}, record "
                f"{'ok' if g is not None else 'missing'}")
            continue
        pred, final_ids, eos, mask = payload
        fl = gold_all_rules(gm.shadow_texts(pred, eos, mask, toks["llada"]),
                            gm.final_answer(final_ids, toks["llada"]), g)
        joined_l += 1
        prev = pilot_prev.get((ds, qid), {})
        stored = _bool(prev.get("gold_ever", ""))
        if stored is None:
            not_stored += 1
        elif stored == (fl["M0"][0] >= 0):
            lock_l += 1
        else:
            say(f"      LLaDA #{i}: step 10 stored gold_ever={stored}, M0 says "
                f"{fl['M0'][0] >= 0}")
        items.append(dict(arm="llada", n=i, dataset=ds, qid=qid,
                          consensus=LLADA_HAND[i - 1], excluded=False,
                          rounds={k: v[0] for k, v in fl.items()},
                          testable={k: v[1] for k, v in fl.items()},
                          final={k: v[2] for k, v in fl.items()},
                          fired={k: held_and_dropped(v) for k, v in fl.items()}))
    say(f"    LLaDA: {joined_l} of {len(hand_n)} hand-labelled items read from the "
        f"pilot trajectories")
    say(f"    LLaDA: M0 reproduces step 10's stored gold_ever on {lock_l} of "
        f"{joined_l - not_stored} stored ({not_stored} items have no stored value)")
    ok3 = (ok3 and joined_l == len(hand_n)
           and lock_l == joined_l - not_stored and lock_l > 0)
    say(f"    {'PASS' if ok3 else 'FAIL'}")
    say("")
    if not ok3:
        rule()
        say("  LOCK 3 FAILED. The matchers cannot be scored against the hand")
        say("  labels they were meant to be scored against. Nothing written.")
        rule()
        finish(1)

    # --- the four matchers on the hand labels -----------------------------------
    rule("-")
    say("  THE MATCHERS ON THE HAND LABELS (consensus L / I / C; X reported apart)")
    rule("-")
    say("  A fire = gold held in some round AND absent from the final answer.")
    say("  On an I item it is a true interleaving; on an L or C item a false one.")
    say(f"  Dream #{min(DREAM_NOT_INDEPENDENT)} is excluded (circular - step 18d).")
    say("")
    per_arm = {arm: score_matchers([it for it in items if it["arm"] == arm])
               for arm in ARMS}
    pooled = score_matchers(items)
    say("    matcher  arm      I found   false fires   precision   recall   "
        "X fired")
    for r in gm.RULES:
        for arm, res in (("llada", per_arm["llada"]), ("dream", per_arm["dream"]),
                         ("POOLED", pooled)):
            m = res[r]
            say(f"    {r:<8} {arm:<7} {m['tp']:3d} / {m['tp'] + m['fn']:<3d}"
                f"      {m['fp']:3d}        {m['precision']:6.3f}    "
                f"{m['recall']:6.3f}   {m['x_fired']:2d} / {m['x_n']}")
        say("")
    say("    items whose verdict changes down the list (M0 -> M3):")
    for it in items:
        if len({it["fired"][r] for r in gm.RULES}) > 1:
            first = next(r for r in gm.RULES if it["fired"][r])
            say(f"      {it['arm']:<6} #{it['n']:<3d} {it['dataset']:<14} consensus "
                f"{it['consensus']}   first fires under {first}"
                f"{'   (excluded)' if it['excluded'] else ''}")
    say("")
    say("    items whose FINAL answer matches the gold (lenient-correct, never a")
    say("    fire):")
    for it in items:
        if any(it["final"][r] for r in gm.RULES):
            first = next(r for r in gm.RULES if it["final"][r])
            say(f"      {it['arm']:<6} #{it['n']:<3d} {it['dataset']:<14} consensus "
                f"{it['consensus']}   final answer matches from {first}")
    say("")

    # --- population effect of each matcher --------------------------------------
    rule("-")
    say("  EACH MATCHER ON EVERY WRONG ANSWER - mode shares (% of wrong answers)")
    rule("-")
    modes_by_rule = {r: relabel(rows, flags, r) for r in gm.RULES}
    pop = {}
    for arm in ARMS:
        n_wrong = sum(1 for r in wrong if r["arm"] == arm)
        say(f"  {arm.upper()}  ({n_wrong:,} wrong answers)")
        say("    matcher   locked_in  interleaving  inconsistent    echo  degenerate"
            "   untestable   lenient-correct")
        pop[arm] = {}
        for r in gm.RULES:
            c = shares(rows, modes_by_rule[r], arm)
            unt = sum(1 for x in wrong if x["arm"] == arm
                      and not flags[(x["arm"], x["dataset"], x["qid"])][r][1])
            pct = {m: 100 * c.get(m, 0) / n_wrong for m in MODES}
            lenient = sum(1 for x in wrong if x["arm"] == arm
                          and flags[(x["arm"], x["dataset"], x["qid"])][r][2])
            pop[arm][r] = dict(shares=pct, counts=dict(c),
                               untestable=100 * unt / n_wrong,
                               lenient_correct=lenient)
            say(f"    {r:<8} " + "  ".join(f"{pct[m]:10.1f}" for m in MODES)
                + f"   {100 * unt / n_wrong:9.1f}   {lenient:9d}")
        say("")

    # --- the criterion ------------------------------------------------------------
    rule("-")
    say("  THE CRITERION (declared in the docstring before the run)")
    rule("-")
    chosen, verdicts = "M0", {}
    for r in gm.RULES:
        prec = pooled[r]["precision"]
        d_int = pop["dream"][r]["shares"]["interleaving"]
        a = prec == prec and prec >= PRECISION_FLOOR
        b = DREAM_HAND_INTERLEAVING_CI[0] <= d_int <= DREAM_HAND_INTERLEAVING_CI[1]
        verdicts[r] = dict(precision=prec, precision_ok=a,
                           dream_interleaving=d_int, share_ok=b)
        say(f"    {r}   (a) pooled precision {prec:5.3f} "
            f"{'>=' if a else '< '} {PRECISION_FLOOR}   "
            f"(b) Dream interleaving {d_int:4.1f}% "
            f"{'inside' if b else 'OUTSIDE'} [{DREAM_HAND_INTERLEAVING_CI[0]}, "
            f"{DREAM_HAND_INTERLEAVING_CI[1]}]   -> {'eligible' if a and b else 'not eligible'}")
        if a and b:
            chosen = r                       # later rules are more permissive
    say("")
    say(f"    ADOPTED: {chosen} - {gm.RULE_TEXT[chosen]}")
    say("")

    # --- the relabelled table -------------------------------------------------------
    rule("-")
    say(f"  THE TABLE UNDER {chosen} - what moved")
    rule("-")
    final_modes = modes_by_rule[chosen]
    trans = {}
    for arm in ARMS:
        t = Counter((x["mode"], final_modes[(x["arm"], x["dataset"], x["qid"])])
                    for x in wrong if x["arm"] == arm)
        trans[arm] = {f"{a}->{b}": n for (a, b), n in t.items() if a != b}
        moved = sum(n for (a, b), n in t.items() if a != b)
        say(f"    {arm:<6} {moved:5d} wrong answers change mode")
        for (a, b), n in sorted(t.items(), key=lambda kv: -kv[1]):
            if a != b:
                say(f"             {a:>13} -> {b:<13} {n:5d}")
    say("")
    say("    examples - wrong answers that BECOME interleaving (seeded sample, to")
    say("    read by eye):")
    import random as _random
    pick = _random.Random(config.SEED)
    for arm in ARMS:
        new_int = [x for x in wrong if x["arm"] == arm and x["mode"] != "interleaving"
                   and final_modes[(x["arm"], x["dataset"], x["qid"])] == "interleaving"]
        for x in pick.sample(new_int, min(4, len(new_int))):
            key = (x["arm"], x["dataset"], x["qid"])
            gr, _t, _f, text = flags[key][chosen]
            gold = " | ".join(golds[(x["dataset"], x["qid"])][:2])
            say(f"      {arm:<6} {x['dataset']:<9} gold: {gold[:44]}")
            say(f"             round {gr:2d}: {text[:58]!r}")
            say(f"             final   : {answers[key][:58]!r}")
    lenient_rows = [x for x in wrong if flags[(x["arm"], x["dataset"], x["qid"])][chosen][2]]
    say("")
    say(f"    lenient-correct under {chosen}: {len(lenient_rows)} wrong answers whose final")
    say("    text matches the gold - flagged, never interleaving. Examples:")
    for x in pick.sample(lenient_rows, min(4, len(lenient_rows))):
        key = (x["arm"], x["dataset"], x["qid"])
        gold = " | ".join(golds[(x["dataset"], x["qid"])][:2])
        say(f"      {x['arm']:<6} gold: {gold[:44]}")
        say(f"             final: {answers[key][:60]!r}")
    say("")
    say("    primary datasets (TriviaQA + HotpotQA), counts for the per-mode table:")
    say("    arm     rows                 locked_in  interleaving  correct     MDE")
    power = {}
    for arm in ARMS:
        prim = [x for x in rows if x["arm"] == arm
                and x["dataset"] in PRIMARY_DATASETS]
        n_c = sum(1 for x in prim if x["correct"])
        for tag, table_modes in (("before (M0)", modes_by_rule["M0"]),
                                 (f"after ({chosen})", final_modes)):
            n_l = sum(1 for x in prim if not x["correct"]
                      and table_modes[(x["arm"], x["dataset"], x["qid"])] == "locked_in")
            n_i = sum(1 for x in prim if not x["correct"]
                      and table_modes[(x["arm"], x["dataset"], x["qid"])] == "interleaving")
            m = mde(n_l, n_i, n_c)
            power[f"{arm}|{tag}"] = dict(locked_in=n_l, interleaving=n_i,
                                         correct=n_c, mde=m)
            say(f"    {arm:<7} {tag:<20} {n_l:9d} {n_i:13d} {n_c:8d}   {m:.3f}")
    say("")

    # --- write ----------------------------------------------------------------------
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = ["arm", "dataset", "qid", "correct", "mode", "int_untested",
              *NUMERIC, "truncated", "gold_ever", "gold_testable", "gold_round",
              "gold_rule", "lenient_correct", "mode_v1", "gold_ever_v1",
              "gold_testable_v1"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for x in rows:
            key = (x["arm"], x["dataset"], x["qid"])
            out = {c: x.get(c, "") for c in ("arm", "dataset", "qid")}
            out["correct"] = x["correct"]
            for c in NUMERIC:
                out[c] = x.get(c, "")
            out["truncated"] = x.get("truncated", "")
            out["mode_v1"] = x["mode"]
            out["gold_ever_v1"] = x.get("gold_ever", "")
            out["gold_testable_v1"] = x.get("gold_testable", "")
            if x["correct"]:
                out.update(mode="correct", int_untested="", gold_ever="",
                           gold_testable="", gold_round="", gold_rule="",
                           lenient_correct="")
            else:
                entry = flags[key][chosen]
                out.update(mode=final_modes[key], int_untested=not entry[1],
                           gold_ever=held_and_dropped(entry),
                           gold_testable=entry[1], gold_round=entry[0],
                           gold_rule=chosen, lenient_correct=entry[2])
            w.writerow(out)
    with open(OUT_HAND, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "n", "dataset", "qid", "consensus", "excluded"]
                   + [f"round_{r}" for r in gm.RULES]
                   + [f"testable_{r}" for r in gm.RULES]
                   + [f"final_{r}" for r in gm.RULES]
                   + [f"fired_{r}" for r in gm.RULES])
        for it in items:
            w.writerow([it["arm"], it["n"], it["dataset"], it["qid"],
                        it["consensus"], it["excluded"]]
                       + [it["rounds"][r] for r in gm.RULES]
                       + [it["testable"][r] for r in gm.RULES]
                       + [it["final"][r] for r in gm.RULES]
                       + [it["fired"][r] for r in gm.RULES])
    OUT_JSON.write_text(json.dumps(dict(
        created=datetime.now().isoformat(timespec="seconds"),
        rules=gm.RULE_TEXT, criterion=dict(
            precision_floor=PRECISION_FLOOR,
            dream_interleaving_ci=DREAM_HAND_INTERLEAVING_CI,
            excluded_dream_items=sorted(DREAM_NOT_INDEPENDENT)),
        hand_eval=dict(per_arm=per_arm, pooled=pooled),
        population=pop, verdicts=verdicts, adopted=chosen,
        transitions=trans, power=power,
        m0_final_matches=m0_final, run=2,
        checks=dict(lock1=ok1, lock2=ok2, lock3=ok3)), indent=2),
        encoding="utf-8")
    say(f"  written: {OUT_CSV.name}, {OUT_HAND.name}, {OUT_JSON.name}")
    say("")
    rule()
    say(f"  STEP 18f COMPLETE. Gate 2 is {chosen}; every wrong answer relabelled.")
    say("")
    say("  Next: step 22c - out-of-fold scores for the TraceDet and DynHD")
    say("  rebuilds on every answer (5-fold cross-fitting).")
    rule()
    finish(0)


# ===========================================================================
#  Regression tests:  python scripts/step18f_gold_matcher.py --test
# ===========================================================================

def _test() -> None:
    import random
    ok = True

    def check(name, good):
        nonlocal ok
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  {name}")

    # The shipped matcher, restated from steps 12 / 17d, must equal M0.
    def old_round(texts, golds):
        usable = [g for g in golds if len(gm.normalise(g)) >= 4
                  and gm.normalise(g) not in gm.STOP_GOLDS]
        if not usable:
            return -1, False
        for i, t in enumerate(texts):
            a = gm.normalise(t)
            if a and any(re.search(r"\b" + re.escape(gm.normalise(g)) + r"\b", a)
                         for g in usable if gm.normalise(g)):
                return i, True
        return -1, True

    rng = random.Random(0)
    vocab = ["Paris", "London", "the", "New", "York", "City", "Makoto", "924",
             "yes", "no", "Denise", "Levertov", "A", "1,000", "(France)", "born",
             "July", "15", "1980", "O'Neil", "<|eot_id|>", "Chess", "Records"]
    bad = 0
    for _ in range(3000):
        golds = [" ".join(rng.choice(vocab) for _ in range(rng.randint(1, 3)))
                 for _ in range(rng.randint(0, 3))]
        texts = [" ".join(rng.choice(vocab) for _ in range(rng.randint(0, 6)))
                 for _ in range(rng.randint(1, 6))]
        r_old, t_old = old_round(texts, golds)
        tg = gm.targets(golds, "M0")
        bad += (gm.first_round(texts, tg), bool(tg)) != (r_old, t_old)
    check("M0 == the shipped matcher (3,000 random cases)", bad == 0)

    def fires(gold, text):
        return {r: gm.first_round([text], gm.targets([gold], r)) >= 0
                for r in gm.RULES}
    check("#33-like: core alias fires from M1",
          fires("Makoto, born July 15, 1980", "The answer is Makoto Kinaka")
          == dict(M0=False, M1=True, M2=True, M3=True))
    check("#48-like: a 3-digit number fires from M2",
          fires("924", "It was the Porsche 924") == dict(M0=False, M1=False,
                                                          M2=True, M3=True))
    check("#11-like: all words, any order, fires at M3 only",
          fires("Denise Levertov", "Denise wrote like Levertov")
          == dict(M0=False, M1=False, M2=False, M3=True))
    check("a 2-digit number stays untestable",
          gm.targets(["15"], "M3") == [])
    check("stop-answers stay untestable", gm.targets(["yes", "No"], "M3") == [])
    check("rules are nested: every M0 fire is an M3 fire",
          all(gm.first_round(t, gm.targets(g, "M3")) >= 0
              for g, t in ((["Paris"], ["Paris is big"]),
                           (["New York City"], ["new york city"]))))
    check("earliest round wins",
          gm.first_round(["nothing", "Paris", "Paris"],
                         gm.targets(["Paris"], "M0")) == 1)
    # classify() consequence: an L row whose gold now fires becomes I.
    row = dict(truncated=False, q_overlap=0.1, copy_run=1, stable_top3=0.9,
               cands_top3=1.0, gold_ever=True, gold_testable=True)
    check("gold_ever flips locked_in to interleaving",
          classify(row, "llada") == "interleaving"
          and classify(dict(row, gold_ever=False), "llada") == "locked_in")
    check("MDE formula = step 19a's at 1,406 / 264 / 2,898 -> 0.059",
          round(mde(1406, 264, 2898), 3) == 0.059)
    # Run 2: a gold present in the FINAL answer is not interleaving.
    gold = ["The Leonberger is a giant dog breed."]
    final = "The Leonberger is considered a giant dog breed."
    fl = gold_all_rules(["Leonberger dog", final, final], final, gold)
    check("#36-like: M3 matches the final answer -> lenient-correct, no fire",
          fl["M3"][2] and not held_and_dropped(fl["M3"])
          and not fl["M0"][2])
    fl = gold_all_rules(["Porsche 924", "Porsche 911"], "Porsche 911", ["924"])
    check("#48-like: held at round 0, dropped by the end -> a fire under M2",
          held_and_dropped(fl["M2"]) and not held_and_dropped(fl["M0"]))
    check("clean_answer cuts at the first control token",
          gm.clean_answer(" Paris<|eot_id|> junk") == "Paris")
    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        _test()
    else:
        main()