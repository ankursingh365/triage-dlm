#!/usr/bin/env python3
"""
Step 21c - DynHD, part 1: semantic-aware evidence, both arms
============================================================

    modal run modal_app.py::run_cpu --script step21c_dynhd_evidence.py

CPU only, a few minutes, free. Loads the two tokenizers from the model cache
(no model weights), reads all 24,579 trajectories, and writes DynHD's
evidence trajectory for every generation. Trains nothing and reads no label
beyond the table LOCK.

Why DynHD is built in two steps
-------------------------------
DynHD (arXiv 2603.16459) released no code. Its first module is a rule-based
token filter followed by three statistics per denoising step; its second is a
learned reference generator and detector. The filter is where a paper-only
rebuild has the most room to go wrong silently - the paper names five kinds
of token to drop but gives no rule for any of them - so it gets its own step,
its own checks, and an output that can be inspected before anything is
trained on it. Step 21d trains on what this step writes.

Every rule is fixed in `src/dynhd.py`'s docstring before this script ran.

THE LOCKS - nothing is written unless all pass
==============================================
  LOCK 1  step19c_features.csv is the table step 19a certified
  LOCK 2  the filter behaves on probes whose answer is not in doubt, for both
          tokenizers: " the" and " of" are stopwords, "," punctuation,
          "\\n" blank, " Answer" boilerplate, " Paris" and " A" content, and
          the trajectories' own EOS and mask ids are special
  LOCK 3  every trajectory: present, its arm's decoder, rebuilds its own
          final answer (so the committed tokens the filter reads are the
          ones the model output), and carries the arm's single EOS and mask
          id

WHAT IS PRINTED - no label split anywhere
=========================================
Vocabulary composition per tokenizer; per arm and dataset, how many
positions survive the filter at rounds 0 / 16 / 32 / 48 / 63, how often a
step has none (a_t = 0), and the mean of each statistic. Nothing is broken
down by correct / wrong: the filter must not be chosen by what separates.

OUTPUTS
=======
  outputs/tables/step21c_dynhd_evidence.npz   keys, question text, the
                                              (64 x 3) evidence per row,
                                              filtered and unfiltered, and
                                              the kept-position counts
  outputs/tables/step21c_dynhd_evidence.json  the checks and summaries
  outputs/step21c_dynhd_evidence.txt          this report

Regression tests (no data, no tokenizer download):
    python scripts/step21c_dynhd_evidence.py --test
"""

import csv
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from src import config, dynhd, logging_patch
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is src/dynhd.py saved next to src/config.py?")
    sys.exit(1)

FEATURES_CSV = config.TAB_DIR / "step19c_features.csv"
OUT_NPZ = config.TAB_DIR / "step21c_dynhd_evidence.npz"
OUT_JSON = config.TAB_DIR / "step21c_dynhd_evidence.json"
REPORT_PATH = config.OUT_DIR / "step21c_dynhd_evidence.txt"

ROOT = {"llada": config.TRAJ_DIR / "phasec" / config.RUN_TAG,
        "dream": (config.TRAJ_DIR / "phasec_dream"
                  / f"dream_g{config.GEN_LENGTH}s{config.DENOISING_STEPS}_origin")}
SUBDIR = {"llada": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa_brief"},
          "dream": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa"}}
DECODER = {"llada": (64, 64, 32), "dream": (64, 64, 64)}
MODEL_ID = {"llada": config.MODEL_LLADA, "dream": config.MODEL_DREAM}
WORKERS = 32

ARMS = ("llada", "dream")
DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")
EXPECTED = {
    "llada": {"triviaqa": (3750, 2315), "hotpotqa": (7370, 5907),
              "commonsenseqa": (1197, 198)},
    "dream": {"triviaqa": (3742, 2089), "hotpotqa": (7323, 6026),
              "commonsenseqa": (1197, 246)},
}
PROBES = ((" the", dynhd.STOP), (" of", dynhd.STOP), (",", dynhd.PUNCT),
          ("\n", dynhd.BLANK), (" Answer", dynhd.BOILER),
          (" Paris", dynhd.CONTENT), (" A", dynhd.CONTENT))
REPORT_ROUNDS = (0, 16, 32, 48, 63)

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


def load_table() -> list:
    if not FEATURES_CSV.exists():
        say(f"  {FEATURES_CSV.name} not found. Run step 19c first.")
        finish(1)
    with open(FEATURES_CSV, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        need = ("arm", "dataset", "qid", "correct")
        missing = [c for c in need if c not in (reader.fieldnames or [])]
        if missing:
            say(f"  {FEATURES_CSV.name} lacks {missing}.")
            finish(1)
        return list(reader)


def process(job: dict):
    """(job, status, payload). Never raises."""
    arm = job["arm"]
    path = ROOT[arm] / SUBDIR[arm][job["dataset"]] / f"{job['qid']}.npz"
    if not path.exists():
        return job, "missing", None
    try:
        traj = logging_patch.Trajectory.load(path)
    except Exception as exc:                                 # pragma: no cover
        return job, f"unreadable: {type(exc).__name__}", None
    got = (int(traj.gen_length), int(traj.steps), int(traj.block_length))
    if got != DECODER[arm]:
        return job, f"decoder {got}", None
    if not np.array_equal(traj.reconstruct_final(), traj.final_ids):
        return job, "reconstruction", None
    tokens = dynhd.state_tokens(traj.pred_ids, traj.mask_state,
                                traj.committed_ids())
    return job, "ok", dict(tokens=tokens, entropy=traj.entropy,
                           eos=int(traj.eos_id), mask=int(traj.mask_id),
                           question=str(traj.question))


def main() -> None:
    rule()
    say("  TRIAGE - Step 21c: DynHD part 1 - semantic-aware evidence")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}")
    rule()
    say("")
    say("  a_t = [mean, max, mean of top-3] of the entropies at positions whose")
    say("  token survives DynHD's filter (special / blank / punctuation /")
    say("  stopword / boilerplate / word fragment). Rules: src/dynhd.py.")
    say("")

    # --- LOCK 1 -------------------------------------------------------------
    rule("-")
    say("  LOCK 1 - the table is the one step 19a certified")
    rule("-")
    table = load_table()
    rows, keys = [], Counter()
    for r in table:
        keys[(r["arm"], r["dataset"], r["qid"])] += 1
        rows.append(dict(arm=r["arm"], dataset=r["dataset"], qid=r["qid"],
                         wrong=r["correct"].strip() == "False"))
    ok1 = all(v == 1 for v in keys.values())
    for arm in ARMS:
        for ds in DATASETS:
            sel = [x for x in rows if x["arm"] == arm and x["dataset"] == ds]
            got = (len(sel), sum(x["wrong"] for x in sel))
            good = got == EXPECTED[arm][ds]
            ok1 = ok1 and good
            say(f"    {arm:<6} {ds:<15} rows {got[0]:6d}  wrong {got[1]:6d}   "
                f"{'ok' if good else 'MISMATCH'}")
    say(f"    {'PASS' if ok1 else 'FAIL'}")
    say("")
    if not ok1:
        finish(1)

    # --- read every trajectory (ids needed before the tables are built) --------
    say(f"  reading {len(rows)} trajectories, {WORKERS} at a time...")
    results = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, res in enumerate(pool.map(process, rows), 1):
            results.append(res)
            if i % 5000 == 0:
                say(f"    {i:6d} / {len(rows)}")
    say("")

    # --- LOCK 3 (files) is checked before LOCK 2 needs the ids ------------------
    rule("-")
    say("  LOCK 3 - every trajectory present, on its decoder, rebuilding its")
    say("           answer, with one EOS id and one mask id per arm")
    rule("-")
    status = Counter((j["arm"], s) for j, s, _p in results)
    ids = {arm: Counter() for arm in ARMS}
    for j, s, p in results:
        if s == "ok":
            ids[j["arm"]][(p["eos"], p["mask"])] += 1
    ok3 = True
    for arm in ARMS:
        n = sum(1 for x in rows if x["arm"] == arm)
        say(f"    {arm:<6} {status[(arm, 'ok')]:6d} / {n} ok;  (eos, mask) ids "
            f"{dict(ids[arm])}")
        ok3 = ok3 and status[(arm, "ok")] == n and len(ids[arm]) == 1
        for (a, s), c in sorted(status.items()):
            if a == arm and s != "ok":
                say(f"             {c:6d}  {s}")
    say(f"    {'PASS' if ok3 else 'FAIL'}")
    say("")
    if not ok3:
        finish(1)

    # --- tokenizers and LOCK 2 -------------------------------------------------------
    from transformers import AutoTokenizer                  # lazy: --test needs none
    rule("-")
    say("  LOCK 2 - the filter on probes whose answer is not in doubt")
    rule("-")
    tables, ok2, composition = {}, True, {}
    for arm in ARMS:
        eos, mask = next(iter(ids[arm]))
        tok = AutoTokenizer.from_pretrained(MODEL_ID[arm], trust_remote_code=True)
        tables[arm] = dynhd.build_token_table(tok, extra_special=(eos, mask))
        comp = Counter(int(c) for c in tables[arm].category)
        composition[arm] = {dynhd.CATEGORIES[c]: n for c, n in sorted(comp.items())}
        say(f"    {arm}: {MODEL_ID[arm]}  vocabulary {tables[arm].size}")
        say("      " + ", ".join(f"{k} {v}" for k, v in composition[arm].items()))
        for text, want in PROBES:
            first = tok.encode(text, add_special_tokens=False)[0]
            got = int(tables[arm].category[first])
            good = got == want
            ok2 = ok2 and good
            say(f"      {text!r:<10} -> id {first:<7} {dynhd.CATEGORIES[got]:<12}"
                f"{'ok' if good else 'WANT ' + dynhd.CATEGORIES[want]}")
        for name, i in (("eos", eos), ("mask", mask)):
            cat = (int(tables[arm].category[i]) if i < tables[arm].size
                   else dynhd.SPECIAL)
            good = cat == dynhd.SPECIAL
            ok2 = ok2 and good
            say(f"      {name} id {i:<9} {dynhd.CATEGORIES[cat]:<12}"
                f"{'ok' if good else 'WANT special'}")
    say(f"    {'PASS' if ok2 else 'FAIL'}")
    say("")
    if not ok2:
        rule()
        say("  LOCK 2 FAILED. The filter misclassifies an obvious token; nothing")
        say("  is written.")
        rule()
        finish(1)

    # --- evidence -----------------------------------------------------------------------
    n_rows = len(results)
    a_f = np.zeros((n_rows, 64, 3), dtype=np.float32)
    a_u = np.zeros((n_rows, 64, 3), dtype=np.float32)
    kept = np.zeros((n_rows, 64), dtype=np.int16)
    arms, dsets, qids, questions = [], [], [], []
    all_pos = np.ones((64, 64), dtype=bool)
    for n, (j, _s, p) in enumerate(results):
        keep = dynhd.keep_mask(p["tokens"], tables[j["arm"]], p["eos"], p["mask"])
        ev, cnt = dynhd.evidence(p["entropy"], keep)
        a_f[n], kept[n] = ev, cnt
        a_u[n] = dynhd.evidence(p["entropy"], all_pos)[0]
        arms.append(j["arm"])
        dsets.append(j["dataset"])
        qids.append(j["qid"])
        questions.append(p["question"])

    rule("-")
    say("  SUMMARY - no label split")
    rule("-")
    say("    arm    dataset          kept positions at round " +
        " / ".join(str(r) for r in REPORT_ROUNDS) + "   empty steps")
    summary = {}
    arms_a, dsets_a = np.array(arms), np.array(dsets)
    for arm in ARMS:
        for ds in DATASETS:
            m = (arms_a == arm) & (dsets_a == ds)
            k = kept[m].astype(float)
            empty = float((k == 0).mean())
            means = [float(k[:, r].mean()) for r in REPORT_ROUNDS]
            stats = a_f[m].mean(axis=(0, 1)).tolist()
            summary[f"{arm}/{ds}"] = dict(kept_mean_at_rounds=means,
                                          empty_step_share=empty,
                                          mean_a=[float(v) for v in stats])
            say(f"    {arm:<6} {ds:<15} " + " / ".join(f"{v:4.1f}" for v in means)
                + f"        {empty:6.1%}")
    say("")
    say("    mean of each statistic over all steps (mu_avg, s_max, mu_top3):")
    for arm in ARMS:
        for ds in DATASETS:
            v = summary[f"{arm}/{ds}"]["mean_a"]
            say(f"      {arm:<6} {ds:<15} {v[0]:.3f}  {v[1]:.3f}  {v[2]:.3f}")
    say("")

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, arm=np.array(arms), dataset=np.array(dsets),
                        qid=np.array(qids), question=np.array(questions),
                        a_filtered=a_f, a_unfiltered=a_u, kept=kept)
    OUT_JSON.write_text(json.dumps(dict(
        created=datetime.now().isoformat(timespec="seconds"),
        k=dynhd.K_TOP, locks=dict(table=ok1, probes=ok2, files=ok3),
        vocabulary=composition, summary=summary), indent=2), encoding="utf-8")
    say(f"  written: {OUT_NPZ.name} ({n_rows} rows), {OUT_JSON.name}")
    say("")
    rule()
    say("  STEP 21c COMPLETE. DynHD's evidence exists for every row; nothing")
    say("  has been trained or scored.")
    say("")
    say("  Next: step 21d - DynHD's reference generator and detector, under")
    say("  DynHD's own protocol, checked against its published numbers.")
    rule()
    finish(0)


# ===========================================================================
#  Regression tests:  python scripts/step21c_dynhd_evidence.py --test
# ===========================================================================

class _FakeTokenizer:
    """A 12-entry byte-BPE-like vocabulary, enough to exercise every rule."""
    VOCAB = ["<|endoftext|>", "\u0120the", "\u0120Pa", "ris", ",", "\u010a",
             "\u0120Answer", "\u0120A", "\u0120of", "\u0120Napoleon", "ing",
             "<|mdm_mask|>"]
    TEXT = ["<|endoftext|>", " the", " Pa", "ris", ",", "\n", " Answer", " A",
            " of", " Napoleon", "ing", "<|mdm_mask|>"]
    all_special_ids = [0]

    def __len__(self):
        return len(self.VOCAB)

    def convert_ids_to_tokens(self, ids):
        return [self.VOCAB[i] for i in ids]

    def decode(self, ids):
        return "".join(self.TEXT[i] for i in ids)


def _test() -> None:
    ok = True

    def check(name, got, want, tol=1e-9):
        nonlocal ok
        if isinstance(want, float):
            good = abs(got - want) <= tol
        else:
            good = got == want
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  {name}: {got!r} (want {want!r})")

    tok = _FakeTokenizer()
    t = dynhd.build_token_table(tok, extra_special=(11,))
    cats = [dynhd.CATEGORIES[c] for c in t.category]
    check("categories", cats, ["special", "stopword", "content", "content",
                               "punctuation", "blank", "boilerplate", "content",
                               "stopword", "content", "content", "special"])
    check("word starts", t.word_start.tolist(),
          [False, True, True, False, False, True, True, True, True, True,
           False, False])

    # One step: " Pa" "ris" "," " Napoleon" "ing" " the" EOS -> keep " Pa" and
    # " Napoleon" only ("ris" and "ing" continue a word; "," is punctuation;
    # " the" a stopword; EOS special).
    toks = np.array([[2, 3, 4, 9, 10, 1, 0]])
    keep = dynhd.keep_mask(toks, t, eos_id=0, mask_id=11)
    check("keep mask", keep[0].tolist(),
          [True, False, False, True, False, False, False])
    # A fragment at position 0 has nothing to continue - kept.
    check("leading piece without a space is kept",
          dynhd.keep_mask(np.array([[3, 1]]), t, 0, 11)[0].tolist(), [True, False])
    # A continuation after punctuation is a new word, not a fragment.
    check("after punctuation a piece starts a word",
          dynhd.keep_mask(np.array([[4, 3]]), t, 0, 11)[0].tolist(), [False, True])
    # Unknown ids are special.
    check("ids beyond the vocabulary are dropped",
          dynhd.keep_mask(np.array([[999, 2]]), t, 0, 11)[0].tolist(), [False, True])

    # State tokens: masked -> current guess; revealed -> committed.
    pred = np.array([[5, 6], [7, 8]])
    ms = np.array([[1, 1], [0, 1]])
    com = np.array([[99, 99], [5, 99]])
    check("state tokens", dynhd.state_tokens(pred, ms, com).tolist(),
          [[5, 6], [5, 8]])

    # Evidence by hand.
    ent = np.array([[1.0, 4.0, 2.0, 3.0],
                    [9.0, 9.0, 9.0, 9.0],
                    [0.5, 0.0, 0.0, 0.0]])
    kp = np.array([[True, True, True, True],
                   [False, False, False, False],
                   [True, False, False, False]])
    a, n = dynhd.evidence(ent, kp, k=3)
    check("kept counts", n.tolist(), [4, 0, 1])
    check("mean", float(a[0, 0]), 2.5)
    check("max", float(a[0, 1]), 4.0)
    check("top-3 mean", float(a[0, 2]), 3.0)
    check("empty step is zeros", a[1].tolist(), [0.0, 0.0, 0.0])
    check("top-k with fewer than k kept uses all", float(a[2, 2]), 0.5)

    print("\n  " + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        _test()
    main()
