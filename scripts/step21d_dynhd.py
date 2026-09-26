#!/usr/bin/env python3
"""
Step 21d - DynHD part 2: reference generator + detector, under DynHD's protocol
===============================================================================

    modal run modal_app.py::run_cpu --script step21d_dynhd.py

CPU only (PyTorch + scikit-learn), about 20-40 minutes, free. Reads the table,
step 21a's TRE scores and step 21c's evidence file; reads no trajectory.
Writes no per-question score (see "What this step does not do").

What is being tested
--------------------
`src/dynhd_model.py` rebuilds DynHD's learned half from the paper - no code
was released - on top of the evidence step 21c built, and lists every choice
the paper left open. As at step 21b, a rebuild is only as trustworthy as its
agreement with the original under the original's conditions, so the run
follows DynHD's own protocol: "1,400 samples for training, 300 for
validation, and 300 for testing" per dataset (CommonsenseQA has 1,197 rows,
so the same 70 / 15 / 15 proportions), one model per model x dataset,
repeated over R = 10 independent draws. The validation split does what the
paper uses it for - it stops training - and nothing else.

What this step does not do
--------------------------
Score every question. The per-failure-mode table needs a protocol that
scores every wrong answer, which is question 3 for the guide meeting.

THE GATE - declared before computation
======================================
One draw = one DynHD experiment = the unweighted 3-dataset mean of its test
AUROCs. DynHD's published LLaDA figure at L = 64, Table 1: (86.1 + 85.3 +
81.3) / 3 = 84.23. With mean m and SD s over our R draws:

    95% prediction interval  m +/- t(0.975, R-1) * s * sqrt(1 + 1/R)

  CONSISTENT      84.23 inside it.
  NOT CONSISTENT  outside. Nothing is tuned toward the anchor; the gap and the
                  decision go to the guide meeting.

Known differences, all pulling DynHD's number UP relative to ours if anything:
its hyperparameters were searched on its validation split (Table 4); its
labels come from GPT-4o-mini; its generations are its own.

DESCRIPTIVE - reported, not gated
=================================
  * "w/o Token Filtering" (DynHD's own ablation: the same pipeline on the
    unfiltered evidence) against its published 76.1 (73.6 / 78.1 / 76.6,
    Table 3 as extracted - the extraction disagrees with Table 1 on DynHD's
    CSQA columns, so treat Table 3 figures as unverified)
  * Dream against DynHD's published Dream L = 64 mean, 84.87
  * the training-free baselines on the SAME test rows: Ave Entropy (P, C)
    and TRE
  * training diagnostics: epochs kept per stage, where the attention peaks,
    and how concentrated it is (mean of the per-row maximum weight; 1/64 =
    0.016 is uniform)

THE LOCKS - nothing is trained unless all pass
==============================================
  LOCK 1  step19c_features.csv is the table step 19a certified
  LOCK 2  step21a_tre_scores.csv covers exactly the table's rows and labels
  LOCK 3  step21c's evidence file covers exactly the table's rows, arrays of
          shape (64, 3), all finite, every question text non-empty

OUTPUTS
=======
  outputs/tables/step21d_dynhd.json    every draw, every method, the gate
  outputs/step21d_dynhd.txt            this report

Regression tests (no data needed):  python scripts/step21d_dynhd.py --test
"""

import csv
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from src import config
    from src import dynhd_model
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is src/dynhd_model.py saved next to src/config.py?")
    sys.exit(1)

import torch                                                # noqa: E402

FEATURES_CSV = config.TAB_DIR / "step19c_features.csv"
TRE_CSV = config.TAB_DIR / "step21a_tre_scores.csv"
EVIDENCE_NPZ = config.TAB_DIR / "step21c_dynhd_evidence.npz"
OUT_JSON = config.TAB_DIR / "step21d_dynhd.json"
REPORT_PATH = config.OUT_DIR / "step21d_dynhd.txt"

ARMS = ("llada", "dream")
DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")
EXPECTED = {
    "llada": {"triviaqa": (3750, 2315), "hotpotqa": (7370, 5907),
              "commonsenseqa": (1197, 198)},
    "dream": {"triviaqa": (3742, 2089), "hotpotqa": (7323, 6026),
              "commonsenseqa": (1197, 246)},
}
# DynHD Table 1 (arXiv 2603.16459 v1), L = 64 columns, AUROC %.
PUBLISHED_L64 = {
    "llada": {"dynhd": {"triviaqa": 86.1, "hotpotqa": 85.3, "commonsenseqa": 81.3},
              "unfiltered": {"triviaqa": 73.6, "hotpotqa": 78.1, "commonsenseqa": 76.6}},
    "dream": {"dynhd": {"triviaqa": 84.4, "hotpotqa": 85.6, "commonsenseqa": 84.6}},
}
POOL, FRAC_TRAIN, FRAC_VAL = 2000, 0.70, 0.15     # 1,400 / 300 / 300
R_DRAWS = 10
T_975 = {9: 2.2621571627982}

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
#  Statistics and splits
# ===========================================================================

def auroc(pos, neg) -> float:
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
    x = np.asarray(x, dtype=float)
    r = x.size
    m, s = float(x.mean()), float(x.std(ddof=1))
    half = T_975[r - 1] * s * math.sqrt(1 + 1 / r)
    return m, s, m - half, m + half


def split_sizes(n_rows: int) -> tuple:
    """DynHD's 1,400 / 300 / 300 from a pool of 2,000; the same proportions
    when a dataset has fewer rows."""
    pool = min(n_rows, POOL)
    n_tr = int(round(FRAC_TRAIN * pool))
    n_va = int(round(FRAC_VAL * pool))
    return n_tr, n_va, pool - n_tr - n_va


def draw(n_rows: int, wrong: np.ndarray, seed_parts: tuple):
    """(train, val, test) indices, deterministic. Every split needs both
    classes, and train and validation need at least two factual rows for the
    reference generator; a draw that fails is redrawn and counted."""
    n_tr, n_va, n_te = split_sizes(n_rows)
    redraws = 0
    while True:
        rng = np.random.default_rng(list(seed_parts) + [redraws])
        idx = rng.permutation(n_rows)[:n_tr + n_va + n_te]
        tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
        good = all(0 < wrong[s].sum() < s.size for s in (tr, va, te))
        good = good and (~wrong[tr]).sum() >= 2 and (~wrong[va]).sum() >= 2
        if good:
            return tr, va, te, redraws
        redraws += 1


# ===========================================================================
#  Inputs
# ===========================================================================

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


def main() -> None:
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t0 = time.time()
    rule()
    say("  TRIAGE - Step 21d: DynHD part 2 - reference generator + detector")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}   torch {torch.__version__}, "
        f"{torch.get_num_threads()} threads")
    rule()
    say("")
    say("  No code was released; src/dynhd_model.py rebuilds it from the paper.")
    say(f"  Protocol: 1,400 / 300 / 300 per dataset (CSQA 70/15/15), {R_DRAWS}")
    say("  draws. Gate declared in the docstring before any model was trained.")
    say("")

    # --- LOCK 1 -----------------------------------------------------------------
    rule("-")
    say("  LOCK 1 - the table is the one step 19a certified")
    rule("-")
    rows = {}
    ok1 = True
    for r in load_csv(FEATURES_CSV, ("arm", "dataset", "qid", "correct",
                                     "e_all_rounds", "e_content_all_rounds")):
        key = (r["arm"], r["dataset"], r["qid"])
        c = r["correct"].strip()
        if key in rows or c not in ("True", "False"):
            ok1 = False
            continue
        rows[key] = dict(wrong=c == "False", p=float(r["e_all_rounds"]),
                         c=float(r["e_content_all_rounds"]))
    for arm in ARMS:
        for ds in DATASETS:
            sel = [v for k, v in rows.items() if k[0] == arm and k[1] == ds]
            got = (len(sel), sum(v["wrong"] for v in sel))
            good = got == EXPECTED[arm][ds]
            ok1 = ok1 and good
            say(f"    {arm:<6} {ds:<15} rows {got[0]:6d}  wrong {got[1]:6d}   "
                f"{'ok' if good else 'MISMATCH'}")
    say(f"    {'PASS' if ok1 else 'FAIL'}")
    say("")

    # --- LOCK 2 -----------------------------------------------------------------
    rule("-")
    say("  LOCK 2 - step 21a's TRE scores cover exactly the table's rows")
    rule("-")
    seen, bad = set(), 0
    for r in load_csv(TRE_CSV, ("arm", "dataset", "qid", "correct", "tre")):
        key = (r["arm"], r["dataset"], r["qid"])
        v = rows.get(key)
        if v is None or key in seen or (r["correct"] == "True") == v["wrong"]:
            bad += 1
            continue
        seen.add(key)
        v["tre"] = float(r["tre"])
    ok2 = bad == 0 and len(seen) == len(rows)
    say(f"    {len(seen)} of {len(rows)} matched, {bad} mismatched   "
        f"{'PASS' if ok2 else 'FAIL'}")
    say("")

    # --- LOCK 3 -----------------------------------------------------------------
    rule("-")
    say("  LOCK 3 - step 21c's evidence covers exactly the table's rows")
    rule("-")
    if not EVIDENCE_NPZ.exists():
        say(f"    {EVIDENCE_NPZ.name} not found. Run step 21c first.")
        finish(1)
    z = np.load(EVIDENCE_NPZ, allow_pickle=False)
    keys = list(zip(z["arm"].tolist(), z["dataset"].tolist(), z["qid"].tolist()))
    a_f, a_u, questions = z["a_filtered"], z["a_unfiltered"], z["question"].tolist()
    ok3 = (len(keys) == len(set(keys)) == len(rows) and set(keys) == set(rows)
           and a_f.shape == a_u.shape == (len(keys), 64, 3)
           and bool(np.isfinite(a_f).all() and np.isfinite(a_u).all())
           and all(q.strip() for q in questions))
    for n, key in enumerate(keys):
        if key in rows:
            rows[key].update(af=a_f[n], au=a_u[n], question=questions[n])
    say(f"    {len(keys)} rows, shapes {a_f.shape} / {a_u.shape}, all finite, "
        f"questions present   {'PASS' if ok3 else 'FAIL'}")
    say("")
    if not (ok1 and ok2 and ok3):
        rule()
        say("  A LOCK FAILED. Nothing trained.")
        rule()
        finish(1)

    # --- the draws -----------------------------------------------------------------
    rule("-")
    say(f"  DYNHD PROTOCOL - {R_DRAWS} draws x 3 datasets x 2 arms; DynHD and its")
    say("  'w/o Token Filtering' ablation on each draw; AUROC on the test rows")
    rule("-")
    methods = ("dynhd", "unfiltered", "ave_p", "ave_c", "tre")
    results = {}
    for ai, arm in enumerate(ARMS):
        results[arm] = {}
        for di, ds in enumerate(DATASETS):
            sel = sorted(((k, v) for k, v in rows.items() if k[0] == arm and k[1] == ds),
                         key=lambda kv: kv[0][2])
            wrong = np.array([v["wrong"] for _k, v in sel])
            AF = np.stack([v["af"] for _k, v in sel])
            AU = np.stack([v["au"] for _k, v in sel])
            text = [v["question"] for _k, v in sel]
            per = {m: [] for m in methods}
            diag, redraws = [], 0
            for r in range(R_DRAWS):
                tr, va, te, rd = draw(len(sel), wrong, (config.SEED, ai, di, r))
                redraws += rd
                seed = config.SEED + 1000 * ai + 100 * di + r
                tx = lambda idx: [text[i] for i in idx]      # noqa: E731
                for m, A in (("dynhd", AF), ("unfiltered", AU)):
                    s, info = dynhd_model.fit_predict(
                        A[tr], wrong[tr], tx(tr), A[va], wrong[va], tx(va),
                        A[te], tx(te), seed=seed)
                    per[m].append(auroc_of(s, wrong[te]))
                    if m == "dynhd":
                        diag.append(info)
                for m, key in (("ave_p", "p"), ("ave_c", "c"), ("tre", "tre")):
                    per[m].append(auroc_of([sel[i][1][key] for i in te], wrong[te]))
            results[arm][ds] = dict(
                per_draw=per, redraws=redraws, sizes=split_sizes(len(sel)),
                epochs_reference=float(np.mean([d["epochs_reference"] for d in diag])),
                epochs_detector=float(np.mean([d["epochs_detector"] for d in diag])),
                attention_peak_step=float(np.mean([d["attention_peak_step"] for d in diag])),
                attention_max=float(np.mean([d["attention_max"] for d in diag])))
            rr = results[arm][ds]
            say(f"    {arm:<6} {ds:<14} DynHD {np.mean(per['dynhd']):5.1f} +/- "
                f"{np.std(per['dynhd'], ddof=1):4.1f}  unfiltered "
                f"{np.mean(per['unfiltered']):5.1f}  TRE {np.mean(per['tre']):5.1f}"
                f"  ep {rr['epochs_reference']:3.0f}/{rr['epochs_detector']:3.0f}"
                f"  ({time.time() - t0:5.0f} s)")
    say("")

    # --- summaries and the gate ----------------------------------------------------------
    report = {}
    for arm in ARMS:
        exp = {m: np.mean([results[arm][ds]["per_draw"][m] for ds in DATASETS], axis=0)
               for m in methods}
        rule("-")
        say(f"  {arm.upper()} - one experiment = the 3-dataset mean of one draw")
        rule("-")
        say("    method           mean    sd   95% PI for one experiment   "
            "published   inside")
        report[arm] = {}
        for m, label in (("dynhd", "DynHD"), ("unfiltered", "w/o filtering")):
            mu, sd, lo, hi = prediction_interval(exp[m])
            entry = dict(mean=mu, sd=sd, pi95=[lo, hi],
                         per_draw=[float(v) for v in exp[m]])
            pub = PUBLISHED_L64[arm].get(m)
            if pub:
                pv = sum(pub.values()) / 3
                entry.update(published=pv, inside=lo <= pv <= hi)
                say(f"    {label:<14} {mu:6.1f} {sd:5.1f}   [{lo:5.1f}, {hi:5.1f}]"
                    f"               {pv:5.1f}      {'yes' if entry['inside'] else 'NO'}")
            else:
                say(f"    {label:<14} {mu:6.1f} {sd:5.1f}   [{lo:5.1f}, {hi:5.1f}]"
                    f"                   -")
            report[arm][m] = entry
        for m, label in (("ave_p", "Ave Entropy P"), ("ave_c", "Ave Entropy C"),
                         ("tre", "TRE")):
            mu, sd = float(np.mean(exp[m])), float(np.std(exp[m], ddof=1))
            report[arm][m] = dict(mean=mu, sd=sd, per_draw=[float(v) for v in exp[m]])
            say(f"    {label:<14} {mu:6.1f} {sd:5.1f}   (training-free, same test rows)")
        diff = exp["dynhd"] - exp["tre"]
        report[arm]["dynhd_minus_tre"] = dict(mean=float(diff.mean()),
                                              sd=float(diff.std(ddof=1)))
        say(f"    DynHD - TRE on the same draws: {diff.mean():+5.1f} "
            f"(sd {diff.std(ddof=1):4.1f})")
        say("")
        say("    attention: mean peak step (0 = most masked) / mean max weight "
            "(uniform 0.016)")
        for ds in DATASETS:
            rr = results[arm][ds]
            say(f"      {ds:<15} {rr['attention_peak_step']:5.1f} / "
                f"{rr['attention_max']:.3f}")
        say("")

    verdict = report["llada"]["dynhd"]["inside"]
    rule("-")
    say(f"  GATE  LLaDA DynHD: published {report['llada']['dynhd']['published']:.2f} in "
        f"[{report['llada']['dynhd']['pi95'][0]:.2f}, "
        f"{report['llada']['dynhd']['pi95'][1]:.2f}]  ->  "
        f"{'CONSISTENT' if verdict else 'NOT CONSISTENT'}")
    rule("-")
    say("")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(dict(
        created=datetime.now().isoformat(timespec="seconds"),
        protocol=dict(pool=POOL, train=FRAC_TRAIN, val=FRAC_VAL, draws=R_DRAWS),
        config=dynhd_model.DEFAULT.__dict__, torch=torch.__version__,
        verdict="CONSISTENT" if verdict else "NOT CONSISTENT",
        summary=report, per_dataset=results, seed=config.SEED), indent=2),
        encoding="utf-8")
    say(f"  written: {OUT_JSON.name}")
    say("")
    rule()
    if verdict:
        say("  STEP 21d COMPLETE. The DynHD rebuild is consistent with the")
        say("  published number at the precision a 300-question test measures.")
    else:
        say("  STEP 21d COMPLETE - DynHD rebuild NOT consistent with the published")
        say("  number. Nothing is tuned toward it; the gap goes to the guide meeting.")
    say("")
    say("  STEP 21 IS COMPLETE, AND WITH IT PHASE E.")
    say("  Stop here: Phase F starts only after the guide meeting.")
    rule()
    finish(0)


# ===========================================================================
#  Regression tests:  python scripts/step21d_dynhd.py --test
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

    # Split sizes: DynHD's 1,400 / 300 / 300, proportional below 2,000 rows.
    check("sizes from a large dataset", split_sizes(7370), (1400, 300, 300))
    check("sizes from CommonsenseQA", split_sizes(1197), (838, 180, 179))
    wrong = np.zeros(1197, dtype=bool)
    wrong[:198] = True
    tr, va, te, _ = draw(1197, wrong, (1, 2, 3))
    check("splits disjoint", len(set(tr) | set(va) | set(te)), 1197)
    check("draw deterministic",
          bool(np.array_equal(draw(1197, wrong, (1, 2, 3))[0], tr)), True)

    # Velocity and the rebound score by hand.
    a = torch.tensor([[[1.0, 0, 0], [3.0, 0, 0], [2.0, 0, 0]]])
    check("velocity is next minus this, 0 at the end",
          dynhd_model.velocity(a)[0, :, 0].tolist(), [2.0, -1.0, 0.0])
    det = dynhd_model.Detector()
    h = torch.zeros_like(a)
    with torch.no_grad():
        _l, s_path, s_reb, om = det(a, h)
    # s_reb = sum_t omega_t * max(0, next - this)^2 = omega_0 * 4
    check("rebound counts only rises", float(s_reb[0]), float(om[0, 0] * 4.0), 1e-6)
    check("path deviation by hand", float(s_path[0]),
          float((om[0] * torch.tensor([1.0, 3.0, 2.0])).sum()), 1e-6)
    check("attention sums to one", float(om.sum()), 1.0, 1e-6)

    # Hinge: factual rows pay s, hallucinated rows pay max(0, m - s).
    s = torch.tensor([0.5, 0.5, 2.0])
    y = torch.tensor([0.0, 1.0, 1.0])
    check("hinge by hand", float(dynhd_model.hinge(s, y, 1.0)),
          (0.5 + 0.5 + 0.0) / 3, 1e-7)

    # EMA margin: starts at the first factual quantile, then moves by beta.
    m = dynhd_model.EmaMargin(0.5, 0.1)
    m.update(torch.tensor([1.0, 3.0, 9.0]), torch.tensor([0.0, 0.0, 1.0]))
    check("margin starts at the factual quantile", m.value, 2.0, 1e-7)
    m.update(torch.tensor([4.0]), torch.tensor([0.0]))
    check("margin moves by beta", m.value, 0.9 * 2.0 + 0.1 * 4.0, 1e-7)
    m.update(torch.tensor([7.0]), torch.tensor([1.0]))
    check("no factual row leaves the margin unchanged", m.value, 2.2, 1e-7)

    # Query embedding: fitted on train only, unit norm.
    q_tr, (q_te,) = dynhd_model.query_embedding(
        ["capital of france", "river in egypt", "author of hamlet", "king of spain"],
        (["capital of spain"],), dim=8, seed=0)
    check("query embedding shape", q_tr.shape, (4, 8))
    check("unit norm", round(float(np.linalg.norm(q_te[0])), 6), 1.0)

    # The pipeline learns a strong signal and is deterministic.
    rng = np.random.default_rng(0)
    words = "capital france river king born year city war author novel".split()

    def make(n):
        yy = rng.random(n) < 0.5
        A = rng.gamma(2.0, 0.5, size=(n, 16, 3)).astype(np.float32)
        A[yy, 10:14, :] += 1.0
        return A, yy, [" ".join(rng.choice(words, 5)) for _ in range(n)]

    cfg = dynhd_model.Config(max_epochs=40)
    Atr, ytr, ttr = make(300)
    Ava, yva, tva = make(80)
    Ate, yte, tte = make(120)
    s1, info = dynhd_model.fit_predict(Atr, ytr, ttr, Ava, yva, tva, Ate, tte,
                                       seed=2, cfg=cfg)
    s2, _ = dynhd_model.fit_predict(Atr, ytr, ttr, Ava, yva, tva, Ate, tte,
                                    seed=2, cfg=cfg)
    check("deterministic under a seed", bool(np.array_equal(s1, s2)), True)
    check("learns a strong signal", auroc_of(s1, yte) > 90, True)
    check("epochs within the budget", 1 <= info["epochs_detector"] <= 40, True)

    check("LLaDA published L=64 mean", round(sum(PUBLISHED_L64["llada"]["dynhd"]
                                                 .values()) / 3, 2), 84.23)
    print("\n  " + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        _test()
    main()
