#!/usr/bin/env python3
"""
Step 22c - out-of-fold scores for the trained rebuilds, on every answer
=======================================================================

    modal run --detach modal_app.py::run_cpu --script step22c_crossfit.py

CPU only: roughly 45-90 minutes - reading the 24,579 trajectories (up to ~20
min when the Volume is cold), then training, whose speed depends on how many
idle cores the container gets beyond the two `run_cpu` reserves (worst case
~3 h, if every fit runs all 100 epochs on two cores). --detach keeps it
running if the laptop sleeps. RESUMABLE: every finished fold is appended to
a log, and a rerun skips what is done - if the run is interrupted, run the
same command again. A fold is reused only if its method, cell, seed,
fold assignment, input data and model source are all unchanged.

Why this step exists
--------------------
Step 23 scores every detector on every failure mode, so every wrong answer
needs a score from every detector. TRE and Ave Entropy are closed-form and
already have one. TraceDet and DynHD are TRAINED, and under their own
protocols (200 / 200; 1,400 / 300 / 300) most answers are never scored - and
no model may score an answer it was trained on. Five-fold cross-fitting gives
every answer exactly one score, from a model that never saw it. This is the
provisional default for guide-meeting decision 3, recorded in the plan before
any per-mode number existed.

The protocol - fixed before the run
-----------------------------------
  folds     5 per arm x dataset, stratified by correct / wrong, seeded
  TraceDet  src/tracedet.py unchanged, DEFAULT config (tau 0.25, beta 1.2,
            2 layers, batch 8, <= 100 epochs, patience 15, 20% of the
            training folds held out for early stopping). Trace = the
            64 x 64 entropy matrix, padding included - as step 21b.
  DynHD     src/dynhd_model.py unchanged, DEFAULT config. Evidence = step
            21c's filtered a_t; the question embedding is fitted on the
            training folds only; 300/1,700 of the training folds are held out
            for early stopping - DynHD's own 1,400 : 300 proportion.
  scores    P(wrong) from each fold's model, pooled across the five folds
  no search nothing is tuned; nothing reads a failure mode

The only change from steps 21b / 21d is the amount of training data: four
fifths of every cell instead of 200 or 1,400 questions. More data can only
help a trained detector, so these are the strongest versions of the two
rebuilds this project can run.

THE LOCKS
=========
  LOCK 1  step18f_final_modes.csv: the certified counts; its keys and its
          correct flags equal step19c_features.csv's
  LOCK 2  every trajectory read, decoder and 64 x 64 shape checked, and its
          mean entropy equal to the stored e_all_rounds (<= 1e-6 nats) - the
          files are the table's
  LOCK 3  step 21c's evidence covers exactly the table's rows, all finite,
          every question present; TRE (step 21a) and Ave Entropy C joined
          one-to-one and finite - checked BEFORE training, because the report
          prints them beside the rebuilds
  LOCK 4  after training: every answer has exactly one out-of-fold score per
          method, finite and inside [0, 1] (a float32 sigmoid can round to
          exactly 0 or 1; how often is reported, not failed)

REPORTED - overall only, nothing per failure mode
=================================================
Out-of-fold AUROC per arm x dataset with its 95% interval (steps 20/21a's
bootstrap), the spread of the five per-fold AUROCs, and - on the same rows -
TRE and Ave Entropy C (step 22) and each rebuild's mean under its own
protocol (steps 21b / 21d), for orientation.

OUTPUTS
=======
  outputs/tables/step22c_oof_scores.csv  arm, dataset, qid, correct, fold,
                                         tracedet, dynhd
  outputs/tables/step22c_oof.json        every number and check
  outputs/tables/step22c_folds.jsonl     the resume log, one line per fold
  outputs/step22c_crossfit.txt           this report

Regression tests (no data needed):  python scripts/step22c_crossfit.py --test
"""

import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from concurrent.futures import (FIRST_COMPLETED, ProcessPoolExecutor,
                                ThreadPoolExecutor, wait)
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
try:
    from src import config
    from src import evaluate as ev
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Inputs and outputs
# ---------------------------------------------------------------------------
TABLE_CSV = config.TAB_DIR / "step18f_final_modes.csv"
FEATURES_CSV = config.TAB_DIR / "step19c_features.csv"
EVIDENCE_NPZ = config.TAB_DIR / "step21c_dynhd_evidence.npz"
TRE_CSV = config.TAB_DIR / "step21a_tre_scores.csv"

OUT_CSV = config.TAB_DIR / "step22c_oof_scores.csv"
OUT_JSON = config.TAB_DIR / "step22c_oof.json"
LOG_JSONL = config.TAB_DIR / "step22c_folds.jsonl"
REPORT_PATH = config.OUT_DIR / "step22c_crossfit.txt"

ROOT = {"llada": config.TRAJ_DIR / "phasec" / config.RUN_TAG,
        "dream": (config.TRAJ_DIR / "phasec_dream"
                  / f"dream_g{config.GEN_LENGTH}s{config.DENOISING_STEPS}_origin")}
SUBDIR = {"llada": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa_brief"},
          "dream": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
                    "commonsenseqa": "commonsenseqa"}}
DECODER = {"llada": (64, 64, 32), "dream": (64, 64, 64)}   # gen, steps, block

ARMS = ("llada", "dream")
DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")
EXPECTED = {
    "llada": {"triviaqa": (3750, 2315), "hotpotqa": (7370, 5907),
              "commonsenseqa": (1197, 198)},
    "dream": {"triviaqa": (3742, 2089), "hotpotqa": (7323, 6026),
              "commonsenseqa": (1197, 246)},
}

K_FOLDS = 5
METHODS = ("tracedet", "dynhd")
DYNHD_VAL_FRAC = 300 / 1700          # DynHD's 1,400 train : 300 validation
# Worker processes, one torch thread each. `run_cpu` reserves 2 cores but lets
# the container use idle ones beyond that (os.cpu_count() was 18 in steps
# 21b / 21d). The networks are tiny, so a fit is bound by per-batch overhead,
# not arithmetic: processes scale, threads do not. The cap is MEMORY, measured
# on synthetic data of the real shapes: a worker's private memory peaks at
# ~0.87 GiB on the largest cell (its fold copies, torch, and the validation
# pass), the parent at ~1.07 GiB. Four workers keep the total near 4.6 GiB of
# run_cpu's 8 GiB.
N_WORKERS = max(1, min(4, os.cpu_count() or 1))
MODEL_SOURCES = ("src/tracedet.py", "src/dynhd_model.py")
# A line every 5 minutes without a finished fold: a sign of life on a quiet
# console, and - because modal_app.py commits the Volumes between output
# lines - a commit of the resume log.
HEARTBEAT_S = 300
READ_WORKERS = 32
P_TOL = 1e-6

# Each rebuild's 3-dataset mean under its OWN protocol (10 draws), for
# orientation only: steps 21b (TraceDet, 200 / 200) and 21d (DynHD,
# 1,400 / 300 / 300).
PROTOCOL_MEAN = {"tracedet": {"llada": 65.0, "dream": 68.3},
                 "dynhd": {"llada": 75.9, "dream": 74.0}}

# Filled in main() before the worker processes fork; read-only afterwards.
DATA: dict = {}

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
#  Folds and jobs
# ===========================================================================

def stratified_folds(wrong: np.ndarray, k: int, seed_parts: tuple) -> np.ndarray:
    """Fold index per row: each class dealt round-robin after a seeded
    permutation, so every fold holds ~1/k of the wrong and of the correct."""
    wrong = np.asarray(wrong, dtype=bool)
    rng = np.random.default_rng(list(seed_parts))
    folds = np.empty(wrong.size, dtype=np.int64)
    for cls in (np.flatnonzero(wrong), np.flatnonzero(~wrong)):
        perm = rng.permutation(cls)
        folds[perm] = np.arange(perm.size) % k
    return folds


def job_seed(method: str, ai: int, di: int, fold: int) -> int:
    return config.SEED + 1000 * ai + 100 * di + 10 * fold + METHODS.index(method)


def cell_digest(y: np.ndarray, A: np.ndarray, AF: np.ndarray, text: list) -> str:
    """sha1 of everything a cell's fits read: labels, traces, evidence and
    questions, in row order."""
    h = hashlib.sha1()
    for arr in (np.asarray(y, dtype=bool), A, AF):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update("\x1f".join(text).encode("utf-8"))
    return h.hexdigest()


def source_digest() -> str:
    """sha1 of the two model files: an edited model never reuses old folds."""
    h = hashlib.sha1()
    for rel in MODEL_SOURCES:
        h.update((REPO / rel).read_bytes())
    return h.hexdigest()


def signature(job: dict, folds: np.ndarray, data: str, code: str) -> str:
    """Identifies a fold's fit: method, cell, fold, seed, the fold assignment,
    the cell's data and the model source. A log line whose signature matches
    no current job is ignored, so a stale log can never leak into the scores."""
    h = hashlib.sha1()
    h.update(json.dumps([job["method"], job["arm"], job["dataset"], job["fold"],
                         job["seed"], K_FOLDS, DYNHD_VAL_FRAC, data, code]).encode())
    h.update(np.asarray(folds, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def read_log(path: Path, wanted: set):
    """The resume log: {signature: record} for lines matching a current job,
    and how many lines were ignored as stale. A line cut short by an
    interruption is not JSON and is skipped - its fold is simply retrained."""
    done, stale = {}, 0
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and rec.get("sig") in wanted:
                    done[rec["sig"]] = rec
                else:
                    stale += 1
    return done, stale


def end_log_line(path: Path) -> None:
    """A run killed mid-write can leave a last line without its newline.
    Start on a fresh line, so the next record is not glued to the cut one."""
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            cut = fh.read(1) != b"\n"
        if cut:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write("\n")


def run_job(job: dict) -> dict:
    """Fit one fold's model and score its held-out rows. Runs in a worker."""
    import torch
    torch.set_num_threads(1)
    from src import dynhd_model, tracedet
    d = DATA[(job["arm"], job["dataset"])]
    k = job["fold"]
    tr = np.flatnonzero(d["folds"] != k)
    te = np.flatnonzero(d["folds"] == k)
    t0 = time.time()
    if job["method"] == "tracedet":
        s, prof, best = tracedet.fit_predict(d["A"][tr], d["y"][tr], d["A"][te],
                                             seed=job["seed"])
        diag = dict(best_epoch=int(best),
                    mask_mean=float(np.mean(prof)),
                    mask_spread=float(np.max(prof) - np.min(prof)))
    else:
        fit, val = tracedet.early_stopping_split(d["y"][tr], DYNHD_VAL_FRAC,
                                                 job["seed"])
        f, v = tr[fit], tr[val]
        text = d["text"]
        s, info = dynhd_model.fit_predict(
            d["AF"][f], d["y"][f], [text[i] for i in f],
            d["AF"][v], d["y"][v], [text[i] for i in v],
            d["AF"][te], [text[i] for i in te], seed=job["seed"])
        diag = dict(epochs_reference=int(info["epochs_reference"]),
                    epochs_detector=int(info["epochs_detector"]))
    return dict(job, te=te.tolist(), scores=[float(x) for x in s], diag=diag,
                seconds=round(time.time() - t0, 1))


def pool_context():
    """`fork` where the OS has it (Linux - Modal): the workers inherit DATA
    through copy-on-write pages, nothing is pickled or re-read. Windows has no
    fork; there the fits run one at a time in this process (the --test run on
    the laptop), with identical results - every fit is seeded."""
    return mp.get_context("fork") if "fork" in mp.get_all_start_methods() else None


def execute(todo: list):
    """Yield (job, record) - or (job, exception) - as each fit finishes, and
    (None, None) whenever HEARTBEAT_S pass without one."""
    ctx = pool_context()
    if ctx is None:
        for job in todo:
            try:
                yield job, run_job(job)
            except Exception as exc:
                yield job, exc
        return
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as pool:
        futures = {pool.submit(run_job, j): j for j in todo}
        pending = set(futures)
        while pending:
            finished, pending = wait(pending, timeout=HEARTBEAT_S,
                                     return_when=FIRST_COMPLETED)
            if not finished:
                yield None, None
            for fut in finished:
                try:
                    yield futures[fut], fut.result()
                except Exception as exc:
                    yield futures[fut], exc


# ===========================================================================
#  Loading and the locks
# ===========================================================================

def _read_csv(path: Path, need: tuple) -> list:
    if not path.exists():
        say(f"    {path.name} not found. Has its step been run?")
        finish(1)
    with open(path, encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in need if c not in (rd.fieldnames or [])]
        if missing:
            say(f"    {path.name} lacks {missing}. No default is substituted.")
            finish(1)
        return list(rd)


def read_trace(key: tuple):
    """(key, status, entropy matrix or None). Never raises."""
    arm, ds, qid = key
    path = ROOT[arm] / SUBDIR[arm][ds] / f"{qid}.npz"
    if not path.exists():
        return key, "missing", None
    try:
        with np.load(path, allow_pickle=False) as z:
            ent = z["entropy"]
            meta = json.loads(str(z["meta"]))
        dec = (int(meta["gen_length"]), int(meta["steps"]), int(meta["block_length"]))
    except Exception as exc:                                 # pragma: no cover
        return key, f"unreadable: {type(exc).__name__}", None
    if dec != DECODER[arm]:
        return key, f"decoder {dec}", None
    if ent.shape != (dec[1], dec[0]):
        return key, f"shape {ent.shape}", None
    return key, "ok", ent.astype(np.float32)


def load_everything():
    """LOCKs 1-3. Returns (ok, rows by key, context scores by key)."""
    ok = True
    table = _read_csv(TABLE_CSV, ("arm", "dataset", "qid", "correct"))
    feats = _read_csv(FEATURES_CSV, ("arm", "dataset", "qid", "correct",
                                     "e_all_rounds", "e_content_all_rounds"))
    rows, dup = {}, 0
    for r in table:
        key = (r["arm"], r["dataset"], r["qid"])
        dup += key in rows
        rows[key] = dict(wrong=r["correct"].strip() == "False")
    feat = {(r["arm"], r["dataset"], r["qid"]): r for r in feats}

    rule("-")
    say("  LOCK 1 - the Phase F table: certified counts, same keys and labels as")
    say("           step 19c's feature table")
    rule("-")
    say("    arm     dataset           rows  expected    wrong  expected")
    for arm in ARMS:
        for ds in DATASETS:
            sel = [v for k, v in rows.items() if k[0] == arm and k[1] == ds]
            got = (len(sel), sum(v["wrong"] for v in sel))
            good = got == EXPECTED[arm][ds]
            ok = ok and good
            say(f"    {arm:<7} {ds:<15} {got[0]:6d}  {EXPECTED[arm][ds][0]:8d}   "
                f"{got[1]:6d}  {EXPECTED[arm][ds][1]:8d}   "
                f"{'ok' if good else 'MISMATCH'}")
    same_keys = set(rows) == set(feat)
    same_label = all((feat[k]["correct"].strip() == "False") == v["wrong"]
                     for k, v in rows.items() if k in feat)
    for label, good in (("no duplicate keys", dup == 0),
                        ("keys equal step 19c's", same_keys),
                        ("correct flags equal step 19c's", same_label)):
        say(f"    {label:<34} {'ok' if good else 'FAIL'}")
        ok = ok and good
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    if not ok:
        return False, rows, {}

    rule("-")
    say("  LOCK 2 - every trajectory: decoder, shape, and mean entropy = stored")
    rule("-")
    keys = list(rows)
    status = Counter()
    worst = 0.0
    say(f"    reading {len(keys)} files, {READ_WORKERS} at a time...")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        for i, (key, st, ent) in enumerate(pool.map(read_trace, keys), 1):
            status[(key[0], st)] += 1
            if st == "ok":
                rows[key]["A"] = ent
                stored = float(feat[key]["e_all_rounds"])
                worst = max(worst, abs(float(np.mean(ent)) - stored))
            if i % 6000 == 0:
                say(f"    {i:6d} / {len(keys)}   "
                    f"[{timedelta(seconds=int(time.time() - t0))}]")
    good_read = True
    for arm in ARMS:
        n = sum(1 for k in keys if k[0] == arm)
        say(f"    {arm:<6} {status[(arm, 'ok')]:6d} / {n} ok")
        for (a, st), c in sorted(status.items()):
            if a == arm and st != "ok":
                say(f"             {c:6d}  {st}")
                good_read = False
    say(f"    mean entropy vs stored e_all_rounds: largest difference "
        f"{worst:.2e} nats (limit {P_TOL:g})")
    ok2 = good_read and worst <= P_TOL
    say(f"    {'PASS' if ok2 else 'FAIL'}")
    say("")
    if not ok2:
        return False, rows, {}

    rule("-")
    say("  LOCK 3 - step 21c's evidence, TRE and Ave Entropy C cover exactly the")
    say("           table's rows")
    rule("-")
    if not EVIDENCE_NPZ.exists():
        say(f"    {EVIDENCE_NPZ.name} not found. Run step 21c first.")
        return False, rows, {}
    with np.load(EVIDENCE_NPZ, allow_pickle=False) as z:
        ekeys = list(zip(z["arm"].tolist(), z["dataset"].tolist(), z["qid"].tolist()))
        a_f, questions = z["a_filtered"], z["question"].tolist()
    ok3 = (len(ekeys) == len(set(ekeys)) == len(rows) and set(ekeys) == set(rows)
           and a_f.shape == (len(ekeys), 64, 3) and bool(np.isfinite(a_f).all())
           and all(str(q).strip() for q in questions))
    for n, key in enumerate(ekeys):
        if key in rows:
            rows[key]["AF"] = a_f[n].astype(np.float32)
            rows[key]["text"] = str(questions[n])
    say(f"    evidence: {len(ekeys)} rows, shape {a_f.shape}, finite, questions "
        f"present   {'ok' if ok3 else 'FAIL'}")

    # The orientation columns. Checked here, not after an hour of training:
    # the evaluator refuses a NaN rather than ranking it.
    tre_rows = _read_csv(TRE_CSV, ("arm", "dataset", "qid", "correct", "tre"))
    tre = {(r["arm"], r["dataset"], r["qid"]): r for r in tre_rows}
    context, good_ctx = {}, len(tre) == len(tre_rows) == len(rows)
    for key, v in rows.items():
        t = tre.get(key)
        if t is None or (t["correct"].strip() == "False") != v["wrong"]:
            good_ctx = False
            continue
        context[key] = dict(C=float(feat[key]["e_content_all_rounds"]),
                            TRE=float(t["tre"]))
    good_ctx = good_ctx and all(math.isfinite(c["C"]) and math.isfinite(c["TRE"])
                                for c in context.values())
    say(f"    TRE and Ave Entropy C: joined one-to-one, same labels, finite   "
        f"{'ok' if good_ctx else 'FAIL'}")
    ok3 = ok3 and good_ctx
    say(f"    {'PASS' if ok3 else 'FAIL'}")
    say("")
    return ok3, rows, context


# ===========================================================================
#  Main
# ===========================================================================

def main() -> None:
    t_start = time.time()
    rule()
    say("  TRIAGE - Step 22c: out-of-fold scores for the trained rebuilds")
    say(f"  {datetime.now():%Y-%m-%d %H:%M}")
    rule()
    say("")
    say(f"  {K_FOLDS}-fold cross-fitting per arm x dataset; TraceDet and DynHD")
    say("  (our reimplementations), configs unchanged; every answer scored once")
    say("  by a model that never saw it. Nothing here reads a failure mode.")
    say("")

    ok, rows, context = load_everything()
    if not ok:
        rule()
        say("  A LOCK FAILED. Nothing trained.")
        rule()
        finish(1)

    # --- cells -------------------------------------------------------------------
    # Stacked once, BEFORE the workers fork: they read these arrays through
    # copy-on-write pages and never copy the whole table.
    code = source_digest()
    for ai, arm in enumerate(ARMS):
        for di, ds in enumerate(DATASETS):
            keys = [k for k in rows if k[0] == arm and k[1] == ds]
            y = np.array([rows[k]["wrong"] for k in keys])
            d = dict(keys=keys, y=y,
                     A=np.stack([rows[k]["A"] for k in keys]),
                     AF=np.stack([rows[k]["AF"] for k in keys]),
                     text=[rows[k]["text"] for k in keys],
                     folds=stratified_folds(y, K_FOLDS, (config.SEED, ai, di)))
            d["digest"] = cell_digest(d["y"], d["A"], d["AF"], d["text"])
            DATA[(arm, ds)] = d
    rows.clear()                            # the per-row copies are not needed now
    jobs = []
    for method in METHODS:
        for ai, arm in enumerate(ARMS):
            for di, ds in enumerate(DATASETS):
                d = DATA[(arm, ds)]
                for fold in range(K_FOLDS):
                    job = dict(method=method, arm=arm, dataset=ds, fold=fold,
                               seed=job_seed(method, ai, di, fold))
                    job["sig"] = signature(job, d["folds"], d["digest"], code)
                    jobs.append(job)

    # --- resume ------------------------------------------------------------------
    done, stale = read_log(LOG_JSONL, {j["sig"] for j in jobs})
    todo = [j for j in jobs if j["sig"] not in done]

    rule("-")
    say(f"  TRAINING - {len(jobs)} fits ({len(METHODS)} methods x "
        f"{len(ARMS) * len(DATASETS)} cells x {K_FOLDS} folds); "
        f"{len(jobs) - len(todo)} already in the log")
    rule("-")
    if stale:
        say(f"    {stale} log line(s) from other inputs or code ignored.")
    if pool_context() is None:
        say("    this OS has no fork: fits run one at a time in this process.")
    else:
        say(f"    {N_WORKERS} worker processes, one thread each. Longest cells first.")
    todo.sort(key=lambda j: (j["method"] != "tracedet",
                             -DATA[(j["arm"], j["dataset"])]["y"].size))
    t0 = time.time()
    failed = []
    if todo:
        LOG_JSONL.parent.mkdir(parents=True, exist_ok=True)
        end_log_line(LOG_JSONL)
        with open(LOG_JSONL, "a", encoding="utf-8") as log:
            n = 0
            for job, rec in execute(todo):
                el = timedelta(seconds=int(time.time() - t0))
                if job is None:
                    say(f"          still training - {len(todo) - n} fit(s) to go   [{el}]")
                    continue
                n += 1
                if isinstance(rec, Exception):    # keep going; the log keeps the rest
                    failed.append(job)
                    say(f"    {n:3d} / {len(todo)}  {job['method']:<8} {job['arm']:<6} "
                        f"{job['dataset']:<14} fold {job['fold']}  FAILED: "
                        f"{type(rec).__name__}: {rec}   [{el}]")
                    continue
                # One line per finished fold, forced to disk before moving on:
                # this line is what a rerun resumes from.
                log.write(json.dumps(rec) + "\n")
                log.flush()
                os.fsync(log.fileno())
                done[rec["sig"]] = rec
                say(f"    {n:3d} / {len(todo)}  {rec['method']:<8} {rec['arm']:<6} "
                    f"{rec['dataset']:<14} fold {rec['fold']}  "
                    f"{rec['seconds']:7.1f}s   [{el}]")
    say("")
    if failed:
        rule()
        say(f"  {len(failed)} FIT(S) FAILED; {len(done)} / {len(jobs)} are in the log.")
        say("  Run the same command again: finished folds are kept, only the")
        say("  missing ones are trained. If the same fit fails twice, stop and")
        say("  send this output.")
        rule()
        finish(1)

    # --- LOCK 4 ------------------------------------------------------------------
    rule("-")
    say("  LOCK 4 - one out-of-fold score per answer per method, finite, in [0, 1]")
    rule("-")
    oof = {m: {cell: np.full(d["y"].size, np.nan) for cell, d in DATA.items()}
           for m in METHODS}
    hits = {m: {cell: np.zeros(d["y"].size, dtype=int) for cell, d in DATA.items()}
            for m in METHODS}
    diags = {m: {cell: [] for cell in DATA} for m in METHODS}
    for j in jobs:
        rec = done[j["sig"]]
        cell = (j["arm"], j["dataset"])
        te = np.asarray(rec["te"], dtype=np.int64)
        oof[j["method"]][cell][te] = rec["scores"]
        hits[j["method"]][cell][te] += 1
        diags[j["method"]][cell].append(dict(rec["diag"], fold=j["fold"],
                                             seconds=rec["seconds"]))
    ok4, saturated = True, {}
    for m in METHODS:
        for cell in DATA:
            s, h = oof[m][cell], hits[m][cell]
            good = (bool(np.all(h == 1)) and bool(np.all(np.isfinite(s)))
                    and bool(np.all((s >= 0) & (s <= 1))))
            ok4 = ok4 and good
            saturated[(m, cell)] = int(np.sum((s == 0) | (s == 1)))
            if not good:
                say(f"    {m} {cell}: {int(np.sum(h != 1))} rows not scored exactly "
                    f"once, {int(np.sum(~np.isfinite(s)))} non-finite, "
                    f"{int(np.sum((s < 0) | (s > 1)))} outside [0, 1]")
    for m in METHODS:
        n_sat = sum(v for (mm, _c), v in saturated.items() if mm == m)
        n_all = sum(d["y"].size for d in DATA.values())
        say(f"    {m:<8} {n_all} scores; exactly 0 or 1 (float32 rounding, tied "
            f"in AUROC): {n_sat}")
    say(f"    {'PASS' if ok4 else 'FAIL'}")
    say("")
    if not ok4:
        rule()
        say("  LOCK 4 FAILED. Scores are incomplete; nothing written.")
        rule()
        finish(1)

    # --- results -----------------------------------------------------------------
    rule("-")
    say("  OUT-OF-FOLD AUROC - every answer; positives = wrong answers")
    rule("-")
    say("  (orientation only: TRE and Ave Entropy C on the same rows, and each")
    say("  rebuild's 3-dataset mean under its own protocol, steps 21b / 21d)")
    say("")
    report = {}
    for arm in ARMS:
        report[arm] = {}
        say(f"  {arm.upper()}")
        say("    dataset         method     OOF AUROC  95% CI          folds min-max"
            "     TRE      C")
        for m in METHODS:
            groups, per = [], []
            for ds in DATASETS:
                d = DATA[(arm, ds)]
                s = oof[m][(arm, ds)]
                groups.append((s[d["y"]], s[~d["y"]]))
                per.append([100 * ev.auroc(s[(d["folds"] == k) & d["y"]],
                                           s[(d["folds"] == k) & ~d["y"]])
                            for k in range(K_FOLDS)])
            a = [100 * ev.auroc(p, q) for p, q in groups]
            boot = ev.bootstrap_aurocs(groups, config.SEED)
            report[arm][m] = dict(per_dataset=dict(zip(DATASETS, a)),
                                  mean=float(np.mean(a)),
                                  ci95_mean=list(ev.percentile_ci(boot.mean(axis=1))),
                                  ci95_per_dataset={ds: list(ev.percentile_ci(boot[:, j]))
                                                    for j, ds in enumerate(DATASETS)},
                                  per_fold={ds: per[j] for j, ds in enumerate(DATASETS)},
                                  protocol_mean=PROTOCOL_MEAN[m][arm])
            for j, ds in enumerate(DATASETS):
                d = DATA[(arm, ds)]
                ctx = [context[k] for k in d["keys"]]
                tre = np.array([c["TRE"] for c in ctx])
                cc = np.array([c["C"] for c in ctx])
                lo, hi = ev.percentile_ci(boot[:, j])
                say(f"    {ds:<15} {m:<9} {a[j]:9.1f}  [{lo:5.1f}, {hi:5.1f}]   "
                    f"{min(per[j]):5.1f} - {max(per[j]):5.1f}    "
                    f"{100 * ev.auroc(tre[d['y']], tre[~d['y']]):5.1f}  "
                    f"{100 * ev.auroc(cc[d['y']], cc[~d['y']]):5.1f}")
            lo, hi = ev.percentile_ci(boot.mean(axis=1))
            say(f"    {'MEAN':<15} {m:<9} {np.mean(a):9.1f}  [{lo:5.1f}, {hi:5.1f}]   "
                f"(own protocol: {PROTOCOL_MEAN[m][arm]:.1f})")
            say("")
    # TraceDet's mask: step 21b saw it stay flat at its prior (tau = 0.25,
    # spread <= 0.036) on 160 training questions. With ~25x the data, a
    # spread well above that would be the first sign the bottleneck engages.
    say("  diagnostics, mean over the five folds:")
    say("                          TraceDet                        DynHD")
    say("    arm    dataset        best epoch  mask mean (spread)  best epochs ref / det")
    for arm in ARMS:
        for ds in DATASETS:
            td = diags["tracedet"][(arm, ds)]
            dy = diags["dynhd"][(arm, ds)]

            def mean(rows, key):
                return float(np.mean([x[key] for x in rows]))

            say(f"    {arm:<6} {ds:<14} {mean(td, 'best_epoch'):9.1f}   "
                f"{mean(td, 'mask_mean'):9.3f} ({mean(td, 'mask_spread'):.3f})"
                f"      {mean(dy, 'epochs_reference'):5.1f} / "
                f"{mean(dy, 'epochs_detector'):5.1f}")
    say("")

    # --- write --------------------------------------------------------------------
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "dataset", "qid", "correct", "fold"] + list(METHODS))
        for cell, d in DATA.items():
            for i, key in enumerate(d["keys"]):
                w.writerow([key[0], key[1], key[2], not d["y"][i], int(d["folds"][i])]
                           + [repr(float(oof[m][cell][i])) for m in METHODS])
    OUT_JSON.write_text(json.dumps(dict(
        created=datetime.now().isoformat(timespec="seconds"),
        protocol=dict(k_folds=K_FOLDS, dynhd_val_frac=DYNHD_VAL_FRAC,
                      stratified=True, seed=config.SEED,
                      configs="src/tracedet.py and src/dynhd_model.py DEFAULT",
                      model_source_sha1=code),
        results=report,
        diagnostics={m: {f"{a}|{d}": v for (a, d), v in diags[m].items()}
                     for m in METHODS},
        scores_exactly_0_or_1={f"{m}|{a}|{d}": v
                               for (m, (a, d)), v in saturated.items()},
        checks=dict(lock1=True, lock2=True, lock3=True, lock4=ok4),
        run=dict(workers=N_WORKERS, fits_trained_now=len(todo),
                 fits_from_log=len(jobs) - len(todo), stale_log_lines=stale),
        wall_clock_min=round((time.time() - t_start) / 60, 1)), indent=2),
        encoding="utf-8")
    say(f"  written: {OUT_CSV.name}, {OUT_JSON.name}")
    say("")
    rule()
    say("  STEP 22c COMPLETE. Every answer has an out-of-fold TraceDet and DynHD")
    say("  score from a model that never saw it.")
    say("")
    say("  Next: step 23a - pre-register the per-failure-mode analysis, before")
    say("  any per-mode number exists.")
    rule()
    finish(0)


# ===========================================================================
#  Regression tests:  python scripts/step22c_crossfit.py --test
# ===========================================================================

def _test() -> None:
    ok = True

    def check(name, good):
        nonlocal ok
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  {name}")

    y = np.array([True] * 83 + [False] * 17)
    f = stratified_folds(y, 5, (1, 2, 3))
    check("every row in exactly one fold", f.min() == 0 and f.max() == 4
          and f.size == y.size)
    sizes = [(int(np.sum(y[f == k])), int(np.sum(~y[f == k]))) for k in range(5)]
    check("folds stratified: wrong 16-17 and correct 3-4 per fold",
          all(16 <= a <= 17 and 3 <= b <= 4 for a, b in sizes))
    check("folds deterministic in the seed",
          np.array_equal(f, stratified_folds(y, 5, (1, 2, 3)))
          and not np.array_equal(f, stratified_folds(y, 5, (1, 2, 4))))
    seeds = {job_seed(m, a, d, k) for m in METHODS for a in range(2)
             for d in range(3) for k in range(5)}
    check("60 fits, 60 distinct seeds", len(seeds) == 60)
    # --- the resume signature -------------------------------------------------
    j = dict(method="tracedet", arm="llada", dataset="triviaqa", fold=0, seed=1)
    base = signature(j, f, "data", "code")
    check("signature: stable for identical inputs",
          base == signature(dict(j), f.copy(), "data", "code"))
    check("signature: changes with the fold assignment",
          base != signature(j, stratified_folds(y, 5, (9,)), "data", "code"))
    check("signature: changes with the data and with the model source",
          base != signature(j, f, "data2", "code")
          and base != signature(j, f, "data", "code2"))
    check("signature: changes with the seed and with the method",
          base != signature(dict(j, seed=2), f, "data", "code")
          and base != signature(dict(j, method="dynhd"), f, "data", "code"))
    yy0 = np.array([True, False, True])
    A0 = np.zeros((3, 4, 4), np.float32)
    AF0 = np.zeros((3, 4, 3), np.float32)
    d0 = cell_digest(yy0, A0, AF0, ["a", "b", "c"])
    A1 = A0.copy()
    A1[1, 2, 3] = 1e-7
    check("cell digest: one changed trace value, label or question changes it",
          d0 != cell_digest(yy0, A1, AF0, ["a", "b", "c"])
          and d0 != cell_digest(~yy0, A0, AF0, ["a", "b", "c"])
          and d0 != cell_digest(yy0, A0, AF0, ["a", "b", "d"]))
    check("model source digest reads both model files",
          len(source_digest()) == 40)

    # --- the resume log ----------------------------------------------------------
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "log.jsonl"
        log.write_text(json.dumps({"sig": "a", "v": 1}) + "\n"
                       + json.dumps({"sig": "old", "v": 2}) + "\n"
                       + '{"sig": "b", "v"', encoding="utf-8")   # cut mid-write
        done0, stale0 = read_log(log, {"a", "b"})
        check("log: good line kept, stale line ignored, cut line skipped",
              set(done0) == {"a"} and stale0 == 1)
        end_log_line(log)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"sig": "b", "v": 3}) + "\n")
        done1, _ = read_log(log, {"a", "b"})
        check("log: after a cut line, the next record is readable",
              set(done1) == {"a", "b"} and done1["b"]["v"] == 3)
        size = log.stat().st_size
        end_log_line(log)
        check("log: a complete log is left untouched", log.stat().st_size == size)
        check("log: a missing log means nothing done",
              read_log(Path(tmp) / "none.jsonl", {"a"}) == ({}, 0))

    # --- the real job function, through the real executor ------------------------
    # Default configs, exactly as the full run uses them, on a small separable
    # problem. On Linux this goes through the forked pool, started BEFORE torch
    # is imported here, as in main(); on Windows the fits run in-process.
    rng = np.random.default_rng(0)
    VOCAB = np.array(["river", "capital", "novel", "painter", "island", "treaty",
                      "planet", "opera", "bridge", "empire", "poet", "desert"])
    n = 150
    yy = rng.random(n) < 0.6
    A = rng.gamma(2.0, 0.5, size=(n, 64, 64)).astype(np.float32)
    A[yy] *= 1.6
    AF = A[:, :, :3].copy()
    DATA[("t", "t")] = dict(keys=list(range(n)), y=yy, A=A, AF=AF,
                           text=[" ".join(rng.choice(VOCAB, 6)) for _ in range(n)],
                           folds=stratified_folds(yy, 3, (5,)))
    test_jobs = [dict(method=m, arm="t", dataset="t", fold=k, seed=100 + k, sig=f"{m}{k}")
                 for m in METHODS for k in range(3)]
    global HEARTBEAT_S
    forked = pool_context() is not None
    how = "forked workers" if forked else "in-process fits"
    saved, HEARTBEAT_S = HEARTBEAT_S, 0.5
    try:
        out = list(execute(test_jobs))
    finally:
        HEARTBEAT_S = saved
    beats = sum(1 for j, _r in out if j is None)
    out = [(j, r) for j, r in out if j is not None]
    check(f"all {len(test_jobs)} test fits finished ({how})",
          len(out) == len(test_jobs)
          and not any(isinstance(r, Exception) for _j, r in out))
    if forked:
        check("a quiet wait prints a heartbeat", beats > 0)
    recs = [r for _j, r in out if not isinstance(r, Exception)]
    recs.sort(key=lambda r: (METHODS.index(r["method"]), r["fold"]))
    for m in METHODS:
        sc = np.full(n, np.nan)
        hit = np.zeros(n, dtype=int)
        for r in recs:
            if r["method"] == m:
                sc[r["te"]] = r["scores"]
                hit[r["te"]] += 1
        check(f"{m}: every row scored exactly once",
              bool(np.all(hit == 1)))
        check(f"{m}: out-of-fold scores finite and in [0, 1]",
              bool(np.all(np.isfinite(sc)) and np.all((sc >= 0) & (sc <= 1))))
        check(f"{m}: out-of-fold AUROC beats chance on a separable problem",
              ev.auroc(sc[yy], sc[~yy]) > 0.6)
        check(f"{m}: the record survives a JSON round trip unchanged",
              all(json.loads(json.dumps(r)) == r for r in recs if r["method"] == m))
    same = run_job(test_jobs[0])
    check("a fit is deterministic in its seed (resume = uninterrupted run)",
          same["scores"] == recs[0]["scores"])
    tr = np.flatnonzero(DATA[("t", "t")]["folds"] != 0)
    import src.tracedet as _td
    fit, val = _td.early_stopping_split(yy[tr], DYNHD_VAL_FRAC, 0)
    check("DynHD validation fraction ~ 300 / 1,700 of the training folds",
          abs(val.size / tr.size - DYNHD_VAL_FRAC) < 0.02
          and np.intersect1d(fit, val).size == 0)
    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        _test()
    else:
        main()
