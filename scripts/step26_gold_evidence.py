"""TRIAGE - Step 26: the gold-evidence upper bound (CRADLE, Phase G; reads techqa v1.0's
grounded passages).

Design: claude/step26-design.md (approved by Ankur 2026-11-26, 26.D1-D4 = (A)); 24a section
4.3. Descriptive only: E_gold is never a detector or a fusion input (the gold evidence is chosen
with the gold answer), and this step prints no AUROC (step 27 reports it as a descriptive row).

How to run (repo D:\\PROJECTS\\triage-dlm), after step 25 PASSED:

    python scripts\\step26_gold_evidence.py --test        laptop, about a minute
    modal run --detach scripts\\step26_gold_evidence.py    Modal, one A100, ~20-30 min, < $2

Its own app ("triage-step26"), step 25b's container. One GPU function does it all:

  LOCK 1  inputs: 25a's record and answers (step 25b's reader); step 25's record on its pin and
          its passages table = the record; the NLI models = step 25's records (same commits,
          every file); TriviaQA's rc.wikipedia file = T3a's pin (size and sha256); the Phase C
          caches of TriviaQA (n 7,500) and HotpotQA (n 15,000) on the 23c freeze; techqa v1.0's
          manifest on its pin, every file it lists, the split covered by it
  LOCK 2  evidence: step 11's selection rebuilt (clean_records, first 3,750 / 7,500) = 25a's
          question ids; TriviaQA by T3a's own pinned function (D1 (A)), T3a's count reproduced
          (2,910 of Phase C's 3,750); HotpotQA = all its supporting sentences joined (D2 (A));
          techqa = each grounded item's stored passage; 1,279 grounded items
  LOCK 3  NLI: step 25's LOCK 4 for each model, and a regression: 200 of step 25's (answer,
          passage) pairs scored again = step 25's probabilities (1e-4), both models (D3 (A))
  LOCK 4  table: one row per answer with gold evidence, E_gold in [0, 1], the counts; written once

Outputs: triage-outputs: tables/step26_gold_evidence.parquet, tables/step26_gold_evidence.json,
step26_gold_evidence.txt. A6: counts, digests and label-free quantiles only - no question,
answer, passage, gold or qid. No correctness or mode label is read.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import time
import traceback
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

try:  # Modal is needed for the run, not for --test
    import modal
except ImportError:  # pragma: no cover
    modal = None

REMOTE_ROOT = "/root/triage"
IN_MODAL = modal is not None and not modal.is_local()
CODE_ROOT = Path(REMOTE_ROOT) if IN_MODAL else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

import numpy as np  # noqa: E402

STEP25B = ("step25b_evidence.py", "4174552d1e9f033ed7432b6c74495637badd40ccb77c1e24fb17d995cb31ca3f")
STEP24 = ("step24_corpus_index.py", "c43bb6d4a7689b8ad64c399f388d69e71cf769f044ded13560ac5610a694f2b6")
T3A = ("stepT3a_overlap_reference.py", "a61639f22c8918723f6c7b24d205116f812c2d2b470e26d30d457e042252b053")
STEP25_RECORD = ("step25_evidence.json", "00f12c5283ced61d2a02f4fceeb64890c2769b3b87e654452f33298268c8a8c9")
_MISSING = object()


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    """A step's module after the sha256 of its LF text; no Modal app of its own."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; step 26 imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"Step 26 must use the code that made the earlier steps.")
    saved = sys.modules.get("modal", _MISSING)
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        if saved is _MISSING:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = saved
    return mod


m25b = load_pinned("step25b_for_26", CODE_ROOT / "scripts" / STEP25B[0], STEP25B[1])
t3a = load_pinned("stepT3a_for_26", CODE_ROOT / "scripts" / T3A[0], T3A[1])
ev = m25b.ev
from src import config, data, data_quality, freeze, techqa  # noqa: E402
from src import dataset_registry as dr  # noqa: E402

STEP = "26"
APP_NAME = "triage-step26"
DESIGN = "claude/step26-design.md (approved 2026-11-26, 26.D1-D4 = (A)); 24a section 4.3"
FORMAT = "triage-step26/1"
LockFailure = m25b.LockFailure
FAILURES = m25b.FAILURES
NLI_MODELS = m25b.NLI_MODELS
TQA_FOUND = 2910                 # T3a run 2 (2026-10-03): Phase C's TriviaQA slice measured
TQA_N, TQA_TAKE = 7500, 3750     # step 11's selection (T3a's PHASE_C)
HQA_N, HQA_TAKE = 15000, 7500
GROUNDED = int(dr.TECHQA_V1["counts_by_kind"]["grounded"])      # 1,279
REGRESS_N = 200
REGRESS_ATOL = 1e-4
REPORT = "step26_gold_evidence.txt"
OUT_TABLE, OUT_RECORD = "step26_gold_evidence.parquet", "step26_gold_evidence.json"
GET_CMD = f"modal volume get --force {m25b.OUTPUTS_VOLUME} {REPORT} ."
LOCK_ORDER = ("LOCK 1", "LOCK 2", "LOCK 3", "LOCK 4")
GOLD_SETS = ("triviaqa", "hotpotqa", "techqa")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------
# Setup: the pins, and the readers the tests replace
# ------------------------------------------------------------------------------------
def real_records(name: str, n: int) -> list:
    return data.load_records(name, n=n, seed=config.SEED)


def real_cache_files() -> List[Path]:
    return [config.RAW_DIR / f"{d}_validation_{n}_{config.SEED}.json"
            for d, n in (("triviaqa", TQA_N), ("hotpotqa", HQA_N))]


def real_tqa_file(cache_dir: Path) -> Path:   # pragma: no cover (Hugging Face is blocked in tests)
    from huggingface_hub import hf_hub_download
    p = t3a.TQA_WIKIPEDIA
    return Path(hf_hub_download(p.repo, p.file, revision=p.revision, repo_type="dataset",
                                cache_dir=str(cache_dir)))


def real_techqa() -> Tuple[Dict[str, "data.QARecord"], dict]:
    """v1.0 as T8's load_v1 checks it: the manifest on its pin, every file it lists, the split
    covered by it; the records as data._norm_techqa builds them."""
    spec = dr.TECHQA_V1
    mpath = techqa.TECHQA_DIR / str(spec["manifest"])
    if not mpath.exists():
        raise LockFailure("LOCK 1", f"techqa v1.0's {mpath.name} is missing on the data Volume")
    if sha256_bytes(mpath.read_bytes()) != spec["manifest_sha256"]:
        raise LockFailure("LOCK 1", "techqa v1.0's manifest is not on its pin")
    covered = set()
    for line in mpath.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sha, name = line.split(maxsplit=1)
        name = name.strip().lstrip("*")
        path = mpath.parent / name
        if not path.exists():
            path = config.REPO_ROOT / name.replace("\\", "/")
        if not path.exists() or sha256_bytes(path.read_bytes()) != sha.lower():
            raise LockFailure("LOCK 1", "a file v1.0's manifest lists differs or is missing")
        covered.add(path.resolve())
    if techqa.split_path(str(spec["split"])).resolve() not in covered:
        raise LockFailure("LOCK 1", "v1.0's split file is not covered by its manifest")
    items = techqa.read_split(str(spec["split"]))
    recs = {str(it["qid"]): data._norm_techqa(it) for it in items}
    kinds = Counter(str((it.get("source") or {}).get("kind")) for it in items)
    return recs, {"manifest_sha256": spec["manifest_sha256"], "items": len(items), "kinds": dict(kinds)}


@dataclass
class Setup:
    step25_record: str = STEP25_RECORD[1]
    tqa_found: int = TQA_FOUND
    tqa: Tuple[int, int] = (TQA_N, TQA_TAKE)
    hqa: Tuple[int, int] = (HQA_N, HQA_TAKE)
    grounded: int = GROUNDED
    regress_n: int = REGRESS_N
    batch: int = m25b.NLI_BATCH
    load_records: Callable[[str, int], list] = real_records
    cache_files: Callable[[], List[Path]] = real_cache_files
    assert_frozen: Callable = freeze.assert_frozen
    tqa_file: Callable[[Path], Path] = real_tqa_file
    tqa_pin: Tuple[int, str] = (t3a.TQA_WIKIPEDIA.size, t3a.TQA_WIKIPEDIA.sha256)
    techqa_loader: Callable[[], Tuple[dict, dict]] = real_techqa
    s25: object = field(default_factory=lambda: m25b.Setup())


class Paths(m25b.Paths):
    def __init__(self, root: Path):
        super().__init__(root, smoke=False)
        self.work = self.root / "data" / "step26"
        self.hf = self.work / "hf"
        self.report = self.root / "outputs" / REPORT

    def nli(self, key: str) -> Path:
        return self.work / f"gold_nli_{key}.npy"


# ------------------------------------------------------------------------------------
# LOCK 1 and LOCK 2
# ------------------------------------------------------------------------------------
def read_step25(paths: Paths, setup: Setup) -> dict:
    p = paths.out(STEP25_RECORD[0])
    if not p.exists():
        raise LockFailure("LOCK 1", f"{p.name} is missing: step 25 first")
    raw = p.read_bytes()
    if sha256_bytes(raw) != setup.step25_record:
        raise LockFailure("LOCK 1", f"{p.name} is not step 25's record (its pin)")
    rec = json.loads(raw.decode("utf-8"))
    for name in (m25b.OUT_PASSAGES, m25b.OUT_EVIDENCE):
        if m25b.sha256_file(paths.out(name)) != rec["files"][name]:
            raise LockFailure("LOCK 1", f"{name} differs from step 25's record")
    return rec


def selection(setup: Setup, name: str, n_take: Tuple[int, int]) -> list:
    """Step 11's rule (T3a's PHASE_C): load_records, clean_records, the first `take` kept."""
    kept, _excluded, _report = data_quality.clean_records(setup.load_records(name, n_take[0]))
    return kept[:n_take[1]]


def gold_premises(rows: Sequence[dict], setup: Setup, tqa_path: Path) -> Tuple[List[Optional[str]], dict]:
    """One premise (or None) per 25a row, and the counts."""
    out: Dict[str, Dict[str, str]] = {s: {} for s in GOLD_SETS}
    info: dict = OrderedDict()
    # TriviaQA (D1 (A)): T3a's rule, by T3a's own function, on step 11's selection
    tq = selection(setup, "triviaqa", setup.tqa)
    tq_ids = [r.qid for r in tq]
    if len(set(tq_ids)) != len(tq_ids):
        raise LockFailure("LOCK 2", "step 11's TriviaQA selection repeats a question id")
    m = t3a.measure_triviaqa(tq, tqa_path)
    if m["found"] != setup.tqa_found:
        raise LockFailure("LOCK 2", f"T3a's rule finds {m['found']:,} TriviaQA evidence sentences, "
                                    f"not T3a's {setup.tqa_found:,}")
    for r in m["rows"]:
        out["triviaqa"][r["qid"]] = f"{r['title']}: {r['sentence']}"
    info["triviaqa"] = OrderedDict([("selected", len(tq)), ("found", m["found"]),
                                    ("left_out", m["left_out"])])
    # HotpotQA (D2 (A)): every supporting sentence, joined
    hq = selection(setup, "hotpotqa", setup.hqa)
    for r in hq:
        if r.evidence_passages:
            out["hotpotqa"][r.qid] = "\n".join(r.evidence_passages)
    info["hotpotqa"] = OrderedDict([("selected", len(hq)), ("found", len(out["hotpotqa"]))])
    # techqa: the grounded items' stored passage
    trecs, tinfo = setup.techqa_loader()
    for q, r in trecs.items():
        if r.evidence_passages:
            out["techqa"][q] = r.evidence_passages[0]
    if len(out["techqa"]) != setup.grounded:
        raise LockFailure("LOCK 2", f"{len(out['techqa']):,} techqa items carry a passage, not the "
                                    f"{setup.grounded:,} grounded items")
    info["techqa"] = OrderedDict([("items", tinfo["items"]), ("grounded", len(out["techqa"]))])
    info["v1"] = tinfo
    # every 25a question is one of the selection's
    want = {"triviaqa": set(tq_ids), "hotpotqa": {r.qid for r in hq}, "techqa": set(trecs)}
    for r in rows:
        key = "techqa" if r["set"] == "techqa" else r["dataset"]
        if key in want and r["qid"] not in want[key]:
            raise LockFailure("LOCK 2", f"a {r['arm']} {key} answer's question is not in step 11's "
                                        f"selection or v1.0")
    for key in ("triviaqa", "hotpotqa"):
        llada = {r["qid"] for r in rows if r["dataset"] == key and r["arm"] == "llada"}
        if llada and llada != want[key]:
            raise LockFailure("LOCK 2", f"LLaDA's {key} questions are not step 11's selection")
    prem: List[Optional[str]] = []
    reasons = Counter()
    for r in rows:
        key = "techqa" if r["set"] == "techqa" else r["dataset"]
        p = out.get(key, {}).get(r["qid"])
        prem.append(p)
        reasons[(r["arm"], key, "covered" if p else "none")] += 1
    info["rows"] = OrderedDict((f"{a} {k} {c}", n) for (a, k, c), n in sorted(reasons.items()))
    return prem, info


# ------------------------------------------------------------------------------------
# LOCK 3 - the NLI, and step 25's pairs scored again
# ------------------------------------------------------------------------------------
def regression_pairs(paths: Paths, inp, setup: Setup) -> dict:
    """`regress_n` of step 25's primary pairs that both models scored (seeded), with texts."""
    import pyarrow.parquet as pq
    t = pq.read_table(str(paths.out(m25b.OUT_PASSAGES))).to_pydict()
    ok = [i for i in range(len(t["row"])) if t["index"][i] == "primary"
          and t["p_entail"][i] == t["p_entail"][i] and t["s_entail"][i] == t["s_entail"][i]]
    rng = np.random.default_rng(m25b.SEED + 260)
    pick = sorted(rng.choice(len(ok), size=min(setup.regress_n, len(ok)), replace=False).tolist())
    idx = [ok[i] for i in pick]
    pids = np.asarray([t["pid"][i] for i in idx], dtype=np.int64)
    texts = m25b.fetch_passages(paths, inp, pids)
    return {"premise": [ev.premise(texts[int(t["pid"][i])]["title"], texts[int(t["pid"][i])]["text"]) for i in idx],
            "hypothesis": [inp.rows[int(t["row"][i])]["hypothesis"] for i in idx],
            "primary": np.asarray([[t[f"p_{k}"][i] for k in ("entail", "neutral", "contra")] for i in idx]),
            "snli": np.asarray([[t[f"s_{k}"][i] for k in ("entail", "neutral", "contra")] for i in idx])}


def score(paths: Paths, setup: Setup, key: str, model, prem: List[str], hyp: List[str],
          reg: dict, digest: str) -> Tuple[np.ndarray, dict]:
    res = {"lock4": m25b.lock4(model, setup.batch)}
    if res["lock4"]["problems"]:
        raise LockFailure("LOCK 3", f"{NLI_MODELS[key]}: " + "; ".join(res["lock4"]["problems"]))
    again = model.probs(reg["premise"], reg["hypothesis"], batch_size=setup.batch)
    res["regression"] = {"pairs": len(reg["premise"]),
                         "max_diff": float(np.abs(again - reg[key]).max()) if len(again) else 0.0}
    if not len(again) or res["regression"]["max_diff"] > REGRESS_ATOL:
        raise LockFailure("LOCK 3", f"{NLI_MODELS[key]}: step 25's pairs scored again differ by "
                                    f"{res['regression']['max_diff']:.2e} (> {REGRESS_ATOL})")
    long_h = model.too_long(sorted(set(hyp)), m25b.HYP_MAX_TOKENS) if hasattr(model, "too_long") else 0
    if long_h:
        raise LockFailure("LOCK 3", f"{long_h} hypotheses longer than {m25b.HYP_MAX_TOKENS} tokens")
    path = paths.nli(key)
    record = {"stage": f"gold_nli_{key}", "inputs": digest, "code": code_digest()}
    t0 = time.time()
    if m25b.finished(path, record):
        res["resumed"] = True
        probs = np.load(path, allow_pickle=False)
    else:
        probs = model.probs(prem, hyp, batch_size=setup.batch).astype(np.float32)
        if probs.shape != (len(prem), 3) or not np.isfinite(probs).all():
            raise LockFailure("LOCK 3", f"{NLI_MODELS[key]} gave {probs.shape} or a non-finite value")
        m25b.save_stage(path, m25b.npy_bytes(probs), record)
        res.update(resumed=False, pairs_per_second=round(len(prem) / max(time.time() - t0, 1e-9), 1))
    if probs.shape != (len(prem), 3):
        raise LockFailure("LOCK 3", f"gold_nli_{key}.npy does not hold one row per pair")
    res["seconds"] = round(time.time() - t0, 1)
    res["describe"] = getattr(model, "record", None)
    return probs, res


def code_digest() -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), Path(ev.__file__), CODE_ROOT / "scripts" / STEP25B[0],
              CODE_ROOT / "scripts" / T3A[0]):
        h.update(lf_sha256(p).encode())
    return h.hexdigest()


# ------------------------------------------------------------------------------------
# The run
# ------------------------------------------------------------------------------------
def run(root: Path, make_model: Callable[[Paths, str], object], setup: Optional[Setup] = None,
        log: Callable[[str], None] = print) -> dict:
    setup = setup or Setup()
    paths = Paths(root)
    t0 = time.time()
    state: dict = {"status": "INCOMPLETE", "failure": None, "written": [], "started": m25b.now_utc(),
                   "seconds_by": OrderedDict()}
    try:
        inp = m25b.read_inputs(paths, setup.s25, rehash=False)
        rec25 = read_step25(paths, setup)
        state["inp"], state["rec25"] = inp, rec25
        call = setup.assert_frozen
        try:
            call(setup.cache_files())
        except SystemExit as exc:
            raise LockFailure("LOCK 1", f"the Phase C caches: {str(exc).strip()}")
        paths.hf.mkdir(parents=True, exist_ok=True)
        tqa_path = setup.tqa_file(paths.hf)
        why = t3a.verify_file(Path(tqa_path), *setup.tqa_pin)
        if why:
            raise LockFailure("LOCK 1", f"TriviaQA's rc.wikipedia file is not T3a's pin ({why})")
        for key in NLI_MODELS:
            if not paths.model_record(key).exists():
                raise LockFailure("LOCK 1", f"step 25's record of {NLI_MODELS[key]} is missing")
        state["lock1"] = "PASS"

        prem, info = gold_premises(inp.rows, setup, Path(tqa_path))
        state["info"] = info
        state["lock2"] = "PASS"
        state["seconds_by"]["inputs"] = round(time.time() - t0, 1)

        keep = [i for i, p in enumerate(prem) if p]
        P = [prem[i] for i in keep]
        H = [inp.rows[i]["hypothesis"] for i in keep]
        digest = sha256_bytes(json.dumps({"inputs": inp.shas, "step25": setup.step25_record,
                                          "premises": sha256_bytes("\n\0".join(P).encode()),
                                          "hyp": sha256_bytes("\n\0".join(H).encode())},
                                         sort_keys=True).encode())
        state["premise_sha256"] = sha256_bytes("\n\0".join(P).encode())
        reg = regression_pairs(paths, inp, setup)
        probs, state["nli"] = {}, []
        t1 = time.time()
        for key in NLI_MODELS:
            model = make_model(paths, key)
            probs[key], res = score(paths, setup, key, model, P, H, reg, digest)
            res["model"] = key
            state["nli"].append(res)
            del model
        state["lock3"] = "PASS"
        state["seconds_by"]["nli"] = round(time.time() - t1, 1)

        pr, sn = probs["primary"].astype(np.float64), probs["snli"].astype(np.float64)
        e_gold = 1.0 - pr[:, 0]
        e_contra = pr[:, 2] - pr[:, 0]
        e_snli = 1.0 - sn[:, 0]
        for name, x, lo in (("E_gold", e_gold, 0.0), ("E_gold_snli", e_snli, 0.0), ("E_gold_contra", e_contra, -1.0)):
            if not np.isfinite(x).all() or (x < lo - 1e-9).any() or (x > 1 + 1e-9).any():
                raise LockFailure("LOCK 4", f"{name} outside its range")
        rows = [inp.rows[i] for i in keep]
        import pyarrow as pa
        import pyarrow.parquet as pq
        cols = OrderedDict([("row", np.asarray(keep, dtype=np.int64))]
                           + [(k, [r[k] for r in rows]) for k in ("set", "arm", "dataset", "qid")]
                           + [("E_gold", e_gold), ("E_gold_contra", e_contra), ("E_gold_snli", e_snli),
                              ("premise_sha256", [sha256_bytes(p.encode()) for p in P]),
                              ("premise_chars", np.asarray([len(p) for p in P], dtype=np.int64))])
        buf = io.BytesIO()
        pq.write_table(pa.table(cols), buf, compression="zstd")
        tb = buf.getvalue()
        state["quantiles"] = quantiles(paths, rows, keep, e_gold)
        state["lock4"] = {"rows": len(keep)}
        record = OrderedDict([
            ("format", FORMAT), ("step", STEP), ("design", DESIGN),
            ("code", OrderedDict([("scripts/step26_gold_evidence.py", lf_sha256(Path(__file__))),
                                  (f"scripts/{STEP25B[0]}", STEP25B[1]), (f"scripts/{T3A[0]}", T3A[1]),
                                  ("src/evidence.py", lf_sha256(Path(ev.__file__)))])),
            ("inputs", OrderedDict(list(inp.shas.items()) + [(STEP25_RECORD[0], setup.step25_record),
                                                            ("rc.wikipedia", setup.tqa_pin[1])])),
            ("models", OrderedDict((k, json.loads(paths.model_record(k).read_text(encoding="utf-8"))["commit"])
                                   for k in NLI_MODELS)),
            ("evidence", info), ("rows", len(keep)), ("premise_sha256", state["premise_sha256"]),
            ("lock3", [{k: v for k, v in n.items() if k in ("model", "lock4", "regression")} for n in state["nli"]]),
            ("files", OrderedDict([(OUT_TABLE, sha256_bytes(tb))]))])
        rb = m25b.json_bytes(record)
        outs = ((OUT_TABLE, tb), (OUT_RECORD, rb))
        for name, d in outs:
            if paths.out(name).exists() and paths.out(name).read_bytes() != d:
                raise LockFailure("WRITE", f"{name} already exists with other content; nothing was replaced")
        for name, d in outs:
            state["written"].append((name, sha256_bytes(d), m25b.write_once(paths.out(name), d)))
        state["status"] = "COMPLETE"
    except FAILURES as exc:
        state["failure"] = (exc.lock, exc.message)
    except Exception as exc:
        state["failure"] = ("ERROR", f"{type(exc).__name__}: {exc}")
        state["traceback"] = traceback.format_exc()
    state["seconds"] = round(time.time() - t0, 1)
    text = render_report(state, setup)
    paths.report.parent.mkdir(parents=True, exist_ok=True)
    paths.report.write_text(text, encoding="utf-8")
    log(text)
    return {"status": state["status"], "failure": state["failure"],
            "locks": OrderedDict((k, lock_status(state, k)) for k in LOCK_ORDER)}


def quantiles(paths: Paths, rows: Sequence[dict], keep: Sequence[int], e_gold: np.ndarray) -> "OrderedDict":
    """Label-free: E_gold and step 25's E on the same answers, per model x set."""
    import pyarrow.parquet as pq
    e = np.asarray(pq.read_table(str(paths.out(m25b.OUT_EVIDENCE)), columns=["E"]).column("E").to_pylist())
    e = e[np.asarray(keep, dtype=np.int64)]
    out: "OrderedDict" = OrderedDict()
    for arm in ("llada", "dream"):
        for s in GOLD_SETS:
            m = np.asarray([r["arm"] == arm and (r["dataset"] == s or (s == "techqa" and r["set"] == "techqa"))
                            for r in rows])
            if m.any():
                out[f"{arm} {s}"] = (int(m.sum()), [float(np.quantile(e_gold[m], q)) for q in (0.25, 0.5, 0.75)],
                                     [float(np.quantile(e[m], q)) for q in (0.25, 0.5, 0.75)])
    return out


def lock_status(state: dict, lock: str) -> str:
    f = state.get("failure")
    if f and f[0] == lock:
        return "FAIL"
    done = {"LOCK 1": "lock1", "LOCK 2": "lock2", "LOCK 3": "lock3", "LOCK 4": "lock4"}
    return "PASS" if state.get(done[lock]) else "NOT RUN"


def render_report(state: dict, setup: Setup) -> str:
    R = m25b._rule
    L = ["=" * 78, "  TRIAGE - step 26: the gold-evidence upper bound (Phase G; reads techqa v1.0)",
         f"  {state['started']}   python {sys.version.split()[0]}", "=" * 78, "",
         f"  Design: {DESIGN}.",
         f"  Code: this script {lf_sha256(Path(__file__))[:16]}...; step 25b {STEP25B[1][:12]}... and T3a "
         f"{T3A[1][:12]}... imported (= their pins)",
         "  Descriptive only: no AUROC here; E_gold is never a detector or a fusion input."]
    inp = state.get("inp")
    L += R("LOCK 1 - the inputs")
    if inp:
        L += [f"    25a's answers {inp.shas['step25a_answers.jsonl'][:16]}... = its record ({inp.all_rows:,} answers)",
              f"    {STEP25_RECORD[0]} {setup.step25_record[:16]}... (its pin); its two tables = the record"]
    if state.get("lock1"):
        L += ["    the Phase C caches (TriviaQA n 7,500, HotpotQA n 15,000) on the 23c freeze",
              f"    rc.wikipedia = T3a's pin ({setup.tqa_pin[0]:,} bytes, {setup.tqa_pin[1][:16]}...)",
              "    both NLI models: step 25's records (commit and every file, enforced on load)"]
    L.append(f"    {lock_status(state, 'LOCK 1')}")
    L += R("LOCK 2 - the gold evidence")
    info = state.get("info")
    if info:
        t, h, q = info["triviaqa"], info["hotpotqa"], info["techqa"]
        L += [f"    TriviaQA: step 11's selection {t['selected']:,} = 25a's; T3a's rule (D1) finds "
              f"{t['found']:,} (T3a: {setup.tqa_found:,});",
              "      left out: " + ", ".join(f"{k} {v:,}" for k, v in t["left_out"].items()),
              f"    HotpotQA: selection {h['selected']:,}; supporting sentences joined (D2) for {h['found']:,}",
              f"    techqa: v1.0 manifest {info['v1']['manifest_sha256'][:16]}... (its pin), {q['items']:,} items; "
              f"{q['grounded']:,} grounded passages",
              "    answers per model and set (covered / none):"]
        for k, n in info["rows"].items():
            L.append(f"      {k:<28}{n:>7,}")
    L.append(f"    {lock_status(state, 'LOCK 2')}")
    L += R("LOCK 3 - NLI (step 25's models) and step 25's pairs scored again")
    for n in state.get("nli") or []:
        l4, rg, d = n["lock4"], n["regression"], n.get("describe") or {}
        L += [f"    {NLI_MODELS[n['model']]} commit {str(d.get('commit', '?'))[:12]}...",
              f"      known pairs {l4['labels_right']} of {l4['pairs']}; alone vs batch {l4['batch_max_diff']:.1e}; "
              f"step 25's {rg['pairs']} pairs again: max diff {rg['max_diff']:.1e} (<= {REGRESS_ATOL})",
              ("      finished earlier: re-used" if n.get("resumed") else
               f"      {n.get('pairs_per_second', 0):,.0f} pairs/s, {n.get('seconds', 0) / 60:.1f} min")]
    L.append(f"    {lock_status(state, 'LOCK 3')}")
    L += R("LOCK 4 - the table; E_gold beside E on the same answers (label-free)")
    if state.get("lock4"):
        L.append(f"    {state['lock4']['rows']:,} answers with gold evidence; E_gold in [0, 1]")
        L.append(f"    {'':<16}{'n':>7}   E_gold 25/50/75%        E (step 25) 25/50/75%")
        for k, (n, g, e) in state["quantiles"].items():
            L.append(f"    {k:<16}{n:>7,}   " + " ".join(f"{v:.3f}" for v in g) + "     "
                     + " ".join(f"{v:.3f}" for v in e))
    L.append(f"    {lock_status(state, 'LOCK 4')}")
    L += R("PHASE T (Ankur's rule: flagged)")
    L += ["    - Read: techqa v1.0's grounded passages (sealed; Phase T complete). Nothing in Phase T",
          "      is written. No correctness or mode label is read.",
          "    - A6: counts, digests and quantiles only - no question, answer, passage, gold or qid."]
    L += R("WRITTEN")
    for name, sha, how in state.get("written", []):
        L.append(f"    {sha}  tables/{name}  ({how})")
    L.append(f"    wall clock {state.get('seconds', 0) / 60:.1f} min")
    L += ["", "=" * 78, "  " + "   ".join(f"{k} {lock_status(state, k)}" for k in LOCK_ORDER)]
    if state["status"] == "COMPLETE":
        L.append("  RESULT: PASS - STEP 26 COMPLETE. Send this report to Claude.")
    else:
        lock, msg = state["failure"] or ("ERROR", "unknown")
        L += [f"  RESULT: FAIL at {lock} - {msg}", "  No table written. Send this report to Claude."]
        if state.get("traceback"):
            L += ["", state["traceback"]]
    L += ["", f"  Fetch this report:  {GET_CMD}", "=" * 78]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------
# Modal
# ------------------------------------------------------------------------------------
if modal is not None:
    _image = (
        modal.Image.debian_slim(python_version=m25b.PYTHON_VERSION)
        .pip_install(*m25b.PIP_PINS)
        .env({"DISABLE_TQDM": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HOME": m25b.HF_MOUNT,
              "TOKENIZERS_PARALLELISM": "false"})
        .add_local_dir(str(CODE_ROOT / "src"), remote_path=f"{REMOTE_ROOT}/src",
                       ignore=["**/__pycache__/**", "**/*.pyc"])
    )
    for _n in (STEP24[0], STEP25B[0], T3A[0]):
        _image = _image.add_local_file(str(CODE_ROOT / "scripts" / _n), remote_path=f"{REMOTE_ROOT}/scripts/{_n}")
    _corpus_vol = modal.Volume.from_name(m25b.CORPUS_VOLUME, version=2)
    _data_vol = modal.Volume.from_name(m25b.DATA_VOLUME)
    _outputs_vol = modal.Volume.from_name(m25b.OUTPUTS_VOLUME)
    _hf_vol = modal.Volume.from_name(m25b.HF_VOLUME)
    app = modal.App(APP_NAME, image=_image)

    @app.function(gpu="A100-40GB", cpu=4.0, memory=32768, timeout=3 * 3600,
                  volumes={f"{REMOTE_ROOT}/corpus": _corpus_vol, f"{REMOTE_ROOT}/data": _data_vol,
                           f"{REMOTE_ROOT}/outputs": _outputs_vol, m25b.HF_MOUNT: _hf_vol})
    def gold_remote() -> dict:
        def make(paths: Paths, key: str):
            folder, rec = m25b.resolve_model(paths, key, m25b.hub_download)
            return m25b.HFModel(folder, rec)
        try:
            return run(Path(REMOTE_ROOT), make)
        finally:
            for v in (_data_vol, _outputs_vol, _hf_vol):
                v.commit()

    @app.local_entrypoint()
    def main() -> None:
        print(f"Step 26 on Modal (app {APP_NAME}), one A100, about 20-30 min (use --detach).")
        s = gold_remote.remote()
        print(f"\nStep 26 {s['status']}" + (f" at {s['failure'][0]}" if s["failure"] else ""))
        print(f"Fetch the report:\n    {GET_CMD}")


# ------------------------------------------------------------------------------------
# --test: step 25b's invented world after a full run, plus invented Phase C caches,
# an rc.wikipedia file and v1.0 records
# ------------------------------------------------------------------------------------
def _rec(dataset: str, qid: str, question: str, golds: Sequence[str], passages: Sequence[str] = ()):
    return data.QARecord(dataset=dataset, qid=qid, question=question, gold_answers=list(golds),
                         evidence_passages=list(passages))


class _World:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.w = m25b._World(self.root)
        self.w.write_25a(self.rows())
        out = self.w.run()
        assert out["status"] == "COMPLETE", self.w.report()
        self.paths = Paths(self.root)
        rec = self.paths.out(STEP25_RECORD[0])
        self.tqa_path = self.root / "tqa_wiki.parquet"
        self.write_wiki()
        self.frozen: List[list] = []
        self.setup = Setup(
            step25_record=m25b.sha256_file(rec), tqa_found=3, tqa=(5, 4), hqa=(5, 4), grounded=2, regress_n=12,
            batch=4, load_records=self.load, cache_files=lambda: [Path("tq.json"), Path("hq.json")],
            assert_frozen=lambda ps: self.frozen.append(list(ps)), tqa_file=lambda d: self.tqa_path,
            tqa_pin=(self.tqa_path.stat().st_size, m25b.sha256_file(self.tqa_path)),
            techqa_loader=self.techqa, s25=self.w.setup)

    @staticmethod
    def rows() -> List[dict]:
        spec = [("fact", "triviaqa", f"tq{i}", f"{m25b.SECRET} who sang about the volcano {i}?",
                 f"the volcano singer {i}") for i in range(4)]
        spec += [("fact", "hotpotqa", f"hq{i}", f"{m25b.SECRET} which glacier is near harbor {i}?",
                  f"glacier {i}") for i in range(4)]
        spec += [("fact", "commonsenseqa", "cs0", f"{m25b.SECRET} where is a lantern?", "a shelf")]
        spec += [("techqa", "techqa_physics", f"phy_{i:05d}", f"{m25b.SECRET} what is the quasar {i}?",
                  f"a quasar year {1900 + i}") for i in range(3)]
        out = []
        for arm in ("llada", "dream"):
            for s, d, q, qu, a in spec:
                if arm == "dream" and q == "tq3":
                    continue                          # Dream's TriviaQA set is a subset, as in Phase C
                out.append(OrderedDict([("set", s), ("arm", arm), ("dataset", d), ("qid", q), ("question", qu),
                                        ("answer", a), ("query", ev.query_text(qu, a)),
                                        ("hypothesis", ev.hypothesis(qu, a))]))
        return out

    def load(self, name: str, n: int) -> list:
        if name == "triviaqa":       # tqx is excluded by clean_records; tq4 lies beyond the first 4 kept
            recs = [_rec("triviaqa", f"tq{i}", f"{m25b.SECRET} who sang about the volcano {i}?",
                         [f"singer {i}", f"the singer {i}"]) for i in range(5)]
            return recs[:1] + [_rec("triviaqa", "tqx", "Who?", ["singer 9"])] + recs[1:]
        return [_rec("hotpotqa", f"hq{i}", f"{m25b.SECRET} which glacier is near harbor {i}?", [f"glacier {i}"],
                     [] if i == 2 else [f"Glacier {i}: The glacier {i} is cold.", f"Harbor {i}: It lies near harbor {i}."])
                for i in range(5)]

    def write_wiki(self) -> None:
        pages = {f"tq{i}": [(f"Volcano {i}", f"Intro line.\nThe volcano song was sung by singer {i} in 1900.\nOther.")]
                 for i in range(3)}
        pages["tq3"] = [("Nothing", "No answer here at all.")]
        t3a._write_parquet(self.tqa_path, t3a._wiki_rows(pages))

    def techqa(self):
        recs = {f"phy_{i:05d}": data._norm_techqa({
            "qid": f"phy_{i:05d}", "domain": "physics", "question": f"what is the quasar {i}?",
            "gold_answers": [f"quasar {i}"],
            "source": ({"kind": "grounded", "title": f"Quasar {i}", "passage": f"A quasar {i} is bright."}
                       if i < 2 else {"kind": "computed"})}) for i in range(3)}
        return recs, {"manifest_sha256": "f" * 64, "items": 3, "kinds": {"grounded": 2, "computed": 1}}

    def make_model(self, paths: Paths, key: str):
        return self.w.make_model(paths)(key)

    def run(self, setup: Optional[Setup] = None) -> dict:
        return run(self.root, self.make_model, setup or self.setup, log=lambda s: None)

    def report(self) -> str:
        return self.paths.report.read_text(encoding="utf-8")


class TestParts(unittest.TestCase):

    def test_pins(self):
        for n, pin in (STEP25B, STEP24, T3A):
            self.assertEqual(lf_sha256(CODE_ROOT / "scripts" / n), pin)
        self.assertEqual(m25b.STEP24, STEP24)
        self.assertEqual((TQA_FOUND, TQA_N, TQA_TAKE, HQA_N, HQA_TAKE, GROUNDED), (2910, 7500, 3750, 15000, 7500, 1279))
        self.assertEqual(t3a.TQA_WIKIPEDIA.sha256, "59dcbdde6c1b67b4ef0b7e2591ce682200d32b523cd311e83721716489c104c8")
        self.assertEqual([p.take for p in t3a.PHASE_C], [TQA_TAKE, HQA_TAKE])
        self.assertEqual([p.n for p in t3a.PHASE_C], [TQA_N, HQA_N])


class TestRun(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="step26_"))
        self.w = _World(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fails(self, lock: str, needle: str, setup: Optional[Setup] = None) -> str:
        out = self.w.run(setup)
        rep = self.w.report()
        self.assertEqual(out["status"], "INCOMPLETE", rep)
        self.assertIn(f"RESULT: FAIL at {lock}", rep)
        self.assertIn(needle, rep)
        self.assertFalse(self.w.paths.out(OUT_TABLE).exists())
        return rep

    def test_pass(self):
        out = self.w.run()
        rep = self.w.report()
        self.assertEqual(out["status"], "COMPLETE", rep)
        import pyarrow.parquet as pq
        t = pq.read_table(str(self.w.paths.out(OUT_TABLE))).to_pydict()
        got = Counter((a, d) for a, d in zip(t["arm"], t["dataset"]))
        # TriviaQA: tq0-2 found (tq3 has no answer-bearing sentence); HotpotQA: hq2 has no facts;
        # CommonsenseQA and the computed item have none
        self.assertEqual(got, Counter({("llada", "triviaqa"): 3, ("dream", "triviaqa"): 3, ("llada", "hotpotqa"): 3,
                                       ("dream", "hotpotqa"): 3, ("llada", "techqa_physics"): 2,
                                       ("dream", "techqa_physics"): 2}))
        stub, stub_s = m25b.StubNLI(), m25b.StubNLI(scale=0.7)
        rows = self.w.w.rows
        recs = {r.qid: r for r in self.w.load("hotpotqa", 5)}
        for i, row in enumerate(t["row"]):
            r = rows[row]
            if r["dataset"] == "triviaqa":
                k = int(r["qid"][2:])
                prem = f"Volcano {k}: The volcano song was sung by singer {k} in 1900."
            elif r["dataset"] == "hotpotqa":
                prem = "\n".join(recs[r["qid"]].evidence_passages)
            else:
                k = int(r["qid"][-1])
                prem = f"Quasar {k}: A quasar {k} is bright."
            self.assertEqual(t["premise_sha256"][i], sha256_bytes(prem.encode()))
            p = stub.probs([prem], [r["hypothesis"]])[0]
            self.assertAlmostEqual(t["E_gold"][i], 1 - p[0], places=6)
            self.assertAlmostEqual(t["E_gold_contra"][i], p[2] - p[0], places=6)
            self.assertAlmostEqual(t["E_gold_snli"][i], 1 - stub_s.probs([prem], [r["hypothesis"]])[0][0], places=6)
        self.assertIn("step 25's 12 pairs again", rep)
        self.assertIn("left out: no answer-bearing sentence 1", rep)
        self.assertEqual(self.w.frozen, [[Path("tq.json"), Path("hq.json")]])
        for s in (m25b.SECRET, "volcano singer", "Quasar 0", "phy_00000", "tq1"):
            self.assertNotIn(s, rep)
        self.assertEqual(self.w.run()["status"], "COMPLETE")
        self.assertIn("finished earlier: re-used", self.w.report())
        self.assertIn("(unchanged)", self.w.report())

    def test_step25_pin(self):
        self.fails("LOCK 1", "is not step 25's record", replace(self.w.setup, step25_record="0" * 64))

    def test_step25_table(self):
        p = self.w.paths.out(m25b.OUT_EVIDENCE)
        p.write_bytes(p.read_bytes() + b"x")
        self.fails("LOCK 1", "differs from step 25's record")

    def test_frozen(self):
        def stop(ps):
            raise SystemExit("changed")
        self.fails("LOCK 1", "the Phase C caches", replace(self.w.setup, assert_frozen=stop))

    def test_tqa_pin(self):
        self.fails("LOCK 1", "rc.wikipedia file is not T3a's pin", replace(self.w.setup, tqa_pin=(1, "0" * 64)))

    def test_model_record(self):
        self.w.paths.model_record("snli").unlink()
        self.fails("LOCK 1", "record of MoritzLaurer")

    def test_tqa_count(self):
        self.fails("LOCK 2", "finds 3 TriviaQA evidence sentences, not T3a's 4", replace(self.w.setup, tqa_found=4))

    def test_selection(self):
        self.fails("LOCK 2", "LLaDA's triviaqa questions are not step 11's selection", replace(self.w.setup, tqa=(5, 5)))

    def test_not_selected(self):
        self.fails("LOCK 2", "not in step 11's selection", replace(self.w.setup, hqa=(5, 3)))

    def test_grounded(self):
        self.fails("LOCK 2", "not the 3 grounded items", replace(self.w.setup, grounded=3))

    def test_regression(self):
        orig = regression_pairs

        def bent(paths, inp, setup):
            r = orig(paths, inp, setup)
            r["primary"] = r["primary"] + 1e-3
            return r
        with mock.patch(f"{__name__}.regression_pairs", bent):
            self.fails("LOCK 3", "scored again differ")

    def test_lock4_model(self):
        self.w.w.model_kw = {"wrong": True}
        self.fails("LOCK 3", "known pairs not given their label")

    def test_range(self):
        with mock.patch.object(m25b.StubNLI, "probs", lambda self, p, h, batch_size=64: np.tile([1.5, -0.25, -0.25], (len(p), 1))):
            out = self.w.run()
        self.assertEqual(out["status"], "INCOMPLETE")

    def test_write_once(self):
        self.w.paths.out(OUT_RECORD).write_bytes(b"other")
        self.fails("WRITE", "already exists with other content")


def run_tests() -> int:
    suite = unittest.TestSuite()
    for c in (TestParts, TestRun):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(c))
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    print("\nRESULT: " + ("ALL TESTS PASS" if res.wasSuccessful() else "TESTS FAILED"))
    return 0 if res.wasSuccessful() else 1


def cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 26 - the gold-evidence upper bound")
    ap.add_argument("--test", action="store_true", help="run the tests (no data needed)")
    if ap.parse_args(argv).test:
        return run_tests()
    print(f"Step 26 runs on Modal:\n    modal run --detach scripts\\{Path(__file__).name}")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
