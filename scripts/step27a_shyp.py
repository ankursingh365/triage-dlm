"""TRIAGE - Step 27a: S-hyp, the declarative-hypothesis sensitivity row (24a amendment A1).

Design: claude/step27-design.md (approved by Ankur 2026-11-26, 27.D1-D3 = (A)) section 1;
amendment A1 (claude/step24a-preregistration.md section 13): added after the label-free E /
E_gold distributions were seen, before any AUROC; not pre-registered. It never replaces the
registered analysis.

    python scripts\\step27a_shyp.py --test        laptop, about a minute
    modal run --detach scripts\\step27a_shyp.py    Modal, one A100, ~30-40 min, ~$2

The registered method of steps 25 and 26 with one change, the hypothesis:

    "The answer to <question> is <answer>."   (question whitespace-collapsed, trailing "?" removed)

scored by the primary NLI model only (27.D1 (A)) on (i) step 25's main 5 passages of every
answer (de-duplicated, primary index) and (ii) step 26's gold premise of every covered answer.

LOCK 1  inputs: 25a's answers; step 25's record and tables; step 26's record (its pin) and
        table = the record; the primary model's record (step 25's commit)
LOCK 2  pairs: every answer's main passages taken from step 25's passages table; the registered
        E recomputed from that table = step 25's E for every answer (so the passages are the
        registered ones); step 26's premises rebuilt by step 26's own code = its premise sha256
        for every covered answer
LOCK 3  NLI: step 25's LOCK 4 and step 25's 200 pairs scored again (step 26's checks)
LOCK 4  table: E_hyp for every answer, E_gold_hyp for every covered one, in [0, 1]; written once

No AUROC (step 27b). A6: counts, digests and label-free quantiles only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import re
import shutil
import sys
import tempfile
import time
import traceback
import unittest
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence
from unittest import mock

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None

REMOTE_ROOT = "/root/triage"
IN_MODAL = modal is not None and not modal.is_local()
CODE_ROOT = Path(REMOTE_ROOT) if IN_MODAL else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

import numpy as np  # noqa: E402

STEP26 = ("step26_gold_evidence.py", "22998f0a640baaf0cce0b2c5bab87412f4c263bfbe1ecb564608af17b2dfaa01")
STEP26_RECORD = ("step26_gold_evidence.json", "a6a2c0607da3817bbaa6f556344eed8cfe12aa31315288078d3bf2fcbd50f5fe")
_MISSING = object()


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; step 27a imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"Step 27a must use the code that made the earlier steps.")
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


m26 = load_pinned("step26_for_27a", CODE_ROOT / "scripts" / STEP26[0], STEP26[1])
m25b, t3a, ev = m26.m25b, m26.t3a, m26.ev

STEP = "27a"
APP_NAME = "triage-step27a"
DESIGN = ("claude/step27-design.md (approved 2026-11-26, 27.D1-D3 = (A)); 24a amendment A1 (S-hyp: "
          "added after the label-free distributions, before any AUROC; not pre-registered)")
FORMAT = "triage-step27a/1"
LABEL = "S-hyp (added after label-free distributions, before any AUROC; not pre-registered)"
LockFailure, FAILURES = m25b.LockFailure, m25b.FAILURES
MODEL = "primary"                              # 27.D1 (A)
REPORT = "step27a_shyp.txt"
OUT_TABLE, OUT_PAIRS, OUT_RECORD = "step27a_shyp.parquet", "step27a_shyp_pairs.parquet", "step27a_shyp.json"
GET_CMD = f"modal volume get --force {m25b.OUTPUTS_VOLUME} {REPORT} ."
LOCK_ORDER = ("LOCK 1", "LOCK 2", "LOCK 3", "LOCK 4")
_Q_END = re.compile(r"[\s?]+$")


def hypothesis_hyp(question: str, answer: str) -> str:
    """Amendment A1: "The answer to <question> is <answer>." (an empty answer kept, 24a D4)."""
    q = _Q_END.sub("", ev.collapse(question))
    return f"The answer to {q} is {ev.collapse(answer)}."


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclass
class Setup:
    step26_record: str = STEP26_RECORD[1]
    s26: object = field(default_factory=lambda: m26.Setup())


class Paths(m26.Paths):
    def __init__(self, root: Path):
        super().__init__(root)
        self.gold_hf = self.hf                       # step 26's rc.wikipedia copy, reused
        self.work = self.root / "data" / "step27a"
        self.report = self.root / "outputs" / REPORT

    def nli(self, key: str) -> Path:
        return self.work / f"shyp_nli_{key}.npy"


def read_step26(paths: Paths, setup: Setup) -> dict:
    p = paths.out(STEP26_RECORD[0])
    if not p.exists():
        raise LockFailure("LOCK 1", f"{p.name} is missing: step 26 first")
    raw = p.read_bytes()
    if sha256_bytes(raw) != setup.step26_record:
        raise LockFailure("LOCK 1", f"{p.name} is not step 26's record (its pin)")
    rec = json.loads(raw.decode("utf-8"))
    if m25b.sha256_file(paths.out(m26.OUT_TABLE)) != rec["files"][m26.OUT_TABLE]:
        raise LockFailure("LOCK 1", f"{m26.OUT_TABLE} differs from step 26's record")
    return rec


def main_passages(paths: Paths, n_rows: int) -> Dict[int, List[int]]:
    """Each answer's registered 5: primary index, de-duplicated rank 1-5, in that order."""
    import pyarrow.parquet as pq
    t = pq.read_table(str(paths.out(m25b.OUT_PASSAGES)),
                      columns=["row", "index", "pid", "dedup_rank", "p_entail"]).to_pydict()
    out: Dict[int, List[tuple]] = {r: [] for r in range(n_rows)}
    for r, ix, pid, dr, pe in zip(t["row"], t["index"], t["pid"], t["dedup_rank"], t["p_entail"]):
        if ix == "primary" and 1 <= dr <= ev.K_PRIMARY:
            out[int(r)].append((int(dr), int(pid), float(pe)))
    return {r: sorted(v) for r, v in out.items()}


def run(root: Path, make_model: Callable[[Paths, str], object], setup: Optional[Setup] = None,
        log: Callable[[str], None] = print) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    setup = setup or Setup()
    paths = Paths(root)
    t0 = time.time()
    state: dict = {"status": "INCOMPLETE", "failure": None, "written": [], "started": m25b.now_utc()}
    try:
        s26 = setup.s26
        inp = m25b.read_inputs(paths, s26.s25, rehash=False)
        m26.read_step25(paths, s26)
        read_step26(paths, setup)
        if not paths.model_record(MODEL).exists():
            raise LockFailure("LOCK 1", f"step 25's record of {m25b.NLI_MODELS[MODEL]} is missing")
        state["inp"], state["lock1"] = inp, "PASS"

        # LOCK 2 - the pairs are the registered ones
        n = len(inp.rows)
        mains = main_passages(paths, n)
        e25 = np.asarray(pq.read_table(str(paths.out(m25b.OUT_EVIDENCE)), columns=["E", "n_passages"])
                         .to_pydict()["E"], dtype=np.float64)
        npass = pq.read_table(str(paths.out(m25b.OUT_EVIDENCE)), columns=["n_passages"]).to_pydict()["n_passages"]
        for r in range(n):
            m = mains[r]
            if len(m) != int(npass[r]) or [d for d, _p, _e in m] != list(range(1, len(m) + 1)):
                raise LockFailure("LOCK 2", "step 25's passages table does not hold an answer's main passages")
            again = 1.0 - max((e for _d, _p, e in m), default=0.0) if m else 1.0
            if abs(again - e25[r]) > 1e-6:
                raise LockFailure("LOCK 2", "the registered E recomputed from step 25's passages is not step 25's E")
        tqa = setup.s26.tqa_file(paths.gold_hf)
        why = t3a.verify_file(Path(tqa), *setup.s26.tqa_pin)
        if why:
            raise LockFailure("LOCK 1", f"TriviaQA's rc.wikipedia file is not T3a's pin ({why})")
        prem_gold, _info = m26.gold_premises(inp.rows, setup.s26, Path(tqa))
        g = pq.read_table(str(paths.out(m26.OUT_TABLE)), columns=["row", "premise_sha256"]).to_pydict()
        gold_rows = [int(x) for x in g["row"]]
        if [i for i, p in enumerate(prem_gold) if p] != gold_rows:
            raise LockFailure("LOCK 2", "the answers with gold evidence are not step 26's")
        for r_, sha in zip(gold_rows, g["premise_sha256"]):
            if sha256_bytes(prem_gold[r_].encode()) != sha:
                raise LockFailure("LOCK 2", "a rebuilt gold premise differs from step 26's sha256")
        pids = np.asarray(sorted({p for m in mains.values() for _d, p, _e in m}), dtype=np.int64)
        texts = m25b.fetch_passages(paths, inp, pids)
        hyp = [hypothesis_hyp(r["question"], r["answer"]) for r in inp.rows]
        pairs = [(r, p) for r in range(n) for _d, p, _e in mains[r]] + [(r, -1) for r in gold_rows]
        P = [ev.premise(texts[p]["title"], texts[p]["text"]) if p >= 0 else prem_gold[r] for r, p in pairs]
        H = [hyp[r] for r, _p in pairs]
        state["pairs"] = {"retrieved": len(pairs) - len(gold_rows), "gold": len(gold_rows)}
        state["lock2"] = "PASS"

        # LOCK 3 - the NLI, by step 26's own checks
        digest = sha256_bytes(json.dumps({"inputs": inp.shas, "step26": setup.step26_record,
                                          "code": lf_sha256(Path(__file__)),
                                          "pairs": sha256_bytes(json.dumps(pairs).encode()),
                                          "hyp": sha256_bytes("\n\0".join(H).encode())},
                                         sort_keys=True).encode())
        reg = m26.regression_pairs(paths, inp, s26)
        model = make_model(paths, MODEL)
        probs, res = m26.score(paths, s26, MODEL, model, P, H, reg, digest)
        state["nli"], state["lock3"] = res, "PASS"

        # LOCK 4 - the features and the tables
        probs = probs.astype(np.float64)
        best = np.zeros(n)
        bestc = np.zeros(n)
        has = np.zeros(n, dtype=bool)
        gold = np.full(n, np.nan)
        gold_c = np.full(n, np.nan)
        for i, (r, p) in enumerate(pairs):
            if p < 0:
                gold[r], gold_c[r] = 1.0 - probs[i, 0], probs[i, 2] - probs[i, 0]
            else:
                if not has[r] or probs[i, 0] > best[r]:
                    best[r] = probs[i, 0]
                bestc[r] = max(bestc[r], probs[i, 2]) if has[r] else probs[i, 2]
                has[r] = True
        e_hyp = np.where(has, 1.0 - best, 1.0)
        e_hyp_c = np.where(has, bestc - best, 0.0)
        for name, x in (("E_hyp", e_hyp), ("E_gold_hyp", gold[~np.isnan(gold)])):
            if not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
                raise LockFailure("LOCK 4", f"{name} outside [0, 1]")
        keys = ("set", "arm", "dataset", "qid")
        cols = OrderedDict([("row", np.arange(n, dtype=np.int64))] + [(k, [r[k] for r in inp.rows]) for k in keys]
                           + [("E_hyp", e_hyp), ("E_hyp_contra", e_hyp_c), ("E_gold_hyp", gold),
                              ("E_gold_hyp_contra", gold_c), ("analysis", ["S-hyp"] * n)])
        pc = OrderedDict([("row", np.asarray([r for r, _p in pairs], dtype=np.int64)),
                          ("pid", np.asarray([p for _r, p in pairs], dtype=np.int64)),
                          ("p_entail", probs[:, 0]), ("p_neutral", probs[:, 1]), ("p_contra", probs[:, 2])])

        def pbytes(c):
            b = io.BytesIO()
            pq.write_table(pa.table(c), b, compression="zstd")
            return b.getvalue()
        tb, pb = pbytes(cols), pbytes(pc)
        state["quantiles"] = quantiles(inp.rows, e25, e_hyp, paths, gold)
        state["lock4"] = {"rows": n, "gold": int((~np.isnan(gold)).sum())}
        record = OrderedDict([
            ("format", FORMAT), ("step", STEP), ("design", DESIGN), ("label", LABEL),
            ("hypothesis", "The answer to <question> is <answer>."),
            ("code", OrderedDict([("scripts/step27a_shyp.py", lf_sha256(Path(__file__))),
                                  (f"scripts/{STEP26[0]}", STEP26[1])])),
            ("inputs", OrderedDict(list(inp.shas.items()) + [(STEP26_RECORD[0], setup.step26_record),
                                                            (m26.STEP25_RECORD[0], s26.step25_record)])),
            ("model", json.loads(paths.model_record(MODEL).read_text(encoding="utf-8"))["commit"]),
            ("pairs", state["pairs"]), ("lock3", {k: res[k] for k in ("lock4", "regression")}),
            ("files", OrderedDict([(OUT_TABLE, sha256_bytes(tb)), (OUT_PAIRS, sha256_bytes(pb))]))])
        rb = m25b.json_bytes(record)
        outs = ((OUT_TABLE, tb), (OUT_PAIRS, pb), (OUT_RECORD, rb))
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


def quantiles(rows, e25, e_hyp, paths: Paths, gold_hyp) -> "OrderedDict":
    """Label-free medians: registered E vs E_hyp (all answers); E_gold vs E_gold_hyp (covered)."""
    import pyarrow.parquet as pq
    g = pq.read_table(str(paths.out(m26.OUT_TABLE)), columns=["row", "E_gold"]).to_pydict()
    eg = np.full(len(rows), np.nan)
    eg[np.asarray(g["row"], dtype=np.int64)] = g["E_gold"]
    out: "OrderedDict" = OrderedDict()
    for arm in ("llada", "dream"):
        for s in ("triviaqa", "hotpotqa", "commonsenseqa", "techqa"):
            m = np.asarray([r["arm"] == arm and (r["dataset"] == s or (s == "techqa" and r["set"] == "techqa"))
                            for r in rows])
            if not m.any():
                continue
            mg = m & ~np.isnan(gold_hyp)
            med = lambda x, k: float(np.median(x[k])) if k.any() else float("nan")
            out[f"{arm} {s}"] = (int(m.sum()), med(e25, m), med(e_hyp, m), int(mg.sum()), med(eg, mg),
                                 med(gold_hyp, mg))
    return out


def lock_status(state: dict, lock: str) -> str:
    f = state.get("failure")
    if f and f[0] == lock:
        return "FAIL"
    return "PASS" if state.get({"LOCK 1": "lock1", "LOCK 2": "lock2", "LOCK 3": "lock3",
                                "LOCK 4": "lock4"}[lock]) else "NOT RUN"


def render_report(state: dict, setup: Setup) -> str:
    R = m25b._rule
    L = ["=" * 78, "  TRIAGE - step 27a: S-hyp, the declarative-hypothesis sensitivity row",
         f"  {state['started']}   python {sys.version.split()[0]}", "=" * 78, "",
         f"  {LABEL}.", "  It never replaces the registered analysis (24a section 13). No AUROC here (step 27b).",
         f"  Code: this script {lf_sha256(Path(__file__))[:16]}...; step 26 {STEP26[1][:12]}... imported (= its pin)",
         '  Hypothesis: "The answer to <question> is <answer>."; model: microsoft/deberta-large-mnli (27.D1)']
    L += R("LOCK 1 - the inputs")
    if state.get("lock1"):
        L += [f"    25a's answers, step 25's record and tables, step 26's record {setup.step26_record[:16]}... "
              f"(its pin) and table", "    the primary model's record (step 25's commit)"]
    L.append(f"    {lock_status(state, 'LOCK 1')}")
    L += R("LOCK 2 - the pairs are the registered ones")
    if state.get("lock2"):
        p = state["pairs"]
        L += ["    every answer's main 5 from step 25's table; the registered E recomputed = step 25's E",
              "    step 26's gold premises rebuilt by its own code = its sha256, answer for answer",
              f"    pairs: retrieved {p['retrieved']:,}, gold {p['gold']:,}"]
    L.append(f"    {lock_status(state, 'LOCK 2')}")
    L += R("LOCK 3 - NLI")
    n = state.get("nli")
    if n:
        L += [f"    known pairs {n['lock4']['labels_right']} of {n['lock4']['pairs']}; alone vs batch "
              f"{n['lock4']['batch_max_diff']:.1e}; step 25's {n['regression']['pairs']} pairs again: max diff "
              f"{n['regression']['max_diff']:.1e}",
              ("    finished earlier: re-used" if n.get("resumed") else
               f"    {n.get('pairs_per_second', 0):,.0f} pairs/s, {n.get('seconds', 0) / 60:.1f} min")]
    L.append(f"    {lock_status(state, 'LOCK 3')}")
    L += R("LOCK 4 - the table; medians, registered beside S-hyp (label-free)")
    if state.get("lock4"):
        L.append(f"    {'':<20}{'n':>7}  E (reg.)  E_hyp   {'n gold':>7}  E_gold (reg.)  E_gold_hyp")
        for k, (a, e, h, b, g, gh) in state["quantiles"].items():
            L.append(f"    {k:<20}{a:>7,}  {e:7.3f}  {h:6.3f}   {b:>7,}  {g:12.3f}  {gh:10.3f}")
    L.append(f"    {lock_status(state, 'LOCK 4')}")
    L += R("PHASE T (Ankur's rule: flagged)")
    L += ["    - techqa answers come through 25a's file and grounded passages through step 26's code;",
          "      nothing in Phase T is written; no correctness or mode label is read.",
          "    - A6: counts, digests and medians only."]
    L += R("WRITTEN")
    for name, sha, how in state.get("written", []):
        L.append(f"    {sha}  tables/{name}  ({how})")
    L.append(f"    wall clock {state.get('seconds', 0) / 60:.1f} min")
    L += ["", "=" * 78, "  " + "   ".join(f"{k} {lock_status(state, k)}" for k in LOCK_ORDER)]
    if state["status"] == "COMPLETE":
        L.append("  RESULT: PASS - STEP 27a COMPLETE. Send this report to Claude.")
    else:
        lock, msg = state["failure"] or ("ERROR", "unknown")
        L += [f"  RESULT: FAIL at {lock} - {msg}", "  No table written. Send this report to Claude."]
        if state.get("traceback"):
            L += ["", state["traceback"]]
    L += ["", f"  Fetch this report:  {GET_CMD}", "=" * 78]
    return "\n".join(L) + "\n"


if modal is not None:
    _image = (
        modal.Image.debian_slim(python_version=m25b.PYTHON_VERSION)
        .pip_install(*m25b.PIP_PINS)
        .env({"DISABLE_TQDM": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HOME": m25b.HF_MOUNT,
              "TOKENIZERS_PARALLELISM": "false"})
        .add_local_dir(str(CODE_ROOT / "src"), remote_path=f"{REMOTE_ROOT}/src",
                       ignore=["**/__pycache__/**", "**/*.pyc"])
    )
    for _n in (m26.STEP24[0], m26.STEP25B[0], m26.T3A[0], STEP26[0]):
        _image = _image.add_local_file(str(CODE_ROOT / "scripts" / _n), remote_path=f"{REMOTE_ROOT}/scripts/{_n}")
    _corpus_vol = modal.Volume.from_name(m25b.CORPUS_VOLUME, version=2)
    _data_vol = modal.Volume.from_name(m25b.DATA_VOLUME)
    _outputs_vol = modal.Volume.from_name(m25b.OUTPUTS_VOLUME)
    _hf_vol = modal.Volume.from_name(m25b.HF_VOLUME)
    app = modal.App(APP_NAME, image=_image)

    @app.function(gpu="A100-40GB", cpu=4.0, memory=32768, timeout=3 * 3600,
                  volumes={f"{REMOTE_ROOT}/corpus": _corpus_vol, f"{REMOTE_ROOT}/data": _data_vol,
                           f"{REMOTE_ROOT}/outputs": _outputs_vol, m25b.HF_MOUNT: _hf_vol})
    def shyp_remote() -> dict:
        def make(paths, key):
            folder, rec = m25b.resolve_model(paths, key, m25b.hub_download)
            return m25b.HFModel(folder, rec)
        try:
            return run(Path(REMOTE_ROOT), make)
        finally:
            for v in (_data_vol, _outputs_vol, _hf_vol):
                v.commit()

    @app.local_entrypoint()
    def main() -> None:
        print(f"Step 27a on Modal (app {APP_NAME}), one A100, about 30-40 min (use --detach).")
        s = shyp_remote.remote()
        print(f"\nStep 27a {s['status']}" + (f" at {s['failure'][0]}" if s["failure"] else ""))
        print(f"Fetch the report:\n    {GET_CMD}")


# ------------------------------------------------------------------------------------
# --test: step 26's invented world after step 26's run
# ------------------------------------------------------------------------------------
class HypStub(m25b.StubNLI):
    """Step 25b's stub, made to read the declarative form differently (more entailment), so a
    run that scored the registered hypothesis instead would show."""

    def one(self, p: str, h: str) -> np.ndarray:
        v = super().one(p, h)
        if h.startswith("The answer to "):
            v = v * np.array([3.0, 1.0, 1.0])
            v = v / v.sum()
        return v


class _World:
    def __init__(self, root: Path):
        self.g = m26._World(root)
        assert self.g.run()["status"] == "COMPLETE", self.g.report()
        self.root = Path(root)
        self.paths = Paths(self.root)
        self.setup = Setup(step26_record=m25b.sha256_file(self.paths.out(STEP26_RECORD[0])), s26=self.g.setup)

    def make_model(self, paths, key):
        base = self.g.make_model(paths, key)
        return HypStub(base.record, wrong=base.wrong, batchy=base.batchy)

    def run(self, setup: Optional[Setup] = None) -> dict:
        return run(self.root, self.make_model, setup or self.setup, log=lambda s: None)

    def report(self) -> str:
        return self.paths.report.read_text(encoding="utf-8")


class TestParts(unittest.TestCase):

    def test_pin(self):
        self.assertEqual(lf_sha256(CODE_ROOT / "scripts" / STEP26[0]), STEP26[1])
        self.assertEqual(MODEL, "primary")

    def test_hypothesis(self):
        self.assertEqual(hypothesis_hyp(" Who  wrote\nX ? ", " Bob  Smith "), "The answer to Who wrote X is Bob Smith.")
        self.assertEqual(hypothesis_hyp("Which is it??", ""), "The answer to Which is it is .")
        self.assertEqual(hypothesis_hyp("Name the river", "Nile"), "The answer to Name the river is Nile.")


class TestRun(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="step27a_"))
        self.w = _World(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fails(self, lock: str, needle: str, setup: Optional[Setup] = None):
        out = self.w.run(setup)
        rep = self.w.report()
        self.assertEqual(out["status"], "INCOMPLETE", rep)
        self.assertIn(f"RESULT: FAIL at {lock}", rep)
        self.assertIn(needle, rep)
        self.assertFalse(self.w.paths.out(OUT_TABLE).exists())

    def test_pass(self):
        import pyarrow.parquet as pq
        out = self.w.run()
        rep = self.w.report()
        self.assertEqual(out["status"], "COMPLETE", rep)
        t = pq.read_table(str(self.w.paths.out(OUT_TABLE))).to_pydict()
        rows = self.w.g.w.rows
        self.assertEqual(len(t["row"]), len(rows))
        self.assertEqual(set(t["analysis"]), {"S-hyp"})
        stub = HypStub()
        mains = main_passages(self.w.paths, len(rows))
        texts = {i: p for i, p in enumerate(self.w.g.w.passages)}
        g = pq.read_table(str(self.w.paths.out(m26.OUT_TABLE))).to_pydict()
        gold_row = set(g["row"])
        for i, r in enumerate(rows):
            h = hypothesis_hyp(r["question"], r["answer"])
            prem = [ev.premise(texts[p]["title"], texts[p]["text"]) for _d, p, _e in mains[i]]
            want = ev.scores_of(stub.probs(prem, [h] * len(prem)))
            self.assertAlmostEqual(t["E_hyp"][i], want[0], places=6)
            self.assertAlmostEqual(t["E_hyp_contra"][i], want[1], places=6)
            self.assertEqual(t["E_gold_hyp"][i] == t["E_gold_hyp"][i], i in gold_row)
        e25 = pq.read_table(str(self.w.paths.out(m25b.OUT_EVIDENCE))).to_pydict()["E"]
        self.assertTrue(all(a < b for a, b, n_ in zip(t["E_hyp"], e25, [len(mains[k]) for k in range(len(rows))]) if n_))
        self.assertIn(LABEL, rep)
        for s in (m25b.SECRET, "volcano singer", "phy_00000", "tq1"):
            self.assertNotIn(s, rep)
        self.assertEqual(self.w.run()["status"], "COMPLETE")
        self.assertIn("(unchanged)", self.w.report())

    def test_gold_hyp_by_hand(self):
        import pyarrow.parquet as pq
        self.assertEqual(self.w.run()["status"], "COMPLETE")
        t = pq.read_table(str(self.w.paths.out(OUT_TABLE))).to_pydict()
        rows = self.w.g.w.rows
        i = next(k for k, r in enumerate(rows) if r["dataset"] == "techqa_physics" and r["qid"] == "phy_00001")
        p = HypStub().probs(["Quasar 1: A quasar 1 is bright."], [hypothesis_hyp(rows[i]["question"], rows[i]["answer"])])[0]
        self.assertAlmostEqual(t["E_gold_hyp"][i], 1 - p[0], places=6)
        self.assertAlmostEqual(t["E_gold_hyp_contra"][i], p[2] - p[0], places=6)

    def test_step26_pin(self):
        self.fails("LOCK 1", "is not step 26's record", replace(self.w.setup, step26_record="0" * 64))

    def test_step26_table(self):
        p = self.w.paths.out(m26.OUT_TABLE)
        p.write_bytes(p.read_bytes() + b"x")
        self.fails("LOCK 1", "differs from step 26's record")

    def test_registered_e(self):
        orig = main_passages

        def bent(paths, n):
            m = orig(paths, n)
            k = next(r for r, v in m.items() if len(v) >= 2)
            m[k] = [(d, p, e * 0.5) for d, p, e in m[k]]
            return m
        with mock.patch(f"{__name__}.main_passages", bent):
            self.fails("LOCK 2", "registered E recomputed")

    def test_main_count(self):
        orig = main_passages

        def bent(paths, n):
            m = orig(paths, n)
            k = next(r for r, v in m.items() if len(v) >= 2)
            m[k] = m[k][:-1]
            return m
        with mock.patch(f"{__name__}.main_passages", bent):
            self.fails("LOCK 2", "does not hold an answer's main passages")

    def test_gold_premise(self):
        orig = m26.gold_premises

        def bent(rows, setup, path):
            p, info = orig(rows, setup, path)
            k = next(i for i, x in enumerate(p) if x)
            p[k] = p[k] + " changed"
            return p, info
        with mock.patch.object(m26, "gold_premises", bent):
            self.fails("LOCK 2", "differs from step 26's sha256")

    def test_gold_rows(self):
        orig = m26.gold_premises

        def bent(rows, setup, path):
            p, info = orig(rows, setup, path)
            k = next(i for i, x in enumerate(p) if x)
            p[k] = None
            return p, info
        with mock.patch.object(m26, "gold_premises", bent):
            self.fails("LOCK 2", "are not step 26's")

    def test_lock3(self):
        self.w.g.w.model_kw = {"batchy": True}
        self.fails("LOCK 3", "padded batch differ")

    def test_write_once(self):
        self.w.paths.out(OUT_PAIRS).write_bytes(b"other")
        self.fails("WRITE", "already exists with other content")


def run_tests() -> int:
    suite = unittest.TestSuite()
    for c in (TestParts, TestRun):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(c))
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    print("\nRESULT: " + ("ALL TESTS PASS" if res.wasSuccessful() else "TESTS FAILED"))
    return 0 if res.wasSuccessful() else 1


def cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 27a - S-hyp")
    ap.add_argument("--test", action="store_true")
    if ap.parse_args(argv).test:
        return run_tests()
    print(f"Step 27a runs on Modal:\n    modal run --detach scripts\\{Path(__file__).name}")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
