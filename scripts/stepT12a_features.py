#!/usr/bin/env python3
"""
Step T12-2 - the feature table, P, C, TRE and DynHD's evidence on techqa v1.0 (script T12a)
==========================================================================================

    python scripts\\stepT12a_features.py --test
    modal run --detach modal_app.py::run_cpu --script stepT12a_features.py
    modal volume get --force triage-outputs stepT12a_features.txt .

Design: claude/stepT12-design.md (T12.D1-D9, approved by Ankur on 2026-11-18, with D3 = (A)
and D5 = the 20% rule). CPU only, a few minutes; no GPU, no training, no label in any printed
figure and no AUROC (rule 4 of the plan: none before T13).

WHAT IT DOES
============
For every v1.0 answer with a content token, both models (LLaDA 2,423 and Dream 2,406, T11's
`expected`; T12.D1), from its trajectory:

    features      step 19c's table: features.compute (23 features) and label_measures
    echo          q_overlap and copy_run, by 17a's (LLaDA) or 17d's (Dream) functions,
                  through T6d's measure_arm, as at T11
    P, C          Ave Entropy, all positions x all rounds (P = features.e_all_rounds =
                  baselines.ave_entropy) and content positions only (C)
    TRE           baselines.tre and its two variants (content only; uniform weights), 21a
    late regret   features.late_regret, with A1's content guard (23f) and by token id
    evidence      DynHD's a_t, filtered and unfiltered, and the kept counts (src\\dynhd.py,
                  exactly as step 21c)

and, label-free: step 19c's screens on techqa; the share of empty DynHD steps per model and
kind, which decides T12.D5 ("DynHD (unfiltered)" is cross-fitted at T12b if the share
exceeds 20% for any kind of either model); the tokenizers' probes on numbers and code.

THE LOCKS - nothing is written unless all pass
==============================================
LOCK 1  inputs   T11b's own loader: T11's input checks (v1.0, T9's certificate, T8's
                 answers and manifests, T10's results and tables), T11's two tables and
                 counts on T11-2's sha256, T10's sheet rebuilt. The frame = T11's `expected`
LOCK 2  code     T11b, T11, T10, T6d, step 19c and step 21c on their pins; T6d's code check
                 (the 25 certified rule objects, 17a, 17d, 18f); the 23c freeze: no certified
                 object changed in features, baselines, dynhd, logging_patch, gold_match
LOCK 3  files    T6d's eleven checks (file, path, read, question, seed, model, decoder, shape,
                 reconstruction, answer, content) on EVERY answer, not only the wrong ones
LOCK 4  exact    (a) label_measures in T12a's own pass = T6d's pass on every answer, and =
                 T11's row on every wrong answer, with q_overlap and copy_run; (b) P from
                 baselines.ave_entropy = features.e_all_rounds bit for bit; (c) TRE's two
                 implementations agree (21a, relative 1e-9) and every reveal log is valid;
                 (d) the fact-QA regression: a seeded sample of Phase C trajectories per
                 model (200) gives its certified 19c features, 21a TRE scores and 21c
                 evidence again (label measures exactly; P within 1e-6 nats; TRE within a
                 relative 1e-9; the rest within a relative 1e-6, the inexact count printed)
LOCK 5  probes   DynHD's filter on step 21c's probes, on the trajectories' EOS and mask ids,
                 and on number and code probes, where the filter's mask must equal a
                 piece-by-piece re-derivation of its rules, both tokenizers
LOCK 6  table    one row per answer with a content token = T11's `expected`; P, C, TRE and
                 the evidence finite; every file written once

FILES (data Volume, techqa/t12/, written once; T12b pins their sha256)
    t12_features.csv   one row per answer: keys, kind, origin, correct, the features, echo,
                       TRE, late regret, the empty steps
    t12_evidence.npz   arm, dataset, qid, question, a_filtered, a_unfiltered, kept (as 21c)
    t12a.json          every check and summary

BLINDNESS (T12.D8)
    The table holds the definitional measures, from which an answer's mode can be rebuilt:
    Ankur downloads and opens none of these files before T11-3's seal. Reports print counts,
    digests and label-free distributions only.
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import shutil
import sys
import tempfile
import types
import unittest
import zipfile
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
try:
    from src import config                                                  # noqa: E402
except ImportError as exc:                                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                                    # pragma: no cover
        pass

# ===========================================================================
# The earlier steps' code, imported after its pins
# ===========================================================================

T11B_SCRIPT = HERE / "stepT11b_hand_labels.py"
T11B_SHA256 = "ae576f3ffe20c6275bcc74809066f68fd00d8b20474ae9fd36592961dc04bd79"
STEP19C = ("step19c_features.py", "4cfc6c1e0cd629185a75656687e135a873038504cbae4975c88ed14c92f54520")
STEP21C = ("step21c_dynhd_evidence.py",
           "b4468bac51661479b32d85e64a69a639b7a621ddce7b2afae458b9f724d678d9")


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    """A step's module, after the sha256 of its LF text."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; T12a imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"T12a must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


t11b = load_pinned("stepT11b_for_t12a", T11B_SCRIPT, T11B_SHA256)
t11, t10, t6d, t8 = t11b.t11, t11b.t10, t11b.t6d, t11b.t8
try:
    m19c = load_pinned("step19c_for_t12a", HERE / STEP19C[0], STEP19C[1])
    m21c = load_pinned("step21c_for_t12a", HERE / STEP21C[0], STEP21C[1])
    from src import baselines, dynhd, features, freeze, logging_patch      # noqa: E402
    from src import gold_match as gm                                        # noqa: E402
except ImportError as exc:                                                  # pragma: no cover
    print(f"Could not import ({exc}). If it names sklearn: pip install scikit-learn")
    sys.exit(1)

# ===========================================================================
# Constants
# ===========================================================================

DESIGN = "claude/stepT12-design.md (T12.D1-D9, approved 2026-11-18: D3 = (A), D5 = the 20% rule)"
ARMS = t11.ARMS
KINDS = tuple(t11.techqa.KINDS)
DATASETS = tuple(t11.dr.TECHQA)
FACT_DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")
FEATURE_NAMES = tuple(features.FEATURE_NAMES)
LABEL_KEYS = ("stable_top3", "cands_top3", "n_content", "truncated")
ECHO_KEYS = ("q_overlap", "copy_run")
TRE_KEYS = ("tre", "tre_content", "tre_uniform")
LATE_KEYS = ("late_regret", "late_regret_ids")
CSV_KEYS = (("arm", "dataset", "qid", "kind", "origin", "correct") + FEATURE_NAMES + ECHO_KEYS
            + ("truncated",) + TRE_KEYS + LATE_KEYS + ("empty_steps",))
SUMMARY_FORMAT = "techqa-t12a/1"
D5_THRESHOLD = 0.20                 # T12.D5: share of empty DynHD steps, any kind, either model
REGRESS_N = 200                     # T12.D6: Phase C trajectories per model
REGRESS_SEED = "techqa-T12-regression:20260909:"
P_TOL = 1e-6                        # nats: Ave Entropy stored vs recomputed (21a's, 22c's)
TRE_RTOL = 1e-9                     # 21a's IMPL_RTOL
FEAT_RTOL = 1e-6                    # float32 rounding
NUM_PROBES = (" 12345", " 3.14", " -40", " 9.81 m/s^2", " [1, 4, 9]", " print(x)", " x == 2",
              " kJ", " C++")
CODE_MODULES = ("src/features.py", "src/baselines.py", "src/dynhd.py", "src/logging_patch.py",
                "src/gold_match.py")
F19C, R19C = "step19c_features.csv", "step19c_feature_registry.json"
T21A, E21C = "step21a_tre_scores.csv", "step21c_dynhd_evidence.npz"
REPORT = "stepT12a_features.txt"
RUN_CMD = "modal run --detach modal_app.py::run_cpu --script stepT12a_features.py"
GET_CMD = "modal volume get --force triage-outputs stepT12a_features.txt ."
REPORT_ROUNDS = tuple(m21c.REPORT_ROUNDS)

sha256_bytes = t6d.sha256_bytes
file_sha = t6d.file_sha
json_bytes = t6d.json_bytes
write_atomic = t6d.write_atomic
fmt = t6d.fmt


class Stop(RuntimeError):
    """A condition that ends the run; the message says what to do."""


_lines: List[str] = []
QUIET = [False]


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(title: str) -> None:
    del _lines[:]
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T12-2 (T12a): {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if not QUIET[0]:
        print(f"\nSaved to {path}")


def call_hook(fn: Callable, arg, what: str) -> None:
    """The freeze's checks stop with SystemExit; here that becomes a reported STOP."""
    try:
        fn(arg)
    except SystemExit as exc:
        raise Stop(f"{what}: {str(exc).strip()}")


def same(a, b, rtol: float = 0.0, atol: float = 0.0) -> bool:
    """Equal, or within the tolerance; NaN equals NaN."""
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b or abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))


def rel_diff(a, b) -> float:
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b) or a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


# ===========================================================================
# Paths, pins, the design
# ===========================================================================

@dataclass
class Paths:
    data_dir: Path = field(default_factory=lambda: config.DATA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)
    scripts_dir: Path = field(default_factory=lambda: HERE)

    @property
    def p11b(self):
        return t11b.Paths(data_dir=Path(self.data_dir), out_dir=Path(self.out_dir),
                          scripts_dir=Path(self.scripts_dir))

    @property
    def p11(self):
        return self.p11b.p11

    @property
    def p6d(self):
        return self.p11.p6d

    @property
    def t12(self) -> Path:
        return Path(self.data_dir) / "techqa" / "t12"

    @property
    def features_csv(self) -> Path:
        return self.t12 / "t12_features.csv"

    @property
    def evidence(self) -> Path:
        return self.t12 / "t12_evidence.npz"

    @property
    def summary(self) -> Path:
        return self.t12 / "t12a.json"

    def certified(self, name: str) -> Path:
        return Path(self.out_dir) / "tables" / name

    def fact_path(self, arm: str, dataset: str, qid: str) -> Path:
        root = Path(m19c.ROOT[arm]).relative_to(config.DATA_DIR)
        return Path(self.data_dir) / root / m19c.SUBDIR[arm][dataset] / f"{qid}.npz"

    def report(self, name: str) -> Path:
        return Path(self.out_dir) / name

    def rel(self, path: Path) -> str:
        return Path(path).relative_to(Path(self.data_dir)).as_posix()


@dataclass
class Pins:
    t11b: object = field(default_factory=lambda: t11b.Pins())
    assert_frozen: Callable = freeze.assert_frozen
    assert_code: Callable = freeze.assert_code_unchanged


@dataclass
class Design:
    regress_n: int = REGRESS_N
    d5_threshold: float = D5_THRESHOLD
    probes: tuple = tuple(m21c.PROBES)
    num_probes: tuple = NUM_PROBES
    t11b: object = field(default_factory=lambda: t11b.Design())


# ===========================================================================
# LOCK 1 - the inputs; LOCK 2 - the code
# ===========================================================================

@dataclass
class Inputs:
    base: object                                    # T11b's Inputs: T11's inputs and tables
    expected: Dict[str, Dict[str, Tuple[int, int]]]  # arm -> dataset -> (answers, wrong)
    shas: "OrderedDict[str, str]"
    notes: List[str]


def load(paths: Paths, pins: Pins, design: Design, t11_loader: Optional[Callable] = None) -> Inputs:
    base = t11b.load(paths.p11b, pins.t11b, design.t11b, True, t11_loader)
    doc = json.loads(paths.p11.counts.read_bytes().decode("utf-8"))    # its sha256 just checked
    expected = {}
    for arm in ARMS:
        exp = ((doc.get("arms") or {}).get(arm) or {}).get("expected") or {}
        if list(exp) != list(DATASETS):
            raise Stop(f"t11_counts.json holds no `expected` for every {arm} dataset")
        expected[arm] = {d: (int(v[0]), int(v[1])) for d, v in exp.items()}
    return Inputs(base, expected, OrderedDict(base.shas), list(base.notes))


def check_code(paths: Paths, pins: Pins) -> Tuple[object, List[str]]:
    code, lines = t11.check_code(paths.p11, pins.t11b.t11)
    call_hook(pins.assert_code, list(CODE_MODULES), "the 23c freeze")
    head = [f"    scripts\\stepT11b_hand_labels.py   {T11B_SHA256[:16]}... = its pin (it pins T11 "
            f"{t11b.T11_SHA256[:12]}...)",
            f"    scripts\\{STEP19C[0]}       {STEP19C[1][:16]}... = its pin (19c's screens)",
            f"    scripts\\{STEP21C[0]} {STEP21C[1][:16]}... = its pin (21c's probes)"]
    tail = ["    the 23c freeze: no certified object changed in "
            + ", ".join(m.split("/")[-1] for m in CODE_MODULES)]
    return code, head + lines + tail


# ===========================================================================
# LOCK 3 - T6d's eleven checks on every answer
# ===========================================================================

def measure_all(arm: str, inp: Inputs, paths: Paths, code, tok):
    """T6d's measure_arm on every v1.0 answer of one model (not only the wrong ones)."""
    b = inp.base.t11
    view = types.SimpleNamespace(items=b.items, records=b.records, manifests=b.manifests,
                                 answers=b.answers, verdicts=b.verdicts,
                                 wrong={arm: sorted(b.items)})
    return t6d.measure_arm(arm, view, paths.p6d, code, tok)


# ===========================================================================
# The per-answer pass - LOCK 4 (a)-(c)
# ===========================================================================

class ArmTools:
    """One model's tokenizer, DynHD token table and A1 content keyer, made once from the
    first trajectory's EOS and mask ids; every later trajectory must carry the same."""

    def __init__(self, arm: str, tok):
        self.arm, self.tok = arm, tok
        self.ids: Optional[Tuple[int, int]] = None
        self.table = None
        self.key = None
        self.special: frozenset = frozenset()

    def prepare(self, eos: int, mask: int) -> bool:
        if self.ids is None:
            self.ids = (int(eos), int(mask))
            self.table = dynhd.build_token_table(self.tok, extra_special=self.ids)
            self.special = gm.special_token_ids(self.tok, extra=self.ids)
            self.key = gm.content_keyer(self.tok, self.special)
        return self.ids == (int(eos), int(mask))


def read_trajectory(path: Path):
    """(sha256 of the file's bytes, the trajectory)."""
    return sha256_bytes(Path(path).read_bytes()), logging_patch.Trajectory.load(path)


@dataclass
class Computed:
    lab: dict
    feats: dict
    p: float
    tre: Tuple[float, float, float]
    tre_check: Tuple[float, float]
    reveal_problem: Optional[str]
    one_per_round: bool
    late: Tuple[float, float]
    a_filtered: np.ndarray
    a_unfiltered: np.ndarray
    kept: np.ndarray


def compute(traj, tools: ArmTools) -> Computed:
    """Everything T12a measures on one trajectory, by the certified functions."""
    lab = features.label_measures(traj)
    feats = features.compute(traj)
    p = baselines.ave_entropy(traj.entropy)
    content = (traj.final_ids != traj.eos_id) & (traj.final_ids != traj.mask_id)
    rev_at = traj.revealed_at()
    tre = (baselines.tre(traj.entropy, traj.mask_state),
           baselines.tre(traj.entropy, traj.mask_state, positions=content),
           baselines.tre(traj.entropy, traj.mask_state, weighting="uniform"))
    check = (baselines.tre_by_position(traj.entropy, rev_at),
             baselines.tre_by_position(traj.entropy, rev_at, positions=content))
    per_round = baselines.revealing(traj.mask_state).sum(axis=1)
    late = (features.late_regret(traj, key=tools.key), features.late_regret(traj))
    tokens = dynhd.state_tokens(traj.pred_ids, traj.mask_state, traj.committed_ids())
    keep = dynhd.keep_mask(tokens, tools.table, int(traj.eos_id), int(traj.mask_id))
    a_f, kept = dynhd.evidence(traj.entropy, keep)
    a_u = dynhd.evidence(traj.entropy, np.ones(np.shape(traj.entropy), dtype=bool))[0]
    return Computed(lab, feats, p, tre, check, baselines.reveal_log_problem(traj.mask_state),
                    bool((per_round == 1).all()), late, a_f.astype(np.float32),
                    a_u.astype(np.float32), kept.astype(np.int16))


@dataclass
class Pass:
    rows: List["OrderedDict"]                       # the table, in order
    a_filtered: List[np.ndarray]
    a_unfiltered: List[np.ndarray]
    kept: List[np.ndarray]
    questions: List[str]
    fails: "OrderedDict[str, List[str]]"            # check -> "arm qid" (never printed)
    one_per_round: Dict[str, int]


PASS_CHECKS = ("file", "ids", "label = T6d's pass", "label = T11's row", "P", "TRE", "reveal log",
               "finite")


def answer_pass(inp: Inputs, measured: Dict[str, object], tools: Dict[str, ArmTools],
                paths: Paths) -> Pass:
    b = inp.base.t11
    pilot = set(b.pilot)
    out = Pass([], [], [], [], [], OrderedDict((c, []) for c in PASS_CHECKS), Counter())
    for arm in ARMS:
        rows = measured[arm].rows
        for q in sorted(q for q, r in rows.items() if not r["empty"]):
            it, man, mrow = b.items[q], b.manifests[arm][q], rows[q]
            tag = f"{arm} {q}"
            sha, traj = read_trajectory(Path(paths.data_dir) / man["file"])
            if sha != man.get("npz_sha256"):
                out.fails["file"].append(tag)
                continue
            if not tools[arm].prepare(traj.eos_id, traj.mask_id):
                out.fails["ids"].append(tag)
                continue
            c = compute(traj, tools[arm])
            if any(c.lab.get(k) != mrow.get(k) for k in LABEL_KEYS):
                out.fails["label = T6d's pass"].append(tag)
            t11row = inp.base.modes[arm][q]
            if not t11row["correct"] and any(
                    (c.lab.get(k) if k in LABEL_KEYS else mrow.get(k)) != t11row.get(k)
                    for k in LABEL_KEYS + ECHO_KEYS):
                out.fails["label = T11's row"].append(tag)
            if c.p != c.feats["e_all_rounds"]:
                out.fails["P"].append(tag)
            if not (same(c.tre[0], c.tre_check[0], TRE_RTOL) and same(c.tre[1], c.tre_check[1], TRE_RTOL)):
                out.fails["TRE"].append(tag)
            if c.reveal_problem is not None:
                out.fails["reveal log"].append(tag)
            vals = [c.p, c.feats["e_content_all_rounds"], *c.tre]
            if not (all(math.isfinite(v) for v in vals) and np.isfinite(c.a_filtered).all()
                    and np.isfinite(c.a_unfiltered).all()):
                out.fails["finite"].append(tag)
            out.one_per_round[arm] += int(c.one_per_round)
            row = OrderedDict([("arm", arm), ("dataset", t11.tp.dataset_of(it)), ("qid", q),
                               ("kind", t11.tp.kind_of(it)),
                               ("origin", "T6b" if q in pilot else "T8"),
                               ("correct", bool(b.verdicts[arm][q].correct))])
            for k in FEATURE_NAMES:
                row[k] = c.feats[k]
            for k in ECHO_KEYS:
                row[k] = mrow[k]
            row["truncated"] = bool(c.lab["truncated"])
            for k, v in zip(TRE_KEYS, c.tre):
                row[k] = v
            row["late_regret"], row["late_regret_ids"] = c.late
            row["empty_steps"] = int((c.kept == 0).sum())
            out.rows.append(row)
            out.a_filtered.append(c.a_filtered)
            out.a_unfiltered.append(c.a_unfiltered)
            out.kept.append(c.kept)
            out.questions.append(str(traj.question))
    return out


# ===========================================================================
# LOCK 5 - DynHD's filter on probes
# ===========================================================================

def rederive_keep(ids: Sequence[int], tok, special: set, eos: int, mask: int) -> List[bool]:
    """K_t for one row of pieces, restated piece by piece from src/dynhd.py's docstring:
    content, and not the continuation of a word the previous piece left open."""
    out: List[bool] = []
    prev_open = False
    size = len(tok)
    for j, i in enumerate(int(x) for x in ids):
        known = 0 <= i < size
        if known:
            piece = tok.convert_ids_to_tokens([i])[0]
            piece = piece if isinstance(piece, str) else ""
            text = tok.decode([i])
        else:
            piece, text = "", ""
        if not known or i in (eos, mask):
            cat = dynhd.SPECIAL
        else:
            cat = dynhd.classify_text(text, piece, i in special)
        vis = text.strip()
        starts = text[:1].isspace() or piece.startswith(dynhd.WORD_START_MARKERS)
        fragment = j > 0 and known and not starts and bool(vis) and vis[0].isalnum() and prev_open
        out.append(cat == dynhd.CONTENT and not fragment)
        prev_open = known and cat != dynhd.SPECIAL and bool(vis) and vis[-1].isalnum()
    return out


def probe_lock(tools: ArmTools, design: Design) -> Tuple[bool, List[str], "OrderedDict"]:
    tok, table = tools.tok, tools.table
    eos, mask = tools.ids
    ok, lines, rec = True, [], OrderedDict([("probes", []), ("numbers_and_code", [])])
    for text, want in design.probes:
        ids = tok.encode(text, add_special_tokens=False)
        first = int(ids[0])
        got = int(table.category[first]) if 0 <= first < table.size else dynhd.SPECIAL
        good = got == want
        ok = ok and good
        lines.append(f"      {text!r:<12} -> {dynhd.CATEGORIES[got]:<12}"
                     + ("ok" if good else "WANT " + dynhd.CATEGORIES[want]))
        rec["probes"].append([text, dynhd.CATEGORIES[got], good])
    for name, i in (("eos", eos), ("mask", mask)):
        cat = int(table.category[i]) if 0 <= i < table.size else dynhd.SPECIAL
        good = cat == dynhd.SPECIAL
        ok = ok and good
        lines.append(f"      {name} id {i:<9} {dynhd.CATEGORIES[cat]:<12}"
                     + ("ok" if good else "WANT special"))
    special = set(getattr(tok, "all_special_ids", []) or []) | {eos, mask}
    for text in design.num_probes:
        ids = [int(x) for x in tok.encode(text, add_special_tokens=False)]
        keep = dynhd.keep_mask(np.array([ids], dtype=np.int64), table, eos, mask)[0].tolist()
        again = rederive_keep(ids, tok, special, eos, mask)
        good = keep == again
        ok = ok and good
        pieces = [tok.decode([i]) for i in ids]
        shown = " ".join(f"{p!r}{'+' if k else '-'}" for p, k in zip(pieces, keep))
        lines.append(f"      {text!r:<14} {shown}" + ("" if good else "   RE-DERIVATION DIFFERS"))
        rec["numbers_and_code"].append([text, pieces, keep, good])
    return ok, lines, rec


# ===========================================================================
# LOCK 4 (d) - the fact-QA regression
# ===========================================================================

def read_csv_rows(path: Path) -> List[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def sample_keys(keys, arm: str, n: int) -> List[Tuple[str, str, str]]:
    """T12.D6's sample: one model's fact-QA rows, ranked by sha256(REGRESS_SEED + model + ":"
    + dataset + ":" + qid), the first n."""
    mine = [k for k in keys if k[0] == arm and k[1] in FACT_DATASETS]
    return sorted(mine, key=lambda k: sha256_bytes((REGRESS_SEED + arm + ":" + k[1] + ":" + k[2])
                                                   .encode("utf-8")))[:n]


@dataclass
class Regression:
    ok: bool
    lines: List[str]
    summary: "OrderedDict"
    fact_roles: Dict[str, str]


def regression(paths: Paths, pins: Pins, design: Design, tools: Dict[str, ArmTools]) -> Regression:
    names = (F19C, R19C, T21A, E21C)
    call_hook(pins.assert_frozen, [paths.certified(n) for n in names], "the 23c freeze")
    for n in names:
        if not paths.certified(n).exists():
            raise Stop(f"{n} is missing in outputs/tables (a certified Phase E file)")
    rows19 = {(r["arm"], r["dataset"], r["qid"]): r for r in read_csv_rows(paths.certified(F19C))}
    rows21 = {(r["arm"], r["dataset"], r["qid"]): r for r in read_csv_rows(paths.certified(T21A))}
    reg = json.loads(paths.certified(R19C).read_bytes().decode("utf-8"))
    fact_roles = {k: v.get("final_role") for k, v in (reg.get("features") or {}).items()}
    with np.load(paths.certified(E21C), allow_pickle=False) as z:
        ev = {k: z[k] for k in ("arm", "dataset", "qid", "question", "a_filtered", "a_unfiltered",
                                "kept")}
    at = {(str(a), str(d), str(q)): i for i, (a, d, q) in enumerate(zip(ev["arm"], ev["dataset"],
                                                                        ev["qid"]))}
    problems: List[str] = []
    stats = Counter()
    worst = 0.0
    sampled = OrderedDict()
    for arm in ARMS:
        keys = sample_keys(rows19, arm, design.regress_n)
        sampled[arm] = len(keys)
        if len(keys) < min(design.regress_n, 1):
            problems.append(f"{arm}: no fact-QA row to sample")
        for key in keys:
            _a, ds, qid = key
            path = paths.fact_path(arm, ds, qid)
            if not path.exists():
                problems.append(f"{arm}: a sampled trajectory is missing")
                continue
            traj = logging_patch.Trajectory.load(path)
            got = (int(traj.gen_length), int(traj.steps), int(traj.block_length))
            if got != m19c.DECODER[arm] or not np.array_equal(traj.reconstruct_final(), traj.final_ids):
                problems.append(f"{arm}: a sampled trajectory fails 19c's file checks")
                continue
            if not tools[arm].prepare(traj.eos_id, traj.mask_id):
                problems.append(f"{arm}: fact QA's EOS or mask id is not techqa's")
                continue
            if key not in rows21 or key not in at:
                problems.append(f"{arm}: a sampled row is not in 21a's or 21c's table")
                continue
            c = compute(traj, tools[arm])
            r19 = rows19[key]
            for k in FEATURE_NAMES:
                stored = float(r19[k])
                if k in ("stable_top3", "cands_top3", "n_content"):
                    good = same(c.feats[k], stored)
                elif k == "e_all_rounds":
                    good = same(c.feats[k], stored, atol=P_TOL)
                else:
                    good = same(c.feats[k], stored, rtol=FEAT_RTOL)
                stats["features"] += 1
                if not good:
                    problems.append(f"{arm}: feature {k} differs from 19c's")
                elif not same(c.feats[k], stored):
                    stats["inexact"] += 1
                    worst = max(worst, rel_diff(c.feats[k], stored))
            if not same(c.p, float(r19["e_all_rounds"]), atol=P_TOL):
                problems.append(f"{arm}: Ave Entropy differs from 19c's")
            r21 = rows21[key]
            for k, v in zip(TRE_KEYS, c.tre):
                stats["tre"] += 1
                if not same(v, float(r21[k]), rtol=TRE_RTOL):
                    problems.append(f"{arm}: {k} differs from 21a's")
                elif not same(v, float(r21[k])):
                    stats["inexact"] += 1
                    worst = max(worst, rel_diff(v, float(r21[k])))
            i = at[key]
            for name, mine in (("a_filtered", c.a_filtered), ("a_unfiltered", c.a_unfiltered)):
                stored = ev[name][i].astype(np.float64)
                stats["evidence"] += int(stored.size)
                diff = np.abs(mine.astype(np.float64) - stored)
                tol = FEAT_RTOL * np.maximum(np.abs(mine.astype(np.float64)), np.abs(stored))
                if not (diff <= tol).all():
                    problems.append(f"{arm}: 21c's {name} differs")
                elif (diff > 0).any():
                    stats["inexact"] += int((diff > 0).sum())
                    worst = max(worst, float(np.max(diff / np.maximum(np.abs(stored), 1e-300))))
            if not np.array_equal(c.kept, ev["kept"][i].astype(np.int16)):
                problems.append(f"{arm}: 21c's kept counts differ")
            if str(ev["question"][i]) != str(traj.question):
                problems.append(f"{arm}: 21c's question text differs")
            stats["rows"] += 1
    lines = [f"    sampled {', '.join(f'{a} {n}' for a, n in sampled.items())} Phase C trajectories "
             f"(sha256 of \"{REGRESS_SEED}\" + model + dataset + qid)",
             f"    compared: {stats['features']} feature values, {stats['tre']} TRE values, "
             f"{stats['evidence']} evidence values",
             f"    the label measures exact; inexact but within tolerance: {stats['inexact']} "
             f"(largest relative difference {worst:.2e})"]
    lines += [f"      FAIL {p}" for p in sorted(set(problems))[:12]]
    summary = OrderedDict([("sampled", sampled), ("rows", stats["rows"]),
                           ("features", stats["features"]), ("tre", stats["tre"]),
                           ("evidence", stats["evidence"]), ("inexact", stats["inexact"]),
                           ("largest_relative_difference", worst),
                           ("problems", sorted(set(problems)))])
    return Regression(not problems, lines, summary, fact_roles)


# ===========================================================================
# 19c's screens on techqa; DynHD's empty steps (T12.D5)
# ===========================================================================

def screen_feature(x: np.ndarray, n_content: np.ndarray, wrong: np.ndarray,
                   defs: Dict[str, np.ndarray], name: str, role: str) -> Tuple[dict, set]:
    """19c's screen for one feature on one model, restated from step 19c's main()."""
    nan = float(np.isnan(x).mean()) if x.size else float("nan")
    xv = x[~np.isnan(x)]
    mu = float(np.mean(xv)) if xv.size else float("nan")
    cv = (float(np.std(xv) / abs(mu)) if xv.size and mu not in (0.0,) and not math.isnan(mu)
          else float("nan"))
    rl = m19c.spearman(x, n_content) if name != "n_content" else float("nan")
    rd = float("nan")
    if role != features.DEFINITIONAL:
        rd = max((abs(m19c.spearman(x[wrong], defs[d][wrong])) for d in ("stable_top3", "cands_top3")),
                 key=lambda v: -1 if math.isnan(v) else v)
    flags = set()
    if nan > m19c.NAN_SPARSE:
        flags.add("SPARSE")
    if (xv.size and float(np.std(xv)) == 0.0) or (not math.isnan(cv) and cv < m19c.CV_MIN):
        flags.add("CONSTANT")
    if not math.isnan(rl) and abs(rl) > m19c.RHO_MAX:
        flags.add("LENGTH")
    if not math.isnan(rd) and rd > m19c.RHO_MAX:
        flags.add("NEAR-COPY")
    scr = dict(nan=round(nan, 4), cv=None if math.isnan(cv) else round(cv, 4),
               rho_len=None if math.isnan(rl) else round(rl, 3),
               rho_def=None if math.isnan(rd) else round(rd, 3))
    return scr, flags


def final_role(role: str, flags: set) -> str:
    if role == features.DETECTOR:
        if "CONSTANT" in flags:
            return "EXCLUDED_CONSTANT"
        if "LENGTH" in flags:
            return "EXCLUDED_LENGTH"
        if "NEAR-COPY" in flags:
            return "NEAR_COPY"
    return role


def screens(rows: Sequence[dict], fact_roles: Dict[str, str]) -> "OrderedDict":
    meta = {**features.REGISTRY, **features.TABLE_FEATURES}
    names = list(FEATURE_NAMES) + list(features.TABLE_FEATURES)
    out = OrderedDict()
    for k in names:
        _group, role, _desc = meta[k]
        scr, flags = OrderedDict(), set()
        for arm in ARMS:
            mine = [r for r in rows if r["arm"] == arm]
            col = {n: np.array([float(r[n]) for r in mine], dtype=float)
                   for n in (k, "n_content", "stable_top3", "cands_top3")}
            wrong = np.array([not r["correct"] for r in mine], dtype=bool)
            scr[arm], f = screen_feature(col[k], col["n_content"], wrong, col, k, role)
            flags |= f
        out[k] = OrderedDict([("role", role), ("flags", sorted(flags)),
                              ("final_role", final_role(role, flags)),
                              ("fact_qa_final_role", fact_roles.get(k)), ("screens", scr)])
    return out


def empty_shares(rows: Sequence[dict], kept: Sequence[np.ndarray]) -> "OrderedDict":
    """arm -> kind -> (answers, share of (answer, step) pairs with no kept position, the mean
    kept positions at 21c's report rounds)."""
    out = OrderedDict()
    for arm in ARMS:
        out[arm] = OrderedDict()
        for kind in KINDS:
            ks = [kp for r, kp in zip(rows, kept) if r["arm"] == arm and r["kind"] == kind]
            if not ks:
                out[arm][kind] = OrderedDict([("answers", 0), ("empty_share", None),
                                              ("kept_at_rounds", None)])
                continue
            m = np.stack(ks).astype(float)
            out[arm][kind] = OrderedDict([
                ("answers", len(ks)), ("empty_share", float((m == 0).mean())),
                ("kept_at_rounds", [float(m[:, r].mean()) for r in REPORT_ROUNDS])])
    return out


def d5_rule(shares: "OrderedDict", threshold: float) -> Tuple[bool, str]:
    """T12.D5: "DynHD (unfiltered)" is cross-fitted if the empty share exceeds the
    threshold for any kind of either model."""
    over = [(a, k, v["empty_share"]) for a, ks in shares.items() for k, v in ks.items()
            if v["empty_share"] is not None and v["empty_share"] > threshold]
    if over:
        a, k, v = max(over, key=lambda x: x[2])
        return True, (f"FIRES - {len(over)} model x kind cell(s) above {threshold:.0%} (largest "
                      f"{a} {k} {v:.1%}): T12b also cross-fits \"DynHD (unfiltered)\"")
    return False, (f"does not fire - no model x kind cell above {threshold:.0%}: T12b cross-fits "
                   f"DynHD as certified only")


# ===========================================================================
# The files
# ===========================================================================

def cell(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


def csv_bytes(rows: Sequence[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_KEYS)
    for r in rows:
        w.writerow([cell(r[k]) for k in CSV_KEYS])
    return buf.getvalue().encode("utf-8")


def npz_bytes(arrays: "OrderedDict[str, np.ndarray]") -> bytes:
    """An .npz that np.load reads, with fixed time stamps, so a rerun gives the same bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, arr in arrays.items():
            b = io.BytesIO()
            np.lib.format.write_array(b, np.asarray(arr), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, b.getvalue())
    return buf.getvalue()


def evidence_bytes(p: Pass) -> bytes:
    return npz_bytes(OrderedDict([
        ("arm", np.array([r["arm"] for r in p.rows])),
        ("dataset", np.array([r["dataset"] for r in p.rows])),
        ("qid", np.array([r["qid"] for r in p.rows])),
        ("question", np.array(p.questions)),
        ("a_filtered", np.stack(p.a_filtered).astype(np.float32)),
        ("a_unfiltered", np.stack(p.a_unfiltered).astype(np.float32)),
        ("kept", np.stack(p.kept).astype(np.int16))]))


# ===========================================================================
# The run (Modal)
# ===========================================================================

@dataclass
class Built:
    files: "OrderedDict[Path, bytes]"
    rows: List[dict]
    shares: "OrderedDict"
    d5: Tuple[bool, str]
    registry: "OrderedDict"
    probes: Dict[str, List[str]]
    regression: Regression
    one_per_round: Dict[str, int]


def build(paths: Paths, pins: Pins, design: Design, tokenizers: Callable[[str], object],
          t11_loader: Optional[Callable] = None, out: Callable[[str], None] = say) -> Built:
    inp = load(paths, pins, design, t11_loader)
    out("  LOCK 1 - the inputs")
    for ln in inp.notes:
        out("  " + ln)
    for name, sha in inp.shas.items():
        out(f"    {name:30} {sha}")
    for arm in ARMS:
        n, w = (sum(v[i] for v in inp.expected[arm].values()) for i in (0, 1))
        out(f"    {arm:6} the frame: {n} answers with a content token, {w} of them wrong "
            f"(T11's `expected`)")
    out("    PASS")
    out("")
    code, code_lines = check_code(paths, pins)
    out("  LOCK 2 - the code")
    for ln in code_lines:
        out(ln)
    out("    PASS")
    out("")
    tools = {arm: ArmTools(arm, tokenizers(arm)) for arm in ARMS}
    measured = {arm: measure_all(arm, inp, paths, code, tools[arm].tok) for arm in ARMS}
    out("  LOCK 3 - T6d's eleven checks on every answer (not only the wrong ones)")
    out(f"    {'check':14}" + "".join(f"{arm:>14}" for arm in ARMS))
    bad3 = []
    for c in t6d.CHECKS:
        cells = []
        for arm in ARMS:
            n, k = len(inp.base.t11.items), len(measured[arm].fails[c])
            cells.append(f"{n - k}/{n}")
            if k:
                bad3.append(f"{arm} {c}: {k} answer(s)")
        out(f"    {c:14}" + "".join(f"{x:>14}" for x in cells))
    if bad3:
        raise Stop("LOCK 3: " + "; ".join(bad3[:4]) + ". Nothing was written")
    for arm in ARMS:
        rows = measured[arm].rows
        for d in DATASETS:
            mine = [q for q, r in rows.items() if r["dataset"] == d and not r["empty"]]
            wrong = [q for q in mine if not inp.base.t11.verdicts[arm][q].correct]
            if (len(mine), len(wrong)) != inp.expected[arm][d]:
                raise Stop(f"LOCK 3: {arm} {d} has {len(mine)} answers with a content token "
                           f"({len(wrong)} wrong), not T11's {inp.expected[arm][d]}. Nothing was "
                           f"written")
    out("    every answer passes all eleven; the answers with a content token are T11's "
        "`expected` per dataset")
    out("    PASS")
    out("")
    p = answer_pass(inp, measured, tools, paths)
    reg = regression(paths, pins, design, tools)
    out("  LOCK 4 - exactness")
    for c in PASS_CHECKS:
        out(f"    {c:22} " + ("ok" if not p.fails[c] else f"FAIL on {len(p.fails[c])} answer(s)"))
    out("    the fact-QA regression (T12.D6):")
    for ln in reg.lines:
        out(ln)
    bad4 = [f"{c}: {len(v)} answer(s)" for c, v in p.fails.items() if v]
    if bad4 or not reg.ok:
        raise Stop("LOCK 4: " + "; ".join(bad4[:4] + (["the fact-QA regression"] if not reg.ok else []))
                   + ". Nothing was written")
    out("    PASS")
    out("")
    out("  LOCK 5 - DynHD's filter on probes (21c's, the EOS and mask ids, numbers and code)")
    probes, rec, ok5 = {}, OrderedDict(), True
    for arm in ARMS:
        good, lines, rec[arm] = probe_lock(tools[arm], design)
        ok5 = ok5 and good
        probes[arm] = lines
        comp = Counter(int(x) for x in tools[arm].table.category)
        out(f"    {arm}: vocabulary {tools[arm].table.size} ("
            + ", ".join(f"{dynhd.CATEGORIES[k]} {v}" for k, v in sorted(comp.items())) + ")")
        for ln in lines:
            out(ln)
    if not ok5:
        raise Stop("LOCK 5: DynHD's filter misreads a probe. Nothing was written")
    out("    ('+' kept in K_t, '-' dropped; the filter's mask = its rules re-derived piece by "
        "piece)")
    out("    PASS")
    out("")
    total = sum(sum(v[0] for v in inp.expected[a].values()) for a in ARMS)
    if len(p.rows) != total:
        raise Stop(f"LOCK 6: {len(p.rows)} rows, not {total}. Nothing was written")
    shares = empty_shares(p.rows, p.kept)
    d5 = d5_rule(shares, design.d5_threshold)
    registry = screens(p.rows, reg.fact_roles)
    feats_b, ev_b = csv_bytes(p.rows), evidence_bytes(p)
    summary = OrderedDict([
        ("format", SUMMARY_FORMAT), ("design", DESIGN), ("inputs", inp.shas),
        ("code", OrderedDict([("scripts/stepT12a_features.py", lf_sha256(Path(__file__))),
                              ("scripts/stepT11b_hand_labels.py", T11B_SHA256),
                              ("scripts/" + STEP19C[0], STEP19C[1]),
                              ("scripts/" + STEP21C[0], STEP21C[1])])),
        ("frame", OrderedDict((a, OrderedDict((d, list(v)) for d, v in inp.expected[a].items()))
                              for a in ARMS)),
        ("rows", len(p.rows)), ("columns", list(CSV_KEYS)),
        ("one_reveal_per_round", OrderedDict((a, p.one_per_round[a]) for a in ARMS)),
        ("probes", rec), ("empty_steps", shares),
        ("d5", OrderedDict([("threshold", design.d5_threshold), ("fires", d5[0]),
                            ("text", d5[1])])),
        ("screens", registry), ("regression", reg.summary),
        ("files", OrderedDict([("t12_features.csv", sha256_bytes(feats_b)),
                               ("t12_evidence.npz", sha256_bytes(ev_b))]))])
    files = OrderedDict([(paths.features_csv, feats_b), (paths.evidence, ev_b),
                         (paths.summary, json_bytes(t6d._json_ready(summary)))])
    out("  LOCK 6 - the table: one row per answer with a content token, as T11's `expected`; "
        "P, C,")
    out("    TRE and the evidence finite (checked in the pass)")
    out("    PASS")
    out("")
    return Built(files, p.rows, shares, d5, registry, probes, reg, dict(p.one_per_round))


def report_summaries(b: Built) -> None:
    say("  THE TABLE (label-free)")
    say(f"    {'model':6} {'kind':9} {'answers':>8} {'n_content median':>17} {'p95':>5}"
        f" {'max':>5}")
    for arm in ARMS:
        for kind in KINDS:
            n = np.array([r["n_content"] for r in b.rows if r["arm"] == arm and r["kind"] == kind])
            if n.size:
                say(f"    {arm:6} {kind:9} {n.size:8d} {np.median(n):17.0f} "
                    f"{np.percentile(n, 95):5.0f} {n.max():5.0f}")
    say("    LLaDA's sampler, one reveal per round (21a's check; information): "
        f"{b.one_per_round.get('llada', 0)} of "
        f"{sum(1 for r in b.rows if r['arm'] == 'llada')}")
    say("")
    say("  DynHD'S EVIDENCE (T12.D5)")
    say("    model  kind      kept positions at round " + " / ".join(str(r) for r in REPORT_ROUNDS)
        + "   empty steps")
    for arm, ks in b.shares.items():
        for kind, v in ks.items():
            if v["answers"]:
                say(f"    {arm:6} {kind:9} " + " / ".join(f"{x:4.1f}" for x in v["kept_at_rounds"])
                    + f"        {v['empty_share']:6.1%}")
    say("    fact QA (21c): at most 6.6% empty steps")
    say(f"    T12.D5's rule: {b.d5[1]}")
    say("")
    say("  19c'S SCREENS ON TECHQA (thresholds as 19c: SPARSE > 20%, CONSTANT < 0.02, LENGTH and")
    say("  NEAR-COPY > 0.80)")
    say(f"    {'feature':22} {'role':16} {'techqa':18} {'fact QA (19c)':18} flags")
    for k, v in b.registry.items():
        mark = "" if v["final_role"] == v["fact_qa_final_role"] else "  <- differs"
        say(f"    {k:22} {v['role']:16} {v['final_role']:18} {str(v['fact_qa_final_role']):18} "
            + ",".join(v["flags"]) + mark)
    usable = [k for k, v in b.registry.items() if v["final_role"] == features.DETECTOR]
    say(f"    usable DETECTOR features on techqa: {len(usable)}")
    say("")


def run_t12a(paths: Optional[Paths] = None, pins: Optional[Pins] = None,
             design: Optional[Design] = None, tokenizers: Optional[Callable] = None,
             t11_loader: Optional[Callable] = None) -> int:
    paths, pins, design = paths or Paths(), pins or Pins(), design or Design()
    tokenizers = tokenizers or t6d.hf_tokenizer
    banner("features, P, C, TRE and DynHD's evidence on every answer (T12.D1-D9)")
    report = paths.report(REPORT)
    try:
        built = build(paths, pins, design, tokenizers, t11_loader)
        problems, status = t6d.write_once(built.files)
        if problems:
            raise Stop("; ".join(problems) + ". Nothing was written; a file once written is never "
                       "replaced")
    except (Stop, t11b.Stop, t11.Stop, t6d.Stop) as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        say("  RESULT: FAIL - nothing was written. Send this report to Claude.")
        say("=" * 78)
        save_report(report)
        return 2
    report_summaries(built)
    say("  FILES (data Volume, written once; T12b pins these sha256)")
    for path, b in built.files.items():
        say(f"    {sha256_bytes(b)}  {paths.rel(path)}  ({status[path]})")
    say("")
    say("  A6: no question, gold, answer, qid or mode is printed here; no AUROC (rule 4).")
    say("  Do NOT download or open techqa/t12/ before T11-3's seal (T12.D8).")
    say("=" * 78)
    say("  RESULT: PASS - send this report to Claude.")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# Tests - T11b's test world (invented items, stand-in trajectories) and an
# invented fact-QA corner
# ===========================================================================

SECRETS = t11.SECRETS


class CharTok(t6d.StubTokenizer):
    """T6d's stand-in tokenizer (characters as ids), with what DynHD's token table and the
    probes read: a vocabulary of 0x250 characters, pieces and encode."""
    N = 0x250
    all_special_ids: List[int] = []

    def __len__(self):
        return self.N

    def convert_ids_to_tokens(self, ids):
        return [chr(int(i)) if 0 <= int(i) < self.N else "" for i in ids]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [ord(c) for c in text]

    def get_added_vocab(self):
        return {}


CHAR_PROBES = ((" ", dynhd.BLANK), (",", dynhd.PUNCT), ("a", dynhd.STOP), ("Z", dynhd.CONTENT))
FACT_TEXTS = ("Paris it is", "SECRETA Napoleon of France", "a b c", "Zorbium 12.5 kJ")


def fact_traj(arm: str, qid: str, question: str, text: str, ents: np.ndarray):
    """An invented Phase C trajectory with regret after reveal: the first letters of the
    answer, once committed, are later predicted as ',' - a different token id without
    content, so late regret by id and by A1's content key differ, and so do DynHD's state
    tokens and their categories."""
    traj = t6d.make_traj(arm, qid, question, text, phases=[(2, 10, "London maybe")], ents=ents)
    rev = traj.revealed_at()
    for i in range(6):
        if chr(int(traj.final_ids[i])).isalpha():
            traj.pred_ids[int(rev[i]) + 2:, i] = ord(",")
    return traj


def _fact_world(paths: Paths, per_cell: int = 4, seed: int = 5) -> None:
    """Invented Phase C trajectories and their 'certified' 19c, 21a and 21c files, made the
    way steps 19c, 21a and 21c made them: the certified functions called directly, not
    through T12a's compute()."""
    rng = np.random.default_rng(seed)
    rows19, rows21, ev = [], [], {k: [] for k in ("arm", "dataset", "qid", "question",
                                                  "a_filtered", "a_unfiltered", "kept")}
    for arm in ARMS:
        table = None
        for ds in FACT_DATASETS:
            for j in range(per_cell):
                qid = f"{ds[:2]}{arm[:1]}_{j:03d}"
                ents = (rng.random((config.DENOISING_STEPS, config.GEN_LENGTH)) * 3).astype(np.float32)
                traj = fact_traj(arm, qid, f"SECRETQ fact {ds} {j}?", FACT_TEXTS[j % 4], ents)
                path = paths.fact_path(arm, ds, qid)
                traj.save(path)
                traj = logging_patch.Trajectory.load(path)
                eos, mask = int(traj.eos_id), int(traj.mask_id)
                if table is None:
                    table = dynhd.build_token_table(CharTok(), extra_special=(eos, mask))
                f = features.compute(traj)
                content = (traj.final_ids != eos) & (traj.final_ids != mask)
                tre = (baselines.tre(traj.entropy, traj.mask_state),
                       baselines.tre(traj.entropy, traj.mask_state, positions=content),
                       baselines.tre(traj.entropy, traj.mask_state, weighting="uniform"))
                tokens = dynhd.state_tokens(traj.pred_ids, traj.mask_state, traj.committed_ids())
                a_f, kept = dynhd.evidence(traj.entropy, dynhd.keep_mask(tokens, table, eos, mask))
                a_u = dynhd.evidence(traj.entropy, np.ones((config.DENOISING_STEPS, config.GEN_LENGTH),
                                                           dtype=bool))[0]
                r = OrderedDict([("arm", arm), ("dataset", ds), ("qid", qid),
                                 ("correct", str(j % 2 == 0)), ("mode", "x"), ("int_untested", "False")])
                r.update((k, f[k]) for k in FEATURE_NAMES)
                r.update(q_overlap=0.1, copy_run=1.0)
                rows19.append(r)
                rows21.append(OrderedDict([("arm", arm), ("dataset", ds), ("qid", qid),
                                           ("correct", str(j % 2 == 0))]
                                          + [(k, repr(v)) for k, v in zip(TRE_KEYS, tre)]))
                for k, v in (("arm", arm), ("dataset", ds), ("qid", qid), ("question", traj.question),
                             ("a_filtered", a_f.astype(np.float32)), ("a_unfiltered", a_u.astype(np.float32)),
                             ("kept", kept.astype(np.int16))):
                    ev[k].append(v)
    tables = Path(paths.out_dir) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name, rows in ((F19C, rows19), (T21A, rows21)):
        with open(tables / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    np.savez_compressed(tables / E21C, **{k: np.array(v) if k in ("arm", "dataset", "qid", "question")
                                         else np.stack(v) for k, v in ev.items()})
    roles = {k: (("NEAR_COPY" if k in ("stable_mean", "first_hit_top3") else v[1]))
             for k, v in {**features.REGISTRY, **features.TABLE_FEATURES}.items()}
    (tables / R19C).write_text(json.dumps({"features": {k: {"final_role": v} for k, v in roles.items()}}),
                               encoding="utf-8")


class _World:
    """T11b's test world (T11's world after T11-2, with T6d's labels and seals), plus the
    fact-QA corner."""

    def __init__(self, case: unittest.TestCase):
        self.wb = t11b._World(case)
        p = self.wb.paths
        self.paths = Paths(data_dir=p.data_dir, out_dir=p.out_dir, scripts_dir=HERE)
        self.calls: List[tuple] = []
        self.pins = Pins(t11b=self.wb.pins,
                         assert_frozen=lambda ps: self.calls.append(("frozen", [Path(x).name for x in ps])),
                         assert_code=lambda ms: self.calls.append(("code", list(ms))))
        self.design = Design(regress_n=5, probes=CHAR_PROBES, num_probes=(" 12345", " 3.14", " [1, 4, 9]"),
                             t11b=self.wb.design)
        _fact_world(self.paths)

    def run(self, **kw) -> int:
        QUIET[0] = True
        try:
            return run_t12a(paths=self.paths, pins=kw.pop("pins", self.pins),
                            design=kw.pop("design", self.design),
                            tokenizers=lambda arm: CharTok(), t11_loader=self.wb.w.loader, **kw)
        finally:
            QUIET[0] = False

    def report(self) -> str:
        return self.paths.report(REPORT).read_text(encoding="utf-8")

    def table(self) -> List[dict]:
        return read_csv_rows(self.paths.features_csv)

    def summary(self) -> dict:
        return json.loads(self.paths.summary.read_text(encoding="utf-8"))

    def clear(self) -> None:
        shutil.rmtree(self.paths.t12, ignore_errors=True)


class TestPins(unittest.TestCase):

    def test_pins_and_constants(self):
        self.assertEqual(lf_sha256(T11B_SCRIPT), T11B_SHA256)
        self.assertEqual(lf_sha256(HERE / STEP19C[0]), STEP19C[1])
        self.assertEqual(lf_sha256(HERE / STEP21C[0]), STEP21C[1])
        d = Design()
        self.assertEqual((d.regress_n, d.d5_threshold, d.probes), (200, 0.20, tuple(m21c.PROBES)))
        self.assertEqual(REGRESS_SEED, "techqa-T12-regression:20260909:")
        self.assertEqual((P_TOL, TRE_RTOL, FEAT_RTOL), (1e-6, 1e-9, 1e-6))
        self.assertEqual(len(FEATURE_NAMES), 23)
        self.assertEqual(Pins().assert_frozen, freeze.assert_frozen)
        self.assertEqual(Pins().assert_code, freeze.assert_code_unchanged)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny_step.py"
            path.write_bytes(b"X = 3\r\n")
            with self.assertRaises(SystemExit):
                load_pinned("tiny_other_for_t12a", path, "0" * 64)
            self.assertEqual(load_pinned("tiny_for_t12a", path,
                                         hashlib.sha256(b"X = 3\n").hexdigest()).X, 3)
            with self.assertRaises(SystemExit):
                load_pinned("tiny_none_for_t12a", Path(tmp) / "none.py", "0" * 64)


class TestParts(unittest.TestCase):

    def test_same_and_rel_diff(self):
        self.assertTrue(same(1.0, 1.0) and same(float("nan"), float("nan")))
        self.assertFalse(same(float("nan"), 1.0) or same(1.0, 1.0 + 1e-12))
        self.assertTrue(same(1.0, 1.0 + 1e-12, rtol=1e-9) and same(0.0, 5e-7, atol=1e-6))
        self.assertFalse(same(0.0, 2e-6, atol=1e-6) or same(1.0, 1.001, rtol=1e-6))
        self.assertAlmostEqual(rel_diff(2.0, 1.0), 0.5)
        self.assertEqual(rel_diff(float("nan"), 1.0), 0.0)

    def test_npz_bytes(self):
        arrays = OrderedDict([("qid", np.array(["a_1", "b_22"])),
                              ("x", np.arange(12, dtype=np.float32).reshape(2, 2, 3)),
                              ("k", np.array([[1, 0]], dtype=np.int16))])
        b1, b2 = npz_bytes(arrays), npz_bytes(arrays)
        self.assertEqual(b1, b2)
        with zipfile.ZipFile(io.BytesIO(b1)) as zf:
            self.assertEqual({i.date_time for i in zf.infolist()}, {(1980, 1, 1, 0, 0, 0)})
        with np.load(io.BytesIO(b1), allow_pickle=False) as z:
            self.assertEqual(list(z.files), ["qid", "x", "k"])
            for k, v in arrays.items():
                self.assertTrue(np.array_equal(z[k], v))
                self.assertEqual(z[k].dtype, v.dtype)

    def test_csv_cells(self):
        self.assertEqual([cell(True), cell(np.bool_(False)), cell(3), cell(np.int16(2)),
                          cell(0.1), cell(float("nan")), cell("x")],
                         ["True", "False", "3", "2", "0.1", "nan", "x"])
        b = csv_bytes([OrderedDict((k, 0.5 if k not in ("arm", "kind") else "x") for k in CSV_KEYS)])
        self.assertTrue(b.startswith(",".join(CSV_KEYS).encode("utf-8")))

    def test_screens(self):
        rng = np.random.default_rng(3)
        n = 60
        st = rng.random(n)
        x_len = np.arange(n, dtype=float)
        base = {"stable_top3": st, "cands_top3": rng.random(n) * 3, "n_content": x_len}
        wrong = np.ones(n, dtype=bool)
        cases = [("e_mean_life", np.full(n, 2.0), "CONSTANT", "EXCLUDED_CONSTANT"),
                 ("e_max_life", x_len * 2 + 1, "LENGTH", "EXCLUDED_LENGTH"),
                 ("stable_mean", st * 3 + 0.5, "NEAR-COPY", "NEAR_COPY"),
                 ("e_top3_life", rng.random(n) + 1, None, "DETECTOR")]
        for name, x, flag, want in cases:
            scr, flags = screen_feature(x, base["n_content"], wrong, base, name, features.DETECTOR)
            if flag:
                self.assertIn(flag, flags, name)
            else:
                self.assertEqual(flags, set(), name)
            self.assertEqual(final_role(features.DETECTOR, flags), want, name)
        sparse = np.where(np.arange(n) < n // 2, np.nan, rng.random(n))
        _scr, flags = screen_feature(sparse, base["n_content"], wrong, base, "regret_top3",
                                     features.DETECTOR)
        self.assertIn("SPARSE", flags)
        _scr, flags = screen_feature(st, base["n_content"], wrong, base, "stable_top3",
                                     features.DEFINITIONAL)
        self.assertNotIn("NEAR-COPY", flags)                   # definitional: not screened against itself
        self.assertEqual(final_role(features.DEFINITIONAL, {"CONSTANT"}), features.DEFINITIONAL)

    def test_d5_rule(self):
        shares = OrderedDict([("llada", OrderedDict([("grounded", {"empty_share": 0.05}),
                                                     ("computed", {"empty_share": 0.20})])),
                              ("dream", OrderedDict([("executed", {"empty_share": None})]))])
        self.assertFalse(d5_rule(shares, 0.20)[0])              # 20% is not "more than 20%"
        shares["dream"]["executed"] = {"empty_share": 0.31}
        fires, text = d5_rule(shares, 0.20)
        self.assertTrue(fires)
        self.assertIn("dream executed 31.0%", text)

    def test_rederive_keep_on_real_pieces(self):
        class PieceTok:
            """A byte-BPE-like vocabulary: 21c's probes, numbers and code."""
            PIECES = ["<|endoftext|>", "Ġthe", "Ġof", ",", "Ċ", "ĠAnswer",
                      "ĠParis", "ĠA", "Ġ123", "45", "Ġ3", ".", "14", "Ġ[",
                      "1", "Ġprint", "(x", ")", "Ġ-", "40", "<|mdm_mask|>"]
            TEXT = ["<|endoftext|>", " the", " of", ",", "\n", " Answer", " Paris", " A", " 123",
                    "45", " 3", ".", "14", " [", "1", " print", "(x", ")", " -", "40", "<|mdm_mask|>"]
            all_special_ids = [0]

            def __len__(self):
                return len(self.PIECES)

            def convert_ids_to_tokens(self, ids):
                return [self.PIECES[i] for i in ids]

            def decode(self, ids):
                return "".join(self.TEXT[i] for i in ids)

            def encode(self, text, add_special_tokens=False):
                out, rest = [], text
                while rest:
                    j = max((k for k, t in enumerate(self.TEXT) if t and rest.startswith(t)),
                            key=lambda k: len(self.TEXT[k]))
                    out.append(j)
                    rest = rest[len(self.TEXT[j]):]
                return out
        tools = ArmTools("llada", PieceTok())
        tools.prepare(0, 20)
        design = Design(num_probes=(" 12345", " 3.14", " [1", " print(x)", " -40"))
        ok, lines, rec = probe_lock(tools, design)
        self.assertTrue(ok, "\n".join(lines))
        kept = {r[0]: r[2] for r in rec["numbers_and_code"]}
        self.assertEqual(kept[" 12345"], [True, False])          # "45" continues " 123": a fragment
        self.assertEqual(kept[" 3.14"], [True, False, True])     # "." punctuation; "14" starts anew
        self.assertEqual(kept[" -40"], [False, True])
        bad = Design(probes=((" the", dynhd.CONTENT),), num_probes=())
        self.assertFalse(probe_lock(tools, bad)[0])
        with mock.patch.object(sys.modules[__name__], "rederive_keep", lambda *a: [False] * 9):
            self.assertFalse(probe_lock(tools, design)[0])


class TestCompute(unittest.TestCase):

    def test_compute_by_the_certified_functions(self):
        ents = (np.random.default_rng(9).random((config.DENOISING_STEPS, config.GEN_LENGTH)) * 3
                ).astype(np.float32)
        traj = fact_traj("llada", "tc_001", "SECRETQ a question?", "Paris it is", ents)
        tools = ArmTools("llada", CharTok())
        tools.prepare(traj.eos_id, traj.mask_id)
        c = compute(traj, tools)
        self.assertEqual(c.late, (features.late_regret(traj, key=tools.key), features.late_regret(traj)))
        self.assertGreater(c.late[1], c.late[0])             # ',' is a new id, but carries no content
        content = (traj.final_ids != traj.eos_id) & (traj.final_ids != traj.mask_id)
        self.assertEqual(c.tre[1], baselines.tre(traj.entropy, traj.mask_state, positions=content))
        self.assertNotEqual(c.tre[1], c.tre[0])
        eos, mask = int(traj.eos_id), int(traj.mask_id)
        a_f, kept = dynhd.evidence(traj.entropy, dynhd.keep_mask(
            dynhd.state_tokens(traj.pred_ids, traj.mask_state, traj.committed_ids()), tools.table, eos, mask))
        self.assertTrue(np.array_equal(c.a_filtered, a_f.astype(np.float32)))
        self.assertTrue(np.array_equal(c.kept, kept.astype(np.int16)))
        by_pred = dynhd.evidence(traj.entropy, dynhd.keep_mask(
            dynhd.state_tokens(traj.pred_ids, traj.mask_state, traj.pred_ids), tools.table, eos, mask))[0]
        self.assertFalse(np.array_equal(by_pred.astype(np.float32), c.a_filtered))
        a_u = dynhd.evidence(traj.entropy, np.ones(traj.entropy.shape, dtype=bool))[0]
        self.assertTrue(np.array_equal(c.a_unfiltered, a_u.astype(np.float32)))
        self.assertFalse(np.array_equal(c.a_unfiltered, c.a_filtered))
        self.assertEqual(c.p, features.compute(traj)["e_all_rounds"])

    def test_special_piece_ends_no_word(self):
        """A special piece whose text ends in a digit leaves no word open (keep_mask's rule)."""
        class Tok:
            TEXT = ["<|endoftext|>", " the", " of", ",", "\n", " Answer", " Paris", " A", " 123", "45"]
            all_special_ids = [0]

            def __len__(self):
                return len(self.TEXT)

            def convert_ids_to_tokens(self, ids):
                return [self.TEXT[i].replace(" ", "\u0120") for i in ids]

            def decode(self, ids):
                return "".join(self.TEXT[i] for i in ids)

            def encode(self, text, add_special_tokens=False):
                return {" 12345": [8, 9]}.get(text) or [self.TEXT.index(text)]
        tools = ArmTools("dream", Tok())
        tools.prepare(8, 0)                                  # " 123" is this model's EOS here
        ok, lines, rec = probe_lock(tools, Design(probes=((" the", dynhd.STOP),), num_probes=(" 12345",)))
        self.assertTrue(ok, "\n".join(lines))
        self.assertEqual(rec["numbers_and_code"][0][2], [False, True])


class TestFlow(unittest.TestCase):

    def test_pass_and_rerun(self):
        w = _World(self)
        self.assertEqual(w.run(), 0, w.report())
        rep = w.report()
        self.assertIn("RESULT: PASS", rep)
        for s in SECRETS:
            self.assertNotIn(s, rep)
        rows = w.table()
        modes = {a: w.wb.modes(a) for a in ARMS}
        for r in rows:
            self.assertNotIn(r["qid"], rep)
        exp = sum(1 for a in ARMS for q, r in modes[a].items() if not r["empty"])
        self.assertEqual(len(rows), exp)
        self.assertEqual(list(rows[0]), list(CSV_KEYS))
        empties = {(a, q) for a in ARMS for q, r in modes[a].items() if r["empty"]}
        self.assertTrue(empties)
        self.assertFalse(empties & {(r["arm"], r["qid"]) for r in rows})
        for r in rows:
            t = modes[r["arm"]][r["qid"]]
            self.assertEqual(r["correct"] == "True", t["correct"])
            if not t["correct"]:
                for k in ("stable_top3", "cands_top3", "q_overlap", "copy_run"):
                    self.assertEqual(float(r[k]), float(t[k]), k)
        s = w.summary()
        self.assertEqual(s["files"]["t12_features.csv"], file_sha(w.paths.features_csv))
        self.assertEqual(s["files"]["t12_evidence.npz"], file_sha(w.paths.evidence))
        self.assertEqual(s["rows"], len(rows))
        with np.load(w.paths.evidence, allow_pickle=False) as z:
            self.assertEqual([str(x) for x in z["qid"]], [r["qid"] for r in rows])
            self.assertEqual(z["a_filtered"].shape, (len(rows), config.DENOISING_STEPS, 3))
            self.assertEqual(z["kept"].dtype, np.int16)
            self.assertEqual([int((k == 0).sum()) for k in z["kept"]], [int(r["empty_steps"]) for r in rows])
        self.assertIn(("code", list(CODE_MODULES)), w.calls)
        self.assertIn(("frozen", [F19C, R19C, T21A, E21C]), w.calls)
        self.assertIn("T12.D5's rule:", rep)
        self.assertIn("compared: ", rep)
        before = {p.name: p.read_bytes() for p in w.paths.t12.iterdir()}
        self.assertEqual(w.run(), 0)
        self.assertIn("(unchanged)", w.report())
        self.assertEqual({p.name: p.read_bytes() for p in w.paths.t12.iterdir()}, before)
        (w.paths.summary).write_bytes(before["t12a.json"] + b" ")
        self.assertNotEqual(w.run(), 0)
        self.assertIn("already exists with DIFFERENT content", w.report())

    def test_values_by_the_certified_functions(self):
        w = _World(self)
        self.assertEqual(w.run(), 0, w.report())
        rows = {(r["arm"], r["qid"]): r for r in w.table()}
        b = w.wb.w
        with np.load(w.paths.evidence, allow_pickle=False) as z:
            at = {(str(a), str(q)): i for i, (a, q) in enumerate(zip(z["arm"], z["qid"]))}
            a_f, a_u, kept = z["a_filtered"], z["a_unfiltered"], z["kept"]
            for (arm, q), r in list(rows.items())[::3]:
                traj = logging_patch.Trajectory.load(w.paths.data_dir / b.manifests[arm][q]["file"])
                tools = ArmTools(arm, CharTok())
                tools.prepare(traj.eos_id, traj.mask_id)
                f = features.compute(traj)
                for k in FEATURE_NAMES:
                    self.assertTrue(same(float(r[k]), f[k]), k)
                self.assertEqual(float(r["tre"]), baselines.tre(traj.entropy, traj.mask_state))
                self.assertEqual(float(r["late_regret_ids"]) if r["late_regret_ids"] != "nan" else None,
                                 None if math.isnan(features.late_regret(traj))
                                 else features.late_regret(traj))
                keep = dynhd.keep_mask(dynhd.state_tokens(traj.pred_ids, traj.mask_state,
                                                          traj.committed_ids()),
                                       tools.table, int(traj.eos_id), int(traj.mask_id))
                ev, cnt = dynhd.evidence(traj.entropy, keep)
                i = at[(arm, q)]
                self.assertTrue(np.array_equal(a_f[i], ev.astype(np.float32)))
                self.assertTrue(np.array_equal(kept[i], cnt.astype(np.int16)))
                self.assertTrue(np.array_equal(
                    a_u[i], dynhd.evidence(traj.entropy, np.ones(traj.entropy.shape, bool))[0]
                    .astype(np.float32)))
                self.assertEqual(r["kind"], t11.tp.kind_of(b.items[q]))
                self.assertEqual(r["origin"], "T6b" if q in set(b.pilot) else "T8")
                content = (traj.final_ids != traj.eos_id) & (traj.final_ids != traj.mask_id)
                self.assertEqual(float(r["tre_content"]),
                                 baselines.tre(traj.entropy, traj.mask_state, positions=content))
                self.assertEqual(float(r["tre_uniform"]),
                                 baselines.tre(traj.entropy, traj.mask_state, weighting="uniform"))
                late = features.late_regret(traj, key=tools.key)
                self.assertTrue(same(float(r["late_regret"]), late))
                self.assertEqual(r["truncated"] == "True", features.label_measures(traj)["truncated"])
                t = w.wb.modes(arm)[q]
                if not t["correct"]:
                    self.assertEqual(r["truncated"] == "True", t["truncated"])
        s = w.summary()
        llada = [r for r in rows.values() if r["arm"] == "llada"]
        direct = 0
        for r in llada:
            traj = logging_patch.Trajectory.load(w.paths.data_dir / b.manifests["llada"][r["qid"]]["file"])
            direct += int((baselines.revealing(traj.mask_state).sum(axis=1) == 1).all())
        self.assertEqual(s["one_reveal_per_round"]["llada"], direct)
        with np.load(w.paths.evidence, allow_pickle=False) as z:
            for arm in ARMS:
                for kind in KINDS:
                    sel = [i for i, (a, q) in enumerate(zip(z["arm"], z["qid"]))
                           if str(a) == arm and rows[(arm, str(q))]["kind"] == kind]
                    want = float((z["kept"][sel] == 0).mean())
                    self.assertAlmostEqual(s["empty_steps"][arm][kind]["empty_share"], want)
        self.assertFalse(s["d5"]["fires"])
        me = sys.modules[__name__]
        real = me.compute

        def marked(traj, tools):
            return replace(real(traj, tools), late=(0.25, 0.75))
        w.clear()
        with mock.patch.object(me, "compute", marked):
            self.assertEqual(w.run(), 0, w.report())
        self.assertEqual({(r["late_regret"], r["late_regret_ids"]) for r in w.table()}, {("0.25", "0.75")})

    def test_input_and_code_checks(self):
        w = _World(self)
        bad = replace(w.pins, t11b=replace(w.pins.t11b, t11_counts="0" * 64))
        self.assertNotEqual(w.run(pins=bad), 0)
        self.assertIn("t11_counts.json has sha256", w.report())

        def refuse(_x):
            raise SystemExit("STOPPED - pre-existing code changed since the freeze: features")

        def differ(_x):
            raise SystemExit("STOPPED - certified inputs differ from the step-23c freeze")
        self.assertNotEqual(w.run(pins=replace(w.pins, assert_code=refuse)), 0)
        self.assertIn("the 23c freeze: STOPPED - pre-existing code changed", w.report())
        self.assertNotIn("LOCK 3", w.report())
        self.assertNotEqual(w.run(pins=replace(w.pins, assert_frozen=differ)), 0)
        rep = w.report()
        self.assertIn("the 23c freeze: STOPPED - certified inputs differ", rep)
        self.assertIn("LOCK 3 - T6d's eleven checks", rep)
        with mock.patch.object(sys.modules[__name__], "load",
                               lambda *a, **k: (_ for _ in ()).throw(Stop("t11_counts.json holds no "
                                                                         "`expected` for every llada "
                                                                         "dataset"))):
            self.assertNotEqual(w.run(), 0)
        self.assertFalse(w.paths.t12.exists())

    def test_lock3_and_frame(self):
        w = _World(self)
        b = w.wb.w
        q = next(q for q in sorted(b.items) if not w.wb.modes("dream")[q]["empty"]
                 and b.scenario[("dream", q)] != "incons")
        path = w.paths.data_dir / b.manifests["dream"][q]["file"]
        good = path.read_bytes()
        t6d.scenario_traj("dream", b.items[q], "incons").save(path)
        self.assertNotEqual(w.run(), 0)
        self.assertIn("LOCK 3: dream file: 1 answer(s)", w.report())
        path.write_bytes(good)
        real = load

        def shifted(*a, **k):
            inp = real(*a, **k)
            d = DATASETS[0]
            n, wr = inp.expected["llada"][d]
            inp.expected["llada"][d] = (n + 1, wr)
            return inp
        with mock.patch.object(sys.modules[__name__], "load", shifted):
            self.assertNotEqual(w.run(), 0)
        self.assertIn("not T11's", w.report())

        def wrong_shifted(*a, **k):
            inp = real(*a, **k)
            d = DATASETS[1]
            n, wr = inp.expected["dream"][d]
            inp.expected["dream"][d] = (n, wr + 1)
            return inp
        with mock.patch.object(sys.modules[__name__], "load", wrong_shifted):
            self.assertNotEqual(w.run(), 0)
        self.assertIn("not T11's", w.report())
        self.assertFalse(w.paths.t12.exists())
        self.assertEqual(w.run(), 0, w.report())

    def test_lock4_pass_checks(self):
        w = _World(self)
        me = sys.modules[__name__]
        wrong_q = next(q for q, r in sorted(w.wb.modes("llada").items())
                       if not r["correct"] and not r["empty"])
        b = w.wb.w
        wrong_path = (w.paths.data_dir / b.manifests["llada"][wrong_q]["file"]).resolve()
        real_load = me.load
        for k, shift in (("stable_top3", lambda v: v + 1e-12), ("copy_run", lambda v: v + 1)):
            def t11_shift(*a, _k=k, _f=shift, **kw):
                inp = real_load(*a, **kw)
                row = inp.base.modes["llada"][wrong_q]
                inp.base.modes["llada"][wrong_q] = dict(row, **{_k: _f(row[_k])})
                return inp
            with mock.patch.object(me, "load", t11_shift):
                self.assertNotEqual(w.run(), 0)
            self.assertIn("label = T11's row: 1 answer(s)", w.report(), k)
        real_measure = t6d.measure_arm

        def measure_shift(arm, *a):
            m = real_measure(arm, *a)
            if arm == "dream":
                q = next(q for q, r in sorted(m.rows.items()) if not r["empty"])
                m.rows[q] = OrderedDict(m.rows[q], cands_top3=m.rows[q]["cands_top3"] + 1)
            return m
        with mock.patch.object(t6d, "measure_arm", measure_shift):
            self.assertNotEqual(w.run(), 0)
        self.assertIn("label = T6d's pass: 1 answer(s)", w.report())
        real_tbp = baselines.tre_by_position

        def content_only(ent, rev, positions=None, _r=real_tbp):
            return _r(ent, rev, positions) + (0.0 if positions is None else 1.0)
        with mock.patch.object(baselines, "tre_by_position", content_only):
            self.assertNotEqual(w.run(), 0)
        self.assertIn("TRE: ", w.report().split("STATUS")[-1])
        for target, fn, msg in (
                (baselines, "ave_entropy", "P: "), (baselines, "tre_by_position", "TRE: "),
                (baselines, "reveal_log_problem", "reveal log: ")):
            real = getattr(target, fn)
            if fn == "ave_entropy":
                new = lambda e, _r=real: _r(e) + 1e-9                    # noqa: E731
            elif fn == "tre_by_position":
                new = lambda *a, _r=real, **k: _r(*a, **k) + 1.0           # noqa: E731
            else:
                new = lambda ms: "re-masked"                               # noqa: E731
            with mock.patch.object(target, fn, new):
                self.assertNotEqual(w.run(), 0)
            self.assertIn(msg, w.report().split("STATUS")[-1], fn)
        real_read = me.read_trajectory

        def other_ids(path):
            sha, traj = real_read(path)
            if Path(path).resolve() == wrong_path:
                traj.eos_id = 5
            return sha, traj
        with mock.patch.object(me, "read_trajectory", other_ids):
            self.assertNotEqual(w.run(), 0)
        self.assertIn("ids: 1 answer(s)", w.report())

        def other_sha(path):
            sha, traj = real_read(path)
            return ("0" * 64 if Path(path).resolve() == wrong_path else sha), traj
        with mock.patch.object(me, "read_trajectory", other_sha):
            self.assertNotEqual(w.run(), 0)
        self.assertIn("file: 1 answer(s)", w.report())
        real_compute = me.compute

        def inf_tre(traj, tools):
            c = real_compute(traj, tools)
            if traj.question_id == wrong_q and tools.arm == "llada":
                c = replace(c, tre=(float("inf"), c.tre[1], c.tre[2]), tre_check=(float("inf"), c.tre_check[1]))
            return c
        with mock.patch.object(me, "compute", inf_tre):
            self.assertNotEqual(w.run(), 0)
        self.assertIn("finite: 1 answer(s)", w.report())
        self.assertFalse(w.paths.t12.exists())

    def test_regression(self):
        w = _World(self)
        tables = Path(w.paths.out_dir) / "tables"
        f19 = tables / F19C
        good = f19.read_text(encoding="utf-8")
        lines = good.splitlines()
        head = lines[0].split(",")

        def put(col, fn, row=1):
            cells = lines[row].split(",")
            j = head.index(col)
            cells[j] = fn(cells[j])
            f19.write_text("\n".join(lines[:row] + [",".join(cells)] + lines[row + 1:]) + "\n",
                           encoding="utf-8")
        sample = {k for arm in ARMS for k in sorted(
            ((r["arm"], r["dataset"], r["qid"]) for r in read_csv_rows(f19) if r["arm"] == arm),
            key=lambda k: sha256_bytes((REGRESS_SEED + k[0] + ":" + k[1] + ":" + k[2]).encode()))[:5]}
        row = next(i for i, ln in enumerate(lines[1:], 1)
                   if tuple(ln.split(",")[:3]) in sample)
        for col, fn, msg in (("e_top3_life", lambda v: repr(float(v) * (1 + 1e-3)), "feature e_top3_life"),
                             ("stable_top3", lambda v: repr(float(v) + 1e-15), "feature stable_top3"),
                             ("e_all_rounds", lambda v: repr(float(v) + 1e-5), "Ave Entropy"),
                             ("e_all_rounds", lambda v: repr(float(v) + 1e-5), "feature e_all_rounds")):
            put(col, fn, row)
            self.assertNotEqual(w.run(), 0, msg)
            self.assertIn(msg, w.report())
            f19.write_text(good, encoding="utf-8")
        put("e_top3_life", lambda v: repr(float(v) * (1 + 1e-8)), row)
        self.assertEqual(w.run(), 0, w.report())
        self.assertIn("within tolerance: 1 ", w.report())
        w.clear()
        f19.write_text(good, encoding="utf-8")
        t21 = tables / T21A
        good21 = t21.read_bytes()
        rows = read_csv_rows(t21)
        k = next(i for i, r in enumerate(rows) if (r["arm"], r["dataset"], r["qid"]) in sample)
        rows[k]["tre"] = repr(float(rows[k]["tre"]) + 1.0)
        with open(t21, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        self.assertNotEqual(w.run(), 0)
        self.assertIn("tre differs from 21a's", w.report())
        t21.write_bytes(good21)
        e21 = tables / E21C
        good21c = e21.read_bytes()
        with np.load(e21, allow_pickle=False) as z:
            ev = {n: z[n].copy() for n in z.files}
        i = next(j for j, key in enumerate(zip(ev["arm"], ev["dataset"], ev["qid"]))
                 if tuple(str(x) for x in key) in sample)
        for name, fix, msg in (("a_filtered", lambda a: a + 0.5, "21c's a_filtered differs"),
                               ("kept", lambda a: a + 1, "21c's kept counts differ")):
            ev2 = {n: v.copy() for n, v in ev.items()}
            ev2[name][i] = fix(ev2[name][i])
            np.savez_compressed(e21, **ev2)
            self.assertNotEqual(w.run(), 0)
            self.assertIn(msg, w.report())
        e21.write_bytes(good21c)
        traj_path = w.paths.fact_path(*sorted(sample)[0])
        traj_path.unlink()
        self.assertNotEqual(w.run(), 0)
        self.assertIn("a sampled trajectory is missing", w.report())
        _fact_world(w.paths)
        f19.unlink()
        self.assertNotEqual(w.run(), 0)
        self.assertIn("step19c_features.csv is missing", w.report())
        self.assertFalse(any(w.paths.t12.iterdir()) if w.paths.t12.exists() else False)

    def test_regression_more(self):
        w = _World(self)
        tables = Path(w.paths.out_dir) / "tables"
        keys = [(r["arm"], r["dataset"], r["qid"]) for r in read_csv_rows(tables / F19C)]
        for arm in ARMS:
            got = sample_keys(keys, arm, 5)
            want = sorted((k for k in keys if k[0] == arm),
                          key=lambda k: hashlib.sha256(("techqa-T12-regression:20260909:" + arm + ":"
                                                        + k[1] + ":" + k[2]).encode()).hexdigest())[:5]
            self.assertEqual(got, want)
            self.assertNotEqual(got, sorted(k for k in keys if k[0] == arm)[:5])
        first = sample_keys(keys, "llada", 1)[0]
        path = w.paths.fact_path(*first)
        good = path.read_bytes()
        traj = logging_patch.Trajectory.load(path)
        traj.block_length = 64
        traj.save(path)
        self.assertNotEqual(w.run(), 0)
        self.assertIn("a sampled trajectory fails 19c's file checks", w.report())
        traj = logging_patch.Trajectory.load(path)
        traj.block_length, traj.eos_id = 32, 7
        traj.final_ids = np.where(traj.final_ids == t6d.EOS, 7, traj.final_ids).astype(np.int32)
        traj.pred_ids = np.where(traj.pred_ids == t6d.EOS, 7, traj.pred_ids).astype(np.int32)
        traj.save(path)
        self.assertNotEqual(w.run(), 0)
        self.assertIn("fact QA's EOS or mask id is not techqa's", w.report())
        path.write_bytes(good)
        e21 = tables / E21C
        good21c = e21.read_bytes()
        with np.load(e21, allow_pickle=False) as z:
            ev = {n: z[n].copy() for n in z.files}
        i = next(j for j, key in enumerate(zip(ev["arm"], ev["dataset"], ev["qid"]))
                 if tuple(str(x) for x in key) == first)
        for name, fix, msg in (("a_unfiltered", lambda a: a * 2 + 1, "21c's a_unfiltered differs"),
                               ("question", None, "21c's question text differs")):
            ev2 = {n: v.copy() for n, v in ev.items()}
            if fix is None:
                q = ev2["question"].astype(object)
                q[i] = "another question"
                ev2["question"] = np.array(q.tolist())
            else:
                ev2[name][i] = fix(ev2[name][i])
            np.savez_compressed(e21, **ev2)
            self.assertNotEqual(w.run(), 0)
            self.assertIn(msg, w.report())
        e21.write_bytes(good21c)
        t21 = tables / T21A
        good21 = t21.read_bytes()
        rows = [r for r in read_csv_rows(t21) if (r["arm"], r["dataset"], r["qid"]) != first]
        with open(t21, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        self.assertNotEqual(w.run(), 0)
        self.assertIn("a sampled row is not in 21a's or 21c's table", w.report())
        t21.write_bytes(good21)
        f19 = tables / F19C
        good19 = f19.read_text(encoding="utf-8")
        f19.write_text(good19.splitlines()[0] + "\n", encoding="utf-8")
        self.assertNotEqual(w.run(), 0)
        self.assertIn("llada: no fact-QA row to sample", w.report())
        f19.write_text(good19, encoding="utf-8")
        self.assertEqual(w.run(), 0, w.report())

    def test_screens_on_rows(self):
        rng = np.random.default_rng(11)
        rows = []
        for arm in ARMS:
            for i in range(80):
                wrong = i % 2 == 0
                st = float(rng.random())
                r = OrderedDict([("arm", arm), ("correct", not wrong)])
                for k in list(FEATURE_NAMES) + list(features.TABLE_FEATURES):
                    r[k] = float(rng.random())
                r["stable_top3"], r["n_content"] = st, float(i % 7)
                # a near-copy of stable_top3 on the wrong answers only
                r["stable_mean"] = st if wrong else float(rng.random())
                rows.append(r)
        reg = screens(rows, {"stable_mean": "NEAR_COPY", "e_top3_life": "DETECTOR"})
        self.assertEqual(reg["stable_mean"]["final_role"], "NEAR_COPY")
        self.assertIn("NEAR-COPY", reg["stable_mean"]["flags"])
        self.assertEqual(reg["e_top3_life"]["final_role"], "DETECTOR")
        self.assertEqual(reg["e_top3_life"]["fact_qa_final_role"], "DETECTOR")
        self.assertIsNone(reg["regret_top3"]["fact_qa_final_role"])
        self.assertEqual(list(reg), list(FEATURE_NAMES) + list(features.TABLE_FEATURES))

    def test_lock6_and_counts(self):
        w = _World(self)
        me = sys.modules[__name__]
        real = me.answer_pass

        def short(*a, **k):
            p = real(*a, **k)
            return replace(p, rows=p.rows[:-1], a_filtered=p.a_filtered[:-1],
                           a_unfiltered=p.a_unfiltered[:-1], kept=p.kept[:-1], questions=p.questions[:-1])
        with mock.patch.object(me, "answer_pass", short):
            self.assertNotEqual(w.run(), 0)
        self.assertIn("LOCK 6: ", w.report())
        counts = w.paths.p11.counts
        good = counts.read_bytes()
        doc = json.loads(good.decode("utf-8"))
        doc["arms"]["dream"]["expected"].pop(DATASETS[-1])
        b = json_bytes(doc)
        write_atomic(counts, b)
        pins = replace(w.pins, t11b=replace(w.pins.t11b, t11_counts=sha256_bytes(b)))
        self.assertNotEqual(w.run(pins=pins), 0)
        self.assertIn("t11_counts.json holds no `expected` for every dream dataset", w.report())
        write_atomic(counts, good)
        self.assertFalse(w.paths.t12.exists())

    def test_probe_and_d5_in_the_run(self):
        w = _World(self)
        bad = replace(w.design, probes=((" ", dynhd.STOP),))
        self.assertNotEqual(w.run(design=bad), 0)
        self.assertIn("LOCK 5: DynHD's filter misreads a probe", w.report())
        self.assertEqual(w.run(design=replace(w.design, d5_threshold=-1.0)), 0, w.report())
        self.assertIn("FIRES", w.report())
        self.assertTrue(w.summary()["d5"]["fires"])


def run_tests() -> int:
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    print(f"  stepT12a_features.py sha256 {lf_sha256(Path(__file__))[:16]}...; "
          f"stepT11b_hand_labels.py {T11B_SHA256[:16]}... = its pin (line endings as LF)")
    return 0 if result.wasSuccessful() else 1


# ===========================================================================
# main
# ===========================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step T12-2: features, P, C, TRE and DynHD's evidence "
                                             "on techqa v1.0.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="tests with invented items (laptop)")
    mode.add_argument("--run", action="store_true",
                      help="the run here (Modal's run_cpu does this without a flag)")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    if args.run or t8.on_modal():
        return run_t12a()
    print("Nothing done. On the laptop: --test. The run, on Modal:")
    print("  " + RUN_CMD)
    return 2


if __name__ == "__main__":
    sys.exit(main())
