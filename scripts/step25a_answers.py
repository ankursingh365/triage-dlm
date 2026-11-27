#!/usr/bin/env python3
"""
Step 25a - every answer as it was scored, with its query and hypothesis (CRADLE, Phase G;
it touches Phase T)
==========================================================================================

    python scripts\\step25a_answers.py --test
    modal run --detach modal_app.py::run_cpu --script step25a_answers.py
    modal volume get --force triage-outputs step25a_answers.txt .

Design: claude/step25-design.md (approved by Ankur 2026-11-26), stage A, with change C1
(section 9: stage A is this script on modal_app.py's CPU runner, which holds both models'
tokenizers; LOCK 2's fact-QA half is the trajectories' freeze and the certified decoder).
CPU only, about 15-30 minutes, no GPU. Step 25b reads the file this writes.

WHAT IT DOES
============
fact QA   step 18f's 24,579 rows (both models; TriviaQA, HotpotQA, CommonsenseQA). Each
          trajectory's bytes = the 23c freeze's trajectory list; the answer is
          gold_match.final_answer(final ids, the model's tokenizer) - the certified decoder
          step 18f scored; the question is the trajectory's own (what the model saw; for
          CommonsenseQA without its choices).
techqa    T12's frame (LLaDA 2,423 + Dream 2,406 = 4,829): T12a's three files on T12-2's
          pins (T12b's reader), T8's answers through T11b's loader (v1.0, T9's pins, T10's
          tables); the question is the pipeline's record.

For each: query = question + " " + answer and hypothesis = "<question> Answer: <answer>"
(src\\evidence.py; 24a section 4.1). No gold, no correctness label goes into the file.

THE LOCKS - nothing is written unless all pass
==============================================
LOCK 1  inputs   T12a's files (T12b's read_techqa), T11b's loader; 18f's table and 21c's
                 evidence on the 23c freeze; the trajectory list = the freeze manifest's
LOCK 2  answers  fact QA: every trajectory file's sha256 = the list's, its qid = the row's,
                 its question non-empty and = 21c's (TriviaQA, HotpotQA); techqa: every
                 answer re-scored by techqa_match = T10's verdict = T12a's `correct`, its
                 question = T12a's; one row per answer, the counts of section 1
LOCK 3  file     written once; the record names its sha256 and this script's

FILES
    triage-data:  step25/step25a_answers.jsonl   (questions and answers: Ankur does not open it)
    triage-outputs: tables/step25a_answers.json  (counts and digests), step25a_answers.txt

A6: the report prints counts and digests only - no question, answer, qid or gold.
"""

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
try:
    from src import config  # noqa: E402,F401
    del config                                  # imported to check src/ is reachable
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

T12B = ("stepT12b_crossfit.py", "33683bd1056b6fb125c60abfe655347e94fbcacc8885eb784c13d64a77f4a216")


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pinned(name: str, path: Path, pin: Optional[str]):
    """A step's module, after the sha256 of its LF text."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; step 25a imports its code.")
    if pin is not None and lf_sha256(path) != pin:
        raise SystemExit(f"{path.name} has sha256 {lf_sha256(path)[:16]}..., pinned {pin[:16]}... "
                         f"Step 25a must use the code that made the earlier steps.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


t12b = load_pinned("stepT12b_for_25a", HERE / T12B[0], T12B[1])
t12a, t11b, t11, t10, t6d = t12b.t12a, t12b.t11b, t12b.t11, t12b.t11.t10, t12b.t6d
from src import evidence as ev                                              # noqa: E402
from src import freeze, logging_patch                                       # noqa: E402
from src import gold_match as gm                                            # noqa: E402
from src import techqa_match as tm                                          # noqa: E402

# ===========================================================================
# Constants
# ===========================================================================

STEP = "25a"
DESIGN = "claude/step25-design.md (approved 2026-11-26), stage A, change C1"
FORMAT = "triage-step25a-answers/1"
RECORD_FORMAT = "triage-step25a-record/1"
ARMS = tuple(t12a.ARMS)
FACT_DATASETS = ("triviaqa", "hotpotqa", "commonsenseqa")
WITH_21C = ("triviaqa", "hotpotqa")             # 21c's evidence holds these questions
TECHQA_DATASETS = tuple(t12a.DATASETS)
FACT_TOTAL = 24579                              # step 18f's table, both models (23c)
TABLE_18F = t12b.TABLE_18F
E21C = t12a.E21C
REPORT = "step25a_answers.txt"
ANSWERS = "step25a_answers.jsonl"
RECORD = "step25a_answers.json"
RUN_CMD = "modal run --detach modal_app.py::run_cpu --script step25a_answers.py"
GET_CMD = f"modal volume get --force triage-outputs {REPORT} ."
ROW_KEYS = ("set", "arm", "dataset", "qid", "question", "answer", "query", "hypothesis")

sha256_bytes = t6d.sha256_bytes
file_sha = t6d.file_sha


class Stop(RuntimeError):
    """A condition that ends the run; the message says what to do."""


STOPS = tuple({Stop, t12b.Stop, t12a.Stop, t11b.Stop, t11.Stop, t10.Stop, t6d.Stop})

_lines: List[str] = []
QUIET = [False]


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(title: str) -> None:
    del _lines[:]
    say("=" * 78)
    say(f"  TRIAGE - step 25a: {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if not QUIET[0]:
        print(f"\nSaved to {path}")


def call_hook(fn: Callable, arg, what: str) -> None:
    try:
        fn(arg)
    except SystemExit as exc:
        raise Stop(f"{what}: {str(exc).strip()}")


def write_once(path: Path, data: bytes) -> str:
    path = Path(path)
    if path.exists():
        if path.read_bytes() == data:
            return "unchanged"
        raise Stop(f"{path.name} already exists with other content; nothing was replaced")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return "written"


# ===========================================================================
# Paths, pins, the design
# ===========================================================================

class Paths(t12b.Paths):
    @property
    def step25(self) -> Path:
        return Path(self.data_dir) / "step25"

    @property
    def answers(self) -> Path:
        return self.step25 / ANSWERS

    @property
    def record(self) -> Path:
        return Path(self.out_dir) / "tables" / RECORD

    @property
    def repo_root(self) -> Path:
        return Path(self.data_dir).parent

    def traj_list(self, manifest: dict) -> Path:
        return self.repo_root / str(manifest["trajectories"]["list"])


@dataclass
class Pins:
    t12b: object = field(default_factory=lambda: t12b.Pins())
    t12a: object = field(default_factory=lambda: t12a.Pins())
    freeze_manifest: Callable[[], dict] = freeze.load_manifest
    assert_frozen: Callable = freeze.assert_frozen


@dataclass
class Design:
    fact_total: int = FACT_TOTAL
    t12b: object = field(default_factory=lambda: t12b.Design())
    t12a: object = field(default_factory=lambda: t12a.Design())


# ===========================================================================
# LOCK 1 and LOCK 2 - fact QA
# ===========================================================================

def read_18f(paths: Paths) -> List[Tuple[str, str, str]]:
    keys = []
    for r in t12b.read_table(paths.certified(TABLE_18F), ("arm", "dataset", "qid")):
        key = (r["arm"], r["dataset"], r["qid"])
        if key[0] in ARMS and key[1] in FACT_DATASETS:
            keys.append(key)
    return keys


def read_list(paths: Paths, pins: Pins) -> Tuple[Dict[str, str], str]:
    """The 23c freeze's trajectory list, on the manifest's sha256: path -> sha256."""
    try:
        manifest = pins.freeze_manifest()
    except SystemExit as exc:
        raise Stop(f"the freeze manifest: {str(exc).strip()}")
    info = manifest.get("trajectories") or {}
    path = paths.traj_list(manifest)
    if not path.is_file():
        raise Stop(f"{info.get('list')} (the frozen trajectory list) is missing")
    sha = file_sha(path)
    if sha != info.get("list_sha256"):
        raise Stop("the frozen trajectory list differs from the freeze manifest's sha256")
    return {str(e["path"]): str(e["sha256"]) for e in freeze.read_trajectory_list(path)}, sha


def read_21c(paths: Paths) -> Dict[Tuple[str, str, str], str]:
    with np.load(paths.certified(E21C), allow_pickle=False) as z:
        return {(str(a), str(d), str(q)): str(t) for a, d, q, t in
                zip(z["arm"], z["dataset"], z["qid"], z["question"])}


def fact_rows(paths: Paths, keys: Sequence[Tuple[str, str, str]], listed: Dict[str, str],
              q21: Dict[Tuple[str, str, str], str], tokenizers: Callable[[str], object]
              ) -> Tuple[List["OrderedDict"], Counter]:
    """LOCK 2 for fact QA: each trajectory on the freeze, decoded by the certified decoder."""
    toks: Dict[str, object] = {}
    rows, stats = [], Counter()
    for key in keys:
        arm, ds, qid = key
        path = paths.fact_path(arm, ds, qid)
        name = freeze.rel(path, paths.repo_root)
        if name not in listed:
            raise Stop(f"a {arm} {ds} trajectory is not in the frozen trajectory list")
        if not path.is_file():
            raise Stop(f"a {arm} {ds} trajectory is missing")
        if sha256_bytes(path.read_bytes()) != listed[name]:
            raise Stop(f"a {arm} {ds} trajectory's bytes differ from the freeze")
        traj = logging_patch.Trajectory.load(path)
        if str(traj.question_id) != qid:
            raise Stop(f"a {arm} {ds} trajectory holds another question id")
        question = str(traj.question)
        if not question.strip():
            raise Stop(f"a {arm} {ds} trajectory holds no question")
        if ds in WITH_21C:
            if key not in q21:
                raise Stop(f"a {arm} {ds} row is not in 21c's evidence")
            if q21[key] != question:
                raise Stop(f"a {arm} {ds} trajectory's question differs from 21c's")
            stats["question_21c"] += 1
        if arm not in toks:
            toks[arm] = tokenizers(arm)
        answer = gm.final_answer(traj.final_ids, toks[arm])
        stats["empty"] += int(not answer.strip())
        rows.append(make_row("fact", arm, ds, qid, question, answer))
    return rows, stats


# ===========================================================================
# LOCK 1 and LOCK 2 - techqa
# ===========================================================================

def rescore(item: dict, answer: str) -> bool:
    return bool(tm.match(item, answer).correct)


def techqa_rows(tq, base) -> Tuple[List["OrderedDict"], Counter]:
    """LOCK 2 for techqa: T8's answer, re-scored = T10's verdict = T12a's flag."""
    rows, stats = [], Counter()
    for (arm, ds, qid), row, q12 in zip(tq.keys, tq.rows, tq.questions):
        item = base.items.get(qid)
        a = (base.answers.get(arm) or {}).get(qid)
        t = (base.tables.get(arm) or {}).get(qid)
        rec = base.records.get(qid)
        if item is None or a is None or t is None or rec is None:
            raise Stop(f"a {arm} techqa answer of T12a's frame is not in T11's inputs")
        if a.get("dataset") != ds:
            raise Stop(f"a {arm} techqa answer's dataset is not T12a's")
        answer = str(a["answer"])
        verdict = rescore(item, answer)
        if verdict != bool(t["correct"]) or verdict != (row["correct"] == "True"):
            raise Stop(f"a {arm} techqa answer re-scored by techqa_match is not T10's verdict")
        question = str(rec.question)
        if question != q12 or not question.strip():
            raise Stop(f"a {arm} techqa question is not T12a's")
        stats["empty"] += int(not answer.strip())
        stats["rescored"] += 1
        rows.append(make_row("techqa", arm, ds, qid, question, answer))
    return rows, stats


def make_row(kind: str, arm: str, ds: str, qid: str, question: str, answer: str) -> "OrderedDict":
    return OrderedDict([("set", kind), ("arm", arm), ("dataset", ds), ("qid", qid),
                        ("question", question), ("answer", answer),
                        ("query", ev.query_text(question, answer)),
                        ("hypothesis", ev.hypothesis(question, answer))])


# ===========================================================================
# The file, the record
# ===========================================================================

def answers_bytes(rows: Sequence[dict], head: "OrderedDict") -> bytes:
    lines = [json.dumps(head, ensure_ascii=True)]
    lines += [json.dumps(r, ensure_ascii=True) for r in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def read_answers(path: Path, record: dict) -> Tuple[dict, List[dict]]:
    """Step 25b's reader: the file on its record's sha256, rows in the record's counts."""
    raw = Path(path).read_bytes()
    if sha256_bytes(raw) != (record.get("files") or {}).get(ANSWERS):
        raise ValueError(f"{ANSWERS} differs from its record")
    lines = raw.decode("utf-8").splitlines()
    head, rows = json.loads(lines[0]), [json.loads(x) for x in lines[1:] if x.strip()]
    if head.get("format") != FORMAT or len(rows) != record.get("rows"):
        raise ValueError(f"{ANSWERS} is not step 25a's file")
    if any(tuple(r) != ROW_KEYS for r in rows):
        raise ValueError(f"{ANSWERS} holds a row with other fields")
    return head, rows


def counts_of(rows: Sequence[dict]) -> "OrderedDict":
    c = Counter((r["set"], r["arm"], r["dataset"]) for r in rows)
    out: "OrderedDict" = OrderedDict()
    for kind, dss in (("fact", FACT_DATASETS), ("techqa", TECHQA_DATASETS)):
        out[kind] = OrderedDict((arm, OrderedDict((d, c[(kind, arm, d)]) for d in dss)) for arm in ARMS)
    return out


def quantiles(values: Sequence[int]) -> List[int]:
    if not values:
        return []
    return [int(np.percentile(values, q, method="lower")) for q in (0, 50, 90, 99, 100)]


# ===========================================================================
# The run
# ===========================================================================

def run_25a(paths: Optional[Paths] = None, pins: Optional[Pins] = None,
            design: Optional[Design] = None, tokenizers: Callable[[str], object] = t6d.hf_tokenizer,
            t11_loader: Optional[Callable] = None) -> int:
    paths, pins, design = paths or Paths(), pins or Pins(), design or Design()
    banner("every answer as scored, with its query and hypothesis")
    say(f"  Design: {DESIGN}")
    say(f"  Code: scripts\\{T12B[0]} {T12B[1][:16]}... = its pin (T12a {t12b.T12A_SHA256[:12]}..., "
        f"T11b {t12a.T11B_SHA256[:12]}...)")
    say(f"        scripts\\step25a_answers.py {lf_sha256(Path(__file__))[:16]}...; "
        f"src\\evidence.py {lf_sha256(Path(ev.__file__))[:16]}...")
    status = {"LOCK 1": "NOT RUN", "LOCK 2": "NOT RUN", "LOCK 3": "NOT RUN"}
    failed = None
    try:
        # LOCK 1 -------------------------------------------------------------------
        current = "LOCK 1"
        say("")
        say("  LOCK 1 - the inputs")
        tq = t12b.read_techqa(paths, pins.t12b, design.t12b)
        inp = t12a.load(paths, pins.t12a, design.t12a, t11_loader)
        base = inp.base.t11
        for n in inp.notes:
            say(f"  {n}" if not n.startswith("  ") else n)
        call_hook(pins.assert_frozen, [paths.certified(n) for n in (TABLE_18F, E21C)], "the 23c freeze")
        keys = read_18f(paths)
        if len(keys) != design.fact_total or len(set(keys)) != len(keys):
            raise Stop(f"{TABLE_18F} holds {len(keys)} fact-QA rows ({len(set(keys))} distinct), "
                       f"not {design.fact_total}")
        listed, list_sha = read_list(paths, pins)
        q21 = read_21c(paths)
        shas = OrderedDict([(TABLE_18F, file_sha(paths.certified(TABLE_18F))),
                            (E21C, file_sha(paths.certified(E21C))),
                            (freeze.TRAJ_LIST_NAME, list_sha)])
        shas.update(tq.shas)
        shas.update((k, v) for k, v in inp.shas.items() if k not in shas)
        say("    T12a's files on T12-2's pins: " + ", ".join(f"{n} {s[:12]}..." for n, s in tq.shas.items()
                                                          if n.startswith("t12")))
        say("    T11b's loader: v1.0, T9's certificate, T8's answers, T10's results and tables")
        say(f"    {TABLE_18F} and {E21C} on the 23c freeze; {len(keys):,} fact-QA rows")
        say(f"    the frozen trajectory list {list_sha[:16]}... = the manifest's; {len(listed):,} files")
        status[current] = "PASS"

        # LOCK 2 -------------------------------------------------------------------
        current = "LOCK 2"
        say("")
        say("  LOCK 2 - the answers")
        frows, fstats = fact_rows(paths, sorted(keys), listed, q21, tokenizers)
        trows, tstats = techqa_rows(tq, base)
        rows = frows + trows
        ids = [(r["set"], r["arm"], r["dataset"], r["qid"]) for r in rows]
        if len(set(ids)) != len(ids):
            raise Stop("an answer appears twice")
        totals = {arm: sum(1 for r in trows if r["arm"] == arm) for arm in ARMS}
        want = {arm: design.t12b.techqa_totals[arm][0] for arm in ARMS}
        if totals != want or len(frows) != design.fact_total:
            raise Stop(f"the rows are {len(frows)} fact QA and {totals} techqa, not "
                       f"{design.fact_total} and {want}")
        say(f"    fact QA: {len(frows):,} trajectories = the freeze's bytes; each qid = its row's;")
        say(f"      answers by gold_match.final_answer with each model's tokenizer; "
            f"{fstats['question_21c']:,} questions = 21c's")
        say(f"    techqa: {tstats['rescored']:,} answers re-scored by techqa_match = T10's verdict = "
            f"T12a's flag;")
        say("      every question = T12a's")
        say(f"    empty answers: fact QA {fstats['empty']:,}, techqa {tstats['empty']:,} (kept: 24a D4)")
        counts = counts_of(rows)
        for kind, by in counts.items():
            for arm, c in by.items():
                say(f"    {kind:<7}{arm:<6}" + "  ".join(f"{d} {n:,}" for d, n in c.items()))
        status[current] = "PASS"

        # LOCK 3 -------------------------------------------------------------------
        current = "LOCK 3"
        head = OrderedDict([("format", FORMAT), ("step", STEP), ("design", DESIGN),
                            ("rows", len(rows)), ("keys", list(ROW_KEYS))])
        data_ = answers_bytes(rows, head)
        qlen = [len(r["query"].split()) for r in rows]
        record = OrderedDict([
            ("format", RECORD_FORMAT), ("step", STEP), ("design", DESIGN),
            ("code", OrderedDict([("scripts/step25a_answers.py", lf_sha256(Path(__file__))),
                                  (f"scripts/{T12B[0]}", T12B[1]),
                                  ("src/evidence.py", lf_sha256(Path(ev.__file__))),
                                  ("src/gold_match.py", lf_sha256(Path(gm.__file__))),
                                  ("src/techqa_match.py", lf_sha256(Path(tm.__file__)))])),
            ("inputs", shas), ("rows", len(rows)), ("counts", counts),
            ("empty_answers", OrderedDict([("fact", fstats["empty"]), ("techqa", tstats["empty"])])),
            ("query_words_quantiles_0_50_90_99_100", quantiles(qlen)),
            ("files", OrderedDict([(ANSWERS, sha256_bytes(data_))]))])
        rb = t6d.json_bytes(record)
        how_a = write_once(paths.answers, data_)
        how_r = write_once(paths.record, rb)
        status[current] = "PASS"
        say("")
        say("  LOCK 3 - written once")
        say(f"    {sha256_bytes(data_)}  data:step25/{ANSWERS} ({how_a})")
        say(f"    {sha256_bytes(rb)}  tables/{RECORD} ({how_r})")
        say(f"    query words (min, median, p90, p99, max): {quantiles(qlen)}")
    except STOPS as exc:
        failed = (current, str(exc))
        status[current] = "FAIL"
    say("")
    say("  PHASE T (Ankur's rule: flagged)")
    say("    - Read: techqa v1.0, T8's answers, T10's tables, T12a's files (all sealed, Phase T")
    say("      complete). Nothing in Phase T is written or changed.")
    say("    - A6: counts and digests only - no question, answer, qid or gold printed.")
    say("")
    say("=" * 78)
    say("  " + "   ".join(f"{k} {v}" for k, v in status.items()))
    if failed:
        say(f"  RESULT: STOP at {failed[0]} - {failed[1]}")
        say("  Nothing was written. Send this report to Claude.")
    else:
        say("  RESULT: PASS - step 25a complete. Send this report to Claude; step 25b reads the file.")
    say(f"  Fetch this report:  {GET_CMD}")
    say("=" * 78)
    save_report(paths.report(REPORT))
    return 1 if failed else 0


# ===========================================================================
# --test: T12b's invented world (T12a after a PASS, 18f, 19c, 21c, the trajectories)
# ===========================================================================

class _T12bWorld(t12b._World):
    """T12b's world without 22c's stored scores (step 25a does not read them)."""

    def write_22c(self) -> None:
        pass


class _World:
    def __init__(self, case: unittest.TestCase, per_cell: int = 4):
        self.b = _T12bWorld(case, per_cell=per_cell)
        p = self.b.paths
        self.paths = Paths(data_dir=p.data_dir, out_dir=p.out_dir, scripts_dir=HERE)
        self.write_list()
        self.pins = Pins(t12b=self.b.pins, t12a=self.b.a.pins, freeze_manifest=lambda: self.manifest,
                         assert_frozen=lambda ps: None)
        self.design = Design(fact_total=len(read_18f(self.paths)), t12b=self.b.design,
                             t12a=self.b.a.design)

    def fact_files(self) -> List[Path]:
        return [self.paths.fact_path(*k) for k in read_18f(self.paths)]

    def write_list(self) -> None:
        tables = Path(self.paths.out_dir) / "tables"
        lst = tables / freeze.TRAJ_LIST_NAME
        with open(lst, "w", encoding="utf-8") as fh:
            for f in sorted(self.fact_files()):
                fh.write(json.dumps({"path": freeze.rel(f, self.paths.repo_root),
                                     "sha256": file_sha(f)}) + "\n")
        self.manifest = {"trajectories": {"list": freeze.rel(lst, self.paths.repo_root),
                                          "list_sha256": file_sha(lst)}}

    def run(self, **kw) -> int:
        QUIET[0] = True
        try:
            return run_25a(paths=self.paths, pins=kw.pop("pins", self.pins),
                           design=kw.pop("design", self.design),
                           tokenizers=kw.pop("tokenizers", lambda arm: t12a.CharTok()),
                           t11_loader=self.b.a.wb.w.loader, **kw)
        finally:
            QUIET[0] = False

    def report(self) -> str:
        return self.paths.report(REPORT).read_text(encoding="utf-8")

    def clear(self) -> None:
        for p in (self.paths.answers, self.paths.record):
            if p.exists():
                p.unlink()


class TestRun(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.case = cls("test_pass")
        cls.w = _World(cls.case)

    def setUp(self):
        self.w.clear()

    def written(self):
        rec = json.loads(self.w.paths.record.read_text(encoding="utf-8"))
        return rec, read_answers(self.w.paths.answers, rec)[1]

    def test_pass(self):
        self.assertEqual(self.w.run(), 0, self.w.report())
        rec, rows = self.written()
        self.assertEqual(rec["code"]["scripts/step25a_answers.py"], lf_sha256(Path(__file__)))
        fact = [r for r in rows if r["set"] == "fact"]
        tq = [r for r in rows if r["set"] == "techqa"]
        self.assertEqual(len(fact), self.w.design.fact_total)
        self.assertEqual(len(tq), sum(v[0] for v in self.w.design.t12b.techqa_totals.values()))
        self.assertEqual({r["dataset"] for r in fact}, set(FACT_DATASETS))
        # the answers are the certified decoder's, on the trajectory itself
        for r in fact:
            traj = logging_patch.Trajectory.load(self.w.paths.fact_path(r["arm"], r["dataset"], r["qid"]))
            self.assertEqual(r["answer"], gm.final_answer(traj.final_ids, t12a.CharTok()))
            self.assertEqual(r["question"], traj.question)
            self.assertEqual(r["query"], ev.query_text(r["question"], r["answer"]))
            self.assertEqual(r["hypothesis"], ev.hypothesis(r["question"], r["answer"]))
        base = t12a.load(self.w.paths, self.w.pins.t12a, self.w.design.t12a, self.w.b.a.wb.w.loader).base.t11
        for r in tq:
            self.assertEqual(r["answer"], base.answers[r["arm"]][r["qid"]]["answer"])
        # A6: no question or answer text in the report or the record
        text = self.w.report() + self.w.paths.record.read_text(encoding="utf-8")
        for s in ("SECRETQ", "SECRETA") + tuple(t12a.SECRETS):
            self.assertNotIn(s, text)
        for r in rows[:50]:
            self.assertNotIn(r["qid"], self.w.report())
        # a second run writes the same bytes
        self.assertEqual(self.w.run(), 0)
        self.assertIn("(unchanged)", self.w.report())

    def assertStops(self, lock: str, needle: str, **kw):
        self.assertEqual(self.w.run(**kw), 1)
        rep = self.w.report()
        self.assertIn(f"RESULT: STOP at {lock}", rep)
        self.assertIn(needle, rep)
        self.assertFalse(self.w.paths.answers.exists())
        self.assertFalse(self.w.paths.record.exists())

    def test_changed_trajectory(self):
        f = self.w.fact_files()[3]
        raw = f.read_bytes()
        try:
            f.write_bytes(raw + b"\0")
            self.assertStops("LOCK 2", "bytes differ from the freeze")
        finally:
            f.write_bytes(raw)

    def test_unlisted_trajectory(self):
        lst = Path(self.w.paths.out_dir) / "tables" / freeze.TRAJ_LIST_NAME
        raw = lst.read_bytes()
        try:
            lst.write_bytes(b"\n".join(raw.splitlines()[1:]) + b"\n")
            man = dict(self.w.manifest)
            self.w.manifest = {"trajectories": dict(man["trajectories"], list_sha256=file_sha(lst))}
            self.assertStops("LOCK 2", "not in the frozen trajectory list")
        finally:
            lst.write_bytes(raw)
            self.w.manifest = man

    def test_list_sha(self):
        man = self.w.manifest
        try:
            self.w.manifest = {"trajectories": dict(man["trajectories"], list_sha256="0" * 64)}
            self.assertStops("LOCK 1", "differs from the freeze manifest")
        finally:
            self.w.manifest = man

    def test_question_21c(self):
        orig = read_21c
        key = next(k for k in sorted(read_18f(self.w.paths)) if k[1] in WITH_21C)

        def bent(paths):
            out = orig(paths)
            out[key] = out[key] + " x"
            return out
        with mock.patch(f"{__name__}.read_21c", bent):
            self.assertStops("LOCK 2", "differs from 21c's")

    def test_qid(self):
        orig = logging_patch.Trajectory.load
        first = [True]

        def bent(path):
            t = orig(path)
            if first[0]:
                first[0] = False
                t.question_id = "other"
            return t
        with mock.patch.object(logging_patch.Trajectory, "load", staticmethod(bent)):
            self.assertStops("LOCK 2", "another question id")

    def test_rescore(self):
        orig = rescore
        hit = [0]

        def bent(item, answer):
            hit[0] += 1
            return orig(item, answer) != (hit[0] == 3)
        with mock.patch(f"{__name__}.rescore", bent):
            self.assertStops("LOCK 2", "not T10's verdict")

    def test_techqa_question(self):
        orig = techqa_rows

        def bent(tq, base):
            tq.questions[1] = tq.questions[1] + " x"
            return orig(tq, base)
        with mock.patch(f"{__name__}.techqa_rows", bent):
            self.assertStops("LOCK 2", "question is not T12a's")

    def test_counts(self):
        d = Design(fact_total=self.w.design.fact_total + 1, t12b=self.w.design.t12b, t12a=self.w.design.t12a)
        self.assertStops("LOCK 1", f"not {d.fact_total}", design=d)

    def test_t12a_pin(self):
        p = t12b.Pins(t12a_files=OrderedDict((n, "0" * 64) for n in t12b.T12A_FILES),
                      t8_manifests=self.w.b.pins.t8_manifests)
        pins = Pins(t12b=p, t12a=self.w.pins.t12a, freeze_manifest=self.w.pins.freeze_manifest,
                    assert_frozen=lambda ps: None)
        self.assertStops("LOCK 1", "not T12-2's", pins=pins)

    def test_frozen_hook(self):
        def stop(ps):
            raise SystemExit("changed")
        pins = Pins(t12b=self.w.pins.t12b, t12a=self.w.pins.t12a, freeze_manifest=self.w.pins.freeze_manifest,
                    assert_frozen=stop)
        self.assertStops("LOCK 1", "the 23c freeze", pins=pins)

    def test_write_once(self):
        self.w.paths.answers.parent.mkdir(parents=True, exist_ok=True)
        self.w.paths.answers.write_bytes(b"other\n")
        self.assertEqual(self.w.run(), 1)
        self.assertIn("RESULT: STOP at LOCK 3", self.w.report())
        self.assertEqual(self.w.paths.answers.read_bytes(), b"other\n")
        self.assertFalse(self.w.paths.record.exists())

    def test_reader(self):
        self.assertEqual(self.w.run(), 0)
        rec = json.loads(self.w.paths.record.read_text(encoding="utf-8"))
        self.assertEqual(len(read_answers(self.w.paths.answers, rec)[1]), rec["rows"])
        bad = dict(rec, files={ANSWERS: "0" * 64})
        with self.assertRaises(ValueError):
            read_answers(self.w.paths.answers, bad)


class TestParts(unittest.TestCase):

    def test_pin(self):
        self.assertEqual(lf_sha256(HERE / T12B[0]), T12B[1])

    def test_texts(self):
        self.assertEqual(ev.query_text(" Who  wrote\nX? ", " Bob "), "Who wrote X? Bob")
        self.assertEqual(ev.hypothesis("Who wrote X?", " Bob  Smith"), "Who wrote X? Answer: Bob Smith")
        self.assertEqual(ev.hypothesis("Who wrote X?", ""), "Who wrote X? Answer:")
        self.assertEqual(ev.query_text("Q?", ""), "Q?")

    def test_quantiles(self):
        self.assertEqual(quantiles([]), [])
        self.assertEqual(quantiles([3, 1, 2]), [1, 2, 2, 2, 3])


def run_tests() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="step25a_"))
    old = Path.cwd()
    try:
        import os
        os.chdir(tmp)
        suite = unittest.TestSuite()
        loader = unittest.defaultTestLoader
        for c in (TestParts, TestRun):
            suite.addTests(loader.loadTestsFromTestCase(c))
        res = unittest.TextTestRunner(verbosity=2).run(suite)
    finally:
        os.chdir(old)
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nRESULT: " + ("ALL TESTS PASS" if res.wasSuccessful() else "TESTS FAILED"))
    return 0 if res.wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 25a - every answer as scored")
    ap.add_argument("--test", action="store_true", help="run the tests (no data needed)")
    args = ap.parse_args(argv)
    if args.test:
        return run_tests()
    return run_25a()


if __name__ == "__main__":
    sys.exit(main())
