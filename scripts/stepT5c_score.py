#!/usr/bin/env python3
"""
Step T5c - scoring the sealed T5 sheets (an author check, under amendment A1)
=============================================================================

    python scripts\\stepT5c_score.py --test
    python scripts\\stepT5c_score.py --score --opened no      # after the retest is sealed

`--opened` records Ankur's answer to the question that section 12 of the
pre-registration (claude/stepT5-preregistration.md) leaves to T5c: did he open
any of the tool outputs of deviations V0-V2 (the collapsed working blocks of
Claude's tool calls in the chat)? no / yes / unsure. It is printed and changes
no figure.

WHAT IT READS - every sheet through scripts\\stepT5_human_worksheet.py itself
----------------------------------------------------------------------------
T5c loads the T5 tool, version 2 (its code digest is pinned below), and reads
with the tool's own functions, so a mark means here what it meant at --seal:

* the packet (index and sample) and the pinned inputs, by load_state;
* the sealed sheets, each checked against its seal record: Phase 1 parts A and
  B, the Phase 2 marks and the retest marks;
* t5_retest.json, checked against its release record;
* amendment A1, as recorded in t5_seals.jsonl.

Section 5 asks T5c to check every sealed file against two records:
t5_seals.jsonl, and the project's seal log, whose values are pinned below
(RECORDS). The retest's seal is not in the seal log yet: the report prints it
in full, and Claude checks it against the log.

T5c refuses to run before the retest is sealed: its report shows the Phase 2
results, which Ankur must not see before his retest (section 11.3).

WHAT IT COMPUTES - section 11.4
-------------------------------
Accuracy (primary; an author check, not independent, not blind)
    Ankur's share of valid = y over the 350 S1 items in Phase 2, with a Wilson
    95% interval. Also: the stratum-weighted estimate with t4_batch1's stratum
    sizes (with a stratified bootstrap interval, which was not registered and is
    labelled so), accuracy per domain and per kind with Wilson intervals, and
    the counts of each reason code.

Reliability (primary: the design-weighted intra-rater kappa)
    valid, Phase 2 against the retest. Each retest item counts with its
    stratum's weight N_h / k_h (strata N and Y, by the Phase 2 mark). Interval:
    a percentile bootstrap within the strata, 10,000 draws, seed 20260909.
    Secondary: the unweighted kappa over the retest items, with its analytic
    (Fleiss, Cohen & Everitt 1969) and bootstrap (over items) intervals; the
    wider lower bound is quoted. Also: both 2x2 tables, p_o, PABAK, p_pos,
    p_neg, the prevalence and bias indices, the share of Phase 2's n and y
    marks that the retest repeats, and how often an item marked n twice keeps
    its reason code. The gate does not apply when the two passes together mark
    fewer than 10 retest items n (each item counted once).

Secondary (descriptive)
    Phase 1, "not strictly blind": the shares of Phase 2's match codes
    c / w / a / d (Ankur's closed-book answer against the gold) over all 353
    items, per part, over S1, without the exposed items (H6 d), without the 17
    T4c items (V0), without V1's five items, and without all of these; the
    a-rate. The 17 T4c items and the 3 added items (S2) apart. Under D24, the
    share of S1 items that no pass marked n, which is the share kept unchanged.

WHAT IT WRITES
--------------
* outputs\\stepT5c_score.txt - counts, shares, hashes, qids and codes. No
  question, gold, answer or note (A6).
* data\\techqa\\checks\\t5c_items.jsonl and t5c.sha256 - a header, then one line
  per T5 item: its marks (codes only) and its status (D24): "invalid" when
  Phase 2 or the retest marked it n, else "valid". T6c reads its frame from it
  (D31). T5c is deterministic on sealed sheets: a second run writes the same
  bytes, and a different result for an existing file stops the run.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import sys
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from src import config, techqa                                     # noqa: E402
    from src import techqa_pilot as tp                                 # noqa: E402
except ImportError as exc:                                             # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                               # pragma: no cover
        pass

HERE = Path(__file__).resolve().parent
T5_SCRIPT = HERE / "stepT5_human_worksheet.py"
T5_CODE_DIGEST = "72fca19d5dd27a240261d4e3bb5400ce5428fd9708ac28340c958e5c988e1a7c"   # v2
WHO = "ankur"
STAGES = ("1A", "1B", "2", "R")
REPORT_NAME = "stepT5c_score.txt"
ITEMS_NAME = "t5c_items.jsonl"
MANIFEST_NAME = "t5c.sha256"
ITEMS_FORMAT = "techqa-t5c-items/1"
SEED = 20260909
DRAWS = 10_000
Z95 = NormalDist().inv_cdf(0.975)
V1_QIDS = ("phy_10004", "phy_10011", "phy_10023", "phy_10031", "phy_10034")
OPENED = ("no", "yes", "unsure")
MATCH_ORDER = ("c", "w", "a", "d")
REASON_ORDER = ("W", "M", "A", "U", "O")

# The project's records (claude/phase-t-techqa-plan.md, "T5b - the seal log";
# claude/stepT5-preregistration.md, sections 10 and 11.9).
RECORDS: "OrderedDict[str, str]" = OrderedDict([
    ("t5_sample.json", "74e9b69b2f251cebe21f6d8976e2c8bc96ebff8cd13f10e7b9d1a88ff0dc5a13"),
    ("t5_packet_index.json", "19fdf7d269008547077b429d69285d7c5c9b1dd50801e2afc971c1c269b560d2"),
    ("S1 qids", tp.S1_SHA256),
    ("amendment A1", "90f0d0b02f189e8da9e22df310d26e31bd3ffc7e38dd2c1a27a1bfed98970754"),
    ("seal 1A", "17455fc42275cd4f9cc5306cf9d104aba18172b19169ad82b5eb04fdc1785e8e"),
    ("seal 1B", "47051f62794c33f2a1de7e048b10cc6513ae2999a27b9db4049f4e15c8e0f9fb"),
    ("seal 2", "b4c9ee1b494dba36376d37e8d517f98769a5c7d07c182c088229f0bbfc3fc456"),
    ("Phase 2 sheet", "206224c9fb8cd2cf8faa6c5b4347de0a122c7a0ba182b5fe4f30111d5e449ffc"),
])

T4B_CONTEXT = (
    "T4b's verifier, an open model of another family, reproduced 279 of the 280",
    "grounded golds from the passage without seeing them, and all 175 computed golds",
    "from the question alone. Every executed gold is the output of running its code.")

_lines: List[str] = []
QUIET = [False]


def say(text: str = "") -> None:
    if not QUIET[0]:
        print(text, flush=True)
    _lines.append(text)


class Stop(RuntimeError):
    """Something T5c must not score past; the message says what."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_digest(data: bytes) -> str:
    """The T5 tool's own rule: CRLF read as LF, trailing newlines removed."""
    return sha256_bytes(data.decode("utf-8").replace("\r\n", "\n").rstrip("\n").encode("utf-8"))


def load_t5(path: Path = T5_SCRIPT, digest: Optional[str] = T5_CODE_DIGEST):
    """The T5 tool as a module, once its code digest is checked."""
    if not path.exists():
        raise Stop(f"{path} is missing")
    got = code_digest(path.read_bytes())
    if digest is not None and got != digest:
        raise Stop(f"{path.name} has code digest {got[:16]}..., not version 2's {digest[:16]}...; "
                   f"T5c reads the sheets with the tool that sealed them")
    name = "stepT5_worksheet_for_t5c"
    if name in sys.modules and getattr(sys.modules[name], "__file__", None) == str(path):
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                      # its dataclasses look the module up by name
    spec.loader.exec_module(mod)
    return mod


# ===========================================================================
# Statistics
# ===========================================================================

def wilson(k: float, n: float, z: float = Z95) -> Tuple[float, float]:
    """The Wilson score interval for k successes in n (Wilson 1927)."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


def kappa_of(t: np.ndarray) -> float:
    """Cohen's kappa of a 2x2 table of counts or weights: rows the first pass,
    columns the second, index 0 = y, 1 = n. NaN when it is undefined."""
    t = np.asarray(t, dtype=float)
    n = t.sum()
    if n <= 0:
        return float("nan")
    p = t / n
    po = p[0, 0] + p[1, 1]
    pe = p[0].sum() * p[:, 0].sum() + p[1].sum() * p[:, 1].sum()
    if np.isclose(pe, 1.0):
        return float("nan")
    return float((po - pe) / (1 - pe))


def kappa_se_fce(t: np.ndarray) -> float:
    """The large-sample standard error of kappa (Fleiss, Cohen & Everitt 1969)."""
    t = np.asarray(t, dtype=float)
    n = t.sum()
    if n <= 0:
        return float("nan")
    p = t / n
    rows, cols = p.sum(axis=1), p.sum(axis=0)
    po = float(np.trace(p))
    pe = float((rows * cols).sum())
    if np.isclose(pe, 1.0):
        return float("nan")
    k = p.shape[0]
    a = sum(p[i, i] * ((1 - pe) - (cols[i] + rows[i]) * (1 - po)) ** 2 for i in range(k))
    b = (1 - po) ** 2 * sum(p[i, j] * (cols[i] + rows[j]) ** 2
                            for i in range(k) for j in range(k) if i != j)
    c = (po * pe - 2 * pe + po) ** 2
    var = (a + b - c) / (n * (1 - pe) ** 4)
    return float(np.sqrt(max(var, 0.0)))


def agreement_stats(t: np.ndarray) -> "OrderedDict[str, float]":
    """p_o, PABAK, p_pos (agreement on y), p_neg (agreement on n), and the
    prevalence and bias indices (Byrt, Bishop & Carlin 1993)."""
    t = np.asarray(t, dtype=float)
    n = t.sum()
    yy, yn, ny, nn = t[0, 0], t[0, 1], t[1, 0], t[1, 1]
    po = (yy + nn) / n
    pos = 2 * yy + yn + ny
    neg = 2 * nn + yn + ny
    return OrderedDict([
        ("p_o", po), ("PABAK", 2 * po - 1),
        ("p_pos", 2 * yy / pos if pos else float("nan")),
        ("p_neg", 2 * nn / neg if neg else float("nan")),
        ("prevalence index", abs(yy - nn) / n), ("bias index", abs(yn - ny) / n)])


def percentile(values: np.ndarray) -> Tuple[float, float, int]:
    """The 95% percentile interval over the finite values, and how many were not."""
    v = np.asarray(values, dtype=float)
    ok = v[np.isfinite(v)]
    if ok.size == 0:
        return float("nan"), float("nan"), int(v.size)
    lo, hi = np.percentile(ok, [2.5, 97.5])
    return float(lo), float(hi), int(v.size - ok.size)


def kappa_from_cells(yy, yn, ny, nn) -> np.ndarray:
    """kappa over arrays of 2x2 cells (counts or weights), one per replicate."""
    yy, yn, ny, nn = (np.atleast_1d(np.asarray(x, dtype=float)) for x in (yy, yn, ny, nn))
    n = yy + yn + ny + nn
    with np.errstate(invalid="ignore", divide="ignore"):
        po = (yy + nn) / n
        pe = ((yy + yn) * (yy + ny) + (ny + nn) * (yn + nn)) / (n * n)
        k = (po - pe) / (1 - pe)
    k[np.isclose(pe, 1.0) | ~(n > 0)] = np.nan
    return k


def weighted_kappa_bootstrap(strata: Dict[str, Tuple[str, List[str]]],
                             weights: Dict[str, float], draws: int = DRAWS,
                             seed: int = SEED) -> np.ndarray:
    """Percentile-bootstrap replicates of the design-weighted kappa. `strata`
    maps a stratum to (its Phase 2 mark, the retest marks of its items). Items
    are resampled within their stratum and count with N_h / k_h."""
    rng = np.random.default_rng(seed)
    cells = {c: np.zeros(draws) for c in ("yy", "yn", "ny", "nn")}
    for h in sorted(strata):
        first, marks = strata[h]
        if not marks:
            continue
        arr = np.array([m == "n" for m in marks])
        idx = rng.integers(0, len(arr), size=(draws, len(arr)))
        n_count = arr[idx].sum(axis=1)
        cells[first + "y"] += weights[h] * (len(arr) - n_count)
        cells[first + "n"] += weights[h] * n_count
    return kappa_from_cells(cells["yy"], cells["yn"], cells["ny"], cells["nn"])


def unweighted_kappa_bootstrap(pairs: Sequence[Tuple[str, str]], draws: int = DRAWS,
                               seed: int = SEED) -> np.ndarray:
    """Percentile-bootstrap replicates of the unweighted kappa, over items."""
    rng = np.random.default_rng(seed)
    code = np.array([("yy", "yn", "ny", "nn").index(a + b) for a, b in pairs])
    idx = rng.integers(0, len(code), size=(draws, len(code)))
    picked = code[idx]
    return kappa_from_cells(*[(picked == c).sum(axis=1) for c in range(4)])


def stratified_accuracy_bootstrap(groups: Dict[Tuple[str, str], List[bool]],
                                  shares: Dict[Tuple[str, str], float],
                                  draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total = np.zeros(draws)
    for key in sorted(groups):
        arr = np.array(groups[key], dtype=float)
        idx = rng.integers(0, len(arr), size=(draws, len(arr)))
        total += shares[key] * arr[idx].mean(axis=1)
    return total


def criterion_text(value: float, lower: float, required: float, target: float) -> str:
    """The wording of section 8: the point estimate decides."""
    if not np.isfinite(value):
        return "not defined"
    if value < required:
        return f"FAILS (below {required:.2f})"
    out = "PASSES (target " + format(target, ".2f") + (" met)" if value >= target else " not met)")
    if not np.isfinite(lower) or lower < required:
        out += f"; the interval does not clear {required:.2f}"
    return out


def fmt(x: Optional[float], nd: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def fmt_ci(lo: float, hi: float, nd: int = 3) -> str:
    return f"[{fmt(lo, nd)}, {fmt(hi, nd)}]"


# ===========================================================================
# The sealed data
# ===========================================================================

@dataclass
class T5Data:
    rows: List[dict]                      # the sample rows of t5_sample.json, in sheet order
    marks2: Dict[str, dict]               # number -> match, valid, reason (no note)
    retest: List[dict]                    # t5_retest.json's items: r, qid, n, stratum, ...
    retest_marks: Dict[str, dict]         # R number -> valid, reason (no note)
    strata_info: Dict[str, dict]          # "N" / "Y" -> population, drawn
    batch_strata: Counter                 # (domain, kind) -> items in t4_batch1
    keeps: List[str]                      # T4c's kept items (12)
    fixes: List[str]                      # T4c's fixed items, under their new qids (5)
    seals: Dict[str, dict]                # stage -> seal record
    amendment: dict                       # A1 as recorded
    criteria_first: dict                  # the packet index's criteria
    files: Dict[str, str] = field(default_factory=dict)   # name -> sha256, as read


def collect(t5, paths=None, pins=None) -> T5Data:
    """Everything T5c scores, read and checked by the T5 tool's own functions."""
    paths = paths or t5.Paths()
    pins = pins or t5.PINS
    try:
        st = t5.load_state(paths, pins)
    except t5.Stop as exc:
        raise Stop(f"the T5 packet does not load: {exc}")
    if "A1" not in st.amendments:
        raise Stop("amendment A1 is not recorded in t5_seals.jsonl")
    for stage in STAGES:
        if (stage, WHO) not in st.seals:
            if stage == "R":
                raise Stop("the retest (stage R) is not sealed yet. T5c shows the Phase 2 "
                           "results, so it runs only after the retest is sealed (section 11.3)")
            raise Stop(f"stage {stage} is not sealed")
    try:
        inp = t5.read_inputs(paths, pins)
        if inp.fails:
            raise Stop("the T5 inputs do not match their pins: " + "; ".join(inp.fails[:3]))
        phase1 = t5.phase1_answers(paths, st, WHO)          # checks both Phase 1 seals
        marks2 = t5.phase2_marks(paths, st, WHO)            # checks the Phase 2 seal
        rec = st.seals[("R", WHO)]
        res = t5.parse_retest(t5.sealed_text(paths, st, "R", WHO), WHO, rec["sheet_sha256"],
                              t5.retest_numbers(st, WHO))
    except t5.Stop as exc:
        raise Stop(str(exc))
    if res.problems:
        raise Stop("the sealed retest marks do not parse: " + "; ".join(res.problems[:3]))
    if len(phase1) != len(st.rows) or len(marks2) != len(st.rows):
        raise Stop("the sealed sheets do not cover every item")
    if not paths.retest.exists():
        raise Stop(f"{paths.retest.name} is missing; run stepT5_human_worksheet.py --status, "
                   f"which writes it again as it was released")
    if t5.file_sha(paths.retest) != st.releases[("R", WHO)]["files"][t5.RETEST_MAP]:
        raise Stop(f"{paths.retest.name} is not the file that was released")
    m = json.loads(paths.retest.read_text(encoding="utf-8"))
    items = m["items"]
    s1 = {r["qid"] for r in st.rows if r["s1"]}
    n_of = {r["qid"]: r["n"] for r in st.rows}
    if [x["r"] for x in items] != t5.retest_numbers(st, WHO):
        raise Stop("t5_retest.json's items are not the released retest numbers")
    for x in items:
        if x["qid"] not in s1:
            raise Stop(f"{x['r']}: a retest item that is not in S1")
        if x["stratum"] != ("N" if marks2[n_of[x["qid"]]]["valid"] == "n" else "Y"):
            raise Stop(f"{x['r']}: its stratum is not its Phase 2 mark")
    if m["phase2"]["marks_sha256"] != st.seals[("2", WHO)]["sha256"]:
        raise Stop("t5_retest.json was drawn from other Phase 2 marks than the sealed ones")
    files: "OrderedDict[str, str]" = OrderedDict()
    for stage in STAGES:
        files[st.seals[(stage, WHO)]["file"]] = st.seals[(stage, WHO)]["sha256"]
    files[t5.RETEST_MAP] = t5.file_sha(paths.retest)
    files["t5_sample.json"] = t5.file_sha(paths.sample)
    files["t5_packet_index.json"] = t5.file_sha(paths.index)
    return T5Data(
        rows=list(st.rows),
        marks2={n: {k: v[k] for k in ("match", "valid", "reason")} for n, v in marks2.items()},
        retest=items,
        retest_marks={r: {k: v[k] for k in ("valid", "reason")} for r, v in res.values.items()},
        strata_info=m["strata"],
        batch_strata=Counter((it["domain"], t5.kind_of(it)) for it in inp.items),
        keeps=list(inp.keeps), fixes=list(inp.fixes),
        seals={stage: st.seals[(stage, WHO)] for stage in STAGES},
        amendment=st.amendments["A1"], criteria_first=st.index.get("criteria", {}),
        files=files)


def record_values(d: T5Data) -> Dict[str, str]:
    """What the laptop holds, under the names of RECORDS."""
    return {
        "t5_sample.json": d.files["t5_sample.json"],
        "t5_packet_index.json": d.files["t5_packet_index.json"],
        "S1 qids": tp.qids_digest(r["qid"] for r in d.rows if r["s1"]),
        "amendment A1": d.amendment["sha256"],
        "seal 1A": d.seals["1A"]["sha256"],
        "seal 1B": d.seals["1B"]["sha256"],
        "seal 2": d.seals["2"]["sha256"],
        "Phase 2 sheet": d.seals["2"]["sheet_sha256"],
    }


def check_records(d: T5Data, records: Optional[Dict[str, str]]) -> List[str]:
    if records is None:
        return []
    got = record_values(d)
    return [f"{k}: sha256 {str(got.get(k))[:16]}..., the project's record {v[:16]}..."
            for k, v in records.items() if got.get(k) != v]


# ===========================================================================
# Scoring
# ===========================================================================

@dataclass
class Scores:
    acc_k: int
    acc_n: int
    acc_ci: Tuple[float, float]
    acc_weighted: float
    acc_weighted_ci: Tuple[float, float]
    by_domain: "OrderedDict[str, Tuple[int, int]]"
    by_kind: "OrderedDict[str, Tuple[int, int]]"
    reasons: Counter
    weights: Dict[str, float]
    table_w: np.ndarray
    kappa_w: float
    kappa_w_ci: Tuple[float, float, int]
    table_u: np.ndarray
    kappa_u: float
    kappa_u_ci_analytic: Tuple[float, float]
    kappa_u_ci_boot: Tuple[float, float, int]
    gate_items: int
    gate_needs: int
    repeat_n: Tuple[int, int]
    repeat_y: Tuple[int, int]
    reason_same: Tuple[int, int]
    status: Dict[str, str]                # qid -> valid / invalid
    invalid: List[dict]

    @property
    def gate_applies(self) -> bool:
        return self.gate_items >= self.gate_needs

    @property
    def kappa_u_lower(self) -> float:
        lows = [x for x in (self.kappa_u_ci_analytic[0], self.kappa_u_ci_boot[0]) if np.isfinite(x)]
        return min(lows) if lows else float("nan")


def score(d: T5Data) -> Scores:
    s1 = [r for r in d.rows if r["s1"]]
    valid = {r["n"]: d.marks2[r["n"]]["valid"] for r in d.rows}
    k = sum(1 for r in s1 if valid[r["n"]] == "y")
    groups: Dict[Tuple[str, str], List[bool]] = {}
    for r in s1:
        groups.setdefault((r["domain"], r["kind"]), []).append(valid[r["n"]] == "y")
    if set(groups) != set(d.batch_strata):
        raise Stop("S1 does not cover every stratum of the batch")
    total = sum(d.batch_strata.values())
    shares = {key: d.batch_strata[key] / total for key in groups}
    acc_w = float(sum(shares[key] * np.mean(v) for key, v in groups.items()))
    lo_w, hi_w, _ = percentile(stratified_accuracy_bootstrap(groups, shares))
    by_domain: "OrderedDict[str, Tuple[int, int]]" = OrderedDict()
    for dom in techqa.DOMAINS:
        rs = [r for r in s1 if r["domain"] == dom]
        if rs:
            by_domain[dom] = (sum(1 for r in rs if valid[r["n"]] == "y"), len(rs))
    by_kind: "OrderedDict[str, Tuple[int, int]]" = OrderedDict()
    for kind in techqa.KINDS:
        rs = [r for r in s1 if r["kind"] == kind]
        if rs:
            by_kind[kind] = (sum(1 for r in rs if valid[r["n"]] == "y"), len(rs))
    reasons = Counter(d.marks2[r["n"]]["reason"] for r in s1 if valid[r["n"]] == "n")

    # the retest
    n_of = {r["qid"]: r["n"] for r in d.rows}
    weights = {h: info["population"] / info["drawn"]
               for h, info in d.strata_info.items() if info["drawn"]}
    tw, tu = np.zeros((2, 2)), np.zeros((2, 2))
    strata: Dict[str, Tuple[str, List[str]]] = {}
    pairs: List[Tuple[str, str]] = []
    rep_n, rep_y, same = [0, 0], [0, 0], [0, 0]
    gate = 0
    for x in d.retest:
        m2 = d.marks2[n_of[x["qid"]]]
        mr = d.retest_marks[x["r"]]
        first, second = m2["valid"], mr["valid"]
        i, j = (0 if first == "y" else 1), (0 if second == "y" else 1)
        tw[i, j] += weights[x["stratum"]]
        tu[i, j] += 1
        pairs.append((first, second))
        strata.setdefault(x["stratum"], (first, []))[1].append(second)
        rep = rep_n if first == "n" else rep_y
        rep[1] += 1
        rep[0] += second == first
        if first == "n" and second == "n":
            same[1] += 1
            same[0] += m2["reason"] == mr["reason"]
        gate += first == "n" or second == "n"
    se = kappa_se_fce(tu)
    ku = kappa_of(tu)
    ku_an = (ku - Z95 * se, ku + Z95 * se) if np.isfinite(se) and np.isfinite(ku) \
        else (float("nan"), float("nan"))

    # every item's status (D24): invalid when Phase 2 or the retest marked it n
    retest_by_qid = {x["qid"]: x for x in d.retest}
    status: Dict[str, str] = {}
    invalid: List[dict] = []
    for r in d.rows:
        m2 = d.marks2[r["n"]]
        x = retest_by_qid.get(r["qid"])
        mr = d.retest_marks[x["r"]] if x else None
        bad = m2["valid"] == "n" or (mr is not None and mr["valid"] == "n")
        status[r["qid"]] = "invalid" if bad else "valid"
        if bad:
            invalid.append(OrderedDict([
                ("qid", r["qid"]), ("n", r["n"]), ("s1", r["s1"]), ("kind", r["kind"]),
                ("phase2", m2["valid"] + (f"/{m2['reason']}" if m2["reason"] else "")),
                ("retest", f"{x['r']} {mr['valid']}" + (f"/{mr['reason']}" if mr["reason"] else "")
                 if x else "-")]))
    return Scores(
        acc_k=k, acc_n=len(s1), acc_ci=wilson(k, len(s1)), acc_weighted=acc_w,
        acc_weighted_ci=(lo_w, hi_w), by_domain=by_domain, by_kind=by_kind, reasons=reasons,
        weights=weights, table_w=tw, kappa_w=kappa_of(tw),
        kappa_w_ci=percentile(weighted_kappa_bootstrap(strata, weights)),
        table_u=tu, kappa_u=ku, kappa_u_ci_analytic=ku_an,
        kappa_u_ci_boot=percentile(unweighted_kappa_bootstrap(pairs)),
        gate_items=gate,
        gate_needs=int(d.amendment["body"].get("reliability_needs_invalid_items", 10)),
        repeat_n=(rep_n[0], rep_n[1]), repeat_y=(rep_y[0], rep_y[1]),
        reason_same=(same[0], same[1]), status=status, invalid=invalid)


def phase1_sets(d: T5Data) -> List[Tuple[str, List[dict]]]:
    """Section 11.4's Phase 1 rows: all items, per part, S1, and without the
    exposed items, the T4c items (V0) and V1's five items."""
    t4c = set(d.keeps) | set(d.fixes)
    exposed = {r["qid"] for r in d.rows if r.get("exposed_by")}
    rows = d.rows
    return [
        ("all items", rows),
        ("  part A (grounded)", [r for r in rows if r["part"] == "1A"]),
        ("  part B (computed, executed)", [r for r in rows if r["part"] == "1B"]),
        ("S1", [r for r in rows if r["s1"]]),
        ("all, without the exposed items (H6 d)", [r for r in rows if r["qid"] not in exposed]),
        ("all, without the 17 T4c items (V0)", [r for r in rows if r["qid"] not in t4c]),
        ("all, without V1's five items", [r for r in rows if r["qid"] not in V1_QIDS]),
        ("all, without all of these", [r for r in rows if r["qid"] not in exposed
                                       and r["qid"] not in t4c and r["qid"] not in V1_QIDS]),
    ]


def items_bytes(d: T5Data, sc: Scores, t5_digest: str) -> bytes:
    """t5c_items.jsonl: a header, then one line per T5 item in sheet order.
    Codes only (no answer, no note) and no time stamp, so a re-run is identical."""
    retest_by_qid = {x["qid"]: x for x in d.retest}
    t4c = set(d.keeps) | set(d.fixes)
    head = OrderedDict([
        ("kind", "header"), ("format", ITEMS_FORMAT), ("who", WHO),
        ("status_rule", "invalid when Phase 2 or the retest marked the item valid = n (D24); "
                        "else valid"),
        ("t5_tool_code_digest", t5_digest), ("amendment_A1_sha256", d.amendment["sha256"]),
        ("inputs", d.files),
        ("counts", OrderedDict([
            ("items", len(d.rows)), ("s1", sum(1 for r in d.rows if r["s1"])),
            ("s1_valid", sum(1 for r in d.rows if r["s1"] and sc.status[r["qid"]] == "valid")),
            ("invalid", sum(1 for s in sc.status.values() if s == "invalid"))]))])
    lines = [json.dumps(head, ensure_ascii=False)]
    for r in d.rows:
        m2 = d.marks2[r["n"]]
        x = retest_by_qid.get(r["qid"])
        mr = d.retest_marks[x["r"]] if x else None
        lines.append(json.dumps(OrderedDict([
            ("qid", r["qid"]), ("n", r["n"]), ("part", r["part"]), ("s1", r["s1"]),
            ("domain", r["domain"]), ("kind", r["kind"]), ("t4c", r["qid"] in t4c),
            ("exposed", bool(r.get("exposed_by"))),
            ("phase2", OrderedDict([("match", m2["match"]), ("valid", m2["valid"]),
                                    ("reason", m2["reason"])])),
            ("retest", None if x is None else OrderedDict([
                ("r", x["r"]), ("stratum", x["stratum"]), ("valid", mr["valid"]),
                ("reason", mr["reason"])])),
            ("status", sc.status[r["qid"]])]), ensure_ascii=False))
    return ("\n".join(lines) + "\n").encode("utf-8")


# ===========================================================================
# The report
# ===========================================================================

def report(d: T5Data, sc: Scores, opened: str, records_checked: bool,
           items_sha: str, items_path: Path) -> Tuple[str, str]:
    a1 = d.amendment["body"]
    say("  THE SEALED SHEETS (each read through its seal record; T5 tool, code digest "
        f"{T5_CODE_DIGEST[:16]}...)")
    for stage in STAGES:
        rec = d.seals[stage]
        say(f"    {stage:2}  {rec['file']:26} sha256 {rec['sha256']}")
        say(f"        sealed {rec['sealed_at']}, {rec['items']} lines")
    say(f"    amendment A1 sha256 {d.amendment['sha256'][:16]}..., recorded {d.amendment['made_at']}")
    say(f"    t5_retest.json sha256 {d.files['t5_retest.json'][:16]}..., as released")
    if records_checked:
        say("    the project's records: sample, index, S1, A1, seals 1A, 1B and 2 and the")
        say("    Phase 2 sheet all match. The R seal is not in the seal log yet: Claude checks")
        say("    the value above against it.")
    else:
        say("    the project's records were not checked (a test run)")
    say("")
    say("  CRITERIA")
    cf = d.criteria_first
    say(f"    as first registered (the packet index): accuracy >= {cf.get('accuracy_required')}"
        f" (target {cf.get('accuracy_target')}), the labmate's; kappa >= "
        f"{cf.get('kappa_required')} (target {cf.get('kappa_target')}), labmate vs Ankur")
    say(f"    after A1, applied: accuracy >= {a1['accuracy_required']} (target "
        f"{a1['accuracy_target']}), Ankur's, an author check; intra-rater kappa >= "
        f"{a1['reliability_required']} (target {a1['reliability_target']}),")
    say(f"    design-weighted; the gate needs {sc.gate_needs} retest items marked n; the "
        f"point estimate decides")
    say("")
    say("  ACCURACY - author check, not independent, not blind")
    acc = sc.acc_k / sc.acc_n
    acc_text = criterion_text(acc, sc.acc_ci[0], a1["accuracy_required"], a1["accuracy_target"])
    say(f"    S1, Phase 2: {sc.acc_k} of {sc.acc_n} valid = {fmt(acc)}, Wilson 95% "
        f"{fmt_ci(*sc.acc_ci)}")
    say(f"    -> {acc_text}")
    say(f"    stratum-weighted (t4_batch1's stratum sizes): {fmt(sc.acc_weighted)}; a stratified")
    say(f"    bootstrap gives {fmt_ci(*sc.acc_weighted_ci)} (this interval was not registered)")
    say("    by domain:")
    for dom, (k, n) in sc.by_domain.items():
        say(f"      {dom:12} {k:3d} / {n:3d} = {fmt(k / n)}   Wilson {fmt_ci(*wilson(k, n))}")
    say("    by kind:")
    for kind, (k, n) in sc.by_kind.items():
        say(f"      {kind:12} {k:3d} / {n:3d} = {fmt(k / n)}   Wilson {fmt_ci(*wilson(k, n))}")
    say("    reason codes of the S1 items marked n: "
        + ", ".join(f"{c} {sc.reasons.get(c, 0)}" for c in REASON_ORDER))
    say("")
    say("  RELIABILITY - intra-rater: Phase 2 against the retest, 14 or more days later")
    for h in ("N", "Y"):
        if h in d.strata_info:
            info = d.strata_info[h]
            w = sc.weights.get(h, float("nan"))
            say(f"    stratum {h}: {info['drawn']} of {info['population']} drawn, weight "
                f"N_h / k_h = {fmt(w, 3)}")
    say(f"    retest items marked n in either pass: {sc.gate_items} (the gate needs {sc.gate_needs})")
    say("    2x2 tables, rows Phase 2, columns the retest:")
    say("                     y->y      y->n      n->y      n->n")
    say("      weighted   " + "".join(f"{v:10.2f}" for v in sc.table_w.ravel()))
    say("      unweighted " + "".join(f"{int(v):10d}" for v in sc.table_u.ravel()))
    if sc.gate_applies:
        k_text = criterion_text(sc.kappa_w, sc.kappa_w_ci[0], a1["reliability_required"],
                                a1["reliability_target"])
    else:
        k_text = "too few invalid items to measure agreement on them (the gate does not apply)"
    say(f"    PRIMARY   design-weighted kappa {fmt(sc.kappa_w)}, bootstrap 95% "
        f"{fmt_ci(sc.kappa_w_ci[0], sc.kappa_w_ci[1])}")
    say(f"    -> {k_text}")
    if sc.kappa_w_ci[2]:
        say(f"              ({sc.kappa_w_ci[2]} of {DRAWS} replicates undefined, left out)")
    say(f"    secondary unweighted kappa {fmt(sc.kappa_u)}, analytic "
        f"{fmt_ci(*sc.kappa_u_ci_analytic)}, bootstrap "
        f"{fmt_ci(sc.kappa_u_ci_boot[0], sc.kappa_u_ci_boot[1])};")
    say(f"              the quoted (wider) lower bound {fmt(sc.kappa_u_lower)}")
    if sc.kappa_u_ci_boot[2]:
        say(f"              ({sc.kappa_u_ci_boot[2]} of {DRAWS} replicates undefined, left out)")
    for name, t in (("weighted", sc.table_w), ("unweighted", sc.table_u)):
        st = agreement_stats(t)
        say(f"    {name:10}: " + ", ".join(f"{k} {fmt(v)}" for k, v in st.items()))
    say(f"    the retest repeats Phase 2's n on {sc.repeat_n[0]} of {sc.repeat_n[1]} items and "
        f"its y on {sc.repeat_y[0]} of {sc.repeat_y[1]}")
    say(f"    items marked n in both passes: {sc.reason_same[1]}; the same reason code on "
        f"{sc.reason_same[0]}")
    say("    This is intra-rater consistency after 14 or more days, not agreement between")
    say("    people (section 11.3).")
    say("")
    say("  PHASE 1 - descriptive; not strictly blind (section 4)")
    say(f"    {'':40}{'items':>6}" + "".join(f"{c:>6}" for c in MATCH_ORDER) + "  a-rate")
    for name, rs in phase1_sets(d):
        cnt = Counter(d.marks2[r["n"]]["match"] for r in rs)
        n = len(rs)
        say(f"    {name:40}{n:6d}" + "".join(f"{cnt.get(c, 0):6d}" for c in MATCH_ORDER)
            + f"  {fmt(cnt.get('a', 0) / n if n else float('nan'))}")
    say("    (c: the Phase 1 answer matches the gold; w: different, and wrong; a: different,")
    say("    but right; d: answered ?.) V2's one part-A item cannot be left out by qid.")
    say("")
    say("  THE T4c ITEMS AND S2, apart")
    retest_by_qid = {x["qid"]: x for x in d.retest}
    for label, qs in (("kept by T4c", d.keeps), ("fixed by T4c", d.fixes)):
        rs = [r for r in d.rows if r["qid"] in qs]
        v = Counter(d.marks2[r["n"]]["valid"] for r in rs)
        rt = [d.retest_marks[retest_by_qid[r["qid"]]["r"]]["valid"] for r in rs
              if r["qid"] in retest_by_qid]
        say(f"    {label:13}: {len(rs):2d} items ({sum(1 for r in rs if r['s1'])} in S1); Phase 2 "
            f"valid y {v.get('y', 0)}, n {v.get('n', 0)}; retested {len(rt)}, marked n there "
            f"{sum(1 for x in rt if x == 'n')}")
    s2 = [r for r in d.rows if not r["s1"]]
    v = Counter(d.marks2[r["n"]]["valid"] for r in s2)
    say(f"    S2 ({len(s2)} added items, not in the accuracy): Phase 2 valid y {v.get('y', 0)}, "
        f"n {v.get('n', 0)}")
    kept = sum(1 for r in d.rows if r["s1"] and sc.status[r["qid"]] == "valid")
    say(f"    under D24, S1 items that no pass marked n, so kept unchanged: {kept} of {sc.acc_n} "
        f"= {fmt(kept / sc.acc_n)}")
    say("")
    say("  CONTEXT (reported beside these figures; not new)")
    for ln in T4B_CONTEXT:
        say("    " + ln)
    say("")
    say("  DEVIATIONS (section 12)")
    say("    V0 and V1 concern Phase 1 only; the Phase 1 rows above leave their items out.")
    say("    V2: one part-A item, not identified. V3: the sheets were re-entered after a")
    say("    reset; by Ankur's account the content is the first run's.")
    say(f"    Asked whether he opened any of the V0-V2 tool outputs, Ankur answered: {opened}.")
    say("")
    say(f"  INVALID ITEMS, for T5d (D24): {len(sc.invalid)}, of which "
        f"{sum(1 for x in sc.invalid if x['s1'])} in S1")
    say(f"    {'qid':13}{'no.':5}{'kind':10}{'Phase 2':9}retest")
    for x in sc.invalid:
        say(f"    {x['qid']:13}{x['n']:5}{x['kind']:10}{x['phase2']:9}{x['retest']}")
    say("")
    say(f"  FILE  {items_path.name}  sha256 {items_sha}")
    say("        (one line per item: codes and status only; T6c's frame, D31)")
    return acc_text, k_text


def run_score(opened: str, paths=None, pins=None, t5=None,
              digest: Optional[str] = T5_CODE_DIGEST,
              records: Optional[Dict[str, str]] = RECORDS,
              out_dir: Optional[Path] = None, checks_dir: Optional[Path] = None) -> int:
    """--score. The tests pass a temporary tree, its pins and no records;
    everything else is the real code path."""
    del _lines[:]
    out_dir = Path(out_dir or config.OUT_DIR)
    checks_dir = Path(checks_dir or techqa.TECHQA_DIR / "checks")
    say("=" * 78)
    say("  TRIAGE - TechQA - step T5c: scoring the sealed T5 sheets (Ankur alone, A1)")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    code = 1
    try:
        if opened not in OPENED:
            raise Stop(f"--opened must be one of {', '.join(OPENED)}")
        t5 = t5 or load_t5(digest=digest)
        d = collect(t5, paths, pins)
        bad = check_records(d, records)
        if bad:
            raise Stop("the laptop's files differ from the project's records: " + "; ".join(bad))
        sc = score(d)
        data = items_bytes(d, sc, code_digest(Path(t5.__file__).read_bytes()))
        path = checks_dir / ITEMS_NAME
        if path.exists() and path.read_bytes() != data:
            raise Stop(f"{path} exists with other content, although the sealed sheets cannot "
                       f"change. Nothing was written; send this report to Claude")
        checks_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        sha = sha256_bytes(data)
        (checks_dir / MANIFEST_NAME).write_bytes(
            f"{sha}  data/techqa/checks/{ITEMS_NAME}\n".encode("utf-8"))
        acc_text, k_text = report(d, sc, opened, records is not None, sha, path)
        say("=" * 78)
        say(f"  RESULT  accuracy: {acc_text}")
        say(f"          reliability: {k_text}")
        if acc_text.startswith("FAILS"):
            say("          Accuracy below 0.90: T7 waits until the item process is revised and")
            say("          checked again; T6 is not blocked (sections 8 and 11.5).")
        if sc.gate_applies and k_text.startswith("FAILS"):
            say("          kappa below 0.61: a limitation of the paper; the marking guide is")
            say("          revised before T7 repeats T5; T6 is not blocked (section 11.5).")
        say("  NEXT    send this report to Claude. Then T6c (stepT6c_matcher_lock.py --sheet),")
        say("          and T5d for the invalid items.")
        say("  (A6: no question, gold, answer or note is printed in this report.)")
        say("=" * 78)
        code = 0
    except Stop as exc:
        say("")
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / REPORT_NAME).write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if not QUIET[0]:
        print(f"\nSaved to {out_dir / REPORT_NAME}")
    return code


# ===========================================================================
# Tests
# ===========================================================================

class TestStatistics(unittest.TestCase):

    def test_wilson(self):
        lo, hi = wilson(81, 263)                     # Agresti & Coull (1998), 81 of 263
        self.assertAlmostEqual(lo, 0.2553, places=4)
        self.assertAlmostEqual(hi, 0.3662, places=4)
        lo, hi = wilson(10, 10)
        self.assertAlmostEqual(hi, 1.0)
        self.assertAlmostEqual(lo, 0.7225, places=4)

    def test_kappa_and_its_se(self):
        t = np.array([[20, 5], [10, 15]])
        self.assertAlmostEqual(kappa_of(t), 0.4, places=9)
        # by hand: (a + b - c) / (n (1 - pe)^4) = (0.02743 + 0.02547 - 0.0025) / 3.125
        self.assertAlmostEqual(kappa_se_fce(t), np.sqrt(0.0504 / 3.125), places=9)
        self.assertTrue(np.isnan(kappa_of(np.array([[10, 0], [0, 0]]))))
        self.assertAlmostEqual(kappa_of(t), float(kappa_from_cells(20, 5, 10, 15)[0]), places=12)

    def test_agreement_stats(self):
        st = agreement_stats(np.array([[40, 2], [3, 5]]))
        self.assertAlmostEqual(st["p_o"], 0.9)
        self.assertAlmostEqual(st["PABAK"], 0.8)
        self.assertAlmostEqual(st["p_pos"], 80 / 85)
        self.assertAlmostEqual(st["p_neg"], 10 / 15)
        self.assertAlmostEqual(st["prevalence index"], 35 / 50)
        self.assertAlmostEqual(st["bias index"], 1 / 50)

    def test_bootstraps_are_seeded_and_sane(self):
        pairs = [("y", "y")] * 40 + [("n", "n")] * 8 + [("y", "n")] * 2
        a = unweighted_kappa_bootstrap(pairs, draws=500)
        b = unweighted_kappa_bootstrap(pairs, draws=500)
        self.assertTrue(np.array_equal(a, b, equal_nan=True))
        lo, hi, _ = percentile(a)
        k = kappa_of(np.array([[40, 2], [0, 8]]))
        self.assertLess(lo, k)
        self.assertGreater(hi, k)
        reps = weighted_kappa_bootstrap({"N": ("n", ["n", "n", "y"]),
                                         "Y": ("y", ["y", "y", "n", "y"])},
                                        {"N": 1.0, "Y": 1.0}, draws=200, seed=3)
        self.assertEqual(reps.shape, (200,))
        self.assertTrue(np.all(reps[np.isfinite(reps)] <= 1.0))

    def test_criterion_wording(self):
        self.assertEqual(criterion_text(0.85, 0.80, 0.90, 0.95), "FAILS (below 0.90)")
        self.assertEqual(criterion_text(0.92, 0.88, 0.90, 0.95),
                         "PASSES (target 0.95 not met); the interval does not clear 0.90")
        self.assertEqual(criterion_text(0.96, 0.93, 0.90, 0.95), "PASSES (target 0.95 met)")
        self.assertEqual(criterion_text(float("nan"), 0.0, 0.61, 0.80), "not defined")


def _synthetic(n_items: int = 40, invalid2: Sequence[int] = (),
               retest: Sequence[Tuple[int, str]] = ()) -> T5Data:
    """A T5Data by hand: items 0..n-1 (even physics, odd biology), all
    grounded and in S1; `invalid2` marked n in Phase 2; `retest` lists
    (item, retest mark) pairs, numbered R001.. in that order."""
    rows = []
    for i in range(n_items):
        rows.append({"qid": f"q{i:03d}", "n": f"{i + 1:03d}", "domain": ("physics", "biology")[i % 2],
                     "kind": "grounded", "part": "1A", "s1": True, "exposed_by": []})
    marks2 = {r["n"]: {"match": "w" if i in invalid2 else "c",
                       "valid": "n" if i in invalid2 else "y",
                       "reason": "W" if i in invalid2 else ""} for i, r in enumerate(rows)}
    items, rmarks = [], {}
    for j, (i, mark) in enumerate(retest, 1):
        r = f"R{j:03d}"
        items.append({"r": r, "qid": rows[i]["qid"], "n": rows[i]["n"],
                      "stratum": "N" if i in invalid2 else "Y"})
        rmarks[r] = {"valid": mark, "reason": "U" if mark == "n" else ""}
    info = {"N": {"population": len(invalid2),
                  "drawn": sum(1 for x in items if x["stratum"] == "N")},
            "Y": {"population": n_items - len(invalid2),
                  "drawn": sum(1 for x in items if x["stratum"] == "Y")}}
    return T5Data(rows=rows, marks2=marks2, retest=items, retest_marks=rmarks, strata_info=info,
                  batch_strata=Counter({("physics", "grounded"): 30, ("biology", "grounded"): 90}),
                  keeps=[], fixes=[], seals={}, criteria_first={},
                  amendment={"sha256": "0" * 64, "body": {"reliability_needs_invalid_items": 10}})


class TestScoring(unittest.TestCase):

    def test_accuracy_and_stratum_weights(self):
        # four physics items (even) and two biology items (odd) marked n
        sc = score(_synthetic(40, invalid2=(0, 2, 4, 6, 1, 3), retest=[(0, "n")]))
        self.assertEqual((sc.acc_k, sc.acc_n), (34, 40))
        # by hand: physics 16 / 20, biology 18 / 20; the batch's shares 30 / 120 and 90 / 120
        self.assertAlmostEqual(sc.acc_weighted, 0.25 * 0.8 + 0.75 * 0.9)
        self.assertEqual(sc.by_domain["physics"], (16, 20))
        self.assertEqual(sc.reasons, Counter({"W": 6}))

    def test_weighted_table_and_kappa_by_hand(self):
        # Phase 2: items 0, 1, 2 of 11 marked n. The retest takes 2 of N and 4 of Y
        # (weights 3 / 2 and 8 / 4); item 0 repeats n, item 3 (in Y) flips to n
        retest = [(0, "n"), (1, "y"), (3, "n"), (4, "y"), (5, "y"), (6, "y")]
        sc = score(_synthetic(11, invalid2=(0, 1, 2), retest=retest))
        self.assertEqual(sc.weights, {"N": 1.5, "Y": 2.0})
        self.assertTrue(np.allclose(sc.table_w, [[6.0, 2.0], [1.5, 1.5]]))
        self.assertTrue(np.allclose(sc.table_u, [[3, 1], [1, 1]]))
        po, pe = 7.5 / 11, 70.5 / 121                      # weighted, by hand
        self.assertAlmostEqual(sc.kappa_w, (po - pe) / (1 - pe), places=12)
        self.assertAlmostEqual(sc.kappa_u, 0.25, places=12)
        self.assertEqual((sc.repeat_n, sc.repeat_y, sc.reason_same), ((1, 2), (3, 4), (0, 1)))
        self.assertEqual(sc.gate_items, 3)
        self.assertFalse(sc.gate_applies)
        self.assertEqual(sorted(q for q, s in sc.status.items() if s == "invalid"),
                         ["q000", "q001", "q002", "q003"])           # D24: either pass

    def test_gate_counts_each_item_once(self):
        retest = [(i, "n") for i in range(8)] + [(10, "n"), (11, "n"), (12, "y")]
        sc = score(_synthetic(40, invalid2=tuple(range(8)), retest=retest))
        self.assertEqual(sc.gate_items, 10)               # 8 items marked n twice count once
        self.assertTrue(sc.gate_applies)

    def test_phase1_sets_and_items_file(self):
        d = _synthetic(12, invalid2=(1,), retest=[(1, "n"), (2, "y")])
        d.rows[3]["exposed_by"] = ["005"]
        d.keeps = ["q004"]
        d.rows[11]["s1"] = False                          # an added item (S2)
        sets = dict(phase1_sets(d))
        self.assertEqual(len(sets["all items"]), 12)
        self.assertEqual(len(sets["S1"]), 11)
        self.assertEqual(len(sets["all, without all of these"]), 10)
        d.batch_strata = Counter((r["domain"], r["kind"]) for r in d.rows)
        sc = score(d)
        d.files = {"x": "0" * 64}
        data = items_bytes(d, sc, "f" * 64)
        lines = [json.loads(x) for x in data.decode("utf-8").splitlines()]
        self.assertEqual(lines[0]["counts"], {"items": 12, "s1": 11, "s1_valid": 10, "invalid": 1})
        self.assertEqual([x["qid"] for x in lines[1:]], [r["qid"] for r in d.rows])
        self.assertEqual(lines[2]["retest"], {"r": "R001", "stratum": "N", "valid": "n",
                                              "reason": "U"})
        self.assertEqual(items_bytes(d, sc, "f" * 64), data)


class TestFlow(unittest.TestCase):
    """The T5 tool's own miniature batch, taken through every stage with known
    marks, then scored by --score."""

    def setUp(self):
        QUIET[0] = True
        self.addCleanup(QUIET.__setitem__, 0, False)
        self.t5 = t5 = load_t5()
        from unittest import mock
        for pt in (mock.patch.object(t5, "RETEST_N", 6), mock.patch.object(t5, "RETEST_MAX_N", 2)):
            pt.start()
            self.addCleanup(pt.stop)
        self.tree = t5._Tree(self)
        t5._set_clock(self, t5.T0)
        self.s1 = sorted(r["qid"] for r in t5.draw_sample(*t5.TestFlow._inp(self.tree)) if r["s1"])

    def _through(self, invalid2: Sequence[str],
                 pick: Optional[Callable[[List[dict]], Sequence[str]]] = None,
                 seal_retest: bool = True) -> None:
        """Packet, A1, parts A and B, Phase 2 with `invalid2` marked n, then the
        retest 14 days later, with the qids that `pick` chooses marked n."""
        t5, tree, p = self.t5, self.tree, self.tree.paths
        self.assertEqual(tree.packet(), 0)
        self.assertEqual(tree.run(t5.run_amend, "A1"), 0)
        for stage in t5.PARTS:
            tree.fill(stage, "ankur")
            self.assertEqual(tree.run(t5.run_seal, stage, "ankur"), 0)
        n_of = {r["qid"]: r["n"] for r in t5.load_state(p, tree.pins).rows}
        marks = {n_of[q]: "match: w | valid: n | reason: W | note:" for q in invalid2}
        marks[n_of[self.s1[-1]]] = "match: c | valid: y | reason:  | note:"
        tree.fill("2", "ankur", marks)
        self.assertEqual(tree.run(t5.run_seal, "2", "ankur"), 0)
        if not seal_retest:
            return
        t5._set_clock(self, t5.T0 + timedelta(days=14))
        self.assertEqual(tree.run(t5.run_release), 0)
        m = json.loads(p.retest.read_text(encoding="utf-8"))
        r_of = {x["qid"]: x["r"] for x in m["items"]}
        chosen = pick(m["items"]) if pick else []
        tree.fill("R", "ankur", {r_of[q]: "valid: n | reason: U | note:" for q in chosen})
        self.assertEqual(tree.run(t5.run_seal, "R", "ankur"), 0)

    def _score(self, opened="no", records=None):
        p = self.tree.paths
        return run_score(opened, p, self.tree.pins, self.t5, records=records,
                         out_dir=p.out_dir, checks_dir=p.techqa_dir / "checks")

    def _report(self) -> str:
        return (self.tree.paths.out_dir / REPORT_NAME).read_text(encoding="utf-8")

    def test_refuses_before_the_retest_is_sealed(self):
        self._through(self.s1[:3], seal_retest=False)
        self.assertEqual(self._score(), 1)
        rep = self._report()
        self.assertIn("the retest (stage R) is not sealed yet", rep)
        self.assertNotIn("ACCURACY", rep)
        self.assertFalse((self.tree.paths.techqa_dir / "checks" / ITEMS_NAME).exists())

    def test_scores_writes_the_items_file_and_keeps_a6(self):
        invalid = self.s1[:3]

        def pick(items):                   # one N item repeats n, one Y item flips to n
            return ([x["qid"] for x in items if x["stratum"] == "N"][:1]
                    + [x["qid"] for x in items if x["stratum"] == "Y"][:1])
        self._through(invalid, pick)
        self.assertEqual(self._score(), 0)
        p = self.tree.paths
        rep = self._report()
        n_s1 = len(self.s1)
        self.assertIn(f"S1, Phase 2: {n_s1 - 3} of {n_s1} valid", rep)
        self.assertIn("too few invalid items to measure agreement on them", rep)
        self.assertIn("Ankur answered: no", rep)
        self.assertIn("RESULT  accuracy: FAILS (below 0.90)", rep)
        self.assertIn("N_h / k_h = 1.500", rep)                       # stratum N: 3 / 2
        d = collect(self.t5, p, self.tree.pins)
        sc = score(d)
        w_y = d.strata_info["Y"]["population"] / d.strata_info["Y"]["drawn"]
        self.assertTrue(np.allclose(sc.table_w, [[3 * w_y, w_y], [1.5, 1.5]]))
        self.assertTrue(np.allclose(sc.table_u, [[3, 1], [1, 1]]))
        items_path = p.techqa_dir / "checks" / ITEMS_NAME
        lines = [json.loads(x) for x in items_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(lines[0]["format"], ITEMS_FORMAT)
        self.assertEqual(len(lines) - 1, len(d.rows))
        self.assertEqual({x["qid"] for x in lines[1:] if x["status"] == "invalid"},
                         set(invalid) | set(pick(d.retest)))
        manifest = (p.techqa_dir / "checks" / MANIFEST_NAME).read_text(encoding="utf-8")
        self.assertEqual(manifest.split()[0], sha256_bytes(items_path.read_bytes()))
        # a second run writes the same bytes; a changed file stops the run
        before = items_path.read_bytes()
        self.assertEqual(self._score(), 0)
        self.assertEqual(items_path.read_bytes(), before)
        items_path.write_bytes(before.replace(b'"status": "valid"', b'"status": "invalid"', 1))
        self.assertEqual(self._score(), 1)
        self.assertIn("exists with other content", self._report())
        items_path.write_bytes(before)
        self.assertEqual(self._score(), 0)
        # A6: no question, gold or note, in the report or in the items file
        self.t5._assert_a6(self, p, (REPORT_NAME,), self.tree.items)
        text = items_path.read_text(encoding="utf-8")
        for it in self.tree.items:
            self.assertNotIn(it["question"], text)
            for g in it["gold_answers"]:
                if g.isalpha() and len(g) >= 4:
                    self.assertNotIn(g, text)

    def test_records_are_checked(self):
        self._through(self.s1[:3])
        good = OrderedDict(record_values(collect(self.t5, self.tree.paths, self.tree.pins)))
        self.assertEqual(self._score(records=good), 0)
        self.assertIn("the project's records: sample, index, S1, A1", self._report())
        bad = OrderedDict(good)
        bad["seal 2"] = "0" * 64
        self.assertEqual(self._score(records=bad), 1)
        self.assertIn("differ from the project's records: seal 2", self._report())

    def test_a_changed_sealed_sheet_stops(self):
        self._through(self.s1[:3])
        dest = self.tree.paths.returned_dir / self.t5.retest_marks_name("ankur")
        dest.write_bytes(dest.read_bytes() + b"\n")
        self.assertEqual(self._score(), 1)
        self.assertIn("a sealed sheet must stay as it was", self._report())

    def test_opened_must_be_one_of_three(self):
        self._through(self.s1[:3])
        self.assertEqual(self._score(opened="maybe"), 1)
        self.assertIn("--opened must be one of no, yes, unsure", self._report())

    def test_wrong_tool_version_stops(self):
        with self.assertRaises(Stop):
            load_t5(digest="0" * 64)


class TestOnThisMachine(unittest.TestCase):

    def test_the_t5_tool_is_version_2(self):
        self.assertTrue(T5_SCRIPT.exists(), f"{T5_SCRIPT} is missing")
        self.assertEqual(code_digest(T5_SCRIPT.read_bytes()), T5_CODE_DIGEST)

    def test_records_agree_with_the_t5_tool(self):
        t5 = load_t5()
        self.assertEqual(RECORDS["t5_sample.json"], t5.PACKET_PINS["t5_sample.json"])
        self.assertEqual(RECORDS["t5_sample.json"], tp.T5_SAMPLE_SHA256)
        self.assertEqual(RECORDS["amendment A1"], t5.amendment_sha(t5.AMENDMENTS["A1"]))


def run_tests() -> int:
    QUIET[0] = True
    stream = io.StringIO()
    suite = unittest.TestSuite()
    for case in (TestStatistics, TestScoring, TestFlow, TestOnThisMachine):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    QUIET[0] = False
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Step T5c: scoring the sealed T5 sheets.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--score", action="store_true", help="score (after the retest is sealed)")
    ap.add_argument("--opened", choices=OPENED,
                    help="did you open any V0-V2 tool output? (section 12)")
    args = ap.parse_args()
    if args.test:
        return run_tests()
    if not args.opened:
        ap.error("--score needs --opened no, --opened yes or --opened unsure")
    return run_score(args.opened)


if __name__ == "__main__":
    sys.exit(main())
