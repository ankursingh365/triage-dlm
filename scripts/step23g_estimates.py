#!/usr/bin/env python3
"""
Step 23g, part 2 - Ankur's labels and the weighted estimates (one annotator)
============================================================================

    python scripts/step23g_estimates.py --test                       laptop, no data
    modal run modal_app.py::run_cpu --script step23g_estimates.py    Modal, ~1 min

CPU only. Reads the two answer sheets Ankur sealed on 2026-10-24, 23g-1's
key, worksheets and draw record, step 23f run 2's table and two reports,
step 18f's table and 23d's two answer keys. No trajectory, no model and no
detector score.

What this step is
-----------------
claude/step23g-preregistration.md fixed the sample, the worksheets and the
statistics before any of them existed. Its section 9 (amendment G4, made
2026-10-19, before any label existed) made 23g a one-annotator round: Ankur
labelled all 240 items alone, and this script is the round's only run
after the seal.

Every number it prints rests on ONE ANNOTATOR: Ankur, who designed the study
and has read 23f's reports. No agreement is measured on this sample. The
label definitions' reliability is 23d's kappa(Ankur, labmate), 0.643 (LLaDA)
and 0.741 (Dream), measured under the same definitions (G3). The F and B
marks have no reliability measurement at all.

What it estimates (section 6.3, against Ankur's labels and marks)
  1. class shares: L / I / C / X among each arm's wrong answers in the frame
  2. every final mode's precision and recall: echo and degenerate are scored
     against X, and for locked_in the I and X labels count as false positives
  3. gate 2 again (a fire = 18f's gold_ever, M3), beside 23d-2's figures
  4. the flags against the marks: F-s vs F (S1 is a census, so a count),
     F-w vs F and Chimera vs B on the confirmatory cells, LLaDA TriviaQA as
     a sensitivity row, and all of it without the items whose qid is in
     23f's reports
  5. mark prevalence: F and B among all wrong answers, and among each flag's
     unflagged answers (descriptive)
Method: design weights N / k, ratio estimators, and a stratified percentile
bootstrap (items resampled within their stratum; 10,000 draws; seed
20260909). A stratum taken whole (k = N, here S1) has no sampling variance,
so the bootstrap holds it fixed (section 6.3, item 4: a census has no
sampling interval). Raw counts are printed beside every estimate.

What may be claimed (section 7, as amended by G4): Frozen, F-w and Chimera
are measured patterns, not validated categories. The modes are reported
with no criterion, nothing is refitted, and Phase F does not change.

THE LOCKS - nothing but this report is written unless all three pass
  LOCK 1  the seal and the inputs: both answer sheets are byte for byte the
          sealed files; 23g-1's script is the one that drew the sample; the
          key, both worksheets and the draw record are 23g-1's (sha256);
          step23f_counts.csv and 23f's two reports are the files 23g-1 read;
          step 18f's table and 23d's two keys match the step-23c freeze
  LOCK 2  the labels and the design: each sheet parses (its own id, 120
          letters, 120 marks fields, no problem); the draw, re-run from its
          rule with 23g-1's own draw_arm(), equals the key item for item
          (dataset, qid, stratum, N, k, and the weight N / k); 23f's flags
          give each item's stratum; step 18f holds every item as wrong, with
          23f's mode; the items whose qid is in 23f's reports are recomputed
  LOCK 3  known answers for the estimators: the weights, the ratio, the
          census, the bootstrap, the mode letters and gate 2's three rates

OUTPUTS - written once: a rerun must reproduce every byte and never replaces one
  outputs/tables/step23g_ankur_labels.csv   one row per item: the key, Ankur's
                                            letter, marks and note, 18f's mode
                                            and gate 2, 23f's flags (23h's S8)
  outputs/tables/step23g_estimates.json     every estimate, interval and count
The report, outputs/step23g_estimates.txt, is rewritten by every run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import platform
import re
import shutil
import sys
import tempfile
import textwrap
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
try:
    from src import config
    from src import freeze
    from src import label_failure_mode as lfm
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is this script saved in scripts/, next to src/?")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Pre-registered settings (claude/step23g-preregistration.md, sections 6.3,
#  7 and 9)
# ---------------------------------------------------------------------------
STEP = "23g-2"
PREREG = "claude/step23g-preregistration.md"
AMENDMENT = "G4 (section 9, 2026-10-19): one annotator, Ankur"
ARMS = ("llada", "dream")
ARM_NAME = {"llada": "LLaDA", "dream": "Dream"}
SHEET_OF = {"llada": "A", "dream": "B"}
ARM_OF = {code: arm for arm, code in SHEET_OF.items()}
DS_NAME = {"triviaqa": "TriviaQA", "hotpotqa": "HotpotQA"}
STRATA = ("S1", "S2", "S3", "S4", "S5")
LABELS = ("L", "I", "C", "X")
LIC = ("L", "I", "C")                            # the labels that carry a claim
MARKS = ("F", "B")
ALLOC = (25, 15, 15, 15, 50)                     # 23e section 9 (23g-1's ALLOC)
PER_ARM = 120

# The five final modes, and the letter each is scored against (section 6.3,
# item 2). LOCK 3 holds this to the certified label_failure_mode.MODE_TO_LETTER.
MODES = ("locked_in", "interleaving", "inconsistent", "echo", "degenerate")
MODE_LABEL = {"locked_in": "L", "interleaving": "I", "inconsistent": "C",
              "echo": "X", "degenerate": "X"}
GATE1 = ("echo", "degenerate")                   # gate 1's two modes, both scored against X

# The flags' confirmatory cells (23e, amendment A1): LLaDA TriviaQA became
# exploration data for F-w and Chimera, so it is a sensitivity row only.
CONFIRMATORY = {"llada": ("hotpotqa",), "dream": ("triviaqa", "hotpotqa")}
EXPLORATION = ("llada", "triviaqa")

BOOT_DRAWS = 10_000                              # stratified percentile bootstrap
BOOT_SEED = 20260909                             # config.SEED

# ---------------------------------------------------------------------------
#  The seal (claude/phase-f2-progress.md, "The seal (2026-10-24, before 23g-2
#  exists)"): sha256 of the raw bytes, as --check-return printed them.
# ---------------------------------------------------------------------------
SEALED = {
    "A": dict(path="outputs/step23g_returned/step23g_answers_A_llada_ankur.txt",
              sheet_id="23g-A-llada-ankur",
              sha256="072db41116115468d3737acf88ffa7619c32cd7da0ca3b5f8f880c6307f152c5"),
    "B": dict(path="outputs/step23g_returned/step23g_answers_B_dream_ankur.txt",
              sheet_id="23g-B-dream-ankur",
              sha256="d3e1c4c4c0ee5b976e3bafea7861724b5a1365a58b7401cbaab9bb1d0b3f9d01"),
}
SHEET_CODES = tuple(SEALED)                      # ("A", "B")

# ---------------------------------------------------------------------------
#  23g-1, as it ran on Modal on 2026-10-19 (claude/phase-f2-progress.md):
#  its script (sha256 with CRLF read as LF), the key and the two worksheets
#  (sha256 of the bytes)
# ---------------------------------------------------------------------------
SCRIPT_23G1 = "scripts/step23g_packet.py"
PINNED_23G1 = "01735e398f44f84067af7e1b135b75a451186b3f16750c7af5410eaf3f2a4e0e"
IN_KEY = "outputs/tables/step23g_key.csv"
KEY_SHA256 = "af3e40b4a940ba6128fa38e48755edc7a3f3fb8875d831046a36bf192782a5ba"
IN_DRAW = "outputs/tables/step23g_draw.json"
IN_PACKET = "outputs/step23g_packet"
SHEET_FILE = {"A": "step23g_sheet_A_llada.txt", "B": "step23g_sheet_B_dream.txt"}
SHEET_SHA256 = {"A": "d6bf71592276d84d2ae0a2b028dc1c6f90d3c24f13c7b9e20e0661f7011543c0",
                "B": "200fc7a34ac56b5a646ed151ea17420eb889805fb97af0a65fcb485e1ab5358c"}

# ---------------------------------------------------------------------------
#  The other inputs, relative to the repo root (outputs/ is the Volume)
# ---------------------------------------------------------------------------
IN_COUNTS = "outputs/tables/step23f_counts.csv"          # 23f run 2: frame, strata, flags
IN_COUNTS_REPORT = "outputs/step23f_counts.txt"          # 23f's two reports (Ankur read them)
IN_EXPLORE_REPORT = "outputs/step23f_explore.txt"
IN_MODES = "outputs/tables/step18f_final_modes.csv"      # frozen: mode, gold_ever
IN_LLADA_KEY = "outputs/tables/step10c_answer_key.csv"   # 23d's keys (rule O1), frozen
IN_DREAM_KEY = "outputs/tables/step18_dream_answer_key.csv"
FROZEN_INPUTS = (IN_MODES, IN_LLADA_KEY, IN_DREAM_KEY)
O1_KEY = {"llada": IN_LLADA_KEY, "dream": IN_DREAM_KEY}
IN_HUMAN_23D = "outputs/tables/step23d_human_consensus.csv"   # information only

OUT_LABELS = "outputs/tables/step23g_ankur_labels.csv"
OUT_JSON = "outputs/tables/step23g_estimates.json"
OUT_REPORT = "outputs/step23g_estimates.txt"

# ---------------------------------------------------------------------------
#  Figures printed beside 23g's (claude/phase-f2-progress.md)
# ---------------------------------------------------------------------------
# 23d-2, audit A, gate 2 under M3: (point, lo, hi); the shares as fractions.
# Another sample and population: the LLaDA pilot's 59 labelled items and
# Dream's 59 scored Phase C items, against the certified consensus.
GATE23D2 = {
    "llada": dict(precision_lic=(0.558, 0.202, 1.000), precision_all=(0.502, 0.168, 1.000),
                  recall=(0.833, 0.500, 1.000), share_hand=0.047, share_gate=0.078),
    "dream": dict(precision_lic=(1.000, 1.000, 1.000), precision_all=(0.931, 0.747, 0.998),
                  recall=(0.497, 0.209, 1.000), share_hand=0.074, share_gate=0.040),
}
KAPPA_23D = {"llada": 0.643, "dream": 0.741}     # 23d-3: kappa(Ankur, labmate), L / I / C / X

LABEL_FIELDS = ("sheet", "item", "arm", "dataset", "qid", "stratum", "stratum_size",
                "stratum_drawn", "weight", "in_23f_reports", "annotator", "label", "marks",
                "mark_F", "mark_B", "note", "mode", "mode_letter", "gold_ever", "frozen",
                "weak_frozen", "chimera", "confirmatory")
ANNOTATOR = "ankur"                              # G4: the only annotator; never a consensus


# ===========================================================================
#  The report, the paths, and small helpers
# ===========================================================================
_lines: List[str] = []


def say(text: str = "") -> None:
    """One report line: printed (Modal streams it to the terminal) and kept
    for the report file."""
    text = text.rstrip()
    print(text, flush=True)
    _lines.append(text)


def rule(char: str = "=") -> None:
    say(char * 78)


@dataclass
class Ctx:
    """Every path and pinned value in one place, so --test can run the step on
    a synthetic repo (23g-1 run on 23f's synthetic cells), with that repo's own
    hashes and 23g-1's scaled-down allocation."""
    root: Path
    manifest: Optional[Path] = None              # None: freeze.MANIFEST_PATH
    pinned_23g1: str = PINNED_23G1
    key_sha256: str = KEY_SHA256
    sheet_sha256: Dict[str, str] = field(default_factory=lambda: dict(SHEET_SHA256))
    sealed: Dict[str, str] = field(
        default_factory=lambda: {code: s["sha256"] for code, s in SEALED.items()})
    alloc: Tuple[int, ...] = ALLOC
    per_arm: int = PER_ARM
    draws: int = BOOT_DRAWS

    def p(self, rel: str) -> Path:
        return self.root / rel


def finish(ctx: Ctx, code: int) -> int:
    path = ctx.p(OUT_REPORT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {path}")
    return code


def stop(ctx: Ctx, which: str) -> int:
    rule()
    say(f"  {which} FAILED. Nothing but this report is written.")
    rule()
    return finish(ctx, 1)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_of(path: Path) -> Optional[str]:
    """sha256 of a file's bytes; None if it is missing."""
    path = Path(path)
    return sha256_bytes(path.read_bytes()) if path.is_file() else None


def content_sha(path: Path) -> Optional[str]:
    """sha256 of a script with CRLF read as LF (a Windows copy may convert line
    endings; the code is the same); None if the file is missing."""
    path = Path(path)
    if not path.is_file():
        return None
    return sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def read_csv(path: Path) -> List[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def csv_header(path: Path) -> Tuple[str, ...]:
    with open(path, encoding="utf-8", newline="") as fh:
        return tuple(next(csv.reader(fh), []))


def _bool(value) -> Optional[bool]:
    """'True' / 'False' as written by csv; anything else is None (never guessed)."""
    text = str(value).strip()
    return True if text == "True" else False if text == "False" else None


def _int(value) -> Optional[int]:
    try:
        return int(str(value).strip())
    except ValueError:
        return None


_IMPORTED: Dict[str, object] = {}


def load_script(path: Path, tag: str):
    """Import a step script as a module - never run it - once per file and
    content. sys.path is restored afterwards: every step script inserts its own
    repo root."""
    key = f"{tag}:{Path(path).resolve()}:{content_sha(path)}"
    if key in _IMPORTED:
        return _IMPORTED[key]
    name = f"_step23g2_{tag}_{len(_IMPORTED)}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module                   # a dataclass needs its module registered
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    _IMPORTED[key] = module
    return module


# ===========================================================================
#  The estimators (section 6.3). LOCK 3 checks each on known answers before
#  any estimate is computed.
# ===========================================================================
class Design:
    """One arm's labelled items as the stratified sample they are.

    Stratum h holds k_h items drawn from its N_h frame answers, so each of its
    items stands for N_h / k_h answers: the design weight. The bootstrap
    resamples k_h items with replacement within each stratum (the unit that
    was sampled), with numpy's default_rng(seed) and the strata in sorted
    order, as 23d-2 did. Every estimate of the arm reads the SAME resamples,
    so all of its intervals rest on one set of draws.

    A stratum with k_h = N_h is a census: every frame answer in it was
    labelled, so it has no sampling variance, and it is held fixed in every
    draw (it consumes no random numbers). A stratum of the frame with no item
    in the analysed set (possible only when items are left out, as in the
    sensitivity analysis) is listed in `missing`: its answers are then not
    represented by any estimate."""

    def __init__(self, strata: Sequence[str], sizes: Dict[str, int],
                 draws: int = BOOT_DRAWS, seed: int = BOOT_SEED):
        self.n = len(strata)
        self.draws = int(draws)
        self.groups: List[Tuple[str, np.ndarray, float, Optional[np.ndarray]]] = []
        rng = np.random.default_rng(seed)
        present = sorted(set(strata))
        for s in present:
            rows = np.array([i for i, x in enumerate(strata) if x == s], dtype=int)
            k, n_frame = len(rows), int(sizes[s])
            if not 0 < k <= n_frame:
                raise ValueError(f"stratum {s}: {k} items drawn from a frame of {n_frame}")
            counts = None
            if k < n_frame:
                # counts[b, j]: how often item j is drawn in resample b
                idx = rng.integers(0, k, size=(self.draws, k))
                counts = np.zeros((self.draws, k))
                np.add.at(counts, (np.arange(self.draws)[:, None], idx), 1.0)
            self.groups.append((s, rows, n_frame / k, counts))
        self.weights = {s: w for s, _rows, w, _c in self.groups}
        self.census = [s for s, _rows, _w, c in self.groups if c is None]
        self.missing = [s for s in sorted(sizes) if int(sizes[s]) > 0 and s not in present]

    def totals(self, columns) -> Tuple[np.ndarray, np.ndarray]:
        """Weighted totals of item columns (one row per item, in the order the
        design was built): (observed, shape (c,); bootstrap, shape (draws, c)).
        The columns are 0/1 indicators, so every resampled sum before the
        weight is an exact integer: the draws reproduce bit for bit."""
        cols = np.asarray(columns, dtype=float).reshape(self.n, -1)
        point = np.zeros(cols.shape[1])
        boot = np.zeros((self.draws, cols.shape[1]))
        for _s, rows, w, counts in self.groups:
            sub = cols[rows]
            point += w * sub.sum(axis=0)
            boot += w * (sub.sum(axis=0) if counts is None else counts @ sub)
        return point, boot


def estimate(design: Design, y: Sequence[bool], z: Optional[Sequence[bool]] = None) -> dict:
    """The ratio estimator sum(w y z) / sum(w z): the weighted share of the
    items in domain z (all items when z is None) that have property y.

    Returns the point, the percentile 95% interval over the draws in which
    the domain is not empty (the others are counted as undefined), the raw
    counts (items with y in z, items in z) and the weighted totals. An empty
    domain gives point None: an undefined rate is never reported as 0."""
    y = np.asarray(y, dtype=bool)
    z = np.ones(design.n, dtype=bool) if z is None else np.asarray(z, dtype=bool)
    point, boot = design.totals(np.column_stack([y & z, z]))
    defined = boot[:, 1] > 0
    values = boot[defined, 0] / boot[defined, 1]
    lo = hi = None
    if values.size:
        lo, hi = (float(v) for v in np.percentile(values, [2.5, 97.5]))
    return dict(point=float(point[0] / point[1]) if point[1] > 0 else None,
                lo=lo, hi=hi, undefined=int(design.draws - values.size),
                num=int((y & z).sum()), den=int(z.sum()),
                w_num=float(point[0]), w_den=float(point[1]))


def mode_rates(design: Design, labels: Sequence[str], modes: Sequence[str],
               which: Sequence[str]) -> Tuple[dict, dict]:
    """(precision, recall) of the mode(s) `which` against the letter they are
    scored by (section 6.3, item 2):
        precision = P(label = letter | mode in which)
        recall    = P(mode in which | label = letter)
    Every other label counts against precision: for locked_in, I and X are
    false positives, as the pre-registration requires."""
    letters = {MODE_LABEL[m] for m in which}
    if len(letters) != 1:
        raise ValueError(f"modes {which} are scored against different letters")
    letter = letters.pop()
    is_letter = np.asarray(labels) == letter
    in_mode = np.isin(np.asarray(modes), list(which))
    return estimate(design, is_letter, in_mode), estimate(design, in_mode, is_letter)


GATE2_RATES = ("precision_lic", "precision_all", "recall", "share_hand", "share_gate")


def gate2(design: Design, labels: Sequence[str], fires: Sequence[bool]) -> Dict[str, dict]:
    """Gate 2 against the labels, defined as 23d-2's audit A defined it. A fire
    is 18f's gold_ever: the gold held in some round and absent from the final
    answer, under the M3 matcher.
        precision_lic   fires on I / fires on L, I or C   (18f's criterion)
        precision_all   fires on I / every fire           (a fire on X counts as false)
        recall          fires on I / I items
        share_hand      I items / all;   share_gate   fires / all"""
    lab = np.asarray(labels)
    fire = np.asarray(fires, dtype=bool)
    is_i = lab == "I"
    return dict(precision_lic=estimate(design, is_i, fire & np.isin(lab, LIC)),
                precision_all=estimate(design, is_i, fire),
                recall=estimate(design, fire, is_i),
                share_hand=estimate(design, is_i),
                share_gate=estimate(design, fire))


def stratum_rule(frozen: str, chimera: Optional[bool], weak_frozen: Optional[bool]) -> str:
    """23e section 9's order, as 23f's stratum_of() assigns it: F-s first, then
    Chimera, then dropped interleaving, then F-w, then every other answer."""
    if frozen == "frozen":
        return "S1"
    if chimera:
        return "S2"
    if frozen == "dropped":
        return "S3"
    if weak_frozen:
        return "S4"
    return "S5"


def o1_removed_fs(removed: Dict[str, List[Tuple[str, str]]],
                  keys23d: Dict[str, List[dict]],
                  human: Optional[List[dict]]) -> List[dict]:
    """The F-s answers (S1) that rule O1 took off the sheets because they were
    on 23d's worksheet for the same arm. 23d labelled them (both annotators,
    then the adjudication) but had no F mark, so they cannot enter F-s's
    count; their 23d labels are printed beside it as information. `human` is
    23d's human-consensus table, or None if it is not on the Volume."""
    out = []
    for arm in ARMS:
        item_of = {(r.get("dataset", ""), r.get("qid", "")): r.get("n", "") for r in keys23d[arm]}
        for dataset, qid in removed.get(arm, []):
            row = next((h for h in (human or [])
                        if (h.get("arm"), h.get("dataset"), h.get("qid")) == (arm, dataset, qid)),
                       None)
            out.append(dict(arm=arm, dataset=dataset, qid=qid,
                            item_23d=_int(item_of.get((dataset, qid), "")),
                            ankur_23d=None if row is None else row.get("ankur", ""),
                            labmate_23d=None if row is None else row.get("labmate", ""),
                            consensus_23d=None if row is None else row.get("human_consensus", ""),
                            source_23d=None if row is None else row.get("source", "")))
    return out


# ---------------------------------------------------------------------------
#  How an estimate is printed
# ---------------------------------------------------------------------------
def fmt_rate(e: dict) -> str:
    """'0.623 [0.412, 0.851]'; 'n/a' for an empty domain."""
    if e["point"] is None:
        return "n/a"
    iv = "[n/a]" if e["lo"] is None else f"[{e['lo']:.3f}, {e['hi']:.3f}]"
    return f"{e['point']:.3f} {iv}"


def fmt_pct(e: dict) -> str:
    """'18.6% [12.0, 26.1]'; 'n/a' for an empty domain."""
    if e["point"] is None:
        return "n/a"
    iv = "[n/a]" if e["lo"] is None else f"[{100 * e['lo']:.1f}, {100 * e['hi']:.1f}]"
    return f"{100 * e['point']:5.1f}% {iv}"


def fmt_raw(e: dict) -> str:
    """The raw counts beside an estimate, and the draws with no domain item."""
    out = f"({e['num']}/{e['den']})"
    if e["undefined"] and e["point"] is not None:
        out += f"  {e['undefined']:,} draws undefined"
    return out


# ===========================================================================
#  LOCK 1 - the seal and the inputs
# ===========================================================================
def lock1(ctx: Ctx) -> Tuple[bool, dict]:
    rule("-")
    say("  LOCK 1 - the seal and the inputs")
    rule("-")
    st: Dict[str, object] = {}
    ok = True

    # (a) the seal: both answer sheets, byte for byte as --check-return hashed them
    raw: Dict[str, bytes] = {}
    for code, spec in SEALED.items():
        name = Path(spec["path"]).name
        path = ctx.p(spec["path"])
        if not path.is_file():
            ok = False
            say(f"    sheet {code}  {name}: NOT ON THE VOLUME. Upload it first:")
            say(f"      modal volume put triage-outputs outputs\\step23g_returned\\{name} "
                f"step23g_returned/{name}")
            continue
        data = path.read_bytes()
        got = sha256_bytes(data)
        good = got == ctx.sealed[code]
        ok = ok and good
        raw[code] = data
        say(f"    sheet {code}  {name:<36} {'the sealed file' if good else 'NOT THE SEALED FILE'}")
        say(f"            sha256 {got}")
        if not good:
            say(f"            sealed {ctx.sealed[code]} (claude/phase-f2-progress.md)")

    # (b) 23g-1's script: the one that drew the sample; its functions are used here
    got = content_sha(ctx.p(SCRIPT_23G1))
    good = got == ctx.pinned_23g1
    verdict = "as it ran on 2026-10-19" if good else "NOT THE SCRIPT THAT DREW THE SAMPLE"
    say(f"    {SCRIPT_23G1:<28} {verdict} (content sha256 {(got or 'missing')[:12]}..., "
        f"pinned {ctx.pinned_23g1[:12]}...)")
    if not good:
        say("    FAIL")
        say("")
        return False, st
    try:
        g1 = load_script(ctx.p(SCRIPT_23G1), "g1")
    except Exception as exc:                              # e.g. src/ no longer imports
        say(f"    {SCRIPT_23G1} could not be imported: {type(exc).__name__}: {exc}")
        say("    FAIL")
        say("")
        return False, st
    same = (g1.IN_COUNTS == IN_COUNTS and g1.IN_COUNTS_REPORT == IN_COUNTS_REPORT
            and g1.IN_EXPLORE_REPORT == IN_EXPLORE_REPORT and g1.IN_MODES == IN_MODES
            and g1.IN_LLADA_KEY == IN_LLADA_KEY and g1.IN_DREAM_KEY == IN_DREAM_KEY
            and g1.OUT_KEY == IN_KEY and g1.OUT_DRAW == IN_DRAW and g1.OUT_PACKET == IN_PACKET
            and tuple(g1.ARMS) == ARMS and tuple(g1.STRATA) == STRATA
            and tuple(g1.LABELS) == LABELS and tuple(g1.MARKS) == MARKS
            and tuple(g1.ALLOC) == ALLOC and g1.PER_ARM == PER_ARM and g1.SEED == BOOT_SEED
            and all(g1.SHEETS[c]["arm"] == ARM_OF[c] and g1.SHEETS[c]["file"] == SHEET_FILE[c]
                    and g1.answer_id(c, "ankur") == SEALED[c]["sheet_id"]
                    and g1.answer_name(c, "ankur") == Path(SEALED[c]["path"]).name
                    for c in SHEET_CODES))
    ok = ok and same
    say(f"    23g-1's paths, sheets, strata, labels, allocation and seed are the ones read "
        f"here: {'yes' if same else 'NO'}")

    # (c) the key, the draw record and the two worksheets: 23g-1's
    key_sha = sha256_of(ctx.p(IN_KEY))
    good = key_sha == ctx.key_sha256
    ok = ok and good
    say(f"    {IN_KEY}: {'23g-1s key' if good else 'NOT 23g-1S KEY'} "
        f"(sha256 {(key_sha or 'missing')[:12]}..., recorded {ctx.key_sha256[:12]}...)")
    draw: dict = {}
    try:
        draw = json.loads(ctx.p(IN_DRAW).read_text(encoding="utf-8"))
        if not isinstance(draw, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as exc:
        say(f"    {IN_DRAW}: unreadable ({type(exc).__name__})")
        draw = {}
    key_rec = draw.get("key") if isinstance(draw.get("key"), dict) else {}
    packet = draw.get("packet") if isinstance(draw.get("packet"), dict) else {}
    good = (draw.get("step") == g1.STEP and draw.get("script_content_sha256") == ctx.pinned_23g1
            and key_rec.get("path") == IN_KEY and key_rec.get("sha256") == ctx.key_sha256
            and all(packet.get(SHEET_FILE[c]) == ctx.sheet_sha256[c] for c in SHEET_CODES))
    ok = ok and good
    say(f"    {IN_DRAW}: written by that script, for this key and these worksheets: "
        f"{'yes' if good else 'NO'}")
    for c in SHEET_CODES:
        got = sha256_of(ctx.p(IN_PACKET) / SHEET_FILE[c])
        good = got == ctx.sheet_sha256[c]
        ok = ok and good
        say(f"    worksheet {c} on the Volume ({SHEET_FILE[c]}): "
            f"{'the one Ankur labelled' if good else 'DIFFERS FROM THE ONE HANDED OUT'} "
            f"(sha256 {(got or 'missing')[:12]}...)")

    # (d) 23f's table and its two reports: the files 23g-1 read (their sha256 are
    #     in the draw record; 23g-1's LOCK 1 held the table to run 2's counts)
    inputs = draw.get("inputs") if isinstance(draw.get("inputs"), dict) else {}
    for rel in (IN_COUNTS, IN_COUNTS_REPORT, IN_EXPLORE_REPORT):
        got = sha256_of(ctx.p(rel))
        good = got is not None and got == inputs.get(rel)
        ok = ok and good
        say(f"    {rel}: {'the file 23g-1 read' if good else 'NOT THE FILE 23g-1 READ'} "
            f"(sha256 {(got or 'missing')[:12]}...)")

    # (e) step 18f's table and 23d's two keys: the step-23c freeze
    mpath = Path(ctx.manifest or freeze.MANIFEST_PATH)
    if not mpath.is_file():
        ok = False
        say(f"    no freeze manifest at {mpath}")
    else:
        try:
            manifest = freeze.load_manifest(mpath)
            problems = freeze.verify_files(manifest["outputs"], ctx.root, FROZEN_INPUTS)
        except (SystemExit, KeyError, ValueError) as exc:
            problems = [("the freeze manifest", f"unreadable ({type(exc).__name__})")]
        for name, why in problems:
            say(f"    {name}: {why}")
        ok = ok and not problems
        say(f"    step 18f's table and 23d's two answer keys: "
            f"{'match the freeze' if not problems else 'DIFFER FROM THE FREEZE'}")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    if not ok:
        return False, st

    rows18: Dict[Tuple[str, str, str], dict] = {}
    for r in read_csv(ctx.p(IN_MODES)):
        rows18[(r["arm"], r["dataset"], r["qid"])] = r
    human = read_csv(ctx.p(IN_HUMAN_23D)) if ctx.p(IN_HUMAN_23D).is_file() else None
    st.update(g1=g1, raw=raw, draw=draw, key=read_csv(ctx.p(IN_KEY)),
              key_header=csv_header(ctx.p(IN_KEY)), rows23=read_csv(ctx.p(IN_COUNTS)),
              rows18=rows18, keys23d={arm: read_csv(ctx.p(O1_KEY[arm])) for arm in ARMS},
              reports=[ctx.p(rel).read_text(encoding="utf-8", errors="replace")
                       for rel in (IN_EXPLORE_REPORT, IN_COUNTS_REPORT)],
              human=human,
              inputs=dict({rel: sha256_of(ctx.p(rel))
                           for rel in (*(SEALED[c]["path"] for c in SHEET_CODES), IN_KEY,
                                       IN_DRAW, IN_COUNTS, IN_COUNTS_REPORT, IN_EXPLORE_REPORT,
                                       *FROZEN_INPUTS, IN_HUMAN_23D)},
                          **{SCRIPT_23G1 + " (content)": content_sha(ctx.p(SCRIPT_23G1))}))
    return True, st


# ===========================================================================
#  LOCK 2 - Ankur's labels and the design
# ===========================================================================
def _draw_record_matches(draw: dict, arm: str, frame: List[dict], kept: List[dict],
                         members: Dict[str, List[dict]], ks: Sequence[int]) -> bool:
    """Does 23g-1's draw record hold the sizes and draws re-run here?"""
    try:
        rec = draw["arms"][arm]
        return (rec["frame_before_o1"] == len(frame) and rec["frame"] == len(kept)
                and all(rec["strata"][s]["before_o1"] == sum(r["stratum"] == s for r in frame)
                        and rec["strata"][s]["size"] == len(members[s])
                        and rec["strata"][s]["drawn"] == ks[i] for i, s in enumerate(STRATA)))
    except (KeyError, TypeError):
        return False


def _weight_ok(row: dict) -> bool:
    """Is the key's weight N / k, written as 23g-1 writes it (repr of the float)?"""
    size, drawn = _int(row["stratum_size"]), _int(row["stratum_drawn"])
    return bool(size and drawn) and row["weight"] == repr(size / drawn)


def lock2(ctx: Ctx, st: dict) -> Tuple[bool, dict]:
    rule("-")
    say("  LOCK 2 - Ankur's labels and the design")
    rule("-")
    g1 = st["g1"]
    ok = True

    # (a) the two answer sheets: their own ids, complete, well formed
    answers: Dict[str, Tuple[dict, dict, dict]] = {}
    for code in SHEET_CODES:
        sid, labels, marks, notes, problems = g1.parse_answers(g1.decode_sheet(st["raw"][code]),
                                                               ctx.per_arm)
        want = SEALED[code]["sheet_id"]
        every = list(range(1, ctx.per_arm + 1))
        good = (sid == want and not problems and sorted(labels) == every
                and sorted(marks) == every)
        ok = ok and good
        wrong_id = "" if sid == want else f" (should be {want})"
        say(f"    sheet {code}: sheet-id {sid}{wrong_id}; {len(labels)} / {ctx.per_arm} letters; "
            f"{len(marks)} / {ctx.per_arm} marks fields; {len(problems)} problem(s)")
        for prob in problems[:10]:
            say(f"      {prob}")
        answers[code] = (labels, marks, notes)

    # (b) the key: 23g-1's header, sheets A and B numbered 1..n, each its sheet's arm
    key = st["key"]
    good = (tuple(st["key_header"]) == tuple(g1.KEY_FIELDS)
            and [(r["sheet"], _int(r["item"])) for r in key]
            == [(c, n) for c in SHEET_CODES for n in range(1, ctx.per_arm + 1)]
            and all(r["arm"] == ARM_OF.get(r["sheet"]) for r in key))
    ok = ok and good
    say(f"    the key: {len(key)} rows; 23g-1's header; sheets A and B numbered 1-{ctx.per_arm}, "
        f"each row its sheet's arm: {'yes' if good else 'NO'}")

    # (c) the draw, re-run from its rule: the frame and strata of step23f_counts.csv,
    #     rule O1 from 23d's two keys, 23g-1's own draw_arm() and allocation
    draw = st["draw"]
    good = (draw.get("allocation") == list(ctx.alloc) and draw.get("per_arm") == ctx.per_arm
            and draw.get("seed") == g1.SEED)
    ok = ok and good
    say(f"    the draw record's allocation {draw.get('allocation')}, {draw.get('per_arm')} items "
        f"per arm, seed {draw.get('seed')}: {'as here' if good else 'NOT AS HERE'}")
    rows23 = st["rows23"]
    by23 = {(r["arm"], r["dataset"], r["qid"]): r for r in rows23}
    frames: Dict[str, dict] = {}
    for arm in ARMS:
        on_23d = {(r.get("dataset", ""), r.get("qid", "")) for r in st["keys23d"][arm]}
        frame = [r for r in rows23
                 if r["arm"] == arm and _bool(r["correct"]) is False and r["stratum"]]
        kept = [r for r in frame if (r["dataset"], r["qid"]) not in on_23d]
        members = {s: [r for r in kept if r["stratum"] == s] for s in STRATA}
        drawn, ks = g1.draw_arm(arm, members, ctx.alloc)
        mine = [r for r in key if r["sheet"] == SHEET_OF[arm]]
        rerun = [(d["dataset"], d["qid"], d["stratum"], d["size"], d["drawn"]) for d in drawn]
        keyed = [(r["dataset"], r["qid"], r["stratum"], _int(r["stratum_size"]),
                  _int(r["stratum_drawn"])) for r in mine]
        weights = all(_weight_ok(r) for r in mine)
        record = _draw_record_matches(draw, arm, frame, kept, members, ks)
        good = rerun == keyed and weights and record
        ok = ok and good
        same = sum(a == b for a, b in zip(rerun, keyed))
        say(f"    {ARM_NAME[arm]:<6} the re-run draw equals the key on {same} / {len(keyed)} "
            f"items (dataset, qid, stratum, N, k); weights N / k: {'yes' if weights else 'NO'}; "
            f"the draw record's sizes: {'yes' if record else 'NO'}")
        frames[arm] = dict(frame=len(kept), frame_before=len(frame),
                           sizes={s: len(members[s]) for s in STRATA},
                           drawn={s: k for s, k in zip(STRATA, ks)},
                           modes=dict(Counter(r["mode"] for r in kept)),
                           o1_fs=sorted((r["dataset"], r["qid"]) for r in frame
                                        if r["stratum"] == "S1"
                                        and (r["dataset"], r["qid"]) in on_23d))

    # (d) each item's 23f flags give its stratum (section 9's order); step 18f
    #     holds it as wrong, with 23f's mode and a readable gold_ever
    bad_rule, bad_18f = [], []
    for r in key:
        ident = (r["arm"], r["dataset"], r["qid"])
        r23, r18 = by23.get(ident), st["rows18"].get(ident)
        if (r23 is None or r23["frozen"] not in ("frozen", "frozen_untestable", "dropped", "")
                or _bool(r23["weak_frozen"]) is None or _bool(r23["chimera"]) is None
                or _bool(r23["correct"]) is not False or r23["stratum"] != r["stratum"]
                or stratum_rule(r23["frozen"], _bool(r23["chimera"]),
                                _bool(r23["weak_frozen"])) != r["stratum"]):
            bad_rule.append(f"{r['sheet']}{_int(r['item']) or 0:03d}")
        if (r23 is None or r18 is None or _bool(r18["correct"]) is not False
                or r18["mode"] != r23["mode"] or r18["mode"] not in MODES
                or _bool(r18["gold_ever"]) is None):
            bad_18f.append(f"{r['sheet']}{_int(r['item']) or 0:03d}")
    ok = ok and not bad_rule and not bad_18f
    say(f"    23f's flags (F-s, Chimera, dropped, F-w) give the item's stratum: "
        f"{len(key) - len(bad_rule)} / {len(key)}"
        + (f"   not: {', '.join(bad_rule[:8])}" if bad_rule else ""))
    say(f"    step 18f: wrong, with 23f's mode (one of the five) and a gold_ever: "
        f"{len(key) - len(bad_18f)} / {len(key)}"
        + (f"   not: {', '.join(bad_18f[:8])}" if bad_18f else ""))

    # (e) the items whose qid appears in 23f's reports (section 5.5), recomputed
    #     with 23g-1's own scan: the key's marks and the draw record's counts
    pages = [(text, g1.tokens_of(text)) for text in st["reports"]]
    printed = {(r["sheet"], r["item"]): any(g1.qid_in(r["qid"], text, tokens)
                                            for text, tokens in pages) for r in key}
    marks_ok = all(_bool(r["in_23f_reports"]) == printed[(r["sheet"], r["item"])] for r in key)
    per_arm = {arm: sum(printed[(r["sheet"], r["item"])] for r in key if r["arm"] == arm)
               for arm in ARMS}
    try:
        record_ok = all(draw["arms"][arm]["on_sheet_in_23f_reports"] == per_arm[arm]
                        for arm in ARMS)
    except (KeyError, TypeError):
        record_ok = False
    ok = ok and marks_ok and record_ok
    say(f"    items whose qid is in 23f's reports, recomputed: LLaDA {per_arm['llada']}, Dream "
        f"{per_arm['dream']}; equal to the key's marks: {'yes' if marks_ok else 'NO'}; "
        f"to the draw record: {'yes' if record_ok else 'NO'}")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    if not ok:
        return False, {}

    items: Dict[str, List[dict]] = {arm: [] for arm in ARMS}
    for r in key:
        ident = (r["arm"], r["dataset"], r["qid"])
        r23, r18 = by23[ident], st["rows18"][ident]
        labels, marks, notes = answers[r["sheet"]]
        n = int(r["item"])
        items[r["arm"]].append(dict(
            sheet=r["sheet"], item=n, arm=r["arm"], dataset=r["dataset"], qid=r["qid"],
            stratum=r["stratum"], N=int(r["stratum_size"]), k=int(r["stratum_drawn"]),
            weight=r["weight"], printed=_bool(r["in_23f_reports"]),
            label=labels[n], marks=marks[n], F="F" in marks[n], B="B" in marks[n],
            note=notes[n], mode=r23["mode"], gold_ever=_bool(r18["gold_ever"]),
            frozen=r23["frozen"], weak_frozen=_bool(r23["weak_frozen"]),
            chimera=_bool(r23["chimera"]), confirmatory=r["dataset"] in CONFIRMATORY[r["arm"]]))
    return True, dict(items=items, frames=frames)


# ===========================================================================
#  LOCK 3 - known answers for the estimators
# ===========================================================================
def known_answers() -> List[Tuple[str, bool]]:
    """Each estimator on a case computed by hand. LOCK 3 runs them before any
    estimate; --test runs them too."""
    out: List[Tuple[str, bool]] = []

    def check(name: str, good) -> None:
        out.append((name, bool(good)))

    def close(a, b) -> bool:
        return a is not None and abs(a - b) < 1e-12

    check("the mode letters are label_failure_mode's: locked_in L, interleaving I, "
          "inconsistent C, echo X, degenerate X",
          [MODE_LABEL[m] for m in MODES] == ["L", "I", "C", "X", "X"]
          and all(lfm.MODE_TO_LETTER.get(m) == MODE_LABEL[m] for m in MODES)
          and set(MODES) <= set(lfm.MODES) and set(GATE1) == {"echo", "degenerate"})
    check("the bootstrap seed is the project's (config.SEED)", BOOT_SEED == config.SEED)

    # Weights. A: 1 item of 10 (weight 10), y = 0; B: 2 items of 10 (weight 5),
    # y = 1, 1. Weighted (0 + 5 + 5) / (10 + 5 + 5) = 0.5; the raw share is 2/3.
    d = Design(["A", "B", "B"], {"A": 10, "B": 10}, draws=200)
    e = estimate(d, [False, True, True])
    check("weights N / k: (10*0 + 5*1 + 5*1) / (10 + 5 + 5) = 0.5, not the raw 2/3",
          d.weights == {"A": 10.0, "B": 5.0} and close(e["point"], 0.5)
          and (e["num"], e["den"]) == (2, 3) and close(e["w_den"], 20.0))
    # A domain over two strata. A (N 4, k 2, weight 2): flagged and marked,
    # unflagged; B (N 9, k 3, weight 3): flagged, flagged and marked, unflagged.
    # Precision (2*1 + 3*1) / (2*1 + 3*2) = 5/8; raw 2/3.
    d = Design(["A", "A", "B", "B", "B"], {"A": 4, "B": 9}, draws=200)
    e = estimate(d, [True, False, False, True, False], [True, False, True, True, False])
    check("a domain over two strata: (2*1 + 3*1) / (2*1 + 3*2) = 0.625, raw 2/3",
          close(e["point"], 0.625) and (e["num"], e["den"]) == (2, 3))
    d = Design(["A", "A", "B", "B", "B"], {"A": 20, "B": 30}, draws=200)
    check("equal weights (20 / 2 = 30 / 3) give the raw rate, 3/5",
          close(estimate(d, [True, False, True, True, False])["point"], 0.6))

    # A census: every draw equals the point, and the census draws no random number.
    d = Design(["A", "A", "B"], {"A": 2, "B": 1}, draws=500)
    e = estimate(d, [True, False, True])
    check("a census (k = N in every stratum) holds still: a zero-width interval at 2/3",
          d.census == ["A", "B"] and close(e["point"], 2 / 3) and e["lo"] == e["point"] == e["hi"]
          and e["undefined"] == 0)
    a = Design(["S", "S", "S"], {"S": 50}, draws=300).totals(np.eye(3))[1]
    b = Design(["C", "S", "S", "S"], {"C": 1, "S": 50}, draws=300).totals(np.eye(4))[1]
    check("a census stratum consumes no random number: the sampled stratum's draws are unchanged",
          np.array_equal(a, b[:, 1:]) and np.all(b[:, 0] == 1.0))

    # The bootstrap. One stratum, 2 items of 100, y = 0 and 1: a resample's
    # share is 0, 0.5 or 1 with probability 1/4, 1/2, 1/4, so the interval is [0, 1].
    d = Design(["A", "A"], {"A": 100}, draws=10_000)
    _p, boot = d.totals(np.column_stack([[0, 1], [1, 1]]))
    share = boot[:, 0] / boot[:, 1]
    e = estimate(d, [False, True])
    check("the bootstrap: 2 items, y = 0 and 1 -> shares 0 / 0.5 / 1 near 1/4, 1/2, 1/4; "
          "interval [0, 1] around 0.5",
          set(np.unique(share).tolist()) <= {0.0, 0.5, 1.0}
          and abs(np.mean(share == 0.5) - 0.5) < 0.02
          and abs(np.mean(share == 0.0) - 0.25) < 0.02 and e["point"] == 0.5
          and (e["lo"], e["hi"]) == (0.0, 1.0))
    d = Design(["A", "B", "B", "A", "B"], {"A": 7, "B": 9}, draws=1000)
    _p, boot = d.totals(np.column_stack([[1, 0, 0, 1, 0], [0, 1, 1, 0, 1]]))
    check("items are resampled within their stratum: each stratum's weighted size is fixed",
          np.all(boot[:, 0] == 7.0) and np.all(boot[:, 1] == 9.0))
    a = Design(["A", "A", "A", "B", "B"], {"A": 30, "B": 40}, draws=500).totals(np.eye(5))[1]
    b = Design(["A", "A", "A", "B", "B"], {"A": 30, "B": 40}, draws=500).totals(np.eye(5))[1]
    c = Design(["A", "A", "A", "B", "B"], {"A": 30, "B": 40}, draws=500,
               seed=BOOT_SEED + 1).totals(np.eye(5))[1]
    check("the draws reproduce from the seed; another seed gives other draws",
          np.array_equal(a, b) and not np.array_equal(a, c))
    d = Design(["A", "A"], {"A": 5}, draws=300)
    e = estimate(d, [True, False], [False, False])
    check("an empty domain: no point and no interval; every draw undefined",
          e["point"] is None and e["lo"] is None and e["hi"] is None and e["undefined"] == 300
          and (e["num"], e["den"]) == (0, 0))
    d = Design(["A", "A"], {"A": 9}, draws=2000)
    e = estimate(d, [True, False], [True, False])
    check("a domain empty in some draws: those draws are counted, the rest give the interval",
          e["point"] == 1.0 and 0 < e["undefined"] < 2000 and (e["lo"], e["hi"]) == (1.0, 1.0))
    check("a frame stratum with no item left is reported as not represented",
          Design(["A"], {"A": 3, "B": 5, "C": 0}, draws=10).missing == ["B"])
    try:
        Design(["A", "A"], {"A": 1}, draws=10)
        refused = False
    except ValueError:
        refused = True
    check("a stratum with more items than its frame is refused", refused)

    # The modes: four items of equal weight.
    d = Design(["A"] * 4, {"A": 4}, draws=100)
    p, r = mode_rates(d, ["L", "I", "X", "L"],
                      ["locked_in", "locked_in", "locked_in", "inconsistent"], ["locked_in"])
    check("locked_in: I and X count as false positives, precision 1/3; recall 1/2",
          close(p["point"], 1 / 3) and close(r["point"], 0.5) and (p["num"], p["den"]) == (1, 3))
    p, r = mode_rates(d, ["X", "X", "C", "X"], ["echo", "degenerate", "echo", "locked_in"], GATE1)
    p1, r1 = mode_rates(d, ["X", "X", "C", "X"], ["echo", "degenerate", "echo", "locked_in"],
                        ["echo"])
    check("echo and degenerate are scored against X: together 2/3 and 2/3; echo alone 1/2 and 1/3",
          close(p["point"], 2 / 3) and close(r["point"], 2 / 3)
          and close(p1["point"], 0.5) and close(r1["point"], 1 / 3))
    # Gate 2. (fire, label): (yes, I), (yes, L), (yes, X), (no, I).
    g = gate2(d, ["I", "L", "X", "I"], [True, True, True, False])
    check("gate 2: precision (L/I/C) 1/2, precision (all) 1/3, recall 1/2; shares 1/2 and 3/4",
          close(g["precision_lic"]["point"], 0.5) and close(g["precision_all"]["point"], 1 / 3)
          and close(g["recall"]["point"], 0.5) and close(g["share_hand"]["point"], 0.5)
          and close(g["share_gate"]["point"], 0.75) and tuple(g) == GATE2_RATES)

    check("23e section 9's order: F-s, then Chimera, dropped, F-w, the rest",
          [stratum_rule("frozen", True, True), stratum_rule("dropped", True, True),
           stratum_rule("dropped", False, True), stratum_rule("", False, True),
           stratum_rule("frozen_untestable", False, False), stratum_rule("", False, False)]
          == ["S1", "S2", "S3", "S4", "S5", "S5"])
    removed = {"llada": [], "dream": [("triviaqa", "q7")]}
    keys = {"llada": [dict(n="3", dataset="triviaqa", qid="q7")],
            "dream": [dict(n="12", dataset="triviaqa", qid="q7")]}
    human = [dict(arm="llada", dataset="triviaqa", qid="q7", ankur="L", labmate="L",
                  human_consensus="L", source="agreed"),
             dict(arm="dream", dataset="triviaqa", qid="q7", ankur="C", labmate="I",
                  human_consensus="I", source="adjudicated")]
    check("O1's removed F-s answers: 23d's item and labels, from the same arm only",
          o1_removed_fs(removed, keys, human)
          == [dict(arm="dream", dataset="triviaqa", qid="q7", item_23d=12, ankur_23d="C",
                   labmate_23d="I", consensus_23d="I", source_23d="adjudicated")]
          and o1_removed_fs(removed, keys, None)[0]["consensus_23d"] is None)
    check("the printed forms: 'n/a' for an empty domain; a rate, its interval and raw counts",
          fmt_rate(dict(point=None, lo=None, hi=None)) == "n/a"
          and fmt_rate(dict(point=0.5, lo=0.25, hi=0.75)) == "0.500 [0.250, 0.750]"
          and fmt_pct(dict(point=0.186, lo=0.12, hi=0.261)) == " 18.6% [12.0, 26.1]"
          and fmt_raw(dict(num=2, den=3, undefined=0, point=0.5)) == "(2/3)"
          and fmt_raw(dict(num=2, den=3, undefined=7, point=0.5)) == "(2/3)  7 draws undefined")
    return out


def lock3() -> Tuple[bool, dict]:
    rule("-")
    say("  LOCK 3 - known answers for the estimators")
    rule("-")
    try:
        checks = known_answers()
    except Exception as exc:                              # an estimator that no longer runs
        checks = [(f"the known answers could not run ({type(exc).__name__}: {exc})", False)]
    for name, good in checks:
        if not good:
            say(f"    FAIL  {name}")
    ok = bool(checks) and all(good for _n, good in checks)
    say(f"    {sum(good for _n, good in checks)} / {len(checks)} known answers reproduced")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, dict(reproduced=sum(good for _n, good in checks), of=len(checks))


# ===========================================================================
#  The estimates (section 6.3, as amended by G4)
# ===========================================================================
CLAIMS = {
    "labels": ("one annotator (Ankur), no agreement measured on this sample; the label "
               "definitions' reliability is 23d's kappa(Ankur, labmate), 0.643 (LLaDA) and "
               "0.741 (Dream), under the same definitions (G3); the marks have none"),
    "F-s": ("not claimable as a validated category (23f's count gate failed, section 7); "
            "its count against the F mark is a measured pattern"),
    "F-w": ("not claimable (G4: no kappa on the F mark); a measured pattern, one annotator, "
            "no agreement measured"),
    "Chimera": ("descriptive only (G4: no kappa on the B mark); a measured pattern, one "
                "annotator, no agreement measured"),
    "modes": ("every precision and recall is a report: no criterion and no refit; Phase F's "
              "certified table does not change (23e section 10)"),
}


def flag_estimates(arm: str, items: List[dict], design: Design, flag: str, mark: str) -> dict:
    """One flag's precision against its mark: the weighted share of the flagged
    answers that Ankur marked, over every stratum that holds flagged items, on
    the arm's confirmatory cells - and, on LLaDA, on TriviaQA, the exploration
    cell (a sensitivity row)."""
    marked = [it[mark] for it in items]
    conf = [bool(it[flag]) and it["confirmatory"] for it in items]
    out = dict(confirmatory=estimate(design, marked, conf),
               strata={s: sum(1 for it, c in zip(items, conf) if c and it["stratum"] == s)
                       for s in STRATA})
    if arm == EXPLORATION[0]:
        expl = [bool(it[flag]) and it["dataset"] == EXPLORATION[1] for it in items]
        out["exploration"] = estimate(design, marked, expl)
    return out


def analyse(ctx: Ctx, items: Dict[str, List[dict]], frames: Dict[str, dict]) -> Dict[str, dict]:
    """Every estimate of section 6.3, per arm, against Ankur's labels and marks."""
    results: Dict[str, dict] = {}
    for arm in ARMS:
        its, fr = items[arm], frames[arm]
        d = Design([it["stratum"] for it in its], fr["sizes"], ctx.draws, BOOT_SEED)
        lab = [it["label"] for it in its]
        modes = [it["mode"] for it in its]
        res: Dict[str, object] = dict(
            frame=fr["frame"], frame_before_o1=fr["frame_before"],
            strata={s: dict(N=fr["sizes"][s], k=fr["drawn"][s], weight=d.weights.get(s),
                            census=s in d.census) for s in STRATA})
        res["raw"] = dict(
            items=len(its), labels={x: lab.count(x) for x in LABELS},
            F=sum(it["F"] for it in its), B=sum(it["B"] for it in its),
            FB=sum(it["F"] and it["B"] for it in its),
            notes=sum(1 for it in its if it["note"].strip()),
            by_stratum={s: dict(n=sum(it["stratum"] == s for it in its),
                                labels={x: sum(it["stratum"] == s and it["label"] == x
                                               for it in its) for x in LABELS},
                                F=sum(it["stratum"] == s and it["F"] for it in its),
                                B=sum(it["stratum"] == s and it["B"] for it in its))
                        for s in STRATA})

        # 1. class shares
        res["class_shares"] = {x: estimate(d, [y == x for y in lab]) for x in LABELS}

        # 2. the modes: precision and recall, and the weighted confusion
        res["modes"] = {}
        for m in MODES:
            p, r = mode_rates(d, lab, modes, [m])
            res["modes"][m] = dict(letter=MODE_LABEL[m], frame=fr["modes"].get(m, 0),
                                   precision=p, recall=r)
        p, r = mode_rates(d, lab, modes, GATE1)
        res["gate1"] = dict(letter="X", frame=sum(fr["modes"].get(m, 0) for m in GATE1),
                            precision=p, recall=r)
        cells = [(m, x) for m in MODES for x in LABELS]
        point, _boot = d.totals(np.column_stack([[it["mode"] == m and it["label"] == x
                                                  for it in its] for m, x in cells]))
        res["confusion"] = {m: {x: dict(weighted=float(point[i]),
                                        raw=sum(it["mode"] == m and it["label"] == x
                                                for it in its))
                                for i, (m2, x) in enumerate(cells) if m2 == m}
                            for m in MODES}

        # 3. gate 2 (a fire = 18f's gold_ever, M3)
        fires = [bool(it["gold_ever"]) for it in its]
        res["gate2"] = gate2(d, lab, fires)
        res["gate2_raw"] = dict(I=lab.count("I"),
                                fire_I=sum(f and y == "I" for f, y in zip(fires, lab)),
                                fire_LC=sum(f and y in ("L", "C") for f, y in zip(fires, lab)),
                                fire_X=sum(f and y == "X" for f, y in zip(fires, lab)))

        # 4. the flags against the marks; the sensitivity without the items whose
        #    qid is in 23f's reports (each stratum re-weighted as N / the items it keeps)
        s1 = [it for it in its if it["stratum"] == "S1"]
        kept = [it for it in its if not it["printed"]]
        d_np = Design([it["stratum"] for it in kept], fr["sizes"], ctx.draws, BOOT_SEED)
        res["flags"] = {
            "F-s": dict(frame=fr["sizes"]["S1"], n=len(s1), F=sum(it["F"] for it in s1),
                        labels={x: sum(it["label"] == x for it in s1) for x in LABELS},
                        n_unprinted=sum(not it["printed"] for it in s1),
                        F_unprinted=sum(it["F"] and not it["printed"] for it in s1)),
            "F-w": dict(flag_estimates(arm, its, d, "weak_frozen", "F"),
                        unprinted=flag_estimates(arm, kept, d_np, "weak_frozen",
                                                 "F")["confirmatory"]),
            "Chimera": dict(flag_estimates(arm, its, d, "chimera", "B"),
                            unprinted=flag_estimates(arm, kept, d_np, "chimera",
                                                     "B")["confirmatory"]),
        }
        res["unprinted"] = dict(items=len(kept), left_out=len(its) - len(kept),
                                missing=d_np.missing, census=d_np.census,
                                weights=d_np.weights)

        # 5. mark prevalence
        marks_f = [it["F"] for it in its]
        marks_b = [it["B"] for it in its]
        res["prevalence"] = dict(
            F_all=estimate(d, marks_f), B_all=estimate(d, marks_b),
            F_not_fs=estimate(d, marks_f, [it["stratum"] != "S1" for it in its]),
            F_not_fw=estimate(d, marks_f, [not it["weak_frozen"] for it in its]),
            B_not_chimera=estimate(d, marks_b, [not it["chimera"] for it in its]))
        results[arm] = res
    return results


# ===========================================================================
#  The report
# ===========================================================================
def _undefined(e: dict, what: str) -> None:
    """A note under a row whose interval leaves out draws with an empty domain."""
    if e["point"] is not None and e["undefined"]:
        say(f"          ({what}: {e['undefined']:,} draws had an empty domain; the interval "
            f"uses the rest)")


def say_wrapped(text: str, indent: str = "    ") -> None:
    """A paragraph of the report, wrapped at 78 characters."""
    for line in textwrap.wrap(text, 78 - len(indent)):
        say(indent + line)


def report_estimates(ctx: Ctx, results: Dict[str, dict], frames: Dict[str, dict],
                     o1_info: List[dict], human_present: bool) -> None:
    rule("-")
    say("  WHAT EVERY NUMBER BELOW IS")
    rule("-")
    for line in (
            "  - ONE ANNOTATOR. Ankur labelled all 240 items alone (amendment G4). He",
            "    designed the study and has read 23f's reports. No agreement is measured on",
            "    this sample: the label definitions' reliability is 23d's kappa(Ankur,",
            f"    labmate), {KAPPA_23D['llada']:.3f} (LLaDA) and {KAPPA_23D['dream']:.3f} "
            "(Dream), under the same definitions (G3).",
            "    The F and B marks have no reliability measurement. Ankur's labels are",
            "    never called a consensus.",
            "  - THE FRAME. The wrong TriviaQA and HotpotQA answers in step23f_counts.csv,",
            f"    less those on 23d's worksheets (rule O1): LLaDA {frames['llada']['frame']:,} "
            f"answers, Dream {frames['dream']['frame']:,}.",
            "    Every estimate describes this frame.",
            "  - THE METHOD. Each item stands for N / k answers of its stratum (the design",
            "    weight); a rate is a ratio of weighted totals. [lo, hi] is a percentile 95%",
            f"    interval from {ctx.draws:,} stratified bootstrap draws (seed {BOOT_SEED}).",
            "    (x/n) are raw items. A stratum taken whole (S1) has no sampling variance",
            "    and is held fixed."):
        say(line)
    say("")

    # 1 ------------------------------------------------------------------------
    rule("-")
    say("  1. ANKUR'S LABELS ON THE SHEETS (raw counts; one annotator)")
    rule("-")
    say(f"    {'arm':<7}{'items':>6}{'L':>6}{'I':>6}{'C':>6}{'X':>6}{'F':>7}{'B':>6}"
        f"{'F and B':>9}{'notes':>7}")
    for arm in ARMS:
        raw = results[arm]["raw"]
        say(f"    {ARM_NAME[arm]:<7}{raw['items']:>6}"
            + "".join(f"{raw['labels'][x]:>6}" for x in LABELS)
            + f"{raw['F']:>7}{raw['B']:>6}{raw['FB']:>9}{raw['notes']:>7}")
    say("")
    say("    by stratum (frame N, items k, the weight N / k):")
    for arm in ARMS:
        res = results[arm]
        for s in STRATA:
            b, sd = res["raw"]["by_stratum"][s], res["strata"][s]
            w = "-" if sd["weight"] is None else f"{sd['weight']:.3f}"
            say(f"    {ARM_NAME[arm] if s == 'S1' else '':<7}{s:<4}{sd['N']:>7,}{sd['k']:>5}"
                f"{w:>10}   L {b['labels']['L']:>3}  I {b['labels']['I']:>3}  "
                f"C {b['labels']['C']:>3}  X {b['labels']['X']:>3}   F {b['F']:>3}  B {b['B']:>3}"
                + ("   (taken whole)" if sd["census"] else ""))
    say("")

    # 2 ------------------------------------------------------------------------
    rule("-")
    say("  2. CLASS SHARES among each arm's wrong answers (weighted; one annotator)")
    rule("-")
    say(f"    {'label':<7}{'LLaDA':<36}{'Dream'}")
    for x in LABELS:
        cells = [f"{fmt_pct(results[arm]['class_shares'][x])}  "
                 f"{fmt_raw(results[arm]['class_shares'][x])}" for arm in ARMS]
        say(f"    {x:<7}{cells[0]:<36}{cells[1]}")
    say("")

    # 3 ------------------------------------------------------------------------
    rule("-")
    say("  3. THE FINAL MODES AGAINST ANKUR'S LABELS (weighted; one annotator)")
    rule("-")
    for line in (
            "    A report: no criterion and no refit (section 7). precision = P(Ankur's",
            "    letter is the mode's letter | the mode); recall = P(the mode | that letter).",
            "    For locked_in, I and X count as false positives; echo and degenerate are",
            "    scored against X. 'answers' = the frame's answers in that mode."):
        say(line)
    for arm in ARMS:
        res = results[arm]
        say("")
        say(f"    {ARM_NAME[arm]}")
        say(f"      {'mode':<22}{'letter':<7}{'answers':>8}   {'precision':<30}{'recall'}")
        rows = [(m, res["modes"][m]) for m in MODES] + [("echo + degenerate", res["gate1"])]
        for m, row in rows:
            p, r = row["precision"], row["recall"]
            say(f"      {m:<22}{row['letter']:<7}{row['frame']:>8,}   "
                f"{fmt_rate(p) + '  ' + str(p['num']) + '/' + str(p['den']):<30}"
                f"{fmt_rate(r)}  {r['num']}/{r['den']}")
            _undefined(p, f"{m} precision")
            _undefined(r, f"{m} recall")
        say("      (the 'echo + degenerate' row, gate 1's two modes together, is added")
        say("      information, not a row of section 6.3)")
        say("")
        say("      information: estimated answers of the frame, mode by Ankur's label (raw")
        say("      items in brackets)")
        say(f"      {'mode':<16}" + "".join(f"{x:>14}" for x in LABELS))
        for m in MODES:
            cells = [f"{res['confusion'][m][x]['weighted']:,.0f} ({res['confusion'][m][x]['raw']})"
                     for x in LABELS]
            say(f"      {m:<16}" + "".join(f"{c:>14}" for c in cells))
    say("")

    # 4 ------------------------------------------------------------------------
    rule("-")
    say("  4. GATE 2 AGAIN, beside 23d-2 (weighted; one annotator)")
    rule("-")
    for line in (
            "    A fire = 18f's gold_ever: the gold held in some round and absent from the",
            "    final answer (matcher M3). 23d-2's audit A used another sample (the LLaDA",
            "    pilot's labelled items; Dream's scored Phase C items), the certified",
            "    consensus and other weights: the two describe different frames."):
        say(line)
    names = dict(precision_lic="precision (L/I/C)", precision_all="precision (all)",
                 recall="recall", share_hand="share, hand (I)", share_gate="share, gate (fires)")
    for arm in ARMS:
        g, ref, raw = results[arm]["gate2"], GATE23D2[arm], results[arm]["gate2_raw"]
        say("")
        say(f"    {ARM_NAME[arm]:<24}{'23g (Ankur alone)':<36}{'23d-2'}")
        for k in GATE2_RATES:
            e = g[k]
            if k.startswith("share"):
                mine = f"{fmt_pct(e)}  {fmt_raw(e)}"
                theirs = f"{100 * ref[k]:5.1f}%"
            else:
                mine = f"{fmt_rate(e)}  {fmt_raw(e)}"
                pt, lo, hi = ref[k]
                theirs = f"{pt:.3f} [{lo:.3f}, {hi:.3f}]"
            say(f"      {names[k]:<22}{mine:<36}{theirs}")
        say(f"      raw: I items {raw['I']}; fires on I {raw['fire_I']}, on L or C "
            f"{raw['fire_LC']}, on X {raw['fire_X']}")
    say("")

    # 5 ------------------------------------------------------------------------
    rule("-")
    say("  5. THE FLAGS AGAINST ANKUR'S MARKS (one annotator; no agreement on the marks)")
    rule("-")
    say("    Measured patterns, not validated categories (section 7 and G4).")
    say("")
    say("    F-s against F (S1, taken whole: a count, with no sampling interval)")
    for arm in ARMS:
        fs = results[arm]["flags"]["F-s"]
        say(f"      {ARM_NAME[arm]:<6} F on {fs['F']} of {fs['n']} F-s answers; their labels "
            + ", ".join(f"{x} {fs['labels'][x]}" for x in LABELS))
    say("      without the items whose qid is in 23f's reports: "
        + "; ".join(f"{ARM_NAME[arm]} F on {results[arm]['flags']['F-s']['F_unprinted']} of "
                    f"{results[arm]['flags']['F-s']['n_unprinted']}" for arm in ARMS))
    for a in ARMS:
        n = sum(i["arm"] == a for i in o1_info)
        if n:
            say(f"      {ARM_NAME[a]}: {n} more F-s answer{' was' if n == 1 else 's were'} on "
                f"23d's worksheet; O1 removed {'it' if n == 1 else 'them'} (see 7).")
    for flag, mark, text in (("F-w", "F", "the F-w answers Ankur marked F"),
                             ("Chimera", "B", "the Chimera answers Ankur marked B")):
        say("")
        say(f"    {flag} (A1) against {mark}: the weighted share of {text}")
        for arm in ARMS:
            f = results[arm]["flags"][flag]
            conf = " + ".join(DS_NAME[ds] for ds in CONFIRMATORY[arm])
            rows = [(f"{conf}, confirmatory", f["confirmatory"])]
            if "exploration" in f:
                rows.append((f"{DS_NAME[EXPLORATION[1]]}, exploration (sensitivity)",
                             f["exploration"]))
            rows.append(("confirmatory, without 23f's printed items", f["unprinted"]))
            for i, (label, e) in enumerate(rows):
                say(f"      {ARM_NAME[arm] if i == 0 else '':<7}{label:<45}"
                    f"{fmt_rate(e)}  {fmt_raw(e)}")
            say(f"      {'':<7}flagged confirmatory items by stratum: "
                + ", ".join(f"{s} {f['strata'][s]}" for s in STRATA))
    say("")
    say_wrapped("Without 23f's printed items: "
                + "; ".join(f"{ARM_NAME[arm]} keeps {results[arm]['unprinted']['items']} of "
                            f"{results[arm]['raw']['items']} items" for arm in ARMS)
                + ". Each stratum's weight is recomputed as N / (the items it keeps).")
    for arm in ARMS:
        missing = results[arm]["unprinted"]["missing"]
        if missing:
            sizes = [results[arm]["strata"][s]["N"] for s in missing]
            strata = ", ".join(f"{s} ({n:,} answer{'' if n == 1 else 's'})"
                               for s, n in zip(missing, sizes))
            say_wrapped(f"{ARM_NAME[arm]}: {strata} {'keeps' if len(missing) == 1 else 'keep'} "
                        f"no item, so those answers are not represented in these rows.")
    say("")

    # 6 ------------------------------------------------------------------------
    rule("-")
    say("  6. MARK PREVALENCE among each arm's wrong answers (weighted; one annotator)")
    rule("-")
    say("    Among each flag's unflagged answers: a recall-type figure, descriptive only.")
    prev_rows = (("F_all", "F, all wrong answers"), ("B_all", "B, all wrong answers"),
                 ("F_not_fs", "F, answers not flagged F-s"),
                 ("F_not_fw", "F, answers not flagged F-w"),
                 ("B_not_chimera", "B, answers not flagged Chimera"))
    for arm in ARMS:
        for i, (k, label) in enumerate(prev_rows):
            e = results[arm]["prevalence"][k]
            say(f"    {ARM_NAME[arm] if i == 0 else '':<7}{label:<34}{fmt_pct(e)}  {fmt_raw(e)}")
    say("")

    # 7 ------------------------------------------------------------------------
    rule("-")
    say("  7. INFORMATION: F-S ANSWERS THAT RULE O1 TOOK OFF THE SHEETS")
    rule("-")
    if not o1_info:
        say("    None: no F-s answer was on 23d's worksheets.")
    for info in o1_info:
        where = (f"item {info['item_23d']} of 23d's {ARM_NAME[info['arm']]} worksheet"
                 if info["item_23d"] else f"on 23d's {ARM_NAME[info['arm']]} worksheet")
        dataset = DS_NAME.get(info["dataset"], info["dataset"])
        say_wrapped(f"{ARM_NAME[info['arm']]}: an F-s answer ({dataset}) was {where}, so O1 "
                    f"removed it before the draw.")
        if info["consensus_23d"] is None:
            say("      23d's human-consensus table is "
                + ("on the Volume but does not list it." if human_present
                   else "not on the Volume, so its 23d labels are not shown."))
        else:
            say(f"      23d's labels: Ankur {info['ankur_23d'] or '-'}, the labmate "
                f"{info['labmate_23d'] or '-'}, the human consensus "
                f"{info['consensus_23d'] or '-'} ({info['source_23d']}).")
        say("      23d had no F mark, so it is not part of F-s's count.")
    say("")

    # 8 ------------------------------------------------------------------------
    rule("-")
    say("  8. WHAT MAY BE CLAIMED (section 7, as amended by G4)")
    rule("-")
    for line in (
            "    - Every number above rests on one annotator (Ankur), with no agreement",
            "      measured on this sample. The label definitions' reliability is 23d's",
            f"      kappa(Ankur, labmate): {KAPPA_23D['llada']:.3f} (LLaDA), "
            f"{KAPPA_23D['dream']:.3f} (Dream). The marks have none.",
            "    - Frozen (F-s): not claimable as a validated category (23f's count gate",
            "      failed). Its count against the F mark is a measured pattern.",
            "    - F-w and Chimera: not claimable, since their marks have no kappa (G4).",
            "      Both are measured patterns: \"one annotator, no agreement measured\".",
            "    - The modes: every precision and recall is a report, with no criterion and",
            "      no refit. Phase F's certified table does not change.",
            "    - 23h's S8 uses these labels with the same caveat; 23d's human consensus",
            "      (two annotators) stays the two-annotator reference."):
        say(line)
    say("")


# ===========================================================================
#  BUILD
# ===========================================================================
def labels_bytes(items: Dict[str, List[dict]]) -> bytes:
    """Ankur's labels, one row per sheet item in the key's order, with the
    item's design and the classifier's view of it: 23h's S8 input."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=LABEL_FIELDS, lineterminator="\n")
    writer.writeheader()
    for arm in ARMS:
        for it in items[arm]:
            writer.writerow(dict(
                sheet=it["sheet"], item=it["item"], arm=it["arm"], dataset=it["dataset"],
                qid=it["qid"], stratum=it["stratum"], stratum_size=it["N"], stratum_drawn=it["k"],
                weight=it["weight"], in_23f_reports=it["printed"], annotator=ANNOTATOR,
                label=it["label"],
                marks=it["marks"], mark_F=it["F"], mark_B=it["B"], note=it["note"],
                mode=it["mode"], mode_letter=MODE_LABEL[it["mode"]], gold_ever=it["gold_ever"],
                frozen=it["frozen"], weak_frozen=it["weak_frozen"], chimera=it["chimera"],
                confirmatory=it["confirmatory"]))
    return buf.getvalue().encode("utf-8")


def build(ctx: Ctx) -> int:
    _lines.clear()
    t0 = time.time()
    rule()
    say(f"  TRIAGE - Step {STEP}: Ankur's labels and the weighted estimates (one annotator)")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    rule()
    say("")
    say(f"  Pre-registration: {PREREG}, sections 6.3 and 7, as")
    say(f"  amended by section 9 - {AMENDMENT}. The labels were")
    say("  sealed on 2026-10-24 (two sha256 in claude/phase-f2-progress.md) before this")
    say("  script existed. This is 23g's only run after the seal.")
    say("")

    ok1, st = lock1(ctx)
    if not ok1:
        return stop(ctx, "LOCK 1")
    ok2, lab = lock2(ctx, st)
    if not ok2:
        return stop(ctx, "LOCK 2")
    ok3, info3 = lock3()
    if not ok3:
        return stop(ctx, "LOCK 3")

    items, frames = lab["items"], lab["frames"]
    results = analyse(ctx, items, frames)
    o1_info = o1_removed_fs({arm: frames[arm]["o1_fs"] for arm in ARMS}, st["keys23d"],
                            st["human"])
    report_estimates(ctx, results, frames, o1_info, st["human"] is not None)

    # --- written once ---------------------------------------------------------
    result = dict(
        step=STEP, preregistration=PREREG, amendment=AMENDMENT,
        annotator="Ankur alone: one annotator, no agreement measured on this sample",
        script_content_sha256=content_sha(Path(__file__)),
        python=platform.python_version(), numpy=np.__version__,
        bootstrap=dict(draws=ctx.draws, seed=BOOT_SEED,
                       method=("items resampled with replacement within their stratum; "
                               "numpy default_rng(seed), strata in sorted order; every "
                               "estimate of an arm reads the same draws"),
                       census="a stratum with k = N (taken whole) is held fixed",
                       interval="percentile 2.5 / 97.5 over the draws with a non-empty domain"),
        inputs=st["inputs"], frames=frames, estimates=results, gate2_23d2=GATE23D2,
        kappa_23d=KAPPA_23D, o1_removed_fs=o1_info, lock3=info3, claims=CLAIMS)
    labels_b = labels_bytes(items)
    json_b = (json.dumps(result, indent=1, sort_keys=True) + "\n").encode("utf-8")
    files = {ctx.p(OUT_LABELS): labels_b, ctx.p(OUT_JSON): json_b}
    rule("-")
    say("  WRITTEN - once: a rerun must reproduce every byte, and never replaces one")
    rule("-")
    problems, status = st["g1"].write_once(files)
    for path in files:
        say(f"    {status.get(path, 'not written'):<11} {freeze.rel(path, ctx.root)}")
    for line in problems:
        say(f"      {line}")
    if problems:
        say("    FAIL")
        say("")
        say("  Nothing was replaced. Results already written are never overwritten: find")
        say("  what changed before running again.")
        return stop(ctx, "WRITING")
    say(f"    {'step23g_ankur_labels.csv':<28} {len(labels_b):>9,} bytes  sha256 "
        f"{sha256_bytes(labels_b)}")
    say(f"    {'step23g_estimates.json':<28} {len(json_b):>9,} bytes  sha256 "
        f"{sha256_bytes(json_b)}")
    say("")
    rule()
    say(f"  STEP 23g-2 COMPLETE ({(time.time() - t0) / 60:.1f} min). With it, step 23g is "
        "complete.")
    say("")
    say("  Fetch this report; 23h reads the labels CSV and the JSON from the Volume.")
    say("      modal volume get triage-outputs step23g_estimates.txt "
        "outputs\\step23g_estimates.txt")
    rule()
    return finish(ctx, 0)


# ===========================================================================
#  Regression tests:  python scripts/step23g_estimates.py --test
# ===========================================================================
# The synthetic repo is 23g-1's own: 23f's four synthetic cells, with 23f run 1
# and run 2 run on them, and 23d's sheets and keys. 23g-1 is then run on it
# for real, with its scaled-down allocation (13 items per sheet), and Ankur's
# two answer sheets are filled in from these letters and marks (item n takes
# the n-th entry). The notes test the CSV's quoting.
TEST_ANSWERS = {
    "A": ("LICXLLCIXCLIC", ("", "F", "", "B", "F", "", "FB", "", "", "B", "F", "", "")),
    "B": ("CXILLICXCLIIL", ("B", "", "FB", "", "FB", "F", "", "B", "F", "F", "", "B", "F")),
}
TEST_NOTES = {("A", 4): 'two answers, "Paris" or "Lyon"', ("B", 9): "hard to read"}
STALE = "an older version\n"                       # a file already on disk


def _quiet(fn, *args, **kwargs):
    """Run fn with stdout captured: (its return value, the report lines, stdout)."""
    import contextlib
    _lines.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = fn(*args, **kwargs)
    return code, list(_lines), buf.getvalue()


def _fill_answers(g1, code: str, n_items: int) -> str:
    """Ankur's answer sheet `code`, filled in from TEST_ANSWERS and TEST_NOTES."""
    body = g1.answer_template(code, "ankur", n_items)
    letters, marks = TEST_ANSWERS[code]
    for n in range(1, n_items + 1):
        filled = (f"{n:03d} [{letters[n - 1]}]  marks [{marks[n - 1]}]  note: "
                  f"{TEST_NOTES.get((code, n), '')}").rstrip()
        body = body.replace(f"{n:03d} [ ]  marks [ ]  note:", filled, 1)
    return body


def _ctx_for(root: Path, g1) -> Ctx:
    """A Ctx for a synthetic repo, pinned to the key, worksheets and answer
    sheets now on its disk (the synthetic 'seal')."""
    return Ctx(root=root, manifest=root / "outputs" / "tables" / freeze.MANIFEST_NAME,
               key_sha256=sha256_of(root / IN_KEY) or "",
               sheet_sha256={c: sha256_of(root / IN_PACKET / SHEET_FILE[c]) or ""
                             for c in SHEET_CODES},
               sealed={c: sha256_of(root / SEALED[c]["path"]) or "" for c in SHEET_CODES},
               alloc=tuple(g1.TEST_ALLOC), per_arm=g1.TEST_PER_ARM)


def _repin_draw(root: Path) -> None:
    """Make 23g-1's draw record agree with the key, the worksheets and 23f's
    files now on disk, so that a test reaches the LOCK after LOCK 1."""
    draw = json.loads((root / IN_DRAW).read_text(encoding="utf-8"))
    draw["key"]["sha256"] = sha256_of(root / IN_KEY)
    for rel in (IN_COUNTS, IN_COUNTS_REPORT, IN_EXPLORE_REPORT):
        draw["inputs"][rel] = sha256_of(root / rel)
    for c in SHEET_CODES:
        draw["packet"][SHEET_FILE[c]] = sha256_of(root / IN_PACKET / SHEET_FILE[c])
    (root / IN_DRAW).write_text(json.dumps(draw, indent=1, sort_keys=True) + "\n",
                                encoding="utf-8")


def _independent_rows(root: Path) -> List[dict]:
    """Every item rebuilt from the inputs alone - the key, TEST_ANSWERS, 23f's
    table and 18f's - without this script's parser, LOCKs or items."""
    t23 = {(r["arm"], r["dataset"], r["qid"]): r for r in read_csv(root / IN_COUNTS)}
    t18 = {(r["arm"], r["dataset"], r["qid"]): r for r in read_csv(root / IN_MODES)}
    rows = []
    for r in read_csv(root / IN_KEY):
        ident = (r["arm"], r["dataset"], r["qid"])
        letters, marks = TEST_ANSWERS[r["sheet"]]
        n = int(r["item"])
        rows.append(dict(sheet=r["sheet"], item=n, arm=r["arm"], dataset=r["dataset"],
                         qid=r["qid"], stratum=r["stratum"], N=int(r["stratum_size"]),
                         label=letters[n - 1], marks=marks[n - 1],
                         note=TEST_NOTES.get((r["sheet"], n), ""), mode=t18[ident]["mode"],
                         gold_ever=t18[ident]["gold_ever"] == "True",
                         frozen=t23[ident]["frozen"],
                         weak_frozen=t23[ident]["weak_frozen"] == "True",
                         chimera=t23[ident]["chimera"] == "True",
                         printed=r["in_23f_reports"] == "True", weight=r["weight"]))
    return rows


def _specs(arm: str) -> List[Tuple[Tuple[str, ...], str, Callable, Callable]]:
    """(where the estimate sits in the JSON, which items it reads, y, z) for every
    ratio estimate of section 6.3, written out from the pre-registration."""
    out: List[Tuple[Tuple[str, ...], str, Callable, Callable]] = []
    every = (lambda r: True)
    for x in LABELS:
        out.append((("class_shares", x), "all", lambda r, x=x: r["label"] == x, every))
    for m in MODES:
        let = MODE_LABEL[m]
        out.append((("modes", m, "precision"), "all", lambda r, let=let: r["label"] == let,
                    lambda r, m=m: r["mode"] == m))
        out.append((("modes", m, "recall"), "all", lambda r, m=m: r["mode"] == m,
                    lambda r, let=let: r["label"] == let))
    out.append((("gate1", "precision"), "all", lambda r: r["label"] == "X",
                lambda r: r["mode"] in ("echo", "degenerate")))
    out.append((("gate1", "recall"), "all", lambda r: r["mode"] in ("echo", "degenerate"),
                lambda r: r["label"] == "X"))
    out += [(("gate2", "precision_lic"), "all", lambda r: r["label"] == "I",
             lambda r: r["gold_ever"] and r["label"] in ("L", "I", "C")),
            (("gate2", "precision_all"), "all", lambda r: r["label"] == "I",
             lambda r: r["gold_ever"]),
            (("gate2", "recall"), "all", lambda r: r["gold_ever"], lambda r: r["label"] == "I"),
            (("gate2", "share_hand"), "all", lambda r: r["label"] == "I", every),
            (("gate2", "share_gate"), "all", lambda r: r["gold_ever"], every)]
    conf = ("hotpotqa",) if arm == "llada" else ("triviaqa", "hotpotqa")
    for flag, col, mark in (("F-w", "weak_frozen", "F"), ("Chimera", "chimera", "B")):
        y = (lambda r, mark=mark: mark in r["marks"])
        out.append((("flags", flag, "confirmatory"), "all", y,
                    lambda r, col=col: r[col] and r["dataset"] in conf))
        out.append((("flags", flag, "unprinted"), "unprinted", y,
                    lambda r, col=col: r[col] and r["dataset"] in conf))
        if arm == "llada":
            out.append((("flags", flag, "exploration"), "all", y,
                        lambda r, col=col: r[col] and r["dataset"] == "triviaqa"))
    out += [(("prevalence", "F_all"), "all", lambda r: "F" in r["marks"], every),
            (("prevalence", "B_all"), "all", lambda r: "B" in r["marks"], every),
            (("prevalence", "F_not_fs"), "all", lambda r: "F" in r["marks"],
             lambda r: r["frozen"] != "frozen"),
            (("prevalence", "F_not_fw"), "all", lambda r: "F" in r["marks"],
             lambda r: not r["weak_frozen"]),
            (("prevalence", "B_not_chimera"), "all", lambda r: "B" in r["marks"],
             lambda r: not r["chimera"])]
    return out


def _expected(rows: List[dict], y: Callable, z: Callable, draws: int) -> dict:
    """One estimate computed independently: weights N / k over `rows` (k = the
    items each stratum holds in `rows`), and a stratified bootstrap written out
    with plain indexing (a stratum with k = N held fixed)."""
    k = Counter(r["stratum"] for r in rows)
    w = {s: rows_n / k[s] for s, rows_n in {r["stratum"]: r["N"] for r in rows}.items()}
    num = sum(w[r["stratum"]] for r in rows if y(r) and z(r))
    den = sum(w[r["stratum"]] for r in rows if z(r))
    rng = np.random.default_rng(BOOT_SEED)
    bnum, bden = np.zeros(draws), np.zeros(draws)
    for s in sorted(k):
        members = [r for r in rows if r["stratum"] == s]
        yz = np.array([float(bool(y(r) and z(r))) for r in members])
        zz = np.array([float(bool(z(r))) for r in members])
        if len(members) == members[0]["N"]:
            bnum += w[s] * yz.sum()
            bden += w[s] * zz.sum()
        else:
            idx = rng.integers(0, len(members), size=(draws, len(members)))
            bnum += w[s] * yz[idx].sum(axis=1)
            bden += w[s] * zz[idx].sum(axis=1)
    vals = bnum[bden > 0] / bden[bden > 0]
    lo, hi = (float(v) for v in np.percentile(vals, [2.5, 97.5])) if vals.size else (None, None)
    return dict(point=num / den if den > 0 else None, lo=lo, hi=hi,
                undefined=int(draws - vals.size),
                num=sum(1 for r in rows if y(r) and z(r)), den=sum(1 for r in rows if z(r)))


def _same(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-12)


def _test() -> int:
    ok = True

    def check(name: str, good, detail: str = "") -> None:
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {'PASS' if good else 'FAIL'}  {name}"
              + (f"   [{detail}]" if detail and not good else ""))

    print("Step 23g-2 - regression tests")
    print("")
    print("  LOCK 3's known answers (the run repeats them):")
    for name, good in known_answers():
        check(name, good)
    print("")
    print("  The scripts the fixture runs, as shipped:")
    got = content_sha(REPO / SCRIPT_23G1)
    check(f"{SCRIPT_23G1} is the script that drew the sample", got == PINNED_23G1,
          f"content sha256 {(got or 'missing')[:12]}, pinned {PINNED_23G1[:12]}")
    if got != PINNED_23G1:
        print("")
        print("  The tests run 23g-1 itself on a synthetic repo; nothing else was tested.")
        return 1
    g1 = load_script(REPO / SCRIPT_23G1, "g1")
    shipped = True
    for rel, want in g1.PINNED.items():
        got = content_sha(REPO / rel)
        shipped = shipped and got == want
        check(f"{rel} is the shipped version (23g-1 imports it)", got == want,
              f"content sha256 {(got or 'missing')[:12]}, pinned {want[:12]}")
    if not shipped:
        return 1
    check("the seal pinned here: two sheets, 23g-1's ids and file names for Ankur",
          all(SEALED[c]["sheet_id"] == g1.answer_id(c, "ankur")
              and Path(SEALED[c]["path"]).name == g1.answer_name(c, "ankur")
              and re.fullmatch(r"[0-9a-f]{64}", SEALED[c]["sha256"]) for c in SHEET_CODES)
          and SEALED["A"]["sha256"] != SEALED["B"]["sha256"])
    m23f = load_script(REPO / g1.SCRIPT_23F, "s23f")

    work = tempfile.TemporaryDirectory()
    base = Path(work.name) / "base"
    print("")
    print("  A synthetic repo: 23g-1 run for real on 23f's synthetic cells (13 items per")
    print("  sheet); Ankur's two answer sheets filled in:")
    t0 = time.time()
    g1ctx = g1._synthetic_repo(base, m23f)
    shutil.copyfile(REPO / SCRIPT_23G1, base / SCRIPT_23G1)
    code, _l, out = g1._quiet(g1.build, g1ctx)
    check("23g-1 passes on the synthetic repo and writes its key, draw record and packet",
          code == 0, next((ln for ln in out.splitlines() if "FAIL" in ln), ""))
    if code != 0:
        return 1
    for c in SHEET_CODES:
        path = base / SEALED[c]["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_fill_answers(g1, c, g1.TEST_PER_ARM), encoding="utf-8")
    all_qids = sorted({r["qid"] for r in read_csv(base / IN_COUNTS)})
    rows = _independent_rows(base)

    clean = Path(work.name) / "clean"
    shutil.copytree(base, clean)
    cctx = _ctx_for(clean, g1)
    code, lines, _out = _quiet(build, cctx)
    report = "\n".join(lines)
    check("a clean synthetic run passes every LOCK and writes both outputs",
          code == 0 and "STEP 23g-2 COMPLETE" in report and cctx.p(OUT_LABELS).is_file()
          and cctx.p(OUT_JSON).is_file(), next((ln for ln in lines if "FAIL" in ln), ""))
    if code == 0:
        labels = read_csv(cctx.p(OUT_LABELS))
        data = json.loads(cctx.p(OUT_JSON).read_text(encoding="utf-8"))
        want_rows = [dict(sheet=r["sheet"], item=str(r["item"]), arm=r["arm"],
                          dataset=r["dataset"], qid=r["qid"], stratum=r["stratum"],
                          annotator="ankur", label=r["label"], marks=r["marks"],
                          mark_F=str("F" in r["marks"]),
                          mark_B=str("B" in r["marks"]), note=r["note"], mode=r["mode"],
                          mode_letter=MODE_LABEL[r["mode"]], gold_ever=str(r["gold_ever"]),
                          frozen=r["frozen"], weak_frozen=str(r["weak_frozen"]),
                          chimera=str(r["chimera"]), in_23f_reports=str(r["printed"]),
                          weight=r["weight"],
                          confirmatory=str(r["dataset"] in CONFIRMATORY[r["arm"]]))
                     for r in rows]
        check("the labels CSV: one row per item in the key's order, Ankur's letter, marks and "
              "note, the key's design, 18f's mode and gold_ever, 23f's flags",
              csv_header(cctx.p(OUT_LABELS)) == LABEL_FIELDS and len(labels) == len(rows) == 26
              and all({k: lab[k] for k in w} == w for lab, w in zip(labels, want_rows)))
        check("a note with a comma and quotes survives the CSV",
              any(lab["note"] == 'two answers, "Paris" or "Lyon"' for lab in labels))
        # every ratio estimate against the independent computation
        bad: List[str] = []
        n_est = 0
        for arm in ARMS:
            mine = [r for r in rows if r["arm"] == arm]
            subsets = {"all": mine, "unprinted": [r for r in mine if not r["printed"]]}
            for where, subset, y, z in _specs(arm):
                got = data["estimates"][arm]
                for key in where:
                    got = got[key]
                want = _expected(subsets[subset], y, z, cctx.draws)
                n_est += 1
                if not (all(_same(got[k], want[k]) for k in ("point", "lo", "hi"))
                        and all(got[k] == want[k] for k in ("num", "den", "undefined"))):
                    bad.append(f"{arm} {'/'.join(where)}: {got} vs {want}")
        check(f"every ratio estimate - point, interval, raw counts - equals an independent "
              f"computation ({n_est} estimates)", not bad and n_est == 62, "; ".join(bad[:2]))
        check("an empty domain (LLaDA has no confirmatory Chimera item here) is n/a, not 0",
              data["estimates"]["llada"]["flags"]["Chimera"]["confirmatory"]["point"] is None
              and data["estimates"]["llada"]["flags"]["Chimera"]["confirmatory"]["den"] == 0
              and "n/a" in report)
        conf_ok = True
        for arm in ARMS:
            mine = [r for r in rows if r["arm"] == arm]
            got = data["estimates"][arm]["confusion"]
            k = Counter(r["stratum"] for r in mine)
            for m in MODES:
                for x in LABELS:
                    cell = [r for r in mine if r["mode"] == m and r["label"] == x]
                    want = sum(r["N"] / k[r["stratum"]] for r in cell)
                    conf_ok = conf_ok and _same(got[m][x]["weighted"], want) \
                        and got[m][x]["raw"] == len(cell)
        check("the weighted confusion (modes by Ankur's labels) equals the hand sum", conf_ok)
        fs_ok = True
        for arm in ARMS:
            s1 = [r for r in rows if r["arm"] == arm and r["stratum"] == "S1"]
            fs = data["estimates"][arm]["flags"]["F-s"]
            fs_ok = fs_ok and (fs["n"], fs["F"], fs["n_unprinted"], fs["F_unprinted"]) == (
                len(s1), sum("F" in r["marks"] for r in s1), sum(not r["printed"] for r in s1),
                sum("F" in r["marks"] and not r["printed"] for r in s1)) \
                and fs["labels"] == {x: sum(r["label"] == x for r in s1) for x in LABELS}
        check("F-s: the F marks counted over S1, taken whole (k of n), and without the "
              "printed items", fs_ok)
        raw_ok, frame_ok = True, True
        t23 = read_csv(clean / IN_COUNTS)
        for arm in ARMS:
            mine = [r for r in rows if r["arm"] == arm]
            raw = data["estimates"][arm]["raw"]
            raw_ok = raw_ok and raw["labels"] == {x: sum(r["label"] == x for r in mine)
                                                  for x in LABELS} \
                and (raw["F"], raw["B"], raw["FB"], raw["notes"]) == (
                    sum("F" in r["marks"] for r in mine), sum("B" in r["marks"] for r in mine),
                    sum(r["marks"] == "FB" for r in mine), sum(bool(r["note"]) for r in mine)) \
                and all(raw["by_stratum"][s]["n"] == sum(r["stratum"] == s for r in mine)
                        and raw["by_stratum"][s]["F"]
                        == sum(r["stratum"] == s and "F" in r["marks"] for r in mine)
                        for s in STRATA)
            on_23d = {(r["dataset"], r["qid"]) for r in read_csv(clean / O1_KEY[arm])}
            frame = [r for r in t23 if r["arm"] == arm and r["correct"] == "False"
                     and (r["dataset"], r["qid"]) not in on_23d]
            frame_ok = frame_ok and data["frames"][arm]["modes"] == dict(
                Counter(r["mode"] for r in frame)) and data["frames"][arm]["frame"] == len(frame) \
                and data["estimates"][arm]["modes"]["locked_in"]["frame"] == sum(
                    r["mode"] == "locked_in" for r in frame)
        check("the raw counts: labels, marks and notes per arm and per stratum", raw_ok)
        check("the frame after O1: its size and its answers per mode", frame_ok)
        g2 = data["estimates"]["llada"]["gate2_raw"]
        mine = [r for r in rows if r["arm"] == "llada"]
        check("gate 2's raw counts: I items, fires on I, on L or C, on X",
              (g2["I"], g2["fire_I"], g2["fire_LC"], g2["fire_X"])
              == (sum(r["label"] == "I" for r in mine),
                  sum(r["gold_ever"] and r["label"] == "I" for r in mine),
                  sum(r["gold_ever"] and r["label"] in ("L", "C") for r in mine),
                  sum(r["gold_ever"] and r["label"] == "X" for r in mine)))
        strata = data["estimates"]["llada"]["strata"]
        check("S1 is taken whole on both arms and held fixed; every other stratum sampled",
              all([data["estimates"][arm]["strata"][s]["census"] for s in STRATA]
                  == [True, False, False, False, False] for arm in ARMS)
              and strata["S1"]["weight"] == 1.0)
        unp = data["estimates"]["llada"]["unprinted"]
        check("without the printed items: each stratum re-weighted, an emptied S1 reported as "
              "not represented",
              "S1" in unp["missing"] and "S1 (2 answers)" in report and "keep no item" in report
              and "draws had an empty domain" in report
              and unp["items"] == sum(1 for r in rows if r["arm"] == "llada" and not r["printed"]))
        check("the report: every estimate section says one annotator; section 8 the claims",
              all(t in report for t in (
                  "2. CLASS SHARES among each arm's wrong answers (weighted; one annotator)",
                  "3. THE FINAL MODES AGAINST ANKUR'S LABELS (weighted; one annotator)",
                  "4. GATE 2 AGAIN, beside 23d-2 (weighted; one annotator)",
                  "5. THE FLAGS AGAINST ANKUR'S MARKS (one annotator; no agreement on the marks)",
                  "6. MARK PREVALENCE among each arm's wrong answers (weighted; one annotator)",
                  "not claimable as a validated category", "no criterion and",
                  "None: no F-s answer was on 23d's worksheets.")))
        check("the report is aggregate: it names no qid",
              not g1.forbidden_in(report, [], all_qids))
        check("the JSON records the seal, the inputs, the bootstrap and the 23d-2 figures",
              data["inputs"][SEALED["A"]["path"]] == cctx.sealed["A"]
              and data["inputs"][SCRIPT_23G1 + " (content)"] == PINNED_23G1
              and data["inputs"][IN_KEY] == cctx.key_sha256 and data["bootstrap"]["draws"]
              == BOOT_DRAWS and data["bootstrap"]["seed"] == BOOT_SEED
              and data["gate2_23d2"]["llada"]["precision_lic"] == [0.558, 0.202, 1.0]
              and data["inputs"][IN_HUMAN_23D] is None and data["o1_removed_fs"] == [])
        before = {p: p.read_bytes() for p in (cctx.p(OUT_LABELS), cctx.p(OUT_JSON))}
        code2, lines2, _o = _quiet(build, cctx)
        check("a rerun passes and reproduces every byte, writing nothing new",
              code2 == 0 and all(p.read_bytes() == b for p, b in before.items())
              and sum(ln.strip().startswith("unchanged ") for ln in lines2) == 2
              and not any(ln.strip().startswith("written ") for ln in lines2))

    print("")
    print("  Each LOCK stops a broken input, and nothing is written:")
    cases = [0]

    def broken(name: str, edit: Callable[[Ctx], None], lock: str, repin: bool = False,
               refreeze: bool = False, stale: Sequence[str] = (), expect: str = "") -> None:
        """Copy the synthetic repo, break one thing, run the step: it must stop at
        `lock` and write neither output (a `stale` file found there stays as it
        was). With `repin`, the broken state is re-sealed first (the key, sheets
        and draw record pinned as they now are), so the test reaches LOCK 2."""
        cases[0] += 1
        root = Path(work.name) / f"case{cases[0]:02d}"
        shutil.copytree(base, root)
        c = _ctx_for(root, g1)
        edit(c)
        if refreeze:
            g1._write_manifest(g1._ctx_for(root, g1ctx), m23f)
        if repin:
            _repin_draw(root)
            c = _ctx_for(root, g1)
        code, lines, _out = _quiet(build, c)
        report = "\n".join(lines)
        stopped = (code == 1 and f"{lock} FAILED" in report
                   and (not expect or re.search(expect, report) is not None))
        kept = {c.p(rel) for rel in stale}
        nothing = (all(not p.exists() for p in (c.p(OUT_LABELS), c.p(OUT_JSON)) if p not in kept)
                   and all(p.read_text(encoding="utf-8") == STALE for p in kept))
        check(name, stopped and nothing,
              next((ln.strip() for ln in lines if "FAILED" in ln), "no stop"))

    def edit_text(rel: str, old: str, new: str) -> Callable[[Ctx], None]:
        def edit(c: Ctx) -> None:
            p = c.p(rel)
            text = p.read_text(encoding="utf-8")
            if old not in text:
                raise ValueError(f"{rel}: {old!r} not found")
            p.write_text(text.replace(old, new, 1), encoding="utf-8")
        return edit

    def edit_rows(rel: str, change: Callable[[List[dict]], None]) -> Callable[[Ctx], None]:
        def edit(c: Ctx) -> None:
            rows_ = read_csv(c.p(rel))
            change(rows_)
            with open(c.p(rel), "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows_[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows_)
        return edit

    def edit_draw(change: Callable[[dict], None]) -> Callable[[Ctx], None]:
        def edit(c: Ctx) -> None:
            draw = json.loads(c.p(IN_DRAW).read_text(encoding="utf-8"))
            change(draw)
            c.p(IN_DRAW).write_text(json.dumps(draw, indent=1, sort_keys=True) + "\n",
                                    encoding="utf-8")
        return edit

    sheet_a, sheet_b = SEALED["A"]["path"], SEALED["B"]["path"]
    broken("an answer sheet changed by one note after the seal stops at LOCK 1",
           edit_text(sheet_a, "note: two answers", "note: two  answers"), "LOCK 1",
           expect="NOT THE SEALED FILE")
    broken("an answer sheet not on the Volume stops at LOCK 1, with the upload command",
           lambda c: c.p(sheet_b).unlink(), "LOCK 1", expect="modal volume put triage-outputs")
    broken("an edited copy of 23g-1's script stops at LOCK 1",
           edit_text(SCRIPT_23G1, "PER_ARM = 120", "PER_ARM = 120  "), "LOCK 1",
           expect="NOT THE SCRIPT THAT DREW THE SAMPLE")
    broken("a changed key stops at LOCK 1", edit_text(IN_KEY, ",True\n", ",False\n"), "LOCK 1",
           expect="NOT 23g-1S KEY")
    broken("a draw record for another key stops at LOCK 1",
           edit_draw(lambda d: d["key"].update(sha256="0" * 64)), "LOCK 1",
           expect=r"step23g_draw\.json: written by that script.*: NO")
    broken("a draw record from another script stops at LOCK 1",
           edit_draw(lambda d: d.update(script_content_sha256="1" * 64)), "LOCK 1",
           expect=r"step23g_draw\.json: written by that script.*: NO")
    broken("a changed worksheet on the Volume stops at LOCK 1",
           edit_text(f"{IN_PACKET}/{SHEET_FILE['B']}", "ITEM 001", "ITEM 01 "), "LOCK 1",
           expect="DIFFERS FROM THE ONE HANDED OUT")

    def flip_unsampled(rows_: List[dict]) -> None:
        r = next(r for r in rows_ if r["correct"] == "True")
        r["n_content"] = (r["n_content"] or "0") + "1"
    broken("a step23f_counts.csv other than the one 23g-1 read stops at LOCK 1",
           edit_rows(IN_COUNTS, flip_unsampled), "LOCK 1",
           expect=r"step23f_counts\.csv: NOT THE FILE 23g-1 READ")
    broken("a 23f report other than the one 23g-1 read stops at LOCK 1",
           lambda c: c.p(IN_EXPLORE_REPORT).write_text(
               c.p(IN_EXPLORE_REPORT).read_text(encoding="utf-8") + "P.S.\n", encoding="utf-8"),
           "LOCK 1", expect=r"step23f_explore\.txt: NOT THE FILE 23g-1 READ")
    broken("step 18f's table changed after the freeze stops at LOCK 1",
           edit_text(IN_MODES, "hq_c1", "hq_c9"), "LOCK 1", expect="DIFFER FROM THE FREEZE")
    broken("a 23d key changed after the freeze stops at LOCK 1",
           edit_text(IN_DREAM_KEY, "pilot_010", "pilot_x10"), "LOCK 1",
           expect="DIFFER FROM THE FREEZE")
    broken("no freeze manifest stops at LOCK 1",
           lambda c: c.manifest.unlink(), "LOCK 1", expect="no freeze manifest")

    broken("an answer sheet with a letter missing (re-sealed) stops at LOCK 2",
           edit_text(sheet_a, "001 [L]", "001 [ ]"), "LOCK 2", repin=True,
           expect="item 001 has no letter")
    broken("an answer sheet with a mark other than F or B (re-sealed) stops at LOCK 2",
           edit_text(sheet_b, "002 [X]  marks []", "002 [X]  marks [Q]"), "LOCK 2", repin=True,
           expect="write F, B, FB or nothing")
    broken("an answer sheet with an item written twice (re-sealed) stops at LOCK 2",
           lambda c: c.p(sheet_a).write_text(c.p(sheet_a).read_text(encoding="utf-8")
                                             + "005 [C]  marks []  note:\n", encoding="utf-8"),
           "LOCK 2", repin=True, expect="item 005 appears twice")
    broken("sheet B's answers in sheet A's file (re-sealed) stops at LOCK 2",
           lambda c: c.p(sheet_a).write_bytes(c.p(sheet_b).read_bytes()), "LOCK 2", repin=True,
           expect=r"sheet-id 23g-B-dream-ankur \(should be 23g-A-llada-ankur\)")

    def swap_items(rows_: List[dict]) -> None:
        a, b = rows_[0], rows_[1]
        for k in ("dataset", "qid", "stratum", "stratum_size", "stratum_drawn", "weight",
                  "in_23f_reports"):
            a[k], b[k] = b[k], a[k]
    broken("a key with two items swapped (re-pinned) stops at LOCK 2: the draw disagrees",
           edit_rows(IN_KEY, swap_items), "LOCK 2", repin=True,
           expect=r"LLaDA  the re-run draw equals the key on 11 / 13 items")

    def renumber(rows_: List[dict]) -> None:
        rows_[0]["item"], rows_[1]["item"] = rows_[1]["item"], rows_[0]["item"]
    broken("a key whose item numbers are out of order (re-pinned) stops at LOCK 2",
           edit_rows(IN_KEY, renumber), "LOCK 2", repin=True,
           expect=r"the key: 26 rows; .*: NO")

    def bad_weight(rows_: List[dict]) -> None:
        rows_[0]["weight"] = rows_[0]["weight"] + "1"
    broken("a key weight that is not N / k (re-pinned) stops at LOCK 2",
           edit_rows(IN_KEY, bad_weight), "LOCK 2", repin=True, expect="weights N / k: NO")

    def unprint(rows_: List[dict]) -> None:
        r = next(r for r in rows_ if r["in_23f_reports"] == "True")
        r["in_23f_reports"] = "False"
    broken("a key that drops an item printed in 23f's reports (re-pinned) stops at LOCK 2",
           edit_rows(IN_KEY, unprint), "LOCK 2", repin=True,
           expect="equal to the key's marks: NO")
    broken("a draw record whose sizes differ (re-pinned) stops at LOCK 2",
           edit_draw(lambda d: d["arms"]["dream"].update(frame=d["arms"]["dream"]["frame"] + 1)),
           "LOCK 2", repin=True, expect="the draw record's sizes: NO")
    broken("a draw record with another allocation stops at LOCK 2",
           edit_draw(lambda d: d.update(allocation=[1, 1, 3, 2, 6])), "LOCK 2", repin=True,
           expect="NOT AS HERE")

    def chimera_on_s4(rows_: List[dict]) -> None:
        key = {(r["arm"], r["dataset"], r["qid"]) for r in read_csv(base / IN_KEY)
               if r["stratum"] == "S4"}
        r = next(r for r in rows_ if (r["arm"], r["dataset"], r["qid"]) in key)
        r["chimera"] = "True"
    broken("an item whose 23f flags give another stratum (re-pinned) stops at LOCK 2",
           edit_rows(IN_COUNTS, chimera_on_s4), "LOCK 2", repin=True,
           expect=r"give the item's stratum: 25 / 26")

    def correct_in_18f(rows_: List[dict]) -> None:
        r = next(r for r in rows_ if (r["arm"], r["dataset"], r["qid"])
                 == ("llada", "triviaqa", "tq_frozen"))
        r["correct"] = "True"
    broken("an item step 18f holds as correct (refrozen) stops at LOCK 2",
           edit_rows(IN_MODES, correct_in_18f), "LOCK 2", refreeze=True, repin=True,
           expect=r"step 18f: wrong, with 23f's mode .*: 25 / 26")
    def mode_in_18f(rows_: List[dict]) -> None:
        r = next(r for r in rows_ if (r["arm"], r["dataset"], r["qid"])
                 == ("dream", "triviaqa", "tq_weak"))
        r["mode"] = "inconsistent" if r["mode"] == "locked_in" else "locked_in"
    broken("an item whose 18f mode is not 23f's (refrozen) stops at LOCK 2",
           edit_rows(IN_MODES, mode_in_18f), "LOCK 2", refreeze=True, repin=True,
           expect=r"step 18f: wrong, with 23f's mode .*: 25 / 26")
    broken("a 23d key that changes rule O1 (refrozen) stops at LOCK 2: the draw disagrees",
           edit_text(IN_DREAM_KEY, "hq_weak", "pilot_x00"), "LOCK 2", refreeze=True, repin=True,
           expect=r"Dream  the re-run draw equals the key on (\d|1[0-2]) / 13 items")

    saved_letter = MODE_LABEL["echo"]
    MODE_LABEL["echo"] = "C"
    try:
        broken("echo scored against C stops at LOCK 3", lambda c: None, "LOCK 3",
               expect="FAIL  (the mode letters|the known answers could not run)")
    finally:
        MODE_LABEL["echo"] = saved_letter

    saved_totals = Design.totals

    def unweighted(self, columns):
        cols = np.asarray(columns, dtype=float).reshape(self.n, -1)
        point = cols.sum(axis=0)
        return point, np.tile(point, (self.draws, 1))
    Design.totals = unweighted
    try:
        broken("unweighted ratios stop at LOCK 3", lambda c: None, "LOCK 3",
               expect="FAIL  weights N / k")
    finally:
        Design.totals = saved_totals

    def older(rel: str) -> Callable[[Ctx], None]:
        def edit(c: Ctx) -> None:
            c.p(rel).parent.mkdir(parents=True, exist_ok=True)
            c.p(rel).write_text(STALE, encoding="utf-8")
        return edit
    for rel in (OUT_LABELS, OUT_JSON):
        broken(f"a different {Path(rel).name} already on disk is never replaced; nothing is "
               f"written", older(rel), "WRITING", stale=(rel,))
    print(f"  ({time.time() - t0:.0f} s on the synthetic repo)")
    work.cleanup()
    print("")
    print("  ALL TESTS PASSED" if ok else "  SOME TESTS FAILED")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 23g-2: Ankur's labels and the weighted "
                                             "estimates (one annotator)")
    ap.add_argument("--test", action="store_true", help="regression tests, no data")
    args = ap.parse_args(argv)
    if args.test:
        return _test()
    return build(Ctx(root=config.REPO_ROOT))


if __name__ == "__main__":
    sys.exit(main())
