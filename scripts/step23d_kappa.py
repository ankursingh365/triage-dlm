#!/usr/bin/env python3
"""
Step 23d, part 3 - kappa between Ankur and the labmate, then the human consensus
================================================================================

    python scripts/step23d_kappa.py --test                         laptop, no data,
                                                                   about 2 min
    modal run modal_app.py::run_cpu --script step23d_kappa.py      Modal, ~1 min
    python scripts/step23d_kappa.py --check-adjudication FILE      laptop, once the
                                                                   adjudication is done

CPU only, free. Reads the two sealed answer sheets, the reference label sets
23d-1 sealed, 23d-2's sampling design, five frozen tables and three step
scripts - every one checked by hash. No model, no trajectory, no detector score.

Why this step exists
--------------------
Guide question 8 and decision R4: in both earlier kappa rounds the second
annotator was Claude, LLM-assisted and the author of the classifier. 23d asks
a labmate to label the same 60 + 60 items blind. Everything this script
computes was fixed in claude/step23d-preregistration.md (sections 5-8) on
2026-10-05, before the labmate saw a worksheet. The two returned sheets were
sealed on 2026-10-16 (claude/phase-f2-progress.md), before this script existed.

Two runs of the same command
----------------------------
  Run 1  kappa(Ankur, labmate) per arm - the primary result and its gate - and
         every secondary figure of section 6; the list of disagreements; the
         adjudication sheet for Ankur and the labmate (written once).
  Run 2  once the filled adjudication sheet is on the Volume: the same command
         again. Everything of run 1, unchanged, plus the human consensus
         (Ankur + labmate) that 23g and 23h (S8) read. Nothing certified moves:
         not kappa, not a sealed sheet, not the consensus Phase F used.

THE LOCKS - nothing but this report is written unless LOCKs 1-4 pass
  LOCK 1  the seal: both answer sheets are byte for byte the sealed files
          (sha256 pinned below); five tables match the step-23c freeze;
          step18c_kappa.py is the certified script; 23d-1's and 23d-2's
          scripts are the shipped ones
  LOCK 2  the sheets: each parses with 23d-1's own parser (its sheet-id,
          60 / 60 letters, nothing malformed) and carries, item for item, the
          letters of the text Ankur pasted when the sheets came back
  LOCK 3  the comparison sets: step23d_reference_labels.json is what the
          certified code of 23d-1 and 18c gives, and reproduces kappa 0.882 at
          55 / 60 (LLaDA) and 0.797 at 51 / 60 (Dream); the hand evaluation
          holds the same consensus; 23d-2's sampling design agrees with the
          frozen tables
  LOCK 4  the statistics on cases with known answers: 18c's kappa functions,
          Fleiss' kappa, PABAK, the gate's readings, the weighted shares, the
          adjudication parser (17 cases)
  LOCK 5  (run 2) the filled adjudication sheet holds exactly run 1's
          disagreements, each with one agreed letter and one reason

OUTPUTS
  outputs/step23d_kappa.txt                                    this report
  outputs/tables/step23d_kappa.json                            every number
  outputs/step23d_adjudication/step23d_adjudication_sheet.txt  run 1, written once
  outputs/tables/step23d_human_consensus.csv                   run 2, written once
"""

from __future__ import annotations

import argparse
import codecs
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
try:
    from src import config
    from src import freeze
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Is src/freeze.py (step 23c) saved next to src/config.py?")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Pre-registered settings (claude/step23d-preregistration.md, section 6)
# ---------------------------------------------------------------------------
STEP = "23d-3"
PREREG = "claude/step23d-preregistration.md"
LABELS = ("L", "I", "C", "X")
N_ITEMS = 60
ARMS = ("llada", "dream")
ARM_NAME = {"llada": "LLaDA", "dream": "Dream"}
SHEET_OF = {"llada": "A", "dream": "B"}
KAPPA_GATE = 0.61               # required, per arm; the point estimate decides
KAPPA_TARGET = 0.80             # target, per arm
BOOT_DRAWS = 10_000             # percentile bootstrap over items
BOOT_SEED = 20260909
Z95 = 1.96                      # the analytic interval, as step 18c

# ---------------------------------------------------------------------------
#  THE SEAL - recorded in claude/phase-f2-progress.md on 2026-10-16, before
#  this script existed. sha256 of each file exactly as handed back (Ankur's
#  --check-return), its counts, and the letters of the text he pasted when the
#  sheets came back, item 1 to 60. Never edit: a different file is a different
#  sheet, and this script must stop on it.
# ---------------------------------------------------------------------------
SEALED = {
    "A": dict(path="outputs/step23d_returned/step23d_answers_A_llada.txt",
              sha256="466b066c1476e685c81c8c24a399c8eca1bd79f8743a13fcabf51015ef7fff87",
              counts={"L": 13, "I": 7, "C": 22, "X": 18},
              letters="ICCXCXXIXCXCXLCCCLCCILLILXCICLLCXXXXCLXCCCIXXLCCCLXLXIXCLXLC"),
    "B": dict(path="outputs/step23d_returned/step23d_answers_B_dream.txt",
              sha256="00162f1073fa97e4741e70282dd4e2afe412d891ba13c69be037cd22ecf4382f",
              counts={"L": 14, "I": 15, "C": 26, "X": 5},
              letters="LCCILILCXCCLICXCXIILLCILCCCLLLICICLXICIXLCCICCIICILCCCLCICCC"),
}

# ---------------------------------------------------------------------------
#  Inputs, relative to the repo root (outputs/ is the triage-outputs Volume)
# ---------------------------------------------------------------------------
IN_LLADA_KEY = "outputs/tables/step10c_answer_key.csv"
IN_DREAM_KEY = "outputs/tables/step18_dream_answer_key.csv"
IN_DREAM_CONSENSUS = "outputs/tables/step18c_consensus.csv"
IN_HAND_EVAL = "outputs/tables/step18f_hand_eval.csv"
IN_DREAM_MODES = "outputs/tables/step17d_dream_modes.csv"
FROZEN_INPUTS = (IN_LLADA_KEY, IN_DREAM_KEY, IN_DREAM_CONSENSUS, IN_HAND_EVAL, IN_DREAM_MODES)
IN_REF_JSON = "outputs/tables/step23d_reference_labels.json"     # 23d-1, sealed 2026-10-05
IN_AUDITS_JSON = "outputs/tables/step23d_audits.json"            # 23d-2, 2026-10-16

SCRIPT_18C = "scripts/step18c_kappa.py"          # certified: its sha256 is in the freeze
SCRIPT_23D1 = "scripts/step23d_packet.py"        # the parser, the reconstructions
SCRIPT_23D2 = "scripts/step23d_audits.py"        # 10c's strata, the stratified bootstrap
# sha256 of each script as shipped, with CRLF read as LF (a Windows copy may
# convert line endings; the code is the same).
PINNED_SCRIPTS = {
    SCRIPT_23D1: "66f7ff6fd7f88102fbb2406a13ffa1a332fdd29801787df7c8c83f2e908dfeda",
    SCRIPT_23D2: "e6bff8c092bd0b29f26a6bd2922791e63ce60fd2744e1e3c8197c796ec46581d",
}

OUT_REPORT = "outputs/step23d_kappa.txt"
OUT_JSON = "outputs/tables/step23d_kappa.json"
OUT_ADJ = "outputs/step23d_adjudication/step23d_adjudication_sheet.txt"
IN_ADJ_FILLED = "outputs/step23d_returned/step23d_adjudication_filled.txt"
OUT_HUMAN = "outputs/tables/step23d_human_consensus.csv"

# The four label sets, under the pre-registration's names.
WHO = {"ankur": "Ankur (A1)", "claude": "Claude (A2)", "labmate": "labmate (A3)",
       "consensus": "consensus"}
PAIRS = (("ankur", "labmate"),        # primary - the gate
         ("labmate", "consensus"),    # how Phase F's labels hold up for a new human
         ("labmate", "claude"),       # against Claude's blind first passes
         ("ankur", "claude"))         # the old rounds, recomputed (LLM-assisted)

_lines: List[str] = []


def say(text: str = "") -> None:
    text = text.rstrip()
    print(text, flush=True)
    _lines.append(text)


def rule(char: str = "=") -> None:
    say(char * 78)


@dataclass
class Ctx:
    """Every path and pin in one place, so --test can run the step on a
    synthetic repo with synthetic sheets."""
    root: Path
    manifest: Optional[Path] = None                  # None: freeze.MANIFEST_PATH
    sealed: Dict[str, dict] = field(
        default_factory=lambda: {c: dict(v) for c, v in SEALED.items()})
    pinned: Dict[str, str] = field(default_factory=lambda: dict(PINNED_SCRIPTS))

    def p(self, rel: str) -> Path:
        return self.root / rel


def finish(ctx: Ctx, code: int) -> int:
    path = ctx.p(OUT_REPORT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {path}")
    return code


def stop(ctx: Ctx, which: str, why: str = "") -> int:
    rule()
    say(f"  {which} FAILED. Nothing but this report is written" + (f" ({why})." if why else "."))
    rule()
    return finish(ctx, 1)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_sha(path: Path) -> Optional[str]:
    """sha256 of a script with CRLF read as LF; None if the file is missing."""
    if not path.is_file():
        return None
    return sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def read_csv(path: Path) -> List[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def counts(labels: Sequence[str]) -> Dict[str, int]:
    c = Counter(labels)
    return {l: c[l] for l in LABELS}


def write_once(path: Path, data: bytes) -> str:
    """Write unless an identical file exists; never replace a different one.
    Returns "written", "unchanged" or "conflict"."""
    if path.exists():
        return "unchanged" if path.read_bytes() == data else "conflict"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return "written" if path.read_bytes() == data else "conflict"


_IMPORTED: Dict[str, object] = {}


def load_script(path: Path, tag: str):
    """Import a step script as a module (never run it). sys.path is restored
    afterwards: every step script inserts its own repo root."""
    key = f"{tag}:{path}"
    if key in _IMPORTED:
        return _IMPORTED[key]
    name = f"_step23d3_{tag}_{len(_IMPORTED)}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module                       # a dataclass needs its module
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    _IMPORTED[key] = module
    return module


# ===========================================================================
#  Statistics. Cohen's kappa, its analytic SE and its bootstrap are step 18c's
#  certified functions (imported); what is added here is checked by LOCK 4.
# ===========================================================================
def pabak(po: float, k: int = len(LABELS)) -> float:
    """Prevalence- and bias-adjusted kappa for k labels: (k po - 1) / (k - 1)
    (Byrt, Bishop & Carlin 1993; the same as Brennan & Prediger's coefficient).
    With four labels chance agreement is 1/4. Step 18c printed 2 po - 1, the
    two-label form, which understates it for four labels."""
    return (k * po - 1.0) / (k - 1.0)


def fleiss_from_counts(table: Sequence[Sequence[int]]) -> Optional[float]:
    """Fleiss' kappa (Fleiss 1971) from an items x categories table of rater
    counts; every row sums to the same number of raters. None when chance
    agreement is 1 (every rating in one category)."""
    rows = [list(map(int, r)) for r in table]
    n = sum(rows[0])
    if n < 2 or any(sum(r) != n for r in rows):
        raise ValueError("every item needs the same number (>= 2) of ratings")
    big_n = len(rows)
    p_item = [(sum(x * x for x in r) - n) / (n * (n - 1)) for r in rows]
    p_bar = sum(p_item) / big_n
    p_cat = [sum(r[j] for r in rows) / (big_n * n) for j in range(len(rows[0]))]
    p_e = sum(x * x for x in p_cat)
    if abs(1.0 - p_e) < 1e-12:
        return None
    return (p_bar - p_e) / (1.0 - p_e)


def fleiss_kappa(ratings: Sequence[Sequence[str]]) -> Optional[float]:
    """Fleiss' kappa from rater label lists: ratings[r][i] is rater r's label of
    item i. With two raters it equals Scott's pi."""
    items = len(ratings[0])
    return fleiss_from_counts([[sum(1 for r in ratings if r[i] == l) for l in LABELS]
                               for i in range(items)])


def fleiss_bootstrap(ratings: Sequence[Sequence[str]], draws: int = BOOT_DRAWS,
                     seed: int = BOOT_SEED):
    """Percentile 95% interval over items, as 18c's kappa_bootstrap: (lo, hi,
    undefined draws)."""
    rng = random.Random(seed)
    n = len(ratings[0])
    out, skipped = [], 0
    for _ in range(draws):
        idx = [rng.randrange(n) for _ in range(n)]
        k = fleiss_kappa([[r[i] for i in idx] for r in ratings])
        if k is None:
            skipped += 1
        else:
            out.append(k)
    out.sort()
    if not out:
        return None, None, skipped
    return out[int(0.025 * len(out))], out[min(len(out) - 1, int(0.975 * len(out)))], skipped


def kappa_se_matrix(a: Sequence[str], b: Sequence[str]) -> float:
    """The Fleiss, Cohen & Everitt (1969) large-sample SE, written again in
    matrix form - a second implementation that LOCK 4 holds 18c's to."""
    idx = {l: i for i, l in enumerate(LABELS)}
    p = np.zeros((len(LABELS), len(LABELS)))
    for x, y in zip(a, b):
        p[idx[x], idx[y]] += 1
    n = len(a)
    p /= n
    row, col = p.sum(axis=1), p.sum(axis=0)
    po, pe = float(np.trace(p)), float(row @ col)
    k = (po - pe) / (1 - pe)
    diag = sum(p[i, i] * (1 - (row[i] + col[i]) * (1 - k)) ** 2 for i in range(len(LABELS)))
    off = sum(p[i, j] * (col[i] + row[j]) ** 2 for i in range(len(LABELS))
              for j in range(len(LABELS)) if i != j)
    var = (diag + (1 - k) ** 2 * off - (k - pe * (1 - k)) ** 2) / (n * (1 - pe) ** 2)
    return math.sqrt(var) if var > 0 else 0.0


def pair_stats(k18, a: Sequence[str], b: Sequence[str]) -> dict:
    """Everything section 6 asks of one pair of label sets on the same items."""
    a, b = list(a), list(b)
    k, po, pe = k18.kappa_from(a, b)
    out = dict(n=len(a), agreed=sum(1 for x, y in zip(a, b) if x == y), kappa=k, po=po,
               pe=pe, pabak=pabak(po), counts_a=counts(a), counts_b=counts(b),
               confusion={i: {j: sum(1 for x, y in zip(a, b) if (x, y) == (i, j))
                              for j in LABELS} for i in LABELS})
    if k is None:
        out.update(se=None, analytic=None, bootstrap=None, quoted_lo=None)
    else:
        se = k18.kappa_se(a, b, k, pe)
        lo_b, hi_b, skipped = k18.kappa_bootstrap(a, b, draws=BOOT_DRAWS, seed=BOOT_SEED)
        lo_a, hi_a = k - Z95 * se, k + Z95 * se
        out.update(se=se, analytic=(lo_a, hi_a),
                   bootstrap=None if lo_b is None else (lo_b, hi_b), boot_undefined=skipped,
                   quoted_lo=lo_a if lo_b is None else min(lo_a, lo_b))
    per = {}
    for l in LABELS:
        kl, pol, both, na, nb = k18.per_class(a, b, l)
        per[l] = dict(kappa=kl, po=pol, both=both, n_a=na, n_b=nb, pabak=2 * pol - 1)
    out["per_label"] = per
    return out


def gate_verdict(stats: dict) -> Tuple[bool, str]:
    """Section 6's gate for kappa(Ankur, labmate): (passes, the words)."""
    k, lo = stats["kappa"], stats["quoted_lo"]
    if k is None or k < KAPPA_GATE:
        return False, f"FAIL (kappa < {KAPPA_GATE:.2f})"
    words = "PASS"
    words += f"; target {KAPPA_TARGET:.2f} {'met' if k >= KAPPA_TARGET else 'not met'}"
    if lo is not None and lo < KAPPA_GATE:
        words += f"; the interval does not clear {KAPPA_GATE:.2f}"
    return True, words


def weighted_shares(a23, labels_by_item: Dict[int, str], strata: Dict[int, str],
                    weights: Dict[str, float]) -> dict:
    """LLaDA: class shares reweighted by step 10c's design (23d-2's weights),
    with 23d-2's stratified bootstrap (items resampled within their stratum).
    Returns {label: (share, lo, hi)}."""
    groups = {}
    for s in sorted(set(strata.values())):
        members = sorted(n for n in labels_by_item if strata[n] == s)
        rows = np.array([[1.0 if labels_by_item[n] == l else 0.0 for l in LABELS]
                         for n in members], dtype=float).reshape(len(members), len(LABELS))
        groups[s] = (float(weights[s]), rows)
    total = sum(w * rows.shape[0] for w, rows in groups.values())
    observed, boot = a23.stratified_sums(groups, BOOT_DRAWS, BOOT_SEED)
    out = {}
    for j, l in enumerate(LABELS):
        iv = a23.interval(boot[:, j] / total)
        out[l] = (float(observed[j] / total), iv["lo"], iv["hi"])
    return out


# ===========================================================================
#  The adjudication sheet (section 8): written by run 1, read by run 2
# ===========================================================================
ADJ_SHEET_ID = "23d-adjudication"
REASONS = {"D": "a definition was unclear", "P": "a display problem on the worksheet",
           "H": "a hard case", "S": "a slip: one of you misread or mis-wrote"}
REASON_SHORT = {"D": "definition", "P": "display", "H": "hard case", "S": "slip"}
_ADJ_COUNT = re.compile(r"^disagreements: (\d+) \(sheet A, LLaDA: (\d+); sheet B, Dream: (\d+)\)")
_ADJ_ITEM = re.compile(
    r"^([AB]) (llada|dream) #(\d{2})\s+(\S+)\s+(\S+)\s+Ankur ([LICX])\s+labmate ([LICX])"
    r"\s+agreed \[([^\]]*)\]\s+reason \(([^)]*)\)\s*$")
_ADJ_ID = re.compile(r"^\s*sheet-id\s*:\s*(\S+)\s*$", re.IGNORECASE)


def adjudication_sheet(dis: Dict[str, List[dict]]) -> str:
    """The sheet Ankur and the labmate fill in together. ASCII only."""
    n_l, n_d = len(dis["llada"]), len(dis["dream"])
    lines = ["TRIAGE step 23d-3 - ADJUDICATION SHEET",
             f"sheet-id: {ADJ_SHEET_ID}",
             f"disagreements: {n_l + n_d} (sheet A, LLaDA: {n_l}; sheet B, Dream: {n_d})",
             "",
             "Ankur and the labmate fill this in TOGETHER, after the kappa report",
             "(claude/step23d-preregistration.md, section 8). Go through each item",
             "once, with the worksheet you labelled open (A = LLaDA, B = Dream):",
             "  inside [ ]  the letter you now BOTH agree on: L, I, C or X",
             "  inside ( )  ONE reason for the disagreement:"]
    lines += [f"                {code} = {why}" for code, why in REASONS.items()]
    lines += ["Change nothing else on a line. This changes neither kappa, nor a sealed",
              "sheet, nor the certified consensus: it makes the human consensus that",
              "23g and 23h read.",
              ""]
    for arm in ARMS:
        for d in dis[arm]:
            lines.append(f"{SHEET_OF[arm]} {arm} #{d['n']:02d}  {d['dataset']}  {d['qid']}  "
                         f"Ankur {d['ankur']}  labmate {d['labmate']}  agreed [ ]  reason ( )")
            if d.get("note"):
                lines.append(f"    labmate's note: {d['note']}")
    if not (n_l or n_d):
        lines.append("(no disagreement: nothing to adjudicate)")
    return "\n".join(lines) + "\n"


def parse_adjudication(text: str):
    """(sheet_id, {(arm, n): entry}, [problems]). Strict, like 23d-1's parser:
    nothing is guessed; every fault is named."""
    ids, entries, problems = [], {}, []
    for line in text.lstrip("\ufeff").splitlines():
        m = _ADJ_ID.match(line)
        if m:
            ids.append(m.group(1))
            continue
        m = _ADJ_ITEM.match(line.rstrip())
        if not m:
            continue
        code, arm, n, dataset, qid, a1, a3, agreed, reason = m.groups()
        n, agreed, reason = int(n), agreed.strip().upper(), reason.strip().upper()
        where = f"{code} #{n:02d}"
        if (arm, n) in entries:
            problems.append(f"{where} appears twice")
            continue
        entries[(arm, n)] = dict(code=code, arm=arm, n=n, dataset=dataset, qid=qid,
                                 ankur=a1, labmate=a3, agreed=agreed, reason=reason)
        if SHEET_OF[arm] != code:
            problems.append(f"{where}: sheet {code} is not the {arm} sheet")
        if not agreed:
            problems.append(f"{where}: no agreed letter")
        elif agreed not in LABELS:
            problems.append(f"{where}: agreed {agreed!r} is not one of L I C X")
        if not reason:
            problems.append(f"{where}: no reason")
        elif reason not in REASONS:
            problems.append(f"{where}: reason {reason!r} is not one of D P H S")
    if len(set(ids)) != 1 or ids[0] != ADJ_SHEET_ID:
        problems.append("no 'sheet-id: 23d-adjudication' line" if not ids
                        else f"sheet-id {sorted(set(ids))}, not {ADJ_SHEET_ID}")
    return (ids[0] if len(set(ids)) == 1 else None), entries, problems


def check_adjudication(path_text: str) -> int:
    """Laptop mode: is a filled adjudication sheet complete? It compares no label
    with anything; it checks the form, and that every item line the sheet
    announced (its 'disagreements:' line) is still there and readable."""
    path = Path(path_text)
    print("=" * 78)
    print("  Step 23d-3 - the filled adjudication sheet: complete and well formed?")
    print("=" * 78)
    if not path.is_file():
        print(f"  {path}: not found")
        return 1
    data = path.read_bytes()
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        print(f"  {path.name} is saved as UTF-16. Open it in Notepad, File > Save As,")
        print("  Encoding: UTF-8, and check again.")
        return 1
    text = data.decode("utf-8-sig", errors="replace")
    _sid, entries, problems = parse_adjudication(text)
    by_arm = Counter(e["arm"] for e in entries.values())
    announced = next((m.groups() for m in map(_ADJ_COUNT.match, text.splitlines()) if m), None)
    if announced is None:
        problems.append("the 'disagreements: ...' line is missing or changed")
    elif (int(announced[1]), int(announced[2])) != (by_arm["llada"], by_arm["dream"]):
        problems.append(f"the sheet announces LLaDA {announced[1]}, Dream {announced[2]} items; "
                        f"{by_arm['llada']} and {by_arm['dream']} item lines can be read - "
                        "an item line was changed beyond its [ ] and ( )")
    print(f"  {path.name}")
    print(f"    items      {len(entries)} (LLaDA {by_arm['llada']}, Dream {by_arm['dream']})")
    print(f"    sha256     {sha256_bytes(data)}")
    if problems:
        print("    NOT READY - fix only these, together:")
        for prob in problems[:30]:
            print(f"      {prob}")
        return 1
    print("    READY - upload it to the Volume as step23d_returned/"
          "step23d_adjudication_filled.txt")
    return 0


# ===========================================================================
#  LOCK 4 - the statistics on cases with known answers
# ===========================================================================
def known_answers(k18, a23) -> List[Tuple[str, bool]]:
    out: List[Tuple[str, bool]] = []

    def check(name: str, good) -> None:
        out.append((name, bool(good)))

    def close(x, y, tol=1e-12) -> bool:
        return x is not None and y is not None and abs(x - y) <= tol

    perfect = list("LICX" * 15)
    k, po, _pe = k18.kappa_from(perfect, perfect)
    check("18c kappa: perfect agreement gives 1", close(k, 1.0) and close(po, 1.0))
    aa = ["L"] * 50 + ["C"] * 50
    bb = ["L"] * 40 + ["C"] * 10 + ["L"] * 10 + ["C"] * 40
    k, po, pe = k18.kappa_from(aa, bb)
    check("18c kappa: the 2 x 2 worked example (po 0.80, pe 0.50, kappa 0.60)",
          close(po, 0.8) and close(pe, 0.5) and close(k, 0.6))
    k, _po, _pe = k18.kappa_from(aa, (["L"] * 25 + ["C"] * 25) * 2)
    check("18c kappa: chance agreement gives 0", close(k, 0.0))
    check("18c kappa: one shared category is undefined, never divided by zero",
          k18.kappa_from(["L"] * 10, ["L"] * 10)[0] is None)
    rnd = random.Random(7)
    a4 = [rnd.choice(LABELS) for _ in range(60)]
    b4 = [x if rnd.random() < 0.7 else rnd.choice(LABELS) for x in a4]
    ok = True
    for a, b in ((aa, bb), (a4, b4)):
        k, _po, pe = k18.kappa_from(a, b)
        ok = ok and close(k18.kappa_se(a, b, k, pe), kappa_se_matrix(a, b))
    check("18c analytic SE equals a second, matrix-form implementation", ok)
    lo, hi, skipped = k18.kappa_bootstrap(perfect, perfect, draws=200, seed=BOOT_SEED)
    check("18c bootstrap: perfect agreement gives [1, 1]",
          close(lo, 1.0) and close(hi, 1.0) and skipped == 0)
    check("18c bootstrap: the same seed gives the same interval",
          k18.kappa_bootstrap(a4, b4, draws=300, seed=BOOT_SEED)
          == k18.kappa_bootstrap(a4, b4, draws=300, seed=BOOT_SEED))
    table = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0],
             [2, 2, 8, 1, 1], [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2],
             [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    check("Fleiss' kappa: Fleiss's 14-rater, 10-item example gives 0.210",
          round(fleiss_from_counts(table), 3) == 0.210)
    check("Fleiss' kappa with two raters is Scott's pi (7 / 15 by hand)",
          close(fleiss_kappa([list("LLCC"), list("LCCC")]), 7 / 15))
    check("Fleiss' kappa: three raters in full agreement give 1",
          close(fleiss_kappa([perfect, perfect, perfect]), 1.0))
    check("PABAK for four labels: (4 po - 1) / 3 - 0.85 -> 0.80, 1 -> 1, 0.25 -> 0",
          close(pabak(0.85), 0.8) and close(pabak(1.0), 1.0) and close(pabak(0.25), 0.0))
    check("the gate (section 6): 0.85 passes, target met; 0.70 passes, its interval "
          "not clearing 0.61; 0.61 passes; 0.6099 and an undefined kappa fail",
          gate_verdict(dict(kappa=0.85, quoted_lo=0.70)) == (True, "PASS; target 0.80 met")
          and gate_verdict(dict(kappa=0.70, quoted_lo=0.52))
          == (True, "PASS; target 0.80 not met; the interval does not clear 0.61")
          and gate_verdict(dict(kappa=0.61, quoted_lo=0.40))[0]
          and not gate_verdict(dict(kappa=0.6099, quoted_lo=0.40))[0]
          and not gate_verdict(dict(kappa=None, quoted_lo=None))[0])
    shares = weighted_shares(a23, {1: "L", 2: "C", 3: "L", 4: "L", 5: "X"},
                             {1: "R", 2: "R", 3: "O", 4: "O", 5: "O"}, {"R": 2.0, "O": 3.0})
    check("weighted share: two strata (weights 2 and 3) give L = 8 / 13",
          close(shares["L"][0], 8 / 13) and close(sum(v[0] for v in shares.values()), 1.0))
    rows = [(1, "L", "L", "locked_in"), (2, "L", "L", "locked_in"),
            (3, "C", "L", "locked_in"), (4, "C", "L", "locked_in"),
            (5, "X", "X", "echo"), (6, "X", "X", "echo"),
            (7, "X", "X", "echo"), (8, "X", "X", "echo")]
    est, _lo, _hi, cov = k18.stratified_share(rows, Counter({"locked_in": 900, "echo": 100}),
                                              "L", draws=200, seed=BOOT_SEED)
    check("18c stratified share: 0.9 x 0.5 + 0.1 x 0 = 0.45, coverage 1",
          close(est, 0.45) and close(cov, 1.0))
    dis = {"llada": [dict(n=7, dataset="triviaqa", qid="tq7", ankur="L", labmate="C",
                          note="")],
           "dream": [dict(n=12, dataset="hotpotqa", qid="q12", ankur="I", labmate="X",
                          note="hard")]}
    sheet = adjudication_sheet(dis)
    sid, entries, problems = parse_adjudication(sheet)
    check("adjudication: the empty sheet parses to its two items, each unfilled",
          sid == ADJ_SHEET_ID and sorted(entries) == [("dream", 12), ("llada", 7)]
          and len(problems) == 4)
    filled = sheet.replace("agreed [ ]  reason ( )", "agreed [c]  reason (h)", 1)
    filled = filled.replace("agreed [ ]  reason ( )", "agreed [X]  reason (S)", 1)
    _sid, entries, problems = parse_adjudication(filled.replace("\n", "\r\n"))
    check("adjudication: a filled sheet (CRLF, lower case) parses clean",
          not problems and entries[("llada", 7)]["agreed"] == "C"
          and entries[("dream", 12)]["reason"] == "S")
    bad = filled.replace("agreed [X]  reason (S)", "agreed [Q]  reason (SH)", 1)
    _sid, _e, problems = parse_adjudication(bad + filled.splitlines()[-2] + "\n")
    check("adjudication: a foreign letter, two reasons and a repeated item are caught",
          any("not one of L I C X" in p for p in problems)
          and any("not one of D P H S" in p for p in problems)
          and any("twice" in p for p in problems))
    return out


# ===========================================================================
#  BUILD
# ===========================================================================
def lock1(ctx: Ctx) -> Tuple[bool, dict, dict]:
    """The seal, the frozen tables and the three scripts."""
    rule("-")
    say("  LOCK 1 - the seal, the frozen tables and the scripts")
    rule("-")
    ok, sheets = True, {}
    for code in ("A", "B"):
        spec = ctx.sealed[code]
        path = ctx.p(spec["path"])
        if not path.is_file():
            say(f"    sheet {code}: {spec['path']} is not on the Volume")
            ok = False
            continue
        data = path.read_bytes()
        got = sha256_bytes(data)
        good = got == spec["sha256"]
        ok = ok and good
        say(f"    sheet {code}: {Path(spec['path']).name}  sha256 {got[:16]}...  "
            f"{'= the seal' if good else 'DIFFERS from the seal ' + spec['sha256'][:16]}")
        sheets[code] = data
    if len(sheets) < 2:
        say("    Upload the two sealed files first (modal volume put; see the message")
        say("    that shipped this script). Nothing else is read without them.")
    try:
        freeze.assert_frozen([ctx.p(r) for r in FROZEN_INPUTS],
                             manifest_path=ctx.manifest, root=ctx.root)
        problems: List[str] = []
    except SystemExit as stopped:
        problems = [ln for ln in str(stopped).strip().splitlines() if ln.strip()]
    for line in problems[:8]:
        say(f"    {line.strip()}")
    ok = ok and not problems
    say(f"    {len(FROZEN_INPUTS)} frozen tables {'match' if not problems else 'DIFFER from'} "
        "the 23c freeze")
    want_18c = None
    if not problems:
        want_18c = freeze.load_manifest(ctx.manifest).get("code", {}).get(
            "scripts", {}).get(SCRIPT_18C)
    got_18c = freeze.sha256_file(ctx.p(SCRIPT_18C))[0] if ctx.p(SCRIPT_18C).is_file() else None
    good = want_18c is not None and got_18c == want_18c
    ok = ok and good
    say(f"    {SCRIPT_18C:<28} {'the certified script' if good else 'NOT the certified script'}")
    for rel, want in ctx.pinned.items():
        got = content_sha(ctx.p(rel))
        good = got == want
        ok = ok and good
        say(f"    {rel:<28} " + (f"as shipped ({want[:12]}...)" if good else
                                  f"DIFFERS: {str(got)[:12]}..., shipped {want[:12]}..."))
        if not good:
            say("      save this script again from the copy that was shipped (do not edit it)")
    for rel in (IN_REF_JSON, IN_AUDITS_JSON):
        good = ctx.p(rel).is_file()
        ok = ok and good
        say(f"    {rel:<46} {'present' if good else 'MISSING'}")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, sheets, dict(seal={c: ctx.sealed[c]["sha256"] for c in ("A", "B")},
                            frozen_tables_ok=not problems)


def lock2(ctx: Ctx, p23, sheets: Dict[str, bytes]) -> Tuple[bool, dict, dict]:
    """The sealed sheets parse, and carry the letters that were pasted."""
    rule("-")
    say("  LOCK 2 - the sealed sheets")
    rule("-")
    ok, labmate, notes = True, {}, {}
    for code, arm in (("A", "llada"), ("B", "dream")):
        spec = ctx.sealed[code]
        sid, labels, nts, problems = p23.parse_answers(
            sheets[code].decode("utf-8-sig", errors="replace"))
        letters = "".join(labels.get(n, "?") for n in range(1, N_ITEMS + 1))
        c = counts(labels.values())
        good = (sid == p23.PACKET[code]["sheet_id"] and not problems
                and len(labels) == N_ITEMS and c == spec["counts"]
                and letters == spec["letters"])
        ok = ok and good
        say(f"    {code}  {sid}  {len(labels)} / {N_ITEMS}  "
            + "  ".join(f"{l} {c[l]}" for l in LABELS)
            + ("   = the pasted letters" if letters == spec["letters"]
               else "   NOT the pasted letters"))
        for prob in problems[:5]:
            say(f"      {prob}")
        if letters != spec["letters"]:
            diff = [n for n in range(1, N_ITEMS + 1)
                    if letters[n - 1] != spec["letters"][n - 1]]
            say("      items that differ from the pasted text: "
                + ", ".join(f"#{n}" for n in diff[:12]))
        labmate[arm] = [labels.get(n, "?") for n in range(1, N_ITEMS + 1)]
        notes[arm] = {n: t.strip() for n, t in nts.items() if t and t.strip()}
    say(f"    notes written by the labmate: LLaDA {len(notes['llada'])}, Dream "
        f"{len(notes['dream'])}")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, labmate, notes


def lock3(ctx: Ctx, p23, k18, a23) -> Tuple[bool, dict]:
    """The comparison sets and the sampling designs."""
    rule("-")
    say("  LOCK 3 - the comparison sets and the sampling designs")
    rule("-")
    ref = json.loads(ctx.p(IN_REF_JSON).read_text(encoding="utf-8"))
    audits = json.loads(ctx.p(IN_AUDITS_JSON).read_text(encoding="utf-8"))
    problems: List[str] = []
    d_cons_rows = {int(r["n"]): r for r in read_csv(ctx.p(IN_DREAM_CONSENSUS))}
    d_ankur = k18.parse(k18.ANKUR_LABELS, "ANKUR_LABELS")
    d_claude = k18.parse(k18.CLAUDE_LABELS, "CLAUDE_LABELS")
    want = {("llada", "ankur"): p23.joined(p23.ankur_llada()),
            ("llada", "claude_first_pass"): p23.joined(p23.CLAUDE_LLADA_FIRST),
            ("llada", "consensus"): p23.joined(p23.LLADA_CONSENSUS),
            ("dream", "ankur"): p23.joined(d_ankur),
            ("dream", "claude"): p23.joined(d_claude),
            ("dream", "consensus"): p23.joined([d_cons_rows.get(n, {}).get("consensus", "?")
                                                for n in range(1, N_ITEMS + 1)])}
    for (arm, name), letters in want.items():
        if ref.get(arm, {}).get(name) != letters:
            problems.append(f"{arm} {name}: the reference JSON is not what the certified "
                            f"code gives")
    lists = {("llada", "excluded"): list(p23.LLADA_EXCLUDED),
             ("dream", "excluded"): list(p23.DREAM_EXCLUDED),
             ("dream", "flagged_borderline_by_claude"): list(p23.DREAM_FLAGGED_BY_CLAUDE)}
    for (arm, name), value in lists.items():
        if ref.get(arm, {}).get(name) != value:
            problems.append(f"{arm} {name}: {ref.get(arm, {}).get(name)} vs {value}")
    sens = ref.get("llada", {}).get("sensitivity", {})
    if (sens.get("ankur_revised_after_comparison") != list(p23.LLADA_ANKUR_REVISED)
            or sens.get("reference_card_examples") != list(p23.LLADA_CARD_EXAMPLES)):
        problems.append("llada sensitivity lists differ from 23d-1's")
    k_l, agreed_l = p23.kappa_and_agreed(k18, p23.ankur_llada(), p23.claude_llada_final())
    k_d, agreed_d = p23.kappa_and_agreed(k18, d_ankur, d_claude)
    rec_ok = (round(k_l, 3) == p23.LLADA_ROUND_KAPPA and agreed_l == p23.LLADA_ROUND_AGREED
              and round(k_d, 3) == p23.DREAM_ROUND_KAPPA and agreed_d == p23.DREAM_ROUND_AGREED)
    if not rec_ok:
        problems.append("the reference sets do not reproduce the recorded kappas")
    say("    LLaDA  Ankur, Claude's first pass, consensus: 23d-1's certified code")
    say(f"           Ankur vs Claude final: kappa {k_l:.3f}, {agreed_l} / {N_ITEMS} "
        f"(recorded {p23.LLADA_ROUND_KAPPA:.3f}, {p23.LLADA_ROUND_AGREED} / {N_ITEMS})")
    say("    Dream  Ankur, Claude: 18c's sealed constants; consensus: 18c's CSV")
    say(f"           Ankur vs Claude: kappa {k_d:.3f}, {agreed_d} / {N_ITEMS} "
        f"(recorded {p23.DREAM_ROUND_KAPPA:.3f}, {p23.DREAM_ROUND_AGREED} / {N_ITEMS})")
    hand = {(r["arm"], int(r["n"])): r for r in read_csv(ctx.p(IN_HAND_EVAL))}
    cons = {arm: ref.get(arm, {}).get("consensus", "").split() for arm in ARMS}
    for arm in ARMS:
        for n in range(1, N_ITEMS + 1):
            r = hand.get((arm, n))
            if r is None:
                if not (arm == "llada" and n in p23.LLADA_EXCLUDED):
                    problems.append(f"{arm} #{n}: not in the hand evaluation")
                continue
            if len(cons[arm]) == N_ITEMS and r.get("consensus") != cons[arm][n - 1]:
                problems.append(f"{arm} #{n}: the hand evaluation's consensus differs")
    say("    step18f_hand_eval.csv holds the same consensus on every scored item"
        if not any("hand evaluation" in p for p in problems) else
        "    step18f_hand_eval.csv DIFFERS from the reference consensus")

    keys = {"llada": {int(r["n"]): r for r in read_csv(ctx.p(IN_LLADA_KEY))},
            "dream": {int(r["n"]): r for r in read_csv(ctx.p(IN_DREAM_KEY))}}
    design = audits.get("design", {})
    dl = design.get("llada", {})
    scored_l = [n for n in range(1, N_ITEMS + 1) if n not in p23.LLADA_EXCLUDED]
    strata_l = {n: ("R" if keys["llada"].get(n, {}).get("code_label") in a23.P10C_RARE
                    else "O") for n in scored_l}
    json_strata = {int(n): s for n, s in dl.get("items", {}).items()}
    labelled = Counter(strata_l.values())
    pop_l = dl.get("population", {})
    weights_l = dl.get("weights", {})
    l_ok = (json_strata == strata_l and dict(dl.get("labelled", {})) == dict(labelled)
            and set(weights_l) == set(labelled)
            and all(abs(weights_l[s] - pop_l[s] / labelled[s]) < 1e-12 for s in labelled))
    if not l_ok:
        problems.append("LLaDA design: 23d-2's strata or weights differ from the frozen key")
    say(f"    LLaDA design (23d-2): strata R {labelled.get('R', 0)}, O {labelled.get('O', 0)} "
        f"(frozen key), weights N / n   {'ok' if l_ok else 'DIFFER'}")
    mode_of: Dict[str, str] = {}
    pop_d: Counter = Counter()
    for r in read_csv(ctx.p(IN_DREAM_MODES)):
        mode = (r.get("mode") or "").strip()
        if mode in k18.MODE_TO_LETTER:
            pop_d[mode] += 1
            mode_of[r.get("qid", "")] = mode
    strata_d = {n: mode_of.get(keys["dream"].get(n, {}).get("qid", ""), "?")
                for n in range(1, N_ITEMS + 1)}
    dd = design.get("dream", {})
    d_ok = ({int(n): m for n, m in dd.get("items", {}).items()} == strata_d
            and dict(dd.get("population", {})) == dict(pop_d) and "?" not in strata_d.values())
    if not d_ok:
        problems.append("Dream design: 23d-2's step-17d strata or population differ")
    say(f"    Dream design (23d-2): {len(set(strata_d.values()))} step-17d strata of "
        f"{sum(pop_d.values()):,} wrong answers   {'ok' if d_ok else 'DIFFER'}")
    for line in problems[:12]:
        say(f"      {line}")
    ok = not problems
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    sets = {"llada": dict(ankur=want[("llada", "ankur")].split(),
                          claude=want[("llada", "claude_first_pass")].split(),
                          consensus=want[("llada", "consensus")].split()),
            "dream": dict(ankur=list(d_ankur), claude=list(d_claude),
                          consensus=want[("dream", "consensus")].split())}
    return ok, dict(ref=ref, sets=sets, keys=keys, strata={"llada": strata_l,
                                                           "dream": strata_d},
                    weights_l={s: float(w) for s, w in weights_l.items()}, pop_d=pop_d)


def _ci(iv) -> str:
    """A 95% interval in 15 characters: '[ 0.512, 0.873]'."""
    return "[  n/a ,  n/a ]" if iv is None else f"[{iv[0]:6.3f},{iv[1]:6.3f}]"


def _k(x) -> str:
    return "   n/a" if x is None else f"{x:6.3f}"


def _pair_name(a: str, b: str) -> str:
    return f"{WHO[a].split()[0]} - {WHO[b].split()[0]}"


def report_pairs(arm: str, stats: Dict[str, dict]) -> None:
    say(f"    {ARM_NAME[arm]} (n = {stats['ankur-labmate']['n']})")
    say(f"    {'pair':<20}{'agree':>6}{'kappa':>7}  {'analytic 95%':<15}  "
        f"{'bootstrap 95%':<15}{'PABAK':>7}")
    for a, b in PAIRS:
        s = stats[f"{a}-{b}"]
        say(f"    {_pair_name(a, b):<20}{s['agreed']:6d}{_k(s['kappa']):>7}  "
            f"{_ci(s['analytic'])}  {_ci(s['bootstrap'])}{s['pabak']:7.3f}")
    say(f"    {'one-vs-rest kappa':<20}" + "".join(f"{l:>8}" for l in LABELS))
    for a, b in PAIRS:
        s = stats[f"{a}-{b}"]
        say(f"    {_pair_name(a, b):<20}"
            + "".join(f"{_k(s['per_label'][l]['kappa']):>8}" for l in LABELS))
    say("")


def report_confusions(arm: str, stats: Dict[str, dict]) -> None:
    for a, b in PAIRS:
        s = stats[f"{a}-{b}"]
        say(f"    {ARM_NAME[arm]}: {WHO[a]} (rows) x {WHO[b]} (columns)")
        say("            " + "".join(f"{l:>6}" for l in LABELS) + "   total")
        for i in LABELS:
            say(f"      {i}     " + "".join(f"{s['confusion'][i][j]:6d}" for j in LABELS)
                + f"   {s['counts_a'][i]:5d}")
        say("      total " + "".join(f"{s['counts_b'][j]:6d}" for j in LABELS)
            + f"   {s['n']:5d}")
        say("")


def _clean(obj):
    """JSON-safe: tuples -> lists, numpy -> Python, NaN / infinity -> None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def build(ctx: Ctx) -> int:
    _lines.clear()
    rule()
    say("  TRIAGE - Step 23d-3: kappa between Ankur and the labmate")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    rule()
    say("")
    say(f"  Pre-registration: {PREREG}, sections 5-8, written")
    say("  2026-10-05, before the labmate saw a worksheet. The seal:")
    say("  claude/phase-f2-progress.md, 2026-10-16. Gate, per arm: kappa(Ankur, labmate)")
    say(f"  >= {KAPPA_GATE:.2f} required, >= {KAPPA_TARGET:.2f} target; the point estimate "
        "decides.")
    say("")

    ok1, sheets, info1 = lock1(ctx)
    if not ok1:
        return stop(ctx, "LOCK 1")
    k18 = load_script(ctx.p(SCRIPT_18C), "k18")
    p23 = load_script(ctx.p(SCRIPT_23D1), "p23")
    a23 = load_script(ctx.p(SCRIPT_23D2), "a23")

    ok2, labmate, notes = lock2(ctx, p23, sheets)
    if not ok2:
        return stop(ctx, "LOCK 2")
    ok3, info3 = lock3(ctx, p23, k18, a23)
    if not ok3:
        return stop(ctx, "LOCK 3")

    rule("-")
    say("  LOCK 4 - the statistics on cases with known answers")
    rule("-")
    try:
        checks = known_answers(k18, a23)
    except Exception as exc:                          # a changed import raises
        checks = [(f"the known answers could not run ({type(exc).__name__}: {exc})", False)]
    for name, good in checks:
        if not good:
            say(f"    FAIL  {name}")
    ok4 = all(g for _n, g in checks)
    say(f"    {sum(g for _n, g in checks)} / {len(checks)} known answers reproduced")
    say(f"    {'PASS' if ok4 else 'FAIL'}")
    say("")
    if not ok4:
        return stop(ctx, "LOCK 4")

    # --- the label sets, item by item ------------------------------------------
    sets = info3["sets"]
    for arm in ARMS:
        sets[arm]["labmate"] = labmate[arm]
    excluded = set(p23.LLADA_EXCLUDED)
    scored = {"llada": [n for n in range(1, N_ITEMS + 1) if n not in excluded],
              "dream": list(range(1, N_ITEMS + 1))}

    def on(arm: str, who: str, items: Sequence[int]) -> List[str]:
        return [sets[arm][who][n - 1] for n in items]

    rule("-")
    say("  RESULTS")
    rule("-")
    say("")
    say("  0. The four label sets (scored items; LLaDA #11 is never scored)")
    say("")
    say(f"    {'arm':<7}{'set':<16}" + "".join(f"{l:>6}" for l in LABELS) + "     n")
    label_counts = {}
    for arm in ARMS:
        label_counts[arm] = {}
        for who in ("ankur", "claude", "labmate", "consensus"):
            c = counts(on(arm, who, scored[arm]))
            label_counts[arm][who] = c
            say(f"    {ARM_NAME[arm]:<7}{WHO[who]:<16}" + "".join(f"{c[l]:6d}" for l in LABELS)
                + f"{len(scored[arm]):6d}")
    say("    (Claude = the blind first passes: step10c_labels_claude.txt; Dream, 18c)")
    say("")

    pairs = {arm: {f"{a}-{b}": pair_stats(k18, on(arm, a, scored[arm]),
                                          on(arm, b, scored[arm])) for a, b in PAIRS}
             for arm in ARMS}

    # --- 1. the primary result and the gate ------------------------------------
    say("  1. PRIMARY - kappa(Ankur, labmate), per arm: the 23d gate")
    say("")
    say(f"    {'arm':<7}{'n':>4}{'agree':>7}{'kappa':>8}  {'analytic 95%':<15}  "
        f"{'bootstrap 95%':<15}{'quoted lo':>11}")
    primary = {}
    for arm in ARMS:
        s = pairs[arm]["ankur-labmate"]
        passed, words = gate_verdict(s)
        primary[arm] = dict(kappa=s["kappa"], n=s["n"], agreed=s["agreed"],
                            analytic=s["analytic"], bootstrap=s["bootstrap"],
                            quoted_lo=s["quoted_lo"], passes=passed, verdict=words)
        say(f"    {ARM_NAME[arm]:<7}{s['n']:4d}{s['agreed']:7d}{_k(s['kappa']):>8}  "
            f"{_ci(s['analytic'])}  {_ci(s['bootstrap'])}{_k(s['quoted_lo']):>11}")
    say("")
    for arm in ARMS:
        k = primary[arm]["kappa"]
        say(f"    {ARM_NAME[arm]:<6} kappa {'n/a' if k is None else f'{k:.4f}'}  ->  "
            f"{primary[arm]['verdict']}")
    say("")
    say(f"    Analytic: Fleiss, Cohen & Everitt (1969), +/- {Z95} SE. Bootstrap: "
        f"{BOOT_DRAWS:,}")
    say(f"    draws over items, seed {BOOT_SEED}. The quoted lower bound is the wider")
    say("    (lower) of the two, as in 18c.")
    say("")

    # --- 2. every pair ----------------------------------------------------------
    say("  2. Every pair (secondary; no gate)")
    say("")
    for arm in ARMS:
        report_pairs(arm, pairs[arm])
    say("    Claude = the blind first passes (LLaDA: before Ankur labelled; Dream: 18c's")
    say("    sealed file), on the scored items. So Ankur - Claude is NOT the recorded")
    say(f"    round figure ({p23.LLADA_ROUND_KAPPA:.3f}: LLaDA, all 60 items, Claude's final "
        f"labels; {p23.DREAM_ROUND_KAPPA:.3f}:")
    say("    Dream) - the paper quotes those, labelled LLM-assisted (section 7).")
    say("    PABAK here is the four-label form, (4 po - 1) / 3. Step 18c printed 2 po - 1")
    say("    (the two-label form), so its Dream PABAK of 0.700 is 0.800 in this form.")
    say("")
    say("  2b. The confusion matrices")
    say("")
    for arm in ARMS:
        report_confusions(arm, pairs[arm])

    # --- 3. Dream: Fleiss' kappa, three annotators ------------------------------
    ratings = [on("dream", w, scored["dream"]) for w in ("ankur", "claude", "labmate")]
    fk = fleiss_kappa(ratings)
    f_lo, f_hi, f_skip = fleiss_bootstrap(ratings)
    say("  3. Dream: Fleiss' kappa, Ankur + Claude + labmate")
    say("")
    say(f"    kappa {_k(fk)}   bootstrap 95% {_ci(None if f_lo is None else (f_lo, f_hi))}"
        f"   ({BOOT_DRAWS:,} draws, {f_skip} undefined)")
    say("")

    # --- 4. LLaDA sensitivity ---------------------------------------------------
    revised = set(p23.LLADA_ANKUR_REVISED)
    card = set(p23.LLADA_CARD_EXAMPLES)
    clean = [n for n in scored["llada"] if n not in revised | card]
    no_rev = [n for n in scored["llada"] if n not in revised]
    sens = []
    say("  4. LLaDA sensitivity: kappa(Ankur, labmate) where Ankur's labels are")
    say("     independent of Claude's")
    say("")
    say(f"    {'subset':<24}{'n':>3}{'agree':>6}{'kappa':>7}  {'analytic 95%':<15}  "
        f"{'bootstrap 95%':<15}")
    for name, items in (("all scored items", scored["llada"]),
                        ("without " + ", ".join(f"#{n}" for n in sorted(revised)), no_rev),
                        ("clean: no revised/card", clean)):
        s = pair_stats(k18, on("llada", "ankur", items), on("llada", "labmate", items))
        sens.append(dict(subset=name, n=s["n"], agreed=s["agreed"], kappa=s["kappa"],
                         analytic=s["analytic"], bootstrap=s["bootstrap"],
                         quoted_lo=s["quoted_lo"], items=list(items)))
        say(f"    {name:<24}{s['n']:3d}{s['agreed']:6d}{_k(s['kappa']):>7}  "
            f"{_ci(s['analytic'])}  {_ci(s['bootstrap'])}")
    say("    Revised once the comparison was visible: "
        + ", ".join(f"#{n}" for n in sorted(revised)) + ". On Ankur's card")
    say("    (shown with Claude's label): " + ", ".join(f"#{n}" for n in sorted(card)) + ".")
    say("    Ankur's first-pass letters for the revised items were not recorded")
    say("    (pre-registration section 4, caveat 1), so that row cannot be added.")
    say("")

    # --- 5. population-weighted class shares ------------------------------------
    say("  5. Population-weighted class shares: the labmate's labels beside the")
    say("     consensus's")
    say("")
    shares = {}
    lw = {n: sets["llada"]["labmate"][n - 1] for n in scored["llada"]}
    lc = {n: sets["llada"]["consensus"][n - 1] for n in scored["llada"]}
    shares["llada"] = {who: weighted_shares(a23, lab, info3["strata"]["llada"],
                                            info3["weights_l"])
                       for who, lab in (("labmate", lw), ("consensus", lc))}
    rows_d = {who: [(n, sets["dream"][who][n - 1],
                     k18.MODE_TO_LETTER.get(info3["strata"]["dream"][n], "?"),
                     info3["strata"]["dream"][n]) for n in scored["dream"]]
              for who in ("labmate", "consensus")}
    shares["dream"], coverage = {}, set()
    for who in ("labmate", "consensus"):
        shares["dream"][who] = {}
        for l in LABELS:
            est, lo, hi, cov = k18.stratified_share(rows_d[who], info3["pop_d"], l,
                                                    draws=BOOT_DRAWS, seed=BOOT_SEED)
            shares["dream"][who][l] = (est, lo, hi)
            coverage.add(round(cov, 12))
    for arm, how in (("llada", "step 10c's design weights (23d-2)"),
                     ("dream", "18c's stratified estimator over the step-17d strata")):
        say(f"    {ARM_NAME[arm]} - {how}")
        say(f"    {'label':<8}{'labmate':>9}  {'95%':<16}{'consensus':>11}  {'95%':<16}")
        for l in LABELS:
            m, c = shares[arm]["labmate"][l], shares[arm]["consensus"][l]
            say(f"    {l:<8}{_pct(m[0]):>9}  {_pct_ci(m):<16}{_pct(c[0]):>11}  "
                f"{_pct_ci(c):<16}")
        say("")
    shares["dream_coverage"] = sorted(coverage)
    say("    Dream: the sheet's strata cover "
        + " / ".join(f"{100 * c:.1f}%" for c in sorted(coverage))
        + " of the arm's wrong answers (18c's")
    say("    coverage). The shares are information beside the consensus's; no gate")
    say("    (section 6).")
    say("")

    # --- 6. Dream: the borderline items ------------------------------------------
    flagged = set(info3["ref"]["dream"]["flagged_borderline_by_claude"])
    d_dis = [n for n in scored["dream"]
             if sets["dream"]["ankur"][n - 1] != sets["dream"]["labmate"][n - 1]]
    hit = [n for n in d_dis if n in flagged]
    say("  6. Dream: Ankur-labmate disagreements on the 11 items Claude flagged as")
    say("     borderline before any comparison (18c)")
    say("")
    say(f"    {len(hit)} of {len(d_dis)} disagreements"
        + (": " + ", ".join(f"#{n}" for n in hit) if hit else ""))
    say("")

    # --- 7. the disagreements, item by item -------------------------------------
    dis: Dict[str, List[dict]] = {}
    say("  7. The disagreements, Ankur vs labmate, item by item (for the adjudication)")
    say("")
    for arm in ARMS:
        key = info3["keys"][arm]
        dis[arm] = [dict(n=n, dataset=key.get(n, {}).get("dataset", "?"),
                         qid=key.get(n, {}).get("qid", "?"),
                         ankur=sets[arm]["ankur"][n - 1], labmate=sets[arm]["labmate"][n - 1],
                         note=notes[arm].get(n, ""))
                    for n in scored[arm]
                    if sets[arm]["ankur"][n - 1] != sets[arm]["labmate"][n - 1]]
        pairs_count = Counter("".join(sorted((d["ankur"], d["labmate"]))) for d in dis[arm])
        say(f"    {ARM_NAME[arm]}: {len(dis[arm])} of {len(scored[arm])}   pairs: "
            + (", ".join(f"{p[0]}/{p[1]} {c}" for p, c in pairs_count.most_common()) or "none"))
        for d in dis[arm]:
            say(f"      #{d['n']:02d}  {d['dataset']:<14}{d['qid']:<33} Ankur {d['ankur']}  "
                f"labmate {d['labmate']}")
            if d["note"]:
                say(f"           the labmate's note: {d['note']}")
        say("")

    # --- 8. what the result means (section 7) ------------------------------------
    say("  8. What the result means (pre-registration section 7, fixed before the run)")
    say("")
    both = all(primary[a]["passes"] for a in ARMS)
    for arm in ARMS:
        cons_k = pairs[arm]["labmate-consensus"]["kappa"]
        if not primary[arm]["passes"]:
            say(f"    {ARM_NAME[arm]}: kappa(Ankur, labmate) < {KAPPA_GATE:.2f}. Its mode "
                "labels count as NOT")
            say("      validated by an independent human. The per-label kappas and the")
            say("      disagreement list feed a revised label guide, fixed before 23g;")
            say("      23g's new sample, labelled by both, becomes the validation, and")
            say("      per-mode claims for this arm carry the caveat until then.")
        elif cons_k is None or cons_k < KAPPA_GATE:
            say(f"    {ARM_NAME[arm]}: passes, but kappa(labmate, consensus) < "
                f"{KAPPA_GATE:.2f}: reported as a")
            say("      caveat on the consensus Phase F used; 23g decides.")
        else:
            say(f"    {ARM_NAME[arm]}: passes; the labmate also agrees with the consensus "
                f"(kappa >= {KAPPA_GATE:.2f}).")
    if both:
        say("    Both arms pass: question 8 is closed. The paper reports kappa(Ankur,")
        say("    labmate) as the inter-annotator agreement; kappa(Ankur, Claude) is a")
        say("    secondary figure, labelled LLM-assisted, with section 4's caveats.")
    say("    Under any outcome the certified consensus is not changed and nothing is")
    say("    refitted (section 7).")
    say("")

    # --- the adjudication sheet (run 1) and the human consensus (run 2) ----------
    rule("-")
    say("  THE ADJUDICATION (section 8)")
    rule("-")
    sheet_text = adjudication_sheet(dis)
    sheet_status = write_once(ctx.p(OUT_ADJ), sheet_text.encode("utf-8"))
    say(f"    {sheet_status:<10} {OUT_ADJ}")
    say(f"               {len(dis['llada'])} LLaDA and {len(dis['dream'])} Dream items")
    result = dict(
        step=STEP, prereg=PREREG, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        lock1=info1, lock4=dict(reproduced=sum(g for _n, g in checks), of=len(checks)),
        settings=dict(gate=KAPPA_GATE, target=KAPPA_TARGET, boot_draws=BOOT_DRAWS,
                      boot_seed=BOOT_SEED, z=Z95, labels=list(LABELS),
                      llada_excluded=sorted(excluded)),
        label_sets={arm: {who: "".join(sets[arm][who]) for who in sets[arm]} for arm in ARMS},
        label_counts=label_counts, primary=primary, pairs=pairs,
        fleiss_dream=dict(kappa=fk, bootstrap=None if f_lo is None else [f_lo, f_hi],
                          undefined=f_skip),
        llada_sensitivity=sens, shares=shares,
        dream_borderline=dict(flagged=sorted(flagged), disagreements=d_dis, on_flagged=hit),
        disagreements=dis,
        adjudication=dict(sheet=OUT_ADJ, sheet_status=sheet_status,
                          sheet_sha256=sha256_bytes(sheet_text.encode("utf-8"))))
    code = 0
    if sheet_status == "conflict":
        say("    A DIFFERENT adjudication sheet already exists. It is never replaced;")
        say("    find what changed before anything else.")
        code = 1
    filled = ctx.p(IN_ADJ_FILLED)
    if code == 0 and not filled.is_file():
        say("    The filled sheet is not on the Volume yet")
        say(f"    ({IN_ADJ_FILLED}): the human")
        say("    consensus comes from run 2, after Ankur and the labmate adjudicate")
        say("    together.")
        result["human_consensus"] = None
    elif code == 0:
        code = human_consensus(ctx, filled, dis, sets, scored, excluded, info3, k18, result)
    say("")
    ctx.p(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    ctx.p(OUT_JSON).write_text(json.dumps(_clean(result), indent=1, sort_keys=True) + "\n",
                               encoding="utf-8")
    rule()
    say("  WRITTEN")
    say(f"    {OUT_REPORT}")
    say(f"    {OUT_JSON}")
    say(f"    {OUT_ADJ}")
    if result.get("human_consensus"):
        say(f"    {OUT_HUMAN}")
    say("")
    if code == 0:
        say("  STEP 23d-3 " + ("RUN 2 COMPLETE - the human consensus is written."
                                 if result.get("human_consensus") else
                                 "RUN 1 COMPLETE - kappa is reported; the adjudication is next."))
    rule()
    return finish(ctx, code)


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _pct_ci(v) -> str:
    _est, lo, hi = v
    return "" if lo is None or hi is None else f"[{100 * lo:5.1f}, {100 * hi:5.1f}]"


def human_consensus(ctx: Ctx, filled: Path, dis: Dict[str, List[dict]], sets: dict,
                    scored: Dict[str, List[int]], excluded: set, info3: dict, k18,
                    result: dict) -> int:
    """Run 2: LOCK 5, then the human consensus (Ankur + labmate), written once."""
    say("")
    rule("-")
    say("  LOCK 5 - the filled adjudication sheet")
    rule("-")
    data = filled.read_bytes()
    _sid, entries, problems = parse_adjudication(data.decode("utf-8-sig", errors="replace"))
    want = {(arm, d["n"]): d for arm in ARMS for d in dis[arm]}
    for k in sorted(set(want) - set(entries)):
        problems.append(f"{k[0]} #{k[1]:02d}: a disagreement missing from the sheet")
    for k in sorted(set(entries) - set(want)):
        problems.append(f"{k[0]} #{k[1]:02d}: on the sheet but not a disagreement")
    for k in sorted(set(entries) & set(want)):
        e, d = entries[k], want[k]
        if ((e["dataset"], e["qid"], e["ankur"], e["labmate"])
                != (d["dataset"], d["qid"], d["ankur"], d["labmate"])):
            problems.append(f"{k[0]} #{k[1]:02d}: the dataset, qid or a letter changed on "
                            "the sheet")
    say(f"    {filled.name}: {len(entries)} items, sha256 {sha256_bytes(data)[:16]}...")
    for prob in problems[:20]:
        say(f"      {prob}")
    if problems:
        say("    FAIL")
        say("")
        say("  LOCK 5 FAILED. The human consensus is not written; kappa above stands.")
        result["human_consensus"] = dict(lock5="FAIL", problems=problems[:50])
        return 1
    say("    PASS")
    say("")
    rows, tallies = [], {}
    for arm in ARMS:
        key = info3["keys"][arm]
        reasons, adopted = Counter(), Counter()
        for n in range(1, N_ITEMS + 1):
            a1, a3 = sets[arm]["ankur"][n - 1], sets[arm]["labmate"][n - 1]
            base = dict(arm=arm, n=n, dataset=key.get(n, {}).get("dataset", ""),
                        qid=key.get(n, {}).get("qid", ""), ankur=a1, labmate=a3)
            if arm == "llada" and n in excluded:
                rows.append(dict(base, human_consensus="", source="excluded", reason="",
                                 adopted=""))
            elif a1 == a3:
                rows.append(dict(base, human_consensus=a1, source="agreed", reason="",
                                 adopted="both"))
            else:
                e = entries[(arm, n)]
                who = "ankur" if e["agreed"] == a1 else "labmate" if e["agreed"] == a3 \
                    else "neither"
                reasons[e["reason"]] += 1
                adopted[who] += 1
                rows.append(dict(base, human_consensus=e["agreed"], source="adjudicated",
                                 reason=e["reason"], adopted=who))
        tallies[arm] = dict(reasons=dict(reasons), adopted=dict(adopted))
    fields = ("arm", "n", "dataset", "qid", "ankur", "labmate", "human_consensus", "source",
              "reason", "adopted")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    status = write_once(ctx.p(OUT_HUMAN), buf.getvalue().encode("utf-8"))
    say("  THE HUMAN CONSENSUS (Ankur + labmate) - for 23g and 23h (S8)")
    say("")
    summary = {}
    for arm in ARMS:
        hc = {r["n"]: r["human_consensus"] for r in rows
              if r["arm"] == arm and r["source"] != "excluded"}
        items = scored[arm]
        c = counts([hc[n] for n in items])
        cert = [sets[arm]["consensus"][n - 1] for n in items]
        k_cert = k18.kappa_from([hc[n] for n in items], cert)[0]
        same = sum(1 for n, x in zip(items, cert) if hc[n] == x)
        summary[arm] = dict(counts=c, kappa_vs_certified=k_cert, same_as_certified=same,
                            n=len(items), **tallies[arm])
        adopted = tallies[arm]["adopted"]
        say(f"    {ARM_NAME[arm]:<6} " + "  ".join(f"{l} {c[l]:2d}" for l in LABELS)
            + f"   ({len(items)} items)")
        say(f"           adjudicated {sum(adopted.values())}: Ankur's letter "
            f"{adopted.get('ankur', 0)}, the labmate's {adopted.get('labmate', 0)}, "
            f"neither {adopted.get('neither', 0)}")
        say("           reasons: " + (", ".join(f"{REASON_SHORT[r]} ({r}) {k}"
                                                for r, k in sorted(tallies[arm]["reasons"].items()))
                                      or "none"))
        say(f"           the same as the certified consensus on {same} / {len(items)}, kappa "
            + ("n/a" if k_cert is None else f"{k_cert:.3f}"))
    say("")
    say("    'The same as the certified consensus' is information only: the certified")
    say("    consensus is not changed (section 7).")
    say(f"    {status:<10} {OUT_HUMAN}")
    result["human_consensus"] = dict(lock5="PASS", filled_sha256=sha256_bytes(data),
                                     status=status, summary=summary)
    if status == "conflict":
        say("    A DIFFERENT human consensus already exists. It is never replaced: if")
        say("    the adjudication was redone on purpose, move the old file aside first.")
        return 1
    return 0


# ===========================================================================
#  Regression tests:  python scripts/step23d_kappa.py --test
# ===========================================================================
MODES_17D = ("locked_in", "inconsistent", "interleaving", "echo", "untestable", "degenerate")

# The labmate's synthetic sheets in --test: Ankur's letters with these items
# changed. LLaDA: four scored changes and #11 (never scored), so its gate
# passes; Dream: twenty changes, so its kappa falls below 0.61 and the gate
# fails - both branches run. Four of Dream's changes sit on Claude's borderline
# items (#12, #27, #33, #51).
_TEST_FLIPS = {
    "llada": {3: "L", 9: "C", 11: "C", 24: "X", 40: "I"},
    "dream": {2: "X", 5: "C", 8: "I", 12: "C", 14: "L", 17: "C", 20: "I", 22: "X",
              27: "L", 30: "C", 33: "I", 36: "L", 41: "X", 44: "C", 46: "I", 50: "L",
              51: "I", 55: "X", 58: "I", 60: "C"},
}
_TEST_NOTE = ("dream", 12, "hard to read")          # one note, on a changed item


def _synthetic_repo(root: Path) -> Ctx:
    """A tiny repo built by 23d-1's own test fixture and BUILD (so the reference
    JSON is 23d-1's), plus what 23d-3 adds: step 17d's Dream modes, a 23d-2
    design, the two sealed sheets and a manifest over 23d-3's frozen tables."""
    p23 = load_script(REPO / SCRIPT_23D1, "p23")
    ctx1 = p23._synthetic_repo(root, REPO / SCRIPT_18C)
    with contextlib.redirect_stdout(io.StringIO()):
        code = p23.build(ctx1)
    if code != 0:
        raise RuntimeError("23d-1's build failed on its own synthetic repo")
    for rel in (SCRIPT_23D1, SCRIPT_23D2):
        shutil.copyfile(REPO / rel, root / rel)
    # LLaDA key: some items in 10c's forced-in stratum R (multiples of 5 or 7)
    key = read_csv(root / IN_LLADA_KEY)
    for r in key:
        n = int(r["n"])
        r["code_label"] = "locked_in" if n % 5 == 0 else "interleaving" if n % 7 == 0 \
            else "inconsistent"
    with open(root / IN_LLADA_KEY, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    # step 17d's Dream modes: the 60 sheet items, more wrong answers, correct ones
    rows = [dict(qid=f"q{n:05d}", mode=MODES_17D[n % len(MODES_17D)], correct="False")
            for n in range(1, N_ITEMS + 1)]
    rows += [dict(qid=f"z{k:05d}", mode=MODES_17D[k % 3], correct="False") for k in range(300)]
    rows += [dict(qid=f"c{k:05d}", mode="correct", correct="True") for k in range(100)]
    with open(root / IN_DREAM_MODES, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["qid", "mode", "correct"])
        w.writeheader()
        w.writerows(rows)
    # 23d-2's design, as its build writes it
    strata = {n: ("R" if n % 5 == 0 or n % 7 == 0 else "O")
              for n in range(1, N_ITEMS + 1) if n not in p23.LLADA_EXCLUDED}
    labelled = Counter(strata.values())
    pop_l = {"R": 30, "O": 240}
    pop_d = Counter(r["mode"] for r in rows if r["mode"] in MODES_17D)
    audits = dict(design=dict(
        llada=dict(population=pop_l, labelled=dict(labelled),
                   weights={s: pop_l[s] / labelled[s] for s in labelled},
                   items={str(n): s for n, s in strata.items()}, unlabelled=[11]),
        dream=dict(population=dict(pop_d), n_wrong=sum(pop_d.values()),
                   items={str(n): MODES_17D[n % len(MODES_17D)]
                          for n in range(1, N_ITEMS + 1)})))
    (root / IN_AUDITS_JSON).write_text(json.dumps(audits, indent=1, sort_keys=True) + "\n",
                                       encoding="utf-8")
    # the labmate's two sheets, saved as Windows Notepad saves them (BOM, CRLF)
    ref = json.loads((root / IN_REF_JSON).read_text(encoding="utf-8"))
    sealed = {}
    for arm in ARMS:
        sheet = SHEET_OF[arm]
        letters = [_TEST_FLIPS[arm].get(n, x) for n, x in enumerate(ref[arm]["ankur"].split(), 1)]
        text = p23.answer_template(sheet)
        for n, l in enumerate(letters, 1):
            note = f"  {_TEST_NOTE[2]}" if (arm, n) == _TEST_NOTE[:2] else ""
            text = text.replace(f"{n:02d} [ ]  note:", f"{n:02d} [{l}]  note:{note}", 1)
        data = codecs.BOM_UTF8 + text.replace("\n", "\r\n").encode("utf-8")
        path = root / SEALED[sheet]["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        sealed[sheet] = dict(path=SEALED[sheet]["path"], sha256=sha256_bytes(data),
                             counts=counts(letters), letters="".join(letters))
    pinned = {rel: content_sha(root / rel) for rel in PINNED_SCRIPTS}
    ctx = Ctx(root=root, manifest=root / "outputs" / "tables" / freeze.MANIFEST_NAME,
              sealed=sealed, pinned=pinned)
    _write_manifest(ctx)
    return ctx


def _write_manifest(ctx: Ctx) -> None:
    """A step-23c-shaped manifest over 23d-3's frozen tables (rewritten after tampering)."""
    outputs = {r: dict(sha256=freeze.sha256_file(ctx.p(r))[0], bytes=ctx.p(r).stat().st_size)
               for r in FROZEN_INPUTS}
    manifest = dict(schema=freeze.SCHEMA_VERSION, frozen_by=freeze.FREEZE_STEP,
                    outputs=outputs, raw_caches={},
                    code=dict(src={}, scripts={SCRIPT_18C: freeze.sha256_file(
                        ctx.p(SCRIPT_18C))[0]}))
    ctx.manifest.write_text(json.dumps(manifest), encoding="utf-8")


def _quiet(fn, *args):
    """Run fn with stdout captured; the report lines of the run are returned too."""
    _lines.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = fn(*args)
    return code, list(_lines), buf.getvalue()


def _fill(sheet: str, agreed_for, reason_for) -> str:
    """The adjudication sheet as Ankur and the labmate would fill it in."""
    out = []
    for line in sheet.splitlines():
        m = _ADJ_ITEM.match(line)
        if m:
            arm, n, a1, a3 = m.group(2), int(m.group(3)), m.group(6), m.group(7)
            line = line.replace("agreed [ ]  reason ( )",
                                f"agreed [{agreed_for(arm, n, a1, a3)}]  "
                                f"reason ({reason_for(arm, n)})")
        out.append(line)
    return "\n".join(out) + "\n"


def _test() -> int:
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {'PASS' if good else 'FAIL'}  {name}" + (f"   [{detail}]" if detail and not good
                                                           else ""))

    print("Step 23d-3 regression tests")
    print("")
    for rel in (SCRIPT_18C, SCRIPT_23D1, SCRIPT_23D2):
        if not (REPO / rel).is_file():
            print(f"  {rel} not found - the tests import the step-18c and 23d scripts.")
            return 1
    k18 = load_script(REPO / SCRIPT_18C, "k18")
    a23 = load_script(REPO / SCRIPT_23D2, "a23")
    print("  This machine's scripts:")
    for rel, want in PINNED_SCRIPTS.items():
        check(f"{rel} is the shipped version", content_sha(REPO / rel) == want)
    check("the sealed letters match the sealed counts",
          all(counts(v["letters"]) == v["counts"] and len(v["letters"]) == N_ITEMS
              for v in SEALED.values()))
    print("")
    print("  The statistics on known answers (LOCK 4 runs the same cases):")
    for name, good in known_answers(k18, a23):
        check(name, good)
    print("")

    td = tempfile.TemporaryDirectory()
    base = Path(td.name) / "repo"
    ctx = _synthetic_repo(base)
    ref = json.loads(ctx.p(IN_REF_JSON).read_text(encoding="utf-8"))
    ank = {arm: ref[arm]["ankur"].split() for arm in ARMS}
    lab = {arm: list(ctx.sealed[SHEET_OF[arm]]["letters"]) for arm in ARMS}
    items = {"llada": [n for n in range(1, N_ITEMS + 1) if n != 11],
             "dream": list(range(1, N_ITEMS + 1))}
    want_dis = {arm: [n for n in items[arm] if ank[arm][n - 1] != lab[arm][n - 1]]
                for arm in ARMS}
    print("  The whole step on a synthetic repo (23d-1's own fixture and build):")
    check("the fixture: every change differs from Ankur's letter; 4 + 20 scored ones",
          all(_TEST_FLIPS[a][n] != ank[a][n - 1] for a in ARMS for n in _TEST_FLIPS[a])
          and [len(want_dis[a]) for a in ARMS] == [4, 20],
          str({a: len(v) for a, v in want_dis.items()}))
    code, lines, _out = _quiet(build, ctx)
    text = "\n".join(lines)
    check("run 1 passes every LOCK and completes",
          code == 0 and "RUN 1 COMPLETE" in text, next((l for l in lines if "FAIL" in l), ""))
    check("every report line fits in 80 characters",
          max(len(l) for l in lines) <= 80, str(max(lines, key=len)))
    res = json.loads(ctx.p(OUT_JSON).read_text(encoding="utf-8")) if code == 0 else {}
    if res:
        k_want = {arm: k18.kappa_from([ank[arm][n - 1] for n in items[arm]],
                                      [lab[arm][n - 1] for n in items[arm]])[0] for arm in ARMS}
        prim = res["primary"]
        check("kappa(Ankur, labmate) per arm is 18c's kappa on the scored items (59 / 60)",
              all(abs(prim[a]["kappa"] - k_want[a]) < 1e-12 for a in ARMS)
              and prim["llada"]["n"] == 59 and prim["dream"]["n"] == 60, str(k_want))
        check("the LLaDA change on #11 is not counted (never scored)",
              prim["llada"]["agreed"] == 59 - 4 and prim["dream"]["agreed"] == 60 - 20)
        check("the gate: LLaDA passes, Dream fails (both branches exercised)",
              prim["llada"]["passes"] and not prim["dream"]["passes"]
              and "FAIL" in prim["dream"]["verdict"] and 0.3 < k_want["dream"] < 0.61,
              f"{k_want}")
        check("the quoted lower bound is the wider of the analytic and bootstrap ones",
              all(abs(prim[a]["quoted_lo"] - min(prim[a]["analytic"][0], prim[a]["bootstrap"][0]))
                  < 1e-12 for a in ARMS))
        s = res["pairs"]["dream"]["ankur-labmate"]
        check("PABAK is the four-label form", abs(s["pabak"] - (4 * s["po"] - 1) / 3) < 1e-12)
        check("the confusion matrix holds every item once, its margins the label counts",
              sum(sum(r.values()) for r in s["confusion"].values()) == 60
              and all(sum(s["confusion"][i].values()) == s["counts_a"][i] for i in LABELS)
              and s["counts_a"] == counts(ank["dream"]) and s["counts_b"] == counts(lab["dream"]))
        cons = {arm: ref[arm]["consensus"].split() for arm in ARMS}
        claude = {"llada": ref["llada"]["claude_first_pass"].split(),
                  "dream": ref["dream"]["claude"].split()}
        good = True
        for arm in ARMS:
            for (a, b), (x, y) in ((("labmate", "consensus"), (lab[arm], cons[arm])),
                                   (("labmate", "claude"), (lab[arm], claude[arm])),
                                   (("ankur", "claude"), (ank[arm], claude[arm]))):
                k = k18.kappa_from([x[n - 1] for n in items[arm]], [y[n - 1] for n in items[arm]])[0]
                good = good and abs(res["pairs"][arm][f"{a}-{b}"]["kappa"] - k) < 1e-12
        check("secondary pairs (labmate-consensus, labmate-Claude first pass, Ankur-Claude) "
              "as 18c computes them", good)
        check("Fleiss' kappa for Dream's three annotators is reported",
              res["fleiss_dream"]["kappa"] is not None
              and abs(res["fleiss_dream"]["kappa"] - fleiss_kappa(
                  [ank["dream"], claude["dream"], lab["dream"]])) < 1e-12)
        sens = res["llada_sensitivity"]
        clean = [n for n in items["llada"]
                 if n not in {10, 16, 33, 9, 12, 20, 22, 24, 36, 38, 48}]
        k_clean = k18.kappa_from([ank["llada"][n - 1] for n in clean],
                                 [lab["llada"][n - 1] for n in clean])[0]
        check("LLaDA sensitivity: n = 59, 56 and 48; the clean subset's kappa by hand",
              [v["n"] for v in sens] == [59, 56, 48] and sens[2]["items"] == clean
              and abs(sens[2]["kappa"] - k_clean) < 1e-12, str([v["n"] for v in sens]))
        sh = res["shares"]
        check("weighted shares sum to 1 for both sets on both arms",
              all(abs(sum(v[0] for v in sh[a][w].values()) - 1) < 1e-9
                  for a in ARMS for w in ("labmate", "consensus")))
        w_r, w_o = 30 / 19, 240 / 40                  # the fixture: R 19 labelled, O 40
        num = sum((w_r if (n % 5 == 0 or n % 7 == 0) else w_o)
                  for n in items["llada"] if lab["llada"][n - 1] == "L")
        check("LLaDA weighted share of L by hand (N / n per stratum)",
              abs(sh["llada"]["labmate"]["L"][0] - num / (19 * w_r + 40 * w_o)) < 1e-12)
        pop = Counter(MODES_17D[n % 6] for n in range(1, 61))
        pop.update(MODES_17D[k % 3] for k in range(300))
        est = sum(pop[m] / sum(pop.values())
                  * sum(1 for n in range(1, 61) if MODES_17D[n % 6] == m
                        and lab["dream"][n - 1] == "L") / 10 for m in MODES_17D)
        check("Dream stratified share of L by hand (step-17d strata, 10 items each)",
              abs(sh["dream"]["labmate"]["L"][0] - est) < 1e-12 and sh["dream_coverage"] == [1.0])
        flagged = {12, 27, 28, 33, 39, 43, 47, 48, 51, 56, 57}
        check("Dream borderline: disagreements on the 11 flagged items counted",
              res["dream_borderline"]["on_flagged"] == sorted(set(want_dis["dream"]) & flagged)
              == [12, 27, 33, 51])
        check("the disagreement lists hold exactly the changed items, and the note",
              [d["n"] for d in res["disagreements"]["llada"]] == want_dis["llada"] == [3, 9, 24, 40]
              and [d["n"] for d in res["disagreements"]["dream"]] == want_dis["dream"]
              and [d["note"] for d in res["disagreements"]["dream"] if d["note"]]
              == [_TEST_NOTE[2]])
        sheet = ctx.p(OUT_ADJ).read_text(encoding="utf-8")
        _sid, entries, probs = parse_adjudication(sheet)
        check("the adjudication sheet lists all 24 disagreements, unfilled",
              len(entries) == 24 and len(probs) == 48 and sheet.isascii())
        check("run 1 says the human consensus comes from run 2",
              res["human_consensus"] is None and not ctx.p(OUT_HUMAN).exists())
        def numbers(r):                               # all but the time and file status
            out = {k: v for k, v in r.items() if k != "created"}
            out["adjudication"] = {k: v for k, v in r["adjudication"].items()
                                   if k != "sheet_status"}
            return out
        code2, lines2, _o = _quiet(build, ctx)
        res2 = json.loads(ctx.p(OUT_JSON).read_text(encoding="utf-8"))
        check("a rerun reproduces every number and leaves the sheet unchanged",
              code2 == 0 and numbers(res2) == numbers(res)
              and res2["adjudication"]["sheet_status"] == "unchanged"
              and any("unchanged" in l and OUT_ADJ in l for l in lines2))

        # --- run 2: the sheet filled as Ankur and the labmate would ------------
        def agreed_for(arm, n, a1, a3):
            if (arm, n) == ("dream", 36):
                return "C"                            # neither's letter (X vs L)
            letter = a1 if n % 2 else a3
            return letter.lower() if n == 3 else letter
        filled = _fill(sheet, agreed_for, lambda arm, n: "DPHS"[n % 4])
        fpath = ctx.p(IN_ADJ_FILLED)
        fpath.write_bytes(filled.replace("\n", "\r\n").encode("utf-8"))
        code_c, _l, out_c = _quiet(check_adjudication, str(fpath))
        check("--check-adjudication accepts the filled sheet (CRLF, a lower-case letter)",
              code_c == 0 and "READY" in out_c and "NOT READY" not in out_c, out_c[-200:])
        code_e, _l, out_e = _quiet(check_adjudication, str(ctx.p(OUT_ADJ)))
        check("--check-adjudication rejects the empty one", code_e == 1 and "NOT READY" in out_e)
        mangled = Path(td.name) / "mangled.txt"
        rows_f = filled.splitlines()
        i = next(i for i, l in enumerate(rows_f) if l.startswith("B dream #"))
        rows_f[i] = re.sub(r"agreed \[(\w)\]", r"agreed [ ] \1", rows_f[i])
        mangled.write_text("\n".join(rows_f) + "\n", encoding="utf-8")
        code_m, _l, out_m = _quiet(check_adjudication, str(mangled))
        check("--check-adjudication catches an item line changed beyond its [ ] and ( )",
              code_m == 1 and "announces" in out_m, out_m[-300:])
        utf16 = Path(td.name) / "utf16.txt"
        utf16.write_bytes(filled.encode("utf-16"))
        code_u, _l, out_u = _quiet(check_adjudication, str(utf16))
        check("--check-adjudication names a sheet saved as UTF-16",
              code_u == 1 and "UTF-16" in out_u)
        code3, lines3, _o = _quiet(build, ctx)
        res3 = json.loads(ctx.p(OUT_JSON).read_text(encoding="utf-8"))
        hc = read_csv(ctx.p(OUT_HUMAN)) if ctx.p(OUT_HUMAN).exists() else []
        by = {(r["arm"], int(r["n"])): r for r in hc}
        check("run 2 passes LOCK 5 and writes the human consensus (120 rows)",
              code3 == 0 and (res3.get("human_consensus") or {}).get("lock5") == "PASS"
              and len(hc) == 120 and "RUN 2 COMPLETE" in "\n".join(lines3),
              next((l for l in lines3 if "FAIL" in l), ""))
        check("run 2 leaves kappa exactly as run 1 reported it",
              res3["primary"] == res["primary"] and res3["pairs"] == res["pairs"])
        check("human consensus: agreed items keep the shared letter; #11 stays excluded",
              by[("llada", 1)]["source"] == "agreed"
              and by[("llada", 1)]["human_consensus"] == ank["llada"][0]
              and by[("llada", 11)]["source"] == "excluded"
              and by[("llada", 11)]["human_consensus"] == "")
        check("human consensus: each adjudicated letter, whose it was, and the reason",
              by[("llada", 3)]["human_consensus"] == ank["llada"][2]
              and by[("llada", 3)]["adopted"] == "ankur"
              and by[("llada", 24)]["human_consensus"] == lab["llada"][23]
              and by[("llada", 24)]["adopted"] == "labmate"
              and by[("dream", 36)]["human_consensus"] == "C"
              and by[("dream", 36)]["adopted"] == "neither"
              and by[("dream", 36)]["reason"] == "D" and by[("dream", 14)]["reason"] == "H"
              and by[("dream", 51)]["reason"] == "S"
              and sum(1 for r in hc if r["source"] == "adjudicated") == 24)
        summ = res3["human_consensus"]["summary"]
        check("the run-2 summary counts the adjudication",
              sum(summ["dream"]["adopted"].values()) == 20
              and summ["dream"]["adopted"].get("neither") == 1
              and summ["llada"]["n"] == 59 and summ["dream"]["n"] == 60)
        code4, lines4, _o = _quiet(build, ctx)
        check("a further rerun leaves the human consensus unchanged",
              code4 == 0 and any("unchanged" in l and OUT_HUMAN in l for l in lines4))
        fpath.write_text(filled.replace("reason (H)", "reason (S)", 1), encoding="utf-8")
        code5, lines5, _o = _quiet(build, ctx)
        check("a changed adjudication never replaces the human consensus",
              code5 == 1 and any("never replaced" in l for l in lines5))
    print("")
    print("  Each LOCK stops a broken input, and writes nothing but the report:")

    def work_copy(name: str) -> Ctx:
        work = Path(td.name) / name
        shutil.copytree(base, work)
        wctx = Ctx(root=work, manifest=work / "outputs" / "tables" / freeze.MANIFEST_NAME,
                   sealed={c: dict(v) for c, v in ctx.sealed.items()},
                   pinned=dict(ctx.pinned))
        for rel in (OUT_REPORT, OUT_JSON, OUT_ADJ, OUT_HUMAN, IN_ADJ_FILLED):
            if wctx.p(rel).exists():
                wctx.p(rel).unlink()
        return wctx

    def broken(tamper, lock: str, refreeze: bool = False):
        wctx = work_copy(f"case_{len(list(Path(td.name).iterdir()))}")
        tamper(wctx)
        if refreeze:
            _write_manifest(wctx)
        code, lines, _o = _quiet(build, wctx)
        text = "\n".join(lines)
        stopped = (code == 1 and f"{lock} FAILED" in text and not wctx.p(OUT_JSON).exists()
                   and not wctx.p(OUT_ADJ).exists() and wctx.p(OUT_REPORT).exists())
        return stopped, next((l for l in lines if "FAILED" in l), "no stop")

    def change_sheet(c):
        p = c.p(SEALED["B"]["path"])
        p.write_bytes(p.read_bytes().replace(b"[L]", b"[C]", 1))
    check("a sheet that is not the sealed file stops at LOCK 1", *broken(change_sheet, "LOCK 1"))

    def missing_sheet(c):
        c.p(SEALED["A"]["path"]).unlink()
    check("a sealed sheet not on the Volume stops at LOCK 1", *broken(missing_sheet, "LOCK 1"))

    def edit_table(c):
        p = c.p(IN_DREAM_MODES)
        p.write_text(p.read_text(encoding="utf-8").replace("q00002", "q00002x", 1),
                     encoding="utf-8")
    check("a frozen table changed after the freeze stops at LOCK 1", *broken(edit_table, "LOCK 1"))

    def edit_18c(c):
        p = c.p(SCRIPT_18C)
        p.write_text(p.read_text(encoding="utf-8").replace("KAPPA_GATE = 0.61",
                                                           "KAPPA_GATE = 0.60", 1),
                     encoding="utf-8")
    check("an edited step-18c script stops at LOCK 1", *broken(edit_18c, "LOCK 1"))

    def edit_23d1(c):
        p = c.p(SCRIPT_23D1)
        p.write_text(p.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    check("an edited 23d-1 script stops at LOCK 1", *broken(edit_23d1, "LOCK 1"))

    crlf = work_copy("crlf")
    for rel in (SCRIPT_23D1, SCRIPT_23D2):
        crlf.p(rel).write_bytes(crlf.p(rel).read_bytes().replace(b"\n", b"\r\n"))
    passed, lines_crlf, _o = _quiet(lambda c: lock1(c)[0], crlf)
    check("pinned scripts saved with Windows line endings still pass LOCK 1",
          passed, next((l for l in lines_crlf if "DIFFERS" in l), ""))

    def swapped_letters(c):
        letters = list(c.sealed["A"]["letters"])
        j = next(j for j in range(1, N_ITEMS) if letters[j] != letters[0])
        letters[0], letters[j] = letters[j], letters[0]
        c.sealed["A"]["letters"] = "".join(letters)     # same counts, other items
    check("a sheet whose letters are not the pasted ones (same counts) stops at LOCK 2",
          *broken(swapped_letters, "LOCK 2"))

    def empty_item(c):
        p = c.p(SEALED["B"]["path"])
        data = p.read_bytes()
        data = data[:data.index(b"07 [") + 4] + data[data.index(b"07 [") + 5:]
        p.write_bytes(data)
        c.sealed["B"]["sha256"] = sha256_bytes(data)    # as if this file had been sealed
    check("a sealed sheet with an empty item stops at LOCK 2", *broken(empty_item, "LOCK 2"))

    def edit_ref(c):
        p = c.p(IN_REF_JSON)
        ref_ = json.loads(p.read_text(encoding="utf-8"))
        letters = ref_["dream"]["ankur"].split()
        letters[0] = "X" if letters[0] != "X" else "L"
        ref_["dream"]["ankur"] = " ".join(letters)
        p.write_text(json.dumps(ref_, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    check("a reference set that is not the certified one stops at LOCK 3",
          *broken(edit_ref, "LOCK 3"))

    def edit_hand(c):
        rows = read_csv(c.p(IN_HAND_EVAL))
        for r in rows:
            if r["arm"] == "dream" and r["n"] == "5":
                r["consensus"] = "X" if r["consensus"] != "X" else "L"
        with open(c.p(IN_HAND_EVAL), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    check("a hand evaluation with another consensus (re-frozen) stops at LOCK 3",
          *broken(edit_hand, "LOCK 3", refreeze=True))

    def edit_design(c):
        p = c.p(IN_AUDITS_JSON)
        au = json.loads(p.read_text(encoding="utf-8"))
        au["design"]["llada"]["items"]["5"] = "O"
        p.write_text(json.dumps(au), encoding="utf-8")
    check("a 23d-2 design that disagrees with the frozen key stops at LOCK 3",
          *broken(edit_design, "LOCK 3"))

    def edit_weights(c):
        p = c.p(IN_AUDITS_JSON)
        au = json.loads(p.read_text(encoding="utf-8"))
        au["design"]["llada"]["weights"]["R"] *= 1.5
        p.write_text(json.dumps(au), encoding="utf-8")
    check("23d-2 weights that are not N / n stop at LOCK 3", *broken(edit_weights, "LOCK 3"))

    def wrong_stat(c):
        p = c.p(SCRIPT_23D2)
        p.write_text(p.read_text(encoding="utf-8").replace(
            "observed += weight * rows.sum(axis=0)", "observed += rows.sum(axis=0)", 1),
            encoding="utf-8")
        c.pinned[SCRIPT_23D2] = content_sha(p)          # as if this version were shipped
    check("a wrong statistics function (weights ignored) stops at LOCK 4",
          *broken(wrong_stat, "LOCK 4"))

    # --- LOCK 5: the filled adjudication sheet ------------------------------------
    sheet = (base / OUT_ADJ).read_text(encoding="utf-8")
    good_fill = _fill(sheet, lambda arm, n, a1, a3: a1, lambda arm, n: "D")

    def lock5_case(text: str):
        wctx = work_copy(f"lock5_{len(list(Path(td.name).iterdir()))}")
        wctx.p(IN_ADJ_FILLED).parent.mkdir(parents=True, exist_ok=True)
        wctx.p(IN_ADJ_FILLED).write_text(text, encoding="utf-8")
        code, lines, _o = _quiet(build, wctx)
        return (code == 1 and any("LOCK 5 FAILED" in l for l in lines)
                and not wctx.p(OUT_HUMAN).exists() and wctx.p(OUT_JSON).exists()
                and wctx.p(OUT_ADJ).exists()), lines

    good, _l = lock5_case(good_fill.replace("reason (D)", "reason ( )", 1))
    check("an adjudication item without a reason stops at LOCK 5; kappa stands", good)
    extra = "B dream #01  hotpotqa  q00001  Ankur L  labmate L  agreed [L]  reason (S)\n"
    good, lines_x = lock5_case(good_fill + extra)
    check("an adjudicated item that was no disagreement stops at LOCK 5",
          good and any("not a disagreement" in l for l in lines_x))
    d0 = next(e for (arm, _n), e in sorted(parse_adjudication(sheet)[1].items())
              if arm == "dream")
    other = next(l for l in LABELS if l not in (d0["ankur"], d0["labmate"]))
    rows_g = good_fill.splitlines()
    i = next(i for i, l in enumerate(rows_g) if l.startswith(f"B dream #{d0['n']:02d} "))
    rows_g[i] = rows_g[i].replace(f"Ankur {d0['ankur']} ", f"Ankur {other} ", 1)
    good, lines_c = lock5_case("\n".join(rows_g) + "\n")
    check("a letter changed on the adjudication sheet stops at LOCK 5",
          good and any("a letter changed" in l for l in lines_c))
    td.cleanup()
    print("")
    print("  ALL TESTS PASSED" if ok else "  SOME TESTS FAILED")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 23d-3: kappa between Ankur and the "
                                             "labmate, then the human consensus")
    ap.add_argument("--test", action="store_true", help="regression tests, no data")
    ap.add_argument("--check-adjudication", metavar="FILE",
                    help="is a filled adjudication sheet complete? (compares nothing)")
    args = ap.parse_args(argv)
    if args.test:
        return _test()
    if args.check_adjudication:
        return check_adjudication(args.check_adjudication)
    return build(Ctx(root=config.REPO_ROOT))


if __name__ == "__main__":
    sys.exit(main())
