#!/usr/bin/env python3
"""
Step 23f, run 1 - Frozen and Chimera on the exploration slice (LLaDA TriviaQA)
=============================================================================

    python scripts/step23f_explore.py --test                      laptop, no data
    modal run modal_app.py::run_cpu --script step23f_explore.py   Modal, ~10-20 min

CPU only, free. Reads the 3,750 LLaDA TriviaQA trajectories, two frozen tables,
the TriviaQA records (golds and questions) and the LLaDA tokenizer - no model.
No detector score is read. The definitions, the slice and what is printed were
fixed in claude/step23e-preregistration.md before this script existed.

Why this step exists
--------------------
Decision R2 (2026-09-30): define new error categories that only a diffusion
model can make, on the trajectories Phase C already recorded.

  Frozen    the model's own final prediction of the answer holds the gold,
            but the committed tokens - which the sampler never revisits - do
            not. Strong form (F-s): an interleaving answer whose gold the
            answer span's shadow guess holds in EACH of the last 3 rounds.
            Weak form (F-w): late regret - disagreement with committed tokens
            in rounds 56-63 - above a label-free cut.
  Chimera   (exploratory) the committed answer splices two answers the model
            held earlier, without ever holding the splice itself.

Run 1 computes them on the EXPLORATION slice only, LLaDA TriviaQA, and prints
what 23e section 5 lists: counts, overlaps with the five modes, a provisional
weak-form cut, and 10 examples plus 10 near-misses per flag. Ankur and Claude
read them; at most one amendment may follow, written into the pre-registration
before run 2 computes all four cells. No other slice is computed here.

THE LOCKS - nothing but this report is written unless all three pass
  LOCK 1  the inputs are the frozen ones: both tables, every data/raw cache and
          the slice's trajectories (nothing new among them); config holds the
          certified seed and decoder; and the code is the frozen code EXTENDED:
          the three modules step 23f edits add exactly the planned objects and
          change none (step 23c's object-level fingerprints), and every other
          module this step imports is unchanged
  LOCK 2  the new functions give the known answers of hand-built cases
  LOCK 3  the certified checks, re-run on this slice:
            classify() reproduces every stored wrong answer's mode (M3 and M0),
            gate 2's M3 and M0 flags recomputed from the trajectories equal
            step18f_final_modes.csv, features.compute() equals step 19c's
            matrix exactly, and every trajectory rebuilds its final answer and
            carries the LLaDA decoder (64 / 64 / 32)

OUTPUTS
  outputs/tables/step23f_explore.csv    one row per LLaDA TriviaQA answer
  outputs/tables/step23f_explore.json   every count, the cut, the checks
  outputs/step23f_explore.txt           this report, with the examples
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import random
import shutil
import sys
import tempfile
import textwrap
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
try:
    from src import config
    from src import features
    from src import freeze
    from src import gold_match as gm
    from src import label_failure_mode as lfm
    from src import logging_patch
except ImportError as exc:                                  # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    print("Are the three step-23f modules saved in src/, next to src/config.py?")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Pre-registered settings (claude/step23e-preregistration.md)
# ---------------------------------------------------------------------------
STEP = "23f run 1"
PREREG = "claude/step23e-preregistration.md"
ARM, DATASET = "llada", "triviaqa"     # the exploration slice (section 5)
EXPECTED = (3750, 2315)                # rows and wrong answers, step 18f's LOCK 1
PHASEC_WANT = 3750                     # load_records(n = 2 x want) -> clean -> first want
DECODER = (64, 64, 32)                 # LLaDA: gen_length, steps, block_length
GATE_RULE = "M3"                       # gate 2 as adopted by step 18f
EXAMPLE_SEED = 20260909                # section 5: seeded examples and near-misses
N_EXAMPLES = 10
N_UNTESTABLE = 5                       # frozen-untestable shown too (information)
NEAR_QUANTILE = 90.0                   # F-w near-miss: above p90, not above the cut
WORKERS = 32
PROGRESS_EVERY = 500

CONFIG_EXPECTED = dict(SEED=20260909, RUN_TAG="g64s64b32", GEN_LENGTH=64,
                       DENOISING_STEPS=64, BLOCK_LENGTH=32)

# ---------------------------------------------------------------------------
#  Inputs and outputs, relative to the repo root
# ---------------------------------------------------------------------------
IN_MODES = "outputs/tables/step18f_final_modes.csv"
IN_FEATURES = "outputs/tables/step19c_features.csv"
FROZEN_INPUTS = (IN_MODES, IN_FEATURES)
TRAJ_SUBDIR = f"data/trajectories/phasec/{config.RUN_TAG}/{DATASET}"

OUT_CSV = "outputs/tables/step23f_explore.csv"
OUT_JSON = "outputs/tables/step23f_explore.json"
OUT_REPORT = "outputs/step23f_explore.txt"

# ---------------------------------------------------------------------------
#  The code step 23f may differ from the freeze by - exactly this, nothing else
# ---------------------------------------------------------------------------
TARGETS: Dict[str, Dict[str, object]] = {
    "src/gold_match.py": dict(
        added=frozenset({"= SPECIAL_PIECE_RE", "= WORD_START_MARKERS",
                         "def special_token_ids", "def answer_span_end",
                         "def span_shadow_texts", "def round_matches",
                         "def held_at_end", "def gold_in_question", "def word_starts"}),
        other=()),
    "src/features.py": dict(
        added=frozenset({"= LATE_ROUNDS", "def late_regret_pairs", "def late_regret"}),
        other=()),
    "src/label_failure_mode.py": dict(
        added=frozenset({"= CALIBRATED", "def classify_calibrated", "= FLAG_MODES",
                         "= FROZEN_K", "= FROZEN_K_SENSITIVITY", "= FROZEN_STATUSES",
                         "= WEAK_QUANTILE", "= CHIMERA_HOLD", "def frozen_status",
                         "def weak_frozen_cut", "def weak_frozen", "def chimera_rounds",
                         "def held_states", "def word_index", "def chimera"}),
        other=("import numpy as np",)),
}
# Modules this step imports that step 23f does NOT edit: any status but
# "changed" or "removed" passes (a text-only or additive edit cannot alter them).
IMPORTED = ("src/config.py", "src/freeze.py", "src/logging_patch.py",
            "src/data.py", "src/data_quality.py")

MODES = lfm.MODES
LATE = features.LATE_ROUNDS

_lines: List[str] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    _lines.append(text)


def rule(char: str = "=") -> None:
    say(char * 78)


def wrapped(label: str, text: str, indent: int = 5, width: int = 78) -> None:
    """One labelled, wrapped field of an example: `label` then `text`."""
    head = " " * indent + f"{label:<5}"
    body = textwrap.wrap(" ".join(str(text).split()) or "(empty)",
                         width=width - len(head)) or ["(empty)"]
    say(head + body[0])
    for line in body[1:]:
        say(" " * len(head) + line)


@dataclass
class Ctx:
    """Every path and loader in one place, so --test can run the step on a
    synthetic repo with a stand-in tokenizer and stand-in records."""
    root: Path
    manifest: Optional[Path] = None          # None: freeze.MANIFEST_PATH
    src_dir: Optional[Path] = None           # None: <root>/src
    records: Optional[Callable[[], Dict[str, Tuple[str, List[str]]]]] = None
    tokenizer: Optional[Callable[[], object]] = None
    expected: Tuple[int, int] = EXPECTED

    def p(self, rel: str) -> Path:
        return self.root / rel


def finish(ctx: Ctx, code: int) -> int:
    path = ctx.p(OUT_REPORT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {path}")
    return code


def read_csv(path: Path) -> List[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _bool(value) -> Optional[bool]:
    """'True' / 'False' as written by csv; anything else is None (never guessed)."""
    text = str(value).strip()
    return True if text == "True" else False if text == "False" else None


def _float(value) -> float:
    text = str(value).strip()
    return float("nan") if text in ("", "None", "nan") else float(text)


def _same(a: float, b: float) -> bool:
    """Exact equality, with NaN equal to NaN (an undefined feature is NaN in both)."""
    return (a != a and b != b) or a == b


# ---------------------------------------------------------------------------
#  Loaders for the real run (--test passes stand-ins through Ctx)
# ---------------------------------------------------------------------------
def phasec_records() -> Dict[str, Tuple[str, List[str]]]:
    """qid -> (question, gold aliases) for Phase C's TriviaQA questions, rebuilt
    exactly as steps 12, 17d and 18f did: load n = 2 x 3,750, clean, first 3,750."""
    from src import data, data_quality
    recs = data.load_records(DATASET, n=PHASEC_WANT * 2, seed=config.SEED)
    kept, _excluded, _report = data_quality.clean_records(recs)
    return {rec.qid: (rec.question, list(rec.gold_answers)) for rec in kept[:PHASEC_WANT]}


def llada_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.MODEL_LLADA, trust_remote_code=True)


# ===========================================================================
#  A stand-in tokenizer, for LOCK 2's hand-built cases and for --test
# ===========================================================================
class StandInTokenizer:
    """A few-word vocabulary shaped like LLaDA's and Qwen's byte-level BPE.

    id -> piece; "\u0120" (G-dot) marks a leading space, "\u2581" the
    SentencePiece equivalent. Pieces shaped like <|...|> are special: they
    decode to their own text unless skipped, and are listed by
    get_added_vocab(). Only `declared` ids appear in all_special_ids - as with
    LLaDA, whose mask id is reserved but not declared.
    """

    def __init__(self, pieces: Sequence[str], declared: Sequence[int] = ()):
        self.pieces = list(pieces)
        self.special = {i for i, p in enumerate(self.pieces)
                        if p.startswith("<|") and p.endswith("|>")}
        self.all_special_ids = sorted(int(i) for i in declared)
        self.index = {p: i for i, p in enumerate(self.pieces)}

    def __len__(self) -> int:
        return len(self.pieces)

    def ids(self, *pieces: str) -> List[int]:
        return [self.index[p] for p in pieces]

    def get_added_vocab(self) -> Dict[str, int]:
        return {self.pieces[i]: i for i in sorted(self.special)}

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, (int, np.integer)):
            return self.pieces[int(ids)]
        return [self.pieces[int(i)] for i in ids]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i in self.special:
                if not skip_special_tokens:
                    out.append(self.pieces[i])
                continue
            out.append(self.pieces[i].replace("\u0120", " ").replace("\u2581", " "))
        return "".join(out)

    def batch_decode(self, rows, skip_special_tokens: bool = True) -> List[str]:
        return [self.decode(r, skip_special_tokens=skip_special_tokens) for r in rows]


STANDIN_PIECES = (
    "<|pad|>", "<|reserved|>", "<|endoftext|>", "<|mdm_mask|>", "<|eot_id|>",   # 0-4
    "The", "\u0120city", "\u0120is", "\u0120Paris", "\u0120London", ".",         # 5-10
    "\u0120Th", "abo", "\u0120M", "beki", "\u0120N", "elson", "\u0120Mand",      # 11-17
    "ela", "\u0120Rome", "\u0120Milan", "\u0120or", "\u0120capital", "\u0120of",  # 18-23
    "\u0120France", "?", "Which", "\u0120the", "\u2581Ka", "rachi", "Is",        # 24-30
    "\u0120it", "\u0120Who", "\u0120was", "\u0120born", "\u0120earlier",         # 31-35
    "\u0120president", "\u0120Jacob", "\u0120Zuma", "\u0120answer",              # 36-39
)
STANDIN_EOS, STANDIN_MASK = 2, 3


def standin_tokenizer() -> StandInTokenizer:
    return StandInTokenizer(STANDIN_PIECES, declared=(0, STANDIN_EOS, 4))


def make_traj(final: Sequence[int], reveal: Sequence[int], guess: Callable[[int, int], int],
              steps: int, block: int = 32, eos: int = STANDIN_EOS, mask: int = STANDIN_MASK):
    """A hand-built trajectory. `reveal[i]` is the round position i is revealed
    in; `guess(t, i)` is the argmax at (round t, position i), before and after
    the reveal. The committed token is the argmax at the reveal round, so
    `final[i]` must equal guess(reveal[i], i) - checked here, not assumed."""
    gen = len(final)
    pred = np.array([[guess(t, i) for i in range(gen)] for t in range(steps)], dtype=np.int32)
    ms = np.array([[1 if t <= reveal[i] else 0 for i in range(gen)] for t in range(steps)],
                  dtype=np.uint8)
    for i in range(gen):
        if int(pred[reveal[i], i]) != int(final[i]):
            raise ValueError(f"position {i}: argmax at its reveal round is not its final token")
    return logging_patch.Trajectory(
        pred_ids=pred, pred_probs=np.full((steps, gen), 0.9, dtype=np.float32),
        entropy=np.full((steps, gen), 0.1, dtype=np.float32), mask_state=ms,
        final_ids=np.asarray(final, dtype=np.int32), steps=steps, gen_length=gen,
        block_length=block, mask_id=mask, eos_id=eos)


# ===========================================================================
#  LOCK 2 - the new functions on hand-built cases with known answers
# ===========================================================================
def known_answers() -> List[Tuple[str, bool]]:
    """Every new function, on cases small enough to check by hand."""
    tok = standin_tokenizer()
    t = tok.ids
    out: List[Tuple[str, bool]] = []

    def check(name: str, good) -> None:
        out.append((name, bool(good)))

    # --- late regret (features) ----------------------------------------------
    # 10 rounds, window = the last 3 (rounds 7, 8, 9). Position 0 committed in
    # round 1 then disagrees in rounds 8 and 9 (2 of 3 pairs); position 1
    # committed in round 8 disagrees in round 9 (1 of 1); position 2 committed
    # in round 9 has no pair; position 3 is EOS. 3 of 4 pairs -> 0.75.
    paris, london, rome, milan = t("\u0120Paris", "\u0120London", "\u0120Rome", "\u0120Milan")
    final = [paris, rome, milan, STANDIN_EOS]
    reveal = [1, 8, 9, 0]

    def g1(r: int, i: int) -> int:
        if i == 0:
            return london if r >= 8 else paris
        if i == 1:
            return milan if r == 9 else rome
        return final[i]
    tr = make_traj(final, reveal, g1, steps=10)
    pos, dis, pairs = features.late_regret_pairs(tr, rounds=3)
    check("late regret: pairs per content position (3, 1, 0)", list(pairs) == [3, 1, 0])
    check("late regret: disagreements per position (2, 1, 0)", list(dis) == [2, 1, 0])
    check("late regret = 3 / 4 pairs", features.late_regret(tr, rounds=3) == 0.75)
    check("late regret skips EOS positions", list(pos) == [0, 1, 2])
    tr_nan = make_traj([paris, STANDIN_EOS], [9, 0], lambda r, i: [paris, STANDIN_EOS][i], 10)
    check("late regret with no pair is NaN, never 0",
          np.isnan(features.late_regret(tr_nan, rounds=3)))
    tr_zero = make_traj(final, reveal, lambda r, i: final[i], steps=10)
    check("late regret without disagreement is 0", features.late_regret(tr_zero, rounds=3) == 0.0)

    # --- the answer span, its shadow guess and word starts (gold_match) --------
    special = gm.special_token_ids(tok, extra=(99,))
    check("special ids: declared, <|...|> added pieces, extra; nothing else",
          special == frozenset({0, 1, 2, 3, 4, 99}))
    check("answer span ends at the first special token",
          gm.answer_span_end([5, 6, 2, 2], special) == 2)
    check("answer span without a special token is the whole canvas",
          gm.answer_span_end([5, 6, 7], special) == 3)
    check("answer span is empty when the canvas starts with one",
          gm.answer_span_end([4, 5, 6], special) == 0)
    pred = np.array([[paris, t(".")[0], STANDIN_EOS, london],
                     [london, STANDIN_MASK, STANDIN_EOS, paris]], dtype=np.int32)
    check("span shadow texts read only the span, without EOS and mask",
          gm.span_shadow_texts(pred, 2, STANDIN_EOS, STANDIN_MASK, tok) == [" Paris.", " London"])
    check("word starts: G-dot opens a word, a continuation does not",
          gm.word_starts(t("\u0120Th", "elson", "\u0120M", "beki"), tok)
          == [True, False, True, False])
    check("word starts: SentencePiece marker; the first token always opens a word",
          gm.word_starts(t("rachi", "\u2581Ka", "rachi"), tok) == [True, True, False])
    tg = gm.targets(["Paris"], "M3")
    texts = ["the city is london", "paris", "the city is paris", "paris france"]
    check("round matches, one round at a time",
          gm.round_matches(texts, tg) == [False, True, True, True])
    check("held at the end: gold in each of the last 3 rounds", gm.held_at_end(texts, tg, 3))
    check("not held at the end when one of the last k rounds lacks it",
          not gm.held_at_end(texts, tg, 4))
    check("not held at the end when the gold is not testable",
          not gm.held_at_end(texts, gm.targets(["no"], "M3"), 1))
    check("question guard fires when the question names the gold",
          gm.gold_in_question("Is it Paris or London?", tg))
    check("question guard silent otherwise", not gm.gold_in_question("Which city?", tg))

    # --- the flags (label_failure_mode) ------------------------------------------
    check("frozen status: not interleaving -> no claim",
          lfm.frozen_status("locked_in", True, False) == "")
    check("frozen status: the question guard decides first",
          lfm.frozen_status("interleaving", True, True) == "frozen_untestable")
    check("frozen status: held at the end -> frozen",
          lfm.frozen_status("interleaving", True, False) == "frozen")
    check("frozen status: otherwise dropped",
          lfm.frozen_status("interleaving", False, False) == "dropped")
    cut = lfm.weak_frozen_cut([0.0, 0.0, 0.1, 0.2, float("nan")])
    check("weak cut: numpy linear 95th percentile, NaN left out (0.185)",
          abs(cut - 0.185) < 1e-12)
    check("weak cut: NaN when no value is defined",
          np.isnan(lfm.weak_frozen_cut([float("nan")])))
    check("weak flag: strictly above the cut", lfm.weak_frozen("locked_in", 0.2, cut))
    check("weak flag: equal to the cut is not above it",
          not lfm.weak_frozen("locked_in", cut, cut))
    check("weak flag: echo carries no claim", not lfm.weak_frozen("echo", 0.9, 0.1))
    check("weak flag: undefined late regret is never flagged",
          not lfm.weak_frozen("inconsistent", float("nan"), 0.1))
    check("weak flag: a cut of 0 flags any late regret",
          lfm.weak_frozen("interleaving", 0.01, 0.0))
    a_ = (1, 1)
    b_ = (2, 2)
    c_ = (3, 3)
    d_ = (4, 4)
    rows = [a_, a_, a_, b_, b_, c_, c_, c_, d_, a_, a_, a_]
    check("held states: runs of >= 3 rounds, each distinct state once",
          lfm.held_states(np.array(rows)) == [(a_, 0, 2), (c_, 5, 7)])
    check("held states: none in an empty window", lfm.held_states(np.zeros((0, 2))) == [])
    check("word index from word starts",
          list(lfm.word_index([True, False, True, False])) == [0, 0, 1, 1])
    check("chimera window: up to the round the span is complete",
          lfm.chimera_rounds([3, 5, 7, 0], 3, 56) == 8)
    check("chimera window: capped where the late window starts",
          lfm.chimera_rounds([60, 61], 2, 56) == 56)
    check("chimera window: no span, no window", lfm.chimera_rounds([3], 0, 56) == 0)
    th, el, m_, be, n_, ab, md, la = t("\u0120Th", "elson", "\u0120M", "beki", "\u0120N",
                                       "abo", "\u0120Mand", "ela")
    fin = (th, el, m_, be)                            # "Thelson Mbeki"
    cand_a, cand_b = (th, ab, m_, be), (n_, el, md, la)   # "Thabo Mbeki", "Nelson Mandela"
    words = lfm.word_index(gm.word_starts(fin, tok))
    ch = lfm.chimera(fin, [(cand_a, 2, 6), (cand_b, 8, 12)], words)
    check("chimera: a splice of two held answers inside one word",
          ch["flag"] and not ch["near"] and ch["witness"] == (0, 1, 0, 1))
    ch = lfm.chimera(fin, [(cand_a, 2, 6), (cand_b, 8, 12), (fin, 14, 20)], words)
    check("chimera: not when the splice itself was held (near-miss, condition 4)",
          not ch["flag"] and ch["near"] and not ch["cond4"])
    city, rome_ = t("\u0120city", "\u0120Rome")
    fin2 = (th, m_, city, paris)                      # four one-token words
    ch = lfm.chimera(fin2, [((th, n_, rome_, rome_), 0, 4), ((n_, n_, rome_, paris), 6, 9)],
                     lfm.word_index([True, True, True, True]))
    check("chimera: not when the spliced pieces are 3 words apart (near-miss, condition 3)",
          not ch["flag"] and ch["near"] and ch["cond2"] and not ch["cond3"])
    ch = lfm.chimera(fin, [], words)
    check("chimera: nothing without candidates", not ch["flag"] and not ch["near"])

    # --- the calibration guard --------------------------------------------------
    row = dict(truncated=False, q_overlap=0.0, copy_run=0.0, gold_testable=False,
               gold_ever=False, stable_top3=0.9, cands_top3=1.0)
    check("guard: a calibrated pair labels as classify() does",
          lfm.classify_calibrated(row, "llada", "triviaqa") == lfm.classify(row, "llada")
          == "locked_in")
    try:
        lfm.classify_calibrated(row, "llada", "techqa_physics")
        refused = False
    except ValueError:
        refused = True
    check("guard: an uncalibrated dataset is refused", refused)
    try:
        lfm.classify_calibrated(row, "dream", "commonsenseqa")
        refused = False
    except ValueError:
        refused = True
    check("guard: CommonsenseQA is outside CALIBRATED", refused)
    check("guard: allow_uncalibrated labels on purpose",
          lfm.classify_calibrated(row, "llada", "techqa_physics", allow_uncalibrated=True)
          == "locked_in")
    check("MODES still five; the flags are not modes",
          lfm.MODES == ("locked_in", "interleaving", "inconsistent", "echo", "degenerate"))
    return out


# ===========================================================================
#  LOCK 1 - frozen inputs, the certified config, and the code extended only
# ===========================================================================
def _statement_fingerprint(source: str) -> str:
    return freeze.fingerprint_node(ast.parse(source).body[0])


def check_code(manifest: dict, ctx: Ctx) -> Tuple[bool, List[str], dict]:
    """The three edited modules add exactly TARGETS and change nothing; the
    other modules this step imports are not changed. Object-level, so a
    docstring, a comment or a line ending cannot fail it, and a changed line of
    code cannot pass it."""
    src_dir = ctx.src_dir or ctx.p("src")
    report = freeze.diff_code(manifest, src_dir=src_dir, scripts_dir=ctx.p("scripts"),
                              root=ctx.root)
    mods = report["modules"]
    ok, lines = True, []
    for name, want in TARGETS.items():
        e = mods.get(name)
        if e is None:
            ok = False
            lines.append(f"{name:<30} not found")
            continue
        added = set(e.get("added") or [])
        extra = sorted(added - set(want["added"]))
        missing = sorted(set(want["added"]) - added)
        base_other = manifest["code"]["src"].get(name, {}).get("other", [])
        now_other = freeze.fingerprint_module(src_dir / Path(name).name)["other"]
        new_other = Counter(now_other) - Counter(base_other)
        want_other = Counter(_statement_fingerprint(s) for s in want["other"])
        good = (e["status"] == "extended" and not e.get("changed") and not e.get("removed")
                and not e.get("other_removed") and not extra and not missing
                and new_other == want_other)
        ok = ok and good
        lines.append(f"{name:<30} {e['status']:<10} added {len(added):2d} of "
                     f"{len(want['added']):2d} planned   {'ok' if good else 'NOT AS PLANNED'}")
        for label, items in (("changed", e.get("changed")), ("removed", e.get("removed")),
                             ("not planned", extra), ("missing", missing)):
            if items:
                lines.append(f"      {label}: {', '.join(items)}")
        if new_other != want_other:
            lines.append(f"      top-level statements added: {sum(new_other.values())} "
                         f"(planned {sum(want_other.values())}: "
                         f"{'; '.join(want['other']) or 'none'}); removed: "
                         f"{e.get('other_removed', 0)}")
    for name in IMPORTED:
        e = mods.get(name)
        status = e["status"] if e else "not found"
        good = status in ("unchanged", "text only", "extended")
        ok = ok and good
        lines.append(f"{name:<30} {status:<10} {'ok' if good else 'CHANGED - needs evidence'}")
    other = Counter(e["status"] for n, e in mods.items()
                    if n not in TARGETS and n not in IMPORTED)
    lines.append("other src modules (information): "
                 + (", ".join(f"{c} {s}" for s, c in sorted(other.items())) or "none"))
    edited = sorted(n for n, s in report["scripts"].items() if s != "unchanged")
    lines.append(f"certified step scripts (information): {len(report['scripts']) - len(edited)} "
                 f"unchanged" + (f"; edited or missing: {', '.join(edited)}" if edited else ""))
    return ok, lines, report


def verify_slice_trajectories(manifest: dict, ctx: Ctx) -> Tuple[List[str], set]:
    """The slice's trajectories against the frozen list, and nothing new among them.
    Returns (problems, frozen qids)."""
    info = manifest["trajectories"]
    list_path = ctx.p(info["list"])
    if not list_path.is_file():
        return [f"{info['list']}: the frozen trajectory list is missing"], set()
    if freeze.sha256_file(list_path)[0] != info["list_sha256"]:
        return [f"{info['list']}: the frozen trajectory list itself changed"], set()
    prefix = TRAJ_SUBDIR + "/"
    frozen = {e["path"]: e["sha256"] for e in freeze.read_trajectory_list(list_path)
              if e["path"].startswith(prefix) and e["path"].endswith(".npz")}
    present = sorted(ctx.p(TRAJ_SUBDIR).glob("*.npz"))
    names = {freeze.rel(p, ctx.root): p for p in present}
    problems = [f"{n}: missing" for n in sorted(set(frozen) - set(names))]
    problems += [f"{n}: a new file in a frozen folder" for n in sorted(set(names) - set(frozen))]
    common = sorted(set(frozen) & set(names))
    hashed = freeze.hash_files([names[n] for n in common])
    problems += [f"{n}: changed" for n in common if hashed[names[n]][0] != frozen[n]]
    if not frozen:
        problems.append(f"no trajectory under {TRAJ_SUBDIR} in the freeze")
    return problems, {Path(n).stem for n in frozen}


def lock1(ctx: Ctx) -> Tuple[bool, Optional[dict], dict]:
    rule("-")
    say("  LOCK 1 - frozen inputs, the certified config, and the code extended only")
    rule("-")
    path = ctx.manifest or freeze.MANIFEST_PATH
    if not Path(path).is_file():
        say(f"    no freeze manifest at {path}")
        say("    (step 23c writes it; fetch it before running this step)")
        say("    FAIL")
        say("")
        return False, None, {}
    manifest = freeze.load_manifest(path)
    ok = True
    records = {**manifest["outputs"], **manifest["raw_caches"]}
    names = list(FROZEN_INPUTS) + sorted(manifest["raw_caches"])
    problems = freeze.verify_files(records, ctx.root, names)
    for name, why in problems:
        say(f"    {name}: {why}")
    ok = ok and not problems
    say(f"    {len(FROZEN_INPUTS)} tables and {len(manifest['raw_caches'])} data/raw caches "
        f"{'match the freeze' if not problems else 'DIFFER'}")
    tproblems, frozen_qids = verify_slice_trajectories(manifest, ctx)
    for line in tproblems[:10]:
        say(f"    {line}")
    if len(tproblems) > 10:
        say(f"    ... and {len(tproblems) - 10} more")
    ok = ok and not tproblems
    say(f"    {len(frozen_qids):,} trajectories in {TRAJ_SUBDIR}/ "
        f"{'match the freeze, nothing new' if not tproblems else 'DIFFER'}")
    cfg_bad = [f"{k} = {getattr(config, k, None)!r}, certified {v!r}"
               for k, v in CONFIG_EXPECTED.items() if getattr(config, k, None) != v]
    for line in cfg_bad:
        say(f"    config: {line}")
    ok = ok and not cfg_bad
    say(f"    config: seed and decoder {'as certified' if not cfg_bad else 'DIFFER'}")
    say("")
    say("    code against the step-23c freeze (object by object):")
    code_ok, lines, report = check_code(manifest, ctx)
    for line in lines:
        say("      " + line)
    ok = ok and code_ok
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    summary = dict(inputs_ok=not problems, trajectories_ok=not tproblems,
                   trajectories=len(frozen_qids), config_ok=not cfg_bad, code_ok=code_ok,
                   code={n: report["modules"].get(n, {}).get("status")
                         for n in (*TARGETS, *IMPORTED)})
    return ok, manifest, dict(summary=summary, frozen_qids=frozen_qids)


# ===========================================================================
#  Reading one trajectory, and everything measured on it
# ===========================================================================
def load_traj(path: Path):
    """Never raises: a failure is a status, counted and reported."""
    try:
        return "ok", logging_patch.Trajectory.load(path)
    except FileNotFoundError:
        return "missing", None
    except Exception as exc:                                # pragma: no cover
        return f"unreadable: {type(exc).__name__}", None


def measure(traj, wrong: bool, record: Optional[Tuple[str, List[str]]], tok) -> dict:
    """Everything this step needs from one trajectory.

    For every answer: the certified checks' inputs (decoder, rebuild, the
    step-19c features, the label measures) and late regret. For a wrong
    answer also: gate 2 under M3 and M0 recomputed (LOCK 3), the answer span,
    the gold held per late round over the span and over the whole canvas, the
    question guard, and Chimera's candidates and conditions.
    """
    pred, final = traj.pred_ids, traj.final_ids
    steps = int(pred.shape[0])
    eos, mask = int(traj.eos_id), int(traj.mask_id)
    out = dict(decoder=(int(traj.gen_length), int(traj.steps), int(traj.block_length)),
               rebuilt=bool(np.array_equal(traj.reconstruct_final(), final)),
               features=features.compute(traj), labels=features.label_measures(traj))
    pos, dis, pairs = features.late_regret_pairs(traj)
    out.update(late=features.late_regret(traj), late_pairs=int(pairs.sum()),
               late_dis=int(dis.sum()))
    if not wrong:
        return out
    question, golds = record
    rev = traj.revealed_at()
    texts = gm.shadow_texts(pred, eos, mask, tok)                    # whole canvas, every round
    answer = gm.final_answer(final, tok)
    gate = {}
    for rule_name in ("M3", "M0"):
        tg = gm.targets(golds, rule_name)
        gate[rule_name] = (gm.first_round(texts, tg), bool(tg), gm.answer_matches(answer, tg))
    tg3 = gm.targets(golds, GATE_RULE)
    span_end = gm.answer_span_end(final, gm.special_token_ids(tok, extra=(eos, mask)))
    start = steps - LATE                                             # round 56 of 64
    span_late = gm.span_shadow_texts(pred[start:], span_end, eos, mask, tok)
    canvas_late = texts[start:]
    held = {k: gm.held_at_end(span_late, tg3, k)                     # k = 3; 1 and 8
            for k in sorted({lfm.FROZEN_K, *lfm.FROZEN_K_SENSITIVITY})}
    final_span = tuple(int(v) for v in final[:span_end])
    words = lfm.word_index(gm.word_starts(final_span, tok))
    window = lfm.chimera_rounds(rev, span_end, start)
    cands = lfm.held_states(pred[:window, :span_end])
    cands_as_written = lfm.held_states(pred[:start, :span_end])      # the window as first written
    ch = lfm.chimera(final_span, cands, words) if span_end else lfm.chimera((), [], [])
    ch_written = (lfm.chimera(final_span, cands_as_written, words) if span_end
                  else lfm.chimera((), [], []))
    regretting = []
    for k, i in enumerate(pos):
        if dis[k]:
            r = int(rev[i])
            late_ids = [int(v) for v in pred[max(start, r + 1):, i] if int(v) != int(pred[r, i])]
            regretting.append((int(i), int(dis[k]), int(pairs[k]), int(pred[r, i]),
                               Counter(late_ids).most_common(1)[0][0]))
    out.update(
        gate=gate, answer=answer, question=question, golds=list(golds),
        span_end=int(span_end),
        span_text=tok.decode([int(v) for v in final[:span_end]], skip_special_tokens=True).strip(),
        span_late=span_late, held=held,
        held_count3=sum(gm.round_matches(span_late[-lfm.FROZEN_K:], tg3)),
        held_span=gm.round_matches(span_late, tg3),
        held_canvas=gm.round_matches(canvas_late, tg3),
        held_canvas3=gm.held_at_end(canvas_late, tg3, lfm.FROZEN_K),
        guard=gm.gold_in_question(question, tg3),
        chimera=ch, chimera_written=ch_written, candidates=cands, window=window,
        final_span=final_span, words=[int(w) for w in words], eos=eos, mask=mask,
        regretting=regretting)
    return out


# ===========================================================================
#  LOCK 3 - the certified checks, re-run on this slice
# ===========================================================================
NUMERIC = ("stable_top3", "cands_top3", "q_overlap", "copy_run")


def classify_all(rows: List[dict]) -> Dict[str, int]:
    """classify() on every stored wrong answer, both arms, every dataset: the
    mode under the adopted gate (M3) and the mode as first certified (M0,
    `mode_v1`). The check step 23c runs at every VERIFY."""
    bad = Counter()
    for r in rows:
        if _bool(r["correct"]) is not False:
            continue
        bad["wrong answers"] += 1
        row = {c: _float(r[c]) for c in NUMERIC}
        row["truncated"] = _bool(r["truncated"])
        for flag_cols, mode_col, label in ((("gold_ever", "gold_testable"), "mode", "M3"),
                                           (("gold_ever_v1", "gold_testable_v1"), "mode_v1",
                                            "M0")):
            ever, testable = (_bool(r[c]) for c in flag_cols)
            if None in (ever, testable, row["truncated"]):
                bad[f"unparseable ({label})"] += 1
                continue
            got = lfm.classify(dict(row, gold_ever=ever, gold_testable=testable), r["arm"])
            if got != r[mode_col]:
                bad[f"mismatch ({label})"] += 1
    return dict(bad)


def lock3(ctx: Ctx, rows_all: List[dict], slice_rows: List[dict], feat_rows: Dict[str, dict],
          records: dict, results: Dict[str, dict], status: Counter) -> Tuple[bool, dict]:
    """Every certified number this step's inputs feed, recomputed on the slice."""
    rule("-")
    say("  LOCK 3 - the certified checks, re-run on this slice")
    rule("-")
    ok = True
    lines: List[Tuple[str, int, int]] = []        # (check, failures, of)

    wrong_qids = {r["qid"] for r in slice_rows if _bool(r["correct"]) is False}
    got = (len(slice_rows), len(wrong_qids))
    good = got == tuple(ctx.expected)
    ok = ok and good
    say(f"    {ARM} {DATASET}: {got[0]:,} answers, {got[1]:,} wrong   "
        f"(step 18f: {ctx.expected[0]:,} / {ctx.expected[1]:,})   {'ok' if good else 'MISMATCH'}")

    bad = classify_all(rows_all)
    n_all = bad.pop("wrong answers", 0)
    lines.append(("classify() reproduces every stored mode, M3 (all arms)",
                  bad.get("mismatch (M3)", 0) + bad.get("unparseable (M3)", 0), n_all))
    lines.append(("classify() reproduces every stored mode_v1, M0 (all arms)",
                  bad.get("mismatch (M0)", 0) + bad.get("unparseable (M0)", 0), n_all))

    n = len(slice_rows)
    not_read = n - status.get("ok", 0)
    lines.append(("trajectory read", not_read, n))
    lines.append(("a record (question and golds) for every wrong answer",
                  sum(1 for q in wrong_qids if q not in records), len(wrong_qids)))
    lines.append(("LLaDA decoder 64 / 64 / 32",
                  sum(1 for res in results.values() if res["decoder"] != DECODER), len(results)))
    lines.append(("the final answer rebuilt from the logged arrays",
                  sum(1 for res in results.values() if not res["rebuilt"]), len(results)))

    label_bad = label_n = 0
    feat_bad = feat_n = 0
    worst = 0.0
    for r in slice_rows:
        res = results.get(r["qid"])
        if res is None:
            continue
        lab = res["labels"]
        if _bool(r["correct"]) is False:
            label_n += 1
            stored = (_float(r["stable_top3"]), _float(r["cands_top3"]), _bool(r["truncated"]))
            if not lab or not (_same(lab["stable_top3"], stored[0])
                               and _same(lab["cands_top3"], stored[1])
                               and lab["truncated"] == stored[2]):
                label_bad += 1
        frow = feat_rows.get(r["qid"])
        feat_n += 1
        if frow is None or not res["features"]:
            feat_bad += 1
            continue
        for name in features.FEATURE_NAMES:
            a, b = res["features"][name], _float(frow[name])
            if not _same(a, b):
                feat_bad += 1
                if a == a and b == b:
                    worst = max(worst, abs(a - b))
                break
    lines.append(("label measures = the stored stable_top3, cands_top3, truncated",
                  label_bad, label_n))
    lines.append((f"features.compute() = step 19c's matrix, all {len(features.FEATURE_NAMES)} "
                  f"features, exactly", feat_bad, feat_n))

    m3_bad = m0_bad = gate_n = 0
    for r in slice_rows:
        res = results.get(r["qid"])
        if res is None or _bool(r["correct"]) is not False:
            continue
        gate_n += 1
        gr, testable, final_match = res["gate"]["M3"]
        try:
            stored_round = int(r["gold_round"])
        except ValueError:
            stored_round = None
        if not (gr == stored_round and testable == _bool(r["gold_testable"])
                and final_match == _bool(r["lenient_correct"])
                and (gr >= 0 and not final_match) == _bool(r["gold_ever"])):
            m3_bad += 1
        gr0, testable0, _fm0 = res["gate"]["M0"]
        if not ((gr0 >= 0) == _bool(r["gold_ever_v1"])
                and testable0 == _bool(r["gold_testable_v1"])):
            m0_bad += 1
    lines.append(("gate 2, M3: gold_round, gold_testable, lenient_correct, gold_ever",
                  m3_bad, gate_n))
    lines.append(("gate 2, M0: gold_ever_v1, gold_testable_v1", m0_bad, gate_n))

    say("")
    say(f"    {'check':<66} {'fail':>5} / {'of':>6}")
    for name, fails, of in lines:
        say(f"    {name:<66} {fails:5d} / {of:6,}")
        ok = ok and fails == 0 and of > 0
    if worst:
        say(f"    largest feature difference {worst:.3e} (exact equality is required;")
        say("    a tiny difference everywhere would point to a changed numpy, not to code)")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, dict(rows=got[0], wrong=got[1], checks={k: dict(fail=f, of=o) for k, f, o in lines})


# ===========================================================================
#  The flags, per answer
# ===========================================================================
def flag_items(slice_rows: List[dict], results: Dict[str, dict]) -> Tuple[List[dict], dict]:
    """One dict per answer with every flag, and the provisional weak-form cut."""
    correct_lr = [results[r["qid"]]["late"] for r in slice_rows
                  if _bool(r["correct"]) is True]
    cut = lfm.weak_frozen_cut(correct_lr)
    near_low = lfm.weak_frozen_cut(correct_lr, NEAR_QUANTILE)
    defined = np.array([x for x in correct_lr if x == x], dtype=float)
    cut_info = dict(n_correct=len(correct_lr), defined=int(defined.size),
                    undefined=len(correct_lr) - int(defined.size),
                    zero_share=float(np.mean(defined == 0)) if defined.size else float("nan"),
                    quantiles={str(q): (float(np.percentile(defined, q)) if defined.size
                                        else float("nan")) for q in (50, 75, 90, 95, 99)},
                    max=float(defined.max()) if defined.size else float("nan"),
                    cut=cut, near_low=near_low, cut_is_zero=bool(cut == 0.0))
    items = []
    for r in slice_rows:
        res = results[r["qid"]]
        wrong = _bool(r["correct"]) is False
        mode = r["mode"] if wrong else "correct"
        it = dict(qid=r["qid"], correct=not wrong, mode=mode,
                  lenient_correct=_bool(r["lenient_correct"]) if wrong else None,
                  int_untested=_bool(r["int_untested"]) if wrong else None,
                  gold_round=int(r["gold_round"]) if wrong else None,
                  n_content=res["features"].get("n_content", float("nan")),
                  late_regret=res["late"], late_pairs=res["late_pairs"],
                  late_disagree=res["late_dis"])
        if wrong:
            held, guard = res["held"], res["guard"]
            claim = mode in lfm.FLAG_MODES
            ch, chw = res["chimera"], res["chimera_written"]
            it.update(
                span_end=res["span_end"], gold_in_question=guard,
                held_r56_r63="".join("1" if h else "0" for h in res["held_span"]),
                held_canvas_r56_r63="".join("1" if h else "0" for h in res["held_canvas"]),
                frozen=lfm.frozen_status(mode, held[lfm.FROZEN_K], guard),
                frozen_k1=lfm.frozen_status(mode, held[lfm.FROZEN_K_SENSITIVITY[0]], guard),
                frozen_k8=lfm.frozen_status(mode, held[lfm.FROZEN_K_SENSITIVITY[1]], guard),
                frozen_canvas=lfm.frozen_status(mode, res["held_canvas3"], guard),
                frozen_noguard=lfm.frozen_status(mode, held[lfm.FROZEN_K], False),
                frozen_near=(mode == "interleaving" and not guard
                             and 1 <= res["held_count3"] < lfm.FROZEN_K),
                weak_frozen=lfm.weak_frozen(mode, res["late"], cut),
                weak_near=(lfm.weak_frozen(mode, res["late"], near_low)
                           and not lfm.weak_frozen(mode, res["late"], cut)),
                chimera=claim and ch["flag"], chimera_near=claim and ch["near"],
                chimera_cond2=claim and ch["cond2"], chimera_cond3=claim and ch["cond3"],
                chimera_cond4=claim and ch["cond4"], chimera_candidates=ch["n_candidates"],
                chimera_window=res["window"],
                chimera_as_written=claim and chw["flag"],
                chimera_near_as_written=claim and chw["near"])
        items.append(it)
    return items, cut_info


CSV_FIELDS = ("qid", "correct", "mode", "lenient_correct", "int_untested", "gold_round",
              "n_content", "late_regret", "late_pairs", "late_disagree", "span_end",
              "gold_in_question", "held_r56_r63", "held_canvas_r56_r63", "frozen",
              "frozen_k1", "frozen_k8", "frozen_canvas", "frozen_noguard", "frozen_near",
              "weak_frozen", "weak_near", "chimera", "chimera_near", "chimera_cond2",
              "chimera_cond3", "chimera_cond4", "chimera_candidates", "chimera_window",
              "chimera_as_written", "chimera_near_as_written")


# ===========================================================================
#  Counts and overlaps (23e section 5: counts first, no detector score)
# ===========================================================================
def _n(x: int) -> str:
    return f"{x:,}"


def report_counts(items: List[dict], cut_info: dict) -> dict:
    wrong = [it for it in items if not it["correct"]]
    by_mode = Counter(it["mode"] for it in wrong)
    claim = [it for it in wrong if it["mode"] in lfm.FLAG_MODES]
    inter = [it for it in wrong if it["mode"] == "interleaving"]
    counts: Dict[str, object] = dict(answers=len(items), wrong=len(wrong),
                                     modes=dict(by_mode))

    rule("-")
    say(f"  RESULTS - {ARM} {DATASET}, the exploration slice (run 1)")
    rule("-")
    say("")
    say("  1. The flags beside the five modes (wrong answers)")
    say("")
    say(f"    {'mode':<14} {'answers':>8}   {'frozen':>7} {'untest.':>8} {'dropped':>8}"
        f"   {'F-w':>5} {'chimera':>8}")
    per_mode = {}
    for mode in MODES:
        sel = [it for it in wrong if it["mode"] == mode]
        fs = Counter(it["frozen"] for it in sel)
        fw = sum(it["weak_frozen"] for it in sel)
        ch = sum(it["chimera"] for it in sel)
        per_mode[mode] = dict(answers=len(sel), frozen=fs["frozen"],
                              frozen_untestable=fs["frozen_untestable"],
                              dropped=fs["dropped"], weak=fw, chimera=ch)
        if mode == "interleaving":
            cells = f"{fs['frozen']:7d} {fs['frozen_untestable']:8d} {fs['dropped']:8d}"
        else:
            cells = f"{'-':>7} {'-':>8} {'-':>8}"
        tail = (f"{fw:5d} {ch:8d}" if mode in lfm.FLAG_MODES else f"{'-':>5} {'-':>8}")
        say(f"    {mode:<14} {len(sel):8,}   {cells}   {tail}")
    tot = Counter(it["frozen"] for it in wrong)
    say(f"    {'all wrong':<14} {len(wrong):8,}   {tot['frozen']:7d} "
        f"{tot['frozen_untestable']:8d} {tot['dropped']:8d}   "
        f"{sum(it['weak_frozen'] for it in wrong):5d} {sum(it['chimera'] for it in wrong):8d}")
    say("")
    say("    F-s splits interleaving: frozen + untestable + dropped = interleaving.")
    say("    F-w and Chimera apply to locked_in, interleaving and inconsistent answers;")
    say("    echo and degenerate answers carry no claim to test ('-').")
    say("")
    counts["per_mode"] = per_mode

    say(f"  2. The strong form, the {len(inter):,} interleaving answers")
    say("")
    say(f"    {'variant':<44} {'frozen':>7} {'untest.':>8} {'dropped':>8}")
    rows = (("primary: answer span, last 3 rounds, guard", "frozen"),
            ("k = 1 (round 63 only)", "frozen_k1"),
            ("k = 8 (rounds 56-63)", "frozen_k8"),
            ("whole canvas, as gate 2 reads it", "frozen_canvas"),
            ("no question guard", "frozen_noguard"))
    strong = {}
    for label, key in rows:
        c = Counter(it[key] for it in inter)
        strong[key] = dict(frozen=c["frozen"], frozen_untestable=c["frozen_untestable"],
                           dropped=c["dropped"])
        say(f"    {label:<44} {c['frozen']:7d} {c['frozen_untestable']:8d} {c['dropped']:8d}")
    near = sum(it["frozen_near"] for it in inter)
    strong["near_misses"] = near
    say(f"    near-misses (gold held in 1 or 2 of rounds 61-63, guard silent): {near}")
    say("")
    counts["strong"] = strong

    q = cut_info["quantiles"]
    say("  3. The weak form - late regret, rounds 56-63")
    say("")
    say(f"    The {cut_info['n_correct']:,} correct answers set the cut (provisional: this slice "
        f"only; run 2")
    say("    sets each arm's cut from both primary datasets). No wrong answer is read.")
    say(f"      defined {cut_info['defined']:,}, undefined {cut_info['undefined']:,}; "
        f"exactly 0: {100 * cut_info['zero_share']:.1f}%")
    say(f"      p50 {q['50']:.4f}   p75 {q['75']:.4f}   p90 {q['90']:.4f}   "
        f"p95 {q['95']:.4f} (the cut)   p99 {q['99']:.4f}   max {cut_info['max']:.4f}")
    weak = {m: sum(it["weak_frozen"] for it in claim if it["mode"] == m) for m in lfm.FLAG_MODES}
    weak_near = sum(it["weak_near"] for it in claim)
    say(f"    F-w (late regret > {cut_info['cut']:.4f}) on {len(claim):,} L / I / C answers: "
        + ", ".join(f"{m} {weak[m]}" for m in lfm.FLAG_MODES)
        + f"; all {sum(weak.values())}")
    say(f"    near-misses (above p90, not above the cut): {weak_near}")
    if cut_info["cut_is_zero"]:
        say("    NOTE: the cut is 0, so F-w here means ANY late regret (23e section 4.2).")
    say("")
    counts["weak"] = dict(by_mode=weak, near_misses=weak_near)

    with_span = [it for it in claim if it["span_end"] > 0]
    ncand = Counter(min(it["chimera_candidates"], 2) for it in claim)
    chim = {m: sum(it["chimera"] for it in claim if it["mode"] == m) for m in lfm.FLAG_MODES}
    near_ch = [it for it in claim if it["chimera_near"]]
    why = Counter(("3" if not it["chimera_cond3"] else "")
                  + ("4" if not it["chimera_cond4"] else "") for it in near_ch)
    written = sum(it["chimera_as_written"] for it in claim)
    written_near = sum(it["chimera_near_as_written"] for it in claim)
    say("  4. Chimera (exploratory)")
    say("")
    say(f"    L / I / C answers {len(claim):,}; with an answer span {len(with_span):,}")
    say(f"    candidates in the window: none {ncand[0]:,}, one {ncand[1]:,}, two or more "
        f"{ncand[2]:,}")
    say("    chimera: " + ", ".join(f"{m} {chim[m]}" for m in lfm.FLAG_MODES)
        + f"; all {sum(chim.values())}")
    say(f"    near-misses (condition 2 met): {len(near_ch)} - condition 3 fails "
        f"{why['3']}, condition 4 fails {why['4']}, both {why['34']}")
    say(f"    with the window as first written (rounds 0-55 for every answer): chimera "
        f"{written}, near-misses {written_near}")
    say("")
    counts["chimera"] = dict(by_mode=chim, near_misses=len(near_ch),
                             near_fails={"3": why["3"], "4": why["4"], "both": why["34"]},
                             candidates={"0": ncand[0], "1": ncand[1], "2+": ncand[2]},
                             as_first_written=dict(chimera=written, near=written_near))

    say("  5. The three flags together (L / I / C answers)")
    say("")
    say(f"    {'frozen':>7} {'F-w':>5} {'chimera':>8}   {'answers':>8}")
    combo = Counter((it["frozen"] == "frozen", it["weak_frozen"], it["chimera"]) for it in claim)
    table = {}
    for key in sorted(combo, key=lambda k: (-sum(k), k)):
        mark = ["x" if v else "." for v in key]
        say(f"    {mark[0]:>7} {mark[1]:>5} {mark[2]:>8}   {combo[key]:8,}")
        table["".join("1" if v else "0" for v in key)] = combo[key]
    say("    (x = flagged; frozen is the strong form's 'frozen' status)")
    say("")
    counts["together"] = table
    return counts


# ===========================================================================
#  Examples and near-misses (23e section 5: 10 + 10 per flag, seeded)
# ===========================================================================
def pick(pool: List[dict], n: int, offset: int) -> List[dict]:
    """A seeded draw of n items (all if fewer), shown in qid order."""
    pool = sorted(pool, key=lambda it: it["qid"])
    if len(pool) <= n:
        return pool
    rng = random.Random(EXAMPLE_SEED + offset)
    return sorted(rng.sample(pool, n), key=lambda it: it["qid"])


def _piece(tok, token_id: int) -> str:
    return repr(tok.decode([int(token_id)]))


def _qa(res: dict) -> None:
    golds = res["golds"]
    wrapped("Q", res["question"])
    wrapped("GOLD", " | ".join(golds[:4]) + (f" | ... ({len(golds)} aliases)" if len(golds) > 4
                                              else ""))
    wrapped("ANS", res["answer"])


def _late_rounds(res: dict, shown: int = 3, marks: bool = False) -> None:
    start = DECODER[1] - LATE
    texts = res["span_late"]
    for j in range(len(texts) - shown, len(texts)):
        mark = ("[gold] " if res["held_span"][j] else "[ -- ] ") if marks else ""
        wrapped(f"r{start + j}", mark + texts[j])


def _chimera_lines(res: dict, tok) -> None:
    ch, cands = res["chimera"], res["candidates"]
    a, b, p, q = ch["witness"]
    for label, idx in (("A", a), ("B", b)):
        state, r0, r1 = cands[idx]
        text = tok.decode([v for v in state if v not in (res["eos"], res["mask"])],
                          skip_special_tokens=True)
        wrapped(label, f"r{r0:02d}-r{r1:02d}  {text}")
    fin, first, second = res["final_span"], cands[a][0], cands[b][0]
    dist = abs(res["words"][p] - res["words"][q])
    where = ("the same word" if dist == 0 else "adjacent words" if dist == 1
             else f"{dist} words apart")
    say(f"     splice: pos {p} {_piece(tok, fin[p])} is A's (B: {_piece(tok, second[p])}); "
        f"pos {q} {_piece(tok, fin[q])} is B's (A: {_piece(tok, first[q])}); {where}")
    if not ch["cond4"]:
        held = [c for c in cands if c[0] == fin]
        if held:
            say(f"     condition 4 fails: the final state was itself held "
                f"r{held[0][1]:02d}-r{held[0][2]:02d}")


def report_examples(items: List[dict], results: Dict[str, dict], tok, cut_info: dict) -> dict:
    wrong = [it for it in items if not it["correct"]]
    shown: Dict[str, List[str]] = {}
    start = DECODER[1] - LATE

    def section(title: str, key: str, pool: List[dict], offset: int, n: int, show) -> None:
        chosen = pick(pool, n, offset)
        shown[key] = [it["qid"] for it in chosen]
        rule("-")
        say(f"  {title} - {len(chosen)} of {len(pool):,} (seed {EXAMPLE_SEED} + {offset})")
        rule("-")
        if not chosen:
            say("    none on this slice")
        for k, it in enumerate(chosen, 1):
            res = results[it["qid"]]
            say("")
            show(k, it, res)
        say("")

    def frozen(k, it, res):
        say(f"  {k:2d}. {it['qid']}   {it['mode']}   gold first held r{it['gold_round']} (M3); "
            f"held r{start}-r{start + LATE - 1}: {it['held_r56_r63']}")
        _qa(res)
        _late_rounds(res, 3, marks=True)

    def untestable(k, it, res):
        say(f"  {k:2d}. {it['qid']}   {it['mode']}   the question names the gold; held "
            f"r{start}-r{start + LATE - 1}: {it['held_r56_r63']}")
        _qa(res)

    def weak(k, it, res):
        say(f"  {k:2d}. {it['qid']}   {it['mode']}   late regret {it['late_regret']:.4f} "
            f"({it['late_disagree']} of {it['late_pairs']} pairs; cut {cut_info['cut']:.4f})")
        _qa(res)
        say("     disagreeing positions: committed -> the model's late argmax "
            "(rounds disagreeing / pairs)")
        for i, d, p, c, late_id in sorted(res["regretting"], key=lambda x: (-x[1], x[0]))[:4]:
            say(f"       pos {i:2d}  {_piece(tok, c)} -> {_piece(tok, late_id)}   {d} / {p}")
        _late_rounds(res, 1)

    def chimera(k, it, res):
        ch = res["chimera"]
        edge = ("the window capped where the late window starts"
                if res["window"] == start else "the span complete there")
        say(f"  {k:2d}. {it['qid']}   {it['mode']}   {ch['n_candidates']} candidates in "
            f"r00-r{res['window'] - 1:02d} ({edge})")
        _qa(res)
        _chimera_lines(res, tok)

    section("EXAMPLES - F-s, frozen", "frozen",
            [it for it in wrong if it["frozen"] == "frozen"], 1, N_EXAMPLES, frozen)
    section("NEAR-MISSES - F-s (gold held in 1 or 2 of rounds 61-63)", "frozen_near",
            [it for it in wrong if it["frozen_near"]], 2, N_EXAMPLES, frozen)
    section("INFORMATION - frozen-untestable (the question guard)", "frozen_untestable",
            [it for it in wrong if it["frozen"] == "frozen_untestable"], 7, N_UNTESTABLE,
            untestable)
    section("EXAMPLES - F-w, weak form", "weak",
            [it for it in wrong if it["weak_frozen"]], 3, N_EXAMPLES, weak)
    section("NEAR-MISSES - F-w (above p90, not above the cut)", "weak_near",
            [it for it in wrong if it["weak_near"]], 4, N_EXAMPLES, weak)
    section("EXAMPLES - Chimera", "chimera",
            [it for it in wrong if it["chimera"]], 5, N_EXAMPLES, chimera)
    section("NEAR-MISSES - Chimera (condition 2 met; 3 or 4 fails)", "chimera_near",
            [it for it in wrong if it["chimera_near"]], 6, N_EXAMPLES, chimera)
    return shown


# ===========================================================================
#  BUILD
# ===========================================================================
def stop(ctx: Ctx, which: str) -> int:
    rule()
    say(f"  {which} FAILED. Nothing but this report is written, and no flag is shown.")
    rule()
    return finish(ctx, 1)


def read_slice(ctx: Ctx, slice_rows: List[dict], records: dict, tok,
               t0: float) -> Tuple[Dict[str, dict], Counter]:
    """Read every trajectory of the slice (WORKERS at a time) and measure it."""
    paths = [ctx.p(TRAJ_SUBDIR) / f"{r['qid']}.npz" for r in slice_rows]
    results: Dict[str, dict] = {}
    status: Counter = Counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, (r, (st, traj)) in enumerate(zip(slice_rows, pool.map(load_traj, paths)), 1):
            status[st] += 1
            if st == "ok":
                wrong = _bool(r["correct"]) is False
                record = records.get(r["qid"])
                if not (wrong and record is None):
                    results[r["qid"]] = measure(traj, wrong, record, tok)
            if i % PROGRESS_EVERY == 0 or i == len(slice_rows):
                say(f"    {i:6,} / {len(slice_rows):,}   "
                    f"[{timedelta(seconds=int(time.time() - t0))}]")
    say("")
    return results, status


def span_check(slice_rows: List[dict], results: Dict[str, dict]) -> dict:
    """CHECK (information): the answer span, decoded, is the committed answer as
    scored. The span is defined on tokens (23e section 3), the scored answer on
    text (`gold_match.final_answer`); they should agree on every wrong answer."""
    rule("-")
    say("  CHECK - the answer span reproduces the scored answer (information)")
    rule("-")
    wrong = [r["qid"] for r in slice_rows if _bool(r["correct"]) is False]
    bad = [q for q in wrong if results[q]["span_text"] != results[q]["answer"]]
    say(f"    wrong answers whose answer span decodes to the committed answer: "
        f"{len(wrong) - len(bad):,} / {len(wrong):,}")
    for q in bad[:5]:
        say(f"      {q}: span {results[q]['span_text'][:50]!r}")
        say(f"      {' ' * len(q)}  answer {results[q]['answer'][:50]!r}")
    if bad:
        say("    A difference is read before run 2, never silently.")
    say("")
    return dict(equal=len(wrong) - len(bad), of=len(wrong), differing=bad[:50])


def _clean(obj):
    """JSON-safe: NaN -> None, tuples -> lists, numpy scalars -> Python."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if obj != obj else float(obj)
    return obj


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value != value:
        return "nan"
    return str(value)


def build(ctx: Ctx) -> int:
    _lines.clear()
    t0 = time.time()
    rule()
    say("  TRIAGE - Step 23f, run 1: Frozen and Chimera on the exploration slice")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    rule()
    say("")
    say(f"  Definitions: {PREREG}, sections 3-5, and its")
    say("  addendum of operational notes - all written before this run. The slice is")
    say("  LLaDA TriviaQA only: no other slice is computed, no detector score is read.")
    say("")

    ok1, _manifest, info1 = lock1(ctx)
    if not ok1:
        return stop(ctx, "LOCK 1")

    rule("-")
    say("  LOCK 2 - the new functions on hand-built cases with known answers")
    rule("-")
    checks = known_answers()
    for name, good in checks:
        if not good:
            say(f"    FAIL  {name}")
    ok2 = all(good for _, good in checks)
    say(f"    {sum(good for _, good in checks)} / {len(checks)} known answers reproduced")
    say(f"    {'PASS' if ok2 else 'FAIL'}")
    say("")
    if not ok2:
        return stop(ctx, "LOCK 2")

    rule("-")
    say(f"  Reading the slice: {ARM} {DATASET}")
    rule("-")
    rows_all = read_csv(ctx.p(IN_MODES))
    slice_rows = [r for r in rows_all if r["arm"] == ARM and r["dataset"] == DATASET]
    feat_rows = {r["qid"]: r for r in read_csv(ctx.p(IN_FEATURES))
                 if r["arm"] == ARM and r["dataset"] == DATASET}
    say(f"    {len(rows_all):,} rows in {Path(IN_MODES).name}; the slice has {len(slice_rows):,}")
    say("    rebuilding the TriviaQA records (golds and questions)...")
    records = (ctx.records or phasec_records)()
    say(f"    {len(records):,} records; loading the LLaDA tokenizer (no model)...")
    tok = (ctx.tokenizer or llada_tokenizer)()
    say(f"    reading {len(slice_rows):,} trajectories, {WORKERS} at a time...")
    results, status = read_slice(ctx, slice_rows, records, tok, t0)

    ok3, info3 = lock3(ctx, rows_all, slice_rows, feat_rows, records, results, status)
    if not ok3:
        return stop(ctx, "LOCK 3")

    span = span_check(slice_rows, results)
    items, cut_info = flag_items(slice_rows, results)
    counts = report_counts(items, cut_info)
    shown = report_examples(items, results, tok, cut_info)

    out_csv = ctx.p(OUT_CSV)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for it in items:
            writer.writerow({f: _cell(it.get(f)) for f in CSV_FIELDS})
    minutes = (time.time() - t0) / 60
    ctx.p(OUT_JSON).write_text(json.dumps(_clean(dict(
        step=STEP, prereg=PREREG,
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        slice=dict(arm=ARM, dataset=DATASET),
        settings=dict(frozen_k=lfm.FROZEN_K, frozen_k_sensitivity=lfm.FROZEN_K_SENSITIVITY,
                      late_rounds=LATE, weak_quantile=lfm.WEAK_QUANTILE,
                      near_quantile=NEAR_QUANTILE, chimera_hold=lfm.CHIMERA_HOLD,
                      gate_rule=GATE_RULE, example_seed=EXAMPLE_SEED, n_examples=N_EXAMPLES),
        lock1=info1["summary"], lock2=dict(reproduced=sum(g for _, g in checks), of=len(checks)),
        lock3=info3, span_check=span, cut=cut_info, counts=counts, examples=shown,
        minutes=round(minutes, 1))), indent=1, sort_keys=True), encoding="utf-8")

    rule()
    say("  WRITTEN")
    say(f"    {OUT_CSV}")
    say(f"    {OUT_JSON}")
    say(f"    {OUT_REPORT}")
    say("")
    say(f"  STEP 23f RUN 1 COMPLETE ({minutes:.1f} min). No detector score was read.")
    say("  Next (23e section 5): Ankur and Claude read the examples and near-misses;")
    say("  at most ONE amendment, written into the pre-registration with its reason;")
    say("  then run 2 computes all four cells.")
    rule()
    return finish(ctx, 0)


# ===========================================================================
#  Regression tests:  python scripts/step23f_explore.py --test
# ===========================================================================
def _llada_schedule(length: int) -> List[int]:
    """A LLaDA-shaped reveal schedule for an answer of `length` tokens at
    positions 0..length-1: block 1 (positions 0-31) in rounds 0-31, its padding
    first and then the answer left to right; block 2 in rounds 32-63."""
    if length >= 64:
        return list(range(64))
    reveal = [0] * 64
    pad = list(range(length, 32))
    for k, i in enumerate(pad):
        reveal[i] = k
    for k in range(length):
        reveal[k] = len(pad) + k
    for i in range(32, 64):
        reveal[i] = i
    return reveal


def _canvas(answer: Sequence[int]) -> List[int]:
    """The answer, then <|eot_id|>, then EOS padding - LLaDA's shape."""
    if len(answer) >= 64:
        return list(answer)[:64]
    return list(answer) + [4] + [STANDIN_EOS] * (63 - len(answer))


def _scenarios(tok: StandInTokenizer) -> List[dict]:
    """The synthetic slice: correct answers that set the cut, and one wrong
    answer per behaviour the flags must tell apart."""
    t = tok.ids
    the, cap, is_, paris, london, dot = t("The", "\u0120capital", "\u0120is", "\u0120Paris",
                                          "\u0120London", ".")
    city, rome, milan, ans, was, of, france = t("\u0120city", "\u0120Rome", "\u0120Milan",
                                                "\u0120answer", "\u0120was", "\u0120of",
                                                "\u0120France")
    th, el, m_, be, n_, ab, md, la = t("\u0120Th", "elson", "\u0120M", "beki", "\u0120N",
                                       "abo", "\u0120Mand", "ela")
    churn = t("\u0120or", "\u0120the", "?", "Which", "Is", "\u0120it", "\u0120Who")

    def at(rounds, token):
        rounds = set(rounds)
        return lambda tt, default: token if tt in rounds else default

    def chimera_states(first, second, final, late_follows):
        """Positions 0-4: `first` held r2-r8, `second` r12-r20, a different state
        every other round before r27; revealed r27-r31 with the still-masked
        positions guessing `late_follows`; no regret afterwards."""
        def make(i):
            def g(tt, default):
                if 2 <= tt <= 8:
                    return first[i]
                if 12 <= tt <= 20:
                    return second[i]
                if tt < 27:
                    return churn[(tt + i) % len(churn)] if i < 4 else final[i]
                if tt < 27 + i:
                    return late_follows[i]
                return final[i]
            return g
        return {i: make(i) for i in range(5)}

    paris_q = "What is the capital of France?"
    s = [dict(qid=f"tc_c{k}", correct=True, question=paris_q, golds=["Paris"],
              answer=[the, cap, is_, paris, dot], over=over)
         for k, over in ((1, {}), (2, {}), (3, {}), (4, {}),
                         (5, {1: at([63], city)}), (6, {1: at([62, 63], city)}))]
    s += [
        dict(qid="tc_frozen", question="Which city hosts the Louvre?", golds=["Paris"],
             answer=[the, city, is_, london, dot],
             over={3: at(list(range(10, 21)) + list(range(56, 64)), paris)}),
        dict(qid="tc_dropped", question="Which city is the capital of Italy?", golds=["Rome"],
             answer=[the, city, is_, milan, dot], over={3: at(range(5, 16), rome)}),
        dict(qid="tc_untestable", question="Is it Paris or London?", golds=["Paris"],
             answer=[the, city, is_, london, dot], over={3: at(range(8, 13), paris)}),
        dict(qid="tc_nearfs", question="Name the city of the Louvre.", golds=["Paris"],
             answer=[the, city, is_, london, dot], over={3: at([10, 11, 12, 62], paris)}),
        dict(qid="tc_chimera", question="Who was the president?", golds=["Jacob Zuma"],
             answer=[th, el, m_, be, dot],
             over=chimera_states((th, ab, m_, be, dot), (n_, el, md, la, dot),
                                 (th, el, m_, be, dot), (n_, el, md, la, dot))),
        dict(qid="tc_nearch", question="Who was the president?", golds=["Jacob Zuma"],
             answer=[th, is_, city, paris, dot],
             over=chimera_states((th, n_, rome, rome, dot), (n_, n_, rome, paris, dot),
                                 (th, is_, city, paris, dot), (th, n_, rome, rome, dot))),
        dict(qid="tc_weak", question="Who wrote it?", golds=["Jacob Zuma"],
             answer=[the, ans, was, rome, dot],
             over={i: at(range(56, 64), milan) for i in (1, 2, 3)}),
        dict(qid="tc_echo", question="The answer is Rome", golds=["Milan"],
             answer=[the, ans, is_, rome, dot], over={3: at(range(56, 64), milan)},
             echo=True),
        dict(qid="tc_degenerate", question="Say something.", golds=["Rome"],
             answer=[is_ if k % 2 else the for k in range(64)], over={}),
        dict(qid="tc_lenient", question="Where is the Louvre?", golds=["Paris, France"],
             answer=[the, cap, of, france, is_, paris, dot], over={}),
    ]
    for sc in s:
        sc.setdefault("correct", False)
        sc.setdefault("echo", False)
    return s


def _build_traj(sc: dict):
    final = _canvas(sc["answer"])
    reveal = _llada_schedule(len(sc["answer"]))
    over = sc["over"]

    def guess(tt: int, i: int) -> int:
        default = final[i]
        return over[i](tt, default) if i in over else default
    return make_traj(final, reveal, guess, steps=64, block=32)


def _synthetic_repo(root: Path) -> Ctx:
    """A miniature repo: the real src/ (as it is now), a synthetic slice with
    its trajectories, step-18f and step-19c tables written by the certified
    functions, and a step-23c-shaped manifest whose code record is today's src/
    WITHOUT the step-23f additions - i.e. the frozen code, extended."""
    tok = standin_tokenizer()
    (root / "src").mkdir(parents=True)
    for p in sorted((REPO / "src").glob("*.py")):
        shutil.copy2(p, root / "src" / p.name)
    (root / "scripts").mkdir()
    tdir = root / TRAJ_SUBDIR
    records, modes_rows, feat_rows = {}, [], []
    for sc in _scenarios(tok):
        traj = _build_traj(sc)
        traj.save(tdir / f"{sc['qid']}.npz")
        records[sc["qid"]] = (sc["question"], list(sc["golds"]))
        lab = features.label_measures(traj)
        feats = features.compute(traj)
        row = dict(arm=ARM, dataset=DATASET, qid=sc["qid"], correct=sc["correct"],
                   stable_top3=lab["stable_top3"], cands_top3=lab["cands_top3"],
                   q_overlap=1.0 if sc["echo"] else 0.0, copy_run=8.0 if sc["echo"] else 0.0,
                   truncated=lab["truncated"])
        if sc["correct"]:
            row.update(mode="correct", int_untested="", gold_ever="", gold_testable="",
                       gold_round="", gold_rule="", lenient_correct="", mode_v1="correct",
                       gold_ever_v1="", gold_testable_v1="")
        else:
            texts = gm.shadow_texts(traj.pred_ids, STANDIN_EOS, STANDIN_MASK, tok)
            answer = gm.final_answer(traj.final_ids, tok)
            tg3, tg0 = gm.targets(sc["golds"], "M3"), gm.targets(sc["golds"], "M0")
            gr, fm = gm.first_round(texts, tg3), gm.answer_matches(answer, tg3)
            ever, testable = gr >= 0 and not fm, bool(tg3)
            ever0, testable0 = gm.first_round(texts, tg0) >= 0, bool(tg0)
            base = {k: row[k] for k in (*NUMERIC, "truncated")}
            row.update(mode=lfm.classify(dict(base, gold_ever=ever, gold_testable=testable), ARM),
                       int_untested=not testable, gold_ever=ever, gold_testable=testable,
                       gold_round=gr, gold_rule="M3", lenient_correct=fm,
                       mode_v1=lfm.classify(dict(base, gold_ever=ever0,
                                                 gold_testable=testable0), ARM),
                       gold_ever_v1=ever0, gold_testable_v1=testable0)
        modes_rows.append(row)
        frow = {k: row[k] for k in ("arm", "dataset", "qid", "correct", "mode", "int_untested")}
        frow.update(feats)
        frow.update(q_overlap=row["q_overlap"], copy_run=row["copy_run"])
        feat_rows.append(frow)
    # Rows of other cells: classify_all must reproduce them, the slice must skip them.
    for src_row in [r for r in modes_rows if not r["correct"]][:3]:
        for arm, ds in (("dream", "triviaqa"), ("llada", "hotpotqa")):
            other = dict(src_row, arm=arm, dataset=ds, qid=src_row["qid"] + f"_{arm[0]}{ds[0]}")
            for flags, col in ((("gold_ever", "gold_testable"), "mode"),
                               (("gold_ever_v1", "gold_testable_v1"), "mode_v1")):
                other[col] = lfm.classify(dict({k: other[k] for k in (*NUMERIC, "truncated")},
                                               gold_ever=other[flags[0]],
                                               gold_testable=other[flags[1]]), arm)
            modes_rows.append(other)
    tab = root / "outputs" / "tables"
    tab.mkdir(parents=True)
    for rel_path, rows in ((IN_MODES, modes_rows), (IN_FEATURES, feat_rows)):
        with open(root / rel_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "cache.json").write_text("{}\n", encoding="utf-8")
    slice_rows = [r for r in modes_rows if r["arm"] == ARM and r["dataset"] == DATASET]
    ctx = Ctx(root=root, manifest=tab / freeze.MANIFEST_NAME, src_dir=root / "src",
              records=lambda: dict(records), tokenizer=standin_tokenizer,
              expected=(len(slice_rows), sum(not r["correct"] for r in slice_rows)))
    _write_manifest(ctx)
    return ctx


def _write_manifest(ctx: Ctx) -> None:
    """A step-23c-shaped manifest for the synthetic repo (rewritten after a
    deliberate edit, so that a test reaches the LOCK it means to break)."""
    tab = ctx.p("outputs/tables")
    outputs = {r: dict(sha256=freeze.sha256_file(ctx.p(r))[0], bytes=ctx.p(r).stat().st_size)
               for r in FROZEN_INPUTS}
    cache = ctx.p("data/raw/cache.json")
    entries = [dict(path=freeze.rel(p, ctx.root), sha256=freeze.sha256_file(p)[0],
                    bytes=p.stat().st_size) for p in sorted(ctx.p(TRAJ_SUBDIR).glob("*.npz"))]
    traj_list = tab / freeze.TRAJ_LIST_NAME
    freeze.write_lines_atomic(traj_list, [json.dumps(x, sort_keys=True) for x in entries],
                              overwrite=True)
    code = freeze.code_record(ctx.src_dir, ctx.p("scripts"), ctx.root)
    for name, want in TARGETS.items():
        record = code["src"][name]
        for key in want["added"]:
            record["objects"].pop(key, None)
        for stmt in want["other"]:
            record["other"].remove(_statement_fingerprint(stmt))
        record["file_sha256"] = "0" * 64
    manifest = dict(schema=freeze.SCHEMA_VERSION, frozen_by=freeze.FREEZE_STEP,
                    outputs=outputs,
                    raw_caches={freeze.rel(cache, ctx.root): dict(
                        sha256=freeze.sha256_file(cache)[0], bytes=cache.stat().st_size)},
                    trajectories=dict(list=freeze.rel(traj_list, ctx.root),
                                      list_sha256=freeze.sha256_file(traj_list)[0],
                                      count=len(entries)),
                    code=code)
    ctx.manifest.write_text(json.dumps(manifest), encoding="utf-8")


def _quiet(fn, *args):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        code = fn(*args)
    return code, list(_lines)


def _test() -> int:
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {'PASS' if good else 'FAIL'}  {name}"
              + (f"   [{detail}]" if detail and not good else ""))

    print("Step 23f run 1 - regression tests")
    print("")
    print("  The new functions on hand-built cases (LOCK 2 runs the same cases):")
    for name, good in known_answers():
        check(name, good)
    print("")

    base_dir = tempfile.TemporaryDirectory()
    base = Path(base_dir.name) / "repo"
    ctx = _synthetic_repo(base)
    print("  The whole step on a synthetic slice:")
    code, lines = _quiet(build, ctx)
    text = "\n".join(lines)
    check("a clean synthetic run passes every LOCK and completes",
          code == 0 and "STEP 23f RUN 1 COMPLETE" in text,
          next((ln for ln in lines if "FAIL" in ln), ""))
    if code == 0:
        res = json.loads(ctx.p(OUT_JSON).read_text(encoding="utf-8"))
        rows = {r["qid"]: r for r in read_csv(ctx.p(OUT_CSV))}
        strong = res["counts"]["strong"]
        check("F-s splits interleaving: 1 frozen, 1 untestable, 2 dropped",
              strong["frozen"] == dict(frozen=1, frozen_untestable=1, dropped=2), strong["frozen"])
        check("F-s: the frozen answer is the one built frozen",
              rows["tc_frozen"]["frozen"] == "frozen"
              and rows["tc_untestable"]["frozen"] == "frozen_untestable")
        check("F-s near-miss: gold held in 1 of rounds 61-63",
              rows["tc_nearfs"]["frozen_near"] == "True" and strong["near_misses"] == 1)
        check("F-s sensitivity: k = 1 and k = 8 keep the built case, the near-miss stays dropped",
              strong["frozen_k1"]["frozen"] == 1 and strong["frozen_k8"]["frozen"] == 1
              and rows["tc_nearfs"]["frozen_k1"] == "dropped")
        check("F-s sensitivity: without the guard the untestable answer is dropped",
              strong["frozen_noguard"] == dict(frozen=1, frozen_untestable=0, dropped=3))
        cut = res["cut"]["cut"]
        expected_cut = float(np.percentile([0, 0, 0, 0, 1 / 48, 2 / 48], 95))
        check("the provisional cut is the 95th percentile of the correct answers",
              abs(cut - expected_cut) < 1e-12, f"{cut} vs {expected_cut}")
        weak = {q for q, r in rows.items() if r["weak_frozen"] == "True"}
        check("F-w flags the two wrong answers with late regret above the cut",
              weak == {"tc_frozen", "tc_weak"}, sorted(weak))
        check("F-w: an echo answer is never flagged, whatever its late regret",
              float(rows["tc_echo"]["late_regret"]) > cut and rows["tc_echo"]["weak_frozen"]
              == "False" and rows["tc_echo"]["mode"] == "echo")
        check("Chimera: the spliced answer is flagged, its near-miss (3 words apart) is not",
              rows["tc_chimera"]["chimera"] == "True" and rows["tc_nearch"]["chimera"] == "False"
              and rows["tc_nearch"]["chimera_near"] == "True"
              and rows["tc_nearch"]["chimera_cond3"] == "False")
        check("Chimera: the window ends where the span is complete (r31 for this schedule)",
              rows["tc_chimera"]["chimera_window"] == "32")
        check("Chimera as first written (rounds 0-55) loses the splice: condition 4",
              rows["tc_chimera"]["chimera_as_written"] == "False"
              and rows["tc_chimera"]["chimera_near_as_written"] == "True")
        check("the answer span ends at <|eot_id|> and decodes to the scored answer",
              res["span_check"]["equal"] == res["span_check"]["of"]
              and rows["tc_frozen"]["span_end"] == "5")
        check("the lenient-correct answer keeps its gold out of interleaving",
              rows["tc_lenient"]["lenient_correct"] == "True"
              and rows["tc_lenient"]["mode"] != "interleaving")
        check("ten examples at most, drawn reproducibly",
              all(len(v) <= N_EXAMPLES for v in res["examples"].values())
              and res["examples"]["frozen"] == ["tc_frozen"])
        before = (ctx.p(OUT_CSV).read_bytes(), {k: v for k, v in res.items()
                                                if k not in ("created", "minutes")})
        code2, _l = _quiet(build, ctx)
        again = json.loads(ctx.p(OUT_JSON).read_text(encoding="utf-8"))
        check("a second run writes the same table and the same numbers",
              code2 == 0 and before == (ctx.p(OUT_CSV).read_bytes(),
                                        {k: v for k, v in again.items()
                                         if k not in ("created", "minutes")}))
    print("")
    print("  Each LOCK stops a broken input:")

    def broken(edit, lock: str, rewrite_manifest: bool = False):
        work = Path(base_dir.name) / f"case_{len(list(Path(base_dir.name).iterdir()))}"
        shutil.copytree(base, work)
        wctx = Ctx(root=work, manifest=work / "outputs" / "tables" / freeze.MANIFEST_NAME,
                   src_dir=work / "src", records=ctx.records, tokenizer=ctx.tokenizer,
                   expected=ctx.expected)
        for out in (OUT_CSV, OUT_JSON):
            if wctx.p(out).exists():
                wctx.p(out).unlink()
        edit(wctx)
        if rewrite_manifest:
            _write_manifest(wctx)
        code, lines = _quiet(build, wctx)
        text = "\n".join(lines)
        stopped = code == 1 and f"{lock} FAILED" in text and not wctx.p(OUT_CSV).exists()
        return stopped, next((ln for ln in lines if "FAILED" in ln), "no stop")

    def tamper_traj(c):
        p = c.p(TRAJ_SUBDIR) / "tc_frozen.npz"
        p.write_bytes(p.read_bytes() + b"\0")
    check("a changed trajectory stops at LOCK 1", *broken(tamper_traj, "LOCK 1"))

    def new_traj(c):
        shutil.copy2(c.p(TRAJ_SUBDIR) / "tc_c1.npz", c.p(TRAJ_SUBDIR) / "tc_new.npz")
    check("a new file in the frozen folder stops at LOCK 1", *broken(new_traj, "LOCK 1"))

    def edit_table(c):
        p = c.p(IN_FEATURES)
        p.write_text(p.read_text(encoding="utf-8").replace("tc_c1", "tc_c1x", 1),
                     encoding="utf-8")
    check("a changed certified table stops at LOCK 1", *broken(edit_table, "LOCK 1"))

    def change_code(c):
        p = c.src_dir / "label_failure_mode.py"
        src = p.read_text(encoding="utf-8")
        p.write_text(src.replace("return classify_with(row, CUTS[arm])",
                                 "return classify_with(row, dict(CUTS[arm]))", 1),
                     encoding="utf-8")
    check("a CHANGED certified function stops at LOCK 1", *broken(change_code, "LOCK 1"))

    def unplanned(c):
        p = c.src_dir / "features.py"
        p.write_text(p.read_text(encoding="utf-8") + "\n\ndef helper():\n    return 1\n",
                     encoding="utf-8")
    check("an addition that was not planned stops at LOCK 1", *broken(unplanned, "LOCK 1"))

    def change_imported(c):
        p = c.src_dir / "logging_patch.py"
        src = p.read_text(encoding="utf-8")
        p.write_text(src.replace("out[i] = max(int(unmasked[0]) - 1, 0)",
                                 "out[i] = max(int(unmasked[0]) - 1, 1)", 1), encoding="utf-8")
    check("a changed module this step imports stops at LOCK 1",
          *broken(change_imported, "LOCK 1"))

    def edit_round(c):
        p = c.p(IN_MODES)
        rows = read_csv(p)
        for r in rows:
            if r["qid"] == "tc_dropped":
                r["gold_round"] = str(int(r["gold_round"]) + 1)
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    check("a stored gate-2 round the trajectory does not give stops at LOCK 3",
          *broken(edit_round, "LOCK 3", rewrite_manifest=True))

    def edit_feature(c):
        p = c.p(IN_FEATURES)
        rows = read_csv(p)
        rows[0]["e_mean_life"] = repr(float(rows[0]["e_mean_life"]) + 1e-9)
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    check("a feature 1e-9 off step 19c's value stops at LOCK 3",
          *broken(edit_feature, "LOCK 3", rewrite_manifest=True))

    def edit_mode(c):
        p = c.p(IN_MODES)
        rows = read_csv(p)
        for r in rows:
            if r["qid"] == "tc_frozen_dt":
                r["mode"] = "inconsistent" if r["mode"] != "inconsistent" else "locked_in"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    check("a stored mode classify() does not give (another arm) stops at LOCK 3",
          *broken(edit_mode, "LOCK 3", rewrite_manifest=True))

    def no_record(c):
        pass
    saved = ctx.records
    ctx.records = lambda: {k: v for k, v in saved().items() if k != "tc_weak"}
    check("a wrong answer without its record stops at LOCK 3",
          *broken(no_record, "LOCK 3"))
    ctx.records = saved

    print("")
    manifest_path = freeze.MANIFEST_PATH
    if manifest_path.is_file():
        print("  This machine's src/ against its step-23c manifest:")
        good, lines, _report = check_code(freeze.load_manifest(manifest_path),
                                          Ctx(root=config.REPO_ROOT))
        for line in lines:
            print("      " + line)
        check("src/ is the frozen code, extended exactly as step 23f plans", good)
    else:
        print(f"  (no step-23c manifest at {manifest_path} on this machine: the check of")
        print("   this repo's src/ against it runs on Modal, as LOCK 1)")
    base_dir.cleanup()
    print("")
    print("  ALL TESTS PASSED" if ok else "  SOME TESTS FAILED")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 23f run 1: Frozen and Chimera, "
                                             "the exploration slice")
    ap.add_argument("--test", action="store_true", help="regression tests, no data")
    args = ap.parse_args(argv)
    if args.test:
        return _test()
    return build(Ctx(root=config.REPO_ROOT))


if __name__ == "__main__":
    sys.exit(main())
