#!/usr/bin/env python3
"""
Step 23f, run 2 - Frozen and Chimera on all four cells, amendment A1 in force
============================================================================

    python scripts/step23f_counts.py --test                               laptop, no data
    modal run --detach modal_app.py::run_cpu --script step23f_counts.py   Modal, ~40-60 min

CPU only. Reads every primary trajectory of both arms - LLaDA and Dream,
TriviaQA and HotpotQA, 22,185 answers - two frozen tables, run 1's table, the
records and both tokenizers. No model, no detector score. Most of the time is
Volume reads (step 19c: ~36 min cold for 24,579 trajectories).

What run 2 is
-------------
claude/step23e-preregistration.md fixes the definitions (section 4, the
addendum written before run 1, and amendment A1), what is reported (section 6)
and the counts-first gate (section 7). Run 1 computed the flags on the
exploration slice, LLaDA TriviaQA. Its examples led to the one amendment that
section 5 allows:

  A1  the content guard. Late regret (F-w) and Chimera compare tokens by their
      content key: the token decoded on its own, stripped and case-folded.
      A special, whitespace or punctuation token has no content. The same word
      with or without a leading space agrees; an EOS, a newline or a full stop
      is never a disagreement and never a splice point.

Run 2 computes every flag on all four cells. The amended F-w and Chimera are
the primary rows; the definitions as first written are reported beside them.
Because F-w and Chimera were amended on it, LLaDA TriviaQA is exploration data
for F-w, H5 and Chimera (section 5.4). F-s was not amended, so all four cells
count for it.

THE LOCKS - nothing but this report is written unless all four pass
  LOCK 1  the inputs are frozen (both tables, every data/raw cache, the four
          cells' trajectories with nothing new among them), config holds the
          certified seed and decoder, and the code is the frozen code EXTENDED
          exactly as planned - every addition the reviewed run-2 version
  LOCK 2  the new functions on hand-built cases: run 1's and amendment A1's
  LOCK 3  the certified checks, re-run on all four cells: classify() (M3 and
          M0), gate 2 recomputed from the trajectories, step 19c's features
          exactly, every trajectory rebuilt on its arm's decoder
  LOCK 4  run 2 reproduces run 1: on LLaDA TriviaQA every definition as first
          written equals step23f_explore.csv, value for value. The amendment's
          code changed nothing it was not meant to change

OUTPUTS
  outputs/tables/step23f_counts.csv    one row per primary answer, both arms
  outputs/tables/step23f_counts.json   every count, cut, screen, gate and check
  outputs/step23f_counts.txt           this report
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import random
import shutil
import sys
import tempfile
import textwrap
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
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
    print("Are the three step-23f modules (run-2 versions) saved in src/?")
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Pre-registered settings (claude/step23e-preregistration.md)
# ---------------------------------------------------------------------------
STEP = "23f run 2"
PREREG = "claude/step23e-preregistration.md"
ARMS = ("llada", "dream")
DATASETS = ("triviaqa", "hotpotqa")              # the primary datasets
CELLS = tuple((arm, ds) for arm in ARMS for ds in DATASETS)
EXPLORATION = ("llada", "triviaqa")              # run 1's slice (section 5)
EXPECTED = {("llada", "triviaqa"): (3750, 2315), ("llada", "hotpotqa"): (7370, 5907),
            ("dream", "triviaqa"): (3742, 2089), ("dream", "hotpotqa"): (7323, 6026)}
PHASEC_WANT = {"triviaqa": 3750, "hotpotqa": 7500}   # load n = 2 x want, clean, first want
DECODER = {"llada": (64, 64, 32), "dream": (64, 64, 64)}   # gen_length, steps, block_length
MODEL = {"llada": config.MODEL_LLADA, "dream": config.MODEL_DREAM}
GATE_RULE = "M3"                                 # gate 2 as adopted by step 18f

# Section 7: the counts-first gate (19a's formula).
GATE_MDE = 0.12
AUC_ASSUMED = 0.65
Z_SUM = 1.959964 + 0.841621                      # two-sided alpha 0.05, power 0.80

# Section 6: the screens on late regret.
LENGTH_RHO = 0.5                                 # |rho| with n_content above this -> stratify
NEAR_COPY_RHO = 0.80                             # |rho| with a definitional measure -> near-copy

# Section 9: the 23g sample design, 120 per arm.
STRATA = (("S1", "frozen (F-s)", 25),
          ("S2", "chimera, not S1", 15),
          ("S3", "dropped interleaving, not S1-S2", 15),
          ("S4", "weak frozen (F-w), not S1-S3", 15),
          ("S5", "every other wrong answer", 50))
SAMPLE_PER_ARM = 120

EXAMPLE_SEED = 20260909
N_EXAMPLES = 5                                   # per flag and arm, information only
WORKERS = 32
PROGRESS_EVERY = 2000

CONFIG_EXPECTED = dict(SEED=20260909, RUN_TAG="g64s64b32", GEN_LENGTH=64,
                       DENOISING_STEPS=64, BLOCK_LENGTH=32)

# ---------------------------------------------------------------------------
#  Inputs and outputs, relative to the repo root
# ---------------------------------------------------------------------------
IN_MODES = "outputs/tables/step18f_final_modes.csv"
IN_FEATURES = "outputs/tables/step19c_features.csv"
FROZEN_INPUTS = (IN_MODES, IN_FEATURES)
IN_RUN1 = "outputs/tables/step23f_explore.csv"   # run 1's table, read by LOCK 4
TRAJ_SUBDIR = {
    ("llada", "triviaqa"): f"data/trajectories/phasec/{config.RUN_TAG}/triviaqa",
    ("llada", "hotpotqa"): f"data/trajectories/phasec/{config.RUN_TAG}/hotpotqa",
    ("dream", "triviaqa"): (f"data/trajectories/phasec_dream/dream_g{config.GEN_LENGTH}"
                            f"s{config.DENOISING_STEPS}_origin/triviaqa"),
    ("dream", "hotpotqa"): (f"data/trajectories/phasec_dream/dream_g{config.GEN_LENGTH}"
                            f"s{config.DENOISING_STEPS}_origin/hotpotqa"),
}

OUT_CSV = "outputs/tables/step23f_counts.csv"
OUT_JSON = "outputs/tables/step23f_counts.json"
OUT_REPORT = "outputs/step23f_counts.txt"

# ---------------------------------------------------------------------------
#  The code step 23f may differ from the freeze by - exactly this, nothing else
# ---------------------------------------------------------------------------
TARGETS: Dict[str, Dict[str, object]] = {
    "src/gold_match.py": dict(
        added=frozenset({"= SPECIAL_PIECE_RE", "= WORD_START_MARKERS",
                         "def special_token_ids", "def answer_span_end",
                         "def span_shadow_texts", "def round_matches",
                         "def held_at_end", "def gold_in_question", "def word_starts",
                         "def content_key", "def content_keyer"}),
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
IMPORTED = ("src/config.py", "src/freeze.py", "src/logging_patch.py",
            "src/data.py", "src/data_quality.py")

# The reviewed run-2 version of every planned addition: its fingerprint
# (freeze.fingerprint_node - the syntax tree without docstrings, the same on
# CPython 3.11-3.13). LOCK 1 compares them, so an older copy of a module -
# run 1's features.py, say, without A1 - cannot pass for run 2's.
ADDED_FINGERPRINTS: Dict[str, Dict[str, str]] = {
    "src/gold_match.py": {
        "= SPECIAL_PIECE_RE":
            "99d12b844fec29d7d5280b3de07a411a56e57f5dbfa2904a430574d062956471",
        "= WORD_START_MARKERS":
            "88ba26d646d9f0ed3bace3952e8093fa2cc2b799bfcc8191842424a3fcf9c7f6",
        "def answer_span_end":
            "29209eb0a26e0139c09e8f925a00c6fe428b77c5b28254f04141183162d66d16",
        "def content_key":
            "3cabf8110d76a3d6aa20c7b6e794d88a76a14c370ae2c4c066972113cb6913b1",
        "def content_keyer":
            "25d3f7665fd90f8e7eb89a66b27c82a53223059dac0de3662ccc3ee31e70c3db",
        "def gold_in_question":
            "c1101f9436d855607b37795b0eb443da4798c55a1ac5bc8ff7d1baef5258a92c",
        "def held_at_end":
            "08fe97245bf6c7804b3dd4496d45bcc1bef4faa8df3da52d49380f1286a9d7a1",
        "def round_matches":
            "aaacd5bc794d4b37b8dfa00627fabb26c5789a613b15404c995ca936e6ad1b8d",
        "def span_shadow_texts":
            "a419bc07c642620c2956c83d37eb40c60035f26d7f6011681593918c787db1e9",
        "def special_token_ids":
            "037eaa1d39df606b153d10ee9ee7c6f1879a6a72e65eaf9a4ecc2dbb3dd2fa3b",
        "def word_starts":
            "e8cc3ee11364a74dcd5994a41aababfd97c6fa0d6d48d88de468c5f82f458cf7",
    },
    "src/features.py": {
        "= LATE_ROUNDS":
            "9350b9841a08c01292746761b6940e92706e81f3d8d254419d1c0eed47f3e687",
        "def late_regret":
            "44acebed7c8932600757ccca410be057ff33bf77f469a376acad086f0f5faffa",
        "def late_regret_pairs":
            "486d949842306e4595f412433453eb4e5a8270a4925bbbb58004efdde4853416",
    },
    "src/label_failure_mode.py": {
        "= CALIBRATED":
            "c31cff524c8eea63f361ea559d89f2e737692a8955872620dcec3abc526c5410",
        "= CHIMERA_HOLD":
            "fcf7f33a3e4e61e0491e6fcda9c99e2a2991c2b20aa9a3419b3f6f238276d7f3",
        "= FLAG_MODES":
            "1df12ec20d2bd9407852bc5e6e9fa79563acd24965293e29d3530fa397c4df3a",
        "= FROZEN_K":
            "aff5f209ab792473c542b03ab7d971671a62415500c41a2ef1073ed7852031c1",
        "= FROZEN_K_SENSITIVITY":
            "25e722b62ce5968ce9f8c975cc27223ed6e2dcc5c0f8011ee20ffc8682b2a7ef",
        "= FROZEN_STATUSES":
            "2b925df17bbf4bf0c66f424a6c339f340e3576993e3b03ee4684e634fc0ef555",
        "= WEAK_QUANTILE":
            "b59168921d9eae5097f8ff0de1c263406e27f6938b7623230928ac926625740e",
        "def chimera":
            "1a4257f24b34a857db12ff4fd4a1170129d6fefa7ac4da42d4f72aa51b0c3f0d",
        "def chimera_rounds":
            "d871003c55c0a47996a13c53ec879e4e37a559e83d60c468c80d096f969883e9",
        "def classify_calibrated":
            "4e3dfbc492a6d90f09c3f474f65c759fd425f1a7a2ad80700f0b4d954cc46913",
        "def frozen_status":
            "cdc8b044ff98f6c417180ec4a74d62ffa3bc75df995da179162b4f44bc837326",
        "def held_states":
            "f079d69fc1502e87bef9805b731e28fe73e94e39d47235b91c768e2180f16e14",
        "def weak_frozen":
            "a631f761c642684571c0d361e4c8a4a48c686f74f6d11f1db7ea3adf1f812f96",
        "def weak_frozen_cut":
            "35fe78a08e3e709903ecb58798de97ffaa54729ff9141113778b12ef4510720e",
        "def word_index":
            "6532f1a3e51490164e9571f19b5f086aeddffdffce158c93315dd85b6f5666d1",
    },
}

MODES = lfm.MODES
LATE = features.LATE_ROUNDS
K_ALL = tuple(sorted({lfm.FROZEN_K, *lfm.FROZEN_K_SENSITIVITY}))     # 1, 3, 8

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
    synthetic repo with stand-in tokenizers and stand-in records."""
    root: Path
    manifest: Optional[Path] = None          # None: freeze.MANIFEST_PATH
    src_dir: Optional[Path] = None           # None: <root>/src
    records: Optional[Callable[[str], Dict[str, Tuple[str, List[str]]]]] = None  # dataset ->
    tokenizer: Optional[Callable[[str], object]] = None                          # arm ->
    expected: Dict[Tuple[str, str], Tuple[int, int]] = field(
        default_factory=lambda: dict(EXPECTED))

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
def phasec_records(dataset: str) -> Dict[str, Tuple[str, List[str]]]:
    """qid -> (question, gold aliases) for one Phase C dataset, rebuilt exactly as
    steps 12, 17d and 18f did: load n = 2 x want, clean, keep the first want."""
    from src import data, data_quality
    want = PHASEC_WANT[dataset]
    recs = data.load_records(dataset, n=want * 2, seed=config.SEED)
    kept, _excluded, _report = data_quality.clean_records(recs)
    return {rec.qid: (rec.question, list(rec.gold_answers)) for rec in kept[:want]}


def hf_tokenizer(arm: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL[arm], trust_remote_code=True)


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

# Run 1's vocabulary, unchanged (ids 0-39), then the pieces amendment A1's
# cases need (40-43): a word with and without a leading space, a newline.
STANDIN_PIECES = (
    "<|pad|>", "<|reserved|>", "<|endoftext|>", "<|mdm_mask|>", "<|eot_id|>",   # 0-4
    "The", "\u0120city", "\u0120is", "\u0120Paris", "\u0120London", ".",         # 5-10
    "\u0120Th", "abo", "\u0120M", "beki", "\u0120N", "elson", "\u0120Mand",      # 11-17
    "ela", "\u0120Rome", "\u0120Milan", "\u0120or", "\u0120capital", "\u0120of",  # 18-23
    "\u0120France", "?", "Which", "\u0120the", "\u2581Ka", "rachi", "Is",        # 24-30
    "\u0120it", "\u0120Who", "\u0120was", "\u0120born", "\u0120earlier",         # 31-35
    "\u0120president", "\u0120Jacob", "\u0120Zuma", "\u0120answer",              # 36-39
    "Kate", "\u0120Kate", "\n", "Free",                                          # 40-43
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
def _known_answers_run1() -> List[Tuple[str, bool]]:
    """Run 1's cases, unchanged: every function step 23f added, on cases small
    enough to check by hand."""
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


def known_answers() -> List[Tuple[str, bool]]:
    """Run 1's cases, which must still hold, and amendment A1's."""
    out = _known_answers_run1()
    tok = standin_tokenizer()
    t = tok.ids

    def check(name: str, good) -> None:
        out.append((name, bool(good)))

    special = gm.special_token_ids(tok, extra=(STANDIN_EOS, STANDIN_MASK))
    key = gm.content_keyer(tok, special)
    kate, skate, newline, dot, eot = t("Kate", "\u0120Kate", "\n", ".", "<|eot_id|>")
    check("A1 content key: a word with or without a leading space is the same",
          key(kate) == key(skate) == "kate")
    check("A1 content key: a full stop, a newline, EOS and a special token have none",
          key(dot) == key(newline) == key(STANDIN_EOS) == key(eot) == "")
    check("A1 content key: the cached function agrees with content_key",
          key(kate) == gm.content_key(kate, tok, special) and key(kate) == key(kate))

    # Late regret, 10 rounds, window = the last 3. Position 0 commits 'Kate' and
    # later prefers ' Kate' (3 rounds); position 1 commits ' London' and later
    # prefers ' Paris' (2 rounds); position 2 commits '.' and later prefers EOS
    # (3 rounds). As first written that is 8 of 9 pairs; amended, only the
    # change of content counts: 2 of 9.
    london, paris = t("\u0120London", "\u0120Paris")
    final = [kate, london, dot, STANDIN_EOS]
    reveal = [1, 2, 3, 0]

    def g(r: int, i: int) -> int:
        if i == 0:
            return skate if r >= 7 else kate
        if i == 1:
            return paris if r >= 8 else london
        if i == 2:
            return STANDIN_EOS if r >= 7 else dot
        return final[i]
    tr = make_traj(final, reveal, g, steps=10)
    _pos, dis_raw, pairs = features.late_regret_pairs(tr, rounds=3)
    _pos, dis_key, pairs_key = features.late_regret_pairs(tr, rounds=3, key=key)
    check("A1 late regret: the pairs do not change (3, 3, 3)",
          list(pairs) == list(pairs_key) == [3, 3, 3])
    check("A1 late regret as first written counts the space variant and the EOS",
          list(dis_raw) == [3, 2, 3] and features.late_regret(tr, rounds=3) == 8 / 9)
    check("A1 late regret amended counts only the change of content: 2 / 9",
          list(dis_key) == [0, 2, 0] and features.late_regret(tr, rounds=3, key=key) == 2 / 9)

    # Chimera on content keys.
    th, el, n_, ab, free, the = t("\u0120Th", "elson", "\u0120N", "abo", "Free", "The")
    fin = (th, el, dot)                       # "Thelson."
    cand_a, cand_b = (th, ab, dot), (n_, el, eot)
    words = lfm.word_index(gm.word_starts(fin, tok))

    def keys(state):
        return tuple(key(v) for v in state)
    ch = lfm.chimera(keys(fin), [(keys(cand_a), 0, 2), (keys(cand_b), 3, 5)], words, blank="")
    check("A1 chimera: a splice of two held answers inside one word survives the guard",
          ch["flag"] and ch["witness"] == (0, 1, 0, 1))
    # "Free." from "The." and "Free city": the full stop is A's, "Free" is B's.
    # On keys alone it would still be a splice; the guard on p and q removes it.
    city = t("\u0120city")[0]
    fin2, a2, b2 = (free, dot), (the, dot), (free, city)
    w2 = lfm.word_index(gm.word_starts(fin2, tok))
    raw = lfm.chimera(fin2, [(a2, 0, 2), (b2, 3, 5)], w2)
    cands2 = [(keys(a2), 0, 2), (keys(b2), 3, 5)]
    amended = lfm.chimera(keys(fin2), cands2, w2, blank="")
    check("A1 chimera: a splice resting on a full stop counts as first written, not amended",
          raw["flag"] and not amended["flag"] and not amended["cond2"])
    check("A1 chimera: it is the guard on p and q that removes it (keys alone keep it)",
          lfm.chimera(keys(fin2), cands2, w2)["flag"])
    # "Free." from "The." and "Free<eot>": on keys, B IS the final state (the end
    # token and the full stop both lack content), so condition 4 fails.
    b3 = (free, eot)
    raw3 = lfm.chimera(fin2, [(a2, 0, 2), (b3, 3, 5)], w2)
    amended3 = lfm.chimera(keys(fin2), [(keys(a2), 0, 2), (keys(b3), 3, 5)], w2, blank="")
    check("A1 chimera: a final state held up to a full stop or an end token fails condition 4",
          raw3["flag"] and not amended3["flag"] and not amended3["cond4"])
    rows = [[kate], [skate], [kate]]
    check("A1 chimera: rounds differing only by a leading space hold one state",
          lfm.held_states(np.array(rows)) == []
          and lfm.held_states(np.array([[key(v) for v in r] for r in rows]))
          == [(("kate",), 0, 2)])
    held = lfm.held_states(np.array([[1, 2], [1, 2], [1, 2]]))
    check("held states still return plain Python ints for token ids",
          held == [((1, 2), 0, 2)] and all(type(v) is int for v in held[0][0]))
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


def check_added(ctx: Ctx) -> Tuple[bool, List[str]]:
    """The planned additions are the reviewed run-2 versions, object by object
    (check_code proves WHICH objects were added; this proves WHAT they are)."""
    src_dir = ctx.src_dir or ctx.p("src")
    ok, lines = True, []
    for name, want in ADDED_FINGERPRINTS.items():
        now = freeze.fingerprint_module(src_dir / Path(name).name)["objects"]
        differ = sorted(k for k, fp in want.items() if now.get(k) != fp)
        ok = ok and not differ and bool(want)
        lines.append(f"{name:<30} {len(want) - len(differ):2d} of {len(want):2d} are run 2's"
                     f"{'':>14}{'ok' if not differ else 'NOT RUN 2'}")
        if differ:
            lines.append(f"      another version of: {', '.join(differ)}")
    ok = ok and set(ADDED_FINGERPRINTS) == set(TARGETS)
    return ok, lines


def verify_cell_trajectories(manifest: dict, ctx: Ctx) -> Tuple[List[str], Dict]:
    """Every cell's trajectories against the frozen list, and nothing new among
    them. Returns (problems, {cell: frozen qids})."""
    info = manifest["trajectories"]
    list_path = ctx.p(info["list"])
    if not list_path.is_file():
        return [f"{info['list']}: the frozen trajectory list is missing"], {}
    if freeze.sha256_file(list_path)[0] != info["list_sha256"]:
        return [f"{info['list']}: the frozen trajectory list itself changed"], {}
    entries = freeze.read_trajectory_list(list_path)
    problems: List[str] = []
    qids: Dict[Tuple[str, str], set] = {}
    for cell in CELLS:
        prefix = TRAJ_SUBDIR[cell] + "/"
        frozen = {e["path"]: e["sha256"] for e in entries
                  if e["path"].startswith(prefix) and e["path"].endswith(".npz")
                  and "/" not in e["path"][len(prefix):]}
        present = sorted(ctx.p(TRAJ_SUBDIR[cell]).glob("*.npz"))
        names = {freeze.rel(p, ctx.root): p for p in present}
        problems += [f"{n}: missing" for n in sorted(set(frozen) - set(names))]
        problems += [f"{n}: a new file in a frozen folder"
                     for n in sorted(set(names) - set(frozen))]
        common = sorted(set(frozen) & set(names))
        hashed = freeze.hash_files([names[n] for n in common])
        problems += [f"{n}: changed" for n in common if hashed[names[n]][0] != frozen[n]]
        if not frozen:
            problems.append(f"no trajectory under {TRAJ_SUBDIR[cell]} in the freeze")
        qids[cell] = {Path(n).stem for n in frozen}
    return problems, qids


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
    tproblems, qids = verify_cell_trajectories(manifest, ctx)
    for line in tproblems[:10]:
        say(f"    {line}")
    if len(tproblems) > 10:
        say(f"    ... and {len(tproblems) - 10} more")
    ok = ok and not tproblems
    for cell in CELLS:
        say(f"    {len(qids.get(cell, ())):6,} trajectories  {TRAJ_SUBDIR[cell]}/")
    say(f"    the four cells' trajectories "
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
    say("    the planned additions against the reviewed run-2 versions:")
    added_ok, lines = check_added(ctx)
    for line in lines:
        say("      " + line)
    ok = ok and added_ok
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    summary = dict(inputs_ok=not problems, trajectories_ok=not tproblems,
                   trajectories={f"{a}/{d}": len(qids.get((a, d), ())) for a, d in CELLS},
                   config_ok=not cfg_bad, code_ok=code_ok, added_are_run2=added_ok,
                   code={n: report["modules"].get(n, {}).get("status")
                         for n in (*TARGETS, *IMPORTED)})
    return ok, manifest, dict(summary=summary)


# ===========================================================================
#  This step's own helpers (LOCK 2 checks them on known answers too)
# ===========================================================================
ARM_NAME = {"llada": "LLaDA", "dream": "Dream"}
DS_NAME = {"triviaqa": "TQA", "hotpotqa": "HQA"}
CELL_HEAD = tuple(f"{ARM_NAME[a]} {DS_NAME[d]}" for a, d in CELLS)


def cell_name(cell: Tuple[str, str]) -> str:
    return f"{ARM_NAME[cell[0]]} {DS_NAME[cell[1]]}"


class ContentKeys:
    """Amendment A1's content keys for one tokenizer.

    The ids without content are the answer span's special ids (23e addendum,
    item 4): the tokenizer's declared and <|...|>-shaped tokens plus the
    trajectory's own EOS and mask ids. One cached keyer per (EOS, mask) pair,
    so a trajectory's own end and mask tokens never carry content.
    """

    def __init__(self, tok):
        self.tok = tok
        self._by_pair: Dict[Tuple[int, int], tuple] = {}

    def get(self, eos: int, mask: int) -> Tuple[frozenset, Callable[[int], str]]:
        pair = (int(eos), int(mask))
        if pair not in self._by_pair:
            special = gm.special_token_ids(self.tok, extra=pair)
            self._by_pair[pair] = (special, gm.content_keyer(self.tok, special))
        return self._by_pair[pair]


def key_matrix(block, key) -> np.ndarray:
    """Amendment A1's Chimera states: the content key of every token id of a
    (rounds, positions) block, as an object array of the same shape. Each
    distinct id is keyed once; an empty block keeps its shape."""
    block = np.asarray(block)
    ids, inverse = np.unique(block, return_inverse=True)
    keys = np.empty(len(ids), dtype=object)
    for n, token_id in enumerate(ids.tolist()):
        keys[n] = key(token_id)
    return keys[np.asarray(inverse).reshape(-1)].reshape(block.shape)


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks; tied values share the mean of the ranks they span."""
    _values, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts).astype(float)                # each group's highest rank
    return (upper - (counts - 1) / 2.0)[np.asarray(inverse).reshape(-1)]


def spearman(x, y) -> Tuple[float, int]:
    """Spearman's rho (average ranks for ties) over the pairs where both values
    are defined. Returns (rho, n); rho is NaN with fewer than 3 pairs or when
    one side is constant."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    n = int(x.size)
    if n < 3:
        return float("nan"), n
    rx, ry = _avg_ranks(x), _avg_ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float(np.sum(rx * rx)) * float(np.sum(ry * ry)))
    return (float(np.sum(rx * ry)) / den if den > 0 else float("nan")), n


def hm_variance(n_pos: int, n_neg: int, auc: float = AUC_ASSUMED) -> float:
    """Hanley & McNeil (1982): the variance of one AUROC equal to `auc` with
    n_pos positives and n_neg negatives - step 19a's formula."""
    q1, q2 = auc / (2.0 - auc), 2.0 * auc * auc / (1.0 + auc)
    return (auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc * auc)
            + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)


def mde(n_a: int, n_b: int, n_neg: int) -> float:
    """The minimum detectable difference between AUROC(a vs the negatives) and
    AUROC(b vs the negatives), 23e section 7: two-sided alpha 0.05, power 0.80,
    the two variances added (their shared negatives ignored, which makes the
    gate conservative). Infinite when either side, or the negatives, is empty."""
    if min(n_a, n_b, n_neg) < 1:
        return float("inf")
    return Z_SUM * math.sqrt(hm_variance(n_a, n_neg) + hm_variance(n_b, n_neg))


def passing_range(total: int, n_neg: int) -> Optional[Tuple[int, int]]:
    """Frozen vs dropped splits `total` answers in two. The frozen counts at
    which the contrast passes the gate, as (lowest, highest); None if none."""
    good = [f for f in range(1, total) if mde(f, total - f, n_neg) <= GATE_MDE]
    return (good[0], good[-1]) if good else None


def min_frozen(n_other: int, n_neg: int, limit: int = 1_000_000) -> Optional[int]:
    """The smallest frozen count at which frozen vs `n_other` answers passes the
    gate (the MDE falls as the count grows); None if no count up to `limit` does."""
    if n_other < 1 or n_neg < 1:
        return None
    for f in range(1, limit + 1):
        if mde(f, n_other, n_neg) <= GATE_MDE:
            return f
    return None


def allocate(sizes: Sequence[int]) -> List[int]:
    """23e section 9: S1-S4 take up to their allocation (a smaller stratum is
    taken whole); S5 takes 50 plus every slot S1-S4 leave unused, up to its
    own size."""
    taken = [min(int(size), alloc) for size, (_s, _d, alloc) in zip(sizes[:4], STRATA[:4])]
    unused = sum(alloc for _s, _d, alloc in STRATA[:4]) - sum(taken)
    taken.append(min(int(sizes[4]), STRATA[4][2] + unused))
    return taken


def stratum_of(it: dict) -> str:
    """A wrong answer's 23g stratum, assigned in the order of section 9."""
    if it["frozen"] == "frozen":
        return "S1"
    if it["chimera"]:
        return "S2"
    if it["frozen"] == "dropped":
        return "S3"
    if it["weak_frozen"]:
        return "S4"
    return "S5"


def script_known_answers() -> List[Tuple[str, bool]]:
    """This step's own helpers, on cases checked by hand. The gate cases are
    23e section 7's own table: the formula must reproduce it before it is used."""
    out: List[Tuple[str, bool]] = []

    def check(name: str, good) -> None:
        out.append((name, bool(good)))

    rho, n = spearman([1, 2, 3, 4, 5], [5, 6, 7, 8, 7])
    check("Spearman: tied values share their mean rank (8 / sqrt(95))",
          n == 5 and abs(rho - 8 / math.sqrt(95)) < 1e-12)
    rho, n = spearman([1, 2, float("nan"), 3, 4], [4, 3, 9, 2, 1])
    check("Spearman: a pair with a NaN is left out; a reversed order is -1",
          n == 4 and abs(rho + 1.0) < 1e-12)
    check("Spearman: undefined for a constant side and for fewer than 3 pairs",
          math.isnan(spearman([1, 1, 1, 1], [1, 2, 3, 4])[0])
          and math.isnan(spearman([1, 2], [2, 1])[0]))
    check("gate: LLaDA's best frozen / dropped split, 154 / 154, has MDE 0.097 (section 7)",
          round(mde(154, 154, 2898), 3) == 0.097)
    check("gate: LLaDA frozen vs dropped passes for frozen in [63, 245] of 308 (section 7)",
          passing_range(308, 2898) == (63, 245))
    check("gate: LLaDA frozen vs locked_in (1,484) passes from frozen = 52 (section 7)",
          min_frozen(1484, 2898) == 52)
    check("gate: Dream's best split, 121 / 121, has MDE 0.109 (section 7)",
          round(mde(121, 121, 2950), 3) == 0.109)
    check("gate: Dream frozen vs dropped passes for frozen in [71, 171] of 242 (section 7)",
          passing_range(242, 2950) == (71, 171))
    check("gate: Dream frozen vs locked_in (3,164) passes from frozen = 51 (section 7)",
          min_frozen(3164, 2950) == 51)
    check("gate: an empty side has no MDE and never passes",
          mde(0, 10, 100) == float("inf") and passing_range(1, 100) is None)
    check("23g allocation: S1-S4 up to 25 / 15 / 15 / 15; S5 gets 50 and the unused slots",
          allocate([3, 40, 10, 15, 500]) == [3, 15, 10, 15, 77]
          and sum(allocate([30, 30, 30, 30, 500])) == SAMPLE_PER_ARM)
    check("23g allocation: a small S5 is taken whole",
          allocate([0, 0, 0, 0, 20]) == [0, 0, 0, 0, 20])
    check("23g strata: assigned in the order S1, S2, S3, S4, then S5",
          [stratum_of(dict(frozen=f, chimera=c, weak_frozen=w)) for f, c, w in
           (("frozen", True, True), ("dropped", True, True), ("dropped", False, True),
            ("", False, True), ("", False, False), ("frozen_untestable", False, False))]
          == ["S1", "S2", "S3", "S4", "S5", "S5"])
    tok = standin_tokenizer()
    _special, key = ContentKeys(tok).get(STANDIN_EOS, STANDIN_MASK)
    kate, skate, dot = tok.ids("Kate", "\u0120Kate", ".")
    km = key_matrix(np.array([[kate, skate], [dot, STANDIN_EOS]], dtype=np.int32), key)
    check("A1 states: the key matrix keys every token and keeps the shape",
          km.dtype == object and km.tolist() == [["kate", "kate"], ["", ""]]
          and key_matrix(np.zeros((0, 3), dtype=np.int32), key).shape == (0, 3))
    return out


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


def measure(traj, wrong: bool, record: Optional[Tuple[str, List[str]]], tok,
            keys: ContentKeys) -> dict:
    """Everything this step needs from one trajectory.

    For every answer: the certified checks' inputs (decoder, rebuild, the
    step-19c features, the label measures) and late regret twice - amended
    (A1, content keys; the primary measure) and as first written (token ids).
    For a wrong answer also: gate 2 under M3 and M0 recomputed (LOCK 3), the
    answer span, the gold held per late round over the span and over the whole
    canvas, the question guard, and Chimera three ways: A1 (content keys, the
    revised window; primary), token ids (run 1's definition) and token ids over
    rounds 0-55 (the window as first written).
    """
    pred, final = traj.pred_ids, traj.final_ids
    steps = int(pred.shape[0])
    eos, mask = int(traj.eos_id), int(traj.mask_id)
    special, key = keys.get(eos, mask)
    out = dict(decoder=(int(traj.gen_length), int(traj.steps), int(traj.block_length)),
               rebuilt=bool(np.array_equal(traj.reconstruct_final(), final)),
               features=features.compute(traj), labels=features.label_measures(traj))
    pos, dis_ids, pairs = features.late_regret_pairs(traj)
    _pos, dis_key, pairs_key = features.late_regret_pairs(traj, key=key)
    out.update(late=features.late_regret(traj, key=key), late_dis=int(dis_key.sum()),
               late_ids=features.late_regret(traj), late_dis_ids=int(dis_ids.sum()),
               late_pairs=int(pairs.sum()),
               pairs_same=bool(np.array_equal(pairs, pairs_key) and np.array_equal(pos, _pos)))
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
    span_end = gm.answer_span_end(final, special)
    start = steps - LATE                                             # round 56 of 64
    span_late = gm.span_shadow_texts(pred[start:], span_end, eos, mask, tok)
    canvas_late = texts[start:]
    held = {k: gm.held_at_end(span_late, tg3, k) for k in K_ALL}    # k = 3; 1 and 8
    final_span = tuple(int(v) for v in final[:span_end])
    words = lfm.word_index(gm.word_starts(final_span, tok))
    window = lfm.chimera_rounds(rev, span_end, start)
    if span_end:
        ch_ids = lfm.chimera(final_span, lfm.held_states(pred[:window, :span_end]), words)
        ch_r055 = lfm.chimera(final_span, lfm.held_states(pred[:start, :span_end]), words)
        cands_key = lfm.held_states(key_matrix(pred[:window, :span_end], key))
        ch_key = lfm.chimera(tuple(key(v) for v in final_span), cands_key, words, blank="")
    else:                                         # no answer span: nothing to splice
        ch_ids = ch_r055 = lfm.chimera((), [], [])
        cands_key, ch_key = [], lfm.chimera((), [], [], blank="")
    regretting = []                               # A1's disagreeing positions, for examples
    for k, i in enumerate(pos):
        if dis_key[k]:
            r = int(rev[i])
            committed = key(int(pred[r, i]))
            late_ids = [int(v) for v in pred[max(start, r + 1):, i]
                        if key(int(v)) and key(int(v)) != committed]
            regretting.append((int(i), int(dis_key[k]), int(pairs[k]), int(pred[r, i]),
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
        chimera=ch_key, chimera_ids=ch_ids, chimera_r055=ch_r055, window=window,
        final_span=final_span, words=[int(w) for w in words], eos=eos, mask=mask,
        regretting=regretting,
        # A1 candidates as the raw tokens of their first round - shown in examples only
        cands_show=([(tuple(int(v) for v in pred[r0, :span_end]), r0, r1)
                     for _state, r0, r1 in cands_key] if ch_key["flag"] else []))
    return out


# ===========================================================================
#  LOCK 3 - the certified checks, re-run on all four cells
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

CHECKS = (
    ("read", "trajectory read"),
    ("record", "record for each wrong answer"),
    ("decoder", "decoder (64/64/32; 64/64/64)"),
    ("rebuilt", "final answer rebuilt"),
    ("features", "features = step 19c, exactly"),
    ("labels", "label measures = stored"),
    ("gate_m3", "gate 2 M3 = stored (4 cols)"),
    ("gate_m0", "gate 2 M0 = stored (2 cols)"),
    ("pairs", "A1: late-regret pairs same"),
)


def check_answer(r: dict, frow: Optional[dict], res: dict, arm: str,
                 tally: Dict[str, List[int]], worst: List[float]) -> None:
    """One answer against the certified tables: the same checks as run 1's
    LOCK 3, tallied per cell. `worst` keeps the largest feature difference."""
    def add(name: str, bad: bool) -> None:
        tally[name][0] += int(bool(bad))
        tally[name][1] += 1

    add("decoder", res["decoder"] != DECODER[arm])
    add("rebuilt", not res["rebuilt"])
    add("pairs", not res["pairs_same"])
    bad = frow is None or not res["features"]
    if not bad:
        for name in features.FEATURE_NAMES:
            a, b = res["features"][name], _float(frow[name])
            if not _same(a, b):
                bad = True
                if a == a and b == b:
                    worst[0] = max(worst[0], abs(a - b))
                break
    add("features", bad)
    if _bool(r["correct"]) is not False:
        return
    lab = res["labels"]
    stored = (_float(r["stable_top3"]), _float(r["cands_top3"]), _bool(r["truncated"]))
    add("labels", not lab or not (_same(lab["stable_top3"], stored[0])
                                  and _same(lab["cands_top3"], stored[1])
                                  and lab["truncated"] == stored[2]))
    gr, testable, final_match = res["gate"]["M3"]
    try:
        stored_round = int(r["gold_round"])
    except ValueError:
        stored_round = None
    add("gate_m3", not (gr == stored_round and testable == _bool(r["gold_testable"])
                        and final_match == _bool(r["lenient_correct"])
                        and (gr >= 0 and not final_match) == _bool(r["gold_ever"])))
    gr0, testable0, _fm0 = res["gate"]["M0"]
    add("gate_m0", not ((gr0 >= 0) == _bool(r["gold_ever_v1"])
                        and testable0 == _bool(r["gold_testable_v1"])))


def compact(res: dict) -> dict:
    """What later sections read; the certified checks' inputs are dropped once
    checked, so the four cells fit in memory together."""
    res["n_content"] = res["features"].get("n_content", float("nan")) if res["features"] \
        else float("nan")
    for name in ("features", "labels", "gate"):
        res.pop(name, None)
    return res


def read_cell(ctx: Ctx, cell: Tuple[str, str], rows: List[dict], feat_rows: Dict[str, dict],
              records: dict, tok, keys: ContentKeys,
              t0: float) -> Tuple[Dict[str, dict], Dict[str, List[int]], float, Counter]:
    """Read one cell's trajectories (WORKERS at a time), measure and check each.
    Returns (results by qid, the LOCK 3 tally, the largest feature difference,
    the decoders the trajectories carry)."""
    arm = cell[0]
    paths = [ctx.p(TRAJ_SUBDIR[cell]) / f"{r['qid']}.npz" for r in rows]
    results: Dict[str, dict] = {}
    tally = {name: [0, 0] for name, _label in CHECKS}
    worst = [0.0]
    decoders: Counter = Counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, (r, (st, traj)) in enumerate(zip(rows, pool.map(load_traj, paths)), 1):
            tally["read"][0] += int(st != "ok")
            tally["read"][1] += 1
            wrong = _bool(r["correct"]) is False
            record = records.get(r["qid"])
            if wrong:
                tally["record"][0] += int(record is None)
                tally["record"][1] += 1
            if st == "ok" and not (wrong and record is None):
                res = measure(traj, wrong, record, tok, keys)
                decoders[res["decoder"]] += 1
                check_answer(r, feat_rows.get(r["qid"]), res, arm, tally, worst)
                results[r["qid"]] = compact(res)
            if i % PROGRESS_EVERY == 0 or i == len(rows):
                say(f"    {cell_name(cell):<10} {i:6,} / {len(rows):,}   "
                    f"[{timedelta(seconds=int(time.time() - t0))}]")
    return results, tally, worst[0], decoders


def lock3(ctx: Ctx, rows_all: List[dict], cell_rows: Dict[Tuple[str, str], List[dict]],
          tallies: Dict[Tuple[str, str], Dict[str, List[int]]],
          worst: Dict[Tuple[str, str], float],
          decoders: Dict[Tuple[str, str], Counter]) -> Tuple[bool, dict]:
    """Every certified number this step's inputs feed, recomputed on each cell."""
    rule("-")
    say("  LOCK 3 - the certified checks, re-run on all four cells")
    rule("-")
    ok = True
    counts = {}
    for cell in CELLS:
        rows = cell_rows[cell]
        got = (len(rows), sum(1 for r in rows if _bool(r["correct"]) is False))
        want = tuple(ctx.expected[cell])
        good = got == want
        ok = ok and good
        counts[cell_name(cell)] = dict(rows=got[0], wrong=got[1], expected=list(want), ok=good)
        say(f"    {cell_name(cell):<10} {got[0]:6,} answers, {got[1]:6,} wrong   (step 18f: "
            f"{want[0]:,} / {want[1]:,})   {'ok' if good else 'MISMATCH'}")
    say("")
    say(f"    {'check (failures / checked)':<30}" + "".join(f"{h:>11}" for h in CELL_HEAD))
    checks = {}
    for name, label in CHECKS:
        cells = []
        for cell in CELLS:
            fails, of = tallies[cell][name]
            ok = ok and fails == 0 and of > 0
            cells.append(f"{fails}/{of:,}")
            checks.setdefault(name, {})[cell_name(cell)] = dict(fail=fails, of=of)
        say(f"    {label:<30}" + "".join(f"{c:>11}" for c in cells))
    found = {cell_name(c): {"/".join(str(v) for v in d): n for d, n in decoders[c].items()}
             for c in CELLS}
    say("    decoders the trajectories carry (gen_length/steps/block_length):")
    for name, v in found.items():
        say(f"      {name:<10} " + ", ".join(f"{d} x{n:,}" for d, n in sorted(v.items())))
    say("")
    bad = classify_all(rows_all)
    n_all = bad.pop("wrong answers", 0)
    for label, key in (("M3", "mode"), ("M0", "mode_v1")):
        fails = bad.get(f"mismatch ({label})", 0) + bad.get(f"unparseable ({label})", 0)
        ok = ok and fails == 0 and n_all > 0
        checks[f"classify_{label}"] = dict(fail=fails, of=n_all)
        say(f"    classify() reproduces every stored {key}, {label} (both arms, every dataset):"
            f" {fails} / {n_all:,} fail")
    largest = max(worst.values()) if worst else 0.0
    if largest:
        say(f"    largest feature difference {largest:.3e} (exact equality is required;")
        say("    a tiny difference everywhere would point to a changed numpy, not to code)")
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, dict(counts=counts, checks=checks, largest_feature_difference=largest,
                    decoders=found)


def span_check(cell_rows: Dict[Tuple[str, str], List[dict]],
               results: Dict[Tuple[str, str], Dict[str, dict]]) -> dict:
    """CHECK (information): the answer span, decoded, is the committed answer as
    scored - on every wrong answer of every cell. Run 1 found 2,315 / 2,315 on
    LLaDA TriviaQA; Dream's tokenizer is checked here for the first time."""
    rule("-")
    say("  CHECK - the answer span reproduces the scored answer (information)")
    rule("-")
    out = {}
    for cell in CELLS:
        res = results[cell]
        wrong = [r["qid"] for r in cell_rows[cell] if _bool(r["correct"]) is False]
        bad = [q for q in wrong if res[q]["span_text"] != res[q]["answer"]]
        say(f"    {cell_name(cell):<10} {len(wrong) - len(bad):6,} / {len(wrong):,} wrong answers "
            f"decode to the committed answer")
        for q in bad[:3]:
            say(f"      {q}: span {res[q]['span_text'][:50]!r}")
            say(f"      {' ' * len(q)}  answer {res[q]['answer'][:50]!r}")
        out[cell_name(cell)] = dict(equal=len(wrong) - len(bad), of=len(wrong), differing=bad[:50])
    if any(v["equal"] != v["of"] for v in out.values()):
        say("    A difference is read before 23g, never silently.")
    say("")
    return out


# ===========================================================================
#  The flags, per answer
# ===========================================================================
def cut_info(values: Sequence[float]) -> dict:
    """The weak form's cut (lfm.weak_frozen_cut) and the distribution it sits in."""
    x = np.asarray(list(values), dtype=float)
    d = x[~np.isnan(x)]
    nan = float("nan")
    cut = lfm.weak_frozen_cut(x)
    return dict(n=int(x.size), defined=int(d.size), undefined=int(x.size - d.size),
                zero_share=float(np.mean(d == 0)) if d.size else nan,
                mean=float(d.mean()) if d.size else nan,
                quantiles={str(q): (float(np.percentile(d, q)) if d.size else nan)
                           for q in (50, 75, 90, 95, 99)},
                max=float(d.max()) if d.size else nan, cut=cut, cut_is_zero=bool(cut == 0.0))


def flag_items(cell_rows: Dict[Tuple[str, str], List[dict]],
               results: Dict[Tuple[str, str], Dict[str, dict]]) -> Tuple[List[dict], dict]:
    """One dict per answer with every flag, and each arm's two cuts.

    F-w's cut, per arm (23e section 4.2): the 95th percentile of late regret
    over the arm's CORRECT answers on both primary datasets - amended late
    regret for the primary flag, token-id late regret for the row as first
    written. No wrong answer is read to set either cut.
    """
    cuts = {}
    for arm in ARMS:
        correct = [results[(arm, ds)][r["qid"]] for ds in DATASETS
                   for r in cell_rows[(arm, ds)] if _bool(r["correct"]) is True]
        cuts[arm] = dict(keys=cut_info([res["late"] for res in correct]),
                         ids=cut_info([res["late_ids"] for res in correct]))
    items = []
    for cell in CELLS:
        arm, ds = cell
        cut_key, cut_ids = cuts[arm]["keys"]["cut"], cuts[arm]["ids"]["cut"]
        for r in cell_rows[cell]:
            res = results[cell][r["qid"]]
            wrong = _bool(r["correct"]) is False
            mode = r["mode"] if wrong else "correct"
            it = dict(arm=arm, dataset=ds, qid=r["qid"], correct=not wrong, mode=mode,
                      exploration=cell == EXPLORATION,
                      lenient_correct=_bool(r["lenient_correct"]) if wrong else None,
                      int_untested=_bool(r["int_untested"]) if wrong else None,
                      gold_round=int(r["gold_round"]) if wrong else None,
                      n_content=res["n_content"],
                      late_regret=res["late"], late_disagree=res["late_dis"],
                      late_pairs=res["late_pairs"], late_regret_ids=res["late_ids"],
                      late_disagree_ids=res["late_dis_ids"])
            if wrong:
                held, guard = res["held"], res["guard"]
                claim = mode in lfm.FLAG_MODES
                ch, chi, chw = res["chimera"], res["chimera_ids"], res["chimera_r055"]
                it.update(
                    stable_top3=_float(r["stable_top3"]), cands_top3=_float(r["cands_top3"]),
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
                    weak_frozen=lfm.weak_frozen(mode, res["late"], cut_key),
                    weak_frozen_ids=lfm.weak_frozen(mode, res["late_ids"], cut_ids),
                    chimera=claim and ch["flag"], chimera_near=claim and ch["near"],
                    chimera_cond2=claim and ch["cond2"], chimera_cond3=claim and ch["cond3"],
                    chimera_cond4=claim and ch["cond4"], chimera_candidates=ch["n_candidates"],
                    chimera_window=res["window"],
                    chimera_ids=claim and chi["flag"], chimera_near_ids=claim and chi["near"],
                    chimera_cond2_ids=claim and chi["cond2"],
                    chimera_cond3_ids=claim and chi["cond3"],
                    chimera_cond4_ids=claim and chi["cond4"],
                    chimera_candidates_ids=chi["n_candidates"],
                    chimera_ids_r0_55=claim and chw["flag"],
                    chimera_near_ids_r0_55=claim and chw["near"])
                it["stratum"] = stratum_of(it)
            items.append(it)
    return items, cuts


CSV_FIELDS = ("arm", "dataset", "qid", "correct", "mode", "exploration", "lenient_correct",
              "int_untested", "gold_round", "n_content",
              "late_regret", "late_disagree", "late_pairs", "late_regret_ids",
              "late_disagree_ids", "span_end", "gold_in_question", "held_r56_r63",
              "held_canvas_r56_r63", "frozen", "frozen_k1", "frozen_k8", "frozen_canvas",
              "frozen_noguard", "frozen_near", "weak_frozen", "weak_frozen_ids",
              "chimera", "chimera_near", "chimera_cond2", "chimera_cond3", "chimera_cond4",
              "chimera_candidates", "chimera_window",
              "chimera_ids", "chimera_near_ids", "chimera_cond2_ids", "chimera_cond3_ids",
              "chimera_cond4_ids", "chimera_candidates_ids",
              "chimera_ids_r0_55", "chimera_near_ids_r0_55", "stratum")


# ===========================================================================
#  LOCK 4 - run 2 reproduces run 1
# ===========================================================================
# Run 1's columns (step23f_explore.csv, in its order) and where run 2 keeps
# each value. None: the weak form with run 1's PROVISIONAL cut (LLaDA
# TriviaQA's correct answers only), recomputed here from the token-id late
# regret - run 2's own cut is per arm, both datasets (23e section 4.2).
RUN1_FROM = dict(
    qid="qid", correct="correct", mode="mode", lenient_correct="lenient_correct",
    int_untested="int_untested", gold_round="gold_round", n_content="n_content",
    late_regret="late_regret_ids", late_pairs="late_pairs", late_disagree="late_disagree_ids",
    span_end="span_end", gold_in_question="gold_in_question", held_r56_r63="held_r56_r63",
    held_canvas_r56_r63="held_canvas_r56_r63", frozen="frozen", frozen_k1="frozen_k1",
    frozen_k8="frozen_k8", frozen_canvas="frozen_canvas", frozen_noguard="frozen_noguard",
    frozen_near="frozen_near", weak_frozen=None, weak_near=None,
    chimera="chimera_ids", chimera_near="chimera_near_ids", chimera_cond2="chimera_cond2_ids",
    chimera_cond3="chimera_cond3_ids", chimera_cond4="chimera_cond4_ids",
    chimera_candidates="chimera_candidates_ids", chimera_window="chimera_window",
    chimera_as_written="chimera_ids_r0_55", chimera_near_as_written="chimera_near_ids_r0_55")
RUN1_FIELDS = tuple(RUN1_FROM)
RUN1_NEAR_QUANTILE = 90.0                        # run 1's F-w near-miss line


def run1_values(items: List[dict]) -> Tuple[Dict[str, Dict[str, str]], float, float]:
    """Run 1's columns as run 2 computes them, on the exploration slice, as the
    strings csv wrote. Returns ({qid: {column: text}}, run 1's cut, its p90)."""
    mine = [it for it in items if (it["arm"], it["dataset"]) == EXPLORATION]
    correct = [it["late_regret_ids"] for it in mine if it["correct"]]
    cut = lfm.weak_frozen_cut(correct)
    near_low = lfm.weak_frozen_cut(correct, RUN1_NEAR_QUANTILE)
    out = {}
    for it in mine:
        row = {}
        for col, src in RUN1_FROM.items():
            if src is not None:
                value = it.get(src)
            elif it["correct"]:
                value = None
            elif col == "weak_frozen":
                value = lfm.weak_frozen(it["mode"], it["late_regret_ids"], cut)
            else:
                value = (lfm.weak_frozen(it["mode"], it["late_regret_ids"], near_low)
                         and not lfm.weak_frozen(it["mode"], it["late_regret_ids"], cut))
            row[col] = _cell(value)
        out[it["qid"]] = row
    return out, cut, near_low


def lock4(ctx: Ctx, items: List[dict]) -> Tuple[bool, dict]:
    rule("-")
    say("  LOCK 4 - run 2 reproduces run 1 (LLaDA TriviaQA, every definition as first")
    say("           written, value for value)")
    rule("-")
    path = ctx.p(IN_RUN1)
    if not path.is_file():
        say(f"    {IN_RUN1} is missing. Run 1 wrote it to the same Volume; run 2")
        say("    compares every value of it before showing a count.")
        say("    FAIL")
        say("")
        return False, dict(found=False)
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = tuple(reader.fieldnames or ())
        run1 = list(reader)
    mine, cut, near_low = run1_values(items)
    header_ok = header == RUN1_FIELDS
    qids1 = [r.get("qid", "") for r in run1]
    set_ok = len(qids1) == len(set(qids1)) == len(mine) and set(qids1) == set(mine)
    differ: Counter = Counter()
    first: Dict[str, Tuple[str, str, str]] = {}
    for r in run1:
        got = mine.get(r.get("qid", ""))
        if got is None:
            continue
        for col in RUN1_FIELDS:
            if got[col] != r.get(col):
                differ[col] += 1
                first.setdefault(col, (r.get("qid", ""), str(r.get(col)), got[col]))
    compared = sum(1 for r in run1 if r.get("qid", "") in mine)
    say(f"    run 1's table: {len(run1):,} rows, {len(header)} columns; "
        f"header {'as run 1 wrote it' if header_ok else 'DIFFERS'}")
    say(f"    the same {len(mine):,} answers: {'yes' if set_ok else 'NO'}")
    say(f"    run 1's provisional F-w cut, recomputed: {cut:.6f} (its p90 {near_low:.6f})")
    say(f"    values compared: {compared:,} rows x {len(RUN1_FIELDS)} columns; differing: "
        f"{sum(differ.values())}")
    for col in RUN1_FIELDS:
        if differ[col]:
            qid, was, now = first[col]
            say(f"      {col}: {differ[col]} rows, e.g. {qid}: run 1 {was!r}, run 2 {now!r}")
    ok = header_ok and set_ok and not differ and compared > 0
    say(f"    {'PASS' if ok else 'FAIL'}")
    say("")
    return ok, dict(found=True, rows=len(run1), compared=compared, header_ok=header_ok,
                    same_answers=set_ok, differing=dict(differ), provisional_cut=cut,
                    provisional_p90=near_low)


# ===========================================================================
#  The report (23e section 6: counts first, no detector score)
# ===========================================================================
def _n(x: int) -> str:
    return f"{x:,}"


def _pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.2f}" if b else "-"


def _f(x: float, nd: int = 4) -> str:
    return "nan" if x != x else ("inf" if x == float("inf") else f"{x:.{nd}f}")


def cell_table(rows: Sequence[Tuple[str, Sequence[str]]], label: int = 38, width: int = 10,
               head: Sequence[str] = CELL_HEAD) -> None:
    """A labelled table with one right-aligned column per cell (78 wide)."""
    say("    " + " " * label + "".join(f"{h:>{width}}" for h in head))
    for name, values in rows:
        say("    " + f"{name:<{label}}" + "".join(f"{v:>{width}}" for v in values))


def _by_cell(items: List[dict]) -> Dict[Tuple[str, str], List[dict]]:
    out: Dict[Tuple[str, str], List[dict]] = {cell: [] for cell in CELLS}
    for it in items:
        out[(it["arm"], it["dataset"])].append(it)
    return out


def _mark(cell: Tuple[str, str], text: str) -> str:
    """LLaDA TriviaQA's F-w and Chimera values carry a '*': exploration data."""
    return text + "*" if cell == EXPLORATION else text


def report_overview(items: List[dict]) -> dict:
    cells = _by_cell(items)
    per = {}
    for cell in CELLS:
        sel = cells[cell]
        wrong = [it for it in sel if not it["correct"]]
        fs = Counter(it["frozen"] for it in wrong)
        per[cell] = dict(answers=len(sel), correct=len(sel) - len(wrong), wrong=len(wrong),
                         interleaving=sum(it["mode"] == "interleaving" for it in wrong),
                         frozen=fs["frozen"], frozen_untestable=fs["frozen_untestable"],
                         dropped=fs["dropped"],
                         claim=sum(it["mode"] in lfm.FLAG_MODES for it in wrong),
                         weak=sum(it["weak_frozen"] for it in wrong),
                         chimera=sum(it["chimera"] for it in wrong))
    rule("-")
    say("  RESULTS - run 2: all four cells, amendment A1 in force")
    rule("-")
    say("")
    say("  1. The flags per cell (wrong answers)")
    say("")
    p = per
    cell_table([
        ("answers", [_n(p[c]["answers"]) for c in CELLS]),
        ("wrong", [_n(p[c]["wrong"]) for c in CELLS]),
        ("interleaving", [_n(p[c]["interleaving"]) for c in CELLS]),
        ("  F-s, frozen", [_n(p[c]["frozen"]) for c in CELLS]),
        ("  frozen-untestable (the guard; S9)", [_n(p[c]["frozen_untestable"]) for c in CELLS]),
        ("  dropped", [_n(p[c]["dropped"]) for c in CELLS]),
        ("L / I / C answers (the flags' claim)", [_n(p[c]["claim"]) for c in CELLS]),
        ("  F-w, A1", [_mark(c, _n(p[c]["weak"])) for c in CELLS]),
        ("  Chimera, A1", [_mark(c, _n(p[c]["chimera"])) for c in CELLS]),
        ("share (%): F-s of interleaving",
         [_pct(p[c]["frozen"], p[c]["interleaving"]) for c in CELLS]),
        ("           F-s of wrong", [_pct(p[c]["frozen"], p[c]["wrong"]) for c in CELLS]),
        ("           F-w of L / I / C", [_mark(c, _pct(p[c]["weak"], p[c]["claim"]))
                                         for c in CELLS]),
        ("           Chimera of L / I / C", [_mark(c, _pct(p[c]["chimera"], p[c]["claim"]))
                                             for c in CELLS]),
    ])
    say("")
    say("    * LLaDA TriviaQA is exploration data for F-w and Chimera (amendment A1;")
    say("      23e section 5.4): shown, never confirmatory. F-s was not amended, so all")
    say("      four cells count for it.")
    say("")
    return {cell_name(c): v for c, v in per.items()}


def report_modes(items: List[dict]) -> dict:
    cells = _by_cell(items)
    say("  2. The flags beside the five modes, per cell (wrong answers; A1 flags)")
    out = {}
    for cell in CELLS:
        wrong = [it for it in cells[cell] if not it["correct"]]
        say("")
        say(f"    {cell_name(cell):<14} {'answers':>8}   {'frozen':>7} {'untest.':>8} "
            f"{'dropped':>8}   {'F-w':>6} {'chimera':>8}")
        table = {}
        for mode in MODES:
            sel = [it for it in wrong if it["mode"] == mode]
            fs = Counter(it["frozen"] for it in sel)
            fw = sum(it["weak_frozen"] for it in sel)
            ch = sum(it["chimera"] for it in sel)
            table[mode] = dict(answers=len(sel), frozen=fs["frozen"],
                               frozen_untestable=fs["frozen_untestable"], dropped=fs["dropped"],
                               weak=fw, chimera=ch)
            mid = (f"{fs['frozen']:7d} {fs['frozen_untestable']:8d} {fs['dropped']:8d}"
                   if mode == "interleaving" else f"{'-':>7} {'-':>8} {'-':>8}")
            tail = (f"{_mark(cell, str(fw)):>6} {_mark(cell, str(ch)):>8}"
                    if mode in lfm.FLAG_MODES else f"{'-':>6} {'-':>8}")
            say(f"    {mode:<14} {len(sel):8,}   {mid}   {tail}")
        tot = Counter(it["frozen"] for it in wrong)
        fw_all = sum(it["weak_frozen"] for it in wrong)
        ch_all = sum(it["chimera"] for it in wrong)
        say(f"    {'all wrong':<14} {len(wrong):8,}   {tot['frozen']:7d} "
            f"{tot['frozen_untestable']:8d} {tot['dropped']:8d}   "
            f"{_mark(cell, str(fw_all)):>6} {_mark(cell, str(ch_all)):>8}")
        out[cell_name(cell)] = table
    say("")
    say("    Echo and degenerate answers carry no claim to test ('-'); F-s splits")
    say("    interleaving into frozen + untestable + dropped.")
    say("")
    return out


def report_strong(items: List[dict]) -> dict:
    cells = _by_cell(items)
    inter = {c: [it for it in cells[c] if not it["correct"] and it["mode"] == "interleaving"]
             for c in CELLS}

    def count(key: str, value: str = "frozen") -> List[int]:
        return [sum(it[key] == value for it in inter[c]) for c in CELLS]

    rows = (("frozen: primary (span, k = 3, guard)", "frozen"),
            ("frozen: k = 1 (round 63 only)", "frozen_k1"),
            ("frozen: k = 8 (rounds 56-63)", "frozen_k8"),
            ("frozen: whole canvas (gate 2's view)", "frozen_canvas"),
            ("frozen: no question guard", "frozen_noguard"))
    say("  3. F-s, the strong form, with its sensitivity rows (23e section 4.1)")
    say("")
    untestable = count("frozen", "frozen_untestable")
    out = dict(interleaving=[len(inter[c]) for c in CELLS], frozen_untestable=untestable,
               dropped=count("frozen", "dropped"),
               near_misses=[sum(it["frozen_near"] for it in inter[c]) for c in CELLS])
    table = [("interleaving", [_n(v) for v in out["interleaving"]]),
             ("frozen-untestable (the guard; S9)", [_n(v) for v in untestable])]
    for label, key in rows:
        out[key] = count(key)
        table.append((label, [_n(v) for v in out[key]]))
    table.append(("dropped (primary)", [_n(v) for v in out["dropped"]]))
    table.append(("near-misses (1 or 2 of rounds 61-63)", [_n(v) for v in out["near_misses"]]))
    cell_table(table)
    say("")
    say("    Without the guard nothing is untestable: those answers count as frozen or")
    say("    dropped. S9 (23h) recomputes every contrast involving interleaving without")
    say("    the frozen-untestable answers counted above.")
    say("")
    return {k: (dict(zip(CELL_HEAD, v)) if isinstance(v, list) else v) for k, v in out.items()}


def report_weak(items: List[dict], cuts: dict) -> dict:
    say("  4. F-w, the weak form: late regret in rounds 56-63 (23e section 4.2, A1)")
    say("")
    say("    The cut per arm is the 95th percentile of late regret over the arm's")
    say("    CORRECT answers, TriviaQA and HotpotQA together. No wrong answer is read.")
    say("    A1 compares content keys (primary); 'ids' compares token ids, as first written.")
    say("")
    say(f"    {'arm, comparison':<16}{'correct':>8}{'defined':>9}{'zero %':>8}{'p50':>8}"
        f"{'p90':>8}{'cut=p95':>9}{'p99':>8}")
    for arm in ARMS:
        for variant, label in (("keys", "A1"), ("ids", "ids")):
            c = cuts[arm][variant]
            q = c["quantiles"]
            say(f"    {ARM_NAME[arm] + ', ' + label:<16}{c['n']:8,}{c['defined']:9,}"
                f"{_f(100 * c['zero_share'], 1):>8}{_f(q['50']):>8}{_f(q['90']):>8}"
                f"{_f(c['cut']):>9}{_f(q['99']):>8}")
    for arm in ARMS:
        for variant, label in (("keys", "A1"), ("ids", "token ids")):
            if cuts[arm][variant]["cut_is_zero"]:
                say(f"    NOTE: {ARM_NAME[arm]}'s {label} cut is 0, so F-w there means ANY late "
                    f"regret (23e section 4.2).")
    say("")
    dist = {}
    for arm in ARMS:
        sel = [it for it in items if it["arm"] == arm]
        cut = cuts[arm]["keys"]["cut"]
        say(f"    late regret by mode, {ARM_NAME[arm]}, A1 (both datasets; '> cut' among defined)")
        say(f"    {'':<16}{'answers':>8}{'defined':>9}{'zero %':>8}{'mean':>8}{'p50':>8}"
            f"{'p90':>8}{'> cut %':>9}")
        dist[arm] = {}
        for group in ("correct", *MODES):
            x = np.array([it["late_regret"] for it in sel if it["mode"] == group], dtype=float)
            d = x[~np.isnan(x)]
            above = float(np.mean(d > cut)) if d.size and cut == cut else float("nan")
            row = dict(answers=int(x.size), defined=int(d.size),
                       zero_share=float(np.mean(d == 0)) if d.size else float("nan"),
                       mean=float(d.mean()) if d.size else float("nan"),
                       p50=float(np.percentile(d, 50)) if d.size else float("nan"),
                       p90=float(np.percentile(d, 90)) if d.size else float("nan"),
                       above_cut=above)
            dist[arm][group] = row
            say(f"    {group:<16}{row['answers']:8,}{row['defined']:9,}"
                f"{_f(100 * row['zero_share'], 1):>8}{_f(row['mean']):>8}{_f(row['p50']):>8}"
                f"{_f(row['p90']):>8}{_f(100 * above, 1):>9}")
        say("")
    cells = _by_cell(items)
    say("    F-w counts on locked_in / interleaving / inconsistent answers")
    table = []
    counts = {}
    for variant, flag, label in (("A1", "weak_frozen", "A1 "), ("ids", "weak_frozen_ids", "ids")):
        counts[variant] = {}
        for k, mode in enumerate(lfm.FLAG_MODES):
            vals = [sum(it[flag] for it in cells[c] if not it["correct"] and it["mode"] == mode)
                    for c in CELLS]
            counts[variant][mode] = dict(zip(CELL_HEAD, vals))
            table.append(((label if k == 0 else "   ") + f"  {mode}",
                          [_mark(c, _n(v)) for c, v in zip(CELLS, vals)]))
        claim = [sum(1 for it in cells[c] if not it["correct"] and it["mode"] in lfm.FLAG_MODES)
                 for c in CELLS]
        flagged = [sum(it[flag] for it in cells[c] if not it["correct"]) for c in CELLS]
        counts[variant]["all"] = dict(zip(CELL_HEAD, flagged))
        table.append(("     all, share of L / I / C (%)",
                      [_mark(c, _pct(f, n)) for c, f, n in zip(CELLS, flagged, claim)]))
    cell_table(table)
    say("")
    return dict(by_mode=dist, counts=counts)


def report_screens(items: List[dict]) -> dict:
    say("  5. Screens on late regret (Spearman rho; 23e section 6)")
    say("")
    say(f"    {'':<38}{'LLaDA A1':>10}{'ids':>7}{'Dream A1':>11}{'ids':>7}")
    out: Dict[str, dict] = {}
    lines = {"length": [], "stable": [], "cands": []}
    sizes = {"all": [], "wrong": []}

    def screen(sel: List[dict], col: str) -> dict:
        wrong = [it for it in sel if not it["correct"]]
        length = spearman([it[col] for it in sel], [it["n_content"] for it in sel])
        stable = spearman([it[col] for it in wrong], [it["stable_top3"] for it in wrong])
        cands = spearman([it[col] for it in wrong], [it["cands_top3"] for it in wrong])
        return dict(length=length[0], length_n=length[1], stable_top3=stable[0],
                    stable_n=stable[1], cands_top3=cands[0], cands_n=cands[1])

    for arm in ARMS:
        sel = [it for it in items if it["arm"] == arm]
        out[arm] = {}
        for variant, col in (("keys", "late_regret"), ("ids", "late_regret_ids")):
            s = screen(sel, col)
            out[arm][variant] = s
            lines["length"].append(_f(s["length"], 3))
            lines["stable"].append(_f(s["stable_top3"], 3))
            lines["cands"].append(_f(s["cands_top3"], 3))
        sizes["all"].append(out[arm]["keys"]["length_n"])
        sizes["wrong"].append(out[arm]["keys"]["stable_n"])
    widths = (10, 7, 11, 7)
    for label, key in (("length: with n_content, every answer", "length"),
                       ("circularity, wrong: with stable_top3", "stable"),
                       ("circularity, wrong: with cands_top3", "cands")):
        say(f"    {label:<38}" + "".join(f"{v:>{w}}" for v, w in zip(lines[key], widths)))
    say(f"    (pairs with both values defined, A1: LLaDA {sizes['all'][0]:,} answers, "
        f"{sizes['wrong'][0]:,} wrong;")
    say(f"     Dream {sizes['all'][1]:,} answers, {sizes['wrong'][1]:,} wrong)")
    say("")
    decisions = {}
    for arm in ARMS:
        s = out[arm]["keys"]
        stratify = abs(s["length"]) > LENGTH_RHO if s["length"] == s["length"] else None
        near = (max(abs(s["stable_top3"]), abs(s["cands_top3"])) > NEAR_COPY_RHO
                if s["stable_top3"] == s["stable_top3"] and s["cands_top3"] == s["cands_top3"]
                else None)
        decisions[arm] = dict(length_stratify=stratify, near_copy=near)
        say(f"    {ARM_NAME[arm] + ', A1:':<11}"
            + ("length-stratify every later use of late regret (|rho| > 0.5)" if stratify
               else "no length stratification needed (|rho| <= 0.5)" if stratify is False
               else "the length rho is undefined"))
        say(" " * 15
            + ("NEAR-COPY of a mode measure (|rho| > 0.80): H5 is not allowed" if near
               else "not a near-copy (|rho| <= 0.80): H5 is allowed" if near is False
               else "the circularity rho is undefined"))
    h5 = screen([it for it in items if (it["arm"], it["dataset"]) == ("llada", "hotpotqa")],
                "late_regret")
    say("    information - LLaDA HotpotQA alone (H5's confirmatory LLaDA cell, A1):")
    say(f"      length {_f(h5['length'], 3)}, stable_top3 {_f(h5['stable_top3'], 3)}, "
        f"cands_top3 {_f(h5['cands_top3'], 3)}")
    say("")
    return dict(per_arm=out, decisions=decisions, llada_hotpotqa=h5)


def report_chimera(items: List[dict]) -> dict:
    cells = _by_cell(items)
    claim = {c: [it for it in cells[c] if not it["correct"] and it["mode"] in lfm.FLAG_MODES]
             for c in CELLS}
    say("  6. Chimera, exploratory (23e section 4.3, A1)")
    say("")

    def row(fn) -> List[int]:
        return [sum(1 for it in claim[c] if fn(it)) for c in CELLS]

    why = {c: Counter(("3" if not it["chimera_cond3"] else "")
                      + ("4" if not it["chimera_cond4"] else "")
                      for it in claim[c] if it["chimera_near"]) for c in CELLS}
    out = dict(
        claim=[len(claim[c]) for c in CELLS],
        with_span=row(lambda it: it["span_end"] > 0),
        candidates_none=row(lambda it: it["chimera_candidates"] == 0),
        candidates_one=row(lambda it: it["chimera_candidates"] == 1),
        candidates_more=row(lambda it: it["chimera_candidates"] >= 2),
        chimera=row(lambda it: it["chimera"]), near=row(lambda it: it["chimera_near"]),
        near_cond3=[why[c]["3"] for c in CELLS], near_cond4=[why[c]["4"] for c in CELLS],
        near_both=[why[c]["34"] for c in CELLS],
        chimera_ids=row(lambda it: it["chimera_ids"]),
        near_ids=row(lambda it: it["chimera_near_ids"]),
        chimera_ids_r0_55=row(lambda it: it["chimera_ids_r0_55"]))
    m = {k: [_n(v) for v in vals] for k, vals in out.items()}
    cell_table([
        ("L / I / C answers (the flags' claim)", m["claim"]),
        ("  with an answer span", m["with_span"]),
        ("A1 candidates in the window: none", m["candidates_none"]),
        ("                             one", m["candidates_one"]),
        ("                             2 or more", m["candidates_more"]),
        ("chimera, A1 (primary)", [_mark(c, v) for c, v in zip(CELLS, m["chimera"])]),
        ("  near-misses (condition 2 met)", [_mark(c, v) for c, v in zip(CELLS, m["near"])]),
        ("    condition 3 fails", m["near_cond3"]),
        ("    condition 4 fails", m["near_cond4"]),
        ("    both fail", m["near_both"]),
        ("chimera, token ids (run 1's rule)", m["chimera_ids"]),
        ("  near-misses, token ids", m["near_ids"]),
        ("chimera, token ids, rounds 0-55", m["chimera_ids_r0_55"]),
    ])
    say("")
    say("    Rounds 0-55 is the candidate window as first written; the addendum's")
    say("    revision ends it where the answer span is complete (both rows kept).")
    say("")
    return {k: dict(zip(CELL_HEAD, v)) for k, v in out.items()}


def report_together(items: List[dict]) -> dict:
    cells = _by_cell(items)
    say("  7. The three flags together (locked_in / interleaving / inconsistent; A1)")
    say("")
    combos = {c: Counter((it["frozen"] == "frozen", bool(it["weak_frozen"]), bool(it["chimera"]))
                         for it in cells[c]
                         if not it["correct"] and it["mode"] in lfm.FLAG_MODES) for c in CELLS}
    keys = sorted({k for c in CELLS for k in combos[c]}, key=lambda k: (-sum(k), k))
    table = []
    out = {}
    for key in keys:
        mark = " ".join("x" if v else "." for v in key)
        label = f"F-s F-w chimera   {mark}"
        vals = [combos[c][key] for c in CELLS]
        table.append((f"  {label}", [_n(v) for v in vals]))
        out["".join("1" if v else "0" for v in key)] = dict(zip(CELL_HEAD, vals))
    cell_table(table)
    say("    (x = flagged; F-s is the strong form's 'frozen' status)")
    say("")
    return out


def report_gate(items: List[dict]) -> dict:
    say("  8. The counts-first gate (23e section 7): tested in 23h only if MDE <= 0.12")
    say("")
    out = {}
    for arm in ARMS:
        sel = [it for it in items if it["arm"] == arm]
        wrong = [it for it in sel if not it["correct"]]
        fs = Counter(it["frozen"] for it in wrong)
        n_neg = sum(it["correct"] for it in sel)
        locked = sum(it["mode"] == "locked_in" for it in wrong)
        inter = sum(it["mode"] == "interleaving" for it in wrong)
        h4 = mde(fs["frozen"], fs["dropped"], n_neg)
        h4b = mde(fs["frozen"], locked, n_neg)
        out[arm] = dict(correct=n_neg, interleaving=inter, frozen=fs["frozen"],
                        frozen_untestable=fs["frozen_untestable"], dropped=fs["dropped"],
                        locked_in=locked,
                        h4=dict(mde=h4, passes=h4 <= GATE_MDE,
                                frozen_range=passing_range(fs["frozen"] + fs["dropped"], n_neg)),
                        h4b=dict(mde=h4b, passes=h4b <= GATE_MDE,
                                 frozen_min=min_frozen(locked, n_neg)))
    a, b = out["llada"], out["dream"]
    say(f"    {'':<44}{'LLaDA':>14}{'Dream':>16}")
    for label, key in (("correct answers (the negatives)", "correct"),
                       ("interleaving", "interleaving"),
                       ("  frozen-untestable (outside H4)", "frozen_untestable"),
                       ("  frozen (F-s)", "frozen"), ("  dropped", "dropped"),
                       ("locked_in", "locked_in")):
        say(f"    {label:<44}{a[key]:14,}{b[key]:16,}")

    def verdict(g: dict) -> str:
        return f"{_f(g['mde'], 3)} {'PASS' if g['passes'] else 'FAIL'}"

    def rng(r) -> str:
        return f"[{r[0]}, {r[1]}]" if r else "never"

    say(f"    {'H4  frozen vs dropped: MDE':<44}{verdict(a['h4']):>14}{verdict(b['h4']):>16}")
    say(f"    {'    passes only for frozen in':<44}{rng(a['h4']['frozen_range']):>14}"
        f"{rng(b['h4']['frozen_range']):>16}")
    say(f"    {'H4b frozen vs locked_in: MDE':<44}{verdict(a['h4b']):>14}{verdict(b['h4b']):>16}")
    def least(n) -> str:
        return "never" if n is None else f"{n:,}"

    say(f"    {'    passes only for frozen >=':<44}{least(a['h4b']['frozen_min']):>14}"
        f"{least(b['h4b']['frozen_min']):>16}")
    say("")
    say("    Hanley-McNeil at AUROC 0.65, two-sided alpha 0.05, power 0.80, the two")
    say("    variances added. F-s counts on all four cells (A1 did not touch it). A")
    say("    contrast that fails is reported descriptively, with its counts and this")
    say("    MDE, and is never tested (23e section 7).")
    say("")
    return out


STRATA_SHORT = {"S1": "frozen (F-s)", "S2": "chimera, not S1", "S3": "dropped, not S1-S2",
                "S4": "F-w, not S1-S3", "S5": "every other wrong answer"}


def report_strata(items: List[dict]) -> dict:
    say("  9. The 23g sample (23e section 9): strata from run 2's final flags, per arm")
    say("")
    say(f"    {'stratum':<27}{'LLaDA':>8}{'draw':>6}{'p':>8}{'Dream':>9}{'draw':>6}{'p':>8}")
    out = {}
    cols = {}
    for arm in ARMS:
        wrong = [it for it in items if it["arm"] == arm and not it["correct"]]
        sizes = [sum(it["stratum"] == s for it in wrong) for s, _d, _a in STRATA]
        draw = allocate(sizes)
        explo = [sum(it["stratum"] == s and (it["arm"], it["dataset"]) == EXPLORATION
                     for it in wrong) for s, _d, _a in STRATA]
        out[arm] = {s: dict(size=n, draw=k, inclusion=(k / n if n else None),
                            exploration_cell=e)
                    for (s, _d, _a), n, k, e in zip(STRATA, sizes, draw, explo)}
        out[arm]["all"] = dict(size=len(wrong), draw=sum(draw))
        cols[arm] = (sizes, draw)
    for k, (s, _desc, _a) in enumerate(STRATA):
        cells = []
        for arm in ARMS:
            sizes, draw = cols[arm]
            p = f"{draw[k] / sizes[k]:.4f}" if sizes[k] else "-"
            cells.append((sizes[k], draw[k], p))
        (n1, d1, p1), (n2, d2, p2) = cells
        say(f"    {s + ' ' + STRATA_SHORT[s]:<27}{n1:8,}{d1:6d}{p1:>8}{n2:9,}{d2:6d}{p2:>8}")
    say(f"    {'all wrong answers':<27}{out['llada']['all']['size']:8,}"
        f"{out['llada']['all']['draw']:6d}{'':>8}{out['dream']['all']['size']:9,}"
        f"{out['dream']['all']['draw']:6d}")
    say("    (p = the inclusion probability, draw / size; a stratum smaller than its")
    say("    allocation is taken whole and S5 receives the unused slots)")
    e = out["llada"]
    say("    Of LLaDA's S2 and S4, the TriviaQA answers (exploration data for Chimera")
    say(f"    and F-w): {e['S2']['exploration_cell']:,} and {e['S4']['exploration_cell']:,}. "
        "23g's own pre-registration fixes how they enter")
    say("    the flags' precision (23e section 5.4: a sensitivity row).")
    say("")
    say(f"    Run 2 only sizes the strata. 23g draws the sample (seed {EXAMPLE_SEED}) from")
    say(f"    the 'stratum' column of {Path(OUT_CSV).name}.")
    say("")
    return out


# ===========================================================================
#  Examples (information): 5 per flag and arm, seeded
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


def _late_rounds(res: dict, start: int, shown: int = 3, marks: bool = False) -> None:
    texts = res["span_late"]
    for j in range(len(texts) - shown, len(texts)):
        mark = ("[gold] " if res["held_span"][j] else "[ -- ] ") if marks else ""
        wrapped(f"r{start + j}", mark + texts[j])


def _chimera_lines(res: dict, tok) -> None:
    """A1's splice, shown on the raw tokens of each candidate's first round."""
    ch, cands = res["chimera"], res["cands_show"]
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


def report_examples(items: List[dict], results: Dict[Tuple[str, str], Dict[str, dict]],
                    toks: Dict[str, object], cuts: dict) -> dict:
    shown: Dict[str, List[str]] = {}
    for a_i, arm in enumerate(ARMS):
        tok = toks[arm]
        start = DECODER[arm][1] - LATE
        wrong = [it for it in items if it["arm"] == arm and not it["correct"]]

        def res_of(it: dict) -> dict:
            return results[(it["arm"], it["dataset"])][it["qid"]]

        def section(title: str, key: str, pool: List[dict], offset: int, show) -> None:
            chosen = pick(pool, N_EXAMPLES, offset)
            shown[f"{arm}/{key}"] = [f"{it['dataset']}/{it['qid']}" for it in chosen]
            rule("-")
            say(f"  {ARM_NAME[arm].upper()} - {title} - {len(chosen)} of {len(pool):,} "
                f"(seed {EXAMPLE_SEED} + {offset})")
            rule("-")
            if not pool:
                say("    none")
            for k, it in enumerate(chosen, 1):
                say("")
                show(k, it, res_of(it))
            say("")

        def frozen(k: int, it: dict, res: dict) -> None:
            say(f"  {k:2d}. {DS_NAME[it['dataset']]} {it['qid']}   {it['mode']}   gold first "
                f"held r{it['gold_round']} (M3); held r{start}-r{start + LATE - 1}: "
                f"{it['held_r56_r63']}")
            _qa(res)
            _late_rounds(res, start, 3, marks=True)

        def weak(k: int, it: dict, res: dict) -> None:
            say(f"  {k:2d}. {DS_NAME[it['dataset']]} {it['qid']}   {it['mode']}   late regret "
                f"{it['late_regret']:.4f} ({it['late_disagree']} of {it['late_pairs']} pairs; "
                f"cut {cuts[arm]['keys']['cut']:.4f}; ids {it['late_regret_ids']:.4f})")
            _qa(res)
            say("     A1 disagreements: committed -> the model's late argmax "
                "(rounds disagreeing / pairs)")
            for i, d, p, c, late_id in sorted(res["regretting"], key=lambda x: (-x[1], x[0]))[:4]:
                say(f"       pos {i:2d}  {_piece(tok, c)} -> {_piece(tok, late_id)}   {d} / {p}")
            _late_rounds(res, start, 1)

        def chimera(k: int, it: dict, res: dict) -> None:
            ch = res["chimera"]
            edge = ("the window capped where the late window starts"
                    if res["window"] == start else "the span complete there")
            say(f"  {k:2d}. {DS_NAME[it['dataset']]} {it['qid']}   {it['mode']}   "
                f"{ch['n_candidates']} A1 candidates in r00-r{res['window'] - 1:02d} ({edge})")
            _qa(res)
            _chimera_lines(res, tok)

        base = 10 * (a_i + 1)
        section("F-s, frozen", "frozen", [it for it in wrong if it["frozen"] == "frozen"],
                base + 1, frozen)
        section("F-w, A1", "weak", [it for it in wrong if it["weak_frozen"]], base + 2, weak)
        section("Chimera, A1", "chimera", [it for it in wrong if it["chimera"]], base + 3, chimera)
    return shown


# ===========================================================================
#  BUILD
# ===========================================================================
def stop(ctx: Ctx, which: str) -> int:
    rule()
    say(f"  {which} FAILED. Nothing but this report is written, and no flag is shown.")
    rule()
    return finish(ctx, 1)


def _clean(obj):
    """JSON-safe: NaN and infinity -> None, tuples -> lists, numpy -> Python."""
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
    say("  TRIAGE - Step 23f, run 2: Frozen and Chimera on all four cells")
    say(f"  {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    rule()
    say("")
    say(f"  Definitions: {PREREG}, sections 3-4, its addendum")
    say("  and amendment A1 (the content guard), written before this run. No detector")
    say("  score is read.")
    say("")

    ok1, _manifest, info1 = lock1(ctx)
    if not ok1:
        return stop(ctx, "LOCK 1")

    rule("-")
    say("  LOCK 2 - the new functions on hand-built cases with known answers")
    rule("-")
    try:
        checks = known_answers() + script_known_answers()
    except Exception as exc:                  # e.g. an older module without A1's arguments
        checks = [(f"the known answers could not run ({type(exc).__name__}: {exc})", False)]
    for name, good in checks:
        if not good:
            say(f"    FAIL  {name}")
    ok2 = all(good for _, good in checks)
    say(f"    {sum(good for _, good in checks)} / {len(checks)} known answers reproduced "
        f"(run 1's, amendment A1's, and this step's gate, screens and strata)")
    say(f"    {'PASS' if ok2 else 'FAIL'}")
    say("")
    if not ok2:
        return stop(ctx, "LOCK 2")

    rule("-")
    say("  Reading the four cells")
    rule("-")
    rows_all = read_csv(ctx.p(IN_MODES))
    feats_all = read_csv(ctx.p(IN_FEATURES))
    cell_rows = {cell: [r for r in rows_all if (r["arm"], r["dataset"]) == cell] for cell in CELLS}
    say(f"    {len(rows_all):,} rows in {Path(IN_MODES).name}; the four cells hold "
        f"{sum(len(v) for v in cell_rows.values()):,}")
    records = {}
    for ds in DATASETS:
        say(f"    rebuilding the {ds} records (golds and questions)...")
        records[ds] = (ctx.records or phasec_records)(ds)
        say(f"      {len(records[ds]):,} records")
    toks, keys = {}, {}
    for arm in ARMS:
        say(f"    loading the {ARM_NAME[arm]} tokenizer (no model)...")
        toks[arm] = (ctx.tokenizer or hf_tokenizer)(arm)
        keys[arm] = ContentKeys(toks[arm])
    results, tallies, worst, decoders = {}, {}, {}, {}
    for cell in CELLS:
        feat_rows = {r["qid"]: r for r in feats_all if (r["arm"], r["dataset"]) == cell}
        say(f"    reading {cell_name(cell)}: {len(cell_rows[cell]):,} trajectories, "
            f"{WORKERS} at a time...")
        results[cell], tallies[cell], worst[cell], decoders[cell] = read_cell(
            ctx, cell, cell_rows[cell], feat_rows, records[cell[1]], toks[cell[0]],
            keys[cell[0]], t0)
    del feats_all
    say("")

    ok3, info3 = lock3(ctx, rows_all, cell_rows, tallies, worst, decoders)
    if not ok3:
        return stop(ctx, "LOCK 3")

    items, cuts = flag_items(cell_rows, results)
    ok4, info4 = lock4(ctx, items)
    if not ok4:
        return stop(ctx, "LOCK 4")

    span = span_check(cell_rows, results)
    counts = dict(overview=report_overview(items), modes=report_modes(items),
                  strong=report_strong(items), weak=report_weak(items, cuts),
                  screens=report_screens(items), chimera=report_chimera(items),
                  together=report_together(items))
    gate = report_gate(items)
    strata = report_strata(items)
    shown = report_examples(items, results, toks, cuts)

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
        cells=[cell_name(c) for c in CELLS], exploration=cell_name(EXPLORATION),
        settings=dict(frozen_k=lfm.FROZEN_K, frozen_k_sensitivity=lfm.FROZEN_K_SENSITIVITY,
                      late_rounds=LATE, weak_quantile=lfm.WEAK_QUANTILE,
                      chimera_hold=lfm.CHIMERA_HOLD, gate_rule=GATE_RULE, gate_mde=GATE_MDE,
                      auc_assumed=AUC_ASSUMED, z_sum=Z_SUM, length_rho=LENGTH_RHO,
                      near_copy_rho=NEAR_COPY_RHO, strata=STRATA,
                      sample_per_arm=SAMPLE_PER_ARM, example_seed=EXAMPLE_SEED,
                      n_examples=N_EXAMPLES, amendment="A1 content guard"),
        lock1=info1["summary"], lock2=dict(reproduced=sum(g for _, g in checks), of=len(checks)),
        lock3=info3, lock4=info4, span_check=span, cuts=cuts, counts=counts, gate=gate,
        strata=strata, examples=shown, minutes=round(minutes, 1))), indent=1, sort_keys=True),
        encoding="utf-8")

    rule()
    say("  WRITTEN")
    say(f"    {OUT_CSV}")
    say(f"    {OUT_JSON}")
    say(f"    {OUT_REPORT}")
    say("")
    say(f"  STEP 23f RUN 2 COMPLETE ({minutes:.1f} min). No detector score was read.")
    say("  Next: 23g's pre-registration (worksheet, protocol and the draw from the")
    say("  strata above), then the blind labelling round.")
    rule()
    return finish(ctx, 0)


# ===========================================================================
#  Regression tests:  python scripts/step23f_counts.py --test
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


def _dream_schedule(length: int) -> List[int]:
    """A Dream-shaped reveal schedule. The answer's positions keep LLaDA's
    rounds, so every scenario means the same on both arms; the padding is
    revealed 0, 1 or 2 positions per round in a shuffled order, as Dream's
    Poisson coin does - rounds that reveal nothing included."""
    if length >= 64:
        return list(range(64))
    reveal = _llada_schedule(length)
    answer_rounds = set(reveal[:length])
    free = [r for r in range(64) if r not in answer_rounds]
    padding = list(range(length, 64))
    random.Random(7).shuffle(padding)
    pattern = (2, 0, 1, 2, 1, 0, 1)
    k = 0
    for n, r in enumerate(free):
        take = len(padding) - k if n == len(free) - 1 else pattern[n % len(pattern)]
        for i in padding[k:k + take]:
            reveal[i] = r
        k += take
    return reveal


def _canvas(answer: Sequence[int]) -> List[int]:
    """The answer, then <|eot_id|>, then EOS padding - LLaDA's shape."""
    if len(answer) >= 64:
        return list(answer)[:64]
    return list(answer) + [4] + [STANDIN_EOS] * (63 - len(answer))


def _dream_canvas(answer: Sequence[int]) -> List[int]:
    """The answer, then EOS padding - Dream's shape (no <|eot_id|>)."""
    return list(answer)[:64] + [STANDIN_EOS] * max(0, 64 - len(answer))


DS_PREFIX = {"triviaqa": "tq", "hotpotqa": "hq"}


def _scenarios(tok: StandInTokenizer, dataset: str) -> List[dict]:
    """One cell's synthetic answers: correct answers that set the cut, and one
    wrong answer per behaviour the flags must tell apart. Run 1's scenarios,
    then amendment A1's: a leading-space variant and an EOS predicted late at
    committed positions (token-id regret only), and a splice that rests on a
    full stop (token-id Chimera only). A correct answer with a late EOS makes
    the two cuts differ."""
    t = tok.ids
    the, cap, is_, paris, london, dot = t("The", "\u0120capital", "\u0120is", "\u0120Paris",
                                          "\u0120London", ".")
    city, rome, milan, ans, was, of, france = t("\u0120city", "\u0120Rome", "\u0120Milan",
                                                "\u0120answer", "\u0120was", "\u0120of",
                                                "\u0120France")
    th, el, m_, be, n_, ab, md, la = t("\u0120Th", "elson", "\u0120M", "beki", "\u0120N",
                                       "abo", "\u0120Mand", "ela")
    kate, skate, free = t("Kate", "\u0120Kate", "Free")
    churn = t("\u0120or", "\u0120the", "?", "Which", "Is", "\u0120it", "\u0120Who")
    eos = STANDIN_EOS

    def at(rounds, token):
        rounds = set(rounds)
        return lambda tt, default: token if tt in rounds else default

    def chimera_states(first, second, final, late_follows):
        """Run 1's: positions 0-4 hold `first` r2-r8 and `second` r12-r20, a
        different state every other round before r27; revealed r27-r31 with
        the still-masked positions guessing `late_follows`; no regret after."""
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

    def splice_states(first, second, final):
        """An answer of n tokens, revealed in rounds 32 - n .. 31: `first` held
        r2-r8, `second` r12-r20, a different state in every other round, and
        each position on its final token only from its own reveal round."""
        start = 32 - len(final)

        def make(i):
            def g(tt, default):
                if 2 <= tt <= 8:
                    return first[i]
                if 12 <= tt <= 20:
                    return second[i]
                if tt < start + i:
                    return churn[(tt + i) % len(churn)]
                return final[i]
            return g
        return {i: make(i) for i in range(len(final))}

    paris_q = "What is the capital of France?"
    s = [dict(name=f"c{k}", correct=True, question=paris_q, golds=["Paris"],
              answer=[the, cap, is_, paris, dot], over=over)
         for k, over in ((1, {}), (2, {}), (3, {}), (4, {}),
                         (5, {1: at([63], city)}), (6, {1: at([62, 63], city)}),
                         (7, {1: at([60, 61, 62, 63], eos)}))]
    s += [
        dict(name="frozen", question="Which city hosts the Louvre?", golds=["Paris"],
             answer=[the, city, is_, london, dot],
             over={3: at(list(range(10, 21)) + list(range(56, 64)), paris)}),
        dict(name="dropped", question="Which city is the capital of Italy?", golds=["Rome"],
             answer=[the, city, is_, milan, dot], over={3: at(range(5, 16), rome)}),
        dict(name="untestable", question="Is it Paris or London?", golds=["Paris"],
             answer=[the, city, is_, london, dot], over={3: at(range(8, 13), paris)}),
        dict(name="nearfs", question="Name the city of the Louvre.", golds=["Paris"],
             answer=[the, city, is_, london, dot], over={3: at([10, 11, 12, 63], paris)}),
        dict(name="chimera", question="Who was the president?", golds=["Jacob Zuma"],
             answer=[th, el, m_, be, dot],
             over=chimera_states((th, ab, m_, be, dot), (n_, el, md, la, dot),
                                 (th, el, m_, be, dot), (n_, el, md, la, dot))),
        dict(name="nearch", question="Who was the president?", golds=["Jacob Zuma"],
             answer=[th, is_, city, paris, dot],
             over=chimera_states((th, n_, rome, rome, dot), (n_, n_, rome, paris, dot),
                                 (th, is_, city, paris, dot), (th, n_, rome, rome, dot))),
        dict(name="weak", question="Who wrote it?", golds=["Jacob Zuma"],
             answer=[the, ans, was, rome, dot],
             over={i: at(range(56, 64), milan) for i in (1, 2, 3)}),
        dict(name="echo", question="The answer is Rome", golds=["Milan"],
             answer=[the, ans, is_, rome, dot], over={3: at(range(56, 64), milan)},
             echo=True),
        dict(name="degenerate", question="Say something.", golds=["Rome"],
             answer=[is_ if k % 2 else the for k in range(64)], over={}),
        dict(name="lenient", question="Where is the Louvre?", golds=["Paris, France"],
             answer=[the, cap, of, france, is_, paris, dot], over={}),
        # amendment A1's cases
        dict(name="space", question="Who sang it?", golds=["Jacob Zuma"],
             answer=[the, ans, is_, skate, dot], over={3: at(range(56, 64), kate)}),
        dict(name="eosfw", question="Who painted it?", golds=["Jacob Zuma"],
             answer=[the, ans, was, rome, dot],
             over={i: at(range(56, 64), eos) for i in (1, 2, 3)}),
        dict(name="punct", question="Who was the president?", golds=["Jacob Zuma"],
             answer=[free, dot], over=splice_states((the, dot), (free, city), (free, dot))),
        # late regret between the two cuts: flagged against A1's cut only
        dict(name="mild", question="Who drew it?", golds=["Jacob Zuma"],
             answer=[the, ans, was, rome, dot], over={3: at([61, 62, 63], milan)}),
        # the gold written AFTER the answer in the last rounds: the whole canvas
        # holds it (gate 2's view), the answer span does not - dropped, not frozen
        dict(name="tail", question="Which city has the Eiffel Tower?", golds=["Paris"],
             answer=[the, city, is_, london, dot],
             over={3: at(range(10, 21), paris), 6: at(range(56, 64), paris)}),
    ]
    for sc in s:
        sc["qid"] = f"{DS_PREFIX[dataset]}_{sc.pop('name')}"
        sc.setdefault("correct", False)
        sc.setdefault("echo", False)
    return s


def _build_traj(sc: dict, arm: str):
    if arm == "llada":
        final, reveal, block = _canvas(sc["answer"]), _llada_schedule(len(sc["answer"])), 32
    else:
        final, reveal, block = (_dream_canvas(sc["answer"]), _dream_schedule(len(sc["answer"])),
                                64)
    over = sc["over"]

    def guess(tt: int, i: int) -> int:
        default = final[i]
        return over[i](tt, default) if i in over else default
    return make_traj(final, reveal, guess, steps=64, block=block)


def _table_rows(sc: dict, traj, arm: str, dataset: str, tok) -> Tuple[dict, dict]:
    """The step-18f row and the step-19c row of one synthetic answer, written
    by the certified functions."""
    lab = features.label_measures(traj)
    row = dict(arm=arm, dataset=dataset, qid=sc["qid"], correct=sc["correct"],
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
        row.update(mode=lfm.classify(dict(base, gold_ever=ever, gold_testable=testable), arm),
                   int_untested=not testable, gold_ever=ever, gold_testable=testable,
                   gold_round=gr, gold_rule="M3", lenient_correct=fm,
                   mode_v1=lfm.classify(dict(base, gold_ever=ever0, gold_testable=testable0),
                                        arm),
                   gold_ever_v1=ever0, gold_testable_v1=testable0)
    frow = {k: row[k] for k in ("arm", "dataset", "qid", "correct", "mode", "int_untested")}
    frow.update(features.compute(traj))
    frow.update(q_overlap=row["q_overlap"], copy_run=row["copy_run"])
    return row, frow


def _write_csv(path: Path, rows: List[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _synthetic_repo(root: Path) -> Ctx:
    """A miniature repo: the real src/ (as it is now), four synthetic cells with
    their trajectories (LLaDA- and Dream-shaped), step-18f and step-19c tables
    written by the certified functions, CommonsenseQA rows that no cell reads,
    and a step-23c-shaped manifest whose code record is today's src/ WITHOUT
    the step-23f additions - i.e. the frozen code, extended."""
    tok = standin_tokenizer()
    (root / "src").mkdir(parents=True)
    for p in sorted((REPO / "src").glob("*.py")):
        shutil.copy2(p, root / "src" / p.name)
    (root / "scripts").mkdir()
    records: Dict[str, Dict[str, Tuple[str, List[str]]]] = {ds: {} for ds in DATASETS}
    modes_rows, feat_rows = [], []
    for cell in CELLS:
        arm, ds = cell
        for sc in _scenarios(tok, ds):
            traj = _build_traj(sc, arm)
            traj.save(root / TRAJ_SUBDIR[cell] / f"{sc['qid']}.npz")
            records[ds][sc["qid"]] = (sc["question"], list(sc["golds"]))
            row, frow = _table_rows(sc, traj, arm, ds, tok)
            modes_rows.append(row)
            feat_rows.append(frow)
    # CommonsenseQA rows (outside CALIBRATED): classify_all must reproduce them,
    # and no cell may read them.
    seeds = [r for r in modes_rows if not r["correct"] and r["dataset"] == "triviaqa"
             and r["arm"] == "llada"][:3]
    for src_row in seeds:
        for arm in ARMS:
            other = dict(src_row, arm=arm, dataset="commonsenseqa",
                         qid=src_row["qid"].replace("tq_", "cq_"))
            for flags, col in ((("gold_ever", "gold_testable"), "mode"),
                               (("gold_ever_v1", "gold_testable_v1"), "mode_v1")):
                other[col] = lfm.classify(dict({k: other[k] for k in (*NUMERIC, "truncated")},
                                               gold_ever=other[flags[0]],
                                               gold_testable=other[flags[1]]), arm)
            modes_rows.append(other)
    tab = root / "outputs" / "tables"
    tab.mkdir(parents=True)
    _write_csv(root / IN_MODES, modes_rows)
    _write_csv(root / IN_FEATURES, feat_rows)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "cache.json").write_text("{}\n", encoding="utf-8")
    expected = {cell: (sum(1 for r in modes_rows if (r["arm"], r["dataset"]) == cell),
                       sum(1 for r in modes_rows
                           if (r["arm"], r["dataset"]) == cell and not r["correct"]))
                for cell in CELLS}
    ctx = Ctx(root=root, manifest=tab / freeze.MANIFEST_NAME, src_dir=root / "src",
              records=lambda ds: dict(records[ds]), tokenizer=lambda arm: standin_tokenizer(),
              expected=expected)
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
                    bytes=p.stat().st_size)
               for cell in CELLS for p in sorted(ctx.p(TRAJ_SUBDIR[cell]).glob("*.npz"))]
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


def _load_run1():
    """Run 1's script (scripts/step23f_explore.py, next to this one), imported."""
    path = Path(__file__).resolve().parent / "step23f_explore.py"
    if not path.is_file():
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("step23f_explore_run1", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module                # its dataclass needs a registered module
    spec.loader.exec_module(module)
    return module


def _run1_table(ctx: Ctx) -> Tuple[bool, str]:
    """Run 1's OWN script on the synthetic LLaDA TriviaQA cell. Its table is
    what LOCK 4 compares run 2 with - so the test checks run 2 against run 1's
    code, not against a copy of it. (Run 1's TARGETS are replaced by run 2's:
    the synthetic freeze is the base code, and today's modules carry A1's two
    additions as well.)"""
    run1 = _load_run1()
    if run1 is None:
        return False, "scripts/step23f_explore.py (run 1) is not next to this script"
    run1.TARGETS = TARGETS
    rows = [r for r in read_csv(ctx.p(IN_MODES)) if (r["arm"], r["dataset"]) == EXPLORATION]
    ctx1 = run1.Ctx(root=ctx.root, manifest=ctx.manifest, src_dir=ctx.src_dir,
                    records=lambda: ctx.records(EXPLORATION[1]),
                    tokenizer=lambda: ctx.tokenizer(EXPLORATION[0]),
                    expected=(len(rows), sum(_bool(r["correct"]) is False for r in rows)))
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        code = run1.build(ctx1)
    good = code == 0 and ctx.p(IN_RUN1).is_file()
    return good, ("" if good else f"run 1's build returned {code}: "
                  + next((ln for ln in run1._lines if "FAIL" in ln), ""))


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

    print("Step 23f run 2 - regression tests")
    print("")
    print("  The new functions on hand-built cases (LOCK 2 runs the same cases):")
    for name, good in known_answers() + script_known_answers():
        check(name, good)
    print("")

    base_dir = tempfile.TemporaryDirectory()
    base = Path(base_dir.name) / "repo"
    ctx = _synthetic_repo(base)
    print("  Run 1's own script on the synthetic LLaDA TriviaQA cell (LOCK 4's reference):")
    made, detail = _run1_table(ctx)
    check("run 1's script runs on the synthetic repo and writes its table", made, detail)
    print("")
    print("  The whole step on four synthetic cells:")
    code, lines = _quiet(build, ctx)
    text = "\n".join(lines)
    check("a clean synthetic run passes every LOCK and completes",
          code == 0 and "STEP 23f RUN 2 COMPLETE" in text,
          next((ln for ln in lines if "FAIL" in ln), ""))
    if code == 0:
        res = json.loads(ctx.p(OUT_JSON).read_text(encoding="utf-8"))
        table = read_csv(ctx.p(OUT_CSV))
        rows = {(r["arm"], r["dataset"], r["qid"]): r for r in table}

        def flagged(column: str, arm: str, dataset: str) -> set:
            return {q.split("_", 1)[1] for (a, d, q), r in rows.items()
                    if a == arm and d == dataset and r[column] == "True"}

        l4 = res["lock4"]
        n1 = ctx.expected[EXPLORATION][0]
        check("LOCK 4: run 2 reproduces run 1's table, every value of every column",
              l4["compared"] == n1 and l4["differing"] == {} and l4["header_ok"],
              f"{l4['compared']} rows, differing {l4['differing']}")
        check("the table has one row per answer of the four cells, none of CommonsenseQA",
              len(table) == sum(v[0] for v in ctx.expected.values())
              and {(r["arm"], r["dataset"]) for r in table} == set(CELLS))
        check("only LLaDA TriviaQA rows are marked exploration",
              {(r["arm"], r["dataset"]) for r in table if r["exploration"] == "True"}
              == {EXPLORATION})

        def ratio(dis: str, pairs: str) -> float:
            return int(dis) / int(pairs) if int(pairs) else float("nan")
        check("late regret is its disagreeing pairs over its pairs, in both comparisons",
              all(_same(_float(r["late_regret"]), ratio(r["late_disagree"], r["late_pairs"]))
                  and _same(_float(r["late_regret_ids"]),
                            ratio(r["late_disagree_ids"], r["late_pairs"])) for r in table)
              and any(r["late_disagree"] != r["late_disagree_ids"] for r in table))
        over = res["counts"]["overview"]
        check("F-s on every cell: 1 frozen, 1 untestable, 3 dropped",
              all((over[cell_name(c)]["frozen"], over[cell_name(c)]["frozen_untestable"],
                   over[cell_name(c)]["dropped"]) == (1, 1, 3) for c in CELLS),
              str({k: (v["frozen"], v["frozen_untestable"], v["dropped"])
                   for k, v in over.items()}))
        check("F-s: the frozen answer is the one built frozen, on both arms",
              all(flagged("frozen_near", a, d) == {"nearfs"} for a, d in CELLS)
              and all(rows[(a, d, f"{DS_PREFIX[d]}_frozen")]["frozen"] == "frozen"
                      and rows[(a, d, f"{DS_PREFIX[d]}_untestable")]["frozen"]
                      == "frozen_untestable" for a, d in CELLS))
        strong = res["counts"]["strong"]
        check("F-s sensitivity: without the guard nothing is untestable",
              all(v == 1 for v in strong["frozen_noguard"].values())
              and all(rows[(a, d, f"{DS_PREFIX[d]}_untestable")]["frozen_noguard"] == "dropped"
                      for a, d in CELLS))
        check("F-s reads the answer span: a gold written after the answer counts only in"
              " the whole-canvas row",
              all(v == 2 for v in strong["frozen_canvas"].values())
              and all(rows[(a, d, f"{DS_PREFIX[d]}_tail")]["frozen"] == "dropped"
                      and rows[(a, d, f"{DS_PREFIX[d]}_tail")]["frozen_canvas"] == "frozen"
                      for a, d in CELLS), str(strong["frozen_canvas"]))
        check("F-s sensitivity: k = 1 also counts the gold held in round 63 alone; k = 8 not",
              all(v == 2 for v in strong["frozen_k1"].values())
              and all(v == 1 for v in strong["frozen_k8"].values())
              and all(rows[(a, d, f"{DS_PREFIX[d]}_nearfs")]["frozen_k1"] == "frozen"
                      and rows[(a, d, f"{DS_PREFIX[d]}_nearfs")]["frozen"] == "dropped"
                      for a, d in CELLS), str(strong["frozen_k1"]))
        check("S9: one frozen-untestable answer counted per cell",
              all(v == 1 for v in strong["frozen_untestable"].values()))
        lla = [0, 0, 0, 0, 1 / 48, 2 / 48]
        dre = [0, 0, 0, 0, 1 / 40, 2 / 40]
        want = {("llada", "keys"): lla + [0], ("llada", "ids"): lla + [4 / 48],
                ("dream", "keys"): dre + [0], ("dream", "ids"): dre + [4 / 40]}
        got = {k: res["cuts"][k[0]][k[1]]["cut"] for k in want}
        check("each arm's two cuts: the 95th percentile of ITS correct answers, both datasets",
              all(abs(got[k] - float(np.percentile(v * 2, 95))) < 1e-12 for k, v in want.items()),
              str(got))
        check("F-w, A1: a change of content is flagged, a space variant or a late EOS is not",
              all(flagged("weak_frozen", a, d) == {"frozen", "weak", "mild"} for a, d in CELLS),
              str(flagged("weak_frozen", "dream", "hotpotqa")))
        check("F-w as first written (token ids) flags the space variant and the late EOS too,"
              " against its own, higher cut",
              all(flagged("weak_frozen_ids", a, d) == {"frozen", "weak", "space", "eosfw"}
                  for a, d in CELLS), str(flagged("weak_frozen_ids", "llada", "triviaqa")))
        check("F-w: an echo answer is never flagged, whatever its late regret",
              all(rows[(a, d, f"{DS_PREFIX[d]}_echo")]["weak_frozen"] == "False"
                  and float(rows[(a, d, f"{DS_PREFIX[d]}_echo")]["late_regret"])
                  > got[(a, "keys")] for a, d in CELLS))
        check("Chimera, A1: the spliced name is flagged, the splice on a full stop is not",
              all(flagged("chimera", a, d) == {"chimera"} for a, d in CELLS),
              str(flagged("chimera", "llada", "hotpotqa")))
        check("Chimera, token ids: both splices flagged; the near-miss stays one (condition 3)",
              all(flagged("chimera_ids", a, d) == {"chimera", "punct"}
                  and flagged("chimera_near", a, d) == {"nearch"}
                  and rows[(a, d, f"{DS_PREFIX[d]}_nearch")]["chimera_cond3"] == "False"
                  for a, d in CELLS))
        check("Chimera over rounds 0-55 (as first written) loses both splices: condition 4",
              all(not flagged("chimera_ids_r0_55", a, d)
                  and {"chimera", "punct"} <= flagged("chimera_near_ids_r0_55", a, d)
                  for a, d in CELLS))
        check("the answer span ends at <|eot_id|> (LLaDA) or EOS (Dream) and is the answer",
              all(v["equal"] == v["of"] for v in res["span_check"].values())
              and all(rows[(a, d, f"{DS_PREFIX[d]}_frozen")]["span_end"] == "5"
                      for a, d in CELLS))
        check("the lenient-correct answer keeps its gold out of interleaving",
              all(rows[(a, d, f"{DS_PREFIX[d]}_lenient")]["lenient_correct"] == "True"
                  and rows[(a, d, f"{DS_PREFIX[d]}_lenient")]["mode"] != "interleaving"
                  for a, d in CELLS))
        gate = res["gate"]
        check("gate: per arm, frozen 2 and dropped 6 against 14 correct; MDE by the formula",
              all(gate[a]["frozen"] == 2 and gate[a]["dropped"] == 6 and gate[a]["correct"] == 14
                  and abs(gate[a]["h4"]["mde"] - mde(2, 6, 14)) < 1e-12
                  and not gate[a]["h4"]["passes"] for a in ARMS), str(gate["llada"]["h4"]))
        strata = res["strata"]
        check("23g strata: sizes 2 / 2 / 6 / 4 / 16 per arm, every one taken whole",
              all([strata[a][s]["size"] for s in ("S1", "S2", "S3", "S4", "S5")]
                  == [2, 2, 6, 4, 16] and strata[a]["all"]["draw"] == 30 for a in ARMS),
              str({s: strata["llada"][s]["size"] for s in ("S1", "S2", "S3", "S4", "S5")}))
        check("23g strata: the stratum column follows section 9's order",
              all(rows[(a, d, f"{DS_PREFIX[d]}_{q}")]["stratum"] == s for a, d in CELLS
                  for q, s in (("frozen", "S1"), ("chimera", "S2"), ("nearfs", "S3"),
                               ("weak", "S4"), ("punct", "S5"), ("untestable", "S5")))
              and all(r["stratum"] == "" for r in table if r["correct"] == "True"))
        sel = [r for r in table if r["arm"] == "llada"]
        rho, _n_pairs = spearman([_float(r["late_regret"]) for r in sel],
                                 [_float(r["n_content"]) for r in sel])
        got_rho = res["counts"]["screens"]["per_arm"]["llada"]["keys"]["length"]
        check("the length screen is Spearman over the arm's answers, as the table holds them",
              (rho != rho and got_rho is None) or abs(rho - got_rho) < 1e-12,
              f"{rho} vs {got_rho}")
        ex = res["examples"]
        check("five examples at most per flag and arm, drawn reproducibly",
              all(len(v) <= N_EXAMPLES for v in ex.values())
              and ex["llada/frozen"] == ["hotpotqa/hq_frozen", "triviaqa/tq_frozen"]
              and ex["dream/chimera"] == ["hotpotqa/hq_chimera", "triviaqa/tq_chimera"])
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

    def edit_rows(rel: str, match, change) -> Callable[[Ctx], None]:
        def edit(c: Ctx) -> None:
            rows = read_csv(c.p(rel))
            for r in rows:
                if match(r):
                    change(r)
            _write_csv(c.p(rel), rows)
        return edit

    def tamper_traj(c):
        p = c.p(TRAJ_SUBDIR[("dream", "hotpotqa")]) / "hq_frozen.npz"
        p.write_bytes(p.read_bytes() + b"\0")
    check("a changed Dream trajectory stops at LOCK 1", *broken(tamper_traj, "LOCK 1"))

    def new_traj(c):
        folder = c.p(TRAJ_SUBDIR[("llada", "hotpotqa")])
        shutil.copy2(folder / "hq_c1.npz", folder / "hq_new.npz")
    check("a new file in a frozen folder stops at LOCK 1", *broken(new_traj, "LOCK 1"))

    def edit_table(c):
        p = c.p(IN_FEATURES)
        p.write_text(p.read_text(encoding="utf-8").replace("hq_c1", "hq_c1x", 1),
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

    def older_addition(c):
        p = c.src_dir / "features.py"
        src = p.read_text(encoding="utf-8")
        old = "disagree[k] = sum(1 for k_late in late if k_late and k_late != committed)"
        p.write_text(src.replace(old, "disagree[k] = sum(1 for k_late in late "
                                      "if k_late != committed)", 1), encoding="utf-8")
    check("another version of a planned addition (A1 without its content test) stops at"
          " LOCK 1", *broken(older_addition, "LOCK 1"))

    def change_imported(c):
        p = c.src_dir / "logging_patch.py"
        src = p.read_text(encoding="utf-8")
        p.write_text(src.replace("out[i] = max(int(unmasked[0]) - 1, 0)",
                                 "out[i] = max(int(unmasked[0]) - 1, 1)", 1), encoding="utf-8")
    check("a changed module this step imports stops at LOCK 1",
          *broken(change_imported, "LOCK 1"))

    def wrong_decoder(c):
        p = c.p(TRAJ_SUBDIR[("dream", "triviaqa")]) / "tq_c3.npz"
        traj = logging_patch.Trajectory.load(p)
        traj.block_length = 32                       # LLaDA's blocks on a Dream answer
        traj.save(p)
    check("a trajectory carrying another decoder (Dream) stops at LOCK 3",
          *broken(wrong_decoder, "LOCK 3", rewrite_manifest=True))

    def bump_round(r):
        r["gold_round"] = str(int(r["gold_round"]) + 1)
    check("a stored gate-2 round the trajectory does not give (Dream) stops at LOCK 3",
          *broken(edit_rows(IN_MODES, lambda r: (r["arm"], r["dataset"], r["qid"])
                            == ("dream", "triviaqa", "tq_dropped"), bump_round),
                  "LOCK 3", rewrite_manifest=True))

    def nudge_feature(r):
        r["e_mean_life"] = repr(float(r["e_mean_life"]) + 1e-9)
    check("a feature 1e-9 off step 19c's value (LLaDA HotpotQA) stops at LOCK 3",
          *broken(edit_rows(IN_FEATURES, lambda r: (r["arm"], r["dataset"], r["qid"])
                            == ("llada", "hotpotqa", "hq_c2"), nudge_feature),
                  "LOCK 3", rewrite_manifest=True))

    def flip_mode(r):
        r["mode"] = "inconsistent" if r["mode"] != "inconsistent" else "locked_in"
    check("a stored mode classify() does not give (CommonsenseQA) stops at LOCK 3",
          *broken(edit_rows(IN_MODES, lambda r: (r["arm"], r["dataset"], r["qid"])
                            == ("dream", "commonsenseqa", "cq_frozen"), flip_mode),
                  "LOCK 3", rewrite_manifest=True))

    saved = ctx.records
    ctx.records = lambda ds: {k: v for k, v in saved(ds).items() if k != "hq_weak"}
    check("a wrong answer without its record stops at LOCK 3",
          *broken(lambda c: None, "LOCK 3"))
    ctx.records = saved

    def drop_run1(c):
        c.p(IN_RUN1).unlink()
    check("run 1's table missing stops at LOCK 4", *broken(drop_run1, "LOCK 4"))

    def flip_chimera(r):
        r["chimera"] = "False" if r["chimera"] == "True" else "True"
    check("one value of run 1's table that run 2 does not reproduce stops at LOCK 4",
          *broken(edit_rows(IN_RUN1, lambda r: r["qid"] == "tq_chimera", flip_chimera),
                  "LOCK 4"))

    print("")
    manifest_path = freeze.MANIFEST_PATH
    if manifest_path.is_file():
        print("  This machine's src/ against its step-23c manifest:")
        good, lines, _report = check_code(freeze.load_manifest(manifest_path),
                                          Ctx(root=config.REPO_ROOT))
        for line in lines:
            print("      " + line)
        check("src/ is the frozen code, extended exactly as step 23f plans (run 2)", good)
    else:
        print(f"  (no step-23c manifest at {manifest_path} on this machine: the check of")
        print("   this repo's src/ against it runs on Modal, as LOCK 1)")
    base_dir.cleanup()
    print("")
    print("  ALL TESTS PASSED" if ok else "  SOME TESTS FAILED")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 23f run 2: Frozen and Chimera, all four "
                                             "cells, amendment A1 in force")
    ap.add_argument("--test", action="store_true", help="regression tests, no data")
    args = ap.parse_args(argv)
    if args.test:
        return _test()
    return build(Ctx(root=config.REPO_ROOT))


if __name__ == "__main__":
    sys.exit(main())
