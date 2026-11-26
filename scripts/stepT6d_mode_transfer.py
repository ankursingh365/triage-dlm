#!/usr/bin/env python3
"""
Step T6d - does the mode rule transfer to techqa? (claude/stepT6-preregistration.md, 10.3)
==========================================================================================

    python scripts\\stepT6d_mode_transfer.py --test
    modal run --detach modal_app.py::run_cpu --script stepT6d_mode_transfer.py   # the build
    python scripts\\stepT6d_mode_transfer.py --check-return     # your two answer sheets: complete?
    python scripts\\stepT6d_mode_transfer.py --seal             # seal them (final)
    python scripts\\stepT6d_mode_transfer.py --compare          # only after the seal
    python scripts\\stepT6d_mode_transfer.py --retest-sheets    # 14 days or more after the seal
    python scripts\\stepT6d_mode_transfer.py --retest-check
    python scripts\\stepT6d_mode_transfer.py --retest-seal
    python scripts\\stepT6d_mode_transfer.py --retest-compare

The question (D34-D36). Phase F's mode rule was fitted and validated on fact QA
(TriviaQA, HotpotQA). Does it label techqa's wrong answers as well as it labels
fact QA's? Ankur labels 60 wrong answers per model, blind, on 23g's worksheet
with 23d's definitions; the labels are sealed; then the rule's letters are
compared with his. On fact QA, against the same annotator on the same worksheet,
the rule's locked_in precision is 0.485 (LLaDA) and 0.507 (Dream).

THE BUILD (Modal, CPU; no arguments: modal_app.py's run_cpu)
    LOCK 1  the code. The matcher is the frozen techqa-match/1. The rule's objects
            in src (label_failure_mode, gold_match's gate 2, features'
            label_measures, the trajectory reader) are the certified code, object
            by object, and the cuts are Phase F's. The four step scripts this
            step imports are pinned as shipped (sha256, CRLF read as LF):
            17a and 17d (q_overlap and copy_run, for LLaDA and Dream), 18f (gate
            2's run-2 rule) and 23g-1 (the worksheet and the briefing).
    LOCK 2  the inputs. The batch and S1 against their pins; the frame (D31: S1
            items valid in T5) from T5c's items file, against its manifest;
            T6c's results: the matcher certified in both arms, on this frame and
            these answers; T6b's manifests and answers against the sha256 sealed
            at T6b. The matcher's verdicts, recomputed, equal T6c's counts.
    LOCK 3  every wrong answer's trajectory: the file T6b wrote (sha256), its
            question, seed, model and decoder, its shape, its reconstruction,
            the answer it decodes to (= the sealed answer) and its content count.
    THE RULE  per wrong answer: n_content, stable_top3, cands_top3 and truncated
            by features.label_measures; q_overlap and copy_run by 17a's (LLaDA)
            or 17d's (Dream) own functions, on the sealed answer and the record's
            question; gold_testable and gold_ever by gate 2, M3, run 2 (18f's
            gold_all_rules / held_and_dropped: a round match counts only when the
            final answer does not match); then label_failure_mode.
            classify_calibrated(row, arm, dataset, allow_uncalibrated=True) with
            Phase F's cuts, and MODE_TO_LETTER (echo and degenerate are X).
            techqa is not in CALIBRATED; the rule is applied to it on purpose,
            because T6d tests the transfer. An answer with no content token
            (empty) has no measures: it is counted apart and never drawn, as in
            Phase F. So is an answer the rule calls "unknown".
    THE DRAW (D34), per arm. Strata: the rule's letters L, I, C, X. Allocation
            L 30, I 10, C 12, X 8. A smaller stratum is taken whole; the unused
            slots go to L, then to C. In each stratum the members are ranked by
            sha256("techqa-T6d:20260909:" + arm + ":" + qid) and the first k_h
            taken. Design weights N_h / k_h.
    THE SHEETS (D34): 23g's format, by 23g-1's own render_item: the question,
            every gold alias, the final answer as scored, the full trace (the
            prediction at each round; unchanged rounds merged; never cut), the
            last three rounds again, and the fixed "<-- GOLD" marker. Each arm's
            sheet carries its own 23d definition block, as 23g's did: sheet A
            (LLaDA) and sheet B (Dream), ordered by sha256("techqa-T6d-order:
            20260909:" + arm + ":" + qid). Two display changes from 23g, because
            T6d asks no F or B mark and its items are not fact QA: the item head
            names the item's domain (T5's words) where 23g's named TriviaQA or
            HotpotQA, and the last-three-rounds heading drops "(for mark F)".
            The briefing is 23g's, with F / B and the second annotator taken out
            and T6d's files, rules and answer format put in (briefing_text).
    Writes, once (a rerun reproduces every byte and never replaces one):
            techqa/human/t6d/out/  the briefing, the two worksheets, the two
                                   empty answer sheets and an index
            techqa/human/t6d/t6d_key.json        the sample: download only after the seal
            techqa/human/t6d/t6d_measures.jsonl  every wrong answer's measures and mode:
                                                 download only after the seal
    The report prints counts and digests only: no question, gold, answer, qid of
    a drawn item, stratum size or class share.

ON THE LAPTOP
    --check-return  the packet in out\\ against its index; your two answer sheets
                    (returned\\): complete and well formed? It compares nothing.
    --seal          records their sha256 (final), before any comparison exists.
    --compare       (D35) after the seal, with the key and the measures file
                    downloaded. Rebuilds the draw from the measures file and the
                    frame's wrong answers from the matcher; then, per arm,
                    design-weighted against Ankur's labels, with a stratified
                    percentile bootstrap (10,000 draws, seed 20260909; a stratum
                    taken whole is held fixed, and every estimate of an arm reads
                    the same draws, as in 23g-2): the class shares (rule and
                    hand), each mode's precision and recall (echo and degenerate
                    scored against X; for locked_in, I, C and X are false
                    positives), kappa (rule's letter vs Ankur's; unweighted on
                    the sheet and design-weighted), every figure beside 23g's
                    fact-QA value. Criterion: locked_in precision (the point
                    estimate) >= the fact-QA value minus 0.10 (LLaDA 0.385, Dream
                    0.407). Information: the same precision without the items
                    that were also on T6c's sheet, and T6e's inputs.
    --retest-sheets (D36) 14 days or more after the seal: 20 items per arm, the
                    first 20 of each sheet by sha256("techqa-T6d-retest:20260909:"
                    + arm + ":" + qid), in that order, renumbered.
    --retest-check, --retest-seal, --retest-compare: the intra-rater kappa, per
                    arm and pooled. No gate; T6e does not wait for it.

A6. Reports print counts, digests and codes. The worksheets show question, gold,
answer and trace, because a person cannot label without them. The key and the
measures file hold qids and codes, no text. t6d_labels.jsonl (written by
--compare) holds Ankur's notes: a data file, not a report.

FILES on the laptop: data\\techqa\\human\\t6d\\ - out\\ (the packet), returned\\
(your filled answer sheets), retest\\, t6d_seals.jsonl, t6d_key.json,
t6d_measures.jsonl, t6d_results.json, t6d_labels.jsonl, t6d_retest_results.json.
Reports: outputs\\stepT6d_<mode>.txt.
"""

import argparse
import hashlib
import importlib.util
import inspect
import io
import json
import os
import re
import sys
import tempfile
import unittest
from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config, data, features, logging_patch, techqa                 # noqa: E402
    from src import gold_match as gm                                               # noqa: E402
    from src import label_failure_mode as lfm                                      # noqa: E402
    from src import techqa_match as tm                                             # noqa: E402
    from src import techqa_pilot as tp                                             # noqa: E402
except ImportError as exc:                                                         # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                                           # pragma: no cover
        pass

# ===========================================================================
# Constants and pins (claude/stepT6-preregistration.md, sections 8, 10.3, 10.6)
# ===========================================================================

STEP = "T6d"
PREREG = "claude/stepT6-preregistration.md, section 10.3 (D34-D36)"
MATCHER_VERSION = "techqa-match/1"
MATCHER_DIGEST = "d83fc7e923164b1b1e91282b4045519114f68234277544e60f4bdb8b496929d6"
ANSWERS_SHA256 = {           # T6b's run, 2026-10-27 (section 8)
    "llada": "924586b33e90858c36b61a1bae9fc0b54dc77fa870924f7430d2271f61d64a39",
    "dream": "d0fc985adb5a3f7836a4d219ec7b1cb7e659cde40bf2e0ed12166d63d9352bad",
}
MANIFEST_SHA256 = {
    "llada": "3ff99d36b20d126e42f58506473ff70c4d27dbce209c9bc11cd90bed9014f659",
    "dream": "921374e56aaec4e7d3fb64e49810e2b46d3024cdbadb192667888d6a2a4c5de5",
}
ARMS = ("llada", "dream")
ARM_NAME = {"llada": "LLaDA", "dream": "Dream"}
MODEL_ID = {"llada": config.MODEL_LLADA, "dream": config.MODEL_DREAM}
LETTERS = ("L", "I", "C", "X")
TYPES = ("term", "number", "code")
ALLOCATION: "OrderedDict[str, int]" = OrderedDict([("L", 30), ("I", 10), ("C", 12), ("X", 8)])
SPARE_TO = ("L", "C")                         # where unused slots go, in this order (D34)
DRAW_SEED = "techqa-T6d:20260909:"
ORDER_SEED = "techqa-T6d-order:20260909:"
RETEST_SEED = "techqa-T6d-retest:20260909:"
RETEST_N = 20
RETEST_MIN_DAYS = 14
SEED = 20260909
DRAWS = 10_000
GATE_RULE = "M3"                              # 18f's adopted matcher, run 2
CUTS = {"llada": dict(s_cut=0.26, c_cut=3.4, e_cut=0.75, r_cut=6),     # Phase F's, certified
        "dream": dict(s_cut=0.63, c_cut=3.0, e_cut=0.75, r_cut=6)}
MODE_LETTER = {"locked_in": "L", "interleaving": "I", "inconsistent": "C", "echo": "X",
               "degenerate": "X", "untestable": "X"}                    # lfm.MODE_TO_LETTER
MODES = ("locked_in", "interleaving", "inconsistent", "echo", "degenerate")   # lfm.MODES
THRESHOLD = {"llada": 0.385, "dream": 0.407}  # D35: 0.485 - 0.10 and 0.507 - 0.10, exact decimals

# 23g's fact-QA values (one annotator; claude/phase-f2-progress.md, 23g-2's result, and
# claude/phase-f2-complete.md). None: not in the hand-off.
FACTQA = {
    "llada": {"frame": 8166, "shares_hand": {"L": 0.298, "I": 0.059, "C": 0.564, "X": 0.078},
              "rule_share_locked_in": 0.180,
              "precision": {"locked_in": (0.485, 0.262, 0.711), "interleaving": (0.503, 0.253, 0.867),
                            "inconsistent": (0.690, 0.548, 0.816), "echo": (0.091, None, None),
                            "degenerate": (None, None, None)},
              "recall": {"locked_in": 0.380, "interleaving": 0.340, "inconsistent": 0.688,
                         "echo": 0.161, "degenerate": None},
              "interleaving_share": {"hand": 0.059, "gate2": 0.040}},
    "dream": {"frame": 8060, "shares_hand": {"L": 0.455, "I": 0.038, "C": 0.461, "X": 0.046},
              "rule_share_locked_in": 0.390,
              "precision": {"locked_in": (0.507, 0.360, 0.654), "interleaving": (0.926, 0.743, 1.000),
                            "inconsistent": (0.559, 0.412, 0.705), "echo": (0.000, None, None),
                            "degenerate": (None, None, None)},
              "recall": {"locked_in": 0.535, "interleaving": 0.708, "inconsistent": 0.582,
                         "echo": 0.000, "degenerate": None},
              "interleaving_share": {"hand": 0.038, "gate2": 0.029}},
}
KAPPA_23D = {"llada": 0.643, "dream": 0.741}   # the definitions' two-person kappa (D36)

# The step scripts this step imports, pinned as shipped (sha256 with CRLF read as LF).
SCRIPTS: "OrderedDict[str, Tuple[str, str, str]]" = OrderedDict([
    ("17a", ("step17a_fullscale_modes.py",
             "7193e6e669045c076124b00a89eefce358d8c8fcdc33df5fa7aab2a1cd3b0ffa",
             "q_overlap and copy_run, for LLaDA")),
    ("17d", ("step17d_dream_labels.py",
             "a3bf22ee45841a9b9ceba491c9cb05e7e629f0d0b5472d7da291e8918a060c56",
             "q_overlap and copy_run, for Dream")),
    ("18f", ("step18f_gold_matcher.py",
             "ba92bf0451b1bacf281eec146e741704e7e8910d16aa888367aa5be577024f6b",
             "gate 2's run-2 rule")),
    ("23g", ("step23g_packet.py",
             "01735e398f44f84067af7e1b135b75a451186b3f16750c7af5410eaf3f2a4e0e",
             "the worksheet and the briefing")),
])
OVERLAP_SCRIPT = {"llada": "17a", "dream": "17d"}
BRIEFING_23G_SHA256 = "d2d98461272c404e72e824b70f1c2d5d4be0da71afd32c7383035764d50dfb86"

# The certified code the rule runs on, object by object: sha256 of inspect.getsource
# (line endings as Python reads them, so a CRLF copy gives the same digest). Taken from
# the src modules received 2026-10-25 (T6.zip), the modules 23g and 23h ran on.
OBJECTS: "OrderedDict[Tuple[str, str], str]" = OrderedDict([
    (("label_failure_mode", "validate_row"), "a104f6b707eee52f3c50b941fffa9a0d7d2395843091921a74f3df4e8c69dd71"),
    (("label_failure_mode", "_measurable"), "4c601c6b8b7874ad726d0963e659550fe0df567b4df82b65eb3d6fe71defc162"),
    (("label_failure_mode", "upstream"), "a0e8acdc5b3e5d1e6e561c777bc332c3ce242a943178ae77bbd6741b55e1771f"),
    (("label_failure_mode", "cut_verdict"), "b3db167394f75c50109d74b398a542661d24f8a9d7594b2afcbf246cb59c606d"),
    (("label_failure_mode", "classify_with"), "a8c6d4d7ad7f42591801bda8295d50a8353ff61dd5e917982e1bd6f006fb2e49"),
    (("label_failure_mode", "classify"), "dd937fe537549bfd9a99b18b660d5fe12919644f211f9ba9f2a63a70b260087e"),
    (("label_failure_mode", "classify_calibrated"), "78892600f5ccc03b8d6a99a5cbe1407d096bfb0dd9de48feda571e2b9fc2395b"),
    (("label_failure_mode", "int_untested"), "c4e742a85d830c6ddb2c5494c2f813c61078bf00456b54a5fb09101765bad438"),
    (("gold_match", "normalise"), "21fd2b479a24c57250a5232b3124b6a21e981cdb5c08a9d95d091a2949326c06"),
    (("gold_match", "_passes_m0_floor"), "3932c9231033dddf037aef93261baf5baba80079c108adeb9df0c2bdbc4f6bc4"),
    (("gold_match", "_is_number"), "00f325615689665d3acf2fcbae7ab1b6d0a99f6bf6fa824b5b1303baf6d1698f"),
    (("gold_match", "_content_words"), "d5c660c4b0c01d6143c38729a734c8e23905b9945e812af05c0727cac59f3669"),
    (("gold_match", "core_alias"), "673f41f49533873e155affc72d56f7a0253695c765cc825671859181655d20e4"),
    (("gold_match", "targets"), "b9a115c190d85639bae8e04353fd7c97abbe7985e95c9762df17a3835215b759"),
    (("gold_match", "_compile"), "5c2e20c9978a732f32534e2a694d58dcec48d84f01ce0ddefdaeab83495fdcd1"),
    (("gold_match", "first_round"), "34f742a03199b35058bab841241b030c28ca7a0a251766adba3ce219bbb2af9a"),
    (("gold_match", "clean_answer"), "56b58980d0cc74bb992286fe304dfb4b693f3799a525c53be5947426a05077b0"),
    (("gold_match", "final_answer"), "9b1135eff49a4e4757bea80380e265a4f637775efda192d58ed2a2b5a5c7ff35"),
    (("gold_match", "answer_matches"), "11d5b1a20732591618f71c962a282db2354fa960e7ea6ea3438d0c81def3bc4f"),
    (("gold_match", "shadow_texts"), "0507c02cb1ae98d332c65b64d4c95c2c385815801bfe8af5642131e004bdd21d"),
    (("features", "top_by_entropy"), "ed8a17bb3df46cb66f1505325e0f2172a72fb2122273eef58e51ecf387734b73"),
    (("features", "label_measures"), "0757bc825c65d088b7011fcd5cb4a9777d8d19b649de7941954c9fabaa7c610a"),
    (("logging_patch", "Trajectory.revealed_at"), "6ed8bf21f6383bfd1ad3875cecffdfd3b3c14977576c8fd1fae19bd4031da2a4"),
    (("logging_patch", "Trajectory.reconstruct_final"), "0a9b416591a40ca913632361ee076edd81f2d40e2d6ed01c94dd4ce19dcfbe49"),
    (("logging_patch", "Trajectory.load"), "74ab125af52571a49c6eb806f9d5679a36de5e13107f30431fd8c455d22f449b"),
])
GM_STOP_SHA256 = "4f13f6c47c35ef539a22711166afda5f986024fc76db583545fec37d4b769771"   # sorted, joined by " "

T5C_FORMAT = "techqa-t5c-items/1"
ANSWERS_FORMAT = "techqa-t6b-answers/1"
MANIFEST_FORMAT = "techqa-t6b-manifest/1"
T6C_RESULTS_FORMAT = "techqa-t6c-results/1"
T6C_KEY_FORMAT = "techqa-t6c-key/1"
KEY_FORMAT = "techqa-t6d-key/1"
MEASURES_FORMAT = "techqa-t6d-measures/1"
SEAL_FORMAT = "techqa-t6d-seal/1"
RESULTS_FORMAT = "techqa-t6d-results/1"
LABELS_FORMAT = "techqa-t6d-labels/1"
RETEST_RESULTS_FORMAT = "techqa-t6d-retest-results/1"

WHO = "ankur"
BRIEFING = "T6d_briefing.txt"
INDEX = "T6d_packet_index.txt"
SHEETS: "OrderedDict[str, dict]" = OrderedDict([
    ("A", {"arm": "llada", "file": "T6d_sheet_A_llada.txt", "answers": "T6d_answers_A_llada.txt",
           "sheet_id": "T6d-A-llada"}),
    ("B", {"arm": "dream", "file": "T6d_sheet_B_dream.txt", "answers": "T6d_answers_B_dream.txt",
           "sheet_id": "T6d-B-dream"}),
])
RETEST_SHEETS: "OrderedDict[str, dict]" = OrderedDict([
    ("RA", {"arm": "llada", "of": "A", "file": "T6d_retest_A_llada.txt",
            "answers": "T6d_retest_answers_A_llada.txt", "sheet_id": "T6d-RA-llada"}),
    ("RB", {"arm": "dream", "of": "B", "file": "T6d_retest_B_dream.txt",
            "answers": "T6d_retest_answers_B_dream.txt", "sheet_id": "T6d-RB-dream"}),
])
CODE_OF = {s["arm"]: code for code, s in SHEETS.items()}
DOMAIN_SHOWN = {techqa.DATASET_PREFIX + d: {"cs": "computer science", "maths": "mathematics"}.get(d, d)
                for d in techqa.DOMAINS}                                  # T5's words
LAST_HEAD_T6D = "  LAST THREE ROUNDS   again, one line each"             # 23g's, without "(for mark F)"
FORBIDDEN = ("locked_in", "stable_top3", "cands_top3", "q_overlap", "copy_run", "gold_ever",
             "gold_testable", "gold_round", "n_content", "int_untested", "lenient_correct")
CHECKS = ("file", "path", "read", "question", "seed", "model", "decoder", "shape",
          "reconstruct", "answer", "content")
ITEM_HEAD_RE = re.compile(r"^  ITEM (\d{3}) / (\d{3})")


# ===========================================================================
# Small helpers
# ===========================================================================

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> Optional[str]:
    return sha256_bytes(Path(path).read_bytes()) if Path(path).is_file() else None


def content_sha(path: Path) -> Optional[str]:
    """sha256 of a script with CRLF read as LF; None if the file is missing."""
    path = Path(path)
    return sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n")) if path.is_file() else None


def rank_key(seed: str, arm: str, qid: str) -> str:
    return sha256_bytes((seed + arm + ":" + qid).encode("utf-8"))


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def jsonl_bytes(rows: Sequence[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def read_jsonl(data: bytes) -> List[dict]:
    return [json.loads(ln) for ln in data.decode("utf-8").splitlines() if ln.strip()]


def write_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# The clock, a list so that the tests can move it (the retest's 14 days).
_clock: List[Callable[[], datetime]] = [lambda: datetime.now().astimezone()]


def now() -> datetime:
    return _clock[0]()


def now_iso() -> str:
    return now().isoformat(timespec="seconds")


def r6(x) -> Optional[float]:
    return None if x is None or not np.isfinite(x) else round(float(x), 6)


def fmt(x, nd: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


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
    say(f"  TRIAGE - TechQA - step T6d: {title}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if not QUIET[0]:
        print(f"\nSaved to {path}")


def on_modal() -> bool:
    return str(config.REPO_ROOT) == "/root/triage" or "MODAL_TASK_ID" in os.environ


# ===========================================================================
# Paths, pins, the design
# ===========================================================================

@dataclass
class Paths:
    data_dir: Path = field(default_factory=lambda: config.DATA_DIR)
    out_dir: Path = field(default_factory=lambda: config.OUT_DIR)
    scripts_dir: Path = field(default_factory=lambda: REPO_ROOT / "scripts")
    batch: Optional[Path] = None                 # default: the split t4_batch1

    @property
    def techqa_dir(self) -> Path:
        return Path(self.data_dir) / "techqa"

    @property
    def t6d(self) -> Path:
        return self.techqa_dir / "human" / "t6d"

    @property
    def outbox(self) -> Path:
        return self.t6d / "out"

    @property
    def returned(self) -> Path:
        return self.t6d / "returned"

    @property
    def retest_dir(self) -> Path:
        return self.t6d / "retest"

    @property
    def key(self) -> Path:
        return self.t6d / "t6d_key.json"

    @property
    def measures(self) -> Path:
        return self.t6d / "t6d_measures.jsonl"

    @property
    def seals(self) -> Path:
        return self.t6d / "t6d_seals.jsonl"

    @property
    def results(self) -> Path:
        return self.t6d / "t6d_results.json"

    @property
    def labels(self) -> Path:
        return self.t6d / "t6d_labels.jsonl"

    @property
    def retest_results(self) -> Path:
        return self.t6d / "t6d_retest_results.json"

    @property
    def t5c_items(self) -> Path:
        return self.techqa_dir / "checks" / "t5c_items.jsonl"

    @property
    def t5c_manifest(self) -> Path:
        return self.techqa_dir / "checks" / "t5c.sha256"

    @property
    def t6c_results(self) -> Path:
        return self.techqa_dir / "human" / "t6c" / "t6c_results.json"

    @property
    def t6c_key(self) -> Path:
        return self.techqa_dir / "human" / "t6c" / "t6c_key.json"

    def answers(self, arm: str) -> Path:
        return self.techqa_dir / "t6" / f"t6b_answers_{arm}.jsonl"

    def manifest(self, arm: str) -> Path:
        return self.techqa_dir / "t6" / f"t6b_manifest_{arm}.json"

    def batch_path(self) -> Path:
        return Path(self.batch) if self.batch else tp.batch_path()

    def script(self, tag: str) -> Path:
        return Path(self.scripts_dir) / SCRIPTS[tag][0]

    def report(self, name: str) -> Path:
        return Path(self.out_dir) / name

    def rel(self, path: Path) -> str:
        """A path as the Volume (or the laptop's data folder) names it."""
        return Path(path).relative_to(self.data_dir).as_posix()


@dataclass
class Pins:
    batch: Optional[str] = tp.BATCH_SHA256
    s1: Optional[str] = tp.S1_SHA256
    answers: Optional[Dict[str, str]] = field(default_factory=lambda: dict(ANSWERS_SHA256))
    manifests: Optional[Dict[str, str]] = field(default_factory=lambda: dict(MANIFEST_SHA256))
    matcher: Optional[str] = MATCHER_DIGEST
    scripts: Optional[Dict[str, str]] = field(
        default_factory=lambda: {tag: v[1] for tag, v in SCRIPTS.items()})
    objects: bool = True
    briefing: Optional[str] = None               # filled below (T6D_BRIEFING_SHA256)


@dataclass
class Design:
    alloc: "OrderedDict[str, int]" = field(default_factory=lambda: OrderedDict(ALLOCATION))
    retest_n: int = RETEST_N
    draws: int = DRAWS

    @property
    def per_arm(self) -> int:
        return sum(self.alloc.values())


# ===========================================================================
# LOCK 1 - the code
# ===========================================================================

_IMPORTED: Dict[str, object] = {}


def load_script(path: Path, tag: str):
    """Import a step script as a module - never run it - once per file and
    content. sys.path is restored afterwards: every step script inserts its own
    repo root."""
    key = f"{tag}:{Path(path).resolve()}:{content_sha(path)}"
    if key in _IMPORTED:
        return _IMPORTED[key]
    name = f"_stepT6d_{tag}_{len(_IMPORTED)}"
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


def object_digest(obj) -> Optional[str]:
    try:
        return sha256_bytes(inspect.getsource(obj).encode("utf-8"))
    except (OSError, TypeError):
        return None


_MODULES = {"label_failure_mode": lfm, "gold_match": gm, "features": features,
            "logging_patch": logging_patch}


def rule_problems(objects: "OrderedDict[Tuple[str, str], str]" = OBJECTS) -> List[str]:
    """What differs from the certified rule: the objects, the cuts, the mode
    letters and gate 2's constants. Empty when the rule is the certified one."""
    bad = []
    for (mod, name), want in objects.items():
        obj = _MODULES[mod]
        for part in name.split("."):
            obj = getattr(obj, part, None)
        if obj is None or object_digest(obj) != want:
            bad.append(f"src/{mod}.py: {name} is not the certified code")
    if lfm.CUTS != CUTS:
        bad.append("label_failure_mode.CUTS are not Phase F's")
    if tuple(lfm.MODES) != MODES or dict(lfm.MODE_TO_LETTER) != MODE_LETTER:
        bad.append("label_failure_mode.MODES or MODE_TO_LETTER changed")
    if tuple(lfm.REQUIRED) != ("stable_top3", "cands_top3", "q_overlap", "copy_run",
                               "truncated", "gold_ever", "gold_testable"):
        bad.append("label_failure_mode.REQUIRED changed")
    gate = (tuple(gm.RULES), gm.MIN_GOLD_CHARS, gm.MIN_NUMBER_DIGITS, sorted(gm.STOP_GOLDS),
            gm.CORE_SPLIT_RE.pattern, gm.SPECIAL_RE.pattern, gm.PUNCT_RE.pattern,
            gm.ARTICLE_RE.pattern, gm.ARTICLE_RE.flags & re.IGNORECASE,
            sha256_bytes(" ".join(sorted(gm.STOP)).encode("utf-8")))
    want_gate = (("M0", "M1", "M2", "M3"), 4, 3,
                 ["all", "both", "false", "no", "none", "true", "yes"], "[,(;]",
                 r"<\|[^|]*\|>", r"[^\w\s]", r"\b(a|an|the)\b", re.IGNORECASE, GM_STOP_SHA256)
    if gate != want_gate:
        bad.append("gold_match's constants (rules, floors, stop lists, patterns) changed")
    return bad


@dataclass
class Code:
    m17: Dict[str, object]                    # arm -> 17a / 17d module
    m18f: object
    m23g: object
    lines: List[str]


def load_code(paths: Paths, pins: Pins) -> Code:
    if tm.VERSION != MATCHER_VERSION or (
            pins.matcher is not None and tm.code_digest_of(Path(tm.__file__).read_bytes()) != pins.matcher):
        raise Stop(f"src\\techqa_match.py is not the frozen {MATCHER_VERSION} "
                   f"({MATCHER_DIGEST[:16]}...); T6d needs the matcher T6c certified")
    lines = [f"    matcher {MATCHER_VERSION}: frozen (code digest {MATCHER_DIGEST[:16]}...)"]
    if pins.objects:
        bad = rule_problems()
        if bad:
            raise Stop("the rule is not the certified one: " + "; ".join(bad[:4])
                       + ". Send src\\label_failure_mode.py, src\\gold_match.py, src\\features.py "
                         "and src\\logging_patch.py to Claude")
    n_obj = Counter(mod for mod, _ in OBJECTS)
    lines.append(f"    the rule: label_failure_mode {n_obj['label_failure_mode']} objects, gold_match "
                 f"{n_obj['gold_match']}, features {n_obj['features']}, logging_patch "
                 f"{n_obj['logging_patch']} = the certified code"
                 + ("" if pins.objects else " (NOT CHECKED: test pins)"))
    lines.append("    cuts = Phase F's: " + "; ".join(
        f"{arm} s {c['s_cut']}, c {c['c_cut']}, e {c['e_cut']}, r {c['r_cut']}" for arm, c in CUTS.items()))
    mods = {}
    for tag, (name, pin, what) in SCRIPTS.items():
        path = paths.script(tag)
        got = content_sha(path)
        if got is None:
            raise Stop(f"scripts\\{name} is missing; it must be the file sent to Claude on 2026-10-29")
        want = None if pins.scripts is None else pins.scripts.get(tag)
        if want is not None and got != want:
            raise Stop(f"scripts\\{name} has sha256 {got[:16]}..., not the shipped {want[:16]}... "
                       f"(CRLF read as LF); T6d imports it, so it must be the shipped file")
        mods[tag] = load_script(path, tag)
        lines.append(f"    {name:30} {got[:16]}... = its pin ({what})")
    m23g = mods["23g"]
    if sha256_bytes(m23g.BRIEFING.encode("utf-8")) != BRIEFING_23G_SHA256 and pins.scripts is not None:
        raise Stop("step23g_packet.py's briefing is not 23g's (d2d98461...)")
    for tag in ("17a", "17d"):
        for fn in ("question_overlap", "max_copied_run"):
            if not callable(getattr(mods[tag], fn, None)):
                raise Stop(f"{SCRIPTS[tag][0]} has no {fn}()")
    for fn in ("gold_all_rules", "held_and_dropped"):
        if not callable(getattr(mods["18f"], fn, None)):
            raise Stop(f"{SCRIPTS['18f'][0]} has no {fn}()")
    for arm in ARMS:
        if tuple(m23g.DEFS_TRANSCRIBED.get(arm, ())) == ():
            raise Stop("step23g_packet.py has no 23d definition block for " + arm)
    return Code({arm: mods[OVERLAP_SCRIPT[arm]] for arm in ARMS}, mods["18f"], m23g, lines)


# ===========================================================================
# LOCK 2 - the inputs: S1, the frame, T6c's certification, T6b's files
# ===========================================================================

@dataclass
class Inputs:
    items: Dict[str, dict]                            # S1 items by qid
    records: Dict[str, "data.QARecord"]               # the pipeline's record of each
    frame: List[str]                                  # sorted qids (D31)
    answers: Dict[str, Dict[str, dict]]               # arm -> qid -> T6b's answers row
    manifests: Dict[str, Dict[str, dict]]             # arm -> qid -> T6b's manifest row (build only)
    verdicts: Dict[str, Dict[str, "tm.Verdict"]]      # arm -> qid -> verdict (frame only)
    wrong: Dict[str, List[str]]                       # arm -> sorted qids the matcher calls wrong
    t6c: dict                                         # T6c's results
    shas: "OrderedDict[str, str]"


def download_hint(path: Path, rel: str) -> str:
    folder = str(Path("data") / Path(rel).parent).replace("/", "\\")
    return (f"{path.name} is missing. Download it into {folder} (create the folder first: "
            f"New-Item -ItemType Directory -Force {folder}): modal volume get --force "
            f"triage-data {rel} {folder}\\")


def upload_hint(local: str, rel: str) -> str:
    return f"modal volume put --force triage-data {local} {rel}"


def read_frame(paths: Paths, s1: Sequence[str]) -> Tuple[List[str], str]:
    """The frame from T5c's items file, after its manifest; and the file's sha256."""
    if not paths.t5c_items.exists() or not paths.t5c_manifest.exists():
        raise Stop(f"{paths.t5c_items.name} or {paths.t5c_manifest.name} is missing. On the laptop: "
                   f"run stepT5c_score.py --score first. For the Modal build, upload both: "
                   + upload_hint("data\\techqa\\checks\\t5c_items.jsonl", "techqa/checks/t5c_items.jsonl")
                   + " ; " + upload_hint("data\\techqa\\checks\\t5c.sha256", "techqa/checks/t5c.sha256"))
    sha = file_sha(paths.t5c_items)
    if paths.t5c_manifest.read_text(encoding="utf-8").split()[:1] != [sha]:
        raise Stop(f"{paths.t5c_items.name} does not match its manifest {paths.t5c_manifest.name}")
    rows = read_jsonl(paths.t5c_items.read_bytes())
    if not rows or rows[0].get("kind") != "header" or rows[0].get("format") != T5C_FORMAT:
        raise Stop(f"{paths.t5c_items.name} is not T5c's items file ({T5C_FORMAT})")
    body = rows[1:]
    if sorted(r["qid"] for r in body if r.get("s1")) != sorted(s1):
        raise Stop(f"the S1 rows of {paths.t5c_items.name} are not the S1 items")
    if any(r.get("status") not in ("valid", "invalid") for r in body):
        raise Stop(f"{paths.t5c_items.name}: an item has no status")
    return sorted(r["qid"] for r in body if r.get("s1") and r["status"] == "valid"), sha


def read_answers(paths: Paths, arm: str, s1: Sequence[str], pin: Optional[str]) -> Tuple[Dict[str, dict], str]:
    path = paths.answers(arm)
    if not path.exists():
        raise Stop(download_hint(path, f"techqa/t6/{path.name}"))
    raw = path.read_bytes()
    sha = sha256_bytes(raw)
    if pin is not None and sha != pin:
        raise Stop(f"{path.name} has sha256 {sha[:16]}..., not the sealed {pin[:16]}... of T6b's run")
    rows = read_jsonl(raw)
    head, body = (rows[0], rows[1:]) if rows else ({}, [])
    if head.get("format") != ANSWERS_FORMAT or head.get("arm") != arm or head.get("n") != len(body):
        raise Stop(f"{path.name} is not T6b's answers file for {arm}")
    if [r["qid"] for r in body] != sorted(s1) or any(r.get("arm") != arm for r in body):
        raise Stop(f"{path.name} does not hold one answer per S1 item, in order")
    return {r["qid"]: r for r in body}, sha


def read_manifest(paths: Paths, arm: str, s1: Sequence[str], pin: Optional[str]) -> Tuple[Dict[str, dict], str]:
    path = paths.manifest(arm)
    if not path.exists():
        raise Stop(f"{path.name} is missing from techqa/t6/ on the data Volume (T6b writes it)")
    raw = path.read_bytes()
    sha = sha256_bytes(raw)
    if pin is not None and sha != pin:
        raise Stop(f"{path.name} has sha256 {sha[:16]}..., not the sealed {pin[:16]}... of T6b's run")
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("format") != MANIFEST_FORMAT or doc.get("arm") != arm:
        raise Stop(f"{path.name} is not T6b's manifest for {arm}")
    rows = doc.get("items") or []
    if [r.get("qid") for r in rows] != sorted(s1):
        raise Stop(f"{path.name} does not list one trajectory per S1 item, in order")
    return {r["qid"]: r for r in rows}, sha


def read_t6c(paths: Paths, shas: "OrderedDict[str, str]", frame: Sequence[str],
             verdicts: Dict[str, Dict[str, "tm.Verdict"]]) -> Tuple[dict, str]:
    """T6c's results: the matcher certified in both arms, on this frame and these
    answers, with the same verdict counts as recomputed here."""
    path = paths.t6c_results
    if not path.exists():
        raise Stop(f"{path.name} is missing. T6d needs T6c's certification. For the Modal build, "
                   f"upload it: " + upload_hint("data\\techqa\\human\\t6c\\t6c_results.json",
                                                "techqa/human/t6c/t6c_results.json"))
    raw = path.read_bytes()
    res = json.loads(raw.decode("utf-8"))
    if res.get("format") != T6C_RESULTS_FORMAT:
        raise Stop(f"{path.name} is not T6c's results file ({T6C_RESULTS_FORMAT})")
    if (res.get("matcher") or {}).get("code_digest") != MATCHER_DIGEST:
        raise Stop(f"{path.name} certifies another matcher version; T6d's pins are {MATCHER_VERSION}'s")
    inputs = res.get("inputs") or {}
    for name in ("t4_batch1.jsonl", "t5c_items.jsonl", "frame qids") + tuple(
            f"t6b_answers_{a}.jsonl" for a in ARMS):
        if inputs.get(name) != shas.get(name):
            raise Stop(f"T6c ran on another {name} than the one here (T6c {str(inputs.get(name))[:16]}..., "
                       f"here {str(shas.get(name))[:16]}...)")
    for arm in ARMS:
        a = (res.get("arms") or {}).get(arm)
        if not a:
            raise Stop(f"{path.name} has no result for {arm}")
        if a.get("passed") is not True:
            raise Stop(f"T6c did not certify the matcher for {arm} ({a.get('result')}). T6d waits for "
                       f"a certified version (D33); send the T6c report to Claude")
        if a.get("frame") != len(frame):
            raise Stop(f"T6c's frame for {arm} is {a.get('frame')} items, here {len(frame)}")
        got = Counter((v.rule, "correct" if v.correct else "wrong") for v in verdicts[arm].values())
        for t in TYPES:
            for verdict in ("correct", "wrong"):
                n = ((a.get("strata") or {}).get(f"{t}/{verdict}") or {}).get("N")
                if n != got[(t, verdict)]:
                    raise Stop(f"the matcher's {t}/{verdict} verdicts for {arm} are {got[(t, verdict)]} "
                               f"here, {n} in T6c's results")
    if res.get("certified") is not True:
        raise Stop(f"{path.name} does not say certified")
    return res, sha256_bytes(raw)


def load_inputs(paths: Paths, pins: Pins, need_manifests: bool) -> Inputs:
    try:
        s1_items = tp.load_s1(paths.batch_path(), pins.batch, pins.s1)
    except FileNotFoundError as exc:
        raise Stop(f"the batch is missing: {exc}")
    except tp.PinError as exc:
        raise Stop(f"S1: {exc}")
    items = {it["qid"]: it for it in s1_items}
    s1 = sorted(items)
    records = {}
    for q, it in items.items():
        rec = data._norm_techqa(it)
        rec.split = tp.SPLIT
        records[q] = rec
    frame, t5c_sha = read_frame(paths, s1)
    if not frame:
        raise Stop("the frame is empty: T5 left no S1 item valid")
    shas: "OrderedDict[str, str]" = OrderedDict()
    shas["t4_batch1.jsonl"] = file_sha(paths.batch_path())
    shas["S1 qids"] = tp.qids_digest(s1)
    shas["t5c_items.jsonl"] = t5c_sha
    shas["frame qids"] = tp.qids_digest(frame)
    answers, manifests, verdicts, wrong = {}, {}, {}, {}
    for arm in ARMS:
        answers[arm], shas[f"t6b_answers_{arm}.jsonl"] = read_answers(
            paths, arm, s1, None if pins.answers is None else pins.answers[arm])
        if need_manifests:
            manifests[arm], shas[f"t6b_manifest_{arm}.json"] = read_manifest(
                paths, arm, s1, None if pins.manifests is None else pins.manifests[arm])
        verdicts[arm] = {q: tm.match(items[q], answers[arm][q]["answer"]) for q in frame}
        wrong[arm] = sorted(q for q, v in verdicts[arm].items() if not v.correct)
    shas["matcher code digest"] = MATCHER_DIGEST
    t6c, shas["t6c_results.json"] = read_t6c(paths, shas, frame, verdicts)
    return Inputs(items, records, frame, answers, manifests, verdicts, wrong, t6c, shas)


# ===========================================================================
# LOCK 3 and the rule - every wrong answer (the build)
# ===========================================================================

def model_matches(model_id: str, arm: str) -> bool:
    want = MODEL_ID[arm]
    return model_id == want or want.split("/")[-1] in str(model_id)


def decoder_ok(traj, arm: str) -> bool:
    want_block = config.BLOCK_LENGTH if arm == "llada" else config.GEN_LENGTH
    return ((int(traj.gen_length), int(traj.steps), int(traj.block_length), float(traj.temperature))
            == (config.GEN_LENGTH, config.DENOISING_STEPS, want_block, 0.0))


@dataclass
class Measured:
    rows: Dict[str, "OrderedDict"]                    # qid -> the measures file's row
    texts: Dict[str, List[str]]                       # qid -> shadow texts (drawn items render from them)
    fails: Dict[str, List[str]]                       # check -> qids


def measure_arm(arm: str, inp: Inputs, paths: Paths, code: Code, tok) -> Measured:
    """LOCK 3 and the rule, for every wrong answer of one arm."""
    rows: Dict[str, OrderedDict] = {}
    texts: Dict[str, List[str]] = {}
    fails: Dict[str, List[str]] = {c: [] for c in CHECKS}
    shape = (config.DENOISING_STEPS, config.GEN_LENGTH)
    for q in inp.wrong[arm]:
        it, rec, man, ans = inp.items[q], inp.records[q], inp.manifests[arm][q], inp.answers[arm][q]
        dataset = tp.dataset_of(it)
        want_rel = tp.traj_path(arm, it).relative_to(config.DATA_DIR).as_posix()
        path = Path(paths.data_dir) / str(man.get("file", ""))
        if man.get("file") != want_rel:
            fails["path"].append(q)
        if not path.is_file() or sha256_bytes(path.read_bytes()) != man.get("npz_sha256"):
            fails["file"].append(q)
            continue
        try:
            traj = logging_patch.Trajectory.load(path)
        except Exception:
            fails["read"].append(q)
            continue
        if (traj.question != rec.question or traj.question_id != q
                or man.get("question_sha256") != tp.question_sha256(rec.question)):
            fails["question"].append(q)
        if not (int(traj.seed) == tp.seed_for(q) == int(man.get("seed", -1))):
            fails["seed"].append(q)
        if not model_matches(traj.model_id, arm):
            fails["model"].append(q)
        if not decoder_ok(traj, arm):
            fails["decoder"].append(q)
        arrays = (traj.pred_ids, traj.pred_probs, traj.entropy, traj.mask_state)
        if any(tuple(a.shape) != shape for a in arrays) or tuple(traj.final_ids.shape) != shape[1:]:
            fails["shape"].append(q)
            continue
        if not np.array_equal(traj.reconstruct_final(), traj.final_ids):
            fails["reconstruct"].append(q)
        answer = ans["answer"]
        if gm.final_answer(traj.final_ids, tok) != answer:
            fails["answer"].append(q)
        lab = features.label_measures(traj)
        n_content = int(lab.get("n_content", 0))
        if n_content != ans.get("n_content") or bool(lab.get("truncated", False)) != ans.get("truncated"):
            fails["content"].append(q)
        v = inp.verdicts[arm][q]
        row = OrderedDict([("arm", arm), ("qid", q), ("dataset", dataset), ("type", v.rule),
                           ("reason", v.reason), ("n_content", n_content), ("empty", not lab),
                           ("answer_blank", answer == "")])
        if not lab:
            for k in ("stable_top3", "cands_top3", "truncated", "q_overlap", "copy_run",
                      "gold_testable", "gold_ever", "gold_round", "lenient_correct", "mode", "letter"):
                row[k] = None
            rows[q] = row
            continue
        shadow = gm.shadow_texts(traj.pred_ids, int(traj.eos_id), int(traj.mask_id), tok)
        entry = code.m18f.gold_all_rules(shadow, answer, list(rec.gold_answers))[GATE_RULE]
        measures = {"stable_top3": float(lab["stable_top3"]), "cands_top3": float(lab["cands_top3"]),
                    "truncated": bool(lab["truncated"]),
                    "q_overlap": float(code.m17[arm].question_overlap(answer, rec.question)),
                    "copy_run": int(code.m17[arm].max_copied_run(answer, rec.question)),
                    "gold_testable": bool(entry[1]),
                    "gold_ever": bool(code.m18f.held_and_dropped(entry))}
        mode = lfm.classify_calibrated(measures, arm, dataset, allow_uncalibrated=True)
        row.update(measures)
        row["gold_round"] = int(entry[0])
        row["lenient_correct"] = bool(entry[2])
        row["mode"] = mode
        row["letter"] = MODE_LETTER.get(mode)                      # None for "unknown"
        rows[q] = row
        texts[q] = list(shadow)
    return Measured(rows, texts, {c: qs for c, qs in fails.items()})


# ===========================================================================
# The draw (D34)
# ===========================================================================

def allocate(sizes: Dict[str, int], alloc: "OrderedDict[str, int]" = ALLOCATION
             ) -> Tuple["OrderedDict[str, int]", int]:
    """k_h per stratum: a smaller stratum whole; the unused slots to L, then C.
    Returns (k, the slots no stratum could take)."""
    k = OrderedDict((h, min(a, int(sizes.get(h, 0)))) for h, a in alloc.items())
    spare = sum(alloc.values()) - sum(k.values())
    for h in SPARE_TO:
        give = min(spare, int(sizes.get(h, 0)) - k[h])
        if give > 0:
            k[h] += give
            spare -= give
    return k, spare


@dataclass
class Sample:
    items: List["OrderedDict"]                        # sheet A then B, each in sheet order
    strata: Dict[str, "OrderedDict[str, OrderedDict]"]   # arm -> letter -> N, k
    counts: Dict[str, "OrderedDict[str, int]"]        # arm -> wrong, empty, unknown, measured
    unused: Dict[str, int]


def draw(rows: Dict[str, Dict[str, dict]], design: Design) -> Sample:
    """`rows`: arm -> qid -> a measures row (every wrong answer of the frame)."""
    items: List[OrderedDict] = []
    strata, counts, unused = {}, {}, {}
    for arm in ARMS:
        arm_rows = rows[arm]
        members = OrderedDict((h, sorted(q for q, r in arm_rows.items() if r.get("letter") == h))
                              for h in LETTERS)
        counts[arm] = OrderedDict([
            ("wrong", len(arm_rows)),
            ("empty", sum(1 for r in arm_rows.values() if r["empty"])),
            ("unknown", sum(1 for r in arm_rows.values() if not r["empty"] and r.get("letter") is None)),
            ("measured", sum(len(v) for v in members.values()))])
        k, left = allocate({h: len(v) for h, v in members.items()}, design.alloc)
        unused[arm] = left
        strata[arm] = OrderedDict()
        picked = []
        for h, qs in members.items():
            take = sorted(qs, key=lambda q: rank_key(DRAW_SEED, arm, q))[:k[h]]
            strata[arm][h] = OrderedDict([("N", len(qs)), ("k", len(take))])
            picked += [(q, h) for q in take]
        picked.sort(key=lambda x: rank_key(ORDER_SEED, arm, x[0]))
        for n, (q, h) in enumerate(picked, 1):
            s = strata[arm][h]
            items.append(OrderedDict([
                ("sheet", CODE_OF[arm]), ("n", f"{n:03d}"), ("arm", arm), ("qid", q),
                ("dataset", arm_rows[q]["dataset"]), ("stratum", h), ("mode", arm_rows[q]["mode"]),
                ("N", s["N"]), ("k", s["k"]), ("weight", s["N"] / s["k"])]))
    return Sample(items, strata, counts, unused)


def retest_items(key_items: Sequence[dict], arm: str, n: int) -> List[dict]:
    """D36: the first n of an arm's sheet by the retest hash, in that order."""
    mine = [r for r in key_items if r["arm"] == arm]
    return sorted(mine, key=lambda r: rank_key(RETEST_SEED, arm, r["qid"]))[:n]


# ===========================================================================
# The texts: briefing, worksheets, answer sheets, index
# ===========================================================================

NEW_TOP = """\
TRIAGE - step T6d: briefing
===========================

Please read this page once before you start, and keep it open while you
label.

WHAT YOU WILL LABEL
-------------------
Two worksheets with {n} items each:

    sheet A   T6d_sheet_A_llada.txt   answers by one model (LLaDA)
    sheet B   T6d_sheet_B_dream.txt   answers by another (Dream)

Every item is a question the model answered WRONGLY according to an
automatic string check, which is sometimes mistaken. For each item you
choose ONE label: L, I, C or X. The four labels are defined at the top
of each worksheet, in the same words as in the previous round. Use each
sheet's own definitions.

There is no score for you and no answer you are expected to find. Label
what you see.

"""

NEW_TAIL = """\
RULES
-----
1. Work alone. Do not discuss any item or label with anyone until both
   answer sheets are sealed. If something is unclear, decide yourself and
   write the doubt in the note.
2. Use no AI assistant, no search engine and no other file than this
   briefing, the two worksheets and your two answer sheets. The key and
   the measures file are not on the laptop until after the seal; do not
   fetch them before.
3. Sheet A first, then sheet B. Each sheet takes about 1-1.5 hours.
   Breaks, and several sittings per sheet, are fine.
4. Every item gets exactly one letter. If you cannot decide, choose the
   most likely letter and write why in the note.
5. A sheet you have sealed is final.
6. Twenty items of each sheet come back once more, at least 14 days after
   the seal (the retest). Until the retest is sealed, do not open your
   sealed answer sheets, t6d_key.json, t6d_measures.jsonl or
   t6d_labels.jsonl. The compare report names no item; reading it is
   fine.

HOW TO ANSWER
-------------
Write your answers into your own two answer sheets, never into the
worksheets:

    T6d_answers_A_llada.txt   for sheet A
    T6d_answers_B_dream.txt   for sheet B

Open them in a plain text editor (Notepad is fine). Each item has one
line:

    007 [ ]  note:

Put one letter inside the [ ]. For example

    007 [C]  note: three different cities, none of them held

Do not rename the files and do not change any other line. Save the
filled copies in the folder returned (next to out), under the same
names. When both sheets are done, run --check-return, then --seal.
"""

HOW_TO_READ = "HOW TO READ AN ITEM\n"


def briefing_parts(m23g) -> Tuple[str, str]:
    """23g's text that T6d's briefing keeps verbatim: how to read an item (with
    the marker) and 23d's order to decide in."""
    head = m23g._BRIEFING_HEAD.replace("[NL]", m23g.NEWLINE_SHOWN)
    i = head.index(HOW_TO_READ)
    return head[i:], m23g.ORDER_23D


def briefing_text(m23g, n_items: int) -> str:
    how_to_read, order = briefing_parts(m23g)
    return NEW_TOP.format(n=n_items) + how_to_read + order + NEW_TAIL


T6D_BRIEFING_SHA256 = "aaaaa504719e6a9ffff0e040e6ba54f025c9c3213eb23fac1dfd14742dcdcc5b"


@contextmanager
def t6d_display(m23g):
    """23g's render_item, with T6d's two display changes: the domain in the item
    head and the last-three-rounds heading without "(for mark F)"."""
    saved = (m23g.DS_NAME, m23g.LAST_HEAD)
    m23g.DS_NAME = dict(saved[0], **DOMAIN_SHOWN)
    m23g.LAST_HEAD = LAST_HEAD_T6D
    try:
        yield
    finally:
        m23g.DS_NAME, m23g.LAST_HEAD = saved


def render_block(m23g, n: int, total: int, dataset: str, rec, answer: str,
                 texts: Sequence[str]) -> List[str]:
    with t6d_display(m23g):
        return m23g.render_item(n, total, dataset, rec.question, list(rec.gold_answers), answer,
                                list(texts))


def sheet_head(m23g, code: str, total: int, definitions: Sequence[str], retest: bool) -> List[str]:
    s = (RETEST_SHEETS if retest else SHEETS)[code]
    width = m23g.WIDTH
    ident = f"  sheet-id: {s['sheet_id']}"
    kind = "retest worksheet" if retest else "blind labelling worksheet"
    lines = ["=" * width,
             f"  TRIAGE - step T6d: {kind} - sheet {code} ({ARM_NAME[s['arm']]})",
             ident + f"{total} items".rjust(width - len(ident) - 2),
             "=" * width,
             ""]
    if retest:
        lines += [f"  The retest (D36): {total} items of sheet {s['of']} again, in a new order, "
                  f"at least 14 days",
                  "  after the seal. Label each one afresh, by the same definitions and the same",
                  "  briefing. Do not look at your earlier answer sheets.",
                  ""]
    lines += [f"  Read {BRIEFING} first. Write your answers into your own answer sheet",
              f"  for sheet {code}, never into this file.",
              "",
              "  The four labels, in the words of the previous round's sheet for this model",
              "  (unchanged):",
              "",
              *definitions,
              ""]
    return lines


def sheet_text(m23g, code: str, blocks: Sequence[Sequence[str]], retest: bool = False) -> str:
    """A whole worksheet, laid out as 23g's render_sheet lays one out."""
    arm = (RETEST_SHEETS if retest else SHEETS)[code]["arm"]
    total = len(blocks)
    lines = sheet_head(m23g, code, total, m23g.DEFS_TRANSCRIBED[arm], retest)
    for block in blocks:
        lines += list(block)
    width = m23g.WIDTH
    lines += ["=" * width, f"  END OF SHEET {code} - {total} items", "=" * width]
    return "\n".join(lines) + "\n"


def split_blocks(text: str, width: int) -> Tuple[List[str], List[List[str]], List[str]]:
    """(head lines, item blocks, tail lines) of a worksheet: each block runs from
    the rule line above its ITEM head to the line before the next block's rule;
    the tail is the closing rule, END line and rule."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    heads = [i for i, ln in enumerate(lines) if ITEM_HEAD_RE.match(ln)]
    if not heads or any(lines[i - 1] != "=" * width for i in heads):
        return [], [], []
    starts = [i - 1 for i in heads]
    end = len(lines) - 3
    if end < starts[-1] or lines[end] != "=" * width or not lines[end + 1].startswith("  END OF SHEET"):
        return [], [], []
    bounds = starts + [end]
    blocks = [lines[bounds[j]:bounds[j + 1]] for j in range(len(starts))]
    return lines[:starts[0]], blocks, lines[end:]


def renumber(block: Sequence[str], n: int, total: int) -> List[str]:
    """The same block under a new number: only the ITEM head's digits change, and
    the head keeps its length, so the dataset label stays where it was."""
    out = list(block)
    m = ITEM_HEAD_RE.match(out[1])
    old = m.group(0)
    new = f"  ITEM {n:03d} / {total:03d}"
    assert len(new) == len(old)
    out[1] = new + out[1][len(old):]
    return out


def answer_template(code: str, n_items: int, retest: bool = False) -> str:
    s = (RETEST_SHEETS if retest else SHEETS)[code]
    what = "RETEST ANSWER SHEET" if retest else "ANSWER SHEET"
    lines = [f"TRIAGE step T6d - {what} {code} ({ARM_NAME[s['arm']]})",
             f"sheet-id: {s['sheet_id']}-{WHO}",
             f"worksheet: {s['file']} ({n_items} items)",
             "",
             "Your initials: ____    Date: ____________",
             "Minutes spent (only to plan the next round): ____",
             "",
             "[ ]: one letter, L, I, C or X. The note is optional.",
             "Do not change any other line.",
             ""]
    lines += [f"{n:03d} [ ]  note:" for n in range(1, n_items + 1)]
    return "\n".join(lines) + "\n"


_SLOT = re.compile(r"^\s*(\d{1,3})\s*\[([^\]]*)\]\s*(?:note\s*:)?\s*(.*?)\s*$", re.IGNORECASE)
_SLOT_BARE = re.compile(r"^\s*(\d{1,3})\s*\[")
_SHEET_ID = re.compile(r"^\s*sheet-id\s*:\s*(\S+)\s*$", re.IGNORECASE)


def decode_sheet(raw: bytes) -> str:
    """An answer sheet's text as saved by any editor: UTF-8 with or without a BOM,
    or UTF-16 (an older Notepad's "Unicode")."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def parse_answers(raw: bytes, sheet_id: str, n_items: int
                  ) -> Tuple[Dict[int, str], Dict[int, str], List[str]]:
    """({n: letter}, {n: note}, [problems]) of one answer sheet. Strict on
    purpose: a letter outside its brackets, two letters, an item written twice or
    missing, another sheet's id - all are reported, never guessed at."""
    labels: Dict[int, str] = {}
    notes: Dict[int, str] = {}
    problems: List[str] = []
    ids: List[str] = []
    seen: set = set()
    for line in decode_sheet(raw).splitlines():
        m = _SHEET_ID.match(line)
        if m:
            ids.append(m.group(1))
            continue
        m = _SLOT.match(line)
        if not m:
            bare = _SLOT_BARE.match(line)
            if bare and 1 <= int(bare.group(1)) <= n_items:
                n = int(bare.group(1))
                problems.append(f"item {n:03d} appears twice" if n in seen
                                else f"item {n:03d}: its line is changed (no closing ])")
                seen.add(n)
            continue
        n, body, note = int(m.group(1)), m.group(2).strip().upper(), m.group(3)
        if not 1 <= n <= n_items:
            problems.append(f"a line for item {n}, which does not exist")
            continue
        if n in seen:
            problems.append(f"item {n:03d} appears twice")
            continue
        seen.add(n)
        notes[n] = note
        if not body:
            problems.append(f"item {n:03d} has no letter")
        elif body not in LETTERS:
            problems.append(f"item {n:03d}: {ascii(body)} is not one of L I C X")
        else:
            labels[n] = body
    missing = [n for n in range(1, n_items + 1) if n not in seen]
    if missing:
        problems.append(f"{len(missing)} item line(s) missing: "
                        + ", ".join(f"{n:03d}" for n in missing[:12])
                        + (" ..." if len(missing) > 12 else ""))
    want = f"{sheet_id}-{WHO}"
    if len(set(ids)) != 1:
        problems.append("no 'sheet-id:' line" if not ids else f"conflicting sheet-id lines {ids}")
    elif ids[0] != want:
        problems.append(f"sheet-id {ids[0]!r}: this is not the answer sheet for {sheet_id}")
    return labels, notes, problems


def index_bytes(files: "OrderedDict[str, bytes]") -> bytes:
    lines = ["TRIAGE step T6d - packet index",
             f"pre-registration: {PREREG}",
             "The key and the measures file are not in the packet: fetch them only after the seal.",
             "",
             f"{'file':<30} {'bytes':>9}  sha256"]
    for name, b in files.items():
        lines.append(f"{name:<30} {len(b):>9,}  {sha256_bytes(b)}")
    return ("\n".join(lines) + "\n").encode("utf-8")


_INDEX_ROW = re.compile(r"^(T6d_\S+)\s+([\d,]+)\s+([0-9a-f]{64})\s*$")


def read_index(paths: Paths) -> Tuple["OrderedDict[str, str]", str]:
    path = paths.outbox / INDEX
    if not path.exists():
        raise Stop(f"out\\{INDEX} is missing: download the packet first (" +
                   "New-Item -ItemType Directory -Force data\\techqa\\human\\t6d ; modal volume get "
                   "--force triage-data techqa/human/t6d/out data\\techqa\\human\\t6d)")
    raw = path.read_bytes()
    rows = OrderedDict()
    for ln in raw.decode("utf-8").splitlines():
        m = _INDEX_ROW.match(ln)
        if m:
            rows[m.group(1)] = m.group(3)
    want = [BRIEFING] + [s["file"] for s in SHEETS.values()] + [s["answers"] for s in SHEETS.values()]
    if list(rows) != want:
        raise Stop(f"out\\{INDEX} is not T6d's packet index")
    return rows, sha256_bytes(raw)


# ===========================================================================
# The key and the measures file
# ===========================================================================

def measures_header(inp_shas: "OrderedDict[str, str]") -> "OrderedDict":
    return OrderedDict([
        ("kind", "header"), ("format", MEASURES_FORMAT),
        ("note", "T6d: every wrong answer of the frame (D31, D34) - do not open before the T6d seal"),
        ("rule", OrderedDict([
            ("module", "src/label_failure_mode.py: classify_calibrated(row, arm, dataset, "
                       "allow_uncalibrated=True)"),
            ("cuts", CUTS), ("letters", "MODE_TO_LETTER (echo, degenerate -> X)"),
            ("measures", "features.label_measures; q_overlap and copy_run by 17a (llada) / 17d (dream)"),
            ("gate2", f"gold_match {GATE_RULE}, run 2 (18f: gold_all_rules, held_and_dropped)")])),
        ("matcher", OrderedDict([("version", MATCHER_VERSION), ("code_digest", MATCHER_DIGEST)])),
        ("inputs", inp_shas)])


def measures_bytes(inp_shas, rows: Dict[str, Dict[str, dict]]) -> bytes:
    out = [measures_header(inp_shas)]
    for arm in ARMS:
        out += [rows[arm][q] for q in sorted(rows[arm])]
    return jsonl_bytes(out)


def key_bytes(sample: Sample, design: Design, inp_shas, sheets_sha: Dict[str, str],
              measures_sha: str, frame_n: int) -> bytes:
    """t6d_key.json: no time stamp, so a rerun gives the same bytes."""
    return json_bytes(OrderedDict([
        ("format", KEY_FORMAT),
        ("note", "the T6d key: do not open it before the T6d sheets are sealed"),
        ("prereg", PREREG),
        ("inputs", inp_shas),
        ("seeds", OrderedDict([("draw", DRAW_SEED), ("order", ORDER_SEED), ("retest", RETEST_SEED)])),
        ("allocation", OrderedDict(design.alloc)), ("spare_to", list(SPARE_TO)),
        ("retest_n", design.retest_n),
        ("frame", frame_n),
        ("arms", OrderedDict((arm, OrderedDict([
            ("counts", sample.counts[arm]), ("strata", sample.strata[arm]),
            ("unused_slots", sample.unused[arm])])) for arm in ARMS)),
        ("sheets", OrderedDict((code, OrderedDict([
            ("arm", s["arm"]), ("file", s["file"]), ("sha256", sheets_sha[code]),
            ("items", sum(1 for r in sample.items if r["sheet"] == code))]))
            for code, s in SHEETS.items())),
        ("measures_sha256", measures_sha),
        ("items", sample.items)]))


def write_once(files: "OrderedDict[Path, bytes]") -> Tuple[List[str], Dict[Path, str]]:
    """Write each file unless an identical one exists; never replace a different
    one. With any problem nothing is written."""
    status: Dict[Path, str] = {}
    problems: List[str] = []
    for path, b in files.items():
        if path.exists():
            if path.read_bytes() == b:
                status[path] = "unchanged"
            else:
                problems.append(f"{path.name} already exists with DIFFERENT content")
        else:
            status[path] = "written"
    if problems:
        return problems, {}
    for path, b in files.items():
        if status[path] == "written":
            write_atomic(path, b)
    for path, b in files.items():
        if file_sha(path) != sha256_bytes(b):
            problems.append(f"{path.name} reads back with a different sha256")
    return problems, status


# ===========================================================================
# The build (Modal)
# ===========================================================================

def hf_tokenizer(arm: str):                                                 # pragma: no cover
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_ID[arm], trust_remote_code=True)


@dataclass
class Built:
    sample: Sample
    files: "OrderedDict[Path, bytes]"
    measured: Dict[str, Measured]
    sheet_checks: List[str]


def lock_sheets(m23g, texts: Dict[str, str], blocks: Dict[str, List[List[str]]],
                qids: Sequence[str]) -> List[str]:
    """LOCK 4: no line longer than 23g's width; every block reads back; no qid of
    the frame and no measure name anywhere on a sheet."""
    bad = []
    for code, text in texts.items():
        widest = max(len(ln) for ln in text.split("\n"))
        if widest > m23g.WIDTH:
            bad.append(f"sheet {code}: a line of {widest} characters")
        _head, got, _tail = split_blocks(text, m23g.WIDTH)
        if got != [list(b) for b in blocks[code]]:
            bad.append(f"sheet {code}: the blocks do not read back")
        tokens = set(re.findall(r"[A-Za-z0-9_]+", text))
        hits = [w for w in FORBIDDEN if w in tokens] + [q for q in qids if q in tokens]
        if hits:
            bad.append(f"sheet {code}: {len(hits)} forbidden name(s) on the sheet")
    return bad


def build(paths: Paths, pins: Pins, design: Design, tokenizers: Callable[[str], object],
          report_lines: Callable[[str], None] = say) -> Built:
    code = load_code(paths, pins)
    for ln in ["  LOCK 1 - the code"] + code.lines + ["    PASS", ""]:
        report_lines(ln)
    inp = load_inputs(paths, pins, need_manifests=True)
    report_lines("  LOCK 2 - the inputs")
    for name, sha in inp.shas.items():
        report_lines(f"    {name:28} {sha}")
    report_lines(f"    the frame (D31): {len(inp.frame)} of the {len(inp.items)} S1 items, those T5 "
                 f"left valid")
    report_lines(f"    T6c: {MATCHER_VERSION} certified in both arms, on this frame and these answers")
    report_lines("    the matcher's wrong answers in the frame, recomputed (= T6c's counts): "
                 + ", ".join(f"{arm} {len(inp.wrong[arm])}" for arm in ARMS))
    report_lines("    PASS")
    report_lines("")
    measured: Dict[str, Measured] = {}
    for arm in ARMS:
        measured[arm] = measure_arm(arm, inp, paths, code, tokenizers(arm))
    report_lines("  LOCK 3 - every wrong answer's trajectory")
    report_lines(f"    {'check':14}" + "".join(f"{arm:>14}" for arm in ARMS))
    failed = False
    for c in CHECKS:
        cells = []
        for arm in ARMS:
            n = len(inp.wrong[arm])
            bad = len(measured[arm].fails[c])
            failed = failed or bad > 0
            cells.append(f"{n - bad}/{n}")
        report_lines(f"    {c:14}" + "".join(f"{x:>14}" for x in cells))
    for arm in ARMS:
        for c in CHECKS:
            if measured[arm].fails[c]:
                report_lines(f"      FAIL {arm} {c}: " + " ".join(measured[arm].fails[c][:12]))
    if failed:
        raise Stop("LOCK 3 failed: a trajectory is not what T6b wrote or does not give its sealed "
                   "answer. Nothing was written; send this report to Claude")
    report_lines("    PASS")
    report_lines("")
    rows = {arm: measured[arm].rows for arm in ARMS}
    sample = draw(rows, design)
    m23g = code.m23g
    blocks: Dict[str, List[List[str]]] = OrderedDict((c, []) for c in SHEETS)
    for it in sample.items:
        arm, q = it["arm"], it["qid"]
        total = sum(1 for r in sample.items if r["sheet"] == it["sheet"])
        blocks[it["sheet"]].append(render_block(
            m23g, int(it["n"]), total, it["dataset"], inp.records[q], inp.answers[arm][q]["answer"],
            measured[arm].texts[q]))
    sheets = OrderedDict((c, sheet_text(m23g, c, blocks[c])) for c in SHEETS)
    checks = lock_sheets(m23g, sheets, blocks, inp.frame)
    if checks:
        raise Stop("LOCK 4 failed: " + "; ".join(checks[:4]) + ". Nothing was written")
    packet: "OrderedDict[str, bytes]" = OrderedDict()
    packet[BRIEFING] = briefing_text(m23g, design.per_arm).encode("utf-8")
    for c, s in SHEETS.items():
        packet[s["file"]] = sheets[c].encode("utf-8")
    for c, s in SHEETS.items():
        n_items = sum(1 for r in sample.items if r["sheet"] == c)
        packet[s["answers"]] = answer_template(c, n_items).encode("utf-8")
    want_brief = pins.briefing if pins.briefing is not None else T6D_BRIEFING_SHA256
    if pins.scripts is not None and sha256_bytes(packet[BRIEFING]) != want_brief:
        raise Stop("the briefing is not the one recorded in the pre-registration's section 10.8")
    packet[INDEX] = index_bytes(packet)
    m_bytes = measures_bytes(inp.shas, rows)
    k_bytes = key_bytes(sample, design, inp.shas,
                        {c: sha256_bytes(packet[s["file"]]) for c, s in SHEETS.items()},
                        sha256_bytes(m_bytes), len(inp.frame))
    files: "OrderedDict[Path, bytes]" = OrderedDict()
    for name, b in packet.items():
        files[paths.outbox / name] = b
    files[paths.key] = k_bytes
    files[paths.measures] = m_bytes
    return Built(sample, files, measured, checks)


def run_build(paths: Optional[Paths] = None, pins: Optional[Pins] = None,
              design: Optional[Design] = None,
              tokenizers: Optional[Callable[[str], object]] = None) -> int:
    paths = paths or Paths()
    pins = pins or Pins()
    design = design or Design()
    tokenizers = tokenizers or hf_tokenizer
    banner("build: the frame's wrong answers, the rule, the draw and the sheets (D34)")
    report = paths.report("stepT6d_build.txt")
    try:
        built = build(paths, pins, design, tokenizers)
        problems, status = write_once(built.files)
        if problems:
            raise Stop("; ".join(problems) + ". Nothing was written. A packet once built is never "
                       "changed; send this report to Claude")
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    s = built.sample
    say("  THE RULE (label_failure_mode.classify_calibrated, allow_uncalibrated=True)")
    say("    techqa is not in CALIBRATED: the cuts were validated on fact QA only. T6d applies them")
    say("    to techqa on purpose, because it tests whether they transfer.")
    for arm in ARMS:
        c = s.counts[arm]
        say(f"    {arm:6} {c['wrong']} wrong answers: {c['empty']} empty (no content token; counted "
            f"apart, not drawn), {c['unknown']} unknown, {c['measured']} labelled by the rule")
    say("")
    say("  THE DRAW (D34)")
    for code_, sh in SHEETS.items():
        n = sum(1 for r in s.items if r["sheet"] == code_)
        say(f"    sheet {code_} ({ARM_NAME[sh['arm']]}): {n} items"
            + (f"; {s.unused[sh['arm']]} slots unused (fewer wrong answers than the allocation)"
               if s.unused[sh["arm"]] else ""))
    say("    The strata sizes and the class shares are not printed before the seal.")
    say("  LOCK 4 - the sheets: every block reads back, no line is longer than 100 characters,")
    say("    and no qid or measure name is on a sheet. PASS")
    say("")
    say("  FILES (on the data Volume)")
    for path, b in built.files.items():
        say(f"    {sha256_bytes(b)}  {paths.rel(path)}  ({status[path]})")
    say("")
    say("  NEXT")
    say("    1. Download only the packet (the out folder):")
    say("         New-Item -ItemType Directory -Force data\\techqa\\human\\t6d")
    say("         modal volume get --force triage-data techqa/human/t6d/out data\\techqa\\human\\t6d")
    say("    2. Do NOT download t6d_key.json or t6d_measures.jsonl before the seal.")
    say(f"    3. Read out\\{BRIEFING}; label sheet A, then sheet B, in copies of the two answer")
    say("       sheets saved in returned\\; then --check-return and --seal.")
    say("  (A6: no question, gold, answer, drawn qid, stratum size or class share is printed here.)")
    say("=" * 78)
    say("  RESULT: BUILT - send this report to Claude.")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# Seal records (t6d_seals.jsonl)
# ===========================================================================

def read_records(paths: Paths) -> List[dict]:
    if not paths.seals.exists():
        return []
    return read_jsonl(paths.seals.read_bytes())


def append_record(paths: Paths, rec: dict) -> None:
    paths.seals.parent.mkdir(parents=True, exist_ok=True)
    with open(paths.seals, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def record_of(recs: Sequence[dict], kind: str) -> Optional[dict]:
    found = [r for r in recs if r.get("kind") == kind]
    if len(found) > 1:
        raise Stop(f"t6d_seals.jsonl holds {len(found)} {kind} records; send it to Claude")
    return found[0] if found else None


def check_packet(paths: Paths) -> Tuple["OrderedDict[str, str]", str, List[str]]:
    """The packet in out\\ against its index: (index rows, index sha256, notes).
    The briefing and the worksheets must match; an answer sheet edited in place
    is only noted (the filled copy in returned\\ is what counts)."""
    rows, index_sha = read_index(paths)
    notes = []
    for name, want in rows.items():
        got = file_sha(paths.outbox / name)
        if name in (BRIEFING,) + tuple(s["file"] for s in SHEETS.values()):
            if got != want:
                raise Stop(f"out\\{name} is {'missing' if got is None else 'changed'}; download the "
                           f"packet again (modal volume get --force triage-data techqa/human/t6d/out "
                           f"data\\techqa\\human\\t6d)")
        elif got != want:
            notes.append(f"out\\{name} differs from the index (fill in the copy in returned\\, "
                         f"not this one)")
    return rows, index_sha, notes


def read_returned(paths: Paths, sheets: "OrderedDict[str, dict]", n_of: Dict[str, int],
                  folder: Path) -> Dict[str, Tuple[Optional[bytes], Dict[int, str], Dict[int, str], List[str]]]:
    out = {}
    for code, s in sheets.items():
        path = folder / s["answers"]
        if not path.exists():
            out[code] = (None, {}, {}, [f"returned\\{s['answers']} is not there yet"])
            continue
        raw = path.read_bytes()
        labels, notes, problems = parse_answers(raw, s["sheet_id"], n_of[code])
        out[code] = (raw, labels, notes, problems)
    return out


def sheet_counts(paths: Paths, sheets: "OrderedDict[str, dict]", folder: Path) -> Dict[str, int]:
    """Items per sheet, read from the worksheet itself (its ITEM heads)."""
    out = {}
    for code, s in sheets.items():
        text = (folder / s["file"]).read_text(encoding="utf-8")
        out[code] = sum(1 for ln in text.split("\n") if ITEM_HEAD_RE.match(ln))
    return out


def run_check(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    banner("check of the returned answer sheets (completeness and format only)")
    report = paths.report("stepT6d_check.txt")
    try:
        rows, index_sha, notes = check_packet(paths)
        n_of = sheet_counts(paths, SHEETS, paths.outbox)
        got = read_returned(paths, SHEETS, n_of, paths.returned)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say(f"  packet : out\\{INDEX} sha256 {index_sha}; the briefing and both worksheets match it")
    for n in notes:
        say(f"           note: {n}")
    complete = True
    for code, (raw, labels, _notes, problems) in got.items():
        s = SHEETS[code]
        if raw is None:
            say(f"  sheet {code}: returned\\{s['answers']} is not there yet")
            complete = False
            continue
        say(f"  sheet {code}: returned\\{s['answers']}, sha256 {sha256_bytes(raw)}")
        if problems:
            complete = False
            say(f"    {len(problems)} problems:")
            for p in problems[:40]:
                say(f"      {p}")
        else:
            cnt = Counter(labels.values())
            say(f"    read: {len(labels)} of {n_of[code]} letters ("
                + ", ".join(f"{x} {cnt[x]}" for x in LETTERS) + ")")
    if complete:
        say("  STATUS: COMPLETE - run --seal when you are sure; a sealed sheet is final.")
    else:
        say("  STATUS: INCOMPLETE - fix what is listed, then run --check-return again.")
    say("=" * 78)
    save_report(report)
    return 0 if complete else 1


def run_seal(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    banner("seal of the two answer sheets")
    report = paths.report("stepT6d_seal.txt")
    try:
        recs = read_records(paths)
        rows, index_sha, _notes = check_packet(paths)
        n_of = sheet_counts(paths, SHEETS, paths.outbox)
        got = read_returned(paths, SHEETS, n_of, paths.returned)
        for code, (raw, _l, _n, problems) in got.items():
            if raw is None or problems:
                raise Stop(f"sheet {code} is not complete; run --check-return")
        files = OrderedDict((code, sha256_bytes(got[code][0])) for code in SHEETS)
        old = record_of(recs, "seal")
        if old is not None and old["files"] != files:
            raise Stop(f"refused: other files were sealed on {old['sealed_at']}; a sealed sheet is final")
        new = old is None
        if new:
            old = OrderedDict([
                ("format", SEAL_FORMAT), ("kind", "seal"), ("who", WHO), ("files", files),
                ("items", OrderedDict((code, n_of[code]) for code in SHEETS)),
                ("worksheets", OrderedDict((code, rows[s["file"]]) for code, s in SHEETS.items())),
                ("briefing", rows[BRIEFING]), ("index_sha256", index_sha), ("sealed_at", now_iso())])
            append_record(paths, old)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    for code, s in SHEETS.items():
        say(f"  sheet {code}: returned\\{s['answers']}  sha256 {old['files'][code]}")
    say(f"  sealed : {old['sealed_at']}" + ("  (now)" if new else "  (earlier; the same files)"))
    due = datetime.fromisoformat(old["sealed_at"]) + timedelta(days=RETEST_MIN_DAYS)
    say(f"  the retest (D36) is due from {due.isoformat(timespec='minutes')}")
    say("  STATUS: PASS - send this report to Claude. Then download the key and the measures file:")
    say("    modal volume get --force triage-data techqa/human/t6d/t6d_key.json data\\techqa\\human\\t6d\\")
    say("    modal volume get --force triage-data techqa/human/t6d/t6d_measures.jsonl "
        "data\\techqa\\human\\t6d\\")
    say("  and run --compare. Do not open either file.")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# The statistics (D35, D36)
# ===========================================================================

def kappa_table(t) -> float:
    """Cohen's kappa of a square table of counts (or weighted counts)."""
    t = np.asarray(t, dtype=float)
    n = t.sum()
    if n <= 0:
        return float("nan")
    p = t / n
    po = float(np.trace(p))
    pe = float((p.sum(axis=1) * p.sum(axis=0)).sum())
    return float("nan") if np.isclose(pe, 1.0) else (po - pe) / (1 - pe)


def table_of(a: Sequence[str], b: Sequence[str], w: Optional[Sequence[float]] = None) -> np.ndarray:
    t = np.zeros((len(LETTERS), len(LETTERS)))
    for i, (x, y) in enumerate(zip(a, b)):
        t[LETTERS.index(x), LETTERS.index(y)] += 1.0 if w is None else float(w[i])
    return t


class Survey:
    """One arm's labelled sample: weights N_h / k_h (k_h = the items kept), and
    the stratified bootstrap - items resampled within their stratum, a stratum
    taken whole held fixed (it draws no random number), every estimate reading
    the same draws."""

    def __init__(self, rows: Sequence[dict], sizes: Dict[str, int], draws: int = DRAWS,
                 seed: int = SEED):
        self.rows = list(rows)
        self.sizes = dict(sizes)
        self.by_h = OrderedDict((h, np.array([i for i, r in enumerate(self.rows) if r["stratum"] == h],
                                             dtype=int)) for h in LETTERS)
        self.k = {h: int(ix.size) for h, ix in self.by_h.items()}
        self.wh = {h: (self.sizes.get(h, 0) / self.k[h]) if self.k[h] else 0.0 for h in LETTERS}
        self.w = np.array([self.wh[r["stratum"]] for r in self.rows], dtype=float)
        self.census = {h for h in LETTERS if self.k[h] and self.k[h] == self.sizes.get(h, 0)}
        self.draws = draws
        rng = np.random.default_rng(seed)
        self.idx: Dict[str, Optional[np.ndarray]] = {}
        for h, ix in self.by_h.items():
            if not ix.size:
                continue
            self.idx[h] = None if h in self.census else ix[rng.integers(0, ix.size, size=(draws, ix.size))]

    def total(self, a: np.ndarray) -> float:
        return float((self.w * a).sum())

    def boot_total(self, a: np.ndarray) -> np.ndarray:
        out = np.zeros(self.draws)
        for h, ix in self.by_h.items():
            if not ix.size:
                continue
            if self.idx[h] is None:
                out += self.wh[h] * a[ix].sum()
            else:
                out += self.wh[h] * a[self.idx[h]].sum(axis=1)
        return out

    def ratio(self, a: Sequence[float], b: Sequence[float]) -> "OrderedDict":
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        den = self.total(b)
        point = self.total(a) / den if den > 0 else float("nan")
        num_b, den_b = self.boot_total(a), self.boot_total(b)
        ok = den_b > 0
        vals = num_b[ok] / den_b[ok]
        lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals.size else (float("nan"), float("nan")))
        return OrderedDict([("point", point), ("ci", (float(lo), float(hi))),
                            ("raw", (int(round(a.sum())), int(round(b.sum())))),
                            ("empty_draws", int((~ok).sum()))])

    def kappa_weighted(self, rule: Sequence[str], hand: Sequence[str]) -> "OrderedDict":
        codes = np.array([LETTERS.index(x) * 4 + LETTERS.index(y) for x, y in zip(rule, hand)], dtype=int)
        point = kappa_table(table_of(rule, hand, self.w))
        cells = np.zeros((self.draws, 16))
        for h, ix in self.by_h.items():
            if not ix.size:
                continue
            if self.idx[h] is None:
                cells += self.wh[h] * np.bincount(codes[ix], minlength=16)
            else:
                onehot = codes[self.idx[h]][..., None] == np.arange(16)
                cells += self.wh[h] * onehot.sum(axis=1)
        vals = np.array([kappa_table(c.reshape(4, 4)) for c in cells])
        vals = vals[np.isfinite(vals)]
        lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals.size else (float("nan"), float("nan")))
        return OrderedDict([("point", point), ("ci", (float(lo), float(hi))),
                            ("undefined_draws", int(self.draws - vals.size))])


def kappa_items(a: Sequence[str], b: Sequence[str], draws: int = DRAWS, seed: int = SEED) -> "OrderedDict":
    """Unweighted kappa over the items, with a percentile bootstrap over items."""
    point = kappa_table(table_of(a, b))
    n = len(a)
    codes = np.array([LETTERS.index(x) * 4 + LETTERS.index(y) for x, y in zip(a, b)], dtype=int)
    if not n:
        return OrderedDict([("point", float("nan")), ("ci", (float("nan"), float("nan"))),
                            ("undefined_draws", draws), ("agree", (0, 0))])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    vals = np.array([kappa_table(np.bincount(codes[row], minlength=16).reshape(4, 4)) for row in idx])
    ok = np.isfinite(vals)
    lo, hi = (np.percentile(vals[ok], [2.5, 97.5]) if ok.any() else (float("nan"), float("nan")))
    agree = sum(1 for x, y in zip(a, b) if x == y)
    return OrderedDict([("point", point), ("ci", (float(lo), float(hi))),
                        ("undefined_draws", int((~ok).sum())), ("agree", (agree, n))])


def criterion(arm: str, prec: "OrderedDict") -> Tuple[str, bool]:
    thr = THRESHOLD[arm]
    p, lo = prec["point"], prec["ci"][0]
    if not np.isfinite(p):
        return "NOT DEFINED (the rule puts no wrong answer in locked_in)", False
    if p < thr:
        return f"DOES NOT HOLD (below {thr:.3f})", False
    if not np.isfinite(lo) or lo < thr:
        return f"HOLDS; the interval does not clear {thr:.3f}", True
    return "HOLDS", True


def estimates(rows: Sequence[dict], sizes: Dict[str, int], draws: int) -> "OrderedDict":
    """Every D35 estimate for one arm's labelled rows (each: stratum, mode, label)."""
    sv = Survey(rows, sizes, draws)
    rule = [r["stratum"] for r in sv.rows]
    hand = [r["label"] for r in sv.rows]
    mode = [r["mode"] for r in sv.rows]
    ind = lambda cond: np.array([1.0 if c else 0.0 for c in cond])      # noqa: E731
    ones = np.ones(len(sv.rows))
    out = OrderedDict()
    out["n"] = len(sv.rows)
    out["strata_kept"] = OrderedDict((h, sv.k[h]) for h in LETTERS)
    out["census"] = sorted(sv.census)
    out["shares_hand"] = OrderedDict((c, sv.ratio(ind(y == c for y in hand), ones)) for c in LETTERS)
    out["precision"], out["recall"] = OrderedDict(), OrderedDict()
    for m in MODES:
        hit = ind(mm == m and y == MODE_LETTER[m] for mm, y in zip(mode, hand))
        out["precision"][m] = sv.ratio(hit, ind(mm == m for mm in mode))
        out["recall"][m] = sv.ratio(hit, ind(y == MODE_LETTER[m] for y in hand))
    hit_x = ind(h == "X" and y == "X" for h, y in zip(rule, hand))
    out["precision"]["X (echo + degenerate)"] = sv.ratio(hit_x, ind(h == "X" for h in rule))
    out["recall"]["X (echo + degenerate)"] = sv.ratio(hit_x, ind(y == "X" for y in hand))
    out["kappa_unweighted"] = kappa_items(rule, hand, draws)
    out["kappa_weighted"] = sv.kappa_weighted(rule, hand)
    table = OrderedDict()
    for m in MODES:
        table[m] = OrderedDict((c, sum(1 for mm, y in zip(mode, hand) if mm == m and y == c))
                               for c in LETTERS)
    out["mode_by_label"] = table
    out["mode_by_label_weighted"] = OrderedDict(
        (m, OrderedDict((c, sv.total(ind(mm == m and y == c for mm, y in zip(mode, hand))))
                        for c in LETTERS)) for m in MODES)
    return out


# ===========================================================================
# --compare (D35)
# ===========================================================================

def load_key(paths: Paths) -> Tuple[dict, bytes]:
    if not paths.key.exists():
        raise Stop(download_hint(paths.key, "techqa/human/t6d/t6d_key.json")
                   + " - only after the seal")
    raw = paths.key.read_bytes()
    key = json.loads(raw.decode("utf-8"))
    if key.get("format") != KEY_FORMAT:
        raise Stop("t6d_key.json is not T6d's key")
    return key, raw


def load_measures(paths: Paths, key: dict) -> Tuple[dict, Dict[str, Dict[str, dict]]]:
    if not paths.measures.exists():
        raise Stop(download_hint(paths.measures, "techqa/human/t6d/t6d_measures.jsonl")
                   + " - only after the seal")
    raw = paths.measures.read_bytes()
    if sha256_bytes(raw) != key.get("measures_sha256"):
        raise Stop("t6d_measures.jsonl is not the file the key was built with")
    rows = read_jsonl(raw)
    if not rows or rows[0].get("format") != MEASURES_FORMAT:
        raise Stop("t6d_measures.jsonl is not T6d's measures file")
    by_arm: Dict[str, Dict[str, dict]] = {arm: {} for arm in ARMS}
    for r in rows[1:]:
        by_arm[r["arm"]][r["qid"]] = r
    return rows[0], by_arm


def t6c_sheet_items(paths: Paths, inp: Inputs) -> Optional[set]:
    """(arm, qid) on T6c's sheet, from t6c_key.json after its sha256; None if the
    key is not here."""
    if not paths.t6c_key.exists():
        return None
    raw = paths.t6c_key.read_bytes()
    want = ((inp.t6c.get("sheet") or {}).get("key_sha256"))
    if sha256_bytes(raw) != want:
        raise Stop("t6c_key.json is not the key T6c's results were computed with")
    key = json.loads(raw.decode("utf-8"))
    if key.get("format") != T6C_KEY_FORMAT:
        raise Stop("t6c_key.json is not T6c's key")
    return {(r["arm"], r["qid"]) for r in key.get("items", [])}


@dataclass
class Compared:
    key: dict
    measures: Dict[str, Dict[str, dict]]
    items: List[dict]                       # key items with label and note
    seal: dict
    inp: Inputs


def compared(paths: Paths, pins: Pins, design: Design) -> Compared:
    """Every check --compare and --retest-compare rely on; then the labels joined."""
    recs = read_records(paths)
    seal = record_of(recs, "seal")
    if seal is None:
        raise Stop("the sheets are not sealed yet: --compare runs only after --seal")
    rows, index_sha, _notes = check_packet(paths)
    if index_sha != seal["index_sha256"]:
        raise Stop("out\\ holds another packet than the one sealed")
    key, _raw = load_key(paths)
    for code, s in SHEETS.items():
        if key["sheets"][code]["sha256"] != seal["worksheets"][code]:
            raise Stop(f"the key was not built with the sealed worksheet {s['file']}")
    header, mrows = load_measures(paths, key)
    inp = load_inputs(paths, pins, need_manifests=False)
    for name in ("t4_batch1.jsonl", "S1 qids", "t5c_items.jsonl", "frame qids", "t6c_results.json") + \
            tuple(f"t6b_answers_{a}.jsonl" for a in ARMS):
        if header["inputs"].get(name) != inp.shas.get(name) or key["inputs"].get(name) != inp.shas.get(name):
            raise Stop(f"the build ran on another {name} than the one here")
    for arm in ARMS:
        if sorted(mrows[arm]) != inp.wrong[arm]:
            raise Stop(f"the measures file's {arm} answers are not the matcher's wrong answers in the frame")
        for q, r in mrows[arm].items():
            v = inp.verdicts[arm][q]
            if (r["type"], r["reason"]) != (v.rule, v.reason):
                raise Stop(f"the measures file's verdict for {arm} {q} is not the matcher's")
            if r["mode"] is not None and MODE_LETTER.get(r["mode"]) != r["letter"]:
                raise Stop(f"{arm} {q}: the letter is not MODE_TO_LETTER's")
    redo = draw(mrows, Design(alloc=OrderedDict(key["allocation"]), retest_n=key["retest_n"]))
    if json.loads(json.dumps(redo.items)) != key["items"]:
        raise Stop("the draw, re-run from the measures file, is not the key's")
    for arm in ARMS:
        if json.loads(json.dumps(redo.strata[arm])) != key["arms"][arm]["strata"]:
            raise Stop(f"the {arm} strata, re-run, are not the key's")
    for code, s in SHEETS.items():
        path = paths.returned / s["answers"]
        if file_sha(path) != seal["files"][code]:
            raise Stop(f"returned\\{s['answers']} is not the file sealed on {seal['sealed_at']}")
    items = []
    for code, s in SHEETS.items():
        mine = [it for it in key["items"] if it["sheet"] == code]
        labels, notes, problems = parse_answers((paths.returned / s["answers"]).read_bytes(),
                                                s["sheet_id"], len(mine))
        if problems:
            raise Stop("the sealed answers do not parse: " + "; ".join(problems[:3]))
        for it in mine:
            n = int(it["n"])
            items.append(dict(it, label=labels[n], note=notes.get(n, "")))
    return Compared(key, mrows, items, seal, inp)


def arm_results(c: Compared, arm: str, draws: int, t6c_items: Optional[set]) -> "OrderedDict":
    key_arm = c.key["arms"][arm]
    sizes = {h: v["N"] for h, v in key_arm["strata"].items()}
    rows = [it for it in c.items if it["arm"] == arm]
    est = estimates(rows, sizes, draws)
    text, passed = criterion(arm, est["precision"]["locked_in"])
    m = c.measures[arm]
    measured = [r for r in m.values() if r["letter"] is not None]
    wrong_all = len(m)
    mode_n = Counter(r["mode"] for r in measured)
    out = OrderedDict()
    out["frame"] = len(c.inp.frame)
    out["counts"] = key_arm["counts"]
    out["strata"] = key_arm["strata"]
    out["rule_shares_measured"] = OrderedDict(
        (x, (sum(1 for r in measured if r["letter"] == x) / len(measured)) if measured else None)
        for x in LETTERS)
    out["rule_modes"] = OrderedDict((mm, mode_n[mm]) for mm in MODES)
    out["gate2"] = OrderedDict([
        ("fires_gold_ever", sum(1 for r in measured if r["gold_ever"])),
        ("untestable", sum(1 for r in measured if not r["gold_testable"])),
        ("lenient_correct", sum(1 for r in measured if r["lenient_correct"])),
        ("measured", len(measured))])
    out["estimates"] = est
    out["criterion"] = OrderedDict([
        ("rule", f"locked_in precision (point estimate) >= {THRESHOLD[arm]:.3f} "
                 f"(fact QA {FACTQA[arm]['precision']['locked_in'][0]:.3f} - 0.10)"),
        ("result", text), ("passed", passed)])
    if t6c_items is not None:
        keep = [it for it in rows if (arm, it["qid"]) not in t6c_items]
        out["also_on_t6c_sheet"] = len(rows) - len(keep)
        sens = estimates(keep, sizes, draws) if keep else None
        out["without_t6c_items"] = None if sens is None else OrderedDict([
            ("n", sens["n"]), ("precision_locked_in", sens["precision"]["locked_in"]),
            ("strata_kept", sens["strata_kept"])])
    else:
        out["also_on_t6c_sheet"] = None
        out["without_t6c_items"] = None
    hand_l, hand_c = est["shares_hand"]["L"]["point"], est["shares_hand"]["C"]["point"]
    frac = len(measured) / wrong_all if wrong_all else float("nan")
    out["t6e_inputs"] = OrderedDict([
        ("e_matcher_wrong_share", wrong_all / len(c.inp.frame)),
        ("s_L_rule_among_all_wrong", mode_n["locked_in"] / wrong_all if wrong_all else None),
        ("s_C_rule_among_all_wrong", mode_n["inconsistent"] / wrong_all if wrong_all else None),
        ("s_L_hand_among_all_wrong", hand_l * frac), ("s_C_hand_among_all_wrong", hand_c * frac),
        ("measured_share_of_wrong", frac)])
    return out


def _json_ready(obj):
    if isinstance(obj, dict):
        return OrderedDict((k, _json_ready(v)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return r6(float(obj))
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def results_bytes(res: Dict[str, "OrderedDict"], c: Compared, draws: int, key_sha: str,
                  measures_sha: str) -> bytes:
    return json_bytes(_json_ready(OrderedDict([
        ("format", RESULTS_FORMAT), ("prereg", PREREG),
        ("note", "one annotator; design-weighted against Ankur's labels (D35)"),
        ("seal", OrderedDict([("files", c.seal["files"]), ("sealed_at", c.seal["sealed_at"])])),
        ("key_sha256", key_sha), ("measures_sha256", measures_sha),
        ("bootstrap", OrderedDict([("draws", draws), ("seed", SEED),
                                   ("census", "a stratum taken whole is held fixed"),
                                   ("shared", "every estimate of an arm reads the same draws")])),
        ("factqa_23g", FACTQA), ("kappa_23d", KAPPA_23D),
        ("arms", res),
        ("transfer", OrderedDict((arm, res[arm]["criterion"]["passed"]) for arm in ARMS)),
    ])))


def labels_bytes(c: Compared) -> bytes:
    out = [OrderedDict([("kind", "header"), ("format", LABELS_FORMAT),
                        ("note", "T6d: Ankur's labels (one annotator) with the key and the rule's "
                                 "measures; a data file, not a report - do not open before the T6d "
                                 "retest is sealed")])]
    for it in c.items:
        m = c.measures[it["arm"]][it["qid"]]
        row = OrderedDict((k, it[k]) for k in ("sheet", "n", "arm", "dataset", "qid", "stratum", "mode",
                                               "N", "k", "weight", "label", "note"))
        for k in ("type", "n_content", "stable_top3", "cands_top3", "truncated", "q_overlap",
                  "copy_run", "gold_testable", "gold_ever", "gold_round", "lenient_correct"):
            row[k] = m[k]
        out.append(row)
    return jsonl_bytes(out)


def ci_text(e) -> str:
    lo, hi = e["ci"]
    return f"{fmt(e['point'])} [{fmt(lo)}, {fmt(hi)}]"


def fq(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, tuple):
        p, lo, hi = x
        if p is None:
            return "-"
        return f"{p:.3f}" + ("" if lo is None else f" [{lo:.3f}, {hi:.3f}]")
    return f"{x:.3f}"


def run_compare(paths: Optional[Paths] = None, pins: Optional[Pins] = None,
                design: Optional[Design] = None) -> int:
    paths = paths or Paths()
    pins = pins or Pins()
    design = design or Design()
    banner("compare: the rule's letters against Ankur's sealed labels (D35)")
    report = paths.report("stepT6d_compare.txt")
    try:
        c = compared(paths, pins, design)
        t6c_items = t6c_sheet_items(paths, c.inp)
        res = OrderedDict((arm, arm_results(c, arm, design.draws, t6c_items)) for arm in ARMS)
        out = OrderedDict([(paths.results, results_bytes(res, c, design.draws, file_sha(paths.key),
                                                         file_sha(paths.measures))),
                           (paths.labels, labels_bytes(c))])
        problems, _status = write_once(out)
        if problems:
            raise Stop("; ".join(problems) + ". Nothing was written; send this report to Claude")
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say(f"  sealed {c.seal['sealed_at']}: " + ", ".join(
        f"sheet {code} {c.seal['files'][code][:16]}..." for code in SHEETS))
    say(f"  key {file_sha(paths.key)[:16]}... and measures {file_sha(paths.measures)[:16]}...: the draw,")
    say("  re-run from the measures file, is the key's; the measures' answers are the matcher's wrong")
    say("  answers in the frame.")
    say(f"  frame (D31): {len(c.inp.frame)} S1 items valid in T5. One annotator (Ankur); design-weighted;")
    say(f"  stratified bootstrap, {design.draws:,} draws, seed {SEED}, census strata fixed.")
    for arm in ARMS:
        r = res[arm]
        e = r["estimates"]
        fx = FACTQA[arm]
        cnt = r["counts"]
        say("")
        say(f"  {arm.upper()}  (sheet {CODE_OF[arm]}, {e['n']} items)")
        say(f"    wrong answers {cnt['wrong']} of {r['frame']} (e {fmt(cnt['wrong'] / r['frame'])}); empty "
            f"{cnt['empty']}, unknown {cnt['unknown']}, labelled by the rule {cnt['measured']}")
        say("    " + f"{'stratum':8} {'N_h':>5} {'k_h':>5} {'weight':>8}   Ankur's letters: "
            + " ".join(f"{x:>4}" for x in LETTERS))
        for h in LETTERS:
            s = r["strata"][h]
            lab = Counter(it["label"] for it in c.items if it["arm"] == arm and it["stratum"] == h)
            w = s["N"] / s["k"] if s["k"] else float("nan")
            say("    " + f"{h:8} {s['N']:5d} {s['k']:5d} {fmt(w, 2):>8}   {'':17}"
                + " ".join(f"{lab[x]:4d}" for x in LETTERS))
        say("    the rule's mode x Ankur's letter (items on the sheet):")
        say("      " + f"{'':14}" + "".join(f"{x:>5}" for x in LETTERS))
        for mm in MODES:
            say("      " + f"{mm:14}" + "".join(f"{e['mode_by_label'][mm][x]:5d}" for x in LETTERS))
        p = e["precision"]["locked_in"]
        say(f"    CRITERION (D35): locked_in precision {ci_text(p)} ({p['raw'][0]} of {p['raw'][1]})")
        say(f"      against {r['criterion']['rule']}")
        say(f"      -> {r['criterion']['result']}")

        def line(label: str, value: str, fact: str) -> None:
            say(f"    {label:34} {value:44} {fact}")

        def val(est) -> str:
            text = f"{ci_text(est)} ({est['raw'][0]}/{est['raw'][1]})"
            if 0 < est["empty_draws"] < design.draws:
                text += f" {est['empty_draws']} empty"
            return text
        line("estimate", "techqa (one annotator)", "fact QA (23g, one annotator)")
        for x in LETTERS:
            line(f"share {x}, Ankur's (weighted)", val(e["shares_hand"][x]), fq(fx["shares_hand"][x]))
        for x in LETTERS:
            line(f"share {x}, the rule's (exact)", fmt(r["rule_shares_measured"][x]),
                 (fq(fx["rule_share_locked_in"]) + " (Phase F)") if x == "L" else "-")
        for mm in MODES:
            line(f"precision {mm}", val(e["precision"][mm]), fq(fx["precision"][mm]))
            line(f"recall {mm}", val(e["recall"][mm]), fq(fx["recall"][mm]))
        line("precision X (echo + degenerate)", val(e["precision"]["X (echo + degenerate)"]), "-")
        line("recall X (echo + degenerate)", val(e["recall"]["X (echo + degenerate)"]), "-")
        ku, kw = e["kappa_unweighted"], e["kappa_weighted"]
        line("kappa, rule vs Ankur, unweighted", f"{ci_text(ku)} ({ku['agree'][0]}/{ku['agree'][1]} agree)", "-")
        line("kappa, rule vs Ankur, weighted", ci_text(kw), "-")
        g = r["gate2"]
        line("gate 2 (M3, run 2) fires", f"{fmt(g['fires_gold_ever'] / g['measured'] if g['measured'] else float('nan'))} "
             f"({g['fires_gold_ever']}/{g['measured']})", fq(fx["interleaving_share"]["gate2"]))
        say(f"    gate 2 untestable (gate 1): {g['untestable']}; lenient-correct (M3 matches the final "
            f"answer): {g['lenient_correct']}")
        say("    n/a: no item in the domain on the sheet; \"k empty\": bootstrap draws with an empty domain,")
        say("    left out of the interval.")
        if r["also_on_t6c_sheet"] is not None:
            w = r["without_t6c_items"]
            say(f"    information: {r['also_on_t6c_sheet']} of the {e['n']} items were also on T6c's sheet; "
                f"without them, locked_in precision "
                + ("n/a" if w is None else f"{ci_text(w['precision_locked_in'])}"))
        else:
            say("    information: t6c_key.json is not here, so the overlap with T6c's sheet is not computed")
        t = r["t6e_inputs"]
        say(f"    for T6e: e {fmt(t['e_matcher_wrong_share'])}; the rule's s_L {fmt(t['s_L_rule_among_all_wrong'])}, "
            f"s_C {fmt(t['s_C_rule_among_all_wrong'])} (among all wrong answers)")
    say("")
    say(f"  FILES  {paths.results.name}  sha256 {file_sha(paths.results)}")
    say(f"         {paths.labels.name}  sha256 {file_sha(paths.labels)}  (do not open before the retest seal)")
    say("=" * 78)
    for arm in ARMS:
        say(f"  RESULT {arm:6}: transfer {res[arm]['criterion']['result']}")
    say(f"  The definitions' two-person kappa (23d): {KAPPA_23D['llada']} (LLaDA), {KAPPA_23D['dream']} (Dream).")
    say("  Send this report to Claude. (A6: no question, gold, answer or note is printed here.)")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# The retest (D36)
# ===========================================================================

def run_retest_sheets(paths: Optional[Paths] = None, pins: Optional[Pins] = None,
                      design: Optional[Design] = None) -> int:
    paths = paths or Paths()
    pins = pins or Pins()
    design = design or Design()
    banner("the retest sheets (D36)")
    report = paths.report("stepT6d_retest_sheets.txt")
    try:
        recs = read_records(paths)
        seal = record_of(recs, "seal")
        if seal is None:
            raise Stop("the sheets are not sealed yet")
        due = datetime.fromisoformat(seal["sealed_at"]) + timedelta(days=RETEST_MIN_DAYS)
        if now() < due:
            raise Stop(f"not yet: the retest is due from {due.isoformat(timespec='minutes')}, "
                       f"{RETEST_MIN_DAYS} days after the seal")
        rows, index_sha, _notes = check_packet(paths)
        if index_sha != seal["index_sha256"]:
            raise Stop("out\\ holds another packet than the one sealed")
        key, _raw = load_key(paths)
        code_ = None
        files: "OrderedDict[Path, bytes]" = OrderedDict()
        listing = OrderedDict()
        m23g = load_code(paths, pins).m23g
        for code_, s in RETEST_SHEETS.items():
            main = SHEETS[s["of"]]
            if key["sheets"][s["of"]]["sha256"] != seal["worksheets"][s["of"]]:
                raise Stop(f"the key was not built with the sealed worksheet {main['file']}")
            text = (paths.outbox / main["file"]).read_text(encoding="utf-8")
            _h, blocks, _t = split_blocks(text, m23g.WIDTH)
            mine = [it for it in key["items"] if it["sheet"] == s["of"]]
            if len(blocks) != len(mine):
                raise Stop(f"{main['file']} does not hold the key's {len(mine)} items")
            chosen = retest_items(key["items"], s["arm"], design.retest_n)
            new = [renumber(blocks[int(it["n"]) - 1], j, len(chosen)) for j, it in enumerate(chosen, 1)]
            files[paths.retest_dir / s["file"]] = sheet_text(m23g, code_, new, retest=True).encode("utf-8")
            files[paths.retest_dir / s["answers"]] = answer_template(code_, len(chosen), retest=True).encode("utf-8")
            listing[code_] = [it["n"] for it in chosen]
        old = record_of(recs, "retest_release")
        if old is not None and old["files"] != OrderedDict((p.name, sha256_bytes(b)) for p, b in files.items()):
            raise Stop("refused: other retest sheets were released earlier; send this report to Claude")
        problems, status = write_once(files)
        if problems:
            raise Stop("; ".join(problems))
        if old is None:
            old = OrderedDict([("format", SEAL_FORMAT), ("kind", "retest_release"), ("who", WHO),
                               ("files", OrderedDict((p.name, sha256_bytes(b)) for p, b in files.items())),
                               ("items", OrderedDict((code_, len(v)) for code_, v in listing.items())),
                               ("released_at", now_iso())])
            append_record(paths, old)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    for path, b in files.items():
        say(f"  {sha256_bytes(b)}  retest\\{path.name}  ({status[path]})")
    say(f"  released: {old['released_at']}")
    say("  NEXT: read the briefing again; label retest\\T6d_retest_A_llada.txt, then")
    say("  retest\\T6d_retest_B_dream.txt, in copies of the two retest answer sheets saved in")
    say("  returned\\; then --retest-check and --retest-seal, then --retest-compare.")
    say("=" * 78)
    save_report(report)
    return 0


def _retest_returned(paths: Paths) -> Tuple[Dict[str, int], dict]:
    recs = read_records(paths)
    rel = record_of(recs, "retest_release")
    if rel is None:
        raise Stop("no retest sheets yet: run --retest-sheets (14 days or more after the seal)")
    for name, sha in rel["files"].items():
        if file_sha(paths.retest_dir / name) != sha:
            raise Stop(f"retest\\{name} is changed or missing; run --retest-sheets to write it again")
    return dict(rel["items"]), rel


def run_retest_check(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    banner("check of the returned retest answer sheets")
    report = paths.report("stepT6d_retest_check.txt")
    try:
        n_of, _rel = _retest_returned(paths)
        got = read_returned(paths, RETEST_SHEETS, n_of, paths.returned)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    complete = True
    for code, (raw, labels, _n, problems) in got.items():
        s = RETEST_SHEETS[code]
        if raw is None:
            say(f"  sheet {code}: returned\\{s['answers']} is not there yet")
            complete = False
            continue
        say(f"  sheet {code}: returned\\{s['answers']}, sha256 {sha256_bytes(raw)}")
        if problems:
            complete = False
            for p in problems[:40]:
                say(f"      {p}")
        else:
            say(f"    read: {len(labels)} of {n_of[code]} letters")
    say("  STATUS: " + ("COMPLETE - run --retest-seal when you are sure." if complete
                        else "INCOMPLETE - fix what is listed, then run --retest-check again."))
    say("=" * 78)
    save_report(report)
    return 0 if complete else 1


def run_retest_seal(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    banner("seal of the retest answer sheets")
    report = paths.report("stepT6d_retest_seal.txt")
    try:
        n_of, rel = _retest_returned(paths)
        got = read_returned(paths, RETEST_SHEETS, n_of, paths.returned)
        for code, (raw, _l, _n, problems) in got.items():
            if raw is None or problems:
                raise Stop(f"retest sheet {code} is not complete; run --retest-check")
        files = OrderedDict((code, sha256_bytes(got[code][0])) for code in RETEST_SHEETS)
        recs = read_records(paths)
        old = record_of(recs, "retest_seal")
        if old is not None and old["files"] != files:
            raise Stop(f"refused: other files were sealed on {old['sealed_at']}; a sealed sheet is final")
        new = old is None
        if new:
            old = OrderedDict([("format", SEAL_FORMAT), ("kind", "retest_seal"), ("who", WHO),
                               ("files", files), ("release", rel["released_at"]), ("sealed_at", now_iso())])
            append_record(paths, old)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    for code, s in RETEST_SHEETS.items():
        say(f"  sheet {code}: returned\\{s['answers']}  sha256 {old['files'][code]}")
    say(f"  sealed : {old['sealed_at']}" + ("  (now)" if new else "  (earlier; the same files)"))
    say("  STATUS: PASS - run --retest-compare.")
    say("=" * 78)
    save_report(report)
    return 0


def run_retest_compare(paths: Optional[Paths] = None, pins: Optional[Pins] = None,
                       design: Optional[Design] = None) -> int:
    paths = paths or Paths()
    pins = pins or Pins()
    design = design or Design()
    banner("retest compare: Ankur against Ankur (D36)")
    report = paths.report("stepT6d_retest_compare.txt")
    try:
        c = compared(paths, pins, design)
        n_of, rel = _retest_returned(paths)
        seal_r = record_of(read_records(paths), "retest_seal")
        if seal_r is None:
            raise Stop("the retest sheets are not sealed yet: run --retest-seal")
        first = {(it["arm"], it["n"]): it for it in c.items}
        per_arm = OrderedDict()
        pooled_a, pooled_b = [], []
        for code, s in RETEST_SHEETS.items():
            path = paths.returned / s["answers"]
            if file_sha(path) != seal_r["files"][code]:
                raise Stop(f"returned\\{s['answers']} is not the file sealed on {seal_r['sealed_at']}")
            chosen = retest_items(c.key["items"], s["arm"], design.retest_n)
            labels, _notes, problems = parse_answers(path.read_bytes(), s["sheet_id"], len(chosen))
            if problems:
                raise Stop("the sealed retest answers do not parse: " + "; ".join(problems[:3]))
            a = [first[(s["arm"], it["n"])]["label"] for it in chosen]
            b = [labels[j] for j in range(1, len(chosen) + 1)]
            pooled_a += a
            pooled_b += b
            per_arm[s["arm"]] = OrderedDict([("items", len(chosen)), ("kappa", kappa_items(a, b, design.draws)),
                                             ("table", table_of(a, b).astype(int).tolist())])
        pooled = kappa_items(pooled_a, pooled_b, design.draws)
        out = json_bytes(_json_ready(OrderedDict([
            ("format", RETEST_RESULTS_FORMAT), ("prereg", PREREG + " (D36: no gate)"),
            ("seal", OrderedDict([("first", c.seal["sealed_at"]), ("retest", seal_r["sealed_at"])])),
            ("arms", per_arm), ("pooled", pooled)])))
        problems, _s = write_once(OrderedDict([(paths.retest_results, out)]))
        if problems:
            raise Stop("; ".join(problems))
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(report)
        return 2
    say(f"  first seal {c.seal['sealed_at']}; retest seal {seal_r['sealed_at']}")
    for arm, r in per_arm.items():
        k = r["kappa"]
        say(f"  {arm:6}: intra-rater kappa {ci_text(k)} ({k['agree'][0]} of {k['agree'][1]} the same letter)")
        say("          " + f"{'first vs retest':16}" + "".join(f"{x:>4}" for x in LETTERS))
        for i, x in enumerate(LETTERS):
            say(f"          {x:16}" + "".join(f"{v:4d}" for v in r["table"][i]))
    say(f"  pooled: intra-rater kappa {ci_text(pooled)} ({pooled['agree'][0]} of {pooled['agree'][1]})")
    say("  No gate (D36). Send this report to Claude.")
    say(f"  FILE {paths.retest_results.name}  sha256 {file_sha(paths.retest_results)}")
    say("=" * 78)
    save_report(report)
    return 0


# ===========================================================================
# Tests (invented items, answers and trajectories only)
# ===========================================================================

class StubTokenizer:
    """Characters as token ids; eos and mask ids outside that range."""
    eos_token_id = 900001
    mask_token_id = 900002
    special = "<|eot_id|>"

    def encode_text(self, text: str) -> List[int]:
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = []
        for t in ids:
            t = int(t)
            if t in (self.eos_token_id, self.mask_token_id):
                out.append("" if skip_special_tokens else self.special)
            else:
                out.append(chr(t))
        return "".join(out)

    def batch_decode(self, rows, skip_special_tokens: bool = False) -> List[str]:
        return [self.decode(r, skip_special_tokens) for r in rows]


EOS, MASK = StubTokenizer.eos_token_id, StubTokenizer.mask_token_id
R0 = 40                                        # positions are revealed from round 40 on


def make_traj(arm: str, qid: str, question: str, final_text: str,
              phases: Sequence[Tuple[int, int, str]] = (), ents: Optional[np.ndarray] = None):
    """A trajectory whose rounds R0.. predict `final_text` and whose earlier
    rounds predict the texts of `phases` ((first, last, text)); position i is
    revealed during round R0 + i (at most the last round), so the reconstruction
    holds."""
    steps, gl = config.DENOISING_STEPS, config.GEN_LENGTH
    tok = StubTokenizer()

    def ids_of(text: str) -> List[int]:
        return (tok.encode_text(text) + [EOS] * gl)[:gl]

    final = np.array(ids_of(final_text), np.int32)
    pred = np.tile(final, (steps, 1)).astype(np.int32)
    for a, b, text in phases:
        assert b < R0
        pred[a:b + 1] = ids_of(text)
    mask = np.ones((steps, gl), np.uint8)
    for i in range(gl):
        r = min(steps - 1, R0 + i)
        mask[r + 1:, i] = 0
    entropy = np.zeros((steps, gl), np.float32) if ents is None else ents.astype(np.float32)
    return logging_patch.Trajectory(
        pred_ids=pred, pred_probs=np.full((steps, gl), 0.9, np.float32), entropy=entropy,
        mask_state=mask, final_ids=final, question=question, question_id=qid,
        prompt_ids=[1, 2, 3], model_id=MODEL_ID[arm], quant_config="0 (stub)",
        seed=tp.seed_for(qid), steps=steps, gen_length=gl,
        block_length=config.BLOCK_LENGTH if arm == "llada" else gl, temperature=0.0,
        mask_id=MASK, eos_id=EOS, vocab_size=1000000, elapsed_s=0.01)


def _term(qid, domain, question, golds):
    return {"qid": qid, "domain": domain, "subdomain": "x", "question": question,
            "gold_answers": golds, "answer_type": "term", "numeric_value": None, "unit": None,
            "tolerance": None, "source": {"kind": "grounded", "title": f"TITLE-{qid}"}}


def _num(qid, domain, question, gold, unit, tol):
    it = _term(qid, domain, question, [gold, f"{gold} {unit}"])
    it.update(answer_type="number", numeric_value=float(gold), unit=unit, tolerance=tol)
    it["source"] = {"kind": "computed"}
    return it


def _code(qid, question, output):
    it = _term(qid, "programming", question, [output])
    it.update(answer_type="code_output")
    it["source"] = {"kind": "executed"}
    return it


def _fixture() -> List[dict]:
    """Invented items: 6 per (domain, kind) stratum, so that S1 (k = 4 in the
    tests) leaves two out of each. Every question and gold carries a SECRET
    marker for A6."""
    out = []
    for i in range(6):
        out.append(_term(f"phy_{70001 + i}", "physics",
                         f"SECRETQ phy {i} which invented quantity glows under pressure?",
                         [f"Zorbium{i}x", f"zorbium {i} x"]))
        out.append(_term(f"bio_{70001 + i}", "biology",
                         f"SECRETQ bio {i} which invented organelle stores light?", [f"Quuxome{i}z"]))
        out.append(_num(f"phy_{80001 + i}", "physics",
                        f"SECRETQ num {i} what energy in kJ does the invented engine use?",
                        f"{12 + i}.5", "kJ", 0.05))
        out.append(_code(f"prog_{90001 + i}", f"SECRETQ code {i} what does the invented program print?",
                         f"[{i}, 4, 9]" if i % 2 == 0 else f"[{i}]"))     # "[1]": untestable for gate 2
    return out


# Scenario per S1 position (sorted qid order), shifted per arm; "correct" answers are
# right by the matcher, every other is wrong in its own way.
SCENARIOS = ("locked", "inter", "incons", "echo", "degen", "empty", "correct", "locked",
             "incons", "locked", "inter", "incons", "locked", "correct", "incons", "locked")


def scenario_traj(arm: str, it: dict, sc: str):
    q, question, gold = it["qid"], it["question"], it["gold_answers"][0]
    wrong = {"term": "SECRETA Frobnium is my guess.", "number": "SECRETA about 99.9 kJ",
             "code": "SECRETA (7, 7)"}[tm.rule_of(it)]
    if sc == "correct":
        text = {"term": f"SECRETA It is {gold}.", "number": f"SECRETA roughly {gold} kJ",
                "code": f"SECRETA It prints {gold}"}[tm.rule_of(it)]
        return make_traj(arm, q, question, text)
    if sc == "locked":
        return make_traj(arm, q, question, wrong)
    if sc == "inter":
        return make_traj(arm, q, question, wrong, phases=[(3, 20, f"SECRETA held {gold} for a while")])
    if sc == "incons":
        alts = [(0, 9, "qqqq rrrr SECRETB"), (10, 19, "ssss tttt SECRETB"), (20, 29, "uuuu vvvv SECRETB"),
                (30, 39, "wwww yyyy SECRETB")]
        return make_traj(arm, q, question, wrong, phases=alts)
    if sc == "echo":
        words = question.split()
        k = next(k for k in range(1, len(words) + 1) if len(gm.normalise(" ".join(words[:k])).split()) >= 6)
        return make_traj(arm, q, question, " ".join(words[:k]))
    if sc == "degen":
        return make_traj(arm, q, question, ("SECRETA going on and on " * 4)[:64])
    if sc == "empty":
        return make_traj(arm, q, question, "")
    if sc == "lenient":                 # the gold's words in another order: M3 matches the final answer
        words = " ".join(reversed(it["gold_answers"][1].split()))
        return make_traj(arm, q, question, f"SECRETA {words}", phases=[(3, 20, f"SECRETA held {gold} for a while")])
    raise ValueError(sc)


class _Tree:
    """A temporary repo: the invented batch, T5c's items file, T6b's
    trajectories, manifests and answers, T6c's results and key, and copies of
    the four step scripts."""

    def __init__(self, case: unittest.TestCase, alloc: Optional["OrderedDict[str, int]"] = None,
                 retest_n: int = 3, certified: Tuple[bool, bool] = (True, True)):
        self.tmp = tempfile.TemporaryDirectory()
        case.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.root = root
        self.paths = Paths(data_dir=root / "data", out_dir=root / "outputs", scripts_dir=root / "scripts",
                           batch=root / "data" / "techqa" / "drafts" / "t4_batch1.jsonl")
        for tag in SCRIPTS:
            src = REPO_ROOT / "scripts" / SCRIPTS[tag][0]
            dst = self.paths.script(tag)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
        for pt in (mock.patch.object(tp, "K_DEFAULT", 4), mock.patch.object(tp, "K_BY_STRATUM", {})):
            pt.start()
            case.addCleanup(pt.stop)
        self.items = _fixture()
        write_atomic(self.paths.batch_path(), jsonl_bytes(self.items))
        self.s1 = sorted(tp.draw_s1(self.items))
        by_qid = {it["qid"]: it for it in self.items}
        self.by_qid = by_qid
        self.invalid = [next(q for q in self.s1 if q.startswith("bio_"))]
        rows = [{"kind": "header", "format": T5C_FORMAT}]
        rows += [{"qid": q, "s1": True, "status": "invalid" if q in self.invalid else "valid"} for q in self.s1]
        b = jsonl_bytes(rows)
        write_atomic(self.paths.t5c_items, b)
        write_atomic(self.paths.t5c_manifest, f"{sha256_bytes(b)}  data/techqa/checks/t5c_items.jsonl\n".encode())
        self.frame = [q for q in self.s1 if q not in self.invalid]
        self.scenario: Dict[Tuple[str, str], str] = {}
        tok = StubTokenizer()
        verdicts = {}
        for a, arm in enumerate(ARMS):
            body, man = [], []
            lenient = next(q for q in self.s1 if q.startswith("phy_7") and q in self.frame
                           and SCENARIOS[(self.s1.index(q) + 3 * a) % len(SCENARIOS)] != "correct")
            for i, q in enumerate(self.s1):
                sc = "lenient" if q == lenient else SCENARIOS[(i + 3 * a) % len(SCENARIOS)]
                self.scenario[(arm, q)] = sc
                it = by_qid[q]
                traj = scenario_traj(arm, it, sc)
                path = tp.traj_path(arm, it, roots={k: self.paths.data_dir / Path(v).relative_to(config.DATA_DIR)
                                                    for k, v in tp.TRAJ_ROOTS.items()})
                traj.save(path)
                answer = gm.final_answer(traj.final_ids, tok)
                lab = features.label_measures(traj)
                body.append({"qid": q, "dataset": "techqa_" + it["domain"], "arm": arm, "answer": answer,
                             "n_content": int(lab.get("n_content", 0)),
                             "truncated": bool(lab.get("truncated", False))})
                man.append({"qid": q, "dataset": "techqa_" + it["domain"],
                            "question_sha256": tp.question_sha256(it["question"].strip()),
                            "prompt_sha256": "x",
                            "file": tp.traj_path(arm, it).relative_to(config.DATA_DIR).as_posix(),
                            "npz_sha256": sha256_bytes(path.read_bytes()), "seed": tp.seed_for(q),
                            "elapsed_s": 0.01})
            write_atomic(self.paths.answers(arm), jsonl_bytes(
                [{"format": ANSWERS_FORMAT, "arm": arm, "n": len(body), "note": "x"}] + body))
            write_atomic(self.paths.manifest(arm), json_bytes(
                {"format": MANIFEST_FORMAT, "arm": arm, "items": man}))
            verdicts[arm] = {r["qid"]: tm.match(by_qid[r["qid"]], r["answer"]) for r in body
                             if r["qid"] in self.frame}
        self.write_t6c(verdicts, certified)
        self.pins = Pins(batch=None, s1=None, answers=None, manifests=None, scripts=None, objects=True)
        self.design = Design(alloc=alloc or OrderedDict([("L", 3), ("I", 2), ("C", 2), ("X", 2)]),
                             retest_n=retest_n, draws=400)

    def write_t6c(self, verdicts, certified=(True, True)):
        shas = OrderedDict()
        shas["t4_batch1.jsonl"] = file_sha(self.paths.batch_path())
        shas["S1 qids"] = tp.qids_digest(self.s1)
        shas["t5c_items.jsonl"] = file_sha(self.paths.t5c_items)
        shas["frame qids"] = tp.qids_digest(self.frame)
        for arm in ARMS:
            shas[f"t6b_answers_{arm}.jsonl"] = file_sha(self.paths.answers(arm))
        shas["matcher code digest"] = MATCHER_DIGEST
        key_items = []
        for arm in ARMS:
            wrong = sorted(q for q, v in verdicts[arm].items() if not v.correct)
            key_items += [{"n": f"{i:03d}", "arm": arm, "qid": q, "verdict": "wrong"}
                          for i, q in enumerate(wrong[:2], 1)]
        key = json_bytes({"format": T6C_KEY_FORMAT, "items": key_items})
        write_atomic(self.paths.t6c_key, key)
        arms = OrderedDict()
        for a, arm in enumerate(ARMS):
            cnt = Counter((v.rule, "correct" if v.correct else "wrong") for v in verdicts[arm].values())
            arms[arm] = {"frame": len(self.frame),
                         "strata": {f"{t}/{v}": {"N": cnt[(t, v)], "k": 0} for t in TYPES
                                    for v in ("correct", "wrong")},
                         "passed": certified[a], "result": "PASSES" if certified[a] else "FAILS (below 0.90)"}
        res = {"format": T6C_RESULTS_FORMAT, "matcher": {"version": MATCHER_VERSION,
                                                         "code_digest": MATCHER_DIGEST},
               "inputs": shas, "sheet": {"sha256": "s", "key_sha256": sha256_bytes(key)},
               "arms": arms, "certified": all(certified)}
        write_atomic(self.paths.t6c_results, json_bytes(res))

    def run(self, fn, *args, **kw):
        QUIET[0] = True
        try:
            return fn(*args, paths=self.paths, **kw)
        finally:
            QUIET[0] = False

    def build(self):
        return self.run(run_build, pins=self.pins, design=self.design,
                        tokenizers=lambda arm: StubTokenizer())

    def report(self, name: str) -> str:
        return self.paths.report(name).read_text(encoding="utf-8")

    def key(self) -> dict:
        return json.loads(self.paths.key.read_text(encoding="utf-8"))

    def fill(self, change: Optional[Dict[Tuple[str, int], str]] = None, retest: bool = False,
             crlf: bool = True) -> None:
        """Answer every item with the rule's letter, except the (sheet code, n)
        in `change`."""
        key = self.key()
        sheets = RETEST_SHEETS if retest else SHEETS
        folder = self.paths.retest_dir if retest else self.paths.outbox
        for code, s in sheets.items():
            if retest:
                mine = retest_items(key["items"], s["arm"], self.design.retest_n)
            else:
                mine = [it for it in key["items"] if it["sheet"] == code]
            letters = {j: it["stratum"] for j, it in enumerate(mine, 1)}
            lines = (folder / s["answers"]).read_text(encoding="utf-8").split("\n")
            out = []
            for ln in lines:
                m = re.match(r"^(\d{3}) \[ \]", ln)
                if m:
                    n = int(m.group(1))
                    x = (change or {}).get((code, n), letters[n])
                    ln = f"{n:03d} [{x}]  note: SECRETN {n}, with a comma"
                out.append(ln)
            write_atomic(self.paths.returned / s["answers"], ("\r\n" if crlf else "\n").join(out).encode("utf-8"))


SECRETS = ("SECRETQ", "SECRETA", "SECRETB", "SECRETN", "Zorbium", "zorbium", "Quuxome", "TITLE-")


class TestCode(unittest.TestCase):

    def test_pins_and_objects(self):
        self.assertEqual(tm.VERSION, MATCHER_VERSION)
        self.assertEqual(tm.code_digest_of(Path(tm.__file__).read_bytes()), MATCHER_DIGEST)
        self.assertEqual(rule_problems(), [])
        for tag, (name, pin, _w) in SCRIPTS.items():
            path = REPO_ROOT / "scripts" / name
            if path.exists():
                self.assertEqual(content_sha(path), pin, name)
        code = load_code(Paths(), Pins())
        self.assertEqual(sha256_bytes(code.m23g.BRIEFING.encode("utf-8")), BRIEFING_23G_SHA256)

    def test_rule_lock_catches_changes(self):
        with mock.patch.dict(lfm.CUTS["llada"], {"s_cut": 0.27}):
            self.assertTrue(any("CUTS" in p for p in rule_problems()))

        def classify(row, arm):                                  # another body
            return "locked_in"
        with mock.patch.object(lfm, "classify", classify):
            self.assertTrue(any("classify is not" in p for p in rule_problems()))
        with mock.patch.object(gm, "MIN_GOLD_CHARS", 3):
            self.assertTrue(any("constants" in p for p in rule_problems()))
        with mock.patch.dict(lfm.MODE_TO_LETTER, {"echo": "C"}):
            self.assertTrue(rule_problems())
        tree = _Tree(self)
        path = tree.paths.script("18f")
        path.write_bytes(path.read_bytes() + b"\n# edited\n")
        with self.assertRaises(Stop):
            load_code(tree.paths, Pins())
        p2 = tree.paths.script("17a")                                          # CRLF alone is fine
        p2.write_bytes(p2.read_bytes().replace(b"\n", b"\r\n"))
        self.assertEqual(content_sha(p2), SCRIPTS["17a"][1])

    def test_overlap_functions_agree(self):
        code = load_code(Paths(), Pins())
        pairs = [("The capital is Canberra", "What is the capital of Australia?"),
                 ("", "Which gas?"), ("what is the capital of australia", "What is the capital of Australia?"),
                 ("Roger O. Egeberg was assistant secretary for health and", "Who was assistant secretary for health and science under Nixon?")]
        for a, q in pairs:
            self.assertEqual(code.m17["llada"].question_overlap(a, q), code.m17["dream"].question_overlap(a, q))
            self.assertEqual(code.m17["llada"].max_copied_run(a, q), code.m17["dream"].max_copied_run(a, q))
        self.assertEqual(code.m17["llada"].question_overlap("", "x"), 1.0)
        self.assertEqual(code.m17["llada"].max_copied_run(pairs[3][0], pairs[3][1]), 6)


class TestRule(unittest.TestCase):

    def test_scenarios_give_their_modes(self):
        code = load_code(Paths(), Pins())
        tok = StubTokenizer()
        it = _term("phy_70001", "physics", "SECRETQ which invented quantity glows under pressure today?",
                   ["Zorbium1x"])
        rec = data._norm_techqa(it)
        want = {"locked": "locked_in", "inter": "interleaving", "incons": "inconsistent", "echo": "echo",
                "degen": "degenerate", "lenient": "locked_in"}
        it = dict(it, gold_answers=["Zorbium1x", "zorbium 1 x"])
        rec = data._norm_techqa(it)
        for arm in ARMS:
            for sc, mode in want.items():
                traj = scenario_traj(arm, it, sc)
                answer = gm.final_answer(traj.final_ids, tok)
                self.assertFalse(tm.match(it, answer).correct, sc)
                lab = features.label_measures(traj)
                shadow = gm.shadow_texts(traj.pred_ids, EOS, MASK, tok)
                entry = code.m18f.gold_all_rules(shadow, answer, rec.gold_answers)["M3"]
                row = dict(stable_top3=lab["stable_top3"], cands_top3=lab["cands_top3"],
                           truncated=lab["truncated"],
                           q_overlap=code.m17[arm].question_overlap(answer, rec.question),
                           copy_run=code.m17[arm].max_copied_run(answer, rec.question),
                           gold_testable=entry[1], gold_ever=code.m18f.held_and_dropped(entry))
                self.assertEqual(lfm.classify_calibrated(row, arm, "techqa_physics", allow_uncalibrated=True),
                                 mode, (arm, sc, row))
                self.assertTrue(np.array_equal(traj.reconstruct_final(), traj.final_ids))
                if sc == "lenient":                     # held, but the final answer matches under M3
                    self.assertTrue(entry[0] >= 0 and entry[2])
            self.assertEqual(features.label_measures(scenario_traj(arm, it, "empty")), {})
        with self.assertRaises(ValueError):
            lfm.classify_calibrated(row, "llada", "techqa_physics")

    def test_allocation(self):
        full = {h: 50 for h in LETTERS}
        self.assertEqual(allocate(full), (ALLOCATION, 0))
        k, left = allocate({"L": 50, "I": 4, "C": 50, "X": 3})          # 6 + 5 unused -> L
        self.assertEqual((k["L"], k["I"], k["C"], k["X"], left), (41, 4, 12, 3, 0))
        k, left = allocate({"L": 33, "I": 4, "C": 50, "X": 3})          # L full at 33 -> C
        self.assertEqual((k["L"], k["C"], left), (33, 20, 0))
        k, left = allocate({"L": 20, "I": 50, "C": 50, "X": 50})        # L short: its slots go to C
        self.assertEqual((k["L"], k["I"], k["C"], k["X"], left), (20, 10, 22, 8, 0))
        k, left = allocate({"L": 5, "I": 2, "C": 6, "X": 1})            # too few: all taken
        self.assertEqual((sum(k.values()), left), (14, 46))
        self.assertEqual(sum(ALLOCATION.values()), 60)

    def test_briefing_is_23gs_without_marks(self):
        code = load_code(Paths(), Pins())
        text = briefing_text(code.m23g, 60)
        how, order = briefing_parts(code.m23g)
        self.assertIn(how, code.m23g.BRIEFING)
        self.assertIn(order, code.m23g.BRIEFING)
        self.assertIn(how + order, text)
        for gone in ("OPTIONAL MARKS", "marks [", "annotator", "labmate", "step23g", "F and B", "mark F"):
            self.assertNotIn(gone, text)
        self.assertTrue(all(ord(ch) < 128 for ch in text))
        self.assertEqual(sha256_bytes(text.encode("utf-8")), T6D_BRIEFING_SHA256)
        self.assertLessEqual(max(len(ln) for ln in text.split("\n")), 78)

    def test_render_is_23gs_item(self):
        code = load_code(Paths(), Pins())
        m23g = code.m23g
        tok = StubTokenizer()
        it = _term("phy_70002", "physics", "SECRETQ phy which invented quantity?", ["Zorbium2x", "zb2"])
        rec = data._norm_techqa(it)
        traj = scenario_traj("llada", it, "inter")
        shadow = gm.shadow_texts(traj.pred_ids, EOS, MASK, tok)
        answer = gm.final_answer(traj.final_ids, tok)
        ours = render_block(m23g, 7, 60, "techqa_physics", rec, answer, shadow)
        theirs = m23g.render_item(7, 60, "triviaqa", rec.question, rec.gold_answers, answer, shadow)
        self.assertEqual(len(ours), len(theirs))
        diff = [i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b]
        self.assertEqual([ours[i] for i in diff],
                         [ours[1], LAST_HEAD_T6D])
        self.assertTrue(ours[1].startswith("  ITEM 007 / 060") and ours[1].endswith("physics"))
        self.assertEqual(theirs[diff[1]], m23g.LAST_HEAD)             # restored after rendering
        self.assertEqual(m23g.DS_NAME, {"triviaqa": "TriviaQA", "hotpotqa": "HotpotQA"})
        self.assertTrue(any(ln.endswith(m23g.MARK) for ln in ours))   # the gold is marked
        # a sheet splits back into its blocks, and a block renumbers in place
        text = sheet_text(m23g, "A", [ours, ours])
        head, blocks, tail = split_blocks(text, m23g.WIDTH)
        self.assertEqual(blocks, [ours, ours])
        self.assertEqual(tail[1], "  END OF SHEET A - 2 items")
        r = renumber(ours, 3, 20)
        self.assertEqual(r[1][:16], "  ITEM 003 / 020")
        self.assertEqual(len(r[1]), len(ours[1]))
        self.assertEqual(r[2:], ours[2:])

    def test_lock_sheets(self):
        code = load_code(Paths(), Pins())
        m23g = code.m23g

        def sheet(question: str):
            rec = data._norm_techqa(_term("phy_70003", "physics", question, ["Zorbium3x"]))
            block = render_block(m23g, 1, 1, "techqa_physics", rec, "SECRETA no", ["a", "b", "c"])
            return sheet_text(m23g, "A", [block]), [block]
        text, blocks = sheet("SECRETQ which?")
        self.assertEqual(lock_sheets(m23g, {"A": text}, {"A": blocks}, ["phy_70003"]), [])
        for question, what in (("SECRETQ which phy_70003?", "forbidden"), ("SECRETQ which stable_top3?", "forbidden")):
            t, b = sheet(question)
            got = lock_sheets(m23g, {"A": t}, {"A": b}, ["phy_70003"])
            self.assertTrue(got and all(what in g for g in got), got)
        long_text = text.replace("  (unchanged):", "  (unchanged):" + " " * 100)
        got = lock_sheets(m23g, {"A": long_text}, {"A": blocks}, ["phy_70003"])
        self.assertTrue(got and all("characters" in g for g in got), got)
        other, _b = sheet("SECRETQ which other?")
        got = lock_sheets(m23g, {"A": other}, {"A": blocks}, ["phy_70003"])
        self.assertTrue(got and all("read back" in g for g in got), got)

    def test_answer_sheets_parse(self):
        tpl = answer_template("A", 3)
        lines = tpl.split("\n")
        filled = "\n".join(re.sub(r"^(\d{3}) \[ \]", lambda m: f"{m.group(1)} [l]", ln) for ln in lines)
        labels, notes, problems = parse_answers(filled.encode("utf-8"), "T6d-A-llada", 3)
        self.assertEqual((labels, problems), ({1: "L", 2: "L", 3: "L"}, []))
        self.assertEqual(parse_answers(filled.encode("utf-16"), "T6d-A-llada", 3)[2], [])
        self.assertEqual(parse_answers(b"\xef\xbb\xbf" + filled.replace("\n", "\r\n").encode(), "T6d-A-llada", 3)[2], [])
        bad = filled.replace("002 [l]", "002 [LC]").replace("003 [l]  note:", "003 [  note:")
        probs = parse_answers(bad.encode(), "T6d-A-llada", 3)[2]
        self.assertTrue(any("002" in p and "not one of" in p for p in probs))
        self.assertTrue(any("003" in p and "changed" in p for p in probs))
        probs = parse_answers((filled + "\n001 [C]  note:\n004 [C]  note:").encode(), "T6d-A-llada", 3)[2]
        self.assertTrue(any("appears twice" in p for p in probs))
        self.assertTrue(any("item 4" in p for p in probs))
        probs = parse_answers(filled.encode(), "T6d-B-dream", 3)[2]
        self.assertTrue(any("not the answer sheet" in p for p in probs))
        probs = parse_answers(filled.replace("001 [l]  note:\n", "").encode(), "T6d-A-llada", 3)[2]
        self.assertTrue(any("missing: 001" in p for p in probs))
        empty = parse_answers(tpl.encode(), "T6d-A-llada", 3)[2]
        self.assertEqual(sum("has no letter" in p for p in empty), 3)


class TestStatistics(unittest.TestCase):

    def test_kappa_by_hand(self):
        t = np.array([[20, 5, 0, 0], [10, 15, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertAlmostEqual(kappa_table(t), 0.4)
        t3 = np.array([[10, 2, 1, 0], [3, 8, 2, 1], [0, 1, 9, 2], [1, 0, 1, 6]], dtype=float)
        n = t3.sum()
        po = np.trace(t3) / n
        pe = sum(t3[i].sum() * t3[:, i].sum() for i in range(4)) / n ** 2
        self.assertAlmostEqual(kappa_table(t3), (po - pe) / (1 - pe))
        self.assertTrue(np.isnan(kappa_table(np.diag([5, 0, 0, 0]))))

    def test_survey_by_hand(self):
        rows = ([{"stratum": "L", "mode": "locked_in", "label": x} for x in "LLCX"]
                + [{"stratum": "C", "mode": "inconsistent", "label": x} for x in "CL"]
                + [{"stratum": "X", "mode": "echo", "label": "X"}])
        sizes = {"L": 40, "I": 0, "C": 100, "X": 1}                 # X taken whole: a census
        e = estimates(rows, sizes, 300)
        self.assertAlmostEqual(e["precision"]["locked_in"]["point"], 0.5)          # weights are constant
        self.assertEqual(e["precision"]["locked_in"]["raw"], (2, 4))
        # recall of locked_in: hand L is 2 items in L (weight 10) and 1 in C (weight 50)
        self.assertAlmostEqual(e["recall"]["locked_in"]["point"], 20 / (20 + 50))
        self.assertAlmostEqual(e["shares_hand"]["C"]["point"], (10 + 50) / 141)
        self.assertAlmostEqual(e["shares_hand"]["X"]["point"], (10 + 1) / 141)
        self.assertEqual(e["census"], ["X"])
        w = table_of(["L"] * 4 + ["C"] * 2 + ["X"], list("LLCXCLX"), [10] * 4 + [50] * 2 + [1])
        self.assertAlmostEqual(e["kappa_weighted"]["point"], kappa_table(w))
        self.assertAlmostEqual(e["kappa_unweighted"]["point"],
                               kappa_table(table_of(["L"] * 4 + ["C"] * 2 + ["X"], list("LLCXCLX"))))
        # the census is fixed: the echo precision has no spread
        self.assertEqual(e["precision"]["echo"]["ci"], (1.0, 1.0))
        lo, hi = e["precision"]["locked_in"]["ci"]
        self.assertTrue(lo < 0.5 < hi)
        # an independent bootstrap of the locked_in precision (plain indexing) gives the same draws
        rng = np.random.default_rng(SEED)
        idx_l = rng.integers(0, 4, size=(300, 4))
        vals = (np.array([1, 1, 0, 0])[idx_l].sum(axis=1)) / 4
        self.assertTrue(np.allclose(np.percentile(vals, [2.5, 97.5]), e["precision"]["locked_in"]["ci"]))
        # a census stratum with mixed labels has no spread; a resampled one does
        rows2 = ([{"stratum": "L", "mode": "locked_in", "label": x} for x in "LLCX"]
                 + [{"stratum": "I", "mode": "interleaving", "label": x} for x in "IC"])
        e2 = estimates(rows2, {"L": 40, "I": 2, "C": 0, "X": 0}, 300)
        self.assertEqual(e2["precision"]["interleaving"]["ci"], (0.5, 0.5))
        self.assertEqual(e2["census"], ["I"])
        # without one L item (the sensitivity): L's weight is N / (the items kept), 40 / 3
        e3 = estimates(rows2[1:], {"L": 40, "I": 2, "C": 0, "X": 0}, 300)
        self.assertAlmostEqual(e3["shares_hand"]["C"]["point"], (40 / 3 + 1) / 42)
        self.assertEqual(e3["strata_kept"]["L"], 3)
        # empty domains are counted: recall of interleaving has no hand I at all
        self.assertTrue(np.isnan(e["recall"]["interleaving"]["point"]))
        self.assertEqual(e["recall"]["interleaving"]["empty_draws"], 300)
        txt, ok = criterion("llada", e["precision"]["locked_in"])
        self.assertTrue(ok)
        self.assertIn("interval does not clear 0.385", txt)
        self.assertEqual(criterion("dream", OrderedDict([("point", 0.4), ("ci", (0.2, 0.6))])),
                         ("DOES NOT HOLD (below 0.407)", False))
        self.assertEqual(criterion("dream", OrderedDict([("point", 0.6), ("ci", (0.45, 0.7))])),
                         ("HOLDS", True))
        self.assertFalse(criterion("llada", OrderedDict([("point", float("nan")), ("ci", (0, 0))]))[1])
        self.assertEqual(criterion("llada", OrderedDict([("point", 0.385), ("ci", (0.39, 0.5))])),
                         ("HOLDS", True))                          # at least: the boundary passes
        self.assertEqual(criterion("llada", OrderedDict([("point", 0.385), ("ci", (0.385, 0.5))])),
                         ("HOLDS", True))

    def test_kappa_items_and_thresholds(self):
        a = list("LLLLCCCCXI")
        b = list("LLLCCCCXXI")
        k = kappa_items(a, b, 500)
        self.assertAlmostEqual(k["point"], kappa_table(table_of(a, b)))
        self.assertEqual(k["agree"], (8, 10))
        self.assertTrue(k["ci"][0] < k["point"] < k["ci"][1])
        self.assertEqual(THRESHOLD, {"llada": 0.385, "dream": 0.407})
        self.assertAlmostEqual(FACTQA["llada"]["precision"]["locked_in"][0] - 0.10, THRESHOLD["llada"])
        self.assertAlmostEqual(FACTQA["dream"]["precision"]["locked_in"][0] - 0.10, THRESHOLD["dream"])


class TestFlow(unittest.TestCase):

    def test_build_check_seal_compare_retest(self):
        tree = _Tree(self)
        p = tree.paths
        self.assertEqual(tree.run(run_compare, pins=tree.pins, design=tree.design), 2)
        self.assertEqual(tree.build(), 0, tree.report("stepT6d_build.txt"))
        rep = tree.report("stepT6d_build.txt")
        self.assertIn("RESULT: BUILT", rep)
        for name in [BRIEFING, INDEX] + [s["file"] for s in SHEETS.values()] + [s["answers"] for s in SHEETS.values()]:
            self.assertTrue((p.outbox / name).exists(), name)
        key = tree.key()
        # the draw: rule letters as strata, the first k by the registered hash, sheet order by hash
        mrows = {arm: {} for arm in ARMS}
        for r in read_jsonl(p.measures.read_bytes())[1:]:
            mrows[r["arm"]][r["qid"]] = r
        untestable = 0
        for arm in ARMS:
            wrong = sorted(q for q in tree.frame if tree.scenario[(arm, q)] != "correct")
            self.assertEqual(sorted(mrows[arm]), wrong)
            for q, r in mrows[arm].items():
                sc = tree.scenario[(arm, q)]
                testable = bool(gm.targets(tree.by_qid[q]["gold_answers"], "M3"))
                want = {"locked": "locked_in", "inter": "interleaving" if testable else "locked_in",
                        "incons": "inconsistent", "echo": "echo", "degen": "degenerate", "empty": None,
                        "lenient": "locked_in"}[sc]
                self.assertEqual(r["mode"], want, (arm, q, sc))
                self.assertEqual(r["empty"], sc == "empty")
                self.assertEqual(r["lenient_correct"], True if sc == "lenient" else (None if sc == "empty" else False))
                self.assertEqual(r["gold_ever"], None if sc == "empty" else (sc == "inter" and testable))
                self.assertEqual(r["gold_testable"], None if sc == "empty" else testable)
                untestable += int(sc != "empty" and not testable)
            c = key["arms"][arm]["counts"]
            self.assertEqual(c["empty"], sum(1 for q in wrong if tree.scenario[(arm, q)] == "empty"))
            self.assertEqual((c["wrong"], c["unknown"], c["measured"]), (len(wrong), 0, len(wrong) - c["empty"]))
            mine = [it for it in key["items"] if it["arm"] == arm]
            for h in LETTERS:
                members = sorted(q for q, r in mrows[arm].items() if r["letter"] == h)
                k = key["arms"][arm]["strata"][h]["k"]
                want = sorted(members, key=lambda q: rank_key(DRAW_SEED, arm, q))[:k]
                self.assertEqual(sorted(it["qid"] for it in mine if it["stratum"] == h), sorted(want))
            order = [rank_key(ORDER_SEED, arm, it["qid"]) for it in mine]
            self.assertEqual(order, sorted(order))
            self.assertNotIn(None, [it["mode"] for it in mine])
        self.assertGreater(untestable, 0)
        # the sheets: 23g's blocks, no qid, no measure; the domain in the head
        sheet_a = (p.outbox / SHEETS["A"]["file"]).read_text(encoding="utf-8")
        for it in key["items"]:
            self.assertNotIn(it["qid"], sheet_a)
        self.assertIn("THE FOUR LABELS", sheet_a)
        self.assertIn("SECRETQ", sheet_a)
        self.assertNotIn("(for mark F)", sheet_a)
        # A6 in the build report
        for s in SECRETS:
            self.assertNotIn(s, rep)
        for it in key["items"]:
            self.assertNotIn(it["qid"], rep)
        # a rerun writes nothing new; a changed file stops it
        before = {x: x.read_bytes() for x in p.t6d.rglob("*") if x.is_file()}
        self.assertEqual(tree.build(), 0)
        self.assertIn("(unchanged)", tree.report("stepT6d_build.txt"))
        self.assertEqual({x: x.read_bytes() for x in p.t6d.rglob("*") if x.is_file()}, before)
        kb0 = p.key.read_bytes()
        p.key.write_bytes(kb0 + b" ")
        self.assertEqual(tree.build(), 2)
        self.assertIn("DIFFERENT content", tree.report("stepT6d_build.txt"))
        self.assertEqual(p.key.read_bytes(), kb0 + b" ")
        p.key.write_bytes(kb0)
        # the laptop: check-return before anything is filled
        self.assertEqual(tree.run(run_check), 1)
        self.assertIn("is not there yet", tree.report("stepT6d_check.txt"))
        self.assertEqual(tree.run(run_seal), 2)
        # answers: the rule's letter everywhere, except two LLaDA L items marked C and one Dream X marked L
        a_items = [it for it in key["items"] if it["sheet"] == "A"]
        b_items = [it for it in key["items"] if it["sheet"] == "B"]
        l_items = [int(it["n"]) for it in a_items if it["stratum"] == "L"]
        x_items = [int(it["n"]) for it in b_items if it["stratum"] == "X"]
        change = {("A", l_items[0]): "C", ("A", l_items[1]): "C", ("B", x_items[0]): "L"}
        tree.fill(change)
        self.assertEqual(tree.run(run_check), 0, tree.report("stepT6d_check.txt"))
        self.assertEqual(tree.run(run_seal), 0)
        self.assertEqual(tree.run(run_seal), 0)                               # the same files again
        sealed = (p.returned / SHEETS["A"]["answers"]).read_bytes()
        (p.returned / SHEETS["A"]["answers"]).write_bytes(sealed + b"\r\n")
        self.assertEqual(tree.run(run_seal), 2)                               # a sealed sheet is final
        self.assertEqual(tree.run(run_compare, pins=tree.pins, design=tree.design), 2)
        (p.returned / SHEETS["A"]["answers"]).write_bytes(sealed)
        self.assertEqual(tree.run(run_compare, pins=tree.pins, design=tree.design), 0,
                         tree.report("stepT6d_compare.txt"))
        res = json.loads(p.results.read_text(encoding="utf-8"))
        rl = res["arms"]["llada"]["estimates"]["precision"]["locked_in"]
        k_l = key["arms"]["llada"]["strata"]["L"]["k"]
        self.assertEqual(rl["raw"], [k_l - 2, k_l])
        self.assertAlmostEqual(rl["point"], round((k_l - 2) / k_l, 6))
        rd = res["arms"]["dream"]["estimates"]["precision"]
        self.assertEqual(rd["locked_in"]["point"], 1.0)
        n_x = key["arms"]["dream"]["strata"]["X"]["k"]
        self.assertEqual(rd["X (echo + degenerate)"]["raw"], [n_x - 1, n_x])
        self.assertEqual(res["transfer"]["dream"], True)
        on_t6c = {(r["arm"], r["qid"]) for r in json.loads(p.t6c_key.read_text())["items"]}
        self.assertEqual(res["arms"]["llada"]["also_on_t6c_sheet"],
                         sum(1 for it in a_items if ("llada", it["qid"]) in on_t6c))
        for arm in ARMS:
            t6e = res["arms"][arm]["t6e_inputs"]
            n_l = sum(1 for r in mrows[arm].values() if r["mode"] == "locked_in")
            n_c = sum(1 for r in mrows[arm].values() if r["mode"] == "inconsistent")
            self.assertAlmostEqual(t6e["s_L_rule_among_all_wrong"], round(n_l / len(mrows[arm]), 6))
            self.assertAlmostEqual(t6e["s_C_rule_among_all_wrong"], round(n_c / len(mrows[arm]), 6))
            self.assertAlmostEqual(t6e["e_matcher_wrong_share"], round(len(mrows[arm]) / len(tree.frame), 6))
        rep = tree.report("stepT6d_compare.txt")
        self.assertIn("CRITERION (D35)", rep)
        for s in SECRETS:
            self.assertNotIn(s, rep)
        labels = read_jsonl(p.labels.read_bytes())
        self.assertEqual(len(labels) - 1, len(key["items"]))
        self.assertTrue(all(r["note"].startswith("SECRETN") for r in labels[1:]))
        files = {x: x.read_bytes() for x in (p.results, p.labels)}
        self.assertEqual(tree.run(run_compare, pins=tree.pins, design=tree.design), 0)
        self.assertEqual({x: x.read_bytes() for x in files}, files)
        # a changed worksheet in out stops --compare
        sheet_b = (p.outbox / SHEETS["B"]["file"]).read_bytes()
        (p.outbox / SHEETS["B"]["file"]).write_bytes(sheet_b.replace(b"SECRETQ", b"SECRETX", 1))
        self.assertEqual(tree.run(run_compare, pins=tree.pins, design=tree.design), 2)
        self.assertIn("download the packet again", tree.report("stepT6d_compare.txt"))
        (p.outbox / SHEETS["B"]["file"]).write_bytes(sheet_b)
        # a tampered key or measures file stops --compare
        kb = p.key.read_bytes()
        p.key.write_bytes(kb.replace(b'"stratum": "L"', b'"stratum": "C"', 1))
        self.assertEqual(tree.run(run_compare, pins=tree.pins, design=tree.design), 2)
        self.assertIn("is not the key's", tree.report("stepT6d_compare.txt"))
        p.key.write_bytes(kb)
        mb = p.measures.read_bytes()
        p.measures.write_bytes(mb.replace(b'"locked_in"', b'"inconsistent"', 1))
        self.assertEqual(tree.run(run_compare, pins=tree.pins, design=tree.design), 2)
        p.measures.write_bytes(re.sub(rb'"stable_top3": ([0-9.]+)', rb'"stable_top3": 0.123', mb, count=1))
        self.assertEqual(tree.run(run_compare, pins=tree.pins, design=tree.design), 2)
        self.assertIn("not the file the key was built with", tree.report("stepT6d_compare.txt"))
        p.measures.write_bytes(mb)
        t6k = p.t6c_key.read_bytes()
        p.t6c_key.write_bytes(t6k + b" ")
        self.assertEqual(tree.run(run_compare, pins=tree.pins, design=tree.design), 2)
        self.assertIn("t6c_key.json is not the key", tree.report("stepT6d_compare.txt"))
        p.t6c_key.write_bytes(t6k)
        idx = (p.outbox / INDEX).read_bytes()
        (p.outbox / INDEX).write_bytes(idx.replace(b"T6d_briefing.txt", b"T6d_brief.txt", 1))
        self.assertEqual(tree.run(run_check), 2)
        self.assertIn("not T6d's packet index", tree.report("stepT6d_check.txt"))
        (p.outbox / INDEX).write_bytes(idx)
        # the retest: not before 14 days
        seal = record_of(read_records(p), "seal")
        t_seal = datetime.fromisoformat(seal["sealed_at"])
        with mock.patch.object(sys.modules[__name__], "_clock", [lambda: t_seal + timedelta(days=13, hours=23)]):
            self.assertEqual(tree.run(run_retest_sheets, pins=tree.pins, design=tree.design), 2)
            self.assertIn("not yet", tree.report("stepT6d_retest_sheets.txt"))
        with mock.patch.object(sys.modules[__name__], "_clock", [lambda: t_seal + timedelta(days=14)]):
            self.assertEqual(tree.run(run_retest_sheets, pins=tree.pins, design=tree.design), 0,
                             tree.report("stepT6d_retest_sheets.txt"))
            self.assertEqual(tree.run(run_retest_sheets, pins=tree.pins, design=tree.design), 0)
        for arm in ARMS:
            mine = sorted((it for it in key["items"] if it["arm"] == arm),
                          key=lambda it: sha256_bytes((RETEST_SEED + arm + ":" + it["qid"]).encode()))
            self.assertEqual([it["qid"] for it in retest_items(key["items"], arm, tree.design.retest_n)],
                             [it["qid"] for it in mine[:tree.design.retest_n]])
        ra = (p.retest_dir / RETEST_SHEETS["RA"]["file"]).read_text(encoding="utf-8")
        _h, rblocks, _t = split_blocks(ra, 100)
        chosen = retest_items(key["items"], "llada", tree.design.retest_n)
        _h, ablocks, _t = split_blocks(sheet_a, 100)
        for j, it in enumerate(chosen, 1):
            self.assertEqual(rblocks[j - 1], renumber(ablocks[int(it["n"]) - 1], j, len(chosen)))
        self.assertEqual(tree.run(run_retest_check), 1)
        # retest answers: the same letters as the first time, except one
        first = {int(it["n"]): it for it in a_items}
        change_r = {}
        for code, s in RETEST_SHEETS.items():
            ch = retest_items(key["items"], s["arm"], tree.design.retest_n)
            for j, it in enumerate(ch, 1):
                lab = it["stratum"]
                if code == "RA":
                    lab = change.get(("A", int(it["n"])), lab)
                else:
                    lab = change.get(("B", int(it["n"])), lab)
                change_r[(code, j)] = lab
        change_r[("RB", 1)] = "I" if change_r[("RB", 1)] != "I" else "C"
        tree.fill(change_r, retest=True)
        self.assertEqual(tree.run(run_retest_check), 0, tree.report("stepT6d_retest_check.txt"))
        self.assertEqual(tree.run(run_retest_compare, pins=tree.pins, design=tree.design), 2)   # not sealed
        self.assertEqual(tree.run(run_retest_seal), 0)
        self.assertEqual(tree.run(run_retest_compare, pins=tree.pins, design=tree.design), 0,
                         tree.report("stepT6d_retest_compare.txt"))
        rr = json.loads(p.retest_results.read_text(encoding="utf-8"))
        self.assertEqual(rr["arms"]["llada"]["kappa"]["agree"], [len(chosen), len(chosen)])
        self.assertEqual(rr["arms"]["dream"]["kappa"]["agree"], [tree.design.retest_n - 1, tree.design.retest_n])
        for name in ("stepT6d_check.txt", "stepT6d_seal.txt", "stepT6d_retest_sheets.txt",
                     "stepT6d_retest_check.txt", "stepT6d_retest_seal.txt", "stepT6d_retest_compare.txt"):
            for s in SECRETS:
                self.assertNotIn(s, tree.report(name), name)
        del first

    def test_broken_inputs_stop_and_write_nothing(self):
        cases = []

        def t6c_uncertified(tree):
            v = {arm: {r["qid"]: tm.match(tree.by_qid[r["qid"]], r["answer"]) for r in
                       read_jsonl(tree.paths.answers(arm).read_bytes())[1:] if r["qid"] in tree.frame}
                 for arm in ARMS}
            tree.write_t6c(v, certified=(True, False))
        cases.append(("not certify", t6c_uncertified))

        def t6c_counts(tree):
            res = json.loads(tree.paths.t6c_results.read_text())
            res["arms"]["dream"]["strata"]["term/wrong"]["N"] += 1
            write_atomic(tree.paths.t6c_results, json_bytes(res))
        cases.append(("in T6c's results", t6c_counts))

        def t5c_manifest(tree):
            tree.paths.t5c_manifest.write_text("0" * 64 + "  x\n", encoding="utf-8")
        cases.append(("does not match its manifest", t5c_manifest))

        def traj_changed(tree):
            man = json.loads(tree.paths.manifest("llada").read_text())
            row = next(r for r in man["items"] if r["qid"] in tree.frame
                       and tree.scenario[("llada", r["qid"])] == "locked")
            path = tree.paths.data_dir / row["file"]
            path.write_bytes(path.read_bytes() + b"x")
        cases.append(("LOCK 3 failed", traj_changed))

        def answer_changed(tree):
            path = tree.paths.answers("dream")
            rows = read_jsonl(path.read_bytes())
            for r in rows[1:]:
                if r["qid"] in tree.frame and r["answer"].startswith("SECRETA Frobnium"):
                    r["answer"] = "SECRETA Frobnium is my other guess."
                    break
            write_atomic(path, jsonl_bytes(rows))
            v = {arm: {r["qid"]: tm.match(tree.by_qid[r["qid"]], r["answer"]) for r in
                       read_jsonl(tree.paths.answers(arm).read_bytes())[1:] if r["qid"] in tree.frame}
                 for arm in ARMS}
            tree.write_t6c(v)
        cases.append(("LOCK 3 failed", answer_changed))

        def content_changed(tree):
            path = tree.paths.answers("llada")
            rows = read_jsonl(path.read_bytes())
            for r in rows[1:]:
                if r["qid"] in tree.frame and tree.scenario[("llada", r["qid"])] == "locked":
                    r["n_content"] += 1
                    break
            write_atomic(path, jsonl_bytes(rows))
            res = json.loads(tree.paths.t6c_results.read_text())
            res["inputs"]["t6b_answers_llada.jsonl"] = file_sha(path)
            write_atomic(tree.paths.t6c_results, json_bytes(res))
        cases.append(("LOCK 3 failed", content_changed))

        def t6c_other_frame(tree):
            res = json.loads(tree.paths.t6c_results.read_text())
            res["inputs"]["frame qids"] = "0" * 64
            write_atomic(tree.paths.t6c_results, json_bytes(res))
        cases.append(("T6c ran on another frame qids", t6c_other_frame))

        def t6c_missing(tree):
            tree.paths.t6c_results.unlink()
        cases.append(("modal volume put", t6c_missing))

        def script_missing(tree):
            tree.paths.script("23g").unlink()
        cases.append(("is missing", script_missing))

        for want, breaker in cases:
            tree = _Tree(self)
            breaker(tree)
            self.assertEqual(tree.build(), 2, want)
            self.assertIn(want, tree.report("stepT6d_build.txt"), want)
            self.assertFalse(tree.paths.t6d.exists(), want)

    def test_too_few_wrong_answers_and_pins(self):
        tree = _Tree(self, alloc=OrderedDict([("L", 30), ("I", 10), ("C", 12), ("X", 8)]))
        self.assertEqual(tree.build(), 0, tree.report("stepT6d_build.txt"))
        key = tree.key()
        for arm in ARMS:
            c = key["arms"][arm]["counts"]
            self.assertEqual(key["arms"][arm]["unused_slots"], 60 - c["measured"])
            self.assertEqual(sum(1 for it in key["items"] if it["arm"] == arm), c["measured"])
        self.assertIn("slots unused", tree.report("stepT6d_build.txt"))
        # the real pins refuse the invented inputs before anything is read
        tree2 = _Tree(self)
        self.assertEqual(tree2.run(run_build, design=tree2.design, tokenizers=lambda a: StubTokenizer()), 2)
        self.assertFalse(tree2.paths.t6d.exists())

    def test_no_args_off_modal(self):
        with mock.patch.object(sys, "argv", ["stepT6d_mode_transfer.py"]):
            with mock.patch.object(sys.modules[__name__], "on_modal", lambda: False):
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    self.assertEqual(main(), 2)
                self.assertIn("modal run", buf.getvalue())


def run_tests() -> int:
    QUIET[0] = True
    stream = io.StringIO()
    suite = unittest.TestSuite()
    for case in (TestCode, TestRule, TestStatistics, TestFlow):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    QUIET[0] = False
    print(stream.getvalue())
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Step T6d: the mode-rule transfer check.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--check-return", action="store_true", help="check your two answer sheets")
    mode.add_argument("--seal", action="store_true", help="seal them (final)")
    mode.add_argument("--compare", action="store_true", help="after the seal: the statistics")
    mode.add_argument("--retest-sheets", action="store_true", help="14 days or more after the seal")
    mode.add_argument("--retest-check", action="store_true", help="check the retest answer sheets")
    mode.add_argument("--retest-seal", action="store_true", help="seal them (final)")
    mode.add_argument("--retest-compare", action="store_true", help="the intra-rater kappa")
    args = ap.parse_args()
    if args.test:
        return run_tests()
    if args.check_return:
        return run_check()
    if args.seal:
        return run_seal()
    if args.compare:
        return run_compare()
    if args.retest_sheets:
        return run_retest_sheets()
    if args.retest_check:
        return run_retest_check()
    if args.retest_seal:
        return run_retest_seal()
    if args.retest_compare:
        return run_retest_compare()
    if not on_modal():
        print("The build runs on Modal (it reads the trajectories there):\n"
              "    modal run --detach modal_app.py::run_cpu --script stepT6d_mode_transfer.py\n"
              "On the laptop use --test, --check-return, --seal, --compare or a --retest-... mode.")
        return 2
    return run_build()


if __name__ == "__main__":
    sys.exit(main())
