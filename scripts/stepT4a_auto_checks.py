#!/usr/bin/env python3
"""
Phase T, step T4a - automatic checks on T3's first batch
========================================================

    python scripts\\stepT4a_auto_checks.py --test     # regression tests only
    python scripts\\stepT4a_auto_checks.py --check    # check the batch, write the log

Runs on the laptop; no GPU. Reads the split "t3_batch1" (T3d), the TriviaQA and
HotpotQA validation files that T3a pinned, and SciQ, which is downloaded once
(about 4.7 MB) and pinned by sha256. Writes a check log with one line per item
and the list of flagged items. T4c adjudicates those flags together with the
disagreements of T4b's independent verifier.

WHAT T4 IS (decisions D16-D18, Ankur, 2026-10-05)
=================================================
T4 is the brief's "automatic checks + an independent open-book pass". Four
parts, each run and checked before the next is written:

  T4a  automatic checks (this script, laptop): the item rules once more, plus
       the checks T3 did not run (K3-K8 below). Nothing is dropped here; a
       flag only sends an item to T4c.
  T4b  the independent verifier (Modal GPU): google/gemma-4-31B-it (D16)
       answers every grounded item from its passage, and writes a Python
       program for every computed item, which the sandbox runs (D18).
  T4c  adjudication (D17): Claude reviews every flag and disagreement under a
       written rubric - keep (the checker erred; the item goes into T5's
       human sample), fix (a new qid, D5), or drop. Every decision is logged.
  T4d  the batch after T4: kept items unchanged, fixed items under their new
       qids, dropped items gone; every T3d check run again.

THE CHECKS (written 2026-10-05, before this script was first run)
==================================================================
K1  Item rules: every item passes techqa.check_item, with templates
    re-instantiated and snippets re-run. A failure is a flag "rule.<code>".
K2  Split rules: techqa.check_split over the whole batch. A duplicate qid or a
    near-duplicate question is a flag.
K3  External near-duplicates: the content-word similarity of each grounded or
    computed question (techqa.question_similarity) against every question of
    TriviaQA rc.nocontext validation and HotpotQA distractor validation, the
    files T3a pinned. At 0.7 or more (check_split's threshold) it is a flag.
    Every item's highest similarity is logged.
K4  Stable over time (SimpleQA's criterion): a time word from TIME_WORDS in a
    grounded question is a flag. (A computed answer follows from the values
    the question states, so it cannot change over time.)
K5  One answer: a grounded question containing a multiple-answer marker from
    UNIQUE_MARKERS is a flag.
K6  Stem leak: a grounded item with an alias of one content word, at least six
    letters long, that shares its first six letters with a different question
    word ("photosynthesis" / "photosynthetic") is a flag. Multi-word aliases
    are left to K1's leakage rule (M3's all-words target): a question may
    share part of a multi-word answer by design.

    K4 and K6 were narrowed on 2026-10-05, before Ankur's run, after a preview
    in Claude's sandbox: the first wording also flagged computed questions
    ("the current year" of a price index) and any word of a multi-word answer
    ("system" / "systems"): 36 of its 54 hits were of kinds the item rules allow
    by design.
K7  Near a rounding boundary (information, not a flag): a computed gold whose
    exact value lies within 0.01 of a last-digit unit of a rounding boundary.
K8  SciQ (proposal P2 of T0.5, information for the datasheet): over all SciQ
    items (train + validation + test), the share of golds with no M3 target
    (untestable by the project's gold matcher) and the share of generic golds
    (a normalised gold that is the gold of at least five SciQ questions); the
    same two shares for this batch.

THE LOCKS
=========
  L1 inputs     the batch matches its pinned sha256 and its manifest; the
                TriviaQA, HotpotQA and SciQ files match their pinned sha256
  L2 coverage   every item has one log line with every check; every flag code
                is one of FLAG_CODES
  L3 rules      K1 and K2 raise nothing (both passed at T3d, so a failure here
                means an input or a module changed)
  L4 reproduce  checking twice gives the same bytes

Reports print qids, codes and counts, never a gold answer (T3d's rule A6),
because T5 asks people to answer before they see the gold.

FILES
=====
    in   data\\techqa\\drafts\\t3_batch1.jsonl, .sha256             (T3d)
         data\\techqa\\checks\\d11\\source\\triviaqa_rc.nocontext_validation.parquet
         data\\techqa\\checks\\d11\\source\\hotpotqa_distractor_validation.parquet  (T3a)
         data\\techqa\\checks\\sciq\\sciq_{train,validation,test}.parquet  (downloaded once)
    out  data\\techqa\\checks\\t4a_auto.jsonl    one line per item: flags, K3, K7
         data\\techqa\\checks\\t4a_flags.jsonl   the flagged items, for T4c
         data\\techqa\\checks\\t4a_sciq.json     K8, with the pinned files
         data\\techqa\\checks\\t4a.sha256        manifest of the three
         outputs\\stepT4a_auto.txt

pyarrow is needed to read the Parquet files (T3a already needed it).
Nothing here reads a model output, a detector score or a label.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import os
import re
import sys
import tempfile
import time
import unittest
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config                                             # noqa: E402
    from src import gold_match as gm                                   # noqa: E402
    from src import techqa                                             # noqa: E402
    from src import techqa_sandbox as sb                               # noqa: E402
    from src import techqa_templates as tt                             # noqa: E402
    from src import techqa_wiki as tw                                  # noqa: E402
except ImportError as exc:                                             # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                               # pragma: no cover
        pass

# ===========================================================================
# Constants
# ===========================================================================

SPLIT = "t3_batch1"
BATCH_SHA256 = "d9217f8398811770714b94a38a088314b46139122a16856d9d0bf118b5837d64"  # T3d


@dataclass(frozen=True)
class Pinned:
    """One file of a Hugging Face dataset repo, pinned to a commit. Size and
    sha256 are the file's Git LFS pointer at that commit, read twice (the tree
    API and the raw pointer agreed)."""
    repo: str
    revision: str
    file: str
    size: int
    sha256: str
    local_name: str
    folder: str                     # under data\techqa\checks

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{self.file}"


# T3a's pins (scripts\stepT3a_overlap_reference.py), read twice on 2026-10-01.
TQA_NOCONTEXT = Pinned(
    "mandarjoshi/trivia_qa", "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f",
    "rc.nocontext/validation-00000-of-00001.parquet", 7_335_321,
    "48a5005c0eb4f8a4ae5b9868644297fd5bf1e694aeb3dc9c8ab958cac0d5b201",
    "triviaqa_rc.nocontext_validation.parquet", "d11/source")
HQA_DISTRACTOR = Pinned(
    "hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab",
    "distractor/validation-00000-of-00001.parquet", 27_452_575,
    "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    "hotpotqa_distractor_validation.parquet", "d11/source")
# SciQ (allenai/sciq, CC BY-NC 3.0; used for counts only, nothing redistributed).
# Commit 2c94ad3e... (2024-01-04); the tree API and the raw LFS pointers, read on
# 2026-10-05, agree on every size and sha256.
SCIQ_REVISION = "2c94ad3e1aafab77146f384e23536f97a4849815"
SCIQ = tuple(
    Pinned("allenai/sciq", SCIQ_REVISION, f"data/{split}-00000-of-00001.parquet", size, sha,
           f"sciq_{split}.parquet", "sciq")
    for split, size, sha in (
        ("train", 3_993_099, "19644360954006d06e9ad3df07bddb34f8535c081b831d48f604603c713ac167"),
        ("validation", 338_503, "455dd9f1d725cd3ecbce369799a2fbbdbbfecf51ab84a86d56ba3370dc847b8a"),
        ("test", 342_808, "3a719356a29b127fc54ef3c7f51a034db4bd105d5717215e8c85d2aa58d60667")))

NEAR_DUP = 0.7                       # K2/K3: techqa.check_split's threshold
STEM = 6                             # K6: shared first letters
NEAR_BOUNDARY = Fraction(1, 100)     # K7: of a last-digit unit
GENERIC_MIN = 5                      # K8: a gold shared by at least this many questions

# K4: words that tie an answer to a moment in time (SimpleQA: "stable over time").
TIME_WORDS = ("current", "currently", "latest", "most recent", "recent", "recently",
              "as of", "today", "nowadays", "now", "so far", "to date", "as yet",
              "present day", "present-day", "this year", "last year", "record", "newest",
              "upcoming", "still")
# K5: phrasings that admit several right answers.
UNIQUE_MARKERS = ("an example of", "one example of", "one of the", "one of its",
                  "for example", "such as", "e.g.", "among the")

FLAG_CODES = ("rule.*", "split.near_duplicate", "split.duplicate_qid", "ext.near_duplicate",
              "stable.time_word", "unique.marker", "leak.stem")

DOWNLOAD_ATTEMPTS = 6
DOWNLOAD_BACKOFF_S = 5.0            # 5, 10, 20, 40, 80 s between attempts


def _phrase_re(phrases: Sequence[str]) -> re.Pattern:
    alts = sorted((re.escape(p) for p in phrases), key=len, reverse=True)
    return re.compile(r"(?<![\w-])(" + "|".join(alts) + r")(?![\w-])", re.I)


TIME_RE = _phrase_re(TIME_WORDS)
UNIQUE_RE = _phrase_re(UNIQUE_MARKERS)


@dataclass
class Paths:
    """Every file the step reads or writes; the tests use a temporary tree."""
    techqa_dir: Path = techqa.TECHQA_DIR
    out_dir: Path = config.OUT_DIR

    @property
    def batch(self) -> Path:
        return self.techqa_dir / "drafts" / "t3_batch1.jsonl"

    @property
    def checks(self) -> Path:
        return self.techqa_dir / "checks"

    def local(self, p: Pinned) -> Path:
        return self.checks / p.folder / p.local_name

    @property
    def log(self) -> Path:
        return self.checks / "t4a_auto.jsonl"

    @property
    def flags(self) -> Path:
        return self.checks / "t4a_flags.jsonl"

    @property
    def sciq_stats(self) -> Path:
        return self.checks / "t4a_sciq.json"

    @property
    def manifest(self) -> Path:
        return self.checks / "t4a.sha256"

    @property
    def report(self) -> Path:
        return self.out_dir / "stepT4a_auto.txt"


class Stop(RuntimeError):
    """The run cannot go on; the message says why and what to do."""


_lines: List[str] = []
_echo = [True]                      # the end-to-end tests turn printing off


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


def save_report(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    if _echo[0]:
        print(f"\nSaved to {path}")


def sha256_bytes(data_bytes: bytes) -> str:
    return hashlib.sha256(data_bytes).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_atomic(path: Path, data_bytes: bytes) -> None:
    """Temporary file, then replace: an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data_bytes)
    os.replace(tmp, path)


def jsonl_bytes(rows: Sequence[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def kind_of(item: dict) -> str:
    return item["source"]["kind"]


# ===========================================================================
# Pinned files: download once, verify always (as T3a)
# ===========================================================================

def verify_file(path: Path, size: int, sha256: str) -> Optional[str]:
    """None when the file has the pinned size and sha256; otherwise why not."""
    if not path.is_file():
        return f"{path} does not exist"
    if path.stat().st_size != size:
        return f"{path.name} has {path.stat().st_size:,} bytes, expected {size:,}"
    digest = sha256_file(path)
    if digest != sha256:
        return f"{path.name} has sha256 {digest}, expected {sha256}"
    return None


def download(url: str, dest: Path, *, size: int, sha256: str,
             opener: Optional[Callable] = None, sleep: Callable[[float], None] = time.sleep,
             chunk: int = 1 << 20) -> None:
    """Fetch `url` into `dest`, resuming a partial download (`dest`.part, HTTP
    Range), and accept it only with the pinned size and sha256. Network errors
    and 5xx / 408 / 429 are retried with waits of 5, 10, 20 ... s; other HTTP
    errors stop at once. A full-size file with the wrong sha256 is kept as
    `dest`.bad and the run stops."""
    opener = opener or urlopen
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = "no attempt made"
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have == size:
            break
        headers = {"User-Agent": tw.user_agent(None)}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with opener(Request(url, headers=headers), timeout=60) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                mode = "ab" if (have and status == 206) else "wb"
                if mode == "wb":
                    have = 0
                with open(part, mode) as fh:
                    while True:
                        buf = resp.read(chunk)
                        if not buf:
                            break
                        fh.write(buf)
                        have += len(buf)
            if have >= size:
                break
            last = f"the connection closed after {have:,} of {size:,} bytes"
        except HTTPError as exc:
            last = f"HTTP {exc.code} {exc.reason}"
            if exc.code not in (408, 429) and exc.code < 500:
                raise Stop(f"download refused ({last}) for {url}") from None
        except (URLError, OSError, http.client.HTTPException) as exc:
            last = f"{type(exc).__name__}: {exc}"
        if attempt == DOWNLOAD_ATTEMPTS:
            break
        wait = DOWNLOAD_BACKOFF_S * 2 ** (attempt - 1)
        say(f"           {last} - waiting {wait:.0f} s (attempt {attempt} of "
            f"{DOWNLOAD_ATTEMPTS}); the part already downloaded is kept")
        sleep(wait)
    problem = verify_file(part, size, sha256) if part.exists() else f"nothing downloaded ({last})"
    if problem:
        if part.exists() and part.stat().st_size == size:
            bad = dest.with_name(dest.name + ".bad")
            os.replace(part, bad)
            raise Stop(f"the downloaded file does not match the pinned sha256 ({problem}); "
                       f"it is kept as {bad.name} - send this report to Claude")
        raise Stop(f"download incomplete: {problem}. Run the same command again to resume.")
    os.replace(part, dest)


def ensure_pinned(p: Pinned, paths: Paths, opener: Optional[Callable] = None,
                  sleep: Callable[[float], None] = time.sleep) -> Path:
    """The local copy of a pinned file: downloaded if absent, verified always."""
    path = paths.local(p)
    if not path.exists():
        say(f"    {p.local_name}: downloading {p.size / 1e6:.1f} MB (one time)")
        say(f"              {p.url}")
        try:
            download(p.url, path, size=p.size, sha256=p.sha256, opener=opener, sleep=sleep)
        except Stop as exc:
            raise Stop(f"{exc}\n           If the download keeps failing, open the URL above "
                       f"in a browser and save the file as\n           {path}") from None
    problem = verify_file(path, p.size, p.sha256)
    if problem:
        raise Stop(f"{problem}. Delete {path.name} and run again to download it afresh.")
    return path


def read_columns(path: Path, columns: Sequence[str]) -> List[dict]:
    """The given columns of a Parquet file, as one dict per row, in file order."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise Stop("pyarrow is not installed. Install it with\n"
                   "             python -m pip install pyarrow\n"
                   "           and run the same command again.") from None
    table = pq.read_table(path, columns=list(columns))
    cols = {c: table.column(c).to_pylist() for c in columns}
    return [{c: cols[c][i] for c in columns} for i in range(table.num_rows)]


def external_questions(paths: Paths, pins: Dict[str, Pinned]) -> List[Tuple[str, str, str]]:
    """(dataset, id, question) for every distinct question of the two pinned
    validation files. rc.nocontext lists a question once per evidence part
    under one question_id, so ids are de-duplicated."""
    out, seen = [], set()
    for row in read_columns(ensure_pinned(pins["triviaqa"], paths), ("question_id", "question")):
        if row["question_id"] not in seen:
            seen.add(row["question_id"])
            out.append(("triviaqa", str(row["question_id"]), str(row["question"])))
    for row in read_columns(ensure_pinned(pins["hotpotqa"], paths), ("id", "question")):
        out.append(("hotpotqa", str(row["id"]), str(row["question"])))
    return out


def sciq_golds(paths: Paths, pins: Sequence[Pinned]) -> List[str]:
    golds = []
    for p in pins:
        golds += [str(r["correct_answer"])
                  for r in read_columns(ensure_pinned(p, paths), ("correct_answer",))]
    return golds


# ===========================================================================
# The checks
# ===========================================================================

def content_set(text: str) -> frozenset:
    """The words techqa.question_similarity compares: gold_match.normalise,
    minus gold_match.STOP."""
    return frozenset(w for w in gm.normalise(text).split() if w not in gm.STOP)


class ExternalIndex:
    """An inverted index over external questions, so that K3 compares each
    item only with the questions that share at least one content word. The
    similarity is exactly techqa.question_similarity's Jaccard."""

    def __init__(self, questions: Sequence[Tuple[str, str, str]]):
        self.meta = [(d, i) for d, i, _ in questions]
        self.sets = [content_set(q) for _, _, q in questions]
        self.index: Dict[str, List[int]] = defaultdict(list)
        for k, s in enumerate(self.sets):
            for w in s:
                self.index[w].append(k)

    def best(self, text: str) -> Optional[Tuple[float, str, str]]:
        """(similarity, dataset, id) of the most similar external question;
        ties go to the earliest; None when no question shares a word."""
        a = content_set(text)
        if not a:
            return None
        shared: Counter = Counter()
        for w in a:
            shared.update(self.index.get(w, ()))
        best = None
        for k in sorted(shared):
            c = shared[k]
            sim = c / (len(a) + len(self.sets[k]) - c)
            if best is None or sim > best[0]:
                best = (sim, *self.meta[k])
        return best


def k1_rules(item: dict) -> List[Tuple[str, str]]:
    return [(f"rule.{code}", msg) for code, msg in techqa.check_item(item, run_code=True)
            if not code.startswith("warn.")]


def k2_split(items: Sequence[dict]) -> Dict[str, List[Tuple[str, str]]]:
    out: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for where, code, msg in techqa.check_split(list(items)):
        if code in ("split.near_duplicate", "split.duplicate_qid"):
            for q in where.split("~"):
                out[q].append((code, f"{where}: {msg}"))
    return out


def k4_time(item: dict) -> List[Tuple[str, str]]:
    if kind_of(item) != "grounded":
        return []
    m = TIME_RE.search(item["question"])
    return [("stable.time_word", m.group(0).lower())] if m else []


def k5_unique(item: dict) -> List[Tuple[str, str]]:
    if kind_of(item) != "grounded":
        return []
    m = UNIQUE_RE.search(item["question"])
    return [("unique.marker", m.group(0).lower())] if m else []


def k6_stem(item: dict) -> List[Tuple[str, str]]:
    """A question word that shares its first STEM letters with a different
    one-word answer: a morphological give-away the leakage rule cannot see."""
    if kind_of(item) != "grounded":
        return []
    qwords = {w for w in gm.normalise(item["question"]).split() if len(w) >= STEM}
    hits = set()
    for alias in item["gold_answers"]:
        words = [w for w in gm.normalise(alias).split() if w not in gm.STOP]
        if len(words) != 1 or len(words[0]) < STEM:
            continue
        for q in qwords:
            if q != words[0] and q[:STEM] == words[0][:STEM]:
                hits.add(q)
    return [("leak.stem", f"question word {q!r}") for q in sorted(hits)]


def k7_boundary(item: dict) -> Optional[float]:
    """Distance of the exact value from the nearest rounding boundary, in
    last-digit units, when it is below NEAR_BOUNDARY; else None."""
    if kind_of(item) != "computed":
        return None
    t = tt.REGISTRY[item["generator"]["template_id"]]
    scaled = Fraction(t.exact(item["generator"]["params"])) * Fraction(10) ** t.decimals
    d = abs(scaled - scaled.numerator // scaled.denominator - Fraction(1, 2))
    return float(d) if d < NEAR_BOUNDARY else None


def gold_stats(golds: Sequence[str], top: int = 0) -> dict:
    """K8 for one list of golds: untestable (no M3 target) and generic (a
    normalised gold shared by at least GENERIC_MIN questions). `top` lists the
    most frequent golds; it is used for SciQ only, never for this batch (A6)."""
    norm = [gm.normalise(g) for g in golds]
    freq = Counter(norm)
    untestable = sum(1 for g in golds if not gm.targets([g], "M3"))
    generic = sum(1 for g in norm if freq[g] >= GENERIC_MIN)
    either = sum(1 for g, n in zip(golds, norm)
                 if not gm.targets([g], "M3") or freq[n] >= GENERIC_MIN)
    n = len(golds)
    return OrderedDict([("n", n), ("untestable", untestable), ("generic", generic),
                        ("untestable_or_generic", either),
                        ("share_untestable", round(untestable / n, 4) if n else None),
                        ("share_generic", round(generic / n, 4) if n else None),
                        ("share_either", round(either / n, 4) if n else None),
                        ("most_common", [[g, c] for g, c in freq.most_common(top)])])


@dataclass
class Result:
    log: List[dict]
    flags: List[dict]
    sciq: dict
    stats: dict


def run_checks(items: Sequence[dict], ext: ExternalIndex, sciq: Sequence[str]) -> Result:
    """K1-K8 as a pure function of the batch, the external questions and the
    SciQ golds."""
    split_flags = k2_split(items)
    log, flags, sims = [], [], []
    for it in items:
        found: List[Tuple[str, str]] = []
        found += k1_rules(it)
        found += split_flags.get(it["qid"], [])
        best = None
        if kind_of(it) in ("grounded", "computed"):
            best = ext.best(techqa.question_prose(it))
            if best is not None:
                sims.append(best[0])
                if best[0] >= NEAR_DUP:
                    found.append(("ext.near_duplicate", f"{best[1]} {best[2]} similarity "
                                                        f"{best[0]:.3f}"))
        found += k4_time(it) + k5_unique(it) + k6_stem(it)
        nb = k7_boundary(it)
        row = OrderedDict([
            ("qid", it["qid"]), ("domain", it["domain"]), ("kind", kind_of(it)),
            ("flags", [OrderedDict([("code", c), ("detail", d)]) for c, d in found]),
            ("ext_best", None if best is None else OrderedDict([
                ("similarity", round(best[0], 4)), ("dataset", best[1]), ("id", best[2])])),
            ("near_boundary", None if nb is None else round(nb, 6))])
        log.append(row)
        if found:
            flags.append(OrderedDict([("qid", it["qid"]), ("domain", it["domain"]),
                                      ("kind", kind_of(it)), ("flags", row["flags"])]))
    batch_golds = [it["gold_answers"][0] for it in items]
    sciq_part = OrderedDict([("sciq", gold_stats(sciq, top=10)), ("batch", gold_stats(batch_golds))])
    bins = Counter("< 0.3" if s < 0.3 else "0.3-0.5" if s < 0.5 else "0.5-0.7" if s < NEAR_DUP
                   else ">= 0.7" for s in sims)
    stats = {"ext_bins": bins, "ext_compared": len(sims)}
    return Result(log, flags, sciq_part, stats)


def flag_ok(code: str) -> bool:
    return code.startswith("rule.") or code in FLAG_CODES


# ===========================================================================
# --check
# ===========================================================================

def read_batch(paths: Paths, pin: str) -> Tuple[List[dict], List[str]]:
    """The batch and L1's findings about it."""
    fails = []
    if not paths.batch.exists():
        raise Stop(f"{paths.batch} is missing; run stepT3d_assemble_batch.py --build first")
    digest = sha256_file(paths.batch)
    if digest != pin:
        fails.append(f"{paths.batch.name}: sha256 {digest[:16]}..., but T3d's batch has "
                     f"{pin[:16]}...")
    manifest = paths.batch.with_suffix(".sha256")
    if not manifest.exists() or manifest.read_text(encoding="utf-8").split()[:1] != [digest]:
        fails.append(f"{paths.batch.name} does not match its manifest {manifest.name}")
    return techqa.read_jsonl(paths.batch), fails


def report(items: Sequence[dict], res: Result) -> None:
    say("")
    say("  K1-K2  ITEM AND SPLIT RULES (as at T3d)")
    n_rule = sum(1 for r in res.log if any(f["code"].startswith("rule.") for f in r["flags"]))
    n_split = sum(1 for r in res.log if any(f["code"].startswith("split.") for f in r["flags"]))
    say(f"    items failing an item rule: {n_rule};  in a duplicate or near-duplicate pair: "
        f"{n_split}")
    say("")
    say(f"  K3  EXTERNAL NEAR-DUPLICATES (TriviaQA rc.nocontext + HotpotQA distractor "
        f"validation; flag at >= {NEAR_DUP})")
    bins = res.stats["ext_bins"]
    say(f"    {res.stats['ext_compared']} grounded and computed questions; highest similarity: "
        + ", ".join(f"{b} {bins.get(b, 0)}" for b in ("< 0.3", "0.3-0.5", "0.5-0.7", ">= 0.7")))
    for title, prefix in (("K3 flags", "ext."), ("K4  STABLE OVER TIME (time words, grounded)", "stable."),
                          ("K5  ONE ANSWER (multiple-answer markers, grounded)", "unique."),
                          ("K6  STEM LEAK (grounded)", "leak.")):
        rows = [(r["qid"], f["detail"]) for r in res.log for f in r["flags"]
                if f["code"].startswith(prefix)]
        if prefix != "ext.":
            say("")
            say(f"  {title}: {len(rows)}")
        for q, d in rows:
            say(f"    {q:<12} {d}")
    nb = [(r["qid"], r["near_boundary"]) for r in res.log if r["near_boundary"] is not None]
    say("")
    say(f"  K7  COMPUTED GOLDS NEAR A ROUNDING BOUNDARY (information; < {float(NEAR_BOUNDARY)} "
        f"of a last-digit unit): {len(nb)}")
    for q, d in nb:
        say(f"    {q:<12} {d:.4f}")
    say("")
    say(f"  K8  SCIQ (P2): golds untestable by M3, or generic (the gold of >= {GENERIC_MIN} "
        f"questions)")
    say("    set              n   untestable    generic    either")
    for name in ("sciq", "batch"):
        s = res.sciq[name]
        say(f"    {name:<8} {s['n']:9d}   {s['untestable']:5d} {100 * (s['share_untestable'] or 0):5.1f}%"
            f"  {s['generic']:5d} {100 * (s['share_generic'] or 0):5.1f}%"
            f"  {s['untestable_or_generic']:5d} {100 * (s['share_either'] or 0):5.1f}%")
    say(f"    (the ten most frequent SciQ golds are in {Paths().sciq_stats.name})")
    codes = Counter(f["code"] for r in res.flags for f in r["flags"])
    say("")
    say(f"  FLAGGED ITEMS FOR T4c: {len(res.flags)} of {len(items)}  ("
        + (", ".join(f"{c} {n}" for c, n in sorted(codes.items())) or "no flag") + ")")


def run_check(paths: Paths = Paths(), batch_pin: str = BATCH_SHA256,
              pins: Optional[Dict[str, object]] = None,
              opener: Optional[Callable] = None) -> int:
    """The CLI's --check. The tests pass a temporary tree, their own pins and a
    fake opener; everything else is the real code path."""
    pins = pins or {"triviaqa": TQA_NOCONTEXT, "hotpotqa": HQA_DISTRACTOR, "sciq": SCIQ}
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T4a: automatic checks on T3's first batch")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    fails: Dict[str, List[str]] = OrderedDict((f"L{i}", []) for i in range(1, 5))
    try:
        if techqa.split_path(SPLIT).resolve() != paths.batch.resolve():
            raise Stop(f'the split "{SPLIT}" points to {techqa.split_path(SPLIT)}, '
                       f"not to {paths.batch}")
        items, fails["L1"] = read_batch(paths, batch_pin)
        say(f"  batch     : {paths.batch.name}  {len(items)} items  sha256 "
            f"{sha256_file(paths.batch)[:16]}...")
        say("  pinned files (downloaded once if missing):")
        for p in (pins["triviaqa"], pins["hotpotqa"], *pins["sciq"]):
            ensure_pinned(p, paths, opener=opener)
            say(f"    {p.local_name:<42} {p.size / 1e6:6.1f} MB  sha256 matches "
                f"({p.repo} @ {p.revision[:12]})")
        ext = ExternalIndex(external_questions(paths, pins))
        sciq = sciq_golds(paths, pins["sciq"])
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.report)
        return 2
    say(f"  external  : {len(ext.sets)} distinct questions (TriviaQA + HotpotQA validation)")
    say(f"  SciQ      : {len(sciq)} golds")
    say("  re-running every template and snippet (K1) ...")

    res = run_checks(items, ext, sciq)
    again = run_checks(items, ext, sciq)                                    # L4
    log_b, flags_b = jsonl_bytes(res.log), jsonl_bytes(res.flags)
    sciq_doc = OrderedDict([("pinned", [OrderedDict([("repo", p.repo), ("revision", p.revision),
                                                     ("file", p.file), ("sha256", p.sha256)])
                                        for p in pins["sciq"]]),
                            ("generic_min", GENERIC_MIN), ("rule", "gold_match.targets(.., 'M3')"),
                            ("stats", res.sciq)])
    sciq_b = (json.dumps(sciq_doc, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    if (jsonl_bytes(again.log), jsonl_bytes(again.flags)) != (log_b, flags_b):
        fails["L4"].append("two runs of the checks differ")

    if len(res.log) != len(items) or [r["qid"] for r in res.log] != [it["qid"] for it in items]:
        fails["L2"].append("the log does not hold one line per item, in batch order")
    for r in res.log:                                                       # L2
        for f in r["flags"]:
            if not flag_ok(f["code"]):
                fails["L2"].append(f"{r['qid']}: unknown flag code {f['code']!r}")
    for r in res.log:                                                       # L3
        for f in r["flags"]:
            if f["code"].startswith(("rule.", "split.")):
                fails["L3"].append(f"{r['qid']}: {f['code']} - {f['detail']}")
    report(items, res)

    failed = any(fails.values())
    if not failed:
        write_atomic(paths.log, log_b)
        write_atomic(paths.flags, flags_b)
        write_atomic(paths.sciq_stats, sciq_b)
        write_atomic(paths.manifest, "".join(
            f"{sha256_bytes(b)}  data/techqa/checks/{name}\n"
            for name, b in ((paths.log.name, log_b), (paths.flags.name, flags_b),
                            (paths.sciq_stats.name, sciq_b))).encode("utf-8"))
    say("")
    say("=" * 78)
    say("  LOCKS")
    for k, name in zip(fails, ("inputs", "coverage", "rules", "reproduce")):
        say(f"    {k} {name:<11} {'PASS' if not fails[k] else 'FAIL'}")
        for m in fails[k][:15]:
            say(f"         {m}")
    say("")
    if failed:
        say("  STATUS: FAIL - nothing was written; send this report to Claude.")
    else:
        say(f"  STATUS: PASS - {len(res.flags)} flagged items go to T4c, with T4b's "
            f"disagreements.")
        say(f"    log    : {paths.log}  (sha256 {sha256_bytes(log_b)[:16]}...)")
        say(f"    flags  : {paths.flags}  (sha256 {sha256_bytes(flags_b)[:16]}...)")
    say("  (A6: this report prints no gold answer.)")
    say("=" * 78)
    save_report(paths.report)
    return 1 if failed else 0


# ===========================================================================
# --test: regression tests (no network)
# ===========================================================================

LICENSE = "CC BY-SA 4.0"
EXEC_QUESTION = "What does this Python code print?\n\n```python\n{code}\n```"   # as at T1


def _grounded(qid: str, domain: str, question: str, golds: List[str], title: str,
              passage: str) -> dict:
    it = OrderedDict([
        ("qid", qid), ("domain", domain), ("subdomain", "test"), ("question", question),
        ("gold_answers", golds), ("answer_type", "term"), ("numeric_value", None),
        ("unit", None), ("tolerance", None),
        ("source", OrderedDict([("kind", "grounded"), ("title", title),
                                ("url", "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")),
                                ("license", LICENSE), ("passage", passage),
                                ("revision", 1), ("accessed", "2026-10-01")])),
        ("generator", OrderedDict([("method", "chat-draft-from-passage"), ("template_id", None),
                                   ("seed", None), ("params", OrderedDict([("type", "fact")]))])),
        ("checks", OrderedDict()), ("verified_by_human", None)])
    return it


def _computed(qid: str, template_id: str, seed: int) -> dict:
    t = tt.REGISTRY[template_id]
    f = tt.instantiate(template_id, seed)
    return OrderedDict([
        ("qid", qid), ("domain", t.domain), ("subdomain", t.subdomain),
        ("question", f["question"]), ("gold_answers", f["gold_answers"]),
        ("answer_type", "number"), ("numeric_value", f["numeric_value"]),
        ("unit", f["unit"]), ("tolerance", f["tolerance"]),
        ("source", OrderedDict([("kind", "computed"), ("title", f"TechQA template {template_id}"),
                                ("url", "https://en.wikipedia.org/wiki/Momentum"),
                                ("license", LICENSE), ("passage", None),
                                ("revision", 1), ("accessed", "2026-10-01")])),
        ("generator", OrderedDict([("method", "template"), ("template_id", template_id),
                                   ("seed", seed), ("params", f["params"])])),
        ("checks", OrderedDict()), ("verified_by_human", None)])


def _executed(qid: str, code: str) -> dict:
    run = sb.execute(code)
    assert run.ok, run.detail
    return OrderedDict([
        ("qid", qid), ("domain", "programming"), ("subdomain", "test"),
        ("question", EXEC_QUESTION.format(code=code)), ("gold_answers", [run.output]),
        ("answer_type", "code_output"), ("numeric_value", None), ("unit", None),
        ("tolerance", None),
        ("source", OrderedDict([("kind", "executed"), ("title", "TechQA snippet"), ("url", None),
                                ("license", LICENSE), ("passage", None), ("revision", None),
                                ("accessed", None)])),
        ("generator", OrderedDict([("method", "python-exec"), ("template_id", None),
                                   ("seed", None), ("params", OrderedDict())])),
        ("checks", OrderedDict()), ("verified_by_human", None)])


def _batch() -> List[dict]:
    return [
        _grounded("phy_10001", "physics", "Which elementary particle carries the strong force "
                  "between quarks?", ["gluon", "gluons"], "Gluon",
                  "A gluon is an elementary particle that mediates the strong interaction "
                  "between quarks."),
        _grounded("phy_10002", "physics", "Which quantity is currently defined as the rate at "
                  "which work is performed?", ["power"], "Power (physics)",
                  "In physics, power is the rate at which work is done or energy is transferred."),
        _grounded("bio_10001", "biology", "Which photosynthetic pigment absorbs red and blue "
                  "light in plants?", ["chlorophyll"], "Chlorophyll",
                  "Chlorophyll is a photosynthetic pigment that absorbs red and blue light."),
        _grounded("bio_10002", "biology", "Which organelle is one of the sites of aerobic "
                  "respiration in eukaryotic cells?", ["mitochondrion", "mitochondria"],
                  "Mitochondrion", "The mitochondrion is the site of aerobic respiration in "
                  "eukaryotic cells."),
        _grounded("bio_10003", "biology", "Which process makes glucose from light in "
                  "photosynthetic organisms?", ["photosynthesis"], "Photosynthesis",
                  "Photosynthesis makes glucose from light, water and carbon dioxide."),
        _computed("phy_20001", "phy.r0028_momentum.v1", 11),
        _executed("prog_30001", "print(17 ** 3 % 1000)"),
    ]


def _write_parquet(path: Path, rows: List[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def _pin_local(path: Path, name: str, folder: str) -> Pinned:
    return Pinned("x/" + name, "r" * 40, f"{name}.parquet", path.stat().st_size,
                  sha256_file(path), path.name, folder)


class _Tree:
    """A temporary techqa tree: a small batch as the split, and Parquet files
    shaped like the pinned ones."""

    def __init__(self, case: unittest.TestCase, items: Optional[List[dict]] = None):
        tmp = tempfile.TemporaryDirectory()
        case.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.paths = Paths(techqa_dir=root / "techqa", out_dir=root / "outputs")
        self.items = items if items is not None else _batch()
        digest = techqa.write_jsonl(self.paths.batch, self.items)
        self.paths.batch.with_suffix(".sha256").write_text(
            f"{digest}  data/techqa/drafts/t3_batch1.jsonl\n", encoding="utf-8")
        self.batch_pin = digest
        src = self.paths.checks / "d11" / "source"
        tqa = [{"question_id": "tc_1", "question": "Which elementary particle carries the strong "
                "force between quarks?"},
               {"question_id": "tc_1", "question": "Which elementary particle carries the strong "
                "force between quarks?"},
               {"question_id": "tc_2", "question": "Who painted the Mona Lisa?"}]
        hqa = [{"id": "h1", "question": "Which band released the album Abbey Road?"}]
        _write_parquet(src / "tqa.parquet", tqa)
        _write_parquet(src / "hqa.parquet", hqa)
        sciq_rows = [{"correct_answer": a} for a in
                     ["water"] * 6 + ["fm", "low", "nucleus", "osmosis"]]
        _write_parquet(self.paths.checks / "sciq" / "s.parquet", sciq_rows)
        self.pins = {"triviaqa": _pin_local(src / "tqa.parquet", "tqa", "d11/source"),
                     "hotpotqa": _pin_local(src / "hqa.parquet", "hqa", "d11/source"),
                     "sciq": (_pin_local(self.paths.checks / "sciq" / "s.parquet", "s", "sciq"),)}
        old = techqa.SPLITS.get(SPLIT)
        techqa.SPLITS[SPLIT] = str(self.paths.batch)          # an absolute path wins
        case.addCleanup(techqa.SPLITS.__setitem__, SPLIT, old)

    def check(self) -> int:
        _echo[0] = False
        try:
            return run_check(self.paths, self.batch_pin, self.pins)
        finally:
            _echo[0] = True


class TestChecks(unittest.TestCase):

    def test_similarity_matches_techqa(self):
        qs = [("t", "1", "Which elementary particle carries the strong force between quarks?"),
              ("t", "2", "Who discovered the electron in 1897?"),
              ("h", "3", "Which particle carries the electromagnetic force?")]
        idx = ExternalIndex(qs)
        q = "Which elementary particle carries the strong force?"
        sim, d, i = idx.best(q)
        want = max(techqa.question_similarity(q, x) for _, _, x in qs)
        self.assertAlmostEqual(sim, want, places=12)
        self.assertEqual((d, i), ("t", "1"))
        self.assertIsNone(idx.best("the of and"))                       # no content word

    def test_time_unique_stem(self):
        it = _batch()
        self.assertEqual(k4_time(it[1]), [("stable.time_word", "currently")])
        self.assertEqual(k4_time(it[0]), [])
        self.assertEqual(k5_unique(it[3]), [("unique.marker", "one of the")])
        self.assertEqual(k5_unique(it[0]), [])
        self.assertEqual(k6_stem(it[4]), [("leak.stem", "question word 'photosynthetic'")])
        self.assertEqual(k6_stem(it[2]), [])        # no answer word shares 6 letters
        self.assertEqual(k6_stem(it[6]), [])        # executed: not checked
        multi = json.loads(json.dumps(it[4]))
        multi["gold_answers"] = ["photosynthesis process"]          # two content words
        self.assertEqual(k6_stem(multi), [])
        comp = _computed("phy_20001", "phy.r0028_momentum.v1", 11)
        comp["question"] = "What is the current value? " + comp["question"]
        self.assertEqual(k4_time(comp), [])         # computed: not checked
        self.assertTrue(TIME_RE.search("a record low"))
        self.assertFalse(TIME_RE.search("a recorder"))
        self.assertFalse(TIME_RE.search("knowledge"))                   # "now" inside a word

    def test_boundary(self):
        it = _computed("phy_20001", "phy.r0028_momentum.v1", 11)
        t = tt.REGISTRY[it["generator"]["template_id"]]
        scaled = Fraction(t.exact(it["generator"]["params"])) * 10 ** t.decimals
        d = abs(scaled - scaled.numerator // scaled.denominator - Fraction(1, 2))
        self.assertEqual(k7_boundary(it), float(d) if d < NEAR_BOUNDARY else None)
        self.assertIsNone(k7_boundary(_batch()[0]))

    def test_gold_stats(self):
        s = gold_stats(["water"] * 6 + ["fm", "low", "mitochondria"], top=3)
        self.assertEqual((s["n"], s["untestable"], s["generic"]), (9, 2, 6))
        self.assertEqual(s["untestable_or_generic"], 8)
        self.assertEqual(s["most_common"][0], ["water", 6])
        self.assertEqual(gold_stats(["water"])["most_common"], [])     # batch: no list (A6)

    def test_split_flags(self):
        items = _batch()
        twin = json.loads(json.dumps(items[0]))
        twin["qid"] = "phy_10009"
        flags = k2_split(items + [twin])
        self.assertIn("phy_10001", flags)
        self.assertTrue(all(c == "split.near_duplicate" for c, _ in flags["phy_10009"]))


class TestDownload(unittest.TestCase):

    class _Resp(io.BytesIO):
        def __init__(self, data: bytes, status: int = 200):
            super().__init__(data)
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()

    def test_download_and_resume(self):
        data = b"x" * 5000
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "f.parquet"
            part = dest.with_name(dest.name + ".part")
            part.write_bytes(data[:1200])                               # a broken earlier run
            seen = []

            def opener(req, timeout):
                seen.append(req.headers.get("Range"))
                return self._Resp(data[1200:], status=206)

            download("https://x/f", dest, size=len(data), sha256=sha256_bytes(data),
                     opener=opener, sleep=lambda s: None)
            self.assertEqual(dest.read_bytes(), data)
            self.assertEqual(seen, ["bytes=1200-"])

    def test_wrong_sha_is_kept_as_bad(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "f.parquet"
            with self.assertRaises(Stop):
                download("https://x/f", dest, size=10, sha256="0" * 64,
                         opener=lambda req, timeout: self._Resp(b"y" * 10),
                         sleep=lambda s: None)
            self.assertTrue(dest.with_name("f.parquet.bad").exists())
            self.assertFalse(dest.exists())

    def test_refused_stops(self):
        def opener(req, timeout):
            raise HTTPError("https://x/f", 404, "Not Found", {}, None)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(Stop):
                download("https://x/f", Path(d) / "f", size=10, sha256="0" * 64,
                         opener=opener, sleep=lambda s: None)


class TestRun(unittest.TestCase):

    def test_end_to_end(self):
        tree = _Tree(self)
        self.assertEqual(tree.check(), 0)
        log = techqa.read_jsonl(tree.paths.log)
        self.assertEqual([r["qid"] for r in log], [it["qid"] for it in tree.items])
        by = {r["qid"]: {f["code"] for f in r["flags"]} for r in log}
        self.assertIn("ext.near_duplicate", by["phy_10001"])            # TriviaQA tc_1, once
        self.assertEqual(log[0]["ext_best"]["id"], "tc_1")
        self.assertIn("stable.time_word", by["phy_10002"])
        self.assertIn("unique.marker", by["bio_10002"])
        self.assertIn("leak.stem", by["bio_10003"])
        self.assertIsNone(log[-1]["ext_best"])                           # executed: skipped
        flags = techqa.read_jsonl(tree.paths.flags)
        self.assertEqual([f["qid"] for f in flags], ["phy_10001", "phy_10002", "bio_10002",
                                                     "bio_10003"])
        stats = json.loads(tree.paths.sciq_stats.read_text(encoding="utf-8"))["stats"]
        self.assertEqual(stats["sciq"]["n"], 10)
        report = tree.paths.report.read_text(encoding="utf-8")
        self.assertIn("STATUS: PASS", report)
        for it in tree.items:                                            # A6
            self.assertNotIn(f" {it['gold_answers'][0]} ", report.replace("\n", " "))
        first = tree.paths.log.read_bytes()
        self.assertEqual(tree.check(), 0)
        self.assertEqual(tree.paths.log.read_bytes(), first)
        manifest = tree.paths.manifest.read_text(encoding="utf-8").split()
        self.assertEqual(manifest[0], sha256_file(tree.paths.log))

    def test_changed_batch_fails_and_writes_nothing(self):
        tree = _Tree(self)
        tree.batch_pin = "0" * 64                                        # not T3d's batch
        self.assertEqual(tree.check(), 1)
        self.assertFalse(tree.paths.log.exists())
        self.assertIn("L1 inputs      FAIL", tree.paths.report.read_text(encoding="utf-8"))

    def test_rule_failure_is_l3(self):
        items = _batch()
        items[5]["gold_answers"] = ["99999"]                             # not what it computes
        tree = _Tree(self, items)
        self.assertEqual(tree.check(), 1)
        self.assertIn("L3 rules       FAIL", tree.paths.report.read_text(encoding="utf-8"))

    def test_missing_pinned_file_stops(self):
        tree = _Tree(self)
        tree.paths.local(tree.pins["hotpotqa"]).unlink()

        def offline(req, timeout):
            raise URLError("offline")
        _echo[0] = False
        try:
            import unittest.mock as mock
            with mock.patch.object(sys.modules[__name__], "DOWNLOAD_ATTEMPTS", 1):
                code = run_check(tree.paths, tree.batch_pin, tree.pins, opener=offline)
        finally:
            _echo[0] = True
        self.assertEqual(code, 2)


class TestPins(unittest.TestCase):

    def test_pins(self):
        self.assertEqual(TQA_NOCONTEXT.sha256[:16], "48a5005c0eb4f8a4")
        self.assertEqual(HQA_DISTRACTOR.sha256[:16], "c20b638ca82b21d0")
        self.assertEqual(len(SCIQ), 3)
        self.assertTrue(all(len(p.sha256) == 64 and len(p.revision) == 40 for p in SCIQ))
        self.assertEqual(sum(p.size for p in SCIQ), 4_674_410)
        self.assertEqual(techqa.split_path(SPLIT), techqa.TECHQA_DIR / "drafts" / "t3_batch1.jsonl")


def run_tests() -> int:
    suite = unittest.TestSuite()
    for case in (TestChecks, TestDownload, TestRun, TestPins):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    n, f, e = result.testsRun, len(result.failures), len(result.errors)
    print(f"\n  {n} tests, {f} failures, {e} errors")
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T4a - automatic checks")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--check", action="store_true", help="check the batch, write the log")
    args = ap.parse_args()
    return run_tests() if args.test else run_check()


if __name__ == "__main__":
    sys.exit(main())
