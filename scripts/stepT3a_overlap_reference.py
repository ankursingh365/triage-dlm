#!/usr/bin/env python3
"""
Phase T, step T3a - the question-evidence overlap reference (D11)
=================================================================

    python scripts\\stepT3a_overlap_reference.py --test     # regression tests only
    python scripts\\stepT3a_overlap_reference.py            # measure; writes the D11 reference

Version 2 (2026-10-01). Runs on the laptop; no GPU, and no request to
Wikipedia. It uses three files from the Hugging Face Hub, each pinned to one
commit and checked against its published sha256, downloaded once (about 270 MB
in all; an interrupted download resumes). Reading Parquet needs `pyarrow`:
`python -m pip install pyarrow` if the run says it is missing.

WHY THIS STEP EXISTS
====================
D11 (Ankur, 2026-10-01). T1's grounded questions were drafted from their
passages and share 74-93% of their content words with them. BM25 would then
find a TechQA passage more easily than a TriviaQA one: a confound for
CRADLE's fact-vs-technical comparison. So the share is first measured on the
two fact datasets, and from T3 on every grounded TechQA question is written
as a paraphrase whose share falls in that range. This step measures it.

WHAT IT MEASURES - THE RULE, FIXED 2026-10-01 BEFORE ANY NUMBER EXISTED
=======================================================================
1. Statistic "overlap-1" (src/techqa.py, `evidence_overlap`): the share of a
   question's content words (the distinct words of gold_match.normalise(q)
   that are not in gold_match.STOP) found among the words of its gold
   evidence, normalised the same way. The evidence is what step 26 sees,
   "Title: text" strings. A question with no content word is left out.
2. HotpotQA: every record of the Phase C cache kept by
   data_quality.clean_records; evidence = its supporting facts.
3. TriviaQA: every record of the Phase C cache kept by clean_records whose
   question_id has TriviaQA's own Wikipedia evidence (config rc.wikipedia,
   validation) and whose answer is testable under gold_match M2. Evidence =
   "Title: s", s being the sentence of those evidence pages that contains a
   gold alias (an M2 phrase) and has the highest overlap; ties go to the
   earliest. A record with no such sentence is left out and counted.
4. Target for grounded TechQA items, per domain: the median overlap lies
   between the TriviaQA and HotpotQA medians (inclusive), and no item exceeds
   the larger of the two 90th percentiles. If the two medians are less than
   0.10 apart, the band is widened about their midpoint to a width of 0.10:
   one content word moves a single item's overlap by 0.1-0.2, so a narrower
   band could not be aimed at.

Why TriviaQA needs its own evidence file: Phase C loads TriviaQA as
`rc.nocontext`, whose `entity_pages` are empty (checked on the Hub's dataset
viewer, 2026-10-01; `src/data_quality.py` says the same; run 1 found 0 of 298
cached records with titles). The `rc.wikipedia` config carries, for each
question, the Wikipedia pages TriviaQA distributes as its evidence, with text.

Why "the best sentence" for TriviaQA: a TechQA question is written from one
sentence, which is therefore its best evidence by construction. TriviaQA's
questions were written independently of any text, so the analogue is the
answer-bearing sentence that supports the question best. The first
answer-bearing sentence, the overlap without the title, and Phase C's own
3,750-question slice are reported as sensitivity measures; the target uses
the rule above only.

WHERE THE PHASE C QUESTIONS COME FROM (version 2)
=================================================
Step 11 chose them, in the Modal container:

    data.load_records("triviaqa", n=7500,  seed=20260909) -> clean_records -> first 3,750 kept
    data.load_records("hotpotqa", n=15000, seed=20260909) -> clean_records -> all 7,370 kept

The two cache files that call wrote (triviaqa_validation_7500_20260909.json,
hotpotqa_validation_15000_20260909.json) live in that container, not on the
laptop, whose data\\raw holds only the n = 20 and n = 300 caches of Phases A-B.
Version 1 took the largest local cache for the Phase C one; run 1 therefore
measured the n = 300 pilots, and L1 rightly failed.

Version 2 rebuilds both Phase C caches by running src/data.py's own
`load_records` - not a copy of it - on pinned copies of the same Hub files:
for that one call a stand-in `datasets` module serves the rows of the pinned
Parquet file, and `cache=False` leaves data\\raw untouched. The sampling is a
seeded shuffle of the index list, so the n = 20 and n = 300 caches, written
by the real loader months earlier, are subsets of the n = 7,500 sample: L5
finds every one of their records, identical, in the rebuild.

INPUTS
======
    data\\techqa\\checks\\d11\\source\\   the three pinned Hub files (downloaded once):
        triviaqa_rc.nocontext_validation.parquet    7.3 MB   mandarjoshi/trivia_qa @ 0f7faf33a390
        hotpotqa_distractor_validation.parquet     27.5 MB   hotpotqa/hotpot_qa    @ 1908d6afbbea
        triviaqa_rc.wikipedia_validation.parquet  234.8 MB   mandarjoshi/trivia_qa @ 0f7faf33a390
    data\\raw\\{triviaqa,hotpotqa}_validation_<n>_20260909.json   local caches, for L5 only
    data\\techqa\\pilot\\t1_style_pilot.jsonl     T1 "before" numbers (optional)

OUTPUTS
=======
    data\\techqa\\checks\\d11\\d11_reference.json      every row, every summary, the target
    data\\techqa\\checks\\d11\\d11_reference.sha256    manifest (inputs and output)
    outputs\\stepT3a_overlap.txt                      the report

THE LOCKS
=========
    L1 inputs      the three files match their pinned size and sha256; the
                   TriviaQA evidence covers >= 500 questions and HotpotQA gives
                   >= 1,000 measured records
    L2 coverage    >= 70% of eligible TriviaQA questions have an answer-bearing
                   sentence, and >= 95% of kept HotpotQA records are measured
    L3 reproduce   a second, independent pass (rebuild included) gives the
                   same JSON byte for byte; an earlier reference built from
                   the same inputs is identical too
    L4 statistic   on T1's grounded items, techqa.evidence_overlap with the
                   passage alone equals T1's own review-sheet statistic
                   (n/a when the T1 split is not on this machine)
    L5 Phase C     the rebuild is Phase C's: data.SPECS still names the same
                   Hub dataset and config; step 11's selection gives the
                   documented 3,750 TriviaQA and 7,370 HotpotQA questions; and
                   every record of every comparable local cache (same split
                   and seed, n <= the Phase C n) is found, identical, in it

A reference built from different inputs is never overwritten silently: the
run stops and says so.

RUN LOG
=======
    run 1, 2026-10-01 18:24 IST (version 1): L1 FAIL, no reference written.
        The n = 300 pilot caches were measured (TriviaQA 260 questions, median
        0.500; HotpotQA 298, median 0.774); L2-L4 PASS; the 235 MB evidence
        file was downloaded and matched its sha256. Fixed in version 2 (above).

Nothing here reads a model output, a detector score or a label.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import types
import unittest
from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config                                             # noqa: E402
    from src import data                                               # noqa: E402
    from src import data_quality                                       # noqa: E402
    from src import gold_match as gm                                   # noqa: E402
    from src import techqa                                             # noqa: E402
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
# Pinned inputs, and how Phase C chose its questions
# ===========================================================================

@dataclass(frozen=True)
class Pinned:
    """One file of a Hugging Face dataset repo, pinned to a commit. Size and
    sha256 are the file's Git LFS pointer at that commit, read twice on
    2026-10-01 (the tree API and the raw pointer agreed)."""
    repo: str
    revision: str
    file: str
    size: int
    sha256: str
    local_name: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{self.file}"


TQA_REVISION = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"    # mandarjoshi/trivia_qa main, 2024-01-05
HQA_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"    # hotpotqa/hotpot_qa main, 2025-08-11

TQA_NOCONTEXT = Pinned(
    "mandarjoshi/trivia_qa", TQA_REVISION, "rc.nocontext/validation-00000-of-00001.parquet",
    7_335_321, "48a5005c0eb4f8a4ae5b9868644297fd5bf1e694aeb3dc9c8ab958cac0d5b201",
    "triviaqa_rc.nocontext_validation.parquet")
HQA_DISTRACTOR = Pinned(
    "hotpotqa/hotpot_qa", HQA_REVISION, "distractor/validation-00000-of-00001.parquet",
    27_452_575, "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    "hotpotqa_distractor_validation.parquet")
TQA_WIKIPEDIA = Pinned(
    "mandarjoshi/trivia_qa", TQA_REVISION, "rc.wikipedia/validation-00000-of-00001.parquet",
    234_778_394, "59dcbdde6c1b67b4ef0b7e2591ce682200d32b523cd311e83721716489c104c8",
    "triviaqa_rc.wikipedia_validation.parquet")


@dataclass(frozen=True)
class PhaseC:
    """How step 11 (scripts/step11_phasec_generate.py) chose one dataset's
    Phase C questions: load_records(n=n, seed=SEED), clean_records, then the
    first `take` kept records. `expected` is how many Phase C generated
    (claude/phase-c-complete.md); `hub` is data.SPECS[dataset][:2] then."""
    dataset: str
    source: Pinned
    hub: Tuple[str, Optional[str]]
    n: int
    take: int
    expected: int


PHASE_C = (
    PhaseC("triviaqa", TQA_NOCONTEXT, ("mandarjoshi/trivia_qa", "rc.nocontext"), 7500, 3750, 3750),
    PhaseC("hotpotqa", HQA_DISTRACTOR, ("hotpotqa/hotpot_qa", "distractor"), 15000, 7500, 7370),
)

D11_DIR = techqa.TECHQA_DIR / "checks" / "d11"
REPORT_PATH = config.OUT_DIR / "stepT3a_overlap.txt"
REFERENCE_FORMAT = "techqa-d11/1"

ANSWER_RULE = "M2"                  # gold_match rule whose phrases locate an answer
MIN_TQA_ELIGIBLE = 500              # L1
MIN_HQA_MEASURED = 1000             # L1
MIN_TQA_FOUND_SHARE = 0.70          # L2
MIN_HQA_MEASURED_SHARE = 0.95       # L2
MIN_BAND_WIDTH = 0.10               # rule 4: the narrowest band a domain can aim at
BIN_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
BIN_LABELS = ("<0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", ">=0.8")
DOWNLOAD_ATTEMPTS = 6
DOWNLOAD_BACKOFF_S = 5.0            # 5, 10, 20, 40, 80 s between attempts
LOCAL_CACHE_RE = r"^{dataset}_validation_(all|\d+)_{seed}\.json$"

# The rule, word for word as fixed on 2026-10-01 before any number existed.
# It is stored in the reference file and printed in the report. Version 2
# changed how the Phase C cache is obtained, not one word of the rule.
RULE = (
    "Statistic overlap-1 (src/techqa.py, evidence_overlap): the share of a question's "
    "content words (the distinct words of gold_match.normalise(question) not in "
    "gold_match.STOP) that occur among the words of its gold evidence, normalised the "
    "same way. The evidence is what step 26 sees: 'Title: text' strings. A question "
    "with no content word is left out.",
    "HotpotQA reference: every record of the Phase C cache kept by "
    "data_quality.clean_records; evidence = its supporting facts. A record without "
    "supporting facts is left out and counted.",
    "TriviaQA reference: every record of the Phase C cache kept by clean_records whose "
    "question_id has TriviaQA's own Wikipedia evidence (rc.wikipedia, validation; "
    f"{TQA_WIKIPEDIA.repo} at {TQA_WIKIPEDIA.revision}, sha256 {TQA_WIKIPEDIA.sha256}) "
    "and whose answer is testable "
    "under gold_match M2. Evidence = 'Title: s', where s is the sentence of those "
    "evidence pages that contains a gold alias (an M2 phrase) and has the highest "
    "overlap; ties go to the earliest. A record with no such sentence is left out and "
    "counted.",
    "Target for grounded TechQA items (T3 onward), per domain: the domain's median "
    "overlap lies between the TriviaQA and HotpotQA medians (inclusive), and no item's "
    "overlap exceeds the larger of the two 90th percentiles. If the two medians are "
    "less than 0.10 apart, the band is widened symmetrically about their midpoint to a "
    "width of 0.10.",
    "Fixed on 2026-10-01, before any reference number was computed. No model output is "
    "used.",
)


@dataclass
class Paths:
    """Where the step reads and writes. The tests point it at a temporary folder."""
    raw_dir: Path = config.RAW_DIR
    d11_dir: Path = D11_DIR
    report: Path = REPORT_PATH

    @property
    def source_dir(self) -> Path:
        return self.d11_dir / "source"

    def local(self, pinned: Pinned) -> Path:
        return self.source_dir / pinned.local_name

    @property
    def reference(self) -> Path:
        return self.d11_dir / "d11_reference.json"

    @property
    def manifest(self) -> Path:
        return self.d11_dir / "d11_reference.sha256"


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


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for buf in iter(lambda: fh.read(chunk), b""):
            h.update(buf)
    return h.hexdigest()


def write_atomic(path: Path, data_bytes: bytes) -> None:
    """Temporary file, then replace: an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data_bytes)
    os.replace(tmp, path)


def json_bytes(obj) -> bytes:
    """Canonical JSON: sorted keys, LF, UTF-8 - the same bytes on every platform."""
    return (json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")


def short(text: str, width: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 3] + "..."


# ===========================================================================
# Statistics
# ===========================================================================

def percentile(sorted_values: Sequence[float], p: float) -> float:
    """Linear interpolation between order statistics (numpy's default method):
    position (n - 1) * p, 0-based. `sorted_values` must be sorted and non-empty."""
    n = len(sorted_values)
    if n == 0:
        raise ValueError("percentile of an empty list")
    pos = (n - 1) * p
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def median_ci95(sorted_values: Sequence[float]) -> Tuple[float, float]:
    """Distribution-free 95% interval for the median, from order statistics:
    ranks n/2 -/+ 0.98 sqrt(n) (the normal approximation to Binomial(n, 1/2)),
    1-based, clipped to [1, n]."""
    n = len(sorted_values)
    half_width = 1.96 * math.sqrt(n) / 2
    j = max(1, math.floor(n / 2 - half_width))
    k = min(n, math.ceil(n / 2 + 1 + half_width))
    return sorted_values[j - 1], sorted_values[k - 1]


def bins(sorted_values: Sequence[float]) -> List[int]:
    """Counts in [0, .2), [.2, .4), [.4, .6), [.6, .8), [.8, 1.0]. The 1e-9
    keeps 0.6 / 0.2 = 2.9999999999999996 in the bin [.6, .8)."""
    counts = [0] * (len(BIN_EDGES) - 1)
    for v in sorted_values:
        i = min(len(counts) - 1, int(v / 0.2 + 1e-9))
        counts[i] += 1
    return counts


def summarise(values: Iterable[float]) -> dict:
    v = sorted(values)
    if not v:
        return {"n": 0}
    lo, hi = median_ci95(v)
    return {"n": len(v), "mean": math.fsum(v) / len(v), "p10": percentile(v, 0.10),
            "p25": percentile(v, 0.25), "median": percentile(v, 0.50),
            "p75": percentile(v, 0.75), "p90": percentile(v, 0.90),
            "median_ci95": [lo, hi], "bins": bins(v)}


def words_summary(values: Iterable[int]) -> dict:
    v = sorted(values)
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": math.fsum(v) / len(v), "median": percentile(v, 0.5)}


# ===========================================================================
# Pinned files: download, verify, read
# ===========================================================================

def verify_file(path: Path, size: int, sha256: str) -> Optional[str]:
    """None when the file has the pinned size and sha256; otherwise why not."""
    if not path.is_file():
        return f"{path} does not exist"
    got = path.stat().st_size
    if got != size:
        return f"{path.name} has {got:,} bytes, expected {size:,}"
    digest = sha256_file(path)
    if digest != sha256:
        return f"{path.name} has sha256 {digest}, expected {sha256}"
    return None


def download(url: str, dest: Path, *, size: int, sha256: str,
             opener: Optional[Callable] = None, sleep: Callable[[float], None] = time.sleep,
             log: Callable[[str], None] = say, chunk: int = 1 << 20) -> None:
    """Fetch `url` into `dest`, resuming a partial download (`dest`.part, HTTP
    Range), and accept it only with the pinned size and sha256.

    Network errors and 5xx / 408 / 429 are retried with waits of 5, 10, 20 ...
    s (at most DOWNLOAD_ATTEMPTS); other HTTP errors stop at once. A finished
    file with the wrong sha256 is kept as `dest`.bad and the run stops.
    """
    opener = opener or urlopen
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = "no attempt made"
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        have = part.stat().st_size if part.exists() else 0
        if have > size:                       # cannot be ours: start again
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
                if mode == "wb" and have:
                    log("           the server ignored the resume request; starting again")
                    have = 0
                step = max(size // 10, 1)
                next_mark = (have // step + 1) * step
                with open(part, mode) as fh:
                    while True:
                        buf = resp.read(chunk)
                        if not buf:
                            break
                        fh.write(buf)
                        have += len(buf)
                        if have >= next_mark:
                            log(f"           {have / 1e6:7.1f} MB of {size / 1e6:.1f} MB")
                            next_mark += step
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
        log(f"           {last} - waiting {wait:.0f} s (attempt {attempt} of "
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


def ensure_pinned(pinned: Pinned, paths: Paths, opener: Optional[Callable],
                  sleep: Callable[[float], None]) -> Path:
    """The local copy of a pinned file: downloaded if absent, verified always."""
    path = paths.local(pinned)
    if not path.exists():
        say(f"    {pinned.local_name}: downloading {pinned.size / 1e6:.1f} MB (one time)")
        say(f"              {pinned.url}")
        try:
            download(pinned.url, path, size=pinned.size, sha256=pinned.sha256,
                     opener=opener, sleep=sleep)
        except Stop as exc:
            raise Stop(f"{exc}\n           If the download keeps failing, open the URL above "
                       f"in a browser and save the file as\n           {path}") from None
    problem = verify_file(path, pinned.size, pinned.sha256)
    if problem:
        raise Stop(f"{problem}. Delete {path.name} and run again to download it afresh.")
    say(f"    {pinned.local_name:<42} {pinned.size / 1e6:6.1f} MB  sha256 matches "
        f"({pinned.repo} @ {pinned.revision[:12]})")
    return path


def _pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise Stop("pyarrow is not installed. Install it in this environment with\n"
                   "             python -m pip install pyarrow\n"
                   "           and run the same command again.") from None
    return pa, pq


def read_rows(path: Path) -> List[dict]:
    """Every row of a small Parquet file, in file order, as the dicts the
    `datasets` library would return (struct columns become dicts of lists)."""
    _, pq = _pyarrow()
    return pq.read_table(str(path)).to_pylist()


def iter_evidence(path: Path, wanted: Iterable[str], stats: dict
                  ) -> Iterator[Tuple[str, List[Tuple[str, str]]]]:
    """(question_id, [(title, wiki_context), ...]) for every row of
    TriviaQA's evidence file whose question_id is wanted, in file order.

    Rows are read in batches and only the wanted ones become Python strings,
    so the 235 MB file is scanned in bounded memory. `stats["rows"]` counts
    the rows of the file.
    """
    pa, pq = _pyarrow()
    wanted = set(wanted)
    stats["rows"] = 0
    pf = pq.ParquetFile(str(path))
    for batch in pf.iter_batches(batch_size=128, columns=["question_id", "entity_pages"]):
        qids = batch.column(batch.schema.get_field_index("question_id")).to_pylist()
        stats["rows"] += len(qids)
        idx = [i for i, q in enumerate(qids) if q in wanted]
        if not idx:
            continue
        pages = batch.take(pa.array(idx, type=pa.int64())).column(
            batch.schema.get_field_index("entity_pages")).to_pylist()
        for i, ep in zip(idx, pages):
            yield qids[i], _title_text_pairs(ep)


def _title_text_pairs(ep) -> List[Tuple[str, str]]:
    """(title, wiki_context) pairs from one `entity_pages` cell. The Hub's
    Parquet stores it as a struct of lists (the datasets Sequence-of-dict
    convention); a list of structs is accepted too, in case a re-conversion
    changes the layout."""
    if not ep:
        return []
    if isinstance(ep, dict):
        pairs = zip(ep.get("title") or [], ep.get("wiki_context") or [])
    else:
        pairs = ((d.get("title"), d.get("wiki_context")) for d in ep if isinstance(d, dict))
    return [(str(t), str(c)) for t, c in pairs if t is not None and c is not None]


# ===========================================================================
# Phase C's question sets, rebuilt with src/data.py's own loader
# ===========================================================================

_ABSENT = object()


@contextmanager
def datasets_serving(rows: List[dict]):
    """For the duration of the block, `from datasets import load_dataset`
    returns `rows` - the pinned file's rows - instead of downloading from the
    Hub. The real `datasets` module, if installed, is restored afterwards.
    Yields the list of (path, config, split) calls made, for L5."""
    calls: List[Tuple[str, Optional[str], Optional[str]]] = []
    stub = types.ModuleType("datasets")

    def load_dataset(path, name=None, split=None, **kwargs):
        calls.append((path, name, split))
        return rows
    stub.load_dataset = load_dataset
    saved = sys.modules.get("datasets", _ABSENT)
    sys.modules["datasets"] = stub
    try:
        yield calls
    finally:
        if saved is _ABSENT:
            sys.modules.pop("datasets", None)
        else:
            sys.modules["datasets"] = saved


def rebuild_cache(phase: PhaseC, rows: List[dict], seed: int
                  ) -> Tuple[List[data.QARecord], List[tuple]]:
    """data.load_records(phase.dataset, n=phase.n, seed=seed) - the pipeline's
    own function, unchanged - run on the pinned rows, with no cache read or
    written. Returns the records and the Hub calls it made."""
    with datasets_serving(rows) as calls:
        records = data.load_records(phase.dataset, n=phase.n, seed=seed,
                                    split="validation", cache=False)
    return records, list(calls)


def cache_bytes(records: Sequence[data.QARecord]) -> bytes:
    """The bytes load_records writes to its cache file on Linux (Modal), where
    text mode keeps the LF line endings of json.dumps."""
    return json.dumps([r.to_json() for r in records], ensure_ascii=False,
                      indent=1).encode("utf-8")


def _record_key(rec_json: dict) -> str:
    return json.dumps(rec_json, ensure_ascii=False, sort_keys=True)


def check_local_caches(phase: PhaseC, records: Sequence[data.QARecord], raw_dir: Path,
                       seed: int, split_rows: int) -> Tuple[List[dict], List[str]]:
    """L5, third part. Every local cache of the same dataset, split and seed
    whose sample is contained in the Phase C sample (n <= phase.n, or both
    take the whole split) must have each of its records, identical, in the
    rebuild. Larger samples are listed as not comparable."""
    rx = re.compile(LOCAL_CACHE_RE.format(dataset=phase.dataset, seed=seed))
    pool = Counter(_record_key(r.to_json()) for r in records)
    checked: List[dict] = []
    fails: List[str] = []
    files = sorted(p for p in raw_dir.iterdir() if rx.match(p.name)) if raw_dir.is_dir() else []
    for p in files:
        label = rx.match(p.name).group(1)
        n = split_rows if label == "all" else int(label)
        whole = n >= split_rows and phase.n >= split_rows
        if n > phase.n and not whole:
            checked.append({"file": p.name, "comparable": False})
            continue
        cached = json.loads(p.read_text(encoding="utf-8"))
        left = Counter(pool)
        missing: List[dict] = []
        for rec in cached:
            key = _record_key(rec)
            if left[key] > 0:
                left[key] -= 1
            else:
                missing.append(rec)
        checked.append({"file": p.name, "comparable": True, "records": len(cached),
                        "found": len(cached) - len(missing)})
        if missing:
            fails.append(f"{p.name}: {len(missing)} of {len(cached)} records are not in the "
                         f"rebuilt Phase C cache; {_first_difference(missing[0], records)}")
    return checked, fails


def _first_difference(cached: dict, records: Sequence[data.QARecord]) -> str:
    """Why one cached record is not in the rebuild: which fields differ from
    the rebuilt record with the same qid, or that the qid is absent."""
    qid = cached.get("qid")
    same = [r.to_json() for r in records if r.qid == qid]
    if not same:
        return f"e.g. qid {qid!r} is not in the rebuilt sample"
    fields = sorted(k for k in set(cached) | set(same[0]) if cached.get(k) != same[0].get(k))
    return f"e.g. qid {qid!r} differs in {', '.join(fields)}"


def sample_rows(n_rows: int, n: Optional[int], seed: int) -> List[int]:
    """The row indices load_records samples, by its own procedure (a seeded
    shuffle of the index list, the first n, sorted back). Repeated here only
    to report which rows of the file Phase C used; the records themselves
    always come from load_records."""
    idx = list(range(n_rows))
    if n is not None and n < len(idx):
        random.Random(seed).shuffle(idx)
        idx = sorted(idx[:n])
    return idx


def dedupe(records: Sequence[data.QARecord]) -> Tuple[List[data.QARecord], int]:
    """One record per qid, the first kept; and how many repeats were dropped."""
    seen, out = set(), []
    for r in records:
        if r.qid not in seen:
            seen.add(r.qid)
            out.append(r)
    return out, len(records) - len(out)


def phase_c_questions(phase: PhaseC, path: Path, raw_dir: Path, seed: int) -> dict:
    """One dataset's Phase C cache, rebuilt and checked, with step 11's
    selection. Everything is derived from the pinned file alone."""
    rows = read_rows(path)
    records, calls = rebuild_cache(phase, rows, seed)
    fails: List[str] = []
    spec = tuple(data.SPECS[phase.dataset][:2])
    if spec != phase.hub:
        fails.append(f"data.SPECS[{phase.dataset!r}] is now {spec}, not {phase.hub}: the "
                     f"rebuild would not be Phase C's")
    if calls != [(phase.hub[0], phase.hub[1], "validation")]:
        fails.append(f"load_records asked the Hub for {calls}, expected {phase.hub}")
    checked, cache_fails = check_local_caches(phase, records, raw_dir, seed, len(rows))
    fails += cache_fails
    cache_sha = hashlib.sha256(cache_bytes(records)).hexdigest()
    # Which rows of the file the records came from. load_records skips no
    # row of a well-formed file, so record k is sample row k; if it ever
    # skips one, the mapping is ambiguous and the row report is left out.
    sample = sample_rows(len(rows), phase.n, seed)
    row_of = ({id(r): sample[k] for k, r in enumerate(records)}
              if len(records) == len(sample) else {})
    kept_all, _, report = data_quality.clean_records(records)    # rewrites TriviaQA aliases
    selected = kept_all[:phase.take]
    used = sorted(row_of[id(r)] for r in selected) if row_of else []
    kept, kept_repeats = dedupe(kept_all)
    selected_unique, selected_repeats = dedupe(selected)
    if len(selected) != phase.expected:
        fails.append(f"step 11's selection gives {len(selected):,} {phase.dataset} questions; "
                     f"Phase C generated {phase.expected:,}")
    info = OrderedDict([
        ("hub_file", {"repo": phase.source.repo, "revision": phase.source.revision,
                      "file": phase.source.file, "sha256": phase.source.sha256,
                      "size": phase.source.size}),
        ("load_records", {"n": phase.n, "seed": seed, "split": "validation"}),
        ("split_rows", len(rows)), ("records", len(records)), ("cache_sha256_linux", cache_sha),
        ("kept", report["n_kept"]), ("excluded", report["n_excluded"]),
        ("repeated_qids_dropped", kept_repeats),
        ("with_evidence_titles", sum(1 for r in kept if r.evidence_titles)),
        ("phase_c_selected", len(selected)), ("phase_c_repeated_qids", selected_repeats),
        ("phase_c_rows", {"first": used[0], "median": used[len(used) // 2], "last": used[-1],
                          "of": len(rows)} if used else None),
    ])
    return {"info": info, "kept": kept, "phase_c_qids": [r.qid for r in selected_unique],
            "checked": checked, "fails": fails}


# ===========================================================================
# The measurements
# ===========================================================================

def answer_patterns(golds: Sequence[str]) -> List["re.Pattern"]:
    """Word-bounded patterns for the M2 phrases of a record's gold aliases."""
    return [re.compile(r"\b" + re.escape(value) + r"\b")
            for kind, value in gm.targets(golds, ANSWER_RULE) if kind == "phrase"]


def answer_sentences(patterns: Sequence["re.Pattern"],
                     pages: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Every (title, sentence) of the pages, in page and text order, whose
    normalised text contains an answer phrase. Each line of a page is split
    into sentences on its own, so a heading line never joins a sentence;
    sentences with formula markup are skipped, as they are for TechQA."""
    out: List[Tuple[str, str]] = []
    for title, text in pages:
        for block in str(text).split("\n"):
            nb = gm.normalise(block)
            if not nb or not any(p.search(nb) for p in patterns):
                continue
            for s in tw.split_sentences(block):
                if tw.FORMULA_MARK in s:
                    continue
                ns = gm.normalise(s)
                if any(p.search(ns) for p in patterns):
                    out.append((title, s))
    return out


NO_EVIDENCE = "no TriviaQA Wikipedia evidence"
NOT_FOUND = "no answer-bearing sentence"


def triviaqa_row(rec: data.QARecord, pages: Sequence[Tuple[str, str]]
                 ) -> Tuple[str, Optional[dict]]:
    """Rule 3 for one record: ("found", row) or (reason it is left out, None)."""
    if not pages:
        return NO_EVIDENCE, None
    patterns = answer_patterns(rec.gold_answers)
    if not patterns:
        return "answer not testable (M2)", None
    if not techqa.content_words(rec.question):
        return "no content word", None
    cands = answer_sentences(patterns, pages)
    if not cands:
        return NOT_FOUND, None
    scored = [(techqa.evidence_overlap(rec.question, [f"{t}: {s}"]), k, t, s)
              for k, (t, s) in enumerate(cands)]
    best = max(scored, key=lambda x: (x[0], -x[1]))
    return "found", {"qid": rec.qid, "question": rec.question, "pages": len(pages),
                     "answer_sentences": len(cands), "title": best[2], "sentence": best[3],
                     "overlap": best[0],
                     "overlap_no_title": techqa.evidence_overlap(rec.question, [best[3]]),
                     "overlap_first": scored[0][0]}


def measure_triviaqa(records: Sequence[data.QARecord], evidence_path: Path) -> dict:
    """Rule 3 for every record (one per qid), in record order."""
    by_qid = {r.qid: r for r in records}
    results: Dict[str, Tuple[str, Optional[dict]]] = {}
    stats = {"rows": 0}
    repeated = 0
    for qid, pages in iter_evidence(evidence_path, by_qid, stats):
        if qid in results:
            repeated += 1
            continue
        results[qid] = triviaqa_row(by_qid[qid], pages)
    rows: List[dict] = []
    left_out: Counter = Counter()
    not_found: List[str] = []
    for r in records:
        status, row = results.get(r.qid, (NO_EVIDENCE, None))
        if status == "found":
            rows.append(row)
        else:
            left_out[status] += 1
            if status == NOT_FOUND:
                not_found.append(r.qid)
    return {"evidence_file_rows": stats["rows"], "evidence_repeated_qids": repeated,
            "with_evidence": len(records) - left_out[NO_EVIDENCE],
            "eligible": len(rows) + left_out[NOT_FOUND], "found": len(rows),
            "left_out": dict(sorted(left_out.items())), "not_found_qids": not_found,
            "rows": rows}


def strip_titles(passages: Sequence[str], titles: Sequence[str]) -> List[str]:
    """'Title: text' -> 'text' for the record's own titles (longest match first,
    because a title may itself contain ': ')."""
    out = []
    for p in passages:
        for t in sorted(titles, key=len, reverse=True):
            if p.startswith(t + ": "):
                p = p[len(t) + 2:]
                break
        out.append(p)
    return out


def hotpotqa_rows(records: Sequence[data.QARecord]) -> Tuple[List[dict], Counter]:
    """Rule 2."""
    rows: List[dict] = []
    left_out: Counter = Counter()
    for rec in records:
        if not rec.evidence_passages:
            left_out["no supporting facts"] += 1
            continue
        ov = techqa.evidence_overlap(rec.question, rec.evidence_passages)
        if ov is None:
            left_out["no content word"] += 1
            continue
        rows.append({"qid": rec.qid, "question": rec.question, "overlap": ov,
                     "facts": len(rec.evidence_passages),
                     "overlap_no_title": techqa.evidence_overlap(
                         rec.question, strip_titles(rec.evidence_passages, rec.evidence_titles))})
    return rows, left_out


def t1_overlap(question: str, passage: str) -> float:
    """T1's review-sheet statistic, copied verbatim from
    stepT1_style_pilot.overlap (old step scripts are not imported or edited)."""
    q = {w for w in gm.normalise(question).split() if w not in gm.STOP}
    p = set(gm.normalise(passage).split())
    return len(q & p) / len(q) if q else 0.0


def load_t1_records() -> Optional[List[data.QARecord]]:
    """T1's grounded items as step 26 would see them; None when the split is absent."""
    if not techqa.split_path("t1_pilot").exists():
        return None
    out = []
    for d in techqa.DOMAINS:
        out += [r for r in data.load_records(f"techqa_{d}", split="t1_pilot")
                if r.evidence_passages]
    return out


def t1_rows(records: Optional[Sequence[data.QARecord]]) -> Tuple[List[dict], List[str]]:
    """T1's grounded items under overlap-1, and the L4 identity check."""
    if records is None:
        return [], []
    rows, fails = [], []
    for r in records:
        passage = strip_titles(r.evidence_passages, r.evidence_titles)[0]
        no_title = techqa.evidence_overlap(r.question, [passage])
        if no_title is None or no_title != t1_overlap(r.question, passage):
            fails.append(f"{r.qid}: overlap-1 {no_title} != T1 {t1_overlap(r.question, passage)}")
        rows.append({"qid": r.qid, "domain": techqa.domain_of_dataset(r.dataset),
                     "overlap": techqa.evidence_overlap(r.question, r.evidence_passages),
                     "overlap_no_title": no_title})
    return rows, fails


def derive_target(tqa: dict, hqa: dict) -> dict:
    """Rule 4. The 1e-12 keeps a band of exactly 0.10 (0.5 to 0.6, whose float
    difference is 0.0999...98) from being 'widened' by rounding error."""
    lo, hi = sorted([tqa["median"], hqa["median"]])
    widened = hi - lo < MIN_BAND_WIDTH - 1e-12
    if widened:
        mid = (lo + hi) / 2
        lo, hi = mid - MIN_BAND_WIDTH / 2, mid + MIN_BAND_WIDTH / 2
    return {"domain_median_band": [lo, hi], "band_widened": widened,
            "medians": {"triviaqa": tqa["median"], "hotpotqa": hqa["median"]},
            "item_cap": max(tqa["p90"], hqa["p90"])}


def t1_against_target(rows: Sequence[dict], target: dict) -> "OrderedDict[str, dict]":
    lo, hi = target["domain_median_band"]
    out: "OrderedDict[str, dict]" = OrderedDict()
    for d in techqa.DOMAINS:
        vals = sorted(r["overlap"] for r in rows if r["domain"] == d)
        if not vals:
            continue
        med = percentile(vals, 0.5)
        out[d] = {"n": len(vals), "median": med, "in_band": lo <= med <= hi,
                  "above_cap": sum(v > target["item_cap"] for v in vals),
                  "mean_no_title": math.fsum(r["overlap_no_title"] for r in rows
                                             if r["domain"] == d) / len(vals)}
    return out


def lengths(records: Sequence[data.QARecord]) -> dict:
    return {"question_words": words_summary(len(r.question.split()) for r in records),
            "answer_words": words_summary(len(r.gold_answers[0].split())
                                          for r in records if r.gold_answers)}


def one_pass(phase_c: Sequence[PhaseC], files: Dict[str, Path], evidence_path: Path,
             raw_dir: Path, seed: int) -> dict:
    """Everything the reference holds except T1 and the target, computed from
    the pinned files alone. Run twice: the second run is LOCK L3."""
    q = {p.dataset: phase_c_questions(p, files[p.dataset], raw_dir, seed) for p in phase_c}
    tq, hq = q["triviaqa"], q["hotpotqa"]
    t = measure_triviaqa(tq["kept"], evidence_path)
    slice_qids = set(tq["phase_c_qids"])
    t.update({
        "summary": summarise(r["overlap"] for r in t["rows"]),
        "summary_first_sentence": summarise(r["overlap_first"] for r in t["rows"]),
        "summary_no_title": summarise(r["overlap_no_title"] for r in t["rows"]),
        "summary_phase_c_slice": summarise(r["overlap"] for r in t["rows"]
                                           if r["qid"] in slice_qids),
        "lengths": lengths(tq["kept"])})
    h_rows, h_left = hotpotqa_rows(hq["kept"])
    h = {"measured": len(h_rows), "left_out": dict(sorted(h_left.items())),
         "summary": summarise(r["overlap"] for r in h_rows),
         "summary_no_title": summarise(r["overlap_no_title"] for r in h_rows),
         "lengths": lengths(hq["kept"]), "rows": h_rows}
    return {"inputs": OrderedDict((d, q[d]["info"]) for d in ("triviaqa", "hotpotqa")),
            "phase_c_check": {d: {"local_caches": q[d]["checked"], "fails": q[d]["fails"]}
                              for d in ("triviaqa", "hotpotqa")},
            "kept": {d: len(q[d]["kept"]) for d in q},
            "triviaqa": t, "hotpotqa": h}


# ===========================================================================
# The LOCKs
# ===========================================================================

def lock_inputs(m: dict) -> List[str]:
    fails = []
    if m["triviaqa"]["with_evidence"] < MIN_TQA_ELIGIBLE:
        fails.append(f"TriviaQA evidence covers {m['triviaqa']['with_evidence']} questions "
                     f"(at least {MIN_TQA_ELIGIBLE} needed)")
    if m["hotpotqa"]["measured"] < MIN_HQA_MEASURED:
        fails.append(f"HotpotQA measured {m['hotpotqa']['measured']} records "
                     f"(at least {MIN_HQA_MEASURED} needed)")
    return fails


def lock_coverage(m: dict) -> List[str]:
    fails = []
    t = m["triviaqa"]
    share = t["found"] / t["eligible"] if t["eligible"] else 0.0
    if share < MIN_TQA_FOUND_SHARE:
        fails.append(f"TriviaQA: {t['found']} of {t['eligible']} eligible questions "
                     f"({share:.1%}) have an answer-bearing sentence; at least "
                     f"{MIN_TQA_FOUND_SHARE:.0%} needed")
    kept = m["kept"]["hotpotqa"]
    h_share = m["hotpotqa"]["measured"] / kept if kept else 0.0
    if h_share < MIN_HQA_MEASURED_SHARE:
        fails.append(f"HotpotQA: {m['hotpotqa']['measured']} of {kept} kept records "
                     f"measured ({h_share:.1%}); at least {MIN_HQA_MEASURED_SHARE:.0%} needed")
    return fails


def lock_phase_c(m: dict) -> List[str]:
    return [f for d in ("triviaqa", "hotpotqa") for f in m["phase_c_check"][d]["fails"]]


# ===========================================================================
# The run
# ===========================================================================

def _fmt(v: float) -> str:
    return f"{v:.3f}"


def report_summary(label: str, s: dict) -> None:
    if not s.get("n"):
        say(f"    {label:<26} n = 0")
        return
    lo, hi = s["median_ci95"]
    say(f"    {label:<26} {s['n']:6,d}  {_fmt(s['mean'])}  {_fmt(s['p10'])}  {_fmt(s['p25'])}"
        f"  {_fmt(s['median'])}  [{_fmt(lo)}, {_fmt(hi)}]  {_fmt(s['p75'])}  {_fmt(s['p90'])}")


def report_bins(label: str, s: dict) -> None:
    if not s.get("n"):
        return
    shares = " ".join(f"{c / s['n']:8.1%}" for c in s["bins"])
    say(f"    {label:<26} {shares}")


def report_inputs(m: dict) -> None:
    say("")
    say("  PHASE C QUESTIONS, REBUILT (src/data.py load_records on the pinned files)")
    for d in ("triviaqa", "hotpotqa"):
        i = m["inputs"][d]
        lr = i["load_records"]
        say(f"    {d:<9} load_records(n={lr['n']:,}, seed={lr['seed']}) on {i['split_rows']:,} "
            f"validation rows -> {i['records']:,} records -> {i['kept']:,} kept"
            + (f" ({i['repeated_qids_dropped']} repeated qids dropped)"
               if i["repeated_qids_dropped"] else ""))
        say(f"              step 11's selection: {i['phase_c_selected']:,} questions"
            + (f" ({i['phase_c_repeated_qids']} repeat an earlier qid)"
               if i["phase_c_repeated_qids"] else "")
            + f"; records with evidence titles: {i['with_evidence_titles']:,}")
        if i["phase_c_rows"]:
            r = i["phase_c_rows"]
            say(f"              rows of the file it uses: {r['first']:,} to {r['last']:,} of "
                f"{r['of']:,} (median {r['median']:,})")
        say(f"              cache sha256 (as load_records writes it on Modal): "
            f"{i['cache_sha256_linux'][:16]}...")
        for c in m["phase_c_check"][d]["local_caches"]:
            if c["comparable"]:
                say(f"              local {c['file']}: {c['found']:,} of {c['records']:,} "
                    f"records found, identical")
            else:
                say(f"              local {c['file']}: larger sample, not comparable")


def report_results(m: dict, t1_r: List[dict], t1_check: dict, target: Optional[dict],
                   t1_lengths: Optional[dict] = None) -> None:
    t1_lengths = t1_lengths or {}
    t, h = m["triviaqa"], m["hotpotqa"]
    say("")
    say("  TRIVIAQA (its own Wikipedia evidence; the best answer-bearing sentence)")
    say(f"    rows in the evidence file          {t['evidence_file_rows']:,}"
        + (f" ({t['evidence_repeated_qids']} repeated qids skipped)" if t["evidence_repeated_qids"] else ""))
    say(f"    kept questions with evidence pages {t['with_evidence']:,}")
    say(f"    eligible (testable answer)         {t['eligible']:,}")
    say(f"    measured (answer sentence found)   {t['found']:,}"
        + (f"  = {t['found'] / t['eligible']:.1%} of eligible" if t["eligible"] else ""))
    for reason, n in t["left_out"].items():
        say(f"      left out: {reason:<32} {n:,}")
    say("")
    say("  HOTPOTQA (supporting facts)")
    say(f"    measured                           {h['measured']:,}")
    for reason, n in h["left_out"].items():
        say(f"      left out: {reason:<32} {n:,}")
    say("")
    say(f"    {'OVERLAP-1':<26} {'n':>6}  {'mean':>5}  {'P10':>5}  {'P25':>5}  "
        f"{'med.':>5}  {'95% CI, median':^14}  {'P75':>5}  {'P90':>5}")
    report_summary("TriviaQA (best sentence)", t["summary"])
    report_summary("TriviaQA (first sentence)", t["summary_first_sentence"])
    report_summary("TriviaQA (no title)", t["summary_no_title"])
    report_summary("TriviaQA (Phase C slice)", t["summary_phase_c_slice"])
    report_summary("HotpotQA", h["summary"])
    report_summary("HotpotQA (no title)", h["summary_no_title"])
    if t1_r:
        report_summary("T1 pilot grounded", summarise(r["overlap"] for r in t1_r))
    say("")
    say(f"    {'DISTRIBUTION':<26} " + " ".join(f"{b:>8}" for b in BIN_LABELS))
    report_bins("TriviaQA (best sentence)", t["summary"])
    report_bins("HotpotQA", h["summary"])
    if t1_r:
        report_bins("T1 pilot grounded", summarise(r["overlap"] for r in t1_r))
    say("")
    say(f"    {'LENGTHS (words)':<26} {'question mean / median':>24}   {'answer mean / median':>22}")
    for label, lg in (("TriviaQA (kept)", t["lengths"]), ("HotpotQA (kept)", h["lengths"]),
                      ("T1 pilot grounded", t1_lengths)):
        q, a = lg.get("question_words", {}), lg.get("answer_words", {})
        if q.get("n"):
            say(f"    {label:<26} {q['mean']:15.1f} / {q['median']:6.1f}   "
                f"{a['mean']:13.1f} / {a['median']:6.1f}")
    say("    (descriptive only; not part of the D11 target)")
    say("")
    say("  EXAMPLES - TriviaQA, the first five measured")
    for r in t["rows"][:5]:
        say(f"    {r['overlap']:.3f}  Q: {short(r['question'], 66)}")
        say(f"           E: {short(r['title'] + ': ' + r['sentence'], 66)}")
    say("  EXAMPLES - HotpotQA, the first three measured")
    for r in h["rows"][:3]:
        say(f"    {r['overlap']:.3f}  Q: {short(r['question'], 66)}  ({r['facts']} facts)")
    say("")
    if target is None:
        say("  D11 TARGET: not computed (a reference set is empty)")
        return
    lo, hi = target["domain_median_band"]
    say("  D11 TARGET (the rule fixed on 2026-10-01, applied to the numbers above)")
    say(f"    each domain's median overlap within [{lo:.3f}, {hi:.3f}]"
        + ("  (widened to 0.10; the two medians are closer than that)"
           if target.get("band_widened") else ""))
    say(f"    no grounded item above {target['item_cap']:.3f}")
    if t1_check:
        say("")
        say("  T1 PILOT AGAINST THE TARGET (style-pilot record; not part of v1.0)")
        say("    domain        n   median  in band   above cap   mean without title (T1's number)")
        for d, c in t1_check.items():
            say(f"    {d:<12} {c['n']:3d}   {c['median']:.3f}   {'yes' if c['in_band'] else 'NO ':<7}"
                f"   {c['above_cap']:5d}       {c['mean_no_title']:.3f}")


def run(paths: Paths = Paths(), opener: Optional[Callable] = None,
        sleep: Callable[[float], None] = time.sleep,
        t1_loader: Callable[[], Optional[List[data.QARecord]]] = load_t1_records,
        phase_c: Sequence[PhaseC] = PHASE_C, evidence: Pinned = TQA_WIKIPEDIA,
        seed: int = config.SEED) -> int:
    """The whole step. Exit code: 0 PASS, 1 FAIL, 2 STOPPED. The tests pass
    miniature `phase_c` and `evidence` files; a real run uses the defaults."""
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T3a: question-evidence overlap reference (D11), version 2")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    try:
        return _run(paths, opener, sleep, t1_loader, phase_c, evidence, seed)
    except Stop as exc:
        say("")
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        save_report(paths.report)
        return 2


def _run(paths, opener, sleep, t1_loader, phase_c, evidence, seed) -> int:
    if not hasattr(techqa, "evidence_overlap"):
        raise Stop("src\\techqa.py is the T1 version; save the T3a version (it adds "
                   "evidence_overlap) and run again")
    say(f"  statistic : {techqa.OVERLAP_STAT} (src/techqa.py, evidence_overlap)")
    say("")
    say("  PINNED FILES (data\\techqa\\checks\\d11\\source)")
    files = {p.dataset: ensure_pinned(p.source, paths, opener, sleep) for p in phase_c}
    evidence_path = ensure_pinned(evidence, paths, opener, sleep)
    t1_recs = t1_loader()
    say("    t1 pilot  " + (f"{len(t1_recs)} grounded items" if t1_recs is not None
                             else "not found on this machine (the T1 numbers are skipped)"))

    say("")
    say("  MEASURING (two independent passes, each rebuilding Phase C; the second is L3)")
    say("    each pass reads every pinned file once; this takes a few minutes")
    first = one_pass(phase_c, files, evidence_path, paths.raw_dir, seed)
    say(f"    pass 1 done: TriviaQA {first['triviaqa']['found']:,} measured, "
        f"HotpotQA {first['hotpotqa']['measured']:,} measured")
    second = one_pass(phase_c, files, evidence_path, paths.raw_dir, seed)
    say("    pass 2 done")
    report_inputs(first)

    t1_r, l4 = t1_rows(t1_recs)
    tsum, hsum = first["triviaqa"]["summary"], first["hotpotqa"]["summary"]
    target = derive_target(tsum, hsum) if tsum.get("n") and hsum.get("n") else None
    t1_check = t1_against_target(t1_r, target) if (target and t1_r) else OrderedDict()

    evidence_desc = {"repo": evidence.repo, "revision": evidence.revision,
                     "file": evidence.file, "sha256": evidence.sha256, "size": evidence.size}
    reference = OrderedDict([
        ("format", REFERENCE_FORMAT), ("statistic", techqa.OVERLAP_STAT), ("rule", list(RULE)),
        ("inputs", OrderedDict([*first["inputs"].items(), ("evidence_file", evidence_desc)])),
        ("phase_c_check", first["phase_c_check"]),
        ("triviaqa", first["triviaqa"]), ("hotpotqa", first["hotpotqa"]),
        ("t1_pilot", {"rows": t1_r, "by_domain": t1_check,
                      "lengths": lengths(t1_recs) if t1_recs else {}}),
        ("target", target),
    ])
    out_bytes = json_bytes(reference)
    again = OrderedDict(reference)
    again["inputs"] = OrderedDict([*second["inputs"].items(), ("evidence_file", evidence_desc)])
    for key in ("phase_c_check", "triviaqa", "hotpotqa"):
        again[key] = second[key]
    l3 = [] if json_bytes(again) == out_bytes else [
        "the second pass over the same files gave a different result"]
    if paths.reference.exists():
        old = json.loads(paths.reference.read_text(encoding="utf-8"))
        if old.get("inputs") != json.loads(json.dumps(reference["inputs"])) \
                or old.get("rule") != list(RULE):
            raise Stop(f"{paths.reference} was built from different inputs or a different "
                       f"rule. It is not overwritten: move it aside to build a new reference.")
        if paths.reference.read_bytes() != out_bytes:
            l3.append("an earlier reference built from the same inputs differs from this run")

    l1 = lock_inputs(first)
    l2 = lock_coverage(first)
    l5 = lock_phase_c(first)

    report_results(first, t1_r, t1_check, target, reference["t1_pilot"]["lengths"])

    failed = bool(l1 or l2 or l3 or l4 or l5)
    if not failed:
        write_atomic(paths.reference, out_bytes)
        manifest = [f"{p.source.sha256}  {p.source.repo}@{p.source.revision[:12]}/{p.source.file}"
                    for p in phase_c]
        manifest.append(f"{evidence.sha256}  {evidence.repo}@{evidence.revision[:12]}/{evidence.file}")
        manifest.append(f"{hashlib.sha256(out_bytes).hexdigest()}  "
                        f"data/techqa/checks/d11/{paths.reference.name}")
        write_atomic(paths.manifest, ("\n".join(manifest) + "\n").encode("utf-8"))

    say("")
    say("=" * 78)
    say("  LOCKS")
    for name, fails in (("L1 inputs", l1), ("L2 coverage", l2), ("L3 reproduce", l3)):
        say(f"    {name:<15} {'PASS' if not fails else 'FAIL'}")
        for m in fails:
            say(f"         {m}")
    say(f"    {'L4 statistic':<15} "
        + ("n/a (no T1 split here)" if t1_recs is None else ("PASS" if not l4 else "FAIL")))
    for m in l4[:10]:
        say(f"         {m}")
    say(f"    {'L5 Phase C':<15} {'PASS' if not l5 else 'FAIL'}")
    for m in l5:
        say(f"         {m}")
    say("")
    if failed:
        say("  STATUS: FAIL - no reference was written; send this report to Claude.")
    else:
        say("  STATUS: PASS - the D11 reference is fixed; T3 writes grounded items to its target.")
        say(f"    reference : {paths.reference}")
        say(f"    manifest  : {paths.manifest}")
    say("=" * 78)
    save_report(paths.report)
    return 1 if failed else 0


# ===========================================================================
# --test: regression tests (no network, no waiting)
# ===========================================================================

def _rec(dataset: str, qid: str, question: str, golds: Sequence[str],
         passages: Sequence[str] = (), titles: Sequence[str] = ()) -> data.QARecord:
    return data.QARecord(dataset=dataset, qid=qid, question=question,
                         gold_answers=list(golds), evidence_titles=list(titles),
                         evidence_passages=list(passages))


class TestOverlap(unittest.TestCase):
    """overlap-1 in src/techqa.py."""

    def test_hand_example(self):
        # content words: particle, carries, strong, force, between, quarks (6)
        q = "Which particle carries the strong force between quarks?"
        e = ["Gluon: A gluon is an elementary particle that mediates the strong "
             "interaction between quarks."]
        self.assertAlmostEqual(techqa.evidence_overlap(q, e), 4 / 6)

    def test_string_or_list(self):
        q = "Which particle carries the strong force?"
        self.assertEqual(techqa.evidence_overlap(q, "particle strong"),
                         techqa.evidence_overlap(q, ["particle", "strong"]))

    def test_no_content_word_is_none(self):
        self.assertIsNone(techqa.evidence_overlap("What is it?", ["anything"]))
        self.assertEqual(techqa.content_words("What is it?"), frozenset())

    def test_title_counts_as_evidence(self):
        q = "What is the spin of a gluon?"           # content: spin, gluon
        self.assertEqual(techqa.evidence_overlap(q, ["The spin is 1."]), 0.5)
        self.assertEqual(techqa.evidence_overlap(q, ["Gluon: The spin is 1."]), 1.0)

    def test_normalisation(self):
        # punctuation, case and articles are handled by gold_match.normalise
        self.assertEqual(techqa.evidence_overlap("What is OHM'S LAW?", ["Ohm's law"]), 1.0)

    def test_identity_with_t1(self):
        cases = [("Which organelle makes ATP?", "The mitochondrion makes ATP."),
                 ("What does a ribosome synthesise from amino acids?",
                  "Ribosomes link amino acids into polypeptide chains."),
                 ("Which constant links energy and frequency?", "Planck's constant h.")]
        for q, p in cases:
            self.assertEqual(techqa.evidence_overlap(q, [p]), t1_overlap(q, p))


class TestStats(unittest.TestCase):

    def test_percentile_linear(self):
        v = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(percentile(v, 0.25), 1.75)
        self.assertAlmostEqual(percentile(v, 0.5), 2.5)
        self.assertAlmostEqual(percentile(v, 0.9), 3.7)
        self.assertEqual(percentile([5.0], 0.9), 5.0)
        with self.assertRaises(ValueError):
            percentile([], 0.5)

    def test_median_ci(self):
        v = [float(i) for i in range(1, 101)]
        self.assertEqual(median_ci95(v), (40.0, 61.0))     # ranks 40 and 61
        self.assertEqual(median_ci95([0.5] * 7), (0.5, 0.5))

    def test_bins_and_summary(self):
        self.assertEqual(bins([0.0, 0.19, 0.2, 0.5, 0.6, 0.8, 1.0]), [2, 1, 1, 1, 2])
        s = summarise([0.2, 0.4, 0.6])
        self.assertEqual((s["n"], s["median"]), (3, 0.4))
        self.assertAlmostEqual(s["mean"], 0.4)
        self.assertEqual(summarise([]), {"n": 0})

    def test_target(self):
        got = derive_target({"median": 0.6, "p90": 0.9}, {"median": 0.5, "p90": 1.0})
        self.assertEqual((got["domain_median_band"], got["band_widened"], got["item_cap"]),
                         ([0.5, 0.6], False, 1.0))
        got = derive_target({"median": 0.5, "p90": 0.8}, {"median": 0.54, "p90": 0.9})
        self.assertTrue(got["band_widened"])
        self.assertAlmostEqual(got["domain_median_band"][0], 0.47)
        self.assertAlmostEqual(got["domain_median_band"][1], 0.57)
        rows = [{"domain": "physics", "overlap": v, "overlap_no_title": v}
                for v in (0.4, 0.55, 0.95)]
        c = t1_against_target(rows, {"domain_median_band": [0.5, 0.6], "item_cap": 0.9})
        self.assertTrue(c["physics"]["in_band"])
        self.assertEqual(c["physics"]["above_cap"], 1)


class TestTriviaQA(unittest.TestCase):

    PAGES = [("Andrew Lloyd Webber",
              "Andrew Lloyd Webber (born 22 March 1948) is an English composer.\n\n"
              "His musicals include Cats and Sunset Boulevard. Sunset Boulevard premiered "
              "in the US on 9 December 1993 in Los Angeles.\n\nDiscography\n"
              "Sunsets are pretty. Parisian cafes too.")]

    def test_word_bounded_and_order(self):
        pats = answer_patterns(["Sunset Boulevard", "Sunset Blvd"])
        got = answer_sentences(pats, self.PAGES)
        self.assertEqual([s for _, s in got],
                         ["His musicals include Cats and Sunset Boulevard.",
                          "Sunset Boulevard premiered in the US on 9 December 1993 in Los Angeles."])
        self.assertEqual(answer_sentences(answer_patterns(["Paris"]), self.PAGES), [])

    def test_best_first_and_reasons(self):
        rec = _rec("triviaqa", "tc_33", "Which Lloyd Webber musical premiered in the US "
                   "on 10th December 1993?", ["Sunset Boulevard"])
        status, row = triviaqa_row(rec, self.PAGES)
        self.assertEqual(status, "found")
        self.assertEqual(row["answer_sentences"], 2)
        self.assertTrue(row["sentence"].startswith("Sunset Boulevard premiered"))
        self.assertGreater(row["overlap"], row["overlap_first"])   # the best beats the first
        self.assertEqual(triviaqa_row(_rec("triviaqa", "a", "Who followed Balfour as PM?",
                                           ["Henry Campbell-Bannerman"]),
                                      [("Arthur Balfour", "He resigned in 1905.")])[0], NOT_FOUND)
        self.assertEqual(triviaqa_row(_rec("triviaqa", "b", "Which element has symbol Fe?",
                                           ["Fe"]), self.PAGES)[0], "answer not testable (M2)")
        self.assertEqual(triviaqa_row(rec, [])[0], NO_EVIDENCE)

    def test_ties_go_to_the_earliest(self):
        pages = [("T", "Gold one is here.\nGold two is here.")]
        _, row = triviaqa_row(_rec("triviaqa", "q", "Which word is here?", ["gold"]), pages)
        self.assertEqual(row["sentence"], "Gold one is here.")

    def test_formula_sentences_skipped(self):
        pages = [("T", "Energy is {\\displaystyle E=mc^{2}} for mass.\nThe mass energy rule.")]
        got = answer_sentences(answer_patterns(["mass"]), pages)
        self.assertEqual([s for _, s in got], ["The mass energy rule."])


class TestHotpotQA(unittest.TestCase):

    def test_rows_and_titles(self):
        recs = [_rec("hotpotqa", "h1", "Which magazine was started first?", ["Arthur's Magazine"],
                     ["Arthur's Magazine: Arthur's Magazine was a periodical started in 1844.",
                      "Star Wars: Episode IV: A film."],
                     ["Arthur's Magazine", "Star Wars: Episode IV"]),
                _rec("hotpotqa", "h2", "Which is older?", ["x"])]
        rows, left = hotpotqa_rows(recs)
        self.assertEqual(left, Counter({"no supporting facts": 1}))
        self.assertEqual(rows[0]["facts"], 2)
        self.assertEqual(strip_titles(recs[0].evidence_passages, recs[0].evidence_titles),
                         ["Arthur's Magazine was a periodical started in 1844.", "A film."])
        # content: magazine, started, first -> evidence has magazine, started
        self.assertAlmostEqual(rows[0]["overlap"], 2 / 3)


class _Body:
    """A urllib-like response serving bytes, optionally cut short."""

    def __init__(self, payload: bytes, status: int = 200, cut: Optional[int] = None):
        self.payload = payload if cut is None else payload[:cut]
        self.status, self.pos = status, 0

    def read(self, n: int = -1) -> bytes:
        out = self.payload[self.pos:self.pos + (n if n > 0 else len(self.payload))]
        self.pos += len(out)
        return out

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


URL = "https://example.org/f.parquet"


class TestDownload(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "f.parquet"
        self.blob = bytes(range(256)) * 40                       # 10,240 bytes
        self.sha = hashlib.sha256(self.blob).hexdigest()
        self.log: List[str] = []

    def _get(self, outcomes):
        calls = []

        def opener(req, timeout=None):
            calls.append(req.headers.get("Range"))
            out = outcomes.pop(0)
            if isinstance(out, BaseException):
                raise out
            return out
        return opener, calls

    def _download(self, opener, sha=None, sleep=lambda s: None, chunk=1 << 20):
        download(URL, self.dest, size=len(self.blob), sha256=sha or self.sha, opener=opener,
                 sleep=sleep, log=self.log.append, chunk=chunk)

    def test_resume_after_a_cut(self):
        opener, calls = self._get([_Body(self.blob, cut=4000),
                                   _Body(self.blob[4000:], status=206)])
        self._download(opener, chunk=1000)
        self.assertEqual(self.dest.read_bytes(), self.blob)
        self.assertEqual(calls, [None, "bytes=4000-"])

    def test_server_ignores_range(self):
        self.dest.with_name(self.dest.name + ".part").write_bytes(self.blob[:3000])
        opener, _ = self._get([_Body(self.blob, status=200)])
        self._download(opener)
        self.assertEqual(self.dest.read_bytes(), self.blob)

    def test_network_error_then_success(self):
        opener, _ = self._get([URLError("getaddrinfo failed"), _Body(self.blob)])
        waits: List[float] = []
        self._download(opener, sleep=waits.append)
        self.assertEqual(waits, [DOWNLOAD_BACKOFF_S])

    def test_wrong_sha_is_kept_aside(self):
        opener, _ = self._get([_Body(self.blob)])
        with self.assertRaises(Stop):
            self._download(opener, sha="0" * 64)
        self.assertFalse(self.dest.exists())
        self.assertTrue(self.dest.with_name(self.dest.name + ".bad").exists())

    def test_404_stops_at_once(self):
        opener, calls = self._get([HTTPError(URL, 404, "Not Found", None, None)])
        with self.assertRaises(Stop):
            self._download(opener)
        self.assertEqual(len(calls), 1)


def _have_pyarrow() -> bool:
    import importlib.util
    return importlib.util.find_spec("pyarrow") is not None


def _write_parquet(path: Path, rows: List[dict], row_group_size: int = 3) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist(rows), str(path), row_group_size=row_group_size)


def _wiki_rows(pages_by_qid: Dict[str, List[Tuple[str, str]]]) -> List[dict]:
    """Rows shaped like rc.wikipedia: question_id + entity_pages (struct of lists)."""
    return [{"question_id": q,
             "entity_pages": {"doc_source": ["TagMe"] * len(pages),
                              "filename": [t + ".txt" for t, _ in pages],
                              "title": [t for t, _ in pages],
                              "wiki_context": [c for _, c in pages]}}
            for q, pages in pages_by_qid.items()]


def _tqa_rows(n: int, repeat: Sequence[int] = ()) -> List[dict]:
    """Rows shaped like rc.nocontext (empty entity pages); rows in `repeat`
    are followed by a second copy, as a question with web and Wikipedia
    evidence is in the real file."""
    rows = []
    for i in range(n):
        row = {"question": f"Which composer wrote the musical number {i} in London theatre?",
               "question_id": f"tc_{i}", "question_source": "http://example.org",
               "entity_pages": {"doc_source": [], "filename": [], "title": [], "wiki_context": []},
               "search_results": {"description": [], "filename": [], "rank": [], "title": [],
                                  "url": [], "search_context": []},
               "answer": {"aliases": [f"Webber{i}", f"A. Webber{i}"],
                          "normalized_aliases": [f"webber{i}", f"a webber{i}"],
                          "matched_wiki_entity_name": "", "normalized_matched_wiki_entity_name": "",
                          "normalized_value": f"webber{i}", "type": "WikipediaEntity",
                          "value": f"Webber{i}"}}
        rows.append(row)
        if i in repeat:
            rows.append(dict(row))
    return rows


def _hqa_rows(n: int) -> List[dict]:
    """Rows shaped like HotpotQA distractor."""
    return [{"id": f"h{i}", "question": f"Which band released album number {i} first?",
             "answer": f"Band{i}", "type": "comparison", "level": "easy",
             "supporting_facts": {"title": [f"Album {i}"], "sent_id": [0]},
             "context": {"title": [f"Album {i}", f"Other {i}"],
                         "sentences": [[f"Album {i} was released by Band{i}."],
                                       [f"Unrelated text {i}."]]}}
            for i in range(n)]


@unittest.skipUnless(_have_pyarrow(), "pyarrow is not installed (python -m pip install pyarrow)")
class TestRebuild(unittest.TestCase):
    """Phase C's caches rebuilt with src/data.py's own load_records."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.rows = _tqa_rows(30, repeat=(4,))
        self.phase = PhaseC("triviaqa", TQA_NOCONTEXT, ("mandarjoshi/trivia_qa", "rc.nocontext"),
                            n=12, take=6, expected=6)

    def test_stub_is_removed_afterwards(self):
        before = sys.modules.get("datasets", _ABSENT)
        rebuild_cache(self.phase, self.rows, seed=5)
        self.assertIs(sys.modules.get("datasets", _ABSENT), before)

    def test_load_records_is_used_and_samples_nest(self):
        big, calls = rebuild_cache(self.phase, self.rows, seed=5)
        self.assertEqual(calls, [("mandarjoshi/trivia_qa", "rc.nocontext", "validation")])
        self.assertEqual(len(big), 12)
        sample = sample_rows(len(self.rows), 12, 5)            # the reporting copy agrees
        self.assertEqual([self.rows[i]["question_id"] for i in sample], [r.qid for r in big])
        small, _ = rebuild_cache(replace(self.phase, n=4), self.rows, seed=5)
        pool = Counter(_record_key(r.to_json()) for r in big)
        for r in small:                                  # the seeded shuffle nests samples
            self.assertGreater(pool[_record_key(r.to_json())], 0)
        other, _ = rebuild_cache(self.phase, self.rows, seed=6)
        self.assertNotEqual([r.qid for r in other], [r.qid for r in big])

    def test_local_cache_check(self):
        small, _ = rebuild_cache(replace(self.phase, n=5), self.rows, seed=5)
        big, _ = rebuild_cache(self.phase, self.rows, seed=5)
        (self.dir / "triviaqa_validation_5_5.json").write_text(
            json.dumps([r.to_json() for r in small]), encoding="utf-8")
        (self.dir / "triviaqa_validation_20_5.json").write_text("[]", encoding="utf-8")
        (self.dir / "triviaqa_validation_5_9.json").write_text("[]", encoding="utf-8")
        checked, fails = check_local_caches(self.phase, big, self.dir, 5, len(self.rows))
        self.assertEqual(fails, [])
        self.assertEqual(checked, [
            {"file": "triviaqa_validation_20_5.json", "comparable": False},
            {"file": "triviaqa_validation_5_5.json", "comparable": True, "records": 5,
             "found": 5}])
        tampered = [r.to_json() for r in small]
        tampered[0]["question"] += " (edited)"
        (self.dir / "triviaqa_validation_5_5.json").write_text(json.dumps(tampered),
                                                                encoding="utf-8")
        _, fails = check_local_caches(self.phase, big, self.dir, 5, len(self.rows))
        self.assertEqual(len(fails), 1)
        self.assertIn(f"qid {tampered[0]['qid']!r} differs in question", fails[0])

    def test_phase_c_selection_and_checks(self):
        path = self.dir / "tqa.parquet"
        _write_parquet(path, self.rows)
        q = phase_c_questions(self.phase, path, self.dir, seed=5)
        self.assertEqual(q["fails"], [])
        self.assertEqual(q["info"]["records"], 12)
        self.assertEqual(q["info"]["phase_c_selected"], 6)
        self.assertEqual(q["info"]["with_evidence_titles"], 0)
        sample = sample_rows(len(self.rows), 12, 5)
        self.assertEqual(q["info"]["phase_c_rows"]["first"], sample[0])
        self.assertLessEqual(q["info"]["phase_c_rows"]["last"], sample[-1])
        self.assertEqual(q["info"]["phase_c_rows"]["of"], 31)
        q = phase_c_questions(replace(self.phase, expected=7), path, self.dir, seed=5)
        self.assertEqual(len(q["fails"]), 1)                 # documented count differs
        q = phase_c_questions(replace(self.phase, hub=("x/y", "z")), path, self.dir, seed=5)
        self.assertEqual(len(q["fails"]), 2)                 # SPECS and the Hub call differ

    def test_repeated_qids_counted(self):
        path = self.dir / "tqa.parquet"
        _write_parquet(path, self.rows)
        q = phase_c_questions(replace(self.phase, n=31, take=31, expected=31), path,
                              self.dir, seed=5)
        self.assertEqual(q["info"]["phase_c_repeated_qids"], 1)
        self.assertEqual(q["info"]["repeated_qids_dropped"], 1)
        self.assertEqual(len(q["kept"]), 30)


@unittest.skipUnless(_have_pyarrow(), "pyarrow is not installed (python -m pip install pyarrow)")
class TestParquet(unittest.TestCase):

    def test_iter_evidence_reads_only_wanted_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.parquet"
            rows = _wiki_rows({f"tc_{i}": [(f"T{i}", f"text {i}")] for i in range(8)})
            rows += _wiki_rows({"tc_3": [("dup", "d")]})
            _write_parquet(p, rows)
            stats: dict = {}
            got = list(iter_evidence(p, ["tc_3", "tc_7", "nope"], stats))
            self.assertEqual(stats["rows"], 9)
            self.assertEqual(got, [("tc_3", [("T3", "text 3")]), ("tc_7", [("T7", "text 7")]),
                                   ("tc_3", [("dup", "d")])])


@unittest.skipUnless(_have_pyarrow(), "pyarrow is not installed (python -m pip install pyarrow)")
class TestEndToEnd(unittest.TestCase):
    """A whole run on miniature pinned files: PASS, outputs written, a re-run
    identical, the download path, and changed inputs refused."""

    def setUp(self):
        global MIN_TQA_ELIGIBLE, MIN_HQA_MEASURED
        self._saved = (MIN_TQA_ELIGIBLE, MIN_HQA_MEASURED)
        MIN_TQA_ELIGIBLE, MIN_HQA_MEASURED = 5, 5
        _echo[0] = False
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.paths = Paths(raw_dir=root / "raw", d11_dir=root / "d11",
                           report=root / "out" / "report.txt")
        self.paths.raw_dir.mkdir()
        build = root / "build"
        build.mkdir()
        tqa = _tqa_rows(30, repeat=(2,))
        hqa = _hqa_rows(25)
        pages = {}
        for i in range(30):
            if i % 10 != 9:                                   # tc_9, tc_19, tc_29: no pages
                pages[f"tc_{i}"] = [(f"Page {i}",
                                     f"Intro line {i}.\nThe musical number {i} was written by "
                                     f"Webber{i} for a London theatre.\nWebber{i} was born.")]
        self.blobs: Dict[str, bytes] = {}
        made = {}
        for name, rows in (("tqa", tqa), ("hqa", hqa), ("wiki", _wiki_rows(pages))):
            p = build / f"{name}.parquet"
            _write_parquet(p, rows)
            made[name] = Pinned("x/" + name, "r" * 40, f"{name}.parquet", p.stat().st_size,
                                sha256_file(p), f"{name}.parquet")
            self.blobs[made[name].url] = p.read_bytes()
        self.phase_c = (
            PhaseC("triviaqa", made["tqa"], ("mandarjoshi/trivia_qa", "rc.nocontext"), 20, 10, 10),
            PhaseC("hotpotqa", made["hqa"], ("hotpotqa/hotpot_qa", "distractor"), 100, 50, 25))
        self.evidence = made["wiki"]
        self.urls: List[str] = []
        small, _ = rebuild_cache(replace(self.phase_c[0], n=6), tqa, seed=7)
        (self.paths.raw_dir / "triviaqa_validation_6_7.json").write_text(
            json.dumps([r.to_json() for r in small]), encoding="utf-8")
        self.t1 = [data.QARecord(dataset="techqa_physics", qid="phy_00001",
                                 question="Which particle mediates the strong interaction?",
                                 gold_answers=["gluon"], evidence_titles=["Gluon"],
                                 evidence_passages=["Gluon: A gluon mediates the strong interaction."])]

    def tearDown(self):
        global MIN_TQA_ELIGIBLE, MIN_HQA_MEASURED
        MIN_TQA_ELIGIBLE, MIN_HQA_MEASURED = self._saved
        _echo[0] = True

    def _opener(self, req, timeout=None):
        self.urls.append(req.full_url)
        return _Body(self.blobs[req.full_url])

    def _run(self, **kw) -> int:
        return run(self.paths, opener=self._opener, sleep=lambda s: None,
                   t1_loader=lambda: self.t1, phase_c=self.phase_c, evidence=self.evidence,
                   seed=7, **kw)

    def test_pass_rerun_and_refusal(self):
        self.assertEqual(self._run(), 0)
        self.assertEqual(len(self.urls), 3)                     # three downloads, once each
        ref = json.loads(self.paths.reference.read_text(encoding="utf-8"))
        t = ref["triviaqa"]
        self.assertEqual(ref["inputs"]["triviaqa"]["records"], 20)
        self.assertEqual(ref["inputs"]["hotpotqa"]["phase_c_selected"], 25)
        self.assertEqual(ref["phase_c_check"]["triviaqa"]["local_caches"][0]["found"], 6)
        self.assertEqual(t["found"] + t["left_out"].get(NO_EVIDENCE, 0),
                         ref["inputs"]["triviaqa"]["kept"] - ref["inputs"]["triviaqa"]
                         ["repeated_qids_dropped"])
        self.assertEqual(ref["hotpotqa"]["measured"], 25)
        self.assertEqual(ref["rule"], list(RULE))
        self.assertEqual(len(ref["t1_pilot"]["rows"]), 1)
        self.assertTrue(self.paths.manifest.exists())
        first = self.paths.reference.read_bytes()
        self.assertEqual(self._run(), 0)                        # L3 across runs, no download
        self.assertEqual(len(self.urls), 3)
        self.assertEqual(self.paths.reference.read_bytes(), first)
        self.phase_c = (replace(self.phase_c[0], n=21), self.phase_c[1])
        self.assertEqual(self._run(), 2)                        # different inputs: refused
        self.assertEqual(self.paths.reference.read_bytes(), first)

    def test_wrong_local_cache_fails_l5(self):
        p = self.paths.raw_dir / "triviaqa_validation_6_7.json"
        rows = json.loads(p.read_text(encoding="utf-8"))
        rows[0]["gold_answers"] = ["something else"]
        p.write_text(json.dumps(rows), encoding="utf-8")
        self.assertEqual(self._run(), 1)
        self.assertFalse(self.paths.reference.exists())
        self.assertIn("L5 Phase C      FAIL", self.paths.report.read_text(encoding="utf-8"))

    def test_corrupt_pinned_file_stops(self):
        self.assertEqual(self._run(), 0)
        path = self.paths.local(self.evidence)
        path.write_bytes(path.read_bytes()[:-1] + b"x")
        self.assertEqual(self._run(), 2)
        self.assertIn("Delete", self.paths.report.read_text(encoding="utf-8"))


class TestT1Regression(unittest.TestCase):
    """The T3a additions to src/techqa.py change nothing T1 relies on."""

    def test_t1_items_still_pass(self):
        path = techqa.split_path("t1_pilot")
        if not path.exists():
            self.skipTest(f"no T1 split at {path}")
        items = techqa.read_split("t1_pilot")
        self.assertEqual(len(items), 70)
        for it in items:
            self.assertEqual(techqa.check_item(it, run_code=False), [], it["qid"])

    def test_t1_statistic_identity_on_the_real_split(self):
        recs = load_t1_records()
        if recs is None:
            self.skipTest("no T1 split on this machine")
        rows, fails = t1_rows(recs)
        self.assertEqual(len(rows), 40)
        self.assertEqual(fails, [])


def run_tests() -> int:
    say("=" * 78)
    say("  TRIAGE - Phase T, step T3a (version 2) - regression tests (--test)")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for case in (TestOverlap, TestStats, TestTriviaQA, TestHotpotQA, TestDownload,
                 TestRebuild, TestParquet, TestEndToEnd, TestT1Regression):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    say("")
    say(f"  {result.testsRun} tests, {len(result.failures)} failures, "
        f"{len(result.errors)} errors, {len(result.skipped)} skipped")
    for test, why in result.skipped:
        say(f"    skipped: {test.id().split('.')[-1]} - {why}")
    return 0 if result.wasSuccessful() else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--test", action="store_true", help="run the regression tests only")
    args = ap.parse_args()
    if args.test:
        sys.exit(run_tests())
    try:
        sys.exit(run())
    except KeyboardInterrupt:
        print("\nInterrupted. A partial download is kept and resumes on the next run; "
              "nothing else was written.")
        sys.exit(130)


if __name__ == "__main__":
    main()