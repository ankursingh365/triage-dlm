#!/usr/bin/env python3
"""
Phase T, step T3b - grounded items: the drafting packet, and the build
======================================================================

    python scripts\\stepT3b_grounded.py --test      # regression tests only
    python scripts\\stepT3b_grounded.py --packet    # T3b-1: write the drafting packet
    python scripts\\stepT3b_grounded.py --build     # T3b-3: build and check the drafts

Runs on the laptop; no GPU, no network. Reads the T2 source pool and the
T3a reference; writes to data\\techqa\\drafts\\.

WHAT T3b IS
===========
The grounded half of T3's first batch: one question per Wikipedia article of
the T2 pool, drafted from one pinned sentence of that article (sometimes
two), whose answer is in that sentence. Three parts:

  T3b-1  --packet  For every pool article, in pool order, the sentences a
                   drafter may use, with stable ids. Deterministic.
  T3b-2  drafting  Claude drafts from the packet (P1), writing
                   data\\techqa\\drafts\\t3b_grounded_specs.jsonl: one line per
                   article used, either an item or a logged skip.
  T3b-3  --build   Turns the specs into TechQA items and checks every rule
                   below. Nothing the drafter wrote is trusted: the passage
                   text comes from the packet by id, and every choice the
                   drafter made is checked against the written procedure.

THE RULES (written 2026-10-03, before any drafting; D10, D11, P1-P5 applied)
============================================================================
G1  Quota and order. First batch: 35 grounded items per domain, biology 70.
    Articles are taken in pool order (rank ascending). Each is drafted (one
    item) or skipped with a logged reason; a domain stops at its quota, and
    the rest of its pool waits for later batches.
G2  Type by rank (D10, P3): an even rank gives a definition item (the answer
    is the term the sentence defines), an odd rank a fact item (a mechanism,
    property, who or when). A swap needs a reason code.
G3  What the drafter sees, per article: the first three readable sentences
    of the lead, and six candidate sentences drawn by a seeded shuffle
    ("techqa-T3b:<pool seed>:<domain>:<rank>") from the article's eligible
    sentences: not formula-flagged, 6 to 60 words, not ending in ":", the
    lead's first sentence excluded. A candidate that opens with a referring
    word (It, This, They ...) also shows the sentence before it.
G4  Which sentence. A definition item uses the first lead sentence that
    defines the subject; a fact item the first candidate, in the packet's
    order, that yields a valid item. Every sentence passed over before the
    one used is listed with a reason code:
        no-short-answer     no distinctive answer of at most five words
        ambiguous           more than one right answer
        not-self-contained  cannot be asked without context it lacks
        not-technical-fact  news, statistics of one study, naming trivia,
                            a cultural reference - not a stable fact an
                            expert could know without the text
        harmful-detail      would need weapon or explosive synthesis or use
        duplicate           the same fact as an earlier item
        too-short           under techqa's 40-character passage minimum, with
                            no sentence before it to join (added 2026-10-04,
                            during drafting; the build checks the length)
    An article is skipped (no-valid-item, harmful-detail, check-fail) only
    after every sentence open to it was passed over with a code.
G5  Passage (P4): the sentence used, or that sentence and the one before it
    when the referent is there. Never more than two adjacent sentences.
G6  Answer: a term (name, concept, entity) or a year or count, at most five
    words; no measured quantity with a unit (computed items cover those).
    Testable under gold_match M3, so an acronym needs its long form as an
    alias. Aliases come from the passage or are standard variants; gold
    matching already ignores case, punctuation, hyphens and articles.
G7  Question: closed-book, one right answer, not yes/no, no reference to a
    text, the answer nowhere in it (techqa.check_item). Its overlap-1 with
    "Title: passage" is aimed at the middle of the D11 band (P5).
G8  qids (D5): "<prefix>_1nnnn" for grounded items ("2nnnn" computed,
    "3nnnn" executed), numbered in pool order from 0001. The qid registry
    ties each qid to its question and answers, so a changed item can only
    take a new qid.

THE LOCKS
=========
  --packet
    P1 sources    the pool manifest (pool.sha256) holds for every file it lists
    P2 reference  the D11 reference matches its manifest (T3a)
    P3 packet     building the packet twice gives the same bytes
  --build
    L1 inputs     sources and reference intact; the specs were drafted from
                  this exact packet (sha256 in the specs' header)
    L2 order      per domain: a prefix of the pool order, every article
                  drafted or skipped with an allowed code, quota met exactly
    L3 procedure  types follow G2 (swaps coded), sentences follow G4 (the
                  passed-over list is exactly the sentences before the one
                  used), passages follow G5
    L4 items      every item passes techqa.check_item
    L5 D11        every domain's median overlap-1 inside the band, and no
                  item above the cap (data\\techqa\\checks\\d11\\d11_reference.json)
    L6 split      no near-duplicate questions (techqa.check_split)
    L7 qids       scheme G8, unique, and consistent with the registry
    L8 reproduce  building twice gives the same bytes

FILES
=====
    in   data\\techqa\\sources\\pool.json, pool.sha256, articles\\    (T2)
         data\\techqa\\checks\\d11\\d11_reference.json, .sha256        (T3a)
    out  data\\techqa\\drafts\\t3b_packet.jsonl (+ .sha256)          --packet
         outputs\\stepT3b_packet.txt
    in   data\\techqa\\drafts\\t3b_grounded_specs.jsonl               (T3b-2)
    out  data\\techqa\\drafts\\t3b_grounded.jsonl (+ .sha256)        --build
         data\\techqa\\qid_registry.jsonl
         outputs\\stepT3b_build.txt

Nothing here reads a model output, a detector score or a label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config                                             # noqa: E402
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
# Constants
# ===========================================================================

PACKET_FORMAT = "techqa-t3b-packet/1"
SPECS_FORMAT = "techqa-t3b-specs/1"
REGISTRY_FORMAT = "techqa-qid/1"
BATCH = "t3-batch1"
GROUNDED_METHOD = "chat-draft-from-passage"       # as at T1 (P1)
LICENSE = "CC BY-SA 4.0"

QUOTA = OrderedDict([("physics", 35), ("chemistry", 35), ("biology", 70),
                     ("engineering", 35), ("cs", 35), ("programming", 35), ("maths", 35)])
LEAD_SENTENCES = 3                  # G3
N_CANDIDATES = 6                    # G3
MIN_WORDS, MAX_WORDS = 6, 60        # G3
TYPES = ("definition", "fact")      # G2: even rank, odd rank
KIND_DIGIT = {"grounded": "1", "computed": "2", "executed": "3"}     # G8

PASS_CODES = ("no-short-answer", "ambiguous", "not-self-contained",
              "not-technical-fact", "harmful-detail", "duplicate",
              "too-short")                                            # G4
SKIP_CODES = ("no-valid-item", "harmful-detail", "check-fail")        # G4, P2
SWAP_CODES = ("no-definition-sentence", "definition-not-askable",
              "no-fact-sentence")                                     # G2

# G3: a candidate opening with one of these shows the sentence before it.
REFERRING_WORDS = frozenset({
    "it", "its", "this", "these", "those", "they", "their", "them", "he", "his",
    "she", "her", "such", "both", "however", "thus", "therefore", "hence", "here",
    "there", "then", "also", "which", "that", "each", "another", "other", "similarly",
    "instead", "likewise", "consequently", "furthermore", "moreover"})
REFERRING_PAIRS = ("the latter", "the former", "in this", "in these", "in such",
                   "this is", "for this", "as a result", "in addition")


@dataclass
class Paths:
    """Every file the step reads or writes; the tests use a temporary tree."""
    techqa_dir: Path = techqa.TECHQA_DIR
    out_dir: Path = config.OUT_DIR

    @property
    def sources(self) -> Path:
        return self.techqa_dir / "sources"

    @property
    def pool(self) -> Path:
        return self.sources / "pool.json"

    @property
    def pool_manifest(self) -> Path:
        return self.sources / "pool.sha256"

    @property
    def articles(self) -> Path:
        return self.sources / "articles"

    @property
    def d11(self) -> Path:
        return self.techqa_dir / "checks" / "d11" / "d11_reference.json"

    @property
    def d11_manifest(self) -> Path:
        return self.techqa_dir / "checks" / "d11" / "d11_reference.sha256"

    @property
    def drafts(self) -> Path:
        return self.techqa_dir / "drafts"

    @property
    def packet(self) -> Path:
        return self.drafts / "t3b_packet.jsonl"

    @property
    def specs(self) -> Path:
        return self.drafts / "t3b_grounded_specs.jsonl"

    @property
    def items(self) -> Path:
        return self.drafts / "t3b_grounded.jsonl"

    @property
    def registry(self) -> Path:
        return self.techqa_dir / "qid_registry.jsonl"

    @property
    def report_packet(self) -> Path:
        return self.out_dir / "stepT3b_packet.txt"

    @property
    def report_build(self) -> Path:
        return self.out_dir / "stepT3b_build.txt"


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
    return sha256_bytes(Path(path).read_bytes())


def write_atomic(path: Path, data_bytes: bytes) -> None:
    """Temporary file, then replace: an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data_bytes)
    os.replace(tmp, path)


def jsonl_bytes(rows: Sequence[dict]) -> bytes:
    """One canonical JSON object per line (sorted keys, LF, UTF-8)."""
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                   for r in rows).encode("utf-8")


def read_jsonl(path: Path) -> List[dict]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise Stop(f"{Path(path).name} line {n} is not valid JSON ({exc})") from None
    return rows


def short(text: str, width: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 3] + "..."


def median(values: Sequence[float]) -> float:
    """The median by linear interpolation, as T3a's percentile(v, 0.5)."""
    v = sorted(values)
    pos = (len(v) - 1) * 0.5
    lo = math.floor(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


# ===========================================================================
# Inputs: the pool and the D11 reference, both verified against manifests
# ===========================================================================

def verify_manifest(manifest: Path, repo_root: Path) -> List[str]:
    """Every '<sha256>  <relative path>' line whose path is a local file must
    match. Lines naming a Hub file (T3a's '<repo>@<rev>/<file>') are skipped."""
    if not manifest.exists():
        return [f"{manifest} is missing"]
    fails = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, rel = line.partition("  ")
        if "@" in rel:
            continue
        path = repo_root / rel
        if not path.is_file():
            fails.append(f"{rel}: missing")
        elif sha256_file(path) != digest:
            fails.append(f"{rel}: changed since the manifest was written")
    return fails


def load_pool(paths: Paths) -> dict:
    if not paths.pool.exists():
        raise Stop(f"no source pool at {paths.pool}; T2b (--collect) makes it")
    return json.loads(paths.pool.read_text(encoding="utf-8"))


def load_target(paths: Paths) -> dict:
    """The D11 target from T3a's reference."""
    if not paths.d11.exists():
        raise Stop(f"no D11 reference at {paths.d11}; T3a makes it")
    ref = json.loads(paths.d11.read_text(encoding="utf-8"))
    target = ref.get("target")
    if not target or ref.get("statistic") != techqa.OVERLAP_STAT:
        raise Stop(f"{paths.d11} has no target for statistic {techqa.OVERLAP_STAT}")
    return target


def collected(pool: dict, domain: str) -> List[dict]:
    """A domain's collected pool entries, in rank order."""
    entries = pool["domains"][domain]["entries"]
    return sorted((e for e in entries if e["status"] == "collected"), key=lambda e: e["rank"])


# ===========================================================================
# T3b-1: the packet
# ===========================================================================

def sentence_table(article: dict) -> "OrderedDict[str, dict]":
    """Every sentence of a stored article: id "s<section>.<index>" ->
    {text, section, index, formula}, in document order."""
    out: "OrderedDict[str, dict]" = OrderedDict()
    for si, sec in enumerate(article["clean"]["sections"]):
        formula = set(sec.get("formula", []))
        for i, text in enumerate(sec["sentences"]):
            out[f"s{si}.{i}"] = {"text": text, "section": si, "index": i,
                                 "path": sec["path"], "formula": i in formula}
    return out


def previous_id(sid: str, table: dict) -> Optional[str]:
    """The id of the sentence just before `sid` in the same section, if any."""
    s = table[sid]
    if s["index"] == 0:
        return None
    return f"s{s['section']}.{s['index'] - 1}"


def opens_with_reference(text: str) -> bool:
    words = re.findall(r"[A-Za-z]+", text[:60].lower())
    if not words:
        return False
    return words[0] in REFERRING_WORDS or " ".join(words[:2]) in REFERRING_PAIRS


def eligible(sid: str, table: dict, first_lead: Optional[str]) -> bool:
    """G3: a sentence a candidate may be drawn from."""
    s = table[sid]
    n = len(s["text"].split())
    return (sid != first_lead and not s["formula"] and MIN_WORDS <= n <= MAX_WORDS
            and not s["text"].rstrip().endswith(":"))


def packet_entry(domain: str, position: int, entry: dict, article: dict,
                 file_sha: str, seed: int) -> dict:
    """One article's packet line (G2, G3)."""
    table = sentence_table(article)
    sections = article["clean"]["sections"]
    lead_ids: List[str] = []
    if sections and sections[0]["path"] == []:
        lead_ids = [sid for sid, s in table.items()
                    if s["section"] == 0 and not s["formula"]][:LEAD_SENTENCES]
    first_lead = lead_ids[0] if lead_ids else None
    pool_ids = [sid for sid in table if eligible(sid, table, first_lead)]
    rng = random.Random(f"techqa-T3b:{seed}:{domain}:{entry['rank']}")
    rng.shuffle(pool_ids)
    candidates = []
    for sid in pool_ids[:N_CANDIDATES]:
        cand = {"id": sid, "text": table[sid]["text"], "prev": None}
        prev = previous_id(sid, table)
        if prev and opens_with_reference(table[sid]["text"]):
            cand["prev"] = {"id": prev, "text": table[prev]["text"]}
        candidates.append(cand)
    return OrderedDict([
        ("kind", "article"), ("domain", domain), ("position", position),
        ("rank", entry["rank"]), ("title", article["title"]), ("file", entry["file"]),
        ("file_sha256", file_sha), ("revision", article["revision"]), ("url", article["url"]),
        ("retrieved", article["retrieved"]),
        ("type", TYPES[entry["rank"] % 2]),
        ("lead", [{"id": sid, "text": table[sid]["text"]} for sid in lead_ids]),
        ("candidates", candidates),
        ("sentences", len(table)), ("eligible", len(pool_ids)),
    ])


def build_packet(pool: dict, articles_dir: Path, target: dict, pool_sha: str,
                 d11_sha: str) -> List[dict]:
    """The whole packet: a header line, then every collected article of every
    domain in rank order. A pure function of the pinned files."""
    lines: List[dict] = [OrderedDict([
        ("kind", "header"), ("format", PACKET_FORMAT), ("batch", BATCH),
        ("pool_sha256", pool_sha), ("pool_seed", pool["seed"]),
        ("d11_reference_sha256", d11_sha), ("d11_target", target),
        ("quota", QUOTA), ("rules", {"lead_sentences": LEAD_SENTENCES,
                                     "candidates": N_CANDIDATES,
                                     "words": [MIN_WORDS, MAX_WORDS],
                                     "types": list(TYPES)}),
    ])]
    for d in techqa.DOMAINS:
        for pos, e in enumerate(collected(pool, d)):
            path = articles_dir / e["file"]
            raw = path.read_bytes()
            if sha256_bytes(raw) != e["sha256"]:
                raise Stop(f"{e['file']} changed since T2b (sha256); the pool is not intact")
            lines.append(packet_entry(d, pos, e, json.loads(raw.decode("utf-8")),
                                      e["sha256"], pool["seed"]))
    return lines


def report_packet(lines: List[dict]) -> None:
    say("")
    say("  PACKET BY DOMAIN")
    say("    domain        articles  definition  fact  quota  sentences  eligible  "
        "with prev  <6 cand.")
    for d in techqa.DOMAINS:
        arts = [ln for ln in lines if ln.get("kind") == "article" and ln["domain"] == d]
        if not arts:
            continue
        defs = sum(a["type"] == "definition" for a in arts)
        sent = median([a["sentences"] for a in arts])
        elig = median([a["eligible"] for a in arts])
        prev = sum(c["prev"] is not None for a in arts for c in a["candidates"])
        few = sum(len(a["candidates"]) < N_CANDIDATES for a in arts)
        say(f"    {d:<12} {len(arts):9d} {defs:11d} {len(arts) - defs:5d} {QUOTA[d]:6d}"
            f" {sent:10.0f} {elig:9.0f} {prev:10d} {few:9d}")
    say("    (sentences and eligible are medians per article; 'with prev' counts "
        "candidates that show")
    say("     the sentence before them; '<6 cand.' counts articles with fewer than six)")
    first = next(ln for ln in lines if ln.get("kind") == "article")
    say("")
    say(f"  FIRST ARTICLE, AS THE DRAFTER SEES IT: {first['domain']} r{first['rank']:04d} "
        f"{first['title']} ({first['type']})")
    for s in first["lead"]:
        say(f"    lead {s['id']:<7} {short(s['text'], 100)}")
    for c in first["candidates"]:
        say(f"    cand {c['id']:<7} {short(c['text'], 100)}")


def run_packet(paths: Paths = Paths()) -> int:
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T3b-1: the drafting packet for grounded items")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    try:
        p1 = verify_manifest(paths.pool_manifest, paths.techqa_dir.parent.parent)
        p2 = verify_manifest(paths.d11_manifest, paths.techqa_dir.parent.parent)
        pool = load_pool(paths)
        target = load_target(paths)
        if p1 or p2:
            raise Stop("an input changed since it was written: "
                       + "; ".join((p1 + p2)[:5]))
        pool_sha, d11_sha = sha256_file(paths.pool), sha256_file(paths.d11)
        lines = build_packet(pool, paths.articles, target, pool_sha, d11_sha)
        again = build_packet(pool, paths.articles, target, pool_sha, d11_sha)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.report_packet)
        return 2
    data_bytes = jsonl_bytes(lines)
    p3 = [] if jsonl_bytes(again) == data_bytes else ["two builds differ"]
    lo, hi = target["domain_median_band"]
    say(f"  pool      : {paths.pool.name} (sha256 {pool_sha[:16]}..., seed {pool['seed']})")
    say(f"  D11 band  : each domain's median overlap-1 in [{lo:.3f}, {hi:.3f}]; "
        f"item cap {target['item_cap']:.3f}")
    report_packet(lines)
    if not p3:
        write_atomic(paths.packet, data_bytes)
        write_atomic(paths.packet.with_suffix(".sha256"),
                     f"{sha256_bytes(data_bytes)}  data/techqa/drafts/{paths.packet.name}\n"
                     .encode("utf-8"))
    say("")
    say("=" * 78)
    say("  LOCKS")
    say("    P1 sources    PASS")
    say("    P2 reference  PASS")
    say(f"    P3 packet     {'PASS' if not p3 else 'FAIL'}")
    say("")
    if p3:
        say("  STATUS: FAIL - send this report to Claude.")
    else:
        say(f"  STATUS: PASS - send {paths.packet.name} to Claude for drafting (T3b-2).")
        say(f"    packet : {paths.packet}  ({len(data_bytes) / 1e3:,.0f} kB, sha256 "
            f"{sha256_bytes(data_bytes)[:16]}...)")
    say("=" * 78)
    save_report(paths.report_packet)
    return 1 if p3 else 0


# ===========================================================================
# T3b-3: the build
# ===========================================================================

def qid_pattern(domain: str, kind: str = "grounded") -> "re.Pattern":
    return re.compile(rf"^{techqa.PREFIX[domain]}_{KIND_DIGIT[kind]}\d{{4}}$")


def _sha(obj) -> str:
    return sha256_bytes(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def check_procedure(spec: dict, art: dict) -> List[str]:
    """L3 for one specs line: type (G2), the sentence used and the ones
    passed over (G4), and the passage (G5)."""
    fails: List[str] = []
    where = f"{art['domain']} r{art['rank']:04d}"
    want = art["type"]
    used_type = spec.get("type")
    if used_type not in TYPES:
        return [f"{where}: type must be one of {TYPES}"]
    if used_type != want and spec.get("swap") not in SWAP_CODES:
        fails.append(f"{where}: rank {art['rank']} gives a {want} item; a {used_type} item "
                     f"needs a swap code from {SWAP_CODES}")
    open_ids = [s["id"] for s in (art["lead"] if used_type == "definition"
                                  else art["candidates"])]
    passed = spec.get("passed_over") or []
    if any(not isinstance(p, list) or len(p) != 2 or p[1] not in PASS_CODES for p in passed):
        fails.append(f"{where}: every passed_over entry is [sentence id, code], code from "
                     f"{PASS_CODES}")
        return fails
    passed_ids = [p[0] for p in passed]
    texts = {s["id"]: s["text"] for s in art["lead"]}
    texts.update({c["id"]: c["text"] for c in art["candidates"]})
    for sid, code in passed:
        # "too-short" is a fact about the text, so the build checks it: the
        # sentence alone is under the passage minimum and shows no sentence
        # before it that could be joined (G5).
        cand = next((c for c in art["candidates"] if c["id"] == sid), None)
        if code == "too-short" and (len(texts.get(sid, "")) >= techqa.MIN_PASSAGE_CHARS
                                    or (cand is not None and cand["prev"])):
            fails.append(f"{where}: {sid} is not too short to use "
                         f"({len(texts.get(sid, ''))} characters"
                         + (", and it shows the sentence before it)" if cand and cand["prev"]
                            else ")"))
    if spec.get("status") == "skip":
        if spec.get("reason") not in SKIP_CODES:
            fails.append(f"{where}: a skip needs a reason from {SKIP_CODES}")
        if passed_ids != open_ids:
            fails.append(f"{where}: an article is skipped only after every open sentence "
                         f"({', '.join(open_ids) or 'none'}) is passed over with a code")
        return fails
    ids = spec.get("passage_ids") or []
    if not 1 <= len(ids) <= 2:
        return fails + [f"{where}: a passage is one sentence or two adjacent ones"]
    main = ids[-1]
    if main not in open_ids:
        return fails + [f"{where}: {main} is not open to a {used_type} item "
                        f"(open: {', '.join(open_ids)})"]
    k = open_ids.index(main)
    if passed_ids != open_ids[:k]:
        fails.append(f"{where}: the sentences passed over must be exactly those before "
                     f"{main}: {open_ids[:k]}, not {passed_ids}")
    if len(ids) == 2:
        prev_ok = (used_type == "definition" and k > 0 and ids[0] == open_ids[k - 1]) or \
                  (used_type == "fact" and (art["candidates"][k]["prev"] or {}).get("id") == ids[0])
        if not prev_ok:
            fails.append(f"{where}: {ids[0]} is not the sentence just before {main}")
    return fails


def passage_text(spec: dict, art: dict) -> str:
    texts = {s["id"]: s["text"] for s in art["lead"]}
    for c in art["candidates"]:
        texts[c["id"]] = c["text"]
        if c["prev"]:
            texts[c["prev"]["id"]] = c["prev"]["text"]
    return " ".join(texts[i] for i in spec["passage_ids"])


def dedupe_aliases(golds: Sequence[str]) -> List[str]:
    """Drop blanks and case-insensitive repeats, keeping the first spelling."""
    seen, out = set(), []
    for g in golds:
        g = " ".join(str(g).split())
        if g and g.casefold() not in seen:
            seen.add(g.casefold())
            out.append(g)
    return out


def make_item(spec: dict, art: dict, packet_sha: str) -> dict:
    """A TechQA item (src/techqa.py schema) from one specs line and its
    packet entry. The passage comes from the packet, never from the specs."""
    return OrderedDict([
        ("qid", spec["qid"]), ("domain", art["domain"]), ("subdomain", spec.get("subdomain")),
        ("question", " ".join(str(spec.get("question", "")).split())),
        ("gold_answers", dedupe_aliases(spec.get("gold_answers") or [])),
        ("answer_type", "term"), ("numeric_value", None), ("unit", None), ("tolerance", None),
        ("source", OrderedDict([
            ("kind", "grounded"), ("title", art["title"]), ("url", art["url"]),
            ("license", LICENSE), ("passage", passage_text(spec, art)),
            ("revision", art["revision"]), ("accessed", art["retrieved"])])),
        ("generator", OrderedDict([
            ("method", GROUNDED_METHOD), ("template_id", None), ("seed", None),
            ("params", OrderedDict([
                ("batch", BATCH), ("packet_sha256", packet_sha), ("article", art["file"]),
                ("rank", art["rank"]), ("type", spec["type"]), ("swap", spec.get("swap")),
                ("passage_ids", list(spec["passage_ids"])),
                ("passed_over", [list(p) for p in spec.get("passed_over") or []])]))])),
        ("checks", OrderedDict()),
        ("verified_by_human", None),
    ])


def item_overlap(item: dict) -> Optional[float]:
    """overlap-1 against the evidence step 26 will see: 'Title: passage'."""
    src = item["source"]
    return techqa.evidence_overlap(item["question"], [f"{src['title']}: {src['passage']}"])


@dataclass
class Build:
    items: List[dict]
    fails: Dict[str, List[str]]
    warnings: List[str]
    stats: dict


def build_items(packet: List[dict], specs: List[dict], target: dict,
                registry: Dict[str, dict]) -> Build:
    """T3b-3 as a pure function: packet + specs + target + registry -> items,
    failures by LOCK, warnings and statistics. The CLI and the tests both
    call this; nothing here touches the disk."""
    fails: Dict[str, List[str]] = {k: [] for k in ("L1", "L2", "L3", "L4", "L5", "L6", "L7")}
    warnings: List[str] = []
    header = packet[0]
    packet_sha = sha256_bytes(jsonl_bytes(packet))
    spec_head = specs[0] if specs and specs[0].get("kind") == "header" else {}
    if spec_head.get("format") != SPECS_FORMAT:
        fails["L1"].append(f"the specs' first line must be a header of format {SPECS_FORMAT}")
    if spec_head.get("packet_sha256") != packet_sha:
        fails["L1"].append(f"the specs were drafted from packet "
                           f"{str(spec_head.get('packet_sha256'))[:16]}..., this packet is "
                           f"{packet_sha[:16]}...")
    arts = {(a["domain"], a["rank"]): a for a in packet if a.get("kind") == "article"}
    by_domain: Dict[str, List[dict]] = {d: [] for d in techqa.DOMAINS}
    for s in specs[1:]:
        if s.get("domain") not in by_domain:
            fails["L2"].append(f"specs line for unknown domain {s.get('domain')!r}")
            continue
        by_domain[s["domain"]].append(s)

    items: List[dict] = []
    stats: dict = {"domains": OrderedDict()}
    for d in techqa.DOMAINS:
        order = sorted((a for a in arts.values() if a["domain"] == d), key=lambda a: a["rank"])
        lines = by_domain[d]
        ranks = [s.get("rank") for s in lines]
        if ranks != [a["rank"] for a in order[:len(lines)]]:
            fails["L2"].append(f"{d}: the specs must follow pool order from the first "
                               f"article without gaps (got ranks {ranks[:8]}...)")
            continue
        d_items, skips, passed = [], Counter(), Counter()
        types = Counter()
        for s, art in zip(lines, order):
            if s.get("title") != art["title"]:
                fails["L2"].append(f"{d} r{art['rank']:04d}: title {s.get('title')!r} is "
                                   f"not the pool's {art['title']!r}")
            if s.get("status") not in ("item", "skip"):
                fails["L2"].append(f"{d} r{art['rank']:04d}: status must be item or skip")
                continue
            proc = check_procedure(s, art)
            fails["L3"] += proc
            for p in s.get("passed_over") or []:
                if isinstance(p, list) and len(p) == 2:
                    passed[p[1]] += 1
            if s["status"] == "skip":
                skips[s.get("reason")] += 1
                continue
            if proc:
                continue
            types[s["type"]] += 1
            if s.get("swap"):
                types["swap:" + s["swap"]] += 1
            item = make_item(s, art, packet_sha)
            d_items.append(item)
        if len(d_items) != QUOTA[d]:
            fails["L2"].append(f"{d}: {len(d_items)} items, quota {QUOTA[d]}"
                               + (" - the pool is used up; extend it in T2 order"
                                  if len(lines) == len(order) and len(d_items) < QUOTA[d] else ""))
        overlaps = [item_overlap(it) for it in d_items]
        stats["domains"][d] = {"articles_used": len(lines), "items": len(d_items),
                               "types": dict(types), "skips": dict(skips),
                               "passed_over": dict(passed),
                               "overlap_median": median([o for o in overlaps if o is not None])
                               if any(o is not None for o in overlaps) else None,
                               "overlap_max": max((o for o in overlaps if o is not None),
                                                  default=None)}
        items += d_items

    lo, hi = target["domain_median_band"]
    cap = target["item_cap"]
    for it in items:
        problems = [p for p in techqa.check_item(it, run_code=False)
                    if not p[0].startswith("warn.")]
        for code, msg in problems:
            fails["L4"].append(f"{it['qid']}: {code} - {msg}")
        ov = item_overlap(it)
        it["checks"] = OrderedDict([("t3b_rules", "pass" if not problems else "fail"),
                                    ("overlap_1", ov)])
        if ov is None:
            fails["L5"].append(f"{it['qid']}: the question has no content word")
        elif ov > cap:
            fails["L5"].append(f"{it['qid']}: overlap {ov:.3f} above the cap {cap:.3f}")
    for d, st in stats["domains"].items():
        m = st["overlap_median"]
        if st["items"] and (m is None or not lo <= m <= hi):
            fails["L5"].append(f"{d}: median overlap {m if m is None else round(m, 3)} "
                               f"outside the D11 band [{lo:.3f}, {hi:.3f}]")
    for qid_pair, code, msg in techqa.check_split(items):
        if code == "split.near_duplicate" or code == "split.duplicate_qid":
            fails["L6"].append(f"{qid_pair}: {msg}")
        elif code.startswith("warn."):
            warnings.append(f"{qid_pair}: {msg}")
    seen = set()
    for it in items:
        q = it["qid"]
        if not qid_pattern(it["domain"]).match(str(q)):
            fails["L7"].append(f"{q}: a grounded T3 qid is {techqa.PREFIX[it['domain']]}_1nnnn")
        if q in seen:
            fails["L7"].append(f"{q}: used twice")
        seen.add(q)
        reg = registry.get(q)
        if reg and (reg["question_sha256"] != _sha(it["question"])
                    or reg["gold_sha256"] != _sha(it["gold_answers"])):
            fails["L7"].append(f"{q}: the registry holds a different question or answers "
                               f"for this qid - a changed item takes a new qid (D5)")
    stats["header"] = {"pool_sha256": header.get("pool_sha256"), "packet_sha256": packet_sha}
    return Build(items, fails, warnings, stats)


def items_bytes(items: Sequence[dict]) -> bytes:
    """Items as src/techqa.py writes them: documented key order, LF, UTF-8."""
    return "".join(techqa.dumps(it) + "\n" for it in items).encode("utf-8")


def registry_rows(items: Sequence[dict], registry: Dict[str, dict], when: str) -> List[dict]:
    """The registry after this build: every earlier row, plus one per new qid."""
    rows = dict(registry)
    for it in items:
        if it["qid"] not in rows:
            rows[it["qid"]] = OrderedDict([
                ("format", REGISTRY_FORMAT), ("qid", it["qid"]), ("kind", "grounded"),
                ("batch", BATCH), ("question_sha256", _sha(it["question"])),
                ("gold_sha256", _sha(it["gold_answers"])), ("first_built", when)])
    return [rows[q] for q in sorted(rows)]


def load_registry(path: Path) -> Dict[str, dict]:
    return {r["qid"]: r for r in read_jsonl(path)} if path.exists() else {}


def report_build(b: Build, target: dict) -> None:
    lo, hi = target["domain_median_band"]
    say("")
    say(f"  BY DOMAIN (D11 band [{lo:.3f}, {hi:.3f}])")
    say("    domain        used  items  def  fact  swaps  skips  passed-over  "
        "median overlap  max")
    for d, st in b.stats["domains"].items():
        swaps = sum(v for k, v in st["types"].items() if k.startswith("swap:"))
        m = st["overlap_median"]
        mx = st["overlap_max"]
        say(f"    {d:<12} {st['articles_used']:5d} {st['items']:6d} "
            f"{st['types'].get('definition', 0):4d} {st['types'].get('fact', 0):5d} "
            f"{swaps:6d} {sum(st['skips'].values()):6d} {sum(st['passed_over'].values()):12d}"
            f"  {('-' if m is None else f'{m:.3f}'):>14}  {('-' if mx is None else f'{mx:.3f}'):>5}")
    codes = Counter()
    for st in b.stats["domains"].values():
        codes.update(st["passed_over"])
        codes.update({f"skip:{k}": v for k, v in st["skips"].items()})
    if codes:
        say("    reason codes: " + ", ".join(f"{k} {v}" for k, v in sorted(codes.items())))
    say("")
    say("  ITEMS (overlap-1 | qid | question -> canonical answer)")
    for it in b.items:
        ov = it["checks"].get("overlap_1")
        say(f"    {('-' if ov is None else f'{ov:.3f}')}  {it['qid']}  "
            f"{short(it['question'], 70)} -> {it['gold_answers'][0] if it['gold_answers'] else '?'}")


def run_build(paths: Paths = Paths()) -> int:
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T3b-3: build and check the grounded drafts")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    try:
        src_fails = (verify_manifest(paths.pool_manifest, paths.techqa_dir.parent.parent)
                     + verify_manifest(paths.d11_manifest, paths.techqa_dir.parent.parent))
        pool = load_pool(paths)
        target = load_target(paths)
        if src_fails:
            raise Stop("an input changed since it was written: " + "; ".join(src_fails[:5]))
        packet = build_packet(pool, paths.articles, target, sha256_file(paths.pool),
                              sha256_file(paths.d11))
        if paths.packet.exists() and paths.packet.read_bytes() != jsonl_bytes(packet):
            raise Stop(f"{paths.packet.name} differs from the packet the pool gives now; "
                       f"run --packet again and send it to Claude")
        if not paths.specs.exists():
            raise Stop(f"no specs at {paths.specs}; they come from T3b-2 (drafting)")
        specs = read_jsonl(paths.specs)
        registry = load_registry(paths.registry)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.report_build)
        return 2
    b = build_items(packet, specs, target, registry)
    again = build_items(packet, read_jsonl(paths.specs), target, registry)
    out_bytes = items_bytes(b.items)
    l8 = [] if items_bytes(again.items) == out_bytes else ["two builds differ"]
    say(f"  specs     : {paths.specs.name} ({len(specs) - 1} lines, sha256 "
        f"{sha256_file(paths.specs)[:16]}...)")
    say(f"  packet    : sha256 {b.stats['header']['packet_sha256'][:16]}...")
    report_build(b, target)
    failed = any(b.fails.values()) or bool(l8)
    if not failed:
        write_atomic(paths.items, out_bytes)
        write_atomic(paths.items.with_suffix(".sha256"),
                     f"{sha256_bytes(out_bytes)}  data/techqa/drafts/{paths.items.name}\n"
                     .encode("utf-8"))
        write_atomic(paths.registry, jsonl_bytes(registry_rows(
            b.items, registry, datetime.now().strftime("%Y-%m-%d"))))
    say("")
    if b.warnings:
        say(f"  WARNINGS ({len(b.warnings)}; not failures)")
        for w in b.warnings[:20]:
            say(f"    {w}")
        say("")
    say("=" * 78)
    say("  LOCKS")
    names = {"L1": "inputs", "L2": "order", "L3": "procedure", "L4": "items", "L5": "D11",
             "L6": "split", "L7": "qids"}
    for k, name in names.items():
        say(f"    {k} {name:<11} {'PASS' if not b.fails[k] else 'FAIL'}")
        for m in b.fails[k][:15]:
            say(f"         {m}")
        if len(b.fails[k]) > 15:
            say(f"         ... and {len(b.fails[k]) - 15} more")
    say(f"    L8 reproduce   {'PASS' if not l8 else 'FAIL'}")
    say("")
    if failed:
        say("  STATUS: FAIL - nothing was written; send this report to Claude.")
    else:
        say(f"  STATUS: PASS - {len(b.items)} grounded drafts are ready for T4.")
        say(f"    items    : {paths.items}")
        say(f"    registry : {paths.registry}")
    say("=" * 78)
    save_report(paths.report_build)
    return 1 if failed else 0


# ===========================================================================
# --test: regression tests (no network)
# ===========================================================================

def _article(domain: str, rank: int, title: str, sections: List[Tuple[list, List[str]]]) -> dict:
    """A miniature T2b article (techqa-article/1 fields the step reads)."""
    secs = []
    for path, sents in sections:
        secs.append({"path": path, "sentences": sents,
                     "formula": [i for i, s in enumerate(sents) if tw.FORMULA_MARK in s]})
    return {"format": "techqa-article/1", "domain": domain, "rank": rank, "title": title,
            "revision": 1000 + rank, "url": tw.canonical_url(title),
            "permalink": tw.permalink(title, 1000 + rank), "retrieved": "2026-10-01",
            "license": LICENSE, "clean": {"rules": tw.CLEAN_RULES, "sections": secs}}


def _make_tree(root: Path, per_domain: int = 4, quota: Optional[Dict[str, int]] = None
               ) -> Paths:
    """A temporary techqa tree: pool, articles and manifest (T2b), and a
    D11 reference with its manifest (T3a)."""
    paths = Paths(techqa_dir=root / "data" / "techqa", out_dir=root / "outputs")
    pool = {"format": "techqa-pool/1", "seed": 20261001, "domains": {}}
    manifest = []
    for d in techqa.DOMAINS:
        entries = []
        for r in range(per_domain + 1):
            if r == 1:                                    # one skipped entry per domain
                entries.append({"rank": r, "status": "skipped", "reason": "list-like title",
                                "title_listed": f"List of {d} things"})
                continue
            title = f"{d.title()} topic {r}"
            body = [f"Feature number {k} of topic {r} is called Tok{d}{r}x{k} in practice."
                    for k in range(7)]
            body[1] = f"It is also linked to Tok{d}{r}x1 by many careful authors."
            body[3] = "Energy is {\\displaystyle E=mc^{2}} for this case."
            art = _article(d, r, title, [
                ([], [f"{title} is a {d} concept known as Term{d}{r} among experts.",
                      f"It is used to explain several effects in {d} and beyond.",
                      "The idea dates from the nineteenth century in Europe."]),
                (["Properties"], body),
                (["History"], [f"The history of topic {r} spans many decades of {d} work.",
                               "Short one."]),
            ])
            rel = f"{d}/r{r:04d}_{d}_topic_{r}.json"
            raw = (json.dumps(art, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode()
            (paths.articles / d).mkdir(parents=True, exist_ok=True)
            (paths.articles / rel).write_bytes(raw)
            entries.append({"rank": r, "status": "collected", "title": title, "file": rel,
                            "sha256": sha256_bytes(raw), "revision": 1000 + r})
            manifest.append(f"{sha256_bytes(raw)}  data/techqa/sources/articles/{rel}")
        pool["domains"][d] = {"target": per_domain, "entries": entries}
    paths.sources.mkdir(parents=True, exist_ok=True)
    paths.pool.write_bytes((json.dumps(pool, indent=1, sort_keys=True) + "\n").encode())
    manifest.append(f"{sha256_file(paths.pool)}  data/techqa/sources/pool.json")
    paths.pool_manifest.write_text("\n".join(manifest) + "\n", encoding="utf-8")
    ref = {"format": "techqa-d11/1", "statistic": techqa.OVERLAP_STAT,
           "target": {"domain_median_band": [0.0, 1.0], "band_widened": False,
                      "item_cap": 1.0, "medians": {"triviaqa": 0.5, "hotpotqa": 0.778}}}
    paths.d11.parent.mkdir(parents=True, exist_ok=True)
    paths.d11.write_bytes((json.dumps(ref) + "\n").encode())
    paths.d11_manifest.write_text(
        f"{'0' * 64}  mandarjoshi/trivia_qa@0f7faf33a390/x.parquet\n"
        f"{sha256_file(paths.d11)}  data/techqa/checks/d11/d11_reference.json\n",
        encoding="utf-8")
    return paths


_WORDS = ("amber basalt cobalt dune ember fjord garnet harbor indigo jasper kelp lagoon "
          "marble nectar opal pebble quartz reef saffron tundra umber velvet willow xenon "
          "yarrow zephyr anvil bramble cinder delta estuary flint glacier heather iris "
          "juniper kestrel lichen mesa nimbus orchid prairie quill russet sierra thistle").split()


def _question(d: str, r: int, kind: str) -> str:
    """A distinct question for the miniature tree (seeded filler words keep
    any two questions far below the near-duplicate threshold)."""
    w = random.Random(f"{d}:{r}:{kind}").sample(_WORDS, 4)
    return f"Which {w[0]} {w[1]} label fits the {w[2]} {w[3]} {d} item {r}?"


def _specs_for(packet: List[dict], quota: Dict[str, int]) -> List[dict]:
    """Specs a careful drafter would write for the miniature tree: definition
    items from the first lead sentence; fact items from the first candidate
    that names a Tok... token, every earlier candidate passed over."""
    head = {"kind": "header", "format": SPECS_FORMAT,
            "packet_sha256": sha256_bytes(jsonl_bytes(packet)), "drafter": "test"}
    out = [head]
    for d in techqa.DOMAINS:
        arts = [a for a in packet if a.get("kind") == "article" and a["domain"] == d]
        n = 0
        for a in arts:
            if n == quota[d]:
                break
            n += 1
            num = f"{techqa.PREFIX[d]}_1{n:04d}"
            r = a["rank"]
            if a["type"] == "definition":
                out.append({"domain": d, "rank": r, "title": a["title"], "status": "item",
                            "type": "definition", "qid": num,
                            "passage_ids": [a["lead"][0]["id"]], "passed_over": [],
                            "question": _question(d, r, "definition"),
                            "gold_answers": [f"Term{d}{r}"], "subdomain": "test"})
                continue
            passed, chosen = [], None
            for c in a["candidates"]:
                if "Tok" in c["text"]:
                    chosen = c
                    break
                passed.append([c["id"], "no-short-answer"])
            word = re.search(r"Tok\w+", chosen["text"]).group(0)
            ids = ([chosen["prev"]["id"]] if chosen["prev"] else []) + [chosen["id"]]
            out.append({"domain": d, "rank": r, "title": a["title"], "status": "item",
                        "type": "fact", "qid": num, "passage_ids": ids, "passed_over": passed,
                        "question": _question(d, r, "fact"), "gold_answers": [word],
                        "subdomain": "test"})
    return out


class TestPacket(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = _make_tree(Path(tmp.name))
        _echo[0] = False
        self.addCleanup(lambda: _echo.__setitem__(0, True))

    def _packet(self):
        pool = load_pool(self.paths)
        return build_packet(pool, self.paths.articles, load_target(self.paths),
                            sha256_file(self.paths.pool), sha256_file(self.paths.d11))

    def test_types_lead_and_candidates(self):
        lines = self._packet()
        self.assertEqual(lines[0]["kind"], "header")
        arts = [a for a in lines if a.get("kind") == "article" and a["domain"] == "physics"]
        self.assertEqual([a["rank"] for a in arts], [0, 2, 3, 4])      # rank 1 was skipped
        self.assertEqual([a["type"] for a in arts], ["definition", "definition", "fact",
                                                     "definition"])
        self.assertEqual([a["position"] for a in arts], [0, 1, 2, 3])
        a = arts[0]
        self.assertEqual([s["id"] for s in a["lead"]], ["s0.0", "s0.1", "s0.2"])
        ids = [c["id"] for c in a["candidates"]]
        self.assertEqual(len(ids), N_CANDIDATES)
        self.assertNotIn("s0.0", ids)                       # the first lead sentence
        self.assertNotIn("s1.3", ids)                       # formula
        self.assertNotIn("s2.1", ids)                       # "Short one." (2 words)
        for c in a["candidates"]:
            if c["id"] in ("s0.1", "s1.1"):                 # "It ..." shows the one before
                self.assertEqual(c["prev"]["id"], {"s0.1": "s0.0", "s1.1": "s1.0"}[c["id"]])
            if c["id"] == "s1.0":
                self.assertIsNone(c["prev"])

    def test_seeded_and_reproducible(self):
        a, b = self._packet(), self._packet()
        self.assertEqual(jsonl_bytes(a), jsonl_bytes(b))
        p0 = [c["id"] for c in a[1]["candidates"]]
        p1 = [c["id"] for c in a[2]["candidates"]]
        self.assertNotEqual(p0, p1)                         # each rank its own shuffle

    def test_run_packet_and_tampering(self):
        self.assertEqual(run_packet(self.paths), 0)
        self.assertTrue(self.paths.packet.exists())
        first = self.paths.packet.read_bytes()
        self.assertEqual(run_packet(self.paths), 0)
        self.assertEqual(self.paths.packet.read_bytes(), first)
        art = next((self.paths.articles / "physics").iterdir())
        art.write_bytes(art.read_bytes() + b" ")
        self.assertEqual(run_packet(self.paths), 2)          # the manifest catches it

    def test_referring_openers(self):
        self.assertTrue(opens_with_reference("It was found in 1900."))
        self.assertTrue(opens_with_reference("The latter is rarer."))
        self.assertFalse(opens_with_reference("Iron is a metal."))
        self.assertFalse(opens_with_reference("Itself aside, the rule holds."))


class TestBuild(unittest.TestCase):

    QUOTA = {d: 3 for d in techqa.DOMAINS}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = _make_tree(Path(tmp.name))
        pool = load_pool(self.paths)
        self.target = load_target(self.paths)
        self.packet = build_packet(pool, self.paths.articles, self.target,
                                   sha256_file(self.paths.pool), sha256_file(self.paths.d11))
        self.saved = dict(QUOTA)
        QUOTA.update(self.QUOTA)
        self.addCleanup(lambda: QUOTA.update(self.saved))
        self.specs = _specs_for(self.packet, self.QUOTA)

    def _build(self, specs=None, registry=None, target=None) -> Build:
        return build_items(self.packet, specs or self.specs, target or self.target,
                           registry or {})

    def _first_fact(self, specs):
        return next(s for s in specs[1:] if s.get("type") == "fact")

    def test_clean_build(self):
        b = self._build()
        self.assertEqual({k: v for k, v in b.fails.items() if v}, {})
        self.assertEqual(len(b.items), 3 * len(techqa.DOMAINS))
        it = b.items[0]
        self.assertEqual(it["source"]["passage"], self.packet[1]["lead"][0]["text"])
        self.assertEqual(it["source"]["revision"], self.packet[1]["revision"])
        self.assertEqual(it["generator"]["method"], GROUNDED_METHOD)
        self.assertEqual(it["checks"]["t3b_rules"], "pass")
        self.assertEqual(techqa.check_item(it, run_code=False), [])

    def test_packet_mismatch(self):
        specs = [dict(self.specs[0], packet_sha256="0" * 64)] + self.specs[1:]
        self.assertTrue(self._build(specs).fails["L1"])

    def test_order_gap_and_quota(self):
        specs = self.specs[:1] + self.specs[2:]               # physics r0 missing
        self.assertTrue(self._build(specs).fails["L2"])
        specs = [s for s in self.specs if not (s.get("domain") == "maths"
                                               and s.get("qid", "").endswith("0003"))]
        b = self._build(specs)
        self.assertTrue(any("maths: 2 items, quota 3" in m for m in b.fails["L2"]))

    def test_candidate_order_enforced(self):
        specs = json.loads(json.dumps(self.specs))
        fact = self._first_fact(specs)
        fact["passed_over"] = fact["passed_over"][1:] if fact["passed_over"] else \
            [["s9.9", "ambiguous"]]
        self.assertTrue(self._build(specs).fails["L3"])

    def test_bad_codes_and_swaps(self):
        specs = json.loads(json.dumps(self.specs))
        fact = self._first_fact(specs)
        if fact["passed_over"]:
            fact["passed_over"][0][1] = "boring"
            self.assertTrue(self._build(specs).fails["L3"])
        specs = json.loads(json.dumps(self.specs))
        d0 = specs[1]
        d0["type"] = "fact"                                    # rank 0 is a definition
        self.assertTrue(any("needs a swap code" in m for m in self._build(specs).fails["L3"]))

    def test_too_short_code_is_checked(self):
        art = next(a for a in self.packet if a.get("kind") == "article" and a["type"] == "fact")
        c0, c1 = art["candidates"][0], art["candidates"][1]
        spec = {"status": "item", "type": "fact", "passage_ids": [c1["id"]],
                "passed_over": [[c0["id"], "too-short"]]}
        self.assertGreaterEqual(len(c0["text"]), techqa.MIN_PASSAGE_CHARS)
        self.assertTrue(any("not too short" in m for m in check_procedure(spec, art)))
        short_art = json.loads(json.dumps(art))
        short_art["candidates"][0]["text"], short_art["candidates"][0]["prev"] = "Tiny.", None
        self.assertEqual(check_procedure(spec, short_art), [])

    def test_skip_needs_every_sentence(self):
        specs = json.loads(json.dumps(self.specs))
        d0 = specs[1]
        specs[1] = {"kind": "item", "domain": d0["domain"], "rank": d0["rank"],
                    "title": d0["title"], "status": "skip", "reason": "no-valid-item",
                    "type": "definition", "passed_over": [["s0.0", "ambiguous"]]}
        self.assertTrue(any("only after every open sentence" in m
                            for m in self._build(specs).fails["L3"]))

    def test_passage_adjacency(self):
        specs = json.loads(json.dumps(self.specs))
        fact = self._first_fact(specs)
        fact["passage_ids"] = ["s0.0", fact["passage_ids"][-1]]
        self.assertTrue(self._build(specs).fails["L3"])

    def test_leakage_and_d11(self):
        specs = json.loads(json.dumps(self.specs))
        specs[1]["question"] = f"What is {specs[1]['gold_answers'][0]} called?"
        self.assertTrue(any("leak" in m for m in self._build(specs).fails["L4"]))
        narrow = {"domain_median_band": [0.95, 0.99], "item_cap": 1.0}
        self.assertTrue(self._build(target=narrow).fails["L5"])
        capped = {"domain_median_band": [0.0, 1.0], "item_cap": 0.1}
        self.assertTrue(self._build(target=capped).fails["L5"])

    def test_qids_and_registry(self):
        specs = json.loads(json.dumps(self.specs))
        specs[1]["qid"] = "phy_00001"                          # T1 range, not 1nnnn
        self.assertTrue(self._build(specs).fails["L7"])
        b = self._build()
        reg = {r["qid"]: r for r in registry_rows(b.items, {}, "2026-10-03")}
        self.assertEqual(self._build(registry=reg).fails["L7"], [])
        specs = json.loads(json.dumps(self.specs))
        specs[1]["question"] = specs[1]["question"].replace("label", "name")
        self.assertTrue(any("new qid" in m for m in self._build(specs, registry=reg).fails["L7"]))

    def test_near_duplicates(self):
        specs = json.loads(json.dumps(self.specs))
        defs = [s for s in specs[1:] if s.get("domain") == "physics" and s["type"] == "definition"]
        defs[1]["question"] = defs[0]["question"]
        self.assertTrue(self._build(specs).fails["L6"])

    def test_aliases_deduped(self):
        self.assertEqual(dedupe_aliases(["Ribosome", "ribosome", " ribosomes ", ""]),
                         ["Ribosome", "ribosomes"])


class TestRun(unittest.TestCase):
    """--packet then --build on a temporary tree, as on the laptop."""

    def test_end_to_end(self):
        _echo[0] = False
        self.addCleanup(lambda: _echo.__setitem__(0, True))
        saved = dict(QUOTA)
        QUOTA.update({d: 3 for d in techqa.DOMAINS})
        self.addCleanup(lambda: QUOTA.update(saved))
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_tree(Path(tmp))
            self.assertEqual(run_build(paths), 2)              # no specs yet
            self.assertEqual(run_packet(paths), 0)
            packet = read_jsonl(paths.packet)
            paths.specs.write_bytes(jsonl_bytes(_specs_for(packet, QUOTA)))
            self.assertEqual(run_build(paths), 0)
            first = paths.items.read_bytes()
            self.assertEqual(len(read_jsonl(paths.items)), 3 * len(techqa.DOMAINS))
            self.assertEqual(len(read_jsonl(paths.registry)), 3 * len(techqa.DOMAINS))
            self.assertEqual(run_build(paths), 0)              # registry now holds them
            self.assertEqual(paths.items.read_bytes(), first)
            text = paths.report_build.read_text(encoding="utf-8")
            self.assertIn("L8 reproduce   PASS", text)


def run_tests() -> int:
    say("=" * 78)
    say("  TRIAGE - Phase T, step T3b - regression tests (--test)")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for case in (TestPacket, TestBuild, TestRun):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    say("")
    say(f"  {result.testsRun} tests, {len(result.failures)} failures, "
        f"{len(result.errors)} errors, {len(result.skipped)} skipped")
    return 0 if result.wasSuccessful() else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--test", action="store_true", help="run the regression tests only")
    ap.add_argument("--packet", action="store_true",
                    help="T3b-1: write the drafting packet (data\\techqa\\drafts\\t3b_packet.jsonl)")
    ap.add_argument("--build", action="store_true",
                    help="T3b-3: build and check data\\techqa\\drafts\\t3b_grounded_specs.jsonl")
    args = ap.parse_args()
    if args.test:
        sys.exit(run_tests())
    if args.packet == args.build:
        ap.error("choose exactly one of --test, --packet, --build")
    sys.exit(run_packet() if args.packet else run_build())


if __name__ == "__main__":
    main()