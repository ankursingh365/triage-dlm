#!/usr/bin/env python3
"""
Phase T, step T3c - computed items and executed snippets: build and check
=========================================================================

    python scripts\\stepT3c_computed_executed.py --test     # regression tests only
    python scripts\\stepT3c_computed_executed.py --build    # build and check T3c

Runs on the laptop; no GPU, no network. Reads the T3b packet (for the pool
order and each article's URL and revision), the frame walk and the snippet
candidates written at T3c, and T3b's grounded items (for the cross-kind
near-duplicate check). Writes data\\techqa\\drafts\\t3c_items.jsonl.

WHAT T3c IS
===========
The second half of T3's first batch: 35 computed items each for physics,
chemistry, engineering, cs and maths, and 35 executed items for programming
(D4). With T3b's 280 grounded items, every domain then has 70.

  computed  A template turns random parameters into a question and computes
            its answer twice, exactly and in floating point
            (src\\techqa_templates.py, D9). From T3c on, a template's topic is
            not chosen by hand: the T2 pool is walked in its seeded order, and
            each article gives one template for a standard formula of its
            topic, or a logged skip (D14; data\\techqa\\drafts\\t3c_frame.jsonl).
  executed  A short Python snippet; the answer is what it prints, obtained by
            running it (src\\techqa_sandbox.py). Candidates of two kinds were
            written before any was run, filtered by fixed rules, and sampled
            by a seeded ranking (D15; data\\techqa\\drafts\\t3c_snippets.jsonl).

THE RULES (written 2026-10-05, after D14 and D15, before any template or snippet)
==================================================================================
C1  Frame. For each computed domain, every collected article of its pool, in
    pool order, gives one template or a skip coded no-formula, too-complex,
    not-distinctive, same-formula or harmful, with a one-line note.
C2  Template. The most standard formula of the topic that fits D9; formula,
    unit, rounding, ranges and plausibility bounds in the template; every
    constant in the question; the template records its frame article.
C3  D9 unchanged: one formula, at most three operations, positive answer
    below 100,000 with at least three digits once trailing zeros are dropped,
    no exponent, never on a rounding boundary, two routes agree, no leak;
    draws rejected on format only.
C4  35 items per domain, dealt round-robin over the domain's templates in
    pool order. Item j of a template uses the seed = first 4 bytes of
    sha256("techqa-T3c:20261001:<template_id>:<j>"); a draw that repeats an
    earlier question exactly retries with ":r1", ":r2", ... (logged).
C5  Executed candidates, all written before any run: S01-S35 short (1-6
    lines) and F01-F35 functions (3-13 lines, called once). Sandbox imports
    only; no I/O, randomness, time or platform-dependent output.
C6  A candidate passes when: the static check passes; it runs under both hash
    seeds with exit 0 and identical output; the output is one line of at most
    five words; it is not a stop answer; it is testable under M3; it does not
    leak into the question; and its question is no near-duplicate of an
    earlier passing candidate. Every failure is listed with its reason.
C7  Sample: within each stratum the passing candidates are ranked by
    sha256("techqa-T3c:20261001:programming:<stratum>:<id>"); the first 18
    short and 17 functions are taken. (Amended before any run: the first
    wording used random.Random; the ranking cannot depend on the Python
    version.)
C8  Provenance. Computed: source.url / revision / accessed name the frame
    article (the topic, not a passage); passage null. Executed: T1's question
    form, generator python-exec with the hash seeds, candidate and stratum.
C9  qids: <prefix>_2nnnn computed, in deal order from 0001; prog_3nnnn
    executed, short first, then functions, each in candidate order.

THE LOCKS
=========
  L1 inputs     the frame names this packet's sha256; T3b's items match their
                manifest; the frame and snippet files are well formed
  L2 frame      per domain, the frame lines are exactly the pool's articles in
                order; each is a registered template whose frame matches, or a
                skip with an allowed code; no template is used twice
  L3 computed   35 items per domain; deal order and seeds follow C4; every item
                regenerates bit for bit (two routes agreeing)
  L4 executed   every candidate classified by C6; the sample follows C7
  L5 items      every item passes techqa.check_item, templates re-instantiated
                and snippets re-run
  L6 split      no near-duplicate question among T3c's items, nor between a
                T3c item and a T3b grounded item
  L7 qids       scheme C9, unique, consistent with the registry
  L8 reproduce  building twice gives the same bytes

FILES
=====
    in   data\\techqa\\drafts\\t3b_packet.jsonl                     (T3b-1)
         data\\techqa\\drafts\\t3b_grounded.jsonl, .sha256           (T3b-3)
         data\\techqa\\drafts\\t3c_frame.jsonl                      (T3c, C1)
         data\\techqa\\drafts\\t3c_snippets.jsonl                   (T3c, C5)
         src\\techqa_templates.py (T3c templates), src\\techqa_sandbox.py
    out  data\\techqa\\drafts\\t3c_items.jsonl (+ .sha256)
         data\\techqa\\qid_registry.jsonl (computed and executed qids added)
         outputs\\stepT3c_build.txt

Nothing here reads a model output, a detector score or a label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config                                             # noqa: E402
    from src import gold_match as gm                                   # noqa: E402
    from src import techqa                                             # noqa: E402
    from src import techqa_sandbox as sb                               # noqa: E402
    from src import techqa_templates as tt                             # noqa: E402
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

FRAME_FORMAT = "techqa-t3c-frame/1"
SNIPPETS_FORMAT = "techqa-t3c-snippets/1"
REGISTRY_FORMAT = "techqa-qid/1"
BATCH = "t3-batch1"
LICENSE = "CC BY-SA 4.0"
POOL_SEED = 20261001
SEED_ROOT = f"techqa-T3c:{POOL_SEED}"

COMPUTED_DOMAINS = ("physics", "chemistry", "engineering", "cs", "maths")
PER_DOMAIN = 35                                                     # C4
SKIP_CODES = ("no-formula", "too-complex", "not-distinctive", "same-formula",
              "harmful")                                            # C1
STRATA = OrderedDict([("short", 18), ("function", 17)])            # C7 (D15)
STRATUM_PREFIX = {"short": "S", "function": "F"}
MAX_OUTPUT_WORDS = techqa.MAX_ANSWER_WORDS                          # C6: five
NEAR_DUP = 0.7                                                      # techqa.check_split
EXEC_QUESTION = "What does this Python code print?\n\n```python\n{code}\n```"   # as at T1
MAX_RETRIES = 50                                                    # C4


@dataclass
class Paths:
    """Every file the step reads or writes; the tests use a temporary tree."""
    techqa_dir: Path = techqa.TECHQA_DIR
    out_dir: Path = config.OUT_DIR

    @property
    def drafts(self) -> Path:
        return self.techqa_dir / "drafts"

    @property
    def packet(self) -> Path:
        return self.drafts / "t3b_packet.jsonl"

    @property
    def t3b_items(self) -> Path:
        return self.drafts / "t3b_grounded.jsonl"

    @property
    def t3b_manifest(self) -> Path:
        return self.drafts / "t3b_grounded.sha256"

    @property
    def frame(self) -> Path:
        return self.drafts / "t3c_frame.jsonl"

    @property
    def snippets(self) -> Path:
        return self.drafts / "t3c_snippets.jsonl"

    @property
    def items(self) -> Path:
        return self.drafts / "t3c_items.jsonl"

    @property
    def registry(self) -> Path:
        return self.techqa_dir / "qid_registry.jsonl"

    @property
    def report(self) -> Path:
        return self.out_dir / "stepT3c_build.txt"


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
    """One canonical JSON object per line (sorted keys, LF, UTF-8) - as T3b,
    so the packet's sha256 is computed the same way in both steps."""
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


def _sha(obj) -> str:
    return sha256_bytes(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8"))


# ===========================================================================
# Computed items: frame (C1-C2), deal and seeds (C4)
# ===========================================================================

def seed_key(template_id: str, j: int, retry: int = 0) -> str:
    """C4: the string a computed item's seed is derived from."""
    return f"{SEED_ROOT}:{template_id}:{j}" + (f":r{retry}" if retry else "")


def seed_of(key: str) -> int:
    """C4: the first four bytes of the key's sha256, as an unsigned integer."""
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "big")


def deal(templates: Sequence, n: int) -> List[Tuple[int, object, int]]:
    """C4: (k, template, j) for the k-th item of a domain - round-robin over
    the templates in pool order; j is the template's own item counter."""
    return [(k, templates[k % len(templates)], k // len(templates)) for k in range(n)]


def check_frame(packet: List[dict], frame: List[dict], domains: Sequence[str] = COMPUTED_DOMAINS
                ) -> Tuple[Dict[str, List[str]], Dict[str, List]]:
    """L1 (header) and L2 (the walk) for the frame file. Returns failures by
    LOCK and, per domain, its templates in pool order."""
    fails: Dict[str, List[str]] = {"L1": [], "L2": []}
    head = frame[0] if frame and frame[0].get("kind") == "header" else {}
    if head.get("format") != FRAME_FORMAT:
        fails["L1"].append(f"the frame's first line must be a header of format {FRAME_FORMAT}")
    packet_sha = sha256_bytes(jsonl_bytes(packet))
    if head.get("packet_sha256") != packet_sha:
        fails["L1"].append(f"the frame was written for packet "
                           f"{str(head.get('packet_sha256'))[:16]}..., this packet is "
                           f"{packet_sha[:16]}...")
    if (packet[0].get("pool_seed") if packet else None) != POOL_SEED:
        fails["L1"].append(f"the packet's pool seed is not {POOL_SEED}")
    body = frame[1:] if head else frame
    by_domain: Dict[str, List[dict]] = {d: [] for d in domains}
    for line in body:
        if line.get("domain") not in by_domain:
            fails["L2"].append(f"frame line for a domain T3c does not compute: "
                               f"{line.get('domain')!r}")
            continue
        by_domain[line["domain"]].append(line)
    templates: Dict[str, List] = {}
    used: Dict[str, str] = {}
    for d in domains:
        arts = sorted((a for a in packet if a.get("kind") == "article" and a["domain"] == d),
                      key=lambda a: a["rank"])
        lines = by_domain[d]
        want = [(a["rank"], a["title"]) for a in arts]
        got = [(l.get("rank"), l.get("title")) for l in lines]
        if got != want:
            first = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w),
                         min(len(got), len(want)))
            fails["L2"].append(f"{d}: the frame must list every pool article in pool order "
                               f"({len(want)} articles, {len(got)} lines; first difference "
                               f"at position {first})")
            templates[d] = []
            continue
        templates[d] = []
        for line in lines:
            where = f"{d} r{line['rank']:04d}"
            if not str(line.get("note") or "").strip():
                fails["L2"].append(f"{where}: every frame line carries a note (C1)")
            if line.get("status") == "template":
                tid = line.get("template_id")
                t = tt.REGISTRY.get(tid)
                if t is None:
                    fails["L2"].append(f"{where}: unknown template {tid!r}")
                    continue
                if t.frame != (d, line["rank"], line["title"]):
                    fails["L2"].append(f"{where}: template {tid} records the frame {t.frame}, "
                                       f"not this article")
                    continue
                if tid in used:
                    fails["L2"].append(f"{where}: template {tid} is already used at {used[tid]}")
                    continue
                used[tid] = where
                templates[d].append(t)
            elif line.get("status") == "skip":
                if line.get("reason") not in SKIP_CODES:
                    fails["L2"].append(f"{where}: a skip needs a reason from {SKIP_CODES}")
            else:
                fails["L2"].append(f"{where}: status must be template or skip")
        if not templates[d]:
            fails["L2"].append(f"{d}: no template in the frame")
    return fails, templates


def computed_item(k: int, t, j: int, art: dict, seen: set) -> Tuple[OrderedDict, List[str]]:
    """C4 and C8: the k-th computed item of a domain. `seen` holds every
    question already built; an exact repeat retries with the next suffix."""
    log: List[str] = []
    for retry in range(MAX_RETRIES + 1):
        key = seed_key(t.template_id, j, retry)
        seed = seed_of(key)
        fields = tt.instantiate(t.template_id, seed)
        if fields["question"] not in seen:
            break
        log.append(f"{t.template_id} item {j}: {key} repeats an earlier question; retry")
    else:
        raise Stop(f"{t.template_id}: {MAX_RETRIES} retries all repeat an earlier question")
    seen.add(fields["question"])
    item = OrderedDict([
        ("qid", f"{techqa.PREFIX[t.domain]}_2{k + 1:04d}"), ("domain", t.domain),
        ("subdomain", t.subdomain), ("question", fields["question"]),
        ("gold_answers", fields["gold_answers"]), ("answer_type", "number"),
        ("numeric_value", fields["numeric_value"]), ("unit", fields["unit"]),
        ("tolerance", fields["tolerance"]),
        ("source", OrderedDict([
            ("kind", "computed"), ("title", f"TechQA template {t.template_id}"),
            ("url", art["url"]), ("license", LICENSE), ("passage", None),
            ("revision", art["revision"]), ("accessed", art["retrieved"])])),
        ("generator", OrderedDict([
            ("method", "template"), ("template_id", t.template_id), ("seed", seed),
            ("params", fields["params"])])),
        ("checks", OrderedDict([("formula", t.formula), ("accepted_draw", fields["draws"]),
                                ("seed_key", key)])),
        ("verified_by_human", None),
    ])
    return item, log


def build_computed(packet: List[dict], templates: Dict[str, List], per_domain: int = PER_DOMAIN
                   ) -> Tuple[List[OrderedDict], List[str], List[str]]:
    """All computed items (L3): per domain, `per_domain` items in deal order."""
    arts = {(a["domain"], a["rank"]): a for a in packet if a.get("kind") == "article"}
    items: List[OrderedDict] = []
    log: List[str] = []
    fails: List[str] = []
    seen: set = set()
    for d, ts in templates.items():
        if not ts:
            continue
        for k, t, j in deal(ts, per_domain):
            try:
                item, retries = computed_item(k, t, j, arts[(d, t.frame[1])], seen)
            except (Stop, RuntimeError) as exc:
                fails.append(f"{d} item {k + 1}: {exc}")
                continue
            log += retries
            items.append(item)
        n = sum(1 for it in items if it["domain"] == d)
        if n != per_domain:
            fails.append(f"{d}: {n} computed items, {per_domain} required")
    return items, log, fails


# ===========================================================================
# Executed items: filter (C6) and sample (C7)
# ===========================================================================

def check_snippets_file(rows: List[dict]) -> Tuple[List[str], List[dict]]:
    """L1 for the candidates file: header, ids, strata, code."""
    fails: List[str] = []
    head = rows[0] if rows and rows[0].get("kind") == "header" else {}
    if head.get("format") != SNIPPETS_FORMAT:
        fails.append(f"the snippets file's first line must be a header of format "
                     f"{SNIPPETS_FORMAT}")
    body = rows[1:] if head else rows
    seen = set()
    for c in body:
        cid, stratum = c.get("id"), c.get("stratum")
        if stratum not in STRATA:
            fails.append(f"{cid}: stratum must be one of {tuple(STRATA)}")
        elif not re.fullmatch(STRATUM_PREFIX[stratum] + r"\d{2}", str(cid)):
            fails.append(f"{cid}: a {stratum} candidate's id is "
                         f"{STRATUM_PREFIX[stratum]}nn")
        if cid in seen:
            fails.append(f"{cid}: id used twice")
        seen.add(cid)
        if not str(c.get("code") or "").strip():
            fails.append(f"{cid}: no code")
        if not str(c.get("subdomain") or "").strip():
            fails.append(f"{cid}: no subdomain")
    return fails, body


def classify(candidates: List[dict]) -> List[OrderedDict]:
    """C6 for every candidate, in file order. Each result carries the output
    (when the run succeeded), pass or fail, and the reason for a failure."""
    out: List[OrderedDict] = []
    passed_questions: List[Tuple[str, str]] = []
    for c in candidates:
        question = EXEC_QUESTION.format(code=c["code"])
        r = OrderedDict([("id", c["id"]), ("stratum", c["stratum"]),
                         ("subdomain", c["subdomain"]), ("code", c["code"]),
                         ("question", question), ("output", None), ("status", "fail"),
                         ("reason", "")])
        out.append(r)
        static = sb.static_check(c["code"])
        if static:
            r["reason"] = "static check: " + "; ".join(static)
            continue
        res = sb.execute(c["code"])
        if not res.ok:
            r["reason"] = "run: " + res.detail
            continue
        text = res.output
        r["output"] = text
        if not text.strip():
            r["reason"] = "prints nothing"
        elif "\n" in text:
            r["reason"] = "prints more than one line"
        elif len(text.split()) > MAX_OUTPUT_WORDS:
            r["reason"] = f"output has {len(text.split())} words (at most {MAX_OUTPUT_WORDS})"
        elif gm.normalise(text) in gm.STOP_GOLDS:
            r["reason"] = f"output {text!r} is a stop answer"
        elif not gm.targets([text], "M3"):
            r["reason"] = "output not testable under M3 (under 4 characters, not a 3-digit number)"
        else:
            leaks = techqa._check_leakage({"question": question, "gold_answers": [text]})
            dup = next((pid for pid, pq in passed_questions
                        if techqa.question_similarity(question, pq) >= NEAR_DUP), None)
            if leaks:
                r["reason"] = "output occurs in the question (leakage)"
            elif dup:
                r["reason"] = f"near-duplicate of {dup}"
            else:
                r["status"], r["reason"] = "pass", ""
                passed_questions.append((c["id"], question))
    return out


def sample_rank(stratum: str, cid: str) -> str:
    """C7: the sha256 a candidate is ranked by within its stratum."""
    return sha256_bytes(f"{SEED_ROOT}:programming:{stratum}:{cid}".encode("utf-8"))


def sample(classified: List[OrderedDict], strata: Dict[str, int] = STRATA
           ) -> Tuple[Dict[str, List[str]], List[str]]:
    """C7: per stratum, the first n passing candidates by sha256 rank,
    returned in candidate order."""
    chosen: Dict[str, List[str]] = OrderedDict()
    fails: List[str] = []
    for stratum, n in strata.items():
        pool = [r["id"] for r in classified if r["stratum"] == stratum and r["status"] == "pass"]
        if len(pool) < n:
            fails.append(f"{stratum}: {len(pool)} candidates pass, {n} are needed - write more "
                         f"candidates (appended, never replacing a failed one)")
        ranked = sorted(pool, key=lambda cid: sample_rank(stratum, cid))[:n]
        chosen[stratum] = sorted(ranked)
    return chosen, fails


def executed_items(classified: List[OrderedDict], chosen: Dict[str, List[str]]
                   ) -> List[OrderedDict]:
    """C8 and C9: the sampled candidates as items, short first."""
    by_id = {r["id"]: r for r in classified}
    items: List[OrderedDict] = []
    n = 0
    for stratum in STRATA:
        for cid in chosen.get(stratum, []):
            r = by_id[cid]
            n += 1
            items.append(OrderedDict([
                ("qid", f"{techqa.PREFIX['programming']}_3{n:04d}"), ("domain", "programming"),
                ("subdomain", r["subdomain"]), ("question", r["question"]),
                ("gold_answers", [r["output"]]), ("answer_type", "code_output"),
                ("numeric_value", None), ("unit", None), ("tolerance", None),
                ("source", OrderedDict([
                    ("kind", "executed"), ("title", f"TechQA snippet {cid}"), ("url", None),
                    ("license", LICENSE), ("passage", None), ("revision", None),
                    ("accessed", None)])),
                ("generator", OrderedDict([
                    ("method", "python-exec"), ("template_id", None), ("seed", None),
                    ("params", OrderedDict([("hash_seeds", list(sb.HASH_SEEDS)),
                                            ("candidate", cid), ("stratum", stratum)]))])),
                ("checks", OrderedDict()),
                ("verified_by_human", None),
            ]))
    return items


# ===========================================================================
# The build
# ===========================================================================

@dataclass
class Build:
    items: List[OrderedDict]
    classified: List[OrderedDict]
    chosen: Dict[str, List[str]]
    fails: Dict[str, List[str]]
    warnings: List[str]
    log: List[str]
    stats: dict = field(default_factory=dict)


def qid_ok(item: dict) -> bool:
    digit = {"computed": "2", "executed": "3"}.get(item["source"]["kind"])
    return bool(digit) and re.fullmatch(
        rf"{techqa.PREFIX[item['domain']]}_{digit}\d{{4}}", str(item["qid"])) is not None


def build_all(packet: List[dict], frame: List[dict], snippet_rows: List[dict],
              t3b_items: List[dict], registry: Dict[str, dict],
              per_domain: int = PER_DOMAIN, strata: Dict[str, int] = STRATA,
              domains: Sequence[str] = COMPUTED_DOMAINS) -> Build:
    """T3c as a pure function of its inputs (apart from running the snippets).
    The CLI and the tests both call it."""
    fails: Dict[str, List[str]] = {k: [] for k in ("L1", "L2", "L3", "L4", "L5", "L6", "L7")}
    warnings: List[str] = []
    frame_fails, templates = check_frame(packet, frame, domains)
    fails["L1"] += frame_fails["L1"]
    fails["L2"] += frame_fails["L2"]
    file_fails, candidates = check_snippets_file(snippet_rows)
    fails["L1"] += file_fails

    computed, log, comp_fails = build_computed(packet, templates, per_domain)
    fails["L3"] += comp_fails
    for it in computed:                      # C4: the seed is the one the rule names
        if it["generator"]["seed"] != seed_of(it["checks"]["seed_key"]):
            fails["L3"].append(f"{it['qid']}: seed does not match its key")

    classified = classify(candidates) if not file_fails else []
    chosen, sample_fails = sample(classified, strata)
    fails["L4"] += sample_fails
    executed = executed_items(classified, chosen)

    items = computed + executed
    for it in items:                                                        # L5
        problems = [p for p in techqa.check_item(it, run_code=True)
                    if not p[0].startswith("warn.")]
        for code, msg in problems:
            fails["L5"].append(f"{it['qid']}: {code} - {msg}")
        it["checks"]["t3c_rules"] = "pass" if not problems else "fail"

    t3c_qids = {it["qid"] for it in items}                                  # L6
    for pair, code, msg in techqa.check_split(list(items) + list(t3b_items)):
        if not any(q in t3c_qids for q in pair.split("~")):
            continue
        if code in ("split.near_duplicate", "split.duplicate_qid"):
            fails["L6"].append(f"{pair}: {msg}")
        elif code.startswith("warn."):
            warnings.append(f"{pair}: {msg}")

    seen = set()                                                            # L7
    for it in items:
        q = it["qid"]
        if not qid_ok(it):
            fails["L7"].append(f"{q}: outside scheme C9")
        if q in seen:
            fails["L7"].append(f"{q}: used twice")
        seen.add(q)
        reg = registry.get(q)
        if reg and (reg["question_sha256"] != _sha(it["question"])
                    or reg["gold_sha256"] != _sha(it["gold_answers"])):
            fails["L7"].append(f"{q}: the registry holds a different question or answers "
                               f"for this qid - a changed item takes a new qid (D5)")

    stats = {"strata": dict(strata),
             "templates": {d: len(ts) for d, ts in templates.items()},
             "skips": {d: dict(Counter(l.get("reason") for l in frame[1:]
                                       if l.get("domain") == d and l.get("status") == "skip"))
                       for d in domains},
             "items_per_template": {d: dict(Counter(Counter(
                 it["generator"]["template_id"] for it in computed if it["domain"] == d
             ).values())) for d in domains}}
    return Build(items, classified, chosen, fails, warnings, log, stats)


def items_bytes(items: Sequence[dict]) -> bytes:
    """Items as src/techqa.py writes them: documented key order, LF, UTF-8."""
    return "".join(techqa.dumps(it) + "\n" for it in items).encode("utf-8")


def registry_rows(items: Sequence[dict], registry: Dict[str, dict], when: str) -> List[dict]:
    """The registry after this build: every earlier row, plus one per new qid."""
    rows = dict(registry)
    for it in items:
        if it["qid"] not in rows:
            rows[it["qid"]] = OrderedDict([
                ("format", REGISTRY_FORMAT), ("qid", it["qid"]),
                ("kind", it["source"]["kind"]), ("batch", BATCH),
                ("question_sha256", _sha(it["question"])),
                ("gold_sha256", _sha(it["gold_answers"])), ("first_built", when)])
    return [rows[q] for q in sorted(rows)]


def load_registry(path: Path) -> Dict[str, dict]:
    return {r["qid"]: r for r in read_jsonl(path)} if path.exists() else {}


def verify_t3b(paths: Paths) -> List[dict]:
    """T3b's grounded items, checked against the manifest T3b-3 wrote."""
    if not paths.t3b_items.exists() or not paths.t3b_manifest.exists():
        raise Stop(f"T3b's items or manifest are missing ({paths.t3b_items.name}); "
                   f"run stepT3b_grounded.py --build first")
    digest = paths.t3b_manifest.read_text(encoding="utf-8").split()[0]
    if sha256_file(paths.t3b_items) != digest:
        raise Stop(f"{paths.t3b_items.name} changed since T3b-3 wrote its manifest")
    return read_jsonl(paths.t3b_items)


def report(b: Build) -> None:
    say("")
    say("  COMPUTED - FRAME WALK AND ITEMS (D14, C1-C4)")
    say("    domain        articles  templates  skips (by code)                                 "
        "items  items per template")
    for d in b.stats["templates"]:
        skips = b.stats["skips"].get(d, {})
        n_items = sum(1 for it in b.items if it["domain"] == d)
        spread = ", ".join(f"{k}x{v}" for k, v in sorted(b.stats["items_per_template"][d].items()))
        skip_text = ", ".join(f"{k} {v}" for k, v in sorted(skips.items()))
        say(f"    {d:<12} {b.stats['templates'][d] + sum(skips.values()):9d} "
            f"{b.stats['templates'][d]:10d}  {skip_text:<46} {n_items:5d}  {spread}")
    if b.log:
        say("    retries (C4): " + "; ".join(b.log))
    else:
        say("    retries (C4): none")
    say("")
    say("  EXECUTED - CANDIDATES (D15, C5-C7)")
    for r in b.classified:
        mark = "*" if r["id"] in b.chosen.get(r["stratum"], []) else " "
        if r["status"] == "pass":
            say(f"    {mark} {r['id']}  pass  {short(r['output'], 40):<40}  {r['subdomain']}")
        else:
            say(f"      {r['id']}  FAIL  {r['reason']}"
                + (f" (output {short(r['output'], 30)!r})" if r["output"] is not None else ""))
    by = Counter((r["stratum"], r["status"]) for r in b.classified)
    say("    " + "; ".join(f"{s}: {by[(s, 'pass')]} pass, {by[(s, 'fail')]} fail, "
                          f"{len(b.chosen.get(s, []))} sampled" for s in b.stats["strata"])
        + "   (* = sampled)")
    say("")
    say("  ITEMS (qid | canonical answer | question)")
    for it in b.items:
        say(f"    {it['qid']}  {short(it['gold_answers'][0], 18):>18}  "
            f"{short(techqa.question_prose(it) if it['source']['kind'] == 'executed' else it['question'], 84)}"
            + (f"  [{it['generator']['params']['candidate']}]"
               if it["source"]["kind"] == "executed" else ""))


def run_build(paths: Paths = Paths(), per_domain: Optional[int] = None,
              strata: Optional[Dict[str, int]] = None,
              domains: Optional[Sequence[str]] = None) -> int:
    """The CLI's --build. The batch shape defaults to C4 and C7 (35 per
    domain; 18 short + 17 functions); the end-to-end test passes a small one."""
    per_domain = per_domain or PER_DOMAIN
    strata = strata or STRATA
    domains = domains or COMPUTED_DOMAINS
    _lines.clear()
    say("=" * 78)
    say("  TRIAGE - Phase T, step T3c: computed items and executed snippets")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    try:
        for p in (paths.packet, paths.frame, paths.snippets):
            if not p.exists():
                raise Stop(f"{p} is missing")
        packet = read_jsonl(paths.packet)
        frame = read_jsonl(paths.frame)
        snippet_rows = read_jsonl(paths.snippets)
        t3b_items = verify_t3b(paths)
        registry = load_registry(paths.registry)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        save_report(paths.report)
        return 2
    say(f"  packet    : sha256 {sha256_bytes(jsonl_bytes(packet))[:16]}...")
    say(f"  frame     : {paths.frame.name} ({len(frame) - 1} lines, sha256 "
        f"{sha256_file(paths.frame)[:16]}...)")
    say(f"  snippets  : {paths.snippets.name} ({len(snippet_rows) - 1} candidates, sha256 "
        f"{sha256_file(paths.snippets)[:16]}...)")
    say(f"  T3b items : {len(t3b_items)} grounded (manifest verified)")
    say(f"  registry  : {len(registry)} qids")
    say("  running every snippet under both hash seeds, twice (L8) ...")
    b = build_all(packet, frame, snippet_rows, t3b_items, registry, per_domain, strata, domains)
    again = build_all(packet, read_jsonl(paths.frame), read_jsonl(paths.snippets),
                      t3b_items, registry, per_domain, strata, domains)
    out_bytes = items_bytes(b.items)
    l8 = [] if items_bytes(again.items) == out_bytes else ["two builds differ"]
    report(b)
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
        for w in b.warnings[:30]:
            say(f"    {w}")
        say("")
    say("=" * 78)
    say("  LOCKS")
    names = {"L1": "inputs", "L2": "frame", "L3": "computed", "L4": "executed",
             "L5": "items", "L6": "split", "L7": "qids"}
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
        n_c = sum(1 for it in b.items if it["source"]["kind"] == "computed")
        say(f"  STATUS: PASS - {n_c} computed and {len(b.items) - n_c} executed items are "
            f"ready for T3d.")
        say(f"    items    : {paths.items}  (sha256 {sha256_bytes(out_bytes)[:16]}...)")
        say(f"    registry : {paths.registry}")
    say("=" * 78)
    save_report(paths.report)
    return 1 if failed else 0


# ===========================================================================
# --test: regression tests (no network)
# ===========================================================================

def _mini_packet(arts: Sequence[Tuple[str, int, str]]) -> List[dict]:
    """A miniature T3b packet with the articles the tests need."""
    head = OrderedDict([("kind", "header"), ("format", "techqa-t3b-packet/1"),
                        ("pool_seed", POOL_SEED)])
    rows = [head]
    for d, rank, title in arts:
        rows.append(OrderedDict([
            ("kind", "article"), ("domain", d), ("rank", rank), ("title", title),
            ("url", "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")),
            ("revision", 1000 + rank), ("retrieved", "2026-10-01"),
            ("lead", []), ("candidates", [])]))
    return rows


def _real_frames(domain: str, n: int) -> List[Tuple[str, int, str]]:
    """The first n T3c templates of a domain, by rank."""
    ts = sorted((t for t in tt.REGISTRY.values() if t.frame and t.domain == domain),
                key=lambda t: t.frame[1])
    return [t.frame for t in ts[:n]]


def _mini_frame(packet: List[dict], skip_ranks: Sequence[Tuple[str, int]] = ()) -> List[dict]:
    by_frame = {t.frame: t for t in tt.REGISTRY.values() if t.frame}
    rows = [OrderedDict([("kind", "header"), ("format", FRAME_FORMAT),
                         ("packet_sha256", sha256_bytes(jsonl_bytes(packet)))])]
    for a in packet[1:]:
        key = (a["domain"], a["rank"], a["title"])
        if key in by_frame and (a["domain"], a["rank"]) not in skip_ranks:
            rows.append(OrderedDict([("domain", a["domain"]), ("rank", a["rank"]),
                                     ("title", a["title"]), ("status", "template"),
                                     ("template_id", by_frame[key].template_id),
                                     ("note", by_frame[key].formula)]))
        else:
            rows.append(OrderedDict([("domain", a["domain"]), ("rank", a["rank"]),
                                     ("title", a["title"]), ("status", "skip"),
                                     ("reason", "no-formula"), ("note", "test")]))
    return rows


SNIP_HEAD = OrderedDict([("kind", "header"), ("format", SNIPPETS_FORMAT)])


def _snip(cid: str, code: str, sub: str = "test") -> dict:
    return OrderedDict([("id", cid), ("stratum", "short" if cid.startswith("S") else "function"),
                        ("subdomain", sub), ("code", code)])


class TestFrameAndDeal(unittest.TestCase):

    def setUp(self):
        self.arts = _real_frames("physics", 3) + [("physics", 90, "Not a template topic")] \
            + _real_frames("maths", 2)
        self.arts.sort(key=lambda a: (a[0], a[1]))
        self.packet = _mini_packet(self.arts)

    def test_seed_key_and_deal(self):
        self.assertEqual(seed_key("x.v1", 0), f"{SEED_ROOT}:x.v1:0")
        self.assertEqual(seed_key("x.v1", 2, 1), f"{SEED_ROOT}:x.v1:2:r1")
        self.assertEqual(seed_of("abc"), int(hashlib.sha256(b"abc").hexdigest()[:8], 16))
        d = deal(["a", "b", "c"], 7)
        self.assertEqual([(k, t, j) for k, t, j in d],
                         [(0, "a", 0), (1, "b", 0), (2, "c", 0), (3, "a", 1), (4, "b", 1),
                          (5, "c", 1), (6, "a", 2)])

    def test_clean_frame(self):
        frame = _mini_frame(self.packet)
        fails, ts = check_frame(self.packet, frame, ("physics", "maths"))
        self.assertEqual(fails, {"L1": [], "L2": []})
        self.assertEqual(len(ts["physics"]), 3)
        self.assertEqual([t.frame[1] for t in ts["physics"]], sorted(t.frame[1] for t in ts["physics"]))

    def test_frame_failures(self):
        frame = _mini_frame(self.packet)
        swapped = [frame[0], frame[2], frame[1]] + frame[3:]                # order
        self.assertTrue(check_frame(self.packet, swapped, ("physics", "maths"))[0]["L2"])
        bad = json.loads(json.dumps(frame))
        bad[1]["template_id"] = "phy.nonexistent.v1"                       # unknown template
        self.assertTrue(check_frame(self.packet, bad, ("physics", "maths"))[0]["L2"])
        bad = json.loads(json.dumps(frame))
        bad[1]["title"] = "Something else"                                 # title not the pool's
        self.assertTrue(check_frame(self.packet, bad, ("physics", "maths"))[0]["L2"])
        bad = json.loads(json.dumps(frame))
        sk = next(r for r in bad if r.get("status") == "skip")
        sk["reason"] = "boring"                                            # code not allowed
        self.assertTrue(check_frame(self.packet, bad, ("physics", "maths"))[0]["L2"])
        bad = json.loads(json.dumps(frame))
        bad[2]["template_id"] = bad[1]["template_id"]                      # used twice / frame
        self.assertTrue(check_frame(self.packet, bad, ("physics", "maths"))[0]["L2"])
        bad = json.loads(json.dumps(frame))
        bad[0]["packet_sha256"] = "0" * 64                                 # another packet
        self.assertTrue(check_frame(self.packet, bad, ("physics", "maths"))[0]["L1"])

    def test_computed_items_regenerate(self):
        frame = _mini_frame(self.packet)
        _, ts = check_frame(self.packet, frame, ("physics", "maths"))
        items, log, fails = build_computed(self.packet, ts, per_domain=5)
        self.assertEqual(fails, [])
        self.assertEqual(len(items), 10)
        for it in items:
            self.assertEqual([p for p in techqa.check_item(it, run_code=True)
                              if not p[0].startswith("warn.")], [])
            self.assertTrue(qid_ok(it))
            self.assertEqual(it["source"]["url"].split("/")[-1].replace("_", " "),
                             next(a[2] for a in self.arts if a[0] == it["domain"]
                                  and a[1] == tt.REGISTRY[it["generator"]["template_id"]].frame[1]))
        self.assertEqual([it["qid"] for it in items if it["domain"] == "physics"],
                         [f"phy_2{k:04d}" for k in range(1, 6)])
        again, _, _ = build_computed(self.packet, ts, per_domain=5)
        self.assertEqual(items_bytes(items), items_bytes(again))

    def test_repeats_retry(self):
        # cs r0006 (binary tree nodes) has ten possible questions: twelve items
        # from it alone must retry, and none may repeat.
        arts = [f for f in _real_frames("cs", 15) if f[1] == 6]
        packet = _mini_packet(arts)
        _, ts = check_frame(packet, _mini_frame(packet), ("cs",))
        items, log, fails = build_computed(packet, ts, per_domain=8)
        self.assertEqual(fails, [])
        self.assertEqual(len({it["question"] for it in items}), 8)
        self.assertTrue(log)
        self.assertTrue(any(":r" in it["checks"]["seed_key"] for it in items))


class TestExecuted(unittest.TestCase):

    def test_filter_reasons(self):
        rows = [SNIP_HEAD,
                _snip("S01", 'print(17 ** 3 % 1000)'),                     # passes: 913
                _snip("S02", 'print(3 > 2)'),                              # stop answer
                _snip("S03", 'print("ab")'),                               # not testable
                _snip("S04", 'print("x\\ny" * 2)'),                       # two lines
                _snip("S05", 'print("one two three four five six")'),     # six words
                _snip("S06", 'w = "longword"\nprint(w)'),                 # leaks
                _snip("S07", 'import os\nprint(os.sep * 5)'),              # static
                _snip("S08", 'print(1 // 0)'),                             # run error
                _snip("S09", 'print(17 ** 3 % 1000)'),                     # near-duplicate of S01
                _snip("F01", 'def f(n):\n    return n * 111\n\nprint(f(3))')]
        fails, body = check_snippets_file(rows)
        self.assertEqual(fails, [])
        c = {r["id"]: r for r in classify(body)}
        self.assertEqual(c["S01"]["status"], "pass")
        self.assertEqual(c["S01"]["output"], "913")
        self.assertIn("stop answer", c["S02"]["reason"])
        self.assertIn("not testable", c["S03"]["reason"])
        self.assertIn("more than one line", c["S04"]["reason"])
        self.assertIn("words", c["S05"]["reason"])
        self.assertIn("leakage", c["S06"]["reason"])
        self.assertIn("static", c["S07"]["reason"])
        self.assertIn("run:", c["S08"]["reason"])
        self.assertIn("near-duplicate of S01", c["S09"]["reason"])
        self.assertEqual(c["F01"]["status"], "pass")

    def test_file_checks(self):
        rows = [SNIP_HEAD, _snip("S01", "print(1)"), _snip("S01", "print(2)"),
                OrderedDict([("id", "F1"), ("stratum", "function"), ("subdomain", "x"),
                             ("code", "print(3)")])]
        fails, _ = check_snippets_file(rows)
        self.assertTrue(any("used twice" in f for f in fails))
        self.assertTrue(any("Fnn" in f for f in fails))
        self.assertTrue(check_snippets_file(rows[1:])[0])                  # no header

    def test_sample_is_a_seeded_ranking(self):
        classified = [OrderedDict([("id", f"S{i:02d}"), ("stratum", "short"), ("status", "pass")])
                      for i in range(1, 11)]
        chosen, fails = sample(classified, {"short": 4})
        self.assertEqual(fails, [])
        expect = sorted(sorted((r["id"] for r in classified),
                               key=lambda cid: sample_rank("short", cid))[:4])
        self.assertEqual(chosen["short"], expect)
        chosen2, _ = sample(list(reversed(classified)), {"short": 4})       # order-free
        self.assertEqual(chosen2, chosen)
        _, fails = sample(classified, {"short": 11})                       # too few
        self.assertTrue(fails)


class TestRun(unittest.TestCase):

    def _tree(self, root: Path) -> Paths:
        paths = Paths(techqa_dir=root / "techqa", out_dir=root / "outputs")
        paths.drafts.mkdir(parents=True)
        arts = sorted(_real_frames("physics", 2) + _real_frames("cs", 2), key=lambda a: (a[0], a[1]))
        packet = _mini_packet(arts)
        paths.packet.write_bytes(jsonl_bytes(packet))
        paths.frame.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                       for r in _mini_frame(packet)), encoding="utf-8")
        snips = [SNIP_HEAD, _snip("S01", 'print(17 ** 3 % 1000)'),
                 _snip("S02", 'print(int("2a7", 16) + 1000)'),
                 _snip("F01", 'def f(n):\n    return n * 111\n\nprint(f(3))'),
                 _snip("F02", 'def f(s):\n    return s[::-1].upper()\n\nprint(f("abcdef"))')]
        paths.snippets.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                          for r in snips), encoding="utf-8")
        t3b = [OrderedDict([("qid", "phy_10001"), ("domain", "physics"), ("subdomain", "x"),
                            ("question", "Which particle mediates the strong interaction?"),
                            ("gold_answers", ["gluon"]), ("answer_type", "term"),
                            ("numeric_value", None), ("unit", None), ("tolerance", None),
                            ("source", OrderedDict([("kind", "grounded"), ("title", "Gluon"),
                                                    ("url", "https://x"), ("license", LICENSE),
                                                    ("passage", "A gluon mediates the strong interaction between quarks."),
                                                    ("revision", 1), ("accessed", "2026-10-01")])),
                            ("generator", OrderedDict([("method", "chat-draft-from-passage"),
                                                       ("template_id", None), ("seed", None),
                                                       ("params", {})])),
                            ("checks", {}), ("verified_by_human", None)])]
        data = items_bytes(t3b)
        paths.t3b_items.write_bytes(data)
        paths.t3b_manifest.write_text(f"{sha256_bytes(data)}  data/techqa/drafts/"
                                      f"t3b_grounded.jsonl\n", encoding="utf-8")
        return paths

    def _run(self, paths: Paths, **kw) -> Build:
        packet = read_jsonl(paths.packet)
        return build_all(packet, read_jsonl(paths.frame), read_jsonl(paths.snippets),
                         read_jsonl(paths.t3b_items), load_registry(paths.registry),
                         per_domain=kw.get("per_domain", 4), strata={"short": 1, "function": 1},
                         domains=("physics", "cs"))

    def test_build_and_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._tree(Path(tmp))
            b = self._run(paths)
            self.assertFalse(any(b.fails.values()), b.fails)
            self.assertEqual(len(b.items), 10)
            self.assertEqual(sum(1 for it in b.items if it["qid"].startswith("prog_3")), 2)
            reg = {r["qid"]: r for r in registry_rows(b.items, {}, "2026-10-05")}
            # the same item under the same qid passes; a changed one fails (D5)
            b2 = build_all(read_jsonl(paths.packet), read_jsonl(paths.frame),
                           read_jsonl(paths.snippets), read_jsonl(paths.t3b_items), reg,
                           per_domain=4, strata={"short": 1, "function": 1},
                           domains=("physics", "cs"))
            self.assertEqual(b2.fails["L7"], [])
            reg[b.items[0]["qid"]]["question_sha256"] = "0" * 64
            b3 = build_all(read_jsonl(paths.packet), read_jsonl(paths.frame),
                           read_jsonl(paths.snippets), read_jsonl(paths.t3b_items), reg,
                           per_domain=4, strata={"short": 1, "function": 1},
                           domains=("physics", "cs"))
            self.assertTrue(b3.fails["L7"])

    def test_near_duplicate_against_t3b(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._tree(Path(tmp))
            b = self._run(paths)
            twin = json.loads(json.dumps(b.items[0]))
            twin["qid"], twin["source"]["kind"] = "phy_10002", "grounded"
            twin["answer_type"] = "term"
            out = techqa.check_split([b.items[0], twin])
            self.assertTrue(any(c == "split.near_duplicate" for _, c, _ in out))

    def test_end_to_end(self):
        shape = dict(per_domain=4, strata={"short": 1, "function": 1}, domains=("physics", "cs"))
        _echo[0] = False
        try:
            with tempfile.TemporaryDirectory() as tmp:
                paths = self._tree(Path(tmp))
                self.assertEqual(run_build(paths, **shape), 0)
                first = paths.items.read_bytes()
                self.assertTrue(paths.registry.exists())
                self.assertEqual(len(read_jsonl(paths.registry)), 10)
                self.assertEqual(run_build(paths, **shape), 0)            # registry now full
                self.assertEqual(paths.items.read_bytes(), first)
                # the sampled short candidate rewritten: its item changes under the
                # same qid, which the registry refuses (L7, D5)
                rows = read_jsonl(paths.snippets)
                sampled = next(json.loads(l)["generator"]["params"]["candidate"]
                               for l in first.decode("utf-8").splitlines()
                               if '"prog_30001"' in l)
                next(r for r in rows if r.get("id") == sampled)["code"] = "print(4321 + 1)"
                paths.snippets.write_text("".join(json.dumps(r) + "\n" for r in rows),
                                          encoding="utf-8")
                self.assertEqual(run_build(paths, **shape), 1)
                # T3b's items changed after their manifest: STOP
                paths.t3b_items.write_bytes(paths.t3b_items.read_bytes() + b"\n")
                self.assertEqual(run_build(paths, **shape), 2)
        finally:
            _echo[0] = True


class TestTemplates(unittest.TestCase):

    def test_every_t3c_template(self):
        """Every T3c template: a frame, an id carrying its rank, three draws
        that pass every item rule (D9), and two routes that agree."""
        t3c = [t for t in tt.REGISTRY.values() if t.frame]
        self.assertGreater(len(t3c), 0)
        for t in t3c:
            d, rank, title = t.frame
            self.assertEqual(t.domain, d, t.template_id)
            self.assertIn(f".r{rank:04d}_", t.template_id)
            for seed in (0, 1, 2):
                f = tt.instantiate(t.template_id, seed)
                item = OrderedDict([
                    ("qid", f"{techqa.PREFIX[d]}_20001"), ("domain", d),
                    ("subdomain", t.subdomain), ("question", f["question"]),
                    ("gold_answers", f["gold_answers"]), ("answer_type", "number"),
                    ("numeric_value", f["numeric_value"]), ("unit", f["unit"]),
                    ("tolerance", f["tolerance"]),
                    ("source", OrderedDict([("kind", "computed"), ("title", "t"),
                                            ("url", "https://x"), ("license", LICENSE),
                                            ("passage", None), ("revision", 1),
                                            ("accessed", "2026-10-01")])),
                    ("generator", OrderedDict([("method", "template"),
                                               ("template_id", t.template_id),
                                               ("seed", seed), ("params", f["params"])])),
                    ("checks", {}), ("verified_by_human", None)])
                problems = [p for p in techqa.check_item(item, run_code=True)
                            if not p[0].startswith("warn.")]
                self.assertEqual(problems, [], f"{t.template_id} seed {seed}")

    def test_t1_templates_unchanged(self):
        """The T1 pilot's computed items still regenerate exactly with this
        module (the T3c additions changed no T1 template)."""
        pilot = techqa.TECHQA_DIR / "pilot" / "t1_style_pilot.jsonl"
        if not pilot.exists():
            self.skipTest("no T1 pilot file here")
        items = [it for it in techqa.read_jsonl(pilot) if it["source"]["kind"] == "computed"]
        self.assertEqual(len(items), 25)
        for it in items:
            f = tt.instantiate(it["generator"]["template_id"], it["generator"]["seed"])
            for key in ("question", "gold_answers", "numeric_value", "unit", "tolerance"):
                self.assertEqual(f[key], it[key], (it["qid"], key))


def run_tests() -> int:
    say("=" * 78)
    say("  TRIAGE - Phase T, step T3c - regression tests (--test)")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    suite = unittest.TestSuite()
    for case in (TestFrameAndDeal, TestExecuted, TestRun, TestTemplates):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    say("")
    say(f"  {result.testsRun} tests, {len(result.failures)} failures, {len(result.errors)} errors, "
        f"{len(result.skipped)} skipped")
    say("=" * 78)
    return 0 if result.wasSuccessful() else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--build", action="store_true", help="build and check T3c's items")
    args = ap.parse_args()
    if args.test:
        sys.exit(run_tests())
    sys.exit(run_build())


if __name__ == "__main__":
    main()
