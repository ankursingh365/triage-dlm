r"""
Phase T, step T7d: build v1.0's computed and executed items
===========================================================

T7's drafting is done: 161 new templates are installed in
`src\techqa_templates.py` (300 in all, 60 per computed domain) and 369 executed
candidates are written in `data\techqa\drafts\t7x_snippets.jsonl`. This step
turns them into items - 144 computed items in each of the five computed
domains (720) and 214 executed items in programming - one file at a time.

Why a new script
----------------
Old step scripts are not edited, and T3c's build is written once, for T3's
quota. This script **imports** `scripts\stepT3c_computed_executed.py` and calls
that file's `computed_item`, `classify`, `sample_rank`, `executed_items`,
`items_bytes` and `registry_rows`, so C4, C6, C8 and C9 are T3c's, not a second
implementation. It refuses to start if that file's code digest is not the
pinned one.

What it sets of its own (rules B1-B7 of claude/stepT7-composition.md)
--------------------------------------------------------------------
B1  **Cap.** A template may give at most 3 items in the dataset, T3c's
    included (D9). Before building, each domain's remaining capacity is
    compared with its quota of 144; a domain short of capacity stops the run.
B2  **Deal.** Round-robin over the domain's templates in registry order,
    skipping any that is exhausted, until the quota is met. `j`, the counter a
    seed key carries, is how many items this batch has already given that
    template.
B3  **Seeds.** T3c's `seed_key` and retry, under this batch's root
    `techqa-T7:20261001`. A draw whose question already exists - anywhere in
    the dataset or earlier in this batch - retries with the next suffix and
    does not consume the quota.
B4  **Article.** The frame rank's article, from `t3b_packet.jsonl` for ranks up
    to 45 and from `t7b_packet_<domain>.jsonl` above it. **D41**: the five
    T1-era templates per domain carry no frame, so their items carry a null
    article - `url`, `revision` and `accessed` are null and `title` names the
    template, the shape the 35 executed items already have.
B5  **qids.** Computed items continue their domain's 2xxxx block and executed
    items the 3xxxx block, from the highest number the registry holds.
B6  **Executed.** E1-E5: the candidates file's header and three-digit ids, E1's
    line range as a filter reason, T3c's C6 filter with the near-duplicate
    comparison run over T3c's candidates first, a pool that excludes the 35
    candidates T3c drew, and 107 + 107 by sha256 rank.
B7  **Write-once.** Each output file is written once; a second run with the
    same inputs reports "unchanged", and a changed input stops the run.

Modes
-----
    --test                    regression tests; a temporary tree, no network
    --plan                    read-only: capacity, the deal, and a probe that
                              instantiates every dealt item in memory
    --build --domain <d>      build that domain's computed items
    --build --executed        build programming's executed items

Files
-----
    in   src\techqa_templates.py                              (T3c, T7 blocks)
         data\techqa\drafts\t3b_packet.jsonl                  (T3b)
         data\techqa\drafts\t7b_packet_<domain>.jsonl          (T7b)
         data\techqa\drafts\t7_frame_<domain>.jsonl            (Claude)
         data\techqa\drafts\t7x_snippets.jsonl                 (Claude)
         data\techqa\drafts\t3c_items.jsonl                    (T3c)
         data\techqa\drafts\t3c_snippets.jsonl                 (T3c)
         data\techqa\qid_registry.jsonl                        (T3b, T4c, T7c)
         data\techqa\checks\t4c_decisions.jsonl                (T4c)
         data\techqa\human\t5d\t5d_outcomes.jsonl              (T5d)
    out  data\techqa\drafts\t7d_computed_<domain>.jsonl
         data\techqa\drafts\t7d_executed.jsonl
         data\techqa\qid_registry.jsonl                        (rows added)
         outputs\stepT7d_<mode>.txt

A6: the report prints counts, ids, qids and medians. It prints no question and
no answer.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import sys
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

try:
    from src import config                                            # noqa: E402
    from src import techqa                                            # noqa: E402
    from src import techqa_templates as tt                            # noqa: E402
except ImportError as exc:                                            # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

t3c = importlib.import_module("stepT3c_computed_executed")

for _stream in (sys.stdout, sys.stderr):        # never fail on printing (Windows cp1252)
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                              # pragma: no cover
        pass

# ---------------------------------------------------------------------------
# Pins and constants
# ---------------------------------------------------------------------------

T3C_CODE_SHA256 = "1eaee4b655b55782fe4e7d6b4afb0400c329bcb09c3e9174654b2cd9aa3da95a"
POOL_SEED = t3c.POOL_SEED
SEED_ROOT = f"techqa-T7:{POOL_SEED}"
BATCH = "t7-batch1"
PREREG = "claude/stepT7-composition.md"
DECISION = ("D38, D39 (Ankur, 2026-11-12), D41 (Ankur, 2026-11-15); rules B1-B7 and "
            "E1-E5 of the composition note; C4, C6, C8, C9 of T3c")

COMPUTED_DOMAINS = t3c.COMPUTED_DOMAINS
PER_DOMAIN = 144                                                       # section 3
CAP = 3                                                                # D9, B1
TEMPLATES_PER_DOMAIN = 60                                               # after T7's blocks
STRATA = OrderedDict([("short", 107), ("function", 107)])              # E4 (D15)
SNIPPETS_FORMAT = "techqa-t7-snippets/1"
FRAME_FORMAT = "techqa-t7-frame/1"
PACKET_FORMAT = "techqa-t7b-packet/1"
LINE_RANGE = {"short": (1, 6), "function": (3, 13)}                    # E1
T3B_PACKET_TOP = 45                            # the T3b packet's highest rank

_lines: List[str] = []
_echo = [True]


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(what: str) -> None:
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T7d: {what}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        + f"   python {sys.version.split()[0]}")
    say("=" * 78)


def save_report(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    say(f"  report: {path}")


class Stop(RuntimeError):
    """A refusal: nothing was written."""


@dataclass(frozen=True)
class Paths:
    techqa_dir: Path = techqa.TECHQA_DIR
    out_dir: Path = config.OUT_DIR

    @property
    def drafts(self) -> Path:
        return self.techqa_dir / "drafts"

    @property
    def registry(self) -> Path:
        return self.techqa_dir / "qid_registry.jsonl"

    @property
    def t4c(self) -> Path:
        return self.techqa_dir / "checks" / "t4c_decisions.jsonl"

    @property
    def t5d(self) -> Path:
        return self.techqa_dir / "human" / "t5d" / "t5d_outcomes.jsonl"

    @property
    def t3b_packet(self) -> Path:
        return self.drafts / "t3b_packet.jsonl"

    @property
    def t3c_items(self) -> Path:
        return self.drafts / "t3c_items.jsonl"

    @property
    def t3c_snippets(self) -> Path:
        return self.drafts / "t3c_snippets.jsonl"

    @property
    def snippets(self) -> Path:
        return self.drafts / "t7x_snippets.jsonl"

    def packet(self, domain: str) -> Path:
        return self.drafts / f"t7b_packet_{domain}.jsonl"

    def frame(self, domain: str) -> Path:
        return self.drafts / f"t7_frame_{domain}.jsonl"

    def computed(self, domain: str) -> Path:
        return self.drafts / f"t7d_computed_{domain}.jsonl"

    @property
    def executed(self) -> Path:
        return self.drafts / "t7d_executed.jsonl"

    def report(self, mode: str) -> Path:
        return self.out_dir / f"stepT7d_{mode}.txt"


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")
                          .rstrip(b"\n")).hexdigest()


QUOTED = re.compile(r"""(['"])(?:(?!\1).)*\1""")


def scrub(message: str) -> str:
    """T3c's messages can quote a question or an answer; the report prints
    ids and codes only (A6)."""
    return QUOTED.sub(lambda m: m.group(1) + "..." + m.group(1), message)


# ---------------------------------------------------------------------------
# Inputs (L1)
# ---------------------------------------------------------------------------

@dataclass
class Loaded:
    registry: Dict[str, dict]
    reserved: Set[str]
    templates: Dict[str, List]                  # domain -> templates, registry order
    used: Counter                               # template_id -> items already built
    seen: Set[str]                              # every question in the dataset
    articles: Dict[Tuple[str, int], dict]
    next_qid: Dict[str, int]                    # domain -> highest 2xxxx used
    next_exec: int                              # highest 3xxxx used
    candidates: List[dict] = field(default_factory=list)
    t3c_candidates: List[dict] = field(default_factory=list)
    t3c_drawn: Set[str] = field(default_factory=set)


def check_t3c_pin() -> Optional[str]:
    path = Path(t3c.__file__)
    got = code_digest(path)
    if T3C_CODE_SHA256 in ("PIN_ME", got):
        return None
    return (f"{path.name} has code digest {got[:16]}..., the pinned one is "
            f"{T3C_CODE_SHA256[:16]}... - T3c's build is sealed and must not change")


def reserved_qids(paths: Paths, registry: Dict[str, dict]) -> Set[str]:
    """Every qid that is taken or spoken for: the registry, plus what T4c and
    T5d reserved for fixes that were never built."""
    out = set(registry)
    for path, keys in ((paths.t4c, ("qid", "new_qid")), (paths.t5d, ("qid", "new_qid"))):
        if not path.is_file():
            continue
        for row in read_jsonl(path):
            for key in keys:
                if row.get(key):
                    out.add(row[key])
            for block in ("fix", "outcome"):
                sub = row.get(block) or {}
                if isinstance(sub, dict) and sub.get("new_qid"):
                    out.add(sub["new_qid"])
            for q in (row.get("fix_qids") or row.get("new_qids") or []):
                out.add(q)
    return out


def _exclusions(exclude) -> Set[Path]:
    if exclude is None:
        return set()
    paths = [exclude] if isinstance(exclude, Path) else list(exclude)
    return {p.resolve() for p in paths}


def load_items(paths: Paths, exclude=None) -> List[dict]:
    """Every item already built: T3c's, T7c's grounded files, and T7d's own
    earlier files. `exclude` is the file (or files) this run writes - a re-run
    must see the inputs the first run saw, so that it reproduces it (B7)."""
    rows: List[dict] = []
    if paths.t3c_items.is_file():
        rows += read_jsonl(paths.t3c_items)
    seen_paths = sorted(paths.drafts.glob("t7c_grounded_*.jsonl"))
    seen_paths += sorted(paths.drafts.glob("t7d_computed_*.jsonl"))
    if paths.executed.is_file():
        seen_paths.append(paths.executed)
    skip = _exclusions(exclude)
    for path in seen_paths:
        if path.resolve() in skip:
            continue
        rows += read_jsonl(path)
    return rows


def load_articles(paths: Paths, domains: Sequence[str]) -> Dict[Tuple[str, int], dict]:
    """B4: the two packets, keyed by (domain, rank). They tile - the T3b packet
    stops at rank 45 and each T7b packet starts at 45 or 46."""
    arts: Dict[Tuple[str, int], dict] = {}
    if paths.t3b_packet.is_file():
        for row in read_jsonl(paths.t3b_packet):
            if row.get("kind") == "article":
                arts[(row["domain"], row["rank"])] = row
    for domain in domains:
        path = paths.packet(domain)
        if not path.is_file():
            continue
        rows = read_jsonl(path)
        head = rows[0] if rows and rows[0].get("kind") == "header" else {}
        if head and head.get("format") not in (PACKET_FORMAT, None):
            raise Stop(f"{path.name}: format is {head.get('format')}, expected {PACKET_FORMAT}")
        for row in rows:
            if row.get("kind") == "article":
                arts[(row["domain"], row["rank"])] = row
    return arts


NULL_ARTICLE = {"url": None, "revision": None, "retrieved": None}


def load(paths: Paths, domains: Sequence[str] = COMPUTED_DOMAINS,
         want_candidates: bool = False, exclude=None) -> Loaded:
    pin = check_t3c_pin()
    if pin:
        raise Stop(pin)
    if not paths.registry.is_file():
        raise Stop(f"{paths.registry.name} is missing; T3b and T3c run first")
    registry = t3c.load_registry(paths.registry)
    items = load_items(paths, exclude)
    mine: Set[str] = set()
    for path in sorted(_exclusions(exclude)):
        if path.is_file():
            # B7: a re-run must see what the first run saw, so the rows this
            # file already added to the registry are set aside while it is
            # rebuilt.
            mine |= {row["qid"] for row in read_jsonl(path)}
    registry = {qid: row for qid, row in registry.items() if qid not in mine}
    if not items:
        raise Stop(f"{paths.t3c_items.name} is missing; T3c's build runs first")

    templates: Dict[str, List] = OrderedDict()
    for domain in domains:
        templates[domain] = [t for t in tt.REGISTRY.values() if t.domain == domain]
    used = Counter(it["generator"]["template_id"] for it in items
                   if it.get("source", {}).get("kind") == "computed")
    seen = {it["question"] for it in items}
    next_qid: Dict[str, int] = {}
    for domain in domains:
        prefix = techqa.PREFIX[domain]
        nums = [int(q[-4:]) for q in registry
                if q.startswith(f"{prefix}_2") and len(q) == len(prefix) + 6]
        next_qid[domain] = max(nums) if nums else 0
    exec_nums = [int(q[-4:]) for q in registry if q.startswith("prog_3")]
    reserved = reserved_qids(paths, registry) - mine
    loaded = Loaded(registry=registry, reserved=reserved,
                    templates=templates, used=used, seen=seen,
                    articles=load_articles(paths, domains), next_qid=next_qid,
                    next_exec=max(exec_nums) if exec_nums else 0)
    if want_candidates:
        if not paths.snippets.is_file():
            raise Stop(f"{paths.snippets.name} is missing; Claude writes it (E1)")
        rows = read_jsonl(paths.snippets)
        head = rows[0] if rows and rows[0].get("kind") == "header" else {}
        if head.get("format") != SNIPPETS_FORMAT:
            raise Stop(f"{paths.snippets.name}: the first line must be a header of "
                       f"format {SNIPPETS_FORMAT}")
        loaded.candidates = rows[1:]
        old = read_jsonl(paths.t3c_snippets)
        loaded.t3c_candidates = old[1:] if old and old[0].get("kind") == "header" else old
        loaded.t3c_drawn = {it["generator"]["params"]["candidate"] for it in items
                            if it.get("source", {}).get("kind") == "executed"}
    return loaded


def check_templates(loaded: Loaded, domains: Sequence[str] = COMPUTED_DOMAINS) -> List[str]:
    """L1: the template registry is the one T7 drafted against."""
    fails: List[str] = []
    if len(tt.REGISTRY) != TEMPLATES_PER_DOMAIN * len(COMPUTED_DOMAINS):
        fails.append(f"src\\techqa_templates.py holds {len(tt.REGISTRY)} templates, "
                     f"{TEMPLATES_PER_DOMAIN * len(COMPUTED_DOMAINS)} are expected - "
                     f"T7's five blocks are pasted in before this step")
    for domain in domains:
        n = len(loaded.templates[domain])
        if n != TEMPLATES_PER_DOMAIN:
            fails.append(f"{domain}: {n} templates, {TEMPLATES_PER_DOMAIN} expected")
    return fails


def check_frames(paths: Paths, loaded: Loaded, domains: Sequence[str]) -> List[str]:
    """L2: each frame log's template lines name registered templates of that
    domain, and every framed template above the resume rank appears once."""
    fails: List[str] = []
    for domain in domains:
        path = paths.frame(domain)
        if not path.is_file():
            fails.append(f"{path.name} is missing; Claude's template walk writes it")
            continue
        rows = read_jsonl(path)
        head = rows[0] if rows and rows[0].get("kind") == "header" else {}
        if head.get("format") != FRAME_FORMAT:
            fails.append(f"{path.name}: the first line must be a header of format "
                         f"{FRAME_FORMAT}")
            continue
        resumes = (head.get("resumes_after") or {}).get(domain)
        logged = [r for r in rows[1:] if r.get("status") == "template"]
        ids = [r.get("template_id") for r in logged]
        if len(set(ids)) != len(ids):
            fails.append(f"{path.name}: a template id is logged twice")
        for row in logged:
            t = tt.REGISTRY.get(row["template_id"])
            if t is None:
                fails.append(f"{path.name}: {row['template_id']} is not registered")
            elif t.domain != domain:
                fails.append(f"{path.name}: {row['template_id']} is a {t.domain} template")
            elif t.frame and t.frame[1] != row.get("rank"):
                fails.append(f"{path.name}: {row['template_id']} frames rank "
                             f"{t.frame[1]}, the log says {row.get('rank')}")
        if resumes is not None:
            new = [t for t in loaded.templates[domain] if t.frame and t.frame[1] > resumes]
            missing = sorted(set(t.template_id for t in new) - set(ids))
            if missing:
                fails.append(f"{path.name}: {len(missing)} template(s) above rank "
                             f"{resumes} are registered but not logged: "
                             f"{' '.join(missing[:4])}")
    return fails


# ---------------------------------------------------------------------------
# Computed items (B1-B5)
# ---------------------------------------------------------------------------

def capacity(templates: Sequence, used: Counter) -> int:
    """B1: how many items a domain's templates can still give."""
    return sum(max(0, CAP - used.get(t.template_id, 0)) for t in templates)


def deal(templates: Sequence, used: Counter, n: int) -> List[Tuple[object, int]]:
    """B2: (template, j) for each of a domain's n items - round-robin over the
    templates in registry order, skipping any that has reached the cap. `j` is
    the template's own counter within this batch."""
    left = {t.template_id: max(0, CAP - used.get(t.template_id, 0)) for t in templates}
    mine: Counter = Counter()
    out: List[Tuple[object, int]] = []
    while len(out) < n:
        before = len(out)
        for t in templates:
            if len(out) == n:
                break
            if left[t.template_id] > 0:
                left[t.template_id] -= 1
                out.append((t, mine[t.template_id]))
                mine[t.template_id] += 1
        if len(out) == before:                                   # pragma: no cover
            raise Stop(f"the deal ran out of capacity at {len(out)} of {n} items")
    return out


def build_computed(domain: str, loaded: Loaded, per_domain: int = PER_DOMAIN
                   ) -> Tuple[List[OrderedDict], List[str], List[str]]:
    """All of one domain's computed items, in deal order, with T3c's C4."""
    templates = loaded.templates[domain]
    have = capacity(templates, loaded.used)
    if have < per_domain:
        raise Stop(f"{domain}: its templates can still give {have} items, the quota is "
                   f"{per_domain} - draft more templates before building")
    items: List[OrderedDict] = []
    log: List[str] = []
    fails: List[str] = []
    seen = set(loaded.seen)
    base = loaded.next_qid[domain]
    was_root, t3c.SEED_ROOT = t3c.SEED_ROOT, SEED_ROOT
    try:
        for i, (t, j) in enumerate(deal(templates, loaded.used, per_domain)):
            art = loaded.articles.get((domain, t.frame[1])) if t.frame else NULL_ARTICLE
            if art is None:
                fails.append(f"{t.template_id}: no article at {domain} rank {t.frame[1]} "
                             f"in either packet")
                continue
            try:
                item, retries = t3c.computed_item(base + i, t, j, art, seen)
            except (t3c.Stop, RuntimeError) as exc:
                fails.append(f"{domain} item {base + i + 1}: {scrub(str(exc))}")
                continue
            log += [scrub(line) for line in retries]
            items.append(item)
    finally:
        t3c.SEED_ROOT = was_root
    if len(items) != per_domain:
        fails.append(f"{domain}: {len(items)} computed items, {per_domain} required")
    return items, log, fails


# ---------------------------------------------------------------------------
# Executed items (B6 = E1-E5)
# ---------------------------------------------------------------------------

def nonempty_lines(code: str) -> int:
    return sum(1 for line in code.splitlines() if line.strip())


def check_candidates(candidates: List[dict]) -> List[str]:
    """E1: ids, strata, code, subdomain. Three digits, continuing T3c's."""
    fails: List[str] = []
    seen: Set[str] = set()
    for c in candidates:
        cid, stratum = c.get("id"), c.get("stratum")
        if stratum not in STRATA:
            fails.append(f"{cid}: stratum must be one of {tuple(STRATA)}")
        elif not re.fullmatch(t3c.STRATUM_PREFIX[stratum] + r"\d{3}", str(cid)):
            fails.append(f"{cid}: a {stratum} candidate's id is "
                         f"{t3c.STRATUM_PREFIX[stratum]}nnn")
        if cid in seen:
            fails.append(f"{cid}: id used twice")
        seen.add(str(cid))
        if not str(c.get("code") or "").strip():
            fails.append(f"{cid}: no code")
        if not str(c.get("subdomain") or "").strip():
            fails.append(f"{cid}: no subdomain")
    return fails


def classify_all(loaded: Loaded) -> List[OrderedDict]:
    """E3: T3c's C6 filter, run over T3c's candidates and then this batch's, so
    the near-duplicate comparison sees every earlier candidate. E1's line range
    is a further mechanical reason."""
    rows = t3c.classify(list(loaded.t3c_candidates) + list(loaded.candidates))
    mine = {str(c["id"]) for c in loaded.candidates}
    out: List[OrderedDict] = []
    for r in rows:
        if r["id"] in mine and r["status"] == "pass":
            lo, hi = LINE_RANGE[r["stratum"]]
            n = nonempty_lines(r["code"])
            if not lo <= n <= hi:
                r = OrderedDict(r)
                r["status"], r["reason"] = "fail", (f"{n} non-empty lines "
                                                    f"(E1 allows {lo}-{hi})")
        out.append(r)
    return out


def sample(classified: List[OrderedDict], drawn: Set[str],
           strata: Dict[str, int] = STRATA) -> Tuple[Dict[str, List[str]], List[str]]:
    """E2 and E4: the pool is every passing candidate T3c did not draw into an
    item; within each stratum it is ranked by sha256 and the first n taken."""
    chosen: Dict[str, List[str]] = OrderedDict()
    fails: List[str] = []
    was_root, t3c.SEED_ROOT = t3c.SEED_ROOT, SEED_ROOT
    try:
        for stratum, n in strata.items():
            pool = [r["id"] for r in classified if r["stratum"] == stratum
                    and r["status"] == "pass" and r["id"] not in drawn]
            if len(pool) < n:
                fails.append(f"{stratum}: {len(pool)} candidates in the pool, {n} are "
                             f"needed - write more candidates (appended, never "
                             f"replacing a failed one)")
            ranked = sorted(pool, key=lambda cid: t3c.sample_rank(stratum, cid))[:n]
            chosen[stratum] = sorted(ranked)
    finally:
        t3c.SEED_ROOT = was_root
    return chosen, fails


def build_executed(loaded: Loaded) -> Tuple[List[OrderedDict], List[OrderedDict],
                                            Dict[str, List[str]], List[str]]:
    """B6: the sampled candidates as items, short first, qids continuing the
    3xxxx block (E5). The item assembly is T3c's C8; only the qid is shifted."""
    fails = check_candidates(loaded.candidates)
    classified = classify_all(loaded)
    chosen, more = sample(classified, loaded.t3c_drawn)
    fails += more
    items = t3c.executed_items(classified, chosen)
    base = loaded.next_exec
    for i, item in enumerate(items):
        item["qid"] = f"{techqa.PREFIX['programming']}_3{base + i + 1:04d}"
    repeats = [item["qid"] for item in items if item["question"] in loaded.seen]
    if repeats:
        fails.append(f"{len(repeats)} executed item(s) repeat a question already in the "
                     f"dataset: {' '.join(repeats[:4])}")
    return items, classified, chosen, fails


# ---------------------------------------------------------------------------
# Checks over the built items (L3-L5)
# ---------------------------------------------------------------------------

def item_problems(items: Sequence[dict], loaded: Loaded, kind: str,
                  per_domain: int = PER_DOMAIN) -> List[str]:
    out: List[str] = []
    for item in items:
        if not t3c.qid_ok(item):
            out.append(f"{item['qid']}: not a {item['source']['kind']} qid for "
                       f"{item['domain']}")
        if item["qid"] in loaded.reserved:
            out.append(f"{item['qid']}: already in the registry or reserved by T4c/T5d")
    qids = Counter(item["qid"] for item in items)
    for qid, n in qids.items():
        if n > 1:
            out.append(f"{qid}: built {n} times in this file")
    questions = Counter(item["question"] for item in items)
    repeats = sum(1 for n in questions.values() if n > 1)
    if repeats:
        out.append(f"{repeats} question(s) occur more than once in this file")
    if kind == "computed":
        tally = Counter(item["generator"]["template_id"] for item in items)
        for tid, n in tally.items():
            total = n + loaded.used.get(tid, 0)
            if total > CAP:
                out.append(f"{tid}: {total} items in the dataset, the cap is {CAP} (D9)")
    return out


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def report_plan(paths: Paths, loaded: Loaded, probe: bool = True) -> int:
    say("")
    say("  TEMPLATES AND CAPACITY (B1, D9)")
    say(f"    {'domain':12s} {'templates':>9} {'framed':>7} {'bare':>5} {'used':>5} "
        f"{'capacity':>9} {'quota':>6}")
    short: List[str] = []
    for domain in COMPUTED_DOMAINS:
        ts = loaded.templates[domain]
        framed = sum(1 for t in ts if t.frame)
        have = capacity(ts, loaded.used)
        used = sum(loaded.used.get(t.template_id, 0) for t in ts)
        say(f"    {domain:12s} {len(ts):9d} {framed:7d} {len(ts) - framed:5d} {used:5d} "
            f"{have:9d} {PER_DOMAIN:6d}" + ("   SHORT" if have < PER_DOMAIN else ""))
        if have < PER_DOMAIN:
            short.append(domain)
    say(f"    D41: a template with no frame article gives items with a null article "
        f"({sum(1 for d in COMPUTED_DOMAINS for t in loaded.templates[d] if not t.frame)} "
        f"templates, {CAP} items each)")
    say("")
    say("  QIDS (B5)")
    for domain in COMPUTED_DOMAINS:
        base = loaded.next_qid[domain]
        say(f"    {domain:12s} {techqa.PREFIX[domain]}_2{base + 1:04d} - "
            f"{techqa.PREFIX[domain]}_2{base + PER_DOMAIN:04d}")
    say(f"    programming  prog_3{loaded.next_exec + 1:04d} - "
        f"prog_3{loaded.next_exec + sum(STRATA.values()):04d}")
    if probe:
        say("")
        say("  PROBE: every dealt item instantiated in memory, nothing written")
        seen = set(loaded.seen)
        was_root, t3c.SEED_ROOT = t3c.SEED_ROOT, SEED_ROOT
        bad: List[str] = []
        try:
            for domain in COMPUTED_DOMAINS:
                made = 0
                for t, j in deal(loaded.templates[domain], loaded.used, PER_DOMAIN):
                    art = (loaded.articles.get((domain, t.frame[1])) if t.frame
                           else NULL_ARTICLE)
                    if art is None:
                        bad.append(f"{t.template_id}: no article at rank {t.frame[1]}")
                        continue
                    try:
                        item, _ = t3c.computed_item(0, t, j, art, seen)
                        made += 1
                    except (t3c.Stop, RuntimeError) as exc:
                        bad.append(f"{t.template_id} item {j}: {scrub(str(exc))}")
                say(f"    {domain:12s} {made:3d} of {PER_DOMAIN} instantiated")
        finally:
            t3c.SEED_ROOT = was_root
        for line in bad[:10]:
            say(f"    FAIL {line}")
        if not bad:
            say("    no template failed to draw, and no draw repeated a question")
    say("")
    say("  NEXT")
    if short:
        say(f"    {', '.join(short)}: capacity is short of the quota - more templates")
    else:
        for domain in COMPUTED_DOMAINS:
            say(f"    python scripts\\stepT7d_build_computed_executed.py --build "
                f"--domain {domain}")
        say("    python scripts\\stepT7d_build_computed_executed.py --build --executed")
    say("=" * 78)
    say("  RESULT: " + ("CAPACITY SHORT" if short else "READY"))
    say("=" * 78)
    save_report(paths.report("plan"))
    return 1 if short else 0


def report_computed(domain: str, items: Sequence[dict], log: Sequence[str],
                    loaded: Loaded) -> None:
    say("")
    say("  COMPUTED ITEMS (B1-B5, C4)")
    say(f"    items            {len(items)} (quota {PER_DOMAIN})")
    tally = Counter(item["generator"]["template_id"] for item in items)
    say(f"    templates used   {len(tally)} of {len(loaded.templates[domain])}")
    say(f"    items/template   " + ", ".join(
        f"{n} template(s) x {k}" for k, n in sorted(Counter(tally.values()).items())))
    bare = sum(1 for item in items if item["source"]["url"] is None)
    say(f"    null article     {bare} item(s) (D41)")
    draws = [item["checks"]["accepted_draw"] for item in items]
    draws_sorted = sorted(draws)
    say(f"    accepted draw    median {draws_sorted[len(draws) // 2]}, "
        f"max {max(draws)}")
    say(f"    retries on a repeated question  {len(log)}")
    subs = Counter(item["subdomain"] for item in items)
    say(f"    subdomains       {len(subs)}")
    decs = Counter(len(str(item['numeric_value']).split('.')[-1])
                   if isinstance(item["numeric_value"], float) else 0 for item in items)
    say(f"    answer kinds     {sum(1 for i in items if isinstance(i['numeric_value'], int))}"
        f" whole, {sum(1 for i in items if isinstance(i['numeric_value'], float))} decimal")
    say(f"    qids             {items[0]['qid']} - {items[-1]['qid']}")


def report_executed(items: Sequence[dict], classified: Sequence[dict],
                    chosen: Dict[str, List[str]], loaded: Loaded) -> None:
    mine = {str(c["id"]) for c in loaded.candidates}
    new = [r for r in classified if r["id"] in mine]
    say("")
    say("  EXECUTED ITEMS (B6 = E1-E5, C6-C9)")
    say(f"    candidates       {len(new)} new "
        f"({sum(1 for r in new if r['stratum'] == 'short')} short, "
        f"{sum(1 for r in new if r['stratum'] == 'function')} function)")
    fails = [r for r in new if r["status"] == "fail"]
    say(f"    filter           {len(new) - len(fails)} pass, {len(fails)} fail")
    for reason, n in Counter(r["reason"].split("(")[0].strip() for r in fails).most_common():
        say(f"      {n:3d}  {reason}")
    for stratum, picks in chosen.items():
        pool = [r for r in classified if r["stratum"] == stratum
                and r["status"] == "pass" and r["id"] not in loaded.t3c_drawn]
        carried = sum(1 for cid in picks if cid not in mine)
        say(f"    {stratum:9s}      pool {len(pool)}, drawn {len(picks)}, "
            f"{carried} carried from T3c's undrawn candidates")
    say(f"    subdomains       {len(set(item['subdomain'] for item in items))}")
    golds = Counter(item["gold_answers"][0] for item in items)
    say(f"    repeated answers {sum(1 for n in golds.values() if n > 1)} answer(s) "
        f"occur more than once (a warning, not a failure)")
    say(f"    qids             {items[0]['qid']} - {items[-1]['qid']}")


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def write_items(path: Path, items: Sequence[dict], registry_path: Path,
                registry: Dict[str, dict]) -> Tuple[str, str]:
    """B7: write once. Returns (status, sha256)."""
    data = t3c.items_bytes(items)
    digest = t3c.sha256_bytes(data)
    if path.is_file():
        if path.read_bytes() != data:
            raise Stop(f"{path.name} exists with other content: an input changed")
        return "unchanged", digest
    path.parent.mkdir(parents=True, exist_ok=True)
    t3c.write_atomic(path, data)
    was_batch, t3c.BATCH = t3c.BATCH, BATCH
    try:
        rows = t3c.registry_rows(items, registry, datetime.now().strftime("%Y-%m-%d"))
    finally:
        t3c.BATCH = was_batch
    t3c.write_atomic(registry_path, t3c.jsonl_bytes(rows))
    return "written", digest


def run_plan(paths: Optional[Paths] = None, probe: bool = True) -> int:
    paths = paths or Paths()
    banner("plan: capacity, the deal and a probe")
    try:
        mine = [paths.computed(d) for d in COMPUTED_DOMAINS] + [paths.executed]
        built = [p.name for p in mine if p.is_file()]
        loaded = load(paths, want_candidates=paths.snippets.is_file(), exclude=mine)
        say(f"  templates : {len(tt.REGISTRY)} registered")
        say(f"  registry  : {len(loaded.registry)} qids, {len(loaded.reserved)} reserved "
            f"with T4c's and T5d's")
        say(f"  items     : {len(loaded.seen)} questions already in the dataset")
        say(f"  built     : {len(built)} of {len(mine)} output files exist already"
            + (f" ({', '.join(built)})" if built else ""))
        bad = check_templates(loaded) + check_frames(paths, loaded, COMPUTED_DOMAINS)
        if loaded.candidates:
            bad += check_candidates(loaded.candidates)
        for line in bad:
            say(f"  FAIL {line}")
        if bad:
            say("=" * 78)
            say("  RESULT: LOCK FAILED")
            say("=" * 78)
            save_report(paths.report("plan"))
            return 1
        return report_plan(paths, loaded, probe)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        save_report(paths.report("plan"))
        return 2


def run_build_domain(domain: str, paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    banner(f"build {domain}'s computed items")
    try:
        if domain not in COMPUTED_DOMAINS:
            raise Stop(f"{domain} has no computed items; the five are "
                       f"{', '.join(COMPUTED_DOMAINS)}")
        loaded = load(paths, domains=(domain,), exclude=paths.computed(domain))
        say(f"  templates : {len(loaded.templates[domain])} for {domain}, "
            f"capacity {capacity(loaded.templates[domain], loaded.used)}")
        say(f"  registry  : {len(loaded.registry)} qids, {len(loaded.reserved)} reserved")
        bad = check_templates(loaded, (domain,)) + check_frames(paths, loaded, (domain,))
        items, log, fails = ([], [], []) if bad else build_computed(domain, loaded)
        if items:
            fails += item_problems(items, loaded, "computed")
            report_computed(domain, items, log, loaded)
        for line in bad + fails:
            say(f"  FAIL {line}")
        if bad or fails:
            say("")
            say("  NOTHING WAS WRITTEN. Send this report to Claude.")
            say("=" * 78)
            say("  RESULT: LOCK FAILED")
            say("=" * 78)
            save_report(paths.report(f"build_{domain}"))
            return 1
        status, digest = write_items(paths.computed(domain), items, paths.registry,
                                     loaded.registry)
        say("")
        say(f"  FILE  {paths.computed(domain).name}  sha256 {digest}  ({status})")
        say(f"        qid registry now holds "
            f"{len(t3c.load_registry(paths.registry))} qids")
        say("")
        say("  NEXT")
        left = [d for d in COMPUTED_DOMAINS if not paths.computed(d).is_file()]
        if left:
            say(f"    python scripts\\stepT7d_build_computed_executed.py --build "
                f"--domain {left[0]}")
        elif not paths.executed.is_file():
            say("    python scripts\\stepT7d_build_computed_executed.py --build --executed")
        else:
            say("    T4 runs again over every new file together with T5d's fixed items.")
        say("=" * 78)
        say("  RESULT: BUILT")
        say("=" * 78)
        save_report(paths.report(f"build_{domain}"))
        return 0
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        save_report(paths.report(f"build_{domain}"))
        return 2


def run_build_executed(paths: Optional[Paths] = None) -> int:
    paths = paths or Paths()
    banner("build programming's executed items")
    try:
        loaded = load(paths, want_candidates=True, exclude=paths.executed)
        say(f"  candidates: {paths.snippets.name}  {file_sha(paths.snippets)[:16]}...  "
            f"({len(loaded.candidates)} lines)")
        say(f"  T3c's     : {len(loaded.t3c_candidates)} candidates, "
            f"{len(loaded.t3c_drawn)} of them already items")
        say(f"  registry  : {len(loaded.registry)} qids, {len(loaded.reserved)} reserved")
        items, classified, chosen, fails = build_executed(loaded)
        if items:
            fails += item_problems(items, loaded, "executed")
            report_executed(items, classified, chosen, loaded)
        for line in fails:
            say(f"  FAIL {scrub(line)}")
        if fails:
            say("")
            say("  NOTHING WAS WRITTEN. Send this report to Claude.")
            say("=" * 78)
            say("  RESULT: LOCK FAILED")
            say("=" * 78)
            save_report(paths.report("build_executed"))
            return 1
        status, digest = write_items(paths.executed, items, paths.registry, loaded.registry)
        say("")
        say(f"  FILE  {paths.executed.name}  sha256 {digest}  ({status})")
        say(f"        qid registry now holds "
            f"{len(t3c.load_registry(paths.registry))} qids")
        say("")
        say("  NEXT")
        say("    T4 runs again over every new file together with T5d's fixed items,")
        say("    and then T5 round 2 samples 325 of the new items.")
        say("=" * 78)
        say("  RESULT: BUILT")
        say("=" * 78)
        save_report(paths.report("build_executed"))
        return 0
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        save_report(paths.report("build_executed"))
        return 2


# ===========================================================================
# Tests
# ===========================================================================

def _tree(tmp: Path) -> Paths:
    paths = Paths(techqa_dir=tmp / "techqa", out_dir=tmp / "outputs")
    paths.drafts.mkdir(parents=True, exist_ok=True)
    (paths.techqa_dir / "checks").mkdir(parents=True, exist_ok=True)
    return paths


def _write(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


class Tests(unittest.TestCase):
    """A temporary tree with two domains of two templates each."""

    def setUp(self):
        _echo[0] = False
        _lines.clear()
        self.addCleanup(lambda: _echo.__setitem__(0, True))

    def test_capacity_and_cap(self):
        ts = [t for t in tt.REGISTRY.values() if t.domain == "physics"][:4]
        used = Counter({ts[0].template_id: 3, ts[1].template_id: 1})
        self.assertEqual(capacity(ts, used), 0 + 2 + 3 + 3)
        dealt = deal(ts, used, 5)
        self.assertEqual(len(dealt), 5)
        self.assertNotIn(ts[0].template_id, [t.template_id for t, _ in dealt])
        counts = Counter(t.template_id for t, _ in dealt)
        self.assertTrue(all(n + used.get(tid, 0) <= CAP for tid, n in counts.items()))
        self.assertEqual([j for _, j in dealt][:3], [0, 0, 0])

    def test_deal_is_round_robin_then_second_pass(self):
        ts = [t for t in tt.REGISTRY.values() if t.domain == "maths"][:3]
        dealt = deal(ts, Counter(), 5)
        self.assertEqual([t.template_id for t, _ in dealt][:3],
                         [t.template_id for t in ts])
        self.assertEqual([j for _, j in dealt], [0, 0, 0, 1, 1])

    def test_seed_root_is_this_batch(self):
        was, t3c.SEED_ROOT = t3c.SEED_ROOT, SEED_ROOT
        try:
            self.assertEqual(t3c.seed_key("x.v1", 2), f"techqa-T7:{POOL_SEED}:x.v1:2")
            self.assertEqual(t3c.seed_key("x.v1", 2, 1), f"techqa-T7:{POOL_SEED}:x.v1:2:r1")
        finally:
            t3c.SEED_ROOT = was
        self.assertTrue(t3c.SEED_ROOT.startswith("techqa-T3c:"))

    def test_line_rule_and_ids(self):
        self.assertEqual(nonempty_lines("a\n\nb\n"), 2)
        self.assertEqual(check_candidates([{"id": "S036", "stratum": "short",
                                            "code": "print(1)", "subdomain": "x"}]), [])
        bad = check_candidates([{"id": "S36", "stratum": "short", "code": "print(1)",
                                 "subdomain": "x"}])
        self.assertTrue(any("Snnn" in m for m in bad))

    def test_build_two_domains_and_write_once(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = _tree(Path(tmp))
            domain = "physics"
            ts = [t for t in tt.REGISTRY.values() if t.domain == domain]
            _write(paths.registry, [
                {"format": "techqa-qid/1", "qid": "phy_20001", "kind": "computed",
                 "batch": "t3-batch1", "question_sha256": "x", "gold_sha256": "y",
                 "first_built": "2026-10-01"}])
            art = {"domain": domain, "rank": 0, "kind": "article", "url": "u",
                   "revision": 1, "retrieved": "2026-10-01", "title": "t"}
            _write(paths.t3b_packet, [{"kind": "header", "format": "x"}] + [
                dict(art, rank=r) for r in range(0, 180)])
            _write(paths.t3c_items, [{
                "qid": "phy_20001", "domain": domain, "subdomain": "s",
                "question": "an earlier question", "gold_answers": ["1"],
                "answer_type": "number", "numeric_value": 1, "unit": "", "tolerance": 0.5,
                "source": {"kind": "computed", "title": "t", "url": "u", "license": "l",
                           "passage": None, "revision": 1, "accessed": "2026-10-01"},
                "generator": {"method": "template", "template_id": ts[0].template_id,
                              "seed": 1, "params": {}},
                "checks": {}, "verified_by_human": None}])
            frame = [{"kind": "header", "format": FRAME_FORMAT,
                      "resumes_after": {domain: 179}, "domains": [domain]}]
            _write(paths.frame(domain), frame)
            loaded = load(paths, domains=(domain,))
            self.assertEqual(loaded.next_qid[domain], 1)
            self.assertEqual(loaded.used[ts[0].template_id], 1)
            items, log, fails = build_computed(domain, loaded, per_domain=7)
            self.assertEqual(fails, [])
            self.assertEqual(len(items), 7)
            self.assertEqual(items[0]["qid"], "phy_20002")
            self.assertEqual(items[-1]["qid"], "phy_20008")
            self.assertEqual(item_problems(items, loaded, "computed", 7), [])
            self.assertNotIn("an earlier question", [i["question"] for i in items])
            status, digest = write_items(paths.computed(domain), items, paths.registry,
                                         loaded.registry)
            self.assertEqual(status, "written")
            again, _ = write_items(paths.computed(domain), items, paths.registry,
                                   loaded.registry)
            self.assertEqual(again, "unchanged")
            with self.assertRaises(Stop):
                write_items(paths.computed(domain), items[:-1], paths.registry,
                            loaded.registry)
            self.assertEqual(len(t3c.load_registry(paths.registry)), 8)

    def test_capacity_short_stops(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = _tree(Path(tmp))
            domain = "cs"
            ts = [t for t in tt.REGISTRY.values() if t.domain == domain]
            _write(paths.registry, [])
            _write(paths.t3b_packet, [{"kind": "header"}])
            _write(paths.t3c_items, [{
                "qid": "cs_20001", "domain": domain, "subdomain": "s", "question": "q",
                "gold_answers": ["1"], "answer_type": "number", "numeric_value": 1,
                "unit": "", "tolerance": 0.5,
                "source": {"kind": "computed", "title": "t", "url": None,
                           "license": "l", "passage": None, "revision": None,
                           "accessed": None},
                "generator": {"method": "template", "template_id": t.template_id,
                              "seed": 1, "params": {}},
                "checks": {}, "verified_by_human": None}
                for t in ts for _ in range(CAP)])
            loaded = load(paths, domains=(domain,))
            with self.assertRaises(Stop) as caught:
                build_computed(domain, loaded, per_domain=1)
            self.assertIn("draft more templates", str(caught.exception))

    def test_null_article_for_a_bare_template(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = _tree(Path(tmp))
            domain = "chemistry"
            bare = [t for t in tt.REGISTRY.values() if t.domain == domain and not t.frame]
            self.assertTrue(bare, "every domain has T1-era templates with no frame")
            _write(paths.registry, [])
            _write(paths.t3b_packet, [{"kind": "header"}])
            _write(paths.t3c_items, [{
                "qid": "chem_20001", "domain": domain, "subdomain": "s", "question": "q",
                "gold_answers": ["1"], "answer_type": "number", "numeric_value": 1,
                "unit": "", "tolerance": 0.5,
                "source": {"kind": "computed", "title": "t", "url": None, "license": "l",
                           "passage": None, "revision": None, "accessed": None},
                "generator": {"method": "template", "template_id": t.template_id,
                              "seed": 1, "params": {}},
                "checks": {}, "verified_by_human": None}
                for t in tt.REGISTRY.values()
                if t.domain == domain and t.frame for _ in range(CAP)])
            loaded = load(paths, domains=(domain,))
            items, _, fails = build_computed(domain, loaded, per_domain=2)
            self.assertEqual(fails, [])
            self.assertTrue(all(i["source"]["url"] is None for i in items))
            self.assertTrue(all(i["source"]["title"].startswith("TechQA template")
                                for i in items))

    def test_frame_log_checks(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = _tree(Path(tmp))
            domain = "maths"
            framed = [t for t in tt.REGISTRY.values() if t.domain == domain and t.frame]
            t = max(framed, key=lambda x: x.frame[1])
            _write(paths.frame(domain), [
                {"kind": "header", "format": FRAME_FORMAT,
                 "resumes_after": {domain: t.frame[1] - 1}, "domains": [domain]},
                {"domain": domain, "rank": t.frame[1] + 5, "status": "template",
                 "template_id": t.template_id, "note": "n"}])
            loaded = Loaded(registry={}, reserved=set(), templates={domain: framed},
                            used=Counter(), seen=set(), articles={}, next_qid={domain: 0},
                            next_exec=0)
            fails = check_frames(paths, loaded, (domain,))
            self.assertTrue(any("frames rank" in m for m in fails))

    def test_executed_sample_is_deterministic_and_shifts_qids(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = _tree(Path(tmp))
            cands = [{"id": f"S{36 + i:03d}", "stratum": "short", "subdomain": "x",
                      "code": f"print({1000 + i} * 7)"} for i in range(6)]
            _write(paths.snippets, [{"kind": "header", "format": SNIPPETS_FORMAT}] + cands)
            _write(paths.t3c_snippets, [{"kind": "header",
                                         "format": t3c.SNIPPETS_FORMAT}])
            _write(paths.registry, [
                {"format": "techqa-qid/1", "qid": "prog_30035", "kind": "executed",
                 "batch": "t3-batch1", "question_sha256": "x", "gold_sha256": "y",
                 "first_built": "2026-10-01"}])
            _write(paths.t3b_packet, [{"kind": "header"}])
            _write(paths.t3c_items, [{
                "qid": "prog_30035", "domain": "programming", "subdomain": "s",
                "question": "q", "gold_answers": ["1"], "answer_type": "code_output",
                "numeric_value": None, "unit": None, "tolerance": None,
                "source": {"kind": "executed", "title": "TechQA snippet S01", "url": None,
                           "license": "l", "passage": None, "revision": None,
                           "accessed": None},
                "generator": {"method": "python-exec", "template_id": None, "seed": None,
                              "params": {"hash_seeds": [0, 1], "candidate": "S01",
                                         "stratum": "short"}},
                "checks": {}, "verified_by_human": None}])
            loaded = load(paths, want_candidates=True)
            self.assertEqual(loaded.next_exec, 35)
            self.assertEqual(loaded.t3c_drawn, {"S01"})
            chosen, fails = sample(classify_all(loaded), loaded.t3c_drawn,
                                   {"short": 3})
            self.assertEqual(fails, [])
            self.assertEqual(len(chosen["short"]), 3)
            again, _ = sample(classify_all(loaded), loaded.t3c_drawn, {"short": 3})
            self.assertEqual(chosen, again)
            items = t3c.executed_items(classify_all(loaded), chosen)
            for i, item in enumerate(items):
                item["qid"] = f"prog_3{36 + i:04d}"
            self.assertEqual(items[0]["qid"], "prog_30036")
            self.assertEqual(item_problems(items, loaded, "executed"), [])

    def test_pool_excludes_candidates_t3c_drew(self):
        rows = [OrderedDict([("id", "S036"), ("stratum", "short"), ("subdomain", "x"),
                             ("code", "print(1)"), ("question", "q1"),
                             ("output", "123"), ("status", "pass"), ("reason", "")]),
                OrderedDict([("id", "S02"), ("stratum", "short"), ("subdomain", "x"),
                             ("code", "print(2)"), ("question", "q2"),
                             ("output", "456"), ("status", "pass"), ("reason", "")])]
        chosen, fails = sample(rows, {"S02"}, {"short": 1})
        self.assertEqual(chosen["short"], ["S036"])
        self.assertEqual(fails, [])
        _, short = sample(rows, {"S02"}, {"short": 2})
        self.assertTrue(any("in the pool" in m for m in short))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--plan", action="store_true",
                      help="read-only: capacity, the deal and a probe")
    mode.add_argument("--build", action="store_true", help="build one file")
    ap.add_argument("--domain", default=None, help="the computed domain to build")
    ap.add_argument("--executed", action="store_true",
                    help="with --build: programming's executed items")
    ap.add_argument("--no-probe", action="store_true",
                    help="with --plan: skip the instantiation probe")
    args = ap.parse_args()
    if args.test:
        sys.exit(0 if unittest.main(argv=[sys.argv[0], "-v"], exit=False
                                    ).result.wasSuccessful() else 1)
    if args.plan:
        sys.exit(run_plan(probe=not args.no_probe))
    if args.executed:
        sys.exit(run_build_executed())
    if not args.domain:
        ap.error("--build needs --domain <d> or --executed")
    sys.exit(run_build_domain(args.domain))


if __name__ == "__main__":
    main()
