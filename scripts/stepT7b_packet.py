r"""
Phase T, step T7b: the drafting packet for v1.0's new articles (D38)
====================================================================

T7a extends the pool from 360 articles to 1,356 (D38). Every article beyond
T2b's 360 is new: no grounded item has been drafted from it, and T3c's template
walk has not seen it. This step hands those articles to Claude in the packet
format T3b-1 already defined, one domain at a time, so that

  * grounded items can be drafted from them (T3b's rules G2, G3), and
  * the computed-template walk can resume on their topics (T3c's rules C1-C4).

Both uses read the same packet, exactly as they did at T3: `t3b_packet.jsonl`
served T3b and was pinned by name in `t3c_frame.jsonl`'s header.

Why a new script
----------------
Old step scripts are not edited, and T3b's packet is written once, for T3's
360 articles. This script **imports** `scripts\stepT3b_grounded.py` and calls
that file's own `packet_entry`, so every rule about lead sentences, candidate
sentences, the referring-word rule, the definition/fact alternation and the
candidate seed is T3b's, not a second implementation. It refuses to start if
that file's code digest is not the pinned one.

Each packet line is a pure function of the article and its **rank**: the type
is `TYPES[rank % 2]` and the candidate shuffle is seeded with
`"techqa-T3b:<seed>:<domain>:<rank>"`. Nothing in a line depends on how many
articles the pool holds, so a line built here is identical to the line a full
rebuild would produce for that rank. `position` keeps counting from the whole
domain, so the packets of one domain are a partition of its articles.

What is "new"
-------------
An article is new when its rank is not in `pool_t2.json`, the copy of the pool
T2b wrote that T7a keeps. That is exact, and it does not depend on a rank
threshold or on counting.

Modes
-----
    --test                        regression tests; a temporary tree, no network
    --plan                        read-only: the batches, their sizes, nothing written
    --packet --domain <d>         write that domain's packet of new articles
              [--from N] [--to N] optional rank window inside the new articles

Files
-----
    in   data\techqa\sources\pool.json, pool.sha256, pool_t2.json, articles\
         data\techqa\sources\t7a_extend.json                        (T7a ran)
         data\techqa\checks\d11\d11_reference.json                  (D11 target)
    out  data\techqa\drafts\t7b_packet_<domain>.jsonl               (or _r<a>-r<b>)
         outputs\stepT7a... no: outputs\stepT7b_<mode>.txt

A6: the report prints counts and medians. It prints one example article, as
T3b's own packet report does, so that the drafter's view can be checked; pass
`--no-example` to leave even that out.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import unittest
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from src import config                                                  # noqa: E402
from src import techqa                                                  # noqa: E402

t3b = importlib.import_module("stepT3b_grounded")

# ---------------------------------------------------------------------------
# Pins
# ---------------------------------------------------------------------------

# sha256 of scripts/stepT3b_grounded.py with CRLF turned into LF and trailing
# newlines removed: the packet rules this step reuses.
T3B_CODE_SHA256 = "1514c58ead4741030153146693abb5275ebafef5e0b2b13b829d65198c3115b1"

# pool_t2.json: the pool T2b wrote, which defines which ranks are old.
POOL_T2_SHA256 = "ca842a53da1f6391d75777999c49f3c19f60d6247e53a8c969f48ad09edea2d7"

# D38's article count per domain, as T7a fetched them.
TARGETS = {"physics": 179, "chemistry": 179, "biology": 352, "engineering": 179,
           "cs": 179, "programming": 109, "maths": 179}

PACKET_FORMAT = "techqa-t7b-packet/1"
BATCH = "t7-batch1"
T7A_FORMAT = "techqa-t7a-extend/1"
PREREG = "claude/stepT7-composition.md"
DECISION = "D38, D39 (Ankur, 2026-11-12); packet rules G2, G3 of T3b-1"

# The order Claude drafts in (stepT7-composition.md section 4): the template
# domains first, cheapest first, then the two grounded-only domains.
DRAFT_ORDER = ("engineering", "physics", "maths", "chemistry", "cs", "biology",
               "programming")

_lines: List[str] = []
_echo = [True]


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(what: str) -> None:
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T7b: {what}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        + f"   python {sys.version.split()[0]}")
    say("=" * 78)


class Stop(RuntimeError):
    """A refusal: nothing was written."""


@dataclass(frozen=True)
class Paths:
    techqa_dir: Path = techqa.TECHQA_DIR
    out_dir: Path = config.OUT_DIR

    @property
    def sources(self) -> Path:
        return self.techqa_dir / "sources"

    @property
    def pool(self) -> Path:
        return self.sources / "pool.json"

    @property
    def pool_t2(self) -> Path:
        return self.sources / "pool_t2.json"

    @property
    def manifest(self) -> Path:
        return self.sources / "pool.sha256"

    @property
    def articles(self) -> Path:
        return self.sources / "articles"

    @property
    def extend_record(self) -> Path:
        return self.sources / "t7a_extend.json"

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
    def batch(self) -> Path:
        return self.drafts / "t4_batch1.jsonl"

    def built(self) -> List[Path]:
        """Items this step's own builds have already written."""
        return sorted(self.drafts.glob("t7c_grounded_*.jsonl"))

    def packet(self, domain: str, window: Optional[Tuple[int, int]] = None,
               spare: bool = False) -> Path:
        if spare:
            return self.drafts / f"t7b_packet_{domain}_spare.jsonl"
        if window is None:
            return self.drafts / f"t7b_packet_{domain}.jsonl"
        return self.drafts / f"t7b_packet_{domain}_r{window[0]:04d}-r{window[1]:04d}.jsonl"

    def report(self, mode: str) -> Path:
        return self.out_dir / f"stepT7b_{mode}.txt"


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")
                          .rstrip(b"\n")).hexdigest()


# ---------------------------------------------------------------------------
# Which articles are new
# ---------------------------------------------------------------------------

@dataclass
class State:
    pool: dict
    pool_t2: dict
    target: dict                  # the D11 target, from T3a's reference
    pool_sha: str
    d11_sha: str
    old_ranks: Dict[str, set]          # every rank T2b decided, collected or skipped
    old_collected: Dict[str, int]      # of those, the ones that became an article
    spare: Dict[str, List[dict]]       # old articles that still have no grounded item
    new: Dict[str, List[dict]]    # domain -> its new collected entries, in rank order
    position: Dict[Tuple[str, int], int]


def load_state(paths: Paths, pins: Dict[str, Optional[str]] = None,
               require_extend: bool = True) -> State:
    pins = pins or {"t3b_code": T3B_CODE_SHA256, "pool_t2": POOL_T2_SHA256}
    t3b_file = Path(t3b.__file__)
    got = code_digest(t3b_file)
    if pins["t3b_code"] and got != pins["t3b_code"]:
        raise Stop(f"{t3b_file.name} has code digest {got[:16]}..., pinned "
                   f"{pins['t3b_code'][:16]}...: the packet rules this step reuses are "
                   f"not the audited ones")
    if require_extend:
        if not paths.extend_record.is_file():
            raise Stop(f"{paths.extend_record.name} is missing: run T7a --extend first, "
                       f"because the new articles do not exist yet")
        rec = json.loads(paths.extend_record.read_text(encoding="utf-8"))
        if rec.get("format") != T7A_FORMAT:
            raise Stop(f"{paths.extend_record.name} is not a {T7A_FORMAT} file")
        if rec.get("stopped"):
            raise Stop(f"T7a stopped before it finished ({rec['stopped']}): run T7a "
                       f"--extend again until it reports EXTENDED")
    if not paths.pool_t2.is_file():
        raise Stop(f"{paths.pool_t2.name} is missing: T7a keeps T2b's pool there, and it "
                   f"is what says which ranks are old")
    if pins["pool_t2"] and file_sha(paths.pool_t2) != pins["pool_t2"]:
        raise Stop(f"{paths.pool_t2.name} is not the pool T2b wrote")
    fails = t3b.verify_manifest(paths.manifest, REPO_ROOT)
    if fails:
        raise Stop("an input changed since the manifest was written: "
                   + "; ".join(fails[:4]))
    pool = t3b.load_pool(paths)
    pool_t2 = json.loads(paths.pool_t2.read_text(encoding="utf-8"))
    target = t3b.load_target(paths)
    old_ranks = {d: {e["rank"] for e in info["entries"]}
                 for d, info in pool_t2["domains"].items()}
    # a rank T2b skipped has no article, so it was never drafted from; it is still
    # an old rank, because the collector keeps that decision and never refetches it.
    old_collected = {d: sum(e["status"] == "collected" for e in info["entries"])
                     for d, info in pool_t2["domains"].items()}
    # Which old ranks already carry a grounded item. An article collected at T2b
    # that T3b never drafted from has no item, and D38's count needs it: T3b's
    # quota used 35 of each domain's 45 (70 of biology's 90), and T4c dropped one
    # biology item without replacing it, so 81 articles are waiting.
    with_item: Dict[str, set] = {d: set() for d in techqa.DOMAINS}
    for path in [paths.batch] + paths.built():
        if not path.is_file():
            continue
        for row in read_jsonl(path):
            if row.get("qid") and (row.get("source") or {}).get("kind") == "grounded":
                rank = ((row.get("generator") or {}).get("params") or {}).get("rank")
                if rank is not None:
                    with_item[row["domain"]].add(rank)
    new: Dict[str, List[dict]] = {}
    spare: Dict[str, List[dict]] = {}
    position: Dict[Tuple[str, int], int] = {}
    for d in techqa.DOMAINS:
        every = t3b.collected(pool, d)
        for pos, e in enumerate(every):
            position[(d, e["rank"])] = pos
        new[d] = [e for e in every if e["rank"] not in old_ranks.get(d, set())]
        spare[d] = [e for e in every if e["rank"] in old_ranks.get(d, set())
                    and e["rank"] not in with_item[d]]
    return State(pool=pool, pool_t2=pool_t2, target=target,
                 pool_sha=file_sha(paths.pool), d11_sha=file_sha(paths.d11),
                 old_ranks=old_ranks, old_collected=old_collected, new=new,
                 spare=spare, position=position)


def window_of(entries: Sequence[dict], first: Optional[int],
              last: Optional[int]) -> List[dict]:
    """The new entries whose rank lies in [first, last]; both ends optional."""
    out = [e for e in entries
           if (first is None or e["rank"] >= first) and (last is None or e["rank"] <= last)]
    return out


# ---------------------------------------------------------------------------
# The packet
# ---------------------------------------------------------------------------

def header(st: State, domain: str, entries: Sequence[dict],
           window: Optional[Tuple[int, int]], spare: bool = False) -> dict:
    return {
        "kind": "header", "format": PACKET_FORMAT, "batch": BATCH, "prereg": PREREG,
        "decision": DECISION, "domain": domain, "pool": "spare" if spare else "new",
        "pool_sha256": st.pool_sha, "pool_seed": st.pool["seed"],
        "pool_t2_sha256": POOL_T2_SHA256,
        "d11_reference_sha256": st.d11_sha, "d11_target": st.target,
        "articles": len(entries),
        "ranks": [entries[0]["rank"], entries[-1]["rank"]] if entries else [],
        "window": list(window) if window else None,
        "domain_target": TARGETS.get(domain),
        "already_drafted": st.old_collected.get(domain, 0),
        "rules": {"lead_sentences": t3b.LEAD_SENTENCES,
                  "candidates": t3b.N_CANDIDATES,
                  "words": [t3b.MIN_WORDS, t3b.MAX_WORDS],
                  "types": list(t3b.TYPES)},
        "note": ("Every article here still has no grounded item. The 'new' pool is "
                 "what T7a fetched (its rank is not in pool_t2.json); the 'spare' pool "
                 "is what T2b collected and T3b's quota of 35 per domain never reached, "
                 "plus the one biology article whose item T4c dropped. Lines are built "
                 "by T3b-1's own packet_entry; a line is a pure function of the article "
                 "and its rank"),
    }


def build(st: State, paths: Paths, domain: str,
          window: Optional[Tuple[int, int]] = None, spare: bool = False) -> List[dict]:
    pool = st.spare[domain] if spare else st.new[domain]
    entries = window_of(pool, *(window or (None, None)))
    if not entries:
        raise Stop(f"{domain}: no {'spare' if spare else 'new'} article in that range "
                   f"({len(pool)} in all)")
    lines: List[dict] = [header(st, domain, entries, window, spare)]
    for e in entries:
        path = paths.articles / e["file"]
        raw = path.read_bytes()
        if t3b.sha256_bytes(raw) != e["sha256"]:
            raise Stop(f"{e['file']} changed since it was collected (sha256); the pool "
                       f"is not intact")
        lines.append(t3b.packet_entry(domain, st.position[(domain, e["rank"])], e,
                                      json.loads(raw.decode("utf-8")), e["sha256"],
                                      st.pool["seed"]))
    return lines


def report_rows(st: State) -> List[dict]:
    rows = []
    for d in DRAFT_ORDER:
        done = st.old_collected.get(d, 0)
        rows.append({"domain": d, "new": len(st.new[d]), "old": done,
                     "spare": len(st.spare[d]),
                     "skipped": len(st.old_ranks.get(d, set())) - done,
                     "target": TARGETS.get(d),
                     "written": None})
    return rows


def report_plan(st: State, paths: Paths) -> None:
    say("")
    say("  ARTICLES WITH NO GROUNDED ITEM YET, BY DOMAIN")
    say("    order  domain        target  items now   new  spare  to draft   "
        "packet: new/spare")
    for n, row in enumerate(report_rows(st), 1):
        d = row["domain"]
        now = row["target"] - row["new"] - row["spare"]
        state = ("yes" if paths.packet(d).is_file() else "-").rjust(8) + \
                ("  " + ("yes" if paths.packet(d, spare=True).is_file() else "-"))
        say(f"    {n:>5}  {d:<12} {str(row['target']):>6} {now:>10} {row['new']:>5} "
            f"{row['spare']:>6} {row['new'] + row['spare']:>9}   {state}")
    total_new = sum(len(v) for v in st.new.values())
    total_spare = sum(len(v) for v in st.spare.values())
    say(f"           {'total':<12} {sum(TARGETS.values()):>6} "
        f"{sum(TARGETS.values()) - total_new - total_spare:>10} {total_new:>5} "
        f"{total_spare:>6} {total_new + total_spare:>9}")
    if total_spare:
        say("")
        say("    'spare' is what T2b collected and T3b's quota never reached (it used 35")
        say("    of each domain's 45, 70 of biology's 90), plus the one biology article")
        say("    whose item T4c dropped. Those articles need items too, or D38's counts")
        say("    cannot be met from this pool. --packet --domain <d> --spare packs them.")
    skipped = {r["domain"]: r["skipped"] for r in report_rows(st) if r["skipped"]}
    if skipped:
        say("")
        say("    'from T2b' counts the articles T2b collected. It also decided, and so "
            "this step")
        say("    leaves out, ranks it skipped: "
            + ", ".join(f"{d} {n}" for d, n in sorted(skipped.items()))
            + ". A skipped rank has no article.")
    say("")
    say("  The template walk (161 templates) reads the same packets: engineering,")
    say("  physics, mathematics, chemistry and computer science. Biology and")
    say("  programming have grounded items only.")


def report_packet(lines: List[dict], example: bool) -> None:
    head = lines[0]
    arts = [ln for ln in lines[1:]]
    defs = sum(a["type"] == "definition" for a in arts)
    say("")
    say(f"  PACKET  {head['domain']}  {len(arts)} articles, ranks "
        f"{head['ranks'][0]}-{head['ranks'][1]}")
    say(f"    definition {defs}   fact {len(arts) - defs}")
    say(f"    sentences per article (median) {median([a['sentences'] for a in arts]):.0f}"
        f"   eligible {median([a['eligible'] for a in arts]):.0f}")
    few = sum(len(a["candidates"]) < t3b.N_CANDIDATES for a in arts)
    prev = sum(c["prev"] is not None for a in arts for c in a["candidates"])
    nolead = sum(not a["lead"] for a in arts)
    say(f"    candidates showing the sentence before them {prev}")
    say(f"    articles with fewer than {t3b.N_CANDIDATES} candidates {few}"
        f"   with no lead sentence {nolead}")
    if example:
        first = arts[0]
        say("")
        say(f"  FIRST ARTICLE, AS THE DRAFTER SEES IT: {first['domain']} "
            f"r{first['rank']:04d} {first['title']} ({first['type']})")
        for s in first["lead"]:
            say(f"    lead {s['id']:<7} {t3b.short(s['text'], 100)}")
        for c in first["candidates"]:
            say(f"    cand {c['id']:<7} {t3b.short(c['text'], 100)}")


# ---------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------

def run_plan(paths: Optional[Paths] = None, pins: Dict[str, Optional[str]] = None,
             require_extend: bool = True) -> int:
    paths = paths or Paths()
    banner("plan the drafting packets for the new articles (D38) - nothing is written")
    try:
        st = load_state(paths, pins, require_extend)
        say(f"  pool     : pool.json  {st.pool_sha[:16]}...  "
            f"({sum(len(t3b.collected(st.pool, d)) for d in techqa.DOMAINS)} collected)")
        say(f"  T2b pool : pool_t2.json  {POOL_T2_SHA256[:16]}...  "
            f"({sum(st.old_collected.values())} articles already drafted from, "
            f"{sum(len(v) for v in st.old_ranks.values())} ranks decided)")
        say(f"  D11      : target {st.target}")
        report_plan(st, paths)
        say("")
        say("  Nothing was written. --packet --domain <d> writes one.")
        say("=" * 78)
        say("  RESULT: PLANNED")
        say("=" * 78)
        save_report(paths.report("plan"))
        return 0
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        save_report(paths.report("plan"))
        return 2


def run_packet(domain: str, first: Optional[int] = None, last: Optional[int] = None,
               paths: Optional[Paths] = None, pins: Dict[str, Optional[str]] = None,
               require_extend: bool = True, example: bool = True,
               spare: bool = False) -> int:
    paths = paths or Paths()
    banner(f"the drafting packet for {domain}'s "
           f"{'spare' if spare else 'new'} articles (D38)")
    try:
        if domain not in techqa.DOMAINS:
            raise Stop(f"{domain!r} is not one of the seven domains: "
                       f"{', '.join(techqa.DOMAINS)}")
        st = load_state(paths, pins, require_extend)
        window = None if (first is None and last is None) else (
            first if first is not None else 0,
            last if last is not None else 9999)
        lines = build(st, paths, domain, window, spare)
        again = build(st, paths, domain, window, spare)
        if t3b.jsonl_bytes(lines) != t3b.jsonl_bytes(again):
            raise Stop("the packet is not reproducible from the same files")
        data = t3b.jsonl_bytes(lines)
        out = paths.packet(domain, window, spare)
        if out.is_file() and out.read_bytes() != data:
            raise Stop(f"{out.name} exists with other content: an input changed. Nothing "
                       f"was written; send this report to Claude")
        status = "unchanged" if out.is_file() else "written"
        if status == "written":
            out.parent.mkdir(parents=True, exist_ok=True)
            t3b.write_atomic(out, data)
        report_packet(lines, example)
        say("")
        say(f"  FILE  {out.name}  sha256 {t3b.sha256_bytes(data)}  ({status})")
        say(f"        {len(data):,} bytes. It holds article text, so it goes to Claude; "
            f"it is a data file, not a report.")
        left = [d for d in DRAFT_ORDER if not paths.packet(d).is_file()]
        say("")
        say("  NEXT")
        say(f"    1. Send this report and {out.name} to Claude.")
        if domain in ("engineering", "physics", "maths", "chemistry", "cs"):
            say("    2. Claude drafts that domain's new templates and its grounded items.")
        else:
            say("    2. Claude drafts that domain's grounded items.")
        if left:
            say(f"    3. The domains with no packet yet: {', '.join(left)}.")
        say("=" * 78)
        say("  RESULT: PACKED")
        say("=" * 78)
        save_report(paths.report(f"packet_{domain}" + ("_spare" if spare else "")))
        return 0
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        save_report(paths.report(f"packet_{domain}" + ("_spare" if spare else "")))
        return 2


def save_report(path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
        print(f"\n  report: {path}")
    except OSError as exc:                                   # pragma: no cover
        print(f"\n  (the report could not be saved: {exc})")


# ===========================================================================
# Tests
# ===========================================================================

import tempfile                                                        # noqa: E402


class _Tree:
    """A sources tree with an extended pool: 3 old ranks and 4 new ones."""

    def __init__(self, root: Path, old: int = 3, new: int = 4):
        self.root = root
        self.techqa_dir = root / "data" / "techqa"
        self.paths = Paths(techqa_dir=self.techqa_dir, out_dir=root / "outputs")
        (self.techqa_dir / "sources" / "articles").mkdir(parents=True)
        (self.techqa_dir / "checks" / "d11").mkdir(parents=True)
        (self.techqa_dir / "drafts").mkdir(parents=True)
        self.old, self.new = old, new
        self._write_articles()
        self._write_pools()
        self._write_batch()
        self._write_d11()
        self._write_manifest()

    # -- articles -------------------------------------------------------
    def _article(self, domain: str, rank: int) -> dict:
        title = f"{domain.title()} topic {rank:03d}"
        lead = (f"{title} is a measurable property of a test system. "
                f"It is defined as the ratio of one measured quantity to another. "
                f"The property was named after a test engineer in 1894. ")
        body = " ".join(f"The {title} of a sample rises with its temperature in case "
                        f"{i} of the standard test series." for i in range(8))
        raw = f"{lead}\n\n== Measurement ==\n{body}\n"
        import src.techqa_wiki as tw
        return {"format": "techqa-article/1", "domain": domain, "rank": rank,
                "title_listed": title, "title": title, "pageid": 1000 + rank,
                "revision": 500 + rank, "timestamp": "2026-11-12T00:00:00Z",
                "redirected_from": None, "retrieved": "2026-11-12",
                "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                "permalink": f"https://en.wikipedia.org/w/index.php?oldid={500 + rank}",
                "license": "CC BY-SA 4.0",
                "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                "raw": raw, "clean": tw.clean_article(raw)}

    def _write_articles(self):
        self.entries = {}
        for d in techqa.DOMAINS:
            rows = []
            for rank in range(self.old + self.new):
                art = self._article(d, rank)
                name = f"{d}/r{rank:04d}_{d}_topic.json"
                path = self.paths.articles / name
                path.parent.mkdir(parents=True, exist_ok=True)
                data = (json.dumps(art, ensure_ascii=False, indent=1,
                                   sort_keys=True) + "\n").encode("utf-8")
                path.write_bytes(data)
                status = ("skipped" if (d == "physics" and rank == 1)
                          else "collected")
                rows.append({"rank": rank, "title_listed": art["title"],
                             "title": art["title"], "page": "Test", "path": ["S"],
                             "status": status, "file": name,
                             "revision": art["revision"],
                             "sha256": hashlib.sha256(data).hexdigest(),
                             "sentences": 10, "formula_sentences": 0})
            self.entries[d] = rows

    def _pool(self, upto: int) -> dict:
        return {"format": "techqa-pool/1", "map_sha256": "a" * 64,
                "frame_sha256": "b" * 64, "seed": 20261001,
                "clean_rules": "clean-1", "license": "CC BY-SA 4.0",
                "domains": {d: {"frame_size": 999, "target": upto,
                                "entries": [e for e in rows if e["rank"] < upto]}
                            for d, rows in self.entries.items()}}

    def _write_pools(self):
        t3b.write_atomic(self.paths.pool_t2,
                         (json.dumps(self._pool(self.old), ensure_ascii=False, indent=1,
                                     sort_keys=True) + "\n").encode("utf-8"))
        t3b.write_atomic(self.paths.pool,
                         (json.dumps(self._pool(self.old + self.new), ensure_ascii=False,
                                     indent=1, sort_keys=True) + "\n").encode("utf-8"))
        t3b.write_atomic(self.paths.extend_record,
                         (json.dumps({"format": T7A_FORMAT, "stopped": None},
                                     indent=1) + "\n").encode("utf-8"))

    def _write_batch(self):
        """A batch where every old rank but the last has a grounded item."""
        rows = []
        for d, entries in self.entries.items():
            for e in entries:
                if e["rank"] >= self.old or e["status"] != "collected":
                    continue
                if e["rank"] == self.old - 1:          # left spare on purpose
                    continue
                rows.append({"qid": f"{d[:3]}_1{e['rank']:04d}", "domain": d,
                             "source": {"kind": "grounded"},
                             "generator": {"params": {"rank": e["rank"]}}})
        t3b.write_atomic(self.paths.batch, t3b.jsonl_bytes(rows))

    def _write_d11(self):
        ref = {"statistic": techqa.OVERLAP_STAT,
               "target": {"domain_median_band": [0.5, 0.778], "item_cap": 1.0}}
        t3b.write_atomic(self.paths.d11,
                         (json.dumps(ref, indent=1) + "\n").encode("utf-8"))

    def _write_manifest(self):
        rows = [f"{file_sha(self.paths.pool)}  "
                f"{self.paths.pool.relative_to(self.root).as_posix()}"]
        for d, entries in self.entries.items():
            for e in entries:
                p = self.paths.articles / e["file"]
                rows.append(f"{file_sha(p)}  {p.relative_to(self.root).as_posix()}")
        t3b.write_atomic(self.paths.manifest, ("\n".join(rows) + "\n").encode("utf-8"))

    def pins(self):
        return {"t3b_code": None,
                "pool_t2": (file_sha(self.paths.pool_t2)
                            if self.paths.pool_t2.is_file() else None)}

    def run(self, fn, **kw):
        kw.setdefault("pins", self.pins())
        _lines.clear(); _echo[0] = False
        try:
            return fn(paths=self.paths, **kw)
        finally:
            _echo[0] = True

    def text(self):
        return "\n".join(_lines)

    def read(self, domain, window=None):
        path = self.paths.packet(domain, window)
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                if l.strip()]


class PacketTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_root = t3b.verify_manifest
        self.tree = _Tree(Path(self.tmp.name))
        # verify_manifest resolves paths against the repo root; point it at the tree
        root = Path(self.tmp.name)
        t3b.verify_manifest = lambda m, _r, _root=root: self.old_root(m, _root)

    def tearDown(self):
        t3b.verify_manifest = self.old_root
        self.tmp.cleanup()

    # -- what counts as new ---------------------------------------------
    def test_only_the_new_ranks_are_packed(self):
        rc = self.tree.run(run_packet, domain="engineering")
        self.assertEqual(rc, 0, self.tree.text())
        rows = self.tree.read("engineering")
        self.assertEqual(rows[0]["format"], PACKET_FORMAT)
        ranks = [r["rank"] for r in rows[1:]]
        self.assertEqual(ranks, list(range(self.tree.old, self.tree.old + self.tree.new)))
        self.assertEqual(rows[0]["already_drafted"], self.tree.old)

    def test_position_keeps_counting_from_the_whole_domain(self):
        self.tree.run(run_packet, domain="maths")
        rows = self.tree.read("maths")
        self.assertEqual([r["position"] for r in rows[1:]],
                         list(range(self.tree.old, self.tree.old + self.tree.new)))

    def test_a_line_is_what_a_full_rebuild_would_give(self):
        self.tree.run(run_packet, domain="maths")
        mine = {r["rank"]: r for r in self.tree.read("maths")[1:]}
        st = load_state(self.tree.paths, self.tree.pins())
        full = t3b.build_packet(st.pool, self.tree.paths.articles, st.target,
                                st.pool_sha, st.d11_sha)
        theirs = {r["rank"]: r for r in full if r.get("kind") == "article"
                  and r["domain"] == "maths"}
        for rank, row in mine.items():
            for key in ("type", "lead", "candidates", "sentences", "eligible",
                        "position", "title", "file_sha256"):
                self.assertEqual(row[key], theirs[rank][key], f"rank {rank}, {key}")

    def test_a_rank_window_narrows_the_packet_and_names_the_file(self):
        first = self.tree.old + 1
        rc = self.tree.run(run_packet, domain="cs", first=first, last=first)
        self.assertEqual(rc, 0, self.tree.text())
        rows = self.tree.read("cs", (first, first))
        self.assertEqual([r["rank"] for r in rows[1:]], [first])
        self.assertTrue(self.tree.paths.packet("cs", (first, first)).is_file())
        self.assertFalse(self.tree.paths.packet("cs").is_file())

    def test_an_empty_window_is_refused(self):
        rc = self.tree.run(run_packet, domain="cs", first=900, last=950)
        self.assertEqual(rc, 2)
        self.assertIn("no new article in that range", self.tree.text())

    # -- the refusals ---------------------------------------------------
    def test_without_t7as_record_it_refuses(self):
        self.tree.paths.extend_record.unlink()
        rc = self.tree.run(run_packet, domain="engineering")
        self.assertEqual(rc, 2)
        self.assertIn("run T7a --extend first", self.tree.text())

    def test_a_t7a_run_that_stopped_is_refused(self):
        t3b.write_atomic(self.tree.paths.extend_record,
                         (json.dumps({"format": T7A_FORMAT,
                                      "stopped": "stopped in biology at rank 310"},
                                     indent=1) + "\n").encode("utf-8"))
        rc = self.tree.run(run_packet, domain="engineering")
        self.assertEqual(rc, 2)
        self.assertIn("until it reports EXTENDED", self.tree.text())

    def test_a_missing_or_wrong_pool_t2_is_refused(self):
        rc = self.tree.run(run_packet, domain="engineering",
                           pins={"t3b_code": None, "pool_t2": "0" * 64})
        self.assertEqual(rc, 2)
        self.assertIn("not the pool T2b wrote", self.tree.text())
        self.tree.paths.pool_t2.unlink()
        rc = self.tree.run(run_packet, domain="engineering")
        self.assertEqual(rc, 2)
        self.assertIn("which ranks are old", self.tree.text())

    def test_a_changed_article_is_refused(self):
        d = "engineering"
        name = self.tree.entries[d][self.tree.old]["file"]
        (self.tree.paths.articles / name).write_bytes(b'{"broken": true}\n')
        rc = self.tree.run(run_packet, domain=d)
        self.assertEqual(rc, 2)
        self.assertIn("changed since the manifest was written", self.tree.text())

    def test_an_article_off_its_pool_sha_is_refused(self):
        d = "engineering"
        e = self.tree.entries[d][self.tree.old]
        pool = json.loads(self.tree.paths.pool.read_text(encoding="utf-8"))
        for row in pool["domains"][d]["entries"]:
            if row["rank"] == e["rank"]:
                row["sha256"] = "c" * 64
        t3b.write_atomic(self.tree.paths.pool,
                         (json.dumps(pool, ensure_ascii=False, indent=1,
                                     sort_keys=True) + "\n").encode("utf-8"))
        self.tree._write_manifest()
        rc = self.tree.run(run_packet, domain=d)
        self.assertEqual(rc, 2)
        self.assertIn("is not intact", self.tree.text())

    def test_the_t3b_script_must_be_the_pinned_one(self):
        with self.assertRaises(Stop) as ctx:
            load_state(self.tree.paths, {"t3b_code": "f" * 64, "pool_t2": None})
        self.assertIn("not the audited ones", str(ctx.exception))

    def test_a_domain_that_is_not_one_of_the_seven_is_refused(self):
        rc = self.tree.run(run_packet, domain="chemisty")
        self.assertEqual(rc, 2)
        self.assertIn("not one of the seven domains", self.tree.text())

    # -- write-once and the plan ---------------------------------------
    def test_writing_twice_is_unchanged_and_a_changed_input_stops_it(self):
        self.tree.run(run_packet, domain="engineering")
        before = file_sha(self.tree.paths.packet("engineering"))
        rc = self.tree.run(run_packet, domain="engineering")
        self.assertEqual(rc, 0)
        self.assertIn("unchanged", self.tree.text())
        self.assertEqual(file_sha(self.tree.paths.packet("engineering")), before)
        data = self.tree.paths.packet("engineering").read_bytes()
        t3b.write_atomic(self.tree.paths.packet("engineering"), data + b'{"x": 1}\n')
        rc = self.tree.run(run_packet, domain="engineering")
        self.assertEqual(rc, 2)
        self.assertIn("exists with other content", self.tree.text())

    def test_plan_lists_every_domain_in_the_drafting_order(self):
        rc = self.tree.run(run_plan)
        self.assertEqual(rc, 0, self.tree.text())
        txt = self.tree.text()
        self.assertIn("RESULT: PLANNED", txt)
        self.assertIn("Nothing was written", txt)
        order = [txt.index(f"{d:<12} ") for d in DRAFT_ORDER]
        self.assertEqual(order, sorted(order))
        self.assertIn(str(self.tree.new * len(techqa.DOMAINS)), txt)
        self.assertIn("spare", txt)

    def test_plan_says_which_packets_exist(self):
        self.tree.run(run_plan)
        table = self.tree.text().split("packet: new/spare")[1].split("'spare' is")[0]
        self.assertNotIn("yes", table)
        self.tree.run(run_packet, domain="engineering")
        self.tree.run(run_plan)
        table = self.tree.text().split("packet: new/spare")[1].split("'spare' is")[0]
        self.assertIn("yes", table)

    def test_the_report_counts_and_shows_one_example_unless_told_not_to(self):
        self.tree.run(run_packet, domain="engineering")
        self.assertIn("FIRST ARTICLE, AS THE DRAFTER SEES IT", self.tree.text())
        self.tree.run(run_packet, domain="physics", example=False)
        txt = self.tree.text()
        self.assertNotIn("FIRST ARTICLE", txt)
        self.assertIn("definition", txt)
        self.assertIn("sentences per article", txt)

    def test_a_packet_that_is_not_reproducible_is_refused(self):
        real = build
        calls = [0]

        def flaky(st, paths, domain, window=None, spare=False):
            calls[0] += 1
            rows = real(st, paths, domain, window, spare)
            if calls[0] == 2:                       # the second build differs
                rows[-1] = dict(rows[-1], sentences=rows[-1]["sentences"] + 1)
            return rows

        globals()["build"] = flaky
        try:
            rc = self.tree.run(run_packet, domain="engineering")
        finally:
            globals()["build"] = real
        self.assertEqual(rc, 2)
        self.assertIn("not reproducible", self.tree.text())
        self.assertFalse(self.tree.paths.packet("engineering").is_file())

    def test_the_drafting_order_is_the_one_section_4_fixes(self):
        self.assertEqual(DRAFT_ORDER[0], "engineering")       # fewest templates needed
        self.assertEqual(DRAFT_ORDER[-2:], ("biology", "programming"))
        templates = ("engineering", "physics", "maths", "chemistry", "cs")
        self.assertEqual(DRAFT_ORDER[:5], templates)
        for d in templates:                                   # before the grounded-only two
            self.assertLess(DRAFT_ORDER.index(d), DRAFT_ORDER.index("biology"))

    def test_a_rank_t2b_skipped_is_old_but_was_never_drafted_from(self):
        # physics r0001 is skipped in the fixture
        st = load_state(self.tree.paths, self.tree.pins())
        self.assertIn(1, st.old_ranks["physics"])
        self.assertEqual(st.old_collected["physics"], self.tree.old - 1)
        self.assertEqual(st.old_collected["engineering"], self.tree.old)
        self.assertNotIn(1, [e["rank"] for e in st.new["physics"]])
        self.tree.run(run_packet, domain="physics")
        rows = self.tree.read("physics")
        head = rows[0]
        # position counts collected articles, so the skipped rank shifts it down one
        self.assertEqual([r["position"] for r in rows[1:]],
                         list(range(self.tree.old - 1,
                                    self.tree.old - 1 + self.tree.new)))
        self.assertEqual(head["already_drafted"], self.tree.old - 1)
        self.tree.run(run_packet, domain="engineering")
        head = self.tree.read("engineering")[0]
        self.assertEqual(head["already_drafted"], self.tree.old)
        # a domain T2b never skipped in keeps the header it already had, so a
        # packet written by the earlier build of this step stays valid
        self.assertEqual(sorted(head), sorted(self.tree.read("physics")[0]))

    def test_the_plan_says_which_ranks_were_skipped(self):
        self.tree.run(run_plan)
        txt = self.tree.text()
        self.assertIn("A skipped rank has no article", txt)
        self.assertIn("physics 1", txt)

    def test_the_spare_pool_is_the_old_articles_with_no_item(self):
        st = load_state(self.tree.paths, self.tree.pins())
        for d in techqa.DOMAINS:
            ranks = [e["rank"] for e in st.spare[d]]
            self.assertEqual(ranks, [self.tree.old - 1], d)
            self.assertTrue(all(e["rank"] < self.tree.old for e in st.spare[d]))

    def test_a_spare_packet_holds_only_those_and_has_its_own_name(self):
        rc = self.tree.run(run_packet, domain="engineering", spare=True)
        self.assertEqual(rc, 0, self.tree.text())
        path = self.tree.paths.packet("engineering", spare=True)
        self.assertTrue(path.is_file())
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                if l.strip()]
        self.assertEqual(rows[0]["pool"], "spare")
        self.assertEqual([r["rank"] for r in rows[1:]], [self.tree.old - 1])
        self.assertFalse(self.tree.paths.packet("engineering").is_file())

    def test_a_spare_line_is_the_same_line_the_new_pool_would_give(self):
        self.tree.run(run_packet, domain="maths", spare=True)
        mine = [json.loads(l) for l in self.tree.paths.packet("maths", spare=True)
                .read_text(encoding="utf-8").splitlines() if l.strip()][1]
        st = load_state(self.tree.paths, self.tree.pins())
        full = t3b.build_packet(st.pool, self.tree.paths.articles, st.target,
                                st.pool_sha, st.d11_sha)
        theirs = {r["rank"]: r for r in full if r.get("kind") == "article"
                  and r["domain"] == "maths"}[mine["rank"]]
        for key in ("type", "lead", "candidates", "position", "file_sha256"):
            self.assertEqual(mine[key], theirs[key], key)

    def test_the_plan_counts_the_spare_articles_towards_the_target(self):
        self.tree.run(run_plan)
        txt = self.tree.text()
        self.assertIn("spare", txt)
        self.assertIn("T3b's quota never reached", txt)

    def test_an_article_that_gains_an_item_leaves_the_spare_pool(self):
        before = load_state(self.tree.paths, self.tree.pins())
        self.assertTrue(before.spare["cs"])
        rank = before.spare["cs"][0]["rank"]
        t3b.write_atomic(self.tree.paths.drafts / "t7c_grounded_cs.jsonl",
                         t3b.jsonl_bytes([{"qid": "cs_19999", "domain": "cs",
                                           "source": {"kind": "grounded"},
                                           "generator": {"params": {"rank": rank}}}]))
        after = load_state(self.tree.paths, self.tree.pins())
        self.assertEqual(after.spare["cs"], [])

    def test_the_real_targets_are_d38s(self):
        self.assertEqual(sum(TARGETS.values()), 1356)
        self.assertEqual(TARGETS["biology"], 352)
        self.assertEqual(TARGETS["programming"], 109)
        self.assertEqual(set(DRAFT_ORDER), set(techqa.DOMAINS))


def run_tests() -> int:
    suite = unittest.TestLoader().loadTestsFromTestCase(PacketTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--plan", action="store_true",
                      help="read-only: the new articles by domain, nothing written")
    mode.add_argument("--packet", action="store_true",
                      help="write one domain's packet of new articles")
    ap.add_argument("--domain", default=None, help="the domain to pack")
    ap.add_argument("--from", dest="first", type=int, default=None,
                    help="only new articles from this rank")
    ap.add_argument("--to", dest="last", type=int, default=None,
                    help="only new articles up to this rank")
    ap.add_argument("--spare", action="store_true",
                    help="pack the articles T2b collected that still have no item")
    ap.add_argument("--no-example", action="store_true",
                    help="leave the one example article out of the report")
    args = ap.parse_args()
    if args.test:
        sys.exit(run_tests())
    if args.plan:
        sys.exit(run_plan())
    if not args.domain:
        ap.error("--packet needs --domain")
    sys.exit(run_packet(args.domain, args.first, args.last,
                        example=not args.no_example, spare=args.spare))


if __name__ == "__main__":
    main()
