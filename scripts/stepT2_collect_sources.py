#!/usr/bin/env python3
"""
Phase T, step T2 - the Wikipedia source pool for grounded items
================================================================

    python scripts\\stepT2_collect_sources.py --test        # regression tests only
    python scripts\\stepT2_collect_sources.py --discover    # T2a: pin the Vital Articles frame
    python scripts\\stepT2_collect_sources.py --collect     # T2b: sample and collect articles

T2a ran on 2026-10-01 (18 list pages pinned). T2b uses the domain mapping that
Ankur approved the same day (data\\techqa\\sources\\frame_map.json).

Runs on the laptop; no GPU. `--discover` needs internet access to
en.wikipedia.org: about 2 + N requests, where N is the number of list pages
kept (a few dozen at most), paced at one every 7 s (1 s with --contact).
Progress is saved after every page, so a stopped run resumes where it stopped
when the same command is run again.

WHAT T2a IS FOR
===============
D12 (Ankur, 2026-10-01): the topics of grounded items are a seeded random
sample of Wikipedia's Vital Articles, Level 5. This is a community-curated
list of about 50,000 articles, organised by subject, so that neither Claude
nor any model chooses a topic. Before anything is sampled, the frame itself
is fixed:

  1. list the Level 5 list pages under both title forms seen in 2026
     ("Vital articles/Level/5/..." and "Vital articles/Level 5/..."),
     redirects excluded;
  2. keep the groups that can hold technical topics (physical sciences,
     biology and health, technology, mathematics; matched by keyword, and
     every group found is reported, kept or not);
  3. pin each kept page's revision and store its wikitext;
  4. parse every page into sections and listed articles.

The report shows, per page, its sections, their article counts and its first
raw list lines. The mapping (list page, section) -> domain is then written
from what the pages really contain, and confirmed by Ankur before any
sampling. Nothing is guessed: the list pages could not be read from Claude's
sandbox, and their titles were in flux in 2026.

OUTPUTS
=======
    data\\techqa\\sources\\frame\\<page>.wiki          wikitext of each kept page
    data\\techqa\\sources\\frame_snapshot.json         pages, revisions, parsed sections
    data\\techqa\\sources\\frame_snapshot.sha256       manifest
    outputs\\stepT2a_discover.txt                      the report

THE LOCKS (T2a)
===============
    L1  pinned      every kept page has a revision, its stored wikitext
                    matches the recorded sha256, and the parse found at least
                    one article
    L2  re-parse    parsing the stored wikitext again reproduces the snapshot
                    exactly: the frame is a pure function of pinned files
    L3  groups      a kept page exists for each of physical sciences,
                    biology, technology and mathematics

WHAT T2b DOES
=============
  1. Re-checks the pinned frame (L1, L2) and the map: every page pinned, and
     every include or exclude path matching a real section.
  2. Builds each domain's frame from the map, sorts it by title, and
     shuffles it with the seed in the map (string seed, SHA-512 based, the
     same on every platform).
  3. Walks that order and fetches each article's full plain text with its
     revision id (D13), one request per article, until the domain's pool is
     full. Skips are format-only and logged: list-like titles ("List of ...",
     never fetched), disambiguation pages, missing or empty pages, the same
     article reached twice through a redirect, and articles with fewer than
     5 readable sentences.
  4. Stores each article as JSON: provenance, the raw text, and the text
     cleaned by the written rules clean-1 (techqa_wiki.CLEAN_RULES).

    data\\techqa\\sources\\pool.json                    every decision, in seeded order
    data\\techqa\\sources\\articles\\<domain>\\r<rank>_<title>.json
    data\\techqa\\sources\\pool.sha256                  manifest
    outputs\\stepT2b_collect.txt                       the report

THE LOCKS (T2b)
===============
    L4  frame + map   L1 and L2 still pass, and the map is valid
    L5  sample        the pool's ranks are 0, 1, 2 ... without gaps, each
                      holding the article the frame, map and seed put there
    L6  provenance    every collected article: file intact (sha256), page id,
                      revision, URL, permalink, license CC BY-SA 4.0, and its
                      raw text matching the stored sha256
    L7  clean         clean-1 applied again to the stored raw text gives the
                      stored cleaned text
    L8  pools full    every domain reached its pool size

A pool built from a different map, frame, seed or cleaning rule is never
mixed with a new one: the run stops and says so.

PRIVACY
=======
No contact is filled in for you. With --contact the contact goes into the
User-Agent of the requests only; it is never written to the snapshot, which
records the client name and whether a contact was given.
"""

from __future__ import annotations

import argparse
import email.message
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import unittest
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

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
# Paths and constants
# ===========================================================================

SOURCES_DIR = techqa.TECHQA_DIR / "sources"
FRAME_DIR = SOURCES_DIR / "frame"
SNAPSHOT_PATH = SOURCES_DIR / "frame_snapshot.json"
MANIFEST_PATH = SOURCES_DIR / "frame_snapshot.sha256"
REPORT_PATH = config.OUT_DIR / "stepT2a_discover.txt"

SNAPSHOT_FORMAT = "techqa-frame/1"
LEVEL_PREFIXES = ("Vital articles/Level/5/", "Vital articles/Level 5/")
PROJECT_NS = 4                                   # the "Wikipedia:" namespace
# Groups that can hold technical topics. A bare "science" is not a keyword:
# it would also keep "Society and social sciences". Every group found is
# reported, kept or not, so a renamed group cannot disappear silently.
KEEP_GROUP_RE = re.compile(
    r"physical|biolog|health|technolog|mathemat|engineer|comput", re.I)
REQUIRED_GROUPS = OrderedDict([
    ("physical sciences", re.compile(r"physical", re.I)),
    ("biology", re.compile(r"biolog", re.I)),
    ("technology", re.compile(r"technolog", re.I)),
    ("mathematics", re.compile(r"mathemat", re.I)),
])

_lines: List[str] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    _lines.append(text)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    """Temporary file, then replace: an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def read_snapshot(path: Path = SNAPSHOT_PATH) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_snapshot(snapshot: dict, path: Path = SNAPSHOT_PATH) -> None:
    text = json.dumps(snapshot, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    write_atomic(path, text.encode("utf-8"))


# ===========================================================================
# T2a: discovery
# ===========================================================================

def split_title(title: str) -> Tuple[Optional[str], str, str]:
    """'Wikipedia:Vital articles/Level/5/Physical sciences/Physics' ->
    ('Vital articles/Level/5/', 'Physical sciences', 'Physical sciences/Physics').
    (None, '', '') for a title outside both prefixes."""
    t = title.split(":", 1)[1] if ":" in title else title
    for prefix in LEVEL_PREFIXES:
        if t.startswith(prefix):
            rel = t[len(prefix):]
            return prefix, rel.split("/", 1)[0], rel
    return None, "", ""


def entry_intact(entry: dict, frame_dir: Path) -> bool:
    """A page entry whose stored wikitext still matches its sha256."""
    path = frame_dir / entry.get("file", "")
    return (bool(entry.get("revision")) and path.is_file()
            and sha256_bytes(path.read_bytes()) == entry.get("sha256"))


def discover(client: tw.WikiClient, *, refetch: bool = False, contact_given: bool = False,
             snapshot_path: Path = SNAPSHOT_PATH, frame_dir: Path = FRAME_DIR,
             log: Callable[[str], None] = say) -> Tuple[dict, Optional[str]]:
    """List, pin and parse the Level 5 list pages. Returns (snapshot, None),
    or (snapshot so far, reason) when a request gave up. The snapshot is
    written after every page, and pages already pinned (wikitext intact) are
    kept without a request unless `refetch`."""
    old_pages = {} if refetch else read_snapshot(snapshot_path).get("pages", {})
    listed: List[dict] = []
    for prefix in LEVEL_PREFIXES:
        try:
            titles = tw.list_prefix_pages(client, prefix, PROJECT_NS)
        except tw.FetchError as exc:
            return {}, f"listing the pages under {prefix!r} stopped: {exc}"
        log(f"    {prefix:<28} {len(titles):4d} list pages")
        for t in titles:
            _, group, rel = split_title(t)
            listed.append({"title": t, "prefix": prefix, "group": group, "relative": rel,
                           "kept": bool(KEEP_GROUP_RE.search(group))})
    listed.sort(key=lambda d: d["title"])
    kept = [d["title"] for d in listed if d["kept"]]
    snapshot = {"format": SNAPSHOT_FORMAT, "level": 5, "prefixes": list(LEVEL_PREFIXES),
                "api": tw.API, "client": tw.UA_CLIENT, "contact_given": contact_given,
                "listed": listed, "pages": {}}
    for t in kept:
        if t in old_pages and entry_intact(old_pages[t], frame_dir):
            snapshot["pages"][t] = old_pages[t]
    dropped = sorted(set(old_pages) - set(kept))
    if dropped:
        log(f"    no longer listed, dropped from the snapshot: {', '.join(dropped)}")
    todo = [t for t in kept if t not in snapshot["pages"]]
    log(f"  {len(kept)} pages kept: {len(kept) - len(todo)} already pinned, "
        f"{len(todo)} to fetch")
    if todo:
        log(f"  one request every {client.delay:g} s: about "
            f"{max(1, round(len(todo) * client.delay / 60))} min; "
            f"progress is saved after every page")
    write_snapshot(snapshot, snapshot_path)
    for n, t in enumerate(todo, 1):
        try:
            page = tw.page_wikitext(client, t)
        except tw.ArticleMissing:
            log(f"    {n:2d}/{len(todo)}  MISSING  {t} (listed, but the API has no such page)")
            continue
        except tw.FetchError as exc:
            write_snapshot(snapshot, snapshot_path)
            return snapshot, f"stopped at page {n} of {len(todo)} ({t}): {exc}"
        data = page["wikitext"].encode("utf-8")
        fname = tw.slug(page["title"]) + ".wiki"
        write_atomic(frame_dir / fname, data)
        parsed = tw.parse_list_page(page["wikitext"])
        snapshot["pages"][t] = {
            "title": page["title"], "pageid": page["pageid"], "revision": page["revision"],
            "timestamp": page["timestamp"], "retrieved": tw.utc_today(),
            "permalink": tw.permalink(page["title"], page["revision"]),
            "file": fname, "sha256": sha256_bytes(data), "bytes": len(data),
            "stats": parsed["stats"], "sections": parsed["sections"],
            "sample_lines": tw.sample_list_lines(page["wikitext"]),
        }
        write_snapshot(snapshot, snapshot_path)
        log(f"    {n:2d}/{len(todo)}  rev {page['revision']}  "
            f"{parsed['stats']['articles']:6,d} articles  {t}")
    return snapshot, None


# ===========================================================================
# T2a: the LOCKs
# ===========================================================================

def kept_titles(snapshot: dict) -> List[str]:
    return [d["title"] for d in snapshot.get("listed", []) if d["kept"]]


def is_parent_page(title: str, snapshot: dict) -> bool:
    """True when other kept pages sit below this one ("Physical sciences" over
    "Physical sciences/Physics"): such a page may be navigation only."""
    me = next((d for d in snapshot.get("listed", []) if d["title"] == title), None)
    if me is None:
        return False
    return any(d["kept"] and d["prefix"] == me["prefix"]
               and d["relative"].startswith(me["relative"] + "/")
               for d in snapshot["listed"])


def lock_pinned(snapshot: dict, frame_dir: Path = FRAME_DIR) -> List[str]:
    """L1. Every kept page pinned, stored intact, and parsed to >= 1 article -
    except a parent page, which may hold only links to its subpages."""
    fails = []
    for t in kept_titles(snapshot):
        e = snapshot["pages"].get(t)
        if e is None:
            fails.append(f"{t}: not fetched")
        elif not entry_intact(e, frame_dir):
            fails.append(f"{t}: stored wikitext missing or changed (sha256)")
        elif e["stats"]["articles"] < 1 and not is_parent_page(t, snapshot):
            fails.append(f"{t}: no article parsed - see its first list lines")
    return fails


def lock_reparse(snapshot: dict, frame_dir: Path = FRAME_DIR) -> List[str]:
    """L2. Parsing the stored wikitext again reproduces the snapshot."""
    fails = []
    for t, e in snapshot.get("pages", {}).items():
        path = frame_dir / e["file"]
        if not path.is_file():
            continue                                  # L1 reports it
        parsed = tw.parse_list_page(path.read_bytes().decode("utf-8"))
        if parsed["sections"] != e["sections"] or parsed["stats"] != e["stats"]:
            fails.append(f"{t}: the stored wikitext parses differently from the snapshot")
    return fails


def lock_groups(snapshot: dict) -> Tuple[List[str], List[str]]:
    """L3. Returns (missing required groups, groups kept)."""
    groups = sorted({d["group"] for d in snapshot.get("listed", []) if d["kept"]})
    missing = [name for name, rx in REQUIRED_GROUPS.items()
               if not any(rx.search(g) for g in groups)]
    return missing, groups


# ===========================================================================
# T2a: the report
# ===========================================================================

def section_counts(sections: List[dict]) -> "OrderedDict[str, Tuple[int, OrderedDict]]":
    """{h2: (articles, {h3: articles})}, in page order; deeper levels are
    counted in their h3 (or h2) ancestor."""
    out: "OrderedDict[str, list]" = OrderedDict()
    for s in sections:
        p = s["path"]
        top = p[0] if p else "(before the first heading)"
        if top not in out:
            out[top] = [0, OrderedDict()]
        out[top][0] += len(s["articles"])
        if len(p) > 1:
            out[top][1][p[1]] = out[top][1].get(p[1], 0) + len(s["articles"])
    return OrderedDict((k, (v[0], v[1])) for k, v in out.items())


def report_pages(snapshot: dict) -> None:
    say("")
    say("  PAGES (sections to depth 2, with article counts)")
    for i, t in enumerate(kept_titles(snapshot), 1):
        e = snapshot["pages"].get(t)
        say("")
        if e is None:
            say(f"  [{i}] {t}   NOT FETCHED")
            continue
        st = e["stats"]
        parent = "   (parent page: its subpages are listed separately)" \
            if is_parent_page(t, snapshot) else ""
        say(f"  [{i}] {t}{parent}")
        say(f"      rev {e['revision']} ({e['timestamp'][:10]})  ·  {st['articles']:,} articles"
            f"  ·  list lines {st['list_lines']:,} (without link {st['list_lines_without_link']:,})"
            f"  ·  table cells {st['table_cells_with_link']:,}"
            f"  ·  other lines with links {st['other_lines_with_links']:,}"
            f"  ·  duplicates {st['duplicates']:,}")
        for top, (n, subs) in section_counts(e["sections"]).items():
            say(f"      {top[:52]:<52} {n:6,d}")
            for sub, m in subs.items():
                say(f"        {sub[:50]:<50} {m:6,d}")
        if e.get("sample_lines"):
            say("      first list lines:")
            for line in e["sample_lines"]:
                say(f"        {line}")


def report_groups(snapshot: dict) -> None:
    say("")
    say("  TOTALS BY GROUP (unique articles over the group's kept pages)")
    by_group: "OrderedDict[str, set]" = OrderedDict()
    for d in snapshot.get("listed", []):
        if not d["kept"]:
            continue
        e = snapshot["pages"].get(d["title"])
        arts = {a for s in (e or {}).get("sections", []) for a in s["articles"]}
        by_group.setdefault(d["group"], set()).update(arts)
    for g, arts in by_group.items():
        say(f"    {g[:40]:<40} {len(arts):7,d}")


def run_discover(agent: str, delay: float, refetch: bool, contact_given: bool,
                 opener: Optional[Callable] = None) -> int:
    say("=" * 78)
    say("  TRIAGE - Phase T, step T2a: Vital Articles frame (Level 5) - discovery")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    say(f"  api      : {tw.API}")
    say(f"  agent    : {agent}")
    say(f"  pace     : one request every {delay:g} s")
    say("")
    say("  LIST PAGES FOUND")
    client = tw.WikiClient(agent, delay, opener=opener, log=say)
    snapshot, stopped = discover(client, refetch=refetch, contact_given=contact_given)
    if not snapshot:
        say(f"  STOPPED  : {stopped}")
        say("  Nothing was changed. Run the same command again later.")
        _save_report()
        return 2
    say("")
    say("  GROUPS (list pages per group; kept = can hold technical topics)")
    groups: "OrderedDict[str, list]" = OrderedDict()
    for d in snapshot["listed"]:
        groups.setdefault(d["group"] or "(top level)", [0, d["kept"]])[0] += 1
    for g, (n, kept) in groups.items():
        say(f"    {g[:44]:<44} {n:4d}  {'kept' if kept else '-'}")
    if stopped:
        say("")
        say(f"  STOPPED  : {stopped}")
        say("             everything fetched so far is saved; run the same command "
            "again to resume")

    report_pages(snapshot)
    report_groups(snapshot)

    l1 = lock_pinned(snapshot)
    l2 = lock_reparse(snapshot)
    l3_missing, kept_groups = lock_groups(snapshot)
    files = sorted({e["file"] for e in snapshot["pages"].values()})
    manifest = [f"{sha256_bytes(SNAPSHOT_PATH.read_bytes())}  "
                f"{SNAPSHOT_PATH.relative_to(REPO_ROOT).as_posix()}"]
    manifest += [f"{sha256_bytes((FRAME_DIR / f).read_bytes())}  "
                 f"{(FRAME_DIR / f).relative_to(REPO_ROOT).as_posix()}"
                 for f in files if (FRAME_DIR / f).is_file()]
    write_atomic(MANIFEST_PATH, ("\n".join(manifest) + "\n").encode("utf-8"))

    n_kept = len(kept_titles(snapshot))
    say("")
    say("=" * 78)
    say("  LOCKS")
    say(f"    L1 pinned     {'PASS' if not l1 else 'FAIL'}   "
        f"({n_kept - len(l1)}/{n_kept} pages)")
    for m in l1:
        say(f"         {m}")
    say(f"    L2 re-parse   {'PASS' if not l2 else 'FAIL'}")
    for m in l2:
        say(f"         {m}")
    say(f"    L3 groups     {'PASS' if not l3_missing else 'FAIL'}   "
        f"(kept: {', '.join(kept_groups) or 'none'})")
    if l3_missing:
        say(f"         missing: {', '.join(l3_missing)} - the group names on Wikipedia "
            f"may have changed; send this report to Claude")
    say("")
    failed = bool(l1 or l2 or l3_missing)
    if stopped:
        say("  STATUS: STOPPED - run `--discover` again to resume.")
    elif failed:
        say("  STATUS: FAIL - send this report to Claude.")
    else:
        say("  STATUS: PASS - send this report to Claude for the domain mapping.")
    say(f"    snapshot : {SNAPSHOT_PATH}")
    say(f"    manifest : {MANIFEST_PATH}")
    say("=" * 78)
    _save_report()
    if stopped:
        return 2
    return 1 if failed else 0


def _save_report(path: Optional[Path] = None) -> None:
    path = path or REPORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    print(f"\nSaved to {path}")


# ===========================================================================
# T2b: collection - the domain frames
# ===========================================================================
#
# The map (data\techqa\sources\frame_map.json, approved by Ankur 2026-10-01)
# names, per domain, list pages and the section paths taken from them. The
# frame of a domain is every article in those sections, in map order; an
# article reached by two rules keeps the first. Each frame is sorted by title
# and shuffled with a string seed ("techqa-T2b:<seed>:<domain>"), which
# Python's random hashes with SHA-512, so the order is the same on every
# platform and every CPython 3. Articles are then taken in that order until
# the domain's pool is full; skips are format-only and logged.

MAP_PATH = SOURCES_DIR / "frame_map.json"
POOL_PATH = SOURCES_DIR / "pool.json"
POOL_MANIFEST_PATH = SOURCES_DIR / "pool.sha256"
ARTICLES_DIR = SOURCES_DIR / "articles"
REPORT_T2B_PATH = config.OUT_DIR / "stepT2b_collect.txt"
POOL_FORMAT = "techqa-pool/1"
ARTICLE_FORMAT = "techqa-article/1"
MAP_FORMAT = "techqa-frame-map/1"
LICENSE = "CC BY-SA 4.0"
MIN_TEXT_SENTENCES = 5           # fewer readable sentences than this: "too short"


def read_map(path: Path = MAP_PATH) -> dict:
    if not path.exists():
        raise SystemExit(f"STOPPED - the frame map is missing: {path}")
    fmap = json.loads(path.read_text(encoding="utf-8"))
    if fmap.get("format") != MAP_FORMAT:
        raise SystemExit(f"STOPPED - {path} is not a {MAP_FORMAT} file")
    return fmap


def canonical_sha(obj) -> str:
    """sha256 of an object's canonical JSON (key order and spacing ignored)."""
    return sha256_bytes(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":")).encode("utf-8"))


def frame_identity(snapshot: dict) -> str:
    """Identifies the pinned frame: every kept page's revision and wikitext sha256."""
    return canonical_sha({t: [e["revision"], e["sha256"]]
                          for t, e in sorted(snapshot.get("pages", {}).items())})


def pages_by_relative(snapshot: dict, level_prefix: str) -> Dict[str, dict]:
    """{'Physical sciences/Physics': page entry, ...} for the map's prefix."""
    out = {}
    for d in snapshot.get("listed", []):
        if d["kept"] and d["prefix"] == level_prefix and d["title"] in snapshot["pages"]:
            out[d["relative"]] = snapshot["pages"][d["title"]]
    return out


def path_matches(path: List[str], prefix: List[str]) -> bool:
    """Does a section path start with `prefix`? ([] matches every section.)"""
    keys = [tw.heading_key(p) for p in path]
    return keys[:len(prefix)] == [tw.heading_key(p) for p in prefix]


def validate_map(fmap: dict, snapshot: dict) -> List[str]:
    """L4 (part). Every domain mapped, every page pinned, and every include
    or exclude path matches at least one section - so a typo cannot silently
    shrink a frame."""
    fails = []
    pages = pages_by_relative(snapshot, fmap["level_prefix"])
    for d in techqa.DOMAINS:
        if d not in fmap.get("domains", {}):
            fails.append(f"{d}: no rule in the map")
        if not isinstance(fmap.get("pool", {}).get(d), int) or fmap["pool"][d] < 1:
            fails.append(f"{d}: no pool size in the map")
    for domain, rules in fmap.get("domains", {}).items():
        if domain not in techqa.DOMAINS:
            fails.append(f"{domain}: not one of the seven domains")
        for rule in rules:
            entry = pages.get(rule["page"])
            if entry is None:
                fails.append(f"{domain}: page {rule['page']!r} is not in the pinned frame")
                continue
            paths = [s["path"] for s in entry["sections"]]
            for kind in ("include", "exclude"):
                for prefix in rule.get(kind, []):
                    if prefix and not any(path_matches(p, prefix) for p in paths):
                        fails.append(f"{domain}: {kind} {prefix} matches no section of "
                                     f"{rule['page']!r}")
    return fails


def domain_frames(fmap: dict, snapshot: dict) -> Tuple["OrderedDict[str, List[dict]]", int]:
    """({domain: [{"title", "page", "path"}, ...]}, cross-rule repeats).
    Articles appear in map, page and section order; an article reached by
    two rules keeps the first."""
    pages = pages_by_relative(snapshot, fmap["level_prefix"])
    seen: set = set()
    repeats = 0
    out: "OrderedDict[str, List[dict]]" = OrderedDict()
    for domain, rules in fmap["domains"].items():
        out[domain] = []
        for rule in rules:
            for s in pages[rule["page"]]["sections"]:
                if not any(path_matches(s["path"], p) for p in rule.get("include", [])):
                    continue
                if any(path_matches(s["path"], p) for p in rule.get("exclude", [])):
                    continue
                for t in s["articles"]:
                    if t in seen:
                        repeats += 1
                        continue
                    seen.add(t)
                    out[domain].append({"title": t, "page": rule["page"], "path": s["path"]})
    return out, repeats


def shuffled_order(frame: List[dict], seed: int, domain: str) -> List[dict]:
    """The frame sorted by title, then shuffled with a string seed."""
    items = sorted(frame, key=lambda a: (a["title"].casefold(), a["title"]))
    random.Random(f"techqa-T2b:{seed}:{domain}").shuffle(items)
    return items


# ===========================================================================
# T2b: collection - fetching and storing articles
# ===========================================================================

def article_filename(domain: str, rank: int, title: str) -> str:
    """'physics/r0007_Kinetic_energy.json' (safe on Windows: no trailing dot,
    at most 80 characters of title)."""
    stem = tw.slug(title)[:80].rstrip(".-_") or "article"
    return f"{domain}/r{rank:04d}_{stem}.json"


def new_pool(fmap: dict, snapshot: dict, frames) -> dict:
    return {"format": POOL_FORMAT, "map_sha256": canonical_sha(fmap),
            "frame_sha256": frame_identity(snapshot), "seed": fmap["seed"],
            "clean_rules": tw.CLEAN_RULES, "license": LICENSE,
            "domains": {d: {"frame_size": len(frames[d]), "target": fmap["pool"][d],
                            "entries": []} for d in frames}}


def article_intact(entry: dict, articles_dir: Path) -> bool:
    path = articles_dir / entry.get("file", "")
    return path.is_file() and sha256_bytes(path.read_bytes()) == entry.get("sha256")


def collect(client: tw.WikiClient, fmap: dict, snapshot: dict, *,
            pool_path: Path = POOL_PATH, articles_dir: Path = ARTICLES_DIR,
            log: Callable[[str], None] = say) -> Tuple[dict, Optional[str]]:
    """Fill every domain's pool in its seeded order. Returns (pool, None), or
    (pool so far, reason) when a request gave up. The pool file is written
    after every article; a re-run keeps every recorded decision and resumes."""
    frames, _ = domain_frames(fmap, snapshot)
    pool = new_pool(fmap, snapshot, frames)
    if pool_path.exists():
        old = json.loads(pool_path.read_text(encoding="utf-8"))
        for key in ("map_sha256", "frame_sha256", "seed", "clean_rules"):
            if old.get(key) != pool[key]:
                raise SystemExit(
                    f"STOPPED - {pool_path} was built with a different {key}. It is "
                    f"not mixed with a new sample: move {pool_path.name} and the "
                    f"articles folder aside to start again.")
        for d, info in old["domains"].items():
            if d in pool["domains"]:
                pool["domains"][d]["entries"] = [
                    e for e in info["entries"]
                    if e["status"] == "skipped" or article_intact(e, articles_dir)]
    taken = {e["title"] for info in pool["domains"].values() for e in info["entries"]
             if e["status"] == "collected"}
    need = sum(max(0, info["target"] - sum(e["status"] == "collected" for e in info["entries"]))
               for info in pool["domains"].values())
    if need:
        log(f"  {need} articles to collect; one request every {client.delay:g} s: about "
            f"{max(1, round(need * 1.05 * client.delay / 60))} min; progress is saved "
            f"after every article")
    write_snapshot(pool, pool_path)
    for d, info in pool["domains"].items():
        order = shuffled_order(frames[d], fmap["seed"], d)
        done = {e["rank"]: e for e in info["entries"]}
        collected = sum(e["status"] == "collected" for e in done.values())
        rank = 0
        while collected < info["target"] and rank < len(order):
            if rank in done:
                rank += 1
                continue
            a = order[rank]
            entry = {"rank": rank, "title_listed": a["title"], "page": a["page"],
                     "path": a["path"]}
            if tw.list_like_title(a["title"]):
                entry.update(status="skipped", reason="list-like title")
            else:
                try:
                    page = tw.page_extract(client, a["title"])
                except tw.FetchError as exc:
                    info["entries"] = sorted(done.values(), key=lambda e: e["rank"])
                    write_snapshot(pool, pool_path)
                    return pool, f"stopped in {d} at rank {rank} ({a['title']}): {exc}"
                if page["status"] != "ok":
                    entry.update(status="skipped", reason=page["status"])
                elif page["title"] in taken:
                    entry.update(status="skipped", reason="duplicate after redirect",
                                 title=page["title"])
                else:
                    clean = tw.clean_article(page["text"])
                    if clean["stats"]["text_sentences"] < MIN_TEXT_SENTENCES:
                        entry.update(status="skipped", reason="too short",
                                     title=page["title"], revision=page["revision"])
                    else:
                        art = {
                            "format": ARTICLE_FORMAT, "domain": d, "rank": rank,
                            "title_listed": a["title"], "frame_page": a["page"],
                            "frame_path": a["path"], "title": page["title"],
                            "pageid": page["pageid"], "revision": page["revision"],
                            "timestamp": page["timestamp"],
                            "redirected_from": page["redirected_from"],
                            "retrieved": tw.utc_today(),
                            "url": tw.canonical_url(page["title"]),
                            "permalink": tw.permalink(page["title"], page["revision"]),
                            "license": LICENSE,
                            "raw_sha256": sha256_bytes(page["text"].encode("utf-8")),
                            "raw": page["text"], "clean": clean,
                        }
                        fname = article_filename(d, rank, page["title"])
                        data = (json.dumps(art, ensure_ascii=False, indent=1, sort_keys=True)
                                + "\n").encode("utf-8")
                        write_atomic(articles_dir / fname, data)
                        entry.update(status="collected", title=page["title"],
                                     revision=page["revision"], file=fname,
                                     sha256=sha256_bytes(data),
                                     sentences=clean["stats"]["sentences"],
                                     formula_sentences=clean["stats"]["formula_sentences"])
                        taken.add(page["title"])
                        collected += 1
            done[rank] = entry
            info["entries"] = sorted(done.values(), key=lambda e: e["rank"])
            write_snapshot(pool, pool_path)
            shown = entry.get("title", entry["title_listed"])
            detail = (f"{entry['sentences']:4d} sentences" if entry["status"] == "collected"
                      else entry["reason"])
            log(f"    {d:<12} r{rank:04d}  {entry['status']:<9}  {detail:<26}  {shown}")
            rank += 1
    return pool, None


# ===========================================================================
# T2b: the LOCKs
# ===========================================================================

def lock_sample(pool: dict, fmap: dict, snapshot: dict) -> List[str]:
    """L5. The pool is exactly the seeded order: ranks 0, 1, 2, ... with no
    gap, each holding the article that the frame + map + seed put there."""
    frames, _ = domain_frames(fmap, snapshot)
    fails = []
    for d, info in pool["domains"].items():
        order = shuffled_order(frames[d], fmap["seed"], d)
        ranks = [e["rank"] for e in info["entries"]]
        if ranks != list(range(len(ranks))):
            fails.append(f"{d}: ranks are not 0..{len(ranks) - 1} without gaps")
        for e in info["entries"]:
            if e["rank"] >= len(order) or order[e["rank"]]["title"] != e["title_listed"]:
                fails.append(f"{d}: rank {e['rank']} is not {e['title_listed']!r} in the "
                             f"seeded order")
                break
    return fails


def lock_provenance_t2(pool: dict, articles_dir: Path = ARTICLES_DIR) -> List[str]:
    """L6. Every collected article: file intact, revision, URL, permalink,
    license, and the stored raw text matching its sha256."""
    fails = []
    for d, info in pool["domains"].items():
        for e in info["entries"]:
            if e["status"] != "collected":
                continue
            if not article_intact(e, articles_dir):
                fails.append(f"{d}/{e['file']}: missing or changed (sha256)")
                continue
            art = json.loads((articles_dir / e["file"]).read_bytes().decode("utf-8"))
            missing = [k for k in ("pageid", "revision", "url", "permalink")
                       if not art.get(k)]
            if missing or art.get("license") != LICENSE:
                fails.append(f"{d}/{e['file']}: provenance incomplete {missing}")
            if sha256_bytes(art["raw"].encode("utf-8")) != art["raw_sha256"]:
                fails.append(f"{d}/{e['file']}: raw text does not match its sha256")
    return fails


def lock_clean(pool: dict, articles_dir: Path = ARTICLES_DIR) -> List[str]:
    """L7. Cleaning the stored raw text again gives the stored cleaned text."""
    fails = []
    for d, info in pool["domains"].items():
        for e in info["entries"]:
            if e["status"] == "collected" and article_intact(e, articles_dir):
                art = json.loads((articles_dir / e["file"]).read_bytes().decode("utf-8"))
                if tw.clean_article(art["raw"]) != art["clean"]:
                    fails.append(f"{d}/{e['file']}: {tw.CLEAN_RULES} does not reproduce "
                                 f"the stored text")
    return fails


def lock_counts(pool: dict) -> List[str]:
    """L8. Every domain's pool is full."""
    out = []
    for d, info in pool["domains"].items():
        n = sum(e["status"] == "collected" for e in info["entries"])
        if n < info["target"]:
            out.append(f"{d}: {n}/{info['target']} collected")
    return out


# ===========================================================================
# T2b: the run and the report
# ===========================================================================

def report_pool(pool: dict) -> None:
    say("")
    say("  POOL BY DOMAIN")
    say("    domain        frame  target  collected  skipped  sentences/article  formula")
    for d, info in pool["domains"].items():
        col = [e for e in info["entries"] if e["status"] == "collected"]
        skipped = len(info["entries"]) - len(col)
        sent = sorted(e["sentences"] for e in col)
        med = sent[len(sent) // 2] if sent else 0
        tot = sum(e["sentences"] for e in col)
        form = sum(e["formula_sentences"] for e in col) / tot if tot else 0.0
        say(f"    {d:<12} {info['frame_size']:6,d} {info['target']:7d} {len(col):10d} "
            f"{skipped:8d}  {med:17d}  {form:7.1%}")
    say("")
    say("  SKIPS (format-only; each also listed in pool.json)")
    any_skip = False
    for d, info in pool["domains"].items():
        reasons: Dict[str, int] = {}
        for e in info["entries"]:
            if e["status"] == "skipped":
                reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
        if reasons:
            any_skip = True
            say(f"    {d:<12} " + ", ".join(f"{r} {n}" for r, n in sorted(reasons.items())))
    if not any_skip:
        say("    none")
    say("")
    say("  FIRST FIVE COLLECTED PER DOMAIN (seeded order)")
    for d, info in pool["domains"].items():
        titles = [e["title"] for e in info["entries"] if e["status"] == "collected"][:5]
        say(f"    {d:<12} " + " | ".join(titles))


def run_collect(agent: str, delay: float, opener: Optional[Callable] = None) -> int:
    say("=" * 78)
    say("  TRIAGE - Phase T, step T2b: source pool - seeded sample of the frame (D12),")
    say("  full articles (D13)")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    snapshot = read_snapshot()
    if not snapshot:
        say(f"  STOPPED - no frame snapshot at {SNAPSHOT_PATH}; run --discover first.")
        _save_report(REPORT_T2B_PATH)
        return 1
    fmap = read_map()
    say(f"  map      : {MAP_PATH.name}  (sha256 {canonical_sha(fmap)[:16]}...; seed {fmap['seed']})")
    say(f"  frame    : {SNAPSHOT_PATH.name}  ({len(snapshot['pages'])} pinned list pages)")
    say(f"  agent    : {agent}")
    say(f"  pace     : one request every {delay:g} s")

    frame_fails = lock_pinned(snapshot) + lock_reparse(snapshot) + validate_map(fmap, snapshot)
    say("")
    say("  DOMAIN FRAMES")
    if frame_fails:
        say("    L4 FAIL - the frame or the map is not valid; nothing was fetched:")
        for m in frame_fails:
            say(f"         {m}")
        _save_report(REPORT_T2B_PATH)
        return 1
    frames, repeats = domain_frames(fmap, snapshot)
    for d, arts in frames.items():
        say(f"    {d:<12} {len(arts):6,d} articles   pool {fmap['pool'][d]}")
    say(f"    articles reached by two rules (kept by the first): {repeats}")
    say("")
    say("  COLLECTING")
    client = tw.WikiClient(agent, delay, opener=opener, log=say)
    pool, stopped = collect(client, fmap, snapshot)
    if stopped:
        say(f"  STOPPED  : {stopped}")
        say("             everything collected so far is saved; run the same command "
            "again to resume")

    report_pool(pool)
    l5 = lock_sample(pool, fmap, snapshot)
    l6 = lock_provenance_t2(pool)
    l7 = lock_clean(pool)
    l8 = lock_counts(pool)
    files = sorted(e["file"] for info in pool["domains"].values() for e in info["entries"]
                   if e["status"] == "collected")
    manifest = [f"{sha256_bytes(p.read_bytes())}  {p.relative_to(REPO_ROOT).as_posix()}"
                for p in (MAP_PATH, SNAPSHOT_PATH, POOL_PATH)]
    manifest += [f"{sha256_bytes((ARTICLES_DIR / f).read_bytes())}  "
                 f"{(ARTICLES_DIR / f).relative_to(REPO_ROOT).as_posix()}"
                 for f in files if (ARTICLES_DIR / f).is_file()]
    write_atomic(POOL_MANIFEST_PATH, ("\n".join(manifest) + "\n").encode("utf-8"))

    say("")
    say("=" * 78)
    say("  LOCKS")
    say("    L4 frame + map     PASS")
    for name, fails in (("L5 sample", l5), ("L6 provenance", l6), ("L7 clean", l7)):
        say(f"    {name:<18} {'PASS' if not fails else 'FAIL'}")
        for m in fails[:20]:
            say(f"         {m}")
    say(f"    L8 pools full      {'PASS' if not l8 else ('PENDING' if stopped else 'FAIL')}")
    for m in l8:
        say(f"         {m}")
    say("")
    failed = bool(l5 or l6 or l7 or (l8 and not stopped))
    if stopped:
        say("  STATUS: STOPPED - run `--collect` again to resume.")
    elif failed:
        say("  STATUS: FAIL - send this report to Claude.")
    else:
        say("  STATUS: PASS - the source pool is ready for T3.")
    say(f"    pool     : {POOL_PATH}")
    say(f"    articles : {ARTICLES_DIR}")
    say(f"    manifest : {POOL_MANIFEST_PATH}")
    say("=" * 78)
    _save_report(REPORT_T2B_PATH)
    if stopped:
        return 2
    return 1 if failed else 0


# ===========================================================================
# --test: regression tests (no network, no waiting)
# ===========================================================================

class _FakeResponse:
    def __init__(self, payload, headers: Optional[Dict[str, str]] = None):
        self._body = json.dumps(payload).encode("utf-8")
        self.headers = email.message.Message()
        for k, v in (headers or {}).items():
            self.headers[k] = v

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


def _http_error(code: int, retry_after: Optional[str] = None) -> HTTPError:
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    reason = {403: "Forbidden", 429: "Too Many Requests",
              503: "Service Unavailable"}.get(code, "Error")
    return HTTPError(tw.API, code, reason, headers, None)


class _Scripted:
    """An opener that plays back outcomes, one per request (an exception is
    raised; a dict, list or (payload, headers) pair is served)."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.urls: List[str] = []

    def __call__(self, req, timeout=None):
        self.urls.append(req.full_url)
        out = self.outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        if isinstance(out, tuple):
            return _FakeResponse(out[0], out[1])
        return _FakeResponse(out)


OK = {"batchcomplete": True, "query": {}}


class TestClient(unittest.TestCase):
    """WikiClient: pacing, Retry-After, back-off, what is not retried."""

    def setUp(self):
        self.waits: List[float] = []

    def client(self, opener, delay=7.0):
        return tw.WikiClient("UA-test", delay, opener=opener, sleep=self.waits.append,
                             log=lambda s: None)

    def test_pacing(self):
        c = self.client(_Scripted([OK, OK, OK]))
        for _ in range(3):
            c.get({"action": "query"})
        self.assertEqual(self.waits, [7.0, 7.0])              # none before the first
        self.assertEqual(c.requests, 3)

    def test_retry_after_is_honoured(self):
        c = self.client(_Scripted([_http_error(429, "17"), OK]))
        c.get({"action": "query"})
        self.assertEqual(self.waits, [17.0 + tw.RETRY_MARGIN_S])

    def test_backoff_then_give_up(self):
        c = self.client(_Scripted([_http_error(429)] * tw.MAX_ATTEMPTS))
        with self.assertRaises(tw.FetchError):
            c.get({"action": "query"})
        self.assertEqual(c.requests, tw.MAX_ATTEMPTS)
        self.assertEqual(self.waits, [tw.BACKOFF_429_S * 2 ** i
                                      for i in range(tw.MAX_ATTEMPTS - 1)])

    def test_long_retry_after_stops_at_once(self):
        c = self.client(_Scripted([_http_error(429, "3600")]))
        with self.assertRaises(tw.FetchError) as ctx:
            c.get({"action": "query"})
        self.assertIn("again later", str(ctx.exception))
        self.assertEqual(self.waits, [])

    def test_forbidden_is_not_retried(self):
        c = self.client(_Scripted([_http_error(403)]))
        with self.assertRaises(tw.FetchError) as ctx:
            c.get({"action": "query"})
        self.assertIn("--contact", str(ctx.exception))
        self.assertEqual(c.requests, 1)

    def test_maxlag_uses_retry_after_header(self):
        lagged = ({"error": {"code": "maxlag", "info": "Waiting for a replica"}},
                  {"Retry-After": "3"})
        c = self.client(_Scripted([lagged, OK]))
        c.get({"action": "query"})
        self.assertEqual(self.waits, [3.0 + tw.RETRY_MARGIN_S])

    def test_other_api_errors_are_not_retried(self):
        c = self.client(_Scripted([{"error": {"code": "badvalue", "info": "x"}}]))
        with self.assertRaises(tw.FetchError):
            c.get({"action": "query"})

    def test_malformed_and_network_errors_are_retried(self):
        c = self.client(_Scripted([[], URLError("reset"), OK]))
        c.get({"action": "query"})
        self.assertEqual(self.waits, [tw.BACKOFF_TRANSIENT_S, 2 * tw.BACKOFF_TRANSIENT_S])

    def test_query_continue(self):
        first = {"continue": {"apcontinue": "B", "continue": "-||"},
                 "query": {"allpages": [{"title": "A"}]}}
        second = {"query": {"allpages": [{"title": "B"}]}}
        opener = _Scripted([first, second])
        titles = tw.list_prefix_pages(self.client(opener), "X/")
        self.assertEqual(titles, ["A", "B"])
        self.assertIn("apcontinue=B", opener.urls[1])
        self.assertIn("apfilterredir=nonredirects", opener.urls[0])

    def test_minimum_delay(self):
        with self.assertRaises(ValueError):
            tw.WikiClient("UA-test", 0.1)

    def test_user_agent_never_invents_a_contact(self):
        ua = tw.user_agent(None)
        self.assertIn("no contact given", ua)
        self.assertNotIn("@", ua)
        self.assertIn("someone@example.org", tw.user_agent("someone@example.org"))
        self.assertIn("User:Example", tw.user_agent("User:Example"))
        with self.assertRaises(ValueError):
            tw.user_agent("call me maybe")

    def test_retry_after_formats(self):
        now = datetime(2026, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(tw.retry_after_seconds("Thu, 01 Oct 2026 12:00:30 GMT", now), 30.0)
        self.assertEqual(tw.retry_after_seconds("25"), 25.0)
        self.assertIsNone(tw.retry_after_seconds("soon"))


LIST_PAGE = """Intro text with [[Wikipedia:Vital articles|a link]].
== Physics (1,234 articles) ==
=== Basics (3 articles) ===
# {{Icon|FA}} [[Physics]]
# {{Icon|B}} [[Force]] ([[Newton's laws of motion|laws]])
# {{Icon|C}} [[force]]
* [[File:X.png]] no article here
=== [[Mechanics]] (2/150) ===
# [[classical_mechanics#History|Classical mechanics]]
# ''Nothing linked''
{| class="wikitable"
|-
| [[Kinematics]] || [[Dynamics (mechanics)|Dynamics]] || text
|}
== Chemistry ==
# [[Atom]]
Some line with [[Electron]] outside a list.
"""


class TestWikitext(unittest.TestCase):
    """parse_list_page and its helpers."""

    def test_sections_and_articles(self):
        parsed = tw.parse_list_page(LIST_PAGE)
        self.assertEqual(parsed["sections"], [
            {"path": ["Physics", "Basics"], "articles": ["Physics", "Force"]},
            {"path": ["Physics", "Mechanics"],
             "articles": ["Classical mechanics", "Kinematics", "Dynamics (mechanics)"]},
            {"path": ["Chemistry"], "articles": ["Atom"]},
        ])

    def test_stats_show_what_was_not_read(self):
        st = tw.parse_list_page(LIST_PAGE)["stats"]
        self.assertEqual(st["articles"], 6)
        self.assertEqual(st["duplicates"], 1)                 # [[force]] = [[Force]]
        self.assertEqual(st["list_lines"], 7)
        self.assertEqual(st["list_lines_without_link"], 2)    # File: link, no link
        self.assertEqual(st["table_cells_with_link"], 2)
        self.assertEqual(st["other_lines_with_links"], 1)     # [[Electron]]

    def test_helpers(self):
        self.assertEqual(tw.clean_heading("[[Mechanics]] (2/150)"), "Mechanics")
        self.assertEqual(tw.clean_heading("Physics (1,234 articles)"), "Physics")
        self.assertEqual(tw.clean_heading("{{anchor|x}}Heat ''transfer'' (12)"), "Heat transfer")
        self.assertEqual(tw.normalize_title("quantum_mechanics#History"), "Quantum mechanics")
        self.assertFalse(tw.is_article_link("File:X.png"))
        self.assertFalse(tw.is_article_link(":Category:Physics"))
        self.assertFalse(tw.is_article_link("wikt:force"))
        self.assertTrue(tw.is_article_link("Star Wars: Episode IV"))
        self.assertEqual(tw.slug("Wikipedia:Vital articles/Level/5/Physical sciences/Physics"),
                         "Vital_articles__Level__5__Physical_sciences__Physics")
        self.assertEqual(tw.sample_list_lines(LIST_PAGE, k=2),
                         ["# {{Icon|FA}} [[Physics]]",
                          "# {{Icon|B}} [[Force]] ([[Newton's laws of motion|laws]])"])

    def test_sentences(self):
        text = ("Apoptosis (from Ancient Greek, lit. 'falling off') is a form of cell death. "
                "It occurs in yeast, i.e. Fungi.\n\n== History ==\nIt was named in 1972.")
        self.assertEqual(tw.split_sentences(text), [
            "Apoptosis (from Ancient Greek, lit. 'falling off') is a form of cell death.",
            "It occurs in yeast, i.e. Fungi.",
            "It was named in 1972."])


PREFIX5 = "Wikipedia:Vital articles/Level/5/"
FAKE_PAGES = {
    PREFIX5 + "Arts": "== Arts ==\n# [[Painting]]\n",
    PREFIX5 + "Biology and health sciences/Biology": "== Biology ==\n# [[Cell (biology)]]\n# [[Gene]]\n",
    PREFIX5 + "Mathematics": "== Algebra ==\n# [[Group (mathematics)]]\n",
    PREFIX5 + "Physical sciences/Physics": LIST_PAGE,
    PREFIX5 + "Technology": "== Computing ==\n=== Programming ===\n# [[Python (programming language)]]\n",
}


class _FakeWiki:
    """allpages (two per batch, with continuation) and revisions, over FAKE_PAGES.
    `fail` maps a title to an exception raised on every request for it."""

    def __init__(self, pages=None, fail=None):
        self.pages = dict(FAKE_PAGES if pages is None else pages)
        self.fail = dict(fail or {})
        self.calls: List[str] = []

    def __call__(self, req, timeout=None):
        q = {k: v[0] for k, v in parse_qs(urlparse(req.full_url).query).items()}
        if q.get("list") == "allpages":
            self.calls.append("allpages")
            names = sorted(t for t in self.pages
                           if t.split(":", 1)[1].startswith(q["apprefix"]))
            start = names.index(q["apcontinue"]) if "apcontinue" in q else 0
            batch = names[start:start + 2]
            payload = {"query": {"allpages": [{"ns": 4, "title": t} for t in batch]}}
            if start + 2 < len(names):
                payload["continue"] = {"apcontinue": names[start + 2], "continue": "-||"}
            return _FakeResponse(payload)
        title = q["titles"]
        self.calls.append(title)
        if title in self.fail:
            raise self.fail[title]
        if title not in self.pages:
            return _FakeResponse({"query": {"pages": [{"title": title, "missing": True}]}})
        rev = 1_000 + sorted(self.pages).index(title)
        return _FakeResponse({"query": {"pages": [{
            "pageid": rev, "ns": 4, "title": title, "revisions": [{
                "revid": rev, "timestamp": "2026-10-01T00:00:00Z",
                "slots": {"main": {"content": self.pages[title]}}}]}]}})


class TestDiscover(unittest.TestCase):
    """discover() end to end against _FakeWiki, in a temporary folder."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.snap, self.frame = self.dir / "frame_snapshot.json", self.dir / "frame"
        self.waits: List[float] = []

    def discover(self, wiki, **kw):
        client = tw.WikiClient("UA-test", 7.0, opener=wiki, sleep=self.waits.append,
                               log=lambda s: None)
        return discover(client, snapshot_path=self.snap, frame_dir=self.frame,
                        log=lambda s: None, **kw)

    def test_pins_parses_and_passes_the_locks(self):
        wiki = _FakeWiki()
        snap, stopped = self.discover(wiki)
        self.assertIsNone(stopped)
        self.assertEqual(sorted(snap["pages"]), sorted(t for t in FAKE_PAGES
                                                       if not t.endswith("/Arts")))
        self.assertNotIn(PREFIX5 + "Arts", wiki.calls)        # excluded group: no request
        self.assertEqual(lock_pinned(snap, self.frame), [])
        self.assertEqual(lock_reparse(snap, self.frame), [])
        self.assertEqual(lock_groups(snap)[0], [])
        phys = snap["pages"][PREFIX5 + "Physical sciences/Physics"]
        self.assertEqual(phys["stats"]["articles"], 6)
        self.assertFalse(snap["contact_given"])
        self.assertNotIn("UA-test", json.dumps(snap))         # the agent is never stored

    def test_resume_fetches_no_page_twice(self):
        self.discover(_FakeWiki())
        wiki = _FakeWiki()
        self.discover(wiki)
        self.assertEqual(set(wiki.calls), {"allpages"})

    def test_stop_and_resume(self):
        math = PREFIX5 + "Mathematics"
        snap, stopped = self.discover(_FakeWiki(fail={math: _http_error(429)}))
        self.assertIsNotNone(stopped)
        self.assertIn(PREFIX5 + "Biology and health sciences/Biology", read_snapshot(self.snap)["pages"])
        self.assertNotIn(math, snap["pages"])
        wiki = _FakeWiki()
        snap, stopped = self.discover(wiki)
        self.assertIsNone(stopped)
        self.assertEqual([c for c in wiki.calls if c != "allpages"],
                         [math, PREFIX5 + "Physical sciences/Physics", PREFIX5 + "Technology"])

    def test_tampered_file_fails_l1_and_is_fetched_again(self):
        snap, _ = self.discover(_FakeWiki())
        phys = snap["pages"][PREFIX5 + "Physical sciences/Physics"]
        (self.frame / phys["file"]).write_bytes(b"== Edited by hand ==\n# [[Physics]]\n")
        self.assertTrue(lock_pinned(snap, self.frame))
        wiki = _FakeWiki()
        snap, _ = self.discover(wiki)
        self.assertIn(PREFIX5 + "Physical sciences/Physics", wiki.calls)
        self.assertEqual(lock_pinned(snap, self.frame), [])

    def test_missing_group_fails_l3(self):
        pages = {t: w for t, w in FAKE_PAGES.items() if not t.endswith("/Technology")}
        snap, _ = self.discover(_FakeWiki(pages))
        self.assertEqual(lock_groups(snap)[0], ["technology"])

    def test_parent_navigation_page_passes_l1(self):
        pages = dict(FAKE_PAGES)
        pages[PREFIX5 + "Physical sciences"] = (
            "Navigation: [[Wikipedia:Vital articles/Level/5/Physical sciences/Physics]]\n")
        snap, _ = self.discover(_FakeWiki(pages))
        self.assertEqual(snap["pages"][PREFIX5 + "Physical sciences"]["stats"]["articles"], 0)
        self.assertTrue(is_parent_page(PREFIX5 + "Physical sciences", snap))
        self.assertEqual(lock_pinned(snap, self.frame), [])
        pages[PREFIX5 + "Mathematics"] = "== Algebra ==\n# {{VA|Group}}\n"   # unknown format
        snap, _ = self.discover(_FakeWiki(pages), refetch=True)
        self.assertEqual(lock_pinned(snap, self.frame),
                         [PREFIX5 + "Mathematics: no article parsed - see its first list lines"])

    def test_social_sciences_are_not_kept(self):
        pages = dict(FAKE_PAGES)
        pages[PREFIX5 + "Society and social sciences/Economics"] = "# [[Money]]\n"
        wiki = _FakeWiki(pages)
        snap, _ = self.discover(wiki)
        self.assertNotIn(PREFIX5 + "Society and social sciences/Economics", wiki.calls)
        self.assertIn("Society and social sciences", {d["group"] for d in snap["listed"]})

    def test_both_title_forms_are_listed(self):
        pages = dict(FAKE_PAGES)
        pages["Wikipedia:Vital articles/Level 5/Mathematics/Geometry"] = "# [[Circle]]\n"
        snap, _ = self.discover(_FakeWiki(pages))
        self.assertIn("Wikipedia:Vital articles/Level 5/Mathematics/Geometry", snap["pages"])

    def test_section_counts(self):
        counts = section_counts(tw.parse_list_page(LIST_PAGE)["sections"])
        self.assertEqual(list(counts), ["Physics", "Chemistry"])
        self.assertEqual(counts["Physics"][0], 5)
        self.assertEqual(dict(counts["Physics"][1]), {"Basics": 2, "Mechanics": 3})


# ---------------------------------------------------------------------------
# T2b: a small frame, a seven-domain map, and a fake TextExtracts
# ---------------------------------------------------------------------------

L5 = "Wikipedia:Vital articles/Level 5/"
T2B_PAGES = {
    L5 + "Physical sciences/Physics": (
        "== Mechanics ==\n# [[Force]]\n# [[Energy]]\n# [[List of physical quantities]]\n"
        "# [[Momentum]]\n== Color ==\n=== Specific colors ===\n# [[Red]]\n"),
    L5 + "Physical sciences/Chemistry": "== Basics ==\n# [[Atom]]\n# [[Molecule]]\n",
    L5 + "Biology and health sciences/Biology": (
        "== Cell biology ==\n# [[Cell (biology)]]\n# [[Mitochondrion]]\n# [[Gene]]\n"
        "# [[Mercury (disambiguation)]]\n# [[Ribosome (old title)]]\n"),
    L5 + "Technology": '== <span id="X></span>Energy ==\n# [[Battery]]\n# [[Energy]]\n',
    L5 + "Technology/Computing and communication": (
        "== Computing and information technology ==\n=== Software development ===\n"
        "# [[Python (programming language)]]\n# [[Compiler]]\n"),
    L5 + "Mathematics": ("== Algebra ==\n# [[Group (mathematics)]]\n# [[Ring (mathematics)]]\n"
                         "== Theoretical computer science ==\n# [[Algorithm]]\n"),
}


def _prose(title: str, n: int = 8) -> str:
    """An article's plain text as TextExtracts gives it: a lead, a section,
    and a References section that clean-1 drops."""
    body = " ".join(f"{title} has property number {i}." for i in range(1, n + 1))
    return (f"{title} () is a topic. {body}\n\n\n== History ==\n{title} was studied. "
            f"It was named.\n\n\n== References ==\nA reference.")


T2B_ARTICLES = {t: _prose(t) for t in [
    "Force", "Energy", "Momentum", "Atom", "Molecule", "Cell (biology)", "Mitochondria",
    "Battery", "Python (programming language)", "Compiler", "Group (mathematics)",
    "Algorithm", "Ribosome"]}
T2B_ARTICLES["Gene"] = "A gene is short. It has two sentences."       # too short
T2B_REDIRECTS = {"Mitochondrion": "Mitochondria", "Ribosome (old title)": "Ribosome"}
T2B_DISAMBIGUATION = {"Mercury (disambiguation)"}                    # "Ring (mathematics)" is missing


def t2b_map(pool: Optional[Dict[str, int]] = None, seed: int = 7) -> dict:
    return {
        "format": MAP_FORMAT, "level_prefix": "Vital articles/Level 5/", "seed": seed,
        "pool": pool or {"physics": 3, "chemistry": 2, "biology": 2, "engineering": 1,
                         "cs": 1, "programming": 2, "maths": 1},
        "domains": OrderedDict([
            ("physics", [{"page": "Physical sciences/Physics", "include": [[]],
                          "exclude": [["Color", "Specific colors"]]}]),
            ("chemistry", [{"page": "Physical sciences/Chemistry", "include": [[]],
                            "exclude": []}]),
            ("biology", [{"page": "Biology and health sciences/Biology", "include": [[]],
                          "exclude": []}]),
            ("engineering", [{"page": "Technology", "include": [["Energy"]], "exclude": []}]),
            ("cs", [{"page": "Mathematics", "include": [["Theoretical computer science"]],
                     "exclude": []}]),
            ("programming", [{"page": "Technology/Computing and communication",
                              "include": [["Computing and information technology",
                                           "Software development"]], "exclude": []}]),
            ("maths", [{"page": "Mathematics", "include": [[]],
                        "exclude": [["Theoretical computer science"]]}]),
        ])}


class _FakeExtracts(_FakeWiki):
    """_FakeWiki's list pages, plus prop=extracts for articles.
    `fail` maps an article title to an exception raised on every request."""

    def __init__(self, pages=None, articles=None, fail=None):
        super().__init__(T2B_PAGES if pages is None else pages, fail=fail)
        self.articles = dict(T2B_ARTICLES if articles is None else articles)
        self.extract_calls: List[str] = []

    def __call__(self, req, timeout=None):
        q = {k: v[0] for k, v in parse_qs(urlparse(req.full_url).query).items()}
        if q.get("prop") != "extracts|revisions|pageprops":
            return super().__call__(req, timeout)
        title = q["titles"]
        self.extract_calls.append(title)
        if title in self.fail:
            raise self.fail[title]
        query: dict = {}
        target = T2B_REDIRECTS.get(title, title)
        if target != title:
            query["redirects"] = [{"from": title, "to": target}]
        if target not in self.articles and target not in T2B_DISAMBIGUATION:
            query["pages"] = [{"title": target, "missing": True}]
            return _FakeResponse({"query": query})
        page = {"pageid": 5000 + len(target), "ns": 0, "title": target,
                "extract": self.articles.get(target, f"{target} may refer to: many things."),
                "revisions": [{"revid": 9000 + len(target), "timestamp": "2026-10-01T00:00:00Z"}]}
        if target in T2B_DISAMBIGUATION:
            page["pageprops"] = {"disambiguation": ""}
        query["pages"] = [page]
        return _FakeResponse({"query": query})


class TestCollect(unittest.TestCase):
    """T2b: map validation, frames, seeded order, collection, resume, LOCKs."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.waits: List[float] = []
        client = self.client(_FakeExtracts())
        self.snap, stopped = discover(client, snapshot_path=self.dir / "frame_snapshot.json",
                                      frame_dir=self.dir / "frame", log=lambda s: None)
        assert stopped is None
        self.pool_path, self.articles = self.dir / "pool.json", self.dir / "articles"

    def client(self, opener):
        return tw.WikiClient("UA-test", 7.0, opener=opener, sleep=self.waits.append,
                             log=lambda s: None)

    def collect(self, wiki, fmap=None):
        return collect(self.client(wiki), fmap or t2b_map(), self.snap,
                       pool_path=self.pool_path, articles_dir=self.articles,
                       log=lambda s: None)

    def test_map_validation(self):
        self.assertEqual(validate_map(t2b_map(), self.snap), [])
        bad = t2b_map()
        bad["domains"]["maths"][0]["exclude"] = [["Theoretical computer sciences"]]   # typo
        bad["domains"]["cs"][0]["page"] = "Mathematics/Computing"
        del bad["domains"]["programming"]
        fails = validate_map(bad, self.snap)
        self.assertTrue(any("matches no section" in m for m in fails))
        self.assertTrue(any("not in the pinned frame" in m for m in fails))
        self.assertTrue(any(m.startswith("programming: no rule") for m in fails))

    def test_frames(self):
        frames, repeats = domain_frames(t2b_map(), self.snap)
        titles = {d: [a["title"] for a in arts] for d, arts in frames.items()}
        self.assertNotIn("Red", titles["physics"])                       # excluded section
        self.assertEqual(titles["engineering"], ["Battery"])            # span heading matched;
        self.assertEqual(repeats, 1)                                    # "Energy" kept by physics
        self.assertEqual(titles["cs"], ["Algorithm"])
        self.assertNotIn("Algorithm", titles["maths"])

    def test_seeded_order_is_fixed_across_platforms(self):
        frame = [{"title": t} for t in ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta",
                                        "Eta", "Theta", "Iota", "Kappa"]]
        order = [a["title"] for a in shuffled_order(frame, 20261001, "physics")]
        self.assertEqual(order, ["Gamma", "Zeta", "Epsilon", "Eta", "Delta", "Beta",
                                 "Theta", "Iota", "Kappa", "Alpha"])

    def test_collects_and_passes_the_locks(self):
        wiki = _FakeExtracts()
        pool, stopped = self.collect(wiki)
        self.assertIsNone(stopped)
        self.assertNotIn("List of physical quantities", wiki.extract_calls)   # never fetched
        self.assertEqual(lock_sample(pool, t2b_map(), self.snap), [])
        self.assertEqual(lock_provenance_t2(pool, self.articles), [])
        self.assertEqual(lock_clean(pool, self.articles), [])
        self.assertEqual(lock_counts(pool), [])
        phys = [e for e in pool["domains"]["physics"]["entries"] if e["status"] == "collected"]
        art = json.loads((self.articles / phys[0]["file"]).read_text(encoding="utf-8"))
        self.assertEqual(art["license"], LICENSE)
        self.assertTrue(art["permalink"].endswith(f"oldid={art['revision']}"))
        first = art["clean"]["sections"][0]["sentences"][0]
        self.assertNotIn("()", first)                                    # clean-1 C2
        self.assertNotIn(["References"], [s["path"] for s in art["clean"]["sections"]])

    def test_skips_are_logged_with_reasons(self):
        fmap = t2b_map(pool={"physics": 3, "chemistry": 2, "biology": 5, "engineering": 1,
                             "cs": 1, "programming": 2, "maths": 2})
        pool, _ = self.collect(_FakeExtracts(), fmap)
        bio = {e.get("title", e["title_listed"]): e for e in pool["domains"]["biology"]["entries"]}
        self.assertEqual(bio["Gene"]["reason"], "too short")
        self.assertEqual(bio["Mercury (disambiguation)"]["reason"], "disambiguation")
        self.assertEqual(bio["Mitochondria"]["status"], "collected")      # via a redirect
        maths = {e["title_listed"]: e for e in pool["domains"]["maths"]["entries"]}
        self.assertEqual(maths["Ring (mathematics)"]["reason"], "missing")
        self.assertEqual(lock_counts(pool), ["biology: 3/5 collected", "maths: 1/2 collected"])
        art = json.loads((self.articles / bio["Mitochondria"]["file"]).read_text(encoding="utf-8"))
        self.assertEqual(art["redirected_from"], "Mitochondrion")

    def test_duplicate_after_redirect(self):
        arts = dict(T2B_ARTICLES)
        arts["Ribosome"] = _prose("Ribosome")
        redirects = dict(T2B_REDIRECTS)
        T2B_REDIRECTS["Gene"] = "Ribosome"                     # two listed titles, one article
        self.addCleanup(lambda: (T2B_REDIRECTS.clear(), T2B_REDIRECTS.update(redirects)))
        fmap = t2b_map(pool={"physics": 3, "chemistry": 2, "biology": 5, "engineering": 1,
                             "cs": 1, "programming": 2, "maths": 1})
        pool, _ = self.collect(_FakeExtracts(articles=arts), fmap)
        reasons = [e.get("reason") for e in pool["domains"]["biology"]["entries"]]
        self.assertIn("duplicate after redirect", reasons)

    def test_resume_makes_no_new_requests(self):
        self.collect(_FakeExtracts())
        wiki = _FakeExtracts()
        self.collect(wiki)
        self.assertEqual(wiki.extract_calls, [])

    def test_stop_and_resume(self):
        pool, stopped = self.collect(_FakeExtracts(fail={"Compiler": _http_error(429),
                                                         "Python (programming language)":
                                                         _http_error(429)}))
        self.assertIsNotNone(stopped)
        pool, stopped = self.collect(_FakeExtracts())
        self.assertIsNone(stopped)
        self.assertEqual(lock_sample(pool, t2b_map(), self.snap), [])
        self.assertEqual(lock_counts(pool), [])

    def test_a_different_map_is_refused(self):
        self.collect(_FakeExtracts())
        with self.assertRaises(SystemExit):
            self.collect(_FakeExtracts(), t2b_map(seed=8))

    def test_tampering_is_caught(self):
        pool, _ = self.collect(_FakeExtracts())
        e = next(e for e in pool["domains"]["chemistry"]["entries"] if e["status"] == "collected")
        path = self.articles / e["file"]
        art = json.loads(path.read_text(encoding="utf-8"))
        art["clean"]["sections"][0]["sentences"][0] = "Edited by hand."
        data = (json.dumps(art, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode()
        path.write_bytes(data)
        self.assertTrue(lock_provenance_t2(pool, self.articles))        # file sha changed
        e["sha256"] = sha256_bytes(data)
        self.assertTrue(lock_clean(pool, self.articles))                 # clean-1 disagrees

    def test_article_filenames_are_windows_safe(self):
        self.assertEqual(article_filename("cs", 7, "Inc."), "cs/r0007_Inc.json")
        self.assertEqual(article_filename("cs", 8, "Stack (abstract data type)"),
                         "cs/r0008_Stack_-abstract_data_type.json")
        long = article_filename("maths", 3, "A" * 300)
        self.assertLessEqual(len(long), len("maths/r0003_") + 80 + len(".json"))


def run_tests() -> int:
    say("=" * 78)
    say("  TRIAGE - Phase T, step T2 - regression tests (--test)")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for case in (TestClient, TestWikitext, TestDiscover, TestCollect):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    say("")
    say(f"  {result.testsRun} tests, {len(result.failures)} failures, "
        f"{len(result.errors)} errors, {len(result.skipped)} skipped")
    return 0 if result.wasSuccessful() else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--test", action="store_true", help="run the regression tests only")
    ap.add_argument("--discover", action="store_true",
                    help="T2a: list, pin and parse the Vital Articles Level 5 list pages")
    ap.add_argument("--collect", action="store_true",
                    help="T2b: sample every domain's frame and collect full articles; "
                         "resumes where an earlier run stopped")
    ap.add_argument("--contact", default=None,
                    help="OPTIONAL contact for Wikimedia's User-Agent policy: an email "
                         "address, an http(s) URL, or 'User:Name'. Without it the run "
                         f"waits {tw.DELAY_UNIDENTIFIED_S:g} s between requests; with it, "
                         f"{tw.DELAY_IDENTIFIED_S:g} s. Nothing is filled in for you.")
    ap.add_argument("--user-agent", default=None,
                    help="a complete User-Agent string; overrides --contact")
    ap.add_argument("--delay", type=float, default=None,
                    help=f"seconds between requests (default {tw.DELAY_UNIDENTIFIED_S:g}, "
                         f"or {tw.DELAY_IDENTIFIED_S:g} with --contact)")
    ap.add_argument("--refetch", action="store_true",
                    help="--discover only: fetch every list page again, even those "
                         "already pinned")
    args = ap.parse_args()
    if args.test:
        sys.exit(run_tests())
    if args.discover == args.collect:
        ap.error("choose exactly one of --test, --discover, --collect")
    try:
        agent = args.user_agent or tw.user_agent(args.contact)
    except ValueError as exc:
        ap.error(str(exc))
    delay = args.delay if args.delay is not None else (
        tw.DELAY_IDENTIFIED_S if args.contact else tw.DELAY_UNIDENTIFIED_S)
    if delay < tw.MIN_DELAY_S:
        ap.error(f"--delay must be at least {tw.MIN_DELAY_S:g} s")
    saved_in = SNAPSHOT_PATH if args.discover else POOL_PATH
    try:
        if args.discover:
            sys.exit(run_discover(agent, delay, args.refetch,
                                  contact_given=bool(args.contact or args.user_agent)))
        sys.exit(run_collect(agent, delay))
    except KeyboardInterrupt:
        print(f"\nInterrupted. Everything fetched before the interruption is saved in "
              f"{saved_in}; run the same command again to resume.")
        sys.exit(130)


if __name__ == "__main__":
    main()