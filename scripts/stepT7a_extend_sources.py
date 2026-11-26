r"""
Phase T, step T7a: extend the source pool to v1.0's size (D38)
==============================================================

v1.0 holds 2,500 items (D6), and its grounded items come one per pool article
(D12, D13). The composition approved on 2026-11-12 (D38, D39;
claude/stepT7-composition.md section 3) therefore needs these many *collected*
articles per domain:

    biology 352, chemistry 179, computer science 179, engineering 179,
    mathematics 179, physics 179, programming 109 (its whole frame)

T2b collected 360 (biology 90, every other domain 45), so about 996 more are
needed. The template walk of T3c (ranks 46 upwards) reads the same articles, so
it needs no fetch of its own.

Why this is a new script, and what it does not do
-------------------------------------------------
Old step scripts are not edited, and T2 is complete. This script **imports**
`scripts\stepT2_collect_sources.py` and calls its own sampler, its own
collector and its own four LOCKs, so the seeded order, the fetching, the
cleaning and the provenance rules are exactly T2's, not a second
implementation. It refuses to run if that file's code digest is not the pinned
one.

The seeded order is prefix-stable: `shuffled_order` sorts a domain's frame by
title and shuffles it with `"techqa-T2b:<seed>:<domain>"`, a pure function of
frame, seed and domain. Raising a target cannot move an article already
collected; it only walks further down the same list. This script proves that in
two ways before fetching anything: the new map differs from T2's **in the
target counts and in nothing else** (canonical JSON of both maps with `pool`
removed must be identical), and no target is ever lowered.

What it writes
--------------
    data\techqa\sources\frame_map_t7.json   T2's map with the new targets, once
    data\techqa\sources\pool_t2.json        a copy of T2's pool.json, once
    data\techqa\sources\pool_t2.sha256      a copy of T2's manifest, once
    data\techqa\sources\t7a_extend.json     this step's own record
    data\techqa\sources\pool.json           extended in place by T2's collector
    data\techqa\sources\articles\...        the new articles
    data\techqa\sources\pool.sha256         rebuilt over the extended pool

`frame_map.json` is **not** touched: the map T2 ran with stays as it was, and
its digest still matches T2's report. pool.json's header is rewritten once, to
the new map's digest and the new targets, so that T2's collector recognises its
own pool and resumes instead of refusing.

Modes
-----
    --test      regression tests; no network, no files outside a temp dir
    --plan      read-only: what would be fetched, and how long it takes
    --extend    do it; resumes after an interruption, saves after every article

Programming is special, and it is said here in advance
------------------------------------------------------
Programming's frame holds 109 articles in all, so its target is its whole
frame. Any article that is list-like, missing, too short or a duplicate after a
redirect is skipped by T2's rules, and there is nothing further down the list to
replace it. Its collected count will therefore be 109 minus its skips, and T2's
L8 ("every domain's pool is full") will report that gap. That is recorded as an
expected outcome, not a failure: under D38 any grounded shortfall in programming
goes to that domain's executed items, which have no ceiling. For every other
domain an L8 gap is a failure, because their frames are ten times their targets.

A6: the report prints counts, per-domain numbers and skip reasons, and no article
title. The collector's own line per article, which names it, goes to the screen
and is appended to outputs\\stepT7a_extend_log.txt instead.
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
from typing import Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from src import config                                                  # noqa: E402
from src import techqa                                                  # noqa: E402

t2 = importlib.import_module("stepT2_collect_sources")

# ---------------------------------------------------------------------------
# Pins
# ---------------------------------------------------------------------------

# sha256 of scripts/stepT2_collect_sources.py with CRLF turned into LF and
# trailing newlines removed, so an editor's line endings do not matter.
T2_CODE_SHA256 = "49ca832eebf1d5685f0e9bc0fb838ec028034e6d4fda836aa2daf4dd25eeb2d6"

# pool.json as T2b left it, and the two digests it records.
POOL_T2_SHA256 = "ca842a53da1f6391d75777999c49f3c19f60d6247e53a8c969f48ad09edea2d7"
MAP_T2_SHA256 = "a960c02489c61c14be70b451c8e1d5111cc7613769f7cf5c63333de582fe7f16"
FRAME_T2_SHA256 = "f4bf7d6f522ab8b04166424b7f55db62fdd5403e1cda413cc7290d2193e1c26d"

# T2b's targets, as a LOCK on which pool this extends.
T2_TARGETS = {"physics": 45, "chemistry": 45, "biology": 90, "engineering": 45,
              "cs": 45, "programming": 45, "maths": 45}

# D38: v1.0's grounded items per domain = collected articles per domain.
TARGETS = {"physics": 179, "chemistry": 179, "biology": 352, "engineering": 179,
           "cs": 179, "programming": 109, "maths": 179}

# Domains whose frame is their target, so a shortfall is expected, not a failure.
FRAME_IS_TARGET = ("programming",)

DECISION = ("D38, D39 (Ankur, 2026-11-12), claude/stepT7-composition.md section 3; "
            "size D6, cap D37")
RECORD_FORMAT = "techqa-t7a-extend/1"
PREREG = "claude/stepT7-composition.md"

_lines: List[str] = []
_echo = [True]


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(what: str) -> None:
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T7a: {what}")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        + f"   python {sys.version.split()[0]}")
    say("=" * 78)


class Stop(RuntimeError):
    """A refusal: nothing was fetched or written."""


@dataclass(frozen=True)
class Paths:
    sources: Path = techqa.TECHQA_DIR / "sources"
    out_dir: Path = config.OUT_DIR

    @property
    def map_t2(self) -> Path:
        return self.sources / "frame_map.json"

    @property
    def map_t7(self) -> Path:
        return self.sources / "frame_map_t7.json"

    @property
    def snapshot(self) -> Path:
        return self.sources / "frame_snapshot.json"

    @property
    def frame(self) -> Path:
        return self.sources / "frame"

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
    def manifest_t2(self) -> Path:
        return self.sources / "pool_t2.sha256"

    @property
    def articles(self) -> Path:
        return self.sources / "articles"

    @property
    def record(self) -> Path:
        return self.sources / "t7a_extend.json"

    def report(self, mode: str) -> Path:
        return self.out_dir / f"stepT7a_{mode}.txt"

    @property
    def progress(self) -> Path:
        return self.out_dir / "stepT7a_extend_log.txt"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def default_pins() -> Dict[str, str]:
    return {"t2_code": T2_CODE_SHA256, "pool_t2": POOL_T2_SHA256,
            "map_t2": MAP_T2_SHA256, "frame": FRAME_T2_SHA256}


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")
                          .rstrip(b"\n")).hexdigest()


def json_bytes(obj) -> bytes:
    text = json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    return text.encode("utf-8")


def collected(info: dict) -> int:
    return sum(e["status"] == "collected" for e in info["entries"])


def skipped(info: dict) -> List[dict]:
    return [e for e in info["entries"] if e["status"] == "skipped"]


def map_without_targets(fmap: dict) -> str:
    """The map's identity apart from its target counts."""
    return t2.canonical_sha({k: v for k, v in fmap.items() if k != "pool"})


def extended_map(fmap: dict, targets: Dict[str, int] = None) -> dict:
    """T2's map with v1.0's targets. Every other field is left untouched."""
    targets = TARGETS if targets is None else targets
    out = dict(fmap)
    out["pool"] = dict(targets)
    return out


# ---------------------------------------------------------------------------
# The proof that only the targets changed
# ---------------------------------------------------------------------------

def order_is_prefix_stable(frames, fmap_old: dict, fmap_new: dict) -> List[str]:
    """The seeded order does not depend on the targets: for every domain the
    order under the new map is the same list as under the old one."""
    bad = []
    for d, arts in frames.items():
        a = [x["title"] for x in t2.shuffled_order(arts, fmap_old["seed"], d)]
        b = [x["title"] for x in t2.shuffled_order(arts, fmap_new["seed"], d)]
        if a != b:
            bad.append(f"{d}: the seeded order changed")
    return bad


def check_only_targets_changed(fmap_old: dict, fmap_new: dict,
                              targets: Dict[str, int] = None) -> List[str]:
    targets = TARGETS if targets is None else targets
    bad = []
    if map_without_targets(fmap_old) != map_without_targets(fmap_new):
        bad.append("the new map differs from T2's in more than the target counts")
    if set(fmap_old.get("pool", {})) != set(fmap_new.get("pool", {})):
        bad.append("the new map covers other domains than T2's")
    for d, old in sorted(fmap_old.get("pool", {}).items()):
        new = fmap_new.get("pool", {}).get(d)
        if new is None:
            continue
        if new < old:
            bad.append(f"{d}: the target would fall from {old} to {new}")
        if new != targets.get(d):
            bad.append(f"{d}: target {new} is not D38's {targets.get(d)}")
    return bad


# ---------------------------------------------------------------------------
# Reading and checking the state
# ---------------------------------------------------------------------------

@dataclass
class State:
    fmap: dict                    # T2's map, as on disk
    fmap7: dict                   # the same map with v1.0's targets
    snapshot: dict
    pool: dict
    frames: "Dict[str, List[dict]]"
    stage: str                    # "t2" before the first extend, "t7" after
    pool_sha: str


def load_state(paths: Paths, targets: Dict[str, int] = None,
               pins: Dict[str, str] = None) -> State:
    """Read the map, the frame snapshot and the pool, and check every pin.

    Accepts exactly two states: the pool as T2b left it, or a pool this step
    has already re-headed (so --extend resumes after an interruption).
    """
    targets = TARGETS if targets is None else targets
    pins = pins or default_pins()
    t2_file = Path(t2.__file__)
    got = code_digest(t2_file)
    if pins["t2_code"] and got != pins["t2_code"]:
        raise Stop(f"{t2_file.name} has code digest {got[:16]}..., pinned "
                   f"{pins['t2_code'][:16]}...: the sampler this step reuses is not the "
                   f"audited one")
    for p in (paths.map_t2, paths.snapshot, paths.pool):
        if not p.is_file():
            raise Stop(f"{p} is missing")
    fmap = json.loads(paths.map_t2.read_text(encoding="utf-8"))
    snapshot = json.loads(paths.snapshot.read_text(encoding="utf-8"))
    pool = json.loads(paths.pool.read_text(encoding="utf-8"))
    if pool.get("format") != t2.POOL_FORMAT:
        raise Stop(f"{paths.pool.name} is not a {t2.POOL_FORMAT} file")
    if pins["map_t2"] and t2.canonical_sha(fmap) != pins["map_t2"]:
        raise Stop(f"{paths.map_t2.name} is not the map T2b ran with "
                   f"({t2.canonical_sha(fmap)[:16]}..., pinned {pins['map_t2'][:16]}...)")
    if pins["frame"] and pool.get("frame_sha256") != pins["frame"]:
        raise Stop(f"{paths.pool.name} was built from another frame")
    if t2.frame_identity(snapshot) != pool.get("frame_sha256"):
        raise Stop(f"{paths.snapshot.name} is not the frame {paths.pool.name} was built "
                   f"from")
    fmap7 = extended_map(fmap, targets)
    pool_sha = file_sha(paths.pool)
    on_disk = {d: info.get("target") for d, info in pool["domains"].items()}
    if pool.get("map_sha256") == t2.canonical_sha(fmap):
        stage = "t2"
        if on_disk != dict(fmap["pool"]):
            raise Stop(f"{paths.pool.name} carries T2's map digest but targets "
                       f"{on_disk}, not the map's {dict(fmap['pool'])}")
        if pins["pool_t2"] and pool_sha != pins["pool_t2"]:
            raise Stop(f"{paths.pool.name} has sha256 {pool_sha[:16]}..., pinned "
                       f"{pins['pool_t2'][:16]}...: this is not the pool T2b wrote")
    elif pool.get("map_sha256") == t2.canonical_sha(fmap7):
        stage = "t7"
        if on_disk != dict(targets):
            raise Stop(f"{paths.pool.name} carries this step's map digest but targets "
                       f"{on_disk}, not D38's {dict(targets)}")
        if not paths.pool_t2.is_file():
            raise Stop(f"{paths.pool.name} was already re-headed but "
                       f"{paths.pool_t2.name} is missing: T2's pool must be kept")
        if pins["pool_t2"] and file_sha(paths.pool_t2) != pins["pool_t2"]:
            raise Stop(f"{paths.pool_t2.name} is not the pool T2b wrote")
    else:
        raise Stop(f"{paths.pool.name} records map digest "
                   f"{str(pool.get('map_sha256'))[:16]}..., which is neither T2b's nor "
                   f"this step's: nothing is mixed with another sample")
    bad = check_only_targets_changed(fmap, fmap7, targets)
    if bad:
        raise Stop("the new map is not T2's map with new targets: " + "; ".join(bad))
    fails = (t2.lock_pinned(snapshot, paths.frame) + t2.lock_reparse(snapshot, paths.frame)
             + t2.validate_map(fmap, snapshot))
    if fails:
        raise Stop("L4 failed on the frame or the map: " + "; ".join(fails[:3]))
    frames, _ = t2.domain_frames(fmap, snapshot)
    bad = order_is_prefix_stable(frames, fmap, fmap7)
    if bad:
        raise Stop("; ".join(bad))
    for d, arts in frames.items():
        if len(arts) != pool["domains"][d]["frame_size"]:
            raise Stop(f"{d}: the frame now holds {len(arts)} articles, not the "
                       f"{pool['domains'][d]['frame_size']} the pool records")
        if targets[d] > len(arts):
            raise Stop(f"{d}: target {targets[d]} is larger than its frame "
                       f"({len(arts)} articles)")
    return State(fmap=fmap, fmap7=fmap7, snapshot=snapshot, pool=pool, frames=frames,
                 stage=stage, pool_sha=pool_sha)


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------

def plan_rows(st: State, targets: Dict[str, int] = None) -> List[dict]:
    targets = TARGETS if targets is None else targets
    rows = []
    for d in t2.DOMAIN_ORDER if hasattr(t2, "DOMAIN_ORDER") else sorted(st.pool["domains"]):
        info = st.pool["domains"][d]
        have = collected(info)
        want = targets[d]
        decided = len(info["entries"])
        left = len(st.frames[d]) - decided
        rows.append({"domain": d, "frame": len(st.frames[d]), "have": have,
                     "target": want, "fetch": max(0, want - have),
                     "decided": decided, "ranks_left": left,
                     "skips": len(skipped(info)),
                     "headroom": left - max(0, want - have)})
    return rows


def minutes_for(fetch: int, delay: float) -> int:
    """T2's own estimate: 5 % over the fetch count, for skips and retries."""
    return max(1, round(fetch * 1.05 * delay / 60))


def report_plan(st: State, rows: List[dict], delay: float) -> None:
    say("")
    say("  WHAT v1.0 NEEDS (D38: one grounded item per collected article)")
    say("    domain        frame  have  target  to fetch  ranks left  headroom")
    for r in rows:
        head = ("frame is the target" if r["domain"] in FRAME_IS_TARGET
                else f"{r['headroom']:>8d}")
        say(f"    {r['domain']:<12} {r['frame']:6,d} {r['have']:5d} {r['target']:7d} "
            f"{r['fetch']:9d} {r['ranks_left']:11d}  {head}")
    total = sum(r["fetch"] for r in rows)
    say(f"    {'total':<12} {'':6} {sum(r['have'] for r in rows):5d} "
        f"{sum(r['target'] for r in rows):7d} {total:9d}")
    say("")
    say(f"  TIME  one request every {delay:g} s: about {minutes_for(total, delay)} minutes "
        f"of unattended running")
    say("        progress is saved after every article; the same command resumes")
    for d in FRAME_IS_TARGET:
        r = next(x for x in rows if x["domain"] == d)
        say("")
        say(f"  {d.upper()}  its frame holds {r['frame']} articles and its target is "
            f"all of them.")
        say(f"        {r['skips']} skipped so far; every further skip lowers the "
            f"final count, and")
        say(f"        under D38 that shortfall goes to {d}'s executed items, not "
            f"elsewhere.")


# ---------------------------------------------------------------------------
# The extension
# ---------------------------------------------------------------------------

def reheaded(pool: dict, fmap7: dict, targets: Dict[str, int] = None) -> dict:
    """T2's pool with this step's map digest and targets. Entries untouched."""
    targets = TARGETS if targets is None else targets
    out = json.loads(json.dumps(pool))                     # a copy, same key order
    out["map_sha256"] = t2.canonical_sha(fmap7)
    for d, info in out["domains"].items():
        info["target"] = targets[d]
    return out


def record_bytes(st: State, rows: List[dict], pool_after: dict, stopped: Optional[str],
                 locks: Dict[str, List[str]], expected: List[str],
                 pool_t2_sha: str, targets: Dict[str, int] = None) -> bytes:
    return json_bytes({
        "format": RECORD_FORMAT, "prereg": PREREG, "decision": DECISION,
        "written": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": {"stepT2_collect_sources.py": code_digest(Path(t2.__file__)),
                   "frame_map.json": t2.canonical_sha(st.fmap),
                   "frame_map_t7.json": t2.canonical_sha(st.fmap7),
                   "pool_t2.json": pool_t2_sha,
                   "frame_sha256": st.pool["frame_sha256"]},
        "targets": dict(TARGETS if targets is None else targets),
        "t2_targets": dict(st.fmap["pool"]),
        "before": {r["domain"]: r["have"] for r in rows},
        "after": {d: collected(i) for d, i in pool_after["domains"].items()},
        "skipped": {d: len(skipped(i)) for d, i in pool_after["domains"].items()},
        "stopped": stopped,
        "locks": {k: v for k, v in locks.items()},
        "expected_shortfall": expected,
        "note": ("T2b's sampler, collector and LOCKs were reused unchanged; the only "
                 "difference from T2b is the target counts, proved field by field "
                 "before any fetch. frame_map.json was not touched"),
    })


def run_extend(paths: Optional[Paths] = None, delay: Optional[float] = None,
               agent: Optional[str] = None, opener: Optional[Callable] = None,
               sleep: Optional[Callable[[float], None]] = None,
               targets: Dict[str, int] = None, pins: Dict[str, str] = None) -> int:
    paths = paths or Paths()
    targets = TARGETS if targets is None else targets
    pins = pins or default_pins()
    import src.techqa_wiki as tw
    delay = tw.DELAY_UNIDENTIFIED_S if delay is None else delay
    agent = agent or tw.user_agent(None)
    banner("extend the source pool to v1.0's size (D38)")
    try:
        st = load_state(paths, targets, pins)
        say(f"  stage    : {st.stage}  (pool.json as "
            f"{'T2b left it' if st.stage == 't2' else 'this step re-headed it'})")
        say(f"  map      : frame_map.json  {t2.canonical_sha(st.fmap)[:16]}...  "
            f"(not modified)")
        say(f"  new map  : frame_map_t7.json  {t2.canonical_sha(st.fmap7)[:16]}...  "
            f"(T2's map, new targets only)")
        say(f"  frame    : {len(st.snapshot['pages'])} pinned list pages, "
            f"{st.pool['frame_sha256'][:16]}...")
        say("  PROOF    - the new map differs from T2's in the target counts and nothing "
            "else")
        say("           - no target is lowered, and none exceeds its frame")
        say("           - the seeded order is unchanged for every domain, so every article "
            "already")
        say("             collected keeps its rank")
        rows = plan_rows(st, targets)
        report_plan(st, rows, delay)
        # write the records that must exist before anything is fetched
        if not paths.map_t7.is_file():
            t2.write_atomic(paths.map_t7, json_bytes(st.fmap7))
        elif json.loads(paths.map_t7.read_text(encoding="utf-8")) != st.fmap7:
            raise Stop(f"{paths.map_t7.name} exists with other content")
        if not paths.pool_t2.is_file():
            # load_state has pinned pool.json's bytes, and write_atomic is atomic
            t2.write_atomic(paths.pool_t2, paths.pool.read_bytes())
        if paths.manifest.is_file() and not paths.manifest_t2.is_file():
            t2.write_atomic(paths.manifest_t2, paths.manifest.read_bytes())
        if st.stage == "t2":
            t2.write_atomic(paths.pool, json_bytes(reheaded(st.pool, st.fmap7, targets)))
            say("")
            say(f"  pool.json re-headed to the new map digest and targets; T2's own copy "
                f"is {paths.pool_t2.name}")
        say("")
        say("  COLLECTING  (T2b's collector, resuming; progress saved after every article)")
        say(f"              one line per article goes to {paths.progress.name}, not to "
            f"this report")
        trail: List[str] = []

        def progress(message: str = "") -> None:
            """The collector's own per-article lines: to the screen and to a file.

            They name every article, so they stay out of the report that goes
            into the chat (A6: reports print counts).
            """
            if _echo[0]:
                print(message, flush=True)
            trail.append(message)

        client = tw.WikiClient(agent, delay, opener=opener, sleep=sleep, log=progress)
        pool_after, stopped = t2.collect(client, st.fmap7, st.snapshot,
                                         pool_path=paths.pool, articles_dir=paths.articles,
                                         log=progress)
        if trail:
            paths.progress.parent.mkdir(parents=True, exist_ok=True)
            with paths.progress.open("a", encoding="utf-8") as fh:
                fh.write(f"# {datetime.now():%Y-%m-%d %H:%M:%S}  T7a --extend\n")
                fh.write("\n".join(trail) + "\n")
        if stopped:
            say(f"  STOPPED  : {stopped}")
            say("             everything collected so far is saved; run the same command "
                "again to resume")
        locks = {"L5 seeded order": t2.lock_sample(pool_after, st.fmap7, st.snapshot),
                 "L6 provenance": t2.lock_provenance_t2(pool_after, paths.articles),
                 "L7 cleaning": t2.lock_clean(pool_after, paths.articles),
                 "L8 pools full": t2.lock_counts(pool_after)}
        expected = [m for m in locks["L8 pools full"]
                    if m.split(":")[0] in FRAME_IS_TARGET]
        say("")
        say("  AFTER")
        say("    domain        target  collected  skipped  short")
        for d, info in pool_after["domains"].items():
            n = collected(info)
            say(f"    {d:<12} {info['target']:7d} {n:10d} {len(skipped(info)):8d} "
                f"{max(0, info['target'] - n):6d}")
        say("")
        say("  LOCKS (T2b's own, re-run over the extended pool)")
        for name, fails in locks.items():
            unexpected = [m for m in fails if m not in expected]
            if not fails:
                say(f"    {name:<18} PASS")
            elif not unexpected:
                say(f"    {name:<18} PASS but for the expected shortfall: "
                    f"{'; '.join(expected)}")
            else:
                say(f"    {name:<18} FAIL  {'; '.join(unexpected[:3])}")
        files = sorted(e["file"] for info in pool_after["domains"].values()
                       for e in info["entries"] if e["status"] == "collected")
        def rel(path: Path) -> str:
            try:
                return path.relative_to(REPO_ROOT).as_posix()
            except ValueError:                               # a test tree
                return path.as_posix()

        manifest = [f"{file_sha(p)}  {rel(p)}"
                    for p in (paths.map_t2, paths.map_t7, paths.snapshot, paths.pool)
                    if p.is_file()]
        manifest += [f"{file_sha(paths.articles / f)}  {rel(paths.articles / f)}"
                     for f in files if (paths.articles / f).is_file()]
        t2.write_atomic(paths.manifest, ("\n".join(manifest) + "\n").encode("utf-8"))
        t2.write_atomic(paths.record,
                        record_bytes(st, rows, pool_after, stopped, locks, expected,
                                     file_sha(paths.pool_t2), targets))
        bad = [m for name, fails in locks.items() for m in fails if m not in expected]
        say("")
        say(f"  FILES  pool.json  {file_sha(paths.pool)[:16]}...  "
            f"({sum(collected(i) for i in pool_after['domains'].values())} articles)")
        say(f"         pool.sha256 rebuilt over {len(files)} articles")
        say(f"         t7a_extend.json  {file_sha(paths.record)[:16]}...")
        say("")
        if stopped:
            say("  NEXT   run the same command again to resume, then send this report")
            result = "INCOMPLETE - resume"
        elif bad:
            say("  NEXT   send this report to Claude; a LOCK failed and nothing is drafted "
                "from this pool until it is understood")
            result = "LOCK FAILED"
        else:
            say("  NEXT   send this report to Claude. The template walk (ranks 46 up) and "
                "the")
            say("         grounded packets both read this pool, so drafting starts from it")
            result = "EXTENDED"
        say("=" * 78)
        say(f"  RESULT: {result}")
        say("=" * 78)
        save_report(paths.report("extend"))
        return 0 if result == "EXTENDED" else (1 if result == "LOCK FAILED" else 3)
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        save_report(paths.report("extend"))
        return 2


def run_plan(paths: Optional[Paths] = None, delay: Optional[float] = None,
             targets: Dict[str, int] = None, pins: Dict[str, str] = None) -> int:
    paths = paths or Paths()
    import src.techqa_wiki as tw
    delay = tw.DELAY_UNIDENTIFIED_S if delay is None else delay
    banner("plan the extension of the source pool (D38) - nothing is written")
    try:
        st = load_state(paths, targets, pins)
        say(f"  stage    : {st.stage}")
        say(f"  map      : frame_map.json  {t2.canonical_sha(st.fmap)[:16]}...")
        say(f"  new map  : {t2.canonical_sha(st.fmap7)[:16]}...  (targets only)")
        rows = plan_rows(st, targets)
        report_plan(st, rows, delay)
        say("")
        say("  Nothing was written. --extend does it.")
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

class _Tree:
    """A whole sources directory: a frame snapshot, a map, a pool, articles."""

    def __init__(self, root: Path, targets=None):
        self.root = root
        self.domains = tuple(techqa.DOMAINS)
        self.sources = root / "data" / "techqa" / "sources"
        self.sources.mkdir(parents=True)
        (self.sources / "articles").mkdir()
        (self.sources / "frame").mkdir()
        self.paths = _paths_for(self.sources, root / "outputs")
        self.titles = {d: [f"{d.title()} topic {i:03d}" for i in range(12)]
                       for d in self.domains}
        self.t2_targets = {d: 3 for d in self.domains}
        self.targets = dict(targets or {d: 6 for d in self.domains})
        self._write_frame()
        self._write_map()
        self.pool = self._collect(self.t2_targets, self.map_t2)
        self.pool_sha = file_sha(self.paths.pool)

    # -- the frame and the map ------------------------------------------
    def _write_frame(self):
        import src.techqa_wiki as tw
        pages, listed = {}, []
        for d in self.domains:
            title = f"Vital articles/Level 5/Test/{d}"
            text = "== Section ==\n" + "".join(f"* [[{t}]]\n" for t in self.titles[d])
            data = text.encode("utf-8")
            (self.paths.frame / f"{d}.txt").write_bytes(data)
            parsed = tw.parse_list_page(text)
            pages[title] = {"file": f"{d}.txt", "revision": 100,
                            "sha256": hashlib.sha256(data).hexdigest(),
                            "sections": parsed["sections"], "stats": parsed["stats"]}
            listed.append({"title": title, "relative": f"Test/{d}",
                           "prefix": "Vital articles/Level 5/", "kept": True,
                           "group": "Test"})
        self.snapshot = {"format": t2.SNAPSHOT_FORMAT, "pages": pages, "listed": listed}
        t2.write_snapshot(self.snapshot, self.paths.snapshot)

    def _write_map(self):
        self.map_t2 = {
            "format": t2.MAP_FORMAT, "level_prefix": "Vital articles/Level 5/",
            "seed": 20261001, "pool": dict(self.t2_targets),
            "domains": {d: [{"page": f"Test/{d}", "include": [[]], "exclude": []}]
                        for d in self.domains},
            "frame": "test frame", "notes": ["test"], "status": "test"}
        t2.write_atomic(self.paths.map_t2, json_bytes(self.map_t2))

    # -- a fake wiki ----------------------------------------------------
    def article_text(self, title: str) -> str:
        body = " ".join(f"{title} fact number {i} runs on for a while." for i in range(9))
        return f"'''{title}''' is a test topic. {body}\n\n== Uses ==\n{body}\n"

    def opener(self, fail_on: Optional[str] = None, short: Tuple[str, ...] = ()):
        def _open(req, timeout=None):                        # noqa: ARG001
            url = req.full_url if hasattr(req, "full_url") else str(req)
            import urllib.parse as up
            q = up.parse_qs(up.urlparse(url).query)
            titles = q.get("titles", [""])[0]
            if fail_on and fail_on in titles:
                raise OSError("network down")
            text = ("Short." if titles in short else self.article_text(titles))
            payload = {"query": {"pages": [{
                "pageid": abs(hash(titles)) % 100000 + 1, "title": titles,
                "extract": text, "pageprops": {},
                "revisions": [{"revid": 500,
                               "timestamp": "2026-11-12T00:00:00Z"}]}]}}
            return _FakeResponse(json.dumps(payload).encode("utf-8"))
        return _open

    def _collect(self, targets, fmap, **kw):
        import src.techqa_wiki as tw
        fm = dict(fmap); fm["pool"] = dict(targets)
        client = tw.WikiClient("test/1.0 (test)", tw.MIN_DELAY_S,
                               opener=kw.pop("opener", None) or self.opener(),
                               sleep=lambda s: None, log=lambda m: None)
        pool, stopped = t2.collect(client, fm, self.snapshot, pool_path=self.paths.pool,
                                   articles_dir=self.paths.articles, log=lambda m: None)
        self.stopped = stopped
        return pool

    def pins(self):
        return {"t2_code": None, "pool_t2": self.pool_sha,
                "map_t2": t2.canonical_sha(self.map_t2),
                "frame": t2.frame_identity(self.snapshot)}

    def read_pool(self):
        return json.loads(self.paths.pool.read_text(encoding="utf-8"))

    def run(self, fn, **kw):
        kw.setdefault("targets", self.targets)
        kw.setdefault("pins", self.pins())
        _lines.clear(); _echo[0] = False
        try:
            return fn(paths=self.paths, **kw)
        finally:
            _echo[0] = True

    def text(self):
        return "\n".join(_lines)


class _FakeResponse:
    def __init__(self, data: bytes):
        self._data = data
        self.headers = {}

    def read(self):
        return self._data

    def getcode(self):
        return 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _paths_for(sources: Path, out: Path) -> Paths:
    class P(Paths):
        pass
    p = P(sources=sources, out_dir=out)
    return p


import tempfile                                                        # noqa: E402


class ExtendTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tree = _Tree(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    # -- the proof ------------------------------------------------------
    def test_seeded_order_is_prefix_stable_when_a_target_rises(self):
        frames, _ = t2.domain_frames(self.tree.map_t2, self.tree.snapshot)
        fmap7 = extended_map(self.tree.map_t2, self.tree.targets)
        self.assertEqual(order_is_prefix_stable(frames, self.tree.map_t2, fmap7), [])
        for d in self.tree.domains:
            old = [a["title"] for a in t2.shuffled_order(frames[d],
                                                         self.tree.map_t2["seed"], d)]
            new = [a["title"] for a in t2.shuffled_order(frames[d], fmap7["seed"], d)]
            self.assertEqual(old[:3], new[:3])

    def test_only_targets_may_differ(self):
        fmap7 = extended_map(self.tree.map_t2, self.tree.targets)
        self.assertEqual(check_only_targets_changed(self.tree.map_t2, fmap7,
                                                    self.tree.targets), [])
        for key, value in (("seed", 1), ("level_prefix", "other/"), ("frame", "x")):
            bad = dict(fmap7); bad[key] = value
            self.assertTrue(check_only_targets_changed(self.tree.map_t2, bad,
                                                       self.tree.targets))
        bad = dict(fmap7)
        bad["domains"] = {"physics": [{"page": "Other", "include": [[]], "exclude": []}]}
        self.assertTrue(check_only_targets_changed(self.tree.map_t2, bad,
                                                   self.tree.targets))

    def test_a_lowered_target_is_refused(self):
        low = {d: 1 for d in self.tree.domains}
        bad = check_only_targets_changed(self.tree.map_t2, extended_map(self.tree.map_t2,
                                                                        low), low)
        self.assertTrue(any("would fall" in m for m in bad))

    # -- the state checks ----------------------------------------------
    def test_plan_counts_what_is_missing_and_writes_nothing(self):
        before = sorted(p.name for p in self.tree.sources.iterdir())
        rc = self.tree.run(run_plan)
        self.assertEqual(rc, 0)
        txt = self.tree.text()
        self.assertIn("RESULT: PLANNED", txt)
        self.assertIn("Nothing was written", txt)
        for d in self.tree.domains:
            self.assertIn(d, txt)
        self.assertEqual(sorted(p.name for p in self.tree.sources.iterdir()), before)

    def test_a_pool_from_another_map_is_refused(self):
        pool = self.tree.read_pool()
        pool["map_sha256"] = "0" * 64
        t2.write_atomic(self.tree.paths.pool, json_bytes(pool))
        rc = self.tree.run(run_plan)
        self.assertEqual(rc, 2)
        self.assertIn("neither T2b's nor", self.tree.text())

    def test_a_changed_pool_file_is_refused(self):
        pool = self.tree.read_pool()
        pool["domains"][self.tree.domains[0]]["entries"][0]["title"] = "Something else"
        t2.write_atomic(self.tree.paths.pool, json_bytes(pool))
        rc = self.tree.run(run_plan)
        self.assertEqual(rc, 2)
        self.assertIn("not the pool T2b wrote", self.tree.text())

    def test_a_target_over_the_frame_is_refused(self):
        rc = self.tree.run(run_plan, targets={d: 99 for d in self.tree.domains})
        self.assertEqual(rc, 2)
        self.assertIn("larger than its frame", self.tree.text())

    def test_the_t2_script_must_be_the_pinned_one(self):
        with self.assertRaises(Stop) as ctx:
            load_state(self.tree.paths, self.tree.targets,
                       {**self.tree.pins(), "t2_code": "f" * 64})
        self.assertIn("not the audited one", str(ctx.exception))

    # -- the extension --------------------------------------------------
    def test_extend_fetches_the_rest_and_keeps_every_earlier_article(self):
        before = {e["rank"]: e["sha256"] for e in
                  self.tree.read_pool()["domains"][self.tree.domains[0]]["entries"]
                  if e["status"] == "collected"}
        rc = self.tree.run(run_extend, opener=self.tree.opener(), delay=0.5,
                           sleep=lambda s: None, agent="test/1.0 (test)")
        self.assertEqual(rc, 0, self.tree.text())
        self.assertIn("RESULT: EXTENDED", self.tree.text())
        pool = self.tree.read_pool()
        for d in self.tree.domains:
            self.assertEqual(collected(pool["domains"][d]), self.tree.targets[d])
            self.assertEqual(pool["domains"][d]["target"], self.tree.targets[d])
        after = {e["rank"]: e["sha256"] for e in
                 pool["domains"][self.tree.domains[0]]["entries"]
                 if e["status"] == "collected"}
        for rank, sha in before.items():
            self.assertEqual(after[rank], sha, f"rank {rank} changed")
        self.assertTrue(self.tree.paths.pool_t2.is_file())
        self.assertEqual(file_sha(self.tree.paths.pool_t2), self.tree.pool_sha)
        self.assertTrue(self.tree.paths.map_t7.is_file())
        self.assertEqual(json.loads(self.tree.paths.map_t2.read_text())["pool"],
                         self.tree.t2_targets)                 # T2's map untouched
        rec = json.loads(self.tree.paths.record.read_text(encoding="utf-8"))
        self.assertEqual(rec["format"], RECORD_FORMAT)
        self.assertEqual(rec["after"], {d: self.tree.targets[d] for d in self.tree.domains})

    def test_extend_runs_t2s_four_locks_and_prints_them(self):
        self.tree.run(run_extend, opener=self.tree.opener(), delay=0.5,
                      sleep=lambda s: None, agent="test/1.0 (test)")
        txt = self.tree.text()
        for name in ("L5 seeded order", "L6 provenance", "L7 cleaning", "L8 pools full"):
            self.assertIn(name, txt)
        self.assertNotIn("FAIL", txt)

    def test_extend_resumes_after_a_network_failure(self):
        d0 = self.tree.domains[0]
        order = t2.shuffled_order(t2.domain_frames(self.tree.map_t2,
                                                   self.tree.snapshot)[0][d0],
                                  self.tree.map_t2["seed"], d0)
        rc = self.tree.run(run_extend, opener=self.tree.opener(fail_on=order[4]["title"]),
                           delay=0.5, sleep=lambda s: None, agent="test/1.0 (test)")
        self.assertEqual(rc, 3)
        self.assertIn("resume", self.tree.text())
        partial = collected(self.tree.read_pool()["domains"][d0])
        self.assertLess(partial, self.tree.targets[d0])
        rc = self.tree.run(run_extend, opener=self.tree.opener(), delay=0.5,
                           sleep=lambda s: None, agent="test/1.0 (test)")
        self.assertEqual(rc, 0, self.tree.text())
        self.assertIn("this step re-headed it", self.tree.text())
        self.assertEqual(collected(self.tree.read_pool()["domains"][d0]),
                         self.tree.targets[d0])

    def test_a_frame_that_cannot_fill_its_target_is_an_expected_shortfall(self):
        # programming's frame is its target, and one article is too short to keep
        d = "programming"
        order = t2.shuffled_order(t2.domain_frames(self.tree.map_t2,
                                                   self.tree.snapshot)[0][d],
                                  self.tree.map_t2["seed"], d)
        short = tuple(a["title"] for a in order[3:5])
        targets = dict(self.tree.targets)
        targets[d] = len(order)                               # the whole frame
        rc = self.tree.run(run_extend, targets=targets,
                           opener=self.tree.opener(short=short), delay=0.5,
                           sleep=lambda s: None, agent="test/1.0 (test)")
        txt = self.tree.text()
        self.assertEqual(rc, 0, txt)                          # not a failure
        self.assertIn("expected shortfall", txt)
        self.assertIn("executed items", txt)
        pool = self.tree.read_pool()
        self.assertEqual(collected(pool["domains"][d]), len(order) - 2)
        rec = json.loads(self.tree.paths.record.read_text(encoding="utf-8"))
        self.assertTrue(rec["expected_shortfall"])

    def test_a_shortfall_in_another_domain_is_a_failure(self):
        d = self.tree.domains[0]
        order = t2.shuffled_order(t2.domain_frames(self.tree.map_t2,
                                                   self.tree.snapshot)[0][d],
                                  self.tree.map_t2["seed"], d)
        targets = dict(self.tree.targets)
        targets[d] = len(order)
        rc = self.tree.run(run_extend, targets=targets,
                           opener=self.tree.opener(short=tuple(a["title"]
                                                               for a in order[2:4])),
                           delay=0.5, sleep=lambda s: None, agent="test/1.0 (test)")
        self.assertEqual(rc, 1, self.tree.text())
        self.assertIn("LOCK FAILED", self.tree.text())

    def test_the_record_and_the_manifest_cover_the_new_articles(self):
        self.tree.run(run_extend, opener=self.tree.opener(), delay=0.5,
                      sleep=lambda s: None, agent="test/1.0 (test)")
        manifest = self.tree.paths.manifest.read_text(encoding="utf-8").splitlines()
        files = [line.split("  ", 1)[1] for line in manifest]
        self.assertTrue(any("frame_map_t7.json" in f for f in files))
        self.assertTrue(any("pool.json" in f for f in files))
        n = sum(1 for f in files if "/articles/" in f)
        self.assertEqual(n, sum(self.tree.targets.values()))
        for line in manifest:
            sha, rel = line.split("  ", 1)
            self.assertEqual(len(sha), 64)

    def test_minutes_estimate_and_no_title_in_the_report(self):
        self.assertEqual(minutes_for(996, 7.0), 122)   # 5 % over, as T2 counts
        self.assertEqual(minutes_for(0, 7.0), 1)
        self.tree.run(run_plan)
        txt = self.tree.text()
        for d in self.tree.domains:
            for title in self.tree.titles[d]:
                self.assertNotIn(title, txt)

    # -- the rules the mutation check reached ---------------------------
    def test_targets_must_be_the_ones_asked_for(self):
        other = {d: v + 1 for d, v in self.tree.targets.items()}
        bad = check_only_targets_changed(self.tree.map_t2,
                                        extended_map(self.tree.map_t2, other),
                                        self.tree.targets)
        self.assertTrue(any("is not D38's" in m for m in bad), bad)

    def test_prefix_stability_notices_a_different_order(self):
        frames, _ = t2.domain_frames(self.tree.map_t2, self.tree.snapshot)
        other = dict(self.tree.map_t2); other["seed"] = self.tree.map_t2["seed"] + 1
        bad = order_is_prefix_stable(frames, self.tree.map_t2, other)
        self.assertEqual(len(bad), len(self.tree.domains))
        self.assertIn("the seeded order changed", bad[0])

    def test_reheading_sets_the_digest_and_every_target(self):
        fmap7 = extended_map(self.tree.map_t2, self.tree.targets)
        out = reheaded(self.tree.pool, fmap7, self.tree.targets)
        self.assertEqual(out["map_sha256"], t2.canonical_sha(fmap7))
        for d in self.tree.domains:
            self.assertEqual(out["domains"][d]["target"], self.tree.targets[d])
            self.assertEqual(self.tree.pool["domains"][d]["target"],
                             self.tree.t2_targets[d])          # the input is untouched
        d0 = self.tree.domains[0]
        self.assertEqual([e["rank"] for e in out["domains"][d0]["entries"]],
                         [e["rank"] for e in self.tree.pool["domains"][d0]["entries"]])

    def test_a_frame_that_changed_size_is_refused(self):
        pool = self.tree.read_pool()
        pool["domains"][self.tree.domains[0]]["frame_size"] += 1
        t2.write_atomic(self.tree.paths.pool, json_bytes(pool))
        rc = self.tree.run(run_plan, pins={**self.tree.pins(), "pool_t2": None})
        self.assertEqual(rc, 2)
        self.assertIn("the frame now holds", self.tree.text())

    def test_a_broken_frame_stops_the_run(self):
        (self.tree.paths.frame / f"{self.tree.domains[0]}.txt").write_bytes(b"== X ==\n")
        rc = self.tree.run(run_plan)
        self.assertEqual(rc, 2)
        self.assertIn("L4 failed", self.tree.text())

    def test_a_pool_of_another_format_is_refused(self):
        pool = self.tree.read_pool()
        pool["format"] = "something-else/1"
        t2.write_atomic(self.tree.paths.pool, json_bytes(pool))
        rc = self.tree.run(run_plan, pins={**self.tree.pins(), "pool_t2": None})
        self.assertEqual(rc, 2)
        self.assertIn(f"not a {t2.POOL_FORMAT} file", self.tree.text())

    def test_a_snapshot_of_another_frame_is_refused(self):
        snap = json.loads(self.tree.paths.snapshot.read_text(encoding="utf-8"))
        first = sorted(snap["pages"])[0]
        snap["pages"][first]["revision"] = 999
        t2.write_snapshot(snap, self.tree.paths.snapshot)
        rc = self.tree.run(run_plan)
        self.assertEqual(rc, 2)
        self.assertIn("is not the frame", self.tree.text())

    def test_the_report_holds_no_article_title_and_the_log_does(self):
        self.tree.run(run_extend, opener=self.tree.opener(), delay=0.5,
                      sleep=lambda s: None, agent="test/1.0 (test)")
        report = self.tree.text()
        self.assertIn("RESULT: EXTENDED", report)
        titles = [t for d in self.tree.domains for t in self.tree.titles[d]]
        for title in titles:
            self.assertNotIn(title, report)
        log = self.tree.paths.progress.read_text(encoding="utf-8")
        self.assertTrue(any(t in log for t in titles))
        self.assertIn("stepT7a_extend_log.txt", report)

    def test_real_pins_are_the_files_we_were_given(self):
        # the numbers this step is built on, as sent by Ankur on 2026-11-12
        self.assertEqual(sum(TARGETS.values()), 1356)
        self.assertEqual(sum(T2_TARGETS.values()), 360)
        self.assertEqual(sum(TARGETS.values()) - sum(T2_TARGETS.values()), 996)
        self.assertEqual(TARGETS["programming"], 109)
        self.assertEqual(set(TARGETS), set(T2_TARGETS))


def run_tests() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(ExtendTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--plan", action="store_true",
                      help="read-only: what would be fetched, and how long it takes")
    mode.add_argument("--extend", action="store_true",
                      help="fetch the missing articles; resumes after an interruption")
    ap.add_argument("--contact", default=None,
                    help="OPTIONAL contact for Wikimedia's User-Agent policy: an email "
                         "address, an http(s) URL, or 'User:Name'. Nothing is filled in "
                         "for you; without it the run waits longer between requests")
    ap.add_argument("--user-agent", default=None,
                    help="a complete User-Agent string; overrides --contact")
    ap.add_argument("--delay", type=float, default=None,
                    help="seconds between requests (T2's default without --contact)")
    args = ap.parse_args()
    if args.test:
        sys.exit(run_tests())
    import src.techqa_wiki as tw
    try:
        agent = args.user_agent or tw.user_agent(args.contact)
    except ValueError as exc:
        ap.error(str(exc))
    delay = args.delay if args.delay is not None else (
        tw.DELAY_IDENTIFIED_S if args.contact else tw.DELAY_UNIDENTIFIED_S)
    if delay < tw.MIN_DELAY_S:
        ap.error(f"--delay must be at least {tw.MIN_DELAY_S:g} s")
    try:
        if args.plan:
            sys.exit(run_plan(delay=delay))
        sys.exit(run_extend(delay=delay, agent=agent))
    except KeyboardInterrupt:
        print("\nInterrupted. Every article fetched before the interruption is saved; "
              "run the same command again to resume.")
        sys.exit(130)


if __name__ == "__main__":
    main()
