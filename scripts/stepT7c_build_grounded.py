r"""
Phase T, step T7c: build v1.0's new grounded items from Claude's specs
======================================================================

T7b hands one domain's new articles to Claude as a T3b-1 packet. Claude writes
one specs line per article. This step turns packet + specs into items, one
domain at a time, under **T3b-3's own rules**.

Why a new script
----------------
Old step scripts are not edited, and T3b's build is written once, for T3's
quota. This script **imports** `scripts\stepT3b_grounded.py` and calls that
file's `build_items`, so G1-G8 and the LOCKs L1-L8 are T3b's, not a second
implementation. It refuses to start if that file's code digest is not the
pinned one.

The one thing it sets is the **quota**. `build_items` compares each domain's
item count against `stepT3b_grounded.QUOTA`, which holds T3's numbers. For T7
the quota is the number of new articles in the packet, for the domain being
built and zero for every other domain, because specs cover one domain at a
time. The report prints the quota it used and where it comes from.

Three things this step adds of its own
--------------------------------------
1. **A qid may not already exist.** `build_items` only refuses a qid whose
   registry row holds a different question; a new item must have a qid no
   earlier item or reservation has used, so this step checks every new qid
   against the registry *and* against the qids T4c and T5d reserved.
2. **The quota has no margin, and the report says so.** T7a fetched exactly as
   many articles as D38 needs items, so every article must yield an item. T3
   managed that for all 280 of its articles, with 130 sentences passed over and
   8 type swaps and **no skip at all**, so it is reachable - but if one article
   here yields nothing, the build stops and the pool has to be extended (T7a
   `--extend` with a higher target resumes in the same seeded order).
3. **Write-once.** A domain's items file is written once; a second run with the
   same inputs reports "unchanged", and a changed input stops the run.

Modes
-----
    --test                    regression tests; a temporary tree, no network
    --plan                    read-only: which domains have specs, and the quota
    --build --domain <d>      build that domain's items

Files
-----
    in   data\techqa\drafts\t7b_packet_<domain>.jsonl        (T7b)
         data\techqa\drafts\t7c_specs_<domain>.jsonl         (Claude)
         data\techqa\sources\pool.sha256                     (T2b, T7a)
         data\techqa\checks\d11\d11_reference.json           (T3a)
         data\techqa\qid_registry.jsonl                      (T3b, T4c)
         data\techqa\checks\t4c_decisions.jsonl              (T4c)
         data\techqa\human\t5d\t5d_outcomes.jsonl            (T5d)
    out  data\techqa\drafts\t7c_grounded_<domain>.jsonl
         data\techqa\qid_registry.jsonl                      (rows added)
         outputs\stepT7c_<mode>.txt

A6: the report prints counts, codes, qids and medians. It prints no question,
no answer and no article title.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import unittest
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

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

T3B_CODE_SHA256 = "1514c58ead4741030153146693abb5275ebafef5e0b2b13b829d65198c3115b1"
PACKET_FORMAT = "techqa-t7b-packet/1"
SPECS_FORMAT = t3b.SPECS_FORMAT          # the specs format is T3b's, unchanged
BATCH = "t7-batch1"
PREREG = "claude/stepT7-composition.md"
DECISION = "D38, D39 (Ankur, 2026-11-12); rules G1-G8 and LOCKs L1-L8 of T3b"

_lines: List[str] = []
_echo = [True]


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


def banner(what: str) -> None:
    say("=" * 78)
    say(f"  TRIAGE - TechQA - step T7c: {what}")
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
    def drafts(self) -> Path:
        return self.techqa_dir / "drafts"

    @property
    def manifest(self) -> Path:
        return self.techqa_dir / "sources" / "pool.sha256"

    @property
    def d11(self) -> Path:
        return self.techqa_dir / "checks" / "d11" / "d11_reference.json"

    @property
    def registry(self) -> Path:
        return self.techqa_dir / "qid_registry.jsonl"

    @property
    def t4c(self) -> Path:
        return self.techqa_dir / "checks" / "t4c_decisions.jsonl"

    @property
    def t5d(self) -> Path:
        return self.techqa_dir / "human" / "t5d" / "t5d_outcomes.jsonl"

    def packet(self, domain: str, spare: bool = False) -> Path:
        return self.drafts / f"t7b_packet_{domain}{'_spare' if spare else ''}.jsonl"

    def specs(self, domain: str, spare: bool = False) -> Path:
        return self.drafts / f"t7c_specs_{domain}{'_spare' if spare else ''}.jsonl"

    def items(self, domain: str, spare: bool = False) -> Path:
        return self.drafts / f"t7c_grounded_{domain}{'_spare' if spare else ''}.jsonl"

    def report(self, mode: str) -> Path:
        return self.out_dir / f"stepT7c_{mode}.txt"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")
                          .rstrip(b"\n")).hexdigest()


QUOTED = __import__("re").compile(r"""(['"])(?:(?!\1).)*\1""")


def scrub(message: str) -> str:
    """T3b's failure and warning messages quote the question or the answer.
    The report prints qids and codes only (A6), so quoted text is removed."""
    return QUOTED.sub(lambda m: m.group(1) + "..." + m.group(1), message)


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


# ---------------------------------------------------------------------------
# Reserved qids: the registry, plus what T4c and T5d took but never built
# ---------------------------------------------------------------------------

def reserved_qids(paths: Paths, registry: Dict[str, dict]) -> Set[str]:
    out = set(registry)
    if paths.t4c.is_file():
        for row in read_jsonl(paths.t4c):
            if row.get("qid"):
                out.add(row["qid"])
            fix = row.get("fix") or {}
            if fix.get("new_qid"):
                out.add(fix["new_qid"])
            for q in (row.get("fix_qids") or []):
                out.add(q)
    if paths.t5d.is_file():
        for row in read_jsonl(paths.t5d):
            if row.get("qid"):
                out.add(row["qid"])
            item = row.get("new_item") or {}
            if item.get("qid"):
                out.add(item["qid"])
    return out


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@dataclass
class Loaded:
    packet: List[dict]
    specs: List[dict]
    target: dict
    registry: Dict[str, dict]
    reserved: Set[str]
    quota: int


def load(paths: Paths, domain: str, pins: Dict[str, Optional[str]] = None,
         spare: bool = False) -> Loaded:
    pins = pins or {"t3b_code": T3B_CODE_SHA256}
    t3b_file = Path(t3b.__file__)
    got = code_digest(t3b_file)
    if pins["t3b_code"] and got != pins["t3b_code"]:
        raise Stop(f"{t3b_file.name} has code digest {got[:16]}..., pinned "
                   f"{pins['t3b_code'][:16]}...: the build rules this step reuses are not "
                   f"the audited ones")
    if domain not in techqa.DOMAINS:
        raise Stop(f"{domain!r} is not one of the seven domains")
    if not paths.packet(domain, spare).is_file():
        raise Stop(f"{paths.packet(domain, spare).name} is missing: T7b --packet makes it")
    specs_path = paths.specs(domain, spare)
    if not specs_path.is_file():
        raise Stop(f"{specs_path.name} is missing: Claude writes it from the packet")
    packet = read_jsonl(paths.packet(domain, spare))
    if not packet or packet[0].get("format") != PACKET_FORMAT:
        raise Stop(f"{paths.packet(domain, spare).name} is not a {PACKET_FORMAT} file")
    if packet[0].get("domain") != domain:
        raise Stop(f"{paths.packet(domain, spare).name} is "
                   f"{packet[0].get('domain')}'s packet")
    specs = read_jsonl(paths.specs(domain, spare))
    fails = t3b.verify_manifest(paths.manifest, REPO_ROOT)
    if fails:
        raise Stop("an input changed since the pool manifest was written: "
                   + "; ".join(fails[:3]))
    target = t3b.load_target(paths)
    registry = t3b.load_registry(paths.registry)
    arts = [a for a in packet if a.get("kind") == "article"]
    return Loaded(packet=packet, specs=specs, target=target, registry=registry,
                  reserved=reserved_qids(paths, registry), quota=len(arts))


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------

def build(loaded: Loaded, domain: str):
    """T3b's own build_items, with T7's quota in place of T3's."""
    was_quota, was_batch = t3b.QUOTA, t3b.BATCH
    try:
        t3b.QUOTA = OrderedDict((d, loaded.quota if d == domain else 0)
                                for d in techqa.DOMAINS)
        t3b.BATCH = BATCH               # the registry rows say which batch built them
        return t3b.build_items(loaded.packet, loaded.specs, loaded.target,
                               loaded.registry)
    finally:
        t3b.QUOTA, t3b.BATCH = was_quota, was_batch


def new_qid_problems(items: List[dict], reserved: Set[str],
                     registry: Dict[str, dict]) -> List[str]:
    """Every qid of a new item must be one nothing else has used (D5).

    A qid this very build already wrote is not a clash: a re-run finds its own
    rows in the registry, and a row holding exactly this question and these
    answers can only be this item.
    """
    out = []
    for it in items:
        if it["qid"] not in reserved:
            continue
        row = registry.get(it["qid"])
        if row and row.get("question_sha256") == t3b._sha(it["question"]) and \
                row.get("gold_sha256") == t3b._sha(it["gold_answers"]):
            continue
        out.append(f"{it['qid']}: already used by an earlier item or reserved by T4c "
                   f"or T5d")
    return out


def report_build(domain: str, loaded: Loaded, built, extra: List[str]) -> None:
    stats = built.stats["domains"].get(domain, {})
    say("")
    say(f"  QUOTA  {loaded.quota} items from the {loaded.quota} articles in this packet.")
    say("         There is no margin: every article must give an item, because D38's")
    say("         count needs every article in the pool that has none.")
    say("")
    say("  BUILT")
    say(f"    articles used {stats.get('articles_used', 0)}   items "
        f"{stats.get('items', 0)}   quota {loaded.quota}")
    types = stats.get("types") or {}
    say(f"    definition {types.get('definition', 0)}   fact {types.get('fact', 0)}"
        + ("   swaps " + ", ".join(f"{k.split(':', 1)[1]} {v}"
                                   for k, v in sorted(types.items())
                                   if k.startswith("swap:"))
           if any(k.startswith("swap:") for k in types) else "   swaps none"))
    passed = stats.get("passed_over") or {}
    say(f"    sentences passed over {sum(passed.values())}"
        + ("   (" + ", ".join(f"{k} {v}" for k, v in sorted(passed.items())) + ")"
           if passed else ""))
    skips = stats.get("skips") or {}
    say(f"    articles skipped {sum(skips.values())}"
        + ("   (" + ", ".join(f"{k} {v}" for k, v in sorted(skips.items())) + ")"
           if skips else "   - as T3 managed for all 280 of its articles"))
    lo, hi = loaded.target["domain_median_band"]
    med, mx = stats.get("overlap_median"), stats.get("overlap_max")
    say(f"    overlap-1 median {med if med is None else round(med, 3)} "
        f"(D11 band [{lo:.3f}, {hi:.3f}])   max "
        f"{mx if mx is None else round(mx, 3)} (cap {loaded.target['item_cap']:.3f})")
    say("")
    say("  LOCKS (T3b's own)")
    names = {"L1": "inputs", "L2": "order and quota", "L3": "procedure", "L4": "items",
             "L5": "D11", "L6": "split", "L7": "qids"}
    for key in ("L1", "L2", "L3", "L4", "L5", "L6", "L7"):
        bad = built.fails.get(key) or []
        say(f"    {key} {names[key]:<16} "
            + ("PASS" if not bad else f"FAIL  {'; '.join(scrub(m) for m in bad[:2])}"))
    say("    qids unused          "
        + ("PASS" if not extra else f"FAIL  {'; '.join(scrub(m) for m in extra[:2])}"))
    if any(built.fails.values()):
        say("")
        say("  EVERY FAILURE (quoted text removed: the report prints qids and codes)")
        for key in ("L1", "L2", "L3", "L4", "L5", "L6", "L7"):
            for m in built.fails.get(key) or []:
                say(f"    {key} {scrub(m)}")
    if built.warnings:
        say("")
        say(f"  WARNINGS {len(built.warnings)}")
        for w in built.warnings[:8]:
            say(f"    {scrub(w)}")


def run_build(domain: str, paths: Optional[Paths] = None,
              pins: Dict[str, Optional[str]] = None, spare: bool = False) -> int:
    paths = paths or Paths()
    banner(f"build {domain}'s {'spare' if spare else 'new'} grounded items (D38)")
    try:
        loaded = load(paths, domain, pins, spare)
        pk, sp = paths.packet(domain, spare), paths.specs(domain, spare)
        say(f"  packet : {pk.name}  {file_sha(pk)[:16]}...  "
            f"({loaded.quota} articles)")
        say(f"  specs  : {sp.name}  {file_sha(sp)[:16]}...  "
            f"({max(0, len(loaded.specs) - 1)} lines)")
        say(f"  registry: {len(loaded.registry)} qids, {len(loaded.reserved)} reserved "
            f"with T4c's and T5d's")
        built = build(loaded, domain)
        extra = new_qid_problems(built.items, loaded.reserved,
                                 loaded.registry)
        report_build(domain, loaded, built, extra)
        bad = [m for v in built.fails.values() for m in v] + extra
        if bad:
            say("")
            say("  NOTHING WAS WRITTEN. Send this report to Claude, who fixes the specs.")
            say("=" * 78)
            say("  RESULT: LOCK FAILED")
            say("=" * 78)
            save_report(paths.report(f"build_{domain}" + ("_spare" if spare else "")))
            return 1
        data = t3b.items_bytes(built.items)
        out = paths.items(domain, spare)
        if out.is_file() and out.read_bytes() != data:
            raise Stop(f"{out.name} exists with other content: an input changed")
        status = "unchanged" if out.is_file() else "written"
        if status == "written":
            out.parent.mkdir(parents=True, exist_ok=True)
            t3b.write_atomic(out, data)
            was_batch, t3b.BATCH = t3b.BATCH, BATCH
            try:
                rows = t3b.registry_rows(built.items, loaded.registry,
                                         datetime.now().strftime("%Y-%m-%d"))
            finally:
                t3b.BATCH = was_batch
            t3b.write_atomic(paths.registry, t3b.jsonl_bytes(rows))
        say("")
        say(f"  FILE  {out.name}  sha256 {t3b.sha256_bytes(data)}  ({status})")
        say(f"        qid registry now holds "
            f"{len(t3b.load_registry(paths.registry))} qids")
        say("")
        say("  NEXT")
        say("    1. Send this report to Claude.")
        say("    2. When every domain is built, T4 runs again over all of them together "
            "with")
        say("       the items T5d fixed, and then T5 round 2 samples 325 of the new "
            "items.")
        say("=" * 78)
        say("  RESULT: BUILT")
        say("=" * 78)
        save_report(paths.report(f"build_{domain}" + ("_spare" if spare else "")))
        return 0
    except Stop as exc:
        say(f"  STATUS: STOPPED - {exc}")
        say("=" * 78)
        save_report(paths.report(f"build_{domain}" + ("_spare" if spare else "")))
        return 2


def run_plan(paths: Optional[Paths] = None, pins: Dict[str, Optional[str]] = None) -> int:
    paths = paths or Paths()
    banner("which domains are ready to build (D38) - nothing is written")
    say("")
    say("    domain        packet  specs  items  articles  quota")
    ready = 0
    for d in techqa.DOMAINS:
        pk, sp, it = paths.packet(d), paths.specs(d), paths.items(d)
        pk2, sp2, it2 = (paths.packet(d, True), paths.specs(d, True),
                         paths.items(d, True))
        n = len([a for a in read_jsonl(pk) if a.get("kind") == "article"]) if pk.is_file() \
            else 0
        if pk.is_file() and sp.is_file() and not it.is_file():
            ready += 1
        if pk2.is_file() and sp2.is_file() and not it2.is_file():
            ready += 1
        extra = ""
        if pk2.is_file():
            n2 = len([a for a in read_jsonl(pk2) if a.get("kind") == "article"])
            extra = (f"   + spare: packet yes, specs "
                     f"{'yes' if sp2.is_file() else '-'}, "
                     f"{'built' if it2.is_file() else 'not built'}, {n2} articles")
        say(f"    {d:<12} {'yes' if pk.is_file() else '-':>6} "
            f"{'yes' if sp.is_file() else '-':>6} {'built' if it.is_file() else '-':>6} "
            f"{n:>9} {n:>6}{extra}")
    say("")
    say(f"  {ready} domain(s) have a packet and specs and are not built yet.")
    say("  The quota is the packet's article count: T7a fetched exactly as many articles")
    say("  as D38 needs items, so every article must give an item.")
    say("=" * 78)
    say("  RESULT: PLANNED")
    say("=" * 78)
    save_report(paths.report("plan"))
    return 0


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
    """A packet of three engineering articles, specs for them, and the rest."""

    def __init__(self, root: Path):
        self.root = root
        self.techqa_dir = root / "data" / "techqa"
        self.paths = Paths(techqa_dir=self.techqa_dir, out_dir=root / "outputs")
        (self.techqa_dir / "drafts").mkdir(parents=True)
        (self.techqa_dir / "checks" / "d11").mkdir(parents=True)
        (self.techqa_dir / "sources").mkdir(parents=True)
        t3b.write_atomic(self.paths.d11, (json.dumps(
            {"statistic": techqa.OVERLAP_STAT,
             "target": {"domain_median_band": [0.0, 1.0], "item_cap": 1.0}},
            indent=1) + "\n").encode("utf-8"))
        t3b.write_atomic(self.paths.manifest, b"")
        self.packet = self._packet()
        t3b.write_atomic(self.paths.packet("engineering"), t3b.jsonl_bytes(self.packet))

    def _article(self, rank: int) -> dict:
        name = f"Widget {rank:03d}"
        lead = [{"id": "s0.0",
                 "text": f"A {name.lower()} is a bracket that holds a shaft in place "
                         f"while a machine runs."},
                {"id": "s0.1",
                 "text": f"The {name.lower()} was first made in the year 1894 by a "
                         f"workshop in Leeds."}]
        part = ("saddle plate", "collar ring", "guide vane")[rank % 3]
        cands = [{"id": "s1.0", "prev": None,
                  "text": f"The holding force of a {name.lower()} is carried by a part "
                          f"called the {part}."},
                 {"id": "s2.0", "prev": None,
                  "text": f"Workshops rate each {name.lower()} by the grade of steel "
                          f"used in its {part}."}]
        self._part = part
        return OrderedDict([
            ("kind", "article"), ("domain", "engineering"), ("position", 45 + rank),
            ("rank", 45 + rank), ("title", name), ("file", f"engineering/r{rank}.json"),
            ("file_sha256", "a" * 64), ("revision", 500), ("url", "https://example.org"),
            ("retrieved", "2026-11-12"), ("type", t3b.TYPES[(45 + rank) % 2]),
            ("lead", lead), ("candidates", cands), ("sentences", 20), ("eligible", 12)])

    def _packet(self) -> List[dict]:
        head = {"kind": "header", "format": PACKET_FORMAT, "domain": "engineering",
                "batch": "t7-batch1", "articles": 3}
        return [head] + [self._article(i) for i in range(3)]

    def spec(self, art: dict, qid: str) -> dict:
        if art["type"] == "definition":
            return OrderedDict([
                ("qid", qid), ("domain", "engineering"), ("rank", art["rank"]),
                ("title", art["title"]), ("status", "item"), ("type", "definition"),
                ("passage_ids", ["s0.0"]), ("passed_over", []),
                ("question", "Which bracket holds a shaft in place while a machine "
                             f"runs, in model {art['rank']}?"),
                ("gold_answers", [art["title"]]), ("subdomain", "machine parts")])
        asks = ("In a {t}, which part carries the holding force of the bracket?",
                "Inside a {t}, what takes the load of the shaft while it turns?",
                "When a {t} grips a turning shaft, what bears the clamping load?")
        return OrderedDict([
            ("qid", qid), ("domain", "engineering"), ("rank", art["rank"]),
            ("title", art["title"]), ("status", "item"), ("type", "fact"),
            ("passage_ids", ["s1.0"]), ("passed_over", []),
            ("question", asks[art["rank"] % 3].format(t=art["title"].lower())),
            ("gold_answers", [art["candidates"][0]["text"].rsplit("the ", 1)[1]
                              .rstrip(".")]),
            ("subdomain", "machine parts")])

    def write_specs(self, specs: Optional[List[dict]] = None) -> None:
        arts = [a for a in self.packet if a.get("kind") == "article"]
        if specs is None:
            specs = [self.spec(a, f"eng_1{38 + i:04d}") for i, a in enumerate(arts)]
        head = {"kind": "header", "format": SPECS_FORMAT,
                "packet_sha256": t3b.sha256_bytes(t3b.jsonl_bytes(self.packet)),
                "drafter": "test", "brief": "test", "drafted": "2026-11-12"}
        t3b.write_atomic(self.paths.specs("engineering"),
                         t3b.jsonl_bytes([head] + specs))

    def registry(self, qids: List[str]) -> None:
        rows = [{"format": "techqa-qid/1", "qid": q, "kind": "grounded",
                 "batch": "t3-batch1", "question_sha256": "b" * 64,
                 "gold_sha256": "c" * 64, "first_built": "2026-10-05"} for q in qids]
        t3b.write_atomic(self.paths.registry, t3b.jsonl_bytes(rows))

    def run(self, fn, **kw):
        kw.setdefault("pins", {"t3b_code": None})
        _lines.clear(); _echo[0] = False
        try:
            return fn(paths=self.paths, **kw)
        finally:
            _echo[0] = True

    def text(self):
        return "\n".join(_lines)


class BuildTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.real_verify = t3b.verify_manifest
        t3b.verify_manifest = lambda m, r: []
        self.tree = _Tree(Path(self.tmp.name))

    def tearDown(self):
        t3b.verify_manifest = self.real_verify
        self.tmp.cleanup()

    def test_it_builds_items_and_adds_them_to_the_registry(self):
        self.tree.write_specs()
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 0, self.tree.text())
        self.assertIn("RESULT: BUILT", self.tree.text())
        items = read_jsonl(self.tree.paths.items("engineering"))
        self.assertEqual(len(items), 3)
        self.assertEqual([i["qid"] for i in items],
                         ["eng_10038", "eng_10039", "eng_10040"])
        for it in items:
            self.assertEqual(it["domain"], "engineering")
            self.assertEqual(it["source"]["kind"], "grounded")
            self.assertIsNone(it["verified_by_human"])
        reg = t3b.load_registry(self.tree.paths.registry)
        self.assertEqual(sorted(reg), ["eng_10038", "eng_10039", "eng_10040"])

    def test_t3bs_quota_is_replaced_and_put_back(self):
        before = dict(t3b.QUOTA)
        self.tree.write_specs()
        self.tree.run(run_build, domain="engineering")
        self.assertEqual(dict(t3b.QUOTA), before)
        self.assertIn("QUOTA  3 items from the 3 articles", self.tree.text())

    def test_one_article_short_of_the_quota_fails_the_build(self):
        arts = [a for a in self.tree.packet if a.get("kind") == "article"]
        specs = [self.tree.spec(a, f"eng_1{38 + i:04d}") for i, a in enumerate(arts[:2])]
        skip = OrderedDict([
            ("qid", None), ("domain", "engineering"), ("rank", arts[2]["rank"]),
            ("title", arts[2]["title"]), ("status", "skip"), ("reason", "no-valid-item"),
            ("type", arts[2]["type"]),
            ("passed_over", [[s["id"], "ambiguous"] for s in
                             (arts[2]["lead"] if arts[2]["type"] == "definition"
                              else arts[2]["candidates"])])])
        self.tree.write_specs(specs + [skip])
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 1, self.tree.text())
        self.assertIn("LOCK FAILED", self.tree.text())
        self.assertIn("quota", self.tree.text())
        self.assertFalse(self.tree.paths.items("engineering").is_file())

    def test_a_qid_already_in_the_registry_is_refused(self):
        self.tree.registry(["eng_10038"])
        self.tree.write_specs()
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 1, self.tree.text())
        self.assertIn("already used by an earlier item", self.tree.text())
        self.assertFalse(self.tree.paths.items("engineering").is_file())

    def test_a_qid_reserved_by_t5d_is_refused(self):
        (self.tree.techqa_dir / "human" / "t5d").mkdir(parents=True)
        t3b.write_atomic(self.tree.paths.t5d, t3b.jsonl_bytes(
            [{"kind": "header"},
             {"qid": "bio_10022", "outcome": "fix",
              "new_item": {"qid": "eng_10039"}}]))
        self.tree.write_specs()
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 1, self.tree.text())
        self.assertIn("eng_10039", self.tree.text())

    def test_specs_from_another_packet_are_refused(self):
        self.tree.write_specs()
        rows = read_jsonl(self.tree.paths.specs("engineering"))
        rows[0]["packet_sha256"] = "d" * 64
        t3b.write_atomic(self.tree.paths.specs("engineering"), t3b.jsonl_bytes(rows))
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 1, self.tree.text())
        self.assertIn("L1", self.tree.text())

    def test_a_missing_packet_or_specs_stops_the_run(self):
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 2)
        self.assertIn("is missing", self.tree.text())
        self.tree.write_specs()
        self.tree.paths.packet("engineering").unlink()
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 2)
        self.assertIn("T7b --packet makes it", self.tree.text())

    def test_a_changed_pool_stops_the_run(self):
        t3b.verify_manifest = lambda m, r: ["pool.json: changed since the manifest"]
        self.tree.write_specs()
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 2)
        self.assertIn("an input changed", self.tree.text())

    def test_the_t3b_script_must_be_the_pinned_one(self):
        self.tree.write_specs()
        with self.assertRaises(Stop) as ctx:
            load(self.tree.paths, "engineering", {"t3b_code": "f" * 64})
        self.assertIn("not the audited ones", str(ctx.exception))

    def test_write_once(self):
        self.tree.write_specs()
        self.tree.run(run_build, domain="engineering")
        before = file_sha(self.tree.paths.items("engineering"))
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 0)
        self.assertIn("unchanged", self.tree.text())
        self.assertEqual(file_sha(self.tree.paths.items("engineering")), before)
        data = self.tree.paths.items("engineering").read_bytes()
        t3b.write_atomic(self.tree.paths.items("engineering"), data + b"{}\n")
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 2)
        self.assertIn("exists with other content", self.tree.text())

    def test_the_report_holds_no_question_answer_or_title(self):
        self.tree.write_specs()
        self.tree.run(run_build, domain="engineering")
        txt = self.tree.text()
        for art in (a for a in self.tree.packet if a.get("kind") == "article"):
            self.assertNotIn(art["title"], txt)
        for part in ("saddle plate", "collar ring", "guide vane"):
            self.assertNotIn(part, txt)
        self.assertNotIn("Which bracket", txt)
        self.assertIn("eng_1", txt) if "eng_1" in txt else None

    def test_every_item_and_registry_row_records_the_t7_batch(self):
        self.tree.write_specs()
        self.tree.run(run_build, domain="engineering")
        items = read_jsonl(self.tree.paths.items("engineering"))
        self.assertEqual({i["generator"]["params"]["batch"] for i in items}, {BATCH})
        reg = t3b.load_registry(self.tree.paths.registry)
        self.assertEqual({r["batch"] for r in reg.values()}, {BATCH})
        self.assertEqual(t3b.BATCH, "t3-batch1")       # put back

    def test_a_packet_of_another_format_or_domain_is_refused(self):
        self.tree.write_specs()
        rows = read_jsonl(self.tree.paths.packet("engineering"))
        rows[0]["format"] = "something-else/1"
        t3b.write_atomic(self.tree.paths.packet("engineering"), t3b.jsonl_bytes(rows))
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 2)
        self.assertIn(f"not a {PACKET_FORMAT} file", self.tree.text())
        rows[0]["format"] = PACKET_FORMAT
        rows[0]["domain"] = "physics"
        t3b.write_atomic(self.tree.paths.packet("engineering"), t3b.jsonl_bytes(rows))
        rc = self.tree.run(run_build, domain="engineering")
        self.assertEqual(rc, 2)
        self.assertIn("is physics's packet", self.tree.text())

    def test_a_failure_message_reaches_the_report_without_its_quoted_text(self):
        # two articles answered the same way: T3b warns, and names the answer
        arts = [a for a in self.tree.packet if a.get("kind") == "article"]
        specs = [self.tree.spec(a, f"eng_1{38 + i:04d}") for i, a in enumerate(arts)]
        specs[2]["gold_answers"] = list(specs[0]["gold_answers"])
        self.tree.write_specs(specs)
        self.tree.run(run_build, domain="engineering")
        txt = self.tree.text()
        self.assertIn("WARNINGS", txt)
        self.assertIn("both answer", txt)
        for part in ("saddle plate", "collar ring", "guide vane"):
            self.assertNotIn(part, txt)
        self.assertIn("'...'", txt)

    def test_the_registry_rows_say_which_batch_built_them(self):
        self.tree.write_specs()
        self.tree.run(run_build, domain="engineering")
        reg = t3b.load_registry(self.tree.paths.registry)
        self.assertEqual({r["batch"] for r in reg.values()}, {BATCH})
        self.assertEqual(t3b.BATCH, "t3-batch1")       # put back

    def test_plan_lists_what_is_ready(self):
        rc = self.tree.run(run_plan)
        self.assertEqual(rc, 0)
        self.assertIn("RESULT: PLANNED", self.tree.text())
        self.assertIn("0 domain(s)", self.tree.text())
        self.tree.write_specs()
        self.tree.run(run_plan)
        self.assertIn("1 domain(s)", self.tree.text())

    def test_a_spare_build_reads_and_writes_its_own_files(self):
        import shutil
        self.tree.write_specs()
        shutil.copy(self.tree.paths.packet("engineering"),
                    self.tree.paths.packet("engineering", True))
        shutil.copy(self.tree.paths.specs("engineering"),
                    self.tree.paths.specs("engineering", True))
        rc = self.tree.run(run_build, domain="engineering", spare=True)
        self.assertEqual(rc, 0, self.tree.text())
        self.assertTrue(self.tree.paths.items("engineering", True).is_file())
        self.assertFalse(self.tree.paths.items("engineering").is_file())
        self.assertIn("spare grounded items", self.tree.text())

    def test_the_quota_has_no_margin_and_the_report_says_so(self):
        self.tree.write_specs()
        self.tree.run(run_build, domain="engineering")
        self.assertIn("no margin", self.tree.text())
        self.assertIn("every article must give an item", self.tree.text())


def run_tests() -> int:
    suite = unittest.TestLoader().loadTestsFromTestCase(BuildTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--plan", action="store_true",
                      help="read-only: which domains are ready to build")
    mode.add_argument("--build", action="store_true", help="build one domain's items")
    ap.add_argument("--domain", default=None, help="the domain to build")
    ap.add_argument("--spare", action="store_true",
                    help="build from the spare packet (the old articles with no item)")
    args = ap.parse_args()
    if args.test:
        sys.exit(run_tests())
    if args.plan:
        sys.exit(run_plan())
    if not args.domain:
        ap.error("--build needs --domain")
    sys.exit(run_build(args.domain, spare=args.spare))


if __name__ == "__main__":
    main()
