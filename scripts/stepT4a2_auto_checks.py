#!/usr/bin/env python3
r"""
Phase T, step T4a2 - T4's automatic checks, round 2 (T7's batch)
================================================================

    python scripts\stepT4a2_auto_checks.py --test     # regression tests only
    python scripts\stepT4a2_auto_checks.py --check    # check round 2, write its log

Runs on the laptop; no GPU. Round 2 is everything new since T4's first round:
T7's 2,011 items (the split "t7_batch1", T7e) and T5d's 8 fixed items (in
`t5d_outcomes.jsonl`, Ankur's D24 record). 2,019 items are checked and logged.
T4b2 (the verifier on Modal) and T4c2 (adjudication) follow, as in round 1.

Why a new script
----------------
`scripts\stepT4a_auto_checks.py` is pinned to round 1's batch, and its
`--check` writes `t4a_auto.jsonl` and `t4a_flags.jsonl` without a write-once
guard, so running it again would overwrite round 1's certified log. This
script **imports** it and calls its K1-K8 (`run_checks`, `k2_split`,
`ExternalIndex`, `external_questions`, `sciq_golds`, `ensure_pinned`, `report`)
and its pins for TriviaQA, HotpotQA and SciQ. It refuses to start if that
file's code digest is not the pinned one.

What it sets of its own (written 2026-11-15, before its first run)
------------------------------------------------------------------
R1  **The input of round 2.** `t7_batch1.jsonl` (pinned, with its manifest)
    and the 8 `new_item`s of `t5d_outcomes.jsonl` (pinned, with its manifest),
    in T3d's order: by domain, then qid.
R2  **K2 over the whole of v1.0.** check_split runs over the 2,500 items v1.0
    will hold: `t4_batch1.jsonl` (pinned) without the 8 items T5d replaced,
    plus round 2. A pair inside `t7_batch1` was already checked by T7e, so it
    is an L3 failure - an input or a module changed. A pair that joins a
    round-2 item to a round-1 item, or to one of T5d's fixes, is new
    information and a **flag for T4c2**, with the other qid named.
R3  **K1, K3-K8** are T4a's, unchanged, over the 2,019 round-2 items. A rule
    failure (K1) is an L3 failure, as in round 1: T7e and T5d both ran
    check_item.
R4  **Write-once.** Its own files - `t4a2_auto.jsonl`, `t4a2_flags.jsonl`,
    `t4a2_sciq.json`, `t4a2.sha256` - are written once; a second run with the
    same inputs reports "unchanged", other content stops the run. Round 1's
    files are never touched.

LOCKs: L1 inputs (three pinned files and their manifests; T4a's external pins),
L2 coverage (one log line per round-2 item, every flag code known), L3 rules
(R2, R3), L4 reproduce (two runs, the same bytes).

A6: the report prints qids, codes and counts. No question, no answer.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from src import config                                            # noqa: E402
    from src import techqa                                           # noqa: E402
except ImportError as exc:                                           # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

t4a = importlib.import_module("stepT4a_auto_checks")

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                             # pragma: no cover
        pass

# ---------------------------------------------------------------------------
# Pins
# ---------------------------------------------------------------------------

T4A_CODE_SHA256 = "f6166990794b3557b5630ebf430c2879aef07d09964d6f229ab1573a29e3eb07"
SPLIT = "t7_batch1"
T7_BATCH_SHA256 = "2d99d1d365c5a13758f7d0fd00a1e9330a396e38cea9e006512fc3bbb18f37c5"  # T7e
T4_BATCH_SHA256 = "f2269ba9b1596ca0b4695deb2056652fde34fc37f145805c2d1a2395e0f9aad1"  # T4d
T5D_RECORD_SHA256 = "df23ae092bcdeefe6d42f11415b20aa03e6830338ac42162830138d37a549894"  # T5d
ROUND2 = 2011 + 8
V1 = 2500

_lines: List[str] = []
_echo = [True]


def say(text: str = "") -> None:
    if _echo[0]:
        print(text, flush=True)
    _lines.append(text)


class Stop(RuntimeError):
    """The run cannot go on; nothing was written."""


class Paths(t4a.Paths):
    """T4a's tree (its external files are shared), with round 2's own outputs."""

    @property
    def batch(self) -> Path:
        return self.techqa_dir / "drafts" / f"{SPLIT}.jsonl"

    @property
    def t4_batch(self) -> Path:
        return self.techqa_dir / "drafts" / "t4_batch1.jsonl"

    @property
    def t5d(self) -> Path:
        return self.techqa_dir / "human" / "t5d" / "t5d_outcomes.jsonl"

    @property
    def t5d_manifest(self) -> Path:
        return self.techqa_dir / "human" / "t5d" / "t5d.sha256"

    @property
    def log(self) -> Path:
        return self.checks / "t4a2_auto.jsonl"

    @property
    def flags(self) -> Path:
        return self.checks / "t4a2_flags.jsonl"

    @property
    def sciq_stats(self) -> Path:
        return self.checks / "t4a2_sciq.json"

    @property
    def manifest(self) -> Path:
        return self.checks / "t4a2.sha256"

    @property
    def report(self) -> Path:
        return self.out_dir / "stepT4a2_auto.txt"


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")
                          .rstrip(b"\n")).hexdigest()


def check_t4a_pin() -> Optional[str]:
    got = code_digest(Path(t4a.__file__))
    if got == T4A_CODE_SHA256:
        return None
    return (f"stepT4a_auto_checks.py has code digest {got[:16]}..., the pinned one is "
            f"{T4A_CODE_SHA256[:16]}... - T4a is sealed and must not change")


# ---------------------------------------------------------------------------
# Inputs (R1, L1)
# ---------------------------------------------------------------------------

@dataclass
class Inputs:
    round2: List[dict]                  # the 2,019 items checked and logged
    v1: List[dict]                      # the 2,500 items K2 compares
    t7_qids: frozenset
    fix_qids: frozenset
    replaced: List[str]                 # the round-1 qids T5d's fixes replace
    fails: List[str]


def _pinned(path: Path, pin: str, manifest: Path, what: str) -> List[str]:
    if not path.is_file():
        raise Stop(f"{path} is missing; {what}")
    out: List[str] = []
    digest = t4a.sha256_file(path)
    if digest != pin:
        out.append(f"{path.name}: sha256 {digest[:16]}..., the certified file has "
                   f"{pin[:16]}...")
    if not manifest.is_file() or manifest.read_text(encoding="utf-8").split()[:1] != [digest]:
        out.append(f"{path.name} does not match its manifest {manifest.name}")
    return out


def order(items: Sequence[dict]) -> List[dict]:
    """T3d's order: by domain, then qid."""
    rank = {d: i for i, d in enumerate(techqa.DOMAINS)}
    return sorted(items, key=lambda it: (rank.get(it["domain"], len(rank)), it["qid"]))


def read_inputs(paths: Paths, pins: Optional[Dict[str, str]] = None) -> Inputs:
    pins = pins or {"t7": T7_BATCH_SHA256, "t4": T4_BATCH_SHA256, "t5d": T5D_RECORD_SHA256}
    if techqa.split_path(SPLIT).resolve() != paths.batch.resolve():
        raise Stop(f'the split "{SPLIT}" points to {techqa.split_path(SPLIT)}, '
                   f"not to {paths.batch}")
    fails = _pinned(paths.batch, pins["t7"], paths.batch.with_suffix(".sha256"),
                    "run stepT7e_assemble_batch.py --build first")
    fails += _pinned(paths.t4_batch, pins["t4"], paths.t4_batch.with_suffix(".sha256"),
                     "it is T4d's batch")
    fails += _pinned(paths.t5d, pins["t5d"], paths.t5d_manifest, "it is T5d's record")
    t7 = techqa.read_jsonl(paths.batch)
    t4 = techqa.read_jsonl(paths.t4_batch)
    rows = techqa.read_jsonl(paths.t5d)
    body = [r for r in rows if r.get("kind") != "header"]
    fixes = [r["new_item"] for r in body if r.get("outcome") == "fix"]
    gone = [r["qid"] for r in body]                     # fixed or dropped: out of v1.0
    missing = [q for q in gone if q not in {it["qid"] for it in t4}]
    if missing:
        fails.append(f"T5d names {len(missing)} qid(s) that are not in t4_batch1: "
                     f"{' '.join(missing[:4])}")
    kept = [it for it in t4 if it["qid"] not in set(gone)]
    round2 = order(t7 + fixes)
    v1 = order(kept + t7 + fixes)
    return Inputs(round2, v1, frozenset(it["qid"] for it in t7),
                  frozenset(it["qid"] for it in fixes), gone, fails)


# ---------------------------------------------------------------------------
# Checks (R2, R3)
# ---------------------------------------------------------------------------

def pair_of(detail: str) -> List[str]:
    """The qids a K2 flag names: "qidA~qidB: ..." for a pair, "qid: ..." for a
    duplicate qid."""
    return detail.split(":", 1)[0].split("~")


def check(inputs: Inputs, ext, sciq: Sequence[str]) -> "t4a.Result":
    """T4a's K1-K8 over round 2 (R3), then R2's K2 over the whole of v1.0: a
    pair the round-2 run could not see joins the item's own line."""
    res = t4a.run_checks(inputs.round2, ext, sciq)
    whole = t4a.k2_split(inputs.v1)
    for row in res.log:
        have = {(f["code"], f["detail"]) for f in row["flags"]}
        extra = [(c, d) for c, d in whole.get(row["qid"], []) if (c, d) not in have]
        if extra:
            row["flags"] = list(row["flags"]) + [OrderedDict([("code", c), ("detail", d)])
                                                 for c, d in extra]
    res.flags[:] = [OrderedDict([("qid", r["qid"]), ("domain", r["domain"]),
                                 ("kind", r["kind"]), ("flags", r["flags"])])
                    for r in res.log if r["flags"]]
    return res


def split_flags(inputs: Inputs, res) -> Tuple[List[str], List[Tuple[str, str, str]]]:
    """(L3 failures, flags for T4c2): a K2 pair wholly inside t7_batch1 is an
    L3 failure, since T7e checked it; any other pair is a flag (R2)."""
    fail, flag = [], []
    for r in res.log:
        for f in r["flags"]:
            if not f["code"].startswith("split."):
                continue
            if all(q in inputs.t7_qids for q in pair_of(f["detail"])):
                fail.append(f"{r['qid']}: {f['code']} - {f['detail']}")
            else:
                flag.append((r["qid"], f["code"], f["detail"].split(":", 1)[0]))
    return fail, flag


def locks(inputs: Inputs, res, again) -> "OrderedDict[str, List[str]]":
    fails: "OrderedDict[str, List[str]]" = OrderedDict((f"L{i}", []) for i in range(1, 5))
    fails["L1"] = list(inputs.fails)
    if len(inputs.round2) != ROUND2:
        fails["L1"].append(f"round 2 holds {len(inputs.round2)} items, {ROUND2} expected")
    if len(inputs.v1) != V1:
        fails["L1"].append(f"v1.0 would hold {len(inputs.v1)} items, {V1} expected")
    if [r["qid"] for r in res.log] != [it["qid"] for it in inputs.round2]:
        fails["L2"].append("the log does not hold one line per round-2 item, in order")
    for r in res.log:
        for f in r["flags"]:
            if not t4a.flag_ok(f["code"]):
                fails["L2"].append(f"{r['qid']}: unknown flag code {f['code']!r}")
            if f["code"].startswith("rule."):
                fails["L3"].append(f"{r['qid']}: {f['code']} - {f['detail']}")
    fails["L3"] += split_flags(inputs, res)[0]
    if (t4a.jsonl_bytes(again.log), t4a.jsonl_bytes(again.flags)) != \
            (t4a.jsonl_bytes(res.log), t4a.jsonl_bytes(res.flags)):
        fails["L4"].append("two runs of the checks differ")
    return fails


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def write_once(path: Path, data: bytes) -> str:
    if path.is_file():
        if path.read_bytes() != data:
            raise Stop(f"{path.name} exists with other content: an input changed. "
                       f"Nothing was written")
        return "unchanged"
    t4a.write_atomic(path, data)
    return "written"


def run_check(paths: Optional[Paths] = None, pins: Optional[Dict[str, str]] = None,
              ext_pins: Optional[Dict[str, object]] = None,
              opener=None) -> int:
    paths = paths or Paths()
    ext_pins = ext_pins or {"triviaqa": t4a.TQA_NOCONTEXT, "hotpotqa": t4a.HQA_DISTRACTOR,
                            "sciq": t4a.SCIQ}
    _lines.clear()
    was_say, t4a.say = t4a.say, say                 # T4a's report lands in this one
    try:
        say("=" * 78)
        say("  TRIAGE - Phase T, step T4a2: automatic checks, round 2 (T7's batch + "
            "T5d's fixes)")
        say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            + f"   python {sys.version.split()[0]}")
        say("=" * 78)
        try:
            pin = check_t4a_pin()
            if pin:
                raise Stop(pin)
            inputs = read_inputs(paths, pins)
            say(f"  round 2   : {len(inputs.round2)} items - {len(inputs.t7_qids)} from "
                f"{paths.batch.name}, {len(inputs.fix_qids)} T5d fixes "
                f"({' '.join(sorted(inputs.fix_qids))})")
            say(f"  v1.0      : {len(inputs.v1)} items for K2 - t4_batch1 without "
                f"{len(inputs.replaced)} replaced, plus round 2")
            say("  pinned files (downloaded once if missing):")
            for p in (ext_pins["triviaqa"], ext_pins["hotpotqa"], *ext_pins["sciq"]):
                t4a.ensure_pinned(p, paths, opener=opener)
                say(f"    {p.local_name:<42} {p.size / 1e6:6.1f} MB  sha256 matches")
            ext = t4a.ExternalIndex(t4a.external_questions(paths, ext_pins))
            sciq = t4a.sciq_golds(paths, ext_pins["sciq"])
        except (Stop, t4a.Stop) as exc:
            say(f"  STATUS: STOPPED - {exc}")
            _save(paths.report)
            return 2
        say(f"  external  : {len(ext.sets)} distinct questions (TriviaQA + HotpotQA "
            f"validation)")
        say(f"  SciQ      : {len(sciq)} golds")
        say("  re-running every template and snippet (K1), twice (L4) ...")
        res = check(inputs, ext, sciq)
        again = check(inputs, ext, sciq)
        fails = locks(inputs, res, again)
        t4a.report(inputs.round2, res)
        cross = split_flags(inputs, res)[1]
        say("")
        say(f"  R2  NEAR-DUPLICATES ACROSS v1.0 (a round-2 item paired with a round-1 item "
            f"or a T5d fix; flags for T4c2): {len(cross)}")
        for qid, code, pair in cross:
            say(f"    {qid:<12} {code}  {pair}")

        log_b = t4a.jsonl_bytes(res.log)
        flags_b = t4a.jsonl_bytes(res.flags)
        sciq_doc = OrderedDict([
            ("pinned", [OrderedDict([("repo", p.repo), ("revision", p.revision),
                                     ("file", p.file), ("sha256", p.sha256)])
                        for p in ext_pins["sciq"]]),
            ("generic_min", t4a.GENERIC_MIN), ("rule", "gold_match.targets(.., 'M3')"),
            ("stats", res.sciq)])
        sciq_b = (json.dumps(sciq_doc, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
        failed = any(fails.values())
        status = {}
        if not failed:
            try:
                for path, data in ((paths.log, log_b), (paths.flags, flags_b),
                                   (paths.sciq_stats, sciq_b)):
                    status[path.name] = write_once(path, data)
                write_once(paths.manifest, "".join(
                    f"{t4a.sha256_bytes(b)}  data/techqa/checks/{name}\n"
                    for name, b in ((paths.log.name, log_b), (paths.flags.name, flags_b),
                                    (paths.sciq_stats.name, sciq_b))).encode("utf-8"))
            except Stop as exc:
                say(f"  STATUS: STOPPED - {exc}")
                _save(paths.report)
                return 2
        say("")
        say("=" * 78)
        say("  LOCKS")
        for k, name in zip(fails, ("inputs", "coverage", "rules", "reproduce")):
            say(f"    {k} {name:<11} {'PASS' if not fails[k] else 'FAIL'}")
            for m in fails[k][:15]:
                say(f"         {m}")
            if len(fails[k]) > 15:
                say(f"         ... and {len(fails[k]) - 15} more")
        say("")
        if failed:
            say("  STATUS: FAIL - nothing was written; send this report to Claude.")
        else:
            say(f"  STATUS: PASS - {len(res.flags)} flagged items go to T4c2, with "
                f"T4b2's disagreements.")
            say(f"    log    : {paths.log.name}  sha256 {t4a.sha256_bytes(log_b)[:16]}...  "
                f"({status[paths.log.name]})")
            say(f"    flags  : {paths.flags.name}  sha256 {t4a.sha256_bytes(flags_b)[:16]}...  "
                f"({status[paths.flags.name]})")
            say("  NEXT")
            say("    T4b2 - the open-book verifier on Modal, over the same 2,019 items")
        say("  (A6: this report prints no question and no gold answer.)")
        say("=" * 78)
        _save(paths.report)
        return 1 if failed else 0
    finally:
        t4a.say = was_say


def _save(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    say(f"  report: {path}")


# ===========================================================================
# Tests
# ===========================================================================

class Tests(unittest.TestCase):

    def setUp(self):
        _echo[0] = False
        self.addCleanup(lambda: _echo.__setitem__(0, True))

    def _inputs(self, extra_t4=None):
        """A small v1.0 from T4a's own fixture: half of it plays round 1."""
        items = t4a._batch()
        half = len(items) // 2
        t4 = items[:half] + (extra_t4 or [])
        t7 = items[half:]
        return t4, t7

    def test_pins_are_full_digests(self):
        for pin in (T4A_CODE_SHA256, T7_BATCH_SHA256, T4_BATCH_SHA256, T5D_RECORD_SHA256):
            self.assertRegex(pin, r"^[0-9a-f]{64}$")
        self.assertEqual(ROUND2, 2019)
        self.assertIsNone(check_t4a_pin())

    def test_outputs_never_touch_round_one(self):
        p, q = Paths(), t4a.Paths()
        for name in ("log", "flags", "sciq_stats", "manifest", "report"):
            self.assertNotEqual(getattr(p, name), getattr(q, name))
            self.assertIn("t4a2", getattr(p, name).name.lower())
        self.assertEqual(p.local(t4a.TQA_NOCONTEXT), q.local(t4a.TQA_NOCONTEXT))

    def test_order_is_t3d_order(self):
        t4, t7 = self._inputs()
        mixed = list(reversed(t4 + t7))
        out = order(mixed)
        rank = {d: i for i, d in enumerate(techqa.DOMAINS)}
        keys = [(rank[it["domain"]], it["qid"]) for it in out]
        self.assertEqual(keys, sorted(keys))

    def test_cross_batch_near_duplicate_is_a_flag_not_a_failure(self):
        t4, t7 = self._inputs()
        twin = json.loads(json.dumps(next(it for it in t7
                                          if t4a.kind_of(it) == "grounded")))
        twin["qid"] = twin["qid"][:-4] + "9999"
        inputs = Inputs(order(t7), order(t4 + [twin] + t7), frozenset(it["qid"] for it in t7),
                        frozenset(), [], [])

        class _Ext:
            sets: List = []

            @staticmethod
            def best(text):
                return None
        res = check(inputs, _Ext(), [])
        fail, flag = split_flags(inputs, res)
        self.assertTrue(any(c == "split.near_duplicate" for _, c, _ in flag),
                        "the round-2 twin of a round-1 item is flagged")
        self.assertEqual(fail, [])
        fails = locks(inputs, res, check(inputs, _Ext(), []))
        self.assertEqual(fails["L3"], [], "a cross-batch pair goes to T4c2, not L3")
        self.assertEqual(fails["L4"], [])

    def test_a_pair_inside_t7_batch1_is_an_l3_failure(self):
        t4, t7 = self._inputs()
        g = [it for it in t7 if t4a.kind_of(it) == "grounded"]
        twin = json.loads(json.dumps(g[0]))
        twin["qid"] = twin["qid"][:-4] + "9998"
        t7b = t7 + [twin]
        inputs = Inputs(order(t7b), order(t4 + t7b), frozenset(it["qid"] for it in t7b),
                        frozenset(), [], [])

        class _Ext:
            sets: List = []

            @staticmethod
            def best(text):
                return None
        res = check(inputs, _Ext(), [])
        fails = locks(inputs, res, res)
        self.assertTrue(fails["L3"], "T7e already checked inside t7_batch1")

    def test_a_pair_with_a_t5d_fix_is_a_flag(self):
        t4, t7 = self._inputs()
        g = [it for it in t7 if t4a.kind_of(it) == "grounded"]
        fix = json.loads(json.dumps(g[0]))
        fix["qid"] = fix["qid"][:-4] + "9997"
        r2 = order(t7 + [fix])
        inputs = Inputs(r2, order(t4 + r2), frozenset(it["qid"] for it in t7),
                        frozenset([fix["qid"]]), [], [])

        class _Ext:
            sets: List = []

            @staticmethod
            def best(text):
                return None
        res = check(inputs, _Ext(), [])
        fail, flag = split_flags(inputs, res)
        self.assertEqual(fail, [], "T7e never saw the fixes")
        self.assertTrue(flag)

    def test_write_once(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            self.assertEqual(write_once(path, b"a\n"), "written")
            self.assertEqual(write_once(path, b"a\n"), "unchanged")
            with self.assertRaises(Stop):
                write_once(path, b"b\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T4a2 - automatic checks, round 2")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests only")
    mode.add_argument("--check", action="store_true", help="check round 2, write its log")
    args = ap.parse_args()
    if args.test:
        result = unittest.main(argv=[sys.argv[0], "-v"], exit=False).result
        return 0 if result.wasSuccessful() else 1
    return run_check()


if __name__ == "__main__":
    sys.exit(main())
