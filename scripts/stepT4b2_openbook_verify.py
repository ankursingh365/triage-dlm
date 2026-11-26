#!/usr/bin/env python3
r"""
Phase T, step T4b2 - the independent verifier, round 2 (Gemma 4 31B on Modal)
=============================================================================

    python scripts\stepT4b2_openbook_verify.py --test        # regression tests, no GPU
    modal run --detach scripts\stepT4b2_openbook_verify.py   # the verifier run (GPU)
        (add --gpu H100:2 if no A100-80GB is free; --limit 3 for a smoke run)
    python scripts\stepT4b2_openbook_verify.py --analyse     # re-read a saved raw file

Round 2 is what T4a2 checked: T7's 2,011 items and T5d's 8 fixed items. The
verifier sees the 1,805 grounded and computed ones (D18: executed items are not
re-checked), which makes 2,890 requests - two per grounded item (answer and
judge), one per computed item (program).

Why a new script
----------------
`scripts\stepT4b_openbook_verify.py` builds its requests from round 1's batch,
pinned, and its results overwrite `t4b_*` files without a write-once guard. This
file changes neither the verifier nor its rules. It **imports** T4b and calls
its `select_items`, `build_requests`, `requests_digest`, `analyse` and `report`,
so V1-V5 and T4b's L1-L4 are T4b's own; it takes round 2's items from T4a2's
`read_inputs`, so "round 2" has one definition; and on the GPU it runs **T4b's
own `_generate`**, not a copy: T4b's file is added to the image, and this file's
Modal function only imports it and calls it. The image is T4b's - the same base,
pip pins and environment - so Modal reuses round 1's cached layers. It refuses
to start if T4b's code digest is not the pinned one.

Its own, written 2026-11-15 before its first run
------------------------------------------------
W1  Round 2's items are T4a2's (2,019; pinned inputs), and T4a2 must have run:
    its log exists and matches its manifest.
W2  Its own files: `t4b2_raw.jsonl`, `t4b2_verify.jsonl`,
    `t4b2_disagreements.jsonl`, `t4b2.sha256`, `outputs\stepT4b2_verify.txt`
    (`t4b2_smoke_*` for a smoke run). Each is written once; a second analysis of
    the same raw file reports "unchanged", and other content stops the run.
    Round 1's files are never touched.
W3  The raw outputs go to the same Volume as round 1's ("techqa-t4b-out"),
    named by the requests' sha256, so the two rounds cannot collide.

A6: the report prints qids, codes and counts - no gold, no verifier answer.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import unittest
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts", Path("/root")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import stepT4b_openbook_verify as t4b                                 # noqa: E402

try:                    # on the laptop; the Modal container carries this file and T4b's
    from src import techqa                                           # noqa: E402
    import stepT4a2_auto_checks as t4a2                              # noqa: E402
    LOCAL = True
except ImportError:                                                  # pragma: no cover
    LOCAL = False
try:
    import modal
except ImportError:                                                  # pragma: no cover
    modal = None

T4B_CODE_SHA256 = "576d4f46ea445bcfa26987e64cc1f79843fa187a7308fdef717abbc8bc4adcb2"
T4B_FILE = Path(t4b.__file__).resolve()
VOLUME_OUT = "techqa-t4b-out"
N_REQUESTS = 2 * (1077 + 8) + 720                                   # 2,890


def code_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")
                          .rstrip(b"\n")).hexdigest()


def check_t4b_pin() -> Optional[str]:
    got = code_digest(T4B_FILE)
    if T4B_CODE_SHA256 in ("PIN_ME", got):
        return None
    return (f"{T4B_FILE.name} has code digest {got[:16]}..., the pinned one is "
            f"{T4B_CODE_SHA256[:16]}... - T4b is sealed and must not change")


# ===========================================================================
# The GPU part: T4b's own _generate, in T4b's own image
# ===========================================================================

if modal is not None:
    app = modal.App("techqa-t4b2")
    image = (modal.Image.from_registry(t4b.BASE_IMAGE, add_python="3.12")
             .entrypoint([])
             .pip_install(*t4b.PIP_PINS)
             .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/root/.cache/huggingface"})
             .add_local_file(str(T4B_FILE), "/root/stepT4b_openbook_verify.py"))
    hf_vol = modal.Volume.from_name("techqa-hf-cache", create_if_missing=True)
    vllm_vol = modal.Volume.from_name("techqa-vllm-cache", create_if_missing=True)
    out_vol = modal.Volume.from_name(VOLUME_OUT, create_if_missing=True)

    @app.function(image=image, gpu=t4b.GPU, timeout=60 * 60,
                  volumes={"/root/.cache/huggingface": hf_vol, "/root/.cache/vllm": vllm_vol,
                           "/out": out_vol})
    def generate(requests: List[dict], requests_sha256: str, limit: int = 0) -> dict:
        import stepT4b_openbook_verify as verifier          # T4b's file, in /root
        return verifier._generate(requests, requests_sha256, limit)

    @app.local_entrypoint()
    def main(limit: int = 0, gpu: str = "") -> None:
        sys.exit(run_remote(limit=limit, gpu=gpu))


# ===========================================================================
# The laptop part
# ===========================================================================

class Paths(t4b.Paths):
    """T4b's layout, with round 2's own names (W2)."""

    def _f(self, name: str) -> Path:
        prefix = "t4b2_smoke" if self.smoke else "t4b2"
        return self.techqa_dir / "checks" / f"{prefix}_{name}"

    @property
    def manifest(self) -> Path:
        return self.techqa_dir / "checks" / ("t4b2_smoke.sha256" if self.smoke
                                             else "t4b2.sha256")

    @property
    def report(self) -> Path:
        return self.out_dir / ("stepT4b2_smoke.txt" if self.smoke else "stepT4b2_verify.txt")

    @property
    def t4a2_log(self) -> Path:
        return self.techqa_dir / "checks" / "t4a2_auto.jsonl"

    @property
    def t4a2_manifest(self) -> Path:
        return self.techqa_dir / "checks" / "t4a2.sha256"


class Stop(RuntimeError):
    """The run cannot go on; nothing was written."""


def load_round2(paths: Paths):
    """W1: round 2's items, as T4a2 defined and checked them."""
    pin = check_t4b_pin()
    if pin:
        raise Stop(pin)
    if not paths.t4a2_log.is_file() or not paths.t4a2_manifest.is_file():
        raise Stop("T4a2 has not run: t4a2_auto.jsonl or t4a2.sha256 is missing")
    digest = t4b.sha256_bytes(paths.t4a2_log.read_bytes())
    if digest not in paths.t4a2_manifest.read_text(encoding="utf-8").split():
        raise Stop("t4a2_auto.jsonl does not match its manifest t4a2.sha256")
    a2 = t4a2.Paths(techqa_dir=paths.techqa_dir, out_dir=paths.out_dir)
    inputs = t4a2.read_inputs(a2)
    return inputs.round2, list(inputs.fails)


def write_once(path: Path, data: bytes) -> str:
    if path.is_file():
        if path.read_bytes() != data:
            raise Stop(f"{path.name} exists with other content. Nothing was written; send "
                       f"this to Claude")
        return "unchanged"
    t4b.write_atomic(path, data)
    return "written"


def finish(paths: Paths, items: List[dict], fails: List[str], limit: int) -> int:
    """T4b's analysis and report over round 2, with W2's write-once files."""
    lines = techqa.read_jsonl(paths.raw)
    header, raw = lines[0], lines[1:]
    limit = header.get("meta", {}).get("limit", limit) or 0
    reqs = t4b.build_requests(t4b.select_items(items, limit))
    res = t4b.analyse(items, reqs, header, raw, fails)
    if not limit and len(reqs) != N_REQUESTS:
        res.fails["L1"].append(f"{len(reqs)} requests, {N_REQUESTS} expected for round 2")
    code = t4b.report(res, header, paths, limit)
    # T4b's report names itself; say which round this is.
    text = paths.report.read_text(encoding="utf-8").replace(
        "step T4b: the independent verifier",
        "step T4b2: the independent verifier, round 2", 1).replace(
        "go to T4c.", "go to T4c2.", 1)
    paths.report.write_text(text, encoding="utf-8")
    if code != 0:
        return code
    vb, db = t4b.jsonl_bytes(res.rows), t4b.jsonl_bytes(res.disagreements)
    try:
        status = [write_once(paths.verify, vb), write_once(paths.disagreements, db)]
        write_once(paths.manifest, "".join(
            f"{t4b.sha256_bytes(b)}  data/techqa/checks/{p.name}\n"
            for p, b in ((paths.raw, paths.raw.read_bytes()), (paths.verify, vb),
                         (paths.disagreements, db))).encode("utf-8"))
    except Stop as exc:
        print(f"  STOPPED - {exc}")
        return 2
    print(f"  verify {paths.verify.name} ({status[0]}), disagreements "
          f"{paths.disagreements.name} ({status[1]}): {len(res.disagreements)} go to T4c2")
    return 0


def run_remote(limit: int = 0, gpu: str = "", paths: Optional[Paths] = None) -> int:
    """`modal run`: build round 2's requests here, generate on Modal with T4b's
    own code, save the raw outputs at once, then analyse."""
    paths = paths or Paths(smoke=bool(limit))
    try:
        items, fails = load_round2(paths)
    except (Stop, t4a2.Stop) as exc:
        print(f"  STOPPED - {exc}")
        return 2
    if fails:
        print("  STOPPED - " + fails[0])
        return 2
    if paths.raw.is_file():
        print(f"  {paths.raw.name} exists already; analyse it instead:")
        print("    python scripts\\stepT4b2_openbook_verify.py --analyse"
              + (f" --limit {limit}" if limit else ""))
        return 2
    reqs = t4b.build_requests(t4b.select_items(items, limit))
    digest = t4b.requests_digest(reqs)
    n_g = sum(1 for r in reqs if r["mode"] == "answer")
    n_c = sum(1 for r in reqs if r["mode"] == "program")
    print(f"  round 2: {len(items)} items; {n_g} grounded and {n_c} computed -> "
          f"{len(reqs)} requests (sha256 {digest[:16]}...)")
    print(f"  model {t4b.MODEL} @ {t4b.REVISION[:12]}, vLLM {t4b.VLLM_VERSION}, "
          f"GPU {gpu or t4b.GPU}")
    print("  If this terminal loses its connection, the run goes on (--detach). Fetch it with:")
    print(f"    modal volume get {VOLUME_OUT} t4b_raw_{digest[:16]}.jsonl {paths.raw}")
    print("    python scripts\\stepT4b2_openbook_verify.py --analyse"
          + (f" --limit {limit}" if limit else ""))
    fn = generate.with_options(gpu=gpu) if gpu else generate
    out = fn.remote([{k: r[k] for k in ("id", "prompt", "max_tokens")} for r in reqs],
                    digest, limit)
    t4b.write_atomic(paths.raw, t4b.raw_bytes(out["meta"], out["rows"]))   # = the Volume's
    print(f"  raw outputs saved: {paths.raw}")
    return finish(paths, items, fails, limit)


def run_analyse(limit: int = 0, paths: Optional[Paths] = None) -> int:
    paths = paths or Paths(smoke=bool(limit))
    if not paths.raw.exists():
        print(f"  {paths.raw} is missing; run the verifier first "
              f"(modal run --detach scripts\\stepT4b2_openbook_verify.py).")
        return 2
    try:
        items, fails = load_round2(paths)
    except (Stop, t4a2.Stop) as exc:
        print(f"  STOPPED - {exc}")
        return 2
    return finish(paths, items, fails, limit)


# ===========================================================================
# --test (no Modal, no GPU)
# ===========================================================================

class Tests(unittest.TestCase):

    def setUp(self):
        t4b._echo[0] = False
        self.addCleanup(lambda: t4b._echo.__setitem__(0, True))

    def test_outputs_never_touch_round_one(self):
        for smoke in (False, True):
            p, q = Paths(smoke=smoke), t4b.Paths(smoke=smoke)
            for name in ("raw", "verify", "disagreements", "manifest", "report"):
                self.assertNotEqual(getattr(p, name), getattr(q, name))
                self.assertIn("t4b2", getattr(p, name).name.lower())

    def test_the_pin_and_the_request_count(self):
        self.assertIsNone(check_t4b_pin())
        self.assertEqual(N_REQUESTS, 2890)

    def test_requests_skip_executed_items(self):
        items = t4b._items()
        exe = OrderedDict(items[0])
        exe = OrderedDict((k, v) for k, v in exe.items())
        exe["qid"] = "prog_30036"
        exe["source"] = OrderedDict(exe["source"], kind="executed")
        reqs = t4b.build_requests(t4b.select_items(items + [exe]))
        self.assertNotIn("prog_30036", {r["qid"] for r in reqs})
        g = sum(1 for it in items if it["source"]["kind"] == "grounded")
        c = sum(1 for it in items if it["source"]["kind"] == "computed")
        self.assertEqual(len(reqs), 2 * g + c)

    def test_finish_writes_once_and_names_round_two(self):
        import tempfile
        from unittest import mock
        items = t4b._items()
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(techqa_dir=Path(tmp) / "techqa", out_dir=Path(tmp) / "out")
            reqs = t4b.build_requests(t4b.select_items(items))
            header = OrderedDict([("kind", "header"), ("meta", OrderedDict([
                ("model", t4b.MODEL), ("snapshot", t4b.REVISION), ("vllm", t4b.VLLM_VERSION),
                ("tensor_parallel", t4b.TENSOR_PARALLEL), ("gpu_count", 2),
                ("requests_sha256", t4b.requests_digest(reqs)), ("limit", 0),
                ("prompt_texts_sha256", t4b.prompt_texts_sha256())]))])
            t4b.write_atomic(paths.raw, t4b.jsonl_bytes([header] + t4b._raw(reqs, t4b.GOOD)))
            with mock.patch.object(sys.modules[__name__], "N_REQUESTS", len(reqs)):
                self.assertEqual(finish(paths, items, [], 0), 0)
                self.assertTrue(paths.verify.is_file() and paths.manifest.is_file())
                text = paths.report.read_text(encoding="utf-8")
                self.assertIn("step T4b2: the independent verifier, round 2", text)
                self.assertEqual(finish(paths, items, [], 0), 0)        # unchanged
                paths.verify.write_bytes(b"{}\n")
                self.assertEqual(finish(paths, items, [], 0), 2)        # other content

    def test_a_wrong_request_count_fails_l1(self):
        import tempfile
        items = t4b._items()
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(techqa_dir=Path(tmp) / "techqa", out_dir=Path(tmp) / "out")
            reqs = t4b.build_requests(t4b.select_items(items))
            header = OrderedDict([("kind", "header"), ("meta", OrderedDict([
                ("model", t4b.MODEL), ("snapshot", t4b.REVISION), ("vllm", t4b.VLLM_VERSION),
                ("tensor_parallel", t4b.TENSOR_PARALLEL), ("gpu_count", 2),
                ("requests_sha256", t4b.requests_digest(reqs)), ("limit", 0),
                ("prompt_texts_sha256", t4b.prompt_texts_sha256())]))])
            t4b.write_atomic(paths.raw, t4b.jsonl_bytes([header] + t4b._raw(reqs, t4b.GOOD)))
            self.assertEqual(finish(paths, items, [], 0), 1)
            self.assertIn("expected for round 2", paths.report.read_text(encoding="utf-8"))
            self.assertFalse(paths.verify.exists())

    def test_load_round2_needs_t4a2(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(techqa_dir=Path(tmp) / "techqa", out_dir=Path(tmp) / "out")
            with self.assertRaises(Stop):
                load_round2(paths)

    @unittest.skipIf(modal is None, "modal is not installed")
    def test_the_modal_app_uses_t4b_image_and_volume(self):
        self.assertIsInstance(generate, modal.Function)
        self.assertEqual(app.name, "techqa-t4b2")
        self.assertEqual(VOLUME_OUT, "techqa-t4b-out")


def main_cli() -> int:
    ap = argparse.ArgumentParser(description="Phase T, step T4b2 - the verifier, round 2")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests (no GPU)")
    mode.add_argument("--analyse", action="store_true", help="analyse a saved raw file")
    ap.add_argument("--limit", type=int, default=0, help="the smoke run's limit, if any")
    args = ap.parse_args()
    if args.test:
        result = unittest.main(argv=[sys.argv[0], "-v"], exit=False).result
        return 0 if result.wasSuccessful() else 1
    return run_analyse(limit=args.limit)


if __name__ == "__main__":
    sys.exit(main_cli())
