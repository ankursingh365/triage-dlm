"""
The T6 pilot: which items, and where their trajectories live (Phase T, step T6)
===============================================================================

    from src import techqa_pilot as tp
    items = tp.load_s1()                 # the 350 S1 items, checked against their pins
    tp.traj_path("llada", item)          # where step T6b writes an item's trajectory
    tp.seed_for(item["qid"])             # the seed set before that item is generated

S1 is T5's rule H1 (claude/stepT5-preregistration.md), restated here so that no
T6 step imports a T5 script: in t4_batch1, each (domain, kind) stratum's items
are ranked by sha256("techqa-T5:20260909:" + qid) and the first k are taken,
k = 50 for biology's grounded items and 25 for every other stratum. 350 items.
The restatement is checked three ways: the batch against its pin, the 350 qids
against S1_SHA256, and (on Ankur's laptop, by step T6b --check) against the S1
rows of T5's own t5_sample.json. The three items H2 added to T5 (S2) are not in
the pilot.

Trajectory roots, one per arm, beside Phase C's and never inside them:

    LLaDA   data/trajectories/techqa/g64s64b32/<dataset>/<qid>.npz
    Dream   data/trajectories/techqa_dream/dream_g64s64_origin/<dataset>/<qid>.npz

The run tags are Phase C's (`config.RUN_TAG`, step 13d's DREAM_TAG), so a change
of decoder settings is a different directory, as in Phase C.

Seeds. LLaDA decodes at temperature 0 and draws no random number. Dream's
"origin" sampler draws, at every round, which masked positions to reveal, so a
Dream trajectory depends on the random state. Step 13d never seeded it, so a
Phase C Dream trajectory cannot be regenerated exactly. T6b seeds python, numpy
and torch before every item with `seed_for(qid)`, so each trajectory can be
regenerated on its own, in any order. The decoder is otherwise Phase C's.

Nothing here reads a model output.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import config, techqa

SPLIT = "t4_batch1"
BATCH_SHA256 = "f2269ba9b1596ca0b4695deb2056652fde34fc37f145805c2d1a2395e0f9aad1"
SAMPLE_SEED = "techqa-T5:20260909:"                       # H1
K_DEFAULT = 25
K_BY_STRATUM: Dict[Tuple[str, str], int] = {("biology", "grounded"): 50}
S1_N = 350
S1_SHA256 = "75899de883315b3f9f19eafbe4482a772a65466ff6c01762cb0f20d05df92be4"
T5_SAMPLE = "t5_sample.json"
T5_SAMPLE_SHA256 = "74e9b69b2f251cebe21f6d8976e2c8bc96ebff8cd13f10e7b9d1a88ff0dc5a13"

ARMS = ("llada", "dream")
DREAM_TAG = f"dream_g{config.GEN_LENGTH}s{config.DENOISING_STEPS}_origin"   # step 13d's
TRAJ_ROOTS: Dict[str, Path] = {
    "llada": config.TRAJ_DIR / "techqa" / config.RUN_TAG,
    "dream": config.TRAJ_DIR / "techqa_dream" / DREAM_TAG,
}
DREAM_LOCK_DIR = config.TRAJ_DIR / "dream_lock" / DREAM_TAG       # step 13c's gate
T6_DIR = techqa.TECHQA_DIR / "t6"                                  # manifests, answers
SEED_PREFIX = "techqa-T6b:20260909:"


class PinError(RuntimeError):
    """An input does not match its pin."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(str(text).encode("utf-8"))


def kind_of(item: dict) -> str:
    return item["source"]["kind"]


def rank_key(seed: str, qid: str) -> str:
    return sha256_text(seed + qid)


def k_for(domain: str, kind: str) -> int:
    return K_BY_STRATUM.get((domain, kind), K_DEFAULT)


def draw_s1(items: Iterable[dict]) -> List[str]:
    """H1: the S1 qids, stratum by stratum (techqa.DOMAINS x techqa.KINDS order)."""
    strata: Dict[Tuple[str, str], List[dict]] = {}
    for it in items:
        strata.setdefault((it["domain"], kind_of(it)), []).append(it)
    out: List[str] = []
    for key in sorted(strata, key=lambda k: (techqa.DOMAINS.index(k[0]), techqa.KINDS.index(k[1]))):
        ranked = sorted(strata[key], key=lambda it: rank_key(SAMPLE_SEED, it["qid"]))
        k = k_for(*key)
        if len(ranked) < k:
            raise PinError(f"stratum {key} holds {len(ranked)} items, fewer than k = {k}")
        out.extend(it["qid"] for it in ranked[:k])
    return out


def qids_digest(qids: Iterable[str]) -> str:
    """sha256 of the sorted qids joined by newlines."""
    return sha256_text("\n".join(sorted(qids)))


def batch_path() -> Path:
    return techqa.split_path(SPLIT)


def t5_sample_path() -> Path:
    return techqa.TECHQA_DIR / "human" / "t5" / T5_SAMPLE


def load_s1(path: Optional[Path] = None, batch_sha: Optional[str] = BATCH_SHA256,
            s1_sha: Optional[str] = S1_SHA256) -> List[dict]:
    """The S1 items of the batch, sorted by qid, after the pin checks.
    Raises FileNotFoundError when the batch is missing and PinError on a mismatch.
    Tests pass their own pins (None skips a check)."""
    path = Path(path) if path else batch_path()
    if not path.exists():
        raise FileNotFoundError(str(path))
    data = path.read_bytes()
    if batch_sha is not None and sha256_bytes(data) != batch_sha:
        raise PinError(f"{path.name} has sha256 {sha256_bytes(data)[:16]}..., "
                       f"pinned {batch_sha[:16]}...")
    items = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    qids = draw_s1(items)
    if s1_sha is not None and (len(qids) != S1_N or qids_digest(qids) != s1_sha):
        raise PinError(f"S1 drawn from {path.name} is {len(qids)} items with digest "
                       f"{qids_digest(qids)[:16]}..., pinned {S1_N} and {s1_sha[:16]}...")
    by_qid = {it["qid"]: it for it in items}
    return [by_qid[q] for q in sorted(qids)]


def t5_s1_qids(path: Optional[Path] = None) -> Optional[List[str]]:
    """The S1 qids as T5 recorded them (t5_sample.json), or None if the file is
    not here. Checked against T5_SAMPLE_SHA256 first."""
    path = Path(path) if path else t5_sample_path()
    if not path.exists():
        return None
    data = path.read_bytes()
    if sha256_bytes(data) != T5_SAMPLE_SHA256:
        raise PinError(f"{path.name} does not match its pin (T5 packet check L5)")
    doc = json.loads(data.decode("utf-8"))
    return sorted(r["qid"] for r in doc["items"] if r.get("s1"))


def dataset_of(item: dict) -> str:
    return techqa.DATASET_PREFIX + item["domain"]


def strata_counts(items: Sequence[dict]) -> "Counter":
    return Counter((it["domain"], kind_of(it)) for it in items)


def question_sha256(question: str) -> str:
    return sha256_text(question)


def seed_for(qid: str) -> int:
    """A 32-bit seed per item: the first 8 hex digits of sha256(SEED_PREFIX + qid)."""
    return int(sha256_text(SEED_PREFIX + qid)[:8], 16)


def traj_path(arm: str, item: dict, roots: Optional[Dict[str, Path]] = None) -> Path:
    roots = roots or TRAJ_ROOTS
    return Path(roots[arm]) / dataset_of(item) / f"{item['qid']}.npz"


def manifest_path(arm: str, t6_dir: Optional[Path] = None) -> Path:
    return Path(t6_dir or T6_DIR) / f"t6b_manifest_{arm}.json"


def answers_path(arm: str, t6_dir: Optional[Path] = None) -> Path:
    return Path(t6_dir or T6_DIR) / f"t6b_answers_{arm}.jsonl"
