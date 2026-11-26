"""
The ten datasets of TRIAGE, in one place (step T8)
==================================================

    from src import dataset_registry as dr
    dr.DATASETS                                  # the ten names, in a fixed order
    dr.traj_path("dream", "techqa_cs", "cs_10001")
    dr.mode_rule_basis("llada", "techqa_physics")  # "transfer"
    mode = dr.classify(row, "llada", "techqa_physics")

Until step T8 every script restated these facts: which datasets exist, where a
model's trajectories for each of them live, which matcher scores them. Phase T
adds seven datasets, so from T8 on they are read from here
(claude/stepT8-design.md, section 8).

The order of DATASETS is fixed. The first three are the order step 22c's fold
seeds depend on ("never insert before them", the plan's rule for cross-fitting);
techqa's seven follow in `techqa.DOMAINS` order.

The mode rule and techqa
------------------------
`label_failure_mode.classify()` labels any dataset with fact-QA cuts, so step 23f
added `CALIBRATED`: the four (model, dataset) cells whose cuts were fitted and
validated on that cell's own blind hand labels. The plan's row for T8 said that
techqa would be added to that set. It is not, for two reasons, and this module
holds techqa's entry instead (Ankur approved T8.D5, 2026-11-16):

  * step 23f's certified scripts pin `label_failure_mode.py`'s additions object
    by object - `CALIBRATED` among them - so any edit to that module would make
    them stop on a rerun;
  * T6d found that techqa is admitted on a different basis. The rule's
    locked_in class transferred (precision 0.667 on LLaDA and 0.794 on Dream,
    against registered bars of 0.385 and 0.407), but the four-class partition
    did not (kappa between the rule and the hand labels -0.00 and 0.34). Calling
    techqa "calibrated" would hide that.

So every (model, dataset) cell has exactly one basis:

    fitted     the cell's cuts were fitted on its own hand labels      CALIBRATED
    transfer   admitted by T6d's transfer check (D35)                  techqa x 2
    none       the rule is refused                                     CommonsenseQA

and `classify()` here labels a cell with a basis by the certified rule with that
model's Phase F cuts, and refuses a cell without one. Every techqa per-mode
report prints the basis (`mode_rule_basis`). What T11 and T13 make of techqa's
labels - the rule's, the hand labels, or both - is theirs to fix before any
techqa per-mode number.

techqa v1.0
-----------
`TECHQA_V1` holds what the freeze handed over (claude/stepT7-composition.md, 3r):
the split the loader reads v1.0 under, the manifest and its sha256, the item
counts per dataset, per kind and in all, and the folder to upload. T7f froze
v1.0 on 2026-11-18 (2,423 items); the values below are its report's handover.

Nothing here reads a model output or a gold answer.
"""

from pathlib import Path
from typing import Dict, Mapping, Optional

from . import config, label_failure_mode as lfm, techqa

ARMS = ("llada", "dream")

FACT = ("triviaqa", "hotpotqa")
COMMONSENSE = ("commonsenseqa",)
TECHQA = tuple(techqa.DATASET_PREFIX + d for d in techqa.DOMAINS)
DATASETS = FACT + COMMONSENSE + TECHQA

FAMILY: Dict[str, str] = {**{d: "fact" for d in FACT},
                          **{d: "commonsense" for d in COMMONSENSE},
                          **{d: "technical" for d in TECHQA}}

# ---------------------------------------------------------------------------
#  Where each model's trajectories live
# ---------------------------------------------------------------------------
# Phase C's roots are step 11's and step 13d's; the CommonsenseQA folder names
# are steps 12b's and 13d's (step 19c reads all six the same way). techqa's
# roots are T6b's (src/techqa_pilot.py), beside Phase C's and never inside them.
DREAM_TAG = f"dream_g{config.GEN_LENGTH}s{config.DENOISING_STEPS}_origin"
ROOTS: Dict[str, Dict[str, Path]] = {
    "llada": {"phasec": config.TRAJ_DIR / "phasec" / config.RUN_TAG,
              "techqa": config.TRAJ_DIR / "techqa" / config.RUN_TAG},
    "dream": {"phasec": config.TRAJ_DIR / "phasec_dream" / DREAM_TAG,
              "techqa": config.TRAJ_DIR / "techqa_dream" / DREAM_TAG},
}
PHASEC_SUBDIR: Dict[str, Dict[str, str]] = {
    "llada": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
              "commonsenseqa": "commonsenseqa_brief"},
    "dream": {"triviaqa": "triviaqa", "hotpotqa": "hotpotqa",
              "commonsenseqa": "commonsenseqa"},
}


def _known(arm: str, dataset: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"unknown model {arm!r}; expected one of {ARMS}")
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")


def traj_dir(arm: str, dataset: str) -> Path:
    """The folder that holds one model's trajectories for one dataset."""
    _known(arm, dataset)
    if dataset in TECHQA:
        return ROOTS[arm]["techqa"] / dataset
    return ROOTS[arm]["phasec"] / PHASEC_SUBDIR[arm][dataset]


def traj_path(arm: str, dataset: str, qid: str) -> Path:
    return traj_dir(arm, dataset) / f"{qid}.npz"


# ---------------------------------------------------------------------------
#  Which matcher scores each dataset
# ---------------------------------------------------------------------------
MATCHER: Dict[str, str] = {**{d: "string" for d in FACT + COMMONSENSE},
                           **{d: "techqa-match/1" for d in TECHQA}}
MATCHER_NOTE: Dict[str, str] = {
    "string": "string matching of steps 15-16 (the judge was rejected); certified labels "
              "in the step 18f and 19a tables",
    "techqa-match/1": "src/techqa_match.py, frozen at code digest d83fc7e9... before any "
                      "model answered a techqa item; certified at T6c (agreement 1.000 per arm)",
}

# ---------------------------------------------------------------------------
#  The basis on which the failure-mode rule may label a cell
# ---------------------------------------------------------------------------
BASIS_FITTED = "fitted"
BASIS_TRANSFER = "transfer"
BASIS_NONE = "none"
BASES = (BASIS_FITTED, BASIS_TRANSFER, BASIS_NONE)

# T6d's result (claude/stepT6-preregistration.md, 10.8a): D35's criterion held in
# both arms, so every techqa dataset is admitted for both models.
TRANSFER = frozenset((arm, d) for arm in ARMS for d in TECHQA)
TRANSFER_EVIDENCE: Dict[str, Mapping[str, object]] = {
    "llada": {"locked_in_precision": 0.667, "criterion": 0.385, "kappa_weighted": -0.001},
    "dream": {"locked_in_precision": 0.794, "criterion": 0.407, "kappa_weighted": 0.335},
}
TRANSFER_SOURCE = "T6d, D35 (claude/stepT6-preregistration.md 10.8a)"


def mode_rule_basis(arm: str, dataset: str) -> str:
    """"fitted", "transfer" or "none". The fitted cells are read from
    `label_failure_mode.CALIBRATED` itself, never restated here."""
    _known(arm, dataset)
    if (arm, dataset) in lfm.CALIBRATED:
        return BASIS_FITTED
    if (arm, dataset) in TRANSFER:
        return BASIS_TRANSFER
    return BASIS_NONE


def classify(row: Mapping, arm: str, dataset: str) -> str:
    """The failure mode of one WRONG answer, by the certified rule with the
    model's Phase F cuts, on a cell with a basis. Raises on a cell without one."""
    basis = mode_rule_basis(arm, dataset)
    if basis == BASIS_NONE:
        raise ValueError(f"the mode rule has no basis on ({arm!r}, {dataset!r}): its cuts "
                         f"were never validated there")
    return lfm.classify_calibrated(row, arm, dataset,
                                   allow_uncalibrated=(basis == BASIS_TRANSFER))


# ---------------------------------------------------------------------------
#  techqa v1.0, as the freeze hands it over (set when T7 freezes v1.0)
# ---------------------------------------------------------------------------
# A dict with exactly V1_KEYS:
#   split            the split name src/techqa.py registers for v1.0
#   manifest         the manifest's path relative to techqa.TECHQA_DIR
#   manifest_sha256  the manifest file's sha256 (64 hex)
#   counts           {techqa dataset: items}, all seven
#   counts_by_kind   {kind: items}, all three of techqa.KINDS
#   total            the items in all
#   upload           the folder the Modal run needs, relative to techqa.TECHQA_DIR
# T7f's freeze, 2026-11-18 (outputs\stepT7f_freeze.txt, "HANDOVER TO T8"). The split
# file techqa_v1.0.jsonl has sha256 6d5b8658c3230a1c4f897b71bafb6993f10fbf5e078842fd064b2abee44a41ef
# and is listed in the manifest, so the manifest's pin covers it.
TECHQA_V1: Optional[Dict[str, object]] = {
    "split": "v1.0",
    "manifest": "v1.0/MANIFEST.sha256",
    "manifest_sha256": "380ad66462738f2243100939d78c08aa9a6bf990c3059f37aeb12d4f530927a2",
    "counts": {"techqa_physics": 350, "techqa_chemistry": 343, "techqa_biology": 326,
               "techqa_engineering": 356, "techqa_cs": 347, "techqa_programming": 353,
               "techqa_maths": 348},
    "counts_by_kind": {"grounded": 1279, "computed": 895, "executed": 249},
    "total": 2423,
    "upload": "v1.0",
}
V1_KEYS = ("split", "manifest", "manifest_sha256", "counts", "counts_by_kind", "total",
           "upload")


def check_v1_spec(spec: Optional[Mapping]) -> Optional[str]:
    """Why a v1.0 spec is unusable, or None when it is well-formed."""
    if spec is None:
        return "techqa v1.0 is not frozen yet (dataset_registry.TECHQA_V1 is None)"
    if set(spec) != set(V1_KEYS):
        return f"TECHQA_V1 must have exactly the keys {V1_KEYS}"
    sha = str(spec["manifest_sha256"])
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        return "TECHQA_V1['manifest_sha256'] is not a sha256"
    for key, names, what in (("counts", TECHQA, "all seven techqa datasets"),
                             ("counts_by_kind", techqa.KINDS, "all three kinds")):
        counts = spec[key]
        if not isinstance(counts, Mapping) or set(counts) != set(names):
            return f"TECHQA_V1[{key!r}] must give {what}"
        if any(not isinstance(n, int) or n <= 0 for n in counts.values()):
            return f"TECHQA_V1[{key!r}] must be positive integers"
        if sum(counts.values()) != spec["total"]:
            return f"TECHQA_V1[{key!r}] do not add up to TECHQA_V1['total']"
    return None
