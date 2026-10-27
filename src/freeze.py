"""
The freeze of the certified Phase C-F outputs, and the regression harness
=========================================================================

Step 23c (Phase F2). Everything a later step needs in order to show that it
changed no number Phase F reported.

    from src import freeze

    freeze.assert_frozen([TABLE_CSV, FEATURES_CSV])     # stops if a certified input changed
    diff = freeze.diff_code(freeze.load_manifest())     # what changed in src/ since the freeze
    print("\\n".join(freeze.format_code_diff(diff)))

Phase F's numbers rest on files written by plan steps 9-23: trajectories,
dataset caches, label tables, feature and score tables, the per-mode table.
Phase F2 and Phase T extend the shared modules those files came from. This
module makes one promise checkable: no certified number changes silently.

What is recorded
----------------
1. **Outputs.** Every file under outputs/ written by plan steps 9-23 (the F2
   steps, 23c onward, write no certified output), every cache under data/raw/,
   and every trajectory under data/trajectories/ except techqa/, which is
   Phase T's own root. Each file is recorded by sha256 and size; tables also
   by row count.
2. **Code.** Every module in src/ is fingerprinted OBJECT BY OBJECT: one hash
   per top-level function, per method, per class body (its statements other
   than methods) and per top-level assignment, plus a multiset of hashes for
   the remaining top-level statements (imports, loops). The certified step
   scripts are recorded by file hash.

How the two records are used
----------------------------
Outputs never change. A certified file that differs from its record, a missing
one, or a new file inside a frozen trajectory folder is a FAIL.

Code may grow. The plan's rule 3 says a shared module is extended, never
changed in meaning. `diff_code` therefore sorts every difference into

    added     a new function, method, class or assignment - fine
    changed   an object that existed at the freeze now has different code
    removed   an object that existed at the freeze is gone

A change or a removal needs regression evidence: the certified outputs that
depend on the module (DEPENDS) are recomputed by the step that made the edit,
and they must match. Docstrings, comments, blank lines and the order of
definitions are not code, so editing them is not a change.

Why the fingerprints have their own serialisation
-------------------------------------------------
The record is built on Modal (Python 3.11); a check may run on the laptop
(Python 3.13). `ast.dump` is not stable across those versions: 3.12 added
`type_params` to every function and class, and 3.13 omits empty fields. A
fingerprint therefore walks the tree itself - node type plus fields - and skips
empty fields, `ctx`, `kind`, `type_comment` and `type_params`. Step 23c's
--test pins the digest of a fixed snippet, so the laptop proves that its Python
agrees with Modal's.
"""

from __future__ import annotations

import ast
import copy
import csv
import hashlib
import json
import os
import platform
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src import config

# ---------------------------------------------------------------------------
#  Names and places
# ---------------------------------------------------------------------------
FREEZE_STEP = "23c"
SCHEMA_VERSION = 1
MANIFEST_NAME = "frozen_phaseF_manifest.json"
TRAJ_LIST_NAME = "frozen_phaseF_trajectories.jsonl"
MANIFEST_PATH = config.TAB_DIR / MANIFEST_NAME
TRAJ_LIST_PATH = config.TAB_DIR / TRAJ_LIST_NAME
SRC_DIR = config.REPO_ROOT / "src"
SCRIPTS_DIR = config.REPO_ROOT / "scripts"

# Plan steps whose outputs are certified: 9 to 23. Step 23 itself was 23a (a
# document) and 23b (the table, `step23_per_mode.*`); 23c onward are Phase F2.
LAST_CERTIFIED_STEP = 23
CERTIFIED_23_SUFFIXES = ("", "a", "b")

# Top-level trajectory folders that are NOT Phase C-F data. techqa/ is Phase
# T's root (T6, T8); it is created after the freeze and must stay out of it.
EXCLUDED_TRAJECTORY_TOPS = ("techqa",)

HASH_WORKERS = 32                 # parallel readers; the Volume rewards many
CHUNK = 1 << 20                   # 1 MiB read blocks

# "step18f_final_modes.csv" -> ("18", "f"); "stepT3b_build.txt" does not match.
_STEP_NAME = re.compile(r"^step(\d{1,2})([a-z]?)(?=[_.]|$)")

csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))


# ---------------------------------------------------------------------------
#  The regression map: module -> the certified outputs it feeds
# ---------------------------------------------------------------------------
# `check` names the evidence a step must produce when it CHANGES (not merely
# extends) the module. "this step" means 23c, which re-runs those checks at
# every verify. PINNED modules feed trained models whose re-fit is a full
# step-22c re-run: an edit to them is a plan decision, not a regression test.
DEPENDS: Dict[str, Dict[str, object]] = {
    "src/config.py": dict(
        feeds=["every output"],
        check="23c compares SEED, RUN_TAG and the decoder constants at every run; "
              "any other change needs a review"),
    "src/logging_patch.py": dict(
        feeds=["data/trajectories/**", "outputs/tables/step14*", "outputs/tables/step18f_*",
               "outputs/tables/step19*", "outputs/tables/step20_*", "outputs/tables/step21*"],
        check="step 14's reconstruction LOCK and 19c's exact recompute, on a seeded sample"),
    "src/model_utils.py": dict(
        feeds=["data/trajectories/** (generation)"],
        check="none short of regenerating; Phase C generation is finished"),
    "src/data.py": dict(
        feeds=["data/raw/*", "the Phase C question selection (steps 11-13)"],
        check="stepT1_style_pilot.py --test: fingerprints the fact-QA code path and "
              "reloads the caches record for record"),
    "src/data_quality.py": dict(
        feeds=["data/raw/*", "the Phase C question selection (steps 11-13)"],
        check="clean_records on the Phase C caches keeps the same records (as T3a's L5)"),
    "src/gold_match.py": dict(
        feeds=["outputs/tables/step18f_*"],
        check="step 18f's LOCK 2 and its M3 table, recomputed on the trajectories "
              "(arrives with 23f, the first step that edits this module)"),
    "src/label_failure_mode.py": dict(
        feeds=["outputs/tables/step19a_final_modes.csv", "outputs/tables/step18f_final_modes.csv"],
        check="this step: classify() on every stored wrong answer, M3 and M0 labels"),
    "src/features.py": dict(
        feeds=["outputs/tables/step19c_*", "and everything downstream (steps 20-23)"],
        check="19c's exact recompute on a seeded sample of trajectories "
              "(arrives with 23f, the first step that edits this module)"),
    "src/baselines.py": dict(
        feeds=["outputs/tables/step20_*", "outputs/tables/step21a_*"],
        check="TRE and Ave Entropy recomputed exactly on a seeded sample"),
    "src/tracedet.py": dict(
        feeds=["outputs/tables/step21b_*", "outputs/tables/step22c_*"],
        check="PINNED: an edit needs a full step-22c re-run - a plan decision"),
    "src/dynhd.py": dict(
        feeds=["outputs/tables/step21c_*", "outputs/tables/step21d_*", "outputs/tables/step22c_*"],
        check="PINNED: an edit needs a full step-22c re-run - a plan decision"),
    "src/dynhd_model.py": dict(
        feeds=["outputs/tables/step21d_*", "outputs/tables/step22c_*"],
        check="PINNED: an edit needs a full step-22c re-run - a plan decision"),
    "src/evaluate.py": dict(
        feeds=["outputs/tables/step22_*", "outputs/tables/step23_*"],
        check="this step: step 23's 60 primary AUROCs recomputed from the frozen tables"),
    "src/freeze.py": dict(
        feeds=[],
        check="this module; step 23c --test"),
}
_TECHQA_PREFIX = "src/techqa"


def depends_on(module: str) -> Dict[str, object]:
    """The regression entry for one module path (posix, repo-relative)."""
    if module in DEPENDS:
        return DEPENDS[module]
    if module.startswith(_TECHQA_PREFIX):
        return dict(feeds=[], check="Phase T (dataset chat); not a Phase C-F input")
    return dict(feeds=["unknown"], check="UNMAPPED: decide what it feeds before editing it")


# ---------------------------------------------------------------------------
#  Which files are certified
# ---------------------------------------------------------------------------
def is_certified_name(name: str) -> bool:
    """True for an output written by plan steps 9-23 (23c onward excluded).

    The step number is read from the file name, the project's convention since
    the 2026-09-24 audit ("script names carry the plan step number"; outputs
    are named after their script). Renamed scripts kept their output names
    (`step12c_final_modes.csv` is step 17's), which are still steps <= 23.
    """
    if name.startswith(".") or name.startswith("frozen_phaseF"):
        return False
    if name.startswith("analysis_"):
        return True
    match = _STEP_NAME.match(name)
    if not match:
        return False
    step, suffix = int(match.group(1)), match.group(2)
    if step < LAST_CERTIFIED_STEP:
        return True
    return step == LAST_CERTIFIED_STEP and suffix in CERTIFIED_23_SUFFIXES


def rel(path: Path, root: Path) -> str:
    """Repo-relative posix path, so one manifest serves Modal and Windows.

    Lexical (os.path.abspath), never Path.resolve(): resolving would follow a
    symlink or a Volume mount out of the repo and break the relative path.
    """
    out = os.path.relpath(os.path.abspath(str(path)), os.path.abspath(str(root)))
    if out == os.pardir or out.startswith(os.pardir + os.sep):
        raise ValueError(f"{path} is not under {root}")
    return Path(out).as_posix()


def _files_under(top: Path) -> List[Path]:
    return [p for p in top.rglob("*") if p.is_file() and not p.name.startswith(".")]


def discover_trajectories(traj_dir: Path) -> List[Path]:
    """Every trajectory file outside the excluded top-level folders, sorted."""
    traj: List[Path] = []
    if traj_dir.exists():
        for top in sorted(traj_dir.iterdir()):
            if top.name.startswith("."):
                continue
            if top.is_dir():
                if top.name not in EXCLUDED_TRAJECTORY_TOPS:
                    traj.extend(_files_under(top))
            elif top.is_file():
                traj.append(top)
    return sorted(traj)


def discover_outputs(out_dir: Path) -> List[Path]:
    """Every file under outputs/ that carries a certified step name, sorted."""
    if not out_dir.exists():
        return []
    return sorted(p for p in _files_under(out_dir) if is_certified_name(p.name))


def discover(out_dir: Path, raw_dir: Path, traj_dir: Path) -> Dict[str, List[Path]]:
    """Every file the freeze covers, sorted, in three groups."""
    raw = sorted(_files_under(raw_dir)) if raw_dir.exists() else []
    return {"outputs": discover_outputs(out_dir), "raw": raw,
            "trajectories": discover_trajectories(traj_dir)}


# ---------------------------------------------------------------------------
#  Hashing and counting
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> Tuple[str, int]:
    """(hex digest, size in bytes) of one file, read in 1 MiB blocks."""
    digest, size = hashlib.sha256(), 0
    with open(path, "rb") as fh:
        while True:
            block = fh.read(CHUNK)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def hash_files(paths: Sequence[Path], workers: int = HASH_WORKERS,
               progress: Optional[Callable[[int, int], None]] = None,
               every: int = 4000) -> Dict[Path, Tuple[str, int]]:
    """Hash many files with a thread pool. `pool.map` keeps the input order."""
    out: Dict[Path, Tuple[str, int]] = {}
    if not paths:
        return out
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, (path, result) in enumerate(zip(paths, pool.map(sha256_file, paths)), 1):
            out[path] = result
            if progress is not None and (i % every == 0 or i == len(paths)):
                progress(i, len(paths))
    return out


def count_rows(path: Path) -> Optional[int]:
    """Data rows of a table (CSV without its header; JSONL lines; arrays in an
    NPZ; lines of a report). None for anything else, or if unreadable.

    CSV rows are counted by the csv module, so a quoted field that contains a
    newline counts once, as it does for every reader of the file.
    """
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            with open(path, newline="", encoding="utf-8") as fh:
                return max(sum(1 for _ in csv.reader(fh)) - 1, 0)
        if suffix == ".jsonl":
            with open(path, encoding="utf-8") as fh:
                return sum(1 for line in fh if line.strip())
        if suffix == ".txt":
            with open(path, encoding="utf-8", errors="replace") as fh:
                return sum(1 for _ in fh)
        if suffix == ".npz":
            import numpy as np
            with np.load(path, allow_pickle=False) as z:
                return len(z.files)
    except (OSError, UnicodeDecodeError, ValueError, csv.Error):
        return None
    return None


def file_records(paths: Sequence[Path], root: Path, workers: int = HASH_WORKERS,
                 with_rows: bool = True) -> Dict[str, Dict[str, object]]:
    """{relpath: {sha256, bytes[, rows]}} for a list of files."""
    hashed = hash_files(list(paths), workers)
    out: Dict[str, Dict[str, object]] = {}
    for path in paths:
        sha, size = hashed[path]
        entry: Dict[str, object] = {"sha256": sha, "bytes": size}
        if with_rows:
            rows = count_rows(path)
            if rows is not None:
                entry["rows"] = rows
        out[rel(path, root)] = entry
    return out


def tree_digest(entries: Iterable[Tuple[str, str]]) -> str:
    """One digest over (relpath, sha256) pairs, independent of their order."""
    digest = hashlib.sha256()
    for name, sha in sorted(entries):
        digest.update(f"{name} {sha}\n".encode("utf-8"))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
#  Code fingerprints
# ---------------------------------------------------------------------------
_SKIP_FIELDS = frozenset({"ctx", "kind", "type_comment", "type_params"})
_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _serialise(node) -> str:
    """A version-independent text form of a syntax tree (see module docstring)."""
    if isinstance(node, ast.AST):
        parts = [type(node).__name__]
        for field in node._fields:
            if field in _SKIP_FIELDS:
                continue
            value = getattr(node, field, None)
            if value is None or (isinstance(value, list) and not value):
                continue
            parts.append(f"{field}={_serialise(value)}")
        return "(" + " ".join(parts) + ")"
    if isinstance(node, list):
        return "[" + ", ".join(_serialise(v) for v in node) + "]"
    return repr(node)


def _strip_docstring(body: list) -> list:
    """A body without its leading string literal, if it has one."""
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        return body[1:]
    return body


def _without_docstrings(node: ast.AST) -> ast.AST:
    """A deep copy of `node` with the docstring of every def and class removed."""
    node = copy.deepcopy(node)
    for sub in ast.walk(node):
        if isinstance(sub, (*_DEFS, ast.ClassDef, ast.Module)):
            sub.body = _strip_docstring(sub.body)
    return node


def fingerprint_node(node: ast.AST) -> str:
    """sha256 of one statement's code, docstrings and formatting excluded."""
    text = _serialise(_without_docstrings(node))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint_source(source: str) -> Dict[str, object]:
    """Object-level fingerprints of one module's source text.

    Keys: "def f", "class C" (the class body without its methods),
    "def C.m" (a method), "= NAME" (a top-level assignment). A name bound twice
    at top level gets "#2", "#3" in order. Everything else at top level
    (imports, loops, if-blocks) goes into "other", a sorted list of hashes:
    a multiset, so adding a statement there is an addition, not a change.
    """
    tree = ast.parse(source)
    objects: Dict[str, str] = {}
    seen: Counter = Counter()
    other: List[str] = []

    def put(key: str, node: ast.AST) -> None:
        seen[key] += 1
        objects[key if seen[key] == 1 else f"{key}#{seen[key]}"] = fingerprint_node(node)

    for node in _strip_docstring(tree.body):
        if isinstance(node, _DEFS):
            put(f"def {node.name}", node)
        elif isinstance(node, ast.ClassDef):
            body_rest = copy.deepcopy(node)
            body_rest.body = [n for n in _strip_docstring(body_rest.body)
                              if not isinstance(n, _DEFS)]
            put(f"class {node.name}", body_rest)
            for member in node.body:
                if isinstance(member, _DEFS):
                    put(f"def {node.name}.{member.name}", member)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            put("= " + ", ".join(ast.unparse(t) for t in targets), node)
        else:
            other.append(fingerprint_node(node))
    return {"objects": objects, "other": sorted(other)}


def fingerprint_module(path: Path) -> Dict[str, object]:
    """File hash plus object fingerprints of one .py file."""
    sha, _ = sha256_file(path)
    try:
        record = fingerprint_source(Path(path).read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, ValueError) as exc:
        record = {"objects": {}, "other": [], "error": f"{type(exc).__name__}: {exc}"}
    record["file_sha256"] = sha
    return record


def code_record(src_dir: Path, scripts_dir: Path, root: Path) -> Dict[str, object]:
    """Fingerprints of every src/ module and file hashes of the certified scripts."""
    src = {rel(p, root): fingerprint_module(p) for p in sorted(src_dir.glob("*.py"))}
    scripts = {}
    if scripts_dir.exists():
        for p in sorted(scripts_dir.glob("*.py")):
            if is_certified_name(p.name):
                scripts[rel(p, root)] = sha256_file(p)[0]
    return {"python": platform.python_version(), "src": src, "scripts": scripts}


def diff_code(manifest: Mapping, src_dir: Path = SRC_DIR, scripts_dir: Path = SCRIPTS_DIR,
              root: Path = config.REPO_ROOT,
              modules: Optional[Iterable[str]] = None) -> Dict[str, object]:
    """Compare today's src/ with the code recorded at the freeze.

    Module status:
      unchanged     same file
      text only     file differs, every fingerprint equal (docstrings, comments,
                    blank lines, order of definitions)
      extended      additions only
      changed       an object that existed at the freeze changed or was removed
      added module  not in the record (fine; not a Phase C-F input)
      removed module
    Only "changed" and "removed module" need regression evidence.
    """
    base = manifest["code"]["src"]
    now = {rel(p, root): p for p in sorted(Path(src_dir).glob("*.py"))}
    names = sorted(set(base) | set(now))
    if modules is not None:
        wanted = {m.replace("\\", "/") for m in modules}
        names = [n for n in names if n in wanted]
    report: Dict[str, object] = {"python_base": manifest["code"].get("python", "?"),
                                 "python_now": platform.python_version(),
                                 "modules": {}, "scripts": {}}
    for name in names:
        if name not in now:
            entry: Dict[str, object] = {"status": "removed module"}
        elif name not in base:
            entry = {"status": "added module"}
        else:
            old, cur = base[name], fingerprint_module(now[name])
            if cur["file_sha256"] == old["file_sha256"]:
                entry = {"status": "unchanged"}
            else:
                o_obj, c_obj = old["objects"], cur["objects"]
                changed = sorted(k for k in o_obj if k in c_obj and c_obj[k] != o_obj[k])
                removed = sorted(k for k in o_obj if k not in c_obj)
                added = sorted(k for k in c_obj if k not in o_obj)
                other_removed = sum((Counter(old["other"]) - Counter(cur["other"])).values())
                other_added = sum((Counter(cur["other"]) - Counter(old["other"])).values())
                if changed or removed or other_removed:
                    status = "changed"
                elif added or other_added:
                    status = "extended"
                else:
                    status = "text only"
                entry = dict(status=status, changed=changed, removed=removed, added=added,
                             other_removed=other_removed, other_added=other_added)
                if "error" in cur:
                    entry.update(status="changed", error=cur["error"])
        report["modules"][name] = entry
    for name, sha in manifest["code"].get("scripts", {}).items():
        path = Path(root) / name
        if not path.is_file():
            report["scripts"][name] = "missing"
        else:
            report["scripts"][name] = "unchanged" if sha256_file(path)[0] == sha else "edited"
    return report


def needs_evidence(report: Mapping) -> List[str]:
    """Modules whose pre-existing code changed or that were removed."""
    return [name for name, e in report["modules"].items()
            if e["status"] in ("changed", "removed module")]


def format_code_diff(report: Mapping, indent: str = "    ") -> List[str]:
    """Human-readable lines for a `diff_code` report."""
    lines = []
    if report["python_base"].rsplit(".", 1)[0] != report["python_now"].rsplit(".", 1)[0]:
        lines.append(f"{indent}(fingerprints made on Python {report['python_base']}, "
                     f"compared on {report['python_now']}: --test pins their agreement)")
    counts = Counter(e["status"] for e in report["modules"].values())
    lines.append(indent + "modules: " + ", ".join(f"{counts[s]} {s}" for s in
                 ("unchanged", "text only", "extended", "changed", "added module",
                  "removed module") if counts[s]))
    for name, e in report["modules"].items():
        if e["status"] in ("unchanged",):
            continue
        lines.append(f"{indent}  {name:<34} {e['status']}")
        for label in ("changed", "removed", "added"):
            items = e.get(label) or []
            if items:
                shown = ", ".join(items[:8]) + (f", ... (+{len(items) - 8})" if len(items) > 8 else "")
                lines.append(f"{indent}      {label}: {shown}")
        for label in ("other_removed", "other_added"):
            if e.get(label):
                lines.append(f"{indent}      {label.replace('_', ' ')} top-level statements: {e[label]}")
        if e["status"] in ("changed", "removed module"):
            dep = depends_on(name)
            lines.append(f"{indent}      feeds:  {', '.join(dep['feeds'])}")
            lines.append(f"{indent}      needs:  {dep['check']}")
    edited = [n for n, s in report["scripts"].items() if s != "unchanged"]
    lines.append(f"{indent}certified step scripts: {len(report['scripts']) - len(edited)} unchanged"
                 + (f", {len(edited)} edited or missing: {', '.join(edited)}" if edited else ""))
    return lines


# ---------------------------------------------------------------------------
#  The manifest
# ---------------------------------------------------------------------------
def write_json_atomic(path: Path, obj: object, overwrite: bool = False) -> None:
    """Write JSON through a temporary file and an atomic rename.

    Refuses to replace an existing file unless told to: the manifest is
    written once, and a second build must not quietly re-freeze changed files.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; the freeze is written once")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def write_lines_atomic(path: Path, lines: Iterable[str], overwrite: bool = False) -> None:
    """Text lines through a temporary file and an atomic rename."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; the freeze is written once")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for line in lines:
            fh.write(line + "\n")
    os.replace(tmp, path)


def load_manifest(path: Optional[Path] = None) -> Dict[str, object]:
    """Read the manifest; a clear stop if it does not exist yet."""
    path = Path(path) if path is not None else MANIFEST_PATH
    if not path.is_file():
        raise SystemExit(
            f"\nSTOPPED - no freeze manifest at {path}.\n"
            f"  Run step 23c on Modal first:\n"
            f"    modal run modal_app.py::run_cpu --script step23c_freeze.py\n"
            f"  On the laptop, fetch it with:\n"
            f"    modal volume get triage-outputs tables/{MANIFEST_NAME} outputs\\tables\\\n")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA_VERSION or manifest.get("frozen_by") != FREEZE_STEP:
        raise SystemExit(f"\nSTOPPED - {path} is not a step-{FREEZE_STEP} manifest "
                         f"(schema {manifest.get('schema')!r}).\n")
    return manifest


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
#  Verification
# ---------------------------------------------------------------------------
def verify_files(records: Mapping[str, Mapping], root: Path,
                 names: Optional[Iterable[str]] = None,
                 workers: int = HASH_WORKERS) -> List[Tuple[str, str]]:
    """[(relpath, problem)] for frozen files that are missing or changed.

    With `names`, only those files are checked, and a name that is not in the
    record is itself a problem (a typo must not pass as "unchanged").
    """
    wanted = list(records) if names is None else list(names)
    problems: List[Tuple[str, str]] = []
    todo: List[Tuple[str, Path]] = []
    for name in wanted:
        if name not in records:
            problems.append((name, "not a frozen file"))
            continue
        path = Path(root) / name
        if not path.is_file():
            problems.append((name, "missing"))
            continue
        todo.append((name, path))
    hashed = hash_files([p for _, p in todo], workers)
    for name, path in todo:
        sha, size = hashed[path]
        want = records[name]["sha256"]
        if sha != want:
            problems.append((name, f"changed: sha256 {sha[:12]}... was {want[:12]}..., "
                                   f"{size:,} bytes was {records[name]['bytes']:,}"))
    return problems


def read_trajectory_list(path: Path) -> List[Dict[str, object]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def verify_trajectories(manifest: Mapping, root: Path, traj_dir: Path,
                        list_path: Optional[Path] = None, workers: int = HASH_WORKERS,
                        progress: Optional[Callable[[int, int], None]] = None
                        ) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
    """(problems, new_folders) for the frozen trajectories.

    A changed or missing frozen file is a problem, and so is a NEW file inside
    a folder that holds frozen files: that is exactly what a run writing into a
    Phase C root would leave behind. New files in new folders (techqa/, a 31b
    root) are reported as information.
    """
    info = manifest["trajectories"]
    list_path = Path(list_path) if list_path is not None else Path(root) / info["list"]
    problems: List[Tuple[str, str]] = []
    if not list_path.is_file():
        return [(info["list"], "the trajectory list is missing")], {}
    if sha256_file(list_path)[0] != info["list_sha256"]:
        return [(info["list"], "the trajectory list itself changed")], {}
    frozen = {e["path"]: e for e in read_trajectory_list(list_path)}
    frozen_dirs = {p.rsplit("/", 1)[0] for p in frozen}
    present = [p for p in frozen if (Path(root) / p).is_file()]
    present_set = set(present)
    problems += [(p, "missing") for p in frozen if p not in present_set]
    hashed = hash_files([Path(root) / p for p in present], workers, progress)
    for p in present:
        sha, _ = hashed[Path(root) / p]
        if sha != frozen[p]["sha256"]:
            problems.append((p, "changed"))
    new_folders: Counter = Counter()
    for path in discover_trajectories(traj_dir):
        name = rel(path, root)
        if name in frozen:
            continue
        folder = name.rsplit("/", 1)[0]
        if folder in frozen_dirs:
            problems.append((name, "new file inside a frozen trajectory folder"))
        else:
            new_folders[folder] += 1
    return problems, dict(new_folders)


def assert_frozen(paths: Iterable, manifest_path: Optional[Path] = None,
                  root: Optional[Path] = None) -> None:
    """Stop unless every listed certified file matches the freeze.

    The call every Phase F2 / T step makes before it reads a certified table:

        freeze.assert_frozen([TABLE_CSV, FEATURES_CSV, TRE_CSV, OOF_CSV])
    """
    root = Path(root) if root is not None else config.REPO_ROOT
    manifest = load_manifest(manifest_path)
    records = {**manifest["outputs"], **manifest["raw_caches"]}
    names = [rel(Path(p), root) if Path(p).is_absolute() else str(p).replace("\\", "/")
             for p in paths]
    problems = verify_files(records, root, names)
    if problems:
        lines = "\n".join(f"    {name}: {why}" for name, why in problems)
        raise SystemExit(f"\nSTOPPED - certified inputs differ from the step-23c freeze:\n"
                         f"{lines}\n  Nothing was computed. A certified file is never "
                         f"rewritten; find what wrote it.\n")


def assert_code_unchanged(modules: Iterable[str], manifest_path: Optional[Path] = None) -> None:
    """Stop if code that existed at the freeze changed in these modules.

    Additions pass. For a step whose correctness rests on, say, classify()
    being the certified rule:

        freeze.assert_code_unchanged(["src/label_failure_mode.py"])
    """
    report = diff_code(load_manifest(manifest_path), modules=list(modules))
    bad = needs_evidence(report)
    if bad:
        raise SystemExit("\nSTOPPED - pre-existing code changed since the freeze:\n"
                         + "\n".join(format_code_diff(report)) + "\n")
