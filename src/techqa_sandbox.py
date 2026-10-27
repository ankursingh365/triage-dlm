"""
TechQA executed items: run a short Python snippet and record what it prints.
===========================================================================

Phase T, step T1 (first version; T3 reuses it for the full set).

An *executed* item asks "What does this Python code print?". Its gold answer
is never written by hand and never taken from a model: the snippet is run, and
the answer is whatever it printed.

    from src import techqa_sandbox as sb
    result = sb.execute('print(int("777", 8))')
    result.ok, result.output          # (True, '511')

What "sandbox" means here, honestly
-----------------------------------
The snippets are our own - a few lines of arithmetic and string handling - so
the threat is not malice but accident: a snippet that reads a file, depends on
the machine, or prints something that changes from run to run. The guards are
chosen for that threat, and they work on Windows as well as Linux:

  1. **A static check** (`static_check`) before anything runs: imports only
     from a short list of pure standard-library modules; no `open`, `eval`,
     `exec`, `__import__`, `input`; no dunder attribute access.
  2. **A separate interpreter process** (`sys.executable -S -B -`) with a
     timeout, run in a fresh empty temporary directory, with `site` disabled
     (no third-party packages) and the user's startup files ignored.
  3. **Determinism across hash seeds.** The iteration order of a `set` of
     strings depends on `PYTHONHASHSEED`. Every snippet runs under two
     different seeds, and the outputs must be identical, or the item is
     rejected. (`-I` is deliberately NOT used: it ignores every PYTHON*
     variable, including the hash seed this check needs.)

This is not an isolation boundary against hostile code - resource limits and
system-call filtering do not exist portably on Windows - and it does not need
to be one for code we write ourselves.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import List, Tuple

ALLOWED_IMPORTS = frozenset({
    "math", "collections", "itertools", "functools", "string", "re",
    "statistics", "fractions", "decimal", "heapq", "bisect", "operator",
})
FORBIDDEN_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "input", "globals",
    "locals", "vars", "breakpoint", "exit", "quit", "help", "memoryview",
})
HASH_SEEDS: Tuple[int, int] = (0, 20260909)
TIMEOUT_S = 10.0


@dataclass
class RunResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool
    hash_seed: int


@dataclass
class ExecResult:
    ok: bool
    output: str
    detail: str
    runs: List[RunResult] = field(default_factory=list)


def static_check(code: str) -> List[str]:
    """Problems that stop a snippet from being run at all. Empty = allowed."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    problems: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    problems.append(f"import of {root!r} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in ALLOWED_IMPORTS:
                problems.append(f"import from {root or '.'!r} is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"use of {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"dunder attribute {node.attr!r} is not allowed")
    return problems


def run_snippet(code: str, hash_seed: int, timeout: float = TIMEOUT_S) -> RunResult:
    """Run `code` once in a fresh interpreter, with PYTHONHASHSEED fixed."""
    env = dict(os.environ)
    for var in ("PYTHONSTARTUP", "PYTHONPATH", "PYTHONHOME", "PYTHONINSPECT"):
        env.pop(var, None)
    env["PYTHONHASHSEED"] = str(hash_seed)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONNOUSERSITE"] = "1"
    with tempfile.TemporaryDirectory(prefix="techqa_exec_") as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-S", "-B", "-"],
                input=code, capture_output=True, text=True, encoding="utf-8",
                timeout=timeout, cwd=tmp, env=env)
        except subprocess.TimeoutExpired as exc:
            return RunResult(stdout=exc.stdout or "", stderr=exc.stderr or "",
                             returncode=-1, timed_out=True, hash_seed=hash_seed)
    # Normalise Windows line endings so a snippet prints the same bytes on
    # every platform.
    return RunResult(stdout=proc.stdout.replace("\r\n", "\n"),
                     stderr=proc.stderr.replace("\r\n", "\n"),
                     returncode=proc.returncode, timed_out=False, hash_seed=hash_seed)


def execute(code: str, hash_seeds: Tuple[int, ...] = HASH_SEEDS) -> ExecResult:
    """Static check, then run under every hash seed; outputs must agree.

    `output` is the printed text with exactly one trailing newline removed -
    what a person would call "what it prints".
    """
    problems = static_check(code)
    if problems:
        return ExecResult(False, "", "; ".join(problems))
    runs = [run_snippet(code, s) for s in hash_seeds]
    for r in runs:
        if r.timed_out:
            return ExecResult(False, "", f"timed out (hash seed {r.hash_seed})", runs)
        if r.returncode != 0:
            tail = r.stderr.strip().splitlines()[-1:] or ["(no stderr)"]
            return ExecResult(False, "", f"exit code {r.returncode}: {tail[0]}", runs)
    outputs = {r.stdout for r in runs}
    if len(outputs) != 1:
        return ExecResult(False, "", "output differs between hash seeds", runs)
    out = runs[0].stdout
    if out.endswith("\n"):
        out = out[:-1]
    return ExecResult(True, out, "ok", runs)
