"""
TechQA - our own technical question-answering dataset (Phase T).
================================================================

This module is the single place that knows what a TechQA item is: its schema,
its splits on disk, and every rule an item must pass before it can be used.
`src/data.py` reads TechQA through `read_split` and turns each row into the
project's normal `QARecord`, so everything downstream treats TechQA exactly
like TriviaQA.

    from src import techqa
    items = techqa.read_split("t1_pilot")
    problems = techqa.check_item(items[0])          # [] means it passes

    from src import data
    recs = data.load_records("techqa_physics", split="t1_pilot")

Seven datasets, one file per split (D1)
---------------------------------------
Each domain is its own dataset name - `techqa_physics`, `techqa_chemistry`,
`techqa_biology`, `techqa_engineering`, `techqa_cs`, `techqa_programming`,
`techqa_maths` - because Phase F forms detector pairs within dataset x fold,
so pairs then stay inside a domain automatically. On disk a split is one
JSONL file holding all seven domains; the loader filters by domain.

A split names a frozen file, never "the latest"
-----------------------------------------------
`SPLITS` maps a split name to one file. There is deliberately no default: the
project's `data/raw` cache key carries no version, and a moving default would
silently mix the pilot with the release. A new file means a new split name.

    t1_pilot    pilot/t1_style_pilot.jsonl   T1's 70-item style pilot; the record
                                             of the pilot, not part of v1.0 (D12)
    t3_batch1   drafts/t3_batch1.jsonl       T3's first batch, 490 items (added at
                                             T3d, 2026-10-05); drafts until T4 and
                                             T5 have checked them
    t4_batch1   drafts/t4_batch1.jsonl       the first batch after T4, 489 items
                                             (added at T4d, 2026-10-10): T4c's five
                                             fixes under new qids, its one drop gone

The item (JSONL, one per line; key order as below)
---------------------------------------------------
    qid            "phy_00001" - domain prefix + 5 digits; IMMUTABLE (D5):
                   a changed item gets a new qid, never an old one
    domain         one of DOMAINS
    subdomain      free text ("electromagnetism")
    question       closed-book; for executed items the code is in the question
    gold_answers   every accepted surface form, canonical first
    answer_type    "term" | "number" | "code_output"
    numeric_value  number items only: the rounded gold value
    unit           number items only ("" when dimensionless)
    tolerance      number items only: half a unit in the last stated place
    source         {kind, title, url, license, passage, revision, accessed}
    generator      {method, template_id, seed, params}
    checks         filled by the build: every check that ran, and its result
    verified_by_human   null until T5

Item kinds
----------
    grounded   written from an open-licensed passage (Wikipedia, CC BY-SA 4.0;
               D8). The answer appears in the stored passage, which doubles as
               gold evidence for CRADLE's step 26.
    computed   a template filled with random parameters and solved by code
               (`src/techqa_templates.py`); template id and seed are stored.
    executed   a short Python snippet whose output is obtained by running it
               (`src/techqa_sandbox.py`).

The rules (brief, "Hard requirements")
--------------------------------------
Every rule below is checked by `check_item`, mechanically:

  answer   non-empty; canonical form at most five words; never a yes/no or
           true/false answer (gold_match.STOP_GOLDS); no duplicate aliases
  question non-empty; contains a "?"; not a yes/no question;
           no reference to a passage or text ("according to", "the passage",
           ...; the code of an executed item may be introduced with "this")
  leakage  no testable form of the answer occurs in the question: neither as
           a phrase nor, for multi-word answers, as all its content words
  distinct the answer is testable by `gold_match.targets(golds, "M3")`, so the
           interleaving test can run on it
  grounded passage present, license on the allow-list, answer found in the
           passage
  computed regenerating from (template_id, seed) reproduces the item exactly
  executed running the snippet under two hash seeds prints the gold, and the
           output is a single line

Question-evidence overlap (D11; added at step T3a, 2026-10-01)
--------------------------------------------------------------
`evidence_overlap` is the one definition of "the share of a question's
content words found in its gold evidence" (statistic "overlap-1"). T3a
measures it on TriviaQA and HotpotQA; T3 and T4 apply it to grounded items.
It is T1's review-sheet statistic, applied to the evidence as step 26 sees it
("Title: text"). It is a measurement, not one of the item rules above.

Nothing in this module reads a model output, a detector score or a label.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import config
from . import gold_match as gm

# ===========================================================================
# Constants
# ===========================================================================

DOMAINS = ("physics", "chemistry", "biology", "engineering", "cs",
           "programming", "maths")
PREFIX = {"physics": "phy", "chemistry": "chem", "biology": "bio",
          "engineering": "eng", "cs": "cs", "programming": "prog",
          "maths": "math"}
DATASET_PREFIX = "techqa_"
DATASETS = {DATASET_PREFIX + d: d for d in DOMAINS}

KINDS = ("grounded", "computed", "executed")
ANSWER_TYPES = ("term", "number", "code_output")
KIND_ANSWER_TYPES = {"grounded": ("term", "number"),
                     "computed": ("number",),
                     "executed": ("code_output",)}

# D8: only licenses compatible with a CC BY-SA 4.0 release. NC and ND never.
ALLOWED_LICENSES = ("CC BY-SA 4.0", "CC BY 4.0", "CC0 1.0")

TECHQA_DIR = config.DATA_DIR / "techqa"
SPLITS: Dict[str, str] = {
    "t1_pilot": "pilot/t1_style_pilot.jsonl",
    "t3_batch1": "drafts/t3_batch1.jsonl",          # [T3d] added 2026-10-05
    "t4_batch1": "drafts/t4_batch1.jsonl",          # [T4d] added 2026-10-10
    "t7_batch1": "drafts/t7_batch1.jsonl",          # [T7e] added 2026-11-15
    "t4_batch2": "drafts/t4_batch2.jsonl",          # [T4d2] added 2026-11-15
    "t4_batch3": "drafts/t4_batch3.jsonl",          # [T4d3] added 2026-11-17
    "v1.0": "v1.0/techqa_v1.0.jsonl",          # [T7f] techqa v1.0, frozen 2026-11-18
}
# The script that writes each split, for the error message of `read_split`.
SPLIT_BUILDERS: Dict[str, str] = {
    "t1_pilot": "scripts/stepT1_style_pilot.py",
    "t3_batch1": "scripts/stepT3d_assemble_batch.py --build",
    "t4_batch1": "scripts/stepT4d_assemble_batch.py --build",
    "t7_batch1": "scripts/stepT7e_assemble_batch.py --build",
    "t4_batch2": "scripts/stepT4d2_assemble_batch.py --build",
    "t4_batch3": "scripts/stepT4d3_assemble_batch.py --build",
    "v1.0": "scripts/stepT7f_freeze.py --freeze",
}

ITEM_KEYS = ("qid", "domain", "subdomain", "question", "gold_answers",
             "answer_type", "numeric_value", "unit", "tolerance", "source",
             "generator", "checks", "verified_by_human")
SOURCE_KEYS = ("kind", "title", "url", "license", "passage", "revision", "accessed")
GENERATOR_KEYS = ("method", "template_id", "seed", "params")

MAX_ANSWER_WORDS = 5
MAX_QUESTION_WORDS = 60            # prose only; the code of executed items is extra
MIN_PASSAGE_CHARS = 40
EXCERPT_SEP = " [...] "            # joins non-adjacent excerpts of one article

QID_RE = re.compile(r"^(phy|chem|bio|eng|cs|prog|math)_(\d{5})$")
CODE_BLOCK_RE = re.compile(r"```python\n(.*?)\n```", re.S)

YES_NO_OPENERS = frozenset({
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "will",
    "would", "should", "has", "have", "had", "must", "may", "might", "shall"})

# Phrases that tie a question to a text the model never sees (rule 4).
DEIXIS_RE = re.compile(
    r"\b(according to|passage|excerpt|paragraph|the text|this text|the article|"
    r"this article|the author|the above|mentioned above|shown above|given above|"
    r"listed above|below|the following)\b", re.I)
# The same list minus the words an executed item needs to point at its code.
DEIXIS_CODE_RE = re.compile(
    r"\b(according to|passage|excerpt|paragraph|the text|this text|the article|"
    r"this article|the author)\b", re.I)

Problem = Tuple[str, str]           # (code, message); codes "warn.*" are warnings


# ===========================================================================
# Files
# ===========================================================================

def domain_of_dataset(name: str) -> str:
    """'techqa_physics' -> 'physics'. Raises for an unknown name."""
    if name not in DATASETS:
        raise ValueError(f"unknown TechQA dataset {name!r}; expected one of "
                         f"{sorted(DATASETS)}")
    return DATASETS[name]


def split_path(split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(
            f"unknown TechQA split {split!r}; known splits: {sorted(SPLITS)}. "
            f"TechQA has no default split on purpose - pass one explicitly "
            f"(see src/techqa.py, 'A split names a frozen file').")
    return TECHQA_DIR / SPLITS[split]


def canonical_item(item: dict) -> dict:
    """The item with its keys in the documented order (and nested ones too)."""
    out = {k: item.get(k) for k in ITEM_KEYS}
    src = item.get("source") or {}
    out["source"] = {k: src.get(k) for k in SOURCE_KEYS}
    gen = item.get("generator") or {}
    out["generator"] = {k: gen.get(k) for k in GENERATOR_KEYS}
    extra = set(item) - set(ITEM_KEYS)
    if extra:
        raise ValueError(f"{item.get('qid')}: unknown keys {sorted(extra)}")
    return out


def dumps(item: dict) -> str:
    return json.dumps(canonical_item(item), ensure_ascii=False)


def write_jsonl(path: Path, items: Iterable[dict]) -> str:
    """Write items as JSONL with LF line endings; return the file's sha256.

    LF on every platform, so the hash of a build is the same on Windows and
    Linux.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(dumps(it) + "\n" for it in items)
    data = text.encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: Path) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{n}: not valid JSON ({exc})") from exc
    return rows


def read_split(split: str) -> List[dict]:
    path = split_path(split)
    if not path.exists():
        raise FileNotFoundError(
            f"TechQA split {split!r} expects {path}, which does not exist. "
            f"Build it first ({SPLIT_BUILDERS.get(split, 'its step script')}).")
    return read_jsonl(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ===========================================================================
# Text helpers
# ===========================================================================

def typographic_fold(text: str) -> str:
    """NFKC, straight quotes, ASCII hyphens, collapsed whitespace.

    Used only to compare a stored passage with a freshly fetched one; never
    applied to what is stored.
    """
    text = unicodedata.normalize("NFKC", str(text))
    for a, b in (("‘", "'"), ("’", "'"), ("“", '"'), ("”", '"'),
                 ("–", "-"), ("—", "-"), ("−", "-"), (" ", " ")):
        text = text.replace(a, b)
    return " ".join(text.split())


def question_prose(item: dict) -> str:
    """The question without its code block (executed items)."""
    return CODE_BLOCK_RE.sub(" ", item.get("question") or "")


def code_of(item: dict) -> Optional[str]:
    m = CODE_BLOCK_RE.search(item.get("question") or "")
    return m.group(1) if m else None


def word_count(text: str) -> int:
    return len(str(text).split())


def _phrase_in(phrase: str, normalised_text: str) -> bool:
    return bool(phrase) and re.search(r"\b" + re.escape(phrase) + r"\b",
                                      normalised_text) is not None


def matches_text(golds: Sequence[str], text: str) -> bool:
    """Does any M3 target of `golds` occur in `text`? (phrase or all words)"""
    tgts = gm.targets(golds, "M3")
    return gm.first_round([text], tgts) >= 0


# ===========================================================================
# Checks
# ===========================================================================

def _check_schema(item: dict) -> List[Problem]:
    p: List[Problem] = []
    missing = [k for k in ITEM_KEYS if k not in item]
    if missing:
        p.append(("schema.missing", f"missing keys {missing}"))
        return p
    extra = sorted(set(item) - set(ITEM_KEYS))
    if extra:
        p.append(("schema.extra", f"unknown keys {extra}"))
    qid, domain = item["qid"], item["domain"]
    m = QID_RE.match(str(qid))
    if not m:
        p.append(("schema.qid", f"qid {qid!r} does not match {QID_RE.pattern}"))
    if domain not in DOMAINS:
        p.append(("schema.domain", f"domain {domain!r} not in {DOMAINS}"))
    elif m and PREFIX[domain] != m.group(1):
        p.append(("schema.prefix", f"qid prefix {m.group(1)!r} does not match "
                                   f"domain {domain!r}"))
    if not isinstance(item["question"], str) or not item["question"].strip():
        p.append(("schema.question", "question must be a non-empty string"))
    golds = item["gold_answers"]
    if (not isinstance(golds, list) or not golds
            or not all(isinstance(g, str) and g.strip() for g in golds)):
        p.append(("schema.gold", "gold_answers must be a non-empty list of strings"))
    if item["answer_type"] not in ANSWER_TYPES:
        p.append(("schema.answer_type", f"answer_type {item['answer_type']!r}"))
    src, gen = item["source"], item["generator"]
    if not isinstance(src, dict) or src.get("kind") not in KINDS:
        p.append(("schema.kind", f"source.kind must be one of {KINDS}"))
    elif item["answer_type"] not in KIND_ANSWER_TYPES[src["kind"]]:
        p.append(("schema.kind_type", f"answer_type {item['answer_type']!r} is not "
                                      f"allowed for kind {src['kind']!r}"))
    if not isinstance(gen, dict):
        p.append(("schema.generator", "generator must be an object"))
    if not isinstance(item["checks"], dict):
        p.append(("schema.checks", "checks must be an object"))
    return p


def _check_answer(item: dict) -> List[Problem]:
    p: List[Problem] = []
    golds = item["gold_answers"]
    primary = golds[0]
    if word_count(primary) > MAX_ANSWER_WORDS:
        p.append(("answer.too_long", f"{primary!r} has {word_count(primary)} words "
                                     f"(max {MAX_ANSWER_WORDS})"))
    for g in golds:
        if gm.normalise(g) in gm.STOP_GOLDS:
            p.append(("answer.yes_no", f"alias {g!r} is a yes/no-type answer"))
    lowered = [g.strip().lower() for g in golds]
    if len(set(lowered)) != len(lowered):
        p.append(("answer.duplicate_alias", "gold_answers repeats an alias"))
    return p


def _check_question(item: dict) -> List[Problem]:
    p: List[Problem] = []
    kind = item["source"]["kind"]
    prose = question_prose(item)
    if "?" not in prose:
        p.append(("question.no_mark", "the question has no '?'"))
    words = prose.split()
    if words and words[0].lower().strip("\"'(") in YES_NO_OPENERS:
        p.append(("question.yes_no", f"starts with {words[0]!r}: a yes/no question"))
    if word_count(prose) > MAX_QUESTION_WORDS:
        p.append(("question.too_long", f"{word_count(prose)} words of prose "
                                       f"(max {MAX_QUESTION_WORDS})"))
    rx = DEIXIS_CODE_RE if kind == "executed" else DEIXIS_RE
    m = rx.search(prose)
    if m:
        p.append(("question.deixis", f"refers to an unseen text: {m.group(0)!r}"))
    if kind == "executed" and code_of(item) is None:
        p.append(("question.no_code", "executed item without a ```python block"))
    return p


def _check_leakage(item: dict) -> List[Problem]:
    """No testable form of the answer may occur in the question."""
    p: List[Problem] = []
    qnorm = gm.normalise(item["question"])
    qwords = set(qnorm.split())
    for kind, value in gm.targets(item["gold_answers"], "M3"):
        if kind == "phrase" and _phrase_in(value, qnorm):
            p.append(("leak.phrase", f"answer form {value!r} occurs in the question"))
        elif kind == "words" and set(value) <= qwords:
            p.append(("leak.words", f"every word of {' '.join(value)!r} occurs in "
                                    f"the question"))
    return p


def _check_distinctive(item: dict) -> List[Problem]:
    if not gm.targets(item["gold_answers"], "M3"):
        return [("distinct.untestable",
                 "no alias is testable under gold_match M3 (>= 4 characters, or a "
                 "number with >= 3 digits): the interleaving test cannot run")]
    return []


def _check_grounded(item: dict) -> List[Problem]:
    p: List[Problem] = []
    src = item["source"]
    for key in ("title", "url", "license", "passage", "accessed"):
        if not src.get(key):
            p.append(("grounded.missing", f"source.{key} is empty"))
    if src.get("url") and not str(src["url"]).startswith("https://"):
        p.append(("grounded.url", f"url must be https: {src['url']!r}"))
    if src.get("license") and src["license"] not in ALLOWED_LICENSES:
        p.append(("grounded.license", f"license {src['license']!r} is not on the "
                                      f"allow-list {ALLOWED_LICENSES}"))
    passage = src.get("passage") or ""
    if passage and len(passage) < MIN_PASSAGE_CHARS:
        p.append(("grounded.short", f"passage has {len(passage)} characters"))
    if passage and not matches_text(item["gold_answers"], passage):
        p.append(("grounded.not_in_passage", "no testable form of the answer occurs "
                                             "in the passage"))
    return p


def _check_computed(item: dict, run_code: bool) -> List[Problem]:
    from . import techqa_templates as tt
    p: List[Problem] = []
    gen = item["generator"]
    if gen.get("method") != "template":
        p.append(("computed.method", "generator.method must be 'template'"))
        return p
    tid, seed = gen.get("template_id"), gen.get("seed")
    if tid not in tt.REGISTRY:
        p.append(("computed.template", f"unknown template {tid!r}"))
        return p
    if not isinstance(seed, int):
        p.append(("computed.seed", "generator.seed must be an integer"))
        return p
    if run_code:
        fresh = tt.instantiate(tid, seed)
        for key in ("question", "gold_answers", "numeric_value", "unit", "tolerance"):
            if fresh[key] != item[key]:
                p.append(("computed.mismatch", f"{key} differs from a fresh "
                                               f"instantiate({tid}, {seed})"))
        if fresh["params"] != gen.get("params"):
            p.append(("computed.mismatch", "generator.params differ from a fresh draw"))
    return p


def _check_executed(item: dict, run_code: bool) -> List[Problem]:
    from . import techqa_sandbox as sb
    p: List[Problem] = []
    if item["generator"].get("method") != "python-exec":
        p.append(("executed.method", "generator.method must be 'python-exec'"))
    code = code_of(item)
    if code is None:
        return p
    for problem in sb.static_check(code):
        p.append(("executed.static", problem))
    if "\n" in item["gold_answers"][0]:
        p.append(("executed.multiline", "the output must be a single line"))
    if run_code and not p:
        result = sb.execute(code)
        if not result.ok:
            p.append(("executed.run", result.detail))
        elif result.output != item["gold_answers"][0]:
            p.append(("executed.output", f"prints {result.output!r}, gold is "
                                         f"{item['gold_answers'][0]!r}"))
    return p


def _check_number(item: dict) -> List[Problem]:
    from . import techqa_templates as tt
    p: List[Problem] = []
    value, tol, unit = item["numeric_value"], item["tolerance"], item["unit"]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        p.append(("number.value", "numeric_value must be a number"))
        return p
    if not (0 < value < 100000):
        p.append(("number.range", f"numeric_value {value} outside (0, 100000)"))
    if not isinstance(tol, (int, float)) or tol < 0:
        p.append(("number.tolerance", "tolerance must be a non-negative number"))
    if not isinstance(unit, str):
        p.append(("number.unit", "unit must be a string ('' if dimensionless)"))
    primary = item["gold_answers"][0]
    try:
        parsed = Decimal(primary.replace(",", ""))
    except InvalidOperation:
        p.append(("number.canonical", f"canonical answer {primary!r} is not a number"))
        return p
    if "e" in primary.lower():
        p.append(("number.exponent", f"{primary!r} uses an exponent"))
    if parsed != Decimal(repr(value)) and parsed != Decimal(str(value)):
        p.append(("number.mismatch", f"canonical {primary!r} != numeric_value {value}"))
    if tt.digit_count(tt.minimal(primary)) < tt.MIN_DIGITS:
        p.append(("number.digits", f"{primary!r} has fewer than {tt.MIN_DIGITS} "
                                   f"digits once trailing zeros are dropped"))
    return p


def check_item(item: dict, run_code: bool = True) -> List[Problem]:
    """Every rule for one item. Empty list = the item passes.

    `run_code=False` skips re-running templates and snippets (fast mode for
    repeated reports); the build always runs them.
    """
    problems = _check_schema(item)
    if problems:
        return problems
    problems += _check_answer(item)
    problems += _check_question(item)
    problems += _check_leakage(item)
    problems += _check_distinctive(item)
    kind = item["source"]["kind"]
    if kind == "grounded":
        problems += _check_grounded(item)
    elif kind == "computed":
        problems += _check_computed(item, run_code)
    else:
        problems += _check_executed(item, run_code)
    if item["answer_type"] == "number":
        problems += _check_number(item)
    return problems


def question_similarity(a: str, b: str) -> float:
    """Jaccard similarity of the normalised content-word sets."""
    wa = {w for w in gm.normalise(a).split() if w not in gm.STOP}
    wb = {w for w in gm.normalise(b).split() if w not in gm.STOP}
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _similarity_text(item: dict) -> str:
    """What near-duplicate detection compares: the prose of the question, or
    for executed items the whole question - their prose is one fixed line
    ("What does this Python code print?") and only the code differs."""
    if item["source"]["kind"] == "executed":
        return item["question"]
    return question_prose(item)


def check_split(items: Sequence[dict], per_domain: Optional[int] = None,
                near_dup: float = 0.7) -> List[Tuple[str, str, str]]:
    """Checks across items: (qid or '-', code, message)."""
    out: List[Tuple[str, str, str]] = []
    seen: Dict[str, int] = {}
    for it in items:
        seen[it["qid"]] = seen.get(it["qid"], 0) + 1
    for qid, n in seen.items():
        if n > 1:
            out.append((qid, "split.duplicate_qid", f"qid occurs {n} times"))
    if per_domain is not None:
        for d in DOMAINS:
            n = sum(1 for it in items if it["domain"] == d)
            if n != per_domain:
                out.append(("-", "split.balance", f"{d}: {n} items, expected {per_domain}"))
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if a["source"]["kind"] == "computed" and b["source"]["kind"] == "computed" \
                    and a["generator"]["template_id"] == b["generator"]["template_id"]:
                continue                     # same template: similar by design
            s = question_similarity(_similarity_text(a), _similarity_text(b))
            if s >= near_dup:
                out.append((f"{a['qid']}~{b['qid']}", "split.near_duplicate",
                            f"question similarity {s:.2f}"))
            if gm.normalise(a["gold_answers"][0]) == gm.normalise(b["gold_answers"][0]):
                out.append((f"{a['qid']}~{b['qid']}", "warn.same_answer",
                            f"both answer {a['gold_answers'][0]!r}"))
    return out


# ===========================================================================
# Question-evidence overlap (D11) - added at step T3a, 2026-10-01
# ===========================================================================
#
# D11 (Ankur, 2026-10-01): a grounded question is written as a paraphrase, so
# that the share of its content words found in its gold evidence falls in
# the range measured on TriviaQA and HotpotQA. Otherwise BM25 would find a
# TechQA passage more easily than a TriviaQA one, a confound for CRADLE's
# fact-vs-technical comparison. One definition serves T1's review sheet,
# step T3a's reference, T3's drafting checks and T4:
#
#     overlap-1(q, E) = |C(q) & W(E)| / |C(q)|
#
#     C(q)  the distinct words of gold_match.normalise(q) that are not in
#           gold_match.STOP (the function words of gold matching);
#     W(E)  the distinct words of gold_match.normalise(" ".join(E)).
#
# E is the gold evidence exactly as step 26 sees it: the record's
# `evidence_passages`, "Title: text" strings, so an article title counts as
# evidence (HotpotQA's supporting facts carry their titles the same way).
# With E = [passage] alone it is T1's statistic: stepT1_style_pilot.overlap.
# A question with no content word has no overlap: None, never 0.0, so that it
# is left out of a summary instead of pulling it down.

OVERLAP_STAT = "overlap-1"


def content_words(text: str) -> frozenset:
    """C(q): the distinct normalised words of `text` that are not in
    gold_match.STOP."""
    return frozenset(w for w in gm.normalise(text).split() if w not in gm.STOP)


def evidence_overlap(question: str, evidence) -> Optional[float]:
    """overlap-1 (D11): the share of the question's content words that occur
    in its gold evidence.

    `evidence` is one string or a list of strings (a QARecord's
    `evidence_passages`). Returns a float in [0, 1], or None when the question
    has no content word.

        >>> evidence_overlap("Which particle mediates the strong interaction?",
        ...                  ["Gluon: A gluon mediates the strong interaction."])
        0.75
    """
    if isinstance(evidence, str):
        evidence = [evidence]
    q = content_words(question)
    if not q:
        return None
    words = set(gm.normalise(" ".join(str(e) for e in evidence)).split())
    return len(q & words) / len(q)