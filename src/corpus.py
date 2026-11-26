"""Passages of CRADLE's retrieval corpus (step 24): FineWiki article text -> passages.

Rules fixed in claude/step24-design.md, section 4 (written 2026-10-29, before any
corpus file existed). FineWiki's `text` is markdown: line 1 is "# <title>", sections
start with "## " / "### ", paragraphs are single lines, lists use "- ", tables use "|"
rows.

    passages, counts = make_passages(text, title)

`passages` is a list of dicts (section, seq, n_words, text); `counts` is a Counter of
what was seen, dropped or removed, which step 24 sums over the corpus and reports.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Tuple

TARGET_WORDS = 100        # a passage closes as soon as it reaches this many words
SOFT_MAX_WORDS = 130      # ... or before a sentence would take it past this
SOFT_MIN_WORDS = 50       #     (only if it already has at least this many)
TAIL_MIN_WORDS = 30       # a section's remainder below this joins the previous passage
MIN_PASSAGE_WORDS = 5     # shorter passages are dropped
LONG_SENTENCE_WORDS = 150 # a longer sentence is cut into pieces of...
PIECE_WORDS = 100         # ... this many words

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t#]*$")
TABLE_RE = re.compile(r"^\s*\|")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
LIST_RE = re.compile(r"^\s*(?:[-*+\u2022]|\d{1,3}[.)])\s+")
CITATION_RE = re.compile(
    r"\[(?:\d{1,4}|[a-z]|(?:note|nb|n) ?\d{1,3}"
    r"|citation needed|clarification needed|better source needed"
    r"|verification needed|failed verification|dubious(?: [\u2013-] discuss)?"
    r"|according to whom\?|by whom\?|when\?|who\?|which\?|where\?|why\?"
    r"|year needed|page needed|vague|original research\?|unreliable source\?)\]",
    re.IGNORECASE,
)
SPACE_RE = re.compile(r"\s+")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?)\]])")

# A full stop does not end a sentence after these (compared in lower case, without
# the final dot), after a single letter (an initial) or after a dotted acronym.
ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "ft", "fr", "rev", "hon",
    "gen", "col", "lt", "maj", "capt", "cpt", "sgt", "cmdr", "adm", "gov", "sen", "rep",
    "pres", "supt", "no", "nos", "vol", "vols", "pp", "p", "ed", "eds", "vs", "etc",
    "cf", "al", "inc", "ltd", "co", "corp", "bros", "dept", "univ", "assn", "jan", "feb",
    "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "approx",
    "ca", "fl", "op", "ch", "fig", "figs", "eq", "est", "ave", "blvd", "rd", "mts",
})
DOTTED_ACRONYM_RE = re.compile(r"^(?:[a-z]\.)+[a-z]$")
BOUNDARY_RE = re.compile(
    r"([.!?])([\"'\u201D\u2019)\]]*)(\s+)"
    r"(?=[\"'\u201C\u2018(\[]?[A-Z0-9\u00C0-\u00D6\u00D8-\u00DE])"
)
LEADING_PUNCT = "([\"'\u201C\u2018"
ITEM_END = ".!?;:\u2026"


def clean_inline(line: str) -> Tuple[str, int]:
    """Remove inline citation markers and collapse whitespace."""
    cleaned, n = CITATION_RE.subn("", line)
    cleaned = SPACE_RE.sub(" ", cleaned).strip()
    if n:
        cleaned = SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned, n


def _protected(text: str, start: int, dot_at: int) -> bool:
    """True if the full stop at `dot_at` follows an abbreviation, an initial or a
    dotted acronym, so it does not end the sentence."""
    k = dot_at
    while k > start and not text[k - 1].isspace():
        k -= 1
    word = text[k:dot_at].lstrip(LEADING_PUNCT).lower()
    if not word:
        return False
    if word in ABBREVIATIONS:
        return True
    if len(word) == 1 and word.isalpha():
        return True
    return bool(DOTTED_ACRONYM_RE.match(word))


def split_sentences(text: str) -> List[str]:
    """Split one cleaned paragraph into sentences (the fixed regex rule)."""
    out: List[str] = []
    start = 0
    for m in BOUNDARY_RE.finditer(text):
        if m.group(1) == "." and _protected(text, start, m.start(1)):
            continue
        piece = text[start:m.end(2)].strip()
        if piece:
            out.append(piece)
        start = m.end(3)
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def _pieces(sentence: str) -> List[Tuple[str, int]]:
    """A sentence as (text, words); one longer than LONG_SENTENCE_WORDS is cut."""
    words = sentence.split()
    if len(words) <= LONG_SENTENCE_WORDS:
        return [(sentence, len(words))]
    return [(" ".join(words[i:i + PIECE_WORDS]), len(words[i:i + PIECE_WORDS]))
            for i in range(0, len(words), PIECE_WORDS)]


def pack(units: List[Tuple[str, int]]) -> List[List[Tuple[str, int]]]:
    """Group one section's sentences into passages (section 4, rule 3)."""
    passages: List[List[Tuple[str, int]]] = []
    cur: List[Tuple[str, int]] = []
    cur_words = 0
    for unit in units:
        words = unit[1]
        if cur and cur_words + words > SOFT_MAX_WORDS and cur_words >= SOFT_MIN_WORDS:
            passages.append(cur)
            cur, cur_words = [], 0
        cur.append(unit)
        cur_words += words
        if cur_words >= TARGET_WORDS:
            passages.append(cur)
            cur, cur_words = [], 0
    if cur:
        if cur_words < TAIL_MIN_WORDS and passages:
            passages[-1] = passages[-1] + cur
        else:
            passages.append(cur)
    return passages


def make_passages(text: str, title: str) -> Tuple[List[Dict], Counter]:
    """All passages of one FineWiki article, and counts of what was seen."""
    counts: Counter = Counter()
    counts["articles"] += 1
    out: List[Dict] = []
    lines = (text or "").split("\n")

    # line 1: "# <title>"
    first = 0
    while first < len(lines) and not lines[first].strip():
        first += 1
    title_norm = SPACE_RE.sub(" ", (title or "").strip())
    if first < len(lines):
        m = HEADING_RE.match(lines[first].strip())
        if m and len(m.group(1)) == 1:
            counts["title_line"] += 1
            if SPACE_RE.sub(" ", m.group(2).strip()) != title_norm:
                counts["title_line_differs"] += 1
            first += 1
        else:
            counts["title_line_missing"] += 1
    else:
        counts["empty_text"] += 1

    stack: List[Tuple[int, str]] = []
    units: List[Tuple[str, int]] = []
    in_code = False
    in_table = False

    def flush() -> None:
        if not units:
            return
        section = " > ".join(h for _, h in stack)
        for group in pack(units):
            n_words = sum(w for _, w in group)
            if n_words < MIN_PASSAGE_WORDS:
                counts["passages_dropped_short"] += 1
                continue
            out.append({
                "section": section,
                "seq": len(out),
                "n_words": n_words,
                "text": " ".join(s for s, _ in group),
            })
        units.clear()

    for raw in lines[first:]:
        line = raw.rstrip()
        if in_code:
            counts["code_lines_dropped"] += 1
            if FENCE_RE.match(line):
                in_code = False
            continue
        if FENCE_RE.match(line):
            in_code = True
            counts["code_blocks_dropped"] += 1
            counts["code_lines_dropped"] += 1
            in_table = False
            continue
        if TABLE_RE.match(line):
            counts["table_lines_dropped"] += 1
            if not in_table:
                counts["tables_dropped"] += 1
                in_table = True
            continue
        in_table = False
        stripped = line.strip()
        if not stripped:
            continue
        m = HEADING_RE.match(stripped)
        if m:
            flush()
            level = len(m.group(1))
            heading = SPACE_RE.sub(" ", m.group(2).strip())
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            counts["headings"] += 1
            continue
        lm = LIST_RE.match(line)
        is_item = lm is not None
        if is_item:
            stripped = line[lm.end():].strip()
            counts["list_items"] += 1
        else:
            counts["paragraphs"] += 1
        cleaned, n_cites = clean_inline(stripped)
        counts["citations_removed"] += n_cites
        if not cleaned:
            continue
        if is_item and cleaned[-1] not in ITEM_END:
            cleaned += "."          # a list item ends like a sentence
        for sentence in split_sentences(cleaned):
            pieces = _pieces(sentence)
            if len(pieces) > 1:
                counts["long_sentences_cut"] += 1
            units.extend(pieces)
            counts["sentences"] += 1
    flush()

    if in_code:
        counts["code_block_unclosed"] += 1
    counts["passages"] += len(out)
    counts["passage_words"] += sum(p["n_words"] for p in out)
    if out:
        counts["articles_with_passages"] += 1
    return out, counts
