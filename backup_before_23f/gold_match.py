"""
Gold matching for the interleaving test (gate 2) - the single copy.
===================================================================

A wrong answer is labelled *interleaving* when the correct answer appeared in
the model's shadow guess at some denoising round and was later dropped
(`src/label_failure_mode.py`, step 3 of the rule). Whether the correct answer
"appeared" is decided here, and nowhere else.

    from src import gold_match as gm
    targets = gm.targets(record.gold_answers, rule="M2")
    gold_round = gm.first_round(shadow_texts, targets)      # -1: never seen

Why this module exists (step 18f)
---------------------------------
Until step 18f the test lived in steps 10, 12, 12b and 17d as a whole-string
match: every gold alias, normalised, had to appear as one contiguous,
word-bounded phrase in the round's decoded guess, and an alias shorter than
four characters was never testable. Step 18d measured what that costs. Against
the blind two-annotator hand labels its precision is high (Dream 11 of 12
fires are interleaving by hand) but its recall is not - about 40% on Dream once
the sheet is reweighted to the arm - and every miss it examined had a named
cause:

    Dream #33   gold "Makoto, born July 15, 1980"; the trace holds
                "Makoto Kinaka" - the alias carries a description, so the
                whole string can never appear
    Dream #48   gold "924" - three characters, below the floor, although a
                three-digit number is not a word that turns up by accident
    Dream #11   gold "Denise Levertov" - both words in the trace, never as one
                contiguous phrase

A matcher that misses interleaving does not lose those answers; it files them
under the next rule - mostly locked_in (67% of the missed Dream cases). The
locked_in versus interleaving contrast is the thesis's primary result, so
gate 2 is repaired before any per-mode number exists.

The rules - cumulative, each a superset of the one before
---------------------------------------------------------
Every target is matched against the NORMALISED text of one round's shadow
guess: lower case, punctuation to spaces, articles dropped, whitespace
collapsed (`normalise`, identical to steps 10-17d).

    M0  the rule as shipped. Phrase = normalise(alias); testable when it has
        >= 4 characters and is not a stop-answer (yes, no, true, ...).
        Matched as one contiguous, word-bounded phrase.
    M1  + CORE ALIAS. The part of an alias before its first comma, opening
        parenthesis or semicolon, as a phrase of its own under M0's floor:
        "Makoto, born July 15, 1980" -> "makoto"; "Paris (France)" -> "paris".
    M2  + NUMBERS. A phrase made only of digits (spaces allowed, from
        punctuation such as "1,000") with >= 3 digits in all is testable
        whatever its length: "924", "1 000".
    M3  + ALL WORDS, ANY ORDER. For a phrase of >= 2 content words (not in
        the stop list), the round also matches when every one of those words
        appears in it as a whole word, in any order and at any distance:
        "denise" ... "levertov".

Which rule is adopted is not decided here. Step 18f scores all four against
the hand labels under a criterion written in that script before it runs.
`first_round` returns the first round at which any target matches, so a
more permissive rule can only move a gold earlier or add one, never remove it.

"Appeared" is not enough: "then dropped" (step 18f, run 2)
---------------------------------------------------------
Interleaving means the correct answer was held and LOST. Under M0 the loss is
automatic: a wrong answer cannot contain its gold as a whole alias, because
the correctness scorer uses the same whole-word match. A looser rule breaks
that link - "leonberger giant dog breed" is in every round of the correct
answer "The Leonberger is considered a giant dog breed.", whose string match
failed. Step 18f's first run labelled exactly that answer interleaving (LLaDA
hand item #36, labelled X - actually correct). So a round match counts only
when the FINAL answer does not match under the same rule (`answer_matches`).
A wrong answer whose final text does match is reported as LENIENT-CORRECT - a
correctness question, not an interleaving one - and keeps its other labels.

Nothing here reads a detector score or a failure-mode label.
"""

import re
from typing import Iterable, List, Sequence, Tuple

# ---------------------------------------------------------------------------
#  Text normalisation - identical to steps 10, 12, 12b and 17d
# ---------------------------------------------------------------------------
SPECIAL_RE = re.compile(r"<\|[^|]*\|>")
PUNCT_RE = re.compile(r"[^\w\s]")
ARTICLE_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)

# Function words: never a content word of an alias (M3).
STOP = {"is", "was", "are", "were", "be", "been", "of", "in", "on", "at", "to",
        "for", "and", "or", "but", "by", "with", "from", "that", "which",
        "who", "what", "when", "where", "how", "it", "its", "this", "these",
        "as", "has", "have", "had", "do", "does", "did", "not", "no", "yes",
        "s", "t"}

MIN_GOLD_CHARS = 4
STOP_GOLDS = {"yes", "no", "true", "false", "none", "both", "all"}
MIN_NUMBER_DIGITS = 3
CORE_SPLIT_RE = re.compile(r"[,(;]")

RULES = ("M0", "M1", "M2", "M3")
RULE_TEXT = {
    "M0": "whole alias, contiguous, >= 4 characters (the rule as shipped)",
    "M1": "M0 + core alias (text before the first comma / parenthesis / semicolon)",
    "M2": "M1 + numbers of >= 3 digits",
    "M3": "M2 + all content words of a multi-word alias, any order",
}

# A target is ("phrase", "normalised phrase") or ("words", ("w1", "w2", ...)).
Target = Tuple[str, object]


def normalise(text: str) -> str:
    text = SPECIAL_RE.sub(" ", str(text)).lower()
    text = PUNCT_RE.sub(" ", text)
    text = ARTICLE_RE.sub(" ", text)
    return " ".join(text.split())


def _passes_m0_floor(phrase: str) -> bool:
    return len(phrase) >= MIN_GOLD_CHARS and phrase not in STOP_GOLDS


def _is_number(phrase: str) -> bool:
    parts = phrase.split()
    return bool(parts) and all(p.isdigit() for p in parts) \
        and sum(len(p) for p in parts) >= MIN_NUMBER_DIGITS


def _content_words(phrase: str) -> Tuple[str, ...]:
    return tuple(w for w in phrase.split() if w not in STOP)


def core_alias(alias: str) -> str:
    """The alias up to its first comma, opening parenthesis or semicolon."""
    return CORE_SPLIT_RE.split(str(alias), maxsplit=1)[0]


def targets(golds: Sequence[str], rule: str) -> List[Target]:
    """The testable targets of one question's gold aliases under `rule`.

    An empty list means interleaving is NOT TESTABLE on this question under
    this rule (gate 1 - the row continues to the cuts; see
    `label_failure_mode.int_untested`).
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    level = RULES.index(rule)
    phrases: List[str] = []

    def add(p: str) -> None:
        if p and p not in phrases:
            phrases.append(p)

    for g in golds:
        full = normalise(g)
        if _passes_m0_floor(full):
            add(full)
        if level >= 1:
            core = normalise(core_alias(g))
            if core != full and _passes_m0_floor(core):
                add(core)
        if level >= 2:
            for cand in (full, normalise(core_alias(g))):
                if _is_number(cand):
                    add(cand)
    out: List[Target] = [("phrase", p) for p in phrases]
    if level >= 3:
        seen = set()
        for p in phrases:
            words = _content_words(p)
            if len(words) >= 2 and words not in seen:
                seen.add(words)
                out.append(("words", words))
    return out


def _compile(tgts: Iterable[Target]):
    compiled = []
    for kind, value in tgts:
        if kind == "phrase":
            compiled.append((kind, re.compile(r"\b" + re.escape(value) + r"\b")))
        elif kind == "words":
            compiled.append((kind, frozenset(value)))
        else:
            raise ValueError(f"unknown target kind {kind!r}")
    return compiled


def first_round(texts: Sequence[str], tgts: Sequence[Target]) -> int:
    """First round whose shadow guess matches any target; -1 if none does.

    `texts[r]` is round r's decoded shadow guess (EOS and mask ids removed,
    special tokens skipped - see `shadow_texts`).
    """
    if not tgts:
        return -1
    compiled = _compile(tgts)
    for r, text in enumerate(texts):
        norm = normalise(text)
        if not norm:
            continue
        words = None
        for kind, pat in compiled:
            if kind == "phrase":
                if pat.search(norm):
                    return r
            else:
                if words is None:
                    words = set(norm.split())
                if pat <= words:
                    return r
    return -1


def clean_answer(text: str) -> str:
    """The answer as scored: cut at the first control token, stripped.
    Identical to steps 12, 12b and 17d."""
    first = SPECIAL_RE.search(str(text))
    return (str(text)[: first.start()] if first else str(text)).strip()


def final_answer(final_ids, tokenizer) -> str:
    """The committed output, decoded and cleaned exactly as it was scored."""
    return clean_answer(tokenizer.decode(list(map(int, final_ids))))


def answer_matches(answer: str, tgts: Sequence[Target]) -> bool:
    """Does the final answer itself match any target? Under M0 this is never
    true for a wrong answer; under a looser rule it marks an answer that may
    be correct after all (see the module docstring)."""
    return first_round([answer], tgts) >= 0


def shadow_texts(pred_ids, eos_id: int, mask_id: int, tokenizer) -> List[str]:
    """Every round's shadow guess, decoded - exactly as steps 12 and 17d did.

    `pred_ids[r]` is the raw argmax at EVERY position, recorded BEFORE the
    reveal overwrite: what the model would emit if it committed everything at
    round r. Interleaving is a question about this, not about committed
    tokens - a revealed position is frozen, so "had it and lost it" only
    exists at the shadow level.
    """
    rows = [[int(t) for t in pred_ids[r].tolist() if t not in (eos_id, mask_id)]
            for r in range(pred_ids.shape[0])]
    return tokenizer.batch_decode(rows, skip_special_tokens=True) if rows else []
