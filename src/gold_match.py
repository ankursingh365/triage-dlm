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

Step 23f (claude/step23e-preregistration.md) ADDED the strong form of Frozen at
the end of this module - `answer_span_end`, `span_shadow_texts`, `held_at_end`,
`gold_in_question` and `word_starts`. Nothing above that section changed.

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


# ===========================================================================
#  Step 23f additions - the strong form of Frozen
# ===========================================================================
# Everything below was ADDED in step 23f (claude/step23e-preregistration.md,
# sections 3 and 4.1). Nothing above changed: gate 2, its four matchers and
# `shadow_texts` are exactly as certified, and step 23f's LOCK checks that
# object by object against the step-23c freeze ("extended", never "changed").
#
# Gate 2 asks whether the gold appeared ANYWHERE in the canvas at SOME round.
# The strong form of Frozen asks a narrower question: does the model's own
# final prediction of the ANSWER still hold the gold, in each of the last
# rounds, while the committed answer does not? The additions restrict the same
# decoding and the same matchers to the answer span and to the last rounds.

# A whole added token shaped like <|...|> - the pieces `clean_answer` cuts at.
SPECIAL_PIECE_RE = re.compile(r"^<\|[^|]*\|>$")

# A token opens a new word when its decoded text starts with whitespace or its
# piece carries a word-start marker: byte-level BPE's "G-dot" (U+0120) or
# SentencePiece's lower one-eighth block (U+2581). This is the rule of
# `src/dynhd.py`'s token table, which step 21c probe-LOCKed on both real
# tokenizers; Chimera (23e section 4.3) uses it to find word boundaries.
WORD_START_MARKERS = ("\u0120", "\u2581")


def special_token_ids(tokenizer, extra: Iterable[int] = ()) -> frozenset:
    """The ids that end the answer as it was scored.

    The tokenizer's declared special tokens, every added token shaped like
    <|...|> (exactly what `clean_answer` cuts the decoded text at), and `extra`:
    the trajectory's own EOS and mask ids. LLaDA's mask id is reserved by the
    model but not declared by its tokenizer, so it must come in through `extra`.
    """
    ids = {int(i) for i in (getattr(tokenizer, "all_special_ids", None) or [])}
    try:
        added = tokenizer.get_added_vocab()
    except (AttributeError, NotImplementedError):     # no added-token support
        added = {}
    ids |= {int(i) for piece, i in added.items() if SPECIAL_PIECE_RE.match(str(piece))}
    ids |= {int(i) for i in extra}
    return frozenset(ids)


def answer_span_end(final_ids, special_ids) -> int:
    """The length of the answer span (23e section 3).

    The answer span is the positions of the final canvas BEFORE its first
    special token - the tokens that make up the committed answer as scored.
    Returns len(final_ids) when the canvas holds no special token at all.
    """
    for i, t in enumerate(final_ids):
        if int(t) in special_ids:
            return i
    return len(final_ids)


def span_shadow_texts(pred_ids, span_end: int, eos_id: int, mask_id: int,
                      tokenizer) -> List[str]:
    """Every round's shadow guess, decoded over the answer span only.

    The same decoding as `shadow_texts`, on the first `span_end` columns. What
    the model would write AFTER the answer (a second sentence, a repetition, a
    restated question) therefore cannot make the gold count as held.
    """
    return shadow_texts(pred_ids[:, :int(span_end)], eos_id, mask_id, tokenizer)


def round_matches(texts: Sequence[str], tgts: Sequence[Target]) -> List[bool]:
    """For each round's decoded text: does it match any target? (`first_round`,
    applied to one round at a time.)"""
    return [first_round([text], tgts) >= 0 for text in texts]


def held_at_end(texts: Sequence[str], tgts: Sequence[Target], k: int = 3) -> bool:
    """True when the gold is held in EACH of the last `k` rounds.

    The strong form of Frozen, condition 2 (23e section 4.1; k = 3 by decision
    E2, with k = 1 and k = 8 as sensitivity rows). `texts` are per-round shadow
    guesses, oldest first. False when the gold is not testable (no target) or
    fewer than k rounds exist.
    """
    if not tgts or k < 1 or len(texts) < k:
        return False
    return all(round_matches(list(texts)[-k:], tgts))


def gold_in_question(question: str, tgts: Sequence[Target]) -> bool:
    """The question guard (23e section 4.1, condition 3).

    True when a target occurs in the question itself. A shadow guess can then
    hold the gold merely by restating the question - as in "Who was born
    earlier, A or B?" - so Frozen is not testable on that answer.
    """
    return answer_matches(question, tgts)


def word_starts(ids, tokenizer) -> List[bool]:
    """For each token id: does it open a new word? See WORD_START_MARKERS.

    The first token of the sequence always opens one. Decoded one token at a
    time, so the answer is a property of the vocabulary entry, not of context.
    """
    ids = [int(t) for t in ids]
    pieces = tokenizer.convert_ids_to_tokens(ids) if ids else []
    out: List[bool] = []
    for n, (token_id, piece) in enumerate(zip(ids, pieces)):
        text = tokenizer.decode([token_id])
        piece = piece if isinstance(piece, str) else ""
        out.append(n == 0 or text[:1].isspace() or piece.startswith(WORD_START_MARKERS))
    return out


# ---------------------------------------------------------------------------
#  Amendment A1 (2026-10-16): the content guard
# ---------------------------------------------------------------------------
# Run 1 showed that comparing raw token ids makes "disagreements" of token
# artifacts: the same word with and without a leading space ('Kate' vs
# ' Kate'), an EOS or newline predicted at a committed position, a splice that
# rests on a full stop. Late regret and Chimera therefore compare tokens by
# their CONTENT KEY (claude/step23e-preregistration.md, amendment A1).

def content_key(token_id: int, tokenizer, special_ids) -> str:
    """The content of one token: decoded on its own, stripped of surrounding
    whitespace and case-folded. "" - no content - for a special token (EOS
    and mask included, via `special_ids`) and for text without a letter or a
    digit (whitespace, punctuation)."""
    token_id = int(token_id)
    if token_id in special_ids:
        return ""
    text = tokenizer.decode([token_id]).strip().casefold()
    return text if any(ch.isalnum() for ch in text) else ""


def content_keyer(tokenizer, special_ids):
    """`content_key` for one tokenizer and one set of special ids, as a cached
    function of the token id alone - what `features.late_regret(key=...)` and
    the Chimera states read."""
    special_ids = frozenset(int(i) for i in special_ids)
    cache = {}

    def key(token_id) -> str:
        token_id = int(token_id)
        if token_id not in cache:
            cache[token_id] = content_key(token_id, tokenizer, special_ids)
        return cache[token_id]
    return key