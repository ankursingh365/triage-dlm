"""
DynHD, reimplemented from the paper - no code was released.
===========================================================

Qian, Tan, Liu, Wang Yu, Pan. "DynHD: Hallucination Detection for Diffusion
Large Language Models via Denoising Dynamics Deviation Learning."
arXiv 2603.16459. TRE's authors - the same group - state they could not
compare with it "due to the lack of open-source code".

Built in two parts, one plan step each:

    21c  semantic-aware EVIDENCE construction    (this part - no training)
    21d  reference generator + detector           (added at step 21d)

Part 1 - evidence construction
------------------------------
What the paper specifies:
  * per step t and position i, the token entropy s_{t,i} (the same quantity
    `logging_patch` recorded);
  * K_t = { i : x_i^(t) not in I_ignore } - the positions that survive a
    rule-based filter over five kinds of token: "Control & Boundary Markers
    (e.g., punctuation and whitespace)", "Task Boilerplate (e.g.,
    'Answer:')", "Stopwords", and "Subword Fragments constrained by
    prefixes";
  * a_t = [mu_avg, s_max, mu_top-k] over K_t: the mean, the maximum, and the
    mean of the k largest entropies ("or all, if |K_t| < k").

What it leaves open, fixed here BEFORE any result:
  token identity  x_i^(t) is the state's token. A revealed position holds its
                  committed token; a still-masked position holds only the
                  mask symbol, which carries no meaning to filter on - so it
                  takes the model's CURRENT argmax guess (`pred_ids`), the
                  only token identity the step has for it.
  special         the tokenizer's special tokens, the trajectory's own EOS
                  and mask ids, anything shaped like <|...|>, and ids the
                  tokenizer does not know
  blank           decodes to whitespace only
  punctuation     no letter or digit anywhere in the decoded text
  stopwords       scikit-learn's ENGLISH_STOP_WORDS (318 words, the Glasgow
                  IR list), matched on the stripped, lower-cased text
  boilerplate     {answer, question, option, choice}, trailing colon ignored
  option labels   a lone capital A-E is CONTENT - a CommonsenseQA option
                  label, not the article "a"
  fragments       a piece with no word-start marker (leading space, "G-dot"
                  or "lower-one-eighth-block" prefix) that begins with a
                  letter or digit and follows a piece ending in one: the
                  continuation of a word. Its word-initial piece is kept.
  k               3 - phrase scale for answers of 4-19 content tokens
  empty K_t       a_t = (0, 0, 0): no semantic token, no semantic
                  uncertainty. Counted and reported, never silent.

The unfiltered variant ("w/o Token Filtering", DynHD's own ablation) uses
every generated position.

Nothing here reads a label. The filter is fixed before any AUROC exists.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

K_TOP = 3
BOILERPLATE = frozenset({"answer", "question", "option", "choice"})
OPTION_LABELS = frozenset("ABCDE")
WORD_START_MARKERS = ("\u0120", "\u2581")          # byte-BPE "G-dot", SentencePiece
CATEGORIES = ("content", "special", "blank", "punctuation", "stopword",
              "boilerplate")
CONTENT, SPECIAL, BLANK, PUNCT, STOP, BOILER = range(len(CATEGORIES))


def classify_text(text: str, piece: str, special: bool) -> int:
    """Category of one vocabulary entry on its own - no context."""
    if special or (piece.startswith("<|") and piece.endswith("|>")):
        return SPECIAL
    stripped = text.strip()
    if not stripped:
        return BLANK
    if not any(ch.isalnum() for ch in stripped):
        return PUNCT
    if stripped in OPTION_LABELS:
        return CONTENT
    low = stripped.lower()
    if low in ENGLISH_STOP_WORDS:
        return STOP
    if low.rstrip(":") in BOILERPLATE:
        return BOILER
    return CONTENT


@dataclass(frozen=True)
class TokenTable:
    """Per-vocabulary-id attributes, computed once per tokenizer."""
    category: np.ndarray        # int8, one of CATEGORIES
    word_start: np.ndarray      # bool, piece opens a new word
    alnum_start: np.ndarray     # bool, first visible character is alphanumeric
    alnum_end: np.ndarray       # bool, last visible character is alphanumeric

    @property
    def size(self) -> int:
        return self.category.size


def build_token_table(tokenizer, extra_special=()) -> TokenTable:
    """Classify every id the tokenizer knows. `extra_special` adds ids the
    tokenizer does not declare (LLaDA's mask id 126336 is reserved, not
    declared)."""
    n = len(tokenizer)
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    special |= {int(i) for i in extra_special}
    pieces = tokenizer.convert_ids_to_tokens(list(range(n)))
    cat = np.empty(n, dtype=np.int8)
    ws = np.zeros(n, dtype=bool)
    a0 = np.zeros(n, dtype=bool)
    a1 = np.zeros(n, dtype=bool)
    for i in range(n):
        piece = pieces[i] if isinstance(pieces[i], str) else ""
        text = tokenizer.decode([i])
        cat[i] = classify_text(text, piece, i in special)
        ws[i] = text[:1].isspace() or piece.startswith(WORD_START_MARKERS)
        vis = text.strip()
        a0[i] = bool(vis) and vis[0].isalnum()
        a1[i] = bool(vis) and vis[-1].isalnum()
    return TokenTable(cat, ws, a0, a1)


def state_tokens(pred_ids, mask_state, committed) -> np.ndarray:
    """(steps, positions) token identity x_i^(t): the committed token where
    the position is revealed, the model's current argmax where it is not."""
    return np.where(np.asarray(mask_state) == 1, pred_ids, committed)


def keep_mask(tokens, table: TokenTable, eos_id: int, mask_id: int) -> np.ndarray:
    """(steps, positions) bool: True where position i belongs to K_t."""
    tok = np.asarray(tokens, dtype=np.int64)
    known = (tok >= 0) & (tok < table.size)
    safe = np.where(known, tok, 0)
    cat = np.where(known, table.category[safe], SPECIAL)
    cat = np.where((tok == eos_id) | (tok == mask_id), SPECIAL, cat)
    keep = cat == CONTENT
    # Fragments: continue the word the previous piece (same step) left open.
    prev_open = np.zeros_like(keep)
    prev_open[:, 1:] = (table.alnum_end[safe[:, :-1]] & known[:, :-1]
                        & (cat[:, :-1] != SPECIAL))
    fragment = (~table.word_start[safe]) & table.alnum_start[safe] & prev_open & known
    return keep & ~fragment


def evidence(entropy, keep, k: int = K_TOP):
    """a_t = [mean, max, mean of top-k] of the kept entropies at every step.

    Returns ((steps, 3) float64, (steps,) int kept-count). A step with no
    kept position gets (0, 0, 0) - see the module docstring.
    """
    ent = np.asarray(entropy, dtype=np.float64)
    keep = np.asarray(keep, dtype=bool)
    n = keep.sum(axis=1)
    has = n > 0
    total = np.where(keep, ent, 0.0).sum(axis=1)
    mean = np.divide(total, n, out=np.zeros_like(total), where=has)
    mx = np.where(has, np.where(keep, ent, -np.inf).max(axis=1), 0.0)
    ordered = -np.sort(-np.where(keep, ent, -np.inf), axis=1)   # descending
    kk = np.minimum(n, k)
    cols = np.arange(ent.shape[1])[None, :]
    top = np.where(cols < kk[:, None], ordered, 0.0).sum(axis=1)
    topk = np.divide(top, kk, out=np.zeros_like(top), where=has)
    return np.stack([mean, mx, topk], axis=1), n
