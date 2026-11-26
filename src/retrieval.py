"""BM25 settings and tokenizer for CRADLE's retrieval (step 24 builds, step 25 queries).

Fixed in claude/step24-design.md, decision C2 (Ankur, 2026-10-27): the DPR / Anserini
standard BM25 - k1 = 0.9, b = 0.4, Porter stemming, Lucene's 33 English stopwords, the
title indexed with each passage.

The index is built by scripts/step24_corpus_index.py in bm25s's file format. Step 25
must tokenize its queries (question + model answer) with `Tokenizer` below, so that
queries and passages pass through exactly the same code. `settings_digest()` is
recorded in the index (retrieval_settings.json); step 25 checks it before it retrieves.

`Tokenizer.tokens` reproduces bm25s.tokenize(..., return_ids=False, stemmer=stem_words)
exactly: lower-case, regex findall, stopwords removed (before stemming), then the
stemmer. step 24's LOCK 3 and its tests compare the two on real and synthetic text.

Stemming follows Porter's reference implementation and Lucene's PorterStemFilter in one
respect that PyStemmer's "porter" does not: words of one or two letters are not stemmed.
(PyStemmer would turn the possessive "s" into an empty token and "us" into "u".)
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, Iterable, List

# --- scoring (bm25s 0.3.15, method "lucene") --------------------------------------
METHOD = "lucene"
K1 = 0.9
B = 0.4
DELTA = 0.5            # bm25s's default; unused by "lucene", saved in params as bm25s does
DTYPE = "float32"
INT_DTYPE = "int32"

# --- tokenizer ---------------------------------------------------------------------
LOWER = True
TOKEN_PATTERN = r"(?u)\b\w+\b"      # keeps single letters and digits
STEMMER_ALGORITHM = "porter"        # PyStemmer; the original Porter stemmer, as Anserini
SHORT_WORD_MAX = 2                  # words this short are not stemmed (Porter's C code, Lucene)
# Lucene's EnglishAnalyzer stop set (33 words) = bm25s.stopwords.STOPWORDS_EN
STOPWORDS = (
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
    "into", "is", "it", "no", "not", "of", "on", "or", "such", "that", "the",
    "their", "then", "there", "these", "they", "this", "to", "was", "will", "with",
)

# --- what is indexed for each passage ------------------------------------------------
TITLE_JOIN = "\n"


def index_text(title: str, text: str) -> str:
    """The string BM25 sees for one passage: its article title, then its text."""
    return f"{title}{TITLE_JOIN}{text}"


_STEMMER = None


def _stemmer():
    global _STEMMER
    if _STEMMER is None:
        import Stemmer  # PyStemmer

        _STEMMER = Stemmer.Stemmer(STEMMER_ALGORITHM)
    return _STEMMER


def stem_word(word: str) -> str:
    """Porter stem of one lower-case word; words of 1-2 letters stay as they are, and
    a stem never comes out empty."""
    if len(word) <= SHORT_WORD_MAX:
        return word
    return _stemmer().stemWord(word) or word


def stem_words(words: List[str]) -> List[str]:
    """The stemmer as bm25s.tokenize calls it (a list in, a list out)."""
    return [stem_word(w) for w in words]


class Tokenizer:
    """Tokens for BM25, identical to bm25s.tokenize(..., return_ids=False).

    One instance keeps a cache of stems (surface word -> stem); the stemmer is
    deterministic, so the cache only saves time. `max_cache` bounds its memory.
    """

    def __init__(self, max_cache: int = 5_000_000):
        self._split = re.compile(TOKEN_PATTERN).findall
        self._stop = frozenset(STOPWORDS)
        self._cache: Dict[str, str] = {}
        self._max_cache = max_cache

    def tokens(self, text: str) -> List[str]:
        if LOWER:
            text = text.lower()
        stop = self._stop
        cache = self._cache
        out: List[str] = []
        for word in self._split(text):
            if word in stop:
                continue
            stem = cache.get(word)
            if stem is None:
                stem = stem_word(word)
                if len(cache) >= self._max_cache:
                    cache.clear()
                cache[word] = stem
            out.append(stem)
        return out

    def tokens_many(self, texts: Iterable[str]) -> List[List[str]]:
        return [self.tokens(t) for t in texts]


def settings() -> dict:
    """Everything that decides which tokens and which scores an index holds."""
    return {
        "method": METHOD,
        "k1": K1,
        "b": B,
        "delta": DELTA,
        "dtype": DTYPE,
        "int_dtype": INT_DTYPE,
        "lower": LOWER,
        "token_pattern": TOKEN_PATTERN,
        "stopwords": list(STOPWORDS),
        "stemmer": f"PyStemmer:{STEMMER_ALGORITHM}",
        "unstemmed_max_letters": SHORT_WORD_MAX,
        "empty_stem_keeps_word": True,
        "title_join": TITLE_JOIN,
        "stopwords_before_stemming": True,
    }


def settings_digest() -> str:
    blob = json.dumps(settings(), sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def bm25s_reference_tokenize(texts: List[str]) -> List[List[str]]:
    """bm25s's own tokenizer with the same settings (for LOCK 3 and the tests)."""
    import bm25s

    return bm25s.tokenize(
        list(texts),
        lower=LOWER,
        token_pattern=TOKEN_PATTERN,
        stopwords=list(STOPWORDS),
        stemmer=stem_words,
        return_ids=False,
        show_progress=False,
    )
