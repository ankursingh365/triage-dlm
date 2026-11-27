"""External evidence stage - the CRADLE contribution (steps 25-27).

    BM25 retrieval over Wikipedia (step 24's index)  ->  DeBERTa NLI entailment

Fixed in claude/step24a-preregistration.md (approved 2026-11-26, D1-D4 = (A)) and
claude/step25-design.md (approved 2026-11-26):

    query       = question + " " + the model's answer        (24a section 4.1; rule 3)
    k           = 5 passages after de-duplication; 30 retrieved once, for every variant
    de-dup      = a passage is skipped when a higher-ranked passage of the same page id
                  contains at least 90% of its word 5-grams (L16)
    premise     = title + "\\n" + passage text, as indexed
    hypothesis  = "<question> Answer: <answer>", whitespace collapsed
    E           = 1 - max over the passages of P(entailment)     (24a D1 (A))
    E_contra    = max P(contradiction) - max P(entailment)        (S-score)
    num_found   = every number of the answer occurs in one of the passages (24a 4.2)

Step 26 runs the same NLI on the withheld gold passages (the upper bound).
Nothing here reads a correctness or mode label.
"""

from __future__ import annotations

import hashlib
import re
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src import retrieval as ret
from src import techqa_match as tm

K_RETRIEVE = 30
K_PRIMARY = 5
K_SENSITIVITY = (1, 10)
DEDUP_N = 5                 # word n-grams
DEDUP_MIN = 0.90            # containment at or above this: a duplicate
LABELS = ("entailment", "neutral", "contradiction")
MAX_LENGTH = 512
_WS = re.compile(r"\s+")
_WORD = re.compile(r"\w+")


# ------------------------------------------------------------------------------------
# Texts
# ------------------------------------------------------------------------------------
def collapse(text: str) -> str:
    return _WS.sub(" ", str(text or "")).strip()


def query_text(question: str, answer: str) -> str:
    """Binding rule 3: the question and the model's answer, never the gold."""
    return f"{collapse(question)} {collapse(answer)}".strip()


def hypothesis(question: str, answer: str) -> str:
    """24a section 4.1; an empty answer stays empty after "Answer:" (24a D4)."""
    return f"{collapse(question)} Answer: {collapse(answer)}".rstrip()


def premise(title: str, text: str) -> str:
    return ret.index_text(title, text)


# ------------------------------------------------------------------------------------
# Retrieval
# ------------------------------------------------------------------------------------
def top_k(scores: np.ndarray, k: int = K_RETRIEVE) -> Tuple[np.ndarray, np.ndarray]:
    """The k best passages with a positive score: score descending, then pid ascending
    (a fixed order for ties)."""
    scores = np.asarray(scores)
    pos = np.flatnonzero(scores > 0)
    if pos.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    if pos.size > k:
        cut = np.partition(scores[pos], pos.size - k)[pos.size - k]
        pos = pos[scores[pos] >= cut]            # every tie at the cut stays a candidate
    order = np.lexsort((pos, -scores[pos].astype(np.float64)))
    pos = pos[order][:k]
    return pos.astype(np.int64), scores[pos].astype(np.float32)


def retrieve(retriever, tokenizer: "ret.Tokenizer", query: str,
             k: int = K_RETRIEVE) -> Tuple[np.ndarray, np.ndarray, int]:
    """(pids, scores, tokens used) for one query. Tokens outside the index's vocabulary
    are dropped, as bm25s drops them; a query left with none gets no passage (step 24's
    note: bm25s would stop on it)."""
    ids = retriever.get_tokens_ids(tokenizer.tokens(query))
    ids = [i for i in ids if i != retriever.vocab_dict.get("", -1)]
    if not ids:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), 0
    pids, scores = top_k(retriever.get_scores_from_ids(ids), k)
    return pids, scores, len(ids)


# ------------------------------------------------------------------------------------
# De-duplication (24a section 4.1, L16)
# ------------------------------------------------------------------------------------
def grams(text: str, n: int = DEDUP_N) -> frozenset:
    words = _WORD.findall(str(text).lower())
    return frozenset(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def is_duplicate(cand: str, kept: str, n: int = DEDUP_N, cut: float = DEDUP_MIN) -> bool:
    g = grams(cand, n)
    if not g:                                     # fewer than n words: equal text only
        return collapse(cand).lower() == collapse(kept).lower()
    return len(g & grams(kept, n)) / len(g) >= cut


def select(candidates: Sequence[Tuple[int, int, str]], k: int, dedup: bool = True) -> List[int]:
    """Positions (into `candidates`, rank order) of the first k passages kept.
    candidates: (pid, page_id, text) in rank order."""
    out: List[int] = []
    for i, (_pid, page, text) in enumerate(candidates):
        if len(out) >= k:
            break
        if dedup and any(candidates[j][1] == page and is_duplicate(text, candidates[j][2])
                         for j in out):
            continue
        out.append(i)
    return out


# ------------------------------------------------------------------------------------
# Numbers (binding rule 5)
# ------------------------------------------------------------------------------------
def numbers(text: str) -> List[Decimal]:
    return [n.value for n in tm.numbers_in(tm.number_fold(str(text or "")))]


def numbers_found(answer: str, passages: Sequence[str]) -> Tuple[bool, bool]:
    """(has_num, num_found): does the answer hold a number, and does every one of its
    numbers occur in one of the passages."""
    want = numbers(answer)
    if not want:
        return False, False
    have = set()
    for p in passages:
        have.update(numbers(p))
    return True, all(v in have for v in want)


# ------------------------------------------------------------------------------------
# The evidence score (24a D1)
# ------------------------------------------------------------------------------------
def scores_of(probs: np.ndarray) -> Tuple[float, float]:
    """(E, E_contra) from the passages' (entail, neutral, contra) rows; no passage gives
    E = 1 and E_contra = 0 (nothing supports the answer, nothing contradicts it)."""
    probs = np.asarray(probs, dtype=np.float64).reshape(-1, 3)
    if probs.shape[0] == 0:
        return 1.0, 0.0
    ent, con = float(probs[:, 0].max()), float(probs[:, 2].max())
    return 1.0 - ent, con - ent


# ------------------------------------------------------------------------------------
# NLI
# ------------------------------------------------------------------------------------
def label_columns(id2label: Dict[int, str]) -> List[int]:
    """The model's output columns for (entailment, neutral, contradiction), by name: the
    two pinned models order their labels differently."""
    names = {int(i): str(n).strip().lower() for i, n in id2label.items()}
    out = []
    for want in LABELS:
        hits = [i for i, n in names.items() if n == want]
        if len(hits) != 1:
            raise ValueError(f"the model has no single '{want}' label: {sorted(names.values())}")
        out.append(hits[0])
    if len(names) != 3:
        raise ValueError(f"the model has {len(names)} labels, not 3")
    return out


class NLIModel:
    """A sequence-pair classifier from transformers, fp32, labels mapped by name."""

    def __init__(self, path_or_repo: str, revision: Optional[str] = None,
                 device: Optional[str] = None, max_length: int = MAX_LENGTH):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kw = {"revision": revision} if revision else {}
        self.tokenizer = AutoTokenizer.from_pretrained(path_or_repo, **kw)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path_or_repo, torch_dtype=torch.float32, **kw).to(self.device).eval()
        self.columns = label_columns(self.model.config.id2label)
        self.max_length = max_length

    def probs(self, premises: Sequence[str], hypotheses: Sequence[str],
              batch_size: int = 64) -> np.ndarray:
        """(n, 3) probabilities in LABELS order. Pairs are batched by length (padding
        changes nothing: LOCK 4 checks it) and returned in input order."""
        torch = self.torch
        n = len(premises)
        out = np.zeros((n, 3), dtype=np.float64)
        if n == 0:
            return out
        lengths = [len(p) + len(h) for p, h in zip(premises, hypotheses)]
        order = np.argsort(lengths, kind="stable")
        with torch.no_grad():
            for a in range(0, n, batch_size):
                idx = order[a:a + batch_size]
                enc = self.tokenizer([premises[i] for i in idx], [hypotheses[i] for i in idx],
                                     truncation="only_first", max_length=self.max_length,
                                     padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.float()
                p = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
                out[idx] = p[:, self.columns]
        return out


def file_digest(paths: Sequence) -> Dict[str, str]:
    """sha256 of each file, by its path as given."""
    out = {}
    for p in sorted(paths, key=str):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 << 20), b""):
                h.update(chunk)
        out[str(p)] = h.hexdigest()
    return out
