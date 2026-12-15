from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np


_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "can", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "as", "into", "about", "that", "this", "these", "those",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "it",
    "its", "they", "them", "their", "he", "she", "his", "her", "we", "you", "your",
    "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "same", "so", "than", "too", "very",
})

_ABBREV_RE = re.compile(r"\b(Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", re.IGNORECASE)
_ABBREV_PLACEHOLDER = "\u0000"
_PASSAGE_SENT_SPLIT_RE = re.compile(r"(?:\.(?!\d)|[!?]+)\s+")


def passage_text(passage: Dict[str, Any]) -> str:
    """Safely join title and text, guarding against None values."""
    title = str(passage.get("title") or "").strip()
    text = str(passage.get("text") or "").strip()
    return f"{title} {text}".strip()


def is_web_passage(passage: Dict[str, Any]) -> bool:
    """Return True if passage originated from web search or has a web domain."""
    src = str(passage.get("source") or "").lower()
    return src.startswith("web") or bool(passage.get("domain"))


def content_tokens(text: str, min_len: int = 3) -> set[str]:
    """Extract lowercase alphanumeric non-stopword content tokens."""
    if not text:
        return set()
    return {
        tok for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) >= min_len and tok not in _STOPWORDS
    }


def jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    """Compute token-set Jaccard similarity in [0, 1]."""
    if not tokens_a or not tokens_b:
        return 0.0
    return float(len(tokens_a & tokens_b) / len(tokens_a | tokens_b))


def split_passage_sentences(text: str, max_sentences: Optional[int] = 6) -> List[str]:
    """Split text into clean sentences while protecting common abbreviations and decimals."""
    if not text or not text.strip():
        return []
    protected = _ABBREV_RE.sub(lambda m: m.group(1) + _ABBREV_PLACEHOLDER, text.strip())
    parts = [
        p.replace(_ABBREV_PLACEHOLDER, ".").strip().rstrip(".!?").strip()
        for p in _PASSAGE_SENT_SPLIT_RE.split(protected)
        if p and p.strip()
    ]
    clean = [p for p in parts if p and re.search(r"[A-Za-z0-9]", p)]
    return clean[:max_sentences] if max_sentences is not None else clean


def collect_overlapping_sentence_pairs(
    text_a: str,
    text_b: str,
    query: str = "",
    max_sentences: int = 8,
) -> List[Tuple[str, str]]:
    """Return sentence pairs (sa, sb) sharing >= 1 content token (or both sharing with query)."""
    sents_a = split_passage_sentences(text_a, max_sentences=max_sentences)
    sents_b = split_passage_sentences(text_b, max_sentences=max_sentences)
    if not sents_a or not sents_b:
        return []

    q_toks = content_tokens(query) if query else set()
    toks_a = [content_tokens(s) for s in sents_a]
    toks_b = [content_tokens(s) for s in sents_b]

    pairs: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for sa, ta in zip(sents_a, toks_a):
        for sb, tb in zip(sents_b, toks_b):
            shared = bool(ta & tb)
            if not shared and q_toks:
                shared = bool(ta & q_toks) and bool(tb & q_toks)
            if shared and (sa, sb) not in seen:
                seen.add((sa, sb))
                pairs.append((sa, sb))

    if not pairs and len(sents_a) == 1 and len(sents_b) == 1:
        pairs.append((sents_a[0], sents_b[0]))
    return pairs


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class SharedNLIScorer:
    """Shared batch NLI scorer converting raw CrossEncoder logits to probabilities."""

    DEFAULT_LABELS = ("contradiction", "entailment", "neutral")

    def __init__(
        self,
        model_id: str = "cross-encoder/nli-deberta-v3-base",
        batch_size: int = 16,
        max_length: int = 512,
        nli_fn: Optional[Callable[[List[Tuple[str, str]]], List[Dict[str, float]]]] = None,
    ):
        self.model_id = model_id
        self.batch_size = batch_size
        self.max_length = max_length
        self._nli_fn = nli_fn
        self._model = None
        self._idx_map: Dict[str, int] = {}

    def _load_model(self) -> None:
        if self._model is not None:
            return
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._model = CrossEncoder(self.model_id, max_length=self.max_length, device=device)
        id2label = getattr(self._model.model.config, "id2label", None) or {}
        if id2label:
            for idx, name in id2label.items():
                lname = str(name).lower()
                if "contradict" in lname:
                    self._idx_map["contradiction"] = int(idx)
                elif "neutral" in lname:
                    self._idx_map["neutral"] = int(idx)
                elif "entail" in lname and "non" not in lname and "not_" not in lname:
                    self._idx_map["entailment"] = int(idx)

        if len(self._idx_map) != 3:
            self._idx_map = {label: i for i, label in enumerate(self.DEFAULT_LABELS)}

    def predict_pairs(self, pairs: List[Tuple[str, str]]) -> List[Dict[str, float]]:
        """Score (premise, hypothesis) pairs and return entailment/contradiction/neutral probs."""
        if not pairs:
            return []
        if self._nli_fn is not None:
            return self._nli_fn(pairs)

        self._load_model()
        raw_logits = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        probs = np.atleast_2d(_softmax(np.asarray(raw_logits, dtype=np.float32)))
        results: List[Dict[str, float]] = []
        for row in probs:
            results.append({
                "entailment": float(row[self._idx_map["entailment"]]),
                "contradiction": float(row[self._idx_map["contradiction"]]),
                "neutral": float(row[self._idx_map["neutral"]]),
            })
        return results