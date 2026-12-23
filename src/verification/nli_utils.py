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

_ABBREV_RE = re.compile(
    r"\b(Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S\.A|U\.S|U\.K|Inc|Ltd|Corp|Co|Fig|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.",
    re.IGNORECASE,
)
_NO_NUM_ABBREV_RE = re.compile(r"\b(No)\.(?=\s*\d)", re.IGNORECASE)
_INITIAL_CHAIN_RE = re.compile(r"\b(?:[A-Z]\.[ \t]*)+[A-Z]\.")
_ABBREV_PLACEHOLDER = "\u0000"
_PASSAGE_SENT_SPLIT_RE = re.compile(r"(?:\.(?!\d)|[!?]+)\s+")
_DIGIT_2PLUS_RE = re.compile(r"^\d{2,}$")
_PRONOUN_LEAD_RE = re.compile(r"^(?:he|she|it|they|his|her|its|their)\b", re.IGNORECASE)
_LEADING_AS_OF_RE = re.compile(r"^(?:as\s+of\s+(?:19|20)\d{2}\s*[:,]?\s*)+", re.IGNORECASE)
_BOILERPLATE_TOKENS = frozenset({
    "official", "reported", "authoritative", "institutional", "review",
    "archived", "historical", "snapshot", "placeholder", "unrelated", "background",
})


def passage_text(passage: Dict[str, Any]) -> str:
    """Safely join title and text (falling back to snippet), guarding against None values."""
    title = str(passage.get("title") or "").strip()
    text = str(passage.get("text") or "").strip() or str(passage.get("snippet") or "").strip()
    return f"{title} {text}".strip()


def is_web_passage(passage: Dict[str, Any]) -> bool:
    """Return True if passage originated from web search or has a web domain."""
    src = str(passage.get("source") or "").lower()
    return src.startswith("web") or bool(passage.get("domain"))


def content_tokens(text: str, min_len: int = 3) -> set[str]:
    """Extract lowercase alphanumeric non-stopword content tokens, keeping 2+ digit numbers and ALL-CAPS acronyms."""
    if not text:
        return set()
    out: set[str] = set()
    for tok in re.findall(r"[A-Za-z0-9]+", text):
        low = tok.lower()
        if low in _STOPWORDS:
            continue
        is_num2 = bool(_DIGIT_2PLUS_RE.match(tok))
        is_caps2 = len(tok) >= 2 and tok.isupper() and any(c.isalpha() for c in tok)
        if len(tok) >= min_len or is_num2 or is_caps2:
            out.add(low)
    return out


def jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    """Compute token-set Jaccard similarity in [0, 1]."""
    if not tokens_a or not tokens_b:
        return 0.0
    return float(len(tokens_a & tokens_b) / len(tokens_a | tokens_b))


def split_passage_sentences(text: str, max_sentences: Optional[int] = 6) -> List[str]:
    """Split text into clean sentences while protecting common abbreviations, chained initials, and decimals."""
    if not text or not text.strip():
        return []
    protected = _ABBREV_RE.sub(lambda m: m.group(1) + _ABBREV_PLACEHOLDER, text.strip())
    protected = _NO_NUM_ABBREV_RE.sub(lambda m: m.group(1) + _ABBREV_PLACEHOLDER, protected)
    protected = _INITIAL_CHAIN_RE.sub(lambda m: m.group(0).replace(".", _ABBREV_PLACEHOLDER), protected)
    parts = [
        p.replace(_ABBREV_PLACEHOLDER, ".").strip().rstrip(".!?").strip()
        for p in _PASSAGE_SENT_SPLIT_RE.split(protected)
        if p and p.strip()
    ]
    clean = [p for p in parts if p and re.search(r"[A-Za-z0-9]", p)]
    return clean[:max_sentences] if max_sentences is not None else clean


def _sentence_windows(
    sentences: List[str],
    window_size: int = 1,
    include_lead_pronouns: bool = False,
) -> List[str]:
    """Build sliding sentence windows (with 1-sentence fallback) and optional lead-anchored pronoun pairs."""
    if not sentences:
        return []
    if window_size <= 1 or len(sentences) == 1:
        windows = list(sentences)
    else:
        w = min(window_size, len(sentences))
        windows = [
            ". ".join(sentences[i : i + w])
            for i in range(len(sentences) - w + 1)
        ]

    if include_lead_pronouns:
        start_idx = 1 if window_size <= 1 else 2
        if len(sentences) > start_idx:
            seen = set(windows)
            for i in range(start_idx, len(sentences)):
                if _PRONOUN_LEAD_RE.match(sentences[i]):
                    anchored = f"{sentences[0]}. {sentences[i]}"
                    if anchored not in seen:
                        seen.add(anchored)
                        windows.append(anchored)
    return windows


def _non_boilerplate_tokens(text: str) -> set[str]:
    toks = content_tokens(text)
    filtered = toks - _BOILERPLATE_TOKENS
    return filtered if filtered else toks


def collect_overlapping_sentence_pairs(
    text_a: str,
    text_b: str,
    query: str = "",
    max_sentences: int = 8,
    window_size: int = 1,
    include_lead_pronouns: bool = False,
    min_shared_tokens: int = 1,
    max_pairs: Optional[int] = None,
) -> List[Tuple[str, str]]:
    """Return sentence/window pairs (sa, sb) sharing >= min_shared_tokens content tokens (or both sharing with query)."""
    sents_a = split_passage_sentences(text_a, max_sentences=max_sentences)
    sents_b = split_passage_sentences(text_b, max_sentences=max_sentences)
    if not sents_a or not sents_b:
        return []

    units_a = _sentence_windows(
        sents_a, window_size=window_size, include_lead_pronouns=include_lead_pronouns
    )
    units_b = _sentence_windows(
        sents_b, window_size=window_size, include_lead_pronouns=include_lead_pronouns
    )

    q_clean = _LEADING_AS_OF_RE.sub("", query).strip() if query else ""
    raw_q_toks = content_tokens(q_clean) if q_clean else set()
    q_toks = (raw_q_toks - _BOILERPLATE_TOKENS) or raw_q_toks

    toks_a = [_non_boilerplate_tokens(u) for u in units_a]
    toks_b = [_non_boilerplate_tokens(u) for u in units_b]

    scored_pairs: List[Tuple[Tuple[int, int, int], Tuple[str, str]]] = []
    seen: set[Tuple[str, str]] = set()
    for ua, ta in zip(units_a, toks_a):
        for ub, tb in zip(units_b, toks_b):
            ab = ta & tb
            shared = len(ab) >= min_shared_tokens
            if not shared and q_toks:
                shared = (len(ta & q_toks) >= min_shared_tokens) and (len(tb & q_toks) >= min_shared_tokens)
            if shared and (ua, ub) not in seen:
                seen.add((ua, ub))
                score = (
                    len(ab & q_toks) if q_toks else 0,
                    len(ab),
                    (len(ta & q_toks) + len(tb & q_toks)) if q_toks else 0,
                )
                scored_pairs.append((score, (ua, ub)))

    if not scored_pairs and len(units_a) == 1 and len(units_b) == 1:
        return [(units_a[0], units_b[0])]

    if max_pairs is not None:
        if max_pairs <= 0:
            return []
        scored_pairs.sort(key=lambda item: item[0], reverse=True)
        return [pair for _, pair in scored_pairs[:max_pairs]]

    return [pair for _, pair in scored_pairs]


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
        batch_size: int = 32,
        max_length: int = 512,
        device: str = "auto",
        dtype: str = "fp16",
        nli_fn: Optional[Callable[[List[Tuple[str, str]]], List[Dict[str, float]]]] = None,
    ):
        self.model_id = model_id
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self.dtype = dtype
        self._nli_fn = nli_fn
        self._model = None
        self._idx_map: Dict[str, int] = {}

    def _load_model(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import CrossEncoder
        from src.runtime import resolve_device

        dev = resolve_device(self.device)
        # Keep DeBERTa-v3 in FP32 on CUDA (ignoring self.dtype) to prevent FP16 overflow in disentangled attention.
        self._model = CrossEncoder(self.model_id, max_length=self.max_length, device=dev)
        id2label = getattr(self._model.model.config, "id2label", None) or {}
        if id2label:
            for idx, name in id2label.items():
                lname = str(name).lower()
                if "contradict" in lname:
                    self._idx_map["contradiction"] = int(idx)
                elif "neutral" in lname:
                    self._idx_map["neutral"] = int(idx)
                elif "entail" in lname and "non" not in lname and "not" not in lname:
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