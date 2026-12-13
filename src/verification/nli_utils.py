from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np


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
                if "entail" in lname:
                    self._idx_map["entailment"] = int(idx)
                elif "contradict" in lname:
                    self._idx_map["contradiction"] = int(idx)
                elif "neutral" in lname:
                    self._idx_map["neutral"] = int(idx)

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
        probs = _softmax(np.asarray(raw_logits, dtype=np.float32))
        results: List[Dict[str, float]] = []
        for row in probs:
            results.append({
                "entailment": float(row[self._idx_map["entailment"]]),
                "contradiction": float(row[self._idx_map["contradiction"]]),
                "neutral": float(row[self._idx_map["neutral"]]),
            })
        return results