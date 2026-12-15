from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from src.verification.nli_utils import SharedNLIScorer
from src.web.sanitizer_filter import YEAR_REGEX, extract_doc_year


DEFAULT_TEMPORAL_CUES = (
    "latest",
    "current",
    "currently",
    "today",
    "recent",
    "recently",
    "now",
    "2025",
    "2026",
)


class DualSufficiencyGate:
    """Function 1: Dual NLI sufficiency, local-conflict, and temporal staleness gate."""

    def __init__(
        self,
        nli_scorer: SharedNLIScorer,
        coverage_threshold: float = 0.55,
        local_conflict_threshold: float = 0.70,
        temporal_cues: Optional[Sequence[str]] = None,
        relevance_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
    ):
        self.nli = nli_scorer
        self.coverage_threshold = coverage_threshold
        self.local_conflict_threshold = local_conflict_threshold
        self.relevance_fn = relevance_fn
        cues = temporal_cues if temporal_cues is not None else DEFAULT_TEMPORAL_CUES
        self._temporal_patterns = [
            re.compile(rf"\b{re.escape(str(c).lower())}\b") for c in cues
        ]

    def has_temporal_cue(self, query: str) -> bool:
        ql = query.lower()
        return any(pat.search(ql) for pat in self._temporal_patterns)

    @staticmethod
    def has_archive_staleness(query: str, local_passages: List[Dict[str, Any]], stale_cutoff_year: int = 2022) -> bool:
        """Detect old archive top-1 local chunks (<= 2022) unless query asks about an explicit past year."""
        if not local_passages:
            return False
        past_years = [int(y) for y in YEAR_REGEX.findall(query) if int(y) <= stale_cutoff_year]
        if past_years:
            return False
        top_year = extract_doc_year(local_passages[0])
        return top_year is not None and top_year <= stale_cutoff_year

    @staticmethod
    def _passage_text(p: Dict[str, Any]) -> str:
        return f"{p.get('title', '')} {p.get('text', '')}".strip()

    def evaluate(self, query: str, local_passages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Decide whether to trigger web fallback and record diagnostic signals."""
        tau_stale = self.has_temporal_cue(query) or self.has_archive_staleness(query, local_passages)

        if not local_passages:
            reasons = ["insufficient_coverage"]
            if tau_stale:
                reasons.append("temporal_staleness")
            return {
                "trigger_web": True,
                "eq": 0.0,
                "c_loc": 0.0,
                "tau_stale": tau_stale,
                "reasons": reasons,
                "conflict_pair": None,
            }

        texts = [self._passage_text(p) for p in local_passages]
        if self.relevance_fn is not None:
            if all("rerank_score" in p for p in local_passages):
                logits = [float(p["rerank_score"]) for p in local_passages]
            else:
                logits = [float(s) for s in self.relevance_fn(query, texts)]
            eq = max(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, s)))) for s in logits) if logits else 0.0
        else:
            cov_pairs: List[Tuple[str, str]] = [(t, query) for t in texts]
            cov_scores = self.nli.predict_pairs(cov_pairs)
            eq = max(s["entailment"] for s in cov_scores) if cov_scores else 0.0

        # Bidirectional pairwise contradiction check over top-3 local chunks
        top3 = texts[:3]
        pair_indices: List[Tuple[int, int]] = []
        conflict_pairs: List[Tuple[str, str]] = []
        for i in range(len(top3)):
            for j in range(len(top3)):
                if i != j:
                    pair_indices.append((i, j))
                    conflict_pairs.append((top3[i], top3[j]))

        c_loc = 0.0
        best_conflict_pair: Optional[Tuple[int, int]] = None
        if conflict_pairs:
            conf_scores = self.nli.predict_pairs(conflict_pairs)
            for (i, j), sc in zip(pair_indices, conf_scores):
                if sc["contradiction"] > c_loc:
                    c_loc = sc["contradiction"]
                    best_conflict_pair = (i, j)

        reasons: List[str] = []
        if eq < self.coverage_threshold:
            reasons.append("insufficient_coverage")
        if c_loc > self.local_conflict_threshold:
            reasons.append("local_conflict")
        if tau_stale:
            reasons.append("temporal_staleness")

        return {
            "trigger_web": len(reasons) > 0,
            "eq": float(eq),
            "c_loc": float(c_loc),
            "tau_stale": bool(tau_stale),
            "reasons": reasons,
            "conflict_pair": best_conflict_pair if c_loc > self.local_conflict_threshold else None,
        }