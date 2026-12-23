from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from src.verification.nli_utils import (
    SharedNLIScorer,
    collect_overlapping_sentence_pairs,
    content_tokens,
    jaccard_similarity,
    passage_text,
)
from src.web.sanitizer_filter import YEAR_REGEX, extract_year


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
        coverage_threshold: float = 0.45,
        local_conflict_threshold: float = 0.70,
        temporal_cues: Optional[Sequence[str]] = None,
        relevance_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
        stale_cutoff_year: int = 2022,
    ):
        self.nli = nli_scorer
        self.coverage_threshold = coverage_threshold
        self.local_conflict_threshold = local_conflict_threshold
        self.relevance_fn = relevance_fn
        self.stale_cutoff_year = stale_cutoff_year
        cues = temporal_cues if temporal_cues is not None else DEFAULT_TEMPORAL_CUES
        self._temporal_patterns = [
            re.compile(rf"\b{re.escape(str(c).lower())}\b") for c in cues
        ]

    def has_temporal_cue(self, query: str) -> bool:
        ql = query.lower()
        return any(pat.search(ql) for pat in self._temporal_patterns)

    @staticmethod
    def has_archive_staleness(query: str, local_passages: List[Dict[str, Any]], stale_cutoff_year: int = 2022) -> bool:
        """Detect explicitly timestamped stale local chunks (<= 2022) unless query targets a past year."""
        if not local_passages:
            return False
        past_years = [int(y) for y in YEAR_REGEX.findall(query) if int(y) <= stale_cutoff_year]
        if past_years:
            return False
        for p in local_passages[:3]:
            ts_year = extract_year(p.get("timestamp"))
            if ts_year is not None and ts_year <= stale_cutoff_year:
                return True
        return False

    @staticmethod
    def _passage_text(p: Dict[str, Any]) -> str:
        return passage_text(p)

    def evaluate(self, query: str, local_passages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Decide whether to trigger web fallback and record diagnostic signals."""
        tau_stale = self.has_temporal_cue(query) or self.has_archive_staleness(
            query, local_passages, stale_cutoff_year=self.stale_cutoff_year
        )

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
                "scored_passages": [],
            }

        texts = [self._passage_text(p) for p in local_passages]
        scored_passages = [dict(p) for p in local_passages]
        if self.relevance_fn is not None:
            if all(p.get("rerank_score") is not None for p in local_passages):
                probs = [float(p["rerank_score"]) for p in local_passages]
            else:
                probs = [float(s) for s in self.relevance_fn(query, texts)]
            clamped_probs = [
                0.0 if math.isnan(s) else min(1.0, max(0.0, s))
                for s in probs
            ]
            if len(clamped_probs) == len(scored_passages):
                for item, sc in zip(scored_passages, clamped_probs):
                    if item.get("rerank_score") is None:
                        item["rerank_score"] = float(sc)
            eq = max(clamped_probs) if clamped_probs else 0.0
        else:
            cov_pairs: List[Tuple[str, str]] = [(t, query) for t in texts]
            cov_scores = self.nli.predict_pairs(cov_pairs)
            eq = max(s["entailment"] for s in cov_scores) if cov_scores else 0.0

        # Bidirectional sentence-level contradiction over overlapping top-3 local chunks
        top3 = texts[:3]
        top3_toks = [content_tokens(t) for t in top3]
        pair_meta: List[Tuple[int, int]] = []
        conflict_pairs: List[Tuple[str, str]] = []
        for i in range(len(top3)):
            for j in range(i + 1, len(top3)):
                if jaccard_similarity(top3_toks[i], top3_toks[j]) < 0.16:
                    continue
                for sa, sb in collect_overlapping_sentence_pairs(top3[i], top3[j], query=query, max_sentences=8):
                    pair_meta.append((i, j))
                    conflict_pairs.append((sa, sb))
                    conflict_pairs.append((sb, sa))

        c_loc = 0.0
        best_conflict_pair: Optional[Tuple[int, int]] = None
        if conflict_pairs:
            conf_scores = self.nli.predict_pairs(conflict_pairs)
            for idx, (i, j) in enumerate(pair_meta):
                con_fwd = conf_scores[2 * idx]["contradiction"]
                con_rev = conf_scores[2 * idx + 1]["contradiction"]
                bi_con = min(con_fwd, con_rev)
                if bi_con > c_loc:
                    c_loc = bi_con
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
            "scored_passages": scored_passages,
        }