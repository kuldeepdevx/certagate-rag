from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from src.generation.llm_generator import (
    LLMGenerator,
    build_rag_prompt,
    format_evidence_block,
)
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever
from src.verification.nli_utils import SharedNLIScorer, passage_text


class ConflictLocalBaseline:
    """ConflictRAG baseline (Wang et al., 2026): local conflict detection & internal resolution."""

    name = "conflict_rag"

    def __init__(
        self,
        retriever: AdaptiveHybridRetriever,
        nli_scorer: SharedNLIScorer,
        generator: LLMGenerator,
        conflict_threshold: float = 0.70,
        max_conflict_passages: int = 4,
        default_top_k: int = 5,
        default_top_n: int = 20,
    ):
        self.retriever = retriever
        self.nli_scorer = nli_scorer
        self.generator = generator
        self.conflict_threshold = conflict_threshold
        self.max_conflict_passages = max_conflict_passages
        self.default_top_k = default_top_k
        self.default_top_n = default_top_n

    def _detect_local_conflict(
        self, passages: List[Dict[str, Any]]
    ) -> Tuple[float, Optional[Tuple[int, int]]]:
        top_p = passages[: self.max_conflict_passages]
        if len(top_p) < 2:
            return 0.0, None

        texts = [passage_text(p) for p in top_p]
        pairs: List[Tuple[str, str]] = []
        indices: List[Tuple[int, int]] = []
        for i in range(len(texts)):
            for j in range(len(texts)):
                if i != j:
                    pairs.append((texts[i], texts[j]))
                    indices.append((i, j))

        scores = self.nli_scorer.predict_pairs(pairs)
        best_c = 0.0
        best_pair: Optional[Tuple[int, int]] = None
        for (i, j), sc in zip(indices, scores):
            if sc["contradiction"] > best_c:
                best_c = sc["contradiction"]
                best_pair = (i, j)
        return float(best_c), (best_pair if best_c > self.conflict_threshold else None)

    @staticmethod
    def _build_conflict_resolution_prompt(
        query: str,
        evidence: List[Dict[str, Any]],
        conflict_pair: Optional[Tuple[int, int]],
    ) -> str:
        ev_block = format_evidence_block(evidence)
        conflict_note = (
            f"Note: Passages #{conflict_pair[0] + 1} and #{conflict_pair[1] + 1} contain conflicting claims."
            if conflict_pair is not None
            else "Note: Conflicting claims were detected among the retrieved local passages."
        )
        return (
            f"{conflict_note}\n"
            "Resolve the disagreement internally using ONLY the local passages below by weighing "
            "factual specificity, source consistency, and recency if mentioned. Output ONLY the exact "
            "concise reconciled answer span with inline [Local #i] citations. Never echo 'Reconciled Answer:' "
            "or add extra explanation.\n\n"
            f"Local Passages:\n{ev_block}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )

    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
        top_n_candidates: Optional[int] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self.default_top_k
        n_cand = top_n_candidates if top_n_candidates is not None else self.default_top_n

        ret_out = self.retriever.retrieve(
            query=query,
            top_k=k,
            top_n_candidates=n_cand,
            alpha_override=0.5,
            force_rerank=True,
        )
        evidence = ret_out["results"]

        c_loc, conflict_pair = self._detect_local_conflict(evidence)
        conflict_detected = c_loc > self.conflict_threshold

        if conflict_detected:
            prompt = self._build_conflict_resolution_prompt(query, evidence, conflict_pair)
        else:
            prompt = build_rag_prompt(query, evidence)

        gen = self.generator.generate_with_stats(prompt)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "baseline": self.name,
            "query": query,
            "status": "answered",
            "answer": gen["text"],
            "evidence": evidence,
            "web_called": False,
            "web_attempted": False,
            "repair_attempted": False,
            "conflict_detected": conflict_detected,
            "c_loc": float(c_loc),
            "conflict_pair": conflict_pair,
            "metrics": {
                "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"],
                "total_tokens": gen["total_tokens"],
                "latency_ms": float(latency_ms),
            },
        }