from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional

from src.generation.llm_generator import LLMGenerator, build_rag_prompt
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever
from src.verification.nli_utils import SharedNLIScorer
from src.web.search_cache import WebSearchCache


class CRAGLikeBaseline:
    """CRAG baseline (Yan et al., 2024): 3-way Correct/Ambiguous/Incorrect routing + unfiltered web."""

    name = "crag_like"

    def __init__(
        self,
        retriever: AdaptiveHybridRetriever,
        nli_scorer: SharedNLIScorer,
        generator: LLMGenerator,
        web_search: Optional[WebSearchCache] = None,
        upper_threshold: float = 0.55,
        lower_threshold: float = 0.25,
        default_top_k: int = 5,
        default_top_n: int = 20,
        relevance_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
    ):
        self.retriever = retriever
        self.nli_scorer = nli_scorer
        self.generator = generator
        self.web_search = web_search
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold
        self.default_top_k = default_top_k
        self.default_top_n = default_top_n
        self.relevance_fn = relevance_fn

    def _compute_eq(self, query: str, passages: List[Dict[str, Any]]) -> float:
        if not passages:
            return 0.0
        texts = [f"{p.get('title', '')} {p.get('text', '')}".strip() for p in passages]
        if self.relevance_fn is not None:
            if all("rerank_score" in p for p in passages):
                logits = [float(p["rerank_score"]) for p in passages]
            else:
                logits = [float(s) for s in self.relevance_fn(query, texts)]
            return max(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, s)))) for s in logits) if logits else 0.0
        pairs = [(t, query) for t in texts]
        scores = self.nli_scorer.predict_pairs(pairs)
        return float(max(s["entailment"] for s in scores)) if scores else 0.0

    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
        top_n_candidates: Optional[int] = None,
        web_items_override: Optional[List[Dict[str, Any]]] = None,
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
        local_passages = ret_out["results"]
        eq = self._compute_eq(query, local_passages)

        if eq >= self.upper_threshold:
            action = "correct"
            web_called = False
            final_evidence = local_passages
        else:
            action = "ambiguous" if eq >= self.lower_threshold else "incorrect"
            web_called = True

            if web_items_override is not None:
                web_items = list(web_items_override)
            elif self.web_search is not None:
                web_items = self.web_search.search(query)
            else:
                web_items = []

            if action == "ambiguous":
                combined = local_passages + web_items
            else:
                combined = web_items if web_items else local_passages

            # Unfiltered CRAG merge: no sanitizer, no credibility filter, no temporal eviction
            final_evidence = (
                self.retriever.rerank_passages(query, combined, top_k=k)
                if combined
                else []
            )

        prompt = build_rag_prompt(query, final_evidence)
        gen = self.generator.generate_with_stats(prompt)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "baseline": self.name,
            "query": query,
            "status": "answered",
            "answer": gen["text"],
            "evidence": final_evidence,
            "web_called": web_called,
            "crag_action": action,
            "repair_attempted": False,
            "eq": float(eq),
            "metrics": {
                "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"],
                "total_tokens": gen["total_tokens"],
                "latency_ms": float(latency_ms),
            },
        }