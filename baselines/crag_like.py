from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

from src.generation.llm_generator import LLMGenerator, build_rag_prompt
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever
from src.verification.nli_utils import SharedNLIScorer, passage_text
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
        texts = [passage_text(p) for p in passages]
        if self.relevance_fn is not None:
            if all(p.get("rerank_score") is not None for p in passages):
                probs = [float(p["rerank_score"]) for p in passages]
            else:
                probs = [float(s) for s in self.relevance_fn(query, texts)]
            return max(max(0.0, min(1.0, s)) for s in probs) if probs else 0.0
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
            web_attempted = False
            final_evidence = local_passages
        else:
            action = "ambiguous" if eq >= self.lower_threshold else "incorrect"
            web_attempted = True

            if web_items_override is not None:
                web_items = list(web_items_override)
                web_called = len(web_items) > 0
            elif self.web_search is not None:
                web_items = self.web_search.search(query)
                web_called = True
            else:
                web_items = []
                web_called = False

            if web_items:
                norm_web = []
                for w in web_items:
                    item = dict(w)
                    body = str(item.get("text") or "").strip() or str(item.get("snippet") or "").strip()
                    item["text"] = body
                    norm_web.append(item)
                combined = (local_passages + norm_web) if action == "ambiguous" else norm_web
                # Unfiltered CRAG merge: no sanitizer, no credibility filter, no temporal eviction
                final_evidence = self.retriever.rerank_passages(query, combined, top_k=k)
            else:
                final_evidence = list(local_passages[:k])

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
            "web_attempted": web_attempted,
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