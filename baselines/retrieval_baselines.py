from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from src.generation.llm_generator import LLMGenerator, build_rag_prompt
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever


class _BaseRetrievalRAG:
    """Shared runner for single-pass retrieval baselines (BM25, Dense, Static Hybrid)."""

    name: str = "base_retrieval"
    alpha_override: float = 0.5
    force_rerank: bool = False

    def __init__(
        self,
        retriever: AdaptiveHybridRetriever,
        generator: Optional[LLMGenerator] = None,
        default_top_k: int = 5,
        default_top_n: int = 20,
    ):
        self.retriever = retriever
        self.generator = generator
        self.default_top_k = default_top_k
        self.default_top_n = default_top_n

    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
        top_n_candidates: Optional[int] = None,
        retrieve_only: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self.default_top_k
        n_cand = top_n_candidates if top_n_candidates is not None else self.default_top_n

        ret_out = self.retriever.retrieve(
            query=query,
            top_k=k,
            top_n_candidates=n_cand,
            alpha_override=self.alpha_override,
            force_rerank=self.force_rerank,
        )
        evidence: List[Dict[str, Any]] = ret_out["results"]

        if retrieve_only or self.generator is None:
            answer = ""
            token_stats = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        else:
            prompt = build_rag_prompt(query, evidence)
            gen = self.generator.generate_with_stats(prompt)
            answer = gen["text"]
            token_stats = {
                "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"],
                "total_tokens": gen["total_tokens"],
            }

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "baseline": self.name,
            "query": query,
            "status": "answered",
            "answer": answer,
            "evidence": evidence,
            "web_called": False,
            "repair_attempted": False,
            "retrieval": {
                "alpha": ret_out["alpha"],
                "reranker_used": ret_out["reranker_used"],
            },
            "metrics": {
                **token_stats,
                "latency_ms": float(latency_ms),
            },
        }


class BM25RAGBaseline(_BaseRetrievalRAG):
    """Sparse BM25 + Qwen3-8B baseline (alpha=1.0, no rerank)."""

    name = "bm25_rag"
    alpha_override = 1.0
    force_rerank = False


class NaiveDenseRAGBaseline(_BaseRetrievalRAG):
    """Dense BGE-base + Qwen3-8B baseline (alpha=0.0, no rerank)."""

    name = "naive_dense_rag"
    alpha_override = 0.0
    force_rerank = False


class StaticHybridRAGBaseline(_BaseRetrievalRAG):
    """Static 50/50 Hybrid + Always Cross-Encoder Rerank baseline."""

    name = "static_hybrid_rerank"
    alpha_override = 0.5
    force_rerank = True