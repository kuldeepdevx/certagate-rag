from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.generation.llm_generator import LLMGenerator, build_rag_prompt
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever
from src.verification.nli_utils import SharedNLIScorer, passage_text
from src.verification.risk_nli_guard import (
    _contextualize_claim,
    _expand_passage_chunks,
    split_sentences,
)


class D2RStyleBaseline:
    """D2R-RAG baseline (Hashemifar et al., 2026): eq/er diagnosis + budgeted local-only repair."""

    name = "d2r_rag"

    def __init__(
        self,
        retriever: AdaptiveHybridRetriever,
        nli_scorer: SharedNLIScorer,
        generator: LLMGenerator,
        eq_threshold: float = 0.55,
        er_threshold: float = 0.55,
        default_top_k: int = 5,
        default_top_n: int = 20,
        relevance_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
    ):
        self.retriever = retriever
        self.nli_scorer = nli_scorer
        self.generator = generator
        self.eq_threshold = eq_threshold
        self.er_threshold = er_threshold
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

    def _compute_er(self, query: str, answer: str, passages: List[Dict[str, Any]]) -> float:
        sents = split_sentences(answer)
        if not sents or not passages:
            return 0.0
        ev_chunks: List[str] = []
        for p in passages:
            ev_chunks.extend(_expand_passage_chunks(passage_text(p)))
        if not ev_chunks:
            return 0.0

        pairs: List[Tuple[str, str]] = []
        s_indices: List[int] = []
        for s_idx, sent in enumerate(sents):
            hyp = _contextualize_claim(query, sent)
            for chunk in ev_chunks:
                pairs.append((chunk, hyp))
                s_indices.append(s_idx)

        scores = self.nli_scorer.predict_pairs(pairs)
        best_per_sent = [0.0] * len(sents)
        for s_idx, sc in zip(s_indices, scores):
            if sc["entailment"] > best_per_sent[s_idx]:
                best_per_sent[s_idx] = sc["entailment"]

        supported = sum(1 for val in best_per_sent if val >= self.er_threshold)
        return float(supported / len(sents))

    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
        top_n_candidates: Optional[int] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self.default_top_k
        n_cand = top_n_candidates if top_n_candidates is not None else self.default_top_n
        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        def _gen(prompt: str, system_prompt: Optional[str] = None) -> str:
            g = self.generator.generate_with_stats(prompt, system_prompt=system_prompt)
            token_usage["prompt_tokens"] += g["prompt_tokens"]
            token_usage["completion_tokens"] += g["completion_tokens"]
            token_usage["total_tokens"] += g["total_tokens"]
            return g["text"]

        ret_out = self.retriever.retrieve(
            query=query,
            top_k=k,
            top_n_candidates=n_cand,
            alpha_override=0.5,
            force_rerank=True,
        )
        evidence = ret_out["results"]
        eq = self._compute_eq(query, evidence)

        diagnosis = "OK"
        repair_attempted = False

        if eq < self.eq_threshold:
            # Insufficient Evidence (IE) -> rewrite local query and re-retrieve locally before generation
            diagnosis = "IE"
            repair_attempted = True
            rewrite_prompt = (
                "Rewrite this search query with concise keywords to retrieve missing facts "
                f"from a local document database. Output only the rewritten query.\n\nQuery: {query}"
            )
            raw_rewritten = _gen(
                rewrite_prompt,
                system_prompt="You are a concise search query rewriter. Output ONLY the rewritten query text.",
            ).strip()
            rewritten = (raw_rewritten.splitlines()[0].strip()[:200] if raw_rewritten else "") or query
            ret_2 = self.retriever.retrieve(
                query=rewritten,
                top_k=k,
                top_n_candidates=max(n_cand * 2, 30),
                alpha_override=0.5,
                force_rerank=True,
            )
            seen = {f"{p.get('doc_id', '')}|{str(p.get('text') or '')[:60]}" for p in evidence}
            merged = list(evidence)
            for p in ret_2["results"]:
                key = f"{p.get('doc_id', '')}|{str(p.get('text') or '')[:60]}"
                if key not in seen:
                    seen.add(key)
                    merged.append(p)
            evidence = self.retriever.rerank_passages(query, merged, top_k=k) if merged else []
            answer = _gen(build_rag_prompt(query, evidence))
            er = self._compute_er(query, answer, evidence)
        else:
            answer = _gen(build_rag_prompt(query, evidence))
            er = self._compute_er(query, answer, evidence)
            if er < self.er_threshold:
                # Unfaithful Generation (UG) -> constrained local regeneration
                diagnosis = "UG"
                repair_attempted = True
                base_prompt = build_rag_prompt(query, evidence)
                repair_note = (
                    f"Previous draft contained unsupported claims ({answer}). "
                    "Regenerate strictly from the evidence passages above:"
                )
                if base_prompt.endswith("\n\nAnswer:"):
                    prefix = base_prompt[: -len("\n\nAnswer:")]
                    fix_prompt = f"{prefix}\n\n{repair_note}\n\nAnswer:"
                else:
                    fix_prompt = f"{base_prompt}\n\n{repair_note}\n\nAnswer:"
                answer = _gen(fix_prompt)
                er = self._compute_er(query, answer, evidence)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "baseline": self.name,
            "query": query,
            "status": "answered",
            "answer": answer,
            "evidence": evidence,
            "web_called": False,
            "web_attempted": False,
            "repair_attempted": repair_attempted,
            "diagnosis": diagnosis,
            "eq": float(eq),
            "er": float(er),
            "metrics": {
                **token_usage,
                "latency_ms": float(latency_ms),
            },
        }