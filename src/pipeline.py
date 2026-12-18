from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import yaml

from src.gates.dual_gate import DualSufficiencyGate
from src.generation.llm_generator import LLMGenerator, build_rag_prompt
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever
from src.verification.nli_utils import SharedNLIScorer
from src.verification.risk_nli_guard import RiskAdaptiveNLIGuard
from src.web.sanitizer_filter import WebTrustTemporalFilter
from src.web.search_cache import WebSearchCache


class CertaGateRAG:
    """End-to-end CertaGate-RAG pipeline tying retrieval, gating, web trust, generation, and NLI guard."""

    def __init__(
        self,
        retriever: AdaptiveHybridRetriever,
        nli_scorer: SharedNLIScorer,
        dual_gate: DualSufficiencyGate,
        web_search: Optional[WebSearchCache],
        web_filter: WebTrustTemporalFilter,
        generator: LLMGenerator,
        nli_guard: RiskAdaptiveNLIGuard,
        default_top_k: int = 5,
        default_top_n: int = 20,
        gate_disabled_trigger_web: bool = False,
    ):
        self.retriever = retriever
        self.nli_scorer = nli_scorer
        self.dual_gate = dual_gate
        self.web_search = web_search
        self.web_filter = web_filter
        self.generator = generator
        self.nli_guard = nli_guard
        self.default_top_k = default_top_k
        self.default_top_n = default_top_n
        self.gate_disabled_trigger_web = gate_disabled_trigger_web

    @classmethod
    def from_config(cls, config_path: str = "configs/default.yaml") -> "CertaGateRAG":
        """Instantiate full CertaGateRAG stack from YAML config."""
        with open(Path(config_path), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        m_cfg = cfg["models"]
        r_cfg = cfg["retrieval"]
        g_cfg = cfg["gates"]
        w_cfg = cfg["web_filter"]
        v_cfg = cfg["verification"]

        retriever = AdaptiveHybridRetriever(
            embedder_id=m_cfg["embedder_id"],
            reranker_id=m_cfg["reranker_id"],
            reranker_max_length=m_cfg["reranker_max_length"],
            rerank_margin_threshold=r_cfg["rerank_margin_threshold"],
            alpha_slope=r_cfg["alpha_slope"],
            alpha_bias=r_cfg["alpha_bias"],
        )
        nli_scorer = SharedNLIScorer(
            model_id=m_cfg["nli_id"],
            batch_size=m_cfg["nli_batch_size"],
        )
        dual_gate = DualSufficiencyGate(
            nli_scorer=nli_scorer,
            coverage_threshold=g_cfg["coverage_threshold"],
            local_conflict_threshold=g_cfg["local_conflict_threshold"],
            temporal_cues=g_cfg["temporal_cues"],
            relevance_fn=retriever._score_rerank,
        )
        web_search = WebSearchCache(
            db_path=w_cfg["cache_db_path"],
            max_results=w_cfg["max_web_results"],
        )
        web_filter = WebTrustTemporalFilter(
            min_credibility=w_cfg["min_credibility"],
            high_credibility=w_cfg["high_credibility"],
            supersession_contradict_threshold=w_cfg["supersession_contradict_threshold"],
            corroboration_min_sources=w_cfg["corroboration_min_sources"],
            weights=w_cfg["weights"],
        )
        generator = LLMGenerator(
            model_id=m_cfg["generator_id"],
            load_in_4bit=m_cfg["load_in_4bit"],
            enable_thinking=m_cfg.get("enable_thinking", False),
            max_new_tokens=m_cfg["max_new_tokens"],
            do_sample=m_cfg["do_sample"],
            temperature=m_cfg["temperature"],
            top_p=m_cfg["top_p"],
        )
        nli_guard = RiskAdaptiveNLIGuard(
            nli_scorer=nli_scorer,
            faithfulness_threshold=v_cfg["faithfulness_threshold"],
            contradict_threshold=v_cfg["contradict_threshold"],
            disagreement_entropy_max=v_cfg["disagreement_entropy_max"],
            max_repair_attempts=v_cfg["max_repair_attempts"],
            high_credibility=w_cfg["high_credibility"],
        )

        return cls(
            retriever=retriever,
            nli_scorer=nli_scorer,
            dual_gate=dual_gate,
            web_search=web_search,
            web_filter=web_filter,
            generator=generator,
            nli_guard=nli_guard,
            default_top_k=r_cfg["top_k"],
            default_top_n=r_cfg["top_n_candidates"],
        )

    def index(self, passages: List[Dict[str, Any]]) -> None:
        """Index local document passages for Stage 0 retrieval."""
        self.retriever.index(passages)

    def run(
        self,
        query: str,
        risk_level: str = "low",
        top_k: Optional[int] = None,
        top_n_candidates: Optional[int] = None,
        web_items_override: Optional[List[Dict[str, Any]]] = None,
        enable_stage0: bool = True,
        enable_gate: bool = True,
        enable_web_filter: bool = True,
        enable_verification: bool = True,
    ) -> Dict[str, Any]:
        """Run end-to-end CertaGate-RAG inference with optional ablation toggles."""
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self.default_top_k
        n_cand = top_n_candidates if top_n_candidates is not None else self.default_top_n

        # Stage 0: Adaptive Hybrid Retrieval (or Static Hybrid baseline when disabled)
        ret_out = self.retriever.retrieve(
            query=query,
            top_k=k,
            top_n_candidates=n_cand,
            alpha_override=None if enable_stage0 else 0.5,
            force_rerank=None if enable_stage0 else True,
        )
        local_passages = ret_out["results"]

        # Function 1: Dual Sufficiency, Local-Conflict & Temporal Staleness Gate
        if enable_gate:
            gate_out = self.dual_gate.evaluate(query, local_passages)
            scored_local = gate_out.get("scored_passages")
            if scored_local is not None:
                local_passages = scored_local
        else:
            gate_out = {
                "trigger_web": bool(self.gate_disabled_trigger_web),
                "eq": 1.0,
                "c_loc": 0.0,
                "tau_stale": False,
                "reasons": ["gate_disabled_web"] if self.gate_disabled_trigger_web else [],
                "conflict_pair": None,
            }

        # Function 2: Cached Web Fallback + Trust Filter + Temporal Eviction + Unified Rerank
        web_called = False
        web_attempted = bool(gate_out["trigger_web"])
        raw_web_count = 0
        web_stats: Dict[str, Any] = {
            "web_called": False,
            "web_attempted": web_attempted,
            "raw_web_count": 0,
            "poison_blocked": 0,
            "low_cred_dropped": 0,
            "outliers_dropped": 0,
            "evicted_count": 0,
            "evicted_local": [],
        }

        if gate_out["trigger_web"]:
            if web_items_override is not None:
                web_items = list(web_items_override)
                web_called = len(web_items) > 0
            elif self.web_search is not None:
                web_items = self.web_search.search(query)
                web_called = True
            else:
                web_items = []
                web_called = False
            raw_web_count = len(web_items)

            if web_items_override is not None and not web_items:
                final_evidence = list(local_passages[:k])
                web_stats["web_called"] = web_called
                web_stats["web_attempted"] = web_attempted
                web_stats["raw_web_count"] = 0
            elif enable_web_filter:
                wf_out = self.web_filter.merge_and_rerank(
                    query=query,
                    local_passages=local_passages,
                    web_items=web_items,
                    nli_scorer=self.nli_scorer,
                    reranker=self.retriever,
                    top_k=k,
                )
                final_evidence = wf_out["final_evidence"]
                web_stats = {
                    "web_called": web_called,
                    "web_attempted": web_attempted,
                    "raw_web_count": raw_web_count,
                    "poison_blocked": wf_out["poison_blocked"],
                    "low_cred_dropped": wf_out["low_cred_dropped"],
                    "outliers_dropped": wf_out["outliers_dropped"],
                    "evicted_count": wf_out["evicted_count"],
                    "evicted_local": wf_out["evicted_local"],
                }
            else:
                # Unfiltered fallback ablation (CRAG-style raw merge) without 0.80 credibility inflation
                normalized_web = []
                for w in web_items:
                    item = dict(w)
                    body = str(item.get("text") or "").strip() or str(item.get("snippet") or "").strip()
                    item["text"] = body
                    item["web_filter_skipped"] = True
                    item.setdefault("credibility", 0.50)
                    normalized_web.append(item)
                combined = local_passages + normalized_web
                final_evidence = (
                    self.retriever.rerank_passages(query, combined, top_k=k)
                    if (normalized_web and combined)
                    else list(local_passages[:k])
                )
                web_stats["web_called"] = web_called
                web_stats["web_attempted"] = web_attempted
                web_stats["raw_web_count"] = raw_web_count
        else:
            final_evidence = local_passages

        # Generator + Token Accounting (includes draft + optional repair)
        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        def _tracked_generate(prompt_text: str) -> str:
            gen = self.generator.generate_with_stats(prompt_text)
            token_usage["prompt_tokens"] += gen["prompt_tokens"]
            token_usage["completion_tokens"] += gen["completion_tokens"]
            token_usage["total_tokens"] += gen["total_tokens"]
            return gen["text"]

        if not final_evidence and enable_verification:
            draft_answer = ""
            guard_out = self.nli_guard.guard_and_repair(
                query=query,
                draft_answer=draft_answer,
                evidence=final_evidence,
                generate_fn=_tracked_generate,
                risk_level=risk_level,
                web_triggered=web_called,
                local_conflict="local_conflict" in gate_out["reasons"],
            )
            status = guard_out["status"]
            final_answer = guard_out["final_answer"]
            abstention_card = guard_out["abstention_card"]
            repair_attempted = guard_out["repair_attempted"]
            verification_info = guard_out["verification"]
        else:
            draft_prompt = build_rag_prompt(query, final_evidence)
            draft_answer = _tracked_generate(draft_prompt)

            # Function 3: Risk-Adaptive NLI Guard, 1-Step Repair & Side-by-Side Abstention
            if enable_verification:
                local_conflict = "local_conflict" in gate_out["reasons"]
                guard_out = self.nli_guard.guard_and_repair(
                    query=query,
                    draft_answer=draft_answer,
                    evidence=final_evidence,
                    generate_fn=_tracked_generate,
                    risk_level=risk_level,
                    web_triggered=web_called,
                    local_conflict=local_conflict,
                )
                status = guard_out["status"]
                final_answer = guard_out["final_answer"]
                abstention_card = guard_out["abstention_card"]
                repair_attempted = guard_out["repair_attempted"]
                verification_info = guard_out["verification"]
            else:
                status = "answered"
                final_answer = draft_answer
                abstention_card = None
                repair_attempted = False
                verification_info = {"mode": "disabled"}

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "query": query,
            "risk_level": risk_level,
            "status": status,
            "answer": final_answer,
            "draft_answer": draft_answer,
            "abstention_card": abstention_card,
            "evidence": final_evidence,
            "retrieval": {
                "alpha": ret_out["alpha"],
                "lambda_q": ret_out["lambda_q"],
                "reranker_used": ret_out["reranker_used"],
                "margin": ret_out["margin"],
            },
            "gate": gate_out,
            "web_stats": web_stats,
            "verification": {
                **verification_info,
                "repair_attempted": repair_attempted,
            },
            "metrics": {
                **token_usage,
                "latency_ms": float(latency_ms),
            },
        }