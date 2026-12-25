from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from src.config import load_config, resolve_reference_year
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
        enable_stage0: bool = True,
        enable_gate: bool = True,
        enable_web_filter: bool = True,
        enable_verification: bool = True,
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
        self.enable_stage0 = bool(enable_stage0)
        self.enable_gate = bool(enable_gate)
        self.enable_web_filter = bool(enable_web_filter)
        self.enable_verification = bool(enable_verification)
        self.gate_disabled_trigger_web = bool(gate_disabled_trigger_web)

    @classmethod
    def from_config(cls, config_path: str = "configs/default.yaml") -> "CertaGateRAG":
        """Instantiate full CertaGateRAG stack from merged & validated YAML config."""
        cfg = load_config(config_path)

        rt_cfg = cfg.get("runtime", {})
        t_cfg = cfg.get("temporal", {})
        p_cfg = cfg.get("pipeline", {})
        m_cfg = cfg["models"]
        r_cfg = cfg["retrieval"]
        g_cfg = cfg["gates"]
        w_cfg = cfg["web_filter"]
        v_cfg = cfg["verification"]

        ref_year = resolve_reference_year(cfg)
        stale_cutoff_year = ref_year - int(t_cfg.get("stale_cutoff_years_ago", 4))

        dev = str(rt_cfg.get("device", "auto"))
        dt = str(rt_cfg.get("dtype", "fp16"))
        qt = str(rt_cfg.get("quantization", "4bit" if m_cfg.get("load_in_4bit", True) else "none"))
        domains_cfg = w_cfg.get("domains", {}) or {}

        retriever = AdaptiveHybridRetriever(
            embedder_id=m_cfg["embedder_id"],
            reranker_id=m_cfg["reranker_id"],
            reranker_max_length=m_cfg["reranker_max_length"],
            rerank_margin_threshold=r_cfg["rerank_margin_threshold"],
            alpha_slope=r_cfg["alpha_slope"],
            alpha_bias=r_cfg["alpha_bias"],
            fusion_mode=r_cfg.get("fusion_mode", "rrf"),
            rrf_k=int(r_cfg.get("rrf_k", 60)),
            disagree_alpha_min=float(r_cfg.get("disagree_alpha_min", 0.40)),
            embed_batch_size=int(rt_cfg.get("embed_batch_size", 256)),
            rerank_batch_size=int(rt_cfg.get("rerank_batch_size", 64)),
            device=dev,
            dtype=dt,
        )
        nli_scorer = SharedNLIScorer(
            model_id=m_cfg["nli_id"],
            batch_size=m_cfg["nli_batch_size"],
            device=dev,
            dtype=dt,
        )
        dual_gate = DualSufficiencyGate(
            nli_scorer=nli_scorer,
            coverage_threshold=g_cfg["coverage_threshold"],
            local_conflict_threshold=g_cfg["local_conflict_threshold"],
            temporal_cues=g_cfg["temporal_cues"],
            relevance_fn=retriever.score_relevance,
            stale_cutoff_year=stale_cutoff_year,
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
            high_auth_suffixes=tuple(domains_cfg["high_auth_suffixes"]) if "high_auth_suffixes" in domains_cfg else None,
            high_auth_domains=tuple(domains_cfg["high_auth_domains"]) if "high_auth_domains" in domains_cfg else None,
            med_high_domains=tuple(domains_cfg["med_high_domains"]) if "med_high_domains" in domains_cfg else None,
            low_auth_hints=tuple(domains_cfg["low_auth_hints"]) if "low_auth_hints" in domains_cfg else None,
        )
        generator = LLMGenerator(
            model_id=m_cfg["generator_id"],
            load_in_4bit=bool(m_cfg.get("load_in_4bit", qt == "4bit")),
            enable_thinking=m_cfg.get("enable_thinking", False),
            max_new_tokens=m_cfg["max_new_tokens"],
            max_input_tokens=int(rt_cfg.get("max_input_tokens", 4096)),
            do_sample=m_cfg["do_sample"],
            temperature=m_cfg["temperature"],
            top_p=m_cfg["top_p"],
            device=dev,
            dtype=dt,
            quantization=qt,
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
            enable_stage0=p_cfg.get("enable_stage0", True),
            enable_gate=p_cfg.get("enable_gate", True),
            enable_web_filter=p_cfg.get("enable_web_filter", True),
            enable_verification=p_cfg.get("enable_verification", True),
            gate_disabled_trigger_web=p_cfg.get("gate_disabled_trigger_web", False),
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
        enable_stage0: Optional[bool] = None,
        enable_gate: Optional[bool] = None,
        enable_web_filter: Optional[bool] = None,
        enable_verification: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run end-to-end CertaGate-RAG inference with optional per-call ablation overrides."""
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self.default_top_k
        n_cand = top_n_candidates if top_n_candidates is not None else self.default_top_n

        use_stage0 = self.enable_stage0 if enable_stage0 is None else bool(enable_stage0)
        use_gate = self.enable_gate if enable_gate is None else bool(enable_gate)
        use_web_filter = self.enable_web_filter if enable_web_filter is None else bool(enable_web_filter)
        use_verification = self.enable_verification if enable_verification is None else bool(enable_verification)

        # Stage 0: Adaptive Hybrid Retrieval (or Static Hybrid baseline when disabled)
        ret_out = self.retriever.retrieve(
            query=query,
            top_k=k,
            top_n_candidates=n_cand,
            alpha_override=None if use_stage0 else 0.5,
            force_rerank=None if use_stage0 else True,
        )
        local_passages = ret_out["results"]

        # Function 1: Dual Sufficiency, Local-Conflict & Temporal Staleness Gate
        if use_gate:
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
            elif use_web_filter:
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

        if not final_evidence and use_verification:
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
            repair_accepted = guard_out.get("repair_accepted", False)
            verification_info = guard_out["verification"]
        else:
            draft_prompt = build_rag_prompt(query, final_evidence)
            draft_answer = _tracked_generate(draft_prompt)

            # Function 3: Risk-Adaptive NLI Guard, 1-Step Repair & Side-by-Side Abstention
            if use_verification:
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
                repair_accepted = guard_out.get("repair_accepted", False)
                verification_info = guard_out["verification"]
            else:
                status = "answered"
                final_answer = draft_answer
                abstention_card = None
                repair_attempted = False
                repair_accepted = False
                verification_info = {
                    "mode": "disabled",
                    "er": None,
                    "disagreement_entropy": None,
                    "supported_count": 0,
                    "unsupported_count": 0,
                    "contradicted_count": 0,
                    "checked_count": 0,
                    "needs_repair": False,
                    "should_abstain": False,
                    "abstain_reason": "",
                }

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
            "gate": {k: v for k, v in gate_out.items() if k != "scored_passages"},
            "web_stats": web_stats,
            "verification": {
                **verification_info,
                "repair_attempted": repair_attempted,
                "repair_accepted": repair_accepted,
            },
            "metrics": {
                **token_usage,
                "latency_ms": float(latency_ms),
            },
        }
