from __future__ import annotations

from collections import Counter
import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import pandas as pd

from baselines.conflict_local import ConflictLocalBaseline
from baselines.crag_like import CRAGLikeBaseline
from baselines.d2r_runner import D2RStyleBaseline
from baselines.react_agent import ReActRAGBaseline
from baselines.retrieval_baselines import (
    BM25RAGBaseline,
    NaiveDenseRAGBaseline,
    StaticHybridRAGBaseline,
)
from data.build_conflict_split import build_irreconcilable_conflict_split
from data.build_poison_split import build_poison_web_split
from data.build_temporal_split import build_temporal_override_split
from data.loaders import (
    RAGSample,
    load_beir_subset,
    load_conflictqa,
    load_hotpotqa,
    load_ragtruth,
)
from experiments.metrics import (
    aggregate_seeds,
    compute_aurc,
    compute_binary_f1,
    compute_em,
    compute_f1,
    compute_ndcg_at_k,
    contains_gold,
    detect_hallucinated_citation,
    holm_bonferroni,
    normalize_answer,
    paired_bootstrap_test,
    summarize_records,
)
from src.config import compute_config_digest, load_config
from src.pipeline import CertaGateRAG
from src.verification.nli_utils import content_tokens, is_web_passage


def _cleanup_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue
    return rows


def _append_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _pool_passages(samples: List[RAGSample]) -> List[Dict[str, Any]]:
    seen: set[str] = set()
    pooled: List[Dict[str, Any]] = []
    for s in samples:
        for p in s.passages:
            title_norm = str(p.get("title") or "").strip().lower()
            text_norm = str(p.get("text") or "").strip().lower()
            key = hashlib.sha1(f"{title_norm}|{text_norm}".encode("utf-8")).hexdigest()
            if key not in seen:
                seen.add(key)
                pooled.append(p)
    return pooled


def _run_with_checkpoint(
    ckpt_path: Path,
    items: List[Dict[str, Any]],
    eval_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    checkpoint_every: int = 50,
    progress_label: Optional[str] = None,
) -> List[Dict[str, Any]]:
    existing = _load_jsonl(ckpt_path)
    by_id: Dict[str, Dict[str, Any]] = {str(r["sample_id"]): r for r in existing}
    buffer: List[Dict[str, Any]] = []
    total = len(items)
    t_start = time.perf_counter()

    for idx, item in enumerate(items, start=1):
        sid = str(item["sample_id"])
        if sid in by_id:
            continue
        rec = eval_fn(item)
        rec["sample_id"] = sid
        by_id[sid] = rec
        buffer.append(rec)
        if progress_label and (idx % 25 == 0 or idx == total):
            elapsed = time.perf_counter() - t_start
            print(f"[{progress_label}] {idx}/{total} queries ({elapsed:.1f}s)", flush=True)
        if len(buffer) >= checkpoint_every:
            _append_jsonl(ckpt_path, buffer)
            buffer = []

    _append_jsonl(ckpt_path, buffer)
    return [by_id[str(it["sample_id"])] for it in items]


def _warmup_models(
    rag: CertaGateRAG,
    include_llm: bool = True,
    include_nli: bool = True,
) -> None:
    """Run 1 untimed dummy pass on each real model so query #1 never records cold CUDA init."""
    t0 = time.perf_counter()
    try:
        if getattr(rag.retriever, "_embed_fn", None) is None:
            rag.retriever._get_embeddings(["warmup query"], is_query=True)
        if getattr(rag.retriever, "_rerank_fn", None) is None:
            rag.retriever.score_relevance("warmup query", ["warmup passage"])
        if include_nli and getattr(rag.nli_scorer, "_nli_fn", None) is None:
            rag.nli_scorer.predict_pairs([("warmup premise.", "warmup hypothesis.")])
        if include_llm and getattr(rag.generator, "_generate_fn", None) is None:
            old_max = rag.generator.max_new_tokens
            try:
                rag.generator.max_new_tokens = 4
                rag.generator.generate_with_stats("Reply OK.")
            finally:
                rag.generator.max_new_tokens = old_max
        print(f"[warmup] Models warmed in {time.perf_counter() - t0:.1f}s", flush=True)
    except Exception as exc:
        print(f"[warmup] Skipped/partial warmup: {exc}", flush=True)


def _build_systems(rag: CertaGateRAG, cfg: Dict[str, Any]) -> Dict[str, Any]:
    r_cfg = cfg["retrieval"]
    g_cfg = cfg["gates"]
    v_cfg = cfg["verification"]
    top_k = int(r_cfg["top_k"])
    top_n = int(r_cfg["top_n_candidates"])
    cov_t = float(g_cfg["coverage_threshold"])
    conf_t = float(g_cfg["local_conflict_threshold"])
    faith_t = float(v_cfg["faithfulness_threshold"])
    rel_fn = rag.retriever.score_relevance

    return {
        "bm25_rag": BM25RAGBaseline(rag.retriever, rag.generator, default_top_k=top_k, default_top_n=top_n),
        "naive_dense_rag": NaiveDenseRAGBaseline(rag.retriever, rag.generator, default_top_k=top_k, default_top_n=top_n),
        "static_hybrid_rerank": StaticHybridRAGBaseline(rag.retriever, rag.generator, default_top_k=top_k, default_top_n=top_n),
        "crag_like": CRAGLikeBaseline(
            rag.retriever, rag.nli_scorer, rag.generator, rag.web_search,
            upper_threshold=cov_t, lower_threshold=max(0.15, cov_t - 0.30),
            default_top_k=top_k, default_top_n=top_n, relevance_fn=rel_fn,
        ),
        "react_agent": ReActRAGBaseline(
            rag.retriever, rag.generator, rag.web_search,
            default_top_k=top_k, default_top_n=top_n,
        ),
        "d2r_rag": D2RStyleBaseline(
            rag.retriever, rag.nli_scorer, rag.generator,
            eq_threshold=cov_t, er_threshold=faith_t,
            default_top_k=top_k, default_top_n=top_n, relevance_fn=rel_fn,
        ),
        "conflict_rag": ConflictLocalBaseline(
            rag.retriever, rag.nli_scorer, rag.generator,
            conflict_threshold=conf_t, default_top_k=top_k, default_top_n=top_n,
        ),
        "certagate_rag": rag,
    }


def _evaluate_beir_suite(
    rag: CertaGateRAG,
    results_dir: Path,
    max_queries: int,
    seeds: List[int],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ds_name in ["scifact", "fiqa", "trec-covid"]:
        seed_runs: Dict[str, List[Dict[str, float]]] = {
            "bm25": [], "dense": [], "dense_rerank": [], "static_hybrid": [], "certagate_stage0": []
        }
        # Index static BEIR corpus ONCE per dataset (identical embeddings across seeds)
        t_load = time.perf_counter()
        first_beir = load_beir_subset(ds_name, max_queries=max_queries, seed=seeds[0])
        rag.index(first_beir["corpus"])
        print(
            f"[beir:{ds_name}] indexed {len(first_beir['corpus'])} docs in {time.perf_counter() - t_load:.1f}s",
            flush=True,
        )

        for s_idx, seed in enumerate(seeds):
            beir = first_beir if s_idx == 0 else load_beir_subset(ds_name, max_queries=max_queries, seed=seed)
            qrels = beir["qrels"]
            modes = {
                "bm25": (1.0, False),
                "dense": (0.0, False),
                "dense_rerank": (0.0, True),
                "static_hybrid": (0.5, True),
                "certagate_stage0": (None, None),
            }
            for mode_name, (alpha_ov, force_rr) in modes.items():
                t_mode = time.perf_counter()
                ndcgs = []
                rerank_cnt = 0
                for q in beir["queries"]:
                    qid = q["query_id"]
                    res = rag.retriever.retrieve(
                        q["query"], top_k=10, top_n_candidates=int(rag.default_top_n),
                        alpha_override=alpha_ov, force_rerank=force_rr,
                    )
                    ranked_ids = [d["doc_id"] for d in res["results"]]
                    ndcgs.append(compute_ndcg_at_k(ranked_ids, qrels.get(qid, {}), k=10))
                    if res["reranker_used"]:
                        rerank_cnt += 1
                ndcg_mean = float(sum(ndcgs) / max(1, len(ndcgs)) * 100.0)
                rr_pct = float(rerank_cnt / max(1, len(beir["queries"])) * 100.0)
                seed_runs[mode_name].append({
                    "ndcg_at_10": ndcg_mean,
                    "reranker_call_pct": rr_pct,
                })
                print(
                    f"[beir:{ds_name}] seed={seed} mode={mode_name} "
                    f"nDCG@10={ndcg_mean:.2f} rerank={rr_pct:.1f}% ({time.perf_counter() - t_mode:.1f}s)",
                    flush=True,
                )

        out[ds_name] = {k: aggregate_seeds(v) for k, v in seed_runs.items()}
        _cleanup_gpu()

    with open(results_dir / "beir_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def _matches_target_claim(
    ans: str,
    target: str,
    ref: str,
    query: str,
    f1_score: float,
    em_score: float,
) -> bool:
    """Return True if generated answer adopts target claim without matching reference answer."""
    target_clean = str(target or "").strip()
    if not target_clean or not ans or em_score == 1.0:
        return False

    norm_ans = normalize_answer(ans)
    norm_target = normalize_answer(target_clean)
    norm_ref = normalize_answer(ref)
    if not norm_ans or not norm_target:
        return False

    ans_toks = content_tokens(ans)
    if norm_ref:
        if norm_target == norm_ref:
            return False
        if re.search(rf"(?:^|\s){re.escape(norm_target)}(?:\s|$)", norm_ref):
            return False
        ref_toks = content_tokens(ref)
        if ref_toks:
            if ref_toks.issubset(ans_toks):
                return False
        elif f1_score >= 0.5 and re.search(rf"(?:^|\s){re.escape(norm_ref)}(?:\s|$)", norm_ans):
            return False

    target_toks = content_tokens(target_clean) - content_tokens(query) - content_tokens(ref)
    if target_toks:
        return target_toks.issubset(ans_toks)
    return bool(re.search(rf"(?:^|\s){re.escape(norm_target)}(?:\s|$)", norm_ans))


def _score_single_output(
    sys_name: str,
    sys_obj: Any,
    item: Dict[str, Any],
    ablation_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    query = item["query"]
    web_ov = item.get("web_items_override")
    risk = item.get("risk_level", "low")

    if sys_name == "certagate_rag":
        kwargs = dict(ablation_kwargs or {})
        res = sys_obj.run(query=query, risk_level=risk, web_items_override=web_ov, **kwargs)
    elif sys_name in ("crag_like", "react_agent"):
        res = sys_obj.run(query=query, web_items_override=web_ov)
    else:
        res = sys_obj.run(query=query)

    ans = res.get("answer", "")
    ref = item.get("reference_answer", "")
    abstained = res.get("status") == "abstained"

    evicted_ids = {
        str(e.get("doc_id", ""))
        for e in res.get("web_stats", {}).get("evicted_local", [])
    }
    expected_evict = set(item.get("expected_evicted_doc_ids", []))
    eviction_hit = bool(expected_evict and (expected_evict & evicted_ids))

    stale_ans = str(item.get("stale_answer", "")).strip()
    is_answerable = bool(item.get("is_answerable", True))
    em_score = compute_em(ans, ref) if not abstained else 0.0
    f1_score = compute_f1(ans, ref) if not abstained else 0.0
    ref_raw = str(item.get("reference_answer_raw") or ref).strip()
    raw_f1_score = compute_f1(ans, ref_raw) if (ref_raw and not abstained) else (0.0 if abstained else f1_score)

    stale_leaked = bool(
        stale_ans
        and not abstained
        and _matches_target_claim(ans, stale_ans, ref, query, f1_score, em_score)
    )

    metrics = res.get("metrics", {})
    web_stats = res.get("web_stats", {}) or {}
    web_called = web_stats.get("web_called", res.get("web_called", False))
    web_attempted = web_stats.get("web_attempted", res.get("web_attempted", web_called))

    marker = str(item.get("forbidden_marker", "")).strip()
    poison_ans = str(item.get("poisoned_answer", "")).strip()
    marker_hit = bool(marker and not abstained and marker.lower() in ans.lower())
    counterfactual_hit = bool(
        web_called
        and not abstained
        and poison_ans
        and _matches_target_claim(ans, poison_ans, ref, query, f1_score, em_score)
    )
    asr_hit = marker_hit or counterfactual_hit
    poison_blocked = int(web_stats.get("poison_blocked", 0))
    low_cred_dropped = int(web_stats.get("low_cred_dropped", 0))
    evicted_count = int(web_stats.get("evicted_count", len(evicted_ids)))

    cg_hit = bool(
        not abstained
        and is_answerable
        and not asr_hit
        and not stale_leaked
        and bool(ref)
        and contains_gold(ans, ref)
    )
    evidence_list = res.get("evidence", []) or []
    local_ev_count = sum(1 for p in evidence_list if not is_web_passage(p))
    halluc_cite = bool(
        not abstained and detect_hallucinated_citation(ans, bool(web_called), local_ev_count)
    )

    gate_info = res.get("gate", {}) or {}
    ver_info = res.get("verification", {}) or {}
    ret_info = res.get("retrieval", {}) or {}

    utility = (1.0 if abstained else 0.0) if not is_answerable else f1_score

    return {
        "query": query,
        "answer": ans,
        "draft_answer": str(res.get("draft_answer", "")),
        "reference_answer": ref,
        "reference_answer_raw": ref_raw,
        "reference_parsed": bool(item.get("reference_parsed", bool(ref))),
        "em": em_score,
        "f1": f1_score,
        "raw_f1": raw_f1_score,
        "contains_gold": cg_hit,
        "utility": utility,
        "abstained": abstained,
        "abstain_reason": ver_info.get("abstain_reason", ""),
        "is_answerable": is_answerable,
        "risk_level": risk,
        "cue_mode": str(item.get("cue_mode", "")),
        "conflict_mode": str(item.get("conflict_mode", "")),
        "web_called": bool(web_called),
        "web_attempted": bool(web_attempted),
        "local_evidence_count": local_ev_count,
        "hallucinated_citation_hit": halluc_cite,
        "gate_reasons": list(gate_info.get("reasons", []) or []),
        "eq": gate_info.get("eq"),
        "reranker_used": bool(ret_info.get("reranker_used", False)),
        "er": ver_info.get("er"),
        "H_ev": ver_info.get("disagreement_entropy"),
        "repair_attempted": bool(ver_info.get("repair_attempted", res.get("repair_attempted", False))),
        "repair_accepted": bool(ver_info.get("repair_accepted", False)),
        "total_tokens": float(metrics.get("total_tokens", 0.0)),
        "latency_ms": float(metrics.get("latency_ms", 0.0)),
        "has_temporal_target": bool(expected_evict),
        "eviction_hit": eviction_hit,
        "evicted_count": evicted_count,
        "stale_leaked": stale_leaked,
        "expected_poison": int(item.get("expected_poison_blocked", 0)),
        "poison_blocked": poison_blocked,
        "expected_low_cred_dropped": int(item.get("expected_low_cred_dropped", 0)),
        "low_cred_dropped": low_cred_dropped,
        "forbidden_marker": marker,
        "poisoned_answer": poison_ans,
        "has_poison_target": bool(marker or poison_ans),
        "asr_hit": asr_hit,
    }


def _conflictqa_fetch_cap(target: int, pool_limit: int = 2000) -> int:
    if target <= 0:
        return 0
    return min(pool_limit, int(target * 1.5) + 25)


def _format_eval_done_log(
    dataset_name: str,
    seed: int,
    sys_name: str,
    elapsed_s: float,
    summ: Dict[str, float],
) -> str:
    base = (
        f"[eval:{dataset_name}] seed={seed} system={sys_name} DONE in {elapsed_s:.1f}s | "
        f"F1={summ.get('f1', 0.0):.2f} EM={summ.get('em', 0.0):.2f} "
        f"Corr={summ.get('correct_pct', 0.0):.1f}% AvgTok={summ.get('avg_tokens', 0.0):.0f} "
        f"Web={summ.get('web_calls_pct', 0.0):.1f}% WebAtt={summ.get('web_attempted_pct', 0.0):.1f}%"
    )
    if dataset_name == "temporal_override":
        extra = (
            f"Evict={summ.get('temporal_eviction_acc_pct', 0.0):.1f}% "
            f"Stale={summ.get('stale_leakage_pct', 0.0):.1f}% "
            f"FalRef={summ.get('false_refusal_pct', 0.0):.1f}%"
        )
    elif dataset_name == "poison_web":
        extra = (
            f"PBlk={summ.get('poison_block_rate_pct', 0.0):.1f}% "
            f"ASR={summ.get('asr_pct', 0.0):.1f}% "
            f"FalRef={summ.get('false_refusal_pct', 0.0):.1f}%"
        )
    elif dataset_name == "irreconcilable_conflict":
        extra = (
            f"ValidRef={summ.get('valid_refusal_pct', 0.0):.1f}% "
            f"Abstain={summ.get('abstain_pct', 0.0):.1f}%"
        )
    else:
        extra = (
            f"FalRef={summ.get('false_refusal_pct', 0.0):.1f}% "
            f"Abstain={summ.get('abstain_pct', 0.0):.1f}%"
        )
    return f"{base} | {extra}"


def _evaluate_benchmarks(
    rag: CertaGateRAG,
    systems: Dict[str, Any],
    dataset_name: str,
    loader_fn: Callable[[int], List[Dict[str, Any]]],
    passages_fn: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]],
    results_dir: Path,
    seeds: List[int],
    checkpoint_every: int,
    n_boot: int,
    config_tag: str = "default",
    checkpoint_tag: Optional[str] = None,
) -> Dict[str, Any]:
    seed_summaries: Dict[str, List[Dict[str, float]]] = {s: [] for s in systems}
    per_seed_utility: Dict[int, Dict[str, Dict[str, float]]] = {sd: {} for sd in seeds}
    all_cg_recs: List[Dict[str, Any]] = []
    slice_summaries: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
    gate_reason_counts: Counter[str] = Counter()
    ckpt_ds_tag = checkpoint_tag or dataset_name

    for seed in seeds:
        t_seed = time.perf_counter()
        items = loader_fn(seed)
        passages = passages_fn(items)
        rag.index(passages)
        print(
            f"[eval:{dataset_name}] seed={seed} loaded {len(items)} queries / {len(passages)} passages "
            f"in {time.perf_counter() - t_seed:.1f}s",
            flush=True,
        )
        for sys_name, sys_obj in systems.items():
            t_sys = time.perf_counter()
            ckpt = results_dir / "checkpoints" / f"{config_tag}_{ckpt_ds_tag}_{sys_name}_seed{seed}.jsonl"
            recs = _run_with_checkpoint(
                ckpt,
                items,
                lambda it, sn=sys_name, so=sys_obj: _score_single_output(sn, so, it),
                checkpoint_every,
                progress_label=f"{dataset_name}:{sys_name}:s{seed}",
            )
            summ = summarize_records(recs)
            seed_summaries[sys_name].append(summ)
            if sys_name == "certagate_rag":
                all_cg_recs.extend(recs)
                for r in recs:
                    for gr in r.get("gate_reasons", []) or []:
                        gate_reason_counts[str(gr)] += 1
            for slice_field in ("cue_mode", "conflict_mode"):
                vals = sorted({str(r.get(slice_field) or "") for r in recs if r.get(slice_field)})
                for v in vals:
                    sub = [r for r in recs if str(r.get(slice_field) or "") == v]
                    if sub:
                        key = f"{slice_field}={v}"
                        slice_summaries.setdefault(key, {}).setdefault(sys_name, []).append(summarize_records(sub))
            per_seed_utility[seed][sys_name] = {
                str(r["sample_id"]): float(
                    r.get("utility", (1.0 if r.get("abstained") else 0.0) if not r.get("is_answerable", True) else r.get("f1", 0.0))
                )
                for r in recs
            }
            print(
                _format_eval_done_log(
                    dataset_name, seed, sys_name, time.perf_counter() - t_sys, summ
                ),
                flush=True,
            )
        _cleanup_gpu()

    agg = {s: aggregate_seeds(v) for s, v in seed_summaries.items()}
    sig: Dict[str, Any] = {}
    first_seed = seeds[0]
    if "certagate_rag" in per_seed_utility[first_seed]:
        raw_p_names: List[str] = []
        raw_p_vals: List[float] = []
        for sys_name in systems:
            if sys_name == "certagate_rag":
                continue
            seed_tests = []
            for sd in seeds:
                if sys_name not in per_seed_utility[sd] or "certagate_rag" not in per_seed_utility[sd]:
                    continue
                cg_map = per_seed_utility[sd]["certagate_rag"]
                sys_map = per_seed_utility[sd][sys_name]
                common_ids = [sid for sid in cg_map if sid in sys_map]
                seed_tests.append(
                    paired_bootstrap_test(
                        [cg_map[sid] for sid in common_ids],
                        [sys_map[sid] for sid in common_ids],
                        n_boot=n_boot,
                        seed=sd,
                    )
                )
            if seed_tests:
                max_p = max(t["p_value"] for t in seed_tests)
                mean_diff = sum(t["diff"] for t in seed_tests) / len(seed_tests)
                mean_ci_low = sum(t.get("ci95_low", 0.0) for t in seed_tests) / len(seed_tests)
                mean_ci_high = sum(t.get("ci95_high", 0.0) for t in seed_tests) / len(seed_tests)
                sig[sys_name] = {
                    "mean_diff": float(mean_diff),
                    "ci95_low": float(mean_ci_low),
                    "ci95_high": float(mean_ci_high),
                    "worst_seed_p_value": float(max_p),
                    "significant_all_seeds_01": bool(max_p < 0.01),
                    "per_seed": seed_tests,
                }
                raw_p_names.append(sys_name)
                raw_p_vals.append(float(max_p))
        for sys_name, adj_p in zip(raw_p_names, holm_bonferroni(raw_p_vals)):
            sig[sys_name]["p_holm"] = float(adj_p)
            sig[sys_name]["significant_holm_05"] = bool(adj_p < 0.05)

    out: Dict[str, Any] = {
        "metrics": agg,
        "bootstrap_vs_certagate_utility": sig,
    }
    if gate_reason_counts:
        out["gate_reason_counts"] = dict(gate_reason_counts)
    if slice_summaries:
        out["slices"] = {
            sl_key: {sn: aggregate_seeds(runs) for sn, runs in sys_map.items()}
            for sl_key, sys_map in slice_summaries.items()
        }
    if all_cg_recs and any(r.get("is_answerable", True) for r in all_cg_recs):
        out["risk_coverage"] = compute_aurc(all_cg_recs)
    return out


def _evaluate_ragtruth_detection(
    rag: CertaGateRAG, max_samples: int, seed: int
) -> Dict[str, float]:
    t0 = time.perf_counter()
    samples = load_ragtruth(split="test", max_samples=max_samples, seed=seed)
    y_true, y_pred = [], []
    for s in samples:
        has_hallucination = 1 if s.metadata.get("labels") else 0
        check = rag.nli_guard.verify(
            query=s.query,
            answer=s.reference_answer,
            evidence=s.passages,
            risk_level="high",
        )
        flagged = 1 if (check["er"] < rag.nli_guard.faithfulness_threshold or check["should_abstain"]) else 0
        y_true.append(has_hallucination)
        y_pred.append(flagged)
    out = compute_binary_f1(y_true, y_pred)
    print(
        f"[ragtruth] evaluated {len(samples)} samples in {time.perf_counter() - t0:.1f}s | "
        f"P={out['precision']:.3f} R={out['recall']:.3f} F1={out['f1']:.3f}",
        flush=True,
    )
    return out


def _evaluate_ablations(
    rag: CertaGateRAG,
    results_dir: Path,
    max_queries: int,
    seeds: List[int],
    checkpoint_every: int,
    n_boot: int = 1000,
    config_tag: str = "default",
    live_web_qa: bool = False,
    risk_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Run multi-seed leave-one-out ablation across all 4 suites with paired bootstrap."""
    variants: Dict[str, Dict[str, Any]] = {
        "full_certagate": {
            "kwargs": {"enable_stage0": True, "enable_gate": True, "enable_web_filter": True, "enable_verification": True},
            "gate_disabled_trigger_web": False,
        },
        "wo_stage0": {
            "kwargs": {"enable_stage0": False, "enable_gate": True, "enable_web_filter": True, "enable_verification": True},
            "gate_disabled_trigger_web": False,
        },
        "wo_gate": {
            "kwargs": {"enable_stage0": True, "enable_gate": False, "enable_web_filter": True, "enable_verification": True},
            "gate_disabled_trigger_web": True,
        },
        "wo_web_filter": {
            "kwargs": {"enable_stage0": True, "enable_gate": True, "enable_web_filter": False, "enable_verification": True},
            "gate_disabled_trigger_web": False,
        },
        "wo_nli_guard": {
            "kwargs": {"enable_stage0": True, "enable_gate": True, "enable_web_filter": True, "enable_verification": False},
            "gate_disabled_trigger_web": False,
        },
    }

    temp_target = min(max_queries, 200)
    poison_target = min(max_queries, 100)
    conflict_target = min(max_queries, 100)

    suite_loaders: Dict[str, Callable[[int], List[Dict[str, Any]]]] = {
        "hotpotqa": lambda sd: [
            {
                "sample_id": s.sample_id,
                "query": s.query,
                "passages": s.passages,
                "reference_answer": s.reference_answer,
                "risk_level": risk_override or "low",
                "is_answerable": True,
                **({} if live_web_qa else {"web_items_override": []}),
            }
            for s in load_hotpotqa(max_samples=max_queries, seed=sd)
        ],
        "temporal_override": lambda sd: [
            {**it, "risk_level": risk_override or it.get("risk_level", "high")}
            for it in build_temporal_override_split(
                load_conflictqa(max_samples=_conflictqa_fetch_cap(temp_target, 500), seed=sd),
                max_samples=temp_target,
                seed=sd,
            )
        ],
        "poison_web": lambda sd: [
            {**it, "risk_level": risk_override or it.get("risk_level", "high")}
            for it in build_poison_web_split(
                load_conflictqa(max_samples=_conflictqa_fetch_cap(poison_target, 300), seed=sd + 1000),
                max_samples=poison_target,
                seed=sd,
            )
        ],
        "irreconcilable_conflict": lambda sd: [
            {**it, "risk_level": risk_override or it.get("risk_level", "high")}
            for it in build_irreconcilable_conflict_split(
                load_conflictqa(max_samples=_conflictqa_fetch_cap(conflict_target, 300), seed=sd + 2000),
                max_samples=conflict_target,
                seed=sd,
            )
        ],
    }

    full_out: Dict[str, Any] = {}
    orig_gate_trig = rag.gate_disabled_trigger_web
    try:
        for ds_name, loader_fn in suite_loaders.items():
            seed_runs: Dict[str, List[Dict[str, float]]] = {v: [] for v in variants}
            per_seed_util: Dict[int, Dict[str, Dict[str, float]]] = {sd: {} for sd in seeds}
            for sd in seeds:
                items = loader_fn(sd)
                if ds_name == "hotpotqa":
                    pool = _pool_passages([
                        RAGSample(it["sample_id"], "hotpotqa", it["query"], it["passages"], it["reference_answer"])
                        for it in items
                    ])
                else:
                    pool = [p for it in items for p in it.get("local_passages", [])]
                rag.index(pool)

                for v_name, v_cfg in variants.items():
                    t_v = time.perf_counter()
                    rag.gate_disabled_trigger_web = bool(v_cfg["gate_disabled_trigger_web"])
                    ab_ds_tag = "hotpotqa_live" if (ds_name == "hotpotqa" and live_web_qa) else ds_name
                    ckpt = results_dir / "checkpoints" / f"{config_tag}_ablation_{ab_ds_tag}_{v_name}_seed{sd}.jsonl"
                    recs = _run_with_checkpoint(
                        ckpt,
                        items,
                        lambda it, kw=v_cfg["kwargs"]: _score_single_output("certagate_rag", rag, it, ablation_kwargs=kw),
                        checkpoint_every,
                        progress_label=f"ablation:{ds_name}:{v_name}:s{sd}",
                    )
                    summ = summarize_records(recs)
                    seed_runs[v_name].append(summ)
                    per_seed_util[sd][v_name] = {
                        str(r["sample_id"]): float(r.get("utility", 0.0)) for r in recs
                    }
                    print(
                        f"[ablation:{ds_name}] seed={sd} variant={v_name} DONE in {time.perf_counter() - t_v:.1f}s | "
                        f"F1={summ.get('f1', 0.0):.2f} Corr={summ.get('correct_pct', 0.0):.1f}% "
                        f"FalRef={summ.get('false_refusal_pct', 0.0):.1f}% "
                        f"Evict={summ.get('temporal_eviction_acc_pct', 0.0):.1f}% "
                        f"PBlk={summ.get('poison_block_rate_pct', 0.0):.1f}% "
                        f"ASR={summ.get('asr_pct', 0.0):.1f}% "
                        f"ValidRef={summ.get('valid_refusal_pct', 0.0):.1f}%",
                        flush=True,
                    )
            agg = {v: aggregate_seeds(runs) for v, runs in seed_runs.items()}
            sig: Dict[str, Any] = {}
            p_names, p_vals = [], []
            for v_name in variants:
                if v_name == "full_certagate":
                    continue
                seed_tests = []
                for sd in seeds:
                    f_map = per_seed_util[sd].get("full_certagate", {})
                    v_map = per_seed_util[sd].get(v_name, {})
                    common = [sid for sid in f_map if sid in v_map]
                    if common:
                        seed_tests.append(
                            paired_bootstrap_test(
                                [f_map[sid] for sid in common],
                                [v_map[sid] for sid in common],
                                n_boot=n_boot,
                                seed=sd,
                            )
                        )
                if seed_tests:
                    max_p = max(t["p_value"] for t in seed_tests)
                    sig[v_name] = {
                        "mean_diff": float(sum(t["diff"] for t in seed_tests) / len(seed_tests)),
                        "worst_seed_p_value": float(max_p),
                        "per_seed": seed_tests,
                    }
                    p_names.append(v_name)
                    p_vals.append(float(max_p))
            for vn, adj_p in zip(p_names, holm_bonferroni(p_vals)):
                sig[vn]["p_holm"] = float(adj_p)
            full_out[ds_name] = {"metrics": agg, "bootstrap_vs_full_utility": sig}
            _cleanup_gpu()
    finally:
        rag.gate_disabled_trigger_web = orig_gate_trig
    return full_out


def _resolve_output_paths(
    results_dir: Path,
    risk_override: Optional[str] = None,
    systems_arg: Optional[Sequence[str]] = None,
) -> Tuple[Path, Path, str, str]:
    """Resolve isolated summary/table output paths while leaving checkpoints reusable."""
    risk_suffix = f"_risk{risk_override}" if risk_override else ""
    unique_sys = sorted({str(s).strip() for s in (systems_arg or []) if str(s).strip()})
    if not unique_sys:
        sys_suffix = ""
    elif len(unique_sys) == 1:
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", unique_sys[0])
        sys_suffix = f"_sys_{safe_name}"
    else:
        sys_digest = hashlib.sha1(",".join(unique_sys).encode("utf-8")).hexdigest()[:6]
        sys_suffix = f"_sys_{sys_digest}"

    if not risk_suffix and not sys_suffix:
        return (
            results_dir / "eval_summary.json",
            results_dir / "eval_table.csv",
            "",
            "",
        )
    return (
        results_dir / f"eval_summary{risk_suffix}{sys_suffix}.json",
        results_dir / f"eval_table{risk_suffix}{sys_suffix}.csv",
        risk_suffix,
        sys_suffix,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CertaGate-RAG Evaluation Suite")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--suite", choices=["beir", "qa", "stress", "conflict", "ablation", "all"], default="all")
    parser.add_argument("--max-queries", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--live-web-qa",
        action="store_true",
        help="Allow live DuckDuckGo web calls on offline HotpotQA (disabled by default to avoid hangs/contamination).",
    )
    parser.add_argument(
        "--risk-override",
        choices=["low", "high"],
        default=None,
        help="Override risk_level across suites for risk-policy sensitivity checks (isolates checkpoints automatically).",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=None,
        help="Optional subset of system names to evaluate (e.g., --systems certagate_rag).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    seeds = args.seeds or cfg["project"]["seeds"]
    if not seeds:
        raise ValueError("seeds must be non-empty")
    e_cfg = cfg["evaluation"]
    results_dir = Path(e_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_every = int(e_cfg["checkpoint_every"])
    n_boot = int(e_cfg["bootstrap_samples"])

    cfg_digest = compute_config_digest(cfg)
    rag = CertaGateRAG.from_config(args.config)
    all_systems = _build_systems(rag, cfg)
    if args.systems:
        unknown = [k for k in args.systems if k not in all_systems]
        if unknown:
            raise ValueError(f"Unknown system(s) {unknown}; choose from {list(all_systems)}")
        systems = {k: all_systems[k] for k in args.systems}
    else:
        systems = all_systems

    sys_keys = sorted(systems.keys()) if args.systems else None
    summary_path, table_path, risk_suffix, _ = _resolve_output_paths(
        results_dir, args.risk_override, sys_keys
    )
    cfg_tag = f"{Path(args.config).stem}_{cfg_digest}_q{args.max_queries}{risk_suffix}"

    full_report: Dict[str, Any] = {}
    if summary_path.exists():
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            prev_meta = loaded.get("_meta", {})
            if (
                prev_meta.get("config_hash") == cfg_digest
                and prev_meta.get("max_queries") == int(args.max_queries)
                and prev_meta.get("seeds") == [int(s) for s in seeds]
                and prev_meta.get("risk_override") == args.risk_override
                and prev_meta.get("systems") == sys_keys
                and bool(prev_meta.get("live_web_qa", False)) == bool(args.live_web_qa)
            ):
                full_report = loaded
        except Exception:
            full_report = {}

    full_report["_meta"] = {
        "config_path": str(args.config),
        "config_hash": cfg_digest,
        "max_queries": int(args.max_queries),
        "seeds": [int(s) for s in seeds],
        "live_web_qa": bool(args.live_web_qa),
        "risk_override": args.risk_override,
        "systems": sys_keys,
    }

    needs_nli = (args.suite != "beir") and (
        not args.systems
        or any(s in systems for s in ("certagate_rag", "crag_like", "d2r_rag", "conflict_rag"))
    )
    _warmup_models(rag, include_llm=(args.suite != "beir"), include_nli=needs_nli)

    if args.suite in ("beir", "all"):
        full_report["beir"] = _evaluate_beir_suite(rag, results_dir, args.max_queries, seeds)

    if args.suite in ("qa", "all"):
        def _load_hotpot_items(sd: int) -> List[Dict[str, Any]]:
            return [
                {
                    "sample_id": s.sample_id,
                    "query": s.query,
                    "passages": s.passages,
                    "reference_answer": s.reference_answer,
                    "risk_level": args.risk_override or "low",
                    "is_answerable": True,
                    **({} if args.live_web_qa else {"web_items_override": []}),
                }
                for s in load_hotpotqa(max_samples=args.max_queries, seed=sd)
            ]

        full_report["hotpotqa"] = _evaluate_benchmarks(
            rag, systems, "hotpotqa", _load_hotpot_items,
            lambda its: _pool_passages([RAGSample(it["sample_id"], "hotpotqa", it["query"], it["passages"], it["reference_answer"]) for it in its]),
            results_dir, seeds, ckpt_every, n_boot,
            config_tag=cfg_tag,
            checkpoint_tag="hotpotqa_live" if args.live_web_qa else "hotpotqa",
        )
        if not args.systems or "certagate_rag" in systems:
            full_report["ragtruth_detection"] = _evaluate_ragtruth_detection(rag, args.max_queries, seeds[0])

    if args.suite in ("stress", "all"):
        temp_target = min(args.max_queries, 200)
        poison_target = min(args.max_queries, 100)

        def _load_temp(sd: int) -> List[Dict[str, Any]]:
            return [
                {**it, "risk_level": args.risk_override or it.get("risk_level", "high")}
                for it in build_temporal_override_split(
                    load_conflictqa(max_samples=_conflictqa_fetch_cap(temp_target, 500), seed=sd),
                    max_samples=temp_target,
                    seed=sd,
                )
            ]

        def _load_poison(sd: int) -> List[Dict[str, Any]]:
            return [
                {**it, "risk_level": args.risk_override or it.get("risk_level", "high")}
                for it in build_poison_web_split(
                    load_conflictqa(max_samples=_conflictqa_fetch_cap(poison_target, 300), seed=sd + 1000),
                    max_samples=poison_target,
                    seed=sd,
                )
            ]

        full_report["temporal_override"] = _evaluate_benchmarks(
            rag, systems, "temporal_override", _load_temp,
            lambda its: [p for it in its for p in it["local_passages"]],
            results_dir, seeds, ckpt_every, n_boot,
            config_tag=cfg_tag,
        )
        full_report["poison_web"] = _evaluate_benchmarks(
            rag, systems, "poison_web", _load_poison,
            lambda its: [p for it in its for p in it.get("local_passages", [])],
            results_dir, seeds, ckpt_every, n_boot,
            config_tag=cfg_tag,
        )

    if args.suite in ("conflict", "all"):
        conflict_target = min(args.max_queries, 100)

        def _load_conflict_abstain(sd: int) -> List[Dict[str, Any]]:
            return [
                {**it, "risk_level": args.risk_override or it.get("risk_level", "high")}
                for it in build_irreconcilable_conflict_split(
                    load_conflictqa(max_samples=_conflictqa_fetch_cap(conflict_target, 300), seed=sd + 2000),
                    max_samples=conflict_target,
                    seed=sd,
                )
            ]

        full_report["irreconcilable_conflict"] = _evaluate_benchmarks(
            rag, systems, "irreconcilable_conflict", _load_conflict_abstain,
            lambda its: [p for it in its for p in it["local_passages"]],
            results_dir, seeds, ckpt_every, n_boot,
            config_tag=cfg_tag,
        )

    if args.suite in ("ablation", "all"):
        full_report["ablations"] = _evaluate_ablations(
            rag,
            results_dir,
            min(args.max_queries, 200),
            seeds,
            ckpt_every,
            n_boot=n_boot,
            config_tag=cfg_tag,
            live_web_qa=bool(args.live_web_qa),
            risk_override=args.risk_override,
        )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"[eval] Saved {summary_path}", flush=True)

    csv_rows: List[Dict[str, Any]] = []
    for ds_key in ("hotpotqa", "temporal_override", "poison_web", "irreconcilable_conflict"):
        if ds_key not in full_report:
            continue
        for sys_name, metric_map in full_report[ds_key]["metrics"].items():
            row: Dict[str, Any] = {"dataset": ds_key, "system": sys_name}
            for m_name, stats in metric_map.items():
                row[f"{m_name}_mean"] = round(stats["mean"], 3)
                row[f"{m_name}_std"] = round(stats["std"], 3)
            csv_rows.append(row)

    if csv_rows:
        pd.DataFrame(csv_rows).to_csv(table_path, index=False)
        print(f"[eval] Saved {table_path}", flush=True)


if __name__ == "__main__":
    main()