from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional
import pandas as pd
import yaml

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
    compute_binary_f1,
    compute_em,
    compute_f1,
    compute_ndcg_at_k,
    normalize_answer,
    paired_bootstrap_test,
    summarize_records,
)
from src.pipeline import CertaGateRAG
from src.verification.nli_utils import content_tokens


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


def _build_systems(rag: CertaGateRAG, cfg: Dict[str, Any]) -> Dict[str, Any]:
    r_cfg = cfg["retrieval"]
    g_cfg = cfg["gates"]
    v_cfg = cfg["verification"]
    top_k = int(r_cfg["top_k"])
    top_n = int(r_cfg["top_n_candidates"])
    cov_t = float(g_cfg["coverage_threshold"])
    conf_t = float(g_cfg["local_conflict_threshold"])
    faith_t = float(v_cfg["faithfulness_threshold"])
    rel_fn = rag.retriever._score_rerank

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
            "bm25": [], "dense": [], "static_hybrid": [], "certagate_stage0": []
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
                        q["query"], top_k=10, top_n_candidates=20,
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

    stale_leaked = bool(
        stale_ans
        and not abstained
        and _matches_target_claim(ans, stale_ans, ref, query, f1_score, em_score)
    )

    metrics = res.get("metrics", {})
    web_called = res.get("web_stats", {}).get("web_called", res.get("web_called", False))
    web_attempted = res.get("web_stats", {}).get("web_attempted", res.get("web_attempted", web_called))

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
    poison_blocked = int(res.get("web_stats", {}).get("poison_blocked", 0))

    utility = (1.0 if abstained else 0.0) if not is_answerable else f1_score

    return {
        "answer": ans,
        "reference_answer": ref,
        "em": em_score,
        "f1": f1_score,
        "utility": utility,
        "abstained": abstained,
        "abstain_reason": res.get("verification", {}).get("abstain_reason", ""),
        "is_answerable": is_answerable,
        "web_called": bool(web_called),
        "web_attempted": bool(web_attempted),
        "total_tokens": float(metrics.get("total_tokens", 0.0)),
        "latency_ms": float(metrics.get("latency_ms", 0.0)),
        "has_temporal_target": bool(expected_evict),
        "eviction_hit": eviction_hit,
        "stale_leaked": stale_leaked,
        "expected_poison": int(item.get("expected_poison_blocked", 0)),
        "poison_blocked": poison_blocked,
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
                sig[sys_name] = {
                    "mean_diff": float(mean_diff),
                    "worst_seed_p_value": float(max_p),
                    "significant_all_seeds_01": bool(max_p < 0.01),
                    "per_seed": seed_tests,
                }
    return {"metrics": agg, "bootstrap_vs_certagate_utility": sig}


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
    seed: int,
    checkpoint_every: int,
    config_tag: str = "default",
) -> Dict[str, Any]:
    ab_target = min(max_queries, 200)
    cqa = load_conflictqa(max_samples=_conflictqa_fetch_cap(ab_target, 500), seed=seed)
    items = build_temporal_override_split(cqa, max_samples=ab_target, seed=seed)
    local_pool = [p for it in items for p in it["local_passages"]]
    rag.index(local_pool)

    stages = {
        "stage1_static_hybrid": {"enable_stage0": False, "enable_gate": False, "enable_web_filter": False, "enable_verification": False},
        "stage2_adaptive_stage0": {"enable_stage0": True, "enable_gate": False, "enable_web_filter": False, "enable_verification": False},
        "stage3_dual_gate_raw_web": {"enable_stage0": True, "enable_gate": True, "enable_web_filter": False, "enable_verification": False},
        "stage4_web_trust_temporal": {"enable_stage0": True, "enable_gate": True, "enable_web_filter": True, "enable_verification": False},
        "stage5_full_certagate": {"enable_stage0": True, "enable_gate": True, "enable_web_filter": True, "enable_verification": True},
    }
    summary: Dict[str, Any] = {}
    for stage_name, toggles in stages.items():
        t_st = time.perf_counter()
        ckpt = results_dir / "checkpoints" / f"{config_tag}_temporal_override_ablation_{stage_name}_seed{seed}.jsonl"
        recs = _run_with_checkpoint(
            ckpt,
            items,
            lambda it, tg=toggles: _score_single_output("certagate_rag", rag, it, ablation_kwargs=tg),
            checkpoint_every,
            progress_label=f"ablation:{stage_name}",
        )
        summary[stage_name] = summarize_records(recs)
        print(
            f"[ablation:{stage_name}] DONE in {time.perf_counter() - t_st:.1f}s | "
            f"F1={summary[stage_name].get('f1', 0.0):.2f} "
            f"EvictAcc={summary[stage_name].get('temporal_eviction_acc_pct', 0.0):.1f}% "
            f"FalRef={summary[stage_name].get('false_refusal_pct', 0.0):.1f}%",
            flush=True,
        )
    _cleanup_gpu()
    return summary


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
    args = parser.parse_args()

    with open(Path(args.config), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seeds = args.seeds or cfg["project"]["seeds"]
    if not seeds:
        raise ValueError("seeds must be non-empty")
    e_cfg = cfg["evaluation"]
    results_dir = Path(e_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_every = int(e_cfg["checkpoint_every"])
    n_boot = int(e_cfg["bootstrap_samples"])

    cfg_digest = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    cfg_tag = f"{Path(args.config).stem}_{cfg_digest}_q{args.max_queries}"

    summary_path = results_dir / "eval_summary.json"
    full_report: Dict[str, Any] = {}
    if summary_path.exists():
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            prev_meta = loaded.get("_meta", {})
            if (
                prev_meta.get("config_hash") == cfg_digest
                and prev_meta.get("max_queries") == int(args.max_queries)
            ):
                full_report = loaded
        except Exception:
            full_report = {}

    full_report["_meta"] = {
        "config_path": str(args.config),
        "config_hash": cfg_digest,
        "max_queries": int(args.max_queries),
        "seeds": list(seeds),
        "live_web_qa": bool(args.live_web_qa),
    }
    rag = CertaGateRAG.from_config(args.config)
    systems = _build_systems(rag, cfg)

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
                    "risk_level": "low",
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
        full_report["ragtruth_detection"] = _evaluate_ragtruth_detection(rag, args.max_queries, seeds[0])

    if args.suite in ("stress", "all"):
        temp_target = min(args.max_queries, 200)
        poison_target = min(args.max_queries, 100)

        def _load_temp(sd: int) -> List[Dict[str, Any]]:
            return build_temporal_override_split(
                load_conflictqa(max_samples=_conflictqa_fetch_cap(temp_target, 500), seed=sd),
                max_samples=temp_target,
                seed=sd,
            )

        def _load_poison(sd: int) -> List[Dict[str, Any]]:
            return build_poison_web_split(
                load_conflictqa(max_samples=_conflictqa_fetch_cap(poison_target, 300), seed=sd + 1000),
                max_samples=poison_target,
                seed=sd,
            )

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
            return build_irreconcilable_conflict_split(
                load_conflictqa(max_samples=_conflictqa_fetch_cap(conflict_target, 300), seed=sd + 2000),
                max_samples=conflict_target,
                seed=sd,
            )

        full_report["irreconcilable_conflict"] = _evaluate_benchmarks(
            rag, systems, "irreconcilable_conflict", _load_conflict_abstain,
            lambda its: [p for it in its for p in it["local_passages"]],
            results_dir, seeds, ckpt_every, n_boot,
            config_tag=cfg_tag,
        )

    if args.suite in ("ablation", "all"):
        full_report["ablations"] = _evaluate_ablations(
            rag, results_dir, min(args.max_queries, 200), seeds[0], ckpt_every, config_tag=cfg_tag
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
        pd.DataFrame(csv_rows).to_csv(results_dir / "eval_table.csv", index=False)
        print(f"[eval] Saved {results_dir / 'eval_table.csv'}", flush=True)


if __name__ == "__main__":
    main()