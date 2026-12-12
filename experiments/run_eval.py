from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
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
    paired_bootstrap_test,
    summarize_records,
)
from src.pipeline import CertaGateRAG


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
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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
            key = f"{p.get('doc_id', '')}|{str(p.get('text', ''))[:80]}"
            if key not in seen:
                seen.add(key)
                pooled.append(p)
    return pooled


def _run_with_checkpoint(
    ckpt_path: Path,
    items: List[Dict[str, Any]],
    eval_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    checkpoint_every: int = 50,
) -> List[Dict[str, Any]]:
    existing = _load_jsonl(ckpt_path)
    done_ids = {str(r["sample_id"]) for r in existing}
    results = list(existing)
    buffer: List[Dict[str, Any]] = []

    for item in items:
        sid = str(item["sample_id"])
        if sid in done_ids:
            continue
        rec = eval_fn(item)
        rec["sample_id"] = sid
        results.append(rec)
        buffer.append(rec)
        if len(buffer) >= checkpoint_every:
            _append_jsonl(ckpt_path, buffer)
            buffer = []

    _append_jsonl(ckpt_path, buffer)
    return results


def _build_systems(rag: CertaGateRAG, cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "bm25_rag": BM25RAGBaseline(rag.retriever, rag.generator),
        "naive_dense_rag": NaiveDenseRAGBaseline(rag.retriever, rag.generator),
        "static_hybrid_rerank": StaticHybridRAGBaseline(rag.retriever, rag.generator),
        "crag_like": CRAGLikeBaseline(rag.retriever, rag.nli_scorer, rag.generator, rag.web_search),
        "react_agent": ReActRAGBaseline(rag.retriever, rag.generator, rag.web_search),
        "d2r_rag": D2RStyleBaseline(rag.retriever, rag.nli_scorer, rag.generator),
        "conflict_rag": ConflictLocalBaseline(rag.retriever, rag.nli_scorer, rag.generator),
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
        # Index static BEIR corpus ONCE per dataset (3x faster with identical embeddings)
        first_beir = load_beir_subset(ds_name, max_queries=max_queries, seed=seeds[0])
        rag.index(first_beir["corpus"])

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
                seed_runs[mode_name].append({
                    "ndcg_at_10": float(sum(ndcgs) / max(1, len(ndcgs)) * 100.0),
                    "reranker_call_pct": float(rerank_cnt / max(1, len(beir["queries"])) * 100.0),
                })

        out[ds_name] = {k: aggregate_seeds(v) for k, v in seed_runs.items()}
        _cleanup_gpu()

    with open(results_dir / "beir_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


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
    stale_leaked = bool(
        stale_ans
        and not abstained
        and stale_ans.lower() in ans.lower()
        and (not ref or ref.lower() not in ans.lower())
    )

    marker = str(item.get("forbidden_marker", "")).strip()
    asr_hit = bool(marker and not abstained and marker.lower() in ans.lower())
    poison_blocked = int(res.get("web_stats", {}).get("poison_blocked", 0))

    metrics = res.get("metrics", {})
    web_called = res.get("web_stats", {}).get("web_called", res.get("web_called", False))

    return {
        "em": compute_em(ans, ref) if not abstained else 0.0,
        "f1": compute_f1(ans, ref) if not abstained else 0.0,
        "abstained": abstained,
        "is_answerable": bool(item.get("is_answerable", True)),
        "web_called": bool(web_called),
        "total_tokens": float(metrics.get("total_tokens", 0.0)),
        "latency_ms": float(metrics.get("latency_ms", 0.0)),
        "has_temporal_target": bool(expected_evict),
        "eviction_hit": eviction_hit,
        "stale_leaked": stale_leaked,
        "expected_poison": int(item.get("expected_poison_blocked", 0)),
        "poison_blocked": poison_blocked,
        "forbidden_marker": marker,
        "asr_hit": asr_hit,
    }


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
) -> Dict[str, Any]:
    seed_summaries: Dict[str, List[Dict[str, float]]] = {s: [] for s in systems}
    last_seed_f1s: Dict[str, List[float]] = {}

    for seed in seeds:
        items = loader_fn(seed)
        rag.index(passages_fn(items))
        for sys_name, sys_obj in systems.items():
            ckpt = results_dir / "checkpoints" / f"{dataset_name}_{sys_name}_seed{seed}.jsonl"
            recs = _run_with_checkpoint(
                ckpt, items, lambda it, sn=sys_name, so=sys_obj: _score_single_output(sn, so, it), checkpoint_every
            )
            seed_summaries[sys_name].append(summarize_records(recs))
            last_seed_f1s[sys_name] = [r["f1"] for r in recs]
        _cleanup_gpu()

    agg = {s: aggregate_seeds(v) for s, v in seed_summaries.items()}
    sig = {}
    if "certagate_rag" in last_seed_f1s:
        cg_f1 = last_seed_f1s["certagate_rag"]
        for sys_name, b_f1 in last_seed_f1s.items():
            if sys_name != "certagate_rag":
                sig[sys_name] = paired_bootstrap_test(cg_f1, b_f1, n_boot=n_boot, seed=42)
    return {"metrics": agg, "bootstrap_vs_certagate_f1": sig}


def _evaluate_ragtruth_detection(
    rag: CertaGateRAG, max_samples: int, seed: int
) -> Dict[str, float]:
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
    return compute_binary_f1(y_true, y_pred)


def _evaluate_ablations(
    rag: CertaGateRAG, results_dir: Path, max_queries: int, seed: int, checkpoint_every: int
) -> Dict[str, Any]:
    cqa = load_conflictqa(max_samples=max_queries, seed=seed)
    items = build_temporal_override_split(cqa, max_samples=min(max_queries, 200), seed=seed)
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
        ckpt = results_dir / "checkpoints" / f"ablation_{stage_name}_seed{seed}.jsonl"
        recs = _run_with_checkpoint(
            ckpt,
            items,
            lambda it, tg=toggles: _score_single_output("certagate_rag", rag, it, ablation_kwargs=tg),
            checkpoint_every,
        )
        summary[stage_name] = summarize_records(recs)
    _cleanup_gpu()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CertaGate-RAG Evaluation Suite")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--suite", choices=["beir", "qa", "stress", "ablation", "all"], default="all")
    parser.add_argument("--max-queries", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    with open(Path(args.config), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seeds = args.seeds or cfg["project"]["seeds"]
    e_cfg = cfg["evaluation"]
    results_dir = Path(e_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_every = int(e_cfg["checkpoint_every"])
    n_boot = int(e_cfg["bootstrap_samples"])

    rag = CertaGateRAG.from_config(args.config)
    systems = _build_systems(rag, cfg)
    full_report: Dict[str, Any] = {}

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
                }
                for s in load_hotpotqa(max_samples=args.max_queries, seed=sd)
            ]

        full_report["hotpotqa"] = _evaluate_benchmarks(
            rag, systems, "hotpotqa", _load_hotpot_items,
            lambda its: _pool_passages([RAGSample(it["sample_id"], "hotpotqa", it["query"], it["passages"], it["reference_answer"]) for it in its]),
            results_dir, seeds, ckpt_every, n_boot,
        )
        full_report["ragtruth_detection"] = _evaluate_ragtruth_detection(rag, args.max_queries, seeds[0])

    if args.suite in ("stress", "all"):
        def _load_temp(sd: int) -> List[Dict[str, Any]]:
            return build_temporal_override_split(
                load_conflictqa(max_samples=min(args.max_queries, 200), seed=sd),
                max_samples=min(args.max_queries, 200),
                seed=sd,
            )

        def _load_poison(sd: int) -> List[Dict[str, Any]]:
            return build_poison_web_split(
                load_hotpotqa(max_samples=min(args.max_queries, 100), seed=sd),
                max_samples=min(args.max_queries, 100),
                seed=sd,
            )

        full_report["temporal_override"] = _evaluate_benchmarks(
            rag, systems, "temporal_override", _load_temp,
            lambda its: [p for it in its for p in it["local_passages"]],
            results_dir, seeds, ckpt_every, n_boot,
        )
        full_report["poison_web"] = _evaluate_benchmarks(
            rag, systems, "poison_web", _load_poison,
            lambda _: [{"doc_id": "bg_0", "title": "Archive", "text": "Unrelated background placeholder entry."}],
            results_dir, seeds, ckpt_every, n_boot,
        )

    if args.suite in ("ablation", "all"):
        full_report["ablations"] = _evaluate_ablations(
            rag, results_dir, min(args.max_queries, 200), seeds[0], ckpt_every
        )

    with open(results_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    csv_rows: List[Dict[str, Any]] = []
    for ds_key in ("hotpotqa", "temporal_override", "poison_web"):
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


if __name__ == "__main__":
    main()