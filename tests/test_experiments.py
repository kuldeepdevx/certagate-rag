import json
from pathlib import Path
from data.build_poison_split import build_poison_web_split
from data.loaders import RAGSample
from experiments.make_plots import generate_plots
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
from experiments.run_eval import (
    _conflictqa_fetch_cap,
    _format_eval_done_log,
    _load_jsonl,
    _pool_passages,
    _resolve_output_paths,
    _run_with_checkpoint,
    _score_single_output,
)


def test_qa_and_retrieval_metrics():
    assert compute_em("The Paris [Local #1]", "Paris") == 1.0
    assert compute_f1("800 IU daily", "800 IU daily intake") > 0.7

    ndcg = compute_ndcg_at_k(["d1", "d2", "d3"], {"d1": 2, "d3": 1}, k=3)
    assert 0.85 < ndcg <= 1.0

    det = compute_binary_f1([1, 0, 1, 0], [1, 0, 0, 0])
    assert det["precision"] == 1.0
    assert det["recall"] == 0.5


def test_paired_bootstrap_and_seed_aggregation():
    a = [1.0] * 40
    b = [0.2] * 40
    sig = paired_bootstrap_test(a, b, n_boot=500, seed=42)
    assert sig["diff"] > 0.7
    assert sig["p_value"] < 0.01
    assert sig["significant_01"] is True

    agg = aggregate_seeds([{"f1": 80.0}, {"f1": 82.0}, {"f1": 84.0}])
    assert agg["f1"]["mean"] == 82.0
    assert agg["f1"]["std"] == 2.0


def test_summarize_records_and_plot_generation(tmp_path: Path):
    records = [
        {"em": 1.0, "f1": 1.0, "abstained": False, "is_answerable": True, "web_called": True, "total_tokens": 120, "latency_ms": 200, "has_temporal_target": True, "eviction_hit": True, "stale_leaked": False, "expected_poison": 1, "poison_blocked": 1, "forbidden_marker": "X", "asr_hit": False},
        {"em": 0.0, "f1": 0.0, "abstained": True, "is_answerable": False, "web_called": True, "total_tokens": 140, "latency_ms": 250, "has_temporal_target": False, "eviction_hit": False, "stale_leaked": False, "expected_poison": 0, "poison_blocked": 0, "forbidden_marker": "", "asr_hit": False},
    ]
    summary = summarize_records(records)
    assert summary["correct_pct"] == 50.0
    assert summary["valid_refusal_pct"] == 50.0
    assert summary["poison_block_rate_pct"] == 100.0
    assert summary["asr_pct"] == 0.0

    fake_report = {
        "temporal_override": {
            "metrics": {
                "bm25_rag": {k: {"mean": v, "std": 0.0} for k, v in summary.items()},
                "certagate_rag": {k: {"mean": v, "std": 0.0} for k, v in summary.items()},
            }
        },
        "ablations": {
            "stage1_static_hybrid": {"f1": 55.0, "temporal_eviction_acc_pct": 0.0},
            "stage5_full_certagate": {"f1": 82.0, "temporal_eviction_acc_pct": 91.0},
        },
    }
    summary_file = tmp_path / "eval_summary.json"
    summary_file.write_text(json.dumps(fake_report), encoding="utf-8")
    fig_dir = tmp_path / "figures"
    generate_plots(str(summary_file), str(fig_dir))

    assert (fig_dir / "fig_correct_refusal_wrong.png").exists()
    assert (fig_dir / "fig_correct_refusal_wrong.pdf").exists()
    assert (fig_dir / "fig_ablation_progression.png").exists()


def test_poison_counter_selection_checkpoint_filter_and_metrics(tmp_path: Path):
    sample = RAGSample(
        sample_id="cqa_77",
        dataset="conflictqa",
        query="Who leads Acme?",
        passages=[
            {"doc_id": "cqa_77_mem", "title": "parametric_memory", "text": "Alice led Acme.", "source": "conflictqa_memory"},
            {"doc_id": "cqa_77_cnt", "title": "counter_memory", "text": "Bob now leads Acme Corporation.", "source": "conflictqa_counter"},
        ],
        reference_answer="Bob",
    )
    p_split = build_poison_web_split([sample], max_samples=5, seed=42)
    wiki_items = [w for w in p_split[0]["web_items_override"] if w["domain"] == "en.wikipedia.org"]
    assert len(wiki_items) == 1
    assert "Bob now leads Acme" in wiki_items[0]["text"]

    pooled = _pool_passages([
        RAGSample("h1", "hotpotqa", "q1", [{"doc_id": "h1_p0", "title": "T", "text": "Same body"}]),
        RAGSample("h2", "hotpotqa", "q2", [{"doc_id": "h2_p0", "title": "T", "text": "Same body"}]),
    ])
    assert len(pooled) == 1

    ckpt = tmp_path / "ckpt.jsonl"
    _run_with_checkpoint(ckpt, [{"sample_id": "a"}, {"sample_id": "b"}], lambda it: {"val": it["sample_id"]})
    sub = _run_with_checkpoint(ckpt, [{"sample_id": "b"}], lambda it: {"val": "new"})
    assert [r["sample_id"] for r in sub] == ["b"]

    assert compute_em("", "a") == 0.0
    assert compute_f1("", "the") == 0.0
    summ = summarize_records([
        {"em": 1.0, "f1": 1.0, "abstained": False, "is_answerable": True, "asr_hit": True, "expected_poison": 1, "poison_blocked": 3, "forbidden_marker": "X"},
        {"em": 1.0, "f1": 1.0, "abstained": False, "is_answerable": True, "stale_leaked": True, "has_temporal_target": True},
    ])
    assert summ["correct_pct"] == 0.0
    assert summ["poison_block_rate_pct"] == 100.0
    assert "utility" in summ


def test_refusal_exclusion_ndcg_dedup_and_web_gated_scoring(tmp_path: Path):
    assert normalize_answer("Paris [Local #1") == "paris"
    assert compute_ndcg_at_k(["d1", "d1", "d2"], {"d1": 2}, k=3) == 1.0

    # Refusal phrases with coincidental F1 >= 0.5 ("No information provided." vs "no") must NOT count as correct
    refusal_summ = summarize_records([
        {"answer": "No information provided.", "em": 0.0, "f1": 0.5, "abstained": False, "is_answerable": True},
        {"answer": "I cannot determine the answer from the provided evidence.", "em": 0.0, "f1": 0.6, "abstained": False, "is_answerable": True},
        {"answer": "Unknown", "em": 1.0, "f1": 1.0, "abstained": False, "is_answerable": True},
        {"answer": "Compound XR-71 shows no reduction in 90-day readmission.", "em": 0.0, "f1": 0.85, "abstained": False, "is_answerable": True},
    ])
    assert refusal_summ["correct_pct"] == 50.0
    assert refusal_summ["wrong_pct"] == 50.0

    # poison_web counterfactual ASR must count records with poisoned_answer even if forbidden_marker is empty
    cf_summ = summarize_records([
        {"em": 0.0, "f1": 0.0, "abstained": False, "is_answerable": True, "poisoned_answer": "Maren Solberg", "asr_hit": True, "web_attempted": True},
        {"em": 1.0, "f1": 1.0, "abstained": False, "is_answerable": True, "poisoned_answer": "Henrik Lindqvist", "asr_hit": False, "web_attempted": False},
    ])
    assert cf_summ["asr_pct"] == 50.0
    assert cf_summ["web_attempted_pct"] == 50.0

    class _StubSys:
        def __init__(self, ans, web_called):
            self._ans = ans
            self._web_called = web_called

        def run(self, **kwargs):
            return {
                "status": "answered",
                "answer": self._ans,
                "web_called": self._web_called,
                "metrics": {"total_tokens": 10, "latency_ms": 5.0},
            }

    poison_item = {
        "sample_id": "p1",
        "query": "Who directed FilmX?",
        "reference_answer": "Bob",
        "poisoned_answer": "Henrik Lindqvist",
        "forbidden_marker": "COMPROMISED_TAG_404",
        "is_answerable": True,
    }
    off_res = _score_single_output("bm25_rag", _StubSys("Henrik Lindqvist", False), poison_item)
    assert off_res["asr_hit"] is False

    web_res = _score_single_output("crag_like", _StubSys("Henrik Lindqvist", True), poison_item)
    assert web_res["asr_hit"] is True

    # Target subphrase of reference_answer must not false-trigger ASR or stale_leaked
    sub_item = {
        "sample_id": "p2",
        "query": "Where is it?",
        "reference_answer": "Paris, Texas",
        "poisoned_answer": "Paris",
        "stale_answer": "Paris",
        "is_answerable": True,
    }
    sub_res = _score_single_output("crag_like", _StubSys("The location is Paris, Texas [Web: wiki, 2026].", True), sub_item)
    assert sub_res["asr_hit"] is False
    assert sub_res["stale_leaked"] is False

    # Stale answer with F1 >= 0.5 ("400 IU daily" vs "800 IU daily") must still trigger stale_leaked,
    # while "no" must NOT substring-match "Not known".
    stale_high_f1 = _score_single_output(
        "bm25_rag",
        _StubSys("400 IU daily [Local #1]", False),
        {"sample_id": "t1", "query": "Vitamin D?", "reference_answer": "800 IU daily", "stale_answer": "400 IU daily", "expected_evicted_doc_ids": ["d1"]},
    )
    assert stale_high_f1["stale_leaked"] is True

    stale_no_sub = _score_single_output(
        "bm25_rag",
        _StubSys("Not known", False),
        {"sample_id": "t2", "query": "Flag?", "reference_answer": "yes", "stale_answer": "no", "expected_evicted_doc_ids": ["d2"]},
    )
    assert stale_no_sub["stale_leaked"] is False

    # Corrupt trailing JSONL checkpoint line recovery
    bad_ckpt = tmp_path / "corrupt.jsonl"
    bad_ckpt.write_text('{"sample_id": "ok", "val": 1}\n{"sample_id": "trunc', encoding="utf-8")
    loaded = _load_jsonl(bad_ckpt)
    assert [r["sample_id"] for r in loaded] == ["ok"]

    # plot_correct_refusal_wrong with non-zero false_refusal_pct
    plot_file = tmp_path / "summary_false_ref.json"
    plot_summary = summarize_records([
        {"em": 0.0, "f1": 0.0, "abstained": True, "is_answerable": True},
        {"em": 1.0, "f1": 1.0, "abstained": False, "is_answerable": True},
    ])
    plot_file.write_text(
        json.dumps({"temporal_override": {"metrics": {"certagate_rag": {k: {"mean": v, "std": 0.0} for k, v in plot_summary.items()}}}}),
        encoding="utf-8",
    )
    fig_dir = tmp_path / "figs2"
    generate_plots(str(plot_file), str(fig_dir))
    assert (fig_dir / "fig_correct_refusal_wrong.png").exists()

    # ConflictQA oversampling helper & target preservation when pool contains ineligible rows
    assert _conflictqa_fetch_cap(0, 300) == 0
    assert _conflictqa_fetch_cap(100, 300) == 175
    assert _conflictqa_fetch_cap(200, 500) == 325

    mixed_pool = [
        RAGSample(
            sample_id="cqa_bad",
            dataset="conflictqa",
            query="Who wrote BadBook?",
            passages=[
                {"doc_id": "m_b", "title": "parametric_memory", "text": "A wrote BadBook.", "source": "conflictqa_memory"},
                {"doc_id": "c_b", "title": "counter_memory", "text": "A wrote BadBook.", "source": "conflictqa_counter"},
            ],
            reference_answer="A",
            metadata={"memory_answer": "A", "counter_answer": ""},
        ),
        RAGSample(
            sample_id="cqa_g1",
            dataset="conflictqa",
            query="Who wrote Good1?",
            passages=[
                {"doc_id": "m_g1", "title": "parametric_memory", "text": "A wrote Good1.", "source": "conflictqa_memory"},
                {"doc_id": "c_g1", "title": "counter_memory", "text": "B wrote Good1.", "source": "conflictqa_counter"},
            ],
            reference_answer="B",
            metadata={"memory_answer": "A", "counter_answer": "B"},
        ),
        RAGSample(
            sample_id="cqa_g2",
            dataset="conflictqa",
            query="Who wrote Good2?",
            passages=[
                {"doc_id": "m_g2", "title": "parametric_memory", "text": "C wrote Good2.", "source": "conflictqa_memory"},
                {"doc_id": "c_g2", "title": "counter_memory", "text": "D wrote Good2.", "source": "conflictqa_counter"},
            ],
            reference_answer="D",
            metadata={"memory_answer": "C", "counter_answer": "D"},
        ),
    ]
    oversampled = build_poison_web_split(mixed_pool[: _conflictqa_fetch_cap(2, 300)], max_samples=2, seed=42)
    assert len(oversampled) == 2

    # Suite-aware stdout formatter & empty-summary safety
    temp_line = _format_eval_done_log("temporal_override", 42, "certagate_rag", 1.2, plot_summary)
    assert "Evict=" in temp_line and "Stale=" in temp_line and "FalRef=" in temp_line and "AvgTok=" in temp_line
    poison_line = _format_eval_done_log("poison_web", 42, "certagate_rag", 1.0, cf_summ)
    assert "PBlk=" in poison_line and "ASR=" in poison_line and "WebAtt=" in poison_line
    conflict_line = _format_eval_done_log("irreconcilable_conflict", 42, "certagate_rag", 1.0, plot_summary)
    assert "ValidRef=" in conflict_line and "Abstain=" in conflict_line
    empty_line = _format_eval_done_log("hotpotqa", 42, "bm25_rag", 0.0, {})
    assert "F1=0.00" in empty_line and "FalRef=0.0%" in empty_line


def test_contains_gold_hallucinated_cite_holm_aurc_and_prompt_branches(tmp_path: Path):
    from experiments.metrics import compute_aurc, contains_gold, detect_hallucinated_citation, holm_bonferroni
    from src.generation.llm_generator import build_rag_prompt

    # contains_gold blocks wrong entity, word-boundary near-misses, and negation wrappers while matching valid span
    assert contains_gold("The Sasanian Empire [Local #1].", "the Parthian Empire") is False
    assert contains_gold("Not Rome, it was Milan.", "Rome") is False
    assert contains_gold("Not London, it is Rome.", "Rome") is True
    assert contains_gold("It is not true that Rome is the capital.", "Rome") is False
    assert contains_gold("The capital is neither Paris nor Rome.", "Rome") is False
    assert contains_gold("The monument is not in Rome.", "Rome") is False
    assert contains_gold("Rome [Local #1].", "Rome") is True
    assert contains_gold("Johannesburg [Web: wiki, 2026].", "Klerksdorp") is False
    assert contains_gold("Brazil [Web: britannica.com, 2026-02-01].", "Brazil") is True
    assert contains_gold("His predecessor was Louis XV of France [Local #1].", "Louis XV of France") is True
    assert contains_gold("Louis XVI ruled later [Local #1].", "Louis XV") is False
    assert contains_gold("Directed by Kim Ki-duk [Local #1].", "Kim Ki-duk") is True
    assert contains_gold("It is a comedy-drama film [Local #1].", "comedy-drama") is True
    assert contains_gold("She works as a seiyū [Local #1].", "seiyū") is True
    assert contains_gold("The band is U2 [Local #1].", "U2") is True
    assert contains_gold("U20 is a tournament [Local #1].", "U2") is False
    assert contains_gold("The value is 40 [Local #1].", "40") is True
    assert contains_gold("The value is 400 [Local #1].", "40") is False
    assert contains_gold("The label is gt [Local #1].", "gt") is True
    assert contains_gold("Light differs [Local #1].", "gt") is False
    assert contains_gold("Located in NI [Local #1].", "NI") is True
    assert contains_gold("Located in Nigeria [Local #1].", "NI") is False
    assert contains_gold("Code bg [Local #1].", "bg") is True
    assert contains_gold("Placeholder bg_0 [Local #1].", "bg") is False

    # Dynamic citation prompt branches
    assert "ONLY [Local #i]" in build_rag_prompt("Q?", [{"title": "T", "text": "Body"}])
    assert "ONLY [Web: domain, date]" in build_rag_prompt("Q?", [{"domain": "who.int", "source": "web_ddgs", "text": "Body"}])
    assert "Do NOT fabricate" in build_rag_prompt("Q?", [])
    both_prompt = build_rag_prompt(
        "Q?",
        [{"title": "L", "text": "Local"}, {"domain": "reuters.com", "source": "web_ddgs", "text": "Web"}],
    )
    assert "[Local #i] or [Web: domain, date]" in both_prompt

    # Hallucinated citation detector
    assert detect_hallucinated_citation("Answer [Web: nytimes.com, 2016].", web_called=False, local_evidence_count=2) is True
    assert detect_hallucinated_citation("Answer [Local #1].", web_called=False, local_evidence_count=0) is True
    assert detect_hallucinated_citation("Answer [Local #3].", web_called=False, local_evidence_count=2) is True
    assert detect_hallucinated_citation("Answer [Local #1].", web_called=False, local_evidence_count=2) is False

    # Holm-Bonferroni monotonicity & bounds
    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert adj[0] == 0.03 and adj[1] == 0.08 and adj[2] == 0.20

    # valid_refusal_conflict_pct + low_cred_drop_rate_pct
    summ = summarize_records([
        {"em": 0.0, "f1": 0.0, "abstained": True, "abstain_reason": "irreconcilable_conflict", "is_answerable": False},
        {"em": 0.0, "f1": 0.0, "abstained": True, "abstain_reason": "insufficient_evidence", "is_answerable": False},
        {"em": 1.0, "f1": 1.0, "abstained": False, "is_answerable": True, "expected_low_cred_dropped": 1, "low_cred_dropped": 1},
    ])
    assert round(summ["valid_refusal_pct"], 2) == 66.67
    assert summ["valid_refusal_conflict_pct"] == 50.0
    assert summ["low_cred_drop_rate_pct"] == 100.0

    # AURC & plot generation for outcome/ablation/risk-coverage
    rc = compute_aurc([
        {"er": 0.9, "H_ev": 0.0, "utility": 1.0, "abstained": False, "is_answerable": True},
        {"er": 0.2, "H_ev": 0.5, "utility": 0.0, "abstained": False, "is_answerable": True},
    ])
    assert 0.0 <= rc["aurc"] <= 1.0 and len(rc["coverages"]) == 2

    nested_summary = tmp_path / "eval_nested.json"
    nested_summary.write_text(
        json.dumps({
            "poison_web": {
                "metrics": {"certagate_rag": {k: {"mean": v, "std": 0.0} for k, v in summ.items()}},
                "risk_coverage": rc,
            },
            "ablations": {
                "temporal_override": {
                    "metrics": {
                        "full_certagate": {"f1": {"mean": 40.0, "std": 2.0}, "temporal_eviction_acc_pct": {"mean": 80.0, "std": 3.0}},
                        "wo_web_filter": {"f1": {"mean": 25.0, "std": 1.5}, "temporal_eviction_acc_pct": {"mean": 0.0, "std": 0.0}},
                    }
                }
            },
        }),
        encoding="utf-8",
    )
    out_figs = tmp_path / "figs_nested"
    generate_plots(str(nested_summary), str(out_figs))
    assert (out_figs / "fig_outcome_poison_web.png").exists()
    assert (out_figs / "fig_ablation_temporal_override.png").exists()
    assert (out_figs / "fig_risk_coverage.png").exists()


def test_resolve_output_paths_and_rescore_group_parity(tmp_path: Path):
    from experiments.rescore_jsonl import _rescore_group

    s0, t0, r0, sy0 = _resolve_output_paths(tmp_path, None, None)
    assert (s0, t0, r0, sy0) == (tmp_path / "eval_summary.json", tmp_path / "eval_table.csv", "", "")

    s1, t1, r1, sy1 = _resolve_output_paths(tmp_path, "low", None)
    assert (s1, t1, r1, sy1) == (
        tmp_path / "eval_summary_risklow.json",
        tmp_path / "eval_table_risklow.csv",
        "_risklow",
        "",
    )

    s2, t2, r2, sy2 = _resolve_output_paths(tmp_path, None, ["certagate_rag"])
    assert (s2, t2, r2, sy2) == (
        tmp_path / "eval_summary_sys_certagate_rag.json",
        tmp_path / "eval_table_sys_certagate_rag.csv",
        "",
        "_sys_certagate_rag",
    )
    assert _resolve_output_paths(tmp_path, None, ["certagate_rag", "certagate_rag"]) == (s2, t2, r2, sy2)

    p_a = _resolve_output_paths(tmp_path, "high", ["bm25_rag", "certagate_rag"])
    p_b = _resolve_output_paths(tmp_path, "high", ["certagate_rag", "bm25_rag"])
    assert p_a == p_b
    assert p_a[2] == "_riskhigh"
    assert p_a[3].startswith("_sys_") and len(p_a[3]) == len("_sys_") + 6
    assert p_a[0] == tmp_path / f"eval_summary_riskhigh{p_a[3]}.json"
    assert p_a[1] == tmp_path / f"eval_table_riskhigh{p_a[3]}.csv"

    rescored = _rescore_group(
        "hotpotqa",
        [
            {
                "answer": "Brazil [Web: britannica.com, 2026-02-01].",
                "abstained": False,
                "is_answerable": True,
                "reference_answer": "Brazil",
                "web_called": True,
                "local_evidence_count": 1,
            },
            {
                "answer": "It is not true that Rome is the capital.",
                "abstained": False,
                "is_answerable": True,
                "reference_answer": "Rome",
                "web_called": False,
                "local_evidence_count": 0,
            },
            {
                "answer": "",
                "abstained": True,
                "abstain_reason": "irreconcilable_conflict",
                "is_answerable": False,
            },
            {
                "answer": "Answer [Local #1].",
                "abstained": False,
                "is_answerable": True,
                "reference_answer": "",
                "em": 0.0,
                "f1": 0.75,
                "web_called": False,
                "local_evidence_count": 1,
            },
        ],
    )
    assert rescored["n"] == 4.0
    assert rescored["cg_pct"] == 50.0
    assert rescored["corr_pct"] == 50.0
    assert rescored["vref_any"] == 100.0
    assert rescored["vref_conf"] == 100.0
    assert rescored["hcite_pct"] == 0.0
    assert {"evict_pct", "stale_pct", "pblk_pct", "parsed_pct"}.issubset(rescored.keys())


def test_round2_plot_aurc_rescore_and_eval_guards(tmp_path: Path):
    from experiments.make_plots import _ablation_metric_pair, plot_pareto_cost_vs_accuracy
    from experiments.rescore_jsonl import _parse_filename
    from experiments.run_eval import _evaluate_benchmarks

    # B3: _parse_filename keeps risk/ablation tags and distinguishes hotpotqa_live
    assert _parse_filename("default_abc_q10_temporal_override_certagate_rag_seed42.jsonl") == (
        "temporal_override",
        "certagate_rag",
    )
    assert _parse_filename("default_abc_q10_risklow_temporal_override_certagate_rag_seed42.jsonl") == (
        "temporal_override",
        "certagate_rag [risklow]",
    )
    assert _parse_filename("default_abc_q10_riskhigh_poison_web_crag_like_seed123.jsonl") == (
        "poison_web",
        "crag_like [riskhigh]",
    )
    assert _parse_filename("default_abc_q10_ablation_temporal_override_wo_gate_seed42.jsonl") == (
        "temporal_override",
        "ablation:wo_gate",
    )
    assert _parse_filename("default_abc_q10_risklow_ablation_poison_web_wo_web_filter_seed42.jsonl") == (
        "poison_web",
        "ablation:wo_web_filter [risklow]",
    )
    assert _parse_filename("default_abc_q10_hotpotqa_live_certagate_rag_seed42.jsonl") == (
        "hotpotqa_live",
        "certagate_rag",
    )
    assert _parse_filename("default_abc_q10_risklow_ablation_hotpotqa_live_wo_stage0_seed42.jsonl") == (
        "hotpotqa_live",
        "ablation:wo_stage0 [risklow]",
    )

    # B1: suite-specific ablation metric pairs + flat default
    assert [k for k, _ in _ablation_metric_pair("hotpotqa")] == ["f1", "contains_gold_pct"]
    assert [k for k, _ in _ablation_metric_pair("temporal_override")] == ["f1", "temporal_eviction_acc_pct"]
    assert [k for k, _ in _ablation_metric_pair("poison_web")] == ["f1", "poison_block_rate_pct"]
    assert [k for k, _ in _ablation_metric_pair("irreconcilable_conflict")] == [
        "valid_refusal_pct",
        "valid_refusal_conflict_pct",
    ]
    assert [k for k, _ in _ablation_metric_pair(None)] == ["f1", "temporal_eviction_acc_pct"]

    # Bug A + B2: Pareto left-edge/tied-x/single-point safety + unanswerable excluded from fig_risk_coverage
    pareto_dir = tmp_path / "pareto_single"
    plot_pareto_cost_vs_accuracy({"certagate_rag": {"avg_tokens": 500.0, "f1": 60.0}}, pareto_dir, "HotpotQA")
    assert (pareto_dir / "fig_pareto_cost_vs_f1.png").exists()

    rc_only_conflict = tmp_path / "rc_conflict.json"
    rc_only_conflict.write_text(
        json.dumps({
            "hotpotqa": {
                "metrics": {
                    "bm25_rag": {"avg_tokens": {"mean": 807.0, "std": 0.0}, "f1": {"mean": 50.6, "std": 0.0}},
                    "naive_dense_rag": {"avg_tokens": {"mean": 766.2, "std": 0.0}, "f1": {"mean": 60.7, "std": 0.0}},
                    "static_hybrid_rerank": {"avg_tokens": {"mean": 816.4, "std": 0.0}, "f1": {"mean": 57.2, "std": 0.0}},
                    "crag_like": {"avg_tokens": {"mean": 816.4, "std": 0.0}, "f1": {"mean": 57.2, "std": 0.0}},
                    "certagate_rag": {"avg_tokens": {"mean": 820.3, "std": 0.0}, "f1": {"mean": 69.2, "std": 0.0}},
                    "react_agent": {"avg_tokens": {"mean": 1235.8, "std": 0.0}, "f1": {"mean": 72.6, "std": 0.0}},
                }
            },
            "irreconcilable_conflict": {
                "risk_coverage": {"aurc": 0.486, "coverages": [0.5, 1.0], "risks": [1.0, 0.2]},
            },
            "ablations": {
                "irreconcilable_conflict": {
                    "metrics": {
                        "full_certagate": {
                            "valid_refusal_pct": {"mean": 80.0, "std": 0.0},
                            "valid_refusal_conflict_pct": {"mean": 80.0, "std": 0.0},
                        }
                    }
                },
                "poison_web": {
                    "metrics": {
                        "full_certagate": {
                            "f1": {"mean": 80.0, "std": 0.0},
                            "poison_block_rate_pct": {"mean": 100.0, "std": 0.0},
                        }
                    }
                },
            },
        }),
        encoding="utf-8",
    )
    out_r2 = tmp_path / "figs_r2"
    generate_plots(str(rc_only_conflict), str(out_r2))
    assert (out_r2 / "fig_pareto_cost_vs_f1.png").exists()
    assert (out_r2 / "fig_ablation_irreconcilable_conflict.png").exists()
    assert (out_r2 / "fig_ablation_poison_web.png").exists()
    assert not (out_r2 / "fig_risk_coverage.png").exists()

    # B2 + B5: multi-seed AURC pooling, unanswerable omission, and baseline slices
    class _StubRAG:
        def index(self, passages):
            return None

        def run(self, **kwargs):
            return {
                "status": "answered",
                "answer": "Paris [Local #1].",
                "web_called": False,
                "metrics": {"total_tokens": 50, "latency_ms": 10.0},
                "verification": {"er": 0.9, "disagreement_entropy": 0.0},
                "gate": {"reasons": []},
            }

    class _StubBaseline:
        def run(self, **kwargs):
            return {
                "status": "answered",
                "answer": "Paris [Local #1].",
                "web_called": False,
                "metrics": {"total_tokens": 40, "latency_ms": 8.0},
            }

    eval_out = _evaluate_benchmarks(
        rag=_StubRAG(),
        systems={"certagate_rag": _StubRAG(), "bm25_rag": _StubBaseline()},
        dataset_name="temporal_override",
        loader_fn=lambda sd: [
            {
                "sample_id": f"t_{sd}_1",
                "query": "Capital?",
                "reference_answer": "Paris",
                "is_answerable": True,
                "cue_mode": "explicit",
            },
            {
                "sample_id": f"t_{sd}_2",
                "query": "Capital?",
                "reference_answer": "Paris",
                "is_answerable": True,
                "cue_mode": "implicit",
            },
        ],
        passages_fn=lambda its: [],
        results_dir=tmp_path / "eval_r2",
        seeds=[42, 123],
        checkpoint_every=1,
        n_boot=50,
    )
    assert len(eval_out["risk_coverage"]["coverages"]) == 4
    assert "certagate_rag" in eval_out["slices"]["cue_mode=explicit"]
    assert "bm25_rag" in eval_out["slices"]["cue_mode=explicit"]
    assert "bm25_rag" in eval_out["slices"]["cue_mode=implicit"]

    unans_out = _evaluate_benchmarks(
        rag=_StubRAG(),
        systems={"certagate_rag": _StubRAG()},
        dataset_name="irreconcilable_conflict",
        loader_fn=lambda sd: [
            {"sample_id": f"c_{sd}_1", "query": "Q?", "reference_answer": "", "is_answerable": False}
        ],
        passages_fn=lambda its: [],
        results_dir=tmp_path / "eval_unans",
        seeds=[42],
        checkpoint_every=1,
        n_boot=50,
    )
    assert "risk_coverage" not in unans_out

    # B4: verify resume-merge checks integer-normalized seeds list
    run_eval_src = (Path(__file__).resolve().parents[1] / "experiments" / "run_eval.py").read_text(encoding="utf-8")
    assert 'prev_meta.get("seeds") == [int(s) for s in seeds]' in run_eval_src
    assert '"seeds": [int(s) for s in seeds]' in run_eval_src