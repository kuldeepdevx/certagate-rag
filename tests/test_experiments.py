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
from experiments.run_eval import _load_jsonl, _pool_passages, _run_with_checkpoint, _score_single_output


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