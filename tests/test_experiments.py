import json
from pathlib import Path
from experiments.make_plots import generate_plots
from experiments.metrics import (
    aggregate_seeds,
    compute_binary_f1,
    compute_em,
    compute_f1,
    compute_ndcg_at_k,
    paired_bootstrap_test,
    summarize_records,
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