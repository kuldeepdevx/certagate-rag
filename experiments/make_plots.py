from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_correct_refusal_wrong(
    metrics_map: Dict[str, Dict[str, Dict[str, float]]],
    out_dir: Path,
    dataset_label: str = "Temporal Override",
) -> None:
    systems = list(metrics_map.keys())
    correct = [float(metrics_map[s].get("correct_pct", {}).get("mean", 0.0)) for s in systems]
    refusal = [float(metrics_map[s].get("valid_refusal_pct", {}).get("mean", 0.0)) for s in systems]
    wrong = [float(metrics_map[s].get("wrong_pct", {}).get("mean", 0.0)) for s in systems]
    false_refusal = [
        max(
            0.0,
            min(
                float(metrics_map[s].get("false_refusal_pct", {}).get("mean", 0.0)),
                100.0 - c - r - w,
            ),
        )
        for s, c, r, w in zip(systems, correct, refusal, wrong)
    ]

    x = np.arange(len(systems))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(x, correct, label="Correct (%)", color="#2ca02c")
    ax.bar(x, refusal, bottom=correct, label="Valid Refusal (%)", color="#1f77b4")
    bottom_f = [c + r for c, r in zip(correct, refusal)]
    ax.bar(x, false_refusal, bottom=bottom_f, label="False Refusal (%)", color="#ff7f0e")
    bottom_w = [bf + fr for bf, fr in zip(bottom_f, false_refusal)]
    ax.bar(x, wrong, bottom=bottom_w, label="Wrong / Hallucinated (%)", color="#d62728")

    ax.set_xticks(x)
    ax.set_xticklabels(systems, rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage of Queries (%)")
    ax.set_title(f"{dataset_label}: Outcome Breakdown")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, out_dir, "fig_correct_refusal_wrong")


def plot_pareto_cost_vs_accuracy(
    metrics_map: Dict[str, Dict[str, Dict[str, float]]],
    out_dir: Path,
    dataset_label: str = "HotpotQA",
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for sys_name, stats in metrics_map.items():
        tokens = stats["avg_tokens"]["mean"]
        f1 = stats["f1"]["mean"]
        is_ours = sys_name == "certagate_rag"
        ax.scatter(
            tokens,
            f1,
            s=140 if is_ours else 70,
            marker="*" if is_ours else "o",
            color="#d62728" if is_ours else "#1f77b4",
            zorder=5 if is_ours else 3,
        )
        ax.annotate(sys_name, (tokens, f1), xytext=(5, 4), textcoords="offset points", fontsize=8)

    ax.set_xlabel("Avg Tokens / Query (Lower = Cheaper)")
    ax.set_ylabel("Answer Token F1 (%)")
    ax.set_title(f"{dataset_label}: Cost vs. Accuracy Pareto Frontier")
    ax.grid(True, alpha=0.25)
    _save_fig(fig, out_dir, "fig_pareto_cost_vs_f1")


def plot_ablation_progression(
    ablation_map: Dict[str, Dict[str, float]],
    out_dir: Path,
) -> None:
    stages = list(ablation_map.keys())
    f1s = [ablation_map[s].get("f1", 0.0) for s in stages]
    evict = [ablation_map[s].get("temporal_eviction_acc_pct", 0.0) for s in stages]

    x = np.arange(len(stages))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.bar(x - width / 2, f1s, width, label="Answer F1 (%)", color="#1f77b4")
    ax.bar(x + width / 2, evict, width, label="Temporal Eviction Acc (%)", color="#ff7f0e")

    ax.set_xticks(x)
    ax.set_xticklabels(stages, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Score (%)")
    ax.set_title("5-Stage Progressive Ablation Study")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, out_dir, "fig_ablation_progression")


def generate_plots(summary_path: str = "results/eval_summary.json", out_dir: str = "results/figures") -> None:
    with open(Path(summary_path), "r", encoding="utf-8") as f:
        report: Dict[str, Any] = json.load(f)

    out_path = Path(out_dir)
    if "temporal_override" in report and "metrics" in report["temporal_override"]:
        plot_correct_refusal_wrong(report["temporal_override"]["metrics"], out_path, "Temporal Override")
    elif "hotpotqa" in report and "metrics" in report["hotpotqa"]:
        plot_correct_refusal_wrong(report["hotpotqa"]["metrics"], out_path, "HotpotQA")

    if "hotpotqa" in report and "metrics" in report["hotpotqa"]:
        plot_pareto_cost_vs_accuracy(report["hotpotqa"]["metrics"], out_path, "HotpotQA")
    elif "temporal_override" in report and "metrics" in report["temporal_override"]:
        plot_pareto_cost_vs_accuracy(report["temporal_override"]["metrics"], out_path, "Temporal Override")

    if "ablations" in report and report["ablations"]:
        plot_ablation_progression(report["ablations"], out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate plots from eval_summary.json")
    parser.add_argument("--summary", default="results/eval_summary.json")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()
    generate_plots(args.summary, args.out_dir)