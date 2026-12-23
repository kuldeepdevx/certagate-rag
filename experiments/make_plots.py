from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _metric_mean_std(entry: Any) -> Tuple[float, float]:
    """Support both flat floats and {'mean': x, 'std': s} dicts seamlessly."""
    if isinstance(entry, dict):
        return float(entry.get("mean", 0.0)), float(entry.get("std", 0.0))
    if entry is None:
        return 0.0, 0.0
    return float(entry), 0.0


def plot_correct_refusal_wrong(
    metrics_map: Dict[str, Dict[str, Any]],
    out_dir: Path,
    dataset_label: str = "Temporal Override",
    stem: str = "fig_correct_refusal_wrong",
) -> None:
    if not metrics_map:
        return
    systems = list(metrics_map.keys())
    correct = [_metric_mean_std(metrics_map[s].get("correct_pct", 0.0))[0] for s in systems]
    refusal = [_metric_mean_std(metrics_map[s].get("valid_refusal_pct", 0.0))[0] for s in systems]
    wrong = [_metric_mean_std(metrics_map[s].get("wrong_pct", 0.0))[0] for s in systems]
    false_refusal = [
        max(
            0.0,
            min(
                _metric_mean_std(metrics_map[s].get("false_refusal_pct", 0.0))[0],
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
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage of Queries (%)")
    ax.set_title(f"{dataset_label}: Outcome Breakdown")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, out_dir, stem)


def plot_pareto_cost_vs_accuracy(
    metrics_map: Dict[str, Dict[str, Any]],
    out_dir: Path,
    dataset_label: str = "HotpotQA",
) -> None:
    if not metrics_map:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    points = []
    for sys_name, stats in metrics_map.items():
        tokens, _ = _metric_mean_std(stats.get("avg_tokens", 0.0))
        f1, _ = _metric_mean_std(stats.get("f1", 0.0))
        is_ours = sys_name == "certagate_rag"
        ax.scatter(
            tokens,
            f1,
            s=160 if is_ours else 72,
            marker="*" if is_ours else "o",
            color="#d62728" if is_ours else "#1f77b4",
            zorder=5 if is_ours else 3,
        )
        points.append((sys_name, tokens, f1))

    if points:
        xs = [p[1] for p in points]
        ys = [p[2] for p in points]
        x_span = max(1.0, max(xs) - min(xs))
        y_span = max(1.0, max(ys) - min(ys))
        ax.set_xlim(min(xs) - 0.18 * x_span, max(xs) + 0.18 * x_span)
        ax.set_ylim(min(ys) - 0.16 * y_span, max(ys) + 0.16 * y_span)

        # Deterministic staggered offsets to eliminate overlapping cluster labels
        offsets_cycle = [
            (8, 8), (8, -14), (-8, 12), (-8, -16), (12, 0), (-12, 2), (8, 22), (-10, -24),
        ]
        right_offsets_top = [(-8, -10), (-14, -24), (-8, 8), (-14, 20)]
        right_offsets_mid = [(-8, 10), (-8, -12), (-14, 22), (-14, -24)]
        # Sort by (x, y) and group close neighbors
        sorted_pts = sorted(points, key=lambda p: (p[1], p[2]))
        placed_idx = 0
        right_idx = 0
        for i, (sys_name, tx, ty) in enumerate(sorted_pts):
            is_right_edge = tx >= max(xs) - 0.08 * x_span
            if is_right_edge:
                pool = right_offsets_top if ty >= max(ys) - 0.08 * y_span else right_offsets_mid
                ox, oy = pool[right_idx % len(pool)]
                ha = "right"
                right_idx += 1
            else:
                ox, oy = offsets_cycle[placed_idx % len(offsets_cycle)]
                ha = "left" if ox >= 0 else "right"
                placed_idx += 1
            ax.annotate(
                sys_name,
                (tx, ty),
                xytext=(ox, oy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.8,
                fontweight="bold" if sys_name == "certagate_rag" else "normal",
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6, alpha=0.6),
            )

    ax.set_xlabel("Avg Tokens / Query (Lower = Cheaper)")
    ax.set_ylabel("Answer Token F1 (%)")
    ax.set_title(f"{dataset_label}: Cost vs. Accuracy Pareto Frontier")
    ax.grid(True, alpha=0.25)
    _save_fig(fig, out_dir, "fig_pareto_cost_vs_f1")


def plot_ablation_progression(
    ablation_map: Dict[str, Dict[str, Any]],
    out_dir: Path,
    stem: str = "fig_ablation_progression",
    title: str = "Ablation Study",
) -> None:
    if not ablation_map:
        return
    # Handle nested multi-suite ablation format: report["ablations"][suite]["metrics"][variant]
    first_val = next(iter(ablation_map.values()))
    if isinstance(first_val, dict) and "metrics" in first_val and isinstance(first_val["metrics"], dict):
        for ds_name, block in ablation_map.items():
            metrics = block.get("metrics", {})
            if metrics:
                plot_ablation_progression(
                    metrics,
                    out_dir,
                    stem=f"fig_ablation_{ds_name}",
                    title=f"Leave-One-Out Ablation ({ds_name})",
                )
        return

    stages = list(ablation_map.keys())
    f1_vals = [_metric_mean_std(ablation_map[s].get("f1", 0.0)) for s in stages]
    ev_vals = [_metric_mean_std(ablation_map[s].get("temporal_eviction_acc_pct", 0.0)) for s in stages]
    f1_means, f1_stds = [v[0] for v in f1_vals], [v[1] for v in f1_vals]
    ev_means, ev_stds = [v[0] for v in ev_vals], [v[1] for v in ev_vals]

    x = np.arange(len(stages))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar(
        x - width / 2,
        f1_means,
        width,
        yerr=f1_stds if any(s > 0 for s in f1_stds) else None,
        capsize=3,
        label="Answer F1 (%)",
        color="#1f77b4",
    )
    ax.bar(
        x + width / 2,
        ev_means,
        width,
        yerr=ev_stds if any(s > 0 for s in ev_stds) else None,
        capsize=3,
        label="Temporal Eviction Acc (%)",
        color="#ff7f0e",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(stages, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Score (%)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, out_dir, stem)


def plot_risk_coverage(
    rc_curves: Dict[str, Dict[str, Any]],
    out_dir: Path,
) -> None:
    if not rc_curves:
        return
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    plotted = False
    for label, rc in rc_curves.items():
        cov = rc.get("coverages") or []
        risk = rc.get("risks") or []
        if not cov or not risk:
            continue
        aurc = float(rc.get("aurc", 0.0))
        ax.plot(cov, risk, lw=2.0, label=f"{label} (AURC={aurc:.3f})")
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk (1 - Utility)")
    ax.set_title("CertaGate-RAG: Risk-Coverage Curve")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    _save_fig(fig, out_dir, "fig_risk_coverage")


def generate_plots(summary_path: str = "results/eval_summary.json", out_dir: str = "results/figures") -> None:
    with open(Path(summary_path), "r", encoding="utf-8") as f:
        report: Dict[str, Any] = json.load(f)

    out_path = Path(out_dir)
    if "temporal_override" in report and "metrics" in report["temporal_override"]:
        plot_correct_refusal_wrong(
            report["temporal_override"]["metrics"], out_path, "Temporal Override", stem="fig_correct_refusal_wrong"
        )
    elif "hotpotqa" in report and "metrics" in report["hotpotqa"]:
        plot_correct_refusal_wrong(
            report["hotpotqa"]["metrics"], out_path, "HotpotQA", stem="fig_correct_refusal_wrong"
        )

    for key, label in (
        ("temporal_override", "Temporal Override"),
        ("poison_web", "Adversarial Poison Web"),
        ("irreconcilable_conflict", "Irreconcilable Conflict"),
    ):
        if key in report and "metrics" in report[key]:
            plot_correct_refusal_wrong(
                report[key]["metrics"], out_path, label, stem=f"fig_outcome_{key}"
            )

    if "hotpotqa" in report and "metrics" in report["hotpotqa"]:
        plot_pareto_cost_vs_accuracy(report["hotpotqa"]["metrics"], out_path, "HotpotQA")
    elif "temporal_override" in report and "metrics" in report["temporal_override"]:
        plot_pareto_cost_vs_accuracy(report["temporal_override"]["metrics"], out_path, "Temporal Override")

    if "ablations" in report and report["ablations"]:
        plot_ablation_progression(report["ablations"], out_path)

    rc_map = {
        ds: report[ds]["risk_coverage"]
        for ds in ("hotpotqa", "temporal_override", "poison_web", "irreconcilable_conflict")
        if ds in report and isinstance(report[ds], dict) and report[ds].get("risk_coverage")
    }
    if rc_map:
        plot_risk_coverage(rc_map, out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate plots from eval_summary.json")
    parser.add_argument("--summary", default="results/eval_summary.json")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()
    generate_plots(args.summary, args.out_dir)
