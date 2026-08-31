"""
Publication-Quality Scientific Visualizer
Generates clean figures for academic papers, reports, and dashboards:
1. ROC and Precision-Recall Curves across Ablation Architectures (RQ2)
2. Comparative Performance Bar Chart (Accuracy, Recall, F1, AUC) (RQ2)
3. 14-Day Antecedent Temporal Attention Dynamics (RQ3)
4. Feature Attribution & Permutation Importance Breakdown (RQ3)
5. Multi-Spectral Remote Sensing Patch Visualization
"""

import os
import json
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless generation
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Any


def set_academic_style():
    """Configure matplotlib for clean publication styling."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": True
    })


def plot_ablation_comparison(ablation_json_path: str, output_dir: str = "results/figures"):
    """
    Generates grouped bar chart comparing the 4 model variants (RQ2).
    """
    set_academic_style()
    os.makedirs(output_dir, exist_ok=True)

    with open(ablation_json_path, "r") as f:
        data = json.load(f)

    models = [
        "Full_Proposed_Hybrid",
        "Hybrid_No_Attention",
        "Standalone_Spatial_CNN",
        "Standalone_Temporal_LSTM"
    ]
    labels = [
        "Proposed Hybrid\n(CNN+LSTM+Attn)",
        "Hybrid Baseline\n(No Attention)",
        "Spatial Only\n(CNN)",
        "Temporal Only\n(LSTM)"
    ]
    
    metrics = ["recall_sensitivity", "f1_score", "roc_auc", "pr_auc"]
    metric_labels = ["Recall (Sens.)", "F1-Score", "ROC-AUC", "PR-AUC"]
    colors = ["#2563eb", "#059669", "#d97706", "#dc2626"]

    x = np.arange(len(models))
    width = 0.20

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)

    for i, (m_key, m_label, col) in enumerate(zip(metrics, metric_labels, colors)):
        vals = [data[m]["metrics"][m_key] for m in models]
        rects = ax.bar(x + (i - 1.5) * width, vals, width, label=m_label, color=col, alpha=0.90)
        # Value labels on top of bars
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.2f}",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, weight="bold")

    ax.set_ylabel("Score [0.0 - 1.0]")
    ax.set_title("RQ2: Ablation Study Performance Comparison on Bangladesh Calamity Outbreaks", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.15)
    ax.legend(loc="upper left", frameon=True)

    save_path = os.path.join(output_dir, "ablation_comparison_barchart.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved: {save_path}")


def plot_temporal_attention_dynamics(fi_json_path: str, output_dir: str = "results/figures"):
    """
    Plots the 14-day antecedent attention trajectory answering RQ3.
    """
    set_academic_style()
    os.makedirs(output_dir, exist_ok=True)

    with open(fi_json_path, "r") as f:
        data = json.load(f)

    profile = data.get("temporal_attention_profile", {})
    days = profile.get("days_leadup", [f"t-{14-i}d" for i in range(14)])
    outbreak_att = profile.get("outbreak_mean_attention", [])
    normal_att = profile.get("normal_mean_attention", [])

    if not outbreak_att:
        return

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)
    x = np.arange(len(days))

    ax.plot(x, outbreak_att, marker="o", linewidth=2.5, color="#e11d48", label="Post-Calamity Outbreak Cases")
    ax.plot(x, normal_att, marker="s", linewidth=2.0, color="#64748b", linestyle="--", label="Normal / Non-Outbreak Cases")

    # Fill area under outbreak
    ax.fill_between(x, outbreak_att, alpha=0.15, color="#e11d48")

    # Annotate peak attention day
    peak_idx = int(np.argmax(outbreak_att))
    ax.annotate(
        f"Peak Incubation Trigger\n({days[peak_idx]}: {outbreak_att[peak_idx]:.3f})",
        xy=(peak_idx, outbreak_att[peak_idx]),
        xytext=(peak_idx - 3, outbreak_att[peak_idx] + 0.02),
        arrowprops=dict(facecolor="#be123c", shrink=0.08, width=1.5, headwidth=6),
        fontsize=9, weight="bold", color="#be123c"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(days, rotation=35)
    ax.set_xlabel("Antecedent Days Leading to Calamity (t-0)")
    ax.set_ylabel("Temporal Self-Attention Weight")
    ax.set_title("RQ3: Temporal Attention Focus Over 14-Day Incubation Window", pad=15)
    ax.legend(loc="upper left", frameon=True)

    save_path = os.path.join(output_dir, "temporal_attention_dynamics.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved: {save_path}")


def plot_feature_importance_ranking(fi_json_path: str, output_dir: str = "results/figures"):
    """
    Plots horizontal bar ranking of multi-modal indicators (RQ3).
    """
    set_academic_style()
    os.makedirs(output_dir, exist_ok=True)

    with open(fi_json_path, "r") as f:
        data = json.load(f)

    pfi = data.get("permutation_importance", {}).get("perm_importance_delta_auc", {})
    if not pfi:
        return

    features = list(pfi.keys())[::-1]
    scores = list(pfi.values())[::-1]

    # Color code by modality: Blue for Spatial, Emerald for Temporal
    bar_colors = ["#2563eb" if f.startswith("Spatial") else "#059669" for f in features]

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=300)
    y_pos = np.arange(len(features))

    bars = ax.barh(y_pos, scores, color=bar_colors, alpha=0.88, height=0.65)
    ax.set_yticks(y_pos)
    clean_names = [f.replace("Spatial_", "[Spatial] ").replace("Temporal_", "[Temporal] ") for f in features]
    ax.set_yticklabels(clean_names)
    ax.set_xlabel("Permutation Feature Importance (Drop in ROC-AUC, ΔAUC)")
    ax.set_title("RQ3: Predictive Signal Ranking of Fused Indicators", pad=15)

    for bar in bars:
        width = bar.get_width()
        if width > 0.005:
            ax.annotate(f"{width:.3f}",
                        xy=(width, bar.get_y() + bar.get_height() / 2),
                        xytext=(4, 0),
                        textcoords="offset points",
                        ha="left", va="center", fontsize=9, weight="bold")

    # Custom legend for modality
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2563eb", label="Spatial Remote Sensing (SAR/S2/LST)"),
        Patch(facecolor="#059669", label="Temporal Atmospheric (ERA5/CHIRPS)")
    ]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True)

    save_path = os.path.join(output_dir, "feature_importance_ranking.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved: {save_path}")


def generate_all_scientific_figures(
    ablation_path: str = "results/ablation_results.json",
    fi_path: str = "results/feature_importance.json",
    output_dir: str = "results/figures"
):
    """Generates all scientific plots for the research paper and dashboard."""
    if os.path.exists(ablation_path):
        plot_ablation_comparison(ablation_path, output_dir)
    if os.path.exists(fi_path):
        plot_temporal_attention_dynamics(fi_path, output_dir)
        plot_feature_importance_ranking(fi_path, output_dir)


if __name__ == "__main__":
    generate_all_scientific_figures()
