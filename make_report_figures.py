"""
Build the figures used in the final report (Final Report/figures/*.pdf, *.png).

Run from anywhere:
    python make_report_figures.py

The script looks for the 1D, 2D and 3D result files. Any model whose files are
missing (for example the 3D CNN while it is still training) is skipped, so the
same script can be re-run once the 3D CNN results are available.

Inputs (relative to the project folder):
    results/LOOCV_v1Model_CNN1D/overall_train_result.csv   (or results/overall_train_result.csv)
    results/LOOCV_v1Model_CNN2D/overall_train_result.csv
    results/LOOCV_v1Model_CNN3D/overall_train_result.csv
    results/summary/eval_{1d,2d,3d}/evaluation_metrics_per_file.csv
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.environ.get("NMI_PROJECT", os.path.dirname(HERE))
RES = os.path.join(PROJECT, "results")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

MODELS = ["RMS", "1D", "2D", "3D"]
COLORS = {"RMS": "#A0A0A0", "1D": "#4C72B0", "2D": "#DD8452", "3D": "#55A868"}
LABELS = {"RMS": "sEMG RMS envelope (baseline)", "1D": "1D CNN (temporal)", "2D": "2D CNN (spatial)", "3D": "3D CNN (spatiotemporal)"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def load_loocv():
    out = {}
    for m in MODELS[1:]:
        p = first_existing(
            os.path.join(RES, f"LOOCV_v1Model_CNN{m}", "overall_train_result.csv"),
            os.path.join(RES, "overall_train_result.csv") if m == "1D" else "",
        )
        if p:
            d = pd.read_csv(p)
            d = d[d["model_type"].astype(str) == m]
            if len(d):
                out[m] = d
    return out


def load_eval():
    out = {}
    p = os.path.join(RES, "summary", "rms_baseline", "rms_baseline_per_segment.csv")
    if os.path.exists(p):
        out["RMS"] = pd.read_csv(p)
    for m in MODELS[1:]:
        p = os.path.join(RES, "summary", f"eval_{m.lower()}", "evaluation_metrics_per_file.csv")
        if os.path.exists(p):
            out[m] = pd.read_csv(p)
    return out


def grouped_bars(ax, groups, data, metric, ylabel):
    """data: {model: DataFrame with column 'group' and metric}"""
    models = [m for m in MODELS if m in data]
    n = len(models)
    width = 0.8 / max(n, 1)
    x = np.arange(len(groups))
    for i, m in enumerate(models):
        d = data[m]
        means = [d.loc[d["group"] == g, metric].mean() for g in groups]
        stds = [d.loc[d["group"] == g, metric].std() for g in groups]
        means, stds = np.array(means), np.array(stds)
        if metric == "R":
            yerr = np.vstack([stds, np.minimum(stds, 1 - means)])
        else:
            yerr = stds
        ax.bar(x + (i - (n - 1) / 2) * width, means, width * 0.92, yerr=yerr,
               capsize=2.5, color=COLORS[m], label=LABELS[m], edgecolor="white", linewidth=0.5,
               error_kw={"elinewidth": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle=":", alpha=0.5)


def fig_cross(ev, dataset, group_col, groups, xlabel, fname, r_ylim):
    data = {}
    for m, d in ev.items():
        d = d[d["dataset"] == dataset].copy()
        d["group"] = d[group_col].astype(str)
        data[m] = d
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    grouped_bars(axes[0], groups, data, "R", "Pearson R")
    axes[0].set_ylim(*r_ylim)
    axes[0].set_xlabel(xlabel)
    axes[0].set_title("(a) Correlation with BSS neural drive")
    grouped_bars(axes[1], groups, data, "nRMSE", "nRMSE")
    axes[1].set_ylim(bottom=0)
    axes[1].set_xlabel(xlabel)
    axes[1].set_title("(b) Normalized RMSE")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(len(l), 4), frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{fname}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_loocv(lo):
    fold_names = ["Fold 1\n(d2-VM)", "Fold 2\n(d2-VL)", "Fold 3\n(d1-VM)", "Fold 4\n(d1-VL)"]
    data = {}
    for m, d in lo.items():
        d = d.copy()
        d["group"] = d["LOOCV_FOLD"].map(dict(zip([1, 2, 3, 4], fold_names)))
        data[m] = d
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    grouped_bars(axes[0], fold_names, data, "test_r", "Pearson R")
    axes[0].set_ylim(0.96, 1.0)
    axes[0].set_title("(a) Test correlation")
    grouped_bars(axes[1], fold_names, data, "test_f1", "F1 score")
    axes[1].set_ylim(0.5, 0.9)
    axes[1].set_title("(b) Spike-count F1")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(len(l), 4), frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_loocv_per_fold.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_tables(lo, ev):
    print("\n=== LOOCV held-out test sets (mean +/- SD over files x runs) ===")
    for m, d in lo.items():
        s = d[["test_r", "test_nrmse", "test_f1", "test_accuracy"]].agg(["mean", "std"])
        print(m, "  ".join(f"{c}={s.loc['mean', c]:.3f}+/-{s.loc['std', c]:.3f}" for c in s.columns), f"(n={len(d)})")
    print("\n=== Cross-dataset evaluation ===")
    for m, d in ev.items():
        for (ds, key), g in d.groupby(["dataset", np.where(d["dataset"] == "A", d["intensity"].astype(str), d["muscle"])]):
            print(m, ds, key, f"R={g.R.mean():.3f}+/-{g.R.std():.3f}", f"nRMSE={g.nRMSE.mean():.3f}+/-{g.nRMSE.std():.3f}", f"n={len(g)}")


if __name__ == "__main__":
    lo = load_loocv()
    ev = load_eval()
    print("LOOCV models found:", list(lo), " evaluation models found:", list(ev))
    if not lo or not ev:
        sys.exit("No result files found. Set NMI_PROJECT to the project folder.")
    fig_loocv(lo)
    fig_cross(ev, "A", "intensity", ["10", "30", "50"], "Contraction intensity (% MVC)",
              "fig_cross_intensity", (0.90, 1.0))
    fig_cross(ev, "B", "muscle", ["GM", "GL", "SOL"], "Muscle", "fig_cross_muscle", (0.80, 1.0))
    print_tables(lo, ev)
    print("Figures written to", OUT)
