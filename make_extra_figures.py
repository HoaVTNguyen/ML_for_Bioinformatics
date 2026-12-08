"""
Extra report figures.

  fig_accuracy_vs_cost : accuracy (R, nRMSE) on the 117 evaluation segments vs
                         multiply-accumulate operations per window, for the RMS
                         baseline and the 1D, 2D and 3D CNNs.
  fig_mu_vs_accuracy   : number of BSS-identified motor units vs R per segment,
                         for the CNNs and the RMS baseline, coloured by muscle.

Run from anywhere:
    python make_extra_figures.py
The 3D CNN is included automatically once
results/summary/eval_3d/evaluation_metrics_per_file.csv exists.
Outputs go to Final Report/figures/ (PDF and PNG).
"""

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.environ.get("NMI_PROJECT", os.path.dirname(HERE))
RES = os.path.join(PROJECT, "results")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

KEY = ["dataset", "subject", "intensity", "muscle", "segment"]
COLORS = {"RMS": "#A0A0A0", "1D": "#4C72B0", "2D": "#DD8452", "3D": "#55A868"}
LABELS = {"RMS": "sEMG RMS envelope", "1D": "1D CNN", "2D": "2D CNN", "3D": "3D CNN"}
MUSCLE_COLORS = {"GM": "#4C72B0", "GL": "#C44E52", "SOL": "#8172B3"}
BATCH_IN_SUMMARY = 64          # torchinfo summaries were made with a batch of 64 windows
RMS_MACS = 40 * 64             # one multiply-accumulate per sample for the RMS of a 40 x 64 window
N_BOOT = 5000
RNG = np.random.default_rng(42)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def macs_per_window(model):
    """Read total mult-adds from the torchinfo summary and divide by the summary batch size."""
    p = os.path.join(RES, f"LOOCV_v1Model_CNN{model}", f"model_{model.lower()}cnn_summary.txt")
    if not os.path.exists(p):
        return None
    txt = open(p, encoding="utf-8", errors="ignore").read()
    m = re.search(r"Total mult-adds \(Units\.(\w+)\):\s*([\d.,]+)", txt)
    if not m:
        return None
    scale = {"MEGABYTES": 1e6, "GIGABYTES": 1e9, "KILOBYTES": 1e3, "TERABYTES": 1e12}[m.group(1)]
    return float(m.group(2).replace(",", "")) * scale / BATCH_IN_SUMMARY


def load_segments():
    """Per-segment R and nRMSE. CNN values are averaged over the 12 trained models."""
    seg = {}
    rms = pd.read_csv(os.path.join(RES, "summary", "rms_baseline", "rms_baseline_per_segment.csv"))
    seg["RMS"] = rms[KEY + ["R", "nRMSE", "MUs_cnt"]]
    mus = rms[KEY + ["MUs_cnt"]]
    for m in ["1D", "2D", "3D"]:
        p = os.path.join(RES, "summary", f"eval_{m.lower()}", "evaluation_metrics_per_file.csv")
        if os.path.exists(p):
            e = pd.read_csv(p).groupby(KEY)[["R", "nRMSE"]].mean().reset_index()
            seg[m] = e.merge(mus, on=KEY)
    return seg


def boot_ci(x):
    x = np.asarray(x)
    means = RNG.choice(x, (N_BOOT, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def fig_accuracy_vs_cost(seg):
    rows = []
    for m, d in seg.items():
        macs = RMS_MACS if m == "RMS" else macs_per_window(m)
        if macs is None:
            continue
        for metric in ["R", "nRMSE"]:
            lo, hi = boot_ci(d[metric])
            rows.append(dict(model=m, macs=macs, metric=metric, mean=d[metric].mean(), lo=lo, hi=hi))
    t = pd.DataFrame(rows)

    # sized for one journal column (about 3.4 in wide)
    offs = {"RMS": (5, -2), "1D": (-14, 4), "2D": (5, 4), "3D": (6, -2)}
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.55))
    for ax, metric, ylab, title in [(axes[0], "R", "Pearson R", "(a) Correlation"),
                                    (axes[1], "nRMSE", "nRMSE", "(b) Normalized RMSE")]:
        d = t[t.metric == metric].sort_values("macs")
        ax.plot(d.macs, d["mean"], color="0.75", lw=0.8, zorder=1)
        for _, r in d.iterrows():
            ax.errorbar(r.macs, r["mean"], yerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]],
                        fmt="o", ms=3.5, color=COLORS[r.model], capsize=2, elinewidth=0.9, zorder=2)
            ax.annotate(r.model, (r.macs, r["mean"]), textcoords="offset points", xytext=offs.get(r.model, (5, 4)), fontsize=6.5)
        ax.set_xscale("log")
        ax.set_xticks([1e4, 1e6, 1e8])
        ax.set_xlabel("MACs per window", fontsize=7)
        ax.set_ylabel(ylab, fontsize=7)
        ax.set_title(title, fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.margins(x=0.28, y=0.18)
        ax.grid(True, which="major", linestyle=":", alpha=0.5)
    fig.tight_layout(w_pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_accuracy_vs_cost.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nAccuracy vs cost (mean and 95% bootstrap CI over segments):")
    print(t.round(4).to_string(index=False))


def fig_mu_vs_accuracy(seg):
    models = [m for m in ["1D", "2D", "3D", "RMS"] if m in seg]
    fig, axes = plt.subplots(1, len(models), figsize=(1.9 * len(models) + 0.4, 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    print("\nMotor-unit count vs R (Spearman, per segment):")
    for ax, m in zip(axes, models):
        d = seg[m]
        for mus, c in MUSCLE_COLORS.items():
            dd = d[d.muscle == mus]
            marker = "o"
            ax.scatter(dd.MUs_cnt, dd.R, s=14, color=c, alpha=0.75, edgecolors="none", marker=marker, label=mus)
        rho, p = spearmanr(d.MUs_cnt, d.R)
        ax.set_title(f"{LABELS[m]}\n$\\rho$ = {rho:.2f}, n = {len(d)}")
        ax.set_xlabel("Identified motor units")
        ax.grid(True, linestyle=":", alpha=0.5)
        print(f"  {m:4s} rho = {rho:.3f}  P = {p:.2g}  n = {len(d)}")
    axes[0].set_ylabel("Pearson R")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08), title=None)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_mu_vs_accuracy.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    seg = load_segments()
    print("Methods found:", list(seg))
    fig_accuracy_vs_cost(seg)
    fig_mu_vs_accuracy(seg)
    print("\nFigures written to", OUT)
