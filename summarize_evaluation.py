"""
Summarize Evaluation CSVs the way the paper reports results.

For each inference CSV:
  1. Smooth BSS and CNN CST with a 400 ms Hanning window
  2. Fit y = alpha * x (no intercept), y = smoothed BSS, x = smoothed CNN
  3. Compute R and nRMSE between BSS and the alpha-mapped CNN drive

Then average by intensity (dataset A) and by muscle (dataset B).

Run:
  python summarize_evaluation.py
"""

from __future__ import annotations

import argparse
import os
import re
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from decoder_trainer_tools import smooth_cst_hanning_convolve
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))  # folder that holds this script


def save_metric_figure(summary: pd.DataFrame, group_col: str, title: str, out_path: str):
    """Bar plots of mean ± std for R and nRMSE, paper Fig. 6 / 7 style."""
    groups = summary[group_col].astype(str).tolist()
    x = np.arange(len(groups))
    width = 0.55

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, metric in zip(axes, ["R", "nRMSE"]):
        means = summary[f"{metric}_mean"].to_numpy(dtype=float)
        stds = summary[f"{metric}_std"].to_numpy(dtype=float)

        # For R, clip the displayed upper whisker at 1 so mean+std cannot
        # draw above the valid correlation range and get cut by the frame.
        if metric == "R":
            err_low = stds
            err_high = np.minimum(stds, np.maximum(0.0, 1.0 - means))
            yerr = np.vstack([err_low, err_high])
            low = float(np.nanmin(means - err_low))
            high = float(np.nanmax(means + err_high))
        else:
            yerr = stds
            low = float(np.nanmin(means - stds))
            high = float(np.nanmax(means + stds))

        ax.bar(x, means, width, yerr=yerr, capsize=4, color="#4C72B0", edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_ylabel(metric)
        ax.set_xlabel(group_col)
        ax.set_title(metric)

        span = max(high - low, 1e-3)
        pad = 0.12 * span
        y0 = low - pad
        y1 = high + pad
        if metric == "nRMSE":
            y0 = max(0.0, y0)
        if metric == "R":
            y1 = max(y1, 1.0)
        ax.set_ylim(y0, y1)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


NAME_RE = re.compile(
    r"CNN-(?P<model>\d+)_N-\d+_R-(?P<fold>\d+)_F-(?P<run>\d+)_"
    r"T-(?P<dataset>[AB])_D-(?P<session>\d+)_S-(?P<subject>\d+)_"
    r"I-(?P<intensity>\d+)_M-(?P<muscle>[A-Za-z]+)_SG-(?P<seg>\d+)\.csv$"
)


def paper_metrics(cst_bss: np.ndarray, cst_cnn: np.ndarray, hws=400, fs=2048, ss=20):
    y, _ = smooth_cst_hanning_convolve(cst_bss, hws, fs, ss, "same")
    x, _ = smooth_cst_hanning_convolve(cst_cnn, hws, fs, ss, "same")
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()

    denom = float(np.dot(x, x))
    alpha = float(np.dot(x, y) / denom) if denom > 0 else np.nan
    y_hat = alpha * x

    r = float(np.corrcoef(y, y_hat)[0, 1]) if np.std(y) > 0 and np.std(y_hat) > 0 else np.nan
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    y_range = float(np.max(y) - np.min(y))
    nrmse = rmse / y_range if y_range > 0 else np.nan
    return alpha, r, rmse, nrmse


def parse_name(fname: str):
    m = NAME_RE.match(fname)
    if m is None:
        return None
    d = m.groupdict()
    return {
        "model_type": int(d["model"]),
        "loocv_fold": int(d["fold"]),
        "run": int(d["run"]),
        "dataset": d["dataset"],
        "session": int(d["session"]),
        "subject": int(d["subject"]),
        "intensity": int(d["intensity"]),
        "muscle": d["muscle"],
        "segment": int(d["seg"]),
        "file": fname,
    }


def main(args):
    csv_files = sorted(glob(os.path.join(args.inference_csv_dir, "*.csv")))
    rows = []
    skipped = 0
    for path in csv_files:
        meta = parse_name(os.path.basename(path))
        if meta is None:
            skipped += 1
            continue
        df = pd.read_csv(path)
        alpha, r, rmse, nrmse = paper_metrics(
            df["CST_BSS"].to_numpy(),
            df["CST_CNN"].to_numpy(),
        )
        meta.update({"alpha": alpha, "R": r, "RMSE": rmse, "nRMSE": nrmse})
        rows.append(meta)

    if not rows:
        raise RuntimeError(f"No parseable CSVs found in {args.inference_csv_dir}")

    os.makedirs(args.output_dir, exist_ok=True)
    per_file = pd.DataFrame(rows)
    per_file_path = os.path.join(args.output_dir, "evaluation_metrics_per_file.csv")
    per_file.to_csv(per_file_path, index=False)

    def flatten_grouped(df, key):
        summary = df.groupby(key)[["R", "nRMSE", "alpha"]].agg(["mean", "std"])
        summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
        return summary.reset_index()

    # Cross-intensity (A): mean over subjects, segments, folds, runs
    a = per_file[per_file["dataset"] == "A"]
    a_summary = flatten_grouped(a, "intensity")
    a_path = os.path.join(args.output_dir, "evaluation_summary_cross_intensity.csv")
    a_summary.to_csv(a_path, index=False)

    # Cross-muscle (B)
    b = per_file[per_file["dataset"] == "B"]
    b_summary = flatten_grouped(b, "muscle")
    b_path = os.path.join(args.output_dir, "evaluation_summary_cross_muscle.csv")
    b_summary.to_csv(b_path, index=False)

    fig_a = os.path.join(args.output_dir, "fig_cross_intensity_R_nRMSE.png")
    fig_b = os.path.join(args.output_dir, "fig_cross_muscle_R_nRMSE.png")
    save_metric_figure(
        a_summary,
        "intensity",
        f"Cross-intensity generalizability ({args.label})",
        fig_a,
    )
    save_metric_figure(
        b_summary,
        "muscle",
        f"Cross-muscle generalizability ({args.label})",
        fig_b,
    )

    print(f"Parsed {len(per_file)} CSVs (skipped {skipped})")
    print(f"Wrote {per_file_path}")
    print("\nCross-intensity (dataset A):")
    print(a_summary.to_string(index=False))
    print(f"\nWrote {a_path}")
    print(f"Wrote {fig_a}")
    print("\nCross-muscle (dataset B):")
    print(b_summary.to_string(index=False))
    print(f"\nWrote {b_path}")
    print(f"Wrote {fig_b}")


if __name__ == "__main__":
    root = PROJECT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inference_csv_dir",
        type=str,
        default=os.path.join(root, "results", "Inference", "results", "eval_1d"),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(root, "results", "Inference", "summary", "eval_1d"),
    )
    parser.add_argument("--label", type=str, default="1D CNN")
    main(parser.parse_args())
