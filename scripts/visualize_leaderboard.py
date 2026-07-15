"""Visualize EvoGUI leaderboard metrics and simple reliability intervals.

Example:
    python scripts/visualize_leaderboard.py \
      --csv results/final/leaderboard.csv
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PCT_METRICS = {
    "ordering_exact": "Ordering exact",
    "action_top1": "Action top-1",
    "transition_acc": "Transition accuracy",
}


def _model_sort_key(model: str) -> tuple:
    m = re.match(r"qwen(?P<family>\d+(?:\.\d+)?)-(?P<size>\d+(?:\.\d+)?)(?P<rest>.*)", model)
    if not m:
        return (99.0, 999.0, model)
    family = float(m.group("family"))
    size = float(m.group("size"))
    rest = m.group("rest")
    # Dense models before MoE/A3B variants at the same nominal size.
    moe = 1 if "a3b" in rest.lower() else 0
    return (family, size, moe, model)


def _read_leaderboard(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["model"].notna() & (df["model"].astype(str).str.len() > 0)].copy()
    numeric_cols = [
        "n_total",
        "ordering_n",
        "ordering_exact",
        "ordering_kendall",
        "action_n",
        "action_joint",
        "action_top1",
        "transition_n",
        "transition_acc",
        "transition_long_skip",
        "forward_inverse_gap",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["_sort"] = df["model"].map(_model_sort_key)
    df = df.sort_values("_sort").drop(columns=["_sort"]).reset_index(drop=True)
    df["composite_mean"] = df[list(PCT_METRICS)].mean(axis=1)
    return df


def _wilson_interval(pct: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if pd.isna(pct) or pd.isna(n) or n <= 0:
        return (math.nan, math.nan)
    p = max(0.0, min(1.0, pct / 100.0))
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (100.0 * (center - half), 100.0 * (center + half))


def _write_reliability_intervals(df: pd.DataFrame, out_dir: Path) -> Path:
    rows: list[dict[str, object]] = []
    metric_to_n = {
        "ordering_exact": "ordering_n",
        "action_top1": "action_n",
        "transition_acc": "transition_n",
    }
    for _, row in df.iterrows():
        for metric, n_col in metric_to_n.items():
            lo, hi = _wilson_interval(row[metric], row[n_col])
            rows.append(
                {
                    "model": row["model"],
                    "metric": metric,
                    "value_pct": row[metric],
                    "n": int(row[n_col]) if not pd.isna(row[n_col]) else "",
                    "ci95_low_pct": lo,
                    "ci95_high_pct": hi,
                    "ci95_half_width_pct": (hi - lo) / 2.0,
                }
            )
    out = out_dir / "leaderboard_reliability_ci.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def _save_metric_bars(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.8))
    x = range(len(df))
    width = 0.24
    offsets = [-width, 0.0, width]
    colors = ["#4C78A8", "#59A14F", "#F28E2B"]
    for offset, (metric, label), color in zip(offsets, PCT_METRICS.items(), colors):
        ax.bar([i + offset for i in x], df[metric], width=width, label=label, color=color)
    ax.set_title("EvoGUI Dev1000 Mix: Core Accuracy Metrics by Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(list(x), df["model"], rotation=30, ha="right")
    ax.set_ylim(0, max(80, float(df[list(PCT_METRICS)].max().max()) + 8))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", ncols=3)
    fig.tight_layout()
    out = out_dir / "leaderboard_core_metrics.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _save_scaling_lines(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.8))
    for metric, label in PCT_METRICS.items():
        ax.plot(df["model"], df[metric], marker="o", linewidth=2, label=label)
    ax.plot(
        df["model"],
        df["composite_mean"],
        marker="s",
        linewidth=2.5,
        linestyle="--",
        label="Mean of three metrics",
    )
    ax.set_title("EvoGUI Dev1000 Mix: Scaling Trend Across Models")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score (%)")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    out = out_dir / "leaderboard_scaling_trend.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _save_reliability_plot(df: pd.DataFrame, out_dir: Path) -> Path:
    metric = "transition_acc"
    n_col = "transition_n"
    lows, highs = zip(*[_wilson_interval(row[metric], row[n_col]) for _, row in df.iterrows()])
    yerr = [
        [value - low for value, low in zip(df[metric], lows)],
        [high - value for value, high in zip(df[metric], highs)],
    ]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.errorbar(
        df["model"],
        df[metric],
        yerr=yerr,
        fmt="o",
        capsize=4,
        linewidth=1.5,
        color="#4C78A8",
    )
    ax.set_title("EvoGUI Dev1000 Mix: Transition Accuracy with Wilson 95% CI")
    ax.set_xlabel("Model")
    ax.set_ylabel("Transition accuracy (%)")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = out_dir / "leaderboard_transition_ci95.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _save_summary_table(df: pd.DataFrame, out_dir: Path) -> Path:
    cols = ["model", *PCT_METRICS.keys(), "composite_mean", "n_total"]
    out = out_dir / "leaderboard_visualization_table.csv"
    df[cols].to_csv(out, index=False)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--csv",
        type=Path,
        default=Path("results/latest/metrics/leaderboard.csv"),
        help="Leaderboard CSV produced by scripts/run_eval.py.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Figure directory. Defaults to <run_dir>/figures.",
    )
    args = p.parse_args()

    csv_path = args.csv.resolve()
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    out_dir = args.out_dir or csv_path.parents[1] / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _read_leaderboard(csv_path)
    outputs = [
        _save_metric_bars(df, out_dir),
        _save_scaling_lines(df, out_dir),
        _save_reliability_plot(df, out_dir),
        _write_reliability_intervals(df, out_dir),
        _save_summary_table(df, out_dir),
    ]
    print("Wrote visualization artifacts:")
    for path in outputs:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
