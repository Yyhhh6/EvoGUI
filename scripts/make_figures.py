"""Generate the 5 paper figures from a summary JSON or a set of prediction jsonls.

This script is intentionally minimal — Day 11's job is to *freeze* figures, so
each panel is a small, dedicated function we can iterate on independently.

Examples:
  python scripts/make_figures.py --summary results/metrics/leaderboard.json \
      --out paper/figures
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def fig_leaderboard(summary: dict, out_dir: Path) -> None:
    """Fig 2 — grouped bars: x=task, color=model."""
    tasks = ["ordering", "action_prediction", "transition"]
    metric_key = {"ordering": "exact_accuracy", "action_prediction": "top1", "transition": "accuracy"}
    models = sorted(summary.keys())

    fig, ax = plt.subplots(figsize=(7, 3.2))
    width = 0.8 / max(len(models), 1)
    for i, m in enumerate(models):
        ys = [summary[m].get(t, {}).get(metric_key[t], 0.0) for t in tasks]
        xs = [j + i * width for j in range(len(tasks))]
        ax.bar(xs, ys, width=width, label=m)
    ax.set_xticks([j + (len(models) - 1) * width / 2 for j in range(len(tasks))])
    ax.set_xticklabels(["T1 ordering", "T2 action (inv)", "T3 transition (fwd)"])
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_leaderboard.pdf")
    plt.close(fig)


def fig_forward_inverse_gap(summary: dict, out_dir: Path) -> None:
    """Fig 3 — the headline: per-model inverse vs forward + gap label."""
    models = sorted(summary.keys())
    inv = [summary[m].get("action_prediction", {}).get("top1", 0.0) for m in models]
    fwd = [summary[m].get("transition", {}).get("accuracy", 0.0) for m in models]

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ys = list(range(len(models)))
    ax.barh([y - 0.18 for y in ys], inv, height=0.36, label="inverse (T2)")
    ax.barh([y + 0.18 for y in ys], fwd, height=0.36, label="forward (T3)")
    ax.set_yticks(ys)
    ax.set_yticklabels(models)
    ax.set_xlim(0, 1)
    ax.set_xlabel("accuracy")
    for y, (i, f) in enumerate(zip(inv, fwd)):
        gap = i - f
        ax.annotate(f"Δ={gap:+.2f}", xy=(max(i, f) + 0.02, y), va="center", fontsize=8)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_forward_inverse_gap.pdf")
    plt.close(fig)


def fig_long_horizon(summary: dict, out_dir: Path) -> None:
    """Fig 4 — long-horizon degradation curve.

    Expects each model summary to contain `transition.by_skip_distance` =
    {k: acc}. If absent, we skip with a warning (script does not crash).
    """
    have = []
    for m, s in summary.items():
        bsd = s.get("transition", {}).get("by_skip_distance")
        if bsd:
            have.append((m, bsd))
    if not have:
        log.warning("No long-horizon data in summary; skipping fig4.")
        return
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for m, bsd in have:
        ks = sorted(int(k) for k in bsd.keys())
        ys = [bsd[str(k)] if str(k) in bsd else bsd[k] for k in ks]
        ax.plot(ks, ys, marker="o", label=m)
    ax.set_xlabel("skip distance k")
    ax.set_ylabel("transition accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_long_horizon.pdf")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", required=True,
                   help="summary JSON produced by analyze_results.py")
    p.add_argument("--out", default=str(ROOT / "paper" / "figures"))
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads(Path(args.summary).read_text())

    fig_leaderboard(summary, out_dir)
    fig_forward_inverse_gap(summary, out_dir)
    fig_long_horizon(summary, out_dir)

    log.info("Wrote figures to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
