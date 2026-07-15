"""Aggregate prediction jsonls into a metrics table + per-failure-mode counts.

Examples:
  python scripts/analyze_results.py --runs results/predictions/*.jsonl
  python scripts/analyze_results.py --runs 'results/predictions/doubao-seed-2-0-lite-260428.*.jsonl' \
      --out results/metrics/doubao-seed-2-0-lite-260428.json
  python scripts/analyze_results.py --runs 'preds/qwen3.5-4b-local.*.jsonl' \
      --csv results/metrics/leaderboard.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.leaderboard import (  # noqa: E402
    append_summary_csv,
    summarize_paths,
    summary_to_csv_row,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True,
                   help="prediction jsonl glob(s)")
    p.add_argument("--out", default=None,
                   help="optional path to write the summary JSON")
    p.add_argument("--csv", default=None,
                   help="optional leaderboard CSV (one row per model)")
    p.add_argument("--split", default="",
                   help="split tag stored in CSV rows (e.g. evogui_bench)")
    p.add_argument("--max-image-side", type=int, default=512)
    p.add_argument("--cache", action="store_true",
                   help="mark cache=true in CSV metadata")
    args = p.parse_args()

    paths: list[str] = []
    for pat in args.runs:
        paths.extend(glob.glob(pat))
    paths = sorted(set(paths))
    if not paths:
        log.error("No prediction files matched.")
        return 1

    summary = summarize_paths(paths)

    # Pretty-print headline numbers.
    print(f"{'model':30s} {'order_acc':>10s} {'act_top1':>10s} "
          f"{'tran_acc':>10s} {'fw_iw_gap':>10s}")
    for model, s in summary.items():
        ord_a = s.get("ordering", {}).get("exact_accuracy", float("nan"))
        act_a = s.get("action_prediction", {}).get("top1", float("nan"))
        trn_a = s.get("transition", {}).get("accuracy", float("nan"))
        gap = s.get("forward_inverse_gap", float("nan"))
        print(f"{model:30s} {ord_a:10.3f} {act_a:10.3f} {trn_a:10.3f} {gap:10.3f}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2))
        log.info("Wrote summary to %s", out)

    if args.csv:
        csv_path = Path(args.csv)
        for model, s in summary.items():
            row = summary_to_csv_row(
                model,
                args.split,
                args.max_image_side,
                args.cache,
                s,
            )
            append_summary_csv(csv_path, row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
