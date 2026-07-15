"""Leaderboard CSV helpers (one row per model)."""
from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.eval.analysis import failure_distribution, tag_records
from src.eval.metrics import summarize
from src.utils import read_jsonl

log = logging.getLogger(__name__)

CSV_COLUMNS = [
    "model",
    "split",
    "max_image_side",
    "cache",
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


def _pct(x: float | None) -> str:
    if x is None:
        return ""
    return f"{100.0 * x:.2f}"


def summary_to_csv_row(
    model: str,
    split: str,
    max_image_side: int,
    cache: bool,
    summary: dict[str, Any],
) -> dict[str, str]:
    ord_s = summary.get("ordering", {})
    act_s = summary.get("action_prediction", {})
    trn_s = summary.get("transition", {})
    by_neg = trn_s.get("by_neg_kind", {})
    long_skip = by_neg.get("long_skip")
    return {
        "model": model,
        "split": split,
        "max_image_side": str(max_image_side),
        "cache": str(cache),
        "n_total": str(summary.get("n_total", "")),
        "ordering_n": str(ord_s.get("n", "")),
        "ordering_exact": _pct(ord_s.get("exact_accuracy")),
        "ordering_kendall": _pct(ord_s.get("mean_kendall_tau")),
        "action_n": str(act_s.get("n", "")),
        "action_joint": _pct(act_s.get("joint_top1")),
        "action_top1": _pct(act_s.get("top1")),
        "transition_n": str(trn_s.get("n", "")),
        "transition_acc": _pct(trn_s.get("accuracy")),
        "transition_long_skip": _pct(long_skip),
        "forward_inverse_gap": _pct(summary.get("forward_inverse_gap")),
    }


def summarize_paths(paths: list[str | Path]) -> dict[str, dict]:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for path in paths:
        recs = read_jsonl(str(path))
        if not recs:
            continue
        model = recs[0].get("model") or Path(path).stem.split(".")[0]
        by_model[model].extend(recs)

    summary: dict[str, dict] = {}
    for model, recs in by_model.items():
        tagged = tag_records(recs)
        s = summarize(tagged)
        s["failure_distribution"] = failure_distribution(tagged)
        summary[model] = s
    return summary


def append_summary_csv(
    csv_path: Path,
    row: dict[str, str],
    *,
    overwrite_model: bool = True,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    if csv_path.exists():
        with csv_path.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                for r in reader:
                    if overwrite_model and r.get("model") == row["model"]:
                        if (
                            r.get("split") == row["split"]
                            and r.get("max_image_side") == row["max_image_side"]
                            and r.get("cache") == row["cache"]
                        ):
                            continue
                    rows.append(r)
    rows.append(row)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    log.info("Wrote CSV row for %s -> %s", row["model"], csv_path)
