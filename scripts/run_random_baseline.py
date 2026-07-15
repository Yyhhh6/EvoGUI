"""Generate random baseline predictions and aggregate three-seed metrics.

The baseline mirrors the task label spaces:
  * ordering: uniformly random permutation of k screenshots
  * action_prediction: uniformly random action from each instance's options
  * transition: uniformly random candidate index

For value-required action cases, the predicted value is sampled uniformly from
the split's observed value vocabulary. This keeps the baseline random while
using the same label space as the benchmark.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.leaderboard import (  # noqa: E402
    CSV_COLUMNS,
    summarize_paths,
    summary_to_csv_row,
)

DATA_ROOT = ROOT / "data"
RESULTS_ROOT = ROOT / "results"
TASKS = ("ordering", "action_prediction", "transition")


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _task_paths(data_root: Path, split: str) -> dict[str, Path]:
    return {
        "ordering": data_root / "tasks" / "ordering" / f"{split}.jsonl",
        "action_prediction": data_root / "tasks" / "action_prediction" / f"{split}.jsonl",
        "transition": data_root / "tasks" / "transition" / f"{split}.pairwise.jsonl",
    }


def _value_pool(action_records: list[dict[str, Any]]) -> list[str]:
    values = sorted({
        str(rec.get("gold_value", "")).strip()
        for rec in action_records
        if rec.get("value_required") and str(rec.get("gold_value", "")).strip()
    })
    return values or [""]


def _ordering_predictions(
    records: list[dict[str, Any]], *, model: str, rng: random.Random
) -> list[dict[str, Any]]:
    out = []
    for inst in records:
        pred = list(range(int(inst["k"])))
        rng.shuffle(pred)
        out.append({
            "task_id": inst["task_id"],
            "task": "ordering",
            "model": model,
            "pred": pred,
            "gold": inst["true_order"],
            "k": inst["k"],
            "raw_text": json.dumps({"order": [x + 1 for x in pred]}),
            "tokens_in": 0,
            "tokens_out": 0,
        })
    return out


def _action_predictions(
    records: list[dict[str, Any]],
    *,
    model: str,
    rng: random.Random,
    values: list[str],
) -> list[dict[str, Any]]:
    out = []
    for inst in records:
        options = list(inst.get("options") or ["click", "type", "select"])
        pred_action = rng.choice(options)
        pred_value = rng.choice(values) if inst.get("value_required") else ""
        out.append({
            "task_id": inst["task_id"],
            "task": "action_prediction",
            "model": model,
            "pred": pred_action,
            "gold": inst.get("gold_action") or inst.get("action"),
            "pred_value": pred_value,
            "gold_value": inst.get("gold_value"),
            "value_required": bool(inst.get("value_required", False)),
            "confidence": 1.0 / max(len(options), 1),
            "history_len": 0,
            "raw_text": json.dumps({"action": pred_action, "value": pred_value}),
            "tokens_in": 0,
            "tokens_out": 0,
        })
    return out


def _transition_predictions(
    records: list[dict[str, Any]], *, model: str, rng: random.Random
) -> list[dict[str, Any]]:
    out = []
    for inst in records:
        n_cands = len(inst["candidates"])
        pred = rng.randrange(n_cands)
        out.append({
            "task_id": inst["task_id"],
            "task": "transition",
            "variant": inst.get("variant"),
            "model": model,
            "pred": pred,
            "gold": inst["label"],
            "confidence": 1.0 / max(n_cands, 1),
            "neg_kind": inst.get("neg_kind"),
            "history_len": 0,
            "raw_text": json.dumps({"answer": chr(ord("A") + pred)}),
            "tokens_in": 0,
            "tokens_out": 0,
        })
    return out


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def _aggregate_seed_summaries(
    seed_summaries: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    def metric(path: tuple[str, ...]) -> list[float]:
        vals = []
        for summary in seed_summaries.values():
            cur: Any = summary
            for key in path:
                cur = cur.get(key, {}) if isinstance(cur, dict) else {}
            if isinstance(cur, (int, float)):
                vals.append(float(cur))
        return vals

    metrics = {
        "ordering_exact": ("ordering", "exact_accuracy"),
        "ordering_kendall": ("ordering", "mean_kendall_tau"),
        "action_joint": ("action_prediction", "joint_top1"),
        "action_top1": ("action_prediction", "top1"),
        "transition_acc": ("transition", "accuracy"),
        "transition_long_skip": ("transition", "by_neg_kind", "long_skip"),
        "forward_inverse_gap": ("forward_inverse_gap",),
    }
    out: dict[str, Any] = {
        "seeds": list(seed_summaries.keys()),
        "n_total": next(iter(seed_summaries.values())).get("n_total", 0)
        if seed_summaries else 0,
        "metrics": {},
    }
    for name, path in metrics.items():
        vals = metric(path)
        mean, std = _mean_std(vals)
        out["metrics"][name] = {
            "mean": mean,
            "std": std,
            "values": vals,
        }
    return out


def _mean_csv_row(
    aggregate: dict[str, Any],
    *,
    split: str,
    image_side: int,
    model: str,
) -> dict[str, str]:
    metrics = aggregate["metrics"]

    def pct(name: str) -> str:
        return f"{100.0 * metrics[name]['mean']:.2f}"

    return {
        "model": model,
        "split": split,
        "max_image_side": str(image_side),
        "cache": "False",
        "n_total": str(aggregate.get("n_total", "")),
        "ordering_n": str(aggregate.get("n_total", 0) // 3),
        "ordering_exact": pct("ordering_exact"),
        "ordering_kendall": pct("ordering_kendall"),
        "action_n": str(aggregate.get("n_total", 0) // 3),
        "action_joint": pct("action_joint"),
        "action_top1": pct("action_top1"),
        "transition_n": str(aggregate.get("n_total", 0) // 3),
        "transition_acc": pct("transition_acc"),
        "transition_long_skip": pct("transition_long_skip"),
        "forward_inverse_gap": pct("forward_inverse_gap"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="evogui_bench")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--n", type=int, default=None, help="optional smoke cap per task")
    parser.add_argument("--image-side", type=int, default=512)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.replace(",", " ").split()]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.run_dir or (
        args.results_root
        / "runs"
        / f"formal_{stamp}_{args.split}_random_baseline_3seed"
    )
    pred_dir = run_dir / "predictions"
    metric_dir = run_dir / "metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    paths = _task_paths(args.data_root, args.split)
    ordering = _read_jsonl(paths["ordering"], args.n)
    actions = _read_jsonl(paths["action_prediction"], args.n)
    transitions = _read_jsonl(paths["transition"], args.n)
    values = _value_pool(actions)

    seed_rows: list[dict[str, str]] = []
    seed_summaries: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        rng = random.Random(seed)
        model = f"random-seed{seed}"
        files = {
            "ordering": pred_dir / f"{model}.ordering.{args.split}.img{args.image_side}.nocache.jsonl",
            "action_prediction": pred_dir / f"{model}.action_prediction.{args.split}.img{args.image_side}.nocache.jsonl",
            "transition": pred_dir / f"{model}.transition_pairwise.{args.split}.img{args.image_side}.nocache.jsonl",
        }
        _write_jsonl(files["ordering"], _ordering_predictions(ordering, model=model, rng=rng))
        _write_jsonl(
            files["action_prediction"],
            _action_predictions(actions, model=model, rng=rng, values=values),
        )
        _write_jsonl(
            files["transition"],
            _transition_predictions(transitions, model=model, rng=rng),
        )

        summary = summarize_paths(list(files.values()))[model]
        seed_summaries[model] = summary
        seed_rows.append(summary_to_csv_row(model, args.split, args.image_side, False, summary))

    aggregate = _aggregate_seed_summaries(seed_summaries)
    mean_row = _mean_csv_row(
        aggregate,
        split=args.split,
        image_side=args.image_side,
        model="random-mean-3seed",
    )
    _write_csv(metric_dir / "leaderboard.csv", seed_rows + [mean_row])
    (metric_dir / "summary.json").write_text(
        json.dumps(seed_summaries, indent=2, ensure_ascii=False) + "\n"
    )
    (metric_dir / "random_baseline.mean.json").write_text(
        json.dumps(aggregate, indent=2, ensure_ascii=False) + "\n"
    )
    (run_dir / "run.json").write_text(
        json.dumps({
            "run_name": run_dir.name,
            "split": args.split,
            "image_side": args.image_side,
            "seeds": seeds,
            "n": args.n,
            "scheduler": "random-baseline",
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, indent=2) + "\n"
    )

    print(f"[random-baseline] run_dir={run_dir}")
    print((metric_dir / "leaderboard.csv").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
