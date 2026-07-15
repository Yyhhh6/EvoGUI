"""Run all three EvoGUI tasks on synthetic screenshots with no API access."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval import run_eval  # noqa: E402
from src.eval.leaderboard import (  # noqa: E402
    append_summary_csv,
    summarize_paths,
    summary_to_csv_row,
)
from src.models import FakeVLM  # noqa: E402
from src.utils import write_jsonl  # noqa: E402


def _screen(path: Path, title: str, body: str, accent: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (640, 360), "#f7f8fb")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 640, 62), fill="#18212f")
    draw.text((24, 20), "EvoGUI-Bench synthetic fixture", fill="white")
    draw.rounded_rectangle((55, 100, 585, 300), radius=18, fill="white", outline=accent, width=4)
    draw.text((82, 130), title, fill="#18212f")
    draw.text((82, 185), body, fill="#3d4858")
    draw.rounded_rectangle((82, 235, 270, 272), radius=8, fill=accent)
    image.save(path)
    return str(path.resolve())


def _build_fixtures(root: Path) -> dict[str, Path]:
    images = root / "images"
    tasks = root / "tasks"

    step_0 = _screen(images / "step_00.png", "Step 1", "Open the sign-in form", "#5271ff")
    step_1 = _screen(images / "step_01.png", "Step 2", "Enter an account name", "#20a47a")
    step_2 = _screen(images / "step_02.png", "Step 3", "Submit the form", "#ef8354")
    before = _screen(images / "before.png", "Profile", "Name: [              ]", "#5271ff")
    after = _screen(images / "after_type_hello.png", "Profile", "Name: hello", "#20a47a")
    current = _screen(images / "current.png", "Cart", "One item, ready to checkout", "#5271ff")
    negative = _screen(images / "candidate_negative.png", "Settings", "Unrelated account settings", "#ef8354")
    positive = _screen(images / "candidate_positive.png", "Checkout", "Confirm the current item", "#20a47a")

    records: dict[str, list[dict[str, Any]]] = {
        "ordering": [{
            "task_id": "synthetic-ordering-001",
            "k": 3,
            "instruction": "sign in",
            "screen_paths_shuffled": [step_2, step_0, step_1],
            "true_order": [1, 2, 0],
        }],
        "action_prediction": [{
            "task_id": "synthetic-action-001",
            "instruction": "set the profile name",
            "screen_t": before,
            "screen_tp1": after,
            "options": ["click", "type", "select"],
            "gold_action": "type",
            "gold_value": "hello",
            "value_required": True,
        }],
        "transition": [{
            "task_id": "synthetic-transition-001",
            "instruction": "buy the item",
            "screen_t": current,
            "candidates": [negative, positive],
            "label": 1,
            "variant": "pairwise",
            "neg_kind": "synthetic",
        }],
    }

    paths: dict[str, Path] = {}
    for task, rows in records.items():
        path = tasks / f"{task}.jsonl"
        write_jsonl(path, rows)
        paths[task] = path
    return paths


def run_demo(output_dir: str | Path) -> dict[str, Any]:
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    task_paths = _build_fixtures(output / "synthetic_fixture")
    model = FakeVLM()

    prediction_paths: list[str] = []
    for task, input_path in task_paths.items():
        prediction_paths.append(run_eval(
            task=task,
            instances_path=input_path,
            model=model,
            out_path=output / "predictions" / f"{task}.jsonl",
            cache_dir=output / "cache",
            n_workers=1,
        ))

    summaries = summarize_paths(prediction_paths)
    summary = summaries[model.name]
    metrics_dir = output / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "summary.json").write_text(
        json.dumps({model.name: summary}, indent=2, sort_keys=True) + "\n"
    )
    append_summary_csv(
        metrics_dir / "leaderboard.csv",
        summary_to_csv_row(
            model=model.name,
            split="evogui_bench_synthetic",
            max_image_side=model.max_image_side,
            cache=True,
            summary=summary,
        ),
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "offline_demo"),
        help="directory for generated fixtures, predictions and metrics",
    )
    args = parser.parse_args()
    summary = run_demo(args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
