from __future__ import annotations

import csv
import json

from scripts.run_offline_demo import run_demo


def test_offline_demo_runs_end_to_end(tmp_path):
    summary = run_demo(tmp_path)

    assert summary["n_total"] == 3
    assert summary["ordering"]["exact_accuracy"] == 1.0
    assert summary["action_prediction"]["joint_top1"] == 1.0
    assert summary["transition"]["accuracy"] == 1.0

    stored = json.loads((tmp_path / "metrics" / "summary.json").read_text())
    assert stored["fake-vlm"]["n_total"] == 3
    with (tmp_path / "metrics" / "leaderboard.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["split"] == "evogui_bench_synthetic"
    assert rows[0]["n_total"] == "3"
