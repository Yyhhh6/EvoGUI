# scripts/

This directory contains Python utilities. Shell experiment entry points live in
`runs/`.

Common entry points:

- `run_offline_demo.py`: run T1/T2/T3 end to end on generated screenshots.
- `run_eval.py`: single-task evaluation and Qwen sweep scheduling.
- `analyze_results.py`: aggregate prediction JSONL files into `summary.json`
  and `leaderboard.csv`.
- `visualize_leaderboard.py`: plot model metrics and Wilson confidence
  intervals.
- `test_ark_api.py`: run one Ark/Doubao Responses API sanity check.

Data reproducibility tools:

- `build_evogui_bench.py`: public entry point for deterministic task builds.
- `build_evogui_bench_impl.py`: task construction and distribution reporting.
- `write_task_manifest.py` / `verify_task_manifest.py`: write and verify task
  manifests.
- `write_task_asset_manifest.py`: collect manifests for PNG/JPG assets used by
  the tasks.
