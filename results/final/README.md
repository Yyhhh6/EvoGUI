# Historical aggregate snapshot

This directory contains aggregate EvoGUI-Bench metrics organized by model name.
The machine-readable split identifier is `evogui_bench`.

- `leaderboard.csv`: consolidated aggregate rows.
- `index.json`: mapping from model names to per-model files.
- `by_model/<model>.csv`: one aggregate row per file.
- `by_model/<model>.json`: row plus detailed summary where available.

Raw predictions, run metadata and task assets are omitted from this compact
repository. See the parent [`README.md`](../README.md) for the artifact scope.
