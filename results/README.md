# Results status

`final/` contains the lightweight aggregate tables included with the submitted
EvoGUI experiments.

Included:

- `final/leaderboard.csv`
- `final/index.json`
- per-model CSV/JSON summaries under `final/by_model/`

To keep the repository compact, sample-level predictions, provider logs, raw
screenshots and model weights are not tracked. New evaluations write these
runtime artifacts under `results/runs/`.

Result metadata and public commands use the paper-facing name **EvoGUI-Bench**
and the machine-readable split identifier `evogui_bench`.

Fresh runs are written under `results/runs/`. The synthetic offline demo writes
to `results/offline_demo/`; those outputs test plumbing only and must never be
reported as benchmark results.
