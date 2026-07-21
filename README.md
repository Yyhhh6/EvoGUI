# EvoGUI: An Evolution-Aware Benchmark for GUI State-Transition Understanding

<p align="center">
  <img src="assets/evogui_logo.png" alt="EvoGUI logo" width="420">
</p>

Research code for **EvoGUI-Bench**, a diagnostic benchmark that tests whether
vision-language models understand how graphical user interfaces evolve across
user actions.

[[Code](https://github.com/Yyhhh6/EvoGUI)]
[[License](LICENSE)]
[[Citation](CITATION.cff)]

**Paper:** *EvoGUI: An Evolution-Aware Benchmark for GUI State-Transition
Understanding* — under review in the May 2026 ACL Rolling Review cycle.

**Authors:** Yaohan Yang, Minglei Shi, Borui Zhang, Jie Zhou, Jiwen Lu —
Tsinghua University

[![EvoGUI-Bench method overview](assets/evogui_method.png)](assets/evogui_method.pdf)

<p align="center"><em>Overview of EvoGUI-Bench. Click the figure to open the original PDF.</em></p>

## Overview

Most GUI benchmarks ask a model to identify an element or choose an action in
one screen. EvoGUI-Bench instead probes temporal and causal understanding using
logged trajectories from Mind2Web and WebLINX:

- **T1 — Screenshot ordering:** recover the chronology of shuffled screenshots.
- **T2 — Inverse action prediction:** infer the action, and its value when
  required, from consecutive GUI states.
- **T3 — One-step transition discrimination:** select the logged next state
  from sampled candidate states.

The public split name is **`EvoGUI-Bench`**; filenames and commands use the
machine-readable identifier **`evogui_bench`**.

## Offline quick start

The smoke test uses generated screenshots and a deterministic `FakeVLM`. It
does not download datasets, load model weights, call an API, or reproduce paper
scores. Run the commands below from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python scripts/run_offline_demo.py
```

Expected outputs:

```text
results/offline_demo/
├── synthetic_fixture/
├── predictions/
└── metrics/
    ├── summary.json
    └── leaderboard.csv
```

Run the regression tests with:

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

## Installation for benchmark experiments

The repository intentionally keeps script-based research entry points rather
than introducing a package or unified CLI.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Dependency subsets are also available in `requirements-core.txt`,
`requirements-data.txt`, `requirements-api.txt`, and `requirements-dev.txt`.

## Data preparation

Obtain Mind2Web and WebLINX from their official distributions and comply with
their respective terms. Raw trajectories and screenshots are not included here.
Build the paper-facing task filename set with:

```bash
python scripts/build_evogui_bench.py \
  --split-name evogui_bench \
  --source mind2web+weblinx \
  --n 1000 \
  --seed 20260509
```

This writes:

```text
data/tasks/ordering/evogui_bench.jsonl
data/tasks/action_prediction/evogui_bench.jsonl
data/tasks/transition/evogui_bench.pairwise.jsonl
data/tasks/transition/evogui_bench.one_of_n.jsonl
```

Verify a supplied manifest with:

```bash
python scripts/verify_task_manifest.py \
  --data-root data \
  --split evogui_bench
```

Task manifests record the split seed, counts and hashes so that independently
built task files can be checked before evaluation.

## Evaluation

Random baseline:

```bash
python scripts/run_random_baseline.py \
  --split evogui_bench \
  --seeds 0,1,2 \
  --image-side 512
```

Provider and local-model entry points are documented in
[`runs/README.md`](runs/README.md). New runs are written under
`results/runs/<run_name>/` and contain prediction JSONL and aggregate metrics.

Recompute metrics from prediction files:

```bash
python scripts/analyze_results.py \
  --runs "results/runs/<run_name>/predictions/*.jsonl" \
  --out "results/runs/<run_name>/metrics/summary.json" \
  --csv "results/runs/<run_name>/metrics/leaderboard.csv" \
  --split evogui_bench \
  --max-image-side 512
```

## Metrics

- T1 exact ordering accuracy and Kendall's tau.
- T2 action top-1 and joint action/value accuracy.
- T3 candidate-selection accuracy, including negative-type slices.

The released evaluation path is preserved for compatibility with the submitted
experiments. When comparing new results, keep task construction, prompts,
parsing, image resolution and model settings fixed.

## Included results

`results/final/` contains the lightweight aggregate result tables included with
this code release. All result metadata uses the public split identifier
`evogui_bench`. See [`results/README.md`](results/README.md) for the available
artifacts.

## Repository layout

```text
configs/                 task and model configuration
src/data/                normalized trajectories and source loaders
src/prompts/             T1/T2/T3 prompts and response parsers
src/models/              provider wrappers and offline FakeVLM
src/eval/                runner, metrics and leaderboard aggregation
scripts/                 data, evaluation, analysis and demo entry points
runs/                    local/API experiment launchers
tests/                   offline integration and characterization tests
results/final/           aggregate result tables
```

## License

EvoGUI is released under the [MIT License](LICENSE). Dataset and model-provider
terms apply independently to their respective data, weights and services.

## Citation

The paper is currently under ARR review. Citation metadata for this software is
available in [`CITATION.cff`](CITATION.cff) and will be updated with the paper
URL and archival venue after the review process.
