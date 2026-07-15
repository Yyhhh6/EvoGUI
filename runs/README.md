# runs/

This directory keeps only lightweight, reproducible experiment entry points.
Server setup, data download, model download, proxy-specific, and debug-only
scripts are intentionally excluded from the submission copy.

## Scripts

| Script | Purpose |
|---|---|
| `formal_qwen_sweep_4gpu.sh` | Local Qwen sweep on 4 GPUs. |
| `formal_qwen_big_8gpu.sh` | Local Qwen large-model entry point on 8 GPUs. |
| `formal_ark_evogui.sh` | Ark/Doubao API evaluation. |
| `test_openrouter_evogui.sh` | OpenRouter model evaluation. |
| `util_stop_all.sh` | Stop local EvoGUI/SGLang processes. |

By default, scripts read task files from `data/` and write outputs to
`results/runs/`. Override locations with `EVOGUI_DATA_ROOT`,
`EVOGUI_RESULTS_ROOT`, `EVOGUI_MODEL_ROOT`, or `EVOGUI_VENV`.

## Random Baseline

```bash
python scripts/run_random_baseline.py \
  --split evogui_bench \
  --seeds 0,1,2 \
  --image-side 512
```

## Local Qwen

```bash
bash runs/formal_qwen_sweep_4gpu.sh
```

```bash
ONLY_GROUP=qwen3.5-35b-a3b \
N=10 \
bash runs/formal_qwen_sweep_4gpu.sh
```

## Ark / Doubao API

```bash
export ARK_API_KEY=...
MODEL=doubao-seed-2-0-lite-260428 \
bash runs/formal_ark_evogui.sh
```

## OpenRouter API

```bash
export OPENROUTER_API_KEY=...
OPENROUTER_MODELS="google/gemini-3-flash-preview" \
N= WORKERS=4 \
bash runs/test_openrouter_evogui.sh
```

## Resume a Run

```bash
RESUME_RUN=1 \
EVOGUI_RESULTS_RUN=results/runs/<run_dir> \
bash runs/<runner>.sh
```
