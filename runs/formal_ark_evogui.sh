#!/usr/bin/env bash
# Run Volcengine Ark / Doubao on real EvoGUI tasks (full split by default).
#
# Usage:
#   export ARK_API_KEY=...
#   bash runs/formal_ark_evogui.sh
#
# Tunables:
#   MODEL=doubao-seed-2-0-lite-260428
#   SPLIT=evogui_bench
#   N=10                     # optional smoke cap; unset means full split
#   WORKERS=4
#   RESUME_RUN=1 EVOGUI_RESULTS_RUN=results/runs/my_ark_run
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${EVOGUI_VENV:-$ROOT/.venv}"
PYTHON="$VENV/bin/python"
DATA_ROOT="${EVOGUI_DATA_ROOT:-$ROOT/data}"
RESULTS_ROOT="${EVOGUI_RESULTS_ROOT:-$ROOT/results}"

MODEL="${MODEL:-doubao-seed-2-0-lite-260428}"
SPLIT="${SPLIT:-evogui_bench}"
IMAGE_SIDE="${IMAGE_SIDE:-512}"
N="${N:-}"
WORKERS="${WORKERS:-${ARK_WORKERS:-4}}"
N_LABEL="${N:-all}"
RESUME_RUN="${RESUME_RUN:-0}"
RESUME_PREDICTIONS="${RESUME_PREDICTIONS:-$RESUME_RUN}"
RUN_KIND="${RUN_KIND:-${RESULT_KIND:-}}"
if [[ -z "$RUN_KIND" ]]; then
  if [[ -n "$N" ]]; then
    RUN_KIND="smoke"
  else
    RUN_KIND="formal"
  fi
fi

if [[ -z "${ARK_API_KEY:-}" ]]; then
  echo "ERROR: missing ARK_API_KEY. Please export ARK_API_KEY=..." >&2
  exit 1
fi

if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: python not found: $PYTHON" >&2
  exit 1
fi

"$PYTHON" -c "import openai, PIL" >/dev/null

if [[ -n "${EVOGUI_RESULTS_RUN:-}" && "$RESUME_RUN" == "1" ]]; then
  if [[ "$EVOGUI_RESULTS_RUN" = /* ]]; then
    RUN_DIR="$EVOGUI_RESULTS_RUN"
  else
    RUN_DIR="$ROOT/$EVOGUI_RESULTS_RUN"
  fi
else
  if [[ -n "${EVOGUI_RESULTS_RUN:-}" && "$RESUME_RUN" != "1" ]]; then
    echo "[warn] ignoring inherited EVOGUI_RESULTS_RUN=$EVOGUI_RESULTS_RUN (set RESUME_RUN=1 to resume)"
  fi
  STAMP="$(date +%Y%m%d_%H%M%S)"
  RUN_DIR="$RESULTS_ROOT/runs/${RUN_KIND}_${STAMP}_${SPLIT}_ark_${MODEL}_n${N_LABEL}"
fi

PRED_DIR="$RUN_DIR/predictions"
METRIC_DIR="$RUN_DIR/metrics"
LOG_DIR="$RUN_DIR/logs"
mkdir -p "$PRED_DIR" "$METRIC_DIR" "$LOG_DIR"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
export EVOGUI_RESULTS_RUN="$RUN_DIR"
export RUN_KIND

if [[ ! -f "$RUN_DIR/run.json" ]]; then
  "$PYTHON" - <<PY
import json, os
from pathlib import Path
run = Path(os.environ["EVOGUI_RESULTS_RUN"])
meta = {
    "run_name": run.name,
    "run_kind": os.environ.get("RUN_KIND", ""),
    "split": os.environ.get("SPLIT", "$SPLIT"),
    "image_side": int(os.environ.get("IMAGE_SIDE", "$IMAGE_SIDE")),
    "workers": int(os.environ.get("WORKERS", "$WORKERS")),
    "cache": False,
    "protocol": "ark_img${IMAGE_SIDE}_nocache",
    "scheduler": "ark-api",
    "started_at": "$(date -Iseconds)",
}
(run / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
PY
fi

echo "[ark-eval] run_dir=$RUN_DIR"
echo "[ark-eval] model=$MODEL split=$SPLIT n=$N_LABEL workers=$WORKERS resume_predictions=$RESUME_PREDICTIONS"

tasks=(ordering action_prediction transition)
RESUME_ARGS=()
if [[ "$RESUME_PREDICTIONS" == "1" ]]; then
  RESUME_ARGS+=(--resume-predictions)
fi
for task in "${tasks[@]}"; do
  case "$task" in
    ordering)
      task_file="$DATA_ROOT/tasks/ordering/${SPLIT}.jsonl"
      ;;
    action_prediction)
      task_file="$DATA_ROOT/tasks/action_prediction/${SPLIT}.jsonl"
      ;;
    transition)
      task_file="$DATA_ROOT/tasks/transition/${SPLIT}.pairwise.jsonl"
      ;;
  esac

  if [[ ! -f "$task_file" ]]; then
    echo "ERROR: missing task file: $task_file" >&2
    exit 1
  fi

  echo "[ark-eval] $task -> $task_file"
  "$PYTHON" -u "$ROOT/scripts/run_eval.py" \
    --model "$MODEL" \
    --task "$task" \
    --split "$SPLIT" \
    --task_file "$task_file" \
    --workers "$WORKERS" \
    --image-side "$IMAGE_SIDE" \
    "${RESUME_ARGS[@]}" \
    ${N:+--n "$N"} \
    2>&1 | tee -a "$LOG_DIR/ark_eval.log"
done

"$PYTHON" "$ROOT/scripts/analyze_results.py" \
  --runs "$PRED_DIR/${MODEL}.*.${SPLIT}.img${IMAGE_SIDE}.nocache*.jsonl" \
  --out "$METRIC_DIR/summary.json" \
  --csv "$METRIC_DIR/leaderboard.csv" \
  --split "$SPLIT" \
  --max-image-side "$IMAGE_SIDE" \
  2>&1 | tee -a "$LOG_DIR/ark_eval.log"

echo "[ark-eval] predictions=$PRED_DIR"
echo "[ark-eval] metrics=$METRIC_DIR"
