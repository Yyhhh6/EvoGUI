#!/usr/bin/env bash
# High-throughput 4-GPU evaluation entry point.
# It launches multiple SGLang servers by wave.
#
# Result directory:
#   results/runs/{formal|smoke}_{YYYYMMDD_HHMMSS}_{split}_img{side}_nocache_4gpu/
#
# Common commands:
#   bash runs/formal_qwen_sweep_4gpu.sh
#   N=5 bash runs/formal_qwen_sweep_4gpu.sh        # smoke test
#   START_GROUP=qwen3.5-35b-a3b bash runs/formal_qwen_sweep_4gpu.sh
# Resume an existing run:
#   RESUME_RUN=1 EVOGUI_RESULTS_RUN=results/runs/<run_dir> \
#     START_GROUP=qwen3.5-27b bash runs/formal_qwen_sweep_4gpu.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SPLIT="${SPLIT:-evogui_bench}"
WORKERS="${WORKERS:-1}"
IMAGE_SIDE="${IMAGE_SIDE:-512}"
PREPARE_DATA="${PREPARE_DATA:-0}"
SKIP_KILL_SGLANG="${SKIP_KILL_SGLANG:-0}"
N="${N:-}"
RESUME_RUN="${RESUME_RUN:-0}"

EVOGUI_VENV="${EVOGUI_VENV:-$ROOT/.venv}"
EVOGUI_MODEL_ROOT="${EVOGUI_MODEL_ROOT:-$ROOT/model}"
DATA_ROOT="${EVOGUI_DATA_ROOT:-$ROOT/data}"
RESULTS_ROOT="${EVOGUI_RESULTS_ROOT:-$ROOT/results}"

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_TAG="${SPLIT}_img${IMAGE_SIDE}_nocache_4gpu"
if [[ "${QWEN_ENABLE_THINKING:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
  RUN_TAG="${RUN_TAG}_thinking"
fi
RUN_KIND="${RUN_KIND:-${RESULT_KIND:-}}"
if [[ -z "$RUN_KIND" ]]; then
  if [[ -n "$N" ]]; then
    RUN_KIND="smoke"
  else
    RUN_KIND="formal"
  fi
fi
RUN_NAME="${RUN_NAME:-${RUN_KIND}_${STAMP}_${RUN_TAG}}"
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
  RUN_DIR="$RESULTS_ROOT/runs/$RUN_NAME"
fi

PRED_DIR="$RUN_DIR/predictions"
METRIC_DIR="$RUN_DIR/metrics"
LOG_DIR="$RUN_DIR/logs"
CACHE_DIR="$RUN_DIR/cache"
mkdir -p "$PRED_DIR" "$METRIC_DIR" "$LOG_DIR" "$CACHE_DIR"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
export EVOGUI_RESULTS_RUN="$RUN_DIR"

CSV_PATH="${METRICS_CSV:-$METRIC_DIR/leaderboard.csv}"
JSON_PATH="$METRIC_DIR/summary.json"
FAILURES_LOG="$METRIC_DIR/failures.jsonl"
MAIN_LOG="${MAIN_LOG:-$LOG_DIR/sweep_4gpu.log}"

PYTHON="$EVOGUI_VENV/bin/python"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export EVOGUI_VENV EVOGUI_MODEL_ROOT EVOGUI_DATA_ROOT EVOGUI_RESULTS_ROOT RUN_KIND
export SPLIT IMAGE_SIDE WORKERS
export START_GROUP="${START_GROUP:-}"
export ONLY_GROUP="${ONLY_GROUP:-}"
export ONLY_TASK="${ONLY_TASK:-}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$MAIN_LOG"
}

die() {
  log "ERROR: $*"
  exit 1
}

[[ -x "$PYTHON" ]] || die "venv not found: $EVOGUI_VENV"
"$PYTHON" - <<'PY' || die "dependency versions do not match; install requirements in EVOGUI_VENV"
import importlib
import importlib.metadata

for mod in ("sglang", "num2words"):
    importlib.import_module(mod)

expected = {
    "sglang": "0.5.10",
    "sglang-kernel": "0.4.1",
    "torch": "2.9.1",
}
for dist, version in expected.items():
    actual = importlib.metadata.version(dist)
    if actual != version:
        raise SystemExit(f"{dist} version mismatch: expected {version}, got {actual}")
PY

if [[ ! -f "$RUN_DIR/run.json" ]]; then
  "$PYTHON" - <<PY
import json, os
from pathlib import Path
run = Path(os.environ["EVOGUI_RESULTS_RUN"])
meta = {
    "run_name": run.name,
    "run_kind": os.environ.get("RUN_KIND", ""),
    "split": os.environ.get("SPLIT", ""),
    "image_side": int(os.environ.get("IMAGE_SIDE", "512")),
    "workers": int(os.environ.get("WORKERS", "1")),
    "cache": False,
    "protocol": "img${IMAGE_SIDE}_nocache_4gpu",
    "scheduler": "qwen-sweep-parallel",
    "qwen_enable_thinking": os.environ.get("QWEN_ENABLE_THINKING", "0").lower() in {"1", "true", "yes", "on"},
    "qwen_context_length": int(os.environ.get("QWEN_CONTEXT_LENGTH", "8192")),
    "qwen_max_output_tokens": int(os.environ.get("QWEN_MAX_OUTPUT_TOKENS", "512")),
    "started_at": "$(date -Iseconds)",
}
(run / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
PY
fi

ln -sfn "runs/$(basename "$RUN_DIR")" "$RESULTS_ROOT/latest"

need_task_files=(
  "$DATA_ROOT/tasks/ordering/${SPLIT}.jsonl"
  "$DATA_ROOT/tasks/action_prediction/${SPLIT}.jsonl"
  "$DATA_ROOT/tasks/transition/${SPLIT}.pairwise.jsonl"
)

log "run_dir=$RUN_DIR"
log "  predictions -> $PRED_DIR"
log "  metrics     -> $METRIC_DIR"
log "  logs        -> $LOG_DIR"

if [[ "$PREPARE_DATA" == "1" ]]; then
  die "PREPARE_DATA=1 is not supported in the submission copy; prepare task files under EVOGUI_DATA_ROOT"
else
  log "Step 1/4: skip data prepare (PREPARE_DATA=0)"
  for f in "${need_task_files[@]}"; do
    [[ -f "$f" ]] || die "missing task file $f; set PREPARE_DATA=1"
  done
fi

if [[ "$SKIP_KILL_SGLANG" != "1" ]]; then
  log "Step 2/4: util_stop_all.sh"
  bash "$ROOT/runs/util_stop_all.sh" 2>&1 | tee -a "$MAIN_LOG"
else
  log "Step 2/4: skip cleanup (SKIP_KILL_SGLANG=1)"
fi

log "Step 3/4: qwen-sweep-parallel split=$SPLIT workers=$WORKERS n=${N:-all}"
[[ -n "$START_GROUP" ]] && log "  START_GROUP=$START_GROUP"
[[ -n "$ONLY_GROUP" ]] && log "  ONLY_GROUP=$ONLY_GROUP"
[[ -n "$ONLY_TASK" ]] && log "  ONLY_TASK=$ONLY_TASK"

SWEEP_ARGS=(
  qwen-sweep-parallel
  --split "$SPLIT"
  --image-side "$IMAGE_SIDE"
  --workers "$WORKERS"
  --metrics-csv "$CSV_PATH"
)
[[ -n "$N" ]] && SWEEP_ARGS+=(--n "$N")
[[ -n "$START_GROUP" ]] && SWEEP_ARGS+=(--start-group "$START_GROUP")
[[ -n "$ONLY_GROUP" ]] && SWEEP_ARGS+=(--only-group "$ONLY_GROUP")
[[ -n "$ONLY_TASK" ]] && SWEEP_ARGS+=(--only-task "$ONLY_TASK")
[[ "${HALT_ON_ERROR:-0}" == "1" ]] && SWEEP_ARGS+=(--halt-on-error)

set +e
"$PYTHON" -u "$ROOT/scripts/run_eval.py" "${SWEEP_ARGS[@]}" 2>&1 | tee -a "$MAIN_LOG"
SWEEP_RC="${PIPESTATUS[0]}"
set -e

if [[ "$SWEEP_RC" -ne 0 ]]; then
  log "Step 4/4: finished with errors (exit=$SWEEP_RC)"
else
  log "Step 4/4: done"
fi
log "  leaderboard CSV : $CSV_PATH"
log "  summary JSON    : $JSON_PATH"
log "  failures        : $FAILURES_LOG"
log "  latest link     : $RESULTS_ROOT/latest -> runs/$(basename "$RUN_DIR")"
if [[ -f "$CSV_PATH" ]]; then
  log "── CSV preview ──"
  column -t -s, "$CSV_PATH" 2>/dev/null | tee -a "$MAIN_LOG" || cat "$CSV_PATH" | tee -a "$MAIN_LOG"
fi
if [[ -f "$FAILURES_LOG" ]]; then
  log "── failures ──"
  cat "$FAILURES_LOG" | tee -a "$MAIN_LOG"
fi
exit "$SWEEP_RC"
