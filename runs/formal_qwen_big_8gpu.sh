#!/usr/bin/env bash
# Serial 8-GPU runner for the very large Qwen3.5 MoE models.
#
# Default: run Qwen3.5-122B-A10B, then Qwen3.5-397B-A17B, one at a time.
# Each model uses GPUs 0..7 with TP=8 as configured in scripts/run_eval.py.
#
# Usage:
#   bash runs/formal_qwen_big_8gpu.sh
#   N=1 bash runs/formal_qwen_big_8gpu.sh                 # smoke test
#   MODEL_GROUPS=qwen3.5-122b-a10b bash runs/formal_qwen_big_8gpu.sh
#
# Resume an existing run directory:
#   RESUME_RUN=1 EVOGUI_RESULTS_RUN=results/runs/<run_dir> \
#     MODEL_GROUPS=qwen3.5-397b-a17b bash runs/formal_qwen_big_8gpu.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SPLIT="${SPLIT:-evogui_bench}"
WORKERS="${WORKERS:-1}"
IMAGE_SIDE="${IMAGE_SIDE:-512}"
PREPARE_DATA="${PREPARE_DATA:-0}"
N="${N:-}"
RESUME_RUN="${RESUME_RUN:-0}"
MODEL_GROUPS="${MODEL_GROUPS:-qwen3.5-122b-a10b qwen3.5-397b-a17b}"

EVOGUI_VENV="${EVOGUI_VENV:-$ROOT/.venv}"
EVOGUI_MODEL_ROOT="${EVOGUI_MODEL_ROOT:-$ROOT/model}"
DATA_ROOT="${EVOGUI_DATA_ROOT:-$ROOT/data}"
RESULTS_ROOT="${EVOGUI_RESULTS_ROOT:-$ROOT/results}"

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_TAG="${SPLIT}_img${IMAGE_SIDE}_nocache_big8gpu"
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
MAIN_LOG="${MAIN_LOG:-$LOG_DIR/sweep_big8gpu.log}"
PYTHON="$EVOGUI_VENV/bin/python"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export EVOGUI_VENV EVOGUI_MODEL_ROOT EVOGUI_DATA_ROOT EVOGUI_RESULTS_ROOT RUN_KIND
export SPLIT IMAGE_SIDE WORKERS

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
    "protocol": "img${IMAGE_SIDE}_nocache_big8gpu",
    "scheduler": "qwen-big-8gpu-serial",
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
log "  groups      -> $MODEL_GROUPS"

if [[ "$PREPARE_DATA" == "1" ]]; then
  die "PREPARE_DATA=1 is not supported in the submission copy; prepare task files under EVOGUI_DATA_ROOT"
else
  log "Step 1/4: skip data prepare (PREPARE_DATA=0)"
  for f in "${need_task_files[@]}"; do
    [[ -f "$f" ]] || die "missing task file $f; set PREPARE_DATA=1"
  done
fi

log "Step 2/4: util_stop_all.sh"
bash "$ROOT/runs/util_stop_all.sh" 2>&1 | tee -a "$MAIN_LOG"

SWEEP_RC=0
for group in $MODEL_GROUPS; do
  log "Step 3/4: run group=$group split=$SPLIT workers=$WORKERS n=${N:-all}"
  SWEEP_ARGS=(
    qwen-sweep-parallel
    --split "$SPLIT"
    --image-side "$IMAGE_SIDE"
    --workers "$WORKERS"
    --metrics-csv "$CSV_PATH"
    --only-group "$group"
  )
  [[ -n "$N" ]] && SWEEP_ARGS+=(--n "$N")
  [[ -n "${ONLY_TASK:-}" ]] && SWEEP_ARGS+=(--only-task "$ONLY_TASK")
  [[ "${HALT_ON_ERROR:-0}" == "1" ]] && SWEEP_ARGS+=(--halt-on-error)

  set +e
  "$PYTHON" -u "$ROOT/scripts/run_eval.py" "${SWEEP_ARGS[@]}" 2>&1 | tee -a "$MAIN_LOG"
  rc="${PIPESTATUS[0]}"
  set -e
  if [[ "$rc" -ne 0 ]]; then
    SWEEP_RC="$rc"
    log "group=$group finished with errors (exit=$rc); continue next group"
    if [[ "${HALT_ON_ERROR:-0}" == "1" ]]; then
      break
    fi
  fi
done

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
