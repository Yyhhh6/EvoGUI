#!/usr/bin/env bash
# Smoke-test OpenRouter models on real EvoGUI tasks.
#
# Usage:
#   export OPENROUTER_API_KEY=...
#   bash runs/test_openrouter_evogui.sh
#
# Multiple models:
#   OPENROUTER_MODELS="openai/gpt-4o-mini google/gemini-2.5-flash" \
#     N=3 WORKERS=2 bash runs/test_openrouter_evogui.sh
#
# Tunables:
#   OPENROUTER_MODELS=openai/gpt-4o-mini  # space- or comma-separated model ids
#   SPLIT=evogui_bench
#   N=1                                  # unset defaults to smoke; N= means full split
#   TASKS="ordering action_prediction transition"
#   WORKERS=1
#   IMAGE_SIDE=512
#   MAX_OUTPUT_TOKENS=2048
#   OPENROUTER_DISABLE_REASONING=1       # default: force thinking/reasoning off
#   OPENROUTER_REASONING_EFFORT=medium   # use with OPENROUTER_DISABLE_REASONING=0
#   RESUME_RUN=1 EVOGUI_RESULTS_RUN=results/runs/my_openrouter_run
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${EVOGUI_VENV:-$ROOT/.venv}"
PYTHON="$VENV/bin/python"
DATA_ROOT="${EVOGUI_DATA_ROOT:-$ROOT/data}"
RESULTS_ROOT="${EVOGUI_RESULTS_ROOT:-$ROOT/results}"

OPENROUTER_MODELS="${OPENROUTER_MODELS:-${MODEL:-openai/gpt-4o-mini}}"
SPLIT="${SPLIT:-evogui_bench}"
IMAGE_SIDE="${IMAGE_SIDE:-512}"
N="${N-1}"
TASKS="${TASKS:-ordering action_prediction transition}"
WORKERS="${WORKERS:-1}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-2048}"
REQUEST_TIMEOUT_S="${REQUEST_TIMEOUT_S:-240}"
MAX_RETRIES="${MAX_RETRIES:-4}"
OPENROUTER_DISABLE_REASONING="${OPENROUTER_DISABLE_REASONING:-1}"
OPENROUTER_REASONING_EFFORT="${OPENROUTER_REASONING_EFFORT:-none}"
OPENROUTER_REASONING_EXCLUDE="${OPENROUTER_REASONING_EXCLUDE:-1}"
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

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "ERROR: missing OPENROUTER_API_KEY. Please export OPENROUTER_API_KEY=..." >&2
  exit 1
fi

if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: python not found: $PYTHON" >&2
  exit 1
fi

"$PYTHON" -c "import openai, PIL" >/dev/null

MODEL_LIST="${OPENROUTER_MODELS//,/ }"
read -r -a MODEL_IDS <<< "$MODEL_LIST"
if [[ "${#MODEL_IDS[@]}" -eq 0 ]]; then
  echo "ERROR: OPENROUTER_MODELS is empty" >&2
  exit 1
fi

RUN_MODEL_TAG="${OPENROUTER_RUN_TAG:-}"
if [[ -z "$RUN_MODEL_TAG" ]]; then
  RUN_MODEL_TAG="$("$PYTHON" -c 'import re,sys
ids=sys.argv[1:]
if len(ids) == 1:
    print("openrouter_" + re.sub(r"[^A-Za-z0-9._-]+", "-", ids[0]).strip("-").lower())
else:
    print(f"openrouter_multi{len(ids)}")
' "${MODEL_IDS[@]}")"
fi

N_LABEL="${N:-all}"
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
  RUN_DIR="$RESULTS_ROOT/runs/${RUN_KIND}_${STAMP}_${SPLIT}_${RUN_MODEL_TAG}_n${N_LABEL}"
fi

PRED_DIR="$RUN_DIR/predictions"
METRIC_DIR="$RUN_DIR/metrics"
LOG_DIR="$RUN_DIR/logs"
mkdir -p "$PRED_DIR" "$METRIC_DIR" "$LOG_DIR"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
export EVOGUI_RESULTS_RUN="$RUN_DIR"
export RUN_KIND
export IMAGE_SIDE MAX_OUTPUT_TOKENS REQUEST_TIMEOUT_S MAX_RETRIES
export OPENROUTER_DISABLE_REASONING OPENROUTER_REASONING_EFFORT OPENROUTER_REASONING_EXCLUDE

MODEL_CONFIG="$RUN_DIR/openrouter_models.yaml"
MODEL_KEYS="$RUN_DIR/openrouter_model_keys.tsv"
"$PYTHON" - "$MODEL_CONFIG" "$MODEL_KEYS" "${MODEL_IDS[@]}" <<'PY'
import json
import os
import re
import sys
from pathlib import Path

config_path = Path(sys.argv[1])
keys_path = Path(sys.argv[2])
model_ids = sys.argv[3:]

def safe_name(model_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", model_id).strip("-").lower()
    return "openrouter-" + cleaned

config = {
    "defaults": {
        "max_image_side": int(os.environ.get("IMAGE_SIDE", "512")),
        "max_output_tokens": int(os.environ.get("MAX_OUTPUT_TOKENS", "1024")),
        "temperature": float(os.environ.get("TEMPERATURE", "0.0")),
        "request_timeout_s": int(os.environ.get("REQUEST_TIMEOUT_S", "240")),
        "max_retries": int(os.environ.get("MAX_RETRIES", "4")),
        "cache": True,
    },
    "models": {},
}
rows = []
extra_body = {}
reasoning = {}
effort = os.environ.get("OPENROUTER_REASONING_EFFORT", "none").strip()
if effort:
    reasoning["effort"] = effort
max_reasoning_tokens = os.environ.get("OPENROUTER_REASONING_MAX_TOKENS", "").strip()
if max_reasoning_tokens:
    reasoning["max_tokens"] = int(max_reasoning_tokens)
exclude_reasoning = os.environ.get("OPENROUTER_REASONING_EXCLUDE", "1").strip().lower()
if exclude_reasoning in {"1", "true", "yes", "on"}:
    reasoning["exclude"] = True
if reasoning:
    extra_body["reasoning"] = reasoning
for model_id in model_ids:
    key = safe_name(model_id)
    disable_reasoning = os.environ.get("OPENROUTER_DISABLE_REASONING", "1").strip().lower()
    model_extra_body = dict(extra_body)
    model_disable_reasoning = disable_reasoning not in {"0", "false", "no", "off"}
    if model_id.startswith("openai/gpt-5"):
        model_disable_reasoning = False
        model_extra_body["reasoning"] = {
            "effort": os.environ.get("OPENROUTER_REASONING_FALLBACK_EFFORT", "minimal"),
            "exclude": True,
        }
    model_cfg = {
        "wrapper": "src.models.openrouter_vl:OpenRouterVLModel",
        "api_env": "OPENROUTER_API_KEY",
        "deployment": model_id,
        "endpoint": os.environ.get("OPENROUTER_ENDPOINT", "https://openrouter.ai/api/v1"),
        "result_name": key,
        "disable_reasoning": model_disable_reasoning,
        "app_name": os.environ.get("OPENROUTER_APP_NAME", "EvoGUI"),
        "site_url": os.environ.get("OPENROUTER_SITE_URL", ""),
    }
    if model_extra_body:
        model_cfg["extra_body"] = model_extra_body
    config["models"][key] = model_cfg
    rows.append(f"{key}\t{model_id}\n")

config_path.write_text(json.dumps(config, indent=2) + "\n")
keys_path.write_text("".join(rows))
PY

MODEL_JSON="$("$PYTHON" -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${MODEL_IDS[@]}")"
if [[ ! -f "$RUN_DIR/run.json" ]]; then
  "$PYTHON" - <<PY
import json, os
from pathlib import Path
run = Path(os.environ["EVOGUI_RESULTS_RUN"])
meta = {
    "run_name": run.name,
    "run_kind": os.environ.get("RUN_KIND", ""),
    "split": "$SPLIT",
    "image_side": int("$IMAGE_SIDE"),
    "workers": int("$WORKERS"),
    "cache": False,
    "protocol": "openrouter_img${IMAGE_SIDE}_nocache",
    "scheduler": "openrouter-api",
    "models": $MODEL_JSON,
    "started_at": "$(date -Iseconds)",
}
(run / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
PY
fi

echo "[openrouter-test] run_dir=$RUN_DIR"
echo "[openrouter-test] models=${MODEL_IDS[*]} split=$SPLIT n=$N_LABEL tasks=$TASKS workers=$WORKERS"
echo "[openrouter-test] model_config=$MODEL_CONFIG"

RESUME_ARGS=()
if [[ "$RESUME_PREDICTIONS" == "1" ]]; then
  RESUME_ARGS+=(--resume-predictions)
fi

while IFS=$'\t' read -r model_key model_id; do
  [[ -n "$model_key" ]] || continue
  echo "[openrouter-test] model_key=$model_key model_id=$model_id"

  for task in $TASKS; do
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
      *)
        echo "ERROR: unsupported task: $task" >&2
        exit 1
        ;;
    esac

    if [[ ! -f "$task_file" ]]; then
      echo "ERROR: missing task file: $task_file" >&2
      exit 1
    fi

    echo "[openrouter-test] $model_key $task -> $task_file"
    "$PYTHON" -u "$ROOT/scripts/run_eval.py" \
      --model "$model_key" \
      --model_config "$MODEL_CONFIG" \
      --task "$task" \
      --split "$SPLIT" \
      --task_file "$task_file" \
      --workers "$WORKERS" \
      --image-side "$IMAGE_SIDE" \
      "${RESUME_ARGS[@]}" \
      ${N:+--n "$N"} \
      2>&1 | tee -a "$LOG_DIR/openrouter_eval.log"
  done
done < "$MODEL_KEYS"

mkdir -p "$PRED_DIR" "$METRIC_DIR" "$LOG_DIR"
"$PYTHON" "$ROOT/scripts/analyze_results.py" \
  --runs "$PRED_DIR/openrouter-*.*.${SPLIT}.img${IMAGE_SIDE}.nocache*.jsonl" \
  --out "$METRIC_DIR/summary.json" \
  --csv "$METRIC_DIR/leaderboard.csv" \
  --split "$SPLIT" \
  --max-image-side "$IMAGE_SIDE" \
  2>&1 | tee -a "$LOG_DIR/openrouter_eval.log"

echo "[openrouter-test] predictions=$PRED_DIR"
echo "[openrouter-test] metrics=$METRIC_DIR"


