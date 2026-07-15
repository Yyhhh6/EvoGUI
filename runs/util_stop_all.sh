#!/usr/bin/env bash
# Stop local EvoGUI evaluation processes (SGLang servers and run_eval sweeps).
#
# Usage:
#   bash runs/util_stop_all.sh            # SIGTERM first, then SIGKILL leftovers.
#   bash runs/util_stop_all.sh --dry-run  # List matching processes only.
#   bash runs/util_stop_all.sh --force    # Send SIGKILL immediately.
#
# Matches and stops, while preserving this script's parent process chain:
#   - sglang.launch_server / sglang::scheduler / sglang::detokenizer
#   - python ... scripts/run_eval.py, including qwen-sweep
#   - Qwen / Ark runner scripts launched from other terminals

set -euo pipefail

DRY_RUN=0
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --dry-run|-n) DRY_RUN=1 ;;
    --force|-9) FORCE=1 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

PATTERNS=(
  'sglang\.launch_server'
  'sglang::scheduler'
  'sglang::detokenizer'
  'scripts/run_eval\.py'
  'runs/formal_qwen_sweep_4gpu\.sh'
  'runs/formal_qwen_big_8gpu\.sh'
  'runs/formal_ark_evogui\.sh'
)

MY_PID=$$
PIDS_TO_KILL=()
declare -A EXCLUDE_PIDS=()

# Do not kill this util_stop_all process or any ancestor process.
_build_exclude_ancestors() {
  EXCLUDE_PIDS=()
  local p=$MY_PID
  while [[ -n "$p" && "$p" -gt 1 ]]; do
    EXCLUDE_PIDS[$p]=1
    p="$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ' || true)"
  done
}

_is_excluded() {
  local pid_s=$1
  [[ -n "${EXCLUDE_PIDS[$pid_s]:-}" ]]
}

_build_exclude_ancestors

collect_pids() {
  PIDS_TO_KILL=()
  local out line pid_s cmd
  out="$(ps -eo pid=,cmd= 2>/dev/null || true)"
  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    pid_s="${line%% *}"
    cmd="${line#"$pid_s"}"
    cmd="${cmd# }"
    [[ "$pid_s" =~ ^[0-9]+$ ]] || continue
    [[ "$pid_s" -eq "$MY_PID" ]] && continue
    _is_excluded "$pid_s" && continue
    [[ "$cmd" == *util_stop_all.sh* ]] && continue
    for pat in "${PATTERNS[@]}"; do
      if [[ "$cmd" =~ $pat ]]; then
        PIDS_TO_KILL+=("$pid_s")
        break
      fi
    done
  done <<< "$out"
  if [[ ${#PIDS_TO_KILL[@]} -gt 0 ]]; then
    readarray -t PIDS_TO_KILL < <(printf '%s\n' "${PIDS_TO_KILL[@]}" | sort -nu)
  fi
}

show_pids() {
  local pid
  if [[ ${#PIDS_TO_KILL[@]} -eq 0 ]]; then
    echo "  (none)"
    return
  fi
  for pid in "${PIDS_TO_KILL[@]}"; do
    ps -o pid=,etime=,cmd= -p "$pid" 2>/dev/null | sed 's/^/  /' || true
  done
}

kill_pids() {
  local sig=$1
  local pid
  for pid in "${PIDS_TO_KILL[@]}"; do
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "  would kill -$sig $pid"
    else
      kill "-$sig" "$pid" 2>/dev/null || true
    fi
  done
}

echo "[stop_all] scanning..."
collect_pids

if [[ ${#PIDS_TO_KILL[@]} -eq 0 ]]; then
  echo "[stop_all] no matching processes."
  exit 0
fi

echo "[stop_all] matched ${#PIDS_TO_KILL[@]} process(es):"
show_pids

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[stop_all] dry-run only, nothing killed."
  exit 0
fi

if [[ "$FORCE" -eq 1 ]]; then
  echo "[stop_all] sending SIGKILL..."
  kill_pids KILL
else
  echo "[stop_all] sending SIGTERM..."
  kill_pids TERM
  sleep 5
  collect_pids
  if [[ ${#PIDS_TO_KILL[@]} -gt 0 ]]; then
    echo "[stop_all] still alive, sending SIGKILL..."
    show_pids
    kill_pids KILL
    sleep 2
  fi
fi

collect_pids
if [[ ${#PIDS_TO_KILL[@]} -gt 0 ]]; then
  echo "[stop_all] WARNING: still running:" >&2
  show_pids >&2
  exit 1
fi

echo "[stop_all] all stopped."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null \
    | sed 's/^/[stop_all] GPU /' || true
fi
