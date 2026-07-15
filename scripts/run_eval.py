"""Run EvoGUI evaluations.

This is the single runtime entrypoint. It supports:

  * single-model / single-task evaluation, compatible with the original CLI
  * local Qwen sweeps that launch one SGLang service group at a time

All new runs default to the img512 protocol and include the image side
(``.img512`` / ``.img1024``) in output filenames.

Examples:
  python scripts/run_eval.py --model doubao-seed-2-0-lite-260428 --task transition --split evogui_bench
  python scripts/run_eval.py qwen-sweep --split evogui_bench
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval import run_eval  # noqa: E402
from src.eval.leaderboard import (  # noqa: E402
    append_summary_csv,
    summarize_paths,
    summary_to_csv_row,
)
from src.models import load_model  # noqa: E402
from src.utils import load_yaml  # noqa: E402


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DATA_ROOT = Path(os.getenv("EVOGUI_DATA_ROOT", str(ROOT / "data")))
MODEL_ROOT = Path(os.getenv("EVOGUI_MODEL_ROOT", str(ROOT / "model")))
VENV = Path(os.getenv("EVOGUI_VENV", str(ROOT / ".venv")))
RESULTS_ROOT = Path(os.getenv("EVOGUI_RESULTS_ROOT", str(ROOT / "results")))
# Set by formal/debug runner scripts via EVOGUI_RESULTS_RUN, or lazily on first use.
PRED_DIR = RESULTS_ROOT / "predictions"
METRIC_DIR = RESULTS_ROOT / "metrics"
LOG_DIR = RESULTS_ROOT / "logs"
CACHE_DIR = RESULTS_ROOT / "cache"
RUN_DIR: Path | None = None
DEFAULT_IMAGE_SIDE = 512


def _default_run_name(split: str, image_side: int, *, cache: bool) -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    kind = os.getenv("RUN_KIND") or os.getenv("RESULT_KIND") or "formal"
    tag = f"{split}_img{image_side}"
    if not cache:
        tag += "_nocache"
    return f"{kind}_{stamp}_{tag}"


def setup_results_run(
    run_dir: Path | str | None = None,
    *,
    split: str = "evogui_bench",
    image_side: int = DEFAULT_IMAGE_SIDE,
    cache: bool = False,
) -> Path:
    """Pin predictions/metrics/logs/cache under one run subdirectory."""
    global PRED_DIR, METRIC_DIR, LOG_DIR, CACHE_DIR, RUN_DIR

    if run_dir is not None:
        base = Path(run_dir)
    elif os.getenv("EVOGUI_RESULTS_RUN"):
        base = Path(os.environ["EVOGUI_RESULTS_RUN"])
    else:
        name = os.getenv("EVOGUI_RUN_NAME") or _default_run_name(
            split, image_side, cache=cache
        )
        base = RESULTS_ROOT / "runs" / name

    base = base.resolve()
    PRED_DIR = base / "predictions"
    METRIC_DIR = base / "metrics"
    LOG_DIR = base / "logs"
    CACHE_DIR = base / "cache"
    RUN_DIR = base
    for d in (PRED_DIR, METRIC_DIR, LOG_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["EVOGUI_RESULTS_RUN"] = str(base)
    return base

TASKS = ("ordering", "action_prediction", "transition")


def _env_opt(name: str) -> str | None:
    """Treat unset and empty env vars the same for argparse defaults."""
    value = os.environ.get(name)
    return value or None

# Ordered small → large; one SGLang instance at a time on port 8003 (or 8002 for 27B).
SERVER_GROUPS = [
    {
        "name": "qwen3.5-0.8b",
        "model_path": MODEL_ROOT / "Qwen3.5-0.8B",
        "served_name": "qwen3.5-0.8b",
        "port": 8003,
        "gpu": "0",
        "tp": 1,
        "mem": 0.65,
        "eval_models": ["qwen3.5-0.8b-local"],
    },
    {
        "name": "qwen3.5-2b",
        "model_path": MODEL_ROOT / "Qwen3.5-2B",
        "served_name": "qwen3.5-2b",
        "port": 8003,
        "gpu": "0",
        "tp": 1,
        "mem": 0.65,
        "eval_models": ["qwen3.5-2b-local"],
    },
    {
        "name": "qwen3.5-4b",
        "model_path": MODEL_ROOT / "Qwen3.5-4B",
        "served_name": "qwen3.5-4b",
        "port": 8003,
        "gpu": "0",
        "tp": 1,
        "mem": 0.70,
        "eval_models": ["qwen3.5-4b-local"],
    },
    {
        "name": "qwen3.5-9b",
        "model_path": MODEL_ROOT / "Qwen3.5-9B",
        "served_name": "qwen3.5-9b",
        "port": 8003,
        "gpu": "0",
        "tp": 1,
        "mem": 0.75,
        "eval_models": ["qwen3.5-9b-local"],
    },
    {
        "name": "qwen3.5-27b",
        "model_path": MODEL_ROOT / "Qwen3.5-27B",
        "served_name": "qwen3.5-27b",
        "port": 8002,
        "gpu": "0,1",
        "tp": 2,
        "mem": 0.76,
        "eval_models": ["qwen3.5-27b-local"],
    },
    {
        "name": "qwen3.5-35b-a3b",
        "model_path": MODEL_ROOT / "Qwen3.5-35B-A3B",
        "served_name": "qwen3.5-35b-a3b",
        "port": 8003,
        "gpu": "0,1",
        "tp": 2,
        "mem": 0.76,
        "eval_models": ["qwen3.5-35b-a3b-local"],
    },
    {
        "name": "qwen3.6-27b",
        "model_path": MODEL_ROOT / "Qwen3.6-27B",
        "served_name": "qwen3.6-27b",
        "port": 8002,
        "gpu": "0,1",
        "tp": 2,
        "mem": 0.76,
        "eval_models": ["qwen3.6-27b-local"],
    },
    {
        "name": "qwen3.6-35b-a3b",
        "model_path": MODEL_ROOT / "Qwen3.6-35B-A3B",
        "served_name": "qwen3.6-35b-a3b",
        "port": 8001,
        "gpu": "0,1",
        "tp": 2,
        "mem": 0.76,
        "eval_models": ["qwen3.6-local"],
    },
]


OPTIONAL_SERVER_GROUPS = [
    {
        "name": "qwen3.5-122b-a10b",
        "model_path": MODEL_ROOT / "Qwen3.5-122B-A10B",
        "served_name": "qwen3.5-122b-a10b",
        "port": 8004,
        "gpu": "0,1,2,3,4,5,6,7",
        "tp": 8,
        "mem": 0.70,
        "eval_models": ["qwen3.5-122b-a10b-local"],
    },
    {
        "name": "qwen3.5-397b-a17b",
        "model_path": MODEL_ROOT / "Qwen3.5-397B-A17B",
        "served_name": "qwen3.5-397b-a17b",
        "port": 8005,
        "gpu": "0,1,2,3,4,5,6,7",
        "tp": 8,
        "mem": 0.70,
        "eval_models": ["qwen3.5-397b-a17b-local"],
    },
]


def _all_server_groups() -> list[dict]:
    # Optional groups are manual-only and are not part of default sweeps.
    # The largest groups are intended for dedicated 8-GPU runs.
    return SERVER_GROUPS + OPTIONAL_SERVER_GROUPS


def _parallel_group(name: str, *, gpu: str, port: int) -> dict:
    for group in _all_server_groups():
        if group["name"] == name:
            g = dict(group)
            g["gpu"] = gpu
            g["port"] = port
            return g
    raise KeyError(name)


PARALLEL_WAVES = [
    [
        _parallel_group("qwen3.5-0.8b", gpu="0", port=8101),
        _parallel_group("qwen3.5-2b", gpu="1", port=8102),
        _parallel_group("qwen3.5-4b", gpu="2", port=8103),
        _parallel_group("qwen3.5-9b", gpu="3", port=8104),
    ],
    [
        _parallel_group("qwen3.5-27b", gpu="0,1", port=8101),
        _parallel_group("qwen3.5-35b-a3b", gpu="2,3", port=8102),
    ],
    [
        _parallel_group("qwen3.6-27b", gpu="0,1", port=8101),
        _parallel_group("qwen3.6-35b-a3b", gpu="2,3", port=8102),
    ],
]


def _task_input(cfg: dict, task: str, split: str) -> Path:
    if task == "transition":
        # Default to pairwise; user can override with --task_file.
        return ROOT / cfg["transition"]["out_dir"] / f"{split}.pairwise.jsonl"
    if task == "ordering":
        return ROOT / cfg["ordering"]["out_dir"] / f"{split}.jsonl"
    if task == "action_prediction":
        return ROOT / cfg["action_prediction"]["out_dir"] / f"{split}.jsonl"
    raise ValueError(task)


def _task_tag(task: str) -> str:
    return "transition_pairwise" if task == "transition" else task


def _force_image_side(model, image_side: int) -> None:
    model.max_image_side = image_side
    model.cfg["max_image_side"] = image_side


def _endpoint_for_port(port: int) -> str:
    return f"http://localhost:{port}/v1"


def _load_eval_model(
    model_key: str,
    model_config: str | Path,
    image_side: int,
    *,
    endpoint_override: str | None = None,
    deployment_override: str | None = None,
):
    overrides = {}
    if endpoint_override:
        overrides["endpoint"] = endpoint_override
    if deployment_override:
        overrides["deployment"] = deployment_override
    model = load_model(
        model_key,
        registry_path=str(model_config),
        cfg_overrides=overrides or None,
    )
    _force_image_side(model, image_side)
    return model


def _display_model_name(model, override: str | None = None) -> str:
    """Use a filesystem-safe display name when the registry provides one."""
    return override or model.cfg.get("result_name") or model.deployment


def _cache_dir(
    task_cfg: dict, model_key: str, image_side: int, use_cache: bool
) -> Path | None:
    if not use_cache:
        return None
    if RUN_DIR is not None:
        return CACHE_DIR / model_key / f"img{image_side}"
    return Path(task_cfg["eval"]["cache_dir"]) / model_key / f"img{image_side}"


def _count_failures(path: Path) -> int:
    fail = 0
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("error"):
                fail += 1
    return fail


def run_single(args: argparse.Namespace) -> int:
    setup_results_run(
        split=args.split,
        image_side=args.image_side,
        cache=args.cache,
    )
    task_cfg = load_yaml(args.task_config)

    in_path = (
        Path(args.task_file)
        if args.task_file
        else _task_input(task_cfg, args.task, args.split)
    )
    if not in_path.exists():
        log.error(
            "Task input %s not found. Did you run build_evogui_bench.py?",
            in_path,
        )
        return 1

    model = _load_eval_model(args.model, args.model_config, args.image_side)
    result_name = _display_model_name(model)
    model.name = result_name
    pred_dir = PRED_DIR

    suffix = [f"img{args.image_side}"]
    if not args.cache:
        suffix.append("nocache")
    if args.history_len > 0:
        suffix.append(f"hist{args.history_len}")
    if args.reflection:
        suffix.append("reflect")
    if args.n is not None:
        suffix.append(f"n{args.n}")
    out_path = (
        Path(args.out)
        if args.out
        else pred_dir / f"{result_name}.{_task_tag(args.task)}.{args.split}.{'.'.join(suffix)}.jsonl"
    )

    run_eval(
        task=args.task,
        instances_path=in_path,
        model=model,
        out_path=out_path,
        cache_dir=_cache_dir(task_cfg, result_name, args.image_side, args.cache),
        n_workers=args.workers,
        limit=args.n,
        history_len=args.history_len,
        use_reflection=args.reflection,
        resume_predictions=args.resume_predictions,
    )
    return 0


def kill_sglang() -> None:
    out = subprocess.run(
        ["ps", "-eo", "pid=,cmd="],
        text=True,
        stdout=subprocess.PIPE,
        check=False,
    ).stdout
    for line in out.splitlines():
        pid_s, _, cmd = line.strip().partition(" ")
        if not pid_s.isdigit():
            continue
        pid = int(pid_s)
        if pid == os.getpid():
            continue
        if (
            "sglang.launch_server" in cmd
            or "sglang::scheduler" in cmd
            or "sglang::detokenizer" in cmd
        ):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    time.sleep(5)


def terminate_server(proc: subprocess.Popen | None, timeout_s: int = 15) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except Exception:
            proc.kill()
        proc.wait(timeout=5)


def _tail_text(path: Path, max_bytes: int = 4000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_bytes))
        return f.read().decode("utf-8", errors="replace")


def wait_ready(
    port: int,
    timeout_s: int = 600,
    *,
    proc: subprocess.Popen | None = None,
    log_path: Path | None = None,
) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.time() + timeout_s
    last_error = ""
    while time.time() < deadline:
        if proc is not None:
            ret = proc.poll()
            if ret is not None:
                tail = _tail_text(log_path) if log_path else ""
                msg = f"service on port {port} exited early with code {ret}"
                if tail:
                    msg += f"\n--- server log tail ---\n{tail}"
                raise RuntimeError(msg)
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
        time.sleep(2)
    raise RuntimeError(f"service on port {port} not ready: {last_error}")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def launch_server(group: dict, split: str) -> subprocess.Popen:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    image_side = os.getenv("IMAGE_SIDE", str(DEFAULT_IMAGE_SIDE))
    context_length = os.getenv("QWEN_CONTEXT_LENGTH", "8192")
    log_path = LOG_DIR / f"sglang_{group['name']}_{split}_img{image_side}.log"
    nccl_port = find_free_port()
    cmd = [
        str(VENV / "bin" / "python"),
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(group["model_path"]),
        "--served-model-name",
        group["served_name"],
        "--host",
        "0.0.0.0",
        "--port",
        str(group["port"]),
        "--tp",
        str(group["tp"]),
        "--nccl-port",
        str(nccl_port),
        "--mem-fraction-static",
        str(group["mem"]),
        "--context-length",
        context_length,
        "--max-running-requests",
        "1",
        "--trust-remote-code",
        "--dtype",
        "bfloat16",
    ]
    if int(group["tp"]) > 1:
        # A100 TP=2 can fail inside custom all-reduce CUDA graph capture
        # (sgl_kernel custom_all_reduce.cuh:350). These knobs keep TP stable
        # while retaining CUDA graph for normal attention kernels.
        cmd.extend([
            "--disable-custom-all-reduce",
            "--cuda-graph-max-bs",
            "16",
        ])
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = group["gpu"]
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        env.pop(key, None)
    log_f = log_path.open("w")
    print(
        f"[serve] {group['name']} nccl_port={nccl_port} gpu={group['gpu']} "
        f"tp={group['tp']} -> {log_path}",
        flush=True,
    )
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        wait_ready(group["port"], proc=proc, log_path=log_path)
    finally:
        log_f.close()
    return proc


def _sweep_task_paths(split: str) -> list[tuple[str, Path]]:
    return [
        ("ordering", DATA_ROOT / "tasks" / "ordering" / f"{split}.jsonl"),
        ("action_prediction", DATA_ROOT / "tasks" / "action_prediction" / f"{split}.jsonl"),
        ("transition", DATA_ROOT / "tasks" / "transition" / f"{split}.pairwise.jsonl"),
    ]


def _sweep_suffix(args: argparse.Namespace) -> str:
    return f"img{args.image_side}" + ("" if args.cache else ".nocache")


def _metrics_csv_path(args: argparse.Namespace) -> Path:
    if args.metrics_csv:
        return Path(args.metrics_csv)
    if RUN_DIR is not None:
        return METRIC_DIR / "leaderboard.csv"
    return METRIC_DIR / f"qwen.{args.split}.{_sweep_suffix(args)}.csv"


def _failures_log_path(args: argparse.Namespace) -> Path:
    if RUN_DIR is not None:
        return METRIC_DIR / "failures.jsonl"
    return METRIC_DIR / f"qwen.{args.split}.{_sweep_suffix(args)}.failures.jsonl"


def _summary_json_path(args: argparse.Namespace) -> Path:
    if RUN_DIR is not None:
        return METRIC_DIR / "summary.json"
    suffix = _sweep_suffix(args)
    return METRIC_DIR / f"qwen.{args.split}.{suffix}.json"


def _record_sweep_failure(
    args: argparse.Namespace,
    *,
    group: str,
    model: str | None,
    stage: str,
    error: str,
) -> None:
    path = _failures_log_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "group": group,
        "model": model,
        "stage": stage,
        "error": error,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with path.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _save_model_metrics(
    args: argparse.Namespace, model_key: str, pred_paths: list[Path]
) -> None:
    summary = summarize_paths(pred_paths)
    if model_key not in summary:
        raise RuntimeError(f"no metrics computed for {model_key}")
    per_model_json = METRIC_DIR / f"{model_key}.{args.split}.{_sweep_suffix(args)}.json"
    per_model_json.write_text(json.dumps({model_key: summary[model_key]}, indent=2))
    row = summary_to_csv_row(
        model_key,
        args.split,
        args.image_side,
        args.cache,
        summary[model_key],
    )
    append_summary_csv(_metrics_csv_path(args), row)
    ord_a = summary[model_key].get("ordering", {}).get("exact_accuracy", float("nan"))
    act_j = summary[model_key].get("action_prediction", {}).get("joint_top1", float("nan"))
    trn_a = summary[model_key].get("transition", {}).get("accuracy", float("nan"))
    print(
        f"[metrics] {model_key}: T1={ord_a:.3f} T2joint={act_j:.3f} T3={trn_a:.3f} "
        f"-> {_metrics_csv_path(args)}",
        flush=True,
    )


def evaluate_sweep_model(
    args: argparse.Namespace,
    model_key: str,
    *,
    endpoint_override: str | None = None,
    deployment_override: str | None = None,
    result_name: str | None = None,
    save_metrics: bool = True,
) -> list[Path]:
    model = _load_eval_model(
        model_key,
        args.model_config,
        args.image_side,
        endpoint_override=endpoint_override,
        deployment_override=deployment_override,
    )
    result_name = result_name or _display_model_name(model, deployment_override)
    model.name = result_name
    written: list[Path] = []
    errors: list[str] = []
    selected_tasks = 0
    for task, task_file in _sweep_task_paths(args.split):
        if args.only_task is not None and task != args.only_task:
            continue
        selected_tasks += 1
        if not task_file.exists():
            msg = (
                f"Missing task file {task_file}. "
                f"Run build_evogui_bench.py --split-name {args.split} first."
            )
            if args.halt_on_error:
                raise FileNotFoundError(msg)
            errors.append(msg)
            log.error("[%s] %s", result_name, msg)
            continue
        cache_dir = _cache_dir(
            {"eval": {"cache_dir": str(CACHE_DIR)}},
            result_name,
            args.image_side,
            args.cache,
        )
        suffix = f"img{args.image_side}" + ("" if args.cache else ".nocache")
        out = PRED_DIR / f"{result_name}.{_task_tag(task)}.{args.split}.{suffix}.jsonl"
        print(f"[eval] {result_name} {task} -> {out}", flush=True)
        try:
            t0 = time.time()
            run_eval(
                task=task,
                instances_path=task_file,
                model=model,
                out_path=out,
                cache_dir=cache_dir,
                n_workers=args.workers,
                limit=args.n,
            )
            elapsed = time.time() - t0
            fail = _count_failures(out)
            n_rows = sum(1 for _ in out.open())
            print(
                f"[eval] {result_name} {task} done: n={n_rows} fails={fail} "
                f"elapsed={elapsed/60:.1f}min",
                flush=True,
            )
            if fail:
                msg = f"{task}: {fail} prediction errors"
                if args.halt_on_error:
                    raise RuntimeError(f"{result_name} {msg}")
                errors.append(msg)
                log.error("[%s] %s", result_name, msg)
                continue
            written.append(out)
        except Exception as exc:
            if args.halt_on_error:
                raise
            msg = f"{task}: {exc}"
            errors.append(msg)
            log.exception("[%s] task failed: %s", result_name, task)

    if written and save_metrics:
        try:
            _save_model_metrics(args, result_name, written)
        except Exception as exc:
            msg = f"metrics: {exc}"
            if args.halt_on_error:
                raise
            errors.append(msg)
            log.exception("[%s] metrics save failed", result_name)

    if selected_tasks == 0:
        raise RuntimeError(f"no tasks selected (only_task={args.only_task!r})")
    if not written and not errors:
        raise RuntimeError("no prediction files were written")
    if errors:
        raise RuntimeError("; ".join(errors))
    return written


def _select_groups(args: argparse.Namespace) -> list[dict]:
    groups = SERVER_GROUPS
    if args.only_group:
        all_groups = _all_server_groups()
        groups = [g for g in all_groups if g["name"] == args.only_group]
        if not groups:
            raise ValueError(
                f"unknown --only-group={args.only_group!r}; "
                f"expected one of {[g['name'] for g in all_groups]}"
            )
    elif args.start_group:
        group_names = [g["name"] for g in SERVER_GROUPS]
        if args.start_group not in group_names:
            raise ValueError(
                f"unknown --start-group={args.start_group!r}; "
                f"expected one of {group_names}"
            )
        groups = SERVER_GROUPS[group_names.index(args.start_group):]
    return groups


def _select_parallel_waves(args: argparse.Namespace) -> list[list[dict]]:
    waves = [[dict(group) for group in wave] for wave in PARALLEL_WAVES]
    flat_names = [group["name"] for wave in waves for group in wave]

    if args.only_group:
        for group in OPTIONAL_SERVER_GROUPS:
            if args.only_group == group["name"]:
                return [[dict(group)]]
        if args.only_group not in flat_names:
            raise ValueError(
                f"unknown --only-group={args.only_group!r}; "
                f"expected one of {flat_names + [g['name'] for g in OPTIONAL_SERVER_GROUPS]}"
            )
        return [
            [group for group in wave if group["name"] == args.only_group]
            for wave in waves
            if any(group["name"] == args.only_group for group in wave)
        ]

    if args.start_group:
        if args.start_group not in flat_names:
            raise ValueError(
                f"unknown --start-group={args.start_group!r}; expected one of {flat_names}"
            )
        allowed = set(flat_names[flat_names.index(args.start_group):])
        waves = [[group for group in wave if group["name"] in allowed] for wave in waves]
        waves = [wave for wave in waves if wave]

    return waves


def _analyze_sweep(args: argparse.Namespace, n_failed: int, overall_start: float) -> int:
    if n_failed:
        print(
            f"[warn] sweep finished with {n_failed} failure(s); see "
            f"{_failures_log_path(args)}",
            flush=True,
        )

    if not args.analyze:
        return 1 if n_failed else 0

    suffix = _sweep_suffix(args)
    out_metric = _summary_json_path(args)
    all_prediction_paths = sorted(PRED_DIR.glob(f"*.{args.split}.{suffix}.jsonl"))
    if not all_prediction_paths:
        if n_failed:
            log.warning("no prediction files to analyze (all models failed?)")
            return 1
        raise RuntimeError(f"no prediction files found for split={args.split} suffix={suffix}")
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "analyze_results.py"),
        "--runs",
        *[str(p) for p in all_prediction_paths],
        "--out",
        str(out_metric),
    ]
    print("[analyze]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(
        f"[done] {out_metric} total {(time.time() - overall_start)/60:.1f} min",
        flush=True,
    )
    return 1 if n_failed else 0


def _run_group_for_parallel(args: argparse.Namespace, group: dict) -> dict[str, list[Path]]:
    proc = None
    results: dict[str, list[Path]] = {}
    try:
        proc = launch_server(group, args.split)
        endpoint = _endpoint_for_port(int(group["port"]))
        for model_key in group["eval_models"]:
            result_name = group["served_name"]
            results[result_name] = evaluate_sweep_model(
                args,
                model_key,
                endpoint_override=endpoint,
                deployment_override=group["served_name"],
                result_name=result_name,
                save_metrics=False,
            )
        return results
    finally:
        terminate_server(proc)


def run_qwen_sweep(args: argparse.Namespace) -> int:
    run_base = setup_results_run(
        split=args.split,
        image_side=args.image_side,
        cache=args.cache,
    )
    print(f"[results] run_dir={run_base}", flush=True)

    groups = _select_groups(args)
    print(
        f"[schedule] split={args.split} image=img{args.image_side} "
        f"groups={[g['name'] for g in groups]} only_task={args.only_task}",
        flush=True,
    )

    overall_start = time.time()
    n_failed = 0
    for group in groups:
        gstart = time.time()
        kill_sglang()
        proc = None
        try:
            proc = launch_server(group, args.split)
        except Exception as exc:
            n_failed += 1
            err = f"server failed: {exc}"
            log.exception("[group] %s %s", group["name"], err)
            _record_sweep_failure(
                args, group=group["name"], model=None, stage="serve", error=err
            )
            print(
                f"[skip] group {group['name']}: {err} -> continue next group",
                flush=True,
            )
            if args.halt_on_error:
                return 1
            continue

        try:
            for model_key in group["eval_models"]:
                try:
                    evaluate_sweep_model(
                        args,
                        model_key,
                        deployment_override=group["served_name"],
                        result_name=group["served_name"],
                    )
                except Exception as exc:
                    n_failed += 1
                    err = str(exc)
                    log.exception("[model] %s failed", model_key)
                    _record_sweep_failure(
                        args,
                        group=group["name"],
                        model=model_key,
                        stage="eval",
                        error=err,
                    )
                    print(
                        f"[skip] {model_key}: {err} -> continue next model",
                        flush=True,
                    )
                    if args.halt_on_error:
                        return 1
        finally:
            terminate_server(proc)
        print(
            f"[group] {group['name']} done in {(time.time() - gstart)/60:.1f} min "
            f"(cum {(time.time() - overall_start)/60:.1f} min, failed_models={n_failed})",
            flush=True,
        )

    return _analyze_sweep(args, n_failed, overall_start)


def run_qwen_sweep_parallel(args: argparse.Namespace) -> int:
    run_base = setup_results_run(
        split=args.split,
        image_side=args.image_side,
        cache=args.cache,
    )
    print(f"[results] run_dir={run_base}", flush=True)

    waves = _select_parallel_waves(args)
    print(
        f"[schedule-parallel] split={args.split} image=img{args.image_side} "
        f"waves={[[g['name'] for g in wave] for wave in waves]} only_task={args.only_task}",
        flush=True,
    )

    overall_start = time.time()
    n_failed = 0
    # One stale cleanup before the parallel run; after that each lane owns its
    # process group so it must not kill other lanes' servers.
    kill_sglang()

    for wave_idx, wave in enumerate(waves, start=1):
        wstart = time.time()
        print(
            f"[wave] {wave_idx}/{len(waves)} start "
            f"groups={[g['name'] for g in wave]}",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=len(wave)) as pool:
            futures = {pool.submit(_run_group_for_parallel, args, group): group for group in wave}
            for fut in as_completed(futures):
                group = futures[fut]
                try:
                    group_results = fut.result()
                    for model_key, pred_paths in group_results.items():
                        try:
                            _save_model_metrics(args, model_key, pred_paths)
                        except Exception as exc:
                            n_failed += 1
                            err = f"metrics: {exc}"
                            log.exception("[model] %s metrics failed", model_key)
                            _record_sweep_failure(
                                args,
                                group=group["name"],
                                model=model_key,
                                stage="metrics",
                                error=err,
                            )
                            print(
                                f"[skip] {model_key}: {err} -> continue next model",
                                flush=True,
                            )
                            if args.halt_on_error:
                                return 1
                except Exception as exc:
                    n_failed += 1
                    err = str(exc)
                    log.exception("[group] %s failed", group["name"])
                    _record_sweep_failure(
                        args,
                        group=group["name"],
                        model=None,
                        stage="parallel_group",
                        error=err,
                    )
                    print(
                        f"[skip] group {group['name']}: {err} -> continue next group",
                        flush=True,
                    )
                    if args.halt_on_error:
                        return 1
        print(
            f"[wave] {wave_idx}/{len(waves)} done in {(time.time() - wstart)/60:.1f} min "
            f"(cum {(time.time() - overall_start)/60:.1f} min, failed={n_failed})",
            flush=True,
        )

    return _analyze_sweep(args, n_failed, overall_start)


def build_single_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="key in configs/models.yaml")
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--split", default="evogui_bench",
                   help="task split name (paper-facing default: evogui_bench)")
    p.add_argument("--task_file", default=None,
                   help="override input jsonl path")
    p.add_argument("--n", type=int, default=None,
                   help="cap number of instances (smoke tests)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--history_len", type=int, default=0,
                   help="memory ablation: # past screens to prepend")
    p.add_argument("--reflection", action="store_true",
                   help="apply reflection ablation (transition only)")
    p.add_argument("--task_config", default=str(ROOT / "configs" / "tasks.yaml"))
    p.add_argument("--model_config", default=str(ROOT / "configs" / "models.yaml"))
    p.add_argument("--image-side", type=int, choices=[512, 768, 1024], default=DEFAULT_IMAGE_SIDE)
    p.add_argument("--cache", action="store_true", help="enable image-side scoped cache")
    p.add_argument(
        "--resume-predictions",
        action="store_true",
        default=os.getenv("RESUME_PREDICTIONS", "0") == "1",
        help="append missing task_ids to an existing prediction jsonl instead of overwriting",
    )
    p.add_argument("--out", default=None, help="override output jsonl path")
    return p


def build_qwen_sweep_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="evogui_bench")
    p.add_argument("--image-side", type=int, choices=[512, 768, 1024], default=DEFAULT_IMAGE_SIDE)
    p.add_argument("--n", type=int, default=None, help="cap instances per task")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--cache", action="store_true", help="enable image-side scoped cache")
    p.add_argument("--model_config", default=str(ROOT / "configs" / "models.yaml"))
    p.add_argument("--start-group", default=_env_opt("START_GROUP"))
    p.add_argument("--only-group", default=_env_opt("ONLY_GROUP"))
    p.add_argument("--only-task", default=_env_opt("ONLY_TASK"), choices=TASKS)
    p.add_argument(
        "--no-analyze",
        dest="analyze",
        action="store_false",
        help="skip aggregate JSON metrics after all models finish",
    )
    p.add_argument(
        "--metrics-csv",
        default=None,
        help="leaderboard CSV path (one row appended after each model)",
    )
    p.add_argument(
        "--halt-on-error",
        action="store_true",
        help="stop entire sweep on first model/group failure (default: continue)",
    )
    p.set_defaults(analyze=True, halt_on_error=False)
    return p


def main() -> int:
    # Keep the old single-task CLI working while adding a subcommand for sweeps.
    if len(sys.argv) > 1 and sys.argv[1] == "qwen-sweep-parallel":
        parser = build_qwen_sweep_parser()
        args = parser.parse_args(sys.argv[2:])
        return run_qwen_sweep_parallel(args)
    if len(sys.argv) > 1 and sys.argv[1] == "qwen-sweep":
        parser = build_qwen_sweep_parser()
        args = parser.parse_args(sys.argv[2:])
        return run_qwen_sweep(args)
    if len(sys.argv) > 1 and sys.argv[1] == "single":
        parser = build_single_parser()
        args = parser.parse_args(sys.argv[2:])
        return run_single(args)

    parser = build_single_parser()
    args = parser.parse_args()
    return run_single(args)


if __name__ == "__main__":
    raise SystemExit(main())
