"""Evaluation runner.

Reads a task jsonl, builds prompts, calls the model with retry + on-disk
cache, parses responses, writes a predictions jsonl.

Caching key = (model_name, prompt_hash). Reruns are free as long as prompts
don't change.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from ..data.trajectory import ACTION_VOCAB
from ..models.base import BaseVLM, ModelOutput
from ..prompts import (
    build_action_messages,
    build_ordering_messages,
    build_transition_messages,
    parse_action_response,
    parse_ordering_response,
    parse_transition_response,
    wrap_with_reflection,
)


log = logging.getLogger(__name__)


# ───────── Caching ─────────

class DiskCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _key_path(self, key: str) -> Path:
        return self.root / f"{key[:2]}/{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        p = self._key_path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except Exception:
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        p = self._key_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))


def _hash_messages(model_name: str, messages: list[dict[str, Any]]) -> str:
    """Hash includes model name + textual content + image paths (not pixels).

    If you change image preprocessing, bump this version string to invalidate.
    """
    h = hashlib.sha256()
    h.update(b"v1::")
    h.update(model_name.encode())
    for m in messages:
        h.update(b"\x00")
        h.update(m["role"].encode())
        for chunk in m["content"]:
            if isinstance(chunk, str):
                h.update(b"T")
                h.update(chunk.encode())
            elif isinstance(chunk, dict) and "image_path" in chunk:
                h.update(b"I")
                h.update(chunk["image_path"].encode())
    return h.hexdigest()


# ───────── Single-instance call ─────────

class TransientError(Exception):
    pass


def _retryable_call(model: BaseVLM, messages: list[dict[str, Any]]) -> ModelOutput:
    @retry(
        reraise=True,
        retry=retry_if_exception_type((TransientError, TimeoutError)),
        stop=stop_after_attempt(model.max_retries),
        wait=wait_random_exponential(min=1, max=20),
    )
    def _go() -> ModelOutput:
        try:
            return model(messages)
        except Exception as e:  # treat any exception from provider as transient
            raise TransientError(str(e))
    return _go()


def _cached_call(
    model: BaseVLM, cache: DiskCache | None, messages: list[dict[str, Any]]
) -> ModelOutput:
    key = _hash_messages(model.name, messages)
    if cache is not None:
        hit = cache.get(key)
        if hit is not None:
            return ModelOutput(**hit)
    out = _retryable_call(model, messages)
    if cache is not None:
        cache.put(key, out.__dict__)
    return out


# ───────── Per-task glue ─────────

def _provider_fields(out: ModelOutput, model: BaseVLM) -> dict[str, Any]:
    raw = out.raw or {}
    return {
        "provider_status": raw.get("status"),
        "provider_incomplete_details": raw.get("incomplete_details"),
        "provider_output_exhausted": raw.get("output_exhausted"),
        "max_output_tokens": raw.get("max_output_tokens", model.max_output_tokens),
    }


def _diagnose_null_prediction(
    *,
    task: str,
    text: str,
    out: ModelOutput,
    model: BaseVLM,
    expected_len: int | None = None,
    vocab: list[str] | None = None,
) -> dict[str, Any]:
    stripped = (text or "").strip()
    fields = _provider_fields(out, model)
    fields["parse_status"] = "ok"
    if stripped:
        fields["raw_text_preview"] = stripped[:300]
    if stripped == "":
        if out.completion_tokens >= model.max_output_tokens:
            reason = "max_output_tokens_exhausted_empty_output"
            detail = (
                "Provider returned no extractable text after using the full "
                "max_output_tokens budget."
            )
        else:
            reason = "empty_output"
            detail = "Provider returned no extractable text."
        fields.update({"parse_status": "null", "parse_reason": reason, "parse_detail": detail})
        return fields

    m = re.search(r"\{[\s\S]*?\}", stripped)
    if not m:
        fields.update({
            "parse_status": "null",
            "parse_reason": "no_json_object",
            "parse_detail": "No JSON object found in model text.",
        })
        return fields
    try:
        obj = json.loads(m.group(0))
    except Exception as exc:
        fields.update({
            "parse_status": "null",
            "parse_reason": "invalid_json",
            "parse_detail": str(exc),
        })
        return fields

    if task == "ordering":
        order = obj.get("order")
        if not isinstance(order, list):
            reason = "missing_order"
            detail = "JSON object does not contain an order list."
        elif expected_len is not None and len(order) != expected_len:
            reason = "wrong_order_length"
            detail = f"Expected {expected_len} items, got {len(order)}."
        else:
            try:
                order_int = [int(x) - 1 for x in order]
                if expected_len is not None and sorted(order_int) != list(range(expected_len)):
                    reason = "invalid_order_permutation"
                    detail = f"Order is not a 1..{expected_len} permutation: {order!r}."
                else:
                    reason = "parser_rejected_ordering"
                    detail = "Ordering parser returned null for an otherwise JSON-looking response."
            except Exception as exc:
                reason = "non_integer_order"
                detail = str(exc)
    elif task == "action_prediction":
        action = str(obj.get("action", "")).strip().lower()
        if not action:
            reason = "missing_action"
            detail = "JSON object does not contain an action."
        elif vocab is not None and action not in vocab:
            reason = "action_not_in_vocab"
            detail = f"Action {action!r} not in {vocab!r}."
        else:
            reason = "parser_rejected_action"
            detail = "Action parser returned null for an otherwise JSON-looking response."
    elif task == "transition":
        ans = str(obj.get("answer", "")).strip().upper()
        if not ans:
            reason = "missing_answer"
            detail = "JSON object does not contain an answer."
        elif expected_len is not None and not (
            len(ans) == 1 and "A" <= ans <= chr(ord("A") + expected_len - 1)
        ):
            reason = "answer_out_of_range"
            detail = f"Answer {ans!r} outside A..{chr(ord('A') + expected_len - 1)}."
        else:
            reason = "parser_rejected_transition"
            detail = "Transition parser returned null for an otherwise JSON-looking response."
    else:
        reason = "parser_rejected"
        detail = "Parser returned null."
    fields.update({"parse_status": "null", "parse_reason": reason, "parse_detail": detail})
    return fields


def _process_ordering(
    inst: dict[str, Any], model: BaseVLM, cache: DiskCache | None
) -> dict[str, Any]:
    msgs = build_ordering_messages(inst)
    out = _cached_call(model, cache, msgs)
    pred = parse_ordering_response(out.text, k=inst["k"])
    rec = {
        "task_id": inst["task_id"],
        "task": "ordering",
        "model": model.name,
        "pred": pred,
        "gold": inst["true_order"],
        "k": inst["k"],
        "raw_text": out.text,
        "tokens_in": out.prompt_tokens,
        "tokens_out": out.completion_tokens,
    }
    if pred is None:
        rec.update(_diagnose_null_prediction(
            task="ordering",
            text=out.text,
            out=out,
            model=model,
            expected_len=inst["k"],
        ))
    return rec


def _process_action(
    inst: dict[str, Any],
    model: BaseVLM,
    cache: DiskCache | None,
    history_screens: list[str] | None,
) -> dict[str, Any]:
    msgs = build_action_messages(inst, history_screens=history_screens)
    out = _cached_call(model, cache, msgs)
    pred_action, pred_value, conf = parse_action_response(out.text, list(ACTION_VOCAB))
    rec = {
        "task_id": inst["task_id"],
        "task": "action_prediction",
        "model": model.name,
        # `pred` / `gold` keep the action class for backwards-compat with
        # generic metrics; value sub-task is recorded on side fields.
        "pred": pred_action,
        "gold": inst.get("gold_action") or inst.get("action"),
        "pred_value": pred_value,
        "gold_value": inst.get("gold_value"),
        "value_required": bool(inst.get("value_required", False)),
        "confidence": conf,
        "history_len": len(history_screens or []),
        "raw_text": out.text,
        "tokens_in": out.prompt_tokens,
        "tokens_out": out.completion_tokens,
    }
    if pred_action is None:
        rec.update(_diagnose_null_prediction(
            task="action_prediction",
            text=out.text,
            out=out,
            model=model,
            vocab=list(ACTION_VOCAB),
        ))
    return rec


def _process_transition(
    inst: dict[str, Any],
    model: BaseVLM,
    cache: DiskCache | None,
    history_screens: list[str] | None,
    use_reflection: bool,
) -> dict[str, Any]:
    n_cands = len(inst["candidates"])
    msgs = build_transition_messages(inst, history_screens=history_screens)

    def _call(m):
        return _cached_call(model, cache, m)

    if use_reflection:
        final, first = wrap_with_reflection(_call, msgs)
        first_pred, _ = parse_transition_response(first.text, n_cands)
        final_pred, conf = parse_transition_response(final.text, n_cands)
        rec = {
            "task_id": inst["task_id"],
            "task": "transition",
            "variant": inst.get("variant"),
            "model": model.name,
            "pred": final_pred,
            "first_pred": first_pred,
            "gold": inst["label"],
            "confidence": conf,
            "neg_kind": inst.get("neg_kind"),
            "history_len": len(history_screens or []),
            "raw_text_first": first.text,
            "raw_text": final.text,
            "tokens_in": first.prompt_tokens + final.prompt_tokens,
            "tokens_out": first.completion_tokens + final.completion_tokens,
            "reflection": True,
        }
        if final_pred is None:
            rec.update(_diagnose_null_prediction(
                task="transition",
                text=final.text,
                out=final,
                model=model,
                expected_len=n_cands,
            ))
        return rec

    out = _cached_call(model, cache, msgs)
    pred, conf = parse_transition_response(out.text, n_cands)
    rec = {
        "task_id": inst["task_id"],
        "task": "transition",
        "variant": inst.get("variant"),
        "model": model.name,
        "pred": pred,
        "gold": inst["label"],
        "confidence": conf,
        "neg_kind": inst.get("neg_kind"),
        "history_len": len(history_screens or []),
        "raw_text": out.text,
        "tokens_in": out.prompt_tokens,
        "tokens_out": out.completion_tokens,
    }
    if pred is None:
        rec.update(_diagnose_null_prediction(
            task="transition",
            text=out.text,
            out=out,
            model=model,
            expected_len=n_cands,
        ))
    return rec


_TASK_PROCESSORS: dict[str, Callable[..., dict[str, Any]]] = {
    "ordering": _process_ordering,
    "action_prediction": _process_action,
    "transition": _process_transition,
}


def _failure_record(
    inst: dict[str, Any],
    task: str,
    model_name: str,
    error: Exception,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "task_id": inst.get("task_id"),
        "task": task,
        "model": model_name,
        "pred": None,
        "error": str(error),
    }
    if task == "ordering":
        rec.update({"gold": inst.get("true_order"), "k": inst.get("k")})
    elif task == "action_prediction":
        rec.update({
            "gold": inst.get("gold_action") or inst.get("action"),
            "gold_value": inst.get("gold_value"),
            "value_required": bool(inst.get("value_required", False)),
        })
    elif task == "transition":
        rec.update({
            "gold": inst.get("label"),
            "variant": inst.get("variant"),
            "neg_kind": inst.get("neg_kind"),
        })
    else:
        rec["gold"] = None
    return rec


# ───────── Public entry point ─────────

def run_eval(
    task: str,
    instances_path: str | Path,
    model: BaseVLM,
    out_path: str | Path,
    cache_dir: str | Path | None = None,
    n_workers: int = 4,
    limit: int | None = None,
    history_len: int = 0,
    use_reflection: bool = False,
    resume_predictions: bool = False,
) -> str:
    """Run `model` on `instances_path`, write predictions to `out_path`.

    `history_len` and `use_reflection` are no-ops for tasks that don't use them.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache = DiskCache(cache_dir) if cache_dir else None

    instances = []
    with open(instances_path) as f:
        for line in f:
            line = line.strip()
            if line:
                instances.append(json.loads(line))
    if limit is not None:
        instances = instances[:limit]

    skipped_existing = 0
    if resume_predictions and out_path.exists():
        seen_task_ids: set[str] = set()
        with out_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                task_id = rec.get("task_id")
                if task_id:
                    seen_task_ids.add(str(task_id))
        before = len(instances)
        instances = [inst for inst in instances if str(inst.get("task_id")) not in seen_task_ids]
        skipped_existing = before - len(instances)
        log.info(
            "Resume mode for %s: skipped %d existing records from %s",
            task,
            skipped_existing,
            out_path,
        )

    if task not in _TASK_PROCESSORS:
        raise ValueError(f"Unknown task: {task}")
    processor = _TASK_PROCESSORS[task]

    # Build kwargs per task.
    def _kw(inst: dict[str, Any]) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": model, "cache": cache}
        if task in ("action_prediction", "transition"):
            # Memory ablation: prepend last `history_len` screens of the
            # source trajectory if available in the instance.
            kw["history_screens"] = inst.get("history_screens", [])[-history_len:] \
                if history_len > 0 else None
        if task == "transition":
            kw["use_reflection"] = use_reflection
        return kw

    started = time.time()
    n_done = 0
    n_fail = 0
    mode = "a" if resume_predictions else "w"
    with out_path.open(mode) as out_f:
        # ThreadPool: providers' SDKs are mostly I/O bound, so threads
        # outperform asyncio for this workload and need fewer changes per
        # provider.
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {
                pool.submit(processor, inst, **_kw(inst)): inst for inst in instances
            }
            progress = tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"{model.name}:{task}",
                unit="req",
            )
            for fut in progress:
                inst = futures[fut]
                try:
                    rec = fut.result()
                except Exception as e:
                    log.warning("instance %s failed: %s", inst.get("task_id"), e)
                    n_fail += 1
                    rec = _failure_record(inst, task, model.name, e)
                if rec.get("pred") is None:
                    log.warning(
                        "null prediction task=%s task_id=%s reason=%s "
                        "tokens_out=%s max_output_tokens=%s provider_status=%s "
                        "incomplete=%s raw_preview=%r",
                        task,
                        rec.get("task_id"),
                        rec.get("parse_reason") or rec.get("error") or "unknown",
                        rec.get("tokens_out"),
                        rec.get("max_output_tokens"),
                        rec.get("provider_status"),
                        rec.get("provider_incomplete_details"),
                        (rec.get("raw_text") or "")[:160],
                    )
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                # Long API runs should be inspectable and recoverable while running.
                out_f.flush()
                n_done += 1
                progress.set_postfix(fail=n_fail, elapsed=f"{time.time() - started:.1f}s")

    log.info(
        "Wrote %s (%d records, %d failures, %.1fs)",
        out_path, n_done + skipped_existing, n_fail, time.time() - started,
    )
    return str(out_path)
