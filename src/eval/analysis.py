"""Failure-mode tagging.

We define a small taxonomy of failure modes (per the paper outline) and a
heuristic tagger that bins each failure record into one. This is for the
qualitative gallery + Tab 2 counts; not a model-trained classifier.

The heuristics are intentionally crude; the *manual* failure-analysis pass on
Day 7 refines them.
"""
from __future__ import annotations

from collections import Counter
from typing import Any


FAILURE_MODES = (
    "attention_drift",
    "ocr_shortcut",
    "no_future_modeling",
    "loading_state_blind",
    "dialog_hallucination",
    "format_violation",
    "other",
)


_OCR_HINTS = ("button", "label", "text says", "the word", "reads ", "OCR")
_DIALOG_HINTS = ("dialog", "popup", "modal", "alert", "confirm")
_LOADING_HINTS = ("loading", "spinner", "progress")


def tag_failure(record: dict[str, Any], task: str) -> str:
    """Assign one failure tag based on `raw_text` heuristics + correctness.

    Pre-condition: caller knows record is a *failure* (pred != gold).
    """
    if record.get("pred") is None:
        return "format_violation"

    text = (record.get("raw_text") or "").lower()

    # Forward-modeling failure on a long-skip negative is the prototypical
    # "no future modeling" mistake.
    if task == "transition":
        if record.get("neg_kind") == "long_skip":
            return "no_future_modeling"
        if any(h in text for h in _DIALOG_HINTS):
            return "dialog_hallucination"
        if any(h in text for h in _LOADING_HINTS):
            return "loading_state_blind"
        if any(h in text for h in _OCR_HINTS):
            return "ocr_shortcut"

    if task == "action_prediction":
        if any(h in text for h in _OCR_HINTS):
            return "ocr_shortcut"
        if "scroll" in text and record.get("gold") != "scroll":
            return "attention_drift"

    if task == "ordering":
        # Most ordering failures are about not modeling causality —
        # bucket as no_future_modeling unless an obvious shortcut is visible.
        if any(h in text for h in _OCR_HINTS):
            return "ocr_shortcut"
        return "no_future_modeling"

    return "other"


def tag_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add `failure_mode` field for incorrect records; None for correct ones."""
    out = []
    for r in records:
        is_fail = r.get("pred") != r.get("gold") or r.get("pred") is None
        tag = tag_failure(r, r.get("task", "")) if is_fail else None
        out.append({**r, "failure_mode": tag})
    return out


def failure_distribution(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Return {task: {mode: count}} for failures only."""
    by_task: dict[str, Counter] = {}
    for r in records:
        if r.get("failure_mode") is None:
            continue
        by_task.setdefault(r["task"], Counter())[r["failure_mode"]] += 1
    return {t: dict(c) for t, c in by_task.items()}
