"""T2 action prediction prompts (inverse world modeling)."""
from __future__ import annotations

import json
import re
from typing import Any


_SYSTEM = (
    "You are an expert evaluator of GUI screenshots. "
    "Given two consecutive screens of a user session, you will infer the "
    "single user action that caused the change. Answer in the requested JSON "
    "format only."
)

_USER_TEMPLATE = (
    "Below are two screenshots. The first is BEFORE the user's action, the "
    "second is AFTER the action.\n\n"
    "Pick the single user action that most likely caused the change, from "
    "this exact set:\n"
    "  {options}\n\n"
    "If the action is `type`, also predict the EXACT typed text (the string "
    "the user typed into the focused field).\n"
    "If the action is `select`, also predict the EXACT option chosen from the "
    "dropdown / radio group.\n"
    "If the action is `click`, set the value to an empty string.\n\n"
    "{instr_clause}"
    "Reason briefly about visible differences (cursor / focus / new content / "
    "URL change / dialog appearance) before committing.\n\n"
    "Answer with a single JSON object:\n"
    '  {{"action": "<one option>", "value": "<typed/selected text or empty>", '
    '"confidence": <0..1>}}\n'
    "Output only the JSON."
)


def build_action_messages(
    instance: dict[str, Any],
    history_screens: list[str] | None = None,
) -> list[dict[str, Any]]:
    instr = instance.get("instruction")
    instr_clause = (
        f'The user goal was: "{instr}".\n\n' if instr else ""
    )
    options = instance["options"]
    user_text = _USER_TEMPLATE.format(
        options=", ".join(options), instr_clause=instr_clause
    )

    content: list[Any] = [user_text]

    # Optional memory ablation: prepend past screens.
    if history_screens:
        content.append("\nFor context, here are the previous screens (oldest first):")
        for h in history_screens:
            content.append({"image_path": h})

    content.extend([
        "\nBefore (screen_t):",
        {"image_path": instance["screen_t"]},
        "\nAfter (screen_t+1):",
        {"image_path": instance["screen_tp1"]},
    ])

    return [
        {"role": "system", "content": [_SYSTEM]},
        {"role": "user", "content": content},
    ]


def parse_action_response(
    text: str, vocab: list[str]
) -> tuple[str | None, str | None, float]:
    """Return (action, value, confidence). value is None if not provided."""
    text = (text or "").strip()
    m = re.search(r"\{[\s\S]*?\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            act = str(obj.get("action", "")).strip().lower()
            val = obj.get("value")
            val = val.strip() if isinstance(val, str) else val
            conf = float(obj.get("confidence", 0.0))
            if act in vocab:
                return act, (val if val else None), conf
        except Exception:
            pass
    # Fallback: substring match against vocab; cannot recover value reliably.
    lower = text.lower()
    for v in vocab:
        if v in lower:
            return v, None, 0.0
    return None, None, 0.0
