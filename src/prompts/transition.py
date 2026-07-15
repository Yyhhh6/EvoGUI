"""T3 impossible transition / forward world modeling prompts."""
from __future__ import annotations

import json
import re
from typing import Any


_SYSTEM = (
    "You are an expert evaluator of GUI screenshots. "
    "Given a starting screen and one or more candidate next screens, decide "
    "which candidate could be reached from the starting screen by a single "
    "user action (e.g. one click, one scroll, one keystroke). Answer in the "
    "requested JSON format only."
)

_PAIRWISE_TEMPLATE = (
    "Below is a starting screen, then two candidate 'next' screens labeled "
    "A and B. Exactly one of A and B is reachable from the starting screen "
    "by a SINGLE action (one click, one type, one scroll, one back, etc.). "
    "The other is NOT reachable in one step.\n\n"
    "{instr_clause}"
    "Think about which UI elements are visible and clickable in the starting "
    "screen, and what their immediate effect would be. Reject candidates "
    "that imply multiple navigation steps, a different page entirely, or a "
    "state that requires intermediate screens to appear first.\n\n"
    "Answer with a JSON object:\n"
    '  {{"answer": "A" | "B", "confidence": <0..1>}}\n'
    "Output only the JSON."
)

_ONE_OF_N_TEMPLATE = (
    "Below is a starting screen, then {n} candidate 'next' screens labeled "
    "{labels}. Exactly one candidate is reachable from the starting screen "
    "by a SINGLE action. The others are NOT reachable in one step.\n\n"
    "{instr_clause}"
    "Answer with a JSON object:\n"
    '  {{"answer": "<label>", "confidence": <0..1>}}\n'
    "Output only the JSON."
)


def _label(i: int) -> str:
    return chr(ord("A") + i)


def build_transition_messages(
    instance: dict[str, Any],
    history_screens: list[str] | None = None,
) -> list[dict[str, Any]]:
    cands = instance["candidates"]
    n = len(cands)
    instr = instance.get("instruction")
    instr_clause = f'The user goal was: "{instr}".\n\n' if instr else ""

    if n == 2:
        user_text = _PAIRWISE_TEMPLATE.format(instr_clause=instr_clause)
    else:
        labels = ", ".join(_label(i) for i in range(n))
        user_text = _ONE_OF_N_TEMPLATE.format(n=n, labels=labels, instr_clause=instr_clause)

    content: list[Any] = [user_text]

    if history_screens:
        content.append("\nFor context, here are the previous screens (oldest first):")
        for h in history_screens:
            content.append({"image_path": h})

    content.extend([
        "\nStarting screen (screen_t):",
        {"image_path": instance["screen_t"]},
    ])
    for i, c in enumerate(cands):
        content.extend([f"\nCandidate {_label(i)}:", {"image_path": c}])

    return [
        {"role": "system", "content": [_SYSTEM]},
        {"role": "user", "content": content},
    ]


def parse_transition_response(text: str, n_candidates: int) -> tuple[int | None, float]:
    """Return (predicted candidate index, confidence) or (None, 0.0)."""
    text = (text or "").strip()
    m = re.search(r"\{[\s\S]*?\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            ans = str(obj.get("answer", "")).strip().upper()
            conf = float(obj.get("confidence", 0.0))
            if len(ans) == 1 and "A" <= ans <= chr(ord("A") + n_candidates - 1):
                return ord(ans) - ord("A"), conf
        except Exception:
            pass
    # Fallback: first capital letter A..(A+n-1) appearing in text.
    for ch in text.upper():
        if "A" <= ch <= chr(ord("A") + n_candidates - 1):
            return ord(ch) - ord("A"), 0.0
    return None, 0.0
