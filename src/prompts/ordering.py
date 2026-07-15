"""T1 ordering prompts."""
from __future__ import annotations

import json
import re
from typing import Any


_SYSTEM = (
    "You are an expert evaluator of GUI screenshots. "
    "You will reason carefully about temporal causality between screens, "
    "and answer in the requested JSON format only."
)

_USER_TEMPLATE = (
    "I will show you {k} screenshots from the same user session, but presented "
    "in SHUFFLED order. Each screenshot is labeled by its position in the "
    "shuffled sequence (1, 2, ..., {k}).\n\n"
    "Your job: recover the chronological order of these screenshots — i.e. "
    "which one happened first, second, etc.\n\n"
    "Think step by step about UI affordances, what action would plausibly "
    "lead from one screen to the next, and the user's apparent goal"
    "{instr_clause}.\n\n"
    "Respond with a single JSON object:\n"
    '  {{"order": [<position-of-screen-1st>, <position-of-screen-2nd>, ...]}}\n'
    "where positions are integers from 1 to {k}, each used exactly once.\n"
    "Output only the JSON, no markdown, no commentary."
)


def build_ordering_messages(instance: dict[str, Any]) -> list[dict[str, Any]]:
    k = instance["k"]
    instr = instance.get("instruction")
    instr_clause = f' (the user goal was: "{instr}")' if instr else ""
    user_text = _USER_TEMPLATE.format(k=k, instr_clause=instr_clause)

    content: list[Any] = [user_text]
    for idx, p in enumerate(instance["screen_paths_shuffled"], start=1):
        content.append(f"\nShuffled position {idx}:")
        content.append({"image_path": p})

    return [
        {"role": "system", "content": [_SYSTEM]},
        {"role": "user", "content": content},
    ]


_JSON_RE = re.compile(r"\{[^{}]*\"order\"\s*:\s*\[[^\[\]]*\][^{}]*\}", re.S)


def parse_ordering_response(text: str, k: int) -> list[int] | None:
    """Return a 0-indexed permutation suitable for comparison with `true_order`,
    or None if unparseable."""
    text = (text or "").strip()
    m = _JSON_RE.search(text) or re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    order = obj.get("order")
    if not isinstance(order, list) or len(order) != k:
        return None
    try:
        order_int = [int(x) - 1 for x in order]
    except Exception:
        return None
    if sorted(order_int) != list(range(k)):
        return None
    return order_int
