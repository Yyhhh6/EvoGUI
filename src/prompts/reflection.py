"""Reflection ablation: a 2-stage 'are you sure?' wrapper.

The first call goes through the normal task prompt; if reflection is enabled,
we then send a second call that includes the model's first answer plus a
challenge prompt and take the second answer as final.
"""
from __future__ import annotations

from typing import Any


_REFLECTION_PROMPT = (
    "You previously answered the question above. Before committing, please "
    "reconsider:\n"
    "  1. Re-examine the visible UI elements in the starting screen. Which "
    "are actually clickable / typeable? What single action could each "
    "trigger?\n"
    "  2. Consider whether your candidate next-state actually requires "
    "intermediate screens you wouldn't see in one step (e.g. a confirmation "
    "dialog, a load page, or a different tab).\n"
    "  3. If unsure, prefer the more conservative answer.\n\n"
    "Now produce your FINAL answer in the same JSON format as before. "
    "Output only the JSON."
)


def build_reflection_messages(
    base_messages: list[dict[str, Any]],
    first_answer_text: str,
) -> list[dict[str, Any]]:
    """Append the previous assistant answer + the reflection challenge."""
    msgs = list(base_messages)
    msgs.append({"role": "assistant", "content": [first_answer_text]})
    msgs.append({"role": "user", "content": [_REFLECTION_PROMPT]})
    return msgs


def wrap_with_reflection(
    model_call,
    base_messages: list[dict[str, Any]],
):
    """Convenience helper: run base call, then a reflection call.

    `model_call(messages) -> ModelOutput`.
    Returns (final_output, first_output) so the runner can log both.
    """
    first = model_call(base_messages)
    refined_msgs = build_reflection_messages(base_messages, first.text)
    final = model_call(refined_msgs)
    return final, first
