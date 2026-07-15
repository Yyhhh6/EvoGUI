"""Prompt templates per task. Keep them short, deterministic, and parseable.

Each `build_<task>_messages(instance, **opts)` returns a list of generic
messages in the format expected by `src/models/base.py`. The runner then hands
these to whichever VLM wrapper.
"""
from .ordering import build_ordering_messages, parse_ordering_response
from .action import build_action_messages, parse_action_response
from .transition import build_transition_messages, parse_transition_response
from .reflection import wrap_with_reflection, build_reflection_messages

__all__ = [
    "build_ordering_messages",
    "parse_ordering_response",
    "build_action_messages",
    "parse_action_response",
    "build_transition_messages",
    "parse_transition_response",
    "wrap_with_reflection",
    "build_reflection_messages",
]
