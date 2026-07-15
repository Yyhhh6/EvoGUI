"""Deterministic offline model used only by the synthetic demo and tests."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .base import BaseVLM, Message, ModelOutput


class FakeVLM(BaseVLM):
    """Return answers encoded in synthetic fixture file names.

    This class never opens an image and is not a benchmark baseline. It exists
    to exercise the real prompt, runner, parser, prediction and metric path
    without network access, model weights or restricted datasets.
    """

    def __init__(self, name: str = "fake-vlm", cfg: dict[str, Any] | None = None):
        super().__init__(
            name=name,
            cfg={
                "deployment": "offline",
                "max_image_side": 512,
                "max_output_tokens": 128,
                "temperature": 0.0,
                "request_timeout_s": 5,
                "max_retries": 1,
                **(cfg or {}),
            },
        )

    @staticmethod
    def _image_names(messages: list[Message]) -> list[str]:
        names: list[str] = []
        for message in messages:
            for chunk in message.get("content", []):
                if isinstance(chunk, dict) and "image_path" in chunk:
                    names.append(Path(chunk["image_path"]).stem)
        return names

    @staticmethod
    def _prompt_text(messages: list[Message]) -> str:
        return "\n".join(
            chunk
            for message in messages
            for chunk in message.get("content", [])
            if isinstance(chunk, str)
        )

    def _call(self, messages: list[Message]) -> ModelOutput:
        names = self._image_names(messages)
        prompt = self._prompt_text(messages)

        if "SHUFFLED order" in prompt:
            numbered: list[tuple[int, int]] = []
            for position, name in enumerate(names, start=1):
                match = re.search(r"step_(\d+)", name)
                if match is None:
                    raise ValueError(f"Synthetic ordering name lacks step index: {name}")
                numbered.append((int(match.group(1)), position))
            payload = {"order": [position for _, position in sorted(numbered)]}
        elif "first is BEFORE" in prompt:
            marker = next((name for name in names if name.startswith("after_")), "")
            match = re.fullmatch(r"after_(click|type|select)(?:_(.*))?", marker)
            if match is None:
                raise ValueError(f"Synthetic action marker is invalid: {marker}")
            action = match.group(1)
            value = (match.group(2) or "").replace("-", " ")
            payload = {"action": action, "value": value, "confidence": 1.0}
        elif "candidate 'next' screens" in prompt:
            candidates = names[1:]
            try:
                answer = candidates.index("candidate_positive")
            except ValueError as exc:
                raise ValueError("Synthetic transition has no positive candidate") from exc
            payload = {"answer": chr(ord("A") + answer), "confidence": 1.0}
        else:
            raise ValueError("FakeVLM received an unknown prompt")

        text = json.dumps(payload)
        return ModelOutput(text=text, completion_tokens=len(text.split()))
