"""Volcengine Ark vision wrapper using the OpenAI Responses API."""
from __future__ import annotations

import base64
import io
import os
from typing import Any

from PIL import Image

from .base import BaseVLM, Message, ModelOutput


def _json_safe(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _encode_image_data_url(path: str, max_side: int) -> str:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_output_text(resp: Any) -> str:
    text = getattr(resp, "output_text", None)
    if text:
        return text

    data = resp.model_dump() if hasattr(resp, "model_dump") else {}
    parts: list[str] = []
    stack: list[Any] = [data.get("output", [])]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            typ = item.get("type")
            if typ in {"output_text", "text"} and item.get("text"):
                parts.append(str(item["text"]))
            # Some Ark Responses payloads put generated text under fields like
            # `content`, `message`, or nested output items rather than exposing
            # the SDK's `output_text` convenience property.
            for key in ("content", "message", "output", "items"):
                if key in item:
                    stack.append(item[key])
        elif isinstance(item, list):
            stack.extend(reversed(item))
    return "\n".join(parts)


def _compact_prompt_text(text: str) -> str:
    """Ark counts hidden/structured generation against output tokens, so avoid
    prompt wording that asks for visible step-by-step reasoning."""
    replacements = {
        "Think step by step about UI affordances, what action would plausibly "
        "lead from one screen to the next, and the user's apparent goal": (
            "Infer the answer from visible UI state changes"
        ),
        "Reason briefly about visible differences (cursor / focus / new content / "
        "URL change / dialog appearance) before committing.\n\n": (
            "Use visible differences only internally. Do not write reasoning.\n\n"
        ),
        "Think about which UI elements are visible and clickable in the starting "
        "screen, and what their immediate effect would be. Reject candidates "
        "that imply multiple navigation steps, a different page entirely, or a "
        "state that requires intermediate screens to appear first.\n\n": (
            "Decide directly from the visible UI state. Reject candidates that require "
            "multiple steps, a different page, or intermediate screens.\n\n"
        ),
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    if "Output only the JSON" in text:
        text += "\nReturn one compact JSON object only. Do not include reasoning."
    return text


class ArkVLModel(BaseVLM):
    """OpenAI-compatible wrapper for Ark multimodal Responses models."""

    def __init__(self, name: str, cfg: dict[str, Any]):
        super().__init__(name, cfg)
        from openai import OpenAI

        api_env = cfg.get("api_env", "ARK_API_KEY")
        api_key = os.environ.get(api_env or "")
        if not api_key:
            raise RuntimeError(f"Missing API key. Please export {api_env}=...")
        self.client = OpenAI(
            base_url=cfg.get("endpoint", "https://ark.cn-beijing.volces.com/api/v3"),
            api_key=api_key,
            timeout=self.timeout_s,
        )

    def _to_responses_input(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            content: list[dict[str, Any]] = []
            for chunk in msg["content"]:
                if isinstance(chunk, str):
                    content.append({"type": "input_text", "text": _compact_prompt_text(chunk)})
                elif isinstance(chunk, dict) and "image_path" in chunk:
                    content.append({
                        "type": "input_image",
                        "image_url": _encode_image_data_url(
                            chunk["image_path"],
                            self.max_image_side,
                        ),
                    })
                else:
                    raise ValueError(f"Unsupported content chunk: {chunk!r}")
            out.append({"role": msg["role"], "content": content})
        return out

    def _call(self, messages: list[Message]) -> ModelOutput:
        kwargs: dict[str, Any] = {
            "model": self.deployment,
            "input": self._to_responses_input(messages),
            "max_output_tokens": self.max_output_tokens,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        response_format = self.cfg.get("response_format")
        if response_format:
            kwargs["text"] = {"format": response_format}
        extra_body = self.cfg.get("extra_body")
        if extra_body:
            kwargs["extra_body"] = extra_body

        resp = self.client.responses.create(**kwargs)
        usage = getattr(resp, "usage", None)
        text = _extract_output_text(resp)
        completion_tokens = getattr(usage, "output_tokens", 0) or 0
        return ModelOutput(
            text=text,
            prompt_tokens=getattr(usage, "input_tokens", 0) or 0,
            completion_tokens=completion_tokens,
            raw={
                "id": getattr(resp, "id", None),
                "status": getattr(resp, "status", None),
                "incomplete_details": _json_safe(getattr(resp, "incomplete_details", None)),
                "max_output_tokens": self.max_output_tokens,
                "output_exhausted": bool(completion_tokens >= self.max_output_tokens),
            },
        )
