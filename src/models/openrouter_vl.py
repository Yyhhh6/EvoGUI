"""OpenRouter multimodal wrapper using OpenAI-compatible chat completions."""
from __future__ import annotations

import base64
import io
import os
from typing import Any

from PIL import Image

from .base import BaseVLM, Message, ModelOutput


_REASONING_REQUIRED = "Reasoning is mandatory for this endpoint and cannot be disabled"


def _encode_image_data_url(path: str, max_side: int) -> str:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _compact_prompt_text(text: str) -> str:
    """Avoid wording that encourages visible or hidden step-by-step reasoning."""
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


class OpenRouterVLModel(BaseVLM):
    """Generic OpenRouter VLM wrapper for testing multiple hosted models."""

    def __init__(self, name: str, cfg: dict[str, Any]):
        super().__init__(name, cfg)
        from openai import OpenAI

        api_env = cfg.get("api_env", "OPENROUTER_API_KEY")
        api_key = os.environ.get(api_env or "")
        if not api_key:
            raise RuntimeError(f"Missing API key. Please export {api_env}=...")

        headers: dict[str, str] = {}
        site_url = cfg.get("site_url") or os.environ.get("OPENROUTER_SITE_URL")
        app_name = cfg.get("app_name") or os.environ.get("OPENROUTER_APP_NAME")
        if site_url:
            headers["HTTP-Referer"] = str(site_url)
        if app_name:
            headers["X-Title"] = str(app_name)

        self.client = OpenAI(
            base_url=cfg.get("endpoint", "https://openrouter.ai/api/v1"),
            api_key=api_key,
            timeout=self.timeout_s,
            default_headers=headers or None,
        )

    def _to_chat_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            content: list[dict[str, Any]] = []
            for chunk in msg["content"]:
                if isinstance(chunk, str):
                    content.append({"type": "text", "text": _compact_prompt_text(chunk)})
                elif isinstance(chunk, dict) and "image_path" in chunk:
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": _encode_image_data_url(
                                chunk["image_path"],
                                self.max_image_side,
                            ),
                        },
                    })
                else:
                    raise ValueError(f"Unsupported content chunk: {chunk!r}")
            out.append({"role": msg["role"], "content": content})
        return out

    def _call(self, messages: list[Message]) -> ModelOutput:
        kwargs: dict[str, Any] = {
            "model": self.deployment,
            "messages": self._to_chat_messages(messages),
            "max_tokens": self.max_output_tokens,
            "temperature": self.temperature,
        }
        response_format = self.cfg.get("response_format")
        if response_format:
            kwargs["response_format"] = response_format
        extra_body = dict(self.cfg.get("extra_body") or {})
        if self.cfg.get("disable_reasoning", True):
            reasoning = dict(extra_body.get("reasoning") or {})
            # Force OpenRouter thinking/reasoning off for benchmark answers.
            reasoning["effort"] = "none"
            reasoning["exclude"] = True
            reasoning.pop("max_tokens", None)
            extra_body["reasoning"] = reasoning
        if extra_body:
            kwargs["extra_body"] = extra_body

        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            if (
                self.cfg.get("disable_reasoning", True)
                and _REASONING_REQUIRED in str(exc)
            ):
                retry_kwargs = dict(kwargs)
                retry_extra_body = dict(extra_body)
                retry_extra_body["reasoning"] = {
                    "effort": os.environ.get(
                        "OPENROUTER_REASONING_FALLBACK_EFFORT",
                        "minimal",
                    ),
                    "exclude": True,
                }
                retry_kwargs["extra_body"] = retry_extra_body
                resp = self.client.chat.completions.create(**retry_kwargs)
            else:
                raise
        choice = resp.choices[0]
        message = choice.message
        usage = resp.usage
        reasoning = getattr(message, "reasoning", None)
        reasoning_details = getattr(message, "reasoning_details", None)
        return ModelOutput(
            text=message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            raw={
                "id": getattr(resp, "id", None),
                "finish_reason": choice.finish_reason,
                "model": getattr(resp, "model", None),
                "max_output_tokens": self.max_output_tokens,
                "reasoning_preview": reasoning[:300] if isinstance(reasoning, str) else None,
                "reasoning_details": reasoning_details,
            },
        )
