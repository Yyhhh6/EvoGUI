"""Qwen2.5-VL wrapper.

Two backends supported:
  - DashScope cloud API (set api_env)
  - OpenAI-compatible local endpoint, e.g. vLLM-served (set endpoint)
"""
from __future__ import annotations

import base64
import os
from typing import Any

from .base import BaseVLM, Message, ModelOutput


def _encode_image_data_url(path: str, max_side: int) -> str:
    from PIL import Image
    import io

    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class QwenVLModel(BaseVLM):
    def __init__(self, name: str, cfg: dict[str, Any]):
        super().__init__(name, cfg)
        endpoint = cfg.get("endpoint")
        if endpoint:
            from openai import OpenAI
            self.mode = "openai_compat"
            self.client = OpenAI(
                base_url=endpoint,
                api_key=os.environ.get(cfg.get("api_env") or "", "EMPTY"),
                timeout=self.timeout_s,
            )
        else:
            import dashscope
            dashscope.api_key = os.environ[cfg["api_env"]]
            self.mode = "dashscope"
            self.dashscope = dashscope

    def _to_chat_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        out = []
        for m in messages:
            content = []
            for chunk in m["content"]:
                if isinstance(chunk, str):
                    content.append({"type": "text", "text": chunk})
                elif isinstance(chunk, dict) and "image_path" in chunk:
                    url = _encode_image_data_url(chunk["image_path"], self.max_image_side)
                    if self.mode == "openai_compat":
                        content.append({"type": "image_url", "image_url": {"url": url}})
                    else:
                        content.append({"image": url})
            out.append({"role": m["role"], "content": content})
        return out

    def _call(self, messages: list[Message]) -> ModelOutput:
        chat = self._to_chat_messages(messages)
        if self.mode == "openai_compat":
            extra_body = dict(self.cfg.get("extra_body") or {})
            enable_thinking = os.environ.get("QWEN_ENABLE_THINKING")
            if enable_thinking is not None:
                chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
                chat_template_kwargs["enable_thinking"] = (
                    enable_thinking.strip().lower() in {"1", "true", "yes", "on"}
                )
                extra_body["chat_template_kwargs"] = chat_template_kwargs
            max_tokens = int(os.environ.get("QWEN_MAX_OUTPUT_TOKENS", self.max_output_tokens))
            resp = self.client.chat.completions.create(
                model=self.deployment,
                messages=chat,
                max_tokens=max_tokens,
                temperature=self.temperature,
                response_format=self.cfg.get("response_format"),
                extra_body=extra_body or None,
            )
            choice = resp.choices[0]
            usage = resp.usage
            return ModelOutput(
                text=choice.message.content or "",
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                raw={"finish_reason": choice.finish_reason, "max_output_tokens": max_tokens},
            )

        # DashScope path.
        from dashscope import MultiModalConversation
        resp = MultiModalConversation.call(
            model=self.deployment,
            messages=chat,
            max_tokens=self.max_output_tokens,
            temperature=self.temperature,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"DashScope error: {resp.code} {resp.message}")
        out = resp.output.choices[0].message
        text = ""
        if isinstance(out.content, list):
            text = " ".join(c.get("text", "") for c in out.content if isinstance(c, dict))
        elif isinstance(out.content, str):
            text = out.content
        usage = getattr(resp, "usage", {}) or {}
        return ModelOutput(
            text=text,
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            raw={"finish_reason": out.get("finish_reason")},
        )
