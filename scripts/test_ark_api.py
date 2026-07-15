"""Smoke-test Volcengine Ark vision API with the OpenAI Responses client.

Usage:
    export ARK_API_KEY=...
    python scripts/test_ark_api.py

    python scripts/test_ark_api.py \
      --image-path data/example_screenshot.png \
      --prompt "Describe this GUI screenshot as JSON."
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path
from typing import Any

from openai import OpenAI


DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DEFAULT_MODEL = "doubao-seed-2-0-lite-260428"
DEFAULT_IMAGE_URL = "https://ark-project.tos-cn-beijing.volces.com/doc_image/ark_demo_img_1.png"
DEFAULT_PROMPT = "What do you see?"


def _image_path_to_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _response_to_dict(response: Any) -> dict[str, Any]:
    if hasattr(response, "model_dump"):
        return response.model_dump()
    if hasattr(response, "dict"):
        return response.dict()
    return json.loads(str(response))


def _extract_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if text:
        return text

    data = _response_to_dict(response)
    parts: list[str] = []
    stack: list[Any] = [data.get("output", [])]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if item.get("type") in {"output_text", "text"} and item.get("text"):
                parts.append(str(item["text"]))
            for key in ("content", "message", "output", "items"):
                if key in item:
                    stack.append(item[key])
        elif isinstance(item, list):
            stack.extend(reversed(item))
    return "\n".join(parts)


def _json_text_format() -> dict[str, Any]:
    return {
        "format": {
            "type": "json_schema",
            "name": "ark_smoke_answer",
            "schema": {
                "type": "object",
                "additionalProperties": True,
            },
            "strict": False,
        }
    }


def _thinking_disabled() -> dict[str, Any]:
    return {"thinking": {"type": "disabled"}}


def build_input(prompt: str, image_url: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": image_url},
                {"type": "input_text", "text": prompt},
            ],
        }
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key-env", default="ARK_API_KEY")
    parser.add_argument("--image-url", default=DEFAULT_IMAGE_URL)
    parser.add_argument("--image-path", type=Path, default=None)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--no-json-format", action="store_true", help="Do not request Responses API JSON output formatting.")
    parser.add_argument("--enable-thinking", action="store_true", help="Do not pass Ark thinking disabled extra_body.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path for full JSON response.")
    parser.add_argument("--dry-run", action="store_true", help="Print request payload without calling API.")
    args = parser.parse_args()

    api_key = os.getenv(args.api_key_env)
    if not api_key and not args.dry_run:
        raise RuntimeError(f"Missing API key. Please export {args.api_key_env}=...")

    image_url = _image_path_to_data_url(args.image_path) if args.image_path else args.image_url
    payload = {
        "model": args.model,
        "input": build_input(args.prompt, image_url),
        "max_output_tokens": args.max_output_tokens,
    }
    if not args.no_json_format:
        payload["text"] = _json_text_format()
    if not args.enable_thinking:
        payload["extra_body"] = _thinking_disabled()

    print(f"[ark] base_url={args.base_url}")
    print(f"[ark] model={args.model}")
    print(f"[ark] image={'local:' + str(args.image_path) if args.image_path else args.image_url}")
    print(f"[ark] prompt={args.prompt}")
    print(f"[ark] json_format={not args.no_json_format}")
    print(f"[ark] thinking_disabled={not args.enable_thinking}")

    if args.dry_run:
        safe_payload = json.loads(json.dumps(payload, ensure_ascii=False))
        if args.image_path:
            safe_payload["input"][0]["content"][0]["image_url"] = "<local image data url omitted>"
        print(json.dumps(safe_payload, ensure_ascii=False, indent=2))
        return 0

    client = OpenAI(base_url=args.base_url, api_key=api_key)
    if not hasattr(client, "responses"):
        raise RuntimeError(
            "The installed openai package does not expose client.responses. "
            "Upgrade openai in this venv."
        )

    response = client.responses.create(**payload)
    text = _extract_text(response)
    data = _response_to_dict(response)

    print("\n[ark] output_text:")
    print(text or "<empty>")
    usage = data.get("usage")
    if usage:
        print("\n[ark] usage:")
        print(json.dumps(usage, ensure_ascii=False, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        print(f"\n[ark] wrote full response: {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
