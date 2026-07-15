"""Common VLM interface.

Every model wrapper accepts a list of `(role, content)` messages where
`content` is a list of either text strings or {"image_path": str} dicts, and
returns a `ModelOutput` with the raw text plus token-usage metadata.

The runner (src/eval/runner.py) builds these messages from prompts in
src/prompts/.
"""
from __future__ import annotations

import abc
import importlib
from dataclasses import dataclass, field
from typing import Any

import yaml


Message = dict[str, Any]   # {"role": "user"|"system"|"assistant", "content": [...]}


@dataclass
class ModelOutput:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class BaseVLM(abc.ABC):
    """Subclass per provider; implement `_call`."""

    name: str

    def __init__(self, name: str, cfg: dict[str, Any]):
        self.name = name
        self.cfg = cfg
        self.deployment = cfg["deployment"]
        self.max_image_side = cfg.get("max_image_side", 1024)
        self.max_output_tokens = cfg.get("max_output_tokens", 512)
        self.temperature = cfg.get("temperature", 0.0)
        self.timeout_s = cfg.get("request_timeout_s", 60)
        self.max_retries = cfg.get("max_retries", 4)

    @abc.abstractmethod
    def _call(self, messages: list[Message]) -> ModelOutput:
        """Provider-specific synchronous call. The runner wraps in tenacity
        retry + on-disk cache, so wrappers themselves stay simple."""

    def __call__(self, messages: list[Message]) -> ModelOutput:
        return self._call(messages)


def _import_class(path: str) -> type:
    """`pkg.mod:Cls` → class."""
    mod, cls = path.split(":")
    return getattr(importlib.import_module(mod), cls)


def load_model(
    name: str,
    registry_path: str = "configs/models.yaml",
    cfg_overrides: dict[str, Any] | None = None,
) -> BaseVLM:
    with open(registry_path) as f:
        reg = yaml.safe_load(f)
    if name not in reg["models"]:
        raise KeyError(f"Model {name} not in {registry_path}")
    cfg = {**reg.get("defaults", {}), **reg["models"][name]}
    if cfg_overrides:
        cfg.update(cfg_overrides)
    cls = _import_class(cfg["wrapper"])
    return cls(name=name, cfg=cfg)
