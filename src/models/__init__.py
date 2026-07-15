"""Model wrappers behind a common interface (see base.py)."""
from .base import BaseVLM, ModelOutput, load_model
from .fake_vlm import FakeVLM

__all__ = ["BaseVLM", "FakeVLM", "ModelOutput", "load_model"]
