"""Unified trajectory schema.

All source datasets (Mind2Web, AITW, GUI Odyssey) get normalized into the
same `Trajectory` of `Step`s before any task builder touches them. Doing this
once removes a huge class of bugs.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


# Day-1 finding: Mind2Web ships only CLICK / TYPE / SELECT / HOVER / ENTER as
# raw operations (HOVER → click, ENTER < 0.1%). Keeping the vocab to the 3
# semantically distinct actions keeps the inverse task non-trivial when paired
# with a value-prediction sub-task (see ACTION_HAS_VALUE).
ACTION_VOCAB: tuple[str, ...] = (
    "click",
    "type",
    "select",
)

# Actions whose `args.value` carries semantic content the model must also
# predict for T2 joint action+value evaluation.
ACTION_HAS_VALUE: frozenset[str] = frozenset({"type", "select"})


@dataclass
class Step:
    """A single (screen, action, next_screen) transition."""

    step_id: str
    screen_path: str               # path on disk to s_t (PNG/JPG)
    action: str                    # one of ACTION_VOCAB
    action_args: dict[str, Any] = field(default_factory=dict)
    # For supervision / debugging only — never shown to the model.
    raw_action: str | None = None  # original action text from source dataset

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Trajectory:
    """One episode = ordered list of Steps + a terminal screen.

    Length convention: a trajectory with N actions has N steps and N+1 screens.
    `screens` therefore has length len(steps) + 1, and `screens[i]` is the
    pre-action screen for `steps[i]`.
    """

    traj_id: str
    source: str                    # "mind2web" | "aitw" | "gui_odyssey"
    domain: str | None             # website / app
    instruction: str | None        # high-level user goal, when available
    screens: list[str]             # paths to all T+1 screenshots in order
    steps: list[Step]              # length = len(screens) - 1
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.screens) != len(self.steps) + 1:
            raise ValueError(
                f"Trajectory {self.traj_id}: "
                f"got {len(self.screens)} screens but {len(self.steps)} steps "
                f"(expected screens = steps + 1)."
            )

    @property
    def length(self) -> int:
        return len(self.steps)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["steps"] = [s.to_dict() for s in self.steps]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Trajectory":
        steps = [Step(**s) for s in d.pop("steps", [])]
        return cls(steps=steps, **d)
