"""Optional experimental caps. Deadlines are independent of call counts."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

LUNA = "gpt-6-luna"
EFFORT = "none"


@dataclass(frozen=True)
class Limits:
    planner: int | None = None
    reviews: int | None = None
    patrols: int | None = None
    repairs: int | None = None
    replies: int | None = None
    reserve_reviews: int = 0

    def __post_init__(self):
        for field in fields(self):
            n = getattr(self, field.name)
            if n is not None and (type(n) is not int or n < 0):
                raise ValueError(f"Invalid call limit for {field.name}")
        if self.reserve_reviews is None or self.reserve_reviews > self.allowance("reviews"):
            raise ValueError("Invalid review reservation")

    def allowance(self, role):
        n = getattr(self, role)
        return math.inf if n is None else n


@dataclass(frozen=True)
class Timeouts:
    """Wall seconds. Paused and idle time do not consume the progress window."""

    request: float = 75
    speech: float = 30
    progress: float = 120

    def __post_init__(self):
        for value in (self.request, self.speech, self.progress):
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError("A timeout must be finite and positive")


UNLIMITED = Limits()
DEFAULT_TIMEOUTS = Timeouts()
