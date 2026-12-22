"""Evidence belonging to one actual controller action, and longer-lived incidents.

Scores are engineering weights, not calibrated probabilities. Unknown sources
abstain. Repeated sampling of one frame does not make another observation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .monitor import Owner

# Compare actual capture intervals, independent of the host control loop rate.
TAU_NS = 450_000_000
GAP_NS = 6_000_000_000
ENTER = 0.65
EXIT = 0.30
WEIGHTS = {"depth": 0.40, "path": 0.30, "grip": 0.30, "vision": 0.70, "local_vision": 0.70}


@dataclass(frozen=True)
class Reading:
    step: int
    ns: int
    value: float
    filtered: float
    streak: int
    level: str


class Risk:
    """A single writer owns the filters. A stage change invalidates all of them."""

    def __init__(self):
        self.owner = None
        self.traces = {}
        self.support = {}

    def reset(self, owner: Owner):
        self.owner = owner
        self.traces.clear()
        self.support.clear()

    def corroborated(self, kind):
        """Repeated votes from one source cannot authorize arbitration."""
        return len(self.support.get(kind, ())) >= 2

    def update(self, owner, kind, step, ns, **evidence):
        if owner != self.owner:
            return None
        sources = {key: value for key, value in evidence.items() if value is not None}
        if not sources:
            return None
        if any(k not in WEIGHTS or not 0 <= v <= 1 for k, v in sources.items()):
            raise ValueError("Invalid risk evidence")
        previous = self.traces.get(kind)
        if previous and (ns <= previous.ns or step <= previous.step):
            return None
        if previous and ns - previous.ns > GAP_NS:
            previous = None
        score = sum(WEIGHTS[k] * v for k, v in sources.items()) / sum(WEIGHTS[k] for k in sources)
        filtered = score
        if previous:
            decay = math.exp(-(ns - previous.ns) / TAU_NS)
            filtered += decay * (previous.filtered - score)
        # Hysteresis alone must never promote one outlier followed by a good frame.
        high = filtered >= ENTER and score >= ENTER
        streak = (1 + (previous.streak if previous else 0)) if high else 0
        if streak >= 2 or previous and previous.level == "protect" and filtered > EXIT:
            level = "protect"
        elif max(score, filtered) > EXIT:
            level = "watch"
        else:
            level = "clear"
        reading = Reading(step, ns, score, filtered, streak, level)
        if not previous or not previous.streak or not high:
            self.support[kind] = set()
        if high:
            self.support[kind].update(k for k, v in sources.items() if v >= ENTER)
        self.traces[kind] = reading
        return reading


@dataclass
class Incident:
    """Survives plan replacement and action boundaries, never a new user goal."""

    number: int
    version: int
    kind: str
    opened_ns: int
    phase: str = "observe"
    attempts: int = 0
    seq: int | None = None
    window: int | None = None
    verdict: str = ""
    change: tuple | None = None
    started: bool = False
    after: int = -1
    deadline_ns: int = 0
    request_key: Owner | None = None
    review_attempted: bool = False
