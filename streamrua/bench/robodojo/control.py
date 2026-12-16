"""One reversible waypoint followed by a contact grasp and a vertical lift."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import APPROACH_Z, OPEN, ik

HZ = 25
APPROACH = 150
DESCEND, CLOSE, SQUEEZE = 36, 14, 6
RAISE, STABILIZE = 42, 12
DURATION = {"APPROACH": APPROACH, "GRASP": DESCEND + CLOSE + SQUEEZE, "LIFT": RAISE + STABILIZE}
RECIPE = [f"{verb} {{id}}" for verb in DURATION]


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def ramp(t, blend=0.08):
    """Unit trapezoidal velocity profile with symmetric acceleration."""
    if t < blend:
        return t**2 / (2 * blend * (1 - blend))
    if t > 1 - blend:
        return 1 - ramp(1 - t, blend)
    return (t - blend / 2) / (1 - blend)


@dataclass
class Motion:
    verb: str
    label: str
    start: np.ndarray
    end: np.ndarray
    velocity: np.ndarray
    closed: float
    age: int = 0

    @classmethod
    def plan(cls, line, labels, previous, measured, velocity, grasp):
        if line not in {template.format(id=label) for label in labels for template in RECIPE}:
            raise ValueError(f"Invalid RoboDojo command {line!r}")
        verb, label = line.split()
        before = previous.verb if previous else None
        if verb == "APPROACH":
            if before not in (None, "APPROACH"):
                raise ValueError("Only the open approach is reversible")
        elif not (previous and previous.done and previous.label == label and
                  before == {"GRASP": "APPROACH", "LIFT": "GRASP"}[verb]):
            raise ValueError("Complete the preceding action on the same object first")
        if verb == "LIFT":
            end = measured.copy()
            end[2] += 0.145
        else:
            point, yaw = grasp(label)
            end = np.r_[point, yaw]
            if verb == "APPROACH":
                end[2] = APPROACH_Z
        # Command the opposed finger drives a few mm inside the measured
        # half-width so the 2300 N/m springs apply a moderate preload.
        closed = {"shampoo": 0.034, "car": 0.014}[labels[label]]
        return cls(verb, label, measured.copy(), end, velocity.copy(), closed)

    @property
    def done(self):
        return self.age == DURATION[self.verb]

    def advance(self):
        if self.done:
            raise RuntimeError("Action finished, use hold() or start()")
        self.age += 1
        if self.verb == "APPROACH":
            t = self.age / APPROACH
            # Blend out the measured TCP velocity over the first 6 ticks.
            # No old target or interpolator is retained after a handover.
            coast = self.age * max(0, 1 - self.age / 6) ** 2 / HZ
            waypoint = self.start + ramp(t) * (self.end - self.start) + coast * self.velocity
            width = OPEN
        else:
            if self.verb == "GRASP":
                t = self.age / DESCEND
                width = OPEN + (self.closed - OPEN) * smooth((self.age - DESCEND) / CLOSE)
            else:
                t = self.age / RAISE
                width = self.closed
            waypoint = self.start + smooth(t) * (self.end - self.start)
        joints = ik(waypoint[:3], waypoint[3])
        return np.r_[joints, width, width]
