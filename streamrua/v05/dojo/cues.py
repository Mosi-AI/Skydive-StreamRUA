"""An external speaker that can see only pad height, travel and jaw gap."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    y_mm: float
    z_mm: float
    gap_mm: float


class Cues:
    """Emit one rising edge for each edit. Never drives or scores the robot."""

    def __init__(self):
        self.expected = 1
        self.low = None
        self.aperture = None
        self.opened = False

    def ready(self, version: int, quiet: int, active: bool, enc: Reading) -> bool:
        if version != self.expected or version > 4:
            return False
        if version in (1, 3):
            if not 10 < enc.gap_mm < 86.5:
                self.low = None
                return False
            if self.low is None or enc.z_mm < self.low.z_mm:
                self.low = enc
            if self.low.z_mm > 70 or enc.z_mm - self.low.z_mm < 90:
                return False
            if version == 1 and (not active or self.low.y_mm - enc.y_mm < 40):
                return False
            if version == 3 and (active or quiet < 4):
                return False
            self.aperture = enc.gap_mm
        else:
            if enc.z_mm < self.low.z_mm + 40 and enc.gap_mm > max(
                self.aperture + 1, 75
            ):
                self.opened = True
            if not self.opened or active or quiet < 5:
                return False
            self.opened = False
            self.aperture = self.low = None
        self.expected += 1
        return True
