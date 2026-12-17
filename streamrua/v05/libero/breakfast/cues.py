"""Playback cues can observe the encoders. They cannot issue any robot command."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Feedback:
    tick: int
    turn: int
    owner: int
    position: tuple
    gap: float
    drive: float
    active: bool
    paused: bool
    finished: bool


class Cues:
    def __init__(self):
        self.turn = -1
        self.low = None
        self.held_ticks = 0
        self.release = False
        self.motion = None

    def ready(self, f: Feedback):
        if self.turn != f.turn:
            self.turn = f.turn
            self.start = f.position
            self.motion = None
            self.held_ticks = 0
        if f.active and f.owner == f.turn and self.motion is None:
            self.motion = f.position
        distance = math.dist(self.motion, f.position) if self.motion else 0.0
        closing = f.drive < 99
        holding = f.drive <= 30 and 20 < f.gap < 70
        if holding:
            self.low = min(self.low or f.position[2], f.position[2])
        self.held_ticks = self.held_ticks + 1 if holding and not f.active else 0
        if f.turn == 1:
            return distance >= 15
        if f.turn == 2:
            return closing and f.active and f.owner == f.turn
        if f.turn == 3:
            lifted = holding and f.position[2] - self.low > 52
            lateral = math.dist(self.start[:2], f.position[:2])
            return lifted and (lateral > 22 or f.finished or distance > 105)
        if f.turn == 4:
            return holding and (distance > 27 or f.finished)
        if f.turn == 5:
            return holding and (
                (distance >= 10 and f.position[2] < 178) or f.finished or f.paused
            )
        if f.turn == 6:
            # A speaker sees the stationary hand, not a network completion.
            # This can overlap audio with a still-pending policy decision.
            return self.held_ticks >= 26 or f.finished
        if f.turn == 7:
            if f.gap >= 72 and not closing:
                if not self.release:
                    self.release = True
                    self.opened = f.position
                return math.dist(self.opened, f.position) > 8 or f.finished
        return False
