"""Encoder-only utterance timing. No simulator, images, contacts or actor names."""

from __future__ import annotations

from dataclasses import dataclass

STRIDE = 5  # one encoder observation every five 250 Hz solver steps


@dataclass(frozen=True)
class Encoder:
    x: float
    z: float
    gap: float
    drive: float

    def resisted(self, previous: Encoder) -> bool:
        # Require an elevated jaw with nonzero measured aperture, still
        # narrower drive and a settled opening. Transient motor lag alone is
        # not evidence of transfer. Units are mm throughout.
        return (
            self.z >= 55
            and 2 < self.gap < 79
            and self.gap > self.drive + 0.5
            and abs(self.gap - previous.gap) < 0.12
        )


class TransferCue:
    """Detect a change of carrying hand followed by lateral motion.

    Either hand may start. Neither the sign of travel nor any destination
    enters this test. Only the independent offline score can confirm a pass.
    """

    def __init__(self):
        self.previous = None
        self.donor = None
        self.shared_gap = None
        self.released_x = None
        self.sent = False

    def update(self, arms: tuple[Encoder, Encoder], *, active: bool) -> bool:
        previous, self.previous = self.previous, arms
        if previous is None or self.sent:
            return False
        blocked = [arm.resisted(old) for arm, old in zip(arms, previous, strict=True)]
        if self.donor is None:
            if sum(blocked) == 1:
                self.donor = blocked.index(True)
            return False
        giver = arms[self.donor]
        other = 1 - self.donor
        receiver = arms[other]
        if all(blocked):
            self.shared_gap = giver.gap
            self.released_x = None
            return False
        if self.shared_gap is None or not blocked[other]:
            if not blocked[self.donor] and all(
                arm.z < 55 or arm.gap > 76 for arm in arms
            ):
                self.donor = self.shared_gap = self.released_x = None
            return False
        if min(giver.gap, giver.drive) < self.shared_gap + 3:
            return False
        if self.released_x is None:
            self.released_x = previous[other].x
        delta = receiver.x - self.released_x
        velocity = receiver.x - previous[other].x
        self.sent = (
            active
            and abs(delta) >= 20
            and abs(velocity) >= 0.10
            and delta * velocity > 0
        )
        return self.sent
