"""External speech experiment. This object can emit sound and cannot issue moves."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Proprioception:
    x: float
    y: float
    z: float
    gap: float


class Speaker:
    """Trigger user edits from encoder readings alone. Assess contacts afterwards."""

    def __init__(
        self,
        scene,
        reverse=False,
        carry=False,
        brief=False,
        gentle=False,
        *,
        natural=False,
        clear_release=False,
        box=False,
        dojo_brief=False,
    ):
        self.scene = scene
        self.carry = carry
        if clear_release and not natural:
            raise ValueError("The alternate undo recording requires natural speech")
        if natural and (scene != "dojo" or not carry):
            raise ValueError("Natural phrasing requires the RoboDojo carry condition")
        if dojo_brief and (not natural or clear_release or brief):
            raise ValueError("Choose a single RoboDojo natural correction recording")
        if box and (scene != "robotwin" or brief):
            raise ValueError("Choose a single RoboTwin correction recording")
        if scene == "robotwin":
            self.sounds = ("red-right", "left") if reverse else ("red-left", "right")
            if gentle:
                self.sounds = (
                    "gentle-right" if reverse else "gentle-left",
                    self.sounds[1],
                )
            if brief:
                self.sounds = (self.sounds[0], "wait-" + self.sounds[1])
            if box:
                self.sounds = (self.sounds[0], "box-" + self.sounds[1])
        elif scene == "dojo":
            a, b = ("shampoo", "car") if reverse else ("car", "shampoo")
            self.sounds = (("bring-" if carry else "") + a, "undo", "next-" + b)
            if natural:
                undo = "undo-clear" if clear_release else "undo"
                self.sounds = ("natural-" + a, undo, "natural-next-" + b)
            if dojo_brief:
                self.sounds = ("natural-" + a, "brief-undo", "brief-next-" + b)
        else:
            raise ValueError("Invalid scene")
        self.low = self.previous = None
        self.sent = 0
        self.carry_gap = None
        self.opened_on_return = False

    def next_clip(self, pose, version, quiet_ticks):
        previous, self.previous = self.previous, pose
        if self.sent != version or self.sent >= len(self.sounds):
            return None
        ready = version == 0
        if version == 1 and previous is not None:
            twin = self.scene == "robotwin"
            closed = 0 < pose.gap < 62 if twin else 10 < pose.gap < 85
            if not closed:
                self.low = None
            elif self.low is None or pose.z < self.low.z:
                self.low = pose
            if self.low:
                if twin:
                    ready = (
                        self.low.z < 0.060
                        and 28 <= pose.gap
                        and pose.z >= 0.100
                        and abs(pose.x - self.low.x) > 0.010
                        and abs(pose.x - previous.x) > 0.00035
                    )
                else:
                    ready = pose.z - self.low.z >= 0.085 and (
                        not self.carry or self.low.y - pose.y >= 0.040
                    )
        if (
            version == 2
            and self.scene == "dojo"
            and self.low
            and self.carry_gap is not None
        ):
            # Wait for the operator's next cue. A wide bottle can leave the
            # fingers >80 mm apart even under load. Require a descent and
            # observed aperture growth near the previous pickup height.
            if pose.z <= self.low.z + 0.020 and pose.gap >= self.carry_gap + 3:
                self.opened_on_return = True
            ready = quiet_ticks >= 5 and self.opened_on_return
        if ready:
            if version == 1:
                self.carry_gap = pose.gap
            self.sent += 1
            return self.sounds[version]
        return None
