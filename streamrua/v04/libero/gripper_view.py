"""A single direct observation before a model-issued gripper command."""

from __future__ import annotations

from dataclasses import dataclass

GUIDANCE = (
    "Compare the camera views before the gripper command and now. "
    "Judge what moved with the hand and what remained supported independently. "
    "Assess the current state using the visible objects and hand readings. "
    "A single image cannot establish that an object has stopped moving."
)


@dataclass(frozen=True)
class GripperView:
    owner: int
    step: int
    xyz: tuple
    width_mm: float
    image: object

    @classmethod
    def capture(cls, world, owner):
        state = world.sim.proprio()
        return cls(
            owner,
            world.step,
            tuple(state["tcp"][:3, 3]),
            state["width"] * 1000,
            world.host.pictures()["agentview"].copy(),
        )

    def description(self, current_step):
        return describe(self.step, self.xyz, self.width_mm, current_step)


def describe(step, xyz, width_mm, current_step):
    """Use the same units and precision for live and independently replayed data."""
    coordinates = ", ".join(f"{value:.4f}" for value in xyz)
    return (
        f"Before the last gripper command at step {step}, hand XYZ [{coordinates}] m, "
        f"opening {width_mm:.2f} mm. Current step {current_step}. "
    )
