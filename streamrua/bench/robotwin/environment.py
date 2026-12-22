"""Legacy benchmark entry point using the same numerical controller as the action interface."""

from __future__ import annotations

from pathlib import Path

from ...actions.base import Move
from ...actions.robotwin import RoboTwin


class BlockLift(RoboTwin):
    prompt = (
        "Control the left Panda. MOVE x y z yaw grip ticks uses the absolute pad midpoint "
        "in table mm, closing-axis degrees, opening percent and integer duration in ticks. "
        "Specify every pose, jaw drive and duration using the measured scene."
    )

    def __init__(self, seed: int, run_dir: Path, *, swap_labels=False):
        from .task import PHYSICS_HZ, SUBSTEPS, LiftScene

        task = LiftScene(seed, run_dir)
        try:
            super().__init__(task, seed, PHYSICS_HZ, SUBSTEPS, swap_labels=swap_labels)
            self.info.update(
                labels=list(self.instructions), commands=["MOVE x y z yaw grip ticks"]
            )
        except BaseException:
            task.close_env()
            raise

    def start(self, line):
        move = Move.parse(line, self.info["limits"]) if isinstance(line, str) else line
        super().start(move)
