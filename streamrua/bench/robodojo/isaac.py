"""The benchmark factory shares the numeric RGB-D client. Reward is fixed at reset."""

from __future__ import annotations

from pathlib import Path

from ...actions.dojo_isaac import DojoIsaac
from .control import PROMPT, SYNTAX, command
from .isaac_protocol import Connection


class NativePickup(DojoIsaac):
    prompt = PROMPT

    def __init__(
        self, seed: int, run_dir: Path, *, swap_labels=False, score_target="car"
    ):
        if score_target not in ("car", "shampoo"):
            raise ValueError("Unknown native scoring target")
        connection = Connection(depth=True)
        try:
            super().__init__(
                connection,
                seed,
                run_dir,
                score_target,
                swap_labels=bool(seed % 2) != swap_labels,
            )
            self.labels = dict(self._evidence.names)
            self.info.update(
                labels=list(self.labels),
                commands=[SYNTAX],
                seed_effect="Odd seeds exchange the scoring labels on the same scene.",
            )
        except BaseException:
            connection.close()
            raise

    def start(self, line):
        move = command(line)
        if self.step + move.ticks > self.info["action_limit"]:
            raise ValueError("Move exceeds the remaining native step budget")
        super().start(move)
