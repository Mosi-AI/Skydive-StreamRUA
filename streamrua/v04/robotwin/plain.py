"""Alternate spoken opening, using the original encoder-triggered cues."""

from __future__ import annotations

from ..stimulus import Speaker
from .dual_program import DualSpeaker


def speaker(
    scene, reverse, carry, brief, gentle, *, dual_arm=False, team=False, box=False
):
    if (
        scene != "robotwin"
        or carry
        or gentle
        or (dual_arm and box)
        or (team and not dual_arm)
    ):
        raise ValueError("Plain speech requires one RoboTwin opening, without --gentle")
    args = (scene, reverse, carry, brief, gentle)
    if dual_arm:
        participant = DualSpeaker(*args, team=team)
    else:
        participant = Speaker(*args, box=box)
    # The initial request changes. Both encoder gates and every subsequent
    # clip stay as in the original experiment, including the extra team task.
    first = "plain-right" if reverse else "plain-left"
    for program in (participant, *getattr(participant, "cues", ())):
        program.sounds = (first, *program.sounds[1:])
    return participant
