"""One multimodal policy chooses both the edit and every subsequent motion."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ...protocol import Program as StreamingProgram
from ..motion import Move, parse

RULES = """You have sole control of a physical Panda in a continuous tabletop simulation. Act ONLY on spoken requests already received, in Chinese, in context. Remember unfinished work across intervening instructions. Decide objects, approach, interception, alignment, timing, gripper, placement and recovery yourself from images, depth and encoders. Nothing grasps, follows, corrects, releases or resumes for you. Base XY of the middle of the workspace is about (580,0) mm. Left is +Y.

Decide the edit in the FIRST line. No prose or markdown.
REPLACE then motions supersedes the outstanding plan at the first new motion. Prior transit can continue while you generate. Never assume prior queued lines have run.
APPEND then motions keeps the current plan and extends it from its LAST queued pose.
KEEP alone preserves the plan or confirms completion.
HOLD alone immediately pauses work and preserves the current jaw drive until further speech.
For REPLACE or APPEND, stream consecutive complete lines immediately, finishing with one separate terminal:
NEXT = get another observation DURING execution and request another decision.
OBSERVE = you require visual feedback AFTER execution before deciding.
END = your block completes all current work.
You can also reply OBSERVE alone if a fresh view is essential.

A human can speak at any moment. A straight segment of D mm at speed V mm/s typically takes D/V + 0.25 s. Speech interlocks new finger drive changes and lines marked GUARD until your decision arrives. An unguarded compatible segment may finish during generation. Respect physical clearance.

LOCAL i dx dy z pitch yaw roll speed grip is an optional coordinate convention for MOVE. XY are offsets in mm from a numbered depth surface. Its latest visible reciprocal track is sampled once at execution of your first LOCAL i, then frozen for this reply. Z is absolute. There is no automatic lead. No coordinates carry into the next reply."""


@dataclass(frozen=True)
class Relative:
    surface: int
    args: tuple[float, ...]

    def resolve(self, xy):
        dx, dy, *rest = self.args
        return Move(xy[0] + dx, xy[1] + dy, *rest)


def read_action(line):
    body = line.removeprefix("GUARD ")
    if not body.startswith("LOCAL "):
        return parse(body)
    tok = body.split()
    if len(tok) != 10 or not tok[1].isdigit():
        raise ValueError("Expected LOCAL i dx dy z pitch yaw roll speed grip")
    values = tuple(map(float, tok[2:]))
    if not all(map(math.isfinite, values)) or max(map(abs, values[:2])) > 400:
        raise ValueError("Invalid surface offset")
    Move(400, 0, *values[2:])
    return Relative(int(tok[1]), values)


class Program(StreamingProgram):
    def __init__(self):
        super().__init__(read_action)


def prompt(session, picture, *, reason, restored):
    lines = []
    memory = session.memory
    if restored:
        lines += [RULES, session.env.instructions]
        if picture.step:
            lines += [
                "First view for reference:",
                session.camera.first.sensors,
                "Second view current.",
            ]
    lines += [picture.sensors, session.camera.tracks.summary(), picture.encoders]
    lines += [
        f"View tick {picture.step}. Current tick {session.env.step}. Depth surface numbers for LOCAL:"
    ]
    lines += [
        f"{i}: XY {p.x:.1f} {p.y:.1f}, vXY {p.vx:+.1f} {p.vy:+.1f} mm/s"
        for i, p in enumerate(session.camera.tracks.surfaces, 1)
    ]
    if reason == "prefill":
        lines.append("No speech yet. Study the view. Reply READY only, no actions.")
        return "\n".join(lines)
    lines += ["Spoken history, earliest to latest (FINAL ASR):"]
    lines += [f"{i}. {u}" for i, u in enumerate(memory.utterances, 1)]
    lines += ["Recently started, may be interrupted. Resolved absolute poses:"]
    lines += [f"User {a.version}: {as_move(a.move)}" for a in memory.begun[-18:]]
    lines.append(memory.status)
    lines.append(
        "Active: " + (as_move(session.last.move) if session.driving else "none")
    )
    lines.append("Remaining authorized queue, not yet begun:")
    lines.extend([a.line for a in session.pending] or ["(empty)"])
    if session.driving and reason == "speech":
        controller = session.env.motion
        left = max(0, len(controller.path) - 1 - controller.index) / session.hz
        lines.append(
            f"Only {left:.2f}s of this segment remain. Expect roughly "
            f"{session.planning_window() - 2.4:.1f}s of progress BEFORE your new action arrives. "
            "Unguarded transit with the same drive continues."
        )
    lines.append(
        f"Estimated speech plus response window: {session.planning_window():.1f}s. "
        "No wait commands."
    )
    if memory.problem:
        lines.append("Rejected, no substitution. Reassess: " + memory.problem)
    if reason == "next":
        lines.append(
            "Your NEXT. Execution continues."
        )
    elif reason == "speech":
        lines.append("New user instruction: " + memory.utterances[-1])
    else:
        lines.append(
            "Reobserve now. Use measured state. If all work already done KEEP."
        )
    lines.append("Emit the edit first, then your complete stream as specified.")
    return "\n".join(lines)


def as_move(m):
    return "MOVE " + " ".join(
        f"{value:.4f}".rstrip("0").rstrip(".") for value in vars(m).values()
    )
