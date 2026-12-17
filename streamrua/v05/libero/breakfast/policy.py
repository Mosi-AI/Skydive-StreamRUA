"""One multimodal policy chooses both the edit and every subsequent motion."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ...protocol import Lines
from ..motion import parse, Move

RULES = """You have sole control of a physical Panda in a continuous tabletop simulation. Act ONLY on spoken requests already received, in Chinese, in context. Remember unfinished work across intervening instructions. Decide objects, approach, interception, alignment, timing, gripper, placement and recovery yourself from images, depth and encoders. Nothing grasps, follows, corrects, releases or resumes for you. Base XY of the middle of the workspace is about (580,0) mm. Left is +Y.

Decide the edit in the FIRST line. No prose or markdown.
REPLACE then motions: supersede the outstanding plan at the first new motion. Use for initial work, redirection or resumption. Prior transit can continue while you generate, so plan from the projected live pose. Never assume prior queued lines have run.
APPEND then motions: keep the current plan and extend it from its LAST queued pose. Use for additional context and NEXT. Do not reissue the ongoing moves.
KEEP alone: the outstanding plan ALREADY fully covers a user's confirmation. Preserve it without stopping.
HOLD alone: immediately pause all work and preserve the CURRENT jaw drive, e.g. on an explicit request to wait. Await speech.
For REPLACE or APPEND, stream consecutive complete lines immediately, finishing with one separate terminal:
NEXT = get another observation DURING execution and prepare more movements ahead of time. Plan from the last queued endpoint. Allow 4-7 seconds for fresh decisions.
OBSERVE = you require visual feedback AFTER execution before deciding.
END = your block completes all current work. Use END after a pickup if no destination yet. Stay ready.
You can also reply OBSERVE alone if a fresh view is essential.

A human can speak at any moment. Match your speed to the measured conversational window below. Do NOT race to contact then wait. Give the human that window during initial approach and again while raising a new load: unhurried approach (around 35-42 mm/s), deliberate loaded lift (around 20-26 mm/s) all the way to safe transport height above surrounding obstacles, steady carry (around 30-45 mm/s). Choose the actual speeds, paths and heights yourself. Distance/speed + 0.25s per segment. Stream several useful actions, no duplicate poses, detours or filler. Include the entire lift in the same block as contact when safe. Avoid OBSERVE in the middle of a confident movement.
New voice keeps free transit going, interlocks new finger drive changes and any lines you prefix GUARD until your decision arrives. Use GUARD on final entry around a pickup or into confined space. Leave open-space motions, including ordinary lowering onto an open surface, uninterrupted. Old transit may still finish during generation. When changing course from low down, ensure fingers clear obstacles before lateral motion.
Account for palm clearance and slip. Opposing vertical faces below tapered tops can be better than squeezing the top. Consider full pressure for a secure grasp. Check actual gap. Release close to support, then clear the object vertically before lateral travel. Verify and recover yourself if uncertain.

For a moving surface you may optionally use LOCAL i dx dy z pitch yaw roll speed grip. Same as MOVE, but XY are literal offsets in mm from YOUR chosen numbered depth surface i. Origin XY sampled ONCE, from latest visible reciprocal track when your first LOCAL i begins executing, then frozen for your whole reply. Z is ALWAYS absolute. No automatic lead. YOU must specify all offsets including travel during descent/closure. Prefer an absolute approach with NEXT, then LOCAL on final short descent if track is visible. No coordinates carried into the next reply. Use MOVE for absolute poses."""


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


class Program:
    """Parse complete directives only. Incomplete lines confer no permission."""

    def __init__(self):
        self.mode = None
        self.lines = Lines(read_action)
        self.lines.stops = ("NEXT", "OBSERVE", "END")
        self.header = ""

    def feed(self, text, *, final=False):
        if self.mode is None:
            self.header += text
            if len(self.header) > 8192:
                raise ValueError("Oversized policy stream")
            first, newline, text = self.header.lstrip().partition("\n")
            if not newline and not final:
                return
            self.mode = first.strip()
            if self.mode not in ("REPLACE", "APPEND", "KEEP", "HOLD", "OBSERVE"):
                raise ValueError(
                    "Expected REPLACE, APPEND, KEEP, HOLD or OBSERVE first"
                )
            yield -1, self.mode, None
        if self.mode in ("HOLD", "KEEP", "OBSERVE"):
            if text.strip():
                raise ValueError("Single-word directive has trailing content")
            return
        yield from self.lines.feed(text, final=final)
        if final and not self.lines.count and self.lines.stop != "OBSERVE":
            raise ValueError("An empty block cannot move the robot")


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
            "Unguarded transit with the same drive continues, including lowering. "
            "For small adjustments preserve this progress; avoid climbing back to a stale waypoint."
        )
    lines.append(
        f"Estimated speech plus response window: {session.planning_window():.1f}s. "
        "Allow this much smooth purposeful motion at each major interaction. "
        "Once the queue covers this window, use a natural pace on long clear paths. No wait commands."
    )
    if memory.problem:
        lines.append("Rejected, no substitution. Reassess: " + memory.problem)
    if reason == "next":
        lines.append(
            "Your NEXT. Execution continues. Plan from the predicted arrival; APPEND if valid."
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
