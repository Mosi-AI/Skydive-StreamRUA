"""Data-only robot instructions. The parser never evaluates Python or invents moves."""

from __future__ import annotations

import importlib
import json
import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Move:
    """Table-frame mm, closing-axis degrees, opening percent and control ticks."""

    x: float
    y: float
    z: float
    yaw: float
    grip: float
    ticks: int

    @classmethod
    def parse(cls, line, limits):
        words = line.split()
        if len(words) != 7 or words[0] != "MOVE":
            raise ValueError("Expected MOVE x y z yaw grip ticks")
        if not all(
            re.fullmatch(r"[+-]?(?:[0-9]{1,5}(?:\.[0-9]{1,6})?|\.[0-9]{1,6})", w)
            for w in words[1:-1]
        ) or not re.fullmatch(r"[0-9]{1,3}", words[-1]):
            raise ValueError("Malformed numeric command")
        move = cls(*map(float, words[1:-1]), int(words[-1]))
        move.validate(limits)
        return move

    def validate(self, limits):
        if (
            len(limits) != 3
            or type(self.ticks) is not int
            or not 1 <= self.ticks <= 120
        ):
            raise ValueError("Invalid workspace or duration")
        for n, (lo, hi) in zip(
            (self.x, self.y, self.z, self.yaw, self.grip),
            [*limits, (-180, 180), (0, 100)],
            strict=True,
        ):
            if not math.isfinite(n) or not lo <= n <= hi:
                raise ValueError(f"Model action outside [{lo}, {hi}]")


class Program:
    """An action becomes eligible only after an entire line is available."""

    def __init__(self, limits, *, allow_observed_end=False):
        self.allow_observed_end = allow_observed_end
        self.limits = limits
        self.text = self.partial = ""
        self.lines = []
        self.stop = None

    def feed(self, delta="", *, final=False):
        if not isinstance(delta, str) or len(self.text) + len(delta) > 2048:
            raise ValueError("Invalid model stream")
        self.text += delta
        rows = (self.partial + delta).split("\n")
        self.partial = "" if final else rows.pop()
        for row in rows:
            row = row.strip(" \t\r")
            if not row:
                continue
            if self.stop or len(self.lines) >= 25:
                raise ValueError("Unexpected trailing or excessive actions")
            if row in ("END", "OBSERVE"):
                if not self.lines and row != "OBSERVE" and not self.allow_observed_end:
                    raise ValueError("No numeric action")
                self.stop = row
                move = None
            else:
                move = Move.parse(row, self.limits)
            self.lines.append(row)
            yield row, move
        if final and not self.stop:
            raise ValueError("Model program truncated before OBSERVE or END")


def scoring_key(config):
    """Requested outcome, used only by the native episode scoring fixture."""
    if config["case"] == "live":
        return config.get("expect")
    a, b = config.get("pair") or ("A", "B")
    return a if config["case"] in ("straight", "reverse", "recall") else b


def create(
    scene, backend, seed, root, *, expected=None, action_format="move", rua_frame=None
):
    options = {}
    if scene == "robodojo":
        name = {"isaac": "dojo_isaac", "mujoco": "dojo_port"}[backend]
        if backend == "isaac":
            options["score_target"] = {"A": "shampoo", "B": "car", None: "car"}[
                expected
            ]
    elif scene in ("libero", "robotwin") and backend is None:
        name = scene
    else:
        raise ValueError("Unknown action environment")
    if action_format == "rua":
        if scene != "libero":
            raise ValueError("The Fast-RUA Panda interface requires LIBERO")
        options["rua"] = rua_frame or True
    return importlib.import_module("." + name, __package__).create(
        seed, root, **options
    )


def make_program(info, first):
    if "arm_frame" in info:
        from .rua import ToolProgram

        return ToolProgram(first)
    return Program(info["limits"])


def prompt(
    info, observation, history, first, *, edit_seconds=0.0, rua_prompt=None, voice=False
):
    """The only contextual fields are sensor readings and prior user/command text."""
    if "arm_frame" in info:
        from .rua import tool_prompt

        text = tool_prompt(
            info, observation, history, first, edit_seconds, rua_prompt=rua_prompt
        )
        if voice and first and len(history) == 1:
            text += "\nFor this first open reach only, choose a slow speed of at most 0.06 m/s so the operator can speak before reaching the target."
        return text
    fmt = (
        "Control a real-time simulated robot by writing numeric actions only. "
        "One line per absolute command, exactly six numbers in this order:\n"
        "MOVE x y z yaw grip ticks\n"
        "x y z are the target midpoint between the finger pads in mm, z above the table. "
        "Tool points down. yaw is the closing axis in degrees from world +X towards +Y "
        "(-180..180), grip is the absolute jaw opening in percent (100 open, 0 closed). "
        "ticks is an integer time from 1 to 120. Coordinates and opening interpolate together. "
        f"Control rate {info['hz']} Hz. Allowed [x,y,z] ranges in mm: {info['limits']}. "
        "Nothing is done for you. To change only the opening, repeat all pose values. "
        "Maintain the desired grip on every move. No skill calls, object names, reasoning, fences or code.\n"
    )
    last = history[-1]
    old = [r["text"] for r in history[-4:-1]]
    if old:
        fmt += (
            "Superseded user instructions: "
            + json.dumps(old, ensure_ascii=False)
            + "\n"
        )
    fmt += (
        "Current user instruction: "
        + json.dumps(last["text"], ensure_ascii=False)
        + "\n"
    )
    fmt += "Sensor observations (current image attached):\n" + observation + "\n"
    if first:
        if edit_seconds and len(history) == 1:
            window = min(edit_seconds, 120 / info["hz"])
            fmt += (
                f"The operator wants about {window:g} seconds to revise this first reach. "
                "Allow time for that while moving smoothly. Later moves may be faster.\n"
            )
        return fmt + (
            "First choose the object from the image. Output just ONE safe open-hand MOVE "
            "above it with ample clearance for a possible change of instruction. "
            "Choose all six values yourself. Finish with OBSERVE on its own line. "
            "You will see a fresh frame during this movement."
        )
    return fmt + (
        "Already started actions for the current instruction (the last may still be moving):\n"
        + "\n".join(last["started"][-16:])
        + "\nYour commands will start after that motion. Plan the remaining actions to accomplish "
        "the task, taking account of geometry, closing across the narrow side, travel time "
        "and time for the fingers to respond. Do not repeat the approach unless correcting it. "
        "Write each numeric MOVE in execution order. Finish with END on its own line. "
        "If another image is needed after your moves, end with OBSERVE instead of END."
    )
