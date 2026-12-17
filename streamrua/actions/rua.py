"""Fast-RUA LIBERO tool calls as data. There is no Python execution or grasp planner."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import asdict, dataclass

from .base import Move


@dataclass(frozen=True)
class Call:
    op: str
    xyz: list[float] | None = None
    by: list[float] | None = None
    pitch: float | None = None
    yaw: float | None = None
    roll: float | None = None
    grip: float | None = None
    speed: float | None = None


@dataclass(frozen=True, kw_only=True)
class WaitCall(Call):
    """Only wait records carry a step count."""

    n: int

    def __post_init__(self):
        if type(self.n) is not int or not 1 <= self.n <= 400:
            raise ValueError("Expected 1..400 whole steps")


@dataclass(frozen=True)
class PoseMove(Move):
    """A calibrated grasp site, expressed as a table-frame pad target."""

    rotation: list
    arm: dict

    def validate(self, limits):
        if type(self.ticks) is not int or not 1 <= self.ticks <= 2400:
            raise ValueError("Invalid servo duration")
        Move(self.x, self.y, self.z, self.yaw, self.grip, 1).validate(limits)


@dataclass(frozen=True)
class WaitMove(PoseMove):
    """Hold the measured pose and drive, preserving the model's goto defaults."""

    goto_defaults: dict[str, float]

    def validate(self, limits):
        super().validate(limits)
        if self.ticks > 400:
            raise ValueError("Expected 1..400 whole steps")


def _number(node):
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
        raise ValueError("Expected a numeric literal")
    if abs(node.value) > 1000 or not math.isfinite(node.value):
        raise ValueError("Invalid number")
    return float(sign * node.value)


def _vector(node):
    if not isinstance(node, (ast.Tuple, ast.List)) or len(node.elts) != 3:
        raise ValueError("Expected a three-element coordinate")
    return [_number(x) for x in node.elts]


def _grip(node):
    if isinstance(node, ast.Constant) and type(node.value) is str:
        if node.value in ("open", "close"):
            return float(node.value == "open")
        raise ValueError("Invalid gripper operation")
    value = _number(node)
    if not 0 <= value <= 1:
        raise ValueError("Opening must be in [0,1]")
    return value


def parse_call(line):
    """Recognize one literal command. No imports, expressions, names or attributes as inputs."""
    if (
        not line.isascii()
        or len(line) > 400
        or not re.fullmatch(r"[a-zA-Z0-9 ()\[\].,=+'_\"-]+", line)
    ):
        raise ValueError("Expected a single literal robot call")
    try:
        call = ast.parse(line, mode="eval").body
    except (ValueError, SyntaxError, RecursionError) as exc:
        raise ValueError("Malformed robot call") from exc
    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "robot"
    ):
        raise ValueError("Expected a literal call on robot")
    op = call.func.attr
    args = {kv.arg: kv.value for kv in call.keywords}
    if len(args) != len(call.keywords) or None in args:
        raise ValueError("Duplicate or unpacked arguments")
    if op == "arc":
        from .rua_arc import parse_arc

        return parse_arc(call.args, args)
    if len(call.args) > 1:
        raise ValueError("Duplicate or unpacked arguments")
    if op == "look":
        if args and (call.args or set(args) != {"cams"}):
            raise ValueError("Only the agentview camera is available")
        camera = call.args[0] if call.args else args.get("cams")
        if camera is not None and not (
            isinstance(camera, ast.Constant) and camera.value == "agentview"
        ):
            raise ValueError("Only the agentview camera is available")
        return Call("look")
    if op == "wait":
        if bool(args) == bool(call.args) or (args and set(args) != {"n"}):
            raise ValueError("One wait duration is required")
        node = call.args[0] if call.args else args["n"]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            node = node.operand
        if not isinstance(node, ast.Constant):
            raise ValueError("Expected an integer step count")
        return WaitCall(op, n=node.value)
    if op == "gripper":
        if bool(args) == bool(call.args) or (args and set(args) != {"opening"}):
            raise ValueError("One gripper opening is required")
        return Call(op, grip=_grip(call.args[0] if call.args else args["opening"]))
    if op == "goto" and "dry_run" in args:
        # Never turn a request for a feasibility check into actuator input.
        flag = args.pop("dry_run")
        if not (isinstance(flag, ast.Constant) and flag.value is False):
            raise ValueError("Only dry_run=False is supported")
    if op != "goto" or set(args) - {
        "xyz",
        "by",
        "grip",
        "yaw",
        "pitch",
        "roll",
        "speed",
    }:
        raise ValueError("Unsupported robot method or parameter")
    if call.args:
        if "xyz" in args:
            raise ValueError("Duplicate xyz")
        args["xyz"] = call.args[0]
    if not args:
        raise ValueError("Empty goto")
    fields = {}
    for k, node in args.items():
        if k in ("xyz", "by"):
            fields[k] = _vector(node)
        elif k == "grip":
            fields[k] = _grip(node)
        else:
            value = _number(node)
            if k == "speed" and not 0.01 <= value <= 0.25:
                raise ValueError("Expected speed in [0.01,0.25] m/s")
            if k != "speed" and abs(value) > 360:
                raise ValueError("Angle exceeds one revolution")
            fields[k] = value
    return Call(op, **fields)


class ToolProgram:
    """The end of a cell is the normal model EOS. Only complete calls can run."""

    def __init__(self, first):
        self.first = first
        self.partial = self.text = ""
        self.lines = []
        self.stop = None

    def feed(self, delta="", *, final=False):
        if not isinstance(delta, str) or len(self.text) + len(delta) > 2048:
            raise ValueError("Invalid tool stream")
        self.text += delta
        records = (self.partial + delta).split("\n")
        self.partial = "" if final else records.pop()
        for row in records:
            row = row.strip(" \t\r")
            if not row:
                continue
            if self.stop or len(self.lines) >= 25:
                raise ValueError("Trailing or excessive tool calls")
            if row in ("OBSERVE", "END"):
                if row == "END" and (self.first or not self.lines):
                    raise ValueError("Premature end")
                self.stop = row
                self.lines.append(row)
                yield row, None
                continue
            call = parse_call(row)
            if call.op == "look":
                self.stop = "OBSERVE"
                call = None
            elif self.first and (self.lines or call.op != "goto" or call.xyz is None):
                raise ValueError("Expected one absolute first goto")
            self.lines.append(row)
            yield row, call
        if final:
            if not self.lines:
                raise ValueError("Empty model response")
            if not self.stop:
                self.stop = "OBSERVE" if self.first else "END"


def resolve(call, info, state, previous, *, legacy_euler=False):
    """Resolve units and retained fields, then apply a uniform speed limit.

    Only calibration, robot proprioception and prior model requests are read.
    No scene object or task identifier enters the conversion.
    """
    if isinstance(call, Move):
        return call
    import numpy as np
    from scipy.spatial.transform import Rotation

    from .libero_frame import (
        Calibration,
        OfficialPose,
        TablePose,
        to_official,
        to_table,
    )

    cal = Calibration(**info["arm_frame"])
    rotation = Rotation.from_quat(state["eef_quat_xyzw"]).as_matrix()
    here = np.asarray(state["eef"]) * 1000
    old = TablePose(here, rotation, state["grip_drive_pct"])
    # A near-vertical reset can have two exactly equivalent Euler triples.
    # Pick the representation continuous with the measured finger direction.
    near = None
    if info.get("rua_frame") and not legacy_euler:
        heading = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])) - 90
        near = (90, math.remainder(heading, 360), 0)
    actual = to_official(old, cal, near=near)
    last = OfficialPose(**previous.arm) if previous else actual
    if call.op == "arc":
        from .rua_arc import resolve_arc

        if previous is None:
            raise ValueError("Arc requires a preceding motion")
        if isinstance(previous, WaitMove):
            last = OfficialPose(*last.xyz, **previous.goto_defaults)
        return resolve_arc(call, info, cal, old, last)
    if isinstance(previous, WaitMove) and call.op in ("goto", "wait"):
        last = OfficialPose(*last.xyz, **previous.goto_defaults)
    if isinstance(call, WaitCall):
        # A new request can interrupt a motion. Freeze the observed TCP and
        # drive here. A later gripper call holds this same pose. Only goto
        # inherits the last requested angles and opening.
        move = WaitMove(
            *here.tolist(),
            math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])),
            old.opening_pct,
            call.n,
            rotation.tolist(),
            asdict(actual),
            {k: getattr(last, k) for k in ("pitch", "yaw", "roll", "grip")},
        )
        move.validate(info["limits"])
        return move
    # Fast-RUA retains requested orientation and opening across goto calls.
    # A standalone gripper command holds the last requested Cartesian pose.
    xyz = call.xyz or (last.xyz if call.op == "gripper" else actual.xyz)
    if call.by is not None:
        xyz = [x + y for x, y in zip(xyz, call.by, strict=True)]
    angles = [
        getattr(last, k) if getattr(call, k) is None else getattr(call, k)
        for k in ("pitch", "yaw", "roll")
    ]
    target = OfficialPose(*xyz, *angles, last.grip if call.grip is None else call.grip)
    table = to_table(target, cal)
    rot = table.rotation
    yaw = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
    travel = math.dist(here, table.xyz_mm) / 1000
    angle = Rotation.from_matrix(rot @ rotation.T).magnitude()
    aperture = abs(table.opening_pct - old.opening_pct)
    # With 18% acceleration and deceleration phases, peak speed is average / 0.82.
    speed = min(info["speed_limit_mps"], call.speed or 0.25)
    duration = max(travel / speed, angle / math.radians(100), aperture / 175) / 0.82
    ticks = max(3, math.ceil(duration * info["hz"]))
    move = PoseMove(
        *table.xyz_mm.tolist(),
        yaw,
        table.opening_pct,
        ticks,
        rot.tolist(),
        asdict(target),
    )
    move.validate(info["limits"])
    return move


def measurements(observation, info):
    """Compact depth measurements of all tall components, in fixed image order."""
    from .libero_frame import Calibration

    cal = Calibration(**info["arm_frame"])
    lines = []
    for row in observation.splitlines():
        if not row.startswith("uv="):
            continue
        xyz, span = row.split("top=")[1].split(" seenXY=")
        x, y, z = [float(v) for v in xyz[1:-1].split(",")]
        if z < 100:
            continue
        w, h = [float(v) / 1000 for v in span.split("x")]
        x, y, mid = cal.table_to_arm([x, y, z / 2])
        top = cal.table_to_arm([0.0, 0.0, z])[2]
        uv = row.split(" rgb")[0]
        lines.append(
            f"{uv} center=({x:.3f}, {y:.3f}, {mid:.3f}) top={top:.3f} span={w:.3f}x{h:.3f}"
        )
    return "\n".join(lines)


def tool_prompt(info, observation, history, first, edit_seconds=0, *, rua_prompt=None):
    if info.get("rua_frame"):
        return calibrated_prompt(
            info,
            observation,
            history,
            first,
            edit_seconds,
            visual=rua_prompt == "visual",
        )
    task = history[-1]["text"]
    head = (
        "You control a Franka Panda robot in LIBERO. Write only tool calls, one per line.\n"
        "robot.goto((x,y,z), pitch=90, yaw=angle, roll=0, grip='open') moves the grasp point between the pads. Coordinates in metres in arm frame. Pitch 90 points down, yaw 0 closes along Y and yaw 90 along X. Omit grip to keep its state.\n"
        "robot.gripper('close') squeezes. robot.gripper('open') releases.\n"
        "Table z=0. Camera RGB-D measurements (visible regions, m):\n"
    )
    if len(history) > 1 and ("first" in task.lower() or "again" in task.lower()):
        head += "First request: " + history[0]["text"] + "\n"
    head += measurements(observation, info) + "\nTask: " + task + "\n"
    if first:
        if edit_seconds and len(history) == 1:
            head += f"Allow about {edit_seconds:g} seconds for an edit using speed in m/s.\n"
        return (
            head
            + "First, move to a safe point above the target with open gripper. Reply with just one robot.goto call using numeric literals. No markdown."
        )
    return (
        head
        + "Already executing:\n"
        + "\n".join(history[-1]["started"][-12:])
        + "\nWrite all remaining calls to finish the task. To grip a carton descend with open fingers to the center of its sides and squeeze there. Carry above the rim and let go inside. Use numeric literals only. No variables or explanations."
    )


def calibrated_prompt(info, observation, history, first, edit_seconds, *, visual=False):
    """Raw visible patch extents. No target matching, sorting or grip proposals."""
    from .libero_frame import Calibration

    cal = Calibration(**info["arm_frame"])

    def vec(xyz):
        return "(" + ",".join(f"{v:.3f}" for v in xyz) + ")"

    telemetry = re.search(
        r"xyz mm=\[([^]]+)\], yaw=([+-]?[0-9.]+).*measured opening=([0-9.]+).*drive=([0-9.]+)",
        observation,
    )
    if not telemetry:
        raise ValueError("Missing Panda feedback")
    xyz, yaw, width, opening = telemetry.groups()
    pos = cal.table_to_arm([float(x) for x in xyz.split(",")])
    heading = float(yaw) % 180 - 90
    patches = []
    for row in observation.splitlines():
        if row.startswith("uv="):
            uv, rgb, coords, span = re.fullmatch(
                r"uv=(.*?) rgb=\[(.*?)\] top=\((.*?)\) seenXY=(.*)", row
            ).groups()
            x, y, z = cal.table_to_arm([float(x) for x in coords.split(",")])
            if visual:
                uv += " RGB[" + rgb.replace(" ", "") + "]"
            patches.append(f"{uv}: {vec((x, y))} z=0..{z:.3f} {span}")
    task = history[-1]["text"]
    if len(history) > 1 and ("first" in task.lower() or "again" in task.lower()):
        task = task + " First request: " + history[0]["text"]
    header = (
        f"Control a LIBERO Panda. Task: {task}\n"
        f"Agentview 640x480, {info['rua_frame']} frame in metres, +x down image, +y right, +z up.\n"
        f"Pad midpoint {vec(pos)}, down, yaw {heading:.1f} deg, gap {float(width) / 1000:.3f} m, opening command {float(opening) / 100:g}.\n"
    )
    if visual:
        header += (
            "Find the requested carton visually. Read the packaging and match its colors, height and image location to a patch.\n"
            f"Pixel box (u right, v down), median RGB, {info['rua_frame']} XY metres, height range metres, size mm:\n"
        )
    else:
        header += "Visible RGB-D patches: pixel box, top XY metres, table-to-top interval metres, XY size mm\n"
    text = header + "\n".join(patches) + "\n"
    if visual and first:
        if edit_seconds and len(history) == 1:
            text += f"Allow approximately {edit_seconds:g} seconds to revise the first motion.\n"
        return text + (
            "Move above its XY, safely clear with fingers open. Reply with one literal "
            "robot.goto((x,y,z), yaw=..., grip=..., speed=...) in metres and degrees, then OBSERVE. No explanation. "
            "grip is 'open' or 'close', speed in 0.01 to 0.25 m/s."
        )
    clearance = ""
    if visual:
        text += (
            "Already started for this request:\n"
            + "\n".join(history[-1]["started"][-12:])
            + "\n"
        )
        if info.get("visual_prompt_version") == 2:
            clearance = (
                "Final clearance criterion: open hand at least "
                f"{info['min_final_height_m']:.2f} m above the table. "
            )
        elif "min_final_height_m" in info:
            # Reconstruct the earlier visual prompt for recorded runs.
            text += (
                "After releasing inside the basket, withdraw the open hand vertically. "
                f"The final pad height must be at least {info['min_final_height_m']:.2f} m above the table. "
                "End once clear. Do not return to the source.\n"
            )
    text += "Write only literal robot calls, one per line, no markdown. robot.goto(xyz, yaw=, grip=, speed=) moves the pad midpoint in a straight line to a tuple of metres. Downward jaw yaw in degrees (0 closes along y), speed 0.01 to 0.25 m/s. robot.gripper(opening) takes 'open' or 'close'.\n"
    if first:
        if edit_seconds and len(history) == 1:
            text += f"Allow approximately {edit_seconds:g} seconds to revise the first motion.\n"
        return (
            text
            + "This turn only, move safely above the requested carton with fingers open. Give one call, then OBSERVE on a new line."
        )
    return (
        text
        + "Fresh image. Pick a grasp height strictly inside the carton height interval. Near objects move vertically to avoid collisions. Clear the rim with the entire load.\n"
        + clearance
        + "Complete the task with a sequence of calls. End with END on a new line."
    )
