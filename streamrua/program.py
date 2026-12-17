"""A deliberately small motion language for a simulated gripper.

The model supplies every Cartesian waypoint (millimetres) and every change of
gripper state. The only interpreter is this parser. No code execution, hidden
pick/place macros, or coordinates inferred from an object's name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_LINES = 24
MAX_TOKENS = 240
CHECK_INTERVAL = 4


def prefix_checkpoint(length):
    """Check after prefill and every four more tokens until the first call."""
    return (
        type(length) is int
        and 1 <= length < MAX_TOKENS
        and (length - 1) % CHECK_INTERVAL == 0
    )


@dataclass(frozen=True)
class Call:
    op: str
    xyz_mm: tuple[int, int, int] | None = None

    def data(self):
        if self.op == "goto":
            return {"op": "goto", "xyz_mm": list(self.xyz_mm)}
        return {"op": self.op}


def parse(line: str) -> Call:
    cmd = line.strip()
    if not cmd.isascii() or len(cmd) > 44:
        raise ValueError("Expected one ASCII arm instruction")
    special = {"C": "close", "O": "open", "E": "end"}
    if cmd in special:
        return Call(special[cmd])
    if not re.fullmatch(r"G[ ]+-?[0-9]{1,3}[ ]+-?[0-9]{1,3}[ ]+[0-9]{1,3}", cmd):
        raise ValueError(f"Malformed arm instruction {cmd!r}")
    x, y, z = map(int, cmd.split()[1:])
    if abs(x) > 350 or abs(y) > 350 or not 85 <= z <= 325:
        raise ValueError("Cartesian instruction outside the simulated workspace")
    return Call("goto", (x, y, z))


def measure(row, proposals, origin):
    """Anonymous measured poses, in the same image order the model saw."""

    def mm(vec):
        return [round(float(x) * 1000) for x in vec]

    return {
        "ee": mm(row["eef"]),
        "cartons": [
            {
                "center": mm(row["objects"][item["body"]]["pos"]),
                "home": mm(origin[item["body"]]),
            }
            for item in proposals
        ],
        "basket": mm(origin["basket_1"]),
    }


def motion_goal(q, selected):
    """Translate the visual policy's tool selection into a goal, never a path."""
    held = q.get("held")
    if selected == "3" and held:
        return f"Return carton {held} to its own home on the table. Leave the basket empty."
    if selected not in ("1", "2"):
        return None
    if held and str(held) == selected:
        return f"Deliver held carton {held} directly to basket."
    if held:
        return (
            f"Swap in ONE continuous program. Return held carton {held} to its home "
            f"and put carton {selected} in the basket. No E between placements."
        )
    return f"Put carton {selected} in the basket."


# Fixed few-shot examples use a different workspace. They teach the motion
# API and safe manipulation order. The model emits each actual coordinate.
SYSTEM = """Control a simulated Panda gripper. Generate a safe motion program. Use G x y z for absolute cartesian waypoints (integer mm), C to close, O to open, E to end. One command per line, no Markdown. Copy X and Y from the requested locations. Maintain grip between moves.
Calibration: approach a new carton at Z=237, grasp only at 100. Lift and carry at 286. Set a carton down at 115 for basket or 98 for table. After opening always retreat vertically to 300 before any other operation.
Examples in a DIFFERENT workspace:

Empty hand. Put carton at XY 45 -70 in basket at XY 102 210.
G 45 -70 237
G 45 -70 100
C
G 45 -70 286
G 102 210 286
G 102 210 115
O
G 102 210 300
E

Holding a carton. Return it to home XY -35 -12 on table then stop.
G -35 -12 286
G -35 -12 98
O
G -35 -12 300
E

Holding a carton. Deliver the held carton directly into basket XY 102 210.
G 102 210 286
G 102 210 115
O
G 102 210 300
E

Swap cartons in ONE continuous program. Return held carton to home XY 45 -70 and put another carton at XY -35 -12 in basket XY 102 210.
G 45 -70 286
G 45 -70 98
O
G 45 -70 300
G -35 -12 237
G -35 -12 100
C
G -35 -12 286
G 102 210 286
G 102 210 115
O
G 102 210 300
E

Use the ACTUAL current measurements below. Output only commands. Use E exactly once at the very end, never between placements."""


def prompt(q, selected):
    goal = motion_goal(q, selected)
    if not goal:
        raise ValueError("This tool has no arm program")
    scene = q["measurements"]
    held = q.get("held")
    lines = [
        f"Gripper: {'holding carton ' + str(held) if held else 'open, empty'} at {scene['ee']} mm.",
    ]
    for i, box in enumerate(scene["cartons"], 1):
        xy = box["home" if i == held else "center"][:2]
        lines.append(f"Carton {i} {'home ' if i == held else ''}XY = {xy[0]} {xy[1]}")
    x, y = scene["basket"][:2]
    lines.append(f"Basket XY = {x} {y}")
    lines.append("Goal: " + goal)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def compile_text(processor, q, selected):
    return processor.tokenizer.apply_chat_template(
        prompt(q, selected),
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )


def generate(model, processor, q, selected, send, *, check_pending=None):
    """Stream complete calls as soon as the model emits their terminator.

    Retain every generated token including malformed outputs. The transport
    emits a first decision only after a *whole* movement call has been parsed.
    """
    import time

    tok = processor.tokenizer
    text = compile_text(processor, q, selected)
    inputs = tok(text, return_tensors="pt").to(model.device)
    if getattr(model, "arm_decoder", None) is None:
        if __package__:
            from .decode import Decoder
        else:
            from decode import Decoder
        model.arm_decoder = Decoder(model)
    tokens, calls = [], []
    error = None
    superseded = False
    cancelled_by = None

    def on_token(token, stamp):
        nonlocal error, superseded, cancelled_by
        tokens.append(token)
        content = tok.decode(tokens, skip_special_tokens=True)
        if not content.endswith("\n") and token != tok.eos_token_id:
            # After the first complete line the arm may own this program.
            # Pause/resume must still be able to consume the rest of it.
            if not calls and check_pending and prefix_checkpoint(len(tokens)):
                current = check_pending(len(tokens))
                if type(current) is not int or current < q["version"]:
                    raise ValueError("Invalid pending motion version")
                if current > q["version"]:
                    cancelled_by = current
                    return True
            return False
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        for line in lines[len(calls) :]:
            try:
                if len(calls) >= MAX_LINES:
                    raise ValueError("Program exceeds call limit")
                call = parse(line)
                if not calls and call.op != "goto":
                    raise ValueError("First motion must be a waypoint")
            except ValueError as exc:
                error = str(exc)
                return True
            fields = dict(
                index=len(calls),
                token_end=len(tokens),
                text=line,
                decoded_ns=stamp,
                call=call.data(),
            )
            calls.append(fields)
            if send(fields) is True:
                superseded = True
                return True
            if call.op == "end":
                return True
        return False

    start = time.monotonic_ns()
    output = model.arm_decoder.generate(
        inputs,
        limit=MAX_TOKENS,
        stop_ids=(tok.eos_token_id,),
        on_token=on_token,
        fixed_tokens=getattr(model, "actor_tokens", None),
    )
    if cancelled_by is not None:
        output.update(stop_reason="superseded_prefix", prefix_cancelled_by=cancelled_by)
    elif superseded:
        output["stop_reason"] = "superseded"
    elif not error and (not calls or calls[-1]["call"]["op"] != "end"):
        error = "Incomplete program"
    return dict(
        **output,
        prompt=text,
        text=tok.decode(tokens, skip_special_tokens=True),
        lines=calls,
        error=error,
        start_ns=start,
        end_ns=time.monotonic_ns(),
    )


def stream(
    model, processor, request, visual, emit, first_ack=None, *, check_pending=None
):
    """Two-stage policy. No user goal or pick/place macro reaches the servo."""
    selected = visual["selected"]
    if motion_goal(request, selected) is None:
        emit(visual)
        return

    def send(fields):
        if fields["index"] == 0:
            emit(dict(visual, arm_first=fields))
            if first_ack:
                return first_ack(request["seq"])
        else:
            emit(dict(kind="arm_call", seq=request["seq"], fields=fields))
        return False

    output = generate(
        model, processor, request, selected, send, check_pending=check_pending
    )
    if not output["lines"]:
        emit(dict(visual, program=output))
    else:
        emit(dict(kind="arm_end", seq=request["seq"], program=output))
