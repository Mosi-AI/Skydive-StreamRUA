"""Build alternative review requests from camera data only. No actuator code."""

from __future__ import annotations

from copy import deepcopy
from itertools import pairwise

MODES = (
    "recorded",
    "visual",
    "range",
    "previous",
    "short",
    "previous-range",
    "short-range",
    "scene",
    "scene-range",
    "scene-previous",
    "scene-short",
    "scene-previous-range",
    "scene-short-range",
)


def build(request, mode, sequence):
    """Keep the original speech and images. Scene-only conditions omit tool reports."""
    if mode not in MODES:
        raise ValueError("Unsupported review condition")
    wire = deepcopy(request)
    if wire.get("tools") or wire.get("stream"):
        raise ValueError("Expected a camera-only, non-streaming review")
    if mode == "recorded":
        return wire
    if not sequence or not all(a["step"] < b["step"] for a, b in pairwise(sequence)):
        raise ValueError("Expected ordered observations")
    system, user = wire["messages"]
    system["content"] = (
        "You are a careful robot operator. Decide whether the user request has truly "
        "been completed. Inspect the camera evidence. For placement, verify the item "
        "has independent support and clearance from both fingers after withdrawal. "
        "A successful motion command and a wide opening do not prove release. "
        "Look closely between the fingers in the wrist view. If the camera moved, "
        "compare whether nearby objects moved with the hand or stayed in the scene. "
        "Answer exactly FINISH for a completed request. Answer exactly CONTINUE if "
        "still holding something, unfinished or unclear. No other words."
    )
    parts = user["content"]
    if not (parts[-1]["type"] == "image_url" and "wrist now" in parts[-2]["text"]):
        raise ValueError("Expected a current wrist view")
    if mode.startswith("scene"):
        speech, marker, _ = parts[0]["text"].partition("\nLast tool result:\n")
        if not marker:
            raise ValueError("Expected an explicit tool report boundary")
        parts[0]["text"] = speech
    if mode.removeprefix("scene-").startswith(("short", "previous")):
        before = []
        for i, frame in enumerate(sequence[:-1], 3):
            before.extend(
                [
                    {
                        "type": "text",
                        "text": f"[picture {i}: wrist at step {frame['step']}]",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + frame["jpeg"]},
                    },
                ]
            )
        parts[-2]["text"] = f"[picture {2 + len(sequence)}: wrist now]"
        parts[-2:-2] = before
    elif len(sequence) != 1:
        raise ValueError("Unexpected earlier observations")
    note = f"Current step {sequence[-1]['step']}. Each step lasts 0.05 seconds."
    if mode.endswith("range"):
        note += (
            "\nWrist depth in mm. Each grid samples 10% to 90% of image height "
            "and width in 10% increments, top to bottom, left to right. "
            "Smaller depth is closer to the camera. A dash means unavailable."
        )
        for frame in sequence:
            note += f"\nStep {frame['step']}\n" + "\n".join(
                " ".join(str(d) if d is not None else "-" for d in row)
                for row in frame["millimeters"]
            )
    parts.append({"type": "text", "text": note + "\nFINISH or CONTINUE?"})
    return wire
