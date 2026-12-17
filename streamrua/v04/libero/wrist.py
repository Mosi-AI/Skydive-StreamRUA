"""Task-independent, observational wrist questions. No tools, mask or control."""

from __future__ import annotations

import base64
import math

MODES = ("wrist", "wrist-depth", "both", "both-depth", "pair", "pair-depth")
ANSWERS = ("TOUCHING", "CLEAR", "UNKNOWN")


def axial_mm(depth, camera, tcp):
    """Signed depth along the wrist camera's optical axis relative to the TCP plane."""
    pose = camera["pose"]
    origin = sum((pose[i][3] - tcp[i]) * pose[i][2] for i in range(3))
    if not math.isfinite(origin) or depth.shape != (camera["height"], camera["width"]):
        raise ValueError("Invalid calibration")

    def axis_size(n):
        return [j * n // 10 for j in range(1, 10)]

    def point(u, v):
        d = float(depth[v, u])
        return round((d - origin) * 1000) if math.isfinite(d) and d > 0 else None

    return [
        [point(u, v) for u in axis_size(depth.shape[1])]
        for v in axis_size(depth.shape[0])
    ]


def sensors(observation, tcp):
    from rua_harness.vision.overlay import jpeg

    def encoded(name):
        return base64.b64encode(jpeg(observation["images"][name], 90)).decode("ascii")

    return {
        "wrist": encoded("wrist"),
        "agentview": encoded("agentview"),
        "axial_mm": axial_mm(
            observation["depth"]["wrist"], observation["cameras"]["wrist"], tcp
        ),
    }


def question(frame, mode):
    if mode not in MODES:
        raise ValueError("Unknown wrist observation condition")
    blocks = []

    def picture(label, key):
        blocks.extend(
            [
                {"type": "text", "text": label},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + frame[key]},
                },
            ]
        )

    if mode.startswith("both"):
        picture("Current external camera", "agentview")
    if mode.startswith("pair"):
        picture("Earlier wrist camera", "earlier")
    picture("Current wrist camera", "wrist")
    text = "Look at the current wrist view. Objects far below the opening can appear between the fingers in projection."
    if mode.endswith("-depth"):
        text += (
            "\nThe grid gives each visible surface's signed depth from the grasp centre in mm along the wrist camera axis. "
            "Zero means level with the grasp centre. Positive is farther away. Negative is closer to the camera. "
            "The palm and fingers are also visible. Values sample both axes at 10% increments from 10% to 90%, "
            "left to right and top to bottom. A dash means missing.\n"
        )
        text += "\n".join(
            " ".join(str(v) if v is not None else "-" for v in row)
            for row in frame["axial_mm"]
        )
    text += (
        "\nIs an object still touching either finger or caught against the hand? "
        "Answer TOUCHING if so, CLEAR if the hand has separated from all objects or UNKNOWN if you cannot tell."
    )
    blocks.append({"type": "text", "text": text})
    return {
        "messages": [
            {
                "role": "system",
                "content": "Inspect a robot gripper using only the camera evidence. Answer one word.",
            },
            {"role": "user", "content": blocks},
        ],
        "tools": [],
        "limit": 16,
        "stream": False,
    }
