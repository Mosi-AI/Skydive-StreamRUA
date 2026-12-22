"""Prepare the custom Isaac task *before* a single RoboDojo reset.

The upstream scene, objects, rigid-body settings and robot drives stay intact.
The seeded transform is applied to every loose object together. No actuator or
subsequent simulation step has a reference to this function.
"""

from __future__ import annotations

import copy
import math
import random


def _softbox(position, rotation, tint, width, height, strength):
    return {
        "types": "Rect",
        "common": {
            "initial_pos_range": position * 2,
            "initial_ori_range": rotation * 2,
            "color_range": [tint, tint],
        },
        "Rect": {
            "intensity_range": [strength, strength],
            "width_range": [width, width],
            "height_range": [height, height],
        },
    }


def prepare(layout: dict, seed: int):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid scene seed")
    scene = copy.deepcopy(layout)
    rng = random.Random(seed)
    dx = rng.uniform(-0.024, 0.024) if seed else 0.0
    dy = rng.uniform(-0.019, 0.009) if seed else 0.0
    yaw = rng.uniform(-4.0, 4.0) if seed else 0.0
    theta = math.radians(yaw)
    ct, st = math.cos(theta), math.sin(theta)
    a, b = math.cos(theta / 2), math.sin(theta / 2)
    labels = []
    for group in scene["Rigid"].values():
        for obj in group:
            if seed:
                x, y, z = obj["default_pos"]
                obj["default_pos"] = [
                    ct * x - st * (y + 0.12) + dx,
                    st * x + ct * (y + 0.12) + dy - 0.12,
                    z,
                ]
                w, x, y, z = obj["default_ori"]
                obj["default_ori"] = [
                    a * w - b * z,
                    a * x - b * y,
                    a * y + b * x,
                    a * z + b * w,
                ]
            # A private, unique handle per rigid body for native contact reports.
            # It is never drawn into a camera or sent to the model.
            if not obj.get("label"):
                obj["label"] = f"trace_{len(labels)}"
            labels.append(obj["label"])
            obj["physics"]["contact_report"] = True
    if len(set(labels)) != 11 or len(labels) != 11:
        raise ValueError("Expected all eleven General Pickup bodies")
    scene["Background"]["intensity"] = 340
    scene["Light"] = {
        "key": _softbox(
            [-0.42, 0.22, 1.94], [-15, -16, 0], [1.0, 0.88, 0.78], 0.92, 0.68, 610
        ),
        "edge": _softbox(
            [0.74, -0.48, 1.67], [17, 26, 0], [0.72, 0.84, 1.0], 0.30, 0.84, 430
        ),
    }
    return scene, labels, {"seed": seed, "dx_m": dx, "dy_m": dy, "yaw_deg": yaw}


FILM_VIEWS = {
    "oblique": ((0.625, 0.410, 1.305), (0.219, -0.125, 0.858)),
    "profile": ((-0.165, 0.28, 1.365), (0.222, -0.142, 0.861)),
    # Leave the lower fifth for captions while keeping the lifted item and
    # open fingers in frame. The robot's RGB-D sensor stays unchanged.
    "studio": ((-0.435, 0.673, 1.411), (0.192, -0.125, 0.862)),
}


def spectator(position=FILM_VIEWS["oblique"][0], aim=FILM_VIEWS["oblique"][1]):
    """An independent fixed tripod, using USD local +Y up and -Z forward."""
    x, y, z = (a - p for a, p in zip(aim, position, strict=True))
    pitch = 0.5 * math.atan2(math.hypot(x, y), -z)
    bearing = 0.5 * math.atan2(-x, y)
    ca, sa = math.cos(pitch), math.sin(pitch)
    cb, sb = math.cos(bearing), math.sin(bearing)
    return {
        "type": "v04_film",
        "mesh": "pinhole",
        "pos": list(position),
        "ori": [ca * cb, sa * cb, sa * sb, ca * sb],
    }
