"""Spectator calibration only. The independent head RGB-D sensor never changes."""

from __future__ import annotations

import math
from contextlib import contextmanager

NAME = "operator"
SIZE = (1920, 1080)
TRIPOD = ((0.472, -0.991, 1.761), (0.248, -0.316, 0.869))
# The short gallery dialogues carry objects toward the operator. Show this
# travel from the side so the palm does not eclipse the held object. The
# five-turn operator view retains its original left/right correspondence.
GALLERY_NAME = "gallery"
GALLERY_TRIPOD = ((1.266, 0.171, 1.278), (0.261, -0.182, 0.838))


def _tripod(name):
    if name == NAME:
        return TRIPOD
    if name == GALLERY_NAME:
        return GALLERY_TRIPOD
    raise ValueError("Unknown X5 spectator view")


@contextmanager
def register(views, name=NAME):
    """Register one isolated worker's extra view while its listener is live."""
    if name in views:
        raise RuntimeError("Duplicate spectator view")
    views[name] = _tripod(name)
    try:
        yield
    finally:
        del views[name]


def _check_matrix(values, expected, tolerance):
    if len(values) != len(expected):
        raise ValueError("Unexpected spectator calibration")
    for row, ref in zip(values, expected, strict=True):
        if len(row) != len(ref) or any(
            not math.isclose(a, b, rel_tol=0, abs_tol=tolerance)
            for a, b in zip(row, ref, strict=True)
        ):
            raise ValueError("Unexpected spectator calibration")


def verify(camera, name=NAME):
    """Check measured USD camera against a world-up look-at, in metres."""
    w, h = SIZE
    if tuple(camera["size"]) != SIZE:
        raise ValueError("Unexpected spectator resolution")
    focal = 17.5 * w / 20.955
    _check_matrix(
        camera["intrinsic_matrix"],
        [(focal, 0, w / 2), (0, focal, h / 2), (0, 0, 1)],
        1e-3,
    )
    eye, aim = _tripod(name)
    x, y, z = ((b - a) / math.dist(eye, aim) for a, b in zip(eye, aim, strict=True))
    r = math.hypot(x, y)
    # Local +X right, +Y up, -Z toward aim. USD transforms include the eye.
    _check_matrix(
        camera["extrinsic_matrix"],
        [
            (y / r, -x * z / r, -x, eye[0]),
            (-x / r, -y * z / r, -y, eye[1]),
            (0, r, -z, eye[2]),
            (0, 0, 0, 1),
        ],
        2e-5,
    )
