"""Rate limits on two adjacent, already validated Panda pose paths.

Keep every polyline vertex. Non-collinear paths cannot have a nonzero continuous
velocity at the vertex. Bound the *sampled* vector change over the 50 ms control
interval and reject sharp corners instead of rounding the waypoint.
"""

from __future__ import annotations

import math

import numpy as np

DT = 0.05


def _distance_profile(count, length, speed, fixed):
    """Fit a distance between the upper and lower acceleration envelopes.

    Speeds and path lengths are SI. The native arm ramps to the requested speed
    in 0.25 s. The two adjacent samples at each joined end share velocity, hence
    zero tangential acceleration. Preserve all previously emitted stencils.
    """
    dv = 4 * speed * DT
    low = np.zeros(count)
    high = np.full(count, speed, dtype=float)
    indices = np.arange(count)
    for index, value in fixed:
        radius = dv * np.abs(indices - index)
        low = np.maximum(low, value - radius)
        high = np.minimum(high, value + radius)
    if np.any(low > high + 1e-10):
        return None
    required = length / DT
    margin = required - low.sum()
    room = (high - low).sum()
    if margin < -1e-10 or margin > room + 1e-10:
        return None
    scale = min(1.0, max(0.0, margin / room)) if room > 1e-12 else 0.0
    return (low + scale * (high - low)) * DT


def _retime(path, index, speed, entry, exit_speed):
    """Reassign only future linear increments. Keep the native rotation samples."""
    count = len(path) - 1
    if count < 4 or index >= count:
        return None
    positions = np.array([pose[:3, 3] for pose in path])
    axis = positions[-1] - positions[0]
    length = np.linalg.norm(axis)
    if length < 1e-6:
        return None
    # At command k the native feedforward term has seen the planned sample
    # k+1. Lock it too. The prefix comes from the original array verbatim.
    prefix = index + 1 if index else 0
    if prefix == count:
        terminal = np.linalg.norm(positions[-1] - positions[-2]) / DT
        return (
            path
            if exit_speed is not None and abs(terminal - exit_speed) < 1e-10
            else None
        )
    if prefix:
        previous = np.linalg.norm(positions[prefix] - positions[index]) / DT
        fixed = [(-1, previous)]
    elif entry is not None:
        fixed = [(0, entry), (1, entry)]
    else:
        fixed = [(-1, 0.0)]
    remaining = count - prefix
    if exit_speed is None:
        fixed.append((remaining, 0.0))
    else:
        fixed.append((remaining - 1, exit_speed))
    distance = np.linalg.norm(positions[-1] - positions[prefix])
    increments = None
    if remaining >= 2 and exit_speed is not None:
        increments = _distance_profile(
            remaining, distance, speed, [*fixed, (remaining - 2, exit_speed)]
        )
    if increments is None:
        # A late arrival may leave only one adjustable rate before the
        # boundary. The endpoint stencil and successor still meet at zero
        # tangential acceleration. Never retroactively change earlier rates.
        increments = _distance_profile(remaining, distance, speed, fixed)
    if increments is None:
        return None
    new = list(path)
    for j, offset in enumerate(increments.cumsum()[:-1], prefix + 1):
        new[j] = path[j].copy()
        new[j][:3, 3] = positions[prefix] + axis * (offset / length)
    return new


def join(path, index, speed, entry, following, next_speed):
    """Plan a seam or return None. All poses in the second path remain unissued."""
    a = path[-1][:3, 3] - path[0][:3, 3]
    b = following[-1][:3, 3] - following[0][:3, 3]
    da, db = np.linalg.norm(a), np.linalg.norm(b)
    if min(da, db) < 0.004 or a @ b < da * db * math.cos(math.radians(70)):
        return None
    turn = np.linalg.norm(a / da - b / db)
    # The final increment must also be brakeable in one sample if authority
    # disappears at the very last instant. Retain a 10% acceleration margin.
    boundary = 0.9 * 4 * min(speed, next_speed) * DT / max(1.0, turn)
    if index + 2 >= len(path) - 1:
        boundary = min(boundary, np.linalg.norm(path[-1][:3, 3] - path[-2][:3, 3]) / DT)
    current = _retime(path, index, speed, entry, boundary)
    if current is None:
        return None
    future = _retime(following, 0, next_speed, boundary, None)
    if future is None:
        return None
    return current, future, boundary
