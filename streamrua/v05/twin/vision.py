"""D435 surface extraction with the v0.4 sensor convention and no object labels."""

from __future__ import annotations

from functools import lru_cache

import numpy as np


def regions(rgb, depth):
    """Return pixel coordinates and component IDs for the original visible set."""
    import cv2

    if rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3) or depth.ndim != 2:
        raise ValueError("Expected registered HWC RGB8 and optical depth")
    r, g, b = cv2.split(rgb)
    # uint8 subtraction is exact here because hi >= lo in every channel.
    hi, lo = cv2.max(cv2.max(r, g), b), cv2.min(cv2.min(r, g), b)
    mask = (hi - lo > 75) & np.isfinite(depth) & (depth > 0)
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    if not w or not h:
        empty = np.empty(0, np.intp)
        return empty, empty, empty
    box = np.s_[y : y + h, x : x + w]
    valid = mask[box]
    hue = cv2.cvtColor(rgb[box], cv2.COLOR_RGB2HSV)[..., 0].astype(np.int16)
    z = np.where(valid, depth[box], 0).astype(np.float32)

    # Only empty outer rows and columns were removed. Keep the same 4-connected
    # horizontal / vertical cuts, circular hue threshold and float32 depth.
    graph = np.empty((2 * h - 1, 2 * w - 1), np.uint8)
    graph[::2, ::2] = valid
    graph[1::2, 1::2] = 0

    def edge(a, b):
        diff = np.abs(hue[a] - hue[b])
        return (
            valid[a]
            & valid[b]
            & ((diff <= 10) | (diff >= 170))
            & (np.abs(z[a] - z[b]) <= 50)
        )

    graph[::2, 1::2] = edge(np.s_[:, :-1], np.s_[:, 1:])
    graph[1::2, ::2] = edge(np.s_[:-1, :], np.s_[1:, :])
    _, labels = cv2.connectedComponents(graph, connectivity=4)
    v, u = np.nonzero(valid)
    return v + y, u + x, labels[2 * v, 2 * u]


@lru_cache(maxsize=2)
def _inverse(calibration):
    # Cache no scene state. Changing even one calibration bit misses the cache.
    matrix = np.frombuffer(calibration, dtype=np.float64).reshape(3, 3)
    inv = np.linalg.inv(matrix)
    inv.setflags(write=False)
    return inv


def median8(values):
    """Exact integer truncation of the per-channel median, including even counts."""
    result = []
    mid = [(len(values) - 1) // 2, len(values) // 2]
    for channel in values.T:
        cdf = np.bincount(channel, minlength=256).cumsum()
        a, b = np.searchsorted(cdf, mid, side="right")
        result.append(int((a + b) // 2))
    return result


def describe(rgb, depth, intrinsic, extrinsic, table_z):
    """Same measured surfaces as the original full-plane connected components."""
    import cv2

    v, u, labels = regions(rgb, depth)
    if not len(labels):
        return []
    sizes = np.bincount(labels)
    inv = _inverse(intrinsic.astype(float, copy=False).tobytes())
    result = []
    for i in np.argsort(-sizes[1:], kind="stable")[:8] + 1:
        if sizes[i] < 30:
            break
        # Scan just the foreground once per retained label. Row-major ordering
        # matches np.nonzero(full_plane == i), including boundaries and ties.
        index = labels == i
        rows, cols = v[index], u[index]
        rays = np.column_stack((cols + 0.5, rows + 0.5, np.ones(len(cols)))) @ inv.T
        xyz = (rays * depth[rows, cols, None] - 1000 * extrinsic[:, 3]) @ extrinsic[
            :, :3
        ]
        xyz[:, 2] -= 1000 * table_z
        color = median8(rgb[rows, cols])
        line = (
            f"UV {cols.min()},{rows.min()}..{cols.max()},{rows.max()} RGB {color} "
            f"Z {xyz[:, 2].min():.1f}..{xyz[:, 2].max():.1f}"
        )
        top = xyz[xyz[:, 2] >= np.percentile(xyz[:, 2], 98) - 1.5, :2]
        if len(top) >= 20:
            (x, y), (w, h), angle = cv2.minAreaRect(top.astype(np.float32))
            if min(w, h) > 3:
                line += f" top XY {x:.1f},{y:.1f} {w:.1f}x{h:.1f} at {angle:.1f} deg"
        result.append(line)
    return result


@lru_cache(maxsize=2)
def _rays(shape, calibration):
    v, u = np.indices(shape)
    rays = np.stack((u + 0.5, v + 0.5, np.ones(shape)), axis=-1)
    return (rays @ _inverse(calibration).T).astype(np.float32)


def _regions3d(depth, xyz):
    import cv2

    # Split at depth discontinuities even when two silhouettes touch. Keep
    # achromatic and dark surfaces. The robot can appear in any component.
    valid = (depth > 0) & (xyz[..., 2] > 2) & (xyz[..., 2] < 460)
    h, w = depth.shape
    mask = np.zeros((2 * h - 1, 2 * w - 1), dtype=np.uint8)
    mask[::2, ::2] = valid
    mask[::2, 1::2] = valid[:, :-1] & valid[:, 1:] & (np.abs(np.diff(depth, axis=1)) < 18)
    mask[1::2, ::2] = valid[:-1] & valid[1:] & (np.abs(np.diff(depth, axis=0)) < 18)
    _, labels = cv2.connectedComponents(mask, connectivity=4)
    v, u = np.nonzero(valid)
    group = labels[2 * v, 2 * u]
    counts = np.bincount(group)
    for label in np.argsort(-counts[1:], kind="stable")[:10] + 1:
        if counts[label] < 24:
            break
        select = group == label
        yield v[select], u[select]


def _profile(xyz):
    import cv2

    xy = np.ascontiguousarray(xyz[:, :2], dtype=np.float32)
    (x, y), (w, h), angle = cv2.minAreaRect(xy)
    if w < h:
        w, h, angle = h, w, angle + 90
    while angle > 90:
        angle -= 180
    z = xyz[:, 2]
    line = (
        f"XY {x:.1f},{y:.1f} {w:.1f}x{h:.1f} at {angle:.1f} deg "
        f"Z {z.min():.1f}..{z.max():.1f}"
    )
    if w >= 24 and h >= 2:
        a = np.deg2rad(angle)
        axis = np.array([np.cos(a), np.sin(a)])
        along = (xy - [x, y]) @ axis
        across = (xy - [x, y]) @ [-axis[1], axis[0]]
        profile = []
        for offset in np.linspace(-0.5 * w + 3, 0.5 * w - 3, 7):
            keep = np.abs(along - offset) <= 3
            if keep.sum() < 3:
                profile.append("-")
                continue
            cx, cy = np.median(xy[keep], axis=0)
            profile.append(
                f"{cx:.1f},{cy:.1f},{np.percentile(z[keep], 98):.1f}/{np.ptp(across[keep]):.1f}"
            )
        line += " sections " + " ".join(profile)
    return line


def surfaces(step, rgb, depth, intrinsic, extrinsic, height):
    """Unlabelled optical profiles. Inputs are raw RGB-D planes and calibration."""
    if rgb.shape != (480, 640, 3) or depth.shape != (480, 640):
        raise ValueError("Unexpected D435 resolution")
    if not np.isfinite(depth).all() or not np.any(depth > 0):
        raise ValueError("Missing optical depth")
    rays = _rays(depth.shape, np.asarray(intrinsic, dtype=np.float64).tobytes())
    rays = rays * depth[..., None].astype(np.float32)
    extrinsic = extrinsic.astype(np.float32)
    xyz = (rays - 1000 * extrinsic[:, 3]) @ extrinsic[:, :3]
    xyz[..., 2] -= height * 1000
    lines = [
        (
            f"Head RGB-D tick {step}, 640x480. Visible depth patches above table, including "
            "robot, may split, merge or be occluded. UV from top left. Table mm. XY is "
            "visible footprint box center, long x short span and angle from +X. Sections "
            "along long axis: visible X,Y,top-Z/width (not solid centers)."
        )
    ]
    for v, u in _regions3d(depth, xyz):
        lines.append(
            f"UV {u.min()},{v.min()}..{u.max()},{v.max()} RGB {median8(rgb[v, u])} "
            + _profile(xyz[v, u])
        )
    return "\n".join(lines)
