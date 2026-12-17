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
