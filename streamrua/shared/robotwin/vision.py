"""Anonymous visible surfaces measured from calibrated RGB and optical depth."""

from __future__ import annotations

import numpy as np


def head_rgbd(task):
    """Read each head sensor plane once, matching RoboTwin's optical depth."""
    cameras = task.cameras
    index = cameras.static_camera_name.index("head_camera")
    camera = cameras.static_camera_list[index]
    task.scene.update_render()
    camera.take_picture()
    rgba = (camera.get_picture("Color") * 255).clip(0, 255).astype(np.uint8)
    # RoboTwin masks optical Z by alpha after quantization to 8 bits. Round
    # in sensor precision before promoting to float64, as in the native API.
    depth = (-camera.get_picture("Position")[..., 2] * 1000.0).astype(np.float64)
    depth *= rgba[..., 3] / 255
    depth.setflags(write=False)
    return (
        rgba[..., :3].copy(),
        depth,
        camera.get_intrinsic_matrix().astype(float),
        camera.get_extrinsic_matrix().astype(float),
    )


def components(rgb, depth):
    """Split touching silhouettes on local hue/depth jumps, including hue wrap."""
    import cv2

    hue = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 0].astype(np.int16)
    valid = (np.ptp(rgb, axis=2) > 75) & np.isfinite(depth) & (depth > 0)
    depth = np.where(valid, depth, 0).astype(np.float32)
    # A pixel is a vertex. Interleave horizontal and vertical edge cells
    # so 4-connected labelling can cut through adjacent coloured surfaces.
    height, width = depth.shape
    graph = np.zeros((2 * height - 1, 2 * width - 1), dtype=np.uint8)
    graph[::2, ::2] = valid

    def connected(a, b):
        delta = np.abs(hue[a] - hue[b])
        return (
            valid[a]
            & valid[b]
            & (np.minimum(delta, 180 - delta) <= 10)
            & (np.abs(depth[a] - depth[b]) <= 50)
        )

    graph[::2, 1::2] = connected(np.s_[:, :-1], np.s_[:, 1:])
    graph[1::2, ::2] = connected(np.s_[:-1, :], np.s_[1:, :])
    _, labels = cv2.connectedComponents(graph, connectivity=4)
    return labels[::2, ::2]


def describe(rgb, depth, intrinsic, extrinsic, table_z):
    """Measure all large regions equally. Do not infer hidden geometry."""
    import cv2

    labels = components(rgb, depth)
    sizes = np.bincount(labels.ravel())
    inv = np.linalg.inv(intrinsic.astype(float))
    result = []
    for i in np.argsort(-sizes[1:], kind="stable")[:8] + 1:
        if sizes[i] < 30:
            break
        v, u = np.nonzero(labels == i)
        rays = np.column_stack((u + 0.5, v + 0.5, np.ones(len(u)))) @ inv.T
        xyz = (rays * depth[v, u, None] - 1000 * extrinsic[:, 3]) @ extrinsic[:, :3]
        xyz[:, 2] -= 1000 * table_z
        color = np.median(rgb[v, u], axis=0).astype(int).tolist()
        line = (
            f"UV {u.min()},{v.min()}..{u.max()},{v.max()} RGB {color} "
            f"Z {xyz[:, 2].min():.1f}..{xyz[:, 2].max():.1f}"
        )
        top = xyz[xyz[:, 2] >= np.percentile(xyz[:, 2], 98) - 1.5, :2]
        if len(top) >= 20:
            (x, y), (w, h), angle = cv2.minAreaRect(top.astype(np.float32))
            if min(w, h) > 3:
                line += f" top XY {x:.1f},{y:.1f} {w:.1f}x{h:.1f} at {angle:.1f} deg"
        result.append(line)
    return result
