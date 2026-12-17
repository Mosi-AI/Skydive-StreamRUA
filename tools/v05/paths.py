"""Display-only projection of executed commands and measured pad midpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from streamrua.bench.recorder import hashfile
from streamrua.v05.audit import demand, load, rows

from .timeline import write


def lens(folder, initial):
    from streamrua.v05.libero.observer import Observer
    from streamrua.v05.libero.trace import load_sim, restore

    model, data = load_sim(folder)
    restore(model, data, initial)
    base = data.body("robot0_base")
    origin = base.xpos.copy()
    rotation = base.xmat.reshape(3, 3).copy()
    demand(
        np.allclose(
            origin + rotation @ initial["eef"],
            data.site("gripper0_right_grip_site").xpos,
            atol=1e-8,
        ),
        "Unexpected tool frame",
    )
    observer = Observer(model)
    try:
        observer.renderer.update_scene(
            data, camera=observer.camera, scene_option=observer.options
        )
        pair = observer.renderer.scene.camera
        eye = np.mean([v.pos.astype(float) for v in pair], axis=0)
        up = pair[0].up.astype(float)
        forward = pair[0].forward.astype(float)
        side = np.cross(forward, up)
        f = 1080 * pair[0].frustum_near / (pair[0].frustum_top - pair[0].frustum_bottom)
    finally:
        observer.close()
    frame = np.vstack((side, -up, forward))
    return (
        np.array([[f, 0, 960], [0, f, 540], [0, 0, 1]])
        @ frame
        @ np.column_stack((rotation, origin - eye))
    )


def measure(folder, directory):
    info = load(folder / "meta.json")
    scene = info["scene"]
    trace = load(directory / (scene + ".json"))
    demand(hashfile(folder / "receipts.json") == trace["source"], "Wrong capture")
    states = rows(folder / "states.jsonl")
    if scene == "libero":
        matrix = lens(folder, states[0]["state"])
    elif scene == "twin":
        matrix = np.array(info["info"]["film_projection_from_table_m"])

    def pixel(xyz):
        if scene == "dojo":
            from streamrua.v04.dojo.scene import film_pixel

            point = film_pixel(info["info"]["film_camera"], xyz)
            return None if point is None else [round(float(x), 2) for x in point]
        x, y, z = matrix @ np.r_[xyz, 1.0]
        demand(z > 0, "Behind camera")
        return [round(float(x / z), 2), round(float(y / z), 2)]

    if scene == "twin":
        from streamrua.v05.twin.feedback import read_samples, sample_times
        from streamrua.v05.twin.provenance import tool

        xyz = tool(read_samples(folder, states))[0]
        stamps = sample_times(folder, states)
        projected = (
            np.column_stack((xyz.reshape(-1, 3), np.ones(len(xyz) * 2))) @ matrix.T
        )
        uv = (projected[:, :2] / projected[:, 2:]).reshape(-1, 2, 2)
        for index, state in enumerate(states):
            demand(
                np.allclose(
                    uv[index * 25, 0], state["state"]["film_tcp_px"], atol=0.1, rtol=0
                ),
                "Mismatched TCP",
            )
        zero = next(
            e["start_ns"]
            for e in rows(folder / "events.jsonl")
            if e["event"] == "speech"
        )
        track = [
            [round((ns - zero) * 1e-9, 6) if i else 0, *uv[i].round(2).tolist()]
            for i, ns in enumerate(stamps)
        ]
    else:
        track = [
            [m[0], pixel(row["state"]["eef"])]
            for m, row in zip(trace["samples"], states, strict=True)
        ]
    targets = []
    for act in trace["actions"]:
        tokens = act["line"].split()
        if scene == "twin":
            selector = tokens[1]
            xyz = [
                pixel(np.array(tokens[2 + 7 * i : 5 + 7 * i], float) / 1000)
                for i in range(len(selector))
            ]
            by_arm = dict(zip(selector, xyz, strict=True))
            points = [by_arm.get(arm) for arm in "LR"]
        else:
            points = [pixel(np.array(tokens[1:4], float) / 1000)]
        targets.append([act["first"], act["end"], *points])
    doc = {
        "scene": scene,
        "source": trace["source"],
        "size": [1920, 1080],
        "measured": track,
        "commanded": targets,
    }
    write(directory / f"{scene}-path.json", doc)
    print(scene, len(track), "measurements", targets[:2])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    measure(args.source, args.directory)
