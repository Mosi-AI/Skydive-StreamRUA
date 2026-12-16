"""Verify a saved trajectory and render a low-angle view on a fresh simulation."""

from __future__ import annotations

import argparse
import hashlib
from contextlib import ExitStack, closing
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from ..audit import read, require, rows
from ..recorder import hashes, hashfile, new_dir, save
from ..replay import compare
from . import create

SIZE = (640, 360)


def _camera(scene):
    import sapien

    camera = scene.add_camera("lift_profile", *SIZE, np.deg2rad(46), 0.015, 4.0)
    forward = np.array([0.0, -1.0, -0.05])
    forward /= np.linalg.norm(forward)
    left = np.array([1.0, 0.0, 0.0])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
    pose[:3, 3] = [0.0, 0.37, 0.878]
    camera.entity.set_pose(sapien.Pose(pose))
    return camera


def _clearance(env, label):
    # World height of the lowest corner above the physical tabletop.
    block = env.actors[label]
    mat = block.get_pose().to_transformation_matrix()
    bottom = mat[2, 3] - np.abs(mat[2, :3]) @ block.config["extents"]
    return float(bottom - env.task.table.get_pose().p[2])


def inspect_episode(episode: Path, output: Path, video: bool = False):
    """The source is read-only. Replay commands, never restore poses from the log."""
    manifest = read(episode / "hashes.json")
    for name in ("config.json", "environment.json", "events.jsonl", "steps.jsonl"):
        require(hashfile(episode / name) == manifest[name], f"Changed input {name}")
    config = read(episode / "config.json")
    require(config["scene"] == "robotwin", "Expected a RoboTwin episode")
    events = rows(episode / "events.jsonl")
    steps = rows(episode / "steps.jsonl")
    require(events[-1]["kind"] == "scored", "Missing final score")
    require(events[-1]["step"] == len(steps) - 1, "Incomplete trajectory")
    target = events[-1]["expected"]
    starts = {e["step"] + 1: e["line"] for e in events if e["kind"] == "start"}
    inputs = {}
    for event in events:
        if event["kind"] == "dispatch":
            inputs.setdefault(event["step"], []).append(event["seq"])
    snapshots = {0: "initial", len(steps) - 1: "final"}
    for index, line in starts.items():
        if line.startswith("LIFT "):
            snapshots[index - 1] = "before_lift"
    matched_inputs = 0
    clearances = {}
    with ExitStack() as stack:
        env = stack.enter_context(
            closing(
                create(
                    config["seed"], output, swap_labels=config.get("swap_labels", False)
                )
            )
        )
        require(
            env.info["task"] == read(episode / "environment.json")["info"]["task"],
            "Different task",
        )
        camera = _camera(env.task.scene)
        if video:
            writer = stack.enter_context(
                closing(
                    imageio_ffmpeg.write_frames(
                        str(output / "profile.mp4"),
                        SIZE,
                        fps=env.info["hz"],
                        codec="libx264",
                        quality=None,
                        macro_block_size=1,
                        ffmpeg_log_level="error",
                        output_params=[
                            "-threads",
                            "2",
                            "-crf",
                            "16",
                            "-movflags",
                            "+faststart",
                        ],
                    )
                )
            )
            writer.send(None)
        for i, row in enumerate(steps):
            if i:
                if i in starts:
                    env.start(starts[i])
                if row["line"] == "HOLD":
                    env.hold()
                else:
                    require(env.tick() == row["done"], f"Action timing at {i}")
            compare(env.state(), row["state"], f"Step {i}")
            digest = hashlib.sha256(env.frame().tobytes()).hexdigest()
            require(digest == row["rgb"], f"Head RGB mismatch at {i}")
            for seq in inputs.get(i, []):
                name = f"q{seq:02d}/input.png"
                require(
                    hashfile(episode / name) == manifest[name], f"Changed input {name}"
                )
                with Image.open(episode / name) as original:
                    annotated = env.image()
                    require(
                        annotated.size == original.size
                        and annotated.tobytes() == original.convert("RGB").tobytes(),
                        f"Annotated image mismatch at {i}",
                    )
                matched_inputs += 1
            if video or i in snapshots:
                camera.take_picture()
                rgb = (
                    (camera.get_picture("Color")[:, :, :3] * 255)
                    .clip(0, 255)
                    .astype("uint8")
                )
                if video:
                    writer.send(rgb.tobytes())
                if i in snapshots:
                    name = snapshots[i]
                    Image.fromarray(rgb).save(output / f"{name}.png")
                    clearances[name] = {
                        "step": i,
                        "clearance_m": _clearance(env, target),
                    }
        score = env.score(target)
        compare(score, events[-1]["score"], "Score")
    if video:
        with closing(imageio_ffmpeg.read_frames(str(output / "profile.mp4"))) as reader:
            meta = next(reader)
            require(meta["size"] == SIZE, "Wrong video size")
            require(sum(1 for _ in reader) == len(steps), "Missing video frames")
    return {
        "episode": episode.name,
        "source_hashes_sha256": hashfile(episode / "hashes.json"),
        "model_rerun": False,
        "states_checked": len(steps),
        "exact_head_rgb": len(steps),
        "exact_annotated_inputs": matched_inputs,
        "profile_video_frames": len(steps) if video else 0,
        "target": target,
        "snapshots": clearances,
        "score": score,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument(
        "--out", type=Path, required=True, help="Parent for a new profile directory"
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Also encode and decode the side camera video",
    )
    args = parser.parse_args()
    output = new_dir(args.out, "profile")
    print("RoboTwin profile", output, flush=True)
    try:
        report = inspect_episode(args.episode, output, args.video)
        save(output / "report.json", report)
        print(report)
    except Exception as error:
        save(output / "error.json", {"episode": args.episode.name, "error": str(error)})
        raise
    finally:
        hashes(output)


if __name__ == "__main__":
    main()
