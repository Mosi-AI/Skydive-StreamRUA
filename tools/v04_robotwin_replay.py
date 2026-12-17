"""Replay only logged model commands on a fresh native RoboTwin instance."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from streamrua.actions.base import Move
from streamrua.bench.audit import integrity, read, require, rows
from streamrua.bench.recorder import hashes, hashfile, new_dir, save
from streamrua.bench.replay import compare
from streamrua.v04.audit import verify_numeric, verify_steps
from streamrua.v04.robotwin import create, evaluate

SIZE = (1920, 1080)
FPS = 30
SAMPLES = (8, 17, 25)


def decode_movie(path):
    """Leave the studio's YUV planes intact in the host-time encoder."""
    import imageio_ffmpeg

    return imageio_ffmpeg.read_frames(
        str(path),
        pix_fmt="yuv420p",
        bits_per_pixel=12,
        input_params=["-threads", "2", "-filter_threads", "1"],
        output_params=["-threads", "1"],
    )


def verify_reuse(config, doc, prior):
    """A text-only edit can refer only to the previous full camera upload."""
    require(
        config.get("reuse_frame")
        and doc.get("anchor")
        and doc.get("wire_image", "missing") is None
        and doc["view"] == 1
        and doc["version"] > 1
        and prior is not None
        and prior["seq"]
        == doc.get("reuse_image_seq")
        == doc.get("resume_seq")
        == doc["seq"] - 1
        and "wire_image" not in prior
        and prior["initial_step"] is None
        and prior["step"] == doc["image_step"]
        and prior["captured"] == doc["captured"]
        and prior["image_sha256"] == doc["image_sha256"],
        "Reused frame was not uploaded in the preceding turn",
    )


def _sources(root):
    integrity(root)
    config = read(root / "config.json")
    require(config["scene"] == "robotwin", "Expected a RoboTwin episode")
    age = config.get("anchor_age", 6)
    require(
        type(age) is int
        and age in (6, 12)
        and (
            "anchor_age" not in config
            or config.get("anchor")
            and config.get("reuse_frame")
            and config.get("context") == "steer"
        ),
        "Invalid historical camera limit",
    )
    inputs = {}
    prior = None
    sent = {e["seq"]: e for e in rows(root / "events.jsonl") if e["kind"] == "dispatch"}
    for path in sorted(root.glob("q[0-9]*/input.json")):
        doc = read(path)
        event = sent[doc["seq"]]
        require(
            path.parent.name == f"q{doc['seq']:03d}"
            and all(
                event[k] == doc[k] for k in ("step", "version", "view", "captured")
            ),
            f"Changed camera dispatch for {path.parent.name}",
        )
        require(
            ("anchor_age" in doc) == ("anchor_age" in config)
            and type(doc.get("anchor_age", 6)) is int
            and doc.get("anchor_age") == config.get("anchor_age")
            and ("anchor_elapsed_ns" in doc)
            == ("anchor_age" in config and bool(doc.get("anchor"))),
            "Changed camera-age experiment",
        )
        if doc.get("anchor"):
            elapsed = event["started"] - doc["captured"]
            require(
                config.get("anchor")
                and config.get("context") == "steer"
                and 0 <= elapsed <= age * 1_000_000_000
                and (
                    "anchor_age" not in config
                    or type(doc["anchor_elapsed_ns"]) is int
                    and doc["anchor_elapsed_ns"] == elapsed
                ),
                "Expired or unrequested historical frame",
            )
        if (
            doc.get("wire_image", "missing") is None
            or doc.get("reuse_image_seq") is not None
        ):
            verify_reuse(config, doc, prior)
        inputs.setdefault(doc["step"], []).append((path.parent, doc))
        prior = doc
    require(len(sent) == sum(map(len, inputs.values())), "Missing model input packets")
    return config, inputs


def _visits(root, events):
    """Recover the raw response line behind every actually started MOVE."""
    starts = {}
    for event in events:
        if event["kind"] != "start":
            continue
        step = event["step"] + 1
        require(step not in starts, f"Two actions own the same step {step}")
        raw = (root / f"q{event['seq']:03d}/output.txt").read_text(encoding="utf8")
        commands = [x.strip() for x in raw.splitlines() if x.strip()]
        require(
            0 <= event["index"] < len(commands)
            and commands[event["index"]] == event["line"],
            f"Unattributed MOVE at {step}",
        )
        starts[step] = event
    return starts


def check_clocks(steps, clocks):
    require(len(steps) == len(clocks) + 1, "Missing PhysX intervals")
    for i, row in enumerate(steps):
        require(
            row["frame"] == row["state"]["step"] == i
            and row["state"]["physics_steps"] == i * 25,
            f"Discontinuous simulation record at {i}",
        )
        if i == 0:
            continue
        clock = clocks[i - 1]
        times = clock["end_ns"]
        require(clock["step"] == i and len(times) == 25, f"Bad physics clock at {i}")
        require(
            steps[i - 1]["end"] < row["begin"] <= times[0] <= times[-1] <= row["end"]
            and times == sorted(set(times)),
            f"Nonmonotonic physics timing at {i}",
        )


def spectator_frames(root, steps, capture):
    """Account for every recorded spectator exposure, including both stills."""
    from PIL import Image

    require(capture in ("live", "demand"), "Unknown spectator capture mode")
    final = len(steps) - 1
    require(final > 0, "No control interval")
    frames = {i: row["rgb"] for i, row in enumerate(steps) if row["rgb"] is not None}
    if capture == "live":
        require(len(frames) == len(steps), "Missing live frame")
    else:
        require(list(frames) == [0], "Undeclared spectator exposure")
        last = read(root / "final.json")
        require(
            last["step"] == final and last["captured"] >= steps[final]["end"],
            "Invalid final spectator exposure",
        )
        frames[final] = last["rgb"]
    for i, name in ((0, "initial.png"), (final, "final.png")):
        with Image.open(root / name) as photo:
            require(
                photo.mode == "RGB"
                and hashlib.sha256(photo.tobytes()).hexdigest() == frames[i],
                f"Changed spectator still at step {i}",
            )
    return frames


def _input(env, folder, doc, initial, previous):
    import numpy as np
    from PIL import Image

    step = doc.get("image_step", env.step)
    anchor = doc.get("anchor", False)
    if anchor:
        require(
            previous is not None
            and previous[0] == step < env.step
            and previous[1] == doc["captured"]
            and doc["initial_step"] is None
            and (doc.get("wire_image") == "steer.png" or doc.get("reuse_image_seq")),
            f"Changed historical camera reference at step {env.step}",
        )
        current, depth = previous[2:]
        sensors = env.proprioception()
    else:
        require(step == env.step, f"Missing historical image flag at step {env.step}")
        current = env.image().convert("RGB")
        sensors = env.observe()
        depth = env._depth
        previous = step, doc["captured"], current, depth
    if doc["initial_step"] is None:
        combined = current
    else:
        require(doc["initial_step"] == 0, "Unknown historical input")
        combined = Image.new("RGB", (current.width * 2, current.height))
        combined.paste(initial)
        combined.paste(current, (current.width, 0))
    with Image.open(folder / "input.png") as saved:
        require(
            saved.size == combined.size
            and hashfile(folder / "input.png") == doc["image_sha256"]
            and hashlib.sha256(combined.tobytes()).hexdigest() == doc["rgb"]
            and saved.convert("RGB").tobytes() == combined.tobytes(),
            f"Changed RGB model input at step {env.step}",
        )
    if doc.get("wire_image") is not None:
        preview = current.copy()
        preview.thumbnail((320, 320), Image.Resampling.LANCZOS)
        path = folder / "steer.png"
        with Image.open(path) as wire:
            require(
                doc["wire_image"] == path.name
                and doc["view"] == 1
                and doc["version"] > 1
                and doc.get("resume_seq")
                and doc["initial_step"] is None
                and doc["wire_sha256"] == hashfile(path)
                and doc["wire_size"] == list(wire.size) == list(preview.size)
                and wire.convert("RGB").tobytes() == preview.tobytes(),
                f"Changed delivered camera input at step {env.step}",
            )
    require(
        doc["observation"] == sensors,
        f"Changed sensor observation at step {env.step}",
    )
    if env.info["adapter_revision"] >= 2:
        saved_depth = np.load(
            folder.parent / "depth" / f"{step}.npy", allow_pickle=False
        )
        require(
            np.array_equal(saved_depth, depth, equal_nan=True),
            f"Changed depth at step {step}",
        )
    return previous


class PandaVisuals:
    """Use upstream GLBs on the same rigid links, only during studio exposure."""

    def __init__(self, robot):
        import sapien

        self.components = []
        self.meshes = {}
        for arm in (robot.left_entity, robot.right_entity):
            for index in range(8):
                link = arm.find_link_by_name(f"panda_link{index}")
                original = link.entity.find_component_by_type(
                    sapien.render.RenderBodyComponent
                )
                require(len(original.render_shapes) == 1, "Unknown Panda visuals")
                shape = original.render_shapes[0]
                source = Path(shape.filename)
                require(
                    source.name == f"link{index}_cpu.glb",
                    f"Unexpected mesh {source.name}",
                )
                mesh = source.with_name(f"link{index}.glb")
                self.meshes[mesh.name] = hashfile(mesh)
                full = sapien.render.RenderShapeTriangleMesh(str(mesh), shape.scale)
                full.local_pose = shape.local_pose
                full.set_front_face(shape.get_front_face())
                component = sapien.render.RenderBodyComponent()
                component.attach(full)
                link.entity.add_component(component)
                component.visibility = 0.0
                self.components.append((original, component, original.visibility))

    @contextmanager
    def expose(self):
        try:
            for original, full, visibility in self.components:
                original.visibility = 0.0
                full.visibility = visibility
            yield
        finally:
            for original, full, visibility in self.components:
                full.visibility = 0.0
                original.visibility = visibility

    def close(self):
        for original, full, visibility in self.components:
            original.visibility = visibility
            full.entity.remove_component(full)
        self.components.clear()


def spectator(task, raster, framing):
    """A fixed physical camera independent of actors, motion and viewer overlays."""
    require(framing in ("original", "workbench"), "Unknown spectator framing")
    camera = task.camera(raster)
    if framing == "original":
        return camera
    import numpy as np
    import sapien

    # Look slightly lower from a higher vantage. Keep the near workspace
    # above the lower fifth of the screen reserved for speech captions.
    x = task.aim_x
    eye = np.array([x - 0.055, 0.568, 1.232])
    forward = [x, 0.026, 0.812] - eye
    forward /= np.linalg.norm(forward)
    left = np.cross([0, 0, 1], forward)
    left /= np.linalg.norm(left)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
    pose[:3, 3] = eye
    camera.entity.set_pose(sapien.Pose(pose))
    camera.set_fovy(np.deg2rad(37.5))
    return camera


class Studio:
    """One image at reset and three physical samples per 10 Hz control tick."""

    def __init__(
        self, stack, env, output, *, raster_height, full_detail, framing="original"
    ):
        import imageio_ffmpeg

        from streamrua.v04.robotwin.environment import projection

        self.env = env
        self.visuals = (
            stack.enter_context(closing(PandaVisuals(env.task.robot)))
            if full_detail
            else None
        )
        self.raster = (raster_height * 16 // 9, raster_height)
        self.cam = spectator(env.task, self.raster, framing)
        self.matrix = projection(self.cam, env.info["table_z_m"])
        self.matrix[:2] *= SIZE[1] / raster_height
        scale = []
        if self.raster != SIZE:
            scale = [
                "-vf",
                f"scale={SIZE[0]}:{SIZE[1]}:flags=lanczos",
            ]
        self.file = stack.enter_context(
            (output / "frames.jsonl").open("x", buffering=1)
        )
        self.movie = stack.enter_context(
            closing(
                imageio_ffmpeg.write_frames(
                    str(output / "studio.mp4"),
                    self.raster,
                    fps=FPS,
                    codec="libx264",
                    quality=None,
                    macro_block_size=1,
                    ffmpeg_log_level="error",
                    output_params=[
                        "-filter_threads",
                        "1",
                        *scale,
                        "-threads",
                        "2",
                        "-preset",
                        "fast",
                        "-crf",
                        "13",
                        "-movflags",
                        "+faststart",
                    ],
                )
            )
        )
        self.movie.send(None)
        self.frame = 0

    def draw(self, substep):
        from streamrua.v04.robotwin.environment import capture, project
        from streamrua.v04.robotwin.scene import BASE_H

        if substep != 0 and substep not in SAMPLES:
            return
        step = self.env.step + int(substep > 0)
        tick = self.env.step * 25 + substep
        timestamp = self.times[substep - 1] if substep else self.times[0]
        tcp, _ = self.env._tcp()
        with ExitStack() as exposure:
            if self.visuals:
                exposure.enter_context(self.visuals.expose())
            rgb = capture(self.env.task.scene, self.cam).tobytes()
        self.movie.send(rgb)

        def centers(bodies, offset=0.0):
            # Only in the offline replay, after rendering the physical frame.
            result = {}
            for name, body in bodies.items():
                xyz = body.pose.p.astype(float)
                xyz[2] += offset - self.env.info["table_z_m"]
                result[name] = project(self.matrix, xyz)
            return result

        doc = {
            "frame": self.frame,
            "step": step,
            "substep": substep,
            "physics_step": tick,
            "sim_s": tick / 250,
            "host_ns": timestamp,
            "tcp_px": project(self.matrix, tcp),
            "objects_px": centers(self.env.task.pieces),
            "bins_px": centers(self.env.task.bins, BASE_H),
            "rgb": hashlib.sha256(rgb).hexdigest(),
        }
        if self.env.info.get("dual_arm"):
            other = self.env.second_proprioception()
            doc["right_tcp_px"] = project(self.matrix, [other.x, other.y, other.z])
        print(json.dumps(doc, allow_nan=False), file=self.file)
        self.frame += 1


class Stills:
    """Alternate views of measured states during a native command replay."""

    def __init__(
        self, stack, env, output, raster_height, framing="original", *, preview=False
    ):
        self.preview = preview
        if preview:
            raster_height = 540
        self.visuals = stack.enter_context(closing(PandaVisuals(env.task.robot)))
        self.size = (raster_height * 16 // 9, raster_height)
        self.camera = spectator(env.task, self.size, framing)
        self.front = self.camera.entity.pose
        self.output = output
        self.samples = []

    def draw(self, env):
        import numpy as np
        import sapien

        from streamrua.v04.robotwin.environment import capture, project, projection

        def look(eye):
            forward = np.array([-0.16, -0.04, 0.845]) - eye
            forward /= np.linalg.norm(forward)
            left = np.cross([0, 0, 1], forward)
            left /= np.linalg.norm(left)
            mat = np.eye(4)
            mat[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
            mat[:3, 3] = eye
            return sapien.Pose(mat)

        before = env.state()
        with self.visuals.expose():
            views = [("front", self.front)]
            if not self.preview:
                views.extend(
                    (
                        ("left", look([0.145, 0.374, 1.084])),
                        ("right", look([-0.465, 0.374, 1.084])),
                        ("elevated", look([-0.16, 0.228, 1.337])),
                    )
                )
            for name, pose in views:
                self.camera.entity.set_pose(pose)
                picture = capture(env.task.scene, self.camera)
                matrix = projection(self.camera, env.info["table_z_m"])
                filename = f"step-{env.step:04d}-{name}.png"
                picture.save(self.output / filename)
                self.samples.append(
                    {
                        "step": env.step,
                        "physics_step": before["physics_steps"],
                        "file": filename,
                        "size": self.size,
                        "rgb": hashlib.sha256(picture.tobytes()).hexdigest(),
                        "film_projection_from_table_m": matrix.tolist(),
                        "tcp_px": project(matrix, before["eef"]),
                    }
                )
        require(before == env.state(), "Still camera changed the physical state")


def replay(
    root,
    output,
    movie=False,
    *,
    raster_height=1440,
    full_detail=True,
    rgbd=None,
    still_steps=(),
    still_preview=False,
    record_feedback=False,
    check_ik=False,
    pace_probe=None,
    framing="original",
):
    require(
        pace_probe in (None, "burst", "substep")
        and not (pace_probe and (movie or still_steps)),
        "Keep wall-clock probes separate from camera production",
    )
    require(
        framing == "original" or framing == "workbench" and (movie or still_steps),
        "Select framing only with --movie or --still-step",
    )
    require(not still_preview or still_steps, "Select exact still steps for a preview")
    config, inputs = _sources(root)
    events = rows(root / "events.jsonl")
    steps = rows(root / "steps.jsonl")
    clocks = rows(root / "physics-clock.jsonl")
    verify_steps(steps)
    verify_numeric(root, config, events, steps)
    check_clocks(steps, clocks)
    starts = _visits(root, events)
    action_type = Move
    dual = config.get("dual_arm", False)
    team = config.get("team", False)
    pose6d = config.get("pose6d", False)
    if pose6d:
        from streamrua.v04.pose6 import PoseMove
        from streamrua.v04.robotwin.dual_pose import DualPoseMove

        action_type = DualPoseMove if dual else PoseMove
    elif dual:
        from streamrua.v04.robotwin.dual_program import DualMove

        action_type = DualMove
    checked = 0
    exact = 0
    historical = reduced = reused = 0
    previous = None
    active = None
    studio = None
    stills = None
    require(
        not still_steps
        or (
            not movie
            and full_detail
            and all(0 <= i < len(steps) for i in still_steps)
            and len(set(still_steps)) == len(still_steps)
        ),
        "Select distinct valid still steps in a separate full-mesh replay",
    )
    with ExitStack() as stack:
        original = read(root / "environment.json")
        require(original.get("pose6d", False) == pose6d, "Pose protocol mismatch")
        revision = original.get("adapter_revision", 1)
        original_rgbd = original.get("rgbd", "native")
        capture = original.get("capture", "live")
        original_feedback = "joint_feedback" in original
        if original_feedback:
            from streamrua.v04.robotwin.feedback import schema

            require(original["joint_feedback"] == schema(), "Unknown solver record")
        feedback = original_feedback or record_feedback
        ik = original.get("ik_validation", "preflight" if dual else "tick")
        previews = spectator_frames(root, steps, capture)
        env = stack.enter_context(
            closing(
                create(
                    config["seed"],
                    output,
                    revision=revision,
                    rgbd=rgbd or original_rgbd,
                    capture=capture,
                    dual_arm=dual,
                    team=team,
                    pose6d=pose6d,
                    numerals=original.get("numerals", "standard"),
                    speech=original.get("opening_speech", "standard"),
                    pacing=pace_probe or "burst",
                    feedback="dense" if feedback else "ticks",
                    ik="preflight" if check_ik else ik,
                    velocity=original.get("velocity_profile", "constant"),
                )
            )
        )
        for key in ("backend", "upstream_revision", "physics_hz", "film_size", "seed"):
            require(env.info[key] == original[key], f"Changed {key}")
        initial = env.image()
        if movie:
            studio = Studio(
                stack,
                env,
                output,
                raster_height=raster_height,
                full_detail=full_detail,
                framing=framing,
            )
            env.task.render_substep = studio.draw
            studio.times = [steps[0]["end"]]
            studio.draw(0)
        elif still_steps:
            stills = Stills(
                stack, env, output, raster_height, framing, preview=still_preview
            )
        due = 0
        probe = (
            stack.enter_context((output / "probe-clock.jsonl").open("x"))
            if pace_probe
            else None
        )
        for i, row in enumerate(steps):
            if i:
                if probe:
                    wait_ns = due - time.monotonic_ns()
                    if wait_ns > 0:
                        time.sleep(wait_ns / 1e9)
                if studio:
                    studio.times = clocks[i - 1]["end_ns"]
                if i in starts:
                    entry = starts[i]
                    require(
                        entry["interrupted"] == (active is not None)
                        and row["requested"] == entry["version"],
                        f"Unexpected handover at {i}",
                    )
                    env.start(action_type.parse(entry["line"], env.info["limits"]))
                    active = entry
                if probe:
                    begin = time.monotonic_ns()
                if row["hold"]:
                    require(active is None, f"Unexpected hold at {i}")
                    env.hold()
                else:
                    require(
                        active is not None
                        and row["owner"] == active["version"]
                        and all(row[k] == active[k] for k in ("seq", "index", "line")),
                        f"Command ownership mismatch at {i}",
                    )
                    require(env.tick() == row["done"], f"Wrong completion at step {i}")
                    if row["done"]:
                        active = None
                if probe:
                    end = time.monotonic_ns()
                    due = begin + round(1e9 / env.info["hz"])
                    print(
                        json.dumps({"step": i, "begin": begin, "end": end}),
                        file=probe,
                    )
            current = env.state()
            compare(current, row["state"], key=f"step {i}")
            exact += int(current == row["state"])
            if i in still_steps:
                require(current == row["state"], f"Physical state at {i} is not exact")
                stills.draw(env)
            if i in previews:
                image = env.frame()
                require(
                    hashlib.sha256(image.tobytes()).hexdigest() == previews[i],
                    f"Camera changed at step {i}",
                )
            for folder, doc in inputs.get(i, []):
                previous = _input(env, folder, doc, initial, previous)
                historical += int(doc.get("anchor", False))
                reduced += int(doc.get("wire_image") is not None)
                reused += int(doc.get("reuse_image_seq") is not None)
                checked += 1
            if i % 50 == 0:
                print(f"Checked step {i}/{len(steps) - 1}", flush=True)
        require(checked == sum(map(len, inputs.values())), "Missing sensor inputs")
    result = {
        "episode": root.name,
        "source_hashes_sha256": hashfile(root / "hashes.json"),
        "replay_script_sha256": hashfile(Path(__file__)),
        "recorded_rgbd": original_rgbd,
        "replayed_rgbd": env.info["rgbd"],
        "capture": capture,
        "new_inference": False,
        "states": len(steps),
        "exact_states": exact,
        "tolerance": 1e-6,
        "exact_frames": len(previews),
        "exact_inputs": checked,
        "anchored_inputs": historical,
        "reduced_inputs": reduced,
        "text_only_edits": reused,
        "attributed_moves": len(starts),
        "physical_steps": 25 * len(clocks),
    }
    if config["command"] == "run" and events[-1]["kind"] == "completed":
        score = evaluate(
            steps, events, config["reverse"], dual_arm=dual, team=team, pose6d=pose6d
        )
        compare(score, read(root / "summary.json"), key="score")
        result["score"] = score
    if feedback:
        from streamrua.v04.robotwin.feedback import FILE, load

        samples = load(output, len(clocks))
        recorded = hashfile(output / FILE)
        if original_feedback:
            require(
                hashfile(root / FILE) == recorded,
                "PhysX feedback differs from the original episode",
            )
        result["joint_feedback"] = {
            "samples_with_reset": len(samples),
            "sha256": recorded,
            "verified_against_original": original_feedback,
            "original_ik": ik,
            "replay_ik": env.info["ik_validation"],
        }
    if pace_probe:
        result["pace_probe"] = pace_probe
    if framing != "original":
        result["framing"] = framing
    if stills:
        result["stills"] = {
            **({"single_lens_preview": True} if still_preview else {}),
            "full_visual_meshes_sha256": stills.visuals.meshes,
            "samples": stills.samples,
        }
    if studio:
        with closing(decode_movie(output / "studio.mp4")) as video:
            header = next(video)
            require(
                header["size"] == SIZE and header["fps"] == FPS,
                "Video geometry changed",
            )
            count = sum(1 for _ in video)
        require(count == studio.frame == 3 * len(clocks) + 1, "Incomplete studio film")
        result["studio"] = {
            "frames": count,
            "fps": FPS,
            "size": list(SIZE),
            "source_substeps": list(SAMPLES),
            "render_size": list(studio.raster),
            "downsample": "Lanczos" if studio.raster != SIZE else None,
            "full_visual_meshes_sha256": studio.visuals.meshes
            if studio.visuals
            else {},
            "frame_digest": "SHA256 of raw RGB before scaling and video compression",
            "film_projection_from_table_m": studio.matrix.tolist(),
            "projections": (
                "Offline 1080p camera coordinates of the pad midpoint, object "
                "origins and bin floor centers. Occlusion is possible."
            ),
            "timebase": "Simulation, 30 fps. Original host times are in frames.jsonl.",
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument(
        "--out", type=Path, required=True, help="Parent for a new replay folder"
    )
    parser.add_argument(
        "--movie", action="store_true", help="Render a 1080p simulation-time camera"
    )
    parser.add_argument(
        "--framing",
        default="original",
        choices=("original", "workbench"),
        help="Use a fixed, elevated spectator camera with room below the workspace for subtitles",
    )
    parser.add_argument(
        "--still-step",
        nargs="+",
        type=int,
        default=(),
        help="Render four PNG camera views at each exact recorded control step",
    )
    parser.add_argument(
        "--still-preview",
        action="store_true",
        help="With --still-step render only the selected lens at 960 by 540",
    )
    parser.add_argument(
        "--raster-height",
        type=int,
        choices=(1080, 1440, 2160),
        default=1440,
        help="Native 16:9 render height before downsampling to 1080p",
    )
    parser.add_argument(
        "--preview-mesh",
        action="store_true",
        help="Use simplified online visuals for the movie",
    )
    parser.add_argument(
        "--record-feedback",
        action="store_true",
        help="Collect replay-only 250 Hz joint registers for an older recording",
    )
    parser.add_argument(
        "--check-ik",
        action="store_true",
        help="Cross-check the original commands with whole-segment IK validation",
    )
    parser.add_argument(
        "--pace-probe",
        choices=("burst", "substep"),
        help="Measure the 10 Hz replay clock without new model calls or video",
    )
    parser.add_argument(
        "--rgbd",
        choices=("native", "single"),
        help="Cross-check a different D435 capture path against the original inputs",
    )
    args = parser.parse_args()
    output = new_dir(args.out, "robotwin-check")
    print("Replay", output, flush=True)
    try:
        report = replay(
            args.episode,
            output,
            movie=args.movie,
            raster_height=args.raster_height,
            full_detail=not args.preview_mesh,
            rgbd=args.rgbd,
            still_steps=args.still_step,
            still_preview=args.still_preview,
            record_feedback=args.record_feedback,
            check_ik=args.check_ik,
            pace_probe=args.pace_probe,
            framing=args.framing,
        )
        save(output / "report.json", report)
        print(json.dumps(report, indent=2))
    except Exception as error:
        save(output / "error.json", {"error": str(error)})
        raise
    finally:
        hashes(output)


if __name__ == "__main__":
    main()
