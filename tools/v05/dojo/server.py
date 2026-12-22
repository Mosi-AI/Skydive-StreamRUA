"""Exclusive Isaac Sim worker for the custom continuous General Pickup task."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import socket
import time
import traceback
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from streamrua.shared.dojo.layout import FILM_VIEWS, prepare, spectator
from streamrua.shared.dojo.protocol import (
    DEPTH_FORMAT,
    FILM_SIZES,
    MAX_STEPS,
    VERSION,
    receive,
    send,
    validate_request,
)
from tools import bench_native_frame as native
from tools.bench_isaac_server import offline


@dataclass(frozen=True)
class Rendering:
    size: tuple[int, int]
    view: str
    fabric: bool
    fast_reads: bool
    timed_substeps: bool = False
    physics_inference: bool = False


def _advance(env, action, *, inference=False):
    """Scope optional torch bookkeeping changes to the native actuator call."""
    if inference:
        import torch

        with torch.inference_mode():
            return env.take_action(action)
    return env.take_action(action)


def _cameras(env, rendering=None):
    """Keep the native head. Only a requested spectator gets an RTX product."""
    from omegaconf import open_dict

    config = env.camera_manager.init_config
    with open_dict(config):
        for key in ("cam_left_wrist", "cam_right_wrist"):
            config.pop(key, None)
        if rendering is None:
            config.pop("cam_film", None)
            config.annotator.pop("cam_film", None)
            return

    from env.camera_manager.camera_manager import REAL_MAP

    size = rendering.size
    real = {
        "resolution": tuple(size),
        "focal_length": 17.5,
        "horizontal_aperture": 20.955,
        "vertical_aperture": 20.955 * size[1] / size[0],
        "clipping_range": (0.005, 10.0),
    }
    REAL_MAP["v04_film"] = real
    with open_dict(config):
        config.cam_film = {"camera": spectator(*FILM_VIEWS[rendering.view])}
        config.annotator.cam_film = {
            "enabled": True,
            "rgb_capture": {"type": "rgb", "device": "cpu"},
        }


def _joint_sampler(manager):
    """Fetch both target and measured joint states after each native solver tick."""
    arms = {}
    for i, robot in enumerate(manager.robot_list):
        if robot.type == "target":
            side = robot.arm_name.split("_")[0]
            indices = tuple(
                map(int, (*robot.arm_joint_indices, *robot.gripper_joint_indices))
            )
            if len(indices) != 8 or len(set(indices)) != 8:
                raise RuntimeError("Unexpected ARX X5 joint order")
            arms[side] = manager.robot_key[i].data, indices
    ordered = arms["left"], arms["right"]

    def sample():
        drive, actual = [], []
        for data, indices in ordered:
            command = data.joint_pos_target[0].tolist()
            measured = data.joint_pos[0].tolist()
            drive.extend(command[i] for i in indices)
            actual.extend(measured[i] for i in indices)
        return {"target": drive, "qpos": actual}

    return sample


def _fast_readers(manager):
    """Read single-environment CPU joint snapshots without cloning the whole
    articulation or invoking deepcopy on a storage object. Never cache values.
    """
    import numpy as np

    if manager.num_envs != 1:
        raise ValueError("Expected exactly one X5 scene")

    def accessor(attribute, native_read):
        views = {}
        for i, robot in enumerate(manager.robot_list):
            data = manager.robot_key[i].data
            if data.joint_pos.device.type != "cpu":
                raise RuntimeError("Only CPU PhysX joint reads supported")
            views[id(robot)] = data, list(getattr(robot, attribute))

        def read(robot, env_idx_list=None):
            if env_idx_list is not None and 0 not in env_idx_list:
                return {0: None}
            data, indices = views[id(robot)]
            # Integer array indexing makes a separate snapshot, matching
            # RoboDojo's ownership and dtype even after a simulation step.
            return {0: data.joint_pos.detach().numpy()[0, indices]}

        for robot in manager.robot_list:
            sample = read(robot)[0]
            original = native_read(robot)[0]
            if sample.dtype != original.dtype or not np.array_equal(sample, original):
                raise RuntimeError("Unexpected ARX X5 encoder readings")
        return read

    manager.get_joint = accessor("arm_joint_indices", manager.get_joint)
    manager.get_end_effector_real_val = accessor(
        "gripper_joint_indices", manager.get_end_effector_real_val
    )


def _contacts(labels, *, timed=False):
    """Observe native placement predicates separately on each 4 ms substep."""
    from env.scene_manager.placement_monitor import PlacementContactMonitor

    class ContactSamples(PlacementContactMonitor):
        views = None

        def snapshot_positions(self, env_idx_list, func_parser):
            # Keep the reward monitor's private previous poses. With Fabric
            # the same post-solver transforms are already available through
            # checked rigid views, without rebuilding a USD matrix per item.
            if self.views is None or func_parser is None:
                return super().snapshot_positions(env_idx_list, func_parser)
            import numpy as np

            for index in env_idx_list:
                if index != 0:
                    raise RuntimeError("Unexpected extra simulation")
                previous = func_parser.pre_state[index]
                for name, view in self.views.items():
                    xyz, quat = _read_view(view)
                    previous.setdefault(name, {})["pose"] = np.array(
                        [*xyz, *quat], dtype=np.float32
                    )

        def begin_action(self, env_idx_list, ended_flags=None):
            super().begin_action(env_idx_list, ended_flags)
            self.samples = []
            self.joint_samples = []
            if timed:
                self.sampled_ns = []

        def _contact_points(self, data, header):
            # This task records two contact predicates. One valid point per
            # actor pair suffices for both, including the native finger test.
            # Avoid converting every carb vector via NumPy's array protocol.
            import numpy as np

            start = header.contact_data_offset
            for i in range(start, start + header.num_contact_data):
                hit = data[i]
                v = hit.impulse
                force = math.hypot(v[0], v[1], v[2])
                if not math.isfinite(force) or force < self.min_contact_impulse:
                    continue
                p = hit.position
                point = (p[0], p[1], p[2])
                if all(map(math.isfinite, point)):
                    yield np.array(point)
                    return

        def record_substep(self):
            if not self._active:
                return
            if self._active != {0}:
                raise RuntimeError("Expected a single active simulation")
            # RoboDojo normally retains evidence for an entire control window.
            # Read each substep independently to distinguish a transient touch.
            self._held[0].clear()
            self._support_points[0].clear()
            super().record_substep()
            self.joint_samples.append(self.encoders())
            if timed:
                # Host observation of post-solver feedback, never a simulated
                # timestamp or a linear interpolation over a control window.
                self.sampled_ns.append(time.monotonic_ns())
            self.samples.append(
                {
                    label: (
                        self.is_held(0, label),
                        bool(self.get_support_points(0, label, "table")),
                    )
                    for label in self.item_supports
                }
            )

    return ContactSamples(1, {label: "table" for label in labels})


def reset(env, root, seed, rendering):
    """Install the task at scene construction. There is no reset operation in flight."""
    if env.num_envs != 1 or env.sim is not None:
        raise RuntimeError("Expected a new native environment")
    source = Path(env.seed_manager.seed_info[3]["scene_layout"])
    if not source.samefile(root / native.LAYOUT):
        raise RuntimeError("RoboDojo layout mismatch")
    _cameras(env, rendering)
    layout, labels, transform = prepare(env.seed_manager.get_seed_scene_info(3), seed)
    digest = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
    env.placement_monitor = _contacts(labels, timed=rendering.timed_substeps)
    env.step_lim = MAX_STEPS

    def finished():
        # The upstream single-lift reward ends immediately on the first lift.
        # This custom episode is instead closed by the client after the dialogue.
        if env.unstable_envs or env.take_action_cnt[0] >= MAX_STEPS:
            env.end_flag[0] = True
        return bool(env.end_flag[0])

    env.is_episode_end = finished
    upstream = env.seed_manager.get_seed_scene_info

    def scene(index):
        if index != 3:
            raise ValueError("Unexpected scene request")
        return layout

    try:
        env.seed_manager.get_seed_scene_info = scene
        env.reset(seed=[3])
    finally:
        env.seed_manager.get_seed_scene_info = upstream
    if (
        env.current_env_seed_map != {0: 3}
        or finished()
        or not math.isclose(env.dt, 0.004)
    ):
        raise RuntimeError("Invalid or unstable initial scene")
    if not env.placement_monitor._bound:
        raise RuntimeError("No contact instrumentation")
    env.placement_monitor.encoders = _joint_sampler(env.robot_manager)
    return {"layout_transform": transform, "layout_sha256": digest}


def _sensors(env, size, render):
    """A null spectator size requests only the native calibrated head RGB-D."""
    import numpy as np
    from env.camera_manager.capture.render_sync import dispatcher_time

    if not render:
        # RoboDojo supports proprioception with the camera manager detached.
        # This callback is synchronous. No other thread can read the manager.
        manager = env.obs_manager
        capture = manager.capture_manager
        try:
            manager.capture_manager = None
            obs = manager.get_obs(env_idx_list=[0])[0]
        finally:
            manager.capture_manager = capture
        return obs, None, {"has_image": False}, ()
    stamp = dispatcher_time()
    if env.physx_monitor_enabled:
        obs = env.get_obs()
    else:
        # Online RoboDojo returns a deep copy for asynchronous policy clients.
        # Here the socket consumes each view synchronously before the next step.
        env.obs_manager.render_for_capture()
        obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
    fresh = dispatcher_time()
    if fresh is None or not math.isfinite(fresh) or fresh == stamp:
        raise RuntimeError("No fresh RTX exposure")

    def color(view, shape):
        pixels = view["color"]
        if (
            pixels.shape != shape
            or pixels.dtype != np.uint8
            or np.ptp(pixels[::16, ::16]) < 2
        ):
            raise RuntimeError("Blank or malformed RTX exposure")
        return memoryview(np.ascontiguousarray(pixels))

    head = obs["vision"]["cam_head"]
    rgb = color(head, (480, 640, 3))
    calibration, plane = native.head_depth(head)
    fields = {"head": dict(calibration, depth=DEPTH_FORMAT), "has_image": True}
    views = (rgb, memoryview(plane))
    if size is not None:
        film = obs["vision"]["cam_film"]
        views += (color(film, (size[1], size[0], 3)),)
        fields["film_size"] = list(size)
        fields["film"] = {
            key: np.asarray(film[key]).tolist()
            for key in ("intrinsic_matrix", "extrinsic_matrix")
        }
    return obs, fresh, fields, views


def _read_view(view):
    # Isaac Lab PhysX tensors give XYZ plus XYZW, in the one world frame.
    x, y, z, qx, qy, qz, qw = view.get_transforms()[0].tolist()
    return [x, y, z], [qw, qx, qy, qz]


def _rigid_views(env):
    """Bind post-reset read-only rigid body views, with a layout cross-check."""
    from isaacsim.core.simulation_manager import SimulationManager

    physics = SimulationManager.get_physics_sim_view()
    layout = env.scene_manager.layout_manager
    views = {}
    for record in layout.get_layout_records(0, "Rigid"):
        name = record["inst_name"]
        obj = layout.get_scene_object(0, name)
        view = physics.create_rigid_body_view(obj._prim_path)
        if view.count != 1:
            raise RuntimeError("Ambiguous PhysX rigid view")
        xyz, quat = _read_view(view)
        initial, orientation = layout.get_instance_pose(0, inst_name=name)
        if (
            math.dist(xyz, initial) > 5e-5
            or abs(sum(a * b for a, b in zip(quat, orientation, strict=True))) < 0.99999
        ):
            raise RuntimeError(f"Fabric pose differs from layout at reset for {name}")
        views[name] = view
    return views


def observe(env, step, size, *, render=True):
    from env.camera_manager.capture.render_sync import zero_delay_active

    if env.unstable_envs or env.take_action_cnt[0] != step or not zero_delay_active():
        raise RuntimeError("Unstable state, wrong action count or asynchronous camera")
    obs, fresh, fields, views = _sensors(env, size, render)
    layout = env.scene_manager.layout_manager
    samples = env.placement_monitor.samples if step else []
    if step and len(samples) != 10:
        raise RuntimeError("Expected ten contact samples per action")
    bodies = {}
    for record in layout.get_layout_records(0, "Rigid"):
        name, label = record["inst_name"], record["label"]
        xyz, quat = (
            _read_view(env._v04_views[name])
            if env.use_fabric
            else layout.get_instance_pose(0, inst_name=name)
        )
        fingers, support = (
            sum(1 << i for i, frame in enumerate(samples) if frame[label][channel])
            for channel in (0, 1)
        )
        bodies[name] = {
            "pose": native.pose([*xyz, *quat]),
            "bilateral": fingers,
            "supported": support,
        }
    if len(bodies) != 11:
        raise RuntimeError("Expected eleven rigid bodies")
    manager = env.robot_manager
    fingers = {
        robot.arm_name.split("_")[0]: list(
            map(float, manager.get_end_effector_real_val(robot, [0])[0])
        )
        for robot in manager.robot_list
        if robot.type == "target"
    }
    state = {
        "v": VERSION,
        "step": step,
        "sim_steps": int(env.sim.unwrapped.common_step_counter),
        "dispatcher_time": fresh,
        "arms": {
            side: native.pose(obs["state"][f"{side}_ee_pose"])
            for side in ("left", "right")
        },
        "joint_action": {
            key: list(map(float, value)) for key, value in obs["action"].items()
        },
        "fingers": fingers,
        "substep_joints": env.placement_monitor.joint_samples if step else [],
        "terminal": bool(env.end_flag[0]),
        "evidence": bodies,
        **fields,
    }
    return state, views


def _deliver(client, data, views):
    send(client, data)
    for view in views:
        client.sendall(view)


def _worker_settings():
    import carb
    from omni.physx.bindings import _physx

    settings = carb.settings.get_settings()
    return {
        "kit_threads": settings.get("/plugins/carb.tasking.plugin/threadCount"),
        "physics_threads": settings.get(_physx.SETTING_NUM_THREADS),
        "cpu_affinity_count": len(os.sched_getaffinity(0)),
    }


@contextmanager
def _physics_workers(count):
    import carb
    from omni.physx.bindings import _physx

    settings = carb.settings.get_settings()
    key = _physx.SETTING_NUM_THREADS
    previous = settings.get(key)
    try:
        settings.set(key, count)
        print("Worker settings", _worker_settings(), flush=True)
        yield
    finally:
        settings.set(key, previous)


def _stamp_substeps(data, monitor, begin, physics):
    """Keep wall timestamps outside deterministic positions and joint packets."""
    times = list(monitor.sampled_ns)
    if (
        len(times) != 10
        or not begin <= times[0] <= times[-1] <= physics
        or any(a >= b for a, b in itertools.pairwise(times))
    ):
        raise RuntimeError("Invalid native solver clock")
    data["profile_ns"].update(
        physics_begin=begin, physics_end=physics, encoder_samples=times
    )


def episode(client, app, root, rendering):
    size, fast_reads = rendering.size, rendering.fast_reads
    request = receive(client)
    if validate_request(request, 0) == "shutdown":
        send(client, {"v": VERSION, "step": 0})
        return True
    with closing(native.create_env(app, depth=True)) as env:
        if rendering.fabric:
            # CPU PhysX with Fabric transform synchronization. Same solver,
            # same timestep, native rigid assets and full contact stream.
            env.use_fabric = env.scene_manager.use_fabric = True
        config = reset(env, root, request["seed"], rendering)
        if fast_reads:
            _fast_readers(env.robot_manager)
        if env.use_fabric:
            env._v04_views = _rigid_views(env)
            if fast_reads:
                env.placement_monitor.views = env._v04_views
        capture = request.get("capture", "continuous")
        config["capture"] = capture
        config["worker"] = {
            **_worker_settings(),
            "film_view": rendering.view,
            "fabric": bool(env.use_fabric),
            "fast_reads": fast_reads,
            "direct_snapshots": bool(env.use_fabric and fast_reads),
        }
        if rendering.timed_substeps:
            config["worker"]["timed_substeps"] = True
        if rendering.physics_inference:
            config["worker"]["physics_inference"] = True
        print("Reset", config, flush=True)
        for step in range(MAX_STEPS + 1):
            if step:
                request = receive(client)
                if request.get("op") == "sample":
                    if capture != "on_request" or step == 1:
                        raise ValueError("Unexpected exposure request")
                    validate_request(request, step - 1)
                    begin = time.monotonic_ns()
                    data, views = observe(env, step - 1, size)
                    data["profile_ns"] = {
                        "physics": 0,
                        "observation": time.monotonic_ns() - begin,
                    }
                    _deliver(client, data, views)
                    request = receive(client)
                if validate_request(request, step) != "step":
                    raise ValueError("One control packet required")
            begin = time.monotonic_ns()
            if step:
                _advance(env, request["action"], inference=rendering.physics_inference)
            physics = time.monotonic_ns()
            data, views = observe(
                env, step, size, render=not step or capture == "continuous"
            )
            data["profile_ns"] = {
                "physics": physics - begin,
                "observation": time.monotonic_ns() - physics,
            }
            if step and rendering.timed_substeps:
                _stamp_substeps(data, env.placement_monitor, begin, physics)
            if step == 0:
                data.update(config)
            _deliver(client, data, views)
            if data["terminal"]:
                break
    return False


def serve(listener, app, root, seconds, rendering):
    listener.listen(1)
    listener.settimeout(seconds)
    print("READY RoboDojo v4", rendering, flush=True)
    while True:
        try:
            client, _ = listener.accept()
        except TimeoutError:
            print("Idle, closing worker", flush=True)
            return
        with client:
            client.settimeout(seconds)
            try:
                if episode(client, app, root, rendering):
                    return
            except (EOFError, ConnectionError):
                print("Client disconnected", flush=True)
            except Exception as exc:  # noqa: BLE001 - retain the trace and isolate failed clients
                traceback.print_exc()
                try:
                    send(client, {"error": str(exc)[:1024]})
                except OSError:
                    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", required=True, action="store_true")
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--experience", type=Path, required=True)
    parser.add_argument("--portable-root", type=Path, required=True)
    parser.add_argument("--material-cache", type=Path, required=True)
    parser.add_argument(
        "--height", type=int, choices=[h for _, h in FILM_SIZES], default=1080
    )
    parser.add_argument("--idle-seconds", type=int, default=600)
    parser.add_argument(
        "--kit-threads", type=int, choices=(8, 12, 16, 24, 32), default=8
    )
    parser.add_argument("--physics-threads", type=int, choices=range(2, 9), default=2)
    parser.add_argument(
        "--fabric",
        action="store_true",
        help="Use native Fabric for rigid transform updates",
    )
    parser.add_argument(
        "--fast-reads",
        action="store_true",
        help="Read identical CPU joint snapshots directly after a reset cross-check",
    )
    parser.add_argument(
        "--timed-substeps",
        action="store_true",
        help="Record host monotonic timestamps after each native 250 Hz encoder sample",
    )
    parser.add_argument(
        "--physics-inference",
        action="store_true",
        help="Use torch inference mode only inside each native take_action call",
    )
    parser.add_argument(
        "--film-view",
        choices=tuple(FILM_VIEWS),
        default="oblique",
        help="Choose the spectator tripod without changing head RGB-D",
    )
    args = parser.parse_args()
    if not 1 <= args.idle_seconds <= 3600:
        parser.error("Idle timeout must be 1 to 3600 seconds")
    os.umask(0o077)
    path = args.socket.absolute()
    directory = path.parent.stat()
    if directory.st_uid != os.getuid() or directory.st_mode & 0o077:
        parser.error("Use an existing private socket directory (0700)")
    root = args.repo_root.resolve(strict=True)
    experience = args.experience.resolve(strict=True)
    kit = args.portable_root.resolve(strict=True)
    cache = args.material_cache.resolve(strict=True)
    size = next(s for s in FILM_SIZES if s[1] == args.height)
    os.chdir(path.parent)
    native.check_checkout(root)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        try:
            native.require_idle_gpu()
            from isaacsim import SimulationApp

            # Kit 5.1 otherwise chooses up to 32 workers on a shared host.
            # The dedicated worker owns this launcher for the process lifetime.
            SimulationApp.DEFAULT_LAUNCHER_CONFIG["limit_cpu_threads"] = (
                args.kit_threads
            )
            launcher = native.launch(root, experience, kit)
            try:
                _layer = offline(root, cache)
                with _physics_workers(args.physics_threads):
                    serve(
                        listener,
                        launcher.app,
                        root,
                        args.idle_seconds,
                        Rendering(
                            size,
                            args.film_view,
                            args.fabric,
                            args.fast_reads,
                            args.timed_substeps,
                            args.physics_inference,
                        ),
                    )
            except BaseException:
                traceback.print_exc()
                raise
            finally:
                path.unlink(missing_ok=True)
                launcher.app.close()
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
