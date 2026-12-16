"""Serve one isolated RoboDojo environment over a private local Unix socket."""

from __future__ import annotations

import argparse
import math
import os
import socket
import sys
import traceback
from contextlib import ExitStack, closing
from pathlib import Path

if __package__:
    from . import bench_native_frame as native
else:
    import bench_native_frame as native

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamrua.bench.robodojo.isaac_protocol import (
    DEPTH_FORMAT,
    RGBD_VERSION,
    VERSION,
    check_action,
    receive,
    send,
)

HOST = "omniverse-content-production.s3.us-west-2.amazonaws.com"


def offline(root, cache):
    """Resolve camera-stand materials without modifying the source USD or enabling network."""
    import omni.client
    from pxr import Sdf, UsdUtils

    key = f"https://{HOST}/"
    directory = (cache / HOST).resolve(strict=True)
    omni.client.set_alias(key, str(directory) + "/")
    stand = (
        root / "Assets/Object/RoboDojo/Geometry/camera_stand/00000/object.usd"
    ).resolve()
    layer = Sdf.Layer.FindOrOpen(str(stand))
    if not layer:
        raise FileNotFoundError(stand)
    changed = []

    def cached(url):
        if url.startswith(key):
            local = (directory / url[len(key) :]).resolve()
            if not local.is_relative_to(directory) or not local.is_file():
                raise FileNotFoundError(local)
            changed.append(local.name)
            return str(local)
        return url

    UsdUtils.ModifyAssetPaths(layer, cached)
    print("In-memory material redirects", changed, flush=True)
    return layer


def reset(env, root, *, depth=False):
    actual = Path(env.seed_manager.seed_info[3]["scene_layout"])
    if env.num_envs != 1 or not actual.samefile(root / native.LAYOUT):
        raise RuntimeError("Seed indexing does not match RoboDojo layout 0/3")
    env.reset(seed=[3])
    env.run_reward()
    if (
        env.is_episode_end()
        or env.current_env_seed_map != {0: 3}
        or env.step_lim != 200
    ):
        raise RuntimeError("Unexpected native episode state")
    state, rgb, plane = observe(env, 0, depth=depth)
    if not state["target"].startswith("car_"):
        raise RuntimeError("Expected the original car goal at reset")
    return state, rgb, plane


def bind_grasp(layout, name):
    """Change only the in-memory reward label, never the USD, the seed or a physical pose."""
    if name not in ("car", "shampoo"):
        raise ValueError("Unexpected grasp target")
    records = layout.get_layout_records(0, "Rigid")
    (car,) = [r for r in records if r["inst_name"].startswith("car_")]
    (shampoo,) = [r for r in records if r["inst_name"].startswith("shampoo_")]
    if car.get("label") != "target" or shampoo.get("label") is not None:
        raise RuntimeError("Unexpected initial target binding")
    had_label = "label" in shampoo
    try:
        if name == "shampoo":
            car["label"] = None
            shampoo["label"] = "target"
        if (
            layout.get_instance_name(0, "target")
            != (shampoo if name == "shampoo" else car)["inst_name"]
        ):
            raise RuntimeError("Reward label binding failed")
    except Exception:
        if name == "shampoo":
            car["label"] = "target"
            if had_label:
                shampoo["label"] = None
            else:
                del shampoo["label"]
        raise
    print("Committed grasp target", name, flush=True)


def observe(env, step, *, depth=False):
    import numpy as np
    from env.camera_manager.capture.render_sync import dispatcher_time

    if (
        env.unstable_envs
        or env.take_action_cnt[0] != step
        or not math.isclose(env.dt, 0.004)
    ):
        raise RuntimeError("Unstable state or incorrect action counter")
    previous = dispatcher_time()
    obs = env.get_obs()
    stamp = dispatcher_time()
    if stamp is None or not math.isfinite(stamp) or stamp == previous:
        raise RuntimeError("Missing camera dispatcher update")
    head = obs["vision"]["cam_head"]
    rgb = np.asarray(head["color"])
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or rgb.max() <= rgb.min():
        raise ValueError("Expected live 640x480 RGB")
    layout = env.scene_manager.layout_manager
    objects = {}
    for item in layout.get_layout_records(0, "Rigid"):
        name = item["inst_name"]
        xyz, quat = layout.get_instance_pose(0, inst_name=name)
        objects[name] = native.pose([*xyz, *quat])
    target = layout.get_instance_name(0, "target")
    if (
        len(objects) != 11
        or target not in objects
        or not target.startswith(("car_", "shampoo_"))
    ):
        raise RuntimeError("Missing native goal or unexpected object count")
    manager = env.robot_manager
    fingers = {
        robot.arm_name.split("_")[0]: list(
            map(float, manager.get_end_effector_real_val(robot, [0])[0])
        )
        for robot in manager.robot_list
        if robot.type == "target"
    }
    state = {
        "fingers": fingers,
        "v": VERSION,
        "step": step,
        "sim_steps": int(env.sim.unwrapped.common_step_counter),
        "dispatcher_time": stamp,
        "target": target,
        "objects": objects,
        "arms": {
            side: native.pose(obs["state"][f"{side}_ee_pose"])
            for side in ("left", "right")
        },
        "joint_action": {
            key: list(map(float, value)) for key, value in obs["action"].items()
        },
        "terminal": bool(env.end_flag[0]),
        "success": bool(env.success[0]) if env.end_flag[0] else None,
        "layout_sha256": native.LAYOUT_SHA256,
    }
    plane = None
    if depth:
        calibration, metres = native.head_depth(head)
        state["cam_head"] = dict(calibration, depth=DEPTH_FORMAT)
        plane = metres.tobytes()
    return state, rgb.tobytes(), plane


def serve(listener, app, root, timeout, stack, *, depth=False):
    # Rebuild the scene between clients. A soft CPU reset can retain contacts
    # from the preceding grasp. Each episode must pass the full stability test.
    env = stack.enter_context(closing(native.create_env(app, depth=depth)))
    warm = reset(env, root, depth=depth)
    listener.listen(1)
    listener.settimeout(timeout)
    print("READY native RoboDojo" + (" RGB-D" if depth else ""), flush=True)
    while True:
        try:
            client, _ = listener.accept()
        except TimeoutError:
            print("Idle timeout", flush=True)
            return
        with client:
            client.settimeout(timeout)
            step = 0
            grasp = None
            version = None
            try:
                while True:
                    req = receive(client)
                    op = req.get("op")
                    if version is None:
                        version = req.get("v")
                        if version == RGBD_VERSION and not depth:
                            raise ValueError("RGB-D requires a server started with --depth")
                    if (version not in (VERSION, RGBD_VERSION) or req.get("v") != version
                            or req.get("step") != step):
                        raise ValueError("Unexpected request sequence")
                    rgbd = version == RGBD_VERSION
                    if rgbd and req.get("grasp") is not None:
                        raise ValueError("RGB-D accepts numeric joint actions only")
                    if "score_target" in req and not (rgbd and step == 0 and op == "reset"):
                        raise ValueError("Score target is fixed at RGB-D reset")
                    if step == 0 and op == "shutdown":
                        send(client, {"v": version, "step": 0})
                        return
                    if step == 0 and op == "reset":
                        if warm is not None:
                            state, rgb, plane = warm
                            warm = None
                        else:
                            stack.close()
                            env = stack.enter_context(closing(native.create_env(app, depth=depth)))
                            state, rgb, plane = reset(env, root, depth=depth)
                        if rgbd and req.get("score_target", "car") != "car":
                            layout = env.scene_manager.layout_manager
                            bind_grasp(layout, req["score_target"])
                            state["target"] = layout.get_instance_name(0, "target")
                        print("Episode reset", state["sim_steps"], flush=True)
                    elif step > 0 and op == "step" and not env.end_flag[0]:
                        check_action(req["action"])
                        if req.get("grasp") is not None:
                            if grasp is not None:
                                raise ValueError(
                                    "Cannot change the target after contact commitment"
                                )
                            grasp = req["grasp"]
                            bind_grasp(env.scene_manager.layout_manager, grasp)
                        env.take_action(req["action"])
                        state, rgb, plane = observe(env, step, depth=rgbd)
                    else:
                        raise ValueError(
                            "Expected one reset and a sequence of joint actions"
                        )
                    if not rgbd:
                        state.pop("cam_head", None)
                    state["v"] = version
                    send(client, state)
                    client.sendall(rgb)
                    if rgbd:
                        client.sendall(plane)
                    step += 1
            except (TimeoutError, EOFError, ConnectionError):
                print("Disconnected after", step - 1, "actions", flush=True)
            except Exception as error:  # noqa: BLE001 - isolate a failed episode from subsequent clients
                traceback.print_exc()
                try:
                    send(client, {"error": str(error)[:1024]})
                except OSError:
                    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", required=True, action="store_true")
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--experience", type=Path)
    parser.add_argument("--portable-root", type=Path)
    parser.add_argument("--material-cache", type=Path)
    parser.add_argument("--depth", action="store_true", help="enable calibrated head RGB-D for v3 clients")
    parser.add_argument("--idle-seconds", type=int, default=600)
    args = parser.parse_args()
    if not 1 <= args.idle_seconds <= 3600:
        parser.error("Idle timeout must be between 1 and 3600 seconds")
    os.umask(0o077)
    path = args.socket.absolute()
    path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    info = path.parent.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        parser.error("Use a private socket directory (mode 0700)")
    root = args.repo_root.resolve()
    for key in ("experience", "portable_root", "material_cache"):
        if value := getattr(args, key):
            setattr(args, key, value.resolve(strict=True))
    if any(c.isspace() for c in str(root) + str(args.portable_root)):
        parser.error("Kit paths cannot contain spaces")
    os.chdir(path.parent)
    native.check_checkout(root)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        try:
            native.require_idle_gpu()
            launcher = native.launch(root, args.experience, args.portable_root)
            try:
                if args.material_cache:
                    _material_layer = offline(root, args.material_cache)
                with ExitStack() as stack:
                    serve(listener, launcher.app, root, args.idle_seconds, stack, depth=args.depth)
                print("Closed native environment", flush=True)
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
