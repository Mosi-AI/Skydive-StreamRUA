"""Private RoboDojo worker. No listener, model, reward loop or action policy.

The parent passes a single inherited socket. A capture can only advance by
one native actuator packet per request. Replay has a disjoint read-only
protocol: the caller supplies previously recorded joint and rigid poses.
"""

from __future__ import annotations

import hashlib
import math
import socket
import sys
import traceback
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from streamrua.bench.robodojo.isaac_protocol import check_action, receive, send
from streamrua.v05.dojo.native_session import SIZE, encode
from tools.v05.dojo import server


def _create(app, scene, gpu):
    """Use the upstream evaluation environment with no policy socket."""
    from env.global_configs import ENV_CONFIG_PATH, ROOT_DIR
    from omegaconf import OmegaConf
    from src.eval_client import eval_env
    from task.RoboDojo.task_registry import task_config_path
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    base = Path(ENV_CONFIG_PATH)
    cfg = load_yaml(base / "arx_x5.yml")
    task, seed = scene["task"], scene["seed"]
    cfg.update(
        task_name=task,
        seed=seed,
        device_id=gpu,
        num_envs=1,
        eval_batch=False,
        eval_num=1,
        policy_name="external",
        physx_monitor_enabled=False,
    )
    parts = {key: load_yaml(base / key / f"{name}.yml") for key, name in cfg["config"].items()}
    parts["task_env"] = load_yaml(task_config_path(Path(ROOT_DIR) / "task/RoboDojo/config", task))
    config = OmegaConf.create(
        dict(parts, eval_cfg=cfg, deploy_cfg={"policy_name": "external", "port": 0})
    )
    config.sim.scene.num_envs = 1
    config, _ = process_config(process_randomization(config), task_name=task)
    config.sim.seed = [seed]
    OmegaConf.update(
        config, "camera.default_frequency", cfg["observation"]["collect_freq"], force_add=True
    )
    OmegaConf.update(
        config,
        "camera.annotator.cam_head.distance_to_image_plane_capture",
        {"type": "distance_to_image_plane", "device": "cpu"},
        force_add=True,
    )
    config.eval_cfg.observation.vision.update(
        depth=True, intrinsic_matrix=True, extrinsic_matrix=True
    )
    eval_env.WsModelClient = lambda **kw: SimpleNamespace(call=lambda **kw: None)
    env = eval_env.create_eval_env(config, app)
    env._stream_vision = lambda env_idx, frame: None
    env.use_fabric = env.scene_manager.use_fabric = True
    return env


def _reset(env, root, scene, view):
    from tools.v05.dojo.solver import Solver

    key = scene["task"] + "_" + str(scene["layout"]) + ".json"
    path = root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(scene["seed"]) / key
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if scene.get("sha256") and digest != scene["sha256"]:
        raise ValueError("Layout digest mismatch")
    manager = env.seed_manager
    matches = [
        i for i, entry in manager.seed_info.items() if Path(entry["scene_layout"]).samefile(path)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected a unique upstream layout {key}")
    index = matches[0]
    layout = manager.get_seed_scene_info(index)
    labels = []
    for group in layout["Rigid"].values():
        for obj in group:
            if not obj.get("label"):
                obj["label"] = f"trace_{len(labels)}"
            labels.append(obj["label"])
            obj["physics"]["contact_report"] = True
    if len(labels) != len(set(labels)):
        raise ValueError("Contact reporting needs unique body labels")
    if view is None:
        server._cameras(env)
    else:
        server.FILM_VIEWS["observer"] = view
        server._cameras(env, server.Rendering(SIZE, "observer", True, True))
    env.enable_placement_monitor({label: "table" for label in labels})
    # Retain the original budget for independent comparison. Interactive
    # dialogue is terminated by the runtime, never by the native task reward.
    limit = int(env.step_lim)
    env.step_lim = sys.maxsize
    env.is_episode_end = lambda: bool(env.unstable_envs or env.end_flag[0])
    upstream = manager.get_seed_scene_info

    def get_layout(i):
        if i != index:
            raise ValueError("Unexpected scene request")
        return layout

    try:
        manager.get_seed_scene_info = get_layout
        env.reset(seed=[index])
    finally:
        manager.get_seed_scene_info = upstream
    if view is None and list(env.camera_manager.camera_names[0]) != ["cam_head"]:
        raise RuntimeError("Live capture requires exactly one native head camera")
    if (
        env.current_env_seed_map != {0: index}
        or env.is_episode_end()
        or not env.placement_monitor._bound
        or not math.isclose(env.dt, 0.004)
    ):
        raise RuntimeError("Invalid reset, contact monitor or clock")
    server._fast_readers(env.robot_manager)
    solver = Solver(env)
    sources = (
        f"task/RoboDojo/tasks/{scene['task']}.py",
        "env/scene_manager/contact_monitor.py",
        "env/reward_manager/func_parser.py",
        "src/eval_client/eval_env.py",
        "env/robot_manager/control_manager.py",
    )
    return solver, {
        "scene": {**scene, "sha256": digest},
        "native_limit": limit,
        "links": solver.links,
        "layout": solver.layout,
        "clock_origin": solver.offset,
        "physics_hz": 250,
        "hz": 25,
        "worker": server._worker_settings(),
        "source_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources
        },
        "coordinates": "World XYZ metres followed by WXYZ orientation, COM velocity, angular rad/s, contact impulses N s",
    }


def _deliver(conn, op, solver, step, *, samples=None, mode="", audit=None):
    from env.camera_manager.capture.render_sync import zero_delay_active

    if not zero_delay_active():
        raise RuntimeError("Asynchronous RTX frames cannot be used for synchronized capture")
    fields = {"op": op, "step": step, "terminal": solver.env.is_episode_end()}
    buffers = []
    if samples:
        trace = encode(samples)
        buffers.append(trace)
        fields.update(trace_bytes=len(trace))
    if audit is not None:
        fields["audit"] = audit
    if mode:
        film = mode == "film"
        _, stamp, cameras, images = server._sensors(solver.env, SIZE if film else None, True)
        fields.update(cameras, dispatcher_time=stamp, has_image=not film, has_film=film)
        buffers.extend(images[2:] if film else images)
    send(conn, fields)
    for block in buffers:
        conn.sendall(block)


def _tripod(env, view):
    """Move only the dedicated replay camera, preserving the policy camera."""
    import omni.usd
    from pxr import UsdGeom

    manager = env.camera_manager
    film = manager.camera_names[0].index("cam_film")
    root = manager.cameras_xform_path[0][film]
    prim = omni.usd.get_context().get_stage().GetPrimAtPath(root)
    params = server.spectator(*view)
    values = {"xformOp:translate": params["pos"], "xformOp:orient": params["ori"]}
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        if op.GetOpName() in values:
            op.Set(type(op.Get())(*values.pop(op.GetOpName())))
    if values:
        raise RuntimeError("Unsupported spectator transform")


def _session(conn, app, root, gpu):
    start = receive(conn)
    if start.get("op") != "open":
        raise ValueError("Expected one initial configuration")
    scene, view, replay = start["scene"], start.get("view"), start["replay"]
    if type(replay) is not bool or replay != (view is not None):
        raise ValueError("Only a replay session takes a spectator view")
    pulse = scene.get("pulse")
    with closing(_create(app, scene, gpu)) as env:
        solver, audit = _reset(env, root, scene, view)
        step = 0
        previous = None
        _deliver(
            conn,
            "open",
            solver,
            step,
            audit=audit,
            samples=None if replay else [solver.snapshot()],
            mode="" if replay else "head",
        )
        while True:
            try:
                request = receive(conn)
            except EOFError:
                return
            op = request["op"]
            if replay:
                if op != "render":
                    raise ValueError("Only recorded snapshots may be rendered")
                solver.restore(request["sample"])
                new_view = request["view"]
                jump = max(math.dist(a, b) for a, b in zip(new_view, view, strict=True))
                if new_view != view:
                    _tripod(env, new_view)
                    view = new_view
                if previous is None or request["index"] - previous > 100 or jump > 0.04:
                    # Settle RTX temporal history on a camera cut. Never step physics.
                    for _ in range(4):
                        server._sensors(env, SIZE, True)
                previous = request["index"]
                _deliver(conn, op, solver, request["index"], mode="film")
            elif op == "advance" and request["step"] == step + 1:
                if request["capture"] not in ("", "head"):
                    raise ValueError("Live capture supports only head RGB-D")
                check_action(request["action"])
                if request.get("pulse") is not None:
                    if request["pulse"] != pulse:
                        raise ValueError("Unregistered or repeated external force")
                    pulse = None
                step += 1
                samples = solver.advance(request["action"], step, request.get("pulse"))
                _deliver(conn, op, solver, step, samples=samples, mode=request["capture"])
            elif op == "capture" and request["step"] == step:
                _deliver(conn, op, solver, step, mode="head")
            else:
                raise ValueError("Unexpected command or discontinuous action id")


def main():
    root, cache, materials, device, descriptor = sys.argv[1:]
    gpu = int(device)
    sys.argv = sys.argv[:1]
    with socket.socket(fileno=int(descriptor)) as conn:
        import torch
        from env.camera_manager.capture.render_sync import zero_delay_kit_args
        from isaaclab.app import AppLauncher

        torch.cuda.set_device(gpu)
        args = (
            f"{zero_delay_kit_args()} --/renderer/multiGpu/enabled=false"
            f" --/renderer/activeGpu={gpu} --/physics/cudaDevice={gpu}"
            " --/app/extensions/registryEnabled=false --/crashreporter/url="
            " --/structuredLog/enable=false --/plugins/carb.tasking.plugin/threadCount=8"
            f" --/log/file={Path.cwd()}/kit.log --portable-root {cache}"
        )
        app = AppLauncher(
            headless=True, enable_cameras=True, device=f"cuda:{gpu}", kit_args=args
        ).app
        try:
            with server._physics_workers(2):
                layer = server.offline(Path(root), Path(materials))
                _session(conn, app, Path(root), gpu)
                del layer
        except Exception as exc:  # noqa: BLE001 - propagate any native exception to the isolated caller
            traceback.print_exc()
            try:
                send(conn, {"error": str(exc)[:3000]})
            except OSError:
                pass
        finally:
            app.close()


if __name__ == "__main__":
    main()
