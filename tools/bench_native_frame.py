"""One native RoboDojo reset and one joint hold. Requires a prepared, isolated host."""

import argparse
import json
import math
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

TASK = "general_pickup"
LAYOUT = Path("Assets/Eval_Layout/RoboDojo/arx_x5/0/general_pickup_3.json")
LAYOUT_SHA256 = "3df058fc65b8c241a5310d8b5f9bf1b402cd9ff8447a47dafb7367dd19a00072"


def check_gpu(xml, visible):
    # CUDA_VISIBLE_DEVICES alone does not isolate Kit's Vulkan renderer.
    gpus = ElementTree.fromstring(xml).findall("gpu")
    if len(gpus) != 1:
        raise RuntimeError("Expose exactly one GPU to nvidia-smi and Vulkan")
    gpu = gpus[0]
    uuid = gpu.findtext("uuid")
    if not uuid or not uuid.startswith("GPU-") or visible not in (None, "0", uuid):
        raise RuntimeError("CUDA visibility disagrees with the isolated GPU")
    if gpu.findtext("mig_mode/current_mig") == "Enabled" or gpu.findtext("display_active") == "Enabled":
        raise RuntimeError("Expected a dedicated headless GPU without MIG")
    processes = gpu.find("processes")
    if processes is None or len(processes) or (processes.text or "").strip():
        raise RuntimeError("GPU processes present or process list unavailable")
    used = gpu.findtext("fb_memory_usage/used", "").split()
    if (
        gpu.findtext("utilization/gpu_util", "").replace(" ", "") != "0%"
        or used[1:] != ["MiB"]
        or not used[0].isdigit()
        or int(used[0]) > 256
    ):
        raise RuntimeError("GPU idle check failed or metrics unavailable")
    return uuid


def require_idle_gpu():
    previous = None
    for sample in range(2):
        if sample:
            time.sleep(1)
        xml = subprocess.check_output(["nvidia-smi", "-q", "-x"], timeout=10)
        current = check_gpu(xml, os.environ.get("CUDA_VISIBLE_DEVICES"))
        if previous and current != previous:
            raise RuntimeError("Visible GPU changed during preflight")
        previous = current


def create_env(app, *, depth=False):
    # Follow RoboDojo's eval_client/main.py and Fast-RUA's single-episode setup.
    from env.global_configs import ENV_CONFIG_PATH, ROOT_DIR
    from omegaconf import OmegaConf
    from src.eval_client import eval_env
    from task.RoboDojo.task_registry import task_config_path
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    base = Path(ENV_CONFIG_PATH)
    cfg = load_yaml(base / "arx_x5.yml")
    cfg.update(
        task_name=TASK,
        num_envs=1,
        device_id=0,
        eval_batch=False,
        seed=0,
        policy_name="external",
        eval_num=1,
        physx_monitor_enabled=False,
    )
    parts = {key: load_yaml(base / key / f"{name}.yml") for key, name in cfg["config"].items()}
    parts["task_env"] = load_yaml(task_config_path(Path(ROOT_DIR) / "task/RoboDojo/config", TASK))
    config = OmegaConf.create(dict(parts, eval_cfg=cfg, deploy_cfg={"policy_name": "external", "port": 0}))
    config.sim.scene.num_envs = 1
    config, _ = process_config(process_randomization(config), task_name=TASK)
    config.sim.seed = [0]
    OmegaConf.update(config, "camera.default_frequency", cfg["observation"]["collect_freq"], force_add=True)
    if depth:
        # RoboDojo ObsManager reads the optical-axis annotator from the same
        # tiled render product as RGB. Leave wrist annotators untouched.
        OmegaConf.update(
            config,
            "camera.annotator.cam_head.distance_to_image_plane_capture",
            {"type": "distance_to_image_plane", "device": "cpu"},
            force_add=True,
        )
        config.eval_cfg.observation.vision.update(
            depth=True, intrinsic_matrix=True, extrinsic_matrix=True
        )

    # Fast-RUA also disables the policy socket and evaluator video sink in its App.
    eval_env.WsModelClient = lambda **kw: SimpleNamespace(call=lambda **kw: None)
    env = eval_env.create_eval_env(config, app)
    env._stream_vision = lambda env_idx, frame: None
    return env


def head_depth(head):
    """Return the pinhole intrinsics, USD camera-to-world pose and axial depth."""
    import numpy as np

    depth = np.asarray(head["depth"])
    k = np.asarray(head["intrinsic_matrix"], dtype=float)
    transform = np.asarray(head["extrinsic_matrix"], dtype=float)
    if (
        depth.shape != (480, 640)
        or depth.dtype != np.float32
        or not np.any(np.isfinite(depth) & (depth > 0))
        or k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 1
        or transform.shape != (4, 4)
        or not np.isfinite(transform).all()
    ):
        raise ValueError("Missing or invalid calibrated cam_head depth")
    calibration = {"intrinsic_matrix": k.tolist(), "extrinsic_matrix": transform.tolist()}
    return calibration, np.ascontiguousarray(depth, dtype="<f4")


def pose(values):
    values = list(map(float, values))
    if len(values) != 7 or not all(map(math.isfinite, values)) or abs(math.hypot(*values[3:]) - 1) > 0.01:
        raise ValueError("Invalid XYZ / WXYZ pose")
    return values


def capture(env, dispatcher_time, out, step, *, depth=False):
    import numpy as np
    from PIL import Image

    if env.take_action_cnt[0] != step or env.end_flag[0] or env.unstable_envs:
        raise RuntimeError(f"Expected an active, stable episode at control step {step}")
    previous = dispatcher_time()
    obs = env.get_obs()
    stamp = dispatcher_time()
    if stamp is None or not math.isfinite(stamp) or stamp == previous:
        raise RuntimeError("No new camera dispatcher frame")
    rgb = np.asarray(obs["vision"]["cam_head"]["color"])
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or rgb.std(axis=(0, 1)).max() < 1:
        raise ValueError("Expected nonblank 640x480 uint8 RGB from cam_head")
    path = out / f"cam_head-{step}.png"
    Image.fromarray(rgb).save(path)
    camera = {}
    if depth:
        calibration, metres = head_depth(obs["vision"]["cam_head"])
        filename = f"cam_head-depth-m-{step}.npy"
        np.save(out / filename, metres, allow_pickle=False)
        camera["cam_head"] = dict(calibration, depth_m=filename)

    layout = env.scene_manager.layout_manager
    target = layout.get_instance_name(0, "target")
    objects = {}
    for item in layout.get_layout_records(0, "Rigid"):
        name = item["inst_name"]
        xyz, quat = layout.get_instance_pose(0, inst_name=name)
        objects[name] = pose([*xyz, *quat])
    if (
        len(objects) != 11
        or target not in objects
        or layout.get_instance_metadata(0, inst_name=target)["model_name"] != "car"
    ):
        raise ValueError("Expected all 11 rigid bodies and the native car target")
    return {
        **camera,
        "step": int(env.take_action_cnt[0]),
        "sim_steps": int(env.sim.unwrapped.common_step_counter),
        "dispatcher_time": stamp,
        "image": path.name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "target": target,
        "objects": objects,
        "arms": {side: pose(obs["state"][f"{side}_ee_pose"]) for side in ("left", "right")},
        "joint_action": {key: list(map(float, value)) for key, value in obs["action"].items()},
    }


def smoke(env, dispatcher_time, out, layout_path, *, depth=False):
    # SeedManager numbers the sorted files, so a sparse checkout can silently shift IDs.
    stage(out, "reset")
    actual = Path(env.seed_manager.seed_info[3]["scene_layout"])
    if env.num_envs != 1 or not actual.samefile(layout_path):
        raise ValueError("Expected one environment and layout index 3 mapped to general_pickup_3.json")
    env.reset(seed=[3])
    env.run_reward()
    if env.is_episode_end() or env.current_env_seed_map != {0: 3}:
        raise RuntimeError("Unexpected episode after reset")

    stage(out, "capture_reset")
    before = capture(env, dispatcher_time, out, 0, depth=depth)
    write_json(out / "reset.json", before)
    stage(out, "take_action")
    env.take_action(before["joint_action"])
    stage(out, "capture_step")
    after = capture(env, dispatcher_time, out, 1, depth=depth)
    write_json(out / "step.json", after)
    if after["sim_steps"] - before["sim_steps"] != 10 or not math.isclose(env.dt, 0.004):
        raise RuntimeError("Expected ten 4 ms simulation steps in one native action")
    if (
        after["dispatcher_time"] == before["dispatcher_time"]
        or after["target"] != before["target"]
        or after["objects"].keys() != before["objects"].keys()
    ):
        raise RuntimeError("Stale frame or changed scene across the hold")


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def stage(out, name):
    # Preserve the last stage even if Kit exits without running Python finalizers.
    with (out / "stages.log").open("a", encoding="utf-8") as log:
        print(name, file=log)


def launch(root, experience=None, portable_root=None):
    sys.path[:0] = [str(root), str(root / "XPolicyLab")]
    sys.argv[1:] = ["--headless", "--enable_cameras", "--device", "cpu"]
    import utils.load_file
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    from env.global_configs import ROOT_DIR

    if not Path(ROOT_DIR).samefile(root) or not Path(utils.load_file.__file__).samefile(
        root / "utils/load_file.py"
    ):
        raise RuntimeError("Another package shadows the specified RoboDojo checkout")
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    add_zero_delay_kit_args(args)
    if experience is not None:
        args.experience = str(experience)
        # An external experience moves Kit's ${app}/../source away from Isaac Lab.
        args.kit_args += f" --ext-folder {root / 'third_party/IsaacLab/source'}"
    if portable_root is not None:
        args.kit_args += f" --portable-root {portable_root}"
    args.kit_args += (
        " --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0 --/physics/cudaDevice=0"
        " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
        " --/app/extensions/registryEnabled=false --/crashreporter/url= --/structuredLog/enable=false"
    )
    return AppLauncher(args)


def check_checkout(root):
    if sha256((root / LAYOUT).read_bytes()).hexdigest() != LAYOUT_SHA256:
        raise ValueError("Unexpected layout checksum")
    for index in range(3):
        if not (root / LAYOUT.parent / f"{TASK}_{index}.json").is_file():
            raise FileNotFoundError("Need layouts 0 through 3 for native seed indexing")
    for name in ("src/eval_client/eval_env.py", "Assets/Robots/x5/ARX.usd", "Assets/Robots/x5/curobo.yml"):
        if not (root / name).is_file():
            raise FileNotFoundError(name)


def worker(root, out, experience=None, portable_root=None, *, depth=False):
    os.chdir(out)
    with (out / "console.log").open("x") as log:
        for fd in (1, 2):
            os.dup2(log.fileno(), fd)
    stage(out, "assets")
    check_checkout(root)
    stage(out, "gpu_check")
    require_idle_gpu()
    stage(out, "kit_launch")
    launcher = launch(root, experience, portable_root)
    try:
        from env.camera_manager.capture.render_sync import dispatcher_time

        stage(out, "create_env")
        with closing(create_env(launcher.app, depth=depth)) as env:
            smoke(env, dispatcher_time, out, root / LAYOUT, depth=depth)
            stage(out, "close_env")
        # Kit can exit the process with status zero inside app.close().
        stage(out, "env_closed")
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--run", required=True, action="store_true", help="explicitly launch native Isaac Sim"
    )
    parser.add_argument("--repo-root", type=Path, required=True, help="prepared RoboDojo checkout")
    parser.add_argument("--depth", action="store_true", help="save calibrated cam_head depth in metres")
    parser.add_argument("--output-root", type=Path, default=Path("runs/v02/robodojo"))
    parser.add_argument("--experience", type=Path, metavar="PATH", help="optional Isaac Lab .kit experience")
    parser.add_argument("--portable-root", type=Path, metavar="PATH", help="optional Kit portable root")
    args = parser.parse_args(argv)
    experience = args.experience.expanduser().resolve() if args.experience else None
    portable_root = args.portable_root.expanduser().resolve() if args.portable_root else None
    # Isaac Lab splits kit_args on whitespace without shell quoting.
    if portable_root and any(c.isspace() for c in str(portable_root)):
        parser.error("--portable-root must resolve to a path without whitespace")
    if experience and any(c.isspace() for c in str(args.repo_root.resolve())):
        parser.error("--experience needs a RoboDojo checkout path without whitespace for --ext-folder")
    args.output_root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="native-frame-", dir=args.output_root)).resolve()
    print(out, flush=True)
    stage(out, "spawn")
    process = multiprocessing.get_context("spawn").Process(
        target=worker, args=(args.repo_root.resolve(), out, experience, portable_root),
        kwargs={"depth": args.depth},
    )
    interrupted = False
    started = time.monotonic()
    process.start()
    try:
        process.join(900)
    except KeyboardInterrupt:
        interrupted = True
    alive = process.is_alive()
    timed_out = alive and not interrupted
    if alive:
        process.kill()
        process.join()
    last = (out / "stages.log").read_text().splitlines()[-1]
    passed = process.exitcode == 0 and not (interrupted or timed_out) and last == "env_closed"
    write_json(
        out / "summary.json",
        {
            "passed": passed,
            "benchmark_score": False,
            "task": TASK,
            "config": "arx_x5",
            "layout_set": 0,
            "layout_id": 3,
            "expected_layout_sha256": LAYOUT_SHA256,
            "backend": "RoboDojo / Isaac Sim",
            "camera": "cam_head",
            "num_envs": 1,
            "stage": last,
            "exitcode": process.exitcode,
            "timed_out": timed_out,
            "interrupted": interrupted,
            "elapsed_s": time.monotonic() - started,
        },
    )
    print("PASS" if passed else f"FAILED at {last} — inspect console.log", flush=True)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
