"""Replay semantic commands on a new instance, including every hold tick."""

from __future__ import annotations

import hashlib
import importlib
import math
from contextlib import closing
from pathlib import Path

from .audit import read, require, rows
from .recorder import new_dir, save


def compare(x, y, key="state", tol=1e-6):
    if type(x) is float or type(y) is float:
        require(
            isinstance(x, (float, int))
            and isinstance(y, (float, int))
            and math.isclose(x, y, rel_tol=tol, abs_tol=tol),
            f"{key} differs: {x} vs {y}",
        )
    elif isinstance(y, dict):
        require(isinstance(x, dict) and x.keys() == y.keys(), f"{key} keys")
        for k, val in y.items():
            compare(x[k], val, key + "." + k, tol)
    elif isinstance(y, (list, tuple)):
        require(isinstance(x, (list, tuple)) and len(x) == len(y), f"{key} shape")
        for i, (u, v) in enumerate(zip(x, y)):
            compare(u, v, f"{key}[{i}]", tol)
    else:
        require(x == y, f"{key} differs")


def replay(root: Path, scene: str):
    import json

    from PIL import Image

    cfg = read(root / "config.json")
    require(cfg["scene"] == scene, "Wrong environment")
    events = rows(root / "events.jsonl")
    steps = rows(root / "steps.jsonl")
    replay_root = new_dir(root.resolve().parent, "recheck-" + scene)
    print("Replay", replay_root, flush=True)
    module = importlib.import_module("." + scene, __package__)
    starts = {e["step"] + 1: e["line"] for e in events if e["kind"] == "start"}
    requests = {}
    for e in events:
        if e["kind"] == "dispatch":
            requests.setdefault(e["step"], []).append(e["seq"])
    checked = 0
    exact = 0
    native = scene == "robodojo" and cfg.get("backend") == "isaac"
    options = {"backend": "isaac"} if native else {}
    input_mae = []
    exact_states = 0
    last_dispatch = None
    with closing(
        module.create(
            cfg["seed"],
            replay_root,
            swap_labels=cfg.get("swap_labels", False),
            **options,
        )
    ) as env:
        require(
            env.info["task"] == read(root / "environment.json")["info"]["task"],
            "Different task",
        )
        for i, row in enumerate(steps):
            n = row["state"]["step"]
            if i:
                if n in starts:
                    env.start(starts[n])
                if row["line"] == "HOLD":
                    env.hold()
                else:
                    require(bool(env.tick()) == row["done"], f"Reached flag at {n}")
            state = json.loads(json.dumps(env.state(), allow_nan=False))
            expected = row["state"].copy()
            if native:
                # Dispatcher time is a process-wide render timestamp, not the PhysX clock.
                # Compare every physical state including the 10-substep control counter.
                stamp = state.pop("dispatcher_time")
                require(
                    math.isfinite(stamp) and stamp != last_dispatch,
                    f"Stale camera at {n}",
                )
                last_dispatch = stamp
                expected.pop("dispatcher_time")
                exact_states += int(state == expected)
            compare(state, expected, key=f"step {n}")
            if (
                hashlib.sha256(env.frame().convert("RGB").tobytes()).hexdigest()
                == row["rgb"]
            ):
                exact += 1
            for seq in requests.get(n, []):
                with Image.open(root / f"q{seq:02d}" / "input.png") as original:
                    rgb = env.image().convert("RGB")
                    require(rgb.size == original.size, "Camera size changed")
                    reference = original.convert("RGB")
                    if native:
                        # RTX sampling varies slightly even with identical scene poses.
                        from PIL import ImageChops, ImageStat

                        diff = ImageChops.difference(rgb, reference)
                        mean_error = sum(ImageStat.Stat(diff).mean) / 3
                        input_mae.append(mean_error)
                        require(
                            mean_error <= 4, f"Model image MAE {mean_error} at step {n}"
                        )
                        rgb.save(replay_root / f"q{seq:02d}.png")
                    else:
                        require(
                            rgb.tobytes() == reference.tobytes(),
                            f"Different model image at {n}",
                        )
                    checked += 1
        score = env.score(events[-1]["expected"])
        compare(score, events[-1]["score"], "score")
    if not native:
        require(exact == len(steps), "Not all camera frames matched")
    result = {
        "scene": scene,
        "model_rerun": False,
        "steps": len(steps) - 1,
        "states": len(steps),
        "exact_rgb": exact,
        "inputs": checked,
        "score": score,
        "recording": root.name,
    }
    if native:
        result.update(
            backend="isaac",
            exact_physical_states=exact_states,
            state_tolerance=1e-6,
            camera_policy="RTX hashes reported, model RGB mean absolute error <= 4 on [0,255]",
            input_mean_absolute_error=input_mae,
            exact_model_inputs=sum(x == 0 for x in input_mae),
        )
    save(replay_root / "report.json", result)
    return result
