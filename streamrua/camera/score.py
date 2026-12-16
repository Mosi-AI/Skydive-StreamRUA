"""Independent post-run replay. The actor never imports this scoring module."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from PIL import Image

from ..evidence import save, pixels_sha
from ..physics import BASKET, CARTONS, SETTLE, World
from ..motion import kinematics
from .control import Drive, Refused
from .sensors import Exposure, catalog, regions, observation
from .audit import require, streams, load_public


def read(folder):
    a = json.loads((folder / "config.json").read_text())
    b = json.loads((folder / "regions.json").read_text())
    c = json.loads((folder / "outcome.json").read_text())
    ev, steps = (
        [json.loads(t) for t in (folder / f"{kind}.jsonl").read_text().splitlines()]
        for kind in ("events", "steps")
    )
    return dict(config=a, regions=b, outcome=c, events=ev, steps=steps)


def replay(d, expected=None, verify_camera=True, folder=None):
    """Score after execution. Replay all effects before making any judgement."""
    jobs, commits = streams(d)
    by_step = defaultdict(list)
    reached_rows = {e["step"]: e for e in d["events"] if e["event"] == "reached"}
    for j in jobs.values():
        by_step[j["step"]].append(j)
    cfg = d["config"]
    book = d["regions"]["book"]
    seen = {k: [] for k in CARTONS}
    before = None
    details = None
    checks = 0
    controls = Drive(book)
    prior = None
    max_height = {k: 0.0 for k in CARTONS}
    trace = []
    with closing(World(seed=cfg["seed"], stream=True)) as world:
        for _ in range(SETTLE):
            world.step([0] * 6 + [-1])
        for step in d["steps"]:
            index = step["step"]
            if prior is not None:
                c = step["control"]
                if index in commits:
                    joined = controls.handover(step["version"], c["line"], prior)
                    require(
                        joined == commits[index]["join"], "Changed handover boundary"
                    )
                elif controls.call is None:
                    controls.accept(c["line"], prior)
                replayed = controls.command(prior, step["version"] != step["requested"])
                require(c == replayed, f"Control mismatch at {index}")
                world.step(c["action"])
            ee = world.ee.tolist()
            expected_reading = dict(
                step=index,
                eef=ee,
                **kinematics(ee, prior),
                width=float(np.ptp(world.obs["robot0_gripper_qpos"])),
                rotation=world.sim.data.get_site_xmat("gripper0_grip_site").tolist(),
                wrench=world.env.robots[0].ee_force.tolist(),
            )
            require(
                all(step[k] == v for k, v in expected_reading.items()),
                f"Proprioception at {index}",
            )
            if prior is not None:
                try:
                    reached = controls.observe(step)
                except Refused as exc:
                    # On an abort observe() still logs the last physical step.
                    # Reproduce the identical recorded refusal, then check the
                    # final frame and contacts. Never accept an earlier failure.
                    end = d["events"][-1]
                    if (
                        step is not d["steps"][-1]
                        or d["outcome"]["execution_complete"]
                        or end["event"] != "failed"
                        or end["error"] != repr(exc)
                        or d["outcome"].get("error") != repr(exc)
                    ):
                        raise
                    reached = False
                e = reached_rows.pop(index, None)
                require(reached == (e is not None), "Reached waypoint log")
                if e is not None:
                    require(
                        e["version"] == controls.owner
                        and e["index"] == controls.index
                        and e["hand"] == controls.hand()
                        and e["supported"] == controls.supported,
                        "Changed gripper observation",
                    )
            if verify_camera or index in by_step or prior is None:
                rgb = world.camera()
                require(pixels_sha(rgb) == step["rgb"], f"RGB at {index}")
                checks += 1
                if details is None:
                    from .plant import expose

                    shot = expose(world.sim)
                    require(
                        shot.metadata() == d["regions"]["camera"],
                        "Camera calibration or depth",
                    )
                    require(regions(shot, cfg["shuffle"]) == book, "RGB-D addresses")
                    details = catalog(rgb, book)
                    if folder is not None:
                        initial = Exposure.load(folder / "initial.npz")
                        require(
                            shot.metadata() == initial.metadata(), "Saved RGB-D frame"
                        )
                        require(
                            details.tobytes()
                            == Image.open(folder / "catalog.png")
                            .convert("RGB")
                            .tobytes(),
                            "Saved catalog",
                        )
                for job in by_step[index]:
                    image = observation(rgb, details)
                    require(pixels_sha(image) == job["rgb"], "Visual model input")
                    require(
                        job["hand"] == controls.hand(),
                        "Hand observation in model input",
                    )
                    if folder is not None:
                        stored = Image.open(
                            folder / f"input-{job['seq']:03d}.png"
                        ).convert("RGB")
                        require(
                            stored.size == image.size
                            and pixels_sha(stored) == job["rgb"],
                            "Saved request",
                        )
            state = world.state()
            if before is None:
                before = state
            for k in CARTONS:
                if state["contacts"][k]["grasp"]:
                    seen[k].append(index)
                max_height[k] = max(max_height[k], state["objects"][k]["pos"][2])
            trace.append(
                dict(
                    step=index,
                    pos={k: state["objects"][k]["pos"] for k in (*CARTONS, BASKET)},
                    contacts=state["contacts"],
                    physics=state["state_sha256"],
                )
            )
            prior = step
    report = {}
    for k in CARTONS:
        final = state["contacts"][k]
        delta = np.subtract(state["objects"][k]["pos"], before["objects"][k]["pos"])
        report[k] = dict(
            in_basket=final["in_basket"],
            on_table=final["on_table"],
            supported=final["on_basket"],
            released=not final["any_gripper"],
            grasp_steps=len(seen[k]),
            first_grasp=seen[k][0] if seen[k] else None,
            highest_mm=round(max_height[k] * 1000, 2),
            displacement_mm=round(float(np.linalg.norm(delta)) * 1000, 3),
        )
    complete = d["outcome"]["execution_complete"]
    require(not reached_rows, "Unexpected reached waypoint")
    if complete:
        current = jobs[prior["seq"]]
        require(
            controls.call is None
            and current["lines"][controls.index + 1]["line"] == "END",
            "Motion did not end at the final waypoint",
        )
        controls.accept("END", prior)
    passed = None
    if expected:
        dest = {"milk": CARTONS[0], "juice": CARTONS[1], "return": None}[expected]
        passed = bool(
            complete
            and any(seen.values())
            and all(
                r["released"]
                and (
                    r["in_basket"]
                    and r["supported"]
                    and r["grasp_steps"]
                    and r["highest_mm"] > 150
                    if k == dest
                    else not r["in_basket"]
                    and r["on_table"]
                    and r["displacement_mm"] <= 15
                )
                for k, r in report.items()
            )
        )
    summary = dict(
        expected=expected,
        passed=passed,
        clock=cfg["clock"],
        execution_complete=complete,
        actions=len(trace) - 1,
        rgb_checked=checks,
        versions=[v["version"] for v in commits.values()],
        first_steps=list(commits),
        requests=len(jobs),
        objects=report,
        trajectory_sha256=sha256(
            json.dumps(trace, sort_keys=True).encode()
        ).hexdigest(),
    )
    return summary, trace


def public_replay(code):
    d = load_public(code)
    jobs, _ = streams(d, strict=True)
    folder = Path(__file__).resolve().parents[2] / "docs/data/camera" / code
    for seq, j in jobs.items():
        with Image.open(folder / f"{seq}.webp") as pic:
            require(pixels_sha(pic.convert("RGB")) == j["rgb"], "Public input image")
    report, frames = replay(d, d["summary"]["expected"])
    require(report == d["summary"], "Recorded score differs from replay")
    require(
        [{k: r[k] for k in ("step", "pos", "contacts")} for r in frames]
        == d["scoring"],
        "Replayed object poses or contacts differ",
    )
    return report, frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument(
        "--public", metavar="RECORDING", help="Replay a bundled camera recording"
    )
    p.add_argument(
        "--expect-failure",
        action="store_true",
        help="Verify that a bundled negative example still fails physical scoring",
    )
    p.add_argument("--expect", choices=("milk", "juice", "return"))
    p.add_argument("--output", type=Path)
    q = p.parse_args()
    if q.expect_failure and not q.public:
        p.error("Only use --expect-failure for a known unsuccessful public recording")
    if q.public:
        if q.folder or q.expect:
            p.error(
                "Bundled recordings include the expected result. Use --public alone."
            )
        report, frames = public_replay(q.public)
    elif q.folder:
        report, frames = replay(read(q.folder), q.expect, folder=q.folder)
    else:
        p.error("Specify a private recording directory or --public")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if q.output:
        save(q.output, dict(report=report, frames=frames))
    if (report["passed"] is False) != q.expect_failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
