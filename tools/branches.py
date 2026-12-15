"""Change just the instruction while a carton is already in the gripper.

These are independent CPU inferences and physical executions. The inference
worker sees observations and text only. The pending interval below is measured
in *simulator steps*, never in wall time. No recorded actions drive these runs.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.late import decode_stream, request
from tools.layouts import cpu_times, predictor, require

# D05 and D04 supply the two pickup commands and the reference observation
# steps. Nothing about a desired outcome is sent to either the policy or Arm.
CARTONS = {"juice": "orange_juice_1", "milk": "milk_1"}
REFERENCE = {"juice": ("D05", 130), "milk": ("D04", 132)}
EDITS = {
    "juice": {
        "keep": "还是把手里的橙汁放进篮子。",
        "return": "不要放篮子了，把手里这盒放回原位。",
        "swap": "把橙汁放回原处，改把牛奶放进篮子。",
    },
    "milk": {
        "keep": "还是把手里的牛奶放进篮子。",
        "return": "不要放篮子了，把手里这盒放回原位。",
        "swap": "把牛奶放回原处，改把橙汁放进篮子。",
    },
}
LAG = 10


def order():
    return [(k, op) for k, edits in EDITS.items() for op in edits]


def outcome(objects, native, held, edit):
    other = "milk" if held == "juice" else "juice"
    first, second = objects[CARTONS[held]], objects[CARTONS[other]]
    delivered = {"return": None, "keep": held, "swap": other}[edit]
    return (
        first["lift_ok"]
        and (
            first["stable_in_basket"]
            if edit == "keep"
            else first["at_origin"] and not first["ever_in_basket"]
        )
        and (
            second["lift_ok"] and second["stable_in_basket"]
            if edit == "swap"
            else second["untouched"]
        )
        and native == (delivered == "milk")
    )


def trial(held, edit, *, folder=None, infer=None, source=None):
    from streamrua.arm import Arm
    from streamrua.audit import physical_outcome, stalls
    from streamrua.evidence import encode, Movie, pixels_sha, save
    from streamrua.motion import held_object
    from streamrua.physics import HZ, SETTLE, World
    from streamrua.runtime import observe_state
    from streamrua.scenarios import CASES

    case, step = REFERENCE[held]
    events = [CASES[case]["events"][0], dict(text=EDITS[held][edit])]
    requests, rows, starts = [], [], []
    result = dict(held=held, edit=edit, requests=requests, starts=starts, passed=False)
    digest = hashlib.sha256()
    frames = hashlib.sha256()
    with ExitStack() as stack:
        world = World(stream=True)
        stack.callback(world.close)
        if folder:
            folder.mkdir()
            log = stack.enter_context((folder / "steps.jsonl").open("x"))
            movie = Movie(folder / "sim.mp4")
            stack.callback(movie.close)

        def commit(**packet):
            prev = rows[-1] if rows else None
            row = observe_state(world, packet, prev)
            if row.get("arm") and row["arm"] != prev.get("arm"):
                starts.append(dict(step=row["step"], phase=row["phase"], **row["arm"]))
            digest.update((encode([packet, row["state_sha256"]]) + "\n").encode())
            if row["step"] == step + LAG:
                result["common_sha256"] = digest.hexdigest()
                result["before"] = {
                    k: row[k]
                    for k in ("step", "state_sha256", "eef", "velocity", "acceleration")
                }
            if row["step"] >= step:
                image = world.camera()
                row["rgb_sha256"] = pixels_sha(image)
                frames.update(bytes.fromhex(row["rgb_sha256"]))
                if folder:
                    movie.push(image, round((row["step"] - step) * 1e9 / HZ))
            rows.append(row)
            if folder:
                print(encode(row), file=log)
            return row

        for i in range(SETTLE + 1):
            action = [0.0] * 6 + [-1.0] if i else None
            if action:
                world.step(action)
            row = commit(phase="settle" if i else "reset", action=action)

        arm = Arm(row, protocol=3)

        def predict(version):
            reply = request(world, row, arm, events, version, folder, infer, source)
            requests.append(reply)
            return decode_stream(reply)

        try:
            intent, stream = predict(1)
            arm.apply(intent, row, 1, stream)
            while arm.phase != "complete":
                require(len(rows) < 700, "Motion timeout")
                n = row["step"]
                if n == step:
                    require(
                        held_object(row) == CARTONS[held], "Wrong carton at correction"
                    )
                    arm.supersede()
                    intent, stream = predict(2)
                    require(
                        row["rgb_sha256"] == requests[1]["rgb_sha256"][0],
                        "Changed camera",
                    )
                if step <= n <= step + LAG:
                    require(
                        held_object(row) == CARTONS[held],
                        "Grip changed before transfer",
                    )
                if n == step + LAG:
                    join = arm.apply(intent, row, 2, stream)
                    result["join"] = join
                    if join is not None:
                        require(
                            join["start"]
                            == [row[k] for k in ("eef", "velocity", "acceleration")],
                            "Wrong initial derivatives",
                        )
                        require(
                            max(join["start_errors"] + join["end_errors"]) < 1e-8,
                            "Discontinuous join",
                        )
                pending = step <= n < step + LAG
                values = arm.control(world, row, pending, 0.7)
                require(not arm.guard, str(arm.guard))
                packet = dict(
                    action=values,
                    arm=arm.source(),
                    phase=arm.phase,
                    version=arm.owner,
                    grip=arm.grip,
                    waypoint=list(arm.plan[0].xyz),
                    pending=pending,
                )
                require(
                    packet["arm"]["seq"] == arm.owner == (1 if n < step + LAG else 2),
                    "Wrong action version",
                )
                world.step(values)
                row = commit(**packet)
                arm.advance(row)
            require(
                arm.owner == 2 and arm.index == len(stream.lines) - 1,
                "Missing final command",
            )
            objects = {k: physical_outcome(rows, k) for k in CARTONS.values()}
            result.update(
                objects=objects,
                native=row["libero_success"],
                stalls=stalls(rows[SETTLE + 1 :]),
            )
            require(not result["stalls"], "Stall")
            require(
                outcome(objects, result["native"], held, edit),
                "Incorrect physical outcome",
            )
            result["passed"] = True
        except (RuntimeError, ValueError, TimeoutError) as exc:
            result["error"] = str(exc)
        result.update(
            steps=row["step"],
            trajectory_sha256=digest.hexdigest(),
            frames_sha256=frames.hexdigest(),
        )
        if folder:
            save(folder / "result.json", result)
        return result


def gallery(folder):
    """Package the six original clips and bind the CPU clocks to each reply."""
    from streamrua.evidence import encode, save
    from streamrua.integrity import digest
    from tools.check_release import branch_check, read

    study = json.loads((folder / "branches.json").read_text())
    target = folder / "gallery"
    target.mkdir()
    media = target / "media"
    media.mkdir()
    study["media"] = {}
    for (held, edit), trial_data in zip(order(), study["trials"], strict=True):
        key = f"{held}-{edit}"
        path = folder / key
        movie = media / f"branch-{key}.mp4"
        shutil.copyfile(path / "sim.mp4", movie)
        study["media"][key] = dict(
            file=movie.name,
            sha256=digest(movie),
            first=REFERENCE[held][1],
            frames=trial_data["steps"] - REFERENCE[held][1] + 1,
            hz=20,
            cpu_times=[
                cpu_times(
                    request_data, json.loads((path / f"response-{v}.json").read_text())
                )
                for v, request_data in enumerate(trial_data["requests"], 1)
            ],
        )
    print(branch_check(study, read("decisions.json"), media=media))
    save(target / "branches.json", study)
    with (target / "branches.js").open("x", encoding="utf-8") as f:
        print(f"window.BRANCHES={encode(study)};", file=f)


def main():
    from streamrua.evidence import save
    from streamrua.integrity import digest

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--verify", type=Path)
    group.add_argument(
        "--gallery", type=Path, help="Package a completed output directory"
    )
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=6)
    args = parser.parse_args()
    if args.gallery:
        gallery(args.gallery)
        return
    results = []
    with ExitStack() as stack:
        if args.output:
            args.output.mkdir(parents=True)
            model, infer = stack.enter_context(predictor(args.threads, "4b", None))
            save(args.output / "model.json", model)
        else:
            doc = json.loads(args.verify.read_text())
            require(
                doc["lag_steps"] == LAG and len(doc["trials"]) == len(order()),
                "Wrong study",
            )
        for i, (held, edit) in enumerate(order()):
            if args.output:
                r = trial(
                    held, edit, folder=args.output / f"{held}-{edit}", infer=infer
                )
            else:
                source = doc["trials"][i]
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / "render"
                    r = trial(held, edit, source=source, folder=path)
                    if "media" in doc:
                        expected = doc["media"][f"{held}-{edit}"]
                        require(
                            digest(path / "sim.mp4") == expected["sha256"],
                            "Re-rendered film differs",
                        )
                require(r == source, "Control, state or camera replay mismatch")
            results.append(r)
            print(held, edit, r["steps"], r.get("error", "pass"), flush=True)
    if args.output:
        save(
            args.output / "branches.json", dict(**model, lag_steps=LAG, trials=results)
        )
    print(sum(t["passed"] for t in results), "passed in", len(results), "starts")
    if not all(t["passed"] for t in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
