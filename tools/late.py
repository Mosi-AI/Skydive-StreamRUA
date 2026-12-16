"""Exercise late edits with a held carton at two segment boundaries.

An offline controller experiment. Run Fast-RUA twice on each triggered trial,
using the current three RGB frames and contact state. Hold the second complete
program for ten simulation steps. This isolates physical continuity from CPU
inference time and does not measure interactive performance.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import copy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamrua.replay_profile import check as check_profile
from tools.layouts import predictor, require
from streamrua.program import measure, parse

TRIGGERS = [("lift", 18), ("lift", 8), ("carry", 20), ("carry", 12)]
CASES = ["D04", "D05"]
LAG = 10


def order():
    return [(case, phase, limit) for case in CASES for phase, limit in TRIGGERS]


def decode_stream(call):
    from streamrua.arm import Stream
    from streamrua.motion import decode

    prediction = call["prediction"]
    intent = decode(prediction["selected"], call["proposals"], call["held"])
    stream = Stream(call["query"]["seq"])
    for line in prediction.get("text", "").strip().splitlines():
        if line.strip():
            stream.push(
                dict(
                    index=len(stream.lines), text=line.strip(), call=parse(line).data()
                )
            )
    require(stream.lines and stream.lines[-1]["text"] == "E", "Incomplete arm program")
    return intent, stream


def request(world, row, arm, events, version, folder, infer, source):
    from streamrua.motion import held_object
    from streamrua.evidence import inputs, pixels_sha, save

    proposals = world.candidates()
    held = held_object(row)
    index = next((i for i, p in enumerate(proposals, 1) if held == p["body"]), None)
    query = dict(
        version=version,
        seq=version,
        held=index,
        paused=False,
        instruction=events[version - 1]["text"],
        previous=events[0]["text"] if version == 2 else "",
        measurements=measure(row, proposals, arm.base),
    )
    frames = inputs(world.camera(), proposals)
    item = dict(
        step=row["step"],
        state_sha256=row["state_sha256"],
        held=held,
        proposals=proposals,
        query=query,
        rgb_sha256=[pixels_sha(im) for im in frames],
    )
    if source is not None:
        old = source["requests"][version - 1]
        check_profile("Replan input", {k: old[k] for k in item}, item)
        return old
    files = []
    for i, im in enumerate(frames):
        files.append(str(folder / f"v{version}-{i}.png"))
        im.save(files[-1])
    save(folder / f"input-{version}.json", item)
    answer = infer(query, files)
    save(folder / f"response-{version}.json", answer)
    require(answer["rgb_sha256"] == item["rgb_sha256"], "Wrong pixels")
    pred = {
        k: answer[k]
        for k in (
            "selected",
            "raw_top_text",
            "margin",
            "logits",
            "generated_ids",
            "text",
        )
        if k in answer
    }
    for key in ("prompt", "motion_prompt"):
        if key in answer:
            pred[key + "_sha256"] = hashlib.sha256(answer[key].encode()).hexdigest()
    item["prediction"] = pred
    return item


def trial(case, phase, limit, *, folder=None, infer=None, source=None, frames=None):
    from streamrua.arm import Arm
    from streamrua.audit import physical_outcome, stalls, trajectory
    from streamrua.evidence import encode, pixels_sha, save
    from streamrua.motion import held_object
    from streamrua.physics import World, SETTLE, MILK, JUICE
    from streamrua.runtime import observe_state
    from streamrua.scenarios import CASES as plans

    events = plans[case]["events"]
    ref = MILK if case == "D04" else JUICE
    requests, rows = [], []
    result = dict(
        case=case, phase=phase, limit_mm=limit, requests=requests, passed=False
    )
    digest = hashlib.sha256()
    with ExitStack() as stack:
        if folder:
            folder.mkdir()
            log = stack.enter_context((folder / "steps.jsonl").open("x"))
        world = World(stream=True)
        stack.callback(world.close)

        captures = {}

        def snapshot(label):
            if frames:
                state = rows[-1]
                path = frames / f"{label}-{state['step']}.png"
                image = world.camera()
                image.save(path)
                captures[path.name] = dict(
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    rgb_sha256=pixels_sha(image),
                    **{
                        k: state[k]
                        for k in (
                            "step",
                            "arm",
                            "version",
                            "eef",
                            "phase",
                            "state_sha256",
                        )
                    },
                )

        def commit(**packet):
            current = observe_state(world, packet, rows[-1] if rows else None)
            rows.append(current)
            digest.update(encode([packet, current["state_sha256"]]).encode() + b"\n")
            if folder:
                print(encode(current), file=log)
            return current

        for i in range(SETTLE + 1):
            action = [0.0] * 6 + [-1.0] if i else None
            if action:
                world.step(action)
            row = commit(phase="reset" if not i else "settle", action=action)
        arm = Arm(row, protocol=3)
        edit = swap = None
        try:
            requests.append(request(world, row, arm, events, 1, folder, infer, source))
            intent, stream = decode_stream(requests[0])
            arm.apply(intent, row, 1, stream)
            while arm.phase != "complete":
                require(len(rows) < 700, "Timeout")
                if (
                    edit is None
                    and phase == arm.phase
                    and math.dist(arm.plan[0].xyz, row["eef"]) <= limit / 1000
                ):
                    require(held_object(row) == ref, "Unexpected grip at correction")
                    edit = row["step"]
                    result["edit"] = edit
                    result["left_mm"] = 1000 * math.dist(arm.plan[0].xyz, row["eef"])
                    arm.supersede()
                    # Evaluate the previous braking decision from this same state.
                    # Its proposed control is never submitted.
                    previous = copy(arm)
                    previous.protocol = 2
                    previous.join = copy(arm.join)
                    previous.control(world, row, True, 0.7)
                    result["old_guard"] = previous.guard
                    requests.append(
                        request(world, row, arm, events, 2, folder, infer, source)
                    )
                    snapshot("request")
                if edit is not None and swap is None and row["step"] == edit + LAG:
                    require(held_object(row) == ref, "Grip changed before admission")
                    snapshot("before-switch")
                    intent, stream = decode_stream(requests[1])
                    join = arm.apply(intent, row, 2, stream)
                    require(join is not None, "Missing handover")
                    require(
                        join["start"]
                        == [row[k] for k in ("eef", "velocity", "acceleration")],
                        "Discontinuous join",
                    )
                    swap = row["step"] + 1
                    result.update(switch=swap, join=join)
                waiting = edit is not None and swap is None
                values = arm.control(world, row, waiting, 0.7)
                require(not arm.guard, str(arm.guard))
                packet = dict(
                    action=values,
                    version=arm.owner,
                    phase=arm.phase,
                    arm=arm.source(),
                    waypoint=arm.plan[0].xyz,
                    grip=arm.grip,
                    pending=waiting,
                )
                require(
                    packet["arm"]["seq"] == arm.owner == (2 if swap else 1),
                    "Obsolete arm control",
                )
                world.step(values)
                row = commit(**packet)
                arm.advance(row)
            require(swap is not None, "untriggered")
            pending = rows[edit + 1 : swap]
            require(
                len(pending) == LAG
                and all(held_object(r) == ref and r["grip"] == 1 for r in pending),
                "Early release",
            )
            require(
                all(r["phase"] in ("lift", "carry", "lower") for r in pending),
                "Unexpected pending motion",
            )
            objects = {k: physical_outcome(rows, k) for k in (MILK, JUICE)}
            target = objects[ref]
            result.update(
                objects=objects,
                native=row["libero_success"],
                stalls=stalls(rows[SETTLE + 1 :]),
                pending_phases=list(dict.fromkeys(r["phase"] for r in pending)),
                pending_motion=trajectory(pending),
                motion=trajectory(rows[edit : swap + 6]),
            )
            require(not result["stalls"], "Motion stalled")
            require(
                max(join["start_errors"] + join["end_errors"]) < 1e-8,
                "Discontinuous derivatives",
            )
            require(
                target["lift_ok"]
                and target["at_origin"]
                and not target["ever_in_basket"],
                "Return failed",
            )
            if case == "D04":
                require(
                    objects[JUICE]["untouched"] and not result["native"],
                    "Unexpected second object",
                )
            else:
                require(
                    objects[MILK]["lift_ok"]
                    and objects[MILK]["stable_in_basket"]
                    and result["native"],
                    "Milk delivery failed",
                )
            result["passed"] = True
        except (RuntimeError, ValueError, TimeoutError) as exc:
            result["error"] = str(exc)
        result.update(steps=row["step"], trajectory_sha256=digest.hexdigest())
        snapshot("final")
        if frames:
            save(
                frames / "frames.json",
                dict(trajectory=result["trajectory_sha256"], captures=captures),
            )
        if folder:
            save(folder / "result.json", result)
            world.camera().save(folder / "final.png")
        return result


def main():
    from streamrua.evidence import save

    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_mutually_exclusive_group(required=True)
    ops.add_argument("--verify", type=Path)
    ops.add_argument("--output", type=Path)
    parser.add_argument(
        "--frames",
        type=Path,
        help="During verification export the request, last previous control and final images",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", choices=("4b", "9b", "35b"), default="4b")
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.frames:
        if not args.verify:
            parser.error("--frames requires --verify")
        args.frames.mkdir(parents=True)
    results = []
    with ExitStack() as stack:
        if args.verify:
            doc = json.loads(args.verify.read_text())
            require(
                doc["lag_steps"] == LAG and len(doc["trials"]) == len(order()),
                "Wrong test schedule",
            )
        else:
            args.output.mkdir(parents=True)
            model, infer = stack.enter_context(
                predictor(args.threads, args.model, args.folder)
            )
            save(args.output / "model.json", model)
        for i, (case, phase, limit) in enumerate(order()):
            if args.verify:
                source = doc["trials"][i]
                frames = (
                    args.frames / f"{case}-{phase}-{limit}" if args.frames else None
                )
                if frames:
                    frames.mkdir()
                r = trial(case, phase, limit, source=source, frames=frames)
                check_profile("Late edit", source, r)
            else:
                r = trial(
                    case,
                    phase,
                    limit,
                    folder=args.output / f"{case}-{phase}-{limit}",
                    infer=infer,
                )
            results.append(r)
            print(
                case,
                phase,
                limit,
                r.get("edit"),
                r["steps"],
                r.get("error", "pass"),
                flush=True,
            )
    if args.output:
        save(args.output / "late.json", dict(**model, lag_steps=LAG, trials=results))
    print(
        sum(r["passed"] for r in results),
        "passes in",
        len(results),
        "starts,",
        sum("edit" in r for r in results),
        "triggered",
    )


if __name__ == "__main__":
    main()
