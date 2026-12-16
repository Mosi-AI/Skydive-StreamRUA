"""Read-only verifier. Replay logged OSC controls in a fresh LIBERO world."""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .audit import FIRST, evaluate, records
from .evidence import inputs, pixels_sha
from .motion import Intent, Motion, decode, held_object, kinematics
from .replay_profile import Series
from .physics import CARTONS, SETTLE, TASK, World
from .arm import Arm, Stream
from .program import measure, motion_goal, parse, prefix_checkpoint, prompt


def require(test, reason):
    if not test:
        raise ValueError(reason)


def arm_streams(events):
    """Build replay buffers only from received calls, never from the task label."""
    streams = {}
    for event in events:
        if event["event"] != "arm_call":
            continue
        seq = event["seq"]
        stream = streams.setdefault(seq, Stream(seq))
        require(event["decoded_ns"] <= event["at_ns"], "Future arm token")
        stream.push(event)
    return streams


def verify_cancellation(req, reply, event, commands, stream, accepted):
    current = reply["cancelled_by"]
    require(
        type(current) is int
        and current == event.get("cancelled_by")
        and current > req["version"]
        and current in commands
        and commands[current]["received_ns"] <= event["returned_ns"]
        and not accepted
        and stream is None
        and "arm_first" not in reply
        and "program" not in reply,
        "Invalid cancellation before motion",
    )


def verify_prefix(req, reply, event, commands, stream, accepted):
    """No partial line can authorize a step or interrupt an active program."""
    code = reply.get("program") or {}
    version = code.get("prefix_cancelled_by")
    if version is None:
        require(
            event.get("prefix_cancelled_by") is None
            and code.get("stop_reason") != "superseded_prefix",
            "Unconfirmed prefix cancellation",
        )
        return
    require(
        type(version) is int
        and version > req["version"]
        and version == event.get("prefix_cancelled_by")
        and version in commands
        and commands[version]["received_ns"] <= code["end_ns"] <= event["returned_ns"]
        and code["stop_reason"] == "superseded_prefix"
        and prefix_checkpoint(len(code["ids"]))
        and event.get("prefix_length") == len(code["ids"])
        and code["error"] is None
        and code["lines"] == []
        and not code["text"].endswith("\n")
        and "cancelled_by" not in reply
        and "arm_first" not in reply
        and stream is None
        and not accepted,
        "Invalid cancellation of a pending motion prefix",
    )


def verify_program(req, reply, stream, rows, accepted, event, commands):
    home = {k: v["pos"] for k, v in rows[SETTLE]["objects"].items()}
    scene = measure(rows[req["step"]], req["proposals"], home)
    require(req["measurements"] == scene, "Model measured a different scene")
    verify_prefix(req, reply, event, commands, stream, accepted)
    if "cancelled_by" in reply:
        verify_cancellation(req, reply, event, commands, stream, accepted)
        return
    require(event.get("cancelled_by") is None, "Motion cancelled only in log")
    if not motion_goal(req, reply["selected"]):
        require(not stream and not reply.get("program"), "Unexpected movement")
        return
    code = reply["program"]
    require(
        all(x["content"] in code["prompt"] for x in prompt(req, reply["selected"])),
        "Different motion prompt",
    )
    times = code["t_ns"]
    require(
        len(times) == len(code["ids"]) > 0
        and times == sorted(times)
        and reply["forward_end_ns"] <= code["start_ns"] <= times[0]
        and times[-1] <= code["end_ns"],
        "Invalid decoder clock",
    )
    lines = code["lines"]
    require(len(lines) == (len(stream.lines) if stream else 0), "Lost program line")
    raw = [line.strip() for line in code["text"].splitlines() if line.strip()]
    if code["stop_reason"] == "superseded":
        require(
            not accepted and len(lines) == 1 and lines[0]["call"]["op"] == "goto",
            "Cancelled an eligible arm action",
        )
    if accepted:
        require(
            not code["error"]
            and lines
            and len(lines) == len(raw)
            and lines[-1]["call"]["op"] == "end",
            "Accepted program is incomplete",
        )
    for i, item in enumerate(lines):
        require(
            raw[i] == item["text"]
            and parse(raw[i]).data() == item["call"]
            and 0 < item["token_end"] <= len(times)
            and item["decoded_ns"] == times[item["token_end"] - 1]
            and all(stream.lines[i][k] == value for k, value in item.items()),
            "Recorded arm call differs from generation",
        )
    if lines:
        require(reply["arm_first"] == lines[0], "Incorrect first arm action")


def inspect_inferences(folder, rows, events, *, profile=None):
    from .model import MIN_MARGIN, prompt_for

    archive = folder / "inference.zip"
    streams = arm_streams(events)
    policy = json.loads((folder / "metadata.json").read_text()).get("policy", "tools")
    z = zipfile.ZipFile(archive) if archive.exists() else None

    def read(seq, name):
        rel = f"{seq:05}/{name}"
        return z.read(rel) if z else (folder / "infer" / rel).read_bytes()

    workers = json.loads((folder / "replicas.json").read_text())
    cards = workers["cards"]
    weight = json.loads(
        (Path(__file__).resolve().parents[1] / "requirements/weights.json").read_text()
    )["model.safetensors"]["sha256"]
    if profile:
        require(profile.valid_pool(workers), "Unverified experimental checkpoint")
        weight = profile.sha256
    for i, w in enumerate(workers["workers"]):
        binding = profile.binding(cards, i) if profile else cards[i]["uuid"]
        require(
            w["weights_sha256"] == weight and w["device"] == binding,
            "Incorrect model or device",
        )
        require(
            len(w["warmup"]) >= 2
            and all(
                x["forward_start_ns"] < x["forward_end_ns"] <= workers["ready_ns"]
                for x in w["warmup"]
            ),
            "Not warmed",
        )
    hands = {
        a["seq"]: a for a in events if a["event"] == "handover" and a["seq"] is not None
    }
    commands = {a["version"]: a for a in events if a["event"] == "command"}
    queue = {a["seq"]: a for a in events if a["event"] == "queued"}
    waves = {}
    frames = {}
    seen = set()
    try:
        for e in (x for x in events if x["event"] == "worker_return"):
            seq = e["seq"]
            req = json.loads(read(seq, "input.json"))
            reply = json.loads(read(seq, "output.json"))
            step = req["step"]
            row = rows[step]
            images = [
                Image.open(io.BytesIO(read(seq, n))).convert("RGB")
                for n in ("scene.png", "crop-1.png", "crop-2.png")
            ]
            require(
                seq not in seen and seq == req["seq"] == reply["seq"],
                "Inference ID mismatch",
            )
            seen.add(seq)
            require(
                req["version"] == reply["version"] == e["version"]
                and req["kind"] == e["kind"],
                "Request version mismatch",
            )
            require(
                req["instruction"] == reply["instruction"]
                and req["instruction"] in reply["prompt"],
                "Wrong text",
            )
            if req["kind"] == "command":
                if policy == "arm":
                    verify_program(
                        req, reply, streams.get(seq), rows, seq in hands, e, commands
                    )
                c = commands[req["version"]]
                require(
                    c["text"] == req["instruction"] and step >= c["step"],
                    "Future or stale input",
                )
                require(
                    step == c["step"]
                    or any(
                        t["event"] == "discard"
                        and t.get("reason")
                        in ("expired", "changed_precondition", "invalid_action")
                        and t["version"] == req["version"]
                        and t["at_ns"] <= req["queued_ns"]
                        for t in events
                    ),
                    "Input frame was not pinned",
                )
            else:
                require(row["version"] == req["version"], "Background image version")
            require(
                step == e["input_step"] == queue[seq]["input_step"]
                and req["state_sha256"] == row["state_sha256"],
                "Snapshot mismatch",
            )
            hashes = list(map(pixels_sha, images))
            require(
                hashes[0] == row["rgb_sha256"] and hashes == reply["rgb_sha256"],
                "RGB mismatch",
            )
            require(
                hashes == list(map(pixels_sha, inputs(images[0], req["proposals"]))),
                "Incorrect crops",
            )
            require(
                {i["body"] for i in req["proposals"]} == set(CARTONS),
                "Unknown proposal",
            )
            frames[step] = req["proposals"]
            require(
                req["render_ns"] == row["render_ns"]
                and req["render_ns"] <= reply["forward_start_ns"],
                "Model ran before frame",
            )
            w = e["worker"]
            require(
                w == req["worker"] and 0 <= w < len(workers["workers"]), "Wrong worker"
            )
            if len(workers["workers"]) == 4:
                require((w < 2) == (req["kind"] == "observe"), "Wrong lane")
            require(
                waves.get(w, 0)
                <= reply["forward_start_ns"]
                < reply["forward_end_ns"]
                <= e["returned_ns"],
                "Concurrent worker reuse",
            )
            waves[w] = reply.get("program", {}).get("end_ns", reply["forward_end_ns"])
            require(
                req["queued_ns"] <= req["assigned_ns"] <= reply["forward_start_ns"],
                "Queue ordering",
            )
            for k in ("selected", "margin", "forward_start_ns", "forward_end_ns"):
                require(reply[k] == e[k], f"Inference field {k}")
            scores = reply["logits"]
            require(
                set(scores) == set(reply["tools"])
                and all(math.isfinite(x) for x in scores.values()),
                "Bad logits",
            )
            if req.get("grip_check") is not None:
                prompt, tools = prompt_for(req)
                require(
                    prompt in reply["prompt"] and tools == reply["tools"],
                    "Different tool instructions",
                )
                if req["kind"] == "observe":
                    require(req["held"] is None, "Grip answer leaked")
            rank = sorted(scores, key=scores.get, reverse=True)
            margin = scores[rank[0]] - scores[rank[1]]
            require(
                reply["min_margin"] == MIN_MARGIN
                and margin == reply["margin"]
                and reply["constrained_token"] == rank[0],
                "Bad margin",
            )
            require(
                reply["selected"] == (rank[0] if margin >= MIN_MARGIN else "0"),
                "Bad decoder",
            )
            if seq in hands:
                a = hands[seq]
                action = decode(reply["selected"], req["proposals"], held_object(row))
                require(
                    action.data() == a["intent"]
                    and a["version"] == req["version"]
                    and req["kind"] == "command",
                    "Bad action mapping",
                )
    finally:
        if z:
            z.close()
    require(set(hands) <= seen, "Missing decision")
    require(set(streams) <= seen, "Unattributed arm instruction")
    return frames


def inspect_videos(folder, rows):
    import av

    with av.open(str(folder / "frames.mkv")) as container:
        count = 0
        for i, frame in enumerate(container.decode(video=0)):
            require(
                frame.width == 640
                and frame.height == 480
                and abs(frame.time - i * 0.05) < 1.0e-5,
                f"Frame index {i}",
            )
            rgb = frame.to_ndarray(format="rgb24")
            require(
                hashlib.sha256(rgb.tobytes()).hexdigest() == rows[i]["rgb_sha256"],
                f"Lossless frame {i}",
            )
            count += 1
    require(count == len(rows), "Missing raw frames")
    with av.open(str(folder / "realtime.mp4")) as container:
        n = 0
        max_error = 0.0
        for i, frame in enumerate(container.decode(video=0), FIRST):
            require(
                frame.width == 640 and frame.height == 480, "Real-time frame dimensions"
            )
            dt = (rows[i]["begin_ns"] - rows[FIRST]["begin_ns"]) / 1e6
            error = abs(frame.time * 1000 - dt)
            require(error <= 0.50001, f"Wrong presentation timestamp at {i}")
            max_error = max(error, max_error)
            n += 1
    require(n == len(rows) - FIRST, "Real-time motion video length")
    return dict(raw=count, realtime=n, max_pts_error_ms=max_error)


def reexecute(folder, rows, events, frames, full=False):
    meta = json.loads((folder / "metadata.json").read_text())
    require(meta["scene"] == TASK and meta["seed"] == 0, "Wrong scene")
    generated = meta.get("policy") == "arm"
    streams = {}
    require(generated or not arm_streams(events), "Unexpected model program")
    # Only expose calls already at the control process when that tick began.
    # This also prevents a replay from borrowing a future descent for braking.
    pending = iter(
        event for event in events if event["event"] in ("command", "arm_call")
    )
    event = next(pending, None)
    protocol = meta.get("arm_protocol", 1)

    states = Series("Closed-loop replay")
    world = World(stream=True)
    hands = {x["step"] + 1: x for x in events if x["event"] == "handover"}
    count = 0
    previous = None
    motion = None
    try:
        require(
            world.bddl.read_bytes() == (folder / "task.bddl").read_bytes(),
            "BDDL mismatch",
        )
        for i, r in enumerate(rows):
            if i > SETTLE:
                while generated and event and event["at_ns"] <= r["begin_ns"]:
                    if event["event"] == "arm_call":
                        seq = event["seq"]
                        require(
                            event["decoded_ns"] <= event["at_ns"], "Future arm token"
                        )
                        streams.setdefault(seq, Stream(seq)).push(event)
                    elif protocol >= 2:
                        motion.supersede()
                    event = next(pending, None)
                if i in hands:
                    h = hands[i]
                    meta_join = motion.apply(
                        Intent(**h["intent"]),
                        previous,
                        h["version"],
                        **({"stream": streams.get(h["seq"])} if generated else {}),
                    )
                    states.append(h["join"], meta_join)
                    require(h["held"] == held_object(previous), f"Grip mismatch at {i}")
                if (
                    r["phase"] == "boundary"
                    and motion.phase != "boundary"
                    and any(
                        x["event"] == "boundary"
                        and x["reason"] == "unconfirmed_observation"
                        and x["step"] == i - 1
                        for x in events
                    )
                ):
                    motion.pause(previous, "boundary")
                expected = motion.control(
                    world,
                    previous,
                    r["pending"],
                    (r.get("reserve") or {}).get("tail_s", 0.7),
                )
                if generated:
                    source = motion.source()
                    require(source == r["arm"], f"Wrong program source at {i}")
                    if source:
                        call = streams[source["seq"]].lines[source["index"]]
                        require(
                            call["at_ns"] <= r["begin_ns"],
                            f"Unreceived arm call at {i}",
                        )
                        require(
                            list(motion.plan[0].xyz) == r["waypoint"]
                            and motion.grip == r["grip"],
                            f"Wrong generated position or grip at {i}",
                        )
                require(
                    r["version"] == motion.owner
                    and r["phase"] == motion.phase
                    and r["target"] == motion.target,
                    f"Wrong owner or phase {i}",
                )
                require(
                    np.allclose(expected, r["action"], rtol=0, atol=1.0e-10),
                    f"Control mismatch {i}",
                )
            elif i:
                require(r["action"] == [0.0] * 6 + [-1.0], "Unexpected settling input")
            if i:
                world.step(r["action"])
            state = world.state()
            state.update(kinematics(state["eef"], previous))
            states.append({k: r[k] for k in state}, state)
            if i == SETTLE:
                driver = Arm if generated else Motion
                motion = driver(
                    state,
                    meta["speed"] == "live",
                    meta["case"] == "cut",
                    **({"protocol": protocol} if generated else {}),
                )
            elif i > SETTLE:
                motion.advance(state)
            if i in frames:
                require(frames[i] == world.candidates(), f"Crop geometry mismatch {i}")
            if full or i in frames or i == len(rows) - 1:
                require(
                    pixels_sha(world.camera()) == r["rgb_sha256"],
                    f"New camera mismatch {i}",
                )
                count += 1
            previous = state
        states.verify()
    finally:
        world.close()
    return dict(
        steps=len(rows) - 1, rendered=count, recomputed_controls=len(rows) - FIRST
    )


def verify(folder, physics=False, full=False, *, profile=None):
    d = Path(folder)
    rows = records(d / "steps.jsonl")
    events = records(d / "events.jsonl")
    summary = evaluate(d, profile=profile)
    inputs = inspect_inferences(d, rows, events, profile=profile)
    video = inspect_videos(d, rows)
    replay = reexecute(d, rows, events, inputs, full) if physics else None
    if (d / "summary.json").is_file():
        require(
            summary == json.loads((d / "summary.json").read_text()), "Summary drift"
        )
    return dict(
        run=d.name,
        verified=True,
        case_pass=summary["case_pass"],
        failures=summary["failures"],
        replay=replay,
        videos=video,
        inference_frames=len(inputs),
        errors=summary["version_errors"],
    )
