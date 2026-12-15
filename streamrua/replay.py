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
from .physics import CARTONS, SETTLE, TASK, World


def require(test, reason):
    if not test:
        raise ValueError(reason)


def inspect_inferences(folder, rows, events):
    from .model import MIN_MARGIN, prompt_for

    archive = folder / "inference.zip"
    z = zipfile.ZipFile(archive) if archive.exists() else None

    def read(seq, name):
        rel = f"{seq:05}/{name}"
        return z.read(rel) if z else (folder / "infer" / rel).read_bytes()

    workers = json.loads((folder / "replicas.json").read_text())
    cards = workers["cards"]
    weight = json.loads(
        (Path(__file__).resolve().parents[1] / "requirements/weights.json").read_text()
    )["model.safetensors"]["sha256"]
    for i, w in enumerate(workers["workers"]):
        require(
            w["weights_sha256"] == weight and w["device"] == cards[i]["uuid"],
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
                c = commands[req["version"]]
                require(
                    c["text"] == req["instruction"] and step >= c["step"],
                    "Future or stale input",
                )
                require(
                    step == c["step"]
                    or any(
                        t["event"] == "discard"
                        and t.get("reason") in ("expired", "changed_precondition")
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
            require(w == req["worker"] and w < len(cards), "Wrong worker")
            if len(cards) == 4:
                require((w < 2) == (req["kind"] == "observe"), "Wrong lane")
            require(
                waves.get(w, 0)
                <= reply["forward_start_ns"]
                < reply["forward_end_ns"]
                <= e["returned_ns"],
                "Concurrent worker reuse",
            )
            waves[w] = reply["forward_end_ns"]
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
                if i in hands:
                    h = hands[i]
                    meta_join = motion.apply(
                        Intent(**h["intent"]), previous, h["version"]
                    )
                    require(meta_join == h["join"], f"Join mismatch at {i}")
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
            for key, value in state.items():
                require(r[key] == value, f"Simulation mismatch {i} {key}")
            if i == SETTLE:
                motion = Motion(state, meta["speed"] == "live", meta["case"] == "cut")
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
    finally:
        world.close()
    return dict(
        steps=len(rows) - 1, rendered=count, recomputed_controls=len(rows) - FIRST
    )


def verify(folder, physics=False, full=False):
    d = Path(folder)
    rows = records(d / "steps.jsonl")
    events = records(d / "events.jsonl")
    summary = evaluate(d)
    inputs = inspect_inferences(d, rows, events)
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
