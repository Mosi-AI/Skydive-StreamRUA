"""Portable evidence from scripted GPU runs of the optional arm policies.

Export re-runs physics and renders every frame in the simulator environment.
Reading an export uses the standard library and checks the command and token
lineage for each controller tick. Audio, live user input and device UUIDs are
never exported. A failed episode stays in the original run directory.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.models.identity import Profile
from streamrua.program import parse
from tools.check_pairs import ranks, require
from tools.origin import decode, EOS
from tools.prompts import motion, visual

SCRIPTS = {
    c["id"]: [e["text"] for e in c["events"]]
    for c in json.loads((ROOT / "cases.json").read_text())["cases"]
    if c["id"] in ("D01", "D05", "D08")
}
FIRST = 13
COLLECTION = {
    "event9": ("9b", "event-1", ("D01", "D05", "D08")),
    "event35": ("35b", "event-1", ("D01", "D05", "D08")),
}
QUERY = ("instruction", "previous", "held", "paused", "grip_check", "measurements")
WORKER = (
    "model",
    "weights_sha256",
    "hardware",
    "dtype",
    "torch",
    "transformers",
    "actor_prefix",
    "fused_delta",
    "resident_mib",
)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def subset(record, fields):
    return {k: record[k] for k in fields}


def stamp(v, base):
    return v - base if v is not None else None


def export_episode(folder, profile):
    from streamrua.replay import verify

    meta = read(folder / "metadata.json")
    case = meta["case"]
    require(
        case in SCRIPTS
        and re.fullmatch(r"\d{2}-" + re.escape(case), folder.name)
        and meta["policy"] == "arm"
        and meta.get("experimental_model") == profile.name,
        "Unsupported scripted input",
    )
    replicas = read(folder / "replicas.json")
    require(profile.valid_pool(replicas), "Unexpected GPU or weights")
    check = verify(folder, physics=True, full=True, profile=profile)
    result = read(folder / "summary.json")
    steps = list(map(json.loads, (folder / "steps.jsonl").read_text().splitlines()))
    base = steps[FIRST]["begin_ns"]
    with zipfile.ZipFile(folder / "inference.zip") as z:
        requests = []
        for name in sorted(z.namelist()):
            if not name.endswith("/input.json"):
                continue
            q = json.loads(z.read(name))
            if q["kind"] != "command":
                continue
            p = json.loads(z.read(name.replace("/input.json", "/output.json")))
            a = p.get("program")
            require(
                q["instruction"] == SCRIPTS[case][q["version"] - 1]
                and q["previous"] in ["", *SCRIPTS[case][: q["version"] - 1]],
                "Unexpected text",
            )
            require(
                p["rgb_sha256"][0] == steps[q["step"]]["rgb_sha256"], "Unrelated image"
            )
            request = dict(
                seq=q["seq"],
                version=q["version"],
                step=q["step"],
                query=subset(q, QUERY),
                prompt=p["prompt"],
                prompt_sha256=digest(p["prompt"]),
                **subset(
                    p, ("rgb_sha256", "logits", "selected", "margin", "raw_top_id")
                ),
                visual_ns=[p["forward_start_ns"] - base, p["forward_end_ns"] - base],
                program=None,
            )
            if a:
                request["program"] = dict(
                    prompt=a["prompt"],
                    prompt_sha256=digest(a["prompt"]),
                    **subset(a, ("ids", "text", "stop_reason", "backend", "cache")),
                    first_ns=a["start_ns"] - base,
                    tokens_ns=[t - base for t in a["t_ns"]],
                    lines=[
                        dict(
                            **subset(line, ("token_end", "call")),
                            ready_ns=line["decoded_ns"] - base,
                        )
                        for line in a["lines"]
                    ],
                )
            requests.append(request)
    changes = [
        dict(
            **subset(c, ("version", "step", "committed", "turn_ms")),
            received_ns=c["received_ns"] - base,
            commit_step=c.get("commit_step"),
            turn_step=c.get("turn_step"),
            handover_ms=c.get("handover_ms"),
        )
        for c in result["changes"]
    ]
    controls = []
    for state in steps[FIRST:]:
        arm = state["arm"]
        controls.append(
            dict(
                start_ns=state["begin_ns"] - base,
                end_ns=state["end_ns"] - base,
                **subset(state, ("step", "version", "eef", "action", "grip")),
                **subset(arm, ("seq", "index")),
            )
        )
        request = next(r for r in requests if r["seq"] == arm["seq"])
        require(
            arm["call"] == request["program"]["lines"][arm["index"]]["call"],
            "Physical action lacks model call",
        )
    return dict(
        run=folder.name,
        **subset(
            result,
            (
                "case",
                "mode",
                "case_pass",
                "checks",
                "steps",
                "final_libero_success",
                "objects",
                "peak_mib",
                "stalls",
                "version_errors",
                "distinct_review_frames",
                "review_hz",
                "model_hz",
            ),
        ),
        camera_hz=result["cameras_hz"],
        control_hz=result["control_hz"],
        source_sha256=digest(
            json.dumps([meta["source"], meta["adapter_source"]], sort_keys=True)
        ),
        movie_sha256=hashlib.sha256((folder / "realtime.mp4").read_bytes()).hexdigest(),
        workers=[subset(w, WORKER) for w in replicas["workers"]],
        replay=check["replay"],
        hashes=[[s["state_sha256"], s["rgb_sha256"]] for s in steps],
        requests=requests,
        changes=changes,
        controls=controls,
    )


def validate_request(item, key):
    q = item["query"]
    text, choices = visual(q, key)
    scores = item["logits"]
    require(
        item["prompt"] == text
        and digest(text) == item["prompt_sha256"]
        and set(choices) == set(scores)
        and all(math.isfinite(v) for v in scores.values()),
        "Visual input or scores",
    )
    top, second = sorted(scores, key=scores.get, reverse=True)[:2]
    gap = scores[top] - scores[second]
    require(
        item["margin"] == gap
        and item["selected"] == (top if gap >= 1.5 else "0")
        and len(item["rgb_sha256"]) == 3
        and all(re.fullmatch("[0-9a-f]{64}", h) for h in item["rgb_sha256"]),
        "Visual choice or image hashes",
    )
    start, end = item["visual_ns"]
    require(start < end, "Visual clock")
    a = item["program"]
    if a is None:
        return
    ids = a["ids"]
    times = a["tokens_ns"]
    require(
        a["prompt"] == motion(q, item["selected"], key)
        and digest(a["prompt"]) == a["prompt_sha256"]
        and decode(ids) == a["text"]
        and len(times) == len(ids)
        and end <= a["first_ns"] <= times[0]
        and times == sorted(times),
        "Motion prompt, token text or clocks",
    )
    require(
        (a["stop_reason"] == "superseded" and ids[-1] != EOS)
        or (a["stop_reason"] == "callback" and ids[-1] == EOS),
        "Unexpected completion",
    )
    prev = 0
    for line in a["lines"]:
        i = line["token_end"]
        require(
            prev < i <= len(ids)
            and times[i - 1] == line["ready_ns"]
            and parse(decode(ids[prev:i]).strip()).data() == line["call"],
            "Motion call differs from emitted tokens",
        )
        prev = i
    require(prev == len(ids), "Unused motion tokens")


def audit_episode(r, profile):
    case = r["case"]
    require(
        case in SCRIPTS and len(r["workers"]) == profile.count(r["mode"]),
        "Case or worker count",
    )
    for w in r["workers"]:
        require(
            w["model"] == profile.name
            and w["weights_sha256"] == profile.sha256
            and w["hardware"] == "NVIDIA GeForce RTX 4090"
            and w["dtype"] == "torch.bfloat16"
            and len(w["resident_mib"]) == profile.shards
            and all(0 < n < 24576 for n in w["resident_mib"]),
            "Worker identity or placement",
        )
    require(
        r["case_pass"] == all(r["checks"].values())
        and r["checks"]["one_reset"]
        and r["checks"]["hardware"]
        and r["checks"]["experiment"],
        "Case checks",
    )
    steps = r["controls"]
    hashes = r["hashes"]
    require(
        len(hashes) == r["steps"] + 1
        and all(
            len(pair) == 2 and all(re.fullmatch("[0-9a-f]{64}", h) for h in pair)
            for pair in hashes
        ),
        "Missing physical states",
    )
    require(
        r["steps"] == len(steps) + FIRST - 1
        and r["replay"]
        == dict(
            steps=r["steps"], rendered=r["steps"] + 1, recomputed_controls=len(steps)
        ),
        "Incomplete replay",
    )
    sources = {}
    for item in r["requests"]:
        require(
            item["seq"] not in sources
            and 1 <= item["version"] <= len(SCRIPTS[case])
            and item["query"]["instruction"] == SCRIPTS[case][item["version"] - 1]
            and item["query"]["previous"]
            in ["", *SCRIPTS[case][: item["version"] - 1]],
            "Request identity",
        )
        validate_request(item, profile.key)
        require(
            FIRST - 1 <= item["step"] < len(hashes)
            and hashes[item["step"]][1] == item["rgb_sha256"][0],
            "Camera frame differs from request",
        )
        sources[item["seq"]] = item
    by_step = {}
    for i, row in enumerate(steps, FIRST):
        q = sources.get(row["seq"])
        require(
            row["step"] == i
            and q
            and q["version"] == row["version"]
            and q["program"]
            and 0 <= row["index"] < len(q["program"]["lines"]),
            "Control source",
        )
        call = q["program"]["lines"][row["index"]]
        require(
            call["ready_ns"] <= row["start_ns"] <= row["end_ns"]
            and call["call"]["op"] != "end"
            and (
                row["start_ns"] == 0
                if i == FIRST
                else row["start_ns"] >= by_step[i - 1]["end_ns"]
            ),
            "Control chronology",
        )
        require(
            len(row["action"]) == 7
            and all(abs(x) <= 1.000001 for x in row["action"])
            and len(row["eef"]) == 3
            and all(math.isfinite(x) for x in row["eef"])
            and row["action"][-1] == row["grip"],
            "Physical control",
        )
        by_step[i] = row
    require(
        [c["version"] for c in r["changes"]] == list(range(1, len(SCRIPTS[case]) + 1)),
        "Missing edits",
    )
    for c in r["changes"]:
        predictions = [q for q in sources.values() if q["version"] == c["version"]]
        require(
            all(
                c["received_ns"] <= q["visual_ns"][0] and c["step"] <= q["step"]
                for q in predictions
            ),
            "Inference preceded its instruction",
        )
        owned = [v for v in steps if v["version"] == c["version"]]
        require(bool(owned) == c["committed"], "Uncommitted version moved")
        if owned:
            require(
                owned[0]["step"] == c["commit_step"]
                and (owned[0]["start_ns"] - c["received_ns"]) / 1e6 == c["handover_ms"]
                and all(
                    row["version"] >= c["version"]
                    for row in steps[c["commit_step"] - FIRST :]
                ),
                "Handover or stale control",
            )
        if c["turn_ms"] is not None:
            row = by_step[c["turn_step"]]
            require(
                row["version"] == c["version"]
                and (row["end_ns"] - c["received_ns"]) / 1e6 == c["turn_ms"],
                "Turn clock",
            )
    gaps = ranks(
        (b["start_ns"] - a["start_ns"]) / 1e6 for a, b in zip(steps, steps[1:])
    )
    last = r["changes"][-1]
    if r["case_pass"]:
        require(
            not r["stalls"]
            and not r["version_errors"]
            and last["committed"]
            and r["objects"]["orange_juice_1" if case == "D08" else "milk_1"][
                "stable_in_basket"
            ],
            "Unverified outcome",
        )
    return dict(
        case=case,
        passed=r["case_pass"],
        requests=len(sources),
        steps=len(steps),
        tokens=sum(len(t["program"]["ids"]) for t in sources.values() if t["program"]),
        handover_ms=last["handover_ms"],
        turn_ms=last["turn_ms"],
        full_control_gaps_ms=gaps,
    )


def audit(data):
    profile = Profile(data["key"])
    episodes = data["episodes"]
    require(
        episodes
        and len({e["run"] for e in episodes}) == len(episodes)
        and data["codes"] == [0] * len(episodes[0]["workers"]),
        "Missing episodes or worker exit",
    )
    return [audit_episode(row, profile) for row in episodes]


def input_files(data, main, folder, *, batch=None, pixels=False):
    """Export or check RGB model inputs. Reuse existing 4B images by pixel digest."""
    records = {}
    for episode in data["episodes"]:
        for req in episode["requests"]:
            require(len(req["rgb_sha256"]) == 3, "Expected a scene and two crops")
            for i, key in enumerate(req["rgb_sha256"]):
                require(re.fullmatch("[0-9a-f]{64}", key), "Camera hash")
                records.setdefault(key, (episode["run"], req["seq"], i))
    result = {}
    for key, (run, seq, index) in records.items():
        shared = key in main
        filename = key + ".png"
        file = main[key] if shared else folder / filename
        if batch and not shared:
            require(re.fullmatch(r"[0-9]{2}-D[0-9]{2}", run), "Run name")
            with zipfile.ZipFile(batch / run / "inference.zip") as z:
                raw = z.read(
                    f"{seq:05d}/" + ("scene.png", "crop-1.png", "crop-2.png")[index]
                )
        else:
            raw = file.read_bytes()
        if batch or pixels:
            from tools.decisions import png
            from streamrua.evidence import pixels_sha

            frame = png(raw, (640, 480) if index == 0 else (128, 192))
            require(pixels_sha(frame) == key, "Incorrect model input " + filename)
        if batch and not shared:
            folder.mkdir(exist_ok=True)
            if file.exists():
                require(raw == file.read_bytes(), "Conflicting exported frame")
            else:
                with file.open("xb") as f:
                    f.write(raw)
        result[key] = dict(
            path="data/" + ("inputs/" if shared else "gpu-inputs/") + filename,
            sha256=hashlib.sha256(raw).hexdigest(),
        )
    return result


def main_inputs():
    folder = ROOT / "docs/data"
    return {
        key: folder / "inputs" / (key + ".png")
        for key in read(folder / "decisions.json")["images"]
    }


def simulate(episode, full):
    """Replay the exported seven-value commands from one fresh reset."""
    from streamrua.physics import World, SETTLE
    from streamrua.replay_profile import Series
    from streamrua.program import measure
    from streamrua.evidence import inputs, pixels_sha

    states = Series("Model trajectory")
    images = Series("Model inputs")
    require(SETTLE + 1 == FIRST, "Reset duration")
    requests = {}
    for req in episode["requests"]:
        requests.setdefault(req["step"], []).append(req)
    world = World(stream=True)
    rendered = 0
    try:
        for i, (state_hash, frame_hash) in enumerate(episode["hashes"]):
            if i:
                command = (
                    episode["controls"][i - FIRST]["action"]
                    if i >= FIRST
                    else [0.0] * 6 + [-1.0]
                )
                world.step(command)
            state = world.state()
            require(state["step"] == i, f"Physical step at {i}")
            states.append(state_hash, state["state_sha256"])
            if i == SETTLE:
                origin = {k: v["pos"] for k, v in state["objects"].items()}
            if i >= FIRST:
                states.append(episode["controls"][i - FIRST]["eef"], state["eef"])
            if full or i in requests or i == episode["steps"]:
                frame = world.camera()
                images.append(frame_hash, pixels_sha(frame))
                rendered += 1
                for req in requests.get(i, []):
                    boxes = world.candidates()
                    images.append(
                        req["rgb_sha256"],
                        [pixels_sha(im) for im in inputs(frame, boxes)],
                    )
                    require(
                        i >= SETTLE
                        and measure(state, boxes, origin)
                        == req["query"]["measurements"],
                        f"Measured inputs at {i}",
                    )
        states.verify()
        images.verify()
        require(
            state["libero_success"] == episode["final_libero_success"],
            "Final LIBERO predicate",
        )
    finally:
        world.close()
    return dict(
        steps=episode["steps"], rendered=rendered, queries=len(episode["requests"])
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", type=Path)
    p.add_argument("--batch", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--inputs", type=Path, help="Export missing PNG files next to the rollout JSON"
    )
    p.add_argument("--key", choices=("9b", "35b"))
    p.add_argument(
        "--physics",
        action="store_true",
        help="Replay the exported controls and compare states and model RGB",
    )
    p.add_argument(
        "--all-frames",
        action="store_true",
        help="Also rerender all intermediate frames",
    )
    args = p.parse_args()
    if args.verify:
        data = read(args.verify)
    else:
        if not (args.key and args.output and args.batch):
            p.error("Use --verify or specify --batch --key --output")
        profile = Profile(args.key)
        paths = sorted(
            f
            for f in args.batch.iterdir()
            if f.is_dir() and re.match(r"^\d\d-", f.name)
        )
        data = dict(
            key=args.key,
            codes=read(args.batch / "released.json")["codes"],
            episodes=[export_episode(f, profile) for f in paths],
        )
        audit(data)
        if args.inputs:
            data["images"] = input_files(
                data, main_inputs(), args.inputs, batch=args.batch
            )
        with args.output.open("x") as out:
            print(
                json.dumps(
                    data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ),
                file=out,
            )
    reports = audit(data)
    if "images" in data:
        folder = args.inputs or args.verify.parent / "gpu-inputs"
        require(
            data["images"]
            == input_files(
                data, main_inputs(), folder, pixels=args.physics or args.all_frames
            ),
            "Portable model inputs",
        )
    if args.physics or args.all_frames:
        for report, episode in zip(reports, data["episodes"], strict=True):
            report["replay"] = simulate(episode, args.all_frames)
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
