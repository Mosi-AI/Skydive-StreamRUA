"""Ground the silent monitor in the archived worker I/O and controller steps.

Export with RUNS_ROOT FRESH_DIRECTORY, or check a release with --verify docs/data.
The release gate needs only the standard library. The CLI additionally decodes
every image and repeats the two crops using the simulation environment's Pillow.
"""

from __future__ import annotations
import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import io
import gzip
import json
import math
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from streamrua.input_viewer import content, decision, FILES
from streamrua.model import MIN_MARGIN
from streamrua.program import measure, parse
from tools import prompts
from tools.check_pairs import FIRST, require
from tools.inside.pacing import pacing
from tools.origin import decode

DATA = ROOT / "docs/data"
NAMES = ("D02", "D05", "D08")

# SHA-256 of the ordered content(input, output) records in each inference.zip.
# The public controller trace logs the selected digit and margin, but not the
# entire review score vector, unconstrained token, or tokenizer counts.
ARCHIVED_IO = {
    "D02": "db240a9047b4b75f6074d1e2394c556bf6c1f60b22e906dccfff5da028fba390",
    "D05": "2e4873130bf03c30a9f57190ef0d3a99f642c09e8e9c76473caf321b8d11b908",
    "D08": "3ecd4ec39360e292fc46b6f18e7fead1fba530e32e7e106dd6cca0f488caabbb",
}


def worker_digest(records):
    raw = json.dumps(
        records,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return sha256(raw.encode()).hexdigest()


def write(result, dst):
    result["pacing"] = pacing(result["episodes"]["D02"]["frames"])
    text = json.dumps(
        result, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    with (dst / "four.json").open("x", encoding="utf8") as f:
        f.write(text + "\n")
    with (dst / "four.js").open("x", encoding="utf8") as f:
        f.write("window.FOUR=" + text + ";\n")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def make_step(step, t, line):
    return [
        step["step"],
        t,
        step["version"],
        step["eef"],
        step.get("waypoint"),
        step.get("action"),
        line,
        step["phase"],
        step["gripper_qpos"],
    ]


def read_trace(name, episode, root):
    raw = (root / "traces" / (name + ".json.gz")).read_bytes()
    require(sha256(raw).hexdigest() == episode["trace_sha256"], f"{name} trace hash")
    trace = json.loads(gzip.decompress(raw))
    require(trace["label"] == name and trace["run"] == episode["run"], f"{name} run")
    return trace


def assistance(decisions, root=DATA):
    """Compare *emitted* G lines to their own inputs, including unused lines.

    Matching numbers establish what information was supplied. They cannot
    establish a causal explanation of the model's internal computation.
    """
    programs = xy = z = 0
    disposition = Counter()
    for name, episode in decisions["episodes"].items():
        trace = read_trace(name, episode, root)
        steps = trace["steps"]
        base = {k: o["pos"] for k, o in steps[FIRST - 1]["objects"].items()}
        for c in episode["commands"]:
            p = c.get("program")
            if not p:
                continue
            programs += 1
            boxes = trace["snapshot_boxes"][str(c["step"])]
            scene = measure(steps[c["step"]], boxes, base)
            require(
                c["measurements"] == scene
                and c["proposals"] == boxes
                and prompts.motion(c, c["selected"]) == p["prompt"],
                f"{name} motion input differs from the simulator",
            )
            system, user = p["prompt"].split("<|im_start|>user\n")
            calibration = system.split("Calibration: ")[1].splitlines()[0]
            heights = {int(h) for h in re.findall(r"[0-9]+", calibration)}
            locations = {
                tuple(map(int, pair))
                for pair in re.findall(r" XY = (-?[0-9]+) (-?[0-9]+)\n", user)
            }
            require(len(heights) == 6 and len(locations) == 3, "Prompt measurements")
            for text, line in zip(p["text"].splitlines(), p["lines"], strict=True):
                call = parse(text)
                require(
                    text == line["text"] and call.data() == line["call"],
                    "Motion output",
                )
                if call.op == "goto":
                    a, b, h = call.xyz_mm
                    xy += (a, b) in locations
                    z += h in heights
                    disposition[line["disposition"]] += 1
    total = disposition.total()
    require(xy == z == total and total > 0, "G coordinates differ from assisted inputs")
    return dict(
        programs=programs,
        emitted=total,
        xy_in_user=xy,
        z_in_system=z,
        disposition=dict(disposition),
    )


def check_pixels(paths, requests):
    """Decode independently of the file checksums, then reproduce each crop."""
    from PIL import Image
    from streamrua.evidence import inputs, pixels_sha

    for key, path in paths.items():
        fmt = "PNG" if path.suffix == ".png" else "WEBP"
        with Image.open(path, formats=[fmt]) as im:
            require(
                im.mode == "RGB" and im.n_frames == 1 and pixels_sha(im) == key,
                f"RGB mismatch {key}",
            )
    for q in requests:
        proposals = [{"crop_xyxy": box} for box in q["boxes"]]
        with Image.open(paths[q["pixels"][0]]) as scene:
            require(
                scene.size == (640, 480)
                and list(map(pixels_sha, inputs(scene, proposals))) == q["pixels"],
                f"Crop mismatch for request {q['seq']}",
            )


def check_images(images, existing, requests, root, pixels):
    expected = {key for q in requests for key in q["pixels"]}
    require(expected == set(images), "Model image coverage")
    paths = {}
    for key, meta in images.items():
        require(re.fullmatch("[0-9a-f]{64}", key), "Unexpected RGB key")
        rel = "inputs/" + key + ".png" if key in existing else "review/" + key + ".webp"
        path = root / rel
        require(
            meta == dict(path="data/" + rel, sha256=digest(path)),
            f"Wrong encoded image {key}",
        )
        paths[key] = path
    require(
        set((root / "review").iterdir())
        == {p for p in paths.values() if p.suffix == ".webp"},
        "Unused review image",
    )
    if pixels:
        check_pixels(paths, requests)


def check_visual(q, event, turn, trace):
    step = event["input_step"]
    row = trace["steps"][step]
    boxes = trace["snapshot_boxes"][str(step)]
    observing = event["kind"] == "observe"
    held = next(
        (i for i, b in enumerate(boxes, 1) if row["contacts"][b["body"]]["grasp"]), None
    )
    prompt, choices = prompts.visual(q)
    require(
        q["instruction"] == turn["text"]
        and q["step"] == row["step"] == step
        and q["pixels"][0] == row["rgb_sha256"]
        and q["boxes"] == [b["crop_xyxy"] for b in boxes]
        and q["held"] == (None if observing else held)
        and q["grip_check"] is (observing and bool(held))
        and q["vision"] == prompt
        and q["choices"] == choices,
        f"Wrong visual input {q['seq']}",
    )
    scores = q["scores"]
    require(
        set(scores) == set(choices) and all(map(math.isfinite, scores.values())),
        "Visual scores",
    )
    first, second, *_ = sorted(scores, key=scores.get, reverse=True)
    margin = scores[first] - scores[second]
    require(
        q["allowed"] == first
        and q["threshold"] == MIN_MARGIN
        and q["margin"] == event["margin"] == margin
        and q["selected"]
        == event["selected"]
        == (first if margin >= MIN_MARGIN else "0"),
        f"Wrong visual output {q['seq']}",
    )


def review_outcomes(requests, trace):
    """A low-margin abstention is neither confirmation nor disagreement."""
    outcomes = Counter(match=0, unconfirmed=0, conflict=0)
    goals = {
        e["version"]: e["intent"] for e in trace["events"] if e["event"] == "handover"
    }
    for q in requests:
        review = q.get("review")
        if review is None:
            continue
        step = q["step"]
        boxes = trace["snapshot_boxes"][str(step)]
        row = trace["steps"][step]
        held = next((k for k, c in row["contacts"].items() if c["grasp"]), None)
        target = (
            boxes[int(q["selected"]) - 1]["body"]
            if q["selected"] in ("1", "2")
            else None
        )
        expected = held or goals[q["version"]]["target"]
        conflict = bool(
            (target and target != expected)
            or (held and row["target"] and held != row["target"])
        )
        require(
            review["held"] == held
            and review["choice"]["target"] == target
            and review["expected"]["target"] == expected
            and review["conflict"] is conflict,
            f"Review verdict {q['seq']}",
        )
        outcomes["conflict" if conflict else "match" if target else "unconfirmed"] += 1
    return outcomes


def check_requests(name, trace, requests, episode, tokens, ms):
    events = trace["events"]
    by_key = {(e.get("seq"), e["event"]): e for e in events}
    returns = sorted(
        (e for e in events if e["event"] == "worker_return"), key=lambda e: e["seq"]
    )
    turns = {e["version"]: e for e in events if e["event"] == "command"}
    commands = {c["seq"]: c for c in episode["commands"]}
    io_records = []
    require(len(returns) == len(requests), f"{name} request coverage")
    for q, e in zip(requests, returns, strict=True):
        k, v = e["seq"], e["version"]
        assign = by_key[k, "assigned"]
        require(
            all(q[f] == e[f] == assign[f] for f in ("seq", "worker", "kind", "version"))
            and e["input_step"] == assign["input_step"]
            and 0 <= q["worker"] < 4
            and (q["worker"] < 2) == (q["kind"] == "observe")
            and assign["assigned_ns"]
            <= e["forward_start_ns"]
            < e["forward_end_ns"]
            <= e["returned_ns"],
            f"{name} worker assignment {k}",
        )
        check_visual(q, e, turns[v], trace)
        verdict = decision(events, k)
        require(len(verdict) == 1, f"{name} missing disposition {k}")
        extra = dict(
            **verdict,
            start=ms(assign["assigned_ns"]),
            seen=ms(e["forward_start_ns"]),
            answer=ms(e["forward_end_ns"]),
            returned=ms(e["returned_ns"]),
            motionStart=None,
            firstLine=None,
            discarded=ms(by_key[k, "discard"]["at_ns"])
            if "discard" in verdict
            else None,
        )
        if q["kind"] == "command":
            c = commands.pop(k)
            p = c["program"]
            first = next(
                a for a in events if a["event"] == "arm_call" and a["seq"] == k
            )
            start = e["forward_end_ns"] + p["start_delay_ns"]
            require(
                q["vision"] == c["prompt"]
                and q["pixels"] == c["rgb_sha256"]
                and q["previous"]
                == c["previous"]
                == turns.get(turns[v]["active"], {}).get("text", "")
                and q["scores"] == c["logits"]
                and q["selected"] == c["selected"]
                and q["motion"] == p["prompt"]
                and q["prompt_tokens"] == p["prompt_tokens"]
                and q["ids"] == tokens[episode["run"], k]
                and q["text"] == p["text"] == decode(q["ids"])
                and start <= first["decoded_ns"] <= e["returned_ns"]
                and verdict.get("first") == c["commit_step"]
                and verdict.get("discard") == c["reason"],
                f"{name} command or handover {k}",
            )
            extra.update(
                received=ms(turns[v]["received_ns"]),
                motionStart=ms(start),
                firstLine=ms(first["decoded_ns"]),
            )
        else:
            require(
                ("review" in verdict or "discard" in verdict)
                and q["previous"] == ""
                and q["motion"] is None
                and q["text"] is None
                and q["ids"] == [],
                f"{name} observation became a command {k}",
            )
        require(
            all(q.get(key) == val and key in q for key, val in extra.items()),
            f"{name} review, decision or time {k}",
        )
        io_records.append({key: val for key, val in q.items() if key not in extra})
    require(
        not commands and worker_digest(io_records) == ARCHIVED_IO[name],
        f"{name} differs from the archived worker inputs or outputs",
    )


def monitor_frames(requests, trace, ms):
    """Recover the visible worker, active version, latest edit and physical row."""
    events, steps = trace["events"], trace["steps"]
    (closed,) = (e for e in events if e["event"] == "closed")
    require(closed["status"] == "complete", "Incomplete recording")
    times = [ms(r["begin_ns"]) for r in steps]
    ticks = {0, ms(closed["at_ns"]), *times[FIRST:]}
    calls = {(e["seq"], e["index"]): e for e in events if e["event"] == "arm_call"}
    controls = []
    for row in steps[FIRST:]:
        arm = row["arm"]
        call = calls[arm["seq"], arm["index"]]
        require(
            call["at_ns"] <= row["begin_ns"]
            and call["call"] == arm["call"]
            and call["version"] == row["version"],
            "Wrong control source",
        )
        controls.append(make_step(row, times[row["step"]], call["text"]))
    lanes = [[q for q in requests if q["worker"] == w] for w in range(4)]
    commands = [q for q in requests if q["kind"] == "command"]
    for q in commands:
        ticks.update(
            q[key] for key in ("received", "seen", "answer", "motionStart", "firstLine")
        )

    def visible(w, t):
        lane = lanes[w]
        # Keep the last completed review on screen while the next one runs.
        for field in ("returned", "seen") if w < 2 else ("start",):
            for q in reversed(lane):
                if q[field] <= t:
                    return q["seq"]
        return 0

    frames = []
    for t in sorted(ticks):
        step = max(FIRST - 1, bisect_right(times, t) - 1)
        latest = max(q["version"] for q in commands if q["received"] <= t)
        frames.append(
            [
                t,
                step,
                steps[step]["version"],
                latest,
                *(visible(w, t) for w in range(4)),
            ]
        )
    return frames, controls


def audit_four(data, decisions=None, *, root=DATA, playback=None, pixels=False):
    """Audit the silent monitor with only released records. No checkpoint needed."""
    if decisions is None:
        decisions = read(root / "decisions.json")
    if playback is None:
        playback = read(root / "playback.json")
    tokens = {
        (p["run"], p["seq"]): p["saved_ids"]
        for p in read(root / "stock.json")["pairs"]
        if "saved_ids" in p
    }
    require(
        data["model"] == "Fast-RUA-4B-SFT" and set(data["episodes"]) == set(NAMES),
        "Four-worker episodes",
    )
    all_requests, movies = [], {}
    outcomes = Counter()
    for name in NAMES:
        episode = decisions["episodes"][name]
        trace = read_trace(name, episode, root)
        show = data["episodes"][name]
        require(
            trace["run"] == show["run"] and trace["metadata"]["mode"] == "stream-4",
            f"{name} source",
        )
        start = next(
            e["received_ns"] for e in trace["events"] if e["event"] == "command"
        )

        def ms(stamp, origin=start):
            return round((stamp - origin) / 1e6)

        requests = show["requests"]
        check_requests(name, trace, requests, episode, tokens, ms)
        outcomes.update(review_outcomes(requests, trace))
        frames, steps = monitor_frames(requests, trace, ms)
        require(steps == show["steps"], f"{name} control steps")
        require(frames == show["frames"], f"{name} monitor frames")
        all_requests.extend(requests)
        movies["four-" + name] = [row[0] for row in frames]
    require(
        data["pacing"] == pacing(data["episodes"]["D02"]["frames"]),
        "Decision cue timing",
    )
    movies["decisions"] = data["pacing"]["times"]
    for key, times in movies.items():
        require(
            playback["movies"][key]
            == dict(
                frames=len(times), last_pts_ms=times[-1], size=[1920, 1080], audio=None
            ),
            f"{key} playback",
        )
    check_images(data["images"], decisions["images"], all_requests, root, pixels)
    return dict(
        requests=len(all_requests),
        commands=sum(q["kind"] == "command" for q in all_requests),
        handovers=sum("first" in q for q in all_requests),
        reviews=outcomes.total(),
        review_outcomes=dict(outcomes),
        discarded=sum("discard" in q for q in all_requests),
        images=len(data["images"]),
        frames={k: len(v) for k, v in movies.items()},
        cues=len(data["pacing"]["cues"]),
        assistance=assistance(decisions, root),
    )


def export(base, dst):
    from tools.inside.four import Take
    from PIL import Image
    from tools.traces import load, TRACE_DIR

    existing = read(DATA / "decisions.json")["images"]
    selection = read(DATA / "selection.json")
    result = dict(model="Fast-RUA-4B-SFT", episodes={}, images={})
    images = result["images"]
    (dst / "review").mkdir(parents=True, exist_ok=False)
    for name in NAMES:
        root = base / selection[name]
        take = Take(root)
        trace = load(name, TRACE_DIR)
        require(take.case == name and trace["run"] == root.name, "Frozen recording")
        items = []
        records = []
        with zipfile.ZipFile(root / "inference.zip") as archive:
            for row in sorted(sum(take.sides, []), key=lambda x: x["req"]["seq"]):
                req, out = row["req"], row["out"]
                k = req["seq"]
                records.append(content(req, out))
                verdict = decision(take.events, k)
                request = dict(
                    **records[-1],
                    **{key: val for key, val in verdict.items() if key != "review"},
                    **{
                        field: row[field]
                        for field in (
                            "start",
                            "seen",
                            "answer",
                            "returned",
                            "received",
                        )
                        if field in row
                    },
                    motionStart=row.get("motion"),
                    firstLine=row.get("first"),
                    discarded=row.get("discard"),
                )
                if "review" in verdict:
                    request["review"] = verdict["review"]
                items.append(request)
                for image_id, part in zip(request["pixels"], FILES, strict=True):
                    if image_id in images:
                        continue
                    if image_id in existing:
                        item = existing[image_id]
                        images[image_id] = dict(
                            path=item["path"], sha256=item["sha256"]
                        )
                        continue
                    path = dst / "review" / (image_id + ".webp")
                    data = archive.read(f"{k:05}/" + part)
                    pic = Image.open(io.BytesIO(data))
                    pic.save(path, format="WEBP", lossless=True, method=3)
                    with Image.open(path) as frame:
                        require(
                            sha256(frame.tobytes()).hexdigest() == image_id,
                            "Review RGB",
                        )
                    images[image_id] = dict(
                        path="data/review/" + path.name, sha256=digest(path)
                    )
        require(worker_digest(records) == ARCHIVED_IO[name], f"{name} archived I/O")
        frames = []
        for t in take.ticks:
            step, owner, latest = take.sample(t)
            views = [
                r["req"]["seq"] if (r := take.shown(w, t)) else 0 for w in range(4)
            ]
            frames.append([t, step, owner, latest, *views])
        steps = [
            make_step(r, take.rows_ms[r["step"]], take.phases[r["step"]])
            for r in trace["steps"][13:]
        ]
        result["episodes"][name] = dict(
            run=root.name, requests=items, frames=frames, steps=steps
        )
        print(name, len(items), len(frames), len(steps), len(images), flush=True)
    write(result, dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="?")
    parser.add_argument("destination", type=Path, nargs="?")
    parser.add_argument("--verify", type=Path, metavar="DATA")
    args = parser.parse_args()
    if args.verify:
        if args.runs or args.destination:
            parser.error("--verify takes only a data directory")
        payload = read(args.verify / "four.json")
        raw = (args.verify / "four.js").read_text(encoding="utf8").strip()
        require(
            raw.startswith("window.FOUR=")
            and raw.endswith(";")
            and json.loads(raw.removeprefix("window.FOUR=")[:-1]) == payload,
            "Different browser data",
        )
        print(json.dumps(audit_four(payload, root=args.verify, pixels=True), indent=2))
    elif args.runs and args.destination:
        export(args.runs, args.destination)
    else:
        parser.error("Provide RUNS_ROOT FRESH_DIRECTORY or --verify docs/data")
