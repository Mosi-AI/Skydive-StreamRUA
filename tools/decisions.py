"""Export command evidence from the exact scripted traces or verify it on a CPU.

    ./run.sh decisions RUNS_ROOT FRESH_OUTPUT
    ./run.sh decisions --verify docs/data
    ./run.sh decisions --verify docs/data --case D05 --version 2 --step 130
    ./run.sh decisions --verify docs/data --case story --version 3
    ./run.sh decisions --verify docs/data --checkpoint MODEL_DIRECTORY

Episode timestamps use the first active control as zero. The pre-start command can
have negative timestamps. Per-line decode and receive times start at the beginning
of motion generation. Verification checks recorded evidence without running a model.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamrua.audit import ownership, records
from streamrua.evidence import encode, inputs, pixels_sha
from streamrua.model import MIN_MARGIN, TOKENS, prompt_for
from streamrua.motion import Intent, decode, held_object
from streamrua.physics import CARTONS, HEIGHT, SETTLE, WIDTH
from streamrua.program import measure, motion_goal
from streamrua.program import prompt as motion_prompt
from streamrua.replay import arm_streams, inspect_inferences, require
from streamrua.scenarios import stimuli
from tools.traces import REPLAYS, TRACE_DIR, collect, load

WEIGHT = json.loads((ROOT / "requirements/weights.json").read_text())[
    "model.safetensors"
]
NAMES = ("scene.png", "crop-1.png", "crop-2.png")
FIELDS = (
    "prompt",
    "tools",
    "logits",
    "raw_top_id",
    "raw_top_text",
    "constrained_token",
    "min_margin",
    "token_count",
    "token_ids",
    "image_grid_thw",
)
RETRY = {"expired", "changed_precondition"}
REASONS = RETRY | {
    "stale_version",
    "duplicate",
    "closing",
    "superseded_before_commit",
    "coalesced",
    "dropped_before_forward",
}


def ms(ns):
    return None if ns is None else round(ns / 1e6, 3)


def check_script(trace):
    commands = [e for e in trace["events"] if e["event"] == "command"]
    label = trace["label"]
    case = "D10" if label.startswith("D10-") else label
    require(label in REPLAYS and case == trace["metadata"]["case"], "Unapproved case")
    expected = stimuli(case)[0]
    require(len(commands) == len(expected), "Incomplete input sequence")
    for i, (cmd, item) in enumerate(zip(commands, expected, strict=True), 1):
        if "text" in item:
            allowed = ("script", item["text"], "text")
        elif item.get("control") == "pause":
            allowed = ("control", "Pause", "pause")
        else:
            require(item.get("audio_fixture") == "zh-correction-01", "Unreviewed audio")
            allowed = ("asr", "还是橙汁不对改拿牛奶放进篮子", "text")
        require(
            cmd["version"] == i
            and (cmd["source"], cmd["text"], cmd["control"]) == allowed,
            "Unapproved command",
        )
    return commands


def command_rows(trace):
    """Follow request order, including same-version retries and bypass controls."""
    steps, events = trace["steps"], trace["events"]
    commands = check_script(trace)
    require(not ownership(steps, events), "Invalid action ownership")
    hands = {}
    jobs = {}
    previous = ""
    for e in events:
        if e["event"] == "handover":
            hands[e["version"], e["seq"]] = e
            if e["intent"]["tool"] not in ("pause", "ask", "resume"):
                previous = commands[e["version"] - 1]["text"]
        elif e.get("kind") == "command" and e["event"] not in ("arm_call", "arm_end"):
            seq = e["seq"]
            if e["event"] == "queued":
                require(seq not in jobs, "Duplicate sequence")
                jobs[seq] = {"previous": previous}
            require(
                seq in jobs and e["event"] not in jobs[seq],
                "Inconsistent command events",
            )
            jobs[seq][e["event"]] = e
    for cmd in commands:
        version = cmd["version"]
        control = cmd["control"] == "pause"
        attempts = [j for j in jobs.values() if j["queued"]["version"] == version]
        require(control == (not attempts), "Unexpected inference count")
        prior = None
        for number, job in enumerate(attempts or [{}], 1):
            q = job.get("queued", {})
            seq = q.get("seq")
            step = q.get("input_step", cmd["step"])
            row = steps[step]
            hand = hands.get((version, seq))
            response = job.get("worker_return")
            stop = next(
                (
                    job[k]
                    for k in ("discard", "coalesced", "dropped_before_forward")
                    if k in job
                ),
                None,
            )
            reason = stop.get("reason", stop["event"]) if stop else None
            require(
                bool(hand) != bool(stop) and (hand or reason in REASONS),
                "Unresolved command",
            )
            if prior:
                require(
                    prior.get("reason") in RETRY
                    and prior["at_ns"] <= q["queued_ns"]
                    and step >= cmd["step"],
                    "Unjustified retry",
                )
            else:
                require(step == cmd["step"], "Wrong request frame")
            prior = stop
            commit_step = hand["step"] + 1 if hand else None
            commit = steps[commit_step]["begin_ns"] if hand else None
            request = cmd["received_ns"]
            result = {
                "version": version,
                "seq": seq,
                "attempt": number,
                "source": cmd["source"],
                "kind": "control" if control else "model" if response else "dropped",
                "instruction": cmd["text"],
                "request_step": cmd["step"],
                "step": step,
                "state_sha256": row["state_sha256"],
                "request_ms": ms(request),
                "accepted": bool(hand),
                "intent": hand["intent"] if hand else None,
                "commit_step": commit_step,
                "commit_ms": ms(commit),
                "request_to_commit_ms": ms(commit - request) if hand else None,
                "reason": reason,
                "discard_ms": ms(stop["at_ns"]) if stop else None,
                "candidate_intent": None,
                "previous": None,
                "held": None,
                "paused": None,
                "proposals": [],
                "rgb_sha256": [],
                "selected": None,
                "margin": None,
                "forward_start_ms": None,
                "forward_end_ms": None,
                "forward_ms": None,
                "returned_ms": None,
                "request_to_return_ms": None,
                "receipt_ms": None,
                **dict.fromkeys(FIELDS),
            }
            if control:
                require(
                    hand and hand["intent"] == Intent("pause").data(),
                    "Unapproved bypass",
                )
            elif response:
                require(
                    response["input_step"] == step and response["version"] == version,
                    "Worker returned for the wrong request",
                )
                proposals = trace["snapshot_boxes"][str(step)]
                require(
                    len(proposals) == 2
                    and {p["body"] for p in proposals} == set(CARTONS),
                    "Invalid proposals",
                )
                held = held_object(row)
                index = next(
                    (i for i, p in enumerate(proposals, 1) if p["body"] == held), None
                )
                candidate = decode(response["selected"], proposals, held).data()
                require(
                    not hand or candidate == hand["intent"],
                    "Selection differs from action",
                )
                start, end = response["forward_start_ns"], response["forward_end_ns"]
                returned = response["returned_ns"]
                receipt = job.get("receipt", {}).get("received_ns")
                require(
                    request <= start < end <= returned
                    and (receipt is None or returned <= receipt),
                    "Invalid clocks",
                )
                result.update(
                    previous=job["previous"],
                    held=index,
                    paused=cmd["phase"] == "paused",
                    proposals=proposals,
                    selected=response["selected"],
                    margin=response["margin"],
                    candidate_intent=candidate,
                    forward_start_ms=ms(start),
                    forward_end_ms=ms(end),
                    forward_ms=ms(end - start),
                    returned_ms=ms(returned),
                    request_to_return_ms=ms(returned - request),
                    receipt_ms=ms(receipt),
                )
            else:
                require(
                    reason in ("coalesced", "dropped_before_forward"),
                    "Missing model reply",
                )
            yield result


def scores(row, reply):
    """Reconstruct the complete pinned chat template. Never export extra reply fields."""
    prompt, tools = prompt_for(row)
    prefix = "<|im_start|>user\n" + "".join(
        label + "<|vision_start|><|image_pad|><|vision_end|>"
        for label in ("场景全图", "候选1", "候选2")
    )
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    require(
        reply["prompt"] == prefix + prompt + suffix and reply["tools"] == tools,
        "Prompt or tool mismatch",
    )
    logits = reply["logits"]
    require(
        set(logits) == set(tools)
        and all(type(x) in (int, float) and math.isfinite(x) for x in logits.values()),
        "Invalid logits",
    )
    order = sorted(tools, key=logits.get, reverse=True)
    margin = logits[order[0]] - logits[order[1]]
    require(
        reply["min_margin"] == MIN_MARGIN
        and margin == reply["margin"] == row["margin"]
        and reply["constrained_token"] == order[0]
        and reply["selected"]
        == row["selected"]
        == (order[0] if margin >= MIN_MARGIN else "0"),
        "Decoder mismatch",
    )
    # Only reviewed single-digit raw tokens may be published automatically.
    raw = reply["raw_top_text"]
    require(
        isinstance(raw, str)
        and re.fullmatch("[0-9]", raw)
        and reply["raw_top_id"] == 15 + int(raw)
        and (raw not in logits or logits[raw] == logits[order[0]]),
        "Unreviewed raw token",
    )
    require(
        reply["token_ids"] == {t: 15 + int(t) for t in TOKENS}
        and type(reply["token_count"]) is int
        and reply["token_count"] > 0
        and reply["image_grid_thw"] == [[1, 30, 40], [1, 20, 14], [1, 20, 14]],
        "Wrong input encoding",
    )
    return {k: reply[k] for k in FIELDS}


def png(raw, size):
    """Pass through only RGB pixels in plain PNG containers with no ancillary data."""
    offset = 8
    while offset < len(raw):
        kind = raw[offset + 4 : offset + 8]
        require(kind in (b"IHDR", b"IDAT", b"IEND"), "Unexpected PNG metadata")
        offset += 12 + int.from_bytes(raw[offset : offset + 4], "big")
        if kind == b"IEND":
            break
    require(offset == len(raw) and raw[-8:-4] == b"IEND", "Invalid PNG length")
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as im:
        require(im.mode == "RGB" and im.size == size, "Unexpected frame format")
        return im.copy()


def image_set(row, blobs, expected, scene_hash, store):
    sizes = ((WIDTH, HEIGHT), (128, 192), (128, 192))
    frames = [png(b, size) for b, size in zip(blobs, sizes, strict=True)]
    digests = list(map(pixels_sha, frames))
    require(digests == expected and digests[0] == scene_hash, "Image digest mismatch")
    require(
        digests == list(map(pixels_sha, inputs(frames[0], row["proposals"]))),
        "Crop mismatch",
    )
    for key, raw, size in zip(digests, blobs, sizes, strict=True):
        store.setdefault(key, (raw, size))
    return digests


def archive(root, trace, selection):
    """The selection disambiguates repeated comparison slot names across batches."""
    label = trace["label"]
    folder = (root / selection.get(label, trace["run"])).resolve()
    require(
        root.resolve() in folder.parents and folder.name == trace["run"],
        "Wrong source directory",
    )
    required = (
        "inference.zip",
        "events.jsonl",
        "steps.jsonl",
        "metadata.json",
        "task.bddl",
        "replicas.json",
    )
    require(
        all((folder / k).is_file() and not (folder / k).is_symlink() for k in required),
        "Missing or linked evidence",
    )
    require(
        collect(folder, label) == trace, "Source does not reproduce the bundled trace"
    )
    events = records(folder / "events.jsonl")
    inspect_inferences(
        folder,
        records(folder / "steps.jsonl"),
        [e for e in events if e.get("kind", "command") == "command"],
    )
    return folder / "inference.zip"


def private_reader(z, row):
    base = f"{row['seq']:05}/"
    query = json.loads(z.read(base + "input.json"))
    require(
        all(
            query[k] == row[k]
            for k in (
                "version",
                "seq",
                "step",
                "instruction",
                "previous",
                "held",
                "paused",
                "state_sha256",
                "proposals",
            )
        )
        and query["kind"] == "command"
        and not query["grip_check"],
        "Request differs from trace",
    )
    reply = json.loads(z.read(base + "output.json"))
    if "measurements" in row:
        require(query["measurements"] == row["measurements"], "Wrong measurements")
    if "program" in reply:
        code = reply["program"]
        require(not code["error"], "Review malformed motion output before export")
        # Keep only relative decoder timings. Never copy device or fallback text.
        reply["program"] = {
            "prompt": code["prompt"],
            "text": code["text"],
            "prompt_tokens": code["prompt_tokens"],
            "tokens": len(code["ids"]),
            "backend": code["backend"],
            "start_delay_ns": code["start_ns"] - reply["forward_end_ns"],
            "generation_ns": code["end_ns"] - code["start_ns"],
        }
    return reply, [z.read(base + name) for name in NAMES]


def arm_usage(trace, rows):
    """Associate OSC steps with the exact received call, including across a resume."""
    steps, events = trace["steps"], trace["events"]
    home = {k: v["pos"] for k, v in steps[SETTLE]["objects"].items()}
    moves = {}
    for row in rows:
        if row["kind"] == "model":
            row["measurements"] = measure(steps[row["step"]], row["proposals"], home)
            if motion_goal(row, row["selected"]):
                moves[row["seq"]] = row
    streams = arm_streams(events)
    ends = [e for e in events if e["event"] == "arm_end"]
    require(
        set(moves) == set(streams) == {e["seq"] for e in ends}
        and len(ends) == len(moves),
        "Missing or unexpected program stream",
    )
    for e in events:
        if e["event"] in ("arm_call", "arm_end"):
            row = moves[e["seq"]]
            require(
                e["kind"] == "command"
                and e["version"] == row["version"]
                and e["input_step"] == row["step"],
                "Arm call from another command",
            )
    used = defaultdict(list)
    hands = {r["commit_step"]: r for r in rows if r["accepted"]}
    owner, running = None, False
    for step in steps[SETTLE + 1 :]:
        number = step["step"]
        if number in hands:
            row = hands[number]
            tool = row["intent"]["tool"]
            running = tool not in ("pause", "ask")
            if tool == "resume":
                require(owner is not None, "No arm stream to resume")
                row["resumed_version"] = owner["version"]
            elif running:
                if owner:
                    owner["replaced_by"] = {"version": row["version"], "step": number}
                owner, index = row, -1
                grip, waypoint = (1 if row["held"] else -1), None
        source = step["arm"]
        if step["phase"] in ("paused", "clarifying", "boundary"):
            require(source is None, "Paused step has a motion source")
            continue
        require(
            running and owner and source and source["seq"] == owner["seq"],
            "Unapproved or obsolete arm source",
        )
        seq, n = source["seq"], source["index"]
        lines = streams[seq].lines
        require(0 <= n < len(lines) and n in (index, index + 1), "Arm line order")
        index = n
        line = lines[n]
        call = line["call"]
        require(
            source["call"] == call
            and call["op"] != "end"
            and line["at_ns"] <= step["begin_ns"],
            "Control precedes or differs from the received line",
        )
        if call["op"] == "goto":
            waypoint = [v / 1000 for v in call["xyz_mm"]]
        else:
            grip = 1 if call["op"] == "close" else -1
        require(
            step["waypoint"] == waypoint and step["grip"] == grip,
            "Control differs from generated waypoint or grip",
        )
        used[seq, n].append(number)
    return streams, used


def arm_program(trace, row, reply, streams, used):
    """Reconstruct fields from public trace events, preserving exact generated text."""
    seq = row["seq"]
    code = reply.get("program")
    if seq not in streams:
        require(code is None, "Unexpected arm program for non-motion request")
        return None
    require(isinstance(code, dict), "Missing arm program")
    events = {e["event"]: e for e in trace["events"] if e.get("seq") == seq}
    lines = streams[seq].lines
    first, last = lines[0], lines[-1]
    worker, end = events["worker_return"], events["arm_end"]
    prompt = (
        "".join(
            f"<|im_start|>{turn['role']}\n{turn['content']}<|im_end|>\n"
            for turn in motion_prompt(row, row["selected"])
        )
        + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    require(code["prompt"] == prompt, "Unapproved arm prompt")
    text = code["text"]
    require(
        isinstance(text, str)
        and len(text) <= 2048
        and re.fullmatch(r"[GCOE0-9 \n\-]+", text)
        and [s.strip() for s in text.splitlines() if s.strip()]
        == [line["text"] for line in lines]
        and first["call"]["op"] == "goto"
        and (
            last["call"]["op"] == "end"
            or (
                not row["accepted"]
                and len(lines) == 1
                and end.get("superseded") is True
                and first["requested"] > first["version"]
            )
        )
        and end["error"] is None,
        "Unapproved arm text",
    )
    require(
        type(code["prompt_tokens"]) is int
        and code["prompt_tokens"] > 0
        and code["tokens"] == end["tokens"] == last["token_end"]
        and code["backend"] == end["backend"]
        and end["backend"] in ("cuda_graph", "eager", "static", "prefill"),
        "Invalid arm decoder record",
    )
    start = worker["forward_end_ns"] + code["start_delay_ns"]
    finish = start + code["generation_ns"]
    require(
        type(start) is int
        and type(finish) is int
        and worker["forward_end_ns"] <= start <= first["decoded_ns"]
        and first["decoded_ns"] <= worker["returned_ns"] <= first["at_ns"]
        and last["decoded_ns"] <= finish <= end["at_ns"]
        and last["at_ns"] <= end["at_ns"],
        "Invalid arm clock",
    )
    result = []
    for i, line in enumerate(lines):
        require(
            line["token_end"] > 0
            and (
                not i
                or all(
                    line[k] >= lines[i - 1][k]
                    for k in ("token_end", "decoded_ns", "at_ns")
                )
            ),
            "Arm stream chronology",
        )
        steps = used[seq, i]
        if steps:
            state = "used"
        elif not row["accepted"]:
            state = "discarded"
        elif row.get("replaced_by"):
            state = "replaced"
        else:
            require(line["call"]["op"] == "end", "Unaccounted arm line")
            state = "end"
        result.append(
            {
                "index": i,
                "text": line["text"],
                "call": line["call"],
                "token_end": line["token_end"],
                "decoded_ms": ms(line["decoded_ns"] - start),
                "received_ms": ms(line["at_ns"] - start),
                "first_step": steps[0] if steps else None,
                "last_step": steps[-1] if steps else None,
                "steps": len(steps),
                "disposition": state,
            }
        )
    require(result[0]["first_step"] == row["commit_step"], "Different first arm step")
    commit = trace["steps"][row["commit_step"]]["begin_ns"] if row["accepted"] else None
    return {
        "prompt": prompt,
        "text": text,
        "backend": end["backend"],
        "prompt_tokens": code["prompt_tokens"],
        "tokens": end["tokens"],
        "start_delay_ns": code["start_delay_ns"],
        "generation_ns": code["generation_ns"],
        "start_ms": ms(start),
        "end_ms": ms(finish),
        "first_line_ms": result[0]["decoded_ms"],
        "first_control_ms": ms(commit - start) if commit is not None else None,
        "decoded_at_control": (
            sum(line["decoded_ns"] <= commit for line in lines)
            if commit is not None
            else None
        ),
        "total_ms": ms(finish - start),
        "lines": result,
    }


def episode(trace, digest, reader, store):
    rows = list(command_rows(trace))
    policy = trace["metadata"].get("policy", "tools")
    require(policy in ("tools", "arm"), "Unknown policy")
    if policy == "arm":
        streams, used = arm_usage(trace, rows)
    else:
        require(
            not any(e["event"] in ("arm_call", "arm_end") for e in trace["events"])
            and not any(s.get("arm") for s in trace["steps"]),
            "Tool recording unexpectedly contains an arm stream",
        )
    for row in rows:
        if row["kind"] != "model":
            continue
        reply, blobs = reader(row)
        row.update(scores(row, reply))
        if policy == "arm":
            row["program"] = arm_program(trace, row, reply, streams, used)
        else:
            require(not reply.get("program"), "Unexpected program for tools policy")
        row["rgb_sha256"] = image_set(
            row,
            blobs,
            reply["rgb_sha256"],
            trace["steps"][row["step"]]["rgb_sha256"],
            store,
        )
    return {
        "run": trace["run"],
        "mode": trace["metadata"]["mode"],
        **({"policy": policy} if "policy" in trace["metadata"] else {}),
        "trace_sha256": digest,
        "commands": rows,
    }


def index(episodes, store):
    rows = [c for e in episodes.values() for c in e["commands"]]
    counts = Counter(r["kind"] for r in rows)
    counts["requests"] = sum(r["attempt"] == 1 for r in rows)
    counts["accepted_model"] = sum(r["accepted"] and r["kind"] == "model" for r in rows)
    return {
        "format": "streamrua.decisions.v1",
        "model": "Fast-RUA-4B-SFT",
        "weights_sha256": WEIGHT["sha256"],
        "counts": dict(counts),
        "episodes": episodes,
        "images": {
            key: {
                "path": f"data/inputs/{key}.png",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "width": w,
                "height": h,
            }
            for key, (raw, (w, h)) in store.items()
        },
    }


def traces():
    manifest = json.loads((TRACE_DIR / "manifest.json").read_text())
    require(set(manifest) == set(REPLAYS), "Incomplete manifest")
    for label in REPLAYS:
        yield label, load(label, TRACE_DIR), manifest[label]


def build(root, output):
    require(
        not output.exists() and root.resolve() not in output.resolve().parents,
        "Use a fresh directory outside the runs archive",
    )
    selection = json.loads((TRACE_DIR.parent / "selection.json").read_text())
    episodes, store = {}, {}
    for label, trace, digest in traces():
        with zipfile.ZipFile(archive(root, trace, selection)) as z:
            episodes[label] = episode(
                trace, digest, lambda row: private_reader(z, row), store
            )
        print(label, trace["run"], len(episodes[label]["commands"]), "rows", flush=True)
    data = index(episodes, store)
    output.mkdir(parents=True)
    (output / "inputs").mkdir()
    for key, (raw, _) in store.items():
        (output / "inputs" / f"{key}.png").write_bytes(raw)
    text = encode(data)
    (output / "decisions.json").write_text(text + "\n", encoding="utf8")
    (output / "decisions.js").write_text(
        "window.DECISIONS=" + text + ";\n", encoding="utf8"
    )
    return verify(output)


def public_reader(folder, commands, row):
    reply = commands[row["seq"]]
    keys = reply["rgb_sha256"]
    require(
        len(keys) == 3 and all(re.fullmatch("[0-9a-f]{64}", k) for k in keys),
        "Invalid image reference",
    )
    paths = [folder / "inputs" / f"{k}.png" for k in keys]
    require(
        all(p.is_file() and not p.is_symlink() for p in paths),
        "Missing or linked input",
    )
    return reply, [p.read_bytes() for p in paths]


def verify(folder):
    text = (folder / "decisions.json").read_text(encoding="utf8").strip()
    require(
        (folder / "decisions.js").read_text(encoding="utf8")
        == "window.DECISIONS=" + text + ";\n",
        "JavaScript differs from JSON",
    )
    data = json.loads(text)
    episodes, store = {}, {}
    for label, trace, digest in traces():
        commands = {
            c["seq"]: c
            for c in data["episodes"][label]["commands"]
            if c["kind"] == "model"
        }

        def read(row, commands=commands):
            return public_reader(folder, commands, row)

        episodes[label] = episode(trace, digest, read, store)
    require(encode(index(episodes, store)) == text, "Decision index differs from trace")
    require(
        {p.name for p in (folder / "inputs").iterdir()}
        == {key + ".png" for key in store},
        "Extra input files",
    )
    return data


def checkpoint(path):
    if path.is_dir():
        path = path / "model.safetensors"
    require(path.stat().st_size == WEIGHT["size"], "Checkpoint size mismatch")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    require(digest.hexdigest() == WEIGHT["sha256"], "Checkpoint digest mismatch")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--verify", type=Path, metavar="DATA_DIRECTORY")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Check a local weights file or its directory against the pinned SHA-256",
    )
    parser.add_argument("--case", choices=REPLAYS)
    for k in ("version", "step", "attempt"):
        parser.add_argument("--" + k, type=int)
    args = parser.parse_args()
    if args.verify:
        if args.runs or args.output:
            parser.error("--verify reads an existing export")
        data = verify(args.verify)
    elif args.runs and args.output:
        data = build(args.runs, args.output)
    else:
        parser.error("Set RUNS_ROOT FRESH_OUTPUT or --verify DATA_DIRECTORY")
    if args.checkpoint:
        checkpoint(args.checkpoint)
    result = {
        "verified": True,
        "counts": data["counts"],
        "episodes": len(data["episodes"]),
        "images": len(data["images"]),
        "weights_sha256": data["weights_sha256"],
        "checkpoint_checked": bool(args.checkpoint),
    }
    if args.case:
        filters = {
            k: getattr(args, k)
            for k in ("version", "step", "attempt")
            if getattr(args, k) is not None
        }
        result["commands"] = [
            r
            for r in data["episodes"][args.case]["commands"]
            if all(r[k] == v for k, v in filters.items())
        ]
        require(result["commands"], "No matching command")
    elif any(getattr(args, k) is not None for k in ("version", "step", "attempt")):
        parser.error("Command filters require --case")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
