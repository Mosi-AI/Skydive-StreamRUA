"""One paired CPU diagnostic for one recorded edit. There is no simulation or drive."""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import socket
import subprocess
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path

from streamrua.bench.recorder import hashfile, save
from streamrua.v04.robotwin.dual_pose import DualPoseMove
from streamrua.v05.audit import demand, load, rows, verify_files
from streamrua.v05.hearing import Listener

NS = 1_000_000_000
now = time.monotonic_ns


class Local(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=120)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


@contextmanager
def server(opts):
    # No TCP port, downloaded files, shared server state or CUDA context.
    with (
        tempfile.TemporaryDirectory() as tmp,
        (opts.out / "server.log").open("xb") as log,
    ):
        path = str(Path(tmp) / "p.sock")
        args = [
            str(opts.engine),
            "--host",
            path,
            "-m",
            str(opts.weights),
            "--mmproj",
            str(opts.projector),
            "--offline",
            "--no-ui",
            "--device",
            "none",
            "--no-mmproj-offload",
            "-ngl",
            "0",
            "-np",
            "1",
            "-c",
            "4096",
            "-t",
            str(opts.threads),
            "--poll",
            "0",
            "--threads-http",
            "2",
            "--checkpoint-min-step",
            "128",
        ]
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
        env.update(CUDA_VISIBLE_DEVICES="", LLAMA_MEDIA_MARKER="<__media__>")
        worker = subprocess.Popen(
            args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log
        )
        client = Local(path)
        try:
            end = now() + NS * 90
            while worker.poll() is None and now() < end:
                try:
                    client.request("GET", "/health")
                    resp = client.getresponse()
                    resp.read()
                    if resp.status == 200:
                        yield client
                        return
                except (OSError, http.client.HTTPException):
                    client.close()
                time.sleep(0.1)
            raise RuntimeError("CPU engine unavailable. Inspect server.log")
        finally:
            client.close()
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(12)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()


def observation(run):
    verify_files(run)
    meta = load(run / "meta.json")
    demand(meta["scene"] == "twin" and meta["mode"] == "stream", "Expected the handoff")
    events = rows(run / "events.jsonl")
    cut = next(e for e in events if e["event"] == "interrupt")
    request = next(
        e
        for e in events
        if e["event"] == "dispatch" and e["draft"] and e["ns"] > cut["ns"]
    )
    path = run / "queries" / f"{request['seq']:04d}"
    doc = load(path / "input.json")
    demand(
        doc["kind"] == "prefill" and doc["version"] == cut["version"] == 2,
        "No interrupted view",
    )
    # Limit input to the current sensor, earlier speech, actually begun commands
    # and the camera calibration. Neither the target transcript nor any later
    # reply is loaded into the prefix.
    history = doc["prompt"].split(
        "Earlier speech and commands that began, oldest first:\n", 1
    )[1]
    history = history.split("\nSecond image is current.", 1)[0]
    prompt = (
        "<|im_start|>system\nYou operate a physical two-arm robot in simulation. "
        "Choose the next motion yourself from the new user's speech, RGB-D and measured encoders. "
        "Output exactly one complete numeric action line, or OBSERVE when uncertain. No explanation.\n"
        + meta["info"]["sensor_protocol"]
        + "<|im_end|>\n<|im_start|>user\n"
        + history
        + "\nCurrent camera after interruption:\n<__media__>\n"
        + doc["sensors"]
        + "\n"
        + doc["encoders"]
        + "\nNew utterance:\n"
    )
    picture = base64.b64encode((path / "image.png").read_bytes()).decode("ascii")
    return doc, prompt, picture, meta["info"]["limits"]


def sample(client, prompt, image, *, prefill=False, cached=True):
    packet = {
        "prompt": {"prompt_string": prompt, "multimodal_data": [image]}
        if image
        else prompt,
        "id_slot": 0,
        "cache_prompt": cached,
        "seed": 51,
        "temperature": 0,
        "n_predict": 0 if prefill else 80,
        "stream": not prefill,
    }
    if prefill:
        # Some CPU server builds still sample one token before checking a
        # zero generation budget. Allow only termination on these requests.
        # The subsequent policy completion is unconstrained.
        packet["grammar"] = 'root ::= ""'
    start = now()
    client.request(
        "POST",
        "/completion",
        json.dumps(packet, ensure_ascii=False).encode(),
        {"Content-Type": "application/json"},
    )
    resp = client.getresponse()
    if resp.status != 200:
        raise ValueError(resp.read()[:360])
    parts = []
    if prefill:
        final = json.loads(resp.read())
    else:
        final = None
        for row in resp:
            if not row.startswith(b"data: ") or row.strip() == b"data: [DONE]":
                continue
            piece = json.loads(row[6:])
            stamp = now()
            if piece.get("content"):
                parts.append([stamp - start, piece["content"]])
            if piece.get("stop"):
                final = piece
    elapsed = now() - start
    demand(final is not None, "Incomplete response")
    return {
        "start_ns": start,
        "elapsed_ns": elapsed,
        "parts": parts,
        "timings": final.get("timings"),
        "tokens_cached": final.get("tokens_cached"),
        "stop_type": final.get("stop_type"),
        "raw": "".join(text for _, text in parts)
        if parts
        else final.get("content", ""),
    }


def inspect(reply, limits):
    demand(reply["parts"], "No text")
    prefix = ""
    stamp = None
    for t, text in reply["parts"]:
        prefix += text
        if "\n" in prefix:
            stamp = t
            break
    if stamp is None and reply["stop_type"] in ("eos", "word"):
        stamp = reply["elapsed_ns"]
    line = prefix.partition("\n")[0]
    try:
        demand(stamp is not None, "Truncated reply")
        DualPoseMove.parse(line, limits)
    except ValueError as e:
        reply["parse_error"] = str(e)
        stamp = None
    reply["first_text_ns"] = reply["parts"][0][0]
    reply["first_numeric_line_ns"] = stamp


def geometry_prefix(run, doc):
    """Send calibrated measurements. Do not classify objects or map edits to hands."""
    info = load(run / "meta.json")["info"]
    prompt = doc["prompt"]
    old = prompt.split("Earlier speech and commands that began, oldest first:\n", 1)[1]
    old = old.split("\nSecond image is current.", 1)[0]
    utterances = [line for line in old.splitlines() if line.startswith("User ")]
    interrupted = old.split("INTERRUPTED while running ", 1)[1].split(
        ". Its endpoint", 1
    )[0]
    static = (
        "<|im_start|>system\n你在控制仿真双臂。请依据新语音、自主选择下一段的手臂和绝对位姿。"
        "只输出一行完整数字指令，不要解释。无把握可输出 OBSERVE。\n"
        + info["sensor_protocol"]
        + "<|im_end|>\n<|im_start|>user\n"
        + "\n".join(utterances)
        + "\n"
    )
    dynamic = (
        "旧动作已中断，未到终点："
        + interrupted
        + "\n"
        + doc["sensors"]
        + "\n"
        + doc["encoders"]
        + "\n请根据新语音重新规划下一段，保持被夹物的压力，不重复旧任务。\n新语音：\n"
    )
    return static, dynamic


def encoder_prefix(run, doc):
    """Keep the heard history, remove command imitation cues, retain every observed patch.

    This diagnostic uses field labels and units to compress telemetry. It never
    recognizes an object, selects a side, edits a value or serializes a previous
    command as a candidate. Measurements remain in original sensor order.
    """
    static, _ = geometry_prefix(run, doc)
    observation = doc["sensors"].splitlines()
    demand(observation[0].startswith("D435 RGB-D"), "Unknown sensor layout")
    rows = []
    for patch in observation[1:]:
        hit = re.fullmatch(
            r"UV ([0-9,.]+) RGB (\[[0-9, ]+\]) Z ([-.0-9]+)"
            r"(?: top XY ([-.0-9,]+) ([-.0-9x]+) at ([-.0-9]+) deg)?",
            patch,
        )
        demand(hit is not None, "Unrecognized RGB-D measurement")
        uv, rgb, height, xy, extent, angle = hit.groups()
        values = (rgb.replace(" ", ""), xy, height, extent, angle, uv)
        rows.append(" ".join(value or "?" for value in values))
    demand(rows, "No camera patches")
    static += (
        "上面是历史。当前意图以最新语音为准。注意手臂间距，抓物时维持夹持力。"
        "依据当前读数和最新语音，输出下一条完整 MOVE6 指令或 OBSERVE。\n"
        "可见表面，每行 RGB、中心XY、Z范围、长宽(mm)、角度(度)、像素UV。? 表示不可见。\n"
    )
    dynamic = (
        "原动作已中断。此刻读数：\n"
        + "\n".join(rows)
        + "\n"
        + doc["encoders"]
        + "\n最新语音：\n"
    )
    return static, dynamic


def wait_voice(listener, kind):
    deadline = now() + 12 * NS
    while now() < deadline:
        for item in listener.poll():
            if item.kind == kind:
                return item
        time.sleep(0.001)
    raise TimeoutError(f"Missing {kind}")


def listen_with_prefill(client, opts, doc, result):
    encode = encoder_prefix if opts.encoder_only else geometry_prefix
    static, dynamic = encode(opts.recording, doc)
    cut = next(
        e
        for e in rows(opts.recording / "events.jsonl")
        if e["event"] == "onset" and e["version"] == 2
    )
    offset = doc["created_ns"] - cut["onset_ns"]
    demand(offset > 0, "View predates edit")
    with closing(Listener(opts.out)) as listener:
        initial = sample(client, static, None, prefill=True)
        if initial["raw"]:
            save(opts.out / "rejected-context.json", initial)
            raise ValueError("Unexpected prediction")
        listener.play(1, opts.recording / "audio/2.wav")
        onset = wait_voice(listener, "onset")
        # Do not supply the post-brake image measurements earlier than they
        # actually became available in the live episode. ASR is independent.
        time.sleep(max(0, (onset.ns + offset - now()) / NS))
        prefix = static + dynamic
        prepared = sample(client, prefix, None, prefill=True)
        final = wait_voice(listener, "final")
        result.update(
            prefix=prefix,
            context=initial,
            original_view_lag_ns=offset,
            replay_onset_ns=onset.ns,
            replay_final_ns=final.ns,
            representation="Calibrated RGB-D text and arm readings, no image",
            history=encode.__name__,
        )
        return prefix, prepared, final.text, final.ns - prepared["start_ns"]


def run_probe(opts):
    demand(
        not opts.out.resolve().is_relative_to(opts.recording.resolve()),
        "Preserve the sealed recording",
    )
    opts.out.mkdir(parents=True, exist_ok=False)
    doc, prefix, image, limits = observation(opts.recording)
    result = {
        "scope": "One paired inference diagnostic, pre-brake history and first post-brake camera. No IK, drive or simulator.",
        "source": hashfile(opts.recording / "receipts.json"),
        "query": doc["seq"],
        "threads": opts.threads,
        "prefix": prefix,
        "rgb": doc["rgb"],
        "sha256": {
            p.name: hashfile(p) for p in (opts.engine, opts.weights, opts.projector)
        },
    }
    with server(opts) as client:
        if opts.live_sensors:
            image = None
            prefix, prefix_eval, text, lead = listen_with_prefill(
                client, opts, doc, result
            )
        else:
            prefix_eval = sample(client, prefix, image, prefill=True)
            utterance = load(opts.recording / "audio/2.json")
            text = utterance["text"]
            lead = utterance["final_ns"] - doc["created_ns"]
        if prefix_eval["raw"]:
            save(opts.out / "rejected-prefix.json", prefix_eval)
            raise ValueError("Prefix generated decisions")
        demand(lead > 0 and text not in prefix, "Noncausal prefix")
        suffix = text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        result.update(available_ns=lead, prefill=prefix_eval, suffix=suffix)
        # Release the same final ASR tokens to each path. A late prefill is charged.
        ready = sample(client, prefix + suffix, image)
        plain = sample(client, prefix + suffix, image, cached=False)
        result.update(resumed=ready, unshared=plain)
        for reply in (ready, plain):
            inspect(reply, limits)
        result["missed_deadline_ns"] = max(0, prefix_eval["elapsed_ns"] - lead)
        if opts.live_sensors:
            total = ready["start_ns"] - result["replay_final_ns"]
            demand(
                total >= 0 and text == load(opts.recording / "audio/2.json")["text"],
                "Inconsistent ASR replay",
            )
            for key in ("first_text_ns", "first_numeric_line_ns"):
                result["asr_to_" + key] = (
                    None if ready[key] is None else total + ready[key]
                )
    save(opts.out / "measurements.json", result)
    for key in ("prefill", "resumed", "unshared"):
        r = result[key]
        print(
            key,
            round(r["elapsed_ns"] / 1e6, 2),
            r.get("first_numeric_line_ns"),
            repr(r["raw"])[:300],
            r["timings"],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("recording", "engine", "weights", "projector", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--threads", default=6, type=int, choices=range(1, 9))
    cli.add_argument("--live-sensors", action="store_true")
    cli.add_argument(
        "--encoder-only",
        action="store_true",
        help="Omit obsolete command text from the measured RGB-D prefix",
    )
    args = cli.parse_args()
    if args.encoder_only and not args.live_sensors:
        cli.error("--encoder-only requires --live-sensors")
    run_probe(args)
