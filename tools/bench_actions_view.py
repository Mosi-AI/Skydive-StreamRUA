"""Offline schema-4 projection for bench_view. No simulator or inference imports."""

from __future__ import annotations

import hashlib
import math
import struct
import subprocess
from dataclasses import asdict
from pathlib import Path

TEMPLATE = Path(__file__).with_suffix(".html")

# Don't let the recording define its own public vocabulary. Keep this independent
# of environment.json, which can contain user-authored instructions and paths.
SCRIPTED = {
    "Actually do the first request again.",
    *(
        f"Pick up the {noun} carton, carry it into the basket, release it there, and "
        "withdraw the open gripper clear of the basket. Leave the other carton untouched."
        for noun in ("orange juice", "milk")
    ),
    *(
        f"Lift the {color} cube by at least 80 mm and keep it raised between both fingers "
        "for the final 0.5 seconds. Leave the other cube untouched."
        for color in ("green", "red")
    ),
    *(
        f"Pick up the {noun} and {task}."
        for noun in ("shampoo bottle", "toy car")
        for task in (
            "hold it at least 10 cm above the table",
            "lift it more than 10 cm from its starting height without lifting anything else",
        )
    ),
}
BACKENDS = {
    ("libero", None): "MuJoCo",
    ("robotwin", None): "SAPIEN",
    ("robodojo", "isaac"): "Isaac Sim",
    ("robodojo", "mujoco"): "MuJoCo",
}
TIMINGS = (
    "first_delta_ms",
    "first_line_ms",
    "control_ms",
    "turn_ms",
    "finish_ms",
    "moving_ticks_before_commit",
    "followup_moving_ticks",
    "first_step",
    "requested_step",
)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(x):
    check(type(x) in (float, int) and math.isfinite(x), "Invalid numeric field")
    return x


def vector(x, n):
    check(isinstance(x, list) and len(x) == n, "Invalid actuator vector")
    return [number(v) for v in x]


def fields(data, keys):
    return {k: number(data[k]) for k in keys.split()}


def camera_clock(data, frames, hz):
    """Check the recorder's single constant-rate video track, including B-frame order.

    A count of decoded frames alone cannot establish the seek time for frame i.
    The recorder writes a normal (non-fragmented) MP4 with a single edit.
    """
    error = "Camera presentation times do not match control ticks"

    def box(buf, kind, optional=False):
        found = None
        offset = 0
        while offset < len(buf):
            check(len(buf) - offset >= 8, error)
            size, name = struct.unpack_from(">I4s", buf, offset)
            check(8 <= size <= len(buf) - offset, error)
            if name == kind:
                check(found is None, error)
                found = buf[offset + 8 : offset + size]
            offset += size
        check(found is not None or optional, error)
        return found

    def timescale(header):
        return struct.unpack_from(">I", header, 20 if header[0] == 1 else 12)[0]

    try:
        movie = box(memoryview(data), b"moov")
        track = box(movie, b"trak")
        media = box(track, b"mdia")
        handler = box(media, b"hdlr")
        check(
            handler[8:12] == b"vide"
            and handler[24:].tobytes().rstrip(b"\0") in (b"", b"VideoHandler"),
            error,
        )
        scale = timescale(box(media, b"mdhd"))
        table = box(box(media, b"minf"), b"stbl")
        # FFmpeg collapses equal sample durations to one stts entry.
        _, entries, count, dt = struct.unpack(">IIII", box(table, b"stts"))
        check(entries == 1 and count == frames and 0 < dt * hz == scale, error)
        edit = box(track, b"edts", optional=True)
        start = 0
        if edit is not None:
            elst = box(edit, b"elst")
            fmt = ">IIQqI" if elst[0] == 1 else ">IIIiI"
            _, entries, duration, start, rate = struct.unpack(fmt, elst)
            movie_scale = timescale(box(movie, b"mvhd"))
            check(
                entries == 1
                and rate == 65536
                and abs(duration * hz - frames * movie_scale) < hz,
                error,
            )
        offsets = box(table, b"ctts", optional=True)
        if offsets is None:
            check(start == 0, error)
        else:
            pts = []
            fmt = ">Ii" if offsets[0] == 1 else ">II"
            for n, delay in struct.iter_unpack(fmt, offsets[8:]):
                check(0 < n <= frames - len(pts), error)
                for _ in range(n):
                    pts.append(len(pts) * dt + delay - start)
            check(sorted(pts) == list(range(0, frames * dt, dt)), error)
    except (IndexError, struct.error):
        raise ValueError(error) from None


def check_rgb(data, digest):
    # The ordinary MOVE CLI uses bare Python. Use the same local decoder as
    # verify_episode and force an image pipe, never a filename or external URL.
    from streamrua.bench.recorder import ffmpeg

    check(
        data[12:16] == b"IHDR" and data[24:26] == b"\x08\x02", "Expected RGB input PNG"
    )
    w, h = struct.unpack_from(">II", data, 16)
    check(0 < w <= 8192 and 0 < h <= 8192, "Invalid camera size")
    process = subprocess.run(
        [
            ffmpeg(),
            "-v",
            "error",
            "-xerror",
            "-f",
            "image2pipe",
            "-c:v",
            "png",
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        input=data,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    check(
        process.returncode == 0
        and len(process.stdout) == w * h * 3
        and hashlib.sha256(process.stdout).hexdigest() == digest,
        "Input pixels differ from recorded RGB",
    )
    return w, h


def safe_output(text, info):
    """Keep whitespace and quotes verbatim only for recognized data-only syntax.

    A cancelled stream may contain unparsed trailing text. Never publish such
    text merely because the applied prefix passed the episode audit.
    """
    from streamrua.actions.base import Move
    from streamrua.actions.rua import parse_call

    if (
        len(text) > 2048
        or not text.isascii()
        or any(ord(c) < 32 and c not in "\t\r\n" for c in text)
    ):
        return None
    try:
        for row in text.split("\n"):
            line = row.strip(" \t\r")
            if not line or line in ("END", "OBSERVE"):
                continue
            if "arm_frame" in info:
                parse_call(line)
            else:
                Move.parse(line, info["limits"])
    except (ValueError, OverflowError):
        return None
    return text


def target(event, info):
    from streamrua.actions.base import Move

    # Older MOVE recordings predate start.target. A tool call, especially a
    # relative goto or a gripper-only command, must never use this fallback.
    if "arm_frame" not in info and "target" not in event:
        return asdict(Move.parse(event["line"], info["limits"]))
    src = event["target"]
    out = fields(src, "x y z yaw grip ticks")
    if "arm_frame" in info:
        out["arm"] = fields(src["arm"], "x y z pitch yaw roll grip")
        check(len(src["rotation"]) == 3, "Invalid tool rotation")
        out["rotation"] = [vector(row, 3) for row in src["rotation"]]
    return out


def feedback(s, scene, backend):
    """Keep the measured joints and the actual native controls as separate signals."""

    def x5(q):
        if backend == "mujoco":
            return vector(q, 16)
        return {
            f"{side}_{part}_joint_state": vector(q[f"{side}_{part}_joint_state"], n)
            for side in ("left", "right")
            for part, n in (("arm", 6), ("ee", 1))
        }

    a = s["action"]
    if scene == "libero":
        joints = vector(s["arm_joints_rad"], 7) + vector(s["gripper_qpos"], 2)
        action = vector(a, 7) if a is not None else None
    elif scene == "robotwin":
        joints = vector(s["qpos"], 9)
        action = (
            None
            if a is None
            else {
                **{k: vector(a[k], 7) for k in ("q_start", "q_target", "qd_target")},
                "gripper_target": number(a["gripper_target"]),
                "gripper_ramp": vector(a["gripper_ramp"], 25),
            }
        )
    else:
        joints = x5(s["joints"])
        action = x5(a) if a is not None else None
    return {
        "eef": vector(s["eef"], 3),
        "yaw": number(s["yaw"]),
        "opening_mm": number(s["opening_mm"])
        if scene == "robotwin"
        else number(s["width"]) * 1000,
        "joints": joints,
        "action": action,
    }


def timeline(requests, summary, steps, exporting, *, verified_fixtures=False):
    result = []
    for r, times in zip(requests, summary["timeline"], strict=True):
        public = (r["source"] == "script" and r["text"] in SCRIPTED) or (
            verified_fixtures and r["source"] == "voice_fixture"
        )
        check(public or not exporting, "Cannot export free-form instructions")
        row = {k: None if times[k] is None else number(times[k]) for k in TIMINGS}
        for k in ("approach_error_mm", "approach_limit_mm"):
            if k in times:
                row[k] = number(times[k])
        for k in ("approach_matches", "interrupted_motion"):
            if type(times.get(k)) is bool:
                row[k] = times[k]
        row.update(
            version=number(r["version"]),
            text=r["text"] if public else None,
            at_ms=round((r["received"] - requests[0]["received"]) / 1e6, 3),
            turn_step=next(
                (
                    s["frame"]
                    for s in steps
                    if s["owner"] == r["version"]
                    and round((s["end"] - r["received"]) / 1e6, 3) == row["turn_ms"]
                ),
                None,
            ),
        )
        result.append(row)
    return result


def project(
    root, cfg, info, steps, events, video, input_png, folder, files, *, exporting
):
    from streamrua.actions.audit import verify_episode

    backend = BACKENDS.get((cfg["scene"], cfg.get("backend")))
    check(backend is not None, "Unknown numeric environment")
    case = cfg["case"]
    check(
        case in {"straight", "switch", "reverse", "rapid", "recall", "live"},
        "Unknown task case",
    )
    if exporting:
        check(
            case != "live" and not cfg.get("first"),
            "Cannot export live or free-form input",
        )
    hz = info["hz"]
    check(type(hz) is int and 0 < hz <= 1000, "Invalid control frequency")
    camera_clock(video, len(steps), hz)
    try:
        summary = verify_episode(root, video=True)
    except ImportError:
        raise ValueError(
            "Missing audit dependency. Use the LIBERO environment for Fast-RUA"
        ) from None
    except Exception:  # noqa: BLE001 - redact validation errors at the export boundary
        # Do not echo validator diagnostics containing prompt, local filenames or model IDs.
        raise ValueError("Numeric episode verification failed") from None

    requests = [e for e in events if e["kind"] == "request"]
    # Only the checked-in fixture transcripts pass validate_speech inside
    # verify_episode. Microphone audio and live text stay private.
    changes = timeline(
        requests,
        summary,
        steps,
        exporting,
        verified_fixtures=cfg.get("voice") is True and case != "live",
    )
    jobs, starts, moves, ticks = {}, {}, [], []
    geometry = None
    for e in events:
        kind = e["kind"]
        if kind == "dispatch":
            seq, at = e["seq"], e["step"]
            path = f"{folder}/q{seq:02d}.png"
            png = input_png(seq)
            size = check_rgb(png, steps[at]["rgb"])
            check(geometry is None or size == geometry, "Camera geometry changed")
            geometry = size
            files[path] = png
            jobs[seq] = {
                **fields(e, "seq step version view"),
                "src": path,
                "raw": "",
                "cancelled": False,
                "discarded": [],
            }
        elif kind == "worker" and e["event"] == "delta":
            jobs[e["id"]]["raw"] += e["text"]
        elif kind == "cancel":
            jobs[e["seq"]]["cancelled"] = True
        elif kind == "discard":
            jobs[e["seq"]]["discarded"].append(number(e["index"]))
        elif kind == "start":
            starts[e["step"] + 1] = e
    for call in jobs.values():
        call["raw"] = safe_output(call["raw"], info)

    for i, row in enumerate(steps):
        if i in starts:
            e = starts[i]
            check(safe_output(e["line"], info) is not None, "Invalid applied line")
            origin = requests[e["version"] - 1]["received"]
            moves.append(
                {
                    **fields(e, "seq index version"),
                    "start": i,
                    "line": e["line"],
                    "target": target(e, info),
                    "control_ms": round((row["begin"] - origin) / 1e6, 3),
                    "stream_open": e["stream_open"] is True,
                }
            )
        if i:
            moves[-1]["end"] = i
        ticks.append(
            {
                **fields(row, "owner requested"),
                **feedback(row["state"], cfg["scene"], cfg.get("backend")),
                "move": len(moves) - 1 if i else None,
                "wall_ms": round((row["end"] - requests[0]["received"]) / 1e6, 3)
                if i
                else 0,
            }
        )
    score = summary.get("physical") or {}
    result = {
        "schema": 4,
        "backend": backend,
        "case": case,
        "hz": hz,
        "format": "Fast-RUA" if "arm_frame" in info else "MOVE",
        **fields(
            summary,
            "steps wall_motion_s sim_motion_s physics_pause_ms continued_approach_ticks",
        ),
        "timeline": changes,
        "calls": list(jobs.values()),
        "moves": moves,
        "ticks": ticks,
    }
    for key in ("passed", "native", "stream", "matched", "physical"):
        value = score.get("passed") if key == "physical" else summary[key]
        result[key] = value if type(value) is bool else None
    return result


def for_gallery(item, public_instructions):
    """Shared selection and transports when a user mixes numeric and older episodes."""
    if item.get("schema") == 4:
        return item
    calls, changes = [], []
    for r in item["timeline"]:
        changes.append(
            {
                **{
                    k: r[k]
                    for k in (
                        "version",
                        "first_delta_ms",
                        "first_line_ms",
                        "control_ms",
                        "turn_ms",
                        "first_step",
                        "turn_step",
                        "requested_step",
                    )
                },
                "text": r["text"] if r["text"] in public_instructions else None,
            }
        )
        for view, role in enumerate(("plan", "review"), 1):
            job = r[role]
            if job:
                calls.append(
                    {
                        **job,
                        "seq": len(calls) + 1,
                        "version": r["version"],
                        "view": view,
                    }
                )
    keys = (
        "scene",
        "model",
        "provider",
        "backend",
        "native",
        "case",
        "passed",
        "physical",
        "stream",
        "continued",
        "steps",
        "hz",
        "video",
        "spans",
        "wall_motion_s",
    )
    return {
        **{k: item[k] for k in keys},
        "timeline": changes,
        "calls": calls,
        "format": "Legacy",
    }
