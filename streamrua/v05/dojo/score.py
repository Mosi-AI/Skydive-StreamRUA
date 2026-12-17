"""Retrospective verification only. No environment connection or policy calls."""

from __future__ import annotations

import bisect
import hashlib
import io
import json
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ...actions.isaac_audit import _ARM, _JAW, _integer, _number, _require
from ...bench.recorder import hashfile
from ...v04.dojo.scene import describe
from .adapter import LAYOUT, SEED
from .audit import controls, physical_timing, timeline
from .physical import BOTTLE, CAR, STABLE, physical
from .view import NAME, SIZE, verify


def _json(path):
    return json.loads(path.read_bytes())


def _rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(row) for row in stream]


def speech_receipts(root, rows, events):
    """Evaluate at the last completed physics tick before the audible packet."""
    finals = [e for e in events if e["event"] == "final"]
    _require([e["version"] for e in finals] == [1, 2, 3, 4, 5], "incomplete ASR")
    sounds = Path(__file__).resolve().parents[3] / "docs/v05/voice"
    credits = _json(sounds / "credits.json")["clips"]
    stamps = [rows[0]["end"]] + [
        r["state"]["profile_ns"]["encoder_samples"][-1] for r in rows[1:]
    ]
    cues, audio = [], []
    for i, e in enumerate(finals, 1):
        recorded = root / "audio" / f"{i}.wav"
        item = _json(recorded.with_suffix(".json"))
        with wave.open(str(recorded), "rb") as sound:
            _require(
                sound.getparams()[:3] == (1, 2, 16000), "invalid microphone format"
            )
            pcm = sound.readframes(sound.getnframes())
        credit = credits[f"dojo/{i}.wav"]
        _require(
            hashfile(recorded) == credit["sha256"]
            and item["samples"] == credit["samples"]
            and item["pcm_sha256"] == hashlib.sha256(pcm).hexdigest()
            and sum(p["samples"] for p in item["packets"]) == item["samples"]
            and item["onset_ns"] in {p["ns"] for p in item["packets"]}
            and item["start_ns"] <= item["onset_ns"] <= item["final_ns"]
            and item["final_ns"] == e["final_ns"]
            and item["text"] == e["text"]
            and item["text"] == "".join(c for c in credit["text"] if c.isalnum()),
            "speech or transcript differs from the fixed dialogue",
        )
        cue = bisect.bisect_right(stamps, item["onset_ns"]) - 1
        _require(cue >= 0, "audio before recording")
        cues.append(cue)
        audio.append(item)
    return cues, audio


def _sensors(root, info, row, receipt, seq):
    folder = root / "queries" / f"{seq:04d}"
    doc = _json(folder / "input.json")
    state = row["state"]
    tick = state["step"]
    with Image.open(folder / "image.png", formats=("PNG",)) as image:
        _require(
            image.mode == "RGB"
            and image.size == (640, 480)
            and hashlib.sha256(image.tobytes()).hexdigest()
            == receipt["head_sha256"]
            == doc["rgb"],
            "altered policy RGB",
        )
    depth = np.load(root / "depth" / f"step-{tick:04d}.npy", allow_pickle=False)
    _require(
        depth.shape == (480, 640)
        and depth.dtype == "<f4"
        and hashlib.sha256(depth.tobytes()).hexdigest() == receipt["depth_sha256"],
        "altered policy depth",
    )
    encoders, _, surfaces = describe(
        tick,
        state["arms"]["right"],
        state["joints"][_ARM],
        state["opening_mm"],
        (state["action"] or state["joints"])[_JAW][0],
        info["head_camera"],
        depth,
        pose6d=True,
    ).partition("\n")
    _require(
        doc["image_step"] == tick <= doc["step"]
        and doc["seq"] == seq
        and doc["encoders"] == encoders
        and doc["sensors"] == surfaces
        and surfaces in doc["prompt"]
        and encoders in doc["prompt"],
        "policy inputs differ from measured sensors",
    )
    return doc


def _verify_frame(root, frame, receipt):
    pixels = (root / frame["path"]).read_bytes()
    _require(hashlib.sha256(pixels).hexdigest() == frame["sha256"], "altered film PNG")
    with Image.open(io.BytesIO(pixels), formats=("PNG",)) as image:
        _require(
            image.mode == "RGB"
            and image.size == SIZE
            and hashlib.sha256(image.tobytes()).hexdigest() == receipt["film_sha256"],
            "film differs from the spectator exposure",
        )


def _verify_first(folder, doc, first):
    path = folder / "first.png"
    restore = doc["previous"] is None and doc["image_step"] != first["image_step"]
    if restore:
        with Image.open(path, formats=("PNG",)) as im:
            _require(
                im.mode == "RGB"
                and im.size == (640, 480)
                and hashlib.sha256(im.tobytes()).hexdigest()
                == first["rgb"]
                == doc["first_rgb"]
                and first["sensors"] in doc["prompt"],
                "changed first sensor memory",
            )
    else:
        _require(
            not path.exists() and doc["first_rgb"] is None, "unexpected memory image"
        )


def _exposures(root, rows, info, *, film_views=(NAME,)):
    name = info["worker"]["film_view"]
    _require(name in film_views, "unexpected film view")
    verify(info["film_camera"], name)
    receipts = {}
    host = renderer = -1
    for shot in _rows(root / "exposures.jsonl"):
        verify(dict(shot["calibration"], size=SIZE), name)
        tick = _integer(shot["step"])
        state = rows[tick]["state"]
        _require(
            tick not in receipts
            and _number(shot["dispatcher_time"]) > renderer
            and _integer(shot["ns"]) > host
            and shot["physx_step"] == state["physx_step"],
            "stale or duplicate exposure",
        )
        receipts[tick] = shot
        host, renderer = shot["ns"], shot["dispatcher_time"]
    frames = _rows(root / "frames.jsonl")
    seen = set()
    for frame in frames:
        tick = _integer(frame["step"])
        _require(
            tick in receipts
            and tick not in seen
            and frame["size"] == [1920, 1080]
            and frame["ns"] >= receipts[tick]["ns"]
            and frame["path"] == f"frames/{tick:06d}.png"
            and (root / frame["path"]).is_file(),
            "unexpected film frame",
        )
        seen.add(tick)
    _require(
        0 in seen
        and len(rows) - 1 in seen
        and [f["step"] for f in frames] == list(receipts) == sorted(receipts),
        "incomplete or reordered film",
    )
    with ThreadPoolExecutor(2, "film-audit") as pool:
        checks = [
            pool.submit(_verify_frame, root, f, receipts[f["step"]]) for f in frames
        ]
        for check in checks:
            check.result()
    for tick, row in enumerate(rows):
        if not row["hold"]:
            _require(tick in seen, "missing motion frame")
    return receipts


def cameras(root, rows, info, drives):
    receipts = _exposures(root, rows, info)
    query_count = 0
    inputs = {}
    for path in sorted((root / "queries").glob("*/input.json")):
        seq = int(path.parent.name)
        tick = _integer(_json(path)["image_step"])
        inputs[seq] = _sensors(root, info, rows[tick], receipts[tick], seq)
        _verify_first(path.parent, inputs[seq], inputs[1])
        query_count += 1
    for row in rows:
        if not row["hold"]:
            doc = inputs[row["seq"]]
            _require(
                doc["version"] == row["owner"] and doc["step"] < row["step"],
                "future or stale input",
            )
    # The first committed look at each subsequent pickup must be from a
    # physically released state. An old picture can be included as history.
    released_views = []
    for index, key in ((2, CAR), (4, BOTTLE)):
        query = inputs[rows[drives[index]]["seq"]]
        tick = query["image_step"]
        obj = rows[tick]["state"]["objects"][key]
        _require(
            drives[index - 1] <= tick < drives[index]
            and obj["supported"]
            and not obj["bilateral"],
            "no new sensor evidence after release",
        )
        released_views.append(tick)
    return {
        "native_exposures": len(receipts),
        "recorded_frames": len(receipts),
        "verified_policy_inputs": query_count,
        "after_release_image_ticks": released_views,
    }


def evaluate(run_dir: Path) -> dict:
    root = Path(run_dir)
    result = {"success": False, "official_benchmark": False}
    try:
        events = _rows(root / "events.jsonl")
        rows = _rows(root / "states.jsonl")
        result.update(
            steps=len(rows) - 1,
            recognized=[e["text"] for e in events if e["event"] == "final"],
            rejections=[e["reason"] for e in events if e["event"] == "rejected"],
            started_commands=sum(e["event"] == "start" for e in events),
        )
        meta = _json(root / "meta.json")
        info = meta["info"]
        _require(
            meta["scene"] == "dojo"
            and info["layout_sha256"] == LAYOUT
            and info["seed"] == SEED
            and info["reset_count"] == 1
            and info["hz"] == 25
            and info["joint_trace_hz"] == info["physics_hz"] == 250
            and info["native"] is True,
            "unexpected environment",
        )
        timeline(rows)
        speech, audio = speech_receipts(root, rows, events)
        drives = [
            next(
                row["step"]
                for row in rows
                if row["owner"] == version and not row["hold"]
            )
            for version in range(1, 6)
        ]
        result.update(
            physical(rows, speech, drives), speech_ticks=speech, drive_ticks=drives
        )
        result["controls"] = controls(
            root, rows, events, [r["final_ns"] for r in audio]
        )
        result["profile"] = physical_timing(rows, drives, audio)
        result["camera"] = cameras(root, rows, info, drives)
        result["checks"]["interrupted_first_transport"] = any(
            e["event"] == "interrupt" and e["prior"] == 1 and e["step"] < drives[1]
            for e in events
        )
        result["checks"]["finished"] = any(
            e["event"] == "stop" and e["reason"] == "END" and e["version"] == 5
            for e in events
        ) and all(r["done"] and r["hold"] and r["owner"] == 5 for r in rows[-STABLE:])
        result["success"] = all(result["checks"].values())
    except (
        ValueError,
        TypeError,
        RuntimeError,
        KeyError,
        IndexError,
        ArithmeticError,
        OSError,
        EOFError,
        StopIteration,
        wave.Error,
    ) as error:
        result["invalid"] = str(error) or f"Missing evidence ({type(error).__name__})"
    return result
