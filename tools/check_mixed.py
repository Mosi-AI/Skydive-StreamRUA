"""Audit the two public audio fixtures and their path into a camera session.

Private microphone sessions are excluded. No decoded text from a live session
is accepted here, even if it happens to match one of the two test phrases.
"""

from __future__ import annotations

import itertools
import re
import wave
from hashlib import sha256

from streamrua.camera.audit import require
from streamrua.camera.mixed import CLIPS, FOLDER

TEXT = (
    "把橙汁放进篮子里。",
    "换成牛奶",
    "先把手里的放回原处",
    "还是把最开始要的那盒放进篮子里。",
)
PARTIALS = (
    ("换成",),
    ("先", "先把", "先把手", "先把手里的", "先把手里的放"),
)
FIELDS = {
    "asr_ready": {"sherpa", "ready"},
    "request": {"step", "version", "text", "source", "received_ns"},
    "voice_fixture": {"step", "utterance", "sha256"},
    "voice_start": {"step", "utterance", "version"},
    "voice_partial": {"step", "utterance", "version", "text"},
    "voice_end": {"step", "utterance", "audio_ms", "chunks"},
    "voice_final": {"step", "utterance", "version", "text"},
}


def inputs(data):
    """Require the dedicated CLI-only demo and link both ASR finals to requests."""
    cfg = data["config"]
    require(
        not cfg["browser"] and cfg["voice"] and cfg["clock"] == "wall",
        "Only the local audio demo can be exported",
    )
    events = []
    for event in data["events"]:
        kind = event["event"]
        if kind in FIELDS:
            require(
                set(event) == FIELDS[kind] | {"event", "ts"},
                "Unexpected input metadata",
            )
            events.append(event)
        else:
            require(
                "source" not in event
                and "utterance" not in event
                and not kind.startswith(("voice", "asr"))
                and kind != "pause",
                "Unexpected input event",
            )
    requests = [e for e in events if e["event"] == "request"]
    require(
        [r["source"] for r in requests] == ["cli", "asr", "asr", "script"]
        and tuple(r["text"] for r in requests) == TEXT
        and [r["version"] for r in requests] == [1, 2, 3, 4]
        and all(cfg["started_ns"] <= r["received_ns"] <= r["ts"] for r in requests)
        and all(a["ts"] < b["received_ns"] for a, b in itertools.pairwise(requests)),
        "Unreviewed text or source",
    )
    require(
        events[0]["event"] == "asr_ready"
        and events[0]["ready"] is True
        and re.fullmatch(r"\d+\.\d+\.\d+", events[0]["sherpa"])
        and events[1] is requests[0]
        and events[-1] is requests[3]
        and cfg["started_ns"] <= events[0]["ts"] < requests[0]["received_ns"]
        and all(a["ts"] <= b["ts"] for a, b in itertools.pairwise(events)),
        "Unexpected ASR sequence",
    )
    # voice_end is sent by a PCM producer thread. The remaining input events
    # use the control lock, so each can be pinned to a single recorded tick.
    by_step = {r["step"]: r["begin_ns"] for r in data["steps"]}
    for event in events[1:]:
        step = event["step"]
        stop = step + (2 if event["event"] == "voice_end" else 1)
        require(
            step in by_step
            and stop in by_step
            and by_step[step] <= event.get("received_ns", event["ts"])
            and event["ts"] < by_step[stop],
            "Input does not belong to the recorded camera step",
        )
    seen = set()
    for version, (step, (name, digest)) in enumerate(CLIPS.items(), 2):
        before, current = requests[version - 2 : version]
        block = events[events.index(before) + 1 : events.index(current)]
        require(
            len(block) >= 4
            and [e["event"] for e in block if e["event"] != "voice_partial"]
            == ["voice_fixture", "voice_start", "voice_end", "voice_final"]
            and block[0]["event"] == "voice_fixture"
            and block[1]["event"] == "voice_start"
            and block[-1]["event"] == "voice_final",
            "Incomplete audio path",
        )
        fixture, start, final = block[0], block[1], block[-1]
        end = next(e for e in block if e["event"] == "voice_end")
        uid = fixture["utterance"]
        require(
            uid not in seen
            and re.fullmatch("[0-9a-f]{32}", uid)
            and all(
                e["utterance"] == uid and e.get("version", version - 1) == version - 1
                for e in block
            )
            and all(a["step"] <= b["step"] for a, b in itertools.pairwise(block)),
            "Wrong utterance or input version",
        )
        seen.add(uid)
        path = FOLDER / name
        require(
            fixture["sha256"] == sha256(path.read_bytes()).hexdigest() == digest
            and fixture["step"] == start["step"] == step,
            "Scheduled sample differs from the bundled WAV",
        )
        with wave.open(str(path), "rb") as f:
            require(
                (f.getframerate(), f.getsampwidth(), f.getnchannels()) == (16000, 2, 1),
                "Expected PCM16 mono",
            )
            n = f.getnframes()
        require(
            end["audio_ms"] == n / 16
            and end["chunks"] == (n + 1599) // 1600
            and end["ts"] - start["ts"] >= n * 62_500
            and final["ts"] <= current["received_ns"]
            and final["step"] == current["step"]
            and final["text"] == current["text"],
            "Audio duration or transcript changed",
        )
        require(
            tuple(e["text"] for e in block if e["event"] == "voice_partial")
            == PARTIALS[version - 2],
            "Unreviewed partial transcript",
        )
    return requests


def route(data, jobs, commits):
    """Verify the four recorded host calls and that v3 never controlled the arm."""
    from tools.camera_parallel import intersection, spans

    turns = inputs(data)
    cfg = data["config"]
    replicas = cfg["replicas"]
    require(
        [m["role"] for m in replicas] == ["check", "check", "full", "full"]
        and [m["cuda_index"] for m in replicas] == [4, 5, 6, 7]
        and all(
            m["model"] == "Fast-RUA-9B-SFT"
            and m["engine"] == "stream"
            and m["warm_requests"] > 0
            for m in replicas
        )
        and cfg["strategy"] == "planned"
        and cfg["parallel_camera"]
        and cfg["capture"] == "arrival"
        and cfg["check"] == [407, 408]
        and [turn["step"] for turn in turns] == [12, 145, 409, 412]
        and cfg["early_text"]
        and not cfg["preempt"],
        "Unexpected inference configuration",
    )
    plans = [j for j in jobs.values() if j["task"] == "plan"]
    require(
        [p["version"] for p in plans] == [1, 2, 3, 4]
        and [p["worker"] for p in plans] == [2, 2, 2, 3]
        and [p["vision"]["text"] for p in plans] == ["G A", "D A", "D A", "G A"]
        and [p["hand"] for p in plans] == [None, "G", "D", "D"]
        and plans[-1]["resolve"]["text"] == TEXT[0]
        and plans[-1]["plan"]["text"] == "BACK D, SEND G A"
        and all(p["ts"] >= t["received_ns"] for p, t in zip(plans, turns, strict=True))
        and all(j["worker"] <= 1 for j in jobs.values() if j["task"] == "check"),
        "Unverified dialogue or review",
    )
    # Preserve the actual mistaken resolution and rejected transfer. There
    # was no third move to execute, even though that worker was called.
    superseded = plans[2]
    require(
        superseded["resolve"]["text"] == "把牛奶放进篮子里。"
        and superseded["plan"]["text"] == "BACK D, SEND A A"
        and superseded["complete"]["error"] == "Unnecessary return"
        and superseded["complete"]["late"]
        and not superseded["lines"]
        and not superseded["motion"],
        "Missing rejected v3 plan",
    )
    require(
        [c["version"] for c in commits.values()] == [1, 2, 4]
        and all(c["stream_open"] for c in commits.values())
        and any(
            e["event"] == "discard" and e["seq"] == plans[2]["seq"]
            for e in data["events"]
        )
        and not any(r["version"] == 3 for r in data["steps"]),
        "Superseded v3 took control or failed to retire",
    )
    metric, calls = spans(data)
    peak = intersection(calls)
    require(
        metric == "compute_ns"
        and len(peak["workers"]) == 4
        and [r["version"] for r in peak["workers"]] == [2, 2, 3, 4]
        and [r["kind"] for r in peak["workers"]]
        == ["vision", "vision", "vision", "resolve"]
        and [
            r["step"]
            for r in data["steps"]
            if peak["start"] <= r["begin_ns"] < peak["end"]
        ]
        == [416]
        and peak["end"] - peak["start"] == 35_668_200,
        "Missing concurrent calls",
    )
    return peak


def recognize(data):
    """Replay PCM through the installed CPU recognizer and verify each update."""
    import json
    import os
    import struct
    import subprocess

    inputs(data)
    packets = bytearray()
    for name, _ in CLIPS.values():
        with wave.open(str(FOLDER / name), "rb") as f:
            while raw := f.readframes(1600):
                packets.extend(struct.pack("<I", len(raw)) + raw)
        packets.extend(struct.pack("<I", 0))
    proc = subprocess.run(
        [
            os.environ["STREAMRUA_ASR_PY"],
            "-Bu",
            str(FOLDER.parents[1] / "streamrua/asr.py"),
        ],
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        | {"CUDA_VISIBLE_DEVICES": ""},
        input=packets,
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
    )
    ready, *results = [json.loads(line) for line in proc.stdout.splitlines()]
    records = [e for e in data["events"] if e["event"] == "voice_end"]
    require(ready.get("ready") is True, "Recognizer unavailable")
    for record in records:
        size = record["chunks"]
        updates = [r["text"] for r in results[: size + 1]]
        del results[: size + 1]
        require(len(updates) == size + 1, "Incomplete ASR output")
        observed = [
            v for prev, v in itertools.pairwise(["", *updates[:-1]]) if v != prev
        ]
        observed.append(updates[-1])
        expected = [
            e["text"]
            for e in data["events"]
            if e.get("utterance") == record["utterance"]
            and e["event"] in ("voice_partial", "voice_final")
        ]
        require(observed == expected, "Streaming transcript differs from bundled PCM")
    require(not results, "Unexpected ASR output")


if __name__ == "__main__":
    from streamrua.camera.audit import load_public

    recognize(load_public("mixed"))
    print("Verified both WAVs, streaming partials, transcripts and request sources")
