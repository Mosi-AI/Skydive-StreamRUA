"""Package the measured events of one accepted attempt, in its original timebase."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from streamrua.actions.speech import RATE, read_pcm
from streamrua.bench.recorder import hashfile
from streamrua.v05 import TURNS
from streamrua.v05.audit import (
    _controls,
    _inspect_jobs,
    clock_rows,
    demand,
    load,
    rows,
    timing,
    verify_files,
)
from streamrua.v05.ledger import SOUNDS

CAPTIONS = {
    "libero": [
        "Could you get me the orange juice?",
        "Wait! The milk instead. The tray is still moving.",
    ],
    "twin": [
        "Pass the red bar between hands without setting it down, then put it in the blue tray.",
        "Wait! Make that the orange tray.",
    ],
    "dojo": [
        "Let's tidy up. Lift the white toy car and bring it toward me.",
        "Wait. Put it back where it was, then let go.",
        "Now lift the shampoo so I can see it.",
        "Lay it flat between me and the pen on the right, then let go.",
        "Go back to my first request. Keep holding it.",
    ],
}


def write(path, doc):
    with path.open("x", encoding="utf8") as dest:
        json.dump(doc, dest, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        dest.write("\n")


def union(spans):
    merged = []
    for start, stop in sorted(spans):
        demand(start <= stop, "Inverted interval")
        if merged and merged[-1][1] >= start:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return merged


def overlaps(spans, other):
    """Intersect disjoint monotonic intervals, never add nested waits twice."""
    if not spans or not other:
        return 0
    for group in (spans, other):
        prev = group[0][0]
        for a, b in group:
            demand(prev <= a <= b, "Overlapping intervals within one lane")
            prev = b
    i = j = shared = 0
    while i < len(spans) and j < len(other):
        a, b = spans[i]
        c, d = other[j]
        shared += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return shared


def voices(scene, source, finals, sec):
    result = []
    credits = load(SOUNDS / "credits.json")["clips"]
    for i, event in enumerate(finals, 1):
        wav = source / "audio" / f"{i}.wav"
        utterance = load(wav.with_suffix(".json"))
        credit = credits[f"{scene}/{i}.wav"]
        demand(
            utterance["text"] == event["text"] and credit["sha256"] == hashfile(wav),
            "Wrong speech",
        )
        data = np.frombuffer(read_pcm(wav), "<i2").astype(float)
        stride = RATE // 50
        bars = np.sqrt(
            np.mean(
                np.pad(data, (0, -len(data) % stride)).reshape(-1, stride) ** 2, axis=1
            )
        )
        start = sec(utterance["start_ns"])
        partials = []
        for packet in utterance["packets"]:
            if packet["partial"] and (
                not partials or packet["partial"] != partials[-1][1]
            ):
                partials.append([sec(packet["ready"]), packet["partial"]])
        result.append(
            {
                "v": i,
                "start": start,
                "onset": sec(event["onset_ns"]),
                "end": start + len(data) / RATE,
                "final": sec(event["final_ns"]),
                "zh": credit["text"],
                "en": CAPTIONS[scene][i - 1],
                "asr": event["text"],
                "partials": partials,
                "wave": np.rint(255 * bars / max(1, bars.max())).astype(int).tolist(),
                "sha256": credit["sha256"],
            }
        )
    return result


def sheet(folder, jobs, output):
    """A lossless contact sheet of actual visual inputs, in query order."""
    with Image.open(folder / "queries/0001/image.png") as im:
        width, height = im.size
    count = len(jobs)
    columns = math.ceil(math.sqrt(count))
    atlas = Image.new("RGB", (width * columns, height * math.ceil(count / columns)))
    for i, job in enumerate(jobs):
        with Image.open(folder / f"queries/{job['id']:04d}/image.png") as im:
            demand(
                im.size == (width, height) and im.mode == "RGB",
                "Unexpected sensor layout",
            )
            atlas.paste(im, (i % columns * width, i // columns * height))
    with output.open("xb") as f:
        atlas.save(f, "WEBP", lossless=True, method=3)
    with Image.open(output) as check:
        demand(
            check.convert("RGB").tobytes() == atlas.tobytes(),
            "Observation sheet changed",
        )
    return {
        "cols": columns,
        "width": width,
        "height": height,
        "sha256": hashfile(output),
    }


def run_data(source, report, dest):
    demand(load(report)["success"] is True, "Unverified attempt")
    return _trace(source, report, dest, accepted=True)


def diagnostic_data(source, report, dest):
    """Local LIBERO review only. Never pass a failed take to the gallery."""
    audit = load(report)
    demand(
        audit["scene"] == "libero" and audit["success"] is False,
        "Expected a failed LIBERO audit",
    )
    return _trace(source, report, dest, accepted=False)


def _trace(source, report, dest, *, accepted):
    ticket = load(source / "ticket.json")
    scene = ticket["scene"]
    demand(
        not dest.resolve().is_relative_to(source.resolve()), "Keep recordings sealed"
    )
    count = verify_files(source)
    meta = load(source / "meta.json")
    findings = load(report)
    events = rows(source / "events.jsonl")
    states = rows(source / "states.jsonl")
    finals = [e for e in events if e["event"] == "final"]
    demand(
        findings["success"] is accepted
        and count == findings["files"]
        and findings["scene"] == scene,
        "Unverified attempt",
    )
    demand(
        meta["mode"] == findings["mode"] and len(finals) == TURNS[scene],
        "Unexpected edition",
    )
    queries, times = _inspect_jobs(source, events, finals)
    starts = _controls(events, states, queries, times, finals, meta["mode"])
    demand(
        timing(source, scene, events, states, finals, queries, times)
        == findings["turns"],
        "Timing mismatch",
    )
    zero = next(e for e in events if e["event"] == "speech")["start_ns"]
    end = next(e for e in events if e["event"] == "settled")["ns"]

    def sec(ns):
        return round((ns - zero) * 1e-9, 6)

    jobs, prompts = [], []
    for seq, q in queries.items():
        doc = q["input"]
        workers = [e for e in events if e["event"] == "worker" and e["seq"] == seq]
        begin = next((e["received"] for e in workers if e["kind"] == "begin"), None)
        finish = next((e for e in workers if e["kind"] in ("finish", "fault")), None)
        done = finish["received"] if finish else end
        cancelled = (finish or {}).get("signal_ns")
        sent = (finish or {}).get("interrupt_sent_ns")
        if sent is not None:
            demand(
                cancelled is not None
                and doc["created_ns"] <= cancelled <= sent <= done
                and finish["cancelled"],
                "Invalid interrupt transport clocks",
            )
        if doc["kind"] == "action" and begin:
            prompts.append((begin, done))
        jobs.append(
            {
                "id": seq,
                "v": doc["version"],
                "kind": doc["kind"],
                "sent": sec(doc["created_ns"]),
                "began": sec(begin) if begin else None,
                "end": sec(done),
                "step": doc["image_step"],
                "lane": doc["lane"],
                "previous": doc["previous"],
                "rgb": doc["rgb"],
                "origin": doc["first_rgb"],
                "wire": doc["wire_image"],
                "usage": (finish or {}).get("usage"),
                "prompt": doc["prompt"],
                "raw": q["raw"],
                "cancelled": bool((finish or {}).get("cancelled")),
                "cancel_signal": sec(cancelled) if cancelled is not None else None,
                "interrupt_written": sec(sent) if sent is not None else None,
                "parts": [[sec(received), delta] for received, delta in q["parts"]],
            }
        )
    hz = meta["info"]["hz"]
    first_sample = clock_rows(source, scene, states)
    motion = []
    for s in starts:
        i = s["step"] + 1
        j = i
        while (
            j + 1 < len(states)
            and not states[j + 1]["hold"]
            and (states[j + 1]["seq"], states[j + 1]["index"]) == (s["seq"], s["index"])
        ):
            j += 1
        motion.append(
            {
                "v": s["version"],
                "q": s["seq"],
                "i": s["index"],
                "line": s["line"],
                "ready": sec(times[s["seq"], s["index"]]),
                "start": sec(s["ns"]),
                "first": sec(first_sample[i]),
                "end": sec(states[j]["end"]),
                "step": i,
                "last": j,
                "done": states[j]["done"],
            }
        )
    physical = [(s["begin"], s["end"]) for s in states if not s["hold"]]
    prompts = union(prompts)
    shared = overlaps(prompts, physical)
    controls = []

    def arm(state, prefix):
        return [
            *(round(x * 1000, 3) for x in state[prefix + "eef"]),
            round(state[prefix + "opening_mm"], 3),
        ]

    for row in states:
        state = row["state"]
        joint = state["joints"] if scene == "libero" else state["qpos"]
        controls.append(
            [
                sec(row["end"]) if row["step"] else 0,
                row["step"],
                0 if row["hold"] else row["seq"],
                arm(state, ""),
                arm(state, "right_") if scene == "twin" else None,
                [round(x, 6) for x in joint],
            ]
        )
    events_out = []
    for e in events:
        if e["event"] in ("rejected", "interrupt", "cancel", "discard", "settled"):
            events_out.append(
                {
                    "at": sec(e["ns"]),
                    "step": e["step"],
                    "type": e["event"],
                    "v": e["version"],
                    "q": e.get("seq"),
                    "line": e.get("line"),
                    "reason": e.get("reason"),
                }
            )
    dest.mkdir(exist_ok=True, parents=True)
    audio = voices(scene, source, finals, sec)
    img = sheet(source, jobs, dest / f"{scene}.webp")
    duration = sec(end)
    manifest = {
        "schema": 1,
        "scene": scene,
        "duration": duration,
        "hz": hz,
        "engine": meta["info"]["backend"],
        "fps": 30,
        "attempt": ticket["attempt"],
        "commit": ticket["commit"],
        "model": load(source / "provider.json")[0]["server_model"],
        "source": hashfile(source / "receipts.json"),
        "report": hashfile(report),
        "files": count,
        "speech": audio,
        "requests": jobs,
        "actions": motion,
        "samples": controls,
        "events": events_out,
        "sheet": img,
        "timing": findings["turns"],
        "physics": findings["physics"],
        "obsolete_ticks": findings["obsolete_ticks"],
        "overlap_ns": shared,
        "driving_ns": sum(b - a for a, b in physical),
        "generation_ns": sum(b - a for a, b in prompts),
    }
    output = dest / f"{scene}.json"
    if not accepted:
        manifest["diagnostic"] = True
        manifest["success"] = False
    write(output, manifest)
    print(
        scene,
        len(motion),
        "actions",
        duration,
        "s",
        len(jobs),
        "views",
        output.stat().st_size,
        "bytes",
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "report", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run_data(args.source, args.report, args.out)
