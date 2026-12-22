"""Independent voice, policy and control checks. All clocks are from original packets."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from ..actions.speech import Recognizer, read_pcm
from ..bench.recorder import hashfile
from ..shared.voice import voiced_offset
from . import TURNS
from .ledger import SOUNDS


def demand(test, reason):
    if not test:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify_files(folder):
    inventory = load(folder / "receipts.json")
    demand(inventory and "ticket.json" in inventory, "Missing admission record")
    for name, sha in inventory.items():
        item = folder / name
        demand(
            item.resolve().is_relative_to(folder.resolve())
            and item.is_file()
            and not item.is_symlink()
            and hashfile(item) == sha,
            f"Changed evidence {name}",
        )
    actual = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
    demand(
        actual == set(inventory) | {"receipts.json"}, "Unregistered files in recording"
    )
    return len(inventory)


def verify_voice(folder, scene, events, *, count=None, factory=None, clips=None):
    count = TURNS[scene] if count is None else count
    finals = [e for e in events if e["event"] == "final"]
    demand(
        [e["version"] for e in finals] == list(range(1, count + 1)),
        "Missing speech",
    )
    with closing((factory or Recognizer)()) as decoder:
        demand(
            decoder.meta == load(folder / "audio/model.json"),
            "Different ASR configuration",
        )
        for e in finals:
            v = e["version"]
            clip = folder / "audio" / f"{v}.wav"
            sound = read_pcm(clip)
            evidence = load(clip.with_suffix(".json"))
            source = SOUNDS / scene / f"{v}.wav" if clips is None else clips[v - 1]
            demand(
                sound == read_pcm(source)
                and hashlib.sha256(sound).hexdigest() == evidence["pcm_sha256"],
                "Changed audio",
            )
            offset = 0
            onset = None
            start = previous = evidence["start_ns"]
            for packet in evidence["packets"]:
                n = packet["samples"]
                chunk = sound[offset : offset + 2 * n]
                offset += 2 * n
                demand(
                    0 < n <= 640
                    and len(chunk) == 2 * n
                    and previous <= packet["ns"] <= packet["ready"]
                    and packet["ns"] >= start + offset * 1_000_000_000 // 32000,
                    "Audio before arrival",
                )
                if not onset and voiced_offset(chunk)[1]:
                    onset = packet["ns"]
                demand(
                    decoder.accept(chunk) == packet["partial"], "ASR partial mismatch"
                )
                previous = packet["ready"]
            demand(
                offset == len(sound)
                and previous <= evidence["final_ns"] == e["final_ns"]
                and onset == evidence["onset_ns"] == e["onset_ns"]
                and decoder.accept(b"") == evidence["text"] == e["text"],
                "ASR final mismatch",
            )
    return finals


def clock_rows(folder, scene, states):
    if scene == "twin":
        from .twin.feedback import sample_times

        samples = sample_times(folder, states)
        return [samples[0]] + samples[1::25]
    if scene == "dojo":
        return [states[0]["end"]] + [
            r["state"]["profile_ns"]["encoder_samples"][0] for r in states[1:]
        ]
    return [states[0]["end"]] + [
        r["state"]["substeps"][0]["host_ns"] for r in states[1:]
    ]


def _inspect_jobs(folder, events, finals):
    from PIL import Image

    continuous = False
    if (folder / "meta.json").is_file():
        meta = load(folder / "meta.json")
        continuous = meta["scene"] == "libero" and meta["info"].get(
            "continuous_rgbd", False
        )
    queries = {}
    fragments = defaultdict(list)
    line_times = {}
    for event in events:
        if event["event"] == "worker" and event["kind"] == "delta":
            fragments[event["seq"]].append((event["received"], event["text"]))
        if event["event"] == "line":
            line_times[event["seq"], event["index"]] = event["received"]
    for row in (e for e in events if e["event"] == "dispatch"):
        seq = row["seq"]
        path = folder / "queries" / f"{seq:04d}"
        doc = load(path / "input.json")
        raw = (path / "raw.txt").read_bytes().decode("utf8")
        v = row["version"]
        demand(
            seq == len(queries) + 1 == doc["seq"]
            and v == doc["version"]
            and row["image_step"] == doc["image_step"]
            and doc["step"] == row["step"]
            and 0 <= doc["step"] - doc["image_step"] <= (18 if continuous else 0)
            and doc["captured_ns"] <= doc["created_ns"] <= row["ns"],
            "Non-causal query",
        )
        if row["draft"]:
            demand(not row["text"], "Unexpected actuation authority on draft")
            if continuous and doc["kind"] == "anticipate":
                parts = [
                    e
                    for e in events
                    if e["event"] == "partial"
                    and e["version"] == v
                    and e["ns"] <= doc["created_ns"]
                ]
                demand(bool(parts), "No incremental speech before forecast")
                partial = parts[-1]
                audio = load(folder / "audio" / f"{v}.json")
                demand(
                    partial["ready_ns"] <= doc["created_ns"] < finals[v - 1]["final_ns"]
                    and ("Partial ASR (unconfirmed): " + partial["text"] + "\n")
                    in doc["prompt"]
                    and any(
                        p["partial"] == partial["text"]
                        and p["ready"] == partial["ready_ns"]
                        for p in audio["packets"]
                    ),
                    "Unproven incremental speech",
                )
            else:
                demand(doc["kind"] == "prefill", "Unsealed speculative move")
        else:
            final = finals[v - 1]
            demand(
                doc["kind"] == "action"
                and doc["created_ns"] >= final["final_ns"]
                and row["text"] == final["text"]
                and row["text"] in doc["prompt"],
                "Unconfirmed turn",
            )
        for f in finals:
            if f["final_ns"] > doc["created_ns"] and len(f["text"]) >= 3:
                prompt = doc["prompt"]
                if doc["kind"] == "anticipate" and f["version"] == v:
                    prompt = prompt.replace(
                        "Partial ASR (unconfirmed): " + partial["text"] + "\n", "", 1
                    )
                demand(
                    f["text"] not in prompt,
                    "Future transcript leaked into model input",
                )
        with Image.open(path / "image.png") as im:
            demand(
                hashlib.sha256(im.tobytes()).hexdigest() == doc["rgb"], "Altered camera"
            )
        if not doc["wire_image"]:
            old = queries[doc["previous"]]["input"]
            demand(
                old["rgb"] == doc["rgb"] and old["lane"] == doc["lane"],
                "Wrong image context",
            )
        parts = fragments[seq]
        received = "".join(delta for _, delta in parts)
        demand(raw == received, f"Token record mismatch in query {seq}")
        queries[seq] = {
            "input": doc,
            "lines": [line.strip() for line in raw.splitlines() if line.strip()],
            "parts": parts,
            "raw": raw,
        }
    return queries, line_times


def _controls(events, states, queries, times, finals, mode):
    starts = [e for e in events if e["event"] == "start"]
    keys = set()
    prev = None
    for i, r in enumerate(states):
        demand(
            r["step"] == i
            and r["begin"] <= r["end"]
            and (not i or states[i - 1]["end"] <= r["begin"]),
            "Invalid physics clock",
        )
        if r["hold"]:
            demand(r["done"], "Undocumented movement during hold")
            continue
        key = r["seq"], r["index"]
        q = queries[r["seq"]]
        doc = q["input"]
        demand(
            doc["kind"] == "action"
            and r["owner"] == r["version"] == doc["version"]
            and q["lines"][r["index"]] == r["line"]
            and r["begin"] >= times[key] >= finals[r["owner"] - 1]["final_ns"],
            "Missing, early or stale raw command",
        )
        if key != prev:
            demand(len(keys) < len(starts) and key not in keys, "Repeated command")
            start = starts[len(keys)]
            demand(
                (start["seq"], start["index"]) == key
                and start["step"] + 1 == i
                and start["line"] == r["line"]
                and start["ns"] <= r["begin"],
                "Bad command boundary",
            )
            keys.add(key)
        if r["owner"] < len(finals):
            nxt = finals[r["owner"]]
            boundary = nxt["onset_ns" if mode == "stream" else "final_ns"]
            demand(
                r["begin"] < boundary, "Old motion tick issued after the interruption"
            )
        prev = key
    demand(len(starts) == len(keys) > 0, "Lost motion")
    return starts


def timing(folder, scene, events, states, finals, queries, times):
    def ms(a, b):
        return round((a - b) / 1e6, 3)

    clocks = clock_rows(folder, scene, states)
    demand(len(clocks) == len(states), "Missing solver samples")
    results = []
    for f in finals:
        v = f["version"]
        first = next((r for r in states if not r["hold"] and r["owner"] == v), None)
        if first is None:
            raise ValueError(f"No drive for utterance {v}")
        seq = first["seq"]
        lead = queries[seq]
        onset = f["onset_ns"]
        final = f["final_ns"]
        stamp = clocks[first["step"]]
        demand(
            first["begin"] <= stamp <= first["end"], "Solver outside driving interval"
        )
        first_job = next(
            q
            for q in queries.values()
            if q["input"]["version"] == v and q["input"]["kind"] == "action"
        )
        job = first_job["input"]
        first_text = next((t for t, d in first_job["parts"] if d.strip()), None)
        demand(first_text is not None, "Empty policy")
        cut = next(
            (e for e in events if e["event"] == "interrupt" and e["version"] == v), None
        )
        finish = next(
            (
                e["received"]
                for e in events
                if e["event"] == "worker" and e["seq"] == seq and e["kind"] == "finish"
            ),
            None,
        )
        overlap = (
            None if finish is None else ms(max(first["begin"], finish), first["begin"])
        )
        results.append(
            {
                "version": v,
                "speech": f["text"],
                "step": first["step"],
                "seq": seq,
                "line": first["line"],
                "onset_to_final_ms": ms(final, onset),
                "onset_to_interrupt_ms": ms(cut["ns"], onset) if cut else None,
                "final_to_request_ms": ms(job["created_ns"], final),
                "request_to_first_delta_ms": ms(first_text, job["created_ns"]),
                "final_to_first_delta_ms": ms(first_text, final),
                "final_to_line_ms": ms(times[seq, first["index"]], final),
                "final_to_tick_entry_ms": ms(first["begin"], final),
                "final_to_physics_ms": ms(stamp, final),
                "onset_to_physics_ms": ms(stamp, onset),
                "driving_before_reply_end_ms": overlap,
                "camera_age_at_request_ms": ms(
                    lead["input"]["created_ns"], lead["input"]["captured_ns"]
                ),
            }
        )
    return results


def verify_run(directory: Path, scene: str, score):
    base = directory.resolve()
    count = verify_files(base)
    top = load(base / "meta.json")
    demand(
        top["scene"] == scene == load(base / "ticket.json")["scene"], "Scene mismatch"
    )
    states, events = rows(base / "states.jsonl"), rows(base / "events.jsonl")
    finals = verify_voice(base, scene, events)
    queries, times = _inspect_jobs(base, events, finals)
    starts = _controls(events, states, queries, times, finals, top["mode"])
    timeseries = timing(base, scene, events, states, finals, queries, times)
    physics = score(base)
    return {
        "scene": scene,
        "mode": top["mode"],
        "success": physics["success"],
        "scope": "Custom task. One physical run. Speech comes from the recorded PCM.",
        "clock": "First native solver sample under the new drive",
        "files": count,
        "commands": len(starts),
        "obsolete_ticks": 0,
        "replayed_asr": True,
        "turns": timeseries,
        "physics": physics,
    }
