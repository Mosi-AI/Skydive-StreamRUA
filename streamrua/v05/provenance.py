"""Reconstruct authority from sealed inputs, delivered deltas and physical samples."""

from __future__ import annotations

import hashlib
import importlib
import json
from collections import Counter
from dataclasses import asdict
from itertools import pairwise

from PIL import Image

from ..bench.recorder import hashfile
from .audit import demand, load, rows, verify_files, verify_voice
from .catalog import DEMOS
from .timing import tracks


def rgb_hash(path):
    with Image.open(path) as image:
        return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def _checkpoints(data, turns, error):
    """Verify the compacted prefix and remove proven echoes from this JSON copy."""
    heard = [turn["text"] for turn in turns]
    old = max(0, len(heard) - 32)
    required = {1, *range(max(1, old - 3), old + 1)} if old else set()
    hand = data.get("physical", {})
    parts = hand.get("effectors", {})

    # Only the recorded target for the source turn can exempt a public name.
    # Preserve sensor values and other model text in the future-input scan.
    def name(record, key, source):
        value = record.get(key)
        if (
            source
            and isinstance(value, str)
            and value == turns[source - 1].get("target")
            and any(value in text for text in heard)
        ):
            del record[key]

    name(data, "target", len(turns))
    for part in (hand, *parts.values()):
        for key in ("grasp", "last_release", "failed_grasp"):
            if load := part.get(key):
                origin = load["action"][0]
                demand(type(origin) is int and 0 <= origin <= len(turns), error)
                name(load, "item", origin)
                if key != "failed_grasp" and 0 < origin <= old:
                    required.add(origin)
    retained = data.get("earlier_checkpoints", [])
    demand(isinstance(retained, list) and len(retained) == len(required), error)
    for row, version in zip(retained, sorted(required), strict=True):
        demand(
            isinstance(row, dict)
            and type(row.get("version")) is int
            and row["version"] == version
            and row.get("speech") == heard[version - 1],
            error,
        )
        del row["speech"]

    return old


def _speech_history(q, speech):
    """Verify numbered ASR turns, then scan the rest for premature transcripts.

    Both a continued and a restored thread receive the same explicit history.
    A trusted previous response never substitutes for a missing turn here.
    """
    error = f"Speech history mismatch in query {q['seq']}"
    version = q["version"]
    demand(type(version) is int and 0 <= version <= len(speech), error)
    for i, turn in enumerate(speech, 1):
        demand(
            type(turn["version"]) is int
            and turn["version"] == i
            and isinstance(turn["text"], str)
            and turn["text"].strip()
            and (turn["final_ns"] <= q["created_ns"]) == (i <= version),
            error,
        )
    heard = [turn["text"] for turn in speech[:version]]
    lines = q["prompt"].split("\n")
    start = "Spoken history, earliest to latest (FINAL ASR):"
    end = "Recently started in order, including possible interruptions:"
    demand(lines.count(start) == lines.count(end) == (1 if version else 0), error)
    if version:
        lo, hi = lines.index(start), lines.index(end)
        demand(lo < hi, error)
        # Early stream recordings retained all turns and had no JSON context.
        contexts = [
            i for i in range(hi, len(lines)) if lines[i].startswith('{"request":')
        ]
        demand(len(contexts) <= 1, error)
        old = 0
        if contexts:
            pos = contexts[0]
            data = json.loads(lines[pos])
            demand(
                type(data.get("version")) is int
                and data["version"] == version
                and data["request"] == q["kind"]
                and json.dumps(data, ensure_ascii=False) == lines[pos],
                error,
            )
            old = _checkpoints(data, speech[:version], error)
            lines[pos] = json.dumps(data, ensure_ascii=False)
        expected = "\n".join(
            f"{i}. {text}" for i, text in enumerate(heard[old:], old + 1)
        )
        demand("\n".join(lines[lo + 1 : hi]) == expected, error)
        del lines[lo + 1 : hi]

    echo = "New user instruction: "
    echoes = [i for i, line in enumerate(lines) if line.startswith(echo)]
    if echoes:
        demand(
            version
            and q["kind"] in ("speech", "repair")
            and len(echoes) == 1
            and echoes[0] > lines.index(end),
            error,
        )
        pos = echoes[0]
        expected = (echo + heard[-1]).split("\n")
        demand(lines[pos : pos + len(expected)] == expected, error)
        del lines[pos : pos + len(expected)]
    remainder = "\n".join(lines)
    for turn in speech[version:]:
        text = turn["text"]
        demand(
            text not in remainder
            and json.dumps(text, ensure_ascii=False)[1:-1] not in remainder
            and (text not in q["prompt"] or any(text in prior for prior in heard)),
            error,
        )


def check_input(root, event, speech, queries):
    seq = event["seq"]
    path = root / "queries" / f"{seq:04d}"
    q = load(path / "input.json")
    u = q["version"]
    before = q["previous"]
    demand(
        seq == len(queries) + 1 == q["seq"]
        and u == event["version"]
        and q["kind"] == event["kind"]
        and q["lane"] == event["lane"]
        and q["step"] == event["step"]
        and 0 <= q["image_step"] == event["image_step"] <= q["step"]
        and q["captured_ns"] == event["captured_ns"] <= q["created_ns"]
        and q["created_ns"] == event["sent_ns"] <= event["ns"]
        and q["rgb"] == rgb_hash(path / "image.png")
        and q["sensors"] in q["prompt"]
        and q["encoders"] in q["prompt"]
        and before == event["previous"]
        and (not before or queries[before]["lane"] == q["lane"])
        and q["wire_image"] != event["reused"]
        and (q["wire_image"] or (before and queries[before]["rgb"] == q["rgb"])),
        f"Sensor or stream mismatch for query {seq}",
    )
    if q["first_rgb"]:
        demand(
            q["first_rgb"] == rgb_hash(path / "first.png") == queries[1]["rgb"],
            "Restored an unknown first image",
        )
    _speech_history(q, speech)
    demand((u == 0) == (q["kind"] == "prefill"), "Motion requested before speech")
    return q, (path / "raw.txt").read_text(encoding="utf8")


def trace(root, events, states, speech, read_action):
    queries, recorded, delivered, starts, revocations = {}, {}, {}, {}, {}
    lines, discarded, closed, decisions = {}, set(), set(), {}
    complete, cancelled = set(), set()
    # A buffered line can be committed after several packets have arrived.
    # Recover the prefix at its own receipt, including only complete rows.
    prefixes = {}
    for e in events:
        event, seq = e["event"], e.get("seq")
        key = seq, e.get("index")
        if event == "dispatch":
            q, text = check_input(root, e, speech, queries)
            if q["previous"]:
                demand(q["previous"] in complete, "Unconfirmed prefix")
            queries[seq], recorded[seq], delivered[seq] = q, text, ""
        elif event == "cancel":
            demand(seq in queries, "Cancellation without a request")
            cancelled.add(seq)
            complete.discard(seq)
        elif event == "worker":
            demand(
                seq in queries
                and e["version"] == queries[seq]["version"]
                and e["received"] <= e["ns"]
                and seq not in closed,
                "Late or misattributed packet",
            )
            if e["stale"] or e.get("cancelled") or e["kind"] == "fault":
                cancelled.add(seq)
            if e["kind"] == "delta":
                delivered[seq] += e["text"]
            elif e["kind"] in ("finish", "fault"):
                closed.add(seq)
                if seq not in cancelled and e.get("resume"):
                    complete.add(seq)
            if e["kind"] in ("delta", "finish"):
                prefixes[seq, e["received"]] = (
                    len(delivered[seq]),
                    e["kind"] == "finish",
                )
        elif event in ("decision", "line"):
            demand(
                0 < queries[seq]["version"] == e["version"]
                and seq not in cancelled
                and e["received"] <= e["ns"]
                and (seq, e["received"]) in prefixes,
                "Revoked or unattributed command",
            )
            end, final = prefixes[seq, e["received"]]
            chunks = delivered[seq][:end].split("\n")
            if not final:
                chunks.pop()
            replies = [s.strip() for s in chunks if s.strip()]
            if event == "decision":
                demand(
                    replies and replies[0] == e["mode"] and seq not in decisions,
                    "Unknown policy edit",
                )
                decisions[seq] = e["mode"]
                continue
            demand(
                decisions[seq] in ("REPLACE", "APPEND")
                and key not in lines
                and type(e["index"]) is int
                and 0 <= e["index"] < len(replies) - 1
                and replies[e["index"] + 1] == e["line"],
                "Unattributed motion",
            )
            pose = asdict(read_action(e["line"].removeprefix("GUARD ")))
            demand(
                json.loads(json.dumps(pose, allow_nan=False)) == e["move"],
                "Parser result differs from model line",
            )
            lines[key] = e
        elif event in ("start", "discard", "interrupt"):
            # Cancelling a stream only closes it to new admissions. Committed
            # lines retain their original owner until discarded or interrupted.
            source = lines[key]
            demand(
                e["line"] == source["line"] and key not in discarded,
                "Motion does not match accepted line",
            )
            if event == "interrupt":
                demand(
                    key in starts and e["prior"] == source["version"],
                    "Invalid interruption",
                )
                revocations[key] = e["step"]
            else:
                demand(
                    e["version"] == source["version"] and key not in starts,
                    "Duplicate motion",
                )
                if event == "discard":
                    discarded.add(key)
                else:
                    demand(
                        e["pose"] == source["move"]
                        and e["absolute"] == e["line"].removeprefix("GUARD "),
                        "Altered motion",
                    )
                    starts[key] = e

    demand(
        delivered == recorded and set(queries) == closed, "Incomplete raw model stream"
    )
    demand(set(starts) | discarded == set(lines), "Unaccounted accepted motion")
    executed = set()
    active = None
    for step, r in enumerate(states):
        demand(r["step"] == step and r["begin"] <= r["end"], "Non-contiguous state")
        if r["hold"]:
            active = None
            continue
        key = r["seq"], r["index"]
        start = starts[key]
        demand(
            r["owner"] == start["version"]
            and r["line"] == start["line"]
            and start["ns"] <= r["begin"]
            and step <= revocations.get(key, len(states)),
            "Revoked or unattributed controller tick",
        )
        if key != active:
            demand(
                start["step"] + 1 == step and key not in executed, "Restarted motion"
            )
            executed.add(key)
            active = key
    demand(set(starts) == executed, "Missing physical sample")
    demand(
        all(x["end"] <= y["begin"] for x, y in pairwise(states)), "Overlapping ticks"
    )
    return {
        "requests": len(queries),
        "decisions": dict(Counter(decisions.values())),
        "model_lines": len(lines),
        "executed": len(executed),
        "discarded": len(discarded),
        "interrupts": len(revocations),
        "verified_controls": sum(not r["hold"] for r in states),
        "reused_images": sum(not q["wire_image"] for q in queries.values()),
        "continued_sessions": sum(q["previous"] is not None for q in queries.values()),
        "max_image_age_ms": max(
            (q["created_ns"] - q["captured_ns"]) / 1e6 for q in queries.values()
        ),
    }


def response(events, states, speech, solver_ns):
    result = []
    for voice in speech:
        v = voice["version"]
        end = voice["final_ns"]
        dispatch = next(
            e
            for e in events
            if e["event"] == "dispatch" and e["version"] == v and e["kind"] == "speech"
        )
        token = next(
            (
                e["received"]
                for e in events
                if e["event"] == "worker"
                and e["kind"] == "delta"
                and e["seq"] == dispatch["seq"]
            ),
            None,
        )
        line = next(
            (
                e["received"]
                for e in events
                if e["event"] == "line" and e["version"] == v
            ),
            None,
        )
        tick = next((s for s in states if not s["hold"] and s["owner"] == v), None)
        first = solver_ns(tick["state"]) if tick else None
        if tick:
            demand(
                line and end <= line <= tick["begin"] <= first <= tick["end"],
                "First physical sample not inside the logged tick",
            )
        result.append(
            {
                "version": v,
                "speech_ms": (end - voice["onset_ns"]) / 1e6,
                "ttft_ms": (token - dispatch["sent_ns"]) / 1e6 if token else None,
                "final_to_line_ms": (line - end) / 1e6 if line else None,
                "final_to_tick_ms": (tick["begin"] - end) / 1e6 if tick else None,
                "final_to_solver_ms": (first - end) / 1e6 if first else None,
                "onset_to_solver_ms": (first - voice["onset_ns"]) / 1e6
                if first
                else None,
            }
        )
    return result


def inspect_take(root):
    files = verify_files(root)
    ticket = load(root / "ticket.json")
    opts = ticket["settings"]
    key = opts["task"]
    fixture = DEMOS[key]
    scene = fixture.scene
    demand(
        opts["showcase"]
        and scene == ticket["scene"]
        and ticket["cap"] == ticket["attempt"] == 1,
        "Invalid ticket",
    )
    if (root / "failed.json").exists():
        return {
            "success": False,
            "key": key,
            "files": files,
            "interrupted": load(root / "failed.json"),
        }
    meta = load(root / "meta.json")
    demand(meta["info"]["task_id"] == key and meta["scene"] == scene, "Wrong scene")
    env = importlib.import_module(f"streamrua.v05.{scene}.showcase")
    events = rows(root / "events.jsonl")
    states = rows(root / "states.jsonl")
    speech = verify_voice(
        root,
        scene,
        events,
        clips=fixture.clips,
        count=len(fixture.clips),
        factory=fixture.recognizer,
    )
    evidence = trace(
        root, events, states, speech, lambda line: env.read_action(line, key)
    )
    timeline = tracks(root, events, states, vector=env.motion_vector)
    performance = response(events, states, speech, env.solver_ns)
    score = env.evaluate(root)
    return {
        "success": bool(score["success"]),
        "key": key,
        "scene": scene,
        "files": files,
        "commit": ticket["commit"],
        "source": hashfile(root / "receipts.json"),
        "model": opts["model"],
        "evidence": evidence,
        "score": score,
        "response": performance,
        "metrics": timeline["metrics"],
        "length": timeline["length"],
        "lookahead": sum(e["event"] == "lookahead" for e in events),
        "joins": sum(e["event"] == "blend" and bool(e["accepted"]) for e in events),
        "rejections": sum(e["event"] == "rejected" for e in events),
    }
