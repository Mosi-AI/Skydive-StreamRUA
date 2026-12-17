"""Offline integrity and causal checks. Never execute code inside a recording."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tarfile
from collections import defaultdict, deque
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path

from ..actions.base import Move, Program
from ..actions.speech import BASE, RATE, Recognizer, read_pcm
from ..bench.recorder import hashfile
from .libero.transport import decode_reply, motion_prefix
from .voice import speech_source, voiced_offset


def check(condition, message):
    if not condition:
        raise ValueError(message)


def clean_pairs(pairs):
    value = dict(pairs)
    check(len(value) == len(pairs), "Duplicate JSON keys")
    return value


def number(s):
    value = float(s)
    check(math.isfinite(value), "Non-finite value in evidence")
    return value


def parse(s):
    return json.loads(
        s, object_pairs_hook=clean_pairs, parse_constant=number, parse_float=number
    )


def read(path):
    return parse(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as source:
        return [parse(line) for line in source]


def verify_tree(root):
    """Hash only files enumerated locally. Never follow paths from a manifest."""
    receipt = root / "hashes.json"
    check(not receipt.is_symlink(), "Linked manifest")
    expected = read(receipt)
    actual = set()
    for path in root.rglob("*"):
        check(not path.is_symlink(), "Link inside recording")
        if path == receipt or path.is_dir():
            continue
        name = path.relative_to(root).as_posix()
        check(
            path.is_file() and name in expected and hashfile(path) == expected[name],
            f"Digest mismatch for {name}",
        )
        actual.add(name)
    check(actual == set(expected), "Evidence missing from disk")
    return hashfile(receipt)


def verify_audio(root, config, recording, requests, reprocess):
    lang = config["lang"]
    check(lang in ("zh", "en"), "Unknown recognizer")
    tuning = recording["recognizer"].get("tuning")
    if tuning is not None:
        check(
            type(tuning) is dict
            and set(tuning) == {"threads", "tail_samples"}
            and type(tuning["threads"]) is int
            and tuning["threads"] in (1, 2, 4)
            and type(tuning["tail_samples"]) is int
            and tuning["tail_samples"] == 11000,
            "Invalid live ASR settings",
        )
    utterances = recording["utterances"]
    audio_requests = [r for r in requests if r.get("source") != "web"]
    check(len(utterances) == len(audio_requests), "ASR/request count differs")
    last = 0
    with ExitStack() as stack:
        if reprocess:
            folder = (
                os.getenv(
                    "STREAMRUA_ASR_EN_DIR",
                    Path(os.getenv("STREAMRUA_HOME", BASE / ".local")) / "asr/en",
                )
                if lang == "en"
                else None
            )
            rec = stack.enter_context(
                closing(
                    Recognizer(
                        model_dir=folder, tuning=recording["recognizer"].get("tuning")
                    )
                )
            )
            check(
                rec.meta["files"] == recording["recognizer"]["files"],
                "Different ASR weights",
            )
        for audio, req in zip(utterances, audio_requests, strict=True):
            ver = req["version"]
            check(
                audio["version"] == ver and audio["text"] == req["text"],
                f"Transcript mismatch v{ver}",
            )
            check(audio["file"] == f"speech/{ver:02d}.wav", "Unexpected audio filename")
            path = root / audio["file"]
            pcm = read_pcm(path)
            if audio.get("input_mode") == "hands-free":
                lead = audio.get("client_buffered_samples")
                trim = audio.get("client_trimmed_samples", 0)
                check(
                    audio["clip"] is None
                    and type(lead) is int
                    and lead in range(960, 3201, 320)
                    and type(trim) is int
                    and 0 <= trim <= lead - 320
                    and len(pcm) >= 2 * (lead - trim),
                    "Invalid microphone buffer metadata",
                )
            check(
                hashfile(path) == audio["sha256"]
                and hashlib.sha256(pcm).hexdigest() == audio["pcm_sha256"],
                "Changed speech",
            )
            start, end, final = (audio[k] for k in ("start", "end", "final"))
            check(
                last < start < end <= final <= req["received"],
                "Unordered ASR timestamps",
            )
            check(
                req.get("speech_start", start) == start
                and req.get("asr_final", req.get("queued")) == final,
                "Shifted speech clock",
            )
            last = final
            if name := audio["clip"]:
                check(
                    Path(name).name == name
                    and pcm == read_pcm(speech_source(lang, name)),
                    "Speech source mismatch",
                )
            cursor = 0
            previous = start
            onset = None
            offset, heard = voiced_offset(pcm)
            for packet in audio["chunks"]:
                n = packet["samples"]
                check(
                    type(n) is int
                    and 0 < n <= RATE
                    and previous <= packet["at"] <= end,
                    "Invalid PCM packet",
                )
                if reprocess:
                    rec.accept(pcm[2 * cursor : 2 * (cursor + n)])
                cursor += n
                if name:
                    check(
                        packet["at"] >= start + cursor * 1_000_000_000 // RATE,
                        "Fixture PCM delivered early",
                    )
                if heard and onset is None and cursor >= offset + RATE // 100:
                    onset = packet["at"]
                previous = packet["at"]
            check(2 * cursor == len(pcm), "Packet count does not match WAV")
            check(
                all(start <= p["at"] <= final for p in audio["parts"]),
                "ASR partial outside recording",
            )
            if "onset_samples" in recording["recognizer"]:
                check(audio.get("onset_ns") == onset, "Early or missing acoustic onset")
            if reprocess:
                check(
                    rec.accept(b"") == req["text"],
                    "Offline ASR disagrees with the runtime transcript",
                )


def verify_steps(steps):
    check(len(steps) >= 2, "No physics steps")
    last_end = 0
    for i, row in enumerate(steps):
        state = row.get("state", row)
        check(
            state["step"] == i and row.get("frame", i) == i, "Step dropped or repeated"
        )
        check(last_end <= row["begin"] <= row["end"], f"Invalid physics clock t={i}")
        check(
            len(state["eef"]) == 3 and len(state["qpos"]) > 0, "Missing proprioception"
        )
        if i:
            check(
                state["action"] is not None and len(state["action"]) > 0,
                "Missing actuator data",
            )
        last_end = row["end"]


def verify_numeric(root, config, events, steps):
    """Re-parse observed deltas, verify decisions and attribute every tick."""
    info = read(root / "environment.json")
    action_type, program_type = Move, Program
    age = config.get("anchor_age", 6)
    if "anchor_age" in config:
        check(
            type(age) is int
            and age in (6, 12)
            and config["scene"] == "robotwin"
            and config.get("anchor")
            and config.get("reuse_frame")
            and config.get("context") == "steer",
            "Invalid historical camera condition",
        )
    check(not config.get("team") or config.get("dual_arm"), "Missing dual-arm settings")
    if config.get("dual_arm"):
        check(
            config["scene"] == "robotwin" and bool(info.get("move_syntax")),
            "Unknown dual-arm protocol",
        )
        from .robotwin.dual_program import DualMove, DualProgram

        action_type, program_type = DualMove, DualProgram
        for i, item in enumerate(steps):
            state = item["state"]
            check(
                len(state.get("right_eef", [])) == 3
                and len(state.get("right_qpos", []))
                == len(state.get("right_qvel", []))
                == 9,
                "Missing right arm feedback",
            )
            if i:
                drive = state["action"]
                check(
                    isinstance(drive, dict)
                    and set(drive) == {"left", "right"}
                    and all(isinstance(drive[arm].get("hold"), bool) for arm in drive),
                    "Missing bimanual action",
                )
    pose6d = config.get("pose6d", False)
    check(type(pose6d) is bool, "Invalid pose selection")
    if pose6d:
        from .pose6 import types_for

        action_type, program_type = types_for(config, info)
    else:
        check(
            not str(info.get("move_syntax", "")).startswith("MOVE6 "),
            "Full pose requires an explicit opt-in",
        )
    # The first pilot required a MOVE before END even after OBSERVE.
    # Determine its protocol from the archived source without executing it.
    with tarfile.open(root / "source.tar.gz", "r:gz") as src:
        member = src.getmember("streamrua/v04/session.py")
        check(member.isfile() and member.size <= 1 << 20, "Invalid source entry")
        with src.extractfile(member) as f:
            observed_end = b"allow_observed_end=" in f.read()
    jobs, chunks, ordered, starts, completed = {}, defaultdict(list), deque(), {}, {}
    accepted, invalid, cancelled = {}, set(), set()
    version = 0
    history = []
    for e in events:
        kind = e["kind"]
        seq = e.get("seq")
        if kind == "request":
            version += 1
            check(e["version"] == version, "Non-sequential request")
            history.append({"version": version, "text": e["text"], "started": []})
        elif kind == "dispatch":
            check(
                seq == len(jobs) + 1 and e["version"] == version > 0,
                "Dispatch without current input",
            )
            folder = root / f"q{seq:03d}"
            doc = read(folder / "input.json")
            if pose6d:
                from .pose6 import ORIENTATION

                check(
                    "\n" + info["move_syntax"] + "\n" in doc["prompt"]
                    and ORIENTATION in doc["prompt"],
                    "Missing full-pose declaration",
                )
            check(
                all(
                    e[k] == doc[k]
                    for k in ("seq", "step", "version", "view", "captured")
                ),
                "Observation log mismatch",
            )
            check(
                hashfile(folder / "input.png") == doc["image_sha256"],
                "Input image mismatch",
            )
            reuse = "reuse_image_seq" in doc
            check(
                ("anchor_age" in config) == ("anchor_age" in doc)
                and doc.get("anchor_age") == config.get("anchor_age")
                and ("anchor_elapsed_ns" in doc)
                == ("anchor_age" in config and bool(doc.get("anchor"))),
                "Unmatched historical camera condition",
            )
            if reuse:
                check(
                    config.get("reuse_frame")
                    and config.get("context") == "steer"
                    and doc.get("anchor")
                    and doc["reuse_image_seq"] == seq - 1
                    and "wire_image" in doc
                    and doc["wire_image"] is None
                    and doc["view"] == 1
                    and e["version"] > 1,
                    "Unexpected text-only turn",
                )
            elif "wire_image" in doc:
                check(
                    config.get("context") == "steer"
                    and doc["wire_image"] == "steer.png"
                    and doc["view"] == 1
                    and e["version"] > 1
                    and doc.get("resume_seq")
                    and hashfile(folder / "steer.png") == doc["wire_sha256"],
                    "Missing or untrusted steering image",
                )
            check(
                e["captured"] <= e["submitted"]
                and e["captured"] <= doc["encoding_begin"] <= doc["encoding_end"],
                "Observation clock mismatch",
            )
            check(
                doc["step"] == steps[e["step"]]["state"]["step"],
                "Observation at missing step",
            )
            if doc.get("anchor"):
                old_step = doc["image_step"]
                check(
                    config.get("anchor")
                    and old_step < e["step"]
                    and (doc.get("wire_image") or reuse)
                    and doc.get("resume_seq") == seq - 1
                    and 0 <= e["started"] - doc["captured"] <= age * 1_000_000_000,
                    "Unknown or expired steering anchor",
                )
                if "anchor_age" in config:
                    elapsed = e["started"] - doc["captured"]
                    check(
                        doc["anchor_elapsed_ns"] == elapsed
                        and f"Image age at dispatch {elapsed / 1e9:.3f} s. "
                        in doc["prompt"],
                        "Incorrectly attributed camera age",
                    )
                old = read(root / f"q{seq - 1:03d}/input.json")
                if reuse:
                    check(
                        "wire_image" not in old
                        and old.get("initial_step") is None
                        and old["image_sha256"] == doc["image_sha256"]
                        and completed.get(seq - 1, {}).get("image_sent") is True,
                        "No trusted full camera input in the previous turn",
                    )
                label = "Previous camera input" if reuse else "Historical thumbnail"
                check(
                    doc["captured"] == old["captured"]
                    and old_step == old.get("image_step", old["step"])
                    and f"{label} from step {old_step}" in doc["prompt"],
                    "Unattributed historical image",
                )
            else:
                check(
                    doc.get("image_step", e["step"]) == e["step"],
                    "Unlabelled old image",
                )
            memory = history if len(history) <= 6 else [history[0], *history[-5:]]
            check(
                json.dumps(memory, ensure_ascii=False, separators=(",", ":"))
                in doc["prompt"],
                "Conversation differs from ASR or started actions",
            )
            check(
                doc["prompt"].endswith(doc["observation"]),
                "Current sensor text missing",
            )
            if doc.get("resume_seq") is not None:
                prior = completed.get(seq - 1, {})
                check(
                    seq > 1
                    and seq - 1 not in invalid
                    and doc["resume_seq"] == seq - 1
                    and prior.get("resume"),
                    "No accepted thread to resume",
                )
            jobs[seq] = (
                version,
                program_type(
                    info["limits"],
                    allow_observed_end=bool(
                        observed_end
                        and history[-1]["started"]
                        and steps[e["step"]]["done"]
                    ),
                ),
            )
        elif kind in ("rejected", "cancel"):
            invalid.add(seq)
            if kind == "cancel":
                cancelled.add(seq)
        elif kind == "worker":
            seq = e["id"]
            v, program = jobs[seq]
            check(seq not in completed and v == e["version"], "Output after completion")
            check(e["at"] <= e["received"] <= e["logged"], "Worker clock mismatch")
            if e["event"] == "delta":
                chunks[seq].append(e["text"])
            if e["event"] in ("finish", "fault"):
                completed[seq] = e.get("turn", {})
                doc = read(root / f"q{seq:03d}/input.json")
                if "reuse_image_seq" in doc and e.get("turn"):
                    check(
                        completed[seq].get("image_sent") is False,
                        "Unexpected image in a history-only edit",
                    )
                if doc.get("resume_seq") is not None and e.get("turn"):
                    check(
                        completed[seq].get("thread")
                        == completed[seq - 1].get("thread"),
                        "Different model thread",
                    )
            if e["stale"]:
                check(
                    v < version or seq in invalid or seq < len(jobs),
                    "Current decision marked stale",
                )
                continue
            check(v == version and seq not in invalid, "Accepted stale inference")
            if e["event"] in ("delta", "finish"):
                try:
                    for line, move in program.feed(
                        e.get("text", ""), final=e["event"] == "finish"
                    ):
                        ordered.append(
                            (
                                seq,
                                len(program.lines) - 1,
                                line,
                                asdict(move) if move else None,
                                e["received"],
                            )
                        )
                except ValueError:
                    invalid.add(seq)
        elif kind == "line":
            record = (seq, e["index"], e["line"], e["move"], e["received"])
            check(
                ordered and ordered.popleft() == record and e["version"] == version,
                "Line differs from streamed output",
            )
            if e["move"]:
                accepted[seq, e["index"]] = e
        elif kind in ("discard", "start"):
            key = seq, e["index"]
            decision = accepted.pop(key, {})
            check(
                decision.get("line") == e["line"]
                and decision["version"] == e["version"],
                "Unattributed or repeated action",
            )
            if kind == "discard":
                continue
            check(
                seq not in invalid and version == e["version"] and seq == len(jobs),
                "New stale action",
            )
            check(config["mode"] != "serial" or seq in completed, "Early serial action")
            check(
                e["step"] + 1 not in starts and decision["received"] <= e["logged"],
                "Duplicate or premature takeover",
            )
            starts[e["step"] + 1] = e
            history[-1]["started"].append(e["line"])
    check(not ordered, "Unlogged model line")
    for seq in jobs:
        check(
            (root / f"q{seq:03d}/output.txt").read_bytes()
            == "".join(chunks[seq]).encode(),
            "Raw stream mismatch",
        )
    active, remaining = None, 0
    for i, step in enumerate(steps[1:], 1):
        if i in starts:
            e = starts[i]
            check(e["interrupted"] == bool(remaining), "Interruption flag mismatch")
            check(
                e["logged"] <= step["begin"] and step["requested"] == e["version"],
                "Early or late command",
            )
            check(
                e["previous"] == (active["version"] if active else 0),
                "Unexpected previous owner",
            )
            active = e
            remaining = action_type.parse(e["line"], info["limits"]).ticks
        check(step["hold"] == (remaining == 0), "Unrecorded hold or unapproved drive")
        remaining = max(remaining - 1, 0)
        check(step["done"] == (remaining == 0), "Tick count differs from raw command")
        for key in ("line", "seq", "index"):
            check(
                step[key] == (active[key] if active else None), f"Unattributed step {i}"
            )
        check(
            step["owner"] == (active["version"] if active else 0),
            "Incorrect control version",
        )
    check(not any(i >= len(steps) for i in starts), "Unobserved movement")
    extra = {}
    if config.get("dual_arm"):
        if pose6d:
            from .robotwin.dual_pose import audit_drives
        else:
            from .robotwin.dual_program import audit_drives

        counts = audit_drives(steps, info["limits"])
        check(sum(counts.values()) == len(starts), "Incorrect number of arm commands")
        extra["arm_commands"] = counts
    return {
        "generations": len(jobs),
        "starts": len(starts),
        "cancellations": len(cancelled),
        **extra,
    }


def verify_native(root, events, steps):
    """Verify exactly which Python a model submitted without running any cell."""
    requests = [e for e in events if e["kind"] == "request"]
    dispatches = {e["seq"]: e for e in events if e["kind"] == "dispatch"}
    prefixes = {
        e["seq"]: e for e in events if e["kind"] == "prefix" and not e.get("stale")
    }
    replies = {e["seq"]: e for e in events if e["kind"] == "reply"}
    cells = rows(root / "cells.jsonl")
    by_seq = defaultdict(list)
    for ordinal, cell in enumerate(cells, 1):
        check(cell["cell"] == ordinal, "Reordered Python execution")
        by_seq[cell["seq"]].append(cell)
    check(
        set(by_seq).issubset(dispatches) and dispatches.keys() == replies.keys(),
        "Unmatched native generation",
    )
    for n, (seq, event) in enumerate(dispatches.items(), 1):
        check(seq == n, "Missing generation")
        folder = root / f"q{seq:03d}"
        inp, reply = read(folder / "input.json"), read(folder / "reply.json")
        check(
            all(inp[k] == event[k] for k in ("step", "seq", "version", "dispatch")),
            "Different Python dispatch",
        )
        check(
            inp["dispatch"] >= requests[inp["version"] - 1]["received"],
            "Premature generation",
        )
        raw = reply["raw"]
        check((folder / "output.txt").read_bytes() == raw.encode(), "Raw reply changed")
        check(
            (folder / "prompt.txt").read_bytes() == reply["prompt"].encode(),
            "Prompt changed",
        )
        check(
            reply["seq"] == seq
            and len(reply["ids"]) == replies[seq]["count"] == len(reply["times"]),
            "Token count mismatch",
        )
        check(
            reply["times"] == sorted(reply["times"])
            and replies[seq]["emitted"] == reply["report"]["done_ns"],
            "Bad token clock",
        )
        for future in requests[event["version"] :]:
            prior = [r["text"] for r in requests[: event["version"]]]
            if not any(future["text"] in text for text in prior):
                check(future["text"] not in reply["prompt"], "Future transcript leaked")
        check(
            requests[inp["version"] - 1]["text"] in reply["prompt"],
            "Current ASR absent from prompt",
        )
        prefix = prefixes.get(seq)
        if prefix:
            check(
                prefix["code"] == motion_prefix(raw)
                and prefix["count"] <= len(reply["ids"]),
                "Fabricated Python prefix",
            )
        try:
            message = decode_reply(raw, complete=reply["complete"])
        except ValueError:
            check(
                "envelope_error" in reply["report"], "Inconsistent native parse error"
            )
            message = {}
        calls = [c["function"] for c in message.get("tool_calls", ())]
        programs = [
            parse(c["arguments"])["code"] for c in calls if c["name"] == "python"
        ]
        expected = deque(programs)
        for i, cell in enumerate(by_seq[seq]):
            check(cell["owner"] == inp["version"], "Wrong Python cell version")
            check(
                cell["begin"] >= inp["dispatch"] and cell["begin"] <= cell["end"],
                "Invalid cell execution time",
            )
            if not i and prefix and cell["code"] == prefix["code"]:
                check(
                    cell["begin"] >= prefix["emitted"],
                    "Cell started before streamed prefix",
                )
                if expected:
                    body = expected.popleft()
                    if body.startswith(cell["code"] + "\n"):
                        tail = body[len(cell["code"]) :]
                        if tail.strip():
                            expected.appendleft(tail)
                continue
            check(cell["begin"] >= replies[seq]["emitted"], "Unconfirmed Python")
            check(
                expected and expected.popleft() == cell["code"],
                "Executed Python differs from model",
            )
    by_index = {}
    version = 0
    for e in events:
        if e["kind"] == "request":
            version += 1
            check(e["version"] == version, "Non-sequential input")
        if e["kind"] == "motion":
            check(e["owner"] == version == e["version"], "New obsolete motion call")
            cell = cells[e["cell"] - 1]
            check(
                cell["seq"] == e["seq"] and cell["begin"] <= e["ns"] <= cell["end"],
                "Motion outside its Python cell",
            )
            check(e["index"] not in by_index, "Reused call")
            check(
                any(
                    c["name"] == e["name"]
                    and e["line"] == f"robot.{e['name']}({c['args']})"
                    for c in cell["calls"]
                ),
                "Motion absent from the executed Python trace",
            )
            by_index[e["index"]] = e
    previous = 0
    for row in steps[1:]:
        e = by_index[row["index"]]
        check(
            row["index"] >= previous
            and e["step"] < row["step"]
            and e["ns"] <= row["begin"],
            "Motion chronology mismatch",
        )
        check(
            all(e[k] == row[k] for k in ("owner", "seq", "cell", "line")),
            "Step detached from model call",
        )
        cell = cells[row["cell"] - 1]
        check(cell["before"] < row["step"] <= cell["after"], "Step outside model cell")
        previous = row["index"]
    return {
        "generations": len(dispatches),
        "cells": len(cells),
        "starts": len(by_index),
        "cancellations": sum(bool(d.get("cancelled")) for d in replies.values()),
    }


def inspect(root: Path, *, reprocess=False):
    receipt = verify_tree(root)
    config = read(root / "config.json")
    events, steps = rows(root / "events.jsonl"), rows(root / "steps.jsonl")
    summary = read(root / "summary.json")
    requests = [e for e in events if e["kind"] == "request"]
    check(requests, "No recognized instruction")
    verify_audio(root, config, read(root / "speech.json"), requests, reprocess)
    verify_steps(steps)
    if config["scene"] == "libero":
        from .libero.audit import analyze

        attribution = verify_native(root, events, steps)
        score = analyze(root) if config.get("command", "run") == "run" else {}
    else:
        from .episode import evaluate

        attribution = verify_numeric(root, config, events, steps)
        score = evaluate(root, config)
    return dict(
        episode=root.name,
        receipt_sha256=receipt,
        scene=config["scene"],
        instructions=len(requests),
        steps=len(steps) - 1,
        **attribution,
        asr_rerun=reprocess,
        recorded_success=summary.get("passed"),
        rescored_success=score.get("passed"),
        integrity=True,
    )
