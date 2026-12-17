"""Validate archived data without importing or evaluating archived code."""

from __future__ import annotations

import json
import wave
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from ...bench.recorder import hashfile
from . import UPSTREAM, gripper_view, kernels, pose, sam_frame
from .arguments import check_trace
from .audit import read, rows
from .mask_audit import check_anticipation
from .prefix_receipt import check as check_session_prefix
from .session_lookup import ReplyHistory
from .transport import decode_reply
from .validation import (
    HOME_ERROR,
    MOTION_GUIDANCE,
    SEPARATION_GUIDANCE,
    SPEED_ERROR,
    SPEED_GUIDANCE,
    SPEED_REMINDER,
    SPEED_TOOLS,
    valid_speed,
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_hashes(root):
    expected = read(root / "hashes.json")
    actual = {}
    for path in root.rglob("*"):
        require(not path.is_symlink(), "Unexpected symlink in evidence")
        if path.is_file() and path.name != "hashes.json":
            actual[str(path.relative_to(root))] = hashfile(path)
    require(actual == expected, "Evidence manifest differs")
    return len(actual)


def check_packets(turn, pcm):
    from ..voice import ONSET_SAMPLES, voiced_offset

    clock = turn["start"]
    samples = 0
    onset = None
    index, audible = voiced_offset(pcm) if "onset_ns" in turn else (0, False)
    for chunk in turn["chunks"]:
        require(clock <= chunk["at"] <= turn["end"], "Invalid PCM packet time")
        clock = chunk["at"]
        samples += chunk["samples"]
        if onset is None and audible and samples >= index + ONSET_SAMPLES:
            onset = clock
    if "onset_ns" in turn:
        require(
            onset is not None
            and turn["onset_ns"] == onset
            and turn["vad_sample"] == index,
            "Speech onset differs from recorded PCM",
        )


def verify_speech(root, events):
    spoken = read(root / "speech.json")["utterances"]
    requests = [e for e in events if e["kind"] == "request"]
    require(
        all(r["version"] == index for index, r in enumerate(requests, 1)),
        "Request version mismatch",
    )
    audio = [e for e in requests if e.get("source") != "web"]
    require(len(spoken) == len(audio), "Missing ASR record")
    for turn, event in zip(spoken, audio):
        i = event["version"]
        require(turn["version"] == i, "ASR version mismatch")
        require(turn["text"] == event["text"], "ASR text changed")
        require(
            turn["final"] == event["asr_final"] <= event["received"],
            "ASR clock mismatch",
        )
        require(
            turn["start"] < turn["end"] <= turn["final"], "ASR recorded out of order"
        )
        require(turn["file"] == f"speech/{i:02}.wav", "Unexpected recording path")
        path = root / turn["file"]
        require(hashfile(path) == turn["sha256"], "WAV checksum mismatch")
        with wave.open(str(path)) as clip:
            require(clip.getparams()[:3] == (1, 2, 16000), "Expected mono PCM16 16kHz")
            n = clip.getnframes()
            require(
                n == sum(c["samples"] for c in turn["chunks"]), "ASR dropped samples"
            )
            data = clip.readframes(n)
            require(sha256(data).hexdigest() == turn["pcm_sha256"], "PCM changed")
            check_packets(turn, data)
            require(
                turn["end"] - turn["start"] >= n * 62500 - 2_000_000,
                "Accelerated ASR input",
            )
    return requests


def check_transcript(prompt, requests, version):
    """Validate literal ASR history. Repeated turns are valid in an open microphone session."""
    heard = [r["text"] for r in requests[:version]]
    require(heard and heard[-1] in prompt, "Latest ASR transcript missing")
    for event in requests[version:]:
        if event.get("source", "fixture") == "fixture" and event["text"] not in heard:
            require(event["text"] not in prompt, "Future fixture text in model prompt")


def check_resolved_card(sent, prompt, transcript, resolution, focus):
    """The model's answer and recognized history must reach the next policy call unedited."""
    messages = sent["messages"]
    require(
        sent["phase"] == "robot"
        and len(messages) == 2
        and messages[1]["role"] == "user",
        "Missing policy message after interpretation",
    )
    content = messages[1]["content"]
    card = (
        content
        if isinstance(content, str)
        else "\n".join(item["text"] for item in content if item["type"] == "text")
    )
    answer = (
        f"Your current choice of item is {resolution!r}. Use the dialogue for the complete instruction."
        if focus
        else f"Instruction (your resolution of the current user request): {resolution!r}"
    )
    for text in (card, prompt):
        require(transcript in text, "Spoken history missing from policy input")
        require(answer in text, "Model interpretation changed in policy input")


def check_review(config, sent, reply, event, finish):
    """A completed stop decision is the only review text that can finish a task."""
    limit = config.get("review_tokens")
    if limit is not None:
        require(
            type(limit) is int
            and limit > 0
            and config.get("review")
            and sent["limit"] == limit
            and len(reply["ids"]) <= limit,
            "Different review budget",
        )
    if event is not None and (limit is not None or "raw" in event):
        require(
            event.get("raw") == reply["raw"]
            and event.get("token_count") == len(reply["ids"])
            and event.get("complete") is reply["complete"]
            and event.get("cancelled") is reply["cancelled"]
            and event["text"] == reply["message"]["content"].strip()
            and event["version"] == sent["version"],
            "Review differs from model reply",
        )
    if finish is not None:
        require(
            event is not None
            and event["ns"] <= finish["ns"]
            and event["text"] == finish["detail"] == "FINISH"
            and reply["complete"]
            and not reply["cancelled"]
            and not reply["message"].get("tool_calls")
            and reply["message"]["content"].strip() == "FINISH"
            and "envelope_error" not in reply["report"],
            "Review did not authorize completion",
        )


def check_guidance(sent, prompt, config):
    """Only a system instruction can satisfy a prompt switch."""
    phase = sent.get("phase")
    messages = sent.get("messages", [])
    system = (
        messages[0]["content"]
        if messages and messages[0].get("role") == "system"
        else ""
    )
    temporal = phase == "review" and bool(config.get("review_motion"))
    require(
        (gripper_view.GUIDANCE in system) == temporal
        and (not temporal or gripper_view.GUIDANCE in prompt),
        "Mismatched temporal review instruction",
    )
    if phase == "review" and "review_camera_only" in config:
        only = config["review_camera_only"]
        require(
            type(only) is bool
            and config["review"]
            and len(messages) == 2
            and messages[1].get("role") == "user",
            "Unexpected review structure",
        )
        text = messages[1]["content"][0]["text"]
        parts = text.split("\n", 2)
        require(
            len(parts) == 3
            and parts[0].startswith("User history: ")
            and parts[1].startswith("Current instruction: ")
            and parts[2].startswith("Hand XYZ " if only else "Last tool result:\n")
            and "\nHand XYZ " in text
            and (not only or "\nLast tool result:\n" not in text)
            and text in prompt,
            "Mismatched review tool report or state",
        )
    if phase == "robot" and config.get("require_speed"):
        require(
            SPEED_GUIDANCE in system and SPEED_GUIDANCE in prompt,
            "Missing explicit-speed instruction",
        )
        if config.get("explicit_motion"):
            require(
                MOTION_GUIDANCE in system
                and MOTION_GUIDANCE in prompt
                and "the most and the default" not in system,
                "Missing or conflicting motion instruction",
            )
        if config.get("motion_signatures"):
            signatures = [
                line.split("`", 2)[1]
                for line in system.splitlines()
                if line.startswith(("| `robot.goto(", "| `robot.arc("))
            ]
            require(
                config.get("explicit_motion")
                and signatures
                and all("speed=" in item for item in signatures)
                and SPEED_REMINDER in prompt,
                "Inconsistent motion signatures or missing task reminder",
            )
        if config.get("require_pose"):
            symbolic = config.get("pose_signatures", False)
            require(
                config.get("motion_signatures")
                and pose.GUIDANCE in system
                and pose.GUIDANCE in prompt
                and (pose.FIELD_GUIDE if symbolic else pose.REMINDER) in prompt
                and "Angles you leave out" not in system
                and all(
                    "grip=" in item
                    and (
                        ("robot.arc(" in item and "axis=" in item)
                        or (
                            "robot.goto(" in item
                            and all(k + "=" in item for k in pose.ANGLES)
                        )
                    )
                    for item in signatures
                ),
                "Inconsistent explicit-pose instruction",
            )
            if symbolic:
                latest = messages[-1]
                content = latest["content"]
                text = content if isinstance(content, str) else content[0]["text"]
                require(
                    latest["role"] == "user"
                    and text.endswith(pose.FIELD_GUIDE)
                    and text.count(pose.FIELD_GUIDE) == 1
                    and text in prompt
                    and all(
                        pose.FIELDS in item
                        for item in signatures
                        if item.startswith("robot.goto(")
                    ),
                    "Missing complete pose fields on the current actor turn",
                )
    expected = bool(config.get("verify_separation")) and phase in {"robot", "review"}
    require(
        (SEPARATION_GUIDANCE in system) == expected
        and (
            not expected
            or (
                system.count(SEPARATION_GUIDANCE) == 1 and SEPARATION_GUIDANCE in prompt
            )
        ),
        "Mismatched separation instruction",
    )


def check_dialogue(root, events, requests, config):
    width = config.get("session_lookup", 0)
    history = ReplyHistory(width) if width else None
    previous = None
    feedback = {e["seq"]: e for e in events if e["kind"] == "review_feedback"}
    reviews = {e["seq"]: e for e in events if e["kind"] == "review"}
    finish = {e["seq"]: e for e in events if e["kind"] == "finish"}
    require(
        len(reviews) == sum(e["kind"] == "review" for e in events), "Duplicate review"
    )
    prefixes = {e["seq"]: e for e in events if e["kind"] == "prefix"}
    first = {e["seq"]: e["emitted"] for e in events if e["kind"] == "first_token"}
    terminal = {e["seq"]: e for e in events if e["kind"] == "reply"}
    resolutions = [e for e in events if e["kind"] == "resolution"]
    resolution = {e["seq"]: e for e in resolutions}
    require(len(resolution) == len(resolutions), "Duplicate interpretation")
    planned = set()
    turns = {}
    for e in events:
        if e["kind"] != "dispatch":
            continue
        seq, ver = e["seq"], e["version"]
        require(seq == len(turns) + 1, "Broken query order")
        folder = root / f"q{seq:03}"
        sent, reply = read(folder / "input.json"), read(folder / "reply.json")
        require(
            seq == sent["seq"] == reply["seq"] and ver == sent["version"],
            "Query identity mismatch",
        )
        require(
            requests[ver - 1]["received"] <= sent["dispatch"] == e["dispatch"],
            "Early dispatch",
        )
        require(
            ver == len(requests) or sent["dispatch"] < requests[ver]["received"],
            "Stale dispatch",
        )
        prompt, raw = reply["prompt"], reply["raw"]
        if sent.get("phase") == "review":
            check_review(config, sent, reply, reviews.pop(seq, None), finish.get(seq))
        check_guidance(sent, prompt, config)
        check_transcript(prompt, requests, ver)
        transcript = "\n".join(
            f"{i}. {r['text']}" for i, r in enumerate(requests[:ver], 1)
        )
        if sent.get("phase") == "robot" and ver not in planned:
            if ver > 1 and config.get("interpret"):
                decision = resolution.get(seq - 1)
                require(
                    decision
                    and decision["version"] == ver
                    and decision["ns"] <= sent["dispatch"],
                    "New policy input without a model interpretation",
                )
                check_resolved_card(
                    sent,
                    prompt,
                    transcript,
                    decision["text"],
                    config.get("focus", False),
                )
            planned.add(ver)
        previous_review = feedback.get(seq - 1)
        if previous_review and previous_review["version"] == ver:
            require(
                previous_review["text"] in prompt,
                "Missing visual review feedback",
            )
        if seq in feedback:
            require(
                sent["phase"] == "review"
                and reply["complete"]
                and feedback[seq]["version"] == ver
                and feedback[seq]["text"] == reply["message"]["content"].strip()
                and feedback[seq]["text"].startswith("CONTINUE")
                and not reply["message"].get("tool_calls"),
                "Fabricated visual review feedback",
            )
        require(
            prompt == (folder / "prompt.txt").read_text(encoding="utf8"),
            "Prompt mismatch",
        )
        require(
            raw == (folder / "output.txt").read_bytes().decode("utf8"),
            "Output mismatch",
        )
        if sent.get("phase") == "interpret":
            require(
                sent["messages"][1]["content"] == transcript, "ASR history mismatch"
            )
            require(
                not sent["tools"] and len(sent["messages"]) == 2,
                "Unexpected interpretation input",
            )
        ids, times = reply["ids"], reply["times"]
        done = terminal[seq]
        if seq in resolution:
            decision = resolution[seq]
            require(
                sent.get("phase") == "interpret"
                and reply["complete"]
                and not reply["cancelled"]
                and not reply["message"].get("tool_calls")
                and decision["text"] == reply["message"]["content"]
                and decision["version"] == ver
                and done["ns"] <= decision["ns"],
                "Interpretation differs from the model reply",
            )
        worker = reply["report"]
        previous = check_session_prefix(
            previous, sent, reply, config.get("session_prefix", False)
        )
        if history is not None:
            history.verify(sent, reply)
        else:
            require("lookup_history" not in worker, "Unexpected lookup history")
        require(
            sent["dispatch"]
            <= worker["started_ns"]
            <= worker["done_ns"]
            == done["emitted"]
            <= done.get("received_ns", done["ns"])
            <= done["ns"],
            "Worker clock mismatch",
        )
        require(
            reply["cancelled"] == done["cancelled"] and done["count"] == len(ids),
            "Worker reply differs",
        )
        require(
            done.get("cancel_seen_ns") == worker.get("cancel_seen_ns"),
            "Cancellation clock mismatch",
        )
        require(
            first.get(seq) == (times[0] if times else None),
            "First token clock mismatch",
        )
        require(len(ids) == len(times) == len(reply["pieces"]), "Incomplete token log")
        require(times == sorted(times), "Disordered tokens")
        if times:
            require(
                sent["dispatch"] <= times[0] <= times[-1] <= reply["report"]["done_ns"],
                "Token clock mismatch",
            )
        prefix = prefixes.get(seq)
        if prefix:
            require(
                sent.get("phase", "robot") == "robot",
                "Executable prefix outside robot turn",
            )
            header = "<tool_call>\n<function=python>\n<parameter=code>\n"
            require(
                raw[raw.index("<tool_call>") :].startswith(
                    header + prefix["code"] + "\n"
                ),
                "Streamed source differs",
            )
            require(0 < prefix["count"] <= len(times), "Missing streamed token")
            require(
                times[prefix["count"] - 1] <= prefix["emitted"] <= prefix["ns"],
                "Premature Python prefix",
            )
        try:
            decoded = decode_reply(raw, complete=reply["complete"])
        except ValueError:
            require("envelope_error" in reply["report"], "Unreported malformed output")
            decoded = {"content": raw}

        def functions(message):
            return [c["function"] for c in message.get("tool_calls", [])]

        require(
            functions(decoded) == functions(reply["message"]), "Decoded calls differ"
        )
        require(
            decoded["content"] == reply["message"]["content"], "Decoded text differs"
        )
        programs = [
            json.loads(fn["arguments"])["code"]
            for fn in functions(decoded)
            if fn["name"] == "python" and sent.get("phase", "robot") == "robot"
        ]
        if prefix:
            body = prefix["code"]
            if programs:
                require(
                    programs[0] == body or programs[0].startswith(body + "\n"),
                    "Prefix drift",
                )
                programs[0] = programs[0][len(body) :]
            programs.insert(0, body)
        turns[seq] = (ver, [source for source in programs if source.strip()])
    require(feedback.keys() <= turns.keys(), "Review feedback without a query")
    require(not reviews, "Review without a query")
    require(resolution.keys() <= turns.keys(), "Interpretation without a query")
    return turns


def check_tool_windows(events):
    """Attribute every tool call to a received request, including superseded calls.

    Report historical post-acceptance movement directly. Replaying an early
    controller must not erase a delayed stop or mislabel it as a new call.
    """
    latest = None
    opened = {}
    motions = {}
    starts = interrupted = late = 0
    for event in events:
        kind = event["kind"]
        if kind == "request":
            require(
                event["version"] == (1 if latest is None else latest["version"] + 1)
                and event["received"] <= event["ns"],
                "Invalid request order",
            )
            latest = event
        if kind not in ("tool_start", "motion", "tool_end"):
            continue
        require(
            latest
            and event["version"] == latest["version"]
            and latest["ns"] <= event["ns"],
            "Tool event outside the current request",
        )
        index = event["index"]
        if kind == "tool_start":
            starts += 1
            require(
                index == starts and event["owner"] == latest["version"],
                "Invalid tool start",
            )
            opened[index] = event
            continue
        start = opened.get(index)
        require(
            start
            and event["name"] == start["name"]
            and event["seq"] == start["seq"]
            and start["ns"] <= event["ns"]
            and start["step"] <= event["step"],
            "Unmatched tool event",
        )
        if kind == "motion":
            require(
                index not in motions and start["version"] == event["version"],
                "Duplicate or stale motion",
            )
            motions[index] = event
        else:
            del opened[index]
            motion = motions.get(index)
            if motion:
                require(motion["ns"] <= event["ns"], "Motion outside the tool window")
                if motion["version"] != event["version"]:
                    require(
                        motion["ns"] <= latest["received"]
                        and motion["step"] <= latest["step"] <= event["step"],
                        "Interruption outside the active motion",
                    )
                    interrupted += 1
                    late += event["step"] - latest["step"]
    require(not opened, "Unclosed tool call")
    return {
        "tool_calls": starts,
        "motion_calls": len(motions),
        "interrupted_calls": interrupted,
        "prior_owner_steps_after_request": late,
    }


def check_speeds(config, events, cells, trace):
    """Check native results, not just whether rejected text occurs in a prompt."""
    enabled = config.get("require_speed", False)
    explicit = config.get("explicit_motion", False)
    full_pose = config.get("require_pose", False)
    require(
        type(explicit) is bool and (not explicit or enabled is True),
        "Explicit motion requires speed verification",
    )
    require(
        type(full_pose) is bool and (not full_pose or explicit),
        "Explicit pose requires explicit motion verification",
    )
    rejects = [e for e in events if e["kind"] == "validation_rejected"]
    starts = [e for e in events if e["kind"] == "tool_start"]
    require(
        all(
            ("pose_request" in e) == (full_pose and e["name"] in SPEED_TOOLS)
            for e in starts
        ),
        "Inconsistent pose validation",
    )
    if not enabled:
        require(
            not rejects and not any("speed_request" in e for e in starts),
            "Unexpected speed validation",
        )
        return {}
    require(not config.get("historical_speed_hint"), "Conflicting speed settings")
    refused = {e["index"]: e for e in rejects}
    require(len(refused) == len(rejects), "Repeated speed rejection")
    ends = {e["index"]: e for e in events if e["kind"] == "tool_end"}
    motions = {e["index"]: e for e in events if e["kind"] == "motion"}
    applied = {row["index"] for row in trace[1:]}
    ordinals = defaultdict(int)
    checked = dry = pose_checks = pose_rejections = 0
    for start in starts:
        cell = start["cell"]
        ordinal = ordinals[cell]
        ordinals[cell] += 1
        home = explicit and start["name"] == "home"
        if start["name"] not in SPEED_TOOLS and not home:
            require("speed_request" not in start, "Unrelated speed constraint")
            continue
        checked += 1
        i = start["index"]
        end = ends[i]
        item = start.get("speed_request", {})
        require(
            set(item) == {"speed", "dry_run"} and type(item["dry_run"]) is bool,
            "Missing original speed request",
        )
        if home:
            require(item == {"speed": None, "dry_run": False}, "Invalid home request")
        field, reason = "pose", None
        if full_pose and not home:
            pose_checks += 1
            info = start["pose_request"]
            reason = pose.error(start["name"], info)
        if home or not valid_speed(item["speed"]):
            field = "speed"
            reason = HOME_ERROR if home else SPEED_ERROR
        if reason:
            rejection = refused.pop(i, None)
            pose_rejections += field == "pose"
            require(
                rejection
                and rejection.get("field") == field
                and all(
                    rejection[k] == start[k]
                    for k in ("owner", "version", "seq", "cell", "step", "name", "line")
                )
                and start["ns"] <= rejection["ns"] <= end["ns"]
                and cells[cell - 1]["calls"][ordinal].get("error")
                == f"ValueError: {reason}",
                f"Missing or inconsistent Python {field} rejection",
            )
        elif item["dry_run"]:
            dry += 1
        else:
            kwargs = motions.get(i, {}).get("kwargs", {})
            require(
                valid_speed(kwargs.get("speed"))
                and kwargs["speed"] == item["speed"]
                and not kwargs.get("dry_run"),
                "Motion speed changed or missing",
            )
            if full_pose:
                require(
                    info == pose.record(start["name"], motions[i]["args"], kwargs),
                    "Motion pose changed or missing",
                )
            continue
        require(
            i not in motions and i not in applied and start["step"] == end["step"],
            "Motion during a rejected call or reachability check",
        )
    require(not refused, "Unmatched speed rejection")
    return {
        "speed_checks": checked,
        "speed_rejections": len(rejects) - pose_rejections,
        "speed_dry_runs": dry,
        **(
            {"pose_checks": pose_checks, "pose_rejections": pose_rejections}
            if full_pose
            else {}
        ),
    }


def check_control(trace, events, cells, turns):
    motions = {e["index"]: e for e in events if e["kind"] == "motion"}
    starts = {e["index"]: e for e in events if e["kind"] == "tool_start"}
    for index, motion in motions.items():
        require(index in starts, "Motion without a tool call")
        for key in ("cell", "seq", "owner", "line", "name"):
            require(
                starts[index][key] == motion[key],
                "Motion differs from the invoked tool",
            )
    require(
        all(e["owner"] == e["version"] for e in motions.values()),
        "New motion from an obsolete turn",
    )
    ends = {e["index"]: e["ns"] for e in events if e["kind"] == "tool_end"}
    by_cell = defaultdict(list)
    for event in events:
        if event["kind"] == "tool_start":
            by_cell[event["cell"]].append(event)
    for i, cell in enumerate(cells, 1):
        owner, programs = turns[cell["seq"]]
        require(owner == cell["owner"] and i == cell["cell"], "Broken cell lineage")
        require(
            programs and cell["code"] == programs.pop(0),
            "Python differs from raw output",
        )
        issued = [c["name"] for c in by_cell[i]]
        reported = [c["name"] for c in cell["calls"]]
        require(reported[: len(issued)] == issued, "Reported calls differ")
        for call, event in zip(cell["calls"], by_cell[i]):
            line = f"robot.{call['name']}({call['args']})"
            require(line == event["line"], "Arguments differ from the Python kernel")
            require(
                event["seq"] == cell["seq"] and event["owner"] == owner,
                "Wrong calling turn",
            )
    require(
        trace[0]["step"] == 0 and trace[0]["action"] is None,
        "Missing initial observation",
    )
    last = trace[0]
    for i, row in enumerate(trace[1:], 1):
        require(
            i == row["step"] and last["end"] <= row["begin"] <= row["end"],
            "Invalid step sequence",
        )
        motion = motions[row["index"]]
        for name in ("cell", "seq", "owner", "line"):
            require(
                row[name] == motion[name], f"Different source for step {i} field {name}"
            )
        cell = cells[row["cell"] - 1]
        require(
            row["seq"] == cell["seq"] and cell["before"] < i <= cell["after"],
            "Step outside cell",
        )
        require(
            motion["ns"] <= row["begin"] and row["end"] <= ends[row["index"]],
            "Control outside tool call",
        )
        require(
            len(row["action"]) == 7 and all(abs(x) <= 1.000001 for x in row["action"]),
            "Invalid OSC_POSE",
        )
        require(last["owner"] <= row["owner"], "Reactivated obsolete command")
        last = row


def check_readings(config, events, query):
    """Audit visible sensor history against ordered perception calls and dispatch clocks."""
    if not config.get("observations_only"):
        require(not any(e["kind"] == "reading" for e in events), "Unexpected reading")
        return {}
    require(
        config.get("interpret") and not config.get("memory"),
        "Incompatible sensor history configuration",
    )
    starts = {e["index"]: e for e in events if e["kind"] == "tool_start"}
    ends = {e["index"]: e for e in events if e["kind"] == "tool_end"}
    history = []
    sent = set()
    prompts = items = 0
    for event in events:
        if event["kind"] == "reading":
            entry = event["reading"]
            index = entry["index"]
            source, end = starts.get(index), ends.get(index)
            require(
                source
                and end
                and entry["name"] in {"find", "measure", "to_world", "to_pixel"}
                and set(entry) == {"seq", "owner", "step", "index", "name", "result"}
                and all(
                    entry[k] == source[k] == end[k] for k in ("seq", "step", "name")
                )
                and source["owner"]
                == source["version"]
                == entry["owner"]
                == event["version"]
                and entry["step"] == event["step"]
                and source["ns"] <= event["ns"] <= end["ns"]
                and (not history or index > history[-1]["index"])
                and isinstance(entry["result"], str)
                and len(entry["result"]) <= 960 + len(" [truncated]"),
                "Invalid sensor reading source",
            )
            history.append(entry)
        elif event["kind"] == "dispatch" and event["phase"] == "robot":
            version = event["version"]
            if version == 1 or version in sent:
                continue
            sent.add(version)
            visible = history[-4:]
            require(
                all(
                    r["owner"] < version
                    and r["seq"] < event["seq"]
                    and r["step"] <= event["step"]
                    and ends[r["index"]]["ns"] <= event["dispatch"]
                    for r in visible
                ),
                "Sensor reading does not precede the new instruction",
            )
            expected = "# Task card\n\n"
            if visible:
                expected += (
                    "Historical sensor readings only. These are from earlier requests and may be stale. "
                    "Use the current cameras to decide whether they are still relevant.\n"
                )
                expected += "".join(
                    "Request {owner}, step {step}, query {seq}, tool {index} ({name}): {result}\n".format(
                        **r
                    )
                    for r in visible
                )
                expected += "End of historical readings.\n"
                prompts += 1
                items += len(visible)
            expected += "Spoken history (oldest to newest):\n"
            request, prompt = query(event["seq"])
            messages = request["messages"]
            require(
                len(messages) == 2
                and messages[-1]["role"] == "user"
                and messages[-1]["content"][0]["text"].startswith(expected)
                and expected in prompt,
                "Displayed sensor history differs from the recorded tool results",
            )
    return {
        "sensor_readings": len(history),
        "sensor_history_prompts": prompts,
        "sensor_history_items": items,
    }


def check_rejection_stops(config, events, cells, query):
    """Count decoder aborts on rejected prefixes separately from user edits."""
    stops = [e for e in events if e["kind"] == "rejection_stop"]
    if not config.get("return_on_rejection"):
        require(not stops, "Unexpected early rejection stop")
        return {}
    require(
        config["return_on_rejection"] is True
        and config.get("stream") is True
        and config.get("return_errors") is True,
        "Early rejection stops require streaming and error feedback",
    )
    by_seq = defaultdict(list)
    for cell in cells:
        by_seq[cell["seq"]].append(cell)
    prefixes = {e["seq"]: e for e in events if e["kind"] == "prefix"}
    rejected = {e["index"]: e for e in events if e["kind"] == "validation_rejected"}
    speech = {e["seq"] for e in events if e["kind"] == "cancel"}
    terminal = {e["seq"]: e for e in events if e["kind"] == "reply"}
    dispatch = {e["seq"]: e for e in events if e["kind"] == "dispatch"}
    closing = {e["seq"] for e in events if e["kind"] == "cancel_on_close"}
    seen = set()
    cancelled = 0
    for stop in stops:
        seq = stop["seq"]
        refused = rejected.get(stop["index"])
        require(
            seq in prefixes
            and seq not in seen
            and seq not in speech
            and seq in terminal
            and refused
            and len(by_seq[seq]) == 1,
            "Stop without a uniquely rejected prefix",
        )
        seen.add(seq)
        cell = by_seq[seq][0]
        reply = terminal[seq]
        require(
            cell["code"] == prefixes[seq]["code"]
            and cell["error"]
            and cell["before"] == cell["after"] == stop["step"]
            and refused["cell"] == stop["cell"] == cell["cell"]
            and refused["owner"] == stop["version"] == cell["owner"]
            and refused["seq"] == seq
            and refused["ns"]
            <= cell["end"]
            <= stop["requested_ns"]
            <= stop["sent_ns"]
            <= stop["ns"]
            <= reply["ns"],
            "Stop before rejection or execution after rejection",
        )
        if not reply["cancelled"]:
            continue
        notified = reply.get("cancel_seen_ns")
        require(
            notified is not None
            and stop["requested_ns"] <= notified <= reply["emitted"] <= reply["ns"],
            "Missing decoder acknowledgement for rejected call",
        )
        cancelled += 1
        following = dispatch.get(seq + 1)
        if following and following["version"] == cell["owner"]:
            sent, prompt = query(seq + 1)
            feedback = sent["messages"][-1]
            require(
                following["dispatch"] >= reply["ns"]
                and feedback["role"] == "user"
                and isinstance(feedback["content"], str)
                and cell["code"] in feedback["content"]
                and cell["code"] in prompt,
                "Rejected source missing from the next actor input",
            )
    require(
        all(
            seq in seen or seq in speech or seq in closing
            for seq, reply in terminal.items()
            if reply["cancelled"]
        ),
        "Unattributed cancellation",
    )
    return {
        "rejection_stops": len(stops),
        "rejection_cancellations": cancelled,
        "rejection_races": len(stops) - cancelled,
    }


def check_error_feedback(config, events, cells, query):
    """An unhandled cell error must reach the next actor on the same turn."""
    if not config.get("return_errors"):
        return {}
    require(config["return_errors"] is True, "Unexpected actor feedback setting")
    dispatch = {e["seq"]: e for e in events if e["kind"] == "dispatch"}
    finished = {e["seq"] for e in events if e["kind"] == "finish"}
    errors = returned = superseded = terminal = 0
    for cell in cells:
        if not cell["error"]:
            continue
        errors += 1
        seq = cell["seq"]
        require(seq not in finished, "Finish after unseen kernel error")
        followup = dispatch.get(seq + 1)
        if followup is None:
            terminal += 1
            continue
        if followup["version"] != cell["owner"]:
            superseded += 1
            continue
        require(
            followup["phase"] == "robot" and followup["dispatch"] >= cell["end"],
            "Review before actor saw kernel error",
        )
        sent, prompt = query(followup["seq"])
        error = cell["error"].strip()[-2048:]
        # Restrict the match to feedback following the most recent assistant
        # turn. A repeated error higher up in the history is insufficient.
        latest = []
        for message in reversed(sent["messages"]):
            if message["role"] == "assistant":
                break
            if message["role"] in ("tool", "user") and isinstance(
                message["content"], str
            ):
                latest.append(message["content"])
        require(
            error and error in prompt and any(error in text for text in latest),
            "Missing original Python error in actor feedback",
        )
        returned += 1
    return {
        "kernel_errors": errors,
        "returned_errors": returned,
        "superseded_errors": superseded,
        "terminal_errors": terminal,
    }


def check_gripper_views(config, events, trace, query):
    """Verify that the earlier view belongs to the last real gripper call."""
    from .observations import images

    if not config.get("review_motion"):
        return {}
    require(
        config.get("review_motion") is True and config.get("review") is True,
        "Temporal review must be enabled separately",
    )
    previous = None
    count = 0
    for event in events:
        if event["kind"] == "motion" and event["name"] == "gripper":
            previous = event
        if event["kind"] != "dispatch" or event["phase"] != "review":
            continue
        require(
            previous
            and previous["owner"] == event["version"]
            and 0 <= previous["step"] <= event["step"] < len(trace),
            "Unavailable or obsolete gripper observation",
        )
        step = previous["step"]
        measurement = trace[step]
        expected = gripper_view.describe(
            step, measurement["eef"], measurement["opening_mm"], event["step"]
        )
        sent, prompt = query(event["seq"])
        text = sent["messages"][1]["content"][0]["text"]
        captions = [entry["caption"] for entry, _, _ in images(sent)]
        require(
            expected in text
            and expected in prompt
            and len(captions) == 4
            and captions[0].endswith(": agentview at the beginning]")
            and captions[1].endswith(f": agentview at step {step}]")
            and all(
                any(c.endswith(f": {cam} now]") for c in captions[2:])
                for cam in ("agentview", "wrist")
            ),
            "Mismatched temporal gripper view or hand state",
        )
        count += 1
    return {"gripper_views": count}


def check_inspections(root, events):
    """Count only actual tool calls after an in-context observation. Never infer success."""
    from .observations import images

    checks = [e for e in events if e["kind"] == "inspection"]
    if not checks:
        return {}
    dispatches = {e["seq"]: e for e in events if e["kind"] == "dispatch"}
    gripper = {
        e["seq"] for e in events if e["kind"] == "tool_start" and e["name"] == "gripper"
    }
    completed = 0
    measured = before_gripper = 0
    for item in checks:
        seq = item["seq"]
        require(seq in gripper, "Inspection without a gripper call")
        after = dispatches.get(seq + 1)
        if not after or after["version"] != item["version"]:
            continue
        query = read(root / f"q{seq + 1:03}" / "input.json")
        require(
            query["phase"] == "robot"
            and query["step"] == item["step"]
            and query["tools"]
            and item["ns"] <= query["dispatch"],
            "Inspection outside the active conversation",
        )
        views = [entry["caption"] for entry, _, _ in images(query)]
        require(
            len(views) >= 2
            and all(
                any(
                    caption.endswith(f"{cam} at step {item['step']}]")
                    for caption in views[-2:]
                )
                for cam in ("wrist", "agentview")
            ),
            "Missing current cameras after inspection",
        )
        completed += 1
        moved = False
        for event in events:
            # Camera and SAM3 telemetry have no owner. Only actual tool
            # launches can change the action or measurement counts.
            if event["kind"] not in ("motion", "tool_start"):
                continue
            if event["ns"] < query["dispatch"] or event["version"] != item["version"]:
                continue
            if event["kind"] == "motion":
                moved = True
            elif event["name"] == "gripper":
                break
            elif event["name"] == "measure":
                before_gripper += 1
                measured += int(not moved)
                break
    return {
        "inspection_prompts": completed,
        "measure_before_next_motion": measured,
        "measure_before_next_gripper": before_gripper,
    }


def validate_warmup(first, second, timing):
    """Check that worker setup and byte comparison preceded any parallel use."""
    require(
        timing
        and first["begin"] <= timing["preparing"] <= timing["submitted"] <= first["end"]
        and timing["submitted"]
        <= timing["started"]
        <= timing["ready"]
        <= timing["checked"]
        and first["end"]
        <= second["begin"]
        <= timing["awaited"]
        <= timing["checked"]
        <= second["end"],
        "Invalid background wrist interval",
    )


def check_cameras(config, events):
    entries = [e for e in events if e["kind"] == "wrist_warmup"]
    require(config.get("raster_threads", 4) > 0, "Invalid raster thread count")
    if not config.get("background_wrist", False):
        require(not entries, "Unexpected background wrist worker")
        return {}
    require(not config.get("parallel_cameras", False), "Conflicting wrist camera modes")
    observations = [
        e
        for e in events
        if e["kind"] == "sensors" and list(e["rgb"]) == ["agentview", "wrist"]
    ]
    require(
        len(entries) == int(bool(observations)), "Missing or duplicate wrist warmup"
    )
    if not entries:
        return {}
    timing = entries[0]
    first = observations[0]
    # A live session may close after its first pair. The worker must still
    # complete the comparison before its context is destroyed.
    second = (
        observations[1]
        if len(observations) > 1
        else {"begin": first["end"], "end": timing["ns"]}
    )
    require(second["end"] <= timing["ns"], "Wrist log precedes capture")
    validate_warmup(first, second, timing)
    return {
        "wrist_prepare_ns": timing["submitted"] - timing["preparing"],
        "wrist_setup_ns": timing["ready"] - timing["started"],
        "wrist_blocked_ns": max(0, timing["ready"] - timing["awaited"]),
        "wrist_check_ns": timing["checked"] - max(timing["awaited"], timing["ready"]),
    }


def verify(root):
    root = Path(root)
    count = check_hashes(root)
    config = read(root / "config.json")
    require(config["upstream"] == UPSTREAM, "Fast-RUA revision mismatch")
    checkpoint = (
        read(root / "checkpoint.json")
        if "session_lookup" in config or "fused_linear" in config or "fp8" in config
        else {}
    )
    fused = kernels.verify(config, checkpoint)
    precision = kernels.verify_precision(config, checkpoint)
    if "session_lookup" in config:
        width = config["session_lookup"]
        require(
            type(width) is int
            and width == checkpoint.get("session_lookup", 0)
            and (
                width == 0
                or (
                    config["backend"] == "cached"
                    and config["attention"] == "sdpa"
                    and not config["host_embeddings"]
                )
            ),
            "Inconsistent lookup configuration",
        )
    trace, events = (rows(root, name + ".jsonl") for name in ("steps", "events"))
    cells = rows(root, "cells.jsonl") if (root / "cells.jsonl").is_file() else []
    requests = verify_speech(root, events)
    turns = check_dialogue(root, events, requests, config)
    check_control(trace, events, cells, turns)

    def query(seq):
        folder = root / f"q{seq:03}"
        return read(folder / "input.json"), (folder / "prompt.txt").read_text(
            encoding="utf8"
        )

    return {
        "files": count,
        "utterances": sum(e.get("source") != "web" for e in requests),
        "queries": len(turns),
        "cells": len(cells),
        "steps": len(trace) - 1,
        **fused,
        **precision,
        **sam_frame.audit(events, config.get("sam_frame_cache", False)),
        **check_tool_windows(events),
        **check_speeds(config, events, cells, trace),
        **check_trace(root, config, events, cells),
        **check_cameras(config, events),
        **check_readings(config, events, query),
        **check_gripper_views(config, events, trace, query),
        **check_error_feedback(config, events, cells, query),
        **check_rejection_stops(config, events, cells, query),
        **check_anticipation(
            config, events, lambda seq: read(root / f"q{seq:03}/reply.json")
        ),
        **check_inspections(root, events),
    }


def prepare_output(target):
    target = Path(target).resolve()
    require(
        not any((parent / "hashes.json").is_file() for parent in target.parents),
        "Write outside the immutable source recording",
    )
    target.mkdir(parents=True, exist_ok=False)
    return target


def replay(root, capture=None, check_sensors=True, observe=None, camera_reader=None):
    from rua_harness.runtime.records import _plain

    from .grip import Inspection, force_summary
    from .observations import ObservationCheck
    from .world import Witness, advance, open_scene

    root = Path(root)
    info = read(root / "config.json")
    trace = rows(root, "steps.jsonl")
    checks = defaultdict(list)
    inputs = ObservationCheck()
    events = rows(root, "events.jsonl") if check_sensors else []
    if check_sensors:
        for event in events:
            if event["kind"] == "sensors":
                checks[event["step"]].append(event)
    server, _ = open_scene(info["seed"], info["budget"], info.get("layout", "stock"))
    sim = server.sim
    seen = 0
    try:
        witness = Witness(sim)
        inspection = (
            Inspection(witness, info["reverse"], trace[0])
            if info["command"] == "run"
            else None
        )
        for i, row in enumerate(trace):
            if i:
                advance(sim, row["action"])
            for key, value in witness.sample().items():
                require(row[key] == value, f"Physics diverged at step {i} field {key}")
            if inspection:
                inspection.sample(row)
            for expected in checks.pop(i, []):
                cams = list(expected["rgb"])
                sensors = (
                    sim.observe(cams=cams, robot_mask=False)
                    if camera_reader is None
                    else camera_reader(server, cams)
                )
                for key, source in (("rgb", "images"), ("depth", "depth")):
                    require(
                        expected[key]
                        == {
                            cam: sha256(img.tobytes()).hexdigest()
                            for cam, img in sensors[source].items()
                        },
                        f"{key} diverged at step {i}",
                    )
                require(
                    _plain(sensors["cameras"]) == expected["calibration"],
                    f"Camera calibration diverged at step {i}",
                )
                inputs.capture(expected, sensors)
                if observe:
                    observe(seen, expected, sensors)
                seen += 1
            if capture:
                capture(sim, row)
        require(not checks, "Camera step outside episode")
    finally:
        try:
            if camera_reader is not None:
                camera_reader.close()
        finally:
            sim.close()
    return {
        "states_verified": len(trace),
        "sensor_pairs_verified": seen,
        **(inputs.check(root, events) if check_sensors else {}),
        "grip": force_summary(inspection.samples) if inspection else None,
    }
