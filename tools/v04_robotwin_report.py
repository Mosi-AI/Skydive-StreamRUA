"""Recompute the Change the Destination study from complete episode folders."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
import tarfile
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from streamrua.bench.audit import integrity, read, require, rows
from streamrua.bench.recorder import hashfile
from streamrua.v04.audit import verify_numeric, verify_steps
from streamrua.v04.robotwin import evaluate
from streamrua.v04.robotwin.score import TURN_DELTA
from streamrua.v04.voice import ONSET_SAMPLES, read_pcm, voiced_offset
from tools.v04_robotwin_replay import _visits, check_clocks


def schedule(*, steering=False, reuse=False, delivery=False):
    """The legacy timing study and separate trials without numeric speed advice."""
    if sum((steering, reuse, delivery)) > 1:
        raise ValueError("Separate the two speech conditions")
    if delivery:
        # Four treatments. Each occupies every position once and follows
        # each other treatment once inside a seed block (Williams design).
        methods = {
            "A": ("stream", "steer"),
            "B": ("serial", "steer"),
            "C": ("stream", "session"),
            "D": ("serial", "session"),
        }
        for seed, order in enumerate(("ABDC", "BCAD", "CDBA", "DACB")):
            for method in order:
                mode, context = methods[method]
                yield {
                    "seed": seed,
                    "lang": ("zh", "en")[seed % 2],
                    "reverse": seed in (1, 2),
                    "mode": mode,
                    "context": context,
                    "brief": False,
                    "gentle": True,
                    "cancel_at": "final",
                    "anchor_enabled": context == "steer",
                    "reuse_frame_enabled": context == "steer",
                    "replicate": 1,
                }
        return
    if steering or reuse:
        for seed in range(4):
            # Alternate steering order in the first design. In the second,
            # each language and destination receives both possible orders.
            first = seed < 2 if reuse else seed % 2 == 1
            for treatment in (first, not first):
                condition = {
                    "seed": seed,
                    "lang": ("zh", "en")[seed % 2],
                    "reverse": seed in (1, 2),
                    "mode": "stream",
                    "context": "steer" if reuse or treatment else "session",
                    "brief": True,
                    "anchor_enabled": reuse or treatment,
                    "cancel_at": "final",
                    "replicate": 1,
                }
                if reuse:
                    condition.update(gentle=True, reuse_frame_enabled=treatment)
                yield condition
        return
    groups = {
        "A": ("stream", "session"),
        "B": ("serial", "session"),
        "C": ("stream", "explicit"),
        "D": ("serial", "explicit"),
    }
    for supplement in (False, True):
        for repeat in (1, 2):
            direction = 1 if repeat == 1 else -1
            for seed in range(4)[::direction]:
                order = "D" if supplement else ("ABC", "BCA", "CAB", "ACB")[seed]
                for group in order[::direction]:
                    mode, context = groups[group]
                    yield {
                        "seed": seed,
                        "lang": ("zh", "en")[seed % 2],
                        "reverse": seed in (1, 2),
                        "mode": mode,
                        "context": context,
                        "replicate": repeat,
                        "supplement": supplement,
                    }


def command(spec):
    args = ["./run.sh", "v04", "run", "robotwin"]
    for key in ("seed", "lang", "mode", "context"):
        args.extend((f"--{key}", str(spec[key])))
    if spec.get("brief"):
        args.append("--brief")
    if spec.get("cancel_at"):
        args.extend(("--cancel-at", spec["cancel_at"]))
    if spec.get("anchor_enabled"):
        args.append("--anchor")
    if spec.get("gentle"):
        args.append("--gentle")
    if spec.get("reuse_frame_enabled"):
        args.append("--reuse-frame")
    if spec["reverse"]:
        args.append("--reverse")
    return " ".join(args)


def mirrors():
    """Reverse both spoken directions on each unchanged reuse-study layout."""
    for trial in schedule(reuse=True):
        if trial["reuse_frame_enabled"]:
            yield {**trial, "reverse": not trial["reverse"]}


def digest(data):
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def source_digest(archive):
    files = {}
    with tarfile.open(archive) as src:
        for file in src:
            require(file.isfile() and file.name not in files, "Invalid source member")
            files[file.name] = hashlib.sha256(src.extractfile(file).read()).hexdigest()
    return digest(files)


def interrupted_start(folder, replacement):
    """Index a pre-simulator interruption without writing inside the raw attempt."""
    files = set()
    for path in folder.rglob("*"):
        require(not path.is_symlink(), "Unexpected linked startup file")
        if path.is_file():
            files.add(path.relative_to(folder).as_posix())
    require(
        files == {"config.json", "source.tar.gz"}, "Startup contains other activity"
    )
    config = read(folder / "config.json")
    source = source_digest(folder / "source.tar.gz")
    require(
        folder.name != replacement.name
        and config == read(replacement / "config.json")
        and source == source_digest(replacement / "source.tar.gz")
        and (replacement / "hashes.json").is_file(),
        "Retry differs from the interrupted startup",
    )
    return {
        "episode": folder.name,
        "retried_as": replacement.name,
        "source_sha256": source,
        "files": {key: hashfile(folder / key) for key in sorted(files)},
        "scope": "Configuration and source archive only. No speech, model response or physical control record.",
    }


def ms(start, end):
    return (
        round((end - start) / 1e6, 3) if start is not None and end is not None else None
    )


def audible_packet(root, record):
    # Older captures also have raw PCM and the arrival time of every packet.
    path = (root / record["file"]).resolve()
    require(path.is_relative_to(root.resolve()), "Speech file outside episode")
    require(hashfile(path) == record["sha256"], "Changed speech bytes")
    pcm = read_pcm(path)
    require(
        hashlib.sha256(pcm).hexdigest() == record["pcm_sha256"], "Changed speech PCM"
    )
    offset, voiced = voiced_offset(pcm)
    samples = 0
    onset = None
    for chunk in record["chunks"]:
        samples += chunk["samples"]
        if voiced and onset is None and samples >= offset + ONSET_SAMPLES:
            onset = chunk["at"]
    require(samples * 2 == len(pcm), "Missing speech samples")
    require(record.get("onset_ns", onset) == onset, "Changed speech onset")
    return onset


def timeline(request, events, steps, clocks, utterance, onset):
    accepted = request["received"]
    version = request["version"]
    current = [e for e in events if e.get("version") == version]
    require(
        utterance["start"] == request["speech_start"]
        and utterance["final"] == request["queued"]
        and utterance["text"] == request["text"]
        and utterance["start"] <= utterance["final"] <= accepted,
        "Unattributed recognized instruction",
    )
    sent = next((e["submitted"] for e in current if e["kind"] == "dispatch"), None)
    worker = next((e["at"] for e in current if e.get("event") == "begin"), None)
    delta = next(
        (e["received"] for e in current if e.get("event") == "delta" and e.get("text")),
        None,
    )
    move = next(
        (e["received"] for e in current if e["kind"] == "line" and e.get("move")), None
    )
    takeover = next((e for e in current if e["kind"] == "start"), None)
    control_step = next(
        (
            i
            for i, row in enumerate(steps)
            if row["owner"] == version and not row["hold"]
        ),
        None,
    )
    control = first_drive = None
    if control_step is not None:
        row = steps[control_step]
        control = row["begin"]
        clock = clocks[control_step - 1]
        first_drive = clock["end_ns"][0]
        require(
            clock["step"] == control_step
            and sent is not None
            and delta is not None
            and move is not None
            and accepted
            <= sent
            <= delta
            <= move
            <= control
            <= first_drive
            <= row["end"],
            "Out-of-order control timing",
        )
    return {
        "clip_to_recognition_ms": ms(utterance["start"], utterance["final"]),
        "audible_to_recognition_ms": ms(onset, utterance["final"]),
        "last_packet_to_recognition_ms": ms(
            utterance["chunks"][-1]["at"], utterance["final"]
        ),
        "end_to_recognition_ms": ms(utterance["end"], utterance["final"]),
        "recognition_to_acceptance_ms": ms(utterance["final"], accepted),
        "dispatch_ms": ms(accepted, sent),
        "dispatch_to_worker_ms": ms(sent, worker),
        "worker_to_delta_ms": ms(worker, delta),
        "first_delta_ms": ms(accepted, delta),
        "dispatch_to_delta_ms": ms(sent, delta),
        "first_move_ms": ms(accepted, move),
        "takeover_ms": ms(accepted, control),
        "first_physics_sample_ms": ms(accepted, first_drive),
        "final_to_control_ms": ms(utterance["final"], control),
        "clip_to_control_ms": ms(utterance["start"], control),
        "audible_to_control_ms": ms(onset, control),
        "active_at_acceptance": bool(
            steps[request["step"]]["owner"]
            and not steps[request["step"]]["hold"]
            and not steps[request["step"]]["done"]
        ),
        "interrupted": takeover["interrupted"] if takeover else None,
    }


def transport(steps, starts, utterance, onset, reverse, *, carrier="left"):
    """Describe the load *before* the new command, independently of its score."""
    takeover = next((i for i, s in starts.items() if s["version"] == 2), None)
    if takeover is None or onset is None:
        return {}
    times = [row["end"] for row in steps]
    audible = bisect_right(times, onset) - 1
    final = bisect_right(times, utterance["final"]) - 1
    require(0 < audible <= final < takeover, "Unexpected order for edit clocks")
    change = starts[takeover]
    old_start = max((i for i in starts if i < takeover), default=0)
    if not old_start:
        return {}
    old = starts[old_start]
    duration = int(old["line"].split()[-1])
    remaining = max(0, duration - (takeover - old_start))
    require(
        change["interrupted"] == (remaining > 0)
        and (not remaining or not steps[takeover - 1]["done"]),
        "Interruption disagrees with the duration of the earlier raw command",
    )
    direction = -1 if reverse else 1

    def advancing(i):
        a, b = (steps[j]["state"] for j in (i - 1, i))
        dx = b["objects"]["red"][0] - a["objects"]["red"][0]
        key = "right_eef" if carrier == "right" else "eef"
        tcp = b[key][0] - a[key][0]
        return min(dx * direction, tcp * direction) > TURN_DELTA

    return {
        "audible_step": audible,
        "asr_final_step": final,
        "moving_at_audible_packet": advancing(audible),
        "moving_at_asr_final": advancing(final),
        "prior_move_ticks": duration,
        "prior_ticks_left_at_takeover": remaining,
        "samples_from_audible_to_handover": takeover - audible,
        "advancing_samples": sum(advancing(i) for i in range(audible, takeover)),
        "prior_hold_ticks": sum(steps[i]["hold"] for i in range(audible, takeover)),
    }


def conversation(events, doc):
    """Verify the model service actually completed the edit in the same thread."""
    resume = doc.get("resume_seq")
    if not resume:
        return False
    turns = {
        e["id"]: e.get("turn", {})
        for e in events
        if e.get("event") == "finish" and not e.get("cancelled")
    }
    a, b = turns.get(resume, {}), turns.get(doc["seq"], {})
    return bool(
        resume + 1 == doc["seq"]
        and a.get("thread")
        and a["thread"] == b.get("thread")
        and a.get("previous_turns", 0) + 1 == b.get("previous_turns")
    )


def selected_arm_timing(steps, request, carrier):
    """Keep the first addressed arm separate from the measured load carrier."""
    if carrier not in ("left", "right"):
        return None
    for sample in steps[1:]:
        state = sample["state"]
        if (
            sample["owner"] == request["version"]
            and not sample["hold"]
            and not state["action"][carrier]["hold"]
        ):
            return {
                "carrier": carrier,
                "control_step": state["step"],
                "accepted_to_control_ms": ms(request["received"], sample["begin"]),
                "line": sample["line"],
            }
    return None


def edit_camera(root):
    """Report actual image age at the first dispatch after a spoken correction."""
    events = rows(root / "events.jsonl")
    dispatches = [e for e in events if e["kind"] == "dispatch"]
    edit = next((e for e in dispatches if e["version"] == 2), None)
    if edit is None:
        return {"episode": root.name, "edit_dispatched": False}
    prior = next(e for e in reversed(dispatches) if e["version"] == 1)
    view = read(root / f"q{edit['seq']:03d}/input.json")
    require(
        view["captured"] == edit["captured"]
        and view["step"] == edit["step"]
        and prior["seq"] + 1 == edit["seq"],
        "Wrong image for the first correction",
    )
    age = edit["started"] - prior["captured"]
    limit = read(root / "config.json").get("anchor_age", 6)
    require(type(limit) is int and limit in (6, 12), "Invalid history limit")
    historical = view.get("anchor", False)
    if historical:
        require(
            0 <= age <= limit * 1_000_000_000
            and edit["captured"] == prior["captured"]
            and view["image_step"] == prior["step"],
            "Expired historical input",
        )
    else:
        require(
            edit["started"] <= edit["captured"] <= edit["submitted"]
            and view.get("image_step", edit["step"]) == edit["step"],
            "Wrong timestamp for fresh image",
        )
    return {
        "episode": root.name,
        "edit_dispatched": True,
        "previous_image_step": prior["step"],
        "previous_image_age_ms": round(age / 1e6, 3),
        "age_over_6s": age > 6_000_000_000,
        "sample_step": edit["step"],
        "actual_image_step": view.get("image_step", edit["step"]),
        "historical": historical,
        "readback_ms": None if historical else ms(edit["started"], edit["captured"]),
        "sent": view.get("wire_image", "input.png"),
    }


def overlap(events, steps):
    """Intersect inference with measured motion on the monotonic host clock."""
    intervals = []
    output = elapsed = cached = inputs = 0
    for event in events:
        if event.get("event") != "finish" or event.get("cancelled"):
            continue
        turn = event.get("turn", {})
        usage = turn.get("usage", {})
        if turn.get("elapsed_ns") and usage.get("outputTokens") is not None:
            elapsed += turn["elapsed_ns"]
            output += usage["outputTokens"]
            cached += usage.get("cachedInputTokens", 0)
            inputs += usage.get("inputTokens", 0)
        dispatch = next(
            e for e in events if e["kind"] == "dispatch" and e["seq"] == event["id"]
        )
        intervals.append((dispatch["submitted"], event["received"]))
    moving = 0
    for a, b in itertools.pairwise(steps):
        m, n = a["state"], b["state"]
        fields = ("", "right_") if "right_eef" in m else ("",)
        if all(
            math.dist(m[p + "eef"], n[p + "eef"]) <= 0.0001
            and abs(m[p + "opening_mm"] - n[p + "opening_mm"]) <= 0.1
            for p in fields
        ):
            continue
        moving += sum(
            max(0, min(b["end"], end) - max(a["end"], begin))
            for begin, end in intervals
        )
    duration = sum(end - begin for begin, end in intervals)
    return {
        "moving_fraction_of_inference": round(moving / duration, 5)
        if duration
        else None,
        "inference_ms": round(duration / 1e6, 3),
        "output_tokens": output if elapsed else None,
        "provider_tokens_per_second": round(output * 1e9 / elapsed, 3)
        if elapsed
        else None,
        "input_tokens": inputs if inputs else None,
        "cached_input_tokens": cached if inputs else None,
    }


def episode(root):
    integrity(root)
    config = read(root / "config.json")
    require(
        config["scene"] == "robotwin" and config["command"] == "run",
        "Expected a RoboTwin spoken trial",
    )
    summary = read(root / "summary.json")
    result = {
        "episode": root.name,
        "hashes_sha256": hashfile(root / "hashes.json"),
        "source_sha256": source_digest(root / "source.tar.gz"),
        "passed": bool(summary.get("passed")),
        **{k: config[k] for k in ("lang", "mode", "seed", "reverse", "model")},
        "context": config.get("context", "explicit"),
        "cancel_at": config.get(
            "cancel_at", "onset" if config.get("context") == "steer" else "final"
        ),
        "brief": config.get("brief", False),
        "anchor_enabled": config.get("anchor", False),
        "reuse_frame_enabled": config.get("reuse_frame", False),
        "gentle": config.get("gentle", False),
    }
    if "error" in summary:
        result["error"] = summary["error"][:300]
    if config.get("dual_arm"):
        result.update(dual_arm=True, team=config.get("team", False))
    if config.get("pose6d"):
        result["pose6d"] = True
    if "anchor_age" in config:
        result["anchor_age"] = config["anchor_age"]
    if config.get("box"):
        result["box"] = True
    if not all(
        (root / name).exists()
        for name in (
            "events.jsonl",
            "steps.jsonl",
            "speech.json",
            "environment.json",
            "physics-clock.jsonl",
        )
    ):
        require(not result["passed"], "Missing records for claimed success")
        return result
    events, steps = rows(root / "events.jsonl"), rows(root / "steps.jsonl")
    clocks = rows(root / "physics-clock.jsonl")
    speech = read(root / "speech.json")
    env = read(root / "environment.json")
    if "opening_speech" in env:
        result["opening_speech"] = env["opening_speech"]
    if "rgbd" in env:
        result["rgbd"] = env["rgbd"]
    if "capture" in env:
        result["capture"] = env["capture"]
    if config.get("gentle"):
        result["direction_control_sha256"] = digest(
            {key: value for key, value in config.items() if key != "reverse"}
        )
    starts = _visits(root, events)
    requests = [e for e in events if e["kind"] == "request"]
    completed = bool(events and events[-1]["kind"] == "completed")
    require(completed or not result["passed"], "Incomplete episode claimed as success")
    if completed or (
        (config.get("dual_arm") or "joint_feedback" in env) and len(steps) > 1
    ):
        verify_steps(steps)
        verify_numeric(root, config, events, steps)
        check_clocks(steps, clocks)
        periods = [ms(a["begin"], b["begin"]) for a, b in itertools.pairwise(steps[1:])]
        result.update(
            verified_physics_times=25 * len(clocks),
            wall_s=round((steps[-1]["end"] - steps[0]["begin"]) / 1e9, 6),
            median_tick_period_ms=median(periods),
            max_tick_period_ms=max(periods, default=None),
            periods_over_120_ms=sum(t > 120 for t in periods),
        )
        options = {"pose6d": config.get("pose6d", False)}
        if config.get("dual_arm"):
            if options["pose6d"]:
                from streamrua.v04.robotwin.dual_pose import audit_drives
            else:
                from streamrua.v04.robotwin.dual_program import audit_drives

            result["arm_selection"] = audit_drives(steps, env["limits"])
            options.update(dual_arm=True, team=config.get("team", False))
            result["completed"] = completed
            first = root / "q001/input.json"
            if first.is_file():
                result["first_prompt_sha256"] = digest(read(first)["prompt"])
        if completed:
            require(
                evaluate(steps, events, config["reverse"], **options) == summary,
                "Changed physical score",
            )
    result.update(
        adapter_revision=env.get("adapter_revision", 1),
        sensor_protocol_revision=env.get("sensor_protocol_revision", 1),
        sensor_protocol_sha256=digest(env["sensor_protocol"]),
        initial_state_sha256=digest(steps[0]["state"]) if steps else None,
        initial_rgb_sha256=steps[0]["rgb"] if steps else None,
        initial_sensor_sha256=hashfile(root / "q001/input.png")
        if (root / "q001/input.png").is_file()
        else None,
        recognizer_sha256=digest(speech["recognizer"]),
        config_sha256=digest(
            {
                k: v
                for k, v in config.items()
                if k not in ("mode", "context", "anchor", "reuse_frame")
            }
        ),
        utterances=[u["sha256"] for u in speech["utterances"]],
        transcripts=[r["text"] for r in requests],
        ticks=max(0, len(steps) - 1),
        moves=len(starts),
        discarded=sum(e["kind"] == "discard" for e in events),
        cancelled=sum(e["kind"] == "cancel" for e in events),
        voice_activity_cancellations=sum(
            e["kind"] == "cancel" and e.get("reason") == "voice_activity"
            for e in events
        ),
        rejected=sum(e["kind"] == "rejected" for e in events),
        stale_starts=sum(
            steps[i]["requested"] != e["version"]
            for i, e in starts.items()
            if i < len(steps)
        ),
        continuing_prior_move_ticks=sum(
            not row["hold"] and 0 < row["owner"] < row["requested"] for row in steps[1:]
        ),
        **overlap(events, steps),
    )
    for request in requests:
        record = next(
            u for u in speech["utterances"] if u["version"] == request["version"]
        )
        onset = audible_packet(root, record)
        result[f"v{request['version']}"] = timeline(
            request, events, steps, clocks, record, onset
        )
        if config.get("dual_arm"):
            support = (
                summary.get("second_transfer", {})
                if request["version"] == 3
                else summary
            )
            result[f"v{request['version']}"]["carrier_control"] = selected_arm_timing(
                steps, request, support.get("carrier")
            )
        if completed and request["version"] == 2:
            result["transport"] = transport(
                steps,
                starts,
                record,
                onset,
                config["reverse"],
                carrier=summary.get("carrier", "left"),
            )
    for event in events:
        if event["kind"] == "dispatch" and event["version"] == 2 and event["view"] == 1:
            folder = root / f"q{event['seq']:03d}"
            if (folder / "input.json").exists():
                view = read(folder / "input.json")
                result["v2"]["anchor_used"] = view.get("anchor", False)
                result["v2"]["resume_requested"] = bool(view.get("resume_seq"))
                result["v2"]["resumed_thread"] = conversation(events, view)
                result["v2"]["encode_ms"] = ms(
                    view.get("encoding_begin"), view.get("encoding_end")
                )
                reused = view.get("reuse_image_seq") is not None
                result["v2"]["image_reused_without_upload"] = reused
                result["v2"]["wire_size"] = (
                    None if reused else view.get("wire_size", view["size"])
                )
                result["v2"]["camera_age_at_submit_ms"] = ms(
                    view["captured"], event["submitted"]
                )
    for key in (
        "checks",
        "speech_step",
        "accepted_step",
        "takeover_step",
        "turn_step",
        "turn_ms",
        "bilateral_substeps",
        "transfer_substeps",
        "max_relative_drift_m",
        "lift_at_speech_m",
        "lift_at_acceptance_m",
        "lift_at_takeover_m",
        "min_finger_impulse_Ns",
        "other_objects",
        "old_direction_travel_m",
        "settled_edge_clearance_m",
        "settled_drift_m",
        "motion",
        "carrier",
        "supported_substeps",
        "inter_arm_contact_substeps",
        "third_speech_step",
        "second_transfer",
    ):
        if key in summary:
            result[key] = summary[key]
    return result


def median(values):
    values = [x for x in values if x is not None]
    return round(statistics.median(values), 3) if values else None


def direction_check(originals, reversals):
    """Match mirrored speech by seed. Keep incomplete and failed trials visible."""
    expected = list(mirrors())
    require(len(reversals) == len(expected), "Need all four mirrored trials")
    candidates = {r["seed"]: r for r in originals if r["reuse_frame_enabled"]}
    pairs = []
    for spec, trial in zip(expected, reversals, strict=True):
        require(
            all(trial[k] == value for k, value in spec.items() if k != "replicate"),
            "Unexpected mirrored condition",
        )
        reference = candidates[trial["seed"]]
        require(reference["reverse"] != trial["reverse"], "Unchanged speech direction")
        fields = (
            "source_sha256",
            "direction_control_sha256",
            "initial_state_sha256",
            "initial_rgb_sha256",
            "initial_sensor_sha256",
            "sensor_protocol_sha256",
            "recognizer_sha256",
        )
        matched = all(
            trial.get(key) and trial[key] == reference.get(key) for key in fields
        ) and all(
            trial.get(key, default) == reference.get(key, default)
            for key, default in (("rgbd", "native"), ("capture", "live"))
        )
        passed = reference["passed"] and trial["passed"]
        if passed:
            require(
                matched
                and all(
                    a != b
                    for a, b in zip(
                        reference["utterances"], trial["utterances"], strict=True
                    )
                ),
                "Missing matched layout or distinct speech in a completed pair",
            )
        pairs.append(
            {
                "seed": trial["seed"],
                "original": reference["episode"],
                "mirror": trial["episode"],
                "same_initial_conditions": matched,
                "both_passed": passed,
            }
        )
    return {"pairs": pairs, "both_passed": sum(p["both_passed"] for p in pairs)}


def delivery_contrasts(blocks):
    """Expose both streaming contrasts and both context contrasts separately."""
    methods = {
        "streaming_under_session": ("stream/session", "serial/session"),
        "streaming_under_steer": ("stream/steer", "serial/steer"),
        "steering_under_stream": ("stream/steer", "stream/session"),
        "steering_under_serial": ("serial/steer", "serial/session"),
        "combined": ("stream/steer", "serial/session"),
    }
    out = {}
    for comparison, (target, reference) in methods.items():
        rows = []
        for (seed, repeat), block in blocks.items():
            fast, base = block[target], block[reference]
            recorded = [fast.get("v2", {}), base.get("v2", {})]
            both = fast["passed"] and base["passed"]
            comparable = all(
                fast.get(key) == base.get(key) and fast.get(key)
                for key in ("utterances", "transcripts")
            )
            row = {
                "seed": seed,
                "replicate": repeat,
                "both_passed": both,
                "matching_speech": comparable,
            }
            for stage in (
                "takeover",
                "first_physics_sample",
                "final_to_control",
                "audible_to_control",
            ):
                a, b = (item.get(stage + "_ms") for item in recorded)
                if comparable and a is not None and b:
                    row[stage + "_reduction_pct"] = round(100 * (1 - a / b), 3)
            rows.append(row)
        measured = [r for r in rows if "takeover_reduction_pct" in r]
        successes = [r for r in measured if r["both_passed"]]
        out[comparison] = {
            "candidate": target,
            "baseline": reference,
            "measured": len(measured),
            "both_passed": len(successes),
            "all_measured_median_pct": median(
                r["takeover_reduction_pct"] for r in measured
            ),
            "both_passed_median_pct": median(
                r["takeover_reduction_pct"] for r in successes
            ),
            "both_passed_audible_median_pct": median(
                r["audible_to_control_reduction_pct"] for r in successes
            ),
            "pairs": rows,
        }
    return out


def study(results, *, steering=False, reuse=False, delivery=False):
    expected = list(schedule(steering=steering, reuse=reuse, delivery=delivery))
    require(
        len(results) == len(expected),
        f"Need all {len(expected)} trials in predeclared execution order",
    )
    require(len({r["source_sha256"] for r in results}) == 1, "Study source changed")
    require(
        all(r["model"] == "gpt-6.3-astra" for r in results),
        "Unexpected study model",
    )
    require(
        len({r.get("rgbd", "native") for r in results}) == 1,
        "Study camera capture mode changed",
    )
    require(
        len({r.get("capture", "live") for r in results}) == 1,
        "Study spectator capture mode changed",
    )
    if delivery:
        require(
            all(
                r.get("capture") == "demand" and r.get("rgbd") == "native"
                for r in results
            ),
            "Expected on-demand spectator and native D435",
        )
    require(len({r["episode"] for r in results}) == len(results), "Duplicate trial")
    blocks = defaultdict(dict)
    groups = defaultdict(list)
    for trial, spec in zip(results, expected):
        require(
            all(
                trial[k] == v
                for k, v in spec.items()
                if k not in ("supplement", "replicate")
            ),
            "Trial order changed",
        )
        key = f"{trial['mode']}/{trial['context']}"
        if reuse:
            key += "/reuse" if trial["reuse_frame_enabled"] else "/thumbnail"
        elif not delivery:
            require(
                not trial["reuse_frame_enabled"] and not trial["gentle"],
                "Unexpected voice or camera condition",
            )
        blocks[trial["seed"], spec["replicate"]][key] = trial
        groups[key].append(trial)
    summaries = {}
    for name, group in groups.items():
        changes = [r.get("v2", {}) for r in group]
        summaries[name] = {
            "n": len(group),
            "passed": sum(r["passed"] for r in group),
            "takeovers": sum(c.get("takeover_ms") is not None for c in changes),
            "interrupted": sum(bool(c.get("interrupted")) for c in changes),
            "resumed_thread": sum(bool(c.get("resumed_thread")) for c in changes),
            "historical_frame": sum(bool(c.get("anchor_used")) for c in changes),
            "text_only_edits": sum(
                bool(c.get("image_reused_without_upload")) for c in changes
            ),
            "stale_starts": sum(r.get("stale_starts", 0) for r in group),
            "discarded": sum(r.get("discarded", 0) for r in group),
            "cancelled": sum(r.get("cancelled", 0) for r in group),
            "command_active_at_recognition": sum(
                bool(c.get("active_at_acceptance")) for c in changes
            ),
            "median_output_tokens_per_s": median(
                r.get("provider_tokens_per_second") for r in group
            ),
            "median_inference_motion_fraction": median(
                r.get("moving_fraction_of_inference") for r in group
            ),
            "median_turn_ms": median(r.get("turn_ms") for r in group),
            "verified_physics_times": sum(
                r.get("verified_physics_times", 0) for r in group
            ),
            "periods_over_120_ms": sum(r.get("periods_over_120_ms", 0) for r in group),
            "longest_tick_period_ms": max(
                (r["max_tick_period_ms"] for r in group if r.get("max_tick_period_ms")),
                default=None,
            ),
            "bilateral_substeps": sum(r.get("bilateral_substeps", 0) for r in group),
            "transfer_substeps": sum(r.get("transfer_substeps", 0) for r in group),
            "moving_at_audible_and_final": sum(
                bool(
                    r.get("transport", {}).get("moving_at_audible_packet")
                    and r["transport"].get("moving_at_asr_final")
                )
                for r in group
            ),
            **{
                "median_" + key: median(c.get(key) for c in changes)
                for key in (
                    "clip_to_recognition_ms",
                    "audible_to_recognition_ms",
                    "last_packet_to_recognition_ms",
                    "recognition_to_acceptance_ms",
                    "dispatch_ms",
                    "encode_ms",
                    "dispatch_to_worker_ms",
                    "worker_to_delta_ms",
                    "dispatch_to_delta_ms",
                    "first_delta_ms",
                    "first_move_ms",
                    "takeover_ms",
                    "first_physics_sample_ms",
                    "final_to_control_ms",
                    "clip_to_control_ms",
                    "audible_to_control_ms",
                )
            },
        }
    pairs = {}
    target = "stream/steer" if steering or delivery else "stream/session"
    if reuse:
        target = "stream/steer/reuse"
    for name in groups:
        if name == target:
            continue
        reductions = []
        comparisons = []
        for (seed, repeat), block in blocks.items():
            baseline, candidate = block[name], block[target]
            for field in (
                "config_sha256",
                "initial_state_sha256",
                "initial_rgb_sha256",
                "initial_sensor_sha256",
                "sensor_protocol_sha256",
                "recognizer_sha256",
            ):
                if field in baseline and field in candidate:
                    require(baseline[field] == candidate[field], f"Changed {field}")
            if not (baseline["passed"] and candidate["passed"]):
                continue
            require(
                baseline["utterances"] == candidate["utterances"],
                "Changed audio stimulus",
            )
            require(
                baseline["transcripts"] == candidate["transcripts"],
                "Different ASR result",
            )

            changes = {}
            for field in (
                "takeover",
                "final_to_control",
                "audible_to_control",
                "clip_to_control",
            ):
                key = field + "_ms"
                ratio = candidate["v2"][key] / baseline["v2"][key]
                changes[field + "_reduction_pct"] = round(100 * (1 - ratio), 3)
            reductions.append(changes["takeover_reduction_pct"])
            comparisons.append(
                {
                    "seed": seed,
                    "replicate": repeat,
                    "baseline": baseline["episode"],
                    "candidate": candidate["episode"],
                    **changes,
                }
            )
        pairs[name] = {
            "both_passed": len(reductions),
            "paired_results": comparisons,
            "median_pct": median(reductions),
            "median_final_to_control_pct": median(
                c["final_to_control_reduction_pct"] for c in comparisons
            ),
            "median_audible_to_control_pct": median(
                c["audible_to_control_reduction_pct"] for c in comparisons
            ),
            "median_clip_to_control_pct": median(
                c["clip_to_control_reduction_pct"] for c in comparisons
            ),
            "faster_in_pairs": sum(x > 0 for x in reductions),
            "over_30_percent_in_pairs": sum(x > 30 for x in reductions),
        }
    return {
        "groups": summaries,
        "candidate": target,
        "paired_results_by_baseline": pairs,
        **({"delivery_contrasts": delivery_contrasts(blocks)} if delivery else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="*")
    parser.add_argument(
        "--interrupted-start",
        type=Path,
        help="Include the interrupted startup before the last full-sentence trial",
    )
    parser.add_argument(
        "--plan", action="store_true", help="Print the fixed trial order, do not run it"
    )
    studies = parser.add_mutually_exclusive_group()
    studies.add_argument(
        "--study",
        action="store_true",
        help="Check fixed order and compare all 32 episodes",
    )
    studies.add_argument(
        "--steering-study",
        action="store_true",
        help="Use the separate 8-episode short-utterance experiment",
    )
    studies.add_argument(
        "--reuse-study",
        action="store_true",
        help="Use the separate 8-episode recent-image reuse experiment",
    )
    studies.add_argument(
        "--delivery-study",
        action="store_true",
        help="Compare four control and context options over 16 explicit spoken placements",
    )
    parser.add_argument(
        "--mirrors",
        action="store_true",
        help="Append four mirrored commands to the reuse experiment",
    )
    args = parser.parse_args()
    if args.interrupted_start and not args.delivery_study:
        parser.error("--interrupted-start requires --delivery-study")
    if args.mirrors and not args.reuse_study:
        parser.error("--mirrors requires --reuse-study")
    options = {
        "steering": args.steering_study,
        "reuse": args.reuse_study,
        "delivery": args.delivery_study,
    }
    if args.plan:
        for spec in schedule(**options):
            print(command(spec))
        if args.mirrors:
            for spec in mirrors():
                print(command(spec))
        return
    if not args.episodes:
        parser.error("Supply at least one episode folder")
    results = [episode(root) for root in args.episodes]
    report = {"episodes": results}
    if args.mirrors:
        report["study"] = study(results[:8], **options)
        report["directions"] = direction_check(results[:8], results[8:])
    elif args.study or any(options.values()):
        report["study"] = study(results, **options)
    if args.delivery_study:
        report["edit_cameras"] = [edit_camera(root) for root in args.episodes]
        if args.interrupted_start:
            report["startup_interruptions"] = [
                interrupted_start(args.interrupted_start, args.episodes[-1])
            ]
    print(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
