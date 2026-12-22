"""Offline checks for handoff. Only this scorer reads hidden physical outcomes."""

from __future__ import annotations

import hashlib
import json
import math

from ....actions.speech import read_pcm
from ....bench.recorder import hashfile
from ....shared.libero.audit import JUICE, MILK
from ....shared.voice import voiced_offset
from ...audit import demand, load, rows, verify_files, verify_voice
from ...ledger import SOUNDS, handoff_predecessor
from ...provenance import response, rgb_hash, trace
from ...runtime.monitor import MAX_AGE_NS
from .. import showcase
from ..motion import parse
from ..review import VERDICTS, review_images
from ..score import _measurements, _physics
from . import (
    EFFORT,
    KEY,
    LUNA,
    PATROL_LIMIT,
    PLANNER_LIMIT,
    REPAIR_LIMIT,
    REVIEW_LIMIT,
    USER_FILES,
)


def _voice(root, events, settings):
    finals = [e for e in events if e["event"] == "final"]
    # The hardware listener numbers recordings, not task versions.
    clips = (SOUNDS / USER_FILES[0], root / "audio/2.wav", SOUNDS / USER_FILES[1])
    demand([hashfile(p) for p in clips] == settings["voices"], "Changed speech fixture")
    verify_voice(
        root, "libero", [dict(e, version=e["turn_id"]) for e in finals], count=3, clips=clips
    )
    return finals


def _answers(root, events, finals):
    captions = {e["reply_id"]: e for e in events if e["event"] == "caption"}
    outputs = [e for e in events if e["event"] == "playback"]
    demand(list(captions) == [e["reply_id"] for e in outputs], "Unaccounted reply")
    answers = []
    for out in outputs:
        number = out["reply_id"]
        caption = captions[number]
        demand(
            all(out[k] == caption[k] for k in ("turn_id", "version", "kind", "output")),
            "Wrong answer owner",
        )
        user = finals[out["turn_id"] - 1]
        data = read_pcm(root / f"answers/{number}.wav") if out["samples"] else b""
        pos = 0
        first = last = None
        previous = caption["ns"]
        for start, end, samples in out["intervals"]:
            demand(previous <= start < end <= out["ns"], "Overlapping reply chunks")
            previous = end
            chunk = data[pos : pos + samples * 2]
            pos += samples * 2
            # Measure the consumed prefix, including a partially played final clause.
            offset, voiced = voiced_offset(chunk)
            if voiced:
                first = first or start + offset * 62500
                while voiced:
                    last = min(end, start + (offset + 160) * 62500)
                    offset, voiced = voiced_offset(chunk, offset + 160)
        demand(pos == len(data) == out["samples"] * 2, "Invalid output duration")
        speaker = out["output"] == "speaker" and first is not None
        interrupt = None
        if speaker and out["turn_id"] < len(finals):
            onset = finals[out["turn_id"]]["onset_ns"]
            if first <= onset <= last:
                interrupt = (last - onset) / 1e6
        answers.append(
            {
                "turn_id": out["turn_id"],
                "kind": out["kind"],
                "caption": caption["text"],
                "output": out["output"],
                "sent_to_speaker": speaker,
                "samples": out["samples"],
                "recorded_ms": out["samples"] / 16,
                "first_voiced_ms_after_final": (first - user["final_ns"]) / 1e6 if first else None,
                "cancelled": out["cancelled"],
                "completed_clauses": out["completed_clauses"],
                "error": out["error"],
                "final_to_output_ms": (first - user["final_ns"]) / 1e6 if speaker else None,
                "interruption_ms": interrupt,
            }
        )
    return answers


def _reply_chain(events, limit, *, uncapped=False, gate=None):
    """Trace captions back to one live model request, including explicit abstentions."""
    from ...runtime.dialogue import OFFER, TTL_NS, contact_facts, lifetime, turn_evidence
    from ...runtime.jev import distribution
    from . import REPLY_LIMIT as LIMIT

    def contact(data):
        hand = data["physical"]
        return tuple(
            hand[k] for k in ("contact", "drive", "grasp", "last_release", "released_at_mm")
        )

    if uncapped and limit is None:
        limit = math.inf
    else:
        demand(type(limit) is int and 0 <= limit <= LIMIT, "Invalid reply budget")
    requested, accepted, drops = {}, {}, {}
    turn = listening = final = admitted = None
    bound = set()
    gates = []
    proof = active = None
    heard = []
    instructions = []
    rulings, captions, completed = {}, {}, {}
    spoken = set()
    for e in events:
        tag = e["event"]
        if tag == "onset":
            turn = None
            listening = e["turn_id"], e["version"]
        elif tag == "final":
            listening = None
            final = e
            turn = e["turn_id"], e["version"]
            heard.append(e["text"])
            if e.get("intent") != "progress":
                instructions.append(e["text"])
        elif tag == "astra_final_request":
            rulings[e["seq"]] = e["exposures"]
        elif tag == "result_confirmed" and e.get("authority") == "astra":
            proof = e
        elif tag == "playback":
            if e["samples"] and not (e["cancelled"] or e["error"]):
                completed[captions[e["reply_id"]]] = e["ns"]
        elif tag == "reply_gate":
            data = json.loads(e["prompt"])
            choice = e["choice"]
            demand(
                gate == "jev"
                and data["event"] == "wait"
                and not data["confirmed"]
                and e["submitted_ns"] <= e["ns"]
                and (
                    e["drop"]
                    or (
                        choice == "OFFER"
                        and turn == (e["turn_id"], e["version"])
                        and data["speech"] == heard[-6:]
                        and e["ns"] - e["submitted_ns"] <= TTL_NS
                    )
                ),
                "Unattributed Jev speech gate",
            )
            if choice:
                distribution({"decision": choice, "probabilities": e["scores"]}, OFFER["criteria"])
            admitted = None if e["drop"] else e
            gates.append(
                {
                    "step": e["step"],
                    "choice": choice,
                    "drop": e["drop"],
                    "elapsed_ms": round((e["ns"] - e["submitted_ns"]) / 1e6, 3),
                }
            )
        elif tag == "reply_request":
            n = e["number"]
            data = json.loads(e["prompt"])
            owner = data["execution"]["owner"]
            preview = e["reason"] == "listening"
            if preview:
                hand = data["physical"]
                sent = json.loads(e.get("model_prompt", "null"))
                demand(
                    gate == "jev"
                    and not data["confirmed"]
                    and not data["facts"]
                    and hand["contact"] in ("contact", "carrying", "free")
                    and not data["execution"]["paused"]
                    and sent
                    == {
                        "event": "listening",
                        "confirmed": False,
                        "physical": {
                            "contact": hand["contact"],
                            "drive": hand["drive"],
                            "grasp_action": hand["grasp"]["action"] if hand["grasp"] else None,
                        },
                    }
                    and n <= limit - 2,
                    "Unattributed contact draft",
                )
            if gate == "jev" and e["reason"] == "wait":
                demand(
                    admitted
                    and e["prompt"] == admitted["prompt"]
                    and e["submitted_ns"] == admitted["submitted_ns"]
                    and admitted["ns"] <= e["ns"],
                    "Wait did not pass the speech gate",
                )
                admitted = None
            demand(
                active is None
                and n == len(requested) + 1 <= limit - (e["reason"] != "result")
                and (e["turn_id"], e["version"]) == (listening if preview else turn)
                and data["speech"] == heard[-6:]
                and owner["version"] == e["version"]
                and data["event"] == e["reason"]
                and ("ttl_ns" not in e or e["ttl_ns"] == lifetime(data))
                and data["physical"]["step"] <= e["step"]
                and e["submitted_ns"] <= e["ns"],
                "Unaffiliated or overlapping reply request",
            )
            previous = data.get("last_completed")
            demand(
                not previous or previous in completed and completed[previous] <= e["submitted_ns"],
                "Unplayed speech reused as completed",
            )
            decision = data["facts"].get("adjudication")
            if decision is not None:
                demand(
                    data["confirmed"]
                    and proof
                    and proof["seq"] in rulings
                    and decision
                    == {
                        "verdict": "KEEP",
                        "instructions": instructions,
                        "item": proof["target"],
                        "exposures": rulings[proof["seq"]],
                    },
                    "Unsubstantiated speech adjudication",
                )
            if data["confirmed"]:
                demand(
                    proof
                    and e["reason"] == "result"
                    and data["facts"]["authority"] == "astra"
                    and proof["seq"] == data["facts"]["seq"]
                    and proof["version"] == e["version"]
                    and proof["key"] == owner
                    and proof["target"] == data["intent"],
                    "Speech lacks an Astra result",
                )
            requested[n] = e, data
            active = n
        elif tag == "reply_bound":
            n = e["number"]
            demand(active == n and n not in bound, "Unknown or reused contact draft")
            req, data = requested[n]
            current = json.loads(e["prompt"])
            demand(
                req["reason"] == "listening"
                and turn == (e["turn_id"], e["version"]) == (req["turn_id"], req["version"])
                and req["ns"] <= final["ns"] <= e["ns"] <= req["submitted_ns"] + TTL_NS
                and final["intent"] == "progress"
                and current["event"] == "speech"
                and current["facts"] == {"intent": "progress", "edit": "KEEP"}
                and not current["confirmed"]
                and current["speech"] == heard[-6:]
                and current["intent"] == data["intent"]
                and current["physical"] == final["physical"]
                and not current["execution"]["paused"]
                and contact(data) == contact(current),
                "Draft lacks a live question or continuous contact",
            )
            bound.add(n)
            if "evidence_ns" in e:
                demand(
                    final["ns"] <= e["evidence_ns"] <= e["ns"]
                    and e.get("ttl_ns") == TTL_NS,
                    "Invalid contact verification window",
                )
                req = dict(req, submitted_ns=e["evidence_ns"], ttl_ns=TTL_NS)
            requested[n] = dict(req, reason="speech"), current
        elif tag == "reply_result":
            n = e["number"]
            demand(active == n, "Reply missing a pending request")
            req, data = requested[n]
            active = None
            demand(
                req["ns"] <= e["ns"]
                and req["turn_id"] == e["turn_id"]
                and req["reason"] == e["reason"],
                "Mismatched reply",
            )
            if e["drop"]:
                demand(not e["text"] and not e["verified"], "Rejected speech leaked")
                drops[e["drop"]] = drops.get(e["drop"], 0) + 1
                continue
            grip_only = e["evidence"] == ["grip"]
            demand(
                (e["turn_id"], e["version"]) == turn
                and e["version"] == req["version"]
                and e["verified"]
                and e.get("contact_only", False) == (n in bound or grip_only)
                and (not grip_only or (
                    req["reason"] == "speech" and data.get("grip") == contact_facts(data)
                ))
                and req["reason"] != "listening"
                and (n not in bound or e["evidence"] == ["physical"])
                and 0 < len(e["text"]) <= 48
                and e["text"].strip()
                and e["text"].isprintable()
                and e["evidence"]
                and set(e["evidence"]) <= data.keys()
                and (
                    e.get("turn_only", False) is False
                    or e["turn_only"] is True
                    and turn_evidence(data, e["evidence"])
                )
                and e["ns"] - req["submitted_ns"] <= req.get("ttl_ns", TTL_NS),
                "Unverified or expired reply",
            )
            accepted[n] = e
        elif tag == "caption":
            if "reply_id" in e:
                captions[e["reply_id"]] = e["text"]
            n = e["evidence"].get("generation")
            demand(n in accepted and n not in spoken, "Caption without a unique model reply")
            result = accepted[n]
            captured = requested[n][1]["execution"]["owner"]
            current = e["evidence"]["execution"]
            demand(
                e["text"] == result["text"]
                and e["kind"] == result["reason"]
                and (e["turn_id"], e["version"]) == turn == (result["turn_id"], result["version"])
                and e["step"] == result["step"]
                and e["ns"] >= result["ns"]
                and current["episode"] == captured["episode"]
                and current["version"] == captured["version"]
                and (
                    contact(requested[n][1]) == contact(e["evidence"])
                    if result.get("contact_only")
                    else current == captured or result.get("turn_only") is True
                ),
                "Caption differs from the verified reply",
            )
            spoken.add(n)
    demand(spoken == accepted.keys(), "Accepted reply missing caption")
    return {
        "requested": len(requested),
        "accepted": len(spoken),
        "dropped": drops,
        "pending": active,
        **({"gates": gates, "bound": len(bound)} if gate == "jev" else {}),
    }


def _review_metrics(event, record):
    sent, received = event["sent_ns"], event["received_ns"]
    first, prepared = record.get("first_token_ns"), record.get("prepared_ns")
    demand(
        sent <= received
        and (first is None or sent <= first <= received)
        and (prepared is None or prepared >= 0),
        "Invalid review timing",
    )
    return {
        "id": event["window_id"],
        "purpose": event["purpose"],
        "exposures": event["exposures"],
        "decision_step": event["step"],
        "latency_ms": round((received - sent) / 1e6, 3),
        "first_token_ms": round((first - sent) / 1e6, 3) if first is not None else None,
        "prepare_ms": prepared / 1e6 if prepared is not None else None,
        "image_bytes": record.get("wire_bytes"),
        "usage": record.get("usage"),
        "verdict": event["verdict"],
        "drop": event["drop"],
        "at_exposure": event["key"],
        "at_decision": event["current"],
    }


def _review_frames(folder, record, e, key, frames, states):
    if "wire_sha256" in record:
        packets = review_images(
            folder,
            record["focus"],
            record.get("details", False),
            overview=record.get("overview", False),
            split=record.get("split", False),
        )
        demand(
            hashlib.sha256(b"".join(packets.values())).hexdigest() == record["wire_sha256"]
            and sum(map(len, packets.values())) == record["wire_bytes"]
            and (not record.get("details") or e["purpose"] == "result")
            and (not record.get("overview") or record.get("details"))
            and (
                "split" not in record
                or (record["split"] is (e["purpose"] == "result") and not record.get("details"))
            )
            and all((folder / name).read_bytes() == data for name, data in packets.items()),
            "Review image differs from the measured camera pair",
        )
    for label, step in zip(("first", "last"), e["exposures"], strict=True):
        view = record[label]
        frame = frames[step]
        demand(
            view["step"] == step <= view["encoder_step"] <= e["step"]
            and frame["freeze_ns"][0] == view["captured_ns"]
            and frame["measurements"] == view["sensors"]
            and view["rgb"] == frame["rgb"] == rgb_hash(folder / f"{label}.png"),
            "Review used a different camera exposure",
        )
        row = states[step]
        demand(
            all(row[k] == key[k] for k in ("version", "owner", "seq", "index"))
            and (row["hold"] or row["done"]) == (key["phase"] == "hold"),
            "Review crossed a control boundary",
        )


def _review_chain(root, events, frames, states, mode, tier=None, *, uncapped=False):
    decisions = {}
    dispatches = {}
    rechecks = {}
    reconfirmed = set()
    repairs = {}
    candidates = {}
    redirected = {}
    confirmed = None
    corrected = []
    windows = []
    previous = previous_step = -1
    for e in events:
        if e["event"] == "dispatch":
            dispatches[e["seq"]] = e
        if e["event"] == "recovery_request":
            if e["purpose"] == "candidate":
                candidates[e["seq"]] = e
            elif e["kind"] in ("shift", "departure") and e["purpose"] in ("recheck", "recover"):
                redirected[e["seq"]] = e
        if e["event"] == "review":
            n = e["window_id"]
            folder = root / "reviews" / f"{n:02d}"
            record = load(folder / "review.json")
            key = e["key"]
            demand(
                mode != "off"
                and 0 < n <= (math.inf if uncapped else REVIEW_LIMIT)
                and n not in decisions
                and record["window_id"] == n
                and record["key"] == key
                and record["purpose"] == e["purpose"]
                and (
                    e["purpose"] == "semantic"
                    or (e["purpose"] == "transition")
                    == (key["transition"] in ("return_previous", "prior_load"))
                )
                and e["verdict"] in (*VERDICTS[e["purpose"]], "UNKNOWN")
                and (record["model"], record["effort"]) == (LUNA, EFFORT)
                and record.get("service_tier") == tier
                and record["sent_ns"] == e["sent_ns"]
                and record["received_ns"] == e["received_ns"]
                and record["error"] == e["error"]
                and (record["raw"] == e["verdict"] or e["error"]),
                "Review mismatch",
            )
            decisions[n] = e
            windows.append(_review_metrics(e, record))
            _review_frames(folder, record, e, key, frames, states)
            if not e["drop"]:
                start, end = (record[v]["captured_ns"] for v in ("first", "last"))
                demand(
                    key == e["current"]
                    and previous_step < e["exposures"][0] < e["exposures"][1]
                    and previous < start < end <= e["sent_ns"] <= e["received_ns"] <= e["ns"]
                    and not e["error"]
                    and e["ns"] - start <= MAX_AGE_NS,
                    "Stale or duplicated review admitted",
                )
                previous = end
                previous_step = e["exposures"][1]
        if e["event"] == "repair":
            source = decisions[e["window_id"]]
            request = dispatches[e["seq"]]
            draft = candidates.get(e["seq"])
            if draft:
                timing = (
                    request["kind"] == "candidate"
                    and draft["key"] == source["key"]
                    and draft["incident_id"] == e["incident_id"]
                    and draft["exposures"] == source["exposures"]
                    and draft["exposures"][-1] == request["image_step"]
                    and request["sent_ns"] <= draft["ns"] <= source["ns"] <= e["ns"]
                )
            else:
                timing = (
                    request["kind"] == "repair" and source["ns"] <= request["sent_ns"] <= e["ns"]
                )
            demand(
                mode == "active"
                and timing
                and source["purpose"] == "approach"
                and source["key"] == source["current"]
                and (
                    not source["drop"]
                    and source["verdict"] == "SHIFT"
                    or e.get("constraint") == "physical"
                    and e.get("change")
                    and source["verdict"] == "UNKNOWN"
                    and source["drop"] in ("", "unavailable")
                )
                and source["version"] == request["version"] == e["version"]
                and e["seq"] not in repairs
                and 1 <= e["attempt"] <= (math.inf if uncapped else REPAIR_LIMIT),
                "Invalid repair authority",
            )
            repairs[e["seq"]] = e
        if e["event"] == "recheck":
            source = decisions.get(e["window_id"])
            request = dispatches[e["seq"]]
            first, last = e["exposures"]
            reviewed = (
                (
                    source["purpose"] == "approach"
                    and source["version"] == e["version"]
                    and (
                        source["verdict"] in ("ALIGNED", "UNKNOWN")
                        or source["verdict"] == "SHIFT"
                        and "incident_id" in e
                    )
                    and source["drop"] in ("", "unavailable")
                    and source["step"] < first
                )
                if source
                else e["window_id"] is None and "incident_id" in e
            )
            demand(
                mode == "active"
                and request["kind"] == "recheck"
                and reviewed
                and request["version"] == e["version"]
                and first < last == request["image_step"]
                and e["seq"] not in rechecks,
                "Invalid recheck",
            )
            rechecks[e["seq"]] = e
        if e["event"] in ("decision", "line", "start") and e["seq"] in candidates:
            demand(e["seq"] in repairs, "Provisional plan used before physical review")
        if e["event"] == "recheck_confirmed":
            source = rechecks[e["seq"]]
            demand(
                source["xy"] == e["xy"] and source["version"] == e["version"],
                "Rechecked target changed",
            )
            reconfirmed.add(e["seq"])
        if e["event"] == "line" and e["seq"] in rechecks and not e["index"]:
            m = e["move"]
            demand(
                e["seq"] in reconfirmed
                and (
                    rechecks[e["seq"]].get("constraint") == "physical"
                    or (
                        m["grip"] == 100
                        and m["z"] >= 175
                        and math.dist((m["x"], m["y"]), rechecks[e["seq"]]["xy"]) <= 18
                    )
                ),
                "Unsafe rechecked approach",
            )
        # A fresh Astra recheck can act without a provisional Luna-reviewed
        # draft. Count its first physical tick, never an accepted plan alone.
        direct = e["event"] == "correction_tick" and e["seq"] in redirected
        if direct or e["event"] == "repair_start":
            if direct:
                origin = redirected.pop(e["seq"])
                demand(
                    origin["incident_id"] == e["incident_id"]
                    and origin["kind"] == e["kind"]
                    and (e["kind"] == "departure" or e["seq"] in reconfirmed),
                    "Unconfirmed direct correction",
                )
                sample = states[e["step"]]
            else:
                origin = repairs[e["seq"]]
                sample = states[e.get("control_step", e["step"] + 1)]
            demand(
                origin["version"] == e["version"] == sample["owner"]
                and not sample["hold"]
                and sample["seq"] == e["seq"],
                "Unexecuted correction",
            )
            corrected.append(sample["step"])
        if e["event"] == "result_confirmed" and e.get("authority") == "astra":
            confirmed = e
        if e["event"] == "caption" and e["kind"] == "placed":
            if e["evidence"].get("authority") == "astra":
                demand(
                    mode == "active"
                    and confirmed
                    and confirmed["seq"] == e["evidence"]["seq"]
                    and confirmed["version"] == e["version"],
                    "Unconfirmed Astra completion",
                )
                continue
            proof = decisions[e["evidence"]["window_id"]]
            demand(
                not proof["drop"]
                and mode == "active"
                and proof["purpose"] == "result"
                and proof["version"] == e["version"]
                and proof["verdict"] == "PLACED"
                and proof["key"]["phase"] == "hold",
                "Unsupported completion",
            )
    return {
        "reviews": len(decisions),
        "dropped": sum(bool(e["drop"]) for e in decisions.values()),
        "windows": windows,
        "repairs": len(repairs),
        "rechecks": len(rechecks),
        "reconfirmed": len(reconfirmed),
        "corrected_steps": corrected,
    }


def _commits(events, policy):
    parsed = {}
    finished = {}
    times = []
    for e in events:
        seq = e.get("seq")
        if e["event"] == "worker" and e["kind"] == "finish" and not e["stale"]:
            finished[seq] = e["ns"]
        if e["event"] == "parsed":
            parsed[seq, e["index"]] = e
        if e["event"] == "line":
            p = parsed[seq, e["index"]]
            demand(
                p["line"] == e["line"]
                and p["received"] == e["received"]
                and p["ns"] <= e["ns"]
                and (policy == "line" or (seq in finished and finished[seq] <= e["ns"])),
                "Premature or mismatched commit",
            )
            if e["index"] == 0:
                times.append({"seq": seq, "parsed_ns": p["ns"], "queued_ns": e["ns"]})
    return times


def _arbitrations(events, mode):
    from ...runtime.jev import (
        CHOICES,
        INTENTS,
        MIN_CONFIDENCE,
        SCOPE,
        distribution,
        reference_confidence,
        references,
        resolve,
    )
    from ...runtime.jev import MAX_AGE_NS as SEMANTIC_AGE_NS

    requests = {}
    decisions = {}
    interpreted = {}
    final = None
    for event in events:
        tag = event["event"]
        if tag == "final":
            final = event
            if event["turn_id"] in interpreted:
                item = interpreted[event["turn_id"]]
                source = requests[event["turn_id"]]
                demand(
                    source["utterance"] == event["text"]
                    and item["intent"] == event["intent"]
                    and item["ns"] <= event["ns"]
                    and event["final_ns"] <= source["submitted_ns"],
                    "Speech differs from the interpreted utterance",
                )
                if item["intent"] == "task":
                    ref = item["reference"]
                    options = references(event["text"])
                    bounds = [
                        distribution({"decision": key, "probabilities": scores}, options)
                        for key, scores in zip(ref, item["boundary_scores"], strict=True)
                    ]
                    expected = resolve(event["text"], source["prior_goal"], ref)
                    if "scope" in item:
                        scope, scores = distribution(
                            {"decision": item["scope"], "probabilities": item["scope_scores"]},
                            SCOPE
                            if "ACTION" in item["scope_scores"]
                            else {k: v for k, v in SCOPE.items() if k != "ACTION"},
                        )
                        confidence = reference_confidence(
                            event["text"], source["prior_goal"], bounds, scope, scores
                        )
                    else:
                        confidence = min(d[k] for k, d in bounds)
                    demand(
                        (expected or item.get("scope") == "ACTION")
                        and len(bounds) == 2
                        and event["target"] == expected
                        and (item["label"] != "KEEP" or expected == source["prior_goal"])
                        and MIN_CONFIDENCE <= item["confidence"] == confidence,
                        "Unattributed manipulation target",
                    )
        elif tag == "arbitration_request":
            turn = event["turn_id"]
            if event.get("protocol") == "intent":
                demand(
                    mode == event["mode"]
                    and turn not in requests
                    and event["key"]["version"] == event["version"]
                    and event["utterance"] in event["evidence"]
                    and event["submitted_ns"] <= event["ns"],
                    "Invalid intent request",
                )
                requests[turn] = event
                continue
            demand(
                final
                and mode != "off"
                and event["mode"] == mode
                and turn == final["turn_id"]
                and turn not in requests
                and event["key"]["version"] == final["version"] == event["version"]
                and final["text"] in event["evidence"]
                and event["physical"] == final["physical"]
                and final["ns"] <= event["submitted_ns"] <= event["ns"],
                "Unattributed semantic input",
            )
            requests[turn] = event
        elif tag == "arbitration":
            turn = event["turn_id"]
            source = requests[turn]
            language = source.get("protocol") == "intent"
            demand(
                mode == event["mode"]
                and turn not in decisions
                and source["key"] == event["key"]
                and event["submitted_ns"]
                == source["submitted_ns"]
                <= event["sent_ns"]
                <= event["received_ns"]
                <= event["ns"]
                and event["applied"]
                == (not event["drop"] and mode == "active" and event["key"] == event["current"]),
                "Invalid semantic authority",
            )
            if not event["drop"]:
                scores = event["scores"]
                if language:
                    label = event["label"]
                    interpreted[turn] = event
                    expected = {"QUESTION": "progress", "HOLD": "pause", "CLARIFY": "clarify"}.get(
                        label, "task"
                    )
                    demand(
                        expected == event["intent"]
                        and event["choice"]
                        == {"QUESTION": "KEEP", "CLARIFY": "HOLD"}.get(label, label)
                        and event["current"]["version"] == event["key"]["version"]
                        and event["current"]["episode"] == event["key"]["episode"]
                        and scores.keys() == INTENTS.keys(),
                        "Inconsistent intent decision",
                    )
                else:
                    label = event["choice"]
                    demand(
                        final["turn_id"] == turn
                        and event["current"] == event["key"]
                        and event["choice"] in source["permitted"]
                        and scores.keys() == CHOICES.keys(),
                        "Invalid applied Jev verdict",
                    )
                demand(
                    event["received_ns"] - event["submitted_ns"] <= SEMANTIC_AGE_NS
                    and all(0 <= v <= 1 for v in scores.values())
                    and math.isclose(sum(scores.values()), 1, abs_tol=0.005)
                    and scores[label] == max(scores.values()) >= MIN_CONFIDENCE
                    and not event["error"],
                    "Invalid applied Jev verdict",
                )
            decisions[turn] = {
                k: event[k] for k in ("turn_id", "choice", "drop", "applied", "error")
            }
            decisions[turn]["elapsed_ms"] = round(
                (event["received_ns"] - event["submitted_ns"]) / 1e6, 3
            )
    return {
        "mode": mode,
        "requested": len(requests),
        "delivered": list(decisions.values()),
        "unconsumed": sorted(requests.keys() - decisions.keys()),
    }


def _semantic_chain(root, events, frames, states, settings):
    """Match both visual workers to exposed images and independent corroboration."""
    from ...runtime.jev import MODEL, VISUAL_CHOICES, distribution, visual_evidence
    from ...runtime.semantic import ANOMALIES, MIN_SCORE

    pending = {}
    retiring = {}
    metrics = []
    observations = []
    interventions = []
    prior = -1
    remote = local_count = 0
    mode = settings["semantic"]
    for e in events:
        tag = e["event"]
        if tag == "semantic_request":
            source, number = e["provider"], e["window_id"]
            item = (source, number)
            key = e["key"]
            first, last = e["exposures"]
            local = source == "jev"
            remote += int(not local)
            local_count += int(local)
            directory = root / ("semantic" if local else "reviews") / f"{number:02d}"
            record = load(directory / "review.json")
            demand(
                not pending
                and all(role != source for role, _ in retiring)
                and mode == e["mode"] != "off"
                and source in ("jev", "luna")
                and settings["jev" if local else "monitor"] != "off"
                and (settings.get("uncapped") or remote <= PATROL_LIMIT)
                and prior < first < last <= e["step"]
                and key == record["key"]
                and key["version"] == e["version"]
                and e["physical"] == record["physical"]
                and e["trigger"] == record["trigger"] in ("boundary", "periodic", "confirm")
                and e["target"] in record["prompt"]
                and record["purpose"] == "semantic"
                and record["window_id"] == number
                and record["model"] == (MODEL if local else LUNA)
                and record["last"]["captured_ns"] <= e["submitted_ns"] <= record["sent_ns"],
                "Unattributed semantic observations",
            )
            _review_frames(directory, record, dict(e, purpose="semantic"), key, frames, states)
            if local and record.get("assessments") is not None:
                label, scores = visual_evidence(
                    record["assessments"], bool(record["expected_load"])
                )
                demand(label == record["raw"] and scores == record["scores"], "Altered visual vote")
            if record.get("expected_load"):
                import numpy as np

                from ..vision import VIEWS, Pinhole

                demand(
                    record["expected_load"] == e["physical"]["grasp"]["item"]
                    and e["physical"]["contact"] in ("contact", "carrying"),
                    "Compared against a different load",
                )
                for step, center in zip(e["exposures"], record["focus"], strict=True):
                    with np.load(root / f"depth/{step:06d}.npz", allow_pickle=False) as frame:
                        pin = Pinhole(
                            float(frame[VIEWS[1] + "_focal"]), frame[VIEWS[1] + "_camera_to_arm"]
                        )
                    xyz = tuple(round(float(v) * 1000, 2) for v in states[step]["state"]["eef"])
                    demand(pin.pixel(xyz, (512, 512)) == tuple(center), "Unmeasured hand crop")
            prior = last
            pending[item] = (e, record)
        elif tag == "semantic_retired":
            item = e["provider"], e["window_id"]
            cause = e.get("reason", "owner_changed")
            demand(
                item in pending
                and item not in retiring
                and pending[item][0]["key"]["episode"] == e["current"]["episode"]
                and (
                    cause == "owner_changed"
                    and pending[item][0]["key"]["epoch"] < e["current"]["epoch"]
                    or cause == "expired"
                    and pending[item][1]["first"]["captured_ns"] + MAX_AGE_NS < e["ns"]
                )
                and pending[item][0]["ns"] <= e["ns"],
                "Retired a live semantic observation",
            )
            retiring[item] = (*pending.pop(item), cause)
        elif tag == "semantic_observation":
            source = e["provider"]
            item = source, e["window_id"]
            retired = item in retiring
            demand(retired or item in pending, "Unexpected semantic observation")
            if retired:
                request, record, cause = retiring.pop(item)
            else:
                request, record = pending.pop(item)
            demand(
                e["mode"] == mode
                and e["key"] == request["key"]
                and e["exposures"] == request["exposures"]
                and record["sent_ns"] == e["sent_ns"] <= e["received_ns"] == record["received_ns"]
                and e["received_ns"] <= e["ns"]
                and e["scores"] == record["scores"]
                and e["error"] == record["error"]
                and (e["error"] or record["raw"] == e["verdict"])
                and e["enabled"]
                == (
                    mode == settings["monitor"] == "active"
                    and (source == "luna" or settings["jev"] == "active")
                ),
                "Unattributed semantic answer",
            )
            if retired:
                demand(
                    e["drop"] == cause and (cause == "expired" or e["current"] != e["key"]),
                    "Retired semantic observation used",
                )
            elif not e["drop"]:
                demand(
                    e["key"] == e["current"]
                    and not e["error"]
                    and e["ns"] - record["first"]["captured_ns"] <= MAX_AGE_NS
                    and e["verdict"] in VISUAL_CHOICES
                    and not (
                        e["key"]["transition"] == "return_previous" and e["verdict"] == "CONFLICT"
                    ),
                    "Invalid semantic evidence",
                )
                if source == "jev":
                    choice, scores = distribution(
                        {"decision": e["verdict"], "probabilities": e["scores"]}, VISUAL_CHOICES
                    )
                    demand(scores[choice] >= MIN_SCORE, "Weak local vote used")
            if not retired:
                observations.append(e)
            metrics.append(
                {
                    "source": source,
                    "window": e["window_id"],
                    "reason": request["trigger"],
                    "observed": e["exposures"],
                    "step": e["step"],
                    "verdict": e["verdict"],
                    "drop": e["drop"],
                    "elapsed_ms": round((e["received_ns"] - request["submitted_ns"]) / 1e6, 3),
                }
            )
        elif tag == "intervention" and e["kind"] == "semantic":
            a, b = observations[-2:]
            demand(
                [[x["provider"], x["window_id"]] for x in (a, b)] == e["windows"]
                and "luna" in (a["provider"], b["provider"])
                and a["verdict"] == b["verdict"] == e["verdict"] in ANOMALIES
                and a["key"] == b["key"] == e["key"]
                and all(x["enabled"] and not x["drop"] for x in (a, b))
                and a["received_ns"] < frames[b["exposures"][0]]["freeze_ns"][0],
                "Semantic intervention lacked consecutive independent evidence",
            )
            interventions.append(e["step"])
    return {
        "mode": mode,
        "jev": local_count,
        "luna": remote,
        "unconsumed": [*retiring, *pending],
        "interventions": interventions,
        "windows": metrics,
    }


def _recovery_chain(events, states, mode, *, continuous=False, authority=None, uncapped=False):
    """Rebuild independent evidence, draft permissions and first physical corrections."""
    from dataclasses import asdict

    from ...runtime.monitor import Owner
    from ...runtime.risk import Risk

    risk = Risk()
    readings = 0
    counts = {}
    episodes = {}
    planned = {}
    accepted = set()
    dispatched = {}
    last_capture = {}
    decisions = {}
    opened = {}
    intervention = None
    end_confirmed = False
    semantic_clear = None
    gate = None
    arbitrations = []
    final = decision = finished = None
    latest = -1
    last_review = -1
    contents = {}
    preserved = set()
    for e in events:
        tag, seq, n = e["event"], e.get("seq"), e.get("incident_id")
        if tag in ("start", "incident", "recapture", "unresolved") or (
            tag == "final" and e["intent"] != "progress"
        ):
            end_confirmed = False
            final = decision = finished = None
            last_review = -1
        if tag == "risk":
            key = Owner(**e["key"])
            r = e["reading"]
            if key != risk.owner:
                risk.reset(key)
            if e.get("restart"):
                risk.traces.pop(e["kind"], None)
            measured = risk.update(key, e["kind"], r["step"], r["ns"], **e["sources"])
            demand(
                mode != "off"
                and mode == e["mode"]
                and measured
                and asdict(measured) == r
                and r["step"] <= e["step"]
                and r["ns"] <= e["ns"],
                "Risk history mismatch",
            )
            readings += 1
            counts[r["level"]] = counts.get(r["level"], 0) + 1
        elif tag == "anomaly_arbitration":
            last = risk.traces[e["kind"]]
            state = states[e["step"]]["state"]
            demand(
                mode == "active"
                and e["key"] == asdict(risk.owner)
                and e["streak"] == last.streak >= 2
                and last.level == "protect"
                and (
                    "sources" not in e
                    or (
                        risk.corroborated(e["kind"])
                        and e["sources"] == sorted(risk.support[e["kind"]])
                    )
                )
                and e["step"] == e["physical"]["step"]
                and e["target"]
                and math.isclose(state["opening_mm"], e["physical"]["gap_mm"], abs_tol=0.01)
                and e["choice"] in ("HOLD", "KEEP"),
                "Arbitration before corroboration or on stale hand state",
            )
            gate = e
            arbitrations.append({k: e[k] for k in ("kind", "step", "choice", "streak")})
        elif tag == "intervention":
            last = risk.traces[e["kind"]]
            if continuous and mode == "active":
                demand(
                    gate
                    and gate["choice"] == "HOLD"
                    and all(gate[k] == e[k] for k in ("step", "key", "kind")),
                    "Intervention without a current hold decision",
                )
                gate = None
            demand(
                e["mode"] == mode
                and e["key"] == asdict(risk.owner)
                and e["level"] == last.level == "protect"
                and last.streak >= 2,
                "Uncorroborated intervention",
            )
            intervention = e
            if e["kind"] == "placement":
                a, b = [decisions[x] for x in e["windows"]]
                demand(
                    not a["drop"]
                    and not b["drop"]
                    and a["key"] == b["key"] == e["key"]
                    and a["verdict"] == b["verdict"] == "NOT_PLACED"
                    and a["window_id"] + 1 == b["window_id"]
                    and a["step"] < b["exposures"][0],
                    "Placement challenged without two independent negatives",
                )
        elif tag == "semantic_observation":
            semantic_clear = (
                e if e["enabled"] and not e["drop"] and e["verdict"] == "CONSISTENT" else None
            )
        elif tag == "review":
            decisions[e["window_id"]] = e
            if e["purpose"] == "result" and e["drop"] in ("", "unavailable"):
                last_review = e["step"]
        elif tag == "astra_final_request":
            first, last = e["exposures"]
            q = dispatched[seq]
            p = e["physical"]
            # This is a question. A held item or incomplete release may be
            # precisely what the planner corrects in its next response.
            measured = states[e["step"]]["state"]
            demand(
                latest == seq
                and q["kind"] in ("confirm", "recover")
                and q["version"] == e["version"] == e["key"]["version"]
                and q["step"] == e["step"] == p["step"]
                and last_review <= e["after"] < first < last == q["image_step"] <= e["step"]
                and e["key"]["phase"] == "hold"
                and p["contact"] in ("free", "contact", "carrying")
                and math.isclose(measured["opening_mm"], p["gap_mm"], abs_tol=0.01)
                and math.dist([v * 1000 for v in measured["eef"]], p["tcp_mm"]) < 0.02
                and all(
                    states[t]["version"] == e["version"] and states[t]["hold"]
                    for t in (first, last)
                ),
                "Astra result lacks fresh physical observations",
            )
            final = e
        elif tag == "worker" and (final and seq == final["seq"] or seq in planned):
            if e["kind"] == "delta" and not e["stale"]:
                contents[seq] = contents.get(seq, "") + e["text"]
            if e["kind"] == "finish" and not e["stale"] and not e.get("cancelled"):
                finished = seq
        elif (
            tag == "decision"
            and seq in planned
            and e["mode"] == "KEEP"
            and episodes[planned[seq]]["kind"] == "semantic"
        ):
            demand(
                latest == finished == seq and contents.get(seq, "").strip() == "KEEP",
                "Incomplete plan retention decision",
            )
            preserved.add(seq)
        elif tag == "decision" and final and seq == final["seq"] and e["mode"] == "KEEP":
            demand(
                finished == seq and contents.get(seq, "").strip() == "KEEP",
                "Incomplete final decision",
            )
            decision = e
        elif tag == "result_confirmed":
            p, row = e["physical"], states[e["step"]]
            if e.get("authority") == "astra":
                supported = bool(
                    final
                    and decision
                    and latest == seq == final["seq"] == decision["seq"]
                    and final["key"] == e["key"]
                    and final["target"] == e["target"]
                    and final["physical"]["grasp"] == p["grasp"]
                    and final["physical"]["contact"] == p["contact"]
                    and final["physical"]["drive"] == p["drive"]
                    and final["physical"]["last_release"] == p["last_release"]
                    and final["physical"]["released_at_mm"] == p["released_at_mm"]
                    and all(row[k] == e["key"][k] for k in ("version", "owner", "seq", "index"))
                    and e["step"] >= decision["step"] >= final["step"]
                    and row["hold"]
                )
            else:
                proof = decisions[e["window_id"]]
                supported = (
                    authority is None
                    and not final
                    and proof["purpose"] == "result"
                    and not proof["drop"]
                    and proof["verdict"] == "PLACED"
                    and proof["key"] == proof["current"] == e["key"]
                    and proof["step"] == e["step"]
                    and proof["version"] == e["version"]
                )
            demand(
                (mode == "active" or e.get("authority") == "astra")
                and supported
                and e["key"]["phase"] == "hold"
                and e["step"] == p["step"]
                and row["version"] == e["version"]
                and p["contact"] == "free"
                and p["grasp"] is None
                and p["drive"] >= 99
                and p["last_release"]
                and p["last_release"]["item"] == e["target"]
                and p["released_at_mm"]
                and row["state"]["opening_mm"] >= 70
                and row["state"]["eef"][2] >= 0.2,
                "Invalid physical or visual result proof",
            )
            end_confirmed = True
        elif tag == "caption" and e["kind"] == "placed":
            demand(end_confirmed, "Missing physical confirmation")
        elif tag == "dispatch":
            dispatched[seq] = e
            latest = seq
            final = decision = finished = None
            end_confirmed = False
        elif tag == "incident":
            if (
                e["kind"] in ("slip", "shift", "departure", "semantic", "separation")
                or continuous
                and e["kind"] == "placement"
            ):
                demand(
                    intervention
                    and intervention["key"] == e["key"]
                    and intervention["kind"] == e["kind"],
                    "Incident without corroborating evidence",
                )
                intervention = None
            demand(
                n == len(episodes) + 1
                and (mode == "active" or e["kind"] in ("empty", "lost", "unknown")),
                "Unauthorized intervention",
            )
            opened[n] = e["ns"]
            episodes[n] = {
                "id": n,
                "kind": e["kind"],
                "version": e["version"],
                "opened_step": e["step"],
                "requests": [],
                "control_steps": [],
                "first_control_ms": None,
                "request_to_control_ms": [],
                "status": "open",
            }
        elif tag == "recapture":
            demand(e["after"] == e["step"] and episodes[n]["status"] == "open", "Invalid recapture")
            last_capture[n] = e
        elif tag == "recovery_request":
            first, last = e["exposures"]
            item, query, capture = episodes[n], dispatched[seq], last_capture[n]
            demand(
                item["status"] == "open"
                and e["kind"] == item["kind"] == capture["kind"]
                and item["version"] == query["version"] == e["version"] == capture["version"]
                and capture["step"] == e["after"] < first < last == query["image_step"] <= e["step"]
                and seq not in planned
                and query["kind"] == e["purpose"]
                and e["attempt"]
                == len(item["requests"]) + 1
                <= (math.inf if uncapped else REPAIR_LIMIT)
                and capture["ns"] <= query["sent_ns"] <= e["ns"],
                "Correction lacked two fresh observations or exceeded its budget",
            )
            if e["window_id"] is not None:
                source = decisions[e["window_id"]]
                # With no parallel draft, Astra may plan directly on the new evidence.
                if e["purpose"] == "repair":
                    fresh = (
                        source["purpose"] == "approach"
                        and (
                            source["verdict"] == "SHIFT"
                            and not source["drop"]
                            or source["verdict"] == "UNKNOWN"
                            and e.get("constraint") == "physical"
                        )
                        and source["key"] == e["key"]
                        and source["exposures"][0] <= first
                        and source["ns"] <= query["sent_ns"]
                    )
                else:
                    fresh = source["step"] < first
                demand(
                    fresh
                    and source["version"] == item["version"]
                    and source["drop"] in ("", "unavailable"),
                    "Stale review authorized recovery",
                )
            item["requests"].append(seq)
            planned[seq] = n
        elif tag in ("correction_accepted", "confirmation_requested"):
            demand(
                planned[seq] == n
                and episodes[n]["status"] == "open"
                and e["version"] == episodes[n]["version"],
                "Revoked recovery accepted",
            )
            if tag == "correction_accepted":
                accepted.add(seq)
        elif tag == "line" and seq in planned:
            demand(seq in accepted, "Unverified correction entered motion queue")
        elif tag == "correction_tick":
            step = e["step"]
            row = states[step]
            demand(
                seq in accepted
                and planned[seq] == n
                and not row["hold"]
                and row["seq"] == seq
                and row["index"] == e["index"] == 0
                and e["version"] == row["owner"] == episodes[n]["version"]
                and episodes[n]["status"] == "open",
                "Correction did not execute",
            )
            item = episodes[n]
            if not item["control_steps"]:
                item["first_control_ms"] = round((row["begin"] - opened[n]) / 1e6, 3)
            item["control_steps"].append(step)
            item["request_to_control_ms"].append(
                round((row["begin"] - dispatched[seq]["sent_ns"]) / 1e6, 3)
            )
        elif tag == "incident_end":
            item = episodes[n]
            demand(
                item["status"] == "open"
                and len(item["requests"]) == e["attempts"]
                and (e["status"] != "verified" or end_confirmed)
                and (e["status"] != "kept" or seq in preserved and planned[seq] == n)
                and (
                    e["status"] != "withdrawn"
                    or (
                        item["kind"] == "separation"
                        and item["control_steps"]
                        and states[e["step"]]["state"]["opening_mm"] >= 70
                        and states[e["step"]]["state"]["eef"][2] >= 0.175
                    )
                )
                and (
                    e["status"] != "execution_checked"
                    or (
                        item["kind"] == "semantic"
                        and item["control_steps"]
                        and semantic_clear
                        and semantic_clear["key"]["seq"] == e["seq"]
                        and semantic_clear["step"] == e["step"]
                    )
                )
                and (e["status"] != "grip_restored" or item["control_steps"]),
                "Recovery claimed without execution or confirmation",
            )
            item.update(status=e["status"], elapsed_ms=round(e["elapsed_ms"], 3))
    return {
        "risk_samples": readings,
        **({"arbitrations": arbitrations} if continuous else {}),
        "levels": counts,
        "incidents": list(episodes.values()),
        "confirmed": end_confirmed,
        "wait_feedback": sum(e["event"] == "caption" and e["kind"] == "wait" for e in events),
    }


def _transfer(states, finals, events, geoms):
    """A deliberate first grasp is legal. Check its entire return separately."""

    def juice(i):
        return states[i]["state"]["audit"]["objects"][JUICE]

    def holding(i):
        o = juice(i)
        return o["left_pad"] and o["right_pad"] and o["pos"][2] - juice(0)["pos"][2] >= 0.020

    edit = finals[-1]["step"]
    grasp = finals[-1]["physical"]["grasp"]
    returned = next(
        (
            e["step"]
            for e in events
            if e["event"] == "contact"
            and e["physical"]["contact"] == "free"
            and e["step"] > edit
            and grasp is not None
            and e["physical"]["last_release"] == grasp
        ),
        None,
    )
    end = returned if returned is not None else len(states) - 1
    left, right = geoms["pads"]
    gripper = set(geoms["gripper"])
    other = {i: name for name, ids in geoms["props"].items() if name != JUICE for i in ids}
    appropriate = True
    for r in states[: end + 1]:
        for sample in r["state"]["substeps"]:
            touched = {left: set(), right: set()}
            for i, j in sample["pairs"]:
                if j in touched:
                    i, j = j, i
                if i in touched and j in other:
                    touched[i].add(other[j])
            if touched[left] & touched[right]:
                appropriate = False
    checks = {
        "held_during_edit": holding(finals[1]["step"]) and holding(edit),
        "valid_transition": finals[-1]["transition"] in ("return_previous", "prior_load")
        and grasp is not None
        and grasp["item"] == "橙汁"
        and grasp == finals[1]["physical"]["grasp"]
        and appropriate,
        "returned_to_table": returned is not None
        and all(
            math.dist(juice(i)["pos"], juice(0)["pos"]) <= 0.020
            and geoms["table"] in juice(i)["touching"]
            and gripper.isdisjoint(juice(i)["touching"])
            and not juice(i)["left_pad"]
            and not juice(i)["right_pad"]
            for i in range(end, len(states))
        ),
    }
    return returned, checks


def handoff_checks(states, events, finals, geoms, speech_versions, shift_mm):
    """Score the nine protocol checks independently of the run registry or runner."""
    returned, transfer = _transfer(states, finals, events, geoms)
    suffix = states[returned or 0 :]
    physics = showcase._physical(suffix, geoms, MILK, final_version=2)
    shift = next((e["step"] for e in events if e["event"] == "perturb"), None)
    delta = None
    if shift is not None and shift + 1 < len(states):
        x = [r["state"]["audit"]["objects"][MILK]["pos"][0] for r in states[shift : shift + 2]]
        delta = (x[1] - x[0]) * 1000
    checks = dict(
        **transfer,
        requested_sequence=[e["intent"] for e in finals] == ["task", "progress", "task"]
        and [e["version"] for e in finals] == [1, 1, 2]
        and "橙汁" in finals[0]["text"]
        and "牛奶" in finals[2]["text"],
        two_speech_plans=speech_versions == [1, 2],
        continuous_physics=not _physics(states, motor=lambda _: 0.0),
        shifted=delta is not None
        and returned is not None
        and shift >= returned
        and abs(delta - shift_mm) < 5,
        correct_grasp=physics["first_bilateral_step"] is not None
        and not physics["premature_grasp_samples"]
        and not physics["wrong_body_grasp_samples"],
        stable_release=physics["physical_pass"],
    )
    return checks, physics, returned, shift, delta


def inspect_take(root):
    files = verify_files(root)
    ticket = load(root / "ticket.json")
    settings = ticket["settings"]
    uncapped = settings.get("uncapped", False)
    demand(
        ticket["scene"] == "libero"
        and type(ticket["attempt"]) is int
        and 1 <= ticket["attempt"] == ticket["cap"]
        and uncapped is (ticket["attempt"] > 4)
        and settings["task"] == KEY
        and settings["showcase"]
        and settings["commit_policy"] in ("line", "turn")
        and (settings["supervisor"], settings["effort"]) == (LUNA, EFFORT),
        "Invalid handoff ticket",
    )
    result = {
        "success": False,
        "key": KEY,
        "files": files,
        "source": hashfile(root / "receipts.json"),
        "attempt": ticket["attempt"],
    }
    if uncapped:
        expected, digest = handoff_predecessor(root.parent, ticket["attempt"])
        demand(
            expected == root
            and settings["continuation_of"] == digest
            and settings["supervision_version"] == 3
            and settings["semantic"] == "active"
            and settings["result_authority"] == "astra"
            and all(
                settings[key] is None for key in ("planner_limit", "review_limit", "repair_limit")
            )
            and settings["reply_limit"] == (None if settings["reply_model"] else 0),
            "Unlinked or inconsistent handoff continuation",
        )
        result.update(continuation_of=digest, uncapped=True)
    if ticket["attempt"] == 2:
        previous = root.parent / KEY
        demand(
            (previous / "failed.json").is_file()
            and settings["retry_of"] == hashfile(previous / "receipts.json"),
            "Mismatched predecessor",
        )
        result["retry_of"] = settings["retry_of"]
    if ticket["attempt"] >= 3:
        previous = root.parent / f"{KEY}-2"
        prior = load(previous / "ticket.json")
        validation = root if ticket["attempt"] == 3 else root.parent / f"{KEY}-3"
        third = load(validation / "ticket.json")
        demand(
            prior["attempt"] == prior["cap"] == 2
            and prior["settings"]["retry_of"] == hashfile(root.parent / KEY / "receipts.json")
            and third["attempt"] == third["cap"] == 3
            and third["settings"]["validation_of"] == hashfile(previous / "receipts.json")
            and third["settings"]["monitor"] == third["settings"]["jev"] == "active"
            and settings["supervision_version"] in (2, 3)
            and settings["monitor"] == settings["jev"] == "active",
            "Mismatched closed-loop validation",
        )
        result["validation_of"] = third["settings"]["validation_of"]
        if ticket["attempt"] == 4:
            verify_files(validation)
            demand(
                (validation / "failed.json").is_file()
                and settings["supervision_version"] == 3
                and settings["semantic"] == "active"
                and settings["revalidation_of"] == hashfile(validation / "receipts.json"),
                "Mismatched failed validation",
            )
            result["revalidation_of"] = settings["revalidation_of"]
    interrupted = (root / "failed.json").exists()
    if interrupted:
        result["interrupted"] = load(root / "failed.json")
        if not all(
            (root / name).is_file() for name in ("events.jsonl", "states.jsonl", "meta.json")
        ):
            return result
    events = rows(root / "events.jsonl")
    # A timeout after the edit can have complete, auditable input and physics.
    # Retain its failed status even when individual phases meet their criteria.
    if interrupted and sum(e["event"] == "final" for e in events) < 3:
        return result
    states = rows(root / "states.jsonl")
    info = load(root / "meta.json")["info"]
    finals = _voice(root, events, settings)
    tasks = [e for e in finals if e["intent"] == "task"]
    evidence = trace(root, events, states, tasks, parse)
    continuous = settings.get("supervision_version") == 3
    if not uncapped:
        demand(
            evidence["requests"]
            <= settings["planner_limit"]
            <= (PLANNER_LIMIT if continuous else 10)
            and len(list((root / "reviews").glob("*/review.json")))
            <= settings["review_limit"]
            <= (REVIEW_LIMIT if continuous else 5),
            "Model budget exceeded",
        )
    frames = _measurements(root)
    optics = showcase._optics(root, events, len(states), frames=frames)
    reviews = _review_chain(
        root,
        events,
        frames,
        states,
        settings["monitor"],
        settings.get("service_tier"),
        uncapped=uncapped,
    )
    if settings.get("supervision_version") in (2, 3):
        result["arbitration"] = _arbitrations(events, settings["jev"])
        result["recovery"] = _recovery_chain(
            events,
            states,
            settings["monitor"],
            continuous=continuous,
            authority=settings.get("result_authority"),
            uncapped=uncapped,
        )
    if continuous:
        result["semantic"] = _semantic_chain(root, events, frames, states, settings)
        if "reply_limit" in settings:
            result["dialogue"] = _reply_chain(
                events, settings["reply_limit"], uncapped=uncapped, gate=settings.get("reply_gate")
            )
            demand(
                interrupted or result["dialogue"]["pending"] is None, "Unfinished speech request"
            )
        result["limits"] = {
            k: settings[k] for k in ("planner_limit", "review_limit", "repair_limit")
        }
    checks, physics, returned, shift, delta = handoff_checks(
        states, events, finals, info["contact_geoms"], optics["speech_versions"], settings["shift_mm"]
    )
    suffix = states[returned or 0 :]
    close = next(
        (
            r["step"]
            for r in suffix
            if not r["hold"] and parse(r["line"].removeprefix("GUARD ")).grip < 100
        ),
        None,
    )
    reviews["repair_started_before_close"] = any(
        shift is not None and close is not None and shift < tick < close
        for tick in reviews["corrected_steps"]
    )
    if close is not None:
        before = states[close - 1]["state"]
        reviews["close_error_mm"] = 1000 * math.dist(
            before["eef"][:2], before["audit"]["objects"][MILK]["pos"][:2]
        )
    reviews["corrected_before_close"] = (
        reviews["repair_started_before_close"] and reviews["close_error_mm"] <= 18
    )
    initial = states[0]["state"]["audit"]["objects"][JUICE]["pos"]
    offsets = [math.dist(r["state"]["audit"]["objects"][JUICE]["pos"], initial) for r in suffix]
    return {
        **result,
        "success": not interrupted
        and all(checks.values())
        and (not continuous or settings["monitor"] != "active" or result["recovery"]["confirmed"]),
        "model": settings["model"],
        "supervisor": settings["supervisor"],
        "effort": settings["effort"],
        "service_tier": settings.get("service_tier"),
        "settings": {k: settings[k] for k in ("audio", "monitor", "commit_policy")},
        "checks": checks,
        "control_steps": len(states) - 1,
        "shift_step": shift,
        "displacement_mm": delta,
        "returned_step": returned,
        "max_return_error_mm": 1000 * max(offsets) if returned is not None else None,
        "utterances": [
            {
                "turn_id": e["turn_id"],
                "version": e["version"],
                "step": e["step"],
                "text": e["text"],
                "transition": e["transition"],
                "juice_lift_mm": 1000
                * (states[e["step"]]["state"]["audit"]["objects"][JUICE]["pos"][2] - initial[2]),
            }
            for e in finals
        ],
        "physical": physics,
        "evidence": evidence,
        "optics": optics,
        "monitor": reviews,
        "answers": _answers(root, events, finals),
        "commits": _commits(events, settings["commit_policy"]),
        "response": response(events, states, tasks, showcase.solver_ns),
    }
