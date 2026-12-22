"""Read-only protocol audit, independent of the platform's task predicates."""

from __future__ import annotations

import hashlib
import json
import math
import wave
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from statistics import median

from ...actions.speech import read_pcm
from ...bench.recorder import hashfile
from ...shared.voice import voiced_offset
from ..audit import demand, load, rows, verify_files
from .cases import CASES, adapter

REOBSERVATIONS = {"confirm", "candidate", "recover", "repair", "recheck"}
# A semantic vote cannot be relabelled as an independent physical measurement.
SOURCES = {
    "shift": {"depth", "path"},
    "departure": {"depth", "path"},
    "separation": {"depth", "grip"},
    "slip": {"grip", "vision"},
    "semantic": {"local_vision", "vision"},
}
INCOMPLETE = (
    ValueError,
    LookupError,
    AttributeError,
    TypeError,
    OSError,
    EOFError,
    StopIteration,
    wave.Error,
)


def admission(case, root):
    count = verify_files(root)
    ticket = load(root / "ticket.json")
    settings = ticket["settings"]
    demand(
        ticket["scene"] == CASES[case].platform
        and settings.get("study_case") == case
        and settings["protocol"] == 1
        and settings["inputs"]["platform"] == ticket["scene"],
        "Recording belongs to another study or platform",
    )
    return ticket, count


def core_digest(files):
    """Fingerprint shared behavior separately from adapters, scores and production."""
    paths = {
        path: digest
        for path, digest in files.items()
        if path.startswith(("streamrua/v05/runtime/", "streamrua/shared/backends"))
        or path
        in {
            f"streamrua/v05/{module}.py"
            for module in (
                "evidence",
                "hearing",
                "model",
                "steering",
                "session",
                "pipeline",
                "protocol",
                "release/run",
            )
        }
    }
    return hashlib.sha256(json.dumps(paths, sort_keys=True).encode()).hexdigest()


def evaluation_sources():
    """The checkout used for offline evaluation may differ from the recording."""
    base = Path(__file__).resolve().parents[3]
    paths = [
        p
        for folder in ("streamrua", "tools", "requirements")
        for p in (base / folder).rglob("*")
        if p.suffix in {".py", ".cpp", ".txt", ".sh"} and p.is_file()
    ]
    paths.append(base / "run.sh")
    return {str(p.relative_to(base)): hashfile(p) for p in sorted(paths)}


def evaluation_digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def passed(report):
    """Both independent tracks must be complete. Never promote a missing check."""
    task = report["task"]
    checks = task.get("checks")
    return bool(
        report["failure"] is None
        and not report.get("evidence_errors")
        and report.get("mechanism")
        and all(v is True for v in report["mechanism"].values())
        and task["success"] is True
        and checks
        and all(v is True for v in checks.values())
    )


def _provenance(platform, root, events, states):
    """Re-parse raw model deltas independently of recorded candidate commands."""
    from ..provenance import trace

    if platform == "libero":
        from ..libero.motion import parse
    elif platform == "dojo":
        from ..dojo.dual import parse
    elif platform == "twin":
        from functools import partial

        from ..twin.showcase import parse_motion

        parse = partial(parse_motion, dual_arm=True)
    else:
        raise ValueError("No command parser registered")
    revisions = [
        {**e, "final_ns": e["ns"]}
        for e in events
        if e["event"] == "final" and e["intent"] != "progress"
    ]
    return trace(root, events, states, revisions, parse)


def _parts(state):
    hand = state.get("physical", {})
    return hand.get("effectors", {"": hand}) if hand else {}


def _moves(a, b):
    first, second = _parts(a), _parts(b)
    return any(
        math.dist(first[k]["tcp_mm"], second[k]["tcp_mm"]) > 0.2
        or abs(first[k]["gap_mm"] - second[k]["gap_mm"]) > 0.2
        for k in first.keys() & second.keys()
    )


def _voices(pcm, start):
    offset = 0
    while True:
        offset, active = voiced_offset(pcm, offset)
        if not active:
            return
        yield start + offset * 62500, start + (offset + 160) * 62500
        offset += 160


def _overlap_ns(first, second):
    """Intersection of sorted disjoint half-open voiced windows on two tracks."""
    i = j = total = 0
    while i < len(first) and j < len(second):
        a, b = first[i]
        c, d = second[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def _interruption(e, windows, audio, incoming):
    """A cancellation or an overlap alone does not identify who stopped playback."""
    end = max((a + n * 62500 for a, _, n in e["intervals"]), default=None)
    onset = audio.get("onset_ns")
    signal = audio.get("stop_signal_ns")
    user = incoming[0][0] if incoming else None
    matched = bool(
        user is not None
        and windows
        and end is not None
        and e["cancelled"]
        and not e["error"]
        and type(signal) is int
        and signal == e.get("stop_signal_ns")
        and windows[0][0] <= user <= onset <= signal <= e["ns"]
    )
    return {
        "consumed_until_ns": end,
        "next_input_first_voiced_ns": user,
        "next_input_detected_ns": onset,
        "voice_overlap_ms": _overlap_ns(windows, incoming) / 1e6,
        # Keep both clocks. The microphone delivers a 40 ms packet after the
        # first audible sample. The player may already be silent by then.
        "input_stop_signal_ns": signal if matched else None,
        "interrupted_output_ms": max(0, end - user) / 1e6 if matched else None,
        "after_detection_ms": max(0, end - onset) / 1e6 if matched else None,
    }


def _speech(root, events, requested, movement):
    finals = [e for e in events if e["event"] == "final"]
    output = []
    inputs = {}
    for i, e in enumerate(finals, 1):
        audio = load(root / f"audio/{i}.json")
        pcm = read_pcm(root / f"audio/{i}.wav")
        demand(
            i == e["turn_id"]
            and i <= len(requested)
            and hashlib.sha256(pcm).hexdigest()
            == audio["pcm_sha256"]
            == requested[i - 1]
            and len(pcm) == audio["samples"] * 2
            and e["text"] == audio["text"]
            and e["onset_ns"] == audio["onset_ns"]
            and e["final_ns"] == audio["final_ns"]
            and audio["start_ns"] <= e["onset_ns"] <= e["final_ns"] <= e["ns"],
            "Inconsistent ASR or registered PCM",
        )
        windows = list(_voices(pcm, audio["start_ns"]))
        inputs[i] = audio, windows
        output.append(
            {
                "turn": i,
                "version": e["version"],
                "asr": e["text"],
                "intent": e["intent"],
                "effective_step": e["step"],
                "effective_ns": e["ns"],
                "first_voiced_ns": windows[0][0] if windows else None,
                "onset_ns": e["onset_ns"],
                "asr_final_ns": e["final_ns"],
                "final_to_effect_ms": (e["ns"] - e["final_ns"]) / 1e6,
                "speech_during_motion": any(
                    begin < end_audio and end > start_audio
                    for begin, end in movement
                    for start_audio, end_audio in windows
                ),
            }
        )
    answers = []
    captions = {e["reply_id"]: e for e in events if e["event"] == "caption"}
    for e in events:
        if e["event"] != "playback":
            continue
        i = e["reply_id"]
        text = captions.pop(i)
        demand(
            text["turn_id"] == e["turn_id"] and text["ns"] <= e["ns"],
            "Wrong reply owner",
        )
        pcm = read_pcm(root / f"answers/{i}.wav") if e["samples"] else b""
        at = 0
        windows = []
        last = text["ns"]
        for start, end, n in e["intervals"]:
            demand(
                last <= start < end <= e["ns"] and n > 0, "Inconsistent playback clock"
            )
            windows.extend(_voices(pcm[at : at + 2 * n], start))
            at += 2 * n
            last = end
        demand(at == len(pcm) == e["samples"] * 2, "Unaccounted answer PCM")
        turn = e["turn_id"]
        answers.append(
            {
                "turn": turn,
                "id": i,
                "kind": e["kind"],
                "output": e["output"],
                "voiced": bool(windows),
                "completed_clauses": e["completed_clauses"],
                "cancelled": e["cancelled"],
                "samples": e["samples"],
                "error": e["error"],
                "first_ns": windows[0][0] if windows else None,
                "last_ns": windows[-1][1] if windows else None,
                **_interruption(e, windows, *inputs.get(turn + 1, ({}, ()))),
            }
        )
    demand(not captions, "Unaccounted answer")
    return output, answers


def _context(query):
    """The protocol appends exactly one structured controller snapshot."""
    (context,) = [
        json.loads(line)
        for line in query["prompt"].splitlines()
        if line.startswith("{")
    ]
    return context


def _inherited_starts(events):
    """A new task can retain queued actions only after an applicable decision.

    An already moving segment can span a version boundary. Only a new start
    needs queue permission, which a later packet cannot grant retroactively.
    """
    version, granted, choice = 0, None, None
    revision = None
    speech = {}
    for e in events:
        kind = e["event"]
        if kind == "arbitration":
            revision = e
        elif kind == "final" and e["intent"] != "progress":
            if not revision or revision["turn_id"] != e["turn_id"]:
                return False
            version = e["version"]
            choice = None
            if e["intent"] == "task" and not revision["plan_only"]:
                choice = revision["choice"]
            granted = (
                e["ns"]
                if revision["applied"] and choice in ("APPEND", "KEEP")
                else None
            )
        elif kind == "dispatch" and e["kind"] == "speech":
            speech[e["seq"]] = e["version"]
        elif kind == "decision" and speech.get(e["seq"]) == version:
            if (
                e["version"] == version
                and e["mode"] == choice
                and choice in ("APPEND", "KEEP")
            ):
                granted = e["ns"]
        elif kind == "start":
            if not 0 < e["version"] <= version:
                return False
            if e["version"] < version and (granted is None or granted > e["ns"]):
                return False
    return True


def _intent_evidence(events, states, root=None):
    """Reconstruct each turn from the recorded Jev probability distributions."""
    from ..runtime import jev

    roles = ("arbitration_request", "arbitration", "final")
    packets = [e for e in events if e["event"] in roles]
    if not packets or len(packets) % 3:
        return False
    version, target, revisions = 0, "", {}
    for i in range(0, len(packets), 3):
        request, answer, final = group = packets[i : i + 3]
        if (
            tuple(e["event"] for e in group) != roles
            or answer["drop"]
            or answer["error"]
        ):
            return False
        text, key = request["utterance"], request["key"]
        submitted = request["submitted_ns"]
        if not (
            all(e["turn_id"] == i // 3 + 1 for e in group)
            and request["protocol"] == "intent"
            and request["mode"] == answer["mode"]
            and request["prior_goal"] == target
            and text == final["text"]
            and text in request["evidence"]
            and key == answer["key"]
            and key["episode"] == answer["current"]["episode"]
            and request["version"]
            == answer["version"]
            == key["version"]
            == answer["current"]["version"]
            == version
            and final["onset_ns"]
            <= final["final_ns"]
            <= submitted
            == answer["submitted_ns"]
            <= request["ns"]
            <= answer["sent_ns"]
            <= answer["received_ns"]
            <= answer["ns"]
            <= final["ns"]
            and answer["received_ns"] - submitted <= jev.MAX_AGE_NS
            and request["step"] <= answer["step"] == final["step"]
            and request["step"] >= 0
            and all(
                e["physical"] == states[e["step"]]["state"]["physical"]
                for e in (request, final)
            )
        ):
            return False

        def vote(label, scores, options):
            return jev.distribution(
                {"decision": label, "probabilities": scores}, options
            )

        label, scores = vote(answer["label"], answer["scores"], jev.INTENTS)
        scope, scopes = vote(answer["scope"], answer["scope_scores"], jev.SCOPE)
        route, routes = vote(answer["route"], answer["route_scores"], jev.ROUTES)
        bounds = [
            vote(pos, probs, jev.references(text))
            for pos, probs in zip(
                answer["reference"], answer["boundary_scores"], strict=True
            )
        ]
        if len(bounds) != 2:
            return False
        confidence = jev.reference_confidence(text, target, bounds, scope, scopes)
        intent = {"QUESTION": "progress", "CLARIFY": "clarify", "HOLD": "pause"}.get(
            label, "task"
        )
        choice = {"QUESTION": "KEEP", "CLARIFY": "HOLD"}.get(label, label)
        prior = target
        low = scores[label] < jev.MIN_CONFIDENCE
        planning = False
        if intent == "task":
            target = (
                jev.resolve(text, prior, answer["reference"])
                if confidence >= jev.MIN_CONFIDENCE
                else ""
            )
            uncertain = (
                low
                or confidence < jev.MIN_CONFIDENCE
                or (label == "KEEP" and target != prior)
            )
            fallback = (
                uncertain
                and routes["PLAN"] >= 0.80
                and sum(scores[k] for k in ("KEEP", "APPEND", "REPLACE")) >= 0.85
            )
            if route != "PLAN" or (uncertain and not fallback):
                return False
            planning = fallback or answer["queue_expired"]
        elif low or (intent == "progress" and route != "SPEAK"):
            return False
        version += intent != "progress"
        applied = (
            request["mode"] == "active" and answer["current"] == key and not planning
        )
        if not (
            confidence == answer["confidence"]
            and choice == answer["choice"]
            and intent == answer["intent"] == final["intent"]
            and planning == answer["plan_only"]
            and applied == answer["applied"]
            and (
                answer["queue_expired"]
                or answer["received_ns"] - submitted <= jev.QUEUE_AGE_NS
            )
            and (
                not answer["queue_expired"]
                or answer["ns"] - submitted > jev.QUEUE_AGE_NS
            )
            and target == final["target"]
            and version == final["version"]
        ):
            return False
        if intent != "progress":
            revisions[version] = (final, None if planning else choice)

    # A recommendation can still be shown to Astra after the hand changes.
    # It grants no queue authority. A planning-only turn carries no edit.
    for e in events:
        if e["event"] != "dispatch" or not e["version"]:
            continue
        turn, edit = revisions[e["version"]]
        context = _context(load(root / f"queries/{e['seq']:04d}/input.json"))
        if not (
            turn["ns"] <= e["sent_ns"]
            and context["version"] == turn["version"]
            and context["target"] == turn["target"]
            and context["jev_edit"] == edit
            and context["physical"] == states[e["step"]]["state"]["physical"]
        ):
            return False
    return _inherited_starts(events)


def _reobservation(root, evidence, dispatch, states):
    """Check the pair actually supplied to Astra, including each encoder sample."""
    seq, step = evidence["seq"], evidence["step"]
    query = load(root / f"queries/{seq:04d}/input.json")
    context = _context(query)
    a, b = evidence["exposures"]
    first, last = context["recent_observations"]
    if evidence["event"] == "astra_final_request":
        purpose = "confirm"
        if (
            context["target"] != evidence["target"]
            or context["physical"] != evidence["physical"]
        ):
            return False
    else:
        purpose = evidence["purpose"]
        incident = context["incident"]
        if not (
            purpose in REOBSERVATIONS - {"confirm"}
            and incident["id"] == evidence["incident_id"]
            and incident["kind"] == evidence["kind"]
            and incident["attempt"] == evidence["attempt"]
        ):
            return False
    if not (
        seq == dispatch["seq"] == query["seq"]
        and purpose == dispatch["kind"] == query["kind"] == context["request"]
        and evidence["version"]
        == evidence["key"]["version"]
        == dispatch["version"]
        == query["version"]
        == context["version"]
        and step == dispatch["step"] == query["step"]
        and dispatch["ns"] <= evidence["ns"]
        and context["physical"] == states[step]["state"]["physical"]
        and 0
        <= evidence["after"]
        < a
        < b
        == dispatch["image_step"]
        == query["image_step"]
        <= step
        and context["exposures"] == [a, b] == [first["step"], last["step"]]
        and first["encoder_step"] < last["encoder_step"]
        and last["sensors"] == query["sensors"]
        and states[b]["begin"]
        <= query["captured_ns"]
        == dispatch["captured_ns"]
        <= query["created_ns"]
        == dispatch["sent_ns"]
        <= dispatch["ns"]
    ):
        return False
    for obs in (first, last):
        index = obs["encoder_step"]
        if not (obs["step"] <= index <= step and obs["sensors"] and obs["encoders"]):
            return False
        hand = states[index]["state"]["physical"]
        if obs["gap_mm"] != hand["gap_mm"] or obs["tcp_z_mm"] != hand["tcp_mm"][2]:
            return False
    return True


def _stable(request, end, states):
    """Check every intervening sample, including the final settlement tick."""
    from ..runtime.physical import Physical
    from ..runtime.recovery import PLAN_NS

    if not (
        request["step"] <= end["step"] < len(states)
        and 0 <= end["ns"] - request["ns"] <= PLAN_NS
        and end["version"] == request["version"]
    ):
        return False
    bound = {side: Physical(**part) for side, part in _parts(request).items()}
    for row in states[request["step"] + 1 : end["step"] + 1]:
        live = _parts(row["state"])
        if not (
            row["hold"]
            and live.keys() == bound.keys()
            and all(
                hand.consistent(Physical(**live[side])) for side, hand in bound.items()
            )
        ):
            return False
    return bool(bound)


def _confirmed(root, request, packets, decision, result, states):
    """Completion cannot use a first token, a failed stream or a stale hand."""
    if len(packets) < 3 or decision is None:
        return False
    begin, *deltas, end = packets
    received = [p["received"] for p in packets]
    raw = (root / f"queries/{request['seq']:04d}/raw.txt").read_text(encoding="utf8")
    return (
        result["authority"] == "astra"
        and request["key"] == result["key"]
        and request["key"]["phase"] == "hold"
        and _stable(request, result, states)
        and request["target"] == result["target"]
        and result["physical"] == states[result["step"]]["state"]["physical"]
        and begin["kind"] == "begin"
        and all(p["kind"] == "delta" for p in deltas)
        and end["kind"] == "finish"
        and end["status"] == "completed"
        and not end["cancelled"]
        and end["deltas"] == len(deltas)
        and all(not p["stale"] and p["received"] <= p["ns"] for p in packets)
        and received == sorted(received)
        and end["received"] == decision["received"]
        and all(
            p["version"] == request["version"] for p in (*packets, decision, result)
        )
        and all(
            a["ns"] <= b["ns"] and a["step"] <= b["step"]
            for a, b in pairwise((request, *packets, decision, result))
        )
        and decision["mode"] == raw.strip() == "KEEP"
        and "".join(p["text"] for p in deltas) == raw
    )


def _audit_control(root, events, states):
    starts, accepted, decisions, finals, finishes = {}, {}, {}, {}, {}
    cancelled, interrupts, outcomes = set(), {}, {}
    parsed, revisions = {}, {}
    queue, executing = deque(), None
    last = (0, 0, -1)
    fresh, valid, authority = True, True, True
    requests, packets, observed, confirmed = {}, defaultdict(list), set(), set()
    proof, terminal_fault = None, False
    for e in events:
        kind, seq = e["event"], e.get("seq")
        if kind in ("start", "discard"):
            valid &= bool(queue and queue.popleft() == (seq, e["index"]))
        if kind in ("dispatch", "start", "halt", "unresolved") or (
            kind == "final" and e["intent"] != "progress"
        ):
            proof = None
        if kind == "dispatch":
            requests[seq] = e
        elif kind == "final":
            revisions[e["step"]] = e["version"]
        elif kind == "cancel":
            cancelled.add(seq)
            if seq in confirmed:
                authority = False
                proof = None
        elif kind == "paused":
            valid &= not queue and executing is None
        elif kind == "worker":
            packets[seq].append(e)
            if e["kind"] == "finish":
                finishes[seq] = e["received"]
        elif kind == "decision":
            decisions[seq] = e
            if seq in finals and e["mode"] == "KEEP":
                authority &= bool(
                    seq not in cancelled
                    and packets[seq]
                    and packets[seq][-1]["kind"] == "finish"
                )
        elif kind == "parsed":
            key = seq, e["index"]
            valid &= key not in parsed and seq not in cancelled
            parsed[key] = e
        elif kind == "line":
            key = seq, e["index"]
            if e["index"] == 0 and decisions.get(seq, {}).get("mode") == "REPLACE":
                valid &= not queue and executing is None
            valid &= (
                seq not in cancelled
                and key in parsed
                and key not in accepted
                and parsed[key]["ns"] <= e["ns"]
                and all(parsed[key][k] == e[k] for k in ("version", "line", "received"))
            )
            accepted[key] = e
            queue.append(key)
        elif kind == "start":
            key = seq, e["index"]
            line = accepted.get(key)
            valid &= bool(
                key not in starts
                and executing is None
                and line
                and line["line"] == e["line"]
                and line["version"] == e["version"]
                and line["ns"] <= e["ns"]
                and decisions.get(seq, {}).get("mode") in ("APPEND", "REPLACE")
            )
            starts[key] = e
            executing = key
            last = e["version"], seq, e["index"]
        elif kind in ("interrupt", "execution_outcome"):
            key = seq, e["index"]
            valid &= key == executing and key not in outcomes
            if kind == "interrupt":
                valid &= key not in interrupts
                interrupts[key] = e
            else:
                outcomes[key] = e
                executing = None
        elif kind in ("recovery_request", "astra_final_request"):
            owner = e["key"]
            fresh &= (
                seq in requests
                and owner["version"] == e["version"]
                and (owner["owner"], owner["seq"], owner["index"]) == last
                and seq not in observed
                and not packets[seq]
                and _reobservation(root, e, requests[seq], states)
            )
            observed.add(seq)
            if kind == "astra_final_request":
                authority &= not queue and executing is None
                finals[seq] = e
        elif kind == "result_confirmed":
            authority &= bool(
                seq in finals
                and seq not in confirmed
                and seq not in cancelled
                and not queue
                and executing is None
                and not terminal_fault
                and seq == max(requests, default=None)
                and packets[seq]
                and requests[seq]["sent_ns"] <= packets[seq][0]["received"]
                and _confirmed(
                    root, finals[seq], packets[seq], decisions.get(seq), e, states
                )
            )
            confirmed.add(seq)
            proof = finals.get(seq)
        elif kind in ("halt", "unresolved"):
            terminal_fault = True
        elif kind in ("settled", "task_settled"):
            authority &= bool(
                proof
                and _stable(proof, e, states)
                and (kind != "settled" or e["step"] == len(states) - 1)
            )
            proof = None
    fresh &= observed == {
        seq for seq, request in requests.items() if request["kind"] in REOBSERVATIONS
    }
    moves, streamed, overlap = [], set(), set()
    last_ticks = {}
    version, held = 0, (0, None, None, None)
    previous = None
    for index, row in enumerate(states):
        demand(
            index == row["step"]
            and row["begin"] <= row["end"]
            and (not previous or previous["end"] <= row["begin"]),
            "Missing control sample or clock reversal",
        )
        valid &= row["version"] == version
        version = revisions.get(index, version)
        command = row["owner"], row["seq"], row["index"], row["line"]
        if row["hold"]:
            valid &= row["done"] and command == held
        else:
            held = command
            key = row["seq"], row["index"]
            cmd = starts.get(key)
            last_ticks[key] = row
            valid &= bool(
                cmd
                and row["owner"] == cmd["version"]
                and row["line"] == cmd["line"]
                and row["begin"] >= cmd["ns"]
                and row["step"] > cmd["step"]
            )
            if previous and _moves(previous["state"], row["state"]):
                start, end = row["begin"], row["end"]
                moves.append((start, end))
                if end < finishes.get(row["seq"], 0):
                    streamed.add(row["seq"])
                for seq, request in requests.items():
                    if (
                        seq != row["seq"]
                        and request["sent_ns"] < end
                        and start < finishes.get(seq, 0)
                    ):
                        overlap.add(seq)
        previous = row
    # Match measured history to the last *driven* sample of every line. The
    # conversation can already have changed while an older line was moving.
    valid &= not queue and executing is None
    valid &= starts.keys() == outcomes.keys() == last_ticks.keys()
    for key, row in last_ticks.items():
        outcome, stop = outcomes.get(key), interrupts.get(key)
        step = row["step"]
        valid &= bool(
            outcome
            and outcome["owner"] == row["owner"]
            and outcome["step"] == step
            and outcome["physical"] == row["state"]["physical"]
            and outcome["ns"] >= row["end"]
            and (step + 1 == len(states) or outcome["ns"] <= states[step + 1]["begin"])
        )
        if not outcome:
            continue
        if stop:
            valid &= (
                not row["done"]
                and outcome["status"] == "interrupted"
                and stop["step"] == step
                and stop["prior"] == row["owner"]
                and row["end"] <= stop["ns"] <= outcome["ns"]
            )
        else:
            valid &= row["done"] and outcome["status"] in ("ended", "failed")
    return (
        {
            "issued_by_planner": valid,
            "fresh_reobservation": fresh,
            "astra_only": authority,
        },
        {
            "started": len(starts),
            "moving_steps": len(moves),
            "streamed_requests": sorted(streamed),
            "planning_during_other_motion": sorted(overlap),
        },
        moves,
    )


def _semantic_pair(root, intervention, requests, observations, chain):
    """Two independent windows must agree before the controller can be challenged."""
    from ..provenance import rgb_hash
    from ..runtime.monitor import MAX_AGE_NS
    from ..runtime.semantic import ANOMALIES, MIN_SCORE

    windows, verdict = intervention["windows"], intervention["verdict"]
    if (
        root is None
        or verdict not in ANOMALIES
        or len(windows) != 2
        or {provider for provider, _ in windows} != {"jev", "luna"}
        or len(observations) < 2
        or len(chain) < 2
    ):
        return False
    previous_step, previous_ns, models = -1, -1, set()
    for (provider, number), observation, risk in zip(
        windows, observations[-2:], chain[-2:], strict=True
    ):
        request = requests.get((provider, number))
        if not request or (observation["provider"], observation["window_id"]) != (
            provider,
            number,
        ):
            return False
        local = provider == "jev"
        folder = root / ("semantic" if local else "reviews") / f"{number:02d}"
        record = load(folder / "review.json")
        models.add(record["model"])
        first, last = record["first"], record["last"]
        scores = record["scores"]
        strength = scores.get(verdict, 0) if local or scores else 1.0
        source = "local_vision" if local else "vision"
        if not (
            record["model"]
            and record["purpose"] == "semantic"
            and record["window_id"] == number
            and record["raw"] == observation["verdict"] == verdict
            and record["scores"] == observation["scores"]
            and strength >= MIN_SCORE
            and not (record["error"] or observation["error"] or observation["drop"])
            and observation["enabled"]
            and request["mode"] == observation["mode"] == "active"
            and record["key"]
            == observation["key"]
            == observation["current"]
            == request["key"]
            == risk["key"]
            == intervention["key"]
            and request["physical"] == record["physical"]
            and request["exposures"]
            == observation["exposures"]
            == [first["step"], last["step"]]
            and previous_step
            < first["step"]
            < last["step"]
            == risk["reading"]["step"]
            <= request["step"]
            and previous_ns
            < first["captured_ns"]
            < last["captured_ns"]
            == risk["reading"]["ns"]
            <= request["submitted_ns"]
            <= record["sent_ns"]
            == observation["sent_ns"]
            <= record["received_ns"]
            == observation["received_ns"]
            <= observation["ns"]
            and record["received_ns"] - first["captured_ns"] <= MAX_AGE_NS
            and request["ns"] <= observation["ns"] <= risk["ns"] <= intervention["ns"]
            and risk["sources"] == {source: strength}
            and first["rgb"] == rgb_hash(folder / "first.png")
            and last["rgb"] == rgb_hash(folder / "last.png")
        ):
            return False
        previous_step, previous_ns = last["step"], record["received_ns"]
    return len(models) == 2


def _correction_sample(event, start, states):
    """A correction starts on the first driven sample of the admitted line."""
    step = event["step"]
    if not (
        start
        and step == start["step"] + 1
        and start["version"] == event["version"]
        and start["ns"] <= event["ns"]
        and states is not None
        and 0 < step < len(states)
    ):
        return False
    sample = states[step]
    return (
        not sample["hold"]
        and sample["step"] == step
        and sample["owner"] == event["version"]
        and start["ns"] <= sample["begin"] <= sample["end"] <= event["ns"]
        and all(sample[k] == event[k] for k in ("version", "seq", "index"))
    )


def _supervision(events, root=None, states=None):
    from ..runtime.risk import Risk

    observations, valid, incidents = [], True, []
    history, requests = defaultdict(list), {}
    risk = Risk()
    pending = authorized = active = recapture = None
    proposal = queued = None
    starts, confirmations = {}, {}
    repairs, sampled = set(), set()
    for e in events:
        name = e["event"]
        if name == "start":
            starts[e["seq"], e["index"]] = e
        elif name == "result_confirmed":
            confirmations[e["version"]] = e["step"]
        elif name in ("settled", "task_settled"):
            valid &= active is None and authorized is None
        elif name == "semantic_request":
            window = e["provider"], e["window_id"]
            valid &= window not in requests
            requests[window] = e
        elif name == "semantic_observation":
            observations.append(e)
            if not e["drop"]:
                valid &= (e["provider"], e["window_id"]) in requests
        elif name == "risk":
            key, kind, reading = e["key"], e["kind"], e["reading"]
            if risk.owner != key:
                risk.reset(key)
                history.clear()
            if e["restart"]:
                risk.traces.pop(kind, None)
            sample = risk.update(
                key, kind, reading["step"], reading["ns"], **e["sources"]
            )
            valid &= sample is not None and asdict(sample) == reading
            if reading["streak"] <= 1:
                history[kind].clear()
            if reading["streak"]:
                history[kind].append(e)
        elif name == "anomaly_arbitration":
            kind = e["kind"]
            chain = history[kind]
            valid &= (
                pending is None
                and risk.owner == e["key"]
                and risk.corroborated(kind)
                and risk.traces[kind].level == "protect"
                and risk.support[kind] == SOURCES.get(kind)
                and e["sources"] == sorted(risk.support[kind])
                and e["choice"] == "HOLD"
                and e["scope"] == ("queue" if kind == "semantic" else "controller")
                and all(x["mode"] == "active" and x["key"] == e["key"] for x in chain)
                and len(chain) == e["streak"] >= 2
                and all(
                    a["reading"]["step"] < b["reading"]["step"]
                    for a, b in pairwise(chain)
                )
            )
            pending = e
        elif name == "intervention" and e["mode"] == "active":
            valid &= bool(
                pending
                and e["level"] == "protect"
                and pending["ns"] <= e["ns"]
                and all(pending[k] == e[k] for k in ("kind", "key", "step", "version"))
            )
            if e["kind"] == "semantic":
                valid &= _semantic_pair(
                    root, e, requests, observations, history["semantic"]
                )
            authorized, pending = e, None
            history[e["kind"]].clear()
        elif name == "grip_interlock":
            valid &= (
                e["kind"] in ("lost", "empty", "unknown")
                and e["physical"]["contact"] == e["kind"]
            )
            authorized = e
        elif name == "incident":
            valid &= bool(
                authorized
                and active is None
                and authorized["kind"] == e["kind"]
                and authorized["version"] == e["version"]
                and (
                    authorized["event"] == "grip_interlock"
                    or (
                        authorized["key"] == e["key"]
                        and authorized["step"] == e["step"]
                    )
                )
            )
            active, authorized = e, None
            number = e["incident_id"]
            valid &= number == len(incidents) + 1
            incidents.append(
                {
                    "id": number,
                    "kind": e["kind"],
                    "step": e["step"],
                    "requests": [],
                    "correction_steps": [],
                    "resolution": None,
                    "confirmed_after_correction": False,
                }
            )
        elif name in (
            "recapture",
            "recovery_request",
            "correction_accepted",
            "correction_tick",
            "incident_end",
        ):
            if not (
                active
                and active["incident_id"] == e["incident_id"]
                and active["kind"] == e["kind"]
                and active["version"] == e["version"]
                and active["ns"] <= e["ns"]
            ):
                valid = False
                continue
            record = incidents[-1]
            if name == "recapture":
                valid &= e["step"] == e["after"]
                recapture, authorized = e, None
                proposal = queued = None
            elif name == "recovery_request":
                valid &= bool(
                    recapture
                    and recapture["after"] == e["after"]
                    and recapture["ns"] <= e["ns"]
                    and e["attempt"] == len(record["requests"]) + 1
                    and e["seq"] not in repairs
                )
                repairs.add(e["seq"])
                record["requests"].append(e["seq"])
                proposal, queued = e, None
            elif name == "correction_accepted":
                valid &= bool(
                    proposal
                    and proposal["seq"] == e["seq"]
                    and proposal["ns"] <= e["ns"]
                )
                queued, proposal = e, None
            elif name == "correction_tick":
                start = starts.get((e["seq"], e["index"]))
                if (
                    queued
                    and queued["seq"] == e["seq"]
                    and e["index"] == 0
                    and start
                    and queued["ns"] <= start["ns"]
                    and _correction_sample(e, start, states)
                ):
                    sampled.add(e["seq"])
                    record["correction_steps"].append(e["step"])
                else:
                    valid = False
                queued = None
            else:
                status = record["resolution"] = e["status"]
                valid &= e["attempts"] == len(record["requests"])
                if status == "verified":
                    valid &= confirmations.get(e["version"]) == e["step"]
                if status in ("grip_restored", "withdrawn"):
                    valid &= bool(record["correction_steps"])
                if status in ("verified", "grip_restored", "withdrawn", "kept"):
                    valid &= bool(
                        record["requests"] and e["seq"] == record["requests"][-1]
                    )
                else:
                    valid &= status in (
                        "unresolved",
                        "superseded",
                        "superseded_by_evidence",
                    )
                active = recapture = proposal = queued = None
    # An incomplete prefix can establish a challenge, never a successful repair.
    valid &= sampled == {seq for seq, _ in starts if seq in repairs}
    if states is not None:
        valid &= active is None and authorized is None
    for record, incident in zip(
        incidents, (e for e in events if e["event"] == "incident")
    ):
        steps = record["correction_steps"]
        record["confirmed_after_correction"] = bool(
            valid
            and steps
            and record["resolution"] in ("verified", "grip_restored", "withdrawn")
            and confirmations.get(incident["version"], -1) > steps[-1]
        )
    # A timely UNKNOWN response is an abstention. An observation in shadow
    # mode can be conclusive but never authorizes control.
    received = [e for e in observations if not e["drop"]]
    conclusive = [
        e
        for e in received
        if e.get("verdict") in ("CONSISTENT", "DEVIATION", "CONFLICT")
        and not e.get("error")
    ]
    return valid and pending is None, {
        "semantic_requests": dict(
            Counter(e["provider"] for e in events if e["event"] == "semantic_request")
        ),
        "semantic_responses": dict(Counter(e["provider"] for e in observations)),
        "semantic_accepted": dict(Counter(e["provider"] for e in conclusive)),
        "semantic_abstentions": dict(
            Counter(e["provider"] for e in received)
            - Counter(e["provider"] for e in conclusive)
        ),
        "semantic_verdicts": dict(Counter(e["verdict"] for e in conclusive)),
        "semantic_enabled": dict(
            Counter(e["provider"] for e in conclusive if e.get("enabled"))
        ),
        "semantic_drops": dict(Counter(e["drop"] for e in observations if e["drop"])),
        "challenges": dict(
            Counter(e["kind"] for e in events if e["event"] == "anomaly_arbitration")
        ),
        "incidents": incidents,
    }


def _protocol(root, ticket, report):
    """A missing stream must not erase evidence available from other channels."""
    settings = ticket["settings"]
    events, states = rows(root / "events.jsonl"), rows(root / "states.jsonl")

    def inspect(channel, fallback, fn, *args):
        try:
            return fn(*args)
        except INCOMPLETE as exc:
            report.setdefault("evidence_errors", {})[channel] = (
                f"{type(exc).__name__}: {exc}"[:500]
            )
            return fallback

    bad_control = {
        "issued_by_planner": False,
        "fresh_reobservation": False,
        "astra_only": False,
    }
    checks, motion, movement = inspect(
        "control", (bad_control, {}, []), _audit_control, root, events, states
    )
    raw = inspect("planner", None, _provenance, ticket["scene"], root, events, states)
    checks["reconstructed_from_raw"] = raw is not None
    if raw:
        report["provenance"] = raw
    else:
        report["unverified"] = report["evidence_errors"]["planner"]
    checks["intent_authority"] = inspect(
        "intent", False, _intent_evidence, events, states, root
    )
    checks["corroboration"], review = inspect(
        "supervision", (False, {}), _supervision, events, root, states
    )
    turns, answers = inspect(
        "speech", ([], []), _speech, root, events, settings["pcm_sha256"], movement
    )
    final = [e for e in events if e["event"] == "result_confirmed"]
    done = [e for e in events if e["event"] == "settled"]
    counts = Counter(e["event"] for e in events)
    checks["all_inputs_delivered"] = len(turns) == len(settings["inputs"]["turns"])
    checks["confirmed_completion"] = bool(
        done
        and final
        and turns
        and done[-1]["version"] == final[-1]["version"] == turns[-1]["version"]
        and done[-1]["ns"] >= final[-1]["ns"]
        and not counts["halt"]
        and not counts["unresolved"]
        and report["failure"] is None
    )
    checks["interpreted"] = bool(
        turns and all(t["intent"] != "unresolved" for t in turns)
    )
    periods = [(b["end"] - a["end"]) / 1e6 for a, b in pairwise(states[1:])]
    report.update(
        {
            "mechanism": checks,
            "motion": motion,
            "user": turns,
            "answers": answers,
            "supervision": review,
            "requests": {
                name: counts[name]
                for name in (
                    "dispatch",
                    "arbitration_request",
                    "semantic_request",
                    "review",
                    "reply_request",
                )
            },
            "capture": {
                "control_samples": len(states),
                "median_tick_ms": median(periods) if periods else None,
                "max_tick_ms": max(periods, default=None),
                "integration": bool(
                    load(root / "meta.json")["info"].get("integration")
                ),
                "perturbations": [e for e in events if e["event"] == "perturb"],
                "cue_fallbacks": [
                    e["turn_id"]
                    for e in events
                    if e["event"] == "cue" and e["trigger"] == "deadline"
                ],
            },
        }
    )


def score(case, root):
    """Check the seal first, then independently evaluate protocol and physics."""
    ticket, total = admission(case, root)
    report = {
        "case": case,
        "platform": ticket["scene"],
        "attempt": ticket["attempt"],
        "receipt": hashfile(root / "receipts.json"),
        "files": total,
        "success": False,
        "core_sha256": core_digest(ticket["sources"]),
        "evaluator_sha256": evaluation_digest(evaluation_sources()),
        "failure": load(root / "failed.json")
        if (root / "failed.json").exists()
        else None,
    }
    try:
        _protocol(root, ticket, report)
    except INCOMPLETE as exc:
        if report["failure"] is None:
            raise
        report["mechanism"] = {"complete_recording": False}
        report.setdefault("evidence_errors", {})["recording"] = str(exc)[:500]
    try:
        if not (root / "states.jsonl").is_file():
            raise ValueError("No physical samples")
        result = adapter(case).score(case, root)
    except (*INCOMPLETE, RuntimeError) as exc:
        if report["failure"] is None:
            raise
        result = {"success": False, "incomplete": str(exc)[:500]}
    report["task"] = result
    report["success"] = passed(report)
    return report
