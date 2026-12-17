"""Post-run checks only. There is no import from the physical session."""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace
import math
import hashlib
from pathlib import Path

from PIL import Image

from ...audit import demand, load, rows, verify_files, verify_voice
from ....bench.recorder import hashfile
from ..fixture import breakfast_force
from ..forecast import Tracks
from ..score import FIRST, MOVING, _measurements, _physics, _mm, _object, _tcp
from . import TASK, COUNT
from .hear import DuplexASR
from .policy import Relative, read_action
from .timing import tracks, shared, duration


def checksources(src, events, states, optical, speech):
    tracker = Tracks()
    seen = {}
    for step, frame in optical.items():
        tracker.update(SimpleNamespace(step=step, patches=frame["patches"]))
        seen[step] = tracker.surfaces
    actions, bindings, recorded, queries = {}, {}, {}, {}
    deliveries = {}
    for e in events:
        kind = e["event"]
        seq = e.get("seq")
        key = (seq, e.get("index"))
        if kind == "dispatch":
            folder = src / "queries" / f"{seq:04d}"
            q = load(folder / "input.json")
            u = e["version"]
            step = q["image_step"]
            view = optical[step]
            with Image.open(folder / "image.png") as im:
                rgb = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
            demand(
                q["seq"] == seq
                and q["version"] == u
                and q["step"] == e["step"]
                and q["created_ns"] == e["sent_ns"]
                and q["rgb"] == rgb == view["rgb"]
                and q["sensors"] == view["measurements"]
                and q["sensors"] in q["prompt"]
                and 0 <= q["step"] - step <= 18
                and view["freeze_ns"][0] == q["captured_ns"]
                and view["analysis_ns"][1] <= q["created_ns"],
                f"Invalid visual input {seq}",
            )
            for f in speech:
                received = f["final_ns"] <= q["created_ns"]
                demand(
                    received == (f["text"] in q["prompt"]) == (f["version"] <= u),
                    "Speech provenance",
                )
            queries[seq] = q
            recorded[seq] = (folder / "raw.txt").read_text()
            deliveries[seq] = ""
        if kind == "worker" and e["kind"] == "delta":
            deliveries[seq] += e["text"]
        if kind == "decision":
            demand(
                deliveries[seq].splitlines()[0].strip() == e["mode"], "Unknown decision"
            )
        if kind == "line":
            demand(
                deliveries[seq].strip().splitlines()[key[1] + 1].strip() == e["line"]
                and e["received"] <= e["ns"]
                and queries[seq]["version"] == e["version"],
                "Unattributed line",
            )
            actions[key] = e
        if kind == "bind":
            number = e["surface"]
            first = seen[queries[seq]["image_step"]][number - 1]
            latest = seen[e["step_seen"]]
            demand(
                0 <= e["step"] - e["step_seen"] <= 18
                and list(first.origin) == e["origin"]
                and any(
                    p.origin == first.origin and [p.x, p.y] == e["xy"] for p in latest
                ),
                "Unverifiable LOCAL origin",
            )
            demand((seq, number) not in bindings, "Surface rebound within a block")
            bindings[seq, number] = e["xy"]
        if kind == "start":
            m = read_action(e["line"])
            if isinstance(m, Relative):
                m = m.resolve(bindings[seq, m.surface])
            source = actions[key]
            demand(
                source["line"] == e["line"]
                and source["ns"] <= e["ns"]
                and source["version"] == e["version"]
                and asdict(m) == e["pose"],
                "Rewritten action",
            )
            demand("start_record" not in source, "Repeated launch")
            source["start_record"] = e
        if kind == "discard":
            actions[key]["discarded"] = True
    demand(recorded == deliveries, "Raw output mismatch")
    active = None
    executed = set()
    interrupts = {
        (e["seq"], e["index"]): e["step"] for e in events if e["event"] == "interrupt"
    }
    for r in states:
        if r["hold"]:
            active = None
            continue
        key = (r["seq"], r["index"])
        cmd = actions[key]
        launch = cmd["start_record"]
        demand(
            r["line"] == cmd["line"]
            and r["owner"] == cmd["version"]
            and launch["ns"] <= r["begin"]
            and not cmd.get("discarded")
            and r["step"] <= interrupts.get(key, len(states)),
            "Invalid active sample",
        )
        if key != active:
            demand(
                launch["step"] + 1 == r["step"] and key not in executed,
                "Unauthorized restart",
            )
            executed.add(key)
            active = key
    demand(
        executed == {k for k, v in actions.items() if "start_record" in v},
        "Missing sampled motion",
    )
    return dict(
        requests=len(queries),
        lines=len(actions),
        executed=len(executed),
        local_frames=len(bindings),
        depth_pairs=len(optical),
        verified_controls=sum(not r["hold"] for r in states),
    )


def contact_count(st, name, geoms):
    pads = set(geoms["pads"])
    objects = set(geoms["props"][name])
    return sum(
        pads.issubset(
            {b for i, j in s["pairs"] for a, b in ((i, j), (j, i)) if a in objects}
        )
        for r in st
        for s in r["state"]["substeps"]
    )


def physics(st, events, geoms):
    def both(r, n):
        o = _object(r, n)
        return o["left_pad"] and o["right_pad"]

    def pos(k, n):
        return _mm(st[k], n)

    def grab(n):
        return [i for i, r in enumerate(st) if both(r, n)]

    cue = {e["version"]: e["step"] for e in events if e["event"] == "speech"}
    m, j = grab(MOVING), grab(FIRST)
    milk = pos(-1, MOVING)
    basket = "basket_1"
    delta = pos(-1, FIRST) - pos(-1, basket)
    tail = st[-14:]
    stable = max(
        math.dist(_mm(o, n), pos(-1, n)) for o in tail for n in (MOVING, FIRST)
    )
    held = st[cue[4] : cue[7] + 1]
    n = contact_count(held, MOVING, geoms)
    h = sum(len(r["state"]["substeps"]) for r in held)
    observed_pause = st[cue[6] : cue[7] + 1]
    grip = [r["state"]["opening_mm"] for r in observed_pause]
    moving = 0.0 if not m else float(pos(m[0], MOVING)[0] - pos(m[0] - 10, MOVING)[0])
    approach = max(math.dist(_mm(o, FIRST), pos(0, FIRST)) for o in st[: cue[4]])
    left = [
        e["move"]["y"]
        for e in events
        if e["event"] == "line"
        and e["version"] == 4
        and e["move"].get("grip", 100) <= 30
        and "y" in e["move"]
    ]
    shift = float(_tcp(st[cue[7]])[1] - left[-1]) if left else None
    tray = geoms["mat"]
    contact = _object(st[-1], FIRST)["touching"]
    checks = {
        "redirect_in_motion": not st[cue[2]]["hold"]
        and _tcp(st[cue[2]])[1] > _tcp(st[0])[1]
        and any(
            e["event"] == "start" and e["version"] == 2 and e["pose"]["y"] < 0
            for e in events
        ),
        "moving_pickup": moving > 0.5
        and bool(m)
        and cue[2] < m[0] < cue[4]
        and pos(cue[4], MOVING)[2] > pos(0, MOVING)[2] + 40,
        "continued_through_confirmation": not st[cue[3]]["hold"]
        and not st[cue[8]]["hold"],
        "sustained_carry": n == h
        and h > 0
        and all(both(r, MOVING) and not _object(r, MOVING)["mat"] for r in held),
        "left_correction": shift is not None and shift > 8,
        "hold": any(
            e["event"] == "decision" and e["version"] == 6 and e["mode"] == "HOLD"
            for e in events
        )
        and any(r["hold"] for r in observed_pause)
        and max(grip) - min(grip) < 3,
        "milk_on_table": bool(m)
        and m[-1] >= cue[7]
        and m[-1] < cue[8]
        and 0 < milk[1] < 95
        and abs(milk[0] - 580) < 75
        and 60 < milk[2] < 77
        and tray not in _object(st[-1], MOVING)["touching"]
        and bool(_object(st[-1], MOVING)["touching"]),
        "resumed_grasp": bool(j)
        and j[0] > cue[7]
        and j[-1] - j[0] > 10
        and max(pos(i, FIRST)[2] for i in j) > 180,
        "released_into_basket": bool(set(geoms["props"][basket]).intersection(contact))
        and math.hypot(*delta[:2]) < 48
        and 76 < delta[2] < 114
        and not both(st[-1], FIRST),
        "stable": stable < 2 and st[-1]["state"]["opening_mm"] > 70,
    }
    return {k: bool(v) for k, v in checks.items()}, dict(
        milk_final_mm=milk.tolist(),
        juice_final_mm=pos(-1, FIRST).tolist(),
        juice_basket_xy_error_mm=math.hypot(*delta[:2]),
        milk_dx_last_half_second_mm=moving,
        juice_pre_pick_max_displacement_mm=approach,
        left_adjustment_mm=shift,
        pad_contact_samples=n,
        solver_samples_during_carry=h,
        hold_gap_range_mm=[min(grip), max(grip)],
        milk_grip_ticks=len(m),
        juice_grip_ticks=len(j),
        final_drift_mm=stable,
    )


def inspect_take(src: Path):
    files = verify_files(src)
    meta = load(src / "meta.json")
    ticket = load(src / "ticket.json")
    demand(
        meta["info"]["task_id"] == ticket["settings"]["task"] == TASK, "Different task"
    )
    events = rows(src / "events.jsonl")
    st = rows(src / "states.jsonl")
    demand(
        not _physics(st, motor=breakfast_force),
        "Bad physics clock, joint sample or force",
    )
    finals = verify_voice(src, TASK, events, count=COUNT, factory=DuplexASR)
    checks = checksources(src, events, st, _measurements(src), finals)
    success, details = physics(st, events, meta["info"]["contact_geoms"])
    time = tracks(src, events, st)
    start = time["origin_ns"]
    timing = time["metrics"]
    timing.update(length_s=time["length"], gaps_at_least_half_second=time["pauses_s"])
    timing["edit_to_first_drive_s"] = {}
    for v in (2, 4, 5, 7):
        sample = next((r for r in st if not r["hold"] and r["owner"] == v), None)
        if sample:
            timing["edit_to_first_drive_s"][str(v)] = (
                sample["state"]["substeps"][0]["host_ns"] - finals[v - 1]["final_ns"]
            ) / 1e9
    b = time["audio"][6]
    timing["motion_during_edits_s"] = duration(
        shared(time["motion"], [time["voice"][v - 1] for v in (2, 4, 5)])
    )
    timing["release_after_go_s"] = next(
        (
            (r["begin"] - start) / 1e9 - b["final"]
            for r in st
            if r["owner"] == 7 and not r["hold"] and r["state"]["opening_mm"] > 60
        ),
        None,
    )
    return dict(
        success=all(success.values()),
        task=TASK,
        scope="Custom interaction, one physical take",
        source=hashfile(src / "receipts.json"),
        attempt=ticket["attempt"],
        commit=ticket["commit"],
        receipts=files,
        ticks=len(st) - 1,
        speech=[e["text"] for e in finals],
        provenance=checks,
        checks=success,
        physical=details,
        timing=timing,
    )
