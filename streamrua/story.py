"""The last breakfast order. External stimuli and independent checks for one long take."""

from .physics import JUICE, MILK

# This is separate from the ten preregistered cases. Nothing here is sent to a
# worker before the corresponding physical event. No result delays are injected.
STORY = {
    "id": "story",
    "name": "早餐店的最后一单",
    "speed": "live",
    "events": [
        {"when": "ready", "text": "把橙汁放进篮子里。"},
        {"when": "approach", "version": 1, "xy_progress_m": 0.12, "text": "换成牛奶。"},
        {
            "when": "joining",
            "version": 2,
            "cycles": 2,
            "text": "先帮我确认一下，桌上有哪两种盒装饮料可选？",
        },
        {"when": "inference_started", "version": 3, "text": "我改主意了，还是要橙汁。"},
        {
            "when": "carry",
            "version": 4,
            "xy_progress_m": 0.08,
            "target": JUICE,
            "control": "pause",
        },
        {
            "when": "paused",
            "version": 5,
            "stable_steps": 20,
            "audio_fixture": "zh-correction-01",
        },
        {
            "when": "carry",
            "version": 6,
            "xy_progress_m": 0.16,
            "target": MILK,
            "text": "不要放篮子了，把手里这盒放回原位。",
        },
        {
            "when": "carry",
            "version": 7,
            "xy_progress_m": 0.07,
            "target": MILK,
            "text": "还是把手里的牛奶放进篮子。",
        },
    ],
    "expect": {
        "approach_order": [JUICE, MILK, JUICE, MILK],
        "turn_count": 2,
        "at_origin": [JUICE],
        "grasp_order": [JUICE, MILK],
        "never_in_basket": [JUICE],
        "basket": MILK,
        "active_order": [1, 2, 4, 5, 6, 7, 8],
        "last_version": 8,
    },
}


def checks(rows, events, changes, releases):
    from .audit import held, physical_outcome, xy
    from .physics import distance, BASKET

    result = {"story_complete": False}
    commands = [e for e in events if e["event"] == "command"]
    if len(commands) != 8 or len(releases) != 2:
        return result
    by_version = {e["version"]: e for e in events if e["event"] == "handover"}
    if sorted(by_version) != STORY["expect"]["active_order"]:
        return result
    if not all(changes[v - 1]["committed"] for v in by_version):
        return result
    result["story_complete"] = True
    result["join_request"] = bool(
        by_version[2]["join"]
        and commands[2]["step"] - by_version[2]["step"] == 2
        and by_version[2]["join"]["cycles"] > 2
    )
    third = next(
        (
            e
            for e in events
            if e["event"] == "worker_return"
            and e["version"] == 3
            and e["kind"] == "command"
        ),
        None,
    )
    result["interrupt_pending"] = bool(
        third
        and third["forward_start_ns"]
        <= commands[3]["received_ns"]
        < third["forward_end_ns"]
        and not changes[2]["committed"]
        and all(r["version"] != 3 for r in rows)
        and any(e["event"] == "discard" and e["seq"] == third["seq"] for e in events)
    )
    result["no_injected_delays"] = not any(
        e["event"].startswith("injection_") for e in events
    )
    waits = rows[changes[4]["commit_step"] : changes[5]["commit_step"]]
    result["pause_holding_juice"] = bool(
        len(waits) >= 20
        and all(
            r["phase"] == "paused" and held(r, JUICE) and r["grip"] == 1 for r in waits
        )
    )
    finals = [e for e in events if e["event"] == "voice_final"]
    result["one_voice_command"] = bool(
        len(finals) == 1
        and commands[5]["source"] == "asr"
        and finals[0]["text"] == commands[5]["text"]
        and commands[5]["received_ns"] >= finals[0]["at_ns"]
        and sum(e["source"] == "asr" for e in commands) == 1
        and any(e["event"] == "voice_partial" and e["text"] for e in events)
    )
    result["swap"] = by_version[6]["intent"]["tool"] == "return_then_pick"
    second = next(
        (
            r["step"]
            for r in rows
            if r["phase"] == "approach" and r["target"] == MILK and r["version"] == 6
        ),
        None,
    )
    result["return_before_reach"] = bool(
        second
        and releases[0] + 10 < second
        and physical_outcome(rows[:second], JUICE)["at_origin"]
    )
    for name, release in zip((JUICE, MILK), releases, strict=True):
        lift = next(
            (r["step"] for r in rows if r["target"] == name and r["phase"] == "lift"),
            None,
        )
        result["held_until_release_" + name] = bool(
            lift
            and release > lift
            and all(held(r, name) and r["grip"] == 1 for r in rows[lift:release])
        )
    # The second carton really changes direction twice without opening the gripper.
    origin = rows[12]["objects"][MILK]["pos"][:2]
    first = rows[changes[6]["commit_step"]]
    back = rows[commands[7]["step"]]
    latest = rows[changes[7]["commit_step"]]
    result["destination_twice"] = bool(
        by_version[7]["intent"]["tool"] == "return_held"
        and by_version[8]["intent"]["tool"] == "pick_place"
        and first["target"] == back["target"] == latest["target"] == MILK
        and first["destination"] == back["destination"] == "origin"
        and latest["destination"] == "basket"
        and distance(first["eef"][:2], origin) - distance(back["eef"][:2], origin)
        > 0.05
        and xy(latest, BASKET) - xy(rows[releases[1] - 1], BASKET) > 0.15
    )
    result["continued_reversible"] = all(
        changes[v - 1]["prior_steps"] >= 1
        and changes[v - 1]["prior_same_owner"]
        and all(
            r["phase"] in ("approach", "carry")
            for r in rows[commands[v - 1]["step"] + 1 : changes[v - 1]["commit_step"]]
        )
        for v in (2, 4, 7, 8)
    )
    return result
