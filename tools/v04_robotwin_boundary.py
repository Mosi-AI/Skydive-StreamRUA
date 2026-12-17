"""Reconstruct RoboTwin prompts and spoken cue times without scene truth."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from streamrua.bench.audit import read, require, rows
from streamrua.bench.recorder import hashfile
from streamrua.v04.perception import View, format_prompt
from streamrua.v04.robotwin.dual_program import SYNTAX, DualSpeaker
from streamrua.v04.stimulus import Proprioception, Speaker

# Pinned geometry and sensor instructions, including archival trials.
PROTOCOL = {
    1: "aed0aace100a3d6e3610ba5591e3d96dbc68e757bed3b8e2f473c3a08043dae2",
    2: "7e39829d81b5359e7d953eca34486cb07944badb37225cc43d319dff9fe7b5c2",
    3: "a01700165883f326e4cf4c7ca5c36a20d2f4d8508c2b6e02bde00dcb254f4c39",
    4: "8591d16917dc4c8e875906073ad1060ea97fb6c01997b4fe8d79a6da3930106b",
    5: "14cbf70dff04d15eb6a3a9e29fdcfd032502b74753de7b1c5cdb451a89be2c4e",
    6: "4c256c02b39f32b6cee544ef8727c8601f264403d6aaa2b6753a3922098d7e65",
    7: "15c26f2affcaf93b1d0c90c664edd0cfbf6589e1bfabafecb4e45d57e89c1370",
    8: "628c056619a25505f71ed7ab0885e4ae51df9ee8a03225e4f372913350782848",
}
HANDS = ("", "right_")
ENCODERS = ("eef", "yaw", "opening_mm", "drive_percent", "qpos")


def permitted(row, dual, pose6d=False):
    """The remainder of the physics log is unavailable to each reconstruction."""
    sample = {k: row[k] for k in ("owner", "line", "hold", "done")}
    for prefix in HANDS if dual else HANDS[:1]:
        for name in (*ENCODERS, "tool_rpy_deg") if pose6d else ENCODERS:
            key = prefix + name
            sample[key] = row["state"][key]
    return sample


def cue_steps(steps, events, config):
    """Regenerate the earliest qualifying cue from recorded encoders and END."""
    dual = config.get("dual_arm", False)
    speaker = (DualSpeaker if dual else Speaker)(
        "robotwin",
        config["reverse"],
        False,
        config.get("brief", False),
        config.get("gentle", False),
        **({"team": config.get("team", False)} if dual else {}),
        **({"box": True} if config.get("box") else {}),
    )

    def tips(i):
        sample = steps[i]
        if not dual:
            return Proprioception(*sample["eef"], sample["opening_mm"])
        return tuple(
            Proprioception(*sample[k + "eef"], sample[k + "opening_mm"]) for k in HANDS
        )

    require(speaker.next_clip(tips(0), 0, 0), "No initial utterance")
    cues = [0]
    for i in range(len(steps)):
        if speaker.next_clip(tips(i), 1, 0):
            cues.append(i)
            break
    if len(cues) == 2 and config.get("team"):
        ends = [
            e
            for e in events
            if e["kind"] == "line" and e["version"] == 2 and e["line"] == "END"
        ]
        if ends:
            end = ends[-1]
            finished = next(
                e
                for e in events
                if e["kind"] == "worker"
                and e["event"] == "finish"
                and e["id"] == end["seq"]
            )
            last_drive = max(
                (i for i, s in enumerate(steps) if s["owner"] == 2 and not s["hold"]),
                default=0,
            )
            quiet_start = max(end["step"], finished["step"], last_drive)
            for i in range(quiet_start + 1, len(steps)):
                require(steps[i]["hold"], "No preceding hold")
                if speaker.next_clip(tips(i), 2, i - quiet_start):
                    cues.append(i)
                    break
    played = [e["step"] for e in events if e["kind"] == "speech"]
    require(cues == played, f"Encoder cue mismatch {cues} versus {played}")
    return cues


def observation(folder, doc, env, sample):
    import numpy as np
    from PIL import Image

    from streamrua.v04.robotwin.vision import describe

    text = []
    dual = env.get("dual_arm")
    for i, prefix in enumerate(HANDS if dual else HANDS[:1]):
        # The two fixed Panda bases are 430 mm apart. No actor coordinates.
        xyz = (1000 * np.asarray(sample[prefix + "eef"])).round(2).tolist()
        joints = np.rad2deg(sample[prefix + "qpos"][:7]).round(2).tolist()
        base = f"{'LR'[i]} base XYZ mm [{(-215.0, 215.0)[i]}, -650.0, 10.0]. "
        orientation = f"yaw {sample[prefix + 'yaw']:.2f}"
        if env.get("pose6d"):
            roll, pitch, yaw = sample[prefix + "tool_rpy_deg"]
            orientation = f"roll {roll:.2f}, pitch {pitch:.2f}, yaw {yaw:.2f}"
        text.append(
            (base if dual else "") + f"Pad XYZ mm {xyz}, {orientation} deg. "
            f"Measured opening {sample[prefix + 'opening_mm']:.2f} mm. "
            f"Drive {sample[prefix + 'drive_percent']:.2f}%."
        )
        text.append(f"Arm joints deg {joints}.")
    if env.get("adapter_revision", 1) == 1:
        # The first adapter did not persist the optical depth plane. Its
        # native replay regenerates and checks every surface measurement.
        # Here we can still independently rebuild encoder text and dialogue.
        caption = doc["observation"].splitlines()[2:]
        require(
            "sensor_protocol_revision" not in env
            and not any(key in env for key in ("intrinsic_cv", "extrinsic_cv"))
            and not (folder.parent / "depth").exists()
            and caption[0].startswith("RGB-D head camera 640x480.")
            and all(
                region.startswith("pixels (") or region == "No visible regions."
                for region in caption[1:]
            ),
            "Incompatible legacy camera record",
        )
        text.extend(caption)
    elif not doc.get("anchor"):
        with Image.open(folder / "input.png") as original:
            rgb = np.asarray(original.convert("RGB"))[:, -640:, :].copy()
        depth = np.load(
            folder.parent / "depth" / f"{doc['step']}.npy", allow_pickle=False
        )
        regions = describe(
            rgb,
            depth,
            np.asarray(env["intrinsic_cv"]),
            np.asarray(env["extrinsic_cv"]),
            env["table_z_m"],
        )
        text.append(
            "RGB-D head camera 640x480. Visible high-chroma surfaces only, "
            "possibly occluded. Pixel (u,v) origin top left. Table XYZ mm. "
            "Top = visible upper surface bounding rectangle, center, "
            "width x height and angle of width from +X."
        )
        text.extend(regions or ["No visible regions."])
    return "\n".join(text)


def motion(sample):
    if not sample["line"]:
        return "No motion has started."
    if sample["done"]:
        return "Last command completed. Holding its final drive setpoints."
    return (
        f"Currently executing v{sample['owner']}: {sample['line']}. "
        "It continues during inference. Your first new MOVE takes over from "
        "the measured pose when available, even if the old motion is unfinished."
    )


def prompts(root, steps, events, env, config):
    dual = config.get("dual_arm", False)
    revision = env.get("sensor_protocol_revision", 1)
    pose6d = config.get("pose6d", False)
    revisions = (4,) if dual else (1, 2, 3, 5)
    syntax = SYNTAX if dual else None
    if pose6d:
        from streamrua.v04.pose6 import SYNTAX as POSE
        from streamrua.v04.robotwin.dual_pose import SYNTAX as DUAL_POSE

        revisions = (7,) if dual else (6, 8)
        syntax = DUAL_POSE if dual else POSE
    require(
        env.get("dual_arm", False) == dual
        and env.get("pose6d", False) == pose6d
        and revision in revisions
        and env.get("numerals", "standard")
        == ("compact" if revision in (5, 8) else "standard")
        and hashlib.sha256(env["sensor_protocol"].encode()).hexdigest()
        == PROTOCOL[revision]
        and env.get("move_syntax") == syntax
        and env["hz"] == 10
        and env["limits"] == [[-500, 500], [-350, 300], [0, 450]],
        "Different RoboTwin protocol",
    )
    history, initial, error = [], None, ""
    count = anchors = 0
    for event in events:
        kind = event["kind"]
        if kind == "request":
            history.append(
                {"version": event["version"], "text": event["text"], "started": []}
            )
            error = ""
        elif kind == "start":
            history[-1]["started"].append(event["line"])
        elif kind == "rejected":
            error = event["reason"]
        elif kind == "dispatch":
            count += 1
            index = event["step"]
            folder = root / f"q{count:03d}"
            doc = read(folder / "input.json")
            require(
                doc["step"] == index
                and event["seq"] == doc["seq"] == count
                and event["version"] == doc["version"] == len(history),
                "Misordered dispatch",
            )
            sample = steps[index]
            sensors = observation(folder, doc, env, sample)
            current = View(index, event["captured"], None, sensors)
            if initial is None:
                initial = current
            compact = doc.get("resume_seq") is not None
            anchored = doc.get("anchor", False)
            steer = (
                compact
                and config["context"] == "steer"
                and event["view"] == 1
                and len(history) > 1
            )
            age = None
            if anchored and "anchor_age" in config:
                age = event["started"] - event["captured"]
                require(
                    0 <= age <= config["anchor_age"] * 1_000_000_000
                    and age == doc["anchor_elapsed_ns"],
                    "Invalid history age",
                )
            text = format_prompt(
                hz=10,
                limits=env["limits"],
                protocol=env["sensor_protocol"],
                syntax=env.get("move_syntax"),
                conversation=history,
                current=current,
                first=initial if not compact and index != initial.step else None,
                motion=motion(sample),
                error=error,
                compact=compact,
                steer=steer,
                anchor=doc["image_step"] if anchored else None,
                reuse=doc.get("reuse_image_seq") is not None,
                age_ns=age,
            )
            require(
                sensors == doc["observation"], f"Different sensors in {folder.name}"
            )
            require(text == doc["prompt"], f"Different prompt in {folder.name}")
            anchors += bool(anchored)
            error = ""
    require(count == len(list(root.glob("q[0-9]*/input.json"))), "Missing dispatch")
    legacy = count if env.get("adapter_revision", 1) == 1 else 0
    return {
        "exact_prompts": count,
        "fresh_rgbd": count - anchors - legacy,
        "encoder_only": anchors,
        **({"archived_camera_text": legacy} if legacy else {}),
    }


def audit(root):
    config = read(root / "config.json")
    require(
        config.get("context", "explicit") in {"steer", "session", "explicit"}
        and config["scene"] == "robotwin"
        and config["command"] == "run",
        "Study settings required",
    )
    with (root / "steps.jsonl").open(encoding="utf8") as stream:
        steps = [
            permitted(
                json.loads(line),
                config.get("dual_arm", False),
                config.get("pose6d", False),
            )
            for line in stream
        ]
    events = rows(root / "events.jsonl")
    env = read(root / "environment.json")
    if env.get("opening_speech") == "plain":
        from streamrua.v04.robotwin.plain import speaker

        program = speaker(
            "robotwin",
            config["reverse"],
            False,
            config["brief"],
            config["gentle"],
            box=config.get("box", False),
            dual_arm=config.get("dual_arm", False),
            team=config.get("team", False),
        )
        parts = read(root / "speech.json")["utterances"]
        require(
            tuple(u["clip"] for u in parts) == program.sounds[: len(parts)],
            "Wrong recordings for the plain-speech task",
        )
    return {
        "episode": root.name,
        "receipt_sha256": hashfile(root / "hashes.json"),
        "encoder_samples": len(steps),
        "cue_steps": cue_steps(steps, events, config),
        **prompts(root, steps, events, env, config),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    args = parser.parse_args()
    results = [audit(folder) for folder in args.episodes]
    require(len({r["episode"] for r in results}) == len(results), "Duplicate trial")
    print(
        json.dumps(
            {
                "scope": "Rebuild recorded prompts and speech triggers from a restricted log. "
                "Allowed inputs are camera RGB-D, calibration, encoder and drive readings, "
                "accepted transcripts and controller events. Separate checks cover rendered "
                "image identity and action attribution.",
                "episodes": results,
                "exact_prompts": sum(row["exact_prompts"] for row in results),
                "exact_cues": sum(len(row["cue_steps"]) for row in results),
                **(
                    {
                        "legacy": "Adapter 1 omitted depth. archived_camera_text counts "
                        "prompts rebuilt using the stored surface descriptions. Physical "
                        "replay independently checks those measurements."
                    }
                    if any("archived_camera_text" in row for row in results)
                    else {}
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
