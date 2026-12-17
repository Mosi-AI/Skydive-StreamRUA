"""Build the model's view exclusively from speech, previous turns and sensors."""

from __future__ import annotations

from copy import deepcopy

from rua_harness.runtime.card import system_prompt
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import TOOLS

from . import gripper_view as temporal
from . import pose
from .validation import (
    MOTION_GUIDANCE,
    SEPARATION_GUIDANCE,
    SPEED_GUIDANCE,
    SPEED_REMINDER,
)


def explicit_api(text):
    """Keep the pinned native geometry. Remove advice about unavailable defaults."""
    text = text.replace(" (after `home()`, the start pose's pitch and yaw)", "")
    text = text.replace(" (or `robot.home()`)", "")
    text = text.replace(", `home` about 70", "")
    text = text.replace("Move, Grip and Homing", "Move and Grip")
    text = text.replace("A Move or Homing", "A Move")
    text = text.replace("the most and the default", "required on every call")
    text = text.replace(
        "up to 25 cm/s (or the `speed` asked for)", "the requested `speed` or slower"
    )
    # The pinned card dedicates one table row and part of a paragraph to
    # automatic joint homing. It cannot be issued with a model-chosen speed.
    text = "\n".join(
        line for line in text.split("\n") if not line.startswith("| `robot.home()`")
    )
    before, tail = text.split(". `home()`\n  lifts first", 1)
    text = (
        before + ".\n- The arm cannot work" + tail.split("- The arm cannot work", 1)[1]
    )
    text = text.replace("only `home()` moves it", "further arm moves may be refused")
    # The original API examples omit the optional speed. In this session
    # every signature must agree with the stricter native proxy.
    for original, strict in (
        (
            "goto(xyz, pitch=, yaw=, roll=, grip=)",
            "goto(xyz, speed=, pitch=, yaw=, roll=, grip=)",
        ),
        ("goto(by=(dx, dy, dz))", "goto(by=(dx, dy, dz), speed=)"),
        ("goto(..., dry_run=True)", "goto(..., speed=, dry_run=True)"),
        ("goto(..., speed=0.05)", "goto(..., speed=)"),
        ("arc(center, angle, axis='z')", "arc(center, angle, speed=, axis='z')"),
        ("arc(hinge, angle, axis='z')", "arc(hinge, angle, speed=, axis='z')"),
        ("goto(by=...)", "goto(by=..., speed=)"),
        ("goto(yaw=...)", "goto(yaw=..., speed=)"),
    ):
        text = text.replace("robot." + original, "robot." + strict)
    return text


def pose_api(text):
    """Keep the native geometry and tools, without omitted-angle examples."""
    before, after = text.split(" Angles you leave out of a motion", 1)
    text = before + after.split("until you ask for another.", 1)[1]
    # The native examples include picked coordinates, object names and
    # suggested moves. Keep field names, calibration and the actual limits.
    before, after = text.split("Results print as one line", 1)
    text = before + "Move has fields `.ok` " + after.split("`.ok` ", 1)[1]
    for title in ("Grip", "Thing"):
        before, after = text.split("```\n" + title, 1)
        text = before + title + " has fields " + after.split("```\n", 1)[1]
    before, after = text.split("```\nMask#", 1)
    text = before + after.split("```\n", 1)[1]
    before, after = text.split("A good order of work:", 1)
    text = (
        before
        + "SAM masks are appearance matches. Decide which instance you mean from "
        "the current images and visible labels. A measurement by words returns "
        "the best match. A mask or camera pixel can select a different instance. "
        "Occlusion biases the estimated centre toward the camera. A new wrist "
        "view can help. The to_world tool uses a known plane for z= or "
        "triangulates corresponding pixels for pair=.\n\nGood to know:"
        + after.split("Good to know:", 1)[1]
    )
    text = text.replace("robot.find(cam, 'black bowl')", "robot.find(cam, description)")
    before, after = text.split("Scenes often hold look-alike", 1)
    text = (
        before.rstrip()
        + "\n- `robot.image(cam)`"
        + after.split("- `robot.image(cam)`", 1)[1]
    )
    before, after = text.split("- Low and far with a level hand", 1)
    text = before + "- The two fingers" + after.split("- The two fingers", 1)[1]
    # This mode leaves the manipulation sequence entirely to the policy.
    before, after = text.split("- Steps are scarce,", 1)
    text = before + "\nThe gripper:\n" + after.split("The gripper:\n", 1)[1]
    before, after = text.split("Picking something up from above:", 1)
    text = (
        before
        + "# 6. Checking and recovering"
        + after.split("# 6. Checking and recovering", 1)[1]
    )
    text = text.replace(
        ": open on the approach with it, but let go of a held object with `gripper` once there",
        "",
    )
    text = text.replace(" (with `xyz` too: relative to `xyz`)", "")
    for original, full in (
        (
            "goto(xyz, speed=, pitch=, yaw=, roll=, grip=)",
            f"goto((x, y, z), {pose.FIELDS})",
        ),
        (
            "goto(by=(dx, dy, dz), speed=)",
            f"goto(by=(dx, dy, dz), {pose.FIELDS})",
        ),
        (
            "goto(..., speed=, dry_run=True)",
            f"goto(xyz, {pose.FIELDS}, dry_run=True)",
        ),
        ("goto(..., speed=)", f"goto(xyz, {pose.FIELDS})"),
        (
            "arc(center, angle, speed=, axis='z')",
            "arc(center, angle, axis=axis, grip=opening, speed=max_mps)",
        ),
    ):
        text = text.replace("robot." + original, "robot." + full)
    return text


def reminder(require_pose):
    return SPEED_REMINDER + (" " + pose.FIELD_GUIDE if require_pose else "")


def remind_pose(conv):
    """Put the same symbolic contract on each actor turn, including errors."""
    last = conv.messages[-1]
    if last["role"] != "user":
        raise ValueError("Expected an observation or request before the actor")
    content = last["content"]
    if isinstance(content, str):
        if not content.endswith(pose.FIELD_GUIDE):
            last["content"] += "\n" + pose.FIELD_GUIDE
    elif not content[0]["text"].endswith(pose.FIELD_GUIDE):
        content[0]["text"] += "\n" + pose.FIELD_GUIDE


def tools():
    result = deepcopy(TOOLS)
    result[1]["function"]["description"] = (
        "End this interactive session. Use keep_partial when satisfied after checking the final state."
    )
    result[1]["function"]["parameters"]["properties"]["status"]["description"] = (
        "keep_partial: final state achieved, leave it as it is. "
        "no_budget: out of time. stuck: no feasible way forward."
    )
    return result


def instructions(
    historical_speed_hint=False,
    *,
    require_speed=False,
    require_pose=False,
    verify_separation=False,
):
    # Keep the pinned upstream tool descriptions and geometry. This is an
    # interactive episode: the benchmark's auto-stop, scoring and task hints
    # would be wrong, especially while the fingers are still holding an item.
    original = system_prompt("libero")
    intro, rest = original.split("How the episode ends and is judged:", 1)
    api = "The session is sandboxed:" + rest.split("The session is sandboxed:", 1)[1]
    api = api.split("How strict the benchmark is", 1)[0]
    api = api.replace(
        "The robot's own pixels are left out of measurements.",
        "The robot's own pixels may appear in measurements.",
    )
    if require_speed and historical_speed_hint:
        raise ValueError("Explicit speeds and the historical approach hint conflict")
    if historical_speed_hint:
        approach = (
            "For a smooth approach to a new target, set the speed argument yourself. Prefer\n"
            "0.03 to 0.06 m/s on your first approach. Choose your own speed after that.\n"
        )
    else:
        approach = "Approach smoothly. Choose the speed for each movement yourself.\n"
    if require_speed:
        approach += SPEED_GUIDANCE + "\n" + MOTION_GUIDANCE + "\n"
        api = explicit_api(api)
    if require_pose:
        if not require_speed:
            raise ValueError("Explicit pose requires explicit speed")
        approach += pose.GUIDANCE + "\n"
        api = pose_api(api)
    if verify_separation:
        approach += SEPARATION_GUIDANCE + "\n"
    return (
        intro
        + """
This is a spoken interactive session. The latest user request controls your task.
The original utterances stay in order for reference. Interpret pronouns yourself.
Your Python variables persist. The user can interrupt a movement and cancel the
rest of a cell. Only issued actions move the robot. Each step takes 0.05 s.
No automatic success signal. Verify with your cameras. Finish with keep_partial
when you have completed the request and checked that objects are stable.
A completed placement means released, with both fingers clear and withdrawn,
and stable for at least half a second. Leave unrelated objects alone.
Use one python or finish tool call per reply. No preamble. Keep your cells concise.
Speak through code. Start your response to each new utterance with a short
Python comment stating the full current task in English, resolving references.
Inspect the image and read visible labels. A weak secondary match in a measurement
may be a distractor. Use your best visual judgement.
"""
        + approach
        + api
    )


def conversation(
    historical_speed_hint=False,
    *,
    require_speed=False,
    require_pose=False,
    verify_separation=False,
):
    return Conversation(
        instructions(
            historical_speed_hint,
            require_speed=require_speed,
            require_pose=require_pose,
            verify_separation=verify_separation,
        ),
        images_max=10,
        images_low=7,
        quality=90,
    )


def first(world, conv, *, require_pose=False):
    text, _ = world.card(world.settings)
    text = "\n".join(s for s in text.splitlines() if not s.startswith("Task: "))
    text = text.replace(
        "\nStart pose of the hand (robot.home() returns to it):",
        "\nStart pose of the hand:",
    )
    text = text.replace("from the benchmark; it is authoritative", "spoken by the user")
    text = text.replace(
        "The episode ends by itself the moment the task is done.",
        "Call finish after confirming the result.",
    )
    pictures = [
        conv.picture(image, f"{name} at the start", pinned=True, kind=name)
        for name, image in world.start_pictures()
    ]
    conv.user(
        text + "\nState the task in a Python comment. " + reminder(require_pose),
        pictures,
    )


def update(world, conv, transcript, at, *, require_pose=False):
    # All requests are rendered identically regardless of their contents.
    heard = "\n".join(f"{i}. {text}" for i, text in enumerate(transcript, 1))
    state = world.sim.proprio()
    views = world.host.pictures()
    pics = [
        conv.picture(rgb, f"{cam} at control step {at}", kind=cam)
        for cam, rgb in views.items()
    ]
    conv.user(
        "The user has spoken. An earlier command may still be in progress. Its subsequent "
        "commands are cancelled. Decide what the newest request refers to from this conversation.\n"
        f"Spoken requests in chronological order:\n{heard}\n"
        f"Latest user instruction: {transcript[-1]!r}\n"
        f"At step {at}, hand XYZ {state['tcp'][:3, 3].round(4).tolist()} m, "
        f"opening {state['width']:.4f} m. Same Python session. "
        "Start your Python cell with a comment stating the current task in English, resolving all "
        "references. " + reminder(require_pose),
        pics,
    )


def interpret(transcript, focus=False):
    """A text-only turn with the same weights, no task-specific vocabulary."""
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a robot. What is the one item to pick up now? These are changes of mind, "
                    "not a series of actions. The most recent correction overrides any previous request. "
                    "Reply with the item's English name only."
                )
                if focus
                else (
                    "A robot was interrupted while following a user instruction. The user makes corrections. "
                    "A correction replaces the old request immediately, it does not append another task. "
                    "Output a single instruction in English for just the current task. Resolve any references "
                    "and preserve unchanged details. Output only the instruction."
                ),
            },
            {
                "role": "user",
                "content": "\n".join(
                    f"{i}. {text}" for i, text in enumerate(transcript, 1)
                ),
            },
        ],
        "tools": [],
        "limit": 96,
        "stream": False,
    }


def resume(
    world,
    transcript,
    resolution,
    history,
    focus=False,
    historical_speed_hint=False,
    *,
    readings="",
    require_speed=False,
    require_pose=False,
    verify_separation=False,
):
    """Discard superseded Python plans while preserving speech and current observations."""
    conv = conversation(
        historical_speed_hint,
        require_speed=require_speed,
        require_pose=require_pose,
        verify_separation=verify_separation,
    )
    heard = "\n".join(f"{i}. {text}" for i, text in enumerate(transcript, 1))
    state = world.sim.proprio()
    memory = readings
    if history:
        memory = "Earlier observations from your Python session (sizes and poses may be stale):\n"
        for seq, step, code, output in history[-3:]:
            memory += f"Step {step}, query {seq}:\n{code}\n{output[:1800]}\n"
    remaining = world.budget - world.step
    views = world.host.pictures()
    pics = [
        conv.picture(rgb, f"{cam} at step {world.step}", pinned=True, kind=cam)
        for cam, rgb in views.items()
    ]
    interpretation = (
        f"Your current choice of item is {resolution!r}. Use the dialogue for the complete instruction."
        if focus
        else f"Instruction (your resolution of the current user request): {resolution!r}"
    )
    conv.user(
        "# Task card\n\n"
        f"{memory}Spoken history (oldest to newest):\n{heard}\n"
        "A previous movement was interrupted. Your Python variables persist. "
        "Only the latest task is active.\n"
        f"Step budget: {remaining} steps left. "
        f"Current grasp point {state['tcp'][:3, 3].round(4).tolist()} m, opening {state['width']:.4f} m. "
        "The arm frame has its origin at the arm base plate, x forward, y left, z up.\n"
        f"{interpretation}\n"
        "If you have enough information, act immediately. " + reminder(require_pose),
        pics,
    )
    return conv


def inspect_result(world, conv, photos):
    """Retain the original Python session and let the policy judge the physical outcome."""
    cameras = [
        conv.picture(rgb, f"{cam} at step {world.step}", kind=cam)
        for cam, rgb in world.host.pictures().items()
    ]
    conv.user(
        "Check the outcome yourself. The last two images are current camera views. "
        "A successful move or a wide opening alone cannot prove placement. An item "
        "can follow an open finger. To verify a placement, use fresh depth measurements "
        "after the hand is clear. Compare the measured item location with the hand and "
        "the intended support. Old measurements may be stale. Time passes only during "
        "actions. Choose your own next python call or use the separate finish tool "
        "when satisfied.",
        [*photos, *cameras],
    )


def review(
    world,
    transcript,
    outputs,
    *,
    check_release=False,
    review_tokens=None,
    review_camera_only=False,
    verify_separation=False,
    gripper_view=None,
):
    """An independent stop/continue decision by the same model on current camera data."""
    system = (
        "You are operating a robot. After a gripper command, decide whether to end your task. "
        "Review the original and current images and the actual tool output. "
        "Answer exactly FINISH if the task has been achieved and the hand is safely clear, "
        "or CONTINUE if work remains. A placement is only complete after release, "
        "with open fingers withdrawn and the object stable. Even open fingers can still be "
        "touching the object. Inspect the image carefully. No code."
    )
    if check_release:
        system = (
            "Review the latest user request against the camera evidence. Compare the original "
            "scene, current external view and current wrist view. If the goal involves placement, "
            "look for a visible gap between the item and BOTH fingertips, independent support "
            "at its destination and evidence that the item has settled. A wide hand opening alone "
            "does not prove this. An object can still cling to one finger. Pay attention to "
            "anything filling the foreground of the wrist view. If evidence is missing, ambiguous "
            "or the task is unfinished, say CONTINUE followed by one short visual observation. "
            "Only if fully confident it is complete, answer exactly FINISH. No code or plan."
        )
    if verify_separation:
        system += "\n" + SEPARATION_GUIDANCE
    if gripper_view is not None:
        system += "\n" + temporal.GUIDANCE
    conv = Conversation(system, images_max=4, quality=90)
    current = world.host.pictures()
    images = [
        conv.picture(rgb, f"{cam} at the beginning", kind=cam)
        for cam, rgb in world.start_pictures()
        if cam == "agentview"
    ]
    before = ""
    if gripper_view is not None:
        before = gripper_view.description(world.step)
        images.append(
            conv.picture(
                gripper_view.image,
                f"agentview at step {gripper_view.step}",
                kind="agentview",
            )
        )
    images.extend(
        conv.picture(rgb, f"{cam} now", kind=cam) for cam, rgb in current.items()
    )
    state = world.sim.proprio()
    report = "" if review_camera_only else f"Last tool result:\n{outputs[-1800:]}\n"
    conv.user(
        f"User history: {transcript!r}\n"
        f"Current instruction: {world.facts['instruction']!r}\n"
        f"{report}"
        f"Hand XYZ {state['tcp'][:3, 3].round(4).tolist()} m, opening {state['width']:.4f} m. "
        f"{before}"
        + (
            "Answer FINISH or provide a brief observation starting with CONTINUE."
            if check_release
            else "FINISH or CONTINUE?"
        ),
        images,
    )
    return {
        "messages": conv.wire(),
        "tools": [],
        "limit": review_tokens
        if review_tokens is not None
        else (56 if check_release else 32),
        "stream": False,
    }


def feedback(world, conv, observation):
    """Return the model's own assessment and fresh camera views, never a corrective action."""
    views = world.host.pictures()
    current = [
        conv.picture(rgb, f"{cam} at step {world.step}", kind=cam)
        for cam, rgb in views.items()
    ]
    conv.user(
        f"Your own camera review at step {world.step}: {observation}\n"
        "Use the latest images to decide how to complete or verify the request. "
        "For a placement, check whether the item stays on its support after the fingers "
        "have moved clear. Allow at least half a second of stability. Each step is 0.05 s. "
        "Time is frozen between actions, so repeated observations at one step show the same instant. "
        "Decide your next tool call yourself.",
        current,
    )
