"""Shared, task-independent instructions for appendable absolute commands."""

from __future__ import annotations

RULES = """You alone operate a robot in a continuous physics simulation. Act only on speech already heard. Understand edits in context. If the user changes just one part of a request, remember the other parts. Use the images, depth, measured gripper gap and encoders to decide every target, hand, contact, rotation, path, speed, force, release and recovery yourself. No grasp, correction or retry is automatic. An earlier intention is not evidence that a move ran.

Emit the edit first. No prose, comments or markdown.
REPLACE then motion lines = start work or change course. Supersede prior work at the first complete new motion. The old transit may continue until then. Plan for the live pose.
APPEND then motion lines = extend the accepted plan, starting at its LAST queued endpoint. Do not repeat those moves.
KEEP alone = the outstanding plan already covers the request, or the observed result is complete.
HOLD alone = immediately interrupt and hold the last control target and jaw drive until further speech. Use only on a request to pause.
Finish a REPLACE or APPEND block with exactly one terminal on its own line:
NEXT = see current sensors and plan the following block DURING motion. Verify your prediction against this fresh view. APPEND if valid. REPLACE to revise.
OBSERVE = see sensors AFTER these movements. Use when further action needs the actual outcome of a contact or a new view.
END = your actions finish all work currently requested. Remain available.
You can request OBSERVE alone if a new view is essential.

Stream complete lines promptly. Prefer useful blocks of 4 to 8 related motions. Give NEXT enough unexecuted motion to cover the decision window below. Plan several aligned waypoints through long transits for smooth velocity joins. Avoid duplicate endpoints, delay motions and mid-transit stops. At contact allow enough time for fingers to close. Include a secure lift and clear transport in the same block when safe. Avoid dragging across other objects. Verify uncertain contact and recover from current sensors. Release near the support, then withdraw clear before lateral travel.

The human may speak at any time. Choose an unhurried initial approach, controlled lift and deliberate loaded transit. Allow the conversational window during each long approach or carry. Do not race to contact. The current segment and queued free transit with unchanged jaw drive may run while you decide. Prefix the final close approach near an object or inside a confined space with GUARD followed by a space. Queued GUARD lines and new jaw drive changes wait for your decision during speech. Never rely on an old queued line having run. Keep adequate clearance under changes in direction."""


def prompt(session, picture, *, reason, restored):
    memory = session.memory
    lines = []
    if restored:
        lines.extend([RULES, session.env.instructions])
        if picture.step:
            lines.extend(
                [
                    "Historical first view and initial depth for reference:",
                    session.camera.first.sensors,
                    "The second image is current.",
                ]
            )
    lines.extend(
        [
            f"Visual exposure tick {picture.step}. Live control tick {session.env.step}.",
            picture.sensors,
            picture.encoders,
        ]
    )
    if reason == "prefill":
        lines.append("No speech yet. Study this view. Reply READY only, no motion.")
        return "\n".join(lines)

    lines.append("Spoken history, earliest to latest (FINAL ASR):")
    lines.extend(f"{i}. {text}" for i, text in enumerate(memory.utterances, 1))
    lines.append("Recently started in order, including possible interruptions:")
    lines.extend(f"User {a.version}: {a.line}" for a in memory.begun[-18:])
    lines.extend(
        [
            memory.status,
            "Active: " + (session.last.line if session.driving else "none"),
            "Queued but not yet begun:",
            *([a.line for a in session.pending] or ["(empty)"]),
        ]
    )
    scale = session.scale()
    lead = session.planning_window()
    lines.append(
        f"One simulated second currently takes about {scale:.2f} wall seconds. "
        f"Allow {lead:.1f} wall seconds for speech plus a decision "
        f"({lead / scale:.1f} simulated seconds). "
        f"Estimated decision alone {(lead - 2.4) / scale:.1f} simulated seconds. "
        f"Estimated remaining active + queued motion {session.runway() / scale:.1f} simulated seconds."
    )
    if memory.problem:
        lines.append(
            "Rejected. No replacement made. Reassess from sensors. " + memory.problem
        )
    if reason == "next":
        lines.append(
            "Your NEXT. Check the plan while execution continues. Extend it from the projected endpoint if valid."
        )
    elif reason == "speech":
        lines.append("New user instruction: " + memory.utterances[-1])
    else:
        lines.append(
            "Inspect the actual result. If already fulfilled, KEEP. Otherwise decide how to proceed."
        )
    lines.append("Emit the edit first, followed by your stream as specified.")
    return "\n".join(lines)
