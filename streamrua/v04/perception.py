"""Only unmarked images and observation text cross the model boundary."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import time
import zlib
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

from ..bench.recorder import hashfile, save


def _stored_png(image, stream):
    """Write native RGB8 scanlines in a PNG with uncompressed DEFLATE blocks.

    This trades bandwidth for local CPU time. RGB coordinates, dimensions and
    channel values stay intact. Return the bytes for the existing RGB receipt.
    """
    if image.mode != "RGB" or min(image.size) < 1:
        raise ValueError("Stored PNG requires a nonempty RGB image")

    def chunk(kind, data):
        stream.write(struct.pack(">I", len(data)))
        stream.write(kind)
        stream.write(data)
        stream.write(struct.pack(">I", zlib.crc32(data, zlib.crc32(kind))))

    pixels = image.tobytes()
    stride = image.width * 3
    # PNG filter 0 copies each complete row without prediction or quantization.
    rows = b"".join(
        b"\0" + pixels[i : i + stride] for i in range(0, len(pixels), stride)
    )
    stream.write(b"\x89PNG\r\n\x1a\n")
    chunk(b"IHDR", struct.pack(">IIBBBBB", image.width, image.height, 8, 2, 0, 0, 0))
    chunk(b"IDAT", zlib.compress(rows, level=0))
    chunk(b"IEND", b"")
    return pixels


@dataclass(frozen=True)
class View:
    step: int
    captured: int
    image: object
    sensors: str


class Views:
    """Pin the first observation and bound the live image window.

    Rendering stays on the simulator's thread. Only copies are sent to the PNG
    encoder. No simulator handle, named body, reward or scoring key escapes.
    """

    def __init__(self, root):
        mode = os.environ.get("STREAMRUA_V04_PNG_MODE", "default")
        if mode not in ("default", "stored"):
            raise ValueError("STREAMRUA_V04_PNG_MODE must be default or stored")
        self.stored_png = mode == "stored"
        self.root = root
        self.first = None
        self.window = deque(maxlen=2)
        self.encoder = ThreadPoolExecutor(1, thread_name_prefix="input")
        self.jobs = []

    def sense(self, env):
        if not self.window or env.step != self.window[-1].step:
            frame = env.image().convert("RGB").copy()
            captured = time.monotonic_ns()
            view = View(env.step, captured, frame, env.observe())
            if not self.first:
                self.first = view
            self.window.append(view)
        return self.window[-1]

    def edit(self, env, when, *, max_age=6):
        """An older frame is explicitly historical, never a fresh camera sample."""
        if type(max_age) is not int or max_age not in (6, 12):
            raise ValueError("Unknown observation expiry condition")
        if self.window:
            old = self.window[-1]
            if (
                0 <= when - old.captured <= max_age * 1_000_000_000
                and old.step < env.step
            ):
                return View(
                    env.step, old.captured, old.image, env.proprioception()
                ), old.step
        return self.sense(env), env.step

    def write(self, doc, *, history, reduce=False):
        current = self.window[-1]
        initial = self.first if history else None
        ready = Future()
        # A resumed thread already owns the frame. The offline duplicate and
        # receipt still have to finish before the episode can be sealed.
        if "reuse_image_seq" in doc:
            ready.set_result(None)

        def encode():
            from PIL import Image

            begin = time.monotonic_ns()
            folder = self.root / f"q{doc['seq']:03d}"
            folder.mkdir()
            image = current.image
            if initial:
                if initial.image.size != image.size:
                    raise ValueError("The sensor geometry changed mid-episode")
                image = Image.new("RGB", (2 * image.width, image.height))
                image.paste(initial.image)
                image.paste(current.image, (current.image.width, 0))
            path = folder / "input.png"
            delivery = path
            wire = {}
            if reduce:
                if initial:
                    raise ValueError("Never shrink a restoration pair")
                delivery = folder / "steer.png"
                preview = image.copy()
                preview.thumbnail((320, 320), Image.Resampling.LANCZOS)
                preview.save(delivery, compress_level=1)
                ready.set_result(str(delivery))
                wire = {
                    "wire_image": delivery.name,
                    "wire_sha256": hashfile(delivery),
                    "wire_size": list(preview.size),
                }
            pixels = None
            if self.stored_png and not reduce and "reuse_image_seq" not in doc:
                # The provider and the archive use precisely the same file.
                with path.open("xb") as output:
                    pixels = _stored_png(image, output)
            else:
                image.save(path, compress_level=1)
            if not ready.done():
                ready.set_result(str(delivery))
            save(
                folder / "input.json",
                {
                    **doc,
                    **wire,
                    "image_sha256": hashfile(path),
                    "rgb": hashlib.sha256(
                        pixels if pixels is not None else image.tobytes()
                    ).hexdigest(),
                    "captured": current.captured,
                    "size": list(image.size),
                    "initial_step": initial.step if initial else None,
                    "encoding_begin": begin,
                    "encoding_end": time.monotonic_ns(),
                },
            )

        def finish(future):
            if not ready.done():
                ready.set_exception(
                    future.exception() or RuntimeError("No image encoded")
                )

        future = self.encoder.submit(encode)
        self.jobs.append(future)
        future.add_done_callback(finish)
        return ready

    def close(self):
        self.encoder.shutdown(wait=True)
        for job in self.jobs:
            job.result()


def format_prompt(
    *,
    hz,
    limits,
    protocol,
    conversation,
    current,
    first,
    motion,
    error,
    compact=False,
    steer=False,
    anchor=None,
    reuse=False,
    age_ns=None,
    syntax=None,
):
    """No fixture, oracle, arm program, name-to-pose lookup or future instructions."""
    # The initial turn stays pinned for anaphora. Older images do not accumulate.
    memory = (
        conversation
        if len(conversation) <= 6
        else [conversation[0], *conversation[-5:]]
    )
    full_pose = bool(syntax and syntax.startswith("MOVE6 "))
    if full_pose:
        from .pose6 import ORIENTATION

        pose = (
            "Absolute XYZ of the pad midpoint in millimeters from the tabletop, +Z up. "
            + ORIENTATION
            + " Grip is absolute jaw opening percent (0 fully closed, 100 fully open). "
            "Specify every field for each addressed arm and one integer duration per MOVE6. "
            "XYZ, the shortest rotation and the jaw drive interpolate simultaneously. "
            "Choose the jaw drive on every line, even when measured and commanded openings differ. "
            "No default actions or assistance."
        )
        motion = motion.replace(
            "Your first new MOVE takes over", "Your first new MOVE6 takes over"
        )
    lines = [
        "Drive the simulated arm. Decide every waypoint, orientation, timing and jaw command yourself.",
        "Reply only in this line protocol, without prose, comments or markdown:",
        syntax or "MOVE x y z yaw grip ticks",
        pose
        if full_pose
        else (
            "Absolute XYZ of the pad midpoint in millimeters from the tabletop, +Z up. "
            "Tool points down. Yaw is the closing axis in degrees from world +X toward +Y "
            "(-180..180). Grip is absolute jaw opening percent (0 fully closed, 100 fully open). "
            + (
                "Specify pose and grip for every addressed arm, and duration for each MOVE. "
                if syntax
                else "Every MOVE sets all six values. "
            )
            + "Position, yaw and jaw drive interpolate simultaneously. "
            "Preserve pressure explicitly during motion. No default actions or assistance."
        ),
        f"Rate {hz:g} Hz. Integer duration 1..120 ticks. XYZ bounds mm {limits}.",
        protocol,
        (
            f"Send up to 24 {'MOVE6' if full_pose else 'MOVE'} lines in execution order. Each completed line can start immediately. "
            "End with OBSERVE on a line by itself for a fresh image after your moves, or END when done. "
            "Check your progress visually whenever uncertain. Solve any errors using new observations."
        ),
        (
            "User speech or text in chronological order and commands actually started. "
            "Follow the newest request, using earlier turns for context. Unstarted commands from "
            "earlier requests have been discarded."
        ),
        json.dumps(memory, ensure_ascii=False, separators=(",", ":")),
        motion,
    ]
    if compact:
        lines = [
            (
                "Same simulation and MOVE protocol. Respond immediately with the first safe action. "
                "Finish with OBSERVE or END. Newest instruction wins. Only listed moves started."
            ),
            json.dumps(memory, ensure_ascii=False, separators=(",", ":")),
            motion,
        ]
    if steer:
        if first or not compact:
            raise ValueError("Steering needs a valid previous observation")
        lines = [
            (
                "User update. Replace queued instructions. Send the first new MOVE as soon as decided. "
                "The live photo is reduced. Pixel coordinates below refer to full sensor resolution."
            ),
            json.dumps(memory, ensure_ascii=False, separators=(",", ":")),
            motion,
        ]
    if age_ns is not None and (anchor is None or type(age_ns) is not int or age_ns < 0):
        raise ValueError("Frame age requires a timestamped historical image")
    if anchor is not None:
        if not steer or anchor >= current.step:
            raise ValueError("Historical images require explicit frame attribution")
        lines[0] = (
            "Live interruption. Replace queued instructions. Reply directly with MOVE commands "
            "or OBSERVE for a fresh view. End with OBSERVE or END."
        )
    if full_pose and compact:
        lines[0] = lines[0].replace("MOVE ", "MOVE6 ")
        lines[1:1] = [syntax, ORIENTATION]
    if error:
        lines += ["Previous command rejected. Decide how to recover.", error[:360]]
    if first:
        lines += [
            (
                "Image pair. LEFT is the original view before any motion, RIGHT is current. "
                "Pixel coordinates below are local to each panel."
            ),
            "Initial observation (historical only):",
            first.sensors,
        ]
    elif anchor is not None:
        source = "Previous camera input" if reuse else "Historical thumbnail"
        age = "" if age_ns is None else f"Image age at dispatch {age_ns / 1e9:.3f} s. "
        lines += [
            (
                f"{source} from step {anchor}. Current step {current.step}. {age}"
                "Only the following joint and gripper readings are live."
            )
        ]
    else:
        lines += ["Single current RGB image attached."]
    lines += ["Current observation:", current.sensors]
    return "\n".join(lines)
