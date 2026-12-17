"""Verify direct model images by reproducing the native camera transport on replay."""

from __future__ import annotations

import base64
import re
from hashlib import sha256

from .audit import read

_DIRECT = re.compile(
    r"\[picture \d+: (agentview|wrist) (at the (?:start|beginning)|at (?:control )?step (\d+)|now)\]"
)
_LOOK = re.compile(r"\[picture \d+: look: .+\]")


def images(query):
    """Yield inline image bytes without opening user-controlled filenames or URLs."""
    for message, block in enumerate(query["messages"]):
        content = block.get("content")
        if not isinstance(content, list):
            continue
        for part_index, part in enumerate(content):
            if part.get("type") != "image_url":
                continue
            header, data = part["image_url"]["url"].split(",", 1)
            ext = {"data:image/jpeg;base64": "jpg", "data:image/png;base64": "png"}.get(
                header
            )
            if ext is None:
                raise ValueError("Expected an inline JPEG or PNG")
            raw = base64.b64decode(data, validate=True)
            caption = content[part_index - 1].get("text") if part_index else None
            yield (
                {
                    "message": message,
                    "part": part_index,
                    "caption": caption,
                    "sha256": sha256(raw).hexdigest(),
                },
                raw,
                ext,
            )


class ObservationCheck:
    """Plain camera frames can be checked byte for byte, including earlier turns.

    A robot.look image can contain a crop, grid, segmentation overlay or multiple
    cameras. Keep those counts separate. This check does not execute archived
    Python or rerun SAM3 to reconstruct tool-generated images.
    """

    def __init__(self):
        self.direct = {}
        self.look_calls = set()
        self.verified = 0
        self.look = 0

    def capture(self, event, sensors):
        from rua_harness.vision.overlay import jpeg

        for cam, image in sensors["images"].items():
            self.direct.setdefault(
                (cam, event["step"], sha256(jpeg(image, 90)).hexdigest()),
                event["end"],
            )

    def inspect(self, item, step, dispatch):
        caption = item["caption"] or ""
        if _LOOK.fullmatch(caption):
            if not self.look_calls:
                raise ValueError("Tool image without a preceding robot.look call")
            self.look += 1
            return
        plain = _DIRECT.fullmatch(caption)
        if not plain:
            raise ValueError("Unknown model camera caption")
        cam, description, number = plain.groups()
        origin = int(number) if number else step if description == "now" else 0
        end = self.direct.get((cam, origin, item["sha256"]))
        if end is None or end > dispatch or origin > step:
            raise ValueError("Prompt image differs from an available physical camera")
        self.verified += 1

    def check(self, root, events):
        pending = set()
        for event in events:
            kind = event["kind"]
            if kind == "tool_start" and event["name"] == "look":
                pending.add(event["index"])
            elif kind == "tool_end" and event["index"] in pending:
                self.look_calls.add(event["index"])
            elif kind == "dispatch":
                query = read(root / f"q{event['seq']:03}" / "input.json")
                for item, _, _ in images(query):
                    self.inspect(item, event["step"], event["dispatch"])
        return {
            "direct_camera_inputs_verified": self.verified,
            "tool_images_logged": self.look,
        }
