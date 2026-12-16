"""Read completed model requests offline or in a separate local console tab."""

from __future__ import annotations

import argparse
from base64 import b64encode
from collections import deque
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import threading
import zipfile

TEMPLATE = Path(__file__).with_name("inputs.html")
RESOURCES = TEMPLATE.parent.parent / "docs"
FILES = ("scene.png", "crop-1.png", "crop-2.png")
WINDOW = 8


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def html(*, key=None, report=None):
    if (key is None) == (report is None):
        raise ValueError("Provide either a session key or a completed report")
    # Base64 prevents an instruction containing markup from terminating the data block.
    config = b64encode(encode(dict(key=key, report=report)).encode()).decode("ascii")
    page = TEMPLATE.read_text(encoding="utf8")
    for ext in ("css", "js"):
        source = (RESOURCES / ("request." + ext)).read_text(encoding="utf8")
        page = page.replace("REQUEST_" + ext.upper() + "_HERE", source)
    page = page.replace("CONNECT_HERE", "'self'" if key else "'none'")
    return page.replace("INPUT_DATA_HERE", config).encode()


def content(request, output):
    """Do not expose device identifiers, filesystem paths or microphone data."""
    for key in ("seq", "version"):
        # JSON true and 1.0 compare equal to 1 in Python.
        a, b = request.get(key), output.get(key)
        if type(a) is not int or type(b) is not int or a != b:
            raise ValueError("Mismatched request and reply")
    if request["instruction"] != output["instruction"]:
        raise ValueError("Instruction changed between request and reply")
    if len(output["rgb_sha256"]) != 3:
        raise ValueError("Expected three model images")
    program = output.get("program")
    return dict(
        seq=request["seq"],
        worker=request["worker"],
        step=request["step"],
        version=request["version"],
        kind=request["kind"],
        instruction=request["instruction"],
        previous=request["previous"],
        held=request["held"],
        grip_check=request["grip_check"],
        vision=output["prompt"],
        visual_tokens=output["token_count"],
        grids=output["image_grid_thw"],
        pixels=output["rgb_sha256"],
        boxes=[p["crop_xyxy"] for p in request["proposals"]],
        raw=output["raw_top_text"],
        allowed=output["constrained_token"],
        margin=output["margin"],
        threshold=output["min_margin"],
        selected=output["selected"],
        choices=output["tools"],
        scores=output["logits"],
        motion=program["prompt"] if program else None,
        prompt_tokens=program["prompt_tokens"] if program else None,
        text=program["text"] if program else None,
        stop=program["stop_reason"] if program else None,
        ids=program["ids"] if program else [],
    )


def record(request, output, images):
    if len(images) != 3:
        raise ValueError("Expected three model images")
    return dict(
        **content(request, output),
        images=[b64encode(im).decode("ascii") for im in images],
    )


def decision(events, seq):
    for e in reversed(events):
        if e.get("seq") != seq:
            continue
        if e["event"] == "handover":
            return dict(first=e["step"] + 1)
        if e["event"] == "discard":
            return dict(discard=e["reason"])
        if e["event"] == "review":
            return dict(
                review={
                    key: e[key]
                    for key in (
                        "choice",
                        "expected",
                        "held",
                        "conflict",
                        "requires_confirmation",
                        "step",
                    )
                }
            )
    return {}


class Recent:
    """Store immutable references to command PNGs on the existing archive thread.

    The reader takes a small snapshot. Encoding happens in its own HTTP thread,
    outside the writer and controller locks. Frames for reviews aren't retained.
    """

    def __init__(self):
        self.requests = deque(maxlen=WINDOW)
        self.lock = threading.Lock()

    def add(self, request, output, images):
        if request["kind"] == "command":
            with self.lock:
                self.requests.append((request, output, images))

    def index(self, events):
        with self.lock:
            keys = [r["seq"] for r, _, _ in self.requests]
        return [dict(seq=k, **decision(events, k)) for k in sorted(keys)]

    def get(self, seq):
        with self.lock:
            entry = next(
                (entry for entry in self.requests if entry[0]["seq"] == seq), None
            )
        return record(*entry) if entry else None


def capture(run, reviews=False):
    from PIL import Image

    directory = Path(run)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf8"))
    with (directory / "events.jsonl").open(encoding="utf8") as handle:
        events = [
            e
            for line in handle
            if (e := json.loads(line))["event"] in ("handover", "discard", "review")
        ]
    requests = []
    with zipfile.ZipFile(directory / "inference.zip") as archive:
        # Reading a duplicate member by name silently returns the last copy.
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate member in inference.zip")
        for name in sorted(names):
            if not name.endswith("/input.json"):
                continue
            request = json.loads(archive.read(name))
            seq = request.get("seq")
            prefix = name.removesuffix("input.json")
            # Ledger.archive writes exactly one canonical directory per sequence.
            if type(seq) is not int or not 0 <= seq < 10**10 or prefix != f"{seq:05}/":
                raise ValueError("Mismatched archive directory and request sequence")
            if not reviews and request["kind"] != "command":
                continue
            output = json.loads(archive.read(prefix + "output.json"))
            images = []
            for filename, expected, size in zip(
                FILES,
                output["rgb_sha256"],
                ((640, 480), (128, 192), (128, 192)),
                strict=True,
            ):
                data = archive.read(prefix + filename)
                with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
                    if (
                        im.size != size
                        or im.mode != "RGB"
                        or sha256(im.tobytes()).hexdigest() != expected
                    ):
                        raise ValueError(
                            "Camera digest mismatch for " + prefix + filename
                        )
                images.append(data)
            requests.append(
                {**record(request, output, images), **decision(events, request["seq"])}
            )
    if not requests:
        raise ValueError("No completed model requests in this recording")
    return dict(
        model=meta.get("experimental_model", "Fast-RUA-4B-SFT"),
        requests=sorted(requests, key=lambda r: r["seq"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="One completed episode with inference.zip"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New private local .html file"
    )
    parser.add_argument(
        "--reviews", action="store_true", help="Include background visual checks"
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html":
        parser.error("Use a .html output path")
    report = capture(args.run, args.reviews)
    blob = html(report=report)
    with open(
        args.output, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)
    ) as f:
        f.write(blob)
    print(
        len(report["requests"]),
        "model inputs, local copy including typed or transcribed text:",
        args.output,
    )


if __name__ == "__main__":
    main()
