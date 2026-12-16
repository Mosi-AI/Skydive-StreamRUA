"""CPU-only timing of camera transfer, preprocessing and RGB checksums.

The child uses the pinned 4B processor. No checkpoint forward or control step
is involved. Rotate the three schedules on the same camera bytes and prompts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.check_pairs import ranks, require

SCHEDULES = ("original", "parent", "both")
REPEATS = 6


def child():
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from streamrua.model import image_hashes
    from streamrua.vision_batch import VisionBatch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    prep = VisionBatch(
        AutoProcessor.from_pretrained(
            os.environ["STREAMRUA_WEIGHTS"], local_files_only=True
        )
    )
    source = sys.stdin.buffer
    with ThreadPoolExecutor(1) as executor, torch.inference_mode():
        while line := source.readline():
            request = json.loads(line)
            frames = [
                Image.frombytes("RGB", (w, h), source.read(3 * w * h))
                for w, h in request["sizes"]
            ]
            pixels = tuple(im.tobytes() for im in frames)
            if request["mode"] == "both":
                pending = executor.submit(image_hashes, pixels)
                prep(request["prompt"], frames)
                hashes = pending.result()
            else:
                hashes = image_hashes(pixels)
                prep(request["prompt"], frames)
            print(json.dumps([request["seq"], hashes]), flush=True)


def schedule(count):
    for repeat in range(REPEATS):
        for i in range(count):
            k = (i + repeat) % len(SCHEDULES)
            for mode in SCHEDULES[k:] + SCHEDULES[:k]:
                yield i, mode


def summarize(rows, count):
    require(
        [(r[0], r[1]) for r in rows] == list(schedule(count)),
        "Missing or unpaired CPU camera probes",
    )
    require(all(0 <= r[2] <= r[3] for r in rows), "Invalid CPU camera clocks")
    return {
        mode: dict(
            total_ms=ranks(r[3] / 1e6 for r in rows if r[1] == mode),
            after_reply_ms=ranks((r[3] - r[2]) / 1e6 for r in rows if r[1] == mode),
        )
        for mode in SCHEDULES
    }


def measure():
    from tools.reproduce import DATA, align, images
    from streamrua.model import image_hashes

    samples = align(
        *(
            json.loads((DATA / name).read_text())
            for name in ("decisions.json", "stock.json")
        )
    )
    inputs = [(images(cmd), cmd["prompt"], cmd["rgb_sha256"]) for _, cmd, _ in samples]

    def send(seq, index, mode):
        frames, prompt, expected = inputs[index]
        start = monotonic_ns()
        header = dict(
            seq=seq, mode=mode, prompt=prompt, sizes=[im.size for im in frames]
        )
        worker.stdin.write((json.dumps(header) + "\n").encode())
        for im in frames:
            worker.stdin.write(im.tobytes())
        worker.stdin.flush()
        # This test has no GPU forward. Overlap the parent check with
        # preprocessing. Live runs overlap it with the actual forward.
        if mode != "original":
            own = image_hashes(im.tobytes() for im in frames)
        response = json.loads(worker.stdout.readline())
        received = monotonic_ns()
        if mode == "original":
            own = image_hashes(im.tobytes() for im in frames)
        require(
            response == [seq, own] and own == expected,
            "Camera pixel or sequence mismatch",
        )
        return [index, mode, received - start, monotonic_ns() - start]

    with subprocess.Popen(
        [sys.executable, "-Bu", __file__, "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as worker:
        for i in range(18):
            send(-i - 1, i, SCHEDULES[i % 3])
        rows = [
            send(seq, i, mode) for seq, (i, mode) in enumerate(schedule(len(inputs)))
        ]
        worker.stdin.close()
        require(worker.wait(timeout=30) == 0, "Processor exited with error")
    return dict(
        device="cpu",
        threads=2,
        repeats=REPEATS,
        inputs=[[case, cmd["seq"], cmd["rgb_sha256"]] for case, cmd, _ in samples],
        columns=["input_index", "schedule", "reply_ns", "validated_ns"],
        summary=summarize(rows, len(inputs)),
        rows=rows,
    )


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        child()
    else:
        result = measure()
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf8") as file:
                print(json.dumps(result, separators=(",", ":")), file=file)
        print(json.dumps(result["summary"], indent=2))
