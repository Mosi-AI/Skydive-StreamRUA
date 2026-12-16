"""Create a public, local replay from a scripted run and a separate score."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import re
import av
from PIL import Image

from ..evidence import Movie, encode, pixels_sha
from ..physics import HZ
from .score import read, streams, require, replay


def timeline(rows, clock, request_ns=None):
    if clock == "step":
        return [round(i * 1000 / HZ) for i in range(len(rows))]
    # Keep the complete command-to-first-action delay. Exclude renderer
    # warm-up before the session accepts the first instruction.
    require(
        rows[0]["begin_ns"] <= request_ns < rows[1]["begin_ns"], "First command time"
    )
    return [0] + [round((r["begin_ns"] - request_ns) / 1e6) for r in rows[1:]]


def movie(folder, dst, rows, times):
    with av.open(str(folder / "camera.mkv")) as source:
        require(not dst.exists(), "Refusing to overwrite video")
        output = Movie(dst)
        try:
            for f, row, t in zip(source.decode(video=0), rows, times, strict=True):
                pic = f.to_image()
                require(
                    pixels_sha(pic) == row["rgb"], "RGB differs from the recorded step"
                )
                output.push(pic, t * 1_000_000)
        finally:
            output.close()


def dump(folder, dst, code, expect):
    require(re.fullmatch("[a-z0-9-]{1,24}", code), "Invalid label")
    d = read(folder)
    if code == "mixed":
        from tools.check_mixed import inputs

        inputs(d)
    else:
        require(
            not d["config"]["browser"]
            and not d["config"].get("voice")
            and all(
                e.get("source") in (None, "cli", "script")
                and not e["event"].startswith(("asr", "voice"))
                for e in d["events"]
            ),
            "Only scripted, reviewable inputs can be exported",
        )
    summary, trace = replay(d, expect, folder=folder)
    jobs, _ = streams(d)
    dst.mkdir(parents=True, exist_ok=False)
    root = dst / "data" / "camera" / code
    root.mkdir(parents=True)
    video = dst / "media" / ("camera-" + code + ".mp4")
    video.parent.mkdir()
    first = next(e["received_ns"] for e in d["events"] if e["event"] == "request")
    d["times"] = timeline(d["steps"], summary["clock"], first)
    movie(folder, video, d["steps"], d["times"])
    for seq, job in jobs.items():
        pic = Image.open(folder / f"input-{seq:03d}.png").convert("RGB")
        require(pixels_sha(pic) == job["rgb"], "Model input")
        pic.save(root / f"{seq}.webp", lossless=True, method=5)
    d["summary"] = summary
    d["code"] = code
    d["video"] = video.name
    d["video_sha256"] = sha256(video.read_bytes()).hexdigest()
    d["scoring"] = [
        dict(step=t["step"], pos=t["pos"], contacts=t["contacts"]) for t in trace
    ]
    # Monotonic clocks remain comparable across event types without disclosing
    # unrelated system uptime.
    origin = d["config"]["started_ns"]
    for r in [d["config"], d["outcome"], *d["events"], *d["steps"]]:
        for k in list(r):
            if k == "ts" or k.endswith("_ns"):
                r[k] = (
                    [v - origin for v in r[k]]
                    if isinstance(r[k], list)
                    else r[k] - origin
                )
    (root / "trace.json").write_text(encode(d) + "\n")
    print(encode(summary))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("code")
    p.add_argument("expect", choices=("milk", "juice", "return"))
    q = p.parse_args()
    dump(q.folder, q.dst, q.code, q.expect)


if __name__ == "__main__":
    main()
