"""Clean, read-only, constant-rate camera masters indexed to the solver clock."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import groupby, pairwise
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from ...bench.recorder import hashfile, save
from ..audit import demand, rows
from .cases import CASES, adapter
from .score import admission

FPS, WIDTH, HEIGHT = 30, 1920, 1080
SECOND = 1_000_000_000
COLOR = (
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-colorspace",
    "bt709",
    "-color_range",
    "tv",
)


@dataclass(frozen=True)
class Timing:
    origin_ns: int
    last_physics_ns: int
    end_ns: int
    samples: list[int]

    def frame(self, stamp):
        return (stamp - self.origin_ns) * FPS // SECOND


def timing(events, times):
    """Never interpolate or use a later state. Keep a trailing voice over the last sample."""
    demand(times and all(a < b for a, b in pairwise(times)), "Invalid solver clock")
    speech = [e["start_ns"] for e in events if e["event"] == "speech"]
    demand(
        speech and times[0] <= speech[0] <= times[-1],
        "No recorded input on solver clock",
    )
    origin = speech[0]
    stops = [times[-1]]
    for e in events:
        if e["event"] == "playback":
            stops.extend(max(b, a + n * 62500) for a, b, n in e["intervals"])
        if e["event"] == "final":
            stops.append(e["final_ns"])
    end = max(stops)
    # Include the terminal physical state even when it lands between output frames.
    count = 1 + ((end - origin) * FPS + SECOND - 1) // SECOND
    indices = [
        bisect_right(times, origin + i * SECOND // FPS) - 1 for i in range(count)
    ]
    return Timing(origin, times[-1], end, indices)


def _encode(case, root, view, indices, output):
    """One native context and one encoder per contiguous piece. No policy import."""
    unique = list(dict.fromkeys(indices))
    groups = groupby(indices)
    ffmpeg = os.getenv("FFMPEG_EXE", "ffmpeg")
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-s:v",
        f"{WIDTH}x{HEIGHT}",
        "-pix_fmt",
        "rgb24",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-filter_threads",
        "2",
        "-vf",
        "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv444p",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-g",
        "1",
        "-crf",
        "12",
        *COLOR,
        "-video_track_timescale",
        "90000",
        str(output),
    ]
    stream = adapter(case).render_samples(root, unique, view)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            for index, group in groups:
                actual, image = next(stream)
                demand(
                    actual == index and image.size == (WIDTH, HEIGHT),
                    "Unmatched native frame",
                )
                data = image.convert("RGB").tobytes()
                for _ in group:
                    proc.stdin.write(data)
            demand(next(stream, None) is None, "Extra solver frame")
        finally:
            proc.stdin.close()
            if hasattr(stream, "close"):
                stream.close()
        if proc.wait():
            raise RuntimeError("Clean camera master encoding failed")


def check_video(path, count, *, intra=True):
    """Require decodability, stream color tags, frame count and constant frame rate."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-threads",
        "6",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        (
            "stream=width,height,nb_read_frames,pix_fmt,r_frame_rate,"
            "color_space,color_transfer,color_primaries,color_range,avg_frame_rate"
        ),
        "-of",
        "json",
        str(path),
    ]
    probe = json.loads(subprocess.check_output(cmd))
    (data,) = probe["streams"]
    demand(
        data["width"] == WIDTH
        and data["height"] == HEIGHT
        and data.get("pix_fmt") == ("yuv444p" if intra else "yuv420p")
        and int(data["nb_read_frames"]) == count
        and data["avg_frame_rate"] == data["r_frame_rate"] == f"{FPS}/1"
        and data.get("color_range") == "tv"
        and all(
            data.get(field) == "bt709"
            for field in ("color_space", "color_transfer", "color_primaries")
        ),
        f"Invalid delivery format {data}",
    )
    return data


def render_view(case, root, output, view, *, jobs=1):
    """Reshoot native samples. A master and an exact, frame-indexed edit manifest."""
    if output.suffix.lower() not in (".mov", ".mp4") or output.resolve().is_relative_to(
        root.resolve()
    ):
        raise ValueError("Choose a new external .mov or .mp4 camera master")
    if not 1 <= jobs <= 12 or (jobs > 1 and CASES[case].platform == "dojo"):
        raise ValueError("Use 1–12 workers, one for the isolated Isaac device")
    sidecar = output.with_suffix(".index.json")
    if output.exists() or sidecar.exists():
        raise FileExistsError(output)
    ticket, _ = admission(case, root)
    receipt = hashfile(root / "receipts.json")
    events = rows(root / "events.jsonl")
    ticks = adapter(case).sample_times(root)
    clock = timing(events, ticks)
    n = len(clock.samples)
    jobs = min(jobs, n)
    output.parent.mkdir(exist_ok=True, parents=True)
    print(case, view, n, "frames", len(set(clock.samples)), "unique states", flush=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        movie = work / output.name
        if jobs == 1:
            _encode(case, root, view, clock.samples, movie)
        else:
            parts = [work / f"part{k}.mov" for k in range(jobs)]
            with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
                tasks = [
                    pool.submit(
                        _encode,
                        case,
                        root,
                        view,
                        clock.samples[k * n // jobs : (k + 1) * n // jobs],
                        path,
                    )
                    for k, path in enumerate(parts)
                ]
                for task in tasks:
                    task.result()
            (work / "parts.txt").write_text(
                "".join(f"file '{p.name}'\n" for p in parts)
            )
            subprocess.run(
                [
                    os.getenv("FFMPEG_EXE", "ffmpeg"),
                    "-nostdin",
                    "-v",
                    "error",
                    "-n",
                    "-f",
                    "concat",
                    "-i",
                    "parts.txt",
                    "-an",
                    "-c:v",
                    "copy",
                    "-video_track_timescale",
                    "90000",
                    "-bsf:v",
                    "setts=pts=N*3000:dts=N*3000",
                    str(movie.resolve()),
                ],
                cwd=work,
                check=True,
            )
        format_info = check_video(movie, n)
        demand(hashfile(root / "receipts.json") == receipt, "Source inventory changed")
        document = {
            "case": case,
            "attempt": ticket["attempt"],
            "receipt": receipt,
            "view": view,
            "fps": FPS,
            "format": format_info,
            "source_count": len(ticks),
            "time_base": "monotonic_ns",
            "source_ns": [ticks[i] for i in clock.samples],
            **asdict(clock),
            "state_clock_sha256": hashlib.sha256(
                b"".join(t.to_bytes(8, "little") for t in ticks)
            ).hexdigest(),
            "sha256": hashfile(movie),
        }
        save(work / sidecar.name, document)
        os.link(movie, output)
        os.link(work / sidecar.name, sidecar)
    print("Verified", output, flush=True)
