"""Play verified studio frames and original utterances on the host clock."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import subprocess
import wave
from bisect import bisect_right
from contextlib import closing
from pathlib import Path

from streamrua.actions.speech import RATE, read_pcm
from streamrua.bench.audit import integrity, read, require, rows
from streamrua.bench.recorder import hashes, hashfile, new_dir, save
from tools.v04_robotwin_replay import (
    FPS,
    SAMPLES,
    SIZE,
    check_clocks,
    decode_movie,
    spectator_frames,
)
from tools.v04_robotwin_report import audible_packet

NS = 1_000_000_000


def check_projection(frames, steps, camera, *, recorded=None):
    """Validate overlays against the recorded states at every control boundary."""
    matrix = camera["film_projection_from_table_m"]

    def projected(xyz, transform=matrix):
        p = (*xyz, 1.0)
        x, y, z = (sum(a * b for a, b in zip(row, p, strict=True)) for row in transform)
        require(z > 0, "Camera point behind lens")
        return [x / z, y / z]

    maximum = 0.0
    count = 0
    for i, step in enumerate(steps):
        sample = frames[len(SAMPLES) * i]
        state = step["state"]
        require(sample["step"] == i, "Different step at camera boundary")
        pairs = []
        for prefix in ("", "right_") if "right_eef" in state else ("",):
            xyz = state[prefix + "eef"]
            live = state[prefix + "film_tcp_px"]
            studio = sample[prefix + "tcp_px"]
            pairs.append((studio, projected(xyz)))
            if recorded is None:
                pairs.append((studio, [3 * x for x in live]))
            else:
                # A physically different studio lens sees the same measured
                # pad from another angle. Check each sensor at its own scale.
                pairs.append((live, projected(xyz, recorded)))
        if "projections" in camera:
            for key, obj in state["objects"].items():
                pairs.append((sample["objects_px"][key], projected(obj[:3])))
            for key, box in state["bins"].items():
                center = [*box["center_xy_m"], box["floor_m"]]
                pairs.append((sample["bins_px"][key], projected(center)))
        for actual, expected in pairs:
            error = math.dist(actual, expected)
            require(error <= 0.001, f"Projection drift at step {i}")
            maximum = max(maximum, error)
            count += 1
    return {"measurements": count, "max_error_px": maximum, "states": len(steps)}


def camera_check(root, report, frames, steps):
    framing = report.get("framing", "original")
    require(framing in ("original", "workbench"), "Unknown spectator framing")
    recorded = None
    if framing == "workbench":
        environment = read(root / "environment.json")
        require(environment["film_size"] == [640, 360], "Changed source camera")
        recorded = environment["film_projection_from_table_m"]
    return check_projection(frames, steps, report["studio"], recorded=recorded)


def timeline(frames, start, end):
    """Choose the latest available physical exposure, without optical flow."""
    times = [f["host_ns"] for f in frames]
    require(times and times[0] == start and times[-1] <= end, "Wrong film epoch")
    require(
        all(a < b for a, b in itertools.pairwise(times)), "Nonmonotonic studio record"
    )
    count = max(
        ((end - start) * FPS + NS - 1) // NS,
        ((times[-1] - start) * FPS + NS - 1) // NS + 1,
    )
    records = []
    for i in range(count):
        when = start + i * NS // FPS
        source = bisect_right(times, when) - 1
        record = frames[source]
        records.append(
            {
                "frame": i,
                "host_ns": when,
                "source_frame": source,
                "source_ns": record["host_ns"],
                "step": record["step"],
                "physics_step": record["physics_step"],
                "tcp_px": record["tcp_px"],
                **(
                    {"right_tcp_px": record["right_tcp_px"]}
                    if "right_tcp_px" in record
                    else {}
                ),
                "objects_px": record.get("objects_px"),
                "bins_px": record.get("bins_px"),
            }
        )
    return records


def audio(root, out, start, count):
    speech = read(root / "speech.json")
    shutil.copyfile(root / "speech.json", out / "speech.json")
    (out / "speech").mkdir()
    data = bytearray(2 * round(count * RATE / FPS))
    clips = []
    cursor = 0
    for i, record in enumerate(speech["utterances"], 1):
        name = f"speech/{i:02d}.wav"
        require(record["version"] == i and record["file"] == name, "Unknown utterance")
        onset = audible_packet(root, record)
        raw = read_pcm(root / name)
        shutil.copyfile(root / name, out / name)
        first = round((record["start"] - start) * RATE / NS)
        last = first + len(raw) // 2
        require(
            cursor <= first < last <= len(data) // 2,
            "Overlapping or out-of-bounds speech",
        )
        data[2 * first : 2 * last] = raw
        cursor = last
        clips.append(
            {
                "version": i,
                "file": name,
                "start_sample": first,
                "samples": last - first,
                "first_audible_packet_ns": onset,
                "final_ns": record["final"],
                "sha256": record["sha256"],
                "pcm_sha256": record["pcm_sha256"],
            }
        )
    expected = 3 if read(root / "config.json").get("team") else 2
    require(len(clips) == expected, "Missing spoken requests")
    with wave.open(str(out / "voice.wav"), "wb") as file:
        file.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        file.writeframes(data)
    return clips


def encode(source, out, mapping, frame_count):
    import imageio_ffmpeg as ff

    movie = out / "host.mp4"
    with closing(decode_movie(source)) as stream:
        header = next(stream)
        require(
            header["fps"] == FPS and header["size"] == SIZE, "Unexpected source format"
        )
        with closing(
            ff.write_frames(
                str(movie),
                SIZE,
                pix_fmt_in="yuv420p",
                fps=FPS,
                codec="libx264",
                quality=None,
                audio_path=str(out / "voice.wav"),
                audio_codec="aac",
                macro_block_size=1,
                ffmpeg_log_level="error",
                output_params=[
                    "-filter_threads",
                    "1",
                    "-threads",
                    "2",
                    "-preset",
                    "fast",
                    "-crf",
                    "12",
                    "-b:a",
                    "96k",
                    "-movflags",
                    "+faststart",
                ],
            )
        ) as output:
            output.send(None)
            cursor = 0
            for index, raw in enumerate(stream):
                while (
                    cursor < len(mapping) and mapping[cursor]["source_frame"] == index
                ):
                    output.send(raw)
                    cursor += 1
            require(
                index + 1 == frame_count and cursor == len(mapping), "Truncated replay"
            )
    with closing(decode_movie(movie)) as video:
        header = next(video)
        require(header["fps"] == FPS and header["size"] == SIZE, "Wrong host geometry")
        require(sum(1 for _ in video) == len(mapping), "Dropped host frames")
    return subprocess.check_output(
        [
            ff.get_ffmpeg_exe(),
            "-nostdin",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            str(movie),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "s16le",
            "-",
        ]
    )


def render(root, studio, out):
    import numpy as np

    integrity(root)
    hashes_expected = read(studio / "hashes.json")
    for name in ("report.json", "studio.mp4", "frames.jsonl"):
        require(
            hashfile(studio / name) == hashes_expected[name],
            f"Changed studio file {name}",
        )
    report = read(studio / "report.json")
    steps = rows(root / "steps.jsonl")
    capture = read(root / "environment.json").get("capture", "live")
    previews = spectator_frames(root, steps, capture)
    require(
        report["episode"] == root.name
        and report["source_hashes_sha256"] == hashfile(root / "hashes.json")
        and report["states"] == report["exact_states"] == len(steps)
        and report.get("capture", "live") == capture
        and report["exact_frames"] == len(previews)
        and not report["new_inference"],
        "Studio replay does not match the episode",
    )
    frames = rows(studio / "frames.jsonl")
    clocks = rows(root / "physics-clock.jsonl")
    check_clocks(steps, clocks)
    start = steps[0]["end"]
    end = rows(root / "events.jsonl")[-1]["logged"]
    require(
        len(frames) == report["studio"]["frames"] == 1 + len(SAMPLES) * len(clocks),
        "Missing studio samples",
    )
    for i, frame in enumerate(frames):
        tick, index = divmod(i - 1, len(SAMPLES))
        substep = SAMPLES[index] if i else 0
        stamp = clocks[tick]["end_ns"][substep - 1] if i else start
        require(
            frame["frame"] == i
            and frame["host_ns"] == stamp
            and frame["step"] == tick + 1
            and frame["substep"] == substep
            and frame["physics_step"] == (25 * tick + substep if i else 0),
            "Changed exposure time",
        )
    agreement = camera_check(root, report, frames, steps)
    mapping = timeline(frames, start, end)
    clips = audio(root, out, start, len(mapping))
    with (out / "frames.jsonl").open("x") as file:
        for frame in mapping:
            print(json.dumps(frame, allow_nan=False), file=file)
    decoded = encode(studio / "studio.mp4", out, mapping, len(frames))
    pcm = np.frombuffer(decoded, dtype="<i2").astype(float)
    for clip in clips:
        i = clip["start_sample"]
        actual = pcm[i : i + clip["samples"]]
        expected = np.frombuffer(read_pcm(out / clip["file"]), dtype="<i2").astype(
            float
        )
        score = float(np.corrcoef(actual, expected)[0, 1])
        require(score > 0.95, "AAC audio does not align with the source PCM")
        clip["decoded_correlation"] = score
    return {
        "episode": root.name,
        "studio": studio.name,
        "source_hashes_sha256": hashfile(root / "hashes.json"),
        "studio_hashes_sha256": hashfile(studio / "hashes.json"),
        "host_script_sha256": hashfile(Path(__file__)),
        "host_start_ns": start,
        "completed_ns": end,
        "fps": FPS,
        "frames": len(mapping),
        "studio_frames": len(frames),
        "projection_check": agreement,
        "distinct_studio_frames": len({m["source_frame"] for m in mapping}),
        "rate": RATE,
        "clips": clips,
        "timing": (
            "Host time from reset frame to session completion. "
            "At each presentation time repeat the latest available physical exposure. "
            "Original PCM at the logged start of each clip. No text or time compression."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("studio", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = new_dir(args.out, "robotwin-host")
    print("Host replay", output, flush=True)
    try:
        report = render(args.episode, args.studio, output)
        save(output / "report.json", report)
        print(json.dumps(report, indent=2))
    except Exception as error:
        save(output / "error.json", {"error": str(error)})
        raise
    finally:
        hashes(output)


if __name__ == "__main__":
    main()
