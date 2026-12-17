"""Export the single three-scene edit, its original clock map and decoded receipts."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from streamrua.bench.recorder import hashfile
from streamrua.v05.audit import demand, load

from .cinema import chapter, paint
from .display import FPS, fade
from .edit import LIBERO, TWIN, Programme, Shot
from .encode import AUDIO, decoded_audio, mux, scan
from .score import mix
from .timeline import write


def create(runs, cache, data, spec):
    recipe = load(spec)
    dojo = tuple(Shot("dojo", **r) for r in recipe["dojo"])
    film = Programme(runs, cache, data, LIBERO + TWIN + dojo, recipe["attempts"])
    demand(
        film.ids == ["libero", "twin", "dojo"] and 30 * FPS <= film.total <= 45 * FPS,
        "Invalid duration or chapters",
    )
    demand(film.shots[-1].theme == "close", "Missing ending")
    return film


def verify_audio(clip, dry, final):
    start, end = clip["program_samples"]
    a = dry[start:end]
    b = final[start:end]
    demand(len(a) > AUDIO // 10, "Unintentional syllable cut")
    similarity = float(np.corrcoef(a, b)[0, 1])
    demand(similarity > 0.97, "Speech obscured by score")
    return {**clip, "speech_correlation": similarity}


def still(film, dest):
    """A clean paused state for the player, using a real frame from the opening."""
    frame = 35
    shot, _, original = film.locate(frame)
    take = film.takes[shot.scene].take
    im = take.exposure(original / FPS)
    fade(im, top=200, bottom=205)
    d = ImageDraw.Draw(im)
    chapter(
        im,
        d,
        ["拿到一半，", "也能改主意。"],
        "Change your mind mid-motion.",
        "SKYDIVE STREAMRUA     /     0.5",
        0.65,
    )
    with dest.open("xb") as f:
        im.save(f, format="WEBP", quality=95, method=5)
    return {"frame": frame, "sha256": hashfile(dest)}


def export(film, out):
    movie = out / "trailer.mp4"
    demand(
        not any((out / f"trailer.{ext}").exists() for ext in ("mp4", "json", "webp")),
        "Choose a fresh output directory",
    )
    for ch in film.takes.values():
        demand(
            not out.resolve().is_relative_to(ch.take.path.resolve()),
            "Keep source sealed",
        )
    score = mix(film.samples, film.clips, film.spans)
    dryhash = hashlib.sha256(
        film.samples.astype("<f8", copy=False).tobytes()
    ).hexdigest()
    selection = []
    anchors = set()
    for i in range(film.total):
        cut, n, src = film.locate(i)
        seconds = src / FPS
        take = film.takes[cut.scene].take
        actual = take.frames[take.index(seconds)]
        selection.append((film.ids.index(cut.scene), src, actual[0]))
        if n in (0, cut.frames // 2, cut.frames - 1):
            anchors.add(i)

    def draw(frame):
        return paint(film, frame)

    receipt = mux(movie, (draw(i) for i in range(film.total)), score, crf=15)
    receipt.update(scan(movie, score, film.total, anchors, reference=draw))
    decoded = decoded_audio(movie)
    receipt.update(
        edition="An editorial cut. Every shot retains source clock, scene and rate. Gaps are cuts.",
        captions="Editorial translations of the spoken requests. The full takes retain ASR partials.",
        music="Original score only in the edit. Speech at unity gain taken from ASR input packets.",
        sources={k: v.take.trace["source"] for k, v in film.takes.items()},
        alternate_camera_manifests={
            k: v.sha for k, v in film.takes.items() if v.sha is not None
        },
        shot_units="Integer frames on a 30 Hz grid. Source frame = start + rate * (program index - program_frame).",
        camera_map_le_u32_sha256=hashlib.sha256(
            np.array(selection, dtype="<u4").tobytes()
        ).hexdigest(),
        camera_map_fields=["scene_index", "source_frame", "measured_sample"],
        clip_pcm_le_float64_sha256=dryhash,
        shots=film.edits,
        cues=film.annotations,
        chapters=[
            {"scene": scene, "first": a, "stop": b}
            for scene, (a, b) in zip(film.ids, film.spans, strict=True)
        ],
        excerpts=[verify_audio(v, film.samples, decoded) for v in film.clips],
        poster=still(film, out / "trailer.webp"),
    )
    write(out / "trailer.json", receipt)
    print(
        "Verified",
        receipt["frames"],
        "frames",
        receipt["duration"],
        "seconds",
        receipt["sha256"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "cache", "data", "spec", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    export(create(args.runs, args.cache, args.data, args.spec), args.out)
