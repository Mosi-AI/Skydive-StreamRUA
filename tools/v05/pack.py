"""Stage one accepted take and its source index for the local player."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from streamrua.bench.recorder import hashfile
from streamrua.v05.audit import demand, load
from streamrua.v05.ledger import BASE

from .display import Take


def copy(source, target):
    if not target.exists():
        with source.open("rb") as inp, target.open("xb") as dest:
            shutil.copyfileobj(inp, dest)
    demand(
        hashfile(source) == hashfile(target), "Refusing to replace a different edition"
    )


def package(source, frames, data, movies, at, dest, audit):
    t = Take(source, frames, data)
    key = t.scene
    demand(
        hashfile(audit) == t.trace["report"] and load(audit)["success"], "Wrong audit"
    )
    demand(0 <= at <= t.length, "Poster outside recorded time")
    demand(
        hashfile(data / f"{key}.webp") == t.trace["sheet"]["sha256"],
        "Wrong model input sheet",
    )
    receipt = load(movies / f"{key}.json")
    demand(
        receipt["source"] == t.trace["source"]
        and receipt["decoded_frames"] == receipt["frames"] == t.total
        and receipt["sha256"] == hashfile(movies / f"{key}.mp4")
        and receipt["pcm_correlation"] > 0.985,
        "Mismatched media receipt",
    )
    (dest / "film").mkdir(exist_ok=True, parents=True)
    (dest / "trace").mkdir(exist_ok=True, parents=True)
    (dest / "evidence").mkdir(exist_ok=True, parents=True)
    copy(audit, dest / f"evidence/{key}-{t.trace['attempt']}-audit.json")
    for ext in (".mp4", ".json"):
        name = key + ext
        copy(movies / name, dest / "film" / name)
    for ext in (".json", "-path.json", ".webp"):
        name = key + ext
        copy(data / name, dest / "trace" / name)
    path = dest / "film" / (key + ".webp")
    with path.open("xb") as out:
        t.exposure(at).save(out, "WEBP", quality=95, method=5)
    print(key, "unmarked poster from source sample", t.frames[t.index(at)][0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "frames", "data", "movies"):
        p.add_argument(key, type=Path)
    p.add_argument("--poster-sec", type=float, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--out", default=BASE / "docs/v05", type=Path)
    a = p.parse_args()
    demand(
        not a.out.resolve().is_relative_to(a.source.resolve()), "Keep recording sealed"
    )
    package(a.source, a.frames, a.data, a.movies, a.poster_sec, a.out, a.audit)
