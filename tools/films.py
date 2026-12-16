"""Package three verified long takes, including their captions and CPU traces.

Provide the raw episode root, the longtake output root with a subdirectory
named for each case, and a fresh destination. No inputs are changed.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import av

from traces import LONG_TAKES, collect, dump
from streamrua.evidence import encode, save
from streamrua.integrity import digest
from streamrua.replay import require


def export(root, films, out):
    out.mkdir(parents=True, exist_ok=False)
    media = out / "media"
    data = out / "data"
    traces = data / "traces"
    media.mkdir()
    data.mkdir()
    table, hashes = {}, {}
    for key in LONG_TAKES:
        src = films / key
        info = json.loads((src / (key + ".json")).read_text())
        run = info["run"]
        require(
            re.fullmatch(r"\d{8}-\d{6}-" + key + r"-stream-[14]-[a-z0-9_-]+", run),
            "Invalid recording name",
        )
        trace = collect(root / run, key)
        hashes[key] = dump(trace, traces)
        pts = [
            round(row["begin_ns"] / 1e6) for row in trace["steps"][info["first_step"] :]
        ]
        require(
            info["case"] == key
            and info["mode"] == trace["metadata"]["mode"]
            and info["custom_success"]
            and info["frames"] == len(pts)
            and info["pts_ms"] == pts,
            "Recording and movie differ",
        )
        for ext, expected in (
            ("mp4", info["sha256"]),
            ("en.vtt", info["captions_sha256"]["en"]),
            ("zh.vtt", info["captions_sha256"]["zh"]),
        ):
            asset = src / f"{key}.{ext}"
            require(digest(asset) == expected, "Invalid asset hash")
            shutil.copyfile(asset, media / asset.name)
        with av.open(str(media / (key + ".mp4"))) as video:
            index = info["chapters"][1]["commit_step"] - info["first_step"] + 8
            frame = next(f for i, f in enumerate(video.decode(video=0)) if i == index)
            frame.reformat(width=960, height=540).to_image().save(
                media / (key + ".webp"), quality=90, method=5
            )
        save(data / (key + ".json"), info)
        table[key] = {
            k: info[k]
            for k in (
                "title",
                "duration_ms",
                "reviews",
                "chapters",
                "first_step",
                "pts_ms",
                "commands",
                "frames",
                "replicas",
                "mode",
                "run",
            )
        }
    save(traces / "manifest.json", hashes)
    (data / "films.js").write_text("window.FILMS=" + encode(table) + ";\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("films", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.episodes, args.films, args.output)
