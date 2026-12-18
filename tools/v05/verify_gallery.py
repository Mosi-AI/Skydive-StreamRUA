"""Verify portable playback and policy lineage using only Python's standard library."""

from __future__ import annotations

import hashlib
import math
from itertools import pairwise

from streamrua.actions.speech import read_pcm
from streamrua.bench.recorder import hashfile
from streamrua.v05.audit import demand, load
from streamrua.v05.catalog import DEMOS
from streamrua.v05.timing import duration, shared, union

from .paired import ORDER, compute


def verify_artifacts(root, key):
    feature = key == "breakfast"
    path = root / key if feature else root / "demos" / key
    mp4 = path / ("breakfast.mp4" if feature else "replay.mp4")
    poster = path / ("cover.webp" if feature else "poster.webp")
    trace, film, audit = [
        load(path / f"{stem}.json") for stem in ("trace", "film", "audit")
    ]
    demand(
        film["source"] == audit["source"] and film["attempt"] == audit["attempt"]
        if feature
        else film["source"] == audit["source"] == trace["source"]
        and film["attempt"] == 1,
        "Wrong film receipt",
    )
    demand(
        mp4.stat().st_size == film["bytes"]
        and hashfile(mp4) == film["sha256"]
        and poster.read_bytes()[8:12] == b"WEBP"
        and film["fps"] == 30
        and film["speed"] == 1
        and [film["width"], film["height"]] == [1920, 1080]
        and math.ceil(trace["length"] * 30) + 1
        == film["frames"]
        == film["validation"]["decoded_frames"]
        and film["validation"]["pcm_correlation"] > 0.985,
        "Film digest, clock or audio mismatch",
    )
    voices = trace["audio"]
    demand(len(voices) == (8 if feature else len(DEMOS[key].clips)), "Speech count")
    for i, v in enumerate(voices, 1):
        demand(
            i == v["v"]
            and v["start"] <= v["onset"] <= v["final"]
            and [v["start"], v["end"]] == trace["voice"][i - 1],
            "Speech timeline",
        )
        clip = (
            root / "voice" / "breakfast" / f"{i}.wav"
            if feature
            else DEMOS[key].clips[i - 1]
        )
        pcm = read_pcm(clip)
        if not feature:
            demand(
                hashlib.sha256(pcm).hexdigest() == v["pcm_sha256"],
                "Wrong original audio",
            )
        demand(abs(v["end"] - v["start"] - len(pcm) / 32000) < 1e-6, "Audio duration")

    jobs = {q["seq"]: q for q in trace["models"]}
    moves = {(a["seq"], a["index"]): a for a in trace["actions"]}
    demand(
        len(moves) == len(trace["actions"]) and len(jobs) == len(trace["models"]),
        "Duplicate policy event",
    )
    for q in jobs.values():
        demand(q["image_step"] <= q["step"], "Image from the future")
        for rgb in (q["rgb"], q["first_rgb"]):
            if rgb:
                demand(
                    len(rgb) == 64
                    and all(ch in "0123456789abcdef" for ch in rgb)
                    and (path / "views" / (rgb + ".webp")).is_file(),
                    "Missing RGB",
                )
        previous = q["start"]
        for t, chunk in q["deltas"]:
            demand(chunk and previous <= t <= q["end"], "Out-of-order policy stream")
            previous = t
        demand(
            "".join(text for t, text in q["deltas"]) == q["raw"],
            "Incomplete policy text",
        )
        for v in voices:
            demand(
                (v["text"] in q["prompt"]) == (v["v"] <= q["v"])
                and (v["v"] > q["v"] or v["final"] <= q["start"]),
                "Speech provenance",
            )

    def line(a):
        q = jobs[a["seq"]]
        raw = [s.strip() for s in q["raw"].splitlines() if s.strip()]
        return (
            raw[0] in ("REPLACE", "APPEND")
            and q["v"] == a["v"]
            and raw[a["index"] + 1] == a["raw"]
            and q["start"] <= a["start"] < a["end"]
            and (feature or a["raw"].removeprefix("GUARD ") == a["absolute"])
        )

    demand(all(map(line, moves.values())), "Missing or altered source action")

    recorded = set()
    packets = trace["packets"]
    for step, r in enumerate(packets):
        demand(
            r[0] == step
            and len(r[2]) == 3
            and len(r[4]) in (6, 7)
            and all(math.isfinite(u) for u in [*r[2], r[3], *r[4]]),
            "Encoder sample",
        )
        if r[7]:
            continue
        cmd = moves[r[5], r[6]]
        demand(cmd["start"] <= r[1] <= cmd["end"], "Control outside action")
        if not feature:
            demand(
                cmd["v"] == r[8] and cmd["start"] <= r[9] <= r[10] <= r[1],
                "Wrong owner or solver clock",
            )
        recorded.add((r[5], r[6]))
    demand(
        recorded == set(moves) and all(a[1] < b[1] for a, b in pairwise(packets)),
        "Missing ticks",
    )
    demand(
        trace["model"]
        == union((max(0, q["start"]), q["end"]) for q in jobs.values() if q["end"] > 0),
        "Model track",
    )
    actual = duration(shared(trace["model"], trace["motion"]))
    demand(abs(actual - trace["metrics"]["overlap_s"]) < 1e-7, "Incorrect intersection")
    if not feature:
        checks = audit["score"]["checks"]
        demand(
            checks
            and all(isinstance(value, bool) for value in checks.values())
            and audit["success"] is audit["score"]["success"] is all(checks.values()),
            "Task outcome does not match the recorded checks",
        )
        demand(
            audit["metrics"] == trace["metrics"]
            and audit["evidence"]["executed"] == len(moves)
            and audit["evidence"]["verified_controls"]
            == sum(not r[7] for r in packets),
            "Evidence summary mismatch",
        )
    return {
        "key": key,
        "passed": audit["success"],
        "duration": film["duration"],
        "actions": len(moves),
        "overlap_s": round(actual, 3),
    }


def verify(root):
    manifest = load(root / "demos/library.json")
    names = manifest["available"]
    demand(
        names == list(ORDER) and set(names) == set(DEMOS),
        "Incomplete gallery or unexpected demo order",
    )
    results = [verify_artifacts(root, k) for k in ("breakfast", *names)]
    demand(
        manifest.get("outcomes") == {r["key"]: r["passed"] for r in results[1:]},
        "Gallery outcome labels do not match the physical audits",
    )
    demand(
        {r["key"]: r["duration"] for r in results[1:]} == manifest["durations"]
        and results[0]["duration"] == manifest["feature"],
        "Gallery durations",
    )
    demand(
        compute(root.parent) == load(root / "demos/comparison.json"),
        "Changed paired results",
    )
    return results


if __name__ == "__main__":
    from .paired import DOCS

    results = verify(DOCS / "v05")
    for result in results:
        outcome = "pass" if result["passed"] else "incomplete"
        print(
            f"{result['key']} · {result['duration']:.2f} s · "
            f"{result['actions']} traced actions · {outcome}"
        )
    demos = results[1:]
    print(
        f"All replay evidence verified · {len(demos)} named demos excluding breakfast · "
        f"{sum(r['actions'] for r in demos)} traced actions · "
        f"{sum(r['passed'] for r in demos)}/{len(demos)} passed physics checks"
    )
