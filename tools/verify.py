"""Verify the portable evidence without model, simulator, browser or network access."""

import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median

if __package__:
    from .chart import chart
else:
    from chart import chart

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
MEDIA = DOCS / "media"
MODES = ("serial", "stream")


def check(ok, where):
    if not ok:
        raise ValueError(f"Verification failed at {where}")


def data(name):
    return json.loads((DOCS / "data" / f"{name}.json").read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_movies():
    episodes = data("episodes")
    records = data("verification")
    by_id = {row["id"]: row for row in episodes}
    check(
        Counter(row["scene"] for row in episodes)
        == {"libero": 2, "robotwin": 2, "dojo": 2},
        "scene counts",
    )
    check(len({row["episode"] for row in episodes}) == 6, "episode identities")
    check(
        set(records)
        == set(by_id) | {"trailer"}
        == {p.stem for p in MEDIA.glob("*.mp4")},
        "movie inventory",
    )
    for key, entry in records.items():
        movie = MEDIA / f"{key}.mp4"
        check(
            movie.stat().st_size == entry["bytes"] and sha(movie) == entry["sha256"],
            movie,
        )
        for suffix in (".webp", "-still.webp"):
            check((MEDIA / (key + suffix)).read_bytes()[8:12] == b"WEBP", key)
        check(entry["same_aac_packets"] > 0 and entry["ssim"] > 0.95, key)
    total = 0
    for key, ep in by_id.items():
        log = data(key)
        check(ep["file"] == key + ".mp4" and ep["fps"] == 30, key)
        check(
            ep["frames"] == records[key]["frames"]
            and ep["source_sha256"] == records[key]["origin_sha256"],
            key,
        )
        check(log["episode"] == ep["episode"] and ep["voices"] == log["voices"], key)
        check(log["score"]["passed"] and ep["passed"], key)
        other = "zh" if ep["audio"] == "en" else "en"
        subs = (MEDIA / f"{key}.{other}.vtt").read_text(encoding="utf-8")
        check(subs.count(" --> ") == len(ep["voices"]), key + " subtitles")
        jobs = {j["seq"]: j for j in log["jobs"]}
        check(
            log["step_columns"][:6]
            == ["end_ms", "begin_ms", "sim_s", "owner", "seq", "hold"],
            key,
        )
        for job in jobs.values():
            check(
                "".join(x[1] for x in job["deltas"]) == job["raw"], key + " model text"
            )
        for command in log["commands"]:
            job = jobs[command["seq"]]
            check((command["source"] or command["line"]) in job["raw"], key + " source")
            step = log["steps"][command["step"]]
            check(
                step[3:6] == [command["version"], command["seq"], False], key + " drive"
            )
            total += 1
        for voice in ep["voices"]:
            check(voice[other] in subs, key + " translation")
            first = next(c for c in log["commands"] if c["version"] == voice["version"])
            check(log["steps"][first["step"]][1] == voice["control"], key + " control")
            check(
                voice["onset"] < voice["final"] <= voice["control"] < ep["duration_ms"],
                key + " time",
            )
    check(
        by_id["juice"]["voices"][-1]["pcm_sha256"]
        == by_id["milk"]["voices"][-1]["pcm_sha256"],
        "same request",
    )
    check(
        data("juice")["score"]["target"] != data("milk")["score"]["target"],
        "conversation outcome",
    )
    film = data("cut")
    cursor = 0
    for chapter in film["chapters"]:
        source_frames = by_id[chapter["id"]]["frames"]
        for start, source, length, speed in chapter["spans"]:
            check(start == cursor and length > 0 and speed >= 1, "cut timeline")
            check(
                0 <= source <= source + (length - 1) * speed < source_frames,
                "cut frame",
            )
            cursor += length
    check(cursor == film["frames"] == records["trailer"]["frames"], "film duration")
    check(film["source_sha256"] == records["trailer"]["origin_sha256"], "film source")
    print(
        f"docs/media · 7 video hashes OK · {sum(r['frames'] for r in records.values()):,} frames in manifest"
    )
    print(
        f"docs/data · 6 distinct runs · {total} model commands matched to raw text and control steps"
    )


def ratio(pairs):
    serial, stream = zip(*pairs)
    return 100 * (1 - median(stream) / median(serial))


def interval(rows):
    # Preserve both measurements in a layout when resampling.
    rng = Random(20261217)
    n = len(rows)
    dist = sorted(
        ratio([rows[int(n * rng.random())] for _ in range(n)]) for _ in range(100_000)
    )

    def q(p):
        i, r = divmod((len(dist) - 1) * p, 1000)
        return round(dist[i] + (dist[i + 1] - dist[i]) * r / 1000, 2)

    return [q(25), q(975)]


def check_study():
    rows = data("comparison")["pairs"]
    motion = data("movement")
    check([r["seed"] for r in rows] == list(range(16, 28)), "pair seeds")
    check(
        len({r[g]["episode"] for r in rows for g in MODES}) == 24,
        "paired run identities",
    )
    check(motion["sample_ms"] == 20 and motion["original_hz"] == 250, "sampling")
    with (DOCS / "data/timings.csv").open(newline="", encoding="utf-8") as file:
        table = list(csv.DictReader(file))
    check(len(table) == 24, "timing rows")
    for i, row in enumerate(rows):
        for j, group in enumerate(MODES):
            record, flat = row[group], table[2 * i + j]
            check(record["passed"] and record["stale"] == 0, record["episode"])
            check(
                record["recognition"]
                <= record["acceptance"]
                <= record["move"]
                <= record["control"]
                < record["turn"],
                "clock order",
            )
            check(
                abs(record["control"] - record["control_ns_from_onset"] / 1e6) < 0.001,
                "control conversion",
            )
            check(
                record["episode"] == flat["episode"]
                and int(flat["seed"]) == row["seed"],
                "CSV pair",
            )
            check(
                group == flat["method"] and row["lang"] == flat["language"],
                "CSV conditions",
            )
            check(
                ("left" if row["reverse"] else "right") == flat["new_bin"],
                "CSV direction",
            )
            check(
                flat["task_passed"] == "True" and flat["stale_starts"] == "0",
                "CSV outcomes",
            )
            for k, column in zip(
                ("recognition", "move", "control", "turn"),
                ("asr", "first_move", "control", "direction"),
            ):
                check(record[k] == float(flat[column + "_ms"]), column)
            trace = motion["samples"][str(row["seed"])][group]
            check(
                len(trace) == 551 and trace[0] == 0 and all(map(math.isfinite, trace)),
                "motion samples",
            )
            check(min(trace) < -10 and trace[-1] > min(trace) + 20, "measured reversal")
    results = [(r["serial"]["control"], r["stream"]["control"]) for r in rows]
    check(all(y < x for x, y in results), "pair gains")
    check(sum(y <= 0.7 * x for x, y in results) == 7, "30% threshold")
    bounds = interval(results)
    check(
        round(ratio(results), 2) == 33.43 and bounds == [26.03, 40.77],
        "primary estimate",
    )
    med = [median(r[g]["control"] for r in rows) / 1000 for g in MODES]
    print(
        f"12 RoboTwin pairs · {med[0]:.3f} → {med[1]:.3f} s · {ratio(results):.2f}% reduction · 95% interval {bounds}"
    )
    for name, design in data("other-pairs").items():
        edits = [edit["onset"] for r in design["pairs"] for edit in r["edits"]]
        check(
            len(design["pairs"]) == 8
            and len(edits) == {"twin-repeat": 8, "dojo-browser": 16}[name],
            name,
        )
        check(
            round(ratio(edits), 2)
            == {"twin-repeat": 22.68, "dojo-browser": 14.69}[name],
            name,
        )
        check(
            [sum(p["passed"][g] for p in design["pairs"]) for g in (0, 1)]
            == design["complete"],
            name,
        )
        print(f"{name} · {len(edits)} edits · {ratio(edits):.2f}% reduction")
    for lang in ("zh", "en"):
        svg = (DOCS / f"ui/comparison.{lang}.svg").read_text(encoding="utf-8")
        check(svg == chart(rows, lang == "zh"), "README chart " + lang)


def check_docs():
    for path in ROOT.glob("*.md"):
        body = path.read_text(encoding="utf-8")
        links = re.findall(r'\]\(([^)]+)\)|(?:src|href)="([^"]+)"', body)
        for link in links:
            url = link[0] or link[1]
            if url.startswith(("https://", "#")):
                continue
            target = (ROOT / re.split("[?#]", url)[0]).resolve()
            check(
                target.is_relative_to(ROOT) and target.exists(), f"{path.name} → {url}"
            )
        if path.name.startswith("README"):
            check("127.0.0.1" not in body.split("```bash")[0], path.name)
            library = json.loads(
                (DOCS / "v05/demos/library.json").read_text(encoding="utf-8")
            )
            locale = "en" if path.name == "README.en.md" else "zh"
            check(
                "docs/v05/breakfast/breakfast.mp4?raw=true" in body
                and "docs/v05/demos/hero.webp" in body
                and f"docs/v05/demos/architecture.{locale}.svg" in body
                and f"docs/v05/demos/performance.{locale}.svg" in body,
                path.name,
            )
            for key in library["available"]:
                prefix = f"docs/v05/demos/{key}/"
                check(
                    all(
                        prefix + asset in body
                        for asset in (
                            "replay.mp4?raw=true",
                            "poster.webp",
                            "trace.json",
                            "audit.json",
                        )
                    ),
                    f"{path.name} → {key}",
                )
    for name in ("speech", "plain", "dojo-brief"):
        directory = DOCS / "v04" / name
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for filename, rec in manifest["files"].items():
            check(sha(directory / filename) == rec["sha256"], filename)
    print("Local Markdown links, README charts and speech fixtures OK")


if __name__ == "__main__":
    check_movies()
    check_study()
    check_docs()
