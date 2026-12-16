"""Audit a clean local candidate with Python 3.10+. No GPU, git server or network."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import showcase_audio
from tools.browser_measure import audit_browser, presentation
from tools.check_pairs import audit, require
from tools.tables import refresh

DOCS = ROOT / "docs"
DATA = DOCS / "data"
MEDIA = DOCS / "media"
DEMOS = {f"D{i:02d}" for i in range(1, 11)}
LONG = {"story", "inspection", "boomerang"}
LABELS = (
    DEMOS
    | LONG
    | {"straight", "cut", "D01-late", "D10-serial-1", "D10-event-1", "D10-stream-1"}
)
BINARY = {".gz", ".mp4", ".png", ".webp", ".wav", ".ttf"}
IGNORED = {
    ".git",
    ".local",
    ".venv",
    ".ruff_cache",
    ".pytest_cache",
    "node_modules",
    "__pycache__",
    "runs",
    "logs",
    "browser-run",
    "build",
    "dist",
}
PRIVATE = re.compile(
    r"(?<![\w.])/(?:home|Users|mnt|share|root)/[\w.-]+/"
    r"|GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?:gh[pousr]_|github_pat_|hf_)[A-Za-z0-9_]{24,}"
    r"|(?:https?|ssh)://[^/\s]+:[^/\s]+@"
    r"|\b(?:sk|sk-proj)-[A-Za-z0-9_-]{30,}"
)


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def embedded(name, variable):
    """Only JSON literals are valid in the local-file data scripts."""
    raw = (DATA / name).read_text().strip()
    prefix = f"window.{variable}="
    require(raw.startswith(prefix) and raw.endswith(";"), name)
    return json.loads(raw[len(prefix) : -1])


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        self.urls.extend(
            val for key, val in attrs if val and key in ("src", "href", "poster")
        )


def check_links(path, text):
    if path.suffix == ".html":
        parser = Links()
        parser.feed(text)
        links = parser.urls
    elif path.suffix == ".css":
        links = re.findall(r"\burl\(['\"]?([^)'\"\s]+)", text)
    elif path.suffix == ".md":
        links = re.findall(r"\]\(([^)\s]+)\)", text)
    else:
        return
    for link in links:
        url = urlsplit(link)
        if url.scheme in ("http", "https", "mailto", "data") or not url.path:
            continue
        target = (path.parent / unquote(url.path)).resolve()
        require(
            not url.netloc and target.is_relative_to(ROOT) and target.exists(),
            f"Broken local link in {path.relative_to(ROOT)}: {link}",
        )


def reviewed_binary(path):
    if path.is_relative_to(DATA / "camera"):
        from tools.check_camera import webp

        return webp(path)
    if path.parent == DATA / "voice-v03":
        name = path.relative_to(DOCS).as_posix()
        return bool(showcase_audio.VOICE_PATH.fullmatch(name))
    if path.parent == MEDIA:
        return path.suffix in (".png", ".mp4", ".webp")
    if path.parent == DATA / "probes/held":
        return path.name in {
            "request-121.png",
            "before-switch-131.png",
            "final-231.png",
        }
    if path.parent in (DATA / "inputs", DATA / "layout-inputs", DATA / "gpu-inputs"):
        return path.suffix == ".png" and bool(re.fullmatch("[0-9a-f]{64}", path.stem))
    if path.parent == DATA / "review":
        return path.suffix == ".webp" and bool(re.fullmatch("[0-9a-f]{64}", path.stem))
    if path.parent == DATA / "traces":
        return path.name in {label + ".json.gz" for label in LABELS}
    return path in {
        ROOT / "assets/zh-correction-01.wav",
        ROOT / "assets/relay/v2.wav",
        ROOT / "assets/relay/v3.wav",
        DOCS / "fonts/DM-Sans.ttf",
        DOCS / "fonts/SkydiveHan.ttf",
        DATA / "intervals.json.gz",
        DATA / "probes/display.json.gz",
        DATA / "probes/display-135-1.json.gz",
        DATA / "probes/display-135-2.json.gz",
        DATA / "probes/display-135-short.json.gz",
    }


def inspect_tree():
    total = 0
    if (ROOT / ".git").exists():
        paths = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files", "-z"]
        ).decode()
        require(
            not any(IGNORED.intersection(Path(p).parts) for p in paths.split("\0")),
            "Tracked local runtime, cache or private output",
        )
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [p for p in dirs if p not in IGNORED]
        for name in files + dirs:
            path = Path(base) / name
            rel = path.relative_to(ROOT)
            require(not path.is_symlink(), f"Symlink: {rel}")
            if path.is_dir() or rel == Path(".git"):
                continue
            require(
                path.is_file() and path.stat().st_size < 95 * 2**20,
                f"Unexpected file: {rel}",
            )
            require(
                not name.startswith(".env")
                and path.suffix
                not in {
                    ".log",
                    ".jsonl",
                    ".npz",
                    ".pkl",
                    ".zip",
                    ".pth",
                    ".ckpt",
                    ".pt",
                    ".onnx",
                    ".safetensors",
                    ".key",
                    ".pem",
                    ".tar",
                    ".partial",
                    ".mp3",
                    ".flac",
                }
                and not name.startswith("id_ed25519"),
                f"Private or raw artifact: {rel}",
            )
            total += 1
            if path.suffix in BINARY:
                require(reviewed_binary(path), f"Unreviewed binary: {rel}")
            if path.suffix in BINARY - {".gz"}:
                continue
            text = (
                gzip.decompress(path.read_bytes()).decode("utf8")
                if path.suffix == ".gz"
                else path.read_text(encoding="utf8")
            )
            require(not PRIVATE.search(text), f"Possible private material in {rel}")
            check_links(path, text)
    return total


def media_check():
    manifest = read("media-sha256.json")
    files = {p.name for p in MEDIA.iterdir()}
    require(
        files == set(manifest), f"Unexpected or missing media: {files ^ set(manifest)}"
    )
    for name, expected in manifest.items():
        require(sha(MEDIA / name) == expected, name)
    for name in DEMOS | LONG | {"streamrua", "stage-D05", "stage-D07", "stage-D08"}:
        require(name + ".mp4" in manifest, name)
    require(
        sha(ROOT / "assets/zh-correction-01.wav")
        == "3261808925c5c50cfa468705ce1880824f34c352def6fd5180cee11993fd5689",
        "Speech fixture",
    )
    require(
        sha(DOCS / "fonts/DM-Sans.ttf")
        == "8cd08d97e89c24d0aa92edd2f0f4c8ee6195eee9b7c9f154865a58b02f0c1c0d",
        "Font",
    )
    require(
        sha(DOCS / "fonts/SkydiveHan.ttf")
        == "640b05c5c40e713c18b4e453d6e847c62639cec52140362eb7040de163434c5a"
        and sha(DOCS / "fonts/notosanssc-OFL.txt")
        == "1c05c68c34f9708415aada51f17e1b0092d2cea709bf4a94cd38114f9e73d7d9",
        "Han fallback and license",
    )
    checks = read("film.json")["checks"]
    for label, entry in checks.items():
        name = "streamrua" if label == "film" else label
        require(
            entry["sha256"] == manifest[f"{name}.mp4"]
            and entry["max_pts_drift_ms"] == 0,
            label,
        )
    for label in LONG:
        film = read(label + ".json")
        require(
            film["sha256"] == manifest[f"{label}.mp4"]
            and film["max_pts_drift_ms"] == 0,
            label,
        )
        for lang in ("en", "zh"):
            require(
                film["captions_sha256"][lang] == manifest[f"{label}.{lang}.vtt"], label
            )
    playback = read("playback.json")
    films = playback["movies"]
    require(
        {key + ".mp4" for key in films} == {k for k in manifest if k.endswith(".mp4")}
        and playback["frames"] == sum(r["frames"] for r in films.values())
        and playback["audio_tracks"] == sum(bool(r["audio"]) for r in films.values()),
        "Playback report coverage",
    )
    from streamrua.camera.audit import load_public
    from tools.stream_clock import verify as verify_stream

    current = showcase_audio.current_films(DOCS)
    showcase_audio.check_report(current, films, manifest)
    mixed = load_public("mixed")
    for real in (False, True):
        clock = verify_stream(mixed, real)
        for suffix in ("", "-en"):
            movie = films["legacy-camera-stream" + ("-real" if real else "") + suffix]
            require(
                movie["frames"] == len(clock["frames"])
                and movie["audio"]["starts_ms"] == [s["at"] for s in clock["speech"]]
                and len(movie["audio"]["correlations"]) == 2
                and min(movie["audio"]["correlations"]) > 0.975,
                "ASR input or camera timing",
            )
    narrated = read("inside.json")
    require(
        films["inside"]["frames"] == narrated["frames"]
        and films["inside"]["audio"]["spoken_cues"] == len(narrated["cues"])
        and films["inside"]["audio"]["correlation"] > 0.98,
        "Narration verification",
    )
    return len(manifest)


def stage_check(label, stage, trace, digest):
    """Require both camera angles to show the same controls at the same times."""
    rows = trace["steps"]
    chain = hashlib.sha256()
    for row in rows:
        chain.update(bytes.fromhex(row["state_sha256"]))
    require(
        stage["run"] == trace["run"]
        and stage["states_verified"] == len(rows)
        and stage["state_chain_sha256"] == chain.hexdigest()
        and stage["first"] == 13
        and stage["last"] == len(rows) - 1
        and stage["frames"] == len(rows) - 13
        and 0 <= stage["max_pts_error_ms"] <= 0.5
        and [v[:2] for v in stage["samples"]]
        == [[round(r["begin_ns"] / 1e6), r["step"]] for r in rows[13:]]
        and stage["trace_sha256"] == digest
        and stage["poster_sha256"] == sha(MEDIA / f"stage-{label}.png")
        and stage["video_sha256"] == sha(MEDIA / f"stage-{label}.mp4"),
        f"Camera alignment {label}",
    )


def trace_check(decisions):
    from tools.contacts import summarize

    traces = read("traces/manifest.json")
    sensors = read("probes/contacts.json")
    samples = sensors["rows_ns"]
    require(
        sensors["traces"] == traces
        and set(samples) == set(traces)
        and sensors["summary"] == summarize(samples),
        "Contact reader comparison",
    )
    sources = read("selection.json")
    reports = read("episodes.json")
    videos = embedded("viewer.js", "EPISODES")
    films = embedded("films.js", "FILMS")
    stages = embedded("stage.js", "STAGE")
    require(set(traces) == LABELS == set(decisions["episodes"]), "Missing trace")
    require(set(reports) == set(sources) == LABELS - LONG, "Incomplete case reports")
    require(
        set(videos) == DEMOS
        and set(films) == LONG
        and set(stages) == {"D05", "D07", "D08"},
        "Incomplete gallery",
    )
    for label, digest in traces.items():
        path = DATA / "traces" / f"{label}.json.gz"
        episode = decisions["episodes"][label]
        require(digest == sha(path) == episode["trace_sha256"], f"{label} digest")
        trace = json.loads(gzip.decompress(path.read_bytes()))
        require(len(samples[label]) == len(trace["steps"]), "Missing contact timings")
        require(trace["label"] == label and trace["metadata"]["policy"] == "arm", label)
        run = episode["run"]
        require(trace["run"] == run and episode["policy"] == "arm", label)
        if label in LONG:
            require(films[label]["run"] == read(f"{label}.json")["run"] == run, label)
        else:
            require(
                reports[label]["case_pass"]
                and reports[label]["run"] == run == sources[label].split("/")[-1],
                label,
            )
        if label in stages:
            stage_check(label, stages[label], trace, digest)
        if label in videos:
            require(videos[label]["run"] == run, label)
    return len(traces)


def stock_check(decisions):
    stock = read("stock.json")
    summary = stock["summary"]
    weights = json.loads((ROOT / "requirements/weights.json").read_text())[
        "model.safetensors"
    ]["sha256"]
    require(
        decisions["weights_sha256"] == summary["weights_sha256"] == weights,
        "4B weight digest",
    )
    pairs = {(r["run"], r["seq"]): r for r in stock["pairs"]}
    require(len(pairs) == len(stock["pairs"]), "Duplicate prediction")
    models = generated = count = 0
    for ep in decisions["episodes"].values():
        for c in ep["commands"]:
            if c["kind"] == "control":
                require(
                    c["source"] == "control" and c["instruction"] == "Pause",
                    "Unknown bypass",
                )
                continue
            models += 1
            key = (ep["run"], c["seq"])
            pair = pairs.pop(key)
            require(
                c["version"] == pair["version"]
                and c["rgb_sha256"] == pair["rgb_sha256"],
                key,
            )
            require(
                pair["same_choice"]
                and pair["same_raw"]
                and pair["max_logit_delta"] == 0,
                key,
            )
            program = c.get("program")
            if not program:
                require(pair["tokens"] == 0 and "saved_ids" not in pair, key)
                continue
            require(
                pair["exact"]
                and pair["text_matches"]
                and pair["saved_ids"] == pair["generated_ids"],
                key,
            )
            require(
                len(pair["saved_ids"])
                == pair["matched"]
                == pair["tokens"]
                == program["tokens"],
                key,
            )
            require(
                hashlib.sha256(program["prompt"].encode()).hexdigest()
                == pair["prompt_sha256"],
                key,
            )
            generated += 1
            count += pair["tokens"]
    require(
        not pairs
        and summary["visual"]
        == models
        == summary["visual_matches"]
        == summary["raw_matches"]
        == decisions["counts"]["model"],
        "Visual coverage",
    )
    require(
        generated == summary["generated"] == summary["exact"]
        and count == summary["tokens"] == summary["matches"],
        "Token coverage",
    )
    return dict(visual=models, motion=generated, tokens=count)


def ledger_check():
    ledger = read("attempts.json")
    website = embedded("attempts.js", "RUN_LOG")
    with (DATA / "attempts.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))

    def tally(group):
        totals = Counter(r["outcome"] for r in group)
        return dict(
            started=len(group),
            native=sum(r["native_milk"] == "True" for r in group),
            **{k: totals[k] for k in ("pass", "fail", "startup", "untriggered")},
        )

    require(tally(rows) == ledger["totals"] == website["totals"], "Start ledger")
    require(
        ledger["by_case"]
        == website["by_case"]
        == {
            c: tally([r for r in rows if r["case"] == c])
            for c in {r["case"] for r in rows}
        },
        "Case ledger",
    )
    require(
        len({r["run"] for r in rows}) == len(rows) == len(website["runs"]),
        "Duplicate start",
    )
    replay = ledger["episodes"]
    require(
        set(replay) == {r["run"] for r in rows if r["outcome"] != "startup"},
        "Replay ledger",
    )
    for row, visible in zip(rows, website["runs"]):
        require(all(row[k] == v for k, v in visible.items()), row["run"])
        if row["revision_window_max_ms"]:
            require(
                float(row["revision_window_max_ms"])
                <= float(row["full_control_max_ms"]),
                row["run"],
            )
        if row["run"] in replay:
            s = replay[row["run"]]
            require(s["case_pass"] == (row["outcome"] == "pass"), row["run"])
            require(
                s["replay"]["rendered"]
                == int(row["raw_frames"])
                == int(row["rerendered_frames"])
                == s["steps"] + 1,
                row["run"],
            )
            require(
                s["replay"]["recomputed_controls"] == int(row["replayed_controls"]),
                row["run"],
            )
    for out, field in (("controls", "recomputed_controls"), ("rerendered", "rendered")):
        require(website[out] == sum(s["replay"][field] for s in replay.values()), field)
    return ledger["totals"]


def check_prediction(pred, query, model):
    import math
    from streamrua.program import motion_goal
    from tools.origin import decode, EOS
    from tools.prompts import motion, visual

    profile = {
        "Fast-RUA-4B-SFT": "4b",
        "Fast-RUA-9B-SFT": "9b",
        "Fast-RUA-Qwen4-35B-A3B-SFT": "35b",
    }[model]
    text, choices = visual(query, profile)
    logits = pred["logits"]
    require(
        hashlib.sha256(text.encode()).hexdigest() == pred["prompt_sha256"]
        and set(logits) == set(choices)
        and all(math.isfinite(score) for score in logits.values()),
        "Visual prompt or choices",
    )
    first, second = sorted(logits, key=logits.get, reverse=True)[:2]
    gap = logits[first] - logits[second]
    require(
        pred["margin"] == gap and pred["selected"] == (first if gap >= 1.5 else "0"),
        "Visual selection",
    )
    moves = bool(motion_goal(query, pred["selected"]))
    require(
        all(
            (key in pred) == moves
            for key in ("text", "generated_ids", "motion_prompt_sha256")
        ),
        "Motion fields",
    )
    if moves:
        expected = motion(query, pred["selected"], profile)
        require(
            hashlib.sha256(expected.encode()).hexdigest()
            == pred["motion_prompt_sha256"],
            "Motion prompt",
        )
        ids = pred["generated_ids"]
        require(
            ids and ids[-1] == EOS and decode(ids) == pred["text"],
            "Arm tokens",
        )


def layout_check(study, weights, model="Fast-RUA-4B-SFT", dtype="torch.float32"):
    """Check every paired input and the recorded model text before CPU replay."""
    from tools.layouts import INSTRUCTION, TRIALS, check_timing
    from streamrua.program import parse

    require(
        study["weights_sha256"] == weights
        and study["device"] == "cpu"
        and study["model"] == model
        and study["dtype"] == dtype
        and study["threads"] == 6,
        "Layout model",
    )
    check_timing(study)
    media = study["media"]
    inputs = study["images"]
    folder = DATA / "layout-inputs"
    require(
        set(inputs)
        == {k for t in study["trials"] for k in t["rgb_sha256"]}
        == {file.stem for file in folder.iterdir()},
        "Layout input coverage",
    )
    for k, expected in inputs.items():
        require(
            re.fullmatch(r"[0-9a-f]{64}", k) and sha(folder / (k + ".png")) == expected,
            "Layout input PNG",
        )
    sha_by_name = read("media-sha256.json")
    require(
        set(media) == {r["trajectory_sha256"] for r in study["trials"]}, "Layout films"
    )
    previous = None
    matched = 0
    for (seed, rev), r in zip(TRIALS, study["trials"], strict=True):
        require((r["seed"], r["reverse"]) == (seed, rev), "Missing layout trial")
        q, pred = r["query"], r["prediction"]
        require(
            q["instruction"] == INSTRUCTION
            and q["held"] is None
            and q["previous"] == ""
            and q["version"] == 1,
            "Changed layout goal",
        )
        if rev:
            a, b = q["measurements"], previous["query"]["measurements"]
            require(
                a == dict(b, cartons=b["cartons"][::-1])
                and r["proposals"] == previous["proposals"][::-1]
                and r["rgb_sha256"] == [previous["rgb_sha256"][i] for i in (0, 2, 1)],
                "Layout pair inputs",
            )
            matched += r["trajectory_sha256"] == previous["trajectory_sha256"]
        else:
            previous = r
        check_prediction(pred, q, model)
        film = media[r["trajectory_sha256"]]
        require(
            sha_by_name[film["file"]] == film["sha256"]
            and film["hz"] == 20
            and film["frames"] == r["steps"] + 1
            and film["starts"] == sorted(set(film["starts"]))
            and len(film["phases"]) == len(film["starts"])
            and all(12 < step <= r["steps"] for step in film["starts"]),
            "Layout movie",
        )
        if r["passed"]:
            require(
                r["stable"]
                and r["held_steps"] >= 5
                and r["lift_mm"] >= 80
                and r["libero_success"]
                and r["other_untouched"]
                and not r["error"],
                "Layout outcome",
            )
            calls = [parse(line) for line in pred["text"].splitlines()]
            require(
                len(film["starts"]) == len(calls) - 1
                and calls[-1].op == "end"
                and r["proposals"][int(pred["selected"]) - 1]["body"] == "milk_1",
                "Layout calls",
            )
    return dict(
        trials=len(TRIALS),
        passed=sum(r["passed"] for r in study["trials"]),
        same_trajectory_pairs=matched,
    )


def branch_check(study, data, *, media=MEDIA):
    """Bind six physical runs to the real D04/D05 observations and generated lines."""
    from streamrua.program import parse
    from tools.branches import CARTONS, EDITS, LAG, REFERENCE, order, outcome
    from tools.layouts import trial_digest

    trials = study["trials"]
    require(
        study["model"] == "Fast-RUA-4B-SFT"
        and study["weights_sha256"] == data["weights_sha256"]
        and study["device"] == "cpu"
        and study["dtype"] == "torch.float32"
        and study["lag_steps"] == LAG
        and len(trials) == len(order())
        and set(study["media"]) == {f"{k}-{op}" for k, op in order()},
        "Unexpected branch study",
    )
    common, paths = {}, set()
    total = 0
    for (held, edit), r in zip(order(), trials, strict=True):
        case, step = REFERENCE[held]
        physical = data["episodes"][case]["commands"]
        movie = study["media"][f"{held}-{edit}"]
        require(
            (r["held"], r["edit"]) == (held, edit)
            and len(r["requests"]) == len(physical) == len(movie["cpu_times"]) == 2
            and r["passed"]
            and "error" not in r
            and not r["stalls"]
            and outcome(r["objects"], r["native"], held, edit),
            "Branch order or outcome",
        )
        require(
            movie["file"] == f"branch-{held}-{edit}.mp4"
            and movie["sha256"] == sha(media / movie["file"])
            and movie["first"] == step
            and movie["frames"] == r["steps"] - step + 1
            and movie["hz"] == 20
            and all(
                re.fullmatch(r"[a-f0-9]{64}", r[k])
                for k in ("trajectory_sha256", "frames_sha256", "common_sha256")
            ),
            "Branch film",
        )
        paths.add(r["trajectory_sha256"])
        starts = r["starts"]
        require(
            starts
            and starts[0]["step"] == 13
            and starts[-1]["step"] <= r["steps"]
            and all(
                a["step"] < b["step"] and a["seq"] <= b["seq"]
                for a, b in zip(starts, starts[1:])
            ),
            "Non-monotone branch controls",
        )
        require(
            {line["seq"] for line in starts} == {1, 2}
            and r["before"]["step"] == step + LAG,
            "Wrong branch handover",
        )
        first = [line for line in starts if line["seq"] == 1]
        prefix = (r["common_sha256"], r["before"], first, r["requests"][0])
        require(common.setdefault(held, prefix) == prefix, "Different control prefix")
        join = r["join"]
        if join is None:
            require(
                edit == "keep"
                and first[-1]["phase"] == "carry"
                and first[-1]["call"] == starts[len(first)]["call"],
                "Unexplained missing join",
            )
        else:
            require(
                join["start"]
                == [r["before"][k] for k in ("eef", "velocity", "acceleration")]
                and max(join["start_errors"] + join["end_errors"]) < 1e-8,
                "Discontinuous branch handover",
            )
        for version, (req, source, clocks) in enumerate(
            zip(r["requests"], physical, movie["cpu_times"], strict=True), 1
        ):
            query, pred = req["query"], req["prediction"]
            expected = {
                k: source[k]
                for k in ("version", "held", "paused", "previous", "measurements")
            }
            expected["seq"] = version
            expected["instruction"] = (
                source["instruction"] if version == 1 else EDITS[held][edit]
            )
            require(
                query == expected
                and req["held"] == (None if version == 1 else CARTONS[held])
                and all(
                    req[k] == source[k]
                    for k in ("step", "proposals", "state_sha256", "rgb_sha256")
                )
                and req["step"] == (12 if version == 1 else step),
                "Branch observation differs from the reference",
            )
            check_prediction(pred, query, study["model"])
            require(
                clocks["result_sha256"] == trial_digest(req)
                and 0 < clocks["forward_ns"] <= clocks["visual_ns"]
                and clocks["generation_ns"] > 0,
                "Branch inference clocks",
            )
            calls = [parse(line).data() for line in pred["text"].splitlines()]
            active = [s for s in starts if s["seq"] == version]
            require(
                active
                and active[0]["step"] == (13 if version == 1 else step + LAG + 1)
                and len(active) < len(calls)
                and calls[-1]["op"] == "end"
                and all(
                    line["index"] == i and line["call"] == calls[i]
                    for i, line in enumerate(active)
                ),
                "Branch program and controls differ",
            )
            if version == 1:
                require(
                    pred["text"] == source["program"]["text"]
                    and pred["selected"] == source["selected"],
                    "Changed pickup",
                )
            else:
                current = query["held"]
                target = {
                    "keep": str(current),
                    "return": "3",
                    "swap": str(3 - current),
                }[edit]
                require(
                    pred["selected"] == target and len(active) == len(calls) - 1,
                    "Branch did not execute the complete requested program",
                )
            total += len(pred["generated_ids"])
    require(len(paths) == len(trials), "Repeated branch trajectory")
    return dict(
        trials=len(trials),
        observations=len(common),
        steps=sum(t["steps"] for t in trials),
        tokens=total,
    )


def late_check(study, weights, model="Fast-RUA-4B-SFT", dtype="torch.float32"):
    """Audit the offline delays separately from the wall-clock reference trials."""
    from tools.check_pairs import PLAN
    from tools.late import CASES, LAG, order
    from streamrua.program import parse

    plans = {c["id"]: c["events"] for c in PLAN["cases"] if c["id"] in CASES}
    require(
        study["device"] == "cpu"
        and study["model"] == model
        and study["dtype"] == dtype
        and study["weights_sha256"] == weights
        and study["lag_steps"] == LAG
        and len(study["trials"]) == len(order()),
        "Late-edit study identity",
    )
    passed = untriggered = generated = 0
    for expected, r in zip(order(), study["trials"], strict=True):
        case, phase, limit = expected
        events = plans[case]
        require(
            (r["case"], r["phase"], r["limit_mm"]) == expected, "Late-edit trial order"
        )
        require(
            re.fullmatch(r"[0-9a-f]{64}", r["trajectory_sha256"]),
            "Late-edit trajectory",
        )
        missed = r.get("error") == "untriggered"
        requests = r["requests"]
        require(len(requests) == (1 if missed else 2), "Missing late-edit request")
        for version, request in enumerate(requests, 1):
            q, pred = request["query"], request["prediction"]
            require(
                q["seq"] == q["version"] == version
                and not q["paused"]
                and (version != 1 or q["held"] is request["held"] is None)
                and q["instruction"] == events[version - 1]["text"]
                and q["previous"] == ("" if version == 1 else events[0]["text"])
                and request["step"] == (12 if version == 1 else r["edit"])
                and re.fullmatch(r"[0-9a-f]{64}", request["state_sha256"])
                and len(request["rgb_sha256"]) == 3
                and all(
                    re.fullmatch(r"[0-9a-f]{64}", x) for x in request["rgb_sha256"]
                ),
                "Wrong late-edit query",
            )
            check_prediction(pred, q, model)
            if "text" in pred:
                calls = [
                    parse(line) for line in pred["text"].splitlines() if line.strip()
                ]
                require(
                    calls and calls[0].op == "goto" and calls[-1].op == "end",
                    "Late-edit calls",
                )
            generated += 1
        if missed:
            require(
                not r["passed"] and "edit" not in r, "Untriggered trial was counted"
            )
            untriggered += 1
            continue
        if not r["passed"]:
            require(r.get("error"), "Unexplained late-edit failure")
            continue
        old = "milk_1" if case == "D04" else "orange_juice_1"
        new = requests[1]
        hold = new["query"]["held"]
        obj = r["objects"][old]
        pending = r["pending_motion"]
        require(
            "error" not in r
            and not r["stalls"]
            and hold in (1, 2)
            and requests[0]["prediction"]["selected"] in ("1", "2")
            and requests[0]["proposals"][
                int(requests[0]["prediction"]["selected"]) - 1
            ]["body"]
            == old
            and new["prediction"]["selected"]
            == ("3" if case == "D04" else str(3 - hold))
            and new["held"] == new["proposals"][hold - 1]["body"] == old
            and 0 <= r["left_mm"] <= limit
            and r["old_guard"] == "braking_distance"
            and r["switch"] == r["edit"] + LAG + 1
            and pending["start"] == r["edit"] + 1
            and pending["end"] == r["switch"] - 1
            and r["pending_phases"]
            == ([phase, "carry"] if phase == "lift" else [phase, "lower"])
            and max(r["join"]["start_errors"] + r["join"]["end_errors"]) < 1e-8
            and obj["at_origin"]
            and obj["lift_ok"]
            and not obj["ever_in_basket"]
            and obj["origin_xy_m"] <= 0.03
            and obj["origin_z_m"] <= 0.01
            and obj["release_free"]
            and r["native"] == (case == "D05")
            and (
                r["objects"]["orange_juice_1"]["untouched"]
                if case == "D04"
                else r["objects"]["milk_1"]["stable_in_basket"]
                and r["objects"]["milk_1"]["lift_ok"]
            ),
            "Invalid late-edit handover or physical result",
        )
        passed += 1
    return dict(
        starts=len(order()), untriggered=untriggered, passed=passed, requests=generated
    )


def late_frames(example):
    index = read("probes/held/frames.json")
    require(
        index["trajectory"] == example["trajectory_sha256"], "Wrong late-edit example"
    )
    steps = [example["edit"], example["switch"] - 1, example["steps"]]
    labels = ("request", "before-switch", "final")
    require(len(index["captures"]) == 3, "Unexpected late-edit snapshots")
    for label, step in zip(labels, steps, strict=True):
        name = f"{label}-{step}.png"
        frame = index["captures"][name]
        require(
            frame["step"] == step
            and frame["version"] == (1 if step < example["switch"] else 2)
            and frame["arm"]["seq"] == frame["version"]
            and frame["sha256"] == sha(DATA / "probes/held" / name),
            "Late-edit frame identity",
        )
        if label == "request":
            request = example["requests"][1]
            require(
                request["rgb_sha256"][0] == frame["rgb_sha256"]
                and request["state_sha256"] == frame["state_sha256"],
                "Wrong held frame",
            )
        elif label == "before-switch":
            require(frame["eef"] == example["join"]["start"][0], "Wrong join pose")


def evidence():
    from tools.check_camera import audit as camera_check
    from tools.inside.four_data import audit_four
    from tools.inside.story import audit as narrated_check
    from tools.inside.lanes import audit as lane_check
    from tools.replay_series import report as replay_report
    from tools.delta_probe import audit as delta_check
    from tools.transfer import REPEATS, summarize
    from tools.preempt import verify as preempt_check
    from tools.display_probe import CASES, SHORT_BUFFERS, summarize as display_check
    from tools.origin import verify as origins

    data = read("decisions.json")
    display = json.loads(
        gzip.decompress((DATA / "probes/display.json.gz").read_bytes())
    )
    faster = [
        json.loads(
            gzip.decompress((DATA / f"probes/display-135-{n}.json.gz").read_bytes())
        )
        for n in (1, 2)
    ]
    short = json.loads(
        gzip.decompress((DATA / "probes/display-135-short.json.gz").read_bytes())
    )
    require(
        all("stages_ms" in r for group in (display, short, *faster) for r in group),
        "Missing frame timing stages",
    )
    require(
        all(a["present_ms"] != b["present_ms"] for a, b in zip(*faster, strict=True)),
        "Duplicate camera replay",
    )
    late = read("probes/late.json")
    late_frames(late["trials"][0])
    branches = read("branches.json")
    require(embedded("branches.js", "BRANCHES") == branches, "Branch viewer")
    layouts = read("layouts.json")
    require(embedded("layouts.js", "LAYOUTS") == layouts, "Layout viewer")
    probes = read("probes/attribution.json")
    require(
        embedded("probes/attribution.js", "INPUT_TEST") == probes
        and probes["weights_sha256"] == data["weights_sha256"]
        and probes["device"] == "cpu"
        and len(probes["rows"]) == 11,
        "Missing offline input perturbations",
    )
    require(embedded("decisions.js", "DECISIONS") == data, "Decision viewer")
    four = read("four.json")
    require(embedded("four.js", "FOUR") == four, "Four-worker viewer")
    require(embedded("motion.js", "MOTION") == read("motion.json"), "Motion viewer")
    require(
        embedded("presentation.js", "PRESENTATION") == presentation(DATA / "browser"),
        "Local browser timing viewer",
    )
    require(
        embedded("results.js", "MEASUREMENTS") == read("results.json"),
        "Benchmark viewer",
    )
    for digest, meta in data["images"].items():
        path = DATA / "inputs" / (digest + ".png")
        require(
            path.relative_to(DOCS).as_posix() == meta["path"]
            and sha(path) == meta["sha256"],
            f"Model input {digest}",
        )
    require(
        {f.stem for f in (DATA / "inputs").iterdir()} == set(data["images"]),
        "Image coverage",
    )
    transfer = read("probes/transfer.json")
    frames = [
        [label, cmd["seq"], cmd["rgb_sha256"]]
        for label, episode in data["episodes"].items()
        for cmd in episode["commands"]
        if cmd["kind"] == "model"
    ]
    require(
        transfer["device"] == "cpu"
        and transfer["repeats"] == REPEATS
        and transfer["inputs"] == frames
        and len(transfer["runs"]) == 2
        and all(
            t["summary"] == summarize(t["rows"], len(frames)) for t in transfer["runs"]
        ),
        "CPU image transfer results",
    )
    return dict(
        traces=trace_check(data),
        four=audit_four(four, data),
        camera=camera_check(),
        narrated=narrated_check(read("inside.json")),
        timeline=lane_check(read("handover.json")),
        paired_replay=replay_report(read("paired-replay.json")),
        control_sources=origins(),
        camera_replay=display_check(display, CASES),
        camera_short=display_check(short, CASES[:1], SHORT_BUFFERS),
        low_latency_replays=[
            display_check(run, CASES, SHORT_BUFFERS) for run in faster
        ],
        preemption=preempt_check(read("probes/preempt.json")),
        delta=delta_check(read("probes/fused-delta.json"), data, read("stock.json")),
        lookup=delta_check(
            read("probes/lookup.json"), data, read("stock.json"), lookup=6
        ),
        images=len(data["images"]),
        inference=stock_check(data),
        runs=ledger_check(),
        branches=branch_check(branches, data),
        layouts=layout_check(layouts, data["weights_sha256"]),
        late=late_check(late, data["weights_sha256"]),
    )


def paired_predictions(record, reference):
    """Compare outputs after check_prediction has verified each native template."""
    actual, base = record["prediction"], reference["prediction"]
    if actual["logits"] == base["logits"]:
        return False
    # The Qwen4 chat template has an extra system turn. Its SHA values were
    # checked independently. Keep every other field, including the raw top token.
    per_model = {"prompt_sha256", "motion_prompt_sha256", "logits", "margin"}
    aligned = {k: base.get(k) if k in per_model else v for k, v in actual.items()}
    return dict(record, prediction=aligned) == reference


def compare_layouts(study, key):
    """Bind independent CPU trials to the published 4B inputs and shared films."""
    from experiments.models.identity import Profile

    profile = Profile(key)
    reference = read("layouts.json")
    dtype = "torch.bfloat16" if key == "35b" else "torch.float32"
    stats = layout_check(study, profile.sha256, profile.name, dtype)
    require(study["media"] == reference["media"], f"{key} layout films")
    n = 0
    for trial, ref in zip(study["trials"], reference["trials"], strict=True):
        require(
            paired_predictions(trial, ref),
            f"{key} recorded layout inputs, calls or outcomes",
        )
        n += len(trial["prediction"]["generated_ids"])
    return dict(stats, shared_tokens=n)


def compare_late(study, key):
    """Compare independently executed CPU trajectories, including a missed trigger."""
    from experiments.models.identity import Profile

    profile = Profile(key)
    dtype = "torch.bfloat16" if key == "35b" else "torch.float32"
    stats = late_check(study, profile.sha256, profile.name, dtype)
    reference = read("probes/late.json")["trials"]
    for t, ref in zip(study["trials"], reference, strict=True):
        require(
            dict(t, requests=ref["requests"]) == ref,
            f"{key} late-edit trajectory or outcome",
        )
        for q, orig in zip(t["requests"], ref["requests"], strict=True):
            require(paired_predictions(q, orig), f"{key} late-edit inputs or commands")
    return stats


def check_table35(probe):
    """Bind the 128 physical row shards to the pinned Qwen4 checkpoint."""
    from experiments.models.identity import Profile

    profile = Profile("35b")
    require(
        probe["model"] == profile.name
        and probe["weights_sha256"] == profile.sha256
        and probe["torch"] == "2.9.1+cu128"
        and probe["shards"] == 128
        and probe["dimension"] == 128
        and probe["rows"] == 1250028 * probe["shards"]
        and probe["bytes"] == 2 * probe["rows"] * probe["dimension"]
        and probe["fixture_rows"] == 32 * probe["shards"]
        and probe["sampled_sha256"]
        == "b0e9d1a21f9ec4dc2319e5e4e29704c6ec4e9ac2c52e92f77d79bbd91482219e",
        "Qwen4 table lookup",
    )
    return probe["fixture_rows"]


def optional_gpu_runs():
    from experiments.models.rollouts import (
        COLLECTION,
        audit as check_rollout,
        input_files,
        main_inputs,
    )

    report = {}
    main = main_inputs()
    extra = set()
    for filename, (key, mode, cases) in COLLECTION.items():
        data = read(f"{filename}.json")
        require(
            data["key"] == key
            and tuple(row["case"] for row in data["episodes"]) == cases
            and all(row["mode"] == mode for row in data["episodes"]),
            "Optional GPU coverage",
        )
        for row in data["episodes"]:
            require(
                sha(MEDIA / f"gpu-{filename}-{row['case']}.mp4") == row["movie_sha256"],
                "Optional GPU recording",
            )
        images = input_files(data, main, DATA / "gpu-inputs")
        require(images == data["images"], "Additional model camera inputs")
        extra.update(set(images) - set(main))
        report[filename] = check_rollout(data)
    require(
        {p.name for p in (DATA / "gpu-inputs").iterdir()}
        == {k + ".png" for k in extra},
        "Unexpected supplemental model inputs",
    )
    return report


def optional_model_inputs():
    from experiments.models.gpu35 import verify as gpu_check
    from experiments.models.check_prefix import summary as prefix_summary
    from experiments.models.prompt_report import report
    from experiments.models.phrasing import audit as check_wording

    folder = ROOT / "experiments/models/results"
    table = json.loads((folder / "table35.json").read_text(encoding="utf-8"))
    probe = json.loads((folder / "cpu9.json").read_text(encoding="utf-8"))
    require(probe == report(probe["requests"]), "9B request summary")
    cpu35 = json.loads((folder / "cpu35.json").read_text(encoding="utf-8"))
    require(cpu35 == report(cpu35["requests"], "35b"), "35B request summary")
    gpu35 = gpu_check(json.loads((folder / "gpu35.json").read_text(encoding="utf-8")))
    layouts = read("layouts9.json")
    require(embedded("layouts9.js", "LAYOUTS9") == layouts, "9B layout viewer")
    layouts35 = read("layouts35.json")
    require(embedded("layouts35.js", "LAYOUTS35") == layouts35, "35B layout viewer")
    study = json.loads((folder / "late9.json").read_text(encoding="utf8"))
    return dict(
        probe["counts"],
        cpu35=cpu35["counts"],
        gpu35=gpu35,
        layouts=compare_layouts(layouts, "9b"),
        layouts35=compare_layouts(layouts35, "35b"),
        table35=check_table35(table),
        prefix35=prefix_summary(
            json.loads((folder / "prefix35.json").read_text(encoding="utf8"))
        ),
        phrasing=check_wording(),
        late9=compare_late(study, "9b"),
        late35=compare_late(
            json.loads((folder / "late35.json").read_text(encoding="utf8")), "35b"
        ),
    )


def acceptance():
    """Run both independent gates and report every unmet condition in one pass."""
    checks, problems = {}, {}
    for key, audit_fn, folder in (
        ("comparisons", audit, DATA),
        ("browser", audit_browser, DATA / "browser"),
    ):
        try:
            checks[key] = audit_fn(folder, strict=True)
        except ValueError as exc:
            # An incomplete run can still report its measurements. A malformed
            # record must fail here too. A failed strict check always blocks CI.
            problems[key] = str(exc)
            checks[key] = audit_fn(folder, strict=False)
    return dict(**checks, acceptance={"passed": not problems, "problems": problems})


def main():
    refresh()
    for name in (
        "README.md",
        "README.zh-CN.md",
        "CONTRIBUTING.md",
        "CITATION.cff",
        "THIRD_PARTY.md",
        "experiments/models/README.md",
        ".github/workflows/ci.yml",
    ):
        require((ROOT / name).is_file(), name)
    result = dict(
        files=inspect_tree(),
        media=media_check(),
        **evidence(),
        additional_cpu_probes=optional_model_inputs(),
        additional_gpu_runs=optional_gpu_runs(),
        **acceptance(),
    )
    print(json.dumps(result, indent=2))
    if not result["acceptance"]["passed"]:
        sys.exit("Candidate verification failed. See acceptance.problems above.")


if __name__ == "__main__":
    main()
