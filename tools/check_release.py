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
from tools.check_pairs import audit, require
from tools.browser_measure import audit_browser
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
    if path.parent == MEDIA:
        return path.suffix in (".png", ".mp4", ".webp")
    if path.parent in (DATA / "inputs", DATA / "layout-inputs"):
        return path.suffix == ".png" and bool(re.fullmatch("[0-9a-f]{64}", path.stem))
    if path.parent == DATA / "traces":
        return path.name in {label + ".json.gz" for label in LABELS}
    return path in {
        ROOT / "assets/zh-correction-01.wav",
        DOCS / "fonts/DM-Sans.ttf",
        DATA / "intervals.json.gz",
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
    return len(manifest)


def trace_check(decisions):
    traces = read("traces/manifest.json")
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
            require(stages[label]["run"] == run, label)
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


def layout_check(study, weights):
    """Check every paired input and the recorded model text before CPU replay."""
    from tools.layouts import INSTRUCTION, TRIALS
    from streamrua.program import parse

    require(
        study["weights_sha256"] == weights
        and study["device"] == "cpu"
        and study["dtype"] == "torch.float32",
        "Layout model",
    )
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
    # ASCII subset of the verified Qwen3.5 tokenizer, including whitespace and EOS.
    vocab = {
        **{i + 15: str(i) for i in range(10)},
        34: "C",
        36: "E",
        38: "G",
        46: "O",
        198: "\n",
        220: " ",
        471: " -",
    }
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
        logits = pred["logits"]
        first, second = sorted(logits, key=logits.get, reverse=True)[:2]
        gap = logits[first] - logits[second]
        require(
            pred["margin"] == gap
            and pred["selected"] == (first if gap >= 1.5 else "0"),
            "Layout selection",
        )
        if "text" in pred:
            ids = pred["generated_ids"]
            require(
                ids
                and ids[-1] == 248046
                and all(i in vocab for i in ids[:-1])
                and "".join(vocab[i] for i in ids[:-1]) == pred["text"],
                "Layout tokens",
            )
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


def evidence():
    from tools.transfer import REPEATS, summarize

    data = read("decisions.json")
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
    require(embedded("motion.js", "MOTION") == read("motion.json"), "Motion viewer")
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
        images=len(data["images"]),
        inference=stock_check(data),
        runs=ledger_check(),
        layouts=layout_check(layouts, data["weights_sha256"]),
    )


def compare_layouts9(study):
    """Bind the extra 9B trials to the published 4B inputs and shared films."""
    from experiments.models.identity import Profile

    profile = Profile("9b")
    reference = read("layouts.json")
    require(study["model"] == profile.name, "9B layout model")
    stats = layout_check(study, profile.sha256)
    require(study["media"] == reference["media"], "9B layout films")
    n = 0
    for trial, ref in zip(study["trials"], reference["trials"], strict=True):
        # These two profiles share the tokenizer. Compare the two evidence
        # records exactly, apart from the independently measured visual scores.
        prediction = trial["prediction"]
        baseline = ref["prediction"]
        require(
            prediction["logits"] != baseline["logits"]
            and dict(
                trial,
                prediction=dict(
                    prediction, logits=baseline["logits"], margin=baseline["margin"]
                ),
            )
            == ref,
            "9B recorded layout inputs, calls or outcomes",
        )
        n += len(prediction["generated_ids"])
    return dict(stats, shared_tokens=n)


def optional_model_inputs():
    from experiments.models.prompt_report import report
    from experiments.models.phrasing import audit as check_wording

    folder = ROOT / "experiments/models/results"
    probe = json.loads((folder / "cpu9.json").read_text(encoding="utf-8"))
    require(probe == report(probe["requests"]), "9B request summary")
    layouts = read("layouts9.json")
    require(embedded("layouts9.js", "LAYOUTS9") == layouts, "9B layout viewer")
    return dict(
        probe["counts"], layouts=compare_layouts9(layouts), phrasing=check_wording()
    )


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
        comparisons=audit(DATA),
        browser=audit_browser(DATA / "browser"),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
