"""Inspect or rerun wording probes on frozen live frames. No arm commands or timings.

Run with Python 3.10+ to audit the published rows. With --model, use the
inference environment and --output to repeat one group or the entire suite.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.models.identity import Profile
from tools.check_pairs import require

BASE = Path(__file__).parent
SAMPLES = BASE / "utterances.json"
RESULTS = BASE / "results/phrasing.json"


def load():
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    episodes = json.loads((ROOT / "docs/data/decisions.json").read_text())["episodes"]
    return samples, episodes


def inputs(episodes, item):
    """Only the new utterance and the context available at submission time."""
    episode, version, text = item[:3]
    original = episodes[episode]["commands"][version - 1]
    require(original["version"] == version and text.strip(), "Missing reference input")
    query = {k: original[k] for k in ("seq", "version", "held", "previous", "paused")}
    query["instruction"] = text
    return original, query


def reference(profile):
    if profile in ("9b", "35b"):
        model = Profile(profile)
        return model.name, model.sha256
    require(profile == "4b", "Unexpected profile")
    manifest = json.loads((ROOT / "requirements/weights.json").read_text())
    return "Fast-RUA-4B-SFT", manifest["model.safetensors"]["sha256"]


def summarize(samples, episodes, profile, run):
    require(
        (run["model"], run["weights_sha256"]) == reference(profile)
        and run["device"] == "cpu"
        and run["dtype"] == ("torch.bfloat16" if profile == "35b" else "torch.float32")
        and run["samples_sha256"] == hashlib.sha256(SAMPLES.read_bytes()).hexdigest(),
        "Wrong model or utterance list",
    )
    require(set(samples) == set(run["groups"]), "Missing wording group")
    summary = {}
    for group, items in samples.items():
        scores = run["groups"][group]
        require(len(scores) == len(items), "Missing wording output")
        counts = Counter()
        failures = []
        for i, (item, row) in enumerate(zip(items, scores, strict=True)):
            original, query = inputs(episodes, item)
            accepted = item[3]
            require(
                row["query"] == query
                and row["rgb_sha256"] == original["rgb_sha256"]
                and row["min_margin"] == 1.5
                and row["token_count"] > 0,
                "Wording probe input",
            )
            logits = row["logits"]
            require(
                set(logits) == set(original["tools"])
                and set(accepted) <= set(logits)
                and all(math.isfinite(x) for x in logits.values()),
                "Wording choices",
            )
            first, second = sorted(logits, key=logits.get, reverse=True)[:2]
            gap = logits[first] - logits[second]
            selection = first if gap >= row["min_margin"] else "0"
            require(
                row["margin"] == gap and row["selected"] == selection,
                "Wording decision",
            )
            counts["total"] += 1
            if selection in accepted:
                counts["matched"] += 1
            else:
                failed = "asked" if selection in ("0", "6") else "other"
                counts[failed] += 1
                failures.append(i)
        summary[group] = {**counts, "misses": failures}
    return summary


def audit():
    samples, episodes = load()
    reports = json.loads(RESULTS.read_text(encoding="utf-8"))
    require(
        set(reports) in ({"4b", "9b"}, {"4b", "9b", "35b"}),
        "Unknown or missing wording results",
    )
    return {
        profile: summarize(samples, episodes, profile, run)
        for profile, run in reports.items()
    }


def repeat(samples, episodes, args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from streamrua.model import decide, TOKENS
    from tools.reproduce import images

    if args.model == "35b":
        from experiments.models.qwen4 import cpu_model

        model, processor, info = cpu_model(args.threads, args.folder)
    else:
        from tools.attribution import cpu_model

        model, processor, info = cpu_model(args.threads, args.model, args.folder)
    tokens = [processor.tokenizer.encode(s, add_special_tokens=False) for s in TOKENS]
    require(all(len(row) == 1 for row in tokens), "Single-token choices required")
    ids = [row[0] for row in tokens]
    fields = (
        "logits",
        "selected",
        "margin",
        "min_margin",
        "rgb_sha256",
        "raw_top_text",
        "token_count",
    )
    info["groups"] = {}
    info["samples_sha256"] = hashlib.sha256(SAMPLES.read_bytes()).hexdigest()
    with torch.inference_mode():
        for group, items in samples.items():
            rows = info["groups"][group] = []
            for index, item in enumerate(items):
                original, query = inputs(episodes, item)
                reply = decide(model, processor, ids, query, images(original))
                row = {k: reply[k] for k in fields}
                rows.append(dict(row, query=query))
                print(
                    group,
                    index,
                    reply["selected"],
                    round(reply["margin"], 3),
                    flush=True,
                )
    result = summarize(samples, episodes, args.model, info)
    with args.output.open("x", encoding="utf-8") as dest:
        print(json.dumps(info, ensure_ascii=False, indent=2), file=dest)
    return result


if __name__ == "__main__":
    samples, episodes = load()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("4b", "9b", "35b"))
    p.add_argument("--group", choices=samples)
    p.add_argument("--folder", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--threads", type=int, default=6, choices=range(1, 17))
    args = p.parse_args()
    if args.model:
        if not args.output or args.output.exists():
            p.error("Supply a new output file")
        subset = {args.group: samples[args.group]} if args.group else samples
        result = repeat(subset, episodes, args)
    else:
        if args.group or args.output or args.folder:
            p.error("Supply --model to run inference")
        result = audit()
    print(json.dumps(result, indent=2))
