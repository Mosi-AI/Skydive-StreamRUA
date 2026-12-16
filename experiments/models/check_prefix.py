"""Compare complete 35B motion streams with and without a cached prefix on CPU.

The target selection is fixed to each recorded 4B decision. Both sides decode
fresh programs with the same 35B weights. No image inference or control steps
are timed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.models.download import default_dir
from experiments.models.identity import Profile
from experiments.models.moe import system_tokens
from experiments.models.prompt_report import rendered_prompt
from experiments.models.qwen4 import cpu_model
from streamrua.program import generate, parse
from tools.origin import decode

SAMPLES = (
    "D05/2",
    "D01/1",
    "D01/2",
    "D04/2",
    "D05/2",
    "D08/2",
    "D08/3",
    "D09/2",
    "D02/3",
)


def inputs():
    source = ROOT / "docs/data/decisions.json"
    episodes = json.loads(source.read_text())["episodes"]
    for request in SAMPLES:
        name, version = request.split("/")
        (entry,) = (
            c
            for c in episodes[name]["commands"]
            if c["kind"] == "model"
            and c["version"] == int(version)
            and c["attempt"] == 1
        )
        yield request, entry


def digest(string):
    return hashlib.sha256(string.encode()).hexdigest()


def record(output):
    calls = output["lines"]
    start = output["start_ns"]
    return dict(
        prompt_sha256=digest(output["prompt"]),
        prompt_tokens=output["prompt_tokens"],
        first_token_ms=(output["t_ns"][0] - start) / 1e6,
        first_call_ms=(calls[0]["decoded_ns"] - start) / 1e6 if calls else None,
        total_ms=(output["end_ns"] - start) / 1e6,
        error=output["error"],
        cache=output["cache"],
        ids=output["ids"],
        text=output["text"],
        calls=[c["call"] for c in calls],
    )


def summary(data):
    profile = Profile("35b")
    if any(
        data["runtime"].get(k) != value
        for k, value in dict(
            model=profile.name,
            weights_sha256=profile.sha256,
            device="cpu",
            dtype="torch.bfloat16",
        ).items()
    ):
        raise ValueError("Unexpected 35B identity or device")
    rows = data["pairs"]
    if tuple(r["input"] for r in rows) != SAMPLES:
        raise ValueError("Unexpected 35B motion sample")
    equal = 0
    complete = 0
    for i, ((_, entry), row) in enumerate(zip(inputs(), rows)):
        a, b = row["off"], row["reuse"]
        cache = b["cache"]
        if (
            a["cache"] is not None
            or cache["hit"] is not bool(i)
            or cache["reason"] != ("hit" if i else "cold")
            or cache["prefix_tokens"] != 576
            or cache["fixed_tokens"] != 585
            or cache["reused_tokens"] != (576 if i else 0)
            or cache["suffix_tokens"] + 576 != a["prompt_tokens"]
            or a["prompt_tokens"] != b["prompt_tokens"]
            or a["prompt_sha256"] != b["prompt_sha256"]
            or a["prompt_sha256"]
            != digest(rendered_prompt(entry["program"]["prompt"], "35b"))
            or row["selected"] != entry["selected"]
            or row["first"] != ("off" if i % 2 == 0 else "reuse")
        ):
            raise ValueError("Unmatched prompt, order or cache state")
        for sample in (a, b):
            first, total = sample["first_token_ms"], sample["total_ms"]
            call = sample["first_call_ms"]
            if not (0 < first <= total and math.isfinite(total)) or (
                call is not None and not first <= call <= total
            ):
                raise ValueError("Invalid generation timestamps")
            if sample["error"] is None:
                calls = [
                    parse(line).data()
                    for line in sample["text"].splitlines()
                    if line.strip()
                ]
                if (
                    decode(sample["ids"]) != sample["text"]
                    or calls != sample["calls"]
                    or call is None
                ):
                    raise ValueError("Missing tokens or mismatched parsed motion")
        equal += all(a[k] == b[k] for k in ("ids", "text", "calls", "error"))
        complete += all(
            r["error"] is None and r["calls"] and r["calls"][-1]["op"] == "end"
            for r in (a, b)
        )

    def timings(key):
        values = {}
        for metric in ("first_token_ms", "first_call_ms", "total_ms"):
            times = sorted(
                r[key][metric] for r in rows[1:] if r[key][metric] is not None
            )
            if len(times) != len(rows) - 1:
                values[metric] = None
            else:
                values[metric] = {
                    f"p{p}": times[math.ceil(len(times) * p / 100) - 1]
                    for p in (50, 95)
                }
                values[metric].update(n=len(times), max=times[-1])
        return values

    return dict(
        matched=equal,
        complete=complete,
        pairs=len(rows),
        warm_pairs=len(rows) - 1,
        warm_off=timings("off"),
        warm_reuse=timings("reuse"),
    )


def compare(threads, folder):
    model, processor, runtime = cpu_model(threads, folder)
    fixed = system_tokens(processor.tokenizer)
    pairs = []
    for i, (request, entry) in enumerate(inputs()):
        order = ("off", "reuse") if i % 2 == 0 else ("reuse", "off")
        pair = dict(input=request, selected=entry["selected"], first=order[0])
        for key in order:
            model.actor_tokens = fixed if key == "reuse" else None
            output = generate(
                model, processor, entry, entry["selected"], lambda call: None
            )
            pair[key] = record(output)
            print(
                i,
                request,
                key,
                pair[key]["first_token_ms"],
                pair[key]["first_call_ms"],
                len(output["ids"]),
                output["error"],
                flush=True,
            )
        pairs.append(pair)
    return dict(runtime=runtime, pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=default_dir("35b"))
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=6)
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--output", type=Path)
    opts.add_argument("--verify", type=Path)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        data = compare(args.threads, args.folder)
        with args.output.open("x") as f:
            print(json.dumps(data, separators=(",", ":")), file=f)
    else:
        data = json.loads(args.verify.read_text())
    result = summary(data)
    print(json.dumps(result, indent=2))
    if result["matched"] != len(SAMPLES) or result["complete"] != len(SAMPLES):
        raise SystemExit("Paired motion check failed")
