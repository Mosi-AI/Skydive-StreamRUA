"""Re-run the 49 saved inputs on the sharded Qwen4 model, or audit a saved probe.

The GPU rerun needs the optional 35B environment. Validation uses the Python
standard library. Both keep unsuccessful model choices, and compare the one
cancelled response only where the reference actually retained generated IDs.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.models.identity import Profile
from experiments.models.prompt_report import report
from streamrua.program import motion_goal
from tools.check_pairs import require, ranks
from tools.prompts import motion, visual
from tools.reproduce import DATA, align, images

FIELDS = ("version", "seq", "instruction", "previous", "held", "paused", "measurements")
PUBLIC = (
    "torch",
    "transformers",
    "model",
    "dtype",
    "hardware",
    "qwen4_backend",
    "actor_prefix",
    "resident_mib",
    "weights_sha256",
)


def sha(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def inputs():
    """Only these fields and three decoded RGB files enter a new inference."""
    checks = align(
        *[
            json.loads((DATA / n).read_text(encoding="utf8"))
            for n in ("decisions.json", "stock.json")
        ]
    )
    for key, entry, _ in checks:
        yield (
            f"{key}/{entry['version']}/{entry['attempt']}",
            {k: entry[k] for k in FIELDS},
            entry,
        )


def probe(model, processor, ids, status, log):
    import torch
    from streamrua.model import decide
    from streamrua.program import generate

    requests = []
    with torch.inference_mode(), log.open("x", encoding="utf8", buffering=1) as handle:
        for name, q, entry in inputs():
            pictures = images(entry)
            begin = monotonic_ns()
            v = decide(model, processor, ids, q, pictures)
            row = dict(
                input=name,
                selected=v["selected"],
                raw=v["raw_top_text"],
                margin=v["margin"],
                scores=v["logits"],
                rgb=v["rgb_sha256"],
                prompt_matches=visual(q, "35b")[0] == v["prompt"],
                prompt_sha256=sha(v["prompt"]),
                weights_sha256=status["weights_sha256"],
                forward_ns=[v["forward_start_ns"] - begin, v["forward_end_ns"] - begin],
            )
            if motion_goal(q, v["selected"]):
                # Complete the full response even when the original was cut short.
                a = generate(model, processor, q, v["selected"], lambda _: False)
                row["output"] = dict(
                    text=a["text"],
                    tokens=a["ids"],
                    times_ns=[t - begin for t in a["t_ns"]],
                    start_ns=a["start_ns"] - begin,
                    end_ns=a["end_ns"] - begin,
                    line_ends=[c["token_end"] for c in a["lines"]],
                    reason=a["stop_reason"],
                    error=a["error"],
                    backend=a["backend"],
                    cache=a["cache"],
                    prompt_sha256=sha(a["prompt"]),
                    prompt_tokens=a["prompt_tokens"],
                )
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=handle)
            print(
                name,
                row["selected"],
                len(row.get("output", {}).get("tokens", [])),
                flush=True,
            )
            requests.append(row)
    return summarize(requests, {k: status[k] for k in PUBLIC})


def summarize(requests, worker):
    """Validate identities, token boundaries, local clocks and cache accounting."""
    from tools.origin import decode

    profile = Profile("35b")
    require(
        set(worker) == set(PUBLIC)
        and worker["weights_sha256"] == profile.sha256
        and worker["model"] == profile.name
        and worker["hardware"] == "NVIDIA GeForce RTX 4090"
        and len(worker["resident_mib"]) == 4
        and all(0 < x < 24576 for x in worker["resident_mib"])
        and worker["qwen4_backend"] == "graph"
        and worker["actor_prefix"] == "reuse"
        and worker["dtype"] == "torch.bfloat16"
        and worker["torch"] == "2.9.1+cu128"
        and worker["transformers"] == "5.26.0",
        "Unexpected 35B worker",
    )
    # The reference probe supplies input and token comparisons. Its CPU
    # metadata does not describe this run, so keep only the verified counts.
    counts = report(requests, "35b")["counts"]
    elapsed = []
    per_token = []
    cold = None
    for (name, q, _), row in zip(inputs(), requests, strict=True):
        start, end = row["forward_ns"]
        require(0 <= start < end, name + " vision clock")
        if "output" not in row:
            continue
        a = row["output"]
        tokens = a["tokens"]
        times = a["times_ns"]
        line_ends = a["line_ends"]
        require(
            a["backend"] == "qwen4_graph"
            and sha(motion(q, row["selected"], "35b")) == a["prompt_sha256"]
            and a["reason"] == "callback"
            and a["error"] is None
            and len(tokens) == len(times) > 1
            and tokens
            and decode(tokens) == a["text"]
            and [i + 1 for i, t in enumerate(tokens) if t in (198, 248046)] == line_ends
            and line_ends[-1] == len(tokens),
            name + " program or line boundary",
        )
        require(
            end <= a["start_ns"] <= times[0]
            and all(x < y for x, y in zip(times, times[1:]))
            and times[-1] <= a["end_ns"],
            name + " token clock",
        )
        hit = cold is not None
        require(
            a["cache"]
            == dict(
                reason="hit" if hit else "cold",
                hit=hit,
                prefix_tokens=576,
                fixed_tokens=585,
                reused_tokens=576 if hit else 0,
                suffix_tokens=a["prompt_tokens"] - 576,
            )
            and 585 < a["prompt_tokens"] <= 1024 - 240,
            name + " prefix accounting",
        )
        first = times[line_ends[0] - 1] / 1e6
        if not hit:
            cold = first
        else:
            elapsed.append(first)
            per_token.append((times[-1] - times[0]) / (len(times) - 1) / 1e6)
    return dict(
        worker=worker,
        counts=counts,
        cold_first_line_ms=cold,
        warm_first_line_ms=ranks(elapsed),
        warm_ms_per_token=ranks(per_token),
        requests=requests,
    )


def verify(data):
    require(
        data == summarize(data["requests"], data["worker"]), "Probe summary mismatch"
    )
    return {k: v for k, v in data.items() if k not in ("worker", "requests")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", type=Path)
    mode.add_argument(
        "--run", type=Path, help="New directory for raw and public results"
    )
    parser.add_argument("--folder", type=Path, help="Pinned 35B checkpoint folder")
    args = parser.parse_args()
    if args.verify:
        data = json.loads(args.verify.read_text(encoding="utf8"))
    else:
        from experiments.models.download import check, default_dir
        from experiments.models.worker import start
        from streamrua.devices import allocate

        args.run.mkdir()
        folder = args.folder or default_dir("35b")
        check(folder, "35b")
        cards, _ = allocate(4)
        os.environ.update(
            CUDA_VISIBLE_DEVICES=",".join(d["uuid"] for d in cards),
            STREAMRUA_ACTOR_PREFIX="reuse",
            STREAMRUA_QWEN4_BACKEND="graph",
        )
        local = io.StringIO()
        with redirect_stdout(local):
            model, processor, ids = start("35b", folder)
        status = json.loads(local.getvalue().splitlines()[-1])
        data = probe(model, processor, ids, status, args.run / "generated.jsonl")
        with (args.run / "gpu35.json").open("x", encoding="utf8") as f:
            print(
                json.dumps(
                    data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ),
                file=f,
            )
    print(json.dumps(verify(data), indent=2))


if __name__ == "__main__":
    main()
