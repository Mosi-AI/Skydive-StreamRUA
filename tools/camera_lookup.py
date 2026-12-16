"""Repeat complete, recorded motion calls with two decoders in both orders.

The lookup decoder proposes continuations found in this prompt or its own
current output. It never sees the reference answers. A block cannot reach the
line callback until the same model has checked its tokens with a causal mask.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median

from streamrua.camera.audit import (
    HEADER,
    TRAILER,
    load_public,
    require,
    streams,
    decode,
)

# Frozen before the comparison. Exclude interrupted or truncated responses.
TRACES = (
    "change",
    "swap",
    "repeat",
    "return",
    "online",
    "fast",
    "single",
    "rapid",
    "rush",
    "order",
    "relay",
    "parallel",
    "burst",
    "ambiguous",
    "conflict",
    "bound",
    "lost",
)
DIALOGUES = ("juicefirst", "milkfirst", "milkagain", "juiceagain")
ORDERS = (("stream", "lookup"), ("lookup", "stream"))


def samples(key, dialogue=False):
    for code in DIALOGUES if dialogue else TRACES:
        d = load_public(code)
        streams(d, strict=True)
        for e in d["events"]:
            if e.get("kind") != "motion" or e.get("cut"):
                continue
            replica = d["config"]["replicas"][e["worker"]]
            if replica["model"] == "Fast-RUA-" + key.upper() + "-SFT":
                yield code, e, replica


def summary(rows):
    return {
        decoder: dict(
            n=len(group),
            tokens=sum(len(r["ids"]) for r in group),
            original=sum(r["original"] for r in group),
            first_line_ms=round(median(r["first_ns"] for r in group) / 1e6, 3),
            total_ms=round(median(r["duration_ns"] for r in group) / 1e6, 3),
            reused=sum(r["reused"] for r in group),
            matched=sum((r["lookup"] or {}).get("matched", 0) for r in group),
        )
        for decoder in ORDERS[0]
        for group in [[r for r in rows if r["variant"] == decoder]]
    }


def comparison(rows):
    """Report token differences even when both runs complete the task."""
    changes = []
    for i in range(0, len(rows), 4):
        a, b, c, d = rows[i : i + 4]
        require(
            a["ids"] == d["ids"] and b["ids"] == c["ids"], "Unstable repeated decode"
        )
        if a["ids"] != b["ids"]:
            changes.append(
                dict(case=a["case"], seq=a["seq"], stream=a["text"], lookup=b["text"])
            )
    return dict(
        pairs=len(rows) // 4, matching=len(rows) // 4 - len(changes), changes=changes
    )


def audit(data):
    meta = data["meta"]
    require(
        meta["device"] == "cuda"
        and meta["dtype"] == "torch.bfloat16"
        and "4090" in meta["gpu"],
        "Lookup device",
    )
    require(data["model"] in ("4b", "9b"), "Unknown dense profile")
    dialogue = data.get("suite") == "dialogue"
    require(
        "suite" not in data or (dialogue and data["model"] == "9b"),
        "Unknown lookup suite",
    )
    expected = list(samples(data["model"], dialogue))
    rows = data["rows"]
    require(len(rows) == len(expected) * 4 and rows, "Missing measurements")
    for i, (code, event, model) in enumerate(expected):
        require(model["weights_sha256"] == meta["weights_sha256"], "Wrong model")
        group = rows[4 * i : 4 * i + 4]
        require(
            [r["variant"] for r in group] == list(ORDERS[0] + ORDERS[1]),
            "Order changed",
        )
        for r in group:
            require(
                r["case"] == code
                and r["seq"] == event["seq"]
                and r["prompt_sha256"] == sha256(event["prompt"].encode()).hexdigest(),
                "Changed prompt",
            )
            require(
                r["original"] == (r["ids"] == event["ids"])
                and (dialogue or r["ids"] == group[0]["ids"])
                and decode(r["ids"]) == r["text"],
                "Token parity",
            )
            require(
                0 < r["first_ns"] <= r["duration_ns"]
                and r["backend"] == "cuda_graph"
                and r["fallback"] is None
                and r["reused"] > 0,
                "Invalid timing or cache",
            )
            proof = r["lookup"]
            if r["variant"] == "stream":
                require(proof is None, "Lookup in reference arm")
            else:
                require(
                    proof
                    and proof["width"] == 6
                    and 0 <= proof["matched"] <= proof["proposed"]
                    and proof["blocks"] + proof["matched"] == proof["confirmed"]
                    and len(r["ids"]) - 1 <= proof["confirmed"] <= len(r["ids"]) + 4,
                    "Block accounting",
                )
    stats = summary(rows)
    require(stats == data.get("summary", stats), "Mismatched summary")
    if dialogue:
        pairs = comparison(rows)
        require(
            data.get("comparison") == pairs, "Inconsistent cross-decoder comparison"
        )
        return dict(stats, comparison=pairs)
    return stats


def benchmark(key, out, dialogue=False):
    from streamrua.devices import allocate

    os.environ.setdefault("STREAMRUA_GPUS", "0,1,2,3")
    card = allocate(1)[0][0]
    os.environ["CUDA_VISIBLE_DEVICES"] = card["uuid"]
    from streamrua.camera.worker import generate, start
    from streamrua.camera.accelerate import Engine
    from streamrua.camera.policy import motion, planned_motion

    out.mkdir(parents=True, exist_ok=False)
    model, p, meta = start(True, 2, key)
    meta.update(gpu=card["name"], cuda_index=int(card["index"]))
    engine = Engine(model, p, lookup=True)
    decoders = {"stream": engine.decoder, "lookup": engine.motion_decoder}
    for decoder in decoders.values():
        engine.motion_decoder = decoder
        for prompt in [motion("M U", None), planned_motion("SEND M U", None)]:
            generate(model, p, prompt, limit=12, engine=engine)
    rows = []
    with (out / "trials.jsonl").open("x", buffering=1) as f:
        for code, e, replica in samples(key, dialogue):
            require(
                replica["weights_sha256"] == meta["weights_sha256"], "Wrong weights"
            )
            message = e["prompt"].removeprefix(HEADER).removesuffix(TRAILER)
            for variant in ORDERS[0] + ORDERS[1]:
                engine.motion_decoder = decoders[variant]
                lines = []
                r = generate(
                    model, p, message, on_line=lines.append, limit=160, engine=engine
                )
                require(
                    r["prompt"] == e["prompt"] and r["input_ids"] == e["input_ids"],
                    "Changed input IDs",
                )
                require(
                    [line["line"] for line in lines]
                    == [s.strip() for s in r["text"].splitlines() if s.strip()],
                    "Line stream and model response differ",
                )
                row = dict(
                    case=code,
                    seq=e["seq"],
                    variant=variant,
                    prompt_sha256=sha256(r["prompt"].encode()).hexdigest(),
                    first_ns=lines[0]["decoded_ns"] - r["start_ns"],
                    duration_ns=r["end_ns"] - r["start_ns"],
                    text=r["text"],
                    ids=r["ids"],
                    original=r["ids"] == e["ids"],
                    backend=r["backend"],
                    fallback=r["fallback"],
                    reused=(r["cache"] or {}).get("reused_tokens", 0),
                    lookup=r.get("lookup"),
                )
                rows.append(row)
                print(json.dumps(row, separators=(",", ":")), file=f)
                print(
                    code,
                    e["seq"],
                    variant,
                    row["original"],
                    round(row["first_ns"] / 1e6, 2),
                    round(row["duration_ns"] / 1e6, 2),
                )
    data = dict(model=key, meta=meta, rows=rows, summary=summary(rows))
    if dialogue:
        data.update(suite="dialogue", comparison=comparison(rows))
    (out / "results.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "path", type=Path, help="Result JSON, or a fresh directory with --run"
    )
    p.add_argument("--run", choices=["4b", "9b"], help="Use one idle CUDA device")
    p.add_argument(
        "--dialogue",
        action="store_true",
        help="Use the independent four-turn dialogue set with --run 9b",
    )
    args = p.parse_args()
    if args.dialogue and args.run != "9b":
        p.error("--dialogue requires --run 9b")
    data = (
        benchmark(args.run, args.path, args.dialogue)
        if args.run
        else json.loads(args.path.read_text())
    )
    print(audit(data))


if __name__ == "__main__":
    main()
