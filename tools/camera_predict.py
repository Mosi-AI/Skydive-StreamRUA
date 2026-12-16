"""Regenerate the posted camera requests with a local dense checkpoint.

All inputs are taken as stored. This isolates prediction and cache parity from
the physics tests. Each timing excludes weight load, and includes preprocessing.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median

from PIL import Image

from streamrua.camera.audit import (
    HEADER,
    TRAILER,
    VISION,
    load_public,
    require,
    streams,
)
from streamrua.camera.worker import generate, start

DATA = Path(__file__).resolve().parents[1] / "docs/data/camera"
LIMITS = {"resolve": 48, "vision": 12, "plan": 24, "motion": 160}


def samples(code, profile):
    d = load_public(code)
    streams(d, strict=True)
    for item in d["events"]:
        if item.get("kind") not in LIMITS:
            continue
        rec = d["config"]["replicas"][item["worker"]]
        if rec["model"] != "Fast-RUA-" + profile.upper() + "-SFT":
            continue
        image = None
        if item["kind"] == "vision":
            with Image.open(DATA / code / (str(item["seq"]) + ".webp")) as im:
                image = im.convert("RGB")
                require(
                    sha256(image.tobytes()).hexdigest() == item["rgb"],
                    "Incorrect pixels",
                )
        prompt = (
            item["prompt"]
            .removeprefix(HEADER)
            .removeprefix(VISION)
            .removesuffix(TRAILER)
        )
        yield item, rec, prompt, image


def compare(model, p, engine, event, prompt, image, variant, limit):
    sent = []
    r = generate(
        model,
        p,
        prompt,
        image,
        on_line=sent.append if event["kind"] == "motion" else None,
        limit=limit,
        engine=engine if variant == "stream" else None,
    )
    require(
        all(r[k] == event[k] for k in ("prompt", "tokens_in", "input_ids", "grid")),
        "Tokenized inputs changed",
    )
    if event["kind"] == "motion":
        require(
            [x["line"] for x in sent]
            == [line.strip() for line in r["text"].splitlines() if line.strip()],
            "Wrong line stream",
        )
    start_ns = r["start_ns"]
    return dict(
        variant=variant,
        seq=event["seq"],
        kind=event["kind"],
        ids=r["ids"],
        text=r["text"],
        duration_ms=round((r["end_ns"] - start_ns) / 1e6, 3),
        first_token_ms=round((r["token_ns"][0] - start_ns) / 1e6, 3),
        first_line_ms=round((sent[0]["decoded_ns"] - start_ns) / 1e6, 3)
        if sent
        else None,
        cache=r.get("cache"),
        backend=r.get("backend", "stock"),
        fallback=r.get("fallback"),
        matches_recording=r["ids"] == event["ids"],
        vision_calls=r.get("vision_calls"),
        vision_failure=r.get("vision_failure"),
        delta_calls=r.get("delta_calls"),
    )


def summarize(rows):
    counts = {}
    for v in ("stock", "stream"):
        group = [r for r in rows if r["variant"] == v]
        if not group:
            continue
        called = [r["first_line_ms"] for r in group if r["first_line_ms"] is not None]
        counts[v] = dict(
            requests=len(group),
            output_tokens=sum(len(r["ids"]) for r in group),
            identical=sum(r["matches_recording"] for r in group),
            parity=sum(r["parity"] for r in group if r["parity"] is not None),
            reused_tokens=sum(
                (r["cache"] or {}).get("reused_tokens", 0) for r in group
            ),
            first_line_ms=median(called) if called else None,
        )
    return counts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profile", choices=["4b", "9b"])
    cli.add_argument("output", type=Path)
    cli.add_argument("--case", action="append", default=[])
    cli.add_argument("--engine", choices=["stock", "stream", "both"], default="both")
    cli.add_argument("--threads", type=int, default=6)
    cli.add_argument("--gpu", action="store_true")
    cli.add_argument(
        "--tiny",
        action="store_true",
        help="CPU only. Test cache parity on a small random model.",
    )
    cli.add_argument("--reverse", action="store_true")
    q = cli.parse_args()
    if not 1 <= q.threads <= 32 or q.gpu and q.tiny:
        cli.error("Use 1–32 threads. --tiny uses the CPU.")
    if q.output.exists():
        cli.error("Use a new output directory")
    if q.gpu:
        from streamrua.devices import allocate

        os.environ.setdefault("STREAMRUA_GPUS", "0,1,2,3")
        os.environ["CUDA_VISIBLE_DEVICES"] = allocate(1)[0][0]["uuid"]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from streamrua.camera.accelerate import Engine

    if q.tiny:
        import torch
        from transformers import AutoProcessor
        from tools.decode_check import tiny

        torch.set_num_threads(q.threads)
        folder = os.environ["STREAMRUA_WEIGHTS"]
        p = AutoProcessor.from_pretrained(folder, local_files_only=True)
        model = tiny(folder, "cpu").float()
        meta = dict(model="random tiny Qwen3.5", device="cpu", dtype="float32")
    else:
        model, p, meta = start(q.gpu, q.threads, q.profile)
    engine = Engine(model, p) if q.engine != "stock" else None
    cases = q.case or ["change", "swap", "repeat"]
    variants = ["stock", "stream"] if q.engine == "both" else [q.engine]
    if q.reverse:
        variants.reverse()
    q.output.mkdir()
    rows = []
    with (q.output / "replies.jsonl").open("x", buffering=1) as raw:
        for case in cases:
            for event, record, prompt, image in samples(case, q.profile):
                if not q.tiny:
                    require(
                        record["weights_sha256"] == meta["weights_sha256"],
                        "Wrong weights",
                    )
                limit = 4 if q.tiny else LIMITS[event["kind"]]
                records = [
                    compare(model, p, engine, event, prompt, image, v, limit)
                    for v in variants
                ]
                equal = (
                    records[0]["ids"] == records[-1]["ids"]
                    if len(records) == 2
                    else None
                )
                for r in records:
                    r.update(case=case, parity=equal)
                    print(json.dumps(r, ensure_ascii=False), file=raw)
                    print(
                        case,
                        r["seq"],
                        r["kind"],
                        r["variant"],
                        r["duration_ms"],
                        r["matches_recording"],
                        (r["cache"] or {}).get("reason"),
                        r["backend"],
                        flush=True,
                    )
                    rows.append(r)
    require(rows, "No requests with this profile")
    result = dict(meta=meta, cases=cases, summary=summarize(rows), rows=rows)
    (q.output / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(result["summary"], flush=True)
    require(
        not any(r["parity"] is False or r["fallback"] for r in rows),
        "Decoder mismatch or fallback",
    )


if __name__ == "__main__":
    main()
