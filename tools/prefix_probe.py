"""Paired 4B replay of fresh captured RGB frames with and without text reuse.

Only the layout-matched "full" and "reuse" arms test the cache. The image-first
"off" arm diagnoses prompt sensitivity and is excluded from the timing claim.
"""

import argparse
import hashlib
import io
import json
import math
import os
import sys
import zipfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamrua.devices import allocate
from streamrua.integrity import verify_weights
from streamrua.model import decide, load_model


def captures(folder, limit):
    counts = {}
    with zipfile.ZipFile(folder / "inference.zip") as source:
        for name in sorted(source.namelist()):
            if not name.endswith("/input.json"):
                continue
            q = json.loads(source.read(name))
            key = (q["version"], q["kind"], bool(q.get("grip_check")))
            if limit and counts.get(key, 0) >= limit:
                continue
            counts[key] = counts.get(key, 0) + 1
            q["notify"] = False
            images = [
                Image.open(io.BytesIO(source.read(name[:-10] + n))).convert("RGB")
                for n in ("scene.png", "crop-1.png", "crop-2.png")
            ]
            yield q, images


def metrics(rows):
    if not rows:
        return {"n": 0}

    def quant(mode, rank):
        return sorted(r[mode]["inference_ms"] for r in rows)[
            math.ceil(len(rows) * rank) - 1
        ]

    return dict(
        n=len(rows),
        p50={m: quant(m, 0.50) for m in ("full", "reuse")},
        p95={m: quant(m, 0.95) for m in ("full", "reuse")},
        max_logit_difference=max(r["difference"] for r in rows),
        raw_matches=sum(r["raw_match"] for r in rows),
        selected_matches=sum(r["selected_match"] for r in rows),
        matches_image_first=sum(r["prompt_match"] for r in rows),
        total_tokens_reused=sum(r["reuse"]["cache"]["reused_tokens"] for r in rows),
    )


def probe(folders, output, limit):
    output.mkdir(exist_ok=False, parents=True)
    digest = verify_weights(os.environ["STREAMRUA_WEIGHTS"])
    card = allocate(1)[0][0]
    os.environ["CUDA_VISIBLE_DEVICES"] = card["uuid"]
    model, proc, ids = load_model()
    rows = []

    def infer(mode, req, imgs):
        model.streamrua_prefix = mode
        ret = decide(model, proc, ids, req, imgs)
        return dict(
            prompt_sha256=hashlib.sha256(ret["prompt"].encode()).hexdigest(),
            **{
                k: ret[k]
                for k in (
                    "cache",
                    "token_count",
                    "rgb_sha256",
                    "raw_top_id",
                    "selected",
                    "margin",
                    "logits",
                    "inference_ms",
                )
            },
        )

    first = next(captures(folders[0], limit))
    for mode in ["off", "full", "reuse", "reuse"]:
        infer(mode, *first)
    with (output / "pairs.jsonl").open("x", buffering=1) as log:
        for folder in folders:
            model.text_snapshot.reset()
            for q, imgs in captures(folder, limit):
                row = dict(
                    run=folder.name,
                    version=q["version"],
                    seq=q["seq"],
                    step=q["step"],
                    kind=q["kind"],
                )
                order = ("full", "reuse") if len(rows) % 2 == 0 else ("reuse", "full")
                for mode in ("off", *order):
                    row[mode] = infer(mode, q, imgs)
                full, reuse = row["full"], row["reuse"]
                if any(
                    full[k] != reuse[k]
                    for k in ("prompt_sha256", "token_count", "rgb_sha256")
                ):
                    raise ValueError("Mismatched inputs")
                row["difference"] = max(
                    abs(v - reuse["logits"][k]) for k, v in full["logits"].items()
                )
                row["raw_match"] = full["raw_top_id"] == reuse["raw_top_id"]
                row["selected_match"] = full["selected"] == reuse["selected"]
                row["prompt_match"] = full["selected"] == row["off"]["selected"]
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), file=log)
            print(folder.name, metrics(rows), flush=True)
    summary = dict(
        weights_sha256=digest,
        hardware=card["name"],
        all=metrics(rows),
        hits=metrics([r for r in rows if r["reuse"]["cache"]["hit"]]),
        misses=metrics([r for r in rows if not r["reuse"]["cache"]["hit"]]),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return bool(rows) and all(r["selected_match"] and r["raw_match"] for r in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--per-phase", type=int, default=5, help="0 for every frame")
    args = parser.parse_args()
    raise SystemExit(0 if probe(args.runs, args.output, args.per_phase) else 1)
