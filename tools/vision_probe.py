"""Measure a fixed camera CUDA graph against the pinned eager image tower.

The language model and processor are held constant. Inputs come only from
recorded, trusted local runs. No simulator or internet access is required.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamrua.devices import allocate
from streamrua.integrity import verify_weights
from streamrua.model import decide, load_model
from tools.prefix_probe import captures


def latency(items):
    ordered = sorted(items)

    def percentile(f):
        return ordered[math.ceil(len(ordered) * f) - 1]

    return dict(
        n=len(ordered), p50=percentile(0.5), p95=percentile(0.95), max=ordered[-1]
    )


def measure(runs, output, per_phase):
    output.mkdir(parents=True, exist_ok=False)
    sha = verify_weights(os.environ["STREAMRUA_WEIGHTS"])
    gpu = allocate(1)[0][0]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    os.environ["STREAMRUA_VISION_GRAPH"] = "off"
    os.environ["STREAMRUA_FUSED_DELTA"] = "off"
    os.environ["STREAMRUA_PREFIX"] = "off"
    from streamrua.vision_graph import VisionGraph

    model, proc, ids = load_model()
    graph = VisionGraph(model).install()

    def run(q, images, enabled):
        graph.enabled = enabled
        result = decide(model, proc, ids, q, images)
        if graph.failure:
            raise RuntimeError(graph.failure)
        return dict(
            total_ms=result["inference_ms"],
            forward_ms=(result["forward_end_ns"] - result["forward_start_ns"]) / 1e6,
            logits=result["logits"],
            raw=result["raw_top_id"],
            selected=result["selected"],
            sha256=result["rgb_sha256"],
            tokens=result["token_count"],
        )

    initial = next(captures(runs[0], per_phase))
    for mode in (False, True, False, True):
        run(*initial, mode)
    warm = graph.calls
    rows = []
    with (output / "pairs.jsonl").open("x", buffering=1) as sink:
        for d in runs:
            for q, images in captures(d, per_phase):
                pair = dict(
                    run=d.name,
                    seq=q["seq"],
                    version=q["version"],
                    step=q["step"],
                    kind=q["kind"],
                )
                for enabled in (False, True) if len(rows) % 2 else (True, False):
                    pair["graph" if enabled else "eager"] = run(q, images, enabled)
                pair["identical"] = all(
                    pair["graph"][k] == pair["eager"][k]
                    for k in ("logits", "raw", "selected", "sha256")
                )
                print(json.dumps(pair), file=sink)
                rows.append(pair)
            print(d.name, len(rows), graph.calls, flush=True)
    summary = dict(
        part="vision",
        n=len(rows),
        replays=graph.calls - warm,
        identical=sum(r["identical"] for r in rows),
        distinct_inputs=len({tuple(r["graph"]["sha256"]) for r in rows}),
        hardware=gpu["name"],
        weights_sha256=sha,
        **{
            m: {k: latency(r[m][k] for r in rows) for k in ("forward_ms", "total_ms")}
            for m in ("eager", "graph")
        },
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return len(rows) > 0 and graph.calls - warm == len(rows) == summary["identical"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--per-phase", type=int, default=4)
    args = parser.parse_args()
    raise SystemExit(0 if measure(args.runs, args.output, args.per_phase) else 1)
