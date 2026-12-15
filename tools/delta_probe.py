"""Compare original and fused DeltaNet graphs on all published policy inputs.

Run with the model interpreter and one idle card. Both paths use fresh images,
separate motion prefix caches, and identical greedy stopping rules. The
measurement is per-request inference time, never a physical reaction time.
"""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.reproduce import DATA, align, images, require
from tools.vision_probe import latency
from streamrua.model import load_model, decide
from streamrua.program import generate
from streamrua.devices import allocate
from streamrua.integrity import verify_weights
from streamrua.graph import DeltaGraph


def measure(output):
    output.mkdir(parents=True, exist_ok=False)
    sha = verify_weights(os.environ["STREAMRUA_WEIGHTS"])
    os.environ.update(
        CUDA_VISIBLE_DEVICES=allocate(1)[0][0]["uuid"],
        STREAMRUA_EAGER="0",
        STREAMRUA_FUSED_DELTA="off",
        STREAMRUA_ACTOR_PREFIX="reuse",
        STREAMRUA_PREFIX="off",
        STREAMRUA_VISION_BATCH="on",
        STREAMRUA_VISION_GRAPH="on",
    )
    import torch
    from streamrua.decode import Decoder

    checks = align(
        *(
            json.loads((DATA / name).read_text())
            for name in ("decisions.json", "stock.json")
        )
    )
    model, proc, ids = load_model()
    ref = model.streamrua_graph
    modules = [
        m for m in model.modules() if getattr(m, "chunk_gated_delta_rule", None) is ref
    ]
    require(modules, "No DeltaNet layers")
    backends = {
        "reference": (ref, Decoder(model)),
        "fused": (DeltaGraph(ref.original, fused=True), Decoder(model)),
    }

    def run(mode, cmd, example, frames):
        graph, decoder = backends[mode]
        for layer in modules:
            layer.chunk_gated_delta_rule = graph
        model.streamrua_graph = graph
        model.arm_decoder = decoder
        result = decide(model, proc, ids, cmd, frames)
        row = dict(
            visual_ms=result["inference_ms"],
            same_logits=result["logits"] == cmd["logits"],
            same_raw=result["raw_top_id"] == cmd["raw_top_id"],
            same_choice=result["selected"] == cmd["selected"],
        )
        require(row["same_choice"], "Choice differs from recording")
        if cmd.get("program") is not None:
            code = generate(
                model,
                proc,
                cmd,
                result["selected"],
                lambda _: example["stop"] == "superseded",
            )
            require(
                code["backend"] == "cuda_graph" and not code["fallback"],
                "Unexpected decoder",
            )

            def elapsed(n):
                return (n - code["start_ns"]) / 1e6

            row.update(
                first_token_ms=elapsed(code["t_ns"][0]),
                first_xyz_ms=elapsed(code["lines"][0]["decoded_ns"]),
                full_ms=elapsed(code["end_ns"]),
                tokens=len(code["ids"]),
                matched=sum(a == b for a, b in zip(code["ids"], example["saved_ids"])),
                same_program=code["ids"] == example["saved_ids"],
            )
            row["vision_and_xyz_ms"] = row["visual_ms"] + row["first_xyz_ms"]
        row["passed"] = all(row[k] for k in row if k.startswith("same_"))
        return row

    rows = []
    with torch.inference_mode(), (output / "pairs.jsonl").open("x", buffering=1) as out:
        for name in ("reference", "fused", "fused", "reference"):
            _, cmd, pair = checks[0]
            run(name, cmd, pair, images(cmd))
        for n, (case, cmd, pair) in enumerate(checks):
            frames = images(cmd)
            row = dict(
                case=case,
                seq=cmd["seq"],
                version=cmd["version"],
                attempt=cmd["attempt"],
            )
            for name in (
                ("reference", "fused") if n % 2 == 0 else ("fused", "reference")
            ):
                row[name] = run(name, cmd, pair, frames)
            print(json.dumps(row), file=out)
            print(
                n + 1,
                case,
                cmd["version"],
                *[row[k]["passed"] for k in backends],
                flush=True,
            )
            rows.append(row)
    summary = {
        "weights_sha256": sha,
        "hardware": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
    }
    for name in backends:
        items = [r[name] for r in rows]
        fields = (
            "visual_ms",
            "first_token_ms",
            "first_xyz_ms",
            "full_ms",
            "vision_and_xyz_ms",
        )
        summary[name] = dict(
            n=len(items),
            passed=sum(r["passed"] for r in items),
            matched=sum(r.get("matched", 0) for r in items),
            tokens=sum(r.get("tokens", 0) for r in items),
            **{k: latency([r[k] for r in items if k in r]) for k in fields},
        )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return all(summary[k]["passed"] == len(rows) for k in backends)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    raise SystemExit(0 if measure(p.parse_args().output) else 1)
