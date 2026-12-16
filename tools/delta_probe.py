"""Compare DeltaNet graphs or greedy motion decoders on all recorded policy inputs.

Run with the model interpreter and one idle card. Both paths use fresh images,
separate motion prefix caches, and identical greedy stopping rules. The
measurement is per-request inference time, never a physical reaction time.
"""

import argparse
import json
import hashlib
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_pairs import require, ranks
from streamrua.model import load_model, decide
from streamrua.program import generate
from streamrua.devices import allocate
from streamrua.integrity import verify_weights
from streamrua.graph import DeltaGraph


NAMES = ("reference", "fused")
DECODERS = ("greedy", "lookup")


def statistics(rows, name):
    items = [r[name] for r in rows]
    fields = (
        "visual_ms",
        "first_token_ms",
        "first_xyz_ms",
        "full_ms",
        "vision_and_xyz_ms",
    )
    return dict(
        n=len(items),
        passed=sum(r["passed"] for r in items),
        matched=sum(r.get("matched", 0) for r in items),
        tokens=sum(r.get("tokens", 0) for r in items),
        **{k: ranks(r[k] for r in items if k in r) for k in fields},
    )


def audit(studies, data, stock, *, lookup=0):
    """Audit the two counterbalanced runs, including the original timing-only log."""
    from tools.reproduce import align

    checks = align(data, stock)
    names = DECODERS if lookup else NAMES
    require(len(studies) == 2, "Missing reverse order")
    reports = []
    for order, study in enumerate(studies):
        summary, pairs = study["summary"], study["pairs"]
        rich = "layers" in summary
        require(
            len(pairs) == len(checks)
            and summary["weights_sha256"] == data["weights_sha256"]
            and summary["hardware"] == "NVIDIA GeForce RTX 4090"
            and summary["torch"] == "2.7.1+cu128"
            and summary.get("lookup_width", 0) == lookup
            and (rich or not (order or lookup))
            and (
                not rich
                or (summary["layers"] == 24 and summary["first"] == names[order])
            ),
            "DeltaNet experiment setup",
        )
        for i, (row, (case, cmd, pair)) in enumerate(zip(pairs, checks)):
            require(
                row["case"] == case
                and all(row[k] == cmd[k] for k in ("version", "seq", "attempt"))
                and (not rich or row["first"] == names[(order + i) % 2]),
                "DeltaNet experiment order",
            )
            for name in names:
                value = row[name]
                require(
                    all(
                        value[k] is True
                        for k in ("passed", "same_logits", "same_raw", "same_choice")
                    )
                    and 0 < value["visual_ms"] < math.inf
                    and ("tokens" in value) == ("saved_ids" in pair)
                    and ("ids" in value) == (rich and "saved_ids" in pair),
                    "DeltaNet decision or coverage",
                )
                if rich:
                    require(
                        value["fused"] is (bool(lookup) or name == "fused")
                        and value["visual_graph_calls"] == summary["layers"]
                        and value["inputs"] == cmd["rgb_sha256"]
                        and value["prompt_sha256"]
                        == hashlib.sha256(cmd["prompt"].encode()).hexdigest()
                        and all(
                            value[k] == cmd[k]
                            for k in ("selected", "logits", "raw_top_id")
                        ),
                        "DeltaNet visual evidence",
                    )
                if "saved_ids" not in pair:
                    continue
                require(
                    value["same_program"] is True
                    and value["matched"] == value["tokens"] == len(pair["saved_ids"])
                    and 0
                    < value["first_token_ms"]
                    <= value["first_xyz_ms"]
                    <= value["full_ms"]
                    < math.inf
                    and value["vision_and_xyz_ms"]
                    == value["visual_ms"] + value["first_xyz_ms"],
                    "DeltaNet program or timing",
                )
                if rich:
                    require(
                        value["motion_graph_calls"] == summary["layers"]
                        and value["motion_sha256"] == pair["prompt_sha256"]
                        and value["ids"] == pair["saved_ids"],
                        "DeltaNet motion evidence",
                    )
                if name == "lookup":
                    stats = value["lookup"]
                    require(
                        stats["width"] == lookup
                        and 0 < stats["blocks"] <= value["tokens"] - 1
                        and 0
                        <= stats["matched"]
                        <= stats["proposed"]
                        <= stats["blocks"] * (lookup - 1)
                        and stats["matched"] + stats["blocks"] == stats["confirmed"]
                        and value["tokens"] - 1
                        <= stats["confirmed"]
                        < value["tokens"] - 1 + lookup,
                        "Lookup verification counts",
                    )
        for name in names:
            require(summary[name] == statistics(pairs, name), "DeltaNet summary")
        reports.append(
            dict(
                first=names[order],
                raw=rich,
                **{name: summary[name]["vision_and_xyz_ms"] for name in names},
            )
        )
    return reports


def measure(output, fused_first=False, lookup=0):
    from tools.reproduce import DATA, align, images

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
    fused = DeltaGraph(ref.original, fused=True)
    if lookup:
        from streamrua.lookahead import LookupDecoder

        backends = {
            "greedy": (fused, Decoder(model)),
            "lookup": (fused, LookupDecoder(model, lookup)),
        }
    else:
        backends = {
            "reference": (ref, Decoder(model)),
            "fused": (fused, Decoder(model)),
        }

    def run(mode, cmd, example, frames):
        graph, decoder = backends[mode]
        for layer in modules:
            layer.chunk_gated_delta_rule = graph
        model.streamrua_graph = graph
        model.arm_decoder = decoder
        count = graph.calls
        result = decide(model, proc, ids, cmd, frames)
        vision_calls = graph.calls - count
        row = dict(
            visual_ms=result["inference_ms"],
            visual_graph_calls=vision_calls,
            fused=bool(graph.fused),
            inputs=result["rgb_sha256"],
            prompt_sha256=hashlib.sha256(result["prompt"].encode()).hexdigest(),
            raw_top_id=result["raw_top_id"],
            selected=result["selected"],
            logits=result["logits"],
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
                f"Unexpected decoder {code['backend']} {code['fallback']}",
            )

            def elapsed(n):
                return (n - code["start_ns"]) / 1e6

            row.update(
                motion_graph_calls=graph.calls - count - vision_calls,
                motion_sha256=hashlib.sha256(code["prompt"].encode()).hexdigest(),
                ids=code["ids"],
                first_token_ms=elapsed(code["t_ns"][0]),
                first_xyz_ms=elapsed(code["lines"][0]["decoded_ns"]),
                full_ms=elapsed(code["end_ns"]),
                tokens=len(code["ids"]),
                matched=sum(a == b for a, b in zip(code["ids"], example["saved_ids"])),
                same_program=code["ids"] == example["saved_ids"],
            )
            row["vision_and_xyz_ms"] = row["visual_ms"] + row["first_xyz_ms"]
            if mode == "lookup":
                row["lookup"] = code["lookup"]
        row["passed"] = all(row[k] for k in row if k.startswith("same_"))
        return row

    rows = []
    with torch.inference_mode(), (output / "pairs.jsonl").open("x", buffering=1) as out:
        order = tuple(reversed(backends)) if fused_first else tuple(backends)
        for name in order + order[::-1]:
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
            current = order if n % 2 == 0 else order[::-1]
            row["first"] = current[0]
            for name in current:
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
    summary["first"] = order[0]
    if lookup:
        summary["lookup_width"] = lookup
    summary["layers"] = len(modules)
    for name in backends:
        summary[name] = statistics(rows, name)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return all(summary[k]["passed"] == len(rows) for k in backends)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--fused-first",
        "--reverse",
        action="store_true",
        help="Reverse warm-up and paired order",
    )
    p.add_argument(
        "--lookup",
        type=int,
        choices=range(2, 9),
        default=0,
        help="Compare single-token and verified blocks, both with fused prefill",
    )
    args = p.parse_args()
    raise SystemExit(0 if measure(args.output, args.fused_first, args.lookup) else 1)
