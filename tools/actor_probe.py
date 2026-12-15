"""A/B replay of Fast-RUA's text-only motion pass on the original requests.

Use the model environment, a fresh output path, and raw runs with policy=arm.
The saved token trace is a third reference, independent of this replay.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamrua.devices import allocate
from streamrua.integrity import verify_weights
from streamrua.model import load_model
from streamrua.program import compile_text, generate


def programs(folders):
    for folder in folders:
        with zipfile.ZipFile(folder / "inference.zip") as z:
            for name in sorted(z.namelist()):
                if not name.endswith("/input.json"):
                    continue
                q = json.loads(z.read(name))
                if q["kind"] != "command":
                    continue
                reply = json.loads(z.read(name.replace("input.json", "output.json")))
                if "program" in reply:
                    yield folder.name, q, reply


def sample(model, proc, request, selected, fixed):
    model.actor_tokens = fixed
    code = generate(model, proc, request, selected, lambda _: None)
    start = code["start_ns"]
    return code["ids"], dict(
        backend=code["backend"],
        fallback=code["fallback"],
        cache=code["cache"],
        generated=len(code["ids"]),
        prompt=code["prompt_tokens"],
        first_ms=(code["t_ns"][0] - start) / 1e6,
        action_ms=(code["lines"][0]["decoded_ns"] - start) / 1e6
        if code["lines"]
        else None,
        full_ms=(code["end_ns"] - start) / 1e6,
        text=code["text"],
        error=code["error"],
    )


def summary(rows, mode):
    def quantile(key):
        values = sorted(r[mode][key] for r in rows if r[mode][key] is not None)
        if not values:
            return dict(n=0)
        return dict(
            n=len(values),
            p50=values[math.ceil(len(values) * 0.5) - 1],
            p95=values[math.ceil(len(values) * 0.95) - 1],
            max=values[-1],
        )

    return {k: quantile(k) for k in ("first_ms", "action_ms", "full_ms")}


def probe(paths, output):
    output.mkdir(exist_ok=False, parents=True)
    selected = list(programs(paths))
    if not selected:
        raise ValueError("No arm programs")
    digest = verify_weights(os.environ["STREAMRUA_WEIGHTS"])
    card = allocate(1)[0][0]
    os.environ["CUDA_VISIBLE_DEVICES"] = card["uuid"]
    from streamrua.actor_cache import system_tokens

    model, proc, _ = load_model()
    fixed = system_tokens(proc.tokenizer)
    _, q, previous = selected[0]
    for tokens in (None, fixed):
        sample(model, proc, q, previous["selected"], tokens)
    rows = []
    with (output / "pairs.jsonl").open("x", buffering=1) as log:
        for i, (name, q, previous) in enumerate(selected):
            sel = previous["selected"]
            recorded = previous["program"]
            prompt = compile_text(proc, q, sel)
            if prompt != recorded["prompt"]:
                raise ValueError("Different program prompt")
            row = dict(
                run=name,
                seq=q["seq"],
                version=q["version"],
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            )
            tokens = {}
            for mode in ("reuse", "full") if i % 2 else ("full", "reuse"):
                tokens[mode], row[mode] = sample(
                    model, proc, q, sel, fixed if mode == "reuse" else None
                )
            row["identical"] = tokens["full"] == tokens["reuse"]
            row["matches_recording"] = tokens["full"] == recorded["ids"]
            row["hit"] = row["reuse"]["cache"]["hit"]
            rows.append(row)
            print(json.dumps(row), file=log)
            print(
                name,
                q["seq"],
                row["identical"],
                row["matches_recording"],
                row["full"]["action_ms"],
                row["reuse"]["action_ms"],
                flush=True,
            )
    result = dict(
        weights_sha256=digest,
        hardware=card["name"],
        n=len(rows),
        hits=sum(r["hit"] for r in rows),
        equal=sum(r["identical"] for r in rows),
        matches_recording=sum(r["matches_recording"] for r in rows),
        tokens=sum(r["full"]["generated"] for r in rows),
        full=summary(rows, "full"),
        reuse=summary(rows, "reuse"),
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return all(
        r["identical"]
        and r["matches_recording"]
        and r["hit"]
        and not r["full"]["error"]
        for r in rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    raise SystemExit(0 if probe(args.runs, args.output) else 1)
