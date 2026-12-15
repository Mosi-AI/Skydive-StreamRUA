"""Compare recorded actions to a fresh, unpatched Transformers greedy replay.

Use trusted, raw runs. This check is independent of the static decoder, CUDA
graphs and system prefix cache. It never executes or modifies a recorded run.
"""

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamrua.devices import allocate
from streamrua.integrity import verify_weights
from streamrua.model import decide, load_model
from streamrua.program import compile_text
from tools.prefix_probe import captures


def check(output, runs):
    output.mkdir(parents=True, exist_ok=False)
    sha = verify_weights(os.environ["STREAMRUA_WEIGHTS"])
    card = allocate(1)[0][0]
    os.environ.update(
        CUDA_VISIBLE_DEVICES=card["uuid"],
        STREAMRUA_EAGER="1",
        STREAMRUA_VISION_GRAPH="off",
        STREAMRUA_ACTOR_PREFIX="off",
        STREAMRUA_PREFIX="off",
        STREAMRUA_VISION_BATCH="off",
    )
    model, processor, ids = load_model()
    import torch

    rows = []
    with (
        torch.inference_mode(),
        (output / "pairs.jsonl").open("x", buffering=1) as sink,
    ):
        for folder in runs:
            with zipfile.ZipFile(folder / "inference.zip") as z:
                for request, images in captures(folder, 0):
                    if request["kind"] != "command":
                        continue
                    saved = json.loads(z.read(f"{request['seq']:05}/output.json"))
                    if saved.get("prefix", "off") != "off":
                        raise ValueError("Expected the image-first layout")
                    result = decide(model, processor, ids, request, images)
                    if (
                        result["prompt"] != saved["prompt"]
                        or result["rgb_sha256"] != saved["rgb_sha256"]
                    ):
                        raise ValueError("Visual inputs do not match")
                    row = dict(
                        run=folder.name,
                        seq=request["seq"],
                        version=request["version"],
                        rgb_sha256=result["rgb_sha256"],
                        same_raw=saved["raw_top_id"] == result["raw_top_id"],
                        same_choice=saved["selected"] == result["selected"],
                        max_logit_delta=max(
                            abs(v - saved["logits"][k])
                            for k, v in result["logits"].items()
                        ),
                        tokens=0,
                        matched=0,
                    )
                    if "program" in saved:
                        code = saved["program"]
                        text = compile_text(processor, request, saved["selected"])
                        if text != code["prompt"]:
                            raise ValueError("Motion input does not match")
                        model.model.rope_deltas = None
                        inputs = processor.tokenizer(text, return_tensors="pt").to(
                            model.device
                        )
                        expected = code["ids"]
                        got = model.generate(
                            **inputs,
                            do_sample=False,
                            use_cache=True,
                            max_new_tokens=len(expected),
                        )[0, inputs.input_ids.shape[-1] :].tolist()
                        row.update(
                            tokens=len(expected),
                            matched=sum(a == b for a, b in zip(got, expected)),
                            stop=code["stop_reason"],
                            exact=got == expected,
                            prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                            saved_ids=expected,
                            generated_ids=got,
                            text_matches=processor.tokenizer.decode(
                                got, skip_special_tokens=True
                            )
                            == code["text"],
                        )
                    print(json.dumps(row), file=sink)
                    print(
                        folder.name,
                        request["version"],
                        row["same_choice"],
                        row["matched"],
                        "/",
                        row["tokens"],
                        flush=True,
                    )
                    rows.append(row)
    summary = dict(
        weights_sha256=sha,
        model=type(model).__name__,
        hardware=card["name"],
        visual=len(rows),
        visual_matches=sum(r["same_choice"] for r in rows),
        raw_matches=sum(r["same_raw"] for r in rows),
        generated=sum("exact" in r for r in rows),
        exact=sum(r.get("exact", False) for r in rows),
        tokens=sum(r["tokens"] for r in rows),
        matches=sum(r["matched"] for r in rows),
    )
    print(summary)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return bool(rows) and all(
        r["same_choice"]
        and r["same_raw"]
        and r.get("exact", True)
        and r.get("text_matches", True)
        for r in rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    raise SystemExit(0 if check(args.output, args.runs) else 1)
