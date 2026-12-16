"""Ask the unmodified 4B checkpoint how changed inputs affect its answers.

Replay inputs only, CPU FP32. The measurement changes are hypothetical. The
outputs are never sent to a simulator and never count as physical successes.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamrua.integrity import verify_weights
from streamrua.model import TOKENS, decide
from streamrua.program import compile_text, parse
from tools.reproduce import DATA, images


def measurements(initial):
    edits = {
        "home": [127, 41],
        "other": [-106, -203],
        "basket": [21, 239],
    }
    for key in ("recorded", *edits, "all"):
        m = deepcopy(initial)
        boxes = m["cartons"]
        if key in ("home", "all"):
            boxes[1]["home"][:2] = edits["home"]
        if key in ("other", "all"):
            boxes[0]["center"][:2] = edits["other"]
        if key in ("basket", "all"):
            m["basket"][:2] = edits["basket"]
        yield key, m


def compare(reference, actual, after):
    """Score only after generation. Permit precisely the changed XY fields."""
    group = ((0, 1, 3), (4, 5, 7), (8, 9, 11))
    xy = [
        after["cartons"][1]["home"][:2],
        after["cartons"][0]["center"][:2],
        after["basket"][:2],
    ]
    expected = [parse(line).data() for line in reference.splitlines() if line.strip()]
    for indexes, pos in zip(group, xy, strict=True):
        for i in indexes:
            expected[i]["xyz_mm"][:2] = pos
    try:
        calls = [parse(line).data() for line in actual.splitlines() if line.strip()]
    except ValueError as e:
        return dict(parsed=False, error=str(e), same_except_xy=False)
    return dict(parsed=True, same_except_xy=calls == expected)


def run(model, processor, emit):
    import torch

    data = json.loads((DATA / "decisions.json").read_text())["episodes"]
    tok = processor.tokenizer
    choices = [tok.encode(t, add_special_tokens=False) for t in TOKENS]
    if not all(len(item) == 1 for item in choices):
        raise ValueError("Expected one token per selection")
    ids = [x[0] for x in choices]
    with torch.inference_mode():
        # These two initial requests have the very same three images.
        for label, version in (("D01", 1), ("D03", 1), ("D05", 2)):
            c = data[label]["commands"][version - 1]
            scene, a, b = images(c)
            q = {
                k: c[k]
                for k in ("instruction", "previous", "held", "paused", "seq", "version")
            }
            for reverse in [False, True]:
                if reverse and q["held"]:
                    q["held"] = 3 - q["held"]
                result = decide(
                    model,
                    processor,
                    ids,
                    q,
                    [scene, b, a] if reverse else [scene, a, b],
                )
                selected = result["selected"]
                picked = (
                    str(3 - int(selected))
                    if reverse and selected in ("1", "2")
                    else selected
                )
                emit(
                    dict(
                        stage="vision",
                        case=label,
                        version=version,
                        reverse=reverse,
                        rgb_sha256=result["rgb_sha256"],
                        instruction=q["instruction"],
                        held=q["held"],
                        selected=selected,
                        raw=result["raw_top_text"],
                        scores=result["logits"],
                        margin=result["margin"],
                        same_physical_choice=picked == c["selected"],
                    )
                )
                if label == "D05" and not reverse:
                    fixed_choice = selected
        c = data["D05"]["commands"][1]
        q = {"held": c["held"]}
        for name, m in measurements(c["measurements"]):
            q["measurements"] = m
            prompt = compile_text(processor, q, fixed_choice)
            batch = tok(prompt, return_tensors="pt")
            model.model.rope_deltas = None
            output = model.generate(
                **batch, do_sample=False, use_cache=True, max_new_tokens=240
            )
            generated = output[0, batch.input_ids.size(-1) :].tolist()
            text = tok.decode(generated, skip_special_tokens=True)
            emit(
                dict(
                    stage="motion",
                    case="D05",
                    version=2,
                    variant=name,
                    selected=fixed_choice,
                    held=q["held"],
                    measurements=m,
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    text=text,
                    generated_ids=generated,
                    **compare(c["program"]["text"], text, m),
                )
            )


def cpu_model(threads, profile="4b", folder=None):
    """Load a verified dense checkpoint for the CPU diagnostics."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if profile == "4b":
        path = Path(folder or os.environ["STREAMRUA_WEIGHTS"])
        digest = verify_weights(path)
        name = "Fast-RUA-4B-SFT"
    elif profile == "9b":
        from experiments.models.download import check, default_dir
        from experiments.models.identity import Profile

        path = Path(folder or default_dir(profile))
        check(path, profile, quiet=True)
        identity = Profile(profile)
        digest, name = identity.sha256, identity.name
    else:
        raise ValueError("Expected a dense Qwen3.5 checkpoint")
    import torch
    import transformers

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    processor = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.float32,
        device_map={"": "cpu"},
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    model.streamrua_graph = None
    info = dict(
        model=name,
        weights_sha256=digest,
        device="cpu",
        dtype=str(model.dtype),
        torch=torch.__version__,
        transformers=transformers.__version__,
        threads=threads,
    )
    return model, processor, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh output directory"
    )
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model, processor, info = cpu_model(args.threads)
    rows = []
    with (args.output / "rows.jsonl").open("x", buffering=1) as stream:

        def record(row):
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=stream)
            print(
                row["case"],
                row.get("variant", row.get("reverse")),
                row.get("selected"),
                row.get("same_except_xy", row.get("same_physical_choice")),
                flush=True,
            )

        run(model, processor, record)
    res = dict(
        **info,
        scope="Offline input perturbations. No simulated controls were executed.",
        rows=rows,
    )
    export(res, args.output)


def export(res, folder):
    (folder / "attribution.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + "\n"
    )
    (folder / "attribution.js").write_text(
        "window.INPUT_TEST="
        + json.dumps(res, ensure_ascii=False, separators=(",", ":"))
        + ";\n"
    )


if __name__ == "__main__":
    main()
