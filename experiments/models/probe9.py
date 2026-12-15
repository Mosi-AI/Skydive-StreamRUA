"""Run a CPU-only 9B prompt check on real recorded observations.

Uses original Transformers FP32 greedy generation. This diagnostic cannot
execute any motion or establish a closed-loop success or a GPU latency.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from experiments.models.download import default_dir
from streamrua.model import TOKENS, decide
from streamrua.program import compile_text, motion_goal, parse
from tools.reproduce import DATA, images


def requests(episodes, inputs, every):
    """Keep repeat attempts distinct, including D09's expired first response."""
    index = {
        f"{label}/{c['version']}/{c['attempt']}": c
        for label, episode in episodes.items()
        for c in episode["commands"]
        if c["kind"] == "model"
    }
    if every:
        if inputs:
            raise ValueError("Choose either --all or individual requests")
        return list(index.items())
    keys = [s + "/1" if s.count("/") == 1 else s for s in inputs or ["D05/2"]]
    if not all(k in index for k in keys):
        raise ValueError("Choose a recorded model input, e.g. D05/2 or D09/2/2")
    return [(k, index[k]) for k in keys]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Recording/version[/attempt], e.g. D05/2 D09/2/2",
    )
    parser.add_argument("--all", action="store_true", help="Run all original inputs")
    parser.add_argument("--folder", type=Path, default=default_dir("9b"))
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args()
    reference = json.loads((DATA / "decisions.json").read_text())["episodes"]
    batch_requests = requests(reference, args.inputs, args.all)
    from tools.attribution import cpu_model
    import torch

    print("Loading 9B on CPU in float32", flush=True)
    begin = time.monotonic()
    model, proc, _ = cpu_model(args.threads, "9b", args.folder)
    print(
        "Ready",
        type(model).__name__,
        model.device,
        model.dtype,
        round(time.monotonic() - begin, 1),
        flush=True,
    )
    tok = proc.tokenizer
    ids = [tok.encode(t, add_special_tokens=False) for t in TOKENS]
    if any(len(x) != 1 for x in ids):
        raise ValueError("Choice must be a single token")
    for request, entry in batch_requests:
        q = {
            k: entry[k]
            for k in (
                "seq",
                "version",
                "instruction",
                "previous",
                "held",
                "paused",
                "measurements",
            )
        }
        start = time.monotonic()
        with torch.inference_mode():
            result = decide(model, proc, [x[0] for x in ids], q, images(entry))
            print(
                json.dumps(
                    dict(
                        input=request,
                        stage="vision",
                        instruction=q["instruction"],
                        selected=result["selected"],
                        raw=result["raw_top_text"],
                        margin=result["margin"],
                        scores=result["logits"],
                        rgb=result["rgb_sha256"],
                        prompt_matches=entry["prompt"] == result["prompt"],
                        matches_choice=result["selected"] == entry["selected"],
                    ),
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if not motion_goal(q, result["selected"]):
                continue
            prompt = compile_text(proc, q, result["selected"])
            batch = tok(prompt, return_tensors="pt")
            model.model.rope_deltas = None
            tokens = model.generate(
                **batch, do_sample=False, use_cache=True, max_new_tokens=240
            )[0, batch.input_ids.shape[-1] :].tolist()
            text = tok.decode(tokens, skip_special_tokens=True)
        try:
            calls = [parse(line).data() for line in text.splitlines() if line.strip()]
            error = None
        except ValueError as exc:
            error = str(exc)
            calls = []
        print(
            json.dumps(
                dict(
                    input=request,
                    stage="motion",
                    text=text,
                    calls=calls,
                    tokens=tokens,
                    error=error,
                    same_text_as_recording=text.strip()
                    == (entry.get("program") or {}).get("text", "").strip(),
                    seconds=time.monotonic() - start,
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
