"""Optional BF16 Fast-RUA Qwen4 read on the same visual questions as 4B and 9B.

Use the isolated Qwen4 environment. No simulator, training, goal coordinates
or constrained choices. The CSV-like scores are derived only after decoding.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic_ns

from streamrua.camera.audit import HEADER, VISION, TRAILER, require, decode, EOS
from .identity import Profile


def generate(model, processor, prompt, image=None, on_line=None, limit=12):
    import torch
    from streamrua.camera.worker import Lines

    content = []
    if image is not None:
        content.append(dict(type="image", image=image))
    content.append(dict(type="text", text=prompt))
    messages = [dict(role="user", content=content)]
    text = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )
    start = monotonic_ns()
    tokenizer = processor.tokenizer
    stream = Lines(tokenizer, on_line)
    with torch.inference_mode():
        batch = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
        ).to(model.device)
        stops = tuple(
            x for x in (tokenizer.eos_token_id, tokenizer.pad_token_id) if x is not None
        )
        result = model.arm_decoder.generate(
            batch, limit=limit, stop_ids=stops, on_token=stream.token
        )
    stream.end()
    end = monotonic_ns()
    ids = result["ids"]
    require(ids == stream.ids and result["t_ns"] == stream.times, "Qwen4 token stream")
    return dict(
        prompt=text,
        tokens_in=batch.input_ids.shape[1],
        input_ids=batch.input_ids[0].tolist(),
        grid=batch.image_grid_thw.tolist() if image is not None else None,
        ids=ids,
        text=tokenizer.decode(ids, skip_special_tokens=True),
        start_ns=start,
        end_ns=end,
        token_ns=stream.times,
        backend=result["backend"],
        fallback=result["fallback"],
        cache=result["cache"],
    )


def audit(d, study):
    meta = d["model"]
    profile = Profile("35b")
    require(
        meta["model"] == profile.name
        and meta["weights_sha256"] == profile.sha256
        and meta["dtype"] == "torch.bfloat16"
        and meta["device"] == "cpu",
        "Qwen4 checkpoint",
    )
    result = {}
    for row, r in zip(d["answers"], study["samples"], strict=True):
        require(
            row["key"] == r["key"] and row["rgb"] == r["rgb"], "Changed input image"
        )
        require(
            row["question"]
            == r["prompt"].removeprefix(HEADER + VISION).removesuffix(TRAILER)
            and row["question"] in row["prompt"],
            "Changed user text",
        )
        start = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        end = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        require(
            row["prompt"] == start + HEADER + VISION + row["question"] + end,
            "Unexpected Qwen4 prompt",
        )
        ids = row["input_ids"]
        require(
            row["grid"] == [[1, 46, 40]]
            and len(ids) == row["tokens_in"]
            and ids[:17]
            == [
                248045,
                8678,
                198,
                24342,
                286,
                4879,
                369,
                716,
                310,
                974,
                13,
                248046,
                198,
                248045,
                846,
                198,
                248053,
            ]
            and ids[17:477] == [248056] * 460
            and ids[477] == 248054
            and ids[-7:] == [EOS, 198, 248045, 74455, 198, 248068, 248069]
            and sha256(json.dumps(ids).encode()).hexdigest() == row["input_sha256"],
            "Qwen4 input IDs",
        )
        require(
            row["ids"] and row["ids"][-1] == EOS and decode(row["ids"]) == row["text"],
            "Qwen4 answer",
        )
        entry = result.setdefault(r["group"], dict(exact=0, letters=0, n=0))
        entry["exact"] += row["text"].strip() == r["expected"]
        entry["letters"] += "".join(row["text"].split()) == r["expected"].replace(
            " ", ""
        )
        entry["n"] += 1
    return result


def main():
    import os
    from PIL import Image
    from tools.vision_pairs import PUBLIC, audit as pairs

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--threads", type=int, choices=range(1, 33), default=6)
    p.add_argument("--output", type=Path, required=True)
    q = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    study = json.loads((PUBLIC / "pairs.json").read_text())
    pairs(study, pixels=True)
    q.output.mkdir()
    from .qwen4 import cpu_model

    model, processor, meta = cpu_model(q.threads, q.folder)
    print(meta, flush=True)
    rows = []
    with (q.output / "raw.jsonl").open("x", encoding="utf8") as out:
        for r in study["samples"]:
            question = r["prompt"].removeprefix(HEADER + VISION).removesuffix(TRAILER)
            pic = Image.open(PUBLIC / r["image"]).convert("RGB")
            rgb = sha256(pic.tobytes()).hexdigest()
            require(rgb == r["rgb"], "Mismatched pixels")
            a = generate(model, processor, question, pic, limit=18)
            print(
                json.dumps(dict(key=r["key"], **a), ensure_ascii=False),
                file=out,
                flush=True,
            )
            stamp = sha256(json.dumps(a["input_ids"]).encode()).hexdigest()
            rows.append(
                dict(
                    key=r["key"],
                    question=question,
                    rgb=rgb,
                    input_sha256=stamp,
                    **{
                        k: a[k]
                        for k in (
                            "prompt",
                            "tokens_in",
                            "input_ids",
                            "grid",
                            "ids",
                            "text",
                        )
                    },
                )
            )
            print(r["key"], a["ids"], repr(a["text"]), flush=True)
    result = dict(model=meta, answers=rows)
    result["scores"] = audit(result, study)
    (q.output / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    print(result["scores"])


if __name__ == "__main__":
    main()
