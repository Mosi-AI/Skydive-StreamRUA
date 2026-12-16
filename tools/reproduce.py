"""Rerun the released 4B recordings from PNGs, measurements and instructions.

    ./run.sh reproduce D05
    ./run.sh reproduce --output /path/to/new-directory

The model sees neither reference responses nor reference tokens. Greedy
generation stops at the recorded length, including partial superseded responses.
This check measures agreement, not the policy's original timing or success.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamrua.devices import allocate
from streamrua.integrity import verify_weights
from streamrua.model import decide, load_model
from streamrua.program import compile_text

DATA = ROOT / "docs/data"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def images(cmd, directory=DATA):
    from PIL import Image

    refs = cmd["rgb_sha256"]
    require(len(refs) == 3, "Expected three images")
    result = []
    for digest in refs:
        require(re.fullmatch(r"[0-9a-f]{64}", digest), "Invalid image digest")
        with Image.open(directory / "inputs" / f"{digest}.png") as file:
            rgb = file.convert("RGB")
        require(hashlib.sha256(rgb.tobytes()).hexdigest() == digest, "RGB mismatch")
        result.append(rgb)
    return result


def align(data, stock):
    """Join by run and sequence. Include discarded versions and retries."""
    sha = json.loads((ROOT / "requirements/weights.json").read_text())[
        "model.safetensors"
    ]["sha256"]
    require(
        sha == stock["summary"]["weights_sha256"] == data["weights_sha256"],
        "Wrong checkpoint",
    )
    pairs = {(r["run"], r["seq"]): r for r in stock["pairs"]}
    require(len(pairs) == len(stock["pairs"]), "Duplicate reference")
    checks = []
    for case, episode in data["episodes"].items():
        require(episode["policy"] == "arm", "Expected arm policy")
        for cmd in episode["commands"]:
            if cmd["kind"] != "model":
                continue
            pair = pairs.pop((episode["run"], cmd["seq"]), None)
            require(
                pair
                and cmd["version"] == pair["version"]
                and cmd["rgb_sha256"] == pair["rgb_sha256"],
                f"Missing or different reference for {case}, v{cmd['version']}",
            )
            motion = cmd.get("program")
            require(
                (motion is not None) == ("saved_ids" in pair)
                and pair["tokens"] == len(pair.get("saved_ids", []))
                and pair["tokens"] == (motion["tokens"] if motion else 0),
                "Motion length differs from recording",
            )
            if motion:
                require(
                    hashlib.sha256(motion["prompt"].encode()).hexdigest()
                    == pair["prompt_sha256"],
                    "Different motion prompt",
                )
            checks.append((case, cmd, pair))
    require(checks and not pairs, "Reference coverage mismatch")
    return checks


def load_eager():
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
    # The regular worker handshake includes a machine-specific device ID.
    from contextlib import redirect_stdout
    from io import StringIO

    output = StringIO()
    with redirect_stdout(output):
        model, processor, ids = load_model()
    metadata = json.loads(output.getvalue())
    require(sha == metadata["weights_sha256"], "Unexpected checkpoint")
    del metadata["device"], metadata["load_ms"], metadata["kind"]
    return model, processor, ids, metadata


def replay(model, processor, ids, cmd, pair):
    batch = images(cmd)
    q = {
        k: cmd[k]
        for k in (
            "version",
            "seq",
            "instruction",
            "previous",
            "held",
            "paused",
            "measurements",
        )
    }
    fresh = decide(model, processor, ids, q, batch)
    require(
        all(
            cmd[k] == fresh[k]
            for k in (
                "prompt",
                "rgb_sha256",
                "token_count",
                "token_ids",
                "image_grid_thw",
                "tools",
            )
        ),
        "Different model input",
    )
    row = {
        "seq": q["seq"],
        "version": q["version"],
        "run": pair["run"],
        "selected": fresh["selected"],
        "raw_top_id": fresh["raw_top_id"],
        "same_raw": fresh["raw_top_id"] == cmd["raw_top_id"],
        "same_choice": fresh["selected"] == cmd["selected"],
        "max_logit_delta": max(
            abs(x - cmd["logits"][k]) for k, x in fresh["logits"].items()
        ),
        "tokens": pair["tokens"],
        "matched": 0,
    }
    if cmd.get("program") is not None:
        row.update(exact=False, text_matches=False)
        if row["same_choice"]:
            text = compile_text(processor, q, fresh["selected"])
            require(text == cmd["program"]["prompt"], "Different motion input")
            model.model.rope_deltas = None
            inputs = processor.tokenizer(text, return_tensors="pt").to(model.device)
            got = model.generate(
                **inputs, do_sample=False, use_cache=True, max_new_tokens=pair["tokens"]
            )[0, inputs.input_ids.shape[-1] :].tolist()
            raw_text = processor.tokenizer.decode(got, skip_special_tokens=True)
            row.update(
                generated_ids=got,
                text=raw_text,
                matched=sum(a == b for a, b in zip(got, pair["saved_ids"])),
                exact=got == pair["saved_ids"],
                text_matches=raw_text == cmd["program"]["text"],
            )
    row["passed"] = (
        row["same_choice"]
        and row["same_raw"]
        and row.get("exact", True)
        and row.get("text_matches", True)
    )
    return row


def main():
    data = json.loads((DATA / "decisions.json").read_text())
    stock = json.loads((DATA / "stock.json").read_text())
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("case", nargs="?", choices=data["episodes"])
    parser.add_argument(
        "--output",
        type=Path,
        help="Fresh directory to retain generated tokens and summary",
    )
    args = parser.parse_args()
    checks = align(data, stock)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    model, processor, ids, meta = load_eager()
    import torch

    print(json.dumps(meta))
    rows = []
    from contextlib import nullcontext

    dest = (
        (args.output / "results.jsonl").open("x", buffering=1)
        if args.output
        else nullcontext()
    )
    with torch.inference_mode(), dest as file:
        for label, cmd, pair in checks:
            if args.case and label != args.case:
                continue
            row = replay(model, processor, ids, cmd, pair)
            row.update(case=label, attempt=cmd["attempt"])
            if file:
                print(json.dumps(row, ensure_ascii=False), file=file)
            print(
                f"{label} v{cmd['version']}.{cmd['attempt']}   {'OK' if row['passed'] else 'DIFF'}   choice {row['selected']}   {row['matched']}/{row['tokens']} tokens   max |Δlogit| {row['max_logit_delta']}"
            )
            rows.append(row)
    summary = dict(
        backend=meta,
        visual=len(rows),
        visual_matches=sum(r["same_choice"] for r in rows),
        raw_matches=sum(r["same_raw"] for r in rows),
        generated=sum("exact" in r for r in rows),
        exact=sum(r.get("exact", False) for r in rows),
        tokens=sum(r["tokens"] for r in rows),
        matches=sum(r["matched"] for r in rows),
        passed=bool(rows) and all(r["passed"] for r in rows),
    )
    output = json.dumps(summary, indent=2)
    print(output)
    if args.output:
        (args.output / "summary.json").write_text(output + "\n")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
