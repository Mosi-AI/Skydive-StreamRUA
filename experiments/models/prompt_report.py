"""Compare a full probe9.py --all log against the published requests.

Only replayed observations and model outputs are compared. No control actions
are executed. A truncated recording is scored over its recorded prefix only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from streamrua.program import motion_goal, parse
from tools.check_pairs import require
from experiments.models.identity import Profile

DATA = ROOT / "docs/data"
HERE = Path(__file__).resolve().parent


def rendered_prompt(original, profile):
    """Check the same user content inside the checkpoint's non-thinking template."""
    if profile == "9b":
        return original
    suffix = "<think>\n\n</think>\n\n"
    require(profile == "35b" and original.endswith(suffix), "Unexpected chat template")
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        + original.removesuffix(suffix)
        + "<think></think>"
    )


def report(requests, profile="9b"):
    def read(p):
        return json.loads(p.read_text(encoding="utf-8"))

    cases = read(DATA / "decisions.json")["episodes"]
    stock = read(DATA / "stock.json")
    identity = Profile(profile)
    refs = {(p["run"], p["seq"]): p for p in stock["pairs"]}
    index = {
        f"{label}/{c['version']}/{c['attempt']}": (ep["run"], c)
        for label, ep in cases.items()
        for c in ep["commands"]
        if c["kind"] == "model"
    }
    require(
        list(index) == [r["input"] for r in requests],
        "All recorded inputs are required in order",
    )
    counts = dict(
        vision=0,
        same_choice=0,
        same_raw=0,
        generated=0,
        parsed=0,
        recorded_programs=0,
        completed=0,
        exact_completed=0,
        cancelled=0,
        matched_cancelled_prefix=0,
        recorded_tokens=0,
        matched_tokens=0,
    )
    for r in requests:
        name = r["input"]
        run, c = index[name]
        reference = refs[run, c["seq"]]
        require(
            r["rgb"] == c["rgb_sha256"] and r["prompt_matches"],
            name + " input identity",
        )
        if profile == "35b":
            expected = rendered_prompt(c["prompt"], profile)
            require(
                r.get("prompt_sha256") == hashlib.sha256(expected.encode()).hexdigest()
                and r.get("weights_sha256") == identity.sha256,
                name + " Qwen4 template or weights",
            )
        else:
            require("weights_sha256" not in r, "Mismatched probe profile")
        scores = r["scores"]
        require(
            set(scores) == set(c["tools"])
            and all(math.isfinite(x) for x in scores.values()),
            name + " tool scores",
        )
        first, second = sorted(scores, key=scores.get, reverse=True)[:2]
        margin = scores[first] - scores[second]
        require(
            r["selected"] == (first if margin >= c["min_margin"] else "0")
            and r["margin"] == margin,
            name + " selection",
        )
        counts["vision"] += 1
        counts["same_choice"] += int(r["selected"] == c["selected"])
        counts["same_raw"] += int(r["raw"] == c["raw_top_text"])
        require(
            bool(r.get("output")) == bool(motion_goal(c, r["selected"])),
            name + " motion count",
        )
        out = r.get("output", {})
        if out:
            counts["generated"] += 1
            try:
                commands = [
                    parse(line) for line in out["text"].splitlines() if line.strip()
                ]
            except ValueError:
                commands = []
            counts["parsed"] += int(
                bool(
                    commands
                    and commands[-1].op == "end"
                    and all(x.op != "end" for x in commands[:-1])
                )
            )
        code = c.get("program")
        if not code:
            continue
        counts["recorded_programs"] += 1
        recorded = reference["saved_ids"]
        tokens = out.get("tokens", [])
        counts["recorded_tokens"] += len(recorded)
        counts["matched_tokens"] += sum(x == y for x, y in zip(tokens, recorded))
        text = out.get("text", "")
        if reference["stop"] == "superseded":
            counts["cancelled"] += 1
            counts["matched_cancelled_prefix"] += int(
                tokens[: len(recorded)] == recorded and text.startswith(code["text"])
            )
        else:
            counts["completed"] += 1
            counts["exact_completed"] += int(
                tokens == recorded and text.strip() == code["text"].strip()
            )
    return dict(
        model=identity.name,
        device="cpu",
        dtype="bfloat16" if profile == "35b" else "float32",
        weights_sha256=identity.sha256,
        reference_weights_sha256=stock["summary"]["weights_sha256"],
        counts=counts,
        requests=requests,
    )


def collect(path, profile="9b"):
    requests = []
    for line in path.read_text().splitlines():
        if not line.startswith('{"input"'):
            continue
        raw = json.loads(line)
        if raw["stage"] == "vision":
            requests.append(
                {
                    k: raw[k]
                    for k in (
                        "input",
                        "selected",
                        "raw",
                        "margin",
                        "scores",
                        "rgb",
                        "prompt_matches",
                    )
                }
            )
            for key in ("weights_sha256", "prompt_sha256"):
                if key in raw:
                    requests[-1][key] = raw[key]
        else:
            require(
                raw["stage"] == "motion"
                and requests
                and requests[-1]["input"] == raw["input"]
                and "output" not in requests[-1],
                "Unexpected motion entry",
            )
            requests[-1]["output"] = {k: raw[k] for k in ("text", "tokens")}
    return report(requests, profile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=("9b", "35b"), default="9b")
    args = parser.parse_args()
    result = collect(args.log, args.model)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(json.dumps(result["counts"], indent=2))
