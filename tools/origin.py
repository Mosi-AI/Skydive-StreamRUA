"""Follow the recorded Fast-RUA tokens through handover to each env.step call.

Python standard library only. This checks the supplied records. Running a
fresh checkpoint or simulator is a separate operation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.check_pairs import require, FIRST
from streamrua.program import parse

DATA = ROOT / "docs/data"
# The complete alphabet used by the published motion programs.
VOCAB = {
    **{15 + i: str(i) for i in range(10)},
    34: "C",
    36: "E",
    38: "G",
    46: "O",
    198: "\n",
    220: " ",
    471: " -",
}
EOS = 248046


def decode(ids):
    if ids and ids[-1] == EOS:
        ids = ids[:-1]
    require(
        ids and all(type(i) is int and i in VOCAB for i in ids), "Unknown motion token"
    )
    return "".join(VOCAB[i] for i in ids)


def lines(episode, events, pairs):
    emitted = {(e["seq"], e["index"]): e for e in events if e["event"] == "arm_call"}
    require(
        len(emitted) == sum(e["event"] == "arm_call" for e in events),
        "Repeated arm call",
    )
    sources = {}
    for c in episode["commands"]:
        program = c.get("program")
        if not program:
            continue
        pair = pairs[episode["run"], c["seq"]]
        tokens = pair["saved_ids"]
        require(
            tokens == pair["generated_ids"] and decode(tokens) == program["text"],
            "Motion text or stock decode mismatch",
        )
        start = 0
        for i, line in enumerate(program["lines"]):
            key = c["seq"], i
            event = emitted.pop(key, None)
            end = line["token_end"]
            require(
                event and start < end <= len(tokens) and line["index"] == i,
                "Missing line or invalid token span",
            )
            span = tokens[start:end]
            raw = decode(span)
            require(
                span[-1] in (198, EOS)
                and raw.removesuffix("\n") == line["text"]
                and line["call"] == parse(line["text"]).data()
                and all(line[k] == event[k] for k in ("token_end", "call", "text"))
                and event["input_step"] == c["step"]
                and event["version"] == c["version"]
                and event["decoded_ns"] <= event["at_ns"],
                "Token span does not match the received line",
            )
            sources[key] = c, line, span, event
            start = end
        require(start == len(tokens), "Unaccounted motion tokens")
    require(not emitted, "Unattributed received line")
    return sources


def inspect_episode(episode, trace, pairs, step=None):
    rows, events = trace["steps"], trace["events"]
    sources = lines(episode, events, pairs)
    commands = [c for c in episode["commands"] if c["accepted"]]
    handovers = [e for e in events if e["event"] == "handover"]
    changes = {}
    for c, h in zip(commands, handovers, strict=True):
        begin = h["step"] + 1
        require(
            begin not in changes
            and c["commit_step"] == begin
            and all(c[k] == h[k] for k in ("seq", "version", "intent")),
            "Handover mismatch",
        )
        changes[begin] = c
    if step is not None and not FIRST <= step < len(rows):
        raise ValueError(f"Choose an active step in {FIRST}..{len(rows) - 1}")
    counts = Counter()
    used = defaultdict(list)
    owner = controller = detail = None
    for i, r in enumerate(rows[FIRST:], FIRST):
        if i in changes:
            controller = changes.pop(i)
            if controller.get("program"):
                owner = controller
        require(
            controller
            and controller["version"] == r["version"]
            and r["step"] == i
            and len(r["action"]) == 7
            and all(math.isfinite(x) for x in r["action"]),
            "Control step or active version mismatch",
        )
        mode = controller["intent"]["tool"]
        arm = r["arm"]
        source = None
        if mode in ("ask", "pause"):
            require(
                arm is None
                and r["phase"] == {"ask": "clarifying", "pause": "paused"}[mode],
                "Model line during hold",
            )
            counts[mode] += 1
        else:
            require(
                arm is not None
                and owner
                and arm["seq"] == owner["seq"]
                and (controller is owner or mode == "resume"),
                "Wrong motion stream after handover",
            )
            key = arm["seq"], arm["index"]
            require(key in sources, "Missing line for control")
            command, line, ids, event = sources[key]
            require(
                command is owner
                and arm["call"] == line["call"]
                and event["at_ns"] <= r["begin_ns"],
                "Unreceived or changed arm command",
            )
            used[key].append(i)
            counts["model_steps"] += 1
            if mode == "resume":
                counts["resumed_steps"] += 1
            if step == i:
                source = dict(
                    version=owner["version"],
                    attempt=owner["attempt"],
                    seq=arm["seq"],
                    instruction=owner["instruction"],
                    input_step=owner["step"],
                    rgb_sha256=owner["rgb_sha256"],
                    line=arm["index"] + 1,
                    text=line["text"],
                    token_ids=ids,
                    call=arm["call"],
                    decoded_ns=event["decoded_ns"],
                    received_ns=event["at_ns"],
                    first_step=line["first_step"],
                    last_step=line["last_step"],
                )
        if i == step:
            detail = dict(
                run=episode["run"],
                step=i,
                requested=r["requested"],
                active=r["version"],
                instruction=controller["instruction"],
                mode=mode,
                phase=r["phase"],
                source=source,
                begin_ns=r["begin_ns"],
                end_ns=r["end_ns"],
                action=r["action"],
                eef_m=r["eef"],
                velocity_m_s=r["velocity"],
                contacts=r["contacts"],
                state_sha256=r["state_sha256"],
            )
    require(not changes, "Handover without control")
    for key, (_, line, span, _) in sources.items():
        indices = used[key]
        require(
            len(indices) == line["steps"]
            and bool(indices) == (line["disposition"] == "used")
            and (indices[0] if indices else None) == line["first_step"]
            and (indices[-1] if indices else None) == line["last_step"],
            "Line usage mismatch",
        )
        counts["tokens"] += len(span)
        counts["lines"] += 1
        counts["used_lines"] += bool(indices)
    return counts, detail


def verify(label=None, step=None):
    from tools.check_release import LABELS, read, stock_check

    decisions = read("decisions.json")
    stock_check(decisions)
    pairs = {(p["run"], p["seq"]): p for p in read("stock.json")["pairs"]}
    digest = read("traces/manifest.json")
    require(
        set(decisions["episodes"]) == set(digest) == LABELS, "Recording set changed"
    )
    require(label is None or label in LABELS, "Unknown recording")
    require(label is not None or step is None, "Step needs a recording")
    totals = Counter()
    for name in sorted(LABELS) if label is None else (label,):
        raw = (DATA / f"traces/{name}.json.gz").read_bytes()
        episode = decisions["episodes"][name]
        require(
            hashlib.sha256(raw).hexdigest() == digest[name] == episode["trace_sha256"],
            "Wrong recording digest",
        )
        trace = json.loads(gzip.decompress(raw))
        require(
            trace["label"] == name
            and episode["policy"] == "arm"
            and trace["run"] == episode["run"],
            "Recording mismatch",
        )
        counts, detail = inspect_episode(episode, trace, pairs, step)
        if detail:
            return dict(
                model=decisions["model"],
                weights_sha256=decisions["weights_sha256"],
                **detail,
            )
        totals.update(counts)
        totals["episodes"] += 1
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recording",
        nargs="?",
        help="D05, D01-late, story, etc. Omit to verify all recordings.",
    )
    parser.add_argument("step", nargs="?", type=int, help="Control step, e.g. 187")
    args = parser.parse_args()
    try:
        result = verify(args.recording, args.step)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))
