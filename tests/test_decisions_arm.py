"""Synthetic motion streams exercise the exporter. They are never public evidence."""

import copy

import pytest
from streamrua.physics import JUICE, MILK, SETTLE
from streamrua.program import parse, prompt
from tools import decisions as d

MS = 1_000_000


def simulated(record):
    start = copy.deepcopy(record["steps"][SETTLE])
    steps = [start] * (SETTLE + 1)
    events = []
    for i, text in enumerate(("G 150 30 237", "G 150 30 100", "C", "O", "E")):
        events.append(
            {
                "event": "arm_call",
                "kind": "command",
                "seq": 4,
                "version": 1,
                "input_step": SETTLE,
                "index": i,
                "text": text,
                "call": parse(text).data(),
                "token_end": (i + 1) * 2,
                "decoded_ns": (5 + i) * MS,
                "at_ns": (6 + i) * MS,
            }
        )
        if text != "E":
            steps.append(
                {
                    "step": len(steps),
                    "phase": "approach",
                    "begin_ns": (7 + i) * MS,
                    "arm": {"seq": 4, "index": i, "call": events[-1]["call"]},
                    "grip": 1 if text == "C" else -1,
                    "waypoint": [0.15, 0.03, 0.1 if i else 0.237],
                }
            )
    events.extend(
        [
            {
                "event": "worker_return",
                "seq": 4,
                "forward_end_ns": MS,
                "returned_ns": 6 * MS,
            },
            {
                "event": "arm_end",
                "seq": 4,
                "kind": "command",
                "version": 1,
                "input_step": SETTLE,
                "at_ns": 12 * MS,
                "tokens": 10,
                "backend": "static",
                "error": None,
            },
        ]
    )
    row = {
        "kind": "model",
        "version": 1,
        "seq": 4,
        "step": SETTLE,
        "selected": "2",
        "held": None,
        "proposals": [{"body": MILK}, {"body": JUICE}],
        "accepted": True,
        "intent": {"tool": "pick_place"},
        "commit_step": SETTLE + 1,
    }
    trace = {"events": events, "steps": steps}
    code = {
        "prompt_tokens": 42,
        "tokens": 10,
        "start_delay_ns": MS,
        "generation_ns": 9 * MS,
        "backend": "static",
        "text": "".join(e["text"] + "\n" for e in events[:5]),
    }
    return trace, row, code


def read(trace, rows, code):
    streams, used = d.arm_usage(trace, rows)
    row = rows[0]
    code.setdefault(
        "prompt",
        "".join(
            f"<|im_start|>{t['role']}\n{t['content']}<|im_end|>\n"
            for t in prompt(row, row["selected"])
        )
        + "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    )
    return d.arm_program(trace, row, {"program": code}, streams, used)


def test_first_line_and_final_marker(record):
    trace, row, code = simulated(record)
    code.update(fallback="private", device="private")
    visible = read(trace, [row], code)
    assert "private" not in str(visible)
    assert visible["first_line_ms"] == 3 and visible["total_ms"] == 9
    assert visible["first_control_ms"] == 5 and visible["decoded_at_control"] == 3
    assert visible["text"] == code["text"]
    assert [line["first_step"] for line in visible["lines"]] == [13, 14, 15, 16, None]
    assert [line["disposition"] for line in visible["lines"]] == ["used"] * 4 + ["end"]
    assert read(trace, [row], visible) == visible


@pytest.mark.parametrize(
    "fault", ["source", "early", "pose", "grip", "skipped", "held"]
)
def test_each_step_must_use_its_own_line(record, fault):
    trace, row, code = simulated(record)
    step = trace["steps"][SETTLE + 1]
    if fault == "source":
        step["arm"]["seq"] += 1
    if fault == "early":
        step["begin_ns"] = 0
    if fault == "pose":
        step["waypoint"][2] = 0.24
    if fault == "grip":
        step["grip"] = 1
    if fault == "skipped":
        step["arm"]["index"] = 1
    if fault == "held":
        step["phase"] = "paused"
    with pytest.raises(ValueError):
        read(trace, [row], code)


@pytest.mark.parametrize(
    "change",
    [
        {"prompt": "unreviewed"},
        {"text": "G 150 30 237\nE\n"},
        {"text": "private"},
        {"tokens": 999},
        {"backend": "unreviewed"},
        {"start_delay_ns": 8 * MS},
        {"generation_ns": MS},
    ],
)
def test_unreviewed_decoder_output_rejected(record, change):
    trace, row, code = simulated(record)
    with pytest.raises(ValueError):
        read(trace, [row], {**code, **change})


def test_stale_generated_program_never_controls(record):
    trace, row, code = simulated(record)
    row.update(accepted=False, commit_step=None, intent=None)
    trace["steps"] = trace["steps"][: SETTLE + 1]
    visible = read(trace, [row], code)
    assert visible["first_control_ms"] is None and visible["decoded_at_control"] is None
    assert all(line["disposition"] == "discarded" for line in visible["lines"])


def test_pause_resume_uses_the_same_generated_stream(record):
    trace, row, code = simulated(record)
    trace["steps"].insert(14, {"step": 14, "arm": None, "phase": "paused"})
    for n, step in enumerate(trace["steps"][15:], 15):
        step["step"] = n
    pause = {
        "kind": "control",
        "version": 2,
        "accepted": True,
        "commit_step": 14,
        "intent": {"tool": "pause"},
    }
    resume = {
        "kind": "model",
        "version": 3,
        "accepted": True,
        "commit_step": 15,
        "intent": {"tool": "resume"},
        "selected": "5",
        "step": 14,
        "seq": 9,
        "proposals": row["proposals"],
    }
    trace["steps"][14].update({k: trace["steps"][12][k] for k in ("objects", "eef")})
    data = read(trace, [row, pause, resume], code)
    assert resume["resumed_version"] == 1
    assert data["lines"][1]["first_step"] == 15
    assert d.arm_program(trace, resume, {}, {}, {}) is None
    with pytest.raises(ValueError, match="non-motion"):
        d.arm_program(trace, resume, {"program": code}, {}, {})


def test_replaced_tail_cannot_claim_a_step(record):
    trace, old, code = simulated(record)
    new = {**old, "seq": 7, "version": 2, "commit_step": 14}
    trace["events"] += [{**e, "seq": 7, "version": 2} for e in trace["events"]]
    trace["steps"].insert(13, copy.deepcopy(trace["steps"][13]))
    for n, step in enumerate(trace["steps"][14:], 14):
        step["step"] = n
        step["arm"]["seq"] = 7
    data = read(trace, [old, new], code)
    assert old["replaced_by"] == {"version": 2, "step": 14}
    assert [line["disposition"] for line in data["lines"]] == ["used"] + [
        "replaced"
    ] * 4
    trace["steps"][14]["arm"]["seq"] = 4
    with pytest.raises(ValueError, match="obsolete"):
        read(trace, [old, new], code)
