"""Check a stream of model requests and actions. Uses only the standard library."""

from __future__ import annotations

from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
from string import ascii_uppercase

from . import policy

SETTLE = 12
HEADER = "<|im_start|>user\n"
VISION = "<|vision_start|><|image_pad|><|vision_end|>"
TRAILER = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
EOS = 248046
# Only the observed output alphabet. The full shared tokenizer is optional
# when checking these saved results. A new run can use other token IDs.
OUTPUT = {
    **{15 + i: str(i) for i in range(10)},
    **{32 + i: c for i, c in enumerate(ascii_uppercase)},
    11: ",",
    198: "\n",
    220: " ",
    351: " C",
    357: " A",
    414: " D",
    417: " B",
    426: " F",
    458: " E",
    469: " G",
    1710: "。",
    4537: "END",
    15373: "BACK",
    21563: "GG",
    28164: "MOVE",
    29918: "OPEN",
    46288: "CLOSE",
    53794: " SEND",
    59593: "SEND",
    96373: "把",
    97984: "篮",
    98579: "汁",
    98970: "子里",
    101254: "橙",
    109147: "牛奶",
    116317: "放进",
    140477: "原位",
    144873: "放回",
    96138: "原",
    96117: "处",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def decode(ids):
    if ids and ids[-1] == EOS:
        ids = ids[:-1]
    require(
        ids and all(type(i) is int and i in OUTPUT for i in ids),
        "Unknown recorded output token",
    )
    return "".join(OUTPUT[i] for i in ids)


def chat(text, vision=False):
    return HEADER + (VISION if vision else "") + text + TRAILER


def validate_response(reply, text, *, visual=False, strict=False):
    require(reply["prompt"] == chat(text, visual), "Prompt mismatch")
    ids = reply["input_ids"]
    output = reply["ids"]
    times = reply["token_ns"]
    require(
        len(ids) == reply["tokens_in"]
        and ids[:3] == [248045, 846, 198]
        and ids[-9:] == [EOS, 198, 248045, 74455, 198, 248068, 271, 248069, 271],
        "Tokenized chat template",
    )
    if visual:
        grid = reply["grid"]
        require(
            len(grid) == 1
            and grid[0][0] == 1
            and grid[0][2] == 40
            and ids.count(248056) * 4 == grid[0][1] * 40,
            "Vision grid",
        )
    else:
        require(reply["grid"] is None and 248056 not in ids, "Unexpected image")
    require(
        len(times) == len(output) > 0
        and times == sorted(times)
        and reply["start_ns"]
        <= times[0]
        <= times[-1]
        <= reply["end_ns"]
        <= reply["at_ns"],
        "Token clocks",
    )
    if "compute_ns" in reply:
        require(
            reply["start_ns"] <= reply["compute_ns"] <= times[0], "Network call clock"
        )
    if strict:
        require(
            (output[-1] == EOS or reply.get("cut")) and decode(output) == reply["text"],
            "Token decoding",
        )


def prompts(job, cfg, strict=False):
    strategy = cfg.get("strategy", "direct")
    require(strategy in ("direct", "resolved", "planned"), "Unknown camera strategy")
    planned = strategy == "planned"
    resolve_first = strategy != "direct"
    messages = job["messages"]
    hand = job["hand"]
    if job.get("resolve"):
        require(resolve_first and len(messages) > 1, "Unrequested text rewrite")
        prompt = policy.resolve(messages, cfg.get("resolver", 1))
        validate_response(job["resolve"], prompt, strict=strict)
        messages = [job["resolve"]["text"].strip()]
    if not job["vision"]:
        require(not job["lines"] and not job["motion"], "Action without visual reply")
        return
    require(not resolve_first or len(messages) == 1, "Missing text rewrite")
    visual = job["vision"]
    require(
        visual["rgb"] == job["rgb"] and visual["start_ns"] >= job.get("prepared_ns", 0),
        "Mismatched model pixels or exposure not ready",
    )
    validate_response(
        visual, policy.question(messages, hand), visual=True, strict=strict
    )
    if job["task"] == "check":
        require(
            not job.get("plan") and not job["motion"] and not job["lines"],
            "Review wrote actions",
        )
    decision = visual["text"].strip()
    transfer = job.get("plan")
    if transfer:
        require(planned, "Unexpected transfer")
        validate_response(transfer, policy.plan(decision, hand), strict=strict)
    if not job["motion"]:
        return
    program = job["motion"]
    partial = program.get("cut", False)
    if partial:
        require(
            cfg.get("preempt")
            and program["late"]
            and job.get("complete", {}).get("stopped"),
            "Truncated program was not preempted",
        )
    goal = policy.validate_goal(decision, job["letters"])
    require(
        goal != "Q" and bool(transfer) == planned, "Missing action goal or transfer"
    )
    action = (
        policy.planned_motion(policy.check_plan(transfer["text"], goal, hand), hand)
        if planned
        else policy.motion(goal, hand)
    )
    validate_response(program, action, strict=strict)
    expected = [s.strip() for s in program["text"].splitlines() if s.strip()]
    require([e["line"] for e in job["lines"]] == expected, "Decoded motion text")
    a = 0
    for item in job["lines"]:
        b = item["tokens"]
        require(
            a < b <= len(program["ids"])
            and item["decoded_ns"] == program["token_ns"][b - 1],
            "Streamed call timestamp",
        )
        if strict:
            require(
                decode(program["ids"][a:b]).strip() == item["line"],
                "Streamed call text",
            )
        a = b
    if strict:
        require(
            expected
            and (expected[-1] == "END" or partial)
            and a == len(program["ids"]),
            "Truncated action stream",
        )


def streams(data, strict=False):
    """Rebuild request history, accepted versions and per-step model sources."""
    events = data["events"]
    cfg = data["config"]
    letters = list(data["regions"]["book"])
    require(letters == list(ascii_uppercase[: len(letters)]), "Region letters")
    jobs = {}
    commits = {}
    versions = []
    issued = []
    completed = data["outcome"]["execution_complete"]
    stamp = cfg["started_ns"]
    active = None
    checked = set()
    discarded = set()
    for e in events:
        kind = e["event"]
        require(stamp <= e["ts"], "Reordered events")
        stamp = e["ts"]
        if kind == "request":
            require(
                e["version"] == len(versions) + 1 and e["received_ns"] <= stamp,
                "Instruction order",
            )
            versions.append(e["text"])
            issued.append(e["received_ns"])
        if kind == "dispatch":
            require(
                e["task"] in ("check", "plan")
                and e["seq"] == len(jobs) + 1
                and 0 < e["version"] <= len(versions)
                and e["messages"] == versions[: e["version"]],
                "Message history",
            )
            require(
                e["letters"] == letters and (e["hand"] is None or e["hand"] in letters),
                "Visual addresses",
            )
            if "prepared_ns" in e:
                # An abort can leave a queued renderer draining after the
                # controller has ended. Only an unanswered, never-used image
                # in a failed run can have such a late preparation time.
                end = data["outcome"]["finished_ns"]
                require(0 <= e["prepared_ns"], "Image preparation clock")
                if e["prepared_ns"] > end:
                    require(
                        not completed
                        and stamp <= events[-1]["ts"] <= end
                        and events[-1]["event"] == "failed"
                        and events[-1]["error"] == data["outcome"].get("error")
                        and not any(
                            r["event"] == "reply" and r["seq"] == e["seq"]
                            for r in events
                        ),
                        "Image preparation clock",
                    )
            require(
                e["step"] <= e.get("worker_step", e["step"]),
                "Worker started before the exposure",
            )
            require(
                set(e) - {"prepared_ns", "worker_step"}
                == {
                    "event",
                    "ts",
                    "seq",
                    "step",
                    "version",
                    "worker",
                    "task",
                    "hand",
                    "messages",
                    "letters",
                    "rgb",
                },
                "Unrecognized model input",
            )
            require(0 <= e["worker"] < len(cfg["replicas"]), "Worker index")
            jobs[e["seq"]] = dict(**e, lines=[], vision=None, motion=None)
        if kind == "actor":
            j = jobs[e["seq"]]
            require(
                j["task"] == "plan"
                and "actor" not in j
                and e["version"] == j["version"]
                and 0 <= e["worker"] < len(cfg["replicas"])
                and e["task"] == "act"
                and e["goal"] == j["vision"]["text"].strip()
                and e["hand"] == j["hand"]
                and e["transfer"]
                == (j["plan"]["text"].strip() if j.get("plan") else None),
                "Visual decision was changed on its way to the actor",
            )
            j["actor"] = e["worker"]
        if kind == "reply":
            j = jobs[e["seq"]]
            require(
                j["version"] == e["version"]
                and j.get("actor", j["worker"]) == e["worker"],
                "Reply routing",
            )
            require(e["late"] == (e["version"] != len(versions)), "Late response flag")
            require(
                j["ts"] <= e["at_ns"] <= e["received_ns"] <= stamp, "Request clocks"
            )
            k = e["kind"]
            if e.get("stopped") or e.get("cut"):
                require(
                    cfg.get("preempt")
                    and e["late"]
                    and (
                        k in ("complete", "decided")
                        if e.get("stopped")
                        else k == "motion"
                    ),
                    "Unexpected preemption",
                )
            require(not j.get("complete"), "Reply after worker completion")
            if k == "call":
                require(
                    e["decoded_ns"] <= e["at_ns"] and j["task"] == "plan", "Call clocks"
                )
                j["lines"].append(e)
            else:
                require(
                    k in ("vision", "motion", "complete", "resolve", "plan", "decided")
                    and not j.get(k),
                    "Duplicate or unknown worker result",
                )
                j[k] = e
        if kind == "discard":
            j = jobs[e["seq"]]
            terminal = j.get("complete") or j.get("decided")
            require(
                e["seq"] not in discarded
                and terminal
                and terminal["late"]
                and e["version"] == j["version"] < len(versions),
                "Discarded the wrong result",
            )
            discarded.add(e["seq"])
        if kind == "commit":
            j = jobs[e["seq"]]
            n = e["after_step"] + 1
            require(
                e["version"] == j["version"] == len(versions)
                and j["task"] == "plan"
                and n not in commits
                and j["lines"]
                and e["first"] == j["lines"][0]["line"]
                and e["stream_open"] == ("complete" not in j),
                "Commit",
            )
            commits[n] = e
            active = j
        if kind == "check":
            j = jobs[e["seq"]]
            require(
                j["task"] == "check"
                and e["seq"] not in checked
                and active
                and j["version"] == active["version"]
                and e["expected"] == active["vision"]["text"].strip(),
                "Review target",
            )
            actual = j["vision"]["text"].strip() if j["vision"] else None
            agree = not j["complete"]["error"] and actual == e["expected"]
            require(
                e["agree"] == agree and (not agree or actual == e["goal"]),
                "Review result",
            )
            require(
                e.get("ignored", False) == (e["seq"] < max(checked, default=0)),
                "Out-of-order check",
            )
            checked.add(e["seq"])
    for j in jobs.values():
        prompts(j, cfg, strict)
        if j.get("complete", {}).get("late") or j.get("decided", {}).get("late"):
            require(j["seq"] in discarded, "Missing stale-result discard")
        if completed and j["task"] == "check" and not j["complete"]["late"]:
            require(j["seq"] in checked, "Unchecked visual answer")
    owner = 0
    seq = None
    start = cfg["started_ns"]
    for i, r in enumerate(data["steps"]):
        number = i + SETTLE
        require(
            r["step"] == number and start <= r["begin_ns"],
            "Missing physical step or clock reversal",
        )
        if not i:
            require(r["control"] is None and not r["version"], "Settle row")
            continue
        start = r["after_ns"]
        require(start >= r["begin_ns"], "Negative step duration")
        if number in commits:
            e = commits[number]
            require(
                e["version"] > owner and e["ts"] <= r["begin_ns"],
                "Owner went backwards",
            )
            owner = e["version"]
            seq = e["seq"]
        c = r["control"]
        require(
            seq
            and r["seq"] == seq
            and c["version"]
            == owner
            == r["version"]
            <= r["requested"]
            == bisect_right(issued, r["begin_ns"]),
            "Stale motion",
        )
        index = c["index"]
        require(0 <= index < len(jobs[seq]["lines"]), "Unissued call")
        line = jobs[seq]["lines"][index]
        require(
            line["line"] == c["line"] and line["received_ns"] <= r["begin_ns"],
            "Action source",
        )
    if completed:
        require(
            owner == len(versions)
            and owner > 0
            and any(e["event"] == "end" and e["version"] == owner for e in events)
            and events[-1]["event"] == "finished"
            and events[-1]["steps"]
            == data["outcome"]["steps"]
            == data["steps"][-1]["step"],
            "Final owner",
        )
        for e in commits.values():
            j = jobs[e["seq"]]
            require(
                j["vision"]
                and j["motion"]
                and j["complete"]
                and not j["complete"]["error"],
                "Incomplete committed model call",
            )
    return jobs, commits


def load_public(code):
    base = Path(__file__).resolve().parents[2] / "docs/data/camera"
    require(code and code.isascii() and code.isalnum(), "Bad recording name")
    d = json.loads((base / code / "trace.json").read_text())
    require(
        d["code"] == code and d["video"] == f"camera-{code}.mp4",
        "Camera recording label",
    )
    video = base.parents[1] / "media" / d["video"]
    require(
        sha256(video.read_bytes()).hexdigest() == d["video_sha256"],
        "Camera recording hash",
    )
    return d
