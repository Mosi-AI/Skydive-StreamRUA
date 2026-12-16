"""Analyze a second edit that overlaps the first one on a shared worker.

Each row preserves both receipts, decoded counts, the step clock and the
source of every handover. Missing takeovers are counted, never imputed.
"""

from __future__ import annotations

from hashlib import sha256
import json

from streamrua.camera.audit import SETTLE, require, streams
from .camera_series import INTERRUPTIONS


def timing(d):
    jobs, commit = streams(d, strict=True)
    events = d["events"]
    a, b, c = [e for e in events if e["event"] == "request"]
    require(
        [a["text"], b["text"], c["text"]]
        == ["把橙汁放进篮子里。", "换成牛奶。", "先把手里的放回原处。"]
        and (b["step"], c["step"]) == (146, 156),
        "Different dialogue",
    )
    revision = {j["version"]: j for j in jobs.values() if j["task"] == "plan"}
    origin = c["received_ns"]

    def event_time(e, key="ts"):
        return e[key] - origin if e else None

    calls = revision.get(2, {})
    final = revision.get(3, {})
    rows = d["steps"][1:]
    first = next((r for r in rows if r["version"] == 3), None)
    ending = calls.get("complete")
    old = [r for r in rows if r["version"] == 2]
    stale = sum(r["version"] < 3 for r in rows if first and r["step"] >= first["step"])
    discard = next(
        (e for e in events if e["event"] == "discard" and e["version"] == 2), None
    )
    # An aborted episode can end while a worker is still decoding. Count the
    # last observed boundary as a lower bound when no full response arrived.
    motion = calls.get("motion")
    count = (
        len(motion["ids"])
        if motion
        else max((line["tokens"] for line in calls.get("lines", [])), default=0)
    )
    return dict(
        starts_ns=[r["begin_ns"] - origin for r in rows],
        issues_ns=[event_time(e, "received_ns") for e in [a, b, c]],
        earlier_frame=calls.get("step"),
        earlier_answer=(calls.get("vision") or {}).get("text"),
        earlier_tokens=count,
        earlier_complete=bool(motion),
        earlier_lines=len(calls.get("lines", [])),
        earlier_steps=len(old),
        stale=stale,
        stopped=bool(ending and ending.get("stopped")),
        earlier_ready_ns=event_time(calls.get("vision")),
        discard_ns=event_time(discard),
        dispatch_ns=event_time(final),
        frame=final.get("step"),
        answer=(final.get("vision") or {}).get("text"),
        start_ns=event_time(first, "begin_ns"),
        versions=[v["version"] for v in commit.values()],
        first_steps=list(commit),
        cut=bool((calls.get("motion") or {}).get("cut")),
        checks=sum(e["event"] == "check" for e in events),
        disagreements=sum(e["event"] == "check" and not e["agree"] for e in events),
        reason=d["outcome"].get("error"),
    )


def trial(arg):
    from streamrua.camera.score import read, replay

    label, folder, block, position = arg
    d = read(folder)
    cfg = d["config"]
    require(
        cfg["strategy"] == "direct"
        and cfg["capture"] == "arrival"
        and not cfg["browser"]
        and not cfg["voice"]
        and cfg["clock"] == "wall"
        and cfg["review_every"] == 42
        and cfg["parallel_camera"]
        and cfg["seed"] == 0
        and cfg["shuffle"] == 34
        and cfg["preempt"] == (label == "preempt"),
        "Unexpected rollout",
    )
    require(
        cfg["replicas"] == json.loads((folder.parents[1] / "ready.json").read_text()),
        "Worker changed",
    )
    record = timing(d)
    summary, states = replay(d, "return", folder=folder)
    held = all(
        states[n - SETTLE]["contacts"]["orange_juice_1"]["grasp"] for n in (146, 156)
    )
    require(held, "Correction did not occur while holding orange juice")
    print(
        block,
        label,
        len(states),
        "PASS" if summary["passed"] else "FAIL",
        record["first_steps"],
        record["earlier_tokens"],
        flush=True,
    )
    return dict(
        block=block,
        position=position,
        variant=label,
        held=held,
        score=summary,
        events_sha256=sha256((folder / "events.jsonl").read_bytes()).hexdigest(),
        **record,
    )


def aggregate(group):
    from tools.camera_report import stats

    def times(k):
        return stats([r[k] for r in group if r[k] is not None])

    return dict(
        attempts=len(group),
        passed=sum(r["score"]["passed"] for r in group),
        steps=sum(r["score"]["actions"] for r in group),
        frames=sum(r["score"]["rgb_checked"] for r in group),
        stale=sum(r["stale"] for r in group),
        stopped=sum(r["stopped"] for r in group),
        no_takeover=sum(r["start_ns"] is None for r in group),
        earlier_steps=sum(r["earlier_steps"] for r in group),
        earlier_tokens=[r["earlier_tokens"] for r in group],
        incomplete=sum(not r["earlier_complete"] for r in group),
        discard_ms=times("discard_ns"),
        dispatch_ms=times("dispatch_ns"),
        start_ms=times("start_ns"),
        interval_ms=stats(
            [b - a for r in group for a, b in zip(r["starts_ns"], r["starts_ns"][1:])]
        ),
    )


def audit(data):
    order = data["order"]
    require(
        1 <= len(order) <= len(INTERRUPTIONS)
        and order == [list(b) for b in INTERRUPTIONS[: len(order)]],
        "Interruption trial order",
    )
    (worker,) = data["worker"]
    require(
        worker["model"] == "Fast-RUA-9B-SFT"
        and worker["engine"] == "stream"
        and worker["device"] == "cuda"
        and worker["warm_requests"] == 6,
        "Worker",
    )
    trials = data["trials"]
    require(len(trials) == len(order) * 2, "Trial count")
    for i, r in enumerate(trials):
        block, pos = divmod(i, 2)
        label = order[block][pos]
        require(
            r["block"] == block + 1
            and r["position"] == pos + 1
            and r["variant"] == label,
            "Trial ID",
        )
        score = r["score"]
        a = r["starts_ns"]
        require(
            len(a) == score["actions"] == score["rgb_checked"] - 1
            and all(x < y for x, y in zip(a, a[1:])),
            "Step time series",
        )
        require(
            r["held"]
            and r["versions"] == score["versions"]
            and r["first_steps"] == score["first_steps"]
            and not r["stale"]
            and score["clock"] == "wall"
            and score["expected"] == "return",
            "Control source",
        )
        for step, issue in zip((146, 156), r["issues_ns"][1:], strict=True):
            require(
                a[step - SETTLE - 1] < issue <= a[step - SETTLE], "Issue outside step"
            )
        require(
            r["issues_ns"][2] == 0
            and r["issues_ns"][0] < a[0]
            and r["earlier_frame"] == 146
            and r["frame"] in (None, 156),
            "Model observations",
        )
        if r["stopped"]:
            require(
                label == "preempt" and r["discard_ns"] >= 0, "Stopped latest request"
            )
        if r["cut"]:
            require(
                r["stopped"] and r["earlier_tokens"] and r["earlier_lines"],
                "Cut without a line",
            )
        if r["start_ns"] is not None:
            require(
                r["versions"][-1] == 3
                and 0
                <= r["dispatch_ns"]
                <= r["start_ns"]
                == a[r["first_steps"][-1] - SETTLE - 1],
                "Handover",
            )
        if r["discard_ns"] is not None and r["dispatch_ns"] is not None:
            require(0 <= r["discard_ns"] <= r["dispatch_ns"], "Stale branch timing")
        if score["passed"]:
            require(
                r["start_ns"] is not None
                and score["execution_complete"]
                and score["objects"]["orange_juice_1"]["grasp_steps"]
                and not r["reason"]
                and all(
                    o["on_table"] and o["released"] and o["displacement_mm"] <= 15
                    for o in score["objects"].values()
                ),
                "Return score",
            )
    result = {
        k: aggregate([r for r in trials if r["variant"] == k]) for k in INTERRUPTIONS[0]
    }
    require(result == data["summary"], "Interruption aggregate")
    return result
