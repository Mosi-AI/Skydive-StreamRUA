"""Offline provenance checks for lookahead. Never evaluate a recorded program."""

from __future__ import annotations

from hashlib import sha256

from .anticipation import literal_prompt


def check_anticipation(config, events, reply):
    def require(ok):
        if not ok:
            raise ValueError("Unverifiable SAM3 lookahead")

    enabled = config.get("anticipate_sam", False)
    observed = {}
    active = {}
    pending = {}
    awaiting = {}
    counts = dict.fromkeys(("mask_submit", "mask_used", "mask_discard", "mask_miss"), 0)
    queries = {}
    outputs = {}
    revoked = set()
    latest = 0
    for event in events:
        kind = event["kind"]
        if kind == "request":
            latest = event["version"]
        if kind == "sensors":
            observed[event["step"]] = event["rgb"]
        if kind == "dispatch":
            queries[event["seq"]] = event
        if kind in {"cancel", "supersede", "voice_activity"}:
            revoked.add(event["seq"])
        if kind == "tool_start":
            active[event["index"]] = event
        if kind == "tool_end":
            index = event["index"]
            require(all(key[0] != index for key in awaiting))
            active.pop(index, None)
        if kind == "sam3":
            for key in list(awaiting):
                expected = awaiting[key]
                if (
                    expected["cam"] == event["cam"]
                    and expected["prompt"] == event["prompt"]
                ):
                    require(event["found"] == expected["found"])
                    del awaiting[key]
                    break
        if kind not in counts:
            continue
        require(enabled)
        counts[kind] += 1
        seq = event["seq"]
        ver, step, camera = event["owner"], event["step"], event["cam"]
        key = seq, event["tokens"], camera
        if kind == "mask_submit":
            require(key not in pending and len(pending) < 4)
            require(seq in queries and seq not in revoked)
            ask = queries[seq]
            require(ask["version"] == ver == latest and ask["step"] == step)
            require(ask["phase"] == "robot" and ask["ns"] <= event["ns"])
            require(observed.get(step, {}).get(camera) == event["rgb_sha256"])
            if seq not in outputs:
                outputs[seq] = reply(seq)
            result = outputs[seq]
            n = event["tokens"]
            require(
                0 < n <= len(result["times"]) and result["times"][n - 1] <= event["ns"]
            )
            require(0 < event["prefix_chars"] <= len(result["raw"]))
            prefix = result["raw"][: event["prefix_chars"]]
            require(sha256(prefix.encode()).hexdigest() == event["prefix_sha256"])
            prompt = literal_prompt(prefix)
            require(prompt and prefix.split("\n")[-2] == event["line"])
            require(
                event["prompt"] == {"text": prompt, "min_score": 0.1, "max_masks": 8}
            )
            pending[key] = event
            continue
        require(key in pending)
        previous = pending.pop(key)
        require(previous["ns"] <= event["ns"])
        require(
            all(
                event.get(k) == v
                for k, v in previous.items()
                if k not in ("kind", "ns")
            )
        )
        if kind == "mask_discard":
            require(event["reason"] in {"next query", "cancelled", "close"})
            continue
        require(seq not in revoked and latest == ver)
        index = event["index"]
        require(index in active)
        call = active[index]
        require(call["seq"] == seq and call["owner"] == ver and call["step"] == step)
        require(call["name"] == "measure" and call["ns"] <= event["ns"])
        if kind == "mask_used":
            require(
                previous["ns"]
                <= event["started_ns"]
                <= event["finished_ns"]
                <= event["ns"]
            )
            require(0 <= event["wait_ns"] <= event["ns"] - call["ns"])
            require((index, camera) not in awaiting)
            awaiting[index, camera] = event
    require(not pending and not awaiting)
    return counts if enabled else {}
