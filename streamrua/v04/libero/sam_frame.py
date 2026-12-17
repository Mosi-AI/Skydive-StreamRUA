"""Reuse positive SAM text masks only. Native measurement and IDs stay live."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from threading import Lock
from time import monotonic_ns

from .anticipation import rgb_key

CAPACITY = 8


def eligible(prompt):
    """Only the pinned DepthScene text path has this exact request shape."""
    return (
        type(prompt.get("text")) is str
        and bool(prompt["text"].strip())
        and type(prompt.get("max_masks")) is int
        and type(prompt.get("min_score")) is float
        and prompt == {"text": prompt["text"], "min_score": 0.1, "max_masks": 8}
    )


def key(owner, step, camera, digest, prompt):
    return (
        owner,
        step,
        camera,
        digest,
        prompt["text"],
        prompt["min_score"],
        prompt["max_masks"],
    )


class FrameMasks:
    """One serial host, two concurrent camera workers, at most one frame."""

    def __init__(self, client, event, latest):
        self.client, self.event, self.latest = client, event, latest
        self.lock = Lock()
        self.scope = self.frame = None
        self.entries = OrderedDict()

    def __getattr__(self, name):
        return getattr(self.client, name)

    @contextmanager
    def measure(self, owner, seq, step, index):
        with self.lock:
            if self.scope is not None:
                raise RuntimeError("Overlapping native measurements")
            if self.frame != (owner, step):
                self.entries.clear()
                self.frame = (owner, step)
            self.scope = (owner, seq, step, index)
        try:
            yield
        finally:
            with self.lock:
                self.scope = None

    def segment(self, image, **prompt):
        with self.lock:
            scope = self.scope
        if not scope or not eligible(prompt):
            return self.client.segment(image, **prompt)
        owner, seq, step, index = scope
        observed = self.latest()
        if not observed or observed[0] != step:
            return self.client.segment(image, **prompt)
        begin = monotonic_ns()
        digest = rgb_key(image)
        # A camera must be identifiable even when the native client passed
        # a copy. Ambiguous views and stale captures always use live SAM.
        cameras = [cam for cam, rgb in observed[1].items() if rgb_key(rgb) == digest]
        if len(cameras) != 1:
            return self.client.segment(image, **prompt)
        camera = cameras[0]
        cache_key = key(owner, step, camera, digest, prompt)
        with self.lock:
            entry = self.entries.get(cache_key) if scope is self.scope else None
        if entry and entry[0] < index:
            source, saved = entry
            result = deepcopy(saved)
            outcome = "hit"
        else:
            # Never cache errors, empty detections or point prompts. The
            # native caller may update masks after we hand them back.
            result = self.client.segment(image, **prompt)
            source = index
            outcome = "empty" if not result else "store"
            if result:
                saved = deepcopy(result)
                with self.lock:
                    if scope is not self.scope:
                        return result
                    self.entries[cache_key] = (index, saved)
                    if len(self.entries) > CAPACITY:
                        self.entries.popitem(last=False)
        self.event(
            {
                "kind": "sam_frame",
                "owner": owner,
                "seq": seq,
                "step": step,
                "index": index,
                "source_index": source,
                "cam": camera,
                "rgb_sha256": digest[0],
                "shape": list(digest[1]),
                "dtype": digest[2],
                "prompt": prompt,
                "outcome": outcome,
                "found": len(result),
                "elapsed_ns": monotonic_ns() - begin,
            }
        )
        return result


def audit(events, enabled):
    """Tie each reuse to its native SAM log and an earlier same-frame response."""
    if not enabled:
        if any(e["kind"] == "sam_frame" for e in events):
            raise ValueError("Unexpected frame cache event")
        return {}
    stores = OrderedDict()
    pending = {}
    frames = {}
    call = None
    hits = requests = 0
    for event in events:
        kind = event["kind"]
        if kind == "sensors":
            frames = {event["step"]: event["rgb"]}
        elif kind == "tool_start":
            call = event if event["name"] == "measure" else None
        elif kind == "tool_end":
            if pending:
                raise ValueError("Missing native SAM log after frame lookup")
            call = None
        elif kind == "sam_frame":
            if not (
                enabled is True
                and call
                and all(event[k] == call[k] for k in ("owner", "seq", "step", "index"))
                and event["cam"] not in pending
                and frames.get(call["step"], {}).get(event["cam"])
                == event["rgb_sha256"]
                and eligible(event["prompt"])
            ):
                raise ValueError("Invalid same-frame SAM receipt")
            digest = event["rgb_sha256"], tuple(event["shape"]), event["dtype"]
            cache_key = key(
                call["owner"], call["step"], event["cam"], digest, event["prompt"]
            )
            source, found = event["source_index"], event["found"]
            if event["outcome"] == "hit":
                if source >= call["index"] or stores.get(cache_key) != (source, found):
                    raise ValueError("Unproven mask reuse")
                hits += 1
            elif source != call["index"] or event["outcome"] != (
                "store" if found else "empty"
            ):
                raise ValueError("Invalid SAM cache insertion")
            elif found:
                stores[cache_key] = (source, found)
                if len(stores) > CAPACITY:
                    stores.popitem(last=False)
            pending[event["cam"]] = event
            requests += 1
        elif kind == "sam3" and event["cam"] in pending:
            entry = pending.pop(event["cam"])
            if entry["prompt"] != event["prompt"] or entry["found"] != event["found"]:
                raise ValueError("Native SAM log disagrees with frame receipt")
    if pending:
        raise ValueError("Unfinished SAM cache receipt")
    return {"sam_frame_requests": requests, "sam_frame_hits": hits}
