"""Read-only checks of actor prefill reuse, independent of the CUDA worker."""

from __future__ import annotations

import re
from hashlib import sha256


def images(messages):
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if part["type"] == "image_url":
                    yield sha256(part["image_url"]["url"].encode()).digest()


def check(previous, sent, reply, enabled):
    """Check request ordering, ownership, actor tokens and both image identities."""
    report = reply["report"]
    stamp = report.get("session_prefix")
    if not enabled:
        if stamp is not None or "cache_owner" in sent:
            raise ValueError("Unexpected session prefix")
        return None
    if sent.get("cache_owner") != sent["version"]:
        raise ValueError("Session cache owner mismatch")
    if (
        sent["phase"] != "robot"
        or not report["images"]
        or report["backend"] == "cancelled_before_prefill"
    ):
        if stamp is not None:
            raise ValueError("Unexpected prefill outside a multimodal robot request")
        return None
    if stamp is None:
        raise ValueError("Missing session prefill receipt")
    if not isinstance(stamp, dict):
        raise TypeError("Expected a session prefill receipt")
    encoded = list(images(sent["messages"]))
    processed = stamp["processed"]
    ids = report["input_ids"]
    if (
        len(processed) != len(encoded)
        or len(encoded) != report["images"]
        or any(not re.fullmatch("[0-9a-f]{64}", key) for key in processed)
        or len(ids) != report["prompt_tokens"]
    ):
        raise ValueError("Invalid visual or text prefill fingerprint")
    n, m = stamp["tokens"], stamp["images"]
    if stamp["reason"] == "hit":
        cache = report["cache"]
        if not (
            previous is not None
            and stamp["from_seq"] == previous["seq"] == sent["seq"] - 1
            and previous["version"] == sent["version"]
            and n == len(previous["ids"]) == cache["reused_tokens"] < len(ids)
            and cache["hit"]
            and m == len(previous["encoded"]) <= len(encoded)
            and ids[:n] == previous["ids"]
            and processed[:m] == previous["processed"]
            and encoded[:m] == previous["encoded"]
        ):
            raise ValueError("Unsafe text, visual or request prefix reuse")
    elif (
        stamp["reason"]
        not in {"cold", "short", "image", "text", "modality", "position"}
        or stamp["from_seq"] is not None
        or n != 0
        or m != 0
    ):
        raise ValueError("Invalid session prefix miss")
    if (
        not reply["complete"]
        or reply["cancelled"]
        or "envelope_error" in report
        or report["backend"] not in ("static", "cuda_graph")
    ):
        return None
    return {
        "seq": sent["seq"],
        "version": sent["version"],
        "ids": ids,
        "encoded": encoded,
        "processed": processed,
    }
