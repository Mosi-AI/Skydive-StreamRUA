"""Lossless differences of measured surface text inside one completed conversation.

A reference denotes identical printed measurements at this tick. It carries
no persistent object identity and cannot stand in for a current RGB-D sample.
"""

from __future__ import annotations

import re
from itertools import groupby

FULL = "full"
DELTA = "surface-delta-v1"


def _header(reference):
    tick = re.match(r"Tick ([0-9]+)\. ", reference)
    if tick is None:
        raise ValueError("Missing depth reference tick")
    return (
        f"Head RGB-D as at tick {tick[1]}. Surface rows from 1. "
        "=i or =i-j repeats identical measurements from those rows at that tick. "
        "All rows measured now. Jaw drive 0..100% spans 0..88 mm."
    )


def encode(reference: str, current: str) -> str:
    """Keep the current encoder line and all changed or added surfaces verbatim."""
    first, live = reference.split("\n"), current.split("\n")
    if len(live) < 4 or len(first) < 4 or first[1:3] != live[1:3]:
        return current
    origin = {row: index for index, row in enumerate(first[3:], 1)}
    lines = [live[0], _header(reference)]

    # Contiguous runs have the same offset between current and reference rows.
    def offset(item):
        index, row = item
        return origin[row] - index if row in origin else None

    for shift, run in groupby(enumerate(live[3:], 1), key=offset):
        if shift is None:
            lines.extend(row for _, row in run)
            continue
        indices = [index + shift for index, _ in run]
        start, end = indices[0], indices[-1]
        lines.append(f"={start}" if start == end else f"={start}-{end}")
    message = "\n".join(lines)
    return message if len(message) < len(current) else current


def decode(reference: str, message: str) -> str:
    """Expand one record for the offline sensor audit."""
    base = reference.split("\n")
    lines = message.split("\n")
    if len(lines) < 2 or lines[1] != _header(reference):
        return message
    restored = [lines[0], *base[1:3]]
    for row in lines[2:]:
        if not row.startswith("="):
            restored.append(row)
            continue
        matched = re.fullmatch(r"=([1-9][0-9]*)(?:-([1-9][0-9]*))?", row)
        if not matched:
            raise ValueError("Invalid depth row reference")
        start = int(matched[1])
        end = int(matched[2] or matched[1])
        if not start <= end <= len(base) - 3:
            raise ValueError("Missing depth row")
        restored.extend(base[start + 2 : end + 3])
    return "\n".join(restored)


class DepthMemory:
    """Each new provider thread begins with a complete current observation."""

    def __init__(self):
        self.reference = None
        self.remaining = 0

    def transmit(self, current: str, *, restore: bool) -> str:
        if restore:
            self.reference = current
            self.remaining = 5
            return current
        if self.reference is None or not self.remaining:
            raise ValueError("A fresh full depth reference is required")
        self.remaining -= 1
        return encode(self.reference, current)
