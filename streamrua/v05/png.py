"""Lossless RGB8 transport for the two camera queues. No colour conversion."""

from __future__ import annotations

from struct import pack

try:
    from isal import isal_zlib as backend
except ImportError:
    import zlib as backend


def _chunk(tag, data):
    crc = backend.crc32(data, backend.crc32(tag))
    return pack(">I4s", len(data), tag) + data + pack(">I", crc)


def encode(size, pixels):
    """Apply the PNG Sub filter to independent rows using unsigned byte arithmetic."""
    import numpy as np

    width, height = size
    stride = width * 3
    if min(size) < 1 or len(pixels) != stride * height:
        raise ValueError("Expected a complete RGB8 plane")
    plane = np.frombuffer(pixels, np.uint8).reshape(height, stride)
    rows = np.empty((height, stride + 1), np.uint8)
    rows[:, 0] = 1
    # Only the very first RGB triplet in a row has no pixel to its left.
    rows[:, 1:4] = plane[:, :3]
    np.subtract(plane[:, 3:], plane[:, :-3], out=rows[:, 4:])
    header = pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"".join(
        (
            b"\x89PNG\r\n\x1a\n",
            _chunk(b"IHDR", header),
            _chunk(b"IDAT", backend.compress(rows, level=1)),
            _chunk(b"IEND", b""),
        )
    )
