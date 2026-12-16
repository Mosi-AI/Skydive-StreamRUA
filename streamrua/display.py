"""Pace the live viewer only. This clock never advances the simulator."""

DISPLAY_MS = 210
DISPLAY_CHOICES = (135, 175, DISPLAY_MS)


def publication_ns(begin_ns, last_ns, buffer_ms):
    """Move back toward the selected buffer by up to 8 ms per 50 ms step."""
    if type(buffer_ms) is not int or buffer_ms not in DISPLAY_CHOICES:
        raise ValueError("Unknown display buffer")
    target = begin_ns + buffer_ms * 1_000_000
    if last_ns is None:
        return target
    return max(last_ns + 42_000_000, min(target, last_ns + 58_000_000))
