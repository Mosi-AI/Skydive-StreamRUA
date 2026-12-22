"""Exposure checks shared by observation, motion admission and supervision."""

# Limits apply to exposure time, never to a renderer completion timestamp.
MAX_AGE_NS = 900_000_000
MAX_AGE_STEPS = 18


def recent(frame, step, now):
    return (
        frame is not None
        and 0 <= step - frame.step <= MAX_AGE_STEPS
        and 0 <= now - frame.ns <= MAX_AGE_NS
    )
