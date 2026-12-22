"""Speech onset detection on 16 kHz PCM samples."""

import sys
from array import array

from ..actions.speech import RATE

ONSET_SAMPLES = RATE // 100
ONSET_RMS = 412  # -38 dBFS, PCM16


def voiced_offset(data, offset=0):
    """First complete 10 ms window above threshold, or next unread sample."""
    while len(data) >= 2 * (offset + ONSET_SAMPLES):
        samples = array("h", data[2 * offset : 2 * (offset + ONSET_SAMPLES)])
        if sys.byteorder != "little":
            samples.byteswap()
        if sum(s * s for s in samples) >= ONSET_SAMPLES * ONSET_RMS**2:
            return offset, True
        offset += ONSET_SAMPLES
    return offset, False
