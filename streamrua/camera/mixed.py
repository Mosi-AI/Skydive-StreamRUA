"""Deterministic user inputs for a mixed text and speech demonstration.

The schedule contains only WAV references. No transcript is submitted here.
The push-to-talk recognizer is the sole source of the two voice requests.
"""

from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "assets" / "relay"
CLIPS = {
    120: ("v2.wav", "59f0258ceb7d090cf27246dbd3cb8b993875a2c32007614531ea74167db46fba"),
    365: ("v3.wav", "5ca3fb0f35b378caa8d3b7550a4d8946fcefe2facca07b3d198103c59a46b7f5"),
}


def inputs(voice):
    return {
        step: (voice, FOLDER / name, digest) for step, (name, digest) in CLIPS.items()
    }
