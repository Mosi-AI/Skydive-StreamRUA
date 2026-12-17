"""An original stereo score for the showreel only. No generated speech or robot sounds.

The same recorded mono PCM goes to both channels at unity gain. Lower only
the added music around utterances and never stretch a voice to fit a shot.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, sosfilt

from streamrua.v05.audit import demand

from .encode import AUDIO, SPF


def compose(n, boundaries):
    """A quiet five-note motif with a changing pulse and a suspended final chord."""
    bed = np.zeros((n, 2))
    rng = np.random.default_rng(5389)

    def place(at, phrase, vol, pan=0):
        start = round(at * AUDIO)
        length = min(n - start, len(phrase))
        if length <= 0:
            return
        v = phrase[:length] * vol
        bed[start : start + length, 0] += v * math.sqrt(1 - pan)
        bed[start : start + length, 1] += v * math.sqrt(1 + pan)

    def period(seconds):
        return np.arange(round(seconds * AUDIO)) / AUDIO

    def tone(at, midi, vol, pan, kind):
        hz = 440 * 2 ** ((midi - 69) / 12)
        if kind == "glass":
            t = period(2.0)
            phase = 2 * np.pi * hz * t
            partial = np.sin(2.004 * phase) * np.exp(-t * 8)
            env = (1 - np.exp(-t * 330)) * np.exp(-t * 3.6)
            phrase = env * (
                np.sin(phase + 0.53 * partial)
                + 0.32 * np.sin(phase * 0.997)
                + 0.17 * partial
            )
        elif kind == "floor":
            t = period(2.5)
            phase = 2 * np.pi * hz * t
            phrase = np.sin(phase) + 0.24 * np.sin(phase * 2) + 0.1 * np.sin(3 * phase)
            phrase *= np.minimum(1, t * 18) * np.exp(-t * 2.5)
        else:
            t = period(4)
            phase = 2 * np.pi * hz * t
            env = (1 - np.exp(-t * 3.5)) * np.exp(-t * 0.85) * np.clip(4 - t, 0, 1)
            phase += 0.08 * np.sin(9 * t)
            phrase = env * (np.sin(phase) + 0.35 * np.sin(1.004 * phase))
        place(at, phrase, vol, pan)

    def pulse(at, volume):
        t = period(0.32)
        phi = 2 * np.pi * (56 * t + 1.95 * (1 - np.exp(-42 * t)))
        place(at, np.sin(phi) * np.exp(-21 * t) * (1 - np.exp(-1100 * t)), volume)

    def fleck(at, volume, pan):
        t = period(0.1)
        noise = sosfilt(
            butter(2, [1800, 7100], fs=AUDIO, btype="bandpass", output="sos"),
            rng.normal(size=len(t)),
        )
        place(at, noise * np.exp(-t * 72) * (1 - np.exp(-1700 * t)), volume, pan)

    chords = [
        (30, 49, 57, 61, 68, 73),
        (38, 54, 57, 64, 66, 73),
        (33, 52, 59, 61, 64, 71),
        (35, 54, 57, 62, 64, 69),
        (37, 52, 56, 59, 64, 73),
    ]
    phrases = (
        (0, 1, 2, 3, 4),
        (0, 2, 1, 3, 0, 1, 4, 4),
        (1, 2, 3, 4, 0, 2, 1, 2),
    )
    bars = 0
    for chapter, (start, end) in enumerate(boundaries):
        harmony = phrases[chapter]
        beat = (end - start) * SPF / AUDIO / (len(harmony) * 4)
        for bar, index in enumerate(harmony):
            chord = chords[index]
            offset = start * SPF / AUDIO + bar * beat * 4
            final = chapter == 2 and bar == len(harmony) - 1
            for j, key in enumerate(chord[1:5]):
                tone(
                    offset + 0.031 * j, key, 0.128, (-0.54, 0.36, 0.62, -0.27)[j], "air"
                )
            tone(offset, chord[0], 0.47, 0, "floor")
            if final:
                tone(offset, 76, 0.25, -0.14, "glass")
                tone(offset + 0.15, 83, 0.135, 0.14, "glass")
                continue
            line = (
                ((0, 3), (1.5, 4), (2, 2), (3.5, 5))
                if bars % 2 == 0
                else ((0, 4), (1, 3), (2.5, 1), (3, 2))
            )
            for j, (when, degree) in enumerate(line):
                when += 0.016 if j % 2 else 0
                tone(
                    offset + when * beat,
                    chord[degree],
                    (0.36, 0.16, 0.245, 0.115)[j],
                    (0.08, -0.42, 0.18, 0.45)[j],
                    "glass",
                )
            if bars:
                pulse(offset, 0.46)
                pulse(offset + beat * (2.5 if bars % 2 else 2), 0.30)
                fleck(offset + beat, 0.16, 0.08)
                fleck(offset + beat * 3, 0.135, -0.08)
            if chapter and (chapter != 2 or bar < 6):
                for j in range(4):
                    fleck(
                        offset + beat * (j + 0.532),
                        0.05 + 0.02 * (j % 2),
                        0.4 * (-1) ** j,
                    )
            bars += 1

    # Quiet, asymmetric room reflections on the music bus only.
    for delay, amount in ((0.187, 0.157), (0.279, 0.112), (0.379, 0.078)):
        i = round(delay * AUDIO)
        bed[i:] += amount * bed[:-i, ::-1]
    bed = sosfilt(butter(2, 34, btype="highpass", fs=AUDIO, output="sos"), bed, axis=0)
    bed *= 0.046 / max(1e-9, float(np.sqrt(np.mean(bed**2))))
    return bed


def mix(voice, excerpts, boundaries):
    n = len(voice)
    demand(boundaries[-1][1] * SPF == n and len(boundaries) == 3, "Check arrangement")
    bed = compose(n, boundaries)
    gain = np.ones(n)
    for clip in excerpts:
        a, b = clip["program_samples"]
        low = max(0, a - round(0.24 * AUDIO))
        high = min(n, b + round(0.30 * AUDIO))
        x = np.arange(low, high)
        fade = np.clip(
            np.maximum((a - x) / (0.24 * AUDIO), (x - b) / (0.30 * AUDIO)), 0, 1
        )
        gain[low:high] = np.minimum(
            gain[low:high], 0.23 + 0.77 * np.sin(np.pi * 0.5 * fade) ** 2
        )
    length = min(n, AUDIO)
    gain[-length:] *= np.linspace(1, 0, length) ** 1.4
    score = bed * gain[:, None]
    out = score + voice[:, None]
    demand(float(np.max(np.abs(out))) < 0.97, "Mix would clip")
    return out
