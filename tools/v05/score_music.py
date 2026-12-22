"""Still Holding — original chamber score for the 108-second research film.

The score is in concert pitch. A fourth up, a semitone back and a fifth
down form its opening figure. A sustained A passes between the players as
the harmony changes underneath it. Everything, including the room response,
is synthesized here. There are no audio inputs, instrument samples or cues
derived from the experiment. Render the music stem separately from dialogue.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

RATE = 48_000
_TABLE = 4096
_GRAIN = signal.butter(2, [450, 7200], btype="bandpass", fs=RATE, output="sos")


def _frequency(pitch):
    semitone = "C D EF G A B".index(pitch[0]) + int("#" in pitch) - int("b" in pitch)
    return 440 * 2 ** ((12 * (int(pitch[-1]) - 4) + semitone - 9) / 12)


def _noise(rng, length):
    return signal.sosfilt(_GRAIN, rng.standard_normal(length, dtype=np.float32)) * 1.9


def _tail(t, length, release):
    return 0.5 + 0.5 * np.cos(np.pi * np.clip((t - length) / release, 0, 1))


def _resonate(rng, t):
    """The short, irregular soundboard response beneath a piano note."""
    force = rng.normal(size=len(t)) * np.exp(-t / 0.03)
    board = np.zeros_like(t)
    for hz, q in ((87, 17), (138, 26), (212, 30), (287, 28), (350, 24),
                  (431, 26), (734, 37), (1090, 43), (2100, 24)):
        b, a = signal.iirpeak(hz, q, fs=RATE)
        board += signal.lfilter(b, a, force)
    board = signal.sosfilt(signal.butter(2, 1180, fs=RATE, output="sos"), board)
    board *= 0.16 / np.std(board[:len(t) // 8])
    board += _noise(rng, len(t)) * 0.11 * np.exp(-t / 0.018)
    return board * (1 - np.exp(-t / 0.0015))


def _pluck(rng, f, length, felt):
    """Damped modes of a piano unison or a single pizzicato string."""
    release = 0.32 if felt else 0.14
    t = np.arange(round((length + release) * RATE)) / RATE
    y = np.zeros_like(t)
    k = np.arange(1, min(48, int(9700 / f)) + 1)
    # Stiffness stretches the upper partials. The point of excitation gives
    # the comb of weak modes where the moving string has a node.
    stiffness = 0.00018 * (0.58 + (f / 380) ** 2.21) if felt else 0.000055
    freq = f * k * np.sqrt((1 + stiffness * k**2) / (1 + stiffness))
    point = rng.uniform(0.115, 0.137) if felt else rng.uniform(0.205, 0.27)
    weight = np.sin(np.pi * k * point) / k ** (1.44 if felt else 1.56)
    weight *= np.exp(-(freq / (4300 if felt else 2900)) ** 1.8)
    weight *= rng.uniform(0.68, 1.28, len(k))
    if felt:
        weight /= 1 + (102 / freq) ** 2
    weight /= np.linalg.norm(weight)
    phase = rng.uniform(0, 2 * np.pi, len(k))
    decay = 2.73 * (220 / freq) ** 0.58 if felt else 0.26 * (210 / f) ** 0.36 / k**0.76
    unison = ((-0.8, 0.9) if f < 165 else (-1.55, -0.15, 1.68)) if felt else (0,)
    shifted = t - 0.000025 * np.exp(-t / 0.024)
    for cents in unison:
        detune = 2 ** ((cents + rng.normal(0, 0.41)) / 1200)
        for hz, gain, tau, ph in zip(freq, weight, decay, phase, strict=True):
            if abs(gain) < 0.005:
                continue
            count = min(len(t), math.ceil(5.4 * tau * RATE))
            u = t[:count]
            vibration = np.cos((2 * np.pi * detune * hz) * shifted[:count] + ph + rng.normal(0, 0.33))
            envelope = np.exp(-u / tau)
            if felt:
                # The two polarizations decay at different rates.
                envelope = 0.31 * envelope + 0.69 * np.exp(-u / (0.39 * (260 / hz) ** 0.7))
                envelope += 0.45 * (hz / 1980) ** 0.72 * np.exp(-u / 0.042)
            y[:count] += gain * envelope * vibration
    y /= len(unison)
    y *= 1 - np.exp(-t / (0.0024 if felt else 0.004))
    if felt:
        n = round(RATE * 0.32)
        y[:n] += _resonate(rng, t[:n])
    else:
        y += _noise(rng, len(y)) * 0.060 * (1 - np.exp(-t / 0.002)) * np.exp(-t / 0.019)
    return y * _tail(t, length, release)


def _bass(rng, f, length):
    """Heavy strings played near the fingerboard. Pitch eases as tension falls."""
    t = np.arange(round(RATE * (length + 0.55))) / RATE
    vibration = np.zeros_like(t)
    u = t - 0.0015 * np.exp(-t / 0.074)
    for k, level in ((1, 0.92), (2, 0.49), (3, 0.24), (4, 0.15), (6, 0.09), (7, 0.05), (10, 0.04)):
        hz = f * k * np.sqrt(1 + 0.00014 * k * k)
        tone = np.sin(2 * np.pi * hz * u + rng.normal(0, 0.27))
        vibration += level * tone * np.exp(-t * (k - 1) * 0.72)
    return vibration * (1 - np.exp(-t / 0.009)) * np.exp(-t / 0.49) * _tail(t, length, 0.55)


def _tables(rng, f):
    """Periodic bowed-string pressure at the bridge, through body resonances."""
    k = np.arange(1, int(14000 / f) + 1)
    hz = f * k
    scale = (0.225 if f < 70 else 0.37 if f < 142 else 0.69 if f < 232 else 1)
    scale *= rng.uniform(0.92, 1.07)
    modes = np.array([275, 432, 531, 725, 896, 1110, 1490, 2030, 2630, 3400, 4700], dtype=float)
    modes[:5] *= scale
    modes[5:] *= scale**0.34
    offsets = np.log(hz[:, None] / modes)
    width = np.array([0.059, 0.064, 0.068, 0.094, 0.105, 0.092, 0.12, 0.16, 0.19, 0.185, 0.13])
    peaks = [1.2, 0.81, 0.79, 0.61, 0.54, 0.42, 0.21, 0.23, 0.94, 0.70, 0.25]
    body = 0.26 + np.exp(-0.5 * (offsets / width) ** 2) @ peaks
    # A finite contact patch and the bow position suppress high modes.
    bridge = (0.50 + 0.50 * abs(np.sin(k * rng.uniform(0.28, 0.44)))) / k**0.84
    spectra = body * bridge * np.exp(-(hz / 7500) ** 1.65)
    spectra *= rng.uniform(0.51, 1.31, len(k)) / (1 + (scale * 163 / hz) ** 2)
    spectra /= np.linalg.norm(spectra)
    phase = rng.normal(0, 0.6, len(k)) + np.arctan(offsets / width).sum(axis=1)
    spectra = spectra * np.exp(1j * phase)
    dark = spectra / np.sqrt(1 + (hz / 1510) ** 4)
    coefficients = np.column_stack((dark, spectra - dark)).T
    return np.fft.irfft(np.pad(coefficients, ((0, 0), (1, 0))), n=_TABLE, norm="forward") * 0.5


def _bow(rng, f, length, part):
    """A player's evolving intonation, vibrato, bow change, pressure and release."""
    short = part == "short"
    solo = part == "line"
    attack = rng.uniform(0.023, 0.049) if short else rng.uniform(0.066, 0.182)
    release = rng.uniform(0.065, 0.114) if short else rng.uniform(0.19, 0.44)
    if part == "veil":
        attack = min(length / 2, 0.99)
        release = 0.76
    t = np.arange(round((length + release) * RATE)) / RATE
    grid = np.arange(0, t[-1] + 0.008, 0.004)
    count = max(7, int(10 * length))
    drift = np.interp(grid, np.linspace(0, grid[-1], count), rng.normal(0, 3.8, count))
    rate = rng.uniform(4.7, 5.92) + 0.085 * drift
    depth = (1 - np.exp(-grid / 0.21)) * rng.uniform(0.58, 1.11) * (27 if solo else 18)
    vibrato = np.sin(2 * np.pi * np.cumsum(rate) * 0.004 + rng.uniform(0, 2 * np.pi))
    cents = rng.normal(0, 7.2) + drift - rng.uniform(14, 47) * np.exp(-grid / 0.025)
    cents += depth * vibrato
    phase = np.cumsum(np.interp(t, grid, f * 2 ** (cents / 1200))) * (_TABLE / RATE)
    index = (phase.astype(np.int64) + rng.integers(_TABLE)) % _TABLE
    body, edge = _tables(rng, f)
    intensity = np.interp(t, grid, 1 + drift * 0.026 + (0.13 if solo else 0.06) * vibrato)
    if short:
        energy = 0.25 + 1.11 * np.exp(-t / 0.115)
        pressure = (0.3 + 0.97 * np.exp(-t / 0.067)) * np.exp(-t / 0.23)
    else:
        phrase = np.sin(np.pi * np.minimum(1, t / length))
        energy = 0.62 + 0.41 * phrase
        pressure = (0.13 if part == "veil" else 0.54 if solo else 0.33) + 0.36 * phrase
    envelope = (1 - np.exp(-(t / attack) ** 1.83)) * energy * _tail(t, length, release)
    sound = body[index] + edge[index] * pressure * intensity
    sound += _noise(rng, len(t)) * (0.044 + 0.24 * np.exp(-t / (attack * 0.84)))
    return sound * envelope * intensity


# Players, dry trim, send to the chamber.
_MIX = {
    "felt": (1, 0.69, 0.52),
    "pluck": (1, 0.83, 0.49),
    "bass": (1, 0.98, 0.15),
    "short": (4, 0.89, 0.50),
    "string": (3, 1.0, 0.72),
    "line": (2, 0.49, 0.78),
    "veil": (3, 0.73, 1.24),
}


class _Ensemble:
    def __init__(self, seconds):
        self.rng = np.random.default_rng(541_937)
        self.scale = seconds / 108
        self.dry = np.zeros((round(seconds * RATE), 2), np.float32)
        self.room = np.zeros_like(self.dry)

    def play(self, part, at, pitch, length, gain, pan):
        f = _frequency(pitch)
        count, trim, send = _MIX[part]
        for i in range(count):
            lag = self.rng.normal(0, 0.008 if count == 1 else 0.013)
            start = max(0, round((at * self.scale + lag) * RATE))
            if start >= len(self.dry):
                continue
            duration = max(0.03, length * self.scale * self.rng.uniform(0.97, 1.03))
            if part in ("pluck", "felt"):
                y = _pluck(self.rng, f, duration, part == "felt")
            elif part == "bass":
                y = _bass(self.rng, f, duration)
            else:
                y = _bow(self.rng, f, duration, part)
            spread = 0.57 * (i / (count - 1) - 0.5) if count > 1 else 0
            direction = np.clip(pan + spread + self.rng.normal(0, 0.052), -0.93, 0.93)
            angle = np.pi * (1 + direction) / 4
            level = gain * trim * self.rng.uniform(0.94, 1.06) / np.sqrt(count)
            mono = (y * level).astype(np.float32)
            # A near-coincident microphone pair with 6 cm between capsules.
            delay = round(RATE * 0.06 * direction / 343)
            for channel, factor in enumerate((math.cos(angle), math.sin(angle))):
                first = start + max(0, delay if channel == 0 else -delay)
                n = min(len(mono), len(self.dry) - first)
                if n > 0:
                    section = slice(first, first + n)
                    self.dry[section, channel] += mono[:n] * factor
                    self.room[section, channel] += mono[:n] * (send * factor)

    def phrase(self, part, begin, end, notes, gain, pan):
        """Equal cells within a phrase. Dot rests, dash extends, ! marks an accent."""
        pattern = notes.split()
        unit = (end - begin) / len(pattern)
        for i, token in enumerate(pattern):
            if token in ("-", "."):
                continue
            j = i + 1
            while j < len(pattern) and pattern[j] == "-":
                j += 1
            loud = token.startswith("!")
            length = unit * (j - i)
            if part == "short":
                length = min(0.22, length * (0.78 if loud else 0.55))
            if part == "pluck":
                length *= 1.48
            if part == "felt":
                length += 0.33
            # Each phrase has its own slight push and release of tempo.
            u = i / len(pattern)
            at = begin + i * unit + 0.022 * math.sin(2 * np.pi * u)
            level = gain * (1.3 if loud else 1) * (0.88 + 0.15 * math.sin(np.pi * u))
            self.play(part, at, token.lstrip("!"), length, level, pan)

    def choir(self, chords, stop):
        """Five desks from low bass to high violin. Sustain common tones."""
        for desk, (gain, pan) in enumerate(((1.02, 0.12), (0.66, 0.47), (0.73, -0.21),
                                           (0.62, 0.26), (0.55, -0.53))):
            line = [(at, chord.split()[desk], level) for at, chord, level in chords]
            for i, (start, note, level) in enumerate(line):
                if note == "." or (i and line[i - 1][1] == note):
                    continue
                j = i + 1
                while j < len(line) and line[j][1] == note:
                    j += 1
                end = line[j][0] if j < len(line) else stop
                self.play("string", start, note, end - start, gain * level, pan)


def _overture(p):
    # Two low notes under the first exchange. The upper voices arrive with the title.
    p.play("felt", 1.63, "D2", 4.8, 0.63, -0.16)
    p.play("felt", 4.41, "A2", 3.5, 0.55, 0.12)
    p.play("veil", 5.39, "A3", 2.48, 0.13, -0.44)
    p.play("veil", 6.17, "A4", 1.82, 0.125, 0.28)
    p.play("veil", 6.81, "E4", 1.25, 0.107, 0.51)
    p.choir([
        (7.96, "D2 A2 A3 E4 F#4", 0.19),
        (10.48, "B1 F#3 A3 D4 F#4", 0.15),
        (13, "G2 . B3 D4 A4", 0.10),
        (15, "F#2 . A3 D4 E4", 0.07),
        (17, "E2 B2 G3 D4 F#4", 0.089),
        (19, "A1 E3 B3 D4 F#4", 0.091),
        (20.48, "A1 E3 A3 C#4 E4", 0.11),
    ], 21.92)
    p.play("felt", 7.99, "D3", 3.6, 0.91, -0.22)
    p.play("felt", 8.02, "A4", 2.4, 0.83, 0.19)
    p.play("felt", 8.79, "D5", 0.72, 0.68, 0.33)
    p.play("felt", 9.36, "C#5", 1.64, 0.54, 0.26)
    p.play("felt", 10.54, "F#4", 2.81, 0.69, 0.11)
    p.phrase("felt", 9.3, 11.7, ". . . A5 - F#5 E5 D5 .", 0.14, -0.27)
    p.phrase("pluck", 11.5, 15, ". . B2 . F#3 A3 !G2 . . D3 . B3 D3 .", 0.7, 0.27)
    p.phrase("short", 13, 17, ". D4 . . B3 . A3 B3 . A3 E4 . . D4 . A3", 0.33, -0.53)
    p.phrase("pluck", 15, 19, "!F#2 . A2 . . E3 A2 . E2 . . B2 D3 . G3 B3", 0.61, 0.35)
    p.phrase("short", 17, 21.5, ". E4 . D4 G3 B3 . D4 !E4 . B3 . E4 A3 . C#4 E4 .", 0.41, -0.49)
    p.phrase("pluck", 19, 22, "A2 . E3 B3 . F#3 A2 . E3 A3 C#4 E4", 0.63, 0.19)
    p.phrase("felt", 15.73, 22, "E5 - - - D5 - - A4 - - - - B4 - - - - A4 - - C#5 - - . .", 0.41, 0.09)
    p.phrase("felt", 19.75, 21.97, ". B4 D5 . F#5 A5 . . A5 . E5 C#5", 0.14, 0.43)
    p.phrase("pluck", 20.5, 22, ". . C#4 B3 A3 . E4 . F#4 E4 C#4 .", 0.39, -0.56)

    # Short strokes start in different desks. A chromatic change of bass
    # interrupts the regular accents before the long, nearly silent rest.
    p.choir([
        (22, "D2 A2 G3 B3 D4", 0.15),
        (24.5, "B1 F#3 A3 C#4 D4", 0.12),
        (26.5, "C2 G2 B3 D4 E4", 0.17),
        (29, "E2 B2 G3 B3 F#4", 0.10),
        (30.75, "A1 E3 G3 B3 D4", 0.14),
        (32.27, "A1 E3 A3 C#4 E4", 0.19),
        (34, "D2 A2 F#3 B3 E4", 0.27),
    ], 35.24)
    p.phrase("short", 22, 26.5, "!D3 A3 . D3 B3 . G3 A3 B3 . !B2 . F#3 A3 . D3 A3 F#3", 0.48, 0.38)
    p.phrase("short", 22.5, 26.5, ". G4 . D4 . B3 D4 . F#4 . E4 F#4 . C#4 F#4 .", 0.41, -0.57)
    p.phrase("short", 26.5, 30.75, "!C3 G3 E3 . !B3 G3 . C3 D3 G3 E3 . B2 . E3 B3 .", 0.48, 0.34)
    p.phrase("short", 26.5, 30.75, ". B3 . E4 D4 . F#4 . E4 . . D4 . G4 F#4 . B3", 0.38, -0.49)
    p.phrase("pluck", 30.75, 34, "A2 . E3 G3 . A2 . E3 A3 C#4 . E4 .", 0.67, 0.08)
    p.phrase("short", 30.75, 34, ". D4 . B3 E4 . E4 C#4 . E4 F#4 A4 .", 0.45, -0.35)
    p.phrase("line", 21.98, 26.5, "A4 - - D5 - C#5 - - B4 - F#4 - - - . . . .", 0.28, -0.41)
    p.phrase("pluck", 24, 25, ". A4 B4 D5 . B4 A4 .", 0.33, -0.56)
    p.phrase("felt", 26.48, 29.04, "B4 - - E5 - D5 - - G4 -", 0.55, 0.26)
    p.phrase("felt", 29.5, 30.75, ". B4 D5 B4 . F#5 .", 0.14, 0.49)
    p.play("veil", 30.05, "F#5", 2.57, 0.087, -0.26)
    p.play("veil", 30.89, "B4", 1.3, 0.18, 0.62)
    p.play("veil", 32.04, "E5", 2.83, 0.23, -0.6)
    p.phrase("pluck", 31.5, 34, ". . D4 E4 . G4 . . E4 C#4 . A4 . E4 F#4 . A4 . . .", 0.43, -0.56)
    p.phrase("felt", 32.2, 34, ". C#5 E5 . F#5 . A5 . . E6", 0.15, -0.32)
    p.play("felt", 34, "D2", 1.7, 0.86, 0.04)
    p.play("felt", 34.05, "A4", 1.83, 0.66, 0.19)


def _development(p):
    # No pickup under the pause. A quiet return grows into interlocking eighths.
    p.play("veil", 43.17, "A3", 3.5, 0.21, 0.36)
    p.phrase("felt", 43.74, 47, "E3 - - - A3 - - D4 - C#4 - - .", 0.54, -0.11)
    p.phrase("pluck", 45.51, 47, ". A2 . C#3 E3 F#3", 0.53, -0.22)
    p.choir([
        (46.96, "B1 F#3 A3 D4 F#4", 0.15),
        (49, "G1 D3 B3 D4 A4", 0.16),
        (51, "A1 D3 F#3 A3 E4", 0.11),
        (53, "G#1 E3 B3 C#4 E4", 0.17),
        (55, "A1 E3 G3 B3 D4", 0.19),
    ], 56.62)
    p.phrase("short", 47, 51, "!B2 . F#3 !A3 F#3 . B2 F#3 !G2 D3 . G3 . B3 A3 D3", 0.53, 0.31)
    p.phrase("short", 47, 51, ". D4 . A3 . !D4 C#4 . . B3 D4 . !A4 . . F#4", 0.49, -0.53)
    p.phrase("short", 51, 55, "A2 . D3 A3 F#3 . D3 F#3 !G#2 B2 . E3 B2 . G#3 B3", 0.56, 0.36)
    p.phrase("short", 51, 55, ". !E4 . . A4 D4 . A3 . B3 . C#4 E4 . C#4 E4", 0.46, -0.5)
    p.phrase("short", 55, 56.78, "!A2 . E3 A3 E3 . B3", 0.51, 0.38)
    p.phrase("short", 55, 56.78, ". !D4 . B3 . E4 G4", 0.39, -0.45)
    p.phrase("felt", 46.99, 51, "F#4 - - B4 - A4 - - D4 - - - - E4 - -", 0.69, 0.12)
    p.phrase("line", 51, 56.8, "A4 - - E5 - - C#5 - B4 - - A4 - - - .", 0.39, 0.53)
    p.phrase("felt", 47, 49, ". . . D5 . B4 . F#5 A5 D5 . .", 0.17, 0.38)
    p.phrase("pluck", 49.25, 51, "B3 . G3 B3 D4 G4 . B4 . A4 F#4 E4 . A3", 0.36, -0.56)
    p.phrase("felt", 52, 55, ". A4 . F#5 A5 . . E5 . . B4 C#5 . E5 F#5 A5", 0.15, -0.24)
    p.phrase("pluck", 54.5, 56.5, ". . B3 E4 . E4 . G4 E4 D4 B3 . D4 B3 G3 .", 0.35, -0.56)
    p.play("veil", 54.54, "E5", 2.33, 0.157, 0.36)

    # A different answer to the same figure, first over F natural.
    p.choir([
        (57, "F2 C3 A3 B3 E4", 0.09),
        (59.48, "E2 G3 B3 D4 E4", 0.083),
        (61.73, "D2 B2 G3 B3 E4", 0.11),
        (63.5, "B1 F#3 A3 D4 F#4", 0.17),
        (65.5, "E2 B2 G3 D4 F#4", 0.18),
        (67.5, "A1 E3 G3 B3 D4", 0.18),
        (69, "A1 E3 F#3 C#4 E4", 0.21),
    ], 69.95)
    p.play("felt", 57.13, "F3", 2.35, 0.78, -0.12)
    p.play("felt", 57.89, "E5", 2.3, 0.42, 0.42)
    p.phrase("pluck", 58.75, 63.5, "A2 . . E3 . G3 . D4 . . B3 . D3 . B3 A3 . G3 E3", 0.62, 0.31)
    p.phrase("line", 59.44, 63.49, "G4 - - B4 - - A4 - - E4 - -", 0.23, -0.6)
    p.phrase("short", 63.5, 67.5, "!B2 . F#3 B3 D3 . A3 F#3 !E3 B3 . G3 B2 . D3 E3", 0.55, 0.39)
    p.phrase("short", 63.5, 67.5, ". D4 . A3 . C#4 F#4 . G4 . B3 . D4 E4 . G4", 0.51, -0.4)
    p.phrase("short", 67.5, 70, "A2 E3 . G3 . B3 E3 F#3 A3 C#4", 0.55, 0.48)
    p.phrase("short", 67.5, 70, ". B3 D4 . G4 . A4 . C#5 .", 0.46, -0.57)
    p.phrase("felt", 63.5, 70, "F#4 - - B4 - A4 - - G4 - - D5 - B4 - - E5 - D5 - - - C#5 - - -", 0.61, 0.28)
    p.play("veil", 63.7, "A5", 1.5, 0.138, 0.16)
    p.play("veil", 64.7, "F#5", 2.55, 0.16, -0.45)
    p.phrase("pluck", 65.75, 67, ". D4 E4 F#4 . D4 B3 G3 E3 .", 0.32, -0.56)
    p.phrase("felt", 67.5, 70, ". D5 . . G5 . . B4 D5 . . F#5 E5 . A5 .", 0.17, -0.58)
    p.phrase("pluck", 68, 70, ". . . D4 G4 B4 . G4 . E4 . C#4 A3 C#4 E4 F#4", 0.38, -0.56)

    # The two lines overlap for part of a bow stroke, then exchange registers.
    p.choir([
        (70, "D2 A2 F#3 B3 E4", 0.13),
        (72, "C#2 F#3 A3 C#4 E4", 0.11),
        (74, "B1 F#3 A3 D4 C#5", 0.125),
        (76, "G1 D3 B3 E4 A4", 0.145),
        (78, "E2 B2 G3 D4 F#4", 0.145),
        (80.05, "A1 E3 G3 D4 A4", 0.12),
    ], 81.55)
    p.phrase("line", 70, 75, "A3 - - D4 - C#4 - - F#3 - - - A3 - B3 - C#4 - - -", 0.37, 0.34)
    p.phrase("line", 74.36, 80.08, "D5 - - C#5 - - A4 - - B4 - - E5 - D5 - - A4 - -", 0.33, -0.43)
    p.phrase("pluck", 70, 74, "D3 . . A3 . B3 F#3 . C#3 . . A3 . C#4 . .", 0.57, -0.22)
    p.phrase("short", 74, 78, "B2 . F#3 A3 D3 . B2 F#3 !G2 . D3 . B3 A3 D3 .", 0.38, 0.27)
    p.phrase("felt", 76.49, 81.19, "E4 - - A4 - B4 - - G4 - - D4 - - E4 - - - -", 0.49, 0.16)
    p.phrase("pluck", 75.5, 77.5, ". . C#4 D4 . B3 . E4 G4 . B4 A4 . E4 . .", 0.28, -0.56)
    p.phrase("felt", 78.4, 81.8, ". D5 - A5 E5 . . . . . .", 0.16, 0.36)
    p.play("veil", 79.2, "E5", 2.6, 0.16, 0.4)


def _coda(p):
    # A quiet held fifth under the instrument scene. Only bowed sounds here,
    # with no attempt to imitate or sonify any simulator contact.
    p.play("veil", 80.35, "A3", 8.6, 0.23, -0.42)
    p.play("veil", 81.05, "E4", 6.8, 0.24, 0.32)
    p.play("veil", 83.70, "B4", 6.09, 0.13, -0.07)
    p.play("veil", 87.15, "D4", 7.53, 0.27, 0.21)
    p.play("veil", 88.62, "A3", 5.52, 0.28, -0.56)
    p.play("veil", 90.74, "G3", 5.30, 0.32, 0.43)
    p.play("veil", 93.6, "A3", 2.38, 0.38, -0.47)
    p.play("veil", 94.04, "E4", 1.93, 0.33, 0.37)
    p.play("veil", 94.67, "A4", 1.32, 0.28, 0.58)
    p.choir([
        (95.92, "G1 D3 B3 D4 F#4", 0.29),
        (97.53, "F#2 D3 A3 D4 E4", 0.24),
        (99, "E2 B2 G3 D4 F#4", 0.28),
        (100.47, "A1 E3 A3 C#4 E4", 0.31),
        (102, "D2 A2 F#3 A3 E4", 0.24),
    ], 103.84)
    p.phrase("short", 96.04, 99, "!G2 D3 A3 !B3 . D3 F#2 . A2 D3 F#3 A3", 0.64, 0.39)
    p.phrase("short", 96, 99, ". D4 . B3 !D4 A4 . E4 F#4 . A4 D5", 0.55, -0.38)
    p.phrase("short", 99, 102, "E2 . B2 E3 G3 B3 !A2 E3 A3 C#4 E4 .", 0.7, 0.31)
    p.phrase("short", 99, 102, ". !G4 F#4 D4 . B3 E4 . A4 B4 C#5 .", 0.62, -0.5)
    p.phrase("line", 95.96, 102.93,
             "A4 - - D5 - C#5 F#4 - - A4 - E5 - - D5 - - C#5 - - D5 - - -", 0.45, -0.37)
    p.phrase("felt", 96.03, 102, "A4 - - D5 - - F#4 - - E4 - - !G4 - B4 D5 - - E5 - - C#5 - -", 0.78, 0.14)
    p.phrase("felt", 96.05, 97.7, "A5 . D6 . . C#6 . F#5", 0.24, -0.28)
    p.phrase("pluck", 98, 99, ". . D4 F#4 A4 . E4 D4", 0.48, -0.56)
    p.phrase("felt", 99.2, 102, "G5 . F#5 . D5 . E5 A5 . C#6 D6 . .", 0.21, 0.25)
    p.phrase("pluck", 100.3, 102, ". A4 E4 . G4 E4 . A4 B4 C#5 E5 . D5 C#5", 0.47, -0.56)
    p.play("veil", 98.1, "A5", 3.95, 0.24, -0.37)
    p.play("veil", 101.18, "E5", 2.39, 0.27, 0.41)
    p.play("felt", 102, "D2", 3.12, 0.94, -0.12)
    p.play("felt", 102.02, "A3", 2.72, 0.61, 0.12)
    p.play("felt", 104.18, "D5", 3.34, 0.65, 0.04)


def _foundation(p):
    # Low pizzicato outlines the changes without marking every beat.
    for at, note, level in [
        (8, "D1", 0.62), (10.49, "B1", 0.32), (13, "G1", 0.42), (17, "E1", 0.37),
        (19, "A1", 0.43), (22, "D1", 0.65), (24.5, "B1", 0.36), (26.5, "C2", 0.55),
        (30.75, "A1", 0.43), (34, "D1", 0.76), (47, "B1", 0.77), (48.48, "B1", 0.27),
        (49, "G1", 0.5), (51, "A1", 0.71), (53, "G#1", 0.50), (55, "A1", 0.52),
        (57, "F1", 0.42), (61.75, "D1", 0.27), (63.5, "B1", 0.73), (65.5, "E1", 0.58),
        (67.5, "A1", 0.43), (70, "D1", 0.71), (74, "B1", 0.30), (76, "G1", 0.46),
        (79.99, "A1", 0.25), (96.03, "G1", 0.88), (97.5, "F#1", 0.55),
        (99, "E1", 0.71), (100.48, "A1", 0.79), (102, "D1", 0.85),
    ]:
        p.play("bass", at, note, 1.65, level, 0)


def _space(room, rng):
    """Synthetic stereo chamber. Individual early paths and a diffuse, darker late field."""
    t = np.arange(round(2.8 * RATE)) / RATE
    out = np.zeros_like(room)
    for side in range(2):
        impulse = np.zeros_like(t)
        for low, high, rt, weight in ((85, 480, 2.15, 0.14), (415, 3000, 2.1, 0.35),
                                      (2700, 9900, 1.55, 0.37)):
            filt = signal.butter(2, [low, high], btype="bandpass", fs=RATE, output="sos")
            diffuse = signal.sosfilt(filt, rng.standard_normal(len(t)))
            diffuse *= np.exp(-6.908 * t / rt) * np.clip((t - 0.027) / 0.044, 0, 1)
            impulse += diffuse * (weight / np.linalg.norm(diffuse))
        for delay, amp in ((0.017, 0.24), (0.026, -0.2), (0.035, 0.17), (0.057, 0.13)):
            impulse[round(RATE * (delay + rng.uniform(-0.004, 0.004)))] += amp
        source = room[:, side] * 0.84 + room[:, 1 - side] * 0.55
        out[:, side] = signal.oaconvolve(source, impulse.astype(np.float32))[:len(room)]
    return out


def _loudness(y):
    """BS.1770 K-weighting at 48 kHz and overlapping, gated stereo block powers."""
    filters = [
        [1.53512486, -2.69169619, 1.19839281, 1, -1.69065929, 0.73248077],
        [1, -2, 1, 1, -1.99004745, 0.99007225],
    ]
    block = RATE // 10
    energy = np.zeros(len(y) // block)
    for track in y.T:
        z = signal.sosfilt(filters, track[:len(energy) * block])
        energy += np.mean(z.reshape(-1, block) ** 2, axis=1)
    power = np.convolve(energy, np.ones(4) / 4, "valid")
    power = power[power > 10 ** ((-70 + 0.691) / 10)]
    if not len(power):
        return -70
    return float(-0.691 + 10 * np.log10(power[power > power.mean() * 0.1].mean()))


def _master(y):
    highpass = signal.butter(2, 29, fs=RATE, btype="highpass", output="sos")
    for track in y.T:
        track[:] = signal.sosfilt(highpass, track)
    # Center the bass for mono playback. Preserve the natural spread above it.
    lowpass = signal.butter(2, 118, fs=RATE, output="sos")
    side = signal.sosfiltfilt(lowpass, 0.5 * (y[:, 0] - y[:, 1]), padlen=0)
    y[:, 0] -= side
    y[:, 1] += side
    # Leave the opening speech unmasked, let the real pause be silent and
    # clear space for the instrument scene. No fabricated percussive hits.
    t = np.linspace(0, 108, len(y), dtype=np.float32)
    shape = np.interp(t, [1.55, 1.6, 4, 7.25, 8.2, 34, 35.2, 36, 43, 44.2, 80.4,
                          81.8, 82.5, 93.55, 95.85, 101.9, 102.3, 106.7, 107.82],
                      [0, 0.38, 0.42, 0.58, 1, 1, 0.76, 0, 0, 1, 1,
                       0.32, 0.30, 0.45, 0.89, 0.85, 1, 0.8, 0])
    y *= shape[:, None]
    if len(y) >= RATE * 0.4:
        y *= 10 ** ((-18 - _loudness(y)) / 20)
    high = np.abs(y) > 0.73
    y[high] = np.sign(y[high]) * (0.73 + 0.17 * np.tanh((np.abs(y[high]) - 0.73) / 0.17))
    return y


def score(seconds=108):
    """Return the stereo music stem, shape (round(seconds * 48000), 2), dtype float32.

    Cue times and note values scale with the duration. The natural response of
    the instruments and the chamber stays fixed. All cues are written for 108 s.
    """
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a positive finite duration")
    players = _Ensemble(seconds)
    if len(players.dry) == 0:
        return players.dry
    _overture(players)
    _development(players)
    _coda(players)
    _foundation(players)
    players.dry += _space(players.room, players.rng)
    return _master(players.dry)
