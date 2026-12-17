"""Create the nine spoken turns offline. Only the sound wave reaches the recognizer."""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path


def synthesize(voice, text, sid, rate):
    import numpy as np

    result = voice.generate(text, sid=sid, speed=rate)
    values = np.asarray(result.samples, dtype=np.float64)
    if result.sample_rate != 24000 or not np.isfinite(values).all():
        raise ValueError("Expected finite 24 kHz samples")
    active = np.flatnonzero(np.abs(values) > 0.005)
    if len(active) < 480:
        raise ValueError("Empty synthesis")
    samples = values[max(0, active[0] - 480) : active[-1] + 1056]
    # A two-phase 73-tap low-pass filter, as used for the archived recordings.
    offsets = np.arange(-36, 37)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(samples, 36), 73)
    pcm = np.empty(len(samples) // 3 * 2)
    for phase in (0, 1):
        coeff = np.blackman(73) * np.sinc((offsets - phase / 2) * (7400 / 12000))
        pcm[phase::2] = windows[phase::3][: len(pcm) // 2] @ (coeff / coeff.sum())
    envelope = np.linspace(0, 1, 160)
    pcm[:160] *= envelope
    pcm[-160:] *= envelope[::-1]
    pcm = np.tanh(pcm * (0.15 / np.sqrt(np.mean(pcm * pcm)))) * 0.95
    return np.rint(pcm * 32767).astype("<i2").tobytes()


def render(bank, out, lines):
    import sherpa_onnx as so

    cfg = so.OfflineTtsKokoroModelConfig(
        model=str(bank / "model.onnx"),
        tokens=str(bank / "tokens.txt"),
        lexicon=str(bank / "lexicon-zh.txt"),
        voices=str(bank / "voices.bin"),
        data_dir=str(bank / "espeak-ng-data"),
        lang="zh",
    )
    voice = so.OfflineTts(
        so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(kokoro=cfg, num_threads=2))
    )
    out.mkdir(parents=True)
    summary = {
        "engine": "Kokoro multilingual v1.1",
        "sherpa": so.__version__,
        "clips": {},
    }
    for scene, dialogue in lines.items():
        if scene not in ("libero", "twin", "dojo"):
            raise ValueError("Unknown dialogue")
        folder = out / scene
        folder.mkdir()
        for i, (text, sid, rate) in enumerate(dialogue, 1):
            path = folder / f"{i}.wav"
            audio = synthesize(voice, text, sid, rate)
            with wave.open(str(path), "wb") as sound:
                sound.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                sound.writeframes(audio)
            key = path.relative_to(out).as_posix()
            summary["clips"][key] = {
                "text": text,
                "speaker": sid,
                "rate": rate,
                "samples": len(audio) // 2,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            print(key, round(len(audio) / 32000, 2), text, flush=True)
    (out / "credits.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )


def listen(folder):
    from contextlib import closing

    from streamrua.actions.speech import Recognizer, read_pcm

    with closing(Recognizer()) as rec:
        for path in sorted(folder.glob("*/*.wav")):
            raw = read_pcm(path)
            last = ""
            parts = []
            for start in range(0, len(raw), 1280):
                chunk = raw[start : start + 1280]
                text = rec.accept(chunk)
                if text != last:
                    parts.append([round((start + len(chunk)) / 32000, 3), text])
                    last = text
            print(
                path.relative_to(folder),
                round(len(raw) / 32000, 3),
                rec.accept(b""),
                parts,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--lines", type=Path)
    args = parser.parse_args()
    if args.bank and args.lines:
        render(args.bank, args.folder, json.loads(args.lines.read_text()))
    else:
        listen(args.folder)
