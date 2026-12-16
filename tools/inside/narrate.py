"""Offline synthetic Mandarin voice-over for the local handover walkthrough."""

from pathlib import Path
import argparse
import hashlib
import json
import wave
import numpy as np
import sherpa_onnx as so


def voice(path):
    m = so.OfflineTtsKokoroModelConfig(
        model=str(path / "model.onnx"),
        tokens=str(path / "tokens.txt"),
        lexicon=str(path / "lexicon-zh.txt"),
        voices=str(path / "voices.bin"),
        data_dir=str(path / "espeak-ng-data"),
        lang="zh",
    )
    return so.OfflineTts(
        so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(kokoro=m, num_threads=2))
    )


def lines():
    for line in (
        Path(__file__)
        .with_name("narration.txt")
        .read_text(encoding="utf8")
        .splitlines()
    ):
        yield line.split("|")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--speed", type=float, default=1.12)
    p.add_argument("--speaker", type=int, default=3)
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    t = voice(a.model)
    a.output.mkdir(parents=True, exist_ok=False)
    records = {}
    for key, zh, en in lines():
        if a.only and key not in a.only:
            continue
        out = t.generate(zh, sid=a.speaker, speed=a.speed)
        rate = out.sample_rate
        x = np.array(out.samples, dtype=np.float32)
        assert rate == 24000 and len(x) > 0 and np.isfinite(x).all()
        nz = np.flatnonzero(abs(x) > 0.003)
        x = x[max(0, nz[0] - 1200) : nz[-1] + 1800]
        n = min(len(x) // 4, 360)
        fade = np.linspace(0, 1, n)
        x[:n] *= fade
        x[-n:] *= fade[::-1]
        db = max(1.0e-5, float(np.sqrt(np.mean(x**2))))
        y = np.tanh(x * (0.154 / db)) * 0.86
        file = a.output / (key + ".wav")
        with wave.open(str(file), "wb") as f:
            f.setparams((1, 2, rate, 0, "NONE", "NONE"))
            f.writeframes(np.round(y * 32767).astype("<i2").tobytes())
        records[key] = dict(
            zh=zh,
            en=en,
            samples=len(y),
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        )
        print(key, round(len(y) / rate, 3), zh, flush=True)
    (a.output / "record.json").write_text(
        json.dumps(
            dict(rate=rate, speed=a.speed, speaker=a.speaker, clips=records),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
