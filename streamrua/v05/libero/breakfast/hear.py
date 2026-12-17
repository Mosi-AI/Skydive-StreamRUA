"""Streaming Mandarin hypotheses, with one independent pass over the received PCM."""

import os
import sys
import json
import struct
import hashlib
import subprocess
from pathlib import Path


def worker():
    import sherpa_onnx as so
    import numpy as np

    stream_dir = Path(os.environ["STREAMRUA_ASR_DIR"])
    final_dir = Path(os.environ["VL"]) / "breakfast-asr"
    models = [
        stream_dir / k
        for k in ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx")
    ]
    models += [final_dir / p for p in ("model.int8.onnx", "tokens.txt")]
    online = so.OnlineRecognizer.from_transducer(
        tokens=str(models[0]),
        encoder=str(models[1]),
        decoder=str(models[2]),
        joiner=str(models[3]),
        num_threads=2,
        provider="cpu",
        decoding_method="greedy_search",
    )
    final = so.OfflineRecognizer.from_sense_voice(
        str(models[4]),
        str(models[5]),
        num_threads=3,
        language="zh",
        use_itn=False,
        provider="cpu",
    )
    print(
        json.dumps(
            {
                "stream": stream_dir.name,
                "endpoint": "SenseVoice 2024-07-17",
                "files": {
                    str(p.relative_to(p.parent.parent)): hashlib.sha256(
                        p.read_bytes()
                    ).hexdigest()
                    for p in models
                },
                "rate": 16000,
                "sherpa": so.__version__,
                "device": "cpu",
            }
        ),
        flush=True,
    )
    stream = online.create_stream()
    samples = []
    f = sys.stdin.buffer
    while header := f.read(4):
        n = struct.unpack("<I", header)[0]
        if n > 1280 or n % 2:
            raise ValueError("Unexpected ASR packet")
        if n:
            x = np.frombuffer(f.read(n), "<i2").astype(np.float32) / 32768
            samples.append(x)
            stream.accept_waveform(16000, x)
            while online.is_ready(stream):
                online.decode_stream(stream)
            text = online.get_result(stream)
        else:
            s = final.create_stream()
            s.accept_waveform(16000, np.concatenate(samples))
            final.decode_stream(s)
            text = s.result.text
            stream = online.create_stream()
            samples.clear()
        print(json.dumps({"text": text.strip()}), flush=True)


if __name__ == "__main__":
    worker()
else:
    from ....actions.speech import Recognizer

    class DuplexASR(Recognizer):
        def __init__(self):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            env.pop("PYTHONPATH", None)
            self.proc = subprocess.Popen(
                [env["STREAMRUA_ASR_PY"], "-Bu", __file__],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                env=env,
            )
            try:
                self.meta = self.read(60)
            except BaseException:
                self.close()
                raise
