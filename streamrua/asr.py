"""Local CPU streaming ASR process. Input is mono signed 16-bit PCM, 16 kHz."""

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx as so


def main():
    p = Path(os.environ["STREAMRUA_ASR_DIR"])
    decoder = so.OnlineRecognizer.from_transducer(
        tokens=str(p / "tokens.txt"),
        encoder=str(p / "encoder.int8.onnx"),
        decoder=str(p / "decoder.onnx"),
        joiner=str(p / "joiner.int8.onnx"),
        num_threads=2,
        provider="cpu",
        decoding_method="greedy_search",
    )
    print(json.dumps({"ready": True, "sherpa": so.__version__}), flush=True)
    inp = sys.stdin.buffer
    stream = None
    while header := inp.read(4):
        size = struct.unpack("<I", header)[0]
        if size > 32000 or size % 2:
            raise ValueError("Invalid PCM length")
        if stream is None:
            stream = decoder.create_stream()
        if size:
            samples = (
                np.frombuffer(inp.read(size), dtype="<i2").astype(np.float32) / 32768
            )
            stream.accept_waveform(16000, samples)
        else:
            stream.accept_waveform(16000, np.zeros(11000, np.float32))
            stream.input_finished()
        while decoder.is_ready(stream):
            decoder.decode_stream(stream)
        print(json.dumps({"text": decoder.get_result(stream).strip()}), flush=True)
        if not size:
            stream = None


if __name__ == "__main__":
    main()
