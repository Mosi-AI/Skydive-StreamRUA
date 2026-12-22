"""Sealed audio inputs and preflight for the conversation experiment."""

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ....actions.speech import Recognizer, read_pcm
from ....bench.recorder import hashfile
from ...hearing import PACKET
from ...ledger import SOUNDS
from ...runtime.speech import RATE, Synth, write_wav
from . import QUESTION, USER_FILES


def fixtures(folder, synth):
    """Reuse the two sealed clips. Generate the question before admission."""
    manifest = json.loads((SOUNDS / "manifest.json").read_text())["files"]
    first, edit = (SOUNDS / name for name in USER_FILES)
    for name in USER_FILES:
        if hashfile(SOUNDS / name) != manifest[name]["sha256"]:
            raise ValueError("Changed handoff input")
    question = Path(folder) / "question.wav"
    write_wav(question, synth.speak(QUESTION, sid=0))
    return first, question, edit


def check():
    with TemporaryDirectory() as tmp, closing(Synth()) as synth, closing(Recognizer()) as asr:
        for clip, expected in zip(fixtures(tmp, synth), ("橙汁", "拿到了吗", "牛奶"), strict=True):
            data = read_pcm(clip)
            for i in range(0, len(data), PACKET):
                asr.accept(data[i : i + PACKET])
            text = asr.accept(b"")
            print("handoff", clip.name, text)
            if expected not in text:
                raise ValueError("Unexpected handoff ASR transcript")
        print("TTS check", len(synth.speak(QUESTION)) // 2, "samples at", RATE, "Hz")
