"""One named, immutable speech fixture per original gallery entry.

The simulation owner paces clips. No key, filename, script or future text enters
a model request. The archived PCM digests also cover recordings in other languages.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from ..actions.speech import Recognizer, read_pcm
from .hearing import PACKET
from .ledger import BASE


@dataclass(frozen=True)
class Fixture:
    scene: str
    lang: str
    names: tuple[str, ...]

    @property
    def clips(self):
        return tuple(
            BASE / "docs/v04/speech" / self.lang / (n + ".wav") for n in self.names
        )

    def recognizer(self):
        if self.lang == "en":
            home = Path(os.environ.get("STREAMRUA_HOME", BASE / ".local"))
            return Recognizer(
                model_dir=os.environ.get("STREAMRUA_ASR_EN_DIR", home / "asr/en")
            )
        return Recognizer()


DEMOS = {
    "juice": Fixture("libero", "zh", ("juice", "milk", "recall")),
    "milk": Fixture("libero", "zh", ("milk-first", "juice-edit", "recall")),
    "redirect": Fixture("twin", "zh", ("gentle-left", "wait-right")),
    "team": Fixture("twin", "en", ("gentle-right", "left", "dual-next")),
    "car": Fixture("dojo", "zh", ("natural-car", "undo-clear", "natural-next-shampoo")),
    "shampoo": Fixture(
        "dojo", "en", ("natural-shampoo", "undo-clear", "natural-next-car")
    ),
}


def check_audio(key, *, decode=False):
    fixture = DEMOS[key]
    archive = json.loads((BASE / f"docs/data/{key}.json").read_text(encoding="utf8"))
    pcm = [read_pcm(clip) for clip in fixture.clips]
    if [hashlib.sha256(w).hexdigest() for w in pcm] != [
        v["pcm_sha256"] for v in archive["voices"]
    ]:
        raise ValueError("The speech differs from the archived input")
    if decode:
        with closing(fixture.recognizer()) as decoder:
            for i, sound in enumerate(pcm, 1):
                for off in range(0, len(sound), PACKET):
                    decoder.accept(sound[off : off + PACKET])
                text = decoder.accept(b"")
                if not text.strip():
                    raise ValueError("No final ASR transcript")
                print(key, i, text)
