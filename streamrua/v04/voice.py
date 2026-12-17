"""Bilingual, concurrent PCM input with a single authoritative transcript.

Speech is paced by the sample clock. A clip name cannot be sent to an inference
provider. Microphone and reproducible recordings use the same recognizer.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import time
import wave
from array import array
from pathlib import Path
from types import SimpleNamespace

from ..actions.speech import BASE, RATE, Recognizer, Speech, read_pcm
from ..bench.recorder import hashfile, save

AUDIO = BASE / "docs" / "v04" / "speech"
PACKET_BYTES = 2 * RATE * 40 // 1000
ONSET_SAMPLES = RATE // 100
ONSET_RMS = 412  # -38 dBFS, PCM16


def speech_source(lang, clip):
    """Resolve a published PCM name, independently of any transcript."""
    if lang not in ("zh", "en"):
        raise ValueError("Expected zh or en")
    if not isinstance(clip, str) or not re.fullmatch("[a-z][a-z-]{0,48}", clip):
        raise ValueError("Invalid sound name")
    folder = AUDIO
    if clip in ("plain-left", "plain-right"):
        folder = AUDIO.parent / "plain"
    elif clip in ("brief-undo", "brief-next-car", "brief-next-shampoo"):
        folder = AUDIO.parent / "dojo-brief"
    path = folder / lang / (clip + ".wav")
    if any(p.is_symlink() for p in (folder, path.parent, path)):
        raise ValueError("Linked sound source")
    return path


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


class Voice(Speech):
    def __init__(self, root: Path, lang="zh", *, session=None, recognizer_factory=None):
        if lang not in ("en", "zh"):
            raise ValueError("Expected zh or en")
        self.lang = lang
        self._standalone = session is None
        if self._standalone:
            session = SimpleNamespace(
                version=0, locked=False, log=SimpleNamespace(root=Path(root))
            )
        if Path(session.log.root) != Path(root):
            raise ValueError("Mismatched speech directory")
        if not recognizer_factory:
            home = Path(os.getenv("STREAMRUA_HOME", BASE / ".local"))
            folder = (
                os.getenv("STREAMRUA_ASR_EN_DIR", home / "asr/en")
                if lang == "en"
                else None
            )

            def recognizer_factory():
                threads = os.getenv("STREAMRUA_ASR_THREADS")
                if threads is None:
                    return Recognizer(model_dir=folder)
                if threads not in ("1", "2", "4"):
                    raise ValueError("STREAMRUA_ASR_THREADS must be 1, 2 or 4")
                # Keep the complete flush. A shorter tail dropped final
                # words in the independent CPU study.
                return Recognizer(
                    model_dir=folder,
                    tuning={"threads": int(threads), "tail_samples": 11000},
                )

        self._incomplete = []
        super().__init__(session, recognizer_factory=recognizer_factory)
        self.recognizer.meta.update(
            language=lang,
            fixture_packet_ms=40,
            onset_samples=ONSET_SAMPLES,
            onset_rms=ONSET_RMS,
        )

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def play(self, clip: str):
        # No text manifest, prompt, or upcoming utterance is read at runtime.
        pcm = read_pcm(speech_source(self.lang, clip))
        self._play_pcm(clip, pcm, self.session.version, packet_bytes=PACKET_BYTES)

    def start(self, uid, expected=None, *, clip=None):
        with self.lock:
            super().start(uid, expected, clip=clip)
            self._incomplete.append(self.active)

    def start_detected(self, uid, *, expected, lead_samples, trim_samples=0):
        """A browser opened a turn after detecting speech. Keep the host clock."""
        if (
            type(lead_samples) is not int
            or lead_samples not in range(960, 3201, 320)
            or type(trim_samples) is not int
            or not 0 <= trim_samples <= lead_samples - 320
        ):
            raise ValueError("Invalid browser pre-roll")
        with self.lock:
            self.start(uid, expected=expected)
            self.active.update(
                input_mode="hands-free",
                client_buffered_samples=lead_samples,
                client_trimmed_samples=trim_samples,
            )

    def feed(self, uid, index, data):
        with self.lock:
            super().feed(uid, index, data)
            rec = self.active
            if data and "onset_ns" not in rec:
                offset, hit = voiced_offset(rec["raw"], rec.get("vad_sample", 0))
                rec["vad_sample"] = offset
                if hit:
                    # Packet reception, not a backdated estimate of onset.
                    rec["onset_ns"] = rec["chunks"][-1]["at"]

    @property
    def speech_onset_ns(self):
        """Earliest received audible packet in the active, uncancelled turn."""
        with self.lock:
            rec = self.active
            if rec and not rec.get("cancelled"):
                return rec.get("onset_ns")
            return None

    def poll(self):
        with self.lock:
            result = super().poll()
            if result:
                self._incomplete.pop()
                if self._standalone:
                    self.session.version += 1
            return result

    def partial(self):
        """Snapshot the latest provisional transcript for display or lookahead."""
        with self.lock:
            active = self.active
            if active and active["parts"] and not active.get("cancelled"):
                return dict(active["parts"][-1], version=active["version"])
            return None

    def close(self):
        if self.stopped.is_set():
            return
        super().close()
        # Keep rejected, cancelled and truncated recordings distinct from final ASR.
        pending = []
        for i, item in enumerate(self._incomplete, 1):
            info = {k: v for k, v in item.items() if k not in ("uid", "raw")}
            data = bytes(item["raw"])
            info.update(discarded=True, stopped=time.monotonic_ns())
            if data:
                info["file"] = f"speech/incomplete-{i:02d}.wav"
                path = self.root / info["file"]
                with wave.open(str(path), "wb") as f:
                    f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    f.writeframes(data)
                info.update(
                    sha256=hashfile(path), pcm_sha256=hashlib.sha256(data).hexdigest()
                )
            pending.append(info)
        if pending:
            save(self.root / "speech-incomplete.json", pending)
