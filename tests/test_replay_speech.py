"""Exercise replay with synthetic, uneven packets. No ASR installation required."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

from tools import replay_speech as audio


class FakeASR:
    meta: ClassVar[dict] = {
        "ready": True,
        "files": {"encoder": "digest"},
        "rate": 16000,
    }

    def __init__(self):
        self.packets = []
        self.closed = False

    def accept(self, packet):
        self.packets.append(packet)
        return ("one", "one", "", "one", "two", "final")[(len(self.packets) - 1) % 6]

    def close(self):
        self.closed = True


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "private-episode"
        self.folder = self.root / "speech"
        self.folder.mkdir(parents=True)
        self.wav = self.folder / "01.wav"
        self.packets = [bytes([n, 0]) * n for n in (2, 1, 4, 2, 3)]
        pcm = b"".join(self.packets)
        with wave.open(str(self.wav), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes(pcm)
        self.rec = {
            "version": 1,
            "file": "speech/01.wav",
            "clip": None,
            "text": "final",
            "sha256": sha256(self.wav.read_bytes()).hexdigest(),
            "pcm_sha256": sha256(pcm).hexdigest(),
            "start": 0,
            "end": 6000000,
            "final": 7000000,
            "chunks": [
                {"at": i * 1000000, "samples": len(packet) // 2}
                for i, packet in enumerate(self.packets, 1)
            ],
            "parts": [{"at": 1000001, "text": "one"}, {"at": 5000001, "text": "two"}],
        }
        self.event = {
            "kind": "request",
            "version": 1,
            "source": "microphone",
            "text": "final",
            "queued": 7000000,
            "received": 8000000,
        }
        self.events = [{"kind": "reset"}, self.event]
        self.log = {
            "schema": 1,
            "utterances": [self.rec],
            "recognizer": dict(FakeASR.meta),
        }
        self.asr = FakeASR()
        mock = patch.object(audio, "Recognizer", return_value=self.asr)
        mock.start()
        self.addCleanup(mock.stop)
        self.save()

    def save(self):
        (self.root / "speech.json").write_text(json.dumps(self.log))
        (self.root / "events.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.events)
        )

    def fails(self, reason):
        self.save()
        with self.assertRaisesRegex(audio.Mismatch, reason):
            audio.replay(self.root)

    def test_packet_boundaries_empty_duplicate_partials_eof_and_no_writes(self):
        def state():
            return {
                p.name: (p.stat().st_mtime_ns, p.read_bytes())
                for p in self.root.rglob("*")
                if p.is_file()
            }

        before = state()
        self.assertEqual(
            audio.replay(self.root),
            {"utterances": 1, "chunks": 5, "partials": 2, "samples": 12},
        )
        self.assertEqual(self.asr.packets, self.packets + [b""])
        self.assertTrue(self.asr.closed)
        self.assertEqual(state(), before)

    def test_live_text_before_microphone(self):
        self.events.insert(1, {"kind": "request", "source": "browser", "version": 1})
        self.wav.rename(self.folder / "02.wav")
        self.rec.update(version=2, file="speech/02.wav")
        self.event["version"] = 2
        self.save()
        self.assertEqual(audio.replay(self.root)["utterances"], 1)

    def test_fixed_manifest_checks_original_fixture_digest(self):
        self.event["source"] = "voice_fixture"
        self.rec["clip"] = "demo"
        self.save()
        manifest = self.base / "fixtures.json"
        entry = {"sha256": self.rec["sha256"], "text": "final"}
        with patch.object(audio, "CLIPS", self.base):
            manifest.write_text(json.dumps({"demo": entry}))
            self.assertEqual(audio.replay(self.root)["samples"], 12)
            entry["sha256"] = "0" * 64
            manifest.write_text(json.dumps({"demo": entry}))
            self.fails("original fixture")

    def test_meta_strict_types_and_model_inventory(self):
        self.log["recognizer"]["ready"] = 1
        self.fails("recognizer metadata")
        self.log["recognizer"].update(ready=True, files={"encoder": "changed"})
        self.fails("recognizer metadata")
        self.assertTrue(self.asr.closed)
        self.assertFalse(self.asr.packets)

    def test_partial_mismatch_even_when_final_matches(self):
        self.rec["parts"][1]["text"] = "altered"
        self.fails("partial")
        self.assertTrue(self.asr.closed)

    def test_extra_partial(self):
        self.rec["parts"].append({"at": 6000001, "text": "unexpected"})
        self.fails("extra partial")

    def test_missing_partial(self):
        self.rec["parts"].pop()
        self.fails("partial")

    def test_forged_final_and_matching_request(self):
        self.event["text"] = self.rec["text"] = "altered"
        self.fails("final transcript")
        self.assertEqual(self.asr.packets[-1], b"")

    def test_event_attribution_order_and_count(self):
        self.event["text"] = "altered"
        self.fails("request transcript")
        self.event.update(text="final", version=2)
        self.fails("request order")
        self.event.update(version=1, queued=7000001)
        self.fails("request clock")
        self.event.update(queued=7000000)
        self.events.append(dict(self.event, version=2))
        self.fails("request count")
        self.events.pop()
        self.event["source"] = "browser"
        self.fails("no speech requests")

    def test_packet_sizes_and_coverage(self):
        for n, error in (
            (True, "samples"),
            (0, "samples"),
            (16001, "samples"),
            (13, "overflow"),
            (2, "incomplete"),
        ):
            with self.subTest(n=n):
                self.asr.packets.clear()
                self.rec["chunks"][-1]["samples"] = n
                self.fails(error)

    def test_packet_and_partial_clocks(self):
        self.rec["chunks"][1]["at"] = 0
        self.fails("chunk clock")
        self.asr.packets.clear()
        self.rec["chunks"][1]["at"] = 2000000
        self.rec["parts"][0]["at"] = 0
        self.fails("partial clock")

    def test_both_digests_checked_before_decoding(self):
        self.wav.write_bytes(self.wav.read_bytes()[:-1] + b"\x01")
        self.fails("WAV digest")
        self.rec["sha256"] = sha256(self.wav.read_bytes()).hexdigest()
        self.fails("PCM digest")
        self.assertFalse(self.asr.packets)

    def test_file_field_is_never_used_as_a_path(self):
        self.rec["file"] = "../private.wav"
        self.fails("WAV name")
        self.assertFalse(self.asr.packets)

    def test_no_symlink_following(self):
        for node in (
            self.wav,
            self.folder,
            self.root / "speech.json",
            self.root / "events.jsonl",
            self.root,
        ):
            with self.subTest(node=node.name):
                saved = self.base / "saved"
                node.rename(saved)
                node.symlink_to(saved)
                try:
                    with self.assertRaises(OSError):
                        audio.replay(self.root)
                finally:
                    node.unlink()
                    saved.rename(node)

    def test_cli_continues_and_never_echoes_input_or_paths(self):
        (self.root / "config.json").write_text("invalid entry")
        (self.root / "source.tar.gz").write_bytes(b"untrusted")
        bad = self.base / "private-failure"
        bad.mkdir()
        (bad / "speech").mkdir()
        (bad / "speech.json").write_bytes(b'{"private":0,"private":1}')
        output = io.StringIO()
        with redirect_stdout(output):
            code = audio.main([str(bad), str(self.root)])
        self.assertEqual(code, 1)
        result = json.loads(output.getvalue())
        self.assertFalse(result["ok"])
        self.assertEqual(result["episodes"][0]["error"], "duplicate key")
        self.assertTrue(result["episodes"][1]["ok"])
        for secret in ("private", str(self.base), "final", "digest"):
            self.assertNotIn(secret, output.getvalue())


if __name__ == "__main__":
    unittest.main()
