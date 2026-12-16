"""CPU-only speech ingestion and evidence checks, without a recognizer process."""

import hashlib
import json
import tempfile
import threading
import time
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from streamrua.actions import speech
from streamrua.actions.speech_audit import validate_speech


def digest(data):
    return hashlib.sha256(data).hexdigest()


def metadata():
    names = ("encoder.int8.onnx", "joiner.int8.onnx", "decoder.onnx", "tokens.txt")
    return {
        "ready": True,
        "rate": 16000,
        "provider": "cpu",
        "decoding": "greedy_search",
        "model": "fake",
        "sherpa": "test",
        "files": {k: digest(k.encode()) for k in names},
    }


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class TemporaryEpisode(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class SpeechTests(TemporaryEpisode):
    def setUp(self):
        super().setUp()
        self.session = SimpleNamespace(
            log=SimpleNamespace(root=self.root),
            version=0,
            locked=False,
            opts=SimpleNamespace(scene="libero", seed=0, case="live"),
        )
        self.asr = Mock(meta=metadata())
        self.asr.accept.side_effect = lambda data: "换" if data else "换成牛奶"
        with patch.object(speech, "Recognizer", return_value=self.asr):
            self.voice = speech.Speech(self.session)
        self.addCleanup(self.close)

    def close(self):
        if not self.asr.close.called:
            self.voice.close()
        self.asr.close.assert_called_once_with()
        self.assertFalse(self.voice.worker.is_alive())
        if self.voice.sender:
            self.assertFalse(self.voice.sender.is_alive())

    def result(self):
        # Match the controller's poll loop. Only events order the racing operations.
        deadline = time.monotonic() + 5
        while self.voice.listening:
            value = self.voice.poll()
            if not self.voice.listening:
                return value
            self.assertLess(time.monotonic(), deadline, "ASR did not drain")
            time.sleep(0.001)
        self.fail("Missing active recording")

    def block_on(self, packet):
        entered, resume = threading.Event(), threading.Event()
        self.addCleanup(resume.set)
        reply = self.asr.accept.side_effect

        def accept(data):
            if data == packet:
                entered.set()
                if not resume.wait(5):
                    raise TimeoutError("Test did not release fake recognizer")
            return reply(data)

        self.asr.accept.side_effect = accept
        return entered, resume

    def test_two_simultaneous_starts_have_one_owner(self):
        gate = threading.Barrier(2, timeout=5)

        def start(uid):
            gate.wait()
            try:
                self.voice.start(uid, 0)
            except ValueError:
                return None
            return uid

        with ThreadPoolExecutor(max_workers=2) as pool:
            winners = list(filter(None, pool.map(start, ["one", "two"])))
        self.assertEqual(len(winners), 1)
        self.voice.cancel(winners[0])
        self.assertIsNone(self.result())

    def test_final_is_the_only_commit_and_late_cancel_cannot_retract_it(self):
        v = self.voice
        entered, resume = self.block_on(b"")
        v.start("a", 0)
        v.feed("a", 0, b"12")
        v.feed("a", 1, b"34")
        v.feed("a", 2, b"")
        self.assertTrue(entered.wait(5))
        self.assertEqual(v.subtitle, "换")
        self.assertIsNone(v.poll())
        self.assertFalse(v.records)
        v.cancel("a")
        with self.assertRaises(ValueError):
            v.feed("a", 2, b"")
        with self.assertRaises(ValueError):
            v.start("b", 0)
        resume.set()
        text, queued = self.result()
        self.assertEqual((text, v.subtitle), ("换成牛奶", "换成牛奶"))
        self.assertIsNone(v.poll())
        self.close()
        (rec,) = read(self.root / "speech.json")["utterances"]
        self.assertEqual([p["text"] for p in rec["parts"]], ["换"])
        self.assertEqual(rec["final"], queued)
        self.assertNotIn("uid", rec)
        self.assertEqual(speech.read_pcm(self.root / rec["file"]), b"1234")
        req = {
            1: {
                "source": "microphone",
                "text": text,
                "queued": queued,
                "received": queued,
            }
        }
        validate_speech(self.root, {"case": "live"}, req)

    def test_cancel_in_flight_drains_once_then_allows_new_recording(self):
        v = self.voice
        entered, resume = self.block_on(b"12")
        v.start("a", 0)
        v.feed("a", 0, b"12")
        self.assertTrue(entered.wait(5))
        v.cancel("a")
        v.cancel("a")
        with self.assertRaises(ValueError):
            v.feed("a", 1, b"34")
        with self.assertRaises(ValueError):
            v.start("b", 0)
        resume.set()
        self.assertIsNone(self.result())
        self.assertEqual(v.subtitle, "")
        self.assertFalse(v.records)
        v.start("b", 0)
        v.cancel("a")
        v.feed("b", 0, b"56")
        v.feed("b", 1, b"")
        self.assertEqual(self.result()[0], "换成牛奶")
        self.assertEqual(
            [c.args[0] for c in self.asr.accept.call_args_list],
            [b"12", b"", b"56", b""],
        )
        self.close()
        self.assertEqual(speech.read_pcm(self.root / "speech/01.wav"), b"56")

    def test_obsolete_or_locked_during_final_decode_is_discarded(self):
        for field in ("version", "locked"):
            with self.subTest(field=field):
                entered, resume = self.block_on(b"")
                self.voice.start("a", 0)
                self.voice.feed("a", 0, b"12")
                self.voice.feed("a", 1, b"")
                self.assertTrue(entered.wait(5))
                setattr(self.session, field, 1 if field == "version" else True)
                resume.set()
                self.assertIsNone(self.result())
                self.assertFalse(self.voice.records)
                self.assertEqual(self.voice.subtitle, "")
                self.session.version, self.session.locked = 0, False

    def test_timeout_flushes_without_committing(self):
        with patch.object(speech, "now", return_value=10) as clock:
            self.voice.start("a", 0)
            self.voice.feed("a", 0, b"12")
            clock.return_value += 33_000_000_000
            self.assertIsNone(self.result())
        self.assertFalse(self.voice.records)
        self.assertEqual(self.asr.accept.call_args.args, (b"",))

    def test_invalid_packets_do_not_consume_an_index(self):
        v = self.voice
        for uid, version in [("", 0), ("a", None), ("a", False), ("a", 0.0), ("a", 1)]:
            with self.subTest(uid=uid, version=version), self.assertRaises(ValueError):
                v.start(uid, version)
        self.session.locked = True
        with self.assertRaises(ValueError):
            v.start("a", 0)
        self.session.locked = False
        with self.assertRaises(ValueError):
            v.feed("a", 0, b"12")
        v.start("a", 0)
        for uid, index, packet in [
            ("b", 0, b"12"),
            ("a", False, b"12"),
            ("a", -1, b"12"),
            ("a", 1, b""),
            ("a", 0, b"x"),
            ("a", 0, "12"),
            ("a", 0, bytearray(2)),
            ("a", 0, bytes(32002)),
        ]:
            with (
                self.subTest(uid=uid, index=index, size=len(packet)),
                self.assertRaises(ValueError),
            ):
                v.feed(uid, index, packet)
        v.feed("a", 0, b"12")
        with self.assertRaises(ValueError):
            v.feed("a", 0, b"12")
        v.feed("a", 1, b"")
        self.assertEqual(self.result()[0], "换成牛奶")
        self.assertEqual(self.asr.accept.call_count, 2)

    def test_thirty_second_limit_allows_terminal_packet(self):
        self.voice.start("a", 0)
        for i in range(30):
            self.voice.feed("a", i, bytes(32000))
        with self.assertRaises(ValueError):
            self.voice.feed("a", 30, b"12")
        self.voice.feed("a", 30, b"")
        self.assertIsNotNone(self.result())

    def test_empty_microphone_is_ignored_empty_fixture_fails(self):
        v = self.voice
        v.start("a", 0)
        v.feed("a", 0, b"")
        self.assertIsNone(self.result())
        self.asr.accept.side_effect = lambda data: ""
        for clip in (None, "milk"):
            v.start("b", 0, clip=clip)
            v.feed("b", 0, b"12")
            v.feed("b", 1, b"")
            if clip:
                with self.assertRaisesRegex(RuntimeError, "Empty voice"):
                    self.result()
            else:
                self.assertIsNone(self.result())
        self.assertFalse(v.records)

    def test_recognizer_failure_reaches_controller(self):
        error = BrokenPipeError("offline test")
        self.asr.accept.side_effect = error
        self.voice.start("a", 0)
        self.voice.feed("a", 0, b"12")
        with self.assertRaises(RuntimeError) as raised:
            self.result()
        self.assertIs(raised.exception.__cause__, error)
        self.assertFalse(self.voice.records)

    def test_queue_backpressure_does_not_advance_sequence(self):
        v = self.voice
        drained = threading.Event()

        def accept(data):
            if data == b"zz":
                drained.set()
            return "" if data else "完成"

        self.asr.accept.side_effect = accept
        entered, resume = self.block_on(b"aa")
        v.start("a", 0)
        v.feed("a", 0, b"aa")
        self.assertTrue(entered.wait(5))
        limit = v.chunks.maxsize
        for i in range(1, limit + 1):
            v.feed("a", i, b"zz" if i == limit else b"bb")
        with self.assertRaisesRegex(RuntimeError, "queue"):
            v.feed("a", limit + 1, b"cc")
        resume.set()
        self.assertTrue(drained.wait(5))
        v.feed("a", limit + 1, b"dd")
        v.feed("a", limit + 2, b"")
        self.assertEqual(self.result()[0], "完成")
        self.assertEqual(v.records[0]["raw"], b"aa" + b"bb" * (limit - 1) + b"zzdd")

    def test_real_fixture_recall_sequences_pcm_and_final_requests(self):
        v = self.voice
        self.session.opts.case = "recall"
        clock = 1_000_000_000
        requests = {}

        def advance(delay):
            nonlocal clock
            clock += round(delay * 1e9)
            return v.stopped.is_set()

        # Only advance the playback clock. The sender and recognizer worker run normally.
        sequence = [("A", "juice"), ("B", "milk"), ("A", "juice-again")]
        manifest = read(speech.CLIPS / "fixtures.json")
        with (
            patch.object(speech, "now", lambda: clock),
            patch.object(v.stopped, "wait", advance),
        ):
            for version, (label, clip) in enumerate(sequence, 1):
                raw = speech.read_pcm(speech.CLIPS / (clip + ".wav"))
                packets = [raw[i : i + 3200] for i in range(0, len(raw), 3200)]
                self.asr.accept.reset_mock()
                self.asr.accept.side_effect = ["..."] * len(packets) + [
                    manifest[clip]["text"]
                ]
                start = clock
                v.play(label)
                v.sender.join(5)
                self.assertFalse(v.sender.is_alive())
                text, queued = self.result()
                self.assertEqual(queued - start, len(raw) * 1_000_000_000 // 32000)
                self.assertEqual(
                    [c.args[0] for c in self.asr.accept.call_args_list], packets + [b""]
                )
                requests[version] = {
                    "source": "voice_fixture",
                    "expected": label,
                    "text": text,
                    "queued": queued,
                    "received": clock,
                }
                self.session.version = version
        self.close()
        validate_speech(self.root, vars(self.session.opts), requests)

    def fill_queue(self):
        v = self.voice
        entered, resume = self.block_on(b"aa")
        v.start("old", 0)
        v.feed("old", 0, b"aa")
        self.assertTrue(entered.wait(5))
        for i in range(1, v.chunks.maxsize + 1):
            v.feed("old", i, b"bb")
        with self.assertRaises(RuntimeError):
            v.feed("old", v.chunks.maxsize + 1, b"")
        return resume

    def test_cancel_full_queue_resets_once_and_recovers(self):
        v = self.voice
        resume = self.fill_queue()
        v.cancel("old")
        v.cancel("old")
        with self.assertRaises(ValueError):
            v.start("new", 0)
        resume.set()
        self.assertIsNone(self.result())
        self.assertFalse(v.records)
        self.assertEqual(v.subtitle, "")
        v.start("new", 0)
        v.feed("new", 0, b"cc")
        v.feed("new", 1, b"")
        self.assertEqual(self.result()[0], "换成牛奶")
        self.assertEqual(
            [c.args[0] for c in self.asr.accept.call_args_list],
            [b"aa", b"", b"cc", b""],
        )
        self.assertEqual(v.records[0]["raw"], b"cc")

    def test_close_full_queue_rejects_in_flight_and_late_packets(self):
        v = self.voice
        resume = self.fill_queue()
        with ThreadPoolExecutor(max_workers=1) as pool:
            done = pool.submit(v.close)
            try:
                self.assertTrue(v.stopped.wait(5))
                with self.assertRaises(ValueError):
                    v.feed("old", v.chunks.maxsize + 1, b"")
                v.cancel("old")
            finally:
                resume.set()
            done.result(timeout=5)
        self.assertFalse(v.listening)
        self.assertEqual(v.subtitle, "")
        self.assertIsNone(v.poll())
        self.assertFalse(read(self.root / "speech.json")["utterances"])

    def test_close_rejects_old_owner_and_is_idempotent(self):
        v = self.voice
        v.start("old", 0)
        v.close()
        for packet in (b"12", b""):
            with self.assertRaises(ValueError):
                v.feed("old", 0, packet)
        v.cancel("old")
        with self.assertRaises(ValueError):
            v.start("new", 0)
        v.close()
        self.assertFalse(v.listening)
        self.assertIsNone(v.poll())

    def test_invalid_owner_and_packet_types_cannot_change_recording(self):
        v = self.voice
        impostor = Mock()
        impostor.__eq__ = Mock(return_value=True)
        impostor.__ne__ = Mock(return_value=False)
        invalid = (None, 1, True, b"old", ["old"], impostor, "", " ", "old\n")
        for uid in invalid:
            with self.subTest(uid=uid), self.assertRaises(ValueError):
                v.start(uid, 0)
        v.start("old", 0)
        for uid in invalid:
            v.cancel(uid)
            with self.subTest(uid=uid), self.assertRaises(ValueError):
                v.feed(uid, 0, b"aa")
        for bad in (None, False, 0, object(), memoryview(b"12")):
            with self.subTest(packet=bad), self.assertRaises(ValueError):
                v.feed("old", 0, bad)
        v.feed("old", 0, b"12")
        v.feed("old", 1, b"")
        self.assertIsNotNone(self.result())
        self.assertEqual(v.records[0]["raw"], b"12")

    def test_racing_duplicate_packets_and_final_have_one_winner(self):
        v = self.voice
        v.start("old", 0)
        gate = threading.Barrier(2, timeout=5)

        def submit(packet):
            gate.wait()
            try:
                v.feed("old", int(not packet), packet)
            except ValueError:
                return None
            return packet

        with ThreadPoolExecutor(max_workers=2) as pool:
            accepted = [p for p in pool.map(submit, [b"12", b"34"]) if p]
            self.assertEqual(len(accepted), 1)
            self.assertCountEqual(pool.map(submit, [b"", b""]), [b"", None])
        self.assertIsNotNone(self.result())
        self.assertIsNone(v.poll())
        self.assertEqual(v.records[0]["raw"], accepted[0])
        self.assertEqual(self.asr.accept.call_count, 2)

    def test_non_string_asr_never_commits_and_next_recording_can_start(self):
        v = self.voice
        for bad_partial in (False, True):
            with self.subTest(partial=bad_partial):
                self.asr.accept.side_effect = (
                    [123, "不应提交"] if bad_partial else ["换", {"text": "不应提交"}]
                )
                v.start("bad", 0)
                v.feed("bad", 0, b"aa")
                if not bad_partial:
                    v.feed("bad", 1, b"")
                with self.assertRaises(RuntimeError):
                    self.result()
                self.assertFalse(v.listening)
                self.assertEqual(v.subtitle, "")
                self.assertFalse(v.records)
        self.asr.accept.side_effect = ["换", "换成牛奶"]
        v.start("good", 0)
        v.feed("good", 0, b"bb")
        v.feed("good", 1, b"")
        self.assertEqual(self.result()[0], "换成牛奶")
        self.assertEqual(v.records[0]["raw"], b"bb")

    def test_failed_worker_rejects_more_input_and_preserves_cause(self):
        v = self.voice
        failure = BrokenPipeError("recognizer stopped")
        self.asr.accept.side_effect = failure
        v.start("old", 0)
        v.feed("old", 0, b"12")
        v.worker.join(timeout=5)
        self.assertFalse(v.worker.is_alive())
        with self.assertRaises(ValueError):
            v.feed("old", 1, b"")
        with self.assertRaises(RuntimeError) as error:
            v.poll()
        self.assertIs(error.exception.__cause__, failure)
        self.assertFalse(v.listening)
        with self.assertRaises(ValueError):
            v.start("new", 0)
        self.assertFalse(v.records)

    def test_cancelled_fixture_sender_cannot_feed_reused_uid(self):
        v = self.voice
        ready, release = threading.Event(), threading.Event()

        def wait(delay):
            ready.set()
            if not release.wait(5):
                raise TimeoutError("Sender not released")
            return False

        with patch.object(v.stopped, "wait", wait):
            v.play("A")
            try:
                self.assertTrue(ready.wait(5))
                v.cancel("fixture-1")
                with self.assertRaisesRegex(RuntimeError, "Empty voice"):
                    self.result()
                v.start("fixture-1", 0)
            finally:
                release.set()
                v.sender.join(timeout=5)
        self.assertFalse(v.sender.is_alive())
        v.feed("fixture-1", 0, b"12")
        v.feed("fixture-1", 1, b"")
        self.assertIsNotNone(self.result())
        self.assertEqual(v.records[0]["raw"], b"12")

    def test_cancelled_in_flight_partial_never_reaches_subtitles(self):
        v = self.voice
        entered, resume = self.block_on(b"12")
        final, finish = self.block_on(b"")
        v.start("old", 0)
        v.feed("old", 0, b"12")
        self.assertTrue(entered.wait(5))
        v.cancel("old")
        resume.set()
        self.assertTrue(final.wait(5))
        self.assertEqual(v.subtitle, "")
        finish.set()
        self.assertIsNone(self.result())
        self.assertFalse(v.records)


class FixtureTests(TemporaryEpisode):
    def test_manifest_and_scene_selection(self):
        manifest = read(speech.CLIPS / "fixtures.json")
        for scene, labels, version, clips in (
            ("libero", "AB", 1, ("juice", "milk-first")),
            ("libero", "AB", 2, ("juice-edit", "milk")),
            ("robotwin", "AB", 1, ("green", "red")),
            ("robodojo", "AB", 1, ("bottle", "car")),
        ):
            for seed, expected in [(0, clips), (1, clips[::-1])]:
                cfg = {"scene": scene, "case": "switch", "seed": seed}
                for label, name in zip(labels, expected):
                    with self.subTest(
                        scene=scene, label=label, seed=seed, version=version
                    ):
                        self.assertEqual(speech.fixture(cfg, label, version), name)
                        path = speech.CLIPS / (name + ".wav")
                        self.assertEqual(
                            digest(path.read_bytes()), manifest[name]["sha256"]
                        )
                        self.assertTrue(manifest[name]["text"])
                        self.assertGreater(len(speech.read_pcm(path)), 0)
        cfg = {"scene": "robodojo", "case": "switch", "seed": 1, "backend": "isaac"}
        self.assertEqual(speech.fixture(cfg, "A", 1), "bottle")
        self.assertEqual(speech.fixture(cfg, "B", 2), "car")

    def test_read_pcm_rejects_invalid_or_truncated_wav(self):
        path = self.root / "bad.wav"
        for channels, width, rate, frames in (
            (2, 2, 16000, 4),
            (1, 1, 16000, 4),
            (1, 2, 8000, 4),
            (1, 2, 16000, 0),
            (1, 2, 16000, 480001),
        ):
            with self.subTest(params=(channels, width, rate, frames)):
                with wave.open(str(path), "wb") as wav:
                    wav.setparams((channels, width, rate, 0, "NONE", "NONE"))
                    wav.writeframes(bytes(channels * width * frames))
                with self.assertRaises(ValueError):
                    speech.read_pcm(path)
        path.write_bytes((speech.CLIPS / "milk.wav").read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            speech.read_pcm(path)


class SpeechAuditTests(TemporaryEpisode):
    """Build a ledger independently of Speech.close, using copies of real PCM."""

    def setUp(self):
        super().setUp()
        (self.root / "speech").mkdir()
        self.cfg = {"scene": "libero", "seed": 0, "case": "switch"}
        self.requests = {}
        self.ledger = {"schema": 1, "recognizer": metadata(), "utterances": []}
        start = 1_000_000_000
        for version, label, clip, text in (
            (1, "A", "juice", "把橙汁放进篮子里"),
            (2, "B", "milk", "换成牛奶"),
        ):
            file = f"speech/{version:02d}.wav"
            wav = (speech.CLIPS / (clip + ".wav")).read_bytes()
            (self.root / file).write_bytes(wav)
            with wave.open(str(self.root / file), "rb") as f:
                frames = f.getnframes()
                pcm = f.readframes(frames)
            split = start + 1_000_000_000
            end = start + frames * 1_000_000_000 // 16000
            final = end + 10_000_000
            self.ledger["utterances"].append(
                {
                    "version": version,
                    "text": text,
                    "clip": clip,
                    "file": file,
                    "sha256": digest(wav),
                    "pcm_sha256": digest(pcm),
                    "start": start,
                    "end": end,
                    "final": final,
                    "chunks": [
                        {"at": split, "samples": 16000},
                        {"at": end, "samples": frames - 16000},
                    ],
                    "parts": [
                        {"at": split, "text": text[:1]},
                        {"at": end, "text": text[:2]},
                    ],
                }
            )
            self.requests[version] = {
                "source": "voice_fixture",
                "expected": label,
                "text": text,
                "queued": final,
                "received": final + 1000,
            }
            start = final + 2000
        self.validate()

    def validate(self):
        (self.root / "speech.json").write_text(
            json.dumps(self.ledger), encoding="utf-8"
        )
        validate_speech(self.root, self.cfg, self.requests)

    def reject_changes(self, obj, changes):
        for key, bad in changes:
            with self.subTest(field=key, replacement=bad):
                original = obj[key]
                obj[key] = bad
                try:
                    with self.assertRaises(ValueError):
                        self.validate()
                finally:
                    obj[key] = original

    def test_model_metadata_inventory_and_missing_utterances(self):
        records = self.ledger["utterances"]
        self.reject_changes(
            self.ledger,
            [
                ("schema", 2),
                ("utterances", records[:1]),
                ("utterances", records[::-1]),
            ],
        )
        meta = self.ledger["recognizer"]
        self.reject_changes(
            meta,
            [
                ("ready", 1),
                ("rate", 8000),
                ("provider", "gpu"),
                ("decoding", "beam"),
                ("model", ""),
                ("sherpa", None),
                ("files", {}),
            ],
        )
        self.reject_changes(meta["files"], [("tokens.txt", "g" * 64)])

    def test_attribution_and_final_ownership(self):
        rec = self.ledger["utterances"][0]
        self.reject_changes(
            rec,
            [
                ("file", "speech/02.wav"),
                ("clip", "milk"),
                ("version", 2),
                ("text", "改成橙汁"),
                ("sha256", "0" * 64),
                ("pcm_sha256", "0" * 64),
            ],
        )
        req = self.requests[1]
        self.reject_changes(
            req,
            [
                ("source", "microphone"),
                ("source", "text"),
                ("expected", "B"),
                ("queued", rec["final"] + 1),
                ("received", rec["final"] - 1),
            ],
        )
        # Even coordinated edits of the request and ledger must match the fixture.
        req["text"] = rec["text"] = "换成牛奶"
        with self.assertRaisesRegex(ValueError, "fixture"):
            self.validate()

    def test_clocks_sample_counts_and_partials(self):
        first, second = self.ledger["utterances"]
        self.reject_changes(second, [("start", first["final"] - 1)])
        self.reject_changes(
            first,
            [
                ("start", True),
                ("end", first["final"] + 1),
                ("final", first["end"] - 1),
                ("chunks", first["chunks"][:1]),
                ("parts", first["parts"][::-1]),
            ],
        )
        c1, c2 = first["chunks"]
        self.reject_changes(
            c1,
            [
                ("samples", True),
                ("samples", 0),
                ("samples", 16001),
                ("at", c1["at"] - 1),
                ("at", first["end"] + 1),
            ],
        )
        self.reject_changes(c2, [("samples", c2["samples"] - 1), ("at", c2["at"] - 1)])
        self.reject_changes(
            first["parts"][0],
            [
                ("at", first["start"] - 1),
                ("at", first["final"] + 1),
                ("text", ""),
                ("text", 42),
            ],
        )

    def test_rehashed_replacement_audio_still_fails_fixture_comparison(self):
        rec = self.ledger["utterances"][0]
        path = self.root / rec["file"]
        wav = bytearray(path.read_bytes())
        wav[-1] ^= 1
        path.write_bytes(wav)
        rec["sha256"] = digest(wav)
        rec["pcm_sha256"] = digest(speech.read_pcm(path))
        with self.assertRaisesRegex(ValueError, "fixture"):
            self.validate()

    def test_exact_versions_and_cancelled_utterances(self):
        first = self.ledger["utterances"][0]
        self.reject_changes(first, [("version", True), ("version", 1.0)])
        for obj in (first, self.requests[1]):
            obj["cancelled"] = True
            with self.assertRaises(ValueError):
                self.validate()
            del obj["cancelled"]
        self.requests[1]["version"] = 1
        self.reject_changes(self.requests[1], [("version", True), ("version", 2)])
        self.requests = {True: self.requests[1], 2: self.requests[2]}
        with self.assertRaises(ValueError):
            self.validate()

    def test_partial_requires_audio_but_may_arrive_after_end(self):
        first = self.ledger["utterances"][0]
        self.reject_changes(first["parts"][0], [("at", first["chunks"][0]["at"] - 1)])
        first["parts"][-1]["at"] = first["final"]
        self.validate()

    def test_live_non_string_final_cannot_match_even_with_edited_request(self):
        self.cfg["case"] = "live"
        for v, rec in enumerate(self.ledger["utterances"], 1):
            self.requests[v]["source"] = "microphone"
            rec["clip"] = None
        self.validate()
        self.requests[1]["text"] = self.ledger["utterances"][0]["text"] = ["fake"]
        with self.assertRaises(ValueError):
            self.validate()

    def test_symlink_to_identical_audio_is_rejected(self):
        path = self.root / "speech/01.wav"
        other = path.rename(self.root / "copy.wav")
        path.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "WAV"):
            self.validate()

    def test_live_may_mix_text_and_microphone_but_cannot_claim_a_clip(self):
        self.cfg["case"] = "live"
        self.requests[1]["source"] = "text"
        self.requests[2]["source"] = "microphone"
        rec = self.ledger["utterances"].pop()
        self.ledger["utterances"] = [rec]
        rec["clip"] = None
        self.validate()
        self.reject_changes(rec, [("clip", "milk"), ("version", 1)])
        self.reject_changes(self.requests[2], [("source", "voice_fixture")])


if __name__ == "__main__":
    unittest.main()
