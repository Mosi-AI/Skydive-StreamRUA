"""Offline synthetic probe records only. No policy requests, simulator or physics results."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from streamrua.bench.audit import read
from streamrua.bench.protocol import prompt
from streamrua.bench.recorder import hashes, hashfile, save
from streamrua.bench.robodojo import probe_audit
from streamrua.bench.robodojo.isaac import REQUEST, NativePickup, annotate
from streamrua.bench.robodojo.probe_audit import verify_probe

INFO = {"labels": ["A", "B"], "commands": ["APPROACH {id}", "GRASP {id}", "LIFT {id}"]}


def stream(seq, label):
    # A valid split inside an action, with END completed by finish.
    start = seq * 100
    common = {"id": seq}
    turn = {
        "thread": f"thread-{seq}",
        "id": f"turn-{seq}",
        "status": "completed",
        "deltas": 2,
    }
    return [
        dict(**common, event="begin", at=start, received=start + 1),
        dict(
            **common,
            event="delta",
            text=f"APPROACH {label}\nGR",
            at=start + 2,
            received=start + 5,
        ),
        dict(
            **common,
            event="delta",
            text=f"ASP {label}\nLIFT {label}\nEND",
            at=start + 3,
            received=start + 6,
        ),
        dict(
            **common,
            event="finish",
            cancelled=False,
            turn=turn,
            at=start + 7,
            received=start + 8,
        ),
    ]


def fixture(folder, *, reversed_labels=False, camera=NativePickup.original_prompt):
    folder.mkdir()
    raw = Image.new("RGB", (640, 480), "#415060")
    raw.save(folder / "initial.png")
    rgb = hashlib.sha256(raw.tobytes()).hexdigest()
    meta = {"provider": "codex", "model": "fixture"}
    common = dict(**meta, source="source", physics_episode=False, benchmark_score=False)
    save(folder / "model.json", dict(**meta, server_model="fixture"))
    save(folder / "config.json", dict(**common, kind="frozen_image_probe", raw_rgb=rgb))
    env = SimpleNamespace(prompt=camera, info=INFO)
    results = []
    for seq, label in enumerate("BABA" if reversed_labels else "ABAB", 1):
        cell = folder / f"q{seq:02d}"
        cell.mkdir()
        kind = "shampoo" if seq <= 2 else "car"
        swap = seq in (2, 3)
        labels = {"A": "shampoo", "B": "car"}
        if reversed_labels != swap:
            labels = {"A": "car", "B": "shampoo"}
        image = cell / "input.png"
        annotate(raw, labels).save(image)
        question = prompt(env, [{"text": REQUEST[kind], "started": []}])
        save(cell / "input.json", {"prompt": question, "image_sha256": hashfile(image)})
        save(cell / "events.json", stream(seq, label))
        results.append(
            {
                "seq": seq,
                "object": kind,
                "swap_labels": swap,
                "expected": label,
                "selected": label,
                "matched": True,
            }
        )
    summary = dict(**common, fixed_rgb=rgb, results=results, passed=True, error=None)
    save(folder / "summary.json", summary)
    hashes(folder)
    return summary


class ProbeAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="probe-fixture-")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "probe"
        self.summary = fixture(self.folder)

    def replace(self, relative, data):
        # Deliberately recompute the evidence manifest so the semantic checks are exercised.
        (self.folder / relative).write_text(json.dumps(data), encoding="utf-8")
        (self.folder / "hashes.json").unlink()
        hashes(self.folder)

    def test_reconstructs_both_label_orders_and_prompts_read_only(self):
        other = self.folder.parent / "other"
        expected = fixture(other, reversed_labels=True, camera=NativePickup.prompt)
        with (
            patch.object(
                probe_audit.probe, "Client", side_effect=AssertionError("No model")
            ),
            patch.object(
                NativePickup, "__init__", side_effect=AssertionError("No simulation")
            ),
        ):
            for folder, summary in ((self.folder, self.summary), (other, expected)):
                before = {p: p.stat().st_mtime_ns for p in folder.rglob("*")}
                self.assertEqual(verify_probe(folder), summary)
                self.assertEqual(
                    before, {p: p.stat().st_mtime_ns for p in folder.rglob("*")}
                )

    def test_consistent_wrong_choice_is_a_valid_failed_probe(self):
        self.replace("q01/events.json", stream(1, "B"))
        self.assertRaisesRegex(ValueError, "result changed", verify_probe, self.folder)
        self.summary["passed"] = False
        self.summary["results"][0].update(selected="B", matched=False)
        self.replace("summary.json", self.summary)
        self.assertEqual(verify_probe(self.folder), self.summary)

    def test_manifest_checked_before_replay(self):
        (self.folder / "q04/events.json").write_text("[]")
        self.assertRaisesRegex(ValueError, "digest mismatch", verify_probe, self.folder)

    def test_extra_question_rejected(self):
        (self.folder / "q05").mkdir()
        self.assertRaisesRegex(
            ValueError, "four probe questions", verify_probe, self.folder
        )

    def test_changed_request_or_history_is_rejected(self):
        doc = read(self.folder / "q03/input.json")
        for text in (
            doc["prompt"].replace(REQUEST["car"], REQUEST["shampoo"]),
            "Previous selection B\n" + doc["prompt"],
            doc["prompt"].replace(NativePickup.original_prompt, NativePickup.prompt),
        ):
            self.replace("q03/input.json", dict(doc, prompt=text))
            self.assertRaisesRegex(
                ValueError, "prompt mismatch", verify_probe, self.folder
            )
        self.replace("q03/input.json", dict(doc, expected="A"))
        self.assertRaisesRegex(ValueError, "prompt mismatch", verify_probe, self.folder)

    def test_present_source_must_agree_with_reconstructed_labels(self):
        # Only the source episode verifier is stubbed. These reset files are synthetic.
        source = self.folder.parent / "source"
        (source / "q01").mkdir(parents=True)
        save(source / "config.json", {"scene": "robodojo", "backend": "isaac"})
        save(
            source / "environment.json",
            {"prompt": NativePickup.original_prompt, "info": INFO},
        )
        for name in ("initial.png", "q01/input.png"):
            (source / name).write_bytes((self.folder / name).read_bytes())
        objects = {"A": {"name": "shampoo_0"}, "B": {"name": "car_1"}}
        row = {"rgb": self.summary["fixed_rgb"], "state": {"objects": objects}}
        steps = source / "steps.jsonl"
        steps.write_text(json.dumps(row))
        with patch.object(probe_audit, "verify") as check:
            self.assertEqual(verify_probe(self.folder), self.summary)
            check.assert_called_once_with(source)
            objects["A"], objects["B"] = objects["B"], objects["A"]
            steps.write_text(json.dumps(row))
            self.assertRaisesRegex(
                ValueError, "differs from source", verify_probe, self.folder
            )

    def test_source_symlink_is_rejected(self):
        (self.folder.parent / "source").symlink_to(
            self.folder, target_is_directory=True
        )
        self.assertRaisesRegex(ValueError, "source symlink", verify_probe, self.folder)

    def test_changed_raw_rgb_rejected(self):
        Image.new("RGB", (640, 480)).save(self.folder / "initial.png")
        self.replace("summary.json", self.summary)
        self.assertRaisesRegex(ValueError, "RGB mismatch", verify_probe, self.folder)

    def test_input_hash_and_markers_independently_checked(self):
        doc = read(self.folder / "q02/input.json")
        self.replace("q02/input.json", dict(doc, image_sha256="0" * 64))
        self.assertRaisesRegex(ValueError, "image hash", verify_probe, self.folder)
        # Substitute the unexchanged image and update both hashes.
        image = self.folder / "q02/input.png"
        image.write_bytes((self.folder / "q01/input.png").read_bytes())
        self.replace("q02/input.json", dict(doc, image_sha256=hashfile(image)))
        self.assertRaisesRegex(ValueError, "markers", verify_probe, self.folder)

    def test_recomputed_manifest_cannot_hide_summary_changes(self):
        for field, value in (
            ("expected", "A"),
            ("selected", "A"),
            ("matched", False),
            ("seq", 3),
            ("swap_labels", False),
            ("object", "car"),
        ):
            with self.subTest(field=field):
                results = self.summary["results"].copy()
                results[1] = dict(results[1], **{field: value})
                self.replace("summary.json", dict(self.summary, results=results))
                self.assertRaisesRegex(
                    ValueError, "result changed", verify_probe, self.folder
                )
        for field in ("passed", "benchmark_score", "physics_episode"):
            self.replace(
                "summary.json", dict(self.summary, **{field: int(self.summary[field])})
            )
            self.assertRaisesRegex(
                ValueError, "result changed", verify_probe, self.folder
            )

    def test_event_order_identity_clocks_and_program(self):
        for i, changes in (
            (0, {"event": "delta"}),
            (1, {"event": "begin"}),
            (1, {"id": 3}),
            (1, {"text": ""}),
            (1, {"at": 107}),
            (1, {"received": 101}),
            (2, {"at": 201}),
            (2, {"received": 204}),
            (2, {"text": "ASP A\nLIFT A\nEND"}),
            (2, {"text": "ASP B\nLIFT B\n"}),
            (3, {"event": "fault"}),
            (3, {"cancelled": True}),
            (3, {"text": "END"}),
        ):
            with self.subTest(i=i, changes=changes):
                events = stream(2, "B")
                events[i].update(changes)
                self.replace("q02/events.json", events)
                self.assertRaises(ValueError, verify_probe, self.folder)
        events = stream(2, "B")
        for broken in (events[1:], events[:-1], events + events[-1:]):
            self.replace("q02/events.json", broken)
            self.assertRaises(ValueError, verify_probe, self.folder)

    def test_independent_completed_turns_and_counts(self):
        for changes in (
            {"thread": "thread-1"},
            {"id": "turn-1"},
            {"status": "running"},
            {"deltas": 1},
        ):
            with self.subTest(changes=changes):
                events = stream(2, "B")
                events[-1]["turn"].update(changes)
                self.replace("q02/events.json", events)
                self.assertRaises(ValueError, verify_probe, self.folder)

    def test_local_alias_and_sse_turn_metadata(self):
        cfg = read(self.folder / "config.json")
        for provider in ("hf", "chat", "responses"):
            with self.subTest(provider=provider):
                self.replace("config.json", dict(cfg, provider=provider))
                meta = {"provider": provider, "model": "fixture"}
                if provider == "hf":
                    meta.update(model="resolved-fixture", requested_model="fixture")
                self.replace("model.json", meta)
                summary = dict(self.summary, provider=provider)
                self.replace("summary.json", summary)
                for seq, label in enumerate("ABAB", 1):
                    events = stream(seq, label)
                    turn = {"status": "completed"}
                    if provider != "hf":
                        size = sum(len(e.get("text", "")) for e in events)
                        turn.update(chars=size, http_status=200, deltas=2)
                    events[-1]["turn"] = turn
                    self.replace(f"q{seq:02d}/events.json", events)
                self.assertEqual(verify_probe(self.folder), summary)

    def test_role_source_and_model(self):
        cfg = read(self.folder / "config.json")
        for changes in (
            {"physics_episode": True},
            {"benchmark_score": True},
            {"kind": "episode"},
            {"source": "../source"},
        ):
            self.replace("config.json", dict(cfg, **changes))
            self.assertRaises(ValueError, verify_probe, self.folder)
        self.replace("config.json", cfg)
        meta = read(self.folder / "model.json")
        self.replace("model.json", dict(meta, server_model="other"))
        self.assertRaisesRegex(
            ValueError, "model or provider", verify_probe, self.folder
        )


if __name__ == "__main__":
    unittest.main()
