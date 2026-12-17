"""A cancelled Python suffix is independent of a user's spoken edit."""

import unittest
from copy import deepcopy

from streamrua.v04.libero.evidence import check_rejection_stops


class StopAudit(unittest.TestCase):
    def setUp(self):
        self.config = {
            "return_on_rejection": True,
            "return_errors": True,
            "stream": True,
        }
        self.code = "robot.goto((x, y, z))"
        self.cells = [
            {
                "cell": 1,
                "owner": 2,
                "seq": 4,
                "code": self.code,
                "end": 18,
                "before": 10,
                "after": 10,
                "error": "no speed",
            }
        ]
        self.events = [
            {"kind": "prefix", "seq": 4, "code": self.code},
            {
                "kind": "validation_rejected",
                "index": 3,
                "cell": 1,
                "seq": 4,
                "owner": 2,
                "ns": 16,
            },
            {
                "kind": "rejection_stop",
                "seq": 4,
                "version": 2,
                "index": 3,
                "cell": 1,
                "step": 10,
                "requested_ns": 20,
                "sent_ns": 21,
                "ns": 22,
            },
            {
                "kind": "reply",
                "seq": 4,
                "cancelled": True,
                "cancel_seen_ns": 23,
                "emitted": 24,
                "ns": 29,
            },
            {"kind": "dispatch", "version": 2, "seq": 5, "dispatch": 30},
        ]

    def query(self, seq):
        self.assertEqual(seq, 5)
        return {"messages": [{"role": "user", "content": self.code}]}, self.code

    def check(self, events=None):
        return check_rejection_stops(
            self.config,
            self.events if events is None else events,
            self.cells,
            self.query,
        )

    def test_ack_and_race_are_separate(self):
        self.assertEqual(self.check()["rejection_cancellations"], 1)
        self.events[3].update(cancelled=False, cancel_seen_ns=None)
        self.assertEqual(self.check()["rejection_races"], 1)
        self.assertEqual(self.check()["rejection_cancellations"], 0)

    def test_disallow_missing_cause_early_stop_or_edited_feedback(self):
        for index, key, value in (
            (0, "code", "extra"),
            (1, "index", 4),
            (2, "requested_ns", 17),
            (2, "step", 11),
            (3, "cancel_seen_ns", 6),
            (4, "dispatch", 20),
        ):
            events = deepcopy(self.events)
            events[index][key] = value
            with self.assertRaises(ValueError):
                self.check(events)
        with self.assertRaisesRegex(ValueError, "Unattributed"):
            self.check(self.events[:2] + self.events[3:])
        self.code = "unrelated content"
        with self.assertRaisesRegex(ValueError, "source missing"):
            self.check()

    def test_do_not_credit_a_rejection_as_a_voice_cancel(self):
        with self.assertRaisesRegex(ValueError, "uniquely"):
            self.check(self.events + [{"kind": "cancel", "seq": 4}])
        self.config["return_on_rejection"] = False
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            self.check()
        self.assertFalse(self.check([]))
