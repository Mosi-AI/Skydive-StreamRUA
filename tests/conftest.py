"""CPU fixtures. Fake jobs exercise ordering only. Real recordings have separate checks."""

import copy
from concurrent.futures import Future

import pytest
from streamrua.evidence import Frame, now
from streamrua.motion import Intent, Motion
from streamrua.physics import JUICE
from streamrua.runtime import Gate
from tools.traces import TRACE_DIR, load


class Events:
    def __init__(self):
        self.data = []

    def event(self, event, **fields):
        row = dict(event=event, at_ns=now(), **fields)
        self.data.append(row)
        return row


class Outbox:
    def __init__(self):
        self.offers = []

    def offer(self, j):
        self.offers.append(j)

    def cancel_pending(self):
        pass


@pytest.fixture(scope="session")
def record():
    return load("D01", TRACE_DIR)


@pytest.fixture
def gate(record):
    # This fixture does not run inference. Tests with arm programs install an
    # Arm explicitly, and the historical tool-only tests use the old driver.
    g = Gate(Events(), "event-1", policy="tools")
    row = copy.deepcopy(record["steps"][45])
    row["end_ns"] = now()
    g.motion = Motion(record["steps"][12])
    g.motion.apply(Intent("pick_place", JUICE, "basket"), row, 1)
    g.frame = Frame(row, copy.deepcopy(record["snapshot_boxes"]["45"]), Future())
    g.ready = True
    g.requested = 1
    g.task_text = "把橙汁放进篮子里。"
    g.dispatcher = Outbox()
    return g


@pytest.fixture
def decision():
    def make(j, choice="1", margin=3.5):
        j.returned_ns = now()
        j.reply = dict(
            tools={"1": "pick 1", "2": "pick 2", "0": "ask"},
            selected=choice if margin >= 1.5 else "0",
            logits={t: margin if t == choice else 0 for t in ("1", "2", "0")},
        )
        return j

    return make
