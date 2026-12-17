"""Offline clocks and activation fences, using dimensionless protocol tokens."""

import time
from contextlib import closing
from types import SimpleNamespace as NS

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

from streamrua.v05.libero.flow import FlowCamera, FlowSession
from streamrua.v05.libero.forecast import Tracks, compare, recent
from streamrua.v05.libero.live_view import Snapshot
from streamrua.v05.protocol import Action, Lines


def view(step=0, x=0, ns=None):
    return Snapshot(
        step,
        time.monotonic_ns() if ns is None else ns,
        Image.new("RGB", (12, 8)),
        "metric pixels",
        [{"x": x, "y": 0, "dx": 25, "dy": 30, "previous_index": 0 if step else None}],
    )


def test_prediction_uses_observed_motion_and_revokes_anomalies():
    track = Tracks()
    for i in range(4):
        anchor = view(i * 5, x=i * 3)
        track.update(anchor)
    assert track.surfaces[0].vx == 12
    assert compare(anchor, track.surfaces, view(35, 21), (21, 0))["ok"]
    assert not compare(anchor, track.surfaces, view(35, 72), (21, 0))["ok"]
    assert not compare(anchor, track.surfaces, anchor, (21, 0))["ok"]
    assert not recent(anchor, 55, time.monotonic_ns())
    assert not recent(anchor, 16, anchor.ns + 1_000_000_000)


def test_cached_frame_retains_own_time_and_refreshes_encoder(tmp_path):
    with closing(FlowCamera(tmp_path)) as sensor:
        frame = view(0)
        sensor.ingest(frame)
        q = sensor.sense(NS(step=2, proprioception=lambda: "a"))
        z = sensor.sense(NS(step=5, proprioception=lambda: "b"))
        assert q.step == z.step == 0 and q.ns == z.ns == frame.ns
        assert q.ready == z.ready and q.encoders != z.encoders
        sensor.ingest(view(5, x=14))
        b = sensor.sense(NS(step=6, proprioception=lambda: "c"))
        assert b.step == 5 and b.ready == q.ready


class Channel:
    def __init__(self):
        self.sent = []

    def submit(self, **kw):
        from threading import Event

        req = NS(
            **kw,
            seq=len(self.sent) + 2,
            created=time.monotonic_ns(),
            reuse_image=False,
            cancel=Event(),
            ended=False,
            trusted=False,
        )
        self.sent.append(req)
        return req

    def poll(self):
        return ()


def setup(tmp_path, sensor):
    events = []
    out = NS(
        event=lambda name, **kw: events.append((name, kw)), capture=lambda env: None
    )
    arm = NS(
        info={"hz": 20},
        step=3,
        instructions="test",
        parse=int,
        proprioception=lambda: "enc",
        motion=NS(
            robot=NS(level=lambda: 0, grip_goal=0),
            status="segment finished",
            path=range(20),
            index=3,
        ),
        sim=NS(tcp=lambda: np.eye(4)),
    )
    s = FlowSession(tmp_path, "libero", arm, Channel(), NS(), out, sensor)
    sensor.ingest(view())
    s.version = 1
    s.memory.hear(1, "first")
    s.current = NS(seq=1, ended=True, lane=0, trusted=True, picture=sensor.last)
    s.last = Action(1, 1, 0, "1", NS(x=0, y=0, z=0))
    s.parser = Lines(int)
    s.parser.stop = "NEXT"
    s.driving = True
    s.block_tick = 0
    return s, events


def test_lookahead_uses_remaining_time_even_during_first_move(tmp_path):
    with closing(FlowCamera(tmp_path)) as camera:
        s, events = setup(tmp_path, camera)
        s.last.move.grip = 80
        tail = Action(1, 1, 1, "2", NS(x=100, y=0, z=0, grip=80, speed=80))
        s.pending.append(tail)
        assert s._remaining() == pytest.approx(2.3)
        s.env.motion.path = range(210)
        s.collect()
        assert s.current.seq == 1
        s.env.motion.index = 180
        s.collect()
        assert s.current.seq == 2 and s.last.index == 0
        assert s._owner(tail).seq == 1 and s.guard[1] == tail
        assert any(k == "lookahead" and e["queued"] == 1 for k, e in events)
        assert "Queued transit lines: 2" in s.current.prompt


def test_reached_first_waypoint_excludes_older_pixels(tmp_path, monkeypatch):
    from streamrua.v05.session import Session

    with closing(FlowCamera(tmp_path)) as camera:
        s, _ = setup(tmp_path, camera)
        monkeypatch.setattr(Session, "_record", lambda *args: None)
        monkeypatch.setattr(camera, "pump", lambda env: None)
        s.driving = False
        s._record(False, 0, 1)
        s.driving = True
        s.env.step += 1
        s.last = Action(1, 1, 1, "2", s.last.move)
        s.collect()
        assert s.current.seq == 1
        camera.ingest(view(s.env.step))
        s.collect()
        assert s.current.seq == 2 and s.current.picture.step == s.env.step


def test_previous_motion_remains_owner_and_newer_pixels_required(tmp_path):
    with closing(FlowCamera(tmp_path)) as camera:
        s, events = setup(tmp_path, camera)
        s.collect()
        assert s.driving and s.last.seq == 1 and s.current.seq == 2
        assert "Still executing" in s.current.prompt
        assert any(k == "lookahead" for k, _ in events)
        cmd = Action(1, 2, 0, "2", NS(x=0, y=0, z=0))
        s.driving = False
        assert not s._validate(cmd)
        camera.ingest(view(3))
        assert s._validate(cmd)
        assert s.guard is None


def test_unreached_parent_cannot_commit(tmp_path):
    with closing(FlowCamera(tmp_path)) as camera:
        s, events = setup(tmp_path, camera)
        s.collect()
        s.driving = False
        camera.ingest(view(3))
        s.env.motion.status = "torque limit"
        cmd = Action(1, 2, 0, "2", NS(x=0, y=0, z=0))
        s.pending.append(cmd)
        s._start()
        assert s.invalid and not s.pending and s.current.cancel.is_set()
        assert any(k == "arrival" and not e["ok"] for k, e in events)


def test_partial_uses_no_action_channel_and_revised_prefix_is_dropped(tmp_path):
    with closing(FlowCamera(tmp_path)) as camera:
        s, _ = setup(tmp_path, camera)
        s.listening = 2
        s.onset = 11
        s.driving = False
        s.last_partial = "sample words"
        s.collect()
        draft = s.prefill
        assert draft.kind == "anticipate" and draft.lane != s.current.lane
        assert "sample words" in draft.prompt and not s.pending
        s.memory.hear(2, "a correction")
        s.listening = 0
        s.version = 2
        s._request()
        assert draft.cancel.is_set() and s.current.kind == "action"
        assert s.current.previous.seq == 1
        assert (
            "a correction" in s.current.prompt
            and "sample words" not in s.current.prompt
        )
