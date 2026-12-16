"""CPU contract and physical regression tests for streamrua.bench.libero."""

import json
import os
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from math import dist
from time import monotonic_ns

import pytest
from PIL import Image, ImageChops

from streamrua.bench.libero import create
from streamrua.bench.libero.score import Evidence, score
from streamrua.physics import BASKET, HZ, JUICE, MILK, SETTLE


def test_score_needs_measured_lift_release_settling_and_untouched_distractor():
    key = {"A": JUICE, "B": MILK}
    evidence = {name: Evidence([0, 0, 0.07]) for name in key.values()}
    held = evidence[MILK]
    pads = {"grasp": True, "any_gripper": True, "in_basket": False, "on_basket": False}
    released = {
        "grasp": False,
        "any_gripper": False,
        "in_basket": True,
        "on_basket": True,
    }
    row = {
        "eef": [0, 0, 0.27],
        "width": 0.08,
        "libero_success": True,
        "contacts": {JUICE: {"on_table": True}, MILK: released},
    }

    def result():
        return score("B", key, evidence, row)

    # A flying object, a low grasp, and a native success bit cannot earn a lift.
    held.observe([0, 0, 0.32], released, 0.08)
    held.observe([0, 0, 0.14], pads, 0.05)
    assert not result()["passed"] and result()["lifted_steps"] == 0
    for _ in range(5):
        held.observe([0, 0, 0.17], pads, 0.05)
    assert result()["grasp_lift_m"] == pytest.approx(0.10)
    for _ in range(9):
        held.observe([0, 0, 0.08], released, 0.08)
    assert not result()["passed"]
    held.observe([0, 0, 0.08], released, 0.05)
    assert result()["stable_placement_steps"] == 0
    for _ in range(10):
        held.observe([0, 0, 0.08], released, 0.08)
    assert result()["passed"]
    evidence[JUICE].observe([0, 0, 0.07], pads, 0.05)
    assert result()["distractor_failed"] and not result()["passed"]


def finish(env):
    before = env.state()["step"]
    for ticks in range(1, 151):
        done = env.tick()
        assert type(done) is bool
        if done:
            assert env.state()["step"] == before + ticks
            return ticks
    pytest.fail("Action did not terminate")


@pytest.mark.skipif(
    os.getenv("MUJOCO_GL") != "osmesa" or not os.getenv("LIBERO_CONFIG_PATH"),
    reason="Source tools/libero_env.sh for native headless integration tests",
)
@pytest.mark.parametrize(("seed", "after_hold"), [(0, False), (1, True)])
def test_native_handover(monkeypatch, tmp_path, seed, after_hold):
    from libero.libero.envs import OffScreenRenderEnv

    resets = 0
    original = OffScreenRenderEnv.reset

    def counted_reset(self):
        nonlocal resets
        resets += 1
        return original(self)

    monkeypatch.setattr(OffScreenRenderEnv, "reset", counted_reset)
    with closing(create(seed, tmp_path)) as env:
        first = env.state()
        assert resets == 1
        assert first["step"] == 0 and first["sim_step"] == SETTLE
        assert {JUICE, MILK, BASKET} <= set(first["objects"])
        assert env.info["hz"] == HZ and env.info["native"]
        assert env.info["labels"] == ["A", "B"]
        assert env.info["commands"][0] == "APPROACH {id}"
        assert ("milk" in env.instructions["B"]) == (seed == 0)
        assert "milk" not in env.prompt.lower()
        assert not env.score("B")["passed"]
        json.dumps([env.info, env.instructions, first, env.score("A")], allow_nan=False)

        frame = env.frame()
        marked = env.image()
        assert isinstance(frame, Image.Image) and frame.mode == marked.mode == "RGB"
        assert frame.size == marked.size == (640, 480)
        assert sha256(frame.tobytes()).hexdigest() == env.info["camera"]["rgb"]
        diff = ImageChops.difference(frame, marked)
        for x in (12, 560):
            assert diff.crop((x, 330, x + 64, 460)).getbbox()
        assert env.frame().tobytes() == frame.tobytes()

        for bad in ("GRASP A", "APPROACH C", "APPROACH A\nGRASP A", "END"):
            with pytest.raises(ValueError):
                env.start(bad)
        env.hold()
        assert env.state()["step"] == 1
        env.start("APPROACH A")
        for _ in range(25):
            assert not env.tick()
        assert first["distances"]["A"] - env.state()["distances"]["A"] > 0.025
        if after_hold:
            assert 115 <= 25 + finish(env) <= 140
            point = env.state()["setpoint"]
            for _ in range(30):
                env.hold()
            assert env.state()["setpoint"] == point
            assert dist(env.state()["eef"], point) < 0.005

        switch = env.state()
        # Freeze the model and video views before a new target takes control.
        # Delay marker resolution until after the carton moves and the GL
        # contexts have closed, so a read of live state would be detected.
        raw = env.future_frame()
        assert isinstance(raw, Future) and raw is env.future_frame()
        pending = env.future_image()
        reference = env._world.camera()
        preview = env.image()
        pixels, stamp = raw.result(timeout=10)
        assert type(stamp) is int and 0 < stamp <= monotonic_ns()
        assert pixels.tobytes() == reference.tobytes() == env.frame().tobytes()
        env.start("APPROACH B")
        assert env.state() == switch
        assert 115 <= finish(env) <= 140
        hover = env.state()
        assert hover["distances"]["B"] < 0.004
        assert hover["distances"]["B"] == pytest.approx(
            dist(hover["eef"], hover["setpoint"])
        )
        assert hover["distances"]["A"] > switch["distances"]["A"]
        with pytest.raises(ValueError):
            env.start("GRASP A")
        for template in env.info["commands"][1:]:
            env.start(template.format(id="B"))
            with pytest.raises(ValueError):
                env.start("APPROACH A")
            finish(env)
            if template == "LIFT {id}":
                lifted = env.score("B")
                assert lifted["grasp_lift_m"] >= 0.08
                assert not lifted["passed"] and not lifted["released"]

        last = env.state()
        assert len(last["action"]) == 7
        assert last["sim_s"] == pytest.approx((last["step"] + SETTLE) / HZ)
        final, wrong = env.score("B"), env.score("A")
        assert final["passed"] and final["released"] and final["supported"]
        assert final["native_milk_success"] == (seed == 0)
        assert final["stable_placement_steps"] >= 10
        assert not final["distractor_failed"]
        assert wrong["distractor_failed"] and not wrong["passed"]
        assert env.state() == last and resets == 1
        json.dumps([last, final, wrong], allow_nan=False)
        tail = env.future_frame()
        final_camera = env._world.camera()
    with ThreadPoolExecutor(1) as worker:
        delayed = worker.submit(pending).result(timeout=10)
    assert delayed.tobytes() == preview.tobytes()
    assert tail.result(timeout=10)[0].tobytes() == final_camera.tobytes()
    assert raw.result()[0].tobytes() == reference.tobytes()
