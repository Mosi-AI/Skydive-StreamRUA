"""No task, integration steps, model service or recording. Only recorded poses."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from streamrua.v05.libero import live_view as lv
from streamrua.v05.libero.score import _measurements


@pytest.mark.skipif(
    not os.getenv("V05_LIVE_VIEW_ARCHIVE"), reason="requires archived LIBERO exposures"
)
def test_native_pair_from_two_archived_poses(tmp_path):
    from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim

    from streamrua.v05.libero.trace import load_sim, restore

    src = Path(os.environ["V05_LIVE_VIEW_ARCHIVE"])
    first, second = sorted((src / "depth").glob("*.npz"))[:2]
    model, _ = load_sim(src)
    native = MjSim(model)
    data = native.data._data
    context = MjRenderContextOffscreen(native, device_id=-1)
    context.vopt.geomgroup[:2] = [0, 1]
    # Hide the debug sites hidden by robosuite at reset. The production
    # cameras always consume the actual live context's visual options.
    context.vopt.sitegroup[:] = 0
    with (src / "states.jsonl").open() as rows:
        row = json.loads(next(rows))
        restore(model, data, row["state"])
        root = data.body("robot0_base")
        origin = np.eye(4)
        origin[:3, :3] = root.xmat.reshape((3, 3))
        origin[:3, 3] = root.xpos
        sim = SimpleNamespace(
            model=model,
            data=data,
            rs=SimpleNamespace(sim=native),
            size=512,
            steps=row["step"],
            to_start=np.linalg.inv(origin),
            calibrated_cameras=None,
        )
        camera = lv.LiveView(tmp_path / "depth", sim)
        try:
            initial = camera.initial(sim)
            assert initial.step == int(first.stem)
            assert initial.image.size == (1024, 512)
            while row["step"] < int(second.stem):
                row = json.loads(next(rows))
            sim.steps = row["step"]
            restore(model, data, row["state"])
            assert camera.pump(sim)
            reference = [lv.capture(sim, name)[0] for name in lv.VIEWS]
        finally:
            camera.close()
            native.free()
    assert camera.latest().step == int(second.stem)
    np.testing.assert_array_equal(
        np.asarray(camera.latest().image), np.hstack(reference)
    )
    saved = _measurements(tmp_path)
    for path in (first, second):
        step = int(path.stem)
        with (
            np.load(path, allow_pickle=False) as packet,
            np.load(tmp_path / "depth" / path.name, allow_pickle=False) as result,
        ):
            assert saved[step]["rgb"] == json.loads(str(packet["evidence"]))["rgb"]
            assert saved[step]["native_pair_verified"] == (step == initial.step)
            for name in lv.VIEWS:
                np.testing.assert_array_equal(result[name], packet[name])
                np.testing.assert_array_equal(
                    result[name + "_camera_to_arm"], packet[name + "_camera_to_arm"]
                )
                assert result[name + "_focal"] == packet[name + "_focal"]
        evidence = saved[step]
        print(
            "step",
            step,
            "owner freeze ms",
            (evidence["freeze_ns"][1] - evidence["freeze_ns"][0]) / 1e6,
            "pair ms",
            (evidence["analysis_ns"][1] - evidence["freeze_ns"][0]) / 1e6,
        )


def _fake_view(tmp_path, monkeypatch, *, reject=False):
    pytest.importorskip("cv2")
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    owner = get_ident()
    gate = Event()
    barrier = Barrier(2, timeout=5)
    pin = lv.Pinhole(256.0, np.eye(4))
    depth = np.ones((512, 512), np.float32)
    rgb = np.zeros((512, 512, 3), np.uint8)
    sim = SimpleNamespace(
        steps=0,
        size=512,
        calibrated_cameras=None,
        model=SimpleNamespace(
            stat=SimpleNamespace(extent=1.0),
            vis=SimpleNamespace(map=SimpleNamespace(znear=0.01, zfar=1.0)),
        ),
        rs=SimpleNamespace(
            sim=SimpleNamespace(
                _render_context_offscreen=SimpleNamespace(
                    scn=SimpleNamespace(maxgeom=5)
                )
            )
        ),
    )

    class Lens:
        def __init__(self, model, name, limit):
            self.executor = ThreadPoolExecutor(1)
            self.name = name

        def freeze(self, sim, native):
            assert get_ident() == owner
            self.step = sim.steps
            return pin

        def draw(self, model, calib, near, far):
            start = lv.now()
            assert get_ident() != owner
            barrier.wait()
            if self.step:
                assert gate.wait(5)
            photo = rgb + self.step
            if reject and self.name == lv.VIEWS[1]:
                photo[0, 0, 0] = 1
            features = lv._Features(calib, depth, calib.cloud(depth, workspace=True))
            return lv._Frame(photo, features, (start, lv.now()), lv.now(), False)

        def close(self):
            self.executor.shutdown()

    monkeypatch.setattr(lv, "_Lens", Lens)
    monkeypatch.setattr(lv, "capture", lambda sim, name: (rgb, depth, pin))
    return sim, lv.LiveView(tmp_path / "depth", sim), gate


def test_latest_pair_is_coherent_while_owner_keeps_advancing(tmp_path, monkeypatch):
    sim, camera, gate = _fake_view(tmp_path, monkeypatch)
    try:
        assert camera.latest() is None
        with pytest.raises(RuntimeError):
            camera.pump(sim)
        first = camera.initial(sim)
        sim.steps = lv.PERIOD - 1
        assert not camera.pump(sim)
        sim.steps += 1
        assert camera.pump(sim)
        sim.steps += lv.PERIOD
        assert not camera.pump(sim)
        assert camera.latest() is first
        with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError):
            pool.submit(camera.pump, sim).result()
    finally:
        gate.set()
        camera.close()
    camera.close()
    final = camera.latest()
    assert final.step == lv.PERIOD and final.ns > first.ns
    assert np.all(np.asarray(final.image) == final.step)
    evidence = _measurements(tmp_path)
    assert list(evidence) == [0, final.step]
    for snapshot in (first, final):
        row = evidence[snapshot.step]
        assert (
            row["measurements"] == snapshot.sensors
            and row["patches"] == snapshot.patches
        )
        assert row["freeze_ns"][0] == snapshot.ns
        for begin, end in row["render_ns"].values():
            assert row["freeze_ns"][1] <= begin <= end <= row["analysis_ns"][0]


def test_initial_rejects_front_mismatch(tmp_path, monkeypatch):
    sim, camera, _ = _fake_view(tmp_path, monkeypatch, reject=True)
    with pytest.raises(ValueError, match="bench_front"):
        camera.initial(sim)
    with pytest.raises(ValueError, match="bench_front"):
        camera.close()
    assert not list((tmp_path / "depth").iterdir())


def test_feature_cache_requires_both_optics_and_exact_depth():
    raw = np.array([[0.0, 0.1], [0.4, 1.0]], dtype=np.float32)
    depth = lv._metric(raw, 0.1, 2.0)
    assert depth[0, 1] == pytest.approx(2.0) and depth[1, 0] == pytest.approx(0.1)
    pin = lv.Pinhole(256.0, np.eye(4))
    cache = lv._Features(pin, depth, pin.cloud(depth, workspace=True))
    assert cache.matches(pin, depth.copy())
    assert not cache.matches(lv.Pinhole(256.1, np.eye(4)), depth)
    assert not cache.matches(lv.Pinhole(256.0, np.zeros((4, 4))), depth)
    assert not cache.matches(pin, np.nextafter(depth, 0))
    with pytest.raises(ValueError):
        lv._metric(np.full((2, 2), np.nan), 0.1, 2.0)
