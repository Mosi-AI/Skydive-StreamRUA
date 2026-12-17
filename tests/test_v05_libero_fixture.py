"""An isolated slide, real carton collision solids and gravity. No arm or policy."""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from streamrua.v05.libero.fixture import (
    BASE,
    COAST,
    DECK,
    DWELL,
    HZ,
    JOINT,
    force,
    rail,
)


def test_drive_has_independent_ramp_and_coast():
    start, end = int(DWELL * HZ), int((DWELL + COAST) * HZ)
    assert all(force(t) == 0 for t in range(start))
    assert all(force(t) == 0 for t in range(end, end + HZ))
    assert 0 < force(start) < force(start + HZ) < 1.2
    assert 0 < force(end - 1) < force(end - 2)


def test_physical_transport():
    """Test native footprint, free DOF, friction and damping without a rollout."""
    mj = pytest.importorskip("mujoco")
    root = os.environ.get("LIBERO_PRO_ASSET_PATH")
    if not root:
        pytest.skip("Source tools/v05/libero/env.sh for the LIBERO collision assets")
    source = Path(root) / "stable_hope_objects/milk/milk.xml"
    item = ET.parse(source).find(".//body[@name='object']")
    # Only the mesh used to display the label and the diagnostic sites are omitted.
    for element in list(item):
        if element.tag == "site" or element.get("type") == "mesh":
            item.remove(element)
    item.set("pos", " ".join(map(str, (*BASE, DECK + 0.070))))
    item.set("quat", ".5 .5 .5 .5")
    ET.SubElement(item, "joint", type="free", damping="0.0005")
    xml = ET.Element("mujoco")
    ET.SubElement(xml, "compiler", angle="radian", inertiagrouprange="0 0")
    ET.SubElement(
        xml,
        "option",
        impratio="20",
        cone="elliptic",
        timestep="0.002",
        density="1.2",
        viscosity="0.00002",
    )
    world = ET.SubElement(xml, "worldbody")
    ET.SubElement(world, "geom", type="plane", size="1 1 0.1")
    world.append(item)
    rail(world)
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mj.MjData(model)
    assert (model.nv, model.nq, model.nu, model.neq) == (7, 8, 0, 0)
    assert float(model.body("object").mass[0]) == pytest.approx(0.03166591)
    drive = model.jnt_dofadr[model.joint(JOINT).id]
    mat = model.geom("mat").id
    mj.mj_step(model, data, nstep=250)
    initial = data.qpos.copy()
    stride = round(1 / (HZ * model.opt.timestep))
    trajectory = []
    for tick in range(int((DWELL + COAST + 1) * HZ)):
        data.qfrc_applied[drive] = force(tick)
        mj.mj_step(model, data, nstep=stride)
        assert (data.contact.geom == mat).sum() == 4
        trajectory.append(data.qpos - initial)
    delta = np.array(trajectory)
    assert np.max(abs(delta[: int(DWELL * HZ), 0])) < 1e-6
    assert np.max(abs(delta[:, 1:7])) < 1e-5
    assert np.max(abs(delta[:, 0] - delta[:, -1])) < 2e-5
    assert delta[-1, 0] == pytest.approx(0.23417, abs=0.0001)
    assert abs(data.qvel[0]) < 1e-5
