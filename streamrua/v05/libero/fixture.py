"""The physical slide is driven by time alone. No robot or language inputs."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

HZ = 20
SEED = 0
PANTRY_SEED = 4
JOINT = "carriage_slide"
BASE = (-0.226, -0.172)
DECK = 0.021
TRAVEL = 0.244
DWELL = 5.0
COAST = 22.0
DAMPING = 70.0


def force(step: int) -> float:
    """Open-loop motor in newtons. Ramp up, cruise, taper and coast to rest."""
    t = max(0.0, (step + 0.5) / HZ - DWELL)
    phase = min(1.0, t, max(0.0, (COAST - t) / (COAST - 8.0)))
    return DAMPING * 0.01615 * 0.5 * (1 - math.cos(phase * math.pi))


def _vector(*values):
    return " ".join(f"{v:.9g}" for v in values)


def rail(world):
    """Add a one-DOF carriage. Only surface detail is non-colliding."""
    dark = "0.105 0.143 0.177 1"
    teal = "0.04 0.53 0.59 1"
    metal = "0.53 0.63 0.68 1"
    pad = "0.148 0.225 0.26 1"

    def box(parent, name, center, size, color, *, physical=False):
        return ET.SubElement(
            parent,
            "geom",
            type="box",
            name=name,
            group="1",
            pos=_vector(*center),
            size=_vector(*(v / 2 for v in size)),
            rgba=color,
            contype=str(int(physical)),
            conaffinity=str(int(physical)),
        )

    # A fixed graphite extrusion with anodized rails and physical end stops.
    frame = ET.SubElement(world, "body", name="transfer_rail", pos=_vector(*BASE, 0))
    span = TRAVEL + 0.134
    mid = 0.5 * TRAVEL
    box(frame, "extrusion", (mid, 0, 0.003), (span, 0.102, 0.006), dark, physical=True)
    for i, side in enumerate((-1, 1)):
        box(
            frame,
            f"guide_{i}",
            (mid, side * 0.039, 0.0075),
            (span, 0.009, 0.003),
            metal,
            physical=True,
        )
        box(
            frame,
            f"guide_inlay_{i}",
            (mid, side * 0.047, 0.00625),
            (span, 0.002, 0.0005),
            teal,
        )
        box(
            frame,
            f"buffer_{i}",
            (mid + side * (span / 2 - 0.003), 0, 0.0105),
            (0.006, 0.103, 0.021),
            dark,
            physical=True,
        )
    # The graduation marks are part of the stationary rail material.
    for i in range(31):
        width = 0.023 if i % 5 == 0 else 0.012
        box(
            frame,
            f"graduate_{i}",
            (mid + (i - 15) * 0.011, 0, 0.00615),
            (0.0008, width, 0.0003),
            metal,
        )
    cart = ET.SubElement(world, "body", name="carriage", pos=_vector(*BASE, 0))
    ET.SubElement(
        cart,
        "inertial",
        pos="0 0 0.015",
        mass="0.42",
        diaginertia="0.00054 0.00051 0.00103",
    )
    ET.SubElement(
        cart,
        "joint",
        name=JOINT,
        type="slide",
        axis="1 0 0",
        limited="true",
        range=_vector(-0.002, TRAVEL),
        damping=str(DAMPING),
    )
    box(cart, "sled", (0, 0, 0.013), (0.116, 0.121, 0.007), metal, physical=True)
    box(cart, "trim", (0, 0, 0.01675), (0.116, 0.121, 0.0015), teal)
    surface = box(
        cart, "mat", (0, 0, DECK - 0.00225), (0.111, 0.116, 0.0045), pad, physical=True
    )
    surface.set("friction", "0.92 0.004 0.0001")
    surface.set("solref", "0.004 1")
    surface.set("solimp", "0.98 0.995 0.001")
    for i, sign in enumerate((-1, 1)):
        box(
            cart,
            f"grip_edge_{i}",
            (0, sign * 0.051, DECK + 0.00008),
            (0.10, 0.0015, 0.00016),
            teal,
        )


def _camera(world, name, pos, aim, fovy):
    """MJCF camera looking at a fixed point, with the horizon level."""
    import numpy as np

    z = np.array(pos) - aim
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    ET.SubElement(
        world,
        "camera",
        name=name,
        pos=_vector(*pos),
        xyaxes=_vector(*x, *y),
        fovy=str(fovy),
    )


def _studio(world):
    """Fixed materials and joinery behind the bench, outside the work volume."""
    wall = ET.SubElement(
        world, "body", name="studio_wall", pos="-0.83 0.99 0", euler="0 0 0.555"
    )

    def panel(name, pos, size, color, *, solid=False):
        ET.SubElement(
            wall,
            "geom",
            type="box",
            name=name,
            group="1",
            pos=_vector(*pos),
            size=_vector(*(v / 2 for v in size)),
            rgba=color,
            contype=str(int(solid)),
            conaffinity=str(int(solid)),
        )

    panel("paneling", (0, 0, 0.8), (3.8, 0.08, 1.6), "0.115 0.21 0.243 1", solid=True)
    panel("skirting", (0, -0.055, 0.055), (3.8, 0.03, 0.11), "0.19 0.27 0.3 1")
    panel("groove", (0, -0.061, 0.112), (3.8, 0.019, 0.004), "0.73 0.68 0.56 1")
    for side in (-1, 1):
        for i in range(16):
            tone = "0.52 0.384 0.26 1" if i % 3 else "0.46 0.315 0.23 1"
            panel(
                f"slat_{side}_{i}",
                (side * (0.79 + i * 0.066), -0.056, 0.86),
                (0.047, 0.032, 1.48),
                tone,
            )
    for light in world.iter("light"):
        light.set("diffuse", "1 0.95 0.91")
        light.set("specular", "0.12 0.12 0.12")


def scene_xml(source: str, *, pantry=False) -> str:
    """Add calibrated cameras and lighting before the native initialization."""
    xml = ET.fromstring(source)
    world = xml.find("worldbody")
    if not pantry:
        rail(world)
    _camera(world, "bench_top", (0.035, -0.005, 1.16), (-0.062, -0.005, 0.05), 37)
    if pantry:
        _camera(
            world, "bench_front", (0.862, -0.297, 0.578), (-0.024, -0.026, 0.109), 42
        )
    else:
        _camera(world, "bench_front", (0.44, -0.778, 0.50), (-0.063, 0.0, 0.115), 43)
    _studio(world)
    xml.find(".//texture[@name='tex-table']").set("type", "2d")
    xml.find(".//geom[@name='floor']").set("material", "table_texture")
    table = xml.find(".//material[@name='table_texture']")
    table.attrib.update(texuniform="true", rgba="0.82 0.8 0.74 1", specular="0.07")
    xml.find(".//material[@name='walls_mat']").set("rgba", "0.12 0.21 0.25 1")
    # No anti-aliasing across depth discontinuities on measurement cameras.
    ET.SubElement(xml.find("visual"), "quality", offsamples="0", shadowsize="512")
    ET.SubElement(xml.find("visual"), "global", offwidth="512", offheight="512")
    ET.SubElement(
        xml.find("visual"),
        "headlight",
        ambient="0.375 0.375 0.375",
        diffuse="0.51 0.505 0.5",
        specular="0.04 0.04 0.04",
    )
    return ET.tostring(xml, encoding="unicode")


def initial_state(model, initial, *, breakfast=False):
    """Copy the base task state, place the free props once and append the rail DOF."""
    import numpy as np

    state = np.array(initial, copy=True)
    if state.shape != (1 + model.nq + model.nv + model.na,):
        raise ValueError("Unexpected LIBERO initial state format")
    # These are staging coordinates only. They never enter action generation.
    placements = {
        "milk_1": (*BASE, DECK + 0.070),
        "orange_juice_1": (0.043, 0.106, 0.070),
        "basket_1": (-0.165, 0.216, 0.000),
        "chocolate_pudding_1": (-0.246, 0.055, 0.015),
        "tomato_sauce_1": (0.183, -0.026, 0.043),
        "butter_1": (0.156, -0.203, 0.010),
        "cream_cheese_1": (0.075, 0.297, 0.010),
    }
    if breakfast:
        # Leave room between the centre of the table and the breakfast items.
        placements.update(
            orange_juice_1=(0.035, 0.164, 0.070),
            chocolate_pudding_1=(-0.264, 0.016, 0.015),
            cream_cheese_1=(0.147, 0.276, 0.010),
        )
    for name, xyz in placements.items():
        joint = model.joint(f"{name}_joint0").id
        if model.jnt_type[joint] != 0:
            raise ValueError(f"{name} is not a free prop")
        start = 1 + int(model.jnt_qposadr[joint])
        state[start : start + 3] = xyz
    # robosuite flat state = time, qpos, qvel, act
    return np.insert(state, [1 + model.nq, 1 + model.nq + model.nv], 0.0)


def breakfast_force(step: int) -> float:
    """A slow conveyor motor for conversation. Independent of the robot and speech."""
    t = max(0.0, (step + 0.5) / HZ - 3.0)
    return DAMPING * 0.0055 * min(1.0, t, max(0.0, (42.0 - t) / 4.0))


def _start(sim, xml, seed, *, carriage=False):
    """Install camera MJCF before the native reset and settling period."""
    import mujoco

    original = sim.rs.sim.model._model
    nq, nv = original.nq, original.nv
    sim.scene_xml = xml
    sim.rs.close()
    sim.rs._initialize_sim(xml_string=xml)
    new = sim.rs.sim.model._model
    if not carriage:
        if (new.nq, new.nv) != (nq, nv):
            raise ValueError("Unexpected change in native DOFs")
    else:
        joint = new.joint(JOINT).id
        if (new.nq, new.nv, new.jnt_qposadr[joint], new.jnt_dofadr[joint]) != (
            nq + 1,
            nv + 1,
            nq,
            nv,
        ):
            raise ValueError("Carriage must append exactly one slide DOF")
    sim.reset(seed)
    sim.rs.ignore_done = True
    if abs(sim.rs.control_timestep - 1 / HZ) > 1e-10 or sim.rs.action_dim != 7:
        raise ValueError("Expected Panda OSC_POSE at 20 Hz")
    mujoco.mj_forward(sim.model, sim.data)
    return sim


def registered_scene(suite, index, name, seed, lenses):
    """Load the registry's BDDL and initial states, including unbudgeted suites.

    The pinned harness has no official horizon for LIBERO-90. Reuse its
    environment factory, state restoration and Panda calibration directly.
    Only the interaction runtime bounds the length of this continuous episode.
    """
    from rua_harness.benches.libero.sim import LiberoSim, make, task_of

    class Registered(LiberoSim):
        def __init__(self):
            self.suite, self.index = suite, index
            self.task = f"{suite}_t{index}"
            self.size = 512
            self.info, self.init_states, self.bddl = task_of(suite, index)
            if self.info.name != name:
                raise ValueError("Unexpected LIBERO task order")
            self.embodiment = "panda"
            self.profile = self.calibration = self.calibrated_cameras = None
            self.horizon = 2**31 - 1  # numeric argument required by the native factory
            self.env = make(self.bddl, self.horizon, self.size, embodiment=self.embodiment)

    sim = Registered()
    try:
        tree = ET.fromstring(sim.rs.model.get_xml())
        world, visual = tree.find("worldbody"), tree.find("visual")
        for camera in lenses:
            _camera(world, *camera)
        ET.SubElement(visual, "quality", offsamples="0", shadowsize="512")
        ET.SubElement(visual, "global", offwidth="512", offheight="512")
        return _start(sim, ET.tostring(tree, encoding="unicode"), seed)
    except BaseException:
        sim.close()
        raise


def open_scene(*, breakfast=False, pantry=False, pantry_seed=PANTRY_SEED):
    """Prepare the native controller and the registered initial frame."""
    import numpy as np
    from rua_harness.benches.libero.protocol import init_index
    from rua_harness.benches.libero.sim import LiberoSim

    if pantry:
        if breakfast:
            raise ValueError("Choose a single LIBERO layout")
        from types import SimpleNamespace

        from ...shared.libero.market import arrange

        # Reuse the exact old seven-body initialization, including seeded XY
        # perturbations, robot joints and quaternions. No model or service.
        seed = pantry_seed
        setup = SimpleNamespace()
        arrange(setup, "libero_object_t7", seed, "pantry")
        sim = setup.sim
    else:
        seed = SEED
        sim = LiberoSim(
            "libero_object_t7",
            size=512,
            embodiment="panda",
            camera_config="native",
            camera_view="native",
        )
    try:
        model = sim.rs.sim.model._model
        if not pantry:
            slot = init_index(seed, len(sim.init_states))
            state = initial_state(model, sim.init_states[slot], breakfast=breakfast)
            sim.init_states = np.array([state])
        xml = scene_xml(sim.rs.model.get_xml(), pantry=pantry)
        return _start(sim, xml, seed, carriage=not pantry)
    except BaseException:
        sim.close()
        raise
