"""Optional custom LIBERO scene. Everything here runs before the only reset.

The same seven props are present for both orders, languages and model sizes.
No data from this module is sent to the conversation or the policy.
"""

from __future__ import annotations

import numpy as np
from rua_harness.benches.libero.profiles import resolve_profile
from rua_harness.benches.libero.protocol import init_index
from rua_harness.benches.libero.sim import LiberoSim

# Initial free-body locations in the LIBERO stage frame (metres). Heights,
# quaternions, velocities, robot joints and physical materials stay native.
PLACEMENT = {
    "cream_cheese_1": (-0.205, -0.152),
    "milk_1": (-0.013, -0.227),
    "butter_1": (0.144, -0.256),
    "chocolate_pudding_1": (-0.175, 0.045),
    "tomato_sauce_1": (0.095, -0.097),
    "orange_juice_1": (0.085, 0.073),
    "basket_1": (-0.071, 0.272),
}


PANTRY = {
    **PLACEMENT,
    "cream_cheese_1": (-0.207, -0.32),
    "milk_1": (0.011, -0.215),
    "butter_1": (0.158, -0.266),
    "basket_1": (-0.09, 0.233),
}


def arrange(server, task, seed, layout):
    options = resolve_profile(
        "libero",
        task,
        seed,
        size=512,
        embodiment=None,
        camera_config=None,
        camera_view=None,
        camera_seed=None,
    )
    server.sim_options = options
    server.sim = sim = LiberoSim(task, **options)
    model = sim.rs.sim.model._model
    sim.init_states = np.array(sim.init_states, copy=True)
    state = sim.init_states[init_index(seed, len(sim.init_states))]
    if state.shape != (1 + model.nq + model.nv + model.na,):
        raise ValueError("Unexpected robosuite state format")
    rng = np.random.default_rng(seed)
    positions = {"market": PLACEMENT, "pantry": PANTRY}[layout]
    for label, xy in positions.items():
        joint = model.joint(label + "_joint0").id
        if model.jnt_type[joint] != 0:
            raise ValueError("Expected a freely moving prop")
        start = 1 + model.jnt_qposadr[joint]
        state[start : start + 2] = np.asarray(xy) + rng.uniform(-0.006, 0.006, 2)
