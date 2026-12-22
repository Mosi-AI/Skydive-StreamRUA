"""Static Panda workspace calibration. No actors, simulator steps or commands."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import sapien
import yaml
from sapien.wrapper.pinocchio_model import PinocchioModel
from scipy.spatial.transform import Rotation

from streamrua.actions.robotwin import _PAD_M, _hand_rotation
from streamrua.shared.robotwin.feedback import JOINTS


def calibration():
    folder = Path(os.environ["ROBOTWIN_SOURCE"]) / "assets/embodiments/franka-panda"
    urdf = (folder / "panda_stream.urdf").read_text()
    config = yaml.safe_load((folder / "config.yml").read_text())
    joint_xml = ET.fromstring(urdf)
    lower, upper = np.array(
        [
            [
                float(joint_xml.find(f"./joint[@name='{name}']/limit").get(field))
                for name in JOINTS[:7]
            ]
            for field in ("lower", "upper")
        ]
    )
    pin = PinocchioModel(urdf, [0, 0, -9.81])
    pin.set_joint_order(JOINTS)
    pin.set_link_order(["panda_hand"])
    home = np.array([*config["homestate"][0], 0.04, 0.04])
    root = sapien.Pose([0, -0.65, 0.01], [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
    # Uniform grid relative to either Panda's base X. Every independent
    # solve uses the same home posture. Nothing is sent to a robot.
    report = {}
    for yaw in (-90, 0, 90):
        orientation = np.roll(Rotation.from_matrix(_hand_rotation(yaw)).as_quat(), 1)
        counts = Counter()
        for x, y, z in product(
            range(-600, 601, 50), range(-250, 101, 50), (25, 150, 250)
        ):
            wrist = sapien.Pose([x / 1000, y / 1000, z / 1000 + _PAD_M], orientation)
            joints, ok, _ = pin.compute_inverse_kinematics(
                0, root.inv() * wrist, home, eps=2e-6, dt=0.7, max_iterations=80
            )
            if not ok:
                counts["no_solution"] += 1
            elif np.any((joints[:7] < lower) | (joints[:7] > upper)):
                counts["joint_limit"] += 1
            else:
                counts["within_limits"] += 1
        report[str(yaw)] = dict(counts)
    return report


if __name__ == "__main__":
    print(json.dumps(calibration(), indent=2))
