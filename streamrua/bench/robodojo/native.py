"""Optional joint/observation bridge to an already open Fast-RUA Isaac episode.

The caller owns the Isaac application, device isolation, reset and close. The
streaming CPU environment does not import this module. This bridge preserves
the native target and step limit. It is not a runner for revised goals.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from fast_rua.envs.robodojo.env import RoboDojoEnv


class NativeLayout:
    """Single-tick access to Fast-RUA's general_pickup, set 0, layout 3."""

    def __init__(self, episode: RoboDojoEnv):
        key = (episode.task, episode.config_name, episode.layout_set, episode.layout_id)
        if key != ("general_pickup", "arx_x5", 0, 3):
            raise ValueError("Expected arx_x5 General Pickup 0/3")
        self.env = episode.env
        if self.env is None or self.env.num_envs != 1:
            raise ValueError(
                "Open exactly one upstream simulator environment before binding"
            )
        manager = self.env.robot_manager
        arms = {r.arm_name: r for r in manager.robot_list if r.type == "target"}
        self.arms = [arms["left_arm"], arms["right_arm"]]
        self.layout = self.env.scene_manager.layout_manager
        self.target = self.layout.get_instance_name(0, "target")
        if (
            not self.target
            or self.layout.get_instance_metadata(0, inst_name=self.target)["model_name"]
            != "car"
        ):
            raise ValueError("The native target must be the car")
        self._last = self.joints()

    def joints(self) -> list[float]:
        manager = self.env.robot_manager
        result = []
        for arm in self.arms:
            result.extend(manager.get_joint(arm, [0])[0])
            result.extend(manager.get_end_effector_real_val(arm, [0])[0])
        return list(map(float, result))

    def frame(self) -> Image.Image:
        obs = self.env.get_obs()
        return Image.fromarray(obs["vision"]["cam_head"]["color"]).convert("RGB")

    def state(self) -> dict:
        objects = {}
        for item in self.layout.get_layout_records(0, "Rigid"):
            name = item["inst_name"]
            pos, quat = self.layout.get_instance_pose(0, inst_name=name)
            objects[name] = {"pos": pos.tolist(), "quat": quat.tolist()}
        terminal = bool(self.env.end_flag[0])
        return {
            "step": int(self.env.take_action_cnt[0]),
            "joints": self.joints(),
            "objects": objects,
            "native_target": self.target,
            "terminal": terminal,
            "native_success": bool(
                terminal and 0 not in self.env.unstable_envs and self.env.success[0]
            ),
        }

    def advance(self, targets: Sequence[float] | None = None) -> bool:
        """Submit one joint action, or hold the last goal. Return terminal status.

        Per arm (left then right) supply six angles in radians followed by
        the two equal jaw travels in metres. Reject discontinuous replay.
        """
        step = self.env.take_action_cnt[0]
        if self.env.end_flag[0] or step >= self.env.step_lim:
            raise RuntimeError("Native episode ended")
        q = np.asarray(self._last if targets is None else targets, dtype=float)
        if q.shape != (16,) or not np.isfinite(q).all():
            raise ValueError("Expected two finite X5 joint vectors")
        manager = self.env.robot_manager
        action = {}
        for arm, values in zip(self.arms, q.reshape(2, 8)):
            lo, hi = arm.gripper_scale
            if (
                not np.isclose(values[6], values[7], atol=1e-5)
                or not lo <= values[6] <= hi
            ):
                raise ValueError("Expected symmetric X5 gripper travel within limits")
            if np.max(np.abs(values[:6] - manager.get_joint(arm, [0])[0])) > 0.30:
                raise ValueError("Native arm step exceeds Fast-RUA's 0.30 radian bound")
            action[manager.process_name(arm.arm_name)] = values[:6].tolist()
            action[manager.process_name(arm.gripper_name)] = [
                float((values[6] - lo) / (hi - lo))
            ]
        self.env.take_action(action)
        if self.env.take_action_cnt[0] != step + 1:
            raise RuntimeError("The upstream action counter did not advance by one")
        self._last = q.tolist()
        return bool(self.env.end_flag[0])
