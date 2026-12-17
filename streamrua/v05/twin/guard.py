"""Reject nominal arm-arm intersection. No scene queries, planning or repair."""

from __future__ import annotations

import numpy as np
from mplib.pymp import Pose
from mplib.pymp.collision_detection import fcl

from .feedback import LINKS


class Hulls:
    """Only the Panda's own immutable collision geometry and kinematic chain."""

    def __init__(self, arm):
        body = arm.task.arm
        self.pin = arm.task.pin
        self.base = body.pose
        self.travel = arm._travel
        self.indices, self.local, self.solids = [], [], []
        lower, upper = [], []
        for name in LINKS:
            link = body.find_link_by_name(name)
            (shape,) = link.get_collision_shapes()
            points = shape.vertices * shape.scale
            triangles = np.asarray(shape.triangles).reshape(-1, 3)
            mesh = fcl.Convex(points.astype(float), triangles.astype(np.int32))
            self.indices.append(link.index)
            self.local.append(shape.local_pose)
            self.solids.append(fcl.CollisionObject(mesh))
            lower.append(points.min(axis=0))
            upper.append(points.max(axis=0))
        self.mid = (np.asarray(lower) + upper) / 2
        self.half = (np.asarray(upper) - lower) / 2

    def bounds(self, joints):
        self.pin.compute_forward_kinematics(joints)
        self.transforms = [
            self.base * self.pin.get_link_pose(i) * pose
            for i, pose in zip(self.indices, self.local, strict=True)
        ]
        mats = np.array([p.to_transformation_matrix() for p in self.transforms])
        center = mats[:, :3, 3] + np.einsum("ijk,ik->ij", mats[:, :3, :3], self.mid)
        radius = np.einsum("ijk,ik->ij", np.abs(mats[:, :3, :3]), self.half)
        return center, radius

    def object(self, i):
        solid = self.solids[i]
        solid.set_pose(Pose(self.transforms[i]))
        return solid


class PairCheck:
    def __init__(self, arms):
        self.arms = arms
        self.left, self.right = (Hulls(arm) for arm in arms)

    def check(self, tracks):
        # Unselected arms keep the measured jaw separation. For a selected
        # arm the only available future aperture is the model's command.
        measured = [arm.task.arm.qpos[7:9].copy() for arm in self.arms]
        for i, pair in enumerate(tracks, start=1):
            bounds = []
            for hulls, tick, jaws in zip(
                (self.left, self.right), pair, measured, strict=True
            ):
                if not tick.hold:
                    jaws = np.full(2, tick.opening * hulls.travel)
                bounds.append(hulls.bounds(np.concatenate([tick.target, jaws])))
            (a, r), (b, s) = bounds
            intersects = np.all(np.abs(a[:, None] - b) <= r[:, None] + s, axis=2)
            for lidx, ridx in zip(*np.where(intersects), strict=True):
                overlap = fcl.collide(self.left.object(lidx), self.right.object(ridx))
                if overlap.is_collision():
                    raise ValueError(
                        f"Nominal inter-arm collision at segment tick {i}: "
                        f"L {LINKS[lidx]} and R {LINKS[ridx]}"
                    )
