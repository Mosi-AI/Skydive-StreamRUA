"""Reject nominal arm-arm intersection. No scene queries, planning or repair."""

from __future__ import annotations

from itertools import product

import numpy as np
from mplib.pymp import Pose
from mplib.pymp.collision_detection import fcl
from scipy.spatial import ConvexHull, QhullError

from .feedback import JOINTS, LINKS, SUBSTEPS


def _sweep(vertices, displacement):
    """The exact union of a convex pad translated along a prismatic joint."""
    points = np.vstack((vertices, vertices + displacement))
    try:
        hull = ConvexHull(points)
    except QhullError as exc:
        raise ValueError("Cannot bound finger travel") from exc
    # FCL expects outward winding and a densely indexed, closed surface.
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    used, indices = np.unique(faces, return_inverse=True)
    mesh = fcl.Convex(points[used], indices.reshape(faces.shape).astype(np.int32))
    return fcl.CollisionObject(mesh)


class Hulls:
    """Only the Panda's own immutable collision geometry and kinematic chain."""

    def __init__(self, arm):
        body = arm.task.arm
        self.pin = arm.task.pin
        self.base = body.pose
        self.travel = arm._travel
        self.joints = body.get_active_joints()
        if tuple(j.name for j in self.joints) != JOINTS:
            raise ValueError("Unexpected Panda drive order")
        self.indices, self.local, self.solids, self.points = [], [], [], []
        self.pads, self.swept = {}, {}
        lower, upper = [], []
        for i, name in enumerate(LINKS):
            link = body.find_link_by_name(name)
            (shape,) = link.get_collision_shapes()
            points = (shape.vertices * shape.scale).astype(float)
            triangles = np.asarray(shape.triangles).reshape(-1, 3)
            mesh = fcl.Convex(points, triangles.astype(np.int32))
            self.indices.append(link.index)
            self.local.append(shape.local_pose)
            self.solids.append(fcl.CollisionObject(mesh))
            self.points.append(points)
            if name in LINKS[-2:]:
                # PhysX prismatic travel is along joint-local X. Express it
                # in this collision mesh's own frame, including mirror poses.
                finger = i - (len(LINKS) - 2)
                joint = self.joints[7 + finger]
                frame = shape.local_pose.inv() * joint.pose_in_child
                axis = frame.to_transformation_matrix()[:3, 0].astype(float)
                self.pads[i] = finger, axis / np.linalg.norm(axis)
            lower.append(points.min(axis=0))
            upper.append(points.max(axis=0))
        self.mid = (np.asarray(lower) + upper) / 2
        self.half = (np.asarray(upper) - lower) / 2
        # Bound the distance from any revolute pivot to any point on a
        # descendant. Sum fixed offsets in both joint frames, prismatic travel
        # and the largest collision mesh radius, irrespective of arm posture.
        self.reach = (
            sum(
                np.linalg.norm(j.pose_in_parent.p) + np.linalg.norm(j.pose_in_child.p)
                for j in body.get_joints()
                if j.parent_link is not None
            )
            + 2 * self.travel
            + max(
                np.linalg.norm(pose.p) + np.linalg.norm(points, axis=1).max()
                for pose, points in zip(self.local, self.points, strict=True)
            )
        )
        self.cached = None

    def bounds(self, arm, low, high):
        configuration = np.concatenate([arm, low, high])
        key = configuration.tobytes()
        if self.cached and self.cached[0] == key:
            return self.cached[1]
        if not np.isfinite(configuration).all():
            raise ValueError("Non-finite inter-arm pose")
        self.pin.compute_forward_kinematics(configuration[:9])
        self.transforms = [
            self.base * self.pin.get_link_pose(i) * pose
            for i, pose in zip(self.indices, self.local, strict=True)
        ]
        mats = np.array([p.to_transformation_matrix() for p in self.transforms])
        self.mats = mats
        center = mats[:, :3, 3] + np.einsum("ijk,ik->ij", mats[:, :3, :3], self.mid)
        radius = np.einsum("ijk,ik->ij", np.abs(mats[:, :3, :3]), self.half)
        self.width = high - low
        for i, (finger, axis) in self.pads.items():
            offset = mats[i, :3, :3] @ axis * self.width[finger] / 2
            center[i] += offset
            radius[i] += np.abs(offset)
        self.cached = key, (center, radius)
        return center, radius

    def project(self, transform, i, axes):
        """Projection interval of all vertices including both limits of pad travel."""
        local = transform[:3, :3].T @ axes
        values = self.points[i] @ local + transform[:3, 3] @ axes
        lo, hi = values.min(axis=0), values.max(axis=0)
        if i in self.pads:
            finger, axis = self.pads[i]
            delta = self.width[finger] * (axis @ local)
            lo += np.minimum(delta, 0)
            hi += np.maximum(delta, 0)
        return lo, hi

    def object(self, i):
        solid = self.solids[i]
        if i in self.pads:
            finger, axis = self.pads[i]
            width = self.width[finger]
        else:
            width = 0
        if width > 0:
            # Cache just one envelope per finger. Stationary holds do not
            # need new meshes, and memory stays bounded across long episodes.
            if i not in self.swept or self.swept[i][0] != width:
                self.swept[i] = width, _sweep(self.points[i], axis * width)
            solid = self.swept[i][1]
        solid.set_pose(Pose(self.transforms[i]))
        return solid


class PairCheck:
    def __init__(self, arms):
        self.arms = arms
        self.left, self.right = (Hulls(arm) for arm in arms)

    def check(self, tracks):
        # A finger may stop against a carried object. A command to close can
        # never be taken as proof that it reached the commanded position.
        actual = np.array([arm.task.arm.qpos for arm in self.arms], dtype=float)
        drive = np.array([
            [joint.drive_target[0] for joint in hull.joints]
            for hull in (self.left, self.right)
        ], dtype=float)
        if not np.isfinite(actual).all() or not np.isfinite(drive).all():
            raise ValueError("Missing inter-arm clearance measurement")
        low = np.minimum(actual[:, 7:], drive[:, 7:])
        high = np.maximum(actual[:, 7:], drive[:, 7:])
        initial = [
            (measured[:7], target[:7])
            for measured, target in zip(actual, drive, strict=True)
        ]
        for positions in product(*initial):
            self._check(0, positions, low, high)
        for i, pair in enumerate(tracks, start=1):
            motions = []
            for side, (hull, tick) in enumerate(
                zip((self.left, self.right), pair, strict=True)
            ):
                goal = tick.opening * hull.travel
                low[side] = np.minimum(low[side], goal)
                high[side] = np.maximum(high[side], goal)
                # The parked arm can still be settling under load.
                options = [(tick.start, tick.target)]
                if tick.hold and not np.array_equal(actual[side, :7], tick.target):
                    options.append((actual[side, :7], actual[side, :7]))
                motions.append(options)
            for motion in product(*motions):
                self._interval(i, motion, low, high)

    def _interval(self, step, motion, low, high):
        """Cover every native setpoint. Fall back to dense FK on a close pass."""
        start, goal = np.asarray(motion, dtype=float).transpose(1, 0, 2)
        first = self._check(step, start, low, high)
        if np.array_equal(start, goal):
            return
        last = self._check(step, goal, low, high)
        # Each point on a serial chain is a sum of rotated fixed offsets.
        # Differentiate the rotation products twice along linear joint motion
        # on [0,1]. The acceleration norm is at most reach * sum(|dq|)^2.
        # The maximum distance from a chord is bounded by max |x''| / 8.
        angular = np.abs(goal - start).sum(axis=1)
        error = angular**2 @ [self.left.reach, self.right.reach] / 8
        if not self._separated(first, last, error + 1e-5):
            for pose in np.linspace(start, goal, SUBSTEPS + 1)[1:-1]:
                self._check(step, pose, low, high)

    def _separated(self, first, last, margin):
        """A common separating axis at both endpoints certifies the interval."""
        (a, r, left), (b, s, right) = first
        (c, u, _), (d, v, _) = last
        start = a[:, None] - b
        end = c[:, None] - d
        gap = np.minimum(abs(start) - r[:, None] - s, abs(end) - u[:, None] - v)
        separated = np.any((start * end > 0) & (gap > margin), axis=2)
        for i, j in zip(*np.where(~separated), strict=True):
            # Overlapping axis-aligned boxes are common for angled wrists.
            # Test link-local axes against the actual swept pad vertices.
            axes = np.column_stack((left[i, :3, :3], right[j, :3, :3], a[i] - b[j]))
            signed = []
            for (_, _, lposes), (_, _, rposes) in (first, last):
                lo_l, hi_l = self.left.project(lposes[i], i, axes)
                lo_r, hi_r = self.right.project(rposes[j], j, axes)
                signed.append((lo_l - hi_r, lo_r - hi_l))
            if not np.any(np.minimum(*signed) > margin * np.linalg.norm(axes, axis=0)):
                return False
        return True

    def _check(self, step, positions, low, high):
        a, r = self.left.bounds(positions[0], low[0], high[0])
        b, s = self.right.bounds(positions[1], low[1], high[1])
        gap = np.abs(a[:, None] - b) - r[:, None] - s
        intersects = np.all(gap <= 1e-5, axis=2)
        for lidx, ridx in zip(*np.where(intersects), strict=True):
            left, right = self.left.object(lidx), self.right.object(ridx)
            if fcl.collide(left, right).is_collision():
                raise ValueError(
                    f"Nominal inter-arm collision at segment tick {step}: "
                    f"L {LINKS[lidx]} and R {LINKS[ridx]}"
                )
        return (a, r, self.left.mats), (b, s, self.right.mats)
