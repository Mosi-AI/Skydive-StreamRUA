"""Static Panda reachability diagnostic. Does not command either arm."""

from __future__ import annotations

import argparse
import itertools
import json
from contextlib import closing
from pathlib import Path

from streamrua.bench.recorder import hashes, new_dir, save
from streamrua.v04.robotwin import create


def reachable(arm, poses):
    import numpy as np

    hand = arm.find_link_by_name("panda_hand")
    pin = arm.create_pinocchio_model()
    limits = arm.get_qlimits()[:7]
    initial = arm.qpos.copy()
    local = arm.pose.inv()
    hits = {}
    for point, target in poses.items():
        joints, ok, _ = pin.compute_inverse_kinematics(
            hand.index,
            local * target,
            initial.copy(),
            eps=2e-6,
            dt=0.7,
            max_iterations=80,
        )
        if ok and np.all((joints[:7] >= limits[:, 0]) & (joints[:7] <= limits[:, 1])):
            hits[point] = joints.copy()
    return hits


def convex(vertices, triangles):
    """FCL needs a consistent outward winding of the PhysX convex faces."""
    import numpy as np
    from mplib.pymp.collision_detection import fcl

    faces = np.array(triangles, dtype=np.int32, copy=True)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    inward = (np.cross(b - a, c - a) * (a - vertices.mean(axis=0))).sum(axis=1) < 0
    faces[inward] = faces[inward, ::-1]
    return fcl.Convex(vertices, faces)


def bounds(arm, solutions, *, aperture_mm=None):
    """Static forward kinematics of the actual PhysX meshes, no joint writes."""
    import numpy as np

    pin = arm.create_pinocchio_model()
    base = arm.pose
    pin.compute_forward_kinematics(arm.qpos.copy())
    links = {}
    meshes = {}
    if aperture_mm is not None:
        from mplib import Pose
        from mplib.pymp.collision_detection import fcl

        fingers = [
            arm.find_link_by_name(f"panda_{side}finger").index
            for side in ("left", "right")
        ]
        finger = aperture_mm / 2000
        limits = arm.get_qlimits()[7:]
        if (
            limits.shape != (2, 2)
            or (finger < limits[:, 0]).any()
            or (finger > limits[:, 1] + 1e-8).any()
        ):
            raise ValueError("Invalid Panda aperture")
    for link in arm.get_links():
        shapes = link.get_collision_shapes()
        if not shapes:
            continue
        # Check the frame convention against the unmodified reset pose.
        fk = (base * pin.get_link_pose(link.index)).to_transformation_matrix()
        if not np.allclose(fk, link.entity_pose.to_transformation_matrix(), atol=1e-4):
            raise RuntimeError("Forward kinematics differ from the reset frame")
        local = []
        meshes[link.name] = []
        for shape in shapes:
            vertices = shape.get_vertices().astype(float) * shape.get_scale()
            pose = shape.get_local_pose().to_transformation_matrix()
            local.append(vertices @ pose[:3, :3].T + pose[:3, 3])
            if aperture_mm is not None:
                meshes[link.name].append(convex(local[-1], shape.get_triangles()))
        links[link.index] = np.concatenate(local)
    if len(links) != 11:
        raise ValueError("Expected a base, seven links, a hand and two fingers")
    boxes = {}
    for key, q in solutions.items():
        if aperture_mm is not None:
            q = q.copy()
            q[7:] = finger
        pin.compute_forward_kinematics(q)
        if aperture_mm is not None:
            a, b = (pin.get_link_pose(i).p for i in fingers)
            if abs(np.linalg.norm(a - b) * 1000 - aperture_mm) > 0.001:
                raise RuntimeError("Finger FK does not match the specified aperture")
        faces = []
        objects = []
        for (index, vertices), shapes in zip(
            links.items(), meshes.values(), strict=True
        ):
            pose = (base * pin.get_link_pose(index)).to_transformation_matrix()
            points = vertices @ pose[:3, :3].T + pose[:3, 3]
            faces.append([points.min(axis=0), points.max(axis=0)])
            if aperture_mm is not None:
                objects.append(
                    [fcl.CollisionObject(s, Pose(pose.astype(float))) for s in shapes]
                )
        boxes[key] = (
            np.asarray(faces) if aperture_mm is None else (np.asarray(faces), objects)
        )
    return boxes if aperture_mm is None else (boxes, tuple(meshes))


def axis_gap(left, right):
    import numpy as np

    gap = np.maximum(
        left[:, None, 0] - right[None, :, 1], right[None, :, 0] - left[:, None, 1]
    )
    return gap.max(axis=2)


def separated(left, right, clearance=0.005):
    """Every pair of links must be separated by this much on at least one axis."""
    return bool((axis_gap(left, right) >= clearance).all())


def mesh_clear(left, right, *, mask=None, clearance=0.005):
    import numpy as np
    from mplib.pymp.collision_detection import fcl

    possible = axis_gap(left[0], right[0]) < clearance
    if mask is not None:
        possible &= mask
    request = fcl.DistanceRequest(distance_tolerance=1e-8)
    for i, j in zip(*np.nonzero(possible), strict=True):
        for a, b in itertools.product(left[1][i], right[1][j]):
            gap = fcl.distance(a, b, request).min_distance
            if not np.isfinite(gap) or gap < clearance:
                return False
    return True


def self_clear(arm, solutions, aperture_mm, disabled):
    import numpy as np

    geometry, names = bounds(arm, solutions, aperture_mm=aperture_mm)
    mask = np.triu(np.ones((len(names), len(names)), dtype=bool), 1)
    for i, j in zip(*np.nonzero(mask), strict=True):
        if frozenset((names[i], names[j])) in disabled:
            mask[i, j] = False
    valid = {k for k, pose in geometry.items() if mesh_clear(pose, pose, mask=mask)}
    return geometry, valid


def clearances(poses, robot, left, right, staggered, height):
    """Test geometry only. Never change simulator qpos, drives or time."""
    import os
    from xml.etree import ElementTree

    srdf = (
        Path(os.environ["ROBOTWIN_SOURCE"])
        / "assets/embodiments/franka-panda/panda_stream.srdf"
    )
    disabled = {
        frozenset((e.attrib["link1"], e.attrib["link2"]))
        for e in ElementTree.parse(srdf).iter("disable_collisions")
    }
    for aperture_mm in (0, 40, 80):
        a, valid_a = self_clear(robot.left_entity, left, aperture_mm, disabled)
        b, valid_b = self_clear(robot.right_entity, right, aperture_mm, disabled)
        if aperture_mm == 40:
            staggered[height] = (a, valid_a, b, valid_b)
        checks = []
        for delta in (-100, 100, -200, 200, -300, 300):
            all_pairs = broad = narrow = with_self = 0
            for key in poses:
                x, y, yaw = key
                other = (x + delta, y, yaw)
                if key not in a or other not in b:
                    continue
                all_pairs += 1
                clear = separated(a[key][0], b[other][0])
                broad += int(clear)
                if clear or mesh_clear(a[key], b[other]):
                    narrow += 1
                    with_self += int(key in valid_a and other in valid_b)
            checks.append(
                {
                    "right_minus_left_mm": delta,
                    "joint_limits_met": all_pairs,
                    "inter_arm_aabb": broad,
                    "inter_arm_convex": narrow,
                    "inter_arm_and_srdf_self_convex": with_self,
                }
            )
        yield {
            "jaw_opening_mm": aperture_mm,
            "left_self_clear": len(valid_a),
            "right_self_clear": len(valid_b),
            "pairs": checks,
        }


def alternate_orientations(staggered, grid):
    """Include unequal heights and quarter-turn yaw differences at fixed Y."""
    from collections import Counter, defaultdict

    counts = defaultdict(Counter)
    for (z1, (a, good_a, _, _)), (z2, (_, _, b, good_b)) in itertools.product(
        staggered.items(), repeat=2
    ):
        for delta, key, yaw2 in itertools.product(
            (-100, 100, -200, 200, -300, 300), a, grid["yaw_deg"]
        ):
            x, y, yaw = key
            other = (x + delta, y, yaw2)
            if other not in b:
                continue
            offset = (yaw2 - yaw + 90) % 360 - 90
            row = counts[delta, z2 - z1, offset]
            row["joint_limits_met"] += 1
            if key in good_a and other in good_b and mesh_clear(a[key], b[other]):
                row["clear"] += 1
    return [
        {
            "right_minus_left_mm": dx,
            "height_delta_mm": dz,
            "yaw_delta_deg": angle,
            "joint_limits_met": record["joint_limits_met"],
            "inter_arm_and_srdf_self_convex": record["clear"],
        }
        for (dx, dz, angle), record in sorted(counts.items())
    ]


def pairs(poses, left, right):
    for spacing in (100, 200, 300):
        for sign in (-1, 1):
            available = jointly_reachable = clear = 0
            for key in poses:
                x, y, yaw = key
                other = (x + sign * spacing, y, yaw)
                if other not in poses:
                    continue
                available += 1
                if key in left and other in right:
                    jointly_reachable += 1
                    clear += int(separated(left[key], right[other]))
            yield {
                "right_minus_left_mm": sign * spacing,
                "pose_pairs": available,
                "joint_limits_met": jointly_reachable,
                "inter_arm_aabb_clearance_at_least_5mm": clear,
            }


def diagnostic(env, *, paired=False, clearance=False):
    import numpy as np
    import sapien
    from scipy.spatial.transform import Rotation

    from streamrua.actions.robotwin import _PAD_M, _hand_rotation

    x, y, _ = env.info["limits"]
    grid = {
        "x_mm": list(range(x[0], x[1] + 1, 50)),
        "y_mm": list(range(y[0], y[1] + 1, 50)),
        "z_mm": [50, 150, 250],
        "yaw_deg": [-90, 0, 90, 180],
    }
    robot = env.task.robot
    before = env.state()
    results = []
    staggered = {}
    for z in grid["z_mm"]:
        poses = {}
        for x, y, yaw in itertools.product(grid["x_mm"], grid["y_mm"], grid["yaw_deg"]):
            rot = _hand_rotation(yaw)
            origin = [x / 1000, y / 1000, env.info["table_z_m"] + z / 1000 + _PAD_M]
            poses[x, y, yaw] = sapien.Pose(
                origin, np.roll(Rotation.from_matrix(rot).as_quat(), 1)
            )
        left = reachable(robot.left_entity, poses)
        right = reachable(robot.right_entity, poses)
        row = {
            "z_mm": z,
            "grid_poses": len(poses),
            "left": len(left),
            "right": len(right),
            "both": len(left.keys() & right.keys()),
            "either": len(left.keys() | right.keys()),
        }
        if paired:
            row["pairs"] = list(
                pairs(
                    poses,
                    bounds(robot.left_entity, left),
                    bounds(robot.right_entity, right),
                )
            )
        if clearance:
            row["clearance"] = list(clearances(poses, robot, left, right, staggered, z))
            for side, hits in (("left", left), ("right", right)):
                row[f"{side}_max_y_mm"] = [
                    max((y for x, y, _ in hits if x == column), default=None)
                    for column in grid["x_mm"]
                ]
        results.append(row)
    extra = {}
    if clearance:
        offsets = alternate_orientations(staggered, grid)
        for row in offsets:
            if row["height_delta_mm"] or row["yaw_delta_deg"]:
                continue
            expected = sum(
                pair["inter_arm_and_srdf_self_convex"]
                for result in results
                for width in result["clearance"]
                if width["jaw_opening_mm"] == 40
                for pair in width["pairs"]
                if pair["right_minus_left_mm"] == row["right_minus_left_mm"]
            )
            if expected != row["inter_arm_and_srdf_self_convex"]:
                raise RuntimeError("Equal-height, equal-yaw control differs")
        extra["offsets_at_40mm"] = offsets
    if before != env.state() or env.step != 0:
        raise RuntimeError("Diagnostic changed simulator state")
    return {
        "grid": grid,
        "counts": results,
        "physics_ticks": env.step,
        **extra,
        "scope": (
            "At each common gripper aperture, the FCL narrow phase tests all "
            "PhysX convex pairs whose AABBs lack a 5 mm separating axis. "
            "Self distance excludes pairs disabled in panda_stream.srdf. "
            "The 5 mm threshold applies to both arms and self distances. "
            "Additional rows vary both yaw and height at 40 mm common aperture, "
            "including the equal-yaw and equal-height control. max_y_mm lists "
            "each X column's furthest reachable Y at any sampled yaw. "
            "Forward kinematics run on offline copies with only the finger "
            "joints adjusted. No table, object, trajectory, drive or policy "
            "checks. No joint commands."
        )
        if clearance
        else (
            "Independent static IK with a single initial joint configuration per arm. "
            "The single-arm counts ignore collisions. Optional paired counts test "
            "equal Y, height and yaw with different X. Every cross-arm pair of "
            "collision mesh bounds must have a 5 mm axis-aligned gap. Overlapping "
            "bounds need not mean contact. No self, table, object, trajectory, "
            "drive or policy checks. The simulator receives no joint commands."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument(
        "--clearance",
        action="store_true",
        help="Sweep jaw openings and check convex mesh distances",
    )
    args = parser.parse_args()
    folder = new_dir(args.out, "robotwin-workspace")
    print("Workspace", folder, flush=True)
    try:
        with closing(create(0, folder)) as env:
            result = diagnostic(env, paired=args.paired, clearance=args.clearance)
        save(folder / "report.json", result)
        print(json.dumps(result["counts"], indent=2))
    except Exception as error:
        save(folder / "error.json", {"error": str(error)})
        raise
    finally:
        hashes(folder)


if __name__ == "__main__":
    main()
