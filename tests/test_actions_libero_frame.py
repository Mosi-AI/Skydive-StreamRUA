"""Frame, rotation and opening conventions for standard LIBERO's Panda."""

import math
import os
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from streamrua.actions.libero_frame import (
    Calibration,
    OfficialPose,
    TablePose,
    calibrate,
    grip_to_pct,
    pct_to_grip,
    shown_angles,
    to_official,
    to_table,
    tool_rotation,
    width_to_grip,
)


def close(actual, expected, tol=1e-10):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)


@pytest.fixture
def frame():
    return Calibration([-600, 0, 0], np.eye(3), [0, 0, -3.6])


@pytest.mark.parametrize(
    ("angles", "approach", "closing"),
    [
        ((0, 0, 0), [1, 0, 0], [0, 1, 0]),
        ((0, 90, 0), [0, 1, 0], [-1, 0, 0]),
        ((0, 0, 90), [1, 0, 0], [0, 0, 1]),
        ((90, 0, 0), [0, 0, -1], [0, 1, 0]),
        ((90, 90, 0), [0, 0, -1], [-1, 0, 0]),
        ((90, 0, 90), [0, 0, -1], [1, 0, 0]),
        ((-90, 0, 90), [0, 0, 1], [-1, 0, 0]),
    ],
)
def test_panda_tool_axes_and_rotating_pad_offset(frame, angles, approach, closing):
    pose = OfficialPose(0.4, 0.1, 0.2, *angles, 0.437)
    table = to_table(pose, frame)
    close(table.rotation[:, 0], closing)
    close(table.rotation[:, 1], np.cross(approach, closing))
    close(table.rotation[:, 2], approach)
    close(table.xyz_mm, [-200, 100, 200] - 3.6 * np.array(approach))
    assert table.opening_pct == pytest.approx(43.7)
    restored = to_official(table, frame, near=pose)
    close(restored.xyz, pose.xyz)
    close(restored.angles, pose.angles)
    assert restored.grip == pytest.approx(pose.grip)


def test_camera_points_have_no_hand_offset():
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    frame = Calibration([10, -50, -80], rot, [1, -2, 3])
    xyz = np.array([[[0.1, 0.3, 0.5], [0.0, 0.0, 0.0]]])
    mm = frame.arm_to_table(xyz)
    close(mm, [[[-290, 50, 420], [10, -50, -80]]])
    close(frame.table_to_arm(mm), xyz)
    close(frame.table_to_arm(mm[0, 0]), xyz[0, 0])


@pytest.mark.parametrize(
    "pitch", [-123, -90, -89.99999999, 3, 86, 90, 90.00000001, 124]
)
def test_arbitrary_base_and_nonzero_roll_are_lossless(pitch):
    rng = np.random.default_rng(31)
    for _ in range(15):
        base = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
        frame = Calibration(rng.normal(size=3) * 400, base, rng.normal(size=3) * 5)
        yaw, roll = rng.uniform(-179, 179, size=2)
        pose = OfficialPose(*rng.normal(size=3), pitch, yaw, roll, rng.uniform())
        table = to_table(pose, frame)
        # The independent fixed-axis form first turns about X, then Y, then Z.
        tool = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True).as_matrix()
        close(table.rotation, base @ tool[:, [1, 2, 0]])
        for near in (None, pose.angles, pose):
            restored = to_official(table, frame, near)
            close(tool_rotation(*restored.angles), tool)
            close(restored.xyz, pose.xyz)
            if near is not None and abs(abs(pitch) - 90) > 0.001:
                close(restored.angles, pose.angles)
            close(to_table(restored, frame).xyz_mm, table.xyz_mm)


def test_display_folding_and_inversion_are_separate(frame):
    p = OfficialPose(0.12, 0.02, 0.13, 86, 18, 43, 0.25)
    assert shown_angles(p) == (86, -25, 0)
    close(to_official(to_table(p, frame), frame).angles, p.angles)
    p = OfficialPose(*p.xyz, -90, 18, 43, p.grip)
    close(to_official(to_table(p, frame), frame).angles, [-90, 61, 0])
    p = OfficialPose(*p.xyz, 120, 30, -45, p.grip)
    assert shown_angles(p) == (60, -150, 135)
    assert shown_angles(p, near=p) == (120, 30, -45)


def test_opening_units_and_limits():
    for value in (0, 0.057, 0.5, 0.8125, 1):
        assert pct_to_grip(grip_to_pct(value)) == pytest.approx(value)
        assert width_to_grip(0.08 * value) == pytest.approx(value)
    assert width_to_grip(-0.0001) == 0
    assert width_to_grip(0.0801) == 1
    for invalid in (-0.01, 1.01, math.nan, math.inf, False, "open"):
        with pytest.raises(ValueError):
            grip_to_pct(invalid)


def test_invalid_geometry_fails_before_conversion(frame):
    for matrix in (np.ones((3, 3)), np.diag([-1, 1, 1]), np.eye(4), np.eye(3) * np.nan):
        with pytest.raises(ValueError):
            TablePose([0, 0, 0], matrix, 10)
    with pytest.raises(ValueError):
        OfficialPose(0, 0, 0, 90, 0, math.inf, 0)
    with pytest.raises(ValueError):
        TablePose([0, 0, 0], np.eye(3), 101)
    with pytest.raises(ValueError):
        frame.arm_to_table([0, 0])
    with pytest.raises(ValueError):
        frame.table_to_arm([0, 0, math.nan])


@pytest.mark.parametrize("prefix", ["gripper0_", "gripper0_right_"])
def test_calibration_reads_only_robot_and_freezes_arrays(prefix):
    base = np.array([0.1, -0.2, 0.65])
    rot = Rotation.from_rotvec([0.7, 0.5, 0.9]).as_matrix()
    site = np.array([0.45, 0.05, 0.9])
    axes = Rotation.from_rotvec([1.6, 0.3, -0.2]).as_matrix()
    pad = site + axes @ [0.0005, 0.0, -0.0036]
    data = SimpleNamespace(
        get_body_xpos={"robot0_base": base}.__getitem__,
        get_body_xmat={"robot0_base": rot}.__getitem__,
        get_site_xpos={prefix + "grip_site": site}.__getitem__,
        get_site_xmat={prefix + "grip_site": axes}.__getitem__,
        get_geom_xpos={
            prefix + "finger1_pad_collision": pad - axes[:, 0] * 0.03,
            prefix + "finger2_pad_collision": pad + axes[:, 0] * 0.03,
        }.__getitem__,
    )
    cal = calibrate(SimpleNamespace(data=data), table_z_m=0.7, gripper_prefix=prefix)
    expected = rot.copy()
    base.fill(0)
    rot.fill(0)
    close(cal.base_rotation, expected)
    close(cal.base_xyz_mm, [100, -200, -50])
    close(cal.pad_offset_mm, [0.5, 0.0, -3.6])
    with pytest.raises(ValueError):
        cal.pad_offset_mm[0] = 1


@pytest.mark.skipif(
    os.getenv("MUJOCO_GL") != "osmesa" or not os.getenv("LIBERO_CONFIG_PATH"),
    reason="Source tools/libero_env.sh for the native CPU calibration",
)
def test_native_panda_site_and_pad_agree():
    from streamrua.physics import SETTLE, make_scene

    _, env = make_scene(0)
    with closing(env):
        env.reset()
        for _ in range(SETTLE):
            env.step(np.array([0.0] * 6 + [-1.0]))
        cal = calibrate(env.sim)
        d = env.sim.data
        close(cal.base_xyz_mm, [-600, 0, 0])
        close(cal.base_rotation, np.eye(3))
        close(cal.pad_offset_mm, [0, 0, -3.6], 0.001)
        site = d.get_site_xpos("gripper0_grip_site")
        axes = d.get_site_xmat("gripper0_grip_site")
        left, right = (
            d.get_geom_xpos(f"gripper0_finger{i}_pad_collision") for i in (1, 2)
        )
        width = d.get_joint_qpos("gripper0_finger_joint1") - d.get_joint_qpos(
            "gripper0_finger_joint2"
        )
        table = TablePose((left + right) * 500, axes, 100 * width_to_grip(width))
        official = to_official(table, cal)
        close(official.xyz, site - d.get_body_xpos("robot0_base"))
        close(tool_rotation(*official.angles), axes[:, [2, 0, 1]])
        close(to_table(official, cal).xyz_mm, table.xyz_mm)
        assert official.grip == pytest.approx(width / 0.08)
