"""Streaming model interface for two independent physical Panda arms."""

from __future__ import annotations

from collections import deque

from ...actions.robotwin import _PAD_M
from ...shared.pose6 import ORIENTATION
from ...shared.robotwin.dual_pose import SYNTAX, DualPoseMove
from ...shared.robotwin.environment import capture, projection
from ...shared.robotwin.pose import DualPoseDestination
from .cue import STRIDE, Encoder, TransferCue
from .feedback import SUBSTEPS, Feedback, schema
from .guard import PairCheck
from .layout import FILM, RIM, SEED, TRAY_HALF
from .studio import assets
from .vision import describe

PROTOCOL = f"""Absolute numeric commands, one line each:
{SYNTAX}
L and R select physical robot arms. LR drives both simultaneously.
Unselected arms keep every setpoint including jaw pressure.
XYZ is the pad midpoint in table mm: X [-500,500], Y [-350,300], Z [0,450].
Viewer left is +X, towards the camera +Y, upwards from tabletop Z=0 is +Z.
{ORIENTATION}
Grip 0..100 commands a jaw gap of 0..80 mm. Measured gap may be larger under
load. Grip always specifies the drive. Fingers extend
8.9 mm beyond the midpoint, which is 103.4 mm from the wrist along tool Z.
Ticks are integer 1..120 at 10 Hz. Choose safe speeds and spacing yourself.
Straight XYZ, shortest rotation and gap share a smooth start/stop time law.
Workspace depends on orientation. Beyond ~750 mm horizontal distance from
an arm base, reach is limited. Wrist joint 7 range is ±166 degrees. Palms
span 205 mm along the opening axis and 64 mm across. Wrist housings and
elbows can collide even when fingers clear. Avoid collisions yourself. IK
and nominal arm-arm contact are checked only at 10 Hz endpoints.
An infeasible segment is rejected in full. No path planner or automatic
corrections. Decide how to recover. Sensor surfaces can be occluded."""


class Twin(DualPoseDestination):
    instructions = PROTOCOL

    def __init__(self, task, run_dir):
        super().__init__(task, SEED, run_dir, revision=2, rgbd="single")
        self._cue = TransferCue()
        self._encoders = deque(maxlen=SUBSTEPS // STRIDE)
        self._substep = 0
        self._monitor = None
        try:
            self._guard = PairCheck(self.arms)
            for arm in self.arms:
                registers = arm.task.arm.get_active_joints()[7:]
                arm._opening = sum(float(j.drive_target[0]) for j in registers) / (
                    2 * arm._travel
                )
            self._opening = self.arms[0]._opening
            self._projection = projection(task.film, self._table_z)
            self._projection[:2] *= FILM[0] / task.film.width
            log = self._evidence.original
            for tray in log.bins.values():
                tray.update(inner_half_xy_m=list(TRAY_HALF), rim_m=RIM)
            log.feedback = Feedback(task, run_dir)
            task.on_substep = self._after_solver
        except BaseException:
            self.close()
            raise
        self.info.update(
            task="Midair Handoff",
            layout="two Pandas, one free body, two trays",
            sensor_protocol=PROTOCOL,
            sensor_protocol_revision=9,
            assistance="Calibrated D435 RGB-D, encoders, model-specified 6D poses, "
            "jaw drives and durations. Pinocchio IK and dense Panda drives.",
            ik_validation="preflight",
            pacing="substep",
            joint_feedback=schema(),
            offline_film=True,
            studio_meshes_sha256=assets(),
            film_size=list(FILM),
            film_projection_from_table_m=self._projection.tolist(),
        )

    def parse(self, line: str) -> DualPoseMove:
        return DualPoseMove.parse(line, self.info["limits"])

    def observe(self):
        # The common prompt adds proprioception separately.
        self._sense()
        regions = describe(
            self._rgb, self._depth, self._intrinsic, self._extrinsic, self._table_z
        )
        return "\n".join(
            [
                (
                    "D435 RGB-D 640x480. UV pixels from top left. Visible high-chroma "
                    "surfaces only, table mm. Top XY = visible upper-face rectangle "
                    "center, width × height, angle of width from +X toward +Y."
                ),
                *(regions or ["No visible regions."]),
            ]
        )

    def start(self, move: DualPoseMove):
        previous = self._remaining
        try:
            super().start(move)
            self._guard.check(reversed(self._remaining))
        except BaseException:
            self._remaining = previous
            raise

    def interrupt(self):
        # The last *applied* references live on the two arm drivers. Never
        # advance to a pending endpoint or issue an extra close command.
        self._remaining.clear()

    def _encoder(self, arm):
        # Reconstruct pad position directly from Panda encoders. No access
        # here to the simulator's actors, contacts or the evidence stream.
        body = arm.task.arm
        q = body.qpos.astype(float)
        arm.task.pin.compute_forward_kinematics(q)
        wrist = body.pose * arm.task.pin.get_link_pose(arm.task.hand.index)
        matrix = wrist.to_transformation_matrix().astype(float)
        xyz = matrix[:3, 3] + _PAD_M * matrix[:3, 2]
        drive = sum(float(j.drive_target[0]) for j in body.get_active_joints()[7:])
        return Encoder(
            float(xyz[0]) * 1000,
            (float(xyz[2]) - self._table_z) * 1000,
            float(q[7:9].sum()) * 1000,
            drive * 1000,
        )

    def _after_solver(self):
        self._evidence.substep()
        self._substep += 1
        if self._substep % STRIDE == 0:
            self._encoders.append(tuple(self._encoder(arm) for arm in self.arms))

    def cue(self, version: int, quiet: int, active: bool) -> bool:
        if version != 1:
            return False
        fire = False
        for i, pair in enumerate(self._encoders, 1):
            fire = self._cue.update(pair, active=active and i == len(self._encoders))
        return fire

    def state(self):
        row = super().state()
        log = self._evidence.original.feedback
        if log.count != row["physics_steps"] + 1:
            raise RuntimeError("Missing physical samples")
        row["solver_sha256"] = log.digest.hexdigest()
        row["encoder_samples_50hz_mm"] = [
            [[e.x, e.z, e.gap, e.drive] for e in pair] for pair in self._encoders
        ]
        return row

    def film(self):
        if self._monitor is None:
            self._monitor = self.task.camera(FILM)
        return capture(self.task.scene, self._monitor)
