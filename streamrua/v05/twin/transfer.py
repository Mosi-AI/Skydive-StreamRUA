"""One physical clock, generalized IK, and native Panda drive semantics."""

from __future__ import annotations

import numpy as np
import sapien
from PIL import Image

from ...actions.robotwin import _PAD_M
from ...shared.robotwin.control import Interval
from ...shared.robotwin.dual_env import DualDestination
from ...shared.robotwin.pose import PoseArm, angles
from ...shared.robotwin.vision import head_rgbd
from ..evidence import now
from .feedback import ARMS, SUBSTEPS
from .guard import PairCheck
from .layout import FILM
from .profile import curve, join, path
from .samples import Recorder, schema
from .showcase import HZ, SEEDS, Cue, Reading, compatible, parts, protocol, read_action


def _origin(arm):
    xyz, _ = arm._tcp()
    wrist = arm.task.hand.entity_pose.to_transformation_matrix()
    return xyz, wrist[:3, :3].astype(float), arm._opening


def _track(arm, move, origin, phases, initial):
    if move is None:
        return [arm.held()] * len(phases)
    xyz, matrix, opening = origin
    task = arm.task
    previous = initial
    ticks = []
    for index, u in enumerate(phases, 1):
        pad, attitude = path(move, xyz, matrix, u)
        wrist = pad - _PAD_M * attitude.as_matrix()[:, 2]
        wrist[2] += arm._table_z
        goal = sapien.Pose(wrist, np.roll(attitude.as_quat(), 1))
        q, ok, error = task.pin.compute_inverse_kinematics(
            task.hand.index,
            task.arm.pose.inv() * goal,
            previous,
            eps=2e-6,
            dt=0.7,
            max_iterations=80,
        )
        if not (
            ok
            and np.isfinite(q).all()
            and np.isfinite(error).all()
            and np.all((task.limits[:, 0] <= q[:7]) & (q[:7] <= task.limits[:, 1]))
        ):
            raise ValueError(
                f"Unreachable {arm.side} wrist at segment tick {index}. IK residual {error}"
            )
        gap = opening + float(u) * (move.grip / 100 - opening)
        ticks.append(Interval(previous[:7].copy(), q[:7].copy(), gap))
        previous = q
    return ticks


class DualExecutor(DualDestination):
    """Numeric two-arm executor shared by legacy and native RoboTwin scenes."""
    arm_type = PoseArm
    team = True

    def _sense(self):
        # Prime the native sensor once, without sending truth observations to
        # the model. Subsequent captures belong exclusively to LiveCamera.
        if self._frame is not None:
            return
        if self.step:
            raise RuntimeError("Use LiveCamera for streaming observations")
        start = now()
        self._rgb, self._depth, self._intrinsic, self._extrinsic = head_rgbd(self.task)
        self.first_exposure = (start, now())
        bank = self.task.cameras
        if not (
            np.array_equal(self._rgb, bank.get_rgb()["head_camera"]["rgb"])
            and np.array_equal(self._depth, bank.get_depth()["head_camera"]["depth"])
        ):
            raise ValueError("Unexpected native D435 pixel conversion")
        self._frame = Image.fromarray(self._rgb)

    def _after_solver(self):
        self._evidence.substep()
        stamps = self._evidence.original._times
        if len(stamps) == 1:
            self.first_ns = stamps[0]

    def remaining(self):
        return len(self._remaining) / HZ

    @staticmethod
    def duration(prev_move, move):
        return move.ticks / HZ

    def compatible(self, move):
        return compatible(move, [100 * arm._opening for arm in self.arms])

    def _plan(self, move, origins, phases, *, resume=False):
        tracks = []
        for arm, command, origin in zip(self.arms, parts(move), origins, strict=True):
            q = arm.task.arm.qpos.astype(float)
            if resume:
                q[:7] = arm.target
            tracks.append(_track(arm, command, origin, phases[1:], q))
        pairs = list(zip(*tracks, strict=True))
        if self.guard:
            self.guard.check(pairs)
        return pairs[::-1]

    def start(self, move):
        move.validate(self.info["limits"])
        if not self.team and parts(move)[1] is not None:
            raise ValueError("Right arm parked")
        origins = [_origin(arm) for arm in self.arms]
        slope = 0.0
        if self.continuation and self.continuation[0] == move and not self._remaining:
            slope = self.continuation[1]
        phases, rates = curve(move.ticks, slope)
        candidate = self._plan(move, origins, phases)
        # All checks precede any mutation of the active schedule or drives.
        previous = self.move if self._remaining else self.cut
        self.task.initial_velocity = {}
        if previous is not None:
            for arm, old, new in zip(
                self.arms, parts(previous), parts(move), strict=True
            ):
                if old is not None and new is not None:
                    self.task.initial_velocity[arm.side] = arm.task.arm.qvel[
                        :7
                    ].tolist()
        self.task.transition_step = 0
        self._remaining = candidate
        self.origins, self.move = origins, move
        self.phases, self.rates = phases, rates
        self.phase = 0.0
        self.cut = self.continuation = None

    def preview(self, move):
        # Only the time parameter of the current straight line may change.
        # A preview never causes an action to start.
        left = len(self._remaining)
        if left < 3:
            self.continuation = None
            return False
        slopes = join(self.origins, self.move, move)
        if not slopes and self.continuation is None:
            return False
        try:
            phases, rates = curve(
                left, self.rates[-left - 1], slopes[0] if slopes else 0.0, self.phase
            )
            candidate = self._plan(
                self.move, self.origins, phases, resume=self.phase > 0
            )
        except ValueError:
            self.continuation = None
            return False
        self.phases, self.rates, self._remaining = phases, rates, candidate
        self.continuation = (move, slopes[1]) if slopes else None
        return bool(slopes)

    def interrupt(self):
        self.cut = self.move if self._remaining else None
        self._remaining.clear()
        self.task.initial_velocity = None
        self.continuation = None

    def hold(self):
        self.continuation = self.cut = None
        self.task.initial_velocity = None
        super().hold()

    def _advance(self, ticks):
        if self.team:
            super()._advance(ticks)
        else:
            # Preserve the original single-arm executor. Never issue a right
            # gripper or joint drive in the parked-arm layout.
            left = ticks[0]
            self._drive(left.start, left.target, left.opening)
            self.arms[0].target = left.target
            self.arms[0]._opening = left.opening
            self._action["hold"] = left.hold
            self._action = {"left": self._action, "right": None}

    def tick(self):
        initial = self.task.initial_velocity
        try:
            done = super().tick()
            self.phase = float(self.phases[-len(self._remaining) - 1])
            if initial:
                if self.task.transition_step != SUBSTEPS:
                    raise RuntimeError("Incomplete drive transition")
                for side, values in initial.items():
                    self._action[side]["qd_initial"] = values
            return done
        finally:
            self.task.initial_velocity = None

    def status(self):
        return "Segment finished. Drive applied for its full duration. Check the latest measurements."

    def state(self):
        row = super().state()
        if self.monitor.count != row["physics_steps"] + 1:
            raise ValueError("Missing physical samples")
        for arm, side in zip(self.arms, ARMS, strict=True):
            row[("" if side == "left" else "right_") + "tool_rpy_deg"] = angles(arm)
        return dict(
            row,
            first_solver_ns=self.first_ns,
            solver_sha256=self.monitor.digest.hexdigest(),
            phase=self.phase,
        )


class Transfer(DualExecutor):
    def __init__(self, task, root, key):
        from .studio import assets

        super().__init__(task, SEEDS[key], root, revision=2, rgbd="single")
        try:
            self.key = key
            self.team = key == "team"
            self.speaker = Cue(self.team)
            self.guard = PairCheck(self.arms) if self.team else None
            self.instructions = protocol(self.team)
            self._projection[:2] *= FILM[0] / task.film.width
            self.monitor = Recorder(task, root)
            self._evidence.original.feedback = self.monitor
            self.first_ns = None
            task.on_substep = self._after_solver
            self.move = self.continuation = self.cut = None
            self.phase = 0.0
            self.info.update(
                task="Two-arm division of labor"
                if self.team
                else "Change the destination",
                dual_arm=self.team,
                team=self.team,
                layout="common workspace v1" if self.team else "left workspace v1",
                sensor_protocol=self.instructions,
                sensor_protocol_revision=10,
                move_syntax="MOVE6 or MOVE, optional GUARD prefix handled by session",
                ik_validation="preflight",
                pacing="substep",
                velocity_profile="monotone Hermite phase, balanced feed-forward on replacement",
                joint_feedback=schema(),
                offline_film=True,
                studio_meshes_sha256=assets(),
                film_size=list(FILM),
                film_projection_from_table_m=self._projection.tolist(),
            )
        except BaseException:
            self.close()
            raise

    def parse(self, line):
        return read_action(line, self.key)

    def proprioception(self):
        return super().proprioception() if self.team else self.arms[0].readings()

    def cue(self, version, quiet, active):
        readings = []
        for arm in self.arms:
            xyz, _ = arm._tcp()
            readings.append(
                Reading(
                    1000 * xyz[0],
                    1000 * xyz[2],
                    arm._jaw_mm(),
                    2000 * arm._travel * arm._opening,
                )
            )
        return self.speaker.due(readings, version, quiet, active)
