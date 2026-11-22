"""Controllers: turn (measured joints, commanded joints, target) into a joint step dq.

All controllers in this project implement the same ``Controller`` interface, so apps can swap
them freely:

* ``DLSController(preset="naive")``: plain Jacobian pseudo-inverse IK, as taught in class.
* ``DLSController(preset="tuned")``: damped least squares with error clamping (robust version).
* ``PolicyController``: the PPO-trained neural network, run in numpy (added in a later task).

How a controller is used, every tick of the control loop::

    dq    = controller.step(q, q_cmd, target)   # small joint step, |dq_i| <= step_limit(target)
    q_cmd = apply_dq(q_cmd, dq, kin)            # add it to the *commanded* joints, clip to limits
    arm.write_q_cmd(q_cmd)                      # the servos chase q_cmd

dq is added to the commanded joints, never to the measured ones. The servos sag under gravity
and lag during motion, so measured != commanded. Accumulating on the command means a persistent
error keeps pushing the command further until the gripper actually gets there, like the integral
term of a PID controller.

Read next: ``loop.py`` (the control loop) and ``obs.py`` / ``env.py`` (the RL side).
"""

from typing import Protocol

import numpy as np

from so101ik.arm import CONTROL_HZ, Arm
from so101ik.kinematics import Kinematics, Target

#: Fastest any joint may move, rad/s, at Target.speed = 1. The STS3215 servo is specced at about
#: 4.7 rad/s with no load. 3.0 leaves headroom for gravity load. Larger = faster moves but a
#: bigger sim-to-real gap (servo lag, torque saturation); smaller = gentler.
MAX_JOINT_SPEED = 3.0

#: Metres of position error that count the same as 1 radian of orientation error. Position and
#: angle errors have different units, so the least-squares problem needs an exchange rate.
#: Larger = orientation matters more relative to position.
ANGLE_SCALE = 0.1

#: DLS settings. "naive" is the textbook pseudo-inverse: no damping, no error clamp. It shows the
#: classic failures (flailing/chattering near singularities). "tuned" adds damping (lambda) and
#: Buss's error clamping. Picked by a sweep in simulation (damping 0.05/0.1/0.2, gain 0.3/0.5):
#: these reached the most targets from HOME_Q without chattering.
#:   damping: lambda, in units of weighted task error per radian. Higher = more robust near
#:            singularities, but slower and less precise there.
#:   max_task_error: cap on the weighted error size the controller acts on, metres (None = no
#:            cap). Far from the goal, or when it's out of reach, J dq ~ e is a poor
#:            approximation and a huge e makes the arm chatter near singularities.
DLS_PRESETS = {
    "naive": {"damping": 0.0, "max_task_error": None},
    "tuned": {"damping": 0.1, "max_task_error": 0.05},
}

#: Success tolerance on position, metres.
POS_TOL = 0.005

#: Success tolerance on each orientation axis with weight >= 0.5, radians (5 degrees).
ANG_TOL = np.deg2rad(5.0)


class Controller(Protocol):
    """Interface shared by all controllers.

    Attributes:
        kin: The kinematics the controller uses.
    """

    kin: Kinematics

    def step(self, q: np.ndarray, q_cmd: np.ndarray, target: Target) -> np.ndarray:
        """Compute this tick's joint step.

        Args:
            q: Measured joint angles, shape (5,), radians.
            q_cmd: Currently commanded joint angles, shape (5,), radians.
            target: The goal (including its speed fraction).

        Returns:
            Joint step dq, shape (5,), radians, with |dq_i| <= step_limit(target).
        """
        ...

    def reset(self) -> None:
        """Clear any internal state (call when switching controllers or starting an episode)."""
        ...


def step_limit(target: Target) -> float:
    """Largest joint step allowed this tick, radians.

    Args:
        target: The goal; its ``speed`` (0..1] scales the limit.

    Returns:
        ``target.speed * MAX_JOINT_SPEED / CONTROL_HZ``, radians per tick.
    """
    return target.speed * MAX_JOINT_SPEED / CONTROL_HZ


def limit_step(dq: np.ndarray, max_step: float) -> np.ndarray:
    """Scale a joint step down (keeping its direction) so no joint moves more than max_step.

    Scaling the whole vector, rather than clipping each joint separately, keeps the gripper
    moving in the direction the controller asked for.

    Args:
        dq: Joint step, shape (5,), radians.
        max_step: Largest allowed |dq_i|, radians.

    Returns:
        Limited joint step, shape (5,), radians.
    """
    biggest = np.max(np.abs(dq))
    if biggest > max_step:
        return dq * (max_step / biggest)
    return dq


def apply_dq(q_cmd: np.ndarray, dq: np.ndarray, kin: Kinematics) -> np.ndarray:
    """Add a joint step to the commanded joints and clip to the joint limits.

    Args:
        q_cmd: Commanded joint angles, shape (5,), radians.
        dq: Joint step, shape (5,), radians.
        kin: Kinematics (for the joint limits).

    Returns:
        New commanded joint angles, shape (5,), radians.
    """
    return np.clip(q_cmd + dq, kin.q_lo, kin.q_hi)


def task_weights(target: Target) -> np.ndarray:
    """Per-row weights of the task error: position always counts, orientation per the target.

    Args:
        target: The goal (its w_pitch and w_roll are used).

    Returns:
        Weights ``[1, 1, 1, ANGLE_SCALE * w_pitch, ANGLE_SCALE * w_roll]``, shape (5,).
    """
    return np.array([1.0, 1.0, 1.0, ANGLE_SCALE * target.w_pitch, ANGLE_SCALE * target.w_roll])


def within_tolerance(err: np.ndarray, target: Target) -> bool:
    """Whether a pose error counts as success: position within POS_TOL, and each orientation
    axis with weight >= 0.5 within ANG_TOL.

    Args:
        err: Pose error ``[dx, dy, dz, dpitch, droll]``, shape (5,); metres, radians.
        target: The goal (its weights decide which angles are checked).

    Returns:
        True if within tolerance.
    """
    if np.linalg.norm(err[:3]) > POS_TOL:
        return False
    if target.w_pitch >= 0.5 and abs(err[3]) > ANG_TOL:
        return False
    if target.w_roll >= 0.5 and abs(err[4]) > ANG_TOL:
        return False
    return True


class DLSController:
    """Weighted (damped) least-squares differential IK.

    Each tick, solve for the joint step that best moves the gripper a fraction ``gain`` of the
    way to the target::

        dq = argmin  || W (J dq - gain * e) ||^2  +  lambda^2 * || dq ||^2
           = (J^T W^2 J + lambda^2 I)^-1  J^T W^2  (gain * e)

    J is the 5x5 task Jacobian at the measured joints, e is the pose error, and W holds the task
    weights. With lambda = 0 this is the plain weighted pseudo-inverse ``dq = pinv(W J) W gain e``
    (the "naive" preset): exact far from singularities, but its gain in a direction with singular
    value sigma is 1/sigma, which explodes as the arm approaches a singularity (fully stretched,
    for example). Damping turns that gain into sigma / (sigma^2 + lambda^2), which stays bounded
    by 1 / (2 lambda). The weights let orientation give way to position when both can't be met.

    Known limitation of both presets: they only ever move "downhill" in task error, so from an
    awkward start they can get pinned against a joint limit and stop short of the goal.
    """

    def __init__(self, kin: Kinematics, preset: str = "tuned", gain: float = 0.5):
        """Create the controller.

        Args:
            kin: Robot kinematics.
            preset: A key of DLS_PRESETS: "naive" or "tuned".
            gain: Fraction of the remaining error to correct per tick (0..1). Higher = faster but
                can overshoot because the servos lag. Lower = slower, smoother.
        """
        self.kin = kin
        self.preset = preset
        self.gain = gain
        self.damping = DLS_PRESETS[preset]["damping"]
        self.max_task_error = DLS_PRESETS[preset]["max_task_error"]

    def step(self, q: np.ndarray, q_cmd: np.ndarray, target: Target) -> np.ndarray:
        """Compute this tick's joint step (see the class docstring for the math).

        Args:
            q: Measured joint angles, shape (5,), radians.
            q_cmd: Commanded joint angles, shape (5,), radians (unused by DLS).
            target: The goal.

        Returns:
            Joint step dq, shape (5,), radians, |dq_i| <= step_limit(target).
        """
        J = self.kin.jacobian(q)
        e = self.kin.pose_error(q, target)
        w = task_weights(target)
        if self.max_task_error is not None:
            weighted_size = np.linalg.norm(w * e)
            if weighted_size > self.max_task_error:
                e = e * (self.max_task_error / weighted_size)  # same direction, bounded size
        if self.damping == 0.0:
            # Plain pseudo-inverse. W J is rank-deficient when orientation weights are 0, and
            # pinv then picks the smallest joint step that does the job.
            dq = np.linalg.pinv(w[:, None] * J) @ (w * self.gain * e)
        else:
            W2 = np.diag(w**2)
            A = J.T @ W2 @ J + self.damping**2 * np.eye(5)
            dq = np.linalg.solve(A, J.T @ W2 @ (self.gain * e))
        return limit_step(dq, step_limit(target))

    def reset(self) -> None:
        """DLS has no internal state."""


def run_to_target(arm: Arm, controller: Controller, target: Target, ticks: int) -> dict:
    """Run a controller on an arm toward one fixed target (helper for tests and evaluation).

    The command starts at the measured joints, so the arm doesn't jump.

    Args:
        arm: The arm to drive.
        controller: The controller to use.
        target: The goal.
        ticks: Number of control ticks to run.

    Returns:
        Dict of arrays, one row per tick: ``"q"`` measured joints (T, 5), ``"q_cmd"`` commanded
        joints (T, 5), ``"err"`` pose error after the tick (T, 5).
    """
    kin = controller.kin
    controller.reset()
    q_cmd = arm.read_q()
    log = {"q": [], "q_cmd": [], "err": []}
    for _ in range(ticks):
        q = arm.read_q()
        q_cmd = apply_dq(q_cmd, controller.step(q, q_cmd, target), kin)
        arm.write_q_cmd(q_cmd)
        q_after = arm.read_q()
        log["q"].append(q_after)
        log["q_cmd"].append(q_cmd)
        log["err"].append(kin.pose_error(q_after, target))
    return {key: np.array(rows) for key, rows in log.items()}
