"""Controllers: turn (measured joints, commanded joints, target) into a joint step dq.

Both controllers in this project implement the same ``Controller`` interface, so apps can swap
them freely:

* ``DLSController``: classical damped-least-squares differential IK (this file).
* ``PolicyController``: the PPO-trained neural network, run in numpy (added in a later task).

How a controller is used, every tick of the control loop::

    dq    = controller.step(q, q_cmd, target)   # small joint step, |dq_i| <= DQ_MAX
    q_cmd = apply_dq(q_cmd, dq, kin)            # add it to the *commanded* joints, clip to limits
    arm.write_q_cmd(q_cmd)                      # the servos chase q_cmd

dq is added to the commanded joints, never to the measured ones. The servos sag under gravity
and lag during motion, so measured != commanded. Accumulating on the command means a persistent
error keeps pushing the command further until the gripper actually gets there, like the integral
term of a PID controller.

Read next: ``obs.py`` and ``env.py`` (the RL side).
"""

from typing import Protocol

import numpy as np

from so101ik.arm import Arm
from so101ik.kinematics import Kinematics, Target

#: Largest allowed joint step per control tick, radians (0.03 rad x 30 Hz = 0.9 rad/s).
#: Shared by both controllers for a fair comparison. Larger = faster but jerkier and closer to
#: the servos' speed limit; smaller = smoother but slower.
DQ_MAX = 0.03

#: Metres of position error that count the same as 1 radian of orientation error. Position and
#: angle errors have different units, so the least-squares problem needs an exchange rate.
#: Larger = orientation matters more relative to position.
ANGLE_SCALE = 0.1

#: Cap on the size of the weighted task error the DLS controller acts on, metres. Far from the
#: goal (or when the goal is out of reach) the linearization J dq ~ e is poor, and a huge e makes
#: the arm chatter near singularities. Clamping e (Buss's "error clamping") fixes that without
#: slowing normal moves, because DQ_MAX already limits speed. Smaller = gentler but slower.
MAX_TASK_ERROR = 0.05

#: Success tolerance on position, metres.
POS_TOL = 0.005

#: Success tolerance on each orientation axis with weight >= 0.5, radians (5 degrees).
ANG_TOL = np.deg2rad(5.0)


class Controller(Protocol):
    """Interface shared by the DLS and policy controllers.

    Attributes:
        kin: The kinematics the controller uses.
    """

    kin: Kinematics

    def step(self, q: np.ndarray, q_cmd: np.ndarray, target: Target) -> np.ndarray:
        """Compute this tick's joint step.

        Args:
            q: Measured joint angles, shape (5,), radians.
            q_cmd: Currently commanded joint angles, shape (5,), radians.
            target: The goal.

        Returns:
            Joint step dq, shape (5,), radians, with |dq_i| <= DQ_MAX.
        """
        ...

    def reset(self) -> None:
        """Clear any internal state (call when switching controllers or starting an episode)."""
        ...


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


def limit_step(dq: np.ndarray) -> np.ndarray:
    """Scale a joint step down (keeping its direction) so no joint moves more than DQ_MAX.

    Scaling the whole vector, rather than clipping each joint separately, keeps the gripper
    moving in the direction the controller asked for.

    Args:
        dq: Joint step, shape (5,), radians.

    Returns:
        Limited joint step, shape (5,), radians.
    """
    biggest = np.max(np.abs(dq))
    if biggest > DQ_MAX:
        return dq * (DQ_MAX / biggest)
    return dq


class DLSController:
    """Weighted damped-least-squares differential IK.

    Each tick, solve for the joint step that best moves the gripper a fraction ``gain`` of the
    way to the target::

        dq = argmin  || W (J dq - gain * e) ||^2  +  damping^2 * || dq ||^2
           = (J^T W^2 J + damping^2 I)^-1  J^T W^2  (gain * e)

    J is the 5x5 task Jacobian at the measured joints, e is the pose error (with its weighted
    size clamped to MAX_TASK_ERROR), and W holds the task weights. With W = I and damping = 0
    this is ordinary Newton/Jacobian-inverse IK. The damping term keeps dq finite near
    singularities (arm fully stretched, for example), at the cost of a slightly slower approach
    there. The weights let orientation give way to position when both can't be met.

    Known limitation (textbook DLS): it only ever moves "downhill" in task error, so from an
    awkward start it can get pinned against a joint limit and stop short of the goal.

    Defaults were picked by a small sweep in simulation (damping 0.05/0.1/0.2, gain 0.3/0.5):
    damping 0.1, gain 0.5 reached the most targets from HOME_Q without chattering.
    """

    def __init__(self, kin: Kinematics, gain: float = 0.5, damping: float = 0.1):
        """Create the controller.

        Args:
            kin: Robot kinematics.
            gain: Fraction of the remaining error to correct per tick (0..1). Higher = faster but
                can overshoot because the servos lag. Lower = slower, smoother.
            damping: Damping factor lambda (in units of the weighted task error per radian).
                Higher = more robust near singularities but slower and less precise.
        """
        self.kin = kin
        self.gain = gain
        self.damping = damping

    def step(self, q: np.ndarray, q_cmd: np.ndarray, target: Target) -> np.ndarray:
        """Compute this tick's joint step (see the class docstring for the math).

        Args:
            q: Measured joint angles, shape (5,), radians.
            q_cmd: Commanded joint angles, shape (5,), radians (unused by DLS).
            target: The goal.

        Returns:
            Joint step dq, shape (5,), radians, |dq_i| <= DQ_MAX.
        """
        J = self.kin.jacobian(q)
        e = self.kin.pose_error(q, target)
        w = task_weights(target)
        weighted_size = np.linalg.norm(w * e)
        if weighted_size > MAX_TASK_ERROR:
            e = e * (MAX_TASK_ERROR / weighted_size)  # same direction, bounded size
        W2 = np.diag(w**2)
        A = J.T @ W2 @ J + self.damping**2 * np.eye(5)
        b = J.T @ W2 @ (self.gain * e)
        return limit_step(np.linalg.solve(A, b))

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
