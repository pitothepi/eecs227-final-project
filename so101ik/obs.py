"""The policy's observation vector: what the neural network "sees" each tick.

This one function is used both during training (``env.py``) and at runtime on the real arm
(``controllers.PolicyController``). Sharing it guarantees the network gets exactly the same
inputs, in the same order, in both places. A mismatch here is the classic silent sim-to-real
bug.

Numpy only (runtime-safe).

Read next: ``env.py``.
"""

import numpy as np

from so101ik.kinematics import Kinematics, Target

#: Length of the observation vector.
OBS_DIM = 23


def policy_obs(
    kin: Kinematics,
    q: np.ndarray,
    q_cmd: np.ndarray,
    target: Target,
    prev_action: np.ndarray,
) -> np.ndarray:
    """Build the policy's observation.

    Layout (23 numbers):

    * ``q`` (5): measured joint angles. Tells the policy where the arm is, and therefore what
      the Jacobian looks like and how close each joint is to its limit.
    * ``q_cmd - q`` (5): how far the servos are from what we've commanded. The policy has no
      memory, so it can't know this otherwise. It reveals gravity sag and servo lag.
    * pose error (5): ``[dx, dy, dz, dpitch, droll]`` to the target.
    * ``[w_pitch, w_roll, speed]`` (3): how much each angle matters, and the speed fraction
      (its actions are scaled by the speed limit, so it needs to know how big a step is).
    * ``prev_action`` (5): the last action, so the policy can keep its motion smooth.

    No scaling happens here: SB3's ``VecNormalize`` learns per-entry mean/std during training,
    and the exported policy applies the same normalization at runtime.

    Args:
        kin: Robot kinematics.
        q: Measured joint angles, shape (5,), radians.
        q_cmd: Commanded joint angles, shape (5,), radians.
        target: The goal.
        prev_action: Previous policy action, shape (5,), in [-1, 1] (dq / step_limit).

    Returns:
        Observation, shape (OBS_DIM,), float32.
    """
    return np.concatenate([
        q,
        q_cmd - q,
        kin.pose_error(q, target),
        [target.w_pitch, target.w_roll, target.speed],
        prev_action,
    ]).astype(np.float32)
