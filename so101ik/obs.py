"""The policy's observation vector: what the neural network "sees" each tick.

This one function is used both during training (``env.py``) and at runtime on the real arm
(``controllers.PolicyController``). Sharing it guarantees the network gets exactly the same
inputs, in the same order, in both places. A mismatch here is the classic silent sim-to-real
bug.

There are six named layouts (the one a policy was trained with is saved alongside it):

* ``base`` (23 numbers): joints, command gap, pose error, weights/speed, previous action.
* ``fine`` (28): base + a magnified view of the pose error near the target (as in PolicyIK).
* ``fine_vel`` (33): fine + joint velocity.
* ``multi`` (33): fine + a second, wider magnified view (8 cm), so the 2–6 cm band where v3
  oscillated is visible too (the 1 cm channel is saturated there).
* ``multi_w`` (33): multi, but the pitch and roll errors (raw and both tanh views) are
  multiplied by their weights. So an angle the target doesn't care about reads 0, and "every
  error entry is zero" means "the task is done". The zero-bias policy (v12 on) needs that: it
  outputs exactly 0 when the error entries are zero.
* ``multi_w_fine`` (38): multi_w + a third, finer magnified view (2 mm, 1 degree), weighted like
  the rest. Inspired by PolicyIK's 0.5 mm channel, but kept above the ~1.2 mm of noise that
  training's joint-reading noise puts on the error input.

Numpy only (runtime-safe).

Read next: ``env.py``.
"""

import numpy as np

from so101ik.arm import CONTROL_HZ
from so101ik.kinematics import Kinematics, Target

#: Observation layouts, in order of how much they add (see the module docstring).
OBS_LAYOUTS = ("base", "fine", "fine_vel", "multi", "multi_w", "multi_w_fine")

#: Position error at which the fine channel reaches tanh(1) ~ 0.76, metres. The fine channel is
#: steep inside ~1 cm and saturates beyond. Smaller = sharper close in, blind sooner.
FINE_POS_SCALE = 0.01

#: The same for the pitch/roll errors, radians (~3 degrees).
FINE_ANGLE_SCALE = 0.05

#: Scales of the wider "multi" channel: position (m) and angles (rad, ~15 degrees). v3's policies
#: oscillated 2-6 cm from the target, where the 1 cm channel reads a constant ~1.
MID_POS_SCALE = 0.08
MID_ANGLE_SCALE = 0.25

#: Scales of the finer "multi_w_fine" channel: position (m) and angles (rad, ~1 degree). Smaller =
#: sharper in the last millimetre, but below ~1.2 mm (the error noise from env.OBS_NOISE) the
#: channel would mostly read noise during training, unless the env measures the error on the
#: noise-free joints (``ReachEnv(clean_error=True)``, v29 on).
FINER_POS_SCALE = 0.002
FINER_ANGLE_SCALE = 0.0175


def obs_dim(layout: str) -> int:
    """Length of the observation vector for a layout (see OBS_LAYOUTS)."""
    dims = {
        "base": 23,
        "fine": 28,
        "fine_vel": 33,
        "multi": 33,
        "multi_w": 33,
        "multi_w_fine": 38,
    }

    return dims[layout]


def error_indices(layout: str) -> np.ndarray:
    """Positions of the pose-error entries in the observation: the raw error and its tanh views.

    These are exactly the entries that are zero when the gripper is on the target. The
    zero-bias policy (``zero_bias.py``) uses them to compute "what would I output at zero
    error?" and subtracts it. Joints, the command gap, weights, speed, the previous action and
    joint velocity are not error entries.

    Args:
        layout: One of OBS_LAYOUTS.

    Returns:
        Indices into the observation, ascending, int array.
    """
    raw_error = list(range(10, 15))   # [dx, dy, dz, dpitch, droll], after q and q_cmd - q
    fine = list(range(23, 28))        # tanh(error / fine scale), after prev_action
    mid = list(range(28, 33))         # tanh(error / mid scale), "multi" only
    finer = list(range(33, 38))       # tanh(error / finer scale), "multi_w_fine" only

    indices = {
        "base": raw_error,
        "fine": raw_error + fine,
        "fine_vel": raw_error + fine,  # its 28-32 is joint velocity
        "multi": raw_error + fine + mid,
        "multi_w": raw_error + fine + mid,
        "multi_w_fine": raw_error + fine + mid + finer,
    }

    return np.array(indices[layout])


def policy_obs(
    kin: Kinematics,
    q: np.ndarray,
    q_cmd: np.ndarray,
    target: Target,
    prev_action: np.ndarray,
    q_prev: np.ndarray | None = None,
    layout: str = "base",
    q_error: np.ndarray | None = None,
) -> np.ndarray:
    """Build the policy's observation.

    Base layout (23 numbers):

    * ``q`` (5): measured joint angles. Tells the policy where the arm is, and therefore what
      the Jacobian looks like and how close each joint is to its limit.
    * ``q_cmd - q`` (5): how far the servos are from what we've commanded. The policy has no
      memory, so it can't know this otherwise. It reveals gravity sag and servo lag.
    * pose error (5): ``[dx, dy, dz, dpitch, droll]`` to the target.
    * ``[w_pitch, w_roll, speed]`` (3): how much each angle matters, and the speed fraction
      (its actions are scaled by the speed limit, so it needs to know how big a step is).
    * ``prev_action`` (5): the last action, so the policy can keep its motion smooth.

    ``fine`` adds (5): ``tanh(error / scale)``, a magnified view of the pose error. The raw error
    gets normalized by its typical size during training (~10 cm), so a 3 mm error reaches the
    network as ~0.03: too small to act on precisely. Here 3 mm becomes ~0.29. Because it
    saturates at +/-1 far away, the normalization can't shrink it back down.

    ``fine_vel`` also adds (5): joint velocity ``(q - q_prev) * CONTROL_HZ``, from two measured
    readings (so the real arm computes it the same way). Lets the policy see how fast it's
    arriving, so it can brake instead of overshooting.

    Args:
        kin: Robot kinematics.
        q: Measured joint angles, shape (5,), radians.
        q_cmd: Commanded joint angles, shape (5,), radians.
        target: The goal.
        prev_action: Previous policy action, shape (5,), in [-1, 1] (dq / step_limit).
        q_prev: Measured joint angles one tick earlier, shape (5,), radians (None = same as q,
            i.e. zero velocity; only used by "fine_vel").
        layout: One of OBS_LAYOUTS.
        q_error: Joint angles to measure the pose error at, shape (5,), radians (None = q).
            Training can pass the noise-free angles here, so the reading noise stays on the
            joint channels and off the error channels (as PolicyIK does). On the real arm
            there is only one reading, so leave it None.

    Returns:
        Observation, shape (obs_dim(layout),), float32.
    """
    error = kin.pose_error(q if q_error is None else q_error, target)

    # multi_w(_fine): weight the angle errors, so an angle the target doesn't care about reads 0.
    if layout in ("multi_w", "multi_w_fine"):
        error[3] *= target.w_pitch
        error[4] *= target.w_roll

    parts = [
        q,
        q_cmd - q,
        error,
        [target.w_pitch, target.w_roll, target.speed],
        prev_action,
    ]

    if layout in ("fine", "fine_vel", "multi", "multi_w", "multi_w_fine"):
        parts.append(np.tanh(error[:3] / FINE_POS_SCALE))
        parts.append(np.tanh(error[3:] / FINE_ANGLE_SCALE))

    if layout in ("multi", "multi_w", "multi_w_fine"):
        parts.append(np.tanh(error[:3] / MID_POS_SCALE))
        parts.append(np.tanh(error[3:] / MID_ANGLE_SCALE))

    if layout == "multi_w_fine":
        parts.append(np.tanh(error[:3] / FINER_POS_SCALE))
        parts.append(np.tanh(error[3:] / FINER_ANGLE_SCALE))

    if layout == "fine_vel":
        previous = q if q_prev is None else q_prev
        parts.append((q - previous) * CONTROL_HZ)

    return np.concatenate(parts).astype(np.float32)
