"""Controllers: turn (measured joints, commanded joints, target) into a joint step dq.

All controllers in this project implement the same ``Controller`` interface, so apps can swap
them freely:

* ``DLSController(preset="naive")``: plain Jacobian pseudo-inverse IK, as taught in class.
* ``DLSController(preset="tuned")``: damped least squares with error clamping (robust version).
* ``DLSController(preset="fitted")``: "tuned" with a lower gain, for the soft servos fitted to the
  real arm (see ``so101ik/actuator.py``).
* ``PolicyController``: the PPO-trained neural network, run in numpy (no torch needed).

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

from pathlib import Path
from typing import Protocol

import numpy as np

from so101ik.arm import CONTROL_HZ
from so101ik.kinematics import Kinematics, Target
from so101ik.obs import policy_obs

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
#: these reached the most targets from HOME_Q without chattering, on the ideal servo.
#: "fitted" is "tuned" retuned for the servo fitted to the real arm (soft, extra delay): gain 0.5
#: overshoots there (66% held on the held-out set, 0.4% with 33 ms more delay), gain 0.3 holds
#: ~83% on every servo. See the 2026-11-28 DLS retune in docs/training-log.md.
#:   damping: lambda, in units of weighted task error per radian. Higher = more robust near
#:            singularities, but slower and less precise there.
#:   max_task_error: cap on the weighted error size the controller acts on, metres (None = no
#:            cap). Far from the goal, or when it's out of reach, J dq ~ e is a poor
#:            approximation and a huge e makes the arm chatter near singularities.
#:   gain: fraction of the remaining error to correct per tick (0..1). Higher = faster, but the
#:            servos lag, so too high overshoots and oscillates. Lower = slower, smoother.
DLS_PRESETS = {
    "naive": {
        "damping": 0.0,
        "max_task_error": None,
        "gain": 0.5,
    },
    "tuned": {
        "damping": 0.1,
        "max_task_error": 0.05,
        "gain": 0.5,
    },
    "fitted": {
        "damping": 0.1,
        "max_task_error": 0.05,
        "gain": 0.3,
    },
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


#: How a policy's action a in [-1, 1] becomes a joint step (saved with each exported policy).
#:   "relative" (v1-v4): dq = a * step_limit(target). a is a fraction of the *current* speed
#:       limit, so the same small correction needs a 10x bigger action at speed 0.1 than at 1.
#:   "absolute" (v5a on): dq = a * MAX_STEP, then capped at the speed limit by limit_step, as
#:       DLS does. a means the same number of radians at every speed.
#:   "cubic" (v9): dq = a^3 * MAX_STEP, then capped like "absolute". An "expo" curve, as on RC
#:       transmitters: full range unchanged, but fine near zero (a = 0.2 -> 0.8 mrad instead of
#:       20). Holding still with linear units needs outputs within ~0.02 of zero; the network's
#:       error there was ~0.2 (v8), i.e. a ~6 mm/tick drift.
#:   "expo" (v10): dq = (EXPO_LINEAR * a + (1 - EXPO_LINEAR) * a^3) * MAX_STEP, capped like
#:       "absolute": the RC-transmitter "expo" blend. Pure cubic has zero slope at a = 0, so
#:       once the policy outputs ~0 near a target, exploration barely moves the arm and PPO
#:       loses the gradient to output more (v9 parked ~5 cm short). The linear part keeps a
#:       small slope there.
ACTION_MODES = ("relative", "absolute", "cubic", "expo")

#: Linear share of the "expo" action curve: its slope at a = 0. 1 = plain "absolute"; 0 = pure
#: "cubic". Smaller = finer control near zero, but weaker learning signal there.
EXPO_LINEAR = 0.1

#: Largest joint step at full speed, radians per tick: the scale of an "absolute" action.
MAX_STEP = MAX_JOINT_SPEED / CONTROL_HZ

#: Bound on the raw (pre-tanh) action of a squashing policy (env ``squash=True``). SB3 samples a
#: plain Gaussian, clips it to +/- this, and the env executes tanh(raw); tanh(3) = 0.995, so the
#: full range stays reachable. Doing the tanh here instead of in SB3 (its ``squash_output``)
#: keeps PPO's probabilities exact: SB3's version recovers the sample with atanh, which breaks
#: once the mean saturates past ~8 (v5a/v5b diverged that way).
RAW_ACTION_BOUND = 3.0
#: (Default only; a run can choose its own with ``--raw-bound``, saved with the policy.) The
#: bound is also where the raw-effort penalty stops seeing the output: SB3 clips before the env
#: charges it, so a mean past the bound costs the same as one at it. v7a's pan and wrist roll
#: means sat at 3-11 and flipped sign every tick. A wider bound (e.g. 10) keeps the penalty's
#: slope over the range the means actually wander into.


def action_to_dq(action: np.ndarray, target: Target, mode: str) -> np.ndarray:
    """Turn a policy action into a joint step (training env and PolicyController share this).

    Args:
        action: Policy action, shape (5,), in [-1, 1].
        target: The goal; its ``speed`` sets the step limit.
        mode: "relative" or "absolute" (see ACTION_MODES).

    Returns:
        Joint step dq, shape (5,), radians, with |dq_i| <= step_limit(target).
    """
    if mode == "relative":
        return action * step_limit(target)

    if mode == "absolute":
        return limit_step(action * MAX_STEP, step_limit(target))

    if mode == "cubic":
        return limit_step(action**3 * MAX_STEP, step_limit(target))

    if mode == "expo":
        curve = EXPO_LINEAR * action + (1.0 - EXPO_LINEAR) * action**3
        return limit_step(curve * MAX_STEP, step_limit(target))

    raise ValueError(f"unknown action mode {mode!r}; expected one of {ACTION_MODES}")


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

    Known limitation of all presets: they only ever move "downhill" in task error, so from an
    awkward start they can get pinned against a joint limit and stop short of the goal.
    """

    def __init__(self, kin: Kinematics, preset: str = "tuned", gain: float | None = None):
        """Create the controller.

        Args:
            kin: Robot kinematics.
            preset: A key of DLS_PRESETS: "naive", "tuned" or "fitted".
            gain: Fraction of the remaining error to correct per tick (0..1), or None to use the
                preset's. Higher = faster but can overshoot because the servos lag. Lower =
                slower, smoother.
        """
        self.kin = kin
        self.preset = preset

        settings = DLS_PRESETS[preset]
        self.damping = settings["damping"]
        self.max_task_error = settings["max_task_error"]

        # An explicit gain (e.g. from a sweep) wins over the preset's.
        if gain is None:
            gain = settings["gain"]

        self.gain = gain


    def step(self, q: np.ndarray, q_cmd: np.ndarray, target: Target) -> np.ndarray:
        """Compute this tick's joint step (see the class docstring for the math).

        Args:
            q: Measured joint angles, shape (5,), radians.
            q_cmd: Commanded joint angles, shape (5,), radians (unused by DLS).
            target: The goal.

        Returns:
            Joint step dq, shape (5,), radians, |dq_i| <= step_limit(target).
        """
        J = self.kin.jacobian(q)          # (5, 5)
        e = self.kin.pose_error(q, target)  # (5,)
        w = task_weights(target)          # (5,)

        # Error clamping: act on at most max_task_error of (weighted) error at a time.
        if self.max_task_error is not None:
            weighted_size = np.linalg.norm(w * e)

            if weighted_size > self.max_task_error:
                e = e * (self.max_task_error / weighted_size)  # same direction, bounded size

        if self.damping == 0.0:
            # Plain pseudo-inverse. W J is rank-deficient when orientation weights are 0, and
            # pinv then picks the smallest joint step that does the job.
            WJ = w[:, None] * J
            dq = np.linalg.pinv(WJ) @ (w * self.gain * e)
        else:
            # Damped least squares: solve (J^T W^2 J + lambda^2 I) dq = J^T W^2 (gain * e).
            W2 = np.diag(w**2)
            A = J.T @ W2 @ J + self.damping**2 * np.eye(5)
            b = J.T @ W2 @ (self.gain * e)
            dq = np.linalg.solve(A, b)

        return limit_step(dq, step_limit(target))


    def reset(self) -> None:
        """DLS has no internal state."""


class PolicyController:
    """The trained PPO policy, run with numpy only (no torch), behind the Controller interface.

    Loads the .npz written by ``training.export_policy``: the input normalization statistics and
    the actor's weights. Each tick it builds the same observation the policy saw in training
    (``obs.policy_obs``), normalizes it the same way VecNormalize did, runs the small MLP, and
    turns the resulting action into a joint step with ``action_to_dq``, exactly like the
    training env.
    """

    def __init__(self, kin: Kinematics, npz_path: Path):
        """Load an exported policy.

        Args:
            kin: Robot kinematics.
            npz_path: Path to the exported .npz.
        """
        self.kin = kin
        data = np.load(npz_path)

        # Input normalization, exactly as VecNormalize did it during training.
        self.obs_mean = data["obs_mean"]
        self.obs_std = np.sqrt(data["obs_var"] + float(data["epsilon"]))
        self.clip_obs = float(data["clip_obs"])

        # The actor network: a list of (weight matrix, bias vector), one per layer.
        n_layers = int(data["n_layers"])
        self.weights = [(data[f"W{i}"], data[f"b{i}"]) for i in range(n_layers)]

        # Which observation layout it was trained with (older exports: the original "base").
        self.obs_layout = str(data["obs_layout"]) if "obs_layout" in data else "base"

        # How actions become joint steps, and whether the env squashed actions (tanh of the raw
        # output) rather than clipping them. Older exports: "relative" and clipped.
        self.action_mode = str(data["action_mode"]) if "action_mode" in data else "relative"
        self.squash = bool(data["squash"]) if "squash" in data else False
        self.raw_bound = float(data["raw_bound"]) if "raw_bound" in data else RAW_ACTION_BOUND

        # Zero-bias policies (zero_bias.py) output net(obs) - net(obs with zero error), so their
        # action is exactly 0 on the target. Older exports: plain.
        self.zero_bias = bool(data["zero_bias"]) if "zero_bias" in data else False
        self.error_idx = data["error_idx"] if "error_idx" in data else np.array([], dtype=int)

        self.prev_action = np.zeros(5, dtype=np.float32)
        self.prev_q = None    # last measured joints (for the velocity input)
        self.last_obs = None  # the most recent observation (handy for debugging)


    def network_mean(self, obs: np.ndarray) -> np.ndarray:
        """The actor network's raw output for one observation: normalize, MLP, linear output.

        Args:
            obs: Observation from ``policy_obs``, shape (obs_dim(self.obs_layout),).

        Returns:
            The action-distribution mean PPO trained, shape (5,) (raw: before squash or clip).
        """
        # Normalize the input, exactly as VecNormalize did.
        x = (obs - self.obs_mean) / self.obs_std
        x = np.clip(x, -self.clip_obs, self.clip_obs)

        # Hidden layers: linear, then tanh.
        for W, b in self.weights[:-1]:
            x = np.tanh(W @ x + b)

        # Output layer: linear.
        W, b = self.weights[-1]

        return W @ x + b


    def act(self, obs: np.ndarray) -> np.ndarray:
        """Run the network on a raw (unnormalized) observation.

        Args:
            obs: Observation from ``policy_obs``, shape (obs_dim(self.obs_layout),).

        Returns:
            Action, shape (5,), in [-1, 1].
        """
        mean = self.network_mean(obs)

        # Zero-bias policy: subtract what the network says when the error is exactly zero.
        # Zeroing the *raw* error entries and normalizing gives the same "zero error" input the
        # policy was trained with (zero_bias.normalized_zero).
        if self.zero_bias:
            at_zero_error = obs.copy()
            at_zero_error[self.error_idx] = 0.0
            mean = mean - self.network_mean(at_zero_error)

        # Do what the training env did with it: squash (tanh of the bounded raw output), or clip.
        if self.squash:
            raw = np.clip(mean, -self.raw_bound, self.raw_bound)
            return np.tanh(raw).astype(np.float32)

        return np.clip(mean, -1.0, 1.0).astype(np.float32)


    def step(self, q: np.ndarray, q_cmd: np.ndarray, target: Target) -> np.ndarray:
        """Compute this tick's joint step.

        Args:
            q: Measured joint angles, shape (5,), radians.
            q_cmd: Commanded joint angles, shape (5,), radians.
            target: The goal.

        Returns:
            Joint step, shape (5,), radians (see ``action_to_dq``).
        """
        obs = policy_obs(self.kin, q, q_cmd, target, self.prev_action, self.prev_q, self.obs_layout)
        action = self.act(obs)

        self.prev_action = action
        self.prev_q = np.array(q, copy=True)
        self.last_obs = obs

        return action_to_dq(action, target, self.action_mode)


    def reset(self) -> None:
        """Forget the previous action and reading (call when starting or switching controllers)."""
        self.prev_action = np.zeros(5, dtype=np.float32)
        self.prev_q = None


#: Controller names accepted by make_controller (and by the apps' --controller flag).
CONTROLLER_NAMES = ("naive", "tuned", "fitted", "policy")


def make_controller(name: str, kin: Kinematics, policy_path: Path | None = None) -> Controller:
    """Build a controller by name.

    Args:
        name: "naive", "tuned" or "fitted" (DLS presets), or "policy" (an exported PPO policy).
        kin: Robot kinematics.
        policy_path: The exported .npz, required when name is "policy".

    Returns:
        The controller.

    Raises:
        ValueError: If name is "policy" and no policy_path is given.
    """
    if name == "policy":
        if policy_path is None:
            raise ValueError('controller "policy" needs a policy file (--policy policies/<run>.npz)')

        return PolicyController(kin, policy_path)

    return DLSController(kin, preset=name)
