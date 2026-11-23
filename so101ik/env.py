"""The Gymnasium environment the PPO policy trains in.

**What Gymnasium is for.** RL libraries (here Stable-Baselines3) only know how to talk to an
environment through two calls: ``reset() -> observation`` and
``step(action) -> observation, reward, terminated, truncated, info``. This class is the adapter
between that interface and our MuJoCo arm.

**One episode** (15 s): the arm starts at a random collision-free pose, and the target follows a
random path (see ``sampling.sample_segment``). Some segments jump to a new target and hold it,
which teaches reaching. Others glide in a straight line, which teaches tracking. The arm is never
reset between segments, so it learns to start from wherever it happens to be.

**Each step:** the policy outputs an action ``a`` in [-1, 1]^5, scaled to a joint step
``dq = a * step_limit(target)`` and added to the commanded joints, exactly like the DLS
controller. The reward says how well it did on that tick (see ``reward``).

Read next: ``apps/train.py``.
"""

import gymnasium as gym
import numpy as np

from so101ik.controllers import ANGLE_SCALE, apply_dq, step_limit, within_tolerance
from so101ik.kinematics import Target
from so101ik.obs import OBS_DIM, policy_obs
from so101ik.sampling import Segment, sample_segment, sample_valid_q, segment_target
from so101ik.sim import SimArm

#: Episode length, ticks (15 s at 30 Hz).
EPISODE_TICKS = 450

#: Uniform noise added to the joint angles the policy *sees*, radians. A little noise makes the
#: policy robust to encoder noise on the real arm. More = more robust but less precise.
OBS_NOISE = 0.005

#: Position error that costs 1 reward unit per tick, metres. Smaller = the policy cares more
#: about the last few millimetres (but the reward gets noisier early in training).
POS_SCALE = 0.05

#: Cost of a full-size action (||a||^2 = 5) is 5 * ACTION_COST per tick. Discourages jitter and
#: wandering in directions that don't matter. Too big = sluggish; too small = twitchy.
ACTION_COST = 0.05

#: Bonus per tick for being within tolerance. Rewards actually *finishing* the job, not just
#: getting close.
SUCCESS_BONUS = 1.0


def reward(err: np.ndarray, target: Target, action: np.ndarray) -> float:
    """Per-tick reward: how close we are, minus how hard we're working, plus a bonus at the goal.

    Orientation errors count via the same ANGLE_SCALE exchange rate as the DLS weights, so both
    controllers are asked to optimize the same trade-off.

    Args:
        err: Pose error ``[dx, dy, dz, dpitch, droll]``, shape (5,); metres, radians.
        target: The goal (its weights decide how much orientation counts).
        action: The policy action, shape (5,), in [-1, 1].

    Returns:
        The reward for this tick.
    """
    position_cost = np.linalg.norm(err[:3]) / POS_SCALE
    angle_cost = ANGLE_SCALE / POS_SCALE * (target.w_pitch * abs(err[3]) + target.w_roll * abs(err[4]))
    action_cost = ACTION_COST * float(np.sum(np.square(action)))
    bonus = SUCCESS_BONUS if within_tolerance(err, target) else 0.0

    return float(-position_cost - angle_cost - action_cost + bonus)


class ReachEnv(gym.Env):
    """Reach-and-track environment for the SO-101 (see the module docstring).

    Attributes:
        sim: The simulated arm being controlled.
        q_cmd: Commanded joint angles, shape (5,), radians.
        segment: The current target-path segment.
        segment_tick: Ticks elapsed in the current segment.
        target: The target the policy is currently chasing.
    """

    def __init__(self, obs_noise: float = OBS_NOISE):
        """Create the environment.

        Args:
            obs_noise: Half-width of the uniform noise on observed joint angles, radians.
        """
        self.sim = SimArm()
        self._scratch = SimArm()  # sampling teleports its arm; keep that away from self.sim
        self.obs_noise = obs_noise
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)


    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Start an episode: random start pose, fresh random target path.

        Returns:
            ``(observation, info)``.
        """
        super().reset(seed=seed)  # seeds self.np_random

        # Random collision-free start pose, with the command starting where the arm is.
        q = sample_valid_q(self._scratch, self.np_random)
        self.sim.reset(q)
        self.q_cmd = q.copy()
        self.prev_action = np.zeros(5, dtype=np.float32)
        self.ticks = 0

        # The first path segment starts from the gripper's current pose.
        x = self.sim.kin.task(q)
        here = Target(pos=x[:3], pitch=float(x[3]), roll=float(x[4]))
        self._start_segment(here)

        return self._observe(), {}


    def step(self, action: np.ndarray):
        """Apply one action for one control tick.

        Args:
            action: Shape (5,), in [-1, 1] (clipped if outside).

        Returns:
            ``(observation, reward, terminated, truncated, info)``.
        """
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        target = self.target

        # Act exactly like a controller: scale to a joint step, add it to the command, simulate.
        dq = a * step_limit(target)
        self.q_cmd = apply_dq(self.q_cmd, dq, self.sim.kin)
        self.sim.write_q_cmd(self.q_cmd)

        # Score this tick.
        err = self.sim.kin.pose_error(self.sim.read_q(), target)
        r = reward(err, target, a)
        info = {
            "success": within_tolerance(err, target),
            "pos_err": float(np.linalg.norm(err[:3])),
            "moving": self.segment.moving,
            "mixed": self.segment.mixed,
        }

        # Advance time, and move the target along its path.
        self.prev_action = a
        self.ticks += 1
        self.segment_tick += 1
        if self.segment_tick >= self.segment.ticks:
            self._start_segment(self.segment.end)
        else:
            self.target = segment_target(self.segment, self.segment_tick)

        truncated = self.ticks >= EPISODE_TICKS  # time limit, not a failure: not "terminated"

        return self._observe(), r, False, truncated, info


    def _start_segment(self, previous: Target) -> None:
        """Draw the next path segment, starting from the previous target."""
        self.segment: Segment = sample_segment(self._scratch, self.np_random, previous)
        self.segment_tick = 0
        self.target = segment_target(self.segment, 0)


    def _observe(self) -> np.ndarray:
        """The policy's observation, with noise on the joint angles it sees."""
        q = self.sim.read_q()

        if self.obs_noise > 0:
            q = q + self.np_random.uniform(-self.obs_noise, self.obs_noise, size=5)

        return policy_obs(self.sim.kin, q, self.q_cmd, self.target, self.prev_action)
