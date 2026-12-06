"""The Gymnasium environment the PPO policy trains in.

**What Gymnasium is for.** RL libraries (here Stable-Baselines3) only know how to talk to an
environment through two calls: ``reset() -> observation`` and
``step(action) -> observation, reward, terminated, truncated, info``. This class is the adapter
between that interface and our MuJoCo arm.

**One episode** (15 s): the arm starts at a random collision-free pose, and the target follows a
random path (see ``sampling.sample_segment``). Some segments jump to a new target and hold it,
which teaches reaching. Others glide in a straight line, which teaches tracking. The arm is never
reset between segments, so it learns to start from wherever it happens to be.

**Each step:** the policy outputs an action ``a`` in [-1, 1]^5, turned into a joint step
``dq`` by ``controllers.action_to_dq`` (scaled by the speed limit, or in fixed radians capped by
it, depending on ``action_mode``) and added to the commanded joints, exactly like the DLS
controller. With ``squash=True`` the policy's raw output is first squashed: a = tanh(raw).
The reward says how well it did on that tick (see ``reward``).

**Critic-only observation.** A reward version with a streak bonus pays more the longer the hand
has stayed inside tolerance. The value estimate (PPO's critic) needs that count to predict the
reward, but the policy doesn't need it to act (staying still is right whatever the count). So
the env appends it after the policy's observation, and ``critic_only.py`` keeps it from the
actor: the exported policy, and the real arm, see exactly ``obs.policy_obs`` as before. Which
entries are critic-only, and what they are, is ``critic_only_features``.

Read next: ``apps/train.py``.
"""

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from so101ik.actuator import FITTED_ACTUATOR, IDEAL_ACTUATOR, sample_actuator
from so101ik.controllers import (
    ANGLE_SCALE,
    RAW_ACTION_BOUND,
    action_to_dq,
    apply_dq,
    within_tolerance,
)
from so101ik.kinematics import Target
from so101ik.obs import obs_dim, policy_obs
from so101ik.sampling import (LIMIT_MARGIN, P_MOVING, SPEED_RANGE, Segment, draw_q,
                              load_pose_pool, near_segment, sample_leaning_back_q,
                              sample_segment, segment_target)
from so101ik.sim import SimArm

#: Episode length, ticks (15 s at 30 Hz).
EPISODE_TICKS = 450

#: Uniform noise added to the joint angles the policy *sees*, radians. A little noise makes the
#: policy robust to encoder noise on the real arm. More = more robust but less precise.
OBS_NOISE = 0.005

#: Ways to draw start poses and far targets: "joint" = uniformly in joint space (crowds targets
#: in front of the base); "voxel" = from the voxel-balanced pose pool (see
#: sampling.load_pose_pool), which evens out targets per litre of space.
SAMPLING_MODES = ("joint", "voxel")

#: Servo models for the simulated arm (see actuator.py): "ideal" = as vendored with the MJCF
#: (stiff and instant; every policy before 2026-11-27); "fitted" = fitted to the real arm (soft,
#: delayed, frictional); "randomized" = a new servo every episode from actuator.ACTUATOR_RANGES.
ACTUATOR_MODES = ("ideal", "fitted", "randomized")


@dataclass(frozen=True)
class RewardWeights:
    """The knobs of the per-tick reward (see ``reward`` for how they combine).

    Attributes:
        pos_scale: Position error that costs 1 reward unit per tick, metres (linear "coarse" term:
            steers from far away, but pulls equally hard at 1 mm and at 10 cm).
        action_cost: Cost per unit of ||a||^2 (with a squashing env: of the raw, pre-tanh
            action). Discourages wasted effort. On the raw action it also pulls a saturated
            output back toward 0 when being big doesn't pay (tanh alone is flat out there).
            Too big = sluggish.
        success_bonus: Flat bonus per tick inside the 5 mm / 5 deg tolerance. All-or-nothing: a
            policy that never gets inside never feels it.
        fine_weight: Weight of the "fine-grained" terms 1 - tanh(error / fine_scale). They are
            ~0 far away and grow steeply in the last centimetre, so every millimetre close in
            pays (a smooth version of the success bonus; standard in Isaac Lab's reach task).
        fine_pos_scale: Distance where the fine position term is about half its maximum, metres.
        fine_angle_scale: The same for weighted orientation errors, radians.
        action_rate_cost: Cost per unit of ||a - previous a||^2. Steady motion is free; flipping
            direction every tick (thrashing) is expensive.
        mid_weight: Weight of a second, wider set of tanh terms (scales mid_pos_scale,
            mid_angle_scale). Gives a useful slope in the few-cm band where the 1 cm terms are
            flat (v3's policies oscillated 2-6 cm from the target).
        mid_pos_scale: Distance scale of the wider position term, metres.
        mid_angle_scale: Angle scale of the wider orientation terms, radians.
        gate_action_rate: If True, scale the action-rate penalty by 1 - tanh(distance /
            mid_pos_scale): full strength at the target, fading to ~0 beyond ~15-20 cm. Fast,
            steady reaching from far away stays free; flip-flopping near the target is expensive.
        streak_bonus: Bonus per tick for *staying* inside tolerance: streak_bonus * min(k,
            streak_ticks) / streak_ticks, where k counts the consecutive ticks inside (this one
            included) and restarts at 0 on leaving or on a target switch. Pays for what "held"
            measures (continuity), which success_bonus doesn't: a hand that hovers in and out
            of the ball earns the flat bonus on most ticks but never builds a streak. Higher =
            holding still matters more against reaching. Needs the critic to see k (see the
            module docstring).
        streak_ticks: Ticks for the streak bonus to ramp up to full (30 = 1 s, the length
            "held" checks). Longer = a longer hold before it pays in full.
    """

    pos_scale: float = 0.05
    action_cost: float = 0.05
    success_bonus: float = 0.0
    fine_weight: float = 1.0
    fine_pos_scale: float = 0.01
    fine_angle_scale: float = 0.05
    action_rate_cost: float = 0.02
    mid_weight: float = 0.0
    mid_pos_scale: float = 0.08
    mid_angle_scale: float = 0.25
    gate_action_rate: bool = False
    streak_bonus: float = 0.0
    streak_ticks: int = 30


#: Named reward versions. "v1" is exactly what policy v1 trained on (linear costs + 5 mm bonus);
#: v1 learned to reach within a few cm but then thrashed. "v2" swaps the bonus for the smooth
#: fine-grained terms and adds the action-rate penalty. "v3" adds a wider (8 cm) tanh term so the
#: few-cm band has a slope, and drops the action-rate penalty entirely; "v3_smooth" also makes the action-rate penalty 5x louder, but only near
#: the target (gated by distance), so fast reaching from far away stays free.
REWARDS = {
    "v1": RewardWeights(success_bonus=1.0, fine_weight=0.0, action_rate_cost=0.0),
    "v2": RewardWeights(),
    "v3": RewardWeights(mid_weight=1.0, action_rate_cost=0.0),
    "v3_smooth": RewardWeights(mid_weight=1.0, action_rate_cost=0.1, gate_action_rate=True),
    # v3_smooth + a holding bonus: 0.5 per tick inside the 5 mm / 5 deg tolerance (about half
    # what the fine position term pays at the target). Aimed at "reached, then lost" (v14).
    "v3_hold": RewardWeights(mid_weight=1.0, action_rate_cost=0.1, gate_action_rate=True,
                             success_bonus=0.5),
    # v3_hold with a 5x louder (still distance-gated) action-rate penalty, against the
    # tick-to-tick shake of v29/v30. Measured break-even for v30's shake: ~0.24 (95% CI
    # 0.15-0.33; runs/analysis/review-2026-11-26/ab_v29v30/break_even.py); 0.5 is ~2x that.
    "v3_hold_calm": RewardWeights(mid_weight=1.0, action_rate_cost=0.5, gate_action_rate=True,
                                  success_bonus=0.5),
    # v3_hold plus a streak bonus ramping to 2 per tick over 1 s of staying inside tolerance.
    # Scale from v32's checkpoints: hovering out-earned holding by ~20 per episode; break-even
    # ~1.7 [-0.6, 4.6] (runs/analysis/review-2026-11-26/streak_scale/).
    "v3_hold_streak": RewardWeights(mid_weight=1.0, action_rate_cost=0.1, gate_action_rate=True,
                                    success_bonus=0.5, streak_bonus=2.0, streak_ticks=30),
    # Both of the above: v3_hold_calm's 5x action-rate penalty (against the shake) and
    # v3_hold_streak's bonus (against hovering). For a from-scratch run (v35).
    "v3_hold_streak_calm": RewardWeights(mid_weight=1.0, action_rate_cost=0.5,
                                         gate_action_rate=True, success_bonus=0.5,
                                         streak_bonus=2.0, streak_ticks=30),
}

#: Reward version used unless another is asked for.
DEFAULT_REWARD = "v2"


def critic_only_features(obs_layout: str, weights: RewardWeights) -> dict[str, int]:
    """Which entries of the env's observation only the critic sees, by name.

    They come after the policy's own observation (``obs.policy_obs``, obs_dim(obs_layout)
    entries), so the actor's input is everything except these. ``critic_only.py`` builds the
    actor from this, and the exported policy leaves them out.

    Args:
        obs_layout: Observation layout (see obs.OBS_LAYOUTS).
        weights: The reward version.

    Returns:
        Name -> index in the observation. ``{"streak": obs_dim(obs_layout)}`` when the reward
        pays a streak bonus (the entry is min(k, streak_ticks) / streak_ticks, 0..1); empty
        otherwise.
    """
    if weights.streak_bonus == 0.0:
        return {}

    return {"streak": obs_dim(obs_layout)}


def reward(
    err: np.ndarray,
    target: Target,
    action: np.ndarray,
    prev_action: np.ndarray,
    weights: RewardWeights,
    raw_action: np.ndarray | None = None,
    streak: int = 0,
) -> float:
    """Per-tick reward: closeness (coarse + fine), minus effort and thrashing, plus any bonus.

    Orientation errors count only as much as the target's weights say, and via the same
    ANGLE_SCALE exchange rate as the DLS controller, so both are asked to optimize the same
    trade-off.

    Args:
        err: Pose error ``[dx, dy, dz, dpitch, droll]``, shape (5,); metres, radians.
        target: The goal (its weights decide how much orientation counts).
        action: The policy action this tick, shape (5,), in [-1, 1].
        prev_action: The previous tick's action, shape (5,), in [-1, 1].
        weights: Which reward version to use (see REWARDS).
        raw_action: The pre-tanh action, shape (5,), when the env squashes; the effort cost
            applies to it instead of ``action``. None = no squashing.
        streak: Consecutive ticks inside tolerance, this one included (0 if outside now).
            Only matters with weights.streak_bonus.

    Returns:
        The reward for this tick.
    """
    distance = float(np.linalg.norm(err[:3]))
    angle_errors = np.abs(err[3:])                          # (2,): |pitch error|, |roll error|
    angle_weights = np.array([target.w_pitch, target.w_roll])

    # Coarse terms: linear in the error, steer from anywhere.
    coarse = distance / weights.pos_scale
    coarse += ANGLE_SCALE / weights.pos_scale * float(angle_weights @ angle_errors)

    # Fine terms: ~0 far away, steep in the last centimetre (position) / few degrees (angles).
    fine = 1.0 - np.tanh(distance / weights.fine_pos_scale)
    fine += float(angle_weights @ (1.0 - np.tanh(angle_errors / weights.fine_angle_scale)))

    # Wider fine terms (only in reward versions that use them).
    mid = 1.0 - np.tanh(distance / weights.mid_pos_scale)
    mid += float(angle_weights @ (1.0 - np.tanh(angle_errors / weights.mid_angle_scale)))

    # Effort and thrashing.
    effort_on = action if raw_action is None else raw_action
    effort = weights.action_cost * float(np.sum(np.square(effort_on)))
    thrash = weights.action_rate_cost * float(np.sum(np.square(action - prev_action)))
    if weights.gate_action_rate:
        thrash *= 1.0 - np.tanh(distance / weights.mid_pos_scale)  # only near the target

    bonus = weights.success_bonus if within_tolerance(err, target) else 0.0
    bonus += weights.streak_bonus * min(streak, weights.streak_ticks) / weights.streak_ticks

    return float(-coarse + weights.fine_weight * fine + weights.mid_weight * mid - effort - thrash
                 + bonus)


class ReachEnv(gym.Env):
    """Reach-and-track environment for the SO-101 (see the module docstring).

    Attributes:
        sim: The simulated arm being controlled.
        q_cmd: Commanded joint angles, shape (5,), radians.
        segment: The current target-path segment.
        segment_tick: Ticks elapsed in the current segment.
        target: The target the policy is currently chasing.
    """

    def __init__(
        self,
        obs_noise: float = OBS_NOISE,
        reward: str = DEFAULT_REWARD,
        obs_layout: str = "base",
        action_mode: str = "relative",
        squash: bool = False,
        near: bool = False,
        raw_bound: float = RAW_ACTION_BOUND,
        limit_margin: float = LIMIT_MARGIN,
        behind_practice: float = 0.0,
        sampling: str = "joint",
        glides: bool = True,
        reachable: bool = False,
        actuator: str = "ideal",
        clean_error: bool = False,
    ):
        """Create the environment.

        Args:
            obs_noise: Half-width of the uniform noise on observed joint angles, radians.
            reward: Name of the reward version (a key of REWARDS).
            obs_layout: Observation layout (see obs.OBS_LAYOUTS).
            action_mode: "relative" or "absolute" (see controllers.ACTION_MODES).
            squash: Execute tanh(raw action), raw in [-raw_bound, raw_bound], instead of the
                action clipped to [-1, 1].
            near: Make some hold segments "near" targets, a few cm from the arm (see
                sampling.P_NEAR), for close-in practice.
            raw_bound: Bound on the raw action when squashing (see controllers.RAW_ACTION_BOUND).
            limit_margin: Fraction of each joint's range that start poses and targets are drawn
                from (see sampling.LIMIT_MARGIN). 1.0 = the full range, up to the hard stops.
            behind_practice: Probability that an episode starts with the arm leaning back past
                the base axis, holding a target a few cm away (see sampling.is_leaning_back).
                The v15 gain probe found the policy corrects sideways errors the wrong way there,
                and it rarely practises there. Higher = more of that practice, less of the rest.
            sampling: How start poses and far targets are drawn: "joint" or "voxel" (see
                SAMPLING_MODES).
            glides: Include gliding (tracking) segments in the target path. False = every
                segment is jump-and-hold (reaching only).
            reachable: Give each jump-and-hold segment time to get there first: 1.5x the
                fastest possible travel from the arm's current pose, plus the usual hold (see
                sampling.TRAVEL_SLACK). Without it, many slow reaches can't arrive in time.
            actuator: Servo model, one of ACTUATOR_MODES.
            clean_error: Measure the pose error (and its tanh views) on the noise-free joints;
                the reading noise then only reaches the joint channels (q, the command gap,
                velocity). False = everything from the noisy reading, as before v29. True lets
                a fine error channel see the last millimetres instead of ~1-2.5 mm of noise.

        Raises:
            ValueError: If ``sampling`` is not one of SAMPLING_MODES, or ``actuator`` not one
                of ACTUATOR_MODES.
        """
        if sampling not in SAMPLING_MODES:
            raise ValueError(f"sampling must be one of {SAMPLING_MODES}, not {sampling!r}")
        if actuator not in ACTUATOR_MODES:
            raise ValueError(f"actuator must be one of {ACTUATOR_MODES}, not {actuator!r}")

        self.reward_weights = REWARDS[reward]
        self.obs_layout = obs_layout
        self.action_mode = action_mode
        self.squash = squash
        self.raw_bound = raw_bound  # only used when squashing (see controllers.RAW_ACTION_BOUND)
        self.near = near
        self.limit_margin = limit_margin
        self.behind_practice = behind_practice
        self.sampling = sampling
        self.glides = glides
        self.reachable = reachable
        self.actuator_mode = actuator
        self.clean_error = clean_error
        self.pose_pool = load_pose_pool(limit_margin) if sampling == "voxel" else None
        self._q_seen_before = None  # the joint reading the policy saw last tick (for velocity)
        self.sim = SimArm(actuator=IDEAL_ACTUATOR if actuator == "ideal" else FITTED_ACTUATOR)
        self._scratch = SimArm()  # sampling teleports its arm; keep that away from self.sim
        self.obs_noise = obs_noise
        bound = raw_bound if squash else 1.0
        self.action_space = gym.spaces.Box(-bound, bound, shape=(5,), dtype=np.float32)
        # Consecutive ticks inside tolerance (for the streak bonus), and the observation
        # entries only the critic sees (the streak, when the reward pays for it).
        self.streak = 0
        self.critic_only = critic_only_features(obs_layout, self.reward_weights)
        size = obs_dim(obs_layout) + len(self.critic_only)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)


    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Start an episode: random start pose, fresh random target path.

        Returns:
            ``(observation, info)``.
        """
        super().reset(seed=seed)  # seeds self.np_random

        # Domain randomization: a different servo every episode, so the policy can't rely on
        # one exact response. (Only drawn when randomizing, so other runs' random streams stay
        # as they were.)
        if self.actuator_mode == "randomized":
            self.sim.set_actuator(sample_actuator(self.np_random))

        # Random collision-free start pose, with the command starting where the arm is.
        # Behind practice: sometimes the arm starts leaning back past the base axis instead.
        # (The "> 0" check keeps the random stream, and so earlier runs, unchanged when it's off.)
        leaning_start = self.behind_practice > 0 and self.np_random.random() < self.behind_practice
        if leaning_start:
            q = sample_leaning_back_q(self._scratch, self.np_random, self.limit_margin)
        else:
            q = draw_q(self._scratch, self.np_random, self.limit_margin, self.pose_pool)
        self.sim.reset(q)
        self.q_cmd = q.copy()
        self.prev_action = np.zeros(5, dtype=np.float32)
        self._q_seen_before = None  # new episode: no previous reading yet (velocity = 0)
        self.ticks = 0
        self.streak = 0

        # The first path segment: with a leaning-back start, hold a target a few cm away (so the
        # practice happens right there); otherwise a random segment from the current pose.
        if leaning_start:
            speed = float(self.np_random.uniform(*SPEED_RANGE))
            self.segment = near_segment(self._scratch, self.np_random, q, speed, self.limit_margin)
            self.segment_tick = 0
            self.target = segment_target(self.segment, 0)
        else:
            x = self.sim.kin.task(q)
            here = Target(pos=x[:3], pitch=float(x[3]), roll=float(x[4]))
            self._start_segment(here)

        return self._observe(), {}


    def step(self, action: np.ndarray):
        """Apply one action for one control tick.

        Args:
            action: Shape (5,): in [-1, 1] (clipped if outside), or with squash=True a raw
                action that gets squashed (see _executed_action).

        Returns:
            ``(observation, reward, terminated, truncated, info)``. On a tick where the target
            switches, ``info["segment_end_obs"]`` is the observation the policy would have got
            if the old target had stayed (same sensor reading). Training can use it to end
            the value estimate at the switch (see switch_time_limit.py).
        """
        a, raw = self._executed_action(action)
        target = self.target

        # Act exactly like a controller: turn into a joint step, add it to the command, simulate.
        dq = action_to_dq(a, target, self.action_mode)
        self.q_cmd = apply_dq(self.q_cmd, dq, self.sim.kin)
        self.sim.write_q_cmd(self.q_cmd)

        # Score this tick. The streak grows while inside tolerance and restarts on leaving.
        err = self.sim.kin.pose_error(self.sim.read_q(), target)
        success = within_tolerance(err, target)
        self.streak = self.streak + 1 if success else 0
        r = reward(err, target, a, self.prev_action, self.reward_weights, raw, self.streak)
        info = {
            "action_change": float(np.mean(np.abs(a - self.prev_action))),  # jitter metric
            "success": success,
            "pos_err": float(np.linalg.norm(err[:3])),
            "moving": self.segment.moving,
            "mixed": self.segment.mixed,
        }

        # Advance time, and move the target along its path.
        self.prev_action = a
        self.ticks += 1
        old_target = self._advance_target()

        truncated = self.ticks >= EPISODE_TICKS  # time limit, not a failure: not "terminated"

        # Read the (noisy) sensors once. On a switch, build a second observation from the same
        # reading with the old target: a second read would draw different noise and consume
        # random numbers, changing every later episode.
        # On a switch the old target's observation keeps its streak; the new target's starts
        # at 0.
        q, q_prev, q_true = self._seen_q()
        if old_target is not None:
            info["segment_end_obs"] = self._obs_for(q, q_prev, q_true, old_target)
            self.streak = 0
        obs = self._obs_for(q, q_prev, q_true, self.target)

        return obs, r, False, truncated, info


    def _advance_target(self) -> Target | None:
        """Move one tick along the target path, starting the next segment when this one ends.

        Returns:
            On a switch, the target the old segment would have shown this tick (its end);
            otherwise None.
        """
        self.segment_tick += 1

        if self.segment_tick < self.segment.ticks:
            self.target = segment_target(self.segment, self.segment_tick)
            return None

        old_target = segment_target(self.segment, self.segment_tick)
        self._start_segment(self.segment.end)

        return old_target


    def _executed_action(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The action the arm executes, and the raw (pre-tanh) one when squashing.

        Args:
            action: What the policy sent, shape (5,).

        Returns:
            ``(a, raw)``: a in [-1, 1], shape (5,); raw clipped to +/- raw_bound, or None
            without squashing.
        """
        action = np.asarray(action, dtype=np.float32)

        if not self.squash:
            return np.clip(action, -1.0, 1.0), None

        raw = np.clip(action, -self.raw_bound, self.raw_bound)
        return np.tanh(raw), raw


    def _start_segment(self, previous: Target) -> None:
        """Draw the next path segment, starting from the previous target."""
        q_now = self.sim.read_q() if self.near else None
        p_moving = P_MOVING if self.glides else 0.0
        travel_from = self.sim.read_q() if self.reachable else None
        self.segment: Segment = sample_segment(self._scratch, self.np_random, previous, q_now,
                                               self.limit_margin, self.pose_pool, p_moving,
                                               travel_from)
        self.segment_tick = 0
        self.target = segment_target(self.segment, 0)


    def _observe(self) -> np.ndarray:
        """The policy's observation of the current target, with noise on the joint angles."""
        q, q_prev, q_true = self._seen_q()

        return self._obs_for(q, q_prev, q_true, self.target)


    def _seen_q(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Take one sensor reading: the joint angles the policy sees, noise included.

        Call once per tick: each call draws fresh noise and becomes the next tick's "previous".

        Returns:
            ``(q, q_prev, q_true)``: this reading and the one before it, each shape (5,),
            radians, and the noise-free joints behind this reading (for ``clean_error``). The
            velocity input (layout "fine_vel") comes from the two *seen* readings, exactly as
            the real arm computes it from two serial reads.
        """
        q_true = self.sim.read_q()
        q = q_true
        if self.obs_noise > 0:
            q = q_true + self.np_random.uniform(-self.obs_noise, self.obs_noise, size=5)

        q_prev = self._q_seen_before if self._q_seen_before is not None else q
        self._q_seen_before = q

        return q, q_prev, q_true


    def _obs_for(self, q: np.ndarray, q_prev: np.ndarray, q_true: np.ndarray,
                 target: Target) -> np.ndarray:
        """The observation for a given sensor reading and target (see obs.policy_obs).

        Args:
            q: Seen joint angles, shape (5,), radians.
            q_prev: The reading one tick earlier, shape (5,), radians.
            q_true: The noise-free joint angles, shape (5,), radians. The pose error is
                measured here only with ``clean_error``.
            target: The target to measure the error to.

        Returns:
            Observation, shape (obs_dim(self.obs_layout) + len(self.critic_only),), float32:
            the policy's observation, then any critic-only entries (the streak fraction).
        """
        q_error = q_true if self.clean_error else None
        obs = policy_obs(self.sim.kin, q, self.q_cmd, target, self.prev_action, q_prev,
                         self.obs_layout, q_error=q_error)

        if not self.critic_only:
            return obs

        ramp = self.reward_weights.streak_ticks
        streak_fraction = min(self.streak, ramp) / ramp

        return np.append(obs, streak_fraction).astype(np.float32)
