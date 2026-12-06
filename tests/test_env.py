"""Tests for the RL environment, its moving-target paths, and the shared observation builder."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from so101ik.actuator import FITTED_ACTUATOR, IDEAL_ACTUATOR
from so101ik.arm import CONTROL_HZ
from so101ik.controllers import DLSController, step_limit
from so101ik import env as env_module
from so101ik.env import EPISODE_TICKS, REWARDS, ReachEnv, reward
from so101ik.kinematics import HOME_Q, Kinematics, Target
from so101ik.obs import obs_dim, policy_obs
from so101ik.sampling import (GLIDE_SPEED_RANGE, LIMIT_MARGIN, TRAVEL_SLACK, Segment,
                               is_leaning_back, sample_leaning_back_q, sample_near_target,
                               sample_segment, sample_valid_q, segment_target, travel_time_s)
from so101ik.sim import SimArm

ZERO = np.zeros(5)


@pytest.mark.filterwarnings("ignore:.*infinity:UserWarning")  # unbounded obs are normal here
def test_env_api():
    """ReachEnv passes Gymnasium's API checker."""
    check_env(ReachEnv(), skip_render_check=True)


def test_obs_matches_policy_obs():
    """With noise off, the env's observation is exactly policy_obs() of the sim state."""
    env = ReachEnv(obs_noise=0.0)
    obs, _ = env.reset(seed=0)
    expected = policy_obs(env.sim.kin, env.sim.read_q(), env.q_cmd, env.target, np.zeros(5))
    assert obs.shape == (obs_dim("base"),)
    np.testing.assert_array_equal(obs, expected)
    action = np.full(5, 0.5, dtype=np.float32)
    obs, *_ = env.step(action)
    expected = policy_obs(env.sim.kin, env.sim.read_q(), env.q_cmd, env.target, action)
    np.testing.assert_allclose(obs, expected, atol=1e-6)


def test_obs_includes_speed():
    """The target's speed fraction is part of the observation (the policy must know its step size)."""
    kin = SimArm().kin
    q = np.zeros(5)
    slow = policy_obs(kin, q, q, Target(pos=np.ones(3), speed=0.2), np.zeros(5))
    fast = policy_obs(kin, q, q, Target(pos=np.ones(3), speed=1.0), np.zeros(5))
    assert not np.array_equal(slow, fast)


def test_segments_switch_without_reset():
    """When a segment ends a new one starts, and the arm does not teleport."""
    env = ReachEnv()
    env.reset(seed=1)
    first = env.segment
    q_before = env.sim.read_q()

    for _ in range(first.ticks):
        q_before = env.sim.read_q()
        env.step(np.zeros(5, dtype=np.float32))

    assert env.segment is not first
    assert np.max(np.abs(env.sim.read_q() - q_before)) < 0.1


def test_switch_tick_reports_what_the_old_target_would_have_shown():
    """On a switch tick only, info carries the observation of the old target, same arm state."""
    env = ReachEnv(obs_noise=0.0)
    env.reset(seed=1)
    first = env.segment
    action = np.zeros(5, dtype=np.float32)

    # Every tick before the switch: no extra observation.
    for _ in range(first.ticks - 1):
        *_, info = env.step(action)
        assert "segment_end_obs" not in info

    obs, *_, info = env.step(action)

    expected = policy_obs(env.sim.kin, env.sim.read_q(), env.q_cmd, first.end, action)
    np.testing.assert_allclose(info["segment_end_obs"], expected, atol=1e-6)
    assert not np.array_equal(info["segment_end_obs"], obs)  # obs already shows the new target


def test_switch_observations_share_one_noisy_reading():
    """With sensor noise, both observations of a switch tick see the same noisy joint angles."""
    env = ReachEnv()  # default noise on
    env.reset(seed=1)

    for _ in range(env.segment.ticks):
        obs, *_, info = env.step(np.zeros(5, dtype=np.float32))

    # Entries 0-9 are q and q_cmd - q (see obs.policy_obs): sensor-only, target-independent.
    np.testing.assert_array_equal(info["segment_end_obs"][:10], obs[:10])


def test_policy_obs_measures_the_error_at_q_error_when_given():
    """policy_obs with q_error takes the pose error (all views) from q_error, the rest from q."""
    kin = Kinematics()
    target = Target(pos=np.array([0.25, 0.05, 0.15]), w_pitch=1.0)
    q_seen = HOME_Q + 0.01
    mixed = policy_obs(kin, q_seen, HOME_Q, target, ZERO, layout="multi_w_fine", q_error=HOME_Q)
    clean = policy_obs(kin, HOME_Q, HOME_Q, target, ZERO, layout="multi_w_fine")
    seen = policy_obs(kin, q_seen, HOME_Q, target, ZERO, layout="multi_w_fine")

    joint_entries = list(range(10))  # q and q_cmd - q
    error_entries = [i for i in range(obs_dim("multi_w_fine")) if 10 <= i < 15 or i >= 23]
    np.testing.assert_array_equal(mixed[joint_entries], seen[joint_entries])
    np.testing.assert_array_equal(mixed[error_entries], clean[error_entries])


def test_clean_error_keeps_the_noise_on_the_joint_channels_only():
    """With clean_error, the error entries match the noise-free pose while q stays noisy."""
    env = ReachEnv(obs_layout="multi_w_fine", clean_error=True)  # default noise on
    obs, _ = env.reset(seed=3)
    q_true = env.sim.read_q()
    clean = policy_obs(env.sim.kin, q_true, env.q_cmd, env.target, ZERO, layout="multi_w_fine")

    error_entries = [i for i in range(obs_dim("multi_w_fine")) if 10 <= i < 15 or i >= 23]
    np.testing.assert_allclose(obs[error_entries], clean[error_entries], atol=1e-6)
    assert np.abs(obs[:5] - q_true).max() > 0  # the joint channel still carries the noise


def test_clean_error_off_leaves_observations_unchanged():
    """clean_error=False (the default) gives the same observations as before the option."""
    plain = ReachEnv(obs_layout="multi_w_fine")
    explicit = ReachEnv(obs_layout="multi_w_fine", clean_error=False)

    np.testing.assert_array_equal(plain.reset(seed=4)[0], explicit.reset(seed=4)[0])


def test_randomized_actuator_draws_a_new_servo_each_episode():
    """With actuator="randomized", each reset gives the arm a different servo, within the ranges."""
    env = ReachEnv(actuator="randomized")
    servos = []

    for seed in range(3):
        env.reset(seed=seed)
        servos.append(env.sim.actuator)

    assert len(set(servos)) == 3
    assert all(10.0 <= servo.kp <= 20.0 for servo in servos)


def test_fitted_and_ideal_actuators_are_fixed():
    """actuator="fitted" uses the fit every episode; the default keeps the vendored servo."""
    fitted, ideal = ReachEnv(actuator="fitted"), ReachEnv()

    for seed in range(2):
        fitted.reset(seed=seed)
        ideal.reset(seed=seed)
        assert fitted.sim.actuator == FITTED_ACTUATOR
        assert ideal.sim.actuator == IDEAL_ACTUATOR


def test_unknown_actuator_is_refused():
    """A misspelt actuator mode raises instead of silently training on the wrong servo."""
    with pytest.raises(ValueError):
        ReachEnv(actuator="fited")


def test_episode_truncates_at_episode_length():
    """Episodes end (truncated, not terminated) after EPISODE_TICKS steps."""
    env = ReachEnv()
    env.reset(seed=2)

    for tick in range(EPISODE_TICKS):
        _, _, terminated, truncated, _ = env.step(np.zeros(5, dtype=np.float32))
        assert not terminated
        assert truncated == (tick == EPISODE_TICKS - 1)


def test_moving_segment_glides_in_a_straight_line():
    """A moving segment starts at its start pose, ends at its end pose, and is linear in between."""
    sim, rng = SimArm(), np.random.default_rng(3)
    previous = Target(pos=np.array([0.2, 0.0, 0.2]))
    seg = next(s for s in (sample_segment(sim, rng, previous) for _ in range(50)) if s.moving)
    np.testing.assert_allclose(segment_target(seg, 0).pos, seg.start.pos)
    np.testing.assert_allclose(segment_target(seg, seg.ticks).pos, seg.end.pos)
    mid = segment_target(seg, seg.ticks / 2).pos
    np.testing.assert_allclose(mid, (seg.start.pos + seg.end.pos) / 2, atol=1e-12)


def test_static_segment_holds_still():
    """A non-moving segment is a plain reach: the target sits at its end pose the whole time."""
    sim, rng = SimArm(), np.random.default_rng(4)
    previous = Target(pos=np.array([0.2, 0.0, 0.2]))
    seg = next(s for s in (sample_segment(sim, rng, previous) for _ in range(50)) if not s.moving)

    for tick in (0, seg.ticks // 2, seg.ticks - 1):
        np.testing.assert_array_equal(segment_target(seg, tick).pos, seg.end.pos)


def test_glide_speed_bounded():
    """Moving targets glide no faster than the top of GLIDE_SPEED_RANGE."""
    sim, rng = SimArm(), np.random.default_rng(5)
    previous = Target(pos=np.array([0.2, 0.0, 0.2]))

    for _ in range(100):
        seg = sample_segment(sim, rng, previous)

        if seg.moving:
            glide = np.linalg.norm(seg.end.pos - seg.start.pos) / (seg.ticks / CONTROL_HZ)
            assert glide <= GLIDE_SPEED_RANGE[1] + 1e-9

        previous = seg.end


def test_reward_prefers_closer():
    """Same action and weights: a 1 cm error earns more reward than a 10 cm error (both versions)."""
    target = Target(pos=np.zeros(3), w_pitch=1.0)
    for weights in REWARDS.values():
        near = reward(np.array([0.01, 0, 0, 0, 0]), target, ZERO, ZERO, weights)
        far = reward(np.array([0.10, 0, 0, 0, 0]), target, ZERO, ZERO, weights)
        assert near > far


def test_reward_ignores_unweighted_orientation():
    """With zero orientation weights, the orientation error does not change the reward."""
    target = Target(pos=np.zeros(3))
    for weights in REWARDS.values():
        a = reward(np.array([0.01, 0, 0, 0.0, 0.0]), target, ZERO, ZERO, weights)
        b = reward(np.array([0.01, 0, 0, 1.0, 1.0]), target, ZERO, ZERO, weights)
        assert a == b


def test_v1_reward_is_unchanged():
    """The "v1" reward is exactly what policy v1 trained on: linear costs plus a 5 mm bonus."""
    target = Target(pos=np.zeros(3), w_pitch=1.0)
    action = np.array([0.5, -0.5, 0.0, 0.2, 0.0])
    err = np.array([0.02, 0.0, 0.0, 0.1, 0.0])
    expected = -(0.02 / 0.05) - (0.1 / 0.05) * 0.1 - 0.05 * np.sum(action**2)
    assert np.isclose(reward(err, target, action, -action, REWARDS["v1"]), expected)

    inside = np.array([0.003, 0.0, 0.0, 0.0, 0.0])  # within 5 mm: bonus of 1
    assert np.isclose(reward(inside, target, ZERO, ZERO, REWARDS["v1"]), -(0.003 / 0.05) + 1.0)


def test_v2_values_the_last_millimetres():
    """"v2" makes going from 5 mm to 1 mm worth several times more than "v1" does."""
    target = Target(pos=np.zeros(3))

    def gain(weights):
        at_5mm = reward(np.array([0.005, 0, 0, 0, 0]), target, ZERO, ZERO, weights)
        at_1mm = reward(np.array([0.001, 0, 0, 0, 0]), target, ZERO, ZERO, weights)
        return at_1mm - at_5mm

    assert gain(REWARDS["v2"]) > 3 * gain(REWARDS["v1"])


def test_v2_penalizes_direction_flips():
    """"v2" charges for changing the action (thrashing); a steady action of the same size is cheaper."""
    target = Target(pos=np.zeros(3))
    err = np.array([0.02, 0, 0, 0, 0])
    a = np.full(5, 0.5)

    steady = reward(err, target, a, a, REWARDS["v2"])
    flipped = reward(err, target, a, -a, REWARDS["v2"])
    assert flipped < steady

    # v1 has no such term: flipping costs the same as holding steady.
    assert reward(err, target, a, a, REWARDS["v1"]) == reward(err, target, a, -a, REWARDS["v1"])


def test_info_reports_action_change():
    """info["action_change"] is the mean |a - previous a|: the jitter metric logged in training."""
    env = ReachEnv()
    env.reset(seed=3)
    a1 = np.array([0.2, 0.0, -0.4, 0.1, 0.0], dtype=np.float32)
    a2 = np.array([-0.2, 0.1, 0.4, 0.1, 0.0], dtype=np.float32)
    env.step(a1)
    _, _, _, _, info = env.step(a2)
    assert np.isclose(info["action_change"], np.mean(np.abs(a2 - a1)))


def test_env_uses_selected_reward():
    """ReachEnv(reward=...) picks the named reward version (default "v2")."""
    assert ReachEnv(reward="v1").reward_weights is REWARDS["v1"]
    assert ReachEnv().reward_weights is REWARDS["v2"]


def test_dls_succeeds_in_env():
    """On a long, full-speed hold to a reachable pose, tuned DLS driving the env earns the success
    flag, and its reward beats doing nothing: env, reward and success agree."""
    env = ReachEnv(obs_noise=0.0)
    dls = DLSController(env.sim.kin)
    returns = {}

    for name in ("dls", "idle"):
        env.reset(seed=7)
        goal = Target(pos=np.array([0.25, 0.08, 0.18]), w_pitch=0.0, w_roll=0.0, speed=1.0)
        env.segment = Segment(start=goal, end=goal, ticks=5 * CONTROL_HZ, moving=False, mixed=False)
        env.segment_tick, env.target = 0, goal
        total, info = 0.0, {}

        for _ in range(5 * CONTROL_HZ - 1):
            if name == "dls":
                action = dls.step(env.sim.read_q(), env.q_cmd, env.target) / step_limit(env.target)
            else:
                action = np.zeros(5)

            _, r, _, _, info = env.step(action.astype(np.float32))
            total += r

        returns[name] = total

        if name == "dls":
            assert info["success"]

    assert returns["dls"] > returns["idle"]


def test_fine_vel_obs_matches_policy_obs():
    """With layout "fine_vel" (noise off), the env obs is policy_obs() with the previous reading."""
    env = ReachEnv(obs_noise=0.0, obs_layout="fine_vel")
    assert env.observation_space.shape == (obs_dim("fine_vel"),)

    obs, _ = env.reset(seed=4)
    q0 = env.sim.read_q()
    expected = policy_obs(env.sim.kin, q0, env.q_cmd, env.target, ZERO, q0, "fine_vel")
    np.testing.assert_array_equal(obs, expected)

    action = np.full(5, 0.5, dtype=np.float32)
    obs, *_ = env.step(action)
    q1 = env.sim.read_q()
    expected = policy_obs(env.sim.kin, q1, env.q_cmd, env.target, action, q0, "fine_vel")
    np.testing.assert_allclose(obs, expected, atol=1e-5)


def test_v3_reward_has_slope_in_the_oscillation_band():
    """Reward "v3" adds an 8 cm tanh term, so moving from 4 cm to 2 cm earns clearly more than in
    "v2" (whose 1 cm term is flat out there)."""
    target = Target(pos=np.zeros(3))

    def gain(weights):
        at_4cm = reward(np.array([0.04, 0, 0, 0, 0]), target, ZERO, ZERO, weights)
        at_2cm = reward(np.array([0.02, 0, 0, 0, 0]), target, ZERO, ZERO, weights)
        return at_2cm - at_4cm

    assert gain(REWARDS["v3"]) > gain(REWARDS["v2"]) + 0.2


def test_v3_smooth_penalizes_flipping_only_near_the_target():
    """"v3" has no action-rate penalty; "v3_smooth" charges for flipping near the target but
    almost nothing far away (gated by 1 - tanh(distance / 8 cm)): reach fast, settle calmly."""
    target = Target(pos=np.zeros(3))
    a = np.full(5, 0.5)

    def flip_cost(distance, weights):
        err = np.array([distance, 0, 0, 0, 0])
        return reward(err, target, a, a, weights) - reward(err, target, a, -a, weights)

    v3, smooth = REWARDS["v3"], REWARDS["v3_smooth"]
    assert flip_cost(0.0, v3) == 0.0                                # v3: flipping is free
    assert np.isclose(flip_cost(0.0, smooth), 0.1 * np.sum((2 * a) ** 2))  # full 0.1 at target
    assert flip_cost(0.30, smooth) < 0.01 * flip_cost(0.0, smooth)  # 30 cm away: nearly free


def test_effort_cost_uses_raw_action_when_squashing():
    """With a raw (pre-tanh) action given, effort is charged on it: a saturated output (raw 3,
    tanh ~0.995) costs much more than raw 1, so PPO is pulled back from saturation."""
    w = REWARDS["v3_smooth"]
    target = Target(pos=np.zeros(3))
    err = np.array([0.1, 0.0, 0.0, 0.0, 0.0])
    zero = np.zeros(5)
    big_raw, small_raw = np.full(5, 3.0), np.full(5, 1.0)

    r_big = reward(err, target, np.tanh(big_raw), np.tanh(big_raw), w, big_raw)
    r_small = reward(err, target, np.tanh(small_raw), np.tanh(small_raw), w, small_raw)
    r_unsquashed = reward(err, target, np.tanh(big_raw), np.tanh(big_raw), w)

    assert np.isclose(r_small - r_big, w.action_cost * 5 * (9 - 1))
    assert r_unsquashed > r_big
    assert reward(err, target, zero, zero, w, zero) == reward(err, target, zero, zero, w)


def test_near_target_is_close_and_reachable():
    """A near target is a few cm from the current pose (never more than ~10 cm) and valid."""
    sim = SimArm()
    rng = np.random.default_rng(0)
    q_now = np.array([0.3, -0.8, 0.6, 0.5, 0.2])
    here = sim.kin.task(q_now)[:3]

    distances = [np.linalg.norm(sample_near_target(sim, rng, q_now).pos - here) for _ in range(50)]

    assert max(distances) < 0.10
    assert np.median(distances) < 0.05


def test_near_practice_adds_close_holds():
    """With q_now given, about P_NEAR of segments are holds within a few cm of the arm; without
    it there are none."""
    sim = SimArm()
    rng = np.random.default_rng(1)
    q_now = np.array([0.0, -1.0, 0.9, 0.8, 0.0])
    here = sim.kin.task(q_now)[:3]
    previous = Target(pos=here)

    def close_holds(q):
        segs = [sample_segment(sim, rng, previous, q) for _ in range(200)]
        return sum(not s.moving and np.linalg.norm(s.end.pos - here) < 0.06 for s in segs)

    assert close_holds(q_now) > 40          # ~30% of 200, plus the odd random one
    assert close_holds(None) < 15


def test_near_target_falls_back_when_the_arm_is_somewhere_invalid():
    """Regression (hung v7a): if the arm is far below the floor, no small nudge is valid; the
    sampler must give up after MAX_NEAR_TRIES and return an ordinary valid target."""
    sim = SimArm()
    rng = np.random.default_rng(0)
    below_floor = np.array([0.52, 1.52, 0.18, -0.01, -1.95])  # gripper ~20 cm under the floor

    target = sample_near_target(sim, rng, below_floor)

    assert target.pos[2] > 0.0


def test_full_joint_range_reaches_poses_the_default_margin_excludes():
    """margin=1.0 samples poses past 90% of a joint's range; the default never does."""
    sim = SimArm()
    rng = np.random.default_rng(0)

    def fraction_of_range(q: np.ndarray) -> float:
        # How far the most extreme joint is toward its limit, 0 (centre) .. 1 (hard stop).
        return float(np.max(np.where(q > 0, q / sim.kin.q_hi, q / sim.kin.q_lo)))

    default = [fraction_of_range(sample_valid_q(sim, rng)) for _ in range(200)]
    full = [fraction_of_range(sample_valid_q(sim, rng, margin=1.0)) for _ in range(200)]

    assert max(default) <= LIMIT_MARGIN + 1e-9
    assert max(full) > LIMIT_MARGIN


def test_env_keeps_its_limit_margin():
    """ReachEnv remembers the joint-range margin it samples with (default LIMIT_MARGIN)."""
    env = ReachEnv(limit_margin=1.0)
    env.reset(seed=0)

    assert env.limit_margin == 1.0
    assert ReachEnv().limit_margin == LIMIT_MARGIN


def test_turning_the_pan_past_90_degrees_is_not_leaning_back():
    """A target behind the base reached by turning the pan around is ordinary front geometry."""
    kin = Kinematics()
    turned = HOME_Q.copy()
    turned[0] = kin.q_hi[0]

    assert kin.task(turned)[0] < 0  # the gripper is behind the base (x < 0) ...
    assert not is_leaning_back(kin, turned)  # ... but the arm still faces it
    assert not is_leaning_back(kin, HOME_Q)


def test_arm_tipped_back_over_the_base_is_leaning_back():
    """Folding the arm back past the base's vertical axis counts as leaning back."""
    kin = Kinematics()
    tipped = np.array([0.0, -1.35, -0.5, 0.0, 0.0])

    assert kin.task(tipped)[0] < -0.05
    assert is_leaning_back(kin, tipped)


def test_sample_leaning_back_q_gives_valid_leaning_back_poses():
    """The leaning-back sampler returns collision-free poses on the far side of the axis."""
    sim = SimArm()
    rng = np.random.default_rng(0)

    for _ in range(10):
        q = sample_leaning_back_q(sim, rng, margin=1.0)
        sim.reset(q)

        assert is_leaning_back(sim.kin, q)
        assert not sim.in_collision()


def test_behind_practice_starts_leaning_back_with_a_near_hold():
    """With behind practice on, an episode starts leaning back, holding a target a few cm away."""
    env = ReachEnv(limit_margin=1.0, behind_practice=1.0)

    for seed in range(5):
        env.reset(seed=seed)
        q = env.sim.read_q()
        gap = np.linalg.norm(env.target.pos - env.sim.kin.task(q)[:3])

        assert is_leaning_back(env.sim.kin, q)
        assert not env.segment.moving
        assert gap < 0.10


def test_behind_practice_off_leaves_episodes_unchanged():
    """behind_practice=0 (the default) resets exactly as before: same start pose, same target."""
    plain = ReachEnv()
    explicit = ReachEnv(behind_practice=0.0)

    plain.reset(seed=3)
    explicit.reset(seed=3)

    np.testing.assert_array_equal(plain.sim.read_q(), explicit.sim.read_q())
    np.testing.assert_array_equal(plain.target.pos, explicit.target.pos)


def test_voxel_sampling_starts_episodes_and_draws_targets_from_the_pool(monkeypatch, small_pool):
    """With sampling="voxel", start poses and far targets come from the pose pool."""
    pool = small_pool
    monkeypatch.setattr(env_module, "load_pose_pool", lambda margin: pool)
    env = ReachEnv(sampling="voxel", glides=False, limit_margin=1.0)
    pool_positions = np.array([env.sim.kin.task(q)[:3] for q in pool.q])

    for seed in range(5):
        env.reset(seed=seed)
        q_start = env.sim.read_q()

        assert any(np.allclose(q_start, q) for q in pool.q)

        if not env.segment.mixed:
            gaps = np.linalg.norm(pool_positions - env.target.pos, axis=1)
            near = np.linalg.norm(env.target.pos - env.sim.kin.task(q_start)[:3]) < 0.10
            assert gaps.min() < 1e-9 or near  # a far target from the pool, or a near hold


def test_no_glides_means_every_segment_holds():
    """With glides=False, no segment of the target path moves: every one is jump-and-hold."""
    env = ReachEnv(glides=False, near=True)
    env.reset(seed=0)

    for _ in range(100):
        env._start_segment(env.target)
        assert not env.segment.moving


def test_default_sampling_and_glides_leave_episodes_unchanged():
    """sampling="joint" with glides (the defaults) resets exactly as before."""
    plain = ReachEnv()
    explicit = ReachEnv(sampling="joint", glides=True)

    plain.reset(seed=4)
    explicit.reset(seed=4)

    np.testing.assert_array_equal(plain.sim.read_q(), explicit.sim.read_q())
    np.testing.assert_array_equal(plain.target.pos, explicit.target.pos)


def test_unknown_sampling_mode_is_an_error():
    """A typo in the sampling mode fails loudly instead of silently using joint sampling."""
    with pytest.raises(ValueError):
        ReachEnv(sampling="voxels")


def test_travel_time_is_set_by_the_joint_with_most_to_travel():
    """3 rad of pan at full speed (3 rad/s) takes 1 s; wrist roll counts only if roll is weighted."""
    start = np.zeros(5)
    goal = np.array([3.0, 0.5, 0.0, 0.0, 6.0])

    assert travel_time_s(start, goal[:4].tolist() + [0.0], 1.0, w_roll=0.0) == pytest.approx(1.0)
    assert travel_time_s(start, goal, 1.0, w_roll=0.0) == pytest.approx(1.0)
    assert travel_time_s(start, goal, 1.0, w_roll=1.0) == pytest.approx(2.0)
    assert travel_time_s(start, goal, 0.5, w_roll=0.0) == pytest.approx(2.0)


def test_reachable_segments_add_travel_time_to_holds_only():
    """With travel_from, a hold gets TRAVEL_SLACK x its travel time on top; the target is the same."""
    sim = SimArm()
    q_arm = HOME_Q.copy()

    for seed in range(20):
        plain = sample_segment(sim, np.random.default_rng(seed), Target(pos=np.zeros(3)),
                               p_moving=0.0)
        long = sample_segment(sim, np.random.default_rng(seed), Target(pos=np.zeros(3)),
                              p_moving=0.0, travel_from=q_arm)

        np.testing.assert_array_equal(plain.end.pos, long.end.pos)
        assert long.ticks >= plain.ticks
        assert long.ticks <= plain.ticks + TRAVEL_SLACK * 2.0 * 5.6 / 0.3 * CONTROL_HZ


def test_reachable_off_leaves_episodes_unchanged():
    """reachable=False (the default) resets exactly as before: same start, target and duration."""
    plain = ReachEnv()
    explicit = ReachEnv(reachable=False)

    plain.reset(seed=5)
    explicit.reset(seed=5)

    np.testing.assert_array_equal(plain.target.pos, explicit.target.pos)
    assert plain.segment.ticks == explicit.segment.ticks


def test_reachable_env_lengthens_holds_but_keeps_the_same_targets():
    """Same seed: a reachable env draws the same targets as a plain one, with holds at least as long."""
    plain = ReachEnv(glides=False)
    reachable = ReachEnv(glides=False, reachable=True)
    plain.reset(seed=0)
    reachable.reset(seed=0)
    longer = 0

    for _ in range(30):
        plain._start_segment(plain.target)
        reachable._start_segment(reachable.target)

        np.testing.assert_array_equal(plain.segment.end.pos, reachable.segment.end.pos)
        assert reachable.segment.ticks >= plain.segment.ticks
        longer += reachable.segment.ticks > plain.segment.ticks

    assert longer >= 20  # nearly every far hold needs some travel time


def test_v3_hold_adds_a_bonus_inside_the_success_tolerance_only():
    """"v3_hold" = "v3_smooth" + 0.5 per tick within 5 mm / 5 deg; nothing changes outside it."""
    target = Target(pos=np.zeros(3))
    a = np.zeros(5)

    def extra(distance):
        err = np.array([distance, 0, 0, 0, 0])
        return (reward(err, target, a, a, REWARDS["v3_hold"])
                - reward(err, target, a, a, REWARDS["v3_smooth"]))

    assert np.isclose(extra(0.003), 0.5)
    assert extra(0.008) == 0.0


def test_v3_hold_calm_charges_5x_more_for_changing_the_action_and_nothing_else():
    """"v3_hold_calm" = "v3_hold" with the (gated) action-rate penalty 5x louder."""
    target = Target(pos=np.zeros(3))
    err = np.array([0.003, 0, 0, 0, 0])
    a, prev = np.full(5, 0.5), np.full(5, -0.5)

    def rate_cost(name):
        return (reward(err, target, a, a, REWARDS[name])
                - reward(err, target, a, prev, REWARDS[name]))

    assert np.isclose(rate_cost("v3_hold_calm"), 5 * rate_cost("v3_hold"))
    assert reward(err, target, a, a, REWARDS["v3_hold_calm"]) == reward(err, target, a, a,
                                                                         REWARDS["v3_hold"])


def test_v3_hold_streak_calm_is_the_calm_penalty_plus_the_streak_bonus():
    """"v3_hold_streak_calm" charges like "v3_hold_calm" and pays the streak like "v3_hold_streak"."""
    target = Target(pos=np.zeros(3))
    err = np.array([0.003, 0, 0, 0, 0])
    a, prev = np.full(5, 0.5), np.full(5, -0.5)
    both = REWARDS["v3_hold_streak_calm"]

    # Changing the action costs what it does under v3_hold_calm (no streak running).
    assert np.isclose(reward(err, target, a, prev, both),
                      reward(err, target, a, prev, REWARDS["v3_hold_calm"]))

    # A 30-tick streak pays what it does under v3_hold_streak (action unchanged, so no penalty).
    assert np.isclose(reward(err, target, a, a, both, streak=30),
                      reward(err, target, a, a, REWARDS["v3_hold_streak"], streak=30))
