"""Tests for the RL environment, its moving-target paths, and the shared observation builder."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from so101ik.arm import CONTROL_HZ
from so101ik.controllers import DLSController, step_limit
from so101ik.env import EPISODE_TICKS, ReachEnv, reward
from so101ik.kinematics import Target
from so101ik.obs import OBS_DIM, policy_obs
from so101ik.sampling import GLIDE_SPEED_RANGE, Segment, sample_segment, segment_target
from so101ik.sim import SimArm


@pytest.mark.filterwarnings("ignore:.*infinity:UserWarning")  # unbounded obs are normal here
def test_env_api():
    """ReachEnv passes Gymnasium's API checker."""
    check_env(ReachEnv(), skip_render_check=True)


def test_obs_matches_policy_obs():
    """With noise off, the env's observation is exactly policy_obs() of the sim state."""
    env = ReachEnv(obs_noise=0.0)
    obs, _ = env.reset(seed=0)
    expected = policy_obs(env.sim.kin, env.sim.read_q(), env.q_cmd, env.target, np.zeros(5))
    assert obs.shape == (OBS_DIM,)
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
    """Same action and weights: a 1 cm error earns more reward than a 10 cm error."""
    target = Target(pos=np.zeros(3), w_pitch=1.0)
    near = reward(np.array([0.01, 0, 0, 0, 0]), target, np.zeros(5))
    far = reward(np.array([0.10, 0, 0, 0, 0]), target, np.zeros(5))
    assert near > far


def test_reward_ignores_unweighted_orientation():
    """With zero orientation weights, the orientation error does not change the reward."""
    target = Target(pos=np.zeros(3))
    a = reward(np.array([0.01, 0, 0, 0.0, 0.0]), target, np.zeros(5))
    b = reward(np.array([0.01, 0, 0, 1.0, 1.0]), target, np.zeros(5))
    assert a == b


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
