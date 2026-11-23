"""The exported numpy policy must act exactly like the trained SB3 policy."""

import numpy as np
import pytest

from so101ik.controllers import PolicyController, make_controller, step_limit
from so101ik.env import ReachEnv
from so101ik.kinematics import HOME_Q, Target
from so101ik.obs import policy_obs
from so101ik.training import export_policy, make_model, make_vec_env


@pytest.fixture(scope="module")
def tiny_trained(tmp_path_factory):
    """A barely-trained model (a few thousand steps) plus its normalizer, exported to .npz."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, n_steps=512, batch_size=128, n_epochs=2)
    model.learn(total_timesteps=2048)
    path = tmp_path_factory.mktemp("policy") / "tiny.npz"
    export_policy(model, venv, path)

    return model, venv, path


def collect_observations(n: int) -> np.ndarray:
    """Raw (unnormalized) observations from random-action rollouts."""
    env = ReachEnv()
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    rows = []

    for _ in range(n):
        rows.append(obs)
        obs, _, _, truncated, _ = env.step(rng.uniform(-1, 1, 5).astype(np.float32))

        if truncated:
            obs, _ = env.reset()

    return np.array(rows)


def test_numpy_policy_matches_sb3(tiny_trained):
    """On real env observations, the numpy forward pass equals SB3's deterministic action."""
    model, venv, path = tiny_trained
    policy = PolicyController(ReachEnv().sim.kin, path)

    for obs in collect_observations(200):
        expected, _ = model.predict(venv.normalize_obs(obs), deterministic=True)
        np.testing.assert_allclose(policy.act(obs), np.clip(expected, -1, 1), atol=1e-5)


def test_step_scales_action_by_speed(tiny_trained):
    """step() returns act(obs) * step_limit(target), so the speed cap always holds."""
    _, _, path = tiny_trained
    policy = PolicyController(ReachEnv().sim.kin, path)
    target = Target(pos=np.array([0.25, 0.05, 0.2]), speed=0.3)
    obs = policy_obs(policy.kin, HOME_Q, HOME_Q, target, np.zeros(5))
    expected = policy.act(obs) * step_limit(target)
    policy.reset()
    dq = policy.step(HOME_Q, HOME_Q, target)
    np.testing.assert_allclose(dq, expected, atol=1e-7)
    assert np.max(np.abs(dq)) <= step_limit(target) + 1e-9


def test_policy_prev_action_feeds_back(tiny_trained):
    """The second step's observation contains the first step's action (dq / step_limit)."""
    _, _, path = tiny_trained
    policy = PolicyController(ReachEnv().sim.kin, path)
    target = Target(pos=np.array([0.25, 0.05, 0.2]), speed=0.5)
    policy.reset()
    dq1 = policy.step(HOME_Q, HOME_Q, target)
    np.testing.assert_allclose(policy.prev_action, dq1 / step_limit(target), atol=1e-6)
    policy.reset()
    np.testing.assert_array_equal(policy.prev_action, np.zeros(5))


def test_make_controller_builds_each_kind(tiny_trained):
    """make_controller gives DLS presets by name and a PolicyController for "policy"."""
    _, _, path = tiny_trained
    kin = ReachEnv().sim.kin
    assert make_controller("naive", kin).preset == "naive"
    assert make_controller("tuned", kin).preset == "tuned"
    assert isinstance(make_controller("policy", kin, path), PolicyController)

    with pytest.raises(ValueError):
        make_controller("policy", kin)  # a policy needs a file


@pytest.fixture(scope="module")
def tiny_fine_vel(tmp_path_factory):
    """Like tiny_trained, but with the "fine_vel" observation layout."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, obs_layout="fine_vel")
    model = make_model(venv, n_steps=512, batch_size=128, n_epochs=2)
    model.learn(total_timesteps=1024)
    path = tmp_path_factory.mktemp("policy") / "tiny_fine_vel.npz"
    export_policy(model, venv, path)
    return model, venv, path


def test_numpy_policy_matches_sb3_with_fine_vel(tiny_fine_vel):
    """The exported policy remembers its layout and matches SB3 on fine_vel observations."""
    model, venv, path = tiny_fine_vel
    policy = PolicyController(ReachEnv().sim.kin, path)
    assert policy.obs_layout == "fine_vel"

    env = ReachEnv(obs_layout="fine_vel")
    obs, _ = env.reset(seed=0)
    for _ in range(50):
        expected, _ = model.predict(venv.normalize_obs(obs), deterministic=True)
        np.testing.assert_allclose(policy.act(obs), np.clip(expected, -1, 1), atol=1e-5)
        obs, *_ = env.step(np.random.default_rng(0).uniform(-1, 1, 5).astype(np.float32))


def test_policy_controller_feeds_previous_reading(tiny_fine_vel):
    """PolicyController remembers the last measured q, so its velocity input matches training."""
    _, _, path = tiny_fine_vel
    policy = PolicyController(ReachEnv().sim.kin, path)
    target = Target(pos=np.array([0.25, 0.05, 0.2]))
    q1 = HOME_Q + 0.01

    policy.reset()
    policy.step(HOME_Q, HOME_Q, target)
    first_action = policy.prev_action.copy()
    dq = policy.step(q1, HOME_Q, target)

    obs = policy_obs(policy.kin, q1, HOME_Q, target, first_action, HOME_Q, "fine_vel")
    np.testing.assert_array_equal(policy.last_obs, obs)
    assert dq.shape == (5,)
