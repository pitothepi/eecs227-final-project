"""The exported numpy policy must act exactly like the trained SB3 policy."""

import numpy as np
import pytest

from so101ik.controllers import (EXPO_LINEAR, MAX_STEP, RAW_ACTION_BOUND, PolicyController, action_to_dq,
                                  make_controller, step_limit)
from so101ik.env import ReachEnv
from so101ik.kinematics import HOME_Q, Target
from so101ik.obs import policy_obs
from so101ik.training import export_policy, make_model, make_vec_env
from so101ik.zero_bias import ZeroErrorSync, sync_zero_error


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
    assert make_controller("fitted", kin).gain == 0.3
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


def test_relative_action_scales_with_speed():
    """"relative" (v1-v4): dq = action * step_limit, so a = 1 is the current speed limit."""
    a = np.array([1.0, -0.5, 0.2, 0.0, 0.1])
    target = Target(pos=np.zeros(3), speed=0.3)
    np.testing.assert_allclose(action_to_dq(a, target, "relative"), a * step_limit(target))


def test_absolute_action_is_fixed_radians_capped_by_speed():
    """"absolute": small actions mean the same radians at any speed; big ones are capped by
    the speed limit with their direction kept (like DLS's limit_step)."""
    small = np.array([0.05, -0.02, 0.0, 0.01, 0.0])
    for speed in (0.1, 1.0):
        target = Target(pos=np.zeros(3), speed=speed)
        np.testing.assert_allclose(action_to_dq(small, target, "absolute"), small * MAX_STEP)

    big = np.array([1.0, 0.5, 0.0, 0.0, 0.0])
    slow = Target(pos=np.zeros(3), speed=0.3)
    dq = action_to_dq(big, slow, "absolute")
    assert np.isclose(np.max(np.abs(dq)), step_limit(slow))
    np.testing.assert_allclose(dq / np.linalg.norm(dq), big / np.linalg.norm(big))


@pytest.fixture(scope="module")
def tiny_sde(tmp_path_factory):
    """Like tiny_trained, but with gSDE, env-side tanh squashing and "absolute" action units."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, obs_layout="multi", action_mode="absolute",
                        squash=True)
    model = make_model(venv, sde=True, n_steps=512, batch_size=128, n_epochs=2)
    model.learn(total_timesteps=1024)
    path = tmp_path_factory.mktemp("policy") / "tiny_sde.npz"
    export_policy(model, venv, path)
    return model, venv, path


def test_numpy_policy_matches_sb3_with_squash(tiny_sde):
    """A squashing export runs tanh(SB3's deterministic raw action), i.e. what the env executed."""
    model, venv, path = tiny_sde
    policy = PolicyController(ReachEnv().sim.kin, path)
    assert policy.squash and policy.action_mode == "absolute"

    env = ReachEnv(obs_layout="multi", action_mode="absolute", squash=True)
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(50):
        raw, _ = model.predict(venv.normalize_obs(obs), deterministic=True)  # clipped to +/-3 by SB3
        np.testing.assert_allclose(policy.act(obs), np.tanh(raw), atol=1e-5)
        obs, *_ = env.step(rng.uniform(-3, 3, 5).astype(np.float32))


def test_squashing_env_executes_tanh_of_raw_action():
    """With squash=True the env bounds the raw action to +/-3, executes tanh of it (so q_cmd moves
    by action_to_dq(tanh(raw))), and feeds tanh(raw) back as prev_action."""
    env = ReachEnv(obs_noise=0.0, obs_layout="multi", action_mode="absolute", squash=True)
    env.reset(seed=3)
    q_cmd, target = env.q_cmd.copy(), env.target
    raw = np.array([2.0, -0.5, 0.1, 7.0, 0.0], dtype=np.float32)

    env.step(raw)

    executed = np.tanh(np.clip(raw, -RAW_ACTION_BOUND, RAW_ACTION_BOUND))
    expected = np.clip(q_cmd + action_to_dq(executed, target, "absolute"), env.sim.kin.q_lo,
                       env.sim.kin.q_hi)
    np.testing.assert_allclose(env.q_cmd, expected, atol=1e-6)
    np.testing.assert_allclose(env.prev_action, executed, atol=1e-6)


def test_raw_bound_is_saved_and_used(tmp_path):
    """A squashing run's raw bound is exported, and PolicyController clips to it (not to the
    default), so the deployed action is exactly what the env executed."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, obs_layout="multi", action_mode="absolute",
                        squash=True, raw_bound=10.0)
    assert venv.action_space.high[0] == 10.0
    model = make_model(venv, sde=True, n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=256)
    path = tmp_path / "wide.npz"
    export_policy(model, venv, path)

    policy = PolicyController(ReachEnv().sim.kin, path)
    assert policy.raw_bound == 10.0

    env = ReachEnv(obs_layout="multi", action_mode="absolute", squash=True, raw_bound=10.0)
    obs, _ = env.reset(seed=0)
    raw, _ = model.predict(venv.normalize_obs(obs), deterministic=True)
    np.testing.assert_allclose(policy.act(obs), np.tanh(raw), atol=1e-5)
    venv.close()


def test_wider_raw_bound_keeps_effort_slope():
    """With raw_bound 10, a raw output of 8 costs more effort than 3 (with bound 3 both clip to 3
    and cost the same: the flat zone v7a's means wandered into)."""
    rewards = {}
    for bound in (3.0, 10.0):
        for raw in (3.0, 8.0):
            env = ReachEnv(obs_noise=0.0, obs_layout="multi", action_mode="absolute", squash=True,
                           raw_bound=bound, reward="v3_smooth")
            env.reset(seed=0)
            _, r, *_ = env.step(np.array([raw, 0, 0, 0, 0], dtype=np.float32))
            rewards[bound, raw] = r

    assert np.isclose(rewards[3.0, 3.0], rewards[3.0, 8.0])
    assert rewards[10.0, 8.0] < rewards[10.0, 3.0] - 2.0  # 0.05 * (64 - 9) = 2.75 more effort


def test_cubic_action_is_fine_near_zero_and_full_at_one():
    """"cubic": dq = a^3 * MAX_STEP (capped by speed). a = 1 is still the full step; a = 0.2 is
    0.8 mrad instead of 20, so small output errors barely move the arm."""
    fast = Target(pos=np.zeros(3), speed=1.0)
    full = action_to_dq(np.array([1.0, -1.0, 0, 0, 0]), fast, "cubic")
    np.testing.assert_allclose(full[:2], [MAX_STEP, -MAX_STEP])

    small = action_to_dq(np.full(5, 0.2), fast, "cubic")
    np.testing.assert_allclose(small, np.full(5, 0.008 * MAX_STEP))

    slow = Target(pos=np.zeros(3), speed=0.3)
    assert np.max(np.abs(action_to_dq(np.ones(5), slow, "cubic"))) <= step_limit(slow) + 1e-12


def test_expo_action_has_a_slope_at_zero():
    """"expo" = linear share EXPO_LINEAR + cubic rest: a = 1 is the full step, and unlike pure
    cubic it keeps a non-zero slope at a = 0 (so PPO never loses the gradient there)."""
    fast = Target(pos=np.zeros(3), speed=1.0)
    np.testing.assert_allclose(action_to_dq(np.ones(5), fast, "expo"), np.full(5, MAX_STEP))

    tiny = 1e-4
    slope = action_to_dq(np.full(5, tiny), fast, "expo")[0] / (tiny * MAX_STEP)
    assert np.isclose(slope, EXPO_LINEAR, rtol=1e-3)
    assert action_to_dq(np.full(5, tiny), fast, "cubic")[0] / (tiny * MAX_STEP) < 1e-6


@pytest.fixture(scope="module")
def tiny_zero_bias_export(tmp_path_factory):
    """A barely-trained zero-bias gSDE model (multi, absolute, squashed), exported to .npz."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, obs_layout="multi", action_mode="absolute",
                        squash=True)
    model = make_model(venv, device="cpu", sde=True, zero_bias=True,
                       n_steps=256, batch_size=64, n_epochs=2)
    model.learn(total_timesteps=512, callback=ZeroErrorSync())
    sync_zero_error(model, venv)
    path = tmp_path_factory.mktemp("policy") / "tiny_zero_bias.npz"
    export_policy(model, venv, path)

    return model, venv, path


def test_numpy_zero_bias_matches_sb3(tiny_zero_bias_export):
    """The numpy zero-bias forward pass equals tanh(SB3's deterministic raw action)."""
    model, venv, path = tiny_zero_bias_export
    policy = PolicyController(ReachEnv().sim.kin, path)
    assert policy.zero_bias

    env = ReachEnv(obs_layout="multi", action_mode="absolute", squash=True)
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(50):
        raw, _ = model.predict(venv.normalize_obs(obs), deterministic=True)
        np.testing.assert_allclose(policy.act(obs), np.tanh(raw), atol=1e-5)
        obs, *_ = env.step(rng.uniform(-3, 3, 5).astype(np.float32))


def test_zero_bias_policy_holds_still_at_the_target(tiny_zero_bias_export):
    """At zero pose error the joint step is exactly 0, whatever the previous action and lag."""
    _, _, path = tiny_zero_bias_export
    policy = PolicyController(ReachEnv().sim.kin, path)
    q = HOME_Q + np.array([0.1, -0.2, 0.1, 0.05, 0.3])
    pos, _ = policy.kin.fk(q)
    pitch, roll = policy.kin.task(q)[3:]
    target = Target(pos=pos, pitch=float(pitch), roll=float(roll), w_pitch=1.0, w_roll=0.1)

    policy.reset()
    policy.prev_action = np.full(5, 0.7, dtype=np.float32)
    dq = policy.step(q, q + 0.02, target)

    np.testing.assert_array_equal(dq, np.zeros(5))
    assert np.max(np.abs(policy.step(q + 0.05, q, target))) > 0  # off target: it moves


def test_older_exports_are_not_zero_bias(tiny_sde):
    """Exports without the zero_bias key load as plain policies."""
    _, _, path = tiny_sde
    assert PolicyController(ReachEnv().sim.kin, path).zero_bias is False


def test_zero_bias_multi_w_holds_still_at_any_tilt_on_position_only_targets(tmp_path):
    """With weighted angle errors, a zero-bias policy is exactly still once the position matches,
    whatever the tilt, when the target doesn't weight the tilt (v12's reason to exist)."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, obs_layout="multi_w",
                        action_mode="absolute", squash=True)
    model = make_model(venv, device="cpu", sde=True, zero_bias=True,
                       n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=256, callback=ZeroErrorSync())
    export_policy(model, venv, tmp_path / "w.npz")
    venv.close()

    policy = PolicyController(ReachEnv().sim.kin, tmp_path / "w.npz")
    pos, _ = policy.kin.fk(HOME_Q)
    position_only = Target(pos=pos, pitch=1.0, roll=1.0, w_pitch=0.0, w_roll=0.0)
    tilt_matters = Target(pos=pos, pitch=1.0, roll=1.0, w_pitch=1.0, w_roll=0.0)

    policy.reset()
    np.testing.assert_array_equal(policy.step(HOME_Q, HOME_Q, position_only), np.zeros(5))
    assert np.max(np.abs(policy.step(HOME_Q, HOME_Q, tilt_matters))) > 0
