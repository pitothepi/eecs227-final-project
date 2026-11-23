"""The zero-bias policy outputs exactly zero at zero pose error, and only there."""

import numpy as np
import pytest

from so101ik.env import ReachEnv
from so101ik.obs import error_indices
from so101ik.training import make_model, make_vec_env
from so101ik.zero_bias import ZeroBiasPolicy, ZeroErrorSync, normalized_zero, sync_zero_error


def raw_observations(n: int) -> np.ndarray:
    """Raw (unnormalized) "multi" observations from a random-action rollout."""
    env = ReachEnv(obs_layout="multi", action_mode="absolute", squash=True)
    obs, _ = env.reset(seed=1)
    rng = np.random.default_rng(1)
    rows = []

    for _ in range(n):
        rows.append(obs)
        obs, *_ = env.step(rng.uniform(-3, 3, 5).astype(np.float32))

    return np.array(rows)


def with_zero_error(raw_obs: np.ndarray) -> np.ndarray:
    """The same raw observation with every pose-error entry set to 0."""
    zeroed = raw_obs.copy()
    zeroed[error_indices("multi")] = 0.0

    return zeroed


@pytest.fixture(scope="module")
def tiny_zero_bias():
    """A zero-bias gSDE model trained for a few hundred steps, with its stats synced."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, obs_layout="multi",
                        action_mode="absolute", squash=True)
    model = make_model(venv, device="cpu", sde=True, zero_bias=True,
                       n_steps=256, batch_size=64, n_epochs=2)
    model.learn(total_timesteps=512, callback=ZeroErrorSync())
    sync_zero_error(model, venv)  # match the statistics as they are now, after the last rollout

    return model, venv


def test_mean_is_exactly_zero_at_zero_error(tiny_zero_bias):
    """The deterministic action is 0 when the error entries read zero, and not otherwise."""
    model, venv = tiny_zero_bias

    for raw in raw_observations(20):
        at_target, _ = model.predict(venv.normalize_obs(with_zero_error(raw)), deterministic=True)
        anywhere, _ = model.predict(venv.normalize_obs(raw), deterministic=True)

        np.testing.assert_allclose(at_target, 0.0, atol=1e-6)
        assert np.max(np.abs(anywhere)) > 1e-4


def test_exploration_survives_at_zero_error(tiny_zero_bias):
    """With gSDE, sampled actions at zero error are not all zero (the policy still explores)."""
    model, venv = tiny_zero_bias
    model.policy.reset_noise()
    obs = venv.normalize_obs(with_zero_error(raw_observations(1)[0]))

    sampled, _ = model.predict(obs, deterministic=False)

    assert np.max(np.abs(sampled)) > 1e-4


def test_sync_sets_the_normalized_zero(tiny_zero_bias):
    """At each rollout start the callback copies VecNormalize's "zero error" into the policy."""
    model, venv = tiny_zero_bias
    extractor = model.policy.mlp_extractor
    extractor.zero_error_obs.fill_(123.0)

    callback = ZeroErrorSync()
    callback.init_callback(model)
    callback.on_rollout_start()

    np.testing.assert_allclose(extractor.zero_error_obs.cpu().numpy(), normalized_zero(venv))


def test_zero_bias_without_sde():
    """With plain Gaussian exploration the zero-bias policy is also exactly zero at zero error."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, obs_layout="multi")
    model = make_model(venv, device="cpu", zero_bias=True, n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=256, callback=ZeroErrorSync())
    sync_zero_error(model, venv)

    assert isinstance(model.policy, ZeroBiasPolicy)
    raw = ReachEnv(obs_layout="multi").reset(seed=2)[0]
    action, _ = model.predict(venv.normalize_obs(with_zero_error(raw)), deterministic=True)
    np.testing.assert_allclose(action, 0.0, atol=1e-6)
    venv.close()
