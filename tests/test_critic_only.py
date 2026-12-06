"""Tests for the streak bonus and the critic-only streak input (env.py, critic_only.py)."""

import numpy as np
import pytest
import torch as th

from so101ik.controllers import PolicyController
from so101ik.critic_only import CriticOnlyPolicy, actor_indices
from so101ik.env import REWARDS, ReachEnv, critic_only_features, reward
from so101ik.kinematics import HOME_Q, Target
from so101ik.obs import obs_dim
from so101ik.sampling import Segment
from so101ik.training import export_policy, make_model, make_vec_env, resume_run, save_run

STREAK = REWARDS["v3_hold_streak"]
ZERO = np.zeros(5)


def hold_here(env: ReachEnv) -> Target:
    """Make the env's current segment a long hold at the arm's own pose (so it's on target)."""
    x = env.sim.kin.task(env.sim.read_q())
    here = Target(pos=x[:3], pitch=float(x[3]), roll=float(x[4]))
    env.segment = Segment(start=here, end=here, ticks=1000, moving=False, mixed=False)
    env.segment_tick = 0
    env.target = here

    return here


def test_streak_bonus_ramps_up_over_streak_ticks_then_stays():
    """The bonus is streak_bonus * k / streak_ticks, capped at streak_bonus from k = streak_ticks."""
    target = Target(pos=np.array([0.2, 0.0, 0.1]))
    base = reward(ZERO, target, ZERO, ZERO, STREAK, streak=0)

    def extra(k: int) -> float:
        return reward(ZERO, target, ZERO, ZERO, STREAK, streak=k) - base

    assert np.isclose(extra(1), STREAK.streak_bonus / STREAK.streak_ticks)
    assert np.isclose(extra(15), STREAK.streak_bonus * 15 / STREAK.streak_ticks)
    assert np.isclose(extra(30), STREAK.streak_bonus)
    assert np.isclose(extra(300), STREAK.streak_bonus)


def test_only_streak_rewards_have_a_critic_only_entry_and_it_comes_last():
    """The streak entry sits right after the policy's observation; other rewards add none."""
    assert critic_only_features("multi_w_fine", REWARDS["v3_hold"]) == {}
    assert critic_only_features("multi_w_fine", STREAK) == {"streak": obs_dim("multi_w_fine")}


@pytest.mark.filterwarnings("ignore:.*infinity:UserWarning")
def test_env_streak_entry_counts_ticks_on_target_and_restarts_on_a_switch():
    """The streak entry is k / 30 while holding on target, and 0 again right after a switch."""
    env = ReachEnv(reward="v3_hold_streak", obs_noise=0.0)
    obs, _ = env.reset(seed=0)
    streak = env.critic_only["streak"]
    assert obs.shape == (obs_dim("base") + 1,) and obs[streak] == 0.0

    hold_here(env)
    for k in range(1, 6):
        obs, *_ = env.step(np.zeros(5, dtype=np.float32))
        assert np.isclose(obs[streak], k / STREAK.streak_ticks)

    # Make the hold end on the next tick: the old target's view keeps the streak, the new one
    # starts over.
    env.segment = Segment(start=env.target, end=env.target, ticks=env.segment_tick + 1,
                          moving=False, mixed=False)
    obs, *_, info = env.step(np.zeros(5, dtype=np.float32))
    assert np.isclose(info["segment_end_obs"][streak], 6 / STREAK.streak_ticks)
    assert obs[streak] == 0.0


def streak_model():
    """A small PPO model on a streak-reward env, plus its env."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, reward="v3_hold_streak")
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)

    return model, venv


def test_actor_ignores_the_streak_entry_by_name_and_the_critic_reads_it():
    """Changing only the streak entry leaves the action unchanged and moves the value."""
    model, venv = streak_model()
    policy = model.policy
    streak = venv.get_attr("critic_only")[0]["streak"]
    assert isinstance(policy, CriticOnlyPolicy)
    assert policy.mlp_extractor.describe() == f"actor ignores: streak (entry {streak} of {streak + 1})"

    obs = th.randn(4, streak + 1)
    other = obs.clone()
    other[:, streak] += 3.0

    with th.no_grad():
        same_action = policy.get_distribution(obs).distribution.mean
        other_action = policy.get_distribution(other).distribution.mean
        values, other_values = policy.predict_values(obs), policy.predict_values(other)

    th.testing.assert_close(same_action, other_action)
    assert not th.allclose(values, other_values)
    venv.close()


def test_export_leaves_the_streak_out_so_the_runtime_policy_is_unchanged(tmp_path):
    """The exported file has the policy's own observation size and runs in PolicyController."""
    model, venv = streak_model()
    path = tmp_path / "policy.npz"

    export_policy(model, venv, path)
    data = np.load(path)
    controller = PolicyController(venv.get_attr("sim")[0].kin, path)

    assert data["obs_mean"].shape == (obs_dim("base"),)
    assert data["W0"].shape[1] == obs_dim("base")
    assert controller.step(HOME_Q, HOME_Q, Target(pos=np.array([0.2, 0.0, 0.1]))).shape == (5,)
    venv.close()


def test_widening_a_run_keeps_its_actor_and_starts_the_critic_where_it_was(tmp_path):
    """Resuming a plain run with the streak reward: same actions and values, plus a streak input."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, reward="v3_hold")
    old = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1, sde=True)
    old.learn(total_timesteps=512)
    save_run(old, venv, tmp_path)

    new, new_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu",
                               reward="v3_hold_streak")

    # The same raw observations, seen through each run's normalization.
    raw = venv.unnormalize_obs(th.randn(4, obs_dim("base")).numpy())
    raw_wide = np.concatenate([raw, np.full((4, 1), 0.5)], axis=1)
    old_in = th.as_tensor(venv.normalize_obs(raw), dtype=th.float32)
    new_in = th.as_tensor(new_venv.normalize_obs(raw_wide), dtype=th.float32)

    with th.no_grad():
        th.testing.assert_close(old.policy.get_distribution(old_in).distribution.mean,
                                new.policy.get_distribution(new_in).distribution.mean)
        th.testing.assert_close(old.policy.predict_values(old_in),
                                new.policy.predict_values(new_in))

    assert isinstance(new.policy, CriticOnlyPolicy)
    assert new.num_timesteps == old.num_timesteps
    assert actor_indices(obs_dim("base") + 1, new.policy.critic_only) == list(range(obs_dim("base")))
    venv.close()
    new_venv.close()


def test_a_streak_run_saves_and_resumes_as_a_critic_only_run(tmp_path):
    """Saving and resuming a streak run keeps the critic-only policy and its named entry."""
    model, venv = streak_model()
    model.learn(total_timesteps=256)
    save_run(model, venv, tmp_path)

    resumed, resumed_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")

    assert isinstance(resumed.policy, CriticOnlyPolicy)
    assert resumed.policy.critic_only == {"streak": obs_dim("base")}
    venv.close()
    resumed_venv.close()
