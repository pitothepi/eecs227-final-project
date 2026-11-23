"""BatchedSubprocVecEnv must behave exactly like SB3's simple DummyVecEnv, only faster."""

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from so101ik.batched_vec_env import BatchedSubprocVecEnv
from so101ik.env import EPISODE_TICKS, ReachEnv


def test_matches_dummy_vec_env():
    """Same seeds and actions give identical observations, rewards and dones."""
    batched = BatchedSubprocVecEnv(ReachEnv, n_workers=2, envs_per_worker=2)
    reference = DummyVecEnv([ReachEnv for _ in range(4)])
    batched.seed(0)
    reference.seed(0)

    np.testing.assert_array_equal(batched.reset(), reference.reset())

    rng = np.random.default_rng(0)
    for _ in range(50):
        actions = rng.uniform(-1, 1, (4, 5)).astype(np.float32)
        obs_b, rew_b, done_b, _ = batched.step(actions)
        obs_r, rew_r, done_r, _ = reference.step(actions)

        np.testing.assert_array_equal(obs_b, obs_r)
        np.testing.assert_array_equal(rew_b, rew_r)
        np.testing.assert_array_equal(done_b, done_r)

    batched.close()


def test_auto_resets_at_episode_end():
    """When episodes time out: done is set, the final obs is kept in info, and the env restarts."""
    venv = BatchedSubprocVecEnv(ReachEnv, n_workers=1, envs_per_worker=2)
    venv.seed(1)
    venv.reset()
    zeros = np.zeros((2, 5), dtype=np.float32)

    for _ in range(EPISODE_TICKS - 1):
        _, _, dones, _ = venv.step(zeros)
        assert not dones.any()

    obs, _, dones, infos = venv.step(zeros)

    assert dones.all()
    for i in range(2):
        assert infos[i]["TimeLimit.truncated"]  # a time limit, not a failure
        assert infos[i]["terminal_observation"].shape == obs[i].shape
        assert not np.array_equal(infos[i]["terminal_observation"], obs[i])  # obs is the new episode's

    venv.close()


def test_close_stops_workers():
    """close() ends every worker process."""
    venv = BatchedSubprocVecEnv(ReachEnv, n_workers=2, envs_per_worker=1)
    processes = list(venv.processes)
    venv.close()

    for process in processes:
        process.join(timeout=5)
        assert not process.is_alive()


def test_commands_after_an_interrupted_step_get_correct_answers():
    """If a step was sent but its replies never read (Ctrl-C mid-step), later commands still work.

    Regression: stopping v2b with Ctrl-C mid-step left stale step replies in the pipes, so the
    save's get_attr read step results instead of the attribute.
    """
    venv = BatchedSubprocVecEnv(ReachEnv, n_workers=2, envs_per_worker=2)
    venv.reset()
    venv.step_async(np.zeros((4, 5), dtype=np.float32))  # ...and never call step_wait

    assert venv.get_attr("obs_layout") == ["base"] * 4
    venv.close()
