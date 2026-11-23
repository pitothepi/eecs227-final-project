"""Tests for the training setup."""

import numpy as np

from so101ik.env import EPISODE_TICKS
from so101ik.batched_vec_env import BatchedSubprocVecEnv
from so101ik.training import make_model, make_vec_env


def test_vec_env_reports_episode_returns():
    """Finished episodes report their return/length, so TensorBoard gets rollout/ep_rew_mean."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    venv.reset()
    infos = []

    for _ in range(EPISODE_TICKS):
        _, _, _, infos = venv.step(np.zeros((1, 5), dtype=np.float32))

    assert "episode" in infos[0]
    assert infos[0]["episode"]["l"] == EPISODE_TICKS
    venv.close()


def test_vec_env_uses_batched_workers():
    """make_vec_env lays out n_workers x envs_per_worker environments in batched worker processes."""
    venv = make_vec_env(n_workers=2, envs_per_worker=3)
    assert venv.num_envs == 6
    assert isinstance(venv.venv.venv, BatchedSubprocVecEnv)  # VecNormalize(VecMonitor(batched))
    venv.close()


def test_make_model_uses_requested_device():
    """make_model puts the networks on the requested device ("cpu" here, so it runs anywhere)."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu")
    assert model.device.type == "cpu"
    venv.close()
