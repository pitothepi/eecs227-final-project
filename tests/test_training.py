"""Tests for the training setup."""

import numpy as np

from so101ik.env import EPISODE_TICKS
from so101ik.training import make_vec_env


def test_vec_env_reports_episode_returns():
    """Finished episodes report their return/length, so TensorBoard gets rollout/ep_rew_mean."""
    venv = make_vec_env(n_envs=1)
    venv.reset()
    infos = []

    for _ in range(EPISODE_TICKS):
        _, _, _, infos = venv.step(np.zeros((1, 5), dtype=np.float32))

    assert "episode" in infos[0]
    assert infos[0]["episode"]["l"] == EPISODE_TICKS
    venv.close()
