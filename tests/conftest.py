"""Shared test helpers."""

from pathlib import Path

import numpy as np
import pytest

from so101ik.obs import obs_dim
from so101ik.sampling import PosePool, build_pose_qs, make_pool, sample_valid_q
from so101ik.sim import SimArm

#: Hidden layer width of the tiny stand-in policy. Real exports use 64 or more.
TINY_HIDDEN = 8


def valid_q(arm: SimArm, rng: np.random.Generator) -> np.ndarray:
    """A random collision-free joint pose with the gripper above the floor (see sampling.py)."""
    return sample_valid_q(arm, rng)


def write_tiny_policy(
    path: Path,
    seed: int = 0,
    obs_layout: str = "base",
    action_mode: str = "relative",
    squash: bool = False,
) -> Path:
    """Write an untrained policy .npz in the exact format of ``training.export_policy``.

    Random small weights, identity normalization. It acts nonsensically but exercises the whole
    PolicyController path without torch or a real training run.

    Args:
        path: Where to write the .npz.
        seed: Random seed for the weights.
        obs_layout: Observation layout it claims to be trained with (see ``obs.OBS_LAYOUTS``).
        action_mode: "relative" or "absolute" (see ``controllers.ACTION_MODES``).
        squash: Whether actions are tanh-squashed rather than clipped.

    Returns:
        The path written.
    """
    rng = np.random.default_rng(seed)
    n_obs = obs_dim(obs_layout)
    sizes = [n_obs, TINY_HIDDEN, TINY_HIDDEN, 5]
    arrays = {}

    for i in range(len(sizes) - 1):
        arrays[f"W{i}"] = 0.1 * rng.normal(size=(sizes[i + 1], sizes[i])).astype(np.float32)
        arrays[f"b{i}"] = np.zeros(sizes[i + 1], dtype=np.float32)

    np.savez(
        path,
        obs_mean=np.zeros(n_obs),
        obs_var=np.ones(n_obs),
        epsilon=np.array(1e-8),
        clip_obs=np.array(10.0),
        n_layers=np.array(len(sizes) - 1),
        obs_layout=np.array(obs_layout),
        action_mode=np.array(action_mode),
        squash=np.array(squash),
        **arrays,
    )

    return path


@pytest.fixture
def tiny_policy_dir(tmp_path: Path) -> Path:
    """A policies folder with two tiny stand-in policies: ``a.npz`` (oldest format) and ``b.npz`` (newest)."""
    write_tiny_policy(tmp_path / "a.npz", seed=0)
    write_tiny_policy(tmp_path / "b.npz", seed=1, obs_layout="multi", action_mode="absolute", squash=True)

    return tmp_path


@pytest.fixture
def small_pool() -> PosePool:
    """A tiny voxel-balanced pose pool (the real one has 500k poses and takes a minute to build)."""
    sim = SimArm()
    q = build_pose_qs(sim, 40, margin=1.0, seed=2)
    positions = np.array([sim.kin.task(qi)[:3] for qi in q])

    return make_pool(q, positions)
