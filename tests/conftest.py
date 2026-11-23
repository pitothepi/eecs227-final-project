"""Shared test helpers."""

import numpy as np

from so101ik.sampling import sample_valid_q
from so101ik.sim import SimArm


def valid_q(arm: SimArm, rng: np.random.Generator) -> np.ndarray:
    """A random collision-free joint pose with the gripper above the floor (see sampling.py)."""
    return sample_valid_q(arm, rng)
