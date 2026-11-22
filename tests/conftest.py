"""Shared test helpers."""

import numpy as np

from so101ik.sim import SimArm


def valid_q(arm: SimArm, rng: np.random.Generator) -> np.ndarray:
    """A random joint pose (90% of the limits) that is collision-free with the gripper above 3 cm."""
    while True:
        q = rng.uniform(0.9 * arm.kin.q_lo, 0.9 * arm.kin.q_hi)
        arm.reset(q)
        if not arm.in_collision() and arm.site_pos()[2] > 0.03:
            return q
