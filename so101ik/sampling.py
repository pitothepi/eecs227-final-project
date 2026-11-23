"""Random start poses and random targets.

The RL environment trains on targets drawn here, and the reach benchmark draws its test problems
from the same functions. So "the task the policy learned" and "the task we evaluate" match by
construction.

Targets are made by picking a random collision-free joint pose and taking its gripper pose. That
guarantees the target is reachable. Sometimes ("mixed" targets) the position comes from one pose
and the pitch/roll from another. Such targets are usually impossible to meet exactly, which tests
how a controller trades position against orientation.

Needs MuJoCo (collision checks), so it's sim-side only.

Read next: ``benchmark.py`` or ``env.py``.
"""

import numpy as np

from so101ik.kinematics import Target
from so101ik.sim import SimArm

#: Fraction of each joint's range used for random poses. <1 keeps poses away from hard stops.
LIMIT_MARGIN = 0.9

#: Lowest allowed gripper height for sampled poses, metres (keeps targets off the floor).
MIN_HEIGHT = 0.03

#: Probability that a target is "mixed" (position and orientation from different poses).
MIXED_PROB = 0.2

#: Possible orientation weights, and how often each is drawn (independently for pitch and roll).
#: 0 = don't care, 0.1 = mild preference, 1 = full weight.
WEIGHT_CHOICES = (0.0, 0.1, 1.0)
WEIGHT_PROBS = (0.3, 0.2, 0.5)


def sample_valid_q(sim: SimArm, rng: np.random.Generator) -> np.ndarray:
    """A random joint pose that is collision-free with the gripper above MIN_HEIGHT.

    Uses rejection sampling: draw uniformly inside the (shrunk) limits until a pose passes.
    Note: this teleports ``sim`` to the returned pose, so use a scratch SimArm, not one you're
    running a controller on.

    Args:
        sim: A SimArm used for collision checking.
        rng: Random number generator.

    Returns:
        Joint angles, shape (5,), radians.
    """
    while True:
        q = rng.uniform(LIMIT_MARGIN * sim.kin.q_lo, LIMIT_MARGIN * sim.kin.q_hi)
        sim.reset(q)
        if not sim.in_collision() and sim.site_pos()[2] > MIN_HEIGHT:
            return q


def sample_target(
    sim: SimArm, rng: np.random.Generator, speed: float = 1.0
) -> tuple[Target, bool, np.ndarray]:
    """A random target: the pose of a random valid joint configuration, sometimes "mixed".

    Args:
        sim: A scratch SimArm used for collision checking (it gets teleported).
        rng: Random number generator.
        speed: Target.speed for the returned target.

    Returns:
        ``(target, mixed, q_goal)``: the target; whether its orientation came from a different
        pose than its position; and the joint pose its position came from, shape (5,), radians.
    """
    q_goal = sample_valid_q(sim, rng)
    x = sim.kin.task(q_goal)
    mixed = rng.random() < MIXED_PROB
    if mixed:
        x_other = sim.kin.task(sample_valid_q(sim, rng))
        pitch, roll = x_other[3], x_other[4]
    else:
        pitch, roll = x[3], x[4]
    w_pitch, w_roll = rng.choice(WEIGHT_CHOICES, size=2, p=WEIGHT_PROBS)
    target = Target(pos=x[:3], pitch=float(pitch), roll=float(roll),
                    w_pitch=float(w_pitch), w_roll=float(w_roll), speed=speed)
    return target, bool(mixed), q_goal
