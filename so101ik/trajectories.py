"""Shapes to trace in the air: functions of time that return a Target.

A trajectory is just ``target_fn(t) -> Target``, where t is seconds since the start. The control
loop (``loop.py``) asks for the target every tick and the controller chases it. By default,
shapes lie in a vertical plane facing the arm: as seen from the base, they go left/right and
up/down. Pass ``plane=(u, v)`` to put them in any other plane (the playground app does this).

Numpy only (runtime-safe).

Read next: ``loop.py``.
"""

from typing import Callable

import numpy as np

from so101ik.kinematics import Target

#: Default shape center: 30 cm in front of the base, 21 cm up, metres. Chosen by a sweep so that
#: every point of a DEFAULT_SIZE circle and square is reachable, with the gripper level (pitch 0)
#: or free. Feasible centers for that size span about x 0.28-0.32, z 0.20-0.22.
DEFAULT_CENTER = (0.30, 0.0, 0.21)

#: Default shape size: square side / circle diameter, metres.
DEFAULT_SIZE = 0.25

#: Named shape placements (center in metres, size = square side / circle diameter in metres).
#:   default:  in front of the arm, comfortably reachable everywhere.
#:   overhead: a circle passing ~3 cm in front of the base's vertical axis. No single "side"
#:             of the arm reaches all of it: the ideal motion swings the base ~180 deg once per
#:             lap, near the top where that swing barely moves the gripper (the singularity).
#:             Differential IK never starts that swing, so it gets pinned at the shoulder limit.
SCENARIOS = {
    "default": {"center": DEFAULT_CENTER, "size": DEFAULT_SIZE},
    "overhead": {"center": (0.03, 0.0, 0.37), "size": 0.14},
}

TargetFn = Callable[[float], Target]

#: Two orthonormal in-plane directions ``(u, v)``, each shape (3,). A shape's "sideways" runs
#: along u and its "up" along v. For the default plane, u = the arm's left and v = world up.
Plane = tuple[np.ndarray, np.ndarray]


def _plane_axes(center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors spanning the vertical plane that faces the arm at ``center``.

    Args:
        center: Shape center, shape (3,), metres, base frame.

    Returns:
        ``(left, up)``, each shape (3,): horizontal-sideways and vertical directions.
    """
    heading = np.arctan2(center[1], center[0])
    left = np.array([-np.sin(heading), np.cos(heading), 0.0])
    up = np.array([0.0, 0.0, 1.0])

    return left, up


def _make_target(pos: np.ndarray, level: bool, speed: float) -> Target:
    """A Target at pos: level (pitch 0, full pitch weight) or position-only."""
    if level:
        return Target(pos=pos, pitch=0.0, w_pitch=1.0, speed=speed)

    return Target(pos=pos, speed=speed)


def circle(
    center: np.ndarray,
    radius: float,
    period_s: float,
    level: bool = False,
    speed: float = 1.0,
    plane: Plane | None = None,
) -> TargetFn:
    """A circle, by default in the vertical plane facing the arm, starting at its rightmost point.

    Args:
        center: Circle center, shape (3,), metres, base frame.
        radius: Radius, metres.
        period_s: Time for one lap, seconds.
        level: If True, also ask for the gripper to stay level (pitch 0, weight 1).
        speed: Target.speed for every point (fraction of MAX_JOINT_SPEED).
        plane: In-plane unit directions ``(u, v)``, each shape (3,), orthonormal. None = the
            vertical plane facing the arm (see ``_plane_axes``).

    Returns:
        ``target_fn(t)`` giving the Target at time t seconds.
    """
    center = np.asarray(center, dtype=float)
    left, up = plane if plane is not None else _plane_axes(center)

    def target_fn(t: float) -> Target:
        angle = 2.0 * np.pi * t / period_s
        pos = center + radius * (-np.cos(angle) * left + np.sin(angle) * up)

        return _make_target(pos, level, speed)

    return target_fn


def square(
    center: np.ndarray,
    side: float,
    period_s: float,
    level: bool = False,
    speed: float = 1.0,
    plane: Plane | None = None,
) -> TargetFn:
    """A square, by default in the vertical plane facing the arm, traversed at constant speed.

    It starts at the lower-right corner (as seen from the base) and goes up first.

    Args:
        center: Square center, shape (3,), metres, base frame.
        side: Side length, metres.
        period_s: Time for one lap, seconds.
        level: If True, also ask for the gripper to stay level (pitch 0, weight 1).
        speed: Target.speed for every point (fraction of MAX_JOINT_SPEED).
        plane: In-plane unit directions ``(u, v)``, each shape (3,), orthonormal. None = the
            vertical plane facing the arm (see ``_plane_axes``).

    Returns:
        ``target_fn(t)`` giving the Target at time t seconds.
    """
    center = np.asarray(center, dtype=float)
    left, up = plane if plane is not None else _plane_axes(center)
    half = side / 2.0
    corners = [  # counter-clockwise as seen from the base
        center - half * left - half * up,
        center - half * left + half * up,
        center + half * left + half * up,
        center + half * left - half * up,
    ]

    def target_fn(t: float) -> Target:
        lap_fraction = (t / period_s) % 1.0
        edge = int(lap_fraction * 4)  # which side we're on, 0..3
        along = lap_fraction * 4 - edge  # how far along that side, 0..1
        start, end = corners[edge], corners[(edge + 1) % 4]

        return _make_target(start + along * (end - start), level, speed)

    return target_fn
