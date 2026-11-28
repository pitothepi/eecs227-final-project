"""Turn a draggable 3D gizmo's pose into a ``Target``, and back into a marker to draw.

A gizmo in the browser has a full 6-DOF pose: a position and a rotation (quaternion ``wxyz``).
The SO-101 has only 5 joints, so a ``Target`` holds position + **pitch** + **roll**; yaw is
decided by where the target is (the base pan joint has to face it). This module does that
projection, using exactly the angle definitions of ``so101ik.kinematics``:

* The gizmo's x axis plays the gripper's approach axis ``a`` (column APPROACH_AXIS of the site
  rotation) and its y axis the lateral axis ``b`` (column LATERAL_AXIS).
* The heading frame comes from the target position: ``h`` points horizontally from the pan axis
  toward the target, ``n = z x h`` is the pitch axis, so ``h = n x z`` as in kinematics.
* pitch = ``atan2(a.z, a.h)``, roll = ``atan2(b.(a x n), b.n)``.

The arm's real heading can differ from this by a degree or two, because the gripper sits up to
~1 cm sideways of the pan axis's vertical plane (depends on the joint angles). Using the target
position alone keeps the conversion a pure function of the gizmo: the target never changes just
because the arm moved.

Numpy only. Read next: ``shapes.py``.
"""

from functools import cache

import numpy as np

from so101ik.kinematics import (
    APPROACH_AXIS,
    HOME_Q,
    LATERAL_AXIS,
    Z_WORLD,
    Kinematics,
    Target,
    quat_to_matrix,
)

#: Below this horizontal distance from the pan axis, metres, the heading is undefined (the target
#: is right above the base) and we fall back to straight ahead (+x).
MIN_HEADING_RADIUS = 1e-6


@cache
def pan_axis_xy() -> np.ndarray:
    """Horizontal position of the base pan joint's (vertical) axis.

    The pan joint sits a few cm in front of the base origin, so "the direction the arm faces to
    reach p" is measured from here, not from (0, 0).

    Returns:
        ``(x, y)`` of the pan axis, shape (2,), metres, base frame.
    """
    # _forward is Kinematics' internal chain walk; we only need joint 0's origin from it. The pan
    # joint's origin doesn't depend on any joint angle, so any q works.
    _, origins, _, _ = Kinematics()._forward(HOME_Q)

    return origins[0][:2].copy()


def heading_axes(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The arm's heading frame when its gripper is at ``pos`` (see the module docstring).

    Args:
        pos: Gripper position, shape (3,), metres, base frame.

    Returns:
        ``(h, n)``, each shape (3,), unit length: horizontal forward direction toward pos, and
        the horizontal pitch axis ``n = z x h``.
    """
    away = np.asarray(pos[:2], dtype=float) - pan_axis_xy()
    distance = np.linalg.norm(away)

    if distance < MIN_HEADING_RADIUS:
        h = np.array([1.0, 0.0, 0.0])
    else:
        h = np.array([away[0] / distance, away[1] / distance, 0.0])

    n = np.cross(Z_WORLD, h)

    return h, n


def pitch_roll_from_rotation(R: np.ndarray, pos: np.ndarray) -> tuple[float, float]:
    """Pitch and roll of a gripper rotation, in the heading frame at ``pos``.

    Same formulas as ``Kinematics._pitch_roll``; the tests check the two agree.

    Args:
        R: Gripper (or gizmo) rotation, shape (3, 3): column 0 = approach, column 1 = lateral.
        pos: Gripper position, shape (3,), metres (picks the heading frame).

    Returns:
        ``(pitch, roll)``, radians, each in (-pi, pi].
    """
    h, n = heading_axes(pos)
    a = R[:, APPROACH_AXIS]
    b = R[:, LATERAL_AXIS]

    pitch = np.arctan2(a @ Z_WORLD, a @ h)
    roll = np.arctan2(b @ np.cross(a, n), b @ n)

    return float(pitch), float(roll)


def rotation_from_pitch_roll(pos: np.ndarray, pitch: float, roll: float) -> np.ndarray:
    """The gripper rotation with the given pitch and roll at ``pos`` (the inverse of the above).

    The approach axis tips up from ``h`` by pitch: ``a = cos(pitch) h + sin(pitch) z``. The
    lateral axis turns about ``a`` from ``n`` by roll: ``b = cos(roll) n + sin(roll) (a x n)``.
    The third column completes a right-handed frame.

    Args:
        pos: Gripper position, shape (3,), metres (picks the heading frame).
        pitch: Pitch, radians.
        roll: Roll, radians.

    Returns:
        Rotation matrix, shape (3, 3), columns ``[a, b, a x b]``.
    """
    h, n = heading_axes(pos)

    a = np.cos(pitch) * h + np.sin(pitch) * Z_WORLD
    b = np.cos(roll) * n + np.sin(roll) * np.cross(a, n)
    c = np.cross(a, b)

    return np.column_stack([a, b, c])


def turn_rotation(R: np.ndarray, dpitch: float, droll: float) -> np.ndarray:
    """Turn a gripper rotation about its own axes, with no limits and without dropping yaw.

    Pitch turns about the lateral (y) axis and roll about the approach (x) axis. Positive pitch
    tips the approach axis up, which is a *negative* right-hand turn about y.

    Args:
        R: Rotation matrix, shape (3, 3), columns ``[approach, lateral, approach x lateral]``.
        dpitch: Pitch step, radians.
        droll: Roll step, radians.

    Returns:
        The turned rotation matrix, shape (3, 3).
    """
    cp, sp = np.cos(-dpitch), np.sin(-dpitch)
    cr, sr = np.cos(droll), np.sin(droll)

    about_y = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])

    # Multiplying on the right turns about the gripper's axes, not the world's.
    return R @ about_y @ about_x


def matrix_to_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a unit quaternion (the inverse of ``quat_to_matrix``).

    Picks the largest of w, x, y, z to divide by, so it stays accurate near 180 degree turns.

    Args:
        R: Rotation matrix, shape (3, 3).

    Returns:
        Quaternion, shape (4,), order (w, x, y, z), as viser and MuJoCo use.
    """
    trace = R[0, 0] + R[1, 1] + R[2, 2]

    if trace > 0.0:
        s = 2.0 * np.sqrt(1.0 + trace)  # s = 4 w
        quat = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])  # s = 4 x
        quat = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])  # s = 4 y
        quat = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])  # s = 4 z
        quat = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]

    quat = np.array(quat)

    return quat / np.linalg.norm(quat)


def gizmo_to_target(
    position: np.ndarray, wxyz: np.ndarray, w_pitch: float, w_roll: float, speed: float
) -> Target:
    """Build the Target a gizmo asks for. Any yaw in the gizmo is dropped (5-DOF arm).

    Args:
        position: Gizmo position, shape (3,), metres, base frame.
        wxyz: Gizmo rotation quaternion, shape (4,), (w, x, y, z).
        w_pitch: Pitch weight, 0..1.
        w_roll: Roll weight, 0..1.
        speed: Target.speed, fraction of the maximum joint speed, (0, 1].

    Returns:
        The Target.
    """
    pos = np.asarray(position, dtype=float).copy()
    R = quat_to_matrix(np.asarray(wxyz, dtype=float))
    pitch, roll = pitch_roll_from_rotation(R, pos)

    return Target(pos=pos, pitch=pitch, roll=roll, w_pitch=w_pitch, w_roll=w_roll, speed=speed)


def achievable_rotation(target: Target) -> np.ndarray:
    """The gripper rotation the arm will actually aim for at this target (no free yaw).

    Draw it as a marker so you can see what your gizmo rotation turned into.

    Args:
        target: The goal.

    Returns:
        Rotation matrix, shape (3, 3), columns ``[approach, lateral, approach x lateral]``.
    """
    return rotation_from_pitch_roll(target.pos, target.pitch, target.roll)
