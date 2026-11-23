"""Trajectory mode: GUI settings + a plane gizmo -> a target function, and the path to draw.

The shapes themselves come from ``so101ik.trajectories`` (``circle`` and ``square``), the same
ones ``apps/trace.py`` scores. The playground only chooses *where* they go: the gizmo's position
is the shape's centre, and its rotation picks the plane. The gizmo's y axis is the shape's
"sideways" and its z axis the shape's "up", so its x axis is the plane's normal. An unrotated
gizmo at ``DEFAULT_CENTER`` therefore gives exactly the shapes ``apps/trace.py`` traces.

Unlike ``trajectories``, the orientation request is free here: any pitch and roll, each with a
weight. "Keep level" is just pitch 0 with weight 1.

Numpy only. Read next: ``meshes.py``.
"""

from dataclasses import dataclass, replace

import numpy as np

from so101ik.kinematics import Z_WORLD, Target, quat_to_matrix
from so101ik.trajectories import Plane, TargetFn, circle, square
from so101play.poses import heading_axes, matrix_to_wxyz

#: Shapes the GUI offers.
SHAPES = ("circle", "square")

#: Number of points in the drawn path (one lap). More = smoother corners on screen, more data
#: sent to the browser on every drag.
PATH_POINTS = 121


@dataclass(frozen=True)
class TrajectorySettings:
    """Everything about a traced shape except where it is (that comes from the gizmo).

    Attributes:
        shape: "circle" or "square".
        size: Circle diameter or square side, metres.
        period_s: Time for one lap, seconds.
        speed: Target.speed for every point, fraction of the maximum joint speed, (0, 1].
        pitch: Desired gripper pitch along the path, radians (0 = level).
        roll: Desired gripper roll along the path, radians.
        w_pitch: Pitch weight, 0..1 (0 = pitch doesn't matter).
        w_roll: Roll weight, 0..1 (0 = roll doesn't matter).
    """

    shape: str
    size: float
    period_s: float
    speed: float
    pitch: float
    roll: float
    w_pitch: float
    w_roll: float


def plane_from_wxyz(wxyz: np.ndarray) -> Plane:
    """The plane a gizmo rotation describes: spanned by its y (sideways) and z (up) axes.

    Args:
        wxyz: Gizmo rotation quaternion, shape (4,), (w, x, y, z).

    Returns:
        ``(u, v)``, each shape (3,), unit length and perpendicular.
    """
    R = quat_to_matrix(np.asarray(wxyz, dtype=float))

    return R[:, 1].copy(), R[:, 2].copy()


def facing_wxyz(center: np.ndarray) -> np.ndarray:
    """Gizmo rotation that puts the shape in the vertical plane facing the arm at ``center``.

    Used by the GUI's "face the arm" button. The gizmo's x axis points away from the pan axis,
    y is the arm's pitch axis (sideways), z is up.

    Args:
        center: Shape centre, shape (3,), metres, base frame.

    Returns:
        Quaternion, shape (4,), (w, x, y, z).
    """
    h, n = heading_axes(center)
    R = np.column_stack([h, n, Z_WORLD])

    return matrix_to_wxyz(R)


def make_target_fn(center: np.ndarray, wxyz: np.ndarray, settings: TrajectorySettings) -> TargetFn:
    """Build the moving target for a shape centred at the gizmo, in the gizmo's plane.

    Args:
        center: Shape centre (gizmo position), shape (3,), metres, base frame.
        wxyz: Gizmo rotation quaternion, shape (4,), (w, x, y, z).
        settings: Shape, size, timing, speed and orientation request.

    Returns:
        ``target_fn(t)`` giving the Target at time t seconds.

    Raises:
        ValueError: If settings.shape is not one of SHAPES.
    """
    center = np.asarray(center, dtype=float)
    plane = plane_from_wxyz(wxyz)

    # The position part: reuse the trace shapes, in our plane.
    period = settings.period_s
    speed = settings.speed

    if settings.shape == "circle":
        shape_fn = circle(center, settings.size / 2, period, speed=speed, plane=plane)
    elif settings.shape == "square":
        shape_fn = square(center, settings.size, period, speed=speed, plane=plane)
    else:
        raise ValueError(f"unknown shape {settings.shape!r}, expected one of {SHAPES}")

    # The orientation part: the same request at every point of the path.
    def target_fn(t: float) -> Target:
        return replace(
            shape_fn(t),
            pitch=settings.pitch,
            roll=settings.roll,
            w_pitch=settings.w_pitch,
            w_roll=settings.w_roll,
        )

    return target_fn


def path_points(target_fn: TargetFn, period_s: float, n_points: int = PATH_POINTS) -> np.ndarray:
    """Sample one lap of a moving target, for drawing the desired path.

    Args:
        target_fn: The moving target.
        period_s: Time for one lap, seconds.
        n_points: How many points to sample. The last one closes the loop (equals the first).

    Returns:
        Positions, shape (n_points, 3), metres, base frame.
    """
    times = np.linspace(0.0, period_s, n_points)

    return np.array([target_fn(t).pos for t in times])
