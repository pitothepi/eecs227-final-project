"""Trajectory settings + plane gizmo -> target function and drawn path (so101play/shapes.py)."""

import numpy as np

from so101ik.kinematics import quat_to_matrix
from so101ik.trajectories import DEFAULT_CENTER, circle, square
from so101play.poses import heading_axes
from so101play.shapes import (
    PATH_POINTS,
    TrajectorySettings,
    facing_wxyz,
    make_target_fn,
    path_points,
    plane_from_wxyz,
)

CENTER = np.array(DEFAULT_CENTER)
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
TILTED = np.array([0.9, 0.3, -0.2, 0.25]) / np.linalg.norm([0.9, 0.3, -0.2, 0.25])


def settings(shape: str = "circle", **changes) -> TrajectorySettings:
    """Trajectory settings with sensible defaults, overridable per test."""
    values = {
        "shape": shape,
        "size": 0.1,
        "period_s": 6.0,
        "speed": 0.5,
        "pitch": 0.0,
        "roll": 0.0,
        "w_pitch": 0.0,
        "w_roll": 0.0,
    }
    values.update(changes)

    return TrajectorySettings(**values)


def test_identity_gizmo_spans_world_y_and_z():
    """An unrotated gizmo's plane is spanned by its y and z axes (x is the plane normal)."""
    u, v = plane_from_wxyz(IDENTITY)
    np.testing.assert_allclose(u, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(v, [0.0, 0.0, 1.0])


def test_identity_gizmo_at_default_center_reproduces_trace_shapes():
    """At DEFAULT_CENTER with no rotation, the playground shapes equal trajectories.circle/square."""
    for kind, reference in (("circle", circle(CENTER, 0.05, 6.0)), ("square", square(CENTER, 0.1, 6.0))):
        fn = make_target_fn(CENTER, IDENTITY, settings(kind))

        for t in np.linspace(0, 6, 11):
            np.testing.assert_allclose(fn(t).pos, reference(t).pos, atol=1e-12)


def test_shapes_lie_in_the_gizmo_plane():
    """For a tilted gizmo, every point lies in the plane through the center normal to the gizmo's x."""
    normal = quat_to_matrix(TILTED)[:, 0]

    for kind in ("circle", "square"):
        fn = make_target_fn(CENTER, TILTED, settings(kind))

        for t in np.linspace(0, 6, 25):
            assert abs((fn(t).pos - CENTER) @ normal) < 1e-12


def test_circle_size_is_its_diameter():
    """A circle of size 0.1 m stays 5 cm from the center."""
    fn = make_target_fn(CENTER, TILTED, settings("circle", size=0.1))

    for t in np.linspace(0, 6, 25):
        assert np.isclose(np.linalg.norm(fn(t).pos - CENTER), 0.05)


def test_square_size_is_its_side():
    """A square of size 0.1 m has corners 10 cm apart."""
    fn = make_target_fn(CENTER, TILTED, settings("square", size=0.1))
    corners = [fn(k * 6.0 / 4).pos for k in range(4)]

    for k in range(4):
        assert np.isclose(np.linalg.norm(corners[(k + 1) % 4] - corners[k]), 0.1)


def test_shapes_are_centred_and_periodic():
    """The path's average point is the gizmo position, and it repeats every period."""
    for kind in ("circle", "square"):
        fn = make_target_fn(CENTER, TILTED, settings(kind))
        points = np.array([fn(t).pos for t in np.linspace(0, 6, 400, endpoint=False)])
        np.testing.assert_allclose(points.mean(axis=0), CENTER, atol=1e-9)
        np.testing.assert_allclose(fn(1.3).pos, fn(1.3 + 6.0).pos, atol=1e-12)


def test_targets_carry_orientation_weights_and_speed():
    """Every target along the path has the settings' pitch, roll, weights and speed."""
    fn = make_target_fn(CENTER, IDENTITY, settings(pitch=-0.4, roll=0.2, w_pitch=1.0, w_roll=0.1, speed=0.3))
    target = fn(2.0)
    assert (target.pitch, target.roll) == (-0.4, 0.2)
    assert (target.w_pitch, target.w_roll, target.speed) == (1.0, 0.1, 0.3)


def test_facing_gizmo_makes_a_vertical_plane_facing_the_arm():
    """facing_wxyz turns the plane to face the pan axis: sideways = the arm's pitch axis, up = z."""
    center = np.array([0.2, 0.15, 0.2])
    u, v = plane_from_wxyz(facing_wxyz(center))
    _, n = heading_axes(center)
    np.testing.assert_allclose(u, n, atol=1e-12)
    np.testing.assert_allclose(v, [0.0, 0.0, 1.0], atol=1e-12)


def test_path_points_trace_one_closed_lap():
    """path_points samples one lap: PATH_POINTS points, starting and ending at the start point."""
    fn = make_target_fn(CENTER, TILTED, settings("square"))
    points = path_points(fn, 6.0)
    assert points.shape == (PATH_POINTS, 3)
    np.testing.assert_allclose(points[0], fn(0.0).pos)
    np.testing.assert_allclose(points[-1], points[0], atol=1e-12)
