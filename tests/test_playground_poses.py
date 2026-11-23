"""Gizmo pose <-> Target conversion for the playground (so101play/poses.py)."""

import numpy as np
import pytest

from so101ik.kinematics import HOME_Q, Kinematics, quat_to_matrix, wrap
from so101play.poses import (
    achievable_rotation,
    gizmo_to_target,
    heading_axes,
    matrix_to_wxyz,
    pan_axis_xy,
    pitch_roll_from_rotation,
    rotation_from_pitch_roll,
)

POS = np.array([0.25, 0.08, 0.15])


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """A uniformly random rotation matrix, shape (3, 3)."""
    quat = rng.normal(size=4)
    return quat_to_matrix(quat)


def test_pan_axis_is_in_front_of_base_origin():
    """The pan axis sits a few cm in front of the base origin (that's why atan2(y, x) isn't enough)."""
    xy = pan_axis_xy()
    assert 0.02 < xy[0] < 0.06
    assert abs(xy[1]) < 1e-6


def test_heading_axes_point_away_from_pan_axis():
    """h is horizontal and points from the pan axis toward the position; n = z x h."""
    h, n = heading_axes(POS)
    away = POS[:2] - pan_axis_xy()
    np.testing.assert_allclose(h[:2], away / np.linalg.norm(away), atol=1e-12)
    assert h[2] == 0.0
    np.testing.assert_allclose(n, np.cross([0.0, 0.0, 1.0], h), atol=1e-12)


def test_heading_axes_on_the_pan_axis_fall_back_to_forward():
    """A position right above the pan axis has no heading; we use straight ahead (+x)."""
    on_axis = np.array([*pan_axis_xy(), 0.4])
    h, _ = heading_axes(on_axis)
    np.testing.assert_allclose(h, [1.0, 0.0, 0.0])


def test_pitch_roll_round_trip():
    """rotation_from_pitch_roll then pitch_roll_from_rotation gives back the same angles."""
    rng = np.random.default_rng(0)

    for _ in range(200):
        pitch, roll = rng.uniform(-np.pi + 0.01, np.pi - 0.01, size=2)
        R = rotation_from_pitch_roll(POS, pitch, roll)
        got_pitch, got_roll = pitch_roll_from_rotation(R, POS)
        assert abs(wrap(got_pitch - pitch)) < 1e-9
        assert abs(wrap(got_roll - roll)) < 1e-9


def test_rotation_from_pitch_roll_is_a_rotation():
    """The marker rotation is orthonormal with determinant +1."""
    R = rotation_from_pitch_roll(POS, -0.7, 1.2)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)


def test_pitch_minus_90_points_straight_down():
    """pitch = -pi/2 puts the approach axis (column 0) straight down, as kinematics defines it."""
    R = rotation_from_pitch_roll(POS, -np.pi / 2, 0.0)
    np.testing.assert_allclose(R[:, 0], [0.0, 0.0, -1.0], atol=1e-12)


def test_pitch_roll_agree_with_kinematics():
    """For forward-reaching poses, gizmo pitch/roll match Kinematics.task (pitch 0.5 deg, roll 5 deg)."""
    # Not exact because the gripper sits up to ~1 cm sideways of the pan axis's vertical plane, so
    # the heading seen from the pan axis differs from the arm's true heading by a degree or two
    # (worst roll difference measured over 2000 poses: 3.8 deg; median 0.6 deg). Poses where the
    # arm leans back over itself (gripper behind the way the arm faces) are skipped: there the
    # arm's heading is the opposite of "toward the target", which the gizmo can't know.
    kin = Kinematics()
    rng = np.random.default_rng(1)
    margin = 0.1 * (kin.q_hi - kin.q_lo)
    checked = 0

    for _ in range(300):
        q = rng.uniform(kin.q_lo + margin, kin.q_hi - margin)
        p, R = kin.fk(q)

        # The arm's true forward direction h = n x z (n = shoulder_lift axis), as in kinematics.
        axes, _, _, _ = kin._forward(q)
        true_h = np.cross(axes[1], [0.0, 0.0, 1.0])
        reach = (p[:2] - pan_axis_xy()) @ true_h[:2]

        if reach < 0.12:
            continue  # leaning back, or so close to the pan axis that the offset is a big angle

        pitch, roll = pitch_roll_from_rotation(R, p)
        checked += 1
        expected = kin.task(q)
        assert abs(wrap(pitch - expected[3])) < np.deg2rad(0.5)
        assert abs(wrap(roll - expected[4])) < np.deg2rad(5.0)

    assert checked > 50  # the filter must leave plenty of poses to check


def test_matrix_wxyz_round_trip():
    """matrix_to_wxyz inverts quat_to_matrix (up to the sign of the quaternion)."""
    rng = np.random.default_rng(2)
    rotations = [random_rotation(rng) for _ in range(100)]
    rotations.append(np.diag([1.0, -1.0, -1.0]))  # 180 deg turns: the tricky case
    rotations.append(np.diag([-1.0, -1.0, 1.0]))

    for R in rotations:
        np.testing.assert_allclose(quat_to_matrix(matrix_to_wxyz(R)), R, atol=1e-9)


def test_gizmo_to_target_copies_position_weights_and_speed():
    """The Target takes the gizmo position and the GUI's weights and speed as given."""
    wxyz = matrix_to_wxyz(rotation_from_pitch_roll(POS, -0.5, 0.3))
    target = gizmo_to_target(POS, wxyz, w_pitch=1.0, w_roll=0.1, speed=0.4)
    np.testing.assert_allclose(target.pos, POS)
    assert target.w_pitch == 1.0
    assert target.w_roll == 0.1
    assert target.speed == 0.4
    assert target.pitch == pytest.approx(-0.5)
    assert target.roll == pytest.approx(0.3)


def test_achievable_rotation_keeps_an_achievable_gizmo():
    """A gizmo already in a pose the arm can reach (no extra yaw) maps back onto itself."""
    R = rotation_from_pitch_roll(POS, 0.4, -1.0)
    target = gizmo_to_target(POS, matrix_to_wxyz(R), 1.0, 1.0, 1.0)
    np.testing.assert_allclose(achievable_rotation(target), R, atol=1e-9)


def test_achievable_rotation_drops_yaw():
    """Yawing a gizmo sideways is not something a 5-DOF arm can do: the marker stays in the arm's plane."""
    yaw = quat_to_matrix(np.array([np.cos(0.3), 0.0, 0.0, np.sin(0.3)]))  # 0.6 rad about z
    R = yaw @ rotation_from_pitch_roll(POS, -0.3, 0.0)
    target = gizmo_to_target(POS, matrix_to_wxyz(R), 1.0, 1.0, 1.0)
    _, n = heading_axes(POS)
    approach = achievable_rotation(target)[:, 0]
    assert abs(approach @ n) < 1e-12  # approach axis lies in the arm's vertical plane


def test_rest_pose_gizmo_matches_rest_orientation():
    """A gizmo placed at the gripper's rest pose asks for (about) the orientation it already has."""
    kin = Kinematics()
    p, R = kin.fk(HOME_Q)
    target = gizmo_to_target(p, matrix_to_wxyz(R), 1.0, 1.0, 1.0)
    expected = kin.task(HOME_Q)
    assert abs(wrap(target.pitch - expected[3])) < np.deg2rad(0.5)
    assert abs(wrap(target.roll - expected[4])) < np.deg2rad(4.0)
