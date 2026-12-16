"""Tests for so101ik.kinematics, using MuJoCo as ground truth.

The numpy kinematics must agree with MuJoCo to numerical precision, because both controllers,
the RL environment and the real-arm runtime all rely on it.
"""

import mujoco
import numpy as np
import pytest

from so101ik import ROBOT_XML
from so101ik.kinematics import Kinematics, Target, wrap

N_ARM = 5


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


@pytest.fixture(scope="module")
def mj():
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    return model, mujoco.MjData(model)


def random_q(kin: Kinematics, rng: np.random.Generator) -> np.ndarray:
    """A uniformly random joint configuration inside the joint limits."""
    return rng.uniform(kin.q_lo, kin.q_hi)


def mujoco_site(mj, q: np.ndarray):
    """Site position (3,) and rotation (3, 3) from MuJoCo for arm joints q (gripper at 0)."""
    model, data = mj
    data.qpos[:] = 0.0
    data.qpos[:N_ARM] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)  # mj_jacSite needs the per-dof motion axes computed here
    site = model.site("gripperframe").id

    return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()


def test_fk_matches_mujoco(kin, mj):
    """fk() gives the same gripperframe position and rotation as MuJoCo for random poses."""
    rng = np.random.default_rng(0)

    for _ in range(200):
        q = random_q(kin, rng)
        p, R = kin.fk(q)
        p_mj, R_mj = mujoco_site(mj, q)
        assert np.linalg.norm(p - p_mj) < 1e-6
        assert np.linalg.norm(R - R_mj) < 1e-6


def test_jacobian_position_rows_match_mujoco(kin, mj):
    """The position rows of jacobian() equal MuJoCo's site Jacobian (mj_jacSite)."""
    model, data = mj
    rng = np.random.default_rng(1)
    site = model.site("gripperframe").id

    for _ in range(50):
        q = random_q(kin, rng)
        mujoco_site(mj, q)  # updates data for q
        jacp = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, None, site)
        np.testing.assert_allclose(kin.jacobian(q)[:3], jacp[:, :N_ARM], atol=1e-5)


def test_jacobian_matches_finite_difference(kin):
    """The full 5x5 analytic Jacobian matches central finite differences of task()."""
    rng = np.random.default_rng(2)
    eps = 1e-6

    for _ in range(50):
        q = random_q(kin, rng)
        J_fd = np.zeros((5, N_ARM))

        for i in range(N_ARM):
            dq = np.zeros(N_ARM)
            dq[i] = eps
            diff = kin.task(q + dq) - kin.task(q - dq)
            diff[3:] = wrap(diff[3:])
            J_fd[:, i] = diff / (2 * eps)

        np.testing.assert_allclose(kin.jacobian(q), J_fd, atol=1e-5)


def test_pitch_is_sum_of_flex_joints(kin):
    """Pitch changes by exactly -(change in lift + elbow + wrist_flex), whatever the other joints do."""
    rng = np.random.default_rng(3)

    for _ in range(100):
        q_a, q_b = random_q(kin, rng), random_q(kin, rng)
        d_pitch = wrap(kin.task(q_b)[3] - kin.task(q_a)[3])
        d_flex = (q_b[1] + q_b[2] + q_b[3]) - (q_a[1] + q_a[2] + q_a[3])
        assert abs(wrap(d_pitch - (-d_flex))) < 1e-6


def test_roll_is_wrist_roll(kin):
    """Roll changes by exactly -(change in wrist_roll), whatever the other joints do."""
    rng = np.random.default_rng(4)

    for _ in range(100):
        q_a, q_b = random_q(kin, rng), random_q(kin, rng)
        d_roll = wrap(kin.task(q_b)[4] - kin.task(q_a)[4])
        assert abs(wrap(d_roll - (-(q_b[4] - q_a[4])))) < 1e-6


def test_pitch_continuous_through_vertical(kin):
    """Sweeping the wrist so the gripper passes straight down gives a smooth pitch (no flip)."""
    q = np.array([0.3, 0.0, 0.0, 0.0, 0.5])
    pitches = []

    for wrist in np.linspace(kin.q_lo[3], kin.q_hi[3], 200):
        q[3] = wrist
        pitches.append(kin.task(q)[3])

    steps = np.abs(np.diff(pitches))
    assert steps.max() < 0.1
    # The sweep really does cross "pointing straight down" (pitch = -90 degrees).
    assert min(pitches) < -np.pi / 2 < max(pitches)


def test_pitch_error_takes_the_short_way_round(kin):
    """Target pitch 6.2 rad away: the error is the short way round (-0.083), not +6.2."""
    q = np.zeros(N_ARM)
    x = kin.task(q)
    target = Target(pos=x[:3], pitch=x[3] + 6.2, roll=x[4], w_pitch=1.0)

    assert np.isclose(kin.pose_error(q, target)[3], 6.2 - 2 * np.pi)


def test_roll_error_turns_the_wrist_the_way_it_can_go(kin):
    """Wrist at +150 deg, target at -150 deg: 60 deg apart through the joint limit, so the error
    points the long way round (300 deg), the only way the wrist can get there."""
    q = np.zeros(N_ARM)
    q[4] = np.deg2rad(150.0)
    q_goal = np.zeros(N_ARM)
    q_goal[4] = np.deg2rad(-150.0)
    goal = kin.task(q_goal)
    target = Target(pos=goal[:3], pitch=goal[3], roll=goal[4], w_pitch=1.0, w_roll=1.0)

    # roll = constant - wrist_roll, so turning the wrist by -300 deg is a roll error of +300 deg.
    assert np.isclose(kin.pose_error(q, target)[4], np.deg2rad(300.0))


def test_roll_error_always_leads_to_a_wrist_angle_inside_the_limits(kin):
    """For targets made from real joint poses, the roll error leads to that pose's wrist angle."""
    rng = np.random.default_rng(0)

    for _ in range(200):
        q, q_goal = rng.uniform(kin.q_lo, kin.q_hi, size=(2, N_ARM))
        goal = kin.task(q_goal)
        target = Target(pos=goal[:3], pitch=goal[3], roll=goal[4], w_pitch=1.0, w_roll=1.0)

        assert np.isclose(q[4] - kin.pose_error(q, target)[4], q_goal[4])


def test_limits_from_model(kin):
    """Joint limits are read from the MJCF (shoulder_pan is about +/-110 degrees)."""
    assert kin.q_lo.shape == (5,) and kin.q_hi.shape == (5,)
    assert np.isclose(kin.q_hi[0], 1.9198621771937634)
    assert np.all(kin.q_lo < kin.q_hi)


def test_target_rejects_speed_outside_range():
    """Target.speed is a fraction of the max joint speed: 0 < speed <= 1, anything else is an error."""
    Target(pos=np.zeros(3), speed=1.0)
    Target(pos=np.zeros(3), speed=0.05)

    for bad in (0.0, -0.5, 1.5, 2.0):
        with pytest.raises(ValueError):
            Target(pos=np.zeros(3), speed=bad)
