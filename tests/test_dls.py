"""Tests for the damped-least-squares (DLS) controller, run closed-loop in simulation."""

import numpy as np
import pytest

from conftest import valid_q
from so101ik.arm import CONTROL_HZ
from so101ik.controllers import (
    MAX_JOINT_SPEED,
    DLSController,
    step_limit,
    task_weights,
    within_tolerance,
)
from so101ik.kinematics import HOME_Q, Target
from so101ik.loop import run_to_target
from so101ik.sim import SimArm


@pytest.fixture(scope="module")
def arm() -> SimArm:
    return SimArm()


@pytest.fixture(scope="module")
def dls(arm) -> DLSController:
    return DLSController(arm.kin)


def test_dls_reaches_feasible_5d_target(arm, dls):
    """From HOME_Q, DLS reaches random reachable 5D targets within 5 mm / 5 deg in 8 s (>= 17/20)."""
    rng = np.random.default_rng(0)
    successes = 0

    for _ in range(20):
        x_goal = arm.kin.task(valid_q(arm, rng))
        target = Target(pos=x_goal[:3], pitch=x_goal[3], roll=x_goal[4], w_pitch=1.0, w_roll=1.0)
        arm.reset(HOME_Q)
        log = run_to_target(arm, dls, target, ticks=240)
        successes += within_tolerance(log["err"][-1], target)

    assert successes >= 17


def test_dls_position_only_holds_still(arm, dls):
    """With zero orientation weights, DLS reaches the position and then stops moving."""
    rng = np.random.default_rng(1)
    target = Target(pos=arm.kin.task(valid_q(arm, rng))[:3])
    arm.reset(HOME_Q)
    log = run_to_target(arm, dls, target, ticks=240)
    assert np.linalg.norm(log["err"][-1][:3]) < 0.005
    assert np.max(np.linalg.norm(np.diff(log["q_cmd"][-30:], axis=0), axis=1)) < 1e-3


def test_dls_step_bounded(arm):
    """For any pose, target and speed, every preset keeps every joint step within step_limit."""
    rng = np.random.default_rng(2)
    controllers = [
        DLSController(arm.kin, preset="tuned"),
        DLSController(arm.kin, preset="naive"),
        DLSController(arm.kin, preset="fitted"),
    ]

    for _ in range(200):
        q = rng.uniform(arm.kin.q_lo, arm.kin.q_hi)
        target = Target(pos=rng.uniform(-0.5, 0.5, 3), pitch=rng.uniform(-3, 3),
                        roll=rng.uniform(-3, 3), w_pitch=rng.uniform(), w_roll=rng.uniform(),
                        speed=rng.uniform(0.1, 1.0))

        for controller in controllers:
            assert np.max(np.abs(controller.step(q, q, target))) <= step_limit(target) + 1e-12


def test_step_limit_follows_speed():
    """step_limit is speed * MAX_JOINT_SPEED / CONTROL_HZ, and a far target hits it exactly."""
    target = Target(pos=np.array([0.3, 0.0, 0.1]), speed=0.25)
    assert np.isclose(step_limit(target), 0.25 * MAX_JOINT_SPEED / CONTROL_HZ)
    assert np.isclose(Target(pos=np.zeros(3)).speed, 1.0)


def test_far_target_moves_at_the_speed_limit(arm, dls):
    """Far from the goal, the largest joint step equals the speed limit (DLS is speed-capped)."""
    target = Target(pos=np.array([0.0, 0.25, 0.1]), speed=0.5)
    dq = dls.step(HOME_Q, HOME_Q, target)
    assert np.isclose(np.max(np.abs(dq)), step_limit(target))


def test_naive_preset_is_pseudo_inverse(arm):
    """The naive preset is the plain weighted pseudo-inverse step (before the speed cap)."""
    naive = DLSController(arm.kin, preset="naive")
    rng = np.random.default_rng(5)
    q = valid_q(arm, rng)
    x = arm.kin.task(q)
    target = Target(pos=x[:3] + 0.0002, pitch=x[3] + 0.001, w_pitch=1.0)  # tiny error: no capping
    w = task_weights(target)
    J, e = arm.kin.jacobian(q), arm.kin.pose_error(q, target)
    expected = np.linalg.pinv(w[:, None] * J) @ (w * naive.gain * e)
    np.testing.assert_allclose(naive.step(q, q, target), expected, atol=1e-9)


def test_naive_chatters_near_singularity(arm):
    """Documents the classic failure: naive IK on an out-of-reach target never settles."""
    naive = DLSController(arm.kin, preset="naive")
    arm.reset(np.zeros(5))
    log = run_to_target(arm, naive, Target(pos=np.array([1.0, 0.0, 0.2])), ticks=300)
    assert np.max(np.linalg.norm(np.diff(log["q_cmd"][-60:], axis=0), axis=1)) > 1e-2


def test_dls_unreachable_target_bounded(arm, dls):
    """An out-of-reach target: commands stay inside the joint limits, no NaN, and the arm settles."""
    arm.reset(np.zeros(5))
    target = Target(pos=np.array([1.0, 0.0, 0.2]))
    log = run_to_target(arm, dls, target, ticks=300)
    q_cmd = log["q_cmd"]
    assert np.all(np.isfinite(q_cmd))
    assert np.all(q_cmd >= arm.kin.q_lo - 1e-12) and np.all(q_cmd <= arm.kin.q_hi + 1e-12)
    assert np.max(np.linalg.norm(np.diff(q_cmd[-60:], axis=0), axis=1)) < 1e-2


def test_weight_tradeoff(arm, dls):
    """Infeasible target (position from one pose, pitch from another): a higher pitch weight gives
    lower pitch error and higher (or equal) position error."""
    rng = np.random.default_rng(1)  # seed chosen so the position/pitch combination is infeasible
    x_a = arm.kin.task(valid_q(arm, rng))
    x_b = arm.kin.task(valid_q(arm, rng))
    final = {}

    for w in (0.1, 1.0):
        arm.reset(HOME_Q)
        target = Target(pos=x_a[:3], pitch=x_b[3], w_pitch=w)
        final[w] = run_to_target(arm, dls, target, ticks=300)["err"][-1]

    # Really infeasible: even with full pitch weight, position and pitch can't both be met.
    assert np.linalg.norm(final[1.0][:3]) > 0.005 and abs(final[1.0][3]) > np.deg2rad(5)
    assert abs(final[1.0][3]) < abs(final[0.1][3])
    assert np.linalg.norm(final[1.0][:3]) >= np.linalg.norm(final[0.1][:3]) - 1e-4


def test_within_tolerance_ignores_unweighted_axes():
    """Success ignores orientation axes whose weight is below 0.5."""
    err = np.array([0.001, 0.0, 0.0, 1.0, 1.0])
    assert within_tolerance(err, Target(pos=np.zeros(3), w_pitch=0.1, w_roll=0.0))
    assert not within_tolerance(err, Target(pos=np.zeros(3), w_pitch=1.0))


def test_presets_carry_their_gain():
    """naive and tuned keep gain 0.5; fitted (retuned for the fitted servo) uses gain 0.3."""
    kin = SimArm().kin
    assert DLSController(kin, preset="naive").gain == 0.5
    assert DLSController(kin, preset="tuned").gain == 0.5

    fitted = DLSController(kin, preset="fitted")
    assert fitted.gain == 0.3
    assert fitted.damping == 0.1 and fitted.max_task_error == 0.05


def test_explicit_gain_overrides_preset():
    """A gain passed to the constructor wins over the preset's own."""
    kin = SimArm().kin
    assert DLSController(kin, preset="fitted", gain=0.4).gain == 0.4


@pytest.mark.parametrize("preset", ["naive", "fitted"])
def test_dls_turns_the_wrist_the_long_way_when_the_short_way_is_blocked(arm, preset):
    """Wrist at +150 deg, target at -150 deg: the short way crosses the joint limit, and DLS used
    to push against it forever. It must go round the other way and arrive."""
    q_start = HOME_Q.copy()
    q_start[4] = np.deg2rad(150.0)
    q_goal = HOME_Q.copy()
    q_goal[4] = np.deg2rad(-150.0)
    goal = arm.kin.task(q_goal)
    target = Target(pos=goal[:3], pitch=goal[3], roll=goal[4], w_pitch=1.0, w_roll=1.0)

    arm.reset(q_start)
    log = run_to_target(arm, DLSController(arm.kin, preset=preset), target, ticks=240)

    assert within_tolerance(log["err"][-1], target)
