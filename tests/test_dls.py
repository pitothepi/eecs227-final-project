"""Tests for the damped-least-squares (DLS) controller, run closed-loop in simulation."""

import numpy as np
import pytest

from conftest import valid_q
from so101ik.controllers import DQ_MAX, DLSController, run_to_target, within_tolerance
from so101ik.kinematics import HOME_Q, Target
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


def test_dls_step_bounded(arm, dls):
    """For any pose and target, every joint step is within +/- DQ_MAX."""
    rng = np.random.default_rng(2)
    for _ in range(200):
        q = rng.uniform(arm.kin.q_lo, arm.kin.q_hi)
        target = Target(pos=rng.uniform(-0.5, 0.5, 3), pitch=rng.uniform(-3, 3),
                        roll=rng.uniform(-3, 3), w_pitch=rng.uniform(), w_roll=rng.uniform())
        assert np.max(np.abs(dls.step(q, q, target))) <= DQ_MAX + 1e-12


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
