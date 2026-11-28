"""Tests for the step-response test: plan layout, the logging loop, and the numbers it reports."""

import numpy as np
import pytest

from so101ik.arm import CONTROL_HZ
from so101ik.kinematics import HOME_Q
from so101ik.step_response import crossing_time, run_plan, step_metrics, step_plan


class LaggyArm:
    """A fake arm: each tick it moves ``gain`` of the way to the command sent ``delay`` ticks ago."""

    realtime = False


    def __init__(self, q0: np.ndarray, gain: float, delay: int):
        self.q = q0.copy()
        self.gain = gain
        self.sent = [q0.copy()] * delay  # commands still in flight, oldest first


    def read_q(self) -> np.ndarray:
        return self.q.copy()


    def write_q_cmd(self, q_cmd: np.ndarray) -> None:
        self.sent.append(np.array(q_cmd, dtype=float))
        acting = self.sent.pop(0)
        self.q = self.q + self.gain * (acting - self.q)


def run_one_joint(gain: float, delay: int, step: float = 0.1):
    """Plan and run 1 up-and-back pair on the elbow of a LaggyArm already at HOME_Q."""
    commands, events = step_plan(HOME_Q, HOME_Q, [2], step, repeats=1, hold_s=1.0)
    log = run_plan(LaggyArm(HOME_Q, gain, delay), commands)

    return log, events


def test_plan_moves_to_the_test_pose_then_jumps_one_joint_up_and_back():
    """The plan ends its move at the test pose; each event jumps only its joint, by +step then back."""
    start = HOME_Q + 0.3
    commands, events = step_plan(start, HOME_Q, [1, 3], 0.1, repeats=2, hold_s=0.5)

    assert [(e.joint, e.step) for e in events] == [(1, 0.1), (1, -0.1)] * 2 + [(3, 0.1), (3, -0.1)] * 2
    for event in events:
        jump = commands[event.tick] - commands[event.tick - 1]
        np.testing.assert_allclose(jump, event.step * np.eye(5)[event.joint], atol=1e-12)
        assert event.hold_ticks == round(0.5 * CONTROL_HZ)
    np.testing.assert_allclose(commands[-1], HOME_Q)  # ends settled at the test pose


def test_plan_starts_with_a_slow_move_not_a_jump():
    """The first command is only a small part of the way from the start pose to the test pose."""
    start = HOME_Q + 0.5
    commands, _ = step_plan(start, HOME_Q, [0], 0.1, repeats=1, hold_s=0.5)

    assert np.max(np.abs(commands[0] - start)) < 0.02


def test_an_arm_with_no_delay_shows_its_gain_after_one_tick():
    """Half-way-per-tick, no delay: 0.5 after 1 tick, 0.75 after 2, t50 = one tick."""
    log, events = run_one_joint(gain=0.5, delay=0)

    m = step_metrics(log, events[0])

    assert m["after_1"] == pytest.approx(0.5)
    assert m["after_2"] == pytest.approx(0.75)
    assert m["t50_ms"] == pytest.approx(1000 / CONTROL_HZ)
    assert m["overshoot_pct"] == pytest.approx(0.0)
    assert abs(m["steady_gap_mrad"]) < 1e-3  # 0.5^20 of the step is left after 20 ticks


def test_one_tick_of_delay_shifts_everything_by_one_tick():
    """The same arm a tick late: nothing after 1 tick, 0.5 after 2, t50 one tick later."""
    log, events = run_one_joint(gain=0.5, delay=1)

    m = step_metrics(log, events[0])

    assert m["after_1"] == pytest.approx(0.0)
    assert m["after_2"] == pytest.approx(0.5)
    assert m["t50_ms"] == pytest.approx(2000 / CONTROL_HZ)


def test_the_way_back_is_measured_as_a_positive_progress():
    """A -step jump reports progress toward its own goal, the same numbers as the +step."""
    log, events = run_one_joint(gain=0.5, delay=0)

    up, down = step_metrics(log, events[0]), step_metrics(log, events[1])

    assert down["after_1"] == pytest.approx(up["after_1"])


def test_crossing_time_interpolates_and_reports_never_as_nan():
    """Half-way between readings at 0.2 and 0.6 for 0.4; NaN when the level is never reached."""
    elapsed = np.array([0.1, 0.2, 0.3])
    progress = np.array([0.0, 0.2, 0.6])

    assert crossing_time(elapsed, progress, 0.4) == pytest.approx(0.25)
    assert np.isnan(crossing_time(elapsed, progress, 0.9))


class StickyArm:
    """A fake arm that jumps to each command at once but stops ``gap`` radians short of it."""

    realtime = False


    def __init__(self, q0: np.ndarray, gap: float):
        self.q = q0.copy()
        self.gap = gap


    def read_q(self) -> np.ndarray:
        return self.q.copy()


    def write_q_cmd(self, q_cmd: np.ndarray) -> None:
        to_go = np.asarray(q_cmd, dtype=float) - self.q
        self.q = self.q + to_go - np.sign(to_go) * np.minimum(np.abs(to_go), self.gap)


def test_a_joint_that_stops_short_reports_the_gap_not_a_skewed_progress():
    """Every jump reports the same gap in mrad, and progress against the distance actually left."""
    commands, events = step_plan(HOME_Q, HOME_Q, [2], 0.1, repeats=2, hold_s=0.5)
    log = run_plan(StickyArm(HOME_Q, gap=0.02), commands)

    for event in events:
        m = step_metrics(log, event)
        assert m["steady_gap_mrad"] == pytest.approx(20.0)
        assert m["after_1"] == pytest.approx(m["after_3"])  # it doesn't creep afterwards
