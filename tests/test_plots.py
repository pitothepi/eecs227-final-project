"""Tests for the trace plots and the shared "approach, then trace" runner."""

import numpy as np

from so101ik.arm import CONTROL_HZ
from so101ik.controllers import DLSController
from so101ik.kinematics import HOME_Q
from so101ik.loop import run_trace
from so101ik.plots import trace_figure
from so101ik.sim import SimArm
from so101ik.trajectories import DEFAULT_CENTER, circle


def test_run_trace_returns_only_the_scored_laps():
    """run_trace does an unscored approach first; the rows cover exactly the laps."""
    arm = SimArm(q0=HOME_Q)
    shape = circle(np.array(DEFAULT_CENTER), 0.05, period_s=2.0)
    rows = run_trace(arm, DLSController(arm.kin), shape, period_s=2.0, laps=1)
    assert len(rows) == 2 * CONTROL_HZ
    assert rows[0]["t"] == 0.0


def test_trace_figure_has_path_and_error_panels():
    """trace_figure draws two panels (path, error over time) and returns the figure."""
    arm = SimArm(q0=HOME_Q)
    shape = circle(np.array(DEFAULT_CENTER), 0.05, period_s=2.0, level=True)
    rows = run_trace(arm, DLSController(arm.kin), shape, period_s=2.0, laps=1)
    fig = trace_figure(rows, np.array(DEFAULT_CENTER), title="test", show_pitch=True)
    assert len(fig.axes) == 2
