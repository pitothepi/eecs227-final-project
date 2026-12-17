"""The square evaluation and the saved time series."""

import sys

import numpy as np

from so101ik.controllers import DLSController
from so101ik.kinematics import HOME_Q
from so101ik.loop import run_loop
from so101ik.pairs import load_pairs
from so101ik.sim import SimArm
from so101ik.ticks import effort, load_ticks, save_ticks
from test_pairs import ScriptedKeys, load_app


def test_saved_ticks_hold_joints_gripper_and_target(tmp_path):
    """Every array comes back with one row per tick, and err is target minus measured position."""
    arm = SimArm(q0=HOME_Q)
    target = load_pairs()[0].targets[0]
    rows = run_loop(arm, DLSController(arm.kin), lambda t: target, 20)

    save_ticks(rows, tmp_path / "run.npz")
    run = load_ticks(tmp_path / "run.npz")

    assert {key: a.shape for key, a in run.items()} == {
        "t": (20,), "q": (20, 5), "q_cmd": (20, 5), "x": (20, 5), "err": (20, 5),
        "target": (20, 5), "weights": (20, 2),
    }
    np.testing.assert_allclose(run["target"][:, :3] - run["x"][:, :3], run["err"][:, :3], atol=1e-6)


def test_shape_error_ignores_being_late_and_tracking_error_does_not():
    """A gripper exactly on the square but 1 s behind: shape error 0, tracking error 1 s of travel."""
    app = load_app("eval_square")
    outline = app.square_outline()
    per_second = len(outline) / app.PERIOD_S
    late = outline[: int(per_second)]             # on the first side...
    target = outline[int(per_second): 2 * int(per_second)]  # ...with the target 1 s ahead
    run = {
        "x": np.hstack([late, np.zeros((len(late), 2))]),
        "err": np.hstack([target - late, np.zeros((len(late), 2))]),
    }

    m = app.measure(run, outline)

    assert m["shape_rms_mm"] < 1e-6
    assert np.isclose(m["tracking_rms_mm"], 1000 * 4 * app.DEFAULT_SIZE / app.PERIOD_S, rtol=0.01)


def test_square_session_redoes_skips_and_saves(tmp_path, monkeypatch, capsys):
    """Space then R redoes the first controller; space then S skips the second; figure and table come out."""
    app = load_app("eval_square")
    monkeypatch.setattr(app, "PERIOD_S", 2.0)
    monkeypatch.setattr(app, "LAPS", 1)
    out = tmp_path / "square"
    monkeypatch.setattr(sys, "argv", ["eval_square.py", "--arm", "sim", "--controllers", "fitted", "naive",
                                      "--out", str(out)])

    # One full go polls at least 150 times (3 s approach + 2 s lap), plus 30 or so for the reset.
    keys = ScriptedKeys(press_space_at={100, 400}, answers="rs")
    monkeypatch.setattr(app, "KeyReader", lambda: keys)
    app.main()

    assert [path.name for path in out.glob("*.npz")] == ["fitted.npz"]
    assert len(load_ticks(out / "fitted.npz")["t"]) == 60  # the redone run, complete
    assert (out / "square.png").exists() and "| fitted |" in capsys.readouterr().out


def test_effort_adds_squares_over_joints_and_time():
    """Five joints at 2 A for 3 s is 5 * 4 * 3 = 60 A^2 s; a few lost readings don't matter, many do."""
    current = np.full((90, 5), 2.0)
    assert effort({"current": current}) == (60.0, "A^2 s")

    current[:5] = np.nan
    assert np.isclose(effort({"current": current})[0], 60.0)
    current[:50] = np.nan
    assert np.isnan(effort({"current": current})[0])


def test_effort_ignores_one_tick_current_spikes():
    """A single odd current reading doesn't count; the same current held for a while does."""
    current = np.zeros((90, 5))
    current[40, 2] = 3.0
    assert effort({"current": current})[0] == 0.0

    current[40:70, 2] = 3.0
    assert np.isclose(effort({"current": current})[0], 9.0)
