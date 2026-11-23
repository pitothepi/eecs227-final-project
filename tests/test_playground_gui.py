"""The viser GUI layer: small helpers, plus a headless smoke test on a free port (so101play/gui.py)."""

import urllib.request

import numpy as np
import pytest

from so101ik.kinematics import Target
from so101play.gui import PlaygroundGui, line_segments, pad_front, weight_label
from so101play.session import TRAIL_POINTS, Session
from so101play.shapes import PATH_POINTS


def test_weight_labels_are_short():
    """Weights show as "0", "0.1", "1" in the dropdowns, and parse back with float()."""
    assert [weight_label(w) for w in (0.0, 0.1, 1.0)] == ["0", "0.1", "1"]
    assert float(weight_label(0.1)) == 0.1


def test_line_segments_join_consecutive_points():
    """N points become N - 1 segments, each from one point to the next."""
    points = np.arange(12.0).reshape(4, 3)
    segments = line_segments(points)
    assert segments.shape == (3, 2, 3)
    np.testing.assert_array_equal(segments[1], [points[1], points[2]])


def test_pad_front_repeats_the_oldest_point():
    """A short trail is padded at the front with its first point, up to the wanted length."""
    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    padded = pad_front(points, 5)
    assert padded.shape == (5, 3)
    np.testing.assert_array_equal(padded[:4], np.repeat(points[:1], 4, axis=0))
    np.testing.assert_array_equal(padded[4], points[1])


@pytest.fixture
def gui(tiny_policy_dir):
    """A real viser server on a free port, driving a fresh session; stopped after the test."""
    session = Session(tiny_policy_dir)
    playground = PlaygroundGui(session, host="127.0.0.1", port=0)
    yield playground
    playground.stop()


def test_gui_serves_the_page(gui):
    """The server answers HTTP with the viser web page."""
    with urllib.request.urlopen(f"http://127.0.0.1:{gui.port}/", timeout=5) as response:
        assert response.status == 200
        assert b"<html" in response.read().lower()


def test_gui_starts_in_target_mode_holding_the_gripper(gui):
    """At launch, the goal is the target gizmo, which sits where the gripper is: nothing moves."""
    assert gui.mode.value == "Target"
    np.testing.assert_allclose(gui.session.target.pos, gui.target_gizmo.position, atol=1e-6)
    gripper, _ = gui.session.kin.fk(gui.session.q_cmd)
    np.testing.assert_allclose(gui.session.target.pos, gripper, atol=1e-6)


def test_switching_to_trajectory_mode_gives_a_moving_target(gui):
    """Trajectory mode hands the session a target stream that moves along the drawn path."""
    gui.mode.value = "Trajectory"
    fn = gui.session.target_fn
    assert not np.allclose(fn(0.0).pos, fn(1.0).pos)
    assert gui.plane_gizmo.visible and not gui.target_gizmo.visible


def test_widget_changes_reach_the_session(gui):
    """Changing speed or weights updates the session's target without resetting the arm."""
    q_cmd_before = gui.session.q_cmd.copy()
    gui.speed.value = 0.25
    gui.w_pitch.value = "1"
    target: Target = gui.session.target_fn(0.0)
    assert target.speed == 0.25
    assert target.w_pitch == 1.0
    np.testing.assert_array_equal(gui.session.q_cmd, q_cmd_before)


def test_controller_dropdown_switches_the_session(gui):
    """Picking a policy in the dropdown makes the session use it."""
    gui.controller.value = "a.npz"
    assert gui.session.controller_name == "a.npz"


def test_draw_after_ticks_runs(gui):
    """Ticking the session and drawing frames (scene, trail, readout) works headless."""
    gui.mode.value = "Trajectory"

    for _ in range(TRAIL_POINTS + 5):
        gui.session.tick()
        gui.draw()

    assert "position error" in gui.readout_markdown(gui.session.target)
    assert gui._path_line.points.shape == (PATH_POINTS - 1, 2, 3)


def test_pause_button_logic_toggles(gui):
    """toggle_pause pauses, relabels the button "Resume", and toggles back."""
    gui.toggle_pause()
    assert gui.session.paused and gui.pause.label == "Resume"
    gui.toggle_pause()
    assert not gui.session.paused and gui.pause.label == "Pause"


def test_unusable_policy_is_refused_with_a_message(gui):
    """Picking a policy that doesn't fit shows why, and the dropdown snaps back to the old controller."""
    arrays = dict(np.load(gui.session.policies_dir / "a.npz"))
    arrays["obs_mean"] = np.zeros(7)
    np.savez(gui.session.policies_dir / "broken.npz", **arrays)
    gui.rescan_policies()

    gui.controller.value = "broken.npz"
    assert gui.session.controller_name == "tuned"
    assert gui.controller.value == "tuned"
    assert "broken.npz" in gui.controller_message.content
