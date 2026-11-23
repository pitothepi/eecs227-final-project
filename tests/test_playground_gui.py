"""The viser GUI layer: small helpers, plus a headless smoke test on a free port (so101play/gui.py)."""

import threading
import urllib.request

import numpy as np
import pytest

from so101ik.kinematics import Target
from so101play.gui import (
    ADDED_ARM_OPACITY,
    ARM_TINTS,
    PlaygroundGui,
    line_segments,
    pad_front,
    weight_label,
)
from so101play.session import MAX_ARMS, REST_Q, TRAIL_POINTS, Session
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
    gripper, _ = gui.session.kin.fk(gui.session.rigs[0].q_cmd)
    np.testing.assert_allclose(gui.session.target.pos, gripper, atol=1e-6)


def test_switching_to_trajectory_mode_gives_a_moving_target(gui):
    """Trajectory mode hands the session a target stream that moves along the drawn path."""
    gui.mode.value = "Trajectory"
    fn = gui.session.target_fn
    assert not np.allclose(fn(0.0).pos, fn(1.0).pos)
    assert gui.plane_gizmo.visible and not gui.target_gizmo.visible


def test_widget_changes_reach_the_session(gui):
    """Changing speed or weights updates the session's target without resetting the arm."""
    q_cmd_before = gui.session.rigs[0].q_cmd.copy()
    gui.speed.value = 0.25
    gui.w_pitch.value = "1"
    target: Target = gui.session.target_fn(0.0)
    assert target.speed == 0.25
    assert target.w_pitch == 1.0
    np.testing.assert_array_equal(gui.session.rigs[0].q_cmd, q_cmd_before)


def test_controller_dropdown_switches_the_session(gui):
    """Picking a policy in the dropdown makes the session use it."""
    gui.controller.value = "a.npz"
    assert gui.session.rigs[0].controller_name == "a.npz"


def test_draw_after_ticks_runs(gui):
    """Ticking the session and drawing frames (scene, trail, readout) works headless."""
    gui.mode.value = "Trajectory"

    for _ in range(TRAIL_POINTS + 5):
        gui.session.tick()
        gui.draw()

    assert "pos mm" in gui.readout_markdown(gui.session.target)
    assert gui._path_line.points.shape == (PATH_POINTS - 1, 2, 3)


def test_pause_button_logic_toggles(gui):
    """toggle_pause pauses, relabels the button "Resume", and toggles back."""
    gui.toggle_pause()
    assert gui.session.paused and gui.pause.label == "Resume"
    gui.toggle_pause()
    assert not gui.session.paused and gui.pause.label == "Pause"


def write_broken_policy(policies_dir, name: str = "broken.npz") -> None:
    """Write a copy of a.npz whose normalization stats have the wrong length (7 instead of 23)."""
    arrays = dict(np.load(policies_dir / "a.npz"))
    arrays["obs_mean"] = np.zeros(7)
    np.savez(policies_dir / name, **arrays)


def test_unusable_policy_is_refused_with_a_message(gui):
    """Picking a policy that doesn't fit shows why, and the dropdown snaps back to the old controller."""
    write_broken_policy(gui.session.policies_dir)
    gui.rescan_policies()

    gui.controller.value = "broken.npz"
    assert gui.session.rigs[0].controller_name == "tuned"
    assert gui.controller.value == "tuned"
    assert "broken.npz" in gui.controller_message.content


# --- several arms -----------------------------------------------------------------------------

def test_add_and_remove_an_arm(gui):
    """Add arm creates a second rig, its tinted meshes and dropdown; its ✕ removes all of them."""
    gui.add_arm()

    assert [rig.slot for rig in gui.session.rigs] == [0, 1]
    assert 1 in gui.arm_dropdowns
    mesh = gui._views[1].meshes[0]
    assert mesh.opacity == pytest.approx(ADDED_ARM_OPACITY)
    assert tuple(mesh.color) == ARM_TINTS[1]

    gui.session.tick()
    gui.draw()
    gui.remove_arm(1)

    assert [rig.slot for rig in gui.session.rigs] == [0]
    assert 1 not in gui.arm_dropdowns
    assert mesh._impl.removed
    gui.session.tick()
    gui.draw()


def test_added_arm_starts_with_arm_1s_controller(gui):
    """A new arm's dropdown and controller default to the first arm's current choice."""
    gui.controller.value = "a.npz"
    gui.add_arm()

    assert gui.session.rig(1).controller_name == "a.npz"
    assert gui.arm_dropdowns[1].value == "a.npz"


def test_add_arm_button_disabled_at_limit(gui):
    """After MAX_ARMS arms the Add arm button is disabled; removing one re-enables it."""
    for _ in range(MAX_ARMS - 1):
        assert not gui.add_arm_button.disabled
        gui.add_arm()

    assert gui.add_arm_button.disabled
    assert len(gui.session.rigs) == MAX_ARMS

    gui.remove_arm(2)
    assert not gui.add_arm_button.disabled


def test_add_arm_with_an_unloadable_policy_adds_nothing(gui):
    """If arm 1's policy no longer loads, Add arm adds nothing, says why, and leaves arm 1 alone."""
    gui.controller.value = "a.npz"
    gui.session.tick()
    q_cmd_before = gui.session.rigs[0].q_cmd.copy()
    write_broken_policy(gui.session.policies_dir, name="a.npz")  # the file changed on disk

    gui.add_arm()

    assert len(gui.session.rigs) == 1
    assert list(gui.arm_dropdowns) == [0]
    assert "a.npz" in gui.controller_message.content
    assert gui.session.rigs[0].controller_name == "a.npz"
    np.testing.assert_array_equal(gui.session.rigs[0].q_cmd, q_cmd_before)


def test_arm_added_while_paused_waits_at_rest(gui):
    """An arm added while paused is drawn at rest and only moves once resumed."""
    gui.session.set_target(Target(pos=np.array([0.25, 0.08, 0.12])))
    gui.toggle_pause()
    gui.add_arm()

    for _ in range(5):
        gui.session.tick()
        gui.draw()

    np.testing.assert_array_equal(gui.session.rig(1).q_cmd, REST_Q)

    gui.toggle_pause()
    gui.session.tick()
    assert not np.array_equal(gui.session.rig(1).q_cmd, REST_Q)


def test_broken_policy_on_an_added_arm_snaps_back_only_its_dropdown(gui):
    """An unusable policy on arm 2 snaps back only arm 2's dropdown and says why in arm 2's box."""
    write_broken_policy(gui.session.policies_dir)
    gui.controller.value = "a.npz"
    gui.add_arm()
    gui.arm_dropdowns[1].value = "tuned"

    gui.arm_dropdowns[1].value = "broken.npz"

    assert gui.session.rig(1).controller_name == "tuned"
    assert gui.arm_dropdowns[1].value == "tuned"
    assert "broken.npz" in gui._views[1].message.content
    assert gui.arm_dropdowns[0].value == "a.npz"
    assert gui.session.rigs[0].controller_name == "a.npz"
    assert gui.controller_message.content == ""


def test_rescan_refreshes_every_arms_dropdown(gui):
    """Rescan offers new policy files in every arm's dropdown, keeping each arm's current choice."""
    gui.add_arm()
    gui.arm_dropdowns[1].value = "a.npz"
    policies_dir = gui.session.policies_dir
    (policies_dir / "c.npz").write_bytes((policies_dir / "b.npz").read_bytes())

    gui.rescan_policies()

    for slot, expected in [(0, "tuned"), (1, "a.npz")]:
        assert "c.npz" in gui.arm_dropdowns[slot].options
        assert gui.arm_dropdowns[slot].value == expected
        assert gui.session.rig(slot).controller_name == expected


def test_readout_has_a_row_per_arm(gui):
    """readout_markdown has one table row per arm, naming its controller."""
    gui.add_arm()
    gui.arm_dropdowns[1].value = "naive"
    gui.session.tick()

    text = gui.readout_markdown(gui.session.target)

    assert "tuned" in text and "naive" in text
    assert "running" in text


def test_draw_survives_arm_removed_mid_frame(gui, monkeypatch):
    """draw() copes with a frame holding a just-removed slot, or lacking one it has a view for."""
    gui.add_arm()
    gui.add_arm()
    gui.session.tick()
    stale_frame = gui.session.frame(gui._geom_ids)  # includes slots 0, 1, 2

    gui.remove_arm(1)
    monkeypatch.setattr(gui.session, "frame", lambda geom_ids: stale_frame)
    gui.draw()

    monkeypatch.undo()
    gui.session.remove_rig(2)  # the session dropped slot 2, its view is still there
    gui.session.tick()
    gui.draw()


def test_adding_and_removing_while_the_sim_thread_draws(gui):
    """Adding and removing arms while another thread ticks and draws never crashes that thread."""
    stop = threading.Event()
    errors = []

    def sim_loop() -> None:
        """What run_realtime does with on_tick=gui.draw, flat out, recording any crash."""
        while not stop.is_set():
            try:
                gui.session.tick()
                gui.draw()
            except Exception as error:  # noqa: BLE001 - any crash in the sim thread is the failure
                errors.append(error)
                return

    thread = threading.Thread(target=sim_loop)
    thread.start()

    for _ in range(15):
        gui.add_arm()
        gui.add_arm()
        gui.remove_arm(1)
        gui.remove_arm(2)

    stop.set()
    thread.join(timeout=5.0)
    assert errors == []


def test_rescan_keeps_an_arm_whose_policy_file_was_deleted(gui):
    """Rescan after the running policy's file is deleted keeps it listed, selected and running."""
    gui.add_arm()
    gui.arm_dropdowns[1].value = "a.npz"
    (gui.session.policies_dir / "a.npz").unlink()

    gui.rescan_policies()

    assert gui.session.rig(1).controller_name == "a.npz"
    assert gui.arm_dropdowns[1].value == "a.npz"
    assert "a.npz" not in gui.arm_dropdowns[0].options
