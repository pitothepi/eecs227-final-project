"""The viser GUI layer: small helpers, plus a headless smoke test on a free port (so101play/gui.py)."""

import threading
import urllib.request

import numpy as np
import pytest

from so101ik.arm import CONTROL_HZ, JOINT_IDS, RealArm, rad_to_ticks
from so101ik.gamepad import PITCH_RATE, ROLL_RATE
from so101ik.kinematics import HOME_Q, Target, quat_to_matrix
from so101ik.actuator import FITTED_ACTUATOR, IDEAL_ACTUATOR
from so101play.gui import (
    ADDED_ARM_OPACITY,
    ARM_TINTS,
    REAL_START_SPEED,
    PlaygroundGui,
    line_segments,
    pad_front,
    weight_label,
)
from so101play.session import MAX_ARMS, REST_Q, TRAIL_POINTS, Session
from so101play.poses import matrix_to_wxyz, pitch_roll_from_rotation, rotation_from_pitch_roll
from so101play.shapes import PATH_POINTS

# The fake servo bus (pytest puts tests/ on the import path).
from test_real_arm import InstantServoBus, make_arm, mid_positions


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


# --- the real arm, and the actions the gamepad uses ------------------------------------------

#: Left stick fully forward, everything else at rest (the pad's axes, see gamepad.Gamepad.poll).
FORWARD = {"left_x": 0.0, "left_y": 1.0, "right_x": 0.0, "right_y": 0.0,
           "left_trigger": 0.0, "right_trigger": 0.0}

#: A comfortably reachable point, metres.
INSIDE = (0.25, 0.0, 0.20)


def real_arm_at_home(tmp_path) -> RealArm:
    """An enabled RealArm on a fake bus whose servos rest at HOME_Q."""
    bus = InstantServoBus(mid_positions())
    arm = make_arm(tmp_path, bus)
    home_ticks = rad_to_ticks(HOME_Q, arm.cal, arm.mapping)
    bus.positions.update(dict(zip(JOINT_IDS, (int(t) for t in home_ticks))))
    arm.enable()

    return arm


@pytest.fixture
def real_gui(tiny_policy_dir, tmp_path):
    """A viser server on a free port, driving a session on a (fake-bus) real arm; stopped after."""
    session = Session(tiny_policy_dir, real_arm=real_arm_at_home(tmp_path))
    playground = PlaygroundGui(session, host="127.0.0.1", port=0)
    yield playground
    playground.stop()


def nudge_for(gui: PlaygroundGui, axes: dict, seconds: float) -> None:
    """Feed the same stick input to nudge_goal for this long, at the control rate."""
    for _ in range(round(seconds * CONTROL_HZ)):
        gui.nudge_goal(axes, 1.0 / CONTROL_HZ)


def test_real_mode_starts_slow_and_offers_sim_arms(real_gui):
    """On the real arm the speed starts at 0.3, and with MuJoCo "Add arm" and a snap button show."""
    assert real_gui.speed.value == pytest.approx(REAL_START_SPEED)
    assert real_gui.add_arm_button.visible and real_gui.reset.visible
    assert real_gui.reset.label == "Snap sim arms to real arm"


def test_real_mode_without_mujoco_hides_add_arm_and_reset(tiny_policy_dir, tmp_path, monkeypatch):
    """Without MuJoCo the real arm runs alone: "Add arm" and the reset button are hidden."""
    monkeypatch.setattr("so101play.session.sim_available", lambda: False)
    session = Session(tiny_policy_dir, real_arm=real_arm_at_home(tmp_path))
    playground = PlaygroundGui(session, host="127.0.0.1", port=0)

    try:
        assert not playground.add_arm_button.visible and not playground.reset.visible
    finally:
        playground.stop()


def test_real_mode_adds_a_sim_arm_with_a_servo_box(real_gui):
    """Add arm next to the real arm gives a sim arm (with a Servo box on the fit); the snap button
    puts it back at the real arm's pose."""
    real_gui.add_arm()
    real_gui.session.rig(1).reset_to(REST_Q)

    assert real_gui._views[1].servo.actuator() == FITTED_ACTUATOR
    real_gui.reset_to_rest()
    np.testing.assert_allclose(real_gui.session.rig(1).q, real_gui.session.rigs[0].q, atol=1e-6)


def test_real_mode_starts_paused_with_a_resume_button(real_gui):
    """The real arm starts paused, so the pause button starts out reading "Resume"."""
    assert real_gui.session.paused and real_gui.pause.label == "Resume"


def test_sim_mode_keeps_add_arm_reset_and_speed(gui):
    """In the sim nothing changes: both buttons visible, running, speed starts at 0.5."""
    assert gui.add_arm_button.visible and gui.reset.visible
    assert gui.speed.value == pytest.approx(0.5)
    assert not gui.session.paused and gui.pause.label == "Pause"


def test_real_mode_readout_shows_read_failures(real_gui):
    """The real-arm readout names the serial read-failure count; the sim's doesn't."""
    assert "read failures: 0" in real_gui.readout_markdown(real_gui.session.target)


def test_sim_readout_has_no_read_failures(gui):
    """The sim readout is as before: no read-failure count."""
    assert "read failures" not in gui.readout_markdown(gui.session.target)


def test_real_mode_draws_the_path_unclamped(real_gui):
    """A trajectory centred 0.6 m out is drawn, and followed, out there on the real arm too."""
    real_gui.plane_gizmo.position = (0.6, 0.0, 0.2)
    real_gui.mode.value = "Trajectory"
    real_gui.set_mode("Trajectory")

    points = np.asarray(real_gui._path_line.points).reshape(-1, 3)
    assert points[:, 0].min() > 0.45
    assert real_gui.session.target.pos[0] > 0.45


def test_cycle_controller_goes_round_the_list(gui):
    """cycle_controller steps arm 1 through the list and wraps; the dropdown follows."""
    cycle = ["naive", "tuned", "a.npz"]

    gui.cycle_controller(cycle)  # starts on tuned
    assert gui.session.rig(0).controller_name == "a.npz" == gui.controller.value

    gui.cycle_controller(cycle)
    assert gui.session.rig(0).controller_name == "naive" == gui.controller.value


def test_presets_set_the_weights(gui):
    """next_preset: position -> level (1, 0, pitch 0) -> full (1, 1) -> position (0, 0), reaching the session."""
    gui.target_gizmo.wxyz = matrix_to_wxyz(rotation_from_pitch_roll(np.array(INSIDE), 0.5, 0.0))
    gui.target_gizmo.position = INSIDE
    gui.push_goal()
    seen = []

    for _ in range(3):
        gui.next_preset()
        target = gui.session.target
        seen.append((gui.preset, gui.w_pitch.value, gui.w_roll.value, target.w_pitch, target.w_roll))

        if gui.preset == "level":
            assert target.pitch == pytest.approx(0.0, abs=1e-9)

    assert seen == [("level", "1", "0", 1.0, 0.0), ("full", "1", "1", 1.0, 1.0),
                    ("position", "0", "0", 0.0, 0.0)]


def test_step_speed_moves_the_slider_and_the_target(gui):
    """step_speed(+1) from 0.5 gives 0.6; two steps down give 0.4; the target's speed follows."""
    gui.step_speed(+1)
    assert gui.speed.value == pytest.approx(0.6) and gui.session.target.speed == pytest.approx(0.6)

    gui.step_speed(-1)
    gui.step_speed(-1)
    assert gui.speed.value == pytest.approx(0.4) and gui.session.target.speed == pytest.approx(0.4)


def test_toggle_mode_switches_target_and_trajectory(gui):
    """toggle_mode goes Target -> Trajectory -> Target, showing the matching gizmo."""
    gui.toggle_mode()
    assert gui.mode.value == "Trajectory" and gui.plane_gizmo.visible and not gui.target_gizmo.visible

    gui.toggle_mode()
    assert gui.mode.value == "Target" and gui.target_gizmo.visible


def test_nudge_moves_the_target_gizmo_forward(gui):
    """Left stick fully up for 1 s (30 nudges) moves the target gizmo +0.10 m in x, and the target with it."""
    gui.target_gizmo.position = INSIDE
    gui.push_goal()

    nudge_for(gui, FORWARD, 1.0)

    np.testing.assert_allclose(gui.target_gizmo.position, [0.35, 0.0, 0.20], atol=1e-6)
    np.testing.assert_allclose(gui.session.target.pos, [0.35, 0.0, 0.20], atol=1e-6)


def test_nudge_starts_from_where_the_gizmo_was_dragged(gui):
    """A drag (setting the gizmo) followed by nudges continues from the dragged position."""
    gui.target_gizmo.position = INSIDE
    gui.push_goal()
    nudge_for(gui, FORWARD, 0.5)

    gui.target_gizmo.position = (0.20, 0.0, 0.25)  # the user drags it somewhere else
    gui.push_goal()
    nudge_for(gui, FORWARD, 0.5)

    np.testing.assert_allclose(gui.target_gizmo.position, [0.25, 0.0, 0.25], atol=1e-6)


def test_assisted_pad_swings_the_target_around_the_base(gui):
    """With assist on (the default), left stick right for 1 s swings the target clockwise seen
    from above along its circle (0.10 m of arc), keeping its radius and height."""
    start = np.array([0.0, 0.20, 0.15])  # on the arm's left, 0.20 m out
    gui.target_gizmo.position = start
    gui.push_goal()
    right = {**FORWARD, "left_y": 0.0, "left_x": 1.0}

    nudge_for(gui, right, 1.0)

    x, y, z = gui.target_gizmo.position
    assert np.hypot(x, y) == pytest.approx(0.20, abs=1e-9)
    assert np.arctan2(y, x) == pytest.approx(np.pi / 2 - 0.10 / 0.20, abs=1e-6)
    assert z == pytest.approx(0.15)


def test_assisted_pad_forward_moves_the_target_straight_out(gui):
    """With assist on, left stick up moves the target away from the base along its radius."""
    direction = np.array([np.cos(0.6), np.sin(0.6), 0.0])
    gui.target_gizmo.position = 0.20 * direction + [0.0, 0.0, 0.15]
    gui.push_goal()

    nudge_for(gui, FORWARD, 1.0)

    expected = 0.30 * direction + [0.0, 0.0, 0.15]
    np.testing.assert_allclose(gui.target_gizmo.position, expected, atol=1e-6)


def test_nudge_in_trajectory_mode_moves_the_path_centre(gui):
    """In Trajectory mode the left stick moves the plane gizmo, not the target gizmo."""
    gui.plane_gizmo.position = INSIDE
    gui.mode.value = "Trajectory"
    gui.set_mode("Trajectory")
    target_before = np.array(gui.target_gizmo.position)

    nudge_for(gui, FORWARD, 1.0)

    np.testing.assert_allclose(gui.plane_gizmo.position, [0.35, 0.0, 0.20], atol=1e-6)
    np.testing.assert_array_equal(gui.target_gizmo.position, target_before)


def test_gripper_button_toggles_and_relabels(gui):
    """toggle_gripper flips the session's gripper and the button names the next action."""
    assert gui.gripper.label == "Open gripper"

    gui.toggle_gripper()
    assert gui.session.gripper_open and gui.gripper.label == "Close gripper"

    gui.reset_to_rest()
    assert not gui.session.gripper_open and gui.gripper.label == "Open gripper"


def test_frame_draws_the_jaw_where_it_is(gui):
    """With the gripper open, the moving jaw is drawn in a different pose from closed."""
    geom_ids = gui._geom_ids
    closed = gui.session.frame(geom_ids).arms[0].geom_wxyzs.copy()

    gui.toggle_gripper()
    for _ in range(30):
        gui.session.tick()
    opened = gui.session.frame(geom_ids).arms[0].geom_wxyzs

    assert not np.allclose(opened, closed, atol=0.1)


#: Two target positions 90 degrees apart around the base, metres, and a gizmo pose in front.
FRONT = np.array([0.25, 0.0, 0.15])
SIDE = np.array([0.04, 0.22, 0.15])


def place_gizmo(gui, pitch: float, roll: float) -> None:
    """Put the target gizmo at FRONT with this pitch and roll, as a finished drag would."""
    gui.target_gizmo.wxyz = matrix_to_wxyz(rotation_from_pitch_roll(FRONT, pitch, roll))
    gui.target_gizmo.position = FRONT
    gui.push_goal()


def assert_gizmo_aligned(gui, pos: np.ndarray, pitch: float, roll: float) -> None:
    """The gizmo's rotation is the one for this pitch and roll at pos (no leftover yaw)."""
    expected = matrix_to_wxyz(rotation_from_pitch_roll(pos, pitch, roll))
    assert abs(np.dot(gui.target_gizmo.wxyz, expected)) == pytest.approx(1.0, abs=1e-9)


def test_dragging_the_gizmo_around_the_base_keeps_pitch_and_roll(gui):
    """Translating keeps pitch and roll; the gizmo is turned to the new heading only on release."""
    place_gizmo(gui, -0.5, 0.2)
    at_start = np.array(gui.target_gizmo.wxyz)

    # Mid-drag: the browser keeps sending the orientation the drag started with.
    for pos in (0.5 * (FRONT + SIDE), SIDE):
        gui.target_gizmo.wxyz = at_start
        gui.target_gizmo.position = pos
        gui.push_goal(dragging=True)

        target = gui.session.target
        assert (target.pitch, target.roll) == pytest.approx((-0.5, 0.2))
        np.testing.assert_allclose(gui.target_gizmo.wxyz, at_start)

    gui.push_goal()  # released

    assert (gui.session.target.pitch, gui.session.target.roll) == pytest.approx((-0.5, 0.2))
    assert_gizmo_aligned(gui, SIDE, -0.5, 0.2)


def test_rotating_the_gizmo_snaps_out_yaw_on_release(gui):
    """A yaw (about world z) changes neither pitch nor roll, and is undone on release."""
    place_gizmo(gui, 0.0, 0.0)
    cos, sin = np.cos(0.25), np.sin(0.25)  # half-angle of a 0.5 rad turn
    level = rotation_from_pitch_roll(FRONT, 0.0, 0.0)
    yaw = quat_to_matrix(np.array([cos, 0.0, 0.0, sin]))

    gui.target_gizmo.wxyz = matrix_to_wxyz(yaw @ level)
    gui.push_goal(dragging=True)
    gui.push_goal()

    assert (gui.session.target.pitch, gui.session.target.roll) == pytest.approx((0.0, 0.0), abs=1e-9)
    assert_gizmo_aligned(gui, FRONT, 0.0, 0.0)


def test_raw_orientation_leaves_the_gizmo_alone(gui):
    """With assist off, a moved gizmo keeps its world rotation (pitch and roll are re-read at
    the new heading) and a yaw stays on release."""
    gui.assist.value = False
    place_gizmo(gui, -0.5, 0.0)
    raw = np.array(gui.target_gizmo.wxyz)

    gui.target_gizmo.position = SIDE
    gui.push_goal()

    expected = pitch_roll_from_rotation(quat_to_matrix(raw), SIDE)
    target = gui.session.target
    assert (target.pitch, target.roll) == pytest.approx(expected)
    assert abs(target.pitch - (-0.5)) > 0.2
    np.testing.assert_allclose(gui.target_gizmo.wxyz, raw)


def test_turning_assist_back_on_snaps_the_gizmo(gui):
    """Switching assist back on reads the gizmo where it is, then removes its yaw."""
    gui.assist.value = False
    place_gizmo(gui, -0.5, 0.0)
    gui.target_gizmo.position = SIDE
    gui.push_goal()
    raw_target = gui.session.target

    gui.assist.value = True
    gui.push_goal()

    target = gui.session.target
    assert (target.pitch, target.roll) == pytest.approx((raw_target.pitch, raw_target.roll))
    assert_gizmo_aligned(gui, SIDE, raw_target.pitch, raw_target.roll)


def test_raw_pad_translation_does_not_touch_the_rotation(gui):
    """With assist off, the sticks and triggers move the target and leave the gizmo's rotation."""
    gui.assist.value = False
    place_gizmo(gui, -0.5, 0.3)
    raw = np.array(gui.target_gizmo.wxyz)
    axes = {"left_x": 1.0, "left_y": 0.0, "right_x": 0.0, "right_y": 0.0,
            "left_trigger": 0.0, "right_trigger": 0.0}

    gui.nudge_goal(axes, 0.5)

    assert gui.target_gizmo.position[1] == pytest.approx(FRONT[1] - 0.05)
    np.testing.assert_allclose(gui.target_gizmo.wxyz, raw)


@pytest.mark.parametrize("stick, axis, sign", [("right_y", 1, -1.0), ("right_x", 0, +1.0)])
def test_raw_pad_rotation_turns_the_gizmo_without_limits(gui, stick, axis, sign):
    """With assist off, a right stick turns the gizmo about its own pitch (y) or roll (x) axis,
    past the limits (3 s at full stick), in the same direction as with assist on."""
    gui.assist.value = False
    place_gizmo(gui, 0.0, 0.0)
    start = quat_to_matrix(np.array(gui.target_gizmo.wxyz))
    axes = {"left_x": 0.0, "left_y": 0.0, "right_x": 0.0, "right_y": 0.0,
            "left_trigger": 0.0, "right_trigger": 0.0, stick: 1.0}

    for _ in range(90):
        gui.nudge_goal(axes, 1.0 / 30)

    # Stick signs are +1: up tips up (-angle about local y), right rolls positive.
    angle = sign * 3.0 * (PITCH_RATE if stick == "right_y" else ROLL_RATE)
    half = 0.5 * angle
    quat = np.zeros(4)
    quat[0], quat[1 + axis] = np.cos(half), np.sin(half)
    expected = start @ quat_to_matrix(quat)
    np.testing.assert_allclose(quat_to_matrix(np.array(gui.target_gizmo.wxyz)), expected, atol=1e-6)


def test_servo_box_shows_the_arms_servo(gui):
    """Arm 1's Servo box shows its servo (the fit by default) and labels it."""
    box = gui._views[0].servo

    assert box.actuator() == FITTED_ACTUATOR
    assert "fitted" in box.label.content


def test_servo_preset_button_retunes_only_that_arm(gui):
    """The Ideal button gives that arm the vendored servo and updates its numbers and label."""
    gui.add_arm()
    gui.set_servo(1, IDEAL_ACTUATOR)

    assert gui.session.actuator_of(0) == FITTED_ACTUATOR
    assert gui.session.actuator_of(1) == IDEAL_ACTUATOR
    assert gui._views[1].servo.kp.value == pytest.approx(IDEAL_ACTUATOR.kp)
    assert "ideal" in gui._views[1].servo.label.content


def test_editing_a_servo_number_applies_it(gui):
    """Changing one number in the box retunes the arm at once and labels it custom."""
    box = gui._views[0].servo
    box.delay_ms.value = 60.0

    assert gui.session.actuator_of(0).delay_s == pytest.approx(0.060)
    assert gui.session.actuator_of(0).kp == pytest.approx(FITTED_ACTUATOR.kp)
    assert "custom" in box.label.content


def test_added_arm_starts_with_arm_1s_servo(gui):
    """A new arm copies arm 1's current servo, as it copies its controller."""
    gui.set_servo(0, IDEAL_ACTUATOR)
    gui.add_arm()

    assert gui.session.actuator_of(1) == IDEAL_ACTUATOR
    assert gui._views[1].servo.actuator() == IDEAL_ACTUATOR


def test_real_mode_has_no_servo_box(real_gui):
    """The real arm's box has no Servo box: its servos are real."""
    assert real_gui._views[0].servo is None
