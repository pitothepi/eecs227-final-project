"""The playground's running simulation: controllers, targets, reset, pause (so101play/session.py)."""

import threading
import time

import numpy as np
import pytest

from so101ik.arm import CONTROL_HZ
from so101ik.controllers import DLSController, PolicyController, step_limit
from so101ik.kinematics import Target
from so101play.session import (
    REST_Q,
    TRAIL_POINTS,
    Session,
    build_controller,
    controller_choices,
    count_sign_flips,
    find_policies,
    run_realtime,
)

#: A comfortably reachable point, ~9 cm from where the gripper rests.
REACHABLE = np.array([0.25, 0.08, 0.12])


def run_ticks(session: Session, n: int) -> None:
    """Advance the session n control ticks."""
    for _ in range(n):
        session.tick()


def write_broken_policy(policies_dir) -> None:
    """Copy a.npz to broken.npz with normalization stats of the wrong length (7 instead of 23)."""
    arrays = dict(np.load(policies_dir / "a.npz"))
    arrays["obs_mean"] = np.zeros(7)
    arrays["obs_var"] = np.ones(7)
    np.savez(policies_dir / "broken.npz", **arrays)


def test_find_policies_lists_npz_files_sorted(tiny_policy_dir):
    """Only *.npz files are offered, sorted by name."""
    (tiny_policy_dir / "notes.txt").write_text("not a policy")
    assert find_policies(tiny_policy_dir) == ["a.npz", "b.npz"]


def test_find_policies_in_a_missing_folder_is_empty(tmp_path):
    """A policies folder that doesn't exist yet just means no policies."""
    assert find_policies(tmp_path / "nope") == []


def test_controller_choices_put_dls_presets_first(tiny_policy_dir):
    """The dropdown lists naive, tuned, then every policy file."""
    assert controller_choices(tiny_policy_dir) == ["naive", "tuned", "a.npz", "b.npz"]


def test_build_controller_makes_each_kind(tiny_policy_dir):
    """DLS presets by name, PolicyController for a file name in the policies folder."""
    kin = Session(tiny_policy_dir).kin
    assert build_controller("naive", kin, tiny_policy_dir).preset == "naive"
    assert build_controller("tuned", kin, tiny_policy_dir).preset == "tuned"
    assert isinstance(build_controller("a.npz", kin, tiny_policy_dir), PolicyController)

    with pytest.raises(FileNotFoundError):
        build_controller("missing.npz", kin, tiny_policy_dir)


def test_build_controller_rejects_a_policy_that_does_not_fit(tiny_policy_dir):
    """A policy file whose network doesn't match its observation layout fails at load, not mid-run."""
    write_broken_policy(tiny_policy_dir)
    kin = Session(tiny_policy_dir).kin

    with pytest.raises(ValueError, match="broken.npz"):
        build_controller("broken.npz", kin, tiny_policy_dir)


def test_failed_switch_keeps_the_old_controller(tiny_policy_dir):
    """If the chosen policy can't be used, the session carries on with the controller it had."""
    write_broken_policy(tiny_policy_dir)
    session = Session(tiny_policy_dir)

    with pytest.raises(ValueError):
        session.set_controller("broken.npz")

    assert session.controller_name == "tuned"
    assert session.tick()


def test_session_starts_at_rest_holding_still(tiny_policy_dir):
    """At launch the arm is at REST_Q, commanded to stay there, with a target where the gripper is."""
    session = Session(tiny_policy_dir)
    np.testing.assert_allclose(session.arm.read_q(), REST_Q)
    np.testing.assert_array_equal(session.q_cmd, REST_Q)

    gripper, _ = session.kin.fk(REST_Q)
    np.testing.assert_allclose(session.target.pos, gripper)
    assert session.controller_name == "tuned"


def test_switching_controller_keeps_the_arm_where_it_is(tiny_policy_dir):
    """A switch changes the controller only: q_cmd, the measured joints and the clock carry on."""
    session = Session(tiny_policy_dir)
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, 20)

    q_before = session.arm.read_q()
    q_cmd_before = session.q_cmd.copy()
    t_before = session.t
    session.set_controller("a.npz")

    assert session.controller_name == "a.npz"
    assert isinstance(session.controller, PolicyController)
    np.testing.assert_array_equal(session.arm.read_q(), q_before)
    np.testing.assert_array_equal(session.q_cmd, q_cmd_before)
    assert session.t == t_before


def test_switching_resets_the_new_controller(tiny_policy_dir):
    """Switching back to a policy starts it with a clean previous action."""
    session = Session(tiny_policy_dir, controller="a.npz")
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, 5)
    assert np.any(session.controller.prev_action != 0)

    session.set_controller("tuned")
    session.set_controller("a.npz")
    np.testing.assert_array_equal(session.controller.prev_action, np.zeros(5))


def test_first_tick_after_switch_is_one_small_step(tiny_policy_dir):
    """Right after a switch, the command moves by at most one step limit: no jump."""
    session = Session(tiny_policy_dir)
    target = Target(pos=REACHABLE, speed=0.5)
    session.set_target(target)
    run_ticks(session, 10)

    session.set_controller("naive")
    q_cmd_before = session.q_cmd.copy()
    session.tick()
    assert np.max(np.abs(session.q_cmd - q_cmd_before)) <= step_limit(target) + 1e-12


def test_new_target_does_not_reset_anything(tiny_policy_dir):
    """Giving a new target (or target stream) leaves the arm, q_cmd, controller and clock alone."""
    session = Session(tiny_policy_dir)
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, 15)

    q_before = session.arm.read_q()
    q_cmd_before = session.q_cmd.copy()
    controller_before = session.controller
    t_before = session.t
    session.set_target_fn(lambda t: Target(pos=REACHABLE + [0.0, 0.0, 0.05 * np.sin(t)]))

    np.testing.assert_array_equal(session.arm.read_q(), q_before)
    np.testing.assert_array_equal(session.q_cmd, q_cmd_before)
    assert session.controller is controller_before
    assert session.t == t_before


def test_target_stream_is_read_at_session_time(tiny_policy_dir):
    """Each tick asks the target function for the target at the session clock, which advances 1/CONTROL_HZ."""
    session = Session(tiny_policy_dir)
    seen = []

    def recording_target_fn(t: float) -> Target:
        seen.append(t)
        return Target(pos=REACHABLE)

    session.set_target_fn(recording_target_fn)
    seen.clear()  # set_target_fn evaluates it once right away; only count the ticks
    t0 = session.t
    run_ticks(session, 3)
    np.testing.assert_allclose(seen, [t0, t0 + 1 / CONTROL_HZ, t0 + 2 / CONTROL_HZ])


@pytest.mark.parametrize("name", ["naive", "tuned"])
def test_dls_controllers_reach_a_reachable_target(tiny_policy_dir, name):
    """Ticking a DLS controller for 3 s brings the gripper within 5 mm of a reachable target."""
    session = Session(tiny_policy_dir, controller=name)
    session.set_target(Target(pos=REACHABLE))
    start_mm = session.status().pos_err_mm
    run_ticks(session, 3 * CONTROL_HZ)

    assert start_mm > 50
    assert session.status().pos_err_mm < 5


def test_policy_controller_ticks_within_the_speed_limit(tiny_policy_dir):
    """A (stand-in) policy runs every tick and never moves the command more than the step limit."""
    session = Session(tiny_policy_dir, controller="b.npz")
    target = Target(pos=REACHABLE, speed=0.3)
    session.set_target(target)

    for _ in range(30):
        q_cmd_before = session.q_cmd.copy()
        session.tick()
        assert np.max(np.abs(session.q_cmd - q_cmd_before)) <= step_limit(target) + 1e-6


def test_reset_to_rest_teleports_and_clears(tiny_policy_dir):
    """Reset puts the arm back at REST_Q, commands REST_Q, clears the trail and the controller's memory."""
    session = Session(tiny_policy_dir, controller="a.npz")
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, 30)

    session.reset_to_rest()
    np.testing.assert_allclose(session.arm.read_q(), REST_Q)
    np.testing.assert_array_equal(session.q_cmd, REST_Q)
    np.testing.assert_array_equal(session.arm.data.qvel, 0.0)
    np.testing.assert_array_equal(session.controller.prev_action, np.zeros(5))
    assert len(session.trail) == 0
    assert session.controller_name == "a.npz"  # the controller choice survives


def test_pause_freezes_the_simulation(tiny_policy_dir):
    """While paused, tick() does nothing; after resuming it steps again."""
    session = Session(tiny_policy_dir)
    session.set_target(Target(pos=REACHABLE))
    session.set_paused(True)
    q_cmd_before = session.q_cmd.copy()

    assert session.tick() is False
    np.testing.assert_array_equal(session.q_cmd, q_cmd_before)
    assert session.status().paused

    session.set_paused(False)
    assert session.tick() is True
    assert np.any(session.q_cmd != q_cmd_before)


def test_trail_keeps_the_most_recent_gripper_positions(tiny_policy_dir):
    """The trail holds at most TRAIL_POINTS positions, the last one being the gripper now."""
    session = Session(tiny_policy_dir)
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, TRAIL_POINTS + 10)

    frame = session.frame([])
    assert frame.trail.shape == (TRAIL_POINTS, 3)
    np.testing.assert_allclose(frame.trail[-1], session.arm.site_pos(), atol=1e-6)


def test_status_reports_errors_against_the_current_target(tiny_policy_dir):
    """The readout's errors are Kinematics.pose_error at the measured joints, in mm and degrees."""
    session = Session(tiny_policy_dir)
    target = Target(pos=REACHABLE, pitch=0.3, roll=-0.2, w_pitch=1.0)
    session.set_target(target)
    session.tick()

    err = session.kin.pose_error(session.arm.read_q(), target)
    status = session.status()
    assert status.pos_err_mm == pytest.approx(1000 * np.linalg.norm(err[:3]))
    assert status.pitch_err_deg == pytest.approx(np.rad2deg(err[3]))
    assert status.roll_err_deg == pytest.approx(np.rad2deg(err[4]))


def test_count_sign_flips():
    """A joint flips when its step reverses direction; tiny steps (below min_step) don't count."""
    prev = np.array([0.01, -0.01, 0.01, 0.0001, 0.01])
    now = np.array([-0.01, -0.01, 0.01, -0.0001, -0.0001])
    assert count_sign_flips(prev, now, min_step=0.001) == 1


def test_chattering_controller_shows_flips(tiny_policy_dir):
    """A controller whose steps alternate direction every tick reports flips per second."""

    class Chatter:
        """Fake controller: joint 0 goes +0.01 rad, then -0.01 rad, and so on."""

        def __init__(self, kin):
            self.kin = kin
            self.sign = 1.0


        def step(self, q, q_cmd, target):
            self.sign = -self.sign
            return np.array([0.01 * self.sign, 0.0, 0.0, 0.0, 0.0])


        def reset(self):
            self.sign = 1.0

    session = Session(tiny_policy_dir)
    session.controller = Chatter(session.kin)
    run_ticks(session, CONTROL_HZ + 1)
    assert session.status().flips_per_s == pytest.approx(CONTROL_HZ)


def test_run_realtime_holds_control_hz(tiny_policy_dir):
    """The background loop ticks at about CONTROL_HZ and stops when asked."""
    session = Session(tiny_policy_dir)
    stop = threading.Event()
    thread = threading.Thread(target=run_realtime, args=(session, stop))
    thread.start()
    time.sleep(1.0)
    stop.set()
    thread.join(timeout=2.0)

    assert not thread.is_alive()
    ticks = round(session.t * CONTROL_HZ)
    assert 0.8 * CONTROL_HZ <= ticks <= 1.2 * CONTROL_HZ
