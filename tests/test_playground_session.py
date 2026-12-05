"""The playground's simulation: arms, controllers, targets, reset, pause (so101play/session.py)."""

import threading
import time

import numpy as np
import pytest

from so101ik.actuator import FITTED_ACTUATOR, IDEAL_ACTUATOR
from so101ik.arm import CONTROL_HZ, JOINT_IDS, rad_to_ticks
from so101ik.controllers import DLSController, PolicyController, step_limit
from so101ik.kinematics import HOME_Q, Target
from so101play.session import (
    MAX_ARMS,
    N_JOINTS,
    REST_Q,
    TRAIL_POINTS,
    Rig,
    Session,
    build_controller,
    controller_choices,
    count_sign_flips,
    find_policies,
    run_realtime,
)

# The fake servo bus (pytest puts tests/ on the import path).
from test_real_arm import InstantServoBus, make_arm, mid_positions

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
    """The dropdown lists naive, tuned, fitted, then every policy file."""
    assert controller_choices(tiny_policy_dir) == ["naive", "tuned", "fitted", "a.npz", "b.npz"]


def test_build_controller_makes_each_kind(tiny_policy_dir):
    """DLS presets by name, PolicyController for a file name in the policies folder."""
    kin = Session(tiny_policy_dir).kin
    assert build_controller("naive", kin, tiny_policy_dir).preset == "naive"
    assert build_controller("tuned", kin, tiny_policy_dir).preset == "tuned"
    assert build_controller("fitted", kin, tiny_policy_dir).gain == 0.3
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
        session.set_controller(0, "broken.npz")

    assert session.rigs[0].controller_name == "tuned"
    assert session.tick()


def test_session_starts_at_rest_holding_still(tiny_policy_dir):
    """At launch the arm is at REST_Q, commanded to stay there, with a target where the gripper is."""
    session = Session(tiny_policy_dir)
    np.testing.assert_allclose(session.rigs[0].arm.read_q(), REST_Q)
    np.testing.assert_array_equal(session.rigs[0].q_cmd, REST_Q)

    gripper, _ = session.kin.fk(REST_Q)
    np.testing.assert_allclose(session.target.pos, gripper)
    assert session.rigs[0].controller_name == "tuned"


def test_switching_controller_keeps_the_arm_where_it_is(tiny_policy_dir):
    """A switch changes the controller only: q_cmd, the measured joints and the clock carry on."""
    session = Session(tiny_policy_dir)
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, 20)

    q_before = session.rigs[0].arm.read_q()
    q_cmd_before = session.rigs[0].q_cmd.copy()
    t_before = session.t
    session.set_controller(0, "a.npz")

    assert session.rigs[0].controller_name == "a.npz"
    assert isinstance(session.rigs[0].controller, PolicyController)
    np.testing.assert_array_equal(session.rigs[0].arm.read_q(), q_before)
    np.testing.assert_array_equal(session.rigs[0].q_cmd, q_cmd_before)
    assert session.t == t_before


def test_switching_resets_the_new_controller(tiny_policy_dir):
    """Switching back to a policy starts it with a clean previous action."""
    session = Session(tiny_policy_dir, controller="a.npz")
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, 5)
    assert np.any(session.rigs[0].controller.prev_action != 0)

    session.set_controller(0, "tuned")
    session.set_controller(0, "a.npz")
    np.testing.assert_array_equal(session.rigs[0].controller.prev_action, np.zeros(5))


def test_first_tick_after_switch_is_one_small_step(tiny_policy_dir):
    """Right after a switch, the command moves by at most one step limit: no jump."""
    session = Session(tiny_policy_dir)
    target = Target(pos=REACHABLE, speed=0.5)
    session.set_target(target)
    run_ticks(session, 10)

    session.set_controller(0, "naive")
    q_cmd_before = session.rigs[0].q_cmd.copy()
    session.tick()
    assert np.max(np.abs(session.rigs[0].q_cmd - q_cmd_before)) <= step_limit(target) + 1e-12


def test_new_target_does_not_reset_anything(tiny_policy_dir):
    """Giving a new target (or target stream) leaves the arm, q_cmd, controller and clock alone."""
    session = Session(tiny_policy_dir)
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, 15)

    q_before = session.rigs[0].arm.read_q()
    q_cmd_before = session.rigs[0].q_cmd.copy()
    controller_before = session.rigs[0].controller
    t_before = session.t
    session.set_target_fn(lambda t: Target(pos=REACHABLE + [0.0, 0.0, 0.05 * np.sin(t)]))

    np.testing.assert_array_equal(session.rigs[0].arm.read_q(), q_before)
    np.testing.assert_array_equal(session.rigs[0].q_cmd, q_cmd_before)
    assert session.rigs[0].controller is controller_before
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
    """On the default (fitted, slower) servo, 5 s of DLS bring the gripper within 5 mm."""
    session = Session(tiny_policy_dir, controller=name)
    session.set_target(Target(pos=REACHABLE))
    start_mm = session.status().rigs[0].pos_err_mm
    run_ticks(session, 5 * CONTROL_HZ)

    assert start_mm > 50
    assert session.status().rigs[0].pos_err_mm < 5


def test_policy_controller_ticks_within_the_speed_limit(tiny_policy_dir):
    """A (stand-in) policy runs every tick and never moves the command more than the step limit."""
    session = Session(tiny_policy_dir, controller="b.npz")
    target = Target(pos=REACHABLE, speed=0.3)
    session.set_target(target)

    for _ in range(30):
        q_cmd_before = session.rigs[0].q_cmd.copy()
        session.tick()
        assert np.max(np.abs(session.rigs[0].q_cmd - q_cmd_before)) <= step_limit(target) + 1e-6


def test_reset_to_rest_teleports_and_clears(tiny_policy_dir):
    """Reset puts the arm back at REST_Q, commands REST_Q, clears the trail and the controller's memory."""
    session = Session(tiny_policy_dir, controller="a.npz")
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, 30)

    session.reset_to_rest()
    np.testing.assert_allclose(session.rigs[0].arm.read_q(), REST_Q)
    np.testing.assert_array_equal(session.rigs[0].q_cmd, REST_Q)
    np.testing.assert_array_equal(session.rigs[0].arm.data.qvel, 0.0)
    np.testing.assert_array_equal(session.rigs[0].controller.prev_action, np.zeros(5))
    assert len(session.rigs[0].trail) == 0
    assert session.rigs[0].controller_name == "a.npz"  # the controller choice survives


def test_pause_freezes_the_simulation(tiny_policy_dir):
    """While paused, tick() does nothing; after resuming it steps again."""
    session = Session(tiny_policy_dir)
    session.set_target(Target(pos=REACHABLE))
    session.set_paused(True)
    q_cmd_before = session.rigs[0].q_cmd.copy()

    assert session.tick() is False
    np.testing.assert_array_equal(session.rigs[0].q_cmd, q_cmd_before)
    assert session.status().paused

    session.set_paused(False)
    assert session.tick() is True
    assert np.any(session.rigs[0].q_cmd != q_cmd_before)


def test_trail_keeps_the_most_recent_gripper_positions(tiny_policy_dir):
    """The trail holds at most TRAIL_POINTS positions, the last one being the gripper now."""
    # The vendored servo, so the arm is at rest by the end and "now" is exact (the fitted one
    # still creeps a few hundredths of a millimetre per tick).
    session = Session(tiny_policy_dir, actuator=IDEAL_ACTUATOR)
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, TRAIL_POINTS + 10)

    frame = session.frame([])
    assert frame.arms[0].trail.shape == (TRAIL_POINTS, 3)
    np.testing.assert_allclose(frame.arms[0].trail[-1], session.rigs[0].arm.site_pos(), atol=1e-6)


def test_status_reports_errors_against_the_current_target(tiny_policy_dir):
    """The readout's errors are Kinematics.pose_error at the measured joints, in mm and degrees."""
    session = Session(tiny_policy_dir)
    target = Target(pos=REACHABLE, pitch=0.3, roll=-0.2, w_pitch=1.0)
    session.set_target(target)
    session.tick()

    err = session.kin.pose_error(session.rigs[0].arm.read_q(), target)
    status = session.status().rigs[0]
    assert status.pos_err_mm == pytest.approx(1000 * np.linalg.norm(err[:3]))
    assert status.pitch_err_deg == pytest.approx(np.rad2deg(err[3]))
    assert status.roll_err_deg == pytest.approx(np.rad2deg(err[4]))


def test_count_sign_flips():
    """A joint flips when its step reverses direction; tiny steps (below min_step) don't count."""
    prev = np.array([0.01, -0.01, 0.01, 0.0001, 0.01])
    now = np.array([-0.01, -0.01, 0.01, -0.0001, -0.0001])
    assert count_sign_flips(prev, now, min_step=0.001) == 1


def test_chattering_controller_shows_flips(tiny_policy_dir):
    """A controller whose joint 0 reverses every tick reads CONTROL_HZ / 5 flips per joint per s."""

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
    session.rigs[0].controller = Chatter(session.kin)
    run_ticks(session, CONTROL_HZ + 1)
    assert session.status().rigs[0].flips_per_s == pytest.approx(CONTROL_HZ / N_JOINTS)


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


# --- several arms -----------------------------------------------------------------------------

def test_every_rig_gets_the_same_target(tiny_policy_dir):
    """All arms are stepped against one target per tick, so two DLS arms both reach it."""
    session = Session(tiny_policy_dir, controller="tuned")
    session.add_rig("naive")
    target = Target(pos=REACHABLE)
    session.set_target(target)
    run_ticks(session, 5 * CONTROL_HZ)

    rows = session.status().rigs
    assert [row.controller for row in rows] == ["tuned", "naive"]
    assert all(row.pos_err_mm < 5 for row in rows)
    assert session.frame([]).target is target


def test_adding_and_removing_leaves_other_arms_alone(tiny_policy_dir):
    """add_rig / remove_rig don't touch the other rigs' q_cmd or joints."""
    session = Session(tiny_policy_dir)
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, 20)

    first = session.rigs[0]
    q_cmd_before = first.q_cmd.copy()
    q_before = first.arm.read_q()

    session.add_rig("tuned")
    session.remove_rig(1)

    assert session.rigs == [first]
    assert np.array_equal(first.q_cmd, q_cmd_before)
    assert np.array_equal(first.arm.read_q(), q_before)


def test_new_arm_starts_at_rest(tiny_policy_dir):
    """A newly added arm starts at REST_Q (commanded there too), even if the others have moved."""
    session = Session(tiny_policy_dir)
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, 20)

    slot = session.add_rig("naive")
    new = session.rig(slot)

    np.testing.assert_allclose(new.arm.read_q(), REST_Q)
    np.testing.assert_array_equal(new.q_cmd, REST_Q)
    assert len(new.trail) == 0
    assert not np.allclose(session.rigs[0].arm.read_q(), REST_Q)


def test_arm_added_while_paused_waits_for_resume(tiny_policy_dir):
    """An arm added while paused stays at rest until the simulation resumes."""
    session = Session(tiny_policy_dir)
    session.set_target(Target(pos=REACHABLE))
    session.set_paused(True)

    slot = session.add_rig("tuned")
    run_ticks(session, 5)
    np.testing.assert_array_equal(session.rig(slot).q_cmd, REST_Q)

    session.set_paused(False)
    run_ticks(session, 5)
    assert not np.array_equal(session.rig(slot).q_cmd, REST_Q)


def test_reset_and_pause_cover_all_arms(tiny_policy_dir):
    """reset_to_rest returns every rig to REST_Q; while paused no rig moves."""
    session = Session(tiny_policy_dir)
    session.add_rig("naive")
    session.set_target(Target(pos=REACHABLE))
    run_ticks(session, 20)

    session.set_paused(True)
    q_cmds_before = [rig.q_cmd.copy() for rig in session.rigs]
    run_ticks(session, 5)

    for rig, q_cmd_before in zip(session.rigs, q_cmds_before):
        np.testing.assert_array_equal(rig.q_cmd, q_cmd_before)

    session.reset_to_rest()

    for rig in session.rigs:
        np.testing.assert_allclose(rig.arm.read_q(), REST_Q)
        np.testing.assert_array_equal(rig.q_cmd, REST_Q)
        assert len(rig.trail) == 0


def test_arm_limit_and_first_arm_is_permanent(tiny_policy_dir):
    """A 5th arm raises ValueError; remove_rig(0) and removing an unknown slot raise ValueError."""
    session = Session(tiny_policy_dir)

    for _ in range(MAX_ARMS - 1):
        session.add_rig("tuned")

    with pytest.raises(ValueError):
        session.add_rig("tuned")

    with pytest.raises(ValueError):
        session.remove_rig(0)

    session.remove_rig(2)

    with pytest.raises(ValueError):
        session.remove_rig(2)

    assert len(session.rigs) == MAX_ARMS - 1


def test_slots_are_reused_lowest_first(tiny_policy_dir):
    """After removing slot 1 of {0, 1, 2}, the next add gets slot 1; rigs stay in slot order."""
    session = Session(tiny_policy_dir)
    assert session.add_rig("tuned") == 1
    assert session.add_rig("tuned") == 2

    session.remove_rig(1)

    assert session.add_rig("naive") == 1
    assert [rig.slot for rig in session.rigs] == [0, 1, 2]
    assert session.rig(1).controller_name == "naive"


def test_bad_policy_adds_no_arm(tiny_policy_dir):
    """add_rig with a missing or unusable policy raises and leaves the arms as they were."""
    write_broken_policy(tiny_policy_dir)
    session = Session(tiny_policy_dir)

    with pytest.raises(FileNotFoundError):
        session.add_rig("missing.npz")

    with pytest.raises(ValueError, match="broken.npz"):
        session.add_rig("broken.npz")

    assert [rig.slot for rig in session.rigs] == [0]
    assert session.add_rig("tuned") == 1  # the failed adds didn't use up a slot


def test_switching_one_arm_leaves_the_other(tiny_policy_dir):
    """set_controller(1, ...) changes only rig 1's controller."""
    session = Session(tiny_policy_dir)
    session.add_rig("tuned")
    first_controller = session.rigs[0].controller

    session.set_controller(1, "a.npz")

    assert session.rig(1).controller_name == "a.npz"
    assert isinstance(session.rig(1).controller, PolicyController)
    assert session.rigs[0].controller_name == "tuned"
    assert session.rigs[0].controller is first_controller


def test_switching_an_unknown_arm_raises(tiny_policy_dir):
    """set_controller on a slot with no arm (e.g. just removed) raises ValueError."""
    session = Session(tiny_policy_dir)

    with pytest.raises(ValueError):
        session.set_controller(3, "tuned")


def test_flips_are_per_joint(tiny_policy_dir):
    """Flips are per joint: one joint (of 5) reversing every tick reads 30 / 5 = 6 flips/s."""
    rig = Rig(0, "tuned", tiny_policy_dir)
    sign = 1.0

    for _ in range(CONTROL_HZ + 1):
        sign = -sign
        rig.record_step(np.array([1e-2 * sign, 1e-2, 1e-2, 1e-2, 1e-2]))

    flips_per_s = rig.status(Target(pos=REACHABLE)).flips_per_s
    assert abs(flips_per_s - CONTROL_HZ / N_JOINTS) < 1


def test_frame_has_one_entry_per_arm(tiny_policy_dir):
    """frame() reports every rig's slot, geom poses and trail, in slot order."""
    session = Session(tiny_policy_dir)
    session.add_rig("naive")
    run_ticks(session, 3)

    frame = session.frame([0, 1])

    assert [arm.slot for arm in frame.arms] == [0, 1]
    assert frame.arms[1].geom_positions.shape == (2, 3)
    assert frame.arms[1].geom_wxyzs.shape == (2, 4)
    assert frame.arms[1].trail.shape == (3, 3)


# --- the real arm (on a fake servo bus) -------------------------------------------------------


class CountingBus(InstantServoBus):
    """An InstantServoBus that also counts position reads (one serial round trip each)."""


    def __init__(self, positions: dict[int, int]):
        super().__init__(positions)
        self.reads = 0


    def read_positions(self, ids: list[int]) -> dict[int, int] | None:
        self.reads += 1
        return super().read_positions(ids)


@pytest.fixture
def real_arm(tmp_path):
    """An enabled RealArm on a counting fake bus, its servos near mid-range (gripper up high)."""
    arm = make_arm(tmp_path, CountingBus(mid_positions()))
    arm.enable()

    return arm


@pytest.fixture
def real_arm_at_home(tmp_path):
    """An enabled RealArm on a counting fake bus, resting at HOME_Q."""
    bus = CountingBus(mid_positions())
    arm = make_arm(tmp_path, bus)
    home_ticks = rad_to_ticks(HOME_Q, arm.cal, arm.mapping)
    bus.positions.update(dict(zip(JOINT_IDS, (int(t) for t in home_ticks))))
    arm.enable()

    return arm


def test_real_session_without_mujoco_runs_one_arm_and_refuses_more(tiny_policy_dir, real_arm,
                                                                    monkeypatch):
    """Without MuJoCo a real-arm session has exactly one arm; add_rig is refused."""
    monkeypatch.setattr("so101play.session.sim_available", lambda: False)
    session = Session(tiny_policy_dir, real_arm=real_arm)

    assert session.real and len(session.rigs) == 1
    with pytest.raises(ValueError):
        session.add_rig("tuned")
    assert len(session.rigs) == 1


def test_sim_arm_added_next_to_the_real_arm_starts_at_its_pose(tiny_policy_dir, real_arm_at_home):
    """With MuJoCo, add_rig on a real session adds a sim arm at the real arm's pose, held there."""
    session = Session(tiny_policy_dir, real_arm=real_arm_at_home)
    slot = session.add_rig("tuned")
    sim = session.rig(slot)

    assert session.sim_available and not sim.real
    np.testing.assert_allclose(sim.q, session.rigs[0].q, atol=1e-6)
    np.testing.assert_allclose(sim.q_cmd, session.rigs[0].q, atol=1e-6)


def test_real_and_sim_arms_tick_together(tiny_policy_dir, real_arm_at_home):
    """One tick steps the real arm (one bus write) and the sim arm next to it, on one target."""
    session = Session(tiny_policy_dir, real_arm=real_arm_at_home)
    session.add_rig("tuned")
    session.set_paused(False)
    session.set_target(Target(pos=np.array([0.25, 0.05, 0.15])))
    writes = len(real_arm_at_home._bus.position_writes)
    sim_before = session.rig(1).q.copy()

    session.tick()

    assert len(real_arm_at_home._bus.position_writes) == writes + 1
    assert np.abs(session.rig(1).q - sim_before).max() > 0


def test_snap_sims_to_real_moves_only_the_sim_arms(tiny_policy_dir, real_arm):
    """snap_sims_to_real teleports sim arms to the real arm's pose and sends the real arm nothing."""
    session = Session(tiny_policy_dir, real_arm=real_arm)
    session.add_rig("tuned")
    session.rig(1).reset_to(REST_Q)
    writes = len(real_arm._bus.position_writes)

    session.snap_sims_to_real()

    np.testing.assert_allclose(session.rig(1).q, session.rigs[0].q, atol=1e-6)
    assert len(real_arm._bus.position_writes) == writes


def test_snap_sims_to_real_needs_a_real_arm(tiny_policy_dir):
    """A sim-only session refuses snap_sims_to_real (reset_to_rest is its reset)."""
    with pytest.raises(RuntimeError):
        Session(tiny_policy_dir).snap_sims_to_real()


def test_real_session_refuses_reset_to_rest(tiny_policy_dir, real_arm):
    """A real arm can't be teleported: reset_to_rest raises and nothing is written."""
    session = Session(tiny_policy_dir, real_arm=real_arm)
    writes = len(real_arm._bus.position_writes)

    with pytest.raises(RuntimeError):
        session.reset_to_rest()

    assert len(real_arm._bus.position_writes) == writes


def test_real_session_starts_paused_and_sends_nothing(tiny_policy_dir, real_arm):
    """A real-arm session starts paused: ticks send no command until the user resumes."""
    session = Session(tiny_policy_dir, real_arm=real_arm)
    writes = len(real_arm._bus.position_writes)

    assert session.paused
    assert not session.tick()
    assert len(real_arm._bus.position_writes) == writes


def test_real_session_holds_the_measured_pose_when_resumed(tiny_policy_dir, real_arm_at_home):
    """Resumed without a new target, the first ticks command exactly the pose enable() found."""
    session = Session(tiny_policy_dir, real_arm=real_arm_at_home)
    session.set_paused(False)

    for _ in range(3):
        session.tick()

    bus = real_arm_at_home._bus
    assert len(bus.position_writes) == 4  # enable() + 3 ticks
    assert bus.position_writes[-1] == bus.position_writes[0]


@pytest.mark.parametrize("real", [False, True])
def test_session_does_not_clamp_targets(tiny_policy_dir, real_arm, real):
    """A target 0.6 m out and below the table is kept as given, in the sim and on the real arm."""
    session = Session(tiny_policy_dir, real_arm=real_arm if real else None)
    far = np.array([0.6, 0.0, -0.1])

    session.set_paused(False)
    session.set_target(Target(pos=far))
    session.tick()

    np.testing.assert_array_equal(session.target.pos, far)
    np.testing.assert_array_equal(session.target_fn(0.0).pos, far)


def test_real_session_reads_the_bus_once_per_tick(tiny_policy_dir, real_arm):
    """One tick = one serial read; drawing a frame and the readout add none."""
    session = Session(tiny_policy_dir, real_arm=real_arm)
    session.set_paused(False)
    bus = real_arm._bus
    before = bus.reads

    session.tick()
    session.frame([0, 1])
    session.status()

    assert bus.reads - before == 1


def test_real_session_reports_read_failures(tiny_policy_dir, real_arm):
    """The status carries the real arm's read-failure count; a sim session reports None."""
    assert Session(tiny_policy_dir, real_arm=real_arm).status().read_failures == 0
    assert Session(tiny_policy_dir).status().read_failures is None


def test_toggle_gripper_alternates_on_every_arm(tiny_policy_dir):
    """The first toggle opens, the next closes; every arm follows, including one added later."""
    session = Session(tiny_policy_dir)

    session.toggle_gripper()
    session.add_rig("tuned")
    for _ in range(30):
        session.tick()
    assert session.gripper_open
    assert all(rig.gripper > 1.5 for rig in session.rigs)

    session.toggle_gripper()
    for _ in range(30):
        session.tick()
    assert not session.gripper_open
    assert all(rig.gripper < 0.0 for rig in session.rigs)


def test_toggle_gripper_is_ignored_while_paused(tiny_policy_dir, real_arm):
    """Paused (as a real session starts), a toggle is dropped: nothing moves on resume."""
    session = Session(tiny_policy_dir, real_arm=real_arm)
    start = real_arm._bus.positions[6]

    session.toggle_gripper()
    session.set_paused(False)
    session.tick()

    assert not session.gripper_open
    assert real_arm._bus.position_writes[-1][6] == start


def test_reset_to_rest_closes_the_gripper_state(tiny_policy_dir):
    """After "reset to rest" the session's gripper counts as closed, so the next toggle opens."""
    session = Session(tiny_policy_dir)
    session.toggle_gripper()

    session.reset_to_rest()

    assert not session.gripper_open



def test_sim_arms_use_the_session_servo_including_added_ones(tiny_policy_dir):
    """Every sim arm, the first and any added later, gets the session's servo (default: the fit)."""
    default = Session(tiny_policy_dir)
    ideal = Session(tiny_policy_dir, actuator=IDEAL_ACTUATOR)
    ideal.add_rig("naive")

    assert default.rigs[0].arm.actuator == FITTED_ACTUATOR
    assert [rig.arm.actuator for rig in ideal.rigs] == [IDEAL_ACTUATOR, IDEAL_ACTUATOR]


def test_set_actuator_changes_only_that_arm(tiny_policy_dir):
    """set_actuator retunes one sim arm live; the others keep their servos."""
    session = Session(tiny_policy_dir)
    session.add_rig("naive")
    session.set_actuator(1, IDEAL_ACTUATOR)

    assert session.actuator_of(0) == FITTED_ACTUATOR
    assert session.actuator_of(1) == IDEAL_ACTUATOR


def test_add_rig_can_start_with_its_own_servo(tiny_policy_dir):
    """add_rig takes an optional servo; without one the arm gets the session's."""
    session = Session(tiny_policy_dir)
    session.add_rig("naive", IDEAL_ACTUATOR)
    session.add_rig("naive")

    assert [session.actuator_of(slot) for slot in (1, 2)] == [IDEAL_ACTUATOR, FITTED_ACTUATOR]


def test_real_arms_servos_cant_be_changed(tiny_policy_dir, real_arm):
    """The real arm's servos are real: actuator_of and set_actuator refuse it."""
    session = Session(tiny_policy_dir, real_arm=real_arm)

    with pytest.raises(ValueError):
        session.actuator_of(0)
    with pytest.raises(ValueError):
        session.set_actuator(0, IDEAL_ACTUATOR)
