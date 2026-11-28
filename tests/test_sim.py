"""Tests for SimArm: the MuJoCo-simulated SO-101 behind the common Arm interface."""

import threading

import mujoco
import numpy as np
import pytest

from so101ik import SCENE_XML
from so101ik.actuator import (ACTUATOR_RANGES, FITTED_ACTUATOR, IDEAL_ACTUATOR, Actuator,
                              sample_actuator)
from so101ik.arm import CONTROL_HZ
from so101ik.kinematics import HOME_Q
from so101ik.sim import KEY_RIGHT, KEY_SPACE, SimArm


def test_hold_position():
    """Commanding the current pose for 2 s keeps the arm there (small gravity sag only)."""
    arm = SimArm()
    q0 = np.zeros(5)
    arm.reset(q0)

    for _ in range(2 * CONTROL_HZ):
        arm.write_q_cmd(q0)

    assert np.max(np.abs(arm.read_q() - q0)) < 0.05


def test_tracks_step_command():
    """A 0.2 rad step on shoulder_pan is reached (within 0.02 rad) after 1 s."""
    arm = SimArm()
    q0 = np.zeros(5)
    arm.reset(q0)
    q_cmd = q0.copy()
    q_cmd[0] += 0.2

    for _ in range(CONTROL_HZ):
        arm.write_q_cmd(q_cmd)

    assert abs(arm.read_q()[0] - 0.2) < 0.02


def test_kinematics_agree():
    """After a reset to a random pose, numpy FK of read_q() matches MuJoCo's site position."""
    arm = SimArm()
    rng = np.random.default_rng(0)
    q = rng.uniform(arm.kin.q_lo, arm.kin.q_hi)
    arm.reset(q)
    p, _ = arm.kin.fk(arm.read_q())
    np.testing.assert_allclose(p, arm.site_pos(), atol=1e-6)


def test_zero_pose_not_in_collision():
    """The straight-out zero pose has no self- or floor collisions."""
    arm = SimArm()
    arm.reset(np.zeros(5))
    assert not arm.in_collision()


def _write_in_thread(arm: SimArm) -> threading.Thread:
    """Start a background thread that sends one command (blocks while the sim is paused)."""
    thread = threading.Thread(target=arm.write_q_cmd, args=(np.zeros(5),), daemon=True)
    thread.start()

    return thread


def test_pause_blocks_until_resumed():
    """Space pauses: write_q_cmd waits until space is pressed again."""
    arm = SimArm()
    arm.handle_key(KEY_SPACE)
    thread = _write_in_thread(arm)
    thread.join(timeout=0.2)
    assert thread.is_alive()  # still waiting while paused
    arm.handle_key(KEY_SPACE)
    thread.join(timeout=1.0)
    assert not thread.is_alive()


def test_step_key_releases_one_tick():
    """While paused, the right arrow lets exactly one control tick through."""
    arm = SimArm()
    arm.handle_key(KEY_SPACE)
    arm.handle_key(KEY_RIGHT)
    first = _write_in_thread(arm)
    first.join(timeout=1.0)
    assert not first.is_alive()
    second = _write_in_thread(arm)
    second.join(timeout=0.2)
    assert second.is_alive()
    arm.handle_key(KEY_SPACE)  # unpause so the thread can finish
    second.join(timeout=1.0)


def test_starts_at_given_pose():
    """SimArm(q0=...) starts there, so the viewer never shows a teleport from the zero pose."""
    q0 = np.array([0.1, -1.0, 0.8, 0.9, 0.2])
    arm = SimArm(q0=q0)
    np.testing.assert_array_equal(arm.read_q(), q0)


def test_arms_share_one_model_but_not_state():
    """All SimArms in a process share one (read-only) model, ~100 MB, but each has its own state."""
    a, b = SimArm(), SimArm()
    assert a.model is b.model

    a.reset(np.zeros(5))
    b.reset(np.full(5, 0.3))
    a.write_q_cmd(np.full(5, -0.2))

    np.testing.assert_allclose(b.read_q(), np.full(5, 0.3))  # b is unaffected by a


def test_gripper_opens_and_closes():
    """set_gripper moves the jaw to the XML joint's upper limit (open) or lower limit (closed)
    over the following ticks; reset puts it back at 0."""
    arm = SimArm()
    low, high = arm.model.joint("gripper").range
    q_cmd = arm.read_q()

    for is_open, expected in ((True, high), (False, low)):
        arm.set_gripper(is_open)
        for _ in range(60):
            arm.write_q_cmd(q_cmd)
        assert arm.read_gripper() == pytest.approx(expected, abs=0.05)

    arm.set_gripper(True)
    arm.reset(q_cmd)
    arm.write_q_cmd(q_cmd)
    assert arm.read_gripper() == pytest.approx(0.0, abs=0.05)



def progress_after(arm: SimArm, joint: int, step: float, ticks: int) -> float:
    """Settle the arm at HOME_Q, step one joint's command, and return the fraction covered."""
    for _ in range(60):
        arm.write_q_cmd(HOME_Q)
    start = arm.read_q()[joint]
    command = HOME_Q.copy()
    command[joint] += step

    for _ in range(ticks):
        arm.write_q_cmd(command)

    return float((arm.read_q()[joint] - start) / (command[joint] - start))


def test_ideal_actuator_is_the_vendored_one():
    """IDEAL_ACTUATOR holds exactly the servo values of the robot's MJCF."""
    vendored = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    dof = vendored.jnt_dofadr[vendored.actuator_trnid[0, 0]]

    assert vendored.actuator_gainprm[0, 0] == IDEAL_ACTUATOR.kp
    assert -vendored.actuator_biasprm[0, 2] == IDEAL_ACTUATOR.kv
    assert vendored.dof_frictionloss[dof] == IDEAL_ACTUATOR.friction


def test_ideal_servo_is_half_way_after_one_tick():
    """The default (vendored) servo covers about half of a 0.1 rad step in one control tick."""
    assert progress_after(SimArm(), joint=0, step=0.1, ticks=1) == pytest.approx(0.5, abs=0.1)


def test_fitted_servo_has_not_moved_after_one_tick_and_is_slower():
    """With the fit's one-tick delay nothing moves in the first tick, and the rise is slower."""
    arm = SimArm(actuator=FITTED_ACTUATOR)

    assert abs(progress_after(arm, joint=0, step=0.1, ticks=1)) < 0.02
    assert 0.2 < progress_after(arm, joint=0, step=0.1, ticks=3) < 0.6  # real arm: 0.3-0.4


def test_fitted_servo_sags_under_gravity():
    """Held at HOME_Q, the fitted servo's elbow rests millimetres-to-centimetres off its command."""
    ideal, fitted = SimArm(), SimArm(actuator=FITTED_ACTUATOR)

    for _ in range(60):
        ideal.write_q_cmd(HOME_Q)
        fitted.write_q_cmd(HOME_Q)

    assert abs(ideal.read_q()[2] - HOME_Q[2]) < 0.005
    assert abs(fitted.read_q()[2] - HOME_Q[2]) > 0.01


def test_delay_works_between_ticks():
    """Half a tick of delay leaves the first tick's progress between none and the full amount."""
    half_tick = Actuator(kp=FITTED_ACTUATOR.kp, kv=FITTED_ACTUATOR.kv,
                         friction=FITTED_ACTUATOR.friction, delay_s=0.5 / CONTROL_HZ)
    no_delay = Actuator(kp=FITTED_ACTUATOR.kp, kv=FITTED_ACTUATOR.kv,
                        friction=FITTED_ACTUATOR.friction, delay_s=0.0)

    half = progress_after(SimArm(actuator=half_tick), joint=0, step=0.1, ticks=1)
    full = progress_after(SimArm(actuator=no_delay), joint=0, step=0.1, ticks=1)

    assert 0.005 < half < full


def test_arms_with_different_servos_in_one_process_dont_affect_each_other():
    """An ideal arm moves exactly the same whether or not a fitted arm steps in between."""
    alone, together, fitted = SimArm(), SimArm(), SimArm(actuator=FITTED_ACTUATOR)
    command = HOME_Q + 0.1

    for _ in range(20):
        alone.write_q_cmd(command)
    for _ in range(20):
        together.write_q_cmd(command)
        fitted.write_q_cmd(command)

    np.testing.assert_array_equal(alone.read_q(), together.read_q())


def test_set_actuator_takes_effect_at_the_next_reset():
    """set_actuator switches the servo model (delay line included) once the arm is reset."""
    arm = SimArm()
    arm.set_actuator(FITTED_ACTUATOR)
    arm.reset(HOME_Q)

    assert abs(progress_after(arm, joint=0, step=0.1, ticks=1)) < 0.02


def test_sampled_actuators_stay_in_range_and_repeat_with_the_seed():
    """sample_actuator draws every field inside ACTUATOR_RANGES; the same seed, the same servo."""
    drawn = [sample_actuator(np.random.default_rng(seed)) for seed in range(50)]

    for actuator in drawn:
        for name, (low, high) in ACTUATOR_RANGES.items():
            assert low <= getattr(actuator, name) <= high
    assert sample_actuator(np.random.default_rng(3)) == drawn[3]


def test_retune_changes_the_delay_without_a_reset():
    """retune takes effect live: an ideal arm given a 100 ms delay doesn't move for 3 ticks."""
    arm = SimArm()
    arm.retune(Actuator(kp=IDEAL_ACTUATOR.kp, kv=IDEAL_ACTUATOR.kv,
                        friction=IDEAL_ACTUATOR.friction, delay_s=0.1))

    assert abs(progress_after(arm, joint=0, step=0.1, ticks=3)) < 0.02


def test_retune_to_a_shorter_delay_keeps_the_newest_commands():
    """Shrinking the delay drops the oldest in-flight commands and keeps the newest ones."""
    slow = Actuator(kp=15.0, kv=0.8, friction=0.12, delay_s=0.1)
    arm = SimArm(actuator=slow)
    commands = [HOME_Q + 0.01 * k for k in range(4)]

    for command in commands:
        arm.write_q_cmd(command)
    arm.retune(FITTED_ACTUATOR)

    assert len(arm._commands) == 3
    np.testing.assert_array_equal(arm._commands[-1], commands[-1])
    np.testing.assert_array_equal(arm._commands[0], commands[-3])
