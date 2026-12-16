"""RealArm and the tick <-> radian mapping, tested against an in-memory fake servo bus.

No hardware: FakeBus stands in for the serial bus and records every write, so the tests can
check what the arm *would* have been told (above all: no jump at startup, torque always off at
the end).
"""

import json

import numpy as np
import pytest

from so101ik.arm import (ADDR_HOMING_OFFSET, ADDR_TORQUE_ENABLE, GRIPPER_ID, GRIPPER_RANGE, JOINT_IDS, TELEMETRY_KEYS,
                         RealArm, ScsBus, load_calibration, rad_to_ticks, ticks_to_rad)

#: The user's LeRobot calibration (2026-11), so the ranges are realistic.
CALIBRATION = {
    "shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 1771, "range_min": 716, "range_max": 3469},
    "shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": -1228, "range_min": 874, "range_max": 3299},
    "elbow_flex": {"id": 3, "drive_mode": 0, "homing_offset": 2013, "range_min": 951, "range_max": 3182},
    "wrist_flex": {"id": 4, "drive_mode": 0, "homing_offset": 1870, "range_min": 895, "range_max": 3242},
    "wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": 2020, "range_min": 0, "range_max": 4095},
    "gripper": {"id": 6, "drive_mode": 0, "homing_offset": 1288, "range_min": 1511, "range_max": 3046},
}

#: A mapping with a flipped joint and offsets, so the tests exercise both.
MAPPING = {"sign": [1, -1, 1, -1, 1], "offset": [0.0, 0.1, -0.2, 0.0, 0.05], "rest_q": None}


class FakeBus:
    """Test stand-in for the servo bus: raw positions per id, plus a log of every write."""


    def __init__(self, positions: dict[int, int]):
        self.positions = dict(positions)
        self.position_writes: list[dict[int, int]] = []
        self.byte_writes: list[tuple[int, int, int]] = []
        self.fail_next_reads = 0
        self.fail_position_writes = False


    def read_positions(self, ids: list[int]) -> dict[int, int] | None:
        if self.fail_next_reads > 0:
            self.fail_next_reads -= 1
            return None

        return {i: self.positions[i] for i in ids}


    def write_positions(self, raw: dict[int, int]) -> None:
        if self.fail_position_writes:
            raise RuntimeError("serial write failed")

        self.position_writes.append(dict(raw))


    def write_byte(self, servo_id: int, address: int, value: int) -> None:
        self.byte_writes.append((servo_id, address, value))


    def close(self) -> None:
        pass


def mid_positions() -> dict[int, int]:
    """Raw positions near the middle of every servo's range (id -> ticks)."""
    return {cal["id"]: (cal["range_min"] + cal["range_max"]) // 2 for cal in CALIBRATION.values()}


def make_arm(tmp_path, bus: FakeBus) -> RealArm:
    """A RealArm on the fake bus, with the test calibration and mapping written to files."""
    calib_path = tmp_path / "calib.json"
    calib_path.write_text(json.dumps(CALIBRATION))
    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps(MAPPING))

    return RealArm(port="fake", calib_path=calib_path, mapping_path=mapping_path, bus=bus)


def test_ticks_rad_roundtrip(tmp_path):
    """rad_to_ticks(ticks_to_rad(raw)) gives back raw, across each joint's whole range."""
    calib_path = tmp_path / "calib.json"
    calib_path.write_text(json.dumps(CALIBRATION))
    cal = load_calibration(calib_path)

    for fraction in np.linspace(0.0, 1.0, 23):
        raw = np.round(cal.range_min + fraction * (cal.range_max - cal.range_min)).astype(int)
        q = ticks_to_rad(raw, cal, MAPPING)
        np.testing.assert_array_equal(rad_to_ticks(q, cal, MAPPING), raw)


def test_mid_range_is_zero(tmp_path):
    """At the middle of a servo's calibrated range, the joint angle equals the mapping offset."""
    calib_path = tmp_path / "calib.json"
    calib_path.write_text(json.dumps(CALIBRATION))
    cal = load_calibration(calib_path)

    mid = (cal.range_min + cal.range_max) / 2

    np.testing.assert_allclose(ticks_to_rad(mid, cal, MAPPING), MAPPING["offset"], atol=1e-12)


def test_command_is_clipped_to_the_calibrated_range(tmp_path):
    """A joint command far past a limit becomes that servo's range_min or range_max, never beyond."""
    calib_path = tmp_path / "calib.json"
    calib_path.write_text(json.dumps(CALIBRATION))
    cal = load_calibration(calib_path)

    high = rad_to_ticks(np.full(5, 10.0), cal, MAPPING)
    low = rad_to_ticks(np.full(5, -10.0), cal, MAPPING)

    assert np.all(np.minimum(high, low) == cal.range_min)
    assert np.all(np.maximum(high, low) == cal.range_max)


def test_first_command_equals_measured(tmp_path):
    """enable() first commands exactly the positions it read (arm and gripper), so nothing jumps."""
    bus = FakeBus(mid_positions())
    bus.positions[3] += 400
    arm = make_arm(tmp_path, bus)

    arm.enable()

    assert bus.position_writes[0] == {i: bus.positions[i] for i in JOINT_IDS + [GRIPPER_ID]}


def test_write_before_enable_raises(tmp_path):
    """Sending a command before enable() is a programming error, not a silent move."""
    arm = make_arm(tmp_path, FakeBus(mid_positions()))

    with pytest.raises(RuntimeError):
        arm.write_q_cmd(np.zeros(5))


def test_read_failure_holds_last_q(tmp_path):
    """Two failed reads in a row (one retry) return the last good q and count one failure."""
    bus = FakeBus(mid_positions())
    arm = make_arm(tmp_path, bus)
    q_good = arm.read_q()

    bus.positions[1] += 300
    bus.fail_next_reads = 2
    q_held = arm.read_q()

    np.testing.assert_array_equal(q_held, q_good)
    assert arm.read_failures == 1


def test_one_failed_read_is_retried(tmp_path):
    """A single failed read is retried at once and returns the fresh value, counting no failure."""
    bus = FakeBus(mid_positions())
    arm = make_arm(tmp_path, bus)
    q_before = arm.read_q()

    bus.positions[1] += 300
    bus.fail_next_reads = 1
    q_after = arm.read_q()

    assert q_after[0] != q_before[0]
    assert arm.read_failures == 0


def test_close_parks_at_the_start_pose_then_disables_torque(tmp_path):
    """With no rest_q, close() moves back to where enable() found the arm, then turns torque off."""
    bus = FakeBus(mid_positions())
    arm = make_arm(tmp_path, bus)
    arm.enable()
    start = bus.position_writes[0]

    arm.write_q_cmd(arm.read_q() + 0.2)
    arm.close(park_seconds=0.1)

    assert bus.position_writes[-1] == start
    torque_offs = [w for w in bus.byte_writes if w[1] == ADDR_TORQUE_ENABLE and w[2] == 0]
    assert {w[0] for w in torque_offs} == set(JOINT_IDS + [GRIPPER_ID])


def test_close_disables_torque_on_error(tmp_path):
    """If parking fails (a serial error), close() still turns torque off on every servo."""
    bus = FakeBus(mid_positions())
    arm = make_arm(tmp_path, bus)
    arm.enable()
    bus.fail_position_writes = True

    with pytest.raises(RuntimeError):
        arm.close(park_seconds=0.1)

    torque_offs = [w for w in bus.byte_writes if w[1] == ADDR_TORQUE_ENABLE and w[2] == 0]
    assert {w[0] for w in torque_offs} == set(JOINT_IDS + [GRIPPER_ID])


class InstantServoBus(FakeBus):
    """A FakeBus whose servos reach every goal at once (positions = last goal written)."""


    def write_positions(self, raw: dict[int, int]) -> None:
        super().write_positions(raw)
        self.positions.update(raw)


def test_run_loop_drives_the_real_arm_toward_a_target(tmp_path):
    """run_loop on a RealArm (fake bus) moves the gripper toward a reachable target, and close()
    afterwards leaves torque off."""
    from so101ik.controllers import make_controller
    from so101ik.kinematics import HOME_Q, Kinematics, Target
    from so101ik.loop import run_loop

    kin = Kinematics()
    bus = InstantServoBus(mid_positions())
    arm = make_arm(tmp_path, bus)
    arm.enable()

    # Start from HOME_Q (as the first command, so the instant servos go there), target = a pose
    # a little away from it.
    arm.write_q_cmd(HOME_Q)
    goal_q = HOME_Q + np.array([0.2, 0.1, -0.1, 0.1, 0.0])
    target = Target(pos=kin.fk(goal_q)[0], pitch=0.0, roll=0.0, w_pitch=0.0, w_roll=0.0)
    start_error = np.linalg.norm(kin.fk(arm.read_q())[0] - target.pos)

    rows = run_loop(arm, make_controller("tuned", kin), lambda t: target, ticks=60)
    arm.close(park_seconds=0.1)

    assert len(rows) == 60
    assert np.linalg.norm(rows[-1]["err"][:3]) < 0.1 * start_error
    torque_offs = [w for w in bus.byte_writes if w[1] == ADDR_TORQUE_ENABLE and w[2] == 0]
    assert {w[0] for w in torque_offs} >= set(JOINT_IDS + [GRIPPER_ID])


def test_gripper_commands_the_ends_of_the_calibrated_range(tmp_path):
    """The gripper holds its start position until set_gripper; then open / closed send the
    calibrated max / min ticks with the next command."""
    bus = FakeBus(mid_positions())
    arm = make_arm(tmp_path, bus)
    arm.enable()
    start = bus.positions[6]
    q = arm.read_q()

    arm.write_q_cmd(q)
    assert bus.position_writes[-1][6] == start

    for is_open, ticks in ((True, 3046), (False, 1511)):
        arm.set_gripper(is_open)
        arm.write_q_cmd(q)
        assert bus.position_writes[-1][6] == ticks


def test_read_gripper_maps_ticks_to_the_sim_jaw_angle(tmp_path):
    """The calibrated min / max ticks read back as the sim's closed / open jaw angles."""
    bus = FakeBus(mid_positions())
    arm = make_arm(tmp_path, bus)
    low, high = GRIPPER_RANGE

    for ticks, angle in ((1511, low), (3046, high)):
        bus.positions[6] = ticks
        arm.read_q()
        assert arm.read_gripper() == pytest.approx(angle)


def test_calibration_mismatch_is_reported_per_servo(tmp_path):
    """Offsets stored in the servos (sign-magnitude, bit 11) are compared with the file's."""
    bus = FakeBus(mid_positions())
    stored = {entry["id"]: entry["homing_offset"] for entry in CALIBRATION.values()}

    def read_byte(servo_id: int, address: int) -> int:
        raw = abs(stored[servo_id]) | (0x800 if stored[servo_id] < 0 else 0)
        return raw & 0xFF if address == ADDR_HOMING_OFFSET else raw >> 8

    bus.read_byte = read_byte
    arm = make_arm(tmp_path, bus)
    assert arm.calibration_mismatches() == []  # shoulder_lift's is negative, so the sign works too

    stored[3] += 5
    assert len(arm.calibration_mismatches()) == 1 and "elbow_flex" in arm.calibration_mismatches()[0]


def test_telemetry_failures_give_nans_then_switch_it_off(tmp_path, capsys):
    """A failed read gives NaNs; after three in a row the bus isn't asked again, with one warning.
    One good read in between starts the count again."""
    bus = FakeBus(mid_positions())
    good = {key: np.ones(5) for key in TELEMETRY_KEYS}
    answers = [None, None, good, None, None, None]
    asked = []

    def read_telemetry():
        asked.append(1)
        return answers[len(asked) - 1]

    bus.read_telemetry = read_telemetry
    arm = make_arm(tmp_path, bus)
    readings = [arm.read_telemetry() for _ in range(10)]

    assert len(asked) == 6
    assert [bool(np.isnan(r["current"]).all()) for r in readings] == [True, True, False] + [True] * 7
    assert capsys.readouterr().out.count("WARNING") == 1


def test_bus_decodes_telemetry_registers():
    """Raw register bytes become amps, drive share, volts and degrees, with each field's sign bit."""
    from types import SimpleNamespace

    import scservo_sdk as scs

    # Registers 60..70: load -250 (bit 10 set), 12.1 V, 35 C, ..., current -100 counts (bit 15 set).
    load, current = 250 | 0x400, 100 | 0x8000
    block = [load & 0xFF, load >> 8, 121, 35, 0, 0, 0, 0, 0, current & 0xFF, current >> 8]

    reader = scs.GroupSyncRead(None, None, 60, 11)
    for servo_id in JOINT_IDS:
        reader.addParam(servo_id)
        reader.data_dict[servo_id] = block
    reader.txRxPacket = lambda: scs.COMM_SUCCESS
    bus = SimpleNamespace(_telemetry_reader=reader, _scs=scs)

    values = ScsBus.read_telemetry(bus)

    np.testing.assert_allclose(values["load"], -0.25)
    np.testing.assert_allclose(values["current"], -0.65)
    np.testing.assert_allclose(values["voltage"], 12.1)
    np.testing.assert_allclose(values["temperature"], 35)
