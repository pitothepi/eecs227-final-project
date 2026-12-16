"""The common interface every arm (simulated or real) implements, and the real-arm driver.

Controllers and apps only talk to an ``Arm``: read the joint angles, send a joint-position
command. That lets the same code drive the MuJoCo simulation (``sim.SimArm``) or the real robot
(``RealArm``, below) without changes.

``RealArm`` talks to the SO-101's Feetech STS3215 servos over USB serial. Servo positions are
"ticks" (0..4095 per turn); the conversion to the sim's joint angles is
``ticks_to_rad`` / ``rad_to_ticks``, using LeRobot's calibration file plus our own
``real_mapping.json`` (a sign and an offset per joint, found with ``apps/check_calibration.py``).
The serial library is imported only when a real bus is opened, so this module stays numpy-only.

Read next: ``sim.py`` (the simulated arm), ``apps/check_calibration.py`` (first real-arm run).
"""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

#: Control loop rate, Hz. Every controller produces one joint step per tick at this rate.
#: Higher = smoother tracking but more serial traffic on the real arm; lower = jerkier.
CONTROL_HZ = 30

#: LeRobot's names for the five arm joints, in our joint order (kinematics.JOINT_NAMES), and
#: their servo ids. The gripper (id 6) stays put until set_gripper().
LEROBOT_JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINT_IDS = [1, 2, 3, 4, 5]
GRIPPER_ID = 6
ALL_IDS = JOINT_IDS + [GRIPPER_ID]

#: The gripper jaw's (closed, open) angles in the sim, radians: the joint limits in the robot
#: XML. The real gripper's calibrated tick range is mapped onto the same two ends.
GRIPPER_RANGE = (-0.17453, 1.74533)

#: Ticks per radian. LeRobot's "degrees" mode divides by 4095 (the largest tick value), not
#: 4096; we match it so our angles agree with LeRobot's.
TICKS_PER_RAD = 4095 / (2 * math.pi)

#: Where LeRobot keeps the follower arm's calibration, and our sign/offset mapping.
DEFAULT_CALIBRATION = (Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"
                       / "robots" / "so_follower" / "my_awesome_follower_arm.json")
DEFAULT_MAPPING = Path(__file__).parent / "real_mapping.json"

#: Serial speed of the servo bus (LeRobot's default for these servos).
BAUDRATE = 1_000_000

#: STS3215 register addresses (Feetech memory table; the same values LeRobot used before it
#: moved to rustypot). apps/check_calibration.py reads some of them back as a check.
ADDR_P_COEFFICIENT = 21
ADDR_D_COEFFICIENT = 22
ADDR_I_COEFFICIENT = 23
ADDR_HOMING_OFFSET = 31  # two bytes, low byte first; bit 11 is the sign
ADDR_TORQUE_ENABLE = 40
ADDR_ACCELERATION = 41
ADDR_GOAL_POSITION = 42
ADDR_PRESENT_POSITION = 56
ADDR_PRESENT_LOAD = 60  # two bytes, 0.1% of full motor drive; bit 10 is the sign
ADDR_PRESENT_VOLTAGE = 62  # one byte, 0.1 V
ADDR_PRESENT_TEMPERATURE = 63  # one byte, degrees C
ADDR_PRESENT_CURRENT = 69  # two bytes, AMPS_PER_COUNT; bit 15 is the sign

#: Present_Current's unit, amperes per count (Feetech's STS3215 memory table).
AMPS_PER_COUNT = 0.0065

#: What read_telemetry returns on the real arm, one value per joint: motor current (A), motor drive
#: (-1 to 1, the share of full voltage the servo applies), supply voltage (V), temperature (deg C).
TELEMETRY_KEYS = ("current", "load", "voltage", "temperature")

#: Telemetry reads that may fail in a row before telemetry is switched off. Each failure makes the
#: loop wait ~35 ms, longer than a control tick, so a servo that never answers would spoil the
#: control. Higher = more patient, but more late ticks.
MAX_TELEMETRY_FAILURES = 3

#: Servo settings written at enable(), as LeRobot's SO-101 follower sets them, so the arm
#: behaves as it did under LeRobot. Higher P = stiffer and faster, but more overshoot and
#: buzzing; D damps it. ACCELERATION 254 = practically no acceleration ramp.
POSITION_P = 16
POSITION_I = 0
POSITION_D = 32
ACCELERATION = 254

#: How long close() takes to move the arm back to its rest pose before torque goes off, s.
#: Shorter = faster shutdown but a quicker (less gentle) move.
PARK_SECONDS = 3.0


class Arm(Protocol):
    """Anything that can report joint angles and accept joint-position commands.

    ``Protocol`` makes this an *interface* (like a Java interface): it lists the methods an arm
    must have, and classes that write ``class SimArm(Arm)`` promise to provide them. Nothing is
    inherited at runtime.

    Attributes:
        realtime: True if the control loop must sleep to hold CONTROL_HZ (real arm, or a sim with
            a viewer). False if the arm advances its own clock (headless sim runs flat out).
    """

    realtime: bool


    def read_q(self) -> np.ndarray:
        """Measured joint angles, shape (5,), radians, sim convention (see kinematics.JOINT_NAMES)."""
        ...


    def write_q_cmd(self, q_cmd: np.ndarray) -> None:
        """Send a joint-position command, shape (5,), radians. The servos move toward it."""
        ...


    def set_gripper(self, is_open: bool) -> None:
        """Ask for the gripper fully open (True) or closed. Sent with the next write_q_cmd."""
        ...


    def read_gripper(self) -> float:
        """Gripper jaw angle as of the last reading, radians, sim convention (GRIPPER_RANGE)."""
        ...


    def read_telemetry(self) -> dict[str, np.ndarray]:
        """How hard the motors are working: name -> one value per joint, shape (5,).

        The real arm gives TELEMETRY_KEYS; the sim gives "torque" (N m). For logging only.
        """
        ...


    def close(self) -> None:
        """Release resources (viewer window, serial port). Safe to call more than once."""
        ...


@dataclass
class Calibration:
    """The calibrated tick range of each arm servo (from LeRobot's calibration file).

    Attributes:
        range_min: Lowest allowed position per joint, shape (5,), ticks.
        range_max: Highest allowed position per joint, shape (5,), ticks.
        gripper_min: The gripper's closed position, ticks.
        gripper_max: The gripper's open position, ticks.
    """

    range_min: np.ndarray
    range_max: np.ndarray
    gripper_min: int
    gripper_max: int


def load_calibration(path: Path) -> Calibration:
    """Read LeRobot's calibration JSON for the five arm joints and the gripper.

    Args:
        path: The calibration file (one entry per servo: id, drive_mode, homing_offset,
            range_min, range_max). The homing offset is already stored in the servos, so their
            positions arrive calibrated; we only need the ranges.

    Returns:
        The tick ranges: the arm's in our joint order, then the gripper's.

    Raises:
        ValueError: If a servo id differs from JOINT_IDS, or a drive_mode isn't 0 (inverted
            servos aren't handled; use a sign of -1 in real_mapping.json instead).
    """
    data = json.loads(Path(path).read_text())

    for name, servo_id in zip(LEROBOT_JOINT_NAMES, JOINT_IDS):
        if data[name]["id"] != servo_id:
            raise ValueError(f"{name}: servo id {data[name]['id']}, expected {servo_id}")
        if data[name]["drive_mode"] != 0:
            raise ValueError(f"{name}: drive_mode {data[name]['drive_mode']} is not supported")

    range_min = np.array([data[name]["range_min"] for name in LEROBOT_JOINT_NAMES])
    range_max = np.array([data[name]["range_max"] for name in LEROBOT_JOINT_NAMES])

    gripper = data["gripper"]

    return Calibration(
        range_min=range_min,
        range_max=range_max,
        gripper_min=gripper["range_min"],
        gripper_max=gripper["range_max"],
    )


def load_mapping(path: Path) -> dict:
    """Read our real-to-sim joint mapping.

    Args:
        path: JSON with "sign" (5 values of +1 or -1), "offset" (5 values, radians) and
            "rest_q" (5 values, radians, sim convention; or null = park where the arm started).

    Returns:
        The mapping as a dict with the same keys.
    """
    return json.loads(Path(path).read_text())


def ticks_to_rad(raw: np.ndarray, cal: Calibration, mapping: dict) -> np.ndarray:
    """Servo positions to joint angles in the sim's convention.

    q = sign * (raw - mid) / TICKS_PER_RAD + offset, with mid the middle of the calibrated
    range (LeRobot's "degrees" mode, in radians), then our sign and offset.

    Args:
        raw: Servo positions, shape (5,), ticks.
        cal: Calibrated tick ranges.
        mapping: Our sign and offset per joint (see load_mapping).

    Returns:
        Joint angles, shape (5,), radians, sim convention.
    """
    mid = (cal.range_min + cal.range_max) / 2
    sign = np.asarray(mapping["sign"], dtype=float)
    offset = np.asarray(mapping["offset"], dtype=float)

    return sign * (np.asarray(raw, dtype=float) - mid) / TICKS_PER_RAD + offset


def rad_to_ticks(q: np.ndarray, cal: Calibration, mapping: dict) -> np.ndarray:
    """Joint angles to servo positions: the inverse of ticks_to_rad, clipped to the range.

    Args:
        q: Joint angles, shape (5,), radians, sim convention.
        cal: Calibrated tick ranges.
        mapping: Our sign and offset per joint (see load_mapping).

    Returns:
        Servo positions, shape (5,), integer ticks within [range_min, range_max].
    """
    mid = (cal.range_min + cal.range_max) / 2
    sign = np.asarray(mapping["sign"], dtype=float)
    offset = np.asarray(mapping["offset"], dtype=float)

    # sign is +1 or -1, so dividing by it is the same as multiplying.
    raw = sign * (np.asarray(q, dtype=float) - offset) * TICKS_PER_RAD + mid

    return np.clip(np.round(raw), cal.range_min, cal.range_max).astype(int)


def decode_sign_magnitude(value: int, sign_bit: int = 15) -> int:
    """Decode a Feetech sign-magnitude number: the top bit is the sign, the rest the size.

    Args:
        value: Raw register value (e.g. 0..65535 for a 2-byte register).
        sign_bit: Which bit holds the sign (15 for positions).

    Returns:
        The signed value.
    """
    magnitude = value & ((1 << sign_bit) - 1)

    if value & (1 << sign_bit):
        return -magnitude
    return magnitude


class ScsBus:
    """The real servo bus: Feetech's scservo_sdk over a serial port.

    Positions of all servos are read and written in one packet each (a "sync" read/write), which
    is much faster than one request per servo.
    """


    def __init__(self, port: str, baudrate: int = BAUDRATE):
        """Open the serial port.

        Args:
            port: e.g. "/dev/ttyACM0" (Linux) or "COM5" (Windows).
            baudrate: Serial speed, bits/s.

        Raises:
            ConnectionError: If the port can't be opened or set to the baud rate.
        """
        # Imported here so that `import so101ik.arm` never needs the serial libraries.
        import scservo_sdk as scs

        self._scs = scs
        self._port = scs.PortHandler(port)
        if not self._port.openPort():
            raise ConnectionError(f"can't open {port}")
        if not self._port.setBaudRate(baudrate):
            raise ConnectionError(f"can't set {port} to {baudrate} baud")

        # Protocol 0 = the STS series' byte order (low byte first).
        self._packet = scs.PacketHandler(0)
        self._reader = scs.GroupSyncRead(self._port, self._packet, ADDR_PRESENT_POSITION, 2)
        for servo_id in ALL_IDS:
            self._reader.addParam(servo_id)

        # Telemetry is a second, separate request, so it can't disturb the position reads.
        self._telemetry_reader = scs.GroupSyncRead(
            self._port, self._packet, ADDR_PRESENT_LOAD, ADDR_PRESENT_CURRENT + 2 - ADDR_PRESENT_LOAD)
        for servo_id in JOINT_IDS:
            self._telemetry_reader.addParam(servo_id)


    def read_positions(self, ids: list[int]) -> dict[int, int] | None:
        """Read Present_Position of the given servos (a subset of ALL_IDS).

        Args:
            ids: Servo ids.

        Returns:
            Servo id -> position (ticks), or None if any servo didn't answer.
        """
        if self._reader.txRxPacket() != self._scs.COMM_SUCCESS:
            return None

        positions = {}
        for servo_id in ids:
            if not self._reader.isAvailable(servo_id, ADDR_PRESENT_POSITION, 2):
                return None
            raw = self._reader.getData(servo_id, ADDR_PRESENT_POSITION, 2)
            positions[servo_id] = decode_sign_magnitude(raw)

        return positions


    def read_telemetry(self) -> dict[str, np.ndarray] | None:
        """Read load, voltage, temperature and current of the five arm joints in one request.

        Returns:
            One array per TELEMETRY_KEYS, shape (5,), or None if any servo didn't answer.
        """
        reader = self._telemetry_reader
        if reader.txRxPacket() != self._scs.COMM_SUCCESS:
            return None

        values = {key: np.zeros(5) for key in TELEMETRY_KEYS}
        for i, servo_id in enumerate(JOINT_IDS):
            if not reader.isAvailable(servo_id, ADDR_PRESENT_CURRENT, 2):
                return None

            load = reader.getData(servo_id, ADDR_PRESENT_LOAD, 2)
            current = reader.getData(servo_id, ADDR_PRESENT_CURRENT, 2)
            values["load"][i] = decode_sign_magnitude(load, sign_bit=10) / 1000
            values["current"][i] = decode_sign_magnitude(current, sign_bit=15) * AMPS_PER_COUNT
            values["voltage"][i] = reader.getData(servo_id, ADDR_PRESENT_VOLTAGE, 1) / 10
            values["temperature"][i] = reader.getData(servo_id, ADDR_PRESENT_TEMPERATURE, 1)

        return values


    def write_positions(self, raw: dict[int, int]) -> None:
        """Send Goal_Position to several servos in one packet.

        Args:
            raw: Servo id -> goal position, ticks (within the calibrated range).

        Raises:
            ConnectionError: If the packet couldn't be sent.
        """
        scs = self._scs
        writer = scs.GroupSyncWrite(self._port, self._packet, ADDR_GOAL_POSITION, 2)
        for servo_id, ticks in raw.items():
            writer.addParam(servo_id, [scs.SCS_LOBYTE(ticks), scs.SCS_HIBYTE(ticks)])

        if writer.txPacket() != scs.COMM_SUCCESS:
            raise ConnectionError("sync write of Goal_Position failed")


    def write_byte(self, servo_id: int, address: int, value: int) -> None:
        """Write a 1-byte register of one servo, retrying once.

        Raises:
            ConnectionError: If both attempts fail.
        """
        for _ in range(2):
            result, _error = self._packet.write1ByteTxRx(self._port, servo_id, address, value)
            if result == self._scs.COMM_SUCCESS:
                return

        raise ConnectionError(f"servo {servo_id}: writing register {address} failed")


    def read_byte(self, servo_id: int, address: int) -> int | None:
        """Read a 1-byte register of one servo (for checks), or None if it didn't answer."""
        value, result, _error = self._packet.read1ByteTxRx(self._port, servo_id, address)

        if result != self._scs.COMM_SUCCESS:
            return None
        return value


    def close(self) -> None:
        """Close the serial port."""
        self._port.closePort()


class RealArm(Arm):
    """The real SO-101 (Feetech STS3215 servos), behind the same interface as SimArm.

    Safety rules this class enforces:
      * It never moves before enable(), and enable() first commands exactly the positions it
        just read, so nothing jumps when torque comes on.
      * A failed read is retried once; if it fails again, the last good reading is returned
        (and counted in ``read_failures``) instead of crashing the loop with torque on.
      * close() moves the arm back to its rest pose, then turns torque off on every servo, even
        if the move fails.
    """

    realtime = True


    def __init__(self, port: str, calib_path: Path = DEFAULT_CALIBRATION,
                 mapping_path: Path = DEFAULT_MAPPING, bus=None):
        """Connect to the arm. Torque stays as it is until enable().

        Args:
            port: Serial port, e.g. "/dev/ttyACM0" or "COM5".
            calib_path: LeRobot's calibration file for this arm.
            mapping_path: Our sign/offset mapping (real_mapping.json).
            bus: Anything with ScsBus's methods; None opens a real ScsBus on ``port``. Tests
                pass a fake.
        """
        self.cal = load_calibration(calib_path)
        self._calib_path = Path(calib_path)
        self.mapping = load_mapping(mapping_path)
        self._bus = bus if bus is not None else ScsBus(port)

        self.read_failures = 0
        self._telemetry_failures = 0  # in a row; at MAX_TELEMETRY_FAILURES telemetry stays off
        self._last_raw: dict[int, int] | None = None
        self._enabled = False
        self._closed = False
        self._start_q: np.ndarray | None = None
        self._gripper_raw = 0
        self._last_q_cmd: np.ndarray | None = None


    def calibration_mismatches(self) -> list[str]:
        """Compare the zero offsets stored in the servos with the calibration file's.

        Calibrating writes a homing offset into each servo and the same number into the file. If
        they differ, the file is from another calibration, and every joint angle is off.

        Returns:
            One line of text per servo that disagrees or doesn't answer; empty if all match.
        """
        problems = []

        for name, entry in json.loads(self._calib_path.read_text()).items():
            low = self._bus.read_byte(entry["id"], ADDR_HOMING_OFFSET)
            high = self._bus.read_byte(entry["id"], ADDR_HOMING_OFFSET + 1)
            if low is None or high is None:
                problems.append(f"{name}: no answer")
                continue

            stored = decode_sign_magnitude(low + 256 * high, sign_bit=11)
            if stored != entry["homing_offset"]:
                problems.append(f"{name}: servo has offset {stored}, file says {entry['homing_offset']}")

        return problems


    def read_q(self) -> np.ndarray:
        """Measured joint angles, shape (5,), radians, sim convention."""
        raw = self._read_raw()
        joint_raw = np.array([raw[servo_id] for servo_id in JOINT_IDS])

        return ticks_to_rad(joint_raw, self.cal, self.mapping)


    def write_q_cmd(self, q_cmd: np.ndarray) -> None:
        """Command joint positions, shape (5,), radians (clipped to the calibrated range).

        Raises:
            RuntimeError: If called before enable().
        """
        if not self._enabled:
            raise RuntimeError("enable() the arm before commanding it")

        ticks = rad_to_ticks(q_cmd, self.cal, self.mapping)
        raw = {servo_id: int(t) for servo_id, t in zip(JOINT_IDS, ticks)}
        raw[GRIPPER_ID] = self._gripper_raw
        self._bus.write_positions(raw)

        self._last_q_cmd = np.array(q_cmd, dtype=float)


    def read_telemetry(self) -> dict[str, np.ndarray]:
        """Current, load, voltage and temperature per joint (see TELEMETRY_KEYS), for logging.

        Takes about 2 ms. Never raises and never touches the position readings: a failed read gives
        NaNs, and after MAX_TELEMETRY_FAILURES in a row it stops asking for the rest of the session.

        Returns:
            One array per TELEMETRY_KEYS, shape (5,).
        """
        missing = {key: np.full(5, np.nan) for key in TELEMETRY_KEYS}
        if self._telemetry_failures >= MAX_TELEMETRY_FAILURES:
            return missing

        values = self._bus.read_telemetry()
        if values is not None:
            self._telemetry_failures = 0
            return values

        self._telemetry_failures += 1
        if self._telemetry_failures == MAX_TELEMETRY_FAILURES:
            print("\nWARNING: the servos don't answer telemetry reads: no current or load from here on")
        return missing


    def set_gripper(self, is_open: bool) -> None:
        """Ask for the gripper fully open or closed (the ends of its calibrated range).

        Nothing is sent until the next write_q_cmd. Closing on an object leaves the servo
        pushing against it: don't leave it clamped for long.

        Args:
            is_open: True for open, False for closed.
        """
        self._gripper_raw = self.cal.gripper_max if is_open else self.cal.gripper_min


    def read_gripper(self) -> float:
        """Jaw angle from the last reading (no extra serial read), radians, sim convention."""
        raw = (self._last_raw or self._read_raw())[GRIPPER_ID]
        fraction = (raw - self.cal.gripper_min) / (self.cal.gripper_max - self.cal.gripper_min)
        closed, opened = GRIPPER_RANGE

        return closed + fraction * (opened - closed)


    def enable(self) -> None:
        """Set the servo gains, command the current pose, then turn torque on (no jump)."""
        bus = self._bus

        # Gains and acceleration as LeRobot sets them, written with torque off.
        for servo_id in ALL_IDS:
            bus.write_byte(servo_id, ADDR_TORQUE_ENABLE, 0)
            bus.write_byte(servo_id, ADDR_P_COEFFICIENT, POSITION_P)
            bus.write_byte(servo_id, ADDR_I_COEFFICIENT, POSITION_I)
            bus.write_byte(servo_id, ADDR_D_COEFFICIENT, POSITION_D)
            bus.write_byte(servo_id, ADDR_ACCELERATION, ACCELERATION)

        # The goal is the measured position *before* torque comes on, so the servos hold still.
        raw = self._read_raw()
        bus.write_positions({servo_id: raw[servo_id] for servo_id in ALL_IDS})
        self._gripper_raw = raw[GRIPPER_ID]

        for servo_id in ALL_IDS:
            bus.write_byte(servo_id, ADDR_TORQUE_ENABLE, 1)

        self._enabled = True
        self._start_q = self.read_q()
        self._last_q_cmd = self._start_q.copy()


    def park(self, seconds: float = PARK_SECONDS) -> None:
        """Move in a straight line (in joint space) from the last command to the rest pose.

        The rest pose is ``rest_q`` from real_mapping.json, or, if that is null, the pose
        enable() found the arm in.

        Args:
            seconds: Duration of the move, s.
        """
        rest_q = self.mapping.get("rest_q")
        goal = np.asarray(rest_q, dtype=float) if rest_q is not None else self._start_q
        start = self._last_q_cmd

        ticks = max(1, round(seconds * CONTROL_HZ))
        for k in range(1, ticks + 1):
            fraction = k / ticks
            self.write_q_cmd(start + fraction * (goal - start))
            time.sleep(1.0 / CONTROL_HZ)


    def close(self, park_seconds: float = PARK_SECONDS) -> None:
        """Park (if enabled), turn torque off on every servo, close the port. Safe to repeat.

        Args:
            park_seconds: Duration of the parking move, s.

        Raises:
            Whatever the parking move raised, but only after torque is off.
        """
        if self._closed:
            return
        self._closed = True

        try:
            if self._enabled:
                self.park(park_seconds)
        finally:
            try:
                self._torque_off()
            finally:
                self._bus.close()


    def _read_raw(self) -> dict[int, int]:
        """Read all six servos, retrying once; fall back to the last good reading.

        Raises:
            ConnectionError: If there has never been a good reading.
        """
        for _ in range(2):
            raw = self._bus.read_positions(ALL_IDS)
            if raw is not None:
                self._last_raw = raw
                return raw

        if self._last_raw is None:
            raise ConnectionError("no answer from the servos")

        self.read_failures += 1
        return self._last_raw


    def _torque_off(self) -> None:
        """Turn torque off on every servo, trying all of them even if some writes fail."""
        errors = []

        for servo_id in ALL_IDS:
            try:
                self._bus.write_byte(servo_id, ADDR_TORQUE_ENABLE, 0)
            except ConnectionError as error:
                errors.append(error)

        self._enabled = False
        if errors:
            raise errors[0]
