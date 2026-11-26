"""First run on the real arm: check the joint mapping and measure the serial timing, torque OFF.

Usage (WSL, after attaching the USB adapter with usbipd)::

    uv run python apps/check_calibration.py --port /dev/ttyACM0
    uv run python apps/check_calibration.py --port /dev/ttyACM0 --no-viewer --seconds 30

What it does, in order:
  1. Reads a few servo registers back (gains, mode, torque) and flags values that differ from
     what we expect. This checks our register addresses before anything is ever written.
  2. Makes sure torque is off (asks you to support the arm first if it was on).
  3. Reads the arm CONTROL_HZ times a second and shows the same pose on the simulated arm
     (a "mirror": no physics, the sim just copies the angles). Move each joint by hand and
     check the sim follows in the same direction and by the same amount; fix "sign" and
     "offset" in so101ik/real_mapping.json until it does. It prints the angles once a second.
  4. At the end (Ctrl-C or --seconds), prints the read time and the time between readings
     (mean / p95 / max), and how often a read failed. That decides CONTROL_HZ.

It never writes a goal position (on Feetech servos that can switch torque back on).

Read next: ``so101ik/arm.py`` (RealArm, the driver used once the mapping is right).
"""

import argparse
import time
from pathlib import Path

import so101ik  # noqa: F401  (first: sets one BLAS thread before numpy loads)

import numpy as np

from so101ik.arm import (ADDR_D_COEFFICIENT, ADDR_I_COEFFICIENT, ADDR_P_COEFFICIENT,
                         ADDR_TORQUE_ENABLE, ALL_IDS, CONTROL_HZ, DEFAULT_CALIBRATION,
                         DEFAULT_MAPPING, JOINT_IDS, POSITION_D, POSITION_I, POSITION_P, ScsBus,
                         load_calibration, load_mapping, ticks_to_rad)
from so101ik.kinematics import JOINT_NAMES

#: Registers read back in step 1: name -> (address, expected value or None = just show it).
#: Return delay 0 (fast replies) and operating mode 0 (position) are what LeRobot configures.
CHECK_REGISTERS = {
    "P": (ADDR_P_COEFFICIENT, POSITION_P),
    "I": (ADDR_I_COEFFICIENT, POSITION_I),
    "D": (ADDR_D_COEFFICIENT, POSITION_D),
    "return_delay": (7, 0),
    "mode": (33, 0),
    "torque": (ADDR_TORQUE_ENABLE, None),
    "lock": (55, None),
}

#: How often the angles are printed, s.
PRINT_EVERY_S = 1.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", required=True, help='e.g. "/dev/ttyACM0" or "COM5"')
    p.add_argument("--calib", type=Path, default=DEFAULT_CALIBRATION,
                   help="LeRobot calibration file of this arm")
    p.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING,
                   help="our sign/offset mapping (so101ik/real_mapping.json)")
    p.add_argument("--seconds", type=float, default=None, help="stop after this long (default: Ctrl-C)")
    p.add_argument("--no-viewer", action="store_true", help="no sim mirror (timing only)")

    return p.parse_args()


def check_registers(bus: ScsBus) -> bool:
    """Print the CHECK_REGISTERS of every servo, flagging unexpected values.

    Args:
        bus: The open servo bus.

    Returns:
        True if torque is on for any servo.
    """
    print("servo  " + "  ".join(f"{name:>12s}" for name in CHECK_REGISTERS))
    torque_on = False

    for servo_id in ALL_IDS:
        cells = []
        for name, (address, expected) in CHECK_REGISTERS.items():
            value = bus.read_byte(servo_id, address)
            flag = "" if expected is None or value == expected else f" (want {expected})"
            cells.append(f"{str(value) + flag:>12s}")
            if name == "torque" and value:
                torque_on = True
        print(f"{servo_id:5d}  " + "  ".join(cells))

    return torque_on


def ensure_torque_off(bus: ScsBus, torque_on: bool) -> None:
    """Turn torque off on every servo; if it was on, wait for the user to support the arm."""
    if torque_on:
        input("Torque is ON: the arm will go limp. Support it, then press Enter... ")

    for servo_id in ALL_IDS:
        bus.write_byte(servo_id, ADDR_TORQUE_ENABLE, 0)


def stats_ms(samples: list[float]) -> str:
    """'mean / p95 / max' of durations given in seconds, as milliseconds."""
    if not samples:
        return "no samples"

    ms = 1000 * np.asarray(samples)

    return f"{ms.mean():.2f} / {np.percentile(ms, 95):.2f} / {ms.max():.2f} ms"


def mirror_loop(bus: ScsBus, cal, mapping: dict, sim, seconds: float | None) -> dict:
    """Read the arm at CONTROL_HZ, mirror it in the sim, print angles; return timing samples.

    Args:
        bus: The open servo bus (torque off).
        cal: Calibration (arm.load_calibration).
        mapping: Our sign/offset mapping.
        sim: A SimArm with a viewer, or None.
        seconds: Stop after this long, or None to run until Ctrl-C.

    Returns:
        {"read": [s], "interval": [s], "failures": int, "repeats": int, "reads": int}.
    """
    log = {"read": [], "interval": [], "failures": 0, "repeats": 0, "reads": 0}
    period = 1.0 / CONTROL_HZ
    start = time.perf_counter()
    next_tick, last_ok, last_raw, last_print = start, None, None, start

    try:
        while seconds is None or time.perf_counter() - start < seconds:
            # One reading, timed.
            t0 = time.perf_counter()
            raw = bus.read_positions(ALL_IDS)
            log["read"].append(time.perf_counter() - t0)
            log["reads"] += 1

            if raw is None:
                log["failures"] += 1
            else:
                # Spacing between good readings, and identical readings in a row.
                if last_ok is not None:
                    log["interval"].append(t0 - last_ok)
                log["repeats"] += raw == last_raw
                last_ok, last_raw = t0, raw

                q = ticks_to_rad(np.array([raw[i] for i in JOINT_IDS]), cal, mapping)
                if sim is not None:
                    sim.reset(q)
                if t0 - last_print >= PRINT_EVERY_S:
                    print("  ".join(f"{name} {np.degrees(a):+7.1f}" for name, a in zip(JOINT_NAMES, q)))
                    last_print = t0

            # Hold the rate.
            next_tick += period
            time.sleep(max(0.0, next_tick - time.perf_counter()))
    except KeyboardInterrupt:
        pass

    return log


def print_summary(log: dict) -> None:
    """Print the timing numbers that decide CONTROL_HZ (plan, revision R4)."""
    print(f"\nreads {log['reads']}, failed {log['failures']}, identical to the previous {log['repeats']}"
          " (normal while the arm is still)")
    print(f"read time      (mean / p95 / max): {stats_ms(log['read'])}")
    print(f"read interval  (mean / p95 / max): {stats_ms(log['interval'])}"
          f"  (target {1000 / CONTROL_HZ:.1f} ms)")


def main() -> None:
    args = parse_args()
    cal = load_calibration(args.calib)
    mapping = load_mapping(args.mapping)
    bus = ScsBus(args.port)
    sim = None

    try:
        torque_on = check_registers(bus)
        ensure_torque_off(bus, torque_on)

        if not args.no_viewer:
            from so101ik.sim import SimArm  # needs MuJoCo (WSL), so only imported here

            sim = SimArm(viewer=True)

        print("\nMove each joint by hand; the sim should follow. Ctrl-C to stop.\n")
        log = mirror_loop(bus, cal, mapping, sim, args.seconds)
        print_summary(log)
    finally:
        if sim is not None:
            sim.close()
        bus.close()


if __name__ == "__main__":
    main()
