"""Step-response test: how fast does a joint follow a sudden change in its command?

The policies were trained in a sim where a 0.1 rad command step is about half done one control
tick (33 ms) later. In the sim they lose most of their accuracy if the arm answers even one tick
later than that (runs/analysis/review-2026-11-26/REVIEW.md, section 1). This module measures the
same thing on any ``Arm``, so the real arm can be compared with the sim:

1. ``step_plan`` builds the command sequence: a slow move to a test pose, then for each joint a
   few +step / -step jumps, each held long enough to settle.
2. ``run_plan`` sends it one tick at a time and logs every reading with timestamps.
3. ``step_metrics`` turns each jump into numbers: how far along the joint is 1, 2 and 3 ticks
   after the command, the time to 10%, 50% and 90% of the step, overshoot and steady error.

Numpy only (runs on native Windows with the real arm). The app is ``apps/step_response.py``.

Read next: ``apps/step_response.py``.
"""

import time
from dataclasses import dataclass

import numpy as np

from so101ik.arm import CONTROL_HZ, Arm

#: Duration of the slow move to the test pose, s. Longer = gentler.
MOVE_S = 3.0

#: Settling time before the first step and between joints, s.
SETTLE_S = 1.0

#: Fractions of the step whose crossing times are reported (time to 10%, 50%, 90%).
CROSSINGS = (0.1, 0.5, 0.9)

#: Control ticks after the command at which the progress is reported.
TICKS_AFTER = (1, 2, 3)

#: Last part of each hold averaged for the steady-state error, s.
STEADY_WINDOW_S = 0.3


@dataclass
class StepEvent:
    """One commanded jump.

    Attributes:
        tick: Index of the plan row whose command first contains the jump.
        joint: Joint index, 0..4 (kinematics.JOINT_NAMES order).
        step: Size of the jump, radians (signed).
        hold_ticks: Rows until the next jump or the end of the hold.
    """

    tick: int
    joint: int
    step: float
    hold_ticks: int


def step_plan(
    q_start: np.ndarray,
    q_test: np.ndarray,
    joints: list[int],
    step: float,
    repeats: int,
    hold_s: float,
    hz: float = CONTROL_HZ,
) -> tuple[np.ndarray, list[StepEvent]]:
    """The command for every tick, and where the jumps are.

    Args:
        q_start: Joint angles the arm starts at, shape (5,), radians.
        q_test: Pose the steps are made from, shape (5,), radians.
        joints: Joint indices to test, in order.
        step: Jump size, radians (each repeat jumps +step, then back).
        repeats: Up-and-back pairs per joint.
        hold_s: How long each jump is held, s.
        hz: Ticks per second.

    Returns:
        ``(commands, events)``: commands shape (n_ticks, 5), radians; events in time order.
    """
    rows = []

    # Slow straight line (in joint space) to the test pose, then settle.
    move_ticks = max(1, round(MOVE_S * hz))
    for k in range(1, move_ticks + 1):
        rows.append(q_start + (k / move_ticks) * (q_test - q_start))
    rows += [q_test.copy() for _ in range(round(SETTLE_S * hz))]

    # For each joint: +step, hold, back, hold; repeated; then settle before the next joint.
    events = []
    hold_ticks = round(hold_s * hz)
    for joint in joints:
        for _ in range(repeats):
            for offset, signed_step in ((step, step), (0.0, -step)):
                events.append(StepEvent(len(rows), joint, signed_step, hold_ticks))
                command = q_test.copy()
                command[joint] += offset
                rows += [command.copy() for _ in range(hold_ticks)]
        rows += [q_test.copy() for _ in range(round(SETTLE_S * hz))]

    return np.array(rows), events


def run_plan(arm: Arm, commands: np.ndarray, hz: float = CONTROL_HZ) -> dict[str, np.ndarray]:
    """Send one command per tick, reading the joints just before each write.

    The reading of row k is taken before command k is sent, so a jump written at row k first
    shows up in row k + 1. On a real-time arm the loop sleeps to hold ``hz`` and records real
    times; a headless sim advances one tick per write, so its times are k / hz.

    Args:
        arm: The arm (already enabled, if real).
        commands: Shape (n_ticks, 5), radians.
        hz: Ticks per second (a sim always steps 1 / CONTROL_HZ per write, so keep the default).

    Returns:
        Arrays, one row per tick: ``q`` (n, 5) radians; ``q_cmd`` (n, 5) radians, the commands
        (a copy); ``t_read`` (n,) s, the middle of the serial read; ``t_write`` (n,) s, when
        the write returned; ``read_ms`` (n,) the read time.
    """
    n = len(commands)
    log = {
        "q": np.zeros((n, 5)),
        "q_cmd": np.array(commands, dtype=float),
        "t_read": np.zeros(n),
        "t_write": np.zeros(n),
        "read_ms": np.zeros(n),
    }
    start = time.perf_counter()

    for k, command in enumerate(commands):
        before = time.perf_counter()
        log["q"][k] = arm.read_q()
        after = time.perf_counter()
        arm.write_q_cmd(command)
        written = time.perf_counter()

        if arm.realtime:
            log["t_read"][k] = (before + after) / 2 - start
            log["t_write"][k] = written - start
            log["read_ms"][k] = 1000 * (after - before)
            time.sleep(max(0.0, start + (k + 1) / hz - time.perf_counter()))
        else:
            log["t_read"][k] = k / hz
            log["t_write"][k] = k / hz

    return log


def step_metrics(log: dict[str, np.ndarray], event: StepEvent, hz: float = CONTROL_HZ) -> dict:
    """Numbers for one jump: progress after 1-3 ticks, crossing times, overshoot, steady error.

    "Progress" is the fraction of the way covered from the reading taken just before the
    command to the new command: 0 = not moved yet, 1 = arrived. (Measured against the distance
    actually left, because a joint often sits a little off its previous command.)

    Args:
        log: Output of run_plan.
        event: The jump.
        hz: Control rate the "ticks after" are counted in (CONTROL_HZ, as the policies run).

    Returns:
        Dict: ``after_<n>`` progress n ticks (n / CONTROL_HZ s) after the command, for n in
        TICKS_AFTER; ``t<pct>_ms`` time to that fraction of the step, ms, from the write, for
        CROSSINGS (NaN if never reached); ``overshoot_pct``; ``steady_gap_mrad``, how far
        short of the command the joint rests over the hold's last STEADY_WINDOW_S, milliradians
        (negative = past it).
    """
    first = event.tick + 1
    last = event.tick + event.hold_ticks + 1  # the reading just before the next jump included
    q0 = log["q"][event.tick, event.joint]
    goal = log["q_cmd"][event.tick, event.joint]
    direction = np.sign(event.step)

    # Time since the command, and progress, for every reading during the hold.
    elapsed = log["t_read"][first:last] - log["t_write"][event.tick]
    q_hold = log["q"][first:last, event.joint]
    progress = (q_hold - q0) / (goal - q0)

    metrics = {}
    for n in TICKS_AFTER:
        metrics[f"after_{n}"] = float(np.interp(n / CONTROL_HZ, elapsed, progress))
    for fraction in CROSSINGS:
        metrics[f"t{round(100 * fraction)}_ms"] = 1000 * crossing_time(elapsed, progress, fraction)

    steady = q_hold[elapsed >= elapsed[-1] - STEADY_WINDOW_S]
    metrics["overshoot_pct"] = 100 * max(0.0, float(progress.max()) - 1.0)
    metrics["steady_gap_mrad"] = 1000 * direction * (goal - float(steady.mean()))

    return metrics


def crossing_time(elapsed: np.ndarray, progress: np.ndarray, fraction: float) -> float:
    """First time the progress reaches ``fraction``, interpolated between readings.

    Args:
        elapsed: Time since the command for each reading, shape (n,), s.
        progress: Fraction of the step covered at each reading, shape (n,).
        fraction: The level to find, e.g. 0.5.

    Returns:
        Seconds after the command, or NaN if the level is never reached.
    """
    above = np.flatnonzero(progress >= fraction)
    if len(above) == 0:
        return float("nan")

    k = above[0]
    if k == 0:
        return float(elapsed[0])  # already there at the first reading: an upper bound

    # Straight line between the reading before and the one at/after the level.
    share = (fraction - progress[k - 1]) / (progress[k] - progress[k - 1])

    return float(elapsed[k - 1] + share * (elapsed[k] - elapsed[k - 1]))
