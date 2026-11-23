"""The control loop: read joints, ask the controller for a step, send the new command, repeat.

Every app (trace, teleop, evaluation) runs its controller through ``run_loop``, so the timing,
startup and logging behave the same way everywhere:

* The command starts at the measured joints, so the arm never jumps at startup.
* With a real-time arm (real robot, or a sim with a viewer), the loop sleeps to hold CONTROL_HZ.
  A headless sim runs as fast as the computer allows.
* After a stall or a pause it resumes its normal rate (it doesn't race to catch up).
* Ctrl-C stops the loop cleanly and returns what was logged so far. The caller still closes
  the arm, in a ``finally`` block.

Numpy only (runtime-safe).

Read next: ``apps/trace.py``.
"""

import time
from typing import Callable

import numpy as np

from so101ik.arm import CONTROL_HZ, Arm
from so101ik.controllers import Controller, apply_dq
from so101ik.kinematics import Target


def run_loop(
    arm: Arm,
    controller: Controller,
    target_fn: Callable[[float], Target],
    ticks: int,
    on_tick: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Run a controller on an arm for a number of ticks, following a (moving) target.

    Args:
        arm: The arm to drive.
        controller: The controller to use (it is reset first).
        target_fn: Target as a function of time since start, seconds.
        ticks: Number of control ticks to run (seconds * CONTROL_HZ).
        on_tick: Optional callback, called with each log row (e.g. to update a viewer).

    Returns:
        One dict per completed tick, with keys: ``t`` (s), ``target`` (Target), ``q`` measured
        joints after the tick (5,), ``q_cmd`` command sent (5,), ``x`` task pose after the tick
        (5,), ``err`` pose error after the tick (5,), ``step_us`` controller compute time (us).
    """
    kin = controller.kin
    controller.reset()
    q_cmd = arm.read_q()
    rows = []
    start = time.perf_counter()

    try:
        for tick in range(ticks):
            t = tick / CONTROL_HZ
            target = target_fn(t)
            q = arm.read_q()

            # Ask the controller for a step (and time how long it takes to think).
            compute_start = time.perf_counter()
            dq = controller.step(q, q_cmd, target)
            step_us = (time.perf_counter() - compute_start) * 1e6

            # Add it to the command and send it.
            q_cmd = apply_dq(q_cmd, dq, kin)
            arm.write_q_cmd(q_cmd)

            # Log what happened this tick.
            q_after = arm.read_q()
            row = {
                "t": t,
                "target": target,
                "q": q_after,
                "q_cmd": q_cmd.copy(),
                "x": kin.task(q_after),
                "err": kin.pose_error(q_after, target),
                "step_us": step_us,
            }
            rows.append(row)

            if on_tick is not None:
                on_tick(row)

            if arm.realtime:
                # Sleep until the next tick is due. If we fell behind by more than a tick (a
                # pause, a serial hiccup), restart the schedule from now instead of racing
                # through the missed ticks to catch up.
                delay = start + (tick + 1) / CONTROL_HZ - time.perf_counter()

                if delay > 0:
                    time.sleep(delay)
                elif delay < -1.0 / CONTROL_HZ:
                    start = time.perf_counter() - (tick + 1) / CONTROL_HZ
    except KeyboardInterrupt:
        print("\nstopped by Ctrl-C")

    return rows


def run_to_target(arm: Arm, controller: Controller, target: Target, ticks: int) -> dict:
    """Run a controller toward one fixed target (helper for tests and evaluation).

    Args:
        arm: The arm to drive.
        controller: The controller to use.
        target: The goal.
        ticks: Number of control ticks to run.

    Returns:
        Dict of arrays, one row per tick: ``"q"`` measured joints (T, 5), ``"q_cmd"`` commanded
        joints (T, 5), ``"err"`` pose error after the tick (T, 5).
    """
    rows = run_loop(arm, controller, lambda t: target, ticks)
    return {key: np.array([row[key] for row in rows]) for key in ("q", "q_cmd", "err")}


def run_trace(
    arm: Arm,
    controller: Controller,
    shape: Callable[[float], Target],
    period_s: float,
    laps: int,
    approach_s: float = 3.0,
    on_tick: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Trace a shape: an unscored approach to its start point, then ``laps`` scored laps.

    Args:
        arm: The arm to drive.
        controller: The controller to use.
        shape: Target as a function of time (see trajectories.py).
        period_s: Seconds per lap.
        laps: Number of laps to log.
        approach_s: Seconds allowed to reach the start point first (not logged).
        on_tick: Optional per-tick callback (e.g. to draw in the viewer).

    Returns:
        Log rows of the laps only (see run_loop), with t starting at 0.
    """
    start = shape(0.0)
    run_loop(arm, controller, lambda t: start, int(approach_s * CONTROL_HZ), on_tick)

    return run_loop(arm, controller, shape, int(laps * period_s * CONTROL_HZ), on_tick)

