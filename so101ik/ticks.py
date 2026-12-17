"""Save and load the time series of one run: what the arm did at every control tick.

The evaluations write one small .npz per run. In Python::

    from so101ik.ticks import load_ticks
    run = load_ticks("results/pairs_real_s1/ticks/leg_000_v31.npz")
    plt.plot(run["t"], run["q"])           # the five joint angles
    plt.plot(run["x"][:, 1], run["x"][:, 2])  # the gripper's path, seen from the front

Arrays (T = number of ticks, 30 per second):

* ``t``: time since the start, shape (T,), seconds.
* ``q``: measured joint angles, shape (T, 5), radians, in the usual joint order.
* ``q_cmd``: commanded joint angles, shape (T, 5), radians.
* ``x``: measured gripper pose ``[x, y, z, pitch, roll]``, shape (T, 5), metres and radians.
* ``target``: the goal pose, same layout as ``x``, shape (T, 5).
* ``weights``: how much the goal's pitch and roll matter, shape (T, 2), 0 to 1.
* ``err``: pose error, target minus measured, shape (T, 5) (roll goes the way the wrist can turn).

How hard the motors work, shape (T, 5) each (NaN where a reading failed):

* real arm: ``current`` (A), ``load`` (-1 to 1, the share of full voltage the servo applies),
  ``voltage`` (V) and ``temperature`` (deg C), as the servos report them.
* sim: ``torque`` (N m).

Numpy only (runtime-safe). Read next: ``so101ik/loop.py`` (where the rows come from).
"""

from pathlib import Path

import numpy as np

from so101ik.arm import CONTROL_HZ


def save_ticks(rows: list[dict], path: Path) -> None:
    """Write a run's log to a compressed .npz (see the module docstring for the arrays).

    Args:
        rows: The log from ``loop.run_loop`` or ``loop.run_trace``.
        path: The file to write.
    """
    targets = [row["target"] for row in rows]
    arrays = {key: [row[key] for row in rows] for key in ("t", "q", "q_cmd", "x", "err")}
    arrays["target"] = [[*target.pos, target.pitch, target.roll] for target in targets]
    arrays["weights"] = [[target.w_pitch, target.w_roll] for target in targets]

    # Motor readings, if the run logged them (Arm.read_telemetry).
    if "telemetry" in rows[0]:
        for key in rows[0]["telemetry"]:
            arrays[key] = [row["telemetry"][key] for row in rows]

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{key: np.array(a, dtype=np.float32) for key, a in arrays.items()})


def load_ticks(path: Path) -> dict[str, np.ndarray]:
    """Read a file written by save_ticks.

    Returns:
        Array name -> array (see the module docstring).
    """
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def effort(run: dict[str, np.ndarray]) -> tuple[float, str]:
    """Control effort of a run: current squared (real) or torque squared (sim), summed over time.

    The squares, added over the joints and integrated over the run, are the usual "control effort"
    cost, and proportional to how much the motors heat up. It includes holding the arm up. The real
    and the sim numbers have different units: compare controllers within one arm, not across arms.
    The servos' current readings have odd one-tick spikes, which squaring would blow up, so those are
    filtered out first.

    Args:
        run: The arrays of one run (load_ticks).

    Returns:
        ``(value, unit)``: in "A^2 s" or "N^2 m^2 s"; NaN if over a tenth of the ticks have no reading.
    """
    key, unit = ("torque", "N^2 m^2 s") if "torque" in run else ("current", "A^2 s")
    if key not in run:
        return float("nan"), unit

    values = run[key].astype(float)  # (T, 5)
    if np.mean(np.isnan(values).any(axis=1)) > 0.1:
        return float("nan"), unit

    if key == "current":
        values = without_spikes(values)
    per_tick = np.sum(values**2, axis=1)  # (T,)

    return float(np.nanmean(per_tick) * len(per_tick) / CONTROL_HZ), unit


def without_spikes(values: np.ndarray) -> np.ndarray:
    """Replace each reading by the median of itself and its two neighbours in time.

    That removes a spike of one tick and hardly changes anything slower.

    Args:
        values: Readings, shape (T, 5), any unit.

    Returns:
        Filtered readings, same shape and unit.
    """
    before = np.vstack([values[:1], values[:-1]])
    after = np.vstack([values[1:], values[-1:]])

    return np.median(np.stack([before, values, after]), axis=0)
