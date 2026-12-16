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

Numpy only (runtime-safe). Read next: ``so101ik/loop.py`` (where the rows come from).
"""

from pathlib import Path

import numpy as np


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

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{key: np.array(a, dtype=np.float32) for key, a in arrays.items()})


def load_ticks(path: Path) -> dict[str, np.ndarray]:
    """Read a file written by save_ticks.

    Returns:
        Array name -> array (see the module docstring).
    """
    with np.load(path) as data:
        return {key: data[key] for key in data.files}
