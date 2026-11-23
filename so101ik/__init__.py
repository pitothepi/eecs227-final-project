"""so101ik: Jacobian IK vs. a learned RL policy for the LeRobot SO-101 arm.

The package has two layers:

* **Runtime** (numpy only, runs on native Windows ARM): ``kinematics`` (forward kinematics and
  Jacobian), ``controllers`` (DLS and the exported policy), ``arm`` (real-arm driver),
  ``gamepad``, ``trajectories``.
* **Simulation / training** (needs the ``sim`` extra): ``sim`` (MuJoCo arm), ``env`` (Gymnasium
  environment for PPO).

Start reading at ``kinematics.py``.
"""

import os
from pathlib import Path

# One thread for numpy's matrix library (OpenBLAS). By default it keeps a pool of one worker
# thread per core, and idle workers spin (busy-wait) for new work rather than sleep. Our policy
# network is tiny (microseconds per step) and runs every 33 ms, so the workers never get to
# sleep: one arm in the playground burned ~7 cores (706%) for work that needs 3% of one.
# OpenBLAS reads this once when numpy is first imported, so it only helps if this package is
# imported before numpy. setdefault: a value you set yourself wins.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

#: Folder holding the vendored SO-101 MuJoCo model and its meshes.
ASSETS = Path(__file__).resolve().parent.parent / "assets" / "so101"

#: Full scene (floor + lights + robot). Use this for simulation.
SCENE_XML = ASSETS / "scene.xml"

#: The robot alone. Use this for kinematics.
ROBOT_XML = ASSETS / "so101_new_calib.xml"
