"""so101ik: Jacobian IK vs. a learned RL policy for the LeRobot SO-101 arm.

The package has two layers:

* **Runtime** (numpy only, runs on native Windows ARM): ``kinematics`` (forward kinematics and
  Jacobian), ``controllers`` (DLS and the exported policy), ``arm`` (real-arm driver),
  ``gamepad``, ``trajectories``.
* **Simulation / training** (needs the ``sim`` extra): ``sim`` (MuJoCo arm), ``env`` (Gymnasium
  environment for PPO).

Start reading at ``kinematics.py``.
"""

from pathlib import Path

#: Folder holding the vendored SO-101 MuJoCo model and its meshes.
ASSETS = Path(__file__).resolve().parent.parent / "assets" / "so101"

#: Full scene (floor + lights + robot). Use this for simulation.
SCENE_XML = ASSETS / "scene.xml"

#: The robot alone. Use this for kinematics.
ROBOT_XML = ASSETS / "so101_new_calib.xml"
