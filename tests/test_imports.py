"""The runtime must not pull in simulation/training libraries.

Native Windows on ARM has no MuJoCo wheel, so anything the real arm or teleop needs must import
with numpy alone. Each task adds its runtime modules to RUNTIME_MODULES.
"""

import subprocess
import sys

RUNTIME_MODULES = [
    "so101ik.kinematics", "so101ik.arm", "so101ik.controllers", "so101ik.trajectories", "so101ik.loop",
    "so101ik.obs",
]
HEAVY = ["mujoco", "torch", "gymnasium", "stable_baselines3", "viser", "so101play"]


def test_runtime_imports_are_light():
    """Importing every runtime module loads no sim, training or playground library (see HEAVY)."""
    code = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in RUNTIME_MODULES)
        + f"print(','.join(h for h in {HEAVY!r} if h in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"heavy modules imported: {out.stdout.strip()}"
