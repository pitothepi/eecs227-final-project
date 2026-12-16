"""The runtime must not pull in simulation/training libraries.

Native Windows on ARM has no MuJoCo wheel, so anything the real arm or teleop needs must import
with numpy alone. Each task adds its runtime modules to RUNTIME_MODULES.
"""

import os
import subprocess
import sys

RUNTIME_MODULES = [
    "so101ik.kinematics", "so101ik.arm", "so101ik.controllers", "so101ik.trajectories", "so101ik.loop",
    "so101ik.obs", "so101ik.gamepad", "so101ik.step_response", "so101ik.benchmark", "so101ik.actuator",
    "so101ik.pairs", "so101ik.keys", "so101ik.operator_session", "so101ik.ticks",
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


def run_python(code: str, **env_overrides: str) -> str:
    """Run code in a fresh interpreter (OPENBLAS_NUM_THREADS unset unless given); return stdout."""
    env = {key: value for key, value in os.environ.items() if key != "OPENBLAS_NUM_THREADS"}
    env.update(env_overrides)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env=env)

    return out.stdout.strip()


def test_so101ik_asks_for_one_blas_thread():
    """Importing so101ik sets OPENBLAS_NUM_THREADS=1, unless the user already chose a value."""
    code = "import os, so101ik; print(os.environ['OPENBLAS_NUM_THREADS'])"

    assert run_python(code) == "1"
    assert run_python(code, OPENBLAS_NUM_THREADS="3") == "3"


def test_so101play_sets_it_before_numpy_loads():
    """Importing so101play sets the variable before numpy (and so OpenBLAS) is loaded."""
    code = ("import os, sys, so101play; "
            "print('numpy' in sys.modules, os.environ['OPENBLAS_NUM_THREADS'])")

    assert run_python(code) == "False 1"


def test_playground_real_session_needs_no_mujoco():
    """With mujoco blocked, so101play.session imports and a Session drives a stub real arm."""
    code = (
        "import sys\n"
        "sys.modules['mujoco'] = None\n"
        "from pathlib import Path\n"
        "from so101ik.kinematics import HOME_Q\n"
        "from so101play.session import Session\n"
        "class StubArm:\n"
        "    realtime = True\n"
        "    read_failures = 0\n"
        "    def read_q(self): return HOME_Q.copy()\n"
        "    def write_q_cmd(self, q_cmd): pass\n"
        "    def read_gripper(self): return 0.0\n"
        "session = Session(Path('policies'), real_arm=StubArm())\n"
        "session.tick()\n"
        "print('ok', session.sim_available)\n"
    )

    assert run_python(code) == "ok False"  # and it knows sim arms can't be added


def test_playground_gui_real_mode_needs_no_mujoco():
    """With mujoco blocked, a PlaygroundGui on a stub real arm starts on a free port, draws, and stops."""
    code = (
        "import sys\n"
        "sys.modules['mujoco'] = None\n"
        "from pathlib import Path\n"
        "from so101ik.kinematics import HOME_Q\n"
        "from so101play.gui import PlaygroundGui\n"
        "from so101play.session import Session\n"
        "class StubArm:\n"
        "    realtime = True\n"
        "    read_failures = 0\n"
        "    def read_q(self): return HOME_Q.copy()\n"
        "    def write_q_cmd(self, q_cmd): pass\n"
        "    def read_gripper(self): return 0.0\n"
        "session = Session(Path('policies'), real_arm=StubArm())\n"
        "gui = PlaygroundGui(session, host='127.0.0.1', port=0)\n"
        "assert not gui.add_arm_button.visible\n"
        "session.set_paused(False)\n"
        "session.tick()\n"
        "gui.draw()\n"
        "gui.stop()\n"
        "print('ok')\n"
    )

    # viser prints its own banner and a "server stopped" line; "ok" comes last.
    assert run_python(code).splitlines()[-1] == "ok"
