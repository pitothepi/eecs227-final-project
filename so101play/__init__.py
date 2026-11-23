"""so101play: an interactive browser "playground" for poking at controllers on the simulated arm.

Run it with ``uv run python apps/playground.py`` and open the printed URL. You pick a controller
(the DLS presets or any exported policy), then either drag a single target around or have the
arm trace a circle or square whose centre and plane you drag in the 3D scene.

This package is sim-side only: it uses MuJoCo (physics) and viser (the browser GUI). The
``so101ik`` runtime modules never import it.

The package has four small layers, each testable without a browser:

* ``poses``: gizmo pose <-> ``Target`` (pitch/roll convention of ``so101ik.kinematics``).
* ``shapes``: GUI trajectory settings -> target function and path points to draw.
* ``meshes``: triangle meshes of the arm, read from the MuJoCo model.
* ``session``: the running simulation (arm, commanded joints, controller, target).

``gui`` wires those to viser widgets. Start reading at ``session.py``.
"""

# Import so101ik first: it limits numpy's matrix library to one thread, which only works before
# numpy is loaded (see so101ik/__init__.py). Without it the playground used ~7 cores.
import so101ik  # noqa: E402, F401
