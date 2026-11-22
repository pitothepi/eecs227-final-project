"""MuJoCo simulation of the SO-101, behind the same ``Arm`` interface as the real robot.

Each ``write_q_cmd`` call sets the position-servo targets and advances the physics by one control
tick (1 / CONTROL_HZ seconds). The servo model (stiffness, damping, torque limits of the STS3215)
comes unchanged from the vendored MJCF, so commanded and measured joints differ a little under
gravity and during motion, just like on the real arm.

Needs the ``sim`` extra (MuJoCo). Linux / WSL2 only.

Read next: ``controllers.py``.
"""

import mujoco
import numpy as np

from so101ik import SCENE_XML
from so101ik.arm import CONTROL_HZ, Arm
from so101ik.kinematics import SITE_NAME, Kinematics, Target

#: Physics steps per control tick. More = more accurate contacts, slower simulation.
SUBSTEPS = 16

#: Radius of the target marker drawn in the viewer, metres.
MARKER_RADIUS = 0.01

#: Length of the target's approach-direction arrow in the viewer, metres.
ARROW_LENGTH = 0.06


class SimArm(Arm):
    """The SO-101 in MuJoCo.

    Attributes:
        model: The MuJoCo model (scene with floor).
        data: The MuJoCo simulation state.
        kin: Numpy kinematics of the same robot.
        realtime: True when a viewer is open, so the control loop runs at human speed.
    """

    def __init__(self, viewer: bool = False):
        """Load the scene and optionally open the interactive viewer.

        Args:
            viewer: Open MuJoCo's passive viewer window (needs a display; WSLg works).
        """
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.model.opt.timestep = 1.0 / (CONTROL_HZ * SUBSTEPS)
        self.data = mujoco.MjData(self.model)
        self.kin = Kinematics()
        self._site_id = self.model.site(SITE_NAME).id
        self._base_body = self.model.body("base").id
        self.realtime = viewer
        self._viewer = None
        if viewer:
            from mujoco import viewer as mj_viewer  # imported lazily: only needed with a display

            self._viewer = mj_viewer.launch_passive(self.model, self.data)
        self.reset(np.zeros(5))

    def reset(self, q: np.ndarray) -> None:
        """Teleport the arm to joint angles q, at rest, with the servos commanded to hold there.

        Args:
            q: Joint angles, shape (5,), radians.
        """
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[:5] = q
        self.data.ctrl[:] = 0.0
        self.data.ctrl[:5] = q
        mujoco.mj_forward(self.model, self.data)
        self._sync_viewer()

    def read_q(self) -> np.ndarray:
        """Measured joint angles, shape (5,), radians."""
        return self.data.qpos[:5].copy()

    def write_q_cmd(self, q_cmd: np.ndarray) -> None:
        """Command joint positions and advance the simulation by one control tick.

        Args:
            q_cmd: Commanded joint angles, shape (5,), radians. The gripper is held at 0.
        """
        self.data.ctrl[:5] = q_cmd
        self.data.ctrl[5] = 0.0
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        self._sync_viewer()

    def site_pos(self) -> np.ndarray:
        """Gripper site position according to MuJoCo, shape (3,), metres (for checks/tests)."""
        return self.data.site_xpos[self._site_id].copy()

    def in_collision(self) -> bool:
        """True if any part of the arm touches itself or the floor (base-on-floor is ignored)."""
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            bodies = {self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2]}
            if bodies != {0, self._base_body}:  # body 0 is the world (floor)
                return True
        return False

    def set_target_marker(self, target: Target) -> None:
        """Draw the target in the viewer: a sphere, plus an arrow for pitch if it's weighted.

        Does nothing without a viewer.

        Args:
            target: The goal to draw.
        """
        if self._viewer is None:
            return
        scene = self._viewer.user_scn
        scene.ngeom = 0
        mujoco.mjv_initGeom(
            scene.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([MARKER_RADIUS, 0, 0]),
            np.asarray(target.pos, dtype=float), np.eye(3).flatten(), np.array([1, 0.3, 0.3, 0.6]),
        )
        scene.ngeom = 1
        if target.w_pitch > 0:
            heading = np.arctan2(target.pos[1], target.pos[0])  # approximate arm heading
            direction = np.array([
                np.cos(target.pitch) * np.cos(heading),
                np.cos(target.pitch) * np.sin(heading),
                np.sin(target.pitch),
            ])
            mujoco.mjv_connector(
                scene.geoms[1], mujoco.mjtGeom.mjGEOM_ARROW, 0.004,
                np.asarray(target.pos, dtype=float), target.pos + ARROW_LENGTH * direction,
            )
            scene.geoms[1].rgba[:] = [1, 0.6, 0.2, 0.8]
            scene.ngeom = 2

    def _sync_viewer(self) -> None:
        """Push the latest state to the viewer window, if one is open."""
        if self._viewer is not None:
            self._viewer.sync()

    def close(self) -> None:
        """Close the viewer window, if any."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
