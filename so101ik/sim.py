"""MuJoCo simulation of the SO-101, behind the same ``Arm`` interface as the real robot.

Each ``write_q_cmd`` call sets the position-servo targets and advances the physics by one control
tick (1 / CONTROL_HZ seconds). The servo model (stiffness, damping, torque limits of the STS3215)
comes unchanged from the vendored MJCF, so commanded and measured joints differ a little under
gravity and during motion, just like on the real arm.

Needs the ``sim`` extra (MuJoCo). Linux / WSL2 only.

Read next: ``controllers.py``.
"""

import time
from functools import cache

import mujoco
import numpy as np

from so101ik import SCENE_XML
from so101ik.arm import CONTROL_HZ, GRIPPER_RANGE, Arm
from so101ik.kinematics import HOME_Q, SITE_NAME, Kinematics, Target

#: Physics steps per control tick. More = more accurate contacts, slower simulation.
SUBSTEPS = 16

#: Radius of the target marker drawn in the viewer, metres.
MARKER_RADIUS = 0.01

#: Length of the target's approach-direction arrow in the viewer, metres.
ARROW_LENGTH = 0.06

#: Viewer keys (GLFW key codes). Space pauses/resumes the control loop; while paused, the right
#: arrow lets one control tick through. (The viewer's own Pause button doesn't help here: our
#: code steps the physics, not the viewer.)
KEY_SPACE = 32
KEY_RIGHT = 262


@cache
def shared_model() -> mujoco.MjModel:
    """The SO-101 scene model, loaded once per process and shared by every SimArm.

    The model holds the robot's geometry, including detailed meshes (~100 MB). It never changes
    while simulating; only ``MjData`` (the state: joint angles, velocities, contacts) does. So
    every arm can share one model and keep its own small MjData. Loading a copy per arm is what
    used to run WSL out of memory with many parallel environments.

    Returns:
        The model, with its timestep set so SUBSTEPS physics steps make one control tick.
    """
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    model.opt.timestep = 1.0 / (CONTROL_HZ * SUBSTEPS)

    return model


class SimArm(Arm):
    """The SO-101 in MuJoCo.

    Attributes:
        model: The MuJoCo model (scene with floor).
        data: The MuJoCo simulation state.
        kin: Numpy kinematics of the same robot.
        realtime: True when a viewer is open, so the control loop runs at human speed.
    """

    def __init__(self, viewer: bool = False, q0: np.ndarray = HOME_Q):
        """Load the scene, put the arm at q0, and optionally open the interactive viewer.

        Args:
            viewer: Open MuJoCo's passive viewer window (needs a display; WSLg works).
            q0: Starting joint angles, shape (5,), radians. Set before the viewer opens, so the
                window never shows a teleport.
        """
        # The physics model (shared, read-only) and this arm's own simulation state.
        self.model = shared_model()
        self.data = mujoco.MjData(self.model)
        self.kin = Kinematics()
        self._site_id = self.model.site(SITE_NAME).id
        self._base_body = self.model.body("base").id

        # Viewer and pause state.
        self.realtime = viewer
        self.paused = False
        self._steps_allowed = 0  # ticks the right arrow has released while paused
        self._viewer = None

        self.reset(q0)

        if viewer:
            from mujoco import viewer as mj_viewer  # imported lazily: only needed with a display

            self._viewer = mj_viewer.launch_passive(
                self.model, self.data, key_callback=self.handle_key
            )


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
        self._gripper_ctrl = 0.0

        mujoco.mj_forward(self.model, self.data)
        self._sync_viewer()


    def read_q(self) -> np.ndarray:
        """Measured joint angles, shape (5,), radians."""
        return self.data.qpos[:5].copy()


    def write_q_cmd(self, q_cmd: np.ndarray) -> None:
        """Command joint positions and advance the simulation by one control tick.

        Args:
            q_cmd: Commanded joint angles, shape (5,), radians. The gripper is commanded to
                0, or to whatever set_gripper last asked for.
        """
        self._wait_while_paused()
        self.data.ctrl[:5] = q_cmd
        self.data.ctrl[5] = self._gripper_ctrl
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        self._sync_viewer()


    def set_gripper(self, is_open: bool) -> None:
        """Ask for the gripper fully open or closed, from the next write_q_cmd.

        Args:
            is_open: True for open, False for closed.
        """
        closed, opened = GRIPPER_RANGE
        self._gripper_ctrl = opened if is_open else closed


    def read_gripper(self) -> float:
        """Measured gripper jaw angle, radians."""
        return float(self.data.qpos[5])


    def handle_key(self, keycode: int) -> None:
        """React to a key press in the viewer: space = pause/resume, right arrow = one tick.

        Called by the viewer's own thread, so it only flips flags; ``write_q_cmd`` does the waiting.

        Args:
            keycode: GLFW key code.
        """
        if keycode == KEY_SPACE:
            self.paused = not self.paused
            self._steps_allowed = 0
            print("paused (space: resume, right arrow: one tick)" if self.paused else "resumed")
        elif keycode == KEY_RIGHT and self.paused:
            self._steps_allowed += 1


    def _wait_while_paused(self) -> None:
        """Block until unpaused, a single step is released, or the viewer window is closed."""
        while self.paused:
            if self._steps_allowed > 0:
                self._steps_allowed -= 1
                return

            if self._viewer is not None and not self._viewer.is_running():
                self.paused = False  # window closed: don't hang forever
                return

            time.sleep(0.01)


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


    def set_target_marker(
        self,
        target: Target,
        desired_path: np.ndarray | None = None,
        trail: np.ndarray | None = None,
    ) -> None:
        """Draw the target in the viewer: a sphere, an arrow for pitch if it's weighted, and
        optionally the desired path and the gripper's recent trail as lines.

        Does nothing without a viewer.

        Args:
            target: The goal to draw.
            desired_path: Points of the path to follow, shape (N, 3), metres (drawn green).
            trail: Recent gripper positions, shape (M, 3), metres (drawn blue).
        """
        if self._viewer is None:
            return

        scene = self._viewer.user_scn
        scene.ngeom = 0
        self._add_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, target.pos, [1, 0.3, 0.3, 0.6])

        if target.w_pitch > 0:
            heading = np.arctan2(target.pos[1], target.pos[0])  # approximate arm heading
            direction = np.array([
                np.cos(target.pitch) * np.cos(heading),
                np.cos(target.pitch) * np.sin(heading),
                np.sin(target.pitch),
            ])
            self._add_line(scene, mujoco.mjtGeom.mjGEOM_ARROW, 0.004, target.pos,
                           target.pos + ARROW_LENGTH * direction, [1, 0.6, 0.2, 0.8])

        for points, rgba in ((desired_path, [0.2, 0.9, 0.2, 0.8]), (trail, [0.2, 0.5, 1.0, 1.0])):
            if points is not None:
                for a, b in zip(points[:-1], points[1:]):
                    self._add_line(scene, mujoco.mjtGeom.mjGEOM_LINE, 3.0, a, b, rgba)


    @staticmethod
    def _add_geom(scene, geom_type, pos, rgba) -> None:
        """Append a marker sphere to a viewer scene (silently skips if the scene is full)."""
        if scene.ngeom >= scene.maxgeom:
            return

        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom], geom_type, np.array([MARKER_RADIUS, 0, 0]),
            np.asarray(pos, dtype=float), np.eye(3).flatten(), np.array(rgba, dtype=np.float32),
        )
        scene.ngeom += 1


    @staticmethod
    def _add_line(scene, geom_type, width, start, end, rgba) -> None:
        """Append a line or arrow between two points (silently skips if the scene is full)."""
        if scene.ngeom >= scene.maxgeom:
            return

        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, geom_type, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                            np.array(rgba, dtype=np.float32))
        mujoco.mjv_connector(geom, geom_type, width, np.asarray(start, dtype=float),
                             np.asarray(end, dtype=float))
        scene.ngeom += 1


    def _sync_viewer(self) -> None:
        """Push the latest state to the viewer window, if one is open."""
        if self._viewer is not None:
            self._viewer.sync()


    def close(self) -> None:
        """Close the viewer window, if any."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
