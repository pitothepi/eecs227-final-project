"""The browser GUI: viser widgets and 3D scene, wired to a ``Session``.

This module holds no simulation logic. It only

* builds the scene (arm meshes, floor grid, gizmos, path and trail lines) and the side panel,
* turns widget values and gizmo poses into a target (via ``poses`` / ``shapes``) and hands it
  to the session, and
* redraws the arm, trail and readout when the sim loop calls ``draw()`` after each tick.

viser runs widget and gizmo callbacks in its own threads; the session's lock makes that safe.

Read next: ``apps/playground.py`` (the launcher).
"""

import numpy as np
import viser

from so101ik.arm import CONTROL_HZ
from so101ik.kinematics import Target
from so101ik.sampling import WEIGHT_CHOICES
from so101ik.trajectories import DEFAULT_CENTER, DEFAULT_SIZE
from so101play.meshes import visual_geom_meshes
from so101play.poses import achievable_rotation, gizmo_to_target, matrix_to_wxyz
from so101play.session import TRAIL_POINTS, Frame, Session, controller_choices
from so101play.shapes import (
    PATH_POINTS,
    SHAPES,
    TrajectorySettings,
    facing_wxyz,
    make_target_fn,
    path_points,
)

#: The two ways of giving the arm a goal.
MODES = ("Target", "Trajectory")

#: Redraw the text readout every this many sim ticks (6 = 5 times a second at 30 Hz). Lower =
#: livelier numbers but more browser traffic; the 3D scene is redrawn every tick regardless.
READOUT_EVERY = 6

#: Scene colours, RGB 0-255.
PATH_COLOR = (40, 180, 80)      # desired path (trajectory mode)
TRAIL_COLOR = (40, 110, 255)    # where the gripper has actually been
TARGET_COLOR = (230, 50, 50)    # the target the controller is chasing right now

#: Line thickness for the path and trail, metres (drawn in world units, so it scales with zoom).
LINE_THICKNESS = 0.002

#: Radius of the red dot at the current target, metres.
TARGET_DOT_RADIUS = 0.008

#: Size of the gizmos and of the orientation marker's axes, metres.
GIZMO_SCALE = 0.08
MARKER_AXES_LENGTH = 0.05


def weight_label(weight: float) -> str:
    """Dropdown label for an orientation weight, e.g. 0.1 -> "0.1", 1.0 -> "1"."""
    return f"{weight:g}"


def line_segments(points: np.ndarray) -> np.ndarray:
    """Turn a polyline into the segment array viser draws.

    Args:
        points: Polyline vertices, shape (N, 3), N >= 2.

    Returns:
        Segments, shape (N - 1, 2, 3): row i joins points[i] and points[i + 1].
    """
    return np.stack([points[:-1], points[1:]], axis=1)


def pad_front(points: np.ndarray, length: int) -> np.ndarray:
    """Repeat the first point until there are ``length`` points.

    viser line objects keep a fixed segment count, so a trail that is still filling up is padded
    with copies of its oldest point (zero-length segments, invisible).

    Args:
        points: Polyline vertices, shape (M, 3), 1 <= M <= length.
        length: Wanted number of points.

    Returns:
        Shape (length, 3).
    """
    missing = length - len(points)
    padding = np.repeat(points[:1], missing, axis=0)

    return np.concatenate([padding, points])


class PlaygroundGui:
    """The viser server, its widgets and scene, driving one Session.

    Attributes:
        session: The simulation being shown and controlled.
        server: The viser server (serves the page and talks to browsers over a websocket).
    """

    def __init__(self, session: Session, host: str = "0.0.0.0", port: int = 8080):
        """Start the server and build the scene and panel.

        Args:
            session: The simulation to show and control.
            host: Network interface to listen on ("0.0.0.0" = all, which WSL2 forwards to
                Windows' localhost; "127.0.0.1" = this machine only).
            port: TCP port; 0 picks a free one (see ``port``).
        """
        self.session = session
        self.server = viser.ViserServer(host=host, port=port, verbose=False)
        self._ticks_drawn = 0

        self._build_scene()
        self._build_controller_panel()
        self._build_readout()
        self._build_goal_panel()
        self._build_trajectory_panel()

        self.set_mode(MODES[0])


    @property
    def port(self) -> int:
        """The TCP port the page is served on."""
        return self.server.get_port()


    # --- building the scene and panel ---------------------------------------------------------

    def _build_scene(self) -> None:
        """Floor, arm meshes, target dot, path and trail lines, gizmos and orientation marker."""
        scene = self.server.scene
        scene.add_grid("/floor", width=1.0, height=1.0, cell_size=0.05, section_size=0.25)

        # The arm: one mesh per visual geom, moved every frame.
        self._meshes = visual_geom_meshes(self.session.arm.model)
        self._geom_ids = [mesh.geom_id for mesh in self._meshes]
        self._mesh_handles = []

        for mesh in self._meshes:
            handle = scene.add_mesh_simple(
                f"/arm/geom_{mesh.geom_id}",
                vertices=mesh.vertices,
                faces=mesh.faces,
                color=tuple(int(c) for c in mesh.color),
            )
            self._mesh_handles.append(handle)

        self._target_dot = scene.add_icosphere(
            "/target_dot",
            radius=TARGET_DOT_RADIUS,
            color=TARGET_COLOR,
        )
        self._build_lines()
        self._build_gizmos()


    def _build_lines(self) -> None:
        """The desired path (trajectory mode) and the gripper trail, as fixed-size line sets."""
        scene = self.server.scene
        self._path_line = scene.add_line_segments(
            "/path",
            points=np.zeros((PATH_POINTS - 1, 2, 3)),
            colors=PATH_COLOR,
            thickness=LINE_THICKNESS,
        )
        self._trail_line = scene.add_line_segments(
            "/trail",
            points=np.zeros((TRAIL_POINTS - 1, 2, 3)),
            colors=TRAIL_COLOR,
            thickness=LINE_THICKNESS,
        )


    def _build_gizmos(self) -> None:
        """The target gizmo (starts at the gripper), the plane gizmo, and the orientation marker."""
        scene = self.server.scene
        rest_pos, rest_rotation = self.session.kin.fk(self.session.q_cmd)

        self.target_gizmo = scene.add_transform_controls(
            "/target_gizmo",
            scale=GIZMO_SCALE,
            position=rest_pos,
            wxyz=matrix_to_wxyz(rest_rotation),
        )
        self.plane_gizmo = scene.add_transform_controls(
            "/plane_gizmo",
            scale=1.5 * GIZMO_SCALE,
            position=DEFAULT_CENTER,
            wxyz=(1.0, 0.0, 0.0, 0.0),  # unrotated = the vertical plane facing the arm
        )

        # What the arm will actually aim for: the gizmo's rotation minus the yaw it can't do.
        self._marker = scene.add_frame(
            "/orientation_marker",
            axes_length=MARKER_AXES_LENGTH,
            axes_radius=0.003,
            origin_radius=0.004,
        )

        self.target_gizmo.on_update(lambda _event: self.push_goal())
        self.plane_gizmo.on_update(lambda _event: self.push_goal())


    def _build_controller_panel(self) -> None:
        """Controller dropdown and rescan button; pause and reset buttons."""
        gui = self.server.gui

        with gui.add_folder("Controller"):
            self.controller = gui.add_dropdown(
                "Controller",
                options=controller_choices(self.session.policies_dir),
                initial_value=self.session.controller_name,
                hint="naive / tuned = Jacobian DLS presets; *.npz = exported PPO policies.",
            )
            self.rescan = gui.add_button("Rescan policies folder")
            self.controller_message = gui.add_markdown("")  # says why a policy was refused

        with gui.add_folder("Simulation"):
            self.pause = gui.add_button("Pause")
            self.reset = gui.add_button(
                "Reset to rest",
                hint="Teleport the arm back to rest. The goal stays.",
            )

        self.controller.on_update(lambda _event: self._on_controller_change())
        self.rescan.on_click(lambda _event: self.rescan_policies())
        self.pause.on_click(lambda _event: self.toggle_pause())
        self.reset.on_click(lambda _event: self.session.reset_to_rest())


    def _build_goal_panel(self) -> None:
        """Mode picker and the settings both modes share: orientation weights and speed."""
        gui = self.server.gui
        weights = [weight_label(w) for w in WEIGHT_CHOICES]

        with gui.add_folder("Goal"):
            self.mode = gui.add_dropdown("Mode", options=MODES, initial_value=MODES[0])
            self.w_pitch = gui.add_dropdown(
                "Pitch weight",
                options=weights,
                initial_value="0",
                hint="0 = don't care, 1 = full weight.",
            )
            self.w_roll = gui.add_dropdown(
                "Roll weight",
                options=weights,
                initial_value="0",
                hint="0 = don't care, 1 = full weight.",
            )
            self.speed = gui.add_slider(
                "Speed",
                min=0.05,
                max=1.0,
                step=0.05,
                initial_value=0.5,
                hint="Fraction of max joint speed.",
            )

        self.mode.on_update(lambda _event: self.set_mode(self.mode.value))

        for widget in (self.w_pitch, self.w_roll, self.speed):
            widget.on_update(lambda _event: self.push_goal())


    def _build_trajectory_panel(self) -> None:
        """Shape, size, period and the orientation to hold along the path."""
        gui = self.server.gui

        with gui.add_folder("Trajectory") as folder:
            self.shape = gui.add_dropdown("Shape", options=SHAPES, initial_value=SHAPES[0])
            self.size = gui.add_number(
                "Size (m)",
                DEFAULT_SIZE,
                min=0.01,
                max=0.5,
                step=0.01,
                hint="Circle diameter or square side.",
            )
            self.period = gui.add_number("Period (s/lap)", 8.0, min=1.0, max=60.0, step=0.5)
            self.pitch = gui.add_slider("Pitch (deg)", min=-180, max=180, step=1, initial_value=0)
            self.roll = gui.add_slider("Roll (deg)", min=-180, max=180, step=1, initial_value=0)
            self.keep_level = gui.add_button("Keep level", hint="Pitch 0 with weight 1.")
            self.face_arm = gui.add_button("Face the arm", hint="Turn the plane to face the base.")

        self._trajectory_folder = folder

        for widget in (self.shape, self.size, self.period, self.pitch, self.roll):
            widget.on_update(lambda _event: self.push_goal())

        self.keep_level.on_click(lambda _event: self.set_keep_level())
        self.face_arm.on_click(lambda _event: self.face_the_arm())


    def _build_readout(self) -> None:
        """The live text readout."""
        with self.server.gui.add_folder("Readout"):
            self._readout = self.server.gui.add_markdown("starting...")


    # --- reacting to the user -----------------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        """Show the gizmo, marker and panel for a mode, and send its goal to the session.

        Args:
            mode: One of MODES.
        """
        trajectory = mode == "Trajectory"

        self.target_gizmo.visible = not trajectory
        self.plane_gizmo.visible = trajectory
        self._path_line.visible = trajectory
        self._trajectory_folder.visible = trajectory

        self.push_goal()


    def push_goal(self) -> None:
        """Read the widgets and gizmos, give the session its new goal, and redraw path and marker.

        Called on every widget change and gizmo drag. The session keeps running: no reset.
        """
        w_pitch = float(self.w_pitch.value)
        w_roll = float(self.w_roll.value)
        speed = float(self.speed.value)

        if self.mode.value == "Trajectory":
            self._push_trajectory(w_pitch, w_roll, speed)
            return

        gizmo = self.target_gizmo
        target = gizmo_to_target(gizmo.position, gizmo.wxyz, w_pitch, w_roll, speed)
        self.session.set_target(target)

        # Show the orientation the arm will really aim for (hidden when orientation is free).
        self._marker.position = target.pos
        self._marker.wxyz = matrix_to_wxyz(achievable_rotation(target))
        self._marker.visible = w_pitch > 0 or w_roll > 0


    def _push_trajectory(self, w_pitch: float, w_roll: float, speed: float) -> None:
        """Trajectory-mode half of ``push_goal``: new target stream and redrawn path."""
        settings = TrajectorySettings(
            shape=self.shape.value,
            size=float(self.size.value),
            period_s=float(self.period.value),
            speed=speed,
            pitch=float(np.deg2rad(self.pitch.value)),
            roll=float(np.deg2rad(self.roll.value)),
            w_pitch=w_pitch,
            w_roll=w_roll,
        )
        target_fn = make_target_fn(self.plane_gizmo.position, self.plane_gizmo.wxyz, settings)
        self.session.set_target_fn(target_fn)

        self._path_line.points = line_segments(path_points(target_fn, settings.period_s))
        self._marker.visible = False


    def _on_controller_change(self) -> None:
        """Switch controller; if the choice can't be used, keep the old one and say why."""
        choice = self.controller.value

        if choice == self.session.controller_name:
            return  # nothing to do (e.g. the dropdown was just snapped back below)

        try:
            self.session.set_controller(choice)
        except (FileNotFoundError, ValueError) as error:
            self.rescan_policies()  # snaps the dropdown back to the running controller
            self.controller_message.content = f"Can't use **{choice}**: {error}"
            return

        self.controller_message.content = ""


    def rescan_policies(self) -> None:
        """Re-read the policies folder into the dropdown, keeping the current choice selected."""
        self.controller.options = controller_choices(self.session.policies_dir)
        self.controller.value = self.session.controller_name


    def toggle_pause(self) -> None:
        """Pause or resume the simulation, and relabel the button to match."""
        paused = not self.session.paused
        self.session.set_paused(paused)
        self.pause.label = "Resume" if paused else "Pause"


    def set_keep_level(self) -> None:
        """Ask for a level gripper along the path: pitch 0 at full weight."""
        self.pitch.value = 0
        self.w_pitch.value = weight_label(1.0)


    def face_the_arm(self) -> None:
        """Turn the plane gizmo so the shape is in the vertical plane facing the base."""
        self.plane_gizmo.wxyz = facing_wxyz(np.asarray(self.plane_gizmo.position))
        self.push_goal()


    # --- drawing every tick -------------------------------------------------------------------

    def draw(self) -> None:
        """Move the arm meshes, trail and target dot to the latest sim state; refresh the readout.

        Called by the sim loop after every tick. All scene changes go out in one batch.
        """
        frame = self.session.frame(self._geom_ids)

        with self.server.atomic():
            for row, handle in enumerate(self._mesh_handles):
                handle.position = frame.geom_positions[row]
                handle.wxyz = frame.geom_wxyzs[row]

            self._target_dot.position = frame.target.pos
            self._draw_trail(frame)

        self._ticks_drawn += 1

        if self._ticks_drawn % READOUT_EVERY == 0:
            self._readout.content = self.readout_markdown(frame.target)


    def _draw_trail(self, frame: Frame) -> None:
        """Update the trail line (hidden until there are two points to join)."""
        if len(frame.trail) < 2:
            self._trail_line.visible = False
            return

        trail = pad_front(frame.trail, TRAIL_POINTS)
        self._trail_line.points = line_segments(trail)
        self._trail_line.visible = True


    def readout_markdown(self, target: Target) -> str:
        """The readout text: controller, state, errors, speed and chatter.

        Args:
            target: The current target (its weights are shown next to the angle errors).

        Returns:
            Markdown.
        """
        status = self.session.status()
        state = "paused" if status.paused else f"running, {status.tick_hz:.0f} / {CONTROL_HZ} Hz"

        lines = [
            f"**{status.controller}** ({state})",
            "",
            "| | |",
            "|---|---|",
            f"| position error | {status.pos_err_mm:.1f} mm |",
            f"| pitch error (w {target.w_pitch:g}) | {status.pitch_err_deg:+.1f} deg |",
            f"| roll error (w {target.w_roll:g}) | {status.roll_err_deg:+.1f} deg |",
            f"| fastest joint | {status.joint_speed_deg_s:.0f} deg/s |",
            f"| direction flips | {status.flips_per_s:.0f} /s |",
        ]

        return "\n".join(lines)


    def stop(self) -> None:
        """Shut the server down."""
        self.server.stop()
