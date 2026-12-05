"""The browser GUI: viser widgets and 3D scene, wired to a ``Session``.

This module holds no simulation logic. It only

* builds the scene (arm meshes, floor grid, gizmos, path and trail lines) and the side panel,
* turns widget values and gizmo poses into a target (via ``poses`` / ``shapes``) and hands it
  to the session,
* adds and removes arms: each arm has an ``ArmView`` (its meshes and trail in the scene, its
  box with a controller dropdown and, in the sim, a collapsed "Servo" box to retune its
  servos live), all drawn overlaid at the same base, and
* redraws the arms, trails and readout when the sim loop calls ``draw()`` after each tick, and
* offers the actions a gamepad needs (``cycle_controller``, ``next_preset``, ``step_speed``,
  ``toggle_mode``, ``nudge_goal``; see ``pad.py``). They change the same widgets and gizmos the
  mouse does, then run the same handlers, so the pad and the panel always agree.

On the real arm (``session.real``) the speed starts low and the readout counts serial read
failures. "Add arm" adds simulated arms next to it, starting at its pose, and "Reset to rest"
becomes "Snap sim arms to real arm"; without MuJoCo (``session.sim_available``) both are hidden
and the real arm runs alone.

viser runs widget and gizmo callbacks in its own threads while the sim loop calls ``draw()``
from another. The session's lock protects the simulation; the GUI's own ``_views_lock`` makes
sure ``draw()`` never moves the meshes of an arm whose handles are being removed (viser raises
an error on writes to a removed handle, which would stop the sim thread).

Read next: ``apps/playground.py`` (the launcher).
"""

import threading
from dataclasses import dataclass

import numpy as np
import viser

from so101ik.actuator import FITTED_ACTUATOR, IDEAL_ACTUATOR, Actuator
from so101ik.arm import CONTROL_HZ
from so101ik.gamepad import Setpoint, change_speed, integrate, next_preset, stick_turn
from so101ik.kinematics import WEIGHT_CHOICES, Target, quat_to_matrix
from so101ik.trajectories import DEFAULT_CENTER, DEFAULT_SIZE
from so101play.meshes import visual_geom_meshes
from so101play.poses import (
    achievable_rotation,
    matrix_to_wxyz,
    pitch_roll_from_rotation,
    rotation_from_pitch_roll,
    turn_rotation,
)
from so101play.session import MAX_ARMS, TRAIL_POINTS, ArmFrame, Session, controller_choices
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

#: Speed slider's starting value (fraction of max joint speed): in the sim, and on the real arm.
#: The real arm starts slower, as in apps/trace.py and teleop.py: lower = safer first moves.
SIM_START_SPEED = 0.5
REAL_START_SPEED = 0.3

#: Pitch and roll weights of each gamepad orientation preset (X cycles them), as in
#: so101ik.gamepad.to_target: position only; gripper level (pitch 0); the full pose.
PRESET_WEIGHTS = {
    "position": (0.0, 0.0),
    "level": (1.0, 0.0),
    "full": (1.0, 1.0),
}

#: Redraw the text readout every this many sim ticks (6 = 5 times a second at 30 Hz). Lower =
#: livelier numbers but more browser traffic; the 3D scene is redrawn every tick regardless.
READOUT_EVERY = 6

#: Scene colours, RGB 0-255.
PATH_COLOR = (40, 180, 80)      # desired path (trajectory mode)
TRAIL_COLOR = (40, 110, 255)    # where arm 1's gripper has actually been
TARGET_COLOR = (230, 50, 50)    # the target the controller is chasing right now

#: Arm colours by slot, RGB 0-255. Arm 1 (slot 0) keeps the model's own colours (None) and the
#: blue trail; each added arm is drawn, trail included, in one solid tint so that overlapping
#: arms can be told apart.
ARM_TINTS = (None, (255, 140, 0), (160, 80, 220), (0, 170, 170))

#: Names of those tints, for the panel boxes and the readout table.
ARM_TINT_NAMES = ("", "orange", "purple", "teal")

#: Opacity of added arms, 0-1. Lower = arm 1 shows through them better but they get faint;
#: 1 = solid, hiding whatever is behind them.
ADDED_ARM_OPACITY = 0.45

#: Line thickness for the path and trail, metres (drawn in world units, so it scales with zoom).
LINE_THICKNESS = 0.002

#: Radius of the red dot at the current target, metres.
TARGET_DOT_RADIUS = 0.008

#: Size of the gizmos and of the orientation marker's axes, metres.
GIZMO_SCALE = 0.08
MARKER_AXES_LENGTH = 0.05

#: The servo presets each simulated arm's "Servo" box offers as buttons (see so101ik/actuator.py).
SERVO_PRESETS = {
    "Fitted": FITTED_ACTUATOR,
    "Ideal": IDEAL_ACTUATOR,
}

#: Two gizmo quaternions count as the same rotation when 1 - |dot| is below this (about 0.16
#: degrees): the drag only translated. Larger = small deliberate turns get ignored; smaller =
#: rounding in the browser could pass for a turn.
SAME_ROTATION_TOL = 1e-6


def weight_label(weight: float) -> str:
    """Dropdown label for an orientation weight, e.g. 0.1 -> "0.1", 1.0 -> "1"."""
    return f"{weight:g}"


def arm_label(slot: int) -> str:
    """How an arm is named in the panel and the readout, e.g. 0 -> "1", 1 -> "2 orange"."""
    return f"{slot + 1} {ARM_TINT_NAMES[slot]}".strip()


def servo_label(actuator: Actuator) -> str:
    """Which servo preset an Actuator is, for its box: "fitted", "ideal", or "custom"."""
    for name, preset in SERVO_PRESETS.items():
        if actuator == preset:
            return name.lower()

    return "custom"


def trail_color(slot: int) -> tuple[int, int, int]:
    """Trail colour of an arm (RGB 0-255): blue for arm 1, the arm's tint for the others."""
    tint = ARM_TINTS[slot]

    return TRAIL_COLOR if tint is None else tint


def arm_box_order(slot: int) -> float:
    """Panel position of an arm's box: arm 1's "Controller" box first, then the added arms.

    viser sorts panel elements by ``order``, and elements created without one get 1, 2, 3, ...
    in creation order. Values below 1 keep the arm boxes above Simulation, Goal and the rest,
    in slot order, however late an arm is added.

    Args:
        slot: Which arm, 0..MAX_ARMS-1.

    Returns:
        A number in [0, 1).
    """
    return slot / MAX_ARMS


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


@dataclass
class ServoBox:
    """The widgets of one simulated arm's collapsible "Servo" box.

    Attributes:
        kp: Stiffness, N m/rad.
        kv: Damping, N m s/rad.
        friction: Joint dry friction, N m.
        delay_ms: Command delay, ms.
        presets: One button per SERVO_PRESETS entry, by name.
        label: Says which preset the arm is on ("fitted", "ideal" or "custom").
        syncing: True while ``show`` rewrites the four numbers, so their callbacks don't apply
            a half-changed servo in between (viser runs callbacks on programmatic changes too).
    """

    kp: viser.GuiNumberHandle
    kv: viser.GuiNumberHandle
    friction: viser.GuiNumberHandle
    delay_ms: viser.GuiNumberHandle
    presets: dict[str, viser.GuiButtonHandle]
    label: viser.GuiMarkdownHandle
    syncing: bool = False


    def actuator(self) -> Actuator:
        """The servo the four numbers describe."""
        return Actuator(
            kp=float(self.kp.value),
            kv=float(self.kv.value),
            friction=float(self.friction.value),
            delay_s=float(self.delay_ms.value) / 1000,
        )


    def show(self, actuator: Actuator) -> None:
        """Set the four numbers and the label to a servo, without applying anything.

        Args:
            actuator: The servo to show.
        """
        self.syncing = True

        try:
            self.kp.value = actuator.kp
            self.kv.value = actuator.kv
            self.friction.value = actuator.friction
            self.delay_ms.value = 1000 * actuator.delay_s
        finally:
            self.syncing = False

        self.label.content = f"Servo: **{servo_label(actuator)}**"


@dataclass
class ArmView:
    """The viser handles that show one arm: its meshes and trail in the scene, its panel box.

    Attributes:
        slot: Which arm.
        meshes: One mesh per visual geom, in the order of ``PlaygroundGui._geom_ids``.
        trail: The gripper trail line.
        dropdown: The arm's controller dropdown.
        message: Text under the dropdown saying why a policy was refused (empty otherwise).
        folder: The arm's panel box, or None for arm 1 (whose "Controller" box stays for good).
        servo: The arm's "Servo" box, or None for the real arm.
    """

    slot: int
    meshes: list[viser.MeshHandle]
    trail: viser.LineSegmentsHandle
    dropdown: viser.GuiDropdownHandle
    message: viser.GuiMarkdownHandle
    folder: viser.GuiFolderHandle | None = None
    servo: ServoBox | None = None


    def remove(self) -> None:
        """Take the arm's meshes, trail and panel box (with everything in it) off the page."""
        for mesh in self.meshes:
            mesh.remove()

        self.trail.remove()

        if self.folder is not None:
            self.folder.remove()  # also removes the dropdown, message and button inside it


class PlaygroundGui:
    """The viser server, its widgets and scene, driving one Session.

    Attributes:
        session: The simulation being shown and controlled.
        server: The viser server (serves the page and talks to browsers over a websocket).
        controller: Arm 1's controller dropdown.
        controller_message: Text under it (why a policy was refused or an arm couldn't be added).
        add_arm_button: Adds an arm; disabled while there are MAX_ARMS arms.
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
        self.preset = "position"  # the gamepad's orientation preset (see next_preset)

        # One view per arm, by slot. The lock is held whenever the dict changes and while draw()
        # moves the views' handles, so a view is never drawn while its handles are being removed.
        self._views: dict[int, ArmView] = {}
        self._views_lock = threading.Lock()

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


    @property
    def arm_dropdowns(self) -> dict[int, viser.GuiDropdownHandle]:
        """Each arm's controller dropdown, by slot (arm 1's is also ``controller``)."""
        with self._views_lock:
            return {slot: view.dropdown for slot, view in self._views.items()}


    # --- building the scene and panel ---------------------------------------------------------

    def _build_scene(self) -> None:
        """Floor, target dot, path line, gizmos and orientation marker (arms come per arm)."""
        scene = self.server.scene
        scene.add_grid("/floor", width=1.0, height=1.0, cell_size=0.05, section_size=0.25)

        # The arm's shape: one mesh per visual geom. It is the same for every arm; each arm gets
        # its own copies (see _add_arm_scene), moved every frame.
        self._meshes = visual_geom_meshes()
        self._geom_ids = [mesh.geom_id for mesh in self._meshes]

        self._target_dot = scene.add_icosphere(
            "/target_dot",
            radius=TARGET_DOT_RADIUS,
            color=TARGET_COLOR,
        )
        self._build_lines()
        self._build_gizmos()


    def _build_lines(self) -> None:
        """The desired path (trajectory mode), as a fixed-size line set."""
        self._path_line = self.server.scene.add_line_segments(
            "/path",
            points=np.zeros((PATH_POINTS - 1, 2, 3)),
            colors=PATH_COLOR,
            thickness=LINE_THICKNESS,
        )


    def _add_arm_scene(self, slot: int) -> tuple[list[viser.MeshHandle], viser.LineSegmentsHandle]:
        """Add one arm's meshes and trail line to the scene (arm 1 in model colours, others tinted).

        Args:
            slot: Which arm.

        Returns:
            The mesh handles (in ``_geom_ids`` order) and the trail line.
        """
        scene = self.server.scene
        tint = ARM_TINTS[slot]
        handles = []

        for mesh in self._meshes:
            if tint is None:
                color = tuple(int(c) for c in mesh.color)
                opacity = None  # solid
            else:
                color = tint
                opacity = ADDED_ARM_OPACITY

            handle = scene.add_mesh_simple(
                f"/arm{slot}/geom_{mesh.geom_id}",
                vertices=mesh.vertices,
                faces=mesh.faces,
                color=color,
                opacity=opacity,
            )
            handles.append(handle)

        # A fixed segment count (see pad_front); hidden until the trail has two points.
        trail = scene.add_line_segments(
            f"/trail{slot}",
            points=np.zeros((TRAIL_POINTS - 1, 2, 3)),
            colors=trail_color(slot),
            thickness=LINE_THICKNESS,
            visible=False,
        )

        return handles, trail


    def _build_gizmos(self) -> None:
        """The target gizmo (starts at the gripper), the plane gizmo, and the orientation marker."""
        scene = self.server.scene
        rest_pos, rest_rotation = self.session.kin.fk(self.session.rigs[0].q_cmd)

        # The gizmo rotation we last wrote, with its pitch and roll: (wxyz, pitch, roll). None
        # until the first push_goal.
        self._settled: tuple[np.ndarray, float, float] | None = None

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

        self.target_gizmo.on_update(
            lambda event: self.push_goal(dragging=event.phase != "end"),
        )
        self.plane_gizmo.on_update(lambda _event: self.push_goal())


    def _build_controller_panel(self) -> None:
        """Arm 1's box (dropdown, rescan, Add arm) and its view; the pause, gripper and reset buttons."""
        gui = self.server.gui

        with gui.add_folder("Controller", order=arm_box_order(0)):
            self.controller = gui.add_dropdown(
                "Controller",
                options=controller_choices(self.session.policies_dir),
                initial_value=self.session.rigs[0].controller_name,
                hint="naive / tuned / fitted = Jacobian DLS presets (fitted: lower gain, for the fitted "
                     "servo); *.npz = exported PPO policies.",
            )
            self.rescan = gui.add_button("Rescan policies folder")
            self.controller_message = gui.add_markdown("")  # says why a policy was refused
            self.add_arm_button = gui.add_button(
                "Add arm",
                hint="Another arm with arm 1's controller and servos, chasing the same goal.",
            )
            servo = None if self.session.real else self._build_servo_box(0)

        meshes, trail = self._add_arm_scene(0)
        self._views[0] = ArmView(0, meshes, trail, self.controller, self.controller_message,
                                 servo=servo)

        with gui.add_folder("Simulation"):
            self.pause = gui.add_button("Resume" if self.session.paused else "Pause")
            self.gripper = gui.add_button("Open gripper", hint="Ignored while paused.")
            self.reset = self._add_reset_button()

        # Without MuJoCo there can be no sim arms: the real arm runs alone.
        if not self.session.sim_available:
            self.add_arm_button.visible = False
            self.reset.visible = False

        self.controller.on_update(lambda _event: self._on_controller_change(0))
        self.rescan.on_click(lambda _event: self.rescan_policies())
        self.add_arm_button.on_click(lambda _event: self.add_arm())
        self.pause.on_click(lambda _event: self.toggle_pause())
        self.gripper.on_click(lambda _event: self.toggle_gripper())
        self.reset.on_click(lambda _event: self.reset_to_rest())


    def _add_reset_button(self) -> viser.GuiButtonHandle:
        """The reset button: "Reset to rest" in the sim, "Snap sim arms to real arm" next to it.

        The real arm can't be teleported, so with it the button only moves the sim arms.
        """
        if self.session.real:
            return self.server.gui.add_button(
                "Snap sim arms to real arm",
                hint="Teleport every sim arm to where the real arm is now. The goal stays.",
            )

        return self.server.gui.add_button(
            "Reset to rest",
            hint="Teleport every arm back to rest. The goal stays.",
        )


    def _build_arm_box(
        self,
        slot: int,
        choice: str,
    ) -> tuple[viser.GuiFolderHandle, viser.GuiDropdownHandle, viser.GuiMarkdownHandle, ServoBox]:
        """An added arm's panel box: controller dropdown, message line, Servo box and a red ✕.

        The ✕ sits inside the box because viser folder headers can't hold buttons.

        Args:
            slot: Which arm (1..MAX_ARMS-1).
            choice: The controller it starts with.

        Returns:
            The box (a folder), its dropdown, its message and its Servo box.
        """
        gui = self.server.gui

        with gui.add_folder(f"Arm {arm_label(slot)}", order=arm_box_order(slot)) as folder:
            dropdown = gui.add_dropdown(
                "Controller",
                options=controller_choices(self.session.policies_dir),
                initial_value=choice,
            )
            message = gui.add_markdown("")
            servo = self._build_servo_box(slot)
            remove_button = gui.add_button("Remove arm", icon=viser.Icon.X, color="red")

        dropdown.on_update(lambda _event: self._on_controller_change(slot))
        remove_button.on_click(lambda _event: self.remove_arm(slot))

        return folder, dropdown, message, servo


    def _build_servo_box(self, slot: int) -> ServoBox:
        """A collapsed "Servo" box inside an arm's box: its four servo numbers and preset buttons.

        Call it inside the arm's folder, so the box nests there. Editing a number applies at
        once; a preset button sets all four.

        Args:
            slot: Which simulated arm.

        Returns:
            The box's widgets, showing the arm's current servo.
        """
        gui = self.server.gui
        fit = FITTED_ACTUATOR

        with gui.add_folder("Servo", expand_by_default=False):
            label = gui.add_markdown("")
            buttons = {name: gui.add_button(name) for name in SERVO_PRESETS}
            kp = gui.add_number(
                "Stiffness kp", fit.kp, min=0.1, step=0.5,
                hint="N m/rad. Higher = stiffer, faster, less sag. Fit 15, ideal 998.",
            )
            kv = gui.add_number(
                "Damping kv", fit.kv, min=0.0, step=0.05,
                hint="N m s/rad. Higher = slower, less overshoot. Fit 0.8, ideal 2.7.",
            )
            friction = gui.add_number(
                "Friction (N m)", fit.friction, min=0.0, step=0.01,
                hint="Dry friction per joint: the arm stops short of its command. Fit 0.12.",
            )
            delay_ms = gui.add_number(
                "Delay (ms)", 1000 * fit.delay_s, min=0.0, max=500.0, step=1.0,
                hint="Extra command delay, on top of the sim's own tick. Fit 33, ideal 0.",
            )

        box = ServoBox(kp, kv, friction, delay_ms, buttons, label)
        box.show(self.session.actuator_of(slot))

        for number in (kp, kv, friction, delay_ms):
            number.on_update(lambda _event: self._on_servo_edit(slot))

        for name, button in buttons.items():
            preset = SERVO_PRESETS[name]
            button.on_click(lambda _event, preset=preset: self.set_servo(slot, preset))

        return box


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
                initial_value=REAL_START_SPEED if self.session.real else SIM_START_SPEED,
                hint="Fraction of max joint speed.",
            )

            self.assist = gui.add_checkbox(
                "Orientation assist",
                initial_value=True,
                hint="Target mode. On: pitch and roll are kept as the target moves, yaw snaps "
                "out, the pad has pitch and roll limits, and the left stick steers around the "
                "base (up/down = out/in, left/right = swing). Off: the gizmo is never "
                "rewritten, and the left stick moves along x/y.",
            )

        self.mode.on_update(lambda _event: self.set_mode(self.mode.value))

        for widget in (self.w_pitch, self.w_roll, self.speed, self.assist):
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


    def push_goal(self, dragging: bool = False) -> None:
        """Read the widgets and gizmos, give the session its new goal, and redraw path and marker.

        Called on every widget change and gizmo drag. The session keeps running: no reset.

        Args:
            dragging: True while the mouse is still dragging the target gizmo. The gizmo is
                then left alone; otherwise, with orientation assist on, it is turned to the
                orientation really aimed for.
        """
        w_pitch = float(self.w_pitch.value)
        w_roll = float(self.w_roll.value)
        speed = float(self.speed.value)

        if self.mode.value == "Trajectory":
            self._push_trajectory(w_pitch, w_roll, speed)
            return

        if self.assist.value:
            pos, pitch, roll = self._dragged_pose()
        else:
            # Raw: whatever the gizmo says at this position. Forgetting the settled rotation
            # means that turning assist back on starts from the gizmo as it is then.
            pos, pitch, roll = self._target_gizmo_pose()
            self._settled = None

        target = Target(pos=pos, pitch=pitch, roll=roll, w_pitch=w_pitch, w_roll=w_roll,
                        speed=speed)
        self.session.set_target(target)

        if self.assist.value and not dragging:
            self._align_gizmo(target)

        # Show the orientation the arm will really aim for (hidden when orientation is free).
        self._marker.position = target.pos
        self._marker.wxyz = matrix_to_wxyz(achievable_rotation(target))
        self._marker.visible = w_pitch > 0 or w_roll > 0


    def _dragged_pose(self) -> tuple[np.ndarray, float, float]:
        """What the target gizmo is asking for.

        A gizmo that has only been moved keeps its pitch and roll. Both are measured relative
        to the direction from the base to the target, so reading them off the unchanged
        rotation at a new position would alter them. A turned gizmo is read afresh.

        Returns:
            (position shape (3,) metres, pitch rad, roll rad).
        """
        pos, pitch, roll = self._target_gizmo_pose()

        if self._settled is not None:
            wxyz, settled_pitch, settled_roll = self._settled
            # q and -q are the same rotation, hence the abs.
            if 1.0 - abs(np.dot(wxyz, self.target_gizmo.wxyz)) < SAME_ROTATION_TOL:
                return pos, settled_pitch, settled_roll

        return pos, pitch, roll


    def _align_gizmo(self, target: Target) -> None:
        """Turn the gizmo to the rotation really aimed for (dropping yaw), and remember it.

        Not done mid-drag: the browser keeps sending the rotation the drag started from, which
        would fight a rotation written here.
        """
        wxyz = matrix_to_wxyz(achievable_rotation(target))
        self.target_gizmo.wxyz = wxyz
        self._settled = (wxyz, target.pitch, target.roll)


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

        # Draw the stream the session follows.
        drawn = path_points(self.session.target_fn, settings.period_s)
        self._path_line.points = line_segments(drawn)
        self._marker.visible = False


    def add_arm(self) -> None:
        """Add an arm at rest, starting with arm 1's current controller and servo, and show it.

        If that controller can't be loaded (e.g. the policy file changed on disk) or there are
        already MAX_ARMS arms, nothing is added and arm 1's box says why.
        """
        choice = self.session.rig(0).controller_name
        actuator = None if self.session.real else self.session.actuator_of(0)

        try:
            slot = self.session.add_rig(choice, actuator)
        except (FileNotFoundError, ValueError) as error:
            self.controller_message.content = f"Can't add an arm: {error}"
            return

        # The session already ticks the new arm; draw() skips it until its view is in the dict.
        meshes, trail = self._add_arm_scene(slot)
        folder, dropdown, message, servo = self._build_arm_box(slot, choice)
        view = ArmView(slot, meshes, trail, dropdown, message, folder, servo)

        with self._views_lock:
            self._views[slot] = view

        self.controller_message.content = ""
        self._update_add_button()


    def remove_arm(self, slot: int) -> None:
        """Remove an added arm: from the simulation first, then its meshes, trail and box.

        Args:
            slot: Which arm (1..MAX_ARMS-1). Arm 1, or an arm that is already gone (e.g. after
                a double click), is ignored.
        """
        try:
            self.session.remove_rig(slot)
        except ValueError:
            return

        # Out of the dict first, under the lock (so draw() isn't using it right now), then off
        # the page: after the pop, draw() can't reach these handles any more.
        with self._views_lock:
            view = self._views.pop(slot, None)

        if view is not None:
            view.remove()

        self._update_add_button()


    def _update_add_button(self) -> None:
        """Disable "Add arm" while there are MAX_ARMS arms."""
        with self._views_lock:
            arm_count = len(self._views)

        self.add_arm_button.disabled = arm_count >= MAX_ARMS


    def _on_controller_change(self, slot: int) -> None:
        """Switch one arm's controller; if the choice can't be used, keep the old one and say why.

        Args:
            slot: Which arm's dropdown changed.
        """
        with self._views_lock:
            view = self._views.get(slot)

        try:
            current = self.session.rig(slot).controller_name
        except ValueError:
            return  # the arm was just removed

        if view is None or view.dropdown.value == current:
            return  # nothing to do (e.g. the dropdown was just snapped back below)

        choice = view.dropdown.value

        try:
            self.session.set_controller(slot, choice)
        except (FileNotFoundError, ValueError) as error:
            self._refresh_dropdown(view)  # snaps only this dropdown back to its arm's controller
            view.message.content = f"Can't use **{choice}**: {error}"
            return

        view.message.content = ""


    def set_servo(self, slot: int, actuator: Actuator) -> None:
        """Give one simulated arm new servos (e.g. from a preset button) and show them in its box.

        Args:
            slot: Which arm. An arm that is gone, or the real arm, is ignored.
            actuator: The new servo settings.
        """
        with self._views_lock:
            view = self._views.get(slot)

        if view is None or view.servo is None:
            return

        try:
            self.session.set_actuator(slot, actuator)
        except ValueError:
            return  # the arm was just removed

        view.servo.show(actuator)


    def _on_servo_edit(self, slot: int) -> None:
        """Apply an edited number in an arm's Servo box (skipped while ``show`` rewrites them).

        Args:
            slot: Which arm's box changed.
        """
        with self._views_lock:
            view = self._views.get(slot)

        if view is None or view.servo is None or view.servo.syncing:
            return

        self.set_servo(slot, view.servo.actuator())


    def rescan_policies(self) -> None:
        """Re-read the policies folder into every arm's dropdown, keeping each one's choice."""
        with self._views_lock:
            views = list(self._views.values())

        for view in views:
            self._refresh_dropdown(view)


    def _refresh_dropdown(self, view: ArmView) -> None:
        """Re-read the policies folder into one arm's dropdown and select what that arm runs.

        Args:
            view: The arm's view.
        """
        try:
            current = self.session.rig(view.slot).controller_name
        except ValueError:
            return  # the arm was just removed

        # Keep the running choice listed even if its file is gone: viser would otherwise jump
        # the dropdown to the first option, and that would switch the arm to "naive".
        options = controller_choices(self.session.policies_dir)

        if current not in options:
            options.append(current)

        view.dropdown.options = options
        view.dropdown.value = current


    def toggle_pause(self) -> None:
        """Pause or resume the simulation, and relabel the button to match."""
        paused = not self.session.paused
        self.session.set_paused(paused)
        self.pause.label = "Resume" if paused else "Pause"


    def toggle_gripper(self) -> None:
        """Open or close the gripper (ignored while paused), and relabel the button to match."""
        self.session.toggle_gripper()
        self._label_gripper()


    def reset_to_rest(self) -> None:
        """The reset button: every arm back to rest (closing the gripper), or, next to the real
        arm, every sim arm to the real arm's pose."""
        if self.session.real:
            self.session.snap_sims_to_real()
            return

        self.session.reset_to_rest()
        self._label_gripper()


    def _label_gripper(self) -> None:
        """Name the gripper button after what the next press will do."""
        self.gripper.label = "Close gripper" if self.session.gripper_open else "Open gripper"


    def set_keep_level(self) -> None:
        """Ask for a level gripper along the path: pitch 0 at full weight."""
        self.pitch.value = 0
        self.w_pitch.value = weight_label(1.0)


    def face_the_arm(self) -> None:
        """Turn the plane gizmo so the shape is in the vertical plane facing the base."""
        self.plane_gizmo.wxyz = facing_wxyz(np.asarray(self.plane_gizmo.position))
        self.push_goal()


    # --- actions for the gamepad (pad.py) -----------------------------------------------------
    #
    # Each one changes widgets or gizmos exactly as a click or drag would, then runs the same
    # handler. The handlers are called directly: viser doesn't reliably fire on_update for
    # changes made from the server side, and running a handler twice is harmless.

    def cycle_controller(self, cycle: list[str]) -> None:
        """Switch arm 1 to the controller after its current one in ``cycle`` (wrapping round).

        If the current controller isn't in the list, the first entry is next. A choice that
        can't be used is refused like a dropdown pick: the dropdown snaps back, with a message.

        Args:
            cycle: Controller choices, e.g. ["naive", "tuned", "fitted", "v24.npz"] (see pad.pad_cycle).
        """
        current = self.session.rig(0).controller_name
        position = cycle.index(current) + 1 if current in cycle else 0

        self.controller.value = cycle[position % len(cycle)]
        self._on_controller_change(0)


    def next_preset(self) -> None:
        """Advance to the next orientation preset (position -> level -> full) and apply it.

        Sets the pitch and roll weight dropdowns from PRESET_WEIGHTS. "level" also turns the goal
        to pitch 0: the target gizmo in Target mode (keeping its roll), the pitch slider in
        Trajectory mode.
        """
        self.preset = next_preset(self.preset)
        w_pitch, w_roll = PRESET_WEIGHTS[self.preset]
        self.w_pitch.value = weight_label(w_pitch)
        self.w_roll.value = weight_label(w_roll)

        if self.preset == "level" and self.mode.value == "Trajectory":
            self.pitch.value = 0
        elif self.preset == "level":
            pos, _, roll = self._target_gizmo_pose()
            self.target_gizmo.wxyz = matrix_to_wxyz(rotation_from_pitch_roll(pos, 0.0, roll))

        self.push_goal()


    def step_speed(self, direction: int) -> None:
        """Move the speed slider one gamepad step (0.1) up (+1) or down (-1), within 0.1..1.

        Args:
            direction: +1 or -1.
        """
        self.speed.value = change_speed(float(self.speed.value), direction)
        self.push_goal()


    def toggle_mode(self) -> None:
        """Switch between Target and Trajectory mode."""
        mode = MODES[1] if self.mode.value == MODES[0] else MODES[0]
        self.mode.value = mode
        self.set_mode(mode)


    def nudge_goal(self, axes: dict, dt: float) -> None:
        """Move the goal by one tick of stick input (see ``so101ik.gamepad.integrate``).

        Target mode moves the target gizmo (position, pitch and roll): with orientation assist
        on, the left stick steers in polar coordinates about the base; off, along x and y.
        Trajectory mode moves the
        path centre (the plane gizmo) and the pitch and roll sliders (whole degrees, the
        sliders' step). The position is not limited (see ``integrate``).

        Args:
            axes: Stick and trigger values (see ``gamepad.Gamepad.poll``).
            dt: Tick length, s.
        """
        if self.mode.value == "Trajectory":
            self._nudge_path(axes, dt)
        elif self.assist.value:
            self._nudge_target(axes, dt)
        else:
            self._nudge_target_raw(axes, dt)

        self.push_goal()


    def _target_gizmo_pose(self) -> tuple[np.ndarray, float, float]:
        """The target gizmo as (position shape (3,) metres, pitch rad, roll rad)."""
        pos = np.array(self.target_gizmo.position, dtype=float)
        rotation = quat_to_matrix(np.array(self.target_gizmo.wxyz, dtype=float))
        pitch, roll = pitch_roll_from_rotation(rotation, pos)

        return pos, pitch, roll


    def _setpoint(self, pos: np.ndarray, pitch: float, roll: float) -> Setpoint:
        """A gamepad Setpoint at this pose, with the panel's preset and speed."""
        return Setpoint(pos=pos, pitch=pitch, roll=roll, preset=self.preset,
                        speed=float(self.speed.value))


    def _nudge_target(self, axes: dict, dt: float) -> None:
        """Target-mode half of ``nudge_goal`` with orientation assist on: move and turn the
        target gizmo. The left stick steers in polar coordinates about the base (up/down =
        out/in along the radius, left/right = swing along the arc), so the gizmo, which is kept
        facing out from the base, moves the way it points.
        """
        pos, pitch, roll = self._target_gizmo_pose()
        moved = integrate(self._setpoint(pos, pitch, roll), axes, dt, self.session.kin, polar=True)

        self.target_gizmo.position = moved.pos
        rotation = rotation_from_pitch_roll(moved.pos, moved.pitch, moved.roll)
        self.target_gizmo.wxyz = matrix_to_wxyz(rotation)


    def _nudge_target_raw(self, axes: dict, dt: float) -> None:
        """``_nudge_target`` with orientation assist off: the sticks move the gizmo's position
        along the base frame's x, y and z (Cartesian), and turn its rotation about its own axes
        only when the right stick asks, with no limits.
        """
        pos, pitch, roll = self._target_gizmo_pose()
        moved = integrate(self._setpoint(pos, pitch, roll), axes, dt, self.session.kin)
        self.target_gizmo.position = moved.pos

        dpitch, droll = stick_turn(axes, dt)

        if dpitch == 0.0 and droll == 0.0:
            return

        rotation = quat_to_matrix(np.array(self.target_gizmo.wxyz, dtype=float))
        self.target_gizmo.wxyz = matrix_to_wxyz(turn_rotation(rotation, dpitch, droll))


    def _nudge_path(self, axes: dict, dt: float) -> None:
        """Trajectory-mode half of ``nudge_goal``: move the plane gizmo, turn the path's sliders."""
        pos = np.array(self.plane_gizmo.position, dtype=float)
        pitch = float(np.deg2rad(self.pitch.value))
        roll = float(np.deg2rad(self.roll.value))
        moved = integrate(self._setpoint(pos, pitch, roll), axes, dt, self.session.kin)

        self.plane_gizmo.position = moved.pos
        self.pitch.value = round(float(np.rad2deg(moved.pitch)))
        self.roll.value = round(float(np.rad2deg(moved.roll)))


    # --- drawing every tick -------------------------------------------------------------------

    def draw(self) -> None:
        """Move every arm and trail and the target dot to the latest sim state; refresh the readout.

        Called by the sim loop after every tick. All scene changes go out in one batch. An arm
        being added or removed right now can be in the frame without a view, or have a view but
        no longer be in the frame; either way it is simply skipped this time.
        """
        frame = self.session.frame(self._geom_ids)

        with self._views_lock, self.server.atomic():
            for arm in frame.arms:
                view = self._views.get(arm.slot)

                if view is not None:
                    self._draw_arm(view, arm)

            self._target_dot.position = frame.target.pos

        self._ticks_drawn += 1

        if self._ticks_drawn % READOUT_EVERY == 0:
            self._readout.content = self.readout_markdown(frame.target)


    def _draw_arm(self, view: ArmView, arm: ArmFrame) -> None:
        """Move one arm's meshes and update its trail (hidden until there are two points to join).

        Args:
            view: The arm's handles.
            arm: Its geom poses and trail this frame.
        """
        for row, handle in enumerate(view.meshes):
            handle.position = arm.geom_positions[row]
            handle.wxyz = arm.geom_wxyzs[row]

        if len(arm.trail) < 2:
            view.trail.visible = False
            return

        trail = pad_front(arm.trail, TRAIL_POINTS)
        view.trail.points = line_segments(trail)
        view.trail.visible = True


    def readout_markdown(self, target: Target) -> str:
        """The readout text: the run state, then a table with one row per arm.

        Columns: arm, controller, position error (mm), pitch and roll error (deg, with the goal's
        weights in the header) and direction flips per joint per second (chatter).

        Args:
            target: The current target (its weights are shown next to the angle errors).

        Returns:
            Markdown.
        """
        status = self.session.status()
        state = "paused" if status.paused else f"running, {status.tick_hz:.0f} / {CONTROL_HZ} Hz"

        if status.read_failures is not None:
            state += f", read failures: {status.read_failures}"

        header = (
            f"| arm | controller | pos mm | pitch deg (w {target.w_pitch:g}) "
            f"| roll deg (w {target.w_roll:g}) | flips/s |"
        )
        lines = [
            f"**{state}**",
            "",
            header,
            "|---|---|---|---|---|---|",
        ]

        for row in status.rigs:
            cells = [
                arm_label(row.slot),
                row.controller,
                f"{row.pos_err_mm:.1f}",
                f"{row.pitch_err_deg:+.1f}",
                f"{row.roll_err_deg:+.1f}",
                f"{row.flips_per_s:.1f}",
            ]
            lines.append("| " + " | ".join(cells) + " |")

        return "\n".join(lines)


    def stop(self) -> None:
        """Shut the server down."""
        self.server.stop()
