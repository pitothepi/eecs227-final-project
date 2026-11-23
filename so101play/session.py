"""The running simulation behind the playground: one arm, one controller, one target stream.

A ``Session`` owns a headless ``SimArm``, the commanded joints ``q_cmd``, the chosen controller
and a target function ``target_fn(t) -> Target``. Each ``tick()`` is one control tick, exactly as
in ``so101ik/loop.py``::

    dq    = controller.step(q, q_cmd, target)
    q_cmd = apply_dq(q_cmd, dq, kin)        # dq goes onto the *command*, never onto measured q
    arm.write_q_cmd(q_cmd)                  # physics advances 1 / CONTROL_HZ seconds

What makes it a playground is that you can change things while it runs: swap the controller,
give a new target stream, pause, or teleport back to rest. Only "reset to rest" restarts
anything; the other changes keep ``q_cmd`` and the arm exactly where they are.

The browser GUI calls these methods from its own threads while ``run_realtime`` ticks in
another, so every public method takes ``self.lock`` first.

Read next: ``gui.py`` (the browser side).
"""

import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from so101ik.arm import CONTROL_HZ
from so101ik.controllers import DLS_PRESETS, Controller, DLSController, PolicyController, apply_dq
from so101ik.kinematics import HOME_Q, Kinematics, Target
from so101ik.sim import SimArm
from so101ik.trajectories import TargetFn
from so101play.meshes import geom_poses

#: Where the arm starts and where "Reset to rest" puts it: the project's mid-workspace HOME_Q
#: (gripper ~22 cm forward, 15 cm up, tilted 30 deg down). There's no folded-up "sleep" pose in
#: the project, and HOME_Q is where every test, trace and benchmark starts.
REST_Q = HOME_Q.copy()

#: How many recent gripper positions the trail shows (ticks). 45 = 1.5 s at 30 Hz. Longer =
#: more history on screen but more clutter.
TRAIL_POINTS = 45

#: A joint step smaller than this (radians per tick) has no meaningful direction, so it can't
#: "flip". Lower = the flip counter also catches tiny jitter; higher = only big reversals count.
FLIP_MIN_STEP = np.deg2rad(0.05)


def find_policies(policies_dir: Path) -> list[str]:
    """File names of the exported policies in a folder.

    Args:
        policies_dir: Folder to scan (need not exist).

    Returns:
        Sorted ``*.npz`` file names, e.g. ``["v1.npz", "v7a.npz"]``; empty if the folder is missing.
    """
    if not policies_dir.is_dir():
        return []

    return sorted(path.name for path in policies_dir.glob("*.npz"))


def controller_choices(policies_dir: Path) -> list[str]:
    """Everything the controller dropdown offers: the DLS presets, then every policy file.

    Args:
        policies_dir: Folder holding exported policies.

    Returns:
        E.g. ``["naive", "tuned", "v1.npz", "v7a.npz"]``.
    """
    return list(DLS_PRESETS) + find_policies(policies_dir)


def build_controller(choice: str, kin: Kinematics, policies_dir: Path) -> Controller:
    """Make the controller for a dropdown choice.

    Args:
        choice: A DLS preset name ("naive", "tuned") or a policy file name in policies_dir.
        kin: Robot kinematics.
        policies_dir: Folder holding exported policies.

    Returns:
        A fresh controller (already in its reset state).

    Raises:
        FileNotFoundError: If choice is a policy file that doesn't exist.
        ValueError: If the policy can't run with this code (e.g. an export from an older
            observation layout whose sizes don't match).
    """
    if choice in DLS_PRESETS:
        return DLSController(kin, preset=choice)

    path = policies_dir / choice

    if not path.is_file():
        raise FileNotFoundError(f"no policy file {path}")

    controller = PolicyController(kin, path)

    # Try one step now, so a mismatched file fails here (where the GUI can say so) instead of
    # crashing the running simulation on its next tick.
    rest_pos, _ = kin.fk(REST_Q)

    try:
        controller.step(REST_Q, REST_Q, Target(pos=rest_pos))
    except (ValueError, KeyError) as error:
        raise ValueError(f"policy {choice} doesn't fit this code: {error}") from error

    controller.reset()

    return controller


def count_sign_flips(prev_dq: np.ndarray, dq: np.ndarray, min_step: float = FLIP_MIN_STEP) -> int:
    """How many joints reversed direction between two consecutive steps.

    Frequent flips are chatter: the controller dithering back and forth, typical of the naive
    pseudo-inverse near a singularity.

    Args:
        prev_dq: Previous joint step, shape (5,), radians.
        dq: This joint step, shape (5,), radians.
        min_step: Steps smaller than this (radians) don't count as having a direction.

    Returns:
        Number of joints whose step changed sign, 0..5.
    """
    both_moving = (np.abs(prev_dq) >= min_step) & (np.abs(dq) >= min_step)
    reversed_direction = np.sign(prev_dq) != np.sign(dq)

    return int(np.sum(both_moving & reversed_direction))


@dataclass
class Status:
    """What the live readout shows.

    Attributes:
        controller: The controller's dropdown name.
        paused: Whether the simulation is paused.
        pos_err_mm: Distance from gripper to target, millimetres.
        pitch_err_deg: Pitch error (target - actual), degrees.
        roll_err_deg: Roll error (target - actual), degrees.
        joint_speed_deg_s: Fastest commanded joint speed last tick, degrees per second.
        flips_per_s: Joint direction reversals per second over the last second (chatter).
        tick_hz: Measured control ticks per second (should be close to CONTROL_HZ).
    """

    controller: str
    paused: bool
    pos_err_mm: float
    pitch_err_deg: float
    roll_err_deg: float
    joint_speed_deg_s: float
    flips_per_s: float
    tick_hz: float


@dataclass
class Frame:
    """Everything the 3D view draws, copied out under the lock.

    Attributes:
        geom_positions: Positions of the requested geoms, shape (N, 3), metres.
        geom_wxyzs: Their rotations as quaternions, shape (N, 4), (w, x, y, z).
        trail: Recent gripper positions, oldest first, shape (M, 3), metres, M <= TRAIL_POINTS.
        target: The target of the last tick.
    """

    geom_positions: np.ndarray
    geom_wxyzs: np.ndarray
    trail: np.ndarray
    target: Target


class Session:
    """The live simulation: arm, commanded joints, controller and target stream.

    Attributes:
        lock: Held by every public method; the GUI and the sim loop run in different threads.
        arm: The simulated arm (headless).
        kin: Its kinematics.
        q_cmd: Commanded joint angles, shape (5,), radians.
        t: Session clock, seconds of simulated time since launch or the last reset.
        controller_name: Dropdown name of the current controller.
        controller: The current controller.
        target: The target used on the last tick (or the starting hold target).
        trail: Recent gripper positions, each shape (3,), metres.
        paused: When True, tick() does nothing.
    """

    def __init__(self, policies_dir: Path, controller: str = "tuned"):
        """Start at rest, holding still, with the given controller.

        Args:
            policies_dir: Folder holding exported policies (for policy controller choices).
            controller: Initial controller choice (see ``controller_choices``).
        """
        self.lock = threading.Lock()
        self.policies_dir = Path(policies_dir)
        self.arm = SimArm(q0=REST_Q)
        self.kin = self.arm.kin
        self.controller_name = controller
        self.controller = build_controller(controller, self.kin, self.policies_dir)
        self.paused = False
        self.t = 0.0

        # Start by holding the gripper where it is (position only), so nothing moves at launch.
        rest_pos, _ = self.kin.fk(REST_Q)
        self.set_target(Target(pos=rest_pos))

        self.trail = deque(maxlen=TRAIL_POINTS)
        self._tick_times = deque(maxlen=CONTROL_HZ)
        self.reset_to_rest()


    def set_controller(self, choice: str) -> None:
        """Switch controller on the fly. The arm and q_cmd carry on from where they are.

        Args:
            choice: A name from ``controller_choices``.

        Raises:
            FileNotFoundError: If choice is a policy file that no longer exists.
        """
        controller = build_controller(choice, self.kin, self.policies_dir)

        with self.lock:
            controller.reset()  # a fresh start: no stale previous action from another run
            self.controller = controller
            self.controller_name = choice
            self._prev_dq = np.zeros(5)


    def set_target_fn(self, target_fn: TargetFn) -> None:
        """Follow a new target stream from the next tick. Nothing is reset; the clock runs on.

        Args:
            target_fn: Target as a function of the session clock, seconds.
        """
        with self.lock:
            self.target_fn = target_fn
            self.target = target_fn(self.t)


    def set_target(self, target: Target) -> None:
        """Hold a single fixed target from the next tick (a constant target stream).

        Args:
            target: The goal.
        """
        self.set_target_fn(lambda t: target)


    def set_paused(self, paused: bool) -> None:
        """Pause or resume the simulation.

        Args:
            paused: True to freeze, False to run.
        """
        with self.lock:
            self.paused = paused
            self._tick_times.clear()  # the tick-rate readout restarts after a pause


    def reset_to_rest(self) -> None:
        """Teleport the arm to REST_Q, command REST_Q, and clear the controller's memory and trail."""
        with self.lock:
            self.arm.reset(REST_Q)
            self.q_cmd = REST_Q.copy()
            self.t = 0.0
            self.controller.reset()

            # Readout history.
            self.trail.clear()
            self._flips = deque(maxlen=CONTROL_HZ)
            self._prev_dq = np.zeros(5)
            self._last_dq = np.zeros(5)


    def tick(self) -> bool:
        """Run one control tick (unless paused): read joints, step the controller, command, simulate.

        Returns:
            True if the simulation advanced, False if paused.
        """
        with self.lock:
            if self.paused:
                return False

            # The control tick itself, as in so101ik/loop.py.
            self.target = self.target_fn(self.t)
            q = self.arm.read_q()
            dq = self.controller.step(q, self.q_cmd, self.target)
            self.q_cmd = apply_dq(self.q_cmd, dq, self.kin)
            self.arm.write_q_cmd(self.q_cmd)
            self.t += 1.0 / CONTROL_HZ

            # Bookkeeping for the readout and the trail.
            self._flips.append(count_sign_flips(self._prev_dq, dq))
            self._prev_dq = dq
            self._last_dq = dq
            self.trail.append(self.arm.site_pos())
            self._tick_times.append(time.perf_counter())

            return True


    def status(self) -> Status:
        """A snapshot of the live readout numbers.

        Returns:
            The Status (errors are measured at the current joints, against the last target).
        """
        with self.lock:
            err = self.kin.pose_error(self.arm.read_q(), self.target)
            flips_per_s = sum(self._flips) * CONTROL_HZ / max(len(self._flips), 1)

            return Status(
                controller=self.controller_name,
                paused=self.paused,
                pos_err_mm=float(1000 * np.linalg.norm(err[:3])),
                pitch_err_deg=float(np.rad2deg(err[3])),
                roll_err_deg=float(np.rad2deg(err[4])),
                joint_speed_deg_s=float(np.rad2deg(np.max(np.abs(self._last_dq))) * CONTROL_HZ),
                flips_per_s=float(flips_per_s),
                tick_hz=self._tick_hz(),
            )


    def _tick_hz(self) -> float:
        """Measured ticks per second over the last second of ticks (0 if too few to tell)."""
        if len(self._tick_times) < 2:
            return 0.0

        elapsed = self._tick_times[-1] - self._tick_times[0]

        return (len(self._tick_times) - 1) / elapsed if elapsed > 0 else 0.0


    def frame(self, geom_ids: list[int]) -> Frame:
        """Copy out what the 3D view needs to draw this instant.

        Args:
            geom_ids: The geoms whose poses to report (from ``meshes.visual_geom_meshes``).

        Returns:
            The Frame.
        """
        with self.lock:
            positions, wxyzs = geom_poses(self.arm.data, geom_ids)
            trail = np.array(self.trail).reshape(-1, 3)

            return Frame(positions, wxyzs, trail, self.target)


def run_realtime(session: Session, stop: threading.Event, on_tick=None) -> None:
    """Tick a session at CONTROL_HZ in real time until ``stop`` is set (run it in a thread).

    Like ``so101ik.loop.run_loop``: if a tick runs late by more than a whole tick (a slow frame,
    the computer busy), the schedule restarts from now instead of racing to catch up.

    Args:
        session: The session to drive.
        stop: Set this event to end the loop.
        on_tick: Optional callback with no arguments, called after every loop iteration (also
            while paused), e.g. to redraw the scene.
    """
    period = 1.0 / CONTROL_HZ
    next_time = time.perf_counter()

    while not stop.is_set():
        session.tick()

        if on_tick is not None:
            on_tick()

        # Sleep until the next tick is due (stop.wait returns early if stop is set).
        next_time += period
        delay = next_time - time.perf_counter()

        if delay > 0:
            stop.wait(delay)
        elif delay < -period:
            next_time = time.perf_counter()
