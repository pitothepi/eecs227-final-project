"""The running simulation behind the playground: one or more arms chasing one target stream.

Each arm is a ``Rig``: its own headless ``SimArm``, commanded joints ``q_cmd`` and controller.
A ``Session`` owns the rigs plus everything they share: the target function
``target_fn(t) -> Target``, the session clock, pause, and a lock. Each ``tick()`` computes the
target once and then runs one control tick on every rig, exactly as in ``so101ik/loop.py``::

    dq    = controller.step(q, q_cmd, target)
    q_cmd = apply_dq(q_cmd, dq, kin)        # dq goes onto the *command*, never onto measured q
    arm.write_q_cmd(q_cmd)                  # physics advances 1 / CONTROL_HZ seconds

Several arms make side-by-side comparisons possible: e.g. tuned DLS and a policy on the very
same circle. The arms don't touch each other (each has its own physics); the GUI just draws them
on top of one another.

What makes it a playground is that you can change things while it runs: add or remove an arm,
swap an arm's controller, give a new target stream, pause, or teleport back to rest. Only
"reset to rest" restarts anything; the other changes keep each arm and its ``q_cmd`` exactly
where they are.

A session can also drive the **real arm** (``real_arm=``): it is always the first arm, can't
be teleported ("reset to rest" is refused), and the session starts paused (resuming is the
go-ahead to move). Targets are not limited to any workspace: a goal below the table or inside
the base is passed to the controller as given, and only the joint limits (``apply_dq``) bound
the command.

Next to the real arm you can add simulated arms, each with its own controller and servos, if
MuJoCo is installed (``sim_available``): they start at the real arm's pose, and
``snap_sims_to_real`` puts them back there. That shows, live, how the sim's prediction of a
controller drifts from the hardware. Without MuJoCo (e.g. on Windows on ARM) the real arm
simply runs alone: nothing here imports MuJoCo until a sim arm is built.

The browser GUI calls these methods from its own threads while ``run_realtime`` ticks in
another, so every public ``Session`` method takes ``self.lock`` first. ``Rig`` methods don't
lock: only the session calls them, already holding the lock.

Read next: ``gui.py`` (the browser side).
"""

import importlib.util
import threading
import time
import zipfile
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from so101ik.actuator import FITTED_ACTUATOR, Actuator
from so101ik.arm import CONTROL_HZ, Arm
from so101ik.controllers import DLS_PRESETS, Controller, DLSController, PolicyController, apply_dq
from so101ik.kinematics import HOME_Q, JOINT_NAMES, Kinematics, Target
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

#: Most arms a session runs at once. Each arm is a full physics simulation, so more arms = a
#: slower tick (and a more cluttered picture); 4 keeps 30 Hz easily.
MAX_ARMS = 4

#: Number of controlled joints. Flips per second are averaged over them (per joint), like the
#: training log's eval ``flips_per_s``.
N_JOINTS = len(JOINT_NAMES)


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
        E.g. ``["naive", "tuned", "fitted", "v1.npz", "v7a.npz"]``.
    """
    return list(DLS_PRESETS) + find_policies(policies_dir)


def build_controller(choice: str, kin: Kinematics, policies_dir: Path) -> Controller:
    """Make the controller for a dropdown choice.

    Args:
        choice: A DLS preset name ("naive", "tuned", "fitted") or a policy file name in policies_dir.
        kin: Robot kinematics.
        policies_dir: Folder holding exported policies.

    Returns:
        A fresh controller (already in its reset state).

    Raises:
        FileNotFoundError: If choice is a policy file that doesn't exist.
        ValueError: If the policy file can't be read (truncated, incomplete) or can't run with
            this code (e.g. an export from an older observation layout whose sizes don't match).
    """
    if choice in DLS_PRESETS:
        return DLSController(kin, preset=choice)

    path = policies_dir / choice

    if not path.is_file():
        raise FileNotFoundError(f"no policy file {path}")

    # A file can be unreadable as well as mismatched: half-written while training exports it
    # (BadZipFile, EOFError), missing arrays (KeyError), or deleted a moment ago (OSError).
    # All become ValueError, which the GUI turns into a message instead of a crash.
    try:
        controller = PolicyController(kin, path)
    except (KeyError, OSError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"can't read policy {choice}: {error}") from error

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
class RigStatus:
    """One arm's row of the live readout.

    Attributes:
        slot: Which arm (0 = the first arm; also picks its colour in the GUI).
        controller: The controller's dropdown name.
        pos_err_mm: Distance from gripper to target, millimetres.
        pitch_err_deg: Pitch error (target - actual), degrees.
        roll_err_deg: Roll error (target - actual), degrees.
        joint_speed_deg_s: Fastest commanded joint speed last tick, degrees per second.
        flips_per_s: Direction reversals per joint per second over the last second (chatter):
            total reversals / N_JOINTS / seconds.
    """

    slot: int
    controller: str
    pos_err_mm: float
    pitch_err_deg: float
    roll_err_deg: float
    joint_speed_deg_s: float
    flips_per_s: float


@dataclass
class Status:
    """What the live readout shows.

    Attributes:
        paused: Whether the simulation is paused.
        tick_hz: Measured control ticks per second (should be close to CONTROL_HZ).
        rigs: One row per arm, in slot order.
        read_failures: Real arm only: serial reads that failed twice in a row so far (the
            last good reading was used instead). None in the sim.
    """

    paused: bool
    tick_hz: float
    rigs: list[RigStatus]
    read_failures: int | None = None


@dataclass
class ArmFrame:
    """What the 3D view draws for one arm.

    Attributes:
        slot: Which arm.
        geom_positions: Positions of the requested geoms, shape (N, 3), metres.
        geom_wxyzs: Their rotations as quaternions, shape (N, 4), (w, x, y, z).
        trail: Recent gripper positions, oldest first, shape (M, 3), metres, M <= TRAIL_POINTS.
    """

    slot: int
    geom_positions: np.ndarray
    geom_wxyzs: np.ndarray
    trail: np.ndarray


@dataclass
class Frame:
    """Everything the 3D view draws, copied out under the lock.

    Attributes:
        target: The target of the last tick (shared by all arms).
        arms: One entry per arm, in slot order.
    """

    target: Target
    arms: list[ArmFrame]


def sim_available() -> bool:
    """Whether simulated arms can be built here: True if MuJoCo is installed.

    Checked without importing MuJoCo, so a real-arm session on a machine without it (Windows
    on ARM) never tries to load it.
    """
    try:
        return importlib.util.find_spec("mujoco") is not None
    except (ImportError, ValueError):
        return False


def make_sim_arm(actuator: Actuator = FITTED_ACTUATOR):
    """A new headless simulated arm at rest.

    MuJoCo is imported here, not at the top of the module, so a real-arm session never needs it.

    Args:
        actuator: How its servos respond (see so101ik/actuator.py).

    Returns:
        The SimArm.
    """
    from so101ik.sim import SimArm

    return SimArm(q0=REST_Q, actuator=actuator)


class Rig:
    """One arm: the arm itself, commanded joints, controller, trail and readout history.

    Not thread-safe on its own: the owning ``Session`` calls it while holding its lock.

    Attributes:
        slot: Which arm, 0..MAX_ARMS-1 (0 = the first arm, which can't be removed).
        arm: The arm it drives: a headless SimArm, or the real arm.
        real: True when ``arm`` is the real arm.
        kin: Its kinematics.
        q: The last measured joint angles, shape (5,), radians (what the drawing, trail and
            readout use, so the real arm is read once per tick).
        q_cmd: Commanded joint angles, shape (5,), radians.
        gripper: The last measured gripper jaw angle, radians (for the drawing).
        controller_name: Dropdown name of the current controller.
        controller: The current controller.
        trail: Recent gripper positions, each shape (3,), metres.
    """

    def __init__(self, slot: int, choice: str, policies_dir: Path, arm: Arm | None = None,
                 actuator: Actuator = FITTED_ACTUATOR):
        """Build an arm with the chosen controller: a sim arm at rest, or the given real arm.

        Args:
            slot: Which arm this is (see ``slot`` above).
            choice: Controller choice (see ``controller_choices``).
            policies_dir: Folder holding exported policies.
            arm: An enabled real arm to drive, or None for a new headless SimArm at rest.
            actuator: Servo model of a new sim arm (ignored for the real arm).

        Raises:
            FileNotFoundError: If choice is a policy file that doesn't exist.
            ValueError: If the policy can't run with this code.
        """
        self.slot = slot
        self.real = arm is not None
        self.arm = arm if self.real else make_sim_arm(actuator)
        self.kin = Kinematics() if self.real else self.arm.kin
        self.controller_name = choice
        self.controller = build_controller(choice, self.kin, Path(policies_dir))
        self.trail = deque(maxlen=TRAIL_POINTS)

        if not self.real:
            self.reset_to_rest()
            return

        # The real arm stays exactly where it is: the first command is the measured pose.
        self.q = self.arm.read_q()
        self.gripper = self.arm.read_gripper()
        self.q_cmd = self.q.copy()
        self._clear_history()


    def use_controller(self, choice: str, controller: Controller) -> None:
        """Swap in an already-built controller. The arm and q_cmd carry on from where they are.

        Args:
            choice: Its dropdown name.
            controller: The controller (from ``build_controller``).
        """
        controller.reset()  # a fresh start: no stale previous action from another run
        self.controller = controller
        self.controller_name = choice
        self._prev_dq = np.zeros(N_JOINTS)


    def reset_to_rest(self) -> None:
        """Teleport to REST_Q, command REST_Q, clear the controller's memory and the trail.

        Raises:
            RuntimeError: On the real arm (a jump to rest would be a full-speed move).
        """
        self.reset_to(REST_Q)


    def reset_to(self, q: np.ndarray) -> None:
        """Teleport to q, at rest, command q, clear the controller's memory and the trail.

        Args:
            q: Joint angles, shape (5,), radians.

        Raises:
            RuntimeError: On the real arm (a jump would be a full-speed move).
        """
        if self.real:
            raise RuntimeError("the real arm can't be teleported")

        self.arm.reset(q)
        self.q = self.arm.read_q()
        self.gripper = self.arm.read_gripper()
        self.q_cmd = np.array(q, dtype=float)
        self.controller.reset()
        self._clear_history()


    def _clear_history(self) -> None:
        """Forget the trail and the readout's step history."""
        self.trail.clear()
        self._flips = deque(maxlen=CONTROL_HZ)  # flips on each of the last CONTROL_HZ ticks
        self._prev_dq = np.zeros(N_JOINTS)
        self._last_dq = np.zeros(N_JOINTS)


    def step(self, target: Target) -> None:
        """One control tick: read joints, step the controller, command, simulate 1 / CONTROL_HZ s.

        Args:
            target: The goal for this tick (the same one every arm gets).
        """
        # The control tick itself, as in so101ik/loop.py.
        q = self.arm.read_q()
        dq = self.controller.step(q, self.q_cmd, target)
        self.q_cmd = apply_dq(self.q_cmd, dq, self.kin)
        self.arm.write_q_cmd(self.q_cmd)

        # The pose to draw and measure. In the sim, reading again after the physics step is
        # free and shows where the arm got to. On the real arm, reuse this tick's reading:
        # each read is a serial round trip, and one per tick is the budget.
        self.q = q if self.real else self.arm.read_q()
        self.gripper = self.arm.read_gripper()

        # Bookkeeping for the readout and the trail.
        self.record_step(dq)
        self.trail.append(self.kin.fk(self.q)[0])


    def record_step(self, dq: np.ndarray) -> None:
        """Remember a joint step for the speed and chatter readout.

        Args:
            dq: The step the controller just took, shape (5,), radians.
        """
        self._flips.append(count_sign_flips(self._prev_dq, dq))
        self._prev_dq = dq
        self._last_dq = dq


    def status(self, target: Target) -> RigStatus:
        """This arm's readout row.

        Args:
            target: The target to measure errors against (the session's last target).

        Returns:
            The RigStatus (errors are measured at the current joints).
        """
        err = self.kin.pose_error(self.q, target)

        # Flips per tick, averaged over the window, times ticks per second, per joint.
        ticks_seen = max(len(self._flips), 1)
        flips_per_s = sum(self._flips) * CONTROL_HZ / ticks_seen / N_JOINTS

        fastest_step = np.max(np.abs(self._last_dq))

        return RigStatus(
            slot=self.slot,
            controller=self.controller_name,
            pos_err_mm=float(1000 * np.linalg.norm(err[:3])),
            pitch_err_deg=float(np.rad2deg(err[3])),
            roll_err_deg=float(np.rad2deg(err[4])),
            joint_speed_deg_s=float(np.rad2deg(fastest_step) * CONTROL_HZ),
            flips_per_s=float(flips_per_s),
        )


    def frame(self, geom_ids: list[int]) -> ArmFrame:
        """Copy out this arm's geom poses and trail.

        Args:
            geom_ids: The geoms whose poses to report (from ``meshes.visual_geom_meshes``).

        Returns:
            The ArmFrame.
        """
        positions, wxyzs = geom_poses(self.q, geom_ids, gripper=self.gripper)
        trail = np.array(self.trail).reshape(-1, 3)

        return ArmFrame(self.slot, positions, wxyzs, trail)


class Session:
    """The live simulation: the arms, plus the target stream, clock and pause they share.

    Attributes:
        lock: Held by every public method; the GUI and the sim loop run in different threads.
        policies_dir: Folder holding exported policies.
        real: True when the session drives the real arm (the first arm; never teleported).
        sim_available: Whether simulated arms can be added (MuJoCo is installed). Always True
            without a real arm, since the sim session already runs one.
        rigs: The arms, in slot order. rigs[0] is always the first arm (slot 0).
        kin: Robot kinematics (the same for every arm).
        t: Session clock, seconds of simulated time since launch or the last reset.
        target_fn: The target stream, a function of t.
        target: The target used on the last tick (or the starting hold target).
        paused: When True, tick() does nothing. A real-arm session starts paused.
        gripper_open: Whether the last toggle asked for open grippers. False until the first
            toggle (the arms then still hold their starting gripper position).
    """

    def __init__(self, policies_dir: Path, controller: str = "tuned", real_arm: Arm | None = None,
                 actuator: Actuator = FITTED_ACTUATOR):
        """Start with one arm holding still, with the given controller.

        Args:
            policies_dir: Folder holding exported policies (for policy controller choices).
            controller: The first arm's controller choice (see ``controller_choices``).
            real_arm: An enabled real arm to drive (it is held where it is), or None for a
                simulated arm at rest.
            actuator: Starting servo model of simulated arms (see so101ik/actuator.py): by
                default the one fitted to the real arm. Each arm's can be changed later.
        """
        self.lock = threading.Lock()
        self.policies_dir = Path(policies_dir)
        self.real = real_arm is not None
        self.sim_available = sim_available()
        self.actuator = actuator
        self.rigs = [Rig(0, controller, self.policies_dir, arm=real_arm, actuator=actuator)]
        self.kin = self.rigs[0].kin

        # The real arm starts paused: resuming is the user's go-ahead to move.
        self.paused = self.real
        self.t = 0.0
        self.gripper_open = False

        # Only one add_rig at a time, so the slot it picks stays free while the policy loads.
        self._add_lock = threading.Lock()

        # Start by holding the gripper where it is (position only), so nothing moves at launch.
        start_pos, _ = self.kin.fk(self.rigs[0].q_cmd)
        self.set_target(Target(pos=start_pos))

        self._tick_times = deque(maxlen=CONTROL_HZ)

        if not self.real:
            self.reset_to_rest()


    # --- the arms ---------------------------------------------------------------------------

    def add_rig(self, choice: str, actuator: Actuator | None = None) -> int:
        """Add a simulated arm, with its own controller, in the lowest free slot.

        It starts at rest, or next to the real arm at the real arm's pose. It joins in on the
        next tick (so while paused it waits where it started).

        Args:
            choice: Its controller choice (see ``controller_choices``).
            actuator: Its servo model, or None for the session's starting one.

        Returns:
            The new arm's slot.

        Raises:
            ValueError: If there are already MAX_ARMS arms, MuJoCo isn't installed (on the
                real arm), or the policy can't run with this code.
            FileNotFoundError: If choice is a policy file that doesn't exist.
        """
        if not self.sim_available:
            raise ValueError("simulated arms need MuJoCo, which isn't installed here")

        with self._add_lock:
            with self.lock:
                slot = self._free_slot()

            # Building loads a policy file and a simulation: slow, so done without the lock (the
            # sim keeps ticking meanwhile). If it raises, nothing has been added.
            servo = self.actuator if actuator is None else actuator
            rig = Rig(slot, choice, self.policies_dir, actuator=servo)

            with self.lock:
                if self.real:
                    rig.reset_to(self.rigs[0].q)  # start where the real arm is now

                if self.gripper_open:
                    rig.arm.set_gripper(True)

                self.rigs.append(rig)
                self.rigs.sort(key=lambda each: each.slot)

        return slot


    def remove_rig(self, slot: int) -> None:
        """Remove an arm. The others carry on untouched.

        Args:
            slot: Which arm (1..MAX_ARMS-1).

        Raises:
            ValueError: For slot 0 (the first arm stays) or a slot with no arm.
        """
        if slot == 0:
            raise ValueError("the first arm can't be removed")

        with self.lock:
            rig = self._find_rig(slot)
            self.rigs.remove(rig)


    def rig(self, slot: int) -> Rig:
        """The arm in a slot.

        Args:
            slot: Which arm.

        Returns:
            Its Rig. (Read it from the GUI thread only for display; the sim thread changes it.)

        Raises:
            ValueError: If no arm is in that slot.
        """
        with self.lock:
            return self._find_rig(slot)


    def set_controller(self, slot: int, choice: str) -> None:
        """Switch one arm's controller on the fly. The arm and its q_cmd carry on where they are.

        Args:
            slot: Which arm.
            choice: A name from ``controller_choices``.

        Raises:
            FileNotFoundError: If choice is a policy file that no longer exists.
            ValueError: If the policy can't run with this code, or no arm is in that slot (e.g.
                it was just removed). The arm keeps its old controller.
        """
        # Loading can be slow, so it happens before taking the lock.
        controller = build_controller(choice, self.kin, self.policies_dir)

        with self.lock:
            self._find_rig(slot).use_controller(choice, controller)


    def actuator_of(self, slot: int) -> Actuator:
        """The servo model of one simulated arm.

        Args:
            slot: Which arm.

        Returns:
            Its Actuator.

        Raises:
            ValueError: If no arm is in that slot, or it is the real arm (its servos are real).
        """
        with self.lock:
            rig = self._find_rig(slot)

            if rig.real:
                raise ValueError("the real arm's servos can't be changed")

            return rig.arm.actuator


    def set_actuator(self, slot: int, actuator: Actuator) -> None:
        """Change one simulated arm's servos on the fly. The arm carries on from where it is.

        Args:
            slot: Which arm.
            actuator: The new servo settings (see so101ik/actuator.py).

        Raises:
            ValueError: If no arm is in that slot, or it is the real arm.
        """
        with self.lock:
            rig = self._find_rig(slot)

            if rig.real:
                raise ValueError("the real arm's servos can't be changed")

            rig.arm.retune(actuator)


    def _free_slot(self) -> int:
        """The lowest slot with no arm in it. Call with the lock held.

        Raises:
            ValueError: If all MAX_ARMS slots are taken.
        """
        taken = {rig.slot for rig in self.rigs}

        for slot in range(MAX_ARMS):
            if slot not in taken:
                return slot

        raise ValueError(f"at most {MAX_ARMS} arms")


    def _find_rig(self, slot: int) -> Rig:
        """The arm in a slot. Call with the lock held.

        Raises:
            ValueError: If no arm is in that slot.
        """
        for rig in self.rigs:
            if rig.slot == slot:
                return rig

        raise ValueError(f"no arm in slot {slot}")


    # --- the shared goal, clock and pause -----------------------------------------------------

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
        """Pause or resume the simulation (every arm).

        Args:
            paused: True to freeze, False to run.
        """
        with self.lock:
            self.paused = paused
            self._tick_times.clear()  # the tick-rate readout restarts after a pause


    def toggle_gripper(self) -> None:
        """Open every arm's gripper, or close it if the last toggle opened it.

        Ignored while paused, so no motion is left waiting for the resume.
        """
        with self.lock:
            if self.paused:
                return

            self.gripper_open = not self.gripper_open

            for rig in self.rigs:
                rig.arm.set_gripper(self.gripper_open)


    def reset_to_rest(self) -> None:
        """Every arm back to rest (see ``Rig.reset_to_rest``), and the clock back to 0.

        Raises:
            RuntimeError: On the real arm (it can't be teleported; nothing is sent).
        """
        if self.real:
            raise RuntimeError("the real arm can't be teleported to rest")

        with self.lock:
            self.t = 0.0
            self.gripper_open = False  # the sim's reset puts the jaw back at 0

            for rig in self.rigs:
                rig.reset_to_rest()


    def snap_sims_to_real(self) -> None:
        """Teleport every simulated arm to the real arm's current pose, at rest.

        The real arm, the clock and the goal carry on untouched, so the sim arms set off
        again from exactly where the hardware is.

        Raises:
            RuntimeError: Without a real arm (use ``reset_to_rest``).
        """
        if not self.real:
            raise RuntimeError("there is no real arm to snap to")

        with self.lock:
            real_q = self.rigs[0].q

            for rig in self.rigs[1:]:
                rig.reset_to(real_q)


    def tick(self) -> bool:
        """Run one control tick on every arm unless paused, all against the same target.

        Returns:
            True if the simulation advanced, False if paused.
        """
        with self.lock:
            if self.paused:
                return False

            # One target per tick, shared: every arm chases exactly the same goal.
            self.target = self.target_fn(self.t)

            for rig in self.rigs:
                rig.step(self.target)

            self.t += 1.0 / CONTROL_HZ
            self._tick_times.append(time.perf_counter())

            return True


    # --- reading out --------------------------------------------------------------------------

    def status(self) -> Status:
        """A snapshot of the live readout numbers.

        Returns:
            The Status (errors are measured at the current joints, against the last target).
        """
        with self.lock:
            rows = [rig.status(self.target) for rig in self.rigs]
            failures = self.rigs[0].arm.read_failures if self.real else None

            return Status(paused=self.paused, tick_hz=self._tick_hz(), rigs=rows,
                          read_failures=failures)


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
            The Frame: the shared target, then each arm's poses and trail.
        """
        with self.lock:
            arms = [rig.frame(geom_ids) for rig in self.rigs]

            return Frame(target=self.target, arms=arms)


def run_realtime(session: Session, stop: threading.Event, on_tick=None, before_tick=None) -> None:
    """Tick a session at CONTROL_HZ in real time until ``stop`` is set (run it in a thread).

    Like ``so101ik.loop.run_loop``: if a tick runs late by more than a whole tick (a slow frame,
    the computer busy), the schedule restarts from now instead of racing to catch up.

    Args:
        session: The session to drive.
        stop: Set this event to end the loop.
        on_tick: Optional callback with no arguments, called after every loop iteration (also
            while paused), e.g. to redraw the scene.
        before_tick: Optional callback with no arguments, called before every loop iteration
            (also while paused, so a pad's Start can resume), e.g. to read the gamepad.
    """
    period = 1.0 / CONTROL_HZ
    next_time = time.perf_counter()

    while not stop.is_set():
        if before_tick is not None:
            before_tick()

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
