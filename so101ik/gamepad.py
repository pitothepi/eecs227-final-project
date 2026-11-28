"""Gamepad teleop: turn stick and trigger positions into a moving 5D setpoint for the controllers.

The setpoint is a gripper pose (x, y, z, pitch, roll) plus which orientation to care about
(the "preset") and a speed fraction. Each control tick, ``integrate`` moves it by the stick
deflections times a rate, and limits its orientation (the position is unlimited; teleop.py
clamps it with ``clamp_to_workspace``); ``to_target`` turns it into the ``Target`` the
controllers take. ``Gamepad`` reads an Xbox-style pad through pygame-ce's SDL
game-controller API, which names buttons and axes the same way on every platform.

Axis directions assume you stand behind the arm, facing the way it points at shoulder_pan = 0
(+x): left stick up = forward, right = to your right (-y).

Numpy only at import (pygame is imported when a Gamepad is opened), so this runs on native
Windows ARM.

Read next: ``apps/teleop.py``.
"""

import os
from dataclasses import dataclass, replace

import numpy as np

from so101ik.kinematics import Kinematics, Target

#: Where teleop.py lets the setpoint go (the playground doesn't clamp): a ring around the base
#: (radius r, metres, in the horizontal plane) between two heights z (metres above the base).
#: Keeps targets away from the base column, the table and beyond reach. Larger = more reachable
#: poses, but more chance of commanding something the arm can't reach (DLS then strains at the
#: joint limits).
WORKSPACE = {"r_min": 0.10, "r_max": 0.38, "z_min": 0.05, "z_max": 0.40}

#: Stick deflections smaller than this count as 0 (sticks never rest exactly at centre).
DEADZONE = 0.12

#: Setpoint speeds at full stick: position m/s, pitch rad/s, roll rad/s. Higher = faster to
#: steer but harder to place precisely.
LINEAR_SPEED = 0.10
PITCH_RATE = 1.0
ROLL_RATE = 1.5

#: Which way the right stick turns the gripper: +1 or -1. +1 for pitch = stick up tips the
#: gripper up; +1 for roll = stick right rolls it positive. Flip one to -1 if that direction
#: feels backwards.
PITCH_STICK_SIGN = 1.0
ROLL_STICK_SIGN = 1.0

#: Orientation presets, cycled with X: position only; gripper level (pitch 0); full pose.
PRESETS = ("position", "level", "full")

#: Speed fraction step for the bumpers, and the lowest speed allowed.
SPEED_STEP = 0.1
MIN_SPEED = 0.1


@dataclass
class Setpoint:
    """What the user is steering toward.

    Attributes:
        pos: Gripper position, shape (3,), metres, base frame.
        pitch: Gripper pitch, radians.
        roll: Gripper roll, radians.
        preset: One of PRESETS.
        speed: Fraction of the max joint speed, (0, 1].
    """

    pos: np.ndarray
    pitch: float
    roll: float
    preset: str
    speed: float


def apply_deadzone(value: float) -> float:
    """Zero inside DEADZONE, then rescaled so the output still runs smoothly from 0 to ±1.

    Args:
        value: Raw axis value, -1..1.

    Returns:
        The axis value with the dead zone removed, -1..1.
    """
    if abs(value) < DEADZONE:
        return 0.0

    return float(np.sign(value) * (abs(value) - DEADZONE) / (1.0 - DEADZONE))


def clamp_to_workspace(pos: np.ndarray) -> np.ndarray:
    """Pull a position into WORKSPACE (radius first, keeping the direction, then height).

    Args:
        pos: Position, shape (3,), metres.

    Returns:
        The clamped position, shape (3,), metres.
    """
    x, y, z = pos
    radius = np.hypot(x, y)

    # Straight above the base the direction is undefined: use +x.
    if radius < 1e-9:
        x, y, radius = 1.0, 0.0, 1.0

    clamped_radius = np.clip(radius, WORKSPACE["r_min"], WORKSPACE["r_max"])
    scale = clamped_radius / radius
    clamped_z = np.clip(z, WORKSPACE["z_min"], WORKSPACE["z_max"])

    return np.array([x * scale, y * scale, clamped_z])


def stick_turn(axes: dict, dt: float) -> tuple[float, float]:
    """How far the right stick turns the gripper in one tick, before any limits.

    Args:
        axes: As for ``integrate``.
        dt: Tick length, s.

    Returns:
        ``(dpitch, droll)``, radians.
    """
    dpitch = PITCH_STICK_SIGN * PITCH_RATE * apply_deadzone(axes["right_y"]) * dt
    droll = ROLL_STICK_SIGN * ROLL_RATE * apply_deadzone(axes["right_x"]) * dt

    return dpitch, droll


def integrate(sp: Setpoint, axes: dict, dt: float, kin: Kinematics) -> Setpoint:
    """Move the setpoint by one tick of stick input, then limit pitch and roll.

    The position is not limited, so it can be steered out of the arm's reach.

    Left stick: x/y; triggers: z (right up, left down); right stick: pitch (y) and roll (x).

    Args:
        sp: The current setpoint (not changed).
        axes: "left_x", "left_y", "right_x", "right_y" in -1..1 (y up = +), "left_trigger",
            "right_trigger" in 0..1 (see Gamepad.poll).
        dt: Tick length, s.
        kin: Kinematics, for the wrist-roll joint limits.

    Returns:
        The new setpoint.
    """
    forward = apply_deadzone(axes["left_y"])
    right = apply_deadzone(axes["left_x"])
    up = axes["right_trigger"] - axes["left_trigger"]

    # Position: standing behind the arm, "right" is -y.
    velocity = LINEAR_SPEED * np.array([forward, -right, up])
    pos = sp.pos + velocity * dt

    # Orientation, kept within what the wrist can do.
    dpitch, droll = stick_turn(axes, dt)
    pitch = sp.pitch + dpitch
    roll = sp.roll + droll
    pitch = float(np.clip(pitch, -np.pi / 2, np.pi / 2))
    roll = float(np.clip(roll, kin.q_lo[4], kin.q_hi[4]))

    return replace(sp, pos=pos, pitch=pitch, roll=roll)


def is_moving(axes: dict) -> bool:
    """Whether a poll asks the setpoint to move at all (``integrate`` would change it).

    Args:
        axes: As for ``integrate``.

    Returns:
        True if any stick is past the dead zone, or one trigger is pressed more than the other.
    """
    sticks = ("left_x", "left_y", "right_x", "right_y")

    if any(apply_deadzone(axes[name]) != 0.0 for name in sticks):
        return True

    return axes["right_trigger"] - axes["left_trigger"] != 0.0


def to_target(sp: Setpoint) -> Target:
    """The controller target for a setpoint, with the preset's orientation weights.

    Args:
        sp: The setpoint.

    Returns:
        position: weights (0, 0); level: (1, 0) with pitch 0 (gripper level); full: (1, 1).
    """
    if sp.preset == "position":
        return Target(pos=sp.pos.copy(), pitch=sp.pitch, roll=sp.roll, w_pitch=0.0, w_roll=0.0,
                      speed=sp.speed)
    if sp.preset == "level":
        return Target(pos=sp.pos.copy(), pitch=0.0, roll=sp.roll, w_pitch=1.0, w_roll=0.0,
                      speed=sp.speed)

    return Target(pos=sp.pos.copy(), pitch=sp.pitch, roll=sp.roll, w_pitch=1.0, w_roll=1.0,
                  speed=sp.speed)


def next_preset(preset: str) -> str:
    """The preset after this one in PRESETS (wrapping round)."""
    return PRESETS[(PRESETS.index(preset) + 1) % len(PRESETS)]


def change_speed(speed: float, direction: int) -> float:
    """One SPEED_STEP up (direction +1) or down (-1), kept within [MIN_SPEED, 1]."""
    stepped = round(speed + direction * SPEED_STEP, 1)

    return float(np.clip(stepped, MIN_SPEED, 1.0))


class Gamepad:
    """The first game controller pygame finds (Xbox layout names, any brand).

    ``poll()`` returns the axes in the units ``integrate`` expects, plus the buttons.
    """

    def __init__(self):
        """Open the first connected game controller.

        Raises:
            RuntimeError: If no game controller is connected.
        """
        # Imported here so that `import so101ik.gamepad` needs numpy only. Let the pad be read
        # while another window (the viewer, the terminal) has focus. Keep pygame quiet: no
        # "hello from pygame" banner, and no audio device (never used; in WSL opening one can
        # print ALSA errors).
        os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        import pygame
        from pygame._sdl2 import controller

        pygame.init()
        controller.init()
        if controller.get_count() == 0:
            raise RuntimeError("no game controller found (is it connected and paired?)")

        self._pygame = pygame
        self._pad = controller.Controller(0)
        self._buttons = {
            "a": pygame.CONTROLLER_BUTTON_A,
            "b": pygame.CONTROLLER_BUTTON_B,
            "x": pygame.CONTROLLER_BUTTON_X,
            "y": pygame.CONTROLLER_BUTTON_Y,
            "lb": pygame.CONTROLLER_BUTTON_LEFTSHOULDER,
            "rb": pygame.CONTROLLER_BUTTON_RIGHTSHOULDER,
            "start": pygame.CONTROLLER_BUTTON_START,
        }


    def poll(self) -> tuple[dict, dict]:
        """Read the pad now.

        Returns:
            ``(axes, buttons)``. axes: "left_x", "left_y", "right_x", "right_y" in -1..1 with
            up and right positive; "left_trigger", "right_trigger" in 0..1. buttons: name ->
            bool (held down).
        """
        pygame = self._pygame
        pygame.event.pump()
        pad = self._pad

        # SDL gives sticks as -32768..32767 with *down* positive, triggers as 0..32767.
        def stick(axis):
            return float(np.clip(pad.get_axis(axis) / 32767, -1.0, 1.0))

        axes = {
            "left_x": stick(pygame.CONTROLLER_AXIS_LEFTX),
            "left_y": -stick(pygame.CONTROLLER_AXIS_LEFTY),
            "right_x": stick(pygame.CONTROLLER_AXIS_RIGHTX),
            "right_y": -stick(pygame.CONTROLLER_AXIS_RIGHTY),
            "left_trigger": stick(pygame.CONTROLLER_AXIS_TRIGGERLEFT),
            "right_trigger": stick(pygame.CONTROLLER_AXIS_TRIGGERRIGHT),
        }
        buttons = {name: bool(pad.get_button(code)) for name, code in self._buttons.items()}

        return axes, buttons


    def close(self) -> None:
        """Release the pad."""
        self._pad.quit()
