"""Gamepad teleop: turn stick and trigger positions into a moving 5D setpoint for the controllers.

The setpoint is a gripper pose (x, y, z, pitch, roll) plus which orientation to care about
(the "preset") and a speed fraction. Each control tick, ``integrate`` moves it by the stick
deflections times a rate, and limits its orientation (the position is unlimited; teleop.py
clamps it with ``clamp_to_workspace``); ``to_target`` turns it into the ``Target`` the
controllers take. ``Gamepad`` reads an Xbox-style pad through pygame-ce's SDL
game-controller API, which names buttons and axes the same way on every platform.

Axis directions assume you stand behind the arm, facing the way it points at shoulder_pan = 0
(+x): left stick up = forward, right = to your right (-y). With ``polar=True`` the left stick
instead steers about the base: up/down = out/in along the radius, left/right = swing along the
circle (the playground does this when orientation assist is on).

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

#: Polar steering (``integrate(..., polar=True)``): the smallest horizontal radius, metres.
#: Pulling the stick back stops here instead of passing over the base (which would flip the
#: heading by 180°), and the swing rate is worked out as if the radius were at least this, so
#: it stays finite near the base. Larger = the setpoint stops further from the base column.
MIN_SWING_RADIUS = 0.03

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


def cartesian_step(pos: np.ndarray, forward: float, right: float, up: float,
                   dt: float) -> np.ndarray:
    """Move a position along the base frame's axes: forward = +x, right = -y, up = +z.

    Args:
        pos: Position, shape (3,), metres, base frame.
        forward: Stick deflection forward, -1..1 (after the dead zone).
        right: Stick deflection right, -1..1 (after the dead zone).
        up: Trigger difference, -1..1 (right trigger up).
        dt: Tick length, s.

    Returns:
        The moved position, shape (3,), metres.
    """
    # Standing behind the arm, "right" is -y.
    velocity = LINEAR_SPEED * np.array([forward, -right, up])

    return pos + velocity * dt


def polar_step(pos: np.ndarray, forward: float, right: float, up: float,
               dt: float) -> np.ndarray:
    """Move a position in cylindrical coordinates about the base's z axis.

    Forward/back changes the horizontal radius (straight out from, or in toward, the base);
    left/right swings the point along its circle about the base, at LINEAR_SPEED along the arc;
    up changes z. Pulling in stops at MIN_SWING_RADIUS.

    Args:
        pos: Position, shape (3,), metres, base frame.
        forward: Stick deflection forward (outward), -1..1 (after the dead zone).
        right: Stick deflection right, -1..1 (after the dead zone). Right swings clockwise
            seen from above (toward -y when the arm points along +x).
        up: Trigger difference, -1..1 (right trigger up).
        dt: Tick length, s.

    Returns:
        The moved position, shape (3,), metres.
    """
    x, y, z = pos
    radius = float(np.hypot(x, y))
    azimuth = float(np.arctan2(y, x))  # 0 along +x; +y (the arm's left) is positive

    # Radial: straight in or out. Pulling in stops at MIN_SWING_RADIUS (or where the point
    # already is, if it was dragged closer than that), so it never passes over the base.
    new_radius = radius + LINEAR_SPEED * forward * dt
    if forward < 0.0:
        new_radius = max(new_radius, min(radius, MIN_SWING_RADIUS))

    # Tangential: arc length = LINEAR_SPEED * dt, so the angle is arc / radius. Rotating the
    # point (rather than adding a sideways velocity) keeps it exactly on its circle.
    swing_radius = max(radius, MIN_SWING_RADIUS)
    new_azimuth = azimuth - LINEAR_SPEED * right * dt / swing_radius

    new_z = z + LINEAR_SPEED * up * dt

    return np.array([new_radius * np.cos(new_azimuth), new_radius * np.sin(new_azimuth), new_z])


def integrate(sp: Setpoint, axes: dict, dt: float, kin: Kinematics,
              polar: bool = False) -> Setpoint:
    """Move the setpoint by one tick of stick input, then limit pitch and roll.

    The position is not limited, so it can be steered out of the arm's reach.

    Left stick: x/y (or, with ``polar``, radius and swing about the base); triggers: z (right
    up, left down); right stick: pitch (y) and roll (x).

    Args:
        sp: The current setpoint (not changed).
        axes: "left_x", "left_y", "right_x", "right_y" in -1..1 (y up = +), "left_trigger",
            "right_trigger" in 0..1 (see Gamepad.poll).
        dt: Tick length, s.
        kin: Kinematics, for the wrist-roll joint limits.
        polar: If True, the left stick steers in polar coordinates (see ``polar_step``);
            otherwise along the base frame's x and y (see ``cartesian_step``).

    Returns:
        The new setpoint.
    """
    forward = apply_deadzone(axes["left_y"])
    right = apply_deadzone(axes["left_x"])
    up = axes["right_trigger"] - axes["left_trigger"]

    # Position.
    if polar:
        pos = polar_step(sp.pos, forward, right, up, dt)
    else:
        pos = cartesian_step(sp.pos, forward, right, up, dt)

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
