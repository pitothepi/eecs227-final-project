"""The common interface every arm (simulated or real) implements.

Controllers and apps only talk to an ``Arm``: read the joint angles, send a joint-position
command. That lets the same code drive the MuJoCo simulation (``sim.SimArm``) or the real robot
(``RealArm``, added later in this file) without changes.

Read next: ``sim.py`` (the simulated arm).
"""

from typing import Protocol

import numpy as np

#: Control loop rate, Hz. Every controller produces one joint step per tick at this rate.
#: Higher = smoother tracking but more serial traffic on the real arm; lower = jerkier.
CONTROL_HZ = 30


class Arm(Protocol):
    """Anything that can report joint angles and accept joint-position commands.

    ``Protocol`` makes this an *interface* (like a Java interface): it lists the methods an arm
    must have, and classes that write ``class SimArm(Arm)`` promise to provide them. Nothing is
    inherited at runtime.

    Attributes:
        realtime: True if the control loop must sleep to hold CONTROL_HZ (real arm, or a sim with
            a viewer). False if the arm advances its own clock (headless sim runs flat out).
    """

    realtime: bool


    def read_q(self) -> np.ndarray:
        """Measured joint angles, shape (5,), radians, sim convention (see kinematics.JOINT_NAMES)."""
        ...


    def write_q_cmd(self, q_cmd: np.ndarray) -> None:
        """Send a joint-position command, shape (5,), radians. The servos move toward it."""
        ...


    def close(self) -> None:
        """Release resources (viewer window, serial port). Safe to call more than once."""
        ...
