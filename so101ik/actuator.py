"""How the simulated servos respond: the vendored (ideal) model, and one fitted to the real arm.

The robot's MJCF came with a very stiff position servo (gain 998 N m/rad, capped at 3.35 N m):
it pushes at full torque for any error over ~3 mrad, so a command is half done one control tick
later and it overshoots. The real STS3215 servos, as LeRobot sets them up, behave like a soft
spring with a delay: nothing moves for ~65 ms, then they close in with a ~0.1 s time constant,
sag under gravity and stop short because of friction (docs/real-arm-characterization.md).
``FITTED_ACTUATOR`` reproduces that, and predicts the real square traces of DLS and the policies
far better than the vendored model.

``sim.SimArm`` applies an ``Actuator`` to the five arm joints (the gripper keeps its own servo).
Training can draw a new one every episode from ``ACTUATOR_RANGES`` (domain randomization), so a
policy doesn't overfit one servo.

Numpy only: the playground parses these settings on the real-arm machine, which has no MuJoCo.

Read next: ``sim.py`` (where an Actuator is applied).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Actuator:
    """Servo settings for the five arm joints.

    Attributes:
        kp: Position gain, N m/rad: the torque per radian of error (the servo's stiffness).
            Higher = stiffer and faster, less sag under gravity.
        kv: Velocity damping of the servo, N m s/rad. Higher = slower, less overshoot. kv / kp
            is roughly the time constant of the response, s.
        friction: Dry friction torque of each joint (MuJoCo's frictionloss), N m. Higher = the
            joint stops further short of its command.
        delay_s: How long a command takes to reach the servo, s (dead time). Applied at the
            physics substep, so it needn't be a whole number of control ticks.
    """

    kp: float
    kv: float
    friction: float
    delay_s: float


#: The servo as vendored with the robot's MJCF (assets/so101/so101_new_calib.xml, class sts3215):
#: stiff, instant, light friction. The sim's behaviour before 2026-11-27, and what every earlier
#: policy was trained on.
IDEAL_ACTUATOR = Actuator(kp=998.22, kv=2.731, friction=0.052, delay_s=0.0)

#: Fitted to the real arm's step responses at two poses and three step sizes (2026-11-27, see
#: docs/real-arm-characterization.md). Half way at ~100-150 ms, rests 2-30 mrad short. The delay
#: is one control tick on top of the sim's own tick of stepping (first motion ~67 ms).
FITTED_ACTUATOR = Actuator(kp=15.0, kv=0.8, friction=0.12, delay_s=1 / 30)

#: Per-episode ranges for training with a randomized servo, (low, high) for each Actuator field,
#: drawn uniformly. About +/-30% around FITTED_ACTUATOR (the delay 20-60 ms), to cover what the
#: fit gets wrong (load-dependent friction, the elbow's direction asymmetry, a speed cap) and
#: differences between servos. Wider = more robust, but a harder task and slower learning.
ACTUATOR_RANGES = {
    "kp": (10.0, 20.0),
    "kv": (0.6, 1.0),
    "friction": (0.06, 0.2),
    "delay_s": (0.02, 0.06),
}


def sample_actuator(rng: np.random.Generator) -> Actuator:
    """Draw a random servo from ACTUATOR_RANGES.

    Args:
        rng: Random generator (the environment's, so episodes stay reproducible).

    Returns:
        The servo for one episode.
    """
    drawn = {name: float(rng.uniform(low, high)) for name, (low, high) in ACTUATOR_RANGES.items()}

    return Actuator(**drawn)
