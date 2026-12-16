"""Forward kinematics and the task-space Jacobian of the SO-101, in plain numpy.

This is the single source of truth for "where is the gripper?" used by both controllers, the RL
environment and the real-arm runtime. It reads the link geometry straight from the MuJoCo model
file (it is just XML), so it never drifts from the simulator, but it does not need MuJoCo
installed: it runs on native Windows too. The tests check it against MuJoCo.

Task space
----------
The arm has 5 joints, so we control 5 numbers: the gripper position (x, y, z) and two angles,
**pitch** and **roll**. The third angle, yaw, is not free: the base pan joint is the only thing that
turns the arm left or right, and it also moves the gripper's position. So yaw is set by where you
ask the gripper to be.

The angles are measured in a *heading frame* that turns with the base pan joint:

* ``n``: axis of the shoulder_lift joint (horizontal; elbow and wrist_flex are parallel to it).
* ``h = n x z``: horizontal "forward" direction of the arm.
* ``a``: the gripper's approach axis (points out between the jaws).
* ``b``: the gripper's lateral axis.
* **pitch** = elevation of ``a`` above horizontal = ``atan2(a.z, a.h)``. 0 means pointing forward,
  -pi/2 means pointing straight down.
* **roll** = rotation of ``b`` about ``a``, measured from ``n``.

Because ``h`` comes from the joint axis, not from ``a``, nothing breaks when the gripper points
straight down (no gimbal-lock singularity). Pitch equals -(lift + elbow + wrist_flex) and roll
equals -wrist_roll, up to constant offsets; ``tests/test_kinematics.py`` checks this.

Read next: ``controllers.py`` (how the DLS controller uses ``jacobian`` and ``pose_error``).
"""

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from so101ik import ROBOT_XML

#: Controlled joints, in the order used by every array in this project.
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")

#: Bodies from the base to the gripper. Each body after "base" carries one joint of JOINT_NAMES.
BODY_CHAIN = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper")

#: The MJCF site we treat as the end-effector (between the gripper jaws).
SITE_NAME = "gripperframe"

#: Which column of the site's rotation matrix is the approach axis ``a``. Checked at q = 0: the
#: site's x axis points out of the jaws and is parallel to the wrist_roll axis.
APPROACH_AXIS = 0

#: Which column is the lateral axis ``b``. The site's y axis is horizontal at q = 0 (to ~3 deg).
LATERAL_AXIS = 1

#: Index of shoulder_lift in JOINT_NAMES. Its axis is ``n``, the pitch axis of the heading frame.
PITCH_JOINT = 1

Z_WORLD = np.array([0.0, 0.0, 1.0])

#: A comfortable mid-workspace pose: gripper ~22 cm forward, 15 cm up, tilted 30 deg down.
#: Used as the starting pose for tests, traces and simulated teleop.
HOME_Q = np.array([0.0, -1.35, 0.889, 0.961, 0.0])

#: The orientation weights a Target is given in training and offered in the playground's
#: dropdowns: 0 = don't care, 0.1 = mild preference, 1 = full weight.
WEIGHT_CHOICES = (0.0, 0.1, 1.0)


@dataclass(frozen=True)
class Target:
    """A 5D pose goal plus how much the orientation parts matter.

    Attributes:
        pos: Desired gripper position, shape (3,), metres, robot base frame.
        pitch: Desired pitch, radians (0 = pointing forward, -pi/2 = pointing down).
        roll: Desired roll, radians.
        w_pitch: Weight on the pitch error, 0..1. 0 means "don't care about pitch".
        w_roll: Weight on the roll error, 0..1. 0 means "don't care about roll".
        speed: Fraction of the maximum joint speed allowed, in (0, 1]. This is the sim-to-real
            knob: slow moves transfer well, full-speed moves stress the servo model.
    """

    pos: np.ndarray
    pitch: float = 0.0
    roll: float = 0.0
    w_pitch: float = 0.0
    w_roll: float = 0.0
    speed: float = 1.0


    def __post_init__(self):
        """Reject a speed outside (0, 1]: it is a fraction of MAX_JOINT_SPEED, not a multiplier."""
        if not 0.0 < self.speed <= 1.0:
            raise ValueError(f"Target.speed must be in (0, 1], got {self.speed}")


def wrap(angle):
    """Wrap an angle (or array of angles) into (-pi, pi].

    Args:
        angle: Angle(s) in radians, scalar or array.

    Returns:
        The equivalent angle(s) in (-pi, pi], same shape as the input.
    """
    return np.pi - np.mod(np.pi - angle, 2.0 * np.pi)


def quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert a MuJoCo quaternion to a rotation matrix.

    Args:
        quat: Quaternion, shape (4,), MuJoCo order (w, x, y, z). Need not be normalized.

    Returns:
        Rotation matrix, shape (3, 3).
    """
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix for turning ``angle`` radians about a unit ``axis`` (Rodrigues' formula).

    Args:
        axis: Unit rotation axis, shape (3,).
        angle: Rotation angle, radians (right-hand rule).

    Returns:
        Rotation matrix, shape (3, 3).
    """
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])  # cross-product matrix of axis

    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _vec(element: ET.Element, attribute: str, default: str) -> np.ndarray:
    """Read a space-separated float vector attribute from an XML element."""
    return np.array([float(v) for v in element.get(attribute, default).split()])


class Kinematics:
    """Forward kinematics and Jacobian of the SO-101, built from its MJCF file.

    Attributes:
        q_lo: Lower joint limits, shape (5,), radians.
        q_hi: Upper joint limits, shape (5,), radians.
    """

    def __init__(self, xml_path: Path = ROBOT_XML):
        """Parse the robot's link offsets, joint axes and limits from the MJCF.

        Args:
            xml_path: Path to the robot MJCF (default: the vendored so101_new_calib.xml).

        Raises:
            ValueError: If the file doesn't have the body/joint layout this module assumes.
        """
        # The base body: where the chain starts.
        worldbody = ET.parse(xml_path).getroot().find("worldbody")
        body = worldbody.find(f"body[@name='{BODY_CHAIN[0]}']")
        self._base_pos, self._base_rot = self._body_offset(body)

        # For each joint: fixed offset of its body from the parent body, and its local axis.
        self._offsets_pos, self._offsets_rot, self._axes_local = [], [], []
        q_lo, q_hi = [], []

        for body_name, joint_name in zip(BODY_CHAIN[1:], JOINT_NAMES):
            body = body.find(f"body[@name='{body_name}']")
            joint = body.find("joint")

            if joint is None or joint.get("name") != joint_name:
                raise ValueError(f"body {body_name!r} should carry joint {joint_name!r}")

            if np.any(_vec(joint, "pos", "0 0 0") != 0.0):
                raise ValueError(f"joint {joint_name!r}: only joints at the body origin are supported")

            pos, rot = self._body_offset(body)
            self._offsets_pos.append(pos)
            self._offsets_rot.append(rot)
            self._axes_local.append(_vec(joint, "axis", "0 0 1"))

            lo, hi = _vec(joint, "range", "0 0")
            q_lo.append(lo)
            q_hi.append(hi)

        self.q_lo = np.array(q_lo)
        self.q_hi = np.array(q_hi)

        # The end-effector site, on the last body.
        site = body.find(f"site[@name='{SITE_NAME}']")
        self._site_pos, self._site_rot = self._body_offset(site)


    @staticmethod
    def _body_offset(element: ET.Element) -> tuple[np.ndarray, np.ndarray]:
        """Position (3,) and rotation (3, 3) of a body or site relative to its parent."""
        if element.get("euler") or element.get("axisangle") or element.get("xyaxes"):
            raise ValueError("only pos/quat orientations are supported in the MJCF")

        return _vec(element, "pos", "0 0 0"), quat_to_matrix(_vec(element, "quat", "1 0 0 0"))


    def _forward(self, q: np.ndarray):
        """Walk the chain and return every joint's world axis and origin, plus the site pose.

        This is the classic product of transforms: for each link, apply its fixed offset from
        the parent, then rotate about the joint axis by q_i.

        Args:
            q: Joint angles, shape (5,), radians.

        Returns:
            Tuple ``(axes, origins, p, R)``: joint axes in world, shape (5, 3); joint origins in
            world, shape (5, 3), metres; site position, shape (3,), metres; site rotation, (3, 3).
        """
        pos, rot = self._base_pos.copy(), self._base_rot.copy()
        axes, origins = np.zeros((5, 3)), np.zeros((5, 3))

        for i in range(5):
            pos = pos + rot @ self._offsets_pos[i]  # move to this link's origin
            rot = rot @ self._offsets_rot[i]
            axes[i] = rot @ self._axes_local[i]  # the joint axis doesn't move when its joint turns
            origins[i] = pos
            rot = rot @ axis_angle_matrix(self._axes_local[i], q[i])  # turn the joint

        p = pos + rot @ self._site_pos
        R = rot @ self._site_rot

        return axes, origins, p, R


    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics of the gripper site.

        Args:
            q: Joint angles, shape (5,), radians.

        Returns:
            Tuple ``(p, R)``: site position, shape (3,), metres, base frame; site rotation, (3, 3).
        """
        _, _, p, R = self._forward(q)
        return p, R


    @staticmethod
    def _pitch_roll(R: np.ndarray, n: np.ndarray) -> tuple[float, float]:
        """Pitch and roll (radians) of site rotation R, given the pitch axis n (see module doc)."""
        a, b = R[:, APPROACH_AXIS], R[:, LATERAL_AXIS]
        h = np.cross(n, Z_WORLD)
        h = h / np.linalg.norm(h)
        pitch = np.arctan2(a @ Z_WORLD, a @ h)
        roll = np.arctan2(b @ np.cross(a, n), b @ n)

        return float(pitch), float(roll)


    def task(self, q: np.ndarray) -> np.ndarray:
        """Task-space pose of the gripper.

        Args:
            q: Joint angles, shape (5,), radians.

        Returns:
            ``[x, y, z, pitch, roll]``, shape (5,); metres then radians.
        """
        axes, _, p, R = self._forward(q)
        pitch, roll = self._pitch_roll(R, axes[PITCH_JOINT])

        return np.array([p[0], p[1], p[2], pitch, roll])


    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Analytic task Jacobian d(task)/dq.

        Position rows: the geometric Jacobian from EECS 206. Turning revolute joint i (unit axis
        w_i through point p_i) at unit speed moves the gripper at ``w_i x (p - p_i)``.

        Angle rows: the base pan joint turns the whole heading frame together with the gripper,
        so it changes neither pitch nor roll (column 0 is zero). Every later joint i spins the
        gripper about w_i *relative to* the heading frame. Only the part of that spin about the
        pitch axis n changes pitch (with a minus sign, because spinning about +n tips the
        approach axis down), and only the part about the approach axis a changes roll. So
        ``dpitch/dq_i = -(w_i . n)`` and ``droll/dq_i = w_i . a`` for i >= 1. For this arm that
        gives -1 for the three flex joints in the pitch row and -1 for wrist_roll in the roll row.

        Args:
            q: Joint angles, shape (5,), radians.

        Returns:
            Jacobian, shape (5, 5): rows [x, y, z, pitch, roll], columns joints.
        """
        axes, origins, p, R = self._forward(q)
        n = axes[PITCH_JOINT]
        a = R[:, APPROACH_AXIS]
        J = np.zeros((5, 5))

        for i in range(5):
            J[:3, i] = np.cross(axes[i], p - origins[i])

        for i in range(1, 5):  # pan (i = 0) leaves pitch and roll unchanged, see above
            J[3, i] = -(axes[i] @ n)
            J[4, i] = axes[i] @ a

        return J


    def pose_error(self, q: np.ndarray, target: Target) -> np.ndarray:
        """Task-space error from the current pose to the target (unweighted).

        Pitch goes the short way round. Roll goes the way the wrist can actually turn: roll
        depends on the wrist alone (``roll = constant - wrist_roll``), and the wrist covers about
        320 degrees, not a full turn. When the target is more than half a turn of wrist travel
        away, the short way leads through the joint limit, and a controller that follows it pushes
        the wrist into its stop and never arrives. (Until 2026-12-15 roll went the short way too;
        see "Roll error fix" in docs/training-log.md.)

        Args:
            q: Joint angles, shape (5,), radians.
            target: The goal pose.

        Returns:
            ``[dx, dy, dz, dpitch, droll]`` = target - current, shape (5,); metres then
            radians. dpitch is in (-pi, pi]; droll can be larger.
        """
        x = self.task(q)
        e = np.zeros(5)
        e[:3] = target.pos - x[:3]
        e[3] = wrap(target.pitch - x[3])

        # The wrist angle the short way round leads to, and the same angle whole turns away.
        wrist_goal = q[4] - wrap(target.roll - x[4])
        options = wrist_goal + 2.0 * np.pi * np.array([-1.0, 0.0, 1.0])

        # Head for the one inside the wrist's range (the nearest to it, if the roll is out of reach).
        outside = np.maximum(self.q_lo[4] - options, 0.0) + np.maximum(options - self.q_hi[4], 0.0)
        e[4] = q[4] - options[np.argmin(outside)]

        return e
