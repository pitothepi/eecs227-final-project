"""Random start poses and random targets.

The RL environment trains on targets drawn here, and the reach benchmark draws its test problems
from the same functions. So "the task the policy learned" and "the task we evaluate" match by
construction.

Targets are made by picking a random collision-free joint pose and taking its gripper pose. That
guarantees the target is reachable. Sometimes ("mixed" targets) the position comes from one pose
and the pitch/roll from another. Such targets are usually impossible to meet exactly, which tests
how a controller trades position against orientation.

Needs MuJoCo (collision checks), so it's sim-side only.

The RL environment strings targets into random *paths* (``sample_segment``): some segments
jump to a new target and hold it (reaching), others glide there in a straight line (tracking).
Optionally some holds are "near" targets, a few centimetres from where the arm already is, so
the policy gets plenty of practice at the last centimetre (``sample_near_target``). Optionally
some episodes start with the arm leaning back past the base axis (``sample_leaning_back_q``),
where the policy otherwise gets little practice.

Read next: ``benchmark.py`` or ``env.py``.
"""

from dataclasses import dataclass, replace

import numpy as np

from so101ik.arm import CONTROL_HZ
from so101ik.kinematics import HOME_Q, Kinematics, Target, wrap
from so101ik.sim import SimArm

#: Fraction of each joint's range used for random poses. <1 keeps poses away from hard stops.
#: The benchmark always uses this default. Training can override it (``--limit-margin``): at 0.9
#: about a third of behind-the-base targets are never drawn (15% of targets vs 22% at 1.0).
LIMIT_MARGIN = 0.9

#: Lowest allowed gripper height for sampled poses, metres (keeps targets off the floor).
MIN_HEIGHT = 0.03

#: Probability that a target is "mixed" (position and orientation from different poses).
MIXED_PROB = 0.2

#: Possible orientation weights, and how often each is drawn (independently for pitch and roll).
#: 0 = don't care, 0.1 = mild preference, 1 = full weight.
WEIGHT_CHOICES = (0.0, 0.1, 1.0)
WEIGHT_PROBS = (0.3, 0.2, 0.5)

#: Range of Target.speed (fraction of MAX_JOINT_SPEED) drawn for each target.
SPEED_RANGE = (0.1, 1.0)

#: Probability that a path segment glides (tracking) rather than jumps and holds (reaching).
P_MOVING = 0.5

#: Duration range of a jump-and-hold segment, seconds.
HOLD_S = (1.0, 5.0)

#: Range of gliding speeds for moving segments, m/s. Segment duration = distance / speed.
GLIDE_SPEED_RANGE = (0.03, 0.25)

#: Longest allowed glide, seconds (very long glides are sped up to fit).
MAX_GLIDE_S = 8.0

#: Probability that a segment is a "near" hold (when near practice is on): a target a few
#: centimetres from the arm's current pose. Without these, policies cover the first 90% of a
#: reach fast but rarely get within a centimetre, so they never learn to output ~0 there
#: (v6a stalled ~4 cm out). Higher = more close-in practice, less travel/tracking practice.
P_NEAR = 0.3

#: Largest random nudge per joint for a near target, radians. Each nudge is a random direction
#: scaled by a random fraction of this, so distances spread from ~0 to ~5 cm.
NEAR_JOINT_NUDGE = 0.1

#: Nudges tried before giving up on a near target. If the arm itself is in a bad spot (e.g.
#: pressed into the floor), no small nudge is valid; without a limit the sampler looped forever
#: (it hung v7a's first launch). More = fewer fallbacks to an ordinary far target.
MAX_NEAR_TRIES = 50

#: Valid poses tried before giving up on a leaning-back one (about a quarter of valid poses lean
#: back at the full joint range, so 200 tries practically never run out). On giving up, the
#: last valid pose is used as is.
MAX_LEAN_TRIES = 200


def sample_valid_q(
    sim: SimArm, rng: np.random.Generator, margin: float = LIMIT_MARGIN
) -> np.ndarray:
    """A random joint pose that is collision-free with the gripper above MIN_HEIGHT.

    Uses rejection sampling: draw uniformly inside the (shrunk) limits until a pose passes.
    Note: this teleports ``sim`` to the returned pose, so use a scratch SimArm, not one you're
    running a controller on.

    Args:
        sim: A SimArm used for collision checking.
        rng: Random number generator.
        margin: Fraction of each joint's range to draw from, (0, 1] (see LIMIT_MARGIN).

    Returns:
        Joint angles, shape (5,), radians.
    """
    while True:
        q = rng.uniform(margin * sim.kin.q_lo, margin * sim.kin.q_hi)
        sim.reset(q)

        if not sim.in_collision() and sim.site_pos()[2] > MIN_HEIGHT:
            return q


def sample_target(
    sim: SimArm, rng: np.random.Generator, speed: float = 1.0, margin: float = LIMIT_MARGIN
) -> tuple[Target, bool, np.ndarray]:
    """A random target: the pose of a random valid joint configuration, sometimes "mixed".

    Args:
        sim: A scratch SimArm used for collision checking (it gets teleported).
        rng: Random number generator.
        speed: Target.speed for the returned target.
        margin: Fraction of each joint's range to draw poses from (see LIMIT_MARGIN).

    Returns:
        ``(target, mixed, q_goal)``: the target; whether its orientation came from a different
        pose than its position; and the joint pose its position came from, shape (5,), radians.
    """
    q_goal = sample_valid_q(sim, rng, margin)
    x = sim.kin.task(q_goal)
    mixed = rng.random() < MIXED_PROB

    if mixed:
        x_other = sim.kin.task(sample_valid_q(sim, rng, margin))
        pitch, roll = x_other[3], x_other[4]
    else:
        pitch, roll = x[3], x[4]

    w_pitch, w_roll = rng.choice(WEIGHT_CHOICES, size=2, p=WEIGHT_PROBS)
    target = Target(pos=x[:3], pitch=float(pitch), roll=float(roll),
                    w_pitch=float(w_pitch), w_roll=float(w_roll), speed=speed)

    return target, bool(mixed), q_goal


@dataclass
class Segment:
    """One piece of a random target path: either jump-and-hold, or a straight-line glide.

    Attributes:
        start: Target at the segment's first tick (for a hold, equal to ``end``).
        end: Target at the segment's last tick.
        ticks: Duration, control ticks.
        moving: True for a glide (tracking), False for jump-and-hold (reaching).
        mixed: True if ``end`` is a "mixed" (usually infeasible) target.
    """

    start: Target
    end: Target
    ticks: int
    moving: bool
    mixed: bool


def sample_near_target(
    sim: SimArm,
    rng: np.random.Generator,
    q_now: np.ndarray,
    speed: float = 1.0,
    margin: float = LIMIT_MARGIN,
) -> Target:
    """A reachable target a few centimetres from the arm's current pose.

    Nudges the current joints by a small random amount (re-drawing until the pose is valid)
    and takes that pose's gripper pose, so the target is always exactly reachable. Never
    "mixed". Orientation weights are drawn as usual. If no nudge is valid within
    MAX_NEAR_TRIES (the arm is somewhere awkward, e.g. against the floor), it returns an
    ordinary random target instead.

    Args:
        sim: A scratch SimArm used for collision checking (it gets teleported).
        rng: Random number generator.
        q_now: The arm's current joint angles, shape (5,), radians.
        speed: Target.speed for the returned target.
        margin: Fraction of each joint's range the nudged pose must stay in (see LIMIT_MARGIN).

    Returns:
        The target.
    """
    lo, hi = margin * sim.kin.q_lo, margin * sim.kin.q_hi

    for _ in range(MAX_NEAR_TRIES):
        nudge = rng.uniform(-1.0, 1.0, size=5) * rng.uniform(0.0, NEAR_JOINT_NUDGE)
        q = np.clip(q_now + nudge, lo, hi)
        sim.reset(q)

        if not sim.in_collision() and sim.site_pos()[2] > MIN_HEIGHT:
            break
    else:
        q = sample_valid_q(sim, rng, margin)  # nothing valid nearby: an ordinary target instead

    x = sim.kin.task(q)
    w_pitch, w_roll = rng.choice(WEIGHT_CHOICES, size=2, p=WEIGHT_PROBS)

    return Target(pos=x[:3], pitch=float(x[3]), roll=float(x[4]),
                  w_pitch=float(w_pitch), w_roll=float(w_roll), speed=speed)


def sample_segment(
    sim: SimArm,
    rng: np.random.Generator,
    previous: Target,
    q_now: np.ndarray | None = None,
    margin: float = LIMIT_MARGIN,
) -> Segment:
    """Draw the next segment of a random target path.

    Jump-and-hold segments teach reaching; glides teach tracking. Mixing both in one
    environment lets a single policy learn both. Glides start where the previous segment ended,
    so the path is continuous. With ``q_now`` given (near practice on), a fraction P_NEAR of
    segments are instead holds at a target a few centimetres from the arm.

    Args:
        sim: A scratch SimArm for collision checks (it gets teleported).
        rng: Random number generator.
        previous: The target at the end of the previous segment (where a glide starts).
        q_now: The arm's current joint angles, shape (5,), radians, to enable near targets;
            None = no near targets.
        margin: Fraction of each joint's range targets are drawn from (see LIMIT_MARGIN).

    Returns:
        The new segment.
    """
    speed = float(rng.uniform(*SPEED_RANGE))

    if q_now is not None and rng.random() < P_NEAR:
        return near_segment(sim, rng, q_now, speed, margin)

    end, mixed, _ = sample_target(sim, rng, speed=speed, margin=margin)

    if rng.random() >= P_MOVING:
        ticks = int(rng.uniform(*HOLD_S) * CONTROL_HZ)
        return Segment(start=end, end=end, ticks=ticks, moving=False, mixed=mixed)

    start = replace(previous, w_pitch=end.w_pitch, w_roll=end.w_roll, speed=end.speed)
    distance = float(np.linalg.norm(end.pos - start.pos))
    glide_s = distance / rng.uniform(*GLIDE_SPEED_RANGE)
    glide_s = float(np.clip(glide_s, distance / GLIDE_SPEED_RANGE[1], MAX_GLIDE_S))
    ticks = max(1, int(np.ceil(glide_s * CONTROL_HZ)))

    return Segment(start=start, end=end, ticks=ticks, moving=True, mixed=mixed)


def is_leaning_back(kin: Kinematics, q: np.ndarray) -> bool:
    """Whether the gripper is on the far side of the base axis from where the arm faces.

    "Where the arm faces" is the direction the gripper points out to in the comfortable
    HOME_Q pose at the same pan angle. Leaning back means the arm is folded back over the top
    of the base. There a pan step moves the gripper sideways the *opposite* way to the usual
    (the sideways motion is pan step x signed distance from the axis), so the policy has to
    flip how it corrects sideways errors. A target behind the base reached by turning the pan
    around is *not* leaning back: the geometry is the same as in front.

    Args:
        kin: Robot kinematics.
        q: Joint angles, shape (5,), radians.

    Returns:
        True if the gripper's horizontal position points against the arm's facing direction.
    """
    facing_q = HOME_Q.copy()
    facing_q[0] = q[0]

    facing = kin.task(facing_q)[:2]   # (x, y) of the gripper in the facing pose
    gripper = kin.task(q)[:2]         # (x, y) of the gripper now

    return float(gripper @ facing) < 0.0


def sample_leaning_back_q(
    sim: SimArm, rng: np.random.Generator, margin: float = LIMIT_MARGIN
) -> np.ndarray:
    """A random valid joint pose with the arm leaning back past the base axis.

    Rejection sampling on top of ``sample_valid_q``. Teleports ``sim``, like it.

    Args:
        sim: A scratch SimArm used for collision checking.
        rng: Random number generator.
        margin: Fraction of each joint's range to draw from (see LIMIT_MARGIN).

    Returns:
        Joint angles, shape (5,), radians (leaning back, unless MAX_LEAN_TRIES ran out).
    """
    for _ in range(MAX_LEAN_TRIES):
        q = sample_valid_q(sim, rng, margin)

        if is_leaning_back(sim.kin, q):
            return q

    return q


def near_segment(
    sim: SimArm,
    rng: np.random.Generator,
    q_now: np.ndarray,
    speed: float,
    margin: float = LIMIT_MARGIN,
) -> Segment:
    """A hold segment at a target a few centimetres from the arm (see sample_near_target).

    Args:
        sim: A scratch SimArm used for collision checking (it gets teleported).
        rng: Random number generator.
        q_now: The arm's current joint angles, shape (5,), radians.
        speed: Target.speed for the target.
        margin: Fraction of each joint's range the target's pose must stay in.

    Returns:
        The segment (never moving, never mixed), lasting a random HOLD_S.
    """
    near = sample_near_target(sim, rng, q_now, speed, margin)
    ticks = int(rng.uniform(*HOLD_S) * CONTROL_HZ)

    return Segment(start=near, end=near, ticks=ticks, moving=False, mixed=False)


def segment_target(segment: Segment, tick: float) -> Target:
    """The target at a given tick of a segment (linear interpolation for glides).

    Args:
        segment: The segment.
        tick: Ticks since the segment started (0 .. segment.ticks).

    Returns:
        The target at that moment.
    """
    if not segment.moving:
        return segment.end

    frac = min(tick / segment.ticks, 1.0)
    a, b = segment.start, segment.end

    return replace(
        b,
        pos=a.pos + frac * (b.pos - a.pos),
        pitch=float(wrap(a.pitch + frac * wrap(b.pitch - a.pitch))),
        roll=float(wrap(a.roll + frac * wrap(b.roll - a.roll))),
    )
