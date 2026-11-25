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

Uniform joint sampling puts far more targets per litre in front of the base than behind it
(the joint-to-position map squeezes and stretches space unevenly). Optionally, poses come
instead from a precomputed *pose pool* drawn with voxel-balanced probabilities
(``load_pose_pool``), which evens that out.

Read next: ``benchmark.py`` or ``env.py``.
"""

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from so101ik.arm import CONTROL_HZ
from so101ik.controllers import MAX_JOINT_SPEED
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

#: Duration range of a jump-and-hold segment, seconds. With reachable segments on, this is the
#: holding time *after* the travel allowance (see TRAVEL_SLACK).
HOLD_S = (1.0, 5.0)

#: With reachable segments on, a jump-and-hold segment also gets TRAVEL_SLACK x the fastest
#: possible travel time to its target (see travel_time_s). Without it, 18-27% of training reaches
#: can't arrive before the next target, mostly at low speeds. 1.5 is about the measured ratio of
#: the policy's time to reach over that lower bound (benchmark, speed 1.0). Higher = more time
#: per reach (fewer reaches per step); lower = more reaches cut off before they arrive.
TRAVEL_SLACK = 1.5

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

#: Edge of the cubic voxels that pool poses are binned into by gripper position, metres.
#: Smaller = finer evening-out, but fewer poses per voxel (the same few poses repeat at the
#: edges of reach). Larger = coarser; at ~10 cm the front/back difference starts to blur.
VOXEL_SIZE = 0.04

#: How flat voxel sampling makes the target density. Each voxel is drawn in proportion to
#: count^(1 - VOXEL_FLATTEN), where count = pool poses stored in it. 1 = every voxel equally
#: often (even per litre). Stored counts are capped (POOL_CAP_PER_VOXEL), so values below 1 no
#: longer follow the natural density; 1 is the setting that means something here.
VOXEL_FLATTEN = 1.0

#: Valid poses drawn uniformly in joint space to build the pool. Sparse voxels (edges of reach,
#: behind the base) get few natural poses, so this is large: the median voxel gets thousands,
#: the sparse ones enough to reach MIN_POSES_PER_VOXEL. More = fewer voxels left out, slower
#: build (~60 us per pose, split over POOL_BUILD_WORKERS processes).
POOL_DRAWS = 30_000_000

#: Most poses kept per voxel (the first ones drawn, which are a uniform random subset). Keeps
#: the file small; with every voxel drawn equally often, more than a few hundred adds nothing.
POOL_CAP_PER_VOXEL = 300

#: Voxels with fewer natural poses than this are left out of the pool: thin slivers at the
#: edge of reach, where drawing the voxel as often as any other would repeat its few poses.
#: Lower = more of the edge kept, more repetition there.
MIN_POSES_PER_VOXEL = 100

#: Processes that draw poses in parallel when building the pool.
POOL_BUILD_WORKERS = 6

#: Seed for building the pool (worker i uses POOL_SEED + i), so every run with the same joint
#: margin trains on the same pool.
POOL_SEED = 1234

#: Where built pools are cached (inside runs/, which git ignores).
POOL_DIR = Path(__file__).resolve().parent.parent / "runs" / "pose_pools"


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


@dataclass
class PosePool:
    """A fixed set of valid joint poses, drawn with voxel-balanced probabilities.

    Attributes:
        q: Valid joint poses, shape (N, 5), radians.
        cdf: Cumulative draw probability of the poses in order, shape (N,), rising to 1.
    """

    q: np.ndarray
    cdf: np.ndarray


    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Draw one pose.

        Args:
            rng: Random number generator.

        Returns:
            Joint angles, shape (5,), radians (a copy, safe to modify).
        """
        # Inverse-CDF sampling: the first pose whose cumulative probability passes a uniform draw.
        i = int(np.searchsorted(self.cdf, rng.random(), side="right"))
        i = min(i, len(self.q) - 1)  # in case cdf[-1] rounds a hair below 1

        return self.q[i].copy()


def build_pose_qs(sim: SimArm, n: int, margin: float, seed: int) -> np.ndarray:
    """Draw n valid poses by uniform joint sampling (the raw material for a pool).

    Args:
        sim: A scratch SimArm used for collision checking (it gets teleported).
        n: Number of poses.
        margin: Fraction of each joint's range to draw from (see LIMIT_MARGIN).
        seed: Random seed. Same seed, same poses.

    Returns:
        Joint angles, shape (n, 5), radians.
    """
    rng = np.random.default_rng(seed)

    return np.array([sample_valid_q(sim, rng, margin) for _ in range(n)])


def voxel_cells(positions: np.ndarray, voxel_size: float = VOXEL_SIZE) -> np.ndarray:
    """Integer voxel coordinates of gripper positions.

    Args:
        positions: Gripper positions, shape (N, 3), metres.
        voxel_size: Voxel edge, metres.

    Returns:
        Voxel coordinates, shape (N, 3), integers.
    """
    return np.floor(positions / voxel_size).astype(np.int64)


def draw_capped_poses(
    n: int, margin: float, seed: int, cap: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw n valid poses uniformly in joint space, keeping at most ``cap`` per voxel.

    One worker's share of building the pool. Positions come from MuJoCo's gripper site, which
    is already computed by the collision check (it matches ``Kinematics.task`` to ~1e-16 m).

    Args:
        n: Valid poses to draw.
        margin: Fraction of each joint's range to draw from (see LIMIT_MARGIN).
        seed: Random seed.
        cap: Most poses kept per voxel.

    Returns:
        ``(q, positions, cells, counts)``: kept poses, shape (M, 5), radians; their gripper
        positions, shape (M, 3), metres; every voxel seen, shape (V, 3), integers; and how many
        poses were drawn in each, shape (V,).
    """
    sim = SimArm()
    rng = np.random.default_rng(seed)
    counts: dict[tuple, int] = {}
    kept_q, kept_pos = [], []

    for _ in range(n):
        q = sample_valid_q(sim, rng, margin)
        position = sim.site_pos().copy()
        cell = tuple(voxel_cells(position[None])[0])
        counts[cell] = counts.get(cell, 0) + 1

        if counts[cell] <= cap:
            kept_q.append(q)
            kept_pos.append(position)

    cells = np.array(list(counts.keys()), dtype=np.int64)
    n_drawn = np.array(list(counts.values()), dtype=np.int64)

    return np.array(kept_q), np.array(kept_pos), cells, n_drawn


def _draw_capped_poses_job(args: tuple) -> tuple:
    """``draw_capped_poses`` with its arguments packed in one tuple (for multiprocessing)."""
    return draw_capped_poses(*args)


def merge_capped(
    parts: list[tuple], cap: int, min_per_voxel: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine workers' poses: cap each voxel again, and drop voxels drawn too rarely.

    Args:
        parts: Results of ``draw_capped_poses``, one per worker.
        cap: Most poses kept per voxel.
        min_per_voxel: Voxels with fewer poses drawn (over all workers) are left out.

    Returns:
        ``(q, positions, cells, counts)`` as in ``draw_capped_poses``, for the kept voxels only.
    """
    # Total poses drawn per voxel, over all workers.
    all_cells = np.concatenate([part[2] for part in parts])
    all_counts = np.concatenate([part[3] for part in parts])
    cells, inverse = np.unique(all_cells, axis=0, return_inverse=True)
    counts = np.bincount(inverse.reshape(-1), weights=all_counts).astype(np.int64)
    keep_voxel = {tuple(c) for c, n in zip(cells, counts) if n >= min_per_voxel}

    # Kept poses, at most cap per voxel (workers' poses in order: still a uniform random subset).
    q = np.concatenate([part[0] for part in parts])
    positions = np.concatenate([part[1] for part in parts])
    taken: dict[tuple, int] = {}
    keep_pose = np.zeros(len(q), dtype=bool)

    for i, cell in enumerate(map(tuple, voxel_cells(positions))):
        if cell in keep_voxel and taken.get(cell, 0) < cap:
            taken[cell] = taken.get(cell, 0) + 1
            keep_pose[i] = True

    voxel_kept = np.array([tuple(c) in keep_voxel for c in cells])

    return q[keep_pose], positions[keep_pose], cells[voxel_kept], counts[voxel_kept]


def build_capped_pool(
    draws: int, margin: float, workers: int, cap: int = POOL_CAP_PER_VOXEL,
    min_per_voxel: int = MIN_POSES_PER_VOXEL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw ``draws`` natural poses over ``workers`` processes, and merge them (see merge_capped).

    Args:
        draws: Valid poses to draw in total.
        margin: Fraction of each joint's range to draw from (see LIMIT_MARGIN).
        workers: Processes; 1 = draw in this process.
        cap: Most poses kept per voxel.
        min_per_voxel: Voxels drawn fewer times than this are left out.

    Returns:
        ``(q, positions, cells, counts)`` as in ``merge_capped``.
    """
    jobs = [(draws // workers, margin, POOL_SEED + i, cap) for i in range(workers)]

    if workers == 1:
        parts = [_draw_capped_poses_job(jobs[0])]
    else:
        with get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_draw_capped_poses_job, jobs)

    return merge_capped(parts, cap, min_per_voxel)


def voxel_probabilities(
    positions: np.ndarray, voxel_size: float = VOXEL_SIZE, flatten: float = VOXEL_FLATTEN
) -> np.ndarray:
    """Draw probability of each pose, so that sparse regions of space come up more often.

    Each pose's weight is count^-flatten, where count = poses in its voxel. So a whole voxel's
    probability is count x count^-flatten = count^(1 - flatten). Voxels with no poses never
    come up (there is nothing to draw).

    Args:
        positions: Gripper positions of the poses, shape (N, 3), metres.
        voxel_size: Voxel edge, metres.
        flatten: 0 = every pose equally likely; 1 = every voxel equally likely.

    Returns:
        Probabilities, shape (N,), summing to 1.
    """
    # Label each pose with its voxel, and count the poses per voxel.
    cells = voxel_cells(positions, voxel_size)                   # (N, 3) integer voxel coords
    _, label, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    count_of_pose = counts[label.reshape(-1)]                    # (N,)

    weights = count_of_pose.astype(float) ** -flatten

    return weights / weights.sum()


def make_pool(q: np.ndarray, positions: np.ndarray) -> PosePool:
    """Turn a set of valid poses into a voxel-balanced pool.

    Args:
        q: Valid joint poses, shape (N, 5), radians.
        positions: Their gripper positions, shape (N, 3), metres.

    Returns:
        The pool.
    """
    p = voxel_probabilities(positions)

    return PosePool(q=q, cdf=np.cumsum(p))


def pool_path(margin: float, draws: int) -> Path:
    """Where the pool for a joint margin and number of draws is cached."""
    name = (f"pose_pool_margin{margin:.2f}_draws{draws}_cap{POOL_CAP_PER_VOXEL}"
            f"_min{MIN_POSES_PER_VOXEL}_voxel{VOXEL_SIZE}_seed{POOL_SEED}.npz")

    return POOL_DIR / name


@lru_cache(maxsize=4)
def load_pose_pool(
    margin: float = LIMIT_MARGIN, draws: int = POOL_DRAWS, workers: int = POOL_BUILD_WORKERS
) -> PosePool:
    """The voxel-balanced pose pool for a joint margin, built and cached on first use.

    Every pose in it is a natural draw (uniform in joint space, valid); the pool keeps at most
    POOL_CAP_PER_VOXEL per voxel and leaves out voxels drawn fewer than MIN_POSES_PER_VOXEL
    times. Remembered per process (lru_cache), so the environments in one worker share one
    copy. The file also records each kept voxel's natural count, for analysis.

    Args:
        margin: Fraction of each joint's range the poses come from (see LIMIT_MARGIN).
        draws: Valid poses to draw when building.
        workers: Processes used when building.

    Returns:
        The pool.
    """
    path = pool_path(margin, draws)

    if not path.exists():
        print(f"building a pose pool from {draws} draws at joint margin {margin} over {workers} "
              f"processes (~{draws * 62e-6 / workers / 60:.0f} min, once) -> {path}", flush=True)
        q, positions, cells, counts = build_capped_pool(draws, margin, workers, POOL_CAP_PER_VOXEL,
                                                        MIN_POSES_PER_VOXEL)

        # Write to a temporary name, then rename: two runs starting together can't read a
        # half-written file.
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, q=q, positions=positions, voxel_cells=cells, natural_counts=counts)
        os.replace(tmp, path)

    data = np.load(path)

    return make_pool(data["q"], data["positions"])


def draw_q(
    sim: SimArm, rng: np.random.Generator, margin: float, pool: PosePool | None
) -> np.ndarray:
    """A valid joint pose: from the pool if there is one, else by uniform joint sampling.

    Args:
        sim: A scratch SimArm used for collision checking (teleported only without a pool).
        rng: Random number generator.
        margin: Fraction of each joint's range (ignored with a pool: it was built at its own).
        pool: Voxel-balanced pose pool, or None.

    Returns:
        Joint angles, shape (5,), radians.
    """
    if pool is not None:
        return pool.sample(rng)

    return sample_valid_q(sim, rng, margin)


def sample_target(
    sim: SimArm,
    rng: np.random.Generator,
    speed: float = 1.0,
    margin: float = LIMIT_MARGIN,
    pool: PosePool | None = None,
) -> tuple[Target, bool, np.ndarray]:
    """A random target: the pose of a random valid joint configuration, sometimes "mixed".

    Args:
        sim: A scratch SimArm used for collision checking (it gets teleported).
        rng: Random number generator.
        speed: Target.speed for the returned target.
        margin: Fraction of each joint's range to draw poses from (see LIMIT_MARGIN).
        pool: Draw poses from this voxel-balanced pool instead of uniformly in joint space.

    Returns:
        ``(target, mixed, q_goal)``: the target; whether its orientation came from a different
        pose than its position; and the joint pose its position came from, shape (5,), radians.
    """
    q_goal = draw_q(sim, rng, margin, pool)
    x = sim.kin.task(q_goal)
    mixed = rng.random() < MIXED_PROB

    if mixed:
        x_other = sim.kin.task(draw_q(sim, rng, margin, pool))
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
    pool: PosePool | None = None,
    p_moving: float = P_MOVING,
    travel_from: np.ndarray | None = None,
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
        pool: Draw targets from this voxel-balanced pool instead of uniformly in joint space.
        p_moving: Probability that a (non-near) segment glides; 0 = only jump-and-hold.
        travel_from: The arm's current joint angles, shape (5,), radians, to make reaches
            reachable: a jump-and-hold segment then lasts TRAVEL_SLACK x the fastest travel time
            to its target, plus the usual HOLD_S. None = HOLD_S only. Near holds and glides are
            unchanged.

    Returns:
        The new segment.
    """
    speed = float(rng.uniform(*SPEED_RANGE))

    if q_now is not None and rng.random() < P_NEAR:
        return near_segment(sim, rng, q_now, speed, margin)

    end, mixed, q_goal = sample_target(sim, rng, speed=speed, margin=margin, pool=pool)

    if rng.random() >= p_moving:
        hold_s = rng.uniform(*HOLD_S)

        # Time to get there first (q_goal is the pose the target's position came from; the
        # policy may take another route, which the slack partly covers).
        if travel_from is not None:
            hold_s += TRAVEL_SLACK * travel_time_s(travel_from, q_goal, speed, end.w_roll)

        ticks = int(hold_s * CONTROL_HZ)
        return Segment(start=end, end=end, ticks=ticks, moving=False, mixed=mixed)

    start = replace(previous, w_pitch=end.w_pitch, w_roll=end.w_roll, speed=end.speed)
    distance = float(np.linalg.norm(end.pos - start.pos))
    glide_s = distance / rng.uniform(*GLIDE_SPEED_RANGE)
    glide_s = float(np.clip(glide_s, distance / GLIDE_SPEED_RANGE[1], MAX_GLIDE_S))
    ticks = max(1, int(np.ceil(glide_s * CONTROL_HZ)))

    return Segment(start=start, end=end, ticks=ticks, moving=True, mixed=mixed)


def travel_time_s(q_from: np.ndarray, q_to: np.ndarray, speed: float, w_roll: float) -> float:
    """The fastest possible move between two joint poses at a speed fraction (a lower bound).

    All joints move at once, each at most speed x MAX_JOINT_SPEED, so the joint with the most to
    travel sets the time. Servo lag and settling only add to it. Wrist roll counts only if the
    target cares about roll (``w_roll`` > 0); otherwise it doesn't have to move.

    Args:
        q_from: Start joint angles, shape (5,), radians.
        q_to: Goal joint angles, shape (5,), radians.
        speed: Target.speed, (0, 1].
        w_roll: The target's roll weight.

    Returns:
        Seconds.
    """
    change = np.abs(np.asarray(q_to) - np.asarray(q_from))   # (5,) radians

    if w_roll == 0.0:
        change = change[:4]

    return float(change.max() / (speed * MAX_JOINT_SPEED))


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
