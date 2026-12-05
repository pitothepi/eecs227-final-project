"""The reach benchmark: a fixed set of point-to-point problems that every controller is scored on.

A *problem* is a start pose plus a target. ``make_benchmark`` draws them from ``sampling.py``
with a fixed seed. The set is saved to ``benchmarks/reach_v1.npz`` and committed, so naive DLS,
tuned DLS and the RL policy all face exactly the same problems.

That set samples uniformly in *joint* space, which puts about twice as many targets per litre
in front of the base as behind it. ``make_voxel_benchmark`` draws a second set uniformly over
reachable *space* instead (every 4 cm voxel equally likely), saved to
``benchmarks/reach_voxel_v1.npz``: the score for "good everywhere in reach".

An *episode* resets the simulated arm to the start pose, runs the controller toward the target
for EPISODE_TICKS, and scores it:

* **reached**: within tolerance (5 mm, 5 deg on weighted axes) at any tick.
* **held**: within tolerance for every one of the last HOLD_TICKS ticks.
* **final errors**: mean over the last HOLD_TICKS ticks.
* **time to reach** (first tick within tolerance), **time to settle** (start of the final
  unbroken stretch within tolerance, held episodes only: an arm that overshoots through the
  target isn't settled yet), **joint path length** (total joint travel), **compute time per
  step**.
* **flips per second**: how often the commanded joints reverse direction in the last second,
  averaged over joints. A controller that settles scores ~0; one that thrashes scores high.
  Counted twice: with FLIP_DEADBAND (any reversal at all, the historical metric) and with a
  one-encoder-tick deadband (only reversals the servo could resolve).
* **hand swing**: how far the hand wanders in the last second, in mm and degrees; only for
  episodes that reached the target (NaN otherwise), so standing still far away doesn't score as
  steady. This is what "shaking" means at the hand: joint flips that cancel out, or are too small
  to move it, don't count. "held" alone allows up to 10 mm of swing inside its 5 mm ball.
* **target_x**: the target's x position, metres; negative = behind the base, where local IK
  can get trapped.

Each problem can start from its own random pose (``start="random"``, sometimes awkward) or from
HOME_Q (``start="home"``). Random starts expose joint-limit traps; home starts measure precision.

Loading and scoring need numpy only, so ``apps/reach_real.py`` scores real-arm episodes exactly
the same way; only ``make_benchmark`` (sampling, collision checks) needs MuJoCo.

Read next: ``apps/eval_reach.py`` (the command-line runner).
"""

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from so101ik.arm import CONTROL_HZ, Arm
from so101ik.controllers import Controller, within_tolerance
from so101ik.kinematics import HOME_Q, Target
from so101ik.loop import run_loop

if TYPE_CHECKING:  # for type hints only: importing these for real needs MuJoCo
    from so101ik.sampling import PosePool
    from so101ik.sim import SimArm

#: The committed benchmark files: joint-sampled (the original) and voxel-sampled.
BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "reach_v1.npz"
VOXEL_BENCHMARK_PATH = BENCHMARK_PATH.with_name("reach_voxel_v1.npz")

#: Voxel benchmark: voxels with fewer pool poses than this inside the benchmark's joint margin
#: are left out (thin slivers at the edge of the workspace, where one pose would stand for a
#: whole voxel). Higher = a slightly smaller, better-sampled workspace.
VOXEL_MIN_POSES = 20

#: Episode length, ticks (8 s). Long enough for big moves at 30% speed.
EPISODE_TICKS = 8 * CONTROL_HZ

#: Ticks at the end of an episode used for "held" and the final errors (1 s).
HOLD_TICKS = CONTROL_HZ

#: Joint steps smaller than this (radians) count as "not moving" when counting direction flips,
#: so numerical dust doesn't register as jitter.
FLIP_DEADBAND = 1e-5

#: One count of the servos' 12-bit position encoder, radians (4096 counts per turn). Used as the
#: deadband for ``flips_tick_per_s``: a command step smaller than this can't be resolved.
ENCODER_TICK = 2 * np.pi / 4096

#: Arm episodes that can't teleport (the real arm): seconds to move back to HOME_Q in a straight
#: joint-space line before each problem, then to let it settle. Shorter = quicker test, but a
#: harder swing.
RETURN_S = 2.5
SETTLE_S = 0.5

#: Which problems are safe and fair to run on the real arm: in front of the base by at least
#: REAL_MIN_X, at least REAL_MIN_Z above the base plane, and not "mixed" (a mixed target's
#: orientation comes from another pose, so it is often unreachable).
REAL_MIN_X = 0.10
REAL_MIN_Z = 0.05


@dataclass
class Problem:
    """One benchmark problem.

    Attributes:
        q_start: Start joint angles, shape (5,), radians.
        target: The goal (its speed is overridden when the episode runs).
        mixed: True if the target's orientation came from a different pose than its position.
    """

    q_start: np.ndarray
    target: Target
    mixed: bool


#: Kinds of episode start: the problem's own random pose, or the comfortable HOME_Q pose.
START_POSES = {
    "random": lambda problem: problem.q_start,
    "home": lambda problem: HOME_Q,
}


def make_benchmark(n: int, seed: int) -> list[Problem]:
    """Draw n problems deterministically from the training distribution.

    Args:
        n: Number of problems.
        seed: Random seed. Same seed, same problems.

    Returns:
        The problems.
    """
    # Imported here: they need MuJoCo, and the rest of this module must run without it.
    from so101ik.sampling import sample_target, sample_valid_q
    from so101ik.sim import SimArm

    sim = SimArm()  # scratch arm for collision checks
    rng = np.random.default_rng(seed)
    problems = []

    for _ in range(n):
        target, mixed, _ = sample_target(sim, rng)
        problems.append(Problem(q_start=sample_valid_q(sim, rng), target=target, mixed=mixed))

    return problems


def make_voxel_benchmark(n: int, seed: int) -> list[Problem]:
    """Draw n problems whose targets are uniform over reachable space, not joint space.

    Same as make_benchmark otherwise: the same mixed-target and weight rules
    (``sampling.sample_target``) and the usual joint margin. Start poses come from the same
    pool (they only matter for random-start episodes).

    Args:
        n: Number of problems.
        seed: Random seed. Same seed (and pool), same problems.

    Returns:
        The problems.
    """
    # Imported here: they need MuJoCo, and the rest of this module must run without it.
    from so101ik.sampling import sample_target
    from so101ik.sim import SimArm

    sim = SimArm()
    pool = benchmark_pose_pool(sim)
    rng = np.random.default_rng(seed)
    problems = []

    for _ in range(n):
        target, mixed, _ = sample_target(sim, rng, pool=pool)
        problems.append(Problem(q_start=pool.sample(rng), target=target, mixed=mixed))

    return problems


def benchmark_pose_pool(sim: "SimArm") -> "PosePool":
    """The voxel-balanced pose pool, cut to the benchmark's joint margin and re-balanced.

    The cached pool (``sampling.load_pose_pool``) is built at margin 1.0, the training range.
    Benchmarks use LIMIT_MARGIN (0.9), so poses outside it are dropped, voxels left with fewer
    than VOXEL_MIN_POSES poses are dropped too, and the rest are weighted so that every voxel
    is equally likely again.

    Args:
        sim: A SimArm (for its kinematics and joint limits).

    Returns:
        The pool (a ``sampling.PosePool``).
    """
    from so101ik.sampling import LIMIT_MARGIN, PosePool, load_pose_pool, voxel_cells

    pool = load_pose_pool(1.0)
    inside = np.all((pool.q >= LIMIT_MARGIN * sim.kin.q_lo) & (pool.q <= LIMIT_MARGIN * sim.kin.q_hi),
                    axis=1)
    q = pool.q[inside]

    # Label each pose with its voxel, and keep the well-populated voxels.
    positions = np.array([sim.kin.task(qi)[:3] for qi in q])
    _, label, counts = np.unique(voxel_cells(positions), axis=0, return_inverse=True,
                                 return_counts=True)
    keep = counts[label.reshape(-1)] >= VOXEL_MIN_POSES
    q, label = q[keep], label.reshape(-1)[keep]

    # Every kept voxel equally likely: each pose weighted 1 / (poses in its voxel).
    _, label, counts = np.unique(label, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[label]

    return PosePool(q=q, cdf=np.cumsum(weights / weights.sum()))


def save_benchmark(problems: list[Problem], path: Path) -> None:
    """Save problems to an .npz file (one array per field)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        q_start=np.array([p.q_start for p in problems]),
        pos=np.array([p.target.pos for p in problems]),
        pitch=np.array([p.target.pitch for p in problems]),
        roll=np.array([p.target.roll for p in problems]),
        w_pitch=np.array([p.target.w_pitch for p in problems]),
        w_roll=np.array([p.target.w_roll for p in problems]),
        mixed=np.array([p.mixed for p in problems]),
    )


def load_benchmark(path: Path = BENCHMARK_PATH) -> list[Problem]:
    """Load problems saved by save_benchmark."""
    d = np.load(path)
    return [
        Problem(
            q_start=d["q_start"][i],
            target=Target(pos=d["pos"][i], pitch=float(d["pitch"][i]), roll=float(d["roll"][i]),
                          w_pitch=float(d["w_pitch"][i]), w_roll=float(d["w_roll"][i])),
            mixed=bool(d["mixed"][i]),
        )
        for i in range(len(d["mixed"]))
    ]


def weight_preset(target: Target) -> str:
    """Name the target's weighting: "position" (no orientation), "full" (both 1), or "partial"."""
    if target.w_pitch == 0.0 and target.w_roll == 0.0:
        return "position"

    if target.w_pitch == 1.0 and target.w_roll == 1.0:
        return "full"

    return "partial"


def flips_per_second(q_cmd: np.ndarray, deadband: float = FLIP_DEADBAND) -> float:
    """How often the commanded joints reverse direction: the jitter metric.

    A reversal is a joint step whose sign is opposite to the previous step's (steps smaller
    than ``deadband`` count as no motion and never form a reversal).

    Args:
        q_cmd: Commanded joint angles over time, shape (T, 5), radians, one row per tick.
        deadband: Smallest step that counts as motion, radians. The default (FLIP_DEADBAND)
            counts nearly everything; ENCODER_TICK counts only steps the servo can resolve.

    Returns:
        Reversals per joint per second (averaged over the 5 joints).
    """
    steps = np.diff(q_cmd, axis=0)                          # (T-1, 5)
    direction = np.sign(steps) * (np.abs(steps) > deadband)

    # A flip: both steps moving, in opposite directions.
    moving_both = (direction[1:] != 0) & (direction[:-1] != 0)
    flips = moving_both & (direction[1:] != direction[:-1])

    duration_s = len(steps) / CONTROL_HZ
    flips_per_joint = flips.sum(axis=0)                     # (5,)

    return float(flips_per_joint.mean() / duration_s)


def hand_swing_mm(err: np.ndarray) -> float:
    """How far the hand wanders: the largest distance between any two of its positions.

    The target doesn't move, so differences of the position error are differences of the hand
    position. A hand that sits still scores 0; one that shakes 2 mm either side scores ~4.

    Args:
        err: Pose errors over a stretch of time, shape (T, 5); metres, radians.

    Returns:
        The swing, millimetres.
    """
    pos = err[:, :3]
    gaps = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)  # (T, T) pairwise distances

    return float(1000 * gaps.max())


def hand_swing_deg(err: np.ndarray, target: Target) -> float:
    """How far the hand's orientation wanders: the largest peak-to-peak of a checked angle.

    Only the axes ``within_tolerance`` checks (weight >= 0.5) count, since the others are free
    to drift. Matters for the wrist: a wrist_roll that shakes about the hand's own axis barely
    moves the hand's position.

    Args:
        err: Pose errors over a stretch of time, shape (T, 5); metres, radians.
        target: The goal (its w_pitch and w_roll say which angles are checked).

    Returns:
        The swing, degrees; 0 if no angle is checked.
    """
    checked = [axis for axis, w in ((3, target.w_pitch), (4, target.w_roll)) if w >= 0.5]
    if not checked:
        return 0.0

    swing = np.ptp(err[:, checked], axis=0).max()

    return float(np.rad2deg(swing))


def run_episode(
    sim: "SimArm",  # noqa: F821  (a string: SimArm needs MuJoCo, imported only where used)
    controller: Controller,
    problem: Problem,
    speed: float,
    problem_id: int,
    start: str = "random",
    on_tick: Callable[[dict], None] | None = None,
) -> dict:
    """Run one benchmark problem and score it.

    Args:
        sim: The simulated arm (teleported to the start pose).
        controller: The controller under test.
        problem: The problem.
        speed: Target.speed to run at, (0, 1].
        problem_id: Index of the problem, copied into the result.
        start: "random" starts from the problem's own random pose (which can be awkward, e.g.
            leaning over backwards); "home" starts from HOME_Q. Comparing the two separates
            "precise but gets stuck from bad starts" from "imprecise".
        on_tick: Optional per-tick callback (e.g. to draw in the viewer).

    Returns:
        One result row (see the module docstring for the fields).
    """
    target = replace(problem.target, speed=speed)
    q_start = START_POSES[start](problem)
    sim.reset(q_start)
    rows = run_loop(sim, controller, lambda t: target, EPISODE_TICKS, on_tick)

    return score_episode(rows, q_start, problem, controller, speed, problem_id, start)


def real_arm_ids(problems: list[Problem], n: int) -> list[int]:
    """The first n problems that are safe and fair to run on the real arm (see REAL_MIN_X).

    Chosen by position in the file, never by how any controller did, so the set isn't biased.

    Args:
        problems: The benchmark.
        n: How many to pick.

    Returns:
        Problem indices, ascending.
    """
    ids = []

    for i, problem in enumerate(problems):
        pos = problem.target.pos
        if pos[0] >= REAL_MIN_X and pos[2] >= REAL_MIN_Z and not problem.mixed:
            ids.append(i)
        if len(ids) == n:
            break

    return ids


def move_to(arm: Arm, q_from: np.ndarray, q_goal: np.ndarray, seconds: float) -> None:
    """Command a straight joint-space line from q_from to q_goal over ``seconds``.

    Args:
        arm: The arm (enabled, if real).
        q_from: Where the command starts, shape (5,), radians.
        q_goal: Where it ends, shape (5,), radians.
        seconds: Duration, s (also how long it sleeps on a real-time arm).
    """
    ticks = max(1, round(seconds * CONTROL_HZ))

    for k in range(1, ticks + 1):
        arm.write_q_cmd(q_from + (k / ticks) * (q_goal - q_from))
        if arm.realtime:
            time.sleep(1.0 / CONTROL_HZ)


def run_episode_from_home(
    arm: Arm,
    controller: Controller,
    problem: Problem,
    speed: float,
    problem_id: int,
    q_cmd: np.ndarray,
) -> tuple[dict | None, np.ndarray]:
    """Run one problem on an arm that can't teleport: move to HOME_Q, settle, run, score.

    The start pose in the score is wherever the arm actually settled (a real joint can rest a
    little short of its command).

    Args:
        arm: The arm (enabled, if real).
        controller: The controller under test.
        problem: The problem (its own start pose is ignored: this is a "home" start).
        speed: Target.speed to run at, (0, 1].
        problem_id: Index of the problem, copied into the result.
        q_cmd: The arm's current command, shape (5,), radians (where the move home starts).

    Returns:
        ``(result, q_cmd)``: the scored row (None if Ctrl-C cut the episode short) and the
        last command sent.
    """
    move_to(arm, q_cmd, HOME_Q, RETURN_S)
    move_to(arm, HOME_Q, HOME_Q, SETTLE_S)
    q_start = arm.read_q()

    target = replace(problem.target, speed=speed)
    rows = run_loop(arm, controller, lambda t: target, EPISODE_TICKS)
    if not rows:
        return None, HOME_Q.copy()

    last_cmd = rows[-1]["q_cmd"]
    if len(rows) < EPISODE_TICKS:
        return None, last_cmd  # stopped by Ctrl-C

    return score_episode(rows, q_start, problem, controller, speed, problem_id, "home"), last_cmd


def score_episode(
    rows: list[dict],
    q_start: np.ndarray,
    problem: Problem,
    controller: Controller,
    speed: float,
    problem_id: int,
    start: str,
) -> dict:
    """Score one finished episode (sim or real arm) the benchmark's way.

    Args:
        rows: The episode's log, EPISODE_TICKS rows from loop.run_loop.
        q_start: Joint angles the episode started from, shape (5,), radians.
        problem: The problem.
        controller: The controller that ran (for its name).
        speed: Target.speed the episode ran at.
        problem_id: Index of the problem, copied into the result.
        start: Kind of start ("random", "home"), copied into the result.

    Returns:
        One result row (see the module docstring for the fields).
    """
    target = replace(problem.target, speed=speed)
    err = np.array([row["err"] for row in rows])
    ok = np.array([within_tolerance(e, target) for e in err])
    q = np.array([q_start] + [row["q"] for row in rows])
    q_cmd = np.array([row["q_cmd"] for row in rows])
    final = np.abs(err[-HOLD_TICKS:]).mean(axis=0)
    last_cmds = q_cmd[-(HOLD_TICKS + 1):]  # HOLD_TICKS steps, the last second

    # Swing only means something once the hand got there (see the module docstring).
    reached = bool(ok.any())
    swing_mm = hand_swing_mm(err[-HOLD_TICKS:]) if reached else float("nan")
    swing_deg = hand_swing_deg(err[-HOLD_TICKS:], target) if reached else float("nan")

    # Settled: after the last tick outside tolerance (0 if it never left it).
    held = bool(ok[-HOLD_TICKS:].all())
    outside = np.flatnonzero(~ok)
    settle_tick = outside[-1] + 1 if len(outside) else 0

    return {
        "id": problem_id,
        "controller": getattr(controller, "preset", "policy"),
        "speed": speed,
        "start": start,
        "preset": weight_preset(target),
        "target_x": float(target.pos[0]),  # < 0 = behind the base (see eval_reach's summary)
        "mixed": problem.mixed,
        "reached": reached,
        "held": held,
        "time_to_reach_s": float(np.argmax(ok) / CONTROL_HZ) if ok.any() else float("nan"),
        "time_to_settle_s": float(settle_tick / CONTROL_HZ) if held else float("nan"),
        "final_pos_mm": float(1000 * np.linalg.norm(err[-HOLD_TICKS:, :3], axis=1).mean()),
        "final_pitch_deg": float(np.rad2deg(final[3])),
        "final_roll_deg": float(np.rad2deg(final[4])),
        "path_len_rad": float(np.abs(np.diff(q, axis=0)).sum()),
        "step_us": float(np.mean([row["step_us"] for row in rows])),
        "flips_per_s": flips_per_second(last_cmds),
        "flips_tick_per_s": flips_per_second(last_cmds, deadband=ENCODER_TICK),
        "hand_swing_mm": swing_mm,
        "hand_swing_deg": swing_deg,
    }
