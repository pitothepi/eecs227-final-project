"""The pair evaluation: random pose to random pose, on an arm that can't teleport.

The reach benchmark (``benchmark.py``) starts most episodes from one comfortable pose, which hides
how controllers cope with awkward starts. Here every move goes between two random poses.

**Pairs.** A pair is two random joint poses, A and B, spread evenly over the space the arm can
reach. Each gives a target (where the gripper is in that pose). Because the targets come from
joint poses, we always know one way to get there, whether or not any controller can. So every
target asks for all of it: position, pitch and roll, with both orientation weights at 1. Lower
weights are for targets the arm can't fully meet, and there are none here.

**Legs.** A leg is one controller moving from A to B, or from B to A, for 8 s, scored by
``benchmark.score_episode``. Afterwards a *script*, not a controller, moves the arm to the exact
pose the next leg starts from. That is a small correction if the controller arrived, and a longer
move if it didn't. So every controller starts a leg from the same pose, and one controller's
failure never affects the next one. No pair is left out for being hard.

**Order.** Controllers take turns on the same pair (A to B with one, B to A with the next, ...),
in an order shuffled per pair, so warm servos or drift affect them all alike. Over two rounds
every controller gets both directions.

Numpy only (runtime-safe), except ``make_pairs``, which needs MuJoCo.

Read next: ``apps/eval_pairs.py`` (runs it), ``apps/summarize_pairs.py`` (the tables).
"""

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from so101ik.arm import CONTROL_HZ, Arm
from so101ik.benchmark import EPISODE_TICKS, SETTLE_S, Problem, score_episode
from so101ik.controllers import Controller
from so101ik.kinematics import HOME_Q, Kinematics, Target
from so101ik.loop import run_loop

#: The committed pairs.
PAIRS_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "pairs_v1.npz"

#: Average speed of the fastest joint during a scripted reset, rad/s (the controllers' limit is
#: 3.0). Higher = a shorter session, but a harder swing; it peaks at 1.5 times this.
RESET_SPEED = 1.0

#: Shortest reset move, seconds, so that a tiny correction isn't a jerk.
MIN_RESET_S = 0.5

#: A reset goes straight to its pose if no joint has further to go than this, radians. Otherwise
#: it goes by way of HOME_Q, which lifts the arm clear first. Higher = quicker resets, but more
#: long straight swings close to the table and the base.
DIRECT_RESET_MAX = 0.6

#: How many sets of pairs make_pairs draws, to keep the one that covers the space most evenly. With
#: 20 pairs a single draw is often lopsided by luck. Higher = more even, but slower to make.
BALANCE_DRAWS = 2000

#: make_pairs compares sets by how many ends fall in each of this many slices along x, y and z, each
#: slice holding an equal share of the reachable space.
BALANCE_SLICES = 5

#: The two ends of a pair, for printing and file names.
END_NAMES = "AB"


@dataclass(frozen=True)
class Pair:
    """Two random poses to move between.

    Attributes:
        q: The joint poses of the ends A and B, shape (2, 5), radians.
        targets: The same two poses as targets (gripper pose and orientation weights).
    """

    q: np.ndarray
    targets: tuple[Target, Target]


@dataclass(frozen=True)
class Leg:
    """One controller's move between the ends of a pair.

    Attributes:
        number: Position in the schedule, from 0.
        pair: Index of the pair.
        controller: The controller's name.
        start: Which end it starts from: 0 = A, 1 = B. It moves to the other one.
    """

    number: int
    pair: int
    controller: str
    start: int


    @property
    def goal(self) -> int:
        """Which end it moves to: 0 = A, 1 = B."""
        return 1 - self.start


def make_pairs(n: int, seed: int) -> list[Pair]:
    """Draw n pairs, spread evenly over the space the arm can reach.

    The poses come from the same distribution as the voxel benchmark's
    (``benchmark.make_voxel_benchmark``: every 4 cm voxel equally likely), without its "mixed"
    targets, which are often impossible. Unlike there, pitch and roll always count in full. Of BALANCE_DRAWS such sets, the one whose ends match the
    reachable space best is kept. That choice looks at positions only, never at how a controller
    does, so it favours nobody.

    Args:
        n: Number of pairs.
        seed: Random seed. Same seed (and pose pool), same pairs.

    Returns:
        The pairs.
    """
    # Imported here: they need MuJoCo, and the rest of this module must run without it.
    from so101ik.benchmark import benchmark_pose_pool
    from so101ik.sim import SimArm

    sim = SimArm()
    pool = benchmark_pose_pool(sim)
    rng = np.random.default_rng(seed)

    # Every set at once: poses (sets, 2n ends, 5 joints) and gripper positions (sets, 2n ends, 3).
    q = np.array([[pool.sample(rng) for _ in range(2 * n)] for _ in range(BALANCE_DRAWS)])
    positions = np.array([[sim.kin.fk(q_end)[0] for q_end in q_set] for q_set in q])

    # All the draws together stand for the reachable space: cut it into equal slices per axis.
    cuts = np.linspace(0, 1, BALANCE_SLICES + 1)[1:-1]
    edges = np.quantile(positions.reshape(-1, 3), cuts, axis=0)  # (slices - 1, 3)
    best = int(np.argmin([unevenness(ends, edges) for ends in positions]))

    full_weights = np.ones((2, 2))  # every target is reachable, so nothing has to give way

    return [build_pair(q_pair, full_weights) for q_pair in q[best].reshape(n, 2, 5)]


def unevenness(ends: np.ndarray, edges: np.ndarray) -> float:
    """How far a set of positions is from having the same number in every slice of the space.

    Args:
        ends: Gripper positions, shape (N, 3), metres.
        edges: Boundaries between the slices along x, y and z, shape (slices - 1, 3), metres.

    Returns:
        Sum over axes and slices of (count - N / slices) squared; 0 = perfectly even.
    """
    n_slices = len(edges) + 1
    total = 0.0

    for axis in range(3):
        counts = np.bincount(np.searchsorted(edges[:, axis], ends[:, axis]), minlength=n_slices)
        total += float(np.sum((counts - len(ends) / n_slices) ** 2))

    return total


def build_pair(q: np.ndarray, weights: np.ndarray) -> Pair:
    """Make a pair from its two joint poses and their orientation weights.

    Args:
        q: Joint poses of A and B, shape (2, 5), radians.
        weights: ``[w_pitch, w_roll]`` of A and B, shape (2, 2).

    Returns:
        The pair.
    """
    kin = Kinematics()
    targets = []

    for q_end, (w_pitch, w_roll) in zip(q, weights):
        x = kin.task(q_end)
        targets.append(Target(pos=x[:3], pitch=float(x[3]), roll=float(x[4]),
                              w_pitch=float(w_pitch), w_roll=float(w_roll)))

    return Pair(q=np.array(q), targets=(targets[0], targets[1]))


def save_pairs(pairs: list[Pair], path: Path) -> None:
    """Save pairs to an .npz file: just the joint poses and weights (the rest follows from them)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        q=np.array([pair.q for pair in pairs]),
        weights=np.array([[(t.w_pitch, t.w_roll) for t in pair.targets] for pair in pairs]),
    )


def load_pairs(path: Path = PAIRS_PATH) -> list[Pair]:
    """Load pairs saved by save_pairs."""
    data = np.load(path)

    return [build_pair(q, weights) for q, weights in zip(data["q"], data["weights"])]


def make_schedule(n_pairs: int, controllers: list[str], seed: int = 0) -> list[Leg]:
    """Who moves where, in order: two rounds of every controller on each pair.

    Legs alternate A to B, B to A, so each starts about where the last one ended. With an odd
    number of controllers, repeating the round gives everyone the other direction. With an even
    number it wouldn't, so the second round swaps neighbours.

    Args:
        n_pairs: How many pairs (the first ones).
        controllers: Controller names.
        seed: Random seed for the order of controllers within each pair.

    Returns:
        The legs: ``2 * n_pairs * len(controllers)`` of them, pair by pair, so stopping early
        still leaves complete pairs.
    """
    rng = np.random.default_rng(seed)
    legs = []

    for pair in range(n_pairs):
        first_round = [controllers[i] for i in rng.permutation(len(controllers))]
        second_round = list(first_round)

        if len(controllers) % 2 == 0:
            for i in range(0, len(controllers), 2):
                second_round[i], second_round[i + 1] = first_round[i + 1], first_round[i]

        for k, controller in enumerate(first_round + second_round):
            legs.append(Leg(number=len(legs), pair=pair, controller=controller, start=k % 2))

    return legs


def scripted_move(arm: Arm, q_goal: np.ndarray, check: Callable[[], None]) -> None:
    """Move from the measured pose to q_goal in a straight joint-space line, starting and ending gently.

    Args:
        arm: The arm (enabled, if real).
        q_goal: Where to go, shape (5,), radians.
        check: Called every tick; may raise to stop the move (the pause key).
    """
    q_from = arm.read_q()
    distance = float(np.max(np.abs(q_goal - q_from)))
    ticks = round(max(MIN_RESET_S, distance / RESET_SPEED) * CONTROL_HZ)

    for k in range(1, ticks + 1):
        check()
        f = k / ticks
        eased = 3 * f**2 - 2 * f**3  # 0 to 1 with zero speed at both ends
        arm.write_q_cmd(q_from + eased * (q_goal - q_from))

        if arm.realtime:
            time.sleep(1.0 / CONTROL_HZ)


def reset_to(arm: Arm, q_start: np.ndarray, check: Callable[[], None]) -> None:
    """Scripted reset: put the arm at q_start, by way of HOME_Q if it is far, and let it settle.

    Args:
        arm: The arm (enabled, if real).
        q_start: The pose the next leg starts from, shape (5,), radians.
        check: Called every tick; may raise to stop (the pause key).
    """
    if np.max(np.abs(q_start - arm.read_q())) > DIRECT_RESET_MAX:
        scripted_move(arm, HOME_Q, check)

    scripted_move(arm, q_start, check)

    for _ in range(round(SETTLE_S * CONTROL_HZ)):
        check()
        arm.write_q_cmd(q_start)

        if arm.realtime:
            time.sleep(1.0 / CONTROL_HZ)


def run_leg(
    arm: Arm,
    controller: Controller,
    pair: Pair,
    leg: Leg,
    speed: float,
    check: Callable[[], None],
) -> tuple[dict, list[dict]]:
    """Reset to the leg's start, run its controller to the other end, and score it.

    Args:
        arm: The arm (enabled, if real).
        controller: The controller named in the leg.
        pair: The leg's pair.
        leg: The leg.
        speed: Target.speed to run at, (0, 1].
        check: Called every tick; may raise to abandon the leg (the pause key).

    Returns:
        ``(row, ticks)``: the score (``leg_info`` plus score_episode's fields), and the log, one
        dict per tick (see loop.run_loop).

    Raises:
        KeyboardInterrupt: If Ctrl-C cut the leg short.
    """
    reset_to(arm, pair.q[leg.start], check)
    q_start = arm.read_q()

    target = replace(pair.targets[leg.goal], speed=speed)

    def on_tick(row: dict) -> None:
        row["telemetry"] = arm.read_telemetry()
        check()

    ticks = run_loop(arm, controller, lambda t: target, EPISODE_TICKS, on_tick)
    if len(ticks) < EPISODE_TICKS:
        raise KeyboardInterrupt  # run_loop catches Ctrl-C itself and returns early

    problem = Problem(q_start=pair.q[leg.start], target=target, mixed=False)
    score = score_episode(ticks, q_start, problem, controller, speed, leg.pair, "pair")
    for key in ("id", "controller", "start", "mixed"):
        del score[key]  # leg_info says these, more precisely

    # How far from its start pose the leg really began (servos stop a little short).
    score["start_error_deg"] = float(np.rad2deg(np.max(np.abs(q_start - pair.q[leg.start]))))

    return leg_info(leg, "ok") | score, ticks


def leg_info(leg: Leg, status: str) -> dict:
    """The columns that say which leg a result row is.

    Args:
        leg: The leg.
        status: "ok" (ran and was scored), "failed" (the operator called it a failure) or
            "skipped" (left out of every number).

    Returns:
        The columns, in order.
    """
    return {
        "leg": leg.number,
        "pair": leg.pair,
        "start": END_NAMES[leg.start],
        "goal": END_NAMES[leg.goal],
        "controller": leg.controller,
        "status": status,
    }
