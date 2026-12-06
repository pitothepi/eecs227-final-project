"""Add the evaluation graphs that came later to runs that trained before them.

The training evaluation (``training.EvalLogger``) gained graphs on 2026-12-05: hand swing,
reached / held % in front of and behind the base, time to reach and to settle, and the whole
``eval_voxel/`` group. Runs from before then never logged them, but they kept a copy of the
policy at every evaluation (``runs/<run>/checkpoints/<steps>.npz``). This script re-runs
checkpoints through the same evaluation (same problems, home start, full speed, the servo the
run was evaluated on) and writes the graphs to ``runs/<run>/backfill/``, at each checkpoint's
step. TensorBoard shows that folder as a run of its own ("v28/backfill") next to the original
("v28/ppo_1"). (Not into the original folder: TensorBoard only keeps reading the newest file in
a folder, so a run still training would stop updating.)

**Only what's missing is computed.** Before evaluating, it reads which graphs already exist at
which steps, in the run's own logs and in earlier backfills, and per checkpoint runs only the
problem set whose graphs are missing (the joint set for ``eval/``, the voxel set for
``eval_voxel/``), writing only the missing graphs. So when a graph is added to the evaluation,
running this again fills in just that graph; and on a run still training it fills in just the
new checkpoints.

Examples (from the repo root)::

    uv run python apps/backfill_eval.py runs/v28 runs/v31 --workers 6
    uv run python apps/backfill_eval.py runs/v30_long --servo randomized   # no config or log

Read next: ``so101ik/training.py`` (``EvalLogger`` and ``eval_summary``).
"""

import os

# One math-library thread per process: we run one process per core already.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402  (imports after the env vars on purpose)
import json  # noqa: E402
import re  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

from so101ik.benchmark import VOXEL_BENCHMARK_PATH, load_benchmark, run_episode  # noqa: E402
from so101ik.controllers import PolicyController  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402
from so101ik.training import (EVAL_PROBLEMS, VOXEL_EVAL_PROBLEMS, eval_actuator,  # noqa: E402
                              eval_summary)

#: Every graph eval_summary produces (one per key), and so every graph this script may add.
SUMMARY_KEYS = (
    "reached_pct",
    "held_pct",
    "reached_front_pct",
    "reached_behind_pct",
    "held_front_pct",
    "held_behind_pct",
    "median_final_mm",
    "flips_per_s",
    "hand_swing_mm",
    "median_t_reach_s",
    "median_t_settle_s",
)

#: The two problem sets: TensorBoard group -> how its problems are loaded.
GROUPS = ("eval", "eval_voxel")

#: A run's own log writes an evaluation a little after the checkpoint's step (at the end of the
#: rollout it happened in). A graph within this many steps after a checkpoint counts as present.
STEP_SLACK = 1_000_000

#: Default worker processes. Each evaluates whole checkpoints (~2 s per problem set when the
#: machine isn't busy).
WORKERS = 4

_worker = {}


def run_servo(run_dir: Path) -> str:
    """The servo mode a run was trained with, so it's evaluated on the same servo as before.

    Args:
        run_dir: The run folder.

    Returns:
        An env actuator mode ("ideal", "fitted" or "randomized").

    Raises:
        ValueError: If neither config.json nor the run's log says (pass --servo).
    """
    config = run_dir / "config.json"
    if config.exists():
        # Runs from before the servo option have no "actuator" key: they used the ideal one.
        return json.loads(config.read_text()).get("actuator", "ideal")

    log = run_dir.with_suffix(".log")
    if log.exists():
        found = re.search(r"actuator (\w+)", log.read_text())
        if found:
            return found.group(1)

    raise ValueError(f"{run_dir}: no config.json or log says which servo; pass --servo")


def logged_steps(run_dir: Path) -> dict[str, list[int]]:
    """Every scalar graph already in the run (its own logs and earlier backfills) -> its steps.

    Args:
        run_dir: The run folder.

    Returns:
        Tag (e.g. "eval/held_pct") -> sorted steps it has a value at.
    """
    steps: dict[str, set[int]] = {}

    for folder in sorted({path.parent for path in run_dir.glob("*/events.out.tfevents.*")}):
        # Scalars only: skipping the trace pictures keeps this quick on big logs.
        accumulator = EventAccumulator(str(folder), size_guidance={"scalars": 0, "images": 1})
        accumulator.Reload()
        for tag in accumulator.Tags()["scalars"]:
            steps.setdefault(tag, set()).update(e.step for e in accumulator.Scalars(tag))

    return {tag: sorted(values) for tag, values in steps.items()}


def missing_tags(step: int, logged: dict[str, list[int]]) -> list[str]:
    """The graphs a checkpoint's evaluation should have but the run doesn't, at that step.

    Args:
        step: The checkpoint's step.
        logged: What logged_steps returned.

    Returns:
        Tags like "eval_voxel/held_pct", in GROUPS x SUMMARY_KEYS order.
    """
    missing = []

    for group in GROUPS:
        for key in SUMMARY_KEYS:
            tag = f"{group}/{key}"
            present = any(step <= s <= step + STEP_SLACK for s in logged.get(tag, []))
            if not present:
                missing.append(tag)

    return missing


def _init_worker(servo: str) -> None:
    _worker["sim"] = SimArm(actuator=eval_actuator(servo))
    _worker["eval"] = load_benchmark()[:EVAL_PROBLEMS]
    _worker["eval_voxel"] = load_benchmark(VOXEL_BENCHMARK_PATH)[:VOXEL_EVAL_PROBLEMS]


def _evaluate(job: tuple[Path, list[str]]) -> tuple[int, dict[str, float]]:
    """Evaluate one checkpoint on the problem sets its missing tags need.

    Returns:
        (step, {missing tag: value}).
    """
    checkpoint, tags = job
    sim = _worker["sim"]
    policy = PolicyController(sim.kin, checkpoint)
    values = {}

    for group in GROUPS:
        wanted = [tag for tag in tags if tag.startswith(group + "/")]
        if not wanted:
            continue  # this set's graphs are all there already: don't run it

        rows = [run_episode(sim, policy, problem, 1.0, i, "home")
                for i, problem in enumerate(_worker[group])]
        summary = eval_summary(rows)
        for tag in wanted:
            values[tag] = summary[tag.split("/", 1)[1]]

    return int(checkpoint.stem), values


def backfill(run_dir: Path, servo: str, workers: int) -> None:
    """Evaluate what a run's checkpoints are missing and write those graphs.

    Args:
        run_dir: The run folder.
        servo: Its env actuator mode (see run_servo).
        workers: Worker processes.
    """
    logged = logged_steps(run_dir)
    jobs = []
    for path in sorted((run_dir / "checkpoints").glob("*.npz")):
        tags = missing_tags(int(path.stem), logged)
        if tags:
            jobs.append((path, tags))

    n_tags = sum(len(tags) for _, tags in jobs)
    print(f"{run_dir}: servo {servo}, {len(jobs)} checkpoints with {n_tags} graph points missing",
          flush=True)
    if not jobs:
        return

    writer = SummaryWriter(run_dir / "backfill")

    with Pool(workers, initializer=_init_worker, initargs=(servo,)) as pool:
        # imap keeps checkpoint order, so each graph's steps are written in order.
        for step, values in pool.imap(_evaluate, jobs):
            for tag, value in values.items():
                writer.add_scalar(tag, value, step)
            writer.flush()
            print(f"  {step:,}: {len(values)} graphs", flush=True)

    writer.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", type=Path, nargs="+", help="run folders, e.g. runs/v28")
    p.add_argument("--servo", choices=["ideal", "fitted", "randomized"], default=None,
                   help="override the servo (needed if the run has no config.json or log)")
    p.add_argument("--workers", type=int, default=WORKERS)
    args = p.parse_args()

    for run_dir in args.runs:
        servo = args.servo or run_servo(run_dir)
        backfill(run_dir, servo, args.workers)


if __name__ == "__main__":
    main()
