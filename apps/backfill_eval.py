"""Add the evaluation graphs that came later to runs that trained before them.

The training evaluation (``training.EvalLogger``) gained graphs on 2026-12-05: hand swing,
held % in front of / behind the base, time to reach and to settle, and the whole ``eval_voxel/``
group. Runs from before then never logged them, but they kept a copy of the policy at every
evaluation (``runs/<run>/checkpoints/<steps>.npz``). This script re-runs each checkpoint through
the same evaluation (same problems, home start, full speed, the servo the run was evaluated on)
and writes just the new graphs, at the checkpoint's step, to ``runs/<run>/backfill/``.
TensorBoard shows that as a run of its own ("v28/backfill") next to the original ("v28/ppo_1"),
with only the new graphs, so nothing shows up twice. (Not into the original folder: TensorBoard
only keeps reading the newest file in a folder, so a run still training would stop updating.)

Examples (from the repo root)::

    uv run python apps/backfill_eval.py runs/v28 runs/v31 --workers 6
    uv run python apps/backfill_eval.py runs/v30_long --servo fitted   # no config.json or log

Run it again later on a run still training: checkpoints already done (listed in
``runs/<run>/backfill_eval.json``) are skipped.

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

from torch.utils.tensorboard import SummaryWriter  # noqa: E402

from so101ik.benchmark import VOXEL_BENCHMARK_PATH, load_benchmark, run_episode  # noqa: E402
from so101ik.controllers import PolicyController  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402
from so101ik.training import (EVAL_PROBLEMS, VOXEL_EVAL_PROBLEMS, eval_actuator,  # noqa: E402
                              eval_summary)

#: The ``eval/`` graphs to add. The others (reached_pct, held_pct, ...) are already in the run.
NEW_EVAL_KEYS = (
    "held_front_pct",
    "held_behind_pct",
    "hand_swing_mm",
    "median_t_reach_s",
    "median_t_settle_s",
)

#: Default worker processes. Each evaluates whole checkpoints (~11 s each, 100 episodes).
WORKERS = 4

#: File in the run folder listing the checkpoint steps already backfilled.
DONE_FILE = "backfill_eval.json"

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


def _init_worker(servo: str) -> None:
    _worker["sim"] = SimArm(actuator=eval_actuator(servo))
    _worker["joint"] = load_benchmark()[:EVAL_PROBLEMS]
    _worker["voxel"] = load_benchmark(VOXEL_BENCHMARK_PATH)[:VOXEL_EVAL_PROBLEMS]


def _evaluate(checkpoint: Path) -> tuple[int, dict, dict]:
    """Evaluate one checkpoint; returns (step, joint summary, voxel summary)."""
    sim = _worker["sim"]
    policy = PolicyController(sim.kin, checkpoint)
    summaries = []

    for problems in (_worker["joint"], _worker["voxel"]):
        rows = [run_episode(sim, policy, problem, 1.0, i, "home")
                for i, problem in enumerate(problems)]
        summaries.append(eval_summary(rows))

    return int(checkpoint.stem), summaries[0], summaries[1]


def backfill(run_dir: Path, servo: str, workers: int) -> None:
    """Evaluate a run's checkpoints that aren't done yet and write their new graphs.

    Args:
        run_dir: The run folder.
        servo: Its env actuator mode (see run_servo).
        workers: Worker processes.
    """
    done_path = run_dir / DONE_FILE
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    todo = [path for path in sorted((run_dir / "checkpoints").glob("*.npz"))
            if int(path.stem) not in done]
    print(f"{run_dir}: servo {servo}, {len(todo)} checkpoints to do ({len(done)} done before)")

    writer = SummaryWriter(run_dir / "backfill")

    with Pool(workers, initializer=_init_worker, initargs=(servo,)) as pool:
        # imap keeps checkpoint order, so each graph's steps are written in order.
        for step, joint, voxel in pool.imap(_evaluate, todo):
            for key in NEW_EVAL_KEYS:
                writer.add_scalar(f"eval/{key}", joint[key], step)
            for key, value in voxel.items():
                writer.add_scalar(f"eval_voxel/{key}", value, step)

            writer.flush()
            done.add(step)
            done_path.write_text(json.dumps(sorted(done)))
            print(f"  {step:,}: voxel held {voxel['held_pct']:.0f}%, "
                  f"behind {voxel['held_behind_pct']:.0f}%, swing {joint['hand_swing_mm']:.2f} mm",
                  flush=True)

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
