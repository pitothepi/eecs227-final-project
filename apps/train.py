"""Train the PPO policy in simulation.

Example (from the repo root)::

    uv run python apps/train.py --steps 10_000_000 --name v1
    uv run tensorboard --logdir runs           # watch progress at http://localhost:6006

Writes ``runs/<name>/model.zip`` (full SB3 model), ``runs/<name>/vecnorm.pkl`` (observation
normalization), TensorBoard logs in ``runs/<name>/``, and the deployable numpy policy
``policies/<name>.npz``. Ctrl-C stops early and still saves everything.

Read next: ``so101ik/training.py`` (what the model and environments are).
"""

import os

# One math-library thread per process: the 16 env worker processes plus the learner would otherwise
# each spawn a thread per core and fight over the CPU.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from so101ik.training import (  # noqa: E402
    DEVICE,
    ENVS_PER_WORKER,
    N_WORKERS,
    SuccessLogger,
    export_policy,
    make_model,
    make_vec_env,
)

#: Threads torch may use for the gradient updates. Measured: 4 -> 5,500 steps/s end to end,
#: 12 -> 4,300 (our matrices are small, so coordinating more threads costs more than it saves).
TORCH_THREADS = 4


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--steps", type=int, default=10_000_000, help="total environment steps")
    p.add_argument("--workers", type=int, default=N_WORKERS, help="worker processes")
    p.add_argument("--envs-per-worker", type=int, default=ENVS_PER_WORKER)
    p.add_argument("--name", required=True, help="run name (folder under runs/)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=DEVICE, help='"auto" (GPU if available), "cuda" or "cpu"')

    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(TORCH_THREADS)
    run_dir = Path("runs") / args.name
    venv = make_vec_env(args.workers, args.envs_per_worker, seed=args.seed)
    model = make_model(venv, tensorboard_log=str(run_dir), device=args.device, seed=args.seed)
    print(f"training on {model.device}")

    try:
        model.learn(total_timesteps=args.steps, callback=SuccessLogger(), tb_log_name="ppo")
    except KeyboardInterrupt:
        print("\nstopped early; saving what we have")
    finally:
        run_dir.mkdir(parents=True, exist_ok=True)
        model.save(run_dir / "model.zip")
        venv.save(str(run_dir / "vecnorm.pkl"))
        export_policy(model, venv, Path("policies") / f"{args.name}.npz")
        venv.close()

    print(f"saved {run_dir}/model.zip, {run_dir}/vecnorm.pkl and policies/{args.name}.npz")


if __name__ == "__main__":
    main()
