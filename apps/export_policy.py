"""Re-export a saved training run as a numpy policy (train.py already does this at the end).

Example::

    uv run python apps/export_policy.py runs/v1 policies/v1.npz

Useful if you want to export an intermediate checkpoint, or re-export after changing the format.

Read next: ``so101ik/controllers.py`` (``PolicyController`` loads the result).
"""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from so101ik.env import ReachEnv
from so101ik.training import export_policy


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir", type=Path, help="folder with model.zip and vecnorm.pkl")
    p.add_argument("out", type=Path, help="output .npz path")
    args = p.parse_args()

    venv = VecNormalize.load(str(args.run_dir / "vecnorm.pkl"), DummyVecEnv([ReachEnv]))
    model = PPO.load(args.run_dir / "model.zip", device="cpu")
    export_policy(model, venv, args.out)

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
