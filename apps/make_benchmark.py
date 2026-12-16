"""Make a reach benchmark file: the committed sets were made with this, and it remakes them exactly.

Examples::

    uv run python apps/make_benchmark.py joint benchmarks/reach_v1.npz --seed 0
    uv run python apps/make_benchmark.py voxel benchmarks/reach_voxel_v1.npz --seed 1
    uv run python apps/make_benchmark.py pairs benchmarks/pairs_v1.npz --seed 20261215 --n 20

"joint" draws targets uniformly in joint space (``benchmark.make_benchmark``, front-heavy);
"voxel" draws them uniformly over reachable space (``benchmark.make_voxel_benchmark``; the
first run builds the cached pose pool, which takes a while); "pairs" draws random-to-random moves
for the real arm, spread the same way (``pairs.make_pairs``). Pick a new seed for a new set:
seed 20261126 is ``heldout_v2`` and 20261205 is ``heldout_voxel`` in runs/analysis.

Read next: ``so101ik/benchmark.py``.
"""

import argparse
from pathlib import Path

from so101ik.benchmark import make_benchmark, make_voxel_benchmark, save_benchmark
from so101ik.pairs import make_pairs, save_pairs

#: Problems per set, as every committed and held-out set so far.
N_PROBLEMS = 500


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("kind", choices=["joint", "voxel", "pairs"], help="how targets are sampled")
    p.add_argument("out", type=Path, help="output .npz path")
    p.add_argument("--seed", type=int, required=True, help="same seed, same problems")
    p.add_argument("--n", type=int, default=N_PROBLEMS, help="number of problems")
    args = p.parse_args()

    if args.kind == "pairs":
        save_pairs(make_pairs(args.n, args.seed), args.out)
        print(f"wrote {args.out}: {args.n} pairs")
        return

    make = make_benchmark if args.kind == "joint" else make_voxel_benchmark
    problems = make(args.n, args.seed)
    save_benchmark(problems, args.out)

    behind = sum(problem.target.pos[0] < 0 for problem in problems)
    print(f"wrote {args.out}: {len(problems)} problems, {behind} behind the base (x < 0)")


if __name__ == "__main__":
    main()
