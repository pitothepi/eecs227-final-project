"""A held-out benchmark set that is uniform over reachable space (voxel-balanced), not joint space.

Every benchmark so far (the committed set and heldout_v2.npz) draws targets the way
``benchmark.make_benchmark`` does: by uniform joint sampling, which puts about twice as many
targets per litre in front of the base as behind it. This set draws them from the voxel-balanced
pose pool instead (every 4 cm voxel of reachable space equally likely; ``sampling.load_pose_pool``),
so a policy is scored on "good everywhere in reach".

Same rules as make_benchmark otherwise: same mixed-target and weight probabilities
(``sampling.sample_target``), joint margin 0.9 like every benchmark. The cached pool is built at
margin 1.0, so it is filtered to poses inside 0.9 x the joint limits and re-balanced; voxels left
with fewer than MIN_POSES poses after filtering are dropped (thin slivers at the edge of the
0.9-margin workspace). The cut is ``so101ik.benchmark.benchmark_pose_pool``; the committed
``benchmarks/reach_voxel_v1.npz`` (the training-time eval) is drawn the same way, another seed.

Usage (from the repo root): python runs/analysis/review-2026-11-26/make_heldout_voxel.py
Writes heldout_voxel.npz next to this script.
"""

from pathlib import Path

from so101ik.benchmark import make_voxel_benchmark, save_benchmark

#: Problems in the set (as heldout_v2).
N_PROBLEMS = 500

#: Seed for this set. New, so no decision has used these problems.
SEED = 20261205


def main() -> None:
    # The pool cut and re-balance written here first now lives in so101ik.benchmark
    # (benchmark_pose_pool, VOXEL_MIN_POSES = 20); same draws, same file.
    problems = make_voxel_benchmark(N_PROBLEMS, SEED)
    out = Path(__file__).parent / "heldout_voxel.npz"
    save_benchmark(problems, out)

    behind = sum(p.target.pos[0] < 0 for p in problems)
    print(f"wrote {out}: {N_PROBLEMS} problems, {behind} behind the base (x < 0)")


if __name__ == "__main__":
    main()
