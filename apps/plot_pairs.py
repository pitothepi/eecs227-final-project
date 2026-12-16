"""Draw the pairs of the pair evaluation in 3D, over the space the arm can reach.

Example (from the repo root; needs MuJoCo for the cloud)::

    uv run python apps/plot_pairs.py           # writes results/pairs_coverage.png
    uv run python apps/plot_pairs.py --show    # also opens a window you can rotate

The grey cloud is the reachable space the pairs were drawn from, one dot per 4 cm voxel. A good
draw has ends everywhere the cloud is. Also prints each zone's share of the ends and of the cloud.

Read next: ``so101ik/pairs.py``.
"""

import argparse
from pathlib import Path

import so101ik  # noqa: F401  (first: sets one BLAS thread before numpy loads)

import matplotlib
import numpy as np

from so101ik.benchmark import benchmark_pose_pool
from so101ik.pairs import load_pairs
from so101ik.sampling import voxel_cells
from so101ik.sim import SimArm

OUT = Path("results/pairs_coverage.png")

#: Same zones as apps/summarize_pairs.py: x beyond this is front / behind, metres.
ZONE_X = 0.10

AXIS_LABELS = ("x (m, + = front)", "y (m, + = left)", "z (m)")


def reachable_voxels() -> np.ndarray:
    """One gripper position per reachable voxel, shape (V, 3), metres."""
    sim = SimArm()
    positions = np.array([sim.kin.fk(q)[0] for q in benchmark_pose_pool(sim).q[::10]])
    _, first = np.unique(voxel_cells(positions), axis=0, return_index=True)

    return positions[first]


def zone_shares(x: np.ndarray) -> str:
    """Percent of positions in front of, beside and behind the base."""
    front, behind = np.mean(x >= ZONE_X), np.mean(x <= -ZONE_X)
    return f"front {100 * front:.0f}%, side {100 * (1 - front - behind):.0f}%, behind {100 * behind:.0f}%"


def draw(ax, cloud: np.ndarray, ends: np.ndarray, shown: list[int]) -> None:
    """Draw the cloud, the pairs and the base on one (2D or 3D) axes.

    Args:
        ax: The matplotlib axes.
        cloud: Reachable positions, shape (V, 3), metres.
        ends: The pairs' positions, shape (pairs, 2, 3), metres.
        shown: Which coordinates to draw (0 = x, 1 = y, 2 = z), one per axis of ``ax``.
    """
    ax.scatter(*cloud[:, shown].T, s=5, color="#c2c2c2", alpha=0.35, linewidths=0, zorder=0,
               label="reachable space")

    for pair in ends:
        ax.plot(*pair[:, shown].T, color="#666666", linewidth=0.8, alpha=0.7, zorder=1)

    for end, color in enumerate(("#257de0", "#f47230")):
        ax.scatter(*ends[:, end][:, shown].T, s=34, color=color, zorder=2, label=f"end {'AB'[end]}")
    ax.scatter(*np.zeros(len(shown)), s=70, marker="s", color="#191919", zorder=3, label="base")

    ax.set(xlabel=AXIS_LABELS[shown[0]], ylabel=AXIS_LABELS[shown[1]], aspect="equal")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--show", action="store_true", help="open a window you can rotate")
    show = p.parse_args().show
    if not show:
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    cloud = reachable_voxels()
    ends = np.array([[target.pos for target in pair.targets] for pair in load_pairs()])  # (pairs, 2, 3)

    fig = plt.figure(figsize=(12, 11), layout="constrained")
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    draw(ax, cloud, ends, [0, 1, 2])
    ax.set(title="3D", zlabel=AXIS_LABELS[2])
    ax.legend(loc="upper left", fontsize=8)

    # Flat views: which two of x, y, z each one shows.
    views = [("from above", [0, 1]), ("from the arm's right", [0, 2]), ("from the front", [1, 2])]
    for i, (title, shown) in enumerate(views):
        ax = fig.add_subplot(2, 2, i + 2)
        draw(ax, cloud, ends, shown)
        ax.set_title(title)

    fig.savefig(OUT, dpi=130)
    print(f"ends:  {zone_shares(ends[..., 0].ravel())}\ncloud: {zone_shares(cloud[:, 0])}\nwrote {OUT}")

    # How far a reachable point is from the closest end: large = a hole in the coverage.
    gaps = np.linalg.norm(cloud[:, None] - ends.reshape(-1, 3)[None], axis=2).min(axis=1)
    print(f"distance from a reachable point to the closest end: median {100 * np.median(gaps):.0f} cm, "
          f"largest {100 * gaps.max():.0f} cm")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
