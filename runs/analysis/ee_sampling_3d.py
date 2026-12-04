"""Where do training poses put the gripper? Three sampling schemes, in 3D and in density slices.

1. Normal: uniform in joint space, rejection-sampled for validity (``sample_valid_q``).
2. Normal + back: what ``--behind-practice 0.25`` episodes start from: 75% normal poses, 25%
   leaning back past the base axis (``sample_leaning_back_q``).
3. Voxel: drawn from the voxel-balanced pose pool (``load_pose_pool``).

Writes, next to this script:
- ee_sampling_3d.png: 3D scatter, one panel per scheme (leaning-back poses in a second colour).
- ee_sampling_slices_z.png: density in horizontal slabs (rows = scheme, columns = height).
- ee_sampling_slice_xz.png: density in a thin vertical slab through the base (|y| < SLAB_Y).

Density is "fraction of poses per litre", so a uniform spread over a 10 L workspace would read
0.1 everywhere. All panels in one figure share a colour scale.

Usage: uv run python runs/analysis/ee_sampling_3d.py [N] [MARGIN]
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from so101ik.sampling import load_pose_pool, sample_leaning_back_q, sample_valid_q
from so101ik.sim import SimArm


#: Poses per scheme. More = smoother density maps, slower (~1 s per 1000 leaning-back poses).
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40_000

#: Joint-range fraction. 1.0 matches the cached pose pool (and recent runs' limit_margin).
MARGIN = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

#: Share of leaning-back starts in the "normal + back" scheme (the runs' --behind-practice).
BEHIND_PRACTICE = 0.25

#: Points drawn per 3D panel (a subsample: more just turns the cloud into a blob).
SCATTER_POINTS = 8_000

#: Horizontal bin edge for the density maps, metres. Smaller = sharper but noisier.
BIN = 0.02

#: Height slab edges for the horizontal slices, metres (MIN_HEIGHT is 0.03).
Z_EDGES = np.array([0.03, 0.11, 0.19, 0.27, 0.35, 0.43, 0.51])

#: Half-thickness of the vertical x-z slab through the base, metres.
SLAB_Y = 0.03

OUT_DIR = Path(__file__).resolve().parent

NORMAL_COLOR = "#3366cc"
BACK_COLOR = "#e8710a"
VOXEL_COLOR = "#1a9e5c"


def gripper_positions(sim: SimArm, qs: list[np.ndarray]) -> np.ndarray:
    """Gripper positions, shape (len(qs), 3), metres, for joint poses of shape (5,), radians."""
    return np.array([sim.kin.task(q)[:3] for q in qs])


def sample_all(sim: SimArm, rng: np.random.Generator) -> dict[str, dict[str, np.ndarray]]:
    """Gripper positions per scheme, split by source.

    Returns:
        {scheme title: {source name: positions, shape (n, 3), metres}}. Every scheme has N
        positions in total. "Normal + back" reuses the first part of the normal draws.
    """
    pool = load_pose_pool(MARGIN)
    n_back = int(round(BEHIND_PRACTICE * N))

    normal = gripper_positions(sim, [sample_valid_q(sim, rng, MARGIN) for _ in range(N)])
    back = gripper_positions(sim, [sample_leaning_back_q(sim, rng, MARGIN) for _ in range(n_back)])
    voxel = gripper_positions(sim, [pool.sample(rng) for _ in range(N)])

    return {
        "Normal (uniform joint)": {"normal": normal},
        f"Normal + back ({BEHIND_PRACTICE:.0%} leaning back)": {
            "normal": normal[: N - n_back],
            "leaning back": back,
        },
        "Voxel-balanced pool": {"voxel": voxel},
    }


def all_positions(sources: dict[str, np.ndarray]) -> np.ndarray:
    """One scheme's positions from every source stacked, shape (N, 3), metres."""
    return np.concatenate(list(sources.values()))


SOURCE_COLORS = {
    "normal": NORMAL_COLOR,
    "leaning back": BACK_COLOR,
    "voxel": VOXEL_COLOR,
}


def draw_scatter(ax, title: str, sources: dict[str, np.ndarray], lims, rng) -> None:
    """3D scatter of one scheme, each source in its own colour, keeping the mix proportions."""
    total = sum(len(p) for p in sources.values())

    for name, pos in sources.items():
        # Subsample each source in proportion, so the picture keeps the real mix.
        k = int(SCATTER_POINTS * len(pos) / total)
        pick = rng.choice(len(pos), k, replace=False)
        p = pos[pick]
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=5, alpha=0.7, color=SOURCE_COLORS[name],
                   linewidths=0, label=name)

    ax.scatter([0], [0], [0], s=40, color="black", marker="^")

    lo, hi = lims
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(title, fontsize=10)
    ax.view_init(elev=25, azim=-60)
    ax.legend(loc="upper left", fontsize=8, markerscale=4)


def density_2d(a: np.ndarray, b: np.ndarray, edges_a, edges_b, depth: float, n: int) -> np.ndarray:
    """Fraction of all n poses per litre, in 2D bins of a slab `depth` metres thick.

    Args:
        a, b: The two in-plane coordinates of the poses inside the slab, shape (k,), metres.
        edges_a, edges_b: Bin edges, metres.
        depth: Slab thickness, metres (the third side of each bin).
        n: Total poses in the scheme (so densities from different slabs compare).

    Returns:
        Density, shape (len(edges_a) - 1, len(edges_b) - 1), 1/litre; NaN where empty.
    """
    counts, _, _ = np.histogram2d(a, b, bins=(edges_a, edges_b))
    bin_litres = BIN * BIN * depth * 1000.0
    density = counts / n / bin_litres

    density[counts == 0] = np.nan   # empty bins show as white, not as the lowest colour

    return density


def show_density(ax, density: np.ndarray, edges_a, edges_b, vmin: float, vmax: float):
    """Draw one density map (first axis horizontal) and return the image for a colour bar.

    Log colour scale: densities near the base axis are ~10x the rest (every pan angle lands
    there), and a linear scale would flatten everything else into one colour.
    """
    extent = (edges_a[0], edges_a[-1], edges_b[0], edges_b[-1])
    img = ax.imshow(density.T, origin="lower", extent=extent, cmap="viridis",
                    norm=LogNorm(vmin=vmin, vmax=vmax), interpolation="nearest")
    ax.plot(0, 0, marker="^", color="red", markersize=5)
    ax.set_aspect("equal")

    return img


def horizontal_slices(clouds, edges_x, edges_y) -> None:
    """Grid of x-y density maps: one row per scheme, one column per height slab."""
    maps = {}
    for title, sources in clouds.items():
        pos = all_positions(sources)
        maps[title] = []
        for z0, z1 in zip(Z_EDGES[:-1], Z_EDGES[1:]):
            inside = (pos[:, 2] >= z0) & (pos[:, 2] < z1)
            maps[title].append(density_2d(pos[inside, 0], pos[inside, 1], edges_x, edges_y,
                                          z1 - z0, len(pos)))

    values = np.concatenate([np.ravel(m) for ms in maps.values() for m in ms])
    vmin, vmax = np.nanpercentile(values, [1, 99.5])

    n_rows, n_cols = len(clouds), len(Z_EDGES) - 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.1 * n_cols, 3.3 * n_rows),
                             sharex=True, sharey=True)
    for r, title in enumerate(clouds):
        for c in range(n_cols):
            img = show_density(axes[r, c], maps[title][c], edges_x, edges_y, vmin, vmax)
            if r == 0:
                axes[r, c].set_title(f"z {Z_EDGES[c]:.2f}–{Z_EDGES[c + 1]:.2f} m", fontsize=10)
            if r == n_rows - 1:
                axes[r, c].set_xlabel("x (m)")
        axes[r, 0].set_ylabel(f"{title}\ny (m)", fontsize=9)

    fig.colorbar(img, ax=axes, shrink=0.6, label="fraction of poses per litre (1/L, log scale)")
    fig.suptitle("Gripper-position density in horizontal slabs (top view; ▲ = base axis)")
    fig.savefig(OUT_DIR / "ee_sampling_slices_z.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def vertical_slice(clouds, edges_x, edges_z) -> None:
    """x-z density in a thin slab |y| < SLAB_Y through the base, one panel per scheme."""
    maps = {}
    for title, sources in clouds.items():
        pos = all_positions(sources)
        inside = np.abs(pos[:, 1]) < SLAB_Y
        maps[title] = density_2d(pos[inside, 0], pos[inside, 2], edges_x, edges_z, 2 * SLAB_Y,
                                 len(pos))

    values = np.concatenate([np.ravel(m) for m in maps.values()])
    vmin, vmax = np.nanpercentile(values, [1, 99.5])

    fig, axes = plt.subplots(1, len(clouds), figsize=(6 * len(clouds), 4.2), sharey=True)
    for ax, (title, density) in zip(axes, maps.items()):
        img = show_density(ax, density, edges_x, edges_z, vmin, vmax)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x (m)   (negative = behind the base)")
    axes[0].set_ylabel("z (m)")

    fig.colorbar(img, ax=axes, shrink=0.8, label="fraction of poses per litre (1/L, log scale)")
    fig.suptitle(f"Side view: density in the slab |y| < {SLAB_Y * 100:.0f} cm through the base")
    fig.savefig(OUT_DIR / "ee_sampling_slice_xz.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Sample all schemes, then write the scatter and the two density figures."""
    sim = SimArm()
    rng = np.random.default_rng(0)
    clouds = sample_all(sim, rng)

    # Shared limits and bins, so every panel compares directly.
    stacked = np.concatenate([all_positions(s) for s in clouds.values()])
    lo, hi = stacked.min(axis=0), stacked.max(axis=0)
    edges_x = np.arange(np.floor(lo[0] / BIN) * BIN, hi[0] + BIN, BIN)
    edges_y = np.arange(np.floor(lo[1] / BIN) * BIN, hi[1] + BIN, BIN)
    edges_z = np.arange(0.0, hi[2] + BIN, BIN)

    # 3D scatter.
    fig = plt.figure(figsize=(18, 6.5))
    for i, (title, sources) in enumerate(clouds.items()):
        draw_scatter(fig.add_subplot(1, 3, i + 1, projection="3d"), title, sources, (lo, hi), rng)
    fig.suptitle(f"Gripper positions by sampling scheme (joint margin {MARGIN})", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT_DIR / "ee_sampling_3d.png", dpi=150)
    plt.close(fig)

    # Density slices.
    horizontal_slices(clouds, edges_x, edges_y)
    vertical_slice(clouds, edges_x, edges_z)

    print("wrote", sorted(p.name for p in OUT_DIR.glob("ee_sampling_*.png")))


if __name__ == "__main__":
    main()
