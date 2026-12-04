"""Where do training poses sit in 5D joint space? The three sampling schemes, as corner plots.

Companion to ``ee_sampling_3d.py`` (same schemes, same pose draws, but looking at the joint
angles instead of the gripper position). 5D can't be drawn directly, so we look at its
shadows:

- Marginals (joint_sampling_marginals.png): for each joint on its own, how often each angle
  comes up. One panel per joint, the three schemes overlaid.
- Corner plots (joint_sampling_corner_<scheme>.png): every *pair* of joints as a 2D density
  map (10 pairs), with the single-joint marginals on the diagonal. Pairs are where structure
  shows up: e.g. shoulder_lift and elbow_flex together decide reach and height, so collisions
  and the height floor carve shapes out of that panel.

Density is shown relative to uniform over the full joint box: 1 = what you'd get drawing
every joint uniformly between its limits (with no rejection), 2 = twice as often, 0.5 = half.
Red = over-sampled, blue = under-sampled, grey = never drawn.

Usage: uv run python runs/analysis/joint_sampling.py [N] [MARGIN]
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from so101ik.kinematics import JOINT_NAMES
from so101ik.sampling import load_pose_pool, sample_leaning_back_q, sample_valid_q
from so101ik.sim import SimArm


#: Poses per scheme. More = smoother maps, slower (~1 s per 1000 leaning-back poses).
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40_000

#: Joint-range fraction. 1.0 matches the cached pose pool (and recent runs' limit_margin).
MARGIN = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

#: Share of leaning-back starts in the "normal + back" scheme (the runs' --behind-practice).
BEHIND_PRACTICE = 0.25

#: Bins per joint. More = sharper but noisier (2D bins get BINS^2 cells to fill).
BINS = 30

#: Colour range of the relative density, as a factor either side of uniform (1).
#: 10 = colours span 0.1x to 10x; bigger shows extremes, smaller shows subtle differences.
RATIO_SPAN = 10.0

OUT_DIR = Path(__file__).resolve().parent

SCHEME_COLORS = {
    "normal": "#3366cc",
    "normal + back": "#e8710a",
    "voxel": "#1a9e5c",
}


def sample_all(sim: SimArm, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Joint poses for each scheme, shape (N, 5), radians, keyed by short scheme name."""
    pool = load_pose_pool(MARGIN)
    n_back = int(round(BEHIND_PRACTICE * N))

    normal = np.array([sample_valid_q(sim, rng, MARGIN) for _ in range(N)])
    back = np.array([sample_leaning_back_q(sim, rng, MARGIN) for _ in range(n_back)])
    voxel = np.array([pool.sample(rng) for _ in range(N)])

    return {
        "normal": normal,
        "normal + back": np.concatenate([normal[: N - n_back], back]),
        "voxel": voxel,
    }


def joint_edges(sim: SimArm) -> list[np.ndarray]:
    """Bin edges per joint, degrees, spanning the full joint limits (not just the margin)."""
    lo = np.degrees(sim.kin.q_lo)
    hi = np.degrees(sim.kin.q_hi)

    return [np.linspace(lo[j], hi[j], BINS + 1) for j in range(5)]


def relative_density_1d(angles_deg: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Histogram of one joint, shape (BINS,), relative to uniform over its limits (1 = uniform)."""
    counts, _ = np.histogram(angles_deg, bins=edges)

    return counts / len(angles_deg) * BINS


def relative_density_2d(a: np.ndarray, b: np.ndarray, edges_a, edges_b) -> np.ndarray:
    """2D histogram of a joint pair, shape (BINS, BINS), relative to uniform; NaN where empty."""
    counts, _, _ = np.histogram2d(a, b, bins=(edges_a, edges_b))
    ratio = counts / len(a) * BINS * BINS

    ratio[counts == 0] = np.nan   # never drawn: shown grey, not as "very blue"

    return ratio


def plot_marginals(schemes: dict[str, np.ndarray], edges: list[np.ndarray]) -> None:
    """One panel per joint, the three schemes' 1D densities overlaid."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 4), sharey=True)

    for j, ax in enumerate(axes):
        for name, q in schemes.items():
            rel = relative_density_1d(np.degrees(q[:, j]), edges[j])
            ax.stairs(rel, edges[j], color=SCHEME_COLORS[name], linewidth=1.8, label=name)

        ax.axhline(1.0, color="grey", linestyle=":", linewidth=1)
        ax.set_title(JOINT_NAMES[j])
        ax.set_xlabel("angle (deg)")

    axes[0].set_ylabel("density relative to uniform (1 = uniform)")
    axes[0].legend()
    fig.suptitle("Single-joint marginals by sampling scheme (dotted = uniform over the limits)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "joint_sampling_marginals.png", dpi=130)
    plt.close(fig)


def corner_cell(ax, q_deg: np.ndarray, row: int, col: int, edges, color: str):
    """Draw one cell of the corner plot. Returns the image for 2D cells, else None."""
    if row == col:
        # Diagonal: this joint's own marginal.
        rel = relative_density_1d(q_deg[:, col], edges[col])
        ax.stairs(rel, edges[col], color=color, fill=True, alpha=0.6)
        ax.axhline(1.0, color="grey", linestyle=":", linewidth=1)
        ax.set_xlim(edges[col][0], edges[col][-1])
        return None

    # Below the diagonal: the pair (x = column joint, y = row joint).
    ratio = relative_density_2d(q_deg[:, col], q_deg[:, row], edges[col], edges[row])
    extent = (edges[col][0], edges[col][-1], edges[row][0], edges[row][-1])
    norm = LogNorm(vmin=1 / RATIO_SPAN, vmax=RATIO_SPAN)

    ax.set_facecolor("#d9d9d9")
    img = ax.imshow(ratio.T, origin="lower", extent=extent, aspect="auto", cmap="RdBu_r",
                    norm=norm, interpolation="nearest")

    return img


def plot_corner(name: str, q: np.ndarray, edges: list[np.ndarray]) -> None:
    """5x5 corner plot for one scheme: pair densities below the diagonal, marginals on it."""
    q_deg = np.degrees(q)
    fig, axes = plt.subplots(5, 5, figsize=(15, 14))
    img = None

    for row in range(5):
        for col in range(5):
            ax = axes[row, col]
            if col > row:
                ax.axis("off")   # upper triangle would repeat the lower one, transposed
                continue

            img = corner_cell(ax, q_deg, row, col, edges, SCHEME_COLORS[name]) or img

            # Labels only on the outer edge, to keep the grid readable.
            if row == 4:
                ax.set_xlabel(f"{JOINT_NAMES[col]} (deg)")
            else:
                ax.set_xticklabels([])
            if col == 0 and row > 0:
                ax.set_ylabel(f"{JOINT_NAMES[row]} (deg)")

    fig.colorbar(img, ax=axes[:, 3:], location="right", shrink=0.5,
                 label="pair density relative to uniform (log scale; grey = never drawn)")
    fig.suptitle(f"Joint-space corner plot: {name} (N={len(q)})", fontsize=14)
    slug = name.replace(" + ", "_plus_").replace(" ", "_")
    fig.savefig(OUT_DIR / f"joint_sampling_corner_{slug}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Sample all schemes, then write the marginals and one corner plot per scheme."""
    sim = SimArm()
    rng = np.random.default_rng(0)
    schemes = sample_all(sim, rng)
    edges = joint_edges(sim)

    plot_marginals(schemes, edges)

    for name, q in schemes.items():
        plot_corner(name, q, edges)

    print("wrote", sorted(p.name for p in OUT_DIR.glob("joint_sampling_*.png")))


if __name__ == "__main__":
    main()
