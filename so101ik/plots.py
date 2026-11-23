"""Plots of traced shapes, shared by the trace app (PNG files) and training (TensorBoard images).

Uses matplotlib's object interface (``Figure``) rather than ``pyplot``, so it never opens a
window and is safe to call from a training callback.

Read next: ``apps/trace.py``.
"""

import numpy as np
from matplotlib.figure import Figure


def _plane_coordinates(points: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points onto the vertical plane facing the arm at ``center``.

    Args:
        points: Positions, shape (N, 3), metres.
        center: Shape center, shape (3,), metres.

    Returns:
        ``(sideways, up)`` in cm, each shape (N,); sideways is positive to the arm's left.
    """
    heading = np.arctan2(center[1], center[0])
    left = np.array([-np.sin(heading), np.cos(heading), 0.0])
    offsets = points - center

    return 100 * offsets @ left, 100 * offsets[:, 2]


def trace_figure(rows: list[dict], center: np.ndarray, title: str, show_pitch: bool) -> Figure:
    """Two panels: the traced path vs. the desired one, and the tracking error over time.

    Args:
        rows: Log rows from ``loop.run_loop`` / ``loop.run_trace``.
        center: Shape center, shape (3,), metres (the plane the path is drawn in).
        title: Figure title.
        show_pitch: Also plot |pitch error| (for "keep it level" traces).

    Returns:
        The figure (save it with ``fig.savefig(...)``).
    """
    desired = np.array([row["target"].pos for row in rows])
    actual = np.array([row["x"][:3] for row in rows])
    t = np.array([row["t"] for row in rows])
    err = np.array([row["err"] for row in rows])

    fig = Figure(figsize=(11, 4.5))
    ax_path, ax_err = fig.subplots(1, 2)

    # Left: the path, as seen from the arm.
    ax_path.plot(*_plane_coordinates(desired, center), "--", color="0.5", label="desired")
    ax_path.plot(*_plane_coordinates(actual, center), color="tab:blue", label="actual")
    ax_path.set(xlabel="sideways (cm, + = arm's left)", ylabel="up (cm)", aspect="equal",
                title="path, seen from the arm")
    ax_path.legend()

    # Right: tracking error over time.
    position_mm = 1000 * np.linalg.norm(err[:, :3], axis=1)
    ax_err.plot(t, position_mm, color="tab:blue", label="position (mm)")

    if show_pitch:
        ax_err.plot(t, np.rad2deg(np.abs(err[:, 3])), color="tab:orange", label="|pitch| (deg)")

    ax_err.set(xlabel="time (s)", ylabel="error", title="tracking error")
    ax_err.legend()

    rms_mm = float(np.sqrt(np.mean(position_mm**2)))
    fig.suptitle(f"{title}: RMS {rms_mm:.1f} mm")
    fig.tight_layout()

    return fig
