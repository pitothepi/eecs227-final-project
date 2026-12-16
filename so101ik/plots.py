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


#: Colours of the sessions in compare_traces_figure, in order (a blue and orange that colour-blind readers can tell apart),
#: and of the desired path, the text and the grid.
SESSION_COLORS = ("#257de0", "#f47230")
DESIRED_COLOR = "#8a8a85"
TEXT_COLOR = "#3d3d3a"
GRID_COLOR = "#e6e5e0"

#: Names for the controllers in figures (others are shown as they are).
DISPLAY_NAMES = {"naive": "naive IK", "fitted": "DLS", "v36_sw": "v36"}


def compare_traces_figure(sessions: dict[str, dict[str, dict]], center: np.ndarray) -> Figure:
    """One column per controller: its path over the desired one, and its error over time below.

    All columns share their axes, so they can be compared by eye. The error axis is cut at a
    round number above the 99th percentile of everyone but naive IK, whose spikes would
    otherwise flatten the rest; a curve that leaves the axis is simply off the chart.

    Args:
        sessions: Session name -> controller name -> arrays of one run (``ticks.load_ticks``). One
            or two sessions; the first is drawn on top.
        center: The shape's center, shape (3,), metres (the plane the paths are drawn in).

    Returns:
        The figure.
    """
    names = list(dict.fromkeys(name for runs in sessions.values() for name in runs))
    fig = Figure(figsize=(2.5 * len(names) + 0.6, 4.6), layout="constrained")
    axes = fig.subplots(2, len(names), sharex="row", sharey="row", squeeze=False,
                        height_ratios=[1.5, 1])
    errors = {}

    for column, name in enumerate(names):
        ax_path, ax_err = axes[:, column]
        ax_path.set_title(DISPLAY_NAMES.get(name, name), color=TEXT_COLOR, fontsize=11)

        # The last session first, so that the first one ends up on top.
        for i, (session, runs) in reversed(list(enumerate(sessions.items()))):
            if name not in runs:
                continue

            run = runs[name]
            error_mm = 1000 * np.linalg.norm(run["err"][:, :3], axis=1)
            errors[session, name] = error_mm
            color = SESSION_COLORS[i]
            ax_path.plot(*_plane_coordinates(run["x"][:, :3], center), color=color, linewidth=1.4,
                         label=session)
            ax_err.plot(run["t"], error_mm, color=color, linewidth=1.2)

            # The desired path is the same in every session.
            if i == 0:
                ax_path.plot(*_plane_coordinates(run["target"][:, :3], center), "--", zorder=0,
                             color=DESIRED_COLOR, linewidth=1.2, label="desired")

        ax_path.set_aspect("equal")
        for ax in (ax_path, ax_err):
            ax.grid(color=GRID_COLOR, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8, colors=TEXT_COLOR)

    # Shared labels, a shared error range, and one legend for the whole figure.
    others = [e for (_, name), e in errors.items() if name != "naive"] or list(errors.values())
    axes[1, 0].set_ylim(0, 5 * np.ceil(np.percentile(np.concatenate(others), 99) / 5 + 0.2))
    axes[0, 0].set_ylabel("up (cm)", color=TEXT_COLOR)
    axes[1, 0].set_ylabel("tracking error (mm)", color=TEXT_COLOR)
    for ax_path, ax_err in axes.T:
        ax_path.set_xlabel("sideways (cm)", color=TEXT_COLOR, fontsize=9)
        ax_err.set_xlabel("time (s)", color=TEXT_COLOR, fontsize=9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside lower center", ncols=len(labels),
               frameon=False, labelcolor=TEXT_COLOR)

    return fig
