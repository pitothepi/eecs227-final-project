"""Tables for the pair evaluation: one Markdown table per results folder.

Example (from the repo root)::

    uv run python apps/summarize_pairs.py results/pairs_real_s1 results/pairs_sim_s1

For each controller: how many legs it reached and held (overall, and by where the target is),
how long it took to settle, how much the hand swings once there, and how its held % compares with
damped least squares on the same legs. Legs the operator skipped count nowhere, and drop out of the
comparison for both sides. Legs marked as failures count as not held.

The 95% interval of the comparison redraws whole *pairs* at random (a bootstrap): the legs of a pair
share their poses, so they aren't independent samples. If it includes 0, this many pairs can't
tell the two apart.

Numpy only. Read next: ``so101ik/pairs.py`` (what a leg is).
"""

import argparse
import csv
from pathlib import Path

import so101ik  # noqa: F401  (first: sets one BLAS thread before numpy loads)

import numpy as np

#: The controller the others are compared with: damped least squares tuned for the real servos.
BASELINE = "fitted"

#: A target is "front" or "behind" if its x is beyond this, metres; between them it's "side".
ZONE_X = 0.10

#: Bootstrap redraws. More = a steadier interval, slower.
N_BOOTSTRAP = 10_000

ZONES = ("front", "side", "behind")


def load_legs(folder: Path) -> list[dict]:
    """Read legs.csv, turning the columns used here into numbers and booleans."""
    with open(folder / "legs.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        row["pair"] = int(row["pair"])
        row["reached"] = row["reached"] == "True"
        row["held"] = row["held"] == "True"
        for key in ("target_x", "time_to_settle_s", "final_pos_mm", "hand_swing_mm"):
            row[key] = float(row[key]) if row[key] else float("nan")

    return rows


def zone(target_x: float) -> str:
    """Where a target is: "front", "side" or "behind" (see ZONE_X)."""
    if target_x >= ZONE_X:
        return "front"
    if target_x <= -ZONE_X:
        return "behind"
    return "side"


def count(legs: list[dict], key: str) -> str:
    """How many legs have a true ``key``, e.g. "31/40 (78%)"."""
    if not legs:
        return "-"

    hits = sum(leg[key] for leg in legs)
    return f"{hits}/{len(legs)} ({100 * hits / len(legs):.0f}%)"


def percentile(legs: list[dict], key: str, q: float) -> str:
    """The q-th percentile of a column over the legs that have a value, or "-"."""
    values = [leg[key] for leg in legs if np.isfinite(leg[key])]

    return f"{np.percentile(values, q):.2f}" if values else "-"


def by_move(legs: list[dict]) -> dict[tuple, dict]:
    """Legs keyed by the move they made, ``(pair, goal)``, to match controllers leg for leg."""
    return {(leg["pair"], leg["goal"]): leg for leg in legs}


def held_difference(legs: list[dict], baseline: list[dict]) -> str:
    """Held % minus the baseline's on the moves both made, with a 95% interval over pairs."""
    a, b = by_move(legs), by_move(baseline)
    shared = sorted(a.keys() & b.keys())
    if not shared:
        return "-"

    # Per pair: the sum of the differences over its moves, and how many moves it has.
    pairs = sorted({pair for pair, _ in shared})
    total = np.zeros(len(pairs))
    moves = np.zeros(len(pairs))
    for pair, goal in shared:
        i = pairs.index(pair)
        total[i] += int(a[pair, goal]["held"]) - int(b[pair, goal]["held"])
        moves[i] += 1

    # Redraw the pairs with replacement, many times, and see how much the answer moves.
    rng = np.random.default_rng(0)
    draws = rng.integers(len(pairs), size=(N_BOOTSTRAP, len(pairs)))
    means = 100 * total[draws].sum(axis=1) / moves[draws].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])

    return f"{100 * total.sum() / moves.sum():+.0f} [{low:+.0f}, {high:+.0f}]"


def settle_times(legs: list[dict], baseline: list[dict]) -> str:
    """Median time to settle on the moves both held: "its own (the baseline's)", seconds.

    Only shared moves: otherwise a controller that fails the long moves would look fast.
    """
    a, b = by_move(legs), by_move(baseline)
    both = [move for move in a.keys() & b.keys() if a[move]["held"] and b[move]["held"]]
    if not both:
        return "-"

    own = np.median([a[move]["time_to_settle_s"] for move in both])
    other = np.median([b[move]["time_to_settle_s"] for move in both])

    return f"{own:.2f} ({other:.2f})"


def summarize(folder: Path) -> str:
    """The Markdown table for one results folder."""
    rows = load_legs(folder)
    legs = [row for row in rows if row["status"] != "skipped"]
    controllers = sorted({leg["controller"] for leg in legs},
                         key=lambda name: (name not in ("naive", BASELINE), name != "naive", name))
    baseline = [leg for leg in legs if leg["controller"] == BASELINE]

    lines = [
        f"### {folder.name}: {len(rows)} legs, {len(rows) - len(legs)} skipped, "
        f"{sum(leg['status'] == 'failed' for leg in legs)} marked failed",
        "",
        "| controller | reached | held | held front | held side | held behind "
        f"| held vs {BASELINE}, points [95%] | settle, s ({BASELINE}) | final mm, median "
        "| swing mm, p50 / p90 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for name in controllers:
        own = [leg for leg in legs if leg["controller"] == name]
        zones = [count([leg for leg in own if zone(leg["target_x"]) == z], "held") for z in ZONES]
        versus = "-" if name == BASELINE else held_difference(own, baseline)
        cells = [
            name,
            count(own, "reached"),
            count(own, "held"),
            *zones,
            versus,
            settle_times(own, baseline),
            percentile(own, "final_pos_mm", 50),
            f"{percentile(own, 'hand_swing_mm', 50)} / {percentile(own, 'hand_swing_mm', 90)}",
        ]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folders", type=Path, nargs="+", help="results folders of apps/eval_pairs.py")

    for folder in p.parse_args().folders:
        print(summarize(folder) + "\n")


if __name__ == "__main__":
    main()
