"""v35 and v36_sw held-out results (avg10 at 320M and 640M) against v32 @ 320M, v31 and DLS.

Reads v35_v36_eval/{v2,voxel}.csv (from v35_v36_eval/run.sh): fitted servo, both held-out sets, nominal
and +33 ms (cmd1). Prints, per set and condition, held % overall / in front / behind, how far
the hand swings in the last second (reached episodes), the share of held episodes that swing
more than SWING_LIMIT_MM, flips per second, time to settle (paired with DLS on problems both
held) and work in the last second (held episodes). Then paired held-% differences with
bootstrap 95% CIs for the comparisons the v35/v36 entry planned.

Usage (from the review folder):
    python v35_v36_eval/summary.py
"""

import csv

import numpy as np


#: Controllers, in print order.
CONTROLLERS = [
    "dls:g0.3",
    "file:v31_320_avg10",
    "file:v31_640_avg10",
    "file:v32_320_avg10",
    "file:v35_320_avg10",
    "file:v35_640_avg10",
    "file:v36sw_320_avg10",
    "file:v36sw_640_avg10",
]

#: (A, B, what it answers) paired differences, A − B.
PAIRS = [
    ("file:v35_320_avg10", "file:v32_320_avg10", "v35 vs v32, both @ 320M"),
    ("file:v35_640_avg10", "file:v35_320_avg10", "v35 640M vs 320M (drift?)"),
    ("file:v36sw_640_avg10", "file:v32_320_avg10", "v36_sw @ 640M vs v32 @ 320M"),
    ("file:v36sw_640_avg10", "file:v35_640_avg10", "v36_sw vs v35, both @ 640M"),
    ("file:v35_640_avg10", "file:v31_640_avg10", "v35 vs v31, both @ 640M"),
    ("file:v36sw_640_avg10", "file:v31_640_avg10", "v36_sw vs v31, both @ 640M"),
    ("file:v35_640_avg10", "dls:g0.3", "v35 @ 640M vs DLS"),
    ("file:v36sw_640_avg10", "dls:g0.3", "v36_sw @ 640M vs DLS"),
]


#: Held-out sets: CSV name -> label.
SETS = {"v2": "heldout_v2 (joint-sampled)", "voxel": "heldout_voxel (voxel-uniform)"}

#: A held episode whose hand swings more than this, mm, counts as "held but shaky".
SWING_LIMIT_MM = 2.0

#: Bootstrap resamples per difference.
BOOT = 2000


def load(name: str) -> dict:
    """(condition, controller) -> {problem id: row} from one CSV."""
    out = {}
    for row in csv.DictReader(open(f"v35_v36_eval/{name}.csv")):
        out.setdefault((row["condition"], row["controller"]), {})[int(row["id"])] = row

    return out


def held_pct(rows: list[dict]) -> float:
    """Held % over some rows (NaN if there are none)."""
    if not rows:
        return float("nan")

    return 100 * np.mean([r["held"] == "True" for r in rows])


def table_row(mine: dict, dls: dict) -> str:
    """One controller's line: held all/front/behind, swing, shaky share, flips, settle, hold work."""
    rows = list(mine.values())
    front = [r for r in rows if float(r["target_x"]) >= 0]
    behind = [r for r in rows if float(r["target_x"]) < 0]
    held = [r for r in rows if r["held"] == "True"]
    reached = [r for r in rows if r["reached"] == "True"]

    swing = np.array([float(r["swing_mm"]) for r in reached])
    shaky = sum(float(r["swing_mm"]) > SWING_LIMIT_MM for r in held)
    flips = np.mean([float(r["flips"]) for r in rows])

    # Time to settle, only on problems both this and DLS held (so neither is timed on easy ones).
    both = [i for i, r in mine.items() if r["held"] == "True" and dls[i]["held"] == "True"]
    settle = np.median([float(mine[i]["t_settle"]) for i in both])
    settle_dls = np.median([float(dls[i]["t_settle"]) for i in both])
    hold_mj = 1000 * np.median([float(r["work_hold_j"]) for r in held])

    return (f"{held_pct(rows):5.1f} {held_pct(front):5.1f} {held_pct(behind):5.1f} "
            f"{np.median(swing):6.2f} {np.percentile(swing, 90):6.2f} "
            f"{100 * shaky / max(len(held), 1):6.1f}% {flips:5.1f} "
            f"{settle:5.2f} ({settle_dls:4.2f}) {hold_mj:6.1f}")


def paired(a: dict, b: dict, rng: np.random.Generator) -> str:
    """A − B held %, with a bootstrap 95% CI over the problems."""
    ids = sorted(set(a) & set(b))
    diff = np.array([float(a[i]["held"] == "True") - float(b[i]["held"] == "True") for i in ids])
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])

    return f"{100 * diff.mean():+6.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"


def main() -> None:
    rng = np.random.default_rng(0)

    for name, label in SETS.items():
        data = load(name)
        for condition in ("nominal", "cmd1"):
            print(f"\n{label}, fitted servo, {condition}")
            print(f"{'controller':10s}   all front behind  swing p50/p90 mm  held>2mm flips "
                  f"settle (DLS)  hold mJ")
            for controller in CONTROLLERS:
                short = controller.removeprefix("file:").removesuffix("_avg10")
                line = table_row(data[(condition, controller)], data[(condition, "dls:g0.3")])
                print(f"{short:11s} {line}")

        print(f"\n{label}: paired A − B held % [95% CI]     nominal                  +33 ms")
        for a, b, what in PAIRS:
            cells = [paired(data[(c, a)], data[(c, b)], rng) for c in ("nominal", "cmd1")]
            print(f"  {what:32s} {cells[0]:24s} {cells[1]}")


if __name__ == "__main__":
    main()
