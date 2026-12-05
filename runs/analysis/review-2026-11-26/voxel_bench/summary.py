"""Held % on the joint-sampled held-out set (heldout_v2) vs the voxel-uniform one (heldout_voxel).

heldout_v2 draws targets by uniform joint sampling (front-heavy: 84 of 500 behind the base);
heldout_voxel draws them uniformly over reachable space (132 of 500 behind). Prints held %
overall, in front (target x >= 0) and behind (x < 0) on each set, then paired differences with
bootstrap 95% CIs for the sampling contrasts.

Then a hand-swing table from the CSVs that have the swing columns (voxel_bench/run_swing.sh):
how far the hand wanders in the last second, over the episodes that reached the target. "held"
allows up to 10 mm of swing (anywhere inside its 5 mm ball), so the table also counts held
episodes that swung more than SWING_LIMIT_MM.

Last, speed and effort (voxel_bench/run_effort.sh): time to reach and to settle, paired against
DLS on the problems both held (so neither side is scored only on its easy problems), and servo
effort over all 500 problems.

Usage (from the review folder):
    python voxel_bench/summary.py
"""

import csv
import glob

import numpy as np


#: (servo, controller) rows to print, in order.
ROWS = [
    ("ideal", "dls"),
    ("ideal", "dls:g0.3"),
    ("ideal", "file:v21_160_avg10"),
    ("ideal", "file:v23_160_avg10"),
    ("ideal", "file:v24_160_avg10"),
    ("ideal", "file:v22_160_avg10"),
    ("ideal", "file:v22_const_avg10"),
    ("ideal", "file:v22_sw_avg10"),
    ("ideal", "file:v26_long_480_avg10"),
    ("ideal", "file:v25_long_480_avg10"),
    ("fitted", "dls:g0.3"),
    ("fitted", "file:v28_avg10"),
    ("fitted", "file:v27_avg10"),
    ("fitted", "file:v29_avg10"),
    ("fitted", "file:v30_avg10"),
    ("fitted", "file:v31_432_avg10"),
    ("fitted", "file:v32_432_avg10"),
]

#: (servo, A, B, what it isolates) paired differences, A − B.
PAIRS = [
    ("ideal", "file:v22_160_avg10", "file:v21_160_avg10", "voxel vs joint (160M, otherwise equal)"),
    ("ideal", "file:v24_160_avg10", "file:v21_160_avg10", "behind practice vs none (160M)"),
    ("ideal", "file:v22_160_avg10", "file:v24_160_avg10", "voxel vs behind practice (160M)"),
    ("ideal", "file:v22_const_avg10", "file:v24_160_avg10", "voxel 420M vs behind practice 160M"),
    ("ideal", "file:v25_long_480_avg10", "file:v26_long_480_avg10", "with switch option: voxel vs behind"),
    ("fitted", "file:v27_avg10", "file:v28_avg10", "randomized servo: voxel vs behind"),
    ("ideal", "file:v22_const_avg10", "dls:g0.3", "v22_const vs DLS"),
    ("ideal", "file:v22_sw_avg10", "dls:g0.3", "v22_sw vs DLS"),
    ("ideal", "file:v26_long_480_avg10", "dls:g0.3", "v26_long vs DLS"),
    ("ideal", "file:v22_sw_avg10", "file:v26_long_480_avg10", "v22_sw vs v26_long"),
    ("fitted", "file:v28_avg10", "dls:g0.3", "v28 vs DLS"),
    ("fitted", "file:v32_432_avg10", "file:v31_432_avg10", "adaptive lr: voxel vs behind (432M)"),
    ("fitted", "file:v31_432_avg10", "file:v30_avg10", "v31 @ 432M vs v30 @ 320M"),
    ("fitted", "file:v31_432_avg10", "file:v28_avg10", "v31 @ 432M vs v28"),
    ("fitted", "file:v31_432_avg10", "dls:g0.3", "v31 @ 432M vs DLS"),
]

#: CSVs with the hand-swing columns (swing_mm, swing_deg, flips_tick), all on the voxel set.
SWING_FILES = ["voxel_bench/swing_*.csv", "voxel_bench/voxel_fitted_v31v32.csv"]

#: A held episode whose hand swings more than this, mm, is counted as "held but shaky".
SWING_LIMIT_MM = 2.0

#: CSVs with the time-to-settle and effort columns (t_settle, work_j, tau2, sat_frac, ...).
EFFORT_FILES = ["voxel_bench/effort_*.csv"]

#: Bootstrap resamples per difference.
BOOT = 2000

#: CSVs holding heldout_v2 results (earlier A/B folders) and the voxel-set results.
V2_FILES = ["ab_v25v26/heldout_*.csv", "ab_v25v26_long/heldout_*.csv", "ab_v27v28/heldout_*.csv",
            "ab_v29v30/heldout_*.csv", "dls_fitted/heldout_*.csv", "voxel_bench/v2_ideal_extra.csv",
            "voxel_bench/v2_fitted_v31v32.csv"]
VOXEL_FILES = ["voxel_bench/voxel_*.csv"]


def load(patterns: list[str]) -> dict:
    """(servo, controller) -> {problem id: (held, behind)} for the nominal condition."""
    out = {}

    for pattern in patterns:
        for path in glob.glob(pattern):
            for r in csv.DictReader(open(path)):
                if r["condition"] != "nominal":
                    continue

                key = (r["servo"], r["controller"])
                behind = float(r["target_x"]) < 0
                out.setdefault(key, {})[int(r["id"])] = (r["held"] == "True", behind)

    return out


def split(results: dict) -> tuple[float, float, float]:
    """Held % overall, in front, behind."""
    held = np.array([h for h, _ in results.values()], dtype=float)
    behind = np.array([b for _, b in results.values()])

    return 100 * held.mean(), 100 * held[~behind].mean(), 100 * held[behind].mean()


def paired(a: dict, b: dict, rng: np.random.Generator) -> str:
    """A − B held %, bootstrap 95% CI, over the problems both ran."""
    ids = sorted(set(a) & set(b))
    diff = np.array([float(a[i][0]) - float(b[i][0]) for i in ids])
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])

    return f"{100 * diff.mean():+6.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"


def swing_table() -> None:
    """Hand swing per (servo, controller): medians over reached episodes, flips over all."""
    rows = [r for pattern in SWING_FILES for path in glob.glob(pattern)
            for r in csv.DictReader(open(path)) if r["condition"] == "nominal"]

    print(f"\nhand swing, voxel set (swing over reached episodes; flips/s mean over all)")
    print(f"{'servo':6s} {'controller':16s} {'held%':>6s} {'swing mm p50':>12s} {'p90':>6s} "
          f"{'deg p50':>7s} {'held&>2mm':>9s} {'flips':>6s} {'flips_tick':>10s}")
    for key in ROWS:
        sel = [r for r in rows if (r["servo"], r["controller"]) == key]
        if not sel:
            continue

        held = np.array([r["held"] == "True" for r in sel])
        reached = [r for r in sel if r["reached"] == "True"]
        mm = np.array([float(r["swing_mm"]) for r in reached])
        deg = np.array([float(r["swing_deg"]) for r in reached])
        shaky = sum(r["held"] == "True" and float(r["swing_mm"]) > SWING_LIMIT_MM for r in sel)
        flips = np.mean([float(r["flips"]) for r in sel])
        flips_tick = np.mean([float(r["flips_tick"]) for r in sel])

        name = key[1].removeprefix("file:").removesuffix("_avg10")
        print(f"{key[0]:6s} {name:16s} {100 * held.mean():6.1f} {np.median(mm):12.2f} "
              f"{np.percentile(mm, 90):6.2f} {np.median(deg):7.2f} "
              f"{100 * shaky / max(held.sum(), 1):8.1f}% {flips:6.2f} {flips_tick:10.2f}")


def effort_table() -> None:
    """Times paired with DLS (same servo, problems both held) and effort, per controller."""
    rows = [r for pattern in EFFORT_FILES for path in glob.glob(pattern)
            for r in csv.DictReader(open(path)) if r["condition"] == "nominal"]
    by_key = {}
    for r in rows:
        by_key.setdefault((r["servo"], r["controller"]), {})[int(r["id"])] = r

    print("\nspeed and effort, voxel set. Times: medians over problems this AND DLS held, s.")
    print("Effort over all problems: work J (median), tau^2 integral (median), % substeps saturated")
    print(f"{'servo':6s} {'controller':16s} {'held%':>6s} {'n both':>6s} {'reach':>6s} {'DLS':>5s} "
          f"{'settle':>7s} {'DLS':>5s} {'work J':>7s} {'tau2':>6s} {'sat%':>5s} {'hold work mJ':>12s}")
    for key in ROWS:
        if key not in by_key:
            continue

        mine, dls = by_key[key], by_key.get((key[0], "dls:g0.3"), {})
        both = [i for i in mine if i in dls and mine[i]["held"] == "True" and dls[i]["held"] == "True"]
        held = [r for r in mine.values() if r["held"] == "True"]

        def med(source: dict, column: str) -> float:
            return float(np.median([float(source[i][column]) for i in both]))

        name = key[1].removeprefix("file:").removesuffix("_avg10")
        print(f"{key[0]:6s} {name:16s} {100 * len(held) / len(mine):6.1f} {len(both):6d} "
              f"{med(mine, 't_reach'):6.2f} {med(dls, 't_reach'):5.2f} "
              f"{med(mine, 't_settle'):7.2f} {med(dls, 't_settle'):5.2f} "
              f"{np.median([float(r['work_j']) for r in mine.values()]):7.2f} "
              f"{np.median([float(r['tau2']) for r in mine.values()]):6.2f} "
              f"{100 * np.mean([float(r['sat_frac']) for r in mine.values()]):5.2f} "
              f"{1000 * np.median([float(r['work_hold_j']) for r in held]):12.2f}")


def main() -> None:
    v2, vox = load(V2_FILES), load(VOXEL_FILES)
    rng = np.random.default_rng(0)

    print(f"{'servo':6s} {'controller':22s} | heldout_v2: all / front / behind | voxel: all / front / behind")
    for key in ROWS:
        cells = []
        for data in (v2, vox):
            cells.append("  %5.1f / %5.1f / %5.1f" % split(data[key]) if key in data else "   (not run)          ")
        name = key[1].removeprefix("file:").removesuffix("_avg10")
        print(f"{key[0]:6s} {name:22s} |{cells[0]}       |{cells[1]}")

    print("\npaired A − B, held % [95% CI]:  heldout_v2  |  voxel set")
    for servo, a, b, what in PAIRS:
        cells = []
        for data in (v2, vox):
            ok = (servo, a) in data and (servo, b) in data
            cells.append(paired(data[(servo, a)], data[(servo, b)], rng) if ok else "(not run)")
        print(f"  {what:40s} {cells[0]:24s} | {cells[1]}")

    swing_table()
    effort_table()


if __name__ == "__main__":
    main()
