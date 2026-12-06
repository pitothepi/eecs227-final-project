"""Does averaging the last 10 checkpoints help? v31's avg10 vs single checkpoints, paired.

Reads avg_check/{v2,voxel}.csv (singles, from avg_check/run.sh) and v31_eval/{v2,voxel}.csv
(the avg10, same problems). Prints held %, hand swing and flips per policy, and avg10 minus
each single with a bootstrap 95% CI.

Usage (from the review folder):
    python avg_check/summary.py
"""

import csv

import numpy as np

AVG = "file:v31_640_avg10"
SINGLES = ["file:v31_s622", "file:v31_s628", "file:v31_s634", "file:v31_s640"]

#: Bootstrap resamples per difference.
BOOT = 2000


def load(name: str) -> dict:
    """(condition, controller) -> {problem id: row}, singles and the avg10 together."""
    out = {}
    for path in (f"avg_check/{name}.csv", f"v31_eval/{name}.csv"):
        for row in csv.DictReader(open(path)):
            out.setdefault((row["condition"], row["controller"]), {})[int(row["id"])] = row

    return out


def held(rows: dict, ids: list[int]) -> np.ndarray:
    """1.0 where held, per problem id, shape (len(ids),)."""
    return np.array([float(rows[i]["held"] == "True") for i in ids])


def paired(a: dict, b: dict, rng: np.random.Generator) -> str:
    """A − B held %, bootstrap 95% CI."""
    ids = sorted(set(a) & set(b))
    diff = held(a, ids) - held(b, ids)
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])

    return f"{100 * diff.mean():+5.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"


def main() -> None:
    rng = np.random.default_rng(0)

    for name in ("v2", "voxel"):
        data = load(name)
        for condition in ("nominal", "cmd1"):
            print(f"\n{name}, {condition}:   held   swing p50/p90   flips   avg10 − this [95% CI]")
            for controller in [AVG] + SINGLES:
                rows = data[(condition, controller)]
                ids = sorted(rows)
                swing = [float(r["swing_mm"]) for r in rows.values() if r["reached"] == "True"]
                flips = np.mean([float(r["flips"]) for r in rows.values()])
                diff = "" if controller == AVG else paired(data[(condition, AVG)], rows, rng)
                print(f"  {controller[5:]:14s} {100 * held(rows, ids).mean():5.1f}  "
                      f"{np.median(swing):5.2f} / {np.percentile(swing, 90):5.2f}  {flips:5.1f}   {diff}")


if __name__ == "__main__":
    main()
