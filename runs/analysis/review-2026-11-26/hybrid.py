"""Benchmark simple DLS/policy hand-off controllers (no training, read-only use of the repo).

Every rule uses only what a real controller would know: elapsed time, the current pose error and
the target. Usage: python hybrid.py REPO OUT.csv --workers 3
"""

import argparse
import csv
import os
import sys
from multiprocessing import get_context
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--workers", type=int, default=3)
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--start", default="home")
parser.add_argument("--policies", default="v22_const,v24")
parser.add_argument("--bench", type=Path, default=None)
parser.add_argument("--rules", default=None)
ARGS = parser.parse_args()
sys.path.insert(0, str(ARGS.repo))

import numpy as np  # noqa: E402

from so101ik.benchmark import load_benchmark, run_episode  # noqa: E402
from so101ik.controllers import DLSController, PolicyController, within_tolerance  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402

FILES = {
    "v22_const": "policies/v22_const.npz",
    "v24": "policies/v24.npz",
    "v22_xl340": "policies/v22_xl-340M.npz",
}


class Switch:
    """Run ``first``; hand over (once) to ``second`` when ``when(tick, err, target)`` is true."""

    def __init__(self, first, second, when):
        self.first, self.second, self.when = first, second, when
        self.kin = first.kin
        self.preset = "hybrid"
        self.reset()

    def reset(self):
        self.first.reset()
        self.second.reset()
        self.tick, self.switched = 0, False

    def step(self, q, q_cmd, target):
        err = self.kin.pose_error(q, target)

        if not self.switched and self.when(self.tick, err, target):
            self.switched = True

        self.tick += 1
        active = self.second if self.switched else self.first

        return active.step(q, q_cmd, target)


class ByRegion:
    """Pick the controller from the target: behind the base (x < 0) -> policy, else DLS."""

    def __init__(self, dls, policy):
        self.dls, self.policy = dls, policy
        self.kin = dls.kin
        self.preset = "hybrid"

    def reset(self):
        self.dls.reset()
        self.policy.reset()

    def step(self, q, q_cmd, target):
        active = self.policy if target.pos[0] < 0 else self.dls

        return active.step(q, q_cmd, target)


def build(name, kin):
    """Controller by hybrid name, e.g. "pol>dls@2cm:v24" or "dls>pol@2s:v24"."""
    dls = DLSController(kin, "tuned")

    if name == "dls":
        return dls

    rule, policy_name = name.split(":")
    pol = PolicyController(kin, ARGS.repo / FILES[policy_name])

    if rule == "pol":
        return pol
    if rule == "region":
        return ByRegion(dls, pol)

    kind, arg = rule.split("@")

    if kind == "pol>dls" and arg.endswith("cm"):
        radius = float(arg[:-2]) / 100
        return Switch(pol, dls, lambda t, e, g: np.linalg.norm(e[:3]) < radius)
    if kind == "pol>dls" and arg.endswith("s"):
        ticks = int(float(arg[:-1]) * 30)
        return Switch(pol, dls, lambda t, e, g: t >= ticks)
    if kind == "dls>pol":
        ticks = int(float(arg[:-1]) * 30)
        return Switch(dls, pol, lambda t, e, g: t >= ticks and not within_tolerance(e, g))

    raise ValueError(name)


W = {}


def init_worker():
    W["sim"] = SimArm()
    W["problems"] = load_benchmark(ARGS.bench) if ARGS.bench else load_benchmark()
    W["ctrl"] = {}


def episode(job):
    name, pid = job
    if name not in W["ctrl"]:
        W["ctrl"][name] = build(name, W["sim"].kin)

    row = run_episode(W["sim"], W["ctrl"][name], W["problems"][pid], ARGS.speed, pid, ARGS.start)
    row["controller"] = name

    return row


def main():
    names = ["dls"]
    rules = (ARGS.rules or "pol,region,pol>dls@2s,pol>dls@3s,pol>dls@2cm,pol>dls@5cm,dls>pol@1.5s,dls>pol@3s").split(",")
    for p in ARGS.policies.split(","):
        names += [f"{r}:{p}" for r in rules]

    jobs = [(n, i) for n in names for i in range(500)]

    with get_context("fork").Pool(ARGS.workers, initializer=init_worker) as pool:
        rows = pool.map(episode, jobs, chunksize=4)

    ARGS.out.parent.mkdir(parents=True, exist_ok=True)

    with open(ARGS.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"speed {ARGS.speed}, {ARGS.start} start")
    print(f"{'controller':24s} reached  held  nonmixed  behind(of 51)  front-nm  median mm  flips")

    for n in names:
        sel = [r for r in rows if r["controller"] == n]
        nm = [r for r in sel if not r["mixed"]]
        behind = [r for r in nm if r["target_x"] < 0]
        front = [r for r in nm if r["target_x"] >= 0]
        print(f"{n:24s} {100 * np.mean([r['reached'] for r in sel]):6.1f} "
              f"{100 * np.mean([r['held'] for r in sel]):5.1f}  "
              f"{100 * np.mean([r['held'] for r in nm]):7.1f}  {sum(r['held'] for r in behind):8d}"
              f"  {100 * np.mean([r['held'] for r in front]):12.1f}  "
              f"{np.median([r['final_pos_mm'] for r in sel]):8.2f}  "
              f"{np.mean([r['flips_per_s'] for r in sel]):5.2f}")


if __name__ == "__main__":
    main()
