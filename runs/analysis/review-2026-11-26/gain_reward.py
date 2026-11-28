"""Does the training reward favour gentler (or stronger) corrections near the target?

Usage: gain_reward.py REPO RUN [SEEDS]   (needs runs/RUN/model.zip and vecnorm.pkl)

Runs a saved policy in its training environment, with its joint steps near the target multiplied
by k (k = 1 is the policy unchanged; far from the target the steps are always unchanged). It
reports the raw training reward with the usual sensor noise and without it, for the stochastic
policy PPO learns from and for the deterministic one that gets deployed. Also prints how far the
sensor noise makes the gripper *appear* to move. No training happens.

Every condition is given matched start poses and target draws (separate random streams for
targets and sensor noise), so differences between conditions are not just luck of the draw.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

repo, run = Path(sys.argv[1]), sys.argv[2]
n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
sys.path.insert(0, str(repo))

import so101ik.env as env_module  # noqa: E402
from so101ik.env import EPISODE_TICKS, OBS_NOISE, ReachEnv  # noqa: E402
from so101ik.sampling import sample_valid_q  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402

N_ENVS, EPISODES = 64, 3
GAINS = (1.3, 1.0, 0.7, 0.4, 0.2)
SETTLED_TICKS = 60  # "settled" = at least 2 s after the target appeared

# The near-target band: full factor k inside LO / LO_ANG, unchanged outside HI / HI_ANG.
LO, HI, LO_ANG, HI_ANG = 0.003, 0.03, np.deg2rad(2.0), np.deg2rad(15.0)


class GainEnv(ReachEnv):
    """The training environment with near-target joint steps multiplied by ``k``."""

    def __init__(self, k: float, **kwargs):
        super().__init__(**kwargs)
        self.k, self.base_seed, self.episode, self.segments_drawn = k, 0, 0, 0
        self.noise_rng = np.random.default_rng(0)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.base_seed = seed

        # One random stream per episode for the start pose, another for the sensor noise.
        self.episode += 1
        self.segments_drawn = 0
        self.noise_rng = np.random.default_rng([self.base_seed, self.episode, 1])
        self.np_random = np.random.default_rng([self.base_seed, self.episode, 0])

        return super().reset()

    def _start_segment(self, previous):
        # Each target gets its own stream, so every condition sees the same draws in order.
        self.segments_drawn += 1
        self.np_random = np.random.default_rng([self.base_seed, self.episode, 2, self.segments_drawn])
        super()._start_segment(previous)

    def _observe(self):
        outer = self.np_random
        self.np_random = self.noise_rng
        obs = super()._observe()
        self.np_random = outer

        return obs

    def step(self, action):
        # Judge "near" from the noisy reading the policy just saw, as a real controller would.
        e = self.sim.kin.pose_error(self._q_seen_before, self.target)
        angle = max(abs(e[3]) * self.target.w_pitch, abs(e[4]) * self.target.w_roll)
        far = max(np.clip((np.linalg.norm(e[:3]) - LO) / (HI - LO), 0, 1),
                  np.clip((angle - LO_ANG) / (HI_ANG - LO_ANG), 0, 1))
        factor = self.k + (1.0 - self.k) * far

        original = env_module.action_to_dq
        env_module.action_to_dq = lambda a, target, mode: factor * original(a, target, mode)

        try:
            return super().step(action)
        finally:
            env_module.action_to_dq = original


def run_condition(condition: tuple) -> tuple:
    """Mean reward and holding statistics for one (k, noise, deterministic, seed) condition."""
    k, noise, deterministic, seed = condition
    th.set_num_threads(1)
    th.manual_seed(seed)
    config = json.loads((repo / "runs" / run / "config.json").read_text())
    keys = ("reward", "obs_layout", "action_mode", "squash", "near", "raw_bound", "limit_margin",
            "behind_practice", "sampling", "glides", "reachable")
    env_fn = partial(GainEnv, k, obs_noise=noise, **{key: config[key] for key in keys})
    venv = DummyVecEnv([env_fn] * N_ENVS)
    venv.seed(1000 * (seed + 1))
    venv = VecNormalize.load(str(repo / "runs" / run / "vecnorm.pkl"), venv)
    venv.training, venv.norm_reward = False, False
    model = PPO.load(repo / "runs" / run / "model.zip", device="cpu")
    envs = venv.venv.envs
    obs = venv.reset()
    rows = []

    for t in range(EPISODE_TICKS * EPISODES):
        if t % 128 == 0:
            model.policy.reset_noise(N_ENVS)

        settled = np.array([e.segment_tick >= SETTLED_TICKS for e in envs])

        with th.no_grad():
            actions = model.policy.forward(th.as_tensor(obs), deterministic=deterministic)[0]

        obs, r, _, infos = venv.step(np.clip(actions.numpy(), venv.action_space.low, venv.action_space.high))
        rows.append(np.stack([r, settled, [i["pos_err"] for i in infos], [i["success"] for i in infos]]))

    r, settled, dist, success = np.concatenate(rows, axis=1)
    s = settled.astype(bool)

    return condition, np.array([r.mean(), r[s].mean(), 1000 * np.median(dist[s]), 100 * success[s].mean()])


def apparent_noise_mm(n: int = 3000) -> np.ndarray:
    """How far sensor noise moves the gripper position the policy computes, mm."""
    sim, rng = SimArm(), np.random.default_rng(0)
    moved = []

    for _ in range(n):
        q = sample_valid_q(sim, rng)
        seen = q + rng.uniform(-OBS_NOISE, OBS_NOISE, size=5)
        moved.append(1000 * np.linalg.norm(sim.kin.task(seen)[:3] - sim.kin.task(q)[:3]))

    return np.array(moved)


if __name__ == "__main__":
    moved = apparent_noise_mm()
    print(f"sensor noise +/-{OBS_NOISE} rad moves the computed gripper position by: median "
          f"{np.median(moved):.1f} mm, 90th percentile {np.percentile(moved, 90):.1f} mm")

    conditions = [(k, noise, det, seed) for det in (False, True) for noise in (OBS_NOISE, 0.0)
                  for k in GAINS for seed in range(n_seeds)]

    with ProcessPoolExecutor(max_workers=14) as pool:
        results = dict(pool.map(run_condition, conditions))

    for det in (False, True):
        for noise in (OBS_NOISE, 0.0):
            kind = "deterministic" if det else "stochastic (as in training)"
            print(f"{run}, {kind}, sensor noise {noise} ({n_seeds} seeds, mean; +/- is the standard "
                  f"error of the matched difference from k = 1)")
            print("    k | reward/tick, all   (vs k=1)   | reward/tick, settled (vs k=1) | median mm | within tol")
            base = np.array([results[(1.0, noise, det, s)] for s in range(n_seeds)])

            for k in GAINS:
                runs = np.array([results[(k, noise, det, s)] for s in range(n_seeds)])
                diff = runs - base
                se = diff.std(axis=0, ddof=1) / np.sqrt(n_seeds)
                mean = runs.mean(axis=0)
                print(f"  {k:3.1f} | {mean[0]:7.3f}  ({diff[:, 0].mean():+.3f} +/- {se[0]:.3f}) | "
                      f"{mean[1]:7.3f}  ({diff[:, 1].mean():+.3f} +/- {se[1]:.3f}) | {mean[2]:9.2f} | "
                      f"{mean[3]:8.1f}%")
