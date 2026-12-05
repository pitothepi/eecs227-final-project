"""How big must an anti-oscillation penalty be? Measure what v30's alternation earns and costs.

Runs deterministic policies in the *training* environment (randomized servo, reading noise,
reward v3_hold, the parent run's env settings) and splits every tick's reward into its terms.
Three cases:

* ``v30``: v30 as it is.
* ``v30_fir``: v30, but within FILTER_MM of the target the executed action is the mean of the
  policy's last two outputs. That has zero gain at the tick-to-tick alternation, so it removes
  the shake and little else. Away from the target nothing changes.
* ``v28``: the smooth reference (zero-bias, no 2 mm channel), scored on the same reward.

Then break-even weight = (task reward v30 - v30_fir) / (penalty units v30 - v30_fir), per
episode, for two penalties: the existing action-rate term sum((a_t - a_{t-1})^2) and the
second difference sum((a_t - 2 a_{t-1} + a_{t-2})^2), both with the existing distance gate.
A penalty weight above that makes the shake cost more than it earns.

Caveat: the filtered policy is a crude stand-in for one that learned to hold smoothly, and
training samples actions with exploration noise, while this runs the mean action.

Usage (repo root): uv run python runs/analysis/review-2026-11-26/ab_v29v30/break_even.py [EPISODES]
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from so101ik.controllers import PolicyController
from so101ik.env import REWARDS, ReachEnv, reward

REVIEW = Path("runs/analysis/review-2026-11-26")
EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 100
FILTER_MM = 20.0      # the FIR filter acts only this close to the target
NEAR_MM = 10.0        # "holding zone" for the per-tick summaries
WEIGHTS = REWARDS["v3_hold"]
TASK_ONLY = replace(WEIGHTS, action_cost=0.0, action_rate_cost=0.0)

CASES = {
    "v30": ("runs/v30/config.json", REVIEW / "ckpts/v30_avg10.npz", False),
    "v30_fir": ("runs/v30/config.json", REVIEW / "ckpts/v30_avg10.npz", True),
    "v28": ("runs/v28/config.json", REVIEW / "ckpts/v28_avg10.npz", False),
}


def make_env(config_path: str) -> ReachEnv:
    """The parent run's training environment, scored with v3_hold."""
    cfg = json.loads(Path(config_path).read_text())

    return ReachEnv(reward="v3_hold", obs_layout=cfg["obs_layout"], action_mode=cfg["action_mode"],
                    squash=cfg["squash"], near=cfg["near"], raw_bound=cfg["raw_bound"],
                    limit_margin=cfg["limit_margin"], behind_practice=cfg["behind_practice"],
                    sampling=cfg["sampling"], glides=cfg["glides"], reachable=cfg["reachable"],
                    actuator=cfg["actuator"], clean_error=cfg.get("clean_error", False))


def raw_action(pol: PolicyController, obs: np.ndarray) -> np.ndarray:
    """The deterministic pre-tanh action, as the training env receives it."""
    mean = pol.network_mean(obs)
    if pol.zero_bias:
        at_zero = obs.copy()
        at_zero[pol.error_idx] = 0.0
        mean = mean - pol.network_mean(at_zero)

    return np.clip(mean, -pol.raw_bound, pol.raw_bound)


def run_episode(env: ReachEnv, pol: PolicyController, fir: bool, seed: int) -> dict:
    """One training episode; per-episode sums of each reward term and penalty unit."""
    obs, _ = env.reset(seed=seed)
    sums = {k: 0.0 for k in ("task", "effort", "rate", "rate_u", "jerk_u", "near_ticks",
                             "near_task", "near_success", "near_rate_u", "near_jerk_u",
                             "brake_rate_u")}
    a_pol_prev = np.zeros(5)
    a_prev2 = np.zeros(5)

    for _ in range(450):
        target, a_prev = env.target, env.prev_action.copy()
        raw = raw_action(pol, obs)
        a_pol = np.tanh(raw)

        # Distance before acting decides whether the filter is on (the truth, not what the policy sees).
        d_now = 1000 * np.linalg.norm(env.sim.kin.pose_error(env.sim.read_q(), target)[:3])
        if fir and d_now < FILTER_MM:
            a_exec = 0.5 * (a_pol + a_pol_prev)
            raw = np.arctanh(np.clip(a_exec, -0.999999, 0.999999))
        a_pol_prev = a_pol

        obs, _, _, _, info = env.step(raw.astype(np.float32))
        a = env.prev_action                       # the executed action this tick
        err = env.sim.kin.pose_error(env.sim.read_q(), target)
        d_mm = 1000 * np.linalg.norm(err[:3])
        gate = 1.0 - np.tanh(d_mm / 1000 / WEIGHTS.mid_pos_scale)

        task = reward(err, target, a, a_prev, TASK_ONLY, raw)
        rate_u = gate * float(np.sum((a - a_prev) ** 2))
        jerk_u = gate * float(np.sum((a - 2 * a_prev + a_prev2) ** 2))
        a_prev2 = a_prev

        sums["task"] += task
        sums["effort"] += WEIGHTS.action_cost * float(np.sum(np.clip(raw, -3, 3) ** 2))
        sums["rate"] += WEIGHTS.action_rate_cost * rate_u
        sums["rate_u"] += rate_u
        sums["jerk_u"] += jerk_u
        if d_mm < NEAR_MM:
            sums["near_ticks"] += 1
            sums["near_task"] += task
            sums["near_success"] += info["success"]
            sums["near_rate_u"] += rate_u
            sums["near_jerk_u"] += jerk_u
        elif d_mm < 50:
            sums["brake_rate_u"] += rate_u        # approach / braking band, 1-5 cm

    return sums


results = {}
for name, (config_path, policy_path, fir) in CASES.items():
    env = make_env(config_path)
    pol = PolicyController(env.sim.kin, policy_path)
    episodes = [run_episode(env, pol, fir, seed) for seed in range(EPISODES)]
    results[name] = {k: np.array([e[k] for e in episodes]) for k in episodes[0]}

    r = results[name]
    near = r["near_ticks"].sum()
    print(f"{name:8s} per episode: task {r['task'].mean():7.1f}  effort {r['effort'].mean():5.1f}  "
          f"rate cost {r['rate'].mean():5.1f}  |  holding zone (< {NEAR_MM:.0f} mm) "
          f"{near / EPISODES:5.0f} ticks/ep: task/tick {r['near_task'].sum() / near:.3f}  "
          f"success {r['near_success'].sum() / near:.2f}  rate units/tick {r['near_rate_u'].sum() / near:.3f}  "
          f"jerk units/tick {r['near_jerk_u'].sum() / near:.3f}  |  1-5 cm rate units/ep "
          f"{r['brake_rate_u'].mean():.1f}", flush=True)

# Break-even, paired by seed (same servo and first target in both cases).
a, b = results["v30"], results["v30_fir"]
gain = a["task"] - b["task"]
for unit in ("rate_u", "jerk_u"):
    extra = a[unit] - b[unit]
    boot = np.random.default_rng(0).integers(0, EPISODES, (2000, EPISODES))
    ratios = gain[boot].mean(1) / extra[boot].mean(1)
    print(f"break-even weight on {unit[:-2]:4s}: {gain.mean() / extra.mean():.3f} "
          f"[{np.percentile(ratios, 2.5):.3f}, {np.percentile(ratios, 97.5):.3f}]  "
          f"(task gain {gain.mean():+.1f}/ep, extra units {extra.mean():.1f}/ep)")
print(f"v28 would pay per episode, at weight w: rate {results['v28']['rate_u'].mean():.1f} w, "
      f"jerk {results['v28']['jerk_u'].mean():.1f} w (of which 1-5 cm rate "
      f"{results['v28']['brake_rate_u'].mean():.1f} w)")
