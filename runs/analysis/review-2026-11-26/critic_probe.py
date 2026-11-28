"""How much of the critic's error comes from things it cannot see (the next target switch)?

Usage: critic_probe.py REPO RUN [EPISODES]   (needs runs/RUN/model.zip and vecnorm.pkl)

Runs the saved stochastic policy (gSDE noise redrawn every 128 ticks, as in training) in 64
in-process copies of the training environment, with the saved normalization frozen. Computes the
real discounted return of every tick (normalized rewards, bootstrapped at the 15 s time limit,
as PPO does) and compares it with the critic's prediction.
"""

import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

repo, run = Path(sys.argv[1]), sys.argv[2]
episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 4
sys.path.insert(0, str(repo))

from so101ik.env import EPISODE_TICKS, ReachEnv  # noqa: E402
from so101ik.obs import policy_obs  # noqa: E402

N_ENVS = 64
GAMMA = 0.99
th.set_num_threads(2)

config = json.loads((repo / "runs" / run / "config.json").read_text())
env_fn = partial(ReachEnv, reward=config["reward"], obs_layout=config["obs_layout"],
                 action_mode=config["action_mode"], squash=config["squash"], near=config["near"],
                 raw_bound=config["raw_bound"], limit_margin=config["limit_margin"],
                 behind_practice=config["behind_practice"], sampling=config["sampling"],
                 glides=config["glides"], reachable=config["reachable"])
venv = DummyVecEnv([env_fn] * N_ENVS)
venv.seed(12345)
venv = VecNormalize.load(str(repo / "runs" / run / "vecnorm.pkl"), venv)
venv.training = False
model = PPO.load(repo / "runs" / run / "model.zip", device="cpu")
envs = venv.venv.envs
obs = venv.reset()

values, rewards, dones, terminal_v, to_switch, dist, next_dist = [], [], [], [], [], [], []
switch_flags, switch_v = [], []
noise = np.random.default_rng(7)

for t in range(EPISODE_TICKS * episodes):
    if t % 128 == 0:
        model.policy.reset_noise(N_ENVS)

    left = np.array([e.segment.ticks - e.segment_tick for e in envs])

    with th.no_grad():
        actions, v, _ = model.policy.forward(th.as_tensor(obs))

    clipped = np.clip(actions.numpy(), venv.action_space.low, venv.action_space.high)
    segments = [e.segment for e in envs]
    targets = [e.target for e in envs]
    obs, r, done, infos = venv.step(clipped)
    term = np.zeros(N_ENVS)

    for i in np.flatnonzero(done):
        with th.no_grad():
            term[i] = model.policy.predict_values(th.as_tensor(infos[i]["terminal_observation"][None])).item()

    # Distance to the new target at the moments a segment changed.
    changed = np.array([e.segment is not s for e, s in zip(envs, segments)])
    new_d = np.array([np.linalg.norm(e.sim.kin.pose_error(e.sim.read_q(), e.target)[:3]) if c else np.nan
                      for e, c in zip(envs, changed)])
    # What the observation would be at a switch if the old target had stayed, and its value
    # (what a "switch = time limit" learner would bootstrap from).
    sv = np.zeros(N_ENVS)

    for i in np.flatnonzero(changed & ~done):
        e = envs[i]
        q = e.sim.read_q() + noise.uniform(-e.obs_noise, e.obs_noise, size=5)
        old = policy_obs(e.sim.kin, q, e.q_cmd, targets[i], e.prev_action, q, e.obs_layout)

        with th.no_grad():
            sv[i] = model.policy.predict_values(th.as_tensor(venv.normalize_obs(old[None]).astype(np.float32))).item()

    switch_flags.append(changed & ~done)
    switch_v.append(sv)
    values.append(v.numpy().ravel())
    rewards.append(r)
    dones.append(done)
    terminal_v.append(term)
    to_switch.append(left)
    dist.append(np.array([info["pos_err"] for info in infos]))
    next_dist.append(new_d)

V, R, D = np.array(values), np.array(rewards), np.array(dones)
TV, LEFT, DIST, ND = np.array(terminal_v), np.array(to_switch), np.array(dist), np.array(next_dist)

# Returns, computed backwards. A time-limit end is bootstrapped with the critic, as in PPO.
G = np.zeros_like(R)
running = np.zeros(N_ENVS)

for t in reversed(range(len(R))):
    running = np.where(D[t], TV[t], running)
    running = R[t] + GAMMA * running
    G[t] = running

# TensorBoard's explained_variance compares V with the GAE (lambda = 0.95) return V + advantage,
# per 128-tick rollout, which contains the critic's own predictions. Reproduce it as a check.
BOOT = np.where(D, TV, 0.0)
lam_returns = np.zeros_like(R)

for start in range(0, len(R), 128):
    end = min(start + 128, len(R))
    adv = np.zeros(N_ENVS)

    for t in reversed(range(start, end)):
        nonterminal = 1.0 - D[t]
        if t == end - 1:
            nxt = V[t + 1] if t + 1 < len(R) else np.zeros(N_ENVS)
        else:
            nxt = V[t + 1]
        delta = R[t] + GAMMA * BOOT[t] + GAMMA * nxt * nonterminal - V[t]
        adv = delta + GAMMA * 0.95 * nonterminal * adv
        lam_returns[t] = adv + V[t]

print(f"check: explained variance against the GAE return, as TensorBoard computes it: "
      f"{1 - np.var(lam_returns - V) / np.var(lam_returns):.3f}")

# The advantages PPO learns from (GAE): how much of their variance sits near a switch?
ADV = lam_returns - V
print("ticks until the target changes | share of ticks | advantage std | share of advantage variance")

for lo, hi in ((0, 15), (15, 45), (45, 90), (90, 1000)):
    m = (LEFT >= lo) & (LEFT < hi)
    share = np.sum((ADV[m] - ADV.mean()) ** 2) / np.sum((ADV - ADV.mean()) ** 2)
    print(f"  {lo:3d}-{hi if hi < 1000 else 'inf':>3} | {m.mean() * 100:5.1f}% | {ADV[m].std():.3f} | {100 * share:5.1f}%")

# The same, if every target switch were treated as a time limit (bootstrap from the old target).
SW, SV = np.array(switch_flags), np.array(switch_v)
adv_cut = np.zeros_like(R)

for start in range(0, len(R), 128):
    end = min(start + 128, len(R))
    adv = np.zeros(N_ENVS)

    for t in reversed(range(start, end)):
        cut = D[t] | SW[t]
        nxt = V[t + 1] if t + 1 < len(R) else np.zeros(N_ENVS)
        boot = np.where(D[t], TV[t], np.where(SW[t], SV[t], 0.0))
        delta = R[t] + GAMMA * boot + GAMMA * nxt * (1.0 - cut) - V[t]
        adv = delta + GAMMA * 0.95 * (1.0 - cut) * adv
        adv_cut[t] = adv

print(f"if switches were time limits: advantage std {ADV.std():.3f} -> {adv_cut.std():.3f} "
      f"(variance {100 * (1 - adv_cut.var() / ADV.var()):.0f}% lower)")

for lo, hi in ((0, 15), (15, 45), (45, 90), (90, 1000)):
    m = (LEFT >= lo) & (LEFT < hi)
    print(f"  {lo:3d}-{hi if hi < 1000 else 'inf':>3} | advantage std {ADV[m].std():.3f} -> {adv_cut[m].std():.3f}")

near = DIST < 0.01
soon = LEFT < 15
share = np.sum((ADV[near & soon] - ADV[near].mean()) ** 2) / np.sum((ADV[near] - ADV[near].mean()) ** 2)
print(f"holding ticks (within 1 cm): {100 * soon[near].mean():.1f}% are within 15 ticks of a switch, and they "
      f"carry {100 * share:.1f}% of the holding ticks' advantage variance (std {ADV[near & soon].std():.3f} vs "
      f"{ADV[near & ~soon].std():.3f})")

# For each tick, the distance to the *next* target (privileged: not sampled yet at that moment).
upcoming = np.full(N_ENVS, np.nan)
NEXT = np.zeros_like(R)

for t in reversed(range(len(R))):
    upcoming = np.where(D[t], np.nan, upcoming)
    upcoming = np.where(~np.isnan(ND[t]) & ~D[t], ND[t], upcoming)
    NEXT[t] = upcoming

res = G - V
ev = lambda m: 1 - np.var(res[m]) / np.var(G[m])
everything = np.ones_like(D)
print(f"{run}: {R.size} ticks; explained variance {ev(everything):.3f} (TensorBoard logs ~0.86); "
      f"residual std {res.std():.3f}, return std {G.std():.3f}")
print("ticks until the target changes | share of ticks | explained variance | residual variance share")

for lo, hi in ((0, 15), (15, 45), (45, 90), (90, 1000)):
    m = (LEFT >= lo) & (LEFT < hi)
    print(f"  {lo:3d}-{hi if hi < 1000 else 'inf':>3} | {m.mean() * 100:5.1f}% | {ev(m):.3f} | "
          f"{np.var(res[m]) * m.sum() / (np.var(res) * res.size) * 100:5.1f}%")

# How much of the residual could a critic explain if it knew more? Fit it from extra features.
g = GAMMA ** LEFT
has_next = ~np.isnan(NEXT)
nd = np.where(has_next, NEXT, 0.0)


def explained_by(features):
    X = np.stack([np.ones(R.size)] + [f.ravel() for f in features], axis=1)
    coef, *_ = np.linalg.lstsq(X, res.ravel(), rcond=None)

    return 1 - np.var(res.ravel() - X @ coef) / np.var(res.ravel())


time_only = [g, g * DIST, g**2, LEFT / 450.0, g * (V - V.mean())]
privileged = time_only + [g * has_next, g * nd, g * nd**2]
print(f"share of the residual variance a simple fit explains from:")
print(f"  time until the switch (the env knows it)          {100 * explained_by(time_only):5.1f}%")
print(f"  ... plus the next target's distance (pre-sampled)  {100 * explained_by(privileged):5.1f}%")
venv.close()
