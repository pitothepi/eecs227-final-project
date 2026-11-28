"""How are target switches timed, and how big a jolt do they give the critic?

Usage: segment_timing.py REPO RUN [EPISODES]   (needs runs/RUN/model.zip and vecnorm.pkl)

Runs the saved stochastic policy in the training environment (as critic_probe.py does) and
reports how long targets last (near and far ones separately), how many switches fall inside a
15 s episode, and how large the critic's value jump at a switch is compared with its ordinary
one-tick surprise while holding.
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
episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 2
sys.path.insert(0, str(repo))

import so101ik.env as env_module  # noqa: E402
import so101ik.sampling as sampling  # noqa: E402
from so101ik.arm import CONTROL_HZ  # noqa: E402
from so101ik.env import EPISODE_TICKS, ReachEnv  # noqa: E402
from so101ik.obs import policy_obs  # noqa: E402

N_ENVS, GAMMA = 64, 0.99
th.set_num_threads(2)

# Tag near targets, so their durations can be reported separately.
original_near = sampling.near_segment


def tagged_near(*args, **kwargs):
    segment = original_near(*args, **kwargs)
    segment.near = True

    return segment


sampling.near_segment = tagged_near
env_module.near_segment = tagged_near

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
noise = np.random.default_rng(7)


def value(x: np.ndarray) -> np.ndarray:
    with th.no_grad():
        return model.policy.predict_values(th.as_tensor(x.astype(np.float32))).numpy().ravel()


obs = venv.reset()
durations = {"near": [], "far": []}   # planned seconds of every target drawn
jumps, holding_td, switches, finished = [], [], 0, 0


def note(segment) -> None:
    durations["near" if getattr(segment, "near", False) else "far"].append(segment.ticks / CONTROL_HZ)


for e in envs:
    note(e.segment)

for t in range(EPISODE_TICKS * episodes):
    if t % 128 == 0:
        model.policy.reset_noise(N_ENVS)

    with th.no_grad():
        actions, v, _ = model.policy.forward(th.as_tensor(obs))

    segments, targets = [e.segment for e in envs], [e.target for e in envs]
    obs, r, done, infos = venv.step(np.clip(actions.numpy(), venv.action_space.low, venv.action_space.high))
    next_v = value(obs)
    finished += int(done.sum())

    for i, e in enumerate(envs):
        if e.segment is segments[i]:
            # An ordinary tick: how surprised is the critic while the arm holds near the target?
            if not done[i] and infos[i]["pos_err"] < 0.01:
                holding_td.append(r[i] + GAMMA * next_v[i] - v[i].item())

            continue

        note(e.segment)

        if not done[i]:
            switches += 1
            q = e.sim.read_q() + noise.uniform(-e.obs_noise, e.obs_noise, size=5)
            old = policy_obs(e.sim.kin, q, e.q_cmd, targets[i], e.prev_action, q, e.obs_layout)
            jumps.append(next_v[i] - value(venv.normalize_obs(old[None]))[0])

print(f"{run}: {finished} episodes, {switches / finished:.1f} target switches per 15 s episode")

for kind, seconds in durations.items():
    s = np.array(seconds)
    print(f"  {kind:4s} targets ({100 * len(s) / sum(map(len, durations.values())):.0f}%): planned duration "
          f"median {np.median(s):.1f} s, 10-90% {np.percentile(s, 10):.1f}-{np.percentile(s, 90):.1f} s, "
          f"min {s.min():.1f} s, max {s.max():.1f} s")

jumps, holding_td = np.array(jumps), np.array(holding_td)
print(f"  critic's value jump when the target switches: mean {jumps.mean():+.3f}, "
      f"median size {np.median(np.abs(jumps)):.3f}, std {jumps.std():.3f}")
print(f"  critic's ordinary one-tick surprise while holding (<1 cm): "
      f"median size {np.median(np.abs(holding_td)):.4f}, std {holding_td.std():.4f}")
venv.close()
