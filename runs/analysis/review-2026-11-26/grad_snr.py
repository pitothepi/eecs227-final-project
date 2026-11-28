"""How consistent is PPO's policy gradient between independent batches of data?

Usage: grad_snr.py REPO RUN [BATCHES] [ACTOR_SCALE]
(needs runs/RUN/model.zip and vecnorm.pkl; ACTOR_SCALE < 1 degrades the actor's output layer)

Collects BATCHES independent rollouts (64 envs x 128 ticks = 8,192 transitions, PPO's minibatch
size) with the saved stochastic policy in the training environment. For each it computes the
policy gradient of one PPO step (advantages normalized over the whole batch, as SB3 does) in
several ways, and reports how similar the gradients of different batches are (cosine similarity;
0 = pure noise) and how consistently they agree on one direction, "act more or less strongly".

The variants: all ticks or only holding ticks (within 1 cm), with advantages as training computes
them or with every target switch treated as a time limit. A control uses the training advantages
but only holding ticks at least 45 ticks (1.5 s) before any switch, which no cut can influence.
No parameter is updated.
"""

import itertools
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

repo, run = Path(sys.argv[1]), sys.argv[2]
n_batches = int(sys.argv[3]) if len(sys.argv) > 3 else 12
SCALE = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
sys.path.insert(0, str(repo))

from so101ik.env import ReachEnv  # noqa: E402
from so101ik.obs import policy_obs  # noqa: E402

N_ENVS, N_STEPS, GAMMA, LAM = 64, 128, 0.99, 0.95
th.set_num_threads(2)

config = json.loads((repo / "runs" / run / "config.json").read_text())
env_fn = partial(ReachEnv, reward=config["reward"], obs_layout=config["obs_layout"],
                 action_mode=config["action_mode"], squash=config["squash"], near=config["near"],
                 raw_bound=config["raw_bound"], limit_margin=config["limit_margin"],
                 behind_practice=config["behind_practice"], sampling=config["sampling"],
                 glides=config["glides"], reachable=config["reachable"])
venv = DummyVecEnv([env_fn] * N_ENVS)
venv.seed(999)
venv = VecNormalize.load(str(repo / "runs" / run / "vecnorm.pkl"), venv)
venv.training = False
model = PPO.load(repo / "runs" / run / "model.zip", device="cpu")
policy = model.policy

if SCALE != 1.0:
    with th.no_grad():
        policy.action_net.weight *= SCALE

actor_params = ([p for p in policy.mlp_extractor.policy_net.parameters()]
                + list(policy.action_net.parameters()) + [policy.log_std])
OUTPUT_WEIGHT = len(list(policy.mlp_extractor.policy_net.parameters()))  # index in actor_params
envs = venv.venv.envs
noise = np.random.default_rng(7)
th.manual_seed(0)
obs = venv.reset()


def value(x: np.ndarray) -> np.ndarray:
    with th.no_grad():
        return policy.predict_values(th.as_tensor(x.astype(np.float32))).numpy().ravel()


def gae(R, V, last_v, cut, boot):
    """GAE advantages; where cut, the chain stops and the tick bootstraps from boot."""
    adv, out = np.zeros(N_ENVS), np.zeros_like(R)

    for t in reversed(range(N_STEPS)):
        nxt = last_v if t == N_STEPS - 1 else V[t + 1]
        delta = R[t] + GAMMA * np.where(cut[t], boot[t], nxt) - V[t]
        adv = delta + GAMMA * LAM * np.where(cut[t], 0.0, adv)
        out[t] = adv

    return out


def gradient(O, A, adv, mask):
    """Flat actor gradient of -mean(normalized advantage x log pi) over the masked ticks, and
    its component along "scale the actor's output"."""
    adv = th.as_tensor((adv.ravel() - adv.mean()) / (adv.std() + 1e-8), dtype=th.float32)
    _, log_prob, _ = policy.evaluate_actions(th.as_tensor(O.reshape(-1, O.shape[-1])),
                                             th.as_tensor(A.reshape(-1, A.shape[-1])))
    m = th.as_tensor(mask.ravel(), dtype=th.float32)
    loss = -(adv * log_prob * m).sum() / m.sum()
    grads = th.autograd.grad(loss, actor_params)
    along = float((grads[OUTPUT_WEIGHT] * policy.action_net.weight).sum())

    return np.concatenate([g.numpy().ravel() for g in grads]), along


VARIANTS = ("all ticks, as trained", "all ticks, switch = time limit",
            "holding, as trained", "holding, switch = time limit",
            "control: holding >45 ticks before a switch, as trained")
results = {v: [] for v in VARIANTS}

for batch in range(n_batches):
    policy.reset_noise(N_ENVS)
    store = {k: [] for k in ("O", "A", "R", "V", "done", "term_v", "switch", "switch_v", "dist", "left")}

    for t in range(N_STEPS):
        with th.no_grad():
            actions, v, _ = policy.forward(th.as_tensor(obs))

        segments, targets = [e.segment for e in envs], [e.target for e in envs]
        left = np.array([e.segment.ticks - e.segment_tick for e in envs])
        store["O"].append(obs.copy())
        store["A"].append(actions.numpy())
        obs, r, d, infos = venv.step(np.clip(actions.numpy(), venv.action_space.low, venv.action_space.high))
        tv, sw, sv = np.zeros(N_ENVS), np.zeros(N_ENVS, bool), np.zeros(N_ENVS)

        for i in range(N_ENVS):
            if d[i]:
                tv[i] = value(infos[i]["terminal_observation"][None])[0]
            elif envs[i].segment is not segments[i]:
                e = envs[i]
                q = e.sim.read_q() + noise.uniform(-e.obs_noise, e.obs_noise, size=5)
                old = policy_obs(e.sim.kin, q, e.q_cmd, targets[i], e.prev_action, q, e.obs_layout)
                sw[i], sv[i] = True, value(venv.normalize_obs(old[None]))[0]

        dist = np.array([info["pos_err"] for info in infos])

        for k, item in (("R", r), ("V", v.numpy().ravel()), ("done", d), ("term_v", tv), ("switch", sw),
                        ("switch_v", sv), ("dist", dist), ("left", left)):
            store[k].append(item)

    s = {k: np.array(x) for k, x in store.items()}
    last_v = value(obs)
    trained = gae(s["R"], s["V"], last_v, s["done"], s["term_v"])
    cut = gae(s["R"], s["V"], last_v, s["done"] | s["switch"], np.where(s["done"], s["term_v"], s["switch_v"]))
    every = np.ones_like(trained, bool)
    holding = s["dist"] < 0.01
    clean = holding & (s["left"] >= 45)

    for name, adv, mask in zip(VARIANTS, (trained, cut, trained, cut, trained),
                               (every, every, holding, holding, clean)):
        results[name].append(gradient(s["O"], s["A"], adv, mask))

    print(f"batch {batch + 1}/{n_batches}", flush=True)

print(f"{run} (actor output x {SCALE}): {n_batches} batches of {N_ENVS * N_STEPS} transitions")
print(f"  {'variant':56s} similarity between batches   act more/less: signal/noise, agreement")
means = {}

for name, pairs in results.items():
    g = np.array([p[0] for p in pairs])
    along = np.array([p[1] for p in pairs])
    unit = g / np.linalg.norm(g, axis=1, keepdims=True)
    sims = [unit[i] @ unit[j] for i, j in itertools.combinations(range(len(g)), 2)]
    means[name] = g.mean(axis=0)
    agree = np.mean(np.sign(along) == np.sign(along.mean()))
    print(f"  {name:56s} {np.mean(sims):+.3f}                       "
          f"{abs(along.mean()) / along.std(ddof=1):5.2f}  {100 * agree:4.0f}%  "
          f"({'less' if along.mean() > 0 else 'more'})")


def cos(a, b):
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b)


control = means[VARIANTS[4]]
print(f"  agreement with the control's average direction: holding as trained {cos(means[VARIANTS[2]], control):+.3f}, "
      f"holding with switch = time limit {cos(means[VARIANTS[3]], control):+.3f}")
venv.close()
