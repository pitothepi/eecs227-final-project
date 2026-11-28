"""The real action-noise std under gSDE, compared with TensorBoard's train/std.

Usage: sde_std.py REPO RUN [RUN ...]   (needs runs/RUN/model.zip and policies/RUN.npz)

States come from running the exported (deterministic) policy on 40 benchmark problems.
With gSDE the action std at a state is sqrt(sum_k latent_k^2 * sigma_kj^2); train/std is the
mean of sigma_kj alone.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo))

from so101ik.benchmark import load_benchmark  # noqa: E402
from so101ik.controllers import PolicyController  # noqa: E402
from so101ik.kinematics import HOME_Q  # noqa: E402
from so101ik.loop import run_loop  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402

th.set_num_threads(1)
sim = SimArm()

for run in sys.argv[2:]:
    model = PPO.load(repo / "runs" / run / "model.zip", device="cpu")
    pol = PolicyController(sim.kin, repo / "policies" / f"{run}.npz")
    obs, dist = [], []

    for p in load_benchmark()[:40]:
        target = replace(p.target, speed=1.0)
        sim.reset(HOME_Q)
        seen = []

        def keep(row):
            seen.append(pol.last_obs.copy())
            dist.append(np.linalg.norm(row["err"][:3]))

        run_loop(sim, pol, lambda t: target, 240, keep)
        obs += seen

    obs = np.array(obs, np.float32)
    x = np.clip((obs - pol.obs_mean) / pol.obs_std, -pol.clip_obs, pol.clip_obs)

    with th.no_grad():
        d = model.policy.get_distribution(th.as_tensor(x, dtype=th.float32))
        std = d.distribution.stddev.numpy()                       # (N, 5) raw-action std

    sigma = float(th.exp(model.policy.log_std).mean())
    dist = np.array(dist)
    near, far = dist < 0.005, dist > 0.05
    # joint step per tick from the noise alone, near zero action: d(dq)/d(raw) = 0.1 * 0.1 rad
    print(f"{run:10s} train/std {sigma:.4f} | action std (raw): median {np.median(std):.3f} "
          f"(per joint {np.round(np.median(std, 0), 3)}); within 5 mm {np.median(std[near]):.3f}, "
          f"beyond 5 cm {np.median(std[far]):.3f} | ratio to train/std {np.median(std) / sigma:.1f}x "
          f"| near-target noise ~{1000 * 0.01 * np.median(std[near]):.2f} mrad/tick")
